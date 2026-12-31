// src/ds4/ds4_fitq.cu - FITQ 1.0 CUDA IMMA & MoE kernels for maya-ds4 (DeepSeek-V4.1-Flash).
//
// Implements:
//   - Register-direct 16x16 FITQ tile decoder (zero SMEM staging for weights, single __funnelshift_l per step)
//   - Native sm_80+ INT8 Tensor Core IMMA (mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32) for:
//       * Dense decode & verify (T = 1..16) with split-K and fused in-warp/SMEM FWHT epilogue
//       * Batched prefill GEMM (arbitrary T) without intermediate FP16 weight reconstruction
//       * Single-token MoE (moe_gate_up / moe_down), grouped verify MoE (win_experts), and prefill MoE (set_gate_up / set_down)
//   - Portable __dp4a fallback for pre-sm_80 devices
//   - FITQ int8row & packedrow_t4 Engram table GPU dequantizers
#include "ds4_fitq.cuh"
#include "ds4_numerics.cuh"
#if !defined(MAYA_DS4_FITQ_STANDALONE)
#include "ds4_pdl.cuh"
#endif

#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <utility>

namespace maya::ds4::fitq {

namespace {

std::atomic<int> g_launch_errors{0};

inline void check_launch(const char* name) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        g_launch_errors.fetch_add(1, std::memory_order_relaxed);
        std::fprintf(stderr, "ds4_fitq: %s launch failed: %s\n", name, cudaGetErrorString(e));
    }
}

// ---------------------------------------------------------------------------
// Blackwell / Hopper Programmatic Dependent Launch (PDL) + CUDA Graphs hook
__device__ __forceinline__ void fitq_pdl_wait() {
#if !defined(MAYA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void fitq_pdl_trigger() {
#if !defined(MAYA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

inline bool fitq_pdl_env_on() {
    static const bool on = [] {
        const char* v = std::getenv("DS4_PDL");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

inline bool fitq_fused_down_on() {
    static const bool on = [] {
        const char* v = std::getenv("DS4_FITQ_FUSED_DOWN");
        return !(v && v[0] == '0' && v[1] == '\0');
    }();
    return on;
}

template <typename... P, typename... A>
inline void fitq_pdl_launch(int cc_major, void (*kernel)(P...), dim3 grid, dim3 block, size_t smem, cudaStream_t s,
                            A&&... args) {
#if !defined(MAYA_DS4_FITQ_STANDALONE) && !defined(MAYA_DS4_IQ_ONLY)
    if (maya::ds4::graphs::t_mode != maya::ds4::graphs::Mode::kEager &&
        maya::ds4::graphs::hook(kernel, grid, block, smem, s, args...))
        return;
#endif
#if !defined(MAYA_USE_HIP)
    if (cc_major >= 9 && fitq_pdl_env_on()) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = s;
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = at;
        cfg.numAttrs = 1;
        (void) cudaLaunchKernelEx(&cfg, kernel, std::forward<A>(args)...);
        return;
    }
#else
    (void) cc_major;
#endif
    kernel<<<grid, block, smem, s>>>(std::forward<A>(args)...);
}

template <typename... P, typename... A>
inline void fitq_raw_launch(void (*kernel)(P...), dim3 grid, dim3 block, size_t smem, cudaStream_t s, A&&... args) {
#if !defined(MAYA_DS4_FITQ_STANDALONE) && !defined(MAYA_DS4_IQ_ONLY)
    if (maya::ds4::graphs::t_mode != maya::ds4::graphs::Mode::kEager &&
        maya::ds4::graphs::hook(kernel, grid, block, smem, s, args...))
        return;
#endif
    kernel<<<grid, block, smem, s>>>(std::forward<A>(args)...);
}

// ---------------------------------------------------------------------------
// Per-stream device scratch
struct StreamScratch {
    int        dev         = -1;
    int        sm_count    = 36;
    int        cc_major    = 8;
    bool       single_row  = false;
    int32_t*   xq          = nullptr;  // packed int8 rotated activations
    size_t     xq_words    = 0;
    float*     x_scale     = nullptr;
    int32_t*   x_sum       = nullptr;
    size_t     x_rows      = 0;
    int32_t*   acc_i32     = nullptr;  // split-K int32 accumulator buffer (kept zeroed between slabs)
    size_t     acc_elems   = 0;
    uint32_t*  done_cnt    = nullptr;  // split-K slab completion counters (kept zeroed)
    size_t     done_elems  = 0;
    float*     moe_part    = nullptr;  // dedicated MoE down partial buffer (avoids acc_i32 memset!)
    size_t     moe_part_n  = 0;
    int32_t*   xq_tok      = nullptr;  // dedicated pre-rotated unique-token buffer for set_prepare_x()
    size_t     xq_tok_w    = 0;
    float*     xs_tok      = nullptr;
    int32_t*   xm_tok      = nullptr;
    size_t     x_tok_rows  = 0;
    uint32_t*  set_tiles   = nullptr;  // compact (e << 16 | tile_idx) list for set_gu/down_bn64
    size_t     set_tiles_n = 0;
    uint32_t*  set_ntiles  = nullptr;  // 1-element device counter of active tiles

    bool ensure_set_tiles(size_t need) {
        if (set_ntiles == nullptr) {
            if (cudaMalloc(&set_ntiles, sizeof(uint32_t)) != cudaSuccess) return false;
        }
        if (need > set_tiles_n) {
            if (set_tiles) cudaFree(set_tiles);
            set_tiles = nullptr;
            set_tiles_n = 0;
            const size_t alloc_n = std::max(need, (size_t) 4096);
            if (cudaMalloc(&set_tiles, alloc_n * sizeof(uint32_t)) != cudaSuccess) return false;
            set_tiles_n = alloc_n;
        }
        return true;
    }

    bool ensure_moe_part(size_t elems) {
        if (elems > moe_part_n) {
            if (moe_part) cudaFree(moe_part);
            moe_part = nullptr;
            moe_part_n = 0;
            const size_t alloc_n = std::max(elems, (size_t) 1 << 18);
            if (cudaMalloc(&moe_part, alloc_n * sizeof(float)) != cudaSuccess) return false;
            moe_part_n = alloc_n;
        }
        return true;
    }

    bool ensure_x_words_rows(size_t need_w, size_t need_r, cudaStream_t s) {
        if (need_w > xq_words) {
            if (xq) cudaFree(xq);
            xq = nullptr;
            xq_words = 0;
            const size_t alloc_w = std::max(need_w, (size_t) 1 << 20);
            if (cudaMalloc(&xq, alloc_w * sizeof(int32_t)) != cudaSuccess) return false;
            xq_words = alloc_w;
        }
        if (need_r > x_rows) {
            if (x_scale) cudaFree(x_scale);
            if (x_sum) cudaFree(x_sum);
            x_scale = nullptr;
            x_sum = nullptr;
            x_rows = 0;
            const size_t alloc_r = std::max(need_r, (size_t) 16384);
            if (cudaMalloc(&x_scale, alloc_r * sizeof(float)) != cudaSuccess) return false;
            if (cudaMalloc(&x_sum, alloc_r * sizeof(int32_t)) != cudaSuccess) return false;
            x_rows = alloc_r;
        }
        (void) s;
        return true;
    }

    bool ensure_x(size_t rows, size_t k_words, cudaStream_t s) {
        return ensure_x_words_rows(rows * k_words, rows, s);
    }

    bool ensure_x_tok(size_t rows, size_t k_words) {
        const size_t need_w = rows * k_words;
        if (need_w > xq_tok_w) {
            if (xq_tok) cudaFree(xq_tok);
            xq_tok = nullptr;
            xq_tok_w = 0;
            const size_t alloc_w = std::max(need_w, (size_t) 4096u * 1280u);
            if (cudaMalloc(&xq_tok, alloc_w * sizeof(int32_t)) != cudaSuccess) return false;
            xq_tok_w = alloc_w;
        }
        if (rows > x_tok_rows) {
            if (xs_tok) cudaFree(xs_tok);
            if (xm_tok) cudaFree(xm_tok);
            xs_tok = nullptr;
            xm_tok = nullptr;
            x_tok_rows = 0;
            const size_t alloc_r = std::max(rows, (size_t) 8192);
            if (cudaMalloc(&xs_tok, alloc_r * sizeof(float)) != cudaSuccess) return false;
            if (cudaMalloc(&xm_tok, alloc_r * sizeof(int32_t)) != cudaSuccess) return false;
            x_tok_rows = alloc_r;
        }
        return true;
    }

    bool ensure_splitk(size_t slabs, size_t max_t, size_t max_ks, cudaStream_t s) {
        const size_t need_a = slabs * max_ks * max_t * 128u;
        if (need_a > acc_elems) {
            if (acc_i32) cudaFree(acc_i32);
            acc_i32 = nullptr;
            acc_elems = 0;
            const size_t alloc_a = std::max(need_a, (size_t) 1 << 21);
            if (cudaMalloc(&acc_i32, alloc_a * sizeof(int32_t)) != cudaSuccess) return false;
            acc_elems = alloc_a;
        }
        if (slabs > done_elems) {
            if (done_cnt) cudaFree(done_cnt);
            done_cnt = nullptr;
            done_elems = 0;
            const size_t alloc_d = std::max(slabs, (size_t) 16384);
            if (cudaMalloc(&done_cnt, alloc_d * sizeof(uint32_t)) != cudaSuccess) return false;
            if (cudaMemsetAsync(done_cnt, 0, alloc_d * sizeof(uint32_t), s) != cudaSuccess) return false;
            done_elems = alloc_d;
        }
        return true;
    }

    void free_all() {
        if (dev >= 0) cudaSetDevice(dev);
        if (xq)       { cudaFree(xq);       xq = nullptr; }
        if (x_scale)  { cudaFree(x_scale);  x_scale = nullptr; }
        if (x_sum)    { cudaFree(x_sum);    x_sum = nullptr; }
        if (acc_i32)  { cudaFree(acc_i32);  acc_i32 = nullptr; }
        if (done_cnt) { cudaFree(done_cnt); done_cnt = nullptr; }
        if (moe_part) { cudaFree(moe_part); moe_part = nullptr; }
        if (xq_tok)     { cudaFree(xq_tok);     xq_tok = nullptr; }
        if (xs_tok)     { cudaFree(xs_tok);     xs_tok = nullptr; }
        if (xm_tok)     { cudaFree(xm_tok);     xm_tok = nullptr; }
        if (set_tiles)  { cudaFree(set_tiles);  set_tiles = nullptr; }
        if (set_ntiles) { cudaFree(set_ntiles); set_ntiles = nullptr; }
        xq_words = x_rows = acc_elems = done_elems = moe_part_n = xq_tok_w = x_tok_rows = set_tiles_n = 0;
    }
};

struct ScratchKey {
    int dev;
    cudaStream_t st;
    bool operator==(const ScratchKey& o) const { return dev == o.dev && st == o.st; }
};
struct ScratchHash {
    size_t operator()(const ScratchKey& k) const {
        return std::hash<uint64_t>{}(((uint64_t) (uint32_t) k.dev << 32) ^ (uintptr_t) k.st);
    }
};

std::mutex g_scr_mu;
std::unordered_map<ScratchKey, StreamScratch*, ScratchHash> g_scr;

StreamScratch* get_scratch(cudaStream_t s) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return nullptr;
    const ScratchKey key{dev, s};
    std::lock_guard<std::mutex> lk(g_scr_mu);
    auto it = g_scr.find(key);
    if (it != g_scr.end()) return it->second;
    auto* sc = new StreamScratch();
    sc->dev = dev;
    cudaDeviceGetAttribute(&sc->sm_count, cudaDevAttrMultiProcessorCount, dev);
    cudaDeviceGetAttribute(&sc->cc_major, cudaDevAttrComputeCapabilityMajor, dev);
    if (sc->sm_count <= 0) sc->sm_count = 36;
    const char* opt = std::getenv("MAYA_DS4_FITQ_SINGLE_ROW");
    if (opt && opt[0] == '1' && opt[1] == '\0') {
#if !defined(MAYA_USE_HIP)
        int minor = -1;
        sc->single_row = sc->cc_major == 7 && sc->sm_count == 80 &&
                         cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                         minor == 0;
#endif
        if (!sc->single_row)
            std::fprintf(stderr, "ds4_fitq: MAYA_DS4_FITQ_SINGLE_ROW requires CUDA sm_70 with 80 SMs, using default kernels\n");
    }
    g_scr.emplace(key, sc);
    return sc;
}

// ---------------------------------------------------------------------------
// Device FITQ 1.0 primitives (bit-exact to FITQ 1.0 §6-7)

__device__ __forceinline__ float d_inv_sqrt_pow2(int32_t block) {
    int32_t p = 0;
    for (int32_t b = block; b > 1; b >>= 1) ++p;
    const uint32_t base = (p & 1) ? 0x3f3504f3u : 0x3f800000u;
    const uint32_t bits = base - ((uint32_t) (p >> 1) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float d_fp16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ uint32_t d_syav_step(uint32_t x, int32_t step) {
    constexpr uint32_t k0 = 0x229C08B7u, k1 = 0x1721C301u, k2 = 0x1CBE79B1u, k3 = 0xEF93FDEDu;
    const uint32_t k = (step & 2) ? ((step & 1) ? k3 : k2) : ((step & 1) ? k1 : k0);
    const uint32_t p = x * k;
    return (p & 0x87878787u) * 0x11u + p;
}

__device__ __forceinline__ uint32_t d_split_k0(int32_t step) {
    constexpr uint32_t k0 = 0xA4B0A0D3u, k1 = 0x56A38BFBu, k2 = 0x67BC822Du, k3 = 0xED744423u;
    return (step & 2) ? ((step & 1) ? k3 : k2) : ((step & 1) ? k1 : k0);
}

__device__ __forceinline__ uint32_t d_split_k1(int32_t step) {
    constexpr uint32_t k0 = 0xCA260199u, k1 = 0xE0A3BAE7u, k2 = 0x30541CA5u, k3 = 0x6764AA37u;
    return (step & 2) ? ((step & 1) ? k3 : k2) : ((step & 1) ? k1 : k0);
}

__device__ __forceinline__ uint32_t d_split_fine(const uint32_t* wf, int32_t step, int fine_bits) {
    if (fine_bits == 2) return (__ldg(wf + (step >> 2)) >> ((step & 3) << 1)) & 0x03030303u;
    if (fine_bits == 4) return (__ldg(wf + (step >> 1)) >> ((step & 1) << 2)) & 0x0F0F0F0Fu;
    const uint32_t* grp = wf + 3 * (step >> 3);
    const int32_t   sub = step & 7;
    if (sub < 6) return (__ldg(grp + (sub >> 1)) >> ((sub & 1) ? 3 : 0)) & 0x07070707u;
    if (sub == 6) return ((__ldg(grp + 0) >> 6) & 0x03030303u) | ((__ldg(grp + 1) >> 4) & 0x04040404u);
    return ((__ldg(grp + 1) >> 7) & 0x01010101u) | ((__ldg(grp + 2) >> 5) & 0x06060606u);
}

// Decode ONE step (4 consecutive uint8 weights packed into uint32) from a 16x16 FITQ tile (or plain8 strip).
// Zero SMEM, branchless circular bit extraction using __funnelshift_l!
template <int8_t Code>
__device__ __forceinline__ uint32_t d_decode_tile_step(const uint8_t* tile_ptr, int32_t step) {
    const uint32_t* w = reinterpret_cast<const uint32_t*>(tile_ptr);
    if constexpr (Code == 0) {
        // t2: kS=8, W=16, total=512
        const int32_t start = ((step + 1) * 8 - 32) & 511;
        const int32_t wi = start >> 5, bo = start & 31;
        const uint32_t x = __funnelshift_l(__ldg(w + ((wi + 1) & 15)), __ldg(w + wi), bo);
        return d_syav_step(x, step);
    } else if constexpr (Code == 1) {
        // t2p5: kS=10, W=20, total=640
        int32_t start = (step + 1) * 10 - 32;
        if (start < 0) start += 640;
        const int32_t wi = start >> 5, bo = start & 31;
        const int32_t wn = (wi + 1 == 20) ? 0 : (wi + 1);
        const uint32_t x = __funnelshift_l(__ldg(w + wn), __ldg(w + wi), bo);
        return d_syav_step(x, step);
    } else if constexpr (Code == 2) {
        // t3: kS=12, W=24, total=768
        int32_t start = (step + 1) * 12 - 32;
        if (start < 0) start += 768;
        const int32_t wi = start >> 5, bo = start & 31;
        const int32_t wn = (wi + 1 == 24) ? 0 : (wi + 1);
        const uint32_t x = __funnelshift_l(__ldg(w + wn), __ldg(w + wi), bo);
        return d_syav_step(x, step);
    } else if constexpr (Code == 3) {
        // t3p5: Q2 (kS_c=6, L=24, W_c=12, bc=384) + fine 2b at w+12
        int32_t start = (step + 1) * 6 - 24;
        if (start < 0) start += 384;
        const int32_t wi = start >> 5, bo = start & 31;
        const int32_t wn = (wi + 1 == 12) ? 0 : (wi + 1);
        const uint32_t x = __funnelshift_l(__ldg(w + wn), __ldg(w + wi), bo) >> 8;
        const uint32_t a = x * d_split_k0(step);
        const uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu);
        const uint32_t fv = d_split_fine(w + 12, step, 2);
        return cv + (fv << 2);
    } else {
        // t4 (4), t5 (5), t6 (6): Q3 (kS_c=8, L=32, W_c=16, bc=512) + fine at w+16
        const int32_t start = ((step + 1) * 8 - 32) & 511;
        const int32_t wi = start >> 5, bo = start & 31;
        const uint32_t x = __funnelshift_l(__ldg(w + ((wi + 1) & 15)), __ldg(w + wi), bo);
        const uint32_t a = x * d_split_k0(step);
        const uint32_t b = x * d_split_k1(step);
        const uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu) + (b & 0x0F0F0F0Fu);
        if constexpr (Code == 4) {
            return cv + (d_split_fine(w + 16, step, 2) << 2);
        } else if constexpr (Code == 5) {
            return (cv << 2) + d_split_fine(w + 16, step, 3) * 7u;
        } else {
            return (cv << 2) + d_split_fine(w + 16, step, 4) * 3u;
        }
    }
}

// Loop-invariant per-lane tile decoder: precomputes all bit offsets, wrapped word indices,
// and syav/split multipliers ONCE before the K-loop (zero branches & zero index math in inner loop!).
// Streaming weight load:
// - sm_80..sm_99 (Ampere/Ada/Hopper): warp-coalesced __shfl_sync reads each word once -> L1::evict_first + L2::256B (+20-31% on RTX 3090!)
// - sm_100+ (Blackwell): t3 uses L1 broadcast across lanes -> plain __ldg avoids L1 eviction and L2 over-fetch!
__device__ __forceinline__ uint32_t d_ldg_w(const uint32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 1000
    uint32_t v;
    asm("ld.global.nc.L1::evict_first.L2::256B.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint32_t fitq_t5_unpack_fine(uint32_t u0, uint32_t u1, uint32_t u2, int fs) {
    if (fs < 6) {
        const uint32_t word = (fs < 2) ? u0 : ((fs < 4) ? u1 : u2);
        return (word >> ((fs & 1) ? 3 : 0)) & 0x07070707u;
    }
    if (fs == 6) return ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
    return ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
}

template <int8_t Code>
struct TileLane {
    int32_t wi0, wn0, bo0;
    int32_t wi1, wn1, bo1;
    uint32_t k0, k1;
    int32_t fw0, fw1, fsh;  // fine word offsets & shift for split codes (t3p5, t4, t5, t6)
    int32_t fs;             // step & 7 for t5

    __device__ __forceinline__ void init(int lane) {
        const int32_t s0 = lane;
        const int32_t s1 = lane + 32;
        if constexpr (Code == 0) {
            const int32_t st0 = ((s0 + 1) * 8 - 32) & 511;
            wi0 = st0 >> 5; bo0 = st0 & 31; wn0 = (wi0 + 1) & 15;
            const int32_t st1 = ((s1 + 1) * 8 - 32) & 511;
            wi1 = st1 >> 5; bo1 = st1 & 31; wn1 = (wi1 + 1) & 15;
            constexpr uint32_t km[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
            k0 = km[s0 & 3]; k1 = k0;
        } else if constexpr (Code == 1) {
            int32_t st0 = (s0 + 1) * 10 - 32; if (st0 < 0) st0 += 640;
            wi0 = st0 >> 5; bo0 = st0 & 31; wn0 = (wi0 + 1 == 20) ? 0 : (wi0 + 1);
            int32_t st1 = (s1 + 1) * 10 - 32; if (st1 < 0) st1 += 640;
            wi1 = st1 >> 5; bo1 = st1 & 31; wn1 = (wi1 + 1 == 20) ? 0 : (wi1 + 1);
            constexpr uint32_t km[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
            k0 = km[s0 & 3]; k1 = k0;
        } else if constexpr (Code == 2) {
            // t3: kS=12, W=24, total=768. s1 = s0 + 32 => +384 bits = +12 words, identical bo!
            int32_t st0 = (s0 + 1) * 12 - 32; if (st0 < 0) st0 += 768;
            wi0 = st0 >> 5; bo0 = st0 & 31; wn0 = (wi0 + 1 == 24) ? 0 : (wi0 + 1);
            wi1 = wi0 + 12; if (wi1 >= 24) wi1 -= 24;
            wn1 = (wi1 + 1 == 24) ? 0 : (wi1 + 1);
            bo1 = bo0;
            constexpr uint32_t km[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
            k0 = km[s0 & 3]; k1 = k0;
        } else if constexpr (Code == 3) {
            // t3p5: Q2 (kS_c=6, L=24, W_c=12, bc=384) + fine 2b at w+12
            int32_t st0 = (s0 + 1) * 6 - 24; if (st0 < 0) st0 += 384;
            wi0 = st0 >> 5; bo0 = st0 & 31; wn0 = (wi0 + 1 == 12) ? 0 : (wi0 + 1);
            wi1 = wi0 + 6; if (wi1 >= 12) wi1 -= 12;
            wn1 = (wi1 + 1 == 12) ? 0 : (wi1 + 1);
            bo1 = bo0;
            k0 = d_split_k0(s0); k1 = 0u;
            fw0 = 12 + (s0 >> 2); fw1 = 12 + (s1 >> 2); fsh = 2 * (s0 & 3);
        } else if constexpr (Code >= 4) {
            // t4, t5, t6: Q3 (kS_c=8, L=32, W_c=16, bc=512) + fine at w+16
            const int32_t st0 = ((s0 + 1) * 8 - 32) & 511;
            wi0 = st0 >> 5; bo0 = st0 & 31; wn0 = (wi0 + 1) & 15;
            wi1 = (wi0 + 8) & 15; wn1 = (wi1 + 1) & 15; bo1 = bo0;
            k0 = d_split_k0(s0); k1 = d_split_k1(s0);
            if constexpr (Code == 4) {
                fw0 = 16 + (s0 >> 2); fw1 = 16 + (s1 >> 2); fsh = 2 * (s0 & 3);
            } else if constexpr (Code == 5) {
                fw0 = 16 + 3 * (s0 >> 3); fw1 = 16 + 3 * (s1 >> 3); fs = s0 & 7;
            } else {
                fw0 = 16 + (s0 >> 1); fw1 = 16 + (s1 >> 1); fsh = 4 * (s0 & 1);
            }
        }
    }

    __device__ __forceinline__ void decode_pair(const uint8_t* tile_ptr, uint32_t& out0, uint32_t& out1) const {
        const uint32_t* w = reinterpret_cast<const uint32_t*>(tile_ptr);
        if constexpr (Code == 0 || Code == 1 || Code == 2) {
            const uint32_t x0 = __funnelshift_l(d_ldg_w(w + wn0), d_ldg_w(w + wi0), bo0);
            const uint32_t p0 = x0 * k0;
            out0 = (p0 & 0x87878787u) * 0x11u + p0;
            const uint32_t x1 = __funnelshift_l(d_ldg_w(w + wn1), d_ldg_w(w + wi1), bo1);
            const uint32_t p1 = x1 * k0;
            out1 = (p1 & 0x87878787u) * 0x11u + p1;
        } else if constexpr (Code == 3) {
            const uint32_t x0 = __funnelshift_l(d_ldg_w(w + wn0), d_ldg_w(w + wi0), bo0) >> 8;
            const uint32_t a0 = x0 * k0;
            const uint32_t cv0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4) & 0x0F0F0F0Fu);
            const uint32_t fv0 = (d_ldg_w(w + fw0) >> fsh) & 0x03030303u;
            out0 = cv0 + (fv0 << 2);
            const uint32_t x1 = __funnelshift_l(d_ldg_w(w + wn1), d_ldg_w(w + wi1), bo1) >> 8;
            const uint32_t a1 = x1 * k0;
            const uint32_t cv1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4) & 0x0F0F0F0Fu);
            const uint32_t fv1 = (d_ldg_w(w + fw1) >> fsh) & 0x03030303u;
            out1 = cv1 + (fv1 << 2);
        } else if constexpr (Code == 4) {
            const uint32_t x0 = __funnelshift_l(d_ldg_w(w + wn0), d_ldg_w(w + wi0), bo0);
            const uint32_t a0 = x0 * k0, b0 = x0 * k1;
            const uint32_t cv0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu);
            const uint32_t fv0 = (d_ldg_w(w + fw0) >> fsh) & 0x03030303u;
            out0 = cv0 + (fv0 << 2);
            const uint32_t x1 = __funnelshift_l(d_ldg_w(w + wn1), d_ldg_w(w + wi1), bo1);
            const uint32_t a1 = x1 * k0, b1 = x1 * k1;
            const uint32_t cv1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu);
            const uint32_t fv1 = (d_ldg_w(w + fw1) >> fsh) & 0x03030303u;
            out1 = cv1 + (fv1 << 2);
        } else if constexpr (Code == 5) {
            const uint32_t x0 = __funnelshift_l(__ldg(w + wn0), __ldg(w + wi0), bo0);
            const uint32_t a0 = x0 * k0, b0 = x0 * k1;
            const uint32_t cv0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu);
            const uint32_t fv0 = fitq_t5_unpack_fine(__ldg(w + fw0), __ldg(w + fw0 + 1), __ldg(w + fw0 + 2), fs);
            out0 = (cv0 << 2) + fv0 * 7u;
            const uint32_t x1 = __funnelshift_l(__ldg(w + wn1), __ldg(w + wi1), bo1);
            const uint32_t a1 = x1 * k0, b1 = x1 * k1;
            const uint32_t cv1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu);
            const uint32_t fv1 = fitq_t5_unpack_fine(__ldg(w + fw1), __ldg(w + fw1 + 1), __ldg(w + fw1 + 2), fs);
            out1 = (cv1 << 2) + fv1 * 7u;
        } else if constexpr (Code == 6) {
            const uint32_t x0 = __funnelshift_l(__ldg(w + wn0), __ldg(w + wi0), bo0);
            const uint32_t a0 = x0 * k0, b0 = x0 * k1;
            const uint32_t cv0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu);
            const uint32_t fv0 = (__ldg(w + fw0) >> fsh) & 0x0F0F0F0Fu;
            out0 = (cv0 << 2) + fv0 * 3u;
            const uint32_t x1 = __funnelshift_l(__ldg(w + wn1), __ldg(w + wi1), bo1);
            const uint32_t a1 = x1 * k0, b1 = x1 * k1;
            const uint32_t cv1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu);
            const uint32_t fv1 = (__ldg(w + fw1) >> fsh) & 0x0F0F0F0Fu;
            out1 = (cv1 << 2) + fv1 * 3u;
        }
    }

    // Warp-coalesced 2-tile decoder: loads 2 consecutive tiles (tp0, tp0 + tb) with 1-2 coalesced __ldg
    // instructions per lane instead of 8-12 scattered scalar __ldg loads, then broadcasts words via __shfl_sync!
    __device__ __forceinline__ void decode_pair_2(const uint8_t* tp0, int lane,
                                                  uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) const {
        const uint32_t* w = reinterpret_cast<const uint32_t*>(tp0);
        if constexpr (Code == 0) {
            // t2: 16 words/tile -> BOTH tiles (32 words = 128 B) in ONE single coalesced streaming load!
            const uint32_t w01 = d_ldg_w(w + lane);
            const uint32_t x0 = __funnelshift_l(__shfl_sync(0xFFFFFFFFu, w01, wn0), __shfl_sync(0xFFFFFFFFu, w01, wi0), bo0);
            const uint32_t p0 = x0 * k0;
            a0 = (p0 & 0x87878787u) * 0x11u + p0;
            const uint32_t x1 = __funnelshift_l(__shfl_sync(0xFFFFFFFFu, w01, wn1), __shfl_sync(0xFFFFFFFFu, w01, wi1), bo1);
            const uint32_t p1 = x1 * k0;
            a1 = (p1 & 0x87878787u) * 0x11u + p1;
            const uint32_t x2 = __funnelshift_l(__shfl_sync(0xFFFFFFFFu, w01, wn0 + 16), __shfl_sync(0xFFFFFFFFu, w01, wi0 + 16), bo0);
            const uint32_t p2 = x2 * k0;
            a2 = (p2 & 0x87878787u) * 0x11u + p2;
            const uint32_t x3 = __funnelshift_l(__shfl_sync(0xFFFFFFFFu, w01, wn1 + 16), __shfl_sync(0xFFFFFFFFu, w01, wi1 + 16), bo1);
            const uint32_t p3 = x3 * k0;
            a3 = (p3 & 0x87878787u) * 0x11u + p3;
        } else if constexpr (Code == 1 || Code == 2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
            // On Blackwell (sm_100+), 96B/80B tiles are faster via direct L1-broadcast streaming loads than 8x __shfl_sync
            decode_pair(tp0, a0, a1);
            decode_pair(tp0 + ((Code == 1) ? 80u : 96u), a2, a3);
#else
            // On Ampere/Ada/Hopper, 2 coalesced loads + __shfl_sync cuts LSU pressure 4x (+23% on RTX 3090!)
            constexpr int W = (Code == 1) ? 20 : 24;
            const uint32_t w0 = (lane < W) ? d_ldg_w(w + lane) : 0u;
            const uint32_t w1 = (lane < W) ? d_ldg_w(w + W + lane) : 0u;
            const uint32_t x0 = __funnelshift_l(__shfl_sync(0xFFFFFFFFu, w0, wn0), __shfl_sync(0xFFFFFFFFu, w0, wi0), bo0);
            const uint32_t p0 = x0 * k0;
            a0 = (p0 & 0x87878787u) * 0x11u + p0;
            const uint32_t x1 = __funnelshift_l(__shfl_sync(0xFFFFFFFFu, w0, wn1), __shfl_sync(0xFFFFFFFFu, w0, wi1), bo1);
            const uint32_t p1 = x1 * k0;
            a1 = (p1 & 0x87878787u) * 0x11u + p1;
            const uint32_t x2 = __funnelshift_l(__shfl_sync(0xFFFFFFFFu, w1, wn0), __shfl_sync(0xFFFFFFFFu, w1, wi0), bo0);
            const uint32_t p2 = x2 * k0;
            a2 = (p2 & 0x87878787u) * 0x11u + p2;
            const uint32_t x3 = __funnelshift_l(__shfl_sync(0xFFFFFFFFu, w1, wn1), __shfl_sync(0xFFFFFFFFu, w1, wi1), bo1);
            const uint32_t p3 = x3 * k0;
            a3 = (p3 & 0x87878787u) * 0x11u + p3;
#endif
        } else if constexpr (Code == 3) {
            // t3p5: 28 words/tile -> 2 coalesced loads instead of 12 scattered loads!
            const uint32_t w0 = (lane < 28) ? d_ldg_w(w + lane) : 0u;
            const uint32_t w1 = (lane < 28) ? d_ldg_w(w + 28 + lane) : 0u;
            const uint32_t x0 = __funnelshift_l(__shfl_sync(0xFFFFFFFFu, w0, wn0), __shfl_sync(0xFFFFFFFFu, w0, wi0), bo0) >> 8;
            const uint32_t p0 = x0 * k0;
            const uint32_t cv0 = (p0 & 0x0F0F0F0Fu) + ((p0 >> 4) & 0x0F0F0F0Fu);
            const uint32_t fv0 = (__shfl_sync(0xFFFFFFFFu, w0, fw0) >> fsh) & 0x03030303u;
            a0 = cv0 + (fv0 << 2);
            const uint32_t x1 = __funnelshift_l(__shfl_sync(0xFFFFFFFFu, w0, wn1), __shfl_sync(0xFFFFFFFFu, w0, wi1), bo1) >> 8;
            const uint32_t p1 = x1 * k0;
            const uint32_t cv1 = (p1 & 0x0F0F0F0Fu) + ((p1 >> 4) & 0x0F0F0F0Fu);
            const uint32_t fv1 = (__shfl_sync(0xFFFFFFFFu, w0, fw1) >> fsh) & 0x03030303u;
            a1 = cv1 + (fv1 << 2);
            const uint32_t x2 = __funnelshift_l(__shfl_sync(0xFFFFFFFFu, w1, wn0), __shfl_sync(0xFFFFFFFFu, w1, wi0), bo0) >> 8;
            const uint32_t p2 = x2 * k0;
            const uint32_t cv2 = (p2 & 0x0F0F0F0Fu) + ((p2 >> 4) & 0x0F0F0F0Fu);
            const uint32_t fv2 = (__shfl_sync(0xFFFFFFFFu, w1, fw0) >> fsh) & 0x03030303u;
            a2 = cv2 + (fv2 << 2);
            const uint32_t x3 = __funnelshift_l(__shfl_sync(0xFFFFFFFFu, w1, wn1), __shfl_sync(0xFFFFFFFFu, w1, wi1), bo1) >> 8;
            const uint32_t p3 = x3 * k0;
            const uint32_t cv3 = (p3 & 0x0F0F0F0Fu) + ((p3 >> 4) & 0x0F0F0F0Fu);
            const uint32_t fv3 = (__shfl_sync(0xFFFFFFFFu, w1, fw1) >> fsh) & 0x03030303u;
            a3 = cv3 + (fv3 << 2);
        } else if constexpr (Code == 4) {
            // t4: 32 words/tile = 128 B = 1 exact cache line! 2 coalesced loads instead of 12 scattered loads!
            const uint32_t w0 = d_ldg_w(w + lane);
            const uint32_t w1 = d_ldg_w(w + 32 + lane);
            const uint32_t x0 = __funnelshift_l(__shfl_sync(0xFFFFFFFFu, w0, wn0), __shfl_sync(0xFFFFFFFFu, w0, wi0), bo0);
            const uint32_t m0a = x0 * k0, m0b = x0 * k1;
            const uint32_t cv0 = (m0a & 0x0F0F0F0Fu) + ((m0a >> 4) & 0x0F0F0F0Fu) + (m0b & 0x0F0F0F0Fu);
            const uint32_t fv0 = (__shfl_sync(0xFFFFFFFFu, w0, fw0) >> fsh) & 0x03030303u;
            a0 = cv0 + (fv0 << 2);
            const uint32_t x1 = __funnelshift_l(__shfl_sync(0xFFFFFFFFu, w0, wn1), __shfl_sync(0xFFFFFFFFu, w0, wi1), bo1);
            const uint32_t m1a = x1 * k0, m1b = x1 * k1;
            const uint32_t cv1 = (m1a & 0x0F0F0F0Fu) + ((m1a >> 4) & 0x0F0F0F0Fu) + (m1b & 0x0F0F0F0Fu);
            const uint32_t fv1 = (__shfl_sync(0xFFFFFFFFu, w0, fw1) >> fsh) & 0x03030303u;
            a1 = cv1 + (fv1 << 2);
            const uint32_t x2 = __funnelshift_l(__shfl_sync(0xFFFFFFFFu, w1, wn0), __shfl_sync(0xFFFFFFFFu, w1, wi0), bo0);
            const uint32_t m2a = x2 * k0, m2b = x2 * k1;
            const uint32_t cv2 = (m2a & 0x0F0F0F0Fu) + ((m2a >> 4) & 0x0F0F0F0Fu) + (m2b & 0x0F0F0F0Fu);
            const uint32_t fv2 = (__shfl_sync(0xFFFFFFFFu, w1, fw0) >> fsh) & 0x03030303u;
            a2 = cv2 + (fv2 << 2);
            const uint32_t x3 = __funnelshift_l(__shfl_sync(0xFFFFFFFFu, w1, wn1), __shfl_sync(0xFFFFFFFFu, w1, wi1), bo1);
            const uint32_t m3a = x3 * k0, m3b = x3 * k1;
            const uint32_t cv3 = (m3a & 0x0F0F0F0Fu) + ((m3a >> 4) & 0x0F0F0F0Fu) + (m3b & 0x0F0F0F0Fu);
            const uint32_t fv3 = (__shfl_sync(0xFFFFFFFFu, w1, fw1) >> fsh) & 0x03030303u;
            a3 = cv3 + (fv3 << 2);
        } else {
            decode_pair(tp0, a0, a1);
            decode_pair(tp0 + ((Code == 5) ? 160u : 192u), a2, a3);
        }
    }
};

// Direct L1-broadcast tile pair decoder (fallback wrapper)
template <int8_t Code>
__device__ __forceinline__ void d_decode_tile_pair(const uint8_t* tile_ptr, int lane, uint32_t& out0, uint32_t& out1) {
    out0 = d_decode_tile_step<Code>(tile_ptr, lane);
    out1 = d_decode_tile_step<Code>(tile_ptr, lane + 32);
}

// Fast warp-shuffle + bit-shift FWHT over 128 elements (1 element per thread, 128 threads = 4 warps).
// Stages 1, 2, 4, 8, 16 run purely in registers via __shfl_xor_sync (ZERO SMEM, ZERO barriers, ZERO divides!).
// Only stages 32 (if blk >= 64) and 64 (if blk >= 128) touch s_f[128].
__device__ __forceinline__ float d_fwht128_reg(int tid, float v, float* s_f, int blk) {
    #pragma unroll
    for (int h = 1; h <= 16; h <<= 1) {
        if (h < blk) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v, h);
            v = (tid & h) ? (o - v) : (v + o);
        }
    }
    if (blk >= 64) {
        s_f[tid] = v;
        __syncthreads();
        const float o32 = s_f[tid ^ 32];
        v = (tid & 32) ? (o32 - v) : (v + o32);
        if (blk >= 128) {
            __syncthreads();
            s_f[tid] = v;
            __syncthreads();
            const float o64 = s_f[tid ^ 64];
            v = (tid & 64) ? (o64 - v) : (v + o64);
        }
    }
    return v;
}

__device__ __forceinline__ size_t d_tile_bytes(int8_t code) {
    constexpr uint8_t kW[7] = {16, 20, 24, 28, 32, 40, 48};
    return (size_t) kW[code] * 4u;
}

__device__ __forceinline__ int32_t d_dp4a_u8s8(uint32_t u, uint32_t s, int32_t acc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    int32_t out;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(u), "r"(s), "r"(acc));
    return out;
#else
    const int32_t u0 = (int32_t) (u & 0xFFu),         u1 = (int32_t) ((u >> 8) & 0xFFu),
                  u2 = (int32_t) ((u >> 16) & 0xFFu), u3 = (int32_t) ((u >> 24) & 0xFFu);
    const int32_t s0 = (int32_t) (int8_t) (s & 0xFFu),         s1 = (int32_t) (int8_t) ((s >> 8) & 0xFFu),
                  s2 = (int32_t) (int8_t) ((s >> 16) & 0xFFu), s3 = (int32_t) (int8_t) ((s >> 24) & 0xFFu);
    return acc + u0 * s0 + u1 * s1 + u2 * s2 + u3 * s3;
#endif
}

// Warp-synchronous INT8 IMMA (sm_80+): D[16x8 s32] = A[16x32 u8] * B[32x8 s8] + C[16x8 s32]
__device__ __forceinline__ void d_imma_m16n8k32(int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
                                                uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1,
                                                int32_t c0, int32_t c1, int32_t c2, int32_t c3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(c0), "r"(c1), "r"(c2), "r"(c3));
#else
    // Portable fallback for < sm_80 using warp shuffles + dp4a.u32.s32
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = t << 1;
    const int n1 = n0 + 1;
    int32_t s0 = c0, s1 = c1, s2 = c2, s3 = c3;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t aa0  = __shfl_sync(0xFFFFFFFFu, a0, (g << 2) | k);
        const uint32_t aa1  = __shfl_sync(0xFFFFFFFFu, a1, (g << 2) | k);
        const uint32_t aa2  = __shfl_sync(0xFFFFFFFFu, a2, (g << 2) | k);
        const uint32_t aa3  = __shfl_sync(0xFFFFFFFFu, a3, (g << 2) | k);
        const uint32_t bb00 = __shfl_sync(0xFFFFFFFFu, b0, (n0 << 2) | k);
        const uint32_t bb01 = __shfl_sync(0xFFFFFFFFu, b1, (n0 << 2) | k);
        const uint32_t bb10 = __shfl_sync(0xFFFFFFFFu, b0, (n1 << 2) | k);
        const uint32_t bb11 = __shfl_sync(0xFFFFFFFFu, b1, (n1 << 2) | k);
        s0 = d_dp4a_u8s8(aa0, bb00, s0); s0 = d_dp4a_u8s8(aa2, bb01, s0);
        s1 = d_dp4a_u8s8(aa0, bb10, s1); s1 = d_dp4a_u8s8(aa2, bb11, s1);
        s2 = d_dp4a_u8s8(aa1, bb00, s2); s2 = d_dp4a_u8s8(aa3, bb01, s2);
        s3 = d_dp4a_u8s8(aa1, bb10, s3); s3 = d_dp4a_u8s8(aa3, bb11, s3);
    }
    d0 = s0; d1 = s1; d2 = s2; d3 = s3;
#endif
}

// Fused Load + in_signs + Warp-Shuffle FWHT + Cross-Warp float4 FWHT + inv_sq + amax + float4 A8 quant!
// Fast path for 128-aligned K & aligned xr: float4/ushort4 loads + in-register 128-elem warp FWHT (h=1..64 with
// ZERO SMEM & ZERO barriers!) + float4 cross-warp butterflies (h >= 128). Cuts barriers from 7 -> 2..5!
template <typename SrcT>
__device__ __forceinline__ void d_rot_a8_row(int tid, float* s_row, const SrcT* __restrict__ xr,
                                             int K, int rot_in, const uint32_t* __restrict__ in_signs, int in_bit_off,
                                             int32_t* __restrict__ xqr, float* __restrict__ x_scale_out,
                                             int32_t* __restrict__ x_sum_out) {
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int n_warps  = blockDim.x >> 5;
    const float inv_sq = (rot_in > 1) ? d_inv_sqrt_pow2(rot_in) : 1.0f;
    float local_max = 0.0f;
    float4* s_row4 = reinterpret_cast<float4*>(s_row);

    constexpr uintptr_t kAlignMask = sizeof(SrcT) * 4u - 1u;
    const bool fast128 = ((K & 127) == 0) && (rot_in == 1 || rot_in >= 4) &&
                         ((((uintptr_t) xr) & kAlignMask) == 0u) && ((in_bit_off & 3) == 0);

    if (fast128) {
        const int n_blk128 = K >> 7;
        const bool do_pass2 = (rot_in >= 256);
        // Zero-SMEM register-only fast path when each warp holds <= 1 128-elem block and rot_in <= 128
        // (hits 100% of wo_b [K=2048, 512 thr] and experts.w2 [K=512/640, 256 thr]!)
        if (!do_pass2 && n_blk128 <= n_warps) {
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            const int i0 = (warp << 7) + (lane << 2);
            if (warp < n_blk128) {
                if constexpr (std::is_same_v<SrcT, float>) {
                    const float4 fv = __ldg(reinterpret_cast<const float4*>(xr + i0));
                    v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
                } else {
                    const ushort4 hv = __ldg(reinterpret_cast<const ushort4*>(xr + i0));
                    v0 = __half2float(__ushort_as_half(hv.x));
                    v1 = __half2float(__ushort_as_half(hv.y));
                    v2 = __half2float(__ushort_as_half(hv.z));
                    v3 = __half2float(__ushort_as_half(hv.w));
                }
                if (rot_in > 1 && in_signs != nullptr) {
                    const int b = in_bit_off + i0;
                    const uint32_t sw = __ldg(in_signs + (b >> 5)) >> (b & 31);
                    if (sw & 1u) v0 = -v0;
                    if (sw & 2u) v1 = -v1;
                    if (sw & 4u) v2 = -v2;
                    if (sw & 8u) v3 = -v3;
                }
                if (rot_in > 1) {
                    const float a0 = v0 + v1, a1 = v0 - v1;
                    const float a2 = v2 + v3, a3 = v2 - v3;
                    v0 = a0 + a2; v2 = a0 - a2;
                    v1 = a1 + a3; v3 = a1 - a3;
                    #pragma unroll
                    for (int m = 1; m <= 16; m <<= 1) {
                        if ((m << 2) < rot_in) {
                            const float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, m);
                            const float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, m);
                            const float o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, m);
                            const float o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, m);
                            if (lane & m) {
                                v0 = o0 - v0; v1 = o1 - v1; v2 = o2 - v2; v3 = o3 - v3;
                            } else {
                                v0 = v0 + o0; v1 = v1 + o1; v2 = v2 + o2; v3 = v3 + o3;
                            }
                        }
                    }
                }
                v0 *= inv_sq; v1 *= inv_sq; v2 *= inv_sq; v3 *= inv_sq;
                local_max = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            }
            __shared__ float s_red[32];
            for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
            if (lane == 0) s_red[warp] = local_max;
            __syncthreads();
            float amax = (tid < n_warps) ? s_red[tid] : 0.0f;
            if (tid < 32) {
                for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
                if (tid == 0) s_red[0] = amax;
            }
            __syncthreads();
            amax = s_red[0];
            const float sc    = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_s = amax > 0.0f ? (127.0f / amax) : 0.0f;
            fitq_pdl_trigger();
            int32_t local_sum = 0;
            if (warp < n_blk128) {
                int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
                int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
                int q2 = max(-127, min(127, __float2int_rn(v2 * inv_s)));
                int q3 = max(-127, min(127, __float2int_rn(v3 * inv_s)));
                local_sum = q0 + q1 + q2 + q3;
                xqr[i0 >> 2] = (int32_t) (((uint32_t) (uint8_t) (int8_t) q0) |
                                          (((uint32_t) (uint8_t) (int8_t) q1) << 8) |
                                          (((uint32_t) (uint8_t) (int8_t) q2) << 16) |
                                          (((uint32_t) (uint8_t) (int8_t) q3) << 24));
            }
            __shared__ int32_t s_ired[32];
            for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
            if (lane == 0) s_ired[warp] = local_sum;
            __syncthreads();
            int32_t xsum = (tid < n_warps) ? s_ired[tid] : 0;
            if (tid < 32) {
                for (int off = 16; off > 0; off >>= 1) xsum += __shfl_xor_sync(0xFFFFFFFFu, xsum, off);
                if (tid == 0) {
                    *x_scale_out = sc;
                    *x_sum_out   = xsum;
                }
            }
            return;
        }
        for (int blk = warp; blk < n_blk128; blk += n_warps) {
            const int i0 = (blk << 7) + (lane << 2);
            float v0, v1, v2, v3;
            if constexpr (std::is_same_v<SrcT, float>) {
                const float4 fv = __ldg(reinterpret_cast<const float4*>(xr + i0));
                v0 = fv.x; v1 = fv.y; v2 = fv.z; v3 = fv.w;
            } else {
                const ushort4 hv = __ldg(reinterpret_cast<const ushort4*>(xr + i0));
                v0 = __half2float(__ushort_as_half(hv.x));
                v1 = __half2float(__ushort_as_half(hv.y));
                v2 = __half2float(__ushort_as_half(hv.z));
                v3 = __half2float(__ushort_as_half(hv.w));
            }
            if (rot_in > 1 && in_signs != nullptr) {
                const int b = in_bit_off + i0;
                const uint32_t sw = __ldg(in_signs + (b >> 5)) >> (b & 31);
                if (sw & 1u) v0 = -v0;
                if (sw & 2u) v1 = -v1;
                if (sw & 4u) v2 = -v2;
                if (sw & 8u) v3 = -v3;
            }
            if (rot_in > 1) {
                // h = 1 (in-register)
                {
                    const float a0 = v0 + v1, a1 = v0 - v1;
                    const float a2 = v2 + v3, a3 = v2 - v3;
                    // h = 2 (in-register)
                    v0 = a0 + a2; v2 = a0 - a2;
                    v1 = a1 + a3; v3 = a1 - a3;
                }
                // h = 4, 8, 16, 32, 64 (warp shuffle, ZERO SMEM!)
                #pragma unroll
                for (int m = 1; m <= 16; m <<= 1) {
                    if ((m << 2) < rot_in) {
                        const float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, m);
                        const float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, m);
                        const float o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, m);
                        const float o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, m);
                        if (lane & m) {
                            v0 = o0 - v0; v1 = o1 - v1; v2 = o2 - v2; v3 = o3 - v3;
                        } else {
                            v0 = v0 + o0; v1 = v1 + o1; v2 = v2 + o2; v3 = v3 + o3;
                        }
                    }
                }
            }
            if (!do_pass2) {
                v0 *= inv_sq; v1 *= inv_sq; v2 *= inv_sq; v3 *= inv_sq;
                local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            }
            s_row4[i0 >> 2] = make_float4(v0, v1, v2, v3);
        }
        if (do_pass2) {
            __syncthreads();
            const int half_k4 = K >> 3;
            const int last_h4 = rot_in >> 3;  // (rot_in / 2) / 4
            for (int h4 = 32; h4 < last_h4; h4 <<= 1) {
                const int mask4 = h4 - 1;
                for (int p = tid; p < half_k4; p += blockDim.x) {
                    const int j0 = ((p & ~mask4) << 1) | (p & mask4);
                    const int j1 = j0 | h4;
                    const float4 u = s_row4[j0];
                    const float4 v = s_row4[j1];
                    s_row4[j0] = make_float4(u.x + v.x, u.y + v.y, u.z + v.z, u.w + v.w);
                    s_row4[j1] = make_float4(u.x - v.x, u.y - v.y, u.z - v.z, u.w - v.w);
                }
                __syncthreads();
            }
            const int mask4 = last_h4 - 1;
            for (int p = tid; p < half_k4; p += blockDim.x) {
                const int j0 = ((p & ~mask4) << 1) | (p & mask4);
                const int j1 = j0 | last_h4;
                const float4 u = s_row4[j0];
                const float4 v = s_row4[j1];
                const float4 a = make_float4((u.x + v.x) * inv_sq, (u.y + v.y) * inv_sq,
                                             (u.z + v.z) * inv_sq, (u.w + v.w) * inv_sq);
                const float4 b = make_float4((u.x - v.x) * inv_sq, (u.y - v.y) * inv_sq,
                                             (u.z - v.z) * inv_sq, (u.w - v.w) * inv_sq);
                s_row4[j0] = a;
                s_row4[j1] = b;
                const float ma = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
                const float mb = fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w)));
                local_max = fmaxf(local_max, fmaxf(ma, mb));
            }
        }
    } else {
        const int n_chunks = K >> 5;
        const bool do_pass2 = (rot_in >= 64);
        for (int ch = warp; ch < n_chunks; ch += n_warps) {
            const int i = (ch << 5) + lane;
            float v;
            if constexpr (std::is_same_v<SrcT, float>) v = __ldg(xr + i);
            else v = __half2float(__ushort_as_half(__ldg(xr + i)));
            if (rot_in > 1 && in_signs != nullptr) {
                const int b = in_bit_off + i;
                if ((__ldg(in_signs + (b >> 5)) >> (b & 31)) & 1u) v = -v;
            }
            if (rot_in > 1) {
                #pragma unroll
                for (int h = 1; h <= 16; h <<= 1) {
                    if (h < rot_in) {
                        const float o = __shfl_xor_sync(0xFFFFFFFFu, v, h);
                        v = (lane & h) ? (o - v) : (v + o);
                    }
                }
            }
            if (!do_pass2) {
                v *= inv_sq;
                local_max = fmaxf(local_max, fabsf(v));
            }
            s_row[i] = v;
        }
        if (do_pass2) {
            __syncthreads();
            const int half_k = K >> 1;
            const int last_h = rot_in >> 1;
            for (int h = 32; h < last_h; h <<= 1) {
                const int mask = h - 1;
                for (int p = tid; p < half_k; p += blockDim.x) {
                    const int i0 = ((p & ~mask) << 1) | (p & mask);
                    const float u = s_row[i0];
                    const float v = s_row[i0 | h];
                    s_row[i0]     = u + v;
                    s_row[i0 | h] = u - v;
                }
                __syncthreads();
            }
            const int mask = last_h - 1;
            for (int p = tid; p < half_k; p += blockDim.x) {
                const int i0 = ((p & ~mask) << 1) | (p & mask);
                const float u = s_row[i0];
                const float v = s_row[i0 | last_h];
                const float a = (u + v) * inv_sq;
                const float b = (u - v) * inv_sq;
                s_row[i0]          = a;
                s_row[i0 | last_h] = b;
                local_max = fmaxf(local_max, fmaxf(fabsf(a), fabsf(b)));
            }
        }
    }

    // Block-wide amax reduction (also synchronizes SMEM writes before quantize!)
    __shared__ float s_red[32];
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    if (lane == 0) s_red[warp] = local_max;
    __syncthreads();
    float amax = (tid < n_warps) ? s_red[tid] : 0.0f;
    if (tid < 32) {
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        if (tid == 0) s_red[0] = amax;
    }
    __syncthreads();
    amax = s_red[0];

    const float sc    = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_s = amax > 0.0f ? (127.0f / amax) : 0.0f;
    fitq_pdl_trigger();

    // Vectorized float4 SMEM load -> 4x int8 pack -> 1 int32 store
    int32_t local_sum = 0;
    const int kw = K >> 2;
    for (int w = tid; w < kw; w += blockDim.x) {
        const float4 sv = s_row4[w];
        int q0 = max(-127, min(127, __float2int_rn(sv.x * inv_s)));
        int q1 = max(-127, min(127, __float2int_rn(sv.y * inv_s)));
        int q2 = max(-127, min(127, __float2int_rn(sv.z * inv_s)));
        int q3 = max(-127, min(127, __float2int_rn(sv.w * inv_s)));
        local_sum += q0 + q1 + q2 + q3;
        xqr[w] = (int32_t) (((uint32_t) (uint8_t) (int8_t) q0) |
                            (((uint32_t) (uint8_t) (int8_t) q1) << 8) |
                            (((uint32_t) (uint8_t) (int8_t) q2) << 16) |
                            (((uint32_t) (uint8_t) (int8_t) q3) << 24));
    }

    __shared__ int32_t s_ired[32];
    for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
    if (lane == 0) s_ired[warp] = local_sum;
    __syncthreads();
    int32_t xsum = (tid < n_warps) ? s_ired[tid] : 0;
    if (tid < 32) {
        for (int off = 16; off > 0; off >>= 1) xsum += __shfl_xor_sync(0xFFFFFFFFu, xsum, off);
        if (tid == 0) {
            *x_scale_out = sc;
            *x_sum_out   = xsum;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 1: Input rotation (in_signs + FWHT rot_in <= 4096) + A8 quantization -> packed int32_t xq[rows][K/4]
template <typename SrcT>
__global__ void fitq_rot_a8_kernel(const SrcT* __restrict__ x, int ldx, const int* __restrict__ row_idx,
                                   int nrows, int K, int rot_in, const uint32_t* __restrict__ in_signs,
                                   int in_bit_off, int32_t* __restrict__ xq, float* __restrict__ x_scale,
                                   int32_t* __restrict__ x_sum) {
    extern __shared__ float s_buf[];
    const int r = blockIdx.x;
    if (r >= nrows) return;
    fitq_pdl_wait();
    const int src_r = row_idx ? row_idx[r] : r;
    const SrcT* xr = x + (size_t) src_r * (size_t) ldx;
    d_rot_a8_row<SrcT>(threadIdx.x, s_buf, xr, K, rot_in, in_signs, in_bit_off,
                       xq + (size_t) r * (size_t) (K >> 2), x_scale + r, x_sum + r);
}

// Batched F32 -> FWHT + int8 quantization for homogeneous multi-job mv (e.g. wo_a slices)
struct FitqRotBatch {
    const float* xf[16];
    const uint32_t* in_signs[16];
    int in_bit_off[16];
};

__global__ void fitq_rot_a8_batch_kernel(FitqRotBatch batch, int ldx, int T, int K, int rot_in,
                                         int32_t* __restrict__ xq, float* __restrict__ x_scale,
                                         int32_t* __restrict__ x_sum) {
    extern __shared__ float s_buf[];
    const int r  = blockIdx.x;
    const int ji = blockIdx.y;
    if (r >= T) return;
    fitq_pdl_wait();
    const int dst_r = ji * T + r;
    const float* xr = batch.xf[ji] + (size_t) r * (size_t) ldx;
    d_rot_a8_row<float>(threadIdx.x, s_buf, xr, K, rot_in, batch.in_signs[ji], batch.in_bit_off[ji],
                        xq + (size_t) dst_r * (size_t) (K >> 2), x_scale + dst_r, x_sum + dst_r);
}

// ---------------------------------------------------------------------------
// Shared epilogue helper: finalize 128 rows (or remaining rows < 128) for one token t
// from exact int32 dot sums acc128[0..127] in SMEM -> apply (acc - 128*xsum - centre_s8*xsum)*unit*xs*s_row
// -> FWHT(rot_out <= 128) -> out_signs -> write y[r] (with optional beta/alpha).
// Called by 128 threads (tid = 0..127), all threads active!
__device__ __forceinline__ float d_finalize_slab128_val(int tid, float* s_f, int32_t acc_val, int r0, int n_rem,
                                                        int8_t code, float unit, int32_t centre256, int rot_out,
                                                        const uint16_t* s_row, const uint32_t* out_signs, int out_bit_off,
                                                        float x_scale, int32_t x_sum) {
    float v = 0.0f;
    if (tid < n_rem) {
        const float centre_s8 = (code == kPlain8 ? 128.0f : ((float) centre256 * (1.0f / 256.0f))) - 128.0f;
        const float u         = (code == kPlain8 ? 1.0f : unit);
        const float sr        = d_fp16_to_f32(__ldg(s_row + r0 + tid));
        v = ((float) (acc_val - 128 * x_sum) - centre_s8 * (float) x_sum) * (u * x_scale * sr);
    }
    if (rot_out > 1) {
        v = d_fwht128_reg(tid, v, s_f, rot_out) * d_inv_sqrt_pow2(rot_out);
        if (tid < n_rem && out_signs != nullptr) {
            const int b = out_bit_off + r0 + tid;
            if ((__ldg(out_signs + (b >> 5)) >> (b & 31)) & 1u) v = -v;
        }
    }
    return v;
}

__device__ __forceinline__ void d_finalize_slab128(int tid, float* s_f, int32_t acc_val, int r0, int n_rem,
                                                   int8_t code, float unit, int32_t centre256, int rot_out,
                                                   const uint16_t* s_row, const uint32_t* out_signs, int out_bit_off,
                                                   float x_scale, int32_t x_sum, float alpha, float beta, float* y_row) {
    float v = d_finalize_slab128_val(tid, s_f, acc_val, r0, n_rem, code, unit, centre256, rot_out,
                                     s_row, out_signs, out_bit_off, x_scale, x_sum);
    if (tid < n_rem) {
        v *= alpha;
        if (beta != 0.0f) v += beta * y_row[r0 + tid];
        y_row[r0 + tid] = v;
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Dense / Verify INT8 IMMA GEMV (T <= 16, split-K supported)
// Block: 128 threads (4 warps), covers one 128-row slab (8 strips of 16 rows).
// Each warp processes 2 strips (32 rows), computing TN = (T <= 8 ? 1 : 2) N-tiles of 8 tokens per K-chunk of 32!
// Grid: (n_slabs, ks, 1).
template <int8_t Code, int TN>
__global__ __launch_bounds__(128) void fitq_imma_mv_kernel(const uint8_t* __restrict__ streams,
                                                           const uint16_t* __restrict__ s_row,
                                                           const uint32_t* __restrict__ out_signs,
                                                           int out_bit_off, int N, int K, int rot_out,
                                                           float unit, int32_t centre256,
                                                           const int32_t* __restrict__ xq,
                                                           const float* __restrict__ x_scale,
                                                           const int32_t* __restrict__ x_sum,
                                                           int T, float alpha, float beta,
                                                           float* __restrict__ y, size_t y_cs,
                                                           int ks, int32_t* __restrict__ acc_i32,
                                                           uint32_t* __restrict__ done_cnt) {
    const int slab = blockIdx.x;
    const int sp   = blockIdx.y;
    const int r0   = slab * 128;
    if (r0 >= N) return;
    const int n_rem = min(128, N - r0);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;  // 0..7 (row within 8-row half, or token within 8-tok tile)
    const int t4   = lane & 3;   // 0..3 (4-byte word within 16-col tile)

    const int kw      = K >> 2;
    const int tiles_k = K >> 4;
    const int pairs_k = tiles_k >> 1;  // K / 32 (each MMA step covers 32 cols = 2 tiles of 16)
    const int p_begin = (pairs_k * sp) / ks;
    const int p_end   = (pairs_k * (sp + 1)) / ks;

    const size_t tb   = (Code == kPlain8) ? 0u : d_tile_bytes(Code);
    const size_t sstr = (Code == kPlain8) ? ((size_t) K * 16u) : ((size_t) tiles_k * tb);

    // Each warp owns 2 strips: strip0 = warp*2, strip1 = warp*2 + 1
    int32_t c0[2][TN][4];
    #pragma unroll
    for (int st = 0; st < 2; ++st)
        #pragma unroll
        for (int nt = 0; nt < TN; ++nt)
            c0[st][nt][0] = c0[st][nt][1] = c0[st][nt][2] = c0[st][nt][3] = 0;

    const int strip_base = slab * 8 + warp * 2;
    const uint8_t* sp0 = streams + (size_t) strip_base * sstr;
    const uint8_t* sp1 = streams + (size_t) (strip_base + 1) * sstr;
    const bool has_s0  = (strip_base * 16) < N;
    const bool has_s1  = ((strip_base + 1) * 16) < N;
    TileLane<Code> tl;
    if constexpr (Code != kPlain8) tl.init(lane);
    const int32_t* xq_lane[TN];
    #pragma unroll
    for (int nt = 0; nt < TN; ++nt) {
        const int tok = nt * 8 + g;
        xq_lane[nt] = (tok < T) ? (xq + (size_t) tok * (size_t) kw + t4) : nullptr;
    }
    fitq_pdl_wait();

    for (int pk = p_begin; pk < p_end; ++pk) {
        const int tc0 = pk << 1;
        const int k0w = tc0 << 2;  // word index for col tc0*16

        // Load B fragments (activations) for up to TN*8 tokens
        uint32_t b0[TN], b1[TN];
        #pragma unroll
        for (int nt = 0; nt < TN; ++nt) {
            if (xq_lane[nt] != nullptr) {
                b0[nt] = (uint32_t) __ldg(xq_lane[nt] + k0w);
                b1[nt] = (uint32_t) __ldg(xq_lane[nt] + k0w + 4);
            } else {
                b0[nt] = 0u;
                b1[nt] = 0u;
            }
        }

        // Strip 0
        if (has_s0) {
            uint32_t a0, a1, a2, a3;
            if constexpr (Code == kPlain8) {
                const uint32_t* r_lo = reinterpret_cast<const uint32_t*>(sp0 + (size_t) g * (size_t) K + (size_t) k0w * 4u);
                const uint32_t* r_hi = reinterpret_cast<const uint32_t*>(sp0 + (size_t) (g + 8) * (size_t) K + (size_t) k0w * 4u);
                a0 = __ldg(r_lo + t4); a2 = __ldg(r_lo + 4 + t4);
                a1 = __ldg(r_hi + t4); a3 = __ldg(r_hi + 4 + t4);
            } else {
                const uint8_t* tp0 = sp0 + (size_t) tc0 * tb;
                tl.decode_pair_2(tp0, lane, a0, a1, a2, a3);
            }
            #pragma unroll
            for (int nt = 0; nt < TN; ++nt) {
                d_imma_m16n8k32(c0[0][nt][0], c0[0][nt][1], c0[0][nt][2], c0[0][nt][3],
                                a0, a1, a2, a3, b0[nt], b1[nt],
                                c0[0][nt][0], c0[0][nt][1], c0[0][nt][2], c0[0][nt][3]);
            }
        }
        // Strip 1
        if (has_s1) {
            uint32_t a0, a1, a2, a3;
            if constexpr (Code == kPlain8) {
                const uint32_t* r_lo = reinterpret_cast<const uint32_t*>(sp1 + (size_t) g * (size_t) K + (size_t) k0w * 4u);
                const uint32_t* r_hi = reinterpret_cast<const uint32_t*>(sp1 + (size_t) (g + 8) * (size_t) K + (size_t) k0w * 4u);
                a0 = __ldg(r_lo + t4); a2 = __ldg(r_lo + 4 + t4);
                a1 = __ldg(r_hi + t4); a3 = __ldg(r_hi + 4 + t4);
            } else {
                const uint8_t* tp0 = sp1 + (size_t) tc0 * tb;
                tl.decode_pair_2(tp0, lane, a0, a1, a2, a3);
            }
            #pragma unroll
            for (int nt = 0; nt < TN; ++nt) {
                d_imma_m16n8k32(c0[1][nt][0], c0[1][nt][1], c0[1][nt][2], c0[1][nt][3],
                                a0, a1, a2, a3, b0[nt], b1[nt],
                                c0[1][nt][0], c0[1][nt][1], c0[1][nt][2], c0[1][nt][3]);
            }
        }
    }

    // Store warp accumulators to SMEM [TN*8][128]
    __shared__ int32_t s_acc[TN * 8][128];
    __shared__ float   s_f[128];
    __shared__ bool    s_last;

    #pragma unroll
    for (int st = 0; st < 2; ++st) {
        const int lr = warp * 32 + st * 16;
        #pragma unroll
        for (int nt = 0; nt < TN; ++nt) {
            const int tok0 = nt * 8 + (t4 << 1);
            s_acc[tok0 + 0][lr + g]     = c0[st][nt][0];
            s_acc[tok0 + 1][lr + g]     = c0[st][nt][1];
            s_acc[tok0 + 0][lr + g + 8] = c0[st][nt][2];
            s_acc[tok0 + 1][lr + g + 8] = c0[st][nt][3];
        }
    }
    __syncthreads();

    const int32_t* sk_base = nullptr;
    if (ks > 1) {
        constexpr size_t t_stride = (size_t) (TN * 8) * 128u;
        int32_t* base = acc_i32 + (size_t) slab * (size_t) ks * t_stride;
        int32_t* my_p = base + (size_t) sp * t_stride;
        for (int tok = 0; tok < T; ++tok) {
            my_p[(size_t) tok * 128u + tid] = s_acc[tok][tid];
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const uint32_t prev = atomicAdd(&done_cnt[slab], 1u);
            s_last = (prev + 1u == (uint32_t) ks);
            if (s_last) done_cnt[slab] = 0u;
        }
        __syncthreads();
        if (!s_last) return;
        sk_base = base;
    }

    fitq_pdl_trigger();
    for (int tok = 0; tok < T; ++tok) {
        int32_t acc_v = s_acc[tok][tid];
        if (ks > 1) {
            constexpr size_t t_stride = (size_t) (TN * 8) * 128u;
            for (int p = 0; p < ks; ++p) {
                if (p == sp) continue;
                acc_v += *reinterpret_cast<const volatile int32_t*>(sk_base + (size_t) p * t_stride + (size_t) tok * 128u + tid);
            }
        }
        d_finalize_slab128(tid, s_f, acc_v, r0, n_rem,
                           Code, unit, centre256, rot_out, s_row, out_signs, out_bit_off,
                           x_scale[tok], x_sum[tok], alpha, beta, y + (size_t) tok * y_cs);
        if (rot_out >= 64 && tok + 1 < T) __syncthreads();
    }
}

// Batched multi-job IMMA GEMV (homogeneous N, K, Code, T — e.g. wo_a slices in 1 launch!)
// Grid: (n_slabs, n_jobs, ks), Block: 128 threads.
struct FitqMvBatch {
    const uint8_t* streams[16];
    const uint16_t* s_row[16];
    const uint32_t* out_signs[16];
    float* y[16];
    int out_bit_off[16];
    float alpha[16];
};

template <int8_t Code, int TN>
__global__ __launch_bounds__(128) void fitq_imma_mv_batch_kernel(FitqMvBatch batch,
                                                                 int N, int K, int rot_out,
                                                                 float unit, int32_t centre256,
                                                                 const int32_t* __restrict__ xq,
                                                                 const float* __restrict__ x_scale,
                                                                 const int32_t* __restrict__ x_sum,
                                                                 int T, float beta, size_t y_cs,
                                                                 int ks, int32_t* __restrict__ acc_i32,
                                                                 uint32_t* __restrict__ done_cnt) {
    const int slab = blockIdx.x;
    const int ji   = blockIdx.y;
    const int sp   = blockIdx.z;
    const int r0   = slab * 128;
    if (r0 >= N) return;
    const int n_rem = min(128, N - r0);

    const uint8_t*  streams     = batch.streams[ji];
    const uint16_t* s_row       = batch.s_row[ji];
    const uint32_t* out_signs   = batch.out_signs[ji];
    const int       out_bit_off = batch.out_bit_off[ji];
    float*          y           = batch.y[ji];
    const float     alpha       = batch.alpha[ji];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;

    const int kw      = K >> 2;
    const int tiles_k = K >> 4;
    const int pairs_k = tiles_k >> 1;
    const int p_begin = (pairs_k * sp) / ks;
    const int p_end   = (pairs_k * (sp + 1)) / ks;

    const size_t tb   = (Code == kPlain8) ? 0u : d_tile_bytes(Code);
    const size_t sstr = (Code == kPlain8) ? ((size_t) K * 16u) : ((size_t) tiles_k * tb);

    int32_t c0[2][TN][4];
    #pragma unroll
    for (int st = 0; st < 2; ++st)
        #pragma unroll
        for (int nt = 0; nt < TN; ++nt)
            c0[st][nt][0] = c0[st][nt][1] = c0[st][nt][2] = c0[st][nt][3] = 0;

    const int strip_base = slab * 8 + warp * 2;
    const uint8_t* sp0 = streams + (size_t) strip_base * sstr;
    const uint8_t* sp1 = sp0 + sstr;
    const bool has_s0  = (strip_base * 16) < N;
    const bool has_s1  = ((strip_base + 1) * 16) < N;

    TileLane<Code> tl;
    if constexpr (Code != kPlain8) tl.init(lane);
    const int32_t* xq_j = xq + (size_t) ji * (size_t) T * (size_t) kw;
    const float*   xs_j = x_scale + (size_t) ji * (size_t) T;
    const int32_t* xm_j = x_sum + (size_t) ji * (size_t) T;
    const int32_t* xq_lane[TN];
    #pragma unroll
    for (int nt = 0; nt < TN; ++nt) {
        const int tok = nt * 8 + g;
        xq_lane[nt] = (tok < T) ? (xq_j + (size_t) tok * (size_t) kw + t4) : nullptr;
    }
    fitq_pdl_wait();

    if (has_s0 && has_s1) {
        for (int pk = p_begin; pk < p_end; ++pk) {
            const int tc0 = pk << 1;
            const int k0w = tc0 << 2;
            uint32_t b0[TN], b1[TN];
            #pragma unroll
            for (int nt = 0; nt < TN; ++nt) {
                if (xq_lane[nt] != nullptr) {
                    b0[nt] = (uint32_t) __ldg(xq_lane[nt] + k0w);
                    b1[nt] = (uint32_t) __ldg(xq_lane[nt] + k0w + 4);
                } else {
                    b0[nt] = 0u; b1[nt] = 0u;
                }
            }
            uint32_t a0, a1, a2, a3;
            tl.decode_pair_2(sp0 + (size_t) tc0 * tb, lane, a0, a1, a2, a3);
            #pragma unroll
            for (int nt = 0; nt < TN; ++nt)
                d_imma_m16n8k32(c0[0][nt][0], c0[0][nt][1], c0[0][nt][2], c0[0][nt][3],
                                a0, a1, a2, a3, b0[nt], b1[nt],
                                c0[0][nt][0], c0[0][nt][1], c0[0][nt][2], c0[0][nt][3]);
            tl.decode_pair_2(sp1 + (size_t) tc0 * tb, lane, a0, a1, a2, a3);
            #pragma unroll
            for (int nt = 0; nt < TN; ++nt)
                d_imma_m16n8k32(c0[1][nt][0], c0[1][nt][1], c0[1][nt][2], c0[1][nt][3],
                                a0, a1, a2, a3, b0[nt], b1[nt],
                                c0[1][nt][0], c0[1][nt][1], c0[1][nt][2], c0[1][nt][3]);
        }
    } else if (has_s0) {
        for (int pk = p_begin; pk < p_end; ++pk) {
            const int tc0 = pk << 1;
            const int k0w = tc0 << 2;
            uint32_t b0[TN], b1[TN];
            #pragma unroll
            for (int nt = 0; nt < TN; ++nt) {
                if (xq_lane[nt] != nullptr) {
                    b0[nt] = (uint32_t) __ldg(xq_lane[nt] + k0w);
                    b1[nt] = (uint32_t) __ldg(xq_lane[nt] + k0w + 4);
                } else {
                    b0[nt] = 0u; b1[nt] = 0u;
                }
            }
            uint32_t a0, a1, a2, a3;
            tl.decode_pair_2(sp0 + (size_t) tc0 * tb, lane, a0, a1, a2, a3);
            #pragma unroll
            for (int nt = 0; nt < TN; ++nt)
                d_imma_m16n8k32(c0[0][nt][0], c0[0][nt][1], c0[0][nt][2], c0[0][nt][3],
                                a0, a1, a2, a3, b0[nt], b1[nt],
                                c0[0][nt][0], c0[0][nt][1], c0[0][nt][2], c0[0][nt][3]);
        }
    }

    __shared__ int32_t s_acc[TN * 8][128];
    __shared__ float   s_f[128];
    __shared__ bool    s_last;

    #pragma unroll
    for (int st = 0; st < 2; ++st) {
        const int lr = warp * 32 + st * 16;
        #pragma unroll
        for (int nt = 0; nt < TN; ++nt) {
            const int tok0 = nt * 8 + (t4 << 1);
            s_acc[tok0 + 0][lr + g]     = c0[st][nt][0];
            s_acc[tok0 + 1][lr + g]     = c0[st][nt][1];
            s_acc[tok0 + 0][lr + g + 8] = c0[st][nt][2];
            s_acc[tok0 + 1][lr + g + 8] = c0[st][nt][3];
        }
    }
    __syncthreads();

    const int32_t* sk_base = nullptr;
    if (ks > 1) {
        const int slot = ji * (int) gridDim.x + slab;
        constexpr size_t t_stride = (size_t) (TN * 8) * 128u;
        int32_t* base = acc_i32 + (size_t) slot * (size_t) ks * t_stride;
        int32_t* my_p = base + (size_t) sp * t_stride;
        for (int tok = 0; tok < T; ++tok) my_p[(size_t) tok * 128u + tid] = s_acc[tok][tid];
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const uint32_t prev = atomicAdd(&done_cnt[slot], 1u);
            s_last = (prev + 1u == (uint32_t) ks);
            if (s_last) done_cnt[slot] = 0u;
        }
        __syncthreads();
        if (!s_last) return;
        sk_base = base;
    }

    fitq_pdl_trigger();
    for (int tok = 0; tok < T; ++tok) {
        int32_t acc_v = s_acc[tok][tid];
        if (ks > 1) {
            constexpr size_t t_stride = (size_t) (TN * 8) * 128u;
            for (int p = 0; p < ks; ++p) {
                if (p == sp) continue;
                acc_v += *reinterpret_cast<const volatile int32_t*>(sk_base + (size_t) p * t_stride + (size_t) tok * 128u + tid);
            }
        }
        d_finalize_slab128(tid, s_f, acc_v, r0, n_rem,
                           Code, unit, centre256, rot_out, s_row, out_signs, out_bit_off,
                           xs_j[tok], xm_j[tok], alpha, beta, y + (size_t) tok * y_cs);
        if (rot_out >= 64 && tok + 1 < T) __syncthreads();
    }
}

// Fast 128-bit coalesced warp-per-row dp4a GEMV for plain8 matrices with rot_out == 1 (e.g. LM head [32320, 5120])
template <int MAX_T>
__global__ __launch_bounds__(128) void fitq_plain8_mv_kernel(const uint8_t* __restrict__ streams,
                                                             const uint16_t* __restrict__ s_row,
                                                             int N, int K,
                                                             const int32_t* __restrict__ xq,
                                                             const float* __restrict__ x_scale,
                                                             const int32_t* __restrict__ x_sum,
                                                             int T, float alpha, float beta,
                                                             float* __restrict__ y, size_t y_cs) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int k16 = K >> 4;  // K / 16 (uint4 chunks of 16 bytes)
    const uint4* wrow = reinterpret_cast<const uint4*>(streams + (size_t) row * (size_t) K);
    int32_t acc[MAX_T];
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0;
    fitq_pdl_wait();

    for (int c = lane; c < k16; c += 32) {
        const uint4 w = __ldg(wrow + c);
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < T) {
                const uint4 x = __ldg(reinterpret_cast<const uint4*>(xq + (size_t) t * (size_t) (K >> 2)) + c);
                int32_t a = acc[t];
                a = d_dp4a_u8s8(w.x, x.x, a);
                a = d_dp4a_u8s8(w.y, x.y, a);
                a = d_dp4a_u8s8(w.z, x.z, a);
                a = d_dp4a_u8s8(w.w, x.w, a);
                acc[t] = a;
            }
        }
    }

    const float sr = d_fp16_to_f32(__ldg(s_row + row));
    fitq_pdl_trigger();
    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t < T) {
            int32_t s = acc[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xFFFFFFFFu, s, off);
            if (lane == 0) {
                float v = (float) (s - 128 * x_sum[t]) * (x_scale[t] * sr) * alpha;
                float* dst = y + (size_t) t * y_cs + row;
                if (beta != 0.0f) v += beta * (*dst);
                *dst = v;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Batched Prefill INT8 IMMA GEMM (arbitrary T, BN = 32 tokens per CTA, BM = 128 rows per CTA)
// Grid: (n_slabs, ceil(T / 32), 1), Block: 128 threads (4 warps).
// Zero FP16 weight materialization; register-direct tile decode shared across 32 tokens!
template <int8_t Code>
__global__ __launch_bounds__(128) void fitq_imma_gemm_kernel(const uint8_t* __restrict__ streams,
                                                             const uint16_t* __restrict__ s_row,
                                                             const uint32_t* __restrict__ out_signs,
                                                             int out_bit_off, int N, int K, int rot_out,
                                                             float unit, int32_t centre256,
                                                             const int32_t* __restrict__ xq,
                                                             const float* __restrict__ x_scale,
                                                             const int32_t* __restrict__ x_sum,
                                                             int T, float beta,
                                                             float* __restrict__ y, size_t y_cs) {
    const int slab = blockIdx.x;
    const int t0   = blockIdx.y * 32;
    const int r0   = slab * 128;
    if (r0 >= N || t0 >= T) return;
    const int n_rem = min(128, N - r0);
    const int tn    = min(32, T - t0);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;

    const int kw      = K >> 2;
    const int tiles_k = K >> 4;
    const int pairs_k = tiles_k >> 1;
    const size_t tb   = (Code == kPlain8) ? 0u : d_tile_bytes(Code);
    const size_t sstr = (Code == kPlain8) ? ((size_t) K * 16u) : ((size_t) tiles_k * tb);

    int32_t c0[2][4][4];
    #pragma unroll
    for (int st = 0; st < 2; ++st)
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            c0[st][nt][0] = c0[st][nt][1] = c0[st][nt][2] = c0[st][nt][3] = 0;

    const int strip_base = slab * 8 + warp * 2;
    const uint8_t* sp0 = streams + (size_t) strip_base * sstr;
    const uint8_t* sp1 = streams + (size_t) (strip_base + 1) * sstr;
    const bool has_s0  = (strip_base * 16) < N;
    const bool has_s1  = ((strip_base + 1) * 16) < N;
    TileLane<Code> tl;
    if constexpr (Code != kPlain8) tl.init(lane);
    fitq_pdl_wait();

    for (int pk = 0; pk < pairs_k; ++pk) {
        const int tc0 = pk << 1;
        const int k0w = tc0 << 2;

        uint32_t b0[4], b1[4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int tok = t0 + nt * 8 + g;
            if (tok < T) {
                const int32_t* xqt = xq + (size_t) tok * (size_t) kw + k0w;
                b0[nt] = (uint32_t) __ldg(xqt + t4);
                b1[nt] = (uint32_t) __ldg(xqt + 4 + t4);
            } else {
                b0[nt] = 0u; b1[nt] = 0u;
            }
        }

        if (has_s0) {
            uint32_t a0, a1, a2, a3;
            if constexpr (Code == kPlain8) {
                const uint32_t* r_lo = reinterpret_cast<const uint32_t*>(sp0 + (size_t) g * (size_t) K + (size_t) k0w * 4u);
                const uint32_t* r_hi = reinterpret_cast<const uint32_t*>(sp0 + (size_t) (g + 8) * (size_t) K + (size_t) k0w * 4u);
                a0 = __ldg(r_lo + t4); a2 = __ldg(r_lo + 4 + t4);
                a1 = __ldg(r_hi + t4); a3 = __ldg(r_hi + 4 + t4);
            } else {
                const uint8_t* tp0 = sp0 + (size_t) tc0 * tb;
                tl.decode_pair_2(tp0, lane, a0, a1, a2, a3);
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if (nt == 0 || tn > nt * 8)
                    d_imma_m16n8k32(c0[0][nt][0], c0[0][nt][1], c0[0][nt][2], c0[0][nt][3], a0, a1, a2, a3, b0[nt], b1[nt],
                                    c0[0][nt][0], c0[0][nt][1], c0[0][nt][2], c0[0][nt][3]);
            }
        }
        if (has_s1) {
            uint32_t a0, a1, a2, a3;
            if constexpr (Code == kPlain8) {
                const uint32_t* r_lo = reinterpret_cast<const uint32_t*>(sp1 + (size_t) g * (size_t) K + (size_t) k0w * 4u);
                const uint32_t* r_hi = reinterpret_cast<const uint32_t*>(sp1 + (size_t) (g + 8) * (size_t) K + (size_t) k0w * 4u);
                a0 = __ldg(r_lo + t4); a2 = __ldg(r_lo + 4 + t4);
                a1 = __ldg(r_hi + t4); a3 = __ldg(r_hi + 4 + t4);
            } else {
                const uint8_t* tp0 = sp1 + (size_t) tc0 * tb;
                tl.decode_pair_2(tp0, lane, a0, a1, a2, a3);
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if (nt == 0 || tn > nt * 8)
                    d_imma_m16n8k32(c0[1][nt][0], c0[1][nt][1], c0[1][nt][2], c0[1][nt][3], a0, a1, a2, a3, b0[nt], b1[nt],
                                    c0[1][nt][0], c0[1][nt][1], c0[1][nt][2], c0[1][nt][3]);
            }
        }
    }

    __shared__ int32_t s_acc[32][128];
    __shared__ float   s_f[128];
    #pragma unroll
    for (int st = 0; st < 2; ++st) {
        const int lr = warp * 32 + st * 16;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int lt = nt * 8 + (t4 << 1);
            s_acc[lt + 0][lr + g]     = c0[st][nt][0];
            s_acc[lt + 1][lr + g]     = c0[st][nt][1];
            s_acc[lt + 0][lr + g + 8] = c0[st][nt][2];
            s_acc[lt + 1][lr + g + 8] = c0[st][nt][3];
        }
    }
    __syncthreads();

    fitq_pdl_trigger();
    for (int lt = 0; lt < tn; ++lt) {
        const int tok = t0 + lt;
        d_finalize_slab128(tid, s_f, s_acc[lt][tid], r0, n_rem,
                           Code, unit, centre256, rot_out, s_row, out_signs, out_bit_off,
                           x_scale[tok], x_sum[tok], 1.0f, beta, y + (size_t) tok * y_cs);
        if (rot_out >= 64 && lt + 1 < tn) __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Kernel 4: Exact row reconstruction into FP16/BF16 [N][K] (for rec_mat / cached attn)
// Step A: decode raw W_tilde[r, c] * s_row[r] + out_FWHT + out_signs -> F32 buffer,
// then in_FWHT + in_signs -> FP16/BF16.
// Simplified self-contained 1-CTA-per-row-slab (128 rows) reconstruction using rot_in + rot_out!
// For any N, K (K <= 8192): first reconstruct W~ into F32 [N, K], apply in_FWHT + in_signs per row,
// then apply out_FWHT + out_signs per col!
template <int8_t Code>
__global__ void fitq_reconstruct_inner_kernel(const uint8_t* __restrict__ streams,
                                              const uint16_t* __restrict__ s_row,
                                              int N, int K, float unit, int32_t centre256,
                                              float* __restrict__ w_f32) {
    const int strip = blockIdx.y;
    const int tc    = blockIdx.x * 4 + (threadIdx.x >> 6);
    const int r0    = strip * 16;
    const int c0    = tc * 16;
    if (r0 >= N || c0 >= K) return;
    const int tid = threadIdx.x & 63;  // 64 threads per tile (4 tiles/CTA = 256 threads) -> 1 step (4 vals) per thread
    const int rr = tid >> 2;
    const int cc = (tid & 3) << 2;
    uint32_t q4;
    if constexpr (Code == kPlain8) {
        q4 = *reinterpret_cast<const uint32_t*>(streams + (size_t) (r0 + rr) * (size_t) K + (size_t) (c0 + cc));
    } else {
        const size_t tb = d_tile_bytes(Code);
        const uint8_t* tp = streams + ((size_t) strip * (size_t) (K >> 4) + (size_t) tc) * tb;
        q4 = d_decode_tile_step<Code>(tp, tid);
    }
    const float sr     = d_fp16_to_f32(__ldg(s_row + r0 + rr));
    const float centre = (Code == kPlain8) ? 128.0f : ((float) centre256 * (1.0f / 256.0f));
    const float u      = (Code == kPlain8) ? 1.0f : unit;
    const float sc     = u * sr;
    float* dst = w_f32 + (size_t) (r0 + rr) * (size_t) K + (size_t) (c0 + cc);
    *reinterpret_cast<float4*>(dst) = make_float4(
        ((float) (q4 & 0xFFu) - centre) * sc,
        ((float) ((q4 >> 8) & 0xFFu) - centre) * sc,
        ((float) ((q4 >> 16) & 0xFFu) - centre) * sc,
        ((float) ((q4 >> 24) & 0xFFu) - centre) * sc);
}

__global__ void fitq_fwht_rows_kernel(float* __restrict__ w, int N, int K, int rot_in,
                                      const uint32_t* __restrict__ in_signs, int in_bit_off) {
    extern __shared__ float s_row[];
    const int r = blockIdx.x;
    if (r >= N || rot_in <= 1) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;
    const int n_chunks = K >> 5;
    float* wr = w + (size_t) r * (size_t) K;
    // Fused load + warp-shuffle FWHT (h=1..16)
    for (int ch = warp; ch < n_chunks; ch += n_warps) {
        const int i = (ch << 5) + lane;
        float v = wr[i];
        #pragma unroll
        for (int h = 1; h <= 16; h <<= 1) {
            if (h < rot_in) {
                const float o = __shfl_xor_sync(0xFFFFFFFFu, v, h);
                v = (lane & h) ? (o - v) : (v + o);
            }
        }
        s_row[i] = v;
    }
    __syncthreads();
    const int half_k = K >> 1;
    for (int h = 32; h < rot_in; h <<= 1) {
        const int mask = h - 1;
        for (int p = tid; p < half_k; p += blockDim.x) {
            const int i0 = ((p & ~mask) << 1) | (p & mask);
            const float u = s_row[i0];
            const float v = s_row[i0 | h];
            s_row[i0]     = u + v;
            s_row[i0 | h] = u - v;
        }
        __syncthreads();
    }
    const float inv_sq = d_inv_sqrt_pow2(rot_in);
    for (int i = tid; i < K; i += blockDim.x) {
        float v = s_row[i] * inv_sq;
        if (in_signs != nullptr) {
            const int b = in_bit_off + i;
            if ((__ldg(in_signs + (b >> 5)) >> (b & 31)) & 1u) v = -v;
        }
        wr[i] = v;
    }
}

__device__ __forceinline__ uint16_t fitq_row_bits(float v, bool bf16) {
    if (!bf16) return __half_as_ushort(__float2half(v));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat16_as_ushort(__float2bfloat16(v));
#else
    // CUDA 12.0 only declares __bfloat16_as_ushort for sm_80 and up.
    return bf16_rn(v);
#endif
}

// Coalesced 2D-tiled [blk x 32] column FWHT + FP16/BF16 cast (32x better DRAM coalescing than 1-col-per-CTA!)
// Grid: ((K + 31) / 32, N / blk, 1), Block: (32, 4, 1) = 128 threads.
__global__ void fitq_fwht_cols_cast_kernel(const float* __restrict__ w, int N, int K, int rot_out,
                                           const uint32_t* __restrict__ out_signs, int out_bit_off,
                                           uint16_t* __restrict__ dst, bool bf16) {
    __shared__ float s_tile[128][33];  // padded stride 33 -> zero bank conflicts!
    const int col0 = blockIdx.x * 32;
    const int tx   = threadIdx.x;  // 0..31 (column within tile -> coalesced!)
    const int ty   = threadIdx.y;  // 0..3
    const int col  = col0 + tx;
    const int blk  = rot_out > 1 ? rot_out : 1;
    const int r0   = blockIdx.y * blk;
    if (r0 >= N) return;
    if (rot_out <= 1) {
        if (ty == 0 && col < K) {
            const float v = w[(size_t) r0 * (size_t) K + col];
            dst[(size_t) r0 * (size_t) K + col] = fitq_row_bits(v, bf16);
        }
        return;
    }
    if (col < K) {
        for (int r = ty; r < blk; r += 4) s_tile[r][tx] = w[(size_t) (r0 + r) * (size_t) K + col];
    }
    __syncthreads();
    const int half = blk >> 1;
    for (int h = 1; h < blk; h <<= 1) {
        const int mask = h - 1;
        for (int p = ty; p < half; p += 4) {
            const int i0 = ((p & ~mask) << 1) | (p & mask);
            const float a = s_tile[i0][tx];
            const float b = s_tile[i0 | h][tx];
            s_tile[i0][tx]     = a + b;
            s_tile[i0 | h][tx] = a - b;
        }
        __syncthreads();
    }
    if (col < K) {
        const float inv_sq = d_inv_sqrt_pow2(rot_out);
        for (int r = ty; r < blk; r += 4) {
            float v = s_tile[r][tx] * inv_sq;
            if (out_signs != nullptr) {
                const int b = out_bit_off + r0 + r;
                if ((__ldg(out_signs + (b >> 5)) >> (b & 31)) & 1u) v = -v;
            }
            dst[(size_t) (r0 + r) * (size_t) K + col] = fitq_row_bits(v, bf16);
        }
    }
}

// A one-entry pass needs only column zero of the 16x8 result. Lane
// 4*g+t handles four bytes from each tile for rows g and g+8. Keep the
// usual scatter layout, where t=0 supplies column zero from c[0], c[2].
template <typename Decoder>
__device__ __forceinline__ void single_row_dot(const Decoder& tl, const uint8_t* p, int lane,
                                               uint32_t b0, uint32_t b1, int32_t* c) {
    uint32_t a0, a1, a2, a3;
    tl.decode_pair_2(p, lane, a0, a1, a2, a3);
    c[0] = d_dp4a_u8s8(a2, b1, d_dp4a_u8s8(a0, b0, c[0]));
    c[2] = d_dp4a_u8s8(a3, b1, d_dp4a_u8s8(a1, b0, c[2]));
}

// All lanes participate. Even the full 5120-term dot fits in int32
// (5120 * 255 * 127), so reducing across four lanes is exact.
__device__ __forceinline__ void single_row_reduce(int32_t* c) {
    c[0] += __shfl_xor_sync(0xFFFFFFFFu, c[0], 1);
    c[0] += __shfl_xor_sync(0xFFFFFFFFu, c[0], 2);
    c[2] += __shfl_xor_sync(0xFFFFFFFFu, c[2], 1);
    c[2] += __shfl_xor_sync(0xFFFFFFFFu, c[2], 2);
}

// ---------------------------------------------------------------------------
// Kernel 5: MoE Single-Token & Grouped-Verify INT8 IMMA Gate+Up with Fused Clamped SwiGLU!
//
// 128 threads (4 warps = 2 strips/warp -> 8 CTAs/SM, reusing b0/b1 across 4 strips: gate0/up0/gate1/up1!)
// Processes entries in register-tight 8-entry passes (c0 = 0, 8, ...) for full occupancy at T=9..16!
template <int8_t Code, bool SingleRow>
__global__ __launch_bounds__(128) void fitq_moe_gu_kernel(const unsigned long long* __restrict__ plan_ptr,
                                                          const unsigned long long* __restrict__ grp_ptr,
                                                          const int* __restrict__ grp_start,
                                                          const int* __restrict__ grp_ent,
                                                          const int* __restrict__ n_groups,
                                                          FitqExpertLayout lay, int D, int FF, float limit,
                                                          const int32_t* __restrict__ xq,
                                                          const float* __restrict__ x_scale,
                                                          const int32_t* __restrict__ x_sum,
                                                          int k_exp, float* __restrict__ h,
                                                          int ks, int32_t* __restrict__ acc_i32,
                                                          uint32_t* __restrict__ done_cnt) {
    const int slab = blockIdx.x;
    const int gi   = blockIdx.y;
    const int sp   = blockIdx.z;
    const int r0   = slab * 128;
    if (r0 >= FF) return;
    const int n_rem = min(128, FF - r0);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;

    TileLane<Code> tl;
    if constexpr (Code != kPlain8) tl.init(lane);
    fitq_pdl_wait();

    const uint8_t* blob = nullptr;
    int s0 = 0, total_cnt = 0;
    if (grp_ptr != nullptr) {
        const int ng = __ldg(n_groups);
        if (gi >= ng) return;
        const unsigned long long p = __ldg(grp_ptr + gi);
        if (p == 0ull) return;
        blob = reinterpret_cast<const uint8_t*>(p);
        s0 = __ldg(grp_start + gi);
        const int s1 = __ldg(grp_start + gi + 1);
        total_cnt = min(s1 - s0, 16);
        if (total_cnt <= 0) return;
    } else {
        if (gi >= k_exp) return;
        const unsigned long long p = __ldg(plan_ptr + gi);
        if (p == 0ull) return;
        blob = reinterpret_cast<const uint8_t*>(p);
        total_cnt = 1;
    }

    const int kw      = D >> 2;
    const int tiles_k = D >> 4;
    const int pairs_k = tiles_k >> 1;
    const int p_begin = (pairs_k * sp) / ks;
    const int p_end   = (pairs_k * (sp + 1)) / ks;
    const size_t tb   = (Code == kPlain8) ? 0u : d_tile_bytes(Code);
    const size_t sstr = (Code == kPlain8) ? ((size_t) D * 16u) : ((size_t) tiles_k * tb);

    const int strip_base = slab * 8 + warp * 2;
    const bool has_s0 = (strip_base * 16) < FF;
    const bool has_s1 = ((strip_base + 1) * 16) < FF;

    const uint8_t* g_sp0 = blob + lay.off_streams[0] + (size_t) strip_base * sstr;
    const uint8_t* g_sp1 = g_sp0 + sstr;
    const uint8_t* u_sp0 = blob + lay.off_streams[1] + (size_t) strip_base * sstr;
    const uint8_t* u_sp1 = u_sp0 + sstr;

    const uint16_t* gs_row = reinterpret_cast<const uint16_t*>(blob + lay.off_s_row[0]);
    const uint16_t* us_row = reinterpret_cast<const uint16_t*>(blob + lay.off_s_row[1]);
    const uint32_t* go_sgn = lay.off_out_signs[0] != ~size_t{0}
                                 ? reinterpret_cast<const uint32_t*>(blob + lay.off_out_signs[0]) : nullptr;
    const uint32_t* uo_sgn = lay.off_out_signs[1] != ~size_t{0}
                                 ? reinterpret_cast<const uint32_t*>(blob + lay.off_out_signs[1]) : nullptr;
    const float g_sr = (tid < n_rem) ? d_fp16_to_f32(__ldg(gs_row + r0 + tid)) : 0.0f;
    const float u_sr = (tid < n_rem) ? d_fp16_to_f32(__ldg(us_row + r0 + tid)) : 0.0f;
    const float cg8  = (Code == kPlain8 ? 128.0f : ((float) lay.centre256[0] * (1.0f / 256.0f))) - 128.0f;
    const float cu8  = (Code == kPlain8 ? 128.0f : ((float) lay.centre256[1] * (1.0f / 256.0f))) - 128.0f;
    const float ug   = (Code == kPlain8) ? 1.0f : lay.unit[0];
    const float uu   = (Code == kPlain8) ? 1.0f : lay.unit[1];
    const float isq  = (lay.rot_out[0] > 1) ? d_inv_sqrt_pow2(lay.rot_out[0]) : 1.0f;
    const bool g_neg = (lay.rot_out[0] > 1 && tid < n_rem && go_sgn != nullptr)
                           ? (((__ldg(go_sgn + ((r0 + tid) >> 5)) >> ((r0 + tid) & 31)) & 1u) != 0u) : false;
    const bool u_neg = (lay.rot_out[0] > 1 && tid < n_rem && uo_sgn != nullptr)
                           ? (((__ldg(uo_sgn + ((r0 + tid) >> 5)) >> ((r0 + tid) & 31)) & 1u) != 0u) : false;

    __shared__ int     s_ent[8];
    __shared__ int     s_tok[8];
    __shared__ int32_t sg_acc[8][128];
    __shared__ int32_t su_acc[8][128];
    __shared__ float   s_fg[128], s_fu[128];
    __shared__ bool    s_last;

    for (int c0 = 0, pass = 0; c0 < total_cnt; c0 += 8, ++pass) {
        const int cnt = min(8, total_cnt - c0);
        if (grp_ptr != nullptr) {
            if (tid < cnt) {
                const int e = __ldg(grp_ent + s0 + c0 + tid);
                s_ent[tid] = e;
                s_tok[tid] = e >> 3;
            }
        } else if (tid == 0) {
            s_ent[0] = gi;
            s_tok[0] = 0;
        }
        __syncthreads();

        const int32_t* xq_lane = (g < cnt) ? (xq + (size_t) s_tok[g] * (size_t) kw + t4) : nullptr;
        int32_t cg[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        int32_t cu[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};

        if (SingleRow && cnt == 1 && has_s0 && has_s1) {
            const int32_t* row = xq + (size_t) s_tok[0] * (size_t) kw + t4;
            for (int pk = p_begin; pk < p_end; ++pk) {
                const uint32_t b0 = (uint32_t) __ldg(row + pk * 8);
                const uint32_t b1 = (uint32_t) __ldg(row + pk * 8 + 4);
                const size_t off = (size_t) pk * 2 * tb;
                single_row_dot(tl, g_sp0 + off, lane, b0, b1, cg[0]);
                single_row_dot(tl, u_sp0 + off, lane, b0, b1, cu[0]);
                single_row_dot(tl, g_sp1 + off, lane, b0, b1, cg[1]);
                single_row_dot(tl, u_sp1 + off, lane, b0, b1, cu[1]);
            }
            single_row_reduce(cg[0]);
            single_row_reduce(cu[0]);
            single_row_reduce(cg[1]);
            single_row_reduce(cu[1]);
        } else if (has_s0 && has_s1) {
            for (int pk = p_begin; pk < p_end; ++pk) {
                const int tc0 = pk << 1;
                const int k0w = tc0 << 2;
                uint32_t b0 = 0u, b1 = 0u;
                if (xq_lane != nullptr) {
                    b0 = (uint32_t) __ldg(xq_lane + k0w);
                    b1 = (uint32_t) __ldg(xq_lane + k0w + 4);
                }
                uint32_t a0, a1, a2, a3;
                if constexpr (Code == kPlain8) {
                    const uint32_t* r_lo = reinterpret_cast<const uint32_t*>(g_sp0 + (size_t) g * (size_t) D + (size_t) k0w * 4u);
                    const uint32_t* r_hi = reinterpret_cast<const uint32_t*>(g_sp0 + (size_t) (g + 8) * (size_t) D + (size_t) k0w * 4u);
                    a0 = __ldg(r_lo + t4); a2 = __ldg(r_lo + 4 + t4); a1 = __ldg(r_hi + t4); a3 = __ldg(r_hi + 4 + t4);
                } else {
                    tl.decode_pair_2(g_sp0 + (size_t) tc0 * tb, lane, a0, a1, a2, a3);
                }
                d_imma_m16n8k32(cg[0][0], cg[0][1], cg[0][2], cg[0][3], a0, a1, a2, a3, b0, b1,
                                cg[0][0], cg[0][1], cg[0][2], cg[0][3]);

                if constexpr (Code == kPlain8) {
                    const uint32_t* r_lo = reinterpret_cast<const uint32_t*>(u_sp0 + (size_t) g * (size_t) D + (size_t) k0w * 4u);
                    const uint32_t* r_hi = reinterpret_cast<const uint32_t*>(u_sp0 + (size_t) (g + 8) * (size_t) D + (size_t) k0w * 4u);
                    a0 = __ldg(r_lo + t4); a2 = __ldg(r_lo + 4 + t4); a1 = __ldg(r_hi + t4); a3 = __ldg(r_hi + 4 + t4);
                } else {
                    tl.decode_pair_2(u_sp0 + (size_t) tc0 * tb, lane, a0, a1, a2, a3);
                }
                d_imma_m16n8k32(cu[0][0], cu[0][1], cu[0][2], cu[0][3], a0, a1, a2, a3, b0, b1,
                                cu[0][0], cu[0][1], cu[0][2], cu[0][3]);

                if constexpr (Code == kPlain8) {
                    const uint32_t* r_lo = reinterpret_cast<const uint32_t*>(g_sp1 + (size_t) g * (size_t) D + (size_t) k0w * 4u);
                    const uint32_t* r_hi = reinterpret_cast<const uint32_t*>(g_sp1 + (size_t) (g + 8) * (size_t) D + (size_t) k0w * 4u);
                    a0 = __ldg(r_lo + t4); a2 = __ldg(r_lo + 4 + t4); a1 = __ldg(r_hi + t4); a3 = __ldg(r_hi + 4 + t4);
                } else {
                    tl.decode_pair_2(g_sp1 + (size_t) tc0 * tb, lane, a0, a1, a2, a3);
                }
                d_imma_m16n8k32(cg[1][0], cg[1][1], cg[1][2], cg[1][3], a0, a1, a2, a3, b0, b1,
                                cg[1][0], cg[1][1], cg[1][2], cg[1][3]);

                if constexpr (Code == kPlain8) {
                    const uint32_t* r_lo = reinterpret_cast<const uint32_t*>(u_sp1 + (size_t) g * (size_t) D + (size_t) k0w * 4u);
                    const uint32_t* r_hi = reinterpret_cast<const uint32_t*>(u_sp1 + (size_t) (g + 8) * (size_t) D + (size_t) k0w * 4u);
                    a0 = __ldg(r_lo + t4); a2 = __ldg(r_lo + 4 + t4); a1 = __ldg(r_hi + t4); a3 = __ldg(r_hi + 4 + t4);
                } else {
                    tl.decode_pair_2(u_sp1 + (size_t) tc0 * tb, lane, a0, a1, a2, a3);
                }
                d_imma_m16n8k32(cu[1][0], cu[1][1], cu[1][2], cu[1][3], a0, a1, a2, a3, b0, b1,
                                cu[1][0], cu[1][1], cu[1][2], cu[1][3]);
            }
        } else if (has_s0) {
            for (int pk = p_begin; pk < p_end; ++pk) {
                const int tc0 = pk << 1;
                const int k0w = tc0 << 2;
                uint32_t b0 = 0u, b1 = 0u;
                if (xq_lane != nullptr) {
                    b0 = (uint32_t) __ldg(xq_lane + k0w);
                    b1 = (uint32_t) __ldg(xq_lane + k0w + 4);
                }
                uint32_t a0, a1, a2, a3;
                if constexpr (Code == kPlain8) {
                    const uint32_t* r_lo = reinterpret_cast<const uint32_t*>(g_sp0 + (size_t) g * (size_t) D + (size_t) k0w * 4u);
                    const uint32_t* r_hi = reinterpret_cast<const uint32_t*>(g_sp0 + (size_t) (g + 8) * (size_t) D + (size_t) k0w * 4u);
                    a0 = __ldg(r_lo + t4); a2 = __ldg(r_lo + 4 + t4); a1 = __ldg(r_hi + t4); a3 = __ldg(r_hi + 4 + t4);
                } else {
                    tl.decode_pair_2(g_sp0 + (size_t) tc0 * tb, lane, a0, a1, a2, a3);
                }
                d_imma_m16n8k32(cg[0][0], cg[0][1], cg[0][2], cg[0][3], a0, a1, a2, a3, b0, b1,
                                cg[0][0], cg[0][1], cg[0][2], cg[0][3]);

                if constexpr (Code == kPlain8) {
                    const uint32_t* r_lo = reinterpret_cast<const uint32_t*>(u_sp0 + (size_t) g * (size_t) D + (size_t) k0w * 4u);
                    const uint32_t* r_hi = reinterpret_cast<const uint32_t*>(u_sp0 + (size_t) (g + 8) * (size_t) D + (size_t) k0w * 4u);
                    a0 = __ldg(r_lo + t4); a2 = __ldg(r_lo + 4 + t4); a1 = __ldg(r_hi + t4); a3 = __ldg(r_hi + 4 + t4);
                } else {
                    tl.decode_pair_2(u_sp0 + (size_t) tc0 * tb, lane, a0, a1, a2, a3);
                }
                d_imma_m16n8k32(cu[0][0], cu[0][1], cu[0][2], cu[0][3], a0, a1, a2, a3, b0, b1,
                                cu[0][0], cu[0][1], cu[0][2], cu[0][3]);
            }
        }

        #pragma unroll
        for (int st = 0; st < 2; ++st) {
            const int lr = warp * 32 + st * 16;
            const int lt = t4 << 1;
            sg_acc[lt + 0][lr + g]     = cg[st][0];
            sg_acc[lt + 1][lr + g]     = cg[st][1];
            sg_acc[lt + 0][lr + g + 8] = cg[st][2];
            sg_acc[lt + 1][lr + g + 8] = cg[st][3];
            su_acc[lt + 0][lr + g]     = cu[st][0];
            su_acc[lt + 1][lr + g]     = cu[st][1];
            su_acc[lt + 0][lr + g + 8] = cu[st][2];
            su_acc[lt + 1][lr + g + 8] = cu[st][3];
        }
        __syncthreads();

        const int32_t* sk_base = nullptr;
        if (ks > 1) {
            const int slot = (pass * (int) gridDim.y + gi) * (int) gridDim.x + slab;
            constexpr size_t stride_sp = 2u * 8u * 128u;
            int32_t* base = acc_i32 + (size_t) slot * (size_t) ks * stride_sp;
            int32_t* my_g = base + (size_t) sp * stride_sp;
            int32_t* my_u = my_g + 8u * 128u;
            for (int i = 0; i < cnt; ++i) {
                my_g[(size_t) i * 128u + tid] = sg_acc[i][tid];
                my_u[(size_t) i * 128u + tid] = su_acc[i][tid];
            }
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                const uint32_t prev = atomicAdd(&done_cnt[slot], 1u);
                s_last = (prev + 1u == (uint32_t) ks);
                if (s_last) done_cnt[slot] = 0u;
            }
            __syncthreads();
            if (!s_last) {
                if (c0 + 8 < total_cnt) __syncthreads();
                continue;
            }
            sk_base = base;
        }

        if (c0 + 8 >= total_cnt) fitq_pdl_trigger();
        for (int i = 0; i < cnt; ++i) {
            const int tok = s_tok[i];
            const float xs = x_scale[tok];
            const int32_t xm = x_sum[tok];
            int32_t ag = sg_acc[i][tid];
            int32_t au = su_acc[i][tid];
            if (ks > 1) {
                constexpr size_t stride_sp = 2u * 8u * 128u;
                for (int p = 0; p < ks; ++p) {
                    if (p == sp) continue;
                    const int32_t* pg = sk_base + (size_t) p * stride_sp;
                    const int32_t* pu = pg + 8u * 128u;
                    ag += *reinterpret_cast<const volatile int32_t*>(pg + (size_t) i * 128u + tid);
                    au += *reinterpret_cast<const volatile int32_t*>(pu + (size_t) i * 128u + tid);
                }
            }
            float g_val = 0.0f, u_val = 0.0f;
            if (tid < n_rem) {
                g_val = ((float) (ag - 128 * xm) - cg8 * (float) xm) * (ug * xs * g_sr);
                u_val = ((float) (au - 128 * xm) - cu8 * (float) xm) * (uu * xs * u_sr);
            }
            if (lay.rot_out[0] > 1) {
                const int blk = lay.rot_out[0];
                #pragma unroll
                for (int h = 1; h <= 16; h <<= 1) {
                    if (h < blk) {
                        const float og = __shfl_xor_sync(0xFFFFFFFFu, g_val, h);
                        const float ou = __shfl_xor_sync(0xFFFFFFFFu, u_val, h);
                        g_val = (tid & h) ? (og - g_val) : (g_val + og);
                        u_val = (tid & h) ? (ou - u_val) : (u_val + ou);
                    }
                }
                if (blk >= 64) {
                    s_fg[tid] = g_val; s_fu[tid] = u_val;
                    __syncthreads();
                    const float og32 = s_fg[tid ^ 32], ou32 = s_fu[tid ^ 32];
                    g_val = (tid & 32) ? (og32 - g_val) : (g_val + og32);
                    u_val = (tid & 32) ? (ou32 - u_val) : (u_val + ou32);
                    if (blk >= 128) {
                        __syncthreads();
                        s_fg[tid] = g_val; s_fu[tid] = u_val;
                        __syncthreads();
                        const float og64 = s_fg[tid ^ 64], ou64 = s_fu[tid ^ 64];
                        g_val = (tid & 64) ? (og64 - g_val) : (g_val + og64);
                        u_val = (tid & 64) ? (ou64 - u_val) : (u_val + ou64);
                    }
                }
                g_val *= isq; u_val *= isq;
                if (g_neg) g_val = -g_val;
                if (u_neg) u_val = -u_val;
            }
            if (tid < n_rem) {
                if (limit > 0.0f) {
                    if (g_val > limit) g_val = limit;
                    if (u_val > limit) u_val = limit;
                    else if (u_val < -limit) u_val = -limit;
                }
                const float act = (g_val / (1.0f + expf(-g_val))) * u_val;
                h[(size_t) s_ent[i] * (size_t) FF + (size_t) (r0 + tid)] = act;
            }
            if (lay.rot_out[0] >= 64 && i + 1 < cnt) __syncthreads();
        }
        if (c0 + 8 < total_cnt) __syncthreads();
    }
}

// Rotate+quantize h[entry][FF] using each entry's own expert down in_signs -> hq[entry][FF/4]
__global__ void fitq_moe_rot_h_kernel(const unsigned long long* __restrict__ plan_ptr, int n_entries, int stride_k,
                                      int k_exp, FitqExpertLayout lay, int FF, const float* __restrict__ h,
                                      int32_t* __restrict__ hq, float* __restrict__ h_scale,
                                      int32_t* __restrict__ h_sum) {
    extern __shared__ float s_row[];
    const int e = blockIdx.x;
    if (e >= n_entries) return;
    const int pick = (stride_k == 8) ? (e & 7) : e;
    if (stride_k == 8 && pick >= k_exp) return;
    fitq_pdl_wait();
    const unsigned long long p = __ldg(plan_ptr + e);
    if (p == 0ull) return;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(p);
    const uint32_t* in_signs = lay.off_in_signs[2] != ~size_t{0}
                                   ? reinterpret_cast<const uint32_t*>(blob + lay.off_in_signs[2])
                                   : lay.shared_in_signs[2];
    d_rot_a8_row<float>(threadIdx.x, s_row, h + (size_t) e * (size_t) FF, FF, lay.rot_in[2], in_signs, 0,
                        hq + (size_t) e * (size_t) (FF >> 2), h_scale + e, h_sum + e);
}

// Seed out[t][c] = (sh_out ? sh_out[t][c] : 0) + (cpu_part && flag ? cpu_part[t][c] : 0) using float4 stores
// so fused fitq_moe_down_kernel<Code, true> can accumulate directly into L2-hot out (zero part[] DRAM traffic!).
__global__ void fitq_seed_out_kernel(const float* __restrict__ sh_out,
                                     const float* __restrict__ cpu_part, size_t cpu_stride,
                                     const int* __restrict__ cpu_flag,
                                     float* __restrict__ out, size_t out_stride,
                                     int T, int D) {
    fitq_pdl_wait();
    fitq_pdl_trigger();
    const int t = blockIdx.y;
    if (t >= T) return;
    const bool has_cpu = (cpu_part != nullptr && (cpu_flag == nullptr || __ldg(cpu_flag + t) != 0));
    if (((D & 3) == 0) && ((out_stride & 3) == 0) && (cpu_part == nullptr || (cpu_stride & 3) == 0)) {
        const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
        const int d4 = D >> 2;
        if (c4 >= d4) return;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (sh_out != nullptr) {
            v = reinterpret_cast<const float4*>(sh_out + (size_t) t * (size_t) D)[c4];
        }
        if (has_cpu) {
            const float4 cv = reinterpret_cast<const float4*>(cpu_part + (size_t) t * cpu_stride)[c4];
            v.x += cv.x; v.y += cv.y; v.z += cv.z; v.w += cv.w;
        }
        reinterpret_cast<float4*>(out + (size_t) t * out_stride)[c4] = v;
        return;
    }
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float v = (sh_out != nullptr) ? sh_out[(size_t) t * (size_t) D + c] : 0.0f;
    if (has_cpu) v += cpu_part[(size_t) t * cpu_stride + c];
    out[(size_t) t * out_stride + c] = v;
}

// Add async CPU-lane expert partial sums into already-accumulated out[t][c] (float4 vectorized)
__global__ void fitq_add_cpu_kernel(const float* __restrict__ cpu_part, size_t cpu_stride,
                                    const int* __restrict__ cpu_flag,
                                    float* __restrict__ out, size_t out_stride,
                                    int T, int D) {
    fitq_pdl_wait();
    fitq_pdl_trigger();
    const int t = blockIdx.y;
    if (t >= T) return;
    if (cpu_part == nullptr || (cpu_flag != nullptr && __ldg(cpu_flag + t) == 0)) return;
    if (((D & 3) == 0) && ((out_stride & 3) == 0) && ((cpu_stride & 3) == 0)) {
        const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
        if (c4 >= (D >> 2)) return;
        const float4 cv = reinterpret_cast<const float4*>(cpu_part + (size_t) t * cpu_stride)[c4];
        float4* op = reinterpret_cast<float4*>(out + (size_t) t * out_stride) + c4;
        float4 ov = *op;
        ov.x += cv.x; ov.y += cv.y; ov.z += cv.z; ov.w += cv.w;
        *op = ov;
        return;
    }
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    out[(size_t) t * out_stride + c] += cpu_part[(size_t) t * cpu_stride + c];
}

// Kernel 6: MoE Down (single-token or grouped verify)
// 128 threads (4 warps = 2 strips/warp -> 8 CTAs/SM, hoisted has_s0 && has_s1 + hoisted s_row/signs!)
// FusedAcc=false: writes part[entry][D]. FusedAcc=true: weighted atomicAdd directly into L2-hot out[tok][out_stride].
template <int8_t Code, bool FusedAcc, bool SingleRow>
__global__ __launch_bounds__(128) void fitq_moe_down_kernel(const unsigned long long* __restrict__ plan_ptr,
                                                            const float* __restrict__ plan_w,
                                                            const unsigned long long* __restrict__ grp_ptr,
                                                            const int* __restrict__ grp_start,
                                                            const int* __restrict__ grp_ent,
                                                            const int* __restrict__ n_groups,
                                                            FitqExpertLayout lay, int D, int FF,
                                                            const int32_t* __restrict__ hq,
                                                            const float* __restrict__ h_scale,
                                                            const int32_t* __restrict__ h_sum,
                                                            int k_exp, float* __restrict__ part_or_out,
                                                            size_t out_stride) {
    const int slab = blockIdx.x;
    const int gi   = blockIdx.y;
    const int r0   = slab * 128;
    if (r0 >= D) return;
    const int n_rem = min(128, D - r0);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;

    TileLane<Code> tl;
    if constexpr (Code != kPlain8) tl.init(lane);
    fitq_pdl_wait();

    const uint8_t* blob = nullptr;
    int s0 = 0, total_cnt = 0;
    if (grp_ptr != nullptr) {
        const int ng = __ldg(n_groups);
        if (gi >= ng) return;
        const unsigned long long p = __ldg(grp_ptr + gi);
        if (p == 0ull) return;
        blob = reinterpret_cast<const uint8_t*>(p);
        s0 = __ldg(grp_start + gi);
        const int s1 = __ldg(grp_start + gi + 1);
        total_cnt = min(s1 - s0, 16);
        if (total_cnt <= 0) return;
    } else {
        if (gi >= k_exp) return;
        const unsigned long long p = __ldg(plan_ptr + gi);
        if (p == 0ull) return;
        blob = reinterpret_cast<const uint8_t*>(p);
        total_cnt = 1;
    }

    const int kw      = FF >> 2;
    const int tiles_k = FF >> 4;
    const int pairs_k = tiles_k >> 1;
    const size_t tb   = (Code == kPlain8) ? 0u : d_tile_bytes(Code);
    const size_t sstr = (Code == kPlain8) ? ((size_t) FF * 16u) : ((size_t) tiles_k * tb);

    const int strip_base = slab * 8 + warp * 2;
    const bool has_s0 = (strip_base * 16) < D;
    const bool has_s1 = ((strip_base + 1) * 16) < D;
    const uint8_t* sp0 = blob + lay.off_streams[2] + (size_t) strip_base * sstr;
    const uint8_t* sp1 = sp0 + sstr;

    const uint16_t* ds_row = reinterpret_cast<const uint16_t*>(blob + lay.off_s_row[2]);
    const uint32_t* do_sgn = lay.off_out_signs[2] != ~size_t{0}
                                 ? reinterpret_cast<const uint32_t*>(blob + lay.off_out_signs[2]) : nullptr;
    const float d_sr = (tid < n_rem) ? d_fp16_to_f32(__ldg(ds_row + r0 + tid)) : 0.0f;
    const float cd8  = (Code == kPlain8 ? 128.0f : ((float) lay.centre256[2] * (1.0f / 256.0f))) - 128.0f;
    const float ud   = (Code == kPlain8) ? 1.0f : lay.unit[2];
    const float isq  = (lay.rot_out[2] > 1) ? d_inv_sqrt_pow2(lay.rot_out[2]) : 1.0f;
    const bool d_neg = (lay.rot_out[2] > 1 && tid < n_rem && do_sgn != nullptr)
                           ? (((__ldg(do_sgn + ((r0 + tid) >> 5)) >> ((r0 + tid) & 31)) & 1u) != 0u) : false;

    __shared__ int     s_ent[8];
    __shared__ int32_t s_acc[8][128];
    __shared__ float   s_f[128];

    for (int c0 = 0; c0 < total_cnt; c0 += 8) {
        const int cnt = min(8, total_cnt - c0);
        if (grp_ptr != nullptr) {
            if (tid < cnt) s_ent[tid] = __ldg(grp_ent + s0 + c0 + tid);
        } else if (tid == 0) {
            s_ent[0] = gi;
        }
        __syncthreads();

        const int32_t* hq_lane = (g < cnt) ? (hq + (size_t) s_ent[g] * (size_t) kw + t4) : nullptr;
        int32_t c_acc[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};

        if (SingleRow && cnt == 1 && has_s0 && has_s1) {
            const int32_t* row = hq + (size_t) s_ent[0] * (size_t) kw + t4;
            for (int pk = 0; pk < pairs_k; ++pk) {
                const uint32_t b0 = (uint32_t) __ldg(row + pk * 8);
                const uint32_t b1 = (uint32_t) __ldg(row + pk * 8 + 4);
                const size_t off = (size_t) pk * 2 * tb;
                single_row_dot(tl, sp0 + off, lane, b0, b1, c_acc[0]);
                single_row_dot(tl, sp1 + off, lane, b0, b1, c_acc[1]);
            }
            single_row_reduce(c_acc[0]);
            single_row_reduce(c_acc[1]);
        } else if (has_s0 && has_s1) {
            for (int pk = 0; pk < pairs_k; ++pk) {
                const int tc0 = pk << 1;
                const int k0w = tc0 << 2;
                uint32_t b0 = 0u, b1 = 0u;
                if (hq_lane != nullptr) {
                    b0 = (uint32_t) __ldg(hq_lane + k0w);
                    b1 = (uint32_t) __ldg(hq_lane + k0w + 4);
                }
                uint32_t a0, a1, a2, a3;
                if constexpr (Code == kPlain8) {
                    const uint32_t* r_lo = reinterpret_cast<const uint32_t*>(sp0 + (size_t) g * (size_t) FF + (size_t) k0w * 4u);
                    const uint32_t* r_hi = reinterpret_cast<const uint32_t*>(sp0 + (size_t) (g + 8) * (size_t) FF + (size_t) k0w * 4u);
                    a0 = __ldg(r_lo + t4); a2 = __ldg(r_lo + 4 + t4); a1 = __ldg(r_hi + t4); a3 = __ldg(r_hi + 4 + t4);
                } else {
                    tl.decode_pair_2(sp0 + (size_t) tc0 * tb, lane, a0, a1, a2, a3);
                }
                d_imma_m16n8k32(c_acc[0][0], c_acc[0][1], c_acc[0][2], c_acc[0][3], a0, a1, a2, a3, b0, b1,
                                c_acc[0][0], c_acc[0][1], c_acc[0][2], c_acc[0][3]);

                if constexpr (Code == kPlain8) {
                    const uint32_t* r_lo = reinterpret_cast<const uint32_t*>(sp1 + (size_t) g * (size_t) FF + (size_t) k0w * 4u);
                    const uint32_t* r_hi = reinterpret_cast<const uint32_t*>(sp1 + (size_t) (g + 8) * (size_t) FF + (size_t) k0w * 4u);
                    a0 = __ldg(r_lo + t4); a2 = __ldg(r_lo + 4 + t4); a1 = __ldg(r_hi + t4); a3 = __ldg(r_hi + 4 + t4);
                } else {
                    tl.decode_pair_2(sp1 + (size_t) tc0 * tb, lane, a0, a1, a2, a3);
                }
                d_imma_m16n8k32(c_acc[1][0], c_acc[1][1], c_acc[1][2], c_acc[1][3], a0, a1, a2, a3, b0, b1,
                                c_acc[1][0], c_acc[1][1], c_acc[1][2], c_acc[1][3]);
            }
        } else if (has_s0) {
            for (int pk = 0; pk < pairs_k; ++pk) {
                const int tc0 = pk << 1;
                const int k0w = tc0 << 2;
                uint32_t b0 = 0u, b1 = 0u;
                if (hq_lane != nullptr) {
                    b0 = (uint32_t) __ldg(hq_lane + k0w);
                    b1 = (uint32_t) __ldg(hq_lane + k0w + 4);
                }
                uint32_t a0, a1, a2, a3;
                if constexpr (Code == kPlain8) {
                    const uint32_t* r_lo = reinterpret_cast<const uint32_t*>(sp0 + (size_t) g * (size_t) FF + (size_t) k0w * 4u);
                    const uint32_t* r_hi = reinterpret_cast<const uint32_t*>(sp0 + (size_t) (g + 8) * (size_t) FF + (size_t) k0w * 4u);
                    a0 = __ldg(r_lo + t4); a2 = __ldg(r_lo + 4 + t4); a1 = __ldg(r_hi + t4); a3 = __ldg(r_hi + 4 + t4);
                } else {
                    tl.decode_pair_2(sp0 + (size_t) tc0 * tb, lane, a0, a1, a2, a3);
                }
                d_imma_m16n8k32(c_acc[0][0], c_acc[0][1], c_acc[0][2], c_acc[0][3], a0, a1, a2, a3, b0, b1,
                                c_acc[0][0], c_acc[0][1], c_acc[0][2], c_acc[0][3]);
            }
        }

        #pragma unroll
        for (int st = 0; st < 2; ++st) {
            const int lr = warp * 32 + st * 16;
            const int lt = t4 << 1;
            s_acc[lt + 0][lr + g]     = c_acc[st][0];
            s_acc[lt + 1][lr + g]     = c_acc[st][1];
            s_acc[lt + 0][lr + g + 8] = c_acc[st][2];
            s_acc[lt + 1][lr + g + 8] = c_acc[st][3];
        }
        __syncthreads();

        if (c0 + 8 >= total_cnt) fitq_pdl_trigger();
        for (int i = 0; i < cnt; ++i) {
            const int e = s_ent[i];
            float v = 0.0f;
            if (tid < n_rem) {
                const float hs = h_scale[e];
                const int32_t hm = h_sum[e];
                v = ((float) (s_acc[i][tid] - 128 * hm) - cd8 * (float) hm) * (ud * hs * d_sr);
            }
            if (lay.rot_out[2] > 1) {
                v = d_fwht128_reg(tid, v, s_f, lay.rot_out[2]) * isq;
                if (d_neg) v = -v;
            }
            if (tid < n_rem) {
                if constexpr (FusedAcc) {
                    const int tok = (grp_ptr != nullptr) ? (e >> 3) : 0;
                    const float w = __ldg(plan_w + e);
                    atomicAdd(part_or_out + (size_t) tok * out_stride + (size_t) (r0 + tid), w * v);
                } else {
                    part_or_out[(size_t) e * (size_t) D + (size_t) (r0 + tid)] = v;
                }
            }
            if (lay.rot_out[2] >= 64 && i + 1 < cnt) __syncthreads();
        }
        if (c0 + 8 < total_cnt) __syncthreads();
    }
}

// Combine kernel: vectorized weighted sum + cpu_part + sh_out -> out
__global__ void fitq_moe_combine_kernel(const unsigned long long* __restrict__ plan_ptr,
                                        const float* __restrict__ plan_w,
                                        const float* __restrict__ part,
                                        const float* __restrict__ cpu_part, size_t cpu_stride,
                                        const int* __restrict__ cpu_flag,
                                        const float* __restrict__ sh_out,
                                        float* __restrict__ out, size_t out_stride,
                                        int T, int k, int plan_stride, int D) {
    fitq_pdl_wait();
    fitq_pdl_trigger();
    const int t = blockIdx.y;
    if (t >= T) return;
    const int base = t * plan_stride;
    const bool has_cpu = (cpu_part != nullptr && (cpu_flag == nullptr || __ldg(cpu_flag + t) != 0));
    if (((D & 3) == 0) && ((out_stride & 3) == 0) && (cpu_part == nullptr || (cpu_stride & 3) == 0)) {
        const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
        const int d4 = D >> 2;
        if (c4 >= d4) return;
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = 0; i < k; ++i) {
            if (__ldg(plan_ptr + base + i) != 0ull) {
                const float w = __ldg(plan_w + base + i);
                const float4 pv = reinterpret_cast<const float4*>(part + (size_t) (base + i) * (size_t) D)[c4];
                sum.x += w * pv.x; sum.y += w * pv.y; sum.z += w * pv.z; sum.w += w * pv.w;
            }
        }
        if (has_cpu) {
            const float4 cv = reinterpret_cast<const float4*>(cpu_part + (size_t) t * cpu_stride)[c4];
            sum.x += cv.x; sum.y += cv.y; sum.z += cv.z; sum.w += cv.w;
        }
        if (sh_out != nullptr) {
            const float4 sv = reinterpret_cast<const float4*>(sh_out + (size_t) t * (size_t) D)[c4];
            sum.x += sv.x; sum.y += sv.y; sum.z += sv.z; sum.w += sv.w;
        }
        reinterpret_cast<float4*>(out + (size_t) t * out_stride)[c4] = sum;
        return;
    }
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        if (__ldg(plan_ptr + base + i) != 0ull) {
            sum += __ldg(plan_w + base + i) * part[(size_t) (base + i) * (size_t) D + c];
        }
    }
    if (has_cpu) sum += cpu_part[(size_t) t * cpu_stride + c];
    if (sh_out != nullptr) sum += sh_out[(size_t) t * (size_t) D + c];
    out[(size_t) t * out_stride + c] = sum;
}

__global__ void fitq_wait_kernel(const unsigned* __restrict__ wait_ptr, unsigned wait_val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        while (true) {
            unsigned v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("ld.global.acquire.sys.b32 %0, [%1];" : "=r"(v) : "l"(wait_ptr));
#else
            // Pascal (sm_6x): ld.acquire needs sm_70+; volatile sysmem read + fence after the spin
            v = *(volatile const unsigned*) wait_ptr;
#endif
            if (v == wait_val) break;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(100);
#endif
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
        __threadfence_system();
#endif
        fitq_pdl_trigger();
    }
}

// ---------------------------------------------------------------------------
// Kernel 7 & 8: Prefill Grouped MoE Set (set_gate_up -> FP16 h16, set_down -> F32 y or fused scatter-add)
// ---------------------------------------------------------------------------
// Kernel 7: Chunked-Prefill Batched Expert Set Gate+Up (128 threads = 4 warps x 2 strips/warp, BN = 16 rows/CTA)
// Maximizes SM utilization on small streamed batches (DS4_RING_MB=64) & shares xq loads across 4 strips/warp!
// Grid: (n_slabs, n_exp, ceil(max_rows / 16)), Block: 128 threads.
template <int8_t Code>
__global__ __launch_bounds__(128) void fitq_set_gu_kernel(const uint8_t* __restrict__ wbase, size_t stride,
                                                          FitqExpertLayout lay, int n_exp,
                                                          const int* __restrict__ bounds, int row0,
                                                          const int* __restrict__ row_idx,
                                                          int D, int FF, float limit,
                                                          const int32_t* __restrict__ xq,
                                                          const float* __restrict__ x_scale,
                                                          const int32_t* __restrict__ x_sum,
                                                          uint16_t* __restrict__ h16, int ldh) {
    const int slab = blockIdx.x;
    const int e    = blockIdx.y;
    const int tb0  = blockIdx.z * 16;
    const int r0   = slab * 128;
    if (r0 >= FF || e >= n_exp) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;
    TileLane<Code> tl;
    if constexpr (Code != kPlain8) tl.init(lane);
    fitq_pdl_wait();
    const int b0   = __ldg(bounds + e) - row0;
    const int b1   = __ldg(bounds + e + 1) - row0;
    const int cnt  = b1 - b0;
    if (tb0 >= cnt) return;
    const int tn    = min(16, cnt - tb0);
    const int n_rem = min(128, FF - r0);
    const uint8_t* blob = wbase + (size_t) e * stride;

    const int kw      = D >> 2;
    const int tiles_k = D >> 4;
    const int pairs_k = tiles_k >> 1;
    const size_t tb   = (Code == kPlain8) ? 0u : d_tile_bytes(Code);
    const size_t sstr = (Code == kPlain8) ? ((size_t) D * 16u) : ((size_t) tiles_k * tb);

    const int strip_base = slab * 8 + warp * 2;
    const bool has_s0 = (strip_base * 16) < FF;
    const bool has_s1 = ((strip_base + 1) * 16) < FF;

    const uint8_t* g_sp0 = blob + lay.off_streams[0] + (size_t) strip_base * sstr;
    const uint8_t* g_sp1 = g_sp0 + sstr;
    const uint8_t* u_sp0 = blob + lay.off_streams[1] + (size_t) strip_base * sstr;
    const uint8_t* u_sp1 = u_sp0 + sstr;

    int32_t cg[2][2][4], cu[2][2][4];
    #pragma unroll
    for (int st = 0; st < 2; ++st)
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            cg[st][nt][0] = cg[st][nt][1] = cg[st][nt][2] = cg[st][nt][3] = 0;
            cu[st][nt][0] = cu[st][nt][1] = cu[st][nt][2] = cu[st][nt][3] = 0;
        }

    const int32_t* xq_nt[2];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int r_rel = nt * 8 + g;
        if (r_rel < tn) {
            const int lr0 = b0 + tb0 + r_rel;
            const int xr  = (row_idx != nullptr) ? __ldg(row_idx + lr0) : lr0;
            xq_nt[nt] = xq + (size_t) xr * (size_t) kw + t4;
        } else {
            xq_nt[nt] = nullptr;
        }
    }

    for (int pk = 0; pk < pairs_k; ++pk) {
        const int tc0 = pk << 1;
        const int k0w = tc0 << 2;
        uint32_t b0v[2], b1v[2];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            if (xq_nt[nt] != nullptr) {
                b0v[nt] = (uint32_t) __ldg(xq_nt[nt] + k0w);
                b1v[nt] = (uint32_t) __ldg(xq_nt[nt] + k0w + 4);
            } else {
                b0v[nt] = 0u; b1v[nt] = 0u;
            }
        }
        auto run_strip = [&](const uint8_t* sp, int32_t acc[2][4]) {
            uint32_t a0, a1, a2, a3;
            if constexpr (Code == kPlain8) {
                const uint32_t* r_lo = reinterpret_cast<const uint32_t*>(sp + (size_t) g * (size_t) D + (size_t) k0w * 4u);
                const uint32_t* r_hi = reinterpret_cast<const uint32_t*>(sp + (size_t) (g + 8) * (size_t) D + (size_t) k0w * 4u);
                a0 = __ldg(r_lo + t4); a2 = __ldg(r_lo + 4 + t4); a1 = __ldg(r_hi + t4); a3 = __ldg(r_hi + 4 + t4);
            } else {
                tl.decode_pair_2(sp + (size_t) tc0 * tb, lane, a0, a1, a2, a3);
            }
            d_imma_m16n8k32(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0v[0], b1v[0],
                            acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
            if (tn > 8)
                d_imma_m16n8k32(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b0v[1], b1v[1],
                                acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
        };
        if (has_s0) { run_strip(g_sp0, cg[0]); run_strip(u_sp0, cu[0]); }
        if (has_s1) { run_strip(g_sp1, cg[1]); run_strip(u_sp1, cu[1]); }
    }

    __shared__ int32_t sg_acc[16][128], su_acc[16][128];
    __shared__ float   s_fg[128], s_fu[128];
    #pragma unroll
    for (int st = 0; st < 2; ++st) {
        const int lr = warp * 32 + st * 16;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int lt = nt * 8 + (t4 << 1);
            sg_acc[lt + 0][lr + g] = cg[st][nt][0]; sg_acc[lt + 1][lr + g] = cg[st][nt][1];
            sg_acc[lt + 0][lr + g + 8] = cg[st][nt][2]; sg_acc[lt + 1][lr + g + 8] = cg[st][nt][3];
            su_acc[lt + 0][lr + g] = cu[st][nt][0]; su_acc[lt + 1][lr + g] = cu[st][nt][1];
            su_acc[lt + 0][lr + g + 8] = cu[st][nt][2]; su_acc[lt + 1][lr + g + 8] = cu[st][nt][3];
        }
    }
    __syncthreads();

    const uint16_t* gs_row = reinterpret_cast<const uint16_t*>(blob + lay.off_s_row[0]);
    const uint16_t* us_row = reinterpret_cast<const uint16_t*>(blob + lay.off_s_row[1]);
    const uint32_t* go_sgn = lay.off_out_signs[0] != ~size_t{0}
                                 ? reinterpret_cast<const uint32_t*>(blob + lay.off_out_signs[0]) : nullptr;
    const uint32_t* uo_sgn = lay.off_out_signs[1] != ~size_t{0}
                                 ? reinterpret_cast<const uint32_t*>(blob + lay.off_out_signs[1]) : nullptr;

    const float g_sr = (tid < n_rem) ? d_fp16_to_f32(__ldg(gs_row + r0 + tid)) : 0.0f;
    const float u_sr = (tid < n_rem) ? d_fp16_to_f32(__ldg(us_row + r0 + tid)) : 0.0f;
    const float cg8  = (Code == kPlain8 ? 128.0f : ((float) lay.centre256[0] * (1.0f / 256.0f))) - 128.0f;
    const float cu8  = (Code == kPlain8 ? 128.0f : ((float) lay.centre256[1] * (1.0f / 256.0f))) - 128.0f;
    const float ug   = (Code == kPlain8) ? 1.0f : lay.unit[0];
    const float uu   = (Code == kPlain8) ? 1.0f : lay.unit[1];
    const float isq  = (lay.rot_out[0] > 1) ? d_inv_sqrt_pow2(lay.rot_out[0]) : 1.0f;
    const bool g_neg = (lay.rot_out[0] > 1 && tid < n_rem && go_sgn != nullptr)
                           ? (((__ldg(go_sgn + ((r0 + tid) >> 5)) >> ((r0 + tid) & 31)) & 1u) != 0u) : false;
    const bool u_neg = (lay.rot_out[0] > 1 && tid < n_rem && uo_sgn != nullptr)
                           ? (((__ldg(uo_sgn + ((r0 + tid) >> 5)) >> ((r0 + tid) & 31)) & 1u) != 0u) : false;

    fitq_pdl_trigger();
    for (int lt = 0; lt < tn; ++lt) {
        const int lr = b0 + tb0 + lt;
        const int xr = (row_idx != nullptr) ? __ldg(row_idx + lr) : lr;
        const float xs = x_scale[xr];
        const int32_t xm = x_sum[xr];
        float g_val = 0.0f, u_val = 0.0f;
        if (tid < n_rem) {
            g_val = ((float) (sg_acc[lt][tid] - 128 * xm) - cg8 * (float) xm) * (ug * xs * g_sr);
            u_val = ((float) (su_acc[lt][tid] - 128 * xm) - cu8 * (float) xm) * (uu * xs * u_sr);
        }
        if (lay.rot_out[0] > 1) {
            const int blk = lay.rot_out[0];
            #pragma unroll
            for (int h = 1; h <= 16; h <<= 1) {
                if (h < blk) {
                    const float og = __shfl_xor_sync(0xFFFFFFFFu, g_val, h);
                    const float ou = __shfl_xor_sync(0xFFFFFFFFu, u_val, h);
                    g_val = (tid & h) ? (og - g_val) : (g_val + og);
                    u_val = (tid & h) ? (ou - u_val) : (u_val + ou);
                }
            }
            if (blk >= 64) {
                s_fg[tid] = g_val; s_fu[tid] = u_val;
                __syncthreads();
                const float og32 = s_fg[tid ^ 32], ou32 = s_fu[tid ^ 32];
                g_val = (tid & 32) ? (og32 - g_val) : (g_val + og32);
                u_val = (tid & 32) ? (ou32 - u_val) : (u_val + ou32);
                if (blk >= 128) {
                    __syncthreads();
                    s_fg[tid] = g_val; s_fu[tid] = u_val;
                    __syncthreads();
                    const float og64 = s_fg[tid ^ 64], ou64 = s_fu[tid ^ 64];
                    g_val = (tid & 64) ? (og64 - g_val) : (g_val + og64);
                    u_val = (tid & 64) ? (ou64 - u_val) : (u_val + ou64);
                }
            }
            g_val *= isq; u_val *= isq;
            if (g_neg) g_val = -g_val;
            if (u_neg) u_val = -u_val;
        }

        if (tid < n_rem) {
            if (limit > 0.0f) {
                if (g_val > limit) g_val = limit;
                if (u_val > limit) u_val = limit;
                else if (u_val < -limit) u_val = -limit;
            }
            const float act = (g_val / (1.0f + expf(-g_val))) * u_val;
            h16[(size_t) lr * (size_t) ldh + (size_t) (r0 + tid)] = __half_as_ushort(__float2half(act));
        }
        if (lay.rot_out[0] >= 64 && lt + 1 < tn) __syncthreads();
    }
}

// High-throughput prefill Gate+Up: 256 threads (8 warps x 1 strip/warp), BN = 32 rows/CTA,
// cooperative uint4 SMEM xq staging + single-buffer 16.5 KB epilogue + zero-barrier warp FWHT!
template <int8_t Code>
__global__ __launch_bounds__(256) void fitq_set_gu_bn32_kernel(const uint8_t* __restrict__ wbase, size_t stride,
                                                               FitqExpertLayout lay, int n_exp,
                                                               const int* __restrict__ bounds, int row0,
                                                               const int* __restrict__ row_idx,
                                                               int D, int FF, float limit,
                                                               const int32_t* __restrict__ xq,
                                                               const float* __restrict__ x_scale,
                                                               const int32_t* __restrict__ x_sum,
                                                               uint16_t* __restrict__ h16, int ldh) {
    const int slab = blockIdx.x;
    const int e    = blockIdx.y;
    const int tb0  = blockIdx.z * 32;
    const int r0   = slab * 128;
    if (r0 >= FF || e >= n_exp) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;
    TileLane<Code> tl;
    if constexpr (Code != kPlain8) tl.init(lane);
    fitq_pdl_wait();
    const int b0   = __ldg(bounds + e) - row0;
    const int b1   = __ldg(bounds + e + 1) - row0;
    const int cnt  = b1 - b0;
    if (tb0 >= cnt) return;
    const int tn    = min(32, cnt - tb0);
    const int n_rem = min(128, FF - r0);
    const uint8_t* blob = wbase + (size_t) e * stride;

    const int kw      = D >> 2;
    const int tiles_k = D >> 4;
    const int pairs_k = tiles_k >> 1;
    const int quads_k = pairs_k >> 1;
    const size_t tb   = (Code == kPlain8) ? 0u : d_tile_bytes(Code);
    const size_t sstr = (Code == kPlain8) ? ((size_t) D * 16u) : ((size_t) tiles_k * tb);

    const int strip = slab * 8 + warp;
    const bool has_s = (strip * 16) < FF;
    const uint8_t* g_sp = blob + lay.off_streams[0] + (size_t) strip * sstr;
    const uint8_t* u_sp = blob + lay.off_streams[1] + (size_t) strip * sstr;

    __shared__ __align__(16) union {
        int32_t sx[2][32][20];   // 5,120 B: double-buffered 32 rows x 16 int32 (stride 20 = 0 bank conflicts + 16B aligned!)
        int32_t sacc[32][129];   // 16,512 B: single epilogue buffer reused for gate then up
    } sm;

    int32_t cg[4][4], cu[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        cg[nt][0] = cg[nt][1] = cg[nt][2] = cg[nt][3] = 0;
        cu[nt][0] = cu[nt][1] = cu[nt][2] = cu[nt][3] = 0;
    }

    // Cooperative uint4 xq loader: threads 0..127 load 32 rows x 4 uint4 (= 16 int32 = k=64) per step
    const int r_ld = tid >> 2;
    const int c4   = (tid & 3) << 2;
    const int32_t* xq_ld = nullptr;
    if (tid < 128 && r_ld < tn) {
        const int lr0 = b0 + tb0 + r_ld;
        const int xr  = (row_idx != nullptr) ? __ldg(row_idx + lr0) : lr0;
        xq_ld = xq + (size_t) xr * (size_t) kw + c4;
    }

    if (quads_k > 0) {
        if (tid < 128) {
            const uint4 v = (xq_ld != nullptr) ? __ldg(reinterpret_cast<const uint4*>(xq_ld)) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm.sx[0][r_ld][c4]) = v;
        }
        __syncthreads();
        for (int qk = 0; qk < quads_k; ++qk) {
            const int cur = qk & 1;
            const int nxt = cur ^ 1;
            uint4 nxt_v = make_uint4(0u, 0u, 0u, 0u);
            if (qk + 1 < quads_k && tid < 128 && xq_ld != nullptr) {
                nxt_v = __ldg(reinterpret_cast<const uint4*>(xq_ld + ((qk + 1) << 4)));
            }
            if (has_s) {
                #pragma unroll
                for (int pi = 0; pi < 2; ++pi) {
                    const int tc0 = (qk << 2) + (pi << 1);
                    const int k0w = tc0 << 2;
                    const int cw  = (pi << 3) + t4;
                    auto run_mat = [&](const uint8_t* sp, int32_t acc[4][4]) {
                        uint32_t a0, a1, a2, a3;
                        if constexpr (Code == kPlain8) {
                            const uint32_t* r_lo = reinterpret_cast<const uint32_t*>(sp + (size_t) g * (size_t) D + (size_t) k0w * 4u);
                            const uint32_t* r_hi = reinterpret_cast<const uint32_t*>(sp + (size_t) (g + 8) * (size_t) D + (size_t) k0w * 4u);
                            a0 = __ldg(r_lo + t4); a2 = __ldg(r_lo + 4 + t4); a1 = __ldg(r_hi + t4); a3 = __ldg(r_hi + 4 + t4);
                        } else {
                            tl.decode_pair_2(sp + (size_t) tc0 * tb, lane, a0, a1, a2, a3);
                        }
                        d_imma_m16n8k32(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3,
                                        (uint32_t) sm.sx[cur][g][cw], (uint32_t) sm.sx[cur][g][cw + 4],
                                        acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
                        if (tn > 8)
                            d_imma_m16n8k32(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3,
                                            (uint32_t) sm.sx[cur][8 + g][cw], (uint32_t) sm.sx[cur][8 + g][cw + 4],
                                            acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
                        if (tn > 16)
                            d_imma_m16n8k32(acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3,
                                            (uint32_t) sm.sx[cur][16 + g][cw], (uint32_t) sm.sx[cur][16 + g][cw + 4],
                                            acc[2][0], acc[2][1], acc[2][2], acc[2][3]);
                        if (tn > 24)
                            d_imma_m16n8k32(acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3,
                                            (uint32_t) sm.sx[cur][24 + g][cw], (uint32_t) sm.sx[cur][24 + g][cw + 4],
                                            acc[3][0], acc[3][1], acc[3][2], acc[3][3]);
                    };
                    run_mat(g_sp, cg);
                    run_mat(u_sp, cu);
                }
            }
            if (qk + 1 < quads_k) {
                if (tid < 128) *reinterpret_cast<uint4*>(&sm.sx[nxt][r_ld][c4]) = nxt_v;
                __syncthreads();
            }
        }
    }

    const uint16_t* gs_row = reinterpret_cast<const uint16_t*>(blob + lay.off_s_row[0]);
    const uint16_t* us_row = reinterpret_cast<const uint16_t*>(blob + lay.off_s_row[1]);
    const uint32_t* go_sgn = lay.off_out_signs[0] != ~size_t{0}
                                 ? reinterpret_cast<const uint32_t*>(blob + lay.off_out_signs[0]) : nullptr;
    const uint32_t* uo_sgn = lay.off_out_signs[1] != ~size_t{0}
                                 ? reinterpret_cast<const uint32_t*>(blob + lay.off_out_signs[1]) : nullptr;
    const float cg8 = (Code == kPlain8 ? 128.0f : ((float) lay.centre256[0] * (1.0f / 256.0f))) - 128.0f;
    const float cu8 = (Code == kPlain8 ? 128.0f : ((float) lay.centre256[1] * (1.0f / 256.0f))) - 128.0f;
    const float ug  = (Code == kPlain8) ? 1.0f : lay.unit[0];
    const float uu  = (Code == kPlain8) ? 1.0f : lay.unit[1];
    const int blk   = lay.rot_out[0];
    const float isq = (blk > 1) ? d_inv_sqrt_pow2(blk) : 1.0f;

    float g_sr[4], u_sr[4];
    bool g_neg[4], u_neg[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = lane + j * 32;
        g_sr[j]  = (col < n_rem) ? d_fp16_to_f32(__ldg(gs_row + r0 + col)) : 0.0f;
        u_sr[j]  = (col < n_rem) ? d_fp16_to_f32(__ldg(us_row + r0 + col)) : 0.0f;
        g_neg[j] = (blk > 1 && col < n_rem && go_sgn != nullptr)
                       ? (((__ldg(go_sgn + ((r0 + col) >> 5)) >> ((r0 + col) & 31)) & 1u) != 0u) : false;
        u_neg[j] = (blk > 1 && col < n_rem && uo_sgn != nullptr)
                       ? (((__ldg(uo_sgn + ((r0 + col) >> 5)) >> ((r0 + col) & 31)) & 1u) != 0u) : false;
    }

    const int lr_c = warp * 16;
    __syncthreads();
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int lt = nt * 8 + (t4 << 1);
        sm.sacc[lt + 0][lr_c + g]     = cg[nt][0]; sm.sacc[lt + 1][lr_c + g]     = cg[nt][1];
        sm.sacc[lt + 0][lr_c + g + 8] = cg[nt][2]; sm.sacc[lt + 1][lr_c + g + 8] = cg[nt][3];
    }
    __syncthreads();

    float g_act[4][4];
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const int lt = warp + ri * 8;
        if (lt < tn) {
            const int lr = b0 + tb0 + lt;
            const int xr = (row_idx != nullptr) ? __ldg(row_idx + lr) : lr;
            const float xs = x_scale[xr];
            const int32_t xm = x_sum[xr];
            const float xmf = (float) xm;
            const float sg_base = ug * xs;
            float gv[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = lane + j * 32;
                gv[j] = (col < n_rem) ? (((float) (sm.sacc[lt][col] - 128 * xm) - cg8 * xmf) * (sg_base * g_sr[j])) : 0.0f;
            }
            if (blk > 1) {
                #pragma unroll
                for (int h = 1; h <= 16; h <<= 1) {
                    if (h < blk) {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float og = __shfl_xor_sync(0xFFFFFFFFu, gv[j], h);
                            gv[j] = (lane & h) ? (og - gv[j]) : (gv[j] + og);
                        }
                    }
                }
                if (blk >= 64) {
                    float a0 = gv[0] + gv[1], a1 = gv[0] - gv[1], a2 = gv[2] + gv[3], a3 = gv[2] - gv[3];
                    if (blk >= 128) { gv[0] = a0 + a2; gv[1] = a1 + a3; gv[2] = a0 - a2; gv[3] = a1 - a3; }
                    else { gv[0] = a0; gv[1] = a1; gv[2] = a2; gv[3] = a3; }
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    gv[j] *= isq;
                    if (g_neg[j]) gv[j] = -gv[j];
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float gvv = gv[j];
                if (limit > 0.0f && gvv > limit) gvv = limit;
                g_act[ri][j] = gvv / (1.0f + expf(-gvv));
            }
        }
    }

    __syncthreads();
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int lt = nt * 8 + (t4 << 1);
        sm.sacc[lt + 0][lr_c + g]     = cu[nt][0]; sm.sacc[lt + 1][lr_c + g]     = cu[nt][1];
        sm.sacc[lt + 0][lr_c + g + 8] = cu[nt][2]; sm.sacc[lt + 1][lr_c + g + 8] = cu[nt][3];
    }
    __syncthreads();

    fitq_pdl_trigger();
    #pragma unroll
    for (int ri = 0; ri < 4; ++ri) {
        const int lt = warp + ri * 8;
        if (lt < tn) {
            const int lr = b0 + tb0 + lt;
            const int xr = (row_idx != nullptr) ? __ldg(row_idx + lr) : lr;
            const float xs = x_scale[xr];
            const int32_t xm = x_sum[xr];
            const float xmf = (float) xm;
            const float su_base = uu * xs;
            float uv[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = lane + j * 32;
                uv[j] = (col < n_rem) ? (((float) (sm.sacc[lt][col] - 128 * xm) - cu8 * xmf) * (su_base * u_sr[j])) : 0.0f;
            }
            if (blk > 1) {
                #pragma unroll
                for (int h = 1; h <= 16; h <<= 1) {
                    if (h < blk) {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float ou = __shfl_xor_sync(0xFFFFFFFFu, uv[j], h);
                            uv[j] = (lane & h) ? (ou - uv[j]) : (uv[j] + ou);
                        }
                    }
                }
                if (blk >= 64) {
                    float b0f = uv[0] + uv[1], b1f = uv[0] - uv[1], b2f = uv[2] + uv[3], b3f = uv[2] - uv[3];
                    if (blk >= 128) { uv[0] = b0f + b2f; uv[1] = b1f + b3f; uv[2] = b0f - b2f; uv[3] = b1f - b3f; }
                    else { uv[0] = b0f; uv[1] = b1f; uv[2] = b2f; uv[3] = b3f; }
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uv[j] *= isq;
                    if (u_neg[j]) uv[j] = -uv[j];
                }
            }
            uint16_t* hout = h16 + (size_t) lr * (size_t) ldh + (size_t) r0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = lane + j * 32;
                if (col < n_rem) {
                    float uvv = uv[j];
                    if (limit > 0.0f) {
                        if (uvv > limit) uvv = limit;
                        else if (uvv < -limit) uvv = -limit;
                    }
                    hout[col] = __half_as_ushort(__float2half(g_act[ri][j] * uvv));
                }
            }
        }
    }
}

// 1-CTA prefix sum building compact list of active 64-row tiles: ((e << 16) | tile_idx).
// Eliminates 85-90% empty CTAs when expert row counts are skewed (Zipf routing in prefill).
__global__ void fitq_build_tiles_kernel(const int* __restrict__ bounds, int n_exp,
                                        uint32_t* __restrict__ tiles, uint32_t* __restrict__ ntiles) {
    __shared__ int s_scan[256];
    const int tid = threadIdx.x;
    int base = 0;
    for (int e0 = 0; e0 < n_exp; e0 += 256) {
        const int e = e0 + tid;
        int nt = 0;
        if (e < n_exp) {
            const int cnt = __ldg(bounds + e + 1) - __ldg(bounds + e);
            nt = (cnt > 0) ? ((cnt + 63) >> 6) : 0;
        }
        s_scan[tid] = nt;
        __syncthreads();
        for (int off = 1; off < 256; off <<= 1) {
            const int add = (tid >= off) ? s_scan[tid - off] : 0;
            __syncthreads();
            s_scan[tid] += add;
            __syncthreads();
        }
        const int excl = (tid > 0) ? s_scan[tid - 1] : 0;
        for (int t = 0; t < nt; ++t) {
            tiles[base + excl + t] = ((uint32_t) e << 16) | (uint32_t) t;
        }
        base += s_scan[255];
        __syncthreads();
    }
    if (tid == 0) *ntiles = (uint32_t) base;
}

// High-throughput prefill Gate+Up BN=64: 256 threads (8 warps x 1 strip/warp), 64 rows/CTA,
// 2x fewer weight reads & tile decodes vs BN=32, 16x fewer global xq loads via cooperative uint4 SMEM!
template <int8_t Code>
__global__ __launch_bounds__(256, 2) void fitq_set_gu_bn64_kernel(const uint8_t* __restrict__ wbase, size_t stride,
                                                                  FitqExpertLayout lay, int n_exp,
                                                                  const int* __restrict__ bounds, int row0,
                                                                  const int* __restrict__ row_idx,
                                                                  int D, int FF, float limit,
                                                                  const int32_t* __restrict__ xq,
                                                                  const float* __restrict__ x_scale,
                                                                  const int32_t* __restrict__ x_sum,
                                                                  uint16_t* __restrict__ h16, int ldh,
                                                                  const uint32_t* __restrict__ tiles,
                                                                  const uint32_t* __restrict__ ntiles) {
    const int slab = blockIdx.x;
    const int r0   = slab * 128;
    if (r0 >= FF) return;
    int e, tb0;
    fitq_pdl_wait();
    if (tiles != nullptr) {
        if ((uint32_t) blockIdx.y >= __ldg(ntiles)) return;
        const uint32_t pk = __ldg(tiles + blockIdx.y);
        e   = (int) (pk >> 16);
        tb0 = (int) ((pk & 0xFFFFu) << 6);
    } else {
        e   = blockIdx.y;
        tb0 = blockIdx.z * 64;
        if (e >= n_exp) return;
    }
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;
    TileLane<Code> tl;
    if constexpr (Code != kPlain8) tl.init(lane);
    const int b0   = __ldg(bounds + e) - row0;
    const int b1   = __ldg(bounds + e + 1) - row0;
    const int cnt  = b1 - b0;
    if (tb0 >= cnt) return;
    const int tn    = min(64, cnt - tb0);
    const int n_rem = min(128, FF - r0);
    const uint8_t* blob = wbase + (size_t) e * stride;

    const int kw      = D >> 2;
    const int tiles_k = D >> 4;
    const int pairs_k = tiles_k >> 1;
    const int quads_k = pairs_k >> 1;
    const size_t tb   = (Code == kPlain8) ? 0u : d_tile_bytes(Code);
    const size_t sstr = (Code == kPlain8) ? ((size_t) D * 16u) : ((size_t) tiles_k * tb);

    const int strip = slab * 8 + warp;
    const bool has_s = (strip * 16) < FF;
    const uint8_t* g_sp = blob + lay.off_streams[0] + (size_t) strip * sstr;
    const uint8_t* u_sp = blob + lay.off_streams[1] + (size_t) strip * sstr;

    __shared__ __align__(16) union {
        int32_t sx[2][64][20];   // 10,240 B: double-buffered 64 rows x 16 int32 (stride 20 = 0 bank conflicts + 16B aligned!)
        int32_t sacc[32][129];   // 16,512 B: single epilogue buffer reused for 2x 32-row halves
    } sm;

    int32_t cg[8][4], cu[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        cg[nt][0] = cg[nt][1] = cg[nt][2] = cg[nt][3] = 0;
        cu[nt][0] = cu[nt][1] = cu[nt][2] = cu[nt][3] = 0;
    }

    // All 256 threads load 64 rows x 4 uint4 (= 16 int32 = k=64) in ONE vectorized instruction!
    const int r_ld = tid >> 2;
    const int c4   = (tid & 3) << 2;
    const int32_t* xq_ld = nullptr;
    if (r_ld < tn) {
        const int lr0 = b0 + tb0 + r_ld;
        const int xr  = (row_idx != nullptr) ? __ldg(row_idx + lr0) : lr0;
        xq_ld = xq + (size_t) xr * (size_t) kw + c4;
    }

    if (quads_k > 0) {
        const uint4 v0 = (xq_ld != nullptr) ? __ldg(reinterpret_cast<const uint4*>(xq_ld)) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sm.sx[0][r_ld][c4]) = v0;
        __syncthreads();
        for (int qk = 0; qk < quads_k; ++qk) {
            const int cur = qk & 1;
            const int nxt = cur ^ 1;
            uint4 nxt_v = make_uint4(0u, 0u, 0u, 0u);
            if (qk + 1 < quads_k && xq_ld != nullptr) {
                nxt_v = __ldg(reinterpret_cast<const uint4*>(xq_ld + ((qk + 1) << 4)));
            }
            if (has_s) {
                #pragma unroll
                for (int pi = 0; pi < 2; ++pi) {
                    const int tc0 = (qk << 2) + (pi << 1);
                    const int k0w = tc0 << 2;
                    const int cw  = (pi << 3) + t4;
                    auto run_mat = [&](const uint8_t* sp, int32_t acc[8][4]) {
                        uint32_t a0, a1, a2, a3;
                        if constexpr (Code == kPlain8) {
                            const uint32_t* r_lo = reinterpret_cast<const uint32_t*>(sp + (size_t) g * (size_t) D + (size_t) k0w * 4u);
                            const uint32_t* r_hi = reinterpret_cast<const uint32_t*>(sp + (size_t) (g + 8) * (size_t) D + (size_t) k0w * 4u);
                            a0 = __ldg(r_lo + t4); a2 = __ldg(r_lo + 4 + t4); a1 = __ldg(r_hi + t4); a3 = __ldg(r_hi + 4 + t4);
                        } else {
                            tl.decode_pair_2(sp + (size_t) tc0 * tb, lane, a0, a1, a2, a3);
                        }
                        #pragma unroll
                        for (int nt = 0; nt < 8; ++nt) {
                            if (nt == 0 || tn > nt * 8) {
                                d_imma_m16n8k32(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3], a0, a1, a2, a3,
                                                (uint32_t) sm.sx[cur][nt * 8 + g][cw],
                                                (uint32_t) sm.sx[cur][nt * 8 + g][cw + 4],
                                                acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
                            }
                        }
                    };
                    run_mat(g_sp, cg);
                    run_mat(u_sp, cu);
                }
            }
            if (qk + 1 < quads_k) {
                *reinterpret_cast<uint4*>(&sm.sx[nxt][r_ld][c4]) = nxt_v;
                __syncthreads();
            }
        }
    }

    const uint16_t* gs_row = reinterpret_cast<const uint16_t*>(blob + lay.off_s_row[0]);
    const uint16_t* us_row = reinterpret_cast<const uint16_t*>(blob + lay.off_s_row[1]);
    const uint32_t* go_sgn = lay.off_out_signs[0] != ~size_t{0}
                                 ? reinterpret_cast<const uint32_t*>(blob + lay.off_out_signs[0]) : nullptr;
    const uint32_t* uo_sgn = lay.off_out_signs[1] != ~size_t{0}
                                 ? reinterpret_cast<const uint32_t*>(blob + lay.off_out_signs[1]) : nullptr;
    const float cg8 = (Code == kPlain8 ? 128.0f : ((float) lay.centre256[0] * (1.0f / 256.0f))) - 128.0f;
    const float cu8 = (Code == kPlain8 ? 128.0f : ((float) lay.centre256[1] * (1.0f / 256.0f))) - 128.0f;
    const float ug  = (Code == kPlain8) ? 1.0f : lay.unit[0];
    const float uu  = (Code == kPlain8) ? 1.0f : lay.unit[1];
    const int blk   = lay.rot_out[0];
    const float isq = (blk > 1) ? d_inv_sqrt_pow2(blk) : 1.0f;

    float g_sr[4], u_sr[4];
    bool g_neg[4], u_neg[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = lane + j * 32;
        g_sr[j]  = (col < n_rem) ? d_fp16_to_f32(__ldg(gs_row + r0 + col)) : 0.0f;
        u_sr[j]  = (col < n_rem) ? d_fp16_to_f32(__ldg(us_row + r0 + col)) : 0.0f;
        g_neg[j] = (blk > 1 && col < n_rem && go_sgn != nullptr)
                       ? (((__ldg(go_sgn + ((r0 + col) >> 5)) >> ((r0 + col) & 31)) & 1u) != 0u) : false;
        u_neg[j] = (blk > 1 && col < n_rem && uo_sgn != nullptr)
                       ? (((__ldg(uo_sgn + ((r0 + col) >> 5)) >> ((r0 + col) & 31)) & 1u) != 0u) : false;
    }

    const int lr_c = warp * 16;
    auto emit_half = [&](int h_base,
                         const int32_t g0[4], const int32_t g1[4], const int32_t g2[4], const int32_t g3[4],
                         const int32_t u0[4], const int32_t u1[4], const int32_t u2[4], const int32_t u3[4]) {
        if (h_base >= tn) return;
        const int h_rows = min(32, tn - h_base);
        __syncthreads();
        sm.sacc[0  + (t4 << 1) + 0][lr_c + g]     = g0[0]; sm.sacc[0  + (t4 << 1) + 1][lr_c + g]     = g0[1];
        sm.sacc[0  + (t4 << 1) + 0][lr_c + g + 8] = g0[2]; sm.sacc[0  + (t4 << 1) + 1][lr_c + g + 8] = g0[3];
        sm.sacc[8  + (t4 << 1) + 0][lr_c + g]     = g1[0]; sm.sacc[8  + (t4 << 1) + 1][lr_c + g]     = g1[1];
        sm.sacc[8  + (t4 << 1) + 0][lr_c + g + 8] = g1[2]; sm.sacc[8  + (t4 << 1) + 1][lr_c + g + 8] = g1[3];
        sm.sacc[16 + (t4 << 1) + 0][lr_c + g]     = g2[0]; sm.sacc[16 + (t4 << 1) + 1][lr_c + g]     = g2[1];
        sm.sacc[16 + (t4 << 1) + 0][lr_c + g + 8] = g2[2]; sm.sacc[16 + (t4 << 1) + 1][lr_c + g + 8] = g2[3];
        sm.sacc[24 + (t4 << 1) + 0][lr_c + g]     = g3[0]; sm.sacc[24 + (t4 << 1) + 1][lr_c + g]     = g3[1];
        sm.sacc[24 + (t4 << 1) + 0][lr_c + g + 8] = g3[2]; sm.sacc[24 + (t4 << 1) + 1][lr_c + g + 8] = g3[3];
        __syncthreads();

        float g_act[4][4];
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int lt = warp + ri * 8;
            if (lt < h_rows) {
                const int lr = b0 + tb0 + h_base + lt;
                const int xr = (row_idx != nullptr) ? __ldg(row_idx + lr) : lr;
                const float xs = x_scale[xr];
                const int32_t xm = x_sum[xr];
                const float xmf = (float) xm;
                const float sg_base = ug * xs;
                float gv[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = lane + j * 32;
                    gv[j] = (col < n_rem) ? (((float) (sm.sacc[lt][col] - 128 * xm) - cg8 * xmf) * (sg_base * g_sr[j])) : 0.0f;
                }
                if (blk > 1) {
                    #pragma unroll
                    for (int h = 1; h <= 16; h <<= 1) {
                        if (h < blk) {
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const float og = __shfl_xor_sync(0xFFFFFFFFu, gv[j], h);
                                gv[j] = (lane & h) ? (og - gv[j]) : (gv[j] + og);
                            }
                        }
                    }
                    if (blk >= 64) {
                        float a0 = gv[0] + gv[1], a1 = gv[0] - gv[1], a2 = gv[2] + gv[3], a3 = gv[2] - gv[3];
                        if (blk >= 128) { gv[0] = a0 + a2; gv[1] = a1 + a3; gv[2] = a0 - a2; gv[3] = a1 - a3; }
                        else { gv[0] = a0; gv[1] = a1; gv[2] = a2; gv[3] = a3; }
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        gv[j] *= isq;
                        if (g_neg[j]) gv[j] = -gv[j];
                    }
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float gvv = gv[j];
                    if (limit > 0.0f && gvv > limit) gvv = limit;
                    g_act[ri][j] = gvv / (1.0f + expf(-gvv));
                }
            }
        }

        __syncthreads();
        sm.sacc[0  + (t4 << 1) + 0][lr_c + g]     = u0[0]; sm.sacc[0  + (t4 << 1) + 1][lr_c + g]     = u0[1];
        sm.sacc[0  + (t4 << 1) + 0][lr_c + g + 8] = u0[2]; sm.sacc[0  + (t4 << 1) + 1][lr_c + g + 8] = u0[3];
        sm.sacc[8  + (t4 << 1) + 0][lr_c + g]     = u1[0]; sm.sacc[8  + (t4 << 1) + 1][lr_c + g]     = u1[1];
        sm.sacc[8  + (t4 << 1) + 0][lr_c + g + 8] = u1[2]; sm.sacc[8  + (t4 << 1) + 1][lr_c + g + 8] = u1[3];
        sm.sacc[16 + (t4 << 1) + 0][lr_c + g]     = u2[0]; sm.sacc[16 + (t4 << 1) + 1][lr_c + g]     = u2[1];
        sm.sacc[16 + (t4 << 1) + 0][lr_c + g + 8] = u2[2]; sm.sacc[16 + (t4 << 1) + 1][lr_c + g + 8] = u2[3];
        sm.sacc[24 + (t4 << 1) + 0][lr_c + g]     = u3[0]; sm.sacc[24 + (t4 << 1) + 1][lr_c + g]     = u3[1];
        sm.sacc[24 + (t4 << 1) + 0][lr_c + g + 8] = u3[2]; sm.sacc[24 + (t4 << 1) + 1][lr_c + g + 8] = u3[3];
        __syncthreads();

        if (h_base + 32 >= tn) fitq_pdl_trigger();
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int lt = warp + ri * 8;
            if (lt < h_rows) {
                const int lr = b0 + tb0 + h_base + lt;
                const int xr = (row_idx != nullptr) ? __ldg(row_idx + lr) : lr;
                const float xs = x_scale[xr];
                const int32_t xm = x_sum[xr];
                const float xmf = (float) xm;
                const float su_base = uu * xs;
                float uv[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = lane + j * 32;
                    uv[j] = (col < n_rem) ? (((float) (sm.sacc[lt][col] - 128 * xm) - cu8 * xmf) * (su_base * u_sr[j])) : 0.0f;
                }
                if (blk > 1) {
                    #pragma unroll
                    for (int h = 1; h <= 16; h <<= 1) {
                        if (h < blk) {
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const float ou = __shfl_xor_sync(0xFFFFFFFFu, uv[j], h);
                                uv[j] = (lane & h) ? (ou - uv[j]) : (uv[j] + ou);
                            }
                        }
                    }
                    if (blk >= 64) {
                        float b0f = uv[0] + uv[1], b1f = uv[0] - uv[1], b2f = uv[2] + uv[3], b3f = uv[2] - uv[3];
                        if (blk >= 128) { uv[0] = b0f + b2f; uv[1] = b1f + b3f; uv[2] = b0f - b2f; uv[3] = b1f - b3f; }
                        else { uv[0] = b0f; uv[1] = b1f; uv[2] = b2f; uv[3] = b3f; }
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uv[j] *= isq;
                        if (u_neg[j]) uv[j] = -uv[j];
                    }
                }
                uint16_t* hout = h16 + (size_t) lr * (size_t) ldh + (size_t) r0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = lane + j * 32;
                    if (col < n_rem) {
                        float uvv = uv[j];
                        if (limit > 0.0f) {
                            if (uvv > limit) uvv = limit;
                            else if (uvv < -limit) uvv = -limit;
                        }
                        hout[col] = __half_as_ushort(__float2half(g_act[ri][j] * uvv));
                    }
                }
            }
        }
    };
    emit_half(0,  cg[0], cg[1], cg[2], cg[3], cu[0], cu[1], cu[2], cu[3]);
    emit_half(32, cg[4], cg[5], cg[6], cg[7], cu[4], cu[5], cu[6], cu[7]);
}

// Zero-empty-CTA, zero-SMEM register-only 1-warp-per-row h16 rotate+quantize (4 rows/CTA)
// Handles all TP4 ranks (FF=512/640, rot_in<=128) with ~40x fewer CTAs than (max_rows, n_exp)!
__global__ __launch_bounds__(128) void fitq_set_rot_h16_warp_kernel(const uint8_t* __restrict__ wbase, size_t stride,
                                                                    FitqExpertLayout lay, int n_exp,
                                                                    const int* __restrict__ bounds, int row0, int nrows,
                                                                    const uint16_t* __restrict__ h16, int ldh, int FF,
                                                                    int32_t* __restrict__ hq,
                                                                    float* __restrict__ h_scale,
                                                                    int32_t* __restrict__ h_sum) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int lr   = blockIdx.x * 4 + warp;
    if (lr >= nrows) return;
    fitq_pdl_wait();
    int e = 0;
    if (lane == 0) {
        const int target = row0 + lr;
        int lo = 0, hi = n_exp - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (__ldg(bounds + mid) <= target) lo = mid;
            else hi = mid - 1;
        }
        e = lo;
    }
    e = __shfl_sync(0xFFFFFFFFu, e, 0);
    const uint8_t* blob = wbase + (size_t) e * stride;
    const uint32_t* in_signs = lay.off_in_signs[2] != ~size_t{0}
                                   ? reinterpret_cast<const uint32_t*>(blob + lay.off_in_signs[2])
                                   : lay.shared_in_signs[2];
    const int rot_in   = lay.rot_in[2];
    const int n_blk128 = FF >> 7;
    const float inv_sq = (rot_in > 1) ? d_inv_sqrt_pow2(rot_in) : 1.0f;
    const uint16_t* xr = h16 + (size_t) lr * (size_t) ldh;
    int32_t* xqr       = hq + (size_t) lr * (size_t) (FF >> 2);

    float rv[8][4];
    float local_max = 0.0f;
    for (int blk = 0; blk < n_blk128; ++blk) {
        const int i0 = (blk << 7) + (lane << 2);
        const ushort4 hv = __ldg(reinterpret_cast<const ushort4*>(xr + i0));
        float v0 = __half2float(__ushort_as_half(hv.x));
        float v1 = __half2float(__ushort_as_half(hv.y));
        float v2 = __half2float(__ushort_as_half(hv.z));
        float v3 = __half2float(__ushort_as_half(hv.w));
        if (rot_in > 1 && in_signs != nullptr) {
            const uint32_t sw = __ldg(in_signs + (i0 >> 5)) >> (i0 & 31);
            if (sw & 1u) v0 = -v0;
            if (sw & 2u) v1 = -v1;
            if (sw & 4u) v2 = -v2;
            if (sw & 8u) v3 = -v3;
        }
        if (rot_in > 1) {
            const float a0 = v0 + v1, a1 = v0 - v1;
            const float a2 = v2 + v3, a3 = v2 - v3;
            v0 = a0 + a2; v2 = a0 - a2;
            v1 = a1 + a3; v3 = a1 - a3;
            #pragma unroll
            for (int m = 1; m <= 16; m <<= 1) {
                if ((m << 2) < rot_in) {
                    const float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, m);
                    const float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, m);
                    const float o2 = __shfl_xor_sync(0xFFFFFFFFu, v2, m);
                    const float o3 = __shfl_xor_sync(0xFFFFFFFFu, v3, m);
                    if (lane & m) {
                        v0 = o0 - v0; v1 = o1 - v1; v2 = o2 - v2; v3 = o3 - v3;
                    } else {
                        v0 = v0 + o0; v1 = v1 + o1; v2 = v2 + o2; v3 = v3 + o3;
                    }
                }
            }
        }
        v0 *= inv_sq; v1 *= inv_sq; v2 *= inv_sq; v3 *= inv_sq;
        rv[blk][0] = v0; rv[blk][1] = v1; rv[blk][2] = v2; rv[blk][3] = v3;
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    const float sc    = local_max > 0.0f ? (local_max * (1.0f / 127.0f)) : 0.0f;
    const float inv_s = local_max > 0.0f ? (127.0f / local_max) : 0.0f;
    fitq_pdl_trigger();
    int32_t local_sum = 0;
    for (int blk = 0; blk < n_blk128; ++blk) {
        const int i0 = (blk << 7) + (lane << 2);
        const int q0 = max(-127, min(127, __float2int_rn(rv[blk][0] * inv_s)));
        const int q1 = max(-127, min(127, __float2int_rn(rv[blk][1] * inv_s)));
        const int q2 = max(-127, min(127, __float2int_rn(rv[blk][2] * inv_s)));
        const int q3 = max(-127, min(127, __float2int_rn(rv[blk][3] * inv_s)));
        local_sum += q0 + q1 + q2 + q3;
        xqr[i0 >> 2] = (int32_t) (((uint32_t) (uint8_t) (int8_t) q0) |
                                  (((uint32_t) (uint8_t) (int8_t) q1) << 8) |
                                  (((uint32_t) (uint8_t) (int8_t) q2) << 16) |
                                  (((uint32_t) (uint8_t) (int8_t) q3) << 24));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
    if (lane == 0) {
        h_scale[lr] = sc;
        h_sum[lr]   = local_sum;
    }
}

// Rotate+quantize h16 rows of a set of experts (flat grid dim3(nrows): zero empty CTAs!)
__global__ void fitq_set_rot_h16_kernel(const uint8_t* __restrict__ wbase, size_t stride, FitqExpertLayout lay,
                                        int n_exp, const int* __restrict__ bounds, int row0, int nrows,
                                        const uint16_t* __restrict__ h16, int ldh, int FF,
                                        int32_t* __restrict__ hq, float* __restrict__ h_scale,
                                        int32_t* __restrict__ h_sum) {
    extern __shared__ float s_row[];
    __shared__ int s_e;
    const int lr = blockIdx.x;
    if (lr >= nrows) return;
    fitq_pdl_wait();
    if (threadIdx.x == 0) {
        const int target = row0 + lr;
        int lo = 0, hi = n_exp - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (__ldg(bounds + mid) <= target) lo = mid;
            else hi = mid - 1;
        }
        s_e = lo;
    }
    __syncthreads();
    const int e = s_e;
    const uint8_t* blob = wbase + (size_t) e * stride;
    const uint32_t* in_signs = lay.off_in_signs[2] != ~size_t{0}
                                   ? reinterpret_cast<const uint32_t*>(blob + lay.off_in_signs[2])
                                   : lay.shared_in_signs[2];
    d_rot_a8_row<uint16_t>(threadIdx.x, s_row, h16 + (size_t) lr * (size_t) ldh, FF, lay.rot_in[2], in_signs, 0,
                           hq + (size_t) lr * (size_t) (FF >> 2), h_scale + lr, h_sum + lr);
}

// 128 threads (4 warps x 2 strips/warp), BN = 16 rows/CTA -> full occupancy & SM saturation on DS4_RING_MB=64!
template <int8_t Code>
__global__ __launch_bounds__(128) void fitq_set_down_kernel(const uint8_t* __restrict__ wbase, size_t stride,
                                                            FitqExpertLayout lay, int n_exp,
                                                            const int* __restrict__ bounds, int row0,
                                                            int D, int FF,
                                                            const int32_t* __restrict__ hq,
                                                            const float* __restrict__ h_scale,
                                                            const int32_t* __restrict__ h_sum,
                                                            float* __restrict__ y, int ldy,
                                                            const int* __restrict__ acc_tok,
                                                            const float* __restrict__ acc_w) {
    const int slab = blockIdx.x;
    const int e    = blockIdx.y;
    const int tb0  = blockIdx.z * 16;
    const int r0   = slab * 128;
    if (r0 >= D || e >= n_exp) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;
    TileLane<Code> tl;
    if constexpr (Code != kPlain8) tl.init(lane);
    fitq_pdl_wait();
    const int b0   = __ldg(bounds + e) - row0;
    const int b1   = __ldg(bounds + e + 1) - row0;
    const int cnt  = b1 - b0;
    if (tb0 >= cnt) return;
    const int tn    = min(16, cnt - tb0);
    const int n_rem = min(128, D - r0);
    const uint8_t* blob = wbase + (size_t) e * stride;

    const int kw      = FF >> 2;
    const int tiles_k = FF >> 4;
    const int pairs_k = tiles_k >> 1;
    const size_t tb   = (Code == kPlain8) ? 0u : d_tile_bytes(Code);
    const size_t sstr = (Code == kPlain8) ? ((size_t) FF * 16u) : ((size_t) tiles_k * tb);

    const int strip_base = slab * 8 + warp * 2;
    const bool has_s0 = (strip_base * 16) < D;
    const bool has_s1 = ((strip_base + 1) * 16) < D;
    const uint8_t* sp0 = blob + lay.off_streams[2] + (size_t) strip_base * sstr;
    const uint8_t* sp1 = sp0 + sstr;

    int32_t c0[2][2][4];
    #pragma unroll
    for (int st = 0; st < 2; ++st)
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            c0[st][nt][0] = c0[st][nt][1] = c0[st][nt][2] = c0[st][nt][3] = 0;

    for (int pk = 0; pk < pairs_k; ++pk) {
        const int tc0 = pk << 1;
        const int k0w = tc0 << 2;
        uint32_t b0v[2], b1v[2];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int lr = b0 + tb0 + nt * 8 + g;
            if (nt * 8 + g < tn) {
                const int32_t* hqt = hq + (size_t) lr * (size_t) kw + k0w;
                b0v[nt] = (uint32_t) __ldg(hqt + t4);
                b1v[nt] = (uint32_t) __ldg(hqt + 4 + t4);
            } else { b0v[nt] = 0u; b1v[nt] = 0u; }
        }
        auto run_strip = [&](const uint8_t* sp, int32_t acc[2][4]) {
            uint32_t a0, a1, a2, a3;
            if constexpr (Code == kPlain8) {
                const uint32_t* r_lo = reinterpret_cast<const uint32_t*>(sp + (size_t) g * (size_t) FF + (size_t) k0w * 4u);
                const uint32_t* r_hi = reinterpret_cast<const uint32_t*>(sp + (size_t) (g + 8) * (size_t) FF + (size_t) k0w * 4u);
                a0 = __ldg(r_lo + t4); a2 = __ldg(r_lo + 4 + t4); a1 = __ldg(r_hi + t4); a3 = __ldg(r_hi + 4 + t4);
            } else {
                tl.decode_pair_2(sp + (size_t) tc0 * tb, lane, a0, a1, a2, a3);
            }
            d_imma_m16n8k32(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0v[0], b1v[0],
                            acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
            if (tn > 8)
                d_imma_m16n8k32(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b0v[1], b1v[1],
                                acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
        };
        if (has_s0) run_strip(sp0, c0[0]);
        if (has_s1) run_strip(sp1, c0[1]);
    }

    __shared__ int32_t s_acc[16][129];
    #pragma unroll
    for (int st = 0; st < 2; ++st) {
        const int lr = warp * 32 + st * 16;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int lt = nt * 8 + (t4 << 1);
            s_acc[lt + 0][lr + g] = c0[st][nt][0]; s_acc[lt + 1][lr + g] = c0[st][nt][1];
            s_acc[lt + 0][lr + g + 8] = c0[st][nt][2]; s_acc[lt + 1][lr + g + 8] = c0[st][nt][3];
        }
    }
    __syncthreads();

    const uint16_t* ds_row = reinterpret_cast<const uint16_t*>(blob + lay.off_s_row[2]);
    const uint32_t* do_sgn = lay.off_out_signs[2] != ~size_t{0}
                                 ? reinterpret_cast<const uint32_t*>(blob + lay.off_out_signs[2]) : nullptr;
    const float c8  = (Code == kPlain8 ? 128.0f : ((float) lay.centre256[2] * (1.0f / 256.0f))) - 128.0f;
    const float ud  = (Code == kPlain8) ? 1.0f : lay.unit[2];
    const int blk   = lay.rot_out[2];
    const float isq = (blk > 1) ? d_inv_sqrt_pow2(blk) : 1.0f;

    float d_sr[4];
    bool d_neg[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = lane + j * 32;
        d_sr[j]  = (col < n_rem) ? d_fp16_to_f32(__ldg(ds_row + r0 + col)) : 0.0f;
        d_neg[j] = (blk > 1 && col < n_rem && do_sgn != nullptr)
                       ? (((__ldg(do_sgn + ((r0 + col) >> 5)) >> ((r0 + col) & 31)) & 1u) != 0u) : false;
    }

    fitq_pdl_trigger();
    const bool fused = (acc_tok != nullptr && acc_w != nullptr);
    for (int lt = warp; lt < tn; lt += 4) {
        const int lr = b0 + tb0 + lt;
        const float hs = h_scale[lr];
        const int32_t hm = h_sum[lr];
        const float hmf = (float) hm;
        const float s_base = ud * hs;
        float v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = lane + j * 32;
            v[j] = (col < n_rem) ? (((float) (s_acc[lt][col] - 128 * hm) - c8 * hmf) * (s_base * d_sr[j])) : 0.0f;
        }
        if (blk > 1) {
            #pragma unroll
            for (int h = 1; h <= 16; h <<= 1) {
                if (h < blk) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float ov = __shfl_xor_sync(0xFFFFFFFFu, v[j], h);
                        v[j] = (lane & h) ? (ov - v[j]) : (v[j] + ov);
                    }
                }
            }
            if (blk >= 64) {
                float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
                if (blk >= 128) {
                    v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
                } else {
                    v[0] = a0; v[1] = a1; v[2] = a2; v[3] = a3;
                }
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] *= isq;
                if (d_neg[j]) v[j] = -v[j];
            }
        }
        if (fused) {
            const int dst_tok = __ldg(acc_tok + lr);
            const float w = __ldg(acc_w + lr);
            float* yout = y + (size_t) dst_tok * (size_t) ldy + (size_t) r0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = lane + j * 32;
                if (col < n_rem) atomicAdd(yout + col, w * v[j]);
            }
        } else {
            float* yout = y + (size_t) lr * (size_t) ldy + (size_t) r0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = lane + j * 32;
                if (col < n_rem) yout[col] = v[j];
            }
        }
    }
}

// High-throughput prefill Down BN=32: 256 threads (8 warps x 1 strip/warp), cooperative uint4 SMEM hq staging!
template <int8_t Code>
__global__ __launch_bounds__(256) void fitq_set_down_bn32_kernel(const uint8_t* __restrict__ wbase, size_t stride,
                                                                 FitqExpertLayout lay, int n_exp,
                                                                 const int* __restrict__ bounds, int row0,
                                                                 int D, int FF,
                                                                 const int32_t* __restrict__ hq,
                                                                 const float* __restrict__ h_scale,
                                                                 const int32_t* __restrict__ h_sum,
                                                                 float* __restrict__ y, int ldy,
                                                                 const int* __restrict__ acc_tok,
                                                                 const float* __restrict__ acc_w) {
    const int slab = blockIdx.x;
    const int e    = blockIdx.y;
    const int tb0  = blockIdx.z * 32;
    const int r0   = slab * 128;
    if (r0 >= D || e >= n_exp) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;
    TileLane<Code> tl;
    if constexpr (Code != kPlain8) tl.init(lane);
    fitq_pdl_wait();
    const int b0   = __ldg(bounds + e) - row0;
    const int b1   = __ldg(bounds + e + 1) - row0;
    const int cnt  = b1 - b0;
    if (tb0 >= cnt) return;
    const int tn    = min(32, cnt - tb0);
    const int n_rem = min(128, D - r0);
    const uint8_t* blob = wbase + (size_t) e * stride;

    const int kw      = FF >> 2;
    const int tiles_k = FF >> 4;
    const int pairs_k = tiles_k >> 1;
    const int quads_k = pairs_k >> 1;
    const size_t tb   = (Code == kPlain8) ? 0u : d_tile_bytes(Code);
    const size_t sstr = (Code == kPlain8) ? ((size_t) FF * 16u) : ((size_t) tiles_k * tb);

    const int strip = slab * 8 + warp;
    const bool has_s = (strip * 16) < D;
    const uint8_t* sp = blob + lay.off_streams[2] + (size_t) strip * sstr;

    __shared__ __align__(16) union {
        int32_t sx[2][32][20];
        int32_t sacc[32][129];
    } sm;

    int32_t c0[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) c0[nt][0] = c0[nt][1] = c0[nt][2] = c0[nt][3] = 0;

    const int r_ld = tid >> 2;
    const int c4   = (tid & 3) << 2;
    const int32_t* hq_ld = (tid < 128 && r_ld < tn) ? (hq + (size_t) (b0 + tb0 + r_ld) * (size_t) kw + c4) : nullptr;

    if (quads_k > 0) {
        if (tid < 128) {
            const uint4 v0 = (hq_ld != nullptr) ? __ldg(reinterpret_cast<const uint4*>(hq_ld)) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm.sx[0][r_ld][c4]) = v0;
        }
        __syncthreads();
        for (int qk = 0; qk < quads_k; ++qk) {
            const int cur = qk & 1;
            const int nxt = cur ^ 1;
            uint4 nxt_v = make_uint4(0u, 0u, 0u, 0u);
            if (qk + 1 < quads_k && tid < 128 && hq_ld != nullptr) {
                nxt_v = __ldg(reinterpret_cast<const uint4*>(hq_ld + ((qk + 1) << 4)));
            }
            if (has_s) {
                #pragma unroll
                for (int pi = 0; pi < 2; ++pi) {
                    const int tc0 = (qk << 2) + (pi << 1);
                    const int k0w = tc0 << 2;
                    const int cw  = (pi << 3) + t4;
                    uint32_t a0, a1, a2, a3;
                    if constexpr (Code == kPlain8) {
                        const uint32_t* r_lo = reinterpret_cast<const uint32_t*>(sp + (size_t) g * (size_t) FF + (size_t) k0w * 4u);
                        const uint32_t* r_hi = reinterpret_cast<const uint32_t*>(sp + (size_t) (g + 8) * (size_t) FF + (size_t) k0w * 4u);
                        a0 = __ldg(r_lo + t4); a2 = __ldg(r_lo + 4 + t4); a1 = __ldg(r_hi + t4); a3 = __ldg(r_hi + 4 + t4);
                    } else {
                        tl.decode_pair_2(sp + (size_t) tc0 * tb, lane, a0, a1, a2, a3);
                    }
                    d_imma_m16n8k32(c0[0][0], c0[0][1], c0[0][2], c0[0][3], a0, a1, a2, a3,
                                    (uint32_t) sm.sx[cur][g][cw], (uint32_t) sm.sx[cur][g][cw + 4],
                                    c0[0][0], c0[0][1], c0[0][2], c0[0][3]);
                    if (tn > 8)
                        d_imma_m16n8k32(c0[1][0], c0[1][1], c0[1][2], c0[1][3], a0, a1, a2, a3,
                                        (uint32_t) sm.sx[cur][8 + g][cw], (uint32_t) sm.sx[cur][8 + g][cw + 4],
                                        c0[1][0], c0[1][1], c0[1][2], c0[1][3]);
                    if (tn > 16)
                        d_imma_m16n8k32(c0[2][0], c0[2][1], c0[2][2], c0[2][3], a0, a1, a2, a3,
                                        (uint32_t) sm.sx[cur][16 + g][cw], (uint32_t) sm.sx[cur][16 + g][cw + 4],
                                        c0[2][0], c0[2][1], c0[2][2], c0[2][3]);
                    if (tn > 24)
                        d_imma_m16n8k32(c0[3][0], c0[3][1], c0[3][2], c0[3][3], a0, a1, a2, a3,
                                        (uint32_t) sm.sx[cur][24 + g][cw], (uint32_t) sm.sx[cur][24 + g][cw + 4],
                                        c0[3][0], c0[3][1], c0[3][2], c0[3][3]);
                }
            }
            if (qk + 1 < quads_k) {
                if (tid < 128) *reinterpret_cast<uint4*>(&sm.sx[nxt][r_ld][c4]) = nxt_v;
                __syncthreads();
            }
        }
    }

    __syncthreads();
    const int lr_c = warp * 16;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int lt = nt * 8 + (t4 << 1);
        sm.sacc[lt + 0][lr_c + g]     = c0[nt][0]; sm.sacc[lt + 1][lr_c + g]     = c0[nt][1];
        sm.sacc[lt + 0][lr_c + g + 8] = c0[nt][2]; sm.sacc[lt + 1][lr_c + g + 8] = c0[nt][3];
    }
    __syncthreads();

    const uint16_t* ds_row = reinterpret_cast<const uint16_t*>(blob + lay.off_s_row[2]);
    const uint32_t* do_sgn = lay.off_out_signs[2] != ~size_t{0}
                                 ? reinterpret_cast<const uint32_t*>(blob + lay.off_out_signs[2]) : nullptr;
    const float c8  = (Code == kPlain8 ? 128.0f : ((float) lay.centre256[2] * (1.0f / 256.0f))) - 128.0f;
    const float ud  = (Code == kPlain8) ? 1.0f : lay.unit[2];
    const int blk   = lay.rot_out[2];
    const float isq = (blk > 1) ? d_inv_sqrt_pow2(blk) : 1.0f;

    float d_sr[4];
    bool d_neg[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = lane + j * 32;
        d_sr[j]  = (col < n_rem) ? d_fp16_to_f32(__ldg(ds_row + r0 + col)) : 0.0f;
        d_neg[j] = (blk > 1 && col < n_rem && do_sgn != nullptr)
                       ? (((__ldg(do_sgn + ((r0 + col) >> 5)) >> ((r0 + col) & 31)) & 1u) != 0u) : false;
    }

    fitq_pdl_trigger();
    const bool fused = (acc_tok != nullptr && acc_w != nullptr);
    for (int lt = warp; lt < tn; lt += 8) {
        const int lr = b0 + tb0 + lt;
        const float hs = h_scale[lr];
        const int32_t hm = h_sum[lr];
        const float hmf = (float) hm;
        const float s_base = ud * hs;
        float v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = lane + j * 32;
            v[j] = (col < n_rem) ? (((float) (sm.sacc[lt][col] - 128 * hm) - c8 * hmf) * (s_base * d_sr[j])) : 0.0f;
        }
        if (blk > 1) {
            #pragma unroll
            for (int h = 1; h <= 16; h <<= 1) {
                if (h < blk) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float ov = __shfl_xor_sync(0xFFFFFFFFu, v[j], h);
                        v[j] = (lane & h) ? (ov - v[j]) : (v[j] + ov);
                    }
                }
            }
            if (blk >= 64) {
                float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
                if (blk >= 128) { v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3; }
                else { v[0] = a0; v[1] = a1; v[2] = a2; v[3] = a3; }
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] *= isq;
                if (d_neg[j]) v[j] = -v[j];
            }
        }
        if (fused) {
            const int dst_tok = __ldg(acc_tok + lr);
            const float w = __ldg(acc_w + lr);
            float* yout = y + (size_t) dst_tok * (size_t) ldy + (size_t) r0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = lane + j * 32;
                if (col < n_rem) atomicAdd(yout + col, w * v[j]);
            }
        } else {
            float* yout = y + (size_t) lr * (size_t) ldy + (size_t) r0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = lane + j * 32;
                if (col < n_rem) yout[col] = v[j];
            }
        }
    }
}

// High-throughput prefill Down BN=64: 256 threads (8 warps x 1 strip/warp), 64 rows/CTA,
// 4x fewer weight reads & tile decodes vs BN=16, 16x fewer global hq loads via cooperative uint4 SMEM!
template <int8_t Code>
__global__ __launch_bounds__(256, 3) void fitq_set_down_bn64_kernel(const uint8_t* __restrict__ wbase, size_t stride,
                                                                    FitqExpertLayout lay, int n_exp,
                                                                    const int* __restrict__ bounds, int row0,
                                                                    int D, int FF,
                                                                    const int32_t* __restrict__ hq,
                                                                    const float* __restrict__ h_scale,
                                                                    const int32_t* __restrict__ h_sum,
                                                                    float* __restrict__ y, int ldy,
                                                                    const int* __restrict__ acc_tok,
                                                                    const float* __restrict__ acc_w,
                                                                    const uint32_t* __restrict__ tiles,
                                                                    const uint32_t* __restrict__ ntiles) {
    const int slab = blockIdx.x;
    const int r0   = slab * 128;
    if (r0 >= D) return;
    int e, tb0;
    fitq_pdl_wait();
    if (tiles != nullptr) {
        if ((uint32_t) blockIdx.y >= __ldg(ntiles)) return;
        const uint32_t pk = __ldg(tiles + blockIdx.y);
        e   = (int) (pk >> 16);
        tb0 = (int) ((pk & 0xFFFFu) << 6);
    } else {
        e   = blockIdx.y;
        tb0 = blockIdx.z * 64;
        if (e >= n_exp) return;
    }
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t4   = lane & 3;
    TileLane<Code> tl;
    if constexpr (Code != kPlain8) tl.init(lane);
    const int b0   = __ldg(bounds + e) - row0;
    const int b1   = __ldg(bounds + e + 1) - row0;
    const int cnt  = b1 - b0;
    if (tb0 >= cnt) return;
    const int tn    = min(64, cnt - tb0);
    const int n_rem = min(128, D - r0);
    const uint8_t* blob = wbase + (size_t) e * stride;

    const int kw      = FF >> 2;
    const int tiles_k = FF >> 4;
    const int pairs_k = tiles_k >> 1;
    const int quads_k = pairs_k >> 1;
    const size_t tb   = (Code == kPlain8) ? 0u : d_tile_bytes(Code);
    const size_t sstr = (Code == kPlain8) ? ((size_t) FF * 16u) : ((size_t) tiles_k * tb);

    const int strip = slab * 8 + warp;
    const bool has_s = (strip * 16) < D;
    const uint8_t* sp = blob + lay.off_streams[2] + (size_t) strip * sstr;

    __shared__ __align__(16) union {
        int32_t sx[2][64][20];   // 10,240 B: double-buffered 64 rows x 16 int32 (0 bank conflicts!)
        int32_t sacc[32][129];   // 16,512 B: epilogue buffer reused for 2x 32-row halves
    } sm;

    int32_t c0[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) c0[nt][0] = c0[nt][1] = c0[nt][2] = c0[nt][3] = 0;

    const int r_ld = tid >> 2;
    const int c4   = (tid & 3) << 2;
    const int32_t* hq_ld = (r_ld < tn) ? (hq + (size_t) (b0 + tb0 + r_ld) * (size_t) kw + c4) : nullptr;

    if (quads_k > 0) {
        const uint4 v0 = (hq_ld != nullptr) ? __ldg(reinterpret_cast<const uint4*>(hq_ld)) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sm.sx[0][r_ld][c4]) = v0;
        __syncthreads();
        for (int qk = 0; qk < quads_k; ++qk) {
            const int cur = qk & 1;
            const int nxt = cur ^ 1;
            uint4 nxt_v = make_uint4(0u, 0u, 0u, 0u);
            if (qk + 1 < quads_k && hq_ld != nullptr) {
                nxt_v = __ldg(reinterpret_cast<const uint4*>(hq_ld + ((qk + 1) << 4)));
            }
            if (has_s) {
                #pragma unroll
                for (int pi = 0; pi < 2; ++pi) {
                    const int tc0 = (qk << 2) + (pi << 1);
                    const int k0w = tc0 << 2;
                    const int cw  = (pi << 3) + t4;
                    uint32_t a0, a1, a2, a3;
                    if constexpr (Code == kPlain8) {
                        const uint32_t* r_lo = reinterpret_cast<const uint32_t*>(sp + (size_t) g * (size_t) FF + (size_t) k0w * 4u);
                        const uint32_t* r_hi = reinterpret_cast<const uint32_t*>(sp + (size_t) (g + 8) * (size_t) FF + (size_t) k0w * 4u);
                        a0 = __ldg(r_lo + t4); a2 = __ldg(r_lo + 4 + t4); a1 = __ldg(r_hi + t4); a3 = __ldg(r_hi + 4 + t4);
                    } else {
                        tl.decode_pair_2(sp + (size_t) tc0 * tb, lane, a0, a1, a2, a3);
                    }
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        if (nt == 0 || tn > nt * 8) {
                            d_imma_m16n8k32(c0[nt][0], c0[nt][1], c0[nt][2], c0[nt][3], a0, a1, a2, a3,
                                            (uint32_t) sm.sx[cur][nt * 8 + g][cw],
                                            (uint32_t) sm.sx[cur][nt * 8 + g][cw + 4],
                                            c0[nt][0], c0[nt][1], c0[nt][2], c0[nt][3]);
                        }
                    }
                }
            }
            if (qk + 1 < quads_k) {
                *reinterpret_cast<uint4*>(&sm.sx[nxt][r_ld][c4]) = nxt_v;
                __syncthreads();
            }
        }
    }

    const uint16_t* ds_row = reinterpret_cast<const uint16_t*>(blob + lay.off_s_row[2]);
    const uint32_t* do_sgn = lay.off_out_signs[2] != ~size_t{0}
                                 ? reinterpret_cast<const uint32_t*>(blob + lay.off_out_signs[2]) : nullptr;
    const float c8  = (Code == kPlain8 ? 128.0f : ((float) lay.centre256[2] * (1.0f / 256.0f))) - 128.0f;
    const float ud  = (Code == kPlain8) ? 1.0f : lay.unit[2];
    const int blk   = lay.rot_out[2];
    const float isq = (blk > 1) ? d_inv_sqrt_pow2(blk) : 1.0f;

    float d_sr[4];
    bool d_neg[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = lane + j * 32;
        d_sr[j]  = (col < n_rem) ? d_fp16_to_f32(__ldg(ds_row + r0 + col)) : 0.0f;
        d_neg[j] = (blk > 1 && col < n_rem && do_sgn != nullptr)
                       ? (((__ldg(do_sgn + ((r0 + col) >> 5)) >> ((r0 + col) & 31)) & 1u) != 0u) : false;
    }

    const int lr_c = warp * 16;
    const bool fused = (acc_tok != nullptr && acc_w != nullptr);
    for (int half = 0; half < 2; ++half) {
        const int h_base = half * 32;
        if (h_base >= tn) break;
        const int h_rows = min(32, tn - h_base);
        __syncthreads();
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int lt = nt * 8 + (t4 << 1);
            sm.sacc[lt + 0][lr_c + g]     = c0[half * 4 + nt][0];
            sm.sacc[lt + 1][lr_c + g]     = c0[half * 4 + nt][1];
            sm.sacc[lt + 0][lr_c + g + 8] = c0[half * 4 + nt][2];
            sm.sacc[lt + 1][lr_c + g + 8] = c0[half * 4 + nt][3];
        }
        __syncthreads();
        if (h_base + 32 >= tn) fitq_pdl_trigger();
        for (int lt = warp; lt < h_rows; lt += 8) {
            const int lr = b0 + tb0 + h_base + lt;
            const float hs = h_scale[lr];
            const int32_t hm = h_sum[lr];
            const float hmf = (float) hm;
            const float s_base = ud * hs;
            float v[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = lane + j * 32;
                v[j] = (col < n_rem) ? (((float) (sm.sacc[lt][col] - 128 * hm) - c8 * hmf) * (s_base * d_sr[j])) : 0.0f;
            }
            if (blk > 1) {
                #pragma unroll
                for (int h = 1; h <= 16; h <<= 1) {
                    if (h < blk) {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float ov = __shfl_xor_sync(0xFFFFFFFFu, v[j], h);
                            v[j] = (lane & h) ? (ov - v[j]) : (v[j] + ov);
                        }
                    }
                }
                if (blk >= 64) {
                    float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
                    if (blk >= 128) { v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3; }
                    else { v[0] = a0; v[1] = a1; v[2] = a2; v[3] = a3; }
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v[j] *= isq;
                    if (d_neg[j]) v[j] = -v[j];
                }
            }
            if (fused) {
                const int dst_tok = __ldg(acc_tok + lr);
                const float w = __ldg(acc_w + lr);
                float* yout = y + (size_t) dst_tok * (size_t) ldy + (size_t) r0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = lane + j * 32;
                    if (col < n_rem) atomicAdd(yout + col, w * v[j]);
                }
            } else {
                float* yout = y + (size_t) lr * (size_t) ldy + (size_t) r0;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = lane + j * 32;
                    if (col < n_rem) yout[col] = v[j];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 9: FITQ Engram dequantizers (int8row & packedrow_t4)
template <bool OutF16>
__global__ void fitq_engram_int8row_kernel(const uint8_t* __restrict__ raw, int nrows, int hd, void* __restrict__ out) {
    const int r = blockIdx.x;
    const int c = threadIdx.x;
    if (r >= nrows || c >= hd) return;
    const size_t stride = (size_t) hd + 2u;  // [hd u8 | 2B fp16 scale]
    const uint8_t* row = raw + (size_t) r * stride;
    uint16_t sh = (uint16_t) row[hd] | ((uint16_t) row[hd + 1] << 8);
    const float sc = d_fp16_to_f32(sh);
    const float v = sc * (float) ((int32_t) row[c] - 128);
    if constexpr (OutF16) {
        reinterpret_cast<uint16_t*>(out)[(size_t) r * (size_t) hd + c] = __half_as_ushort(__float2half(v));
    } else {
        reinterpret_cast<float*>(out)[(size_t) r * (size_t) hd + c] = v;
    }
}

template <bool OutF16>
__global__ void fitq_engram_packedrow_t4_kernel(const uint8_t* __restrict__ raw, int nrows, int hd, float unit,
                                                void* __restrict__ out) {
    // Assumes hd multiple of 256 (standard DeepSeek-V4.1 Engram head_dim = 256 -> 1 ring of 32 u32 words = 128 B + 2 B scale)
    __shared__ uint32_t s_ring[32];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;  // 64 threads -> 4 values each
    if (r >= nrows || tid >= 64) return;
    const size_t wbytes = (size_t) (hd / 256) * 128u;
    const size_t stride = wbytes + 2u;
    const uint8_t* row = raw + (size_t) r * stride;
    const uint16_t sh = (uint16_t) row[wbytes] | ((uint16_t) row[wbytes + 1] << 8);
    const float sc = d_fp16_to_f32(sh) * unit;
    constexpr float centre = 7296.0f / 256.0f;
    for (int blk = 0; blk < hd / 256; ++blk) {
        const uint8_t* bsrc = row + (size_t) blk * 128u;
        if (tid < 32) {
            const uint8_t* p = bsrc + tid * 4;
            s_ring[tid] = (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
        }
        __syncthreads();
        const int32_t st = ((tid + 1) * 8 - 32) & 511;
        const int32_t wi = st >> 5, bo = st & 31;
        const uint32_t x = __funnelshift_l(s_ring[(wi + 1) & 15], s_ring[wi], bo);
        const uint32_t a = x * d_split_k0(tid);
        const uint32_t b = x * d_split_k1(tid);
        const uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu) + (b & 0x0F0F0F0Fu);
        const uint32_t fv = (s_ring[16 + (tid >> 2)] >> (2 * (tid & 3))) & 0x03030303u;
        const uint32_t q4 = cv + (fv << 2);
        const int base = blk * 256 + tid * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v = ((float) ((q4 >> (8 * j)) & 0xFFu) - centre) * sc;
            if constexpr (OutF16) {
                reinterpret_cast<uint16_t*>(out)[(size_t) r * (size_t) hd + base + j] = __half_as_ushort(__float2half(v));
            } else {
                reinterpret_cast<float*>(out)[(size_t) r * (size_t) hd + base + j] = v;
            }
        }
        __syncthreads();
    }
}

// A code id with no CUDA kernel reaching a launch: packs with unknown code ids are refused when they are loaded
// (FitqPackIndex::load), so this is a caller's bug; stop rather than run the streams as another code.
[[noreturn]] inline void fitq_bad_code(int code, const char* where) {
    std::fprintf(stderr, "ds4_fitq: %s: FITQ code id %d has no CUDA kernel\n", where, code);
    std::abort();
}

// Dispatch macros for the 8 FITQ 1.0 codes (-1..6) the CUDA kernels cover
#define DISPATCH_FITQ_CODE(CODE_EXPR, FN, ...) \
    switch (CODE_EXPR) { \
        case -1: FN<-1>(__VA_ARGS__); break; \
        case 0:  FN<0>(__VA_ARGS__); break;  \
        case 1:  FN<1>(__VA_ARGS__); break;  \
        case 2:  FN<2>(__VA_ARGS__); break;  \
        case 3:  FN<3>(__VA_ARGS__); break;  \
        case 4:  FN<4>(__VA_ARGS__); break;  \
        case 5:  FN<5>(__VA_ARGS__); break;  \
        case 6:  FN<6>(__VA_ARGS__); break;  \
        default: fitq_bad_code((int) (CODE_EXPR), #FN); \
    }

template <int8_t Code>
void launch_mv_code(int cc_major, const FitqMatDesc& d, int T, int ks, const int32_t* xq, const float* xs, const int32_t* xm,
                    float alpha, float beta, float* y, size_t y_cs, int32_t* acc_i32, uint32_t* done_cnt,
                    cudaStream_t s) {
    const dim3 grid((unsigned) ((d.n + 127) / 128), (unsigned) ks, 1);
    if (T <= 8) {
        fitq_pdl_launch(cc_major, fitq_imma_mv_kernel<Code, 1>, grid, dim3(128), 0, s,
                        d.streams, d.s_row, d.out_signs, d.out_bit_off, d.n, d.k, d.rot_out, d.unit, d.centre256,
                        xq, xs, xm, T, alpha, beta, y, y_cs, ks, acc_i32, done_cnt);
    } else {
        fitq_pdl_launch(cc_major, fitq_imma_mv_kernel<Code, 2>, grid, dim3(128), 0, s,
                        d.streams, d.s_row, d.out_signs, d.out_bit_off, d.n, d.k, d.rot_out, d.unit, d.centre256,
                        xq, xs, xm, T, alpha, beta, y, y_cs, ks, acc_i32, done_cnt);
    }
    check_launch("fitq_imma_mv_kernel");
}

template <int8_t Code>
void launch_mv_batch_code(int cc_major, const FitqMvBatch& batch, int n_jobs, int N, int K, int rot_out, float unit,
                          int32_t centre256, int T, int ks, const int32_t* xq, const float* xs, const int32_t* xm,
                          float beta, size_t y_cs, int32_t* acc_i32, uint32_t* done_cnt, cudaStream_t s) {
    const dim3 grid((unsigned) ((N + 127) / 128), (unsigned) n_jobs, (unsigned) ks);
    if (T <= 8) {
        fitq_pdl_launch(cc_major, fitq_imma_mv_batch_kernel<Code, 1>, grid, dim3(128), 0, s,
                        batch, N, K, rot_out, unit, centre256, xq, xs, xm, T, beta, y_cs, ks, acc_i32, done_cnt);
    } else {
        fitq_pdl_launch(cc_major, fitq_imma_mv_batch_kernel<Code, 2>, grid, dim3(128), 0, s,
                        batch, N, K, rot_out, unit, centre256, xq, xs, xm, T, beta, y_cs, ks, acc_i32, done_cnt);
    }
    check_launch("fitq_imma_mv_batch_kernel");
}

template <int8_t Code>
void launch_gemm_code(int cc_major, const FitqMatDesc& d, int rows, const int32_t* xq, const float* xs, const int32_t* xm,
                      float beta, float* y, size_t y_cs, cudaStream_t s) {
    const dim3 grid((unsigned) ((d.n + 127) / 128), (unsigned) ((rows + 31) / 32), 1);
    fitq_pdl_launch(cc_major, fitq_imma_gemm_kernel<Code>, grid, dim3(128), 0, s,
                    d.streams, d.s_row, d.out_signs, d.out_bit_off, d.n, d.k, d.rot_out, d.unit, d.centre256,
                    xq, xs, xm, rows, beta, y, y_cs);
    check_launch("fitq_imma_gemm_kernel");
}

template <int8_t Code>
void launch_reconstruct_inner(const FitqMatDesc& d, float* w_f32, cudaStream_t s) {
    const int ntc = d.k / 16;
    const dim3 grid((unsigned) ((ntc + 3) / 4), (unsigned) (d.n / 16), 1);
    fitq_reconstruct_inner_kernel<Code><<<grid, 256, 0, s>>>(d.streams, d.s_row, d.n, d.k, d.unit, d.centre256, w_f32);
    check_launch("fitq_reconstruct_inner_kernel");
}

inline bool single_row_shape(int D, int FF, int k_exp) {
    return D == 5120 && (FF == 512 || FF == 640) && k_exp == 6;
}

template <int8_t Code>
void launch_moe_gu_code(const StreamScratch& sc, const unsigned long long* plan_ptr, const unsigned long long* grp_ptr,
                        const int* grp_start, const int* grp_ent, const int* n_groups,
                        const FitqExpertLayout& lay, int D, int FF, float limit,
                        const int32_t* xq, const float* xs, const int32_t* xm,
                        int k_exp, int max_groups, int max_t, float* h,
                        int ks, int32_t* acc_i32, uint32_t* done_cnt, cudaStream_t s) {
    (void) max_t;
    const dim3 grid((unsigned) ((FF + 127) / 128), (unsigned) max_groups, (unsigned) ks);
    auto kernel = fitq_moe_gu_kernel<Code, false>;
    if constexpr (Code >= kT2p5 && Code <= kT3p5) {
        if (sc.single_row && single_row_shape(D, FF, k_exp) && lay.code[1] == Code)
            kernel = fitq_moe_gu_kernel<Code, true>;
    }
    fitq_pdl_launch(sc.cc_major, kernel, grid, dim3(128), 0, s,
                    plan_ptr, grp_ptr, grp_start, grp_ent, n_groups, lay, D, FF, limit, xq, xs, xm, k_exp, h,
                    ks, acc_i32, done_cnt);
    check_launch("fitq_moe_gu_kernel");
}

template <int8_t Code>
void launch_moe_down_code(const StreamScratch& sc, bool fused, const unsigned long long* plan_ptr, const float* plan_w,
                          const unsigned long long* grp_ptr, const int* grp_start, const int* grp_ent,
                          const int* n_groups, const FitqExpertLayout& lay, int D, int FF,
                          const int32_t* hq, const float* hs, const int32_t* hm,
                          int k_exp, int max_groups, float* part_or_out, size_t out_stride, cudaStream_t s) {
    const dim3 grid((unsigned) ((D + 127) / 128), (unsigned) max_groups, 1);
    auto kernel = fused ? fitq_moe_down_kernel<Code, true, false> : fitq_moe_down_kernel<Code, false, false>;
    if constexpr (Code >= kT3 && Code <= kT4) {
        if (sc.single_row && single_row_shape(D, FF, k_exp))
            kernel = fused ? fitq_moe_down_kernel<Code, true, true> : fitq_moe_down_kernel<Code, false, true>;
    }
    fitq_pdl_launch(sc.cc_major, kernel, grid, dim3(128), 0, s,
                    plan_ptr, plan_w, grp_ptr, grp_start, grp_ent, n_groups, lay, D, FF, hq, hs, hm, k_exp,
                    part_or_out, out_stride);
    check_launch("fitq_moe_down_kernel");
}

template <int8_t Code>
void launch_set_gu_code(int cc_major, StreamScratch* sc, const SetArgs& a, int nrows, const int* row_idx,
                        const int32_t* xq, const float* xs, const int32_t* xm, uint16_t* h16, int ldh,
                        cudaStream_t s) {
    if (a.max_rows > 32 && (a.n_embd & 63) == 0) {
        const int full_tiles = a.n_exp * ((a.max_rows + 63) / 64);
        const int bound_tiles = nrows > 0 ? std::min(full_tiles, (nrows / 64) + a.n_exp) : full_tiles;
        const bool compact = (a.n_exp > 1 && bound_tiles * 4 < full_tiles * 3 && sc != nullptr &&
                              sc->ensure_set_tiles((size_t) bound_tiles));
        if (compact) {
            fitq_raw_launch(fitq_build_tiles_kernel, dim3(1u), dim3(256u), 0, s,
                            a.bounds, a.n_exp, sc->set_tiles, sc->set_ntiles);
            check_launch("fitq_build_tiles_kernel(gu)");
            const dim3 grid((unsigned) ((a.n_ff + 127) / 128), (unsigned) bound_tiles, 1u);
            fitq_pdl_launch(cc_major, fitq_set_gu_bn64_kernel<Code>, grid, dim3(256), 0, s,
                            a.wbase, a.stride, a.lay, a.n_exp, a.bounds, a.row0, row_idx, a.n_embd, a.n_ff, a.limit,
                            xq, xs, xm, h16, ldh, sc->set_tiles, sc->set_ntiles);
        } else {
            const dim3 grid((unsigned) ((a.n_ff + 127) / 128), (unsigned) a.n_exp, (unsigned) ((a.max_rows + 63) / 64));
            fitq_pdl_launch(cc_major, fitq_set_gu_bn64_kernel<Code>, grid, dim3(256), 0, s,
                            a.wbase, a.stride, a.lay, a.n_exp, a.bounds, a.row0, row_idx, a.n_embd, a.n_ff, a.limit,
                            xq, xs, xm, h16, ldh, (const uint32_t*) nullptr, (const uint32_t*) nullptr);
        }
        check_launch("fitq_set_gu_bn64_kernel");
        return;
    }
    if (a.max_rows > 16 && (a.n_embd & 63) == 0) {
        const dim3 grid((unsigned) ((a.n_ff + 127) / 128), (unsigned) a.n_exp, (unsigned) ((a.max_rows + 31) / 32));
        fitq_pdl_launch(cc_major, fitq_set_gu_bn32_kernel<Code>, grid, dim3(256), 0, s,
                        a.wbase, a.stride, a.lay, a.n_exp, a.bounds, a.row0, row_idx, a.n_embd, a.n_ff, a.limit,
                        xq, xs, xm, h16, ldh);
        check_launch("fitq_set_gu_bn32_kernel");
        return;
    }
    const dim3 grid((unsigned) ((a.n_ff + 127) / 128), (unsigned) a.n_exp, (unsigned) ((a.max_rows + 15) / 16));
    fitq_pdl_launch(cc_major, fitq_set_gu_kernel<Code>, grid, dim3(128), 0, s,
                    a.wbase, a.stride, a.lay, a.n_exp, a.bounds, a.row0, row_idx, a.n_embd, a.n_ff, a.limit,
                    xq, xs, xm, h16, ldh);
    check_launch("fitq_set_gu_kernel");
}

template <int8_t Code>
void launch_set_down_code(int cc_major, StreamScratch* sc, const SetArgs& a, int nrows, const int32_t* hq,
                          const float* hs, const int32_t* hm, float* y, int ldy, cudaStream_t s) {
    if (a.max_rows > 32 && (a.n_ff & 63) == 0) {
        const int full_tiles = a.n_exp * ((a.max_rows + 63) / 64);
        const int bound_tiles = nrows > 0 ? std::min(full_tiles, (nrows / 64) + a.n_exp) : full_tiles;
        const bool compact = (a.n_exp > 1 && bound_tiles * 4 < full_tiles * 3 && sc != nullptr &&
                              sc->ensure_set_tiles((size_t) bound_tiles));
        if (compact) {
            fitq_raw_launch(fitq_build_tiles_kernel, dim3(1u), dim3(256u), 0, s,
                            a.bounds, a.n_exp, sc->set_tiles, sc->set_ntiles);
            check_launch("fitq_build_tiles_kernel(down)");
            const dim3 grid((unsigned) ((a.n_embd + 127) / 128), (unsigned) bound_tiles, 1u);
            fitq_pdl_launch(cc_major, fitq_set_down_bn64_kernel<Code>, grid, dim3(256), 0, s,
                            a.wbase, a.stride, a.lay, a.n_exp, a.bounds, a.row0, a.n_embd, a.n_ff, hq, hs, hm, y, ldy,
                            a.acc_tok, a.acc_w, sc->set_tiles, sc->set_ntiles);
        } else {
            const dim3 grid((unsigned) ((a.n_embd + 127) / 128), (unsigned) a.n_exp, (unsigned) ((a.max_rows + 63) / 64));
            fitq_pdl_launch(cc_major, fitq_set_down_bn64_kernel<Code>, grid, dim3(256), 0, s,
                            a.wbase, a.stride, a.lay, a.n_exp, a.bounds, a.row0, a.n_embd, a.n_ff, hq, hs, hm, y, ldy,
                            a.acc_tok, a.acc_w, (const uint32_t*) nullptr, (const uint32_t*) nullptr);
        }
        check_launch("fitq_set_down_bn64_kernel");
        return;
    }
    if (a.max_rows > 16 && (a.n_ff & 63) == 0) {
        const dim3 grid((unsigned) ((a.n_embd + 127) / 128), (unsigned) a.n_exp, (unsigned) ((a.max_rows + 31) / 32));
        fitq_pdl_launch(cc_major, fitq_set_down_bn32_kernel<Code>, grid, dim3(256), 0, s,
                        a.wbase, a.stride, a.lay, a.n_exp, a.bounds, a.row0, a.n_embd, a.n_ff, hq, hs, hm, y, ldy,
                        a.acc_tok, a.acc_w);
        check_launch("fitq_set_down_bn32_kernel");
        return;
    }
    const dim3 grid((unsigned) ((a.n_embd + 127) / 128), (unsigned) a.n_exp, (unsigned) ((a.max_rows + 15) / 16));
    fitq_pdl_launch(cc_major, fitq_set_down_kernel<Code>, grid, dim3(128), 0, s,
                    a.wbase, a.stride, a.lay, a.n_exp, a.bounds, a.row0, a.n_embd, a.n_ff, hq, hs, hm, y, ldy,
                    a.acc_tok, a.acc_w);
    check_launch("fitq_set_down_kernel");
}

int plan_splitk(int total_slabs, int K, int sm_count) {
    const int pairs_k = K / 32;
    const int target  = sm_count * 4;
    if (total_slabs >= target || pairs_k < 16) return 1;
    int ks = (target + total_slabs - 1) / total_slabs;
    ks = std::min(ks, std::min(8, pairs_k / 8));
    return std::max(1, ks);
}

}  // namespace

static inline size_t rot_a8_smem(int K, int rot_in, unsigned rthr, const void* ptr, size_t elem_sz, int in_bit_off) {
    const uintptr_t amask = elem_sz * 4u - 1u;
    const bool zero_smem = ((K & 127) == 0) && (rot_in == 1 || (rot_in >= 4 && rot_in <= 128)) &&
                           ((((uintptr_t) ptr) & amask) == 0u) && ((in_bit_off & 3) == 0) &&
                           ((K >> 7) <= (int) (rthr >> 5));
    return zero_smem ? 0u : ((size_t) K * sizeof(float));
}

bool prepare(cudaStream_t s) {
    StreamScratch* sc = get_scratch(s);
    if (!sc) return false;
    return sc->ensure_x_words_rows(8192u * 576u, 16384u, s) && sc->ensure_x_tok(4096u, 1280u) &&
           sc->ensure_splitk(512, 8, 4, s);
}

void shutdown_device() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    std::lock_guard<std::mutex> lk(g_scr_mu);
    for (auto it = g_scr.begin(); it != g_scr.end();) {
        if (it->first.dev == dev) {
            it->second->free_all();
            delete it->second;
            it = g_scr.erase(it);
        } else {
            ++it;
        }
    }
}

bool mv(const x3::MvJob* jobs, int n, cudaStream_t s) {
    if (n <= 0) return true;
    StreamScratch* sc = get_scratch(s);
    if (!sc) return false;

    // Fast batched path for homogeneous multi-job FITQ GEMVs (e.g., all wo_a slices in 1 rot + 1 IMMA launch!)
    if (n > 1 && n <= 16) {
        bool can_batch = true;
        const x3::MvJob& j0 = jobs[0];
        if (!j0.m || j0.m->fmt != kFmtFITQ || !j0.m->raw || !j0.xf || !j0.y) can_batch = false;
        const FitqMatDesc* d0 = can_batch ? reinterpret_cast<const FitqMatDesc*>(j0.m->raw) : nullptr;
        const int T0 = std::max(1, j0.ncol);
        const int ldx0 = can_batch ? (j0.xf_cs > 0 ? (int) j0.xf_cs : d0->k) : 0;
        const size_t ycs0 = can_batch ? (j0.y_cs > 0 ? j0.y_cs : (size_t) d0->n) : 0;
        if (can_batch && (d0->code == kPlain8 || T0 > 16 || (d0->k & 31) != 0 || (d0->n & 15) != 0))
            can_batch = false;
        for (int i = 1; can_batch && i < n; ++i) {
            const x3::MvJob& ji = jobs[i];
            if (!ji.m || ji.m->fmt != kFmtFITQ || !ji.m->raw || !ji.xf || !ji.y) { can_batch = false; break; }
            const FitqMatDesc& di = *reinterpret_cast<const FitqMatDesc*>(ji.m->raw);
            const int Ti = std::max(1, ji.ncol);
            const int ldxi = ji.xf_cs > 0 ? (int) ji.xf_cs : di.k;
            const size_t ycsi = ji.y_cs > 0 ? ji.y_cs : (size_t) di.n;
            if (di.code != d0->code || di.n != d0->n || di.k != d0->k || di.rot_in != d0->rot_in ||
                di.rot_out != d0->rot_out || di.unit != d0->unit || di.centre256 != d0->centre256 ||
                Ti != T0 || ldxi != ldx0 || ycsi != ycs0) {
                can_batch = false;
            }
        }
        if (can_batch) {
            const int kw = d0->k >> 2;
            if (!sc->ensure_x((size_t) n * (size_t) T0, (size_t) kw, s)) return false;
            FitqRotBatch rb{};
            FitqMvBatch mb{};
            for (int i = 0; i < n; ++i) {
                const FitqMatDesc& di = *reinterpret_cast<const FitqMatDesc*>(jobs[i].m->raw);
                rb.xf[i]         = jobs[i].xf;
                rb.in_signs[i]   = di.in_signs;
                rb.in_bit_off[i] = di.in_bit_off;
                mb.streams[i]    = di.streams;
                mb.s_row[i]      = di.s_row;
                mb.out_signs[i]  = di.out_signs;
                mb.y[i]          = jobs[i].y;
                mb.out_bit_off[i] = di.out_bit_off;
                mb.alpha[i]      = jobs[i].alpha;
            }
            const size_t smem = (size_t) d0->k * sizeof(float);
            const dim3 rgrid((unsigned) T0, (unsigned) n, 1);
            const unsigned rthr = (d0->k >= 2048) ? 512u : 256u;
            fitq_pdl_launch(sc->cc_major, fitq_rot_a8_batch_kernel, rgrid, dim3(rthr), smem, s,
                            rb, ldx0, T0, d0->k, d0->rot_in, sc->xq, sc->x_scale, sc->x_sum);
            check_launch("fitq_rot_a8_batch_kernel");

            const int n_slabs = (d0->n + 127) / 128;
            const int total_slabs = n_slabs * n;
            const int ks = plan_splitk(total_slabs, d0->k, sc->sm_count);
            if (ks > 1 && !sc->ensure_splitk((size_t) total_slabs, (size_t) (T0 <= 8 ? 8 : 16), (size_t) ks, s))
                return false;
            DISPATCH_FITQ_CODE(d0->code, launch_mv_batch_code, sc->cc_major, mb, n, d0->n, d0->k, d0->rot_out, d0->unit,
                               d0->centre256, T0, ks, sc->xq, sc->x_scale, sc->x_sum, 0.0f, ycs0,
                               sc->acc_i32, sc->done_cnt, s);
            return true;
        }
    }

    for (int i = 0; i < n; ++i) {
        const x3::MvJob& j = jobs[i];
        if (!j.m || j.m->fmt != kFmtFITQ || !j.m->raw || !j.xf || !j.y) return false;
        const FitqMatDesc& d = *reinterpret_cast<const FitqMatDesc*>(j.m->raw);
        const int T = std::max(1, j.ncol);
        if (T > 16 || (d.k & 31) != 0 || (d.n & 15) != 0) return false;
        const int ldx = j.xf_cs > 0 ? (int) j.xf_cs : d.k;
        const size_t y_cs = j.y_cs > 0 ? j.y_cs : (size_t) d.n;
        const int kw = d.k >> 2;
        if (!sc->ensure_x((size_t) T, (size_t) kw, s)) return false;

        // Share rotated input across consecutive jobs with identical (xf, ldx, T, k, rot_in, in_signs, in_bit_off)
        bool shared_prev = false;
        if (i > 0) {
            const x3::MvJob& jp = jobs[i - 1];
            const FitqMatDesc& dp = *reinterpret_cast<const FitqMatDesc*>(jp.m->raw);
            if (jp.xf == j.xf && jp.xf_cs == j.xf_cs && jp.ncol == j.ncol &&
                dp.k == d.k && dp.rot_in == d.rot_in && dp.in_signs == d.in_signs && dp.in_bit_off == d.in_bit_off) {
                shared_prev = true;
            }
        }
        if (!shared_prev) {
            const unsigned rthr = (d.k >= 2048) ? 512u : 256u;
            const size_t smem = rot_a8_smem(d.k, d.rot_in, rthr, j.xf, sizeof(float), d.in_bit_off);
            fitq_pdl_launch(sc->cc_major, fitq_rot_a8_kernel<float>, dim3((unsigned) T), dim3(rthr), smem, s,
                            j.xf, ldx, (const int*) nullptr, T, d.k, d.rot_in, d.in_signs, d.in_bit_off,
                            sc->xq, sc->x_scale, sc->x_sum);
            check_launch("fitq_rot_a8_kernel(mv)");
        }

        // Coalesced 128-bit warp-per-row dp4a achieves ~90% peak BW for T=1..16 (vs strided K=5120 loads in IMMA).
        if (d.code == kPlain8 && d.rot_out <= 1 && T <= 16 && (d.k & 15) == 0 &&
            (((uintptr_t) d.streams) & 15u) == 0u) {
            const unsigned blocks = (unsigned) ((d.n + 3) / 4);
            if (T == 1) {
                fitq_pdl_launch(sc->cc_major, fitq_plain8_mv_kernel<1>, dim3(blocks), dim3(128), 0, s,
                                d.streams, d.s_row, d.n, d.k, sc->xq, sc->x_scale, sc->x_sum, T, j.alpha, 0.0f, j.y, y_cs);
            } else if (T <= 4) {
                fitq_pdl_launch(sc->cc_major, fitq_plain8_mv_kernel<4>, dim3(blocks), dim3(128), 0, s,
                                d.streams, d.s_row, d.n, d.k, sc->xq, sc->x_scale, sc->x_sum, T, j.alpha, 0.0f, j.y, y_cs);
            } else if (T <= 8) {
                fitq_pdl_launch(sc->cc_major, fitq_plain8_mv_kernel<8>, dim3(blocks), dim3(128), 0, s,
                                d.streams, d.s_row, d.n, d.k, sc->xq, sc->x_scale, sc->x_sum, T, j.alpha, 0.0f, j.y, y_cs);
            } else {
                fitq_pdl_launch(sc->cc_major, fitq_plain8_mv_kernel<16>, dim3(blocks), dim3(128), 0, s,
                                d.streams, d.s_row, d.n, d.k, sc->xq, sc->x_scale, sc->x_sum, T, j.alpha, 0.0f, j.y, y_cs);
            }
            check_launch("fitq_plain8_mv_kernel");
            continue;
        }
        const int n_slabs = (d.n + 127) / 128;
        const int ks = plan_splitk(n_slabs, d.k, sc->sm_count);
        if (ks > 1 && !sc->ensure_splitk((size_t) n_slabs, (size_t) (T <= 8 ? 8 : 16), (size_t) ks, s)) return false;
        DISPATCH_FITQ_CODE(d.code, launch_mv_code, sc->cc_major, d, T, ks, sc->xq, sc->x_scale, sc->x_sum,
                           j.alpha, 0.0f, j.y, y_cs, sc->acc_i32, sc->done_cnt, s);
    }
    return true;
}

bool gemm_f32(const x3::Mat& m, const float* xf, int ldx, int rows, float* y, int ldy, float beta, cudaStream_t s) {
    if (rows <= 0) return true;
    if (m.fmt != kFmtFITQ || !m.raw) return false;
    StreamScratch* sc = get_scratch(s);
    if (!sc) return false;
    const FitqMatDesc& d = *reinterpret_cast<const FitqMatDesc*>(m.raw);
    const int kw = d.k >> 2;
    if (!sc->ensure_x((size_t) rows, (size_t) kw, s)) return false;
    const size_t smem = (size_t) d.k * sizeof(float);
    const unsigned rthr = (d.k >= 2048) ? 512u : 256u;
    fitq_pdl_launch(sc->cc_major, fitq_rot_a8_kernel<float>, dim3((unsigned) rows), dim3(rthr), smem, s,
                    xf, ldx, (const int*) nullptr, rows, d.k, d.rot_in, d.in_signs, d.in_bit_off,
                    sc->xq, sc->x_scale, sc->x_sum);
    check_launch("fitq_rot_a8_kernel(gemm_f32)");
    DISPATCH_FITQ_CODE(d.code, launch_gemm_code, sc->cc_major, d, rows, sc->xq, sc->x_scale, sc->x_sum, beta, y,
                       (size_t) ldy, s);
    return true;
}

bool gemm_f16(const x3::Mat& m, const uint16_t* x16, int ldx, int rows, float* y, int ldy, float beta, cudaStream_t s) {
    if (rows <= 0) return true;
    if (m.fmt != kFmtFITQ || !m.raw) return false;
    StreamScratch* sc = get_scratch(s);
    if (!sc) return false;
    const FitqMatDesc& d = *reinterpret_cast<const FitqMatDesc*>(m.raw);
    const int kw = d.k >> 2;
    if (!sc->ensure_x((size_t) rows, (size_t) kw, s)) return false;
    const size_t smem = (size_t) d.k * sizeof(float);
    const unsigned rthr = (d.k >= 2048) ? 512u : 256u;
    fitq_pdl_launch(sc->cc_major, fitq_rot_a8_kernel<uint16_t>, dim3((unsigned) rows), dim3(rthr), smem, s,
                    x16, ldx, (const int*) nullptr, rows, d.k, d.rot_in, d.in_signs, d.in_bit_off,
                    sc->xq, sc->x_scale, sc->x_sum);
    check_launch("fitq_rot_a8_kernel(gemm_f16)");
    DISPATCH_FITQ_CODE(d.code, launch_gemm_code, sc->cc_major, d, rows, sc->xq, sc->x_scale, sc->x_sum, beta, y,
                       (size_t) ldy, s);
    return true;
}

void rows(const x3::Mat& m, uint16_t* dst, bool bf16, cudaStream_t s) {
    if (m.fmt != kFmtFITQ || !m.raw) return;
    const FitqMatDesc& d = *reinterpret_cast<const FitqMatDesc*>(m.raw);
    const int blk = d.rot_out > 1 ? d.rot_out : 1;
    // Reuse persistent StreamScratch::xq buffer (zero cudaMallocAsync/cudaFreeAsync per dense projection!)
    int chunk_n = std::min(d.n, std::max(blk, 512));
    float* tmp = nullptr;
    bool own_tmp = false;
    StreamScratch* sc = get_scratch(s);
    if (sc != nullptr) {
        const size_t need_w = (size_t) chunk_n * (size_t) d.k;
        if (sc->xq != nullptr && sc->xq_words >= need_w) {
            tmp = reinterpret_cast<float*>(sc->xq);
        } else if (sc->xq != nullptr && sc->xq_words >= (size_t) blk * (size_t) d.k) {
            chunk_n = std::min(d.n, std::max(blk, (int) (sc->xq_words / (size_t) d.k) / blk * blk));
            tmp = reinterpret_cast<float*>(sc->xq);
        } else if (sc->ensure_x_words_rows(need_w, 1, s)) {
            tmp = reinterpret_cast<float*>(sc->xq);
        }
    }
    if (tmp == nullptr) {
        if (cudaMalloc(&tmp, (size_t) chunk_n * (size_t) d.k * sizeof(float)) != cudaSuccess) return;
        own_tmp = true;
    }
    const size_t sb = strip_bytes(d.code, d.k);
    for (int r0 = 0; r0 < d.n; r0 += chunk_n) {
        const int nr = std::min(chunk_n, d.n - r0);
        FitqMatDesc sub = d;
        sub.n           = nr;
        sub.streams     = d.streams + (size_t) (r0 / 16) * sb;
        sub.s_row       = d.s_row + r0;
        sub.out_bit_off = d.out_bit_off + r0;
        DISPATCH_FITQ_CODE(sub.code, launch_reconstruct_inner, sub, tmp, s);
        if (sub.rot_in > 1) {
            const unsigned rthr = (sub.k >= 2048) ? 512u : 256u;
            fitq_fwht_rows_kernel<<<(unsigned) sub.n, rthr, (size_t) sub.k * sizeof(float), s>>>(
                tmp, sub.n, sub.k, sub.rot_in, sub.in_signs, sub.in_bit_off);
            check_launch("fitq_fwht_rows_kernel");
        }
        const dim3 g2((unsigned) ((sub.k + 31) / 32), (unsigned) (sub.n / blk), 1);
        fitq_fwht_cols_cast_kernel<<<g2, dim3(32, 4, 1), 0, s>>>(
            tmp, sub.n, sub.k, sub.rot_out, sub.out_signs, sub.out_bit_off,
            dst + (size_t) r0 * (size_t) sub.k, bf16);
        check_launch("fitq_fwht_cols_cast_kernel");
    }
    if (own_tmp) {
        cudaStreamSynchronize(s);
        cudaFree(tmp);
    }
}

x3::Mat view(const x3::Mat& m, int c0, int nc, FitqMatDesc& out_desc) {
    x3::Mat r = m;
    const FitqMatDesc& src = *reinterpret_cast<const FitqMatDesc*>(m.raw);
    out_desc = src;
    out_desc.n = nc;
    out_desc.streams = src.streams + (size_t) (c0 / 16) * strip_bytes(src.code, src.k);
    out_desc.s_row   = src.s_row + c0;
    out_desc.out_bit_off = src.out_bit_off + c0;
    r.n = nc;
    r.raw = &out_desc;
    return r;
}

void moe_gate_up(const MoeArgs& a, const float* x, float* h, cudaStream_t s) {
    StreamScratch* sc = get_scratch(s);
    if (!sc || !sc->ensure_x(1u, (size_t) (a.n_embd >> 2), s)) return;
    const unsigned rthr = (a.n_embd >= 2048) ? 512u : 256u;
    fitq_pdl_launch(sc->cc_major, fitq_rot_a8_kernel<float>, dim3(1u), dim3(rthr), (size_t) a.n_embd * sizeof(float), s,
                    x, a.n_embd, (const int*) nullptr, 1, a.n_embd, a.lay.rot_in[0], a.lay.shared_in_signs[0], 0,
                    sc->xq, sc->x_scale, sc->x_sum);
    check_launch("fitq_rot_a8_kernel(moe_gu)");
    const int n_slabs = (a.n_ff + 127) / 128;
    const int total_slots = n_slabs * a.k;
    const int target = sc->sm_count * 4;
    int ks = (total_slots < target && (a.n_embd / 32) >= 16)
                 ? std::min(8, std::max(1, (target + total_slots - 1) / std::max(1, total_slots)))
                 : 1;
    ks = std::min(ks, std::max(1, (a.n_embd / 32) / 8));
    if (ks > 1 && !sc->ensure_splitk((size_t) (2 * total_slots), 8u, (size_t) ks, s)) ks = 1;
    DISPATCH_FITQ_CODE(a.lay.code[0], launch_moe_gu_code, *sc, a.plan_ptr,
                       (const unsigned long long*) nullptr, (const int*) nullptr, (const int*) nullptr,
                       (const int*) nullptr, a.lay, a.n_embd, a.n_ff, a.limit, sc->xq, sc->x_scale, sc->x_sum,
                       a.k, a.k, 1, h, ks, sc->acc_i32, sc->done_cnt, s);
}

void moe_down(const MoeArgs& a, const float* h, const float* sh_out, float* out, cudaStream_t s) {
    StreamScratch* sc = get_scratch(s);
    if (!sc || !sc->ensure_x((size_t) a.k, (size_t) (a.n_ff >> 2), s)) return;
    const size_t hsmem = rot_a8_smem(a.n_ff, a.lay.rot_in[2], 256u, h, sizeof(float), 0);
    fitq_pdl_launch(sc->cc_major, fitq_moe_rot_h_kernel, dim3((unsigned) a.k), dim3(256), hsmem, s,
                    a.plan_ptr, a.k, a.k, a.k, a.lay, a.n_ff, h, sc->xq, sc->x_scale, sc->x_sum);
    check_launch("fitq_moe_rot_h_kernel");
    const size_t embd = (size_t) a.n_embd;
    const bool vec4 = ((a.n_embd & 3) == 0);
    if (fitq_fused_down_on()) {
        const unsigned bx = vec4 ? (unsigned) (((a.n_embd >> 2) + 255) / 256) : (unsigned) ((a.n_embd + 255) / 256);
        fitq_pdl_launch(sc->cc_major, fitq_seed_out_kernel, dim3(bx, 1u, 1u), dim3(256), 0, s,
                        sh_out, a.cpu_part, embd, a.cpu_flag, out, embd, 1, a.n_embd);
        check_launch("fitq_seed_out_kernel(moe_down)");
        DISPATCH_FITQ_CODE(a.lay.code[2], launch_moe_down_code, *sc, true, a.plan_ptr, a.plan_w,
                           (const unsigned long long*) nullptr, (const int*) nullptr, (const int*) nullptr,
                           (const int*) nullptr, a.lay, a.n_embd, a.n_ff, sc->xq, sc->x_scale, sc->x_sum,
                           a.k, a.k, out, embd, s);
        return;
    }
    const size_t part_floats = (size_t) a.k * embd;
    if (!sc->ensure_moe_part(part_floats)) return;
    DISPATCH_FITQ_CODE(a.lay.code[2], launch_moe_down_code, *sc, false, a.plan_ptr, a.plan_w,
                       (const unsigned long long*) nullptr, (const int*) nullptr, (const int*) nullptr,
                       (const int*) nullptr, a.lay, a.n_embd, a.n_ff, sc->xq, sc->x_scale, sc->x_sum,
                       a.k, a.k, sc->moe_part, embd, s);
    const unsigned bx = vec4 ? (unsigned) (((a.n_embd >> 2) + 255) / 256) : (unsigned) ((a.n_embd + 255) / 256);
    fitq_pdl_launch(sc->cc_major, fitq_moe_combine_kernel, dim3(bx, 1u, 1u), dim3(256), 0, s,
                    a.plan_ptr, a.plan_w, sc->moe_part, a.cpu_part, embd, a.cpu_flag, sh_out,
                    out, embd, 1, a.k, a.k, a.n_embd);
    check_launch("fitq_moe_combine_kernel(moe_down)");
}

bool win_experts(const WinArgs& a, cudaStream_t s) {
    if (a.T <= 0) return true;
    StreamScratch* sc = get_scratch(s);
    if (!sc) return false;
    const int n_ent = a.T * 8;
    const int mg = a.max_groups > 0 ? a.max_groups : (a.T * a.k);
    const size_t cpu_s = a.cpu_stride > 0 ? a.cpu_stride : (size_t) a.n_embd;
    const size_t out_s = a.out_stride > 0 ? a.out_stride : (size_t) a.n_embd;
    const bool vec4 = ((a.n_embd & 3) == 0) && ((out_s & 3) == 0) && (a.cpu_part == nullptr || (cpu_s & 3) == 0);
    const unsigned bx = vec4 ? (unsigned) (((a.n_embd >> 2) + 255) / 256) : (unsigned) ((a.n_embd + 255) / 256);
    const bool fuse_down = a.do_experts && a.do_combine && fitq_fused_down_on();
    if (a.do_experts) {
        const int ldx = a.x_stride > 0 ? (int) a.x_stride : a.n_embd;
        if (!sc->ensure_x((size_t) a.T, (size_t) (a.n_embd >> 2), s)) return false;
        const unsigned rthr = (a.n_embd >= 2048) ? 512u : 256u;
        fitq_pdl_launch(sc->cc_major, fitq_rot_a8_kernel<float>, dim3((unsigned) a.T), dim3(rthr),
                        (size_t) a.n_embd * sizeof(float), s,
                        a.x, ldx, (const int*) nullptr, a.T, a.n_embd, a.lay.rot_in[0], a.lay.shared_in_signs[0], 0,
                        sc->xq, sc->x_scale, sc->x_sum);
        check_launch("fitq_rot_a8_kernel(win)");
        const int n_slabs = (a.n_ff + 127) / 128;
        const int est_g = std::min(mg, std::max(a.k, (a.T * a.k * 3 + 3) / 4));
        const int total_slots = n_slabs * est_g;
        const int alloc_slots = n_slabs * mg;
        const int target = sc->sm_count * 4;
        int ks = (total_slots < target && (a.n_embd / 32) >= 16)
                     ? std::min(4, std::max(1, (target + total_slots - 1) / std::max(1, total_slots)))
                     : 1;
        ks = std::min(ks, std::max(1, (a.n_embd / 32) / 8));
        const int n_passes = (a.T + 7) / 8;
        if (ks > 1 && !sc->ensure_splitk((size_t) (2 * n_passes * alloc_slots), 8u, (size_t) ks, s)) ks = 1;
        DISPATCH_FITQ_CODE(a.lay.code[0], launch_moe_gu_code, *sc, a.plan_ptr, a.grp_ptr, a.grp_start,
                           a.grp_ent, a.n_groups, a.lay, a.n_embd, a.n_ff, a.limit, sc->xq, sc->x_scale, sc->x_sum,
                           a.k, mg, a.T, a.h, ks, sc->acc_i32, sc->done_cnt, s);

        if (!sc->ensure_x((size_t) n_ent, (size_t) (a.n_ff >> 2), s)) return false;
        const size_t hsmem = rot_a8_smem(a.n_ff, a.lay.rot_in[2], 256u, a.h, sizeof(float), 0);
        fitq_pdl_launch(sc->cc_major, fitq_moe_rot_h_kernel, dim3((unsigned) n_ent), dim3(256), hsmem, s,
                        a.plan_ptr, n_ent, 8, a.k, a.lay, a.n_ff, a.h, sc->xq, sc->x_scale, sc->x_sum);
        check_launch("fitq_moe_rot_h_kernel(win)");
        if (fuse_down) {
            const bool defer_cpu = (a.wait_ptr != nullptr);
            fitq_pdl_launch(sc->cc_major, fitq_seed_out_kernel, dim3(bx, (unsigned) a.T, 1u), dim3(256), 0, s,
                            a.sh_out, defer_cpu ? nullptr : a.cpu_part, cpu_s, defer_cpu ? nullptr : a.cpu_flag,
                            a.out, out_s, a.T, a.n_embd);
            check_launch("fitq_seed_out_kernel(win)");
            DISPATCH_FITQ_CODE(a.lay.code[2], launch_moe_down_code, *sc, true, a.plan_ptr, a.plan_w,
                               a.grp_ptr, a.grp_start, a.grp_ent, a.n_groups, a.lay, a.n_embd, a.n_ff,
                               sc->xq, sc->x_scale, sc->x_sum, a.k, mg, a.out, out_s, s);
            if (defer_cpu) {
                fitq_raw_launch(fitq_wait_kernel, dim3(1u), dim3(1u), 0, s, a.wait_ptr, a.wait_val);
                check_launch("fitq_wait_kernel");
                if (a.cpu_part != nullptr) {
                    fitq_pdl_launch(sc->cc_major, fitq_add_cpu_kernel, dim3(bx, (unsigned) a.T, 1u), dim3(256), 0, s,
                                    a.cpu_part, cpu_s, a.cpu_flag, a.out, out_s, a.T, a.n_embd);
                    check_launch("fitq_add_cpu_kernel(win)");
                }
            }
            return true;
        }
        DISPATCH_FITQ_CODE(a.lay.code[2], launch_moe_down_code, *sc, false, a.plan_ptr, a.plan_w,
                           a.grp_ptr, a.grp_start, a.grp_ent, a.n_groups, a.lay, a.n_embd, a.n_ff,
                           sc->xq, sc->x_scale, sc->x_sum, a.k, mg, a.part, (size_t) a.n_embd, s);
    }
    if (a.do_combine) {
        if (a.wait_ptr != nullptr) {
            fitq_raw_launch(fitq_wait_kernel, dim3(1u), dim3(1u), 0, s, a.wait_ptr, a.wait_val);
            check_launch("fitq_wait_kernel");
        }
        fitq_pdl_launch(sc->cc_major, fitq_moe_combine_kernel, dim3(bx, (unsigned) a.T, 1u), dim3(256), 0, s,
                        a.plan_ptr, a.plan_w, a.part, a.cpu_part, cpu_s, a.cpu_flag, a.sh_out,
                        a.out, out_s, a.T, a.k, 8, a.n_embd);
        check_launch("fitq_moe_combine_kernel(win)");
    }
    return true;
}

void set_prepare_x(const FitqExpertLayout& lay, const float* x, int ldx, int n_tokens, int n_embd, cudaStream_t s) {
    if (n_tokens <= 0) return;
    StreamScratch* sc = get_scratch(s);
    if (!sc) return;
    if (!sc->ensure_x_tok((size_t) n_tokens, (size_t) (n_embd >> 2))) return;
    const unsigned rthr = (n_embd >= 2048) ? 512u : 256u;
    const size_t smem = rot_a8_smem(n_embd, lay.rot_in[0], rthr, x, sizeof(float), 0);
    fitq_pdl_launch(sc->cc_major, fitq_rot_a8_kernel<float>, dim3((unsigned) n_tokens), dim3(rthr), smem, s,
                    x, ldx, (const int*) nullptr, n_tokens, n_embd, lay.rot_in[0], lay.shared_in_signs[0], 0,
                    sc->xq_tok, sc->xs_tok, sc->xm_tok);
    check_launch("fitq_rot_a8_kernel(set_prepare_x)");
}

void set_gate_up(const SetArgs& a, const float* x, int ldx, const int* row_idx, uint16_t* h16, int ldh, cudaStream_t s) {
    if (a.n_exp <= 0 || a.max_rows <= 0) return;
    StreamScratch* sc = get_scratch(s);
    if (!sc) return;
    if (a.x_prepared && row_idx != nullptr) {
        DISPATCH_FITQ_CODE(a.lay.code[0], launch_set_gu_code, sc->cc_major, sc, a, a.nrows, row_idx,
                           sc->xq_tok, sc->xs_tok, sc->xm_tok, h16, ldh, s);
        return;
    }
    int nrows = a.nrows;
    if (nrows <= 0) {
        int end_row = a.row0;
        cudaMemcpyAsync(&end_row, a.bounds + a.n_exp, sizeof(int), cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
        nrows = end_row - a.row0;
    }
    if (nrows <= 0) return;
    if (!sc->ensure_x((size_t) nrows, (size_t) (a.n_embd >> 2), s)) return;
    const unsigned rthr = (a.n_embd >= 2048) ? 512u : 256u;
    fitq_pdl_launch(sc->cc_major, fitq_rot_a8_kernel<float>, dim3((unsigned) nrows), dim3(rthr),
                    (size_t) a.n_embd * sizeof(float), s,
                    x, ldx, row_idx, nrows, a.n_embd, a.lay.rot_in[0], a.lay.shared_in_signs[0], 0,
                    sc->xq, sc->x_scale, sc->x_sum);
    check_launch("fitq_rot_a8_kernel(set_gu)");
    DISPATCH_FITQ_CODE(a.lay.code[0], launch_set_gu_code, sc->cc_major, sc, a, nrows, (const int*) nullptr,
                       sc->xq, sc->x_scale, sc->x_sum, h16, ldh, s);
}

void set_down(const SetArgs& a, const uint16_t* h16, int ldh, float* y, int ldy, cudaStream_t s) {
    if (a.n_exp <= 0 || a.max_rows <= 0) return;
    StreamScratch* sc = get_scratch(s);
    if (!sc) return;
    int nrows = a.nrows;
    if (nrows <= 0) {
        int end_row = a.row0;
        cudaMemcpyAsync(&end_row, a.bounds + a.n_exp, sizeof(int), cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
        nrows = end_row - a.row0;
    }
    if (nrows <= 0) return;
    if (!sc->ensure_x((size_t) nrows, (size_t) (a.n_ff >> 2), s)) return;
    const bool warp_rot = (a.lay.rot_in[2] == 1 || (a.lay.rot_in[2] >= 4 && a.lay.rot_in[2] <= 128)) &&
                          ((a.n_ff & 127) == 0) && a.n_ff <= 1024 &&
                          ((((uintptr_t) h16) & 7u) == 0u) && ((ldh & 3) == 0);
    if (warp_rot) {
        fitq_pdl_launch(sc->cc_major, fitq_set_rot_h16_warp_kernel, dim3((unsigned) ((nrows + 3) / 4)), dim3(128), 0, s,
                        a.wbase, a.stride, a.lay, a.n_exp, a.bounds, a.row0, nrows, h16, ldh, a.n_ff,
                        sc->xq, sc->x_scale, sc->x_sum);
        check_launch("fitq_set_rot_h16_warp_kernel");
    } else {
        const size_t hsmem = rot_a8_smem(a.n_ff, a.lay.rot_in[2], 256u, h16, sizeof(uint16_t), 0);
        fitq_pdl_launch(sc->cc_major, fitq_set_rot_h16_kernel, dim3((unsigned) nrows), dim3(256), hsmem, s,
                        a.wbase, a.stride, a.lay, a.n_exp, a.bounds, a.row0, nrows, h16, ldh, a.n_ff,
                        sc->xq, sc->x_scale, sc->x_sum);
        check_launch("fitq_set_rot_h16_kernel");
    }
    DISPATCH_FITQ_CODE(a.lay.code[2], launch_set_down_code, sc->cc_major, sc, a, nrows, sc->xq, sc->x_scale, sc->x_sum,
                       y, ldy, s);
}

void engram_dequant_int8row(const uint8_t* raw_rows, int nrows, int hd, float* out_f32, cudaStream_t s) {
    if (nrows <= 0) return;
    fitq_raw_launch(fitq_engram_int8row_kernel<false>, dim3((unsigned) nrows), dim3((unsigned) hd), 0, s,
                    raw_rows, nrows, hd, (void*) out_f32);
    check_launch("fitq_engram_int8row_kernel(f32)");
}

void engram_dequant_int8row_f16(const uint8_t* raw_rows, int nrows, int hd, uint16_t* out_f16, cudaStream_t s) {
    if (nrows <= 0) return;
    fitq_raw_launch(fitq_engram_int8row_kernel<true>, dim3((unsigned) nrows), dim3((unsigned) hd), 0, s,
                    raw_rows, nrows, hd, (void*) out_f16);
    check_launch("fitq_engram_int8row_kernel(f16)");
}

void engram_dequant_packedrow_t4(const uint8_t* raw_rows, int nrows, int hd, float unit, float* out_f32, cudaStream_t s) {
    if (nrows <= 0) return;
    fitq_raw_launch(fitq_engram_packedrow_t4_kernel<false>, dim3((unsigned) nrows), dim3(64u), 0, s,
                    raw_rows, nrows, hd, unit, (void*) out_f32);
    check_launch("fitq_engram_packedrow_t4_kernel(f32)");
}

void engram_dequant_packedrow_t4_f16(const uint8_t* raw_rows, int nrows, int hd, float unit, uint16_t* out_f16, cudaStream_t s) {
    if (nrows <= 0) return;
    fitq_raw_launch(fitq_engram_packedrow_t4_kernel<true>, dim3((unsigned) nrows), dim3(64u), 0, s,
                    raw_rows, nrows, hd, unit, (void*) out_f16);
    check_launch("fitq_engram_packedrow_t4_kernel(f16)");
}

int launch_errors() { return g_launch_errors.load(std::memory_order_relaxed); }

}  // namespace maya::ds4::fitq
