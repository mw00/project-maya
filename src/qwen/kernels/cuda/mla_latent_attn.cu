// mla_latent_attn.cu - Strata's own absorbed-MLA attention over a latent KV cache (see strata/kernels/mla_latent_attn.hpp).
//
// Clean-room design from the maths: S = scale * (q_abs . c + q_rope . k_pe), online softmax over key tiles, O += P c, split-K over the key
// range with an exact (max, denominator) merge.  Sources used: the definition of absorbed MLA, the online-softmax identity, the
// flash-decoding split-and-merge idea, NVIDIA's PTX ISA / CUDA programming guide for mma / ldmatrix / cp.async.  No other attention
// kernel source was read.
//
// Kernels
//   mla_fast_kernel<RM, SR, CT>   R = 512, P = 64.  One block = one query token x RM consecutive heads (RM = 16, or 8 where the shared
//                                 memory limit is 64 KB), 256 threads, key tiles of 16 slots staged in shared memory (fp32), the RM
//                                 queries resident in shared memory.  S tile: warp w owns (SR rows x 4 keys), lanes split the 576-wide
//                                 dot product, a butterfly reduce-scatter leaves one score per lane.  PV: each thread owns
//                                 (RM/4 rows x 8 columns).  Pure fp32 FMA: the accuracy path for fp32 caches.
//   mla_generic_kernel<NC>        any R (multiple of 4, <= 1024) and P: one head per block, one warp per key.  Slow, simple, always right.
//   mla_merge_kernel              combines the split-K partials (optional per-head sink in the denominator).
#include "maya/qwen/kernels/mla_latent_attn.hpp"

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

namespace maya::qwen::kernels {
namespace {

constexpr int kThreads = 256;
constexpr int kBN = 16;           // slots per key tile
constexpr int kUnit = 64;         // slots per round-robin unit of the split-K assignment
constexpr int kPreCap = 1024;     // rows of one block resolved up front (shared-memory table)
constexpr int kR = 512, kP = 64, kW = kR + kP;
constexpr int kMaxSplit = 256;       // chunks of one call (the merge kernel loops over them)
constexpr int kDefaultSplitCap = 64;   // the automatic rule keeps this cap for reserved lengths below kLongCtx (default arithmetic unchanged)
constexpr int kLongCtx = 65536;        // from this reserved length the automatic rule may use up to kMaxSplit chunks (big cards at 64K+: more blocks than SMs)
__device__ __forceinline__ float neg_inf() { return __int_as_float(static_cast<int>(0xff800000u)); }

struct DevArgs {
    const float* q_abs; const float* q_rope;
    int64_t qa_tok, qa_head, qr_tok, qr_head;
    const void* lat; const void* scales; const void* pe;   // pe == nullptr: k_pe interleaved after c_lat in the lat row
    const void* lat_old; int recent;                       // study switch: slots below n_kv - recent come from lat_old (fp32 caches)
    int64_t lat_stride, scale_stride, pe_stride;
    const int* page_table; int page_size; int64_t pt_tok;
    int kv_base, n_kv; const int* kv_base_dev; const int* n_kv_dev; int n_kv_dev_stride;
    const int* kv_pos; const int* q_pos; int window; int nkv_cap; const uint32_t* sel_mask; int mask_words;
    const int* sel; int n_sel; int64_t sel_tok;
    float* out; int64_t out_tok, out_head; const float* sinks;
    float* part; float* pmd;
    int H, T, R, P, nsplit, max_idx, direct, zero_empty, type;
    float scale;
};

// ---------------------------------------------------------------------------------------------------------------- shared device helpers
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ int n_kv_of(const DevArgs& a, int t) {
    int n;
    if (a.n_kv_dev) n = __ldg(a.n_kv_dev + static_cast<int64_t>(t) * a.n_kv_dev_stride);
    else if (a.n_kv > 0) n = a.n_kv;
    else n = (a.kv_base_dev ? __ldg(a.kv_base_dev) : a.kv_base) + t + 1;
    if (a.nkv_cap) n = min(n, __ldg(a.q_pos + t) + 1);
    return n;
}

// physical cache row of dense slot / list entry `idx` for token t, or -1 when it is not visible
__device__ __forceinline__ int resolve_row(const DevArgs& a, int t, int nkv, int qpos, int idx, int end_idx) {
    if (idx >= end_idx) return -1;
    int slot = idx;
    if (a.sel) {
        slot = __ldg(a.sel + static_cast<int64_t>(t) * a.sel_tok + idx);
        if (slot < 0) return -1;
    }
    if (slot >= nkv) return -1;
    if (a.sel_mask && !((__ldg(a.sel_mask + static_cast<int64_t>(t) * a.mask_words + (slot >> 5)) >> (slot & 31)) & 1u)) return -1;
    if (a.kv_pos) {
        const int p = __ldg(a.kv_pos + slot);
        if (p > qpos) return -1;
        if (a.window > 0 && qpos - p >= a.window) return -1;
    }
    if (a.page_table) {
        const int pg = slot / a.page_size;
        return __ldg(a.page_table + static_cast<int64_t>(t) * a.pt_tok + pg) * a.page_size + (slot - pg * a.page_size);
    }
    return slot;
}

// does any of the 64 slots of the unit starting at index u0 stay visible to the row's token?  Warp-wide: 2 slots a lane, one ballot.
__device__ __forceinline__ bool unit_any(const DevArgs& a, int t, int nkv, int qpos, int u0, int end_idx, int lane) {
    if (a.sel || !(a.kv_pos || a.sel_mask)) return true;   // causal-only: every slot below the end is visible; a gathered list has no order to exploit (dead entries are skipped tile by tile)
    const int p0 = resolve_row(a, t, nkv, qpos, u0 + lane, end_idx), p1 = resolve_row(a, t, nkv, qpos, u0 + 32 + lane, end_idx);
    return __ballot_sync(0xffffffffu, (p0 >= 0) | (p1 >= 0)) != 0u;
}

// same, over any row resolver (the pre-resolved shared-memory table or the global-memory path)
template <class F>
__device__ __forceinline__ bool unit_any_f(const DevArgs& a, F&& rowfn, int u0, int lane) {
    if (a.sel || !(a.kv_pos || a.sel_mask)) return true;
    const int p0 = rowfn(u0 + lane), p1 = rowfn(u0 + 32 + lane);
    return __ballot_sync(0xffffffffu, (p0 >= 0) | (p1 >= 0)) != 0u;
}

// multiplier that turns the unnormalised accumulator (relative to chunk max m, denominator l) into the final value, with an optional sink
__device__ __forceinline__ float final_mult(float m, float l, const float* sinks, int h) {
    if (sinks) {
        const float sk = __ldg(sinks + h);
        const float m2 = fmaxf(m, sk);
        const float f = (m == neg_inf()) ? 0.0f : expf(m - m2);
        return f / (l * f + expf(sk - m2));
    }
    return l > 0.0f ? 1.0f / l : 0.0f;
}

// butterfly reduce-scatter: N values per lane -> after the steps lane `l` holds the full sum of output index (see callers)
template <int N, int MASK> struct Rs {
    static __device__ __forceinline__ void run(float* v, int lane) {
        constexpr int H2 = N / 2;
        const bool hi = (lane & MASK) != 0;
#pragma unroll
        for (int i = 0; i < H2; ++i) {
            const float send = hi ? v[i] : v[i + H2];
            const float keep = hi ? v[i + H2] : v[i];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, send, MASK);
        }
        Rs<H2, MASK / 2>::run(v, lane);
    }
};
template <int MASK> struct Rs<1, MASK> {
    static __device__ __forceinline__ void run(float* v, int lane) {
        v[0] += __shfl_xor_sync(0xffffffffu, v[0], MASK);
        Rs<1, MASK / 2>::run(v, lane);
    }
};
template <> struct Rs<1, 0> {
    static __device__ __forceinline__ void run(float*, int) {}
};

// ---------------------------------------------------------------------------------------------------------------- tile loaders (global -> regs -> fp32 smem)
// A tile is 16 slots x 576 values.  `prow` holds the 16 physical rows (-1 = invalid: zero filled so 0 * p never meets garbage).
template <int CT, int CS = kW> struct Loader;

template <int CS> struct Loader<0, CS> {  // f32
    static constexpr int NU = 9;  // 16 * 144 float4 / 256 threads
    float4 r[NU];
    int old_below = 0;            // study switch (a.lat_old): rows below this come from the second cache
    __device__ __forceinline__ void issue(const DevArgs& a, const int* prow, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u, key = idx / 144, c = idx - key * 144, pr = prow[key];
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (pr >= 0) {
                const float* src;
                const void* lb = pr < old_below ? a.lat_old : a.lat;
                if (c < 128) src = static_cast<const float*>(lb) + static_cast<int64_t>(pr) * a.lat_stride + c * 4;
                else if (a.pe) src = static_cast<const float*>(a.pe) + static_cast<int64_t>(pr) * a.pe_stride + (c - 128) * 4;
                else src = static_cast<const float*>(lb) + static_cast<int64_t>(pr) * a.lat_stride + kR + (c - 128) * 4;
                v = __ldg(reinterpret_cast<const float4*>(src));
            }
            r[u] = v;
        }
    }
    __device__ __forceinline__ void commit(float* Cs, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u, key = idx / 144, c = idx - key * 144;
            *reinterpret_cast<float4*>(Cs + key * CS + c * 4) = r[u];
        }
    }
};

template <int CS> struct Loader<1, CS> {  // f16
    static constexpr int NU = 5;  // 16 * 72 uint4 / 256 threads (4.5)
    uint4 r[NU];
    __device__ __forceinline__ void issue(const DevArgs& a, const int* prow, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (idx < kBN * 72) {
                const int key = idx / 72, c = idx - key * 72, pr = prow[key];
                if (pr >= 0) {
                    const __half* src;
                    if (c < 64) src = static_cast<const __half*>(a.lat) + static_cast<int64_t>(pr) * a.lat_stride + c * 8;
                    else if (a.pe) src = static_cast<const __half*>(a.pe) + static_cast<int64_t>(pr) * a.pe_stride + (c - 64) * 8;
                    else src = static_cast<const __half*>(a.lat) + static_cast<int64_t>(pr) * a.lat_stride + kR + (c - 64) * 8;
                    v = __ldg(reinterpret_cast<const uint4*>(src));
                }
            }
            r[u] = v;
        }
    }
    __device__ __forceinline__ void commit_raw(__half* Cs, int tid) {  // tensor-core path: keep the fp16 rows as they are
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            if (idx < kBN * 72) {
                const int key = idx / 72, c = idx - key * 72;
                *reinterpret_cast<uint4*>(Cs + key * CS + c * 8) = r[u];
            }
        }
    }
    __device__ __forceinline__ void commit(float* Cs, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            if (idx < kBN * 72) {
                const int key = idx / 72, c = idx - key * 72;
                const uint4 v = r[u];
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x)), f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y)),
                             f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z)), f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
                float4* dst = reinterpret_cast<float4*>(Cs + key * CS + c * 8);
                dst[0] = make_float4(f0.x, f0.y, f1.x, f1.y);
                dst[1] = make_float4(f2.x, f2.y, f3.x, f3.y);
            }
        }
    }
};

__device__ __forceinline__ float q8_at(uint32_t w, int i, float sc) { return static_cast<float>(static_cast<int8_t>((w >> (8 * i)) & 0xffu)) * sc; }

template <int CS> struct Loader<2, CS> {  // Q8_0 latent (int8 + f16 scale per 32) with f16 k_pe
    static constexpr int NU = 2;  // 16 keys * 24 units (16 q8 blocks + 8 pe uint4) / 256 threads (1.5)
    uint4 q0[NU], q1[NU];
    float sc[NU];
    __device__ __forceinline__ void issue(const DevArgs& a, const int* prow, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0;
            float s = 0.0f;
            if (idx < kBN * 24) {
                const int key = idx / 24, c = idx - key * 24, pr = prow[key];
                if (pr >= 0) {
                    if (c < 16) {
                        const int8_t* src = static_cast<const int8_t*>(a.lat) + static_cast<int64_t>(pr) * a.lat_stride + c * 32;
                        v0 = __ldg(reinterpret_cast<const uint4*>(src));
                        v1 = __ldg(reinterpret_cast<const uint4*>(src) + 1);
                        s = __half2float(__ldg(static_cast<const __half*>(a.scales) + static_cast<int64_t>(pr) * a.scale_stride + c));
                    } else {
                        v0 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(a.pe) + static_cast<int64_t>(pr) * a.pe_stride + (c - 16) * 8));
                    }
                }
            }
            q0[u] = v0; q1[u] = v1; sc[u] = s;
        }
    }
    __device__ __forceinline__ void commit_half(__half* Cs, int tid) {  // one fp16 plane: value = fp16(int8 * scale)
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            if (idx < kBN * 24) {
                const int key = idx / 24, c = idx - key * 24;
                if (c < 16) {
                    uint4* dst = reinterpret_cast<uint4*>(Cs + key * CS + c * 32);
                    const float s = sc[u];
                    const uint32_t w[8] = {q0[u].x, q0[u].y, q0[u].z, q0[u].w, q1[u].x, q1[u].y, q1[u].z, q1[u].w};
                    const __half2 s2 = __half2half2(__float2half_rn(s)), bias = __float2half2_rn(1152.0f);
                    auto dq2 = [&](uint32_t u, uint32_t sel) {   // two bytes of u (already + 128) -> half2 (x0 * s, x1 * s)
                        const uint32_t hb = __byte_perm(u, 0x64646464u, sel);   // 0x64 b1 0x64 b0: halves 1024 + b0, 1024 + b1
                        const __half2 v = __hsub2(*reinterpret_cast<const __half2*>(&hb), bias);
                        const __half2 r = __hmul2(v, s2);
                        return *reinterpret_cast<const uint32_t*>(&r);
                    };
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t x = w[2 * j] ^ 0x80808080u, y = w[2 * j + 1] ^ 0x80808080u;
                        uint4 o;
                        o.x = dq2(x, 0x5140u); o.y = dq2(x, 0x5342u);
                        o.z = dq2(y, 0x5140u); o.w = dq2(y, 0x5342u);
                        dst[j] = o;
                    }
                } else {
                    *reinterpret_cast<uint4*>(Cs + key * CS + kR + (c - 16) * 8) = q0[u];   // the rope key is fp16 already
                }
            }
        }
    }
    __device__ __forceinline__ void commit(float* Cs, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            if (idx < kBN * 24) {
                const int key = idx / 24, c = idx - key * 24;
                if (c < 16) {
                    float4* dst = reinterpret_cast<float4*>(Cs + key * CS + c * 32);
                    const float s = sc[u];
                    const uint32_t w[8] = {q0[u].x, q0[u].y, q0[u].z, q0[u].w, q1[u].x, q1[u].y, q1[u].z, q1[u].w};
#pragma unroll
                    for (int i = 0; i < 8; ++i) dst[i] = make_float4(q8_at(w[i], 0, s), q8_at(w[i], 1, s), q8_at(w[i], 2, s), q8_at(w[i], 3, s));
                } else {
                    const uint4 v = q0[u];
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x)), f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y)),
                                 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z)), f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
                    float4* dst = reinterpret_cast<float4*>(Cs + key * CS + kR + (c - 16) * 8);
                    dst[0] = make_float4(f0.x, f0.y, f1.x, f1.y);
                    dst[1] = make_float4(f2.x, f2.y, f3.x, f3.y);
                }
            }
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------- the fast fp32 kernel
constexpr size_t fast_smem_bytes(int rm) {
    return (static_cast<size_t>(rm) * kW + static_cast<size_t>(kBN) * kW + static_cast<size_t>(rm) * kBN * 2 + rm) * 4 + 2 * kBN * 4 + 20 + kPreCap * 4;
}

template <int RM, int SR, int CT>
__global__ void __launch_bounds__(kThreads) mla_fast_kernel(const DevArgs a) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* Qs = reinterpret_cast<float*>(smem_raw);   // [RM][kW]
    float* Cs = Qs + RM * kW;                         // [16][kW]
    float* Ss = Cs + kBN * kW;                        // [RM][16] scores; reused at the end for (l, m)
    float* Ps = Ss + RM * kBN;                        // [16][RM] probabilities
    float* Corr = Ps + kBN * RM;                      // [RM]
    int* Prow = reinterpret_cast<int*>(Corr + RM);    // [2][16]
    int* Pany = Prow + 2 * kBN;                       // [2] does the tile have a visible row
    int* Pnext = Pany + 2;                            // [3] next tile index of the two buffers, [2] the first tile
    int* PreRow = Pnext + 3;                          // [kPreCap] pre-resolved rows of the whole block
    constexpr int RP = RM / 4;                        // rows per thread in the PV phase
    constexpr int NV = SR * 4;                        // values per lane in the score phase

    pdl_wait();
    const int t = blockIdx.x, hb = blockIdx.y, s = blockIdx.z;   // token fastest: the blocks of a verify batch that read the same chunk of the cache are neighbours in the launch order and share it through L2
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int h0 = hb * RM;
    const int nkv = n_kv_of(a, t);
    const int qpos = a.q_pos ? __ldg(a.q_pos + t) : 0;
    // chunk s owns the key units s, s + n_split, s + 2 n_split, ... of kUnit slots each (round-robin: every chunk has work whatever the real length)
    const int end = a.sel ? min(a.n_sel, a.max_idx) : min(nkv, a.max_idx);
    const int stride_units = a.nsplit;
    auto tile_start = [&](int tau) { return (s + (tau / (kUnit / kBN)) * stride_units) * kUnit + (tau % (kUnit / kBN)) * kBN; };
    const bool nonempty = tile_start(0) < end;
    // rows of every tile of this block, resolved once up front when that needs global loads and the table fits
    const int units_total = (end + kUnit - 1) / kUnit;
    const int n_blk_units = units_total > s ? (units_total - s + a.nsplit - 1) / a.nsplit : 0;
    const bool pre_ok = (a.kv_pos || a.sel || a.sel_mask || a.page_table) && n_blk_units * kUnit <= kPreCap;
    auto rowv = [&](int idx) -> int {
        if (idx >= end) return -1;
        if (!pre_ok) return resolve_row(a, t, nkv, qpos, idx, end);
        return PreRow[(((idx >> 6) - s) / a.nsplit) * kUnit + (idx & (kUnit - 1))];
    };

    float acc[RP][8];
#pragma unroll
    for (int r = 0; r < RP; ++r)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[r][e] = 0.0f;
    float m_run = neg_inf(), l_run = 0.0f;

    if (nonempty) {
        // queries -> smem
        for (int idx = tid; idx < RM * (kW / 4); idx += kThreads) {
            const int r = idx / (kW / 4), c = idx - r * (kW / 4), h = h0 + r;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (h < a.H) {
                const float* src = c < 128 ? a.q_abs + t * a.qa_tok + static_cast<int64_t>(h) * a.qa_head + c * 4
                                            : a.q_rope + t * a.qr_tok + static_cast<int64_t>(h) * a.qr_head + (c - 128) * 4;
                v = *reinterpret_cast<const float4*>(src);
            }
            *reinterpret_cast<float4*>(Qs + r * kW + c * 4) = v;
        }
        if (pre_ok) {
            for (int e = tid; e < n_blk_units * kUnit; e += kThreads)
                PreRow[e] = resolve_row(a, t, nkv, qpos, (s + (e >> 6) * a.nsplit) * kUnit + (e & (kUnit - 1)), end);
            __syncthreads();
        }
        if (tid < 32) {
            int tau0 = 0;
            while ((tau0 & 3) == 0 && tile_start(tau0) < end && !unit_any_f(a, rowv, tile_start(tau0), tid)) tau0 += 4;
            const int pr = tid < kBN ? rowv(tile_start(tau0) + tid) : -1;
            if (tid < kBN) Prow[tid] = pr;
            const unsigned any = __ballot_sync(0xffffffffu, pr >= 0);
            if (tid == 0) { Pany[0] = any != 0u ? 1 : 0; Pnext[2] = tau0; }
        }
        __syncthreads();
    }
    Loader<CT> ld;
    if constexpr (CT == 0) ld.old_below = a.lat_old ? max(0, nkv - a.recent) : 0;
    if (nonempty) {
        ld.issue(a, Prow, tid);
        ld.commit(Cs, tid);
    }

    const int tau_first = nonempty ? Pnext[2] : 0;
    int buf = 0;
    for (int tau = tau_first; tile_start(tau) < end; buf ^= 1) {
        if (tid < 32) {   // warp 0 finds the next tile that has a visible slot (jumping over invisible units) and resolves its rows
            int tn = tau + 1;
            while ((tn & 3) == 0 && tile_start(tn) < end && !unit_any_f(a, rowv, tile_start(tn), tid)) tn += 4;
            const int jn = tile_start(tn);
            if (jn < end) {
                const int pr = tid < kBN ? rowv(jn + tid) : -1;
                if (tid < kBN) Prow[(buf ^ 1) * kBN + tid] = pr;
                const unsigned any = __ballot_sync(0xffffffffu, pr >= 0);
                if (tid == 0) Pany[buf ^ 1] = any != 0u ? 1 : 0;
            }
            if (tid == 0) Pnext[buf ^ 1] = tn;
        }
        __syncthreads();  // A: Cs holds this tile, Prow of the next tile is visible
        const int tau_nx = Pnext[buf ^ 1];
        const bool has_next = tile_start(tau_nx) < end;
        const bool cur_valid = Pany[buf] != 0, nxt_valid = has_next && Pany[buf ^ 1] != 0;
        if (nxt_valid) ld.issue(a, Prow + (buf ^ 1) * kBN, tid);

        if (cur_valid) {
        // ---- scores: warp w -> rows [rgi*SR, +SR) x keys [kgi*4, +4); lanes split the 576-wide dot
        {
            const int rgi = w >> 2, kgi = w & 3;
            float v[NV];
#pragma unroll
            for (int i = 0; i < NV; ++i) v[i] = 0.0f;
            const float* qp = Qs + rgi * SR * kW;
            const float* cp = Cs + kgi * 4 * kW;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int k = 4 * lane + 128 * i;
                float4 qv[SR], cv[4];
#pragma unroll
                for (int r = 0; r < SR; ++r) qv[r] = *reinterpret_cast<const float4*>(qp + r * kW + k);
#pragma unroll
                for (int c = 0; c < 4; ++c) cv[c] = *reinterpret_cast<const float4*>(cp + c * kW + k);
#pragma unroll
                for (int r = 0; r < SR; ++r)
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        float x = v[r * 4 + c];
                        x = fmaf(qv[r].x, cv[c].x, x);
                        x = fmaf(qv[r].y, cv[c].y, x);
                        x = fmaf(qv[r].z, cv[c].z, x);
                        x = fmaf(qv[r].w, cv[c].w, x);
                        v[r * 4 + c] = x;
                    }
            }
            {
                float2 qv[SR], cv[4];
#pragma unroll
                for (int r = 0; r < SR; ++r) qv[r] = *reinterpret_cast<const float2*>(qp + r * kW + kR + 2 * lane);
#pragma unroll
                for (int c = 0; c < 4; ++c) cv[c] = *reinterpret_cast<const float2*>(cp + c * kW + kR + 2 * lane);
#pragma unroll
                for (int r = 0; r < SR; ++r)
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        float x = v[r * 4 + c];
                        x = fmaf(qv[r].x, cv[c].x, x);
                        x = fmaf(qv[r].y, cv[c].y, x);
                        v[r * 4 + c] = x;
                    }
            }
            Rs<NV, 16>::run(v, lane);
            int row_l, key_l;
            bool writer;
            if (NV == 32) { row_l = lane >> 2; key_l = lane & 3; writer = true; }
            else { row_l = lane >> 3; key_l = (lane >> 1) & 3; writer = (lane & 1) == 0; }
            if (writer) {
                const int key = kgi * 4 + key_l;
                Ss[(rgi * SR + row_l) * kBN + key] = Prow[buf * kBN + key] >= 0 ? v[0] * a.scale : neg_inf();
            }
        }
        __syncthreads();  // B

        // ---- online softmax: thread -> (row, key)
        if (tid < RM * kBN) {
            const int row = tid >> 4, key = tid & 15;
            const float sv = Ss[row * kBN + key];
            float cm = sv;
#pragma unroll
            for (int mk = 8; mk >= 1; mk >>= 1) cm = fmaxf(cm, __shfl_xor_sync(0xffffffffu, cm, mk));
            const float mn = fmaxf(m_run, cm);
            float p, corr;
            if (mn == neg_inf()) { p = 0.0f; corr = 1.0f; }
            else {
                p = (sv == neg_inf()) ? 0.0f : expf(sv - mn);
                corr = (m_run == neg_inf()) ? 0.0f : expf(m_run - mn);
            }
            float ps = p;
#pragma unroll
            for (int mk = 8; mk >= 1; mk >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, mk);
            l_run = l_run * corr + ps;
            m_run = mn;
            Ps[key * RM + row] = p;
            if (key == 0) Corr[row] = corr;
        }
        __syncthreads();  // C

        // ---- O += P C : thread -> RP rows x 8 columns
        {
            const int rg = tid >> 6;
            const int c0 = lane * 4 + (w & 1) * 128, c1 = c0 + 256;
#pragma unroll
            for (int r = 0; r < RP; ++r) {
                const float cr = Corr[rg * RP + r];
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[r][e] *= cr;
            }
#pragma unroll
            for (int key = 0; key < kBN; ++key) {
                float p[RP];
                if (RP == 4) {
                    const float4 pv = *reinterpret_cast<const float4*>(Ps + key * RM + rg * RP);
                    p[0] = pv.x; p[1] = pv.y; p[2] = pv.z; p[3] = pv.w;
                } else {
                    const float2 pv = *reinterpret_cast<const float2*>(Ps + key * RM + rg * RP);
                    p[0] = pv.x; p[1] = pv.y;
                }
                const float4 x = *reinterpret_cast<const float4*>(Cs + key * kW + c0);
                const float4 y = *reinterpret_cast<const float4*>(Cs + key * kW + c1);
#pragma unroll
                for (int r = 0; r < RP; ++r) {
                    acc[r][0] = fmaf(p[r], x.x, acc[r][0]);
                    acc[r][1] = fmaf(p[r], x.y, acc[r][1]);
                    acc[r][2] = fmaf(p[r], x.z, acc[r][2]);
                    acc[r][3] = fmaf(p[r], x.w, acc[r][3]);
                    acc[r][4] = fmaf(p[r], y.x, acc[r][4]);
                    acc[r][5] = fmaf(p[r], y.y, acc[r][5]);
                    acc[r][6] = fmaf(p[r], y.z, acc[r][6]);
                    acc[r][7] = fmaf(p[r], y.w, acc[r][7]);
                }
            }
        }
        }
        __syncthreads();  // D
        if (nxt_valid) ld.commit(Cs, tid);
        tau = tau_nx;
    }

    // ---- epilogue
    __syncthreads();
    if (tid < RM * kBN && (tid & 15) == 0) {
        Ss[tid >> 4] = l_run;
        Ss[RM + (tid >> 4)] = m_run;
    }
    __syncthreads();
    {
        const int rg = tid >> 6;
        const int c0 = lane * 4 + (w & 1) * 128, c1 = c0 + 256;
#pragma unroll
        for (int r = 0; r < RP; ++r) {
            const int row = rg * RP + r, h = h0 + row;
            if (h >= a.H) continue;
            const float l = Ss[row], m = Ss[RM + row];
            if (a.direct) {
                const float mult = final_mult(m, l, a.sinks, h);
                float* o = a.out + t * a.out_tok + static_cast<int64_t>(h) * a.out_head;
                *reinterpret_cast<float4*>(o + c0) = make_float4(acc[r][0] * mult, acc[r][1] * mult, acc[r][2] * mult, acc[r][3] * mult);
                *reinterpret_cast<float4*>(o + c1) = make_float4(acc[r][4] * mult, acc[r][5] * mult, acc[r][6] * mult, acc[r][7] * mult);
            } else {
                const int64_t base = (static_cast<int64_t>(h) * a.T + t) * a.nsplit + s;
                float* o = a.part + base * kR;
                if (nonempty || a.zero_empty) {
                    *reinterpret_cast<float4*>(o + c0) = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
                    *reinterpret_cast<float4*>(o + c1) = make_float4(acc[r][4], acc[r][5], acc[r][6], acc[r][7]);
                }
                if (c0 == 0) { a.pmd[base * 2] = m; a.pmd[base * 2 + 1] = l; }
            }
        }
    }
}

#include "mla_latent_attn_tc.inc"
#include "mla_latent_attn_wmma.inc"

// ---------------------------------------------------------------------------------------------------------------- generic kernel
__device__ __forceinline__ float ld_lat(const DevArgs& a, int64_t pr, int i) {
    if (a.type == 0) return __ldg(static_cast<const float*>(a.lat) + pr * a.lat_stride + i);
    if (a.type == 1) return __half2float(__ldg(static_cast<const __half*>(a.lat) + pr * a.lat_stride + i));
    return static_cast<float>(__ldg(static_cast<const int8_t*>(a.lat) + pr * a.lat_stride + i)) *
           __half2float(__ldg(static_cast<const __half*>(a.scales) + pr * a.scale_stride + (i >> 5)));
}
__device__ __forceinline__ float ld_pe(const DevArgs& a, int64_t pr, int i) {
    if (a.pe) {
        if (a.type == 0) return __ldg(static_cast<const float*>(a.pe) + pr * a.pe_stride + i);
        return __half2float(__ldg(static_cast<const __half*>(a.pe) + pr * a.pe_stride + i));
    }
    if (a.type == 0) return __ldg(static_cast<const float*>(a.lat) + pr * a.lat_stride + a.R + i);
    return __half2float(__ldg(static_cast<const __half*>(a.lat) + pr * a.lat_stride + a.R + i));
}

template <int NC>
__global__ void __launch_bounds__(kThreads) mla_generic_kernel(const DevArgs a) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int R = a.R, P = a.P;
    float* qs = reinterpret_cast<float*>(smem_raw);       // [R + P]
    float* wacc = qs + R + P;                              // [8][R]
    float* wml = wacc + 8 * R;                             // [8][2]
    pdl_wait();
    const int h = blockIdx.x, s = blockIdx.y, t = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int nkv = n_kv_of(a, t);
    const int qpos = a.q_pos ? __ldg(a.q_pos + t) : 0;
    const int end_idx = a.sel ? min(a.n_sel, a.max_idx) : min(nkv, a.max_idx);
    for (int i = tid; i < R; i += kThreads) qs[i] = a.q_abs[t * a.qa_tok + static_cast<int64_t>(h) * a.qa_head + i];
    for (int i = tid; i < P; i += kThreads) qs[R + i] = a.q_rope[t * a.qr_tok + static_cast<int64_t>(h) * a.qr_head + i];
    __syncthreads();
    float m = neg_inf(), l = 0.0f, acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int u = s; u * kUnit < end_idx; u += a.nsplit)
    for (int idx = u * kUnit + w; idx < min(u * kUnit + kUnit, end_idx); idx += 8) {
        const int pr = resolve_row(a, t, nkv, qpos, idx, end_idx);
        if (pr < 0) continue;
        float cv[NC];
        float sc = 0.0f;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int i = lane + 32 * c;
            cv[c] = i < R ? ld_lat(a, pr, i) : 0.0f;
            sc = fmaf(qs[i < R ? i : 0], cv[c], sc);  // padded lanes have cv == 0
        }
        for (int i = lane; i < P; i += 32) sc = fmaf(qs[R + i], ld_pe(a, pr, i), sc);
#pragma unroll
        for (int mk = 16; mk >= 1; mk >>= 1) sc += __shfl_xor_sync(0xffffffffu, sc, mk);
        sc *= a.scale;
        const float mn = fmaxf(m, sc);
        const float corr = (m == neg_inf()) ? 0.0f : expf(m - mn);
        const float p = expf(sc - mn);
        l = l * corr + p;
        m = mn;
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = fmaf(p, cv[c], acc[c] * corr);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int i = lane + 32 * c;
        if (i < R) wacc[w * R + i] = acc[c];
    }
    if (lane == 0) { wml[2 * w] = m; wml[2 * w + 1] = l; }
    __syncthreads();
    float M = neg_inf();
    for (int k = 0; k < 8; ++k) M = fmaxf(M, wml[2 * k]);
    float f[8], L = 0.0f;
    for (int k = 0; k < 8; ++k) { f[k] = (wml[2 * k] == neg_inf()) ? 0.0f : expf(wml[2 * k] - M); L += f[k] * wml[2 * k + 1]; }
    const float mult = a.direct ? final_mult(M, L, a.sinks, h) : 1.0f;
    const int64_t base = (static_cast<int64_t>(h) * a.T + t) * a.nsplit + s;
    for (int i = tid; i < R; i += kThreads) {
        float o = 0.0f;
        for (int k = 0; k < 8; ++k) o = fmaf(f[k], wacc[k * R + i], o);
        if (a.direct) a.out[t * a.out_tok + static_cast<int64_t>(h) * a.out_head + i] = o * mult;
        else a.part[base * R + i] = o;
    }
    if (!a.direct && tid == 0) { a.pmd[base * 2] = M; a.pmd[base * 2 + 1] = L; }
}

// ---------------------------------------------------------------------------------------------------------------- merge
__global__ void __launch_bounds__(128) mla_merge_kernel(const DevArgs a) {
    __shared__ float wsh[kMaxSplit], lsh[kMaxSplit];
    pdl_wait();
    const int row = blockIdx.x, h = row / a.T, t = row - h * a.T, tid = threadIdx.x;
    const int ns = a.nsplit;
    const int64_t base = static_cast<int64_t>(row) * ns;
    float M = neg_inf();
    for (int k = 0; k < ns; ++k) M = fmaxf(M, __ldg(a.pmd + (base + k) * 2));
    float sk = neg_inf();
    if (a.sinks) { sk = __ldg(a.sinks + h); M = fmaxf(M, sk); }
    for (int k = tid; k < ns; k += 128) {
        const float mk = __ldg(a.pmd + (base + k) * 2);
        wsh[k] = (mk == neg_inf()) ? 0.0f : expf(mk - M);
        lsh[k] = __ldg(a.pmd + (base + k) * 2 + 1);
    }
    __syncthreads();
    float L = (a.sinks && sk != neg_inf()) ? expf(sk - M) : 0.0f;
    for (int k = 0; k < ns; ++k) L += wsh[k] * lsh[k];
    const float inv = L > 0.0f ? 1.0f / L : 0.0f;
    for (int i = tid * 4; i < a.R; i += 128 * 4) {
        float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
        for (int k = 0; k < ns; ++k) {
            const float wk = wsh[k];
            if (wk == 0.0f) continue;  // an empty chunk contributes nothing (its partial may not even have been written)
            const float4 v = __ldg(reinterpret_cast<const float4*>(a.part + (base + k) * a.R + i));
            o.x = fmaf(wk, v.x, o.x); o.y = fmaf(wk, v.y, o.y); o.z = fmaf(wk, v.z, o.z); o.w = fmaf(wk, v.w, o.w);
        }
        float* dst = a.out + t * a.out_tok + static_cast<int64_t>(h) * a.out_head + i;
        dst[0] = o.x * inv; dst[1] = o.y * inv; dst[2] = o.z * inv; dst[3] = o.w * inv;
    }
}

// ---------------------------------------------------------------------------------------------------------------- host side
struct DevInfo { bool init = false; int sm = 0, cc = 0, smem_optin = 0; };
DevInfo& dev_info() {
    static DevInfo infos[32];
    static std::mutex mu;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 32) dev = 0;
    std::lock_guard<std::mutex> lk(mu);
    DevInfo& d = infos[dev];
    if (!d.init) {
        int sm = 0, maj = 0, mnr = 0, so = 0;
        cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev);
        cudaDeviceGetAttribute(&so, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        d.sm = sm; d.cc = maj * 10 + mnr; d.smem_optin = so; d.init = true;
    }
    return d;
}

#if defined(MAYA_QWEN_USE_HIP)
constexpr bool kTcCompiled = false;   // the mma.sync kernels are PTX: not built for AMD, the scalar fp32 kernels serve every precision
#else
constexpr bool kTcCompiled = true;
#endif
enum Variant { kVarFast16 = 1, kVarFast8 = 2, kVarGeneric = 3, kVarTcFast = 4, kVarTcSplit = 5, kVarWmma = 6 };

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

bool fast_ok(const MlaLatentArgs& a, int64_t lat_stride, int64_t pe_stride) {
    if (a.R != kR || a.P != kP) return false;
    if (!aligned16(a.q_abs) || !aligned16(a.q_rope) || !aligned16(a.out) || (a.qa_tok | a.qa_head | a.qr_tok | a.qr_head | a.out_tok | a.out_head) & 3) return false;
    if (a.part && (!aligned16(a.part))) return false;
    const size_t es = a.type == MlaCacheType::kF32 ? 4 : a.type == MlaCacheType::kF16 ? 2 : 1;
    if (!aligned16(a.lat) || (static_cast<size_t>(lat_stride) * es) & 15) return false;
    if (a.pe && (!aligned16(a.pe) || (static_cast<size_t>(pe_stride) * (a.type == MlaCacheType::kF32 ? 4 : 2)) & 15)) return false;
    if (a.type == MlaCacheType::kQ8_0 && (!a.pe || !a.lat_scales)) return false;
    // the fused row of an interleaved cache has P values right after R: 16 B alignment of that row start is covered by lat_stride % 16 B
    return true;
}

struct Resolved { int64_t lat_stride, scale_stride, pe_stride; };

Resolved resolve_strides(const MlaLatentArgs& a) {
    Resolved r;
    r.lat_stride = a.lat_stride ? a.lat_stride : (a.pe ? a.R : a.R + a.P);
    r.scale_stride = a.scale_stride ? a.scale_stride : a.R / 32;
    r.pe_stride = a.pe_stride ? a.pe_stride : a.P;
    return r;
}

cudaError_t validate(const MlaLatentArgs& a) {
    if (a.n_head <= 0 || a.n_tok <= 0 || a.R <= 0 || a.P < 0 || a.R % 4 || a.R > 1024) return cudaErrorInvalidValue;
    if (!a.q_abs || !a.q_rope || !a.lat) return cudaErrorInvalidValue;
    if (a.type == MlaCacheType::kQ8_0 && (!a.pe || !a.lat_scales || a.R % 32)) return cudaErrorInvalidValue;
    if (a.type == MlaCacheType::kF16x2) {   // the WMMA kernel: AMD only, R = 512, P = 64, interleaved k_pe, dense visibility, 16 B aligned rows
#if !defined(MAYA_QWEN_USE_HIP)
        return cudaErrorInvalidValue;
#endif
        if (a.R != 512 || a.P != 64 || a.pe || a.kv_pos || a.sel || a.sel_mask || a.page_table || a.lat_stride != 1152 || (reinterpret_cast<uintptr_t>(a.lat) & 15u)) return cudaErrorInvalidValue;
    }
    if (a.page_table && a.page_size <= 0) return cudaErrorInvalidValue;
    if ((a.kv_pos || a.n_kv_cap_by_qpos) && !a.q_pos) return cudaErrorInvalidValue;
    if (a.sel_mask && a.mask_words <= 0) return cudaErrorInvalidValue;
    if (a.sel ? a.n_sel <= 0 : a.max_kv <= 0) return cudaErrorInvalidValue;
    if (a.n_tok > 65535) return cudaErrorInvalidValue;
    return cudaSuccess;
}

int ceil_div(int a, int b) { return (a + b - 1) / b; }

struct Chosen { int variant, rm, n_split, split_len; };

bool mma_allowed(const MlaLatentArgs& a) {
    static const bool env_off = [] { const char* e = std::getenv("MAYA_MLA_MMA"); return e && e[0] == '0'; }();
    return a.allow_mma && !env_off;
}

// what kAuto does on this device / cache type (filled in from the measurements, see MLA-KERNEL.md)
// fp32 caches stay on the scalar fp32 path (the accuracy reference; the split tensor-core path is only ~1.3x faster on the cards measured).  fp16 / Q8_0
// caches carry their own rounding, so the split tensor-core path (about fp32 accuracy of the products) is the default there.
bool tc_by_default(const MlaLatentArgs& a, const DevInfo& d) { return d.cc >= 80 && a.type != MlaCacheType::kF32; }

// Single-plane tensor-core kernel: `resident` blocks run at once (2 per SM for the 16-head tile, 1 for the 32-head tile).  A block with n chunks does ceil(units / n) units of 64 slots
// plus a fixed cost (loading its queries, the prologue: about 0.8 of a unit); a call takes waves(n) block times, and every extra chunk adds merge traffic (0.05 of a unit).
int pick_splits_tc(long tiles, long resident, int units, int cap) {
    const int hi = units < cap ? units : cap;
    int best = 1;
    double best_cost = 1e30;
    for (int n = 1; n <= hi; ++n) {
        const long waves = (tiles * n + resident - 1) / resident;
        const double per_block = 0.8 + static_cast<double>((units + n - 1) / n);
        const double cost = static_cast<double>(waves) * per_block + 0.05 * n;
        if (cost < best_cost) { best_cost = cost; best = n; }
    }
    return best;
}

Chosen choose(const MlaLatentArgs& a) {
    const DevInfo& d = dev_info();
    const Resolved rs = resolve_strides(a);
    Chosen c{kVarGeneric, 1, 1, 16};
    if (a.type == MlaCacheType::kF16x2) { c.variant = kVarWmma; c.rm = 16; }
    else if (fast_ok(a, rs.lat_stride, rs.pe_stride) && d.cc >= 61) {
        if (d.smem_optin >= static_cast<int>(fast_smem_bytes(16))) { c.variant = kVarFast16; c.rm = 16; }
        else if (d.smem_optin >= static_cast<int>(fast_smem_bytes(8))) { c.variant = kVarFast8; c.rm = 8; }
        // STRATA_MLA_FORCE=rm8|generic: test hooks that run the small-shared-memory (sm_75) variant or the generic kernel on any device
        static const int force = [] { const char* e = std::getenv("MAYA_MLA_FORCE"); return !e ? 0 : !std::strcmp(e, "rm8") ? 1 : !std::strcmp(e, "generic") ? 2 : 0; }();
        if (force == 1 && d.smem_optin >= static_cast<int>(fast_smem_bytes(8))) { c.variant = kVarFast8; c.rm = 8; }
        if (force == 2) { c.variant = kVarGeneric; c.rm = 1; }
        const bool want_tc = a.precision == MlaPrecision::kTcFast || a.precision == MlaPrecision::kTcSplit || (a.precision == MlaPrecision::kAuto && tc_by_default(a, d));
        if (force == 0 && want_tc && mma_allowed(a) && kTcCompiled && d.cc >= 75 && d.smem_optin >= static_cast<int>(tc_smem_bytes(false, 2, false))) {
            c.variant = (a.precision == MlaPrecision::kTcFast) ? kVarTcFast : kVarTcSplit;
            static const int split_mt2 = [] { const char* e = std::getenv("MAYA_MLA_SPLIT_MT"); return e ? std::atoi(e) : 2; }();   // 32-head tiles in the split mode (bit-identical to 16 heads; STRATA_MLA_SPLIT_MT=0 turns them off)
            c.rm = (c.variant == kVarTcSplit && split_mt2 == 2 && d.smem_optin >= static_cast<int>(tc_smem_bytes(false, 2, true)) && a.n_head % 32 == 0 && a.n_tok >= 16 && !a.bit_exact_per_query) ? 32 : (c.variant == kVarTcFast && a.n_head % 32 == 0 && (static_cast<long>(a.n_tok) * (a.n_head / 32) >= 16 || (a.type == MlaCacheType::kQ8_0 && a.n_head >= 128 && d.sm >= 96)) && !a.bit_exact_per_query) ? 32 : 16;   // Q8_0 decode at 128 heads: the dequantisation repeats for every 16-head tile; measured: +13 % on the 110-SM sm_120 card, -12 % on the 48-SM sm_86 card   // 32 heads a block pays off with 16+ tiles of 32 heads (verify windows of 8+, prompts); decode and the per-query mode keep 16 (2 blocks per SM, more parallelism)
        }
    }
    const int max_idx = a.sel ? a.n_sel : a.max_kv;
    const int heads_per_blk = c.variant == kVarGeneric ? 1 : c.rm;
    const long tiles = static_cast<long>(a.bit_exact_per_query ? 1 : a.n_tok) * ceil_div(a.n_head, heads_per_blk);
    // Chunks are round-robin units of kUnit slots, so the chunk count never needs to follow the real length: it follows the reserved length
    // (graph replay) and the number of row tiles (bit_exact_per_query: as for one token), aiming at two waves of blocks.
    const int units = ceil_div(max_idx, kUnit);
    const int cap = max_idx >= kLongCtx ? kMaxSplit : kDefaultSplitCap;   // long reserved contexts (128K / 256K): up to 256 chunks, so a card with more SMs than 2 x 64 blocks is not left idle
    int ns;
    if (a.n_split > 0) ns = a.n_split < kMaxSplit ? a.n_split : kMaxSplit;   // an explicit count is honoured exactly (a caller's merge expects that many chunks; extra ones are empty)
    else if (c.variant == kVarTcFast) {
        ns = pick_splits_tc(tiles, static_cast<long>(d.sm) * (c.rm == 32 ? 1 : 2), units, cap);
    } else {
        const long target = 2L * d.sm;   // two waves at one block per SM (the scalar and the split kernels; Ling's choice, unchanged)
        ns = static_cast<int>((target + tiles - 1) / tiles);
        if (ns > cap) ns = cap;
        if (ns > units) ns = units;
    }
    if (ns < 1) ns = 1;
    c.n_split = ns;
    c.split_len = kUnit;
    return c;
}

template <typename Kern, typename... Args>
cudaError_t launch_k(Kern k, dim3 g, dim3 b, size_t smem, cudaStream_t st, bool pdl, Args... args) {
#if defined(MAYA_QWEN_USE_HIP)
    (void)pdl;   // no programmatic dependent launch on AMD
    hipLaunchKernelGGL(k, g, b, smem, st, args...);
    return hipGetLastError();
#else
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = g; cfg.blockDim = b; cfg.dynamicSmemBytes = smem; cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    if (pdl && dev_info().cc >= 90) { cfg.attrs = at; cfg.numAttrs = 1; }
    return cudaLaunchKernelEx(&cfg, k, args...);
#endif
}

// The attribute is set once per (kernel, device) so that a launch inside a captured graph does no host-side configuration after the first call.
template <typename K>
void set_smem(K kernel, size_t bytes) {
    if (bytes <= 48 * 1024) return;
    static std::mutex mu;
    static std::vector<std::pair<const void*, int>> done;
    int dev = 0;
    cudaGetDevice(&dev);
    const void* key = reinterpret_cast<const void*>(kernel);
    std::lock_guard<std::mutex> lk(mu);
    for (auto& p : done) if (p.first == key && p.second == dev) return;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
#if defined(MAYA_QWEN_USE_HIP)
    (void)hipGetLastError();   // a refused attribute must not become the error of the next launch
#endif
    done.emplace_back(key, dev);
}

template <int RM, int SR>
cudaError_t launch_fast(const DevArgs& d, MlaCacheType type, dim3 grid, cudaStream_t st, bool pdl) {
    const size_t sm = fast_smem_bytes(RM);
    switch (type) {
        case MlaCacheType::kF32: set_smem(mla_fast_kernel<RM, SR, 0>, sm); return launch_k(mla_fast_kernel<RM, SR, 0>, grid, dim3(kThreads), sm, st, pdl, d);
        case MlaCacheType::kF16: set_smem(mla_fast_kernel<RM, SR, 1>, sm); return launch_k(mla_fast_kernel<RM, SR, 1>, grid, dim3(kThreads), sm, st, pdl, d);
        default: set_smem(mla_fast_kernel<RM, SR, 2>, sm); return launch_k(mla_fast_kernel<RM, SR, 2>, grid, dim3(kThreads), sm, st, pdl, d);
    }
}

template <int CT, bool SPLIT, int MT>
cudaError_t launch_tc_t(const DevArgs& d, dim3 grid, cudaStream_t st, bool pdl) {
    const size_t sm = tc_smem_bytes(CT == 1 || (CT == 2 && !SPLIT), MT, SPLIT);
    set_smem(mla_tc_kernel<CT, SPLIT, MT>, sm);
    return launch_k(mla_tc_kernel<CT, SPLIT, MT>, grid, dim3(kThreads), sm, st, pdl, d);
}

// mt32: 32 heads a block (single-plane mode only)
cudaError_t launch_tc(const DevArgs& d, MlaCacheType type, bool split, bool mt32, dim3 grid, cudaStream_t st, bool pdl) {
    switch (type) {
        case MlaCacheType::kF32: return split ? (mt32 ? launch_tc_t<0, true, 2>(d, grid, st, pdl) : launch_tc_t<0, true, 1>(d, grid, st, pdl)) : mt32 ? launch_tc_t<0, false, 2>(d, grid, st, pdl) : launch_tc_t<0, false, 1>(d, grid, st, pdl);
        case MlaCacheType::kF16: return split ? (mt32 ? launch_tc_t<1, true, 2>(d, grid, st, pdl) : launch_tc_t<1, true, 1>(d, grid, st, pdl)) : mt32 ? launch_tc_t<1, false, 2>(d, grid, st, pdl) : launch_tc_t<1, false, 1>(d, grid, st, pdl);
        default: return split ? (mt32 ? launch_tc_t<2, true, 2>(d, grid, st, pdl) : launch_tc_t<2, true, 1>(d, grid, st, pdl)) : mt32 ? launch_tc_t<2, false, 2>(d, grid, st, pdl) : launch_tc_t<2, false, 1>(d, grid, st, pdl);
    }
}

template <int NC>
cudaError_t launch_generic(const DevArgs& d, dim3 grid, cudaStream_t st, bool pdl) {
    const size_t sm = (static_cast<size_t>(d.R) * 9 + d.P + 16) * 4;
    set_smem(mla_generic_kernel<NC>, sm);
    return launch_k(mla_generic_kernel<NC>, grid, dim3(kThreads), sm, st, pdl, d);
}

void fill_dev(const MlaLatentArgs& a, const Chosen& c, bool direct, bool zero_empty, float* part, float* pmd, DevArgs* d) {
    const Resolved rs = resolve_strides(a);
    d->q_abs = a.q_abs; d->q_rope = a.q_rope;
    d->qa_tok = a.qa_tok; d->qa_head = a.qa_head; d->qr_tok = a.qr_tok; d->qr_head = a.qr_head;
    d->lat = a.lat; d->scales = a.lat_scales; d->pe = a.pe; d->lat_old = a.lat_old; d->recent = a.recent;
    d->lat_stride = rs.lat_stride; d->scale_stride = rs.scale_stride; d->pe_stride = rs.pe_stride;
    d->page_table = a.page_table; d->page_size = a.page_size; d->pt_tok = a.pt_tok;
    d->kv_base = a.kv_base; d->kv_base_dev = a.kv_base_dev; d->n_kv = a.n_kv; d->n_kv_dev = a.n_kv_dev; d->n_kv_dev_stride = a.n_kv_dev_stride;
    d->kv_pos = a.kv_pos; d->q_pos = a.q_pos; d->window = a.window; d->nkv_cap = a.n_kv_cap_by_qpos ? 1 : 0; d->sel_mask = a.sel_mask; d->mask_words = a.mask_words;
    d->sel = a.sel; d->n_sel = a.n_sel; d->sel_tok = a.sel_tok;
    d->out = a.out; d->out_tok = a.out_tok; d->out_head = a.out_head; d->sinks = a.sinks;
    d->part = part; d->pmd = pmd;
    d->H = a.n_head; d->T = a.n_tok; d->R = a.R; d->P = a.P;
    d->nsplit = c.n_split; d->max_idx = a.sel ? a.n_sel : a.max_kv; d->zero_empty = zero_empty ? 1 : 0; d->direct = direct ? 1 : 0; d->type = static_cast<int>(a.type);
    d->scale = a.scale;
}

cudaError_t launch_main(const MlaLatentArgs& a, const Chosen& c, bool direct, bool zero_empty, float* part, float* pmd, cudaStream_t st) {
    DevArgs d;
    fill_dev(a, c, direct, zero_empty, part, pmd, &d);
    if (c.variant == kVarTcFast || c.variant == kVarTcSplit) return launch_tc(d, a.type, c.variant == kVarTcSplit, c.rm == 32, dim3(a.n_tok, ceil_div(a.n_head, c.rm), c.n_split), st, a.use_pdl);
    if (c.variant == kVarWmma) {
        set_smem(mla_wmma_kernel, mw_smem_bytes());
        return launch_k(mla_wmma_kernel, dim3(a.n_tok, ceil_div(a.n_head, 16), c.n_split), dim3(kThreads), mw_smem_bytes(), st, a.use_pdl, d);
    }
    if (c.variant == kVarFast16) return launch_fast<16, 8>(d, a.type, dim3(a.n_tok, ceil_div(a.n_head, 16), c.n_split), st, a.use_pdl);
    if (c.variant == kVarFast8) return launch_fast<8, 4>(d, a.type, dim3(a.n_tok, ceil_div(a.n_head, 8), c.n_split), st, a.use_pdl);
    const dim3 grid(a.n_head, c.n_split, a.n_tok);
    if (a.R <= 128) return launch_generic<4>(d, grid, st, a.use_pdl);
    if (a.R <= 256) return launch_generic<8>(d, grid, st, a.use_pdl);
    if (a.R <= 512) return launch_generic<16>(d, grid, st, a.use_pdl);
    return launch_generic<32>(d, grid, st, a.use_pdl);
}

size_t part_floats_of(const MlaLatentArgs& a, int ns) { return static_cast<size_t>(a.n_head) * a.n_tok * ns * a.R; }
size_t pmd_floats_of(const MlaLatentArgs& a, int ns) { return static_cast<size_t>(a.n_head) * a.n_tok * ns * 2; }

cudaError_t get_buffers(const MlaLatentArgs& a, int ns, float** part, float** pmd) {
    *part = a.part; *pmd = a.pmd;
    if (*part && *pmd) return cudaSuccess;
    const size_t pf = (part_floats_of(a, ns) + 63) & ~size_t(63), mf = pmd_floats_of(a, ns);
    if (!a.workspace || a.workspace_bytes < (pf + mf) * 4) return cudaErrorInvalidValue;
    float* base = static_cast<float*>(a.workspace);
    if (!*part) *part = base;
    if (!*pmd) *pmd = base + pf;
    return cudaSuccess;
}

cudaError_t launch_merge(const MlaLatentArgs& a, const Chosen& c, float* part, float* pmd, cudaStream_t st) {
    DevArgs d;
    fill_dev(a, c, false, false, part, pmd, &d);
    return launch_k(mla_merge_kernel, dim3(a.n_head * a.n_tok), dim3(128), 0, st, a.use_pdl, d);
}

// Sets the dynamic shared-memory attributes of the kernels a call will use, so that a launch inside a captured graph configures nothing.
template <int CT, bool SPLIT, int MT>
void prep_tc() { set_smem(mla_tc_kernel<CT, SPLIT, MT>, tc_smem_bytes(CT == 1 || (CT == 2 && !SPLIT), MT, SPLIT)); }

void prepare_kernels(const Chosen& c, const MlaLatentArgs& a) {
    const int ct = static_cast<int>(a.type);
    if (c.variant == kVarTcSplit) {
        if (c.rm == 32) { if (ct == 0) prep_tc<0, true, 2>(); else if (ct == 1) prep_tc<1, true, 2>(); else prep_tc<2, true, 2>(); }
        else { if (ct == 0) prep_tc<0, true, 1>(); else if (ct == 1) prep_tc<1, true, 1>(); else prep_tc<2, true, 1>(); }
    }
    if (c.variant == kVarTcFast) {
        if (c.rm == 32) { if (ct == 0) prep_tc<0, false, 2>(); else if (ct == 1) prep_tc<1, false, 2>(); else prep_tc<2, false, 2>(); }
        else { if (ct == 0) prep_tc<0, false, 1>(); else if (ct == 1) prep_tc<1, false, 1>(); else prep_tc<2, false, 1>(); }
    }
    if (c.variant == kVarFast16) {
        if (ct == 0) set_smem(mla_fast_kernel<16, 8, 0>, fast_smem_bytes(16)); else if (ct == 1) set_smem(mla_fast_kernel<16, 8, 1>, fast_smem_bytes(16)); else set_smem(mla_fast_kernel<16, 8, 2>, fast_smem_bytes(16));
    } else if (c.variant == kVarFast8) {
        if (ct == 0) set_smem(mla_fast_kernel<8, 4, 0>, fast_smem_bytes(8)); else if (ct == 1) set_smem(mla_fast_kernel<8, 4, 1>, fast_smem_bytes(8)); else set_smem(mla_fast_kernel<8, 4, 2>, fast_smem_bytes(8));
    }
}

}  // namespace

int mla_latent_suggest_splits(int n_head, int n_tok, int max_kv, MlaCacheType type, MlaPrecision precision, bool bit_exact_per_query) {
    // the plan depends on the geometry only: aligned dummy pointers stand in for the buffers
    const float* f = reinterpret_cast<const float*>(static_cast<uintptr_t>(4096));
    MlaLatentArgs a;
    a.n_head = n_head; a.n_tok = n_tok; a.scale = 1.0f;
    a.q_abs = f; a.qa_tok = static_cast<int64_t>(n_head) * 512; a.qa_head = 512;
    a.q_rope = f; a.qr_tok = static_cast<int64_t>(n_head) * 64; a.qr_head = 64;
    a.lat = f; a.type = type; a.pe = type == MlaCacheType::kF32 ? nullptr : f; a.lat_scales = f;
    a.max_kv = max_kv; a.precision = precision; a.bit_exact_per_query = bit_exact_per_query;
    MlaLatentPlan p;
    return mla_latent_plan(a, &p) == cudaSuccess ? p.n_split : 1;
}

cudaError_t mla_latent_plan(const MlaLatentArgs& a, MlaLatentPlan* plan) {
    if (validate(a) != cudaSuccess) return cudaErrorInvalidValue;
    const Chosen c = choose(a);
    prepare_kernels(c, a);
    if (plan) {
        plan->n_split = c.n_split; plan->split_len = c.split_len; plan->variant = c.variant; plan->tensor_core = c.variant >= kVarTcFast;
        plan->part_floats = part_floats_of(a, c.n_split); plan->pmd_floats = pmd_floats_of(a, c.n_split);
        plan->workspace_bytes = c.n_split == 1 ? 0 : (((plan->part_floats + 63) & ~size_t(63)) + plan->pmd_floats) * 4;
        plan->name = c.variant == kVarFast16 ? "simt-fp32-rm16" : c.variant == kVarFast8 ? "simt-fp32-rm8" : c.variant == kVarTcSplit ? "tc-split" : c.variant == kVarTcFast ? "tc-fast" : "generic";
    }
    return cudaSuccess;
}

cudaError_t mla_latent_attn_partials(const MlaLatentArgs& a, cudaStream_t st) {
    if (validate(a) != cudaSuccess) return cudaErrorInvalidValue;
    const Chosen c = choose(a);
    float *part, *pmd;
    cudaError_t e = get_buffers(a, c.n_split, &part, &pmd);
    if (e != cudaSuccess) return e;
    return launch_main(a, c, false, true, part, pmd, st);
}

cudaError_t mla_latent_attn_merge(const MlaLatentArgs& a, cudaStream_t st) {
    if (validate(a) != cudaSuccess || !a.out) return cudaErrorInvalidValue;
    const Chosen c = choose(a);
    float *part, *pmd;
    cudaError_t e = get_buffers(a, c.n_split, &part, &pmd);
    if (e != cudaSuccess) return e;
    return launch_merge(a, c, part, pmd, st);
}

cudaError_t mla_latent_attn(const MlaLatentArgs& a, cudaStream_t st) {
    if (validate(a) != cudaSuccess || !a.out) return cudaErrorInvalidValue;
    const Chosen c = choose(a);
    if (c.n_split == 1) return launch_main(a, c, true, false, nullptr, nullptr, st);
    float *part, *pmd;
    cudaError_t e = get_buffers(a, c.n_split, &part, &pmd);
    if (e != cudaSuccess) return e;
    e = launch_main(a, c, false, false, part, pmd, st);
    if (e != cudaSuccess) return e;
    return launch_merge(a, c, part, pmd, st);
}

}  // namespace strata::kernels

