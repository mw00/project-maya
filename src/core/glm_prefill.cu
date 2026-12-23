// src/core/glm_prefill.cu - the glm5-next batched PROMPT path (Glm5Model members).
//
// The token path (glm_fast_path.cu) reads a prompt one token at a time: every weight of the model crosses the
// memory bus once per token, ~31-55 ms each.  Here a chunk of T tokens goes through one layer at a time:
//
//   * projections are GEMMs - quantized weights dequantized to FP16 into a scratch and multiplied on the tensor
//     cores (cuBLAS), BF16 weights widened to F32 (SGEMM, the router and the hyper-connections stay F32-exact);
//   * the recurrences (KDA's delta rule, the causal convs) walk the chunk inside one kernel, the DSA caches are
//     written for every position before any token of the chunk attends;
//   * the routed experts are grouped by expert: the ones RESIDENT in the VRAM tier are multiplied where they lie
//     (llama.cpp's MMQ over the layer's whole pool partition in one launch - the slot stride is MMQ-addressable,
//     glmfast::expert_stride), the others are copied from the pinned RAM tier (or read from disk) into a small ring
//     of staging groups on the copy stream while the resident ones compute.
//
// The kernels are the token path's arithmetic (maya/kernels/glm_batch.hpp); what differs is the projections'
// rounding (FP16 activations instead of q8_1), as between llama.cpp's batched and one-token paths.  The prompt's
// routing also feeds the expert tiers' LFU counts, so the decode that follows starts from this conversation's
// experts.  MAYA_GLM_NO_PREFILL=1 keeps the token-at-a-time prompt (A/B).
#include "glm_fast_state.hpp"
#include "glm_tier_numa.hpp"   // glm-dsa B8.4
#include "glm_prefill_dsa.hpp"   // glm-dsa B9: the glm-dsa prompt layer
#include "glm_dsa_prefill_stream.hpp"   // glm-dsa B9.9
#include "maya/kernels/glmd_f16_guard.hpp"   // glm-dsa B15.1
#include "maya/kernels/glmd_mmq_pad.hpp"   // glm-dsa B15.2

#include "maya/core/exl3_mma_rows.hpp"
#include "maya/core/prefill_chunks.hpp"
#include "maya/core/prefill_gaps.hpp"
#include "maya/core/progress.hpp"
#include "maya/kernels/cpu/exl3_cpu.hpp"
#include "maya/kernels/cpu/kq_avx512.hpp"
#include "maya/kernels/dequant_bf16.hpp"
#include "maya/kernels/exl3.hpp"
#include "maya/kernels/glm_batch.hpp"
#include "maya/kernels/glm_v100.hpp"
#include "maya/kernels/glm_hip_rdna.hpp"
#include "maya/kernels/iq_kernels.hpp"
#include "maya/platform/env_switch.hpp"
#if defined(MAYA_USE_HIP)
#include "maya/prefill/gemm.hpp"
#include "maya/prefill/moe_fused_rdna4.hpp"
#include "maya/prefill/moe_rdna_f16.hpp"
#endif
#include "maya/prefill/moe_mmq.hpp"

#include "ggml.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <mutex>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace maya::core {

namespace gb = maya::kernels::glmb;
namespace mmq = maya::prefill::mmq;

// The floats a prompt token's residual rows hold that the next part reads: Flash's four mHC streams (4 x n_embd),
// GLM-5.3's one (n_embd - glm-dsa writes and reads T x n_embd of R, glm_prefill_dsa.cu).  The split's hand-over copies
// this many a token; the buffers keep Flash's 4 x n_embd carve (their sizes set the chunk length, so they stay).
static size_t pf_hop_floats(const Glm5Geometry& g) { return (size_t) (g.mhc() ? 4 : 1) * (size_t) g.n_embd; }

// MAYA_GLM_DET_TRACE (debug): an order-free hash of n floats (a sum of mixed (index, bits) words), synchronous
__global__ void dt_hash_kernel(const uint32_t* v, int64_t n, unsigned long long* out) {
    unsigned long long acc = 0;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        unsigned long long z = ((unsigned long long) i << 32) ^ v[i];
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        acc += z ^ (z >> 31);
    }
    atomicAdd(out, acc);
}
static unsigned long long dt_hash(const float* d, int64_t n, cudaStream_t s) {
    static unsigned long long* buf = nullptr;
    if (buf == nullptr) cudaMallocHost(&buf, sizeof(*buf));
    static unsigned long long* dv = nullptr;
    if (dv == nullptr) cudaMalloc(&dv, sizeof(*dv));
    cudaMemsetAsync(dv, 0, sizeof(*dv), s);
    dt_hash_kernel<<<256, 256, 0, s>>>((const uint32_t*) d, n, dv);
    cudaMemcpyAsync(buf, dv, sizeof(*dv), cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    return *buf;
}

namespace {

// the RAM free now (MemAvailable and ZFS's reclaimable ARC; Windows: the smaller of free RAM and free commit), 0 when
// unknown
int64_t avail_ram_bytes() {
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof ms;
    return GlobalMemoryStatusEx(&ms) ? (int64_t) std::min(ms.ullAvailPhys, ms.ullAvailPageFile) : 0;
#else
    long long kb = 0;
    if (FILE* f = std::fopen("/proc/meminfo", "r")) {
        char line[256];
        while (std::fgets(line, sizeof line, f))
            if (std::sscanf(line, "MemAvailable: %lld kB", &kb) == 1) break;
        std::fclose(f);
    }
    return kb > 0 ? (int64_t) kb * 1024 + glmfast::zfs_arc_reclaimable() : 0;
#endif
}

// carves 256-byte-aligned buffers off a base; with base == nullptr it only measures
struct Carve {
    uint8_t* base = nullptr;
    size_t off = 0;
    template <class Tp>
    Tp* take(size_t n) {
        Tp* p = base ? (Tp*) (base + off) : nullptr;
        off += (n * sizeof(Tp) + 255u) & ~(size_t) 255u;
        return p;
    }
};

// The device layout prefill_carve binds before the optional prestage ring.
size_t prefill_layout_bytes(size_t arena, size_t w16, size_t w32, size_t ws, size_t gbuf) {
    Carve c;
    c.take<uint8_t>(arena);
    c.take<uint16_t>(w16);
    c.take<float>(w32);
    c.take<uint8_t>(ws);
    c.take<uint8_t>(gbuf);
    return c.off;
}

constexpr int kSub = 256;   // the sub-batch the mixers, the dense FFN and the shared expert start from
constexpr int kMinPrefillChunk = 256;   // the smallest chunk the prompt path is read in (the layout's floor)
constexpr int kShSub = 2048;   // the shared expert's on CUDA (shexp_sub)
// the loan (past a layout's need) the MMQ kernels' stream-k fixup buffers get: see prefill_lend and the pool's
// size classes (src/prefill/ggml_cuda_host.cu) for why 16 MB bounds every product a chunk launches, at any chunk size
constexpr size_t kMmqSlab = (size_t) 16 << 20;
// prestaging (PrefillState::pbuf): the buffer's slots on one GPU, the chunk from which it is carved, and the fewest
// predicted rows an expert is prestaged for (below that it may not be routed at all)
constexpr int kPreSlots = 160, kPreMinRows = 4;
// resident experts routed by at most kLightRows rows of a chunk take the light kernels (gf::rows_experts) instead of
// MMQ (MAYA_GLM_PREFILL_LIGHT overrides, 0 = MMQ only); their {slot, r0, nr} ride the bounds array from kLightOff
constexpr int kLightRows = 32, kLightOff = 6144, kLightMax = (8192 - kLightOff) / 3;
// STABLE PRODUCTS (MAYA_GLM_PREFILL_STABLE=1; v1.1.75: on by default with glmfast::same_answers; before, off = the earlier launches: the stable ones cost
// 2-5% prompt speed, and with the CPU lane on the default answers still vary through the decode): a prompt's
// numbers do not depend on which experts the cache holds at that moment.  Two things made them depend on it: (1) llama.cpp's MMQ stream-k
// splits each launch's k range by the launch's tile count, and the launches are made up of the resident set and the
// staged groups - whole tiles (mmq::set_whole_tiles) give every expert's rows the same bits in any launch;
// (2) a lightly routed RESIDENT expert took the light kernels, a staged one MMQ - other bits for the same expert, so
// they are off.  Before, the same prompt read again after other requests (the cache learns from decode) gave another
// greedy answer on a sensitive model - and a request with refusal ablation switched did too.  Cost: 2-3% prompt
// speed on three V100s (2K / 8K), ~5% on a Radeon 8065S APU.
inline bool prefill_stable() {
    static const bool on = [] {
        // (on by default with glmfast::same_answers - without it the same prompt after the same requests gave other
        //  bits start to start on three V100s; MAYA_GLM_PREFILL_STABLE=0 turns it off)
        const char* v = getenv("MAYA_GLM_PREFILL_STABLE");
        return v != nullptr ? std::atoi(v) != 0 : glmfast::same_answers();
    }();
    return on;
}

struct KdaBufs {
    float* proj[3];
    float* conv[3];
    float *fa, *ga, *beta, *g1, *g2;
    uint16_t* out16;
};
KdaBufs carve_kda(Carve& c, size_t T, const Glm5Geometry& g) {
    KdaBufs b{};
    const size_t DI = (size_t) g.d_inner();
    for (int i = 0; i < 3; ++i) b.proj[i] = c.take<float>(T * DI);
    for (int i = 0; i < 3; ++i) b.conv[i] = c.take<float>(T * DI);
    b.fa = c.take<float>(T * (size_t) g.kda_head_dim);
    b.ga = c.take<float>(T * (size_t) g.kda_head_dim);
    b.beta = c.take<float>(T * (size_t) g.n_head);
    b.g1 = c.take<float>(T * DI);
    b.g2 = c.take<float>(T * DI);
    b.out16 = c.take<uint16_t>(T * DI);
    return b;
}

#if defined(MAYA_USE_HIP)
// The MLA batched products in FP16 with every head's tokens contiguous (hipBLAS picks far faster kernels than for the
// F32 ones).  The prompt attention has three paths: the rocWMMA kernel on FP16 q_abs (f16q), the wave32 WMMA kernel on
// F32 q_abs (wmma2), and the F32 kernel.  Both FP16 products and the WMMA attention are on by default;
// MAYA_GLM_MLA_F16=0 and MAYA_GLM_MLA_WMMA=0 turn them off (WMMA off keeps the F32 attention, F16 off also the F32
// products).  MAYA_GLM_PREFILL_ATTN=wmma2|f16q|f32 forces an attention path; unset, gfx12 (RDNA4) and gfx1151
// (Strix Halo) default to wmma2, other gfx11 to f16q; =mfma opts a CDNA3/4 card (gfx942 / gfx950) into the MFMA
// wmma2 twin (off by default there: the F32 kernel).  A GPU without WMMA (RDNA 2, gfx1030) has neither WMMA path:
// it takes the F32 kernel whatever is asked.
__global__ void pack_heads_f16(const float* __restrict__ src, uint16_t* __restrict__ dst, int T, int H, int K) {
    const int64_t n = (int64_t) T * H * K;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int k = (int) (i % K);
        const int64_t r = i / K;
        const int t = (int) (r % T), h = (int) (r / T);
        dst[i] = __half_as_ushort(__float2half(src[((int64_t) t * H + h) * K + k]));
    }
}
__global__ void bf16_to_f16(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = __half_as_ushort(__float2half(__uint_as_float((uint32_t) src[i] << 16)));
}
bool env_on(const char* name) {
    const char* v = getenv(name);
    return !(v && v[0] == '0');
}
bool mla_wmma_on() {
    static const bool on = env_on("MAYA_GLM_MLA_WMMA");
    return on;
}
bool mla_f16_on() {
    static const bool on = env_on("MAYA_GLM_MLA_F16") || mla_wmma_on();
    return on;
}
enum class MlaAttnPath { F32, F16Q, WMMA2 };
MlaAttnPath mla_attn_path() {
    if (!mla_wmma_on()) return MlaAttnPath::F32;   // MAYA_GLM_MLA_WMMA=0 keeps the F32 kernel as before
    static const char* mode = getenv("MAYA_GLM_PREFILL_ATTN");
    static const bool want_wmma2 = mode != nullptr && std::strcmp(mode, "wmma2") == 0;
    static const bool want_f16q = mode != nullptr && std::strcmp(mode, "f16q") == 0;
    static const bool want_mfma = mode != nullptr && std::strcmp(mode, "mfma") == 0;
    static const bool want_f32 = mode != nullptr && std::strcmp(mode, "f32") == 0;
    if (want_f32) return MlaAttnPath::F32;
    if (want_mfma && gb::mla_mfma_supported()) return MlaAttnPath::WMMA2;   // CDNA3/4 opt-in; mla_attn_wmma2 runs the MFMA twin
    if (!gb::mla_wmma2_supported()) return MlaAttnPath::F32;   // (no WMMA: f16q's rocWMMA neither)
    if (want_f16q) return MlaAttnPath::F16Q;
    if (want_wmma2) return MlaAttnPath::WMMA2;
    return gb::mla_wmma2_default() ? MlaAttnPath::WMMA2 : MlaAttnPath::F16Q;
}
#endif
#if !defined(MAYA_USE_HIP)
__device__ __forceinline__ uint16_t f32_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
__global__ void pack_heads_bf16_v4(const float* __restrict__ src, uint16_t* __restrict__ dst, int T, int H, int K) {
    const int t = blockIdx.x, h = blockIdx.y;
    const int k4_end = K >> 2;
    const float4* sp = reinterpret_cast<const float4*>(src + ((int64_t) t * H + h) * K);
    uint2* dp = reinterpret_cast<uint2*>(dst + ((int64_t) h * T + t) * K);
    for (int k4 = threadIdx.x; k4 < k4_end; k4 += blockDim.x) {
        const float4 v = sp[k4];
        const uint32_t lo = (uint32_t) f32_to_bf16_rn(v.x) | ((uint32_t) f32_to_bf16_rn(v.y) << 16);
        const uint32_t hi = (uint32_t) f32_to_bf16_rn(v.z) | ((uint32_t) f32_to_bf16_rn(v.w) << 16);
        dp[k4] = make_uint2(lo, hi);
    }
}
__global__ void pack_heads_bf16_scalar(const float* __restrict__ src, uint16_t* __restrict__ dst, int T, int H, int K) {
    const int64_t n = (int64_t) T * H * K;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int k = (int) (i % K);
        const int64_t r = i / K;
        const int t = (int) (r % T), h = (int) (r / T);
        dst[i] = f32_to_bf16_rn(src[((int64_t) t * H + h) * K + k]);
    }
}
inline void pack_heads_bf16(const float* src, uint16_t* dst, int T, int H, int K, cudaStream_t s) {
    if (T <= 0 || H <= 0 || K <= 0) return;
    if ((K & 3) == 0 && (((uintptr_t) src & 15u) == 0u) && (((uintptr_t) dst & 7u) == 0u)) {
        const int nt = std::min(128, std::max(32, (((K >> 2) + 31) / 32) * 32));
        pack_heads_bf16_v4<<<dim3((unsigned) T, (unsigned) H), nt, 0, s>>>(src, dst, T, H, K);
    } else {
        const int64_t n = (int64_t) T * H * K;
        const int nb = (int) std::min<int64_t>(2048, (n + 255) / 256);
        pack_heads_bf16_scalar<<<nb, 256, 0, s>>>(src, dst, T, H, K);
    }
}
__global__ void pack_heads_f16_v4(const float* __restrict__ src, uint16_t* __restrict__ dst, int T, int H, int K) {
    const int t = blockIdx.x, h = blockIdx.y;
    const int k4_end = K >> 2;
    const float4* sp = reinterpret_cast<const float4*>(src + ((int64_t) t * H + h) * K);
    __half2* dp2 = reinterpret_cast<__half2*>(dst + ((int64_t) h * T + t) * K);
    for (int k4 = threadIdx.x; k4 < k4_end; k4 += blockDim.x) {
        const float4 v = sp[k4];
        dp2[2 * k4] = __floats2half2_rn(v.x, v.y);
        dp2[2 * k4 + 1] = __floats2half2_rn(v.z, v.w);
    }
}
__global__ void pack_heads_f16_scalar(const float* __restrict__ src, uint16_t* __restrict__ dst, int T, int H, int K) {
    const int64_t n = (int64_t) T * H * K;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int k = (int) (i % K);
        const int64_t r = i / K;
        const int t = (int) (r % T), h = (int) (r / T);
        dst[i] = __half_as_ushort(__float2half_rn(src[((int64_t) t * H + h) * K + k]));
    }
}
inline void pack_heads_f16(const float* src, uint16_t* dst, int T, int H, int K, cudaStream_t s) {
    if (T <= 0 || H <= 0 || K <= 0) return;
    if ((K & 3) == 0 && (((uintptr_t) src & 15u) == 0u) && (((uintptr_t) dst & 7u) == 0u)) {
        const int nt = std::min(128, std::max(32, (((K >> 2) + 31) / 32) * 32));
        pack_heads_f16_v4<<<dim3((unsigned) T, (unsigned) H), nt, 0, s>>>(src, dst, T, H, K);
    } else {
        const int64_t n = (int64_t) T * H * K;
        const int nb = (int) std::min<int64_t>(2048, (n + 255) / 256);
        pack_heads_f16_scalar<<<nb, 256, 0, s>>>(src, dst, T, H, K);
    }
}
__global__ void f32_to_bf16_rows_v4(const float* __restrict__ src, int ldx, uint16_t* __restrict__ dst, int T, int K) {
    const int t = blockIdx.x;
    const int k4_end = K >> 2;
    const float4* sp = reinterpret_cast<const float4*>(src + (int64_t) t * ldx);
    uint2* dp = reinterpret_cast<uint2*>(dst + (int64_t) t * K);
    for (int k4 = threadIdx.x; k4 < k4_end; k4 += blockDim.x) {
        const float4 v = sp[k4];
        const uint32_t lo = (uint32_t) f32_to_bf16_rn(v.x) | ((uint32_t) f32_to_bf16_rn(v.y) << 16);
        const uint32_t hi = (uint32_t) f32_to_bf16_rn(v.z) | ((uint32_t) f32_to_bf16_rn(v.w) << 16);
        dp[k4] = make_uint2(lo, hi);
    }
}
__global__ void f32_to_bf16_rows_scalar(const float* __restrict__ src, int ldx, uint16_t* __restrict__ dst, int T, int K) {
    const int64_t n = (int64_t) T * K;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (i / K), k = (int) (i % K);
        dst[i] = f32_to_bf16_rn(src[(int64_t) t * ldx + k]);
    }
}
inline void f32_to_bf16_rows(const float* src, int ldx, uint16_t* dst, int T, int K, cudaStream_t s) {
    if (T <= 0 || K <= 0) return;
    if ((K & 3) == 0 && (ldx & 3) == 0 && (((uintptr_t) src & 15u) == 0u) && (((uintptr_t) dst & 7u) == 0u) &&
        T <= 65535) {
        const int nt = std::min(256, std::max(32, (((K >> 2) + 31) / 32) * 32));
        f32_to_bf16_rows_v4<<<(unsigned) T, nt, 0, s>>>(src, ldx, dst, T, K);
    } else {
        const int64_t n = (int64_t) T * K;
        const int nb = (int) std::min<int64_t>(2048, (n + 255) / 256);
        f32_to_bf16_rows_scalar<<<nb, 256, 0, s>>>(src, ldx, dst, T, K);
    }
}
inline bool prefill_bf16_tc_on() {
    static const bool on = [] {
        const char* v = getenv("MAYA_GLM_PREFILL_BF16_TC");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}
#endif
// The Volta grouped-WMMA MoE products (MAYA_PF_WMMA, the same switch as the Qwen prompt path): the FP16
// tensor-core grouped GEMM replaces MMQ's dp4a products for a layer whose gate/up and down are IQ formats the
// kernel decodes (its gate/up tile is 256 values wide, so E must split into whole 256-value chunks; its down
// kernels cover IQ4_NL / Q2_0 at any K % 128 and IQ3_S / IQ3_XXS / IQ2_S at any K % 256 - E = 4096 and
// n_ff = 2048 both do).  The products read FP16 activations, which the run_set's WMMA branch converts into the
// Xq / Hq buffers - FP16 is 2 bytes a value where the q8_1 layout reserves 1.125, so carve_moe sizes those two
// buffers for it (env_on alone: the carve runs at three call sites that must agree on one layout, so it cannot
// carry the per-device probe below).  The probe is per device, so a layer asks each time and the log line prints
// once per device.
bool wmma_env_on() {
    static const bool want = [] {
        const char* v = getenv("MAYA_PF_WMMA");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return want;
}
bool wmma_v100_enabled() {
    if (!maya::kernels::glm_v100::compiled()) return false;
    static const bool want = [] {
        const char* v = getenv("MAYA_PF_WMMA");
        return v == nullptr || std::atoi(v) != 0;
    }();
    return want;
}
bool v100_cur_wmma_on() {
    if (!wmma_v100_enabled()) return false;
    int dev = 0;
    return cudaGetDevice(&dev) == cudaSuccess && maya::kernels::glm_v100::gemm_iq_f16_grouped_supported(dev);
}
bool moe_wmma_on(int gu_type, int d_type, int E, int nff) {
#if defined(MAYA_USE_HIP)
    (void) gu_type; (void) d_type; (void) E; (void) nff;
    return false;
#else
    const bool env_on = wmma_env_on();
    const bool v100_on = wmma_v100_enabled();
    if (!env_on && !v100_on) return false;
    static thread_local int probed = -1;
    static thread_local bool ok = false;
    static thread_local bool ok_v100 = false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (dev != probed) {
        // Volta (sm_70) only, as the Qwen pack's path (prefill.cpp's wmma_buffers): Turing and newer run MMQ on the
        // int8 tensor cores, where the FP16 tiles are not measured
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        ok_v100 = v100_on && maya::kernels::glm_v100::gemm_iq_f16_grouped_supported(dev);
        ok = ok_v100 || (env_on && major == 7 && minor == 0 && maya::kernels::gemm_iq_f16_grouped_supported(dev));
        probed = dev;
        if (ok) std::fprintf(stderr, "glm prefill: Volta grouped-WMMA prompt experts on (CUDA%d%s)\n",
                             dev, ok_v100 ? ", v100-iq" : "");
    }
    if (!ok) return false;
    // the gate/up product's K is E (its tile is 256 values wide); the down product's K is n_ff, where the IQ4_NL and
    // Q2_0 kernels work on 32- and 64-value blocks (K % 128) and the IQ3_*/IQ2_S/IQ2_XXS half-superblock decoders on
    // 128-value halves of a 256-value superblock (K % 256)
    const bool gu_ok = ((ok_v100 && gu_type == 16) || gu_type == 18 || gu_type == 21 || gu_type == 22 || gu_type == 23) &&
                       E % 256 == 0;
    const bool dn_ok = (d_type == 20 || d_type == 42) ? nff % 128 == 0
                                                      : ((ok_v100 && d_type == 16) || d_type == 18 || d_type == 21 ||
                                                         d_type == 22) &&
                                                            nff % 256 == 0;
    return gu_ok && dn_ok;
#endif
}
// whether MMQ multiplies an expert matrix of this type here: an instance for it, and on a V100 its sm_70 code (B14.2)
bool expert_mmq(const Glm5Geometry& g, int t) { return mmq::supported(t) && glmpf::mmq_ok(g, t); }
// whether the HIP fused expert kernel takes the layer (run_set's first branch; it has its own type list)
bool experts_fused(const Glm5Geometry& g, int gu_type, int d_type) {
#if defined(MAYA_HIP_PREFILL_FUSED)
    return g.n_embd == 4096 && g.n_ff_exp == 2048 && maya::prefill::rdna4::supported(gu_type, d_type);
#else
    (void) g; (void) gu_type; (void) d_type;
    return false;
#endif
}
// an expert matrix MMQ cannot multiply (IQ1_M; on a V100 a type without sm_70 code) goes through the FP16 products -
// dequantized to FP16 (llama.cpp's convert.cu) and multiplied by cuBLAS - while the layer's other matrix stays on MMQ,
// instead of the whole prompt running token by token
bool expert_f16(const Glm5Geometry& g, int t) { return !expert_mmq(g, t) && mmq::to_f16_supported(t); }
// the FP16 products' activation rows a GEMM takes at once (the weight scratch grows by this many rows for them)
constexpr int kF16ExpertRows = 512;
struct DsaBufs {
    float *qr_raw, *qr, *kv_raw, *ik_raw, *ig_raw, *iw, *q, *iq, *score, *q_abs, *ctx, *attn;
    uint16_t *qr16, *attn16;
    int *cells, *n_sel;
    int score_ld;
};
static inline bool compact_dsa_on() {
    static const bool on = [] {
        const char* v = getenv("MAYA_GLM_COMPACT_DSA");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}
static inline bool no_outpc_on() {
    static const bool on = [] {
        const char* v = getenv("MAYA_GLM_NO_OUTPC");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}
static inline bool alias_mf_on() {
    static const bool on = [] {
        const char* v = getenv("MAYA_GLM_ALIAS_MF");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}
DsaBufs carve_dsa(Carve& c, size_t T, const Glm5Geometry& g, int max_pools, bool f16_qabs_vb = false) {
    if (g.arch == GlmArch::GlmDsa) { c.take<uint8_t>(glmpf::scratch_bytes(g, T, max_pools)); return DsaBufs{}; }   // glm-dsa B9.1
    DsaBufs b{};
    b.score_ld = std::max(1, max_pools);
    if (compact_dsa_on() && gb::mla_attn_f16q_mma64_ok(g.n_head, g.kv_lora)) {
        // Non-overlapping lifetime aliasing on Ampere mma64.
        // Carve q_abs and attn as FP16 ONLY when f16_qabs_vb is guaranteed (dsa_kb16 && dsa_vb16 active);
        // otherwise carve full FP32 so small/warm chunks (where w16 shrinks to base) never overflow into ctx/w16!
        b.cells = c.take<int>(T * (size_t) g.n_sel_max());
        b.n_sel = c.take<int>(T);
        b.q = c.take<float>(T * (size_t) g.n_head * g.qk_nope);
        if (f16_qabs_vb)
            b.q_abs = reinterpret_cast<float*>(c.take<uint16_t>(T * (size_t) g.n_head * g.kv_lora));
        else
            b.q_abs = c.take<float>(T * (size_t) g.n_head * g.kv_lora);
        Carve cA1 = c, cA2 = c, cA3 = c;
        b.score = cA1.take<float>(T * (size_t) b.score_ld);
        b.ctx = cA2.take<float>(T * (size_t) g.n_head * g.kv_lora);
        b.attn16 = cA3.take<uint16_t>(T * (size_t) g.n_head * g.v_head);
        c.off = std::max({cA1.off, cA2.off, cA3.off});
        Carve cB1 = c, cB2 = c;
        b.qr_raw = cB1.take<float>(T * g.q_lora);
        b.qr = cB1.take<float>(T * g.q_lora);
        b.qr16 = cB1.take<uint16_t>(T * g.q_lora);
        b.kv_raw = cB1.take<float>(T * g.kv_lora);
        b.ik_raw = cB1.take<float>(T * g.idx_key);
        b.ig_raw = cB1.take<float>(T * g.idx_key);
        b.iw = cB1.take<float>(T * g.idx_heads);
        b.iq = cB1.take<float>(T * (size_t) g.idx_heads * g.idx_key);
        if (f16_qabs_vb)
            b.attn = reinterpret_cast<float*>(cB2.take<uint16_t>(T * (size_t) g.n_head * std::max(g.qk_nope, g.v_head)));
        else
            b.attn = cB2.take<float>(T * (size_t) g.n_head * std::max(g.qk_nope, g.v_head));
        c.off = std::max(cB1.off, cB2.off);
        return b;
    }
    b.qr_raw = c.take<float>(T * g.q_lora);
    b.qr = c.take<float>(T * g.q_lora);
    b.qr16 = c.take<uint16_t>(T * g.q_lora);
    b.kv_raw = c.take<float>(T * g.kv_lora);
    b.ik_raw = c.take<float>(T * g.idx_key);
    b.ig_raw = c.take<float>(T * g.idx_key);
    b.iw = c.take<float>(T * g.idx_heads);
    b.q = c.take<float>(T * (size_t) g.n_head * g.qk_nope);
    b.iq = c.take<float>(T * (size_t) g.idx_heads * g.idx_key);
    b.cells = c.take<int>(T * (size_t) g.n_sel_max());
    b.n_sel = c.take<int>(T);
    b.score = c.take<float>(T * (size_t) b.score_ld);
    b.q_abs = c.take<float>(T * (size_t) g.n_head * g.kv_lora);
    b.ctx = c.take<float>(T * (size_t) g.n_head * g.kv_lora);
    b.attn = c.take<float>(T * (size_t) g.n_head * g.v_head);
    b.attn16 = c.take<uint16_t>(T * (size_t) g.n_head * g.v_head);
    return b;
}

struct DenseBufs {
    float *dg, *du;
    uint16_t* dh16;
};
DenseBufs carve_dense(Carve& c, size_t T, const Glm5Geometry& g) {
    DenseBufs b{};
    b.dg = c.take<float>(T * g.n_ff_dense);
    b.du = c.take<float>(T * g.n_ff_dense);
    b.dh16 = c.take<uint16_t>(T * g.n_ff_dense);
    return b;
}

// the MoE output rows a layer keeps on the device at once: a WINDOW (each expert set's rows are added into ffn as the
// window fills - moe_combine_add - instead of every routed row living until one combine at the end: 128 KB a token),
// and as many again for the CPU experts' uploaded rows.  At least T rows (one expert never has more than the chunk's
// tokens) and the light kernels' most; never more than the chunk routes.
// (MAYA_GLM_PREFILL_WINDOW=<rows> sets it, at least the floor; 0 = every routed row, the layout before the window)
int moe_window_rows(size_t T, const Glm5Geometry& g, bool exl3 = false) {
    const size_t all = T * (size_t) g.n_exp_used;
    const size_t floor = exl3 ? std::max(T, (size_t) 8192)
                              : (v100_cur_wmma_on() ? std::max(T, (size_t) 16384)
                                                    : std::max(T, (size_t) kLightMax * kLightRows));
    static const long long env = [] {
        const char* v = getenv("MAYA_GLM_PREFILL_WINDOW");
        return v ? std::atoll(v) : -1LL;
    }();
    if (env == 0) return (int) all;
    return (int) std::min(all, env > 0 ? std::max(exl3 ? T : floor, (size_t) env) : floor);
}

// the MoE runs on the WHOLE chunk (every expert's weights are read once per chunk); the shared expert in sub-batches
struct MoeBufs {
    float *logits, *rw, *OUTP, *OUTPc;
    float *sh_g, *sh_u;
    uint16_t* sh16;
    int *ids, *rank, *counts, *base, *row_tok, *pos, *bounds;
#if defined(MAYA_HIP_PREFILL_FUSED)
    int* tiles;
#endif
    uint8_t *Xq, *Hq;
};
MoeBufs carve_moe(Carve& c, size_t T, size_t sub, const Glm5Geometry& g, bool exl3 = false) {
    MoeBufs b{};
    const size_t rows = T * (size_t) g.n_exp_used;
    const size_t FF = (size_t) g.n_ff_exp * g.n_shared;
    b.logits = c.take<float>(T * g.n_expert);
    b.ids = c.take<int>(rows);
    b.rw = c.take<float>(rows);
    b.rank = c.take<int>(rows);
    b.pos = c.take<int>(rows);
    b.row_tok = c.take<int>(rows);
    b.counts = c.take<int>((size_t) g.n_expert);
    b.base = c.take<int>((size_t) g.n_expert);
    b.bounds = c.take<int>(8192);
    const size_t W = (size_t) moe_window_rows(T, g, exl3);
#if defined(MAYA_HIP_PREFILL_FUSED)
    const bool fused = g.n_embd == 4096 && g.n_ff_exp == 2048 &&
                       maya::prefill::rdna4::available();
    if (fused) b.tiles = c.take<int>(4 * ((W + 63) / 64 + g.n_expert));
#endif
    size_t x_bytes = exl3 ? 0 : mmq::q8_bytes((int64_t) W, g.n_embd);
    size_t h_bytes = exl3 ? 0 : mmq::q8_bytes((int64_t) W, g.n_ff_exp);
#if defined(MAYA_HIP_PREFILL_FUSED)
    if (!exl3 && fused) {
        x_bytes = std::max(x_bytes, maya::prefill::rdna4::act_bytes(T, g.n_embd));
        h_bytes = std::max(h_bytes, std::max(maya::prefill::rdna4::act_bytes(W, g.n_ff_exp),
                                             (size_t) W * (size_t) g.n_ff_exp * sizeof(uint16_t)));
    }
#endif
    if (!exl3 && (wmma_env_on() || v100_cur_wmma_on())) {
        x_bytes = std::max(x_bytes, (size_t) W * (size_t) g.n_embd * 2);
        h_bytes = std::max(h_bytes, (size_t) W * (size_t) g.n_ff_exp * 2);
    }
    b.Xq = x_bytes > 0 ? c.take<uint8_t>(x_bytes) : nullptr;
    b.Hq = h_bytes > 0 ? c.take<uint8_t>(h_bytes) : nullptr;
    // each set's gate/up rows live in its own OUTP rows until the down product, the swiglu over their gate halves
    b.OUTP = c.take<float>(W * g.n_embd);
    b.OUTPc = no_outpc_on() ? nullptr : c.take<float>(W * g.n_embd);
    const size_t ts = std::min(T, sub);   // the shared expert's sub-batch
    b.sh_g = c.take<float>(ts * FF);
    b.sh_u = c.take<float>(ts * FF);
    b.sh16 = c.take<uint16_t>(ts * FF);
    return b;
}

// the shared expert's sub-batch: each one dequantizes its three matrices to FP16 again, so on CUDA it runs in larger
// ones than the mixers; MAYA_GLM_PREFILL_SH_SUB overrides, sub_env sets it
int shexp_sub(int sub_env) {
    if (sub_env > 0) return sub_env;
    static const int v = [] {
        const char* e = getenv("MAYA_GLM_PREFILL_SH_SUB");
        return e ? std::clamp(std::atoi(e), 16, 8192) : kShSub;
    }();
    return v;
}

// the mixers' and the dense FFN's sub-batch for chunks of T tokens: kSub, doubled (up to 4096) while their buffers
// stay within what the chunk's MoE buffers take of the union anyway - no extra memory, fewer and larger GEMMs, and
// each projection dequantized to FP16 once a sub-batch instead of once every 256 tokens (a 14.8K chunk: 58 -> 4).
// sub_env (MAYA_GLM_PREFILL_SUB, 16-8192) sets every sub-batch instead.
int mixer_sub(size_t T, const Glm5Geometry& g, bool kda, bool dsa, bool dense, bool moe, int max_pools, int sub_env, bool exl3 = false) {
    if (sub_env > 0) return sub_env;
    if (dsa && g.arch == GlmArch::GlmDsa) return (int) std::min<size_t>(T, glmpf::kSubBatch);   // glm-dsa B9.1
    size_t room = 0;
    if (moe) { Carve m; carve_moe(m, T, kSub, g, exl3); room = m.off; }
    int ts = kSub;
    for (int t2 = 2 * kSub; t2 <= 4096 && (size_t) t2 <= T; t2 *= 2) {
        size_t need = 0;
        if (kda) { Carve k; carve_kda(k, (size_t) t2, g); need = std::max(need, k.off); }
        if (dsa) { Carve d; carve_dsa(d, (size_t) t2, g, max_pools); need = std::max(need, d.off); }
        if (dense) { Carve d; carve_dense(d, (size_t) t2, g); need = std::max(need, d.off); }
        if (need > room) break;
        ts = t2;
    }
    return ts;
}

void blas_ck(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS)
        std::fprintf(stderr, "glm prefill: %s: cuBLAS status %d (cuda: %s)\n", what, (int) st,
                     cudaGetErrorString(cudaGetLastError()));
}

// EXL3 experts (MMQ does not read their trellis), each by its row count: a lightly routed one through the tensor-core
// kernels (sm_80+, and sm_7x's wmma ones - exl3::prompt_tc; they decode the trellis once a 32-row block - cheaper than reconstructing 50 MB of FP16 for a few
// rows), the rest reconstructed to FP16 and multiplied by cuBLAS (the decode once, the GEMM at the tensor cores' FP16
// rate).  Both write the window's OUTP rows; w16 is their scratch.  The lane is one GPU's: the working part's prompt
// path, and the waiting part computing its share of that part's experts (MAYA_GLM_PREFILL_CALC).
struct X3Lane {
    cudaStream_t s = nullptr;
    cublasHandle_t blas = nullptr;
    uint16_t* w16 = nullptr;          // the weight scratch, w16_elems FP16 values
    int64_t w16_elems = 0;
    const float* x = nullptr;         // the chunk's FFN inputs (n_embd floats a token)
    const uint16_t* x16 = nullptr;    // optional FP16 FFN inputs (2x less MoE gather BW)
    const int* row_tok = nullptr;     // sorted row -> its token
    float* OUTP = nullptr;            // the output window, W rows
    int W = 0;
    std::function<int(int, int)> place;   // sorted rows [a, a + n) -> the window row of a (it adds what it holds first)
    const maya::kernels::exl3::ExpertLayout* lay = nullptr;
    int E = 0, nff = 0;
    float limit = 0.0f;               // the experts' swiglu clamp
    int T = 0;                        // the chunk's tokens (MAYA_GLM_EXL3_MMA_ROWS_SHORT; 0: unknown)
};
// experts [i0, i1) of a set through the tensor-core kernels, in parts whose rows fit the window and w16's h
void x3_run_mma(const X3Lane& L, const uint8_t* wbase, size_t stride, const int* d_bounds, const int* hb, int r0, int i0,
                int i1) {
    namespace x3 = maya::kernels::exl3;
    const int E = L.E, nff = L.nff;
    static const bool pre_rot_gu = [] {
        const char* v = getenv("MAYA_EXL3_TC_PREROT_GU");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const bool use_prerot_gu = pre_rot_gu && (L.lay->k2[0] == L.lay->k2[1]) && (L.w16_elems >= (int64_t) (nff + 2 * E) * 64);
    const int64_t per_row_elems = use_prerot_gu ? (int64_t) (nff + 2 * E) : (int64_t) nff;
    const int cap = std::min(L.W, (int) std::max<int64_t>(1, L.w16_elems / per_row_elems));
    while (i0 < i1) {
        int j = i0 + 1;
        while (j < i1 && hb[j + 1] - hb[i0] <= cap) ++j;
        const int a = hb[i0], nrows = hb[j] - a;
        int max_rows = 0;
        for (int i = i0; i < j; ++i) max_rows = std::max(max_rows, hb[i + 1] - hb[i]);
        if (nrows > 0) {
            x3::SetArgs sa;
            sa.wbase = wbase + (size_t) i0 * stride;
            sa.stride = stride;
            sa.lay = *L.lay;
            sa.n_exp = j - i0;
            sa.bounds = d_bounds + i0;
            sa.h_bounds = hb + i0;
            sa.row0 = a;
            sa.max_rows = max_rows;
            sa.n_embd = E;
            sa.n_ff = nff;
            sa.limit = L.limit;
            static const bool pre_rot_down = [] {
                const char* v = getenv("MAYA_EXL3_TC_PREROT_DOWN");
                return v == nullptr || std::atoi(v) != 0;
            }();
            sa.pre_rot_down = pre_rot_down && (L.lay->k2[0] == L.lay->k2[1]);
            if (use_prerot_gu && (int64_t) nrows * (nff + 2 * E) <= L.w16_elems) {
                sa.gu_x0 = L.w16 + (size_t) nrows * nff;
                sa.gu_x1 = sa.gu_x0 + (size_t) nrows * E;
            }
            sa.x16 = L.x16;
            const int o = L.place(r0 + a, nrows);
            x3::set_gate_up(sa, L.x, E, L.row_tok + r0 + a, L.w16, nff, L.s);
            sa.gu_x0 = nullptr;
            sa.gu_x1 = nullptr;
            x3::set_down(sa, L.w16, nff, L.OUTP + (size_t) o * E, E, L.s);
        }
        i0 = j;
    }
}
// one expert through reconstruct + cuBLAS.  By default the expert's rows are rotated instead of its weights
// (x W = H(H(x * suh) W') * svh): the decoded W' alone goes to FP16 - a plain decode, not two 128-point
// transforms of every weight - and the inputs and outputs of its few hundred rows take the rotations, as in
// decode.  MAYA_GLM_EXL3_ROT=0: the weights rotated (reconstruct_rows), as before
void x3_run_blas(const X3Lane& L, const uint8_t* blob, int a, int nrows, int r0) {
    namespace x3 = maya::kernels::exl3;
    static const bool rot_rows = [] {
        const char* v = getenv("MAYA_GLM_EXL3_ROT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    const float one = 1.0f, zero = 0.0f;
    const int E = L.E, nff = L.nff;
    const cudaStream_t s = L.s;
    const int64_t wgu = (int64_t) 2 * nff * E, wdn = (int64_t) E * nff;
    const int gu_rows = (int) std::max<int64_t>(1, (L.w16_elems - wgu) / (rot_rows ? 2 * E : E));
    const int dn_rows = (int) std::max<int64_t>(1, (L.w16_elems - wdn) / nff);
    const auto mat = [&](int r) {
        x3::Mat m;
        m.trellis = (const uint32_t*) (blob + L.lay->trellis[r]);
        m.suh = (const uint16_t*) (blob + L.lay->suh[r]);
        m.svh = (const uint16_t*) (blob + L.lay->svh[r]);
        m.k = r < 2 ? E : nff;
        m.n = r < 2 ? nff : E;
        m.k2 = L.lay->k2[r];
        m.cb = L.lay->cb;
        return m;
    };
    const int o = L.place(r0 + a, nrows);
    float* GU = L.OUTP + (size_t) o * E;   // 2 * n_ff == n_embd: the expert's own OUTP rows hold its gate/up
    if (rot_rows) {
        static const bool blas_f16_acc = [] {
            const char* v = getenv("MAYA_GLM_EXL3_BLAS_F16_ACC");
            return v != nullptr && std::atoi(v) != 0;
        }();
        const bool use_f16 = blas_f16_acc && (2 * nff <= E) && ((int64_t) nrows * (nff + E) <= L.w16_elems - wdn);
        for (int r = 0; r < 2; ++r) x3::reconstruct_inner_rows(mat(r), L.w16 + (size_t) r * nff * E, s);
        uint16_t* X16 = L.w16 + wgu;
        if (use_f16) {
            const __half h_one = __float2half(1.0f), h_zero = __float2half(0.0f);
            uint16_t* GU16 = (uint16_t*) GU;
            const int ldgu = 2 * nff;
            for (int c0 = 0; c0 < nrows; c0 += gu_rows) {
                const int n = std::min(gu_rows, nrows - c0);
                uint16_t* X0 = X16;
                uint16_t* X1 = X16 + (size_t) gu_rows * E;
                x3::rows_rot_f16_pair(L.x, E, L.row_tok + r0 + a + c0, n, E, mat(0).suh, mat(1).suh, X0, X1, s);
                for (int r = 0; r < 2; ++r) {
                    uint16_t* Xr = r == 0 ? X0 : X1;
                    blas_ck(cublasGemmEx(L.blas, CUBLAS_OP_T, CUBLAS_OP_N, nff, n, E, &h_one,
                                         L.w16 + (size_t) r * nff * E, CUDA_R_16F, E, Xr, CUDA_R_16F, E, &h_zero,
                                         GU16 + (size_t) c0 * ldgu + (size_t) r * nff, CUDA_R_16F, ldgu,
                                         CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                            "gemm exl3 gate/up f16");
                }
            }
            x3::reconstruct_inner_rows(mat(2), L.w16, s);
            uint16_t* H16 = L.w16 + wdn;
            uint16_t* Y16 = H16 + (size_t) nrows * nff;
            x3::rows_rot_swiglu_rot_f16_from_f16(GU16, ldgu, nrows, nff, mat(0).svh, mat(1).svh, mat(2).suh, L.limit,
                                                 H16, s);
            blas_ck(cublasGemmEx(L.blas, CUBLAS_OP_T, CUBLAS_OP_N, E, nrows, nff, &h_one, L.w16, CUDA_R_16F, nff,
                                 H16, CUDA_R_16F, nff, &h_zero, Y16, CUDA_R_16F, E,
                                 CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                    "gemm exl3 down f16");
            x3::rows_rot_out_f16_to_f32(Y16, E, GU, E, nrows, E, mat(2).svh, s);
            return;
        }
        for (int c0 = 0; c0 < nrows; c0 += gu_rows) {
            const int n = std::min(gu_rows, nrows - c0);
            uint16_t* X0 = X16;
            uint16_t* X1 = X16 + (size_t) gu_rows * E;
            x3::rows_rot_f16_pair(L.x, E, L.row_tok + r0 + a + c0, n, E, mat(0).suh, mat(1).suh, X0, X1, s);
            for (int r = 0; r < 2; ++r) {
                uint16_t* Xr = r == 0 ? X0 : X1;
                blas_ck(cublasGemmEx(L.blas, CUBLAS_OP_T, CUBLAS_OP_N, nff, n, E, &one,
                                     L.w16 + (size_t) r * nff * E, CUDA_R_16F, E, Xr, CUDA_R_16F, E, &zero,
                                     GU + (size_t) c0 * E + (size_t) r * nff, CUDA_R_32F, E,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                        "gemm exl3 gate/up");
            }
        }
        x3::reconstruct_inner_rows(mat(2), L.w16, s);
        uint16_t* H16 = L.w16 + wdn;
        for (int c0 = 0; c0 < nrows; c0 += dn_rows) {
            const int n = std::min(dn_rows, nrows - c0);
            x3::rows_rot_swiglu_rot_f16(GU + (size_t) c0 * E, E, n, nff, mat(0).svh, mat(1).svh, mat(2).suh, L.limit,
                                        H16, s);
            blas_ck(cublasGemmEx(L.blas, CUBLAS_OP_T, CUBLAS_OP_N, E, n, nff, &one, L.w16, CUDA_R_16F, nff,
                                 H16, CUDA_R_16F, nff, &zero, GU + (size_t) c0 * E, CUDA_R_32F, E,
                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                    "gemm exl3 down");
        }
        x3::rows_rot_out(GU, E, nrows, E, mat(2).svh, s);
        return;
    }
    x3::reconstruct_rows(mat(0), L.w16, false, s);
    x3::reconstruct_rows(mat(1), L.w16 + (size_t) nff * E, false, s);
    uint16_t* X16 = L.w16 + wgu;
    for (int c0 = 0; c0 < nrows; c0 += gu_rows) {
        const int n = std::min(gu_rows, nrows - c0);
        x3::rows_f16(L.x, E, L.row_tok + r0 + a + c0, n, E, X16, s);
        blas_ck(cublasGemmEx(L.blas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * nff, n, E, &one, L.w16, CUDA_R_16F, E,
                             X16, CUDA_R_16F, E, &zero, GU + (size_t) c0 * E, CUDA_R_32F, E, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "gemm exl3 gate/up");
    }
    gb::swiglu_rows(GU, GU, nrows, nff, L.limit, s, 2 * nff);
    x3::reconstruct_rows(mat(2), L.w16, false, s);
    uint16_t* H16 = L.w16 + wdn;
    for (int c0 = 0; c0 < nrows; c0 += dn_rows) {
        const int n = std::min(dn_rows, nrows - c0);
        x3::rows_f16(GU + (size_t) c0 * E, E, nullptr, n, nff, H16, s);
        blas_ck(cublasGemmEx(L.blas, CUBLAS_OP_T, CUBLAS_OP_N, E, n, nff, &one, L.w16, CUDA_R_16F, nff, H16,
                             CUDA_R_16F, nff, &zero, GU + (size_t) c0 * E, CUDA_R_32F, E, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                "gemm exl3 down");
    }
}
// one set's experts in set order (the window takes the rows in order): runs of light experts to the tensor cores, the
// rest alone.  MAYA_GLM_EXL3_MMA_ROWS=<rows>: the largest expert the tensor-core kernels take (0: none);
// MAYA_GLM_EXL3_MMA_ROWS_SHORT=<rows>[,<max chunk tokens>]: that in a chunk of up to <max chunk tokens> (4096)
// tokens instead (maya/core/exl3_mma_rows.hpp)
void x3_run_set(const X3Lane& L, const uint8_t* wbase, int n_exp, size_t stride, const int* d_bounds, const int* hb,
                int r0) {
    static const int mma_base = [] {
        const char* v = getenv("MAYA_GLM_EXL3_MMA_ROWS");
        return v ? std::max(0, std::atoi(v)) : 1024;
    }();
    static const maya::core::MmaRowsShort mma_short = [] {
        const maya::core::MmaRowsShort r =
            maya::core::mma_rows_short_parse(getenv("MAYA_GLM_EXL3_MMA_ROWS_SHORT"));
        if (r.rows > 0)
            std::fprintf(stderr, "glm prefill: EXL3 experts with up to %d rows through the tensor-core kernels in chunks "
                                 "of up to %d tokens (MAYA_GLM_EXL3_MMA_ROWS_SHORT), %d in longer ones\n",
                         r.rows, r.max_tokens, mma_base);
        return r;
    }();
    const int mma_rows = maya::core::mma_rows_for(L.T, mma_base, mma_short);
    const bool use_mma = mma_rows > 0 && maya::kernels::exl3::prompt_tc();
    for (int i = 0; i < n_exp;) {
        const int rows = hb[i + 1] - hb[i];
        if (use_mma && rows <= mma_rows) {
            int j = i + 1;
            while (j < n_exp && hb[j + 1] - hb[j] <= mma_rows) ++j;
            x3_run_mma(L, wbase, stride, d_bounds, hb, r0, i, j);
            i = j;
        } else {
            if (rows > 0) x3_run_blas(L, wbase + (size_t) i * stride, hb[i], rows, r0);
            ++i;
        }
    }
}

// y[i] += a[i] (the waiting part's weighted sum into the working part's ffn rows)
__global__ void add_f32_kernel(float* __restrict__ y, const float* __restrict__ a, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] += a[i];
}
__global__ void copy_f16_to_f32_rows_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst,
                                              int N, int ldy, int Tn) {
    const int64_t total = (int64_t) Tn * N;
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < total; i += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (i / N);
        const int c = (int) (i - (int64_t) t * N);
        dst[(int64_t) t * ldy + c] = __half2float(__ushort_as_half(src[i]));
    }
}
__global__ void add_f16_to_f32_kernel(float* __restrict__ y, const uint16_t* __restrict__ a, int64_t n) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] += __half2float(__ushort_as_half(a[i]));
}
__global__ void swiglu_f32_inplace_kernel(float* __restrict__ gate, const float* __restrict__ up, int64_t n, float limit) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = fminf(gate[i], limit);
    const float u = fminf(fmaxf(up[i], -limit), limit);
    gate[i] = (g / (1.0f + expf(-g))) * u;
}
__global__ void dsa_aux_split_kernel(const uint16_t* __restrict__ aux, float* __restrict__ ik,
                                     float* __restrict__ ig, float* __restrict__ iw,
                                     int tn, int idx_key, int idx_heads, float prescale) {
    const int aux_n = 2 * idx_key + idx_heads;
    const int64_t total = (int64_t) tn * aux_n;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (idx / aux_n);
        const int c = (int) (idx - (int64_t) t * aux_n);
        const float v = __half2float(__ushort_as_half(aux[idx]));
        if (c < idx_key) {
            ik[(size_t) t * idx_key + c] = v;
        } else if (c < 2 * idx_key) {
            ig[(size_t) t * idx_key + (c - idx_key)] = v;
        } else {
            iw[(size_t) t * idx_heads + (c - 2 * idx_key)] = v * prescale;
        }
    }
}
__global__ void kda_aux_split_f16_kernel(const uint16_t* __restrict__ aux, uint16_t* __restrict__ fa16,
                                         uint16_t* __restrict__ ga16, float* __restrict__ beta,
                                         int tn, int HD, int n_head) {
    const int aux_n = 2 * HD + n_head;
    const int64_t total = (int64_t) tn * aux_n;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (int64_t) gridDim.x * blockDim.x) {
        const int t = (int) (idx / aux_n);
        const int c = (int) (idx - (int64_t) t * aux_n);
        const uint16_t v = aux[idx];
        if (c < HD) {
            fa16[(size_t) t * HD + c] = v;
        } else if (c < 2 * HD) {
            ga16[(size_t) t * HD + (c - HD)] = v;
        } else {
            beta[(size_t) t * n_head + (c - 2 * HD)] = __half2float(__ushort_as_half(v));
        }
    }
}
// Fused split_qkv + depthwise conv + SiLU directly from packed [cur, 3*DI] FP16 -> B.conv[0..2] FP32.
// Eliminates B.proj[0..2] 48MB FP32 write + 48MB FP32 read per 512-token KDA sub-batch.
constexpr int kQkvConvRun = 16;
template <int HIST, bool NormQK>
__global__ void __launch_bounds__(128) kda_conv_qkv16_kernel(
    const uint16_t* __restrict__ qkv16, const float* __restrict__ w0, const float* __restrict__ w1,
    const float* __restrict__ w2, const float* __restrict__ conv_state,
    float* __restrict__ o0, float* __restrict__ o1, float* __restrict__ o2, int cur, int DI) {
    const int h = (int) blockIdx.x;
    const int lane_h = (int) threadIdx.x;
    const int c = h * 128 + lane_h;
    if (c >= DI) return;
    const int role = (int) blockIdx.z;
    const int t0 = (int) blockIdx.y * kQkvConvRun;
    const int t1 = min(cur, t0 + kQkvConvRun);
    const size_t stride = (size_t) (3 * DI);
    const size_t roff = (size_t) role * DI + c;
    const float* st = conv_state + (size_t) role * DI * HIST + (size_t) HIST * c;
    const float* wc = (role == 0 ? w0 : (role == 1 ? w1 : w2)) + (size_t) (HIST + 1) * c;
    float wr[HIST + 1], win[HIST > 0 ? HIST : 1];
#pragma unroll
    for (int j = 0; j <= HIST; ++j) wr[j] = wc[j];
#pragma unroll
    for (int j = 0; j < HIST; ++j) {
        const int tt = t0 - HIST + j;
        win[j] = tt >= 0 ? __half2float(__ushort_as_half(qkv16[(size_t) tt * stride + roff])) : st[HIST + tt];
    }
    __shared__ float sw[4];
    const int warp = lane_h >> 5, lane = lane_h & 31;
    float* o = (role == 0 ? o0 : (role == 1 ? o1 : o2));
    for (int t = t0; t < t1; ++t) {
        const float cv = __half2float(__ushort_as_half(qkv16[(size_t) t * stride + roff]));
        float acc = 0.0f;
#pragma unroll
        for (int tap = 0; tap < HIST; ++tap) acc += wr[tap] * win[tap];
        acc += wr[HIST] * cv;
        float y = acc / (1.0f + __expf(-acc));
        if constexpr (NormQK) {
            if (role < 2) {
                float ss = y * y;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
                if (lane == 0) sw[warp] = ss;
                __syncthreads();
                const float tot = sw[0] + sw[1] + sw[2] + sw[3];
                y *= rsqrtf(tot + 1e-6f);
                __syncthreads();
            }
        }
        o[(size_t) t * DI + c] = y;
#pragma unroll
        for (int j = 0; j + 1 < HIST; ++j) win[j] = win[j + 1];
        if (HIST > 0) win[HIST > 0 ? HIST - 1 : 0] = cv;
    }
}
__global__ void kda_conv_state_qkv16_kernel(const uint16_t* __restrict__ qkv16, float* __restrict__ conv_state,
                                            int cur, int DI, int dconv) {
    const int i = (int) blockIdx.x * blockDim.x + (int) threadIdx.x;
    if (i >= 3 * DI) return;
    const int role = i / DI, c = i - role * DI;
    const int hist = dconv - 1;
    const size_t stride = (size_t) (3 * DI);
    const size_t roff = (size_t) role * DI + c;
    float* st = conv_state + (size_t) role * DI * hist + (size_t) hist * c;
    float old[8];
    for (int j = 0; j < hist && j < 8; ++j) old[j] = st[j];
    for (int j = 0; j < hist && j < 8; ++j) {
        const int tt = cur - hist + j;
        st[j] = tt >= 0 ? __half2float(__ushort_as_half(qkv16[(size_t) tt * stride + roff])) : old[hist + tt];
    }
}
__global__ void swiglu_interleaved_f16_clamped_kernel(const uint16_t* __restrict__ gu16, uint16_t* __restrict__ out16,
                                                      int FF, int cur, float limit) {
    const int64_t total = (int64_t) cur * FF;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t) gridDim.x * blockDim.x) {
        const int r = (int) (i / FF);
        const int c = (int) (i - (int64_t) r * FF);
        const int64_t base = (int64_t) r * (2 * FF);
        const float g = fminf(__half2float(__ushort_as_half(gu16[base + c])), limit);
        const float u = fminf(fmaxf(__half2float(__ushort_as_half(gu16[base + FF + c])), -limit), limit);
        out16[i] = __half_as_ushort(__float2half_rn((g / (1.0f + expf(-g))) * u));
    }
}


}  // namespace

// The prompt path's EXL3 lane for a caller outside it - the linked helper's prompt products (remote_experts.cpp's
// pf_run_x3): a BLAS handle on the caller's stream, and one expert's rows through x3_run_blas (the weights decoded
// once, the GEMMs in FP16): out[r] = the expert over x[row_tok[r]] for r < nrows (rows of E floats; out's rows hold
// gate/up meanwhile).  w16: FP16 scratch of w16_elems values, at least 2 * nff * E and room for the rows' inputs.
namespace glmpf {
void* x3_blas_open(cudaStream_t s) {
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) return nullptr;
    cublasSetStream(h, s);
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    return (void*) h;
}
void x3_blas_close(void* blas) {
    if (blas != nullptr) cublasDestroy((cublasHandle_t) blas);
}
void x3_expert_rows(void* blas, cudaStream_t s, uint16_t* w16, int64_t w16_elems, const uint8_t* blob,
                    const maya::kernels::exl3::ExpertLayout& lay, int E, int nff, float limit, const float* x,
                    const int* row_tok, int nrows, float* out) {
    X3Lane L;
    L.s = s;
    L.blas = (cublasHandle_t) blas;
    L.w16 = w16;
    L.w16_elems = w16_elems;
    L.x = x;
    L.row_tok = row_tok;
    L.OUTP = out;
    L.W = nrows;
    L.place = [](int, int) { return 0; };
    L.lay = &lay;
    L.E = E;
    L.nff = nff;
    L.limit = limit;
    x3_run_blas(L, blob, 0, nrows, 0);
}
}  // namespace glmpf

struct Glm5Model::PrefillState {
    int T = 0;                       // tokens per chunk
    // --prefill: the chunk and its prestage slots for a lend cap (% of the pool's slots), the cap it was sized with,
    // whether the measured pinned share may still lower it (prefill_settle), and how it reads in the log
    std::function<PrefillPoolFit(int64_t)> choose;
    int measured_per = -1;           // the final pool's slots/layer once the first choice needed resizing
    int64_t lend_pct = 90;
    bool lend_pct_fixed = false;
    std::string mode;
    int sub_env = 0;                 // MAYA_GLM_PREFILL_SUB: every sub-batch (0: mixer_sub, the shared expert kSub)
    int sh_sub() const { return shexp_sub(sub_env); }   // the shared expert's sub-batch
    int max_pools = 0;
    int cur_pools = 0;
    cublasHandle_t blas = nullptr;
    void* ws = nullptr;
#if defined(MAYA_USE_HIP)
    std::unique_ptr<maya::prefill::Gemm> lt;   // hipBLASLt with a tuning table (MAYA_HIPBLASLT_TUNING)
    bool lt_tried = false;
#endif
    std::unique_ptr<mmq::Context> mq;
    uint8_t* arena = nullptr;
    // every device buffer lives in the pool's lendable tail (prefill_bind): valid only while lent
    size_t borrow_bytes = 0, ws_bytes = 0, gbuf_bytes = 0;
    bool lent = false;
    bool has_kda = false, has_dsa = false, has_dense = false, has_moe = false;
    uint8_t* region = nullptr;       // the pool's lendable tail
    size_t region_bytes = 0;
    int T_bound = 0;                 // the chunk the pointers are carved for (<= T)
    int sub = kSub;                  // ... and its mixer sub-batch (mixer_sub)
    int sub_kda = kSub;              // Volta: independent KDA sub-batch within S->uni
    int sub_dense = kSub;            // Volta: independent dense-FFN sub-batch within S->uni
    size_t need = 0;                 // ... and the bytes of the region that layout uses
    uint64_t dropped = 0;            // experts the lending evicted from VRAM (cumulative)
    uint64_t moved = 0;              // ... of which a lent slot's expert took a colder one's slot instead
    // per chunk, across layers
    float *R = nullptr, *x = nullptr, *mixer = nullptr, *ffn = nullptr;
    float *pre = nullptr, *post = nullptr, *comb = nullptr, *ss = nullptr, *mix = nullptr;
    uint16_t* x16 = nullptr;
    int* iota = nullptr;
    // KV streaming: one layer's latent cache in position order, staged from its host copy - what the prompt attention
    // reads (a chunk's selections can name any position, so the slots' window does not hold them).  The copy runs on
    // kv_ss once the attention before has read the stage (kv_free), while the layers in between compute; the layer it
    // is for waits on kv_ready (kv_next: that layer, -1 none).  MAYA_GLM_KV_PREFETCH=0: on the compute stream.
    uint8_t* kv_stage = nullptr;
    int64_t kv_stage_rows = 0;   // L1-6: positions the stage holds (glm-dsa: the latent's rows, then k_pe's)
    cudaStream_t kv_ss = nullptr;
    cudaEvent_t kv_ready = nullptr, kv_free = nullptr;
    int kv_next = -1;
    uint8_t* uni = nullptr;          // the per-layer region (KDA | DSA | dense | MoE)
    size_t uni_bytes = 0;
    cudaEvent_t ev_route = nullptr;
    uint8_t* dsa_keep = nullptr;     // glm-dsa B9.3: glm-dsa selection rows kept across the chunk's layers
    // weight scratch
    uint16_t* w16 = nullptr;
    int64_t w16_elems = 0;
    int64_t w16_base_elems = 0;
    int64_t w16_max_elems = 0;
    int64_t w16_mmq_elems = 0;   // its size before the FP16 expert products' room (the Volta FP16 rule's test)
    float* w32 = nullptr;
    int64_t w32_elems = 0;
    // non-resident experts: a ring of NG staging groups of GE slots each (the layer's slot stride apart)
    static constexpr int NG = 2, GE = 4;
    uint8_t* gbuf = nullptr;
    size_t gstride = 0;
    // pinned: the disk reads' landing ring, nland slots of gstride - deep enough that the reader runs a layer's disk
    // experts ahead of the groups that use them (12 slots kept the reader and the GPU waiting on each other: a 16k
    // prompt on Mercury read the NVMe at ~0.7 of its ~2.9 GB/s); MAYA_GLM_PREFILL_LAND=<slots>, at least NG * GE
    uint8_t* gpin = nullptr;
    int nland = NG * GE;
    cudaEvent_t ev_ready[NG] = {}, ev_free[NG] = {};
    // DUAL-LINK PROMPT (MAYA_GLM_DUAL_PREFILL=1, a two-GPU split whose halves run one after the other): the idle
    // other GPU stages every second expert of a group - host -> its own (idle) gbuf over ITS PCIe link, then peer to
    // peer into this gbuf over NVLink - so a group arrives through both links.  help: that GPU while this half runs
    // (prefill_run sets it), ev_hready: its copies of group b landed (events on its device)
    Glm5Model* help = nullptr;
    int help_dev = -1;
    cudaEvent_t ev_hready[NG] = {};
    uint64_t staged_help = 0;
    cudaEvent_t ev_hidle = nullptr;   // (on this GPU) its compute stream's queued work, before it helps the other
    // THE WAITING PART COMPUTES (MAYA_GLM_PREFILL_CALC=1, Glm5Model::calc_prefill_ready: two parts whose halves run
    // one after the other, no peer access): while this half runs a MoE layer of EXL3 experts, the other GPU (calc)
    // computes a share of its RAM-tier experts - their weights over ITS PCIe link from this part's pinned RAM tier, the
    // chunk's x and routes over the host to it, the weighted sum of its rows back over the host - so both links
    // stream.  calc: that part while this half runs (prefill_run sets it).  calc_share: the RAM-tier experts left after
    // the CPU's share that it takes, learned per layer from both lanes' times (MAYA_GLM_PREFILL_CALC_SHARE fixes it)
    Glm5Model* calc = nullptr;
    double calc_share = 0.5;
    bool calc_fixed = false;
    int sms = 0;                     // this GPU's multiprocessors (the slower GPU of the two takes the lighter experts)
    // ... as the WORKING part (pinned portable host memory, events on this GPU): the routes (mapped - a kernel writes
    // them), the other part's sum; x down (x_h, made portable), the sum up, this lane's last staged copy (timed)
    int* cid_h = nullptr;
    float* crw_h = nullptr;
    float* cpart_h = nullptr;
    size_t c_n = 0;                  // tokens those hold
    cudaEvent_t ev_xh = nullptr, ev_cpart = nullptr, ev_ca0 = nullptr, ev_a1 = nullptr;
    // the last helped layer's lane times are still to be read (the balance): its layer, chunk, and the bytes this
    // GPU's link staged
    bool calc_measure = false;
    int calc_il = -1, calc_T = 0;
    double calc_bytes_a = 0.0;
    uint64_t calc_experts = 0, calc_rows = 0;   // stats: experts and rows the other part computed
    // ... as the CALCULATING part: its buffers for the working part's layers, carved from this part's prompt carve
    // (idle until its own half - calc_carve), its plan (base, bounds: pinned portable), and events on this GPU: x and
    // the plan landed, a ring group landed / read, the sum's pieces down (timed: the lane's end), the lane's start
    static constexpr int kCalcPieces = 4;
    struct CalcBufs {
        float *x = nullptr, *part = nullptr, *rw = nullptr, *win = nullptr;
        int *ids = nullptr, *rank = nullptr, *pos = nullptr, *row_tok = nullptr, *counts = nullptr, *base = nullptr,
            *bounds = nullptr;
        uint8_t* ring = nullptr;
        size_t stride = 0;           // the ring's slot (the working part's largest expert stride)
        int W = 0, ng = 0;           // window rows; ring groups of GE slots
        int T = 0;                   // the chunk it is carved for (0: none) ...
        size_t space = 0;            // ... in an arena of this size
    } cb;
    bool cb_used = false;            // this part computed a share since its own half: its iota is to be set up again
    int* cplan_h = nullptr;          // 4096 base + 4096 bounds
    cudaEvent_t cev_plan = nullptr, cev_t0 = nullptr, cev_ready[NG] = {}, cev_free[NG] = {}, cev_done[kCalcPieces] = {};
    cudaEvent_t ev_turn = nullptr;   // (prefill_run) a half's start: this part's other streams wait for its compute stream
    // the calculating part's buffers for chunks of T tokens and ring slots of `stride`, in this part's carve: the
    // arena (rows + layer scratch) and, when the ring fits there, gbuf - what is idle until this part's own half.
    // false (why says it) when they do not fit
    bool calc_carve(int Tn, size_t stride, int E, int K, int NE, std::string& why) {
        if (arena == nullptr || w16 == nullptr) {
            cb = CalcBufs{};
            why = "no prompt carve";
            return false;
        }
        const size_t space = (size_t) ((uint8_t*) w16 - arena);
        if (cb.T == Tn && cb.stride == stride && cb.space == space) return true;
        cb = CalcBufs{};
        const size_t ring_one = (size_t) GE * stride;
        const bool ring_in_gbuf = gbuf != nullptr && gbuf_bytes >= (size_t) NG * ring_one;
        const auto lay = [&](uint8_t* base, int W, int ng) {
            Carve c{base};
            CalcBufs b;
            b.x = c.take<float>((size_t) Tn * E);
            b.part = c.take<float>((size_t) Tn * E);
            b.ids = c.take<int>((size_t) Tn * K);
            b.rw = c.take<float>((size_t) Tn * K);
            b.rank = c.take<int>((size_t) Tn * K);
            b.pos = c.take<int>((size_t) Tn * K);
            b.row_tok = c.take<int>((size_t) Tn * K);
            b.counts = c.take<int>((size_t) NE);
            b.base = c.take<int>((size_t) NE);
            b.bounds = c.take<int>(4096);
            b.win = c.take<float>((size_t) W * E);
            if (!ring_in_gbuf) b.ring = c.take<uint8_t>((size_t) ng * ring_one);
            b.W = W;
            b.ng = ng;
            return std::make_pair(b, c.off);
        };
        // the window: every row the share could have (T x K), at least the chunk's T (one expert's most), as space allows;
        // the ring: NG groups, else 2
        for (int ng = NG; ng >= 2; --ng) {
            const auto fixed = lay(nullptr, 0, ng).second;
            if (fixed + (size_t) Tn * E * sizeof(float) > space) continue;
            const size_t rows = (space - fixed) / ((size_t) E * sizeof(float));
            const int W = (int) std::min<size_t>((size_t) Tn * K, rows);
            auto b = lay(arena, W, ng);
            cb = b.first;
            if (ring_in_gbuf) cb.ring = gbuf;
            cb.stride = stride;
            cb.T = Tn;
            cb.space = space;
            return true;
        }
        why = "its prompt carve (" + std::to_string(space >> 20) + " MB) cannot hold the buffers for " +
              std::to_string(Tn) + " tokens";
        return false;
    }
    std::vector<cudaEvent_t> ev_land;    // a landing slot's copy to the device ran: the reader may refill it
    // pinned host staging
    float* emb_h = nullptr;          // T x n_embd
    float* hop_h = nullptr;          // 2 x T x hc x n_embd: the split's hand-over (first half), double-buffered
    int* h_counts = nullptr;
    int* h_base = nullptr;
    int* h_bounds = nullptr;
    cudaEvent_t ev_hop = nullptr;
    cudaEvent_t ev_hop_done[2] = {}, ev_emb[2] = {};
    cudaEvent_t hop_tail_ev = nullptr;
    // stats
    double ms = 0, ms_plan = 0, ms_disk = 0;
    int64_t tokens = 0, chunks = 0;
    // MAYA_GLM_PREFILL_PROF=1: events between the phases of every layer, summed per phase (debug)
    bool prof = false;
    std::vector<cudaEvent_t> pev;
    std::vector<const char*> pname;
    size_t pn = 0;
    std::map<std::string, double> pacc;
    // MAYA_GLM_PREFILL_CHECK=1 (diagnostic, off by default): the compute stream is synchronised after every stage of
    // a layer and the first stage that ends with a CUDA error is named - with the device and the layer - once.  A
    // fault inside a layer otherwise surfaces at the layer's first host sync (the route/count sync), whatever stage
    // caused it.  Off, nothing below runs (the products and their order are the same either way; on, only the
    // stream waits are added).
    bool check = false;
    bool check_said = false;
    int check_dev = -1, check_il = -1, check_last_il = -1;
    const char* check_last = "the chunk's start";
    void check_stage(const char* nm, cudaStream_t st) {
        if (!check || check_said) return;
        const cudaError_t e = cudaStreamSynchronize(st);
        if (e == cudaSuccess) {
            check_last = nm;
            check_last_il = check_il;
            return;
        }
        check_said = true;
        std::fprintf(stderr, "glm prefill check: CUDA%d layer %d: \"%s\" after the stage %s (the last clean stage: %s "
                             "of layer %d) (MAYA_GLM_PREFILL_CHECK)\n",
                     check_dev, check_il, cudaGetErrorString(e), nm, check_last, check_last_il);
    }
    void mark(const char* nm, cudaStream_t st) {
        check_stage(nm, st);
        if (!prof) return;
        if (pn >= pev.size()) {
            cudaEvent_t e = nullptr;
            cudaEventCreate(&e);
            pev.push_back(e);
            pname.push_back(nm);
        }
        cudaEventRecord(pev[pn], st);
        pname[pn] = nm;
        ++pn;
    }
    void collect() {
        if (!prof || pn == 0) return;
        cudaEventSynchronize(pev[pn - 1]);
        for (size_t i = 1; i < pn; ++i) {
            float t = 0.0f;
            if (cudaEventElapsedTime(&t, pev[i - 1], pev[i]) == cudaSuccess) pacc[pname[i]] += t;
        }
        pn = 0;
    }
    uint64_t staged_ram = 0, staged_vram = 0, staged_disk = 0, rows_resident = 0, rows_staged = 0, disk_issued = 0;
    // the prompt's CPU experts: x and the rows' tokens down, the outputs up, on their own stream
    cudaStream_t xs = nullptr;
    cudaStream_t xs_in = nullptr;
    cudaEvent_t ev_x = nullptr, ev_out = nullptr;
    float* x_h = nullptr;
    size_t x_h_n = 0;
    int* rt_h = nullptr;
    float* out_h = nullptr;
    size_t rows_h_n = 0;
    std::vector<uint8_t> c_act, c_hq, c_pack;
    std::vector<float> c_ff;
    std::vector<float> c_x3;   // EXL3: the CPU rows' inputs, byte sums and down inputs
    uint64_t cpu_experts = 0, cpu_rows = 0;
    // row_ms's start and its value with repeatable answers: the lane's timed cost of a prompt row (FastState::
    // cpu_row_ms, fast_cpu_lane_setup) - kRowMs0 where it was not timed (one 3090 beside 2x Xeon 6152: ~0.056 ms)
    static constexpr double kRowMs0 = 0.05;
    double ms_cpu = 0, row_ms = kRowMs0;      // row_ms: the host's cost of a row, learned (the split's estimate)
    bool row_set = false;                     // row_ms took its start (row0 at the first plan)
    // the split's balance, learned: the host's estimates times kappa, nudged each layer by the host's time over the
    // copy stream's (ev_c0 .. ev_c1: the staged copies) - the two lanes should end together
    double kappa = 1.0;
    cudaEvent_t ev_c0 = nullptr, ev_c1 = nullptr;
    // PRESTAGING (one GPU): the copy stream idles while a layer's mixer runs (~30% of a long prompt on a 3090), so
    // the next MoE layer's likely experts - RAM-tier ones, by predicted rows - are copied then, into a buffer of NP
    // slots that every layer reuses (one slot serves each layer: worth ~a slot per layer of the pool it is borrowed
    // from, for the cost of one).  The plan computes the ones its routing hit from there and splits the rest between
    // the CPU and PCIe as before; copies still in flight at the plan count against the PCIe side.
    int NP = 0;                           // slots (of the largest MoE layer stride)
    size_t pbuf_bytes = 0;
    uint8_t* pbuf = nullptr;              // carved for chunks of kPreMinT tokens and more
    int pre_layer = -1;                   // the layer whose experts pbuf holds (or is receiving)
    std::vector<int> pre_e;               // ... in slot order
    static constexpr int kPreEv = 8;      // an event every kPreEv copies: how far they are at the plan
    std::vector<cudaEvent_t> ev_pdone;
    cudaEvent_t ev_pready = nullptr, ev_pfree = nullptr, ev_pstart = nullptr;
    // MAYA_GLM_PRESTAGE_ADAPT=1 (experimental): how many a layer prestages, in experts per chunk token by mixer
    // (KDA, DSA), learned from its lanes - the copy stream idle before the plan: more; the CPU done before copies the
    // plan could not move to it: fewer (0: unset).  Off: every layer fills the buffer
    double pre_rate[2] = {0.0, 0.0};
    double copy_ms = 0.0;                 // a prestage copy's time, measured (the split's PCIe estimate)
    std::vector<std::vector<int>> last_cnt;   // per layer: the routing of its last chunk (half the prediction)
    uint64_t pre_issued = 0, pre_hit = 0, pre_rows = 0;
    // MAYA_GLM_PREFILL_TRACE=1 (debug): per MoE layer of a chunk, when its lanes ended - printed after the chunk
    struct Tr {
        cudaEvent_t start = nullptr, plan = nullptr, pre = nullptr, c1 = nullptr, end = nullptr;
        int pre_n = 0, pre_left = 0, grp = 0, ncpu = 0, crows = 0;
        double dl = 0, dcpu = 0;
        int calc_n = 0, calc_rows = 0;   // MAYA_GLM_PREFILL_CALC: the other part's share, and both lanes' ends (ms
        double calc_a = 0, calc_b = 0;   // from the plan: this link's last copy, the other's sum here)
        bool on = false;
    };
    bool trace = false;
    std::vector<Tr> tr;
    // Persistent FP16 cache of KDA attn_qkv (3*DI*E) & attn_output (E*DI) in excess free VRAM (e.g. CUDA0 1.5GB free).
    std::vector<uint16_t*> res_qkv;
    std::vector<uint16_t*> res_out;
    std::vector<uint8_t> res_tried;
    // MAYA_GLM_PREFILL_STAGES (default on; =0 silences): the chunk's stage line.  A prompt chunk is one long copy
    // lane (the staged experts) beside the compute stream, and nothing says where its wall goes: the profiling prints
    // only at exit, the trace is a debug knob.  Events around every staging group's ring wait split the lane into the
    // wait for the group's slot (the compute stream still reading it), the copies themselves, and the window between
    // two layers' groups (the mixer, the host's plan, the prestage copies - where a lane that is going to idle,
    // idles); the chunk's spans, its bytes and experts, and the hop in are printed when it ends, one line a part.
    // The sync the line needs waits on nothing that is not already done: the compute stream waited on every group's
    // last copy before it read it, and the copy stream's own queue is empty by then (a layer with no next MoE layer
    // prestages none), so the host waits only for what has landed.  `0` beside a `--bench` A/B is what checks that.
    bool stages = true;
    std::vector<cudaEvent_t> sev;                  // triples a group, grown on demand and reused chunk to chunk
    std::vector<std::pair<int, int>> sev_layer;    // a layer's stage events: [first, end) in sev
    cudaEvent_t sev_a = nullptr, sev_b = nullptr;  // the chunk's span on the compute stream
    cudaEvent_t sev_h0 = nullptr, sev_h1 = nullptr;   // ... and the hop in, on the receiving stream
    bool sev_hop = false;                          // prefill_run recorded sev_h0/sev_h1 for the chunk prefill_half is
                                                   // about to run (the head part has no hop, and reading an event that
                                                   // was never recorded is an error, not a -1: it would fail the
                                                   // chunk's own cudaGetLastError check)
    size_t sn = 0;                                 // sev's used slots (a chunk)
    int chunk_i = 0, chunk_n = 0;                  // this chunk's ordinal and the prompt's chunk count
    // per chunk (they reset as the line prints): the bytes a lane staged, the experts, the host's plan and disk waits
    uint64_t ct_vram = 0, ct_ram = 0, ct_disk = 0, ct_res = 0, ct_res_r = 0, ct_staged = 0, ct_pre = 0;
    uint64_t ct_cpu_e = 0, ct_cpu_r = 0;
    double ct_plan = 0, ct_disk_ms = 0, ct_cpu_ms = 0, ct_pre_ms = 0, ct_hop_in = 0;
    // per prompt (prefill_run resets them, its summary line reads them): each part's chunk walls and hop-ins
    double pr_wall = 0, pr_hop = 0;
    // one stage event, created on demand and reused chunk to chunk (a create that fails leaves it null: the sums then
    // read -1, which the line says)
    void stage_mark(cudaStream_t st) {
        if (sn >= sev.size()) {
            cudaEvent_t e = nullptr;
            if (cudaEventCreate(&e) != cudaSuccess) {
                cudaGetLastError();
                e = nullptr;
            }
            sev.push_back(e);
        }
        if (sev[sn] != nullptr) cudaEventRecord(sev[sn], st);
        ++sn;
    }
};

// MAYA_GLM_PREFILL_CALC: one MoE layer's share for the waiting part - what the working part's plan gave it
struct Glm5Model::CalcJob {
    Glm5Model* owner = nullptr;      // the working part (its pinned routes, x and sum buffers)
    int T = 0;
    const maya::kernels::exl3::ExpertLayout* lay = nullptr;   // the layer's experts' layout ...
    size_t blob = 0;                 // ... and bytes
    std::vector<const uint8_t*> ram;   // the share's experts in the working part's pinned RAM tier
    std::vector<int> e, cnt;           // ... their ids and rows
};

// The waiting part's share of a working part's MoE layer, enqueued on THIS GPU (from the working part's thread for
// it, this device current): the routes and the plan up, the share's weights from the working part's RAM tier over
// this GPU's link into a ring of groups while the groups before compute (x3_run_set, as the working part would), the
// rows' weighted sum (route order) into a zeroed T x n_embd sum, down to the working part's pinned memory in
// kCalcPieces pieces - cev_done[k] each.  x came up already (the working part queued it on this copy stream).
bool Glm5Model::prefill_calc(const CalcJob& J, std::string& err) {
    PrefillState* S = pf_;
    PrefillState* O = J.owner->pf_;
    auto& cb = S->cb;
    const cudaStream_t s = fast_->cs, cp = fast_->copy;
    const int T = J.T, E = g_.n_embd, K = g_.n_exp_used, NE = g_.n_expert, nff = g_.n_ff_exp;
    const int n = (int) J.e.size();
    constexpr int GE = PrefillState::GE;
    if (cb.T != T || cb.ring == nullptr || J.blob > cb.stride || NE > 4096) {
        err = "glm prefill: CUDA" + std::to_string(dev_) + " has no buffers for the other GPU's share";
        return false;
    }
    // the plan: the share's experts first, GE a group (their rows [0, nh) in this GPU's order); every other routed
    // expert's rows at nh and on (never computed here, never in a window - the scatter only needs them in range)
    int* hbase = S->cplan_h;
    int* hb = S->cplan_h + 4096;
    int nh = 0;
    for (int j = 0; j < n; ++j) nh += J.cnt[(size_t) j];
    for (int e = 0; e < NE; ++e) hbase[e] = nh;
    struct Grp {
        int first, n, r0, b_off;
    };
    std::vector<Grp> grp;
    int nb = 0;
    for (int i = 0, r = 0; i < n; i += GE) {
        Grp gr{i, std::min(GE, n - i), r, nb};
        hb[nb++] = 0;
        int nr = 0;
        for (int j = 0; j < gr.n; ++j) {
            hbase[J.e[(size_t) (i + j)]] = r + nr;
            nr += J.cnt[(size_t) (i + j)];
            hb[nb++] = nr;
        }
        r += nr;
        grp.push_back(gr);
    }
    if (nb > 4096) {
        err = "glm prefill: the other GPU's share overflowed its bounds";
        return false;
    }
    S->cb_used = true;
    cudaEventRecord(S->cev_t0, s);   // the lane's start (this compute stream is idle: the last layer's sum was added)
    cudaMemcpyAsync(cb.ids, O->cid_h, (size_t) T * K * sizeof(int), cudaMemcpyHostToDevice, cp);
    cudaMemcpyAsync(cb.rw, O->crw_h, (size_t) T * K * sizeof(float), cudaMemcpyHostToDevice, cp);
    cudaMemcpyAsync(cb.base, hbase, (size_t) NE * sizeof(int), cudaMemcpyHostToDevice, cp);
    cudaMemcpyAsync(cb.bounds, hb, (size_t) nb * sizeof(int), cudaMemcpyHostToDevice, cp);
    cudaEventRecord(S->cev_plan, cp);   // (x, queued before them on this stream, landed too)
    cudaStreamWaitEvent(s, S->cev_plan, 0);
    cudaMemsetAsync(cb.part, 0, (size_t) T * E * sizeof(float), s);
    gb::expert_count(cb.ids, T * K, NE, cb.counts, cb.rank, s);
    gb::expert_scatter(cb.ids, cb.rank, cb.base, T * K, K, cb.row_tok, cb.pos, s);
    // the window over the share's rows, added into the sum as it fills (as the working part's into its ffn)
    int wb = 0, w_lo = 0, w_hi = 0;
    const auto flush = [&]() {
        if (w_hi > w_lo) gb::moe_combine_add(cb.win, wb, w_lo, w_hi, cb.pos, cb.rw, T, K, E, cb.part, s);
        w_lo = w_hi = 0;
    };
    X3Lane L;
    L.s = s;
    L.blas = S->blas;
    L.w16 = S->w16;
    L.w16_elems = S->w16_elems;
    L.x = cb.x;
    L.row_tok = cb.row_tok;
    L.OUTP = cb.win;
    L.W = cb.W;
    L.T = T;
    L.place = [&](int a, int nr) {
        if (!(w_hi > w_lo && a == w_hi && a + nr <= wb + cb.W)) {
            flush();
            wb = a;
            w_lo = a;
        }
        w_hi = a + nr;
        return a - wb;
    };
    L.lay = J.lay;
    L.E = E;
    L.nff = nff;
    L.limit = g_.swiglu_exp;
    for (size_t gi = 0; gi < grp.size(); ++gi) {
        const Grp& gr = grp[gi];
        const int b = (int) (gi % (size_t) cb.ng);
        uint8_t* slot = cb.ring + (size_t) b * GE * cb.stride;
        cudaStreamWaitEvent(cp, S->cev_free[b], 0);
        for (int j = 0; j < gr.n; ++j)
            cudaMemcpyAsync(slot + (size_t) j * cb.stride, J.ram[(size_t) (gr.first + j)], J.blob, cudaMemcpyHostToDevice,
                            cp);
        cudaEventRecord(S->cev_ready[b], cp);
        cudaStreamWaitEvent(s, S->cev_ready[b], 0);
        x3_run_set(L, slot, gr.n, cb.stride, cb.bounds + gr.b_off, hb + gr.b_off, gr.r0);
        cudaEventRecord(S->cev_free[b], s);
    }
    flush();
    for (int k = 0; k < PrefillState::kCalcPieces; ++k) {
        const int t0 = T * k / PrefillState::kCalcPieces, t1 = T * (k + 1) / PrefillState::kCalcPieces;
        if (t1 > t0)
            cudaMemcpyAsync(O->cpart_h + (size_t) t0 * E, cb.part + (size_t) t0 * E, (size_t) (t1 - t0) * E * sizeof(float),
                            cudaMemcpyDeviceToHost, s);
        cudaEventRecord(S->cev_done[k], s);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("glm prefill: the other GPU's share: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

int Glm5Model::prefill_chunk() const {
    if (glmpfs::mtp_token_chunk(g_.arch == GlmArch::GlmDsa, l0_ == 0, fast_ != nullptr, has_mtp(), pf_ != nullptr)) return 1;   // glm-dsa B11.1
    return pf_ ? pf_->T : 0;
}

// --prefill as the engine reads it: MAYA_GLM_PREFILL (generate sets it from the config's args), unset = auto;
// MAYA_GLM_PREFILL_CHUNK=N (the older knob) is --prefill N
static std::string prefill_mode() {
    if (const char* c = getenv("MAYA_GLM_PREFILL_CHUNK"); c != nullptr && c[0]) return c;
    if (const char* v = getenv("MAYA_GLM_PREFILL"); v != nullptr && v[0]) return v;
    return "auto";
}

// a split's chunks are its smallest part's (prefill()): a part set up for longer ones keeps its pinned staging to that
// (a 24 GB card sized for 32K tokens beside a 16 GB card's 22K would pin ~1.5 GB of hop and embedding rows no chunk
// uses)
void Glm5Model::prefill_cap(int T, const char* why) {
    PrefillState* S = pf_;
    if (S == nullptr || S->T <= T) return;
    const size_t E = (size_t) g_.n_embd;
    const bool hop = S->hop_h != nullptr;
    cudaSetDevice(dev_);
    cudaFreeHost(S->emb_h);
    S->emb_h = nullptr;
    if (hop) cudaFreeHost(S->hop_h);
    S->hop_h = nullptr;
    if (cudaHostAlloc((void**) &S->emb_h, (size_t) T * E * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        (hop && cudaHostAlloc((void**) &S->hop_h, (size_t) 2 * T * 4 * E * sizeof(float), cudaHostAllocDefault) !=
                    cudaSuccess)) {
        cudaGetLastError();
        std::fprintf(stderr, "glm prefill: CUDA%d pinned staging did not allocate - token by token\n", dev_);
        prefill_destroy();
        return;
    }
    std::fprintf(stderr, "glm prefill: CUDA%d chunks of %d tokens (%s)\n", dev_, T, why);
    S->T = T;
}

// Strata's lend cap, settled once the RAM tier exists (prefill_setup sized the chunk with its 90): 90% of the pool's
// slots when at least 90% of this card's expert bytes are held pinned - in the VRAM pool or the RAM tier, whose copies
// are DMA - else 85% (the rest comes from the disk through host copies, the limit there: lending more only streams
// more through them)
void Glm5Model::prefill_settle(double pinned_share) {
    PrefillState* S = pf_;
    if (S == nullptr || S->lend_pct_fixed || pinned_share >= 0.9) return;
    S->lend_pct = 85;
    const auto pick = S->choose(S->lend_pct);
    std::fprintf(stderr, "glm prefill: CUDA%d %.0f%% of the experts' bytes are held pinned: the pool lends at most 85%% "
                         "of its slots\n", dev_, 100.0 * pinned_share);
    if (pick.chunk == 0) {
        std::fprintf(stderr, "glm prefill: CUDA%d the expert pool can lend no prompt chunk - token by token\n", dev_);
        prefill_destroy();
        return;
    }
    if (S->measured_per < 0 && pick.chunk >= S->T) return;
    S->NP = std::min(S->NP, pick.prestage);
    S->pbuf_bytes = (size_t) S->NP * S->gstride;
    if (S->measured_per >= 0) S->borrow_bytes = pick.bytes;
    prefill_cap(pick.chunk, "--prefill auto at 85%");
}

static bool prefill_w16_cache_on() {
    static const bool on = [] {
        const char* v = getenv("MAYA_GLM_PREFILL_W16_CACHE");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

// the weight scratch the prompt path keeps beside a chunk's rows: {BF16 elements, F32 elements}
static std::pair<int64_t, int64_t> weight_scratch(const Glm5Geometry& g, bool has_dsa) {
    const int64_t E = g.n_embd;
    int64_t w32 = 2 << 20;
    if (has_dsa)
        w32 = std::max<int64_t>({w32, (int64_t) g.n_head * g.kv_lora * g.qk_nope, (int64_t) g.n_head * g.v_head * g.kv_lora});
    int64_t w16 = std::max<int64_t>((int64_t) g.d_inner() * E, (int64_t) 2048 * E);
#if defined(MAYA_USE_HIP)
    if (has_dsa)   // the MLA products' FP16 copy of wk_b / wv_b
        w16 = std::max<int64_t>({w16, (int64_t) g.n_head * g.kv_lora * g.qk_nope, (int64_t) g.n_head * g.v_head * g.kv_lora});
    // MAYA_GLM_PREFILL_BLAS (the FP16 expert path) needs one expert's gate + up in FP16 and a row: 2 x ff x E + E.
    // Make sure the scratch covers it on models where that exceeds the products above - only when the setting is on
    // (HIP's default is 0, MMQ only): a default start keeps the scratch, and the pool's slots, as before
    const char* blas = getenv("MAYA_GLM_PREFILL_BLAS");
    if (blas != nullptr && std::atoi(blas) > 0) w16 = std::max<int64_t>(w16, (int64_t) 2 * g.n_ff_exp * E + E);
#endif
    return {w16, w32};
}
static constexpr size_t kPfWorkspace = (size_t) 16 << 20;   // cuBLAS

// ---------------------------------------------------------------- setup
bool Glm5Model::prefill_setup(std::string& err) {
    (void) err;
    if (maya::platform::env_switch("MAYA_GLM_NO_PREFILL")) return true;
    if (prefill_mode() != "auto" && std::atoll(prefill_mode().c_str()) <= 0) {
        std::fprintf(stderr, "glm prefill: --prefill %s: the prompt runs token by token\n", prefill_mode().c_str());
        return true;
    }
    if (!mmq::built()) {
        std::fprintf(stderr, "glm prefill: this build has no MMQ kernels - the prompt runs token by token\n");
        return true;
    }
    FastState* F = fast_;
    const Glm5Geometry& g = g_;
    bool has_kda = false, has_dsa = false, has_moe = false, has_dense = false;
    size_t gstride = 0;
    std::string why;
    std::string f16_why;                      // the layers whose expert matrices take the FP16 products (expert_f16)
    bool f16_gu = false, f16_dn = false;      // ... for a gate/up, for a down
    const auto deq_ok = [&](const WSlot& w, const char* nm, int il) {
        if (w.q == nullptr || (w.type != gf::kTypeBF16 && w.type != maya::kernels::exl3::kTypeEXL3 &&
                               !glmpf::f16_covers(w.type, g.arch == GlmArch::GlmDsa)))   // glm-dsa B9.1: Maya's set (+ glm-dsa's i-quants, extra types)
            why += "blk." + std::to_string(il) + "." + nm + " (type " + std::to_string(w.type) + ") ";
    };
    for (int il = l0_; il < l1_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        if (Ly.recr) {
            has_kda = true;
            deq_ok(Ly.q, "attn_q", il);
            deq_ok(Ly.k, "attn_k", il);
            deq_ok(Ly.v, "attn_v", il);
        } else if (g.arch == GlmArch::GlmDsa) { has_dsa = true; why += glmpf::uncovered(F->dsa.get(), il);   // glm-dsa B9.1
        } else {
            has_dsa = true;
            deq_ok(Ly.q_a, "attn_q_a", il);
            if (Ly.idx_q_b == nullptr) deq_ok(Ly.idx_q_b_x, "indexer.attn_q_b", il);
            deq_ok(Ly.q_b, "attn_q_b", il);
            deq_ok(Ly.kv_a, "attn_kv_a", il);
        }
        if (g.arch != GlmArch::GlmDsa) deq_ok(Ly.out, "attn_output", il);   // glm-dsa B9.1 (glm-dsa: uncovered)
        if (Ly.moe) {
            has_moe = true;
            deq_ok(Ly.sh_gate, "ffn_gate_shexp", il);
            deq_ok(Ly.sh_up, "ffn_up_shexp", il);
            deq_ok(Ly.sh_down, "ffn_down_shexp", il);
            // glm-dsa B14.2 (EXL3: run_set_x3).  A matrix MMQ cannot multiply takes the FP16 products (expert_f16);
            // only a type with neither keeps the whole prompt on the token path
            if (!Ly.exl3 && !experts_fused(g, Ly.gu_type, Ly.d_type)) {
                const bool gu_mmq = expert_mmq(g, Ly.gu_type), d_mmq = expert_mmq(g, Ly.d_type);
                if ((!gu_mmq && !expert_f16(g, Ly.gu_type)) || (!d_mmq && !expert_f16(g, Ly.d_type))) {
                    why += "blk." + std::to_string(il) + " experts (types " + std::to_string(Ly.gu_type) + "/" +
                           std::to_string(Ly.d_type) + ") ";
                } else if (!gu_mmq || !d_mmq) {
                    f16_gu = f16_gu || !gu_mmq;
                    f16_dn = f16_dn || !d_mmq;
                    f16_why += std::to_string(il) + (gu_mmq ? "" : std::string(" gate/up ") + ggml_type_name((ggml_type) Ly.gu_type)) +
                               (d_mmq ? "" : std::string(" down ") + ggml_type_name((ggml_type) Ly.d_type)) + ", ";
                }
            }
            gstride = std::max(gstride, glmfast::expert_stride(Ly.blob, Ly.gu_type, Ly.d_type));
        } else {
            has_dense = true;
            deq_ok(Ly.ffn_gate, "ffn_gate", il);
            deq_ok(Ly.ffn_up, "ffn_up", il);
            deq_ok(Ly.ffn_down, "ffn_down", il);
        }
    }
    if (!why.empty()) {
        std::fprintf(stderr, "glm prefill: CUDA%d has no prompt path (not covered: %s) - token by token\n", dev_,
                     why.substr(0, 400).c_str());
        return true;
    }
    const bool tp_v100_geo = tp_on() && tp_p2p_on() && g.arch != GlmArch::GlmDsa &&
                             g.kv_lora == 512 && g.n_head > 0 && g.n_head <= 64 && g.kda_head_dim == 128;
    if (has_dsa && !tp_v100_geo && !glmpf::geometry_ok(g)) {   // glm-dsa B9.1: Maya's rule on glm5-next, the glm-dsa kernels' limits
        std::fprintf(stderr, "glm prefill: geometry not covered by the batched kernels - token by token\n");
        return true;
    }
    auto* S = new PrefillState();
    pf_ = S;
    S->has_kda = has_kda;
    S->has_dsa = has_dsa;
    S->has_dense = has_dense;
    S->has_moe = has_moe;
    S->max_pools = (int) std::max<int64_t>(1, max_ctx_ / g.idx_kpool);
    S->cur_pools = S->max_pools;
    if (const char* v = getenv("MAYA_GLM_PREFILL_SUB"))
        S->sub_env = std::clamp(std::atoi(v), 16, 8192);
    if (const char* v = getenv("MAYA_GLM_PREFILL_PROF"); v != nullptr && std::atoi(v) != 0)
        S->prof = true;
    if (const char* v = getenv("MAYA_GLM_PREFILL_CHECK"); v != nullptr && std::atoi(v) != 0) {
        S->check = true;
        S->check_dev = dev_;
        std::fprintf(stderr, "glm prefill: CUDA%d MAYA_GLM_PREFILL_CHECK is on: every stage of a prompt layer is "
                             "checked (slower prompts; a diagnostic)\n", dev_);
    }
    S->gstride = gstride;

    // ---- sizes: the chunk T from the budget (per device)
    const int64_t E = g.n_embd;
    const auto wsc = weight_scratch(g, has_dsa);
    int64_t w16_elems = wsc.first;
    const int64_t w32_elems = wsc.second;
    S->w16_mmq_elems = w16_elems;
    if (!f16_why.empty()) {
        // the FP16 products' room: one expert's matrix in FP16 and kF16ExpertRows activation rows beside it
        const int64_t nff = g.n_ff_exp;
        if (f16_gu) w16_elems = std::max<int64_t>(w16_elems, 2 * nff * E + (int64_t) kF16ExpertRows * E);
        if (f16_dn) w16_elems = std::max<int64_t>(w16_elems, E * nff + (int64_t) kF16ExpertRows * nff);
        f16_why.resize(f16_why.size() - 2);
        std::fprintf(stderr, "glm prefill: CUDA%d experts MMQ does not cover (blk.%s): those matrices are multiplied "
                             "in FP16 (dequantized, cuBLAS), the rest of the prompt path as before\n", dev_,
                     f16_why.substr(0, 400).c_str());
    }
    const size_t ws_bytes = kPfWorkspace;
    // ---- the chunk T, as Strata's --prefill (the config's args; MAYA_GLM_PREFILL, unset = auto).  `auto`: the
    // largest chunk on the 256-token grid, up to 32768 on one GPU and 8192 on a split (each the faster there: one V100,
    // 26K-token prompts 559 tok/s at 32768 against 367 at 8192; two V100s 709 at 8192 against 551 at 32768), whose
    // buffers the expert pool fast_setup carves next can lend.
    // The pool lends at most MAYA_PREFILL_LEND_PCT of its slots - Strata's 90 when at least 90% of the expert bytes
    // are held pinned (the copies are DMA), 85 when host copies are the limit; that share is known once the RAM tier
    // exists, so the chunk is sized with 90 here and prefill_settle() takes it down to 85's when the share falls short
    // - and keeps every layer a route's experts and the spares (fast_setup's floor).  The prestage buffer is Strata's
    // ring and comes out of the same loan: the chunk is the largest that leaves it whole, else the largest that leaves
    // it 16 slots, else none.  A number N: chunks of N tokens, halved until the pool can lend them (only the floor
    // applies - the operator's number).  A split reads in its smallest part's chunk (load_pack_split).
    // MAYA_GLM_PREFILL_MB=<MB> fixes what may be lent.
    const std::string mode = prefill_mode();
    const bool is_auto = mode == "auto";
    int64_t auto_max = (n_parts_ == 1 && auto_helper_dev_ < 0) ? 32768 : 8192;
    int64_t ceiling = is_auto ? auto_max : (int64_t) std::atoll(mode.c_str());
    // the pool to come: `per` slots a layer over the tier layers, as fast_setup sizes it from the same free VRAM
    size_t dev_free = 0, dev_total = 0;
    cudaMemGetInfo(&dev_free, &dev_total);
    size_t blob_sum = 0, stride_sum = 0, stride_max = 0;
    for (int il = l0_; il < lt_; ++il) {
        const auto& Ly = F->L[(size_t) il];
        if (!Ly.moe) continue;
        blob_sum += Ly.blob;
        stride_sum += glmfast::expert_stride(Ly.blob, Ly.gu_type, Ly.d_type);
        stride_max = std::max(stride_max, glmfast::expert_stride(Ly.blob, Ly.gu_type, Ly.d_type));
    }
    const int64_t keep = Glm5Model::pool_keep(g.n_exp_used);
    if (getenv("MAYA_GLM_PREFILL_KEEP") != nullptr)
        std::fprintf(stderr, "glm prefill: CUDA%d the pool keeps %lld slots a layer while a prompt runs "
                             "(MAYA_GLM_PREFILL_KEEP; the floor is %d, Strata's is %d)\n",
                     dev_, (long long) keep, g.n_exp_used + gf::kSpares, g.n_exp_used + gf::kSpares + 2);
    size_t avail = part_budget(dev_free, dev_total, (size_t) keep * stride_sum, stride_max).avail;
    // ... less the prompt path's MMQ scratch pool: fast_setup sizes the expert pool without it, so the lendable the
    // chunk below is chosen against must be computed from the same number (mmq_scratch_reserve; 0 with the slab)
    avail -= std::min(avail, mmq_scratch_reserve());
    int64_t per = std::min<int64_t>(g.n_expert, (int64_t) (avail / std::max<size_t>(1, blob_sum)));
    while (per > 0 && (size_t) per * stride_sum > avail) --per;
    // Volta multi-GPU resident split or TP: cap auto chunks so the prompt workspace fits in free VRAM without
    // evicting experts (complete_pool stays true) while 8K runs in clean chunks across all V100s.
    const bool v100_res_split = is_auto && (n_parts_ >= 2 || tp_on()) && g.mhc() &&
                                maya::kernels::glm_v100::is_sm70_device(dev_) && per >= g.n_expert;
    const int64_t v100_cap = tp_on() ? 4096 : 2048;
    if (v100_res_split && ceiling > v100_cap) {
        auto_max = v100_cap;
        ceiling = v100_cap;
    }
    const char* pct_env = getenv("MAYA_PREFILL_LEND_PCT");
    const char* mb_env = getenv("MAYA_GLM_PREFILL_MB");
    const size_t fixed_bytes = mb_env ? (size_t) (std::atof(mb_env) * 1048576.0) : SIZE_MAX;
    const size_t gbuf = has_moe ? glmd::mmq_group_ring_bytes(PrefillState::NG, PrefillState::GE, gstride) : 0;   // glm-dsa B15.2: a 512-B tail a group
    // the prestage buffer (the ring): one GPU (a split's parts hold most of their experts); MAYA_GLM_PRESTAGE=<slots>
    int ring_max = has_moe && ((n_parts_ == 1 && !tp_on() && auto_helper_dev_ < 0) ||
                               glmpfs::split_prestage(g.arch == GlmArch::GlmDsa, n_parts_)) ? kPreSlots : 0;   // glm-dsa B9.9: a glm-dsa split's parts too
    if (const char* v = getenv("MAYA_GLM_PRESTAGE")) ring_max = has_moe ? std::max(0, std::atoi(v)) : 0;
    const bool ring_set = getenv("MAYA_GLM_PRESTAGE") != nullptr;   // (glm-dsa L1-2: an explicit buffer is kept whole)
    // A COMPLETE pool to come (fast_setup: every expert and the spares in each layer's main slots, this path's buffers
    // in the tail beyond them - the Windows APU's carve-out): no expert is outside VRAM, so there is nothing to prestage
    // (the ring only copies RAM-tier experts: Maya-S lent 1153 MB for it, ~4 slots a layer more for nothing) and
    // nothing to land from the disk (the smallest landing ring: ~0.4 GB of the 8065S's 32 GB of OS RAM less pinned).
    // Priced with the largest chunk's buffers and a margin; fast_setup decides from what is free then (short of it
    // there, the pool is the capped one - without a prestage buffer).  MAYA_GLM_COMPLETE_POOL=0: never (on by
    // default on every GPU: complete_pool_on).
    bool complete = false;
    if (glmfast::complete_pool_on() && (!F->unified_memory || glmfast::unified_complete_pool()) && has_moe &&
        stride_sum > 0 &&
        ceiling > 0) {
        const auto pu = prefill_bytes_for((size_t) ceiling);
        size_t bufs = pu.first + pu.second + (size_t) w16_elems * 2 + (size_t) w32_elems * 4 + ws_bytes + gbuf + 4096;
        if (const char* v = getenv("MAYA_GLM_VISION_LEND_MB"); v != nullptr && dev_ == 0)
            bufs = std::max(bufs, (size_t) std::max(0LL, std::atoll(v)) << 20);
        const size_t margin = std::max<size_t>(v100_res_split ? ((size_t) 384 << 20) : ((size_t) 1 << 30), 2 * stride_sum);
        const int tail = (int) ((bufs + stride_sum - 1) / stride_sum);
        complete = avail > margin &&
                   glmfast::complete_pool_slots(avail - margin, stride_sum, g.n_expert, gf::kSpares, tail) > 0;
        if (complete && ring_max > 0) {
            std::fprintf(stderr, "glm prefill: CUDA%d the expert pool will hold every expert: no prestage buffer, the "
                                 "smallest disk landing ring\n", dev_);
            ring_max = 0;
        }
    }
    // the chunk and its prestage slots for a lend cap of `pct`% of the pool's slots (chunk 0: none fits)
    auto make_choose = [=](int64_t w16_n) {
        return [=](int64_t pct) -> PrefillPoolFit {
        const auto nonring = [&](int64_t T) {
            const auto pu = prefill_bytes_for((size_t) T);
            return prefill_layout_bytes(pu.first + pu.second, w16_n, w32_elems, ws_bytes, gbuf);
        };
        if (S->measured_per >= 0) {
            const size_t loan = prefill_pool_loan(S->measured_per, keep, stride_sum, is_auto ? pct : 100, fixed_bytes);
            return prefill_pool_fit(S->T, S->NP, gstride, loan, is_auto, nonring);
        }
        size_t lendable = 0;   // the bytes the pool can lend the prompt path
        if (mb_env != nullptr) {
            lendable = fixed_bytes;
        } else if (stride_sum == 0) {
            lendable = avail;
        } else {
            int64_t k = std::max<int64_t>(0, per - keep);
            if (is_auto) k = std::min<int64_t>(k, pct * per / 100);
            lendable = (size_t) k * stride_sum;
        }
        // the prestage slots chunk T leaves beside its buffers (at most ring_max), -1 when T does not fit at all
        const auto room = [&](int64_t T) -> int64_t {
            const size_t nr = nonring(T);
            if (nr + 256 > lendable) return -1;
            if (T < kPreMinT || gstride == 0) return ring_max;   // (a chunk this short carves no prestage buffer)
            return std::min<int64_t>(ring_max, (int64_t) ((lendable - nr - 256) / gstride));
        };
        // Strata's biggest_chunk: every test rises with T, so the largest chunk that passes is a bisection on the grid.
        // A test for a prestage buffer (floor > 0) is searched from kPreMinT up: a shorter chunk carves none, so it
        // "passed" any floor, the test was not monotonic there, and a card whose pool could not hold the whole ring
        // beside a 1024-token chunk got 768-token chunks with no ring at all instead of the largest chunk with a part
        // of it (#673: a 20 GB card, Maya-S24 at 256K: 768 where 10240 fit, half the prompt speed)
        const auto biggest = [&](int64_t floor) -> int64_t {
            return prefill_grid_chunk(floor > 0 && gstride > 0 ? kPreMinT : 256, ceiling,
                                      [&](int64_t t) { return room(t) >= floor; });
        };
        int64_t T = 0;
        if (is_auto) {
            // glm-dsa L1-2, one GPU: the card holds ~18 of a layer's 256 experts, so every chunk streams nearly the
            // whole model (~110 GB on a V100, a fifth of it from the disk) - the fewest chunks win over a full
            // prestage buffer: the largest chunk that keeps 16 slots, the buffer whatever room is left
            // (UD-IQ2_M, 1x V100, 17K context: chunks of 1,792 tokens beside 160 slots -> 12,288 beside 17; a 2K
            // prompt 40.9 -> 15.9 s, 8K 98.1 -> 33.6 s, 16K 201.6 -> 68.0 s).  An explicit MAYA_GLM_PRESTAGE=<n>
            // keeps the rule before: the largest chunk beside all n slots (=160: L1-1's chunks)
            if (g_.arch == GlmArch::GlmDsa && n_parts_ == 1 && !ring_set && ring_max > kPreMinSlots)
                T = biggest(kPreMinSlots);
            if (T == 0) T = biggest(ring_max);
            if (T == 0 && ring_max > kPreMinSlots) T = biggest(kPreMinSlots);
            if (T == 0) T = biggest(0);
        } else {
            for (int64_t c = ceiling; c >= 256; c /= 2)
                if (room(c) >= 0) {
                    T = c;
                    break;
                }
            if (T == 0 && ceiling > 0 && ceiling < 256 && room(ceiling) >= 0) T = ceiling;
        }
        if (T == 0) return {};
        const int64_t r = room(T);
        const int np = T >= kPreMinT && r >= kPreMinSlots ? (int) r : 0;
        Carve c{nullptr, nonring(T)};
        c.take<uint8_t>((size_t) np * gstride);
        return {(int) T, np, c.off, lendable};
        };
    };
    S->choose = make_choose(w16_elems);
    S->lend_pct = pct_env != nullptr ? (int64_t) std::atoi(pct_env) : 90;
    S->lend_pct_fixed = pct_env != nullptr || mb_env != nullptr || !is_auto;
    S->mode = is_auto ? "auto, up to " + std::to_string(auto_max) : mode;
    const int64_t w16_base = w16_elems;
    auto pick = S->choose(S->lend_pct);
    if (prefill_w16_cache_on() && exl3_ && (has_kda || has_dsa || has_moe) && pick.chunk > 0) {
        const int64_t kda_aux_want = (has_kda && g_.arch != GlmArch::GlmDsa)
            ? ((int64_t) (2 * g.kda_head_dim + g.n_head) * E +
               (int64_t) pick.chunk * (2 * g.kda_head_dim + g.n_head) +
               2 * (int64_t) g.d_inner() * g.kda_head_dim)
            : 0;
        const int64_t w16_want = std::max<int64_t>(w16_elems, 4 * (int64_t) g.d_inner() * E + kda_aux_want);
        if (w16_want > w16_elems) {
            auto exp_choose = make_choose(w16_want);
            const auto exp_pick = exp_choose(S->lend_pct);
            if (exp_pick.chunk == pick.chunk && exp_pick.prestage == pick.prestage) {
                w16_elems = w16_want;
                S->choose = std::move(exp_choose);
                pick = exp_pick;
            }
        }
    }
    const int64_t T = pick.chunk;
    if (T == 0) {
        std::fprintf(stderr, "glm prefill: CUDA%d the expert pool (%lld slots a layer) can lend no prompt chunk "
                             "(--prefill %s) - token by token\n", dev_, (long long) per, mode.c_str());
        prefill_destroy();
        return true;
    }
    if (!is_auto && T != ceiling)
        std::fprintf(stderr, "glm prefill: CUDA%d prompt chunk %lld -> %lld tokens so its buffers fit in the expert "
                             "pool\n", dev_, (long long) ceiling, (long long) T);
    S->T = (int) T;
    const auto pu = prefill_bytes_for((size_t) T);
    const size_t arena_bytes = pu.first + pu.second;
    S->w16_elems = w16_elems;
    S->w16_base_elems = w16_base;
    S->w16_max_elems = w16_elems;
    S->w32_elems = w32_elems;
    S->ws_bytes = ws_bytes;
    S->gbuf_bytes = gbuf;
    S->NP = pick.prestage;
    S->pbuf_bytes = (size_t) S->NP * gstride;
    S->borrow_bytes = pick.bytes;
    if (cudaHostAlloc((void**) &S->emb_h, (size_t) T * E * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &S->h_counts, 4096 * sizeof(int), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostAlloc((void**) &S->h_base, 4096 * sizeof(int), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostAlloc((void**) &S->h_bounds, 8192 * sizeof(int), cudaHostAllocMapped) != cudaSuccess ||
        (l1_ < g.n_layers && cudaHostAlloc((void**) &S->hop_h, (size_t) 2 * T * 4 * E * sizeof(float),
                                           cudaHostAllocDefault) != cudaSuccess)) {
        cudaGetLastError();
        std::fprintf(stderr, "glm prefill: CUDA%d pinned staging did not allocate - token by token\n", dev_);
        prefill_destroy();
        return true;
    }
    if (has_moe) {
        // the landing ring: ~3% of the free RAM per device (it is pinned before the RAM tier measures what is left,
        // so it comes out of that tier), 12 to 96 slots; halved while the pinning fails.  96 slots let the second
        // GPU of a split read ahead through a whole layer (2x V100, 30 GB RAM: its disk waits 31 s -> 3-6 s, +1%)
        constexpr int kMinLand = PrefillState::NG * PrefillState::GE;
        int want = (int) std::min<int64_t>(96, std::max<int64_t>(kMinLand, (int64_t) (0.03 * (double) avail_ram_bytes() /
                                                                                      (double) gstride)));
        // On an APU these pinned pages compete with the expert pool. A small
        // landing ring suffices for disk reads while the prompt borrows its tail.
        if (F->unified_memory || complete) want = kMinLand;
        if (const char* v = getenv("MAYA_GLM_PREFILL_LAND")) want = std::max(kMinLand, std::atoi(v));
        int n = want;
        while (glmpfs::host_alloc_node((void**) &S->gpin, (size_t) n * gstride, dev_, g.arch == GlmArch::GlmDsa) != cudaSuccess) {   // glm-dsa B9.9: bound to the GPU's node
            cudaGetLastError();
            S->gpin = nullptr;
            if (n == kMinLand) break;
            n = std::max(kMinLand, n / 2);
        }
        if (S->gpin == nullptr) {
            std::fprintf(stderr, "glm prefill: CUDA%d the disk landing ring did not allocate - token by token\n", dev_);
            prefill_destroy();
            return true;
        }
        S->nland = n;
        S->ev_land.assign((size_t) n, nullptr);
    }
    if (cublasCreate(&S->blas) != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "glm prefill: CUDA%d cublasCreate failed - token by token\n", dev_);
        prefill_destroy();
        return true;
    }
    cublasSetStream(S->blas, F->cs);
    cublasSetMathMode(S->blas, CUBLAS_DEFAULT_MATH);
    // cuBLAS loads its kernels - and whatever device memory they need - lazily, on the first call on a device.  By
    // the time a prompt runs the expert pool has taken the card, so that lazy load lands on a full card and fails:
    // it is a launch that returns CUBLAS_STATUS_EXECUTION_FAILED with no CUDA error behind it (CUDA0 at 4.53 GB of a
    // 7.53 GB 5060, 110 MB free, failed on every GEMM of the chunk; the same card at 480 MB free ran them).  One
    // small GEMM of each kind now, while the pool is not allocated yet, and the pool's fill cannot take it away.
#if defined(MAYA_USE_HIP)
    if (!maya::kernels::glm_hip_rdna::hip_blas_ok() && maya::kernels::glm_hip_rdna::use_rdna_gemm(false)) {
        std::fprintf(stderr, "glm prefill: CUDA%d using built-in RDNA WMMA GEMMs (no rocBLAS overlay needed)\n", dev_);
    } else
#endif
    {
        void *wa = nullptr, *wb = nullptr, *wc = nullptr, *wws = nullptr;
        if (cudaMalloc(&wa, 4096) == cudaSuccess && cudaMalloc(&wb, 4096) == cudaSuccess &&
            cudaMalloc(&wc, 4096) == cudaSuccess && cudaMalloc(&wws, kPfWorkspace) == cudaSuccess) {
            const float one = 1.0f, zero = 0.0f;
            blas_ck(cublasSetWorkspace(S->blas, wws, kPfWorkspace), "warm-up set workspace");
            const cublasStatus_t w1 = cublasSgemm(S->blas, CUBLAS_OP_N, CUBLAS_OP_N, 16, 16, 16, &one,
                                                  (const float*) wa, 16, (const float*) wb, 16, &zero, (float*) wc, 16);
            const cublasStatus_t w2 =
                cublasGemmEx(S->blas, CUBLAS_OP_N, CUBLAS_OP_N, 16, 16, 16, &one, wa, CUDA_R_16F, 16, wb, CUDA_R_16F,
                             16, &zero, wc, CUDA_R_32F, 16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
#if !defined(MAYA_USE_HIP)
            const cublasStatus_t w3 =
                cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 16, &one, wa, CUDA_R_16BF, 16, wb, CUDA_R_16BF,
                             16, &zero, wc, CUDA_R_32F, 16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
#else
            const cublasStatus_t w3 = CUBLAS_STATUS_SUCCESS;
#endif
            const cudaError_t we = cudaStreamSynchronize(F->cs);
            std::fprintf(stderr, "glm prefill: CUDA%d cuBLAS warm-up: sgemm %d, gemm f16 %d, gemm bf16 %d, sync %s\n", dev_,
                         (int) w1, (int) w2, (int) w3, cudaGetErrorString(we));
        } else {
            cudaGetLastError();
            std::fprintf(stderr, "glm prefill: CUDA%d cuBLAS warm-up skipped (no scratch)\n", dev_);
        }
        if (wa != nullptr) cudaFree(wa);
        if (wb != nullptr) cudaFree(wb);
        if (wc != nullptr) cudaFree(wc);
        if (wws != nullptr) cudaFree(wws);
    }
    S->mq = std::make_unique<mmq::Context>();
    if (prefill_stable() && !mmq::set_whole_tiles(true))
        std::fprintf(stderr, "glm prefill: stable expert products (whole MMQ tiles, no light kernels: the same prompt "
                             "gives the same bits whatever the expert cache holds)\n");
    // an event that did not create (a GPU the expert pool filled) stays null and the prompt runs token by token:
    // the staging below records and waits on every one of them, and a null event there is no event at all
    bool events_ok = true;
    const auto create_event = [&](cudaEvent_t& e, unsigned flags) {
        if (events_ok && cudaEventCreateWithFlags(&e, flags) != cudaSuccess) {
            e = nullptr;
            events_ok = false;
        }
    };
    for (int b = 0; b < PrefillState::NG; ++b) {
        create_event(S->ev_ready[b], cudaEventDisableTiming);
        create_event(S->ev_free[b], cudaEventDisableTiming);
    }
    for (auto& e : S->ev_land) create_event(e, cudaEventDisableTiming);
    create_event(S->ev_hop, cudaEventDisableTiming);
    for (int i = 0; i < 2; ++i) {
        create_event(S->ev_hop_done[i], cudaEventDisableTiming);
        create_event(S->ev_emb[i], cudaEventDisableTiming);
    }
    static const bool kv_prefetch = [] {
        const char* v = getenv("MAYA_GLM_KV_PREFETCH");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (kv_ != nullptr && has_dsa && kv_prefetch) {   // (no side stream: the stage copies on the compute stream)
        if (cudaStreamCreateWithFlags(&S->kv_ss, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            S->kv_ss = nullptr;
        }
        create_event(S->kv_ready, cudaEventDisableTiming);
        create_event(S->kv_free, cudaEventDisableTiming);
    }
    if (S->NP > 0) {
        S->ev_pdone.assign((size_t) (S->NP + PrefillState::kPreEv - 1) / PrefillState::kPreEv, nullptr);
        for (auto& e : S->ev_pdone) create_event(e, cudaEventDisableTiming);
        create_event(S->ev_pready, 0);   // (timed, flags 0: the controller reads when the copies landed)
        create_event(S->ev_pstart, 0);
        create_event(S->ev_pfree, cudaEventDisableTiming);
    }
    if (!events_ok) {
        cudaGetLastError();
        std::fprintf(stderr, "glm prefill: CUDA%d staging events did not create - token by token\n", dev_);
        prefill_destroy();
        return true;
    }
    S->last_cnt.assign((size_t) g.n_layers, {});
    S->trace = getenv("MAYA_GLM_PREFILL_TRACE") != nullptr;
    if (S->trace) {
        S->tr.resize((size_t) g.n_layers);
        for (auto& t : S->tr)
            for (cudaEvent_t* e : {&t.start, &t.plan, &t.pre, &t.c1, &t.end}) cudaEventCreate(e);
    }
    {
        const char* v = getenv("MAYA_GLM_PREFILL_STAGES");
        S->stages = v == nullptr || std::atoi(v) != 0;
        if (S->stages) {   // (a create that fails leaves the event null and the line's sums read -1)
            for (cudaEvent_t* e : {&S->sev_a, &S->sev_b, &S->sev_h0, &S->sev_h1}) cudaEventCreate(e);
            std::fprintf(stderr, "glm prefill: CUDA%d the chunk stage line is on (MAYA_GLM_PREFILL_STAGES=0 "
                                 "silences it)\n", dev_);
        }
    }
    std::fprintf(stderr, "glm prefill: CUDA%d chunks of %d tokens (--prefill %s; mixer sub-batches of %d), borrowing "
                         "%.0f MB of the expert pool while a prompt runs (activations %.0f, weight scratch %.0f, expert "
                         "staging %.0f, prestage %.0f: %d experts); disk landing ring %d experts (%.0f MB pinned)\n",
                 dev_, S->T, S->mode.c_str(),
                 mixer_sub((size_t) S->T, g, has_kda, has_dsa, has_dense, has_moe, S->max_pools, S->sub_env, exl3_),
                 (double) S->borrow_bytes / 1048576.0, (double) arena_bytes / 1048576.0,
                 (double) (w16_elems * 2 + w32_elems * 4) / 1048576.0, (double) S->gbuf_bytes / 1048576.0,
                 (double) S->pbuf_bytes / 1048576.0, S->NP, S->nland, (double) S->nland * (double) gstride / 1048576.0);
    return true;
}

size_t Glm5Model::prefill_borrow_bytes() const { return pf_ ? pf_->borrow_bytes : 0; }

// The real pool is sized after pinned staging and cuBLAS warm-up. Reprice the chunk before its device buffers bind.
size_t Glm5Model::prefill_fit_pool(int per) {
    PrefillState* S = pf_;
    S->measured_per = per;   // prefill_settle's 85% cap must use this same pool
    const auto fit = S->choose(S->lend_pct);
    if (fit.chunk == 0) {
        std::fprintf(stderr, "glm prefill: CUDA%d the pool (%d slots/layer) can lend %zu MiB, --prefill %s needs "
                             "at least %zu MiB - token by token\n", dev_, per, fit.loan >> 20,
                     S->mode.c_str(), fit.bytes >> 20);
        prefill_destroy();
        return 0;
    }
    if (fit.chunk < S->T) {
        const std::string why = "--prefill auto, " + std::to_string(S->T) + " exceeded the measured pool loan, " +
                                std::to_string(fit.bytes >> 20) + " of " + std::to_string(fit.loan >> 20) + " MiB";
        prefill_cap(fit.chunk, why.c_str());   // resize the pinned embedding and inter-part staging too
        if (pf_ == nullptr) return 0;          // pinning failed: prefill_cap already destroyed the prompt path
    }
    if (fit.prestage != S->NP)
        std::fprintf(stderr, "glm prefill: CUDA%d prestage buffer %d -> %d experts (what the pool can lend)\n",
                     dev_, S->NP, fit.prestage);
    S->NP = fit.prestage;
    S->pbuf_bytes = (size_t) S->NP * S->gstride;
    S->borrow_bytes = fit.bytes;
    return fit.bytes;
}

bool Glm5Model::prefill_bind(uint8_t* region, size_t bytes, std::string& err) {
    PrefillState* S = pf_;
    if (S == nullptr) return true;
    if (bytes < S->borrow_bytes) {
        err = "glm prefill: the lendable tail (" + std::to_string(bytes >> 20) + " MB) is smaller than the prompt path (" +
              std::to_string(S->borrow_bytes >> 20) + " MB)";
        return false;
    }
    S->region = region;
    S->region_bytes = bytes;
    if (!prefill_carve(S->T)) {
        err = "glm prefill: the layout of a chunk of " + std::to_string(S->T) +
              " tokens does not fit the lendable region (" + std::to_string((bytes >> 20)) + " MB)";
        return false;
    }
    return true;
}

// a chunk of T tokens' device buffers: {the rows kept across a layer (and KV streaming's staging copy, kv_stage bytes),
// the largest of the mixers' / FFN's / NextN cache fill's scratch} - the layout prefill_carve lays out
static std::pair<size_t, size_t> chunk_bytes(const Glm5Geometry& g, size_t T, bool has_kda, bool has_dsa,
                                             bool has_dense, bool has_moe, int max_pools, int sub_env, bool mtp,
                                             size_t kv_stage, bool exl3 = false) {
    const size_t E = (size_t) g.n_embd;
    Carve a;
    a.take<float>(T * 4 * E);                    // R
    a.take<float>(T * E);                        // x
    a.take<uint16_t>(T * E);                     // x16
    a.take<float>(T * E);                        // mixer
    if (!alias_mf_on()) a.take<float>(T * E);    // ffn
    a.take<float>(T * 4);
    a.take<float>(T * 4);
    a.take<float>(T * 16);
    a.take<float>(T);
    a.take<float>(T * 24);
    a.take<int>(T * (size_t) g.n_exp_used + mmq::IDS_PAD);   // iota (MMQ reads whole tiles of ids past its last row)
    if (has_dsa && g.arch == GlmArch::GlmDsa) a.take<uint8_t>(glmpf::keep_bytes(g, T, max_pools));   // glm-dsa B9.3
    a.take<uint8_t>(kv_stage);
    size_t uni = 0;
    const size_t ts = std::min<size_t>(T, mixer_sub(T, g, has_kda, has_dsa, has_dense, has_moe, max_pools, sub_env, exl3));
    if (has_kda) { Carve k; carve_kda(k, ts, g); uni = std::max(uni, k.off); }
    if (has_dsa) { Carve d; carve_dsa(d, ts, g, max_pools); uni = std::max(uni, d.off); }
    if (has_dense) { Carve d; carve_dense(d, ts, g); uni = std::max(uni, d.off); }
    if (has_moe) { Carve m; carve_moe(m, T, (size_t) shexp_sub(sub_env), g, exl3); uni = std::max(uni, m.off); }
    // the NextN block's cache fill (the last half) carves 4 n_embd + 1.5 n_embd rows of its own
    if (mtp) uni = std::max(uni, T * (size_t) (6 * g.n_embd + g.kv_lora + 2 * g.idx_key) * 4 + 8 * 256);
    return {a.off, uni};
}

Glm5Model::PinnedPrompt Glm5Model::prefill_pinned() const {
    const PrefillState* S = pf_;
    if (S == nullptr) return {};
    const size_t T = (size_t) S->T, E = (size_t) g_.n_embd;
    PinnedPrompt p;
    p.staging = T * E * sizeof(float) + (S->gpin != nullptr ? (size_t) S->nland * S->gstride : 0);
    p.hop = (size_t) 2 * T * 4 * E * sizeof(float);
    return p;
}

std::pair<size_t, size_t> Glm5Model::prefill_bytes_for(size_t T, size_t kv_stage) const {
    const PrefillState* S = pf_;
    // (the whole stage: the first sequence's, the longest context, fixed at load - what the chunk is sized with)
    if (kv_stage == SIZE_MAX) kv_stage = (size_t) kv_stage_bytes_;
    return chunk_bytes(g_, T, S->has_kda, S->has_dsa, S->has_dense, S->has_moe, S->max_pools, S->sub_env, mtp_il_ >= 0,
                       kv_stage, exl3_);
}


// what a part with these layers lends the prompt path for a chunk of T tokens, its prestage buffer aside (the split
// search's startability gate: prefill_setup's layout without a PrefillState)
size_t glm_prefill_lend_bytes(const Glm5Geometry& g, size_t T, bool has_kda, bool has_dsa, bool has_dense,
                              bool has_moe, bool mtp, int64_t max_ctx, size_t gstride, size_t kv_stage) {
    const int max_pools = (int) std::max<int64_t>(1, max_ctx / g.idx_kpool);
    int sub_env = 0;
    if (const char* v = getenv("MAYA_GLM_PREFILL_SUB")) sub_env = std::clamp(std::atoi(v), 16, 8192);
    const auto pu = chunk_bytes(g, T, has_kda, has_dsa, has_dense, has_moe, max_pools, sub_env, mtp, kv_stage);
    const auto ws = weight_scratch(g, has_dsa);
    const size_t gbuf = has_moe ? glmd::mmq_group_ring_bytes(Glm5Model::PrefillState::NG, Glm5Model::PrefillState::GE,
                                                            gstride) : 0;
    return prefill_layout_bytes(pu.first + pu.second, ws.first, ws.second, kPfWorkspace, gbuf);
}

// the prompt path's device buffers for chunks of T tokens, carved from the start of the lendable region; returns the
// bytes that layout uses (a short prompt borrows - and evicts - only that much of the pool's tail), or false when the
// layout does not fit the region (the caller reads the prompt in smaller chunks)
bool Glm5Model::prefill_carve(int Tn, int64_t end) {
    PrefillState* S = pf_;
    const Glm5Geometry& g = g_;
    const size_t T = (size_t) Tn, E = (size_t) g.n_embd;
    S->sub = mixer_sub(T, g, S->has_kda, S->has_dsa, S->has_dense, S->has_moe, S->max_pools, S->sub_env, exl3_);
    S->sub_kda = S->sub;
    S->sub_dense = S->sub;
    // KV streaming: the stage holds the positions up to the prompt's end (whole pages), not the whole context - at 1M
    // positions the whole one is 1 GB a part, which every prompt would take from the expert pool
    size_t stage = (size_t) kv_stage_bytes_;
    if (stage > 0 && end >= 0 && kv_ != nullptr) {
        const int64_t pg = kv_->page, rows = std::min<int64_t>((int64_t) kv_->n_blocks * pg, (end + pg - 1) / pg * pg);
        stage = std::min(stage, (size_t) rows * (size_t) (kv_->row_bytes + kv_->kpe_row_bytes));
    }
    S->kv_stage_rows = kv_ != nullptr && stage > 0 ? (int64_t) (stage / (size_t) (kv_->row_bytes + kv_->kpe_row_bytes)) : 0;
    int cp = S->max_pools;
    if (compact_dsa_on() && end >= 0 && g.idx_kpool > 0) {
        const int64_t need_p = (end + g.idx_kpool - 1) / g.idx_kpool;
        const int64_t aligned = ((need_p + 63) / 64) * 64;
        cp = (int) std::clamp<int64_t>(aligned, 64, S->max_pools);
    }
    S->cur_pools = cp;
    auto [pers, uni] = chunk_bytes(g_, T, S->has_kda, S->has_dsa, S->has_dense, S->has_moe, S->cur_pools,
                                   S->sub_env, mtp_il_ >= 0, stage, exl3_);
    // Ensure S->uni fits 2-step compact KDA (T/2, ~226.5 MB at T=3072) so KDA runs 2x1536 instead of 3x1024/6x512!
    if (compact_dsa_on() && S->has_kda && g_.arch != GlmArch::GlmDsa && T >= 1024) {
        const size_t half_t = (T + 1) / 2;
        const size_t DI = (size_t) g.d_inner();
        const size_t kda_half_need = 3 * half_t * DI * 4 + 3 * half_t * DI * 2 + 4096;
        if (kda_half_need > uni && kda_half_need <= uni + (size_t) 96 * 1048576) uni = kda_half_need;
    }
    static const bool sub_grow_on = [] {
        const char* v = getenv("MAYA_GLM_PREFILL_SUB_GROW");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (sub_grow_on && S->has_kda) {
        int ts = S->sub;
        const int cands[] = {1024, 1536, 2048, 3072, 4096};
        for (int t2 : cands) {
            if (t2 <= ts || (size_t) t2 > T) continue;
            Carve k;
            carve_kda(k, (size_t) t2, g);
            if (k.off <= uni) ts = t2;
        }
        S->sub_kda = ts;
    }
    if (S->sub_env == 0 && (sub_grow_on || v100_cur_wmma_on()
#if defined(MAYA_USE_HIP)
                            || true
#endif
                            )) {
        if (S->has_kda && S->sub_kda == S->sub) {
            int ts = S->sub;
            for (int t2 = 2 * ts; t2 <= 4096 && (size_t) t2 <= T; t2 *= 2) {
                Carve k;
                carve_kda(k, (size_t) t2, g);
                if (k.off > uni) break;
                ts = t2;
            }
            S->sub_kda = ts;
        }
        if (S->has_dense) {
            int ts = S->sub;
            for (int t2 = 2 * ts; t2 <= 4096 && (size_t) t2 <= T; t2 *= 2) {
                Carve d;
                carve_dense(d, (size_t) t2, g);
                if (d.off > uni) break;
                ts = t2;
            }
            S->sub_dense = ts;
        }
    }
    S->w16_elems = (Tn > std::min({S->sub, S->sub_kda, S->sub_dense}) || Tn > S->sh_sub()) ? S->w16_max_elems
                                                                                           : S->w16_base_elems;
    Carve c{S->region};
    S->arena = c.take<uint8_t>(pers + uni);
    S->w16 = c.take<uint16_t>((size_t) S->w16_elems);
    S->w32 = c.take<float>((size_t) S->w32_elems);
    S->ws = c.take<uint8_t>(S->ws_bytes);
    S->gbuf = S->gbuf_bytes ? c.take<uint8_t>(S->gbuf_bytes) : nullptr;
#if defined(MAYA_USE_HIP)
    const bool skip_pbuf = fast_ != nullptr && fast_->helper.pf_ready();
#else
    constexpr bool skip_pbuf = false;
#endif
    S->pbuf = S->pbuf_bytes && Tn >= kPreMinT && !skip_pbuf ? c.take<uint8_t>(S->pbuf_bytes) : nullptr;   // (a short prompt: none)
    Carve a{S->arena};
    S->R = a.take<float>(T * 4 * E);
    S->x = a.take<float>(T * E);
    S->x16 = a.take<uint16_t>(T * E);
    S->mixer = a.take<float>(T * E);
    S->ffn = alias_mf_on() ? S->mixer : a.take<float>(T * E);
    S->pre = a.take<float>(T * 4);
    S->post = a.take<float>(T * 4);
    S->comb = a.take<float>(T * 16);
    S->ss = a.take<float>(T);
    S->mix = a.take<float>(T * 24);
    S->iota = a.take<int>(T * (size_t) g.n_exp_used + mmq::IDS_PAD);   // (see mmq::IDS_PAD)
    S->dsa_keep = S->has_dsa && g.arch == GlmArch::GlmDsa ? a.take<uint8_t>(glmpf::keep_bytes(g, T, S->max_pools)) : nullptr;   // glm-dsa B9.3
    S->kv_stage = stage > 0 ? a.take<uint8_t>(stage) : nullptr;
    S->uni = S->arena + a.off;
    S->uni_bytes = uni;
    blas_ck(cublasSetWorkspace(S->blas, S->ws, S->ws_bytes), "set workspace");
    S->T_bound = Tn;
    S->need = c.off;
    // A test hook: MAYA_PREALLOC_FAIL=<tokens> makes the layout of a request's chunk bigger than that fail (the
    // startup's layout is not touched), so the recovery (the prompt is read again with a smaller chunk) can be
    // checked.
    static const int64_t fail_above = [] {
        const char* v = std::getenv("MAYA_PREALLOC_FAIL");
        return v ? std::atoll(v) : 0;
    }();
    if (fail_above > 0 && end >= 0 && (int64_t) Tn > fail_above) {
        std::fprintf(stderr, "glm prefill: CUDA%d the layout of %d tokens does not fit (MAYA_PREALLOC_FAIL)\n", dev_,
                     Tn);
        return false;
    }
    if (S->region != nullptr && S->need > S->region_bytes) {
        std::fprintf(stderr, "glm prefill: CUDA%d the layout needs %zu bytes of a %zu-byte loan\n", dev_, S->need,
                     S->region_bytes);
        return false;
    }
    return true;
}

// The pool's tail -> the prompt path: every lendable slot's expert leaves VRAM (it is only on disk until the decode
// fetches it again), a spare there leaves the spare table, and the device tables learn it before any prompt work.
bool Glm5Model::prefill_lend(std::string& err) {
    FastState* F = fast_;
    PrefillState* S = pf_;
    if (F == nullptr || S == nullptr || S->lent) return true;
    cudaSetDevice(dev_);
    // The MMQ kernels' scratch (their stream-k fixup tiles, allocated through ggml_cuda_pool) rides in the loan: the
    // lending frees kMmqSlab bytes past this layout's need and [need, need + kMmqSlab) is where the pool's buffers
    // live.  It costs no cudaMalloc - and on a card whose free VRAM is a few MB by the time a chunk runs (measured:
    // CUDA1 wanting 1.2 MB with 3.4 MB of 7,707 MB left) that cudaMalloc is what aborted the engine mid-prompt.
    //
    // kMmqSlab is a bound, not a guess.  mmq.cuh allocates block_nums_stream_k.x * J*I floats for the stream-k fixup
    // only when the problem is a poor tile fit, and then block_nums_stream_k.x is nsm (30/28 here), never ntiles_dst
    // (a perfect fit needs no fixup at all) - so a buffer is at most nsm * J * I * 4 with J from its 8..128 search,
    // i.e. 2 MB, whatever the chunk is.  The pool rounds those to size classes (128 KB .. 2 MB), so a chunk's
    // products - gate/up and down here - hold ~4 MB each: 16 MB covers them with room for a third.  Lending the few
    // slots that pay for it is the cheap side of the trade: those experts go to the RAM tier and come back as spares,
    // while a VRAM reserve big enough to matter on CUDA1 (it lends 3021 MB of a 3048 MB maximum) would halve its
    // chunk - which is exactly what the flatten-to-smallest rule then spreads to all four parts.
    const uint64_t dropped_before = S->dropped;
    size_t mmq_slab = exl3_ ? 0 : kMmqSlab;
#if defined(MAYA_HIP_PREFILL_FUSED)
    if (F->helper.pf_ready()) {
        bool all_fused = true;
        for (int il = l0_; il < l1_; ++il) {
            const auto& ly = F->L[(size_t) il];
            if (ly.moe && !experts_fused(g_, ly.gu_type, ly.d_type)) {
                all_fused = false;
                break;
            }
        }
        if (all_fused) mmq_slab = 0;
    }
#endif
    if (!lend_tail(S->need + mmq_slab, S->moved, S->dropped, err)) return false;
    {
        const size_t base = (size_t) (S->region + S->need);
        const size_t end = std::min((size_t) (S->region + S->need + mmq_slab), F->lend_end);
        const size_t nbytes = end > base ? end - base : 0;
        mmq::pool_slab(dev_, nbytes > 0 ? (void*) base : nullptr, nbytes);
        static bool said[8] = {};
        if (dev_ >= 0 && dev_ < 8 && !said[dev_]) {
            said[dev_] = true;
            std::fprintf(stderr,
                         "glm prefill: CUDA%d the MMQ scratch pool has %.1f MB of the loan (%.1f MB past the layout's "
                         "need; %llu experts more lent for it)\n",
                         dev_, (double) nbytes / 1048576.0, (double) kMmqSlab / 1048576.0,
                         (unsigned long long) (S->dropped - dropped_before));
        }
    }
    // the borrowed memory holds expert bytes: what the prompt path reads before writing is set up again
    mmq::iota(S->iota, (int64_t) S->T_bound * g_.n_exp_used + mmq::IDS_PAD, F->cs);
    for (int b = 0; b < PrefillState::NG; ++b) cudaEventRecord(S->ev_free[b], F->cs);
    if (S->ev_pfree) cudaEventRecord(S->ev_pfree, F->cs);
    S->pre_layer = -1;
    if (!glmfast::cuda_ok(cudaStreamSynchronize(F->cs), "glm prefill lend", err)) return false;
    S->lent = true;
    return true;
}

// The on-demand vision encoder (serve VLEND): the whole tail is emptied the same way and its memory freed, so the
// encoder's process can allocate it; the prompt path waits (token by token) until vision_reclaim gives it back.
bool Glm5Model::vision_lend(size_t& bytes, std::string& err) {
    FastState* F = fast_;
    bytes = 0;
    if (F == nullptr || !vis_lend_ok_) {
        err = "this engine has no pool tail to lend to the vision encoder";
        return false;
    }
    if (vis_lent_) {
        bytes = F->xpool_bytes;
        return true;
    }
    cudaSetDevice(dev_);
    uint64_t moved = 0, dropped = 0;
    if (!lend_tail(F->xpool_bytes, moved, dropped, err)) return false;
    cudaFree(F->xpool);
    F->xpool = nullptr;
    for (auto& P : F->lp) P.xbase = nullptr;
    vis_lent_ = true;
    bytes = F->xpool_bytes;
    std::fprintf(stderr, "glm fast: CUDA%d %.2f GB lent to the vision encoder (%llu experts moved to colder slots, "
                         "%llu dropped)\n", dev_, (double) bytes / 1073741824.0, (unsigned long long) moved,
                 (unsigned long long) (dropped - moved));
    return true;
}

size_t Glm5Model::vision_lend_bytes() const { return fast_ != nullptr && vis_lend_ok_ ? fast_->xpool_bytes : 0; }

// ... and back once the encoder has ended: the tail is allocated again (false while the memory is still taken) and
// its slots are free - the decode's misses refill them
bool Glm5Model::vision_reclaim(std::string& err) {
    FastState* F = fast_;
    if (F == nullptr || !vis_lent_) return true;
    cudaSetDevice(dev_);
    if (glmd::mmq_malloc((void**) &F->xpool, F->xpool_bytes) != 0) {   // glm-dsa B15.2: zeroed, 512-B tail
        cudaGetLastError();
        F->xpool = nullptr;
        err = "the pool's tail is not free yet";
        return false;
    }
    uint8_t* b = F->xpool;
    for (int il = l0_; il < lt_; ++il) {
        if (!F->L[(size_t) il].moe) continue;
        auto& P = F->lp[(size_t) il];
        P.xbase = b;
        b += (size_t) (P.n - P.n_main) * P.stride;
    }
    if (pf_ != nullptr && !prefill_bind(F->xpool, F->xpool_bytes, err)) return false;
    {
        std::lock_guard<std::mutex> lk(F->mu);
        for (int il = l0_; il < lt_; ++il) {
            auto& P = F->lp[(size_t) il];
            for (int s = P.n_main; s < P.n; ++s)
                if (P.st[(size_t) s] == FastState::kLent) P.st[(size_t) s] = FastState::kFree;
        }
    }
    vis_lent_ = false;
    std::fprintf(stderr, "glm fast: CUDA%d the vision encoder's %.2f GB are back in the expert pool\n", dev_,
                 (double) F->xpool_bytes / 1073741824.0);
    return true;
}

// The tail's slots below xpool + limit leave the decode: a resident expert takes the slot of a colder main-slot
// resident (a device copy) or goes; a spare there leaves the spare table; the slots are kLent after this.
bool Glm5Model::lend_tail(size_t limit, uint64_t& moved, uint64_t& dropped, std::string& err) {
    FastState* F = fast_;
    // Drain any in-flight peer-mailbox decode work on Halo's peer_stream_ before prefill uses Halo's stream_ or lends VRAM.
    F->helper.peer_sync();
    // background moves in flight land first and no new ones start (fast_boundary step 5): a slot with a copy on its
    // way would otherwise be lent under it
    F->bg_hold = true;
    // Retire metadata as well as DMA. With the hold set, the boundary cannot start replacement moves.
    if (!glmfast::cuda_ok(cudaStreamSynchronize(F->copy), "glm lending copies", err) || !fast_boundary(err))
        return false;
    if (!F->bg.empty() || !F->draining.empty()) {
        err = "glm lending: tier moves were not retired";
        return false;
    }
    const int NE = g_.n_expert;
    F->lend_end = (size_t) F->xpool + F->xpool_bytes;   // narrowed below to the first slot the lending keeps
    {
        std::lock_guard<std::mutex> lk(F->mu);
        int nu = 0;
        bool ok = true;
        const auto flush = [&]() {
            if (nu == 0 || !ok) return;
            ok = glmfast::cuda_ok(cudaMemcpyAsync(F->upd_key_d, F->upd_key_h, (size_t) nu * sizeof(int),
                                                  cudaMemcpyHostToDevice, F->cs), "glm lending keys", err) &&
                 glmfast::cuda_ok(cudaMemcpyAsync(F->upd_val_d, F->upd_val_h,
                                                  (size_t) nu * sizeof(unsigned long long), cudaMemcpyHostToDevice,
                                                  F->cs), "glm lending values", err);
            if (ok) {
                gf::tab_update(F->tab, F->upd_key_d, F->upd_val_d, nu, F->cs);
                ok = glmfast::cuda_ok(cudaGetLastError(), "glm lending table update", err);
            }
            const cudaError_t e = cudaStreamSynchronize(F->cs);   // pinned sources may now be reused
            if (ok) ok = glmfast::cuda_ok(e, "glm lending table sync", err);
            nu = 0;
        };
        // (every key is edited at most once here, so a batch never carries two values for one key)
        const auto upd = [&](size_t k, unsigned long long v) {
            if (!ok) return;
            if (nu == FastState::kMaxUpd) flush();
            if (!ok) return;
            F->upd_key_h[nu] = (int) k;
            F->upd_val_h[nu] = v;
            ++nu;
        };
        // MAYA_GLM_LEND_DROP=1: drop the lent slots' experts as before (instead of moving them, below)
        static const bool lend_drop = getenv("MAYA_GLM_LEND_DROP") != nullptr;
        // an expert that leaves VRAM here goes to the RAM tier when it has room (a free slot, else a colder entry):
        // the decode after the prompt then finds it in RAM, not on disk (with the experts all in VRAM - a split
        // across many GPUs - the RAM tier holds little else, and every lent expert was a ~20 ms disk read back)
        std::vector<char> parked;   // (keys parked by this lending: never its victims - one table edit per key)
        const auto park = [&](int il, int s, int key) -> bool {
            if (lend_drop || F->layer_rc[(size_t) il] < 0) return false;
            if (F->ram_of[(size_t) key] >= 0) return true;   // already in RAM tier (e.g. integrated helper alias)
            if (parked.empty()) parked.assign(F->cnt.size(), 0);
            auto& R = F->rc[(size_t) F->layer_rc[(size_t) il]];
            int rs = -1;
            for (int s2 = 0; s2 < R.n && rs < 0; ++s2)
                if (R.st[(size_t) s2] == FastState::kRFree) rs = s2;
            if (rs < 0) {
                // the victim: a RAM-tier expert of a lower LFU count - and on EQUAL counts the one a route used less
                // recently (MAYA_GLM_LEND_PARK_LRU=0: strictly lower only, as before).  The counts age (all halve every
                // 32768 routing events), so most sit at the same small value, often 0, and the strict rule picked badly:
                // Maya-S24, one V100, 512 tokens after a fresh 24K prompt (the run's second lend), two rounds each, disk
                // reads 520-578 -> 309-317, of them the lend's RAM victims 392-465 -> 208-213; decode 31.6-32.5 ->
                // 33.1-33.3 tok/s, VRAM hits 72.2-74.0 -> 73.7-74.5 %
                static const bool lru_ties = getenv("MAYA_GLM_LEND_PARK_LRU") == nullptr ||
                                             std::atoi(getenv("MAYA_GLM_LEND_PARK_LRU")) != 0;
                // ... and on equal recency too (the first prompt after a load: every count and tick alike, 30 of 450 lent
                // experts parked) the one of the lower long-term usage (the profile the warm-up placed them by)
                const auto use = [&](int k) { return F->usage.empty() ? 0u : F->usage[(size_t) k]; };
                uint32_t bc = F->cnt[(size_t) key], bu = use(key);
                uint64_t bt = F->lp[(size_t) il].tick[(size_t) s];
                for (int s2 = 0; s2 < R.n; ++s2) {
                    if (R.st[(size_t) s2] != FastState::kRHold || parked[(size_t) R.key[(size_t) s2]]) continue;
                    const int k2 = R.key[(size_t) s2];
                    const uint32_t c = F->cnt[(size_t) k2], u = use(k2);
                    const uint64_t t = R.tick[(size_t) s2];
                    if (c < bc || (lru_ties && c == bc && (t < bt || (t == bt && u < bu)))) {
                        bc = c;
                        bt = t;
                        bu = u;
                        rs = s2;
                    }
                }
                if (rs < 0) return false;
                const int old = R.key[(size_t) rs];
                upd(F->rtab_key((size_t) old), 0ull);
                F->ram_of[(size_t) old] = -1;
                F->left[(size_t) old] = 4;
                ++F->diag_lend_evict;
            }
            // on the compute stream: the prompt's work behind it cannot overwrite the slot before the copy read it
            if (!glmfast::cuda_ok(cudaMemcpyAsync(R.slot((size_t) rs),
                                                   F->lp[(size_t) il].slot_ptr(s), F->L[(size_t) il].blob,
                                                   cudaMemcpyDeviceToHost, F->cs), "glm lending park", err)) {
                ok = false;
                return false;
            }
            R.key[(size_t) rs] = key;
            R.tick[(size_t) rs] = F->clock;
            R.st[(size_t) rs] = FastState::kRHold;
            F->ram_of[(size_t) key] = rs;
            parked[(size_t) key] = 1;
            upd(F->rtab_key((size_t) key), (unsigned long long) (R.slot((size_t) rs)));
            ++F->diag_lend_park;
            return true;
        };
        for (int il = l0_; il < lt_; ++il) {
            if (!F->L[(size_t) il].moe) continue;
            auto& P = F->lp[(size_t) il];
            // the layer's main-slot residents, coldest first: a lent slot's expert moves over the coldest one that is
            // colder than it (a device copy) - the prompt costs the decode its coldest experts, not whichever sat in
            // the borrowed tail (a chat turn used to drop up to ~145 warm experts to disk)
            std::vector<std::pair<uint64_t, int>> cold;   // (count << 32 | recency rank, slot)
#if defined(MAYA_USE_HIP)
            const bool skip_reloc = lend_drop || F->helper.integrated();
#else
            const bool skip_reloc = lend_drop;
#endif
            if (!skip_reloc)
                for (int s = 0; s < P.n_main; ++s)
                    if (P.st[(size_t) s] == FastState::kResident && P.key[(size_t) s] >= 0)
                        cold.push_back({(uint64_t) F->cnt[(size_t) il * NE + P.key[(size_t) s]], s});
            std::sort(cold.begin(), cold.end(), [&](const auto& a, const auto& b) {
                return a.first != b.first ? a.first < b.first : P.tick[(size_t) a.second] < P.tick[(size_t) b.second];
            });
            size_t ci = 0;
            for (int s = P.n_main; s < P.n; ++s) {
                // a slot past the bytes this lending uses (a prompt's layout) stays with the decode
                if (P.slot_ptr(s) >= F->xpool + limit) {
                    // ... and it is the first live byte of this layer's tail: what precedes it is a loan nobody uses
                    F->lend_end = std::min(F->lend_end, (size_t) P.slot_ptr(s));
                    continue;
                }
                char& st = P.st[(size_t) s];
                if (st == FastState::kResident && P.key[(size_t) s] >= 0) {
                    const int key = il * NE + P.key[(size_t) s];
                    static const bool lru_ties = getenv("MAYA_GLM_LEND_PARK_LRU") == nullptr ||
                                                 std::atoi(getenv("MAYA_GLM_LEND_PARK_LRU")) != 0;
                    if (ci < cold.size() &&
                        (cold[ci].first < (uint64_t) F->cnt[(size_t) key] ||
                         (lru_ties && cold[ci].first == (uint64_t) F->cnt[(size_t) key] &&
                          P.tick[(size_t) cold[ci].second] < P.tick[(size_t) s]))) {
                        const int v = cold[ci++].second;   // the coldest: it goes, this expert takes its slot
                        const int vkey = il * NE + P.key[(size_t) v];
                        const bool parked = park(il, v, vkey);   // (read before the copy below overwrites the slot)
                        if (!ok || !glmfast::cuda_ok(cudaMemcpyAsync(P.slot_ptr(v), P.slot_ptr(s),
                                                                     F->L[(size_t) il].blob, cudaMemcpyDeviceToDevice,
                                                                     F->cs), "glm lending relocation", err))
                            return false;
                        upd(F->tab_key((size_t) vkey), 0ull);
                        F->slot_of[(size_t) vkey] = -1;
                        if (!parked) F->left[(size_t) vkey] = 3;
                        upd(F->tab_key((size_t) key), (unsigned long long) P.slot_ptr(v));
                        F->slot_of[(size_t) key] = v;
                        P.key[(size_t) v] = P.key[(size_t) s];
                        P.tick[(size_t) v] = P.tick[(size_t) s];
                        ++moved;
                    } else {
                        upd(F->tab_key((size_t) key), 0ull);
                        F->slot_of[(size_t) key] = -1;
                        if (!park(il, s, key)) F->left[(size_t) key] = 3;
                        if (!ok) return false;
                    }
                    ++dropped;
                    ++F->diag_lend;
                } else if (st == FastState::kSpare) {
                    for (int j = 0; j < gf::kSpares; ++j)
                        if (P.spare[j] == s) {
                            P.spare[j] = -1;
                            upd(F->spare_key(il, j), 0ull);
                        }
                }
                P.key[(size_t) s] = -1;
                st = FastState::kLent;
            }
        }
        flush();
        if (!ok) return false;
        F->check_resident(l0_, lt_, NE);   // (a lent slot's expert left VRAM: the decode's routes wait and fetch again)
    }
    F->bg_hold = false;
    return true;
}

// ... and back: the slots are free again; the decode's boundaries hand them out as spares (misses refill them)
bool Glm5Model::prefill_return(std::string& err) {
    FastState* F = fast_;
    PrefillState* S = pf_;
    if (F == nullptr || S == nullptr || !S->lent) return true;
    cudaSetDevice(dev_);
    mmq::pool_slab(dev_, nullptr, 0);   // the region goes back to the decode's experts: the scratch's loan is over
    if (!glmfast::cuda_ok(cudaStreamSynchronize(F->cs), "glm return compute", err) ||
        !glmfast::cuda_ok(cudaStreamSynchronize(F->copy), "glm return copies", err) ||
        (S->kv_ss && !glmfast::cuda_ok(cudaStreamSynchronize(S->kv_ss), "glm return KV stage", err))) return false;
    S->kv_next = -1;   // (a prompt that ended early leaves a staged layer nobody waits for)
    std::lock_guard<std::mutex> lk(F->mu);
    for (int il = l0_; il < lt_; ++il) {
        auto& P = F->lp[(size_t) il];
        for (int s = P.n_main; s < P.n; ++s)
            if (P.st[(size_t) s] == FastState::kLent) P.st[(size_t) s] = FastState::kFree;
    }
    // Integrated helper: absorb any VRAM experts parked in RAM during lending so decode never falls back to CPU/PCIe.
    if (F->helper.integrated() && F->helper_owned_d != nullptr) {
        F->helper.peer_sync();
        bool changed = false;
        const int NE = g_.n_expert;
        for (int il = l0_; il < lt_; ++il) {
            const auto& ly = F->L[(size_t) il];
            if (!ly.moe || ly.exl3) continue;
            const int rc = F->layer_rc[(size_t) il];
            if (rc < 0) continue;
            auto& R = F->rc[(size_t) rc];
            for (int e = 0; e < NE; ++e) {
                const int key = il * NE + e;
                if (F->slot_of[(size_t) key] >= 0 || F->helper.owns(key)) continue;
                const int rs = F->ram_of[(size_t) key];
                if (rs < 0 || R.st[(size_t) rs] != FastState::kRHold) continue;
                if (R.stride > F->helper.available()) continue;
                if (F->helper.insert(key, R.slot((size_t) rs), ly.blob, R.stride, err)) {
                    R.st[(size_t) rs] = FastState::kRHelper;
                    changed = true;
                }
            }
        }
        if (changed) {
            if (!glmfast::cuda_ok(cudaMemcpy(F->helper_owned_d, F->helper.owners().data(), (size_t) F->n_keys,
                                             cudaMemcpyHostToDevice), "glm return helper ownership", err))
                return false;
            if (F->helper_ptr_d != nullptr) {
                std::vector<unsigned long long> hptrs;
                F->helper.fill_dev_ptrs(hptrs);
                if (!glmfast::cuda_ok(cudaMemcpy(F->helper_ptr_d, hptrs.data(),
                                                 (size_t) F->n_keys * sizeof(unsigned long long), cudaMemcpyHostToDevice),
                                      "glm return helper pointers", err))
                    return false;
            }
        }
#if defined(MAYA_USE_HIP)
        // Deterministically restore lent VRAM slots in static profile order before decode resumes so the
        // lead/helper expert partition never drifts across prompts, drafting modes, or async DMA timing.
        {
            int nu = 0;
            bool ok = true;
            const auto flush = [&] {
                if (!ok || nu == 0) return;
                if (!glmfast::cuda_ok(cudaMemcpyAsync(F->upd_key_d, F->upd_key_h, (size_t) nu * sizeof(int),
                                                      cudaMemcpyHostToDevice, F->copy), "glm return table keys", err) ||
                    !glmfast::cuda_ok(cudaMemcpyAsync(F->upd_val_d, F->upd_val_h, (size_t) nu * sizeof(unsigned long long),
                                                      cudaMemcpyHostToDevice, F->copy), "glm return table vals", err)) {
                    ok = false;
                    return;
                }
                gf::tab_update(F->tab, F->upd_key_d, F->upd_val_d, nu, F->copy);
                if (!glmfast::cuda_ok(cudaStreamSynchronize(F->copy), "glm return table sync", err)) ok = false;
                nu = 0;
            };
            const auto upd = [&](size_t k, unsigned long long v) {
                if (!ok) return;
                if (nu == FastState::kMaxUpd) flush();
                if (!ok) return;
                F->upd_key_h[nu] = (int) k;
                F->upd_val_h[nu] = v;
                ++nu;
            };
            bool copied = false;
            for (int il = l0_; il < lt_ && ok; ++il) {
                const auto& ly = F->L[(size_t) il];
                if (!ly.moe || ly.exl3) continue;
                const int rc = F->layer_rc[(size_t) il];
                if (rc < 0) continue;
                auto& P = F->lp[(size_t) il];
                auto& R = F->rc[(size_t) rc];
                std::vector<int> free_slots;
                for (int s = 0; s < P.n; ++s) {
                    if (P.st[(size_t) s] != FastState::kFree) continue;
                    bool took_spare = false;
                    for (int j = 0; j < gf::kSpares; ++j) {
                        if (P.spare[j] < 0) {
                            P.spare[j] = s;
                            P.st[(size_t) s] = FastState::kSpare;
                            P.key[(size_t) s] = -1;
                            upd(F->spare_key(il, j), (unsigned long long) P.slot_ptr(s));
                            took_spare = true;
                            break;
                        }
                    }
                    if (!took_spare) free_slots.push_back(s);
                }
                if (free_slots.empty()) continue;
                std::vector<int> cands;
                cands.reserve((size_t) NE);
                for (int e = 0; e < NE; ++e) {
                    const int key = il * NE + e;
                    if (F->slot_of[(size_t) key] >= 0) continue;
                    const int rs = F->ram_of[(size_t) key];
                    if (rs < 0 || (R.st[(size_t) rs] != FastState::kRHelper && R.st[(size_t) rs] != FastState::kRHold))
                        continue;
                    cands.push_back(e);
                }
                std::stable_sort(cands.begin(), cands.end(), [&](int a, int b) {
                    const uint32_t ua = F->usage.empty() ? 0u : F->usage[(size_t) (il * NE + a)];
                    const uint32_t ub = F->usage.empty() ? 0u : F->usage[(size_t) (il * NE + b)];
                    return ua != ub ? ua > ub : a < b;
                });
                const size_t nref = std::min(free_slots.size(), cands.size());
                for (size_t i = 0; i < nref && ok; ++i) {
                    const int s = free_slots[i];
                    const int e = cands[i];
                    const int key = il * NE + e;
                    const int rs = F->ram_of[(size_t) key];
                    if (!glmfast::cuda_ok(cudaMemcpyAsync(P.slot_ptr(s), R.slot((size_t) rs), ly.blob,
                                                          cudaMemcpyHostToDevice, F->copy), "glm return refill", err)) {
                        ok = false;
                        break;
                    }
                    P.st[(size_t) s] = FastState::kResident;
                    P.key[(size_t) s] = e;
                    P.tick[(size_t) s] = F->clock;
                    F->slot_of[(size_t) key] = s;
                    upd(F->tab_key((size_t) key), (unsigned long long) P.slot_ptr(s));
                    copied = true;
                }
            }
            flush();
            if (!ok) return false;
            if (copied && !glmfast::cuda_ok(cudaStreamSynchronize(F->copy), "glm return refill sync", err))
                return false;
        }
#endif
    }
    if (S->prof && !S->pacc.empty() && S->tokens >= 50000) {
        double tot = 0;
        for (auto& kv : S->pacc) tot += kv.second;
        std::fprintf(stderr, "glm prefill prof CUDA%d (%lld tokens, %.0f ms of stream time; waits on disk %.0f ms, plan %.0f ms host; disk experts used %llu, read %llu):\n",
                     dev_, (long long) S->tokens, tot, S->ms_disk, S->ms_plan,
                     (unsigned long long) S->staged_disk, (unsigned long long) S->disk_issued);
        std::vector<std::pair<double, std::string>> v;
        for (auto& kv : S->pacc) v.push_back({kv.second, kv.first});
        std::sort(v.rbegin(), v.rend());
        for (auto& e : v)
            std::fprintf(stderr, "  %-14s %9.1f ms  %5.1f%%  (%.3f ms/token)\n", e.second.c_str(), e.first,
                         100.0 * e.first / std::max(1e-9, tot), e.first / (double) std::max<int64_t>(1, S->tokens));
        std::fflush(stderr);
        S->pacc.clear();
        S->tokens = 0;
        S->ms_disk = 0;
        S->ms_plan = 0;
        S->staged_disk = 0;
        S->disk_issued = 0;
    }
    // MAYA_GLM_RETURN_RESTORE=1 (default on): when every MoE layer's VRAM pool can hold all experts + spares,
    // immediately DMA any lend-parked experts back from pinned host RAM so F->all_resident flips true before decode
    // token 1 (re-enabling moe_route_resident_kernel, shexp_ovl, kda_ovl, route_no_ring, and skip_wf on full cards).
    static const bool return_restore_on = [] {
        const char* v = getenv("MAYA_GLM_RETURN_RESTORE");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (return_restore_on && !F->all_in_vram && !F->helper.integrated()) {
        const int NE = g_.n_expert;
        bool pool_fits_all = true;
        for (int il = l0_; il < lt_ && pool_fits_all; ++il) {
            if (!F->L[(size_t) il].moe) continue;
            if (F->lp[(size_t) il].n < NE + gf::kSpares) pool_fits_all = false;
        }
        if (pool_fits_all) {
            int nu = 0;
            bool ok = true;
            const auto flush = [&] {
                if (!ok || nu == 0) return;
                if (!glmfast::cuda_ok(cudaMemcpyAsync(F->upd_key_d, F->upd_key_h, (size_t) nu * sizeof(int),
                                                      cudaMemcpyHostToDevice, F->copy), "glm return restore keys", err) ||
                    !glmfast::cuda_ok(cudaMemcpyAsync(F->upd_val_d, F->upd_val_h, (size_t) nu * sizeof(unsigned long long),
                                                      cudaMemcpyHostToDevice, F->copy), "glm return restore vals", err)) {
                    ok = false;
                    return;
                }
                gf::tab_update(F->tab, F->upd_key_d, F->upd_val_d, nu, F->copy);
                if (!glmfast::cuda_ok(cudaStreamSynchronize(F->copy), "glm return restore sync", err)) ok = false;
                nu = 0;
            };
            const auto upd = [&](size_t k, unsigned long long v) {
                if (!ok) return;
                if (nu == FastState::kMaxUpd) flush();
                if (!ok) return;
                F->upd_key_h[nu] = (int) k;
                F->upd_val_h[nu] = v;
                ++nu;
            };
            struct RelRam { int rc, rs, key; };
            std::vector<RelRam> rel_ram;
            int n_restored = 0;
            for (int il = l0_; il < lt_ && ok; ++il) {
                const auto& ly = F->L[(size_t) il];
                if (!ly.moe) continue;
                const int rc = F->layer_rc[(size_t) il];
                if (rc < 0) continue;
                auto& P = F->lp[(size_t) il];
                auto& R = F->rc[(size_t) rc];
                std::vector<int> free_slots;
                for (int s = 0; s < P.n; ++s) {
                    if (P.st[(size_t) s] != FastState::kFree) continue;
                    bool took_spare = false;
                    for (int j = 0; j < gf::kSpares; ++j) {
                        if (P.spare[j] < 0) {
                            P.spare[j] = s;
                            P.st[(size_t) s] = FastState::kSpare;
                            P.key[(size_t) s] = -1;
                            upd(F->spare_key(il, j), (unsigned long long) P.slot_ptr(s));
                            took_spare = true;
                            break;
                        }
                    }
                    if (!took_spare) free_slots.push_back(s);
                }
                if (free_slots.empty()) continue;
                size_t fi = 0;
                for (int e = 0; e < NE && fi < free_slots.size() && ok; ++e) {
                    const int key = il * NE + e;
                    if (F->slot_of[(size_t) key] >= 0) continue;
                    const int rs = F->ram_of[(size_t) key];
                    if (rs < 0 || R.st[(size_t) rs] != FastState::kRHold) continue;
                    const int s = free_slots[fi++];
                    if (!glmfast::cuda_ok(cudaMemcpyAsync(P.slot_ptr(s), R.slot((size_t) rs), ly.blob,
                                                          cudaMemcpyHostToDevice, F->copy), "glm return restore copy", err)) {
                        ok = false;
                        break;
                    }
                    P.st[(size_t) s] = FastState::kResident;
                    P.key[(size_t) s] = e;
                    P.tick[(size_t) s] = F->clock;
                    F->slot_of[(size_t) key] = s;
                    upd(F->tab_key((size_t) key), (unsigned long long) P.slot_ptr(s));
                    upd(F->rtab_key((size_t) key), 0ull);
                    rel_ram.push_back({rc, rs, key});
                    ++n_restored;
                }
            }
            flush();
            if (!ok) return false;
            if (n_restored > 0 && !glmfast::cuda_ok(cudaStreamSynchronize(F->copy), "glm return restore done", err))
                return false;
            for (const auto& rr : rel_ram) {
                auto& R = F->rc[(size_t) rr.rc];
                if (R.st[(size_t) rr.rs] == FastState::kRHold) {
                    R.st[(size_t) rr.rs] = FastState::kRFree;
                    R.key[(size_t) rr.rs] = -1;
                }
                if (F->ram_of[(size_t) rr.key] == rr.rs) F->ram_of[(size_t) rr.key] = -1;
            }
            if (n_restored > 0) {
                F->check_resident(l0_, lt_, NE);
                std::fprintf(stderr, "glm prefill: CUDA%d restored %d lent experts from RAM (all_resident=%d)\n",
                             dev_, n_restored, F->all_resident ? 1 : 0);
            }
        }
    }
    F->check_resident(l0_, lt_, g_.n_expert);
    S->lent = false;
    return true;
}

void Glm5Model::prefill_destroy() {
    PrefillState* S = pf_;
    if (S == nullptr) return;
    cudaSetDevice(dev_);
    if (fast_ && fast_->cs) cudaStreamSynchronize(fast_->cs);
    if (fast_ && fast_->copy) cudaStreamSynchronize(fast_->copy);
    if (S->prof && !S->pacc.empty()) {
        double tot = 0;
        for (auto& kv : S->pacc) tot += kv.second;
        std::fprintf(stderr, "glm prefill prof CUDA%d (%lld tokens, %.0f ms of stream time; waits on disk %.0f ms, plan %.0f "
                             "ms host; disk experts used %llu, read %llu):\n", dev_, (long long) S->tokens, tot, S->ms_disk,
                     S->ms_plan, (unsigned long long) S->staged_disk, (unsigned long long) S->disk_issued);
        std::vector<std::pair<double, std::string>> v;
        for (auto& kv : S->pacc) v.push_back({kv.second, kv.first});
        std::sort(v.rbegin(), v.rend());
        for (auto& e : v)
            std::fprintf(stderr, "  %-14s %9.1f ms  %5.1f%%  (%.3f ms/token)\n", e.second.c_str(), e.first,
                         100.0 * e.first / std::max(1e-9, tot), e.first / (double) std::max<int64_t>(1, S->tokens));
    }
    for (auto e : S->pev) cudaEventDestroy(e);
    for (auto& t : S->tr)
        for (cudaEvent_t e : {t.start, t.plan, t.pre, t.c1, t.end})
            if (e) cudaEventDestroy(e);
    if (S->xs) cudaStreamSynchronize(S->xs);
    if (S->xs_in) cudaStreamSynchronize(S->xs_in);
    if (S->x_h) cudaFreeHost(S->x_h);
    if (S->rt_h) cudaFreeHost(S->rt_h);
    if (S->out_h) cudaFreeHost(S->out_h);
    if (S->ev_x) cudaEventDestroy(S->ev_x);
    if (S->ev_out) cudaEventDestroy(S->ev_out);
    if (S->ev_c0) cudaEventDestroy(S->ev_c0);
    if (S->ev_route) cudaEventDestroy(S->ev_route);
    for (int i = 0; i < 2; ++i) {
        if (S->ev_hop_done[i]) cudaEventDestroy(S->ev_hop_done[i]);
        if (S->ev_emb[i]) cudaEventDestroy(S->ev_emb[i]);
    }
    if (S->ev_c1) cudaEventDestroy(S->ev_c1);
    for (auto e : S->ev_pdone)
        if (e) cudaEventDestroy(e);
    if (S->ev_pready) cudaEventDestroy(S->ev_pready);
    if (S->ev_pstart) cudaEventDestroy(S->ev_pstart);
    if (S->ev_pfree) cudaEventDestroy(S->ev_pfree);
    if (S->xs) cudaStreamDestroy(S->xs);
    if (S->xs_in) cudaStreamDestroy(S->xs_in);
    if (S->kv_ss) {
        cudaStreamSynchronize(S->kv_ss);
        cudaStreamDestroy(S->kv_ss);
    }
    if (S->kv_ready) cudaEventDestroy(S->kv_ready);
    if (S->kv_free) cudaEventDestroy(S->kv_free);
    S->mq.reset();
    if (S->blas) cublasDestroy(S->blas);
    for (int b = 0; b < PrefillState::NG; ++b) {
        if (S->ev_ready[b]) cudaEventDestroy(S->ev_ready[b]);
        if (S->ev_free[b]) cudaEventDestroy(S->ev_free[b]);
        if (S->ev_hready[b]) cudaEventDestroy(S->ev_hready[b]);
    }
    if (S->ev_hidle) cudaEventDestroy(S->ev_hidle);
    // (MAYA_GLM_PREFILL_CALC's: every event of this part's lives on this GPU)
    for (cudaEvent_t e : {S->ev_xh, S->ev_cpart, S->ev_ca0, S->ev_a1, S->cev_plan, S->cev_t0, S->ev_turn})
        if (e) cudaEventDestroy(e);
    for (int b = 0; b < PrefillState::NG; ++b) {
        if (S->cev_ready[b]) cudaEventDestroy(S->cev_ready[b]);
        if (S->cev_free[b]) cudaEventDestroy(S->cev_free[b]);
    }
    for (cudaEvent_t e : S->cev_done)
        if (e) cudaEventDestroy(e);
    for (void* p : {(void*) S->cid_h, (void*) S->crw_h, (void*) S->cpart_h, (void*) S->cplan_h})
        if (p) cudaFreeHost(p);
    for (auto e : S->ev_land)
        if (e) cudaEventDestroy(e);
    for (auto e : S->sev)   // (the stage line's: grown on demand, one pool per part)
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : {S->sev_a, S->sev_b, S->sev_h0, S->sev_h1})
        if (e) cudaEventDestroy(e);
    if (S->ev_hop) cudaEventDestroy(S->ev_hop);
    if (S->gpin) glmpfs::host_free_node(S->gpin);   // glm-dsa B9.9
    if (S->emb_h) cudaFreeHost(S->emb_h);
    if (S->hop_h) cudaFreeHost(S->hop_h);
    if (S->h_counts) cudaFreeHost(S->h_counts);
    if (S->h_base) cudaFreeHost(S->h_base);
    if (S->h_bounds) cudaFreeHost(S->h_bounds);
    for (uint16_t* p_res : S->res_qkv) if (p_res) cudaFree(p_res);
    for (uint16_t* p_res : S->res_out) if (p_res) cudaFree(p_res);
    delete S;
    pf_ = nullptr;
}

// ---------------------------------------------------------------- one half's layers over a chunk
bool Glm5Model::prefill_half(int64_t p0, int T, std::string& err, const int32_t* next_ids,
                             const float* const* next_img) {
    FastState* F = fast_;
    PrefillState* S = pf_;
    const Glm5Geometry& g = g_;
    const cudaStream_t s = F->cs;
    const int E = g.n_embd, DI = g.d_inner(), HD = g.kda_head_dim, K = g.n_exp_used;
    const float one = 1.0f, zero = 0.0f;
    {   // an error left in the thread's state by an earlier kernel is what the first cuBLAS call reports
        const cudaError_t stale = cudaGetLastError();
        if (stale != cudaSuccess)
            std::fprintf(stderr, "glm prefill: CUDA%d stale CUDA error before this chunk's layers: %s\n", dev_,
                         cudaGetErrorString(stale));
    }

    // the first GEMM a device fails, in full: its arguments, where A/B/C sit in the lent region, the layout's
    // numbers and the card's free VRAM.  A cuBLAS refusal leaves no CUDA error behind when it never launched the
    // kernel, so blas_ck's status alone could not say which of the two it was - this is what found that one
    const auto gemm_fail = [&](cublasStatus_t st, const char* what, const void* A, const void* B, const void* C, int m,
                               int n, int k, int lda, int ldb, int ldc) {
        if (st == CUBLAS_STATUS_SUCCESS) return;
        static bool once[8] = {};
        if (dev_ < 0 || dev_ >= 8 || once[dev_]) return;
        once[dev_] = true;
        int cur = -1;
        (void) cudaGetDevice(&cur);
        const uint8_t* R = S->region;
        const auto off = [&](const void* p) -> long long {
            return (p == nullptr || R == nullptr) ? -1 : (long long) ((const uint8_t*) p - R);
        };
        std::fprintf(stderr,
                     "glm prefill diag: CUDA%d %s failed %d: m=%d n=%d k=%d lda=%d ldb=%d ldc=%d A=%p B=%p C=%p "
                     "A_off=%lld B_off=%lld C_off=%lld region=%p bytes=%zu need=%zu T=%d sub=%d\n",
                     dev_, what, (int) st, m, n, k, lda, ldb, ldc, A, B, C, off(A), off(B), off(C), (const void*) R,
                     S->region_bytes, S->need, S->T, S->sub);
        size_t freeb = 0, totb = 0;
        (void) cudaMemGetInfo(&freeb, &totb);
        std::fprintf(stderr,
                     "glm prefill diag: CUDA%d w16=%p(%zu) w32=%p(%zu) ws=%p(%zu) gbuf=%p(%zu) pbuf=%p(%zu) blas=%p "
                     "cs=%p curdev=%d free=%zuMB of %zuMB cuda=%s\n",
                     dev_, (const void*) S->w16, S->w16_elems, (const void*) S->w32, S->w32_elems, (const void*) S->ws,
                     S->ws_bytes, (const void*) S->gbuf, S->gbuf_bytes, (const void*) S->pbuf, S->pbuf_bytes,
                     (const void*) S->blas, (const void*) F->cs, cur, freeb >> 20, totb >> 20,
                     cudaGetErrorString(cudaGetLastError()));
    };

    // Y[t][N] (row stride ldy) = alpha * X[t][K] (F32, row stride ldx) . W[N][K]^T, W BF16 (widened in slices, TF32, or BF16 TC)
    const auto sgemm_bf16 = [&](const uint16_t* W, int N, int Kd, const float* X, int ldx, float* Y, int ldy, int Tn,
                                float alpha) {
#if defined(MAYA_USE_HIP)
        if (maya::kernels::glm_hip_rdna::use_rdna_gemm(S->lt != nullptr) &&
            maya::kernels::glm_hip_rdna::gemm_bf16_f32_tn(W, Kd, N, Kd, X, ldx, Tn, Y, ldy, alpha, 0.0f, s))
            return;
#endif
#if !defined(MAYA_USE_HIP)
        if (prefill_bf16_tc_on() && Tn > 0 && (int64_t) Tn * Kd <= 2 * S->w32_elems && Tn <= N) {
            uint16_t* xbf = (uint16_t*) S->w32;
            f32_to_bf16_rows(X, ldx, xbf, Tn, Kd, s);
            const cublasStatus_t st = cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, N, Tn, Kd, &alpha, W,
                                                   CUDA_R_16BF, Kd, xbf, CUDA_R_16BF, Kd, &zero, Y, CUDA_R_32F,
                                                   ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            gemm_fail(st, "gemm bf16 tc", W, xbf, Y, N, Tn, Kd, Kd, Kd, ldy);
            blas_ck(st, "gemm bf16 tc");
            return;
        }
#endif
        const int rows = (int) std::max<int64_t>(1, std::min<int64_t>(N, S->w32_elems / Kd));
        for (int r0 = 0; r0 < N; r0 += rows) {
            const int n = std::min(rows, N - r0);
            gb::bf16_to_f32(W + (size_t) r0 * Kd, S->w32, (int64_t) n * Kd, s);
            {   // an error the widen kernels left behind would be what this GEMM reports as its own
                static bool once = false;
                if (!once) {
                    once = true;   // an error the widen kernels left behind would be what the GEMM below reports
                    const cudaError_t e = cudaGetLastError();
                    if (e != cudaSuccess)
                        std::fprintf(stderr, "glm prefill: CUDA%d stale CUDA error before the first GEMM: %s\n", dev_,
                                     cudaGetErrorString(e));
                }
            }
            static const bool sgemm_tf32 = [] {
                const char* v = getenv("MAYA_GLM_SGEMM_TF32");
                return v != nullptr && std::atoi(v) != 0;
            }();
            cublasStatus_t st = CUBLAS_STATUS_SUCCESS;
#if !defined(MAYA_USE_HIP)
            if (sgemm_tf32)
                st = cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, Tn, Kd, &alpha, S->w32, CUDA_R_32F, Kd, X,
                                  CUDA_R_32F, ldx, &zero, Y + r0, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F_FAST_TF32,
                                  CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            else
#endif
                st = cublasSgemm(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, Tn, Kd, &alpha, S->w32, Kd, X, ldx, &zero,
                                 Y + r0, ldy);
            gemm_fail(st, "sgemm", S->w32, X, Y + r0, n, Tn, Kd, Kd, ldx, ldy);
            blas_ck(st, "sgemm");
        }
    };
    // Y[t][N] = X16[t][K] . W16[N][K]^T with pre-decoded FP16 weight W16 (reused across sub-batches)
    const auto hgemm_f16_pre = [&](const uint16_t* W16, int N, int Kd, const uint16_t* X16, int ldx, float* Y, int ldy,
                                   int Tn, float beta) {
#if defined(MAYA_USE_HIP)
        if (S->lt && ldx == Kd) {
            S->lt->f16(X16, W16, Y, Tn, N, Kd, ldy, beta);
            if (g_.arch == GlmArch::GlmDsa) glmd::f16_guard_after(X16, ldx, Y, ldy, N, Tn, beta, s);
            return;
        }
        if (maya::kernels::glm_hip_rdna::use_rdna_gemm(S->lt != nullptr) &&
            maya::kernels::glm_hip_rdna::gemm_f16_tn(W16, Kd, N, Kd, X16, ldx, Tn, Y, ldy, false, 1.0f, beta, s)) {
            if (g_.arch == GlmArch::GlmDsa) glmd::f16_guard_after(X16, ldx, Y, ldy, N, Tn, beta, s);
            return;
        }
#endif
        static const bool pre_f16_acc = [] {
            const char* v = getenv("MAYA_GLM_PREFILL_F16_PRE_ACC");
            return v != nullptr && std::atoi(v) != 0;
        }();
        if (pre_f16_acc && beta == 0.0f && g_.arch != GlmArch::GlmDsa && Tn > 0 &&
            (int64_t) N <= 2 * S->w32_elems) {
            uint16_t* Y16 = (uint16_t*) S->w32;
            const __half h_one = __float2half(1.0f), h_zero = __float2half(0.0f);
            const int max_step = (int) std::max<int64_t>(1, (2 * S->w32_elems) / (int64_t) N);
            for (int r = 0; r < Tn; r += max_step) {
                const int cur = std::min(max_step, Tn - r);
                const cublasStatus_t st = cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, N, cur, Kd, &h_one, W16,
                                                       CUDA_R_16F, Kd, X16 + (size_t) r * ldx, CUDA_R_16F, ldx, &h_zero,
                                                       Y16, CUDA_R_16F, N, CUBLAS_COMPUTE_16F,
                                                       CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                gemm_fail(st, "gemm f16 pre16", W16, X16 + (size_t) r * ldx, Y + (size_t) r * ldy, N, cur, Kd, Kd, ldx, ldy);
                blas_ck(st, "gemm f16 pre16");
                const int64_t total = (int64_t) cur * N;
                const unsigned blocks = (unsigned) std::min<int64_t>(4096, (total + 255) / 256);
                copy_f16_to_f32_rows_kernel<<<blocks, 256, 0, s>>>(Y16, Y + (size_t) r * ldy, N, ldy, cur);
            }
        } else {
            const cublasStatus_t st = cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, N, Tn, Kd, &one, W16, CUDA_R_16F, Kd,
                                                   X16, CUDA_R_16F, ldx, &beta, Y, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F,
                                                   CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            gemm_fail(st, "gemm f16 pre", W16, X16, Y, N, Tn, Kd, Kd, ldx, ldy);
            blas_ck(st, "gemm f16 pre");
        }
        if (g_.arch == GlmArch::GlmDsa) glmd::f16_guard_after(X16, ldx, Y, ldy, N, Tn, beta, s);
    };
    const auto sgemm_bf16_x16 = [&](const uint16_t* W, int N, int Kd, const float* xs, const uint16_t* x16, int ldx,
                                    float* Y, int ldy, int Tn, float alpha) {
#if defined(MAYA_USE_HIP)
        if (maya::kernels::glm_hip_rdna::use_rdna_gemm(S->lt != nullptr) &&
            Tn > 0 && (int64_t) N * Kd <= 2 * S->w32_elems) {
            uint16_t* w16 = (uint16_t*) S->w32;
            gb::bf16_to_f16(W, w16, (int64_t) N * Kd, s);
            if (maya::kernels::glm_hip_rdna::gemm_f16_tn(w16, Kd, N, Kd, x16, ldx, Tn, Y, ldy, false, alpha, 0.0f, s))
                return;
        }
#else
        if ((prefill_bf16_tc_on() || (g.mhc() && maya::kernels::glm_v100::is_sm70_device(dev_))) &&
            Tn > 0 && (int64_t) N * Kd <= 2 * S->w32_elems) {
            uint16_t* w16 = (uint16_t*) S->w32;
            gb::bf16_to_f16(W, w16, (int64_t) N * Kd, s);
            const cublasStatus_t st = cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, N, Tn, Kd, &alpha, w16,
                                                   CUDA_R_16F, Kd, x16, CUDA_R_16F, ldx, &zero, Y, CUDA_R_32F,
                                                   ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            gemm_fail(st, "gemm bf16_w x16", w16, x16, Y, N, Tn, Kd, Kd, ldx, ldy);
            blas_ck(st, "gemm bf16_w x16");
            return;
        }
#endif
        sgemm_bf16(W, N, Kd, xs, ldx, Y, ldy, Tn, alpha);
    };
    // Y[t][N] = X16[t][K] . deq(W)[N][K]^T (tensor cores, F32 accumulate); beta = 1 adds to Y.  A BF16 weight (a
    // projection the GGUF keeps unquantized) is narrowed to FP16 the same way
    const auto hgemm_q_buf = [&](const WSlot& w, int N, int Kd, const uint16_t* X16, int ldx, float* Y, int ldy, int Tn,
                                 float beta, uint16_t* w16_buf, int64_t w16_cap) {
#if defined(MAYA_USE_HIP)
        if (!S->lt_tried) {
            S->lt_tried = true;
            if (getenv("MAYA_HIPBLASLT_TUNING")) {
                auto lt = std::make_unique<maya::prefill::Gemm>();
                std::string lt_err;
                if (lt->init_external(F->cs, S->w16, S->w16_elems, S->ws, S->ws_bytes, lt_err))
                    S->lt = std::move(lt);
                else
                    std::fprintf(stderr, "glm prefill: hipBLASLt GEMM unavailable (%s)\n", lt_err.c_str());
            }
        }
        if (S->lt) S->lt->rebind(w16_buf, w16_cap, S->ws, S->ws_bytes);
#endif
        // an EXL3 weight: reconstructed in slices of whole 128-row output rotation blocks (at a sub-batch's 1-2K rows
        // the decode once + cuBLAS beat exl3::gemm_rows, which decodes again for every 32 rows: KDA projections 2.3 vs
        // 3.3 s over 9 GPUs for a 6.4K-token prompt)
        const bool x3w = w.type == maya::kernels::exl3::kTypeEXL3;
        static const bool exl3_qbuf_rot = [] {
            const char* v = getenv("MAYA_GLM_EXL3_ROT");
            return v == nullptr || std::atoi(v) != 0;
        }();
        static const bool exl3_rot_f16_acc = [] {
            const char* v = getenv("MAYA_GLM_EXL3_ROT_F16_ACC");
            return v != nullptr && std::atoi(v) != 0;
        }();
        if (x3w && exl3_qbuf_rot && beta == 0.0f && g_.arch != GlmArch::GlmDsa &&
            (N % 128) == 0 && (Kd % 128) == 0 && Tn > 0 && w16_cap - (int64_t) Tn * Kd >= (int64_t) 128 * Kd) {
            namespace x3 = maya::kernels::exl3;
            const auto& m = *(const x3::Mat*) w.q;
            const int64_t w_room = w16_cap - (int64_t) Tn * Kd;
            uint16_t* Xrot = w16_buf + w_room;
            x3::rows_rot_f16_from_f16(X16, ldx, Tn, Kd, m.suh, Xrot, s);
            const int64_t per_row = (int64_t) Kd + (exl3_rot_f16_acc ? (int64_t) Tn : 0);
            const bool use_f16 = exl3_rot_f16_acc && (w_room >= 128 * per_row);
            const int rrows = std::max(128, (int) std::min<int64_t>(N, w_room / (use_f16 ? per_row : (int64_t) Kd)) / 128 * 128);
            const __half h_one = __float2half(1.0f), h_zero = __float2half(0.0f);
            for (int r0 = 0; r0 < N; r0 += rrows) {
                const int n = std::min(rrows, N - r0);
                x3::reconstruct_inner_rows(x3::view(m, r0, n), w16_buf, s);
                if (use_f16) {
                    uint16_t* Y16 = w16_buf + (int64_t) n * Kd;
                    const cublasStatus_t st = cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, Tn, Kd, &h_one,
                                                           w16_buf, CUDA_R_16F, Kd, Xrot, CUDA_R_16F, Kd, &h_zero,
                                                           Y16, CUDA_R_16F, n, CUBLAS_COMPUTE_16F,
                                                           CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    gemm_fail(st, "gemm exl3 f16 rot16", w16_buf, Xrot, Y + r0, n, Tn, Kd, Kd, Kd, ldy);
                    blas_ck(st, "gemm exl3 f16 rot16");
                    x3::rows_rot_out_f16_to_f32(Y16, n, Y + r0, ldy, Tn, n, m.svh + r0, s);
                } else {
                    const cublasStatus_t st = cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, Tn, Kd, &one, w16_buf,
                                                           CUDA_R_16F, Kd, Xrot, CUDA_R_16F, Kd, &zero, Y + r0,
                                                           CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F,
                                                           CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    gemm_fail(st, "gemm exl3 f16 rot", w16_buf, Xrot, Y + r0, n, Tn, Kd, Kd, Kd, ldy);
                    blas_ck(st, "gemm exl3 f16 rot");
                }
            }
            if (!use_f16) x3::rows_rot_out(Y, ldy, Tn, N, m.svh, s);
            return;
        }
        int rows = (int) std::max<int64_t>(1, std::min<int64_t>(N, w16_cap / Kd));
        if (x3w) rows = std::max(128, rows / 128 * 128);
        for (int r0 = 0; r0 < N; r0 += rows) {
            const int n = std::min(rows, N - r0);
            if (w.type == gf::kTypeBF16)
                gb::bf16_to_f16((const uint16_t*) w.q + (size_t) r0 * Kd, w16_buf, (int64_t) n * Kd, s);
            else if (x3w)
                maya::kernels::exl3::reconstruct_rows(
                    maya::kernels::exl3::view(*(const maya::kernels::exl3::Mat*) w.q, r0, n), w16_buf, false, s);
            else
                glmpf::dequant16(w.type, w.q, r0, n, Kd, w16_buf, s);   // glm-dsa B9.1: dequant_f16 + glm-dsa's extra types
#if defined(MAYA_USE_HIP)
            if (S->lt && ldx == Kd) {
                S->lt->f16(X16, w16_buf, Y + r0, Tn, n, Kd, ldy, beta);
                continue;
            }
            if (maya::kernels::glm_hip_rdna::use_rdna_gemm(S->lt != nullptr) &&
                maya::kernels::glm_hip_rdna::gemm_f16_tn(w16_buf, Kd, n, Kd, X16, ldx, Tn, Y + r0, ldy, false, 1.0f,
                                                         beta, s)) {
                continue;
            }
#endif
            const cublasStatus_t st = cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, Tn, Kd, &one, w16_buf,
                                                   CUDA_R_16F, Kd, X16, CUDA_R_16F, ldx, &beta, Y + r0, CUDA_R_32F, ldy,
                                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            gemm_fail(st, "gemm f16", w16_buf, X16, Y + r0, n, Tn, Kd, Kd, ldx, ldy);
            blas_ck(st, "gemm f16");
        }
        if (g_.arch == GlmArch::GlmDsa) glmd::f16_guard_after(X16, ldx, Y, ldy, N, Tn, beta, s);   // glm-dsa B15.1: a guarded X16's rows scaled back
    };
    const auto hgemm_q = [&](const WSlot& w, int N, int Kd, const uint16_t* X16, int ldx, float* Y, int ldy, int Tn,
                             float beta) {
        hgemm_q_buf(w, N, Kd, X16, ldx, Y, ldy, Tn, beta, S->w16, S->w16_elems);
    };
    static const bool exl3_dense_rot = [] {
        const char* v = getenv("MAYA_GLM_EXL3_ROT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    // EXL3 projection rotating activations instead of weights: x W = H(H(x * suh) W') * svh
    // Uses reconstruct_inner_rows (no 2x weight Hadamard) + rows_rot_f16 + cuBLAS + rows_rot_out.
    const auto hgemm_exl3_rot = [&](const WSlot& w, int N, int Kd, const float* Xf, int ldx, float* Y, int ldy,
                                    int Tn, uint16_t* scr, int64_t scr_cap) -> bool {
        if (!exl3_dense_rot || g_.arch == GlmArch::GlmDsa || w.type != maya::kernels::exl3::kTypeEXL3 ||
            (N % 128) != 0 || (Kd % 128) != 0 || Tn <= 0)
            return false;
        const int64_t x_need = (int64_t) Tn * Kd;
        const int64_t w_room = scr_cap - x_need;
        if (w_room < (int64_t) 128 * Kd) return false;
        namespace x3 = maya::kernels::exl3;
        const auto& m = *(const x3::Mat*) w.q;
        uint16_t* Xrot = scr + w_room;
        x3::rows_rot_f16(Xf, ldx, nullptr, Tn, Kd, m.suh, Xrot, s);
        static const bool exl3_rot_f16_acc = [] {
            const char* v = getenv("MAYA_GLM_EXL3_ROT_F16_ACC");
            return v != nullptr && std::atoi(v) != 0;
        }();
        const int64_t per_row = (int64_t) Kd + (exl3_rot_f16_acc ? (int64_t) Tn : 0);
        const bool use_f16 = exl3_rot_f16_acc && (w_room >= 128 * per_row);
        const int rows = std::max(128, (int) std::min<int64_t>(N, w_room / (use_f16 ? per_row : (int64_t) Kd)) / 128 * 128);
        const __half h_one = __float2half(1.0f), h_zero = __float2half(0.0f);
        for (int r0 = 0; r0 < N; r0 += rows) {
            const int n = std::min(rows, N - r0);
            x3::reconstruct_inner_rows(x3::view(m, r0, n), scr, s);
            if (use_f16) {
                uint16_t* Y16 = scr + (int64_t) n * Kd;
                const cublasStatus_t st = cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, Tn, Kd, &h_one, scr,
                                                       CUDA_R_16F, Kd, Xrot, CUDA_R_16F, Kd, &h_zero, Y16, CUDA_R_16F,
                                                       n, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                gemm_fail(st, "gemm exl3 rot16", scr, Xrot, Y + r0, n, Tn, Kd, Kd, Kd, ldy);
                blas_ck(st, "gemm exl3 rot16");
                x3::rows_rot_out_f16_to_f32(Y16, n, Y + r0, ldy, Tn, n, m.svh + r0, s);
            } else {
                const cublasStatus_t st = cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, Tn, Kd, &one, scr,
                                                       CUDA_R_16F, Kd, Xrot, CUDA_R_16F, Kd, &zero, Y + r0, CUDA_R_32F,
                                                       ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                gemm_fail(st, "gemm exl3 rot", scr, Xrot, Y + r0, n, Tn, Kd, Kd, Kd, ldy);
                blas_ck(st, "gemm exl3 rot");
            }
        }
        if (!use_f16) x3::rows_rot_out(Y, ldy, Tn, N, m.svh, s);
        return true;
    };
    static const bool pre_w16_inner = [] {
        const char* v = getenv("MAYA_GLM_PREFILL_W16_INNER");
        return v == nullptr || std::atoi(v) != 0;
    }();
    static const bool pre_w16_inner_sel = [] {
        const char* v = getenv("MAYA_GLM_PREFILL_W16_INNER_SEL");
        return v != nullptr && std::atoi(v) != 0;
    }();
    const auto pre_cache_exl3 = [&](const WSlot* const* ws, const int* Ns, const int* Ks, int m,
                                    const uint16_t** out_ptrs, bool* out_inner, uint16_t*& scr_ptr, int64_t& scr_elems,
                                    uint32_t inner_mask = 0u) {
#if defined(MAYA_USE_HIP)
        const bool v100_q = true;
#else
        const bool v100_q = maya::kernels::glm_v100::is_sm70_device(dev_);
#endif
        int64_t need_all = 0;
        uint8_t kind[8] = {};  // 0: skip, 1: exl3, 2: bf16/quantized (Volta)
        int max_K = 128;
        bool has_uncached = false;
        for (int i = 0; i < m; ++i) {
            out_ptrs[i] = nullptr;
            out_inner[i] = false;
            if (ws[i] == nullptr || ws[i]->q == nullptr) continue;
            if (ws[i]->type == maya::kernels::exl3::kTypeEXL3 && Ns[i] % 128 == 0 && Ks[i] % 128 == 0) {
                kind[i] = 1;
                need_all += (int64_t) Ns[i] * Ks[i];
                max_K = std::max(max_K, Ks[i]);
            } else if (v100_q) {
                kind[i] = 2;
                need_all += (int64_t) Ns[i] * Ks[i];
                max_K = std::max(max_K, Ks[i]);
            } else {
                has_uncached = true;
                max_K = std::max(max_K, Ks[i]);
            }
        }
        const int64_t reserve = (!has_uncached && need_all <= S->w16_elems) ? 0 : (int64_t) 256 * max_K;
        int64_t off = 0;
        for (int i = 0; i < m; ++i) {
            if (!kind[i]) continue;
            const int64_t sz = (int64_t) Ns[i] * Ks[i];
            if (off + sz + reserve <= S->w16_elems) {
                uint16_t* dst = S->w16 + off;
                if (kind[i] == 1) {
                    const bool want_inner = pre_w16_inner || (pre_w16_inner_sel && ((inner_mask >> i) & 1u));
                    const bool can_inner = want_inner && exl3_dense_rot && g_.arch != GlmArch::GlmDsa &&
                                           ((int64_t) Ks[i] + Ns[i]) <= 2 * S->w32_elems;
                    if (can_inner) {
                        maya::kernels::exl3::reconstruct_inner_rows(*(const maya::kernels::exl3::Mat*) ws[i]->q, dst, s);
                        out_inner[i] = true;
                    } else {
                        maya::kernels::exl3::reconstruct_rows(*(const maya::kernels::exl3::Mat*) ws[i]->q, dst, false, s);
                    }
                } else if (ws[i]->type == gf::kTypeBF16)
                    gb::bf16_to_f16((const uint16_t*) ws[i]->q, dst, sz, s);
                else
                    glmpf::dequant16(ws[i]->type, ws[i]->q, 0, Ns[i], Ks[i], dst, s);
                out_ptrs[i] = dst;
                off += sz;
            }
        }
        scr_ptr = S->w16 + off;
        scr_elems = S->w16_elems - off;
    };
    const auto hgemm_cached = [&](const uint16_t* pre_w, bool pre_inner, const WSlot& w, int N, int Kd,
                                  const uint16_t* X16, int ldx, float* Y, int ldy, int tn_v, uint16_t* scr,
                                  int64_t scr_cap) {
        if (pre_w != nullptr && pre_inner) {
            namespace x3 = maya::kernels::exl3;
            const auto& m = *(const x3::Mat*) w.q;
            const int max_step = (int) std::max<int64_t>(1, (2 * S->w32_elems) / ((int64_t) Kd + N));
            const __half h_one = __float2half(1.0f), h_zero = __float2half(0.0f);
            for (int r = 0; r < tn_v; r += max_step) {
                const int cur = std::min(max_step, tn_v - r);
                uint16_t* Xrot = (uint16_t*) S->w32;
                uint16_t* Y16 = Xrot + (int64_t) cur * Kd;
                x3::rows_rot_f16_from_f16(X16 + (size_t) r * ldx, ldx, cur, Kd, m.suh, Xrot, s);
                const cublasStatus_t st = cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, N, cur, Kd, &h_one, pre_w,
                                                       CUDA_R_16F, Kd, Xrot, CUDA_R_16F, Kd, &h_zero, Y16, CUDA_R_16F,
                                                       N, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                gemm_fail(st, "gemm f16 pre_inner16", pre_w, Xrot, Y + (size_t) r * ldy, N, cur, Kd, Kd, Kd, ldy);
                blas_ck(st, "gemm f16 pre_inner16");
                x3::rows_rot_out_f16_to_f32(Y16, N, Y + (size_t) r * ldy, ldy, cur, N, m.svh, s);
            }
        } else if (pre_w != nullptr) {
            hgemm_f16_pre(pre_w, N, Kd, X16, ldx, Y, ldy, tn_v, 0.0f);
        } else {
            hgemm_q_buf(w, N, Kd, X16, ldx, Y, ldy, tn_v, 0.0f, scr, scr_cap);
        }
    };
    // the mHC read half for the whole chunk: (write half of the previous block,) mix dots, gates, x / x16
    glmpf::Io pio{&g, s, S->blas, S->w16, S->w16_elems, S->w32, S->w32_elems, S->uni, S->dsa_keep, S->x, S->x16, S->mixer, S->R, T, p0, state_, &lay_, lat_q8_, (int64_t) S->max_pools, F->dsa.get(), false, S->sub};   // glm-dsa B9.6
    glmpf::KvIo pkv;   // L1-6 KV streaming: glm-dsa's streamed layers run their chunk on the stage
    if (g.arch == GlmArch::GlmDsa && kv_ != nullptr) {
        if (S->kv_stage == nullptr) {
            err = "glm prefill: KV streaming without a stage";
            return false;
        }
        pkv.lat_host = kv_->host.data();
        pkv.kpe_host = kv_->kpe_host.empty() ? nullptr : kv_->kpe_host.data();
        pkv.map = kv_->map.data();
        pkv.lat_row = kv_->row_bytes;
        pkv.kpe_row = kv_->kpe_row_bytes;
        pkv.stage = S->kv_stage;
        pkv.stage_rows = S->kv_stage_rows;
        pio.kv = &pkv;
    }
#if defined(MAYA_USE_HIP)
    // glm-dsa (S7): the attention layer's FP16 projections through the same hipBLASLt GEMM as hgemm_q below (made here
    // when the layer comes first; the tuning tables' rows for its shapes, plain hipBLAS for a shape without one)
    if (g.arch == GlmArch::GlmDsa) {
        if (!S->lt_tried) {
            S->lt_tried = true;
            if (getenv("MAYA_HIPBLASLT_TUNING")) {
                auto lt = std::make_unique<maya::prefill::Gemm>();
                std::string lt_err;
                if (lt->init_external(F->cs, S->w16, S->w16_elems, S->ws, S->ws_bytes, lt_err))
                    S->lt = std::move(lt);
                else
                    std::fprintf(stderr, "glm prefill: hipBLASLt GEMM unavailable (%s)\n", lt_err.c_str());
            }
        }
        if (S->lt) {
            S->lt->rebind(S->w16, S->w16_elems, S->ws, S->ws_bytes);
            pio.lt = S->lt.get();
        }
    }
#endif
    const auto hc_read = [&](const float* block_out, const uint16_t* fn, const float* scale, const float* base,
                             const float* norm) {
        // (--ablate: the chunk's rows are the bound conversation's - the write they join loses the direction first)
        if (block_out != nullptr) ablate(const_cast<float*>(block_out), (int) T, s);
        if (!g.mhc()) { glmpf::res_read(pio, block_out, norm, err); return; }   // glm-dsa B9.1: plain residual
        gb::HcFinishArgs h;
        h.mix = S->mix;
        h.ss = S->ss;
        h.R = S->R;
        h.w_scale = scale;
        h.w_base = base;
        h.norm_w = norm;
        h.norm_eps = g.norm_eps;
        h.hc_eps = g.hc_eps;
        h.iters = g.sinkhorn_iters;
        h.n_embd = E;
        h.T = T;
        h.pre = S->pre;
        h.post = S->post;
        h.comb = S->comb;
        h.x = S->x;
        h.x16 = S->x16;
        static const bool hc_fused_on = [] {
            const char* v = getenv("MAYA_GLM_HC_FUSED");
            return v != nullptr && std::atoi(v) != 0;
        }();
        if (hc_fused_on && E <= 4096 && (E % 256) == 0) {
            gb::hc_fused(block_out, fn, h, s);
        } else {
            static const bool hc_update_mix_on = [] {
                const char* v = getenv("MAYA_GLM_HC_UPDATE_MIX");
                return v == nullptr || std::atoi(v) != 0;
            }();
            if (hc_update_mix_on && (E & 3) == 0 && !maya::kernels::glm_v100::is_sm70_device(dev_)) {
                gb::hc_update_mix(block_out, S->R, S->post, S->comb, fn, S->ss, S->mix, T, E, s);
            } else {
                gb::hc_update(block_out, S->R, S->post, S->comb, S->ss, T, E, s);
                sgemm_bf16(fn, 24, 4 * E, S->R, 4 * E, S->mix, 24, T, 1.0f);
            }
            gb::hc_finish(h, s);
        }
        if (g_.arch == GlmArch::GlmDsa) glmd::f16_guard_rows(S->x, E, 0, 1, E, T, S->x16, s, true);   // glm-dsa B15.1: x16 opens the phase
    };

    // GLM_CB_DIR seam dumps of the chunk's LAST row, under the token path's names (debug only, synchronous)
    static const char* cb_dir = getenv("GLM_CB_DIR");
    // A single-device prompt chunk only conditions later tokens; decode computes the last prompt token and its
    // logits separately. The terminal layer's outputs have no reader unless NextN is loaded. Keep its mixer/cache
    // updates, but omit the output projection and FFN (including both mHC write halves). Split boundaries and seam
    // dumps consume these rows, so keep their full path. MAYA_GLM_PREFILL_TAIL_SKIP=0 is the A/B baseline.
    const char* tail_env = getenv("MAYA_GLM_PREFILL_TAIL_SKIP");
    const bool tail_skip = l0_ == 0 && l1_ == g.n_layers && split_next_ == nullptr && mtp_il_ < 0 &&
                           (cb_dir == nullptr || !cb_dir[0]) && (tail_env == nullptr || std::atoi(tail_env) != 0);
    // (GLM_CB_PF_TAG=<prefix> names the prompt path's files apart from the token path's; GLM_CB_PF_POS=<position>
    //  dumps that position's row when this chunk holds it, instead of the last - debug only)
    static const char* cb_tag = getenv("GLM_CB_PF_TAG");
    static const long long cb_pos = getenv("GLM_CB_PF_POS") ? std::atoll(getenv("GLM_CB_PF_POS")) : -1;
    static const char* cb_all = getenv("GLM_CB_PF_ALL");   // (debug: "<seam-layer>,..." - every row, appended)
    const auto dump_row = [&](const std::string& name, const float* rows, int width, int row = -1) {
        if (cb_dir == nullptr || !cb_dir[0]) return;
        if (cb_all != nullptr) {
            if (("," + std::string(cb_all) + ",").find("," + name + ",") == std::string::npos) return;
            cudaStreamSynchronize(s);
            std::vector<float> all((size_t) T * width);
            cudaMemcpy(all.data(), rows, all.size() * sizeof(float), cudaMemcpyDeviceToHost);
            if (FILE* f = std::fopen((std::string(cb_dir) + "/pfall." + name + ".f32").c_str(), "ab")) {
                std::fwrite(all.data(), 4, all.size(), f);
                std::fclose(f);
            }
            return;
        }
        if (row < 0 && cb_pos >= 0) {
            if (cb_pos < p0 || cb_pos >= p0 + T) return;
            row = (int) (cb_pos - p0);
        }
        cudaStreamSynchronize(s);
        std::vector<float> buf((size_t) width);
        cudaMemcpy(buf.data(), rows + (size_t) (row < 0 ? T - 1 : row) * width, (size_t) width * sizeof(float),
                   cudaMemcpyDeviceToHost);
        if (FILE* f = std::fopen((std::string(cb_dir) + "/" + (cb_tag ? cb_tag : "") + name + ".f32").c_str(), "wb")) {
            std::fwrite(buf.data(), 4, buf.size(), f);
            std::fclose(f);
        }
    };

    // ---- the disk reader: one thread for the chunk, reading the experts the MoE layers append - (layer, expert) in
    //      order - into the pinned landing ring, while the resident product and the RAM-tier groups run (Mercury,
    //      2.6k-token prompt: 5.1 -> 4.5 ms/token).  A layer appends its disk-only experts once its plan is known.
    //      From kPredT tokens on (MAYA_GLM_PREFILL_PRED_T=<tokens>, 0 = never), a layer also appends the NEXT MoE
    //      layer's whole disk-only set (a superset of what it will route), so those reads overlap its attention too.
    //      With the 12-slot ring it was slower (the reader could not get ahead); with the deep ring it pays from 2k
    //      chunks (Mercury 16k prompt at 2048-token chunks: 394 -> 417 tok/s).  A slot is refilled once the copy that
    //      read it ran (ev_land) and the layers moved past it.
    const int KL = S->nland;
    constexpr int kPredT = 1024;
    struct DiskQ {
        std::mutex mu;
        std::vector<std::pair<int, int>> q;
        std::atomic<int> n{0}, landed{0}, copied{0};
        std::atomic<bool> stop{false};
        int push(int il, int e) {
            std::lock_guard<std::mutex> lk(mu);
            q.emplace_back(il, e);
            n.store((int) q.size(), std::memory_order_release);
            return (int) q.size() - 1;
        }
    } dq;
    // MAYA_GLM_DISK_QD=<n>: experts read at once (one batch across the workers) when they are queued and their
    // slots free - an NVMe gives more with a few in flight (Uranus 1.87 -> 2.2 GB/s at 2, Mercury 2.65 -> 2.96).
    // Up to 32: on Windows each read has a fixed cost, so more in flight matter more (RX 7900 XTX, PCIe 4 NVMe,
    // with MAYA_GLM_READ_CHUNKS=1: 1.66 GB/s at 2 -> 4.27 GB/s at 16)
    static constexpr int kMaxDiskQd = 32;
    static const int disk_qd = [] {
        const char* v = getenv("MAYA_GLM_DISK_QD");
        return std::max(1, std::min(kMaxDiskQd, v ? std::atoi(v) : 2));
    }();
    // MAYA_GLM_DISK_READERS=<n>: n reader threads, each with one expert in flight (its three parts read whole), every
    // expert handed on the moment it and those before it landed - instead of one reader reading disk_qd experts at a
    // time across the workers and handing the batch on when all of it landed.  A DRAM-less NVMe (Kingston NV3) reads
    // 1.6 GB/s in the 256 KB pieces the workers read and 3.0 GB/s in 2 MB ones; a deeper batch bought short prompts the
    // throughput (514 tokens: 6.8 -> 5.9 s) but cost long ones the first expert's wait (8k tokens: 9.7 -> 10.7 s)
    static const int n_readers = [] {
        const char* v = getenv("MAYA_GLM_DISK_READERS");
        return v ? std::max(0, std::min(16, std::atoi(v))) : 0;
    }();
    std::atomic<int> rnext{0};
    std::mutex land_mu;
    std::vector<int> land_seq((size_t) std::max(1, KL), -1);
    const auto reader_one = [&] {
        cudaSetDevice(dev_);
        for (;;) {
            const int k = rnext.fetch_add(1);
            for (int spin = 0; dq.n.load(std::memory_order_acquire) <= k ||
                               (k >= KL && dq.copied.load(std::memory_order_acquire) < k - KL + 1);
                 ++spin) {
                if (dq.stop.load()) return;
                if (spin < 1024) std::this_thread::yield();
                else std::this_thread::sleep_for(std::chrono::microseconds(20));
            }
            cudaEventSynchronize(S->ev_land[(size_t) (k % KL)]);   // the slot's last copy (this chunk's or earlier)
            std::pair<int, int> it;
            {
                std::lock_guard<std::mutex> lk(dq.mu);
                it = dq.q[(size_t) k];
            }
            uint8_t* land = S->gpin + (size_t) (k % KL) * S->gstride;
            for (int part = 0; part < 3; ++part) fast_read_part(it.first, it.second, part, land, 0, 1);
            std::lock_guard<std::mutex> lk(land_mu);
            land_seq[(size_t) (k % KL)] = k;
            int l = dq.landed.load(std::memory_order_relaxed);
            while (land_seq[(size_t) (l % KL)] == l) ++l;
            dq.landed.store(l, std::memory_order_release);
        }
    };
    std::thread reader([&] {
        cudaSetDevice(dev_);
        if (n_readers > 0) {
            std::vector<std::thread> more;
            for (int i = 1; i < n_readers; ++i) more.emplace_back(reader_one);
            reader_one();
            for (auto& t : more) t.join();
            return;
        }
        // each part in pieces across the workers, as the decode's disk path (MAYA_GLM_READ_CHUNKS)
        static const int kChunks = [] {
            const char* v = getenv("MAYA_GLM_READ_CHUNKS");
            return std::max(1, std::min(16, v ? std::atoi(v) : 8));
        }();
        for (int k = 0;;) {
            while (dq.n.load(std::memory_order_acquire) <= k ||
                   (k >= KL && dq.copied.load(std::memory_order_acquire) < k - KL + 1)) {
                if (dq.stop.load()) return;
                std::this_thread::yield();
            }
            // this one, and the ones after it that are queued and whose slots are free already
            int nb = 1;
            while (nb < disk_qd && dq.n.load(std::memory_order_acquire) > k + nb &&
                   (k + nb < KL || dq.copied.load(std::memory_order_acquire) >= k + nb - KL + 1))
                ++nb;
            std::pair<int, int> it[kMaxDiskQd];
            uint8_t* land[kMaxDiskQd];
            for (int b = 0; b < nb; ++b) {
                cudaEventSynchronize(S->ev_land[(k + b) % KL]);   // the slot's last copy (this chunk's or earlier)
                std::lock_guard<std::mutex> lk(dq.mu);
                it[b] = dq.q[(size_t) (k + b)];
                land[b] = S->gpin + (size_t) ((k + b) % KL) * S->gstride;
            }
            F->workers->run(nb * 3 * kChunks, [&](int job) {
                const int b = job / (3 * kChunks), part = job % (3 * kChunks);
                fast_read_part(it[b].first, it[b].second, part / kChunks, land[b], part % kChunks, kChunks);
            });
            k += nb;
            dq.landed.store(k, std::memory_order_release);
        }
    });
    struct Joiner {
        std::thread& t;
        DiskQ& q;
        uint64_t& issued;
        ~Joiner() {
            q.stop.store(true);
            if (t.joinable()) t.join();
            issued += (uint64_t) q.n.load();
        }
    } joiner{reader, dq, S->disk_issued};
    // MAYA_GLM_PREFILL_PRED_T=<tokens>: the chunk size from which the next layer's disk set is read ahead (0 = never)
    static const int pred_t = [] {
        const char* v = getenv("MAYA_GLM_PREFILL_PRED_T");
        return v ? std::atoi(v) : kPredT;
    }();
    int pred_layer = -1, pred0 = 0;   // the predicted segment: its layer, first index and experts (ascending)
    std::vector<int> pred_e;
    // the experts of layer il that are neither resident in its main slots nor held by the RAM tier (ascending)
    const auto disk_only = [&](int il) {
        std::vector<int> v;
        const auto& P = F->lp[(size_t) il];
        const auto& RC = F->rc[(size_t) F->layer_rc[(size_t) il]];
        std::vector<char> res((size_t) g.n_expert, 0);
        std::lock_guard<std::mutex> lk(F->mu);
        for (int sl = 0; sl < P.n_main; ++sl)
            if (P.st[(size_t) sl] == FastState::kResident && P.key[(size_t) sl] >= 0) res[(size_t) P.key[(size_t) sl]] = 1;
        for (int e = 0; e < g.n_expert; ++e) {
            if (res[(size_t) e]) continue;
            const int rs = F->ram_of[(size_t) il * g.n_expert + e];
            if (rs >= 0 && (RC.st[(size_t) rs] == FastState::kRHold || RC.st[(size_t) rs] == FastState::kRHelper)) continue;
            const int vs = F->slot_of[(size_t) il * g.n_expert + e];   // a tail slot this prompt did not borrow
            if (vs >= 0 && P.st[(size_t) vs] == FastState::kResident) continue;
            v.push_back(e);
        }
        return v;
    };

    // ---- PRESTAGING: layer il's predicted experts -> pbuf on the copy stream, behind what it carries (the layer
    //      before's staged groups) and once the layer before has read pbuf (ev_pfree)
    const auto next_moe = [&](int il) {
        while (il < l1_ && !F->L[(size_t) il].moe) ++il;
        return il;
    };
    // MAYA_GLM_EXPERT_HELPER=link with its prompt exchange: a MoE layer's experts the helper owns are computed there
    // (only the chunk's rows cross the link, never an expert); MAYA_GLM_LINK_PROMPT=0 (or a chunk past the exchange,
    // or expert types MMQ does not cover) streams them to this GPU as before.  No prestage for such a layer.
    static const bool link_pf_on = [] {
        const char* v = getenv("MAYA_GLM_LINK_PROMPT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    // repeatable answers (a linked helper): plans from fixed inputs, never from measured times (the CPU share below)
    const bool rep = glmfast::repeatable(F->helper.linked()) || glmfast::same_answers();   // (and by default)
    // a prompt row's cost on the CPU lane before one is learned, and always with repeatable answers: the lane's timed
    // one (kept in MAYA_GLM_CPU_CAL like its other timing), else kRowMs0
    const double row0 = F->cpu_row_ms > 0.0 ? F->cpu_row_ms : PrefillState::kRowMs0;
    if (!S->row_set) {
        S->row_ms = row0;
        S->row_set = true;
    }
    // An EXL3 pack's helper layers: every n-th (il % n == phase) streams its experts to this GPU instead of the helper
    // computing them - the copy runs while the helper works on the layer before, so both links work at once (Radeon
    // 8065S + V100, GLM-5.3-Flash EXL3 3.05: 2K prompts 128 tok/s all on the helper, 136 every 4th streamed, 149 every
    // 2nd; 8K 218 / 264 / 328).  MAYA_GLM_LINK_PF_STREAM=<n>[,<phase>] (default 2,0; 0: all on the helper)
    static const std::pair<int, int> pf_stream = [] {
        const char* v = getenv("MAYA_GLM_LINK_PF_STREAM");
        int n = 2, ph = 0;
        if (v != nullptr && std::sscanf(v, "%d,%d", &n, &ph) < 1) n = 2;
        if (n > 0 && v != nullptr)
            std::fprintf(stderr, "glm prefill: an EXL3 pack's every %d-th layer (phase %d) streams its experts instead "
                                 "of the helper (MAYA_GLM_LINK_PF_STREAM)\n", n, ph % n);
        return std::make_pair(std::max(0, n), n > 0 ? ((ph % n) + n) % n : 0);
    }();
    // An EXL3 pack's chunk shorter than this streams the helper's experts to this GPU instead: the helper decodes each
    // expert's whole weights for a call, so a short chunk's few rows an expert cost it more than the copy here (Radeon
    // 8065S + V100: a 23-token chat prompt 2.7 s through the helper, 1.0 s streamed; 512 tokens 54 vs 92 tok/s, 1K 82
    // vs 116; 2K 128 through the helper vs 80 streamed).  MAYA_GLM_LINK_PF_X3_MIN
    static const int pf_x3_min = [] {
        const char* v = getenv("MAYA_GLM_LINK_PF_X3_MIN");
        return v != nullptr ? std::max(0, std::atoi(v)) : 1024;
    }();
    const auto link_pf_for = [&](int il) {
        if (!link_pf_on || il < 0 || il >= g.n_layers || !F->helper.pf_ready() || F->helper.pf_cap() < T ||
            K > hlink::kPfMaxK || g.n_expert > hlink::kPfMaxExperts)
            return false;
        const auto& Ly = F->L[(size_t) il];
        if (Ly.moe && Ly.exl3)   // (an EXL3 pack: the helper's EXL3 prompt lane)
            return T >= pf_x3_min && !(pf_stream.first > 0 && il % pf_stream.first == pf_stream.second) &&
                   F->helper.pf_x3_ok();
        return Ly.moe && !Ly.exl3 && F->helper.pf_pair_ok(Ly.gu_type, Ly.d_type);
    };
    // whether layer il's plan may give experts to the CPU (MAYA_GLM_PREFILL_CPU=0: never)
    static const bool pf_cpu = [] {
        const char* v = getenv("MAYA_GLM_PREFILL_CPU");
        return v == nullptr || std::atoi(v) != 0;
    }();
    // the start-up timing's gate: the CPU lane takes prompt experts only when PCIe moves one more than this many times
    // slower than the lane computes it (MAYA_GLM_PREFILL_CPU_GATE, default 2; the per-expert plan below still
    // balances both lanes, so a lower gate only lets it try: one RTX 5070 on PCIe 4.0 x16 beside an EPYC 7302,
    // 0.357 vs 0.252 ms, Maya-S24 2K / 8K-token prompts 309 / 323 -> 404 / 428 tok/s at 0)
    static const double pf_cpu_gate = [] {
        const char* v = getenv("MAYA_GLM_PREFILL_CPU_GATE");
        return v != nullptr ? std::atof(v) : 2.0;
    }();
    const auto cpu_lane = [&](int il) {
        return pf_cpu && F->cpu_pool && F->cpu_c_ms > 0.0 && F->cpu_p_ms > pf_cpu_gate * F->cpu_c_ms &&
               (size_t) il < F->cpu_fmt.size() && F->cpu_fmt[(size_t) il].n_ff > 0;
    };
    const auto prestage = [&](int il) {
        S->pre_layer = -1;
        S->pre_e.clear();
        if (link_pf_for(il)) return;
        if (S->pbuf == nullptr || T < kPreMinT || il >= l1_ || !F->L[(size_t) il].moe || F->layer_rc[(size_t) il] < 0 ||
            (tail_skip && il == g.n_layers - 1))   // the skipped terminal FFN reads no experts
            return;
        const auto& Ly = F->L[(size_t) il];
        const auto& P = F->lp[(size_t) il];
        const auto& RC = F->rc[(size_t) F->layer_rc[(size_t) il]];
        const int NE = g.n_expert;
        // an expert's predicted rows: its share of this machine's routing (the usage profile, which the prompts
        // feed) and of the layer's last chunk, half each
        double us = 0.0, ls = 0.0;
        for (int e = 0; e < NE; ++e) us += F->usage[(size_t) il * NE + e];
        const auto& lc = S->last_cnt[(size_t) il];
        for (int c : lc) ls += c;
        struct Cand {
            double pred;
            int e, rs;
        };
        std::vector<Cand> cand;
        {
            std::lock_guard<std::mutex> lk(F->mu);
            for (int e = 0; e < NE; ++e) {
                const size_t key = (size_t) il * NE + e;
                const int vs = F->slot_of[key];
                if (vs >= 0 && vs < P.n && P.st[(size_t) vs] == FastState::kResident && P.key[(size_t) vs] == e)
                    continue;   // in VRAM (a main slot, or a tail slot this prompt did not borrow)
                const int rs = F->ram_of[key];
                if (rs < 0 || (RC.st[(size_t) rs] != FastState::kRHold && RC.st[(size_t) rs] != FastState::kRHelper))
                    continue;   // (disk: the reader's)
                double sh = 0.0, w = 0.0;
                if (us > 0.0) sh += F->usage[key] / us, w += 1.0;
                if (ls > 0.0 && !lc.empty()) sh += lc[(size_t) e] / ls, w += 1.0;
                const double pred = (w > 0.0 ? sh / w : 1.0 / NE) * (double) T * K;
                if (pred >= kPreMinRows && !glmpfs::prestage_skip(g.arch == GlmArch::GlmDsa, pred, rep ? 0.0 : S->copy_ms, F->cpu_ps_ms, F->cpu_p_ms, F->cpu_c_ms, rep ? row0 : S->row_ms, F->cpu_pool && F->cpu_p_ms > 2.0 * F->cpu_c_ms && (size_t) il < F->cpu_fmt.size() && F->cpu_fmt[(size_t) il].n_ff > 0 && glmpfs::share_ok(F->tier.get(), il))) cand.push_back(Cand{pred, e, rs});   // glm-dsa B9.9 / B14.7: not what the plan keeps on the lane
            }
        }
        // the layer's count: the buffer's, or (MAYA_GLM_PRESTAGE_ADAPT=1) what its mixer's window took before
        static const bool adapt = getenv("MAYA_GLM_PRESTAGE_ADAPT") != nullptr && std::atoi(getenv("MAYA_GLM_PRESTAGE_ADAPT")) != 0;
        const int cap = std::min(S->NP, (int) std::min<size_t>((size_t) glmd::mmq_slots_fit(S->pbuf_bytes, P.stride),   // glm-dsa B15.2
                                                                S->ev_pdone.size() * PrefillState::kPreEv));
        const double rate = S->pre_rate[Ly.recr ? 0 : 1];
        int want = !adapt || rate <= 0.0 ? cap : std::max(std::min(cap, 16), std::min(cap, (int) std::lround(rate * T)));
        // glm-dsa L1-2: a split's part prestages in proportion to the chunk - the buffer is sized for its largest chunk,
        // whose layers' compute hides those copies; a shorter chunk's does not, its copies then hold every layer up
        // while the CPU lane takes almost nothing (3x V100, a full buffer at 2K tokens: 4,319 experts prestaged, 560 on
        // the CPU, against 2,319 at 1K without one).  3x V100, UD-IQ2_M: 2K 20.1 -> 13.3 s, 4K 24.8 -> 20.5 s, 8K and
        // 16K as before (33.2 -> 33.0, 46.9 -> 45.7).  MAYA_GLM_PRESTAGE_ADAPT=1 keeps its own count, an explicit
        // MAYA_GLM_PRESTAGE=<n> its whole buffer every chunk (as before).
        static const bool ring_set = getenv("MAYA_GLM_PRESTAGE") != nullptr;
        static const bool prestage_prop = [] {
            const char* v = getenv("MAYA_GLM_PRESTAGE_PROP");
            return v != nullptr && std::atoi(v) != 0;
        }();
        if (!adapt && !ring_set && S->T > T) {
            if (g.arch == GlmArch::GlmDsa && n_parts_ > 1)
                want = std::min(want, std::max(std::min(cap, 16), (int) ((int64_t) cap * T / S->T)));
            else if (prestage_prop && cpu_lane(il))
                want = std::min(want, std::max(std::min(cap, 24), (int) ((int64_t) cap * T / std::min<int64_t>(S->T, 12288))));
        }
        const int n = (int) std::min<size_t>((size_t) want, cand.size());
        if (n == 0) return;
        std::partial_sort(cand.begin(), cand.begin() + n, cand.end(),
                          [](const Cand& a, const Cand& b) { return a.pred > b.pred; });
        cudaStreamWaitEvent(F->copy, S->ev_pfree, 0);
        cudaEventRecord(S->ev_pstart, F->copy);
        for (int j = 0; j < n; ++j) {
            cudaMemcpyAsync(S->pbuf + (size_t) j * P.stride, RC.slot((size_t) cand[(size_t) j].rs), Ly.blob,
                            cudaMemcpyHostToDevice, F->copy);
            if ((j + 1) % PrefillState::kPreEv == 0 || j + 1 == n)
                cudaEventRecord(S->ev_pdone[(size_t) j / PrefillState::kPreEv], F->copy);
            S->pre_e.push_back(cand[(size_t) j].e);
        }
        glmd::mmq_zero_gaps(S->pbuf, n, P.stride, Ly.blob, S->pbuf_bytes, F->copy);   // glm-dsa B15.2
        cudaEventRecord(S->ev_pready, F->copy);
        if (S->trace) {
            cudaEventRecord(S->tr[(size_t) il].pre, F->copy);
            S->tr[(size_t) il].pre_n = n;
        }
        S->pre_layer = il;
        S->pre_issued += (uint64_t) n;
    };

    // the CPU lane's stream (x down, the rows' tokens down) and its pinned buffers
    const auto cpu_bufs = [&](int cpu_nrows) {
        bool ok = true;
        if (S->xs == nullptr)
            ok = cudaStreamCreateWithFlags(&S->xs, cudaStreamNonBlocking) == cudaSuccess &&
                 cudaEventCreateWithFlags(&S->ev_x, cudaEventDisableTiming) == cudaSuccess &&
                 cudaEventCreateWithFlags(&S->ev_out, cudaEventDisableTiming) == cudaSuccess;
        if (ok && S->x_h_n < (size_t) T * E) {
            if (S->x_h) cudaFreeHost(S->x_h);
            S->x_h_n = (size_t) T * E;
            // (portable when the other part may compute a share: its copy stream reads x from here)
            ok = cudaHostAlloc((void**) &S->x_h, S->x_h_n * sizeof(float),
                               S->ev_xh != nullptr ? cudaHostAllocPortable : cudaHostAllocDefault) == cudaSuccess;
        }
        if (ok && S->rows_h_n < (size_t) cpu_nrows) {
            if (S->rt_h) cudaFreeHost(S->rt_h);
            if (S->out_h) cudaFreeHost(S->out_h);
            // (what this layer needs and a quarter more, at most a chunk's routes: T x K rows of n_embd floats
            // would be 2 GB of pinned memory at 16K tokens)
            S->rows_h_n = std::min((size_t) T * K, (size_t) cpu_nrows + (size_t) cpu_nrows / 4 + 64);
            ok = cudaHostAlloc((void**) &S->rt_h, S->rows_h_n * sizeof(int), cudaHostAllocDefault) == cudaSuccess &&
                 cudaHostAlloc((void**) &S->out_h, S->rows_h_n * E * sizeof(float), cudaHostAllocDefault) == cudaSuccess;
        }
        return ok;
    };

    // KV streaming: a DSA layer's cache before the chunk (whole pages: a chunk starting inside one finds it complete)
    // goes into the stage on kv_ss once the work queued so far has read the stage, so the layers before that DSA
    // layer overlap the copy (glm DSA layers have recurrent ones between them)
    const auto kv_stage_bytes = [&]() { return (size_t) ((p0 + kv_->page - 1) / kv_->page) * kv_->page * kv_->row_bytes; };
    const auto kv_dsa_from = [&](int il) {
        for (; il < l1_; ++il)
            if (!g.is_recr(il)) return il;
        return -1;
    };
    const auto kv_prefetch = [&](int il) -> bool {
        if (S->kv_ss == nullptr || kv_ == nullptr || p0 <= 0 || il < 0 || kv_->host[(size_t) il] == nullptr ||
            g.arch == GlmArch::GlmDsa)   // (L1-6: glm-dsa stages in glm_prefill_dsa.cu)
            return true;
        if (!glmfast::cuda_ok(cudaEventRecord(S->kv_free, s), "glm prefill: the KV stage", err) ||
            !glmfast::cuda_ok(cudaStreamWaitEvent(S->kv_ss, S->kv_free, 0), "glm prefill: the KV stage", err) ||
            !glmfast::cuda_ok(cudaMemcpyAsync(S->kv_stage, kv_->host[(size_t) il], kv_stage_bytes(), cudaMemcpyDefault,
                                              S->kv_ss), "glm prefill: the KV stage", err) ||
            !glmfast::cuda_ok(cudaEventRecord(S->kv_ready, S->kv_ss), "glm prefill: the KV stage", err))
            return false;
        S->kv_next = il;
        return true;
    };
    // MAYA_GLM_PREFILL_CALC: the other part computes a share of this half's EXL3 MoE layers - its buffers in its
    // own prompt carve, laid out for this chunk (idle until its half: prefill_run's turn() keeps the streams apart)
    Glm5Model* const C = S->calc;
    bool calc_half = false;
    if (C != nullptr) {
        std::string why;
        if ((size_t) T > S->c_n)
            why = "the pinned buffers hold " + std::to_string(S->c_n) + " tokens";
        else if (C->pf_->calc_carve(T, S->gstride, E, K, g.n_expert, why))
            calc_half = true;
        if (!calc_half)
            std::fprintf(stderr, "glm prefill: CUDA%d computes no share of CUDA%d's experts in this chunk (%s)\n",
                         C->dev_, dev_, why.c_str());
    }
    // ... and its balance, from a helped layer's two lanes (both from its plan): this GPU's staged copies against the
    // other GPU's sum on the host plus its way up here (at this link's measured rate) - the share is nudged until they
    // end together (MAYA_GLM_PREFILL_CALC_SHARE: fixed)
    const auto calc_balance = [&]() {
        S->calc_measure = false;
        if (C == nullptr) return;
        float ta = 0.0f, tb = 0.0f;
        bool ok = cudaEventElapsedTime(&ta, S->ev_ca0, S->ev_a1) == cudaSuccess;
        cudaSetDevice(C->dev_);   // (the other lane's events are on its GPU)
        ok = ok && cudaEventElapsedTime(&tb, C->pf_->cev_t0, C->pf_->cev_done[PrefillState::kCalcPieces - 1]) == cudaSuccess;
        cudaSetDevice(dev_);
        if (!ok) {
            const cudaError_t e = cudaGetLastError();
            std::fprintf(stderr, "glm prefill: CUDA%d the waiting GPU's lane times did not read (%s) - its share stays %.2f\n",
                         dev_, cudaGetErrorString(e), S->calc_share);
            return;
        }
        const double rate = S->calc_bytes_a > 0.0 && ta > 0.5f ? S->calc_bytes_a / ta : 0.0;   // bytes a ms
        const double up = rate > 0.0 ? (double) S->calc_T * E * sizeof(float) / rate : 0.0;
        if (S->trace && S->calc_il >= 0) {
            S->tr[(size_t) S->calc_il].calc_a = ta;
            S->tr[(size_t) S->calc_il].calc_b = tb + up;
        }
        if (S->calc_fixed || tb <= 0.5f) return;
        const double want = std::max(1.0, (double) ta - up);
        S->calc_share = std::min(0.9, std::max(0.05, S->calc_share * std::min(1.25, std::max(0.8, std::sqrt(want / tb)))));
    };
    S->mark("start", s);
    const bool hop_on = S->sev_hop;   // (this chunk's hand-over, if it came over one: read once, here)
    S->sev_hop = false;
    if (S->stages) {   // (the stage line's events: the chunk's span starts here; the counters reset as the line prints)
        S->sn = 0;
        S->sev_layer.clear();
        if (S->sev_a != nullptr) cudaEventRecord(S->sev_a, s);
    }
    if (!kv_prefetch(kv_dsa_from(l0_))) return false;   // (the layers before the first DSA layer run meanwhile)
    // glm-dsa B9.9 (re-ported GPU day 1): prefill_stream_early runs a later part's pass up to here while the parts before
    // it compute (prestage_only: it stops after the prestage - without this return it ran the whole part on a residual
    // the hop had not delivered yet: NaN routes at the part's first MoE layer); the real pass then skips that prestage
    // (early_take).  Neither is ever set on Flash (prefill_stream_early returns at once off glm-dsa).
    if (!glmpfs::early_take(this, p0, T)) prestage(next_moe(l0_));   // (the dense layers before the first MoE one run meanwhile)
    if (glmpfs::prestage_only(this)) return true;
    for (auto& t : S->tr) t.on = false;
    // ---- the STAGGERED HALF-CHUNK PIPELINE (a linked helper): the chunk's rows in two halves A / B, staggered by one
    //      layer - a layer's helper experts for one half run on the helper while this GPU runs the other half's
    //      attention and its own experts (per layer ~max(this GPU, helper) instead of their sum).  B's attention at
    //      layer l reads A's cache rows of layer l, written first (the same stream).  Each half's helper call has an
    //      exchange slot of its own (pf_slot_layout); its sum is added just before that half's next layer.  A layer
    //      whose plan is not the helper's alone (the CPU lane, prestage, disk) runs whole, the halves joined before.
    //      MAYA_GLM_PF_PIPE=0: off; MAYA_GLM_PF_PIPE_MIN=<tokens>: the shortest chunk split (default 512).
    static const int pipe_env = [] {
        const char* v = getenv("MAYA_GLM_PF_PIPE");
        return v == nullptr ? -1 : std::atoi(v);
    }();
    static const int pipe_min = [] {
        const char* v = getenv("MAYA_GLM_PF_PIPE_MIN");
        return v != nullptr ? std::max(256, std::atoi(v)) : 512;
    }();
    const int64_t p0_full = p0;
    const int T_full = T;
    const int TA = std::max(128, (T_full / 2 + 64) / 128 * 128), TB = T_full - TA;   // (A: whole 128-row tiles)
    bool pipe = pipe_env != 0 && link_pf_on && F->helper.pf_ready() && T_full >= pipe_min && TB > 0 &&
                TB <= F->helper.pf_slot_cap() && C == nullptr && !S->trace && l0_ == 0 &&
                l1_ == g.n_layers && split_next_ == nullptr;
    const auto pipe_moe = [&](int il) { return link_pf_for(il) && disk_only(il).empty(); };
    // An EXL3 pack's helper layers run whole unless MAYA_GLM_PF_PIPE=1: the helper decodes each expert's weights for
    // every call, so two halves decode them twice - measured on a Radeon 8065S + V100, the halves read a 2K prompt
    // ~30 % slower and an 8K one no faster than whole chunks
    const auto pipe_x3_whole = [&](int il) { return pipe_env != 1 && F->L[(size_t) il].exl3; };
    std::vector<char> pipe_l((size_t) std::max(0, l1_), 0);
    int pipe_n = 0;
    if (pipe)
        for (int il = l0_; il < l1_; ++il) {
            const auto& Ly = F->L[(size_t) il];
            const int nx = next_moe(il + 1);
            const auto ok = [&](int l) { return pipe_moe(l) && !pipe_x3_whole(l); };
            pipe_l[(size_t) il] = !Ly.moe || (ok(il) && (nx >= l1_ || ok(nx)));
            pipe_n += Ly.moe && pipe_l[(size_t) il];
        }
    if (pipe_n == 0) pipe = false;
    std::string pipe_whole;   // (the MoE layers that run whole: for the start line)
    if (pipe)
        for (int il = l0_; il < l1_; ++il)
            if (F->L[(size_t) il].moe && !pipe_l[(size_t) il])
                pipe_whole += (pipe_whole.empty() ? "" : ",") + std::to_string(il);
    // the rows of the chunk (h -1) or of half h (0: A, 1: B): every per-row buffer, T, p0 and the DSA io point there
    struct RowView { float *R, *x, *mixer, *ffn, *pre, *post, *comb, *ss, *mix; uint16_t* x16; uint8_t* keep; };
    const RowView rv_full{S->R, S->x, S->mixer, S->ffn, S->pre, S->post, S->comb, S->ss, S->mix, S->x16, pio.keep};
    const size_t keep_a = pio.keep != nullptr ? glmpf::keep_bytes(g, (size_t) TA, (int64_t) S->max_pools, false) : 0;
    const auto set_rows = [&](int h) {
        const size_t t0 = h == 1 ? (size_t) TA : 0, e = (size_t) E;
        S->R = rv_full.R + t0 * (g.mhc() ? 4 : 1) * e;   // (mHC: 4 streams a row; glm-dsa: the plain residual)
        S->x = rv_full.x + t0 * e;
        S->x16 = rv_full.x16 + t0 * e;
        S->mixer = rv_full.mixer + t0 * e;
        S->ffn = rv_full.ffn + t0 * e;
        S->pre = rv_full.pre + t0 * 4;
        S->post = rv_full.post + t0 * 4;
        S->comb = rv_full.comb + t0 * 16;
        S->ss = rv_full.ss + t0;
        S->mix = rv_full.mix + t0 * 24;
        T = h < 0 ? T_full : (h == 0 ? TA : TB);
        p0 = p0_full + (int64_t) t0;
        pio.x = S->x;
        pio.x16 = S->x16;
        pio.mixer = S->mixer;
        pio.R = S->R;
        pio.T = T;
        pio.p0 = p0;
        pio.keep = rv_full.keep == nullptr ? nullptr : rv_full.keep + (h == 1 ? keep_a : 0);   // (B's selection apart)
    };
    // a half's helper call in flight (index 2: the whole chunk's, joined in its layer); its sum added by hlp_finish
    struct HlpPend {
        std::thread th;
        bool ok = true, live = false;
        std::string err;
        double ms = 0.0;
        cudaEvent_t ev = nullptr;      // the call's inputs copied down (on S->xs)
        cudaEvent_t ev_in = nullptr;   // the call's output copied up (on S->xs_in)
        bool in_copied = false;
        bool out_fp16 = false;
        float* ffn = nullptr;
        float* mixer = nullptr;     // idle staging buffer on lead GPU for SDMA H2D copy-in
        int64_t n = 0;
        int nh = 0, nrows = 0, slot = 0;
        ~HlpPend() {
            if (th.joinable()) th.join();
            if (ev != nullptr) cudaEventDestroy(ev);
            if (ev_in != nullptr) cudaEventDestroy(ev_in);
        }
    } hp[3];
    std::mutex link_mx;   // (one helper call at a time: the control block holds one)
    double pipe_wait_ms = 0.0, pipe_hlp_ms = 0.0;   // (the pipeline's line: this host's waits on the helper, its time)
    const auto hlp_finish = [&](int h) -> bool {
        HlpPend& H = hp[h];
        if (!H.live) return true;
        H.live = false;
        const auto tw = std::chrono::steady_clock::now();
        if (H.th.joinable()) H.th.join();
        if (h < 2) {
            pipe_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw).count();
            pipe_hlp_ms += H.ms;
        }
        if (!H.ok) {
            err = H.err.empty() ? "glm prefill: the linked helper's prompt experts failed" : H.err;
            return false;
        }
        const unsigned grid = (unsigned) std::min<int64_t>(4096, (H.n + 255) / 256);
        if (F->helper.pf_local() && H.mixer != nullptr) {
            if (H.in_copied) {
                cudaStreamWaitEvent(s, H.ev_in, 0);
            } else {
                const size_t nb = (size_t) H.n * (H.out_fp16 ? sizeof(uint16_t) : sizeof(float));
                cudaMemcpyAsync(H.mixer, F->helper.pf_out(H.slot), nb, cudaMemcpyHostToDevice, s);
            }
            if (H.out_fp16)
                add_f16_to_f32_kernel<<<grid, 256, 0, s>>>(H.ffn, (const uint16_t*) H.mixer, H.n);
            else
                add_f32_kernel<<<grid, 256, 0, s>>>(H.ffn, H.mixer, H.n);
        } else {
            add_f32_kernel<<<grid, 256, 0, s>>>(H.ffn, F->helper.pf_out_dev(H.slot), H.n);
        }
        S->cpu_experts += (uint64_t) H.nh;
        S->cpu_rows += (uint64_t) H.nrows;
        S->ms_cpu += H.ms;
        S->mark("moe_link", s);
        return true;
    };
    {
        static bool said = false;
        if (pipe && !said) {
            said = true;
            std::fprintf(stderr, "glm prefill: staggered half-chunk pipeline on (%d MoE layers; whole: %s; halves %d + %d "
                                 "tokens, MAYA_GLM_PF_PIPE=0: off)\n", pipe_n,
                         pipe_whole.empty() ? "none" : pipe_whole.c_str(), TA, TB);
        }
    }
    const auto layer_step = [&](const int il, const int hh) -> bool {
        progress_at("the prompt: layer", il);   // a layer is the serve watchdog's heartbeat (issue #40)
        progress_beat();
        const auto& Ly = F->L[(size_t) il];
        const bool skip_output = tail_skip && il == g.n_layers - 1;
        const int slot = hh < 0 ? 0 : hh + 1;   // (the helper exchange's slot for these rows)
        HlpPend& H = hp[hh < 0 ? 2 : hh];
        S->check_il = il;   // (MAYA_GLM_PREFILL_CHECK's layer)
        if (pipe)   // (the union scratch is reused: the other half's routes must have gone down to the helper)
            for (const auto& q : hp)
                if (q.ev != nullptr) cudaStreamWaitEvent(s, q.ev, 0);
        if (S->trace) cudaEventRecord(S->tr[(size_t) il].start, s);
        hc_read(il == l0_ ? nullptr : S->ffn, Ly.hc_attn_fn, Ly.hc_attn_scale, Ly.hc_attn_base, Ly.attn_norm);
        S->mark("hc", s);
        // S->R: the layer's input rows - the DFlash drafter's features when it reads this layer (the stream means go
        // out through S->mixer, which this layer's mixer writes only after)
        dflash_capture(il, S->R, T, p0, S->mixer, T, s);
        dump_row("attn_norm-" + std::to_string(il), S->x, E);
        if (glmfast::dt_on())
            std::fprintf(stderr, "DT pf %lld/%d l%d x=%016llx\n", (long long) p0, T, il, dt_hash(S->x, (int64_t) T * E, s));
        // KV streaming: the layer's cache before the chunk, from its host copy into the staging copy (whole pages: a
        // chunk starting inside one finds it complete), which the chunk's rows are written into too and the attention
        // reads; the host copy and the resident slots get the chunk's rows as well (dsa_prep)
        uint8_t* const kv_host = !Ly.recr && kv_ != nullptr && g.arch != GlmArch::GlmDsa ? kv_->host[(size_t) il] : nullptr;
        if (kv_host != nullptr && p0 > 0) {
            if (S->kv_next == il && hh <= 0) {   // staged on kv_ss meanwhile (half B: never - A's rows went in after)
                if (!glmfast::cuda_ok(cudaStreamWaitEvent(s, S->kv_ready, 0), "glm prefill: the KV stage wait", err))
                    return false;
                S->kv_next = -1;
                S->mark("kv_wait", s);
            } else {
                if (!glmfast::cuda_ok(cudaMemcpyAsync(S->kv_stage, kv_host, kv_stage_bytes(), cudaMemcpyDefault, s),
                                      "glm prefill: the KV stage", err))
                    return false;
                S->mark("kv_stage", s);
            }
        }
        uint16_t* const lat = kv_host != nullptr ? (uint16_t*) S->kv_stage : (uint16_t*) (state_ + dsa_lat_[(size_t) il]);

        // ---- the mixer, in sub-batches of msub tokens (the recurrences carry their state across)
        if (g.arch == GlmArch::GlmDsa && !Ly.recr) { pio.skip_output = skip_output; if (!glmpf::dsa_layer(pio, il, err)) return false; if (glmfast::prefill_submit()) glmfast::submit_queued(s); } else {   // glm-dsa B9.6 (+ Windows HIP's MAYA_GLM_PREFILL_FLUSH kick, as below)
        const int msub = Ly.recr ? S->sub_kda : S->sub;
        const bool w16_c = prefill_w16_cache_on() && T > msub;
        const uint16_t* kda_pre[4] = {};
        bool kda_inner[4] = {};
        uint16_t* kda_scratch = S->w16;
        int64_t kda_scratch_elems = S->w16_elems;
        const uint16_t* kda_aux_out = nullptr;
        const uint16_t* kda_fb16 = nullptr;
        const uint16_t* kda_gb16 = nullptr;
        const int kda_aux_n = 2 * HD + g.n_head;
        if (w16_c && Ly.recr) {
#if !defined(MAYA_USE_HIP)
            static const size_t res_qkv_res_bytes = [] {
                const char* v = getenv("MAYA_GLM_RES_QKV_RESERVE_MB");
                const long mb = v ? std::atol(v) : 240L;
                return mb < 0 ? (size_t) 0 : (size_t) mb << 20;
            }();
            static const bool res_qkv_on = [] {
                const char* v = getenv("MAYA_GLM_RES_QKV");
                return v == nullptr || std::atoi(v) != 0;
            }();
            if (res_qkv_on && !pre_w16_inner && g_.arch != GlmArch::GlmDsa &&
                Ly.q.type == maya::kernels::exl3::kTypeEXL3 && Ly.k.type == maya::kernels::exl3::kTypeEXL3 &&
                Ly.v.type == maya::kernels::exl3::kTypeEXL3 && (DI % 128) == 0 && (E % 128) == 0) {
                if ((int) S->res_qkv.size() <= il) {
                    S->res_qkv.resize((size_t) il + 1, nullptr);
                    S->res_out.resize((size_t) il + 1, nullptr);
                    S->res_tried.resize((size_t) il + 1, 0);
                }
                if (S->res_tried[(size_t) il] == 0) {
                    // Pass 1: prioritize attn_qkv (192 MiB) across ALL KDA layers on this GPU first
                    S->res_tried[(size_t) il] = 1;
                    size_t free_b = 0, tot_b = 0;
                    cudaMemGetInfo(&free_b, &tot_b);
                    const size_t qkv_b = (size_t) 3 * (size_t) DI * (size_t) E * sizeof(uint16_t);
                    if (free_b >= qkv_b + res_qkv_res_bytes) {
                        uint16_t* p_qkv = nullptr;
                        if (cudaMalloc(&p_qkv, qkv_b) == cudaSuccess) {
                            maya::kernels::exl3::reconstruct_rows(*(const maya::kernels::exl3::Mat*) Ly.q.q, p_qkv, false, s);
                            maya::kernels::exl3::reconstruct_rows(*(const maya::kernels::exl3::Mat*) Ly.k.q, p_qkv + (size_t) DI * E, false, s);
                            maya::kernels::exl3::reconstruct_rows(*(const maya::kernels::exl3::Mat*) Ly.v.q, p_qkv + (size_t) 2 * DI * E, false, s);
                            S->res_qkv[(size_t) il] = p_qkv;
                            std::fprintf(stderr, "glm prefill: CUDA%d cached resident FP16 attn_qkv for layer %d (%.0f MiB; %.0f MiB left)\n",
                                         dev_, il, (double) qkv_b / 1048576.0, (double) (free_b - qkv_b) / 1048576.0);
                        } else {
                            cudaGetLastError();
                        }
                    }
                } else if (S->res_tried[(size_t) il] == 1) {
                    // Pass 2 (chunk 2+): fill any remaining excess VRAM above reserve with attn_out (64 MiB)
                    S->res_tried[(size_t) il] = 2;
                    size_t free_b = 0, tot_b = 0;
                    cudaMemGetInfo(&free_b, &tot_b);
                    const size_t out_b = (size_t) E * (size_t) DI * sizeof(uint16_t);
                    if (Ly.out.type == maya::kernels::exl3::kTypeEXL3 && free_b >= out_b + res_qkv_res_bytes) {
                        uint16_t* p_out = nullptr;
                        if (cudaMalloc(&p_out, out_b) == cudaSuccess) {
                            maya::kernels::exl3::reconstruct_rows(*(const maya::kernels::exl3::Mat*) Ly.out.q, p_out, false, s);
                            S->res_out[(size_t) il] = p_out;
                            std::fprintf(stderr, "glm prefill: CUDA%d cached resident FP16 attn_out for layer %d (%.0f MiB; %.0f MiB left)\n",
                                         dev_, il, (double) out_b / 1048576.0, (double) (free_b - out_b) / 1048576.0);
                        } else {
                            cudaGetLastError();
                        }
                    }
                }
            }
#endif
            const uint16_t* rq = ((int) S->res_qkv.size() > il) ? S->res_qkv[(size_t) il] : nullptr;
            const uint16_t* ro = ((int) S->res_out.size() > il) ? S->res_out[(size_t) il] : nullptr;
            const WSlot* kws[4] = {rq ? nullptr : &Ly.q, rq ? nullptr : &Ly.k, rq ? nullptr : &Ly.v,
                                   (skip_output || ro) ? nullptr : &Ly.out};
            const int kNs[4] = {DI, DI, DI, E};
            const int kKs[4] = {E, E, E, DI};
            pre_cache_exl3(kws, kNs, kKs, 4, kda_pre, kda_inner, kda_scratch, kda_scratch_elems, 1u << 3);
            if (rq) {
                kda_pre[0] = rq;
                kda_pre[1] = rq + (size_t) DI * E;
                kda_pre[2] = rq + (size_t) 2 * DI * E;
            }
            if (ro && !skip_output) kda_pre[3] = ro;
            const int64_t need_aux = (int64_t) kda_aux_n * E + (int64_t) T * kda_aux_n + 2 * (int64_t) DI * HD;
            if (prefill_bf16_tc_on() && g_.arch != GlmArch::GlmDsa && need_aux <= kda_scratch_elems) {
                const __half h_one = __float2half(1.0f), h_zero = __float2half(0.0f);
                uint16_t* aux_w16 = kda_scratch;
                gb::bf16_to_f16(Ly.f_a, aux_w16, (int64_t) HD * E, s);
                gb::bf16_to_f16(Ly.g_a, aux_w16 + (int64_t) HD * E, (int64_t) HD * E, s);
                gb::bf16_to_f16(Ly.beta, aux_w16 + 2 * (int64_t) HD * E, (int64_t) g.n_head * E, s);
                uint16_t* aux_o = aux_w16 + (int64_t) kda_aux_n * E;
                blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, kda_aux_n, T, E, &h_one, aux_w16,
                                     CUDA_R_16F, E, S->x16, CUDA_R_16F, E, &h_zero, aux_o, CUDA_R_16F, kda_aux_n,
                                     CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                        "gemm kda aux packed f16");
                uint16_t* fb = aux_o + (int64_t) T * kda_aux_n;
                uint16_t* gbw = fb + (int64_t) DI * HD;
                gb::bf16_to_f16(Ly.f_b, fb, (int64_t) DI * HD, s);
                gb::bf16_to_f16(Ly.g_b, gbw, (int64_t) DI * HD, s);
                kda_aux_out = aux_o;
                kda_fb16 = fb;
                kda_gb16 = gbw;
                kda_scratch = gbw + (int64_t) DI * HD;
                kda_scratch_elems -= need_aux;
            }
        }
        const uint16_t* dsa_pre[5] = {};
        bool dsa_inner[5] = {};
        uint16_t* dsa_scratch = S->w16;
        int64_t dsa_scratch_elems = S->w16_elems;
        const uint16_t* dsa_aux_out = nullptr;
        const uint16_t* dsa_kb16 = nullptr;
        const uint16_t* dsa_vb16 = nullptr;
        const int dsa_aux_n = 2 * g.idx_key + g.idx_heads;
        if (w16_c && !Ly.recr) {
            const WSlot* dws[5] = {&Ly.q_a, &Ly.kv_a, &Ly.q_b, Ly.idx_q_b_x.q != nullptr ? &Ly.idx_q_b_x : nullptr,
                                   skip_output ? nullptr : &Ly.out};
            const int dNs[5] = {g.q_lora, g.kv_lora, g.n_head * g.qk_nope, g.idx_heads * g.idx_key, E};
            const int dKs[5] = {E, E, g.q_lora, g.q_lora, g.n_head * g.v_head};
            pre_cache_exl3(dws, dNs, dKs, 5, dsa_pre, dsa_inner, dsa_scratch, dsa_scratch_elems, 0x1Fu);
            const int64_t need_daux = (int64_t) dsa_aux_n * E + (int64_t) T * dsa_aux_n;
            if (prefill_bf16_tc_on() && g_.arch != GlmArch::GlmDsa && need_daux <= dsa_scratch_elems) {
                const __half h_one = __float2half(1.0f), h_zero = __float2half(0.0f);
                uint16_t* aw16 = dsa_scratch;
                gb::bf16_to_f16(Ly.idx_k, aw16, (int64_t) g.idx_key * E, s);
                gb::bf16_to_f16(Ly.idx_gate, aw16 + (int64_t) g.idx_key * E, (int64_t) g.idx_key * E, s);
                gb::bf16_to_f16(Ly.idx_proj, aw16 + 2 * (int64_t) g.idx_key * E, (int64_t) g.idx_heads * E, s);
                uint16_t* ao = aw16 + (int64_t) dsa_aux_n * E;
                blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, dsa_aux_n, T, E, &h_one, aw16,
                                     CUDA_R_16F, E, S->x16, CUDA_R_16F, E, &h_zero, ao, CUDA_R_16F, dsa_aux_n,
                                     CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                        "gemm dsa aux packed f16");
                dsa_aux_out = ao;
                dsa_scratch = ao + (int64_t) T * dsa_aux_n;
                dsa_scratch_elems -= need_daux;
            }
#if !defined(MAYA_USE_HIP)
            const int64_t kb_elems = (int64_t) g.n_head * g.kv_lora * g.qk_nope;
            const int64_t vb_elems = (int64_t) g.n_head * g.v_head * g.kv_lora;
            if (prefill_bf16_tc_on() && g_.arch != GlmArch::GlmDsa && kb_elems + vb_elems <= dsa_scratch_elems) {
                gb::bf16_to_f16(Ly.k_b, dsa_scratch, kb_elems, s);
                gb::bf16_to_f16(Ly.v_b, dsa_scratch + kb_elems, vb_elems, s);
                dsa_kb16 = dsa_scratch;
                dsa_vb16 = dsa_scratch + kb_elems;
                dsa_scratch += kb_elems + vb_elems;
                dsa_scratch_elems -= kb_elems + vb_elems;
            }
#endif
        }
        static const bool kda_fused_qkv = [] {
            const char* v = getenv("MAYA_GLM_KDA_FUSED_QKV");
            return v == nullptr || std::atoi(v) != 0;
        }();
        static const int kda_split_cfg = [] {
            const char* v = getenv("MAYA_GLM_KDA_SPLIT");
            const int n = v ? std::atoi(v) : 2;
            return (n == 2 || n == 4 || n == 8) ? n : 0;
        }();
        static const bool kda_chunk_cfg = [] {
            const char* v = getenv("MAYA_GLM_KDA_CHUNK");
            return v != nullptr && std::atoi(v) != 0;
        }();
        const bool kda_can_fused_qkv = Ly.recr && kda_fused_qkv && g_.arch != GlmArch::GlmDsa && g.d_conv == 4 &&
            kda_pre[0] != nullptr && !kda_inner[0] && !kda_inner[1] && !kda_inner[2] &&
            kda_pre[1] == kda_pre[0] + (size_t) DI * E &&
            kda_pre[2] == kda_pre[1] + (size_t) DI * E &&
            (int64_t) (3 * DI) <= 2 * S->w32_elems;
        const bool kda_can_compact_full = kda_can_fused_qkv && kda_aux_out != nullptr &&
            kda_split_cfg > 0 && !kda_chunk_cfg && !maya::kernels::glm_v100::is_sm70_device(dev_) &&
            getenv("MAYA_GLM_KDA_SPLIT_CHECK") == nullptr && (DI == g.n_head * 128) && (T > msub);
        // Compact single-pass KDA layout: conv[0..2] (3*T*DI*4B) + union(Y16 3*T*DI*2B, g1 T*DI*4B + g2_f16 T*DI*2B + fa/ga/beta)
        // with out16 (T*DI*2B) aliased over dead conv[0] after kda_rec_split. Fits T=3072 in ~455 MB inside S->uni!
        int compact_step = 0;
        if (kda_can_compact_full) {
            auto kda_compact_need = [&](int step) -> size_t {
                Carve ctest{nullptr};
                for (int i = 0; i < 3; ++i) ctest.take<float>((size_t) step * DI);
                Carve cy = ctest;
                cy.take<uint16_t>((size_t) 3 * (size_t) step * DI);
                Carve cg = ctest;
                cg.take<float>((size_t) step * DI);
                cg.take<uint16_t>((size_t) step * DI);
                cg.take<uint16_t>((size_t) step * HD);
                cg.take<uint16_t>((size_t) step * HD);
                cg.take<float>((size_t) step * g.n_head);
                return std::max(cy.off, cg.off);
            };
            for (int div = 1; div <= 4; ++div) {
                const int step = (T + div - 1) / div;
                if (step <= msub) break;
                if (kda_compact_need(step) <= S->uni_bytes) {
                    compact_step = step;
                    break;
                }
            }
        }
        const bool kda_compact_full = compact_step > 0;
        const int loop_step = kda_compact_full ? compact_step : msub;
        for (int t0 = 0; t0 < T; t0 += loop_step) {
            const int tn = std::min(loop_step, T - t0);
            const float* xs = S->x + (size_t) t0 * E;
            const uint16_t* x16 = S->x16 + (size_t) t0 * E;
            float* mixer = S->mixer + (size_t) t0 * E;
            if (Ly.recr) {
                Carve c{S->uni};
                KdaBufs B{};
                uint16_t* compact_y16 = nullptr;
                if (kda_compact_full) {
                    for (int i = 0; i < 3; ++i) B.conv[i] = c.take<float>((size_t) tn * DI);
                    Carve cy = c;
                    compact_y16 = cy.take<uint16_t>((size_t) 3 * (size_t) tn * DI);
                    B.g1 = c.take<float>((size_t) tn * DI);
                    B.g2 = reinterpret_cast<float*>(c.take<uint16_t>((size_t) tn * DI));
                    B.fa = reinterpret_cast<float*>(c.take<uint16_t>((size_t) tn * HD));
                    B.ga = reinterpret_cast<float*>(c.take<uint16_t>((size_t) tn * HD));
                    B.beta = c.take<float>((size_t) tn * g.n_head);
                    // out16 is written only after kda_rec_split finishes reading conv[0] (q)!
                    B.out16 = reinterpret_cast<uint16_t*>(B.conv[0]);
                } else {
                    B = carve_kda(c, (size_t) tn, g);
                }
                float* cst = state_ + kda_conv_[(size_t) il];
                const bool did_qkv_conv = kda_can_fused_qkv;
                const bool fuse_qk_norm = did_qkv_conv && kda_split_cfg > 0 && !kda_chunk_cfg &&
                    !maya::kernels::glm_v100::is_sm70_device(dev_) &&
                    getenv("MAYA_GLM_KDA_SPLIT_CHECK") == nullptr && (DI == g.n_head * 128);
                if (did_qkv_conv) {
                    // On compact full-T pass, compact_y16 overlaps g1/g2 (dead during QKV); else idle B.proj[0].
                    uint16_t* Y16 = kda_compact_full ? compact_y16 : reinterpret_cast<uint16_t*>(B.proj[0]);
                    const __half h_one = __float2half(1.0f), h_zero = __float2half(0.0f);
                    const int max_step = tn;
                    for (int r = 0; r < tn; r += max_step) {
                        const int cur = std::min(max_step, tn - r);
                        const cublasStatus_t st = cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, 3 * DI, cur, E, &h_one,
                                                               kda_pre[0], CUDA_R_16F, E, x16 + (size_t) r * E, CUDA_R_16F, E,
                                                               &h_zero, Y16, CUDA_R_16F, 3 * DI, CUBLAS_COMPUTE_16F,
                                                               CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                        gemm_fail(st, "gemm f16 kda qkv", kda_pre[0], x16 + (size_t) r * E, Y16, 3 * DI, cur, E, E, E, 3 * DI);
                        blas_ck(st, "gemm f16 kda qkv");
                        const dim3 gc((unsigned) g.n_head, (unsigned) ((cur + kQkvConvRun - 1) / kQkvConvRun), 3u);
                        if (fuse_qk_norm)
                            kda_conv_qkv16_kernel<3, true><<<gc, 128, 0, s>>>(
                                Y16, Ly.conv[0], Ly.conv[1], Ly.conv[2], cst,
                                B.conv[0] + (size_t) r * DI, B.conv[1] + (size_t) r * DI, B.conv[2] + (size_t) r * DI, cur, DI);
                        else
                            kda_conv_qkv16_kernel<3, false><<<gc, 128, 0, s>>>(
                                Y16, Ly.conv[0], Ly.conv[1], Ly.conv[2], cst,
                                B.conv[0] + (size_t) r * DI, B.conv[1] + (size_t) r * DI, B.conv[2] + (size_t) r * DI, cur, DI);
                        kda_conv_state_qkv16_kernel<<<(unsigned) ((3 * DI + 255) / 256), 256, 0, s>>>(
                            Y16, cst, cur, DI, g.d_conv);
                    }
                    if (kda_aux_out == nullptr) {
                        sgemm_bf16_x16(Ly.f_a, HD, E, xs, x16, E, B.fa, HD, tn, 1.0f);
                        sgemm_bf16_x16(Ly.g_a, HD, E, xs, x16, E, B.ga, HD, tn, 1.0f);
                        sgemm_bf16_x16(Ly.beta, g.n_head, E, xs, x16, E, B.beta, g.n_head, tn, 1.0f);
                    }
                } else {
                    if (kda_pre[0] != nullptr || !hgemm_exl3_rot(Ly.q, DI, E, xs, E, B.proj[0], DI, tn, kda_scratch, kda_scratch_elems))
                        hgemm_cached(kda_pre[0], kda_inner[0], Ly.q, DI, E, x16, E, B.proj[0], DI, tn, kda_scratch, kda_scratch_elems);
                    if (kda_pre[1] != nullptr || !hgemm_exl3_rot(Ly.k, DI, E, xs, E, B.proj[1], DI, tn, kda_scratch, kda_scratch_elems))
                        hgemm_cached(kda_pre[1], kda_inner[1], Ly.k, DI, E, x16, E, B.proj[1], DI, tn, kda_scratch, kda_scratch_elems);
                    if (kda_pre[2] != nullptr || !hgemm_exl3_rot(Ly.v, DI, E, xs, E, B.proj[2], DI, tn, kda_scratch, kda_scratch_elems))
                        hgemm_cached(kda_pre[2], kda_inner[2], Ly.v, DI, E, x16, E, B.proj[2], DI, tn, kda_scratch, kda_scratch_elems);
                    if (kda_aux_out == nullptr) {
                        sgemm_bf16_x16(Ly.f_a, HD, E, xs, x16, E, B.fa, HD, tn, 1.0f);
                        sgemm_bf16_x16(Ly.g_a, HD, E, xs, x16, E, B.ga, HD, tn, 1.0f);
                        sgemm_bf16_x16(Ly.beta, g.n_head, E, xs, x16, E, B.beta, g.n_head, tn, 1.0f);
                    }
                    const float* pr[3] = {B.proj[0], B.proj[1], B.proj[2]};
                    float* cv[3] = {B.conv[0], B.conv[1], B.conv[2]};
                    gb::kda_conv(pr, Ly.conv, cst, cv, tn, DI, g.d_conv, s);
                    gb::kda_conv_state(pr, cst, tn, DI, g.d_conv, s);
                }
                bool kda_g1_prepped = false;
                bool kda_g2_f16 = false;
                if (kda_aux_out != nullptr) {
                    uint16_t* fa16 = reinterpret_cast<uint16_t*>(B.fa);
                    uint16_t* ga16 = reinterpret_cast<uint16_t*>(B.ga);
                    const int64_t tot_aux = (int64_t) tn * kda_aux_n;
                    kda_aux_split_f16_kernel<<<(unsigned) std::min<int64_t>(2048, (tot_aux + 255) / 256), 256, 0, s>>>(
                        kda_aux_out + (size_t) t0 * kda_aux_n, fa16, ga16, B.beta, tn, HD, g.n_head);
                    if (fuse_qk_norm && (int64_t) DI <= 2 * S->w32_elems) {
                        const __half h_one = __float2half(1.0f), h_zero = __float2half(0.0f);
                        uint16_t* Y16 = reinterpret_cast<uint16_t*>(S->w32);
                        const int fb_step = (int) std::max<int64_t>(1, (2 * S->w32_elems) / (int64_t) DI);
                        for (int r = 0; r < tn; r += fb_step) {
                            const int cur = std::min(fb_step, tn - r);
                            blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, DI, cur, HD, &h_one, kda_fb16,
                                                 CUDA_R_16F, HD, fa16 + (size_t) r * HD, CUDA_R_16F, HD, &h_zero, Y16,
                                                 CUDA_R_16F, DI, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                                    "gemm kda f_b f16acc");
                            gb::kda_prep_g1_f16(Y16, B.g1 + (size_t) r * DI, Ly.dt_bias, Ly.ssm_a, g.kda_lb, g.n_head, cur, s);
                        }
                        blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, DI, tn, HD, &h_one, kda_gb16,
                                             CUDA_R_16F, HD, ga16, CUDA_R_16F, HD, &h_zero,
                                             reinterpret_cast<uint16_t*>(B.g2), CUDA_R_16F, DI,
                                             CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                                "gemm kda g_b f16acc");
                        kda_g1_prepped = true;
                        kda_g2_f16 = true;
                    } else {
                        blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, DI, tn, HD, &one, kda_fb16,
                                             CUDA_R_16F, HD, fa16, CUDA_R_16F, HD, &zero, B.g1, CUDA_R_32F, DI,
                                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                                "gemm kda f_b f16");
                        blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, DI, tn, HD, &one, kda_gb16,
                                             CUDA_R_16F, HD, ga16, CUDA_R_16F, HD, &zero, B.g2, CUDA_R_32F, DI,
                                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                                "gemm kda g_b f16");
                    }
                } else {
                    sgemm_bf16(Ly.f_b, DI, HD, B.fa, HD, B.g1, DI, tn, 1.0f);
                    sgemm_bf16(Ly.g_b, DI, HD, B.ga, HD, B.g2, DI, tn, 1.0f);
                }
                S->mark("kda_proj", s);
                // the recurrence over n_head x 4 blocks (kda_rec_split: the value columns are independent) instead of
                // one block a head - 32 blocks for a V100's 80 SMs.  Maya-S24, 27K prompts: kda_rec 4.7 / 5.1 -> 3.5 s
                // (8 blocks a head: 5.3 / 5.5 s); state and output within 1e-7 of the one-block kernel.
                // MAYA_GLM_KDA_SPLIT=0 / 8: the one-block kernel / 8 a head.  MAYA_GLM_KDA_SPLIT_CHECK=1 (debug):
                // the one-block kernel on a copy too, compared
                static const int kda_split = [] {
                    const char* v = getenv("MAYA_GLM_KDA_SPLIT");
                    const int n = v ? std::atoi(v) : 2;
                    return (n == 2 || n == 4 || n == 8) ? n : 0;
                }();
                float* Sl = state_ + kda_S_[(size_t) il];
                static const bool kda_v100_on = [] {
                    const char* v = getenv("MAYA_GLM_KDA_V100");
                    return v == nullptr || std::atoi(v) != 0;
                }();
                if (kda_v100_on && kda_split > 0 && getenv("MAYA_GLM_KDA_SPLIT_CHECK") == nullptr &&
                    maya::kernels::glm_v100::kda_rec_split(B.conv[0], B.conv[1], B.conv[2], B.g1, Ly.dt_bias, Ly.ssm_a,
                                                           g.kda_lb, B.beta, Sl, B.g2, Ly.ssm_norm, g.norm_eps, g.n_head,
                                                           tn, B.out16, s)) {
                    // Volta 8-token tiled warp-shuffle KDA recurrence
                } else if (kda_split > 0) {
                    static const bool chk = getenv("MAYA_GLM_KDA_SPLIT_CHECK") != nullptr;
                    const size_t sn = (size_t) g.n_head * 128 * 128, on = (size_t) tn * DI;
                    float* rs = nullptr;
                    __half* ro = nullptr;
                    if (chk && cudaMalloc(&rs, sn * 4) == cudaSuccess && cudaMalloc(&ro, on * 2) == cudaSuccess) {
                        cudaMemcpyAsync(rs, Sl, sn * 4, cudaMemcpyDeviceToDevice, s);
                        gb::kda_rec(B.conv[0], B.conv[1], B.conv[2], B.g1, Ly.dt_bias, Ly.ssm_a, g.kda_lb, B.beta, rs,
                                    B.g2, Ly.ssm_norm, g.norm_eps, g.n_head, tn, ro, s);
                    }
                    static const bool kda_chunk_on = [] {
                        const char* v = getenv("MAYA_GLM_KDA_CHUNK");
                        return v != nullptr && std::atoi(v) != 0;
                    }();
                    static const bool kda_chunk_fp32 = [] {
                        const char* v = getenv("MAYA_GLM_KDA_CHUNK_FP32");
                        return v != nullptr && std::atoi(v) != 0;
                    }();
                    const int64_t chunk_need = (int64_t) g.n_head * (6 * 32 * 128 + 2 * 32 * 32 + 128);
                    if (kda_chunk_on && tn >= 32 && S->w32_elems >= chunk_need) {
                        const int H = g.n_head;
                        const cublasComputeType_t ctype = kda_chunk_fp32 ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_FAST_TF32;
                        const float alpha1 = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
                        gb::kda_chunk_prep_all(B.conv[0], B.conv[1], B.g1, Ly.dt_bias, Ly.ssm_a, g.kda_lb, H, tn, s);
                        for (int c0 = 0; c0 < tn; c0 += 32) {
                            const int L = std::min(32, tn - c0);
                            float* ptr = S->w32;
                            float* K_dec   = ptr; ptr += (size_t) H * L * 128;
                            float* Q_dec   = ptr; ptr += (size_t) H * L * 128;
                            float* K_end   = ptr; ptr += (size_t) H * L * 128;
                            float* W_tilde = ptr; ptr += (size_t) H * L * 128;
                            float* U       = ptr; ptr += (size_t) H * L * 128;
                            float* O_buf   = ptr; ptr += (size_t) H * L * 128;
                            float* M_inv   = ptr; ptr += (size_t) H * L * L;
                            float* A_qk    = ptr; ptr += (size_t) H * L * L;
                            float* d_end   = ptr;
                            gb::kda_chunk_build(B.conv[0], B.conv[1], B.g1, B.beta,
                                                K_dec, Q_dec, K_end, d_end, M_inv, A_qk, H, c0, L, s);
                            // 1) KS = K_dec @ S -> W_tilde
                            blas_ck(cublasGemmStridedBatchedEx(S->blas, CUBLAS_OP_N, CUBLAS_OP_N, 128, L, 128,
                                &alpha1, Sl, CUDA_R_32F, 128, 128 * 128,
                                K_dec, CUDA_R_32F, 128, L * 128,
                                &beta0, W_tilde, CUDA_R_32F, 128, L * 128, H, ctype, CUBLAS_GEMM_DEFAULT), "kda_c1");
                            gb::kda_chunk_wtilde(B.conv[2], B.beta, W_tilde, H, c0, L, s);
                            // 2) U = M_inv @ W_tilde
                            blas_ck(cublasGemmStridedBatchedEx(S->blas, CUBLAS_OP_N, CUBLAS_OP_N, 128, L, L,
                                &alpha1, W_tilde, CUDA_R_32F, 128, L * 128,
                                M_inv, CUDA_R_32F, L, L * L,
                                &beta0, U, CUDA_R_32F, 128, L * 128, H, ctype, CUBLAS_GEMM_DEFAULT), "kda_c2");
                            // 3) O_buf = Q_dec @ S
                            blas_ck(cublasGemmStridedBatchedEx(S->blas, CUBLAS_OP_N, CUBLAS_OP_N, 128, L, 128,
                                &alpha1, Sl, CUDA_R_32F, 128, 128 * 128,
                                Q_dec, CUDA_R_32F, 128, L * 128,
                                &beta0, O_buf, CUDA_R_32F, 128, L * 128, H, ctype, CUBLAS_GEMM_DEFAULT), "kda_c3");
                            // 4) O_buf += A_qk @ U
                            blas_ck(cublasGemmStridedBatchedEx(S->blas, CUBLAS_OP_N, CUBLAS_OP_N, 128, L, L,
                                &alpha1, U, CUDA_R_32F, 128, L * 128,
                                A_qk, CUDA_R_32F, L, L * L,
                                &beta1, O_buf, CUDA_R_32F, 128, L * 128, H, ctype, CUBLAS_GEMM_DEFAULT), "kda_c4");
                            gb::kda_chunk_store_decay(O_buf, B.conv[2], Sl, d_end, H, c0, L, s);
                            // 5) S += K_end^T @ U
                            blas_ck(cublasGemmStridedBatchedEx(S->blas, CUBLAS_OP_N, CUBLAS_OP_T, 128, 128, L,
                                &alpha1, U, CUDA_R_32F, 128, L * 128,
                                K_end, CUDA_R_32F, 128, L * 128,
                                &beta1, Sl, CUDA_R_32F, 128, 128 * 128, H, ctype, CUBLAS_GEMM_DEFAULT), "kda_c5");
                        }
                        gb::kda_chunk_out_gate(B.conv[2], B.g2, Ly.ssm_norm, g.norm_eps, H, tn, B.out16, s);
                    } else {
                        gb::kda_rec_split(B.conv[0], B.conv[1], B.conv[2], B.g1, Ly.dt_bias, Ly.ssm_a, g.kda_lb, B.beta, Sl,
                                          B.g2, Ly.ssm_norm, g.norm_eps, g.n_head, tn, B.out16, s, kda_split, fuse_qk_norm,
                                          kda_g1_prepped, kda_g2_f16);
                    }
                    if (rs != nullptr && ro != nullptr) {
                        std::vector<float> a1(sn), a2(sn);
                        std::vector<__half> o1(on), o2(on);
                        cudaStreamSynchronize(s);
                        cudaMemcpy(a1.data(), Sl, sn * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(a2.data(), rs, sn * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(o1.data(), B.out16, on * 2, cudaMemcpyDeviceToHost);
                        cudaMemcpy(o2.data(), ro, on * 2, cudaMemcpyDeviceToHost);
                        double ns = 0, ds = 0, no = 0, dd = 0;
                        for (size_t i = 0; i < sn; ++i) { const double d = a1[i] - a2[i]; ns += d * d; ds += (double) a2[i] * a2[i]; }
                        for (size_t i = 0; i < on; ++i) {
                            const double x = __half2float(o1[i]), y = __half2float(o2[i]);
                            no += (x - y) * (x - y);
                            dd += y * y;
                        }
                        std::fprintf(stderr, "glm prefill kda split check: layer %d, %d tokens, state rel L2 %.3e, out %.3e\n",
                                     il, tn, std::sqrt(ns / std::max(1e-30, ds)), std::sqrt(no / std::max(1e-30, dd)));
                    }
                    if (rs) cudaFree(rs);
                    if (ro) cudaFree(ro);
                } else {
                    gb::kda_rec(B.conv[0], B.conv[1], B.conv[2], B.g1, Ly.dt_bias, Ly.ssm_a, g.kda_lb, B.beta, Sl, B.g2,
                                Ly.ssm_norm, g.norm_eps, g.n_head, tn, B.out16, s);
                }
                S->mark("kda_rec", s);
                if (!skip_output) hgemm_cached(kda_pre[3], kda_inner[3], Ly.out, E, DI, B.out16, DI, mixer, E, tn, kda_scratch, kda_scratch_elems);
            } else {
#if !defined(MAYA_USE_HIP)
                static const bool mla_v100_env = [] {
                    const char* v = getenv("MAYA_GLM_MLA_V100");
                    return v == nullptr || std::atoi(v) != 0;
                }();
                const bool v100_mla = mla_v100_env && g.mhc() && maya::kernels::glm_v100::is_sm70_device(dev_) &&
                                      (int64_t) g.qk_nope <= 2 * (int64_t) g.v_head &&
                                      2 * S->w32_elems >= (int64_t) g.n_head * g.kv_lora * std::max(g.qk_nope, g.v_head);
                const bool cuda_f16_qabs = !v100_mla && dsa_kb16 != nullptr &&
                                           (int64_t) g.qk_nope <= 2 * (int64_t) g.v_head &&
                                           gb::mla_attn_f16q_mma64_ok(g.n_head, g.kv_lora);
                const bool dsa_f16_layout = cuda_f16_qabs && (dsa_vb16 != nullptr) && (g_.arch != GlmArch::GlmDsa);
#else
                const bool dsa_f16_layout = false;
#endif
                Carve c{S->uni};
                DsaBufs B = carve_dsa(c, (size_t) tn, g, S->cur_pools, dsa_f16_layout);
                if (c.off > S->uni_bytes) {
                    err = "glm prefill: carve_dsa exceeded S->uni_bytes";
                    return false;
                }
                const int pt = (int) (p0 + t0);
                const float prescale = 1.0f / std::sqrt((float) (g.idx_key * g.idx_heads));
                hgemm_cached(dsa_pre[0], dsa_inner[0], Ly.q_a, g.q_lora, E, x16, E, B.qr_raw, g.q_lora, tn, dsa_scratch, dsa_scratch_elems);
                hgemm_cached(dsa_pre[1], dsa_inner[1], Ly.kv_a, g.kv_lora, E, x16, E, B.kv_raw, g.kv_lora, tn, dsa_scratch, dsa_scratch_elems);
                if (dsa_aux_out != nullptr) {
                    const int64_t tot_da = (int64_t) tn * dsa_aux_n;
                    dsa_aux_split_kernel<<<(unsigned) std::min<int64_t>(2048, (tot_da + 255) / 256), 256, 0, s>>>(
                        dsa_aux_out + (size_t) t0 * dsa_aux_n, B.ik_raw, B.ig_raw, B.iw, tn, g.idx_key, g.idx_heads, prescale);
                } else {
                    sgemm_bf16_x16(Ly.idx_k, g.idx_key, E, xs, x16, E, B.ik_raw, g.idx_key, tn, 1.0f);
                    sgemm_bf16_x16(Ly.idx_gate, g.idx_key, E, xs, x16, E, B.ig_raw, g.idx_key, tn, 1.0f);
                    sgemm_bf16_x16(Ly.idx_proj, g.idx_heads, E, xs, x16, E, B.iw, g.idx_heads, tn, prescale);
                }
                gb::DsaPrepArgs d;
                d.qr_raw = B.qr_raw;
                d.q_a_norm = Ly.q_a_norm;
                d.qr = B.qr;
                d.qr16 = B.qr16;
                d.q_lora = g.q_lora;
                d.kv_raw = B.kv_raw;
                d.kv_norm = Ly.kv_a_norm;
                d.lat = lat;
                if (kv_host != nullptr) {
                    d.lat_host = (uint16_t*) kv_host;
                    d.lat_slots = (uint16_t*) (state_ + dsa_lat_[(size_t) il]);
                    d.lat_table = kv_->map[(size_t) il].page_table;
                    d.lat_page = kv_->page;
                }
                d.lat_q8 = lat_q8_;
                d.kv_lora = g.kv_lora;
                d.ik_raw = B.ik_raw;
                d.k_norm_w = Ly.k_norm_w;
                d.k_norm_b = Ly.k_norm_b;
                d.ik_cache = state_ + dsa_ik_[(size_t) il];
                d.ig_raw = B.ig_raw;
                d.ig_cache = state_ + dsa_ig_[(size_t) il];
                d.idx_key = g.idx_key;
                d.ring = ik_ring_;
                d.p0 = pt;
                d.T = tn;
                d.eps = g.norm_eps;
                gb::dsa_prep(d, s);
                if (g_.arch == GlmArch::GlmDsa) glmd::f16_guard_rows(B.qr, g.q_lora, 0, 1, g.q_lora, tn, B.qr16, s);   // glm-dsa B15.1
                // the pools completed inside this sub-batch: pool pi ends at position (pi + 1) * kpool - 1
                const int kp = g.idx_kpool;
                const int pool_lo = (pt + kp) / kp - 1, pool_hi = (pt + tn) / kp - 1;
                if (pool_hi >= pool_lo)
                    gb::dsa_pool(state_ + dsa_ik_[(size_t) il], state_ + dsa_ig_[(size_t) il], Ly.ape,
                                 state_ + dsa_pool_[(size_t) il], g.idx_key, kp, pool_lo, pool_hi - pool_lo + 1, s,
                                 ik_ring_);
                hgemm_cached(dsa_pre[2], dsa_inner[2], Ly.q_b, g.n_head * g.qk_nope, g.q_lora, B.qr16, g.q_lora, B.q, g.n_head * g.qk_nope, tn, dsa_scratch, dsa_scratch_elems);
                if (Ly.idx_q_b_x.q != nullptr)   // an EXL3 pack quantizes it
                    hgemm_cached(dsa_pre[3], dsa_inner[3], Ly.idx_q_b_x, g.idx_heads * g.idx_key, g.q_lora, B.qr16, g.q_lora, B.iq,
                                 g.idx_heads * g.idx_key, tn, dsa_scratch, dsa_scratch_elems);
                else
                    sgemm_bf16_x16(Ly.idx_q_b, g.idx_heads * g.idx_key, g.q_lora, B.qr, B.qr16, g.q_lora, B.iq,
                                   g.idx_heads * g.idx_key, tn, 1.0f);
                S->mark("dsa_proj", s);
                const int max_vis = (pt + tn) / kp;
                // dsa_score + dsa_select in one pass where it runs (MAYA_GLM_PROMPT_DSA): the same cells
                // Use unused S->uni tail after carve_dsa (~290 MB free regardless of tn!) for zero-VRAM pdsa scratch:
                const size_t uni_rem_b = (S->uni_bytes > c.off) ? (S->uni_bytes - c.off) : 0u;
                uint16_t* pdsa_ext_ptr = (uni_rem_b >= 4096u) ? reinterpret_cast<uint16_t*>(S->uni + c.off) : reinterpret_cast<uint16_t*>(B.q_abs);
                const int64_t pdsa_ext_elems = (uni_rem_b >= 4096u) ? (int64_t) (uni_rem_b / sizeof(uint16_t))
                                                                    : (int64_t) tn * g.n_head * g.kv_lora * (dsa_f16_layout ? 1 : 2);
                if (!gb::dsa_indexer(B.iq, state_ + dsa_pool_[(size_t) il], B.iw, g.idx_key, g.idx_heads, pt, kp, tn,
                                     max_vis, B.score, B.score_ld, g.top_pools_max(), g.idx_select_tail, g.n_sel_max(),
                                     B.cells, B.n_sel, s, pdsa_ext_ptr, pdsa_ext_elems)) {
                    if (max_vis > g.top_pools_max())
                        gb::dsa_score(B.iq, state_ + dsa_pool_[(size_t) il], B.iw, g.idx_key, g.idx_heads, pt, kp, tn,
                                      max_vis, B.score, B.score_ld, s);
                    gb::dsa_select(B.score, B.score_ld, pt, kp, g.top_pools_max(), g.idx_select_tail, tn,
                                   g.n_sel_max(), B.cells, B.n_sel, s);
                }
                S->mark("dsa_index", s);
                // q_abs[t][h] = wk_b[h] (kv_lora x qk_nope) . q[t][h]
#if defined(MAYA_USE_HIP)
                // FP16 products; q is packed per head into B.attn's space and the context into B.q_abs's (both idle there)
                const bool f16 = mla_f16_on() && (int64_t) g.qk_nope <= 2 * (int64_t) g.v_head;
                const MlaAttnPath attn_path = mla_attn_path();
                const bool use_f16q = f16 && attn_path == MlaAttnPath::F16Q;
                const bool use_wmma2 = attn_path == MlaAttnPath::WMMA2;
                uint16_t* const hp_q = (uint16_t*) B.attn;
                uint16_t* const hp_c = (uint16_t*) B.q_abs;
                if (f16) {
                    bf16_to_f16<<<1024, 256, 0, s>>>(Ly.k_b, S->w16, (int64_t) g.n_head * g.kv_lora * g.qk_nope);
                    pack_heads_f16<<<2048, 256, 0, s>>>(B.q, hp_q, tn, g.n_head, g.qk_nope);
                    if (!(maya::kernels::glm_hip_rdna::use_rdna_gemm(S->lt != nullptr) &&
                          maya::kernels::glm_hip_rdna::gemm_f16_tn(
                              S->w16, g.qk_nope, g.kv_lora, g.qk_nope, hp_q, g.qk_nope, tn, B.q_abs,
                              g.n_head * g.kv_lora, use_f16q, 1.0f, 0.0f, s, g.n_head,
                              (long long) g.kv_lora * g.qk_nope, (long long) tn * g.qk_nope, g.kv_lora)))
                    blas_ck(hipblasGemmStridedBatchedEx(S->blas, HIPBLAS_OP_T, HIPBLAS_OP_N, g.kv_lora, tn, g.qk_nope, &one,
                                                        S->w16, HIP_R_16F, g.qk_nope, (long long) g.kv_lora * g.qk_nope,
                                                        hp_q, HIP_R_16F, g.qk_nope, (long long) tn * g.qk_nope, &zero,
                                                        B.q_abs, use_f16q ? HIP_R_16F : HIP_R_32F, g.n_head * g.kv_lora,
                                                        g.kv_lora, g.n_head, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT),
                            "q_abs f16");
                } else
#endif
#if !defined(MAYA_USE_HIP)
                if (v100_mla) {
                    uint16_t* const hp_q = (uint16_t*) B.attn;
                    uint16_t* const mla_w16 = (uint16_t*) S->w32;
                    maya::kernels::glm_v100::bf16_to_f16(Ly.k_b, mla_w16, (int64_t) g.n_head * g.kv_lora * g.qk_nope, s);
                    maya::kernels::glm_v100::pack_heads_f16(B.q, hp_q, tn, g.n_head, g.qk_nope, s);
                    blas_ck(cublasGemmStridedBatchedEx(
                                S->blas, CUBLAS_OP_T, CUBLAS_OP_N, g.kv_lora, tn, g.qk_nope, &one, mla_w16, CUDA_R_16F,
                                g.qk_nope, (long long) g.kv_lora * g.qk_nope, hp_q, CUDA_R_16F, g.qk_nope,
                                (long long) tn * g.qk_nope, &zero, B.q_abs, CUDA_R_32F, g.n_head * g.kv_lora,
                                g.kv_lora, g.n_head, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                            "q_abs v100 f16");
                } else if (cuda_f16_qabs) {
                    const __half h_one = __float2half(1.0f), h_zero = __float2half(0.0f);
                    uint16_t* const hp_q = (uint16_t*) B.attn;
                    pack_heads_f16(B.q, hp_q, tn, g.n_head, g.qk_nope, s);
                    blas_ck(cublasGemmStridedBatchedEx(
                                S->blas, CUBLAS_OP_T, CUBLAS_OP_N, g.kv_lora, tn, g.qk_nope, &h_one, dsa_kb16,
                                CUDA_R_16F, g.qk_nope, (long long) g.kv_lora * g.qk_nope, hp_q, CUDA_R_16F,
                                g.qk_nope, (long long) tn * g.qk_nope, &h_zero, reinterpret_cast<uint16_t*>(B.q_abs),
                                CUDA_R_16F, g.n_head * g.kv_lora, g.kv_lora, g.n_head, CUBLAS_COMPUTE_16F,
                                CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                            "q_abs f16acc");
                } else if (prefill_bf16_tc_on() && (int64_t) g.qk_nope <= 2 * (int64_t) g.v_head) {
                    uint16_t* const hp_q = (uint16_t*) B.attn;
                    pack_heads_bf16(B.q, hp_q, tn, g.n_head, g.qk_nope, s);
                    blas_ck(cublasGemmStridedBatchedEx(
                                S->blas, CUBLAS_OP_T, CUBLAS_OP_N, g.kv_lora, tn, g.qk_nope, &one, Ly.k_b,
                                CUDA_R_16BF, g.qk_nope, (long long) g.kv_lora * g.qk_nope, hp_q, CUDA_R_16BF,
                                g.qk_nope, (long long) tn * g.qk_nope, &zero, B.q_abs, CUDA_R_32F,
                                g.n_head * g.kv_lora, g.kv_lora, g.n_head, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                            "q_abs bf16");
                } else
#endif
                {
                gb::bf16_to_f32(Ly.k_b, S->w32, (int64_t) g.n_head * g.kv_lora * g.qk_nope, s);
                blas_ck(cublasSgemmStridedBatched(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, g.kv_lora, tn, g.qk_nope, &one,
                                                  S->w32, g.qk_nope, (long long) g.kv_lora * g.qk_nope, B.q,
                                                  g.n_head * g.qk_nope, g.qk_nope, &zero, B.q_abs, g.n_head * g.kv_lora,
                                                  g.kv_lora, g.n_head),
                        "q_abs");
                }
                S->mark("dsa_qabs", s);
#if defined(MAYA_USE_HIP)
                if (use_f16q)
                    gb::mla_attn_f16q((const uint16_t*) B.q_abs, lat, B.cells,
                                      B.n_sel, g.n_sel_max(), g.n_head, g.kv_lora, 1.0f / std::sqrt((float) g.qk_nope), tn,
                                      B.ctx, s, lat_q8_);
                else if (use_wmma2)
                    gb::mla_attn_wmma2(B.q_abs, lat, B.cells,
                                       B.n_sel, g.n_sel_max(), g.n_head, g.kv_lora, 1.0f / std::sqrt((float) g.qk_nope), tn,
                                       B.ctx, s, lat_q8_);
                else
#else
                if (cuda_f16_qabs) {
                    gb::mla_attn_f16q_mma64(reinterpret_cast<const uint16_t*>(B.q_abs), lat, B.cells, B.n_sel,
                                            g.n_sel_max(), g.n_head, g.kv_lora, 1.0f / std::sqrt((float) g.qk_nope),
                                            tn, B.ctx, s, lat_q8_);
                } else if (v100_mla &&
                    maya::kernels::glm_v100::mla_attn_wmma(B.q_abs, lat, B.cells, B.n_sel, g.n_sel_max(), g.n_head,
                                                           g.kv_lora, 1.0f / std::sqrt((float) g.qk_nope), tn, B.ctx, s,
                                                           lat_q8_)) {
                    // Volta FP16-TC sparse MLA attention
                } else
#endif
                gb::mla_attn(B.q_abs, lat, B.cells, B.n_sel, g.n_sel_max(), g.n_head,
                             g.kv_lora, 1.0f / std::sqrt((float) g.qk_nope), tn, B.ctx, s, lat_q8_);
                S->mark("dsa_attn", s);
                // out[t][h] = wv_b[h] (v_head x kv_lora) . ctx[t][h]
#if defined(MAYA_USE_HIP)
                if (f16) {
                    bf16_to_f16<<<1024, 256, 0, s>>>(Ly.v_b, S->w16, (int64_t) g.n_head * g.v_head * g.kv_lora);
                    pack_heads_f16<<<2048, 256, 0, s>>>(B.ctx, hp_c, tn, g.n_head, g.kv_lora);
                    if (!(maya::kernels::glm_hip_rdna::use_rdna_gemm(S->lt != nullptr) &&
                          maya::kernels::glm_hip_rdna::gemm_f16_tn(
                              S->w16, g.kv_lora, g.v_head, g.kv_lora, hp_c, g.kv_lora, tn, B.attn,
                              g.n_head * g.v_head, false, 1.0f, 0.0f, s, g.n_head,
                              (long long) g.v_head * g.kv_lora, (long long) tn * g.kv_lora, g.v_head)))
                    blas_ck(hipblasGemmStridedBatchedEx(S->blas, HIPBLAS_OP_T, HIPBLAS_OP_N, g.v_head, tn, g.kv_lora, &one,
                                                        S->w16, HIP_R_16F, g.kv_lora, (long long) g.v_head * g.kv_lora,
                                                        hp_c, HIP_R_16F, g.kv_lora, (long long) tn * g.kv_lora, &zero,
                                                        B.attn, HIP_R_32F, g.n_head * g.v_head, g.v_head, g.n_head,
                                                        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT),
                            "mla out f16");
                } else
#endif
#if !defined(MAYA_USE_HIP)
                if (v100_mla) {
                    uint16_t* const hp_c = (uint16_t*) B.q_abs;
                    uint16_t* const mla_w16 = (uint16_t*) S->w32;
                    maya::kernels::glm_v100::bf16_to_f16(Ly.v_b, mla_w16, (int64_t) g.n_head * g.v_head * g.kv_lora, s);
                    maya::kernels::glm_v100::pack_heads_f16(B.ctx, hp_c, tn, g.n_head, g.kv_lora, s);
                    blas_ck(cublasGemmStridedBatchedEx(
                                S->blas, CUBLAS_OP_T, CUBLAS_OP_N, g.v_head, tn, g.kv_lora, &one, mla_w16, CUDA_R_16F,
                                g.kv_lora, (long long) g.v_head * g.kv_lora, hp_c, CUDA_R_16F, g.kv_lora,
                                (long long) tn * g.kv_lora, &zero, B.attn, CUDA_R_32F, g.n_head * g.v_head, g.v_head,
                                g.n_head, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                            "mla out v100 f16");
                } else if (dsa_vb16 != nullptr && g_.arch != GlmArch::GlmDsa) {
                    const __half h_one = __float2half(1.0f), h_zero = __float2half(0.0f);
                    uint16_t* const hp_c = (uint16_t*) B.q_abs;
                    pack_heads_f16(B.ctx, hp_c, tn, g.n_head, g.kv_lora, s);
                    blas_ck(cublasGemmStridedBatchedEx(
                                S->blas, CUBLAS_OP_T, CUBLAS_OP_N, g.v_head, tn, g.kv_lora, &h_one, dsa_vb16,
                                CUDA_R_16F, g.kv_lora, (long long) g.v_head * g.kv_lora, hp_c, CUDA_R_16F,
                                g.kv_lora, (long long) tn * g.kv_lora, &h_zero, B.attn16, CUDA_R_16F,
                                g.n_head * g.v_head, g.v_head, g.n_head, CUBLAS_COMPUTE_16F,
                                CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                            "mla out f16acc");
                } else if (prefill_bf16_tc_on()) {
                    uint16_t* const hp_c = (uint16_t*) B.q_abs;
                    pack_heads_bf16(B.ctx, hp_c, tn, g.n_head, g.kv_lora, s);
                    blas_ck(cublasGemmStridedBatchedEx(
                                S->blas, CUBLAS_OP_T, CUBLAS_OP_N, g.v_head, tn, g.kv_lora, &one, Ly.v_b,
                                CUDA_R_16BF, g.kv_lora, (long long) g.v_head * g.kv_lora, hp_c, CUDA_R_16BF,
                                g.kv_lora, (long long) tn * g.kv_lora, &zero, B.attn, CUDA_R_32F,
                                g.n_head * g.v_head, g.v_head, g.n_head, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                            "mla out bf16");
                } else
#endif
                {
                gb::bf16_to_f32(Ly.v_b, S->w32, (int64_t) g.n_head * g.v_head * g.kv_lora, s);
                blas_ck(cublasSgemmStridedBatched(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, g.v_head, tn, g.kv_lora, &one,
                                                  S->w32, g.kv_lora, (long long) g.v_head * g.kv_lora, B.ctx,
                                                  g.n_head * g.kv_lora, g.kv_lora, &zero, B.attn, g.n_head * g.v_head,
                                                  g.v_head, g.n_head),
                        "mla out");
                }
#if !defined(MAYA_USE_HIP)
                if (!(dsa_vb16 != nullptr && !v100_mla && g_.arch != GlmArch::GlmDsa))
#endif
                {
                    gb::f32_to_f16(B.attn, B.attn16, (int64_t) tn * g.n_head * g.v_head, s);
                    if (g_.arch == GlmArch::GlmDsa) glmd::f16_guard_rows(B.attn, g.n_head * g.v_head, 0, 1, g.n_head * g.v_head, tn, B.attn16, s);   // glm-dsa B15.1
                }
                if (!skip_output)
                    hgemm_cached(dsa_pre[4], dsa_inner[4], Ly.out, E, g.n_head * g.v_head, B.attn16, g.n_head * g.v_head, mixer, E, tn,
                                 dsa_scratch, dsa_scratch_elems);
                if (t0 + tn == T) {
                    const std::string Ls = std::to_string(il);
                    dump_row("dsa_qr-" + Ls, B.qr, g.q_lora, tn - 1);
                    dump_row("dsa_q-" + Ls, B.q, g.n_head * g.qk_nope, tn - 1);
                    dump_row("dsa_iq-" + Ls, B.iq, g.idx_heads * g.idx_key, tn - 1);
#if defined(MAYA_USE_HIP)
                    if (!f16)   // with the FP16 products q_abs holds FP16 / the packed context
#else
                    if (!prefill_bf16_tc_on() && !v100_mla)
#endif
                    dump_row("pf_qabs-" + Ls, B.q_abs, g.n_head * g.kv_lora, tn - 1);
                    dump_row("pf_ctx-" + Ls, B.ctx, g.n_head * g.kv_lora, tn - 1);
                    dump_row("pf_attn-" + Ls, B.attn, g.n_head * g.v_head, tn - 1);
                }
            }
            // Windows HIP: the sub-batch goes to the GPU while the next one queues (glmfast::submit_queued)
            if (glmfast::prefill_submit()) glmfast::submit_queued(s);
        }
        }
        if (kv_host != nullptr && hh < 0 && !kv_prefetch(kv_dsa_from(il + 1))) return false;   // (the stage is read: the next one's; halves: B copies its prefix itself)

        S->mark(Ly.recr ? "kda" : "dsa", s);
        if (skip_output) return true;   // every KDA/DSA cache update above still ran; these output rows feed nothing
        if (tp_on()) {
            tp_all_reduce_rows(S->mixer, T, s);
            S->mark("tp_ar", s);
        }
        dump_row("mixer-" + std::to_string(il), S->mixer, E);
        if (glmfast::dt_on())
            std::fprintf(stderr, "DT pf %lld/%d l%d mixer=%016llx\n", (long long) p0, T, il, dt_hash(S->mixer, (int64_t) T * E, s));
        hc_read(S->mixer, Ly.hc_ffn_fn, Ly.hc_ffn_scale, Ly.hc_ffn_base, Ly.ffn_norm);
        S->mark("hc", s);
        dump_row("ffn_norm-" + std::to_string(il), S->x, E);
        // the CPU lane's x (this layer's FFN input) goes down now, under the shared expert and the routing - not
        // after the plan, where the host's experts waited for it (~40 ms of a 16K chunk's 260 MB)
        bool x_down = false;
        // (and the other part's, when it computes a share of this layer: there x goes on up, over its link, while this
        // GPU runs the shared expert and the router)
        const bool calc_on = !no_outpc_on() && calc_half && Ly.moe && Ly.exl3;
        const bool link_pf = !calc_on && link_pf_for(il);
        if (Ly.moe && !link_pf && ((!no_outpc_on() && cpu_lane(il)) || calc_on)) {
            if (!cpu_bufs(0)) {
                err = "glm prefill: the CPU experts' host buffers did not allocate";
                return false;
            }
            cudaEventRecord(S->ev_x, s);
            cudaStreamWaitEvent(S->xs, S->ev_x, 0);
            cudaMemcpyAsync(S->x_h, S->x, (size_t) T * E * sizeof(float), cudaMemcpyDeviceToHost, S->xs);
            x_down = true;
        }
        if (calc_on) {
            cudaEventRecord(S->ev_xh, S->xs);
            cudaSetDevice(C->dev_);
            cudaStreamWaitEvent(C->fast_->copy, S->ev_xh, 0);
            cudaMemcpyAsync(C->pf_->cb.x, S->x_h, (size_t) T * E * sizeof(float), cudaMemcpyHostToDevice, C->fast_->copy);
            cudaSetDevice(dev_);
        }

        if (!Ly.moe) {
            if (S->hop_tail_ev != nullptr) {
                cudaStreamWaitEvent(s, S->hop_tail_ev, 0);
                S->hop_tail_ev = nullptr;
            }
            const int ffd = Ly.ffd;
            static const bool dense_full_t = [] {
                const char* v = getenv("MAYA_GLM_DENSE_FULL_T");
                return v == nullptr || std::atoi(v) != 0;
            }();
            const bool can_full_t = dense_full_t && g_.arch != GlmArch::GlmDsa && T > S->sub_dense &&
                                    (E % 128) == 0 && (ffd % 128) == 0 &&
                                    Ly.ffn_gate.type == maya::kernels::exl3::kTypeEXL3 &&
                                    Ly.ffn_up.type == maya::kernels::exl3::kTypeEXL3 &&
                                    Ly.ffn_down.type == maya::kernels::exl3::kTypeEXL3 &&
                                    ((int64_t) ffd * E + 2 * (int64_t) T * ffd <= S->w16_elems) &&
                                    ((size_t) 2 * (size_t) T * (size_t) E * sizeof(uint16_t) <= S->uni_bytes);
            if (can_full_t) {
                namespace x3 = maya::kernels::exl3;
                const auto& gm = *(const x3::Mat*) Ly.ffn_gate.q;
                const auto& um = *(const x3::Mat*) Ly.ffn_up.q;
                const auto& dm = *(const x3::Mat*) Ly.ffn_down.q;
                uint16_t* W16 = S->w16;
                uint16_t* G16 = W16 + (int64_t) ffd * E;
                uint16_t* U16 = G16 + (int64_t) T * ffd;
                uint16_t* Xrot0 = (uint16_t*) S->uni;
                uint16_t* Xrot1 = Xrot0 + (size_t) T * E;
                const __half h_one = __float2half(1.0f), h_zero = __float2half(0.0f);
                x3::rows_rot_f16_pair(S->x, E, nullptr, T, E, gm.suh, um.suh, Xrot0, Xrot1, s);
                x3::reconstruct_inner_rows(gm, W16, s);
                blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, ffd, T, E, &h_one, W16, CUDA_R_16F, E,
                                     Xrot0, CUDA_R_16F, E, &h_zero, G16, CUDA_R_16F, ffd,
                                     CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                        "gemm dense gate inner fullT");
                x3::reconstruct_inner_rows(um, W16, s);
                blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, ffd, T, E, &h_one, W16, CUDA_R_16F, E,
                                     Xrot1, CUDA_R_16F, E, &h_zero, U16, CUDA_R_16F, ffd,
                                     CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                        "gemm dense up inner fullT");
                x3::rows_rot_swiglu_rot_f16_2buf(G16, U16, T, ffd, gm.svh, um.svh, dm.suh, g.swiglu_shexp, G16, s);
                x3::reconstruct_inner_rows(dm, W16, s);
                blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, E, T, ffd, &h_one, W16, CUDA_R_16F, ffd,
                                     G16, CUDA_R_16F, ffd, &h_zero, Xrot0, CUDA_R_16F, E,
                                     CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                        "gemm dense down inner fullT");
                x3::rows_rot_out_f16_to_f32(Xrot0, E, S->ffn, E, T, E, dm.svh, s);
            } else for (int t0 = 0; t0 < T; t0 += S->sub_dense) {
                const int tn = std::min(S->sub_dense, T - t0);
                Carve c{S->uni};
                DenseBufs B = carve_dense(c, (size_t) tn, g);
                const float* xf = S->x + (size_t) t0 * E;
                const uint16_t* x16 = S->x16 + (size_t) t0 * E;
                if (!hgemm_exl3_rot(Ly.ffn_gate, ffd, E, xf, E, B.dg, ffd, tn, S->w16, S->w16_elems))
                    hgemm_q(Ly.ffn_gate, ffd, E, x16, E, B.dg, ffd, tn, 0.0f);
                if (!hgemm_exl3_rot(Ly.ffn_up, ffd, E, xf, E, B.du, ffd, tn, S->w16, S->w16_elems))
                    hgemm_q(Ly.ffn_up, ffd, E, x16, E, B.du, ffd, tn, 0.0f);
                const bool down_rot = exl3_dense_rot && g_.arch != GlmArch::GlmDsa &&
                                      Ly.ffn_down.type == maya::kernels::exl3::kTypeEXL3 &&
                                      (E % 128) == 0 && (ffd % 128) == 0;
                if (down_rot) {
                    const int64_t n_el = (int64_t) tn * ffd;
                    swiglu_f32_inplace_kernel<<<(unsigned) ((n_el + 255) / 256), 256, 0, s>>>(
                        B.dg, B.du, n_el, g.swiglu_shexp);
                    namespace x3 = maya::kernels::exl3;
                    const auto& dm = *(const x3::Mat*) Ly.ffn_down.q;
                    x3::rows_rot_f16(B.dg, ffd, nullptr, tn, ffd, dm.suh, B.dh16, s);
                    static const bool exl3_dn_f16_acc = [] {
                        const char* v = getenv("MAYA_GLM_EXL3_ROT_F16_ACC");
                        return v != nullptr && std::atoi(v) != 0;
                    }();
                    const int64_t per_row = (int64_t) ffd + (exl3_dn_f16_acc ? (int64_t) tn : 0);
                    const bool use_f16 = exl3_dn_f16_acc && (S->w16_elems >= 128 * per_row);
                    const int rows = std::max(128, (int) std::min<int64_t>(E, S->w16_elems / (use_f16 ? per_row : (int64_t) ffd)) / 128 * 128);
                    const __half h_one = __float2half(1.0f), h_zero = __float2half(0.0f);
                    float* dst_ffn = S->ffn + (size_t) t0 * E;
                    for (int r0 = 0; r0 < E; r0 += rows) {
                        const int n = std::min(rows, E - r0);
                        x3::reconstruct_inner_rows(x3::view(dm, r0, n), S->w16, s);
                        if (use_f16) {
                            uint16_t* Y16 = S->w16 + (int64_t) n * ffd;
                            const cublasStatus_t st = cublasGemmEx(
                                S->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, tn, ffd, &h_one, S->w16, CUDA_R_16F, ffd,
                                B.dh16, CUDA_R_16F, ffd, &h_zero, Y16, CUDA_R_16F, n,
                                CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                            gemm_fail(st, "gemm exl3 dense down rot16", S->w16, B.dh16, dst_ffn + r0, n, tn, ffd, ffd, ffd, E);
                            blas_ck(st, "gemm exl3 dense down rot16");
                            x3::rows_rot_out_f16_to_f32(Y16, n, dst_ffn + r0, E, tn, n, dm.svh + r0, s);
                        } else {
                            const cublasStatus_t st = cublasGemmEx(
                                S->blas, CUBLAS_OP_T, CUBLAS_OP_N, n, tn, ffd, &one, S->w16, CUDA_R_16F, ffd,
                                B.dh16, CUDA_R_16F, ffd, &zero, dst_ffn + r0, CUDA_R_32F, E,
                                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                            gemm_fail(st, "gemm exl3 dense down rot", S->w16, B.dh16, dst_ffn + r0, n, tn, ffd, ffd, ffd, E);
                            blas_ck(st, "gemm exl3 dense down rot");
                        }
                    }
                    if (!use_f16) x3::rows_rot_out(dst_ffn, E, tn, E, dm.svh, s);
                } else {
                    gb::swiglu_f16(B.dg, B.du, B.dh16, (int64_t) tn * ffd, g.swiglu_shexp, s);
                    if (g_.arch == GlmArch::GlmDsa) glmd::f16_guard_swiglu(B.dg, B.du, ffd, tn, g.swiglu_shexp, B.dh16, s);   // glm-dsa B15.1
                    hgemm_q(Ly.ffn_down, E, ffd, B.dh16, ffd, S->ffn + (size_t) t0 * E, E, tn, 0.0f);
                }
            }
            if (tp_on()) {
                tp_all_reduce_rows(S->ffn, T, s);
                S->mark("tp_ar", s);
            }
            S->mark("dense_ffn", s);
            dump_row("ffn_out-" + std::to_string(il), S->ffn, E);
            return true;
        }

        // ---- MoE: the shared expert (sub-batches, straight into ffn), the routes, the expert groups
        Carve c{S->uni};
        MoeBufs M = carve_moe(c, (size_t) T, (size_t) S->sh_sub(), g, exl3_);
        const int nff = Ly.ff, FF = nff * g.n_shared, NE = g.n_expert;
#if defined(MAYA_HIP_PREFILL_FUSED)
        const bool fused = E == 4096 && nff == 2048 &&
                           maya::prefill::rdna4::supported(Ly.gu_type, Ly.d_type);
        const bool fused_f16 = fused && maya::prefill::rdna_f16::supported(Ly.gu_type, Ly.d_type);
        bool fused_x_ready = false;
#endif
        if (link_pf) {   // (the linked helper's x: straight into the prompt exchange)
            if (S->xs == nullptr &&
                !(cudaStreamCreateWithFlags(&S->xs, cudaStreamNonBlocking) == cudaSuccess &&
                  cudaEventCreateWithFlags(&S->ev_x, cudaEventDisableTiming) == cudaSuccess &&
                  cudaEventCreateWithFlags(&S->ev_out, cudaEventDisableTiming) == cudaSuccess)) {
                err = "glm prefill: the linked helper's copy stream did not start";
                return false;
            }
#if defined(MAYA_HIP_PREFILL_FUSED)
            if (fused_f16 && F->helper.pf_local()) {
                cudaEventRecord(S->ev_x, s);
                cudaStreamWaitEvent(S->xs, S->ev_x, 0);
                cudaMemcpyAsync(F->helper.pf_x(slot), S->x16, (size_t) T * (size_t) E * sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, S->xs);
            } else if (fused && F->helper.pf_x_quant()) {
                maya::prefill::rdna4::quantize(S->x, T, E, M.Xq, s);
                fused_x_ready = true;
                cudaEventRecord(S->ev_x, s);
                cudaStreamWaitEvent(S->xs, S->ev_x, 0);
                cudaMemcpyAsync(F->helper.pf_x(slot), M.Xq, maya::prefill::rdna4::act_bytes(T, E),
                                cudaMemcpyDeviceToHost, S->xs);
            } else
#endif
            {
                cudaEventRecord(S->ev_x, s);
                cudaStreamWaitEvent(S->xs, S->ev_x, 0);
                cudaMemcpyAsync(F->helper.pf_x(slot), S->x, (size_t) T * E * sizeof(float), cudaMemcpyDeviceToHost,
                                S->xs);
            }
        }
        // Overlap host MoE planning with GPU shexp: run route + expert_count + ev_route FIRST,
        // launch shexp immediately onto stream s, then wait ONLY on ev_route so CPU plans while GPU runs shexp!
        if (g.arch == GlmArch::GlmDsa) { if (!glmpf::route(pio, Ly.router_w, Ly.router_type, Ly.router_bias, M.logits, M.ids, M.rw, err)) return false; } else {   // glm-dsa B9.1: F32 router, HF norm
        sgemm_bf16_x16(Ly.router, NE, E, S->x, S->x16, E, M.logits, NE, T, 1.0f);
        gb::route(M.logits, Ly.router_bias, NE, K, g.w_scale, g.norm_w != 0, T, M.ids, M.rw, s); }
        gb::expert_count(M.ids, T * K, NE, M.counts, M.rank, s);
        gb::copy_i32(M.counts, S->h_counts, NE, s);   // (not a copy: the engine may be busy with x, x_down)
        if (calc_on) {   // the routes for the other part, the same way (landed by the sync below)
            gb::copy_i32(M.ids, S->cid_h, T * K, s);
            gb::copy_i32((const int*) M.rw, (int*) S->crw_h, T * K, s);
        }
        S->mark("route", s);
        if (S->ev_route == nullptr) cudaEventCreateWithFlags(&S->ev_route, cudaEventDisableTiming);
        cudaEventRecord(S->ev_route, s);

        const int shs = S->sh_sub();
        const uint16_t* sh_pre[3] = {};
        bool sh_inner[3] = {};
        uint16_t* sh_scratch = S->w16;
        int64_t sh_scratch_elems = S->w16_elems;
        if (prefill_w16_cache_on() && T > shs) {
            const WSlot* shws[3] = {&Ly.sh_gate, &Ly.sh_up, &Ly.sh_down};
            const int shNs[3] = {FF, FF, E};
            const int shKs[3] = {E, E, FF};
            pre_cache_exl3(shws, shNs, shKs, 3, sh_pre, sh_inner, sh_scratch, sh_scratch_elems, 1u << 2);
        }
        static const bool shexp_fused_gu = [] {
            const char* v = getenv("MAYA_GLM_SHEXP_FUSED_GU");
            return v == nullptr || std::atoi(v) != 0;
        }();
        const bool can_sh_fused = shexp_fused_gu && g_.arch != GlmArch::GlmDsa &&
                                  sh_pre[0] != nullptr && !sh_inner[0] && !sh_inner[1] &&
                                  sh_pre[1] == sh_pre[0] + (size_t) FF * E &&
                                  (int64_t) (2 * FF) <= 2 * S->w32_elems;
        // M.OUTP is unused during shexp (MoE combine runs after): use it as full-T sh16 so shexp runs in ONE pass!
        const bool sh_full_t = can_sh_fused && sh_pre[2] != nullptr &&
                               M.OUTP != nullptr && ((size_t) T * FF * sizeof(uint16_t) <= (size_t) moe_window_rows((size_t) T, g, exl3_) * (size_t) E * sizeof(float));
        const int sh_step = sh_full_t ? T : shs;
        for (int t0 = 0; t0 < T; t0 += sh_step) {
            const int tn = std::min(sh_step, T - t0);
            const uint16_t* x16 = S->x16 + (size_t) t0 * E;
            uint16_t* sh16_buf = sh_full_t ? reinterpret_cast<uint16_t*>(M.OUTP) : M.sh16;
            if (can_sh_fused) {
                uint16_t* Y16 = (uint16_t*) S->w32;
                const __half h_one = __float2half(1.0f), h_zero = __float2half(0.0f);
                const int raw_step = (int) std::max<int64_t>(1, (2 * S->w32_elems) / (int64_t) (2 * FF));
                const int max_step = raw_step >= 64 ? (raw_step & ~63) : raw_step;
                for (int r = 0; r < tn; r += max_step) {
                    const int cur = std::min(max_step, tn - r);
                    blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * FF, cur, E, &h_one,
                                         sh_pre[0], CUDA_R_16F, E, x16 + (size_t) r * E, CUDA_R_16F, E,
                                         &h_zero, Y16, CUDA_R_16F, 2 * FF, CUBLAS_COMPUTE_16F,
                                         CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                            "gemm f16 shexp gu");
                    const int64_t total = (int64_t) cur * FF;
                    const unsigned blocks = (unsigned) std::min<int64_t>(4096, (total + 255) / 256);
                    swiglu_interleaved_f16_clamped_kernel<<<blocks, 256, 0, s>>>(
                        Y16, sh16_buf + (size_t) r * FF, FF, cur, g.swiglu_shexp);
                }
            } else {
                hgemm_cached(sh_pre[0], sh_inner[0], Ly.sh_gate, FF, E, x16, E, M.sh_g, FF, tn, sh_scratch, sh_scratch_elems);
                hgemm_cached(sh_pre[1], sh_inner[1], Ly.sh_up, FF, E, x16, E, M.sh_u, FF, tn, sh_scratch, sh_scratch_elems);
                gb::swiglu_f16(M.sh_g, M.sh_u, sh16_buf, (int64_t) tn * FF, g.swiglu_shexp, s);
                if (g_.arch == GlmArch::GlmDsa) glmd::f16_guard_swiglu(M.sh_g, M.sh_u, FF, tn, g.swiglu_shexp, sh16_buf, s);   // glm-dsa B15.1
            }
            hgemm_cached(sh_pre[2], sh_inner[2], Ly.sh_down, E, FF, sh16_buf, FF, S->ffn + (size_t) t0 * E, E, tn,
                         sh_scratch, sh_scratch_elems);
        }
        S->mark("shexp", s);
        if (const cudaError_t se = cudaEventSynchronize(S->ev_route); se != cudaSuccess) {
            // (the device and the layer in the message: a fault from any earlier stage of the layer lands here)
            const std::string what = "glm prompt route/count sync (CUDA" + std::to_string(dev_) + ", layer " +
                                     std::to_string(il) + ")";
            glmfast::cuda_ok(se, what.c_str(), err);
            return false;
        }
        int counted = 0;
        for (int e = 0; e < NE; ++e) counted += S->h_counts[e];
        if (counted != T * K) {
            err = "glm router: prompt layer " + std::to_string(il) + " invalid expert ID or non-finite score (" +
                  std::to_string(counted) + " of " + std::to_string(T * K) + " routes)";
            return false;
        }
        if (glmfast::route_dumping()) {   // --dump-routing: the chunk's routes at this layer, position by position
            std::vector<int> hid((size_t) T * K);
            std::vector<float> hw((size_t) T * K);
            cudaMemcpy(hid.data(), M.ids, hid.size() * sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(hw.data(), M.rw, hw.size() * sizeof(float), cudaMemcpyDeviceToHost);
            for (int t = 0; t < T; ++t)
                glmfast::route_dump(il, K, hid.data() + (size_t) t * K, hw.data() + (size_t) t * K);
        }
        const auto tp = std::chrono::steady_clock::now();
        // (the split's balance measures both lanes from here: the compute stream is idle, the event is the plan's start)
        if (S->ev_c0 == nullptr) {
            cudaEventCreate(&S->ev_c0);
            cudaEventCreate(&S->ev_c1);
        }
        cudaEventRecord(S->ev_c0, s);
        if (calc_on) {
            if (S->calc_measure) calc_balance();   // (the last helped layer's events are done: its sum was added)
            cudaEventRecord(S->ev_ca0, s);
        }
        if (S->trace) {
            auto& t = S->tr[(size_t) il];
            cudaEventRecord(t.plan, s);
            t.on = true;
            t.pre_left = 0;
            if (S->pre_layer == il) {
                const int np = (int) S->pre_e.size();
                t.pre_left = np;
                for (size_t k = 0; k * PrefillState::kPreEv < (size_t) np; ++k) {
                    if (cudaEventQuery(S->ev_pdone[k]) != cudaSuccess) break;
                    t.pre_left = std::max(0, np - (int) (k + 1) * PrefillState::kPreEv);
                }
            } else {
                t.pre_n = 0;
            }
        }

        // ---- the plan (host): resident experts in slot order, then the staged ones in groups
        auto& P = F->lp[(size_t) il];
        auto& RC = F->rc[(size_t) F->layer_rc[(size_t) il]];
        struct Staged {
            int e;
            const uint8_t* ram;   // the RAM tier slot (or, dev, its VRAM slot), or null: disk
            bool dev;
        };
        std::vector<Staged> staged;
        int nb = 0;   // h_bounds fill
        int rows_res = 0, max_res = 0;
        const int b_res = nb;
        // resident experts with at most light_rows rows go to the light kernels (gf::rows_experts): their rows come
        // after the MMQ product's, which sees them as empty
        static const int light_env = [] {   // (stable products: none - only a resident expert can take them)
            const char* v = getenv("MAYA_GLM_PREFILL_LIGHT");
            return v ? std::atoi(v) : prefill_stable() ? 0 : kLightRows;
        }();
        const auto lt_ok = [](int t) { return t == 16 || t == 18 || t == 19; };
        static const int light_layer = getenv("MAYA_GLM_PREFILL_LIGHT_LAYER") ? std::atoi(getenv("MAYA_GLM_PREFILL_LIGHT_LAYER")) : -1;
        const int light_rows = !v100_cur_wmma_on() && lt_ok(Ly.gu_type) && lt_ok(Ly.d_type) &&
                               (light_layer < 0 || il == light_layer) ? light_env : 0;
        int n_light = 0, rows_mmq = 0;
        int b_pre = -1, rows_pre = 0, max_pre = 0;   // the prestaged set: its bounds, rows and largest expert
        const int pre_n = S->pre_layer == il ? (int) S->pre_e.size() : 0;
        if (S->stages) S->ct_pre += (uint64_t) pre_n;
        int* h_light = S->h_bounds + kLightOff;
        {
            std::lock_guard<std::mutex> lk(F->mu);
            S->h_bounds[nb++] = 0;
            for (int sl = 0; sl < P.n_main; ++sl) {
                int cnt = 0;
                if (P.st[(size_t) sl] == FastState::kResident && P.key[(size_t) sl] >= 0) {
                    const int e = P.key[(size_t) sl];
                    cnt = S->h_counts[e];
                    if (cnt > 0 && cnt <= light_rows && n_light < kLightMax) {
                        S->h_counts[e] = -cnt;   // claimed (rows assigned below)
                        h_light[3 * n_light] = sl;
                        h_light[3 * n_light + 1] = e;   // (the expert until its rows are known)
                        h_light[3 * n_light + 2] = cnt;
                        ++n_light;
                        cnt = 0;
                    } else if (cnt > 0) {
                        S->h_base[e] = rows_res;
                        S->h_counts[e] = -cnt;   // claimed
                    }
                }
                rows_res += std::max(0, cnt);
                max_res = std::max(max_res, cnt);
                S->h_bounds[nb++] = rows_res;
            }
            rows_mmq = rows_res;
            for (int i = 0; i < n_light; ++i) {
                const int e = h_light[3 * i + 1];
                S->h_base[e] = rows_res;
                h_light[3 * i + 1] = rows_res;
                rows_res += h_light[3 * i + 2];
            }
            // the prestaged experts this routing hit: their rows after the resident ones, computed from pbuf
            if (S->pre_layer == il) {
                b_pre = nb;
                S->h_bounds[nb++] = 0;
                for (int e : S->pre_e) {
                    const int cnt = std::max(0, S->h_counts[e]);
                    if (cnt > 0) {
                        S->h_base[e] = rows_res + rows_pre;
                        S->h_counts[e] = -cnt;   // claimed
                        rows_pre += cnt;
                        max_pre = std::max(max_pre, cnt);
                        ++S->pre_hit;
                    }
                    S->h_bounds[nb++] = rows_pre;
                }
            }
            for (int e = 0; e < NE; ++e) {
                if (S->h_counts[e] <= 0) continue;
                const int key = il * NE + e;
                const int rs = F->ram_of[(size_t) key];
                const int vs = F->slot_of[(size_t) key];
                const uint8_t* src = nullptr;
                // still in VRAM: a tail slot past what this prompt borrows (a short prompt borrows a little of
                // the tail) - a device copy, not the disk read it used to be
                const bool dev = vs >= P.n_main && vs < P.n && P.st[(size_t) vs] == FastState::kResident &&
                                 P.key[(size_t) vs] == e;
                if (dev) src = P.slot_ptr(vs);
                else if (rs >= 0 && (RC.st[(size_t) rs] == FastState::kRHold || RC.st[(size_t) rs] == FastState::kRHelper))
                    src = RC.slot((size_t) rs);
                staged.push_back(Staged{e, src, dev});
            }
            // the prompt's routing feeds the LFU counts the decode's tiers evict by
            uint64_t ev = 0;
            for (int e = 0; e < NE; ++e) {
                const int cnt = std::abs(S->h_counts[e]);
                if (cnt == 0) continue;
                uint32_t& cc = F->cnt[(size_t) il * NE + e];
                cc = (uint32_t) std::min<uint64_t>((uint64_t) cc + (uint64_t) cnt, 1u << 24);
                ev += (uint64_t) cnt;
                uint32_t& uu = F->usage[(size_t) il * NE + e];
                uu = (uint32_t) std::min<uint64_t>((uint64_t) uu + (uint64_t) cnt, 1u << 30);
                if (uu >= (1u << 30))
                    for (auto& u : F->usage) u >>= 1;
            }
            F->cnt_events += ev;
            while (F->cnt_events >= 32768) {
                F->cnt_events -= 32768;
                for (auto& cc : F->cnt) cc >>= 1;
            }
            auto& lc = S->last_cnt[(size_t) il];
            lc.resize((size_t) NE);
            for (int e = 0; e < NE; ++e) lc[(size_t) e] = std::abs(S->h_counts[e]);
        }
        // RAM-tier experts first (DMA), disk ones last (their reads overlap the earlier groups)
        std::stable_partition(staged.begin(), staged.end(), [](const Staged& x) { return x.ram != nullptr; });
        // THE CPU'S SHARE (a host whose CPU lane computes an expert faster than PCIe moves it - one GPU beside two
        // sockets: 0.15 vs 2.1 ms): the least routed RAM-tier experts are computed on the host, from the RAM tier, while
        // the copy stream stages the rest - taken in ascending row count while the host's estimated time (an expert's
        // weights + MAYA_GLM_PREFILL_CPU_ROW_MS a row, times the learned balance kappa) stays under the PCIe time of
        // what is left.  Their rows go last in the sorted order; their outputs are uploaded into OUTP before the
        // combine.  MAYA_GLM_PREFILL_CPU=0: off.
        static const char* base_env = getenv("MAYA_GLM_PREFILL_CPU_BASE");
        const double cpu_base = base_env != nullptr ? std::atof(base_env) : 2.0;
        std::vector<Staged> cpu_set;
        {
            static const char* row_env = getenv("MAYA_GLM_PREFILL_CPU_ROW_MS");
            // the planning cost of a row: the env's, else learned from the layers before (their host time less an
            // expert's weights each, over their rows; one 3090 beside 2x Xeon 6152: ~0.056 ms; EXL3 K4 Xeon w7-3465X ~0.016 ms/row),
            // starting from the lane's timed one (row0)
            // (repeatable answers - glmfast::repeatable: the split is planned from fixed inputs only - the timed row
            // cost, the cached calibration's copy rate, kappa 1, every prestage copy still owed - since the CPU lane
            // and this GPU give different bits for an expert, a split learned from measured times parts two runs)
            const double row_ms = row_env != nullptr ? std::atof(row_env) : rep ? row0 : S->row_ms;
            if (!link_pf && !no_outpc_on() && cpu_lane(il) && glmpfs::share_ok(F->tier.get(), il)) {   // glm-dsa B8.4 / B9.9: split RAM experts take the node-split share
                std::vector<size_t> ram_i;
                int n_pcie = 0;
                for (size_t i = 0; i < staged.size(); ++i) {
                    if (staged[i].dev) continue;
                    ++n_pcie;
                    if (staged[i].ram != nullptr) ram_i.push_back(i);
                }
                std::sort(ram_i.begin(), ram_i.end(), [&](size_t a, size_t b) {
                    return S->h_counts[staged[a].e] < S->h_counts[staged[b].e];
                });
                // (the streaming rate: the prestage copies', else the calibration's; with the other part computing
                // its share, this link moves only the rest - the PCIe side's time shrinks by that share)
                const double p_ms = (S->copy_ms > 0.0 && !rep ? S->copy_ms : F->cpu_ps_ms > 0.0 ? F->cpu_ps_ms : F->cpu_p_ms) *
                                    (calc_on ? 1.0 - S->calc_share : 1.0);
                // the prestage copies the copy stream still owes (a mixer shorter than the buffer's copies): the
                // staged groups queue behind them
                int pre_left = 0;
                if (S->pre_layer == il) {
                    const int np = (int) S->pre_e.size();
                    pre_left = np;
                    for (size_t k = 0; !rep && k * PrefillState::kPreEv < (size_t) np; ++k) {
                        if (cudaEventQuery(S->ev_pdone[k]) != cudaSuccess) break;
                        pre_left = std::max(0, np - (int) (k + 1) * PrefillState::kPreEv);
                    }
                }
                double t_cpu = 0.0, t_pcie = (double) (n_pcie + pre_left) * p_ms;
                std::vector<char> take(staged.size(), 0);
                // (the device rows their outputs go up into; the other part's sum takes the last T of them)
                const int cpu_cap = moe_window_rows((size_t) T, g, exl3_) - (calc_on ? T : 0);
                int cpu_rows_taken = 0;
                for (size_t i : ram_i) {
                    // (EXL3 processes rows concurrently from trellis weights in 1.0x single-expert fixed overhead; non-EXL3 ~2.0x)
                    const double c = (rep ? 1.0 : S->kappa) * (cpu_base * F->cpu_c_ms + row_ms * S->h_counts[staged[i].e]);
                    if (t_cpu + c > t_pcie - p_ms && !glmpf::lane_first(g, S->h_counts[staged[i].e], p_ms, cpu_base * F->cpu_c_ms, row_ms)) break;   // glm-dsa B14.7
                    if (cpu_rows_taken + S->h_counts[staged[i].e] > cpu_cap) break;
                    cpu_rows_taken += S->h_counts[staged[i].e];
                    take[i] = 1;
                    t_cpu += c;
                    t_pcie -= p_ms;
                }
                std::vector<Staged> rest;
                for (size_t i = 0; i < staged.size(); ++i) (take[i] ? cpu_set : rest).push_back(staged[i]);
                staged.swap(rest);
            }
        }
        // THE OTHER PART'S SHARE (MAYA_GLM_PREFILL_CALC): calc_share of the RAM-tier experts left go to the waiting
        // GPU - the lightest ones when it has fewer multiprocessors than this one (the slower at computing), else the
        // most routed; this GPU keeps the rest, the VRAM-tail and the disk ones.  Their rows go last in the sorted
        // order, never computed here: the other part's weighted sum of them is added into ffn after the combine
        std::vector<Staged> calc_set;
        if (calc_on) {
            std::vector<size_t> ri;
            for (size_t i = 0; i < staged.size(); ++i)
                if (staged[i].ram != nullptr && !staged[i].dev) ri.push_back(i);
            const bool light = C->pf_->sms <= S->sms;
            std::stable_sort(ri.begin(), ri.end(), [&](size_t a, size_t b) {
                return light ? S->h_counts[staged[a].e] < S->h_counts[staged[b].e]
                             : S->h_counts[staged[a].e] > S->h_counts[staged[b].e];
            });
            const size_t nc = std::min(ri.size(), (size_t) std::lround(S->calc_share * (double) ri.size()));
            std::vector<char> give(staged.size(), 0);
            for (size_t k = 0; k < nc; ++k) give[ri[k]] = 1;
            std::vector<Staged> rest;
            for (size_t i = 0; i < staged.size(); ++i) (give[i] ? calc_set : rest).push_back(staged[i]);
            staged.swap(rest);
        }
        // THE LINKED HELPER'S SHARE (taken out of staged before its groups; rows assigned after the other part's)
        std::vector<Staged> hlp_set;
        if (link_pf) {
            std::vector<Staged> rest;
            for (const auto& x : staged)
                (!x.dev && x.ram != nullptr && F->helper.in_tier(x.ram, Ly.blob) ? hlp_set : rest).push_back(x);
            staged.swap(rest);
        }
        if (glmfast::dt_on()) {   // the plan: which lane computes which expert
            std::vector<int> pl;
            for (int i = 0; i < n_light; ++i) pl.push_back(h_light[3 * i]);
            pl.push_back(-1);
            for (int e = 0; e < NE; ++e) pl.push_back(S->h_counts[e] < 0 ? S->h_base[e] : 0);
            pl.push_back(-2);
            if (S->pre_layer == il) for (int e : S->pre_e) pl.push_back(e);
            pl.push_back(-3);
            for (const auto& x : staged) pl.push_back(x.e * 4 + (x.dev ? 1 : 0) + (x.ram != nullptr ? 2 : 0));
            pl.push_back(-4);
            for (const auto& x : hlp_set) pl.push_back(x.e);
            pl.push_back(-5);
            for (const auto& x : cpu_set) pl.push_back(x.e);
            for (const auto& x : calc_set) pl.push_back(x.e);
            std::fprintf(stderr, "DT pf %lld/%d l%d plan=%016llx light=%d pre=%d stg=%zu hlp=%zu cpu=%zu\n", (long long) p0,
                         T, il, (unsigned long long) glmfast::dt_fnv(pl.data(), pl.size() * sizeof(int)), n_light,
                         pre_n, staged.size(), hlp_set.size(), cpu_set.size());
        }
        int rows = rows_res + rows_pre;
        struct Group {
            int first, n, r0, nrows, max_rows, b_off;
        };
        std::vector<Group> groups;
        for (size_t i = 0; i < staged.size(); i += PrefillState::GE) {
            Group gr{(int) i, (int) std::min<size_t>(PrefillState::GE, staged.size() - i), rows, 0, 0, nb};
            S->h_bounds[nb++] = 0;
            for (int j = 0; j < gr.n; ++j) {
                const int e = staged[(size_t) gr.first + j].e;
                const int cnt = S->h_counts[e];
                S->h_base[e] = rows;
                rows += cnt;
                gr.nrows += cnt;
                gr.max_rows = std::max(gr.max_rows, cnt);
                S->h_bounds[nb++] = gr.nrows;
            }
            groups.push_back(gr);
        }
        const int cpu_r0 = rows;
        for (const auto& cx : cpu_set) {
            S->h_base[cx.e] = rows;
            rows += S->h_counts[cx.e];
        }
        const int cpu_nrows = rows - cpu_r0;
        const int calc_r0 = rows;
        for (const auto& cx : calc_set) {
            S->h_base[cx.e] = rows;
            rows += S->h_counts[cx.e];
        }
        const int calc_nrows = rows - calc_r0;
        // THE LINKED HELPER'S SHARE: every expert it owns (the RAM tier it reads in place) - their rows go last, never
        // computed here; its weighted sum of them is added into ffn after the combine
        const int hlp_r0 = rows;
        for (const auto& hx : hlp_set) {
            S->h_base[hx.e] = rows;
            rows += S->h_counts[hx.e];
        }
        const int hlp_nrows = rows - hlp_r0;
        if (rows != T * K) {
            err = "glm prefill: layer " + std::to_string(il) + " planned " + std::to_string(rows) + " of " +
                  std::to_string(T * K) + " routed rows";
            return false;
        }
        if (nb > kLightOff) {
            err = "glm prefill: the expert bounds overflowed";
            return false;
        }
        gb::copy_i32(S->h_base, M.base, NE, s);
        gb::copy_i32(S->h_bounds, M.bounds, nb, s);
        if (n_light > 0)
            gb::copy_i32(h_light, M.bounds + kLightOff, 3 * n_light, s);
        gb::expert_scatter(M.ids, M.rank, M.base, T * K, K, M.row_tok, M.pos, s);
        if (cpu_nrows > 0) {
            if (!cpu_bufs(cpu_nrows)) {
                err = "glm prefill: the CPU experts' host buffers did not allocate";
                return false;
            }
            cudaEventRecord(S->ev_x, s);   // the scatter (and x) are done up to here
            cudaStreamWaitEvent(S->xs, S->ev_x, 0);
            if (!x_down) cudaMemcpyAsync(S->x_h, S->x, (size_t) T * E * sizeof(float), cudaMemcpyDeviceToHost, S->xs);
            cudaMemcpyAsync(S->rt_h, M.row_tok + cpu_r0, (size_t) cpu_nrows * sizeof(int), cudaMemcpyDeviceToHost, S->xs);
        }
        // the linked helper's layer: its rows' tokens and the routes' positions and weights down after x, then a
        // thread waits for them and for the helper's sum while this one queues this GPU's experts; joined before the add
        if (hlp_nrows > 0) {
            if (H.th.joinable()) H.th.join();   // (a failed earlier call's thread; never live here)
            H.ok = true;
            H.err.clear();
            H.ms = 0.0;
            H.in_copied = false;
            H.out_fp16 = F->helper.pf_out_fp16();
            H.mixer = S->mixer;
            H.n = (int64_t) T * E;
            H.slot = slot;
            if (H.ev == nullptr && cudaEventCreateWithFlags(&H.ev, cudaEventDisableTiming) != cudaSuccess) {
                err = "glm prefill: the linked helper's event did not create";
                return false;
            }
            if (F->helper.pf_local()) {
                if (S->xs_in == nullptr) {
                    if (cudaStreamCreateWithFlags(&S->xs_in, cudaStreamNonBlocking) != cudaSuccess) {
                        cudaGetLastError();
                        S->xs_in = nullptr;
                    }
                }
                if (H.ev_in == nullptr && S->xs_in != nullptr) {
                    if (cudaEventCreateWithFlags(&H.ev_in, cudaEventDisableTiming) != cudaSuccess) {
                        cudaGetLastError();
                        H.ev_in = nullptr;
                    }
                }
            }
            cudaEventRecord(S->ev_x, s);   // (the scatter is done up to here)
            cudaStreamWaitEvent(S->xs, S->ev_x, 0);
            cudaMemcpyAsync(F->helper.pf_rtok(slot), M.row_tok + hlp_r0, (size_t) hlp_nrows * sizeof(int),
                            cudaMemcpyDeviceToHost, S->xs);
            cudaMemcpyAsync(F->helper.pf_pos(slot), M.pos, (size_t) T * K * sizeof(int), cudaMemcpyDeviceToHost, S->xs);
            cudaMemcpyAsync(F->helper.pf_rw(slot), M.rw, (size_t) T * K * sizeof(float), cudaMemcpyDeviceToHost, S->xs);
            cudaEventRecord(H.ev, S->xs);
            uint64_t* hk = F->helper.pf_ptrs(slot);
            int32_t* hc = F->helper.pf_cnts(slot);
            for (size_t j = 0; j < hlp_set.size(); ++j) {
                hk[j] = (uint64_t) (uintptr_t) hlp_set[j].ram;
                hc[j] = S->h_counts[hlp_set[j].e];
            }
            const int nh = (int) hlp_set.size(), dev = dev_;
            const bool dsa = g.arch == GlmArch::GlmDsa;
            const int gu = Ly.gu_type, dty = Ly.d_type, Tc = T, nr = hlp_nrows, r0c = hlp_r0, sl = slot;
            const size_t doff = Ly.down_off;
            const float lim = g.swiglu_exp;
            HlpPend* hpp = &H;
            std::mutex* mx = &link_mx;
            const maya::kernels::exl3::ExpertLayout* xlp = Ly.exl3 ? &Ly.xl : nullptr;   // (the model's layer: it outlives the call)
            H.th = std::thread([=] {
                cudaSetDevice(dev);
                if (cudaEventSynchronize(hpp->ev) != cudaSuccess) {
                    hpp->ok = false;
                    hpp->err = "glm prefill: the linked helper's inputs did not come down";
                    return;
                }
                std::lock_guard<std::mutex> lk(*mx);
                hpp->ok = F->helper.pf_post(gu, dty, doff, lim, dsa, Tc, K, nh, nr, r0c, hpp->err, sl, xlp) &&
                          F->helper.pf_wait(hpp->err, &hpp->ms);
                if (hpp->ok && F->helper.pf_local() && hpp->mixer != nullptr && S->xs_in != nullptr &&
                    hpp->ev_in != nullptr) {
                    const size_t nb = (size_t) hpp->n * (hpp->out_fp16 ? sizeof(uint16_t) : sizeof(float));
                    if (cudaMemcpyAsync(hpp->mixer, F->helper.pf_out(sl), nb, cudaMemcpyHostToDevice, S->xs_in) ==
                            cudaSuccess &&
                        cudaEventRecord(hpp->ev_in, S->xs_in) == cudaSuccess) {
                        hpp->in_copied = true;
                    }
                }
            });
        }
        S->mark("plan", s);
        const double plan_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp).count();
        S->ms_plan += plan_ms;
        if (S->stages) S->ct_plan += plan_ms;
        // EXL3: the host's experts (cpu_set) on a thread of their own from here, while this one enqueues the staged
        // experts' copies and products - that loop blocks once the device's launch queue is full, and the host's
        // experts, queued after it, started near the end of the copies they were planned beside (an 8K prompt on one
        // 3090: at plan + ~290 of a layer's ~400 ms, ~110 ms of work).  Joined before their outputs go up
        const auto x3_cpu = [&]() {
            namespace kc = maya::kernels::cpu;
            const int ncx = (int) cpu_set.size();
            std::vector<int> r_of((size_t) ncx);   // each expert's first row in the CPU segment
            for (int j = 0; j < ncx; ++j) r_of[(size_t) j] = S->h_base[cpu_set[(size_t) j].e] - cpu_r0;
            // EXL3 (the CPU lane's kernels): per expert and matrix its rows' gate and up inputs; per expert, matrix
            // and group of bands, the byte sums of all its rows (bands); per expert and band the clamped swiglu and
            // that block of each row's down input; per expert and group of bands of the outputs, the down rows into
            // out_h.  The most routed experts' jobs first (cpu_set is in ascending row count), so the pool ends
            // together
            const int GB = nff / 128, DB = E / 128, NX = kc::kExl3CpuMaxN;
            const size_t per = 2 * (size_t) E + 3 * (size_t) nff + (size_t) nff / 128 + 2;
            if (S->c_x3.size() < (size_t) cpu_nrows * per) S->c_x3.resize((size_t) cpu_nrows * per);
            float* const X3 = S->c_x3.data();
            const auto xh = [&](int r, int m) { return X3 + (size_t) r * per + (size_t) m * E; };
            const auto acc = [&](int r, int m) { return X3 + (size_t) r * per + 2 * (size_t) E + (size_t) m * nff; };
            const auto xd = [&](int r) { return acc(r, 2); };
            const auto xds = [&](int r) { return xd(r) + nff; };
            const auto xsum = [&](int r) { return xds(r) + nff / 128; };
            const auto part = [&](int j, int m) {
                const uint8_t* blob = cpu_set[(size_t) j].ram;
                kc::Exl3Part p;
                p.trellis = (const uint32_t*) (blob + Ly.xl.trellis[m]);
                p.suh = (const uint16_t*) (blob + Ly.xl.suh[m]);
                p.svh = (const uint16_t*) (blob + Ly.xl.svh[m]);
                p.k = m < 2 ? E : nff;
                p.n = m < 2 ? nff : E;
                p.k2 = Ly.xl.k2[m];
                return p;
            };
            // (jobs of an expert's rows: one a row and band were ~175K claims of one counter a layer)
            F->cpu_pool->run(ncx * 2, [&](int job) {
                const int j = ncx - 1 - (job >> 1), m = job & 1, r0 = r_of[(size_t) j];
                const kc::Exl3Part p = part(j, m);
                for (int r = r0; r < r0 + S->h_counts[cpu_set[(size_t) j].e]; ++r)
                    xsum(r)[m] = kc::exl3_cpu_prepare(p, S->x_h + (size_t) S->rt_h[r] * E, xh(r, m));
            });
            // expert j's rows through the kNB bands from b0 of matrix m (k = the matrix's inputs; out(r): the row's
            // 128 kNB outputs): up to NX of them from one decode of each tile row, more as a GEMM over each band's
            // chunks decoded once, the rows' chunk of inputs kept in L2 for all kNB bands (exl3_cpu_band_gemm)
            constexpr int kNB = 4;
            const auto bands = [&](int j, int m, int b0, const std::function<const float*(int)>& in,
                                   const std::function<float*(int)>& out) {
                const kc::Exl3Part p = part(j, m);
                const int cnt = S->h_counts[cpu_set[(size_t) j].e], r0 = r_of[(size_t) j];
                thread_local std::vector<const float*> xp;
                thread_local std::vector<float*> ap;
                xp.resize((size_t) cnt);
                ap.resize((size_t) cnt);
                for (int i = 0; i < cnt; ++i) {
                    xp[(size_t) i] = in(r0 + i);
                    ap[(size_t) i] = out(r0 + i);
                }
                if (cnt <= NX) {
                    thread_local std::vector<float*> bp;
                    bp.resize((size_t) cnt);
                    for (int b = 0; b < kNB; ++b) {
                        for (int i = 0; i < cnt; ++i) bp[(size_t) i] = ap[(size_t) i] + b * 128;
                        kc::exl3_cpu_band_acc_n(p, xp.data(), cnt, (b0 + b) * 128, 0, p.k / 16, bp.data());
                    }
                    return;
                }
                thread_local std::vector<float> wc;
                wc.resize(kc::exl3_cpu_gemm_scratch() + 16);
                float* const w64 = (float*) (((uintptr_t) wc.data() + 63) & ~(uintptr_t) 63);
                kc::exl3_cpu_band_gemm(p, xp.data(), cnt, b0 * 128, kNB, ap.data(), w64);
            };
            const int GG = GB / kNB, DG = DB / kNB;   // band groups of gate/up, of down
            F->cpu_pool->run(ncx * 2 * GG, [&](int job) {
                const int j = ncx - 1 - job / (2 * GG), m = job / GG % 2, b0 = job % GG * kNB;
                bands(j, m, b0, [&](int r) { return (const float*) xh(r, m); },
                      [&](int r) { return acc(r, m) + b0 * 128; });
            });
            F->cpu_pool->run(ncx * GB, [&](int job) {
                const int j = ncx - 1 - job / GB, b = job % GB, r0 = r_of[(size_t) j];
                const kc::Exl3Part pt[3] = {part(j, 0), part(j, 1), part(j, 2)};
                for (int r = r0; r < r0 + S->h_counts[cpu_set[(size_t) j].e]; ++r) {
                    float y[2][128], hb[128];
                    for (int m = 0; m < 2; ++m)
                        kc::exl3_cpu_band_out(pt[m], acc(r, m) + b * 128, xsum(r)[m], b * 128, y[m]);
                    const float lim = g.swiglu_exp;
                    for (int c = 0; c < 128; ++c) {
                        float gv = y[0][c], uv = y[1][c];
                        if (lim > 0.0f) {
                            gv = std::min(gv, lim);
                            uv = std::min(std::max(uv, -lim), lim);
                        }
                        hb[c] = gv / (1.0f + std::exp(-gv)) * uv;
                    }
                    xds(r)[b] = kc::exl3_cpu_prepare_block(pt[2].suh + b * 128, hb, xd(r) + (size_t) b * 128);
                }
            });
            F->cpu_pool->run(ncx * DG, [&](int job) {
                const int j = ncx - 1 - job / DG, b0 = job % DG * kNB;
                thread_local std::vector<float> a;
                a.resize((size_t) S->h_counts[cpu_set[(size_t) j].e] * 128 * kNB);
                const int r0 = r_of[(size_t) j];
                bands(j, 2, b0, [&](int r) { return (const float*) xd(r); },
                      [&](int r) { return a.data() + (size_t) (r - r0) * 128 * kNB; });
                const kc::Exl3Part pd = part(j, 2);
                for (int t = 0; t < S->h_counts[cpu_set[(size_t) j].e]; ++t) {
                    float s = 0.0f;
                    for (int k = 0; k < nff / 128; ++k) s += xds(r0 + t)[k];
                    for (int b = 0; b < kNB; ++b)
                        kc::exl3_cpu_band_out(pd, a.data() + ((size_t) t * kNB + b) * 128, s, (b0 + b) * 128,
                                              S->out_h + (size_t) (r0 + t) * E + (b0 + b) * 128);
                }
            });
        };
        std::thread x3_th;
        struct Join {
            std::thread& t;
            ~Join() {
                if (t.joinable()) t.join();
            }
        } x3_join{x3_th};
        bool x3_ok = true;
        auto x3_t0 = std::chrono::steady_clock::now(), x3_t1 = x3_t0;
        if (cpu_nrows > 0 && Ly.exl3)
            x3_th = std::thread([&] {
                cudaSetDevice(dev_);
                x3_t0 = std::chrono::steady_clock::now();
                x3_ok = cudaStreamSynchronize(S->xs) == cudaSuccess;
                if (x3_ok) x3_cpu();
                x3_t1 = std::chrono::steady_clock::now();
            });
        // the other part's share (MAYA_GLM_PREFILL_CALC): its work goes onto its GPU from a thread of its own (this
        // thread's launches block once this GPU's queue is full), joined before the sum's way up is queued here
        const bool calc_run = calc_on && !calc_set.empty();
        CalcJob calc_job;
        bool calc_ok = true;
        std::string calc_err;
        std::thread calc_th;
        Join calc_join{calc_th};
        if (calc_run) {
            calc_job.owner = this;
            calc_job.T = T;
            calc_job.lay = &Ly.xl;
            calc_job.blob = Ly.blob;
            for (const auto& cx : calc_set) {
                calc_job.ram.push_back(cx.ram);
                calc_job.e.push_back(cx.e);
                calc_job.cnt.push_back(S->h_counts[cx.e]);
            }
            S->calc_experts += calc_set.size();
            S->calc_rows += (uint64_t) calc_nrows;
            calc_th = std::thread([&] {
                cudaSetDevice(C->dev_);
                calc_ok = C->prefill_calc(calc_job, calc_err);
            });
        }

        // ---- the OUTPUT WINDOW: OUTP row 0 is sorted row wb; rows [w_lo, w_hi) are computed and not yet added into ffn.
        //      A set's rows go in contiguous with what it holds, else the window is added into ffn first (moe_combine_add)
        //      and starts at the set; a set larger than the window runs in parts at expert boundaries
        const int W = moe_window_rows((size_t) T, g, exl3_);
        int wb = 0, w_lo = 0, w_hi = 0;
        const auto flush = [&]() {
            if (w_hi > w_lo) gb::moe_combine_add(M.OUTP, wb, w_lo, w_hi, M.pos, M.rw, T, K, E, S->ffn, s);
            w_lo = w_hi = 0;
        };
        const auto place = [&](int a, int n) {   // -> the OUTP row of sorted row a
            if (!(w_hi > w_lo && a == w_hi && a + n <= wb + W)) {
                flush();
                wb = a;
                w_lo = a;
            }
            w_hi = a + n;
            return a - wb;
        };
        const size_t qblk = mmq::q8_block_bytes();
        // the SwiGLU in the gate/up product's write-back where MMQ has it: the product
        // writes T x n_ff values instead of T x 2 n_ff that a separate kernel reads back, bit-identical to it.
        // MAYA_GLM_MMQ_GLU=0: the separate kernel.
        static const bool glu_on = [] {
            const char* v = getenv("MAYA_GLM_MMQ_GLU");
            return v == nullptr || std::atoi(v) != 0;
        }();
        const bool glu = glu_on && mmq::glu_supported(Ly.gu_type, nff);
        // the Volta grouped-WMMA products for this layer (MAYA_PF_WMMA): the run_set's branch below converts the
        // activations to FP16 and runs both products on the tensor cores; a rejected launch falls back to MMQ once
        const bool wmma = moe_wmma_on(Ly.gu_type, Ly.d_type, E, nff);
        static bool wmma_fell_back = false;
        // the FP16 products of a matrix MMQ cannot multiply (expert_f16: IQ1_M; on a V100 a type without sm_70 code),
        // the layer's other matrix on MMQ as in any layer: each routed expert's matrix dequantized to FP16 (convert.cu)
        // and multiplied by cuBLAS over its rows, kF16ExpertRows a GEMM (prefill_setup sized the scratch for it)
        // (an EXL3 layer has its own products, a layer the HIP fused kernel takes runs that: as prefill_setup)
        const bool f16_any = !Ly.exl3 && !experts_fused(g, Ly.gu_type, Ly.d_type);
        const bool f16_gu = f16_any && expert_f16(g, Ly.gu_type), f16_dn = f16_any && expert_f16(g, Ly.d_type);
        const int64_t f16_wgu = (int64_t) 2 * nff * E, f16_wdn = (int64_t) E * nff;
        if ((f16_gu && S->w16_elems < f16_wgu + E) || (f16_dn && S->w16_elems < f16_wdn + nff)) {
            err = "glm prefill: no FP16 weight scratch for the layer's expert products";
            return false;
        }
        // MAYA_GLM_PREFILL_F16_ROWS=<n> (tests): at most n rows a GEMM, so an expert's rows run in several blocks
        static const int f16_rows_env = [] {
            const char* v = getenv("MAYA_GLM_PREFILL_F16_ROWS");
            return v ? std::max(1, std::atoi(v)) : 0;
        }();
        const auto f16_cap = [&](int64_t room) {
            const int cap = (int) std::max<int64_t>(1, room);
            return f16_rows_env > 0 ? std::min(cap, f16_rows_env) : cap;
        };
        // gate/up of the set's experts [i0, i1) into GU's rows (2 n_ff floats apart, the set's row a first), as MMQ
        // writes them; the activations are the chunk's rows the set's sorted rows name (row_tok)
        const auto f16_gate_up = [&](const uint8_t* wbase, int i0, int i1, size_t stride, const int* hb, int a, int r0,
                                     float* GU) {
            namespace x3 = maya::kernels::exl3;
            const int cap = f16_cap((S->w16_elems - f16_wgu) / E);
            uint16_t* X16 = S->w16 + f16_wgu;
            for (int i = i0; i < i1; ++i) {
                const int n_i = hb[i + 1] - hb[i];
                if (n_i <= 0) continue;
                mmq::to_f16(Ly.gu_type, wbase + (size_t) i * stride, S->w16, f16_wgu, s);
                for (int c0 = 0; c0 < n_i; c0 += cap) {
                    const int n = std::min(cap, n_i - c0);
                    x3::rows_f16(S->x, E, M.row_tok + r0 + hb[i] + c0, n, E, X16, s);
                    blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * nff, n, E, &one, S->w16, CUDA_R_16F, E,
                                         X16, CUDA_R_16F, E, &zero, GU + (size_t) (hb[i] - a + c0) * (2 * nff),
                                         CUDA_R_32F, 2 * nff, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                            "gemm f16 expert gate/up");
                }
            }
        };
        // down of the set's experts [i0, i1): h from GU's rows (2 n_ff floats apart) into Y0's rows (n_embd apart) -
        // the same base, so experts and row blocks run from the last: output row k starts k * n_embd floats in, past
        // every h row below k (2 n_ff <= n_embd), and the h rows at and after k were read already.  glm-dsa: the FP16
        // range guard on h (B15.1; MoE down inputs can pass 65504), as the shared expert's products have it.
        const auto f16_down = [&](const uint8_t* wbase, int i0, int i1, size_t stride, const int* hb, int a, float* GU,
                                  float* Y0) {   // (not OUT: an empty macro in the Windows headers)
            namespace x3 = maya::kernels::exl3;
            const bool guard = g.arch == GlmArch::GlmDsa;
            const int cap = f16_cap((S->w16_elems - f16_wdn) / nff);
            uint16_t* H16 = S->w16 + f16_wdn;
            for (int i = i1 - 1; i >= i0; --i) {
                const int n_i = hb[i + 1] - hb[i];
                if (n_i <= 0) continue;
                mmq::to_f16(Ly.d_type, wbase + (size_t) i * stride + Ly.down_off, S->w16, f16_wdn, s);
                for (int b = (n_i - 1) / cap; b >= 0; --b) {
                    const int c0 = b * cap, n = std::min(cap, n_i - c0), k = hb[i] - a + c0;
                    const float* h = GU + (size_t) k * (2 * nff);
                    float* Y = Y0 + (size_t) k * E;
                    x3::rows_f16(h, 2 * nff, nullptr, n, nff, H16, s);
                    if (guard) glmd::f16_guard_rows(h, 2 * nff, 0, 1, nff, n, H16, s);
                    blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, E, n, nff, &one, S->w16, CUDA_R_16F, nff,
                                         H16, CUDA_R_16F, nff, &zero, Y, CUDA_R_32F, E, CUBLAS_COMPUTE_32F,
                                         CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                            "gemm f16 expert down");
                    if (guard) glmd::f16_guard_after(H16, nff, Y, E, E, n, 0.0f, s);
                }
            }
        };
        // (fused & fused_x_ready initialized above right after carve_moe)
        // one expert set through gate/up, swiglu and down: its rows [r0 + hb[0], r0 + hb[n_exp]) of the sorted order
        // (hb: the set's bounds on the host, d_bounds the same on the device), in parts of at most W rows
        const auto run_set = [&](const uint8_t* wbase, int n_exp, size_t stride, const int* d_bounds, const int* hb,
                                 int r0) {
            for (int i0 = 0; i0 < n_exp;) {
                int i1 = i0 + 1;   // (one expert never has more rows than T <= W)
                while (i1 < n_exp && hb[i1 + 1] - hb[i0] <= W) ++i1;
                const int a = hb[i0], nrows = hb[i1] - a;
                int max_rows = 0;
                for (int i = i0; i < i1; ++i) max_rows = std::max(max_rows, hb[i + 1] - hb[i]);
                if (nrows > 0) {
                    const int o = place(r0 + a, nrows);
#if defined(MAYA_HIP_PREFILL_FUSED)
                    if (fused) {
                        namespace rf = maya::prefill::rdna4;
                        const rf::Geometry geo{Ly.gu_type, Ly.d_type,
                            Ly.gu_bytes / (size_t) nff, Ly.dn_bytes / (size_t) E,
                            Ly.gu_bytes, Ly.down_off, g.swiglu_exp};
                        if (fused_f16) {
                            maya::prefill::rdna_f16::experts(
                                wbase + (size_t) i0 * stride, stride, geo, i1 - i0,
                                d_bounds + i0, hb + i0, M.tiles, S->x16, M.row_tok + r0 + a,
                                (uint16_t*) M.Hq, M.OUTP + (size_t) o * E, s);
                        } else {
                            if (!fused_x_ready) {
                                rf::quantize(S->x, T, E, M.Xq, s);
                                fused_x_ready = true;
                            }
                            rf::experts(wbase + (size_t) i0 * stride, stride, geo, i1 - i0,
                                        d_bounds + i0, hb + i0, M.tiles, M.Xq, M.row_tok + r0 + a, M.Hq,
                                        M.OUTP + (size_t) o * E, s);
                        }
                        S->mark("moe_fused", s);
                        i0 = i1;
                        continue;
                    }
#endif
                    float* GU = M.OUTP + (size_t) o * E;   // 2 * n_ff == n_embd: the set's own OUTP rows hold its gate/up
                    if (wmma && !wmma_fell_back) {
                        // the FP16 tensor-core products: the part's rows gathered from S->x into Xq (the q8_1 sizing
                        // covers W * E halves), the FP32 gate/up split through the clamped swiglu into Hq (its q8_1
                        // sizing covers W * n_ff halves), the down back into the window's OUTP rows.  The bounds are
                        // the set's from a and the activations start a rows back, as in the MMQ products' trick.
                        auto* x16 = reinterpret_cast<uint16_t*>(M.Xq) - (int64_t) a * E;
                        auto* h16 = reinterpret_cast<uint16_t*>(M.Hq) - (int64_t) a * nff;
                        maya::kernels::exl3::rows_f16(S->x, E, M.row_tok + r0 + a, nrows, E, x16 + (int64_t) a * E, s);
                        const int avg_rows = std::max(1, nrows / std::max(1, i1 - i0));
                        const bool gu_ok =
                            maya::kernels::glm_v100::gemm_iq_f16_grouped(
                                Ly.gu_type, wbase + (size_t) i0 * stride, stride, 2 * nff, E, x16, E,
                                d_bounds + i0, i1 - i0, max_rows, GU - (int64_t) a * (2 * nff), 2 * nff, s, avg_rows,
                                hb + i0) ||
                            maya::kernels::gemm_iq_f16_grouped(
                                Ly.gu_type, wbase + (size_t) i0 * stride, stride, 2 * nff, E, x16, E,
                                d_bounds + i0, i1 - i0, max_rows, GU - (int64_t) a * (2 * nff), 2 * nff, s);
                        if (!gu_ok) {
                            wmma_fell_back = true;
                            std::fprintf(stderr, "glm prefill: grouped WMMA rejected the gate/up shape, MMQ from here\n");
                        } else {
                            gb::swiglu_rows_h16(GU, h16 + (int64_t) a * nff, nrows, nff, g.swiglu_exp, s);
                            float* Ydn = M.OUTP + ((int64_t) o - (int64_t) a) * E;
                            const bool dn_ok =
                                maya::kernels::glm_v100::gemm_iq_f16_grouped(
                                    Ly.d_type, wbase + (size_t) i0 * stride + Ly.down_off, stride, E, nff, h16, nff,
                                    d_bounds + i0, i1 - i0, max_rows, Ydn, E, s, avg_rows, hb + i0) ||
                                maya::kernels::gemm_iq_f16_grouped(
                                    Ly.d_type, wbase + (size_t) i0 * stride + Ly.down_off, stride, E, nff, h16, nff,
                                    d_bounds + i0, i1 - i0, max_rows, Ydn, E, s);
                            if (!dn_ok) {
                                wmma_fell_back = true;
                                std::fprintf(stderr, "glm prefill: grouped WMMA rejected the down shape, MMQ from here\n");
                            } else {
                                S->mark("moe_wmma", s);
                                i0 = i1;
                                continue;
                            }
                        }
                    }
                    if (f16_gu) {
                        f16_gate_up(wbase, i0, i1, stride, hb, a, r0, GU);
                        gb::swiglu_rows(GU, GU, nrows, nff, g.swiglu_exp, s, 2 * nff);   // (in place, as MMQ's below)
                    } else {
                        mmq::quantize(S->x, M.row_tok + r0 + a, M.Xq, Ly.gu_type, E, E, nrows, s);
                        glmpf::mmq_clamp(g.arch == GlmArch::GlmDsa, M.Xq, nrows, E, Ly.gu_type, s);   // glm-dsa B14.1
                        mmq::Product gu;
                        gu.w = wbase + (size_t) i0 * stride;
                        gu.type = Ly.gu_type;
                        gu.w_rows = 2 * nff;
                        gu.w_cols = E;
                        gu.expert_bytes = stride;
                        gu.n = i1 - i0;
                        gu.xq = (const uint8_t*) M.Xq - (size_t) a * qblk;
                        gu.bounds = d_bounds + i0;
                        gu.ids = S->iota;
                        gu.total_rows = nrows;
                        gu.max_rows = max_rows;
                        gu.dst = GU - (size_t) a * (2 * nff);
                        gu.ld_dst = 2 * nff;
                        if (glu) {
                            S->mq->run_glu(gu, g.swiglu_exp, s);   // (h in each row's first n_ff floats, as below)
                        } else {
                            S->mq->run(gu, s);
                            gb::swiglu_rows(GU, GU, nrows, nff, g.swiglu_exp, s, 2 * nff);   // (in place: no T x K x n_ff buffer)
                        }
                    }
                    S->check_stage(f16_gu ? "experts gate/up (FP16)" : "experts gate/up (MMQ)", s);   // (off: nothing)
                    if (f16_dn) {
                        f16_down(wbase, i0, i1, stride, hb, a, GU, GU);   // (the window rows MMQ's down writes: OUTP + o)
                        S->check_stage("experts down (FP16)", s);
                        i0 = i1;
                        continue;
                    }
                    mmq::quantize(GU, nullptr, M.Hq, Ly.d_type, nff, 2 * nff, nrows, s);
                    glmpf::mmq_clamp(g.arch == GlmArch::GlmDsa, M.Hq, nrows, nff, Ly.d_type, s);   // glm-dsa B14.1
                    mmq::Product dn;
                    dn.w = wbase + (size_t) i0 * stride + Ly.down_off;
                    dn.type = Ly.d_type;
                    dn.w_rows = E;
                    dn.w_cols = nff;
                    dn.expert_bytes = stride;
                    dn.n = i1 - i0;
                    dn.xq = (const uint8_t*) M.Hq - (size_t) a * qblk;
                    dn.bounds = d_bounds + i0;
                    dn.ids = S->iota;
                    dn.total_rows = nrows;
                    dn.max_rows = max_rows;
                    dn.dst = M.OUTP + (size_t) (o - a) * E;
                    dn.ld_dst = E;
                    S->mq->run(dn, s);
                    S->check_stage("experts down (MMQ)", s);
                }
                i0 = i1;
            }
        };
        // EXL3 experts: this GPU's lane (x3_run_set) over the window
        X3Lane x3l;
        x3l.s = s;
        x3l.blas = S->blas;
        x3l.w16 = S->w16;
        x3l.w16_elems = S->w16_elems;
        x3l.x = S->x;
        x3l.x16 = S->x16;
        x3l.row_tok = M.row_tok;
        x3l.OUTP = M.OUTP;
        x3l.W = W;
        x3l.T = T;
        x3l.place = place;
        x3l.lay = &Ly.xl;
        x3l.E = E;
        x3l.nff = nff;
        x3l.limit = g.swiglu_exp;
        // FP16 EXPERTS (Volta): a quantized expert routed by at least MAYA_GLM_PREFILL_BLAS rows of the chunk is
        // dequantized to FP16 (llama.cpp's convert.cu) and multiplied by cuBLAS on the FP16 tensor cores - the
        // 25M-weight decode once an expert, the GEMM at the FP16 rate (~53 TFLOPS from ~200 rows an expert on a V100,
        // where MMQ has no int8 tensor cores: ~25 TOPS); lighter experts stay on MMQ.  GLM-5.3-Flash on one V100, two
        // rounds: 27K prompt 39.7 / 39.9 -> 31.7 / 31.8 s, 8K 623 / 621 -> 764 / 764 tok/s, 2K 549 / 548 -> 581 / 568;
        // KL against MMQ 0.015 (MMQ against itself 0), the target token's log-prob +0.025 (FP16 activations, not q8_1).
        // Default 128 rows on sm_70 (Turing+ run MMQ on int8 tensor cores: 0 there); 0 = MMQ only.
        // (per device: a split over a V100 and a newer card keeps MMQ on the newer one)
        const int blas_rows = [] {
            static const int env = [] {
                const char* v = getenv("MAYA_GLM_PREFILL_BLAS");
                return v ? std::max(0, std::atoi(v)) : -1;
            }();
            if (env >= 0) return env;
#if defined(MAYA_USE_HIP)
            return 0;   // (MMQ only: the FP16 path is measured on Volta)
#else
            static int blas_dev[16] = {};   // rows + 1 per device, 0: not looked at yet
            int dev = 0;
            cudaGetDevice(&dev);
            if (dev < 0 || dev >= 16) dev = 0;
            if (blas_dev[dev] == 0) {
                int major = 0, minor = 0;
                cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
                cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
                blas_dev[dev] = (major == 7 && minor == 0 ? 128 : 0) + 1;
            }
            return blas_dev[dev] - 1;
#endif
        }();
        const bool use_blas = blas_rows > 0 && !(wmma && !wmma_fell_back && getenv("MAYA_GLM_PREFILL_BLAS") == nullptr) &&
                              !Ly.exl3 && mmq::to_f16_supported(Ly.gu_type) &&
                              mmq::to_f16_supported(Ly.d_type) && S->w16_mmq_elems >= (int64_t) 2 * nff * E + E;
        const auto run_blas_q = [&](const uint8_t* blob, int a, int nrows, int r0) {
            namespace x3 = maya::kernels::exl3;
            const int64_t wgu = (int64_t) 2 * nff * E, wdn = (int64_t) E * nff;
            // (the scratch as it was before the FP16 expert products' room: this rule's GEMMs as without them)
            const int gu_rows = (int) std::max<int64_t>(1, (S->w16_mmq_elems - wgu) / E);
            const int dn_rows = (int) std::max<int64_t>(1, (S->w16_mmq_elems - wdn) / nff);
            const int o = place(r0 + a, nrows);
            float* GU = M.OUTP + (size_t) o * E;   // the expert's own OUTP rows hold its gate/up
            // glm-dsa (GPU day 1): the gate/up rows are packed 2 n_ff wide - swiglu_rows reads its rows at that stride -
            // at the END of the expert's OUTP rows, so the down's outputs (stride n_embd, from the start) never reach a
            // row not yet read.  With 2 n_ff == n_embd (Flash) G2 == GU and ldg == E: the same calls as before.  (Rows
            // written at stride n_embd and read at 2 n_ff broke every heavy expert of a long glm-dsa prompt.)
            const int ldg = 2 * nff;
            float* G2 = GU + (size_t) nrows * (size_t) (E - ldg);
            mmq::to_f16(Ly.gu_type, blob, S->w16, wgu, s);
            uint16_t* X16 = S->w16 + wgu;
            for (int c0 = 0; c0 < nrows; c0 += gu_rows) {
                const int n = std::min(gu_rows, nrows - c0);
                x3::rows_f16(S->x, E, M.row_tok + r0 + a + c0, n, E, X16, s);
                blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * nff, n, E, &one, S->w16, CUDA_R_16F, E,
                                     X16, CUDA_R_16F, E, &zero, G2 + (size_t) c0 * ldg, CUDA_R_32F, ldg,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                        "gemm q gate/up");
            }
            gb::swiglu_rows(G2, G2, nrows, nff, g.swiglu_exp, s, 2 * nff);
            mmq::to_f16(Ly.d_type, blob + Ly.down_off, S->w16, wdn, s);
            uint16_t* H16 = S->w16 + wdn;
            for (int c0 = 0; c0 < nrows; c0 += dn_rows) {
                const int n = std::min(dn_rows, nrows - c0);
                x3::rows_f16(G2 + (size_t) c0 * ldg, ldg, nullptr, n, nff, H16, s);
                blas_ck(cublasGemmEx(S->blas, CUBLAS_OP_T, CUBLAS_OP_N, E, n, nff, &one, S->w16, CUDA_R_16F, nff, H16,
                                     CUDA_R_16F, nff, &zero, GU + (size_t) c0 * E, CUDA_R_32F, E, CUBLAS_COMPUTE_32F,
                                     CUBLAS_GEMM_DEFAULT_TENSOR_OP),
                        "gemm q down");
            }
        };
        // in set order: runs of lighter experts through MMQ (run_set over the run), the heavy ones alone through cuBLAS
        const auto run_set_q = [&](const uint8_t* wbase, int n_exp, size_t stride, const int* d_bounds, const int* hb,
                                   int r0) {
            for (int i = 0; i < n_exp;) {
                const int rows = hb[i + 1] - hb[i];
                if (rows >= blas_rows) {
                    run_blas_q(wbase + (size_t) i * stride, hb[i], rows, r0);
                    ++i;
                } else {
                    int j = i + 1;
                    while (j < n_exp && hb[j + 1] - hb[j] < blas_rows) ++j;
                    run_set(wbase + (size_t) i * stride, j - i, stride, d_bounds + i, hb + i, r0);
                    i = j;
                }
            }
        };
        const auto run_set_x3 = [&](const uint8_t* wbase, int n_exp, size_t stride, const int* d_bounds, const int* hb,
                                    int r0) { x3_run_set(x3l, wbase, n_exp, stride, d_bounds, hb, r0); };
        const auto run_any = [&](const uint8_t* wbase, int n_exp, size_t stride, const int* d_bounds, const int* hb,
                                 int r0) {
            if (Ly.exl3) run_set_x3(wbase, n_exp, stride, d_bounds, hb, r0);
            else if (use_blas) run_set_q(wbase, n_exp, stride, d_bounds, hb, r0);
            else run_set(wbase, n_exp, stride, d_bounds, hb, r0);
        };
        if (2 * nff > E) {   // glm-dsa B9.1: was != (glm-dsa: 2 x 2048 < 6144 fits the set's output rows)
            err = "glm prefill: 2 * n_ff_exp > n_embd (the gate/up rows would not fit the set's output rows)";
            return false;
        }
        // the disk-only experts (staged last, ascending): their indices in the reader's order - inside the segment
        // predicted one layer ago, or appended now
        std::vector<int> dlist, gidx;   // staged indices of the disk experts; their reader indices
        for (size_t i = 0; i < staged.size(); ++i)
            if (staged[i].ram == nullptr) dlist.push_back((int) i);
        int seg_end = dq.n.load();
        if (pred_layer == il) {
            size_t p = 0;
            for (int k : dlist) {
                const int e = staged[(size_t) k].e;
                while (p < pred_e.size() && pred_e[p] != e) ++p;
                if (p == pred_e.size()) break;
                gidx.push_back(pred0 + (int) p);
            }
            seg_end = pred0 + (int) pred_e.size();
            if (gidx.size() != dlist.size()) {   // (cannot happen: the plan's disk set is within the prediction)
                dq.copied.store(seg_end, std::memory_order_release);   // the predicted slots are free again
                gidx.clear();
            }
        }
        if (gidx.size() != dlist.size()) {
            for (int k : dlist) gidx.push_back(dq.push(il, staged[(size_t) k].e));
            seg_end = dq.n.load();
        }
        pred_layer = -1;
        if (pred_t > 0 && T >= pred_t && il + 1 < l1_ && F->L[(size_t) il + 1].moe) {
            pred_e = disk_only(il + 1);
            pred0 = dq.n.load();
            for (int e : pred_e) dq.push(il + 1, e);
            pred_layer = il + 1;
        }
        // the resident experts: the lightly routed ones through the light kernels, the rest in one MMQ product over
        // the layer's whole pool partition (the light ones empty there), while the copy stream stages
        if (n_light > 0) {
            const int o = place(rows_mmq, rows_res - rows_mmq);   // (light rows: at most kLightMax * kLightRows <= W)
            if (!gf::rows_experts(Ly.gu_type, Ly.d_type, P.base, P.stride, Ly.down_off, M.bounds + kLightOff, n_light,
                                  M.row_tok, S->x, T, E, nff, g.swiglu_exp, rows_mmq, rows_res, M.Xq, M.Hq,
                                  M.OUTP + (size_t) (o - rows_mmq) * E, E, s)) {
                err = "glm prefill: the light expert kernels refused the layer's types";
                return false;
            }
        }
        S->mark("moe_light", s);
        // MAYA_GLM_PREFILL_LIGHT_CHECK=1 (debug): the light rows again through MMQ, compared row by row
        // (it reads the light rows where they were before the output window: only before any other set ran)
        static const bool light_check = getenv("MAYA_GLM_PREFILL_LIGHT_CHECK") != nullptr;
        if (light_check && n_light > 0 && wb == rows_mmq) {
            const int nl_rows = rows_res - rows_mmq;
            std::vector<float> A((size_t) nl_rows * E), B((size_t) nl_rows * E);
            cudaStreamSynchronize(s);
            cudaMemcpy(A.data(), M.OUTP, A.size() * sizeof(float), cudaMemcpyDeviceToHost);
            int* hb = S->h_bounds + 4096;
            int nbc = 0, max_l = 0, li = 0;
            hb[nbc++] = 0;
            for (int sl = 0; sl < P.n_main; ++sl) {
                int add = 0;
                if (li < n_light && h_light[3 * li] == sl) {
                    add = h_light[3 * li + 2];
                    max_l = std::max(max_l, add);
                    ++li;
                }
                hb[nbc] = hb[nbc - 1] + add;
                ++nbc;
            }
            cudaMemcpy(M.bounds + 4096, hb, (size_t) nbc * sizeof(int), cudaMemcpyHostToDevice);
            w_lo = w_hi = 0;   // (the light rows are re-run over the same window rows: not added twice)
            run_set(P.base, P.n_main, P.stride, M.bounds + 4096, hb, rows_mmq);
            cudaStreamSynchronize(s);
            cudaMemcpy(B.data(), M.OUTP, B.size() * sizeof(float), cudaMemcpyDeviceToHost);
            double num = 0, den = 0, worst = 0;
            for (int r = 0; r < nl_rows; ++r) {
                double rn = 0, rd = 0;
                for (int j = 0; j < E; ++j) {
                    const double dlt = (double) A[(size_t) r * E + j] - B[(size_t) r * E + j];
                    rn += dlt * dlt;
                    rd += (double) B[(size_t) r * E + j] * B[(size_t) r * E + j];
                }
                num += rn;
                den += rd;
                worst = std::max(worst, std::sqrt(rn / std::max(1e-30, rd)));
            }
            std::fprintf(stderr, "glm prefill light check layer %d: %d experts, %d rows, rel L2 %.3e, worst row %.3e\n", il,
                         n_light, nl_rows, std::sqrt(num / std::max(1e-30, den)), worst);
        }
        run_any(P.base, P.n_main, P.stride, M.bounds + b_res, S->h_bounds + b_res, 0);
        (void) max_res;
        S->rows_resident += (uint64_t) rows_res;
        if (S->stages) {
            S->ct_res += (uint64_t) P.n_main;
            S->ct_res_r += (uint64_t) rows_res;
        }
        S->mark("moe_resident", s);
        if (S->pre_layer == il) {
            if (rows_pre > 0) {
                cudaStreamWaitEvent(s, S->ev_pready, 0);
                run_any(S->pbuf, (int) S->pre_e.size(), P.stride, M.bounds + b_pre, S->h_bounds + b_pre, rows_res);
                S->pre_rows += (uint64_t) rows_pre;
            }
            cudaEventRecord(S->ev_pfree, s);   // (the next layer's prestage overwrites pbuf after this)
            S->pre_layer = -1;
            S->mark("moe_prestaged", s);
        }
        int dk = 0;   // the next disk expert (index into dlist / gidx)
        int n_staged_pcie = 0;   // (the split's balance: the copy stream's time when the host computes experts too)
        for (const auto& st : staged) n_staged_pcie += st.dev ? 0 : 1;
        const int ev_base = (int) S->sn;
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            const Group& gr = groups[gi];
            const int b = (int) (gi % PrefillState::NG);
            uint8_t* gdst = S->gbuf + glmd::mmq_group_offset(b, PrefillState::GE, P.stride);   // glm-dsa B15.2
            if (S->stages) S->stage_mark(F->copy);   // the lane's last copy is in: from here it waits for the ring
            cudaStreamWaitEvent(F->copy, S->ev_free[b], 0);
            Glm5Model* const H = S->help;
            bool h_used = false;
            const size_t h_stride = H != nullptr ? H->pf_->gbuf_bytes / ((size_t) PrefillState::NG * PrefillState::GE) : 0;
            if (S->stages) S->stage_mark(F->copy);   // the group's staging slot is free
            const int dk0 = dk;
            for (int j = 0; j < gr.n; ++j) {
                const Staged& st = staged[(size_t) gr.first + j];
                if (H != nullptr && (j & 1) && st.ram != nullptr && !st.dev && h_stride >= Ly.blob) {
                    // through the other GPU's link: its gbuf slot (b, j), then peer to peer into ours
                    uint8_t* hst = H->pf_->gbuf + ((size_t) b * PrefillState::GE + (size_t) j) * h_stride;
                    cudaSetDevice(H->dev_);
                    if (!h_used) cudaStreamWaitEvent(H->fast_->copy, S->ev_free[b], 0);
                    cudaMemcpyAsync(hst, st.ram, Ly.blob, cudaMemcpyHostToDevice, H->fast_->copy);
                    cudaMemcpyPeerAsync(gdst + (size_t) j * P.stride, dev_, hst, H->dev_, Ly.blob, H->fast_->copy);
                    cudaSetDevice(dev_);
                    h_used = true;
                    ++S->staged_help;
                    S->staged_ram += 1;
                    continue;
                }
                const uint8_t* src = st.ram;
                if (src == nullptr) {
                    const int gi2 = gidx[(size_t) dk];
                    // every index below this one was copied (its event recorded) or predicted and never routed:
                    // released, so the reader can get to this one however far the prediction's gaps put it
                    if (dq.copied.load() < gi2) dq.copied.store(gi2, std::memory_order_release);
                    if (dq.landed.load(std::memory_order_acquire) <= gi2) {
                        const auto td = std::chrono::steady_clock::now();
                        while (dq.landed.load(std::memory_order_acquire) <= gi2) glmfast::cpu_relax();
                        S->ms_disk += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td).count();
                    }
                    src = S->gpin + (size_t) (gi2 % KL) * S->gstride;
                    ++dk;
                }
                if (st.dev) cudaMemcpyAsync(gdst + (size_t) j * P.stride, src, Ly.blob, cudaMemcpyDeviceToDevice, F->copy);
                else glmtier::h2d(F->tier.get(), il, gdst + (size_t) j * P.stride, src, Ly.blob, F->copy);   // glm-dsa B8.4
                if (st.ram == nullptr) {   // its landing slot is free once this copy ran
                    cudaEventRecord(S->ev_land[gidx[(size_t) dk - 1] % KL], F->copy);
                    dq.copied.store(gidx[(size_t) dk - 1] + 1, std::memory_order_release);
                }
                S->staged_ram += st.ram != nullptr && !st.dev;
                S->staged_vram += st.dev;
                if (S->stages) {   // (the bytes the lane moves: ram and disk cross PCIe, a vram expert is a device copy)
                    if (st.ram == nullptr) S->ct_disk += Ly.blob;
                    else if (st.dev) S->ct_vram += Ly.blob;
                    else S->ct_ram += Ly.blob;
                }
            }
            if (S->stages) S->stage_mark(F->copy);   // the copies are in
            (void) dk0;
            glmd::mmq_zero_gaps(gdst, gr.n, P.stride, Ly.blob, glmd::mmq_group_room(PrefillState::GE, P.stride), F->copy);   // glm-dsa B15.2
            cudaEventRecord(S->ev_ready[b], F->copy);
            cudaStreamWaitEvent(s, S->ev_ready[b], 0);
            if (h_used) {
                cudaSetDevice(H->dev_);
                cudaEventRecord(S->ev_hready[b], H->fast_->copy);
                cudaSetDevice(dev_);
                cudaStreamWaitEvent(s, S->ev_hready[b], 0);
            }
            run_any(gdst, gr.n, P.stride, M.bounds + gr.b_off, S->h_bounds + gr.b_off, gr.r0);
            cudaEventRecord(S->ev_free[b], s);
            S->rows_staged += (uint64_t) gr.nrows;
        }
        if (S->stages) {
            S->ct_staged += (uint64_t) staged.size();
            if (S->sn > (size_t) ev_base) S->sev_layer.emplace_back(ev_base, (int) S->sn);
        }
        dq.copied.store(std::max(dq.copied.load(), seg_end), std::memory_order_release);   // predicted, never routed
        S->staged_disk += dlist.size();
        if (cpu_nrows > 0) cudaEventRecord(S->ev_c1, F->copy);
        if (calc_run) {   // this link's lane ends here (the balance reads it at the next helped layer)
            cudaEventRecord(S->ev_a1, F->copy);
            int na = 0;
            for (const auto& st : staged) na += st.ram != nullptr && !st.dev;
            S->calc_measure = true;
            S->calc_il = il;
            S->calc_T = T;
            S->calc_bytes_a = (double) na * (double) Ly.blob;
        }
        if (S->trace) {
            auto& t = S->tr[(size_t) il];
            t.calc_n = (int) calc_set.size();
            t.calc_rows = calc_nrows;
            t.calc_a = t.calc_b = 0.0;
            cudaEventRecord(t.c1, F->copy);
            t.grp = n_staged_pcie;
            t.ncpu = (int) cpu_set.size();
            t.crows = cpu_nrows;
            t.dl = t.dcpu = 0.0;
        }
        // the next MoE layer's prestage: its copies run once this layer's are done - during the next mixer.  With
        // CPU experts it is queued after their outputs' upload, on the same stream: an upload on a stream of its own
        // waited out the whole prestage (one copy engine a direction), and the combine with it
        if (cpu_nrows == 0) prestage(next_moe(il + 1));
        if (cpu_nrows > 0) {
            namespace kc = maya::kernels::cpu;
            auto tc = std::chrono::steady_clock::now();
            const auto& nf = F->cpu_fmt[(size_t) il];
            constexpr size_t kA = kc::kNativeActBytes, kH = kc::kNativeHBytes;
            constexpr int kGu = 32, kDn = 64;
            const int ncx = (int) cpu_set.size();
            std::vector<int> r_of((size_t) ncx);   // each expert's first row in the CPU segment
            for (int j = 0; j < ncx; ++j) r_of[(size_t) j] = S->h_base[cpu_set[(size_t) j].e] - cpu_r0;
            if (Ly.exl3) {
                x3_th.join();   // (the host's experts, from the plan on)
                if (!x3_ok) {
                    err = "glm prefill: the CPU experts' inputs did not come down";
                    return false;
                }
                tc = x3_t0;
                cudaMemcpyAsync(M.OUTPc, S->out_h, (size_t) cpu_nrows * E * sizeof(float), cudaMemcpyHostToDevice,
                                F->copy);
            } else {
                if (S->c_act.size() < (size_t) cpu_nrows * kA) S->c_act.resize((size_t) cpu_nrows * kA);
                if (S->c_hq.size() < (size_t) cpu_nrows * kH) S->c_hq.resize((size_t) cpu_nrows * kH);
                if (S->c_ff.size() < (size_t) cpu_nrows * nff) S->c_ff.resize((size_t) cpu_nrows * nff);
                if (!glmfast::cuda_ok(cudaStreamSynchronize(S->xs), "glm prompt CPU rows", err)) return false;
                F->cpu_pool->run(cpu_nrows, [&](int r) {
                    kc::native_quant_act(nf, S->x_h + (size_t) S->rt_h[r] * E, S->c_act.data() + (size_t) r * kA);
                });
                // experts with enough rows take the multi-row AVX-512 kernel (a weight row unpacked once for all of them,
                // ~2x ggml's per-pair dots from 8 rows on - kq_avx512.hpp); their activations packed once each
                static const bool kq_on = [] {
                    const char* v = getenv("MAYA_GLM_KQ");
                    return kc::kq_avx512_ok() && (v == nullptr || std::atoi(v) != 0);
                }();
                const auto kq_use = [&](int type, int act_type, int cnt) {
                    return kq_on && kc::kq_type_ok(type) && act_type == 15 /* Q8_K */ && cnt >= (type == 11 ? 8 : 12);
                };
                std::vector<size_t> off_a((size_t) ncx, SIZE_MAX), off_h((size_t) ncx, SIZE_MAX);
                size_t pack_a = 0, pack_h = 0;
                for (int j = 0; j < ncx; ++j) {
                    const int cnt = S->h_counts[cpu_set[(size_t) j].e];
                    if (kq_use(nf.gu_type, nf.gu_act, cnt)) {
                        off_a[(size_t) j] = pack_a;
                        pack_a += (kc::kq_act_bytes(cnt, E) + 63) & ~(size_t) 63;
                    }
                    if (kq_use(nf.d_type, nf.d_act, cnt)) {
                        off_h[(size_t) j] = pack_h;
                        pack_h += (kc::kq_act_bytes(cnt, nff) + 63) & ~(size_t) 63;
                    }
                }
                if (S->c_pack.size() < pack_a + pack_h + 64) S->c_pack.resize(pack_a + pack_h + 64);
                uint8_t* pk = (uint8_t*) (((uintptr_t) S->c_pack.data() + 63) & ~(uintptr_t) 63);
                uint8_t* pk_h = pk + pack_a;
                const auto pack = [&](bool gu) {
                    F->cpu_pool->run(ncx, [&](int j) {
                        const size_t off = gu ? off_a[(size_t) j] : off_h[(size_t) j];
                        if (off == SIZE_MAX) return;
                        const int cnt = S->h_counts[cpu_set[(size_t) j].e], b = r_of[(size_t) j];
                        thread_local std::vector<const void*> a;
                        a.resize((size_t) cnt);
                        for (int t = 0; t < cnt; ++t)
                            a[(size_t) t] = gu ? (const void*) (S->c_act.data() + (size_t) (b + t) * kA)
                                               : (const void*) (S->c_hq.data() + (size_t) (b + t) * kH);
                        kc::kq_pack_act(a.data(), cnt, gu ? E : nff, (gu ? pk : pk_h) + off);
                    });
                };
                if (pack_a > 0) pack(true);
                F->cpu_pool->run(ncx * (nff / kGu), [&](int job) {
                    const int j = job % ncx, r0 = (job / ncx) * kGu, b = r_of[(size_t) j];
                    const int cnt = S->h_counts[cpu_set[(size_t) j].e];
                    const uint8_t* blob = cpu_set[(size_t) j].ram;
                    if (off_a[(size_t) j] != SIZE_MAX) {
                        // gate and up rows [r0, r0 + kGu) for every row of the expert, then the clamped swiglu
                        thread_local std::vector<float> gu_t;
                        thread_local std::vector<float*> go, uo;
                        gu_t.resize((size_t) 2 * cnt * kGu);
                        go.resize((size_t) cnt);
                        uo.resize((size_t) cnt);
                        for (int t = 0; t < cnt; ++t) {
                            go[(size_t) t] = gu_t.data() + (size_t) t * kGu;
                            uo[(size_t) t] = gu_t.data() + (size_t) (cnt + t) * kGu;
                        }
                        const void* pa = pk + off_a[(size_t) j];
                        kc::kq_rows_packed(nf.gu_type, blob + (size_t) r0 * nf.gu_row, nf.gu_row, E, pa, cnt, go.data(), 0,
                                           kGu);
                        kc::kq_rows_packed(nf.gu_type, blob + Ly.gu_bytes + (size_t) r0 * nf.gu_row, nf.gu_row, E, pa,
                                           cnt, uo.data(), 0, kGu);
                        const float lim = g.swiglu_exp;
                        for (int t = 0; t < cnt; ++t) {
                            float* ff = S->c_ff.data() + (size_t) (b + t) * nff + r0;
                            for (int r = 0; r < kGu; ++r) {
                                const float gg = std::fmin(go[(size_t) t][r], lim);
                                const float uu = std::fmin(std::fmax(uo[(size_t) t][r], -lim), lim);
                                ff[r] = (gg / (1.f + std::exp(-gg))) * uu;
                            }
                        }
                        return;
                    }
                    thread_local std::vector<const void*> a;
                    thread_local std::vector<float*> o;
                    a.resize((size_t) cnt);
                    o.resize((size_t) cnt);
                    for (int t = 0; t < cnt; ++t) {
                        a[(size_t) t] = S->c_act.data() + (size_t) (b + t) * kA;
                        o[(size_t) t] = S->c_ff.data() + (size_t) (b + t) * nff;
                    }
                    kc::native_gu_rows_split(nf, blob, blob + Ly.gu_bytes, a.data(), cnt, o.data(), r0, r0 + kGu,
                                             g.swiglu_exp);
                });
                F->cpu_pool->run(cpu_nrows, [&](int r) {
                    kc::native_quant_h(nf, S->c_ff.data() + (size_t) r * nff, S->c_hq.data() + (size_t) r * kH);
                });
                if (pack_h > 0) pack(false);
                // the down rows in two parts: the first part's outputs (about two thirds of the rows) go up on the copy
                // stream while the second part computes
                int j_split = ncx;
                for (int j = 0; j < ncx; ++j)
                    if (r_of[(size_t) j] >= cpu_nrows * 2 / 3) {
                        j_split = j;
                        break;
                    }
                const auto down = [&](int j0, int j1) {
                  const int nj = j1 - j0;
                  if (nj <= 0) return;
                  F->cpu_pool->run(nj * (E / kDn), [&](int job) {
                    const int j = j0 + job % nj, r0 = (job / nj) * kDn, b = r_of[(size_t) j];
                    const int cnt = S->h_counts[cpu_set[(size_t) j].e];
                    thread_local std::vector<const void*> h;
                    thread_local std::vector<float*> o;
                    h.resize((size_t) cnt);
                    o.resize((size_t) cnt);
                    const uint8_t* down = cpu_set[(size_t) j].ram + Ly.down_off;
                    if (off_h[(size_t) j] != SIZE_MAX) {
                        for (int t = 0; t < cnt; ++t) o[(size_t) t] = S->out_h + (size_t) (b + t) * E + r0;
                        kc::kq_rows_packed(nf.d_type, down + (size_t) r0 * nf.d_row, nf.d_row, nff, pk_h + off_h[(size_t) j],
                                           cnt, o.data(), 0, kDn);
                        return;
                    }
                    for (int t = 0; t < cnt; ++t) {
                        h[(size_t) t] = S->c_hq.data() + (size_t) (b + t) * kH;
                        o[(size_t) t] = S->out_h + (size_t) (b + t) * E;
                    }
                    kc::native_down_rows_split(nf, down, h.data(), cnt, o.data(), r0, r0 + kDn);
                  });
                };
                const auto up = [&](int ra, int rb) {
                    if (rb > ra)
                        cudaMemcpyAsync(M.OUTPc + (size_t) ra * E, S->out_h + (size_t) ra * E,
                                        (size_t) (rb - ra) * E * sizeof(float), cudaMemcpyHostToDevice, F->copy);
                };
                const int r_split = j_split < ncx ? r_of[(size_t) j_split] : cpu_nrows;
                down(0, j_split);
                up(0, r_split);
                down(j_split, ncx);
                up(r_split, cpu_nrows);
            }
            cudaEventRecord(S->ev_out, F->copy);
            cudaStreamWaitEvent(s, S->ev_out, 0);   // (the combine reads them; the next layer's x overwrites x after)
            prestage(next_moe(il + 1));
            const auto tend = Ly.exl3 ? x3_t1 : std::chrono::steady_clock::now();   // the host's experts' end
            const double dt = std::chrono::duration<double, std::milli>(tend - tc).count();
            S->cpu_experts += (uint64_t) ncx;
            S->cpu_rows += (uint64_t) cpu_nrows;
            S->ms_cpu += dt;
            if (S->stages) {
                S->ct_cpu_e += (uint64_t) ncx;
                S->ct_cpu_r += (uint64_t) cpu_nrows;
                S->ct_cpu_ms += dt;
            }
            if (S->trace) {
                S->tr[(size_t) il].dcpu = dt;
                S->tr[(size_t) il].dl = std::chrono::duration<double, std::milli>(tend - tp).count();
            }
            if (cpu_nrows >= 64)   // (a layer with a few rows says little about the per-row cost)
                S->row_ms = 0.5 * S->row_ms +
                            0.5 * std::max(0.005, (dt - cpu_base * (double) ncx * F->cpu_c_ms) / (double) cpu_nrows);
            // the balance: when the copy stream's staged copies ended against when the host's experts did, both from
            // the plan's start (prestage copies it still owed and x's way down included)
            if (n_staged_pcie > 0) {
                const double dl = std::chrono::duration<double, std::milli>(tend - tp).count();
                cudaEventSynchronize(S->ev_c1);
                float pc = 0.0f;
                if (cudaEventElapsedTime(&pc, S->ev_c0, S->ev_c1) == cudaSuccess && pc > 1.0f && dl > 1.0)
                    S->kappa = std::min(4.0, std::max(0.25, S->kappa * std::min(1.25, std::max(0.8, std::sqrt(dl / pc)))));
            }
            // the prestage count: the copy stream idle before the plan (the copies landed early) -> as many more as
            // that time moves; every other expert on the CPU and it still done before the copies -> fewer by the
            // difference; else (the plan balanced the two) the same
            // (not the chunk's first MoE layer: its copies had the dense layers before it too)
            if (pre_n > 0 && il != next_moe(l0_)) {
                const double dl = std::chrono::duration<double, std::milli>(tend - tp).count();
                cudaEventSynchronize(S->ev_c1);
                float landed = 0.0f, pc = 0.0f, pt = 0.0f;
                const bool pready_ok = cudaEventQuery(S->ev_pready) == cudaSuccess;
                if (!pready_ok) (void) cudaGetLastError();
                if (pready_ok &&
                    cudaEventElapsedTime(&landed, S->ev_c0, S->ev_pready) == cudaSuccess &&
                    cudaEventElapsedTime(&pc, S->ev_c0, S->ev_c1) == cudaSuccess &&
                    cudaEventElapsedTime(&pt, S->ev_pstart, S->ev_pready) == cudaSuccess) {
                    const double cm = pt / pre_n;   // (the copies ran back to back from ev_pstart)
                    if (S->stages) S->ct_pre_ms += (double) pt;
                    if (cm > 0.2 && cm < 20.0) S->copy_ms = S->copy_ms > 0.0 ? 0.8 * S->copy_ms + 0.2 * cm : cm;
                    const double pm = S->copy_ms > 0.0 ? S->copy_ms : 1.6;
                    double nn = pre_n;
                    if (landed < -3.0f) nn = pre_n + 0.8 * (-landed) / pm;
                    else if (n_staged_pcie == 0 && dl + 5.0 < pc) nn = pre_n - 0.8 * (pc - dl) / pm;
                    double& r = S->pre_rate[Ly.recr ? 0 : 1];
                    r = r > 0.0 ? 0.5 * r + 0.5 * nn / T : nn / T;
                }
            }
        }
        // the other part's sum: its pieces up into the last T rows of OUTPc as each lands (after the CPU rows' upload on
        // this copy stream), added below after the combine
        float* const calc_sum = M.OUTPc + (size_t) (W - T) * E;
        if (calc_run) {
            calc_th.join();
            if (!calc_ok) {
                err = calc_err.empty() ? "glm prefill: the other GPU's share failed" : calc_err;
                return false;
            }
            for (int k = 0; k < PrefillState::kCalcPieces; ++k) {
                const int t0 = T * k / PrefillState::kCalcPieces, t1 = T * (k + 1) / PrefillState::kCalcPieces;
                cudaStreamWaitEvent(F->copy, C->pf_->cev_done[k], 0);
                if (t1 > t0)
                    cudaMemcpyAsync(calc_sum + (size_t) t0 * E, S->cpart_h + (size_t) t0 * E,
                                    (size_t) (t1 - t0) * E * sizeof(float), cudaMemcpyHostToDevice, F->copy);
            }
            cudaEventRecord(S->ev_cpart, F->copy);
        }
        S->mark("moe_staged", s);
        dump_row("pf_shexp-" + std::to_string(il), S->ffn, E);
        flush();
        if (cpu_nrows > 0)
            gb::moe_combine_add(M.OUTPc, cpu_r0, cpu_r0, cpu_r0 + cpu_nrows, M.pos, M.rw, T, K, E, S->ffn, s);
        S->mark("combine", s);
        if (hlp_nrows > 0) {   // the linked helper's weighted sum, read in place from the exchange (hlp_finish)
            H.live = true;
            H.ffn = S->ffn;
            H.mixer = S->mixer;
            H.n = (int64_t) T * E;
            H.nh = (int) hlp_set.size();   // (the chunk line's "cpu" counts: the helper's experts, rows and time)
            H.nrows = hlp_nrows;
            H.slot = slot;
            if (hh < 0) {   // (the whole chunk: now; a half: just before its next layer, the other half's run between)
                if (glmfast::dt_on()) {
                    H.th.join();
                    std::fprintf(stderr, "DT pf %lld/%d l%d lead=%016llx hlp=%016llx\n", (long long) p0, T, il,
                                 dt_hash(S->ffn, H.n, s), dt_hash(F->helper.pf_out_dev(), H.n, s));
                }
                if (!hlp_finish(2)) return false;
            }
        }
        if (calc_run) {
            cudaStreamWaitEvent(s, S->ev_cpart, 0);
            // MAYA_GLM_PREFILL_CALC_CHECK=1 (debug, synchronous): this GPU computes the other part's share as well -
            // its experts staged here, the same x3_run_set, the window added into a sum of its own (the last T rows of
            // OUTP; OUTP is free after the combine) - and compares that with the sum that came back
            static const bool calc_check = getenv("MAYA_GLM_PREFILL_CALC_CHECK") != nullptr;
            if (calc_check) {
                float* const chk = M.OUTP + (size_t) (W - T) * E;
                cudaMemsetAsync(chk, 0, (size_t) T * E * sizeof(float), s);
                X3Lane xc = x3l;
                xc.W = W - T;
                int cwb = 0, cw_lo = 0, cw_hi = 0;
                const auto cflush = [&]() {
                    if (cw_hi > cw_lo) gb::moe_combine_add(M.OUTP, cwb, cw_lo, cw_hi, M.pos, M.rw, T, K, E, chk, s);
                    cw_lo = cw_hi = 0;
                };
                xc.place = [&](int a, int nr) {
                    if (!(cw_hi > cw_lo && a == cw_hi && a + nr <= cwb + xc.W)) {
                        cflush();
                        cwb = a;
                        cw_lo = a;
                    }
                    cw_hi = a + nr;
                    return a - cwb;
                };
                constexpr int GE = PrefillState::GE;
                for (size_t i = 0, k = 0; i < calc_set.size(); i += GE, ++k) {
                    const int gn = (int) std::min<size_t>(GE, calc_set.size() - i);
                    const int off = nb + (int) k * (GE + 1);   // (bounds past the plan's, below the light ones')
                    if (off + GE + 1 > kLightOff) break;
                    int* hb = S->h_bounds + off;
                    hb[0] = 0;
                    for (int j = 0; j < gn; ++j) hb[j + 1] = hb[j] + S->h_counts[calc_set[i + (size_t) j].e];
                    cudaMemcpyAsync(M.bounds + off, hb, (size_t) (gn + 1) * sizeof(int), cudaMemcpyHostToDevice, s);
                    for (int j = 0; j < gn; ++j)
                        cudaMemcpyAsync(S->gbuf + (size_t) j * P.stride, calc_set[i + (size_t) j].ram, Ly.blob,
                                        cudaMemcpyHostToDevice, s);
                    x3_run_set(xc, S->gbuf, gn, P.stride, M.bounds + off, hb, S->h_base[calc_set[i].e]);
                    cudaStreamSynchronize(s);   // (gbuf and the host bounds again for the next group)
                }
                cflush();
                std::vector<float> a((size_t) T * E), b((size_t) T * E);
                cudaStreamSynchronize(s);
                cudaMemcpy(a.data(), chk, a.size() * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(b.data(), calc_sum, b.size() * sizeof(float), cudaMemcpyDeviceToHost);
                double num = 0, den = 0, worst = 0;
                size_t same = 0;
                for (size_t i = 0; i < a.size(); ++i) {
                    const double d = (double) a[i] - b[i];
                    num += d * d;
                    den += (double) a[i] * a[i];
                    worst = std::max(worst, std::fabs(d));
                    same += a[i] == b[i];
                }
                std::fprintf(stderr, "glm prefill calc check CUDA%d layer %d: %zu experts, %d rows on CUDA%d - its sum against "
                                     "this GPU's: rel L2 %.3e, worst |diff| %.3e, %.4f%% of the values identical\n",
                             dev_, il, calc_set.size(), calc_nrows, C->dev_, std::sqrt(num / std::max(1e-30, den)), worst,
                             100.0 * (double) same / (double) std::max<size_t>(1, a.size()));
            }
            const int64_t n = (int64_t) T * E;
            add_f32_kernel<<<(unsigned) std::min<int64_t>(4096, (n + 255) / 256), 256, 0, s>>>(S->ffn, calc_sum, n);
            S->mark("moe_calc", s);
        }
        if (tp_on()) {
            tp_all_reduce_rows(S->ffn, T, s);
            S->mark("tp_ar", s);
        }
        if (S->trace) cudaEventRecord(S->tr[(size_t) il].end, s);
        dump_row("ffn_out-" + std::to_string(il), S->ffn, E);
        if (glmfast::prefill_submit()) glmfast::submit_queued(s);   // (Windows HIP: the experts start now)
        return true;
    };
    for (int il = l0_; il < l1_; ++il) {
        if (pipe && pipe_l[(size_t) il]) {
            for (int h = 0; h < 2; ++h) {   // (half h's helper sum of the layer before, then its layer)
                if (!hlp_finish(h)) return false;
                set_rows(h);
                if (!layer_step(il, h)) {
                    set_rows(-1);
                    return false;
                }
            }
            set_rows(-1);
        } else {
            if (!hlp_finish(0) || !hlp_finish(1) || !layer_step(il, -1)) return false;
        }
    }
    if (!hlp_finish(0) || !hlp_finish(1)) return false;
    if (pipe && S->stages)
        std::fprintf(stderr, "glm prefill: CUDA%d pipeline %d + %d tokens: the helper's halves %.0f ms, this host waited "
                             "%.0f ms on them\n", dev_, TA, TB, pipe_hlp_ms, pipe_wait_ms);
    // the last layer's write half: R = post x ffn + comb . R
    if (!tail_skip) {
        ablate(S->ffn, (int) T, s);   // (--ablate: the part's last FFN write)
        if (!g.mhc()) { if (!glmpf::res_close(pio, S->ffn, err)) return false; } else   // glm-dsa B9.1: plain residual
        gb::hc_update(S->ffn, S->R, S->post, S->comb, nullptr, T, E, s);
        S->mark("hc", s);
    }
    // ---- the NextN block's caches for these positions (the half that carries it): position p reads h_p and the
    //      embedding of the token at p + 1 - an image's row where p + 1 is one of its positions (next_img), as the
    //      trunk read it - so only the cache-writing half of the block runs - eh_proj, the attention norm, kv_a and
    //      the indexer's key/gate - no queries, no attention, no FFN
#if defined(MAYA_USE_HIP)
    const bool run_mtp_cache = mtp_il_ >= 0 && next_ids != nullptr &&
                               (mtp_dec_ || n_parts_ > 1 || multi_mtp_setting() > 0);
#else
    const bool run_mtp_cache = mtp_il_ >= 0 && next_ids != nullptr;
#endif
    if (run_mtp_cache) {
        int Tv = 0;   // rows whose next token is known (all but possibly the prompt's last)
        while (Tv < T && next_ids[Tv] >= 0) ++Tv;
        if (Tv > 0) {
            const auto& Ly = F->L[(size_t) mtp_il_];
            const ggml_type_traits* tt = ggml_get_type_traits((ggml_type) pack_emb_type_);
            if (tt == nullptr || tt->to_float == nullptr || pack_emb_src_ == nullptr) {
                err = "glm prefill: no embedding dequantizer for the draft block";
                return false;
            }
            const size_t row_b = ggml_row_size((ggml_type) pack_emb_type_, E);
            if (!glmfast::cuda_ok(cudaStreamSynchronize(s), "glm prompt mtp embedding", err)) return false;
            for (int t = 0; t < Tv; ++t) {
                if (next_img != nullptr && next_img[t] != nullptr)
                    std::memcpy(S->emb_h + (size_t) t * E, next_img[t], (size_t) E * sizeof(float));
                else
                    tt->to_float(pack_emb_src_ + (size_t) next_ids[t] * row_b, S->emb_h + (size_t) t * E, E);
            }
            // glm-dsa B9.6: the NextN block's caches (latent, k_pe, index keys) from the prompt; the Flash block is the else
            if (g.arch == GlmArch::GlmDsa) {
                if (!glmpf::mtp_fill(pio, glmpf::MtpIo{mtp_il_, Ly.eh, Ly.enorm, Ly.hnorm, Ly.attn_norm,
                                                       w_.at("output_norm.weight"), S->emb_h, Tv}, err))
                    return false;
            } else {
            Carve c{S->uni};
            float* h = c.take<float>((size_t) Tv * E);
            float* emb = c.take<float>((size_t) Tv * E);
            uint16_t* cat16 = c.take<uint16_t>((size_t) Tv * 2 * E);
            float* hid = c.take<float>((size_t) Tv * E);
            float* kv = c.take<float>((size_t) Tv * g.kv_lora);
            float* ik = c.take<float>((size_t) Tv * g.idx_key);
            float* ig = c.take<float>((size_t) Tv * g.idx_key);
            cudaMemcpyAsync(emb, S->emb_h, (size_t) Tv * E * sizeof(float), cudaMemcpyHostToDevice, s);
            gb::head_rows(S->R, w_.at("output_norm.weight"), g.norm_eps, Tv, E, h, s);
            gb::mtp_in_rows(emb, h, Ly.enorm, Ly.hnorm, g.norm_eps, Tv, E, cat16, s);
            hgemm_q(Ly.eh, E, 2 * E, cat16, 2 * E, hid, E, Tv, 0.0f);
            gb::rms_rows(hid, Ly.attn_norm, g.norm_eps, Tv, E, S->x, S->x16, s);
            if (g_.arch == GlmArch::GlmDsa) glmd::f16_guard_rows(S->x, E, 0, 1, E, Tv, S->x16, s);   // glm-dsa B15.1
            hgemm_q(Ly.kv_a, g.kv_lora, E, S->x16, E, kv, g.kv_lora, Tv, 0.0f);
            sgemm_bf16(Ly.idx_k, g.idx_key, E, S->x, E, ik, g.idx_key, Tv, 1.0f);
            sgemm_bf16(Ly.idx_gate, g.idx_key, E, S->x, E, ig, g.idx_key, Tv, 1.0f);
            gb::DsaPrepArgs d;
            d.kv_raw = kv;
            d.kv_norm = Ly.kv_a_norm;
            d.lat = (uint16_t*) (state_ + dsa_lat_[(size_t) mtp_il_]);
            if (kv_ != nullptr && kv_->host[(size_t) mtp_il_] != nullptr) {   // KV streaming: no attention here, no stage
                d.lat = nullptr;
                d.lat_host = (uint16_t*) kv_->host[(size_t) mtp_il_];
                d.lat_slots = (uint16_t*) (state_ + dsa_lat_[(size_t) mtp_il_]);
                d.lat_table = kv_->map[(size_t) mtp_il_].page_table;
                d.lat_page = kv_->page;
            }
            d.lat_q8 = lat_q8_;
            d.kv_lora = g.kv_lora;
            d.ik_raw = ik;
            d.k_norm_w = Ly.k_norm_w;
            d.k_norm_b = Ly.k_norm_b;
            d.ik_cache = state_ + dsa_ik_[(size_t) mtp_il_];
            d.ig_raw = ig;
            d.ig_cache = state_ + dsa_ig_[(size_t) mtp_il_];
            d.idx_key = g.idx_key;
            d.ring = ik_ring_;
            d.eps = g.norm_eps;
            // in pieces the indexer's key / gate ring holds with the open pool before them (a one-GPU chunk is up to
            // 32K positions, the ring ~8K): each piece's rows are pooled before the next one overwrites the ring
            const int kp = g.idx_kpool;
            const int piece = std::max(kp, ik_ring_ - 64);
            for (int t0 = 0; t0 < Tv; t0 += piece) {
                const int tn = std::min(piece, Tv - t0);
                d.kv_raw = kv + (size_t) t0 * g.kv_lora;
                d.ik_raw = ik + (size_t) t0 * g.idx_key;
                d.ig_raw = ig + (size_t) t0 * g.idx_key;
                d.p0 = (int) p0 + t0;
                d.T = tn;
                gb::dsa_prep(d, s);
                const int pool_lo = (int) ((p0 + t0 + kp) / kp - 1), pool_hi = (int) ((p0 + t0 + tn) / kp - 1);
                if (pool_hi >= pool_lo)
                    gb::dsa_pool(state_ + dsa_ik_[(size_t) mtp_il_], state_ + dsa_ig_[(size_t) mtp_il_], Ly.ape,
                                 state_ + dsa_pool_[(size_t) mtp_il_], g.idx_key, kp, pool_lo, pool_hi - pool_lo + 1, s,
                                 ik_ring_);
            }
            }   // glm-dsa B9.6 (end of the glm5-next NextN cache fill)
            S->mark("mtp_cache", s);
        }
    }
    S->collect();
    if (S->trace) {
        cudaStreamSynchronize(s);
        cudaStreamSynchronize(F->copy);
        if (S->calc_measure) calc_balance();   // (the last helped layer's: its sum was added - its events are done)
        const auto el = [](cudaEvent_t a, cudaEvent_t b) {
            float v = 0.0f;
            return cudaEventElapsedTime(&v, a, b) == cudaSuccess ? (double) v : -1.0;
        };
        std::fprintf(stderr, "glm prefill trace CUDA%d, a chunk of %d tokens (ms; plan = the routing known, the lanes "
                             "from there):\n", dev_, T);
        for (int il = l0_; il < l1_; ++il) {
            const auto& t = S->tr[(size_t) il];
            if (!t.on) continue;
            char calc[96] = "";
            if (t.calc_n > 0)
                std::snprintf(calc, sizeof calc, " | other GPU %3d experts %5d rows, lanes end plan+%6.1f / +%6.1f",
                              t.calc_n, t.calc_rows, t.calc_a, t.calc_b);
            std::fprintf(stderr, "  layer %2d: start->plan %6.1f | prestage %3d, %3d left at plan, landed plan%+7.1f | copies "
                                 "%3d end plan+%6.1f | cpu %3d experts %5d rows end plan+%6.1f (compute %6.1f) | layer "
                                 "end plan+%6.1f%s\n",
                         il, el(t.start, t.plan), t.pre_n, t.pre_left, t.pre_n > 0 ? el(t.plan, t.pre) : 0.0, t.grp,
                         el(t.plan, t.c1), t.ncpu, t.crows, t.dl, t.dcpu, el(t.plan, t.end), calc);
        }
    }
    if (S->stages) {
        // the chunk's stage line: where its wall went - the copy lane's ring waits (the group's staging slot still
        // being read), its copies, the gaps inside a layer's groups and the windows between two layers' groups (the
        // mixer and the host's plan: where a lane that is going to idle, idles), with the lane's own span's lead and
        // tail beside it (lead + lane + tail = wall) - and the bytes and experts each lane moved.  The waits below are
        // the chunk's own: the compute stream waited on every group's last copy before reading it, so nothing of the
        // chunk's is still in flight (the last MoE layer prestages no next one).
        if (S->sev_b != nullptr) cudaEventRecord(S->sev_b, s);
        if (!glmfast::cuda_ok(cudaStreamSynchronize(s), "glm prompt stages", err)) return false;
        if (!glmfast::cuda_ok(cudaStreamSynchronize(F->copy), "glm prompt stages", err)) return false;
        const auto el = [](cudaEvent_t a, cudaEvent_t b) {
            float v = 0.0f;
            if (a == nullptr || b == nullptr) return -1.0;
            if (cudaEventElapsedTime(&v, a, b) != cudaSuccess) {
                cudaGetLastError();   // (the query's own: an event with nothing recorded reads -1, and the line says
                return -1.0;          //  so - the chunk's own cudaGetLastError check below must not see it)
            }
            return (double) v;
        };
        const auto at = [&](int i) { return (size_t) i < S->sev.size() ? S->sev[(size_t) i] : nullptr; };
        // the lane's own span is [first group in, last group's copies landed]: before it (lead) the chunk's dense and
        // attention layers run, behind it (tail) the last MoE layer's experts compute and the rest of the chunk does
        double wait = 0, busy = 0, windows = 0, inner = 0, lmax = 0, lmin = 1e30;
        int prev_c = -1, first_a = -1, last_c = -1;
        for (const auto& se : S->sev_layer) {
            const int a = se.first, z = se.second;
            if (first_a < 0) first_a = a;
            if (prev_c >= 0) windows += el(at(prev_c), at(a));   // this layer's plan and mixer, the lane idle
            const double lb = el(at(a), at(z - 1));              // the layer's own occupancy of the lane
            if (lb >= 0.0) {
                lmax = std::max(lmax, lb);
                lmin = std::min(lmin, lb);
            }
            for (int k = a; k + 2 < z; k += 3) {
                wait += el(at(k), at(k + 1));
                busy += el(at(k + 1), at(k + 2));
                if (k + 3 < z) inner += el(at(k + 2), at(k + 3));
            }
            prev_c = z - 1;
            last_c = z - 1;
        }
        const double wall = el(S->sev_a, S->sev_b);
        const double lead = first_a >= 0 ? el(S->sev_a, at(first_a)) : 0.0;
        const double tail = last_c >= 0 ? el(at(last_c), S->sev_b) : wall;
        const double lane = wait + busy + windows + inner;       // == last_c - first_a: lead + lane + tail = wall
        const double hm = hop_on ? el(S->sev_h0, S->sev_h1) : -1.0;   // (the chunk's hand-over; the head has none)
        if (hm >= 0.0) S->ct_hop_in += hm;
        const double gb = 1073741824.0;
        const double moved = (double) (S->ct_ram + S->ct_disk) / gb;
        char line[1024];
        std::snprintf(line, sizeof line,
                      "glm prefill: CUDA%d chunk %d/%d, %d tokens, wall %.0f ms | the copy lane %.0f ms: copies %.0f "
                      "(%.1f GB/s), ring wait %.0f, gaps %.0f, mixer windows %.0f | lead %.0f, tail %.0f | pcie %.2f GB "
                      "(ram %.2f, disk %.2f) + %.2f GB vram | experts: staged %llu, resident %llu (%llu rows), "
                      "prestaged %llu, cpu %llu (%llu rows, %.0f ms) | plan %.0f ms host, disk wait %.0f ms, hop in "
                      "%.0f ms | layer lane %.1f/%.1f ms max/min%s\n",
                      dev_, S->chunk_i, S->chunk_n, T, wall, lane, busy,
                      busy > 1.0 ? moved / (busy / 1000.0) : 0.0, wait, inner, windows, lead, tail, moved,
                      (double) S->ct_ram / gb, (double) S->ct_disk / gb, (double) S->ct_vram / gb,
                      (unsigned long long) S->ct_staged, (unsigned long long) S->ct_res,
                      (unsigned long long) S->ct_res_r, (unsigned long long) S->ct_pre,
                      (unsigned long long) S->ct_cpu_e, (unsigned long long) S->ct_cpu_r, S->ct_cpu_ms, S->ct_plan,
                      S->ct_disk_ms, S->ct_hop_in, lmax, lmin < 1e30 ? lmin : 0.0,
                      S->sev_layer.empty() ? " (no staged groups)" : "");
        std::fprintf(stderr, "%s", line);
        S->pr_wall += std::max(0.0, wall);
        S->pr_hop += S->ct_hop_in;
        S->ct_vram = S->ct_ram = S->ct_disk = S->ct_res = S->ct_res_r = S->ct_staged = S->ct_pre = 0;
        S->ct_cpu_e = S->ct_cpu_r = 0;
        S->ct_plan = S->ct_disk_ms = S->ct_cpu_ms = S->ct_pre_ms = S->ct_hop_in = 0;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("glm prefill: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool Glm5Model::dump_state(const std::string& path) {
    int half = 0;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get(), ++half) {
        cudaSetDevice(m->dev_);
        cudaDeviceSynchronize();
        std::vector<float> buf(m->state_bytes_ / sizeof(float));
        if (cudaMemcpy(buf.data(), m->state_, buf.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess)
            return false;
        const std::string base = path + "." + std::to_string(half);
        FILE* f = std::fopen((base + ".bin").c_str(), "wb");
        if (f == nullptr) return false;
        std::fwrite(buf.data(), sizeof(float), buf.size(), f);
        std::fclose(f);
        FILE* t = std::fopen((base + ".txt").c_str(), "w");
        if (t == nullptr) return false;
        std::fprintf(t, "max_ctx %lld pos %lld\n", (long long) m->max_ctx_, (long long) m->pos_);
        for (int il = m->l0_; il < m->l1_; ++il)
            std::fprintf(t, "%d %lld %lld %lld %lld %lld %lld\n", il, (long long) m->kda_S_[(size_t) il],
                         (long long) m->kda_conv_[(size_t) il], (long long) m->dsa_lat_[(size_t) il],
                         (long long) m->dsa_ik_[(size_t) il], (long long) m->dsa_ig_[(size_t) il],
                         (long long) m->dsa_pool_[(size_t) il]);
        std::fclose(t);
    }
    cudaSetDevice(dev_);
    return true;
}

// ---------------------------------------------------------------- the prompt
int Glm5Model::prefill_chunk_for(int64_t nn) const {   // (prefill's own choice below, prefill_min_chunks 1)
    if (pf_ == nullptr || nn <= 0) return 0;
    int Tmax = pf_->T;
    for (const Glm5Model* m : all_parts()) {
        if (m->pf_ == nullptr) return 0;
        Tmax = std::min(Tmax, m->pf_->T);
    }
    return maya::core::prefill_chunk_len(nn, Tmax, split_next_ != nullptr, prefill_floor(nn, 1));
}

// The fewest chunks a split cuts a call of nn tokens into: the call's own floor (prefill_min_chunks, none under 256
// tokens) or MAYA_GLM_PREFILL_MIN_CHUNKS's (maya/core/prefill_chunks.hpp), whichever is more; one GPU: 1
int64_t Glm5Model::prefill_floor(int64_t nn, int call_min) const {
    static const maya::core::PrefillMinChunks set = [] {
        const maya::core::PrefillMinChunks s =
            maya::core::prefill_min_chunks_parse(getenv("MAYA_GLM_PREFILL_MIN_CHUNKS"));
        if (s.n > 1)
            std::fprintf(stderr, "glm prefill: on a split a prompt-path call is cut into %d chunks at least, none under "
                                 "%d tokens (MAYA_GLM_PREFILL_MIN_CHUNKS), so the parts pipeline it\n", s.n, s.min_tokens);
        return s;
    }();
    if (split_next_ == nullptr) return 1;
    int64_t fl = std::max(maya::core::prefill_floor_chunks(nn, call_min, 256),
                          maya::core::prefill_floor_chunks(nn, set.n, set.min_tokens));
    // Volta resident multi-GPU split: pipeline 2K as 3x~704 and 8K as 4x2048 when MAYA_GLM_PREFILL_MIN_CHUNKS is unset.
    if (set.n <= 1 && g_.mhc() && nn >= 1024 && maya::kernels::glm_v100::is_sm70_device(dev_)) {
        int res_parts = 0;
        for (const Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
            if (m->fast_ == nullptr) continue;
            int nm = 0;
            for (int il = m->l0_; il < m->l1_; ++il)
                if (m->fast_->L[(size_t) il].moe) ++nm;
            if (m->fast_->all_resident || m->fast_->complete ||
                (nm > 0 && m->fast_->pool_slots >= (int64_t) nm * g_.n_expert))
                ++res_parts;
        }
        if (res_parts >= 2) {
            const int want_c = nn <= 2560 ? 3 : 4;
            fl = std::max(fl, maya::core::prefill_floor_chunks(nn, want_c, 512));
        }
    }
    return fl;
}

bool Glm5Model::prefill(const std::vector<int32_t>& tokens, std::string& err, int32_t next_token) {
    err.clear();
    for (const Glm5Model* st = this; st != nullptr; st = st->split_next_.get())
        if (st->tp_on() && !st->tp_p2p_on()) return false;   // host-AR TP: token path reads prompts; P2P TP runs batched prefill
    if (prefill_tokens_dsa(tokens, next_token, err) || !err.empty()) return err.empty();   // glm-dsa B11.1: glm-dsa + NextN off the batched path (glm_dsa_mixer.cu)
    prefill_next_ = next_token;
    if (fast_ == nullptr || tokens.empty()) return false;
    std::vector<Glm5Model*> ms = all_parts();
    for (Glm5Model* m : ms)   // (a tail lent to the vision encoder: the
        if (m->pf_ == nullptr || m->fast_ == nullptr || m->vis_lent_) return false;   // token path, until it is back)
    // a handful of tokens costs less through the token path (the batched path streams every expert they touch).  One
    // GPU: from 8 tokens - an agent session's later turns (13.5K of history + a short user turn, Maya-S24 on a V100,
    // two cooled rounds of three turns): prompt 1,041 / 648 / 521 ms at 32 -> 488 / 405 / 577 at 8 (4: 508 / 397 /
    // 576, 16: 502 / 716 / 540); a split keeps 32
    int64_t min_n = split_next_ == nullptr && n_parts_ <= 1 && !tp_on() ? 8 : 32;
    if (const char* mn = getenv("MAYA_GLM_PREFILL_MIN")) min_n = std::max<int64_t>(1, std::atoll(mn));
    if ((int64_t) tokens.size() < min_n) return false;
    // the chunk for this prompt: no bigger than it needs (rounded up to 64), so it borrows only that much; a prompt
    // longer than the largest chunk is cut into EQUAL chunks (the parts of a split pipeline chunks)
    int Tmax = pf_->T;
    for (Glm5Model* m : ms) Tmax = std::min(Tmax, m->pf_->T);
    const int64_t nn = (int64_t) tokens.size();
    // one GPU has no pipeline to balance: full chunks and the remainder last - every chunk stages nearly every expert,
    // so 8449 tokens as 8192 + 257 cost about one chunk's experts, as two equal 4225s about two (240 -> ~300 tok/s).
    // A split: equal chunks, prefill_floor of them at least (prefill_min_chunks, MAYA_GLM_PREFILL_MIN_CHUNKS)
    const int Trun_max = prefill_force_chunk > 0
                          ? std::min(Tmax, prefill_force_chunk)
                          : maya::core::prefill_chunk_len(nn, Tmax, split_next_ != nullptr,
                                                            prefill_floor(nn, prefill_min_chunks));
    bool ok = true;
    progress_at("the prompt: lending the expert pool's tail");   // (the serve watchdog's stages, issue #40)
    // The layout of the chunk: it must fit the lendable region.  A chunk whose layout does not fit is read again
    // with a smaller one (nothing has been computed yet, so this is safe) - and a chunk that does not fit at 256
    // tokens is the end of the prompt path's memory: the request ends with an error, the engine lives.
    int Trun = Trun_max;
    for (;;) {
        bool laid_out = true;
        for (Glm5Model* m : ms) {
            cudaSetDevice(m->dev_);
            if (!m->prefill_carve(Trun, pos_ + nn)) laid_out = false;
        }
        if (laid_out) break;
        if (Trun <= kMinPrefillChunk) {
            err = "glm prefill: the layout of a chunk of " + std::to_string(Trun) +
                  " tokens does not fit the lendable region";
            ok = false;
            break;
        }
        Trun = std::max(kMinPrefillChunk, Trun / 2);
        std::fprintf(stderr, "glm prefill: CUDA%d the chunk is %d tokens now (its layout did not fit)\n", dev_, Trun);
    }
    if (ok) {
        for (Glm5Model* m : ms) {
            cudaSetDevice(m->dev_);
            if (!m->prefill_lend(err)) { ok = false; break; }
        }
    }
    // MAYA_GLM_STALL_TEST=<s> (a test of the serve watchdog): every batched prompt stops here for s seconds
    static const int stall_test = [] {
        const char* v = getenv("MAYA_GLM_STALL_TEST");
        return v ? std::max(0, std::atoi(v)) : 0;
    }();
    if (ok && stall_test > 0) {
        progress_at("the prompt: MAYA_GLM_STALL_TEST's pause");
        std::this_thread::sleep_for(std::chrono::seconds(stall_test));
    }
    // a DFlash drafter reads only the prompt's last positions (its window): the captures start there
    if (ok && dflash_ready()) {
        const int64_t end = pos_ + (int64_t) tokens.size() + (next_token >= 0 ? 1 : 0);
        for (Glm5Model* m : ms) m->cap_floor_ = end - cap_d_->ctx();
    }
    if (ok) {
        // A failure in the prompt path (an allocation, a launch) is thrown, not fatal: the expert pool's tail is
        // given back below either way, and the reason is the request's error.
        try {
            bool any_tp = false;
            for (Glm5Model* st = this; st != nullptr; st = st->split_next_.get())
                if (st->tp_on()) any_tp = true;
            ok = any_tp ? prefill_run_tp(tokens, err) : prefill_run(tokens, err);
        } catch (const std::exception& e) {
            err = e.what();
            ok = false;
        }
    }
    progress_at("the prompt: returning the expert pool's tail");
    for (Glm5Model* m : ms) {
        m->cap_floor_ = 0;
        std::string return_err;
        if (!m->prefill_return(return_err)) {
            if (ok) err = return_err;
            ok = false;
        }
    }
    cudaSetDevice(dev_);
    return ok;
}

// DUAL-LINK PROMPT setup, once: MAYA_GLM_DUAL_PREFILL=1, two parts that reach each other's memory - peer access
// both ways and the events each part's helper records on its own device.  false: the prompt stages as before.
bool Glm5Model::dual_prefill_ready() {
    static const bool want = getenv("MAYA_GLM_DUAL_PREFILL") != nullptr && std::atoi(getenv("MAYA_GLM_DUAL_PREFILL")) != 0;
    Glm5Model* B = split_next_.get();
    if (!want || B == nullptr || B->split_next_ != nullptr || pf_ == nullptr || B->pf_ == nullptr ||
        pf_->gbuf == nullptr || B->pf_->gbuf == nullptr)
        return false;
    if (dual_pf_state_ != 0) return dual_pf_state_ > 0;
    dual_pf_state_ = -1;
    int ab = 0, ba = 0;
    cudaDeviceCanAccessPeer(&ab, dev_, B->dev_);
    cudaDeviceCanAccessPeer(&ba, B->dev_, dev_);
    if (!ab || !ba) return false;
    for (Glm5Model* m : {this, B}) {
        Glm5Model* o = m == this ? B : this;
        cudaSetDevice(m->dev_);
        const cudaError_t pe = cudaDeviceEnablePeerAccess(o->dev_, 0);
        cudaGetLastError();
        if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) {
            cudaSetDevice(dev_);
            return false;
        }
    }
    // the copies must ARRIVE: a driver can report peer access that a platform does not carry - two Tesla V100s behind
    // a Xeon E5 v4's host bridge (PHB) took the peer copies and delivered 99.6% of the bytes wrong, and the prompt's
    // experts with them (a router fed non-finite values).  A 4 MB pattern each way, compared on the host.
    {
        const size_t nb = (size_t) 4 << 20;
        std::vector<uint8_t> pat(nb), got(nb);
        for (size_t i = 0; i < nb; ++i) pat[i] = (uint8_t) ((i * 2654435761u) >> 13);
        void *da = nullptr, *db = nullptr;
        bool ok = true;
        cudaSetDevice(dev_);
        ok = ok && cudaMalloc(&da, nb) == cudaSuccess;
        cudaSetDevice(B->dev_);
        ok = ok && cudaMalloc(&db, nb) == cudaSuccess;
        for (int dir = 0; dir < 2 && ok; ++dir) {
            void* src = dir == 0 ? da : db;
            void* dst = dir == 0 ? db : da;
            const int sd = dir == 0 ? dev_ : B->dev_, td = dir == 0 ? B->dev_ : dev_;
            cudaSetDevice(sd);
            ok = cudaMemcpy(src, pat.data(), nb, cudaMemcpyHostToDevice) == cudaSuccess &&
                 cudaMemcpyPeer(dst, td, src, sd, nb) == cudaSuccess;
            cudaSetDevice(td);
            ok = ok && cudaMemcpy(got.data(), dst, nb, cudaMemcpyDeviceToHost) == cudaSuccess &&
                 std::memcmp(got.data(), pat.data(), nb) == 0;
        }
        cudaGetLastError();
        if (da != nullptr) {
            cudaSetDevice(dev_);
            cudaFree(da);
        }
        if (db != nullptr) {
            cudaSetDevice(B->dev_);
            cudaFree(db);
        }
        if (!ok) {
            std::fprintf(stderr, "glm prefill: CUDA%d and CUDA%d report peer access but a peer copy came out wrong on "
                                 "this machine - the dual-link prompt stays off\n", dev_, B->dev_);
            cudaSetDevice(dev_);
            return false;
        }
    }
    for (Glm5Model* m : {this, B}) {
        cudaSetDevice(m->dev_);
        // m's events: its own idle mark, and the ready marks of the copies the OTHER part makes for it (other's device)
        if (cudaEventCreateWithFlags(&m->pf_->ev_hidle, cudaEventDisableTiming) != cudaSuccess) {
            cudaSetDevice(dev_);
            return false;
        }
    }
    for (Glm5Model* m : {this, B}) {
        Glm5Model* o = m == this ? B : this;
        cudaSetDevice(o->dev_);
        for (int b = 0; b < PrefillState::NG; ++b)
            if (cudaEventCreateWithFlags(&m->pf_->ev_hready[b], cudaEventDisableTiming) != cudaSuccess) {
                cudaSetDevice(dev_);
                return false;
            }
        m->pf_->help_dev = o->dev_;
    }
    cudaSetDevice(dev_);
    dual_pf_state_ = 1;
    std::fprintf(stderr, "glm prefill: dual-link prompt on - a half's staged experts come through both GPUs' PCIe links "
                         "(every second one via the waiting GPU and NVLink)\n");
    return true;
}

// THE WAITING PART COMPUTES setup, once: MAYA_GLM_PREFILL_CALC=1, two parts with the prompt path (with peer access the
// dual-link prompt is the one, MAYA_GLM_DUAL_PREFILL): each part's events on its own GPU and its pinned portable
// buffers for chunks of its T (the routes - mapped, a kernel writes them -, the other part's sum, the other part's
// plan; x_h, the CPU lane's, made portable).  MAYA_GLM_PREFILL_CALC_SHARE=<0..0.9> fixes the share (no balance).
// false: the prompt stages as before.
bool Glm5Model::calc_prefill_ready() {
    static const bool want = getenv("MAYA_GLM_PREFILL_CALC") != nullptr && std::atoi(getenv("MAYA_GLM_PREFILL_CALC")) != 0;
    Glm5Model* B = split_next_.get();
    if (!want || B == nullptr || B->split_next_ != nullptr || pf_ == nullptr || B->pf_ == nullptr || !pf_->has_moe ||
        !B->pf_->has_moe)
        return false;
    if (calc_pf_state_ != 0) return calc_pf_state_ > 0;
    calc_pf_state_ = -1;
    const char* share_env = getenv("MAYA_GLM_PREFILL_CALC_SHARE");
    bool ok = true;
    for (Glm5Model* m : {this, B}) {
        PrefillState* S = m->pf_;
        const size_t T = (size_t) S->T, E = (size_t) g_.n_embd, K = (size_t) g_.n_exp_used;
        cudaSetDevice(m->dev_);
        cudaDeviceGetAttribute(&S->sms, cudaDevAttrMultiProcessorCount, m->dev_);
        const auto ev = [&](cudaEvent_t& e, unsigned flags) {
            if (ok && cudaEventCreateWithFlags(&e, flags) != cudaSuccess) {
                e = nullptr;
                ok = false;
            }
        };
        ev(S->ev_xh, cudaEventDisableTiming);
        ev(S->ev_cpart, cudaEventDisableTiming);
        ev(S->ev_ca0, 0);   // (timed: the balance)
        ev(S->ev_a1, 0);
        ev(S->cev_plan, cudaEventDisableTiming);
        ev(S->cev_t0, 0);
        ev(S->ev_turn, cudaEventDisableTiming);
        for (int b = 0; b < PrefillState::NG; ++b) {
            ev(S->cev_ready[b], cudaEventDisableTiming);
            ev(S->cev_free[b], cudaEventDisableTiming);
        }
        for (auto& e : S->cev_done) ev(e, 0);
        ok = ok &&
             cudaHostAlloc((void**) &S->cid_h, T * K * sizeof(int), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
             cudaHostAlloc((void**) &S->crw_h, T * K * sizeof(float), cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
             cudaHostAlloc((void**) &S->cpart_h, T * E * sizeof(float), cudaHostAllocPortable) == cudaSuccess &&
             cudaHostAlloc((void**) &S->cplan_h, 8192 * sizeof(int), cudaHostAllocPortable) == cudaSuccess;
        if (!ok) break;
        S->c_n = T;
        if (S->x_h != nullptr) {   // (allocated before: not portable - prefill_half allocates it again, portable)
            cudaFreeHost(S->x_h);
            S->x_h = nullptr;
            S->x_h_n = 0;
        }
        if (share_env != nullptr) {
            S->calc_share = std::min(0.9, std::max(0.0, std::atof(share_env)));
            S->calc_fixed = true;
        }
    }
    cudaSetDevice(dev_);
    if (!ok) {
        cudaGetLastError();
        std::fprintf(stderr, "glm prefill: the waiting GPU's share (MAYA_GLM_PREFILL_CALC) stays off: its events or pinned "
                             "buffers did not allocate\n");
        return false;
    }
    calc_pf_state_ = 1;
    std::fprintf(stderr, "glm prefill: the waiting GPU computes a share of the working one's staged experts - their weights "
                         "over its own PCIe link, x and the routes there and the weighted sum back over the host (share %s; "
                         "%.0f MB more pinned a part)\n",
                 share_env != nullptr ? share_env : "learned, from 0.5",
                 ((double) pf_->T * (double) g_.n_embd * 4.0 + (double) pf_->T * g_.n_exp_used * 8.0) / 1048576.0);
    return true;
}

bool Glm5Model::prefill_run(const std::vector<int32_t>& tokens, std::string& err) {
    const Glm5Geometry& g = g_;
    const int64_t n = (int64_t) tokens.size();
    if (pos_ + n > max_ctx_) {
        err = "glm prefill: the prompt (" + std::to_string(pos_ + n) + " positions) exceeds the context (" +
              std::to_string(max_ctx_) + ")";
        return false;
    }
    const ggml_type_traits* tt = ggml_get_type_traits((ggml_type) pack_emb_type_);
    if (tt == nullptr || tt->to_float == nullptr || pack_emb_src_ == nullptr) {
        err = "glm prefill: no embedding dequantizer";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int E = g.n_embd;
    const size_t row_b = ggml_row_size((ggml_type) pack_emb_type_, E);
    int Tc = pf_->T_bound;
    for (Glm5Model* m = split_next_.get(); m != nullptr; m = m->split_next_.get()) Tc = std::min(Tc, m->pf_->T_bound);
    const int64_t pos_start = pos_;
    const int nc = (int) ((n + Tc - 1) / Tc);
    const auto chunk_len = [&](int c) { return (int) std::min<int64_t>(Tc, n - (int64_t) c * Tc); };
    // the token after every position of chunk c (the draft block's caches read it): the prompt's own next token,
    // the caller's for the last position (-1: unknown - that position is filled by the first draft of the decode);
    // img: the image row standing for that token where it is an <|image|> (empty without images)
    const auto next_of = [&](int c, std::vector<int32_t>& out, std::vector<const float*>& img) {
        const int T = chunk_len(c);
        out.resize((size_t) T);
        img.clear();
        if (!img_pos_.empty()) img.assign((size_t) T, nullptr);
        for (int t = 0; t < T; ++t) {
            const int64_t j = (int64_t) c * Tc + t + 1;
            out[(size_t) t] = j < n ? tokens[(size_t) j] : prefill_next_;
            if (!img.empty() && j < n) img[(size_t) t] = image_row(pos_start + j);
        }
    };
    // chunk c's embedding rows into this half's R (host-dequantized from the shard mapping)
    bool emb_ev_used[2] = {false, false};
    const auto embed = [&](int c) -> bool {
        PrefillState* S = pf_;
        const int T = chunk_len(c);
        const int64_t i = (int64_t) c * Tc;
        const int sl = c & 1;
        if (g_.arch != GlmArch::GlmDsa && S->ev_emb[sl] != nullptr && S->x16 != nullptr) {
            if (emb_ev_used[sl]) {
                if (!glmfast::cuda_ok(cudaEventSynchronize(S->ev_emb[sl]), "glm prompt embedding", err)) return false;
            }
            uint16_t* dst_bf16 = reinterpret_cast<uint16_t*>(S->emb_h) + (size_t) sl * (size_t) Tc * (size_t) E;
            const auto fill_range = [&](int t_lo, int t_hi) {
                std::vector<float> tmp((size_t) E);
                for (int t = t_lo; t < t_hi; ++t) {
                    const float* img = image_row(pos_start + i + t);
                    const float* rowp = img;
                    if (rowp == nullptr) {
                        tt->to_float(pack_emb_src_ + (size_t) tokens[(size_t) (i + t)] * row_b, tmp.data(), E);
                        rowp = tmp.data();
                    }
                    uint16_t* out = dst_bf16 + (size_t) t * (size_t) E;
                    for (int e = 0; e < E; ++e) {
                        uint32_t u = 0;
                        std::memcpy(&u, rowp + e, 4);
                        u += 0x7fffu + ((u >> 16) & 1u);
                        out[e] = (uint16_t) (u >> 16);
                    }
                }
            };
            if (T >= 512) {
                constexpr int kThr = 4;
                std::thread th[kThr - 1];
                for (int w = 0; w < kThr - 1; ++w) {
                    const int a = T * w / kThr, b = T * (w + 1) / kThr;
                    th[w] = std::thread(fill_range, a, b);
                }
                fill_range(T * (kThr - 1) / kThr, T);
                for (int w = 0; w < kThr - 1; ++w) th[w].join();
            } else {
                fill_range(0, T);
            }
            cudaMemcpyAsync(S->x16, dst_bf16, (size_t) T * (size_t) E * sizeof(uint16_t), cudaMemcpyHostToDevice, fast_->cs);
            cudaEventRecord(S->ev_emb[sl], fast_->cs);
            emb_ev_used[sl] = true;
            gb::bf16_to_f32(S->x16, S->x, (int64_t) T * (int64_t) E, fast_->cs);
            if (g_.mhc()) gb::embed_rows(S->x, S->R, T, E, fast_->cs);
            else cudaMemcpyAsync(S->R, S->x, (size_t) T * (size_t) E * sizeof(float), cudaMemcpyDeviceToDevice, fast_->cs);
            return true;
        }
        if (!glmfast::cuda_ok(cudaStreamSynchronize(fast_->cs), "glm prompt embedding", err)) return false;
        for (int t = 0; t < T; ++t) {
            tt->to_float(pack_emb_src_ + (size_t) tokens[(size_t) (i + t)] * row_b, S->emb_h + (size_t) t * E, E);
            if (const float* img = image_row(pos_start + i + t))   // an image's row in place of its <|image|> token
                std::memcpy(S->emb_h + (size_t) t * E, img, (size_t) E * sizeof(float));
        }
        // the embedding lands in x (free until the first layer's gates write it) and fans out to the 4 streams
        cudaMemcpyAsync(S->x, S->emb_h, (size_t) T * E * sizeof(float), cudaMemcpyHostToDevice, fast_->cs);
        if (g_.mhc()) gb::embed_rows(S->x, S->R, T, E, fast_->cs); else cudaMemcpyAsync(S->R, S->x, (size_t) T * E * sizeof(float), cudaMemcpyDeviceToDevice, fast_->cs);   // glm-dsa B9.1: plain residual
        return true;
    };
    std::vector<Glm5Model*> parts;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) parts.push_back(m);
    const int np = (int) parts.size();
    const bool pipelined = np > 1 && nc > 1 && getenv("MAYA_GLM_PREFILL_SERIAL") == nullptr;
    for (Glm5Model* m : parts) {   // (the stage lines' per-prompt sums: the parts accumulate them chunk by chunk)
        m->pf_->pr_wall = 0;
        m->pf_->pr_hop = 0;
    }
    bool cancelled = false;
    // DUAL-LINK PROMPT (MAYA_GLM_DUAL_PREFILL=1; see PrefillState::help): only here, where one half runs while the
    // other waits - in the pipeline both GPUs' links are busy with their own chunks
    Glm5Model* const other = split_next_.get();
    const bool dual = !pipelined && np == 2 && dual_prefill_ready();
    // THE WAITING PART COMPUTES (MAYA_GLM_PREFILL_CALC=1; see PrefillState::calc): there, too, only one half after
    // the other - and not with the dual-link prompt
    const bool calc = !pipelined && np == 2 && !dual && calc_prefill_ready();
    const std::shared_ptr<void> help_reset(nullptr, [&](void*) {   // every way out of here: no helper set
        for (Glm5Model* m : parts) {
            m->pf_->help = nullptr;
            m->pf_->calc = nullptr;
        }
    });
    if (dual) {
        pf_->help = other;
        other->pf_->help = this;
    }
    if (calc) {
        pf_->calc = other;
        other->pf_->calc = this;
    }
    // a half's start with the waiting part computing: every part's copy, KV and x streams wait for what its compute
    // stream holds - the waiting part's copies never land in a carve its own half still uses, and a part's own half
    // never starts its copies while its share of the other half still reads that carve
    // (and the half's part, when its share overwrote its carve: the one buffer its prompt path reads before writing -
    // the MMQ row ids prefill_lend set up - again)
    const auto turn = [&](Glm5Model* owner) {
        if (!calc) return;
        for (Glm5Model* m : parts) {
            PrefillState* S = m->pf_;
            cudaSetDevice(m->dev_);
            if (m == owner && S->cb_used) {
                mmq::iota(S->iota, (int64_t) S->T_bound * g.n_exp_used + mmq::IDS_PAD, m->fast_->cs);
                S->cb_used = false;
            }
            cudaEventRecord(S->ev_turn, m->fast_->cs);
            cudaStreamWaitEvent(m->fast_->copy, S->ev_turn, 0);
            if (S->kv_ss != nullptr) cudaStreamWaitEvent(S->kv_ss, S->ev_turn, 0);
            if (S->xs != nullptr) cudaStreamWaitEvent(S->xs, S->ev_turn, 0);
        }
        cudaSetDevice(owner->dev_);
    };
    // the helper's gbuf is free once its own half (all its queued work) has run: its copy stream waits for that
    const auto help_idle = [&](Glm5Model* owner) {
        if (!dual) return;
        Glm5Model* H = owner->pf_->help;
        cudaSetDevice(H->dev_);
        cudaEventRecord(H->pf_->ev_hidle, H->fast_->cs);
        cudaStreamWaitEvent(H->fast_->copy, H->pf_->ev_hidle, 0);
        cudaSetDevice(owner->dev_);
    };
    // MAYA_GLM_PREFILL_GAPS (prefill_gap): the other requests' decode at a chunk boundary of this read, every part
    // idle - not with the dual-link prompt (a part's helper works in the other part's memory) nor with the waiting
    // part computing a share (MAYA_GLM_PREFILL_CALC: its buffers and turns span the halves)
    const bool gaps = np > 1 && !dual && !calc && prefill_gap && prefill_gap_wanted;
    uint64_t gaps_run = 0;
    double gaps_ms = 0.0;
    // one gap: 0 go on, else the read ends (e: "cancelled" for 1)
    const auto run_gap = [&](std::string& e) -> int {
        const auto g0 = std::chrono::steady_clock::now();
        const int r = prefill_gap();
        cudaSetDevice(dev_);
        ++gaps_run;
        gaps_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - g0).count();
        if (r == 1) e = "cancelled";
        else if (r != 0) e = "glm prefill: the decode between the prompt's chunks failed";
        return r;
    };
    if (!pipelined) {
        // one half after the other, chunk by chunk
        for (int c = 0; c < nc; ++c) {
            const int T = chunk_len(c);
            const int64_t p0 = pos_start + (int64_t) c * Tc;
            cudaSetDevice(dev_);
            if (!embed(c)) return false;
            if (!prefill_stream_early(p0, T, c, false, err)) return false;   // glm-dsa B9.9: the later parts pre-stage now
            std::vector<int32_t> nx0;
            std::vector<const float*> im0;
            if (mtp_il_ >= 0) next_of(c, nx0, im0);   // a single device carries the draft block itself
            help_idle(this);
            turn(this);
            pf_->chunk_i = c + 1;
            pf_->chunk_n = nc;
            if (!prefill_half(p0, T, err, nx0.empty() ? nullptr : nx0.data(), im0.empty() ? nullptr : im0.data()))
                return false;
            Glm5Model* prev = this;
            for (Glm5Model* m = split_next_.get(); m != nullptr; m = m->split_next_.get()) {
                PrefillState* SP = prev->pf_;
                const size_t hop = (size_t) T * pf_hop_floats(g_) * sizeof(float);   // (GLM-5.3: a quarter of Flash's)
                // (gaps: between two parts' halves of the chunk - the earlier part done, the later one not begun)
                if (gaps && prefill_gap_wanted()) {
                    cudaSetDevice(prev->dev_);
                    if (!glmfast::cuda_ok(cudaStreamSynchronize(prev->fast_->cs), "glm prompt gap", err)) return false;
                    const int r = run_gap(err);
                    if (r == 1) {
                        cancelled = true;
                        break;
                    }
                    if (r != 0) return false;
                }
                cudaSetDevice(prev->dev_);
                cudaMemcpyAsync(SP->hop_h, SP->R, hop, cudaMemcpyDeviceToHost, prev->fast_->cs);
                cudaEventRecord(SP->ev_hop, prev->fast_->cs);
                cudaSetDevice(m->dev_);
                cudaStreamWaitEvent(m->fast_->cs, SP->ev_hop, 0);
                if (m->pf_->stages && m->pf_->sev_h0 != nullptr) cudaEventRecord(m->pf_->sev_h0, m->fast_->cs);
                m->pf_->sev_hop = m->pf_->stages;   // (m->prefill_half below reads it: this chunk came over the hop)
                cudaMemcpyAsync(m->pf_->R, SP->hop_h, hop, cudaMemcpyHostToDevice, m->fast_->cs);
                if (m->pf_->stages && m->pf_->sev_h1 != nullptr) cudaEventRecord(m->pf_->sev_h1, m->fast_->cs);
                m->pos_ = p0;
                std::vector<int32_t> nx;
                std::vector<const float*> im;
                if (m->mtp_il_ >= 0) next_of(c, nx, im);
                help_idle(m);
                turn(m);
                m->pf_->chunk_i = c + 1;
                m->pf_->chunk_n = nc;
                if (!m->prefill_half(p0, T, err, nx.empty() ? nullptr : nx.data(), im.empty() ? nullptr : im.data()))
                    return false;
                prev = m;
            }
            if (cancelled) break;
            pos_ = p0 + T;
            for (Glm5Model* m = split_next_.get(); m != nullptr; m = m->split_next_.get()) m->pos_ = pos_;
            ++pf_->chunks;
            if (prefill_progress && c + 1 < nc && !prefill_progress(pos_ - pos_start, n)) {
                cancelled = true;
                break;
            }
        }
    } else {
        // THE PIPELINE: part k reads chunk c while part k - 1 reads chunk c + 1 - the residual rows cross each
        // boundary through the earlier part's two pinned host slots (slot c & 1 is free again once the next part has
        // copied chunk c - 2 in).  This thread runs the first part, one thread each the later ones.
        std::mutex mu;
        std::condition_variable cv;
        // produced[k]: chunks part k has put in its slots; consumed[k]: chunks part k + 1 has copied out of them
        std::vector<int> produced((size_t) np, 0), consumed((size_t) np, 0);
        // gaps: the chunks each part has read and the boundaries released (maya/core/prefill_gaps.hpp)
        maya::core::PipelineGaps G(np, nc);
        bool stop = false;
        std::string stage_err;
        const size_t slot = (size_t) Tc * 4 * E;
        const auto fail = [&](std::string e) {
            std::lock_guard<std::mutex> lk(mu);
            if (stage_err.empty()) stage_err = std::move(e);
            stop = true;
            cv.notify_all();
        };
        static const bool hop_bf16_env = [] {
            const char* v = getenv("MAYA_GLM_HOP_BF16");
            return v != nullptr && std::atoi(v) != 0;
        }();
        bool hop_bf16 = hop_bf16_env && g_.arch != GlmArch::GlmDsa;
        const int64_t max_hop_el = (int64_t) Tc * (int64_t) pf_hop_floats(g_);
        for (int k = 0; k < np && hop_bf16; ++k)
            if (parts[(size_t) k]->pf_->w16 == nullptr || max_hop_el > parts[(size_t) k]->pf_->w16_elems)
                hop_bf16 = false;
        const int64_t l0_kda_need = (int64_t) 4 * (int64_t) g_.d_inner() * (int64_t) E +
                                    (int64_t) (2 * g_.kda_head_dim + g_.n_head) * (int64_t) E +
                                    2 * (int64_t) Tc * (int64_t) (2 * g_.kda_head_dim + g_.n_head) +
                                    2 * (int64_t) g_.d_inner() * (int64_t) g_.kda_head_dim;
        const bool async_hop0 = hop_bf16 && !gaps && parts[0]->fast_->copy != nullptr &&
                                parts[0]->pf_->ev_hop != nullptr &&
                                parts[0]->pf_->ev_hop_done[0] != nullptr &&
                                parts[0]->pf_->ev_hop_done[1] != nullptr &&
                                parts[0]->l0_ == 0 && parts[0]->l1_ > 0 && parts[0]->g_.is_recr(0) &&
                                (l0_kda_need + max_hop_el <= parts[0]->pf_->w16_elems);
        // part k has read chunk c: its rows into its slot for part k + 1
        const auto hand_on = [&](int k, int c, int T) -> bool {
            Glm5Model* m = parts[(size_t) k];
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return consumed[(size_t) k] >= c - 1 || stop; });
                if (stop) return false;
            }
            const int hf = (int) pf_hop_floats(m->g_);
            if (k == 0 && async_hop0) {
                if (m->pf_->hop_tail_ev != nullptr) {
                    cudaStreamWaitEvent(m->fast_->cs, m->pf_->hop_tail_ev, 0);
                    m->pf_->hop_tail_ev = nullptr;
                }
                uint16_t* w16_tail = m->pf_->w16 + (m->pf_->w16_elems - max_hop_el);
                f32_to_bf16_rows(m->pf_->R, hf, w16_tail, T, hf, m->fast_->cs);
                cudaEventRecord(m->pf_->ev_hop, m->fast_->cs);
                cudaStreamWaitEvent(m->fast_->copy, m->pf_->ev_hop, 0);
                cudaMemcpyAsync(m->pf_->hop_h + (size_t) (c & 1) * slot, w16_tail,
                                (size_t) T * (size_t) hf * sizeof(uint16_t), cudaMemcpyDeviceToHost, m->fast_->copy);
                cudaEventRecord(m->pf_->ev_hop_done[c & 1], m->fast_->copy);
                m->pf_->hop_tail_ev = m->pf_->ev_hop_done[c & 1];
                {
                    std::lock_guard<std::mutex> lk(mu);
                    produced[(size_t) k] = c + 1;
                }
                cv.notify_all();
                return true;
            }
            if (hop_bf16) {
                f32_to_bf16_rows(m->pf_->R, hf, m->pf_->w16, T, hf, m->fast_->cs);
                cudaMemcpyAsync(m->pf_->hop_h + (size_t) (c & 1) * slot, m->pf_->w16,
                                (size_t) T * (size_t) hf * sizeof(uint16_t), cudaMemcpyDeviceToHost, m->fast_->cs);
            } else {
                cudaMemcpyAsync(m->pf_->hop_h + (size_t) (c & 1) * slot, m->pf_->R,
                                (size_t) T * (size_t) hf * sizeof(float), cudaMemcpyDeviceToHost, m->fast_->cs);
            }
            std::string e;
            if (!glmfast::cuda_ok(cudaStreamSynchronize(m->fast_->cs), "glm prompt hop out", e)) {
                fail(e);
                return false;
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                produced[(size_t) k] = c + 1;
            }
            cv.notify_all();
            return true;
        };
        if (!prefill_stream_early(pos_start, chunk_len(0), 0, true, err)) return false;   // glm-dsa B9.9: before their threads
        std::vector<std::thread> later;
        for (int k = 1; k < np; ++k)
            later.emplace_back([&, k] {
                Glm5Model* m = parts[(size_t) k];
                const Glm5Model* up = parts[(size_t) k - 1];
                cudaSetDevice(m->dev_);
                for (int c = 0; c < nc; ++c) {
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&] { return (produced[(size_t) k - 1] > c && (!gaps || G.may_start(k, c))) || stop; });
                        if (stop) return;
                    }
                    const int T = chunk_len(c);
                    const int64_t p0 = pos_start + (int64_t) c * Tc;
                    if (k == 1 && async_hop0) {
                        std::string ewait;
                        if (!glmfast::cuda_ok(cudaEventSynchronize(up->pf_->ev_hop_done[c & 1]), "glm prompt async hop wait", ewait)) {
                            fail(ewait);
                            return;
                        }
                    }
                    if (m->pf_->stages && m->pf_->sev_h0 != nullptr) cudaEventRecord(m->pf_->sev_h0, m->fast_->cs);
                    m->pf_->sev_hop = m->pf_->stages;   // (this chunk arrived over the hop: the line below reads it)
                    const size_t hf = pf_hop_floats(m->g_);
                    if (hop_bf16) {
                        cudaMemcpyAsync(m->pf_->w16, up->pf_->hop_h + (size_t) (c & 1) * slot,
                                        (size_t) T * hf * sizeof(uint16_t), cudaMemcpyHostToDevice, m->fast_->cs);
                        gb::bf16_to_f32(m->pf_->w16, m->pf_->R, (int64_t) T * (int64_t) hf, m->fast_->cs);
                    } else {
                        cudaMemcpyAsync(m->pf_->R, up->pf_->hop_h + (size_t) (c & 1) * slot,
                                        (size_t) T * hf * sizeof(float), cudaMemcpyHostToDevice, m->fast_->cs);
                    }
                    if (m->pf_->stages && m->pf_->sev_h1 != nullptr) cudaEventRecord(m->pf_->sev_h1, m->fast_->cs);
                    std::string e2;
                    if (!glmfast::cuda_ok(cudaStreamSynchronize(m->fast_->cs), "glm prompt hop in", e2)) {
                        fail(e2);
                        return;
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        consumed[(size_t) k - 1] = c + 1;
                    }
                    cv.notify_all();
                    m->pos_ = p0;
                    std::vector<int32_t> nx;
                    std::vector<const float*> im;
                    if (m->mtp_il_ >= 0) next_of(c, nx, im);
                    m->pf_->chunk_i = c + 1;
                    m->pf_->chunk_n = nc;
                    if (!m->prefill_half(p0, T, e2, nx.empty() ? nullptr : nx.data(), im.empty() ? nullptr : im.data())) {
                        fail(e2.empty() ? "glm prefill: part " + std::to_string(k) + " failed" : e2);
                        return;
                    }
                    // (gaps: a part has read its chunk once its stream is synchronized - the hop out does it here)
                    const auto read_done = [&] {
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            G.finished[(size_t) k] = c + 1;
                        }
                        cv.notify_all();
                    };
                    if (k + 1 < np) {
                        if (!hand_on(k, c, T)) return;
                        read_done();
                        continue;
                    }
                    if (!glmfast::cuda_ok(cudaStreamSynchronize(m->fast_->cs), "glm prompt pipeline", e2)) {
                        fail(e2);
                        return;
                    }
                    if (prefill_progress && c + 1 < nc &&
                        !prefill_progress(std::min<int64_t>(n, (int64_t) (c + 1) * Tc), n)) {
                        fail("cancelled");
                        return;
                    }
                    read_done();
                }
            });
        cudaSetDevice(dev_);
        for (int c = 0; c < nc; ++c) {
            {
                std::lock_guard<std::mutex> lk(mu);
                if (stop) break;
            }
            const int T = chunk_len(c);
            const int64_t p0 = pos_start + (int64_t) c * Tc;
            if (!embed(c)) { fail(err); break; }
            std::string e1;
            pf_->chunk_i = c + 1;
            pf_->chunk_n = nc;
            if (!prefill_half(p0, T, e1)) {
                fail(e1.empty() ? "glm prefill: the head half failed" : e1);
                break;
            }
            if (!hand_on(0, c, T)) break;
            ++pf_->chunks;
            // gaps: boundary c - once every later part has read its chunk before it, the other requests decode, then
            // the parts go on (part 1 with chunk c, this thread with c + 1)
            if (gaps && c + 1 < nc) {
                if (prefill_gap_wanted()) {
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&] { return G.all_idle(c) || stop; });
                        if (stop) break;
                    }
                    std::string e0;
                    if (run_gap(e0) != 0) {
                        fail(e0);
                        break;
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(mu);
                    G.released = c;
                }
                cv.notify_all();
            }
        }
        for (auto& t : later) t.join();
        if (stop) {
            if (stage_err == "cancelled") {
                cancelled = true;
            } else {
                err = stage_err;
                return false;
            }
        }
        pos_ = pos_start + n;
        for (Glm5Model* m : parts) m->pos_ = pos_;
    }
    if (cancelled) {
        err = "cancelled";
        return false;
    }
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
        cudaSetDevice(m->dev_);
        if (!glmfast::cuda_ok(cudaStreamSynchronize(m->fast_->cs), "glm prefill compute", err) ||
            !glmfast::cuda_ok(cudaStreamSynchronize(m->fast_->copy), "glm prefill copies", err)) {
            cudaSetDevice(dev_);
            return false;
        }
    }
    // glm-dsa B15.2: an MMQ product moe_mmq.cu refused (an expert stride that is not whole blocks) is a failed launch
    if (gb::launch_errors() > 0 || maya::kernels::glmf::launch_errors() > 0 || mmq::launch_errors() > 0) {
        err = "glm prefill: " +
              std::to_string(gb::launch_errors() + maya::kernels::glmf::launch_errors() + mmq::launch_errors()) +
              " kernel launch(es) failed (see stderr)";
        return false;
    }
    cudaSetDevice(dev_);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    pf_->ms += ms;
    for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) m->pf_->tokens += n;
    if (pf_->stages && n > 0 && nc > 0) {
        // the prompt's own line (the chunk lines above are the detail; this is the one a report carries): what its
        // chunks walled per part and what the hand-overs between them cost
        std::string per_part;
        for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
            if (!per_part.empty()) per_part += ", ";
            per_part += "CUDA" + std::to_string(m->dev_) + " " +
                        std::to_string((long long) std::llround(m->pf_->pr_wall)) + " ms";
            if (m->pf_->pr_hop > 0.5)
                per_part += " (hop in " + std::to_string((long long) std::llround(m->pf_->pr_hop)) + " ms)";
        }
        std::fprintf(stderr, "glm prefill: %lld tokens in %.1f ms (%.2f ms/token, %.0f tok/s), %d chunk%s of %d "
                             "tokens | %s\n",
                     (long long) n, ms, ms / (double) n, 1000.0 * (double) n / ms, nc, nc == 1 ? "" : "s", Tc,
                     per_part.c_str());
    }
    static const bool verbose = getenv("MAYA_GLM_PREFILL_VERBOSE") != nullptr;
    if (verbose) {
        uint64_t sr = 0, sv = 0, sd = 0, rr = 0, rs = 0, ce = 0, cr = 0, pi = 0, ph = 0, pr = 0;
        double plan = 0, mc = 0;
        for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
            sr += m->pf_->staged_ram;
            sv += m->pf_->staged_vram;
            ce += m->pf_->cpu_experts;
            cr += m->pf_->cpu_rows;
            mc += m->pf_->ms_cpu;
            sd += m->pf_->staged_disk;
            rr += m->pf_->rows_resident;
            rs += m->pf_->rows_staged;
            plan += m->pf_->ms_plan;
            pi += m->pf_->pre_issued;
            ph += m->pf_->pre_hit;
            pr += m->pf_->pre_rows;
        }
        std::fprintf(stderr, "glm prefill: %lld tokens in %.1f ms (%.2f ms/token, %.0f tok/s) | staged experts: %llu vram, %llu "
                             "ram, %llu disk, %llu on the CPU (%llu rows, %.0f ms; split kappa %.2f, %.3f ms a row), %llu prestaged "
                             "(%llu routed, %llu rows) | rows resident %.1f%% | plan %.1f ms (cumulative)\n",
                     (long long) n, ms, ms / (double) n, 1000.0 * (double) n / ms, (unsigned long long) sv,
                     (unsigned long long) sr, (unsigned long long) sd, (unsigned long long) ce, (unsigned long long) cr, mc, pf_->kappa,
                     pf_->row_ms, (unsigned long long) pi, (unsigned long long) ph, (unsigned long long) pr,
                     100.0 * (double) rr / (double) std::max<uint64_t>(1, rr + rs), plan);
        if (calc_pf_state_ > 0) {   // (MAYA_GLM_PREFILL_CALC: the RAM-tier experts the waiting GPU computed)
            std::string sh;
            uint64_t xe = 0, xr = 0;
            for (Glm5Model* m = this; m != nullptr; m = m->split_next_.get()) {
                xe += m->pf_->calc_experts;
                xr += m->pf_->calc_rows;
                char b[64];
                std::snprintf(b, sizeof b, "%sCUDA%d's layers %.2f", sh.empty() ? "" : ", ", m->dev_, m->pf_->calc_share);
                sh += b;
            }
            std::fprintf(stderr, "glm prefill: the waiting GPU computed %llu staged experts (%llu rows) | share now: %s "
                                 "(cumulative)\n", (unsigned long long) xe, (unsigned long long) xr, sh.c_str());
        }
    }
    if (gaps_run > 0)
        std::fprintf(stderr, "glm prefill: %lld tokens in %.1f ms with %llu decode gaps (%.1f ms of them, %.0f%%)\n",
                     (long long) n, ms, (unsigned long long) gaps_run, gaps_ms, 100.0 * gaps_ms / std::max(1.0, ms));
    return true;
}

bool Glm5Model::prefill_run_tp(const std::vector<int32_t>& tokens, std::string& err) {
    const Glm5Geometry& g = g_;
    const int64_t n = (int64_t) tokens.size();
    if (pos_ + n > max_ctx_) {
        err = "glm prefill: the prompt (" + std::to_string(pos_ + n) + " positions) exceeds the context (" +
              std::to_string(max_ctx_) + ")";
        return false;
    }
    const ggml_type_traits* tt = ggml_get_type_traits((ggml_type) pack_emb_type_);
    if (tt == nullptr || tt->to_float == nullptr || pack_emb_src_ == nullptr) {
        err = "glm prefill: no embedding dequantizer";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int E = g.n_embd;
    const size_t row_b = ggml_row_size((ggml_type) pack_emb_type_, E);
    std::vector<Glm5Model*> stages;
    for (Glm5Model* s = this; s != nullptr; s = s->split_next_.get()) stages.push_back(s);
    const int n_stages = (int) stages.size();
    std::vector<Glm5Model*> M = all_parts();
    int tmax = pf_->T_bound;
    for (Glm5Model* m : M) tmax = std::min(tmax, m->pf_->T_bound);
    const int Tc = maya::core::prefill_chunk_len(n, tmax, n_stages > 1, prefill_floor(n, 1));
    const int64_t pos_start = pos_;
    const int nc = (int) maya::core::prefill_chunk_count(n, Tc);
    for (Glm5Model* m : M) {
        m->pf_->pr_wall = 0;
        m->pf_->pr_hop = 0;
    }
    bool cancelled = false;
    const bool tp_pipe = n_stages > 1 && nc > 1 && getenv("MAYA_GLM_PREFILL_SERIAL") == nullptr;
    const size_t tp_slot = (size_t) Tc * 4 * (size_t) E;
    if (tp_pipe) {
        std::mutex mu;
        std::condition_variable cv;
        std::vector<int> produced((size_t) n_stages, 0), consumed((size_t) n_stages, 0);
        bool stop = false;
        std::string stage_err;
        const auto fail = [&](std::string e) {
            std::lock_guard<std::mutex> lk(mu);
            if (stage_err.empty()) stage_err = std::move(e);
            stop = true;
            cv.notify_all();
        };
        auto run_stage_loop = [&](int si) {
            Glm5Model* st = stages[(size_t) si];
            Glm5Model* prev_st = si > 0 ? stages[(size_t) (si - 1)] : nullptr;
            std::vector<Glm5Model*> SM{st};
            for (auto& peer : st->tp_peers_) SM.push_back(peer.get());
            const int sm_n = (int) SM.size();
            for (int c = 0; c < nc; ++c) {
                const int T = (int) std::min<int64_t>(Tc, n - (int64_t) c * Tc);
                const int64_t p0 = pos_start + (int64_t) c * Tc;
                const size_t emb_bytes = (size_t) T * (size_t) E * sizeof(float);
                const size_t hop_bytes = (size_t) T * pf_hop_floats(g) * sizeof(float);
                if (si == 0) {
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (stop) return;
                    }
                    for (int t = 0; t < T; ++t) {
                        tt->to_float(pack_emb_src_ + (size_t) tokens[(size_t) ((int64_t) c * Tc + t)] * row_b,
                                     pf_->emb_h + (size_t) t * E, E);
                        if (const float* img = image_row(p0 + t))
                            std::memcpy(pf_->emb_h + (size_t) t * E, img, (size_t) E * sizeof(float));
                    }
                    for (auto& peer : tp_peers_) std::memcpy(peer->pf_->emb_h, pf_->emb_h, emb_bytes);
                } else {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&] { return produced[(size_t) si - 1] > c || stop; });
                    if (stop) return;
                }
                std::vector<std::string> errs((size_t) sm_n);
                std::vector<char> ok_m((size_t) sm_n, 1);
                if (si > 0) {
                    // Copy chunk c activations from prev stage double-buffered hop_h, then release slot immediately.
                    st->tp_run_parallel([&](int i) {
                        Glm5Model* m = SM[(size_t) i];
                        cudaSetDevice(m->dev_);
                        cudaMemcpyAsync(m->pf_->R, prev_st->pf_->hop_h + (size_t) (c & 1) * tp_slot, hop_bytes,
                                        cudaMemcpyHostToDevice, m->fast_->cs);
                        if (!glmfast::cuda_ok(cudaStreamSynchronize(m->fast_->cs), "glm tp prefill hop in", errs[(size_t) i]))
                            ok_m[(size_t) i] = 0;
                    });
                    for (int i = 0; i < sm_n; ++i) {
                        if (!ok_m[(size_t) i]) {
                            fail("glm tp prefill: stage " + std::to_string(si) + " member " + std::to_string(i) + ": " + errs[(size_t) i]);
                            return;
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        consumed[(size_t) si - 1] = c + 1;
                    }
                    cv.notify_all();
                }
                // Wait for downstream slot availability BEFORE overwriting hop_h slot (c & 1).
                if (si + 1 < n_stages) {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&] { return consumed[(size_t) si] >= c - 1 || stop; });
                    if (stop) return;
                }
                st->tp_run_parallel([&](int i) {
                    Glm5Model* m = SM[(size_t) i];
                    cudaSetDevice(m->dev_);
                    if (si == 0) {
                        cudaMemcpyAsync(m->pf_->x, m->pf_->emb_h, emb_bytes, cudaMemcpyHostToDevice, m->fast_->cs);
                        if (m->g_.mhc()) gb::embed_rows(m->pf_->x, m->pf_->R, T, E, m->fast_->cs);
                        else cudaMemcpyAsync(m->pf_->R, m->pf_->x, emb_bytes, cudaMemcpyDeviceToDevice, m->fast_->cs);
                    }
                    m->pos_ = p0;
                    m->pf_->chunk_i = c + 1;
                    m->pf_->chunk_n = nc;
                    if (!m->prefill_half(p0, T, errs[(size_t) i], nullptr, nullptr)) {
                        ok_m[(size_t) i] = 0;
                        return;
                    }
                    if (si + 1 < n_stages && i == 0) {
                        cudaMemcpyAsync(m->pf_->hop_h + (size_t) (c & 1) * tp_slot, m->pf_->R, hop_bytes,
                                        cudaMemcpyDeviceToHost, m->fast_->cs);
                    }
                    if (!glmfast::cuda_ok(cudaStreamSynchronize(m->fast_->cs), "glm tp prefill compute", errs[(size_t) i]) ||
                        !glmfast::cuda_ok(cudaStreamSynchronize(m->fast_->copy), "glm tp prefill copies", errs[(size_t) i])) {
                        ok_m[(size_t) i] = 0;
                    }
                });
                for (int i = 0; i < sm_n; ++i) {
                    if (!ok_m[(size_t) i]) {
                        fail("glm tp prefill: stage " + std::to_string(si) + " member " + std::to_string(i) + ": " + errs[(size_t) i]);
                        return;
                    }
                }
                if (si + 1 < n_stages) {
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        produced[(size_t) si] = c + 1;
                    }
                    cv.notify_all();
                } else {
                    if (prefill_progress && c + 1 < nc &&
                        !prefill_progress(std::min<int64_t>(n, (int64_t) (c + 1) * Tc), n)) {
                        fail("cancelled");
                        return;
                    }
                }
            }
        };
        std::vector<std::thread> later;
        for (int si = 1; si < n_stages; ++si) later.emplace_back(run_stage_loop, si);
        run_stage_loop(0);
        for (auto& th : later) th.join();
        if (pf_->hop_tail_ev != nullptr) {
            cudaSetDevice(dev_);
            cudaStreamWaitEvent(fast_->cs, pf_->hop_tail_ev, 0);
            pf_->hop_tail_ev = nullptr;
        }
        if (!stage_err.empty()) {
            if (stage_err == "cancelled") {
                cancelled = true;
            } else {
                err = stage_err;
                cudaSetDevice(dev_);
                return false;
            }
        } else {
            pos_ = pos_start + n;
            for (Glm5Model* m : M) m->pos_ = pos_;
            pf_->chunks += nc;
        }
    } else
    for (int c = 0; c < nc; ++c) {
        const int T = (int) std::min<int64_t>(Tc, n - (int64_t) c * Tc);
        const int64_t p0 = pos_start + (int64_t) c * Tc;
        for (int t = 0; t < T; ++t) {
            tt->to_float(pack_emb_src_ + (size_t) tokens[(size_t) ((int64_t) c * Tc + t)] * row_b,
                         pf_->emb_h + (size_t) t * E, E);
            if (const float* img = image_row(p0 + t))
                std::memcpy(pf_->emb_h + (size_t) t * E, img, (size_t) E * sizeof(float));
        }
        const size_t emb_bytes = (size_t) T * (size_t) E * sizeof(float);
        const size_t hop_bytes = (size_t) T * pf_hop_floats(g) * sizeof(float);
        for (auto& peer : tp_peers_) std::memcpy(peer->pf_->emb_h, pf_->emb_h, emb_bytes);

        for (int si = 0; si < n_stages; ++si) {
            Glm5Model* st = stages[(size_t) si];
            Glm5Model* prev_st = si > 0 ? stages[(size_t) (si - 1)] : nullptr;
            std::vector<Glm5Model*> SM{st};
            for (auto& peer : st->tp_peers_) SM.push_back(peer.get());
            const int sm_n = (int) SM.size();
            std::vector<std::string> errs((size_t) sm_n);
            std::vector<char> ok_m((size_t) sm_n, 1);
            st->tp_run_parallel([&](int i) {
                Glm5Model* m = SM[(size_t) i];
                cudaSetDevice(m->dev_);
                if (si == 0) {
                    cudaMemcpyAsync(m->pf_->x, m->pf_->emb_h, emb_bytes, cudaMemcpyHostToDevice, m->fast_->cs);
                    if (m->g_.mhc()) gb::embed_rows(m->pf_->x, m->pf_->R, T, E, m->fast_->cs);
                    else cudaMemcpyAsync(m->pf_->R, m->pf_->x, emb_bytes, cudaMemcpyDeviceToDevice, m->fast_->cs);
                } else {
                    cudaMemcpyAsync(m->pf_->R, prev_st->pf_->hop_h, hop_bytes, cudaMemcpyHostToDevice, m->fast_->cs);
                }
                m->pos_ = p0;
                m->pf_->chunk_i = c + 1;
                m->pf_->chunk_n = nc;
                if (!m->prefill_half(p0, T, errs[(size_t) i], nullptr, nullptr)) {
                    ok_m[(size_t) i] = 0;
                    return;
                }
                if (si + 1 < n_stages && i == 0) {
                    cudaMemcpyAsync(m->pf_->hop_h, m->pf_->R, hop_bytes, cudaMemcpyDeviceToHost, m->fast_->cs);
                }
                if (!glmfast::cuda_ok(cudaStreamSynchronize(m->fast_->cs), "glm tp prefill compute", errs[(size_t) i]) ||
                    !glmfast::cuda_ok(cudaStreamSynchronize(m->fast_->copy), "glm tp prefill copies", errs[(size_t) i])) {
                    ok_m[(size_t) i] = 0;
                }
            });
            for (int i = 0; i < sm_n; ++i) {
                if (!ok_m[(size_t) i]) {
                    err = "glm tp prefill: stage " + std::to_string(si) + " member " + std::to_string(i) + ": " +
                          errs[(size_t) i];
                    cudaSetDevice(dev_);
                    return false;
                }
            }
        }
        pos_ = p0 + T;
        for (Glm5Model* m : M) m->pos_ = pos_;
        ++pf_->chunks;
        if (prefill_progress && c + 1 < nc && !prefill_progress(pos_ - pos_start, n)) {
            cancelled = true;
            break;
        }
    }
    if (cancelled) {
        err = "cancelled";
        return false;
    }
    if (gb::launch_errors() > 0 || maya::kernels::glmf::launch_errors() > 0 || mmq::launch_errors() > 0) {
        err = "glm tp prefill: " +
              std::to_string(gb::launch_errors() + maya::kernels::glmf::launch_errors() + mmq::launch_errors()) +
              " kernel launch(es) failed (see stderr)";
        return false;
    }
    cudaSetDevice(dev_);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    pf_->ms += ms;
    for (Glm5Model* m : M) m->pf_->tokens += n;
    if (pf_->stages && n > 0 && nc > 0) {
        std::fprintf(stderr, "glm prefill: %lld tokens in %.1f ms (%.2f ms/token, %.0f tok/s), %d chunk%s of %d "
                             "tokens | TP=%d x PP=%d\n",
                     (long long) n, ms, ms / (double) n, 1000.0 * (double) n / ms, nc, nc == 1 ? "" : "s", Tc,
                     (int) (1 + tp_peers_.size()), n_stages);
    }
    return true;
}

}  // namespace maya::core
