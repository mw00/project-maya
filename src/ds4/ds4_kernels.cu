// src/ds4/ds4_kernels.cu - DeepSeek-V4.1's device kernels (see ds4_kernels.cuh).  No fast math here: the rotary
// angles, the softmaxes and the roundings follow the reference's F32 arithmetic.  A window's token is blockIdx.y.
#include "ds4_kernels.cuh"
#include "ds4_ar_plan.hpp"
#include "ds4_cpu_prefill_state.hpp"
#include "ds4_index_tc_policy.hpp"
#include "ds4_peer_cuda_compat.cuh"  // (the HIP names the peer all-reduce uses, on CUDA)
#include "ds4_pdl.cuh"
#if defined(MAYA_DS4_HAS_SM120A) && !defined(MAYA_USE_HIP)
#include "ds4_sm120a.cuh"
#endif
#include "ds4_numerics.cuh"
#include "ds4_q6k.cuh"
#include "ds4_pool.hpp"

#include <cuda_fp16.h>
#if !defined(MAYA_USE_HIP)
#include <cuda.h>   // (cuStreamWaitValue32's types: the function itself from the driver at run time, ar_wait_fn)
#endif
#if !defined(MAYA_USE_HIP)
#include <mma.h>   // (sparse_attn_v7_kernel: Volta / Turing's FP16 tensor cores)
#endif

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <cstring>
#include <cctype>
#include <vector>
#include <chrono>
#include <memory>
#include <thread>
#include <mutex>
#include <deque>
#include <condition_variable>
#if !defined(_WIN32)   // (the host all-reduce's rows on a NUMA node)
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace maya::ds4 {

// ---------------------------------------------------------------- MAYA_DS4_GRAPHS: the launch journal
// (ds4_pdl.cuh tells the story; this is the hooks' storage - the entries and journals the model reads are declared
// there, next to the hooks.  These are the limits a journal holds, past which the capture disarms rather than feed a
// graph it cannot verify)
namespace graphs {

constexpr size_t kMaxEntries = 8192;      // a window's launches, with room (a T=1 window: ~1,300)
constexpr size_t kMaxArena = 8 << 20;     // a window's parameter bytes, with room (a T=1 window: ~300 KB)

bool note(void (*kernel)(), dim3 grid, dim3 block, size_t smem, int n, const unsigned short* sizes,
          void* const* vals) {
    Journal* j = (Journal*) t_journal;
    if (j == nullptr || j->bad) return t_mode == Mode::kFill;   // nothing around to journal: a fill still suppresses
    size_t bytes = 0;
    for (int i = 0; i < n; ++i) bytes += sizes[i];
    if (n > kMaxArgs || j->e.size() >= kMaxEntries || j->a.size() + bytes > kMaxArena) {
        j->bad = true;
        return t_mode == Mode::kFill;
    }
    Entry en;
    en.k = kernel;
    en.grid = grid;
    en.block = block;
    en.smem = smem;
    en.n = n;
    en.dyn = t_dyn;
    en.at = (uint32_t) j->a.size();
    const size_t a0 = j->a.size();
    j->a.resize(a0 + bytes);
    size_t off = a0;
    for (int i = 0; i < n; ++i) {
        if (vals[i] != nullptr) std::memcpy(j->a.data() + off, vals[i], sizes[i]);
        else std::memset(j->a.data() + off, 0, sizes[i]);
        en.sz[i] = sizes[i];
        off += sizes[i];
    }
    j->e.push_back(en);
    // a capture journals and lets the launch through into the stream capture; a fill suppresses it (the graph
    // replays it)
    return t_mode == Mode::kFill;
}

}  // namespace graphs

// (glm_fast's moe_win_group - shared GLM kernels, no launch site of ds4's own - reaches the graphs' journal through
//  this weak hook; a null without ds4's kernels, and the GLM engines launch as they always did.  The eager path
//  launches through here too, cudaLaunchKernel with the same bytes - the same launch, whichever engine)
namespace {
// (glm_fast's moe_win_group - shared GLM kernels, no launch site of ds4's own - reaches the graphs' journal through
// the weak launch-hook variable glm_fast.cu declares; a null without ds4's kernels, and the GLM engines launch as
// they always did.  The eager path launches through it too, cudaLaunchKernel with the same bytes - the same launch,
// whichever engine)
void glmf_hook(const void* kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t s, const void* arg, int bytes) {
    void (*k)() = nullptr;
    std::memcpy(&k, &kernel, sizeof k);
    void* vp[1] = {const_cast<void*>(arg)};
    const unsigned short sz[1] = {(unsigned short) bytes};
    if (!graphs::note(k, grid, block, smem, 1, sz, vp))
        (void) cudaLaunchKernel(reinterpret_cast<const void*>(k), grid, block, (void**) vp, smem, s);
}
}  // namespace
// (glm_fast.cu holds the launch-hook pointer and offers this setter; point it at our journaling launch before any
//  moe_win_group runs.  A namespace-scope initializer, not a weak variable: MSVC has no weak symbols, and this TU is
//  linked whole (ds4_model.cu references its symbols), so the initializer runs before main)
extern "C" void glmf_install_launch_hook(void (*h)(const void*, dim3, dim3, size_t, cudaStream_t, const void*, int));
namespace {
struct Glmf_Hook_Install {
    Glmf_Hook_Install() { glmf_install_launch_hook(&glmf_hook); }
} glmf_hook_install_;
#if !defined(MAYA_USE_HIP)
void exl3_hook(const void* kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t s, int n,
               const unsigned short* sizes, void* const* vals) {
    void (*k)() = nullptr;
    std::memcpy(&k, &kernel, sizeof k);
    if (!graphs::note(k, grid, block, smem, n, sizes, vals))
        (void) cudaLaunchKernel(reinterpret_cast<const void*>(k), grid, block, const_cast<void**>(vals), smem, s);
}
#endif
}  // namespace
#if !defined(MAYA_USE_HIP)
extern "C" void exl3_install_launch_hook(void (*h)(const void*, dim3, dim3, size_t, cudaStream_t, int,
                                                   const unsigned short*, void* const*));
namespace {
struct Exl3_Hook_Install {
    Exl3_Hook_Install() {
        const char* g = std::getenv("MAYA_DS4_GRAPHS");
        if (g != nullptr && std::atoi(g) != 0) exl3_install_launch_hook(&exl3_hook);
    }
} exl3_hook_install_;
}  // namespace
#endif

namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float bf16f(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }

__device__ __forceinline__ uint16_t f2bf16(float f) {   // round to nearest even (the values here are exact anyway)
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) return (uint16_t) (u >> 16);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

#if defined(MAYA_USE_HIP) && defined(__gfx906__)
template<int Mask> __device__ __forceinline__ float ds4_lane_swizzle(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), Mask));
}
template<int Ctrl> __device__ __forceinline__ float ds4_lane_dpp(float v) {
    return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), Ctrl, 0xf, 0xf, false));
}
#endif

__device__ __forceinline__ float warp_sum(float v) {
#if defined(MAYA_USE_HIP) && defined(__gfx906__)
    v += ds4_lane_swizzle<0x401f>(v);
    v += ds4_lane_swizzle<0x201f>(v);
    v += ds4_lane_swizzle<0x101f>(v);
    v += ds4_lane_dpp<0x4e>(v);
    v += ds4_lane_dpp<0xb1>(v);
    return v;
#else
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
#endif
}
__device__ __forceinline__ float warp_max(float v) {
#if defined(MAYA_USE_HIP) && defined(__gfx906__)
    v = fmaxf(v, ds4_lane_swizzle<0x401f>(v));
    v = fmaxf(v, ds4_lane_swizzle<0x201f>(v));
    v = fmaxf(v, ds4_lane_swizzle<0x101f>(v));
    v = fmaxf(v, ds4_lane_dpp<0x4e>(v));
    v = fmaxf(v, ds4_lane_dpp<0xb1>(v));
    return v;
#else
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
#endif
}

// block-wide sum for blockDim.x <= 1024 (a multiple of 32); every thread gets the result
__device__ float block_sum(float v) {
    __shared__ float red[32];
    __shared__ float total;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) red[w] = v;
    __syncthreads();
    if (w == 0) {
        float t = lane < (int) (blockDim.x >> 5) ? red[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) total = t;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

// 2^ceil(log2(x)) for a positive normal x (the reference's fast_round_scale)
__device__ __forceinline__ float pow2_ceil(float x) {
    const uint32_t b = __float_as_uint(x);
    const int e = (int) ((b >> 23) & 0xffu) - 127 + ((b & 0x7fffffu) != 0u ? 1 : 0);
    return __uint_as_float((uint32_t) (e + 127) << 23);
}

// a load of memory another device or the host writes, never from a stale cache line (CUDA's __ldcv; HIP: volatile
// 32-bit loads)
template <class T>
__device__ __forceinline__ T ld_fresh(const T* p) {
#if defined(MAYA_USE_HIP)
    T v;
    const volatile uint32_t* s = (const volatile uint32_t*) p;
    uint32_t* d = (uint32_t*) &v;
#pragma unroll
    for (int i = 0; i < (int) (sizeof(T) / 4); ++i) d[i] = s[i];
    return v;
#else
    return __ldcv(p);
#endif
}
// (a byte: HIP's volatile load of it)
__device__ __forceinline__ unsigned char ld_fresh_byte(const unsigned char* p) {
#if defined(MAYA_USE_HIP)
    return *(const volatile unsigned char*) p;
#else
    return __ldcv(p);
#endif
}

// ld_fresh in one 16- or 8-byte load a lane (HIP: a volatile vector load - the same cache bypass as ld_fresh's 32-bit
// loads, which cut a lane's float4 into four reads over PCIe)
#if defined(MAYA_USE_HIP)
typedef unsigned int u32x4_v __attribute__((ext_vector_type(4)));
typedef unsigned int u32x2_v __attribute__((ext_vector_type(2)));
#endif
__device__ __forceinline__ float4 ld_fresh_v(const float4* p) {
#if defined(MAYA_USE_HIP)
    const u32x4_v v = *(const volatile u32x4_v*) p;
    return make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w));
#else
    return __ldcv(p);
#endif
}
__device__ __forceinline__ uint2 ld_fresh_v(const uint2* p) {
#if defined(MAYA_USE_HIP)
    const u32x2_v v = *(const volatile u32x2_v*) p;
    return make_uint2(v.x, v.y);
#else
    return __ldcv(p);
#endif
}

__device__ __forceinline__ float fp8_rt(float v) { return e4m3_round(v); }   // E4M3, nearest even (input clamped)

__device__ __forceinline__ float e2m1_rt(float v) {   // E2M1 magnitudes 0 .5 1 1.5 2 3 4 6, nearest, ties to even
    const float a = fabsf(v);
    float r;
    if (a <= 0.25f) r = 0.0f;
    else if (a < 0.75f) r = 0.5f;
    else if (a <= 1.25f) r = 1.0f;
    else if (a < 1.75f) r = 1.5f;
    else if (a <= 2.5f) r = 2.0f;
    else if (a < 3.5f) r = 3.0f;
    else if (a <= 5.0f) r = 4.0f;
    else r = 6.0f;
    return copysignf(r, v);
}

// ---------------------------------------------------------------- the caches' packed rows (kv_row_bytes)
// the E2M1 code of a value e2m1_rt returned (bit 3 the sign, -0 kept; magnitudes 0 .5 1 1.5 2 3 4 6 as 0 .. 7)
__device__ __forceinline__ uint32_t e2m1_code(float q) {
    const float a = fabsf(q);
    const uint32_t m = a <= 1.5f ? (uint32_t) (a * 2.0f) : a <= 2.0f ? 4u : a <= 3.0f ? 5u : a <= 4.0f ? 6u : 7u;
    return m | ((__float_as_uint(q) >> 31) << 3);
}
// the E4M3 code of v / 2^k for a v whose quotient is an E4M3 value (|v / 2^k| <= 448, at most 4 significant bits, a
// multiple of 2^-9; v 0 or a normal F32): integer arithmetic, exact, -0 kept
__device__ __forceinline__ uint32_t e4m3_code(float v, int k = 0) {
    const uint32_t b = __float_as_uint(v), sg = (b >> 24) & 0x80u, a = b & 0x7fffffffu;
    if (a == 0u) return sg;
    const int e = (int) (a >> 23) - 127 - k;   // the quotient's binade
    if (e >= -6) return sg | ((uint32_t) (e + 7) << 3) | ((a >> 20) & 7u);
    return sg | (((a & 0x7fffffu) | 0x800000u) >> (14 - e));   // a subnormal: m 2^-9
}
// an E2M1 code's value times 2^-14, by the conversion of an FP16 (the code's sign, exponent and mantissa bit are an
// FP16's at bits 15 and 11..9: exact, subnormals too) - the readers' decode: (value 2^-14) (scale 2^14) is value * scale
// exactly, both products exact
__device__ __forceinline__ float e2m1_val14(uint32_t c) {
    return __half2float(__ushort_as_half((unsigned short) (((c & 8u) << 12) | ((c & 7u) << 9))));
}
// a UE8M0 scale byte's value (the byte the F32 exponent: 2^(b - 127); 0 -> 0, an unwritten row's)
__device__ __forceinline__ float ue8m0_val(uint32_t b) { return __uint_as_float(b << 23); }

// ---------------------------------------------------------------- embed
__global__ void embed_kernel(const uint16_t* __restrict__ rows, float* __restrict__ h, int dim, int hc) {
    pdl_wait();
    pdl_trigger();
    const int e = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (e >= dim) return;
    const float v = bf16f(rows[(size_t) t * dim + e]);
    for (int s = 0; s < hc; ++s) h[((size_t) t * hc + s) * dim + e] = v;
}

__global__ void embed_indexed_kernel(const uint16_t* __restrict__ uniq_rows, const int* __restrict__ tok_map,
                                     float* __restrict__ h, int dim, int hc) {
    pdl_wait();
    pdl_trigger();
    const int e = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (e >= dim) return;
    const int u = tok_map[t];
    const float v = bf16f(__ldg(uniq_rows + (size_t) u * dim + e));
    for (int s = 0; s < hc; ++s) h[((size_t) t * hc + s) * dim + e] = v;
}

__device__ __forceinline__ void ds4_ld_f32x8(const float* __restrict__ p, float4& lo, float4& hi) {
#if !defined(MAYA_USE_HIP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
                 : "=f"(lo.x), "=f"(lo.y), "=f"(lo.z), "=f"(lo.w),
                   "=f"(hi.x), "=f"(hi.y), "=f"(hi.z), "=f"(hi.w)
                 : "l"(p));
#else
    lo = *reinterpret_cast<const float4*>(p);
    hi = *reinterpret_cast<const float4*>(p + 4);
#endif
}

__device__ __forceinline__ void ds4_st_f16x8(uint16_t* __restrict__ dst, const float4& lo, const float4& hi) {
    uint4 pack;
    const __half2 h0 = __float22half2_rn(make_float2(lo.x, lo.y));
    const __half2 h1 = __float22half2_rn(make_float2(lo.z, lo.w));
    const __half2 h2 = __float22half2_rn(make_float2(hi.x, hi.y));
    const __half2 h3 = __float22half2_rn(make_float2(hi.z, hi.w));
    std::memcpy(&pack.x, &h0, 4);
    std::memcpy(&pack.y, &h1, 4);
    std::memcpy(&pack.z, &h2, 4);
    std::memcpy(&pack.w, &h3, 4);
    *reinterpret_cast<uint4*>(dst) = pack;
}

// ---------------------------------------------------------------- finish
constexpr int kFinMax = 32;   // values a thread holds: len <= 32 * 256

// one vector of a finish: v its values, pos its rope position, d its BF16 row (or null), vi its index (its packed
// row's, its int8 row's).  kPack: the rounded rows packed to f.pdst (f.quant's cache format) instead of written to x
// or f.dst
template <bool kPack>
__device__ __forceinline__ void finish_vec(float* v, int len, const Finish& f, int pos, uint16_t* d, long long vi) {
    float r[kFinMax];
    const int nj = (len + kThreads - 1) / kThreads;
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < kFinMax; ++j) {
        if (j >= nj) break;
        const int e = threadIdx.x + j * kThreads;
        r[j] = e < len ? v[e] : 0.0f;
        ss += r[j] * r[j];
    }
    if (f.w != nullptr) {
        const float tot = block_sum(ss);
        const float inv = rsqrtf(tot / (float) len + f.eps);
#pragma unroll
        for (int j = 0; j < kFinMax; ++j) {
            if (j >= nj) break;
            const int e = threadIdx.x + j * kThreads;
            if (e < len) r[j] = r[j] * inv * f.w[e];
        }
    }
    if (f.rd > 0) {
        const int r0 = len - f.rd;
#pragma unroll
        for (int j = 0; j < kFinMax; ++j) {
            if (j >= nj) break;
            const int e = threadIdx.x + j * kThreads;
            const float other = __shfl_xor_sync(0xffffffffu, r[j], 1);
            if (e >= r0 && e < len) {
                const int i = (e - r0) >> 1;
                const float ang = (float) pos * f.freqs[i];
                const float c = cosf(ang);
                const float sn = f.inverse ? -sinf(ang) : sinf(ang);
                const float rc = r[j] * c;
                if (((e - r0) & 1) == 0) r[j] = fmaf(-other, sn, rc);   // re = a c - b s
                else r[j] = fmaf(other, sn, rc);                        // im = a s + b c
            }
        }
    }
    if (f.quant != 0 && !kPack) {
        const int g = f.quant == 2 ? 16 : 32;
#pragma unroll
        for (int j = 0; j < kFinMax; ++j) {
            if (j >= nj) break;
            const int e = threadIdx.x + j * kThreads;
            float a = e < len ? fabsf(r[j]) : 0.0f;
            for (int o = g / 2; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
            if (e >= len) continue;
            if (f.quant == 1) {
                const float s = pow2_ceil(fmaxf(a, 1e-4f) * (1.0f / 448.0f));
                r[j] = fp8_rt(fminf(fmaxf(r[j] / s, -448.0f), 448.0f)) * s;
            } else if (f.quant == 2) {
                const float s = fp8_rt(fmaxf(a, 6.0f * 0.001953125f) / 6.0f);
                r[j] = e2m1_rt(fminf(fmaxf(r[j] / s, -6.0f), 6.0f)) * s;
            } else {
                const float s = pow2_ceil(fmaxf(a, 6.0f * 1.1754943508222875e-38f) * (1.0f / 6.0f));
                r[j] = e2m1_rt(fminf(fmaxf(r[j] / s, -6.0f), 6.0f)) * s;
            }
        }
    }
    if (kPack) {   // the same roundings, written as their codes and each group's scale (the readers' q * s: r exactly)
        const int g = f.quant == 2 ? 16 : 32;
        uint8_t* pr = f.pdst + vi * f.pdst_stride;
#pragma unroll
        for (int j = 0; j < kFinMax; ++j) {
            if (j >= nj) break;
            const int e = threadIdx.x + j * kThreads;
            float a = e < len ? fabsf(r[j]) : 0.0f;
            for (int o = g / 2; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
            float q = 0.0f, s = 1.0f;
            if (e < len) {
                if (f.quant == 1) {
                    s = pow2_ceil(fmaxf(a, 1e-4f) * (1.0f / 448.0f));
                    q = fp8_rt(fminf(fmaxf(r[j] / s, -448.0f), 448.0f));
                } else if (f.quant == 2) {
                    s = fp8_rt(fmaxf(a, 6.0f * 0.001953125f) / 6.0f);
                    q = e2m1_rt(fminf(fmaxf(r[j] / s, -6.0f), 6.0f));
                } else {
                    s = pow2_ceil(fmaxf(a, 6.0f * 1.1754943508222875e-38f) * (1.0f / 6.0f));
                    q = e2m1_rt(fminf(fmaxf(r[j] / s, -6.0f), 6.0f));
                }
                r[j] = q * s;
            }
            if (f.quant == 1) {
                if (e < len) pr[e] = (uint8_t) e4m3_code(q);
            } else {
                const uint32_t c = e2m1_code(q);
                const uint32_t hi = __shfl_down_sync(0xffffffffu, c, 1);   // (value e + 1: the next lane's)
                if (e < len && (e & 1) == 0) pr[e >> 1] = (uint8_t) (c | (hi << 4));
            }
            if (e < len && e % g == 0)
                pr[(f.quant == 1 ? len : len / 2) + e / g] =
                    (uint8_t) (f.quant == 2 ? e4m3_code(s) : __float_as_uint(s) >> 23);
        }
    }
#pragma unroll
    for (int j = 0; j < kFinMax; ++j) {
        if (j >= nj) break;
        const int e = threadIdx.x + j * kThreads;
        if (e >= len) continue;
        if (d != nullptr) d[e] = f.dst_f16 ? __half_as_ushort(__float2half_rn(r[j])) : f2bf16(r[j]);
        else if (!kPack) v[e] = r[j];
    }
    if (!kPack && f.q8 != nullptr) {   // (DS4_DECODE_TRIM 2) the stored values' int8 rounding: q8_quant_block's ops
        int8_t* q = f.q8 + vi * len;   // (a warp's lanes are a 32-block: e = lane + 32 w + 256 j)
        float* qd = f.q8d + vi * (len / 32);
#pragma unroll
        for (int j = 0; j < kFinMax; ++j) {
            if (j >= nj) break;
            const int e = threadIdx.x + j * kThreads;
            float am = e < len ? fabsf(r[j]) : 0.0f;   // (len % 32 == 0: a warp all in or all past len)
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            if (e >= len) continue;
            const float sc = am / 127.0f;
            q[e] = (int8_t) (am > 0.0f ? __float2int_rn(r[j] / sc) : 0);
            if ((threadIdx.x & 31) == 0) qd[e / 32] = sc;
        }
    }
}
// Fast RoPE-only in-place path: touches only the last f.rd values per vector (8x less DRAM traffic for Q RoPE),
// 8 vectors per 256-thread block, 100% bit-exact with finish_kernel.
__global__ void __launch_bounds__(kThreads) finish_rope_only_kernel(float* __restrict__ x, int n_vec, int len,
                                                                    long long stride, Finish f) {
    pdl_wait();
    pdl_trigger();
    const long long v = (long long) blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    if (v >= n_vec) return;
    const int lane = threadIdx.x & 31;
    const int pairs = f.rd >> 1;
    const int base_pos = f.pos_ptr != nullptr ? *f.pos_ptr : f.pos;
    const int pos = base_pos + (int) (v / f.vpp) * f.pos_step;
    float* vr = x + v * stride + (len - f.rd);
    const bool aligned8 = (((uintptr_t) vr & 7u) == 0u);
    for (int i = lane; i < pairs; i += 32) {
        float a, b;
        if (aligned8) {
            const float2 p = *reinterpret_cast<const float2*>(vr + 2 * i);
            a = p.x;
            b = p.y;
        } else {
            a = vr[2 * i];
            b = vr[2 * i + 1];
        }
        const float ang = (float) pos * f.freqs[i];
        const float c = cosf(ang);
        const float sn = f.inverse ? -sinf(ang) : sinf(ang);
        const float re = fmaf(-b, sn, a * c);
        const float im = fmaf(a, sn, b * c);
        if (aligned8) {
            *reinterpret_cast<float2*>(vr + 2 * i) = make_float2(re, im);
        } else {
            vr[2 * i] = re;
            vr[2 * i + 1] = im;
        }
    }
}
template <bool kPack>
__global__ void __launch_bounds__(kThreads) finish_kernel(float* x, int len, long long stride, Finish f) {
    pdl_wait();
    pdl_trigger();
    const long long v = blockIdx.x;
    long long dv = v;
    if (f.dst != nullptr && f.dst_og > 0 && f.vpp > 0) {
        const long long tok = v / f.vpp;
        const long long h = v - tok * f.vpp;
        const long long hpg = f.vpp / f.dst_og;
        const long long gi = h / hpg;
        const long long hi = h - gi * hpg;
        const long long T = (long long) gridDim.x / f.vpp;
        dv = (gi * T + tok) * hpg + hi;
    }
    const int base_pos = f.pos_ptr != nullptr ? *f.pos_ptr : f.pos;
    finish_vec<kPack>(x + v * stride, len, f, f.rd > 0 ? base_pos + (int) (blockIdx.x / f.vpp) * f.pos_step : 0,
                      f.dst != nullptr ? f.dst + dv * f.dst_stride : nullptr, v);
}
// (DS4_MULTI_ATTN) vector v is row v / vpp's: that row's position, its dst row (finish_rows)
template <bool kPack = false>
__global__ void __launch_bounds__(kThreads) finish_rows_kernel(float* x, int len, long long stride, Finish f,
                                                               FinishRows fr) {
    pdl_wait();
    pdl_trigger();
    const int v = (int) blockIdx.x, row = v / f.vpp;
    finish_vec<kPack>(x + (long long) v * stride, len, f, fr.pos[row],
                      f.dst != nullptr ? f.dst + ((long long) fr.dst[row] * f.vpp + v % f.vpp) * f.dst_stride : nullptr, v);
}

// ---------------------------------------------------------------- hyper-connections
// mix m of token t (a block of kThreads; every thread gets it): h_t . fn[m] times rsqrt(mean(h_t^2) + eps) -
// hc_mix_kernel's and hc_mix_split_kernel's code
__device__ __forceinline__ float4 hc_fn_ld(const float* __restrict__ w, int k) {
#if defined(MAYA_USE_HIP)
    return *(const float4*) (w + k);
#else
    return __ldcs(reinterpret_cast<const float4*>(w + k));
#endif
}
__device__ __forceinline__ float4 hc_fn_ld(const uint16_t* __restrict__ w, int k) {
#if defined(MAYA_USE_HIP)
    const uint2 a = *(const uint2*) (w + k);
#else
    const uint2 a = __ldcs(reinterpret_cast<const uint2*>(w + k));
#endif
    return make_float4(bf16f((uint16_t) a.x), bf16f((uint16_t) (a.x >> 16)),
                       bf16f((uint16_t) a.y), bf16f((uint16_t) (a.y >> 16)));
}
template <typename TF>
__device__ __forceinline__ float hc_mix_value(const float* __restrict__ h, const TF* __restrict__ fn, int hcdim,
                                              float eps, int m, int t) {
    const TF* w = fn + (size_t) m * hcdim;
    const float* x = h + (size_t) t * hcdim;
    float acc = 0.0f, ss = 0.0f;
    int k = threadIdx.x * 4;
    for (; k + kThreads * 4 < hcdim; k += kThreads * 8) {
        const float4 wv0 = hc_fn_ld(w, k);
        const float4 wv1 = hc_fn_ld(w, k + kThreads * 4);
#if defined(MAYA_USE_HIP)
        const float4 hv0 = *(const float4*) (x + k);
        const float4 hv1 = *(const float4*) (x + k + kThreads * 4);
#else
        const float4 hv0 = __ldg(reinterpret_cast<const float4*>(x + k));
        const float4 hv1 = __ldg(reinterpret_cast<const float4*>(x + k + kThreads * 4));
#endif
        acc += hv0.x * wv0.x + hv0.y * wv0.y + hv0.z * wv0.z + hv0.w * wv0.w;
        ss += hv0.x * hv0.x + hv0.y * hv0.y + hv0.z * hv0.z + hv0.w * hv0.w;
        acc += hv1.x * wv1.x + hv1.y * wv1.y + hv1.z * wv1.z + hv1.w * wv1.w;
        ss += hv1.x * hv1.x + hv1.y * hv1.y + hv1.z * hv1.z + hv1.w * hv1.w;
    }
    for (; k < hcdim; k += kThreads * 4) {
#if defined(MAYA_USE_HIP)
        const float4 hv = *(const float4*) (x + k);
#else
        const float4 hv = __ldg(reinterpret_cast<const float4*>(x + k));
#endif
        const float4 wv = hc_fn_ld(w, k);
        acc += hv.x * wv.x + hv.y * wv.y + hv.z * wv.z + hv.w * wv.w;
        ss += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
    }
    acc = block_sum(acc);
    ss = block_sum(ss);
    return acc * rsqrtf(ss / (float) hcdim + eps);
}
template <typename TF>
__global__ void __launch_bounds__(kThreads) hc_mix_kernel(const float* __restrict__ h, const TF* __restrict__ fn,
                                                          int hcdim, float eps, float* __restrict__ mixes) {
    pdl_wait();
    pdl_trigger();
    const int m = blockIdx.x, t = blockIdx.y;
    const float v = hc_mix_value(h, fn, hcdim, eps, m, t);
    if (threadIdx.x == 0) mixes[(size_t) t * 32 + m] = v;
}

// a warp a token: lane j * hc + k holds comb[j][k] (hc <= 4: lanes 0..15; wider streams fall back to lane 0 alone) -
// hc_split_kernel's and hc_mix_split_kernel's code: mx the token's mixes, pre / post / comb its rows
__device__ __forceinline__ void hc_split_row(const float* mx, const float* __restrict__ scale,
                                             const float* __restrict__ base, int hc, int iters, float eps, float* pre,
                                             float* post, float* comb, int lane) {
    if (lane < hc) {
        pre[lane] = 1.0f / (1.0f + expf(-(mx[lane] * scale[0] + base[lane]))) + eps;
        post[lane] = 2.0f / (1.0f + expf(-(mx[hc + lane] * scale[1] + base[hc + lane])));
    }
    if (hc == 4) {
        // rows are the 4-lane groups (j = lane / 4), columns the lanes 4 apart (k = lane % 4)
        const bool on = lane < 16;
        float c = on ? mx[8 + lane] * scale[2] + base[8 + lane] : -FLT_MAX;
        auto row_sum = [&](float v) {
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            return v + __shfl_xor_sync(0xffffffffu, v, 2);
        };
        auto col_sum = [&](float v) {
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            return v + __shfl_xor_sync(0xffffffffu, v, 8);
        };
        float m = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        c = on ? expf(c - m) : 0.0f;
        c = c / row_sum(c) + eps;                       // softmax over each row, + eps
        c = on ? c : 0.0f;
        c = c / (col_sum(c) + eps);                     // each destination column over its sources
        for (int it = 1; it < iters; ++it) {
            c = c / (row_sum(c) + eps);
            c = c / (col_sum(c) + eps);
        }
        if (on) comb[lane] = c;
        return;
    }
    if (lane != 0) return;
    float c[8][8];
    for (int j = 0; j < hc; ++j) {
        float m = -FLT_MAX;
        for (int k = 0; k < hc; ++k) {
            c[j][k] = mx[2 * hc + j * hc + k] * scale[2] + base[2 * hc + j * hc + k];
            m = fmaxf(m, c[j][k]);
        }
        float s = 0.0f;
        for (int k = 0; k < hc; ++k) {
            c[j][k] = expf(c[j][k] - m);
            s += c[j][k];
        }
        for (int k = 0; k < hc; ++k) c[j][k] = c[j][k] / s + eps;
    }
    for (int k = 0; k < hc; ++k) {
        float s = 0.0f;
        for (int j = 0; j < hc; ++j) s += c[j][k];
        for (int j = 0; j < hc; ++j) c[j][k] /= s + eps;
    }
    for (int it = 1; it < iters; ++it) {
        for (int j = 0; j < hc; ++j) {
            float s = 0.0f;
            for (int k = 0; k < hc; ++k) s += c[j][k];
            for (int k = 0; k < hc; ++k) c[j][k] /= s + eps;
        }
        for (int k = 0; k < hc; ++k) {
            float s = 0.0f;
            for (int j = 0; j < hc; ++j) s += c[j][k];
            for (int j = 0; j < hc; ++j) c[j][k] /= s + eps;
        }
    }
    for (int j = 0; j < hc; ++j)
        for (int k = 0; k < hc; ++k) comb[j * hc + k] = c[j][k];
}
__global__ void hc_split4_kernel(const float* __restrict__ mixes, const float* __restrict__ scale,
                                 const float* __restrict__ base, int iters, float eps, float* pre, float* post,
                                 float* comb) {
    pdl_wait();
    pdl_trigger();
    const size_t t = blockIdx.x;
    const int lane = threadIdx.x;
    const float* mx = mixes + t * 32;
    if (lane < 4) {
        pre[t * 8 + lane] = 1.0f / (1.0f + expf(-(mx[lane] * scale[0] + base[lane]))) + eps;
        post[t * 8 + lane] = 2.0f / (1.0f + expf(-(mx[4 + lane] * scale[1] + base[4 + lane])));
    }
    const bool on = lane < 16;
    float c = on ? mx[8 + lane] * scale[2] + base[8 + lane] : -FLT_MAX;
    auto row_sum = [&](float v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        return v + __shfl_xor_sync(0xffffffffu, v, 2);
    };
    auto col_sum = [&](float v) {
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        return v + __shfl_xor_sync(0xffffffffu, v, 8);
    };
    float m = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    c = on ? expf(c - m) : 0.0f;
    c = c / row_sum(c) + eps;
    c = on ? c : 0.0f;
    c = c / (col_sum(c) + eps);
    for (int it = 1; it < iters; ++it) {
        c = c / (row_sum(c) + eps);
        c = c / (col_sum(c) + eps);
    }
    if (on) comb[t * 64 + lane] = c;
}
__global__ void hc_split_kernel(const float* __restrict__ mixes, const float* __restrict__ scale,
                                const float* __restrict__ base, int hc, int iters, float eps, float* pre, float* post,
                                float* comb) {
    pdl_wait();
    pdl_trigger();
    const size_t t = blockIdx.x;
    hc_split_row(mixes + t * 32, scale, base, hc, iters, eps, pre + t * 8, post + t * 8, comb + t * 64, threadIdx.x);
}

// (DS4_HC_MIX_SPLIT) hc_mix_kernel and hc_split_kernel in one launch: each block is hc_mix_kernel's (mix m of token
// t, the same code); the token's block that finishes last (a count per token, set back to 0 by that block) then runs
// hc_split_kernel's warp on the token's mixes as the blocks stored them - read past the L1 after a fence - so the same
// values as the two launches, without the second launch and its gap
template <typename TF>
__global__ void __launch_bounds__(kThreads) hc_mix_split4_kernel(const float* __restrict__ h,
                                                                 const TF* __restrict__ fn, int hcdim, float eps,
                                                                 float* mixes, unsigned* cnt,
                                                                 const float* __restrict__ scale,
                                                                 const float* __restrict__ base, int iters,
                                                                 float hc_eps, float* pre, float* post, float* comb) {
    pdl_wait();
    pdl_trigger();
    __shared__ unsigned last;
    __shared__ float mx[32];
    const int m = blockIdx.x, t = blockIdx.y;
    const float v = hc_mix_value(h, fn, hcdim, eps, m, t);
    if (threadIdx.x == 0) {
        mixes[(size_t) t * 32 + m] = v;
        __threadfence();
        last = atomicAdd(cnt + t, 1u) == gridDim.x - 1 ? 1u : 0u;
    }
    __syncthreads();
    if (last == 0u || threadIdx.x >= 32) return;
    __threadfence();
    const int lane = threadIdx.x;
    mx[lane] = lane < (int) gridDim.x ? ld_fresh(mixes + (size_t) t * 32 + lane) : 0.0f;
    __syncwarp();
    if (lane == 0) cnt[t] = 0u;
    if (lane < 4) {
        pre[(size_t) t * 8 + lane] = 1.0f / (1.0f + expf(-(mx[lane] * scale[0] + base[lane]))) + hc_eps;
        post[(size_t) t * 8 + lane] = 2.0f / (1.0f + expf(-(mx[4 + lane] * scale[1] + base[4 + lane])));
    }
    const bool on = lane < 16;
    float c = on ? mx[8 + lane] * scale[2] + base[8 + lane] : -FLT_MAX;
    auto row_sum = [&](float x) {
        x += __shfl_xor_sync(0xffffffffu, x, 1);
        return x + __shfl_xor_sync(0xffffffffu, x, 2);
    };
    auto col_sum = [&](float x) {
        x += __shfl_xor_sync(0xffffffffu, x, 4);
        return x + __shfl_xor_sync(0xffffffffu, x, 8);
    };
    float mv = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
    mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, 2));
    c = on ? expf(c - mv) : 0.0f;
    c = c / row_sum(c) + hc_eps;
    c = on ? c : 0.0f;
    c = c / (col_sum(c) + hc_eps);
    for (int it = 1; it < iters; ++it) {
        c = c / (row_sum(c) + hc_eps);
        c = c / (col_sum(c) + hc_eps);
    }
    if (on) comb[(size_t) t * 64 + lane] = c;
}

// Clean-room batched-T hc_mix_split4: streams fn[m] ONCE across all T tokens (4-6x less DRAM traffic for DSpark
// verify windows) with bit-identical F32 dot order, then runs hc_split4 across T parallel warps on the final block.
template <typename TF, int NT>
__global__ void __launch_bounds__(kThreads)
hc_mix_split4_batched_kernel(const float* __restrict__ h, const TF* __restrict__ fn, int hcdim, int T, float eps,
                             float* mixes, unsigned* cnt, const float* __restrict__ scale,
                             const float* __restrict__ base, int iters, float hc_eps, float* pre, float* post,
                             float* comb) {
    pdl_wait();
    pdl_trigger();
    const int m = blockIdx.x;
    const TF* w = fn + (size_t) m * hcdim;
    float acc[NT], ss[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f, ss[t] = 0.0f;
    for (int k = threadIdx.x * 4; k < hcdim; k += kThreads * 4) {
        const float4 wv = hc_fn_ld(w, k);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < T) {
#if defined(MAYA_USE_HIP)
                const float4 hv = *(const float4*) (h + (size_t) t * hcdim + k);
#else
                const float4 hv = __ldg(reinterpret_cast<const float4*>(h + (size_t) t * hcdim + k));
#endif
                acc[t] += hv.x * wv.x + hv.y * wv.y + hv.z * wv.z + hv.w * wv.w;
                ss[t] += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t < T) {
            const float a = block_sum(acc[t]);
            const float s = block_sum(ss[t]);
            if (threadIdx.x == 0) mixes[(size_t) t * 32 + m] = a * rsqrtf(s / (float) hcdim + eps);
        }
    }
    __shared__ unsigned last;
    if (threadIdx.x == 0) {
        __threadfence();
        last = atomicAdd(cnt, 1u) == gridDim.x - 1 ? 1u : 0u;
    }
    __syncthreads();
    if (last == 0u) return;
    __shared__ float mx[NT][32];
    const int t = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (t >= T) return;
    __threadfence();
    if (t == 0 && lane == 0) cnt[0] = 0u;
    mx[t][lane] = lane < (int) gridDim.x ? ld_fresh(mixes + (size_t) t * 32 + lane) : 0.0f;
    __syncwarp();
    if (lane < 4) {
        pre[(size_t) t * 8 + lane] = 1.0f / (1.0f + expf(-(mx[t][lane] * scale[0] + base[lane]))) + hc_eps;
        post[(size_t) t * 8 + lane] = 2.0f / (1.0f + expf(-(mx[t][4 + lane] * scale[1] + base[4 + lane])));
    }
    const bool on = lane < 16;
    float c = on ? mx[t][8 + lane] * scale[2] + base[8 + lane] : -FLT_MAX;
    auto row_sum = [&](float x) {
        x += __shfl_xor_sync(0xffffffffu, x, 1);
        return x + __shfl_xor_sync(0xffffffffu, x, 2);
    };
    auto col_sum = [&](float x) {
        x += __shfl_xor_sync(0xffffffffu, x, 4);
        return x + __shfl_xor_sync(0xffffffffu, x, 8);
    };
    float mv = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
    mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, 2));
    c = on ? expf(c - mv) : 0.0f;
    c = c / row_sum(c) + hc_eps;
    c = on ? c : 0.0f;
    c = c / (col_sum(c) + hc_eps);
    for (int it = 1; it < iters; ++it) {
        c = c / (row_sum(c) + hc_eps);
        c = c / (col_sum(c) + hc_eps);
    }
    if (on) comb[(size_t) t * 64 + lane] = c;
}

template <typename TF>
__global__ void __launch_bounds__(kThreads) hc_mix_split_kernel(const float* __restrict__ h,
                                                                const TF* __restrict__ fn, int hcdim, float eps,
                                                                float* mixes, unsigned* cnt,
                                                                const float* __restrict__ scale,
                                                                const float* __restrict__ base, int hc, int iters,
                                                                float hc_eps, float* pre, float* post, float* comb) {
    pdl_wait();
    pdl_trigger();
    __shared__ unsigned last;
    __shared__ float mx[32];
    const int m = blockIdx.x, t = blockIdx.y;
    const float v = hc_mix_value(h, fn, hcdim, eps, m, t);
    if (threadIdx.x == 0) {
        mixes[(size_t) t * 32 + m] = v;
        __threadfence();   // (the mix stored before the count says so)
        last = atomicAdd(cnt + t, 1u) == gridDim.x - 1 ? 1u : 0u;
    }
    __syncthreads();
    if (last == 0u || threadIdx.x >= 32) return;
    __threadfence();
    const int lane = threadIdx.x;
    mx[lane] = lane < (int) gridDim.x ? ld_fresh(mixes + (size_t) t * 32 + lane) : 0.0f;
    __syncwarp();
    if (lane == 0) cnt[t] = 0u;   // (every block of the token has counted: the next launch finds 0)
    hc_split_row(mx, scale, base, hc, iters, hc_eps, pre + (size_t) t * 8, post + (size_t) t * 8,
                 comb + (size_t) t * 64, lane);
}

__global__ void __launch_bounds__(1024) hc_pre_norm4_kernel(const float* __restrict__ h, const float* __restrict__ mix,
                                                            const float* __restrict__ w, int dim, float eps,
                                                            float* __restrict__ x, uint16_t* __restrict__ x16) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.x;
    h += (size_t) t * 4 * dim;
    mix += (size_t) t * 8;
    x += (size_t) t * dim;
    if (x16 != nullptr) x16 += (size_t) t * dim;
    const float m0 = mix[0], m1 = mix[1], m2 = mix[2], m3 = mix[3];
    float r[8];
    float ss = 0.0f;
    const int nj = (dim + 1023) >> 10;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j >= nj) break;
        const int e = threadIdx.x + j * 1024;
        float a = 0.0f;
        if (e < dim) {
            a += m0 * h[e];
            a += m1 * h[(size_t) dim + e];
            a += m2 * h[(size_t) 2 * dim + e];
            a += m3 * h[(size_t) 3 * dim + e];
        }
        r[j] = a;
        ss += a * a;
    }
    const float inv = rsqrtf(block_sum(ss) / (float) dim + eps);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j >= nj) break;
        const int e = threadIdx.x + j * 1024;
        if (e < dim) {
            const float val = w != nullptr ? r[j] * inv * w[e] : r[j];
            x[e] = val;
            if (x16 != nullptr) x16[e] = __half_as_ushort(__float2half_rn(val));
        }
    }
}

// Vectorized 8-float (32-byte / 256-bit on sm_120+) hc_pre_norm4: 256 threads/block for higher SM occupancy.
__global__ void __launch_bounds__(256) hc_pre_norm4_vec8_kernel(const float* __restrict__ h, const float* __restrict__ mix,
                                                                const float* __restrict__ w, int dim, float eps,
                                                                float* __restrict__ x, uint16_t* __restrict__ x16) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.x;
    const int nv = dim >> 3;   // dim / 8
    h += (size_t) t * 4 * dim;
    mix += (size_t) t * 8;
    x += (size_t) t * dim;
    if (x16 != nullptr) x16 += (size_t) t * dim;
    const float m0 = mix[0], m1 = mix[1], m2 = mix[2], m3 = mix[3];
    float4 rlo[4], rhi[4];
    float ss = 0.0f;
    const int nj = (nv + 255) >> 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j >= nj) break;
        const int v = threadIdx.x + j * 256;
        if (v < nv) {
            const int e = v << 3;
            float4 h0a, h0b, h1a, h1b, h2a, h2b, h3a, h3b;
            ds4_ld_f32x8(h + e, h0a, h0b);
            ds4_ld_f32x8(h + (size_t) dim + e, h1a, h1b);
            ds4_ld_f32x8(h + (size_t) 2 * dim + e, h2a, h2b);
            ds4_ld_f32x8(h + (size_t) 3 * dim + e, h3a, h3b);
            float4 a = make_float4(
                m0 * h0a.x + m1 * h1a.x + m2 * h2a.x + m3 * h3a.x,
                m0 * h0a.y + m1 * h1a.y + m2 * h2a.y + m3 * h3a.y,
                m0 * h0a.z + m1 * h1a.z + m2 * h2a.z + m3 * h3a.z,
                m0 * h0a.w + m1 * h1a.w + m2 * h2a.w + m3 * h3a.w);
            float4 b = make_float4(
                m0 * h0b.x + m1 * h1b.x + m2 * h2b.x + m3 * h3b.x,
                m0 * h0b.y + m1 * h1b.y + m2 * h2b.y + m3 * h3b.y,
                m0 * h0b.z + m1 * h1b.z + m2 * h2b.z + m3 * h3b.z,
                m0 * h0b.w + m1 * h1b.w + m2 * h2b.w + m3 * h3b.w);
            rlo[j] = a;
            rhi[j] = b;
            ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w +
                  b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        }
    }
    const float inv = rsqrtf(block_sum(ss) / (float) dim + eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j >= nj) break;
        const int v = threadIdx.x + j * 256;
        if (v < nv) {
            const int e = v << 3;
            float4 a = rlo[j], b = rhi[j];
            if (w != nullptr) {
                float4 wa, wb;
                ds4_ld_f32x8(w + e, wa, wb);
                a.x = a.x * inv * wa.x; a.y = a.y * inv * wa.y; a.z = a.z * inv * wa.z; a.w = a.w * inv * wa.w;
                b.x = b.x * inv * wb.x; b.y = b.y * inv * wb.y; b.z = b.z * inv * wb.z; b.w = b.w * inv * wb.w;
            }
            *reinterpret_cast<float4*>(x + e) = a;
            *reinterpret_cast<float4*>(x + e + 4) = b;
            if (x16 != nullptr) ds4_st_f16x8(x16 + e, a, b);
        }
    }
}

__global__ void __launch_bounds__(1024) hc_pre_norm_kernel(const float* __restrict__ h, const float* __restrict__ mix,
                                                           const float* __restrict__ w, int dim, int hc, float eps,
                                                           float* __restrict__ x, uint16_t* __restrict__ x16) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.x;
    h += (size_t) t * hc * dim;
    mix += (size_t) t * 8;
    x += (size_t) t * dim;
    if (x16 != nullptr) x16 += (size_t) t * dim;
    float r[8];
    float ss = 0.0f;
    int n = 0;
    for (int e = threadIdx.x; e < dim; e += blockDim.x, ++n) {
        float a = 0.0f;
        for (int s = 0; s < hc; ++s) a += mix[s] * h[(size_t) s * dim + e];
        r[n] = a;
        ss += a * a;
    }
    const float inv = rsqrtf(block_sum(ss) / (float) dim + eps);
    n = 0;
    for (int e = threadIdx.x; e < dim; e += blockDim.x, ++n) {
        const float val = w != nullptr ? r[n] * inv * w[e] : r[n];
        x[e] = val;
        if (x16 != nullptr) x16[e] = __half_as_ushort(__float2half_rn(val));
    }
}

// abliteration (ds4_ablate.hpp): row t of y loses its component along r, y -= scale * r (r . y); a block a row
__global__ void __launch_bounds__(1024) project_out_kernel(float* __restrict__ y, const float* __restrict__ r,
                                                           float scale, int dim) {
    y += (size_t) blockIdx.x * dim;
    float dot = 0.0f;
    for (int e = threadIdx.x; e < dim; e += blockDim.x) dot += r[e] * y[e];
    const float a = scale * block_sum(dot);
    for (int e = threadIdx.x; e < dim; e += blockDim.x) y[e] -= a * r[e];
}

__global__ void hc_post_kernel(const float* __restrict__ y, const float* __restrict__ res,
                               const float* __restrict__ post, const float* __restrict__ comb, int dim, int hc,
                               float* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i >= dim * hc) return;
    const int k = i / dim, e = i - k * dim;
    const float* r = res + (size_t) t * hc * dim;
    float a = post[(size_t) t * 8 + k] * y[(size_t) t * dim + e];
    for (int j = 0; j < hc; ++j) a += comb[(size_t) t * 64 + j * hc + k] * r[(size_t) j * dim + e];
    out[(size_t) t * hc * dim + i] = a;
}

// (DS4_HC_FUSE) hc_split_pre_norm: block 0 is hc_pre_norm_kernel's block 0, its code and its 1024 threads as they
// are, then (q set) each warp rounds the 32-blocks of x it stored as gguf's q8_quant_block does (warp w holds x[1024 n
// + 32 w + lane]: whole blocks, every lane of a warp in or past dim together); block 1 is hc_split_kernel's warp for
// hc 4, its other warps returning at once (no barrier there).  The old kernels stay as they are: hc_fuse_check
// (ds4_model.cu) compares the two paths byte for byte
__global__ void __launch_bounds__(1024) hc_split_pre_norm_kernel(const HcFuse a) {
    const size_t t = blockIdx.y;   // (a window's row t: the old kernels' strides; row 0 as before)
    if (blockIdx.x == 0) {
        const int dim = a.dim, hc = a.hc;
        const float* mix = a.mix + 8 * t;
        const float* h = a.h + t * (size_t) hc * dim;
        float* x = a.x + t * (size_t) dim;
        int8_t* q = a.q != nullptr ? a.q + t * (size_t) dim : nullptr;
        float* qd = a.qd != nullptr ? a.qd + t * (size_t) (dim / 32) : nullptr;
        float r[8];
        float ss = 0.0f;
        int n = 0;
        for (int e = threadIdx.x; e < dim; e += blockDim.x, ++n) {
            float v = 0.0f;
            for (int s = 0; s < hc; ++s) v += mix[s] * h[(size_t) s * dim + e];
            r[n] = v;
            ss += v * v;
        }
        const float inv = rsqrtf(block_sum(ss) / (float) dim + a.eps);
        n = 0;
        for (int e = threadIdx.x; e < dim; e += blockDim.x, ++n) {
            const float v = a.w != nullptr ? r[n] * inv * a.w[e] : r[n];
            x[e] = v;
            if (q == nullptr) continue;
            float am = fabsf(v);   // (q8_quant_block's ops on the value stored, from the warp's own registers)
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            const float sc = am / 127.0f;
            q[e] = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
            if ((threadIdx.x & 31) == 0) qd[e / 32] = sc;
        }
        return;
    }
    if (threadIdx.x >= 32) return;
    const int lane = threadIdx.x, hc = a.hc;
    const float* mx = a.mixes + 32 * t;
    float* pre = a.pre + 8 * t;
    float* post = a.post + 8 * t;
    float* comb = a.comb + 64 * t;
    float* pre_copy = a.pre_copy != nullptr ? a.pre_copy + 8 * t : nullptr;
    const float eps = a.hc_eps;
    float pv = 0.0f;
    if (lane < hc) {
        pv = 1.0f / (1.0f + expf(-(mx[lane] * a.scale[0] + a.base[lane]))) + eps;
        pre[lane] = pv;
        post[lane] = 2.0f / (1.0f + expf(-(mx[hc + lane] * a.scale[1] + a.base[hc + lane])));
    }
    if (pre_copy != nullptr && lane < 8) {   // (the layer's copy of the 8 slots: the rest are pre's own bits)
        if (lane < hc) pre_copy[lane] = pv;
        else ((uint32_t*) pre_copy)[lane] = ((const uint32_t*) pre)[lane];
    }
    // rows are the 4-lane groups (j = lane / 4), columns the lanes 4 apart (k = lane % 4)
    const bool on = lane < 16;
    float c = on ? mx[8 + lane] * a.scale[2] + a.base[8 + lane] : -FLT_MAX;
    auto row_sum = [&](float v) {
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        return v + __shfl_xor_sync(0xffffffffu, v, 2);
    };
    auto col_sum = [&](float v) {
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        return v + __shfl_xor_sync(0xffffffffu, v, 8);
    };
    float m = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    c = on ? expf(c - m) : 0.0f;
    c = c / row_sum(c) + eps;                       // softmax over each row, + eps
    c = on ? c : 0.0f;
    c = c / (col_sum(c) + eps);                     // each destination column over its sources
    for (int it = 1; it < a.iters; ++it) {
        c = c / (row_sum(c) + eps);
        c = c / (col_sum(c) + eps);
    }
    if (on) comb[lane] = c;
}

// (DS4_HC_MSN) hc_mix + hc_split_pre_norm in one launch (ds4_kernels.cuh); grid (nmb + 1, T) of 1024 threads, nmb =
// ceil(n_mix / 4); hc_msn_check (ds4_model.cu) compares it with the two launches byte for byte at load
__global__ void __launch_bounds__(1024) hc_msn_kernel(const HcMsn a) {
    pdl_wait();
    pdl_trigger();
    const size_t t = blockIdx.y;
    const HcFuse& f = a.f;
    const int dim = f.dim, hc = f.hc, hcdim = hc * dim;
    const int nmb = (a.n_mix + 3) / 4;
    if ((int) blockIdx.x == nmb) {   // hc_split_pre_norm's norm block, its code and its 1024 threads as they are
        const float* mix = f.mix + 8 * t;
        const float* h = f.h + t * (size_t) hcdim;
        float* x = f.x + t * (size_t) dim;
        int8_t* q = f.q != nullptr ? f.q + t * (size_t) dim : nullptr;
        float* qd = f.qd != nullptr ? f.qd + t * (size_t) (dim / 32) : nullptr;
        float r[8];
        float ss = 0.0f;
        int n = 0;
        // (2 Dec) hc 4 and dim <= 8 * 1024: a thread's 4 x 8 h values and its norm weights loaded before any sum - one
        // round trip to memory instead of one a value, the sums the loop's below in its order (hc_msn_check)
        const bool four = hc == 4 && dim <= 8 * (int) blockDim.x;
        float wn[8];
        if (four) {
            float hv[8][4];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int e = (int) threadIdx.x + u * (int) blockDim.x;
                if (e < dim) {
#pragma unroll
                    for (int s = 0; s < 4; ++s) hv[u][s] = h[(size_t) s * dim + e];
                    wn[u] = f.w != nullptr ? f.w[e] : 0.0f;
                }
            }
#pragma unroll
            for (int u = 0; u < 8; ++u)
                if ((int) threadIdx.x + u * (int) blockDim.x < dim) {
                    float v = 0.0f;
#pragma unroll
                    for (int s = 0; s < 4; ++s) v += mix[s] * hv[u][s];
                    r[u] = v;
                    ss += v * v;
                }
        } else
            for (int e = threadIdx.x; e < dim; e += blockDim.x, ++n) {
                float v = 0.0f;
                for (int s = 0; s < hc; ++s) v += mix[s] * h[(size_t) s * dim + e];
                r[n] = v;
                ss += v * v;
            }
        const float inv = rsqrtf(block_sum(ss) / (float) dim + f.eps);
        if (four && q == nullptr) {
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int e = (int) threadIdx.x + u * (int) blockDim.x;
                if (e < dim) x[e] = f.w != nullptr ? r[u] * inv * wn[u] : r[u];
            }
            return;
        }
        n = 0;
        for (int e = threadIdx.x; e < dim; e += blockDim.x, ++n) {
            const float v = f.w != nullptr ? r[n] * inv * f.w[e] : r[n];
            x[e] = v;
            if (q == nullptr) continue;
            float am = fabsf(v);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            const float sc = am / 127.0f;
            q[e] = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
            if ((threadIdx.x & 31) == 0) qd[e / 32] = sc;
        }
        return;
    }
    // four hc_mix blocks in one: group gq (256 threads) is hc_mix_kernel's block m = 4 blockIdx.x + gq - hc_mix_value's
    // loop on its own thread index, then block_sum's order on its own 8 warps (each warp's butterfly, then the 8 sums
    // in one warp, 24 zeros beside them)
    __shared__ float red[4][2][8];
    __shared__ float tot[4][2];
    __shared__ unsigned last[4];
    __shared__ float mx[32];
    const int gq = threadIdx.x >> 8, st = threadIdx.x & 255, lane = threadIdx.x & 31, wg = st >> 5;
    const int m = 4 * (int) blockIdx.x + gq;
    float acc = 0.0f, sq = 0.0f;
    if (m < a.n_mix) {
        const float* w = a.fn != nullptr ? (a.fn + (size_t) m * hcdim) : nullptr;
        const uint16_t* w16 = a.fn16 != nullptr ? (a.fn16 + (size_t) m * hcdim) : nullptr;
        const float* xh = f.h + t * (size_t) hcdim;
        // (2 Dec) kB steps' loads out together, then their sums in the loop's order: hcdim 20480 takes a thread 2
        // round trips to memory, not 20 (the loop alone waited for each step's two loads before its sums)
        constexpr int kB = 2, kStep = kThreads * 4;
        int k = st * 4;
        for (; k + (kB - 1) * kStep < hcdim; k += kB * kStep) {
            float4 hv[kB], wv[kB];
#pragma unroll
            for (int b = 0; b < kB; ++b) {
                hv[b] = *(const float4*) (xh + k + b * kStep);
                wv[b] = w16 != nullptr ? hc_fn_ld(w16, k + b * kStep) : *(const float4*) (w + k + b * kStep);
            }
#pragma unroll
            for (int b = 0; b < kB; ++b) {
                acc += hv[b].x * wv[b].x + hv[b].y * wv[b].y + hv[b].z * wv[b].z + hv[b].w * wv[b].w;
                sq += hv[b].x * hv[b].x + hv[b].y * hv[b].y + hv[b].z * hv[b].z + hv[b].w * hv[b].w;
            }
        }
        for (; k < hcdim; k += kStep) {
            const float4 hv = *(const float4*) (xh + k);
            const float4 wv = w16 != nullptr ? hc_fn_ld(w16, k) : *(const float4*) (w + k);
            acc += hv.x * wv.x + hv.y * wv.y + hv.z * wv.z + hv.w * wv.w;
            sq += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
        }
    }
    acc = warp_sum(acc);
    sq = warp_sum(sq);
    if (lane == 0) {
        red[gq][0][wg] = acc;
        red[gq][1][wg] = sq;
    }
    __syncthreads();
    if (wg == 0) {
        const float ua = warp_sum(lane < 8 ? red[gq][0][lane] : 0.0f);
        const float us = warp_sum(lane < 8 ? red[gq][1][lane] : 0.0f);
        if (lane == 0) {
            tot[gq][0] = ua;
            tot[gq][1] = us;
        }
    }
    __syncthreads();
    float* mixes = (float*) f.mixes;
    if (st == 0) {
        last[gq] = 0u;
        if (m < a.n_mix) {
            mixes[t * 32 + m] = tot[gq][0] * rsqrtf(tot[gq][1] / (float) hcdim + a.mix_eps);
            __threadfence();   // (the mix stored before the count says so)
            last[gq] = atomicAdd(a.cnt + t, 1u) == (unsigned) a.n_mix - 1 ? 1u : 0u;
        }
    }
    __syncthreads();
    if (last[gq] == 0u || wg != 0) return;   // (the row's last group: its first warp runs the split)
    __threadfence();
    mx[lane] = lane < a.n_mix ? ld_fresh(mixes + t * 32 + lane) : 0.0f;
    __syncwarp();
    if (lane == 0) a.cnt[t] = 0u;   // (every mix block of the row has counted: the next launch finds 0)
    float* pre = f.pre + 8 * t;
    float* post = f.post + 8 * t;
    float* comb = f.comb + 64 * t;
    float* pre_copy = f.pre_copy != nullptr ? f.pre_copy + 8 * t : nullptr;
    const float eps = f.hc_eps;
    float pv = 0.0f;
    if (lane < hc) {
        pv = 1.0f / (1.0f + expf(-(mx[lane] * f.scale[0] + f.base[lane]))) + eps;
        pre[lane] = pv;
        post[lane] = 2.0f / (1.0f + expf(-(mx[hc + lane] * f.scale[1] + f.base[hc + lane])));
    }
    if (pre_copy != nullptr && lane < 8) {
        if (lane < hc) pre_copy[lane] = pv;
        else ((uint32_t*) pre_copy)[lane] = ((const uint32_t*) pre)[lane];
    }
    const bool on = lane < 16;
    float c = on ? mx[8 + lane] * f.scale[2] + f.base[8 + lane] : -FLT_MAX;
    auto row_sum = [&](float u) {
        u += __shfl_xor_sync(0xffffffffu, u, 1);
        return u + __shfl_xor_sync(0xffffffffu, u, 2);
    };
    auto col_sum = [&](float u) {
        u += __shfl_xor_sync(0xffffffffu, u, 4);
        return u + __shfl_xor_sync(0xffffffffu, u, 8);
    };
    float mm = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
    mm = fmaxf(mm, __shfl_xor_sync(0xffffffffu, mm, 2));
    c = on ? expf(c - mm) : 0.0f;
    c = c / row_sum(c) + eps;
    c = on ? c : 0.0f;
    c = c / (col_sum(c) + eps);
    for (int it = 1; it < f.iters; ++it) {
        c = c / (row_sum(c) + eps);
        c = c / (col_sum(c) + eps);
    }
    if (on) comb[lane] = c;
}

// ---------------------------------------------------------------- gemv over F16 weights, a warp a row
__global__ void __launch_bounds__(kThreads) gemv_f16_kernel(const uint16_t* __restrict__ W, const float* __restrict__ x,
                                                            int n, int k, float alpha, float* __restrict__ y) {
    pdl_wait();
    pdl_trigger();
    const int row = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, t = blockIdx.y;
    if (row >= n) return;
    const uint16_t* w = W + (size_t) row * k;
    const float* xv = x + (size_t) t * k;
    float acc = 0.0f;
    for (int c = lane * 8; c < k; c += 32 * 8) {
        const uint4 q = *(const uint4*) (w + c);
        const __half2* hp = (const __half2*) &q;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(hp[i]);
            acc += f.x * xv[c + 2 * i] + f.y * xv[c + 2 * i + 1];
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) y[(size_t) t * n + row] = alpha * acc;
}
// ... for T activations (rows ldx apart, 16-byte aligned; outputs ldy apart), kRowsT of them a block (grid y): each
// weight row read once for the block's activations, theirs in float4s - each activation's sum gemv_f16_kernel's (the
// same products in the same order), so its bits too.  (A block for all of them, 16 at most, was slower than a launch
// a token: its accumulators and guards kept the loop from unrolling - 66 against 29 us at 5 tokens on an RTX 5060 Ti,
// this 9)
constexpr int kRowsT = 2;
__global__ void __launch_bounds__(kThreads) gemv_f16_rows_kernel(const uint16_t* __restrict__ W,
                                                                 const float* __restrict__ x, size_t ldx, int n, int k,
                                                                 int T, float alpha, float* __restrict__ y, size_t ldy) {
    pdl_wait();
    pdl_trigger();
    const int row = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int t0 = blockIdx.y * kRowsT, nt = min(kRowsT, T - t0);
    if (row >= n) return;
    const uint16_t* w = W + (size_t) row * k;
    float acc[kRowsT];
#pragma unroll
    for (int t = 0; t < kRowsT; ++t) acc[t] = 0.0f;
    for (int c = lane * 8; c < k; c += 32 * 8) {
        const uint4 q = *(const uint4*) (w + c);
        const __half2* hp = (const __half2*) &q;
        float xv[kRowsT][8];
#pragma unroll
        for (int t = 0; t < kRowsT; ++t)
            if (t < nt) {
                const float* xp = x + (size_t) (t0 + t) * ldx + c;
                const float4 a = *(const float4*) xp, b = *(const float4*) (xp + 4);
                xv[t][0] = a.x, xv[t][1] = a.y, xv[t][2] = a.z, xv[t][3] = a.w;
                xv[t][4] = b.x, xv[t][5] = b.y, xv[t][6] = b.z, xv[t][7] = b.w;
            }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(hp[i]);
#pragma unroll
            for (int t = 0; t < kRowsT; ++t)
                if (t < nt) acc[t] += f.x * xv[t][2 * i] + f.y * xv[t][2 * i + 1];
        }
    }
#pragma unroll
    for (int t = 0; t < kRowsT; ++t)
        if (t < nt) {
            const float a = warp_sum(acc[t]);
            if (lane == 0) y[(size_t) (t0 + t) * ldy + row] = alpha * a;
        }
}

// ---------------------------------------------------------------- gemv over F32 weights, a warp a row (the router)
// float4 c of a router row: F32 weights as they are, or the pack's BF16 widened (exactly: the same four values) - the
// kernels below sum the same F32 products in the same order either way, so a BF16 router keeps the F32 copy's bits
// with half its bytes read (DeepSeek-V4.1's router is BF16 in its GGUFs: 3.9 MB a layer instead of 7.9)
__device__ __forceinline__ float4 gate_ld(const float* __restrict__ w, int c) {
#if defined(MAYA_USE_HIP)
    return ((const float4*) w)[c];
#else
    return __ldcs(reinterpret_cast<const float4*>(w) + c);
#endif
}
__device__ __forceinline__ float4 gate_ld(const uint16_t* __restrict__ w, int c) {
#if defined(MAYA_USE_HIP)
    const uint2 a = ((const uint2*) w)[c];
#else
    const uint2 a = __ldcs(reinterpret_cast<const uint2*>(w) + c);
#endif
    return make_float4(bf16f((uint16_t) a.x), bf16f((uint16_t) (a.x >> 16)), bf16f((uint16_t) a.y),
                       bf16f((uint16_t) (a.y >> 16)));
}
__device__ __forceinline__ float4 gate_ld(const __half* __restrict__ w, int c) {
#if defined(MAYA_USE_HIP)
    const uint2 a = ((const uint2*) w)[c];
#else
    const uint2 a = __ldcs(reinterpret_cast<const uint2*>(w) + c);
#endif
    const __half2* h2 = reinterpret_cast<const __half2*>(&a);
    const float2 f0 = __half22float2(h2[0]);
    const float2 f1 = __half22float2(h2[1]);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}
// Pipelined multi-load router dot: 4 loads in flight on HIP, 2 on CUDA, keeping exact lane+32*j FMA order.
#if defined(MAYA_USE_HIP)
constexpr int kGateLd = 4;
#else
constexpr int kGateLd = 2;
#endif
template <typename TW>
__device__ __forceinline__ float gate_row(const TW* __restrict__ w, const float4* __restrict__ xv, int k4, int lane) {
    float acc = 0.0f;
    int c = lane;
    for (; c + 32 * (kGateLd - 1) < k4; c += 32 * kGateLd) {
        float4 a[kGateLd];
#pragma unroll
        for (int u = 0; u < kGateLd; ++u) a[u] = gate_ld(w, c + 32 * u);
#pragma unroll
        for (int u = 0; u < kGateLd; ++u) {
            const float4 b = xv[c + 32 * u];
            acc = fmaf(a[u].x, b.x, acc);
            acc = fmaf(a[u].y, b.y, acc);
            acc = fmaf(a[u].z, b.z, acc);
            acc = fmaf(a[u].w, b.w, acc);
        }
    }
    for (; c < k4; c += 32) {
        const float4 a = gate_ld(w, c), b = xv[c];
        acc = fmaf(a.x, b.x, acc);
        acc = fmaf(a.y, b.y, acc);
        acc = fmaf(a.z, b.z, acc);
        acc = fmaf(a.w, b.w, acc);
    }
    return warp_sum(acc);
}
template <typename TW, int WPB = kThreads / 32>
__global__ void __launch_bounds__(WPB * 32) gemv_f32_kernel(const TW* __restrict__ W, const float* __restrict__ x,
                                                            int n, int k, float* __restrict__ y, int ldy) {
    pdl_wait();
    pdl_trigger();
    const int row = blockIdx.x * WPB + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, t = blockIdx.y;
    if (row >= n) return;
    const float acc = gate_row(W + (size_t) row * k, (const float4*) (x + (size_t) t * k), k / 4, lane);
    if (lane == 0) y[(size_t) t * ldy + row] = acc;
}
// (DS4_ROUTE_FUSE, a decoded token: T 1) two gemv_f32_kernel launches in one grid - its first cdiv(n0, 8) blocks are
// W0's rows into y0, the rest W1's into y1 - each row gemv_f32_kernel's code (a warp a row, a lane's float4s c = lane +
// 32 j in order, fmaf, the warp's sum), so each row's bits.  The old kernel stays as it is: route_fuse_check
// (ds4_model.cu) compares the two
// (DS4_X_EARLY) a block past the dots' copies kThreads float4s of x's row t into the request (host memory): the copy
// beside the router's dots in the same launch, so route_pair no longer stores x after its routing (the same bytes)
__device__ __forceinline__ void x_copy_block(const float* __restrict__ x, int k, int t, float* xdst, size_t xpitch,
                                             int chunk) {
    const int i = chunk * kThreads + (int) threadIdx.x;
    if (i < k / 4) ((float4*) (xdst + (size_t) t * xpitch))[i] = ((const float4*) (x + (size_t) t * k))[i];
}
template <typename TW>
__global__ void __launch_bounds__(kThreads) gemv_f32_pair_kernel(const TW* __restrict__ W0, int n0,
                                                                 float* __restrict__ y0, const TW* __restrict__ W1,
                                                                 int n1, float* __restrict__ y1,
                                                                 const float* __restrict__ x, int k,
                                                                 float* xdst = nullptr, size_t xpitch = 0) {
    const int b0 = (n0 + kThreads / 32 - 1) / (kThreads / 32);
    if (xdst != nullptr && (int) blockIdx.x >= b0 + (n1 + kThreads / 32 - 1) / (kThreads / 32)) {
        x_copy_block(x, k, 0, xdst, xpitch, (int) blockIdx.x - b0 - (n1 + kThreads / 32 - 1) / (kThreads / 32));
        return;
    }
    const bool second = (int) blockIdx.x >= b0;
    const TW* W = second ? W1 : W0;
    const int n = second ? n1 : n0;
    float* y = second ? y1 : y0;
    const int row = ((int) blockIdx.x - (second ? b0 : 0)) * (kThreads / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= n) return;
    const float acc = gate_row(W + (size_t) row * k, (const float4*) x, k / 4, lane);
    if (lane == 0) y[row] = acc;
}
// (DS4_ROUTER_ROWS=2 with DS4_ROUTE_FUSE: a decode window, T 2 .. kWin) gemv_f32_pair_kernel on a grid of T rows of
// blocks, blockIdx.y the token - each (token, row) the one-token kernel's code (gate_row: a lane's float4s c = lane +
// 32 j in order, fmaf, the warp's sum), so the rows kernel's bits too, as upstream's DS4_ROUTER_ROWS=2 for one router
template <typename TW>
__global__ void __launch_bounds__(kThreads) gemv_f32_pair_tok_kernel(const TW* __restrict__ W0, int n0,
                                                                     float* __restrict__ y0, const TW* __restrict__ W1,
                                                                     int n1, float* __restrict__ y1,
                                                                     const float* __restrict__ x, int k, int ldy,
                                                                     float* xdst = nullptr, size_t xpitch = 0) {
    const int b0 = (n0 + kThreads / 32 - 1) / (kThreads / 32);
    if (xdst != nullptr && (int) blockIdx.x >= b0 + (n1 + kThreads / 32 - 1) / (kThreads / 32)) {
        x_copy_block(x, k, (int) blockIdx.y, xdst, xpitch, (int) blockIdx.x - b0 - (n1 + kThreads / 32 - 1) / (kThreads / 32));
        return;
    }
    const bool second = (int) blockIdx.x >= b0;
    const TW* W = second ? W1 : W0;
    const int n = second ? n1 : n0;
    float* y = second ? y1 : y0;
    const int row = ((int) blockIdx.x - (second ? b0 : 0)) * (kThreads / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, t = blockIdx.y;
    if (row >= n) return;
    const float acc = gate_row(W + (size_t) row * k, (const float4*) (x + (size_t) t * k), k / 4, lane);
    if (lane == 0) y[(size_t) t * ldy + row] = acc;
}
// ... a prompt's rows: a block 8 rows of W for kGemvT tokens, their inputs kGemvK float4s at a time in shared memory.
// Each (token, row) sums as the one-token kernel does (a lane's float4s c = lane + 32 j in order, then the warp's sum),
// so the prompt's router logits keep the token path's bits - with W read once per kGemvT tokens, not once a token (a 4K
// prompt read DeepSeek-V4.1's 7.9 MB router 4096 times a layer)
constexpr int kGemvT = 8, kGemvK = 128;
static_assert(kGemvK % 32 == 0, "a lane's float4s in the one-token kernel's order");
template <typename TW, int WPB = kThreads / 32, int NT = kGemvT>
__global__ void __launch_bounds__(WPB * 32) gemv_f32_rows_kernel(const TW* __restrict__ W, const float* __restrict__ x,
                                                                 int n, int k, int T, float* __restrict__ y, int ldy) {
    pdl_wait();
    pdl_trigger();
    constexpr int B = WPB * 32;
    __shared__ float4 xs[NT][kGemvK];
    const int row = blockIdx.x * WPB + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, t0 = blockIdx.y * NT, nt = min(NT, T - t0), k4 = k / 4;
    const TW* w = W + (size_t) min(row, n - 1) * k;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int c0 = 0; c0 < k4; c0 += kGemvK) {
        const int nc = min(kGemvK, k4 - c0);
        __syncthreads();
        for (int i = (int) threadIdx.x; i < nt * kGemvK; i += B) {
            const int t = i / kGemvK, c = i % kGemvK;
            if (c < nc) xs[t][c] = ((const float4*) (x + (size_t) (t0 + t) * k))[c0 + c];
        }
        __syncthreads();
        for (int c = lane; c < nc; c += 32) {
            const float4 a = gate_ld(w, c0 + c);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4 b = xs[t][c];
                acc[t] = fmaf(a.x, b.x, acc[t]);
                acc[t] = fmaf(a.y, b.y, acc[t]);
                acc[t] = fmaf(a.z, b.z, acc[t]);
                acc[t] = fmaf(a.w, b.w, acc[t]);
            }
        }
    }
    if (row >= n) return;
#pragma unroll
    for (int t = 0; t < NT; ++t)
        if (t < nt) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) y[(size_t) (t0 + t) * ldy + row] = s;
        }
}

// Clean-room zero-SMEM L2-direct multi-token router GEMV (CUDA decode windows T <= kWin):
// Eliminates 17KB SMEM staging & 20 __syncthreads() barriers so occupancy jumps to 100% with 2-deep pipelined
// streaming weight loads (__ldcs) and L2-cached activations (__ldg), keeping exact lane+32*j FMA order.
template <typename TW, int WPB, int NT>
__global__ void __launch_bounds__(WPB * 32)
router_gemv_l2_kernel(const TW* __restrict__ W, const float* __restrict__ x, int n, int k, int T,
                      float* __restrict__ y, int ldy) {
    pdl_wait();
    pdl_trigger();
    const int row = blockIdx.x * WPB + (threadIdx.x >> 5);
    if (row >= n) return;
    const int lane = threadIdx.x & 31;
    const int k4 = k >> 2;
    const TW* w = W + (size_t) row * k;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    int c = lane;
    for (; c + 32 < k4; c += 64) {
        const float4 a0 = gate_ld(w, c);
        const float4 a1 = gate_ld(w, c + 32);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < T) {
                const float4* xt = x4 + (size_t) t * k4;
#if defined(MAYA_USE_HIP)
                const float4 b0 = xt[c];
                const float4 b1 = xt[c + 32];
#else
                const float4 b0 = __ldg(xt + c);
                const float4 b1 = __ldg(xt + c + 32);
#endif
                float s = acc[t];
                s = fmaf(a0.x, b0.x, s);
                s = fmaf(a0.y, b0.y, s);
                s = fmaf(a0.z, b0.z, s);
                s = fmaf(a0.w, b0.w, s);
                s = fmaf(a1.x, b1.x, s);
                s = fmaf(a1.y, b1.y, s);
                s = fmaf(a1.z, b1.z, s);
                s = fmaf(a1.w, b1.w, s);
                acc[t] = s;
            }
        }
    }
    for (; c < k4; c += 32) {
        const float4 a0 = gate_ld(w, c);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < T) {
#if defined(MAYA_USE_HIP)
                const float4 b0 = x4[(size_t) t * k4 + c];
#else
                const float4 b0 = __ldg(x4 + (size_t) t * k4 + c);
#endif
                float s = acc[t];
                s = fmaf(a0.x, b0.x, s);
                s = fmaf(a0.y, b0.y, s);
                s = fmaf(a0.z, b0.z, s);
                s = fmaf(a0.w, b0.w, s);
                acc[t] = s;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t < T) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) y[(size_t) t * ldy + row] = s;
        }
    }
}
// (DS4_ROUTE_FUSE=2, a decode window: T 2 .. kWin) two gemv_f32_rows_kernel launches in one grid - its first
// cdiv(n0, 8) blocks are W0's rows into y0, the rest W1's into y1, each block gemv_f32_rows_kernel's code for its
// kGemvT tokens (blockIdx.y) - so each (token, row) the rows kernel's bits, the one-token kernel's.  The old kernel
// stays as it is: route_fuse_check (ds4_model.cu) compares the two
template <typename TW>
__global__ void __launch_bounds__(kThreads) gemv_f32_pair_rows_kernel(const TW* __restrict__ W0, int n0,
                                                                      float* __restrict__ y0,
                                                                      const TW* __restrict__ W1, int n1,
                                                                      float* __restrict__ y1,
                                                                      const float* __restrict__ x, int k, int T,
                                                                      int ldy) {
    __shared__ float4 xs[kGemvT][kGemvK];
    const int b0 = (n0 + kThreads / 32 - 1) / (kThreads / 32);
    const bool second = (int) blockIdx.x >= b0;
    const TW* W = second ? W1 : W0;
    const int n = second ? n1 : n0;
    float* y = second ? y1 : y0;
    const int row = ((int) blockIdx.x - (second ? b0 : 0)) * (kThreads / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31, t0 = blockIdx.y * kGemvT, nt = min(kGemvT, T - t0), k4 = k / 4;
    const TW* w = W + (size_t) min(row, n - 1) * k;
    float acc[kGemvT];
#pragma unroll
    for (int t = 0; t < kGemvT; ++t) acc[t] = 0.0f;
    for (int c0 = 0; c0 < k4; c0 += kGemvK) {
        const int nc = min(kGemvK, k4 - c0);
        __syncthreads();
        for (int i = (int) threadIdx.x; i < kGemvT * kGemvK; i += kThreads) {
            const int t = i / kGemvK, c = i % kGemvK;
            if (t < nt && c < nc) xs[t][c] = ((const float4*) (x + (size_t) (t0 + t) * k))[c0 + c];
        }
        __syncthreads();
        for (int c = lane; c < nc; c += 32) {
            const float4 a = gate_ld(w, c0 + c);
#pragma unroll
            for (int t = 0; t < kGemvT; ++t) {
                const float4 b = xs[t][c];
                acc[t] = fmaf(a.x, b.x, acc[t]);
                acc[t] = fmaf(a.y, b.y, acc[t]);
                acc[t] = fmaf(a.z, b.z, acc[t]);
                acc[t] = fmaf(a.w, b.w, acc[t]);
            }
        }
    }
    if (row >= n) return;
#pragma unroll
    for (int t = 0; t < kGemvT; ++t)
        if (t < nt) {
            const float s = warp_sum(acc[t]);
            if (lane == 0) y[(size_t) (t0 + t) * ldy + row] = s;
        }
}

// ---------------------------------------------------------------- the router
__global__ void __launch_bounds__(512) route_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                                    int n, int k, float route_scale, int* idx, float* w,
                                                    const float* __restrict__ bias_vl, const VlBits vl) {
    pdl_wait();
    pdl_trigger();
    __shared__ float sc[1024], bs[1024];
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ int pick[16];
    const int t = blockIdx.x;
    logits += (size_t) t * 1024;
    if (bias_vl != nullptr && ((vl.w[t >> 5] >> (t & 31)) & 1u)) bias = bias_vl;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float l = logits[i];
        const float sp = l > 20.0f ? l : log1pf(expf(l));
        sc[i] = sqrtf(sp);
        bs[i] = sc[i] + bias[i];
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    unsigned nf = 0u;   // (thread 0's: the picks that found no finite score)
    for (int r = 0; r < k; ++r) {
        float best = -FLT_MAX;
        int bix = 0x7fffffff;
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (bs[i] > best || (bs[i] == best && i < bix)) best = bs[i], bix = i;
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bix, o);
            if (ov > best || (ov == best && oi < bix)) best = ov, bix = oi;
        }
        if (lane == 0) bv[wp] = best, bi[wp] = bix;
        __syncthreads();
        if (threadIdx.x == 0) {
            float b = -FLT_MAX;
            int ix = 0x7fffffff;
            for (int q = 0; q < (int) (blockDim.x >> 5); ++q)
                if (bv[q] > b || (bv[q] == b && bi[q] < ix)) b = bv[q], ix = bi[q];
            if (ix >= n) ix = 0, nf |= 1u << r;   // (no finite score left in the row: a pick in bounds, no weight)
            pick[r] = ix;
            bs[ix] = -FLT_MAX;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int r = 0; r < k; ++r) s += ((nf >> r) & 1u) ? 0.0f : sc[pick[r]];
        for (int r = 0; r < k; ++r) {
            idx[(size_t) t * kPicks + r] = pick[r];
            w[(size_t) t * kPicks + r] = ((nf >> r) & 1u) ? 0.0f : sc[pick[r]] / (s + 1e-20f) * route_scale;
        }
    }
}

__global__ void swiglu_kernel(const float* __restrict__ g, const float* __restrict__ u, int n, float lim,
                              float* __restrict__ h) {
    pdl_wait();
    pdl_trigger();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = g[i], uv = u[i];
    if (lim > 0.0f) {
        gv = fminf(gv, lim);
        uv = fminf(fmaxf(uv, -lim), lim);
    }
    h[i] = gv / (1.0f + expf(-gv)) * uv;
}
// (DS4_DECODE_TRIM 1) swiglu_kernel's value, then q8_quant_block's ops on it: a warp's lanes are a 32-block of the flat
// array (blocks of kThreads from 0, n % 32 == 0: a warp all in or all past n).  The old kernel stays as it is:
// decode_trim_check (ds4_model.cu) compares the two
__global__ void swiglu_q8_kernel(const float* __restrict__ g, const float* __restrict__ u, int n, float lim,
                                 float* __restrict__ h, int8_t* __restrict__ q, float* __restrict__ qd) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = g[i], uv = u[i];
    if (lim > 0.0f) {
        gv = fminf(gv, lim);
        uv = fminf(fmaxf(uv, -lim), lim);
    }
    const float v = gv / (1.0f + expf(-gv)) * uv;
    h[i] = v;
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float sc = am / 127.0f;
    q[i] = (int8_t) (am > 0.0f ? __float2int_rn(v / sc) : 0);
    if ((threadIdx.x & 31) == 0) qd[i / 32] = sc;
}
// (DS4_DECODE_TRIM 4) region blockIdx.y's 4-byte words, the grid's x blocks striding over them
__global__ void copy_regions_kernel(const CopyRegions r) {
    const int k = blockIdx.y;
    uint32_t* d = (uint32_t*) r.dst[k];
    const uint32_t* sr = (const uint32_t*) r.src[k];
    const size_t n = r.bytes[k] / 4;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        d[i] = sr[i];
}

// ---------------------------------------------------------------- the compressor (ratio > 1), a window in order
__global__ void __launch_bounds__(512) compress_kernel(const float* __restrict__ kv, const float* __restrict__ score,
                                                       float* kv_state, float* score_state, int ratio, int p0, int T,
                                                       int d, const float* __restrict__ w, float eps,
                                                       float* __restrict__ latent) {
    pdl_wait();
    pdl_trigger();
    int g = 0;
    for (int t = 0; t < T; ++t) {
        const int slot = (p0 + t) % ratio;
        const bool pool = (p0 + t + 1) % ratio == 0;
        for (int e = threadIdx.x; e < d; e += blockDim.x) {
            kv_state[(size_t) slot * d + e] = kv[(size_t) t * d + e];
            score_state[(size_t) slot * d + e] = score[(size_t) t * d + e];
        }
        __syncthreads();
        if (!pool) continue;
        // (kv * softmax(score, over the slots)).sum: each slot's probability first, then the sum, as torch does
        float val[2] = {0.0f, 0.0f};   // d <= 2 * blockDim
        float ss = 0.0f;
        int n = 0;
        for (int e = threadIdx.x; e < d; e += blockDim.x, ++n) {
            float m = -FLT_MAX;
            for (int s = 0; s < ratio; ++s) m = fmaxf(m, score_state[(size_t) s * d + e]);
            float den = 0.0f;
            for (int s = 0; s < ratio; ++s) den += expf(score_state[(size_t) s * d + e] - m);
            float acc = 0.0f;
            for (int s = 0; s < ratio; ++s)
                acc += kv_state[(size_t) s * d + e] * (expf(score_state[(size_t) s * d + e] - m) / den);
            val[n] = acc;
            ss += acc * acc;
        }
        const float inv = rsqrtf(block_sum(ss) / (float) d + eps);
        n = 0;
        for (int e = threadIdx.x; e < d; e += blockDim.x, ++n) latent[(size_t) g * d + e] = val[n] * inv * w[e];
        ++g;
        __syncthreads();
    }
}

// Clean-room tree-verify R==2 compressor: pools tp.ng completed pairs (src0[g], src1[g]) with exact
// compress_kernel 2-slot softmax + rmsnorm math, leaving kv_state/score_state untouched.
__global__ void __launch_bounds__(512) compress_tree_r2_kernel(const float* __restrict__ kv,
                                                               const float* __restrict__ score,
                                                               const float* __restrict__ kv_state,
                                                               const float* __restrict__ score_state,
                                                               TreePairs tp, int d, const float* __restrict__ w,
                                                               float eps, float* __restrict__ latent) {
    pdl_wait();
    pdl_trigger();
    const int g = (int) blockIdx.x;
    if (g >= tp.ng) return;
    const int i0 = tp.src0[g], i1 = tp.src1[g];
    const float* k0p = (i0 < 0) ? kv_state : (kv + (size_t) i0 * d);
    const float* s0p = (i0 < 0) ? score_state : (score + (size_t) i0 * d);
    const float* k1p = kv + (size_t) i1 * d;
    const float* s1p = score + (size_t) i1 * d;
    float val[2] = {0.0f, 0.0f};
    float ss = 0.0f;
    int n = 0;
    for (int e = threadIdx.x; e < d; e += blockDim.x, ++n) {
        const float sc0 = s0p[e], sc1 = s1p[e];
        const float m = fmaxf(sc0, sc1);
        const float e0 = expf(sc0 - m), e1 = expf(sc1 - m);
        const float den = e0 + e1;
        const float acc = k0p[e] * (e0 / den) + k1p[e] * (e1 / den);
        val[n] = acc;
        ss += acc * acc;
    }
    const float inv = rsqrtf(block_sum(ss) / (float) d + eps);
    n = 0;
    for (int e = threadIdx.x; e < d; e += blockDim.x, ++n) latent[(size_t) g * d + e] = val[n] * inv * w[e];
}

__device__ __forceinline__ int tree_remap_key(const Rows& r, int t, int p) {
    return (r.tree_on && p >= r.tree_g0) ? (r.tree_g0 + (int) r.tree_map[t][p - r.tree_g0]) : p;
}

// ---------------------------------------------------------------- per-query sizes
__device__ __forceinline__ void rows_at(const Rows& r, int t, int& n, int& k) {
    if (r.gen == 0) {
        n = r.n[t];
        k = r.k[t];
        return;
    }
    const int nn = (int) ((r.p0 + t + 1) / r.R);
    const int cb = min(r.ccap, (nn + r.blk - 1) / r.blk);
    switch (r.gen) {
    case 1: n = nn, k = min(r.kcap, nn); break;
    case 2: n = nn, k = cb; break;
    case 3: n = cb * r.blk, k = min(r.kcap, nn); break;
    default: n = (nn + r.blk - 1) / r.blk, k = r.kcap; break;
    }
}

// ---------------------------------------------------------------- the indexer
// the same scores on the tensor cores (packed FP4 keys, hd 128, at most 32 heads), in integers: a key's 32 values are
// E2M1 codes times a power of two, and so are a query head's (quant 3) - twice each code an integer of at most 12, so a
// 32-value block's dot is an exact integer (mma.sync m16n8k32, int8 in, int32 out) times the two powers of two; the
// four blocks' sums in FP32 (index_score_kernel's FP32 sum of 128 products rounds more than this).  A tile of 128 key
// slots at a time, QT queries' 32 heads each (the shared rows: 1-6 queries a block; with candidates 1, each query its
// own rows), relu and the head weights' sum by lanes; a block loops over tiles (the queries converted once)
// RDNA 3 (gfx11, wave32): the same integers through v_wmma_i32_16x16x16_iu8, a block's 32 values two WMMAs; the heads
// are A (lane m and m + 16 head m's 16 values), the keys B (lane n and n + 16 key n's), so D's element i is head
// 2i + lane / 16 of key lane % 16 - a warp 16 keys, a lane's 8 heads summed in place and the other 8 a shuffle away.
// The powers of two as floats (sq: the query blocks', in D's head order; ek: the keys' - ue8m0_val's, a scale byte 0
// a zero block), their product exact.
#if defined(MAYA_USE_HIP) && (defined(__GFX11__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
                                defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
                                defined(__GFX12__) || defined(__gfx1200__) || defined(__gfx1201__))   // (gfx12: RDNA 4 - its iu8 WMMA is a _gfx12 intrinsic with another lane layout; local trial)
#define DS4_INDEX_WMMA 1
typedef int ds4_i4 __attribute__((ext_vector_type(4)));
typedef int ds4_i8 __attribute__((ext_vector_type(8)));
typedef int ds4_i2 __attribute__((ext_vector_type(2)));   // (gfx12: a lane holds 8 values = 2 dwords of its row)
#endif
template <int QT>
__global__ void __launch_bounds__(256) index_score_tc_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                                             const uint8_t* __restrict__ kp, int heads, int n, int T,
                                                             const int* __restrict__ cand, int cand_stride, int blk,
                                                             Rows lim, float* __restrict__ out, long long out_stride,
                                                             int ntiles) {
    pdl_wait();
    pdl_trigger();
#if (!defined(MAYA_USE_HIP) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)) || defined(DS4_INDEX_WMMA)   // (int8 MMAs)
    constexpr int HD = 128, KT = 128, LD = HD + 16, NQ = QT * 32, NB = HD / 32;
    constexpr size_t RB = kv_row_bytes(kKvFp4p, HD);   // (a packed key row: its codes, its scales, padded to 16)
    extern __shared__ __align__(16) int8_t tc_smem[];   // Ks [KT][LD], Qs [NQ][LD] (int8), ek [KT][NB], eq [NQ][NB]
    int8_t* Ks = tc_smem;
    int8_t* Qs = Ks + KT * LD;
    int* ek = (int*) (Qs + NQ * LD);
    int* eq = ek + KT * NB;
    __shared__ float ws[NQ];
    __shared__ int ln_s[QT], lk_s[QT];
#if !defined(DS4_INDEX_WMMA)
    __shared__ uint16_t lut256[256];
    {
        const uint32_t b = threadIdx.x;
        const uint32_t c0 = b & 15u, c1 = b >> 4;
        const uint32_t v0 = (uint32_t) (0x0C08060403020100ull >> (8 * (c0 & 7u))) & 0xffu;
        const uint32_t v1 = (uint32_t) (0x0C08060403020100ull >> (8 * (c1 & 7u))) & 0xffu;
        const uint32_t s0 = (c0 & 8u ? 0u - v0 : v0) & 0xffu;
        const uint32_t s1 = (c1 & 8u ? 0u - v1 : v1) & 0xffu;
        lut256[b] = (uint16_t) (s0 | (s1 << 8));
    }
#endif
    const int t0 = blockIdx.y * QT;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tg = lane & 3;
    // the queries to integers: a warp 4 heads of a query at a time, a lane 4 values of each (its loads all at once),
    // a block's 32 values on 8 lanes (their largest by shuffles: a = m 2^e, m in [0.5, 1) - the block's values times
    // 2^(4 - e) are integers of at most 12)
    for (int r0 = warp * 4; r0 < NQ; r0 += (blockDim.x >> 5) * 4) {
        float4 v[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int r = r0 + u, t = t0 + r / 32, h = r % 32;
            v[u] = t < T && h < heads ? *(const float4*) (q + ((size_t) t * heads + h) * HD + lane * 4)
                                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            float a = fmaxf(fmaxf(fabsf(v[u].x), fabsf(v[u].y)), fmaxf(fabsf(v[u].z), fabsf(v[u].w)));
            for (int o = 4; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
            // (a = m 2^e, m in [0.5, 1): e from its exponent bits; 0 for none - and its powers of two exactly)
            const int e = a > 0.0f ? (int) ((__float_as_uint(a) >> 23) & 0xffu) - 126 : 0;
            const float sc = __int_as_float((127 + 4 - e) << 23);
            const uint32_t b0 = (uint8_t) (int8_t) __float2int_rn(v[u].x * sc), b1 = (uint8_t) (int8_t) __float2int_rn(v[u].y * sc),
                           b2 = (uint8_t) (int8_t) __float2int_rn(v[u].z * sc), b3 = (uint8_t) (int8_t) __float2int_rn(v[u].w * sc);
            *(uint32_t*) (Qs + (r0 + u) * LD + lane * 4) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#if defined(DS4_INDEX_WMMA)   // (2^(e - 4): gfx11 at [..][tile][head % 2][head % 16 / 2] = D's order; gfx12's D element i is head 8 * hi + i - plain head order)
            const int r = r0 + u;
            if ((lane & 7) == 0)
#if defined(__GFX12__)
                ((float*) eq)[lane / 8 * NQ + (r & ~15) + (r & 15)] = ldexpf(1.0f, e - 4);
#else
                ((float*) eq)[lane / 8 * NQ + (r & ~15) + (r & 1) * 8 + (r & 15) / 2] = ldexpf(1.0f, e - 4);
#endif
#else
            if ((lane & 7) == 0) eq[(lane / 8) * NQ + (r0 + u)] = (127 + e - 4) << 23;
#endif
        }
    }
    for (int i = threadIdx.x; i < NQ; i += blockDim.x) {
        const int t = t0 + i / 32, h = i % 32;
        ws[i] = t < T && h < heads ? w[(size_t) t * 64 + h] : 0.0f;
    }
    if ((int) threadIdx.x < QT) {
        int a = 0, b = 0;
        if (t0 + (int) threadIdx.x < T) rows_at(lim, t0 + (int) threadIdx.x, a, b);
        ln_s[threadIdx.x] = a, lk_s[threadIdx.x] = b;
    }
    __syncthreads();
    const int* cd = cand != nullptr ? cand + (size_t) t0 * cand_stride : nullptr;   // (QT 1 with candidates)
    // slot i's key position for query tq, or -1 (none: -inf)
    auto pos_of = [&](int i, int tq) -> int {
        if (i >= n) return -1;
        int p = i;
        if (cd != nullptr) {
            if (i >= lk_s[tq] * blk) return -1;
            p = cd[i / blk] * blk + i % blk;
        }
        return p < ln_s[tq] ? p : -1;
    };
    // a tile's rows: a thread 8 words of 8 codes (and their blocks' scale bytes) - fetched a tile ahead, into registers
    // while the tile before computes, then made integers in Ks (twice the E2M1 values: 0 1 2 3 4 6 8 12, signed)
    constexpr int NW = KT * (HD / 8) / 256;
    uint32_t rw[NW], sb[NW];
    auto fetch = [&](int tile) {
#pragma unroll
        for (int u = 0; u < NW; ++u) {
            const int x = threadIdx.x + u * 256, j = x / (HD / 8), c = (x % (HD / 8)) * 8, i = tile * KT + j;
            const int p = cd != nullptr ? pos_of(i, 0) : i < n ? i : -1;   // (shared rows: every slot below n)
            if (p >= 0) {
                const uint8_t* kr = kp + (size_t) p * RB;
#if !defined(MAYA_USE_HIP)
                rw[u] = __ldg((const uint32_t*) (kr + c / 2));
                sb[u] = (c & 31) == 0 ? __ldg(kr + HD / 2 + c / 32) : 0u;
#else
                rw[u] = *(const uint32_t*) (kr + c / 2);
                sb[u] = (c & 31) == 0 ? kr[HD / 2 + c / 32] : 0u;
#endif
            } else
                rw[u] = 0u, sb[u] = 128u;   // (no row: zeros, its blocks' scale 2^0)
        }
    };
    auto stage = [&]() {
#pragma unroll
        for (int u = 0; u < NW; ++u) {
            const int x = threadIdx.x + u * 256, j = x / (HD / 8), c = (x % (HD / 8)) * 8;
#if !defined(DS4_INDEX_WMMA)
            const uint32_t w0 = rw[u];
            const uint32_t lo = (uint32_t) lut256[w0 & 255u] | ((uint32_t) lut256[(w0 >> 8) & 255u] << 16);
            const uint32_t hi = (uint32_t) lut256[(w0 >> 16) & 255u] | ((uint32_t) lut256[(w0 >> 24) & 255u] << 16);
            *(uint2*) (Ks + j * LD + c) = make_uint2(lo, hi);
            if ((c & 31) == 0) ek[(c / 32) * KT + j] = ((int) sb[u] - 128) << 23;
#else
            uint32_t lo = 0u, hi = 0u;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t cc = (rw[u] >> (4 * e)) & 15u;
                const uint32_t v = (uint32_t) (0x0C08060403020100ull >> (8 * (cc & 7u))) & 0xffu;
                const uint32_t byte = (cc & 8u ? 0u - v : v) & 0xffu;
                if (e < 4) lo |= byte << (8 * e);
                else hi |= byte << (8 * (e - 4));
            }
            *(uint2*) (Ks + j * LD + c) = make_uint2(lo, hi);
            // (2^(sb - 128): ue8m0_val(sb) / 2 - 0 for a byte 0, subnormal for 1)
            if ((c & 31) == 0) ek[j * NB + c / 32] = __float_as_int(sb[u] != 0u ? ldexpf(1.0f, (int) sb[u] - 128) : 0.0f);
#endif
        }
    };
    if (blockIdx.x < ntiles) fetch(blockIdx.x);
    for (int tile = blockIdx.x; tile < ntiles; tile += gridDim.x) {
        const int i0 = tile * KT;
        stage();
        __syncthreads();
        if (tile + (int) gridDim.x < ntiles) fetch(tile + gridDim.x);   // (in flight beside the MMAs below)
#if defined(DS4_INDEX_WMMA)
#if defined(__GFX12__)
        // RDNA 4 (gfx12, wave32): the same integers through the _gfx12 iu8 WMMA, but a lane holds only 8 values of its
        // row (no duplication): lane m head m's values [8 * hi .. +8) of each 16-value half, and D's element i is
        // head 8 * hi + i (key lane % 16) - the head order plain, the products the same (sparse_attn_wmma's layout).
        const int kc = warp * 16 + (lane & 15), hi = lane >> 4;
        (void) g, (void) tg;
        float acc[QT * 2][8];
#pragma unroll
        for (int ht = 0; ht < QT * 2; ++ht)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[ht][i] = 0.0f;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int8_t* kr = Ks + kc * LD + b * 32;
            const uint2 kk0 = *(const uint2*) (kr + 8 * hi), kk1 = *(const uint2*) (kr + 16 + 8 * hi);
            const ds4_i2 bk0 = {(int) kk0.x, (int) kk0.y}, bk1 = {(int) kk1.x, (int) kk1.y};
            const float sk = __int_as_float(ek[kc * NB + b]);
            const float* sq = (const float*) eq + b * NQ + 8 * hi;
#pragma unroll
            for (int ht = 0; ht < QT * 2; ++ht) {
                const int8_t* qr = Qs + (ht * 16 + (lane & 15)) * LD + b * 32;
                const uint2 q0 = *(const uint2*) (qr + 8 * hi), q1 = *(const uint2*) (qr + 16 + 8 * hi);
                const ds4_i2 a0 = {(int) q0.x, (int) q0.y}, a1 = {(int) q1.x, (int) q1.y};
                ds4_i8 c = {0, 0, 0, 0, 0, 0, 0, 0};
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, bk0, c, false);
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, bk1, c, false);
                const float4 s0 = *(const float4*) (sq + ht * 16), s1 = *(const float4*) (sq + ht * 16 + 4);
                const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[ht][i] = fmaf((float) c[i] * sv[i], sk, acc[ht][i]);   // (c sv exact)
            }
        }
        // relu, the head weights: acc[tile][i] is head tile * 16 + 8 * hi + i here; a lane's 8 heads of each tile,
        // then the other half-warp's 8 (lane ^ 16)
#pragma unroll
        for (int tq = 0; tq < QT; ++tq) {
            float s = 0.0f;
#pragma unroll
            for (int u = 0; u < 2; ++u)
#pragma unroll
                for (int i = 0; i < 8; ++i) s += fmaxf(acc[tq * 2 + u][i], 0.0f) * ws[tq * 32 + u * 16 + 8 * hi + i];
            s += __shfl_xor_sync(0xffffffffu, s, 16);
            const int t = t0 + tq, ia = i0 + kc;
            if (hi == 0 && t < T && ia < n) out[(long long) t * out_stride + ia] = pos_of(ia, tq) >= 0 ? s : -INFINITY;
        }
#else
        // warp: keys warp*16 .. + 15 (B), lane's key kc; QT x 2 tiles of 16 heads (A); acc[tile][i]: head 2i + hi
        const int kc = warp * 16 + (lane & 15), hi = lane >> 4;
        (void) g, (void) tg;
        float acc[QT * 2][8];
#pragma unroll
        for (int ht = 0; ht < QT * 2; ++ht)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[ht][i] = 0.0f;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const uint4 k0 = *(const uint4*) (Ks + kc * LD + b * 32), k1 = *(const uint4*) (Ks + kc * LD + b * 32 + 16);
            const ds4_i4 bk0 = {(int) k0.x, (int) k0.y, (int) k0.z, (int) k0.w}, bk1 = {(int) k1.x, (int) k1.y, (int) k1.z, (int) k1.w};
            const float sk = __int_as_float(ek[kc * NB + b]);
            const float* sq = (const float*) eq + b * NQ + hi * 8;
#pragma unroll
            for (int ht = 0; ht < QT * 2; ++ht) {
                const int8_t* qr = Qs + (ht * 16 + (lane & 15)) * LD + b * 32;
                const uint4 q0 = *(const uint4*) qr, q1 = *(const uint4*) (qr + 16);
                const ds4_i4 a0 = {(int) q0.x, (int) q0.y, (int) q0.z, (int) q0.w}, a1 = {(int) q1.x, (int) q1.y, (int) q1.z, (int) q1.w};
                ds4_i8 c = {0, 0, 0, 0, 0, 0, 0, 0};
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, bk0, c, false);
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, bk1, c, false);
                const float4 s0 = *(const float4*) (sq + ht * 16), s1 = *(const float4*) (sq + ht * 16 + 4);
                const float sv[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[ht][i] = fmaf((float) c[i] * sv[i], sk, acc[ht][i]);   // (c sv exact)
            }
        }
        // relu, the head weights: a lane's 8 heads of each tile, then the other half-warp's 8 (lane ^ 16)
#pragma unroll
        for (int tq = 0; tq < QT; ++tq) {
            float s = 0.0f;
#pragma unroll
            for (int u = 0; u < 2; ++u)
#pragma unroll
                for (int i = 0; i < 8; ++i) s += fmaxf(acc[tq * 2 + u][i], 0.0f) * ws[tq * 32 + u * 16 + 2 * i + hi];
            s += __shfl_xor_sync(0xffffffffu, s, 16);
            const int t = t0 + tq, ia = i0 + kc;
            if (hi == 0 && t < T && ia < n) out[(long long) t * out_stride + ia] = pos_of(ia, tq) >= 0 ? s : -INFINITY;
        }
#endif
#else
        float acc[QT * 4][4];
#pragma unroll
        for (int nt = 0; nt < QT * 4; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
        const int ra = warp * 16 + g;   // (this thread's rows: ra and ra + 8)
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            const int8_t* kr0 = Ks + ra * LD + b * 32 + tg * 4;
            const uint32_t a0 = *(const uint32_t*) kr0, a1 = *(const uint32_t*) (kr0 + 8 * LD),
                           a2 = *(const uint32_t*) (kr0 + 16), a3 = *(const uint32_t*) (kr0 + 8 * LD + 16);
            const int ea = ek[b * KT + ra], eb = ek[b * KT + ra + 8];
            const int* eqb = eq + b * NQ;
#pragma unroll
            for (int nt = 0; nt < QT * 4; ++nt) {
                const int col = nt * 8 + tg * 2;
                const int8_t* qr = Qs + (nt * 8 + g) * LD + b * 32 + tg * 4;
                const uint32_t b0 = *(const uint32_t*) qr, b1 = *(const uint32_t*) (qr + 16);
                int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                             "{%0,%1,%2,%3};\n"
                             : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                const int2 qq = *(const int2*) (eqb + col);
                acc[nt][0] = fmaf((float) c0, __int_as_float(ea + qq.x), acc[nt][0]);
                acc[nt][1] = fmaf((float) c1, __int_as_float(ea + qq.y), acc[nt][1]);
                acc[nt][2] = fmaf((float) c2, __int_as_float(eb + qq.x), acc[nt][2]);
                acc[nt][3] = fmaf((float) c3, __int_as_float(eb + qq.y), acc[nt][3]);
            }
        }
        // rows ra (c0, c1) and ra + 8 (c2, c3); columns nt*8 + tg*2 + {0, 1}: query nt / 4, head (nt % 4)*8 + ..
#pragma unroll
        for (int tq = 0; tq < QT; ++tq) {
            float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float* wh = ws + tq * 32 + u * 8 + tg * 2;
                const float* av = acc[tq * 4 + u];
                s0 += fmaxf(av[0], 0.0f) * wh[0] + fmaxf(av[1], 0.0f) * wh[1];
                s1 += fmaxf(av[2], 0.0f) * wh[0] + fmaxf(av[3], 0.0f) * wh[1];
            }
            s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
            s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 2);
            const int t = t0 + tq;
            if (tg == 0 && t < T) {
                float* o = out + (long long) t * out_stride;
                const int ia = i0 + ra, ib = ia + 8;
                if (ia < n) o[ia] = pos_of(ia, tq) >= 0 ? s0 : -INFINITY;
                if (ib < n) o[ib] = pos_of(ib, tq) >= 0 ? s1 : -INFINITY;
            }
        }
#endif
        __syncthreads();   // (the next tile's rows over these)
    }
#elif defined(MAYA_USE_HIP)
    __builtin_trap();   // (index_score takes it on CUDA devices of compute capability 8.0 and up, and RDNA 3, alone)
#else
    __trap();
#endif
}
template <int QT>
constexpr size_t index_tc_smem() { return (size_t) (128 + QT * 32) * (128 + 16) + (size_t) (128 + QT * 32) * 4 * 4; }
template <int QT>
void index_tc_launch(int gx, int gy, cudaStream_t s, const float* q, const float* w, const uint8_t* kp, int heads, int n,
                     int T, const int* cand, int cand_stride, int blk, const Rows& lim, float* out, long long out_stride,
                     int ntiles) {
    pdl_launch(index_score_tc_kernel<QT>, dim3(gx, gy), 256, index_tc_smem<QT>(), s, q, w, kp, heads, n, T, cand, cand_stride, blk,
               lim, out, out_stride, ntiles);
}

// a thread a position: its key row (KF: kKvFp4p packed, or BF16) against every head's query (shared memory), relu,
// weighted sum
template <int HD, int KF>
__global__ void __launch_bounds__(kThreads) index_score_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                                               const uint8_t* __restrict__ kc,
                                                               KeyRows k_rows, int use_rows, int heads,
                                                               int n,
                                                               const int* __restrict__ cand, int cand_stride, int blk,
                                                               Rows lim, float* __restrict__ out,
                                                               long long out_stride, int i0 = 0) {
    pdl_wait();
    pdl_trigger();
    extern __shared__ float qs[];   // heads * HD, then heads weights
    const int t = blockIdx.y;
    const uint8_t* const kb = use_rows ? (const uint8_t*) k_rows.p[t] : kc;   // (#1743: a row's keys, by value)
    for (int i = threadIdx.x; i < heads * HD; i += blockDim.x) qs[i] = q[(size_t) t * heads * HD + i];
    for (int i = threadIdx.x; i < heads; i += blockDim.x) qs[heads * HD + i] = w[(size_t) t * 64 + i];
    __syncthreads();
    const int i = i0 + blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float* o = out + (long long) t * out_stride;
    int ln, lk;
    rows_at(lim, t, ln, lk);
    int p = i;
    if (cand != nullptr) {
        if (i >= lk * blk) {
            o[i] = -INFINITY;
            return;
        }
        p = cand[(size_t) t * cand_stride + i / blk] * blk + i % blk;
    }
    if (p >= ln) {
        o[i] = -INFINITY;
        return;
    }
    const int pk = tree_remap_key(lim, t, p);
    const uint8_t* kr = kb + (size_t) pk * kv_row_bytes(KF, HD);
    float acc[32];
#pragma unroll
    for (int h = 0; h < 32; ++h) acc[h] = 0.0f;
#pragma unroll 2
    for (int c = 0; c < HD; c += 8) {
        float kv[8];
        if (KF == kKvFp4p) {   // 8 codes in 4 bytes, the group's power-of-two scale: the values the finish rounded to
            const uint32_t cw = *(const uint32_t*) (kr + c / 2);
            const float ks = ue8m0_val(kr[HD / 2 + c / 32]);
#pragma unroll
            for (int x = 0; x < 8; ++x) kv[x] = e2m1_val14(cw >> (4 * x)) * 16384.0f * ks;   // (any 2^k: exact)
        } else {
            const uint4 raw = *(const uint4*) (kr + c * 2);
            const uint16_t* b = (const uint16_t*) &raw;
#pragma unroll
            for (int x = 0; x < 8; ++x) kv[x] = bf16f(b[x]);
        }
#pragma unroll
        for (int h = 0; h < 32; ++h) {
            if (h >= heads) break;
            const float* qh = qs + h * HD + c;
#pragma unroll
            for (int x = 0; x < 8; ++x) acc[h] += qh[x] * kv[x];
        }
    }
    float s = 0.0f;
#pragma unroll
    for (int h = 0; h < 32; ++h) {
        if (h >= heads) break;
        s += fmaxf(acc[h], 0.0f) * qs[heads * HD + h];
    }
    o[i] = s;
}

#if defined(MAYA_USE_HIP)
template <int HD>
__global__ void __launch_bounds__(kThreads) index_score_sdot4_kernel(
    const float* __restrict__ q, const float* __restrict__ w, const uint8_t* __restrict__ kc, int heads, int n,
    const int* __restrict__ cand, int cand_stride, int blk, Rows lim, float* __restrict__ out, long long out_stride) {
    pdl_wait();
    pdl_trigger();
    constexpr int NB = HD / 32;
    extern __shared__ int32_t sdot_smem[];   // qs_i32[heads * NB * 8], q_sc[heads * NB], ws[heads]
    int32_t* qs_i32 = sdot_smem;
    float* q_sc = (float*) (qs_i32 + heads * NB * 8);
    float* ws = q_sc + heads * NB;
    const int t = blockIdx.y;
    const int g8 = threadIdx.x >> 3, lane8 = threadIdx.x & 7;
    for (int blk_id = g8; blk_id < heads * NB; blk_id += (kThreads >> 3)) {
        const int h = blk_id / NB, b = blk_id % NB;
        const float4 v = *(const float4*) (q + ((size_t) t * heads + h) * HD + b * 32 + lane8 * 4);
        float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        for (int o = 4; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor(a, o));
        const bool nz = a >= 1.17549435e-38f;
        const int e = nz ? (int) ((__float_as_uint(a) >> 23) & 0xffu) - 126 : 0;
        const float sc = __int_as_float((127 + 4 - e) << 23);
        const uint32_t b0 = (uint8_t) (int8_t) __float2int_rn(v.x * sc);
        const uint32_t b1 = (uint8_t) (int8_t) __float2int_rn(v.y * sc);
        const uint32_t b2 = (uint8_t) (int8_t) __float2int_rn(v.z * sc);
        const uint32_t b3 = (uint8_t) (int8_t) __float2int_rn(v.w * sc);
        qs_i32[blk_id * 8 + lane8] = (int32_t) (b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
        if (lane8 == 0) q_sc[blk_id] = nz ? __int_as_float((127 + e - 4) << 23) : 0.0f;
    }
    if (threadIdx.x < heads) ws[threadIdx.x] = w[(size_t) t * 64 + threadIdx.x];
    __syncthreads();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float* o = out + (long long) t * out_stride;
    int ln, lk;
    rows_at(lim, t, ln, lk);
    int p = i;
    if (cand != nullptr) {
        if (i >= lk * blk) {
            o[i] = -INFINITY;
            return;
        }
        p = cand[(size_t) t * cand_stride + i / blk] * blk + i % blk;
    }
    if (p >= ln) {
        o[i] = -INFINITY;
        return;
    }
    const uint8_t* kr = kc + (size_t) p * kv_row_bytes(kKvFp4p, HD);
    float acc[32];
#pragma unroll
    for (int h = 0; h < 32; ++h) acc[h] = 0.0f;
    static constexpr int8_t e2m1_lut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        const uint4 kw = *(const uint4*) (kr + b * 16);
        const uint32_t words[4] = {kw.x, kw.y, kw.z, kw.w};
        int32_t k_i32[8];
#pragma unroll
        for (int w_idx = 0; w_idx < 4; ++w_idx) {
            const uint32_t cw = words[w_idx];
            k_i32[w_idx * 2 + 0] = (int32_t) (
                ((uint32_t) (uint8_t) e2m1_lut[cw & 15u]) |
                (((uint32_t) (uint8_t) e2m1_lut[(cw >> 4) & 15u]) << 8) |
                (((uint32_t) (uint8_t) e2m1_lut[(cw >> 8) & 15u]) << 16) |
                (((uint32_t) (uint8_t) e2m1_lut[(cw >> 12) & 15u]) << 24));
            k_i32[w_idx * 2 + 1] = (int32_t) (
                ((uint32_t) (uint8_t) e2m1_lut[(cw >> 16) & 15u]) |
                (((uint32_t) (uint8_t) e2m1_lut[(cw >> 20) & 15u]) << 8) |
                (((uint32_t) (uint8_t) e2m1_lut[(cw >> 24) & 15u]) << 16) |
                (((uint32_t) (uint8_t) e2m1_lut[(cw >> 28) & 15u]) << 24));
        }
        const float ks = ue8m0_val(kr[HD / 2 + b]) * 0.5f;
#pragma unroll
        for (int h = 0; h < 32; ++h) {
            if (h >= heads) break;
            const int32_t* qp = qs_i32 + (h * NB + b) * 8;
            int32_t dot = 0;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
#if defined(__gfx906__) || defined(__gfx1030__)
                dot = __builtin_amdgcn_sdot4(qp[u], k_i32[u], dot, false);
#else
                const int32_t qa = qp[u], kb = k_i32[u];
                dot += (int32_t) (int8_t) (qa) * (int32_t) (int8_t) (kb) +
                       (int32_t) (int8_t) (qa >> 8) * (int32_t) (int8_t) (kb >> 8) +
                       (int32_t) (int8_t) (qa >> 16) * (int32_t) (int8_t) (kb >> 16) +
                       (int32_t) (int8_t) (qa >> 24) * (int32_t) (int8_t) (kb >> 24);
#endif
            }
            acc[h] += (float) dot * (q_sc[h * NB + b] * ks);
        }
    }
    float s = 0.0f;
#pragma unroll
    for (int h = 0; h < 32; ++h) {
        if (h >= heads) break;
        s += fmaxf(acc[h], 0.0f) * ws[h];
    }
    o[i] = s;
}
#endif

__device__ __forceinline__ uint32_t ord_key(float f) {
    const uint32_t b = __float_as_uint(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// a block's selection over a sequence of n keys (key(i)): the k-th largest by four 8-bit radix passes, then everything
// above it and the first of its ties - placed by a block-wide scan in sequence order (not by atomics: the same rows, in
// the same order, run after run - the sparse attention sums them in that order).  emit(slot, i) takes pick i to its
// slot: LAYOUT 0 (the indexer's) the ones above the k-th in order, then its ties in order; LAYOUT 1 the picks as one run
// in sequence order (a row segment's candidates for topk_merge).  k < n; returns the k-th key
template <int LAYOUT, class Key, class Emit>
__device__ __forceinline__ uint32_t topk_block(int n, int k, Key key, Emit emit) {
    __shared__ unsigned hist[256];
    __shared__ uint32_t prefix_s, mask_s;
    __shared__ int remaining_s;
    __shared__ int warp_gt[32], warp_eq[32], warp_sel[32];
    __shared__ int base_gt, base_eq, base_sel;
    if (threadIdx.x == 0) {
        prefix_s = 0u;
        mask_s = 0u;
        remaining_s = k;
        base_gt = 0;
        base_eq = 0;
        base_sel = 0;
    }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) hist[i] = 0u;
        __syncthreads();
        const uint32_t prefix = prefix_s, mask = mask_s;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const uint32_t u = key(i);
            if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & 0xffu], 1u);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            const int rem = remaining_s;
            int cum = 0;
            for (int d = 255; d >= 0; --d) {
                const int h = (int) hist[d];
                if (cum + h >= rem) {
                    prefix_s = prefix | ((uint32_t) d << shift);
                    mask_s = mask | (0xffu << shift);
                    remaining_s = rem - cum;
                    break;
                }
                cum += h;
            }
        }
        __syncthreads();
    }
    const uint32_t thr = prefix_s;
    const int remaining = remaining_s;
    const int n_gt = k - remaining;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, nw = (int) blockDim.x >> 5;
    for (int i0 = 0; i0 < n; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        const uint32_t u = i < n ? key(i) : 0u;
        const bool gt = i < n && u > thr, eq = i < n && u == thr;
        const unsigned mg = __ballot_sync(0xffffffffu, gt), me = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) {
            warp_gt[wp] = __popc(mg);
            warp_eq[wp] = __popc(me);
        }
        __syncthreads();
        int bg = base_gt, be = base_eq, tg = 0, te = 0;
        for (int w = 0; w < nw; ++w) {
            if (w < wp) {
                bg += warp_gt[w];
                be += warp_eq[w];
            }
            tg += warp_gt[w];
            te += warp_eq[w];
        }
        const unsigned below = (1u << lane) - 1u;
        const int e = be + __popc(me & below);   // (this one's place among the ties)
        if constexpr (LAYOUT == 0) {
            int slot = -1;
            if (gt) slot = bg + __popc(mg & below);
            else if (eq && e < remaining) slot = n_gt + e;
            if (slot >= 0) emit(slot, i);
            __syncthreads();
        } else {
            const bool sel = gt || (eq && e < remaining);
            const unsigned ms = __ballot_sync(0xffffffffu, sel);
            if (lane == 0) warp_sel[wp] = __popc(ms);
            __syncthreads();
            int bs = base_sel, ts = 0;
            for (int w = 0; w < nw; ++w) {
                if (w < wp) bs += warp_sel[w];
                ts += warp_sel[w];
            }
            if (sel) emit(bs + __popc(ms & below), i);
            __syncthreads();
            if (threadIdx.x == 0) base_sel += ts;
        }
        if (threadIdx.x == 0) {
            base_gt += tg;
            base_eq += te;
        }
        __syncthreads();
    }
    return thr;
}

// a block a row: fast 2-DRAM-pass 11-bit MSB filter + in-smem radix refinement (bit-exact with the 4-pass fallback)
__global__ void __launch_bounds__(1024) topk_kernel(const float* __restrict__ vals, long long stride, Rows r,
                                                    const int* __restrict__ cand, int cand_stride, int blk,
                                                    int* __restrict__ out, int out_stride) {
    pdl_wait();
    pdl_trigger();
    constexpr int kCandCap = 3072;
    __shared__ unsigned hist[2048];
    __shared__ uint32_t cand_u[kCandCap];
    __shared__ int cand_i[kCandCap];
    __shared__ uint32_t prefix_s, mask_s, b_thr_s;
    __shared__ int remaining_s, n_cand_s;
    __shared__ int cnt_gt, cnt_eq;
    __shared__ int wgt[32], weq[32];
    const int t = blockIdx.x;
    int n, k;
    rows_at(r, t, n, k);
    vals += (long long) t * stride;
    out += (size_t) t * out_stride;
    const int* cd = cand != nullptr ? cand + (size_t) t * cand_stride : nullptr;
    if (n <= 0) return;
    if (k >= n) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const int lp = cd != nullptr ? cd[i / blk] * blk + i % blk : i;
            out[i] = tree_remap_key(r, t, lp);
        }
        return;
    }
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const unsigned below = (1u << lane) - 1u;

    // Pass 1: 11-bit MSB histogram (2048 buckets) with vectorized float4 loads when 16-byte aligned.
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) hist[i] = 0u;
    __syncthreads();
    if ((((uintptr_t) vals) & 15u) == 0u) {
        const int n4 = n >> 2;
        const float4* v4 = reinterpret_cast<const float4*>(vals);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 f = v4[i];
            atomicAdd(&hist[ord_key(f.x) >> 21], 1u);
            atomicAdd(&hist[ord_key(f.y) >> 21], 1u);
            atomicAdd(&hist[ord_key(f.z) >> 21], 1u);
            atomicAdd(&hist[ord_key(f.w) >> 21], 1u);
        }
        for (int i = (n4 << 2) + threadIdx.x; i < n; i += blockDim.x)
            atomicAdd(&hist[ord_key(vals[i]) >> 21], 1u);
    } else {
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            atomicAdd(&hist[ord_key(vals[i]) >> 21], 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int cum = 0;
        for (int d = 2047; d >= 0; --d) {
            const int h = (int) hist[d];
            if (cum + h >= k) {
                b_thr_s = (uint32_t) d;
                prefix_s = (uint32_t) d << 21;
                mask_s = 0xFFE00000u;
                remaining_s = k - cum;
                n_cand_s = cum + h;
                break;
            }
            cum += h;
        }
        cnt_gt = 0;
        cnt_eq = 0;
    }
    __syncthreads();

    const int n_cand = n_cand_s;
    if (n_cand <= kCandCap) {
        // Fast 2-pass path: collect all elements with (ord_key >> 21) >= b_thr in exact ascending index order,
        // refine exact threshold in shared memory (0 extra DRAM reads), then emit in exact ascending index order.
        const uint32_t b_thr = b_thr_s;
        for (int i0 = 0; i0 < n; i0 += blockDim.x) {
            const int i = i0 + threadIdx.x;
            const uint32_t u = i < n ? ord_key(vals[i]) : 0u;
            const bool keep = i < n && (u >> 21) >= b_thr;
            const unsigned bk = __ballot_sync(0xffffffffu, keep);
            if (lane == 0) wgt[wid] = __popc(bk);
            __syncthreads();
            if (wid == 0) {
                const int g0 = lane < nw ? wgt[lane] : 0;
                int gs = g0;
                for (int o = 1; o < 32; o <<= 1) {
                    const int a = __shfl_up_sync(0xffffffffu, gs, o);
                    if (lane >= o) gs += a;
                }
                if (lane < nw) wgt[lane] = cnt_gt + gs - g0;
                __syncwarp();
                if (lane == 31) cnt_gt += gs;
            }
            __syncthreads();
            if (keep) {
                const int slot = wgt[wid] + __popc(bk & below);
                cand_u[slot] = u;
                cand_i[slot] = i;
            }
            __syncthreads();
        }
        // Refine lower 21 bits purely in shared memory (11-bit pass @ shift 10, 10-bit pass @ shift 0).
        const int shifts[2] = {10, 0};
        const int nbs[2] = {2048, 1024};
        for (int p = 0; p < 2; ++p) {
            const int shift = shifts[p], nb = nbs[p];
            const uint32_t bmask = (uint32_t) (nb - 1);
            for (int i = threadIdx.x; i < nb; i += blockDim.x) hist[i] = 0u;
            __syncthreads();
            const uint32_t prefix = prefix_s, mask = mask_s;
            for (int i = threadIdx.x; i < n_cand; i += blockDim.x) {
                const uint32_t u = cand_u[i];
                if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & bmask], 1u);
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                const int rem = remaining_s;
                int cum = 0;
                for (int d = nb - 1; d >= 0; --d) {
                    const int h = (int) hist[d];
                    if (cum + h >= rem) {
                        prefix_s = prefix | ((uint32_t) d << shift);
                        mask_s = mask | (bmask << shift);
                        remaining_s = rem - cum;
                        break;
                    }
                    cum += h;
                }
            }
            __syncthreads();
        }
        const uint32_t thr = prefix_s;
        const int remaining = remaining_s;
        const int n_gt = k - remaining;
        if (threadIdx.x == 0) { cnt_gt = 0; cnt_eq = 0; }
        __syncthreads();
        for (int i0 = 0; i0 < n_cand; i0 += blockDim.x) {
            const int i = i0 + threadIdx.x;
            const uint32_t u = i < n_cand ? cand_u[i] : 0u;
            const bool gt = i < n_cand && u > thr, eq = i < n_cand && u == thr;
            const unsigned bg = __ballot_sync(0xffffffffu, gt), be = __ballot_sync(0xffffffffu, eq);
            if (lane == 0) { wgt[wid] = __popc(bg); weq[wid] = __popc(be); }
            __syncthreads();
            if (wid == 0) {
                const int g0 = lane < nw ? wgt[lane] : 0, e0 = lane < nw ? weq[lane] : 0;
                int gs = g0, es = e0;
                for (int o = 1; o < 32; o <<= 1) {
                    const int a = __shfl_up_sync(0xffffffffu, gs, o), b = __shfl_up_sync(0xffffffffu, es, o);
                    if (lane >= o) { gs += a; es += b; }
                }
                if (lane < nw) {
                    wgt[lane] = cnt_gt + gs - g0;
                    weq[lane] = cnt_eq + es - e0;
                }
                __syncwarp();
                if (lane == 31) { cnt_gt += gs; cnt_eq += es; }
            }
            __syncthreads();
            int slot = -1;
            if (gt) slot = wgt[wid] + __popc(bg & below);
            else if (eq) {
                const int e = weq[wid] + __popc(be & below);
                if (e < remaining) slot = n_gt + e;
            }
            if (slot >= 0) {
                const int idx = cand_i[i];
                const int lp = cd != nullptr ? cd[idx / blk] * blk + idx % blk : idx;
                out[slot] = tree_remap_key(r, t, lp);
            }
            __syncthreads();
        }
        return;
    }

    // Fallback for degenerate rows with >kCandCap ties in the threshold 11-bit bucket: refine lower 21 bits directly.
    {
        const int shifts[2] = {10, 0};
        const int nbs[2] = {2048, 1024};
        for (int p = 0; p < 2; ++p) {
            const int shift = shifts[p], nb = nbs[p];
            const uint32_t bmask = (uint32_t) (nb - 1);
            for (int i = threadIdx.x; i < nb; i += blockDim.x) hist[i] = 0u;
            __syncthreads();
            const uint32_t prefix = prefix_s, mask = mask_s;
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                const uint32_t u = ord_key(vals[i]);
                if ((u & mask) == prefix) atomicAdd(&hist[(u >> shift) & bmask], 1u);
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                const int rem = remaining_s;
                int cum = 0;
                for (int d = nb - 1; d >= 0; --d) {
                    const int h = (int) hist[d];
                    if (cum + h >= rem) {
                        prefix_s = prefix | ((uint32_t) d << shift);
                        mask_s = mask | (bmask << shift);
                        remaining_s = rem - cum;
                        break;
                    }
                    cum += h;
                }
            }
            __syncthreads();
        }
    }
    const uint32_t thr = prefix_s;
    const int remaining = remaining_s;
    const int n_gt = k - remaining;
    for (int i0 = 0; i0 < n; i0 += blockDim.x) {
        const int i = i0 + threadIdx.x;
        const uint32_t u = i < n ? ord_key(vals[i]) : 0u;
        const bool gt = i < n && u > thr, eq = i < n && u == thr;
        const unsigned bg = __ballot_sync(0xffffffffu, gt), be = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) {
            wgt[wid] = __popc(bg);
            weq[wid] = __popc(be);
        }
        __syncthreads();
        if (wid == 0) {
            const int g0 = lane < nw ? wgt[lane] : 0, e0 = lane < nw ? weq[lane] : 0;
            int gs = g0, es = e0;
            for (int o = 1; o < 32; o <<= 1) {
                const int a = __shfl_up_sync(0xffffffffu, gs, o), b = __shfl_up_sync(0xffffffffu, es, o);
                if (lane >= o) {
                    gs += a;
                    es += b;
                }
            }
            if (lane < nw) {
                wgt[lane] = cnt_gt + gs - g0;
                weq[lane] = cnt_eq + es - e0;
            }
            __syncwarp();
            if (lane == 31) {
                cnt_gt += gs;
                cnt_eq += es;
            }
        }
        __syncthreads();
        int slot = -1;
        if (gt) slot = wgt[wid] + __popc(bg & below);
        else if (eq) {
            const int e = weq[wid] + __popc(be & below);
            if (e < remaining) slot = n_gt + e;
        }
        if (slot >= 0) {
            const int lp = cd != nullptr ? cd[i / blk] * blk + i % blk : i;
            out[slot] = tree_remap_key(r, t, lp);
        }
        __syncthreads();
    }
}

// a few rows of many positions (a decode window's): each row in P segments, a block each - its own top k, in position
// order (every one of the row's picks in it is among them: fewer than k of the row's lie above the row's k-th value,
// and its ties there are the segment's first) - then a block a row over the segments' runs, in position order too: the
// picks and the order topk_kernel gives, a row's passes spread over P blocks instead of one
__global__ void __launch_bounds__(1024) topk_seg_kernel(const float* __restrict__ vals, long long stride, Rows r, int P,
                                                        int K, float* __restrict__ sv, int* __restrict__ si,
                                                        int* __restrict__ sn, uint32_t* __restrict__ sk) {
    pdl_wait();
    pdl_trigger();
    const int p = blockIdx.x, t = blockIdx.y;
    int n, k;
    rows_at(r, t, n, k);
    if (n <= 0 || k >= n) return;   // (the merge takes the whole row)
    vals += (long long) t * stride;
    const int S = (n + P - 1) / P, lo = p * S, ns = max(0, min(n, lo + S) - lo);
    float* cv = sv + ((size_t) t * P + p) * K;
    int* ci = si + ((size_t) t * P + p) * K;
    if (ns <= k) {   // (all of it: no floor)
        for (int i = threadIdx.x; i < ns; i += blockDim.x) cv[i] = vals[lo + i], ci[i] = lo + i;
        if (threadIdx.x == 0) sn[t * P + p] = ns, sk[t * P + p] = 0u;
        return;
    }
    const uint32_t kth = topk_block<1>(ns, k, [&](int i) { return ord_key(vals[lo + i]); },
                                       [&](int slot, int i) { cv[slot] = vals[lo + i], ci[slot] = lo + i; });
    if (threadIdx.x == 0) sn[t * P + p] = k, sk[t * P + p] = kth;   // (the row's k-th is at least the segment's)
}
// the merge: only the segments' picks at or above the largest segment's k-th (the row's k-th is at least that) - into
// shared memory in position order, then topk_block over them (all of the candidates when more than kMergeCap pass: with
// 16K-position segments ~3% of a row pass, 8192 of them past 256K positions).  The cap a device takes leaves 4 KB of
// its shared memory a block for the kernel's own (~2 KB: its offsets, topk_block's histogram): 64 KB a block (AMD,
// Turing) gives 7680, 96 KB+ the full 8192 - 8192 x 8 bytes on a 64 KB device failed the launch ("invalid argument"
// from 32,768 positions on, the first rows long enough for the segments).  A smaller cap only sends rows with more
// candidates to the all-candidates way: the same picks.
constexpr int kMergeCap = kTopkMergeCapMax;
__global__ void __launch_bounds__(1024) topk_merge_kernel(Rows r, int P, int K, const float* __restrict__ sv,
                                                          const int* __restrict__ si, const int* __restrict__ sn,
                                                          const uint32_t* __restrict__ sk, const int* __restrict__ cand,
                                                          int cand_stride, int blk, int* __restrict__ out,
                                                          int out_stride, int cap) {
    pdl_wait();
    pdl_trigger();
    __shared__ int off[kTopkSegMax + 1];
    __shared__ uint32_t floor_s;
    extern __shared__ __align__(16) uint8_t merge_smem[];   // [cap] values, then [cap] positions
    float* mv = (float*) merge_smem;
    int* mi = (int*) (merge_smem + (size_t) cap * 4);
    __shared__ int warp_n[32], base_n;
    const int t = blockIdx.x;
    int n, k;
    rows_at(r, t, n, k);
    out += (size_t) t * out_stride;
    const int* cd = cand != nullptr ? cand + (size_t) t * cand_stride : nullptr;
    if (n <= 0) return;
    if (k >= n) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const int lp = cd != nullptr ? cd[i / blk] * blk + i % blk : i;
            out[i] = tree_remap_key(r, t, lp);
        }
        return;
    }
    if (threadIdx.x == 0) {
        off[0] = 0;
        uint32_t f = 0u;
        for (int p = 0; p < P; ++p) {
            off[p + 1] = off[p] + sn[t * P + p];
            f = max(f, sk[t * P + p]);
        }
        floor_s = f;
        base_n = 0;
    }
    __syncthreads();
    const float* cv = sv + (size_t) t * P * K;
    const int* ci = si + (size_t) t * P * K;
    const uint32_t fl = floor_s;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, nw = (int) blockDim.x >> 5;
    bool fits = true;
    for (int p = 0; p < P && fits; ++p) {   // (each segment's run in order, the passing ones packed in order)
        const int c = off[p + 1] - off[p];
        for (int j0 = 0; j0 < c; j0 += blockDim.x) {
            const int j = j0 + threadIdx.x;
            const float x = j < c ? cv[(size_t) p * K + j] : 0.0f;
            const bool keep = j < c && ord_key(x) >= fl;
            const unsigned m = __ballot_sync(0xffffffffu, keep);
            if (lane == 0) warp_n[wp] = __popc(m);
            __syncthreads();
            int b = base_n, tot = 0;
            for (int w = 0; w < nw; ++w) {
                if (w < wp) b += warp_n[w];
                tot += warp_n[w];
            }
            const int at = b + __popc(m & ((1u << lane) - 1u));
            if (keep && at < cap) mv[at] = x, mi[at] = ci[(size_t) p * K + j];
            __syncthreads();
            if (threadIdx.x == 0) base_n += tot;
            __syncthreads();
            if (base_n > cap) {
                fits = false;
                break;
            }
        }
    }
    if (fits) {
        topk_block<0>(base_n, k, [&](int i) { return ord_key(mv[i]); }, [&](int slot, int i) {
            const int x = mi[i];
            const int lp = cd != nullptr ? cd[x / blk] * blk + x % blk : x;
            out[slot] = tree_remap_key(r, t, lp);
        });
        return;
    }
    auto at = [&](int i) {   // (all of them: candidate i in segment p's run, from off[p])
        int lo = 0, hi = P;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (off[mid] <= i) lo = mid;
            else hi = mid;
        }
        return (size_t) lo * K + (i - off[lo]);
    };
    topk_block<0>(off[P], k, [&](int i) { return ord_key(cv[at(i)]); }, [&](int slot, int i) {
        const int x = ci[at(i)];
        const int lp = cd != nullptr ? cd[x / blk] * blk + x % blk : x;
        out[slot] = tree_remap_key(r, t, lp);
    });
}

__global__ void block_max_kernel(const float* __restrict__ score, long long stride, Rows r, int blk,
                                 float* __restrict__ bm, long long bm_stride) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.y;
    int n, k_;
    rows_at(r, t, n, k_);
    const int nb = (n + blk - 1) / blk;
    if (blk == 8) {
        // Coalesced float4 fast path: each thread loads 4 contiguous floats (half a block), then warp-shuffle reduces.
        const int half_b = blockIdx.x * blockDim.x + threadIdx.x;
        const int b = half_b >> 1;
        const int p0 = half_b << 2;
        const float* row = score + (long long) t * stride;
        float m = -INFINITY;
        if (p0 + 4 <= n && (((uintptr_t) (row + p0)) & 15u) == 0u) {
            const float4 f = *reinterpret_cast<const float4*>(row + p0);
            m = fmaxf(fmaxf(f.x, f.y), fmaxf(f.z, f.w));
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int p = p0 + j;
                if (p < n) m = fmaxf(m, row[p]);
            }
        }
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        if ((half_b & 1) == 0 && b < nb) {
            if (b == (n - 1) / 8) m = INFINITY;   // the newest position's block is pinned in
            bm[(long long) t * bm_stride + b] = m;
        }
        return;
    }
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= nb) return;
    float m = -INFINITY;
    for (int j = 0; j < blk; ++j) {
        const int p = b * blk + j;
        if (p < n) m = fmaxf(m, score[(long long) t * stride + p]);
    }
    if (b == (n - 1) / blk) m = INFINITY;   // the newest position's block is pinned in
    bm[(long long) t * bm_stride + b] = m;
}

// ---------------------------------------------------------------- sparse attention, a block a (head, query)
constexpr int kAttTile = 64;

// kContig: query t's selected rows are ckv's rows t * sel_stride .. (the scratch of rows decoded once a query) - read
// without sel, a warp's rows of a tile loaded kPre at a time before their dots (0: as the BF16 kernel); the
// arithmetic the same.  kFin (DS4_FIN_FOLD): the block then applies finish_kernel<false>'s code to its own output
// vector (fin)
template <bool kContig, int kPre = 0, bool kFin = false>
__global__ void __launch_bounds__(kThreads) sparse_attn_kernel(const float* __restrict__ q,
                                                               const uint16_t* __restrict__ win,
                                                               const uint16_t* __restrict__ ckv,
                                                               const int* __restrict__ sel, int sel_stride,
                                                               AttnRows ar, const float* __restrict__ sink, int heads,
                                                               int d, float scale, float* __restrict__ out,
                                                               Finish fin = Finish()) {
    pdl_wait();
    pdl_trigger();
    // d == 512: a thread owns 2 output values, a lane 16 of a row's dot
    const int h = blockIdx.x, t = blockIdx.y;
    int n_win, n_sel, w0;
    if (ar.gen) {
        const long long ta = ar.t0 + t, pa = ar.p0 + ta;
        const long long first = max((long long) ar.win - ar.p0, ta + 1);   // the window buffer row of max(0, pa - win + 1)
        w0 = (int) first;
        n_win = (int) (ar.win + ta - first + 1);
        n_sel = ar.R > 0 ? (int) min((long long) ar.kcap, (pa + 1) / ar.R) : 0;
    } else {
        n_win = ar.nwin[t], n_sel = ar.nsel[t], w0 = ar.win0[t];
    }
    const uint16_t* wbase = win + (size_t) w0 * d;
    const int* sl = sel + (size_t) t * sel_stride;
    __shared__ float sc[kAttTile];
    __shared__ const uint16_t* rows[kAttTile];
    __shared__ float m_run_s, tile_scale_s, den_s;
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    // Register-cache each lane's 16 constant query floats (eliminates 2KB SMEM + 16 LDS/row in QK loop).
    const float4* qp = reinterpret_cast<const float4*>(q + ((size_t) t * heads + h) * d + lane * 16);
    float qr[16];
#pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
#if defined(MAYA_USE_HIP)
        const float4 qv = qp[qi];
#else
        const float4 qv = __ldg(qp + qi);
#endif
        qr[qi * 4 + 0] = qv.x;
        qr[qi * 4 + 1] = qv.y;
        qr[qi * 4 + 2] = qv.z;
        qr[qi * 4 + 3] = qv.w;
    }
    if (threadIdx.x == 0) {
        m_run_s = -1e30f;
        den_s = 0.0f;
    }
    __syncthreads();
    float o0 = 0.0f, o1 = 0.0f;
    const int total = n_win + n_sel;
    for (int t0 = 0; t0 < total; t0 += kAttTile) {
        const int nt = min(kAttTile, total - t0);
        if (threadIdx.x < nt) {
            const int j = t0 + threadIdx.x;
            if (j < n_win) {
                int widx = w0 + j;
                if (ar.tree && widx >= ar.win) widx = ar.win + (int) ar.anc[t][widx - ar.win];
                rows[threadIdx.x] = win + (size_t) widx * d;
            } else {
                rows[threadIdx.x] = ckv + (kContig ? (size_t) t * sel_stride + (j - n_win) : (size_t) sl[j - n_win]) * d;
            }
        }
        __syncthreads();
        if (kContig && kPre > 0) {   // the warp's rows of the tile (wp, wp + 8, ..), kPre loads at a time, then dots
#pragma unroll
            for (int k0 = 0; k0 < kAttTile / 8; k0 += (kPre > 0 ? kPre : 1)) {
                uint4 ra[kPre > 0 ? kPre : 1], rb[kPre > 0 ? kPre : 1];
#pragma unroll
                for (int k = 0; k < kPre; ++k) {
                    const int jj = wp + 8 * (k0 + k);
                    if (jj < nt) {
#if defined(MAYA_USE_HIP)
                        ra[k] = *(const uint4*) (rows[jj] + lane * 16);
                        rb[k] = *(const uint4*) (rows[jj] + lane * 16 + 8);
#else
                        ra[k] = __ldg(reinterpret_cast<const uint4*>(rows[jj] + lane * 16));
                        rb[k] = __ldg(reinterpret_cast<const uint4*>(rows[jj] + lane * 16 + 8));
#endif
                    }
                }
#pragma unroll
                for (int k = 0; k < kPre; ++k) {
                    const int jj = wp + 8 * (k0 + k);
                    if (jj < nt) {
                        const uint16_t* pa = (const uint16_t*) &ra[k];
                        const uint16_t* pb = (const uint16_t*) &rb[k];
                        float s = 0.0f;
#pragma unroll
                        for (int x = 0; x < 8; ++x) s += qr[x] * bf16f(pa[x]);
#pragma unroll
                        for (int x = 0; x < 8; ++x) s += qr[8 + x] * bf16f(pb[x]);
                        s = warp_sum(s);
                        if (lane == 0) sc[jj] = s * scale;
                    }
                }
            }
        } else
            for (int jj = wp; jj < nt; jj += kThreads / 32) {
                const uint16_t* rr = rows[jj];
#if defined(MAYA_USE_HIP)
                const uint4 a = *(const uint4*) (rr + lane * 16);
                const uint4 b = *(const uint4*) (rr + lane * 16 + 8);
#else
                const uint4 a = __ldg(reinterpret_cast<const uint4*>(rr + lane * 16));
                const uint4 b = __ldg(reinterpret_cast<const uint4*>(rr + lane * 16 + 8));
#endif
                const uint16_t* pa = (const uint16_t*) &a;
                const uint16_t* pb = (const uint16_t*) &b;
                float s = 0.0f;
#pragma unroll
                for (int x = 0; x < 8; ++x) s += qr[x] * bf16f(pa[x]);
#pragma unroll
                for (int x = 0; x < 8; ++x) s += qr[8 + x] * bf16f(pb[x]);
                s = warp_sum(s);
                if (lane == 0) sc[jj] = s * scale;
            }
        __syncthreads();
        if (wp == 0) {
            float m = -INFINITY;
            for (int j = lane; j < nt; j += 32) m = fmaxf(m, sc[j]);
            m = warp_max(m);
            const float m_old = m_run_s;
            const float m_new = fmaxf(m_old, m);
            float s = 0.0f;
            for (int j = lane; j < nt; j += 32) {
                const float p = expf(sc[j] - m_new);
                sc[j] = p;
                s += p;
            }
            s = warp_sum(s);
            __syncwarp();
            if (lane == 0) {
                tile_scale_s = expf(m_old - m_new);
                den_s = den_s * tile_scale_s + s;
                m_run_s = m_new;
            }
        }
        __syncthreads();
        const float cs = tile_scale_s;
        o0 *= cs;
        o1 *= cs;
        const int c = threadIdx.x * 2;
        int j = 0;
        for (; j + 4 <= nt; j += 4) {
#if defined(MAYA_USE_HIP)
            const uint32_t p0 = *(const uint32_t*) (rows[j + 0] + c);
            const uint32_t p1 = *(const uint32_t*) (rows[j + 1] + c);
            const uint32_t p2 = *(const uint32_t*) (rows[j + 2] + c);
            const uint32_t p3 = *(const uint32_t*) (rows[j + 3] + c);
#else
            const uint32_t p0 = __ldg(reinterpret_cast<const uint32_t*>(rows[j + 0] + c));
            const uint32_t p1 = __ldg(reinterpret_cast<const uint32_t*>(rows[j + 1] + c));
            const uint32_t p2 = __ldg(reinterpret_cast<const uint32_t*>(rows[j + 2] + c));
            const uint32_t p3 = __ldg(reinterpret_cast<const uint32_t*>(rows[j + 3] + c));
#endif
            const float s0 = sc[j + 0], s1 = sc[j + 1], s2 = sc[j + 2], s3 = sc[j + 3];
            o0 += s0 * bf16f((uint16_t) (p0 & 0xffffu));
            o1 += s0 * bf16f((uint16_t) (p0 >> 16));
            o0 += s1 * bf16f((uint16_t) (p1 & 0xffffu));
            o1 += s1 * bf16f((uint16_t) (p1 >> 16));
            o0 += s2 * bf16f((uint16_t) (p2 & 0xffffu));
            o1 += s2 * bf16f((uint16_t) (p2 >> 16));
            o0 += s3 * bf16f((uint16_t) (p3 & 0xffffu));
            o1 += s3 * bf16f((uint16_t) (p3 >> 16));
        }
        for (; j < nt; ++j) {
#if defined(MAYA_USE_HIP)
            const uint32_t pr = *(const uint32_t*) (rows[j] + c);
#else
            const uint32_t pr = __ldg(reinterpret_cast<const uint32_t*>(rows[j] + c));
#endif
            o0 += sc[j] * bf16f((uint16_t) (pr & 0xffffu));
            o1 += sc[j] * bf16f((uint16_t) (pr >> 16));
        }
        __syncthreads();
    }
    const float den = den_s + expf(sink[h] - m_run_s);
    const int c = threadIdx.x * 2;
    float* ov = out + ((size_t) t * heads + h) * d;
    ov[c] = o0 / den;
    ov[c + 1] = o1 / den;
    if (kFin) {   // (DS4_FIN_FOLD) the output vector's finish here: finish_kernel<false>'s vector v = t heads + h
        __syncthreads();
        const long long v = (long long) t * heads + h;
        finish_vec<false>(ov, d, fin, fin.rd > 0 ? fin.pos + (int) (v / fin.vpp) * fin.pos_step : 0,
                          fin.dst != nullptr ? fin.dst + v * fin.dst_stride : nullptr, v);
    }
}

// Clean-room shared-KV 2-head sparse decode attention (d == 512, kContig == true):
// Processes 2 consecutive query heads per CTA so every BF16 KV row is loaded ONCE across both QK and PV,
// halving KV L2/DRAM bandwidth while keeping bit-identical F32 arithmetic per head.
template <bool kFin = false>
__global__ void __launch_bounds__(kThreads)
sparse_attn_mh2_kernel(const float* __restrict__ q, const uint16_t* __restrict__ win,
                       const uint16_t* __restrict__ ckv, int sel_stride, AttnRows ar,
                       const float* __restrict__ sink, int heads, float scale, float* __restrict__ out,
                       Finish fin = Finish()) {
    pdl_wait();
    pdl_trigger();
    constexpr int d = 512;
    const int h0 = static_cast<int>(blockIdx.x) * 2;
    const int h1 = h0 + 1;
    const int t = static_cast<int>(blockIdx.y);
    int n_win, n_sel, w0;
    if (ar.gen) {
        const long long ta = ar.t0 + t, pa = ar.p0 + ta;
        const long long first = max((long long) ar.win - ar.p0, ta + 1);
        w0 = (int) first;
        n_win = (int) (ar.win + ta - first + 1);
        n_sel = ar.R > 0 ? (int) min((long long) ar.kcap, (pa + 1) / ar.R) : 0;
    } else {
        n_win = ar.nwin[t], n_sel = ar.nsel[t], w0 = ar.win0[t];
    }
    const uint16_t* wbase = win + (size_t) w0 * d;
    __shared__ float sc0[kAttTile], sc1[kAttTile];
    __shared__ const uint16_t* rows[kAttTile];
    __shared__ float m_run_s[2], tile_scale_s[2], den_s[2];
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const float4* qp0 = reinterpret_cast<const float4*>(q + ((size_t) t * heads + h0) * d + lane * 16);
    const float4* qp1 = reinterpret_cast<const float4*>(q + ((size_t) t * heads + h1) * d + lane * 16);
    float qr0[16], qr1[16];
#pragma unroll
    for (int qi = 0; qi < 4; ++qi) {
#if defined(MAYA_USE_HIP)
        const float4 qv0 = qp0[qi], qv1 = qp1[qi];
#else
        const float4 qv0 = __ldg(qp0 + qi), qv1 = __ldg(qp1 + qi);
#endif
        qr0[qi * 4 + 0] = qv0.x; qr0[qi * 4 + 1] = qv0.y; qr0[qi * 4 + 2] = qv0.z; qr0[qi * 4 + 3] = qv0.w;
        qr1[qi * 4 + 0] = qv1.x; qr1[qi * 4 + 1] = qv1.y; qr1[qi * 4 + 2] = qv1.z; qr1[qi * 4 + 3] = qv1.w;
    }
    if (threadIdx.x < 2) {
        m_run_s[threadIdx.x] = -1e30f;
        den_s[threadIdx.x] = 0.0f;
    }
    __syncthreads();
    float o0a = 0.0f, o1a = 0.0f, o0b = 0.0f, o1b = 0.0f;
    const int total = n_win + n_sel;
    for (int t0 = 0; t0 < total; t0 += kAttTile) {
        const int nt = min(kAttTile, total - t0);
        if (threadIdx.x < nt) {
            const int j = t0 + threadIdx.x;
            if (j < n_win) {
                int widx = w0 + j;
                if (ar.tree && widx >= ar.win) widx = ar.win + (int) ar.anc[t][widx - ar.win];
                rows[threadIdx.x] = win + (size_t) widx * d;
            } else {
                rows[threadIdx.x] = ckv + ((size_t) t * sel_stride + (j - n_win)) * d;
            }
        }
        __syncthreads();
        // QK: 2-deep load-ahead shared across both heads (half the KV reads!)
#pragma unroll
        for (int k0 = 0; k0 < kAttTile / 8; k0 += 2) {
            uint4 ra[2], rb[2];
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int jj = wp + 8 * (k0 + k);
                if (jj < nt) {
#if defined(MAYA_USE_HIP)
                    ra[k] = *(const uint4*) (rows[jj] + lane * 16);
                    rb[k] = *(const uint4*) (rows[jj] + lane * 16 + 8);
#else
                    ra[k] = __ldg(reinterpret_cast<const uint4*>(rows[jj] + lane * 16));
                    rb[k] = __ldg(reinterpret_cast<const uint4*>(rows[jj] + lane * 16 + 8));
#endif
                }
            }
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int jj = wp + 8 * (k0 + k);
                if (jj < nt) {
                    const uint16_t* pa = reinterpret_cast<const uint16_t*>(&ra[k]);
                    const uint16_t* pb = reinterpret_cast<const uint16_t*>(&rb[k]);
                    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                    for (int x = 0; x < 8; ++x) {
                        const float kv = bf16f(pa[x]);
                        s0 += qr0[x] * kv;
                        s1 += qr1[x] * kv;
                    }
#pragma unroll
                    for (int x = 0; x < 8; ++x) {
                        const float kv = bf16f(pb[x]);
                        s0 += qr0[8 + x] * kv;
                        s1 += qr1[8 + x] * kv;
                    }
                    s0 = warp_sum(s0);
                    s1 = warp_sum(s1);
                    if (lane == 0) {
                        sc0[jj] = s0 * scale;
                        sc1[jj] = s1 * scale;
                    }
                }
            }
        }
        __syncthreads();
        // Online softmax for both heads in parallel on warps 0 and 1.
        if (wp < 2) {
            float* sc = (wp == 0) ? sc0 : sc1;
            float m = -INFINITY;
            for (int j = lane; j < nt; j += 32) m = fmaxf(m, sc[j]);
            m = warp_max(m);
            const float m_old = m_run_s[wp];
            const float m_new = fmaxf(m_old, m);
            float s = 0.0f;
            for (int j = lane; j < nt; j += 32) {
                const float p = expf(sc[j] - m_new);
                sc[j] = p;
                s += p;
            }
            s = warp_sum(s);
            __syncwarp();
            if (lane == 0) {
                tile_scale_s[wp] = expf(m_old - m_new);
                den_s[wp] = den_s[wp] * tile_scale_s[wp] + s;
                m_run_s[wp] = m_new;
            }
        }
        __syncthreads();
        const float cs0 = tile_scale_s[0], cs1 = tile_scale_s[1];
        o0a *= cs0; o1a *= cs0;
        o0b *= cs1; o1b *= cs1;
        const int c = threadIdx.x * 2;
        int j = 0;
        for (; j + 4 <= nt; j += 4) {
#if defined(MAYA_USE_HIP)
            const uint32_t p0 = *(const uint32_t*) (rows[j + 0] + c);
            const uint32_t p1 = *(const uint32_t*) (rows[j + 1] + c);
            const uint32_t p2 = *(const uint32_t*) (rows[j + 2] + c);
            const uint32_t p3 = *(const uint32_t*) (rows[j + 3] + c);
#else
            const uint32_t p0 = __ldg(reinterpret_cast<const uint32_t*>(rows[j + 0] + c));
            const uint32_t p1 = __ldg(reinterpret_cast<const uint32_t*>(rows[j + 1] + c));
            const uint32_t p2 = __ldg(reinterpret_cast<const uint32_t*>(rows[j + 2] + c));
            const uint32_t p3 = __ldg(reinterpret_cast<const uint32_t*>(rows[j + 3] + c));
#endif
            const float v00 = bf16f((uint16_t) (p0 & 0xffffu)), v01 = bf16f((uint16_t) (p0 >> 16));
            const float v10 = bf16f((uint16_t) (p1 & 0xffffu)), v11 = bf16f((uint16_t) (p1 >> 16));
            const float v20 = bf16f((uint16_t) (p2 & 0xffffu)), v21 = bf16f((uint16_t) (p2 >> 16));
            const float v30 = bf16f((uint16_t) (p3 & 0xffffu)), v31 = bf16f((uint16_t) (p3 >> 16));
            o0a += sc0[j + 0] * v00; o0a += sc0[j + 1] * v10; o0a += sc0[j + 2] * v20; o0a += sc0[j + 3] * v30;
            o1a += sc0[j + 0] * v01; o1a += sc0[j + 1] * v11; o1a += sc0[j + 2] * v21; o1a += sc0[j + 3] * v31;
            o0b += sc1[j + 0] * v00; o0b += sc1[j + 1] * v10; o0b += sc1[j + 2] * v20; o0b += sc1[j + 3] * v30;
            o1b += sc1[j + 0] * v01; o1b += sc1[j + 1] * v11; o1b += sc1[j + 2] * v21; o1b += sc1[j + 3] * v31;
        }
        for (; j < nt; ++j) {
#if defined(MAYA_USE_HIP)
            const uint32_t pr = *(const uint32_t*) (rows[j] + c);
#else
            const uint32_t pr = __ldg(reinterpret_cast<const uint32_t*>(rows[j] + c));
#endif
            const float v0 = bf16f((uint16_t) (pr & 0xffffu)), v1 = bf16f((uint16_t) (pr >> 16));
            o0a += sc0[j] * v0; o1a += sc0[j] * v1;
            o0b += sc1[j] * v0; o1b += sc1[j] * v1;
        }
        __syncthreads();
    }
    const float den0 = den_s[0] + expf(sink[h0] - m_run_s[0]);
    const float den1 = den_s[1] + expf(sink[h1] - m_run_s[1]);
    const int c = threadIdx.x * 2;
    float* ov0 = out + ((size_t) t * heads + h0) * d;
    float* ov1 = out + ((size_t) t * heads + h1) * d;
    ov0[c] = o0a / den0; ov0[c + 1] = o1a / den0;
    ov1[c] = o0b / den1; ov1[c + 1] = o1b / den1;
    if (kFin) {
        __syncthreads();
        const long long v0 = (long long) t * heads + h0;
        finish_vec<false>(ov0, d, fin, fin.rd > 0 ? fin.pos + (int) (v0 / fin.vpp) * fin.pos_step : 0,
                          fin.dst != nullptr ? fin.dst + v0 * fin.dst_stride : nullptr, v0);
        __syncthreads();
        const long long v1 = (long long) t * heads + h1;
        finish_vec<false>(ov1, d, fin, fin.rd > 0 ? fin.pos + (int) (v1 / fin.vpp) * fin.pos_step : 0,
                          fin.dst != nullptr ? fin.dst + v1 * fin.dst_stride : nullptr, v1);
    }
}

// ---------------------------------------------------------------- sparse attention over the packed compressed rows
// G heads of one query a block (8 / G warps a head): each pass stages 16 of a tile's rows in shared memory as BF16
// (the window's rows as they are; the packed rows decoded - exact in BF16), once for all G heads, through one 16-byte
// load a thread.  Each head's arithmetic is sparse_attn_kernel's, operation for operation: its tiles of 64 rows, its
// dots by a warp's lanes (16 values each, in order) and the same butterfly, its softmax by one warp the same way, each
// output value's weighted sum by the same thread in row order - the same bits for any G.
constexpr int kStage = 16;   // rows a pass stages (a thread: 32 values of one)

// values part * 32 .. + 32 of a packed compressed row (kKvFp4, 512 values) as BF16 into dst[0 .. 4) (exact: the
// values are E2M1 times an E4M3 scale)
__device__ __forceinline__ void unpack32_from(uint4 cw, uint16_t sc, uint4* dst) {
    const float k0 = e4m3_value((uint8_t) (sc & 0xffu)) * 16384.0f;
    const float k1 = e4m3_value((uint8_t) (sc >> 8)) * 16384.0f;
    const uint32_t wv[4] = {cw.x, cw.y, cw.z, cw.w};
    uint32_t o[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {   // values 2i, 2i + 1 (the low and the high nibble of byte i)
        const uint32_t b = wv[i >> 2] >> (8 * (i & 3));
        const float ks = i < 8 ? k0 : k1;
        const float lo = e2m1_val14(b) * ks, hi = e2m1_val14(b >> 4) * ks;   // (exact: their BF16 bits)
        o[i] = (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u);
    }
    dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
    dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
    dst[2] = make_uint4(o[8], o[9], o[10], o[11]);
    dst[3] = make_uint4(o[12], o[13], o[14], o[15]);
}
__device__ __forceinline__ void unpack32(const uint8_t* rr, int part, uint4* dst) {
    const uint4 cw = *(const uint4*) (rr + part * 16);   // 32 codes, two scale groups
    const uint16_t sc = (uint16_t) rr[256 + part * 2] | ((uint16_t) rr[256 + part * 2 + 1] << 8);
    unpack32_from(cw, sc, dst);
}
// unpack32's dst[k] alone (values part * 32 + k * 8 .. + 8) from its 4 code bytes cw = rr[part * 16 + k * 4 ..] and
// its scale byte sb = rr[256 + part * 2 + k / 2]: the same values, bit for bit
__device__ __forceinline__ uint4 unpack8(uint32_t cw, uint32_t sb) {
    const float ks = e4m3_value((uint8_t) sb) * 16384.0f;
    uint32_t o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = cw >> (8 * i);
        const float lo = e2m1_val14(b) * ks, hi = e2m1_val14(b >> 4) * ks;
        o[i] = (__float_as_uint(lo) >> 16) | (__float_as_uint(hi) & 0xffff0000u);
    }
    return make_uint4(o[0], o[1], o[2], o[3]);
}

// a few queries' attention (a decode step, a short window): the rows each query selects decoded once to BF16 rows -
// out[t * cap + i] = ckv[sel[t][i]] for i < the query's n_sel - for the BF16 kernel reading them in place (once a
// query, not once a head)
__global__ void __launch_bounds__(kThreads) unpack_sel_kernel(const uint8_t* __restrict__ ckv,
                                                              const int* __restrict__ sel, int sel_stride, AttnRows ar,
                                                              int cap, uint16_t* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.y, i = blockIdx.x * kStage + (int) (threadIdx.x >> 4), part = threadIdx.x & 15;
    int n_sel;
    if (ar.gen) {
        const long long pa = ar.p0 + ar.t0 + t;
        n_sel = ar.R > 0 ? (int) min((long long) ar.kcap, (pa + 1) / ar.R) : 0;
    } else {
        n_sel = ar.nsel[t];
    }
    if (i >= n_sel) return;
    const size_t r = (size_t) t * cap + i;
    unpack32(ckv + (size_t) sel[(size_t) t * sel_stride + i] * kv_row_bytes(kKvFp4, 512), part, (uint4*) (out + r * 512 + part * 32));
}
// (DS4_MULTI_ATTN) the same for rows of several conversations: row t's selection from its own cache c.ckv[t]
__global__ void __launch_bounds__(kThreads) unpack_sel_rows_kernel(const AttnCkv c, const int* __restrict__ sel,
                                                                   int sel_stride, AttnRows ar, int cap,
                                                                   uint16_t* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.y, i = blockIdx.x * kStage + (int) (threadIdx.x >> 4), part = threadIdx.x & 15;
    if (i >= ar.nsel[t]) return;
    const size_t r = (size_t) t * cap + i;
    unpack32((const uint8_t*) c.ckv[t] + (size_t) sel[(size_t) t * sel_stride + i] * kv_row_bytes(kKvFp4, 512), part,
             (uint4*) (out + r * 512 + part * 32));
}

// Permute 16-byte vectors within each row. Both staging and consuming accesses
// use this bijection; values, reduction order and the LDS footprint are unchanged.
template <bool Swizzle>
__device__ __forceinline__ int attn_tile_offset(int row, int col) {
    if constexpr (Swizzle) {
        const int v = col >> 3;
        const int p = ((v >> 2) | ((v & 3) << 4)) ^ ((v & 3) << 1);
        return row * 512 + p * 8 + (col & 7);
    }
    return row * 512 + col;
}

template <int G, bool Swizzle = false>
__global__ void __launch_bounds__(kThreads) sparse_attn_packed_kernel(const float* __restrict__ q,
                                                                      const uint16_t* __restrict__ win,
                                                                      const uint8_t* __restrict__ ckv,
                                                                      const int* __restrict__ sel, int sel_stride,
                                                                      AttnRows ar, const float* __restrict__ sink,
                                                                      int heads, float scale, float* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
    constexpr int d = 512, W = 8 / G;   // (kThreads / 32 warps)
    const int hb = blockIdx.x * G, t = blockIdx.y;
    int n_win, n_sel, w0;
    if (ar.gen) {
        const long long ta = ar.t0 + t, pa = ar.p0 + ta;
        const long long first = max((long long) ar.win - ar.p0, ta + 1);
        w0 = (int) first;
        n_win = (int) (ar.win + ta - first + 1);
        n_sel = ar.R > 0 ? (int) min((long long) ar.kcap, (pa + 1) / ar.R) : 0;
    } else {
        n_win = ar.nwin[t], n_sel = ar.nsel[t], w0 = ar.win0[t];
    }
    const uint16_t* wbase = win + (size_t) w0 * d;
    const int* sl = sel + (size_t) t * sel_stride;
    const size_t crow = kv_row_bytes(kKvFp4, d);
    __shared__ __align__(16) uint16_t tile[kStage * d];
    __shared__ float sc[G][kAttTile];
    __shared__ const uint8_t* rows[kAttTile];
    __shared__ float m_run_s[G], tile_scale_s[G], den_s[G];
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, gw = wp / W, wr = wp % W;
    float qr[16];   // this lane's 16 values of its warp's head
#pragma unroll
    for (int x = 0; x < 16; ++x) qr[x] = q[((size_t) t * heads + hb + gw) * d + lane * 16 + x];
    if (threadIdx.x < G) {
        m_run_s[threadIdx.x] = -1e30f;
        den_s[threadIdx.x] = 0.0f;
    }
    float o0[G], o1[G];
#pragma unroll
    for (int g = 0; g < G; ++g) o0[g] = o1[g] = 0.0f;
    const int c = threadIdx.x * 2;
    const int sr = threadIdx.x >> 4, part = threadIdx.x & 15;   // the staging: a thread's row and 32 values
    // rows [s0, s0 + n) of the tile at t0 into tile[] as BF16
    auto stage = [&](int t0, int s0, int n) {
        if (sr >= n) return;
        const int j = s0 + sr;
        if constexpr (Swizzle) {
            uint4 decoded[4];
            if (t0 + j < n_win) {
                const uint4* src = (const uint4*) (rows[j] + part * 64);
#pragma unroll
                for (int i = 0; i < 4; ++i) decoded[i] = src[i];
            } else {
                unpack32(rows[j], part, decoded);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
                *(uint4*) (tile + attn_tile_offset<true>(sr, part * 32 + i * 8)) = decoded[i];
            return;
        }
        uint4* dst = (uint4*) (tile + sr * d + part * 32);
        if (t0 + j < n_win) {   // a window row: BF16 already
            const uint4* src = (const uint4*) (rows[j] + part * 64);
            dst[0] = src[0];
            dst[1] = src[1];
            dst[2] = src[2];
            dst[3] = src[3];
            return;
        }
        unpack32(rows[j], part, dst);
    };
    const int total = n_win + n_sel;
    for (int t0 = 0; t0 < total; t0 += kAttTile) {
        const int nt = min(kAttTile, total - t0);
        if (threadIdx.x < nt) {
            const int j = t0 + threadIdx.x;
            if (j < n_win) {
                int widx = w0 + j;
                if (ar.tree && widx >= ar.win) widx = ar.win + (int) ar.anc[t][widx - ar.win];
                rows[threadIdx.x] = (const uint8_t*) (win + (size_t) widx * d);
            } else {
                rows[threadIdx.x] = ckv + (size_t) sl[j - n_win] * crow;
            }
        }
        __syncthreads();
        for (int s0 = 0; s0 < nt; s0 += kStage) {   // the dots
            const int n = min(kStage, nt - s0);
            stage(t0, s0, n);
            __syncthreads();
#if !defined(MAYA_USE_HIP)   // (HIP leaves a loop with shuffles and a remainder rolled anyway)
#pragma unroll 2
#endif
            for (int r = wr; r < n; r += W) {   // (two rows' chains at once)
                const uint16_t* vr = tile + attn_tile_offset<Swizzle>(r, lane * 16);
                const uint4 a = *(const uint4*) vr;
                const uint4 b = *(const uint4*) (tile + attn_tile_offset<Swizzle>(r, lane * 16 + 8));
                const uint16_t* pa = (const uint16_t*) &a;
                const uint16_t* pb = (const uint16_t*) &b;
                float s = 0.0f;
#pragma unroll
                for (int x = 0; x < 8; ++x) s += qr[x] * bf16f(pa[x]);
#pragma unroll
                for (int x = 0; x < 8; ++x) s += qr[8 + x] * bf16f(pb[x]);
                s = warp_sum(s);
                if (lane == 0) sc[gw][s0 + r] = s * scale;
            }
            __syncthreads();
        }
        if (wp < G) {   // head wp's softmax over the tile
            float* scg = sc[wp];
            float m = -INFINITY;
            for (int j = lane; j < nt; j += 32) m = fmaxf(m, scg[j]);
            m = warp_max(m);
            const float m_old = m_run_s[wp];
            const float m_new = fmaxf(m_old, m);
            float s = 0.0f;
            for (int j = lane; j < nt; j += 32) {
                const float p = expf(scg[j] - m_new);
                scg[j] = p;
                s += p;
            }
            s = warp_sum(s);
            __syncwarp();
            if (lane == 0) {
                tile_scale_s[wp] = expf(m_old - m_new);
                den_s[wp] = den_s[wp] * tile_scale_s[wp] + s;
                m_run_s[wp] = m_new;
            }
        }
        __syncthreads();
#pragma unroll
        for (int g = 0; g < G; ++g) {
            const float cs = tile_scale_s[g];
            o0[g] *= cs;
            o1[g] *= cs;
        }
        for (int s0 = 0; s0 < nt; s0 += kStage) {   // the weighted sums
            const int n = min(kStage, nt - s0);
            stage(t0, s0, n);
            __syncthreads();
            for (int r = 0; r < n; ++r) {
                const uint32_t pr = *(const uint32_t*) (tile + attn_tile_offset<Swizzle>(r, c));
                const float v0 = bf16f((uint16_t) (pr & 0xffffu)), v1 = bf16f((uint16_t) (pr >> 16));
#pragma unroll
                for (int g = 0; g < G; ++g) {
                    o0[g] += sc[g][s0 + r] * v0;
                    o1[g] += sc[g][s0 + r] * v1;
                }
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float den = den_s[g] + expf(sink[hb + g] - m_run_s[g]);
        float* ov = out + ((size_t) t * heads + hb + g) * d;
        ov[c] = o0[g] / den;
        ov[c + 1] = o1[g] / den;
    }
}

// ---------------------------------------------------------------- sparse attention on RDNA 3 / 4's matrix cores
// kAttnWmma: 16 heads of one query a block; each tile of 16 selected rows staged once as BF16 (as the packed kernel),
// the dots and the weighted sums as v_wmma_f32_16x16x16_bf16 with the query and the probabilities each a BF16 high
// and low part (two products: ~16 bits of mantissa), the rows exact.  Warp w: the dots over dimensions w * 64 .. + 64
// (the warps' parts summed in shared memory, in warp order), the online softmax a thread a (head, row), then output
// dimensions w * 64 .. + 64 (A: lane m and m + 16 hold head m's 16 values; B: lane n and n + 16 column n's; D's
// element i: head 2i + lane / 16 on gfx11, 8 * (lane / 16) + i on gfx12; column lane % 16). gfx12 takes only
// dimensions 8 * (lane / 16) .. + 7 of each operand, rather than gfx11's duplicated 16-value operands.
#if defined(MAYA_USE_HIP) && (defined(__GFX11__) || defined(__GFX12__))
#define DS4_ATTN_WMMA 1
typedef short ds4_s16 __attribute__((ext_vector_type(16)));
typedef float ds4_f8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ ds4_f8 attn_wmma(ds4_s16 a, ds4_s16 b, ds4_f8 c) {
#if defined(__GFX12__)
    using s8 = short __attribute__((ext_vector_type(8)));
    const int k0 = (threadIdx.x & 31) / 16 * 8;
    s8 aa, bb;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        aa[i] = a[k0 + i];
        bb[i] = b[k0 + i];
    }
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(aa, bb, c);
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#endif
}
__device__ __forceinline__ int attn_wmma_row(int i, int hi) {
#if defined(__GFX12__)
    return 8 * hi + i;
#else
    return 2 * i + hi;
#endif
}
// a block's barrier for its shared memory alone (the kernel's global loads are each thread's own: they need not land
// at it - the next tile's stay in flight under this tile's sums)
__device__ __forceinline__ void lds_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}
#endif
__device__ __forceinline__ uint16_t f2bf_rn(float x) {   // (round to nearest even; no NaN in these values)
    uint32_t u = __float_as_uint(x);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
// G > 1 (a prompt chunk on gfx11): G of those groups of 16 heads a block (kThreads a group), each tile of rows
// staged once for all G (a thread a quarter or half of a row part's 32 values, its bytes loaded a tile ahead) - every
// group's arithmetic the G = 1 kernel's, operation for operation, on the same tile (the same bits).  PAD (gfx11): the
// tile's rows PAD values apart beyond 512 and the probabilities' rows 4 apart beyond 16, so the dots' 16-byte reads
// and the weighted sums' reads of 16 heads' probabilities fall on distinct banks (the same values: the same bits)
template <int G, int PAD = 0, bool SingleBF16 = false, bool FuseOut = false>
__global__ void __launch_bounds__(kThreads * G) sparse_attn_wmma_kernel(const float* __restrict__ q,
                                                                        const uint16_t* __restrict__ win,
                                                                        const uint8_t* __restrict__ ckv,
                                                                        const int* __restrict__ sel, int sel_stride,
                                                                        AttnRows ar, const float* __restrict__ sink,
                                                                        int heads, float scale, float* __restrict__ out,
                                                                        const uint16_t* __restrict__ q16,
                                                                        uint16_t* __restrict__ o16, int fin_rd,
                                                                        int fin_pos, const float* __restrict__ fin_freqs,
                                                                        int fin_og) {
    pdl_wait();
    pdl_trigger();
#if defined(DS4_ATTN_WMMA)
    static_assert(G == 1 || G == 2 || G == 4, "a row part's 4 x 8 values split over the G groups");
    constexpr int d = 512, R = 16, DS = d + PAD, PS = PAD ? R + 4 : R;   // (DS, PS: the row strides)
    const int g = G == 1 ? 0 : (int) (threadIdx.x / kThreads), lt = G == 1 ? (int) threadIdx.x : (int) (threadIdx.x % kThreads);
    const int hb = (blockIdx.x * G + g) * R, t = blockIdx.y;
    int n_win, n_sel, w0;
    if (ar.gen) {
        const long long ta = ar.t0 + t, pa = ar.p0 + ta;
        const long long first = max((long long) ar.win - ar.p0, ta + 1);
        w0 = (int) first;
        n_win = (int) (ar.win + ta - first + 1);
        n_sel = ar.R > 0 ? (int) min((long long) ar.kcap, (pa + 1) / ar.R) : 0;
    } else {
        n_win = ar.nwin[t], n_sel = ar.nsel[t], w0 = ar.win0[t];
    }
    const uint16_t* wbase = win + (size_t) w0 * d;
    const int* sl = sel + (size_t) t * sel_stride;
    const size_t crow = kv_row_bytes(kKvFp4, d);
    __shared__ __align__(16) uint16_t tile[R * DS];
    __shared__ float sp_[G][kThreads / 32][R * R];
    __shared__ float pr_[G][R * PS];
    __shared__ const uint8_t* rows[R];
    __shared__ float m_run_[G][R], den_[G][R], tsc_[G][R];
    float(*sp)[R * R] = sp_[g];
    float* pr = pr_[g];
    float *m_run = m_run_[g], *den = den_[g], *tsc = tsc_[g];
    const int lane = lt & 31, wp = lt >> 5, m16 = lane & 15, hi = lane >> 4;
    ds4_s16 qa[4];   // A of the dots: head hb + m16, dimensions wp * 64 + kk * 16 .. + 15
    ds4_s16 qb[SingleBF16 ? 1 : 4];
    if (q16 != nullptr) {
        const uint16_t* qh = q16 + ((size_t) t * heads + hb + m16) * d + wp * 64;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                const float v = __half2float(__ushort_as_half(qh[kk * 16 + e]));
                const uint16_t h = f2bf_rn(v);
                qa[kk][e] = (short) h;
                if constexpr (!SingleBF16) qb[kk][e] = (short) f2bf_rn(v - bf16f(h));
            }
    } else {
        const float* qh = q + ((size_t) t * heads + hb + m16) * d + wp * 64;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                const float v = qh[kk * 16 + e];
                const uint16_t h = f2bf_rn(v);
                qa[kk][e] = (short) h;
                if constexpr (!SingleBF16) qb[kk][e] = (short) f2bf_rn(v - bf16f(h));
            }
    }
    if (lt < R) {
        m_run[lt] = -1e30f;
        den[lt] = 0.0f;
    }
    ds4_f8 acc[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) acc[nt] = ds4_f8{};
    const int sr = lt >> 4, part = lt & 15;   // the staging: a thread's row and 32 values (G > 1: 32 / G of them)
    const int total = n_win + n_sel;
    // G > 1: a thread's uint4s k = g * KQ .. + KQ of its row part, their bytes loaded a tile ahead (a window row's
    // values, or a packed row's code bytes in .x and scale byte in .y; nk: 0 past the rows - zeros -, 1 window, 2 packed)
    constexpr int KQ = 4 / G;
    uint4 nx[KQ];
    int nk = 0;
    auto fetch = [&](int f0) {
        const int j = f0 + sr;
        nk = j >= total ? 0 : j < n_win ? 1 : 2;
        if (nk == 1) {
            const uint4* src = (const uint4*) ((const uint8_t*) (wbase + (size_t) j * d) + part * 64);
#pragma unroll
            for (int kq = 0; kq < KQ; ++kq) nx[kq] = src[g * KQ + kq];
        } else if (nk == 2) {
            const uint8_t* rr = ckv + (size_t) sl[j - n_win] * crow;
#pragma unroll
            for (int kq = 0; kq < KQ; ++kq) {
                const int k = g * KQ + kq;
                nx[kq].x = *(const uint32_t*) (rr + part * 16 + k * 4);
                nx[kq].y = rr[256 + part * 2 + (k >> 1)];
            }
        }
    };
    auto sync = [] {   // (G > 1: shared memory's barrier alone - the next tile's loads stay in flight)
        if constexpr (G > 1) lds_sync();
        else __syncthreads();
    };
    if constexpr (G > 1) fetch(0);
    for (int t0 = 0; t0 < total; t0 += R) {
        const int n = min(R, total - t0);
        if constexpr (G > 1) {   // this tile from the registers (its readers before: done at the loop's last barrier)
            uint4* dst = (uint4*) (tile + sr * DS + part * 32);
#pragma unroll
            for (int kq = 0; kq < KQ; ++kq)
                dst[g * KQ + kq] = nk == 0 ? make_uint4(0u, 0u, 0u, 0u) : nk == 1 ? nx[kq] : unpack8(nx[kq].x, nx[kq].y);
            sync();
            if (t0 + R < total) fetch(t0 + R);   // (the next tile's loads in flight under this one's sums)
        } else {
            if (threadIdx.x < n) {
                const int j = t0 + threadIdx.x;
                rows[threadIdx.x] = j < n_win ? (const uint8_t*) (wbase + (size_t) j * d) : ckv + (size_t) sl[j - n_win] * crow;
            }
            __syncthreads();
            uint4* dst = (uint4*) (tile + sr * DS + part * 32);
            if (sr >= n) {
                dst[0] = dst[1] = dst[2] = dst[3] = make_uint4(0u, 0u, 0u, 0u);
            } else if (t0 + sr < n_win) {
                const uint4* src = (const uint4*) (rows[sr] + part * 64);
                dst[0] = src[0];
                dst[1] = src[1];
                dst[2] = src[2];
                dst[3] = src[3];
            } else {
                unpack32(rows[sr], part, dst);
            }
            __syncthreads();
        }
        ds4_f8 s = {};
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {   // B: row m16, dimensions wp * 64 + kk * 16 .. + 15
            const uint4* kr = (const uint4*) (tile + m16 * DS + wp * 64 + kk * 16);
            const uint4 x0 = kr[0], x1 = kr[1];
            const uint32_t w[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            ds4_s16 kb;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                kb[2 * e] = (short) (w[e] & 0xffffu);
                kb[2 * e + 1] = (short) (w[e] >> 16);
            }
            s = attn_wmma(qa[kk], kb, s);
            if constexpr (!SingleBF16) s = attn_wmma(qb[kk], kb, s);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) sp[wp][attn_wmma_row(i, hi) * R + m16] = s[i];
        sync();
        {   // thread (head e / 16, row e % 16): the tile's score, the head's running max and denominator
            const int e = lt, h = e >> 4, r = e & 15;
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < kThreads / 32; ++w) v += sp[w][e];
            v = r < n ? v * scale : -INFINITY;
            float mx = v;
#pragma unroll
            for (int k = 8; k >= 1; k >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, k));
            const float m_old = m_run[h], m_new = fmaxf(m_old, mx);
            const float p = r < n ? expf(v - m_new) : 0.0f;
            float sum = p;
#pragma unroll
            for (int k = 8; k >= 1; k >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, k);
            pr[h * PS + r] = p;
            if (r == 0) {   // (the head's 16 lanes read m_run above, in this same instruction stream)
                const float ts = expf(m_old - m_new);
                tsc[h] = ts;
                den[h] = den[h] * ts + sum;
                m_run[h] = m_new;
            }
        }
        sync();
        ds4_s16 pa, pb;   // A of the weighted sums: head m16's probabilities of the tile's rows
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float p = pr[m16 * PS + r];
            const uint16_t h = f2bf_rn(p);
            pa[r] = (short) h;
            if constexpr (!SingleBF16) pb[r] = (short) f2bf_rn(p - bf16f(h));
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {   // B: output dimension wp * 64 + nt * 16 + m16 of the tile's rows
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[nt][i] *= tsc[attn_wmma_row(i, hi)];
            const uint16_t* vc = tile + wp * 64 + nt * 16 + m16;
            ds4_s16 vb;
#pragma unroll
            for (int r = 0; r < R; ++r) vb[r] = (short) vc[r * DS];
            acc[nt] = attn_wmma(pa, vb, acc[nt]);
            if constexpr (!SingleBF16) acc[nt] = attn_wmma(pb, vb, acc[nt]);
        }
        sync();
    }
    if constexpr (FuseOut) {
        const int r0 = d - fin_rd;
        const int pos = fin_pos + t;
        const long long hpg = fin_og > 0 ? heads / fin_og : 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = attn_wmma_row(i, hi);
            const float inv_dn = 1.0f / (den[h] + expf(sink[hb + h] - m_run[h]));
            float v[4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) v[nt] = acc[nt][i] * inv_dn;
            if (fin_rd > 0) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int e = wp * 64 + nt * 16 + m16;
                    const float other = __shfl_xor_sync(0xffffffffu, v[nt], 1);
                    if (e >= r0) {
                        const int ri = (e - r0) >> 1;
                        const float ang = (float) pos * fin_freqs[ri];
                        const float cs = cosf(ang);
                        const float sn = -sinf(ang);
                        v[nt] = (((e - r0) & 1) == 0) ? (v[nt] * cs - other * sn) : (other * sn + v[nt] * cs);
                    }
                }
            }
#pragma unroll
            for (int g32 = 0; g32 < 2; ++g32) {
                float a = fmaxf(fabsf(v[2 * g32]), fabsf(v[2 * g32 + 1]));
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
                const float sc = pow2_ceil(fmaxf(a, 1e-4f) * (1.0f / 448.0f));
                v[2 * g32] = fp8_rt(fminf(fmaxf(v[2 * g32] / sc, -448.0f), 448.0f)) * sc;
                v[2 * g32 + 1] = fp8_rt(fminf(fmaxf(v[2 * g32 + 1] / sc, -448.0f), 448.0f)) * sc;
            }
            const long long head = hb + h;
            long long dv = (long long) t * heads + head;
            if (hpg > 0) {
                const long long gi = head / hpg;
                const long long hi_g = head - gi * hpg;
                dv = (gi * (long long) gridDim.y + t) * hpg + hi_g;
            }
            uint16_t* dp = o16 + dv * d + wp * 64 + m16;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) dp[nt * 16] = __half_as_ushort(__float2half_rn(v[nt]));
        }
    } else {
        (void) o16, (void) fin_rd, (void) fin_pos, (void) fin_freqs, (void) fin_og;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = attn_wmma_row(i, hi);
                const float dn = den[h] + expf(sink[hb + h] - m_run[h]);
                out[((size_t) t * heads + hb + h) * d + wp * 64 + nt * 16 + m16] = acc[nt][i] / dn;
            }
    }
#endif
}

// ---------------------------------------------------------------- sparse attention on Ampere's tensor cores
// The RDNA 3 kernel's twin for sm_80 and newer (mma.sync m16n8k16: BF16 in, F32 out).  The same tiles of 16 rows
// staged once as BF16 (the row stride padded to 520 values: ldmatrix's eight rows on distinct banks), the same split
// of the query and the probabilities into a BF16 high and a low part (two products: ~16 bits of mantissa, the rows
// exact), warp w's dots over dimensions w * 64 .. + 64 summed in shared memory in warp order, the online softmax a
// thread a (head, row), then warp w's output dimensions w * 64 .. + 64.  Fragments (g = lane / 4, c = lane % 4):
// A rows are heads g and g + 8, columns 2c, 2c + 1 (+ 8, + 9); B by ldmatrix from the tile - as it lies for the
// dots' K (a tile row is a column of B), transposed for the weighted sums' V; D's four values: heads g and g + 8 at
// columns 2c, 2c + 1.  Within rounding of the FP32 kernels and of the RDNA 3 kernel (the same arithmetic, the
// products and sums in a different order).
#if !defined(MAYA_USE_HIP)
__device__ __forceinline__ void mma_ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
#else
    (void) p;
    r0 = r1 = r2 = r3 = 0u;
#endif
}
__device__ __forceinline__ void mma_ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
#else
    (void) p;
    r0 = r1 = r2 = r3 = 0u;
#endif
}
// d += A (16 x 16 BF16, row) * B (16 x 8 BF16, col), F32 accumulation
__device__ __forceinline__ void mma_bf16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) d;
    (void) a;
    (void) b0;
    (void) b1;
#endif
}
// two F32 values as a BF16 pair's high parts and low parts (the lower-indexed value in the low half)
__device__ __forceinline__ void split_bf16x2(float2 v, uint32_t& hi, uint32_t& lo) {
    const uint16_t h0 = f2bf_rn(v.x), h1 = f2bf_rn(v.y);
    hi = (uint32_t) h0 | ((uint32_t) h1 << 16);
    lo = (uint32_t) f2bf_rn(v.x - bf16f(h0)) | ((uint32_t) f2bf_rn(v.y - bf16f(h1)) << 16);
}
template <bool kFinF16 = false>
__global__ void __launch_bounds__(kThreads) sparse_attn_mma_kernel(const float* __restrict__ q,
                                                                   const uint16_t* __restrict__ win,
                                                                   const uint8_t* __restrict__ ckv,
                                                                   const int* __restrict__ sel, int sel_stride,
                                                                   AttnRows ar, const float* __restrict__ sink,
                                                                   int heads, float scale, float* __restrict__ out,
                                                                   Finish fin) {
    pdl_wait();
    pdl_trigger();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int d = 512, R = 16, dp = d + 8;   // (the tile's row stride: 1040 bytes)
    const int hb = blockIdx.x * R, t = blockIdx.y;
    int n_win, n_sel, w0;
    if (ar.gen) {
        const long long ta = ar.t0 + t, pa = ar.p0 + ta;
        const long long first = max((long long) ar.win - ar.p0, ta + 1);
        w0 = (int) first;
        n_win = (int) (ar.win + ta - first + 1);
        n_sel = ar.R > 0 ? (int) min((long long) ar.kcap, (pa + 1) / ar.R) : 0;
    } else {
        n_win = ar.nwin[t], n_sel = ar.nsel[t], w0 = ar.win0[t];
    }
    const uint16_t* wbase = win + (size_t) w0 * d;
    const int* sl = sel + (size_t) t * sel_stride;
    const size_t crow = kv_row_bytes(kKvFp4, d);
    __shared__ __align__(16) uint16_t tile[R * dp];
    __shared__ float sp[kThreads / 32][R * R];
    __shared__ __align__(16) float pr[R * R];
    __shared__ float m_run[R], den[R], tsc[R];
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, g = lane >> 2, c2 = (lane & 3) * 2;
    uint32_t qa[4][4], qb[4][4];   // A of the dots, k-step kk: heads hb + g, + 8; dimensions wp * 64 + kk * 16 + c2 ..
    {
        const float* q0 = q + ((size_t) t * heads + hb + g) * d + wp * 64 + c2;
        const float* q1 = q0 + (size_t) 8 * d;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            split_bf16x2(*(const float2*) (q0 + kk * 16), qa[kk][0], qb[kk][0]);
            split_bf16x2(*(const float2*) (q1 + kk * 16), qa[kk][1], qb[kk][1]);
            split_bf16x2(*(const float2*) (q0 + kk * 16 + 8), qa[kk][2], qb[kk][2]);
            split_bf16x2(*(const float2*) (q1 + kk * 16 + 8), qa[kk][3], qb[kk][3]);
        }
    }
    if (threadIdx.x < R) {
        m_run[threadIdx.x] = -1e30f;
        den[threadIdx.x] = 0.0f;
    }
    __syncthreads();
    float acc[8][4];   // the weighted sums: n-tile nt = dimensions wp * 64 + nt * 8 + c2, + 1 of heads hb + g, + 8
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    const int sr = threadIdx.x >> 4, part = threadIdx.x & 15;   // the staging: a thread's row and 32 values
    const uint16_t* kb = tile + ((lane & 7) + ((lane >> 4) << 3)) * dp + wp * 64 + ((lane >> 3) & 1) * 8;
    const uint16_t* vb = tile + (lane & 15) * dp + wp * 64 + (lane >> 4) * 8;
    const int total = n_win + n_sel;
    uint4* const tile_dst = (uint4*) (tile + sr * dp + part * 32);
    bool pf_valid = false;
    uint4 pf_cw = make_uint4(0u, 0u, 0u, 0u);
    uint16_t pf_sc = 0;
    for (int t0 = 0; t0 < total; t0 += R) {
        const int n = min(R, total - t0);
        // Direct row address per half-warp (eliminates rows[R] shared memory and 1 __syncthreads() per tile!).
        if (pf_valid) {
            unpack32_from(pf_cw, pf_sc, tile_dst);
            pf_valid = false;
        } else if (t0 + R <= n_win) {
            const uint4* src = (const uint4*) (wbase + (size_t) (t0 + sr) * d + part * 32);
            tile_dst[0] = src[0];
            tile_dst[1] = src[1];
            tile_dst[2] = src[2];
            tile_dst[3] = src[3];
        } else if (t0 >= n_win && n == R) {
            unpack32(ckv + (size_t) sl[t0 - n_win + sr] * crow, part, tile_dst);
        } else if (sr >= n) {
            tile_dst[0] = tile_dst[1] = tile_dst[2] = tile_dst[3] = make_uint4(0u, 0u, 0u, 0u);
        } else if (t0 + sr < n_win) {
            const uint4* src = (const uint4*) (wbase + (size_t) (t0 + sr) * d + part * 32);
            tile_dst[0] = src[0];
            tile_dst[1] = src[1];
            tile_dst[2] = src[2];
            tile_dst[3] = src[3];
        } else {
            unpack32(ckv + (size_t) sl[t0 - n_win + sr] * crow, part, tile_dst);
        }
        __syncthreads();
        float s[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};   // n-tile (rows 0-7, 8-15)
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            uint32_t b0, b1, b2, b3;
            mma_ldsm_x4(b0, b1, b2, b3, kb + kk * 16);
            mma_bf16(s[0], qa[kk], b0, b1);
            mma_bf16(s[0], qb[kk], b0, b1);
            mma_bf16(s[1], qa[kk], b2, b3);
            mma_bf16(s[1], qb[kk], b2, b3);
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int r0 = nt * 8 + c2;
            sp[wp][g * R + r0] = s[nt][0];
            sp[wp][g * R + r0 + 1] = s[nt][1];
            sp[wp][(g + 8) * R + r0] = s[nt][2];
            sp[wp][(g + 8) * R + r0 + 1] = s[nt][3];
        }
        // Overlap next FP4 tile's scattered ckv global loads (18 bytes/thread) with Softmax + PV Tensor Core MMA!
        const int t_next = t0 + R;
        if (t_next >= n_win && t_next + R <= total) {
            const uint8_t* rr = ckv + (size_t) sl[t_next - n_win + sr] * crow;
            pf_cw = __ldg((const uint4*) (rr + part * 16));
            pf_sc = __ldg((const uint16_t*) (rr + 256 + part * 2));
            pf_valid = true;
        }
        __syncthreads();
        {   // thread (head e / 16, row e % 16): the tile's score, the head's running max and denominator
            const int e = threadIdx.x, h = e >> 4, r = e & 15;
            float v = 0.0f;
#pragma unroll
            for (int w = 0; w < kThreads / 32; ++w) v += sp[w][e];
            v = r < n ? v * scale : -INFINITY;
            float mx = v;
#pragma unroll
            for (int k = 8; k >= 1; k >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, k));
            const float m_old = m_run[h], m_new = fmaxf(m_old, mx);
            const float p = r < n ? expf(v - m_new) : 0.0f;
            float sum = p;
#pragma unroll
            for (int k = 8; k >= 1; k >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, k);
            pr[e] = p;
            if (r == 0) {   // (the head's 16 lanes read m_run above, in this same instruction stream)
                const float ts = expf(m_old - m_new);
                tsc[h] = ts;
                den[h] = den[h] * ts + sum;
                m_run[h] = m_new;
            }
        }
        __syncthreads();
        uint32_t pa[4], pb[4];   // A of the weighted sums: heads g, g + 8's probabilities of rows c2, + 1, + 8, + 9
        split_bf16x2(*(const float2*) (pr + g * R + c2), pa[0], pb[0]);
        split_bf16x2(*(const float2*) (pr + (g + 8) * R + c2), pa[1], pb[1]);
        split_bf16x2(*(const float2*) (pr + g * R + c2 + 8), pa[2], pb[2]);
        split_bf16x2(*(const float2*) (pr + (g + 8) * R + c2 + 8), pa[3], pb[3]);
        const float ts0 = tsc[g], ts1 = tsc[g + 8];
#pragma unroll
        for (int np = 0; np < 4; ++np) {   // n-tiles 2 np, 2 np + 1
            uint32_t b0, b1, b2, b3;
            mma_ldsm_x4_t(b0, b1, b2, b3, vb + np * 16);
            float* a0 = acc[2 * np];
            float* a1 = acc[2 * np + 1];
            a0[0] *= ts0, a0[1] *= ts0, a0[2] *= ts1, a0[3] *= ts1;
            a1[0] *= ts0, a1[1] *= ts0, a1[2] *= ts1, a1[3] *= ts1;
            mma_bf16(a0, pa, b0, b1);
            mma_bf16(a0, pb, b0, b1);
            mma_bf16(a1, pa, b2, b3);
            mma_bf16(a1, pb, b2, b3);
        }
        __syncthreads();
    }
    const float dn0 = den[g] + expf(sink[hb + g] - m_run[g]);
    const float dn1 = den[g + 8] + expf(sink[hb + g + 8] - m_run[g + 8]);
    if constexpr (kFinF16) {
        const int r0 = d - fin.rd;
        const int pos = fin.pos + t * fin.pos_step;
        float h0x[8], h0y[8], h1x[8], h1y[8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float x0 = acc[nt][0] / dn0, y0 = acc[nt][1] / dn0;
            float x1 = acc[nt][2] / dn1, y1 = acc[nt][3] / dn1;
            const int e = wp * 64 + nt * 8 + c2;
            if (fin.rd > 0 && e >= r0) {
                const float ang = (float) pos * fin.freqs[(e - r0) >> 1];
                const float cs = cosf(ang);
                const float sn = fin.inverse ? -sinf(ang) : sinf(ang);
                const float nx0 = x0 * cs - y0 * sn, ny0 = x0 * sn + y0 * cs;
                const float nx1 = x1 * cs - y1 * sn, ny1 = x1 * sn + y1 * cs;
                x0 = nx0; y0 = ny0; x1 = nx1; y1 = ny1;
            }
            h0x[nt] = x0; h0y[nt] = y0; h1x[nt] = x1; h1y[nt] = y1;
        }
        uint16_t* d0 = fin.dst + ((size_t) t * heads + hb + g) * d + wp * 64 + c2;
        uint16_t* d1 = d0 + (size_t) 8 * d;
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                a0 = fmaxf(a0, fmaxf(fabsf(h0x[grp * 4 + k]), fabsf(h0y[grp * 4 + k])));
                a1 = fmaxf(a1, fmaxf(fabsf(h1x[grp * 4 + k]), fabsf(h1y[grp * 4 + k])));
            }
            a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, 1));
            a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, 2));
            a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, 1));
            a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, 2));
            const float s0 = pow2_ceil(fmaxf(a0, 1e-4f) * (1.0f / 448.0f));
            const float s1 = pow2_ceil(fmaxf(a1, 1e-4f) * (1.0f / 448.0f));
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int nt = grp * 4 + k;
                const float q0x = fp8_rt(fminf(fmaxf(h0x[nt] / s0, -448.0f), 448.0f)) * s0;
                const float q0y = fp8_rt(fminf(fmaxf(h0y[nt] / s0, -448.0f), 448.0f)) * s0;
                const float q1x = fp8_rt(fminf(fmaxf(h1x[nt] / s1, -448.0f), 448.0f)) * s1;
                const float q1y = fp8_rt(fminf(fmaxf(h1y[nt] / s1, -448.0f), 448.0f)) * s1;
                const __half2 p0 = __floats2half2_rn(q0x, q0y);
                const __half2 p1 = __floats2half2_rn(q1x, q1y);
                *(uint32_t*) (d0 + nt * 8) = *reinterpret_cast<const uint32_t*>(&p0);
                *(uint32_t*) (d1 + nt * 8) = *reinterpret_cast<const uint32_t*>(&p1);
            }
        }
    } else {
        float* o0 = out + ((size_t) t * heads + hb + g) * d + wp * 64 + c2;
        float* o1 = o0 + (size_t) 8 * d;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            *(float2*) (o0 + nt * 8) = make_float2(acc[nt][0] / dn0, acc[nt][1] / dn0);
            *(float2*) (o1 + nt * 8) = make_float2(acc[nt][2] / dn1, acc[nt][3] / dn1);
        }
    }
#else
    (void) q, (void) win, (void) ckv, (void) sel, (void) sel_stride, (void) ar, (void) sink, (void) heads, (void) scale, (void) out, (void) fin;
#endif
}
#endif   // !MAYA_USE_HIP

// the ring's rows are kKvFp8: E4M3 codes, a UE8M0 scale per 32 (decoded: exactly the BF16 values they were made from)
// a window buffer's row (dst) of position p: the ring's row decoded, zeros before position 0
__device__ __forceinline__ void ring_row_to_ext(const uint8_t* __restrict__ ring, uint16_t* __restrict__ dst, long long p,
                                                int n, int d) {
    const uint8_t* row = ring + (size_t) (p >= 0 ? p % n : 0) * kv_row_bytes(kKvFp8, d);
    for (int e = threadIdx.x; e < d; e += blockDim.x)
        dst[e] = p >= 0 ? f2bf16(e4m3_value(row[e]) * ue8m0_val(row[d + e / 32])) : (uint16_t) 0;
}
__global__ void ring_to_ext_kernel(const uint8_t* __restrict__ ring, uint16_t* __restrict__ ext, long long p0, int n,
                                   int d) {
    pdl_wait();
    pdl_trigger();
    const int r = blockIdx.x;
    ring_row_to_ext(ring, ext + (size_t) r * d, p0 - n + r, n, d);
}
// (DS4_MULTI_ATTN) block (r, k): run k's row r, into its block of the shared buffer
__global__ void ring_to_ext_runs_kernel(const RingRuns rr, uint16_t* __restrict__ ext, int n, int d) {
    pdl_wait();
    pdl_trigger();
    const int r = blockIdx.x, k = blockIdx.y;
    ring_row_to_ext(rr.ring[k], ext + ((size_t) rr.e0[k] + r) * d, rr.p0[k] - n + r, n, d);
}

// a window row's BF16 values (FP8 roundings: each an E4M3 value times its group's power of two) as E4M3 codes at the
// smallest power-of-two scale 2^k their group fits under (max |v| <= 448 * 2^k = 1.75 * 2^(8 + k)): never above the
// rounding's own scale, so each v / 2^k is that E4M3 value times a power of two >= 1, at most 448 - an E4M3 value again.
// Row t of a window of T (src: its window buffer row), the ring's row it replaces to backup's row t first
__device__ __forceinline__ void ext_row_to_ring(const uint16_t* __restrict__ src, uint8_t* __restrict__ ring,
                                                long long p0, int n, int T, int t, int d, uint8_t* __restrict__ backup) {
    if (T - t > n) return;   // overwritten by a later row of the window anyway
    const size_t rb = kv_row_bytes(kKvFp8, d);
    uint8_t* row = ring + (size_t) ((p0 + t) % n) * rb;
    if (backup != nullptr) {
        for (size_t i = threadIdx.x; i < rb; i += blockDim.x) backup[(size_t) t * rb + i] = row[i];
        __syncthreads();
    }
    for (int e0 = 0; e0 < d; e0 += blockDim.x) {   // (d a multiple of 32: a warp's 32 values one group)
        const int e = e0 + (int) threadIdx.x;
        const float v = e < d ? bf16f(src[e]) : 0.0f;
        uint32_t a = __float_as_uint(v) & 0x7fffffffu;   // (the magnitudes' order as bits)
        for (int o = 16; o > 0; o >>= 1) a = max(a, (uint32_t) __shfl_xor_sync(0xffffffffu, a, o));
        const int k = a == 0u ? 0 : (int) (a >> 23) - 135 + ((a & 0x7fffffu) > 0x600000u ? 1 : 0);
        if (e >= d) continue;
        row[e] = (uint8_t) e4m3_code(v, k);
        if ((e & 31) == 0) row[d + e / 32] = (uint8_t) (k + 127);
    }
}
__global__ void __launch_bounds__(kThreads) ext_to_ring_kernel(const uint16_t* __restrict__ ext,
                                                               uint8_t* __restrict__ ring, long long p0, int n, int T,
                                                               int d, uint8_t* __restrict__ backup) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.x;
    ext_row_to_ring(ext + (size_t) (n + t) * d, ring, p0, n, T, t, d, backup);
}
// (DS4_KV_ONE) attn_core's ring_to_ext, the window's KV rows' finish and ext_to_ring in one launch of n blocks: block r
// reads the ring's row r into ext (ring_to_ext_kernel's), and a block r < T then finishes KV row r into ext row n + r
// (finish_kernel<false>'s, f.dst) and writes that row into the ring at p0 + r (ext_to_ring_kernel's) - the slot it read
// first, so a barrier between each step; the three kernels' functions on the same rows: the same bits, two launches
// fewer
__global__ void __launch_bounds__(kThreads) kv_rows_kernel(uint8_t* ring, uint16_t* __restrict__ ext, long long p0, int n,
                                                           int d, float* x, int len, long long stride, Finish f, int T,
                                                           uint8_t* __restrict__ backup, float* qx = nullptr,
                                                           long long qstride = 0, Finish fq = Finish()) {
    pdl_wait();
    pdl_trigger();
    const int r = blockIdx.x;
    if (r >= n) {   // (DS4_FIN_FOLD) a block past the window's: q's vector r - n, finish_kernel<false>'s code
        const long long v = r - n;
        finish_vec<false>(qx + v * qstride, len, fq, fq.rd > 0 ? fq.pos + (int) (v / fq.vpp) * fq.pos_step : 0,
                          fq.dst != nullptr ? fq.dst + v * fq.dst_stride : nullptr, v);
        return;
    }
    ring_row_to_ext(ring, ext + (size_t) r * d, p0 - n + r, n, d);
    if (r >= T) return;
    __syncthreads();   // (the ring's row r read before it is replaced)
    finish_vec<false>(x + (long long) r * stride, len, f, f.rd > 0 ? f.pos + (r / f.vpp) * f.pos_step : 0,
                      f.dst != nullptr ? f.dst + (long long) r * f.dst_stride : nullptr, r);
    __syncthreads();   // (ext row n + r written before it is read)
    ext_row_to_ring(ext + (size_t) (n + r) * d, ring, p0, n, T, r, d, backup);
}
// (DS4_MULTI_ATTN) block (t, k): run k's row t (past its rows: nothing)
__global__ void __launch_bounds__(kThreads) ext_to_ring_runs_kernel(const RingRuns rr, const uint16_t* __restrict__ ext,
                                                                    int n, int d) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.x, k = blockIdx.y;
    if (t >= rr.T[k]) return;
    ext_row_to_ring(ext + ((size_t) rr.e0[k] + n + t) * d, rr.ring[k], rr.p0[k], n, rr.T[k], t, d, rr.bak[k]);
}

__global__ void ring_restore_kernel(uint8_t* __restrict__ ring, const uint8_t* __restrict__ backup, long long p0, int n,
                                    int keep, size_t rb) {
    pdl_wait();
    pdl_trigger();
    const int t = keep + blockIdx.x;
    uint8_t* row = ring + (size_t) ((p0 + t) % n) * rb;
    for (size_t i = threadIdx.x; i < rb; i += blockDim.x) row[i] = backup[(size_t) t * rb + i];
}
__global__ void ring_restore_batch_kernel(const RingBatch b, long long p0, int n, int keep, size_t rb) {
    pdl_wait();
    pdl_trigger();
    const int t = keep + blockIdx.x, li = blockIdx.y;
    uint8_t* row = b.ring[li] + (size_t) ((p0 + t) % n) * rb;
    const uint8_t* src = b.bak[li] + (size_t) t * rb;
    for (size_t i = threadIdx.x; i < rb; i += blockDim.x) row[i] = src[i];
}

__global__ void comp_restore_batch_kernel(const CompBatch b, long long p0, int keep, int d) {
    pdl_wait();
    pdl_trigger();
    const int li = blockIdx.x, R = b.ratio[li];
    for (int i = threadIdx.x; i < R * d; i += blockDim.x) {
        const int slot = i / d, e = i % d;
        float kv = b.snap[li][i], sc = b.snap[li][(size_t) R * d + i];   // (the last kept row at the slot, else the snapshot)
        for (int t = 0; t < keep; ++t)
            if ((int) ((p0 + t) % R) == slot) {
                kv = b.kv[li][(size_t) t * d + e];
                sc = b.score[li][(size_t) t * d + e];
            }
        b.kv_state[li][i] = kv;
        b.score_state[li][i] = sc;
    }
}

__global__ void __launch_bounds__(kThreads) ext_to_bak_kernel(const uint16_t* __restrict__ ext,
                                                              uint8_t* __restrict__ bak, int win, int d) {
    pdl_wait();
    pdl_trigger();
    const int t = (int) blockIdx.x;
    const uint16_t* src = ext + (size_t) (win + t) * d;
    const size_t rb = kv_row_bytes(kKvFp8, d);
    uint8_t* row = bak + (size_t) t * rb;
    for (int e0 = 0; e0 < d; e0 += blockDim.x) {
        const int e = e0 + (int) threadIdx.x;
        const float v = e < d ? bf16f(src[e]) : 0.0f;
        uint32_t a = __float_as_uint(v) & 0x7fffffffu;
        for (int o = 16; o > 0; o >>= 1) a = max(a, (uint32_t) __shfl_xor_sync(0xffffffffu, a, o));
        const int k = a == 0u ? 0 : (int) (a >> 23) - 135 + ((a & 0x7fffffu) > 0x600000u ? 1 : 0);
        if (e >= d) continue;
        row[e] = (uint8_t) e4m3_code(v, k);
        if ((e & 31) == 0) row[d + e / 32] = (uint8_t) (k + 127);
    }
}

__global__ void ring_commit_tree_batch_kernel(const RingBatch b, long long p0, int n, TreePath path, size_t rb) {
    pdl_wait();
    pdl_trigger();
    const int t = (int) blockIdx.x, li = (int) blockIdx.y;
    const int src_node = path.p[t];
    uint8_t* row = b.ring[li] + (size_t) ((p0 + t) % n) * rb;
    const uint8_t* src = b.bak[li] + (size_t) src_node * rb;
    for (size_t i = threadIdx.x; i < rb; i += blockDim.x) row[i] = src[i];
}

__global__ void comp_commit_tree_batch_kernel(const CompBatch b, long long p0, TreePath path, int d) {
    pdl_wait();
    pdl_trigger();
    const int li = (int) blockIdx.x, R = b.ratio[li];
    for (int i = threadIdx.x; i < R * d; i += blockDim.x) {
        const int slot = i / d, e = i % d;
        float kv = b.kv_state[li][i], sc = b.score_state[li][i];
        for (int t = 0; t < path.n; ++t) {
            if ((int) ((p0 + t) % R) == slot) {
                const int node = path.p[t];
                kv = b.kv[li][(size_t) node * d + e];
                sc = b.score[li][(size_t) node * d + e];
            }
        }
        b.kv_state[li][i] = kv;
        b.score_state[li][i] = sc;
    }
}

__global__ void compact_kv_rows_kernel(uint8_t* __restrict__ base, size_t rb, long long g0, TreePath gmap) {
    pdl_wait();
    pdl_trigger();
    for (int j = 0; j < gmap.n; ++j) {
        const int src_off = gmap.p[j];
        if (src_off != j) {
            uint8_t* dst = base + (size_t) (g0 + j) * rb;
            const uint8_t* src = base + (size_t) (g0 + src_off) * rb;
            for (size_t i = threadIdx.x; i < rb; i += blockDim.x) dst[i] = src[i];
        }
        __syncthreads();
    }
}

__global__ void hc_mean_kernel(const float* __restrict__ h, int hc, int dim, float* __restrict__ out,
                               long long out_stride) {
    pdl_wait();
    pdl_trigger();
    const int e = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (e >= dim) return;
    float a = 0.0f;
    for (int s = 0; s < hc; ++s) a += h[((size_t) t * hc + s) * dim + e];
    out[(long long) t * out_stride + e] = a / (float) hc;
}

__global__ void iota_rows_kernel(int* out, int n, int stride) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[(size_t) t * stride + i] = i;
}
__global__ void iota_rows_at_kernel(int* out, IotaRows r, int stride) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < r.n[t]; i += blockDim.x) out[(size_t) t * stride + i] = r.base[t] + i;
}

// a warp a vocabulary row: E[*tok] (shared memory) . H[v]
__global__ void __launch_bounds__(kThreads) markov_kernel(float* __restrict__ logits, const uint16_t* __restrict__ E,
                                                          const uint16_t* __restrict__ H, const int* __restrict__ tok,
                                                          int V, int R) {
    pdl_wait();
    pdl_trigger();
    extern __shared__ float er[];
    const uint16_t* erow = E + (size_t) (*tok) * R;
    for (int i = threadIdx.x; i < R; i += blockDim.x) er[i] = bf16f(erow[i]);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int v = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    if (v >= V) return;
    const uint16_t* hr = H + (size_t) v * R;
    float a = 0.0f;
    for (int c = lane * 8; c < R; c += 32 * 8) {
        const uint4 q = *(const uint4*) (hr + c);
        const __half2* hp = (const __half2*) &q;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(hp[i]);
            a += f.x * er[c + 2 * i] + f.y * er[c + 2 * i + 1];
        }
    }
    a = warp_sum(a);
    if (lane == 0) logits[v] += a;
}

// (DS4_MARKOV_Q8) the same bias from the markov head as Q8_0 blocks (ds4_markov_q8.hpp: 34 bytes, an F16 scale and 32
// int8; a row R / 32 blocks, only 2-byte aligned): lane l takes values 8 l .. 8 l + 7 of each 256, a quarter of one
// block - its 8 codes against E's row in F32, then times the block's scale.  Half the bytes markov_kernel reads; the
// sums differ from the F16 head's by the quantisation (the drafts may change, the verified tokens do not).  One row's
// code for markov_q8_kernel and markov_share_q8_kernel, so a head group's shares give the whole rows' bits
__device__ __forceinline__ float markov_row_q8(const uint8_t* __restrict__ hr, const float* er, int R, int lane) {
    float a = 0.0f;
    for (int c = lane * 8; c < R; c += 32 * 8) {
        const uint8_t* blk = hr + (size_t) (c >> 5) * 34;
        const float d = __half2float(__ushort_as_half(*(const uint16_t*) blk));
        const uint16_t* q = (const uint16_t*) (blk + 2 + (c & 31));
        float t = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint16_t v = q[i];
            t = fmaf((float) (int8_t) (v & 0xffu), er[c + 2 * i], t);
            t = fmaf((float) (int8_t) (v >> 8), er[c + 2 * i + 1], t);
        }
        a = fmaf(d, t, a);
    }
    return warp_sum(a);
}
__global__ void __launch_bounds__(kThreads) markov_q8_kernel(float* __restrict__ logits, const uint16_t* __restrict__ E,
                                                             const uint8_t* __restrict__ Hq,
                                                             const int* __restrict__ tok, int V, int R) {
    pdl_wait();
    pdl_trigger();
    extern __shared__ float er[];
    const uint16_t* erow = E + (size_t) (*tok) * R;
    for (int i = threadIdx.x; i < R; i += blockDim.x) er[i] = bf16f(erow[i]);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int v = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    if (v >= V) return;
    const float a = markov_row_q8(Hq + (size_t) v * (size_t) (R / 32) * 34, er, R, lane);
    if (lane == 0) logits[v] += a;
}

// ---------------------------------------------------------------- the markov bias over a head group (markov_share)
// a member's rows [v0, v0 + vn) of the bias (markov_kernel's sums, the prev token's E row already on the device, BF16)
__global__ void __launch_bounds__(kThreads) markov_share_kernel(float* __restrict__ logits,
                                                                const uint16_t* __restrict__ H,
                                                                const uint16_t* __restrict__ erow, int vn, int R) {
    pdl_wait();
    pdl_trigger();
    extern __shared__ float er[];
    for (int i = threadIdx.x; i < R; i += blockDim.x) er[i] = bf16f(erow[i]);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int v = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    if (v >= vn) return;
    const uint16_t* hr = H + (size_t) v * R;
    float a = 0.0f;
    for (int c = lane * 8; c < R; c += 32 * 8) {
        const uint4 q = *(const uint4*) (hr + c);
        const __half2* hp = (const __half2*) &q;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(hp[i]);
            a += f.x * er[c + 2 * i] + f.y * er[c + 2 * i + 1];
        }
    }
    a = warp_sum(a);
    if (lane == 0) logits[v] += a;
}
// (DS4_MARKOV_Q8) a member's rows of the bias from its rows of the Q8_0 head (markov_q8_kernel's sums)
__global__ void __launch_bounds__(kThreads) markov_share_q8_kernel(float* __restrict__ logits,
                                                                   const uint8_t* __restrict__ Hq,
                                                                   const uint16_t* __restrict__ erow, int vn, int R) {
    pdl_wait();
    pdl_trigger();
    extern __shared__ float er[];
    for (int i = threadIdx.x; i < R; i += blockDim.x) er[i] = bf16f(erow[i]);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int v = blockIdx.x * (kThreads / 32) + (threadIdx.x >> 5);
    if (v >= vn) return;
    const float a = markov_row_q8(Hq + (size_t) v * (size_t) (R / 32) * 34, er, R, lane);
    if (lane == 0) logits[v] += a;
}

// Persistent fused markov_share + argmax_share (zero logit writeback, single launch, bit-exact tie-breaking):
// each warp loops over its strided vocabulary slice, accumulates (best_val, best_idx) in registers, and the
// last finishing block reduces per-block winners into host-mapped slot {val, v0 + idx, seq}.
template <bool Q8>
__global__ void __launch_bounds__(kThreads) markov_share_argmax_kernel(const float* __restrict__ logits,
                                                                       const void* __restrict__ H,
                                                                       const uint16_t* __restrict__ erow, int vn,
                                                                       int v0, int R, float* part_v, int* part_i,
                                                                       unsigned* cnt, unsigned* slot, unsigned seq) {
    pdl_wait();
    pdl_trigger();
    extern __shared__ float er[];
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ unsigned last_blk;
    for (int i = threadIdx.x; i < R; i += blockDim.x) er[i] = bf16f(erow[i]);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw = blockDim.x >> 5;
    float bv = __int_as_float(0xff800000);
    int bi = 0x7fffffff;
    const size_t q8_row_b = (size_t) (R / 32) * 34;
    const uint8_t* Hq = (const uint8_t*) H;
    const uint16_t* Hf = (const uint16_t*) H;
    for (int v = (int) blockIdx.x * nw + warp; v < vn; v += (int) gridDim.x * nw) {
        float a;
        if constexpr (Q8) {
            a = markov_row_q8(Hq + (size_t) v * q8_row_b, er, R, lane);
        } else {
            const uint16_t* hr = Hf + (size_t) v * R;
            float s = 0.0f;
            for (int c = lane * 8; c < R; c += 32 * 8) {
                const uint4 q = *(const uint4*) (hr + c);
                const __half2* hp = (const __half2*) &q;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = __half22float2(hp[i]);
                    s += f.x * er[c + 2 * i] + f.y * er[c + 2 * i + 1];
                }
            }
            a = warp_sum(s);
        }
        if (lane == 0) {
            const float val = logits[v] + a;
            if (val > bv || (val == bv && v < bi)) bv = val, bi = v;
        }
    }
    if (lane == 0) sv[warp] = bv, si[warp] = bi;
    __syncthreads();
    if (threadIdx.x == 0) {
        bv = sv[0];
        bi = si[0];
        for (int w = 1; w < nw; ++w)
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) bv = sv[w], bi = si[w];
        part_v[blockIdx.x] = bv;
        part_i[blockIdx.x] = bi;
        __threadfence();
        last_blk = atomicAdd(cnt, 1u) == gridDim.x - 1 ? 1u : 0u;
    }
    __syncthreads();
    if (last_blk == 0u) return;
    __threadfence();
    if (threadIdx.x == 0) *cnt = 0u;
    bv = __int_as_float(0xff800000);
    bi = 0x7fffffff;
    for (int b = threadIdx.x; b < (int) gridDim.x; b += blockDim.x) {
        const float v = ld_fresh(part_v + b);
        const int i = ld_fresh(part_i + b);
        if (v > bv || (v == bv && i < bi)) bv = v, bi = i;
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    if (lane == 0) sv[warp] = bv, si[warp] = bi;
    __syncthreads();
    if (threadIdx.x == 0) {
        bv = sv[0];
        bi = si[0];
        for (int w = 1; w < nw; ++w)
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) bv = sv[w], bi = si[w];
        slot[0] = __float_as_uint(bv);
        slot[1] = (unsigned) (v0 + (bi == 0x7fffffff ? 0 : bi));
        __threadfence_system();
        *(volatile unsigned*) (slot + 2) = seq;
    }
}

__device__ __forceinline__ bool topk_better(float va, int ia, float vb, int ib) {
    return va > vb || (va == vb && ia < ib);
}
__device__ __forceinline__ void top3_ins(float v, int idx, float& v1, int& i1, float& v2, int& i2, float& v3, int& i3) {
    if (idx == 0x7fffffff) return;
    if (topk_better(v, idx, v1, i1)) {
        v3 = v2; i3 = i2;
        v2 = v1; i2 = i1;
        v1 = v;  i1 = idx;
    } else if (topk_better(v, idx, v2, i2)) {
        v3 = v2; i3 = i2;
        v2 = v;  i2 = idx;
    } else if (topk_better(v, idx, v3, i3)) {
        v3 = v;  i3 = idx;
    }
}

// Clean-room fused markov_share + top-3 reduction (zero extra DRAM reads; logits stays read-only).
// Writes slot[0..5] = {v1, v0+i1, v2, v0+i2, v3, v0+i3}, then system fence + slot[6] = seq.
template <bool Q8>
__global__ void __launch_bounds__(kThreads) markov_share_top3_kernel(const float* __restrict__ logits,
                                                                     const void* __restrict__ H,
                                                                     const uint16_t* __restrict__ erow, int vn,
                                                                     int v0, int R, float* part_v, int* part_i,
                                                                     unsigned* cnt, unsigned* slot, unsigned seq) {
    pdl_wait();
    pdl_trigger();
    extern __shared__ float er[];
    __shared__ float sv[32 * 3];
    __shared__ int si[32 * 3];
    __shared__ unsigned last_blk;
    for (int i = threadIdx.x; i < R; i += blockDim.x) er[i] = bf16f(erow[i]);
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw = blockDim.x >> 5;
    const float ninf = __int_as_float(0xff800000);
    float v1 = ninf, v2 = ninf, v3 = ninf;
    int i1 = 0x7fffffff, i2 = 0x7fffffff, i3 = 0x7fffffff;
    const size_t q8_row_b = (size_t) (R / 32) * 34;
    const uint8_t* Hq = (const uint8_t*) H;
    const uint16_t* Hf = (const uint16_t*) H;
    for (int v = (int) blockIdx.x * nw + warp; v < vn; v += (int) gridDim.x * nw) {
        float a;
        if constexpr (Q8) {
            a = markov_row_q8(Hq + (size_t) v * q8_row_b, er, R, lane);
        } else {
            const uint16_t* hr = Hf + (size_t) v * R;
            float s = 0.0f;
            for (int c = lane * 8; c < R; c += 32 * 8) {
                const uint4 q = *(const uint4*) (hr + c);
                const __half2* hp = (const __half2*) &q;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float2 f = __half22float2(hp[i]);
                    s += f.x * er[c + 2 * i] + f.y * er[c + 2 * i + 1];
                }
            }
            a = warp_sum(s);
        }
        if (lane == 0) top3_ins(logits[v] + a, v, v1, i1, v2, i2, v3, i3);
    }
    if (lane == 0) {
        sv[warp * 3 + 0] = v1; si[warp * 3 + 0] = i1;
        sv[warp * 3 + 1] = v2; si[warp * 3 + 1] = i2;
        sv[warp * 3 + 2] = v3; si[warp * 3 + 2] = i3;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        v1 = v2 = v3 = ninf;
        i1 = i2 = i3 = 0x7fffffff;
        for (int w = 0; w < nw; ++w) {
            top3_ins(sv[w * 3 + 0], si[w * 3 + 0], v1, i1, v2, i2, v3, i3);
            top3_ins(sv[w * 3 + 1], si[w * 3 + 1], v1, i1, v2, i2, v3, i3);
            top3_ins(sv[w * 3 + 2], si[w * 3 + 2], v1, i1, v2, i2, v3, i3);
        }
        part_v[blockIdx.x * 3 + 0] = v1; part_i[blockIdx.x * 3 + 0] = i1;
        part_v[blockIdx.x * 3 + 1] = v2; part_i[blockIdx.x * 3 + 1] = i2;
        part_v[blockIdx.x * 3 + 2] = v3; part_i[blockIdx.x * 3 + 2] = i3;
        __threadfence();
        last_blk = atomicAdd(cnt, 1u) == gridDim.x - 1 ? 1u : 0u;
    }
    __syncthreads();
    if (last_blk == 0u) return;
    __threadfence();
    if (threadIdx.x == 0) *cnt = 0u;
    v1 = v2 = v3 = ninf;
    i1 = i2 = i3 = 0x7fffffff;
    for (int b = threadIdx.x; b < (int) gridDim.x; b += blockDim.x) {
        top3_ins(ld_fresh(part_v + b * 3 + 0), ld_fresh(part_i + b * 3 + 0), v1, i1, v2, i2, v3, i3);
        top3_ins(ld_fresh(part_v + b * 3 + 1), ld_fresh(part_i + b * 3 + 1), v1, i1, v2, i2, v3, i3);
        top3_ins(ld_fresh(part_v + b * 3 + 2), ld_fresh(part_i + b * 3 + 2), v1, i1, v2, i2, v3, i3);
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov1 = __shfl_xor_sync(0xffffffffu, v1, o);
        const int   oi1 = __shfl_xor_sync(0xffffffffu, i1, o);
        const float ov2 = __shfl_xor_sync(0xffffffffu, v2, o);
        const int   oi2 = __shfl_xor_sync(0xffffffffu, i2, o);
        const float ov3 = __shfl_xor_sync(0xffffffffu, v3, o);
        const int   oi3 = __shfl_xor_sync(0xffffffffu, i3, o);
        if (oi1 != i1 && oi1 != i2 && oi1 != i3) top3_ins(ov1, oi1, v1, i1, v2, i2, v3, i3);
        if (oi2 != i1 && oi2 != i2 && oi2 != i3) top3_ins(ov2, oi2, v1, i1, v2, i2, v3, i3);
        if (oi3 != i1 && oi3 != i2 && oi3 != i3) top3_ins(ov3, oi3, v1, i1, v2, i2, v3, i3);
    }
    if (lane == 0) {
        sv[warp * 3 + 0] = v1; si[warp * 3 + 0] = i1;
        sv[warp * 3 + 1] = v2; si[warp * 3 + 1] = i2;
        sv[warp * 3 + 2] = v3; si[warp * 3 + 2] = i3;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        v1 = v2 = v3 = ninf;
        i1 = i2 = i3 = 0x7fffffff;
        for (int w = 0; w < nw; ++w) {
            top3_ins(sv[w * 3 + 0], si[w * 3 + 0], v1, i1, v2, i2, v3, i3);
            top3_ins(sv[w * 3 + 1], si[w * 3 + 1], v1, i1, v2, i2, v3, i3);
            top3_ins(sv[w * 3 + 2], si[w * 3 + 2], v1, i1, v2, i2, v3, i3);
        }
        slot[0] = __float_as_uint(v1); slot[1] = (unsigned) (i1 == 0x7fffffff ? v0 : v0 + i1);
        slot[2] = __float_as_uint(v2); slot[3] = (unsigned) (i2 == 0x7fffffff ? v0 : v0 + i2);
        slot[4] = __float_as_uint(v3); slot[5] = (unsigned) (i3 == 0x7fffffff ? v0 : v0 + i3);
        __threadfence_system();
        *(volatile unsigned*) (slot + 6) = seq;
    }
}

__global__ void markov_pick_top3_kernel(const unsigned* slots, int nm, unsigned seq, int* tok1, int* out_tok,
                                        float* out_val, const uint16_t* E, uint16_t* erow, int R, int pick_rank) {
    pdl_wait();
    __shared__ int pick;
    __shared__ float sv[64 * 3];
    __shared__ int si[64 * 3];
    if ((int) threadIdx.x < nm) {
        const unsigned* s = slots + (size_t) threadIdx.x * 8;
        while ((int) (*(volatile const unsigned*) (s + 6) - seq) < 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(32);
#endif
        }
        sv[threadIdx.x * 3 + 0] = __uint_as_float(*(volatile const unsigned*) (s + 0));
        si[threadIdx.x * 3 + 0] = (int) *(volatile const unsigned*) (s + 1);
        sv[threadIdx.x * 3 + 1] = __uint_as_float(*(volatile const unsigned*) (s + 2));
        si[threadIdx.x * 3 + 1] = (int) *(volatile const unsigned*) (s + 3);
        sv[threadIdx.x * 3 + 2] = __uint_as_float(*(volatile const unsigned*) (s + 4));
        si[threadIdx.x * 3 + 2] = (int) *(volatile const unsigned*) (s + 5);
    }
    __syncthreads();
    pdl_trigger();
    if (threadIdx.x == 0) {
        const float ninf = __int_as_float(0xff800000);
        float v1 = ninf, v2 = ninf, v3 = ninf;
        int i1 = 0x7fffffff, i2 = 0x7fffffff, i3 = 0x7fffffff;
        for (int m = 0; m < nm; ++m) {
            for (int r = 0; r < 3; ++r) {
                const float v = sv[m * 3 + r];
                const int idx = si[m * 3 + r];
                if (idx != i1 && idx != i2 && idx != i3) top3_ins(v, idx, v1, i1, v2, i2, v3, i3);
            }
        }
        if (tok1 != nullptr) *tok1 = i1;
        if (out_tok != nullptr) {
            out_tok[0] = i1;
            out_tok[1] = i2;
            out_tok[2] = i3;
        }
        if (out_val != nullptr) {
            out_val[0] = v1;
            out_val[1] = v2;
            out_val[2] = v3;
        }
        pick = pick_rank == 0 ? i1 : (pick_rank == 1 ? i2 : i3);
    }
    __syncthreads();
    if (erow == nullptr) return;
#if defined(MAYA_USE_HIP)
    for (int i = threadIdx.x; i < R; i += blockDim.x) erow[i] = E[(size_t) pick * R + i];
#else
    for (int i = threadIdx.x; i < R; i += blockDim.x) erow[i] = __ldcv(E + (size_t) pick * R + i);
#endif
}
// the share's argmax (the greedy sampler's rule: the larger value, on a tie the lower index) -> slot {value, v0 + i,
// seq}, the seq last
__global__ void __launch_bounds__(1024) argmax_share_kernel(const float* __restrict__ row, int vn, int v0,
                                                           unsigned* slot, unsigned seq) {
    pdl_wait();
    pdl_trigger();
    __shared__ float sv[32];
    __shared__ int si[32];
    float bv = __int_as_float(0xff800000);
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < vn; i += blockDim.x) {
        const float x = row[i];
        if (x > bv) bv = x, bi = i;   // (ascending: the lowest index of a tie stays)
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    if ((threadIdx.x & 31) == 0) sv[threadIdx.x >> 5] = bv, si[threadIdx.x >> 5] = bi;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int) (blockDim.x >> 5); ++w)
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) bv = sv[w], bi = si[w];
        slot[0] = __float_as_uint(bv);
        slot[1] = (unsigned) (v0 + (bi == 0x7fffffff ? 0 : bi));
        __threadfence_system();
        *(volatile unsigned*) (slot + 2) = seq;
    }
}

// Multi-row version of argmax_share_kernel: one block per row (exact same tie-breaking: lowest index wins).
__global__ void __launch_bounds__(1024) argmax_share_rows_kernel(const float* __restrict__ rows, size_t ld, int vn,
                                                                 int v0, unsigned* slots, int slot_stride,
                                                                 unsigned seq) {
    pdl_wait();
    pdl_trigger();
    const int r = (int) blockIdx.x;
    const float* row = rows + (size_t) r * ld;
    unsigned* slot = slots + (size_t) r * (size_t) slot_stride;
    __shared__ float sv[32];
    __shared__ int si[32];
    float bv = __int_as_float(0xff800000);
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < vn; i += blockDim.x) {
        const float x = row[i];
        if (x > bv) bv = x, bi = i;
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    if ((threadIdx.x & 31) == 0) sv[threadIdx.x >> 5] = bv, si[threadIdx.x >> 5] = bi;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < (int) (blockDim.x >> 5); ++w)
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) bv = sv[w], bi = si[w];
        slot[0] = __float_as_uint(bv);
        slot[1] = (unsigned) (v0 + (bi == 0x7fffffff ? 0 : bi));
        __threadfence_system();
        *(volatile unsigned*) (slot + 2) = seq;
    }
}

// every member's share argmax of this step (slots nm apart) -> the global one into *tok, and its E row (host-mapped
// BF16 [V][R]) into erow for the next step's bias
__global__ void markov_pick_kernel(const unsigned* slots, int nm, unsigned seq, int* tok, const uint16_t* E,
                                   uint16_t* erow, int R) {
    pdl_wait();
    __shared__ int pick;
    __shared__ float sv[256];
    __shared__ int si[256];
    if ((int) threadIdx.x < nm) {   // (each member's slot read by a thread of its own: host memory, a PCIe round trip each)
        while ((int) (*(volatile const unsigned*) (slots + (size_t) threadIdx.x * 4 + 2) - seq) < 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(32);
#endif
        }
        sv[threadIdx.x] = __uint_as_float(*(volatile const unsigned*) (slots + (size_t) threadIdx.x * 4));
        si[threadIdx.x] = (int) *(volatile const unsigned*) (slots + (size_t) threadIdx.x * 4 + 1);
    }
    __syncthreads();
    pdl_trigger();   // (after the spin, as wait_seq_kernel's)
    if (threadIdx.x == 0) {
        float bv = __int_as_float(0xff800000);
        int bi = 0x7fffffff;
        for (int m = 0; m < nm; ++m) {   // (members in vocabulary order: a tie keeps the lower index)
            const float v = sv[m];
            const int i = si[m];
            if (v > bv || (v == bv && i < bi)) bv = v, bi = i;
        }
        pick = bi;
        *tok = bi;
    }
    __syncthreads();
    if (erow == nullptr) return;
#if defined(MAYA_USE_HIP)   // (E is fixed once loaded: a plain load is as fresh)
    for (int i = threadIdx.x; i < R; i += blockDim.x) erow[i] = E[(size_t) pick * R + i];
#else
    for (int i = threadIdx.x; i < R; i += blockDim.x) erow[i] = __ldcv(E + (size_t) pick * R + i);
#endif
}

__global__ void __launch_bounds__(1024) confidence_kernel(const float* __restrict__ x, const uint16_t* __restrict__ E,
                                                          const int* __restrict__ tok, const float* __restrict__ w,
                                                          int dim, int R, float* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.x;
    const float* xt = x + (size_t) t * dim;
    const uint16_t* er = E + (size_t) tok[t] * R;
    float a = 0.0f;
    for (int i = threadIdx.x; i < dim + R; i += blockDim.x) a += w[i] * (i < dim ? xt[i] : bf16f(er[i - dim]));
    a = block_sum(a);
    if (threadIdx.x == 0) out[t] = 1.0f / (1.0f + expf(-a));
}

// ---------------------------------------------------------------- engram
__device__ __forceinline__ float eg_fitq_value(const uint8_t* rows, const uint8_t* scales, int e, int fmt) {
    const uint16_t sh = (uint16_t) scales[0] | ((uint16_t) scales[1] << 8);
    const float sc = __half2float(__ushort_as_half(sh));
    if (fmt == 4) {   // FITQ int8row: u8[hd] + fp16 scale
        return sc * (float) ((int32_t) rows[e] - 128);
    }
    // fmt == 5: FITQ packedrow t4 (hd multiple of 256; 128 bytes per 256-val ring; float unit in scales[4..7])
    const uint32_t ubits = (uint32_t) scales[4] | ((uint32_t) scales[5] << 8) |
                           ((uint32_t) scales[6] << 16) | ((uint32_t) scales[7] << 24);
    const float unit = __uint_as_float(ubits);
    const int blk = e >> 8;
    const int le  = e & 255;
    const int step = le >> 2;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(rows + (size_t) blk * 128u);
    const int start = ((step + 1) * 8 - 32) & 511;
    const int wi = start >> 5, bo = start & 31;
    const uint32_t hi = w[wi], lo = w[(wi + 1) & 15];
    const uint32_t x = bo ? ((hi << bo) | (lo >> (32 - bo))) : hi;
    constexpr uint32_t k0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
    constexpr uint32_t k1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
    const uint32_t a = x * k0[step & 3];
    const uint32_t b = x * k1[step & 3];
    const uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4) & 0x0F0F0F0Fu) + (b & 0x0F0F0F0Fu);
    const uint32_t fv = (w[16 + (step >> 2)] >> (2 * (step & 3))) & 0x03030303u;
    const uint32_t q4 = cv + (fv << 2);
    const uint32_t q  = (q4 >> (8 * (le & 3))) & 0xFFu;
    return ((float) q - (7296.0f / 256.0f)) * unit * sc;
}

__global__ void engram_dequant_kernel(const uint8_t* __restrict__ rows, const uint8_t* __restrict__ scales, int hd,
                                      float* __restrict__ out, int fmt) {
    pdl_wait();
    pdl_trigger();
    const int r = blockIdx.x;
    if (fmt >= 4) {
        const uint8_t* rr = rows + (size_t) r * hd;
        const uint8_t* ss = scales + (size_t) r * (hd / 32);
        for (int e = threadIdx.x; e < hd; e += blockDim.x)
            out[(size_t) r * hd + e] = eg_fitq_value(rr, ss, e, fmt);
        return;
    }
    if (fmt != 0) {   // (ggml Q6_K / IQ4_NL / Q5_K blocks at the row's start: eg_block_value)
        for (int e = threadIdx.x; e < hd; e += blockDim.x)
            out[(size_t) r * hd + e] = eg_block_value(rows + (size_t) r * hd, e, fmt);
        return;
    }
    for (int e = threadIdx.x; e < hd; e += blockDim.x) {
        const float hv = e4m3_value(rows[(size_t) r * hd + e]);
        const uint8_t sb = scales[(size_t) r * (hd / 32) + e / 32];
        const float s = sb == 0xffu ? __int_as_float(0x7fc00000) : (sb == 0 ? 5.877471754111438e-39f
                                                                            : __uint_as_float((uint32_t) sb << 23));
        out[(size_t) r * hd + e] = hv * s;
    }
}

__global__ void __launch_bounds__(1024) engram_gate_kernel(float* __restrict__ h, const float* __restrict__ kv,
                                                           const float* __restrict__ w, int hc, int dim, float eps) {
    pdl_wait();
    pdl_trigger();
    const int k = blockIdx.x, t = blockIdx.y;
    float* hk = h + ((size_t) t * hc + k) * dim;
    const float* kvt = kv + (size_t) t * (hc + 1) * dim;
    const float* key = kvt + (size_t) k * dim;
    const float* val = kvt + (size_t) hc * dim;
    const float* wk = w + (size_t) k * dim;
    float sh = 0.0f, sk = 0.0f, sd = 0.0f;
    for (int e = threadIdx.x; e < dim; e += blockDim.x) {
        const float hv = hk[e], kv_ = key[e];
        sh += hv * hv;
        sk += kv_ * kv_;
        sd += hv * wk[e] * kv_;
    }
    sh = block_sum(sh);
    sk = block_sum(sk);
    sd = block_sum(sd);
    const float rstd = rsqrtf(sh / (float) dim + eps) * rsqrtf(sk / (float) dim + eps);
    const float dot = sd * rstd * rsqrtf((float) dim);
    const float sq = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
    const float gate = 1.0f / (1.0f + expf(-sq));
    for (int e = threadIdx.x; e < dim; e += blockDim.x) hk[e] = hk[e] + gate * val[e];
}

__global__ void __launch_bounds__(1024) engram_gate_stream_kernel(float* __restrict__ h, const float* __restrict__ key_all,
                                                                  const float* __restrict__ val_all,
                                                                  const float* __restrict__ wk, int hc, int k, int dim,
                                                                  float eps) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.x;
    float* hk = h + ((size_t) t * hc + k) * dim;
    const float* key = key_all + (size_t) t * dim;
    const float* val = val_all + (size_t) t * dim;
    float sh = 0.0f, sk = 0.0f, sd = 0.0f;
    for (int e = threadIdx.x; e < dim; e += blockDim.x) {
        const float hv = hk[e], kv_ = key[e];
        sh += hv * hv;
        sk += kv_ * kv_;
        sd += hv * wk[e] * kv_;
    }
    sh = block_sum(sh);
    sk = block_sum(sk);
    sd = block_sum(sd);
    const float rstd = rsqrtf(sh / (float) dim + eps) * rsqrtf(sk / (float) dim + eps);
    const float dot = sd * rstd * rsqrtf((float) dim);
    const float sq = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
    const float gate = 1.0f / (1.0f + expf(-sq));
    for (int e = threadIdx.x; e < dim; e += blockDim.x) hk[e] = hk[e] + gate * val[e];
}

__global__ void gather_kernel(const float* __restrict__ x, Gather g, int cols, float* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
    const int r = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < cols) out[(size_t) r * cols + c] = x[(size_t) g.src[r] * cols + c];
}

// bytes [col0, col0 + width) of each row of a matrix `pitch` bytes a row, side by side into out (`width` bytes a row) -
// a byte at a time: any alignment (a GGUF type's blocks of 110 or 98 bytes)
__global__ void gather_cols_kernel(const uint8_t* __restrict__ src, size_t pitch, size_t col0, size_t width,
                                   uint8_t* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
    const size_t r = blockIdx.y;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < width; i += (size_t) gridDim.x * blockDim.x)
        out[r * width + i] = src[r * pitch + col0 + i];
}

__global__ void combine_kernel(const float* __restrict__ ed, const float* __restrict__ cpu,
                               const float* __restrict__ sh, Combine cm, int dim, float* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
    const int e = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (e >= dim) return;
    float a = 0.0f;
    for (int j = 0; j < cm.n[t]; ++j) a += cm.w[t][j] * ed[(size_t) cm.row[t][j] * dim + e];
    if (cpu != nullptr && cm.cpu[t]) a += cpu[(size_t) t * dim + e];
    if (sh != nullptr) a += sh[(size_t) t * dim + e];
    out[(size_t) t * dim + e] = a;
}

// MAYA_DS4_RESIDENT_SKIP_W / _TOPK (CHANGES THE ANSWERS - Turbo; 0 = off): which of a token's k routed experts the
// decode keeps, wherever they live (VRAM too).  Rank = the weight order (sc, ties by pick order).  Dropped: a pick whose
// share of the route's weights is below rs_w, or whose rank is >= rs_k (rs_k > 0); the top-1 is always kept.  The kept
// weights are renormalised (DeepSeek's route weights sum to route_scale).  keep: the bit of each kept pick.
__device__ __forceinline__ unsigned route_keep(const float* sc, const int* pick, int k, float s, float rs_w, int rs_k,
                                               float& s_keep) {
    unsigned m = (k >= 32) ? 0xffffffffu : ((1u << k) - 1u);
    s_keep = s;
    if ((rs_w <= 0.0f && rs_k <= 0) || k < 2) return m;
    m = 0u;
    float sk = 0.0f;
    for (int r = 0; r < k; ++r) {
        const float v = sc[pick[r]];
        int rank = 0;
        for (int q = 0; q < k; ++q) {
            const float u = sc[pick[q]];
            rank += (q != r) && (u > v || (u == v && q < r));
        }
        const bool keep = rank == 0 || ((rs_k <= 0 || rank < rs_k) && !(rs_w > 0.0f && v < rs_w * s));
        if (keep) m |= 1u << r, sk += v;
    }
    s_keep = sk;
    return m;
}

// DS4_ROUTE_PRIOR (CHANGES THE ANSWERS; 0 = off, the kernel as it was): an expert vram[] holds (this GPU's VRAM table,
// the one plan_ptr is made from) gains `prior` on the biased score its pick is taken from - sqrt(softplus(logit)) +
// bias - so a near tie goes to the resident expert and fewer picks reach the CPU lane.  The weights stay the router's:
// sc of the picked experts, normalised over them to route_scale as before
__global__ void __launch_bounds__(512) route_publish_kernel(const float* __restrict__ logits,
                                                            const float* __restrict__ bias, int n, int k,
                                                            float route_scale, const unsigned long long* __restrict__ vram,
                                                            const float* __restrict__ x, int dim, int* idx, float* w,
                                                            unsigned long long* plan_ptr, Req* req,
                                                            const float* __restrict__ bias_vl, unsigned vl,
                                                            int* cpu_any, float rs_w, int rs_k,
                                                            unsigned* count, float prior) {
    pdl_wait();
    pdl_trigger();
    __shared__ float sc[1024], bs[1024];
    __shared__ float bv[32];
    __shared__ int bi[32];
    __shared__ int pick[16];
    __shared__ int req_id[16];
    __shared__ float req_w[16];
    __shared__ int on_cpu;
    const int t = blockIdx.x;
    logits += (size_t) t * 1024;
    if (bias_vl != nullptr && ((vl >> t) & 1u)) bias = bias_vl;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float l = logits[i];
        const float sp = l > 20.0f ? l : log1pf(expf(l));
        sc[i] = sqrtf(sp);
        bs[i] = sc[i] + bias[i];
        if (prior > 0.0f && vram[i] != 0ull) bs[i] += prior;   // (DS4_ROUTE_PRIOR: the selection only, sc stays)
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    unsigned nf = 0u;   // (thread 0's: the picks that found no finite score)
    if (n <= 1024) {
        // Warp-0 shared-memory top-k (STACK:0, no local-memory spills): avoids 2*k block barriers and serial
        // 16-warp thread-0 reductions while preserving exact tie-break (larger score, then lower index).
        if (wp == 0) {
            for (int r = 0; r < k; ++r) {
                float best = -FLT_MAX;
                int bix = 0x7fffffff;
                for (int i = lane; i < n; i += 32) {
                    const float val = bs[i];
                    if (val > best || (val == best && i < bix)) {
                        best = val;
                        bix = i;
                    }
                }
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, best, o);
                    const int oi = __shfl_xor_sync(0xffffffffu, bix, o);
                    if (ov > best || (ov == best && oi < bix)) best = ov, bix = oi;
                }
                if (lane == 0) {
                    int ix = bix;
                    if (ix >= n) ix = 0, nf |= 1u << r;
                    pick[r] = ix;
                    if (bix < n) bs[bix] = -FLT_MAX;
                }
                __syncwarp();
            }
        }
    } else {
        for (int r = 0; r < k; ++r) {
            float best = -FLT_MAX;
            int bix = 0x7fffffff;
            for (int i = threadIdx.x; i < n; i += blockDim.x)
                if (bs[i] > best || (bs[i] == best && i < bix)) best = bs[i], bix = i;
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bix, o);
                if (ov > best || (ov == best && oi < bix)) best = ov, bix = oi;
            }
            if (lane == 0) bv[wp] = best, bi[wp] = bix;
            __syncthreads();
            if (threadIdx.x == 0) {
                float b = -FLT_MAX;
                int ix = 0x7fffffff;
                for (int q = 0; q < (int) (blockDim.x >> 5); ++q)
                    if (bv[q] > b || (bv[q] == b && bi[q] < ix)) b = bv[q], ix = bi[q];
                if (ix >= n) ix = 0, nf |= 1u << r;   // (no finite score left in the row: a pick in bounds, no weight)
                pick[r] = ix;
                bs[ix] = -FLT_MAX;
            }
            __syncthreads();
        }
    }
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int r = 0; r < k; ++r) s += ((nf >> r) & 1u) ? 0.0f : sc[pick[r]];
        int cpu = 0;
        float sk;
        const unsigned keep = route_keep(sc, pick, k, s, rs_w, rs_k, sk) & ~nf;   // (a pick with no score: dropped)
        for (int r = 0; r < k; ++r) {
            const bool kept = (keep >> r) & 1u;   // (a dropped pick: no weight, off the device, not on the CPU lane)
            const float wv = kept ? sc[pick[r]] / (sk + 1e-20f) * route_scale : 0.0f;
            idx[(size_t) t * kPicks + r] = pick[r];
            w[(size_t) t * kPicks + r] = wv;
            plan_ptr[(size_t) t * kPicks + r] = kept ? vram[pick[r]] : 0ull;
            cpu |= kept && vram[pick[r]] == 0ull;
            if (count != nullptr && kept) atomicAdd(count + pick[r], 1u);   // (the profile's routes: the lane's rule)
            req_id[r] = kept ? pick[r] : -1;
            req_w[r] = wv;
        }
        on_cpu = cpu;
        if (cpu && cpu_any != nullptr) atomicOr(cpu_any, 1);
    }
    // Coalesce req->ids/w PCIe stores across threads 0..k-1, and copy x only where the CPU lane reads it.
    __syncthreads();
    if (req != nullptr && (int) threadIdx.x < k) {
        req->ids[t][threadIdx.x] = req_id[threadIdx.x];
        req->w[t][threadIdx.x] = req_w[threadIdx.x];
    }
    if (req != nullptr && on_cpu) {
        const float* __restrict__ xs = x + (size_t) t * dim;
        float* __restrict__ xd = req->x[t];
        if ((dim & 3) == 0 && (((uintptr_t) xs | (uintptr_t) xd) & 15u) == 0) {
            const float4* __restrict__ xs4 = (const float4*) xs;
            float4* __restrict__ xd4 = (float4*) xd;
            const int n4 = dim >> 2;
            for (int i = threadIdx.x; i < n4; i += blockDim.x) xd4[i] = xs4[i];
        } else {
            for (int i = threadIdx.x; i < dim; i += blockDim.x) xd[i] = xs[i];
        }
    }
}

// a later layer's m likely picks (route_kernel's choice from its logits) into req->ahead[t][off ..)
__global__ void __launch_bounds__(512) route_ahead_kernel(const float* __restrict__ logits,
                                                          const float* __restrict__ bias, int n, int m, Req* req,
                                                          int off) {
    pdl_wait();
    pdl_trigger();
    __shared__ float bs[1024];
    __shared__ float bv[32];
    __shared__ int bi[32];
    const int t = blockIdx.x;
    logits += (size_t) t * 1024;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float l = logits[i];
        const float sp = l > 20.0f ? l : log1pf(expf(l));
        bs[i] = sqrtf(sp) + bias[i];
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    if (n <= 1024) {
        if (wp == 0) {
            for (int r = 0; r < m; ++r) {
                float best = -FLT_MAX;
                int bix = 0x7fffffff;
                for (int i = lane; i < n; i += 32) {
                    const float val = bs[i];
                    if (val > best || (val == best && i < bix)) {
                        best = val;
                        bix = i;
                    }
                }
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, best, o);
                    const int oi = __shfl_xor_sync(0xffffffffu, bix, o);
                    if (ov > best || (ov == best && oi < bix)) best = ov, bix = oi;
                }
                if (lane == 0) {
                    req->ahead[t][off + r] = bix < n ? bix : -1;
                    if (bix < n) bs[bix] = -FLT_MAX;
                }
                __syncwarp();
            }
        }
        return;
    }
    for (int r = 0; r < m; ++r) {
        float best = -FLT_MAX;
        int bix = 0x7fffffff;
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (bs[i] > best || (bs[i] == best && i < bix)) best = bs[i], bix = i;
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bix, o);
            if (ov > best || (ov == best && oi < bix)) best = ov, bix = oi;
        }
        if (lane == 0) bv[wp] = best, bi[wp] = bix;
        __syncthreads();
        if (threadIdx.x == 0) {
            float b = -FLT_MAX;
            int ix = 0x7fffffff;
            for (int q = 0; q < (int) (blockDim.x >> 5); ++q)
                if (bv[q] > b || (bv[q] == b && bi[q] < ix)) b = bv[q], ix = bi[q];
            req->ahead[t][off + r] = ix < n ? ix : -1;
            if (ix < n) bs[ix] = -FLT_MAX;
        }
        __syncthreads();
    }
}

// (DS4_ROUTE_FUSE, a decoded token: T 1) route_publish_kernel and route_ahead_kernel as the two blocks of one launch -
// block 0 the first's code for token 0 (ids / w / x of the request, idx / w / plan_ptr), block 1 the second's
// (ahead[0][off ..)): disjoint writes, read the same way; publish_kernel follows in a launch of its own, as
// route_publish launches it.  (=2, a window's T rows: the pair a row, t = blockIdx.y, both logits rows 1024 apart as
// the old kernels read them.)  The old kernels stay as they are: route_fuse_check (ds4_model.cu) compares the two
// (DS4_PUB_FOLD) a route_pair block's end: every thread's stores ordered system-wide, then the block counts itself; the
// launch's last block (2 T of them) publishes as publish_kernel does - na, T, a system fence, then seq - and zeroes the
// count for the next launch
__device__ __forceinline__ void route_pair_arrive(const RoutePair& a) {
    if (a.pub_cnt == nullptr) return;
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x != 0) return;
    const unsigned total = 2u * gridDim.y;
    if (atomicAdd(a.pub_cnt, 1u) != total - 1u) return;
    __threadfence_system();
    a.req->na[0] = a.na0;
    a.req->na[1] = a.na1;
    a.req->T = a.T;
    __threadfence_system();
    *(volatile unsigned*) &a.req->seq = a.seq;
    *(volatile unsigned*) a.pub_cnt = 0u;
}
__global__ void __launch_bounds__(512) route_pair_kernel(const RoutePair a) {
    if (blockIdx.x == 0) {
        __shared__ float sc[1024], bs[1024];
        __shared__ float bv[32];
        __shared__ int bi[32];
        __shared__ int pick[16];
        __shared__ int on_cpu;
        const int t = blockIdx.y, n = a.n, k = a.k;
        const float* logits = a.logits + (size_t) t * 1024;
        const float* bias = a.bias;
        if (a.bias_vl != nullptr && ((a.vl >> t) & 1u)) bias = a.bias_vl;
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const float l = logits[i];
            const float sp = l > 20.0f ? l : log1pf(expf(l));
            sc[i] = sqrtf(sp);
            bs[i] = sc[i] + bias[i];
            if (a.prior > 0.0f && a.vram[i] != 0ull) bs[i] += a.prior;   // (route_publish_kernel's prior)
        }
        __syncthreads();
        const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
        unsigned nf = 0u;   // (thread 0's: the picks that found no finite score)
        if (a.warp_topk) {   // (DS4_ROUTE_WARP: warp 0 alone, the same rule - the largest score, then the lowest index)
            if (wp == 0)
                for (int r = 0; r < k; ++r) {
                    float best = -FLT_MAX;
                    int bix = 0x7fffffff;
                    for (int i = lane; i < n; i += 32)
                        if (bs[i] > best || (bs[i] == best && i < bix)) best = bs[i], bix = i;
                    for (int o = 16; o > 0; o >>= 1) {
                        const float ov = __shfl_xor_sync(0xffffffffu, best, o);
                        const int oi = __shfl_xor_sync(0xffffffffu, bix, o);
                        if (ov > best || (ov == best && oi < bix)) best = ov, bix = oi;
                    }
                    if (lane == 0) {
                        int ix = bix;
                        if (ix >= n) ix = 0, nf |= 1u << r;
                        pick[r] = ix;
                        bs[ix] = -FLT_MAX;
                    }
                    __syncwarp();
                }
            __syncthreads();
        } else
        for (int r = 0; r < k; ++r) {
            float best = -FLT_MAX;
            int bix = 0x7fffffff;
            for (int i = threadIdx.x; i < n; i += blockDim.x)
                if (bs[i] > best || (bs[i] == best && i < bix)) best = bs[i], bix = i;
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, best, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bix, o);
                if (ov > best || (ov == best && oi < bix)) best = ov, bix = oi;
            }
            if (lane == 0) bv[wp] = best, bi[wp] = bix;
            __syncthreads();
            if (threadIdx.x == 0) {
                float b = -FLT_MAX;
                int ix = 0x7fffffff;
                for (int q = 0; q < (int) (blockDim.x >> 5); ++q)
                    if (bv[q] > b || (bv[q] == b && bi[q] < ix)) b = bv[q], ix = bi[q];
                if (ix >= n) ix = 0, nf |= 1u << r;   // (no finite score left in the row: a pick in bounds, no weight)
                pick[r] = ix;
                bs[ix] = -FLT_MAX;
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            float s = 0.0f;
            for (int r = 0; r < k; ++r) s += ((nf >> r) & 1u) ? 0.0f : sc[pick[r]];
            int cpu = 0;
            float sk;
            const unsigned keep = route_keep(sc, pick, k, s, a.rs_w, a.rs_k, sk) & ~nf;   // (a pick with no score: dropped)
            for (int r = 0; r < k; ++r) {
                const bool kept = (keep >> r) & 1u;
                const float wv = kept ? sc[pick[r]] / (sk + 1e-20f) * a.route_scale : 0.0f;
                a.idx[(size_t) t * kPicks + r] = pick[r];
                a.w[(size_t) t * kPicks + r] = wv;
                a.plan_ptr[(size_t) t * kPicks + r] = kept ? a.vram[pick[r]] : 0ull;
                cpu |= kept && a.vram[pick[r]] == 0ull;
                if (a.req != nullptr) {
                    a.req->ids[t][r] = kept ? pick[r] : -1;
                    a.req->w[t][r] = wv;
                }
            }
            on_cpu = cpu;
        }
        __syncthreads();
        if (a.req != nullptr && on_cpu && a.x_sent == 0)
            for (int i = threadIdx.x; i < a.dim; i += blockDim.x) a.req->x[t][i] = a.x[(size_t) t * a.dim + i];
        route_pair_arrive(a);
        return;
    }
    __shared__ float bs[1024];
    __shared__ float bv[32];
    __shared__ int bi[32];
    const int t = blockIdx.y, n = a.a_n, m = a.m, off = a.off;
    const float* logits = a.a_logits + (size_t) t * 1024;
    const float* bias = a.a_bias;
    Req* req = a.req;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float l = logits[i];
        const float sp = l > 20.0f ? l : log1pf(expf(l));
        bs[i] = sqrtf(sp) + bias[i];
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    if (a.warp_topk) {   // (DS4_ROUTE_WARP: as block 0's)
        if (wp == 0)
            for (int r = 0; r < m; ++r) {
                float best = -FLT_MAX;
                int bix = 0x7fffffff;
                for (int i = lane; i < n; i += 32)
                    if (bs[i] > best || (bs[i] == best && i < bix)) best = bs[i], bix = i;
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, best, o);
                    const int oi = __shfl_xor_sync(0xffffffffu, bix, o);
                    if (ov > best || (ov == best && oi < bix)) best = ov, bix = oi;
                }
                if (lane == 0) {
                    req->ahead[t][off + r] = bix < n ? bix : -1;
                    if (bix < n) bs[bix] = -FLT_MAX;
                }
                __syncwarp();
            }
        route_pair_arrive(a);
        return;
    }
    for (int r = 0; r < m; ++r) {
        float best = -FLT_MAX;
        int bix = 0x7fffffff;
        for (int i = threadIdx.x; i < n; i += blockDim.x)
            if (bs[i] > best || (bs[i] == best && i < bix)) best = bs[i], bix = i;
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bix, o);
            if (ov > best || (ov == best && oi < bix)) best = ov, bix = oi;
        }
        if (lane == 0) bv[wp] = best, bi[wp] = bix;
        __syncthreads();
        if (threadIdx.x == 0) {
            float b = -FLT_MAX;
            int ix = 0x7fffffff;
            for (int q = 0; q < (int) (blockDim.x >> 5); ++q)
                if (bv[q] > b || (bv[q] == b && bi[q] < ix)) b = bv[q], ix = bi[q];
            req->ahead[t][off + r] = ix < n ? ix : -1;
            if (ix < n) bs[ix] = -FLT_MAX;
        }
        __syncthreads();
    }
    route_pair_arrive(a);
}

__global__ void publish_kernel(Req* req, int T, unsigned seq, int na0, int na1, Resp* resp, int* cpu_any,
                               const unsigned* host_done) {
    pdl_wait();
    pdl_trigger();
    req->na[0] = na0;
    req->na[1] = na1;
    req->T = T;
    const bool chk_self = resp != nullptr && cpu_any != nullptr;
    int any = 1;
    if (chk_self) {
        any = *(volatile int*) cpu_any;
        *cpu_any = 0;
    }
    const bool do_self = chk_self && !any && (int) (seq - *(volatile const unsigned*) host_done) < kRing / 2;
    if (do_self) {
        for (int t = 0; t < T; ++t) resp->cpu[t] = 0, resp->pmask[t] = 0;
    }
    __threadfence_system();
    *(volatile unsigned*) &req->seq = seq;
    if (do_self) *(volatile unsigned*) &resp->seq = seq;
}

__global__ void wait_seq_kernel(const unsigned* seq_ptr, unsigned seq) {
    pdl_wait();
    if (threadIdx.x != 0) return;
    while (*(volatile const unsigned*) seq_ptr != seq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(200);
#endif
    }
    __threadfence_system();
    pdl_trigger();   // (only now: a kernel waiting behind a spin could hold the multiprocessors its flag's writer needs)
}

// Single-block fused wait + combine for T == 1: only thread 0 polls host-mapped seq_ptr (zero extra PCIe pollers),
// then all 256 threads add cpu_part (when *cpu_flag != 0) and sh_out to out in exact moe_down_kernel F32 order.
__global__ void __launch_bounds__(256) wait_seq_add_kernel(const unsigned* seq_ptr, unsigned seq,
                                                           const float* __restrict__ cpu_part, const int* cpu_flag,
                                                           const float* __restrict__ sh_out, float* __restrict__ out,
                                                           int dim) {
    pdl_wait();
    __shared__ int has_cpu;
    if (threadIdx.x == 0) {
        if (seq_ptr != nullptr) {
            while (*(volatile const unsigned*) seq_ptr != seq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                __nanosleep(200);
#endif
            }
            __threadfence_system();
        }
        has_cpu = (cpu_flag != nullptr && *(volatile const int*) cpu_flag != 0) ? 1 : 0;
    }
    __syncthreads();
    pdl_trigger();
    const int hc = has_cpu;
    if ((dim & 3) == 0) {
        const int n4 = dim >> 2;
        float4* __restrict__ o4 = (float4*) out;
        const float4* __restrict__ s4 = (const float4*) sh_out;
        if (hc) {
            const float4* __restrict__ c4 = (const float4*) cpu_part;
            for (int i = threadIdx.x; i < n4; i += 256) {
                float4 m = o4[i];
                const float4 cp = c4[i];
                m.x = __fadd_rn(m.x, cp.x);
                m.y = __fadd_rn(m.y, cp.y);
                m.z = __fadd_rn(m.z, cp.z);
                m.w = __fadd_rn(m.w, cp.w);
                if (s4 != nullptr) {
                    const float4 sh = s4[i];
                    m.x = __fadd_rn(m.x, sh.x);
                    m.y = __fadd_rn(m.y, sh.y);
                    m.z = __fadd_rn(m.z, sh.z);
                    m.w = __fadd_rn(m.w, sh.w);
                }
                o4[i] = m;
            }
        } else if (s4 != nullptr) {
            for (int i = threadIdx.x; i < n4; i += 256) {
                float4 m = o4[i];
                const float4 sh = s4[i];
                m.x = __fadd_rn(m.x, sh.x);
                m.y = __fadd_rn(m.y, sh.y);
                m.z = __fadd_rn(m.z, sh.z);
                m.w = __fadd_rn(m.w, sh.w);
                o4[i] = m;
            }
        }
    } else {
        for (int r = threadIdx.x; r < dim; r += 256) {
            float m = out[r];
            if (hc) m = __fadd_rn(m, cpu_part[r]);
            if (sh_out != nullptr) m = __fadd_rn(m, sh_out[r]);
            out[r] = m;
        }
    }
}

// (DS4_ATTN_PF) wait_seq_pf: wait_seq_kernel's wait in block 0, a read ahead in the others (ds4_kernels.cuh).  stop
// is read with each step's loads (issued after them, waited for with them) so the step does not wait for it alone;
// stop[1] is the sink
__global__ void __launch_bounds__(256) wait_seq_pf_kernel(const unsigned* seq_ptr, unsigned seq, const PfSet pf,
                                                          unsigned* stop, unsigned tok) {
    pdl_wait();
    if (blockIdx.x == 0) {
        if (threadIdx.x != 0) return;
        while (*(volatile const unsigned*) seq_ptr != seq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(200);
#endif
        }
        __threadfence_system();
        *(volatile unsigned*) stop = tok;
        pdl_trigger();   // (as wait_seq_kernel's)
        return;
    }
    constexpr int U = 8;
    const size_t st = (size_t) (gridDim.x - 1) * blockDim.x, t0 = (size_t) (blockIdx.x - 1) * blockDim.x + threadIdx.x;
    uint32_t acc = 0u;
    if (*(volatile const unsigned*) stop == tok) return;   // (the answer was in before this block started)
    for (int k = 0; k < pf.nr; ++k) {
        const uint4* p = pf.p[k];
        const size_t n = pf.n[k];
        for (size_t i = t0; i < n; i += U * st) {
            uint4 v[U];
#pragma unroll
            for (int u = 0; u < U; ++u) v[u] = i + u * st < n ? p[i + u * st] : make_uint4(0u, 0u, 0u, 0u);
            const unsigned sv = *(volatile const unsigned*) stop;
#pragma unroll
            for (int u = 0; u < U; ++u) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
            if (sv == tok) goto done;
        }
    }
done:
    if (acc == 0x9e3779b9u) atomicAdd(stop + 1, 1u);
}

__global__ void __launch_bounds__(256) helper_take_kernel(const Req* req, unsigned seq, int k, int dim,
                                                          const unsigned long long* __restrict__ tab, int n,
                                                          unsigned long long* plan, float* w, float* x, unsigned* ack,
                                                          const unsigned* quit) {
    __shared__ int live;
    if (threadIdx.x == 0) {   // (the request in host-mapped memory: read as the host's answers are, volatile)
        unsigned v;
        while ((int) ((v = *(volatile const unsigned*) &req->seq) - seq) < 0 && *(volatile const unsigned*) quit == 0u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            __nanosleep(200);
#endif
        }
        __threadfence_system();
        live = v == seq;
    }
    __syncthreads();
    const volatile Req* r = req;
    const int T = live ? min(max(r->T, 1), kWin) : 0;
    for (int j = threadIdx.x; j < kWin * kPicks; j += blockDim.x) {
        const int t = j / kPicks, i = j % kPicks;
        unsigned long long p = 0ull;
        if (t < T && i < k) {
            const int e = r->ids[t][i];
            if (e >= 0 && e < n) p = tab[e];
        }
        plan[j] = p;
        w[j] = p != 0ull ? r->w[t][i] : 0.0f;
    }
    for (int j = threadIdx.x; j < T * dim; j += blockDim.x) x[j] = r->x[j / dim][j % dim];
    __syncthreads();
    if (threadIdx.x == 0 && live) {
        __threadfence_system();
        *(volatile unsigned*) ack = seq;
    }
}

__global__ void signal_seq_kernel(unsigned* flag, unsigned seq) {
    __threadfence_system();
    *(volatile unsigned*) flag = seq;
}

__global__ void init_pre_kernel(float* pre, int T) {
    pdl_wait();
    pdl_trigger();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T * 8) pre[i] = (i % 8) == 0 ? 1.0f : 0.0f;
}


// a segment's copy unit: 16 bytes where its ends and its size allow, else 4, else 1 (the packed FP4 index keys' rows
// are 68 bytes: a window's rows start and end off the 16)
__host__ __device__ __forceinline__ size_t xfer_unit(const Xfer& x, int i) {
    const size_t a = (size_t) x.src[i] | (size_t) x.dst[i] | x.bytes[i];
    return (a & 15) == 0 ? 16 : (a & 3) == 0 ? 4 : 1;
}
__host__ __device__ __forceinline__ size_t xfer_units(const Xfer& x) {
    size_t total = 0;
    for (int i = 0; i < x.n; ++i) total += x.bytes[i] / xfer_unit(x, i);
    return total;
}

// the hand-offs through host-mapped memory: a grid-stride copy of the segments (a unit a thread), then (put, flag
// given) the last block to finish sets the flag after a system fence; a get first waits for the flag
__device__ __forceinline__ void xfer_copy(const Xfer& x, bool from_host) {
    const size_t total = xfer_units(x);
    for (size_t q = (size_t) blockIdx.x * blockDim.x + threadIdx.x; q < total; q += (size_t) gridDim.x * blockDim.x) {
        size_t r = q;
        int i = 0;
        while (r >= x.bytes[i] / xfer_unit(x, i)) r -= x.bytes[i] / xfer_unit(x, i), ++i;
        const size_t u = xfer_unit(x, i);
        if (u == 16) {
            const uint4* src = (const uint4*) x.src[i] + r;
            ((uint4*) x.dst[i])[r] = from_host ? ld_fresh(src) : *src;
        } else if (u == 4) {
            const unsigned* src = (const unsigned*) x.src[i] + r;
            ((unsigned*) x.dst[i])[r] = from_host ? ld_fresh(src) : *src;
        } else {
            const unsigned char* src = (const unsigned char*) x.src[i] + r;
            ((unsigned char*) x.dst[i])[r] = from_host ? ld_fresh_byte(src) : *src;
        }
    }
}

__global__ void __launch_bounds__(kThreads) xfer_put_kernel(const Xfer x, unsigned* flag, unsigned seq, unsigned* cnt) {
    pdl_wait();
    pdl_trigger();
    xfer_copy(x, false);
    if (flag == nullptr) return;
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0 && atomicAdd(cnt, 1u) == gridDim.x - 1) {
        *cnt = 0u;
        __threadfence_system();
        *(volatile unsigned*) flag = seq;
    }
}

__device__ __forceinline__ void wait_at_least(const unsigned* flag, unsigned seq) {
    while ((int) (*(volatile const unsigned*) flag - seq) < 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(100);
#endif
    }
}

__global__ void __launch_bounds__(kThreads) xfer_get_kernel(const Xfer x, const unsigned* flag, unsigned seq) {
    pdl_wait();
    if (threadIdx.x == 0) wait_at_least(flag, seq);
    __syncthreads();
    pdl_trigger();   // (after the wait, as wait_seq_kernel's)
    xfer_copy(x, true);
}

__global__ void wait_flags_kernel(const unsigned* flags, int n, int stride, unsigned seq) {
    pdl_wait();
    if (threadIdx.x != 0) return;
    for (int i = 0; i < n; ++i) wait_at_least(flags + (size_t) i * stride, seq);
    __threadfence_system();
    pdl_trigger();   // (after the wait, as wait_seq_kernel's)
}
// a batch of table entries: *pairs[2i] = pairs[2i + 1] (the expert cache's recent slots, between windows)
__global__ void tab_set_kernel(const unsigned long long* __restrict__ pairs, int n) {
    pdl_wait();
    pdl_trigger();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) *(unsigned long long*) pairs[2 * i] = pairs[2 * i + 1];
}
__global__ void set_flag_kernel(unsigned* flag, unsigned v) {
    pdl_wait();
    pdl_trigger();
    __threadfence_system();
    *(volatile unsigned*) flag = v;
}

// three members or more: a reduce-scatter and an all-gather in one launch, a block a contiguous range of the row cut
// in nm chunks.  The block puts its range of this member's partial out and flags it; once every member's flag of the
// range is up it sums chunk mi of the range in member order (ar_sum_kernel's sums, bit for bit), puts that out and
// flags it; once every member's sum flag is up it reads the other chunks' sums.  Each member reads about two rows over
// PCIe whatever nm is, where every member reading every other row grows with nm
__global__ void __launch_bounds__(kThreads) ar_rs_kernel(float* x, int n4, float* rows, float* sums, size_t stride,
                                                        unsigned* bflags, int nm, int mi, int slot, int slots,
                                                        unsigned seq) {
    pdl_wait();   // (no pdl_trigger: it waits for the other members mid-kernel - wait_seq_kernel's rule)
    float4* x4 = (float4*) x;
    const int per = (n4 + (int) gridDim.x - 1) / (int) gridDim.x;
    const int lo = blockIdx.x * per, hi = min(n4, lo + per), cs = (hi - lo + nm - 1) / nm;
    auto rflag = [&](int m) { return bflags + (((size_t) m * slots + slot) * kArBlocks + blockIdx.x) * 8; };
    auto sflag = [&](int m) {
        return bflags + ((((size_t) nm + m) * slots + slot) * kArBlocks + blockIdx.x) * 8;
    };
    auto row = [&](int m) { return (float4*) (rows + ((size_t) m * slots + slot) * stride); };
    float4* sum = (float4*) (sums + (size_t) slot * stride);
    if (lo < hi) {
        float4* mine = row(mi);
        for (int q = lo + threadIdx.x; q < hi; q += blockDim.x) mine[q] = x4[q];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*) rflag(mi) = seq;
    if ((int) threadIdx.x < nm && (int) threadIdx.x != mi) wait_at_least(rflag(threadIdx.x), seq);
    __syncthreads();
    const int c0 = min(hi, lo + mi * cs), c1 = min(hi, c0 + cs);
    for (int q = c0 + threadIdx.x; q < c1; q += blockDim.x) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int m = 0; m < nm; ++m) {
            const float4 p = m == mi ? x4[q] : ld_fresh(row(m) + q);
            if (m == 0) v = p;
            else {
                v.x = __fadd_rn(v.x, p.x);
                v.y = __fadd_rn(v.y, p.y);
                v.z = __fadd_rn(v.z, p.z);
                v.w = __fadd_rn(v.w, p.w);
            }
        }
        sum[q] = v;
        x4[q] = v;
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*) sflag(mi) = seq;
    if ((int) threadIdx.x < nm && (int) threadIdx.x != mi) wait_at_least(sflag(threadIdx.x), seq);
    __syncthreads();
    for (int q = lo + threadIdx.x; q < hi; q += blockDim.x)
        if (q < c0 || q >= c1) x4[q] = ld_fresh(sum + q);
}

// ar_rs_kernel with the rows and the sums in FP16 (DS4_AR_F16): half the bytes over PCIe.  Every member's partial is
// rounded to FP16 (the owner's too), summed in F32 in member order, the sum rounded to FP16 - and every member, the
// owner too, takes that rounded sum, so the members' copies of the stream stay the same
__device__ __forceinline__ uint2 to_h4(float4 v) {
    const __half2 a = __floats2half2_rn(v.x, v.y), b = __floats2half2_rn(v.z, v.w);
    return make_uint2(*(const unsigned*) &a, *(const unsigned*) &b);
}
__device__ __forceinline__ float4 from_h4(uint2 u) {
    const float2 a = __half22float2(*(const __half2*) &u.x), b = __half22float2(*(const __half2*) &u.y);
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float4 sat4(float4 v) {   // (FP16's range: a partial past it saturates instead of inf)
    const float m = 65504.0f;
    return make_float4(fminf(fmaxf(v.x, -m), m), fminf(fmaxf(v.y, -m), m), fminf(fmaxf(v.z, -m), m), fminf(fmaxf(v.w, -m), m));
}
__global__ void __launch_bounds__(kThreads) ar_rs16_kernel(float* x, int n4, float* rows, float* sums, size_t stride,
                                                          unsigned* bflags, int nm, int mi, int slot, int slots,
                                                          unsigned seq) {
    pdl_wait();   // (no pdl_trigger: it waits for the other members mid-kernel - wait_seq_kernel's rule)
    float4* x4 = (float4*) x;
    const int per = (n4 + (int) gridDim.x - 1) / (int) gridDim.x;
    const int lo = blockIdx.x * per, hi = min(n4, lo + per), cs = (hi - lo + nm - 1) / nm;
    auto rflag = [&](int m) { return bflags + (((size_t) m * slots + slot) * kArBlocks + blockIdx.x) * 8; };
    auto sflag = [&](int m) {
        return bflags + ((((size_t) nm + m) * slots + slot) * kArBlocks + blockIdx.x) * 8;
    };
    auto row = [&](int m) { return (uint2*) (rows + ((size_t) m * slots + slot) * stride); };   // (FP16: half a row)
    uint2* sum = (uint2*) (sums + (size_t) slot * stride);
    if (lo < hi) {
        uint2* mine = row(mi);
        for (int q = lo + threadIdx.x; q < hi; q += blockDim.x) mine[q] = to_h4(sat4(x4[q]));
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*) rflag(mi) = seq;
    if ((int) threadIdx.x < nm && (int) threadIdx.x != mi) wait_at_least(rflag(threadIdx.x), seq);
    __syncthreads();
    const int c0 = min(hi, lo + mi * cs), c1 = min(hi, c0 + cs);
    for (int q = c0 + threadIdx.x; q < c1; q += blockDim.x) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int m = 0; m < nm; ++m) {
            const uint2 u = m == mi ? to_h4(sat4(x4[q])) : ld_fresh(row(m) + q);
            const float4 p = from_h4(u);
            if (m == 0) v = p;
            else {
                v.x = __fadd_rn(v.x, p.x);
                v.y = __fadd_rn(v.y, p.y);
                v.z = __fadd_rn(v.z, p.z);
                v.w = __fadd_rn(v.w, p.w);
            }
        }
        const uint2 s16 = to_h4(sat4(v));
        sum[q] = s16;
        x4[q] = from_h4(s16);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*) sflag(mi) = seq;
    if ((int) threadIdx.x < nm && (int) threadIdx.x != mi) wait_at_least(sflag(threadIdx.x), seq);
    __syncthreads();
    for (int q = lo + threadIdx.x; q < hi; q += blockDim.x)
        if (q < c0 || q >= c1) x4[q] = from_h4(ld_fresh(sum + q));
}

// 16-byte uint4 coalesced PCIe version of ar_rs16_kernel (8 FP16 values/thread, half the PCIe transactions,
// bit-for-bit identical member-order F32 summation and FP16 wire rounding).
__device__ __forceinline__ void hc_post4(const float4 v, int t, int e0, const HcPost& hp);

template <bool kPost = false>
__global__ void __launch_bounds__(kThreads, 2) ar_rs16_u4_kernel(float* x, int n8, float* rows, float* sums,
                                                                 size_t stride, unsigned* bflags, int nm, int mi,
                                                                 int slot, int slots, unsigned seq,
                                                                 HcPost hp = HcPost()) {
    pdl_wait();   // (no pdl_trigger: waits for peers mid-kernel)
    float4* x4 = (float4*) x;
    const int per = (n8 + (int) gridDim.x - 1) / (int) gridDim.x;
    const int lo = blockIdx.x * per, hi = min(n8, lo + per), cs = (hi - lo + nm - 1) / nm;
    auto rflag = [&](int m) { return bflags + (((size_t) m * slots + slot) * kArBlocks + blockIdx.x) * 8; };
    auto sflag = [&](int m) {
        return bflags + ((((size_t) nm + m) * slots + slot) * kArBlocks + blockIdx.x) * 8;
    };
    auto row = [&](int m) { return (uint4*) (rows + ((size_t) m * slots + slot) * stride); };
    uint4* sum = (uint4*) (sums + (size_t) slot * stride);
    if (lo < hi) {
        uint4* mine = row(mi);
        for (int q = lo + threadIdx.x; q < hi; q += blockDim.x) {
            const uint2 h0 = to_h4(sat4(x4[2 * q]));
            const uint2 h1 = to_h4(sat4(x4[2 * q + 1]));
            mine[q] = make_uint4(h0.x, h0.y, h1.x, h1.y);
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*) rflag(mi) = seq;
    if ((int) threadIdx.x < nm && (int) threadIdx.x != mi) wait_at_least(rflag(threadIdx.x), seq);
    __syncthreads();
    const int c0 = min(hi, lo + mi * cs), c1 = min(hi, c0 + cs);
    for (int q = c0 + threadIdx.x; q < c1; q += blockDim.x) {
        float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int m = 0; m < nm; ++m) {
            uint4 u;
            if (m == mi) {
                const uint2 h0 = to_h4(sat4(x4[2 * q]));
                const uint2 h1 = to_h4(sat4(x4[2 * q + 1]));
                u = make_uint4(h0.x, h0.y, h1.x, h1.y);
            } else {
                u = ld_fresh(row(m) + q);
            }
            const float4 p0 = from_h4(make_uint2(u.x, u.y));
            if (m == 0) {
                v0 = p0;
            } else {
                v0.x = __fadd_rn(v0.x, p0.x);
                v0.y = __fadd_rn(v0.y, p0.y);
                v0.z = __fadd_rn(v0.z, p0.z);
                v0.w = __fadd_rn(v0.w, p0.w);
            }
            const float4 p1 = from_h4(make_uint2(u.z, u.w));
            if (m == 0) {
                v1 = p1;
            } else {
                v1.x = __fadd_rn(v1.x, p1.x);
                v1.y = __fadd_rn(v1.y, p1.y);
                v1.z = __fadd_rn(v1.z, p1.z);
                v1.w = __fadd_rn(v1.w, p1.w);
            }
        }
        const uint2 s0 = to_h4(sat4(v0));
        const uint2 s1 = to_h4(sat4(v1));
        sum[q] = make_uint4(s0.x, s0.y, s1.x, s1.y);
        const float4 out0 = from_h4(s0);
        const float4 out1 = from_h4(s1);
        x4[2 * q] = out0;
        x4[2 * q + 1] = out1;
        if constexpr (kPost) {
            const int i0 = 8 * q;
            const int t0 = i0 / hp.dim;
            hc_post4(out0, t0, i0 - t0 * hp.dim, hp);
            const int i1 = i0 + 4;
            const int t1 = i1 / hp.dim;
            hc_post4(out1, t1, i1 - t1 * hp.dim, hp);
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*) sflag(mi) = seq;
    if ((int) threadIdx.x < nm && (int) threadIdx.x != mi) wait_at_least(sflag(threadIdx.x), seq);
    __syncthreads();
    for (int q = lo + threadIdx.x; q < hi; q += blockDim.x)
        if (q < c0 || q >= c1) {
            const uint4 u = ld_fresh(sum + q);
            const float4 out0 = from_h4(make_uint2(u.x, u.y));
            const float4 out1 = from_h4(make_uint2(u.z, u.w));
            x4[2 * q] = out0;
            x4[2 * q + 1] = out1;
            if constexpr (kPost) {
                const int i0 = 8 * q;
                const int t0 = i0 / hp.dim;
                hc_post4(out0, t0, i0 - t0 * hp.dim, hp);
                const int i1 = i0 + 4;
                const int t1 = i1 / hp.dim;
                hc_post4(out1, t1, i1 - t1 * hp.dim, hp);
            }
        }
}

// Clean-room block-scaled 8-bit (Q8, 32-float groups with FP16 scale) TP allreduce over PCIe:
// Cuts PCIe payload by 47% vs FP16 (1.0625 B/float vs 2.0 B/float) with 7-bit mantissa precision per 32 floats
// and 8x deduplicated scale reads per warp. Fuses hc_post4 when kPost=true (opt-in via DS4_AR_Q8=1).
__device__ __forceinline__ uint32_t ar_q8_pack4(float4 v, float inv) {
    auto e = [&](float f) -> uint32_t {
        const int iv = __float2int_rn(fminf(fmaxf(f * inv, -127.0f), 127.0f));
        return static_cast<uint32_t>(static_cast<int8_t>(iv)) & 0xffu;
    };
    return e(v.x) | (e(v.y) << 8) | (e(v.z) << 16) | (e(v.w) << 24);
}
__device__ __forceinline__ float4 ar_q8_unpack4(uint32_t u, float sc) {
    return make_float4(static_cast<float>(static_cast<int8_t>(u & 0xffu)) * sc,
                       static_cast<float>(static_cast<int8_t>((u >> 8) & 0xffu)) * sc,
                       static_cast<float>(static_cast<int8_t>((u >> 16) & 0xffu)) * sc,
                       static_cast<float>(static_cast<int8_t>((u >> 24) & 0xffu)) * sc);
}

template <bool kPost = false>
__global__ void __launch_bounds__(kThreads, 2)
ar_ag8_kernel(float* x, int n32, float* rows, size_t stride, unsigned* bflags, int nm, int mi, int slot, int slots,
              unsigned seq, HcPost hp = HcPost()) {
    pdl_wait();
    float4* x4 = reinterpret_cast<float4*>(x);
    const int n_bytes = n32 << 5;
    const int per_b = (n32 + static_cast<int>(gridDim.x) - 1) / static_cast<int>(gridDim.x);
    const int lo_b = static_cast<int>(blockIdx.x) * per_b;
    const int hi_b = min(n32, lo_b + per_b);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int sl = lane & 7;
    const int sub_base = lane & ~7;
    const int b_step = static_cast<int>(blockDim.x) >> 3;
    auto rflag = [&](int m) { return bflags + (((size_t) m * slots + slot) * kArBlocks + blockIdx.x) * 8; };
    auto row_q = [&](int m) {
        return reinterpret_cast<uint32_t*>(rows + ((size_t) m * slots + slot) * stride);
    };
    auto row_sc = [&](int m) {
        uint8_t* p = reinterpret_cast<uint8_t*>(rows + ((size_t) m * slots + slot) * stride);
        return reinterpret_cast<uint16_t*>(p + n_bytes);
    };
    uint32_t* my_q = row_q(mi);
    uint16_t* my_sc = row_sc(mi);
    for (int b0 = lo_b; b0 < hi_b; b0 += b_step) {
        const int b = b0 + (static_cast<int>(threadIdx.x) >> 3);
        const bool in = b < hi_b;
        const int q = (b << 3) + sl;
        const float4 v = in ? x4[q] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        const __half sh = __float2half_rn(am * (1.0f / 127.0f));
        const float sc = __half2float(sh);
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        if (in) {
            my_q[q] = ar_q8_pack4(v, inv);
            if (sl == 0) my_sc[b] = __half_as_ushort(sh);
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*) rflag(mi) = seq;
    if (static_cast<int>(threadIdx.x) < nm && static_cast<int>(threadIdx.x) != mi)
        wait_at_least(rflag(static_cast<int>(threadIdx.x)), seq);
    __syncthreads();
    for (int b0 = lo_b; b0 < hi_b; b0 += b_step) {
        const int b = b0 + (static_cast<int>(threadIdx.x) >> 3);
        const bool in = b < hi_b;
        const int q = (b << 3) + sl;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int m = 0; m < nm; ++m) {
            float4 p;
            if (m == mi) {
                p = in ? x4[q] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            } else {
                const uint16_t sh = (in && sl == 0) ? ld_fresh(row_sc(m) + b) : 0u;
                const float sc = __shfl_sync(0xffffffffu, __half2float(__ushort_as_half(sh)), sub_base);
                const uint32_t u = in ? ld_fresh(row_q(m) + q) : 0u;
                p = ar_q8_unpack4(u, sc);
            }
            if (m == 0) acc = p;
            else {
                acc.x = __fadd_rn(acc.x, p.x);
                acc.y = __fadd_rn(acc.y, p.y);
                acc.z = __fadd_rn(acc.z, p.z);
                acc.w = __fadd_rn(acc.w, p.w);
            }
        }
        if (in) {
            x4[q] = acc;
            if constexpr (kPost) {
                const int i = q << 2;
                const int t = i / hp.dim;
                hc_post4(acc, t, i - t * hp.dim, hp);
            }
        }
    }
}

template <bool kPost = false>
__global__ void __launch_bounds__(kThreads, 2)
ar_rs8_kernel(float* x, int n32, float* rows, float* sums, size_t stride, unsigned* bflags, int nm, int mi, int slot,
              int slots, unsigned seq, HcPost hp = HcPost()) {
    pdl_wait();
    float4* x4 = reinterpret_cast<float4*>(x);
    const int n_bytes = n32 << 5;
    const int per_b = (n32 + static_cast<int>(gridDim.x) - 1) / static_cast<int>(gridDim.x);
    const int lo_b = static_cast<int>(blockIdx.x) * per_b;
    const int hi_b = min(n32, lo_b + per_b);
    const int cs_b = (hi_b - lo_b + nm - 1) / nm;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int sl = lane & 7;
    const int sub_base = lane & ~7;
    const int b_step = static_cast<int>(blockDim.x) >> 3;
    auto rflag = [&](int m) { return bflags + (((size_t) m * slots + slot) * kArBlocks + blockIdx.x) * 8; };
    auto sflag = [&](int m) { return bflags + ((((size_t) nm + m) * slots + slot) * kArBlocks + blockIdx.x) * 8; };
    auto row_q = [&](int m) {
        return reinterpret_cast<uint32_t*>(rows + ((size_t) m * slots + slot) * stride);
    };
    auto row_sc = [&](int m) {
        uint8_t* p = reinterpret_cast<uint8_t*>(rows + ((size_t) m * slots + slot) * stride);
        return reinterpret_cast<uint16_t*>(p + n_bytes);
    };
    uint32_t* sum_q = reinterpret_cast<uint32_t*>(sums + (size_t) slot * stride);
    uint16_t* sum_sc = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(sums + (size_t) slot * stride) + n_bytes);
    uint32_t* my_q = row_q(mi);
    uint16_t* my_sc = row_sc(mi);
    for (int b0 = lo_b; b0 < hi_b; b0 += b_step) {
        const int b = b0 + (static_cast<int>(threadIdx.x) >> 3);
        const bool in = b < hi_b;
        const int q = (b << 3) + sl;
        const float4 v = in ? x4[q] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        const __half sh = __float2half_rn(am * (1.0f / 127.0f));
        const float sc = __half2float(sh);
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        if (in) {
            my_q[q] = ar_q8_pack4(v, inv);
            if (sl == 0) my_sc[b] = __half_as_ushort(sh);
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*) rflag(mi) = seq;
    if (static_cast<int>(threadIdx.x) < nm && static_cast<int>(threadIdx.x) != mi)
        wait_at_least(rflag(static_cast<int>(threadIdx.x)), seq);
    __syncthreads();
    const int c0_b = min(hi_b, lo_b + mi * cs_b);
    const int c1_b = min(hi_b, c0_b + cs_b);
    for (int b0 = c0_b; b0 < c1_b; b0 += b_step) {
        const int b = b0 + (static_cast<int>(threadIdx.x) >> 3);
        const bool in = b < c1_b;
        const int q = (b << 3) + sl;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int m = 0; m < nm; ++m) {
            float4 p;
            if (m == mi) {
                p = in ? x4[q] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            } else {
                const uint16_t sh = (in && sl == 0) ? ld_fresh(row_sc(m) + b) : 0u;
                const float sc = __shfl_sync(0xffffffffu, __half2float(__ushort_as_half(sh)), sub_base);
                const uint32_t u = in ? ld_fresh(row_q(m) + q) : 0u;
                p = ar_q8_unpack4(u, sc);
            }
            if (m == 0) acc = p;
            else {
                acc.x = __fadd_rn(acc.x, p.x);
                acc.y = __fadd_rn(acc.y, p.y);
                acc.z = __fadd_rn(acc.z, p.z);
                acc.w = __fadd_rn(acc.w, p.w);
            }
        }
        float am = fmaxf(fmaxf(fabsf(acc.x), fabsf(acc.y)), fmaxf(fabsf(acc.z), fabsf(acc.w)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        const __half sh = __float2half_rn(am * (1.0f / 127.0f));
        const float sc = __half2float(sh);
        const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        if (in) {
            const uint32_t pq = ar_q8_pack4(acc, inv);
            sum_q[q] = pq;
            if (sl == 0) sum_sc[b] = __half_as_ushort(sh);
            // Write exact reduced value (or quantized value so all ranks match bit-for-bit!)
            const float4 out = ar_q8_unpack4(pq, sc);
            x4[q] = out;
            if constexpr (kPost) {
                const int i = q << 2;
                const int t = i / hp.dim;
                hc_post4(out, t, i - t * hp.dim, hp);
            }
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*) sflag(mi) = seq;
    if (static_cast<int>(threadIdx.x) < nm && static_cast<int>(threadIdx.x) != mi)
        wait_at_least(sflag(static_cast<int>(threadIdx.x)), seq);
    __syncthreads();
    for (int b0 = lo_b; b0 < hi_b; b0 += b_step) {
        const int b = b0 + (static_cast<int>(threadIdx.x) >> 3);
        const bool other = (b < hi_b) && (b < c0_b || b >= c1_b);
        const uint16_t sh = (other && sl == 0) ? ld_fresh(sum_sc + b) : 0u;
        const float sc = __shfl_sync(0xffffffffu, __half2float(__ushort_as_half(sh)), sub_base);
        if (other) {
            const int q = (b << 3) + sl;
            const float4 out = ar_q8_unpack4(ld_fresh(sum_q + q), sc);
            x4[q] = out;
            if constexpr (kPost) {
                const int i = q << 2;
                const int t = i / hp.dim;
                hc_post4(out, t, i - t * hp.dim, hp);
            }
        }
    }
}

// allreduce_dma's pieces: this member's partial as FP16 (ar_rs16's rounding), its slice's sum from the members' FP16
// partials in member order, and the other slices' sums back to F32
__global__ void ar_to16_kernel(const float4* __restrict__ x, int n4, uint2* __restrict__ h) {
    pdl_wait();
    pdl_trigger();
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += gridDim.x * blockDim.x) h[q] = to_h4(sat4(x[q]));
}
__global__ void ar_sum16_kernel(float4* x, uint2* own, const uint2* __restrict__ peers, size_t pstride, int nm, int mi,
                                int q0, int q1) {
    pdl_wait();
    pdl_trigger();
    for (int q = q0 + blockIdx.x * blockDim.x + threadIdx.x; q < q1; q += gridDim.x * blockDim.x) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int m = 0; m < nm; ++m) {
            const float4 p = from_h4(m == mi ? own[q] : peers[(size_t) m * pstride + (q - q0)]);
            if (m == 0) v = p;
            else {
                v.x = __fadd_rn(v.x, p.x);
                v.y = __fadd_rn(v.y, p.y);
                v.z = __fadd_rn(v.z, p.z);
                v.w = __fadd_rn(v.w, p.w);
            }
        }
        const uint2 s16 = to_h4(sat4(v));
        own[q] = s16;
        x[q] = from_h4(s16);
    }
}
// (the H2D side by the SMs' loads from host memory, the copy engine left to the experts' streaming: a set's sums do
// not queue behind its batches) - the others' partials of slice [q0, q1) read in place, every member's at once
__global__ void ar_sum16_zc_kernel(float4* x, uint2* own, const uint2* rows, size_t rstride, int nm, int mi, int q0,
                                   int q1) {
    pdl_wait();
    pdl_trigger();
    for (int q = q0 + blockIdx.x * blockDim.x + threadIdx.x; q < q1; q += gridDim.x * blockDim.x) {
        uint2 u[8];
#pragma unroll
        for (int m = 0; m < 8; ++m)
            if (m < nm) u[m] = m == mi ? own[q] : ld_fresh(rows + (size_t) m * rstride + q);
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (m >= nm) break;
            const float4 p = from_h4(u[m]);
            if (m == 0) v = p;
            else {
                v.x = __fadd_rn(v.x, p.x);
                v.y = __fadd_rn(v.y, p.y);
                v.z = __fadd_rn(v.z, p.z);
                v.w = __fadd_rn(v.w, p.w);
            }
        }
        const uint2 s16 = to_h4(sat4(v));
        own[q] = s16;
        x[q] = from_h4(s16);
    }
}
__global__ void ar_from16_zc_kernel(float4* x, const uint2* hsum, int n4, int q0, int q1, int r0 = 0) {
    pdl_wait();
    pdl_trigger();
    if ((((r0 | n4 | q0 | q1) & 1) == 0) && (((uintptr_t) hsum & 15) == 0)) {
        const uint4* h4 = (const uint4*) hsum;
        const int r2 = r0 >> 1, n2 = n4 >> 1, a2 = q0 >> 1, b2 = q1 >> 1;
        for (int q = r2 + blockIdx.x * blockDim.x + threadIdx.x; q < n2; q += gridDim.x * blockDim.x) {
            if (q < a2 || q >= b2) {
                const uint4 v = ld_fresh(h4 + q);
                x[q * 2] = from_h4(make_uint2(v.x, v.y));
                x[q * 2 + 1] = from_h4(make_uint2(v.z, v.w));
            }
        }
        return;
    }
    for (int q = r0 + blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += gridDim.x * blockDim.x)
        if (q < q0 || q >= q1) x[q] = from_h4(ld_fresh(hsum + q));
}
// allreduce_dma's FP32 wire (DS4_AR_F16=0): ar_sum16_zc_kernel and ar_from16_zc_kernel with the partials as they are,
// summed in member order (ar_rs_kernel's arithmetic) - this member's from x, the others' read in place from host memory
__global__ void ar_sum_zc_kernel(float4* x, const float4* rows, size_t rstride, int nm, int mi, int q0, int q1) {
    pdl_wait();
    pdl_trigger();
    for (int q = q0 + blockIdx.x * blockDim.x + threadIdx.x; q < q1; q += gridDim.x * blockDim.x) {
        float4 u[8];
#pragma unroll
        for (int m = 0; m < 8; ++m)
            if (m < nm) u[m] = m == mi ? x[q] : ld_fresh(rows + (size_t) m * rstride + q);
        float4 v = u[0];
#pragma unroll
        for (int m = 1; m < 8; ++m) {
            if (m >= nm) break;
            v.x = __fadd_rn(v.x, u[m].x);
            v.y = __fadd_rn(v.y, u[m].y);
            v.z = __fadd_rn(v.z, u[m].z);
            v.w = __fadd_rn(v.w, u[m].w);
        }
        x[q] = v;
    }
}
__global__ void ar_from_zc_kernel(float4* x, const float4* hsum, int n4, int q0, int q1, int r0) {
    pdl_wait();
    pdl_trigger();
    for (int q = r0 + blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += gridDim.x * blockDim.x)
        if (q < q0 || q >= q1) x[q] = ld_fresh(hsum + q);
}

__global__ void ar_from16_kernel(float4* x, const uint2* __restrict__ h, int n4, int q0, int q1) {
    pdl_wait();
    pdl_trigger();
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += gridDim.x * blockDim.x)
        if (q < q0 || q >= q1) x[q] = from_h4(h[q]);
}

// x[i] = the members' partials summed in member order (this member's from x, the others' from their host rows)
__global__ void __launch_bounds__(kThreads) ar_sum_kernel(float* x, int n4, const float* peers, size_t stride,
                                                         const unsigned* flags, int nm, int mi, int slot, int slots,
                                                         unsigned seq) {
    pdl_wait();   // (no pdl_trigger: it waits for the other members mid-kernel - wait_seq_kernel's rule)
    if (threadIdx.x == 0)
        for (int m = 0; m < nm; ++m)
            if (m != mi) wait_at_least(flags + ((size_t) m * slots + slot) * 32, seq);
    __syncthreads();
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += gridDim.x * blockDim.x) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int m = 0; m < nm; ++m) {
            const float4 p = m == mi ? ((const float4*) x)[q]
                                     : ld_fresh((const float4*) (peers + ((size_t) m * slots + slot) * stride) + q);
            if (m == 0) v = p;
            else {
                v.x = __fadd_rn(v.x, p.x);
                v.y = __fadd_rn(v.y, p.y);
                v.z = __fadd_rn(v.z, p.z);
                v.w = __fadd_rn(v.w, p.w);
            }
        }
        ((float4*) x)[q] = v;
    }
}


#if defined(MAYA_USE_HIP) || defined(DS4_CUDA_PEER_AR)
__global__ void __launch_bounds__(kThreads) ar_peer_kernel(float* x, int n4, PeerAr a, int mi, unsigned seq) {
    __shared__ int ready;
    if (threadIdx.x == 0) ready = (*reinterpret_cast<volatile unsigned*>(a.error) & 1u) == 0;
    __syncthreads();
    if (!ready) return; // a previous timed-out call poisons all subsequently queued calls
    const int slot = int(seq & 1u);
    float4* peer = reinterpret_cast<float4*>(a.peer_recv + size_t(slot) * a.stride);
    const float4* received = reinterpret_cast<const float4*>(a.recv + size_t(slot) * a.stride);
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += gridDim.x * blockDim.x)
        peer[q] = reinterpret_cast<const float4*>(x)[q];
    // Every producer's stores must reach the peer before this block publishes completion.
    __threadfence_system();
    __syncthreads();
    const size_t fi = (size_t(slot) * kPeerArBlocks + blockIdx.x) * kPeerArFlagStride;
    if (threadIdx.x == 0) {
        *reinterpret_cast<volatile unsigned*>(a.peer_flags + fi) = seq;
        __threadfence_system();
        // Core cycle counters may move backwards on this hardware; use the steady clock.
        const uint64_t begin = uint64_t(wall_clock64());
        ready = 1;
        unsigned observed;
        while (int((observed = *reinterpret_cast<const volatile unsigned*>(a.flags + fi)) - seq) < 0) {
            const uint64_t elapsed = uint64_t(wall_clock64()) - begin;
            if (elapsed >= a.timeout_ticks) {
                if ((atomicOr(a.error, 1u) & 1u) == 0 && a.failure != nullptr) {
                    a.failure->sequence = seq;
                    a.failure->observed = observed;
                    a.failure->block = blockIdx.x;
                    a.failure->n4 = unsigned(n4);
                    a.failure->rank = unsigned(mi);
                    a.failure->elapsed_ticks = elapsed;
                    a.failure->timeout_ticks = a.timeout_ticks;
                    a.failure->captured = 1;
                }
                ready = 0;
                break;
            }
        }
        __threadfence_system();
    }
    __syncthreads();
    if (!ready) return;
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += gridDim.x * blockDim.x) {
        const float4 local = reinterpret_cast<const float4*>(x)[q];
        const float4 remote = ld_fresh(received + q);
        const float4 left = mi == 0 ? local : remote;
        const float4 right = mi == 0 ? remote : local;
        reinterpret_cast<float4*>(x)[q] = make_float4(__fadd_rn(left.x, right.x), __fadd_rn(left.y, right.y),
                                                    __fadd_rn(left.z, right.z), __fadd_rn(left.w, right.w));
    }
}
#endif

// two members (DS4_AR2, a chunk's all-reduces): the put and the sums pipelined.  Each block cuts its contiguous range
// of the row in pieces of kAr2Piece float4s, puts piece k out, flags it (its progress word: seq << 12 | k + 1, after a
// system fence) and then sums piece k - 1 - so a member's link carries its rows out while it reads the other's in,
// where xfer_put sent the whole row out before ar_sum_kernel read any in.  The other's rows come in 16 bytes a lane
// (ld_fresh_v).  The sums are ar_sum_kernel's: member 0's partial plus member 1's (__fadd_rn), bit for bit.  F16
// (DS4_AR2=2): both partials rounded to FP16 (saturating) on the wire - this member's own too - and summed in F32 in
// member order, so both members' copies stay the same; half the bytes.  A slot is written again two seqs on, after the
// other member read it: its kernel for that seq ended before it put the next one, which this member's next waited for
// (allreduce's argument).  np < 4096 (n4 < 2^31 over 64 blocks of kAr2Piece), so progress words never reach the next
// seq
// (DS4_AR_POST / DS4_LATE_POST) hc_post_kernel's expression for the four values v of row t at e0 .. e0 + 3 (e0 a multiple
// of 4).  With hc 4 a thread's residuals are four 16-byte loads and its outputs four 16-byte stores, the loops unrolled -
// the fused kernels run a block per 1024 values of a row, so the scalar form (64 dependent loads a thread) was a
// latency chain on a few multiprocessors.  Each value is hc_post_kernel's as gfx1100 runs it (its ISA: v_mul post y,
// then v_fmac comb res in j order), written out - the product rounded alone (__fmul_rn), then an fma a term
// (__fmaf_rn): unrolled, the plain expression let the compiler round comb_0 res_0 first and fold post y into it,
// other bits (2 Dec: the --bench first answer's drafts changed)
__device__ __forceinline__ void hc_post4(const float4 v, int t, int e0, const HcPost& hp) {
    const float* rr = hp.res + (size_t) t * hp.hc * hp.dim + e0;
    float* oo = hp.out + (size_t) t * hp.hc * hp.dim + e0;
    const float* pp = hp.post + (size_t) t * 8;
    const float* cc = hp.comb + (size_t) t * 64;
    if (hp.hc == 4) {
        float4 r[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) r[j] = *(const float4*) (rr + (size_t) j * hp.dim);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const float pk = pp[kk];
            float4 a = make_float4(__fmul_rn(pk, v.x), __fmul_rn(pk, v.y), __fmul_rn(pk, v.z), __fmul_rn(pk, v.w));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float c = cc[j * 4 + kk];
                a.x = __fmaf_rn(c, r[j].x, a.x);
                a.y = __fmaf_rn(c, r[j].y, a.y);
                a.z = __fmaf_rn(c, r[j].z, a.z);
                a.w = __fmaf_rn(c, r[j].w, a.w);
            }
            *(float4*) (oo + (size_t) kk * hp.dim) = a;
        }
        return;
    }
    const float vv[4] = {v.x, v.y, v.z, v.w};
    for (int u = 0; u < 4; ++u)
        for (int kk = 0; kk < hp.hc; ++kk) {
            float acc = __fmul_rn(pp[kk], vv[u]);
            for (int j = 0; j < hp.hc; ++j) acc = __fmaf_rn(cc[j * hp.hc + kk], rr[(size_t) j * hp.dim + u], acc);
            oo[(size_t) kk * hp.dim + u] = acc;
        }
}
// Small decode windows (nm = 3..4, n <= ag_max_n floats): 1-shot all-gather + local reduce using 16-byte uint4
// coalesced PCIe stores/loads (8 FP16 values per thread) where aligned, falling back to 8-byte uint2 otherwise.
// Cuts ar_rs16_kernel's two PCIe/UPI barriers + two __threadfence_system() down to one, while keeping exact
// member-order F32 summation and FP16 wire rounding (bit-for-bit identical to ar_rs16_kernel). With kPost=true,
// fuses hc_post4 directly after the sum (bit-for-bit identical to hc_post_kernel).
template <bool kPost = false>
__global__ void __launch_bounds__(kThreads) ar_ag16_u4_kernel(float* x, int n8, float* rows, size_t stride,
                                                              unsigned* bflags, int nm, int mi, int slot, int slots,
                                                              unsigned seq, HcPost hp) {
    pdl_wait();   // (no pdl_trigger: waits for peers mid-kernel)
    float4* x4 = (float4*) x;
    const int per = (n8 + (int) gridDim.x - 1) / (int) gridDim.x;
    const int lo = blockIdx.x * per, hi = min(n8, lo + per);
    auto rflag = [&](int m) { return bflags + (((size_t) m * slots + slot) * kArBlocks + blockIdx.x) * 8; };
    auto row = [&](int m) { return (uint4*) (rows + ((size_t) m * slots + slot) * stride); };
    if (lo < hi) {
        uint4* mine = row(mi);
        for (int q = lo + threadIdx.x; q < hi; q += blockDim.x) {
            const uint2 h0 = to_h4(sat4(x4[2 * q]));
            const uint2 h1 = to_h4(sat4(x4[2 * q + 1]));
            mine[q] = make_uint4(h0.x, h0.y, h1.x, h1.y);
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*) rflag(mi) = seq;
    if ((int) threadIdx.x < nm && (int) threadIdx.x != mi) wait_at_least(rflag(threadIdx.x), seq);
    __syncthreads();
    for (int q = lo + threadIdx.x; q < hi; q += blockDim.x) {
        float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int m = 0; m < nm; ++m) {
            uint2 u0, u1;
            if (m == mi) {
                u0 = to_h4(sat4(x4[2 * q]));
                u1 = to_h4(sat4(x4[2 * q + 1]));
            } else {
                const uint4 u = ld_fresh(row(m) + q);
                u0 = make_uint2(u.x, u.y);
                u1 = make_uint2(u.z, u.w);
            }
            const float4 p0 = from_h4(u0);
            const float4 p1 = from_h4(u1);
            if (m == 0) {
                v0 = p0;
                v1 = p1;
            } else {
                v0.x = __fadd_rn(v0.x, p0.x);
                v0.y = __fadd_rn(v0.y, p0.y);
                v0.z = __fadd_rn(v0.z, p0.z);
                v0.w = __fadd_rn(v0.w, p0.w);
                v1.x = __fadd_rn(v1.x, p1.x);
                v1.y = __fadd_rn(v1.y, p1.y);
                v1.z = __fadd_rn(v1.z, p1.z);
                v1.w = __fadd_rn(v1.w, p1.w);
            }
        }
        const float4 out0 = from_h4(to_h4(sat4(v0)));
        const float4 out1 = from_h4(to_h4(sat4(v1)));
        x4[2 * q] = out0;
        x4[2 * q + 1] = out1;
        if (kPost) {
            const int i0 = 8 * q;
            const int t0 = i0 / hp.dim;
            hc_post4(out0, t0, i0 - t0 * hp.dim, hp);
            const int i1 = i0 + 4;
            const int t1 = i1 / hp.dim;
            hc_post4(out1, t1, i1 - t1 * hp.dim, hp);
        }
    }
}
template <bool kPost = false>
__global__ void __launch_bounds__(kThreads) ar_ag16_kernel(float* x, int n4, float* rows, size_t stride,
                                                           unsigned* bflags, int nm, int mi, int slot, int slots,
                                                           unsigned seq, HcPost hp) {
    pdl_wait();   // (no pdl_trigger: waits for peers mid-kernel)
    float4* x4 = (float4*) x;
    const int per = (n4 + (int) gridDim.x - 1) / (int) gridDim.x;
    const int lo = blockIdx.x * per, hi = min(n4, lo + per);
    auto rflag = [&](int m) { return bflags + (((size_t) m * slots + slot) * kArBlocks + blockIdx.x) * 8; };
    auto row = [&](int m) { return (uint2*) (rows + ((size_t) m * slots + slot) * stride); };
    if (lo < hi) {
        uint2* mine = row(mi);
        for (int q = lo + threadIdx.x; q < hi; q += blockDim.x) mine[q] = to_h4(sat4(x4[q]));
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*) rflag(mi) = seq;
    if ((int) threadIdx.x < nm && (int) threadIdx.x != mi) wait_at_least(rflag(threadIdx.x), seq);
    __syncthreads();
    for (int q = lo + threadIdx.x; q < hi; q += blockDim.x) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int m = 0; m < nm; ++m) {
            const uint2 u = m == mi ? to_h4(sat4(x4[q])) : ld_fresh(row(m) + q);
            const float4 p = from_h4(u);
            if (m == 0) v = p;
            else {
                v.x = __fadd_rn(v.x, p.x);
                v.y = __fadd_rn(v.y, p.y);
                v.z = __fadd_rn(v.z, p.z);
                v.w = __fadd_rn(v.w, p.w);
            }
        }
        const float4 out = from_h4(to_h4(sat4(v)));
        x4[q] = out;
        if (kPost) {
            const int t = (4 * q) / hp.dim;
            hc_post4(out, t, 4 * q - t * hp.dim, hp);
        }
    }
}
// ar_rs16_kernel with fused hc_post4 on both the reduced slice and the gathered slices (bit-for-bit identical to
// ar_rs16_kernel + hc_post_kernel).
__global__ void __launch_bounds__(kThreads) ar_rs16_post_kernel(float* x, int n4, float* rows, float* sums,
                                                                size_t stride, unsigned* bflags, int nm, int mi,
                                                                int slot, int slots, unsigned seq, HcPost hp) {
    pdl_wait();   // (no pdl_trigger: waits for peers mid-kernel)
    float4* x4 = (float4*) x;
    const int per = (n4 + (int) gridDim.x - 1) / (int) gridDim.x;
    const int lo = blockIdx.x * per, hi = min(n4, lo + per), cs = (hi - lo + nm - 1) / nm;
    auto rflag = [&](int m) { return bflags + (((size_t) m * slots + slot) * kArBlocks + blockIdx.x) * 8; };
    auto sflag = [&](int m) {
        return bflags + ((((size_t) nm + m) * slots + slot) * kArBlocks + blockIdx.x) * 8;
    };
    auto row = [&](int m) { return (uint2*) (rows + ((size_t) m * slots + slot) * stride); };
    uint2* sum = (uint2*) (sums + (size_t) slot * stride);
    if (lo < hi) {
        uint2* mine = row(mi);
        for (int q = lo + threadIdx.x; q < hi; q += blockDim.x) mine[q] = to_h4(sat4(x4[q]));
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*) rflag(mi) = seq;
    if ((int) threadIdx.x < nm && (int) threadIdx.x != mi) wait_at_least(rflag(threadIdx.x), seq);
    __syncthreads();
    const int c0 = min(hi, lo + mi * cs), c1 = min(hi, c0 + cs);
    for (int q = c0 + threadIdx.x; q < c1; q += blockDim.x) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int m = 0; m < nm; ++m) {
            const uint2 u = m == mi ? to_h4(sat4(x4[q])) : ld_fresh(row(m) + q);
            const float4 p = from_h4(u);
            if (m == 0) v = p;
            else {
                v.x = __fadd_rn(v.x, p.x);
                v.y = __fadd_rn(v.y, p.y);
                v.z = __fadd_rn(v.z, p.z);
                v.w = __fadd_rn(v.w, p.w);
            }
        }
        const uint2 s16 = to_h4(sat4(v));
        sum[q] = s16;
        const float4 out = from_h4(s16);
        x4[q] = out;
        const int t = (4 * q) / hp.dim;
        hc_post4(out, t, 4 * q - t * hp.dim, hp);
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) *(volatile unsigned*) sflag(mi) = seq;
    if ((int) threadIdx.x < nm && (int) threadIdx.x != mi) wait_at_least(sflag(threadIdx.x), seq);
    __syncthreads();
    for (int q = lo + threadIdx.x; q < hi; q += blockDim.x)
        if (q < c0 || q >= c1) {
            const float4 out = from_h4(ld_fresh(sum + q));
            x4[q] = out;
            const int t = (4 * q) / hp.dim;
            hc_post4(out, t, 4 * q - t * hp.dim, hp);
        }
}


#if defined(MAYA_USE_HIP) || defined(DS4_CUDA_PEER_AR)
static constexpr unsigned kPeerSentinel = 0x7FC0BEEFu;
static constexpr unsigned kPeerNaNEscape = 0x7FC00000u;

__global__ void peer_fill_u32_kernel(unsigned* dst, size_t n, unsigned val) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        dst[i] = val;
}

__device__ __forceinline__ void st_peer_v4_u32(uint4* p, uint4 v) {
#if !defined(MAYA_USE_HIP)
    asm volatile("st.volatile.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *(volatile uint4*) p = v;
#endif
}

__device__ __forceinline__ uint4 ld_peer_cv_v4_u32(const uint4* p) {
#if !defined(MAYA_USE_HIP)
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
#else
    return *(const volatile uint4*) p;
#endif
}

// Zero-barrier 1-stage sentinel-push P2P all-reduce (100% bit-exact FP32), with optional fused hc_post4.
template <bool kPost>
__global__ void __launch_bounds__(kThreads) ar_peer_sentinel_kernel(float* x, int n4, PeerAr a, int mi, unsigned seq,
                                                                    HcPost hp) {
    if ((*reinterpret_cast<const volatile unsigned*>(a.error) & 1u) != 0u) return;
    const int slot = int(seq & 1u);
    uint4* peer = reinterpret_cast<uint4*>(a.peer_recv + (size_t) slot * a.stride);
    uint4* recv = reinterpret_cast<uint4*>(a.recv + (size_t) slot * a.stride);
    float4* x4 = reinterpret_cast<float4*>(x);
    const uint4 kEmpty = make_uint4(kPeerSentinel, kPeerSentinel, kPeerSentinel, kPeerSentinel);

    for (int q = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x; q < n4;
         q += (int) gridDim.x * (int) blockDim.x) {
        const float4 local = x4[q];
        uint4 tx;
        tx.x = __float_as_uint(local.x);
        tx.y = __float_as_uint(local.y);
        tx.z = __float_as_uint(local.z);
        tx.w = __float_as_uint(local.w);
        if (__builtin_expect(tx.x == kPeerSentinel || tx.y == kPeerSentinel ||
                             tx.z == kPeerSentinel || tx.w == kPeerSentinel, 0)) {
            if (tx.x == kPeerSentinel) tx.x = kPeerNaNEscape;
            if (tx.y == kPeerSentinel) tx.y = kPeerNaNEscape;
            if (tx.z == kPeerSentinel) tx.z = kPeerNaNEscape;
            if (tx.w == kPeerSentinel) tx.w = kPeerNaNEscape;
        }
        st_peer_v4_u32(peer + q, tx);

        float4 r0, r1, r2, r3;
        int t_post = 0, e0_post = 0;
        if constexpr (kPost) {
            t_post = (4 * q) / hp.dim;
            e0_post = 4 * q - t_post * hp.dim;
            if (hp.hc == 4) {
                const float* rr = hp.res + (size_t) t_post * 4 * hp.dim + e0_post;
                r0 = *(const float4*) (rr + (size_t) 0 * hp.dim);
                r1 = *(const float4*) (rr + (size_t) 1 * hp.dim);
                r2 = *(const float4*) (rr + (size_t) 2 * hp.dim);
                r3 = *(const float4*) (rr + (size_t) 3 * hp.dim);
            }
        }

        uint4 rx;
        uint64_t begin = 0;
        while (true) {
            rx = ld_peer_cv_v4_u32(recv + q);
            if (rx.x != kPeerSentinel && rx.y != kPeerSentinel &&
                rx.z != kPeerSentinel && rx.w != kPeerSentinel) break;
            if (begin == 0) {
                begin = uint64_t(wall_clock64());
            } else {
                const uint64_t elapsed = uint64_t(wall_clock64()) - begin;
                if (elapsed >= a.timeout_ticks) {
                    if ((atomicOr(a.error, 1u) & 1u) == 0u && a.failure != nullptr) {
                        a.failure->sequence = seq;
                        a.failure->observed = rx.x;
                        a.failure->block = blockIdx.x;
                        a.failure->n4 = unsigned(n4);
                        a.failure->rank = unsigned(mi);
                        a.failure->elapsed_ticks = elapsed;
                        a.failure->timeout_ticks = a.timeout_ticks;
                        a.failure->captured = 1;
                    }
                    return;
                }
            }
        }
        st_peer_v4_u32(recv + q, kEmpty);

        const float4 remote = make_float4(__uint_as_float(rx.x), __uint_as_float(rx.y),
                                          __uint_as_float(rx.z), __uint_as_float(rx.w));
        const float4 left = mi == 0 ? local : remote;
        const float4 right = mi == 0 ? remote : local;
        const float4 v = make_float4(__fadd_rn(left.x, right.x), __fadd_rn(left.y, right.y),
                                     __fadd_rn(left.z, right.z), __fadd_rn(left.w, right.w));
        x4[q] = v;

        if constexpr (kPost) {
            if (hp.hc == 4) {
                float* oo = hp.out + (size_t) t_post * 4 * hp.dim + e0_post;
                const float* pp = hp.post + (size_t) t_post * 8;
                const float* cc = hp.comb + (size_t) t_post * 64;
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const float pk = pp[kk];
                    float4 acc = make_float4(__fmul_rn(pk, v.x), __fmul_rn(pk, v.y),
                                             __fmul_rn(pk, v.z), __fmul_rn(pk, v.w));
                    const float c0 = cc[0 * 4 + kk], c1 = cc[1 * 4 + kk], c2 = cc[2 * 4 + kk], c3 = cc[3 * 4 + kk];
                    acc.x = __fmaf_rn(c3, r3.x, __fmaf_rn(c2, r2.x, __fmaf_rn(c1, r1.x, __fmaf_rn(c0, r0.x, acc.x))));
                    acc.y = __fmaf_rn(c3, r3.y, __fmaf_rn(c2, r2.y, __fmaf_rn(c1, r1.y, __fmaf_rn(c0, r0.y, acc.y))));
                    acc.z = __fmaf_rn(c3, r3.z, __fmaf_rn(c2, r2.z, __fmaf_rn(c1, r1.z, __fmaf_rn(c0, r0.z, acc.z))));
                    acc.w = __fmaf_rn(c3, r3.w, __fmaf_rn(c2, r2.w, __fmaf_rn(c1, r1.w, __fmaf_rn(c0, r0.w, acc.w))));
                    *(float4*) (oo + (size_t) kk * hp.dim) = acc;
                }
            } else {
                hc_post4(v, t_post, e0_post, hp);
            }
        }
    }
}

// Single-launch pipelined P2P chunk all-reduce over a 2-slot VRAM ring.
template <bool F16>
__global__ void __launch_bounds__(kThreads) ar_peer_pipe_kernel(float* x, int n4, PeerAr a, int mi, unsigned seq) {
    __shared__ int alive;
    if (threadIdx.x == 0) alive = (*reinterpret_cast<const volatile unsigned*>(a.error) & 1u) == 0u;
    __syncthreads();
    if (!alive) return;

    float4* x4 = reinterpret_cast<float4*>(x);
    const int nblocks = (int) gridDim.x;
    const int b = (int) blockIdx.x;
    const int per = (n4 + nblocks - 1) / nblocks;
    const int lo = min(n4, b * per), hi = min(n4, lo + per);
    const int slot_f4_per_blk = (int) ((a.stride / 4) / (size_t) kPeerArBlocks);
    const int piece = F16 ? slot_f4_per_blk * 2 : slot_f4_per_blk;
    if (piece <= 0) return;
    const int np = (hi - lo + piece - 1) / piece;
    if (np <= 0) return;

    const size_t fi = (size_t) b * kPeerArFlagStride;
    volatile unsigned* my_ready = a.flags + fi;
    volatile unsigned* my_ack = a.flags + fi + 1;
    volatile unsigned* peer_ready = a.peer_flags + fi;
    volatile unsigned* peer_ack = a.peer_flags + fi + 1;
    const unsigned base = seq << 12;

    auto wait_ge = [&](volatile unsigned* ptr, unsigned want) -> bool {
        const uint64_t begin = uint64_t(wall_clock64());
        unsigned obs;
        while (int((obs = *ptr) - want) < 0) {
            const uint64_t elapsed = uint64_t(wall_clock64()) - begin;
            if (elapsed >= a.timeout_ticks) {
                if ((atomicOr(a.error, 1u) & 1u) == 0u && a.failure != nullptr) {
                    a.failure->sequence = seq;
                    a.failure->observed = obs;
                    a.failure->block = blockIdx.x;
                    a.failure->n4 = unsigned(n4);
                    a.failure->rank = unsigned(mi);
                    a.failure->elapsed_ticks = elapsed;
                    a.failure->timeout_ticks = a.timeout_ticks;
                    a.failure->captured = 1;
                }
                return false;
            }
        }
        return true;
    };

    for (int k = 0; k <= np; ++k) {
        if (k < np) {
            const int s = k & 1;
            if (k >= 2) {
                if (threadIdx.x == 0) alive = wait_ge(my_ack, base + (unsigned) (k - 1)) ? 1 : 0;
                __syncthreads();
                if (!alive) return;
            }
            const int q0 = lo + k * piece;
            const int q1 = min(hi, q0 + piece);
            if constexpr (F16) {
                uint2* dst = reinterpret_cast<uint2*>(a.peer_recv + (size_t) s * a.stride) + (size_t) b * piece;
                for (int i = (int) threadIdx.x; q0 + i < q1; i += (int) blockDim.x)
                    dst[i] = to_h4(sat4(x4[q0 + i]));
            } else {
                float4* dst = reinterpret_cast<float4*>(a.peer_recv + (size_t) s * a.stride) + (size_t) b * piece;
                for (int i = (int) threadIdx.x; q0 + i < q1; i += (int) blockDim.x)
                    dst[i] = x4[q0 + i];
            }
            __threadfence_system();
            __syncthreads();
            if (threadIdx.x == 0) *peer_ready = base + (unsigned) (k + 1);
        }
        if (k > 0) {
            const int ps = (k - 1) & 1;
            if (threadIdx.x == 0) alive = wait_ge(my_ready, base + (unsigned) k) ? 1 : 0;
            __syncthreads();
            if (!alive) return;
            const int q0 = lo + (k - 1) * piece;
            const int q1 = min(hi, q0 + piece);
            if constexpr (F16) {
                const uint2* src = reinterpret_cast<const uint2*>(a.recv + (size_t) ps * a.stride) + (size_t) b * piece;
                for (int i = (int) threadIdx.x; q0 + i < q1; i += (int) blockDim.x) {
                    const float4 loc = from_h4(to_h4(sat4(x4[q0 + i])));
                    const float4 rem = from_h4(ld_fresh_v(src + i));
                    const float4 p = mi == 0 ? loc : rem, r = mi == 0 ? rem : loc;
                    x4[q0 + i] = make_float4(__fadd_rn(p.x, r.x), __fadd_rn(p.y, r.y),
                                             __fadd_rn(p.z, r.z), __fadd_rn(p.w, r.w));
                }
            } else {
                const float4* src = reinterpret_cast<const float4*>(a.recv + (size_t) ps * a.stride) + (size_t) b * piece;
                for (int i = (int) threadIdx.x; q0 + i < q1; i += (int) blockDim.x) {
                    const float4 loc = x4[q0 + i];
                    const float4 rem = ld_fresh(src + i);
                    const float4 p = mi == 0 ? loc : rem, r = mi == 0 ? rem : loc;
                    x4[q0 + i] = make_float4(__fadd_rn(p.x, r.x), __fadd_rn(p.y, r.y),
                                             __fadd_rn(p.z, r.z), __fadd_rn(p.w, r.w));
                }
            }
            __syncthreads();
            if (threadIdx.x == 0) *peer_ack = base + (unsigned) k;
        }
    }
    if (threadIdx.x == 0) alive = wait_ge(my_ack, base + (unsigned) np) ? 1 : 0;
    __syncthreads();
}
#endif

template <bool F16, bool kPost = false>
__global__ void __launch_bounds__(kThreads) ar2_kernel(float* x, int n4, float* rows, size_t stride, unsigned* pflags,
                                                      int mi, int slot, int slots, unsigned seq,
                                                      HcPost hp = HcPost()) {
    float4* x4 = (float4*) x;
    const int per = (n4 + (int) gridDim.x - 1) / (int) gridDim.x;
    const int lo = min(n4, (int) blockIdx.x * per), hi = min(n4, lo + per);
    const int np = (hi - lo + kAr2Piece - 1) / kAr2Piece;
    auto flag = [&](int m) { return pflags + (((size_t) m * slots + slot) * kAr2Blocks + blockIdx.x) * 16; };
    float* mine = rows + ((size_t) mi * slots + slot) * stride;
    const float* other = rows + ((size_t) (1 - mi) * slots + slot) * stride;
    const unsigned base = seq << 12;
    for (int k = 0; k <= np; ++k) {
        if (k < np) {   // put piece k
            const int q1 = min(hi, lo + (k + 1) * kAr2Piece);
            for (int q = lo + k * kAr2Piece + (int) threadIdx.x; q < q1; q += blockDim.x) {
                if (F16) ((uint2*) mine)[q] = to_h4(sat4(x4[q]));
                else ((float4*) mine)[q] = x4[q];
            }
            __threadfence_system();
            __syncthreads();
            if (threadIdx.x == 0) *(volatile unsigned*) flag(mi) = base + (unsigned) k + 1u;
        }
        if (k > 0) {   // sum piece k - 1, once the other member flagged it
            if (threadIdx.x == 0) wait_at_least(flag(1 - mi), base + (unsigned) k);
            __syncthreads();
            const int q1 = min(hi, lo + k * kAr2Piece);
            for (int q = lo + (k - 1) * kAr2Piece + (int) threadIdx.x; q < q1; q += blockDim.x) {
                const float4 a = F16 ? from_h4(to_h4(sat4(x4[q]))) : x4[q];
                const float4 b =
                    F16 ? from_h4(ld_fresh_v((const uint2*) other + q)) : ld_fresh_v((const float4*) other + q);
                const float4 p = mi == 0 ? a : b, r = mi == 0 ? b : a;
                const float4 v = make_float4(__fadd_rn(p.x, r.x), __fadd_rn(p.y, r.y), __fadd_rn(p.z, r.z),
                                             __fadd_rn(p.w, r.w));
                x4[q] = v;
                if (kPost) {   // (DS4_AR_POST) hc_post_kernel's expression on each of the four sums (dim % 4 == 0)
                    const int t = (4 * q) / hp.dim;
                    hc_post4(v, t, 4 * q - t * hp.dim, hp);
                }
            }
        }
    }
}

// hc == 4 specialized hc_post_inplace: 1 block of 1024 threads per token, also computes h_inv[t] = rsqrt(mean(h^2)+eps)
// in registers while writing h, and optionally fuses the next sublayer's hc_pre_norm (+ FP16 x16) from registers.
// When kF16Y == true, y_raw points to FP16 values (__half) directly (fused allreduce_host epilogue).
template <bool kPreNorm, bool kF16Y = false>
__global__ void __launch_bounds__(1024) hc_post_inplace4_inv_kernel(const void* __restrict__ y_raw, float* __restrict__ h,
                                                                    const float* __restrict__ post,
                                                                    const float* __restrict__ comb, int dim,
                                                                    float* __restrict__ h_inv, float eps,
                                                                    const float* __restrict__ next_pre,
                                                                    const float* __restrict__ next_w,
                                                                    float* __restrict__ next_x,
                                                                    uint16_t* __restrict__ next_x16) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.x;
    float* r0 = h + (size_t) t * 4 * dim;
    float* r1 = r0 + dim;
    float* r2 = r0 + (size_t) 2 * dim;
    float* r3 = r0 + (size_t) 3 * dim;
    const float* yt_f = kF16Y ? nullptr : ((const float*) y_raw) + (size_t) t * dim;
    const __half* yt_h = kF16Y ? ((const __half*) y_raw) + (size_t) t * dim : nullptr;
    const float* pt = post + (size_t) t * 8;
    const float* ct = comb + (size_t) t * 64;
    const float p0 = pt[0], p1 = pt[1], p2 = pt[2], p3 = pt[3];
    const float c00 = ct[0], c01 = ct[1], c02 = ct[2], c03 = ct[3];
    const float c10 = ct[4], c11 = ct[5], c12 = ct[6], c13 = ct[7];
    const float c20 = ct[8], c21 = ct[9], c22 = ct[10], c23 = ct[11];
    const float c30 = ct[12], c31 = ct[13], c32 = ct[14], c33 = ct[15];
    float np0 = 0.0f, np1 = 0.0f, np2 = 0.0f, np3 = 0.0f;
    if constexpr (kPreNorm) {
        const float* npt = next_pre + (size_t) t * 8;
        np0 = npt[0], np1 = npt[1], np2 = npt[2], np3 = npt[3];
    }
    float ss = 0.0f, sx = 0.0f;
    float xr[8];
    const int nj = (dim + 1023) >> 10;
    if constexpr (kPreNorm) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j >= nj) break;
            const int e = threadIdx.x + j * 1024;
            float xv = 0.0f;
            if (e < dim) {
                const float yv = kF16Y ? __half2float(yt_h[e]) : yt_f[e];
                const float v0 = r0[e], v1 = r1[e], v2 = r2[e], v3 = r3[e];
                const float a0 = p0 * yv + c00 * v0 + c10 * v1 + c20 * v2 + c30 * v3;
                const float a1 = p1 * yv + c01 * v0 + c11 * v1 + c21 * v2 + c31 * v3;
                const float a2 = p2 * yv + c02 * v0 + c12 * v1 + c22 * v2 + c32 * v3;
                const float a3 = p3 * yv + c03 * v0 + c13 * v1 + c23 * v2 + c33 * v3;
                r0[e] = a0;
                r1[e] = a1;
                r2[e] = a2;
                r3[e] = a3;
                ss += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
                xv += np0 * a0;
                xv += np1 * a1;
                xv += np2 * a2;
                xv += np3 * a3;
            }
            xr[j] = xv;
            sx += xv * xv;
        }
    } else {
        for (int e = threadIdx.x; e < dim; e += 1024) {
            const float yv = kF16Y ? __half2float(yt_h[e]) : yt_f[e];
            const float v0 = r0[e], v1 = r1[e], v2 = r2[e], v3 = r3[e];
            const float a0 = p0 * yv + c00 * v0 + c10 * v1 + c20 * v2 + c30 * v3;
            const float a1 = p1 * yv + c01 * v0 + c11 * v1 + c21 * v2 + c31 * v3;
            const float a2 = p2 * yv + c02 * v0 + c12 * v1 + c22 * v2 + c32 * v3;
            const float a3 = p3 * yv + c03 * v0 + c13 * v1 + c23 * v2 + c33 * v3;
            r0[e] = a0;
            r1[e] = a1;
            r2[e] = a2;
            r3[e] = a3;
            ss += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
        }
    }
    ss = block_sum(ss);
    if (threadIdx.x == 0 && h_inv != nullptr) h_inv[t] = rsqrtf(ss / (float) (4 * dim) + eps);
    if constexpr (kPreNorm) {
        const float xinv = rsqrtf(block_sum(sx) / (float) dim + eps);
        float* xt = next_x + (size_t) t * dim;
        uint16_t* x16t = next_x16 != nullptr ? next_x16 + (size_t) t * dim : nullptr;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j >= nj) break;
            const int e = threadIdx.x + j * 1024;
            if (e < dim) {
                const float val = next_w != nullptr ? xr[j] * xinv * next_w[e] : xr[j];
                xt[e] = val;
                if (x16t != nullptr) x16t[e] = __half_as_ushort(__float2half_rn(val));
            }
        }
    }
}

// Vectorized 8-float (32-byte / 256-bit on sm_120+) hc_post_inplace4_inv: 256 threads/block.
template <bool kPreNorm, bool kF16Y = false>
__global__ void __launch_bounds__(256) hc_post_inplace4_inv_vec8_kernel(
    const void* __restrict__ y_raw, float* __restrict__ h, const float* __restrict__ post,
    const float* __restrict__ comb, int dim, float* __restrict__ h_inv, float eps,
    const float* __restrict__ next_pre, const float* __restrict__ next_w,
    float* __restrict__ next_x, uint16_t* __restrict__ next_x16) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.x;
    const int nv = dim >> 3;
    float* r0 = h + (size_t) t * 4 * dim;
    float* r1 = r0 + dim;
    float* r2 = r0 + (size_t) 2 * dim;
    float* r3 = r0 + (size_t) 3 * dim;
    const float* yt_f = kF16Y ? nullptr : ((const float*) y_raw) + (size_t) t * dim;
    const __half* yt_h = kF16Y ? ((const __half*) y_raw) + (size_t) t * dim : nullptr;
    const float* pt = post + (size_t) t * 8;
    const float* ct = comb + (size_t) t * 64;
    const float p0 = pt[0], p1 = pt[1], p2 = pt[2], p3 = pt[3];
    const float c00 = ct[0], c01 = ct[1], c02 = ct[2], c03 = ct[3];
    const float c10 = ct[4], c11 = ct[5], c12 = ct[6], c13 = ct[7];
    const float c20 = ct[8], c21 = ct[9], c22 = ct[10], c23 = ct[11];
    const float c30 = ct[12], c31 = ct[13], c32 = ct[14], c33 = ct[15];
    float np0 = 0.0f, np1 = 0.0f, np2 = 0.0f, np3 = 0.0f;
    if constexpr (kPreNorm) {
        const float* npt = next_pre + (size_t) t * 8;
        np0 = npt[0], np1 = npt[1], np2 = npt[2], np3 = npt[3];
    }
    float ss = 0.0f, sx = 0.0f;
    float4 xlo[4], xhi[4];
    const int nj = (nv + 255) >> 8;
    auto update4 = [&](const float4& yv, const float4& v0, const float4& v1, const float4& v2, const float4& v3,
                       float4& a0, float4& a1, float4& a2, float4& a3) {
        a0 = make_float4(p0 * yv.x + c00 * v0.x + c10 * v1.x + c20 * v2.x + c30 * v3.x,
                         p0 * yv.y + c00 * v0.y + c10 * v1.y + c20 * v2.y + c30 * v3.y,
                         p0 * yv.z + c00 * v0.z + c10 * v1.z + c20 * v2.z + c30 * v3.z,
                         p0 * yv.w + c00 * v0.w + c10 * v1.w + c20 * v2.w + c30 * v3.w);
        a1 = make_float4(p1 * yv.x + c01 * v0.x + c11 * v1.x + c21 * v2.x + c31 * v3.x,
                         p1 * yv.y + c01 * v0.y + c11 * v1.y + c21 * v2.y + c31 * v3.y,
                         p1 * yv.z + c01 * v0.z + c11 * v1.z + c21 * v2.z + c31 * v3.z,
                         p1 * yv.w + c01 * v0.w + c11 * v1.w + c21 * v2.w + c31 * v3.w);
        a2 = make_float4(p2 * yv.x + c02 * v0.x + c12 * v1.x + c22 * v2.x + c32 * v3.x,
                         p2 * yv.y + c02 * v0.y + c12 * v1.y + c22 * v2.y + c32 * v3.y,
                         p2 * yv.z + c02 * v0.z + c12 * v1.z + c22 * v2.z + c32 * v3.z,
                         p2 * yv.w + c02 * v0.w + c12 * v1.w + c22 * v2.w + c32 * v3.w);
        a3 = make_float4(p3 * yv.x + c03 * v0.x + c13 * v1.x + c23 * v2.x + c33 * v3.x,
                         p3 * yv.y + c03 * v0.y + c13 * v1.y + c23 * v2.y + c33 * v3.y,
                         p3 * yv.z + c03 * v0.z + c13 * v1.z + c23 * v2.z + c33 * v3.z,
                         p3 * yv.w + c03 * v0.w + c13 * v1.w + c23 * v2.w + c33 * v3.w);
        ss += a0.x * a0.x + a0.y * a0.y + a0.z * a0.z + a0.w * a0.w +
              a1.x * a1.x + a1.y * a1.y + a1.z * a1.z + a1.w * a1.w +
              a2.x * a2.x + a2.y * a2.y + a2.z * a2.z + a2.w * a2.w +
              a3.x * a3.x + a3.y * a3.y + a3.z * a3.z + a3.w * a3.w;
    };
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j >= nj) break;
        const int v = threadIdx.x + j * 256;
        if (v < nv) {
            const int e = v << 3;
            float4 ya, yb;
            if constexpr (kF16Y) {
                const uint4 yh = *reinterpret_cast<const uint4*>(yt_h + e);
                __half2 h0, h1, h2, h3;
                std::memcpy(&h0, &yh.x, 4); std::memcpy(&h1, &yh.y, 4);
                std::memcpy(&h2, &yh.z, 4); std::memcpy(&h3, &yh.w, 4);
                const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                const float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
                ya = make_float4(f0.x, f0.y, f1.x, f1.y);
                yb = make_float4(f2.x, f2.y, f3.x, f3.y);
            } else {
                ds4_ld_f32x8(yt_f + e, ya, yb);
            }
            float4 v0a, v0b, v1a, v1b, v2a, v2b, v3a, v3b;
            ds4_ld_f32x8(r0 + e, v0a, v0b);
            ds4_ld_f32x8(r1 + e, v1a, v1b);
            ds4_ld_f32x8(r2 + e, v2a, v2b);
            ds4_ld_f32x8(r3 + e, v3a, v3b);
            float4 a0, a1, a2, a3, b0, b1, b2, b3;
            update4(ya, v0a, v1a, v2a, v3a, a0, a1, a2, a3);
            update4(yb, v0b, v1b, v2b, v3b, b0, b1, b2, b3);
            *reinterpret_cast<float4*>(r0 + e) = a0; *reinterpret_cast<float4*>(r0 + e + 4) = b0;
            *reinterpret_cast<float4*>(r1 + e) = a1; *reinterpret_cast<float4*>(r1 + e + 4) = b1;
            *reinterpret_cast<float4*>(r2 + e) = a2; *reinterpret_cast<float4*>(r2 + e + 4) = b2;
            *reinterpret_cast<float4*>(r3 + e) = a3; *reinterpret_cast<float4*>(r3 + e + 4) = b3;
            if constexpr (kPreNorm) {
                float4 xa = make_float4(
                    np0 * a0.x + np1 * a1.x + np2 * a2.x + np3 * a3.x,
                    np0 * a0.y + np1 * a1.y + np2 * a2.y + np3 * a3.y,
                    np0 * a0.z + np1 * a1.z + np2 * a2.z + np3 * a3.z,
                    np0 * a0.w + np1 * a1.w + np2 * a2.w + np3 * a3.w);
                float4 xb = make_float4(
                    np0 * b0.x + np1 * b1.x + np2 * b2.x + np3 * b3.x,
                    np0 * b0.y + np1 * b1.y + np2 * b2.y + np3 * b3.y,
                    np0 * b0.z + np1 * b1.z + np2 * b2.z + np3 * b3.z,
                    np0 * b0.w + np1 * b1.w + np2 * b2.w + np3 * b3.w);
                xlo[j] = xa;
                xhi[j] = xb;
                sx += xa.x * xa.x + xa.y * xa.y + xa.z * xa.z + xa.w * xa.w +
                      xb.x * xb.x + xb.y * xb.y + xb.z * xb.z + xb.w * xb.w;
            }
        }
    }
    ss = block_sum(ss);
    if (threadIdx.x == 0 && h_inv != nullptr) h_inv[t] = rsqrtf(ss / (float) (4 * dim) + eps);
    if constexpr (kPreNorm) {
        const float xinv = rsqrtf(block_sum(sx) / (float) dim + eps);
        float* xt = next_x + (size_t) t * dim;
        uint16_t* x16t = next_x16 != nullptr ? next_x16 + (size_t) t * dim : nullptr;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j >= nj) break;
            const int v = threadIdx.x + j * 256;
            if (v < nv) {
                const int e = v << 3;
                float4 a = xlo[j], b = xhi[j];
                if (next_w != nullptr) {
                    float4 wa, wb;
                    ds4_ld_f32x8(next_w + e, wa, wb);
                    a.x = a.x * xinv * wa.x; a.y = a.y * xinv * wa.y; a.z = a.z * xinv * wa.z; a.w = a.w * xinv * wa.w;
                    b.x = b.x * xinv * wb.x; b.y = b.y * xinv * wb.y; b.z = b.z * xinv * wb.z; b.w = b.w * xinv * wb.w;
                }
                *reinterpret_cast<float4*>(xt + e) = a;
                *reinterpret_cast<float4*>(xt + e + 4) = b;
                if (x16t != nullptr) ds4_st_f16x8(x16t + e, a, b);
            }
        }
    }
}

__global__ void hc_mix_scale_inv_kernel(const float* __restrict__ h_inv, int n_mix, int T, float* __restrict__ mixes) {
    pdl_wait();
    pdl_trigger();
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = idx / n_mix, m = idx - t * n_mix;
    if (t < T) mixes[(size_t) t * 32 + m] *= h_inv[t];
}

__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __uint_as_float((uint32_t) src[i] << 16);
}
__global__ void f16_to_f32_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(__ushort_as_half(src[i]));
}

// a thread a (token, value): every stream's value read before any is written
__global__ void hc_post_inplace_kernel(const float* __restrict__ y, float* h, const float* __restrict__ post,
                                       const float* __restrict__ comb, int dim, int hc) {
    pdl_wait();
    pdl_trigger();
    const int e = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (e >= dim) return;
    float* r = h + (size_t) t * hc * dim;
    float rv[8];
    for (int j = 0; j < hc; ++j) rv[j] = r[(size_t) j * dim + e];
    const float yv = y[(size_t) t * dim + e];
    for (int k = 0; k < hc; ++k) {
        float a = post[(size_t) t * 8 + k] * yv;
        for (int j = 0; j < hc; ++j) a += comb[(size_t) t * 64 + j * hc + k] * rv[j];
        r[(size_t) k * dim + e] = a;
    }
}
__global__ void hc_post_inplace_v4_kernel(const float* __restrict__ y, float* h, const float* __restrict__ post,
                                          const float* __restrict__ comb, int dim4, int hc) {
    pdl_wait();
    pdl_trigger();
    const int e4 = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (e4 >= dim4) return;
    float4* r = (float4*) h + (size_t) t * hc * dim4;
    float4 rv[8];
    for (int j = 0; j < hc; ++j) rv[j] = r[(size_t) j * dim4 + e4];
    const float4 yv = ((const float4*) y)[(size_t) t * dim4 + e4];
    const float* pt = post + (size_t) t * 8;
    const float* cb = comb + (size_t) t * 64;
    for (int k = 0; k < hc; ++k) {
        const float pk = pt[k];
        float4 a = make_float4(pk * yv.x, pk * yv.y, pk * yv.z, pk * yv.w);
        for (int j = 0; j < hc; ++j) {
            const float c = cb[j * hc + k];
            a.x += c * rv[j].x;
            a.y += c * rv[j].y;
            a.z += c * rv[j].z;
            a.w += c * rv[j].w;
        }
        r[(size_t) k * dim4 + e4] = a;
    }
}

__global__ void __launch_bounds__(kThreads) hc_mix_scale_kernel(const float* __restrict__ h, int hcdim, int n_mix,
                                                                float eps, float* mixes) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.x;
    const float* x = h + (size_t) t * hcdim;
    float ss = 0.0f;
    for (int k = threadIdx.x * 4; k < hcdim; k += kThreads * 4) {
        const float4 hv = *(const float4*) (x + k);
        ss += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
    }
    ss = block_sum(ss);
    const float inv = rsqrtf(ss / (float) hcdim + eps);
    if (threadIdx.x < n_mix) mixes[(size_t) t * 32 + threadIdx.x] *= inv;
}

__global__ void __launch_bounds__(kThreads) hc_mix_scale_chunk_kernel(
    const float* __restrict__ h, const float* __restrict__ fn, int hcdim, int n_mix, int T, float eps,
    float* __restrict__ mixes) {
    pdl_wait();
    pdl_trigger();
    constexpr int kMT = 8;
    constexpr int kKT = 256;
    const int t0 = (int) blockIdx.x * kMT;
    const int tid = (int) threadIdx.x;
    const int w = tid >> 5;
    const int lane = tid & 31;
    const int rload = tid >> 6;
    const int c4 = (tid & 63) * 4;
    __shared__ float hs[kMT][kKT];
    __shared__ float ss_part[kMT][2];
    __shared__ float inv_s[kMT];

    float acc[4][kMT];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
        for (int mt = 0; mt < kMT; ++mt) acc[mi][mt] = 0.0f;

    float ss0 = 0.0f, ss1 = 0.0f;
    const int t_a = t0 + rload, t_b = t0 + rload + 4;
    const float* ha = t_a < T ? h + (size_t) t_a * hcdim : nullptr;
    const float* hb = t_b < T ? h + (size_t) t_b * hcdim : nullptr;

    for (int k = 0; k < hcdim; k += kKT) {
        if (ha != nullptr) {
            const float4 v = *(const float4*) (ha + k + c4);
            *(float4*) (&hs[rload][c4]) = v;
            ss0 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        if (hb != nullptr) {
            const float4 v = *(const float4*) (hb + k + c4);
            *(float4*) (&hs[rload + 4][c4]) = v;
            ss1 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        __syncthreads();
#pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int m = w + mi * 8;
            if (m >= n_mix) break;
            const float* wm = fn + (size_t) m * hcdim + k;
            const float4 w0 = *(const float4*) (wm + lane * 4);
            const float4 w1 = *(const float4*) (wm + 128 + lane * 4);
#pragma unroll
            for (int mt = 0; mt < kMT; ++mt) {
                if (t0 + mt >= T) break;
                const float4 h0 = *(const float4*) (&hs[mt][lane * 4]);
                const float4 h1 = *(const float4*) (&hs[mt][128 + lane * 4]);
                acc[mi][mt] += h0.x * w0.x + h0.y * w0.y + h0.z * w0.z + h0.w * w0.w +
                               h1.x * w1.x + h1.y * w1.y + h1.z * w1.z + h1.w * w1.w;
            }
        }
        __syncthreads();
    }

    ss0 = warp_sum(ss0);
    ss1 = warp_sum(ss1);
    if (lane == 0) {
        ss_part[rload][w & 1] = ss0;
        ss_part[rload + 4][w & 1] = ss1;
    }
    __syncthreads();
    if (tid < kMT) {
        const float ss = ss_part[tid][0] + ss_part[tid][1];
        inv_s[tid] = rsqrtf(ss / (float) hcdim + eps);
    }
    __syncthreads();

#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int m = w + mi * 8;
        if (m >= n_mix) break;
#pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
            if (t0 + mt >= T) break;
            const float s = warp_sum(acc[mi][mt]);
            if (lane == 0) mixes[(size_t) (t0 + mt) * 32 + m] = s * inv_s[mt];
        }
    }
}

__global__ void engram_dequant_tok_kernel(const uint8_t* __restrict__ src, size_t per, int cols, int hd,
                                          float* __restrict__ out, int fmt) {
    pdl_wait();
    pdl_trigger();
    const int r = blockIdx.x, t = r / cols, c = r - t * cols;
    const uint8_t* rows = src + (size_t) t * per + (size_t) c * hd;
    const uint8_t* scales = src + (size_t) t * per + (size_t) cols * hd + (size_t) c * (hd / 32);
    if (fmt >= 4) {
        for (int e = threadIdx.x; e < hd; e += blockDim.x)
            out[(size_t) r * hd + e] = eg_fitq_value(rows, scales, e, fmt);
        return;
    }
    if (fmt != 0) {   // (ggml Q6_K / IQ4_NL / Q5_K blocks at the row's start: eg_block_value)
        for (int e = threadIdx.x; e < hd; e += blockDim.x)
            out[(size_t) r * hd + e] = eg_block_value(rows, e, fmt);
        return;
    }
    for (int e = threadIdx.x; e < hd; e += blockDim.x) {
        const float hv = e4m3_value(rows[e]);
        const uint8_t sb = scales[e / 32];
        const float s = sb == 0xffu ? __int_as_float(0x7fc00000) : (sb == 0 ? 5.877471754111438e-39f
                                                                            : __uint_as_float((uint32_t) sb << 23));
        out[(size_t) r * hd + e] = hv * s;
    }
}

__global__ void engram_dequant_tok_f16_kernel(const uint8_t* __restrict__ src, size_t per, int cols, int hd,
                                              uint16_t* __restrict__ out, int fmt) {
    pdl_wait();
    pdl_trigger();
    const int r = blockIdx.x, t = r / cols, c = r - t * cols;
    const uint8_t* rows = src + (size_t) t * per + (size_t) c * hd;
    const uint8_t* scales = src + (size_t) t * per + (size_t) cols * hd + (size_t) c * (hd / 32);
    if (fmt != 0) {
        for (int e = threadIdx.x; e < hd; e += blockDim.x)
            out[(size_t) r * hd + e] = __half_as_ushort(__float2half_rn(eg_block_value(rows, e, fmt)));
        return;
    }
    for (int e = threadIdx.x; e < hd; e += blockDim.x) {
        const float hv = e4m3_value(rows[e]);
        const uint8_t sb = scales[e / 32];
        const float s = sb == 0xffu ? __int_as_float(0x7fc00000) : (sb == 0 ? 5.877471754111438e-39f
                                                                            : __uint_as_float((uint32_t) sb << 23));
        out[(size_t) r * hd + e] = __half_as_ushort(__float2half_rn(hv * s));
    }
}

// a block a virtual slot: its picks counted (sort pass 1), or (fill) placed in token order by a block-wide scan
template <bool FILL>
__global__ void __launch_bounds__(kThreads) moe_sort_kernel(const int* __restrict__ idx, int T, int k,
                                                            const int* __restrict__ vs, int* bounds, int* row_tok,
                                                            int* pos, const float* __restrict__ rw,
                                                            float* __restrict__ row_w) {
    pdl_wait();
    pdl_trigger();
    const int slot = blockIdx.x;
    __shared__ int warp_n[kThreads / 32];
    __shared__ int base_s;
    if (threadIdx.x == 0) base_s = FILL ? bounds[slot] : 0;
    __syncthreads();
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    const int n = T * k;
    for (int q0 = 0; q0 < n; q0 += kThreads) {
        const int q = q0 + threadIdx.x;
        const int t = q / k, i = q - t * k;
        const bool hit = q < n && vs[idx[(size_t) t * kPicks + i]] == slot;
        const unsigned m = __ballot_sync(0xffffffffu, hit);
        if (lane == 0) warp_n[wp] = __popc(m);
        __syncthreads();
        int before = 0, total = 0;
        for (int w = 0; w < kThreads / 32; ++w) {
            if (w < wp) before += warp_n[w];
            total += warp_n[w];
        }
        if (FILL && hit) {
            const int r = base_s + before + __popc(m & ((1u << lane) - 1u));
            row_tok[r] = t;
            pos[(size_t) t * kPicks + i] = r;
            if (row_w != nullptr) row_w[r] = rw[(size_t) t * kPicks + i];
        }
        __syncthreads();
        if (threadIdx.x == 0) base_s += total;
        __syncthreads();
    }
    if (!FILL && threadIdx.x == 0) bounds[slot + 1] = base_s;   // (the counts; the scan makes them bounds)
}

__global__ void bounds_scan_kernel(int* bounds, int n_vs) {   // one thread: bounds[0] = 0, bounds[s + 1] += bounds[s]
    pdl_wait();
    pdl_trigger();
    if (threadIdx.x != 0) return;
    bounds[0] = 0;
    for (int s = 0; s < n_vs; ++s) bounds[s + 1] += bounds[s];
}

// 1 block of 256 threads per token, float4 vectorized, single pos/w scan per token:
// preserves exact IEEE FP32 FMA order (i = 0..k-1) while eliminating 20x idle-block & pos-read overhead.
__global__ void __launch_bounds__(kThreads) moe_combine_f4_kernel(float* __restrict__ acc, const float* __restrict__ y,
                                                                  const int* __restrict__ pos,
                                                                  const float* __restrict__ w, int k, int r0, int r1,
                                                                  int dim4) {
    pdl_wait();
    pdl_trigger();
    __shared__ int s_r[kPicks];
    __shared__ float s_w[kPicks];
    __shared__ int s_n;
    const int t = blockIdx.x;
    if (threadIdx.x == 0) {
        int n = 0;
        const int* pt = pos + (size_t) t * kPicks;
        const float* wt = w + (size_t) t * kPicks;
        for (int i = 0; i < k; ++i) {
            const int r = pt[i];
            if (r >= r0 && r < r1) {
                s_r[n] = r - r0;
                s_w[n] = wt[i];
                ++n;
            }
        }
        s_n = n;
    }
    __syncthreads();
    const int n = s_n;
    if (n == 0) return;
    int hr[kPicks];
    float hw[kPicks];
#pragma unroll
    for (int i = 0; i < kPicks; ++i) {
        if (i < n) {
            hr[i] = s_r[i];
            hw[i] = s_w[i];
        }
    }
    float4* a4 = reinterpret_cast<float4*>(acc) + (size_t) t * dim4;
    const float4* y4 = reinterpret_cast<const float4*>(y);
    for (int q = threadIdx.x; q < dim4; q += kThreads) {
        float4 a = a4[q];
        for (int i = 0; i < n; ++i) {
            const float4 yv = y4[(size_t) hr[i] * dim4 + q];
            const float wi = hw[i];
            a.x = __fmaf_rn(wi, yv.x, a.x);
            a.y = __fmaf_rn(wi, yv.y, a.y);
            a.z = __fmaf_rn(wi, yv.z, a.z);
            a.w = __fmaf_rn(wi, yv.w, a.w);
        }
        a4[q] = a;
    }
}

__global__ void moe_combine_kernel(float* acc, const float* __restrict__ y, const int* __restrict__ pos,
                                   const float* __restrict__ w, int k, int r0, int r1, int dim) {
    pdl_wait();
    pdl_trigger();
    const int e = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (e >= dim) return;
    bool any = false;   // (a token without rows here leaves acc unread: a chunk's set covers a few of its tokens)
    for (int i = 0; i < k; ++i) {
        const int r = pos[(size_t) t * kPicks + i];
        any = any || (r >= r0 && r < r1);
    }
    if (!any) return;
    float a = acc[(size_t) t * dim + e];
    for (int i = 0; i < k; ++i) {
        const int r = pos[(size_t) t * kPicks + i];
        if (r < r0 || r >= r1) continue;
        a = __fmaf_rn(w[(size_t) t * kPicks + i], y[(size_t) (r - r0) * dim + e], a);
    }
    acc[(size_t) t * dim + e] = a;
}
__global__ void moe_combine_v4_kernel(float* acc, const float* __restrict__ y, const int* __restrict__ pos,
                                      const float* __restrict__ w, int k, int r0, int r1, int dim4) {
    pdl_wait();
    pdl_trigger();
    const int e4 = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (e4 >= dim4) return;
    bool any = false;
    for (int i = 0; i < k; ++i) {
        const int r = pos[(size_t) t * kPicks + i];
        any = any || (r >= r0 && r < r1);
    }
    if (!any) return;
    float4* a4 = (float4*) acc;
    const float4* y4 = (const float4*) y;
    float4 a = a4[(size_t) t * dim4 + e4];
    for (int i = 0; i < k; ++i) {
        const int r = pos[(size_t) t * kPicks + i];
        if (r < r0 || r >= r1) continue;
        const float wi = w[(size_t) t * kPicks + i];
        const float4 yv = y4[(size_t) (r - r0) * dim4 + e4];
        a.x = __fmaf_rn(wi, yv.x, a.x);
        a.y = __fmaf_rn(wi, yv.y, a.y);
        a.z = __fmaf_rn(wi, yv.z, a.z);
        a.w = __fmaf_rn(wi, yv.w, a.w);
    }
    a4[(size_t) t * dim4 + e4] = a;
}

// logprob_rows: one block a row.  A value is the row's logit after the penalties (the window's ids marked in a shared
// bitmap, as the sampler marks them; only a marked id counts its window).  Each thread keeps its stride's running
// log-sum-exp and its k best in order (LpStride, ds4_logprobs.hpp); the block merges the sums, then takes the k best of
// the threads' lists a round at a time (each round's winner is the head of its own thread's list, which moves on)
constexpr int kLpThreads = 256;

__global__ void __launch_bounds__(kLpThreads) logprob_rows_kernel(const float* __restrict__ logits, int V,
                                                                  const int* __restrict__ hist, int h, float repeat,
                                                                  float freq, float present, const int* __restrict__ ids,
                                                                  int k, LogprobRow* __restrict__ out) {
    extern __shared__ unsigned lp_bits[];
    __shared__ float sm[32], ss[32];
    __shared__ int si[32];
    __shared__ float lse_sh, wv_sh;
    __shared__ int wi_sh;
    const int t = blockIdx.x, tid = threadIdx.x, nt = blockDim.x, lane = tid & 31, w = tid >> 5, nw = nt >> 5;
    const float* l = logits + (size_t) t * V;
    const int* hr = hist != nullptr && h > 0 ? hist + (size_t) t * h : nullptr;
    if (hr != nullptr) {
        for (int i = tid; i < (V + 31) >> 5; i += nt) lp_bits[i] = 0u;
        __syncthreads();
        for (int i = tid; i < h; i += nt)
            if (hr[i] >= 0 && hr[i] < V) atomicOr(&lp_bits[hr[i] >> 5], 1u << (hr[i] & 31));
        __syncthreads();
    }
    const auto val = [&](int v) {
        float x = l[v];
        if (hr != nullptr && ((lp_bits[v >> 5] >> (v & 31)) & 1u)) {
            int c = 0;
            for (int i = 0; i < h; ++i) c += hr[i] == v;
            x = lp_penalized(x, c, repeat, freq, present);
        }
        return x;
    };
    LpStride st;
    for (int v = tid; v < V; v += nt) st.push(val(v), v, k);
    float m = st.m, s = st.s;
    for (int o = 16; o > 0; o >>= 1) lse_merge(m, s, __shfl_xor_sync(0xffffffffu, m, o), __shfl_xor_sync(0xffffffffu, s, o));
    if (lane == 0) sm[w] = m, ss[w] = s;
    __syncthreads();
    if (tid == 0) {
        for (int i = 1; i < nw; ++i) lse_merge(m, s, sm[i], ss[i]);
        lse_sh = m == -INFINITY ? -INFINITY : m + logf(s);
    }
    __syncthreads();
    const float lse = lse_sh;
    LogprobRow& o = out[t];
    if (tid == 0) {
        const int id = ids[t];
        o.id = id;
        o.lp = id >= 0 && id < V ? val(id) - lse : __int_as_float(0x7fc00000);
    }
    int n = 0, hp = 0;
    for (; n < k; ++n) {
        float bv = hp < st.tn ? st.tv[hp] : -INFINITY;
        int bi = hp < st.tn ? st.ti[hp] : 0x7fffffff;
        for (int q = 16; q > 0; q >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, q);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, q);
            if (lp_before(ov, oi, bv, bi)) bv = ov, bi = oi;
        }
        if (lane == 0) sm[w] = bv, si[w] = bi;
        __syncthreads();
        if (tid == 0) {
            for (int i = 1; i < nw; ++i)
                if (lp_before(sm[i], si[i], bv, bi)) bv = sm[i], bi = si[i];
            wv_sh = bv, wi_sh = bi;
        }
        __syncthreads();
        bv = wv_sh, bi = wi_sh;
        if (bi == 0x7fffffff) break;   // (every finite value listed)
        if (tid == 0) o.top[n] = bi, o.top_lp[n] = bv - lse;
        if (hp < st.tn && st.ti[hp] == bi) ++hp;   // (an id is in one thread's stride only)
    }
    if (tid == 0) o.n = n;
}

int cdiv(int a, int b) { return (a + b - 1) / b; }

}  // namespace

bool pdl_on() {
#if defined(MAYA_USE_HIP)
    return false;
#else
    static const bool env = [] {
        const char* v = std::getenv("DS4_PDL");
        return v == nullptr || std::atoi(v) != 0;
    }();
    static std::atomic<int> known[64];   // 0: not asked yet, 1: no, 2: yes
    int dev = 0;
    if (!env || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int k = known[dev].load(std::memory_order_relaxed);
    if (k == 0) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            cudaGetLastError();
            major = 0;
        }
        k = major >= 9 ? 2 : 1;
        known[dev].store(k, std::memory_order_relaxed);
    }
    return k == 2;
#endif
}

// MAYA_DS4_RESIDENT_SKIP_W / MAYA_DS4_RESIDENT_TOPK (MAYA_ names alias them), read once; 0 = off
namespace {
struct ResidentSkip {
    float w;
    int k;
};
ResidentSkip resident_skip() {
    static const ResidentSkip rs = [] {
        ResidentSkip r{0.0f, 0};
        if (const char* v = std::getenv("MAYA_DS4_RESIDENT_SKIP_W")) r.w = std::max(0.0f, std::min(0.9f, (float) std::atof(v)));
        if (const char* v = std::getenv("MAYA_DS4_RESIDENT_TOPK")) r.k = std::max(0, std::min(kPicks, std::atoi(v)));
        return r;
    }();
    return rs;
}
}  // namespace

void route_publish(const float* logits, const float* bias, int n, int k, int T, float route_scale,
                   const unsigned long long* vram, const float* x, int dim, int* idx, float* w,
                   unsigned long long* plan_ptr, Req* req, unsigned seq, cudaStream_t s, const float* bias_vl,
                   unsigned vl, int na0, int na1, Resp* resp, int* cpu_any, const unsigned* host_done,
                   unsigned* count, float prior) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: req - the mailbox's ring slot - and the request's sequence)
    if (req == nullptr || host_done == nullptr) resp = nullptr;
    if (resp == nullptr) cpu_any = nullptr;
    const ResidentSkip rs = resident_skip();
    pdl_launch(route_publish_kernel, T, 512, 0, s, logits, bias, n, k, route_scale, vram, x, dim, idx, w, plan_ptr, req,
               vl != 0 ? bias_vl : nullptr, vl, cpu_any, rs.w, rs.k, count, prior > 0.0f ? prior : 0.0f);
    if (req != nullptr) pdl_launch(publish_kernel, 1, 1, 0, s, req, T, seq, na0, na1, resp, cpu_any, host_done);
}
void route_ahead(const float* logits, const float* bias, int n, int m, int T, Req* req, int off, cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: req - the mailbox's ring slot)
    if (req != nullptr && m > 0 && T > 0 && n <= 1024 && off + m <= kAhead)
        pdl_launch(route_ahead_kernel, T, 512, 0, s, logits, bias, n, m, req, off);
}
bool route_pair(const RoutePair& a, cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the mailbox's ring slot and the request's sequence, both inside)
    if (a.req == nullptr || a.n < 1 || a.n > 1024 || a.k < 1 || a.k > kPicks || a.a_n < 1 || a.a_n > 1024 || a.m < 1 ||
        a.off < 0 || a.off + a.m > kAhead || a.dim < 1 || a.dim > kMaxDim || a.T < 1 || a.T > kWin)
        return false;
    RoutePair b = a;
    const ResidentSkip rs = resident_skip();
    b.rs_w = rs.w, b.rs_k = rs.k;
    static const int warp_env = [] {   // DS4_ROUTE_WARP=1 (opt-in): each block's top k by one warp, the same picks
        const char* e = std::getenv("DS4_ROUTE_WARP");
        return e != nullptr && std::atoi(e) == 1 ? 1 : 0;
    }();
    b.warp_topk = warp_env;
    static const int pub_env = [] {   // DS4_PUB_FOLD=1 (opt-in): route_pair's last block publishes, no publish launch
        const char* e = std::getenv("DS4_PUB_FOLD");
        return e != nullptr && std::atoi(e) == 1 ? 1 : 0;
    }();
    if (!pub_env) b.pub_cnt = nullptr;
    raw_launch(route_pair_kernel, dim3(2, (unsigned) b.T), 512, 0, s, b);
    if (cudaGetLastError() != cudaSuccess) return false;   // (a routing that did not go in is never published)
    if (b.pub_cnt != nullptr) return true;   // (DS4_PUB_FOLD: published by the launch's last block)
    raw_launch(publish_kernel, 1, 1, 0, s, a.req, a.T, a.seq, a.na0, a.na1, (Resp*) nullptr, (int*) nullptr,
               (const unsigned*) nullptr);
    return cudaGetLastError() == cudaSuccess;
}
void wait_seq(const unsigned* seq_ptr, unsigned seq, cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the answer's ring slot and the sequence it must reach)
    pdl_launch(wait_seq_kernel, 1, 32, 0, s, seq_ptr, seq);
}
void wait_seq_add(const unsigned* seq_ptr, unsigned seq, const float* cpu_part, const int* cpu_flag,
                  const float* sh_out, float* out, int dim, cudaStream_t s) {
    graphs::Dyn dyn;
    pdl_launch(wait_seq_add_kernel, 1, 256, 0, s, seq_ptr, seq, cpu_part, cpu_flag, sh_out, out, dim);
}
void wait_seq_pf(const unsigned* seq_ptr, unsigned seq, const PfSet& pf, unsigned* stop, unsigned tok, int blocks,
                 cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the answer's ring slot and the sequence it must reach)
    pdl_launch(wait_seq_pf_kernel, 1 + std::max(1, blocks), 256, 0, s, seq_ptr, seq, pf, stop, tok);
}
// DS4_MOE_LATE_PART: a row's host answer (the CPU lane's / helper's weighted sum) added after the group's all-reduce,
// where the combine added it to the lead's partial before it - out[t] += part[t] for every row the answer flags, one
// F32 add, so every member that runs it on the same sums keeps the same bits
// (the answer is read as the combine kernels read it after their wait: plain loads - wait_seq_kernel's system fence
//  came first - 16 bytes a lane, the row's flag once a block: the reads cross the link, so their count is what costs)
__global__ void add_part_rows_kernel(float* out, int n4, const float* part, size_t stride, const int* flag) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.y;
    __shared__ int on;
    if (threadIdx.x == 0) on = flag[t];
    __syncthreads();
    if (on == 0) return;
    float4* o = reinterpret_cast<float4*>(out) + (size_t) t * n4;
    const float4* p = reinterpret_cast<const float4*>(part + (size_t) t * stride);
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += gridDim.x * blockDim.x) {
        const float4 a = o[q], b = p[q];
        o[q] = make_float4(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w));
    }
}
// (DS4_LATE_POST) add_part_rows_kernel's threads and loads - a float4 of row t a thread, 16-byte reads of the answer -
// then hc_post_kernel's expression on each of the four sums (or the row's own values where the answer has none) into
// hp.out, and the sums into out as before: the same bits, hc_post's launch gone.  (333's DS4_PART_POST read the
// answer 4 bytes a thread and lost its launch to the slower reads)
__global__ void late_post_kernel(float* out, int n4, const float* part, size_t stride, const int* flag, HcPost hp) {
    pdl_wait();
    pdl_trigger();
    const int t = blockIdx.y;
    __shared__ int on;
    if (threadIdx.x == 0) on = flag[t];
    __syncthreads();
    float4* o = reinterpret_cast<float4*>(out) + (size_t) t * n4;
    const float4* p = reinterpret_cast<const float4*>(part + (size_t) t * stride);
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n4; q += gridDim.x * blockDim.x) {
        float4 v = o[q];
        if (on != 0) {
            const float4 b = p[q];
            v = make_float4(__fadd_rn(v.x, b.x), __fadd_rn(v.y, b.y), __fadd_rn(v.z, b.z), __fadd_rn(v.w, b.w));
            o[q] = v;
        }
        hc_post4(v, t, 4 * q, hp);
    }
}
bool late_post(float* out, int T, int dim, const float* part, size_t stride, const int* flag, const HcPost& hp,
               cudaStream_t s) {
    if (T < 1 || dim % 4 != 0 || hp.dim != dim || hp.hc < 1 || hp.hc > 8 || hp.res == nullptr || hp.out == nullptr)
        return false;
    // (MAYA_DS4_GRAPHS: part and flag are the answer's ring slot - resps[slot], a slot a window - the late path's
    //  site moves with it and the replay re-feeds it; the static contract baked the first window's slot and every
    //  replay after read a stale one's answer - the DEBUG probe's find, a GSM8K flip now and then and a production
    //  serve's ring turning fast)
    graphs::Dyn dyn;
    pdl_launch(late_post_kernel, dim3(std::max(1, cdiv(dim / 4, kThreads)), T), kThreads, 0, s, out, dim / 4, part, stride,
               flag, hp);
    return true;
}
void add_part_rows(float* out, int T, int dim, const float* part, size_t stride, const int* flag, cudaStream_t s) {
    // (dim and stride multiples of 4, out and part 16-byte aligned: a decode row's [D] floats, Resp's part rows)
    // (as late_post's: part / flag are the answer's ring slot, a slot a window under graphs)
    if (T > 0) {
        graphs::Dyn dyn;
        pdl_launch(add_part_rows_kernel, dim3(std::max(1, cdiv(dim / 4, kThreads)), T), kThreads, 0, s, out, dim / 4,
                   part, stride, flag);
    }
}
void helper_take(const Req* req, unsigned seq, int k, int dim, const unsigned long long* tab, int n,
                 unsigned long long* plan, float* w, float* x, unsigned* ack, const unsigned* quit, cudaStream_t s) {
    helper_take_kernel<<<1, 256, 0, s>>>(req, seq, k, dim, tab, n, plan, w, x, ack, quit);
}
void signal_seq(unsigned* flag, unsigned seq, cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the flag's sequence; the helper path never runs under graphs, the mark
    signal_seq_kernel<<<1, 1, 0, s>>>(flag, seq);   //  costs nothing and keeps the story straight)
}
void init_pre(float* pre, int T, cudaStream_t s) { pdl_launch(init_pre_kernel, cdiv(T * 8, 128), 128, 0, s, pre, T); }

void embed(const uint16_t* rows, int T, float* h, int dim, int hc, cudaStream_t s) {
    pdl_launch(embed_kernel, dim3(cdiv(dim, kThreads), T), kThreads, 0, s, rows, h, dim, hc);
}
void embed_indexed(const uint16_t* uniq_rows, const int* tok_map, int T, float* h, int dim, int hc, cudaStream_t s) {
    pdl_launch(embed_indexed_kernel, dim3(cdiv(dim, kThreads), T), kThreads, 0, s, uniq_rows, tok_map, h, dim, hc);
}

__global__ void __launch_bounds__(kThreads) rope_f16_inplace_kernel(
    uint16_t* __restrict__ x, int n_vec, int len, int rd, int pos, int vpp, const float* __restrict__ freqs) {
    pdl_wait();
    pdl_trigger();
    const int half_rd = rd >> 1;
    const long long total = (long long) n_vec * half_rd;
    for (long long idx = (long long) blockIdx.x * kThreads + threadIdx.x; idx < total;
         idx += (long long) gridDim.x * kThreads) {
        const int v = (int) (idx / half_rd);
        const int i = (int) (idx - (long long) v * half_rd);
        const int e = len - rd + (i << 1);
        uint16_t* p = x + (size_t) v * len + e;
        const float a = __half2float(__ushort_as_half(p[0]));
        const float b = __half2float(__ushort_as_half(p[1]));
        const float ang = (float) (pos + v / vpp) * freqs[i];
        const float c = cosf(ang);
        const float sn = sinf(ang);
        p[0] = __half_as_ushort(__float2half_rn(a * c - b * sn));
        p[1] = __half_as_ushort(__float2half_rn(a * sn + b * c));
    }
}
void rope_f16_inplace(uint16_t* x, int n_vec, int len, int rd, int pos, int vpp, const float* freqs, cudaStream_t s) {
    if (n_vec <= 0 || rd <= 0 || (rd & 1) != 0 || rd > len || vpp <= 0) return;
    const long long total = (long long) n_vec * (rd >> 1);
    const unsigned blocks = (unsigned) std::min<long long>(65535, (total + kThreads - 1) / kThreads);
    pdl_launch(rope_f16_inplace_kernel, blocks, kThreads, 0, s, x, n_vec, len, rd, pos, vpp, freqs);
}
void finish(float* x, int n_vec, int len, long long stride, const Finish& f, cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: f.pos - the window's RoPE position - and its packed-row destinations)
    if (len > kFinMax * kThreads) {
        std::fprintf(stderr, "ds4 finish: a vector of %d values is more than %d\n", len, kFinMax * kThreads);
        return;
    }
    if (n_vec <= 0) return;
    if (f.q8 != nullptr &&
        (f.q8d == nullptr || len % 32 != 0 || stride != len || f.dst != nullptr || f.pdst != nullptr)) {
        std::fprintf(stderr, "ds4 finish: int8 rows of %d values (stride %lld) not covered\n", len, stride);
        return;
    }
    if (f.pdst != nullptr) {
        if (f.quant < kKvFp8 || f.quant > kKvFp4p || len % 32 != 0) {
            std::fprintf(stderr, "ds4 finish: packed rows of quant %d, %d values not covered\n", f.quant, len);
            return;
        }
        pdl_launch(finish_kernel<true>, n_vec, kThreads, 0, s, x, len, stride, f);
    } else if (f.w == nullptr && f.quant == 0 && f.dst == nullptr && f.q8 == nullptr && f.rd > 0 && (f.rd & 1) == 0 &&
               f.rd <= len && f.vpp > 0) {
        pdl_launch(finish_rope_only_kernel, cdiv(n_vec, kThreads / 32), kThreads, 0, s, x, n_vec, len, stride, f);
    } else
        pdl_launch(finish_kernel<false>, n_vec, kThreads, 0, s, x, len, stride, f);
}
bool finish_rows(float* x, int n_vec, int len, long long stride, const Finish& f, const FinishRows& r, cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: every row's own position)
    if (len > kFinMax * kThreads || f.q8 != nullptr || f.vpp < 1 || n_vec > kWin * f.vpp ||
        (f.pdst != nullptr && f.quant <= 0)) {
        std::fprintf(stderr, "ds4 finish_rows: %d vectors of %d values (%d a row) not covered\n", n_vec, len, f.vpp);
        return false;
    }
    if (n_vec > 0) {
        if (f.pdst != nullptr) pdl_launch(finish_rows_kernel<true>, n_vec, kThreads, 0, s, x, len, stride, f, r);
        else pdl_launch(finish_rows_kernel<false>, n_vec, kThreads, 0, s, x, len, stride, f, r);
    }
    return true;
}

void hc_mix(const float* h, const float* fn, int hcdim, int n_mix, int T, float eps, float* mixes, cudaStream_t s) {
    pdl_launch(hc_mix_kernel<float>, dim3(n_mix, T), kThreads, 0, s, h, fn, hcdim, eps, mixes);
}
void hc_mix_bf16(const float* h, const uint16_t* fn16, int hcdim, int n_mix, int T, float eps, float* mixes,
                 cudaStream_t s) {
    pdl_launch(hc_mix_kernel<uint16_t>, dim3(n_mix, T), kThreads, 0, s, h, fn16, hcdim, eps, mixes);
}
void hc_split(const float* mixes, const float* scale, const float* base, int hc, int iters, float hc_eps, int T,
              float* pre, float* post, float* comb, cudaStream_t s) {
    if (hc == 4)
        pdl_launch(hc_split4_kernel, T, 32, 0, s, mixes, scale, base, iters, hc_eps, pre, post, comb);
    else
        pdl_launch(hc_split_kernel, T, 32, 0, s, mixes, scale, base, hc, iters, hc_eps, pre, post, comb);
}
template <typename TF>
static void hc_mix_split_t(const float* h, const TF* fn, int hcdim, int n_mix, int T, float eps, float* mixes,
                           unsigned* cnt, const float* scale, const float* base, int hc, int iters, float hc_eps,
                           float* pre, float* post, float* comb, cudaStream_t s) {
    if (hc == 4) {
        static const bool batch_on = [] {
            const char* e = std::getenv("DS4_HC_BATCH");
            return e == nullptr || std::atoi(e) != 0;
        }();
        if (batch_on && T >= 2 && T <= 8 && n_mix == 24 && (hcdim & 3) == 0) {
            if (T <= 2)
                pdl_launch(hc_mix_split4_batched_kernel<TF, 2>, n_mix, kThreads, 0, s, h, fn, hcdim, T, eps, mixes, cnt,
                           scale, base, iters, hc_eps, pre, post, comb);
            else if (T <= 4)
                pdl_launch(hc_mix_split4_batched_kernel<TF, 4>, n_mix, kThreads, 0, s, h, fn, hcdim, T, eps, mixes, cnt,
                           scale, base, iters, hc_eps, pre, post, comb);
            else if (T <= 6)
                pdl_launch(hc_mix_split4_batched_kernel<TF, 6>, n_mix, kThreads, 0, s, h, fn, hcdim, T, eps, mixes, cnt,
                           scale, base, iters, hc_eps, pre, post, comb);
            else
                pdl_launch(hc_mix_split4_batched_kernel<TF, 8>, n_mix, kThreads, 0, s, h, fn, hcdim, T, eps, mixes, cnt,
                           scale, base, iters, hc_eps, pre, post, comb);
            return;
        }
        pdl_launch(hc_mix_split4_kernel<TF>, dim3(n_mix, T), kThreads, 0, s, h, fn, hcdim, eps, mixes, cnt, scale, base,
                   iters, hc_eps, pre, post, comb);
        return;
    }
    pdl_launch(hc_mix_split_kernel<TF>, dim3(n_mix, T), kThreads, 0, s, h, fn, hcdim, eps, mixes, cnt, scale, base, hc,
               iters, hc_eps, pre, post, comb);
}
void hc_mix_split(const float* h, const float* fn, int hcdim, int n_mix, int T, float eps, float* mixes, unsigned* cnt,
                  const float* scale, const float* base, int hc, int iters, float hc_eps, float* pre, float* post,
                  float* comb, cudaStream_t s) {
    hc_mix_split_t(h, fn, hcdim, n_mix, T, eps, mixes, cnt, scale, base, hc, iters, hc_eps, pre, post, comb, s);
}
void hc_mix_split_bf16(const float* h, const uint16_t* fn16, int hcdim, int n_mix, int T, float eps, float* mixes,
                       unsigned* cnt, const float* scale, const float* base, int hc, int iters, float hc_eps,
                       float* pre, float* post, float* comb, cudaStream_t s) {
    hc_mix_split_t(h, fn16, hcdim, n_mix, T, eps, mixes, cnt, scale, base, hc, iters, hc_eps, pre, post, comb, s);
}
void hc_pre_norm(const float* h, const float* mix, const float* w, int dim, int hc, int T, float eps, float* x,
                 cudaStream_t s, uint16_t* x16) {
    if (hc == 4 && dim <= 8192 && T > 16) {
        if ((dim & 7) == 0 && (((uintptr_t) h | (uintptr_t) x | (uintptr_t) w) & 31u) == 0u &&
            (x16 == nullptr || ((uintptr_t) x16 & 15u) == 0u)) {
            pdl_launch(hc_pre_norm4_vec8_kernel, T, 256, 0, s, h, mix, w, dim, eps, x, x16);
            return;
        }
        pdl_launch(hc_pre_norm4_kernel, T, 1024, 0, s, h, mix, w, dim, eps, x, x16);
        return;
    }
    pdl_launch(hc_pre_norm_kernel, T, 1024, 0, s, h, mix, w, dim, hc, eps, x, x16);
}
void hc_post(const float* y, const float* res, const float* post, const float* comb, int dim, int hc, int T,
             float* out, cudaStream_t s) {
    pdl_launch(hc_post_kernel, dim3(cdiv(dim * hc, kThreads), T), kThreads, 0, s, y, res, post, comb, dim, hc, out);
}

static bool kern_prompt_fast(const char* name) {
    if (const char* e = std::getenv(name); e != nullptr && e[0] != '\0') return std::atoi(e) != 0;
    const char* pf = std::getenv("DS4_PROMPT_FAST");
    return pf != nullptr && std::atoi(pf) != 0;
}
void hc_post_inplace(const float* y, float* h, const float* post, const float* comb, int dim, int hc, int T,
                     cudaStream_t s, float* h_inv, float eps,
                     const float* next_pre, const float* next_w, float* next_x, uint16_t* next_x16) {
    if (next_x != nullptr && next_pre != nullptr && hc == 4 && dim <= 8192) {
        if (T > 16 && (dim & 7) == 0 && (((uintptr_t) y | (uintptr_t) h | (uintptr_t) next_x | (uintptr_t) next_w) & 31u) == 0u &&
            (next_x16 == nullptr || ((uintptr_t) next_x16 & 15u) == 0u)) {
            pdl_launch(hc_post_inplace4_inv_vec8_kernel<true>, T, 256, 0, s, y, h, post, comb, dim, h_inv, eps,
                       next_pre, next_w, next_x, next_x16);
            return;
        }
        pdl_launch(hc_post_inplace4_inv_kernel<true>, T, 1024, 0, s, y, h, post, comb, dim, h_inv, eps,
                   next_pre, next_w, next_x, next_x16);
        return;
    }
    if (h_inv != nullptr && hc == 4) {
        if (T > 16 && dim <= 8192 && (dim & 7) == 0 && (((uintptr_t) y | (uintptr_t) h) & 31u) == 0u) {
            pdl_launch(hc_post_inplace4_inv_vec8_kernel<false>, T, 256, 0, s, y, h, post, comb, dim, h_inv, eps,
                       nullptr, nullptr, nullptr, nullptr);
            return;
        }
        pdl_launch(hc_post_inplace4_inv_kernel<false>, T, 1024, 0, s, y, h, post, comb, dim, h_inv, eps,
                   nullptr, nullptr, nullptr, nullptr);
        return;
    }
    static const bool v4 = kern_prompt_fast("DS4_VEC4_POST");
    if (v4 && T >= 64 && (dim & 3) == 0 && (((uintptr_t) y | (uintptr_t) h) & 15u) == 0) {
        pdl_launch(hc_post_inplace_v4_kernel, dim3(cdiv(dim / 4, kThreads), T), kThreads, 0, s, y, h, post, comb,
                   dim / 4, hc);
        return;
    }
    pdl_launch(hc_post_inplace_kernel, dim3(cdiv(dim, kThreads), T), kThreads, 0, s, y, h, post, comb, dim, hc);
}
void project_out(float* y, const float* r, float scale, int dim, int T, cudaStream_t s) {
    if (T > 0) raw_launch(project_out_kernel, T, 1024, 0, s, y, r, scale, dim);
}
void hc_mix_scale(const float* h, int hcdim, int n_mix, int T, float eps, float* mixes, cudaStream_t s) {
    pdl_launch(hc_mix_scale_kernel, T, kThreads, 0, s, h, hcdim, n_mix, eps, mixes);
}
bool hc_mix_scale_chunk(const float* h, const float* fn, int hcdim, int n_mix, int T, float eps, float* mixes,
                        cudaStream_t s) {
    if (T <= 0 || hcdim <= 0 || (hcdim & 255) != 0 || n_mix <= 0 || n_mix > 32) return false;
    pdl_launch(hc_mix_scale_chunk_kernel, cdiv(T, 8), kThreads, 0, s, h, fn, hcdim, n_mix, T, eps, mixes);
    return true;
}
void hc_mix_scale_inv(const float* h_inv, int n_mix, int T, float* mixes, cudaStream_t s) {
    if (T > 0 && n_mix > 0)
        pdl_launch(hc_mix_scale_inv_kernel, cdiv(T * n_mix, kThreads), kThreads, 0, s, h_inv, n_mix, T, mixes);
}
void bf16_to_f32(const uint16_t* src, float* dst, size_t n, cudaStream_t s) {
    if (n > 0) raw_launch(bf16_to_f32_kernel, (int) ((n + kThreads - 1) / kThreads), kThreads, 0, s, src, dst, n);
}
void f16_to_f32(const uint16_t* src, float* dst, size_t n, cudaStream_t s) {
    if (n > 0) raw_launch(f16_to_f32_kernel, (int) ((n + kThreads - 1) / kThreads), kThreads, 0, s, src, dst, n);
}
void hc_split_pre_norm(const HcFuse& a, cudaStream_t s, int T) {
    raw_launch(hc_split_pre_norm_kernel, dim3(2, (unsigned) std::max(1, T)), 1024, 0, s, a);
}
void hc_msn(const HcMsn& a, cudaStream_t s, int T) {
    if (T > 0) pdl_launch(hc_msn_kernel, dim3((a.n_mix + 3) / 4 + 1, T), 1024, 0, s, a);
}
void engram_dequant_tok(const uint8_t* src, size_t per, int cols, int T, int hd, float* out, cudaStream_t s, int fmt) {
    if (T > 0) pdl_launch(engram_dequant_tok_kernel, T * cols, kThreads, 0, s, src, per, cols, hd, out, fmt);
}
void engram_dequant_tok_f16(const uint8_t* src, size_t per, int cols, int T, int hd, uint16_t* out, cudaStream_t s,
                            int fmt) {
    if (T > 0) pdl_launch(engram_dequant_tok_f16_kernel, T * cols, kThreads, 0, s, src, per, cols, hd, out, fmt);
}
void moe_sort(const int* idx, int T, int k, const int* vs, int n_vs, int* bounds, int* row_tok, int* pos,
              cudaStream_t s, const float* rw, float* row_w) {
    pdl_launch(moe_sort_kernel<false>, n_vs, kThreads, 0, s, idx, T, k, vs, bounds, row_tok, pos, rw, row_w);
    pdl_launch(bounds_scan_kernel, 1, 32, 0, s, bounds, n_vs);
    pdl_launch(moe_sort_kernel<true>, n_vs, kThreads, 0, s, idx, T, k, vs, bounds, row_tok, pos, rw, row_w);
}
// (DS4_LANE_PARITY) the prompt path's expert sum in exact fixed point: each pick's w y (exact in F64) times 2^32,
// rounded to an integer once, summed in int64 - an exact, order-free sum, so the sets' order (VRAM slots first, then
// the streamed ones as they land: the placement's) no longer changes a bit of it; moe_x_finish adds it to acc after the
// layer's last set
__global__ void moe_combine_x_kernel(long long* acc, const float* __restrict__ y, const int* __restrict__ pos,
                                     const float* __restrict__ w, int k, int r0, int r1, int dim) {
    pdl_wait();
    pdl_trigger();
    const int e = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (e >= dim) return;
    long long a = 0;
    bool any = false;
    for (int i = 0; i < k; ++i) {
        const int r = pos[(size_t) t * kPicks + i];
        if (r < r0 || r >= r1) continue;
        const double p = (double) w[(size_t) t * kPicks + i] * (double) y[(size_t) (r - r0) * dim + e];
        a += __double2ll_rn(p * 4294967296.0);
        any = true;
    }
    if (any) acc[(size_t) t * dim + e] += a;
}
__global__ void moe_x_finish_kernel(float* acc, const long long* __restrict__ acc64, size_t n) {
    pdl_wait();
    pdl_trigger();
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    acc[i] = __fadd_rn(acc[i], __double2float_rn((double) acc64[i] * 2.3283064365386962890625e-10));
}
void moe_combine_x(long long* acc, const float* y, const int* pos, const float* w, int T, int k, int r0, int r1,
                   int dim, cudaStream_t s) {
    if (r1 > r0 && T > 0)
        pdl_launch(moe_combine_x_kernel, dim3(cdiv(dim, kThreads), T), kThreads, 0, s, acc, y, pos, w, k, r0, r1, dim);
}
void moe_x_finish(float* acc, const long long* acc64, size_t n, cudaStream_t s) {
    if (n > 0) pdl_launch(moe_x_finish_kernel, (unsigned) ((n + kThreads - 1) / kThreads), kThreads, 0, s, acc, acc64, n);
}
void moe_combine(float* acc, const float* y, const int* pos, const float* w, int T, int k, int r0, int r1, int dim,
                 cudaStream_t s) {
    if (r1 <= r0 || T <= 0) return;
    if ((dim & 3) == 0 && (((uintptr_t) acc | (uintptr_t) y) & 15u) == 0u) {
        pdl_launch(moe_combine_f4_kernel, T, kThreads, 0, s, acc, y, pos, w, k, r0, r1, dim / 4);
    } else {
        pdl_launch(moe_combine_kernel, dim3(cdiv(dim, kThreads), T), kThreads, 0, s, acc, y, pos, w, k, r0, r1, dim);
    }
}

void gemv_f16(const uint16_t* W, const float* x, int n, int k, int T, float alpha, float* y, cudaStream_t s) {
    pdl_launch(gemv_f16_kernel, dim3(cdiv(n, kThreads / 32), T), kThreads, 0, s, W, x, n, k, alpha, y);
}
#if defined(MAYA_USE_HIP)
// DS4_PROMPT_F16 (ds4_model.cu's prompt_f16): float c overwrites halves 2c and 2c + 1, so
// a row is walked from its end in blocks of 256 values: a block's halves read into registers, the block synced, then its
// floats written - they only cover halves of blocks already read
__device__ unsigned long long g_widen_bad = 0;
__global__ void __launch_bounds__(kThreads) widen_rows_f16_kernel(float* y0, int n, size_t ldy, int count_bad) {
    float* y = y0 + (size_t) blockIdx.x * ldy;
    const uint16_t* h = (const uint16_t*) y;
    const int nb = (n + kThreads - 1) / kThreads;
    for (int b = nb - 1; b >= 0; --b) {
        const int c = b * kThreads + (int) threadIdx.x;
        const float v = c < n ? __half2float(__ushort_as_half(h[c])) : 0.0f;
        if (count_bad && c < n && !isfinite(v)) atomicAdd(&g_widen_bad, 1ull);
        __syncthreads();
        if (c < n) y[c] = v;
        __syncthreads();
    }
}
void widen_rows_f16(float* y, int n, size_t ldy, int rows, cudaStream_t s, int count_bad) {
    if (rows > 0) pdl_launch(widen_rows_f16_kernel, dim3((unsigned) rows), kThreads, 0, s, y, n, ldy, count_bad);
}
unsigned long long widen_bad_take() {
    unsigned long long bad = 0;
    const unsigned long long zero = 0;
    if (hipMemcpyFromSymbol(&bad, HIP_SYMBOL(g_widen_bad), sizeof bad) != hipSuccess) return 0;
    if (bad != 0) (void) hipMemcpyToSymbol(HIP_SYMBOL(g_widen_bad), &zero, sizeof zero);
    return bad;
}
#endif
void gemv_f16_rows(const uint16_t* W, const float* x, size_t ldx, int n, int k, int T, float alpha, float* y, size_t ldy,
                   cudaStream_t s) {
    if (T > 0)
        pdl_launch(gemv_f16_rows_kernel, dim3(cdiv(n, kThreads / 32), cdiv(T, kRowsT)), kThreads, 0, s, W, x, ldx, n, k, T, alpha,
                   y, ldy);
}

// DS4_ROUTER_ROWS (upstream #1140): 1 (unset) the rows kernel for every T > 1, 2 a decode window's rows (T <= kWin) on
// the one-token kernel, 0 the one-token kernel for every T - read once for gemv_f32_t and gemv_f32_pair_t
static int router_rows_env() {
    static const int v = [] {
        const char* e = std::getenv("DS4_ROUTER_ROWS");
        return e != nullptr ? std::atoi(e) : 1;
    }();
    return v;
}
template <typename TW>
static bool gemv_f32_pair_t(const TW* W0, int n0, float* y0, const TW* W1, int n1, float* y1, const float* x, int k,
                            cudaStream_t s, int T, int ldy, float* xdst = nullptr, size_t xpitch = 0,
                            bool* x_copied = nullptr) {
    if (x_copied != nullptr) *x_copied = false;
    if (n0 < 1 || n1 < 1 || k < 4 || k % 4 != 0 || T < 1 || T > kWin || (T > 1 && ldy < std::max(n0, n1)))
        return false;
    const int b0 = (int) cdiv(n0, kThreads / 32), b1 = (int) cdiv(n1, kThreads / 32);
    // (DS4_X_EARLY: x's rows into xdst by extra blocks; 16-byte rows only)
    const bool xc = xdst != nullptr && ((uintptr_t) xdst & 15u) == 0 && xpitch % 4 == 0 && ((uintptr_t) x & 15u) == 0 &&
                    (T == 1 || router_rows_env() == 0 || router_rows_env() == 2);
    const int bx = xc ? (int) cdiv(k / 4, kThreads) : 0;
    if (x_copied != nullptr) *x_copied = xc;
    if (T == 1)
        raw_launch(gemv_f32_pair_kernel<TW>, b0 + b1 + bx, kThreads, 0, s, W0, n0, y0, W1, n1, y1, x, k,
                   xc ? xdst : nullptr, xpitch);
    else if (router_rows_env() == 0 || router_rows_env() == 2)   // (DS4_ROUTER_ROWS 2 / 0: T <= kWin here)
        raw_launch(gemv_f32_pair_tok_kernel<TW>, dim3(b0 + b1 + bx, T), kThreads, 0, s, W0, n0, y0, W1, n1, y1, x, k,
                   ldy, xc ? xdst : nullptr, xpitch);
    else   // (=2, a window's rows)
        raw_launch(gemv_f32_pair_rows_kernel<TW>, dim3(b0 + b1, cdiv(T, kGemvT)), kThreads, 0, s, W0, n0, y0, W1, n1,
                   y1, x, k, T, ldy);
    return cudaGetLastError() == cudaSuccess;
}
static int sm_count();
template <typename TW>
static void gemv_f32_t(const TW* W, const float* x, int n, int k, int T, float* y, int ldy, cudaStream_t s) {
    // DS4_ROUTER_ROWS=2: a decode window's rows (T <= kWin) take the one-token kernel on a grid of T rows of blocks.
    // The rows kernel stages x through shared memory (two barriers a 128-float4 chunk) and runs all kGemvT token
    // chains whatever T, which is latency, not bandwidth, on a router of a few MB; a prompt chunk keeps it (W read
    // once per kGemvT tokens).  The same bits either way.  Unset or 1: the rows kernel for every T > 1; 0: the
    // one-token kernel for every T.
    // SM-adaptive warps-per-block: when 8-warp blocks under-fill the GPU's SMs (e.g. 48 blocks on a 170-SM card),
    // use fewer warps per block so every SM participates in the router GEMV (exact same per-warp arithmetic).
    const int rows_env = router_rows_env();
    const int sms = sm_count();
    if (T == 1 || (T > 0 && (rows_env == 0 || (rows_env == 2 && T <= kWin)))) {
        if (cdiv(n, 8) * T < 3 * sms) {
            if (cdiv(n, 2) * T < 2 * sms)
                pdl_launch(gemv_f32_kernel<TW, 1>, dim3(n, T), 32, 0, s, W, x, n, k, y, ldy);
            else
                pdl_launch(gemv_f32_kernel<TW, 2>, dim3(cdiv(n, 2), T), 64, 0, s, W, x, n, k, y, ldy);
        } else {
            pdl_launch(gemv_f32_kernel<TW, 8>, dim3(cdiv(n, 8), T), kThreads, 0, s, W, x, n, k, y, ldy);
        }
    } else if (T > 1) {
#if !defined(MAYA_USE_HIP)
        static const bool router_l2 = [] {
            const char* e = std::getenv("DS4_ROUTER_L2");
            return e == nullptr || std::atoi(e) != 0;
        }();
        if (router_l2 && T <= kWin && (k & 3) == 0) {
            constexpr int WPB = 4;
            const dim3 gr(cdiv(n, WPB), 1);
            if (T <= 2)
                pdl_launch(router_gemv_l2_kernel<TW, WPB, 2>, gr, WPB * 32, 0, s, W, x, n, k, T, y, ldy);
            else if (T <= 4)
                pdl_launch(router_gemv_l2_kernel<TW, WPB, 4>, gr, WPB * 32, 0, s, W, x, n, k, T, y, ldy);
            else if (T <= 6)
                pdl_launch(router_gemv_l2_kernel<TW, WPB, 6>, gr, WPB * 32, 0, s, W, x, n, k, T, y, ldy);
            else
                pdl_launch(router_gemv_l2_kernel<TW, WPB, kWin>, gr, WPB * 32, 0, s, W, x, n, k, T, y, ldy);
            return;
        }
#endif
        if (T <= 4 && cdiv(n, 8) < 3 * sms)
            pdl_launch(gemv_f32_rows_kernel<TW, 2, 4>, dim3(cdiv(n, 2), 1), 64, 0, s, W, x, n, k, T, y, ldy);
        else if (T <= kWin && cdiv(n, 8) * cdiv(T, kGemvT) < 3 * sms)
            pdl_launch(gemv_f32_rows_kernel<TW, 2, kGemvT>, dim3(cdiv(n, 2), cdiv(T, kGemvT)), 64, 0, s, W, x, n, k, T,
                       y, ldy);
        else
            pdl_launch(gemv_f32_rows_kernel<TW, 8, kGemvT>, dim3(cdiv(n, 8), cdiv(T, kGemvT)), kThreads, 0, s, W, x, n,
                       k, T, y, ldy);
    }
}
bool gemv_f32_pair(const float* W0, int n0, float* y0, const float* W1, int n1, float* y1, const float* x, int k,
                   cudaStream_t s, int T, int ldy, float* xdst, size_t xpitch, bool* x_copied) {
    return gemv_f32_pair_t(W0, n0, y0, W1, n1, y1, x, k, s, T, ldy, xdst, xpitch, x_copied);
}
void gemv_f32(const float* W, const float* x, int n, int k, int T, float* y, int ldy, cudaStream_t s) {
    gemv_f32_t(W, x, n, k, T, y, ldy, s);
}
void gemv_f32(GateW W, const float* x, int n, int k, int T, float* y, int ldy, cudaStream_t s) {
    if (W.f16 != nullptr) gemv_f32_t(reinterpret_cast<const __half*>(W.f16), x, n, k, T, y, ldy, s);
    else if (W.h != nullptr) gemv_f32_t(W.h, x, n, k, T, y, ldy, s);
    else gemv_f32_t(W.f, x, n, k, T, y, ldy, s);
}
bool gemv_f32_pair(GateW W0, int n0, float* y0, GateW W1, int n1, float* y1, const float* x, int k, cudaStream_t s,
                   int T, int ldy, float* xdst, size_t xpitch, bool* x_copied) {
    if (x_copied != nullptr) *x_copied = false;
    if (W0.f16 != nullptr && W1.f16 != nullptr)
        return gemv_f32_pair_t(reinterpret_cast<const __half*>(W0.f16), n0, y0, reinterpret_cast<const __half*>(W1.f16),
                               n1, y1, x, k, s, T, ldy, xdst, xpitch, x_copied);
    if (W0.h != nullptr && W1.h != nullptr)
        return gemv_f32_pair_t(W0.h, n0, y0, W1.h, n1, y1, x, k, s, T, ldy, xdst, xpitch, x_copied);
    if (W0.f != nullptr && W1.f != nullptr)
        return gemv_f32_pair_t(W0.f, n0, y0, W1.f, n1, y1, x, k, s, T, ldy, xdst, xpitch, x_copied);
    // (one router BF16, the other F32: each its own launch - a row's code and so its bits are the pair's)
    if (n0 < 1 || n1 < 1 || k < 4 || k % 4 != 0 || T < 1 || T > kWin || (T > 1 && ldy < std::max(n0, n1)))
        return false;
    gemv_f32(W0, x, n0, k, T, y0, T > 1 ? ldy : n0, s);
    gemv_f32(W1, x, n1, k, T, y1, T > 1 ? ldy : n1, s);
    return cudaGetLastError() == cudaSuccess;
}

void route(const float* logits, const float* bias, int n, int k, int T, float route_scale, int* idx, float* w,
           cudaStream_t s, const float* bias_vl, const VlBits* vl) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the host-routed path's, too - it never runs under graphs, the mark costs nothing)
    static const VlBits none = {};
    pdl_launch(route_kernel, T, 512, 0, s, logits, bias, n, k, route_scale, idx, w, vl != nullptr ? bias_vl : nullptr,
               vl != nullptr ? *vl : none);
}

__global__ void __launch_bounds__(kThreads) swiglu_f16_io_kernel(const uint16_t* __restrict__ g,
                                                                 const uint16_t* __restrict__ u, int n, float lim,
                                                                 uint16_t* __restrict__ h) {
    pdl_wait();
    pdl_trigger();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gv = __half2float(__ushort_as_half(g[i])), uv = __half2float(__ushort_as_half(u[i]));
    if (lim > 0.0f) {
        gv = fminf(gv, lim);
        uv = fminf(fmaxf(uv, -lim), lim);
    }
    h[i] = __half_as_ushort(__float2half_rn(gv / (1.0f + expf(-gv)) * uv));
}
__global__ void __launch_bounds__(kThreads) bf16_to_f16_kernel(const uint16_t* __restrict__ src,
                                                               uint16_t* __restrict__ dst, size_t n) {
    pdl_wait();
    pdl_trigger();
    for (size_t i = (size_t) blockIdx.x * kThreads + threadIdx.x; i < n; i += (size_t) gridDim.x * kThreads)
        dst[i] = __half_as_ushort(__float2half_rn(bf16f(src[i])));
}
void swiglu(const float* g, const float* u, int n, float lim, float* h, cudaStream_t s) {
    if (n > 0) pdl_launch(swiglu_kernel, cdiv(n, kThreads), kThreads, 0, s, g, u, n, lim, h);
}
void swiglu_f16_io(const uint16_t* g, const uint16_t* u, int n, float lim, uint16_t* h, cudaStream_t s) {
    if (n > 0) pdl_launch(swiglu_f16_io_kernel, cdiv(n, kThreads), kThreads, 0, s, g, u, n, lim, h);
}
void bf16_to_f16(const uint16_t* src, uint16_t* dst, size_t n, cudaStream_t s) {
    if (n > 0) {
        const unsigned blocks = (unsigned) std::min<size_t>(65535, (n + kThreads - 1) / kThreads);
        pdl_launch(bf16_to_f16_kernel, blocks, kThreads, 0, s, src, dst, n);
    }
}
bool swiglu_q8(const float* g, const float* u, int n, float lim, float* h, int8_t* q, float* qd, cudaStream_t s) {
    if (n % 32 != 0 || q == nullptr || qd == nullptr) return false;
    if (n > 0) raw_launch(swiglu_q8_kernel, cdiv(n, kThreads), kThreads, 0, s, g, u, n, lim, h, q, qd);
    return true;
}
bool copy_regions(const CopyRegions& r, cudaStream_t s) {
    if (r.n < 1 || r.n > 4) return false;
    size_t most = 0;
    for (int k = 0; k < r.n; ++k) {
        if (r.bytes[k] % 4 != 0 || (uintptr_t) r.dst[k] % 4 != 0 || (uintptr_t) r.src[k] % 4 != 0) return false;
        most = std::max(most, r.bytes[k] / 4);
    }
    const unsigned bx = (unsigned) std::max<size_t>(1, std::min<size_t>(64, (most + kThreads - 1) / kThreads));
    raw_launch(copy_regions_kernel, dim3(bx, (unsigned) r.n), kThreads, 0, s, r);
    return true;
}

void compress_win(const float* kv, const float* score, float* kv_state, float* score_state, int ratio, int p0, int T,
                  int d, const float* w, float eps, float* latent, cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: p0 - the compressor's window position)
    pdl_launch(compress_kernel, 1, 512, 0, s, kv, score, kv_state, score_state, ratio, p0, T, d, w, eps, latent);
}
void compress_tree_r2(const float* kv, const float* score, const float* kv_state, const float* score_state,
                      const TreePairs& tp, int d, const float* w, float eps, float* latent, cudaStream_t s) {
    if (tp.ng > 0)
        pdl_launch(compress_tree_r2_kernel, tp.ng, 512, 0, s, kv, score, kv_state, score_state, tp, d, w, eps, latent);
}
void ext_to_bak(const uint16_t* ext, uint8_t* bak, int win, int T, int d, cudaStream_t s) {
    if (T > 0) pdl_launch(ext_to_bak_kernel, T, kThreads, 0, s, ext, bak, win, d);
}
void ring_commit_tree_batch(const RingBatch& b, int64_t p0, int n, const TreePath& path, int d, cudaStream_t s) {
    if (b.n > 0 && path.n > 0)
        pdl_launch(ring_commit_tree_batch_kernel, dim3(path.n, b.n), kThreads, 0, s, b, (long long) p0, n, path,
                   kv_row_bytes(kKvFp8, d));
}
void comp_commit_tree_batch(const CompBatch& b, int64_t p0, const TreePath& path, int d, cudaStream_t s) {
    if (b.n > 0 && path.n > 0)
        pdl_launch(comp_commit_tree_batch_kernel, b.n, kThreads, 0, s, b, (long long) p0, path, d);
}
void compact_kv_rows(uint8_t* base, size_t rb, int64_t g0, const TreePath& gmap, cudaStream_t s) {
    if (gmap.n > 0) pdl_launch(compact_kv_rows_kernel, 1, kThreads, 0, s, base, rb, (long long) g0, gmap);
}

namespace {
int index_tc_env_val() {
    static const int v = [] {
        const char* e = std::getenv("DS4_INDEX_TC");
        return e == nullptr ? -1 : std::atoi(e) != 0 ? 1 : 0;
    }();
    return v;
}
int index_tc_min_n() {
    static const int v = resolve_index_tc_min_n(std::getenv("MAYA_DS4_INDEX_TC_MIN_N"),
                                                std::getenv("DS4_INDEX_TC_MIN_N"));
    return v;
}
bool index_tc_want() {
    const int tc_env = index_tc_env_val();
#if defined(MAYA_USE_HIP)
    return tc_env != 0;
#else
    return tc_env == 1;
#endif
}
bool index_sm120a_want(int kfmt, int n, int T, bool tc) {
#if defined(MAYA_DS4_HAS_SM120A) && !defined(MAYA_USE_HIP)
    return tc && index_tc_env_val() != 0 && kfmt == kKvFp4p && (index_tc_want() || T >= 32 || n >= 2048) &&
           sm120a::device_ready();
#else
    (void) kfmt;
    (void) n;
    (void) T;
    (void) tc;
    return false;
#endif
}
}  // namespace

void index_score(const float* q, const float* w, const void* k, int heads, int hd, int T, int n, const int* cand,
                 int cand_stride, int blk, const Rows& lim, float* out, long long out_stride, cudaStream_t s,
                 int kfmt, bool tc) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: lim - the rows the query sees - and the grid its length sets)
    if (hd != 128 || heads > 32 || (kfmt != kKvFp4p && kfmt != kKvBf16)) {
        std::fprintf(stderr, "ds4 index_score: %d heads of %d (keys %d) not covered\n", heads, hd, kfmt);
        return;
    }
    if (n <= 0) return;
    // The tensor cores' kernel (RDNA 3 / 3.5: its WMMAs) sums the same exact products in another order than the CUDA
    // cores' one: the last bits differ and a long greedy run's tokens part after a while, the quality is the same.
    // HIP: on by default on gfx11 (RDNA 3; gfx12 / RDNA 4 opt-in with DS4_INDEX_TC_GFX12=1; other archs keep the CUDA
    // cores' kernel), DS4_INDEX_TC=0 turns it off.
    // CUDA: explicit opt-in via DS4_INDEX_TC=1 (compute capability 8.0+) or DS4_INDEX_SM120A=1 (sm_120a).
    const int tc_env = index_tc_env_val();
    const bool tc_ok = index_tc_want();
    const int min_n = index_tc_min_n();
#if defined(MAYA_USE_HIP)
    if (tc_env == 0 && tc && kfmt == kKvFp4p) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) std::fprintf(stderr, "ds4: the indexer's scores on the CUDA cores' kernel (DS4_INDEX_TC=0)\n");
    }
#endif
#if defined(MAYA_DS4_HAS_SM120A) && !defined(MAYA_USE_HIP)
    if (index_sm120a_want(kfmt, n, T, tc)) {
        if (sm120a::index_score_mxfp4(q, w, (const uint8_t*) k, heads, n, T, cand, cand_stride, blk, lim,
                                      out, out_stride, s)) {
            if (lim.tree_on && cand == nullptr && n > lim.tree_g0) {
                const int tail = n - lim.tree_g0;
                const size_t smem = ((size_t) heads * hd + heads) * sizeof(float);
                pdl_launch(index_score_kernel<128, kKvFp4p>, dim3(cdiv(tail, kThreads), T), kThreads, smem, s,
                           q, w, (const uint8_t*) k, KeyRows{}, 0, heads, n, nullptr, 0, 1, lim, out, out_stride, lim.tree_g0);
            }
            return;
        }
    }
#endif
    if (tc && index_tc_admits(tc_ok, n, min_n) && kfmt == kKvFp4p && !lim.tree_on) {   // (the tensor cores: a block a tile, looping, ~2 blocks an SM)
        static std::atomic<uint64_t> opted{0}, capable{0};   // (capable: compute capability 8.0+, CUDA - mma's int8; gfx11)
        static int sms[64] = {};
        int dev = 0;
        cudaGetDevice(&dev);
        if (!(opted.load(std::memory_order_relaxed) >> dev & 1u)) {
            int major = 0;
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
#if !defined(MAYA_USE_HIP)
            if (major >= 8) {
                cudaFuncSetAttribute(index_score_tc_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) index_tc_smem<1>());
                cudaFuncSetAttribute(index_score_tc_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) index_tc_smem<2>());
                cudaFuncSetAttribute(index_score_tc_kernel<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) index_tc_smem<3>());
                cudaFuncSetAttribute(index_score_tc_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) index_tc_smem<4>());
                cudaFuncSetAttribute(index_score_tc_kernel<5>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) index_tc_smem<5>());
                cudaFuncSetAttribute(index_score_tc_kernel<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) index_tc_smem<6>());
                capable.fetch_or(1ull << dev);
                if (min_n > 0)
                    std::fprintf(stderr, "ds4: CUDA%d indexer scores on int8 tensor cores (DS4_INDEX_TC=1, min_N=%d)\n", dev, min_n);
                else
                    std::fprintf(stderr, "ds4: CUDA%d indexer scores on int8 tensor cores (DS4_INDEX_TC=1)\n", dev);
            } else {
                std::fprintf(stderr, "ds4: CUDA%d indexer scores on CUDA cores (DS4_INDEX_TC=1 needs compute capability 8.0+)\n", dev);
            }
#else
            (void) major;
            cudaDeviceProp p{};   // (RDNA 3/4: the same kernel on its WMMAs - its shared memory below 64 KB, no attribute)
            // (RDNA 4 / gfx12: opt-in, DS4_INDEX_TC_GFX12=1 - its own _gfx12 WMMA path; off it keeps the portable kernel)
            const char* g12 = std::getenv("DS4_INDEX_TC_GFX12");
            const bool gfx12_on = g12 && std::atoi(g12) == 1;
            if (cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                (std::strncmp(p.gcnArchName, "gfx11", 5) == 0 || (gfx12_on && std::strncmp(p.gcnArchName, "gfx12", 5) == 0))) {
                capable.fetch_or(1ull << dev);
                std::fprintf(stderr, "ds4: GPU%d (%s) the indexer's scores on the WMMAs (%s; DS4_INDEX_TC=0: off)\n", dev,
                             p.gcnArchName, std::strncmp(p.gcnArchName, "gfx12", 5) == 0 ? "DS4_INDEX_TC_GFX12=1"
                             : tc_env == 1 ? "DS4_INDEX_TC=1" : "the default on RDNA 3");
            }
#endif
            cudaDeviceGetAttribute(&sms[dev & 63], cudaDevAttrMultiProcessorCount, dev);
            opted.fetch_or(1ull << dev);
        }
        // queries a block: 1 with candidates (each its own rows); else a decode window's all (up to 6), a slab's 4
#if defined(MAYA_USE_HIP)
        // (RDNA 3: a window of 5 or 6 queries in one block - 10 or 12 head tiles' accumulators a lane - ties or loses to
        //  the CUDA cores' kernel, measured on an RX 7900 XTX; it goes as two blocks of up to 3 queries instead)
        const int qt = cand != nullptr ? 1 : T <= 4 ? T : T <= 6 ? 3 : 4;
#else
        const int qt = cand != nullptr ? 1 : T <= 6 ? T : 4;
#endif
        if (capable.load(std::memory_order_relaxed) >> dev & 1u) {   // (else the CUDA cores' kernel below)
            const int qg = (T + qt - 1) / qt, ntiles = (n + 127) / 128;
            const int gx = std::max(1, std::min(ntiles, 2 * sms[dev & 63] / qg));
            const uint8_t* kp = (const uint8_t*) k;
            switch (qt) {
            case 1: index_tc_launch<1>(gx, qg, s, q, w, kp, heads, n, T, cand, cand_stride, blk, lim, out, out_stride, ntiles); break;
            case 2: index_tc_launch<2>(gx, qg, s, q, w, kp, heads, n, T, cand, cand_stride, blk, lim, out, out_stride, ntiles); break;
            case 3: index_tc_launch<3>(gx, qg, s, q, w, kp, heads, n, T, cand, cand_stride, blk, lim, out, out_stride, ntiles); break;
            case 5: index_tc_launch<5>(gx, qg, s, q, w, kp, heads, n, T, cand, cand_stride, blk, lim, out, out_stride, ntiles); break;
            case 6: index_tc_launch<6>(gx, qg, s, q, w, kp, heads, n, T, cand, cand_stride, blk, lim, out, out_stride, ntiles); break;
            default: index_tc_launch<4>(gx, qg, s, q, w, kp, heads, n, T, cand, cand_stride, blk, lim, out, out_stride, ntiles); break;
            }
            return;
        }
    }
    const dim3 grid(cdiv(n, kThreads), T);
#if defined(MAYA_USE_HIP)
    if (kfmt == kKvFp4p && hd == 128 && heads > 0 && heads <= 32) {
        static const bool sdot4_env = [] {
            const char* e = std::getenv("DS4_INDEX_SDOT4");
            return e != nullptr && std::atoi(e) != 0;
        }();
        if (sdot4_env) {
            static std::atomic<uint64_t> sdot4_checked{0}, sdot4_cap{0};
            int dev = 0;
            cudaGetDevice(&dev);
            if (!(sdot4_checked.load(std::memory_order_relaxed) >> dev & 1u)) {
                cudaDeviceProp p{};
                if (cudaGetDeviceProperties(&p, dev) == cudaSuccess && (std::strncmp(p.gcnArchName, "gfx906", 6) == 0 || std::strncmp(p.gcnArchName, "gfx1030", 7) == 0)) {
                    sdot4_cap.fetch_or(1ull << dev);
                    std::fprintf(stderr, "ds4: GPU%d (%s) the indexer's scores on sdot4 int8 (DS4_INDEX_SDOT4=1)\n", dev,
                                 p.gcnArchName);
                }
                sdot4_checked.fetch_or(1ull << dev);
            }
            if (sdot4_cap.load(std::memory_order_relaxed) >> dev & 1u) {
                const size_t sdot_smem = (size_t) (heads * (hd / 4 + hd / 32) + heads) * sizeof(float);
                pdl_launch(index_score_sdot4_kernel<128>, grid, kThreads, sdot_smem, s, q, w, (const uint8_t*) k, heads,
                           n, cand, cand_stride, blk, lim, out, out_stride);
                return;
            }
        }
    }
#endif
    const size_t smem = (size_t) (heads * hd + heads) * sizeof(float);
    if (kfmt == kKvFp4p)
        pdl_launch(index_score_kernel<128, kKvFp4p>, grid, kThreads, smem, s, q, w, (const uint8_t*) k, KeyRows{}, 0,
                   heads, n, cand, cand_stride, blk, lim, out, out_stride, 0);
    else
        pdl_launch(index_score_kernel<128, kKvBf16>, grid, kThreads, smem, s, q, w, (const uint8_t*) k, KeyRows{}, 0,
                   heads, n, cand, cand_stride, blk, lim, out, out_stride, 0);
}

// whether the portable multi-conversation index_score_rows matches single-run index_score dispatch on this device
bool index_rows_ok(int n) {
    if (!index_tc_allows_batched_rows(index_tc_want(), n, index_tc_min_n())) return false;
#if defined(MAYA_DS4_HAS_SM120A) && !defined(MAYA_USE_HIP)
    if (index_tc_env_val() != 0 && sm120a::device_ready()) return false;
#endif
    return true;
}

// index_score over the rows of several conversations (k_rows.p[t] that row's conversation's keys) - the
// portable kernel only, the same launches index_score's, each row's picks its per-run call's.  false: the tensor
// cores' or native sm_120a kernel is on (single base only), or the shapes not covered - the caller its per-run calls
bool index_score_rows(const float* q, const float* w, const KeyRows& k_rows, int heads, int hd, int T, int n,
                      const int* cand, int cand_stride, int blk, const Rows& lim, float* out, long long out_stride,
                      cudaStream_t s, int kfmt) {
    if (hd != 128 || heads > 32 || (kfmt != kKvFp4p && kfmt != kKvBf16)) {
        std::fprintf(stderr, "ds4 index_score_rows: %d heads of %d (keys %d) not covered\n", heads, hd,
                     kfmt);
        return false;
    }
    if (n <= 0 || T < 1 || T > kWin) return false;
    if (!index_rows_ok(n) || index_sm120a_want(kfmt, n, T, true)) return false;
    const size_t smem = (size_t) (heads * hd + heads) * sizeof(float);
    const dim3 grid(cdiv(n, kThreads), T);
    if (kfmt == kKvFp4p)
        pdl_launch(index_score_kernel<128, kKvFp4p>, grid, kThreads, smem, s, q, w, nullptr,
                   k_rows, 1, heads, n, cand, cand_stride, blk, lim, out, out_stride, 0);
    else
        pdl_launch(index_score_kernel<128, kKvBf16>, grid, kThreads, smem, s, q, w, nullptr,
                   k_rows, 1, heads, n, cand, cand_stride, blk, lim, out, out_stride, 0);
    return true;
}

void topk(const float* vals, long long stride, int T, const Rows& r, const int* cand, int cand_stride, int blk,
          int* out, int out_stride, cudaStream_t s, const TopkScratch* sc) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: r - the rows the query sees - and the grid its length sets)
    if (sc != nullptr && T <= sc->T) {   // (a few long rows: spread over segments)
        int nmax = 0, kmax = 0;
        for (int t = 0; t < T; ++t) {
            int n = 0, k = 0;
            if (r.gen == 0) n = r.n[t], k = r.k[t];
            else {
                const int nn = (int) ((r.p0 + t + 1) / r.R), cb = std::min(r.ccap, (nn + r.blk - 1) / r.blk);
                switch (r.gen) {
                case 1: n = nn, k = std::min(r.kcap, nn); break;
                case 2: n = nn, k = cb; break;
                case 3: n = cb * r.blk, k = std::min(r.kcap, nn); break;
                default: n = (nn + r.blk - 1) / r.blk, k = r.kcap; break;
                }
            }
            nmax = std::max(nmax, n), kmax = std::max(kmax, k);
        }
        if (nmax >= kTopkSegMin && kmax <= sc->K) {
            const int P = std::min(sc->P, std::max(2, (nmax + kTopkSeg - 1) / kTopkSeg));
            pdl_launch(topk_seg_kernel, dim3(P, T), 1024, 0, s, vals, stride, r, P, sc->K, sc->val, sc->idx, sc->cnt, sc->kth);
            static std::atomic<int> merge_cap[64];   // (each device's cap, its shared memory opted in; 0: not yet)
            int dev = 0;
            cudaGetDevice(&dev);
            int cap = merge_cap[dev & 63].load(std::memory_order_relaxed);
            if (cap == 0) {
                int optin = 0;
                cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
#if defined(MAYA_USE_SYCL)
                cudaDeviceProp prop{};
                const size_t hw_slm = cudaGetDeviceProperties(&prop, dev) == cudaSuccess ? prop.sharedMemPerBlock
                                                                                          : (size_t) optin;
                cap = topk_merge_cap_for(hw_slm, optin > 0 ? (size_t) optin : (size_t) MAYA_SYCL_DYN_SHARED_BYTES);
#else
                cap = topk_merge_cap_for(optin > 0 ? (size_t) optin : (size_t) 0);
#endif
                if (cudaFuncSetAttribute(topk_merge_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         (int) topk_merge_smem_bytes(cap)) != cudaSuccess) {
                    cudaGetLastError();
                    cap = std::min(cap, 4096);
                }
                merge_cap[dev & 63].store(cap, std::memory_order_relaxed);
            }
            pdl_launch(topk_merge_kernel, T, 1024, topk_merge_smem_bytes(cap), s, r, P, sc->K, sc->val, sc->idx, sc->cnt, sc->kth, cand,
                       cand_stride, blk, out, out_stride, cap);
            return;
        }
    }
    pdl_launch(topk_kernel, T, 1024, 0, s, vals, stride, r, cand, cand_stride, blk, out, out_stride);
}

void cand_blocks(const float* score, long long stride, int T, const Rows& r, int blk, float* bm, long long bm_stride,
                 int* out, int out_stride, cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: r - the blocks the query sees)
    int nb_max = 1;
    Rows rb = r;
    if (r.gen != 0) {   // (a chunk: the widest query's blocks, made on the device per query)
        rb.gen = 4;
        rb.blk = blk;
        nb_max = cdiv((int) ((r.p0 + T) / r.R), blk);
    } else
        for (int t = 0; t < T; ++t) {
            rb.n[t] = cdiv(r.n[t], blk);
            rb.k[t] = r.k[t];
            nb_max = rb.n[t] > nb_max ? rb.n[t] : nb_max;
        }
    const int threads_needed = (blk == 8) ? (nb_max * 2) : nb_max;
    pdl_launch(block_max_kernel, dim3(cdiv(threads_needed, kThreads), T), kThreads, 0, s, score, stride, r, blk, bm, bm_stride);
    topk(bm, bm_stride, T, rb, nullptr, 0, 1, out, out_stride, s);
}

// the multiprocessors of the current device (cached a device)
static int sm_count() {
    static std::atomic<int> cached[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
    int v = cached[dev].load(std::memory_order_relaxed);
    if (v <= 0) {
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || v <= 0) v = 1;
        cached[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}

// sparse_attn_wmma_kernel's device: an RDNA 3 / 4 GPU (gfx11 / gfx12), unless DS4_ATTN_WMMA=0 (cached a device)
// ---------------------------------------------------------------- sparse attention on Volta / Turing's tensor cores
// A prompt chunk on a V100 (sm_70) or an RTX 20 (sm_75), whose tensor cores take FP16 only (no BF16, no int8 on sm_70):
// a block 16 heads of one query, its rows (window + selected, at most kV7Max) through wmma 16x16x16 in three phases -
// 1. every row's scores (S = Q K^T) into shared memory, 2. the softmax exactly in FP32 (no running rescale: all the
// scores are there), 3. O = P V.  FP16's range is made to fit by powers of two (exact): the key / value rows times 2^-4
// (the compressed rows reach ~2e5; FP16 stops at 65504), each head's query to a largest value of ~2^12, the
// probabilities times 2^14; the query and the probabilities as FP16 high + low parts (22 bits each, against the FP32 of
// the packed kernel and the BF16 high + low of the Ampere one), the rows exact (BF16 / FP4 x E4M3 values: within FP16's
// 11 bits).  The packed kernel's FP32 per row; here the tensor cores' sums.
constexpr int kV7Threads = 512;   // 16 warps: one block fills a V100's shared memory, so the warps come from the block
constexpr int kV7Max = 640, kV7LdQ = 520, kV7LdK = 40, kV7LdS = kV7Max + 8, kV7Rows1 = 256, kV7RowsV = 32;
constexpr float kV7RowScale = 0.0625f, kV7PScale = 16384.0f;
constexpr size_t kV7RegA = (size_t) 2 * 16 * kV7LdQ * 2;           // Q high / low; later the V rows, then O (floats)
constexpr size_t kV7RegB = (size_t) kV7Rows1 * kV7LdK * 2;         // phase 1's key rows, 32 values a pass
constexpr size_t kV7RegC = (size_t) 16 * kV7LdS * 4;               // S (floats); later P high / low (halves)
constexpr size_t kV7Smem = kV7RegA + kV7RegB + kV7RegC;
static_assert(kV7RegA >= (size_t) kV7RowsV * kV7LdQ * 2 && kV7RegA >= (size_t) 16 * 512 * 4, "region A");
static_assert(kV7RegC >= (size_t) 2 * 16 * kV7LdS * 2, "region C");
static_assert(kV7Smem <= 96 * 1024, "a V100's shared memory");
__global__ void __launch_bounds__(kV7Threads, 1) sparse_attn_v7_kernel(const float* __restrict__ q,
                                                                       const uint16_t* __restrict__ win,
                                                                       const uint8_t* __restrict__ ckv,
                                                                       const int* __restrict__ sel, int sel_stride,
                                                                       AttnRows ar, const float* __restrict__ sink,
                                                                       int heads, float scale, float* __restrict__ out) {
    pdl_wait();
    pdl_trigger();
#if !defined(MAYA_USE_HIP) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700)
    namespace wm = nvcuda::wmma;
    constexpr int d = 512, NW = kV7Threads / 32;
    extern __shared__ __align__(32) unsigned char v7_smem[];
    __half* Qh = (__half*) v7_smem;
    __half* Ql = Qh + 16 * kV7LdQ;
    __half* Vs = (__half*) v7_smem;                        // (phase 3: region A)
    float* Os = (float*) v7_smem;                          // (the end: region A)
    __half* Ks = (__half*) (v7_smem + kV7RegA);
    float* S = (float*) (v7_smem + kV7RegA + kV7RegB);
    __half* Ph = (__half*) (v7_smem + kV7RegA + kV7RegB);   // (after the softmax: region C)
    __half* Pl = Ph + 16 * kV7LdS;
    __shared__ float qf[16], den_s[16];
    const int hb = blockIdx.x * 16, t = blockIdx.y;
    const int tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int n_win, n_sel, w0;
    if (ar.gen) {
        const long long ta = ar.t0 + t, pa = ar.p0 + ta;
        const long long first = max((long long) ar.win - ar.p0, ta + 1);
        w0 = (int) first;
        n_win = (int) (ar.win + ta - first + 1);
        n_sel = ar.R > 0 ? (int) min((long long) ar.kcap, (pa + 1) / ar.R) : 0;
    } else {
        n_win = ar.nwin[t], n_sel = ar.nsel[t], w0 = ar.win0[t];
    }
    const int total = n_win + n_sel;   // (<= kV7Max: the caller's check)
    const uint16_t* wbase = win + (size_t) w0 * d;
    const int* sl = sel + (size_t) t * sel_stride;
    const size_t crow = kv_row_bytes(kKvFp4, d);
    {   // head `warp`'s query: to a largest value of ~2^12, as FP16 high + low
        const float* qr = q + ((size_t) t * heads + hb + warp) * d;
        float a = 0.0f;
        for (int c = lane; c < d; c += 32) a = fmaxf(a, fabsf(qr[c]));
        for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
        const int e = a > 0.0f ? (int) ((__float_as_uint(a) >> 23) & 0xffu) - 127 : 0;
        const float up = ldexpf(1.0f, 12 - e);
        for (int c = lane; c < d; c += 32) {
            const float v = qr[c] * up;
            const __half hi = __float2half_rn(v);
            Qh[warp * kV7LdQ + c] = hi;
            Ql[warp * kV7LdQ + c] = __float2half_rn(v - __half2float(hi));
        }
        if (lane == 0) qf[warp] = scale / (up * kV7RowScale);   // (S as computed -> the scaled score)
    }
    // row j's values [v0, v0 + N): fetched into registers (in flight while the tensor cores work), then as FP16 times
    // 2^-4 into shared memory; zeros past the rows.  N 16 (phase 1) or 32 (phase 3)
    struct Raw {
        uint4 a[4];
        uint32_t sc;
        int kind;   // 0 none, 1 a window row (BF16), 2 a compressed row (FP4 codes, E4M3 scales a 16 values)
    };
    auto fetch = [&](int j, int v0, int N, Raw& r) {
        if (j >= total) {
            r.kind = 0;
        } else if (j < n_win) {
            const uint4* src = (const uint4*) (wbase + (size_t) j * d + v0);
            r.kind = 1;
            for (int i = 0; i < N / 8; ++i) r.a[i] = src[i];
        } else {
            const uint8_t* rr = ckv + (size_t) sl[j - n_win] * crow;
            r.kind = 2;
            if (N == 32) {
                r.a[0] = *(const uint4*) (rr + v0 / 2);
                r.sc = (uint32_t) rr[256 + v0 / 16] | ((uint32_t) rr[256 + v0 / 16 + 1] << 8);
            } else {
                const uint2 c = *(const uint2*) (rr + v0 / 2);
                r.a[0] = make_uint4(c.x, c.y, 0u, 0u);
                r.sc = rr[256 + v0 / 16];
            }
        }
    };
    auto put = [&](const Raw& r, int N, __half* dst) {   // (8 values a 16-byte store: fewer and wider stores)
        union H8 {
            uint4 v;
            __half2 h[4];
        };
        if (r.kind == 1) {
            const uint16_t* bv = (const uint16_t*) r.a;
            for (int g = 0; g < N; g += 8) {
                H8 u;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    u.h[i] = __floats2half2_rn(bf16f(bv[g + 2 * i]) * kV7RowScale, bf16f(bv[g + 2 * i + 1]) * kV7RowScale);
                *(uint4*) (dst + g) = u.v;
            }
        } else if (r.kind == 2) {   // (unpack32's values: exact in BF16 and in FP16)
            const float k0 = e4m3_value((uint8_t) (r.sc & 0xffu)) * (16384.0f * kV7RowScale),
                        k1 = e4m3_value((uint8_t) (r.sc >> 8)) * (16384.0f * kV7RowScale);
            const uint32_t wv[4] = {r.a[0].x, r.a[0].y, r.a[0].z, r.a[0].w};
            for (int g = 0; g < N / 8; ++g) {   // (a word: 8 codes, 8 values)
                const float ks = g < 2 ? k0 : k1;
                H8 u;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t b = wv[g] >> (8 * i);
                    u.h[i] = __floats2half2_rn(e2m1_val14(b) * ks, e2m1_val14(b >> 4) * ks);
                }
                *(uint4*) (dst + 8 * g) = u.v;
            }
        } else {
            for (int i = 0; i < N; i += 8) *(uint4*) (dst + i) = make_uint4(0u, 0u, 0u, 0u);
        }
    };
    // 1. the scores: a round of 256 rows, a warp 16 of them, the 512 values in passes of 32 (a step: a pass of a
    // round; its rows fetched during the step before)
    {
        constexpr int P1 = d / 32;
        const int steps = (total + kV7Rows1 - 1) / kV7Rows1 * P1;
        Raw rw;
        if (steps > 0) fetch(tid >> 1, (tid & 1) * 16, 16, rw);
        wm::fragment<wm::accumulator, 16, 16, 16, float> acc, accl;   // (the low parts' own chain)
        wm::fill_fragment(acc, 0.0f);
        wm::fill_fragment(accl, 0.0f);
        for (int st = 0; st < steps; ++st) {
            const int r0 = st / P1 * kV7Rows1, kc = st % P1 * 32;
            __syncthreads();   // (the step before's MMAs done with Ks)
            put(rw, 16, Ks + (tid >> 1) * kV7LdK + (tid & 1) * 16);
            __syncthreads();
            if (st + 1 < steps) fetch((st + 1) / P1 * kV7Rows1 + (tid >> 1), (st + 1) % P1 * 32 + (tid & 1) * 16, 16, rw);
            if (r0 + warp * 16 < total) {
#pragma unroll
                for (int kk = 0; kk < 32; kk += 16) {
                    wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> ah, al;
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> b;
                    wm::load_matrix_sync(ah, Qh + kc + kk, kV7LdQ);
                    wm::load_matrix_sync(al, Ql + kc + kk, kV7LdQ);
                    wm::load_matrix_sync(b, Ks + warp * 16 * kV7LdK + kk, kV7LdK);
                    wm::mma_sync(acc, ah, b, acc);
                    wm::mma_sync(accl, al, b, accl);
                }
            }
            if (kc == d - 32) {
                if (r0 + warp * 16 < total) {
#pragma unroll
                    for (int i = 0; i < acc.num_elements; ++i) acc.x[i] += accl.x[i];
                    wm::store_matrix_sync(S + r0 + warp * 16, acc, kV7LdS, wm::mem_row_major);
                }
                wm::fill_fragment(acc, 0.0f);
                wm::fill_fragment(accl, 0.0f);
            }
        }
    }
    __syncthreads();
    // 2. the softmax of head `warp`, FP32: a lane its 20 columns in registers (S's room becomes P's)
    constexpr int PL = kV7Max / 32;
    float pv[PL];
    {
        float m = -INFINITY;
#pragma unroll
        for (int i = 0; i < PL; ++i) {
            const int j = lane + 32 * i;
            pv[i] = j < total ? S[warp * kV7LdS + j] * qf[warp] : -INFINITY;
            m = fmaxf(m, pv[i]);
        }
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < PL; ++i) {
            pv[i] = lane + 32 * i < total ? expf(pv[i] - m) : 0.0f;
            s += pv[i];
        }
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) den_s[warp] = s + expf(sink[hb + warp] - m);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < PL; ++i) {
        const int j = lane + 32 * i;
        const float v = pv[i] * kV7PScale;
        const __half hi = __float2half_rn(v);
        Ph[warp * kV7LdS + j] = hi;
        Pl[warp * kV7LdS + j] = __float2half_rn(v - __half2float(hi));
    }
    if (lane < kV7LdS - kV7Max) Ph[warp * kV7LdS + kV7Max + lane] = Pl[warp * kV7LdS + kV7Max + lane] = __float2half_rn(0.0f);
    // 3. O = P V: a round of 32 rows; a warp its 32 of the 512 columns (2 accumulators, and 2 for the low parts)
    wm::fragment<wm::accumulator, 16, 16, 16, float> o[2], ol[2];
    for (int f = 0; f < 2; ++f) {
        wm::fill_fragment(o[f], 0.0f);
        wm::fill_fragment(ol[f], 0.0f);
    }
    {
        const int r = tid >> 4, v0 = (tid & 15) * 32;
        Raw rv;
        if (total > 0) fetch(r, v0, 32, rv);
        for (int r0 = 0; r0 < total; r0 += kV7RowsV) {
            __syncthreads();   // (the V rows' room free: the last round's MMAs / phase 2's writes done)
            put(rv, 32, Vs + r * kV7LdQ + v0);
            __syncthreads();
            if (r0 + kV7RowsV < total) fetch(r0 + kV7RowsV + r, v0, 32, rv);
#pragma unroll
            for (int rt = 0; rt < kV7RowsV; rt += 16) {
                if (r0 + rt >= total) break;
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> ah, al;
                wm::load_matrix_sync(ah, Ph + r0 + rt, kV7LdS);
                wm::load_matrix_sync(al, Pl + r0 + rt, kV7LdS);
#pragma unroll
                for (int f = 0; f < 2; ++f) {
                    wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::row_major> b;
                    wm::load_matrix_sync(b, Vs + rt * kV7LdQ + warp * 32 + f * 16, kV7LdQ);
                    wm::mma_sync(o[f], ah, b, o[f]);
                    wm::mma_sync(ol[f], al, b, ol[f]);
                }
            }
        }
    }
    __syncthreads();
    for (int f = 0; f < 2; ++f) {
#pragma unroll
        for (int i = 0; i < o[f].num_elements; ++i) o[f].x[i] += ol[f].x[i];
        wm::store_matrix_sync(Os + warp * 32 + f * 16, o[f], 512, wm::mem_row_major);
    }
    __syncthreads();
    for (int i = tid; i < 16 * d; i += kV7Threads) {
        const int h = i / d, c = i % d;
        out[((size_t) t * heads + hb + h) * d + c] = Os[i] / (kV7RowScale * kV7PScale) / den_s[h];
    }
#else
    __trap();
#endif
}
// sparse_attn_v7_kernel's device: compute capability 7.x (V100, RTX 20) on CUDA, unless DS4_ATTN_V7=0
static bool attn_v7_now() {
#if !defined(MAYA_USE_HIP)
    static const bool off = std::getenv("DS4_ATTN_V7") != nullptr && std::atoi(std::getenv("DS4_ATTN_V7")) == 0;
    static std::atomic<int> known[64];
    int dev = 0;
    if (off || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int v = known[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        cudaDeviceProp p{};
        v = cudaGetDeviceProperties(&p, dev) == cudaSuccess && p.major == 7 &&
                    cudaFuncSetAttribute(sparse_attn_v7_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         (int) kV7Smem) == cudaSuccess
                ? 2 : 1;
        cudaGetLastError();
        if (v == 2) std::fprintf(stderr, "ds4: CUDA%d prompt attention on the tensor cores (sm_%d%d, FP16)\n", dev, p.major, p.minor);
        known[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2;
#else
    return false;
#endif
}

static bool attn_wmma_now() {
#if defined(MAYA_USE_HIP)
    static const bool off = std::getenv("DS4_ATTN_WMMA") != nullptr && std::atoi(std::getenv("DS4_ATTN_WMMA")) == 0;
    static std::atomic<int> known[64];   // 0: not asked yet, 1: no, 2: yes
    int dev = 0;
    if (off || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int v = known[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        cudaDeviceProp p{};
        v = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                    (std::strncmp(p.gcnArchName, "gfx11", 5) == 0 || std::strncmp(p.gcnArchName, "gfx12", 5) == 0)
                ? 2 : 1;
        known[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2;
#else
    return false;
#endif
}
// sparse_attn_wmma_kernel's form: 0 the plain one (16 heads a block), 1 its padded rows, 4 the padded rows with 4 groups
// of 16 heads a block (one staged tile for all 64).  gfx11: 4 from kAttnShareT queries (64 heads), else 1 (Radeon 8065S,
// Maya-XS at 32K: the kernel's time -41 % with 4, -35 % with 1; the same bits); gfx12: 0 (not measured).
// DS4_ATTN_SHARE=0|1|4 forces one (the device's arch cached a device)
constexpr int kAttnShareT = 64;   // (fewer queries: a quarter of the blocks would leave the GPU idle)
static int attn_wmma_mode(int heads, int T) {
#if defined(MAYA_USE_HIP)
    static const int forced = std::getenv("DS4_ATTN_SHARE") != nullptr ? std::atoi(std::getenv("DS4_ATTN_SHARE")) : -1;
    static std::atomic<int> known[64];   // 0: not asked yet, 1: not gfx11, 2: gfx11
    int mode = 0, dev = 0;
    if (forced >= 0) {
        mode = forced >= 2 ? 4 : forced;
    } else {
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
        int v = known[dev].load(std::memory_order_relaxed);
        if (v == 0) {
            cudaDeviceProp p{};
            v = cudaGetDeviceProperties(&p, dev) == cudaSuccess && std::strncmp(p.gcnArchName, "gfx11", 5) == 0 ? 2 : 1;
            known[dev].store(v, std::memory_order_relaxed);
        }
        mode = v == 2 ? (T >= kAttnShareT ? 4 : 1) : 0;
    }
    return mode == 4 && heads % 64 != 0 ? 1 : mode;
#else
    (void) heads, (void) T;
    return 0;
#endif
}


// sparse_attn_mma_kernel's device: an Ampere or newer GPU (sm_80+), unless DS4_ATTN_MMA=0 (cached a device; the
// first yes a line on stderr)
static bool attn_mma_now() {
#if !defined(MAYA_USE_HIP)
    static const bool off = std::getenv("DS4_ATTN_MMA") != nullptr && std::atoi(std::getenv("DS4_ATTN_MMA")) == 0;
    static std::atomic<int> known[64];   // 0: not asked yet, 1: no, 2: yes
    int dev = 0;
    if (off || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int v = known[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        cudaDeviceProp p{};
        v = cudaGetDeviceProperties(&p, dev) == cudaSuccess && p.major >= 8 ? 2 : 1;
        if (v == 2) std::fprintf(stderr, "ds4: CUDA%d prompt attention on the tensor cores (sm_%d%d)\n", dev, p.major, p.minor);
        known[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2;
#else
    return false;
#endif
}

// the few-queries path's scratch takes T queries of sel_stride rows
static bool attn_scr_fits(int T, int sel_stride, const AttnScratch* scr) {
    return scr != nullptr && scr->rows != nullptr && T <= scr->max_t && sel_stride <= scr->cap;
}
bool attn_few(int T, int sel_stride, const AttnScratch* scr) {
    return T <= kAttnScratchT && attn_scr_fits(T, sel_stride, scr);
}

bool sparse_attn_wmma_ready(int heads, int d) {
    return d == 512 && heads > 0 && (heads % 16) == 0 && attn_wmma_now();
}
void sparse_attn(const float* q, const uint16_t* win, const void* ckv, const int* sel, int sel_stride,
                 const AttnRows& a, const float* sink, int heads, int d, int T, float scale, float* out, cudaStream_t s,
                 int ckv_fmt, int heads_per_block, const AttnScratch* scr, const Finish* fin, bool* fin_done,
                 const uint16_t* q16) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: a - the window's rows, its first window row and its selection's count)
    if (fin_done != nullptr) *fin_done = false;
    if (d != 512 || (ckv_fmt != kKvFp4 && ckv_fmt != kKvBf16)) {
        std::fprintf(stderr, "ds4 sparse_attn: head dim %d (rows %d) not covered\n", d, ckv_fmt);
        return;
    }
    if (ckv_fmt == kKvBf16) {
        pdl_launch(sparse_attn_kernel<false>, dim3(heads, T), kThreads, 0, s, q, win, (const uint16_t*) ckv, sel, sel_stride, a,
                   sink, heads, d, scale, out, Finish());
        return;
    }
    if (heads_per_block == kAttnWmma) {   // (a prompt chunk: the matrix cores where there are, else as 0)
        static_assert(kThreads == 256, "the WMMA kernel's softmax: a thread a (head, row) of 16 x 16");
        if (attn_wmma_now() && heads % 16 == 0) {
            const int mode = attn_wmma_mode(heads, T);
            static const bool single_bf16 = kern_prompt_fast("DS4_ATTN_BF16");
            const bool use_sbf16 = single_bf16 && T >= kAttnShareT;
            const bool fuse_fin = mode == 4 && fin != nullptr && fin->dst != nullptr && fin->dst_f16 != 0 &&
                                  fin->dst_stride == d && fin->w == nullptr && fin->pdst == nullptr &&
                                  fin->q8 == nullptr && fin->quant == 1 && fin->inverse == 1 && fin->pos_step == 1 &&
                                  (fin->dst_og == 0 || (heads % fin->dst_og) == 0);
            uint16_t* const o16 = fuse_fin ? fin->dst : nullptr;
            const int fin_rd = fuse_fin ? fin->rd : 0;
            const int fin_pos = fuse_fin ? fin->pos : 0;
            const float* const fin_freqs = fuse_fin ? fin->freqs : nullptr;
            const int fin_og = fuse_fin ? fin->dst_og : 0;
            auto go = [&](auto kern, int g) {
                pdl_launch(kern, dim3(heads / (16 * g), T), kThreads * g, 0, s, q, win, (const uint8_t*) ckv, sel, sel_stride, a,
                           sink, heads, scale, out, q16, o16, fin_rd, fin_pos, fin_freqs, fin_og);
            };
            if (use_sbf16) {
                if (mode == 4 && fuse_fin) go(sparse_attn_wmma_kernel<4, 8, true, true>, 4);
                else if (mode == 4) go(sparse_attn_wmma_kernel<4, 8, true, false>, 4);
                else if (mode == 1) go(sparse_attn_wmma_kernel<1, 8, true, false>, 1);
                else go(sparse_attn_wmma_kernel<1, 0, true, false>, 1);
            } else {
                if (mode == 4 && fuse_fin) go(sparse_attn_wmma_kernel<4, 8, false, true>, 4);
                else if (mode == 4) go(sparse_attn_wmma_kernel<4, 8, false, false>, 4);
                else if (mode == 1) go(sparse_attn_wmma_kernel<1, 8, false, false>, 1);
                else go(sparse_attn_wmma_kernel<1, 0, false, false>, 1);
            }
            if (fuse_fin && fin_done != nullptr) *fin_done = true;
            return;
        }
#if !defined(MAYA_USE_HIP)
        if (a.gen && a.kcap + a.win <= kV7Max && heads % 16 == 0 && attn_v7_now()) {
            pdl_launch(sparse_attn_v7_kernel, dim3(heads / 16, T), kV7Threads, kV7Smem, s, q, win, (const uint8_t*) ckv, sel,
                       sel_stride, a, sink, heads, scale, out);
            return;
        }
        if (attn_mma_now() && heads % 16 == 0) {
            const bool fuse_fin = fin != nullptr && fin->w == nullptr && fin->pdst == nullptr && fin->q8 == nullptr &&
                                  fin->dst != nullptr && fin->dst_f16 != 0 && fin->quant == 1 && fin->vpp == heads &&
                                  fin->dst_stride == 512 && fin->dst_og == 0 && fin->rd >= 0 && (fin->rd & 1) == 0;
            if (fuse_fin) {
                pdl_launch(sparse_attn_mma_kernel<true>, dim3(heads / 16, T), kThreads, 0, s, q, win, (const uint8_t*) ckv,
                           sel, sel_stride, a, sink, heads, scale, out, *fin);
                if (fin_done != nullptr) *fin_done = true;
            } else {
                pdl_launch(sparse_attn_mma_kernel<false>, dim3(heads / 16, T), kThreads, 0, s, q, win, (const uint8_t*) ckv,
                           sel, sel_stride, a, sink, heads, scale, out, Finish());
            }
            return;
        }
#endif
        heads_per_block = 0;
    }
    // a few queries (a decode step, a short window): their selected rows decoded once a query into the scratch, then
    // the BF16 rows' kernel itself (heads_per_block -1: this way at any T)
    const bool few = heads_per_block == -1 || (heads_per_block == 0 && T <= kAttnScratchT);   // (0: attn_few)
    if (few && attn_scr_fits(T, sel_stride, scr)) {
#if defined(MAYA_DS4_HAS_SM120A) && !defined(MAYA_USE_HIP)
        if (sm120a::sparse_attn_fp4(q, win, (const uint8_t*) ckv, sel, sel_stride, a, sink, heads, T, scale, out,
                                    scr, fin, fin_done, s)) {
            return;
        }
        if (!sm120a::unpack_sel_fp4((const uint8_t*) ckv, sel, sel_stride, a, T, scr->cap, scr->rows, s))
#endif
        pdl_launch(unpack_sel_kernel, dim3(cdiv(sel_stride, kStage), T), kThreads, 0, s, (const uint8_t*) ckv, sel, sel_stride, a,
                   scr->cap, scr->rows);
#if !defined(MAYA_USE_HIP)
        static const bool mh2_on = [] {
            const char* e = std::getenv("DS4_ATTN_MH");
            return e == nullptr || std::atoi(e) != 0;
        }();
        const bool can_fin = fin != nullptr && fin->pdst == nullptr && fin->q8 == nullptr && fin->vpp >= 1 &&
                             d <= kFinMax * kThreads;
        if (mh2_on && T >= 2 && d == 512 && (heads & 1) == 0 && (heads / 2) * T >= 24) {
            if (can_fin) {
                pdl_launch(sparse_attn_mh2_kernel<true>, dim3(heads / 2, T), kThreads, 0, s, q, win, scr->rows,
                           scr->cap, a, sink, heads, scale, out, *fin);
                if (fin_done != nullptr) *fin_done = true;
            } else {
                pdl_launch(sparse_attn_mh2_kernel<false>, dim3(heads / 2, T), kThreads, 0, s, q, win, scr->rows,
                           scr->cap, a, sink, heads, scale, out, Finish());
            }
            return;
        }
        if (T == 1) {
            if (can_fin) {
                pdl_launch(sparse_attn_kernel<true, 8, true>, dim3(heads, T), kThreads, 0, s, q, win, scr->rows, nullptr,
                           scr->cap, a, sink, heads, d, scale, out, *fin);
                if (fin_done != nullptr) *fin_done = true;
            } else {
                pdl_launch(sparse_attn_kernel<true, 8>, dim3(heads, T), kThreads, 0, s, q, win, scr->rows, nullptr,
                           scr->cap, a, sink, heads, d, scale, out, Finish());
            }
        } else
#endif
        if (fin != nullptr && fin->pdst == nullptr && fin->q8 == nullptr && fin->vpp >= 1 && d <= kFinMax * kThreads) {
#if !defined(MAYA_USE_HIP)
            pdl_launch(sparse_attn_kernel<true, 4, true>, dim3(heads, T), kThreads, 0, s, q, win, scr->rows, nullptr,
                       scr->cap, a, sink, heads, d, scale, out, *fin);
#else
            pdl_launch(sparse_attn_kernel<true, 0, true>, dim3(heads, T), kThreads, 0, s, q, win, scr->rows, nullptr,
                       scr->cap, a, sink, heads, d, scale, out, *fin);   // (DS4_FIN_FOLD: the output's finish in it)
#endif
            if (fin_done != nullptr) *fin_done = true;
        } else
#if !defined(MAYA_USE_HIP)
            pdl_launch(sparse_attn_kernel<true, 4>, dim3(heads, T), kThreads, 0, s, q, win, scr->rows, nullptr, scr->cap, a, sink,
                       heads, d, scale, out, Finish());
#else
            pdl_launch(sparse_attn_kernel<true, 0>, dim3(heads, T), kThreads, 0, s, q, win, scr->rows, nullptr, scr->cap, a, sink,
                       heads, d, scale, out, Finish());
#endif
        return;
    }
    // packed rows: as many heads a block as still leaves two blocks a multiprocessor (a decoded row serves them all)
    int G = heads_per_block;
    if (G != 1 && G != 2 && G != 4 && G != 8) {
        G = 8;
        while (G > 1 && (heads % G != 0 || (heads / G) * T < 2 * sm_count())) G /= 2;
    }
    if (heads % G != 0) G = 1;
    const dim3 grid(heads / G, T);
    const uint8_t* c = (const uint8_t*) ckv;
#if defined(MAYA_USE_HIP)
    const char* swizzle = std::getenv("DS4_HIP_ATTN_SWIZZLE");
    if (swizzle && std::atoi(swizzle) == 1) {
        if (G == 8) pdl_launch(sparse_attn_packed_kernel<8, true>, grid, kThreads, 0, s, q, win, c, sel, sel_stride, a, sink, heads, scale, out);
        else if (G == 4) pdl_launch(sparse_attn_packed_kernel<4, true>, grid, kThreads, 0, s, q, win, c, sel, sel_stride, a, sink, heads, scale, out);
        else if (G == 2) pdl_launch(sparse_attn_packed_kernel<2, true>, grid, kThreads, 0, s, q, win, c, sel, sel_stride, a, sink, heads, scale, out);
        else pdl_launch(sparse_attn_packed_kernel<1, true>, grid, kThreads, 0, s, q, win, c, sel, sel_stride, a, sink, heads, scale, out);
        return;
    }
#endif
    if (G == 8) pdl_launch(sparse_attn_packed_kernel<8>, grid, kThreads, 0, s, q, win, c, sel, sel_stride, a, sink, heads, scale, out);
    else if (G == 4) pdl_launch(sparse_attn_packed_kernel<4>, grid, kThreads, 0, s, q, win, c, sel, sel_stride, a, sink, heads, scale, out);
    else if (G == 2) pdl_launch(sparse_attn_packed_kernel<2>, grid, kThreads, 0, s, q, win, c, sel, sel_stride, a, sink, heads, scale, out);
    else pdl_launch(sparse_attn_packed_kernel<1>, grid, kThreads, 0, s, q, win, c, sel, sel_stride, a, sink, heads, scale, out);
}

// (DS4_MULTI_ATTN) sparse_attn's few-queries launches for rows of several conversations: the unpack with each row's own
// cache, then the kernel sparse_attn takes for a run of one query or of a few - each block (head, row) as there
bool sparse_attn_rows(const float* q, const uint16_t* win, const AttnCkv& c, const int* sel, int sel_stride,
                      const AttnRows& a, const float* sink, int heads, int d, int T, float scale, float* out,
                      cudaStream_t s, bool one, const AttnScratch* scr) {
    if (d != 512 || a.gen != 0 || T < 1 || T > kWin || !attn_scr_fits(T, sel_stride, scr)) return false;
    pdl_launch(unpack_sel_rows_kernel, dim3(cdiv(sel_stride, kStage), T), kThreads, 0, s, c, sel, sel_stride, a, scr->cap,
               scr->rows);
#if !defined(MAYA_USE_HIP)
    if (one)
        pdl_launch(sparse_attn_kernel<true, 8>, dim3(heads, T), kThreads, 0, s, q, win, scr->rows, nullptr, scr->cap, a, sink,
                   heads, d, scale, out, Finish());
    else
#else
    (void) one;
#endif
        pdl_launch(sparse_attn_kernel<true, 0>, dim3(heads, T), kThreads, 0, s, q, win, scr->rows, nullptr, scr->cap, a, sink,
                   heads, d, scale, out, Finish());
    return true;
}

void ring_to_ext(const uint8_t* ring, uint16_t* ext, int64_t p0, int n, int d, cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: p0 - the ring row the window starts at)
    pdl_launch(ring_to_ext_kernel, n, kThreads, 0, s, ring, ext, (long long) p0, n, d);
}
void ring_to_ext_runs(const RingRuns& r, uint16_t* ext, int n, int d, cudaStream_t s) {
    if (r.runs > 0) pdl_launch(ring_to_ext_runs_kernel, dim3(n, r.runs), kThreads, 0, s, r, ext, n, d);
}
void ext_to_ring_runs(const RingRuns& r, const uint16_t* ext, int n, int d, cudaStream_t s) {
    if (d % 32 != 0) {
        std::fprintf(stderr, "ds4 ext_to_ring_runs: row of %d not covered\n", d);
        return;
    }
    int tmax = 0;
    for (int k = 0; k < r.runs; ++k) tmax = std::max(tmax, r.T[k]);
    if (tmax > 0) pdl_launch(ext_to_ring_runs_kernel, dim3(tmax, r.runs), kThreads, 0, s, r, ext, n, d);
}
bool kv_rows(uint8_t* ring, uint16_t* ext, int64_t p0, int n, int d, float* x, int T, int len, long long stride,
             const Finish& f, uint8_t* backup, cudaStream_t s, float* qx, int nq, long long qstride, const Finish* fq) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: p0 - the window's position - f.pos and the q rotation it folds)
    if (d % 32 != 0 || T < 1 || T > n || len > kFinMax * kThreads || f.pdst != nullptr || f.q8 != nullptr || f.vpp < 1)
        return false;
    if (qx != nullptr && (fq == nullptr || nq < 1 || fq->pdst != nullptr || fq->q8 != nullptr || fq->vpp < 1)) return false;
    pdl_launch(kv_rows_kernel, n + (qx != nullptr ? nq : 0), kThreads, 0, s, ring, ext, (long long) p0, n, d, x, len, stride,
               f, T, backup, qx, qstride, qx != nullptr ? *fq : Finish());
    return true;
}
void ext_to_ring(const uint16_t* ext, uint8_t* ring, int64_t p0, int n, int T, int d, cudaStream_t s, uint8_t* backup) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: p0 - the ring rows the window writes)
    if (d % 32 != 0) {
        std::fprintf(stderr, "ds4 ext_to_ring: row of %d not covered\n", d);
        return;
    }
    pdl_launch(ext_to_ring_kernel, T, kThreads, 0, s, ext, ring, (long long) p0, n, T, d, backup);
}
void ring_restore(uint8_t* ring, const uint8_t* backup, int64_t p0, int n, int keep, int T, int d, cudaStream_t s) {
    if (T > keep)
        pdl_launch(ring_restore_kernel, T - keep, kThreads, 0, s, ring, backup, (long long) p0, n, keep, kv_row_bytes(kKvFp8, d));
}
void ring_restore_batch(const RingBatch& b, int64_t p0, int n, int keep, int T, int d, cudaStream_t s) {
    if (T > keep && b.n > 0)
        pdl_launch(ring_restore_batch_kernel, dim3(T - keep, b.n), kThreads, 0, s, b, (long long) p0, n, keep,
                   kv_row_bytes(kKvFp8, d));
}
void comp_restore_batch(const CompBatch& b, int64_t p0, int keep, int d, cudaStream_t s) {
    if (b.n > 0) pdl_launch(comp_restore_batch_kernel, b.n, kThreads, 0, s, b, (long long) p0, keep, d);
}
void hc_mean(const float* h, int T, int hc, int dim, float* out, long long out_stride, cudaStream_t s) {
    pdl_launch(hc_mean_kernel, dim3(cdiv(dim, kThreads), T), kThreads, 0, s, h, hc, dim, out, out_stride);
}
void iota_rows(int* out, int T, int n, int stride, cudaStream_t s) { pdl_launch(iota_rows_kernel, T, 64, 0, s, out, n, stride); }
void iota_rows_at(int* out, int T, const IotaRows& r, int stride, cudaStream_t s) {
    if (T > 0) pdl_launch(iota_rows_at_kernel, T, 64, 0, s, out, r, stride);
}
void markov_add(float* logits, const uint16_t* E, const uint16_t* H, const int* tok, int V, int R, cudaStream_t s) {
    pdl_launch(markov_kernel, cdiv(V, kThreads / 32), kThreads, (size_t) R * sizeof(float), s, logits, E, H, tok, V, R);
}
void markov_share(float* logits, const uint16_t* H, const uint16_t* erow, int vn, int R, cudaStream_t s) {
    pdl_launch(markov_share_kernel, cdiv(vn, kThreads / 32), kThreads, (size_t) R * sizeof(float), s, logits, H, erow, vn, R);
}
void markov_add_q8(float* logits, const uint16_t* E, const uint8_t* Hq, const int* tok, int V, int R, cudaStream_t s) {
    pdl_launch(markov_q8_kernel, cdiv(V, kThreads / 32), kThreads, (size_t) R * sizeof(float), s, logits, E, Hq, tok, V,
               R);
}
void markov_share_q8(float* logits, const uint8_t* Hq, const uint16_t* erow, int vn, int R, cudaStream_t s) {
    pdl_launch(markov_share_q8_kernel, cdiv(vn, kThreads / 32), kThreads, (size_t) R * sizeof(float), s, logits, Hq,
               erow, vn, R);
}
void markov_share_q8_argmax(const float* logits, const uint8_t* Hq, const uint16_t* erow, int vn, int v0, int R,
                            float* part_v, int* part_i, unsigned* cnt, unsigned* slot, unsigned seq, cudaStream_t s) {
    const int nb = std::max(1, std::min(std::min(kMkArgMaxBlocks, sm_count() * 4), cdiv(vn, kThreads / 32)));
    pdl_launch(markov_share_argmax_kernel<true>, nb, kThreads, (size_t) R * sizeof(float), s, logits, (const void*) Hq,
               erow, vn, v0, R, part_v, part_i, cnt, slot, seq);
}
void markov_share_argmax(const float* logits, const uint16_t* H, const uint16_t* erow, int vn, int v0, int R,
                         float* part_v, int* part_i, unsigned* cnt, unsigned* slot, unsigned seq, cudaStream_t s) {
    const int nb = std::max(1, std::min(std::min(kMkArgMaxBlocks, sm_count() * 4), cdiv(vn, kThreads / 32)));
    pdl_launch(markov_share_argmax_kernel<false>, nb, kThreads, (size_t) R * sizeof(float), s, logits, (const void*) H,
               erow, vn, v0, R, part_v, part_i, cnt, slot, seq);
}
void markov_share_q8_top3(const float* logits, const uint8_t* Hq, const uint16_t* erow, int vn, int v0, int R,
                          float* part_v, int* part_i, unsigned* cnt, unsigned* slot, unsigned seq, cudaStream_t s) {
    const int nb = std::max(1, std::min(std::min(kMkArgMaxBlocks, sm_count() * 4), cdiv(vn, kThreads / 32)));
    pdl_launch(markov_share_top3_kernel<true>, nb, kThreads, (size_t) R * sizeof(float), s, logits, (const void*) Hq,
               erow, vn, v0, R, part_v, part_i, cnt, slot, seq);
}
void markov_share_top3(const float* logits, const uint16_t* H, const uint16_t* erow, int vn, int v0, int R,
                       float* part_v, int* part_i, unsigned* cnt, unsigned* slot, unsigned seq, cudaStream_t s) {
    const int nb = std::max(1, std::min(std::min(kMkArgMaxBlocks, sm_count() * 4), cdiv(vn, kThreads / 32)));
    pdl_launch(markov_share_top3_kernel<false>, nb, kThreads, (size_t) R * sizeof(float), s, logits, (const void*) H,
               erow, vn, v0, R, part_v, part_i, cnt, slot, seq);
}
void markov_pick_top3(const unsigned* slots, int nm, unsigned seq, int* tok1, int* out_tok, float* out_val,
                      const uint16_t* E, uint16_t* erow, int R, int pick_rank, cudaStream_t s) {
    pdl_launch(markov_pick_top3_kernel, 1, 256, 0, s, slots, nm, seq, tok1, out_tok, out_val, E, erow, R, pick_rank);
}
void argmax_share(const float* row, int vn, int v0, unsigned* slot, unsigned seq, cudaStream_t s) {
    pdl_launch(argmax_share_kernel, 1, 1024, 0, s, row, vn, v0, slot, seq);
}
void argmax_share_rows(const float* rows, int n_rows, size_t ld, int vn, int v0, unsigned* slots, int slot_stride,
                       unsigned seq, cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: seq advances per greedy step/verify)
    if (n_rows <= 0) return;
    pdl_launch(argmax_share_rows_kernel, n_rows, 1024, 0, s, rows, ld, vn, v0, slots, slot_stride, seq);
}
void markov_pick(const unsigned* slots, int nm, unsigned seq, int* tok, const uint16_t* E, uint16_t* erow, int R,
                 cudaStream_t s) {
    pdl_launch(markov_pick_kernel, 1, 256, 0, s, slots, nm, seq, tok, E, erow, R);
}
void confidence(const float* x, const uint16_t* E, const int* tok, const float* w, int T, int dim, int R, float* out,
                cudaStream_t s) {
    pdl_launch(confidence_kernel, T, 1024, 0, s, x, E, tok, w, dim, R, out);
}
void logprob_rows(const float* logits, int V, int T, const int* hist, int h, float repeat, float freq, float present,
                  const int* ids, int k, LogprobRow* out, cudaStream_t s) {
    if (T < 1) return;
    const size_t bits = hist != nullptr && h > 0 ? (size_t) ((V + 31) / 32) * sizeof(unsigned) : 0;
    logprob_rows_kernel<<<T, kLpThreads, bits, s>>>(logits, V, hist, h, repeat, freq, present, ids,
                                                    std::max(0, std::min(k, kTopLogprobs)), out);
}

void engram_dequant(const uint8_t* rows, const uint8_t* scales, int n, int hd, float* out, cudaStream_t s, int fmt) {
    pdl_launch(engram_dequant_kernel, n, kThreads, 0, s, rows, scales, hd, out, fmt);
}

void engram_gate(float* h, const float* kv, const float* w, int hc, int dim, int T, float eps, cudaStream_t s) {
    pdl_launch(engram_gate_kernel, dim3(hc, T), 1024, 0, s, h, kv, w, hc, dim, eps);
}
void engram_gate_stream(float* h, const float* key, const float* val, const float* w, int hc, int k, int dim, int T,
                        float eps, cudaStream_t s) {
    if (T > 0) pdl_launch(engram_gate_stream_kernel, dim3(T), 1024, 0, s, h, key, val, w + (size_t) k * dim, hc, k, dim, eps);
}

void gather_rows(const float* x, const Gather& g, int n, int cols, float* out, cudaStream_t s) {
    if (n > 0) pdl_launch(gather_kernel, dim3(cdiv(cols, kThreads), n), kThreads, 0, s, x, g, cols, out);
}
void gather_cols(const uint8_t* src, size_t pitch, size_t col0, size_t width, int rows, uint8_t* out, cudaStream_t s) {
    if (rows <= 0 || width == 0) return;
    const unsigned bx = (unsigned) std::min(4, cdiv((int) width, kThreads));
    pdl_launch(gather_cols_kernel, dim3(bx, (unsigned) rows), kThreads, 0, s, src, pitch, col0, width, out);
}

void combine(const float* ed, const float* cpu, const float* sh, const Combine& c, int T, int dim, float* out,
             cudaStream_t s) {
    pdl_launch(combine_kernel, dim3(cdiv(dim, kThreads), T), kThreads, 0, s, ed, cpu, sh, c, dim, out);
}

namespace {
// Intel GPUs, a layer split across several cards: the hand-offs and their flags go through the host.  A SYCL kernel
// on one card polling a flag another card's kernel writes is not reliable on these drivers (measured on two Arc Pro
// B70s: the same two-member all-reduce hung, segfaulted or passed from run to run at one size), so the producer waits
// for its copies on the host and writes the flag there; the consumer waits on the host and then copies in.
bool host_xfer() {
#if defined(MAYA_USE_SYCL)
    static const bool on = maya::sycl_compat::multi_device();
    return on;
#else
    return false;
#endif
}
// a bounded wait: a hand-off that never arrives fails the process instead of stopping a worker thread for good (the
// engine's watchdog reports and restarts a stalled request, but only while its threads make progress)
void host_wait(const unsigned* flag, unsigned seq) {
    static const int secs = [] {
        const char* e = std::getenv("DS4_XFER_TIMEOUT_S");
        const int v = e != nullptr ? std::atoi(e) : 600;
        return v > 0 ? v : 600;
    }();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(secs);
    while ((int) (*(volatile const unsigned*) flag - seq) < 0) {
        if (std::chrono::steady_clock::now() > deadline) {
            std::fprintf(stderr, "ds4: host hand-off timed out after %d s: flag %u, waiting for %u (DS4_XFER_TIMEOUT_S)\n",
                         secs, *(volatile const unsigned*) flag, seq);
            std::fflush(stderr);
            std::abort();
        }
        std::this_thread::yield();
    }
    std::atomic_thread_fence(std::memory_order_acquire);
}
}  // namespace

void xfer_put(const Xfer& x, unsigned* flag, unsigned seq, unsigned* cnt, cudaStream_t s) {
    if (host_xfer()) {
        for (int i = 0; i < x.n; ++i)
            if (x.bytes[i] != 0)
                (void) cudaMemcpyAsync(x.dst[i], x.src[i], x.bytes[i], cudaMemcpyDeviceToHost, s);
        (void) cudaStreamSynchronize(s);
        if (flag != nullptr) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile unsigned*) flag = seq;
        }
        (void) cnt;
        return;
    }
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the hand-off's sequence and its arrival count)
    const size_t total = xfer_units(x);
    const int blocks = (int) std::max<size_t>(1, std::min<size_t>(64, (total + kThreads - 1) / kThreads));
    pdl_launch(xfer_put_kernel, blocks, kThreads, 0, s, x, flag, seq, cnt);
    // (another GPU, or the host, waits for this flag: on Windows the put must not sit in the queue - #303: two RTX 3080s
    //  hung at the first hand-off, the receiver spinning on a flag whose writer had never been submitted)
    win_submit(s);
}
void win_submit(cudaStream_t s) {
#if defined(_WIN32)
    static const bool on = [] {
        const char* v = std::getenv("DS4_WIN_SUBMIT");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (on) {
        (void) cudaStreamQuery(s);
        (void) cudaGetLastError();
    }
#else
    (void) s;
#endif
}
void xfer_get(const Xfer& x, const unsigned* flag, unsigned seq, cudaStream_t s) {
    if (host_xfer()) {
        host_wait(flag, seq);
        for (int i = 0; i < x.n; ++i)
            if (x.bytes[i] != 0)
                (void) cudaMemcpyAsync(x.dst[i], x.src[i], x.bytes[i], cudaMemcpyHostToDevice, s);
        return;
    }
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the hand-off's sequence)
    const size_t total = xfer_units(x);
    const int blocks = (int) std::max<size_t>(1, std::min<size_t>(64, (total + kThreads - 1) / kThreads));
    pdl_launch(xfer_get_kernel, blocks, kThreads, 0, s, x, flag, seq);
}
void wait_flags(const unsigned* flags, int n, int stride, unsigned seq, cudaStream_t s) {
    if (host_xfer()) {
        for (int i = 0; i < n; ++i) host_wait(flags + (size_t) i * stride, seq);
        return;
    }
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the flags' sequences)
    if (n > 0) pdl_launch(wait_flags_kernel, 1, 32, 0, s, flags, n, stride, seq);
}
void set_flag(unsigned* flag, unsigned v, cudaStream_t s) {
    if (host_xfer()) {
        (void) cudaStreamSynchronize(s);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        *(volatile unsigned*) flag = v;
        return;
    }
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the flag's value)
    pdl_launch(set_flag_kernel, 1, 1, 0, s, flag, v);
    win_submit(s);   // (the writer on another GPU waits for this acknowledgement before its next put - #384)
}
void tab_set(const unsigned long long* pairs, int n, cudaStream_t s) {
    if (n > 0) pdl_launch(tab_set_kernel, cdiv(n, 128), 128, 0, s, pairs, n);
}
__global__ void __launch_bounds__(kThreads) logits_gather_kernel(const LogitsGather g) {
    pdl_wait();
    if ((int) threadIdx.x < g.n) wait_at_least(g.flags + (size_t) threadIdx.x * g.flag_stride, g.seq);
    __syncthreads();
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int p = 0; p < g.n; ++p) {
        const float* sp = g.src[p];
        const int m0 = g.m0[p], mn = g.mn[p];
        if ((m0 & 3) == 0 && (mn & 3) == 0 && (g.V & 3) == 0) {
            const int mn4 = mn >> 2, V4 = g.V >> 2, m04 = m0 >> 2;
            const int tot = g.rows * mn4;
            const float4* s4 = (const float4*) sp;
            float4* d4 = (float4*) g.dst;
            for (int q = tid; q < tot; q += stride) {
                const int r = q / mn4, c = q - r * mn4;
                d4[(size_t) r * V4 + m04 + c] = ld_fresh(s4 + q);
            }
        } else {
            const int tot = g.rows * mn;
            for (int q = tid; q < tot; q += stride) {
                const int r = q / mn, c = q - r * mn;
                g.dst[(size_t) r * g.V + m0 + c] = ld_fresh(sp + q);
            }
        }
    }
}
void logits_gather(const LogitsGather& g, cudaStream_t s) {
    graphs::Dyn dyn;
    if (g.n <= 0 || g.rows <= 0) return;
    pdl_launch(logits_gather_kernel, 64, kThreads, 0, s, g);
}
bool allreduce_post(float* x, int n, const ArGroup& a, int mi, unsigned seq, unsigned* cnt, cudaStream_t s,
                    const HcPost& hp) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the collective's sequence and its slot)
    if (a.nm == 2 && a.ar2 > 0 && a.pflags != nullptr && hp.res != nullptr && hp.out != nullptr && hp.dim > 0 &&
        hp.dim % 4 == 0 && hp.hc >= 1 && hp.hc <= 8 && n % hp.dim == 0) {
        const int slot = (int) (seq % (unsigned) a.slots);
        const int n4 = n / 4;
        const int blocks = std::max(1, std::min(kAr2Blocks, cdiv(n4, kThreads)));
        if (a.ar2 == 2)
            raw_launch(ar2_kernel<true, true>, blocks, kThreads, 0, s, x, n4, a.data, a.stride, a.pflags, mi, slot,
                       a.slots, seq, hp);
        else
            raw_launch(ar2_kernel<false, true>, blocks, kThreads, 0, s, x, n4, a.data, a.stride, a.pflags, mi, slot,
                       a.slots, seq, hp);
        return true;
    }
    static const bool f16 = [] {
        const char* e = std::getenv("DS4_AR_F16");
        return e == nullptr || std::atoi(e) != 0;
    }();
    static const bool q8_ar = [] {
        const char* e = std::getenv("DS4_AR_Q8");
        return e != nullptr && std::atoi(e) != 0;
    }();
    static const bool ag_on = [] {
        const char* e = std::getenv("DS4_AR_AG");
        return e == nullptr || std::atoi(e) != 0;
    }();
    if (a.nm > 2 && f16 && a.bflags != nullptr && hp.res != nullptr &&
        hp.out != nullptr && hp.dim > 0 && hp.dim % 4 == 0 && hp.hc >= 1 && hp.hc <= 8 && n % hp.dim == 0) {
        const int slot = (int) (seq % (unsigned) a.slots);
        const int n4 = n / 4;
        const int blocks = std::max(1, std::min(kArBlocks, cdiv(n4, kThreads)));
        if (ag_on && a.nm <= 4 && n <= a.ag_max_n) {
            if (q8_ar && (n & 31) == 0 && (size_t) n <= a.stride && (((uintptr_t) x | (uintptr_t) a.data) & 15u) == 0) {
                const int n32 = n >> 5;
                const int b32 = std::max(1, std::min(kArBlocks, cdiv(n32, kThreads >> 3)));
                pdl_launch(ar_ag8_kernel<true>, b32, kThreads, 0, s, x, n32, a.data, a.stride, a.bflags, a.nm, mi,
                           slot, a.slots, seq, hp);
            } else if ((n & 7) == 0 && (a.stride & 3) == 0 && (((uintptr_t) x | (uintptr_t) a.data) & 15u) == 0) {
                const int n8 = n / 8;
                const int b8 = std::max(1, std::min(kArBlocks, cdiv(n8, kThreads)));
                pdl_launch(ar_ag16_u4_kernel<true>, b8, kThreads, 0, s, x, n8, a.data, a.stride, a.bflags, a.nm, mi,
                           slot, a.slots, seq, hp);
            } else {
                pdl_launch(ar_ag16_kernel<true>, blocks, kThreads, 0, s, x, n4, a.data, a.stride, a.bflags, a.nm, mi,
                           slot, a.slots, seq, hp);
            }
            return true;
        }
        if (a.sums != nullptr) {
            if (q8_ar && (n & 31) == 0 && (size_t) n <= a.stride &&
                (((uintptr_t) x | (uintptr_t) a.data | (uintptr_t) a.sums) & 15u) == 0) {
                const int n32 = n >> 5;
                const int b32 = std::max(1, std::min(kArBlocks, cdiv(n32, kThreads >> 3)));
                pdl_launch(ar_rs8_kernel<true>, b32, kThreads, 0, s, x, n32, a.data, a.sums, a.stride, a.bflags, a.nm,
                           mi, slot, a.slots, seq, hp);
            } else if ((n & 7) == 0 && (a.stride & 3) == 0 && (((uintptr_t) x | (uintptr_t) a.data | (uintptr_t) a.sums) & 15u) == 0) {
                const int n8 = n / 8;
                const int b8 = std::max(1, std::min(kArBlocks, cdiv(n8, kThreads)));
                pdl_launch(ar_rs16_u4_kernel<true>, b8, kThreads, 0, s, x, n8, a.data, a.sums, a.stride, a.bflags, a.nm,
                           mi, slot, a.slots, seq, hp);
            } else {
                pdl_launch(ar_rs16_post_kernel, blocks, kThreads, 0, s, x, n4, a.data, a.sums, a.stride, a.bflags, a.nm, mi,
                           slot, a.slots, seq, hp);
            }
            return true;
        }
    }
    allreduce(x, n, a, mi, seq, cnt, s);
    return false;
}
void allreduce(float* x, int n, const ArGroup& a, int mi, unsigned seq, unsigned* cnt, cudaStream_t s) {
    graphs::Dyn dyn;   // (MAYA_DS4_GRAPHS: the collective's sequence and its slot)
    const int slot = (int) (seq % (unsigned) a.slots);
    if (a.nm == 2 && a.ar2 > 0 && a.pflags != nullptr) {   // (DS4_AR2: the put and the sums in one pipelined launch)
        const int n4 = n / 4;
        const int blocks = std::max(1, std::min(kAr2Blocks, cdiv(n4, kThreads)));
        if (a.ar2 == 2)
            raw_launch(ar2_kernel<true>, blocks, kThreads, 0, s, x, n4, a.data, a.stride, a.pflags, mi, slot,
                       a.slots, seq, HcPost());   // (the kernel's defaulted tail, spelled out: a function pointer
        else   //  carries no defaults, and the hook needs the count the kernel itself takes)
            raw_launch(ar2_kernel<false>, blocks, kThreads, 0, s, x, n4, a.data, a.stride, a.pflags, mi, slot,
                       a.slots, seq, HcPost());
        return;
    }
    if (a.nm > 2 && a.sums != nullptr && a.bflags != nullptr) {   // (the reduce-scatter: ar_rs_kernel)
        static const bool f16 = [] {
            const char* e = std::getenv("DS4_AR_F16");
            return e == nullptr || std::atoi(e) != 0;   // (on unless DS4_AR_F16=0)
        }();
        static const bool q8_ar = [] {
            const char* e = std::getenv("DS4_AR_Q8");
            return e != nullptr && std::atoi(e) != 0;
        }();
        static const bool ag_on = [] {
            const char* e = std::getenv("DS4_AR_AG");
            return e == nullptr || std::atoi(e) != 0;   // (on unless DS4_AR_AG=0)
        }();
        const int n4 = n / 4;
        const int blocks = std::max(1, std::min(kArBlocks, cdiv(n4, kThreads)));
        if (f16 && ag_on && a.nm <= 4 && n <= a.ag_max_n) {
            if (q8_ar && (n & 31) == 0 && (size_t) n <= a.stride && (((uintptr_t) x | (uintptr_t) a.data) & 15u) == 0) {
                const int n32 = n >> 5;
                const int b32 = std::max(1, std::min(kArBlocks, cdiv(n32, kThreads >> 3)));
                pdl_launch(ar_ag8_kernel<false>, b32, kThreads, 0, s, x, n32, a.data, a.stride, a.bflags, a.nm, mi,
                           slot, a.slots, seq, HcPost());
            } else if ((n & 7) == 0 && (a.stride & 3) == 0 && (((uintptr_t) x | (uintptr_t) a.data) & 15u) == 0) {
                const int n8 = n / 8;
                const int b8 = std::max(1, std::min(kArBlocks, cdiv(n8, kThreads)));
                pdl_launch(ar_ag16_u4_kernel<false>, b8, kThreads, 0, s, x, n8, a.data, a.stride, a.bflags, a.nm, mi,
                           slot, a.slots, seq, HcPost());
            } else {
                pdl_launch(ar_ag16_kernel<false>, blocks, kThreads, 0, s, x, n4, a.data, a.stride, a.bflags, a.nm, mi,
                           slot, a.slots, seq, HcPost());
            }
        } else if (f16) {
            if (q8_ar && (n & 31) == 0 && (size_t) n <= a.stride &&
                (((uintptr_t) x | (uintptr_t) a.data | (uintptr_t) a.sums) & 15u) == 0) {
                const int n32 = n >> 5;
                const int b32 = std::max(1, std::min(kArBlocks, cdiv(n32, kThreads >> 3)));
                pdl_launch(ar_rs8_kernel<false>, b32, kThreads, 0, s, x, n32, a.data, a.sums, a.stride, a.bflags, a.nm, mi,
                           slot, a.slots, seq, HcPost());
            } else if ((n & 7) == 0 && (a.stride & 3) == 0 && (((uintptr_t) x | (uintptr_t) a.data | (uintptr_t) a.sums) & 15u) == 0) {
                const int n8 = n / 8;
                const int b8 = std::max(1, std::min(kArBlocks, cdiv(n8, kThreads)));
                pdl_launch(ar_rs16_u4_kernel<false>, b8, kThreads, 0, s, x, n8, a.data, a.sums, a.stride, a.bflags, a.nm, mi,
                           slot, a.slots, seq, HcPost());
            } else {
                pdl_launch(ar_rs16_kernel, blocks, kThreads, 0, s, x, n4, a.data, a.sums, a.stride, a.bflags, a.nm, mi,
                           slot, a.slots, seq);
            }
        } else
            pdl_launch(ar_rs_kernel, blocks, kThreads, 0, s, x, n4, a.data, a.sums, a.stride, a.bflags, a.nm, mi, slot, a.slots, seq);
        return;
    }
    Xfer xp;
    xp.n = 1;
    xp.src[0] = x;
    xp.dst[0] = a.data + ((size_t) mi * a.slots + slot) * a.stride;
    xp.bytes[0] = (size_t) n * 4;
    xfer_put(xp, a.flags + ((size_t) mi * a.slots + slot) * 32, seq, cnt, s);
    const int n4 = n / 4;
    const int blocks = std::max(1, std::min(64, cdiv(n4, kThreads)));
    pdl_launch(ar_sum_kernel, blocks, kThreads, 0, s, x, n4, a.data, a.stride, a.flags, a.nm, mi, slot, a.slots, seq);
}

#if defined(MAYA_USE_HIP) || defined(DS4_CUDA_PEER_AR)
bool allreduce_peer(float* x, int n, const PeerAr& a, int mi, unsigned seq, cudaStream_t s) {
    if (!x || (reinterpret_cast<uintptr_t>(x) & 15u) || n <= 0 || n % 4 || mi < 0 || mi > 1 || !a.recv || !a.peer_recv ||
        (reinterpret_cast<uintptr_t>(a.recv) & 15u) || (reinterpret_cast<uintptr_t>(a.peer_recv) & 15u) || !a.flags ||
        !a.peer_flags || !a.error || !a.timeout_ticks || a.stride < size_t(n) || a.stride % 4) return false;
    const int blocks = std::max(1, std::min(kPeerArBlocks, cdiv(n / 4, kThreads)));
    ar_peer_kernel<<<blocks, kThreads, 0, s>>>(x, n / 4, a, mi, seq);
    return cudaPeekAtLastError() == cudaSuccess;
}
bool peer_ar_init_sentinel(float* recv, size_t n_floats, cudaStream_t s) {
    if (!recv || n_floats == 0) return false;
    const int blocks = (int) std::min<size_t>(1024, (n_floats + 255) / 256);
    peer_fill_u32_kernel<<<blocks, 256, 0, s>>>(reinterpret_cast<unsigned*>(recv), n_floats, kPeerSentinel);
    return cudaPeekAtLastError() == cudaSuccess;
}
bool allreduce_peer_sentinel(float* x, int n, const PeerAr& a, int mi, unsigned seq, cudaStream_t s, const HcPost* hp) {
    if (!x || (reinterpret_cast<uintptr_t>(x) & 15u) || n <= 0 || n % 4 || mi < 0 || mi > 1 || !a.recv || !a.peer_recv ||
        (reinterpret_cast<uintptr_t>(a.recv) & 15u) || (reinterpret_cast<uintptr_t>(a.peer_recv) & 15u) ||
        !a.error || !a.timeout_ticks || a.stride < size_t(n) || a.stride % 4) return false;
    const int blocks = std::max(1, std::min(kPeerArBlocks, cdiv(n / 4, kThreads)));
    if (hp != nullptr && hp->res != nullptr && hp->out != nullptr && hp->dim > 0 && (hp->dim % 4) == 0) {
        ar_peer_sentinel_kernel<true><<<blocks, kThreads, 0, s>>>(x, n / 4, a, mi, seq, *hp);
    } else {
        HcPost empty{};
        ar_peer_sentinel_kernel<false><<<blocks, kThreads, 0, s>>>(x, n / 4, a, mi, seq, empty);
    }
    return cudaPeekAtLastError() == cudaSuccess;
}
bool allreduce_peer_pipe(float* x, int n, const PeerAr& a, int mi, unsigned seq, bool f16_wire, cudaStream_t s) {
    if (!x || (reinterpret_cast<uintptr_t>(x) & 15u) || n <= 0 || n % 4 || mi < 0 || mi > 1 || !a.recv || !a.peer_recv ||
        (reinterpret_cast<uintptr_t>(a.recv) & 15u) || (reinterpret_cast<uintptr_t>(a.peer_recv) & 15u) || !a.flags ||
        !a.peer_flags || !a.error || !a.timeout_ticks || a.stride < (size_t) kPeerArBlocks * 4 || a.stride % 4) return false;
    const int blocks = std::max(1, std::min(kPeerArBlocks, cdiv(n / 4, kThreads)));
    if (f16_wire) ar_peer_pipe_kernel<true><<<blocks, kThreads, 0, s>>>(x, n / 4, a, mi, seq);
    else ar_peer_pipe_kernel<false><<<blocks, kThreads, 0, s>>>(x, n / 4, a, mi, seq);
    return cudaPeekAtLastError() == cudaSuccess;
}
// CUDA loads a kernel on a device at its first launch there (lazy loading, the default since CUDA 12.2), and with
// peer access on that load can wait for the device's or its peer's running work. The transports' kernels spin for
// their partner, so a first launch beside a spinning partner never returns: calibrate_peer submits both ranks from
// one thread and hung for good on 8x RTX 3090 (NVLink pairs). Load them up front on the current device.
void peer_ar_preload() {
#if !defined(MAYA_USE_HIP)
    cudaFuncAttributes fa{};
    (void) cudaFuncGetAttributes(&fa, ar_peer_kernel);
    (void) cudaFuncGetAttributes(&fa, ar_peer_sentinel_kernel<false>);
    (void) cudaFuncGetAttributes(&fa, ar_peer_sentinel_kernel<true>);
    (void) cudaFuncGetAttributes(&fa, ar_peer_pipe_kernel<false>);
    (void) cudaFuncGetAttributes(&fa, ar_peer_pipe_kernel<true>);
    (void) cudaFuncGetAttributes(&fa, ar_sum_kernel);
    (void) cudaFuncGetAttributes(&fa, xfer_put_kernel);
    (void) cudaFuncGetAttributes(&fa, xfer_get_kernel);
    (void) cudaFuncGetAttributes(&fa, ar2_kernel<true>);
    (void) cudaFuncGetAttributes(&fa, ar2_kernel<false>);
    (void) cudaGetLastError();
#endif
}
#endif

// allreduce_dma with DS4_AR_F16=0: its pieces' schedule with the FP32 partials (x's own rows out, no FP16 copy) - the
// copies out on aux's s2 (the D2H engine), the sums (ar_sum_zc_kernel) and the gather (ar_from_zc_kernel) by the SMs
// from host memory; past DS4_AR_ZC's members or without aux, ar_rs_kernel.  The rows and the sums are F32-sized
// already (G.arb.data, G.arb.sums).  x's slice [q0, q1) of a piece takes its sums in place and goes out from there;
// the gather writes the rest of the piece only past this member's own flags, so past every copy out of x
// DS4_AR_ZC_BLOCKS (1024 unless set): the zero-copy all-reduce kernels' grid at most - they spend their time waiting
// on PCIe loads, so a full grid holds every SM through them; a few dozen blocks keep the link as busy and leave the
// rest of the device to work beside them (a paired prompt run, the slabs' sums).  Each sum is its element's alone:
// the same bits at any grid
static int ar_zc_blocks() {
    static const int n = [] {
        const char* e = std::getenv("DS4_AR_ZC_BLOCKS");
        return e != nullptr && std::atoi(e) > 0 ? std::atoi(e) : 24;
    }();
    return n;
}
static void allreduce_dma_f32(float* x, int n, const ArGroup& a, int mi, unsigned seq, cudaStream_t s,
                              const ArAux* aux, int zc_max) {
    const int slot = (int) (seq % (unsigned) a.slots), nm = a.nm, n4 = n / 4;
    if (nm > std::min(8, zc_max) || aux == nullptr || aux->s2 == nullptr) {
        allreduce(x, n, a, mi, seq, nullptr, s);   // (three members or more, sums and bflags: ar_rs_kernel)
        return;
    }
    float4* x4 = (float4*) x;
    auto hrow = [&](int m) { return (float4*) (a.data + ((size_t) m * a.slots + slot) * a.stride); };
    float4* hsum = (float4*) (a.sums + (size_t) slot * a.stride);
    const int fs = a.slots * kArBlocks * 8;
    const int P4 = cdiv(n4, kArPieces);
    auto piece = [&](int p, int& p0, int& p1, int& q0, int& q1) {
        p0 = std::min(n4, p * P4), p1 = std::min(n4, p0 + P4);
        const int cqp = cdiv(std::max(1, p1 - p0), nm);
        q0 = std::min(p1, p0 + mi * cqp), q1 = std::min(p1, q0 + cqp);
    };
    auto rfp = [&](int p) { return a.bflags + ((size_t) slot * kArBlocks + p) * 8; };
    auto sfp = [&](int p) { return a.bflags + (((size_t) nm * a.slots + slot) * kArBlocks + p) * 8; };
    cudaEventRecord(aux->ev[0], s);
    cudaStreamWaitEvent(aux->s2, aux->ev[0], 0);
    for (int p = 0; p < kArPieces; ++p) {
        int p0, p1, q0, q1;
        piece(p, p0, p1, q0, q1);
        if (q0 > p0) cudaMemcpyAsync(hrow(mi) + p0, x4 + p0, (size_t) (q0 - p0) * 16, cudaMemcpyDefault, aux->s2);
        if (p1 > q1) cudaMemcpyAsync(hrow(mi) + q1, x4 + q1, (size_t) (p1 - q1) * 16, cudaMemcpyDefault, aux->s2);
        pdl_launch(set_flag_kernel, 1, 1, 0, aux->s2, rfp(p) + (size_t) mi * fs, seq);
    }
    for (int p = 0; p < kArPieces; ++p) {
        int p0, p1, q0, q1;
        piece(p, p0, p1, q0, q1);
        pdl_launch(wait_flags_kernel, 1, 32, 0, s, rfp(p), nm, fs, seq);
        if (q1 > q0)
            pdl_launch(ar_sum_zc_kernel, std::max(1, std::min(ar_zc_blocks(), cdiv(q1 - q0, kThreads))), kThreads, 0, s, x4, (const float4*) hrow(0), a.slots * a.stride / 4, nm, mi, q0, q1);
        cudaEventRecord(aux->ev[1 + p], s);
    }
    for (int p = 0; p < kArPieces; ++p) {
        int p0, p1, q0, q1;
        piece(p, p0, p1, q0, q1);
        cudaStreamWaitEvent(aux->s2, aux->ev[1 + p], 0);
        if (q1 > q0) cudaMemcpyAsync(hsum + q0, x4 + q0, (size_t) (q1 - q0) * 16, cudaMemcpyDefault, aux->s2);
        pdl_launch(set_flag_kernel, 1, 1, 0, aux->s2, sfp(p) + (size_t) mi * fs, seq);
    }
    for (int p = 0; p < kArPieces; ++p) {
        int p0, p1, q0, q1;
        piece(p, p0, p1, q0, q1);
        pdl_launch(wait_flags_kernel, 1, 32, 0, s, sfp(p), nm, fs, seq);
        if (p1 > p0)
            pdl_launch(ar_from_zc_kernel, std::max(1, std::min(ar_zc_blocks(), cdiv(p1 - p0, kThreads))), kThreads, 0, s, x4, (const float4*) hsum, p1, q0, q1, p0);
    }
}

void allreduce_dma(float* x, int n, const ArGroup& a, int mi, unsigned seq, void* scratch, cudaStream_t s,
                   const ArAux* aux) {
    const int slot = (int) (seq % (unsigned) a.slots), nm = a.nm;
    const int n4 = n / 4, cq = (n4 + nm - 1) / nm;
    const int c0 = std::min(n4, mi * cq), c1 = std::min(n4, (mi + 1) * cq);
    uint2* own = (uint2*) scratch;   // this member's FP16 partial (a uint2 a float4), then the sums
    uint2* peers = own + n4;         // [nm][cq]: the members' partials of slice mi
    auto hrow = [&](int m) { return (uint2*) (a.data + ((size_t) m * a.slots + slot) * a.stride); };
    uint2* hsum = (uint2*) (a.sums + (size_t) slot * a.stride);
    // (ar_rs16_kernel's first block's flags: member m's partial out at rf + m * fs, its sums at sf + m * fs)
    unsigned* rf = a.bflags + (size_t) slot * kArBlocks * 8;
    unsigned* sf = a.bflags + ((size_t) nm * a.slots + slot) * kArBlocks * 8;
    const int fs = a.slots * kArBlocks * 8;
    const int blocks = std::max(1, std::min(1024, cdiv(n4, kThreads)));
    // the H2D side by the SMs up to 4 members (16K-token prompt on 9 GPUs, --tp 4: 743 -> 785 tok/s), the copy
    // engine past that (--tp 8: 719 by the copy engine, 676 by the SMs); DS4_AR_ZC=0 / 1 / 2.. sets the most members
    const int zc_max = ds4_ar_zc_max_env();
    // DS4_AR_F16=0: the FP32 partials (allreduce_dma_f32), as the decode's ar_rs_kernel then; else FP16 on the wire
    const bool f32 = !ds4_ar_f16_env();
    if (f32) {
        allreduce_dma_f32(x, n, a, mi, seq, s, aux, zc_max);
        return;
    }
    pdl_launch(ar_to16_kernel, blocks, kThreads, 0, s, (const float4*) x, n4, own);
    if (nm <= std::min(8, zc_max) && aux != nullptr && aux->s2 != nullptr) {
        // in kArPieces pieces, each cut in nm slices: the copies out on s2 (the D2H engine) beside the sums' and the
        // gather's reads on s (the SMs, H2D) - piece p + 1 goes out while piece p is summed; ar_rs16's flags, a
        // block's slot a piece.  (The first flags wait for every member's partial of the piece; s's last gather waits
        // for this member's own copies too, so c.y is free again past it.)
        const int P4 = cdiv(n4, kArPieces);
        auto piece = [&](int p, int& p0, int& p1, int& q0, int& q1) {
            p0 = std::min(n4, p * P4), p1 = std::min(n4, p0 + P4);
            const int cqp = cdiv(std::max(1, p1 - p0), nm);
            q0 = std::min(p1, p0 + mi * cqp), q1 = std::min(p1, q0 + cqp);
        };
        auto rfp = [&](int p) { return a.bflags + ((size_t) slot * kArBlocks + p) * 8; };
        auto sfp = [&](int p) { return a.bflags + (((size_t) nm * a.slots + slot) * kArBlocks + p) * 8; };
        cudaEventRecord(aux->ev[0], s);
        cudaStreamWaitEvent(aux->s2, aux->ev[0], 0);
        for (int p = 0; p < kArPieces; ++p) {
            int p0, p1, q0, q1;
            piece(p, p0, p1, q0, q1);
            if (q0 > p0) cudaMemcpyAsync(hrow(mi) + p0, own + p0, (size_t) (q0 - p0) * 8, cudaMemcpyDefault, aux->s2);
            if (p1 > q1) cudaMemcpyAsync(hrow(mi) + q1, own + q1, (size_t) (p1 - q1) * 8, cudaMemcpyDefault, aux->s2);
            pdl_launch(set_flag_kernel, 1, 1, 0, aux->s2, rfp(p) + (size_t) mi * fs, seq);
        }
        for (int p = 0; p < kArPieces; ++p) {
            int p0, p1, q0, q1;
            piece(p, p0, p1, q0, q1);
            pdl_launch(wait_flags_kernel, 1, 32, 0, s, rfp(p), nm, fs, seq);
            if (q1 > q0)
                pdl_launch(ar_sum16_zc_kernel, std::max(1, std::min(ar_zc_blocks(), cdiv(q1 - q0, kThreads))), kThreads, 0, s, (float4*) x, own, hrow(0), a.slots * a.stride / 2, nm, mi, q0, q1);
            cudaEventRecord(aux->ev[1 + p], s);
        }
        for (int p = 0; p < kArPieces; ++p) {
            int p0, p1, q0, q1;
            piece(p, p0, p1, q0, q1);
            cudaStreamWaitEvent(aux->s2, aux->ev[1 + p], 0);
            if (q1 > q0) cudaMemcpyAsync(hsum + q0, own + q0, (size_t) (q1 - q0) * 8, cudaMemcpyDefault, aux->s2);
            pdl_launch(set_flag_kernel, 1, 1, 0, aux->s2, sfp(p) + (size_t) mi * fs, seq);
        }
        for (int p = 0; p < kArPieces; ++p) {
            int p0, p1, q0, q1;
            piece(p, p0, p1, q0, q1);
            pdl_launch(wait_flags_kernel, 1, 32, 0, s, sfp(p), nm, fs, seq);
            if (p1 > p0)
                pdl_launch(ar_from16_zc_kernel, std::max(1, std::min(ar_zc_blocks(), cdiv(p1 - p0, kThreads))), kThreads, 0, s, (float4*) x, hsum, p1, q0, q1, p0);
        }
        return;
    }
    if (c0 > 0) cudaMemcpyAsync(hrow(mi), own, (size_t) c0 * 8, cudaMemcpyDefault, s);   // (the others' slices)
    if (c1 < n4) cudaMemcpyAsync(hrow(mi) + c1, own + c1, (size_t) (n4 - c1) * 8, cudaMemcpyDefault, s);
    pdl_launch(set_flag_kernel, 1, 1, 0, s, rf + (size_t) mi * fs, seq);
    pdl_launch(wait_flags_kernel, 1, 32, 0, s, rf, nm, fs, seq);
    if (nm <= std::min(8, zc_max)) {
        const int nb = std::max(1, std::min(ar_zc_blocks(), cdiv(c1 - c0, kThreads)));
        if (c1 > c0) {
            pdl_launch(ar_sum16_zc_kernel, nb, kThreads, 0, s, (float4*) x, own, hrow(0), a.slots * a.stride / 2, nm, mi, c0, c1);
            cudaMemcpyAsync(hsum + c0, own + c0, (size_t) (c1 - c0) * 8, cudaMemcpyDefault, s);
        }
        pdl_launch(set_flag_kernel, 1, 1, 0, s, sf + (size_t) mi * fs, seq);
        pdl_launch(wait_flags_kernel, 1, 32, 0, s, sf, nm, fs, seq);
        pdl_launch(ar_from16_zc_kernel, std::min(blocks, ar_zc_blocks()), kThreads, 0, s, (float4*) x, hsum, n4, c0, c1, 0);
        return;
    }
    if (c1 > c0) {
        for (int m = 0; m < nm; ++m)
            if (m != mi)
                cudaMemcpyAsync(peers + (size_t) m * cq, hrow(m) + c0, (size_t) (c1 - c0) * 8, cudaMemcpyDefault, s);
        pdl_launch(ar_sum16_kernel, std::max(1, std::min(1024, cdiv(c1 - c0, kThreads))), kThreads, 0, s, (float4*) x, own, peers, (size_t) cq, nm, mi, c0, c1);
        cudaMemcpyAsync(hsum + c0, own + c0, (size_t) (c1 - c0) * 8, cudaMemcpyDefault, s);
    }
    pdl_launch(set_flag_kernel, 1, 1, 0, s, sf + (size_t) mi * fs, seq);
    pdl_launch(wait_flags_kernel, 1, 32, 0, s, sf, nm, fs, seq);
    if (c0 > 0) cudaMemcpyAsync(own, hsum, (size_t) c0 * 8, cudaMemcpyDefault, s);
    if (c1 < n4) cudaMemcpyAsync(own + c1, hsum + c1, (size_t) (n4 - c1) * 8, cudaMemcpyDefault, s);
    pdl_launch(ar_from16_kernel, blocks, kThreads, 0, s, (float4*) x, own, n4, c0, c1);
}

// ---------------------------------------------------------------- the host-summed all-reduce
int ar_host_pieces() {
    static const int n = [] {
        const char* e = std::getenv("DS4_AR_HOST_PIECES");
        return std::max(1, std::min(kArBlocks, e != nullptr ? std::atoi(e) : 16));
    }();
    return n;
}
static int ar_host_pieces_for(int n) {
    // Target >= 4 MB FP16 (2M elements) per piece so small attention slabs avoid excessive sync barriers.
    const int max_p = ar_host_pieces();
    return std::max(1, std::min(max_p, (n + (2 << 20) - 1) / (2 << 20)));
}
static int ar_host_p4(int n4, int NP, int row_elems) {
    if (row_elems > 0 && (row_elems & 3) == 0 && (n4 % (row_elems / 4)) == 0) {
        const int r4 = row_elems / 4;
        const int rows = n4 / r4;
        const int pr = std::max(1, (rows + NP - 1) / NP);
        return pr * r4;
    }
    return ((n4 + NP - 1) / NP + 1) & ~1;
}
namespace {
int cuda_numa_node(int dev) {   // (-1: unknown)
    char bus[32] = {};
    if (cudaDeviceGetPCIBusId(bus, sizeof bus, dev) != cudaSuccess) return -1;
    std::string id(bus);
    for (char& c : id) c = (char) std::tolower((unsigned char) c);
    std::FILE* f = std::fopen(("/sys/bus/pci/devices/" + id + "/numa_node").c_str(), "r");
    if (f == nullptr) return -1;
    int node = -1;
    if (std::fscanf(f, "%d", &node) != 1) node = -1;
    std::fclose(f);
    return node;
}
// pinned host memory on NUMA node `node` (-1: anywhere; preferred, as os::anon_alloc: a full node lends the rest from
// the others, #507), mapped for every device (Windows: anywhere)
void* numa_pinned(size_t bytes, int node) {
#if defined(_WIN32)
    (void) node;
    void* p = nullptr;
    if (cudaHostAlloc(&p, bytes, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) return nullptr;
    std::memset(p, 0, bytes);
    return p;
#else
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return nullptr;
#if defined(MADV_HUGEPAGE)
    madvise(p, bytes, MADV_HUGEPAGE);
#endif
    if (node >= 0) {
        unsigned long mask[4] = {0, 0, 0, 0};
        mask[node / 64] = 1ul << (node % 64);
        syscall(SYS_mbind, p, bytes, 1 /* MPOL_PREFERRED */, mask, 256, 0);
    }
    std::memset(p, 0, bytes);
    if (cudaHostRegister(p, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess) {
        munmap(p, bytes);
        return nullptr;
    }
    return p;
#endif
}
void numa_free(void* p, size_t bytes) {
#if defined(_WIN32)
    (void) bytes;
    cudaFreeHost(p);
#else
    cudaHostUnregister(p);
    munmap(p, bytes);
#endif
}
}  // namespace

struct HostReducer::Impl {
    ArGroup a;
    size_t max_n = 0, bytes = 0;
    std::vector<uint16_t*> rows;   // [member]: slots x max_n
    uint16_t* sums = nullptr;      // slots x max_n
    std::unique_ptr<Pool> pool;
    std::mutex mu;
    std::condition_variable cv;
    std::condition_variable drain_cv;
    struct Job {
        unsigned seq = 0;
        int n = 0;
        int row_elems = 0;
        CpuAdd add;
    };
    std::deque<Job> q;
    bool quit = false;
    bool busy = false;
    HostReducerSync sync;
    std::thread th;
    double t_wait = 0, t_sum = 0, t_cpu_wait = 0;   // (DS4_AR_HOST_STATS: printed at the end)
    long n_sums = 0;
    void finish_job_state(const Job& job) {
        if (job.add.done_seq != nullptr) job.add.done_seq->store(job.add.wait_seq, std::memory_order_release);
        std::lock_guard<std::mutex> lk(mu);
        busy = false;
        if (q.empty()) drain_cv.notify_all();
    }
    void loop() {
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || !q.empty(); });
                if (q.empty()) return;
                job = q.front();
                q.pop_front();
                busy = true;
            }
            const unsigned seq = job.seq;
            const int slot = (int) (seq % (unsigned) a.slots), nm = a.nm, n4 = job.n / 4;
            const int NP = ar_host_pieces_for(job.n), P4 = ar_host_p4(n4, NP, job.row_elems), fs = a.slots * kArBlocks * 8;
            const uint16_t* rp[16];
            for (int m = 0; m < nm && m < 16; ++m) rp[m] = rows[(size_t) m] + (size_t) slot * max_n;
            uint16_t* out = sums + (size_t) slot * max_n;
            bool cpu_waited = false;
            bool stop_now = false;
            for (int p = 0; p < NP; ++p) {
                if (sync.stop.load(std::memory_order_acquire)) {
                    sync.wake_slot_for_abort(a.bflags, nm, a.slots, kArBlocks, slot, p, NP, seq);
                    stop_now = true;
                    break;
                }
                if (sync.run_abort.load(std::memory_order_acquire)) {
                    sync.run_failed.store(true, std::memory_order_release);
                    sync.wake_slot_for_abort(a.bflags, nm, a.slots, kArBlocks, slot, p, NP, seq);
                    break;
                }
                const size_t h0 = (size_t) std::min(n4, p * P4) * 4, h1 = (size_t) std::min(n4, (p + 1) * P4) * 4;
                const unsigned* rf = a.bflags + ((size_t) slot * kArBlocks + p) * 8;
                const auto tw = std::chrono::steady_clock::now();
                const auto mr = sync.wait_member_flags(rf, nm, fs, seq);
                if (mr != HostReducerSync::WaitResult::kOk) {
                    sync.wake_slot_for_abort(a.bflags, nm, a.slots, kArBlocks, slot, p, NP, seq);
                    stop_now = (mr == HostReducerSync::WaitResult::kStopped);
                    break;
                }
                std::atomic_thread_fence(std::memory_order_acquire);
                const auto tc = std::chrono::steady_clock::now();
                t_wait += std::chrono::duration<double, std::milli>(tc - tw).count();
                if (!cpu_waited && job.add.ready_seq != nullptr) {
                    const auto cr = sync.wait_cpu_ready(job.add.ready_seq, job.add.failed_seq, job.add.abort_flag,
                                                        job.add.wait_seq);
                    if (cr != HostReducerSync::WaitResult::kOk) {
                        sync.wake_slot_for_abort(a.bflags, nm, a.slots, kArBlocks, slot, p, NP, seq);
                        stop_now = (cr == HostReducerSync::WaitResult::kStopped);
                        break;
                    }
                    cpu_waited = true;
                }
                const auto ts = std::chrono::steady_clock::now();
                t_cpu_wait += std::chrono::duration<double, std::milli>(ts - tc).count();
                const int T = pool->size();
                const bool has_add = job.add.acc != nullptr && job.add.row_map != nullptr && job.add.dim > 0;
                pool->run(T, [&](int t) {
                    const size_t a0 = h0 + (h1 - h0) * (size_t) t / (size_t) T / 8 * 8,
                                 a1 = t + 1 == T ? h1 : h0 + (h1 - h0) * (size_t) (t + 1) / (size_t) T / 8 * 8;
                    if (a1 > a0) {
                        if (has_add) ar_host_sum_add(rp, nm, out, a0, a1, job.add.acc, job.add.row_map, job.add.dim);
                        else ar_host_sum(rp, nm, out, a0, a1);
                    }
                });
                if (sync.aborted()) {
                    sync.wake_slot_for_abort(a.bflags, nm, a.slots, kArBlocks, slot, p, NP, seq);
                    stop_now = sync.stop.load(std::memory_order_acquire);
                    break;
                }
                std::atomic_thread_fence(std::memory_order_seq_cst);
                ds4_flag_store_release(a.bflags + (((size_t) nm * a.slots + slot) * kArBlocks + p) * 8, seq);
                t_sum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count();
                ++n_sums;
            }
            if (sync.aborted()) sync.wake_all_registered(a.bflags, nm, a.slots, kArBlocks);
            finish_job_state(job);
            if (stop_now) return;
        }
    }
};
HostReducer::HostReducer(const ArGroup& a, const std::vector<int>& devs, size_t max_n, int threads) : p_(new Impl) {
    p_->a = a;
    p_->max_n = (max_n + 63) / 64 * 64;
    p_->bytes = (size_t) a.slots * p_->max_n * 2;
    std::vector<int> nodes;
    for (int dv : devs) nodes.push_back(cuda_numa_node(dv));
    int sum_node = -1, best = 0;
    for (int nd : nodes) {
        const int c = (int) std::count(nodes.begin(), nodes.end(), nd);
        if (nd >= 0 && c > best) best = c, sum_node = nd;
    }
    for (size_t m = 0; m < devs.size(); ++m) p_->rows.push_back((uint16_t*) numa_pinned(p_->bytes, nodes[m]));
    p_->sums = (uint16_t*) numa_pinned(p_->bytes, sum_node);
    std::vector<int> cpus;
    const char* pe = std::getenv("DS4_AR_HOST_PIN");
    const bool pin_on = pe != nullptr && std::atoi(pe) != 0;
#if !defined(_WIN32)
    if (pin_on && sum_node >= 0) {
        cpu_set_t allowed;
        const bool have_mask = sched_getaffinity(0, sizeof allowed, &allowed) == 0;
        std::vector<int> uniq_nodes;
        if (devs.size() <= 4) {
            uniq_nodes.push_back(sum_node);
        } else {
            for (int nd : nodes)
                if (nd >= 0 && std::find(uniq_nodes.begin(), uniq_nodes.end(), nd) == uniq_nodes.end())
                    uniq_nodes.push_back(nd);
        }
        const int half_cpus = std::max(1, (int) std::thread::hardware_concurrency() / 2);
        for (int nd : uniq_nodes) {
            std::FILE* f = std::fopen(("/sys/devices/system/node/node" + std::to_string(nd) + "/cpulist").c_str(), "r");
            if (f == nullptr) continue;
            char buf[512] = {};
            if (std::fgets(buf, sizeof buf, f) != nullptr) {
                const char* s = buf;
                while (*s) {
                    while (*s == ' ' || *s == ',' || *s == '\n' || *s == '\r') ++s;
                    if (!*s) break;
                    char* e = nullptr;
                    long a = std::strtol(s, &e, 10);
                    long b = a;
                    if (e && *e == '-') b = std::strtol(e + 1, &e, 10);
                    for (long c = a; c <= b; ++c)
                        if (c >= 0 && c < half_cpus && (!have_mask || (c < CPU_SETSIZE && CPU_ISSET((int) c, &allowed))))
                            cpus.push_back((int) c);
                    s = e ? e : s + 1;
                }
            }
            std::fclose(f);
        }
    }
    if (cpus.empty() && pin_on) {
        cpu_set_t allowed;
        const bool have_mask = sched_getaffinity(0, sizeof allowed, &allowed) == 0;
        const int half_cpus = std::max(1, (int) std::thread::hardware_concurrency() / 2);
        for (int c = 0; c < half_cpus; ++c)
            if (!have_mask || (c < CPU_SETSIZE && CPU_ISSET(c, &allowed))) cpus.push_back(c);
    }
#else
    if (cpus.empty() && pin_on)
        for (int c = 0; c < (int) std::thread::hardware_concurrency() / 2; ++c) cpus.push_back(c);
#endif
    const int n_th = cpus.empty() ? threads : std::min(threads, (int) cpus.size());
    p_->pool = std::make_unique<Pool>(std::max(0, n_th - 1), cpus, 2000);
    p_->th = std::thread([this] { p_->loop(); });
}
bool HostReducer::ok() const {
    if (p_->sums == nullptr) return false;
    for (uint16_t* r : p_->rows)
        if (r == nullptr) return false;
    return true;
}
uint16_t* HostReducer::row(int m, int slot) const { return p_->rows[(size_t) m] + (size_t) slot * p_->max_n; }
uint16_t* HostReducer::sum(int slot) const { return p_->sums + (size_t) slot * p_->max_n; }
HostReducer::~HostReducer() {
    p_->sync.stop.store(true, std::memory_order_release);
    p_->sync.abort_and_wake(p_->a.bflags, p_->a.nm, p_->a.slots, kArBlocks);
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        p_->quit = true;
    }
    p_->cv.notify_all();
    if (p_->th.joinable()) p_->th.join();
    if (std::getenv("DS4_AR_HOST_STATS") != nullptr)
        std::fprintf(stderr, "host all-reduce: %ld pieces summed, waiting %.1f ms, cpu_wait %.1f ms, summing %.1f ms\n",
                     p_->n_sums, p_->t_wait, p_->t_cpu_wait, p_->t_sum);
    for (uint16_t* r : p_->rows)
        if (r != nullptr) numa_free(r, p_->bytes);
    if (p_->sums != nullptr) numa_free(p_->sums, p_->bytes);
    delete p_;
}
bool HostReducer::register_wait(unsigned seq) {
    const int slot = p_->a.slots > 0 ? (int) (seq % (unsigned) p_->a.slots) : 0;
    return p_->sync.register_wait(slot, seq);
}
void HostReducer::abort_run() {
    p_->sync.abort_and_wake(p_->a.bflags, p_->a.nm, p_->a.slots, kArBlocks);
    p_->cv.notify_all();
}
void HostReducer::wake_aborted() {
    if (p_->sync.aborted()) p_->sync.wake_all_registered(p_->a.bflags, p_->a.nm, p_->a.slots, kArBlocks);
}
void HostReducer::reset_run() { p_->sync.reset_run(); }
void HostReducer::drain() {
    std::unique_lock<std::mutex> lk(p_->mu);
    p_->drain_cv.wait(lk, [&] { return p_->q.empty() && !p_->busy; });
}
bool HostReducer::failed() const { return p_->sync.failed(); }
void HostReducer::submit(unsigned seq, int n, const CpuAdd* add, int row_elems) {
    {
        std::lock_guard<std::mutex> lk(p_->mu);
        if (p_->sync.aborted()) {
            if (add != nullptr && add->done_seq != nullptr)
                add->done_seq->store(add->wait_seq, std::memory_order_release);
            const int slot = p_->a.slots > 0 ? (int) (seq % (unsigned) p_->a.slots) : 0;
            p_->sync.wake_slot_for_abort(p_->a.bflags, p_->a.nm, p_->a.slots, kArBlocks, slot, 0, kArBlocks, seq);
            p_->sync.wake_all_registered(p_->a.bflags, p_->a.nm, p_->a.slots, kArBlocks);
            return;
        }
        Impl::Job j;
        j.seq = seq;
        j.n = n;
        j.row_elems = row_elems;
        if (add != nullptr) j.add = *add;
        p_->q.push_back(j);
    }
    p_->cv.notify_one();
}

#if !defined(MAYA_USE_HIP)
namespace {
// cuStreamWaitValue32 / cuStreamWriteValue32 from the driver (no link to libcuda): SM-free stream waits/signals
using WaitValue32 = CUresult (*)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);
using WriteValue32 = CUresult (*)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);
WaitValue32 stream_wait_fn() {
    static const bool off = std::getenv("DS4_DMA_SYNC") != nullptr && std::atoi(std::getenv("DS4_DMA_SYNC")) == 0;
    if (off) return nullptr;
    static const WaitValue32 f = []() -> WaitValue32 {
#if CUDART_VERSION >= 12050
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuStreamWaitValue32", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess)
            fp = nullptr;
        return (WaitValue32) fp;
#else
        return nullptr;
#endif
    }();
    return f;
}
WriteValue32 stream_write_fn() {
    static const bool off = std::getenv("DS4_DMA_SYNC") != nullptr && std::atoi(std::getenv("DS4_DMA_SYNC")) == 0;
    if (off) return nullptr;
    static const WriteValue32 f = []() -> WriteValue32 {
#if CUDART_VERSION >= 12050
        void* fp = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuStreamWriteValue32", &fp, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess)
            fp = nullptr;
        return (WriteValue32) fp;
#else
        return nullptr;
#endif
    }();
    return f;
}
WriteValue32 ar_write_fn() {
    static const bool off = std::getenv("DS4_AR_WRITE_DMA") != nullptr && std::atoi(std::getenv("DS4_AR_WRITE_DMA")) == 0;
    if (off) return nullptr;
    return stream_write_fn();
}
WaitValue32 ar_wait_fn(int nm, bool use_hc) {
    static const int mode = [] {
        const char* e = std::getenv("DS4_AR_BACK_DMA");
        return e != nullptr ? std::atoi(e) : -1;
    }();
    if (mode == 0) return nullptr;
    if ((mode == -1 || mode == 1) && !use_hc && nm < 4) return nullptr;
    return stream_wait_fn();
}
}  // namespace
#endif

void wait_flags_dma(const unsigned* flags, int n, int stride, unsigned seq, cudaStream_t s) {
    if (n <= 0) return;
#if !defined(MAYA_USE_HIP)
    if (const WaitValue32 wait = stream_wait_fn()) {
        for (int i = 0; i < n; ++i) {
            const unsigned* fp = flags + (size_t) i * stride;
            if (wait((CUstream) s, (CUdeviceptr) fp, seq, CU_STREAM_WAIT_VALUE_GEQ) != CUDA_SUCCESS) {
                wait_flags(fp, n - i, stride, seq, s);
                return;
            }
        }
        return;
    }
#endif
    wait_flags(flags, n, stride, seq, s);
}
void set_flag_dma(unsigned* flag, unsigned v, cudaStream_t s) {
#if !defined(MAYA_USE_HIP)
    if (const WriteValue32 wr = stream_write_fn()) {
        if (wr((CUstream) s, (CUdeviceptr) flag, v, CU_STREAM_WRITE_VALUE_DEFAULT) == CUDA_SUCCESS) {
            win_submit(s);
            return;
        }
    }
#endif
    set_flag(flag, v, s);
}
void xfer_get_dma(const Xfer& x, const unsigned* flag, unsigned seq, cudaStream_t s) {
#if !defined(MAYA_USE_HIP)
    if (const WaitValue32 wait = stream_wait_fn()) {
        if (wait((CUstream) s, (CUdeviceptr) flag, seq, CU_STREAM_WAIT_VALUE_GEQ) == CUDA_SUCCESS) {
            for (int i = 0; i < x.n; ++i)
                if (x.bytes[i] > 0) cudaMemcpyAsync(x.dst[i], x.src[i], x.bytes[i], cudaMemcpyHostToDevice, s);
            return;
        }
    }
#endif
    xfer_get(x, flag, seq, s);
}

// a chunk's sum read back (DS4_AR_BACK_DMA=1, where the driver has stream waits): the stream itself waits for each
// piece's flag and the piece is DMA'd into this member's own FP16 rows (out by then: the host sums a piece only once
// every member's is in), then converted - where the zero-copy kernel read it at half the link's speed beside the expert
// ring's copies (76 MB: 20.5 ms against 11.5, an RTX 5060 Ti on PCIe 3.0 x8) and spun on the flag on the GPU
void allreduce_host(float* x, int n, const ArGroup& a, const HostReducer& hr, int mi, unsigned seq, void* scratch,
                    cudaStream_t s, const ArAux& aux, const ArHcFused* hc, bool* hc_done,
                    cudaStream_t d2h_src_s, int ev_slot, bool input_is_f16) {
    if (hc_done != nullptr) *hc_done = false;
    const bool use_hc = hc != nullptr && hc->h != nullptr && hc->post != nullptr && hc->comb != nullptr &&
                        hc->dim > 0 && hc->dim <= 8192 && (hc->dim & 3) == 0 && (n % hc->dim) == 0;
    const int row_elems = use_hc ? hc->dim : 0;
    const int slot = (int) (seq % (unsigned) a.slots), nm = a.nm, n4 = n / 4, NP = ar_host_pieces_for(n),
              P4 = ar_host_p4(n4, NP, row_elems);
    const int fs = a.slots * kArBlocks * 8;
    const int r4 = use_hc ? (hc->dim / 4) : 1;
    uint2* own = (uint2*) scratch;
    uint2* hrow = (uint2*) hr.row(mi, slot);
    const uint2* hsum = (const uint2*) hr.sum(slot);
    cudaStream_t to16_s = (d2h_src_s != nullptr) ? d2h_src_s : s;
    const int ev_base = (ev_slot & 3) * 2;
    cudaEvent_t ev0 = aux.ev[ev_base];
    cudaEvent_t ev1 = aux.ev[ev_base + 1];
    auto signal_flag = [&](cudaStream_t st, unsigned* flag_ptr) {
#if !defined(MAYA_USE_HIP)
        if (const WriteValue32 wr = ar_write_fn()) {
            if (wr((CUstream) st, (CUdeviceptr) flag_ptr, seq, CU_STREAM_WRITE_VALUE_DEFAULT) == CUDA_SUCCESS) return;
        }
#endif
        pdl_launch(set_flag_kernel, 1, 1, 0, st, flag_ptr, seq);
    };
    // Pipeline piece 0 conversion with remaining pieces so D2H starts immediately on aux.s2.
    // When input_is_f16 == true, `own` already holds the FP16 partial written directly by cuBLAS (skip ar_to16!).
    const int p0_end = std::min(n4, P4);
    if (input_is_f16) {
        cudaEventRecord(ev0, to16_s);
        cudaStreamWaitEvent(aux.s2, ev0, 0);
        for (int p = 0; p < NP; ++p) {
            const int p0 = std::min(n4, p * P4), p1 = std::min(n4, p0 + P4);
            if (p1 > p0) cudaMemcpyAsync(hrow + p0, own + p0, (size_t) (p1 - p0) * 8, cudaMemcpyDefault, aux.s2);
            signal_flag(aux.s2, a.bflags + ((size_t) slot * kArBlocks + p) * 8 + (size_t) mi * fs);
        }
    } else if (NP > 1 && p0_end > 0 && p0_end < n4 && ev1 != nullptr) {
        pdl_launch(ar_to16_kernel, std::max(1, std::min(1024, cdiv(p0_end, kThreads))), kThreads, 0, to16_s,
                   (const float4*) x, p0_end, own);
        cudaEventRecord(ev0, to16_s);
        pdl_launch(ar_to16_kernel, std::max(1, std::min(1024, cdiv(n4 - p0_end, kThreads))), kThreads, 0, to16_s,
                   (const float4*) x + p0_end, n4 - p0_end, own + p0_end);
        cudaEventRecord(ev1, to16_s);
        cudaStreamWaitEvent(aux.s2, ev0, 0);
        cudaMemcpyAsync(hrow, own, (size_t) p0_end * 8, cudaMemcpyDefault, aux.s2);
        signal_flag(aux.s2, a.bflags + ((size_t) slot * kArBlocks + 0) * 8 + (size_t) mi * fs);
        cudaStreamWaitEvent(aux.s2, ev1, 0);
        for (int p = 1; p < NP; ++p) {
            const int p0 = std::min(n4, p * P4), p1 = std::min(n4, p0 + P4);
            if (p1 > p0) cudaMemcpyAsync(hrow + p0, own + p0, (size_t) (p1 - p0) * 8, cudaMemcpyDefault, aux.s2);
            signal_flag(aux.s2, a.bflags + ((size_t) slot * kArBlocks + p) * 8 + (size_t) mi * fs);
        }
    } else {
        pdl_launch(ar_to16_kernel, std::max(1, std::min(1024, cdiv(n4, kThreads))), kThreads, 0, to16_s, (const float4*) x, n4, own);
        cudaEventRecord(ev0, to16_s);
        cudaStreamWaitEvent(aux.s2, ev0, 0);
        for (int p = 0; p < NP; ++p) {
            const int p0 = std::min(n4, p * P4), p1 = std::min(n4, p0 + P4);
            if (p1 > p0) cudaMemcpyAsync(hrow + p0, own + p0, (size_t) (p1 - p0) * 8, cudaMemcpyDefault, aux.s2);
            signal_flag(aux.s2, a.bflags + ((size_t) slot * kArBlocks + p) * 8 + (size_t) mi * fs);
        }
    }
    auto launch_hc = [&](const void* y16, int p0, int p1) {
        const int t0 = p0 / r4, nt = (p1 - p0) / r4;
        if (nt <= 0) return;
        const bool pn = hc->next_x != nullptr && hc->next_pre != nullptr;
        const bool vec8 = nt > 16 && hc->dim <= 8192 && (hc->dim & 7) == 0 && (((uintptr_t) y16 & 15u) == 0u) &&
                          (((uintptr_t) hc->h & 31u) == 0u) &&
                          (!pn || ((((uintptr_t) hc->next_x | (uintptr_t) hc->next_w) & 31u) == 0u &&
                                   (hc->next_x16 == nullptr || ((uintptr_t) hc->next_x16 & 15u) == 0u)));
        if (pn) {
            if (vec8)
                pdl_launch(hc_post_inplace4_inv_vec8_kernel<true, true>, nt, 256, 0, s, y16,
                           hc->h + (size_t) t0 * 4 * hc->dim, hc->post + (size_t) t0 * 8, hc->comb + (size_t) t0 * 64,
                           hc->dim, hc->h_inv != nullptr ? hc->h_inv + t0 : nullptr, hc->eps,
                           hc->next_pre + (size_t) t0 * 8, hc->next_w,
                           hc->next_x + (size_t) t0 * hc->dim,
                           hc->next_x16 != nullptr ? hc->next_x16 + (size_t) t0 * hc->dim : nullptr);
            else
                pdl_launch(hc_post_inplace4_inv_kernel<true, true>, nt, 1024, 0, s, y16,
                           hc->h + (size_t) t0 * 4 * hc->dim, hc->post + (size_t) t0 * 8, hc->comb + (size_t) t0 * 64,
                           hc->dim, hc->h_inv != nullptr ? hc->h_inv + t0 : nullptr, hc->eps,
                           hc->next_pre + (size_t) t0 * 8, hc->next_w,
                           hc->next_x + (size_t) t0 * hc->dim,
                           hc->next_x16 != nullptr ? hc->next_x16 + (size_t) t0 * hc->dim : nullptr);
        } else {
            if (vec8)
                pdl_launch(hc_post_inplace4_inv_vec8_kernel<false, true>, nt, 256, 0, s, y16,
                           hc->h + (size_t) t0 * 4 * hc->dim, hc->post + (size_t) t0 * 8, hc->comb + (size_t) t0 * 64,
                           hc->dim, hc->h_inv != nullptr ? hc->h_inv + t0 : nullptr, hc->eps,
                           (const float*) nullptr, (const float*) nullptr, (float*) nullptr, (uint16_t*) nullptr);
            else
                pdl_launch(hc_post_inplace4_inv_kernel<false, true>, nt, 1024, 0, s, y16,
                           hc->h + (size_t) t0 * 4 * hc->dim, hc->post + (size_t) t0 * 8, hc->comb + (size_t) t0 * 64,
                           hc->dim, hc->h_inv != nullptr ? hc->h_inv + t0 : nullptr, hc->eps,
                           (const float*) nullptr, (const float*) nullptr, (float*) nullptr, (uint16_t*) nullptr);
        }
    };
    if (use_hc && hc_done != nullptr) *hc_done = true;
#if !defined(MAYA_USE_HIP)
    if (const WaitValue32 wait = ar_wait_fn(nm, use_hc)) {
        bool ok = true;
        int dma_end = 0;
        for (int p = 0; p < NP && ok; ++p) {
            const int p0 = std::min(n4, p * P4), p1 = std::min(n4, p0 + P4);
            const unsigned* f = a.bflags + (((size_t) nm * a.slots + slot) * kArBlocks + p) * 8;
            ok = wait((CUstream) s, (CUdeviceptr) f, seq, CU_STREAM_WAIT_VALUE_GEQ) == CUDA_SUCCESS;
            if (ok && p1 > p0) {
                cudaMemcpyAsync(own + p0, hsum + p0, (size_t) (p1 - p0) * 8, cudaMemcpyHostToDevice, s);
                dma_end = p1;
                if (!use_hc)
                    pdl_launch(ar_from16_kernel, std::max(1, std::min(1024, cdiv(p1 - p0, kThreads))), kThreads, 0, s,
                               (float4*) x + p0, (const uint2*) own + p0, p1 - p0, 0, 0);
            }
            if (!ok) {   // (the driver refused the wait: this piece on, as the kernels read them)
                if (use_hc && dma_end > 0) launch_hc(own, 0, dma_end);
                for (int q = p; q < NP; ++q) {
                    const int q0 = std::min(n4, q * P4), q1 = std::min(n4, q0 + P4);
                    pdl_launch(wait_flags_kernel, 1, 32, 0, s, a.bflags + (((size_t) nm * a.slots + slot) * kArBlocks + q) * 8, 1, 0, seq);
                    if (q1 > q0) {
                        if (use_hc) launch_hc(hsum + q0, q0, q1);
                        else pdl_launch(ar_from16_zc_kernel, std::max(1, std::min(ar_zc_blocks(), cdiv(q1 - q0, kThreads))), kThreads, 0, s, (float4*) x, hsum, q1, q1, q1, q0);
                    }
                }
                return;
            }
        }
        // Single fused hc_post_inplace4 launch over all H2D-received tokens (0 SM bubbles between PCIe H2D pieces!).
        if (use_hc && dma_end > 0) launch_hc(own, 0, dma_end);
        return;
    }
#endif
    for (int p = 0; p < NP; ++p) {
        const int p0 = std::min(n4, p * P4), p1 = std::min(n4, p0 + P4);
        pdl_launch(wait_flags_kernel, 1, 32, 0, s, a.bflags + (((size_t) nm * a.slots + slot) * kArBlocks + p) * 8, 1, 0, seq);
        if (p1 > p0) {
            if (use_hc) launch_hc(hsum + p0, p0, p1);
            else pdl_launch(ar_from16_zc_kernel, std::max(1, std::min(ar_zc_blocks(), cdiv(p1 - p0, kThreads))), kThreads, 0, s, (float4*) x, hsum, p1, p1, p1, p0);
        }
    }
}

}  // namespace maya::ds4

