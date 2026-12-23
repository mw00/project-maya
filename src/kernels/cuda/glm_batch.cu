// src/kernels/cuda/glm_batch.cu - see include/maya/kernels/glm_batch.hpp.
//
// Every kernel here is the batched twin of a one-token kernel in glm_fast.cu with the same per-token arithmetic
// (same operation order where the order is observable), so a prompt read in chunks leaves the state the token path
// would have left up to float rounding - the projections around them (FP16 tensor-core GEMMs instead of q8_1 dot
// products) are where the two paths really differ, as llama.cpp's batched and one-token paths do.
#if defined(MAYA_USE_HIP)
// rocWMMA (the f16q prompt attention) knows gfx11 and gfx12 only: its config.hpp stops a device pass for any other
// architecture (RDNA 2, gfx1030) with a static_assert, so that pass leaves it out and compiles the f16q kernel empty -
// a GPU without WMMA never takes f16q (glm_prefill.cu's mla_attn_path).  The host pass reads it only when the build
// targets WMMA-capable archs (hip_backend.cmake's MAYA_HAS_WMMA) - an RDNA 2-only build skips the include entirely,
// so it links without the rocWMMA headers (ROCm 7 no longer ships them).
#if (!(defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__) && MAYA_HAS_WMMA) || \
    ((defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || \
    defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)))
#define MAYA_ROCWMMA 1
#else
#define MAYA_ROCWMMA 0
#endif
#if MAYA_ROCWMMA
// The HIP bf16/fp8 headers rocWMMA pulls in define the __shfl_*_sync names that the force-included hip_compat macros
// remap; hide the macros while they are read.
#pragma push_macro("__shfl_xor_sync")
#undef __shfl_xor_sync
#pragma push_macro("__shfl_down_sync")
#undef __shfl_down_sync
#pragma push_macro("__shfl_up_sync")
#undef __shfl_up_sync
#pragma push_macro("__shfl_sync")
#undef __shfl_sync
#include <rocwmma/rocwmma.hpp>
#pragma pop_macro("__shfl_xor_sync")
#pragma pop_macro("__shfl_down_sync")
#pragma pop_macro("__shfl_up_sync")
#pragma pop_macro("__shfl_sync")
#endif
#endif
#include "maya/kernels/glm_batch.hpp"
#include "dsa_topk.cuh"
#include "glm_lat8.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if !defined(MAYA_USE_HIP)
#include <mma.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if !defined(MAYA_USE_HIP)
#include "maya/core/glm_ampere_safety.hpp"
#include "glm_prompt_dsa.cuh"   // dsa_indexer below
#endif

namespace maya::kernels::glmb {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
#if defined(MAYA_USE_HIP) && defined(__gfx906__)
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x401f));
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x201f));
    v += __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x101f));
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, false));
    v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, false));
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
#endif
}
__device__ __forceinline__ float warp_max(float v) {
#if defined(MAYA_USE_HIP) && defined(__gfx906__)
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x401f)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x201f)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x101f)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x4e, 0xf, 0xf, false)));
    v = fmaxf(v, __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0xb1, 0xf, 0xf, false)));
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
#endif
}
// block-wide sum; every thread gets the total.  sh: >= 32 floats.  blockDim % 32 == 0.
__device__ __forceinline__ float block_sum(float v, float* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < nw; ++i) t += sh[i];
    return t;
}
// the DSA latent cache is FP16 (uint16_t bits): read / written in F32
__device__ __forceinline__ float lat_f(uint16_t v) { return __half2float(__ushort_as_half(v)); }
__device__ __forceinline__ uint16_t lat_h(float v) { return __half_as_ushort(__float2half(v)); }
// the INT8 latent records as FP16: lat8_rec, lat8_h4, lat8_h8 (glm_lat8.cuh)
__device__ __forceinline__ float dsigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }

std::atomic<int> g_errors{0};
void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "glm_batch %s: %s\n", what, cudaGetErrorString(e));
        g_errors.fetch_add(1, std::memory_order_relaxed);
    }
}
// a shape a kernel cannot take: refused before the launch and counted like a failed launch (B2.2)
void refused(const char* what, int n) {
    std::fprintf(stderr, "glm_batch %s: shape %d unsupported (refused)\n", what, n);
    g_errors.fetch_add(1, std::memory_order_relaxed);
}
unsigned nblk(int64_t n, int b = 256) { return (unsigned) ((n + b - 1) / b); }

// ---------------------------------------------------------------- conversions
__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __uint_as_float((uint32_t) src[i] << 16);
}
__global__ void f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}
__global__ void bf16_to_f16_kernel(const uint16_t* __restrict__ src, __half* __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(__uint_as_float((uint32_t) src[i] << 16));
}
__global__ void embed_rows_kernel(const float* __restrict__ emb, float* __restrict__ R, int T, int E) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) T * 4 * E) return;
    const int64_t t = i / (4 * (int64_t) E);
    const int e = (int) (i % E);
    R[i] = emb[t * E + e];
}

// ---------------------------------------------------------------- mHC
__global__ void __launch_bounds__(256) hc_update_kernel(const float* __restrict__ block_out, float* __restrict__ R,
                                                        const float* __restrict__ post, const float* __restrict__ comb,
                                                        float* __restrict__ ss, int E) {
    const int t = blockIdx.x;
    float* Rt = R + (size_t) t * 4 * E;
    __shared__ float sred[32];
    __shared__ float sp[4], sc[16];
    if (block_out != nullptr) {
        if (threadIdx.x < 4) sp[threadIdx.x] = post[t * 4 + threadIdx.x];
        if (threadIdx.x < 16) sc[threadIdx.x] = comb[t * 16 + threadIdx.x];
    }
    __syncthreads();
    float acc = 0.0f;
    if ((E & 3) == 0) {
        const int E4 = E >> 2;
        float4* Rt4 = reinterpret_cast<float4*>(Rt);
        const float4* bo4 = block_out != nullptr ? reinterpret_cast<const float4*>(block_out + (size_t) t * E) : nullptr;
        for (int e4 = threadIdx.x; e4 < E4; e4 += blockDim.x) {
            float4 r0 = Rt4[e4], r1 = Rt4[E4 + e4], r2 = Rt4[2 * E4 + e4], r3 = Rt4[3 * E4 + e4];
            if (bo4 != nullptr) {
                const float4 b = bo4[e4];
                float4 n[4];
#pragma unroll
                for (int d = 0; d < 4; ++d) {
                    const float p = sp[d], c0 = sc[d * 4 + 0], c1 = sc[d * 4 + 1], c2 = sc[d * 4 + 2], c3 = sc[d * 4 + 3];
                    n[d].x = b.x * p + c0 * r0.x + c1 * r1.x + c2 * r2.x + c3 * r3.x;
                    n[d].y = b.y * p + c0 * r0.y + c1 * r1.y + c2 * r2.y + c3 * r3.y;
                    n[d].z = b.z * p + c0 * r0.z + c1 * r1.z + c2 * r2.z + c3 * r3.z;
                    n[d].w = b.w * p + c0 * r0.w + c1 * r1.w + c2 * r2.w + c3 * r3.w;
                }
                r0 = n[0]; r1 = n[1]; r2 = n[2]; r3 = n[3];
                Rt4[e4] = r0; Rt4[E4 + e4] = r1; Rt4[2 * E4 + e4] = r2; Rt4[3 * E4 + e4] = r3;
            }
            acc += r0.x * r0.x + r0.y * r0.y + r0.z * r0.z + r0.w * r0.w
                 + r1.x * r1.x + r1.y * r1.y + r1.z * r1.z + r1.w * r1.w
                 + r2.x * r2.x + r2.y * r2.y + r2.z * r2.z + r2.w * r2.w
                 + r3.x * r3.x + r3.y * r3.y + r3.z * r3.z + r3.w * r3.w;
        }
    } else {
        for (int e = threadIdx.x; e < E; e += blockDim.x) {
            float r[4] = {Rt[e], Rt[E + e], Rt[2 * E + e], Rt[3 * E + e]};
            if (block_out != nullptr) {
                const float b = block_out[(size_t) t * E + e];
                float n[4];
#pragma unroll
                for (int d = 0; d < 4; ++d) {
                    float v = b * sp[d];
#pragma unroll
                    for (int s = 0; s < 4; ++s) v += sc[d * 4 + s] * r[s];
                    n[d] = v;
                }
#pragma unroll
                for (int d = 0; d < 4; ++d) {
                    r[d] = n[d];
                    Rt[d * E + e] = n[d];
                }
            }
            acc += r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3];
        }
    }
    if (ss == nullptr) return;
    acc = block_sum(acc, sred);
    if (threadIdx.x == 0) ss[t] = acc;
}

__global__ void __launch_bounds__(256, 3) hc_update_mix2_kernel(
    const float* __restrict__ block_out, float* __restrict__ R, const float* __restrict__ post,
    const float* __restrict__ comb, const uint16_t* __restrict__ fn, float* __restrict__ ss, float* __restrict__ mix,
    int T, int E) {
    const int t0 = blockIdx.x * 2;
    const int t1 = t0 + 1;
    const bool has1 = (t1 < T);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int E4 = E >> 2;

    __shared__ float4 sr[2][4][256];   // 32,768 B -> 3 blocks/SM on GA102!
    __shared__ float sp[2][4];
    __shared__ float sc[2][16];
    __shared__ float s_ss[2][8];

    if (block_out != nullptr) {
        if (tid < 4) {
            sp[0][tid] = post[t0 * 4 + tid];
            if (has1) sp[1][tid] = post[t1 * 4 + tid];
        }
        if (tid < 16) {
            sc[0][tid] = comb[t0 * 16 + tid];
            if (has1) sc[1][tid] = comb[t1 * 16 + tid];
        }
    }
    __syncthreads();

    float ss0 = 0.0f, ss1 = 0.0f;
    // Each of the 8 warps owns exactly 3 rows of the 24-row fn matrix -> only 6 accumulators/thread!
    const int m_base = warp * 3;
    float m0_0 = 0.0f, m0_1 = 0.0f, m0_2 = 0.0f;
    float m1_0 = 0.0f, m1_1 = 0.0f, m1_2 = 0.0f;

    float4* Rt0 = reinterpret_cast<float4*>(R + (size_t) t0 * 4 * E);
    float4* Rt1 = has1 ? reinterpret_cast<float4*>(R + (size_t) t1 * 4 * E) : nullptr;
    const float4* bo0 = block_out != nullptr ? reinterpret_cast<const float4*>(block_out + (size_t) t0 * E) : nullptr;
    const float4* bo1 = (block_out != nullptr && has1) ? reinterpret_cast<const float4*>(block_out + (size_t) t1 * E) : nullptr;
    const uint2* fn2 = reinterpret_cast<const uint2*>(fn);
    const size_t fn_row_stride = (size_t) 4 * E4;

    for (int base = 0; base < E4; base += 256) {
        const int e4 = base + tid;
        if (e4 < E4) {
            float4 r0[4] = {Rt0[e4], Rt0[E4 + e4], Rt0[2 * E4 + e4], Rt0[3 * E4 + e4]};
            if (bo0 != nullptr) {
                const float4 b = bo0[e4];
                float4 n[4];
#pragma unroll
                for (int d = 0; d < 4; ++d) {
                    const float p = sp[0][d], c0 = sc[0][d * 4 + 0], c1 = sc[0][d * 4 + 1], c2 = sc[0][d * 4 + 2], c3 = sc[0][d * 4 + 3];
                    n[d].x = b.x * p + c0 * r0[0].x + c1 * r0[1].x + c2 * r0[2].x + c3 * r0[3].x;
                    n[d].y = b.y * p + c0 * r0[0].y + c1 * r0[1].y + c2 * r0[2].y + c3 * r0[3].y;
                    n[d].z = b.z * p + c0 * r0[0].z + c1 * r0[1].z + c2 * r0[2].z + c3 * r0[3].z;
                    n[d].w = b.w * p + c0 * r0[0].w + c1 * r0[1].w + c2 * r0[2].w + c3 * r0[3].w;
                }
#pragma unroll
                for (int d = 0; d < 4; ++d) { r0[d] = n[d]; Rt0[d * E4 + e4] = n[d]; }
            }
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                sr[0][d][tid] = r0[d];
                ss0 += r0[d].x * r0[d].x + r0[d].y * r0[d].y + r0[d].z * r0[d].z + r0[d].w * r0[d].w;
            }
            if (has1) {
                float4 r1[4] = {Rt1[e4], Rt1[E4 + e4], Rt1[2 * E4 + e4], Rt1[3 * E4 + e4]};
                if (bo1 != nullptr) {
                    const float4 b = bo1[e4];
                    float4 n[4];
#pragma unroll
                    for (int d = 0; d < 4; ++d) {
                        const float p = sp[1][d], c0 = sc[1][d * 4 + 0], c1 = sc[1][d * 4 + 1], c2 = sc[1][d * 4 + 2], c3 = sc[1][d * 4 + 3];
                        n[d].x = b.x * p + c0 * r1[0].x + c1 * r1[1].x + c2 * r1[2].x + c3 * r1[3].x;
                        n[d].y = b.y * p + c0 * r1[0].y + c1 * r1[1].y + c2 * r1[2].y + c3 * r1[3].y;
                        n[d].z = b.z * p + c0 * r1[0].z + c1 * r1[1].z + c2 * r1[2].z + c3 * r1[3].z;
                        n[d].w = b.w * p + c0 * r1[0].w + c1 * r1[1].w + c2 * r1[2].w + c3 * r1[3].w;
                    }
#pragma unroll
                    for (int d = 0; d < 4; ++d) { r1[d] = n[d]; Rt1[d * E4 + e4] = n[d]; }
                }
#pragma unroll
                for (int d = 0; d < 4; ++d) {
                    sr[1][d][tid] = r1[d];
                    ss1 += r1[d].x * r1[d].x + r1[d].y * r1[d].y + r1[d].z * r1[d].z + r1[d].w * r1[d].w;
                }
            }
        }
        __syncthreads();

        const int lim = (E4 - base) < 256 ? (E4 - base) : 256;
        for (int s = 0; s < 4; ++s) {
            const uint2* fn_m0 = fn2 + ((size_t) (m_base + 0) * 4 + s) * E4 + base;
            const uint2* fn_m1 = fn2 + ((size_t) (m_base + 1) * 4 + s) * E4 + base;
            const uint2* fn_m2 = fn2 + ((size_t) (m_base + 2) * 4 + s) * E4 + base;
            for (int i = lane; i < lim; i += 32) {
                const float4 a0 = sr[0][s][i];
                const float4 a1 = has1 ? sr[1][s][i] : make_float4(0.f, 0.f, 0.f, 0.f);
                {
                    const uint2 w2 = fn_m0[i];
                    const float f0 = __uint_as_float(w2.x << 16), f1 = __uint_as_float(w2.x & 0xffff0000u);
                    const float f2 = __uint_as_float(w2.y << 16), f3 = __uint_as_float(w2.y & 0xffff0000u);
                    m0_0 = fmaf(f0, a0.x, fmaf(f1, a0.y, fmaf(f2, a0.z, fmaf(f3, a0.w, m0_0))));
                    if (has1) m1_0 = fmaf(f0, a1.x, fmaf(f1, a1.y, fmaf(f2, a1.z, fmaf(f3, a1.w, m1_0))));
                }
                {
                    const uint2 w2 = fn_m1[i];
                    const float f0 = __uint_as_float(w2.x << 16), f1 = __uint_as_float(w2.x & 0xffff0000u);
                    const float f2 = __uint_as_float(w2.y << 16), f3 = __uint_as_float(w2.y & 0xffff0000u);
                    m0_1 = fmaf(f0, a0.x, fmaf(f1, a0.y, fmaf(f2, a0.z, fmaf(f3, a0.w, m0_1))));
                    if (has1) m1_1 = fmaf(f0, a1.x, fmaf(f1, a1.y, fmaf(f2, a1.z, fmaf(f3, a1.w, m1_1))));
                }
                {
                    const uint2 w2 = fn_m2[i];
                    const float f0 = __uint_as_float(w2.x << 16), f1 = __uint_as_float(w2.x & 0xffff0000u);
                    const float f2 = __uint_as_float(w2.y << 16), f3 = __uint_as_float(w2.y & 0xffff0000u);
                    m0_2 = fmaf(f0, a0.x, fmaf(f1, a0.y, fmaf(f2, a0.z, fmaf(f3, a0.w, m0_2))));
                    if (has1) m1_2 = fmaf(f0, a1.x, fmaf(f1, a1.y, fmaf(f2, a1.z, fmaf(f3, a1.w, m1_2))));
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ss0 += __shfl_down_sync(0xffffffffu, ss0, o);
        m0_0 += __shfl_down_sync(0xffffffffu, m0_0, o);
        m0_1 += __shfl_down_sync(0xffffffffu, m0_1, o);
        m0_2 += __shfl_down_sync(0xffffffffu, m0_2, o);
        if (has1) {
            ss1 += __shfl_down_sync(0xffffffffu, ss1, o);
            m1_0 += __shfl_down_sync(0xffffffffu, m1_0, o);
            m1_1 += __shfl_down_sync(0xffffffffu, m1_1, o);
            m1_2 += __shfl_down_sync(0xffffffffu, m1_2, o);
        }
    }
    if (lane == 0) {
        s_ss[0][warp] = ss0;
        s_ss[1][warp] = ss1;
        mix[(size_t) t0 * 24 + m_base + 0] = m0_0;
        mix[(size_t) t0 * 24 + m_base + 1] = m0_1;
        mix[(size_t) t0 * 24 + m_base + 2] = m0_2;
        if (has1) {
            mix[(size_t) t1 * 24 + m_base + 0] = m1_0;
            mix[(size_t) t1 * 24 + m_base + 1] = m1_1;
            mix[(size_t) t1 * 24 + m_base + 2] = m1_2;
        }
    }
    __syncthreads();
    if (tid == 0) {
        ss[t0] = s_ss[0][0] + s_ss[0][1] + s_ss[0][2] + s_ss[0][3]
               + s_ss[0][4] + s_ss[0][5] + s_ss[0][6] + s_ss[0][7];
    } else if (tid == 1 && has1) {
        ss[t1] = s_ss[1][0] + s_ss[1][1] + s_ss[1][2] + s_ss[1][3]
               + s_ss[1][4] + s_ss[1][5] + s_ss[1][6] + s_ss[1][7];
    }
}


// 4-token 32KB-SMEM warp-split hc_update_mix4_kernel (3 blocks/SM on GA102):
// Halves fn [24 x 16384] BF16 reads and unpacks vs hc_update_mix2_kernel while keeping exact FP32 arithmetic.
__global__ void __launch_bounds__(256, 3) hc_update_mix4_kernel(
    const float* __restrict__ block_out, float* __restrict__ R, const float* __restrict__ post,
    const float* __restrict__ comb, const uint16_t* __restrict__ fn, float* __restrict__ ss, float* __restrict__ mix,
    int T, int E) {
    const int t0 = blockIdx.x * 4;
    const int t1 = t0 + 1, t2 = t0 + 2, t3 = t0 + 3;
    const bool has1 = (t1 < T), has2 = (t2 < T), has3 = (t3 < T);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int half_id = tid >> 7, e_loc = tid & 127;
    const int E4 = E >> 2;

    __shared__ float4 sr[4][4][128];   // 32,768 B -> 3 blocks/SM on GA102!
    __shared__ float sp[4][4];
    __shared__ float sc[4][16];
    __shared__ float s_ss[4][4];

    if (block_out != nullptr) {
        if (tid < 16) {
            const int tk = tid >> 2, d = tid & 3;
            if (t0 + tk < T) sp[tk][d] = post[(t0 + tk) * 4 + d];
        }
        if (tid < 64) {
            const int tk = tid >> 4, idx = tid & 15;
            if (t0 + tk < T) sc[tk][idx] = comb[(t0 + tk) * 16 + idx];
        }
    }
    __syncthreads();

    float ss_a = 0.0f, ss_b = 0.0f;
    const int tk_a = half_id ? 2 : 0;
    const int tk_b = half_id ? 3 : 1;
    const bool has_a = half_id ? has2 : true;
    const bool has_b = half_id ? has3 : has1;
    float4* Rta = has_a ? reinterpret_cast<float4*>(R + (size_t) (t0 + tk_a) * 4 * E) : nullptr;
    float4* Rtb = has_b ? reinterpret_cast<float4*>(R + (size_t) (t0 + tk_b) * 4 * E) : nullptr;
    const float4* boa = (block_out != nullptr && has_a) ? reinterpret_cast<const float4*>(block_out + (size_t) (t0 + tk_a) * E) : nullptr;
    const float4* bob = (block_out != nullptr && has_b) ? reinterpret_cast<const float4*>(block_out + (size_t) (t0 + tk_b) * E) : nullptr;

    const int m_base = warp * 3;
    float m0[3] = {0.f, 0.f, 0.f};
    float m1[3] = {0.f, 0.f, 0.f};
    float m2[3] = {0.f, 0.f, 0.f};
    float m3[3] = {0.f, 0.f, 0.f};
    const uint2* fn2 = reinterpret_cast<const uint2*>(fn);

    for (int base = 0; base < E4; base += 128) {
        const int e4 = base + e_loc;
        if (e4 < E4) {
            if (has_a) {
                float4 r[4] = {Rta[e4], Rta[E4 + e4], Rta[2 * E4 + e4], Rta[3 * E4 + e4]};
                if (boa != nullptr) {
                    const float4 b = boa[e4];
                    float4 n[4];
#pragma unroll
                    for (int d = 0; d < 4; ++d) {
                        const float p = sp[tk_a][d], c0 = sc[tk_a][d * 4 + 0], c1 = sc[tk_a][d * 4 + 1], c2 = sc[tk_a][d * 4 + 2], c3 = sc[tk_a][d * 4 + 3];
                        n[d].x = b.x * p + c0 * r[0].x + c1 * r[1].x + c2 * r[2].x + c3 * r[3].x;
                        n[d].y = b.y * p + c0 * r[0].y + c1 * r[1].y + c2 * r[2].y + c3 * r[3].y;
                        n[d].z = b.z * p + c0 * r[0].z + c1 * r[1].z + c2 * r[2].z + c3 * r[3].z;
                        n[d].w = b.w * p + c0 * r[0].w + c1 * r[1].w + c2 * r[2].w + c3 * r[3].w;
                    }
#pragma unroll
                    for (int d = 0; d < 4; ++d) { r[d] = n[d]; Rta[d * E4 + e4] = n[d]; }
                }
#pragma unroll
                for (int d = 0; d < 4; ++d) {
                    sr[tk_a][d][e_loc] = r[d];
                    ss_a += r[d].x * r[d].x + r[d].y * r[d].y + r[d].z * r[d].z + r[d].w * r[d].w;
                }
            }
            if (has_b) {
                float4 r[4] = {Rtb[e4], Rtb[E4 + e4], Rtb[2 * E4 + e4], Rtb[3 * E4 + e4]};
                if (bob != nullptr) {
                    const float4 b = bob[e4];
                    float4 n[4];
#pragma unroll
                    for (int d = 0; d < 4; ++d) {
                        const float p = sp[tk_b][d], c0 = sc[tk_b][d * 4 + 0], c1 = sc[tk_b][d * 4 + 1], c2 = sc[tk_b][d * 4 + 2], c3 = sc[tk_b][d * 4 + 3];
                        n[d].x = b.x * p + c0 * r[0].x + c1 * r[1].x + c2 * r[2].x + c3 * r[3].x;
                        n[d].y = b.y * p + c0 * r[0].y + c1 * r[1].y + c2 * r[2].y + c3 * r[3].y;
                        n[d].z = b.z * p + c0 * r[0].z + c1 * r[1].z + c2 * r[2].z + c3 * r[3].z;
                        n[d].w = b.w * p + c0 * r[0].w + c1 * r[1].w + c2 * r[2].w + c3 * r[3].w;
                    }
#pragma unroll
                    for (int d = 0; d < 4; ++d) { r[d] = n[d]; Rtb[d * E4 + e4] = n[d]; }
                }
#pragma unroll
                for (int d = 0; d < 4; ++d) {
                    sr[tk_b][d][e_loc] = r[d];
                    ss_b += r[d].x * r[d].x + r[d].y * r[d].y + r[d].z * r[d].z + r[d].w * r[d].w;
                }
            }
        }
        __syncthreads();

        const int lim = (E4 - base) < 128 ? (E4 - base) : 128;
        for (int st = 0; st < 4; ++st) {
            const uint2* fn_m0 = fn2 + ((size_t) (m_base + 0) * 4 + st) * E4 + base;
            const uint2* fn_m1 = fn2 + ((size_t) (m_base + 1) * 4 + st) * E4 + base;
            const uint2* fn_m2 = fn2 + ((size_t) (m_base + 2) * 4 + st) * E4 + base;
            for (int i = lane; i < lim; i += 32) {
                const float4 a0 = sr[0][st][i];
                const float4 a1 = has1 ? sr[1][st][i] : make_float4(0.f, 0.f, 0.f, 0.f);
                const float4 a2 = has2 ? sr[2][st][i] : make_float4(0.f, 0.f, 0.f, 0.f);
                const float4 a3 = has3 ? sr[3][st][i] : make_float4(0.f, 0.f, 0.f, 0.f);
                {
                    const uint2 w2 = fn_m0[i];
                    const float f0 = __uint_as_float(w2.x << 16), f1 = __uint_as_float(w2.x & 0xffff0000u);
                    const float f2 = __uint_as_float(w2.y << 16), f3 = __uint_as_float(w2.y & 0xffff0000u);
                    m0[0] = fmaf(f0, a0.x, fmaf(f1, a0.y, fmaf(f2, a0.z, fmaf(f3, a0.w, m0[0]))));
                    if (has1) m1[0] = fmaf(f0, a1.x, fmaf(f1, a1.y, fmaf(f2, a1.z, fmaf(f3, a1.w, m1[0]))));
                    if (has2) m2[0] = fmaf(f0, a2.x, fmaf(f1, a2.y, fmaf(f2, a2.z, fmaf(f3, a2.w, m2[0]))));
                    if (has3) m3[0] = fmaf(f0, a3.x, fmaf(f1, a3.y, fmaf(f2, a3.z, fmaf(f3, a3.w, m3[0]))));
                }
                {
                    const uint2 w2 = fn_m1[i];
                    const float f0 = __uint_as_float(w2.x << 16), f1 = __uint_as_float(w2.x & 0xffff0000u);
                    const float f2 = __uint_as_float(w2.y << 16), f3 = __uint_as_float(w2.y & 0xffff0000u);
                    m0[1] = fmaf(f0, a0.x, fmaf(f1, a0.y, fmaf(f2, a0.z, fmaf(f3, a0.w, m0[1]))));
                    if (has1) m1[1] = fmaf(f0, a1.x, fmaf(f1, a1.y, fmaf(f2, a1.z, fmaf(f3, a1.w, m1[1]))));
                    if (has2) m2[1] = fmaf(f0, a2.x, fmaf(f1, a2.y, fmaf(f2, a2.z, fmaf(f3, a2.w, m2[1]))));
                    if (has3) m3[1] = fmaf(f0, a3.x, fmaf(f1, a3.y, fmaf(f2, a3.z, fmaf(f3, a3.w, m3[1]))));
                }
                {
                    const uint2 w2 = fn_m2[i];
                    const float f0 = __uint_as_float(w2.x << 16), f1 = __uint_as_float(w2.x & 0xffff0000u);
                    const float f2 = __uint_as_float(w2.y << 16), f3 = __uint_as_float(w2.y & 0xffff0000u);
                    m0[2] = fmaf(f0, a0.x, fmaf(f1, a0.y, fmaf(f2, a0.z, fmaf(f3, a0.w, m0[2]))));
                    if (has1) m1[2] = fmaf(f0, a1.x, fmaf(f1, a1.y, fmaf(f2, a1.z, fmaf(f3, a1.w, m1[2]))));
                    if (has2) m2[2] = fmaf(f0, a2.x, fmaf(f1, a2.y, fmaf(f2, a2.z, fmaf(f3, a2.w, m2[2]))));
                    if (has3) m3[2] = fmaf(f0, a3.x, fmaf(f1, a3.y, fmaf(f2, a3.z, fmaf(f3, a3.w, m3[2]))));
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ss_a += __shfl_down_sync(0xffffffffu, ss_a, o);
        ss_b += __shfl_down_sync(0xffffffffu, ss_b, o);
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            m0[j] += __shfl_down_sync(0xffffffffu, m0[j], o);
            if (has1) m1[j] += __shfl_down_sync(0xffffffffu, m1[j], o);
            if (has2) m2[j] += __shfl_down_sync(0xffffffffu, m2[j], o);
            if (has3) m3[j] += __shfl_down_sync(0xffffffffu, m3[j], o);
        }
    }
    if (lane == 0) {
        const int hw = warp & 3;
        s_ss[tk_a][hw] = ss_a;
        s_ss[tk_b][hw] = ss_b;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            mix[(size_t) t0 * 24 + m_base + j] = m0[j];
            if (has1) mix[(size_t) t1 * 24 + m_base + j] = m1[j];
            if (has2) mix[(size_t) t2 * 24 + m_base + j] = m2[j];
            if (has3) mix[(size_t) t3 * 24 + m_base + j] = m3[j];
        }
    }
    __syncthreads();
    if (tid < 4 && (t0 + tid) < T) {
        ss[t0 + tid] = s_ss[tid][0] + s_ss[tid][1] + s_ss[tid][2] + s_ss[tid][3];
    }
}

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t u) {
    return __uint_as_float(((uint32_t) u) << 16);
}

__global__ void __launch_bounds__(256) hc_fused_kernel(const float* __restrict__ block_out,
                                                       const uint16_t* __restrict__ fn,
                                                       const HcFinishArgs a) {
    constexpr int hc = 4;
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int E = a.n_embd, hc_dim = hc * E;
    float* Rt = const_cast<float*>(a.R) + (size_t) t * hc_dim;
    __shared__ float sp[4], sc[16];
    __shared__ float s_wred[8][25];
    __shared__ float smix[25], s_pre[4], sred[32];

    if (block_out != nullptr) {
        if (tid < 4) sp[tid] = a.post[t * 4 + tid];
        if (tid < 16) sc[tid] = a.comb[t * 16 + tid];
    }
    __syncthreads();

    float ss_acc = 0.0f;
    float mix_acc[24];
#pragma unroll
    for (int m = 0; m < 24; ++m) mix_acc[m] = 0.0f;

    for (int e = tid; e < E; e += 256) {
        float r[4] = {Rt[e], Rt[E + e], Rt[2 * E + e], Rt[3 * E + e]};
        if (block_out != nullptr) {
            const float b = block_out[(size_t) t * E + e];
            float n[4];
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                float v = b * sp[d];
#pragma unroll
                for (int s = 0; s < 4; ++s) v += sc[d * 4 + s] * r[s];
                n[d] = v;
            }
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                r[d] = n[d];
                Rt[d * E + e] = n[d];
            }
        }
        ss_acc += r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3];
#pragma unroll 4
        for (int m = 0; m < 24; ++m) {
            const uint16_t* fm = fn + (size_t) m * hc_dim + e;
            mix_acc[m] += r[0] * bf16_u16_to_f32(fm[0])
                        + r[1] * bf16_u16_to_f32(fm[E])
                        + r[2] * bf16_u16_to_f32(fm[2 * E])
                        + r[3] * bf16_u16_to_f32(fm[3 * E]);
        }
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss_acc += __shfl_xor_sync(0xffffffffu, ss_acc, o);
    if (lane == 0) s_wred[warp][24] = ss_acc;
#pragma unroll
    for (int m = 0; m < 24; ++m) {
        float v = mix_acc[m];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) s_wred[warp][m] = v;
    }
    __syncthreads();

    if (tid < 25) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += s_wred[w][tid];
        smix[tid] = sum;
    }
    __syncthreads();

    const float inv = rsqrtf(smix[24] / (float) hc_dim + a.norm_eps);
    if (warp == 0) {
        if (lane < hc) {
            const float pre_v = dsigmoid(smix[lane] * inv * a.w_scale[0] + a.w_base[lane]) + a.hc_eps;
            s_pre[lane] = pre_v;
            a.pre[t * 4 + lane] = pre_v;
            a.post[t * 4 + lane] = 2.0f * dsigmoid(smix[hc + lane] * inv * a.w_scale[1] + a.w_base[hc + lane]);
        }
        const int l = lane & 15, d = l >> 2, s = l & 3;
        float c = smix[2 * hc + d + hc * s] * inv * a.w_scale[2] + a.w_base[2 * hc + d + hc * s];
        float mx = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
        const float ex = __expf(c - mx);
        float den = ex + __shfl_xor_sync(0xffffffffu, ex, 4);
        den += __shfl_xor_sync(0xffffffffu, den, 8);
        c = ex / den + a.hc_eps;
        {
            float sm = c + __shfl_xor_sync(0xffffffffu, c, 1);
            sm += __shfl_xor_sync(0xffffffffu, sm, 2);
            c = c / (a.hc_eps + sm);
        }
        for (int it = 1; it < a.iters; ++it) {
            float sm = c + __shfl_xor_sync(0xffffffffu, c, 4);
            sm += __shfl_xor_sync(0xffffffffu, sm, 8);
            c = c / (a.hc_eps + sm);
            sm = c + __shfl_xor_sync(0xffffffffu, c, 1);
            sm += __shfl_xor_sync(0xffffffffu, sm, 2);
            c = c / (a.hc_eps + sm);
        }
        if (lane < 16) a.comb[t * 16 + d * hc + s] = c;
    }
    __syncthreads();

    float mixed[16];
    float ss2 = 0.0f;
    const int per = E / 256;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i >= per) break;
        const int e = tid + i * 256;
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < hc; ++s) acc += s_pre[s] * Rt[s * E + e];
        mixed[i] = acc;
        ss2 += acc * acc;
    }
    ss2 = block_sum(ss2, sred);
    const float inv2 = rsqrtf(ss2 / (float) E + a.norm_eps);
    __half* x16 = (__half*) a.x16;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (i >= per) break;
        const int e = tid + i * 256;
        const float xv = mixed[i] * inv2 * a.norm_w[e];
        a.x[(size_t) t * E + e] = xv;
        x16[(size_t) t * E + e] = __float2half(xv);
    }
}

__global__ void __launch_bounds__(256) hc_finish_kernel(const HcFinishArgs a) {
    const int hc = 4;
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int E = a.n_embd, hc_dim = hc * E;
    __shared__ float smix[25], s_pre[4], sred[32];
    if (tid < 24) smix[tid] = a.mix[(size_t) t * 24 + tid];
    if (tid == 24) smix[24] = a.ss[t];
    __syncthreads();
    const float inv = rsqrtf(smix[24] / (float) hc_dim + a.norm_eps);
    if (warp == 0) {
        if (lane < hc) {
            const float pre_v = dsigmoid(smix[lane] * inv * a.w_scale[0] + a.w_base[lane]) + a.hc_eps;
            s_pre[lane] = pre_v;
            a.pre[t * 4 + lane] = pre_v;
            a.post[t * 4 + lane] = 2.0f * dsigmoid(smix[hc + lane] * inv * a.w_scale[1] + a.w_base[hc + lane]);
        }
        const int l = lane & 15, d = l >> 2, s = l & 3;
        float c = smix[2 * hc + d + hc * s] * inv * a.w_scale[2] + a.w_base[2 * hc + d + hc * s];
        float mx = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
        const float ex = __expf(c - mx);
        float den = ex + __shfl_xor_sync(0xffffffffu, ex, 4);
        den += __shfl_xor_sync(0xffffffffu, den, 8);
        c = ex / den + a.hc_eps;
        {
            float sm = c + __shfl_xor_sync(0xffffffffu, c, 1);
            sm += __shfl_xor_sync(0xffffffffu, sm, 2);
            c = c / (a.hc_eps + sm);
        }
        for (int it = 1; it < a.iters; ++it) {
            float sm = c + __shfl_xor_sync(0xffffffffu, c, 4);
            sm += __shfl_xor_sync(0xffffffffu, sm, 8);
            c = c / (a.hc_eps + sm);
            sm = c + __shfl_xor_sync(0xffffffffu, c, 1);
            sm += __shfl_xor_sync(0xffffffffu, sm, 2);
            c = c / (a.hc_eps + sm);
        }
        if (lane < 16) a.comb[t * 16 + d * hc + s] = c;
    }
    __syncthreads();
    const float* Rt = a.R + (size_t) t * hc * E;
    if ((E % 1024) == 0 && E <= 4096) {
        const int E4 = E >> 2;
        const int per4 = E4 >> 8;
        const float4* Rt4 = reinterpret_cast<const float4*>(Rt);
        const float4* nw4 = reinterpret_cast<const float4*>(a.norm_w);
        const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
        float4 mixed4[4];
        float ss2 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i >= per4) break;
            const int e4 = tid + (i << 8);
            const float4 r0 = Rt4[e4], r1 = Rt4[E4 + e4], r2 = Rt4[2 * E4 + e4], r3 = Rt4[3 * E4 + e4];
            float4 m;
            m.x = p0 * r0.x + p1 * r1.x + p2 * r2.x + p3 * r3.x;
            m.y = p0 * r0.y + p1 * r1.y + p2 * r2.y + p3 * r3.y;
            m.z = p0 * r0.z + p1 * r1.z + p2 * r2.z + p3 * r3.z;
            m.w = p0 * r0.w + p1 * r1.w + p2 * r2.w + p3 * r3.w;
            mixed4[i] = m;
            ss2 += m.x * m.x + m.y * m.y + m.z * m.z + m.w * m.w;
        }
        ss2 = block_sum(ss2, sred);
        const float inv2 = rsqrtf(ss2 / (float) E + a.norm_eps);
        float4* x4 = reinterpret_cast<float4*>(a.x + (size_t) t * E);
        uint2* x16_4 = reinterpret_cast<uint2*>((__half*) a.x16 + (size_t) t * E);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i >= per4) break;
            const int e4 = tid + (i << 8);
            const float4 w = nw4[e4];
            const float4 m = mixed4[i];
            const float4 xv = make_float4(m.x * inv2 * w.x, m.y * inv2 * w.y, m.z * inv2 * w.z, m.w * inv2 * w.w);
            x4[e4] = xv;
            __half2 h2[2] = {__floats2half2_rn(xv.x, xv.y), __floats2half2_rn(xv.z, xv.w)};
            x16_4[e4] = *reinterpret_cast<const uint2*>(h2);
        }
    } else {
        float mixed[16];   // E <= 16 * blockDim.x
        float ss2 = 0.0f;
        const int per = E / (int) blockDim.x;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i >= per) break;
            const int e = tid + i * (int) blockDim.x;
            float acc = 0.0f;
#pragma unroll
            for (int s = 0; s < hc; ++s) acc += s_pre[s] * Rt[s * E + e];
            mixed[i] = acc;
            ss2 += acc * acc;
        }
        ss2 = block_sum(ss2, sred);
        const float inv2 = rsqrtf(ss2 / (float) E + a.norm_eps);
        __half* x16 = (__half*) a.x16;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i >= per) break;
            const int e = tid + i * (int) blockDim.x;
            const float xv = mixed[i] * inv2 * a.norm_w[e];
            a.x[(size_t) t * E + e] = xv;
            x16[(size_t) t * E + e] = __float2half(xv);
        }
    }
}

// ---------------------------------------------------------------- KDA
struct Ptr3 {
    const float* p[3];
};
struct WPtr3 {
    float* p[3];
};

// one thread a channel and a run of kConvRun tokens, the window sliding in registers: each input is read once (one
// thread an output read it dconv times and split a 64-bit index twice - 6.6 ms for a 4096-token sub-batch of a
// 3090, ~7x its traffic; now ~1 ms).  The same taps in the same order: bitwise the same outputs.
constexpr int kConvRun = 16;
template <int HIST>
__global__ void __launch_bounds__(256) kda_conv_kernel(Ptr3 proj, Ptr3 w, const float* __restrict__ conv_state,
                                                       WPtr3 out, int T, int DI) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= DI) return;
    const int role = blockIdx.z, t0 = blockIdx.y * kConvRun, t1 = min(T, t0 + kConvRun);
    const float* in = proj.p[role];
    const float* st = conv_state + (size_t) role * DI * HIST + (size_t) HIST * c;
    const float* wc = w.p[role] + (size_t) (HIST + 1) * c;
    float wr[HIST + 1], win[HIST > 0 ? HIST : 1];
#pragma unroll
    for (int j = 0; j <= HIST; ++j) wr[j] = wc[j];
#pragma unroll
    for (int j = 0; j < HIST; ++j) {
        const int tt = t0 - HIST + j;
        win[j] = tt >= 0 ? in[(size_t) tt * DI + c] : st[HIST + tt];
    }
    float* o = out.p[role];
    for (int t = t0; t < t1; ++t) {
        const float cur = in[(size_t) t * DI + c];
        float acc = 0.0f;
#pragma unroll
        for (int tap = 0; tap < HIST; ++tap) acc += wr[tap] * win[tap];
        acc += wr[HIST] * cur;
        o[(size_t) t * DI + c] = acc / (1.0f + __expf(-acc));
#pragma unroll
        for (int j = 0; j + 1 < HIST; ++j) win[j] = win[j + 1];
        if (HIST > 0) win[HIST > 0 ? HIST - 1 : 0] = cur;
    }
}

__global__ void kda_conv_state_kernel(Ptr3 proj, float* __restrict__ conv_state, int T, int DI, int dconv) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3 * DI) return;
    const int role = i / DI, c = i - role * DI;
    const int hist = dconv - 1;
    float* st = conv_state + (size_t) role * DI * hist + (size_t) hist * c;
    float old[8];
    for (int j = 0; j < hist && j < 8; ++j) old[j] = st[j];
    for (int j = 0; j < hist && j < 8; ++j) {
        const int tt = T - hist + j;
        st[j] = tt >= 0 ? proj.p[role][(size_t) tt * DI + c] : old[hist + tt];
    }
}

__global__ void __launch_bounds__(256) kda_rec_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                                      const float* __restrict__ v, const float* __restrict__ g1_raw,
                                                      const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
                                                      float lb, const float* __restrict__ beta_raw,
                                                      float* __restrict__ state, const float* __restrict__ g2_raw,
                                                      const float* __restrict__ norm_w, float eps, int n_head, int T,
                                                      __half* __restrict__ out) {
    constexpr int HD = 128;
    const int h = blockIdx.x, t = threadIdx.x, j = t & (HD - 1), half = t >> 7;
    const int DI = n_head * HD;
    __shared__ float sq[HD], sk[HD], sdec[HD], sdel[HD];
    __shared__ float sacc[2][HD];
    __shared__ float sred[32];
    float* Sh = state + (size_t) h * HD * HD;
    float reg[64];
#pragma unroll
    for (int ii = 0; ii < 64; ++ii) reg[ii] = Sh[(half * 64 + ii) * HD + j];
    const float a_h = ssm_a[h];
    const float nw = norm_w[j];
    const float dtb = t < HD ? dt_bias[h * HD + t] : 0.0f;
    for (int tok = 0; tok < T; ++tok) {
        const size_t base = (size_t) tok * DI + (size_t) h * HD;
        float qv = 0.0f, kv = 0.0f, gr = 0.0f;
        if (t < HD) {
            qv = q[base + t];
            kv = k[base + t];
            gr = g1_raw[base + t];
        }
        const float b = 1.0f / (1.0f + expf(-beta_raw[(size_t) tok * n_head + h]));
        const float vj = half == 0 ? v[base + j] : 0.0f;
        const float g2 = half == 0 ? g2_raw[base + j] : 0.0f;
        const float ssq = block_sum(qv * qv, sred);
        const float ssk = block_sum(kv * kv, sred);
        if (t < HD) {
            sq[t] = qv * rsqrtf(ssq + 1e-6f);
            sk[t] = kv * rsqrtf(ssk + 1e-6f);
            sdec[t] = __expf(lb * dsigmoid(-(gr + dtb) * a_h));
        }
        __syncthreads();
        float A = 0.0f;
#pragma unroll
        for (int ii = 0; ii < 64; ++ii) {
            const int i = half * 64 + ii;
            const float s = reg[ii] * sdec[i];
            reg[ii] = s;
            A += s * sk[i];
        }
        sacc[half][j] = A;
        __syncthreads();
        if (half == 0) sdel[j] = b * (vj - (sacc[0][j] + sacc[1][j]));
        __syncthreads();
        const float dl = sdel[j];
        float O = 0.0f;
#pragma unroll
        for (int ii = 0; ii < 64; ++ii) {
            const int i = half * 64 + ii;
            const float s2 = reg[ii] + sk[i] * dl;
            reg[ii] = s2;
            O += s2 * sq[i];
        }
        __syncthreads();
        sacc[half][j] = O;
        __syncthreads();
        const float o = (sacc[0][j] + sacc[1][j]) * rsqrtf((float) HD);
        float ss = half == 0 ? o * o : 0.0f;
        ss = block_sum(ss, sred);
        const float inv = rsqrtf(ss / (float) HD + eps);
        if (half == 0) out[base + j] = __float2half(o * inv * nw * dsigmoid(g2));
    }
#pragma unroll
    for (int ii = 0; ii < 64; ++ii) Sh[(half * 64 + ii) * HD + j] = reg[ii];
}

// ---- kda_rec in three parts (kda_rec_split): the prologue and the output gate as parallel kernels, the
//      recurrence with KJ value columns a block - each head over 128 / KJ blocks, 3 barriers a token, the next
//      token's key-dim values loaded while this one computes
#if defined(MAYA_USE_HIP)
// HIP-only 1-wave-per-head float4 vectorized KDA prep/out (4 heads/block, zero __syncthreads(), pure warp_sum).
__global__ void __launch_bounds__(128)
kda_prep_hip_kernel(float* __restrict__ q, float* __restrict__ k, float* __restrict__ g1,
                    const float* __restrict__ dt_bias, const float* __restrict__ ssm_a,
                    float lb, int n_head, int T) {
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int th = (int) blockIdx.x * 4 + warp;
    if (th >= T * n_head) return;
    const int h = th % n_head;
    const size_t base4 = (size_t) th * 32 + lane;
    float4* q4 = (float4*) q;
    float4* k4 = (float4*) k;
    float4* g4 = (float4*) g1;
    const float4* db4 = (const float4*) (dt_bias + (size_t) h * 128);
    const float4 qv = q4[base4];
    const float4 kv = k4[base4];
    const float4 gv = g4[base4];
    const float4 db = db4[lane];
    float ssq = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
    float ssk = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ssq += __shfl_xor_sync(0xffffffffu, ssq, o);
        ssk += __shfl_xor_sync(0xffffffffu, ssk, o);
    }
    const float rq = rsqrtf(ssq + 1e-6f);
    const float rk = rsqrtf(ssk + 1e-6f);
    const float neg_a = -ssm_a[h];
    q4[base4] = make_float4(qv.x * rq, qv.y * rq, qv.z * rq, qv.w * rq);
    k4[base4] = make_float4(kv.x * rk, kv.y * rk, kv.z * rk, kv.w * rk);
    g4[base4] = make_float4(
        __expf(lb * dsigmoid((gv.x + db.x) * neg_a)),
        __expf(lb * dsigmoid((gv.y + db.y) * neg_a)),
        __expf(lb * dsigmoid((gv.z + db.z) * neg_a)),
        __expf(lb * dsigmoid((gv.w + db.w) * neg_a)));
}

__global__ void __launch_bounds__(128)
kda_out_hip_kernel(const float* __restrict__ o_raw, const float* __restrict__ g2_raw,
                   const float* __restrict__ norm_w, float eps, int n_head, int T,
                   __half* __restrict__ out) {
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int th = (int) blockIdx.x * 4 + warp;
    if (th >= T * n_head) return;
    const size_t base4 = (size_t) th * 32 + lane;
    const float4 ov = ((const float4*) o_raw)[base4];
    const float4 gv = ((const float4*) g2_raw)[base4];
    const float4 nw = ((const float4*) norm_w)[lane];
    const float sc = rsqrtf(128.0f);
    const float o0 = ov.x * sc, o1 = ov.y * sc, o2 = ov.z * sc, o3 = ov.w * sc;
    float ss = o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float inv = rsqrtf(ss / 128.0f + eps);
    const __half2 h01 = __floats2half2_rn(o0 * inv * nw.x * dsigmoid(gv.x), o1 * inv * nw.y * dsigmoid(gv.y));
    const __half2 h23 = __floats2half2_rn(o2 * inv * nw.z * dsigmoid(gv.z), o3 * inv * nw.w * dsigmoid(gv.w));
    uint2 u;
    __builtin_memcpy(&u.x, &h01, 4);
    __builtin_memcpy(&u.y, &h23, 4);
    ((uint2*) out)[base4] = u;
}
#endif

__global__ void __launch_bounds__(128) kda_prep_log_kernel(float* __restrict__ q, float* __restrict__ k,
                                                           float* __restrict__ g1, const float* __restrict__ dt_bias,
                                                           const float* __restrict__ ssm_a, float lb, int n_head) {
    __shared__ float sred[32];
    const int h = blockIdx.y, i = threadIdx.x;
    const size_t base = ((size_t) blockIdx.x * n_head + h) * 128 + i;
    const float qv = q[base], kv = k[base];
    const float ssq = block_sum(qv * qv, sred);
    const float ssk = block_sum(kv * kv, sred);
    q[base] = qv * rsqrtf(ssq + 1e-6f);
    k[base] = kv * rsqrtf(ssk + 1e-6f);
    g1[base] = lb * dsigmoid(-(g1[base] + dt_bias[h * 128 + i]) * ssm_a[h]);
}

__global__ void __launch_bounds__(256) kda_chunk_build_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ log_d,
    const float* __restrict__ beta_raw, float* __restrict__ K_dec, float* __restrict__ Q_dec,
    float* __restrict__ K_end, float* __restrict__ d_end, float* __restrict__ M_inv, float* __restrict__ A_qk,
    int n_head, int c0, int L) {
    constexpr int HD = 128;
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int DI = n_head * HD;
    __shared__ float sk[32][HD];
    __shared__ float sG[32][HD];
    __shared__ float sM[32][32];
    __shared__ float sBeta[32];

    if (tid < L) {
        sBeta[tid] = dsigmoid(beta_raw[(size_t) (c0 + tid) * n_head + h]);
    }
    if (tid < HD) {
        float g_acc = 0.0f;
        for (int t = 0; t < L; ++t) {
            const size_t src = (size_t) (c0 + t) * DI + (size_t) h * HD + tid;
            const size_t dst = ((size_t) h * L + t) * HD + tid;
            g_acc += log_d[src];
            const float kv = k[src];
            const float qv = q[src];
            const float eg = __expf(g_acc);
            sG[t][tid] = g_acc;
            sk[t][tid] = kv;
            K_dec[dst] = eg * kv;
            Q_dec[dst] = eg * qv;
        }
        const float g_last = g_acc;
        d_end[(size_t) h * HD + tid] = __expf(g_last);
        for (int t = 0; t < L; ++t) {
            const size_t dst = ((size_t) h * L + t) * HD + tid;
            K_end[dst] = __expf(g_last - sG[t][tid]) * sk[t][tid];
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int t = warp; t < L; t += 8) {
        const size_t qbase = (size_t) (c0 + t) * DI + (size_t) h * HD;
        const float q0 = q[qbase + lane], q1 = q[qbase + lane + 32], q2 = q[qbase + lane + 64], q3 = q[qbase + lane + 96];
        const float k0 = sk[t][lane], k1 = sk[t][lane + 32], k2 = sk[t][lane + 64], k3 = sk[t][lane + 96];
        const float g0 = sG[t][lane], g1 = sG[t][lane + 32], g2 = sG[t][lane + 64], g3 = sG[t][lane + 96];
        const float bt = sBeta[t];
        for (int r = 0; r <= t; ++r) {
            const float e0 = __expf(g0 - sG[r][lane]);
            const float e1 = __expf(g1 - sG[r][lane + 32]);
            const float e2 = __expf(g2 - sG[r][lane + 64]);
            const float e3 = __expf(g3 - sG[r][lane + 96]);
            const float kr0 = sk[r][lane] * e0;
            const float kr1 = sk[r][lane + 32] * e1;
            const float kr2 = sk[r][lane + 64] * e2;
            const float kr3 = sk[r][lane + 96] * e3;
            float sq = q0 * kr0 + q1 * kr1 + q2 * kr2 + q3 * kr3;
            float skd = (r < t) ? (k0 * kr0 + k1 * kr1 + k2 * kr2 + k3 * kr3) : 0.0f;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                sq += __shfl_xor_sync(0xffffffffu, sq, o);
                skd += __shfl_xor_sync(0xffffffffu, skd, o);
            }
            if (lane == 0) {
                A_qk[((size_t) h * L + t) * L + r] = sq;
                sM[t][r] = (r < t) ? (bt * skd) : 0.0f;
            }
        }
        for (int r = t + 1 + lane; r < L; r += 32) {
            A_qk[((size_t) h * L + t) * L + r] = 0.0f;
            sM[t][r] = 0.0f;
        }
    }
    __syncthreads();

    if (tid < L) {
        const int r = tid;
        float col[32];
        for (int t = 0; t < r; ++t) M_inv[((size_t) h * L + t) * L + r] = 0.0f;
        col[r] = 1.0f;
        M_inv[((size_t) h * L + r) * L + r] = 1.0f;
        for (int t = r + 1; t < L; ++t) {
            float acc = 0.0f;
            for (int p = r; p < t; ++p) acc += sM[t][p] * col[p];
            col[t] = -acc;
            M_inv[((size_t) h * L + t) * L + r] = -acc;
        }
    }
}

__global__ void __launch_bounds__(256) kda_chunk_wtilde_kernel(
    const float* __restrict__ v, const float* __restrict__ beta_raw, float* __restrict__ W_tilde,
    int n_head, int c0, int L) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_head * L * 128;
    if (idx >= total) return;
    const int j = idx & 127;
    const int ht = idx >> 7;
    const int t = ht % L;
    const int h = ht / L;
    const float b = dsigmoid(beta_raw[(size_t) (c0 + t) * n_head + h]);
    const float vj = v[((size_t) (c0 + t) * n_head + h) * 128 + j];
    W_tilde[idx] = b * (vj - W_tilde[idx]);
}

__global__ void __launch_bounds__(256) kda_chunk_store_decay_kernel(
    const float* __restrict__ O_buf, float* __restrict__ v, float* __restrict__ state,
    const float* __restrict__ d_end, int n_head, int c0, int L) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int o_tot = n_head * L * 128;
    if (idx < o_tot) {
        const int j = idx & 127;
        const int ht = idx >> 7;
        const int t = ht % L;
        const int h = ht / L;
        v[((size_t) (c0 + t) * n_head + h) * 128 + j] = O_buf[idx];
    }
    const int s_tot = n_head * 128 * 128;
    for (int sidx = idx; sidx < s_tot; sidx += gridDim.x * blockDim.x) {
        const int hi = sidx >> 7;   // h * 128 + i
        state[sidx] *= d_end[hi];
    }
}

__global__ void __launch_bounds__(128) kda_prep_kernel(float* __restrict__ q, float* __restrict__ k,
                                                       float* __restrict__ g1, const float* __restrict__ dt_bias,
                                                       const float* __restrict__ ssm_a, float lb, int n_head) {
    __shared__ float sred[32];
    const int h = blockIdx.y, i = threadIdx.x;
    const size_t base = ((size_t) blockIdx.x * n_head + h) * 128 + i;
    const float qv = q[base], kv = k[base];
    const float ssq = block_sum(qv * qv, sred);
    const float ssk = block_sum(kv * kv, sred);
    q[base] = qv * rsqrtf(ssq + 1e-6f);
    k[base] = kv * rsqrtf(ssk + 1e-6f);
    g1[base] = __expf(lb * dsigmoid(-(g1[base] + dt_bias[h * 128 + i]) * ssm_a[h]));
}
__global__ void __launch_bounds__(256) kda_prep_g1_kernel(float* __restrict__ g1, const float* __restrict__ dt_bias,
                                                          const float* __restrict__ ssm_a, float lb, int n_head, int T) {
    const int DI = n_head * 128;
    const int c = (int) blockIdx.x * blockDim.x + (int) threadIdx.x;
    if (c >= DI) return;
    const int h = c >> 7;
    const float dtb = dt_bias[c];
    const float ah = ssm_a[h];
    for (int t = (int) blockIdx.y; t < T; t += (int) gridDim.y) {
        const size_t idx = (size_t) t * DI + c;
        g1[idx] = __expf(lb * dsigmoid(-(g1[idx] + dtb) * ah));
    }
}

__global__ void __launch_bounds__(256) kda_prep_g1_f16_kernel(const uint16_t* __restrict__ g1_in,
                                                              float* __restrict__ g1_out,
                                                              const float* __restrict__ dt_bias,
                                                              const float* __restrict__ ssm_a, float lb, int n_head,
                                                              int T) {
    const int DI = n_head * 128;
    const int c = (int) blockIdx.x * blockDim.x + (int) threadIdx.x;
    if (c >= DI) return;
    const int h = c >> 7;
    const float dtb = dt_bias[c];
    const float ah = ssm_a[h];
    for (int t = (int) blockIdx.y; t < T; t += (int) gridDim.y) {
        const size_t idx = (size_t) t * DI + c;
        const float v = __half2float(__ushort_as_half(g1_in[idx]));
        g1_out[idx] = __expf(lb * dsigmoid(-(v + dtb) * ah));
    }
}

template <int KJ>
__global__ void __launch_bounds__(256) kda_rec_split_kernel(const float* __restrict__ qn, const float* __restrict__ kn,
                                                            float* v, const float* __restrict__ dec,
                                                            const float* __restrict__ beta_raw,
                                                            float* __restrict__ state, int n_head, int T) {
    constexpr int HD = 128, NG = 256 / KJ, IPT = HD / NG;
    const int h = blockIdx.x, t = threadIdx.x, jj = t % KJ, gi = t / KJ;
    const int j = blockIdx.y * KJ + jj;
    const int DI = n_head * HD;
    __shared__ __align__(16) float sq[2][HD], sk[2][HD], sd[2][HD];
    __shared__ float sBeta[2];
    __shared__ float sA[NG][KJ], sO[2][NG][KJ];
    float* Sh = state + (size_t) h * HD * HD;
    float reg[IPT];
#pragma unroll
    for (int ii = 0; ii < IPT; ++ii) reg[ii] = Sh[(gi * IPT + ii) * HD + j];
    const int pwarp = t >> 5, plane = t & 31;
    const float* psrc = (pwarp == 0) ? qn : (pwarp == 1 ? kn : dec);
    float4 p4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float pb = 0.0f;
    if (T > 0) {
        if (pwarp < 3) p4 = *reinterpret_cast<const float4*>(psrc + (size_t) h * HD + (plane << 2));
        if (t == 96) pb = beta_raw[h];
    }
    for (int tok = 0; tok < T; ++tok) {
        const int cur = tok & 1;
        const int prev = cur ^ 1;
        const size_t base = (size_t) tok * DI + (size_t) h * HD;
        if (pwarp < 3) {
            float* sdst = (pwarp == 0) ? sq[cur] : (pwarp == 1 ? sk[cur] : sd[cur]);
            *reinterpret_cast<float4*>(sdst + (plane << 2)) = p4;
            if (tok + 1 < T) p4 = *reinterpret_cast<const float4*>(psrc + base + DI + (plane << 2));
        } else if (t == 96) {
            sBeta[cur] = 1.0f / (1.0f + __expf(-pb));
            if (tok + 1 < T) pb = beta_raw[(size_t) (tok + 1) * n_head + h];
        }
        const float vj = v[base + j];
        __syncthreads();
        if (tok > 0 && gi == 0) {
            float Ot = 0.0f;
#pragma unroll
            for (int g = 0; g < NG; ++g) Ot += sO[prev][g][jj];
            v[base - DI + j] = Ot;
        }
        const float b = sBeta[cur];
        const float4* sd4 = reinterpret_cast<const float4*>(sd[cur] + gi * IPT);
        const float4* sk4 = reinterpret_cast<const float4*>(sk[cur] + gi * IPT);
        const float4* sq4 = reinterpret_cast<const float4*>(sq[cur] + gi * IPT);
        float A = 0.0f;
#pragma unroll
        for (int ii4 = 0; ii4 < IPT / 4; ++ii4) {
            const float4 d4 = sd4[ii4];
            const float4 k4 = sk4[ii4];
            const int ii = ii4 << 2;
            const float s0 = reg[ii + 0] * d4.x; reg[ii + 0] = s0; A += s0 * k4.x;
            const float s1 = reg[ii + 1] * d4.y; reg[ii + 1] = s1; A += s1 * k4.y;
            const float s2 = reg[ii + 2] * d4.z; reg[ii + 2] = s2; A += s2 * k4.z;
            const float s3 = reg[ii + 3] * d4.w; reg[ii + 3] = s3; A += s3 * k4.w;
        }
        sA[gi][jj] = A;
        __syncthreads();
        float At = 0.0f;
#pragma unroll
        for (int g = 0; g < NG; ++g) At += sA[g][jj];
        const float dl = b * (vj - At);
        float O = 0.0f;
#pragma unroll
        for (int ii4 = 0; ii4 < IPT / 4; ++ii4) {
            const float4 k4 = sk4[ii4];
            const float4 q4 = sq4[ii4];
            const int ii = ii4 << 2;
            const float s0 = reg[ii + 0] + k4.x * dl; reg[ii + 0] = s0; O += s0 * q4.x;
            const float s1 = reg[ii + 1] + k4.y * dl; reg[ii + 1] = s1; O += s1 * q4.y;
            const float s2 = reg[ii + 2] + k4.z * dl; reg[ii + 2] = s2; O += s2 * q4.z;
            const float s3 = reg[ii + 3] + k4.w * dl; reg[ii + 3] = s3; O += s3 * q4.w;
        }
        sO[cur][gi][jj] = O;
    }
    if (T > 0) {
        __syncthreads();
        if (gi == 0) {
            const int last = (T - 1) & 1;
            const size_t base = (size_t) (T - 1) * DI + (size_t) h * HD;
            float Ot = 0.0f;
#pragma unroll
            for (int g = 0; g < NG; ++g) Ot += sO[last][g][jj];
            v[base + j] = Ot;
        }
    }
#pragma unroll
    for (int ii = 0; ii < IPT; ++ii) Sh[(gi * IPT + ii) * HD + j] = reg[ii];
}

// 4-token double-buffered warp-shuffle KDA recurrence (KJ=64, 64 blocks, 256 threads/block):
// gi = t & 3 (4 adjacent lanes in the same warp) -> A and O reductions use 2 warp shuffles each
// (zero sA/sO SMEM, zero mid-token barrier). 1 __syncthreads() per 4 tokens (8x fewer barriers),
// 0-way SMEM bank conflicts (ii4*16 + gi*4 layout), 100% coalesced float4 LDG/STG.128.
__global__ void __launch_bounds__(256) kda_rec_split_warp4_kernel(const float* __restrict__ qn,
                                                                  const float* __restrict__ kn,
                                                                  float* __restrict__ v,
                                                                  const float* __restrict__ dec,
                                                                  const float* __restrict__ beta_raw,
                                                                  float* __restrict__ state, int n_head, int T) {
    constexpr int HD = 128, KJ = 64, BK = 4, IPT = 32;
    const int h = blockIdx.x, j_blk = blockIdx.y * KJ;
    const int t = threadIdx.x;
    const int gi = t & 3, jj = t >> 2;
    const int j = j_blk + jj;
    const int DI = n_head * HD;

    __shared__ __align__(16) float sq[2][BK][HD];
    __shared__ __align__(16) float sk[2][BK][HD];
    __shared__ __align__(16) float sd[2][BK][HD];
    __shared__ __align__(16) float sv[2][BK][KJ];
    __shared__ float sBeta[2][BK];

    float* Sh = state + (size_t) h * HD * HD;
    float reg[IPT];
#pragma unroll
    for (int ii4 = 0; ii4 < 8; ++ii4) {
        const int r0 = ii4 * 16 + gi * 4;
        reg[ii4 * 4 + 0] = Sh[(r0 + 0) * HD + j];
        reg[ii4 * 4 + 1] = Sh[(r0 + 1) * HD + j];
        reg[ii4 * 4 + 2] = Sh[(r0 + 2) * HD + j];
        reg[ii4 * 4 + 3] = Sh[(r0 + 3) * HD + j];
    }

    auto load_batch = [&](int buf, int tok0) {
        const int nb = min(BK, T - tok0);
        if (t < 128) {
            const int b = t >> 5, c4 = t & 31;
            if (b < nb) {
                const size_t base = (size_t) (tok0 + b) * DI + (size_t) h * HD;
                reinterpret_cast<float4*>(sq[buf][b])[c4] = reinterpret_cast<const float4*>(qn + base)[c4];
                reinterpret_cast<float4*>(sd[buf][b])[c4] = reinterpret_cast<const float4*>(dec + base)[c4];
            }
        } else {
            const int u = t - 128, b = u >> 5, c4 = u & 31;
            if (b < nb) {
                const size_t base = (size_t) (tok0 + b) * DI + (size_t) h * HD;
                reinterpret_cast<float4*>(sk[buf][b])[c4] = reinterpret_cast<const float4*>(kn + base)[c4];
            }
        }
        if (t < 64) {
            const int b = t >> 4, c4 = t & 15;
            if (b < nb) {
                const size_t base = (size_t) (tok0 + b) * DI + (size_t) h * HD + j_blk;
                reinterpret_cast<float4*>(sv[buf][b])[c4] = reinterpret_cast<const float4*>(v + base)[c4];
            }
        } else if (t < 68) {
            const int b = t - 64;
            if (b < nb) {
                const float pb = beta_raw[(size_t) (tok0 + b) * n_head + h];
                sBeta[buf][b] = 1.0f / (1.0f + __expf(-pb));
            }
        }
    };

    auto store_v = [&](int buf, int tok0) {
        if (t < 64) {
            const int nb = min(BK, T - tok0);
            const int b = t >> 4, c4 = t & 15;
            if (b < nb) {
                const size_t base = (size_t) (tok0 + b) * DI + (size_t) h * HD + j_blk;
                reinterpret_cast<float4*>(v + base)[c4] = reinterpret_cast<const float4*>(sv[buf][b])[c4];
            }
        }
    };

    if (T > 0) load_batch(0, 0);

    int last_buf = 0, last_tok0 = 0;
    for (int tok0 = 0; tok0 < T; tok0 += BK) {
        const int cur = (tok0 >> 2) & 1;
        const int nxt = cur ^ 1;
        const int nb = min(BK, T - tok0);
        last_buf = cur;
        last_tok0 = tok0;
        __syncthreads();
        if (tok0 > 0) store_v(nxt, tok0 - BK);
        if (tok0 + BK < T) load_batch(nxt, tok0 + BK);

        for (int b = 0; b < nb; ++b) {
            const float beta = sBeta[cur][b];
            const float vj = sv[cur][b][jj];
            const float4* sd4 = reinterpret_cast<const float4*>(sd[cur][b]);
            const float4* sk4 = reinterpret_cast<const float4*>(sk[cur][b]);
            const float4* sq4 = reinterpret_cast<const float4*>(sq[cur][b]);
            float A = 0.0f;
#pragma unroll
            for (int ii4 = 0; ii4 < 8; ++ii4) {
                const float4 d4 = sd4[ii4 * 4 + gi];
                const float4 k4 = sk4[ii4 * 4 + gi];
                const int ii = ii4 << 2;
                const float s0 = reg[ii + 0] * d4.x; reg[ii + 0] = s0; A += s0 * k4.x;
                const float s1 = reg[ii + 1] * d4.y; reg[ii + 1] = s1; A += s1 * k4.y;
                const float s2 = reg[ii + 2] * d4.z; reg[ii + 2] = s2; A += s2 * k4.z;
                const float s3 = reg[ii + 3] * d4.w; reg[ii + 3] = s3; A += s3 * k4.w;
            }
            A += __shfl_xor_sync(0xffffffffu, A, 1);
            A += __shfl_xor_sync(0xffffffffu, A, 2);
            const float dl = beta * (vj - A);
            float O = 0.0f;
#pragma unroll
            for (int ii4 = 0; ii4 < 8; ++ii4) {
                const float4 k4 = sk4[ii4 * 4 + gi];
                const float4 q4 = sq4[ii4 * 4 + gi];
                const int ii = ii4 << 2;
                const float s0 = reg[ii + 0] + k4.x * dl; reg[ii + 0] = s0; O += s0 * q4.x;
                const float s1 = reg[ii + 1] + k4.y * dl; reg[ii + 1] = s1; O += s1 * q4.y;
                const float s2 = reg[ii + 2] + k4.z * dl; reg[ii + 2] = s2; O += s2 * q4.z;
                const float s3 = reg[ii + 3] + k4.w * dl; reg[ii + 3] = s3; O += s3 * q4.w;
            }
            O += __shfl_xor_sync(0xffffffffu, O, 1);
            O += __shfl_xor_sync(0xffffffffu, O, 2);
            if (gi == 0) sv[cur][b][jj] = O;
        }
    }
    if (T > 0) {
        __syncthreads();
        store_v(last_buf, last_tok0);
    }
#pragma unroll
    for (int ii4 = 0; ii4 < 8; ++ii4) {
        const int r0 = ii4 * 16 + gi * 4;
        Sh[(r0 + 0) * HD + j] = reg[ii4 * 4 + 0];
        Sh[(r0 + 1) * HD + j] = reg[ii4 * 4 + 1];
        Sh[(r0 + 2) * HD + j] = reg[ii4 * 4 + 2];
        Sh[(r0 + 3) * HD + j] = reg[ii4 * 4 + 3];
    }
}

// 4-token cp.async double-buffered warp8-shuffle KDA recurrence (KJ=32, NG=8, IPT=16, 256 blocks on 82 SMs, ~48 regs):
// 1 __syncthreads() per 4 tokens (8x fewer barriers), 100% cp.async DRAM overlap, 0-way SMEM bank conflicts, 3-cycle warp shuffle reduce.
#if !defined(MAYA_USE_HIP)
__global__ void __launch_bounds__(256) kda_rec_cpasync_warp8_kernel(const float* __restrict__ qn,
                                                                    const float* __restrict__ kn,
                                                                    float* v,
                                                                    const float* __restrict__ dec,
                                                                    const float* __restrict__ beta_raw,
                                                                    float* __restrict__ state, int n_head, int T) {
    constexpr int HD = 128, KJ = 32, BK = 4, IPT = 16;
    const int h = blockIdx.x, j_blk = blockIdx.y * KJ;
    const int t = threadIdx.x;
    const int gi = t & 7, jj = t >> 3;
    const int j = j_blk + jj;
    const int DI = n_head * HD;

    __shared__ __align__(16) float sq[2][BK][HD];
    __shared__ __align__(16) float sk[2][BK][HD];
    __shared__ __align__(16) float sd[2][BK][HD];
    __shared__ __align__(16) float sv_in[2][BK][KJ];
    __shared__ __align__(16) float sv_out[2][BK][KJ];
    __shared__ float sBeta[2][BK];

    float* Sh = state + (size_t) h * HD * HD;
    float reg[IPT];
#pragma unroll
    for (int ii4 = 0; ii4 < 4; ++ii4) {
        const int r0 = ii4 * 32 + gi * 4;
        reg[ii4 * 4 + 0] = Sh[(r0 + 0) * HD + j];
        reg[ii4 * 4 + 1] = Sh[(r0 + 1) * HD + j];
        reg[ii4 * 4 + 2] = Sh[(r0 + 2) * HD + j];
        reg[ii4 * 4 + 3] = Sh[(r0 + 3) * HD + j];
    }

    auto cp16 = [](void* sm_ptr, const void* g_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const uint32_t sm_a = static_cast<uint32_t>(__cvta_generic_to_shared(sm_ptr));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(sm_a), "l"(g_ptr));
#else
        *reinterpret_cast<float4*>(sm_ptr) = *reinterpret_cast<const float4*>(g_ptr);
#endif
    };

    auto issue_batch = [&](int buf, int tok0) {
        const int nb = min(BK, T - tok0);
        if (t < 128) {
            const int b = t >> 5, c4 = t & 31;
            if (b < nb) {
                const size_t base = (size_t) (tok0 + b) * DI + (size_t) h * HD;
                cp16(&reinterpret_cast<float4*>(sq[buf][b])[c4], &reinterpret_cast<const float4*>(qn + base)[c4]);
                cp16(&reinterpret_cast<float4*>(sd[buf][b])[c4], &reinterpret_cast<const float4*>(dec + base)[c4]);
            }
        } else {
            const int u = t - 128, b = u >> 5, c4 = u & 31;
            if (b < nb) {
                const size_t base = (size_t) (tok0 + b) * DI + (size_t) h * HD;
                cp16(&reinterpret_cast<float4*>(sk[buf][b])[c4], &reinterpret_cast<const float4*>(kn + base)[c4]);
            }
        }
        if (t < 32) {
            const int b = t >> 3, c4 = t & 7;
            if (b < nb) {
                const size_t base = (size_t) (tok0 + b) * DI + (size_t) h * HD + j_blk;
                cp16(&reinterpret_cast<float4*>(sv_in[buf][b])[c4], &reinterpret_cast<const float4*>(v + base)[c4]);
            }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;\n" ::);
#endif
    };

    auto store_v = [&](int buf, int tok0) {
        if (t < 32) {
            const int nb = min(BK, T - tok0);
            const int b = t >> 3, c4 = t & 7;
            if (b < nb) {
                const size_t base = (size_t) (tok0 + b) * DI + (size_t) h * HD + j_blk;
                reinterpret_cast<float4*>(v + base)[c4] = reinterpret_cast<const float4*>(sv_out[buf][b])[c4];
            }
        }
    };

    if (T > 0) {
        issue_batch(0, 0);
        if (t < 4 && t < T) {
            const float pb = beta_raw[(size_t) t * n_head + h];
            sBeta[0][t] = 1.0f / (1.0f + __expf(-pb));
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;\n" ::);
#endif
        __syncthreads();
    }

    int last_buf = 0, last_tok0 = 0;
    for (int tok0 = 0; tok0 < T; tok0 += BK) {
        const int cur = (tok0 >> 2) & 1;
        const int nxt = cur ^ 1;
        const int nb = min(BK, T - tok0);
        last_buf = cur;
        last_tok0 = tok0;

        if (tok0 > 0) store_v(nxt, tok0 - BK);
        float pb_next = 0.0f;
        const bool has_next = (tok0 + BK < T);
        if (has_next) {
            issue_batch(nxt, tok0 + BK);
            if (t < 4 && tok0 + BK + t < T) pb_next = beta_raw[(size_t) (tok0 + BK + t) * n_head + h];
        }

        for (int b = 0; b < nb; ++b) {
            const float beta = sBeta[cur][b];
            const float vj = sv_in[cur][b][jj];
            const float4* sd4 = reinterpret_cast<const float4*>(sd[cur][b]);
            const float4* sk4 = reinterpret_cast<const float4*>(sk[cur][b]);
            const float4* sq4 = reinterpret_cast<const float4*>(sq[cur][b]);
            float A = 0.0f;
#pragma unroll
            for (int ii4 = 0; ii4 < 4; ++ii4) {
                const float4 d4 = sd4[ii4 * 8 + gi];
                const float4 k4 = sk4[ii4 * 8 + gi];
                const int ii = ii4 << 2;
                const float s0 = reg[ii + 0] * d4.x; reg[ii + 0] = s0; A += s0 * k4.x;
                const float s1 = reg[ii + 1] * d4.y; reg[ii + 1] = s1; A += s1 * k4.y;
                const float s2 = reg[ii + 2] * d4.z; reg[ii + 2] = s2; A += s2 * k4.z;
                const float s3 = reg[ii + 3] * d4.w; reg[ii + 3] = s3; A += s3 * k4.w;
            }
            A += __shfl_xor_sync(0xffffffffu, A, 1);
            A += __shfl_xor_sync(0xffffffffu, A, 2);
            A += __shfl_xor_sync(0xffffffffu, A, 4);
            const float dl = beta * (vj - A);
            float O = 0.0f;
#pragma unroll
            for (int ii4 = 0; ii4 < 4; ++ii4) {
                const float4 k4 = sk4[ii4 * 8 + gi];
                const float4 q4 = sq4[ii4 * 8 + gi];
                const int ii = ii4 << 2;
                const float s0 = reg[ii + 0] + k4.x * dl; reg[ii + 0] = s0; O += s0 * q4.x;
                const float s1 = reg[ii + 1] + k4.y * dl; reg[ii + 1] = s1; O += s1 * q4.y;
                const float s2 = reg[ii + 2] + k4.z * dl; reg[ii + 2] = s2; O += s2 * q4.z;
                const float s3 = reg[ii + 3] + k4.w * dl; reg[ii + 3] = s3; O += s3 * q4.w;
            }
            O += __shfl_xor_sync(0xffffffffu, O, 1);
            O += __shfl_xor_sync(0xffffffffu, O, 2);
            O += __shfl_xor_sync(0xffffffffu, O, 4);
            if (gi == 0) sv_out[cur][b][jj] = O;
        }
        if (has_next) {
            if (t < 4 && tok0 + BK + t < T) sBeta[nxt][t] = 1.0f / (1.0f + __expf(-pb_next));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("cp.async.wait_group 0;\n" ::);
#endif
        }
        __syncthreads();
    }
    if (T > 0) store_v(last_buf, last_tok0);
#pragma unroll
    for (int ii4 = 0; ii4 < 4; ++ii4) {
        const int r0 = ii4 * 32 + gi * 4;
        Sh[(r0 + 0) * HD + j] = reg[ii4 * 4 + 0];
        Sh[(r0 + 1) * HD + j] = reg[ii4 * 4 + 1];
        Sh[(r0 + 2) * HD + j] = reg[ii4 * 4 + 2];
        Sh[(r0 + 3) * HD + j] = reg[ii4 * 4 + 3];
    }
}
#endif

// Multi-column warp-shuffle 8-token-tiled KDA recurrence: each warp owns CW value columns (4 or 8),
// each lane holds 4 key dims across all CW columns -> 16x fewer __syncthreads() (1 per 8 tokens),
// CW-way SMEM load reuse & interleaved warp-shuffle ILP, exact FP32 math.
template <int CW>
__global__ void __launch_bounds__(256) kda_rec_warp_cols_kernel(const float* __restrict__ qn, const float* __restrict__ kn,
                                                                float* __restrict__ v, const float* __restrict__ dec,
                                                                const float* __restrict__ beta_raw,
                                                                float* __restrict__ state, int n_head, int T) {
    constexpr int HD = 128;
    constexpr int BT = 8;
    constexpr int BCOLS = 8 * CW;   // 32 (CW=4, 128 blocks) or 64 (CW=8, 64 blocks)
    const int h = blockIdx.x;
    const int j_blk = blockIdx.y * BCOLS;
    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int jw = j_blk + warp * CW;
    const int DI = n_head * HD;

    __shared__ __align__(16) float sq[BT][HD];
    __shared__ __align__(16) float sk[BT][HD];
    __shared__ __align__(16) float sd[BT][HD];
    __shared__ float sv[BT][BCOLS];
    __shared__ float sb[BT];

    float* Sh = state + (size_t) h * HD * HD;
    const int i0 = lane * 4;
    float s[CW][4];
#pragma unroll
    for (int c = 0; c < CW; ++c) {
        const int j = jw + c;
        s[c][0] = Sh[(i0 + 0) * HD + j];
        s[c][1] = Sh[(i0 + 1) * HD + j];
        s[c][2] = Sh[(i0 + 2) * HD + j];
        s[c][3] = Sh[(i0 + 3) * HD + j];
    }

    for (int t0 = 0; t0 < T; t0 += BT) {
        const int nt = (T - t0) < BT ? (T - t0) : BT;
        if (warp < nt) {
            const size_t base = (size_t) (t0 + warp) * DI + (size_t) h * HD + i0;
            *reinterpret_cast<float4*>(&sq[warp][i0]) = *reinterpret_cast<const float4*>(&qn[base]);
            *reinterpret_cast<float4*>(&sk[warp][i0]) = *reinterpret_cast<const float4*>(&kn[base]);
            *reinterpret_cast<float4*>(&sd[warp][i0]) = *reinterpret_cast<const float4*>(&dec[base]);
        }
        for (int idx = t; idx < nt * BCOLS; idx += 256) {
            const int u = idx / BCOLS;
            const int col = idx - u * BCOLS;
            sv[u][col] = v[(size_t) (t0 + u) * DI + (size_t) h * HD + j_blk + col];
        }
        if (t < nt) {
            sb[t] = 1.0f / (1.0f + __expf(-beta_raw[(size_t) (t0 + t) * n_head + h]));
        }
        __syncthreads();

        for (int u = 0; u < nt; ++u) {
            const float4 q4 = reinterpret_cast<const float4*>(sq[u])[lane];
            const float4 k4 = reinterpret_cast<const float4*>(sk[u])[lane];
            const float4 d4 = reinterpret_cast<const float4*>(sd[u])[lane];
            const float beta = sb[u];
            float a[CW];
#pragma unroll
            for (int c = 0; c < CW; ++c) {
                s[c][0] *= d4.x;
                s[c][1] *= d4.y;
                s[c][2] *= d4.z;
                s[c][3] *= d4.w;
                a[c] = s[c][0] * k4.x + s[c][1] * k4.y + s[c][2] * k4.z + s[c][3] * k4.w;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
                for (int c = 0; c < CW; ++c) a[c] += __shfl_xor_sync(0xffffffffu, a[c], off);
            }
            float o[CW];
#pragma unroll
            for (int c = 0; c < CW; ++c) {
                const float dl = beta * (sv[u][warp * CW + c] - a[c]);
                s[c][0] += k4.x * dl;
                s[c][1] += k4.y * dl;
                s[c][2] += k4.z * dl;
                s[c][3] += k4.w * dl;
                o[c] = s[c][0] * q4.x + s[c][1] * q4.y + s[c][2] * q4.z + s[c][3] * q4.w;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
                for (int c = 0; c < CW; ++c) o[c] += __shfl_xor_sync(0xffffffffu, o[c], off);
            }
            if (lane == 0) {
#pragma unroll
                for (int c = 0; c < CW; ++c) sv[u][warp * CW + c] = o[c];
            }
        }
        __syncthreads();
        for (int idx = t; idx < nt * BCOLS; idx += 256) {
            const int u = idx / BCOLS;
            const int col = idx - u * BCOLS;
            v[(size_t) (t0 + u) * DI + (size_t) h * HD + j_blk + col] = sv[u][col];
        }
    }

#pragma unroll
    for (int c = 0; c < CW; ++c) {
        const int j = jw + c;
        Sh[(i0 + 0) * HD + j] = s[c][0];
        Sh[(i0 + 1) * HD + j] = s[c][1];
        Sh[(i0 + 2) * HD + j] = s[c][2];
        Sh[(i0 + 3) * HD + j] = s[c][3];
    }
}

// Warp-per-column 8-token-tiled KDA recurrence: each warp owns 1 value column j and reduces all 128 key dims
// via __shfl_xor_sync (zero inner __syncthreads(), 12x fewer barriers, 512 blocks = 100% SM86 occupancy, bit-exact FP32 math).
__global__ void __launch_bounds__(256) kda_rec_warp_kernel(const float* __restrict__ qn, const float* __restrict__ kn,
                                                           float* __restrict__ v, const float* __restrict__ dec,
                                                           const float* __restrict__ beta_raw,
                                                           float* __restrict__ state, int n_head, int T) {
    constexpr int HD = 128;
    constexpr int BT = 8;
    const int h = blockIdx.x;
    const int j0 = blockIdx.y * 8;
    const int t = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;
    const int j = j0 + warp;
    const int DI = n_head * HD;

    __shared__ __align__(16) float sq[BT][HD];
    __shared__ __align__(16) float sk[BT][HD];
    __shared__ __align__(16) float sd[BT][HD];
    __shared__ float sv[BT][8];
    __shared__ float sb[BT];

    float* Sh = state + (size_t) h * HD * HD;
    const int i0 = lane * 4;
    float s0 = Sh[(i0 + 0) * HD + j];
    float s1 = Sh[(i0 + 1) * HD + j];
    float s2 = Sh[(i0 + 2) * HD + j];
    float s3 = Sh[(i0 + 3) * HD + j];

    for (int t0 = 0; t0 < T; t0 += BT) {
        const int nt = (T - t0) < BT ? (T - t0) : BT;
        if (warp < nt) {
            const size_t base = (size_t) (t0 + warp) * DI + (size_t) h * HD + i0;
            *reinterpret_cast<float4*>(&sq[warp][i0]) = *reinterpret_cast<const float4*>(&qn[base]);
            *reinterpret_cast<float4*>(&sk[warp][i0]) = *reinterpret_cast<const float4*>(&kn[base]);
            *reinterpret_cast<float4*>(&sd[warp][i0]) = *reinterpret_cast<const float4*>(&dec[base]);
        }
        if (t < nt * 8) {
            const int u = t >> 3, w = t & 7;
            sv[u][w] = v[(size_t) (t0 + u) * DI + (size_t) h * HD + j0 + w];
        }
        if (t < nt) {
            sb[t] = 1.0f / (1.0f + __expf(-beta_raw[(size_t) (t0 + t) * n_head + h]));
        }
        __syncthreads();

        for (int u = 0; u < nt; ++u) {
            const float4 q4 = reinterpret_cast<const float4*>(sq[u])[lane];
            const float4 k4 = reinterpret_cast<const float4*>(sk[u])[lane];
            const float4 d4 = reinterpret_cast<const float4*>(sd[u])[lane];
            s0 *= d4.x;
            s1 *= d4.y;
            s2 *= d4.z;
            s3 *= d4.w;
            float a = s0 * k4.x + s1 * k4.y + s2 * k4.z + s3 * k4.w;
            a += __shfl_xor_sync(0xffffffffu, a, 16);
            a += __shfl_xor_sync(0xffffffffu, a, 8);
            a += __shfl_xor_sync(0xffffffffu, a, 4);
            a += __shfl_xor_sync(0xffffffffu, a, 2);
            a += __shfl_xor_sync(0xffffffffu, a, 1);
            const float dl = sb[u] * (sv[u][warp] - a);
            s0 += k4.x * dl;
            s1 += k4.y * dl;
            s2 += k4.z * dl;
            s3 += k4.w * dl;
            float o = s0 * q4.x + s1 * q4.y + s2 * q4.z + s3 * q4.w;
            o += __shfl_xor_sync(0xffffffffu, o, 16);
            o += __shfl_xor_sync(0xffffffffu, o, 8);
            o += __shfl_xor_sync(0xffffffffu, o, 4);
            o += __shfl_xor_sync(0xffffffffu, o, 2);
            o += __shfl_xor_sync(0xffffffffu, o, 1);
            if (lane == 0) sv[u][warp] = o;
        }
        __syncthreads();
        if (t < nt * 8) {
            const int u = t >> 3, w = t & 7;
            v[(size_t) (t0 + u) * DI + (size_t) h * HD + j0 + w] = sv[u][w];
        }
    }

    Sh[(i0 + 0) * HD + j] = s0;
    Sh[(i0 + 1) * HD + j] = s1;
    Sh[(i0 + 2) * HD + j] = s2;
    Sh[(i0 + 3) * HD + j] = s3;
}

template <bool G2F16 = false>
__global__ void __launch_bounds__(128) kda_out_kernel(const float* __restrict__ o_raw, const float* __restrict__ g2_raw,
                                                      const float* __restrict__ norm_w, float eps, int n_head,
                                                      __half* __restrict__ out) {
    __shared__ float sred[32];
    const int j = threadIdx.x;
    const size_t base = ((size_t) blockIdx.x * n_head + blockIdx.y) * 128 + j;
    const float o = o_raw[base] * rsqrtf(128.0f);
    const float ss = block_sum(o * o, sred);
    const float inv = rsqrtf(ss / 128.0f + eps);
    const float g2v = G2F16 ? __half2float(reinterpret_cast<const __half*>(g2_raw)[base]) : g2_raw[base];
    out[base] = __float2half(o * inv * norm_w[j] * dsigmoid(g2v));
}

// ---------------------------------------------------------------- DSA
// value c of a latent row y into row `row` of a cache (FP16 rows, or INT8 records written by whole warps)
__device__ __forceinline__ void lat_put(uint16_t* lat, int row, float y, bool q8, int kv_lora, int c) {
    if (q8) {
        uint8_t* rec = (uint8_t*) lat8_rec(lat, kv_lora, row);
        float amax = fabsf(y);
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const __half d16 = __float2half(amax / 127.0f);
        const float d = __half2float(d16);
        ((int8_t*) rec)[c] = (int8_t) (d > 0.0f ? max(-127, min(127, __float2int_rn(y / d))) : 0);
        if ((c & 31) == 0) ((__half*) (rec + kv_lora))[c >> 5] = d16;
    } else {
        lat[(size_t) kv_lora * row + c] = lat_h(y);
    }
}
__global__ void __launch_bounds__(512) dsa_prep_kernel(const DsaPrepArgs a) {
    __shared__ float sred[32];
    const int t = blockIdx.x, role = blockIdx.y, tid = threadIdx.x;
    const int p = a.p0 + t;
    if (role == 0) {
        if (a.qr_raw == nullptr) return;   // the NextN block's cache fill needs no queries
        float vals[4];
        float ss = 0.0f;
        int n = 0;
        for (int e = tid; e < a.q_lora && n < 4; e += 512, ++n) {
            vals[n] = a.qr_raw[(size_t) t * a.q_lora + e];
            ss += vals[n] * vals[n];
        }
        ss = block_sum(ss, sred);
        const float inv = rsqrtf(ss / (float) a.q_lora + a.eps);
        n = 0;
        __half* q16 = (__half*) a.qr16;
        for (int e = tid; e < a.q_lora && n < 4; e += 512, ++n) {
            const float y = vals[n] * inv * a.q_a_norm[e];
            a.qr[(size_t) t * a.q_lora + e] = y;
            q16[(size_t) t * a.q_lora + e] = __float2half(y);
        }
        return;
    }
    if (role == 1) {
        const float v = tid < a.kv_lora ? a.kv_raw[(size_t) t * a.kv_lora + tid] : 0.0f;
        const float ss = block_sum(v * v, sred);
        const float inv = rsqrtf(ss / (float) a.kv_lora + a.eps);
        if (tid < a.kv_lora) {   // (kv_lora % 32 == 0: whole warps)
            const float y = v * inv * a.kv_norm[tid];
            if (a.lat != nullptr) lat_put(a.lat, p, y, a.lat_q8, a.kv_lora, tid);
            if (a.lat_host != nullptr) {   // KV streaming: the host copy, and the block's VRAM slot when it is resident
                lat_put(a.lat_host, p, y, a.lat_q8, a.kv_lora, tid);
                const int sl = a.lat_table[p / a.lat_page];
                if (sl >= 0) lat_put(a.lat_slots, sl * a.lat_page + p % a.lat_page, y, a.lat_q8, a.kv_lora, tid);
            }
        }
        return;
    }
    const int K = a.idx_key;
    const float v = tid < K ? a.ik_raw[(size_t) t * K + tid] : 0.0f;
    const float s1 = block_sum(v, sred);
    const float s2 = block_sum(v * v, sred);
    const float mu = s1 / (float) K;
    const float inv = rsqrtf(s2 / (float) K - mu * mu + a.eps);
    if (tid < K) {
        a.ik_cache[(size_t) K * (p % a.ring) + tid] = (v - mu) * inv * a.k_norm_w[tid] + a.k_norm_b[tid];
        a.ig_cache[(size_t) K * (p % a.ring) + tid] = a.ig_raw[(size_t) t * K + tid];
    }
}

__global__ void dsa_pool_kernel(const float* __restrict__ ik, const float* __restrict__ ig, const float* __restrict__ ape,
                                float* __restrict__ pooled, int K, int kpool, int pool0, int ring) {
    const int pi = pool0 + blockIdx.x, tid = threadIdx.x;
    if (tid >= K) return;
    float lg[16];
    float mx = -INFINITY;
    for (int m = 0; m < kpool && m < 16; ++m) {
        lg[m] = ig[(size_t) tid + (size_t) K * ((pi * kpool + m) % ring)] + ape[tid + K * m];
        mx = fmaxf(mx, lg[m]);
    }
    float den = 0.0f;
    for (int m = 0; m < kpool && m < 16; ++m) {
        lg[m] = expf(lg[m] - mx);
        den += lg[m];
    }
    float acc = 0.0f;
    for (int m = 0; m < kpool && m < 16; ++m) acc += (lg[m] / den) * ik[(size_t) tid + (size_t) K * ((pi * kpool + m) % ring)];
    pooled[(size_t) tid + (size_t) K * pi] = acc;
}

constexpr int SCORE_POOLS = 64;   // pools per block (8 warps x 8)
__global__ void __launch_bounds__(256) dsa_score_kernel(const float* __restrict__ iq, const float* __restrict__ pooled,
                                                        const float* __restrict__ iw, int key_dim, int idx_heads,
                                                        int p0, int kpool, float* __restrict__ score, int score_ld) {
    extern __shared__ float s_iq[];   // idx_heads * key_dim, then idx_heads weights
    const int t = blockIdx.y;
    const int n_vis = (p0 + t + 1) / kpool;
    const int pbeg = blockIdx.x * SCORE_POOLS;
    if (pbeg >= n_vis) return;
    float* s_iw = s_iq + idx_heads * key_dim;
    for (int i = threadIdx.x; i < idx_heads * key_dim; i += blockDim.x) s_iq[i] = iq[(size_t) t * idx_heads * key_dim + i];
    for (int i = threadIdx.x; i < idx_heads; i += blockDim.x) s_iw[i] = iw[(size_t) t * idx_heads + i];
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int pend = min(n_vis, pbeg + SCORE_POOLS);
    for (int p = pbeg + warp; p < pend; p += 8) {
        const float* pk = pooled + (size_t) key_dim * p;
        float acc = 0.0f;
        for (int h = 0; h < idx_heads; ++h) {
            float dot = 0.0f;
            for (int e = lane; e < key_dim; e += 32) dot += s_iq[h * key_dim + e] * pk[e];
            dot = warp_sum(dot);
            acc += fmaxf(dot, 0.0f) * s_iw[h];
        }
        if (lane == 0) score[(size_t) t * score_ld + p] = acc;
    }
}

// The same scores as a register-tiled FP32 GEMM (idx_heads 32, key_dim 128): a block takes 4 tokens' 128 (token, head)
// query rows against 64 pools, k in chunks of 32 through shared memory, 8 x 4 accumulators a thread; the epilogue sums
// relu(dot) * w over each token's 32 heads.  FP32 throughout - only the summation order differs from dsa_score_kernel
// (which split each 128-long dot across a warp and shuffled it down once a head and pool: ~0.9 TFLOPS on a 3090,
// 111 ms for 4096 tokens at position 10240; this one ~15x faster).
constexpr int TS_T = 4, TS_P = 64, TS_K = 32;
__global__ void __launch_bounds__(256) dsa_score_tiled_kernel(const float* __restrict__ iq,
                                                              const float* __restrict__ pooled,
                                                              const float* __restrict__ iw, int p0, int kpool, int T,
                                                              int max_vis, float* __restrict__ score, int score_ld) {
    constexpr int H = 32, K = 128, R = TS_T * H;   // 128 query rows
    __shared__ float As[TS_K][R + 4];              // [k][row]
    __shared__ float Bs[TS_K][TS_P + 4];           // [k][pool]
    __shared__ float red[4][TS_T][TS_P];           // the 4 head quarters' partial sums
    const int t0 = blockIdx.y * TS_T, pbeg = blockIdx.x * TS_P;
    const int t_last = min(T, t0 + TS_T) - 1;
    if (pbeg >= (p0 + t_last + 1) / kpool) return;   // no pool of this tile is visible to any of its tokens
    const int tid = threadIdx.x, ty = tid >> 4, tx = tid & 15;   // rows ty*8 .. +7, pools tx*4 .. +3
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += TS_K) {
        // A: 128 rows x 32 k = 1024 float4, 4 a thread (row = token-in-tile * 32 + head)
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int idx = tid + 256 * q, r = idx >> 3, kk = (idx & 7) * 4;
            const int t = t0 + (r >> 5);
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (t < T) v = *(const float4*) (iq + ((size_t) t * H + (r & 31)) * K + k0 + kk);
            As[kk + 0][r] = v.x;
            As[kk + 1][r] = v.y;
            As[kk + 2][r] = v.z;
            As[kk + 3][r] = v.w;
        }
        // B: 64 pools x 32 k = 512 float4, 2 a thread
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int idx = tid + 256 * q, pp = idx >> 3, kk = (idx & 7) * 4;
            const int p = pbeg + pp;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (p < max_vis) v = *(const float4*) (pooled + (size_t) p * K + k0 + kk);
            Bs[kk + 0][pp] = v.x;
            Bs[kk + 1][pp] = v.y;
            Bs[kk + 2][pp] = v.z;
            Bs[kk + 3][pp] = v.w;
        }
        __syncthreads();
#pragma unroll 8
        for (int kk = 0; kk < TS_K; ++kk) {
            const float4 a0 = *(const float4*) &As[kk][ty * 8], a1 = *(const float4*) &As[kk][ty * 8 + 4];
            const float4 b = *(const float4*) &Bs[kk][tx * 4];
            const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w}, bb[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a[i], bb[j], acc[i][j]);
        }
        __syncthreads();
    }
    // epilogue: this thread's 8 heads (quarter ty & 3 of token ty >> 2) -> relu * w, summed; then the 4 quarters
    const int tt = ty >> 2, qh = ty & 3, t = t0 + tt;
    float wv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) wv[i] = t < T ? iw[(size_t) t * H + qh * 8 + i] : 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) sum += fmaxf(acc[i][j], 0.0f) * wv[i];
        red[qh][tt][tx * 4 + j] = sum;
    }
    __syncthreads();
    // 256 threads = 4 tokens x 64 pools
    {
        const int ot = tid >> 6, op = tid & 63, tok = t0 + ot, p = pbeg + op;
        if (tok < T && p < (p0 + tok + 1) / kpool)
            score[(size_t) tok * score_ld + p] = red[0][ot][op] + red[1][ot][op] + red[2][ot][op] + red[3][ot][op];
    }
}

__global__ void __launch_bounds__(1024) dsa_select_kernel(const float* __restrict__ score, int score_ld, int p0,
                                                          int kpool, int top_pools_max, int tail, int n_sel_max,
                                                          int* __restrict__ cells_all, int* __restrict__ n_sel_out) {
    const int t = blockIdx.x;
    const int pos = p0 + t;
    const int n_vis = (pos + 1) / kpool;
    const int top = min(top_pools_max, n_vis);
    const int n_sel = kpool * top + (tail ? kpool - 1 : 0);
    int* cells = cells_all + (size_t) t * n_sel_max;
    for (int i = threadIdx.x; i < n_sel; i += blockDim.x) cells[i] = -1;
    if (threadIdx.x == 0) n_sel_out[t] = n_sel;
    __syncthreads();
    if (n_vis <= top_pools_max) {
        for (int i = threadIdx.x; i < n_vis * kpool; i += blockDim.x) cells[i] = i;
    } else {
        // the top pools in rank order, O(n_vis) - src/kernels/cuda/dsa_topk.cuh
        maya::kernels::dsa::select_top_pools(score + (size_t) t * score_ld, n_vis, top, kpool, cells);
    }
    __syncthreads();
    if (threadIdx.x == 0 && tail) {
        for (int m = 0; m < kpool - 1; ++m) {
            const int cell = n_vis * kpool + m;
            if (cell <= pos) cells[top * kpool + m] = cell;
        }
    }
}

// MLA attention for a chunk: block = (token, 16 heads).  The token's cells are walked in chunks of 32 latent rows
// (loaded into shared memory once for the 16 heads), with an online softmax per head; thread c owns the context
// columns c and c + 256 of all 16 heads.  The rows stay FP16 in shared memory, as in the cache (read as F32, the
// same values): 34 KB, under the 48 KB every card gives without an opt-in - F32 rows (66 KB) were over Turing's
// 64 KB, and every launch failed there (issue #8).
constexpr int MB_HG = 16, MB_CH = 32;
constexpr size_t kF32Smem = (size_t) MB_CH * 512 * sizeof(uint16_t) + (size_t) MB_HG * MB_CH * sizeof(float);
static_assert(kF32Smem <= 48 * 1024, "the F32 prompt attention must fit the default 48 KB of shared memory");
__global__ void __launch_bounds__(256) mla_attn_kernel(const float* __restrict__ q_abs, const uint16_t* __restrict__ lat,
                                                       const int* __restrict__ cells_all, const int* __restrict__ n_sel_arr,
                                                       int n_sel_max, int n_head, float scale, float* __restrict__ ctx, bool q8) {
    constexpr int KV = 512;
    extern __shared__ float sm[];
    uint16_t* sL = (uint16_t*) sm;   // MB_CH x KV, FP16
    float* sP = sm + MB_CH * KV / 2; // MB_HG x MB_CH
    __shared__ float s_m[MB_HG], s_l[MB_HG], s_scale[MB_HG];
    __shared__ int s_cell[MB_CH];
    const int t = blockIdx.x, h0 = blockIdx.y * MB_HG, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t) t * n_sel_max;
    float q0[16], q1[16];
    {
        const int h_a = h0 + 2 * warp, h_b = h_a + 1;
        const float* qa = q_abs + ((size_t) t * n_head + h_a) * KV;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            q0[j] = h_a < n_head ? qa[lane + 32 * j] : 0.0f;
            q1[j] = h_b < n_head ? qa[KV + lane + 32 * j] : 0.0f;
        }
    }
    float acc0[MB_HG], acc1[MB_HG];
#pragma unroll
    for (int hh = 0; hh < MB_HG; ++hh) acc0[hh] = acc1[hh] = 0.0f;
    if (tid < MB_HG) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    for (int s0 = 0; s0 < ns; s0 += MB_CH) {
        __syncthreads();
        if (tid < MB_CH) s_cell[tid] = s0 + tid < ns ? cl[s0 + tid] : -1;
        __syncthreads();
        for (int i = tid; i < MB_CH * KV / 4; i += blockDim.x) {
            const int s = i / (KV / 4), c4 = i - s * (KV / 4);
            const int cell = s_cell[s];
            ((uint2*) sL)[i] = cell < 0 ? make_uint2(0u, 0u)
                               : q8 ? lat8_h4(lat8_rec(lat, KV, cell), KV, c4)
                                    : ((const uint2*) (lat + (size_t) KV * cell))[c4];
        }
        __syncthreads();
        for (int s = 0; s < MB_CH; ++s) {
            float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float l = lat_f(sL[s * KV + lane + 32 * j]);
                a0 += q0[j] * l;
                a1 += q1[j] * l;
            }
            a0 = warp_sum(a0);
            a1 = warp_sum(a1);
            if (lane == 0) {
                const bool ok = s_cell[s] >= 0;
                sP[(2 * warp) * MB_CH + s] = ok ? a0 * scale : -INFINITY;
                sP[(2 * warp + 1) * MB_CH + s] = ok ? a1 * scale : -INFINITY;
            }
        }
        __syncthreads();
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int h = 2 * warp + hh;
            const float v = sP[h * MB_CH + lane];
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, warp_max(v));
            const float e = (v == -INFINITY) ? 0.0f : expf(v - m_new);
            const float l = warp_sum(e);
            sP[h * MB_CH + lane] = e;
            __syncwarp();
            if (lane == 0) {
                const float sc = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
                s_scale[h] = sc;
                s_l[h] = s_l[h] * sc + l;
                s_m[h] = m_new;
            }
        }
        __syncthreads();
#pragma unroll
        for (int hh = 0; hh < MB_HG; ++hh) {
            const float sc = s_scale[hh];
            acc0[hh] *= sc;
            acc1[hh] *= sc;
        }
        for (int s = 0; s < MB_CH; ++s) {
            const float l0 = lat_f(sL[s * KV + tid]), l1 = lat_f(sL[s * KV + tid + 256]);
#pragma unroll
            for (int hh = 0; hh < MB_HG; ++hh) {
                const float p = sP[hh * MB_CH + s];
                acc0[hh] += p * l0;
                acc1[hh] += p * l1;
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int hh = 0; hh < MB_HG; ++hh) {
        if (h0 + hh >= n_head) continue;
        const float L = s_l[hh];
        const float inv = L > 0.0f ? 1.0f / L : 0.0f;
        float* o = ctx + ((size_t) t * n_head + h0 + hh) * KV;
        o[tid] = acc0[hh] * inv;
        o[tid + 256] = acc1[hh] * inv;
    }
}

#if !defined(MAYA_USE_HIP)
// The same attention on the tensor cores (sm_70+): block = (token, 16 heads), 8 warps.  The token's cells are walked
// in chunks of 32: their latent rows go to FP16 in shared memory, the scores S = Q16 . L^T come from the tensor cores
// (two 16-cell tiles, the K = 512 split in four quarters across the warps and summed), the softmax is the online one
// above in F32, and the context O (F32, in shared memory) is rescaled and O += P . L (32 column tiles, 4 a warp).
// FP16 operands with F32 accumulation, as flash attention: the context is within ~1e-3 of the F32 kernel's.
// 91 KB of shared memory a block - more than Turing allows (64 KB): there the register variant below runs.
constexpr int TC_HG = 16, TC_CH = 32;
constexpr size_t kTcSmem = (size_t) TC_HG * 512 * 4 + (size_t) TC_HG * 512 * 2 + (size_t) TC_CH * 512 * 2 +
                           (size_t) 4 * TC_HG * TC_CH * 4 + (size_t) TC_HG * TC_CH * 2;
__global__ void __launch_bounds__(256) mla_attn_tc_kernel(const float* __restrict__ q_abs, const uint16_t* __restrict__ lat,
                                                          const int* __restrict__ cells_all,
                                                          const int* __restrict__ n_sel_arr, int n_sel_max, int n_head,
                                                          float scale, float* __restrict__ ctx, bool q8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    // Pascal (sm_6x): no tensor cores - mla_attn takes the F32 kernel there (major < 7), never this one
#else
    using namespace nvcuda;
    constexpr int KV = 512;
    extern __shared__ __align__(128) unsigned char tc_sm[];
    float* sO = (float*) tc_sm;                          // TC_HG x KV, F32
    __half* sQ = (__half*) (sO + TC_HG * KV);            // TC_HG x KV
    __half* sL = sQ + TC_HG * KV;                        // TC_CH x KV
    float* sPart = (float*) (sL + TC_CH * KV);           // 4 x TC_HG x TC_CH: the scores' K quarters
    __half* sP = (__half*) (sPart + 4 * TC_HG * TC_CH);  // TC_HG x TC_CH: exp(s - m)
    __shared__ float s_m[TC_HG], s_l[TC_HG], s_sc[TC_HG];
    __shared__ int s_cell[TC_CH];
    const int t = blockIdx.x, h0 = blockIdx.y * TC_HG, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t) t * n_sel_max;
    const float* qa = q_abs + ((size_t) t * n_head + h0) * KV;
    for (int i = tid; i < TC_HG * KV; i += blockDim.x) {
        sQ[i] = __float2half(qa[i]);
        sO[i] = 0.0f;
    }
    if (tid < TC_HG) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    // a chunk's latent rows travel through registers (32 rows x 64 uint4 = 8 a thread): the next chunk's loads are
    // issued before this chunk's arithmetic, so they arrive while it runs
    constexpr int PRE = TC_CH * (KV / 8) / 256;
    uint4 pre[PRE];
    const auto issue = [&](int c0) {
#pragma unroll
        for (int k = 0; k < PRE; ++k) {
            const int i = tid + k * 256, s = i / (KV / 8), c8 = i - s * (KV / 8);
            const int cell = c0 + s < ns ? cl[c0 + s] : -1;
            pre[k] = cell < 0 ? make_uint4(0u, 0u, 0u, 0u)
                     : q8 ? lat8_h8(lat8_rec(lat, KV, cell), KV, c8)
                          : ((const uint4*) (lat + (size_t) KV * cell))[c8];
        }
    };
    issue(0);
    for (int s0 = 0; s0 < ns; s0 += TC_CH) {
        __syncthreads();   // the previous chunk's product has read sL and sP
        if (tid < TC_CH) s_cell[tid] = s0 + tid < ns ? cl[s0 + tid] : -1;
#pragma unroll
        for (int k = 0; k < PRE; ++k) {
            const int i = tid + k * 256, s = i / (KV / 8), c8 = i - s * (KV / 8);
            ((uint4*) (sL + s * KV))[c8] = pre[k];
        }
        if (s0 + TC_CH < ns) issue(s0 + TC_CH);
        __syncthreads();
        {
            const int n0 = (warp & 1) * 16, kq = (warp >> 1) * (KV / 4);
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
#pragma unroll
            for (int k = 0; k < KV / 4; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
                wmma::load_matrix_sync(a, sQ + kq + k, KV);
                wmma::load_matrix_sync(b, sL + (size_t) n0 * KV + kq + k, KV);
                wmma::mma_sync(acc, a, b, acc);
            }
            wmma::store_matrix_sync(sPart + (warp >> 1) * TC_HG * TC_CH + n0, acc, TC_CH, wmma::mem_row_major);
        }
        __syncthreads();
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int h = 2 * warp + hh;
            float v = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) v += sPart[q * TC_HG * TC_CH + h * TC_CH + lane];
            v = s_cell[lane] >= 0 ? v * scale : -INFINITY;
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, warp_max(v));
            const float e = (v == -INFINITY) ? 0.0f : expf(v - m_new);
            const float l = warp_sum(e);
            sP[h * TC_CH + lane] = __float2half(e);
            if (lane == 0) {
                const float sc = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
                s_sc[h] = sc;
                s_l[h] = s_l[h] * sc + l;
                s_m[h] = m_new;
            }
        }
        __syncthreads();
        for (int i = tid; i < TC_HG * KV; i += blockDim.x) sO[i] *= s_sc[i / KV];
        __syncthreads();
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a0, a1;
            wmma::load_matrix_sync(a0, sP, TC_CH);
            wmma::load_matrix_sync(a1, sP + 16, TC_CH);
#pragma unroll
            for (int j = 0; j < KV / 16 / 8; ++j) {
                const int c0 = (warp * (KV / 16 / 8) + j) * 16;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b0, b1;
                wmma::load_matrix_sync(acc, sO + c0, KV, wmma::mem_row_major);
                wmma::load_matrix_sync(b0, sL + c0, KV);
                wmma::load_matrix_sync(b1, sL + 16 * KV + c0, KV);
                wmma::mma_sync(acc, a0, b0, acc);
                wmma::mma_sync(acc, a1, b1, acc);
                wmma::store_matrix_sync(sO + c0, acc, KV, wmma::mem_row_major);
            }
        }
    }
    __syncthreads();
    float* o = ctx + ((size_t) t * n_head + h0) * KV;
    for (int i = tid; i < TC_HG * KV; i += blockDim.x) {
        const float L = s_l[i / KV];
        o[i] = L > 0.0f ? sO[i] / L : 0.0f;
    }
#endif
}

// The same attention, two passes and 32 heads a block (DeepSeek-V4's prompt attention, glm_dsv4.cu rows_attn_tc): block
// = (token, 32 heads), 256 threads, tiles of 32 cells (their latent rows FP16 in shared memory, read once a pass for 32
// heads instead of 16).  Pass 1 the exact softmax max / sum per head; pass 2 P = exp(s - m) (FP16) . L straight into
// wmma accumulators - no per-chunk rescale of a context in shared memory - then / sum.  FP16 operands, F32 sums.
constexpr int T2_H = 32, T2_C = 32, T2_LD = 512 + 8, T2_CP = T2_C + 8;
constexpr int T2_RT = T2_H / 16, T2_KP = 8 / (2 * T2_RT), T2_KW = 512 / T2_KP;   // row tiles; score k-parts; width
constexpr int T2_CPT = T2_H * T2_C / 256, T2_TPH = T2_C / T2_CPT;               // softmax: columns a thread, threads a head
constexpr int T2_CT = 32 * T2_RT / 8;                                           // PV: output tiles a warp
constexpr size_t kT2Smem = (size_t) (T2_H + T2_C) * T2_LD * 2 + (size_t) T2_KP * T2_H * T2_C * 4 +
                           (size_t) T2_H * T2_CP * 2 + (size_t) 2 * T2_H * 4;
__global__ void __launch_bounds__(256) mla_attn_tc2_kernel(const float* __restrict__ q_abs, const uint16_t* __restrict__ lat,
                                                           const int* __restrict__ cells_all,
                                                           const int* __restrict__ n_sel_arr, int n_sel_max, int n_head,
                                                           float scale, float* __restrict__ ctx, bool q8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    // Pascal (sm_6x): no tensor cores - mla_attn takes the F32 kernel there (major < 7), never this one
#else
    using namespace nvcuda;
    constexpr int KV = 512;
    extern __shared__ __align__(128) unsigned char t2_sm[];
    __half* sq = (__half*) t2_sm;                           // T2_H x T2_LD
    __half* srow = sq + T2_H * T2_LD;                       // T2_C x T2_LD (the end: T2_H x 256 floats over it)
    float* spart = (float*) (srow + T2_C * T2_LD);          // T2_KP x T2_H x T2_C
    __half* sp16 = (__half*) (spart + T2_KP * T2_H * T2_C); // T2_H x T2_CP
    float* sm = (float*) (sp16 + T2_H * T2_CP);             // T2_H max
    float* sl = sm + T2_H;                                  // T2_H sums
    __shared__ int s_cell[T2_C];
    const int t = blockIdx.x, h0 = blockIdx.y * T2_H, tid = threadIdx.x, wp = tid >> 5;
    const int ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t) t * n_sel_max;
    const float* qa = q_abs + ((size_t) t * n_head + h0) * KV;
    for (int i = tid; i < T2_H * KV; i += 256) sq[(i / KV) * T2_LD + i % KV] = __float2half_rn(qa[i]);
    if (tid < T2_H) {
        sm[tid] = -INFINITY;
        sl[tid] = 0.0f;
    }
    const int st_c = wp & 1, st_r = (wp >> 1) % T2_RT, kp = wp / (2 * T2_RT);
    const int hh = tid / T2_TPH, c0 = (tid % T2_TPH) * T2_CPT;
    const int pr = wp % T2_RT, pc0 = (wp / T2_RT) * T2_CT;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> oacc[T2_CT];
#pragma unroll
    for (int i = 0; i < T2_CT; ++i) wmma::fill_fragment(oacc[i], 0.0f);
    for (int pass = 0; pass < 2; ++pass) {
        for (int i0 = 0; i0 < ns; i0 += T2_C) {
            __syncthreads();
            if (tid < T2_C) s_cell[tid] = i0 + tid < ns ? cl[i0 + tid] : -1;
            __syncthreads();
            for (int i = tid; i < T2_C * (KV / 8); i += 256) {
                const int rr = i / (KV / 8), c8 = i % (KV / 8), cell = s_cell[rr];
                const uint4 v = cell < 0 ? make_uint4(0u, 0u, 0u, 0u)
                                : q8      ? lat8_h8(lat8_rec(lat, KV, cell), KV, c8)
                                          : ((const uint4*) (lat + (size_t) KV * cell))[c8];
                *(uint4*) (srow + rr * T2_LD + c8 * 8) = v;
            }
            __syncthreads();
            {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> sacc;
                wmma::fill_fragment(sacc, 0.0f);
#pragma unroll
                for (int kk = 0; kk < T2_KW; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                    wmma::load_matrix_sync(fa, sq + st_r * 16 * T2_LD + kp * T2_KW + kk, T2_LD);
                    wmma::load_matrix_sync(fb, srow + st_c * 16 * T2_LD + kp * T2_KW + kk, T2_LD);
                    wmma::mma_sync(sacc, fa, fb, sacc);
                }
                wmma::store_matrix_sync(spart + kp * T2_H * T2_C + st_r * 16 * T2_C + st_c * 16, sacc, T2_C,
                                        wmma::mem_row_major);
            }
            __syncthreads();
            float sv[T2_CPT];
#pragma unroll
            for (int jj = 0; jj < T2_CPT; ++jj) {
                const int c = c0 + jj;
                float v = 0.0f;
#pragma unroll
                for (int pp = 0; pp < T2_KP; ++pp) v += spart[pp * T2_H * T2_C + hh * T2_C + c];
                sv[jj] = s_cell[c] >= 0 ? v * scale : -INFINITY;
            }
            if (pass == 0) {
                float mt = -INFINITY;
#pragma unroll
                for (int jj = 0; jj < T2_CPT; ++jj) mt = fmaxf(mt, sv[jj]);
#pragma unroll
                for (int o = T2_TPH / 2; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
                const float mo = sm[hh], mn = fmaxf(mo, mt);
                float ps = 0.0f;
                if (mn > -INFINITY)
#pragma unroll
                    for (int jj = 0; jj < T2_CPT; ++jj) ps += sv[jj] > -INFINITY ? expf(sv[jj] - mn) : 0.0f;
#pragma unroll
                for (int o = T2_TPH / 2; o > 0; o >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o);
                __syncwarp();
                if (tid % T2_TPH == 0 && mn > -INFINITY) {
                    sl[hh] = (mo > -INFINITY ? sl[hh] * expf(mo - mn) : 0.0f) + ps;
                    sm[hh] = mn;
                }
            } else {
                const float m = sm[hh];
#pragma unroll
                for (int jj = 0; jj < T2_CPT; ++jj)
                    sp16[hh * T2_CP + c0 + jj] = __float2half_rn(sv[jj] > -INFINITY ? expf(sv[jj] - m) : 0.0f);
                __syncthreads();
#pragma unroll
                for (int kk = 0; kk < T2_C; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                    wmma::load_matrix_sync(fa, sp16 + pr * 16 * T2_CP + kk, T2_CP);
#pragma unroll
                    for (int i = 0; i < T2_CT; ++i) {
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bv;
                        wmma::load_matrix_sync(bv, srow + kk * T2_LD + (pc0 + i) * 16, T2_LD);
                        wmma::mma_sync(oacc[i], fa, bv, oacc[i]);
                    }
                }
            }
        }
    }
    __syncthreads();
    // the end, in two halves of the 512 dims (T2_H x 256 floats over the cell tile)
    float* so = (float*) srow;
    for (int half = 0; half < 2; ++half) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < T2_CT; ++i) {
            const int col = (pc0 + i) * 16 - half * (KV / 2);
            if (col >= 0 && col < KV / 2)
                wmma::store_matrix_sync(so + pr * 16 * (KV / 2) + col, oacc[i], KV / 2, wmma::mem_row_major);
        }
        __syncthreads();
        for (int i = tid; i < T2_H * KV / 2; i += 256) {
            const int hl = i / (KV / 2), d = i % (KV / 2);
            const float L = sl[hl];
            ctx[((size_t) t * n_head + h0 + hl) * KV + half * (KV / 2) + d] = L > 0.0f ? so[hl * (KV / 2) + d] / L : 0.0f;
        }
    }
#endif
}

// The tc2 attention in ONE pass (Volta's default; MAYA_GLM_PREFILL_ATTN=tc2 runs tc2).  tc2 walks a token's cells
// twice - the gather and Q.K^T once for the softmax's max / sum and again for P - because a wmma accumulator's layout
// is not known on Volta, so O could not be rescaled in registers.  mma.sync.m8n8k4's is (the layout measured on a
// V100): here Q.K^T stays on wmma (into shared memory, as tc2), the online softmax keeps each head's max and sum and
// writes P (FP16) and the rescale factor, and P.V runs on mma.m8n8k4 with O in registers - warp w owns heads 16 (w & 1)
// .. +15 and dims 128 (w >> 1) .. +127 (8 groups of 16: 64 floats a lane), rescaled by its rows' factors each tile. The
// next tile's latent rows are read into registers while this one computes (Volta has no cp.async).  The design follows
// 1CatAI/1Cat-vLLM #1092 / #1125 (one pass, FP32 scores and softmax, FP16 operands, F32 sums); the code is this file's.
// Same block, tiles and shared memory as tc2: block = (token, 32 heads), 256 threads.
// The m8n8k4 layout (sm_70): a warp's 4 quad pairs qp = (L >> 2) & 3 each compute an 8 x 8 block - rows 8 (qp & 1) ..,
// columns 8 (qp >> 1) ..; A row 8 rb + (L & 3) + 4 (L >= 16) holds k 0..3; .row B: lane L holds k row L & 3, columns
// 4 (L >= 16) + i of its block; accumulator c[i]: row (L & 1) + (i & 2) + 4 (L >= 16), column (i & 4) + (L & 2) + (i & 1).
__device__ __forceinline__ void v7_mma884rr(float* c, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    (void) c, (void) a0, (void) a1, (void) b0, (void) b1;   // Pascal: never launched (major == 7 only)
#else
    asm volatile("mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
                 "{%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#endif
}
constexpr size_t kV7Smem = kT2Smem + (size_t) T2_H * 4;   // tc2's, and the heads' rescale factors
// SPLIT (the decode, mla_decode_v70): one token's cells in splits of cblk, block (split, 32 heads) - its context
// unnormalised and its heads' max and sum go to part[split][head][KV + 2] for mla_dec_combine_kernel (n_sel_max is the
// token's cell count, n_sel_arr unused); else the prompt's block (token, 32 heads) over all its cells
template <bool SPLIT>
__global__ void __launch_bounds__(256, 1) mla_attn_v70_kernel(const float* __restrict__ q_abs,
                                                              const uint16_t* __restrict__ lat,
                                                              const int* __restrict__ cells_all,
                                                              const int* __restrict__ n_sel_arr, int n_sel_max,
                                                              int n_head, float scale, float* __restrict__ ctx, bool q8,
                                                              int cblk = 0, float* __restrict__ part = nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    // Pascal (sm_6x): no tensor cores - mla_attn launches this on Volta only
#else
    using namespace nvcuda;
    constexpr int KV = 512, RPT = T2_C * (KV / 8) / 256;   // a tile's 16-byte row pieces a thread
    static_assert(T2_H == 32 && T2_C == 32 && T2_KP == 2 && T2_TPH == 8 && T2_CPT == 4, "the v70 roles assume tc2's tiles");
    extern __shared__ __align__(128) unsigned char v7_sm[];
    __half* sq = (__half*) v7_sm;                           // T2_H x T2_LD
    __half* srow = sq + T2_H * T2_LD;                       // T2_C x T2_LD
    float* spart = (float*) (srow + T2_C * T2_LD);          // T2_KP x T2_H x T2_C
    __half* sp16 = (__half*) (spart + T2_KP * T2_H * T2_C); // T2_H x T2_CP
    float* sm = (float*) (sp16 + T2_H * T2_CP);             // T2_H max
    float* sl = sm + T2_H;                                  // T2_H sums
    float* sc = sl + T2_H;                                  // T2_H this tile's rescale
    __shared__ int s_cell[T2_C];
    const int t = SPLIT ? 0 : blockIdx.x, h0 = blockIdx.y * T2_H, tid = threadIdx.x, wp = tid >> 5, L = tid & 31;
    // the cells [cb0, ns) of the token: all of them, or the split's
    const int cb0 = SPLIT ? blockIdx.x * cblk : 0;
    const int ns = SPLIT ? min(n_sel_max, cb0 + cblk) : n_sel_arr[t];
    const int* cl = cells_all + (size_t) t * n_sel_max;
    const float* qa = q_abs + ((size_t) t * n_head + h0) * KV;
    for (int i = tid; i < T2_H * KV; i += 256) sq[(i / KV) * T2_LD + i % KV] = __float2half_rn(qa[i]);
    if (tid < T2_H) {
        sm[tid] = -INFINITY;
        sl[tid] = 0.0f;
    }
    // Q.K^T roles (tc2's): score tile (st_r, st_c), k-part kp
    const int st_c = wp & 1, st_r = (wp >> 1) & 1, kp = wp >> 2;
    // softmax roles: head hh, its columns c0 .. c0 + 3
    const int hh = tid / T2_TPH, c0 = (tid % T2_TPH) * T2_CPT;
    // P.V roles: the warp's 16 heads (pr) and 128 dims (cbase); the lane's quad pair (rb, cb), j, hi
    const int pr = wp & 1, cbase = (wp >> 1) * 128;
    const int j = L & 3, hi = L >> 4, qp = (L >> 2) & 3, rb = qp & 1, cb = qp >> 1;
    const int ra = 8 * rb + (L & 1) + 4 * hi;   // the lane's accumulator rows ra, ra + 2 of the warp's 16
    float o[8][8];
#pragma unroll
    for (int g = 0; g < 8; ++g)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[g][i] = 0.0f;
    uint4 pre[RPT];
    const auto fetch = [&](int i0) {
#pragma unroll
        for (int r = 0; r < RPT; ++r) {
            const int i = tid + 256 * r, rr = i / (KV / 8), c8 = i % (KV / 8);
            const int cell = i0 + rr < ns ? cl[i0 + rr] : -1;
            pre[r] = cell < 0 ? make_uint4(0u, 0u, 0u, 0u)
                     : q8      ? lat8_h8(lat8_rec(lat, KV, cell), KV, c8)
                               : ((const uint4*) (lat + (size_t) KV * cell))[c8];
        }
    };
    if (ns > cb0) fetch(cb0);
    for (int i0 = cb0; i0 < ns; i0 += T2_C) {
        __syncthreads();   // (the last tile's P.V has read srow and sp16)
#pragma unroll
        for (int r = 0; r < RPT; ++r) {
            const int i = tid + 256 * r, rr = i / (KV / 8), c8 = i % (KV / 8);
            *(uint4*) (srow + rr * T2_LD + c8 * 8) = pre[r];
        }
        if (tid < T2_C) s_cell[tid] = i0 + tid < ns ? cl[i0 + tid] : -1;
        __syncthreads();
        if (i0 + T2_C < ns) fetch(i0 + T2_C);   // in flight while this tile computes
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> sacc;
            wmma::fill_fragment(sacc, 0.0f);
#pragma unroll
            for (int kk = 0; kk < T2_KW; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, sq + st_r * 16 * T2_LD + kp * T2_KW + kk, T2_LD);
                wmma::load_matrix_sync(fb, srow + st_c * 16 * T2_LD + kp * T2_KW + kk, T2_LD);
                wmma::mma_sync(sacc, fa, fb, sacc);
            }
            wmma::store_matrix_sync(spart + kp * T2_H * T2_C + st_r * 16 * T2_C + st_c * 16, sacc, T2_C,
                                    wmma::mem_row_major);
        }
        __syncthreads();
        {
            float sv[T2_CPT];
            float mt = -INFINITY;
#pragma unroll
            for (int jj = 0; jj < T2_CPT; ++jj) {
                const int c = c0 + jj;
                const float v = spart[hh * T2_C + c] + spart[T2_H * T2_C + hh * T2_C + c];
                sv[jj] = s_cell[c] >= 0 ? v * scale : -INFINITY;
                mt = fmaxf(mt, sv[jj]);
            }
#pragma unroll
            for (int x = T2_TPH / 2; x > 0; x >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, x));
            const float mo = sm[hh], mn = fmaxf(mo, mt);
            float ps = 0.0f;
#pragma unroll
            for (int jj = 0; jj < T2_CPT; ++jj) {
                const float p = sv[jj] > -INFINITY ? expf(sv[jj] - mn) : 0.0f;
                ps += p;
                sp16[hh * T2_CP + c0 + jj] = __float2half_rn(p);
            }
#pragma unroll
            for (int x = T2_TPH / 2; x > 0; x >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, x);
            __syncwarp();
            if (tid % T2_TPH == 0) {
                const float corr = mo > -INFINITY ? expf(mo - mn) : 0.0f;
                sl[hh] = sl[hh] * corr + ps;
                sm[hh] = mn;
                sc[hh] = corr;
            }
        }
        __syncthreads();
        // O = O * corr + P V: A = P's row (16 pr +) 8 rb + j + 4 hi, cells 4 st ..; B (.row) = the latent row 4 st + j,
        // dims cbase + 16 g + 8 cb + 4 hi ..
        {
            const float k0 = sc[pr * 16 + ra], k1 = sc[pr * 16 + ra + 2];
#pragma unroll
            for (int g = 0; g < 8; ++g)
#pragma unroll
                for (int i = 0; i < 8; ++i) o[g][i] *= ((i >> 1) & 1) ? k1 : k0;
#pragma unroll
            for (int st = 0; st < T2_C / 4; ++st) {
                const uint2 a = *(const uint2*) (sp16 + (pr * 16 + 8 * rb + j + 4 * hi) * T2_CP + 4 * st);
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const uint2 b = *(const uint2*) (srow + (4 * st + j) * T2_LD + cbase + 16 * g + 8 * cb + 4 * hi);
                    v7_mma884rr(o[g], a.x, a.y, b.x, b.y);
                }
            }
        }
    }
    __syncthreads();
    if constexpr (SPLIT) {   // the split's partial: the context as summed (unnormalised), then each head's max and sum
#pragma unroll
        for (int x = 0; x < 2; ++x) {
            const int hl = pr * 16 + ra + 2 * x;
            float* orow = part + ((size_t) blockIdx.x * n_head + h0 + hl) * (KV + 2) + cbase;
#pragma unroll
            for (int g = 0; g < 8; ++g)
#pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    if (((i >> 1) & 1) != x) continue;
                    orow[16 * g + 8 * cb + (i & 4) + (L & 2)] = o[g][i];
                    orow[16 * g + 8 * cb + (i & 4) + (L & 2) + 1] = o[g][i + 1];
                }
        }
        if (tid < T2_H) {
            float* ph = part + ((size_t) blockIdx.x * n_head + h0 + tid) * (KV + 2);
            ph[KV] = sm[tid];
            ph[KV + 1] = sl[tid];
        }
    } else {
#pragma unroll
        for (int x = 0; x < 2; ++x) {
            const int hl = pr * 16 + ra + 2 * x;
            const float Ls = sl[hl];
            const float inv = Ls > 0.0f ? 1.0f / Ls : 0.0f;
            float* orow = ctx + ((size_t) t * n_head + h0 + hl) * KV + cbase;
#pragma unroll
            for (int g = 0; g < 8; ++g)
#pragma unroll
                for (int i = 0; i < 8; i += 2) {
                    if (((i >> 1) & 1) != x) continue;
                    *(float2*) (orow + 16 * g + 8 * cb + (i & 4) + (L & 2)) =
                        make_float2(o[g][i] * inv, o[g][i + 1] * inv);
                }
        }
    }
#endif
}

// mla_decode_v70's merge of its splits' partials: a block per (head, 128 columns), the splits' weights once into shared
// memory (exp(m_split - M)), then one coalesced pass over the splits' rows; ctx = sum w O / sum w l
__global__ void __launch_bounds__(128) mla_dec_combine_kernel(const float* __restrict__ part, int n_split, int n_head,
                                                              float* __restrict__ ctx) {
    constexpr int KV = 512;
    __shared__ float s_w[64];
    __shared__ float s_L;
    const int h = blockIdx.x, tid = threadIdx.x;
    const size_t st = (size_t) n_head * (KV + 2);
    const float* ph = part + (size_t) h * (KV + 2);
    if (tid < 32) {
        float M = -INFINITY;
        for (int b = tid; b < n_split; b += 32) M = fmaxf(M, ph[b * st + KV]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
        float Lsum = 0.0f;
        for (int b = tid; b < n_split; b += 32) {
            const float mb = ph[b * st + KV];
            const float w = mb == -INFINITY ? 0.0f : expf(mb - M);
            s_w[b] = w;
            Lsum += w * ph[b * st + KV + 1];
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) Lsum += __shfl_xor_sync(0xffffffffu, Lsum, o);
        if (tid == 0) s_L = Lsum;
    }
    __syncthreads();
    const float invL = s_L > 0.0f ? 1.0f / s_L : 0.0f;
    const int c = blockIdx.y * 128 + tid;
    float acc = 0.0f;
#pragma unroll 8
    for (int b = 0; b < n_split; ++b) acc += s_w[b] * ph[b * st + c];
    ctx[(size_t) KV * h + c] = acc * invL;
}

// the batched rows' v70 attention (glmf's mla_attend_rows on Volta): a row's partial slots, as glm_fast's MLA_NC, so
// the rows' partials buffer (mla_rows_part_floats) is this kernel's own
constexpr int kV7NC = 16;
// a row's cells a slot: whole 32-cell tiles, at most kV7NC slots - a function of the row's cell count alone, so a row's
// sums are the same whichever rows share its launch (mla_cblk's rule, the v70 tile instead of the mma chunk)
__host__ __device__ __forceinline__ int v7_rblk(int n_sel) {
    const int tiles = (n_sel + T2_C - 1) / T2_C;
    return T2_C * max(1, (tiles + kV7NC - 1) / kV7NC);   // (the CUDA max: std::max miscompiles on the device)
}
// a launch's rows, as glm_fast's MlaToks: each row's own cell count, latent cache and selected cells (rows of different
// conversations: a streamed layer's slot rows)
constexpr int kV7RTok = 8;   // as glmf::kMlaTokMax
struct MlaV7Rows {
    int n_sel[kV7RTok];
    const uint16_t* lat[kV7RTok];
    const int* cells[kV7RTok];
};
// mla_attn_v70_kernel<true>'s arithmetic with the row axis of glm_fast's mla_split_mma_kernel: a block (slot, 32 heads,
// row) over that row's cells [blockIdx.x * rblk, + rblk), its partial to part[(row * kV7NC + slot)][head] (the rows'
// layout glm_fast.cu merges), merged by mla_dec_combine_rows_v70 below
__global__ void __launch_bounds__(256, 1) mla_attn_rows_v70_kernel(const float* __restrict__ q_abs, int64_t q_stride,
                                                                   MlaV7Rows rt, int n_head, float scale,
                                                                   float* __restrict__ part, bool q8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    // Pascal (sm_6x): no tensor cores - the rows' v70 path runs on Volta only
#else
    using namespace nvcuda;
    constexpr int KV = 512, RPT = T2_C * (KV / 8) / 256;   // a tile's 16-byte row pieces a thread
    static_assert(T2_H == 32 && T2_C == 32 && T2_KP == 2 && T2_TPH == 8 && T2_CPT == 4, "the v70 roles assume tc2's tiles");
    extern __shared__ __align__(128) unsigned char v7_sm[];
    __half* sq = (__half*) v7_sm;                           // T2_H x T2_LD
    __half* srow = sq + T2_H * T2_LD;                       // T2_C x T2_LD
    float* spart = (float*) (srow + T2_C * T2_LD);          // T2_KP x T2_H x T2_C
    __half* sp16 = (__half*) (spart + T2_KP * T2_H * T2_C); // T2_H x T2_CP
    float* sm = (float*) (sp16 + T2_H * T2_CP);             // T2_H max
    float* sl = sm + T2_H;                                  // T2_H sums
    float* sc = sl + T2_H;                                  // T2_H this tile's rescale
    __shared__ int s_cell[T2_C];
    const int tk = blockIdx.z, h0 = blockIdx.y * T2_H, tid = threadIdx.x, wp = tid >> 5, L = tid & 31;
    const int n_sel = rt.n_sel[tk], cblk = v7_rblk(n_sel);
    // the cells [cb0, ns) of this row: the slot's
    const int cb0 = blockIdx.x * cblk;
    if (cb0 >= n_sel) return;   // (an empty slot: the combine reads only this row's n_chunks slots)
    const int ns = min(n_sel, cb0 + cblk);
    const int* cl = rt.cells[tk];
    const uint16_t* lat = rt.lat[tk];
    const float* qa = q_abs + (size_t) tk * q_stride + (size_t) h0 * KV;
    for (int i = tid; i < T2_H * KV; i += 256) sq[(i / KV) * T2_LD + i % KV] = __float2half_rn(qa[i]);
    if (tid < T2_H) {
        sm[tid] = -INFINITY;
        sl[tid] = 0.0f;
    }
    // Q.K^T roles (tc2's): score tile (st_r, st_c), k-part kp
    const int st_c = wp & 1, st_r = (wp >> 1) & 1, kp = wp >> 2;
    // softmax roles: head hh, its columns c0 .. c0 + 3
    const int hh = tid / T2_TPH, c0 = (tid % T2_TPH) * T2_CPT;
    // P.V roles: the warp's 16 heads (pr) and 128 dims (cbase); the lane's quad pair (rb, cb), j, hi
    const int pr = wp & 1, cbase = (wp >> 1) * 128;
    const int j = L & 3, hi = L >> 4, qp = (L >> 2) & 3, rb = qp & 1, cb = qp >> 1;
    const int ra = 8 * rb + (L & 1) + 4 * hi;   // the lane's accumulator rows ra, ra + 2 of the warp's 16
    float o[8][8];
#pragma unroll
    for (int g = 0; g < 8; ++g)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[g][i] = 0.0f;
    uint4 pre[RPT];
    const auto fetch = [&](int i0) {
#pragma unroll
        for (int r = 0; r < RPT; ++r) {
            const int i = tid + 256 * r, rr = i / (KV / 8), c8 = i % (KV / 8);
            const int cell = i0 + rr < ns ? cl[i0 + rr] : -1;
            pre[r] = cell < 0 ? make_uint4(0u, 0u, 0u, 0u)
                     : q8      ? lat8_h8(lat8_rec(lat, KV, cell), KV, c8)
                               : ((const uint4*) (lat + (size_t) KV * cell))[c8];
        }
    };
    if (ns > cb0) fetch(cb0);
    for (int i0 = cb0; i0 < ns; i0 += T2_C) {
        __syncthreads();   // (the last tile's P.V has read srow and sp16)
#pragma unroll
        for (int r = 0; r < RPT; ++r) {
            const int i = tid + 256 * r, rr = i / (KV / 8), c8 = i % (KV / 8);
            *(uint4*) (srow + rr * T2_LD + c8 * 8) = pre[r];
        }
        if (tid < T2_C) s_cell[tid] = i0 + tid < ns ? cl[i0 + tid] : -1;
        __syncthreads();
        if (i0 + T2_C < ns) fetch(i0 + T2_C);   // in flight while this tile computes
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> sacc;
            wmma::fill_fragment(sacc, 0.0f);
#pragma unroll
            for (int kk = 0; kk < T2_KW; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, sq + st_r * 16 * T2_LD + kp * T2_KW + kk, T2_LD);
                wmma::load_matrix_sync(fb, srow + st_c * 16 * T2_LD + kp * T2_KW + kk, T2_LD);
                wmma::mma_sync(sacc, fa, fb, sacc);
            }
            wmma::store_matrix_sync(spart + kp * T2_H * T2_C + st_r * 16 * T2_C + st_c * 16, sacc, T2_C,
                                    wmma::mem_row_major);
        }
        __syncthreads();
        {
            float sv[T2_CPT];
            float mt = -INFINITY;
#pragma unroll
            for (int jj = 0; jj < T2_CPT; ++jj) {
                const int c = c0 + jj;
                const float v = spart[hh * T2_C + c] + spart[T2_H * T2_C + hh * T2_C + c];
                sv[jj] = s_cell[c] >= 0 ? v * scale : -INFINITY;
                mt = fmaxf(mt, sv[jj]);
            }
#pragma unroll
            for (int x = T2_TPH / 2; x > 0; x >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, x));
            const float mo = sm[hh], mn = fmaxf(mo, mt);
            float ps = 0.0f;
#pragma unroll
            for (int jj = 0; jj < T2_CPT; ++jj) {
                const float p = sv[jj] > -INFINITY ? expf(sv[jj] - mn) : 0.0f;
                ps += p;
                sp16[hh * T2_CP + c0 + jj] = __float2half_rn(p);
            }
#pragma unroll
            for (int x = T2_TPH / 2; x > 0; x >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, x);
            __syncwarp();
            if (tid % T2_TPH == 0) {
                const float corr = mo > -INFINITY ? expf(mo - mn) : 0.0f;
                sl[hh] = sl[hh] * corr + ps;
                sm[hh] = mn;
                sc[hh] = corr;
            }
        }
        __syncthreads();
        // O = O * corr + P V: A = P's row (16 pr +) 8 rb + j + 4 hi, cells 4 st ..; B (.row) = the latent row 4 st + j,
        // dims cbase + 16 g + 8 cb + 4 hi ..
        {
            const float k0 = sc[pr * 16 + ra], k1 = sc[pr * 16 + ra + 2];
#pragma unroll
            for (int g = 0; g < 8; ++g)
#pragma unroll
                for (int i = 0; i < 8; ++i) o[g][i] *= ((i >> 1) & 1) ? k1 : k0;
#pragma unroll
            for (int st = 0; st < T2_C / 4; ++st) {
                const uint2 a = *(const uint2*) (sp16 + (pr * 16 + 8 * rb + j + 4 * hi) * T2_CP + 4 * st);
#pragma unroll
                for (int g = 0; g < 8; ++g) {
                    const uint2 b = *(const uint2*) (srow + (4 * st + j) * T2_LD + cbase + 16 * g + 8 * cb + 4 * hi);
                    v7_mma884rr(o[g], a.x, a.y, b.x, b.y);
                }
            }
        }
    }
    __syncthreads();
    // the slot's partial: the context as summed (unnormalised), then each head's max and sum - part's rows layout
    // (row * kV7NC + slot) * n_head + head, as glm_fast's mla_split_mma_kernel writes it
#pragma unroll
    for (int x = 0; x < 2; ++x) {
        const int hl = pr * 16 + ra + 2 * x;
        float* orow = part + (((size_t) tk * kV7NC + blockIdx.x) * n_head + h0 + hl) * (KV + 2) + cbase;
#pragma unroll
        for (int g = 0; g < 8; ++g)
#pragma unroll
            for (int i = 0; i < 8; i += 2) {
                if (((i >> 1) & 1) != x) continue;
                orow[16 * g + 8 * cb + (i & 4) + (L & 2)] = o[g][i];
                orow[16 * g + 8 * cb + (i & 4) + (L & 2) + 1] = o[g][i + 1];
            }
    }
    if (tid < T2_H) {
        float* ph = part + (((size_t) tk * kV7NC + blockIdx.x) * n_head + h0 + tid) * (KV + 2);
        ph[KV] = sm[tid];
        ph[KV + 1] = sl[tid];
    }
#endif
}

// the rows' merge (mla_dec_combine_kernel with the row axis): a block per (head, 128 columns, row), this row's
// slots' weights once into shared memory, then one coalesced pass over them; ctx = sum w O / sum w l
__global__ void __launch_bounds__(128) mla_dec_combine_rows_v70(const float* __restrict__ part, MlaV7Rows rt, int n_head,
                                                                float* __restrict__ ctx, int64_t ctx_stride) {
    constexpr int KV = 512;
    __shared__ float s_w[64];
    __shared__ float s_L;
    const int h = blockIdx.x, tk = blockIdx.z, tid = threadIdx.x;
    const int n_split = (rt.n_sel[tk] + v7_rblk(rt.n_sel[tk]) - 1) / v7_rblk(rt.n_sel[tk]);
    const size_t st = (size_t) n_head * (KV + 2);
    const float* ph = part + (size_t) tk * kV7NC * st + (size_t) h * (KV + 2);
    if (tid < 32) {
        float M = -INFINITY;
        for (int b = tid; b < n_split; b += 32) M = fmaxf(M, ph[b * st + KV]);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
        float Lsum = 0.0f;
        for (int b = tid; b < n_split; b += 32) {
            const float mb = ph[b * st + KV];
            const float w = mb == -INFINITY ? 0.0f : expf(mb - M);
            s_w[b] = w;
            Lsum += w * ph[b * st + KV + 1];
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) Lsum += __shfl_xor_sync(0xffffffffu, Lsum, o);
        if (tid == 0) s_L = Lsum;
    }
    __syncthreads();
    const float invL = s_L > 0.0f ? 1.0f / s_L : 0.0f;
    const int c = blockIdx.y * 128 + tid;
    float acc = 0.0f;
#pragma unroll 8
    for (int b = 0; b < n_split; ++b) acc += s_w[b] * ph[b * st + c];
    ctx[(size_t) tk * ctx_stride + (size_t) KV * h + c] = acc * invL;
}

// The same tensor-core attention with the context O in the wmma accumulator registers (four 16-wide column tiles a
// warp) instead of shared memory: 58368 bytes a block, so Turing (64 KB) runs it - by @dummerjindabin (#10).  The
// per-chunk rescale multiplies the fragments' elements by their rows, which assumes the sm_75+ accumulator layout
// (lane l holds rows l/4 and l/4 + 8); Volta's differs (a V100 measured rel L2 0.8-7.9 against the F32 kernel), so
// mla_attn picks it only where the shared-memory kernel does not fit, or with MAYA_GLM_PREFILL_ATTN=tcreg.
constexpr size_t kTcRegSmem = (size_t) TC_HG * 512 * 2 + (size_t) TC_CH * 512 * 2 +
                              (size_t) 4 * TC_HG * TC_CH * 4 + (size_t) TC_HG * TC_CH * 2;
__global__ void __launch_bounds__(256) mla_attn_tc_reg_kernel(const float* __restrict__ q_abs, const uint16_t* __restrict__ lat,
                                                              const int* __restrict__ cells_all,
                                                              const int* __restrict__ n_sel_arr, int n_sel_max, int n_head,
                                                              float scale, float* __restrict__ ctx, bool q8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    // Pascal (sm_6x): no tensor cores - never picked there (it needs sm_75's fragment layout)
#else
    using namespace nvcuda;
    constexpr int KV = 512;
    extern __shared__ __align__(128) unsigned char tc_sm[];
    __half* sQ = (__half*) tc_sm;                        // TC_HG x KV
    __half* sL = sQ + TC_HG * KV;                        // TC_CH x KV
    float* sPart = (float*) (sL + TC_CH * KV);           // 4 x TC_HG x TC_CH: the scores' K quarters
    __half* sP = (__half*) (sPart + 4 * TC_HG * TC_CH);  // TC_HG x TC_CH: exp(s - m)
    __shared__ float s_m[TC_HG], s_l[TC_HG], s_sc[TC_HG];
    __shared__ int s_cell[TC_CH];
    const int t = blockIdx.x, h0 = blockIdx.y * TC_HG, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t) t * n_sel_max;
    const float* qa = q_abs + ((size_t) t * n_head + h0) * KV;
    for (int i = tid; i < TC_HG * KV; i += blockDim.x) sQ[i] = __float2half(qa[i]);
    // the context O: four 16-wide column tiles a warp, held in registers for the whole cell walk
    constexpr int TC_OT = KV / 16 / 8;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> accO[TC_OT];
#pragma unroll
    for (int j = 0; j < TC_OT; ++j) wmma::fill_fragment(accO[j], 0.0f);
    if (tid < TC_HG) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    // a chunk's latent rows travel through registers (32 rows x 64 uint4 = 8 a thread): the next chunk's loads are
    // issued before this chunk's arithmetic, so they arrive while it runs
    constexpr int PRE = TC_CH * (KV / 8) / 256;
    uint4 pre[PRE];
    const auto issue = [&](int c0) {
#pragma unroll
        for (int k = 0; k < PRE; ++k) {
            const int i = tid + k * 256, s = i / (KV / 8), c8 = i - s * (KV / 8);
            const int cell = c0 + s < ns ? cl[c0 + s] : -1;
            pre[k] = cell < 0 ? make_uint4(0u, 0u, 0u, 0u)
                     : q8 ? lat8_h8(lat8_rec(lat, KV, cell), KV, c8)
                          : ((const uint4*) (lat + (size_t) KV * cell))[c8];
        }
    };
    issue(0);
    for (int s0 = 0; s0 < ns; s0 += TC_CH) {
        __syncthreads();   // the previous chunk's product has read sL and sP
        if (tid < TC_CH) s_cell[tid] = s0 + tid < ns ? cl[s0 + tid] : -1;
#pragma unroll
        for (int k = 0; k < PRE; ++k) {
            const int i = tid + k * 256, s = i / (KV / 8), c8 = i - s * (KV / 8);
            ((uint4*) (sL + s * KV))[c8] = pre[k];
        }
        if (s0 + TC_CH < ns) issue(s0 + TC_CH);
        __syncthreads();
        {
            const int n0 = (warp & 1) * 16, kq = (warp >> 1) * (KV / 4);
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
#pragma unroll
            for (int k = 0; k < KV / 4; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
                wmma::load_matrix_sync(a, sQ + kq + k, KV);
                wmma::load_matrix_sync(b, sL + (size_t) n0 * KV + kq + k, KV);
                wmma::mma_sync(acc, a, b, acc);
            }
            wmma::store_matrix_sync(sPart + (warp >> 1) * TC_HG * TC_CH + n0, acc, TC_CH, wmma::mem_row_major);
        }
        __syncthreads();
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int h = 2 * warp + hh;
            float v = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) v += sPart[q * TC_HG * TC_CH + h * TC_CH + lane];
            v = s_cell[lane] >= 0 ? v * scale : -INFINITY;
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, warp_max(v));
            const float e = (v == -INFINITY) ? 0.0f : expf(v - m_new);
            const float l = warp_sum(e);
            sP[h * TC_CH + lane] = __float2half(e);
            if (lane == 0) {
                const float sc = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
                s_sc[h] = sc;
                s_l[h] = s_l[h] * sc + l;
                s_m[h] = m_new;
            }
        }
        __syncthreads();
        // rescale the register context by this chunk's factor: lane l holds rows (l>>2) and (l>>2)+8
        {
            const int grp = lane >> 2;
            const float lo = s_sc[grp], hi = s_sc[grp + 8];
#pragma unroll
            for (int j = 0; j < TC_OT; ++j) {
                float* x = accO[j].x;
                x[0] *= lo; x[1] *= lo; x[4] *= lo; x[5] *= lo;
                x[2] *= hi; x[3] *= hi; x[6] *= hi; x[7] *= hi;
            }
        }
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a0, a1;
            wmma::load_matrix_sync(a0, sP, TC_CH);
            wmma::load_matrix_sync(a1, sP + 16, TC_CH);
#pragma unroll
            for (int j = 0; j < TC_OT; ++j) {
                const int c0 = (warp * TC_OT + j) * 16;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b0, b1;
                wmma::load_matrix_sync(b0, sL + c0, KV);
                wmma::load_matrix_sync(b1, sL + 16 * KV + c0, KV);
                wmma::mma_sync(accO[j], a0, b0, accO[j]);
                wmma::mma_sync(accO[j], a1, b1, accO[j]);
            }
        }
    }
    float* o = ctx + ((size_t) t * n_head + h0) * KV;
#pragma unroll
    for (int j = 0; j < TC_OT; ++j) {
        const int c0 = (warp * TC_OT + j) * 16;
        wmma::store_matrix_sync(o + c0, accO[j], KV, wmma::mem_row_major);
    }
    __syncthreads();   // every warp's tiles must be in ctx before the row normalization reads them
    for (int i = tid; i < TC_HG * KV; i += blockDim.x) {
        const float L = s_l[i / KV];
        o[i] = L > 0.0f ? o[i] / L : 0.0f;
    }
#endif
}

// The same attention on Ampere and newer (sm_80+: mma.sync m16n8k16 and ldmatrix), FlashAttention-2 style: block =
// (token, 32 heads), 8 warps.  The 32 heads' queries and each tile of 32 selected latent rows sit in shared memory as
// FP16 (rows padded by 16 bytes: the ldmatrix row addresses then fall in distinct banks); S = Q . L^T and O += P . L
// run as mma.sync with F32 accumulators and O in registers (72 KB of shared memory a block); each gathered latent
// tile serves twice the heads of the kernel above.  The softmax is online per head row, its rescale applied to the O
// fragments (m16n8's C layout: a thread's rows are lane / 4 and lane / 4 + 8).  The absorbed queries are not bounded,
// so each head's row is scaled by a power of two to a largest magnitude near 2^14 (exact; undone on its scores) -
// FP16's mantissa then keeps the result within ~1e-3 of the F32 kernel (rel L2 1.1e-4 over a 7.8K-token prompt).
// RTX 3090, one GPU: prompts of 14.8K / 26.6K tokens 674 / 832 tok/s with the 91 KB kernel, 759 / 966 with this.
constexpr int MT_H = 32, MT_C = 32, MT_KV = 512, MT_LD = MT_KV + 8;   // heads, cells a tile, latent, padded row (fp16)

// ldmatrix needs sm_75 and this mma sm_80: below sm_80 (a build for Volta or Turing) the helpers compile to nothing -
// mla_attn picks this kernel only on Ampere and newer
__device__ __forceinline__ void mt_ldsm_x4_addr(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, unsigned a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
#else
    (void) a; r0 = r1 = r2 = r3 = 0u;
#endif
}
__device__ __forceinline__ void mt_ldsm_x2_addr(uint32_t& r0, uint32_t& r1, unsigned a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
#else
    (void) a; r0 = r1 = 0u;
#endif
}
__device__ __forceinline__ void mt_ldsm_x2_t_addr(uint32_t& r0, uint32_t& r1, unsigned a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
#else
    (void) a; r0 = r1 = 0u;
#endif
}
__device__ __forceinline__ void mt_ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    mt_ldsm_x4_addr(r0, r1, r2, r3, (unsigned) __cvta_generic_to_shared(p));
#else
    (void) p; r0 = r1 = r2 = r3 = 0u;
#endif
}
__device__ __forceinline__ void mt_ldsm_x2(uint32_t& r0, uint32_t& r1, const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    mt_ldsm_x2_addr(r0, r1, (unsigned) __cvta_generic_to_shared(p));
#else
    (void) p; r0 = r1 = 0u;
#endif
}
__device__ __forceinline__ void mt_ldsm_x2_t(uint32_t& r0, uint32_t& r1, const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    mt_ldsm_x2_t_addr(r0, r1, (unsigned) __cvta_generic_to_shared(p));
#else
    (void) p; r0 = r1 = 0u;
#endif
}
__device__ __forceinline__ void mt_mma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                       uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void mt_mma_f16(uint32_t* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                           uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void mt_acc_add_f16(float* acc, const uint32_t* p16) {
    const __half2 h0 = *reinterpret_cast<const __half2*>(&p16[0]);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&p16[1]);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    acc[0] += f0.x; acc[1] += f0.y;
    acc[2] += f1.x; acc[3] += f1.y;
}

constexpr size_t kMtSmem = ((size_t) (MT_H + MT_C) * MT_LD + (size_t) MT_H * (MT_C + 8)) * sizeof(__half) +
                           (size_t) MT_H * MT_C * sizeof(float);
__global__ void __launch_bounds__(256) mla_attn_mma_kernel(const float* __restrict__ q_abs,
                                                           const uint16_t* __restrict__ lat,
                                                           const int* __restrict__ cells_all,
                                                           const int* __restrict__ n_sel_arr, int n_sel_max, int n_head,
                                                           float scale, float* __restrict__ ctx, bool q8) {
    extern __shared__ __align__(16) unsigned char mt_sm[];
    __half* sQ = (__half*) mt_sm;                 // MT_H x MT_LD
    __half* sL = sQ + MT_H * MT_LD;               // MT_C x MT_LD
    __half* sP = sL + MT_C * MT_LD;               // MT_H x (MT_C + 8)
    float* sS = (float*) (sP + MT_H * (MT_C + 8));              // MT_H x MT_C
    __shared__ float s_m[MT_H], s_l[MT_H], s_sc[MT_H], s_qs[MT_H];
    __shared__ int s_cell[MT_C];
    const int t = blockIdx.x, h0 = blockIdx.y * MT_H, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t) t * n_sel_max;
    // the 32 heads' queries -> FP16, each row scaled by 2^e to a largest magnitude in [2^13, 2^14) (warp w: rows 4w..)
    for (int rr = 0; rr < MT_H / 8; ++rr) {
        const int r = warp * (MT_H / 8) + rr;
        if (h0 + r < n_head) {
            const float* qr = q_abs + ((size_t) t * n_head + h0 + r) * MT_KV;
            float mx = 0.f;
            for (int c = lane; c < MT_KV; c += 32) mx = fmaxf(mx, fabsf(qr[c]));
            mx = warp_max(mx);
            int ex = 0;
            if (mx > 0.f) {
                frexpf(mx, &ex);                       // mx in [2^(ex-1), 2^ex)
                ex = max(-60, min(60, 14 - ex));      // mx * 2^ex in [2^13, 2^14)
            }
            const float f = ldexpf(1.0f, ex);
            for (int c = 2 * lane; c < MT_KV; c += 64)
                *(__half2*) (sQ + r * MT_LD + c) = __floats2half2_rn(qr[c] * f, qr[c + 1] * f);
            if (lane == 0) s_qs[r] = ldexpf(1.0f, -ex);
        } else {
            const __half2 z2 = __floats2half2_rn(0.f, 0.f);
            for (int c = 2 * lane; c < MT_KV; c += 64)
                *(__half2*) (sQ + r * MT_LD + c) = z2;
            if (lane == 0) s_qs[r] = 1.0f;
        }
    }
    if (tid < MT_H) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    // O fragments: warp w owns columns [64 w, 64 w + 64) - 8 n-tiles - of both m-tiles (rows 0-15, 16-31)
    float acc[2][8][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 8; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.0f;
    const int g = lane >> 2, q2 = (lane & 3) * 2;
    for (int s0 = 0; s0 < ns; s0 += MT_C) {
        __syncthreads();
        if (tid < MT_C) s_cell[tid] = s0 + tid < ns ? cl[s0 + tid] : -1;
        __syncthreads();
        for (int i = tid; i < MT_C * MT_KV / 8; i += blockDim.x) {
            const int r = i / (MT_KV / 8), c8 = i - r * (MT_KV / 8);
            const int cell = s_cell[r];
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (cell >= 0)
                v = q8 ? lat8_h8(lat8_rec(lat, MT_KV, cell), MT_KV, c8) : ((const uint4*) (lat + (size_t) MT_KV * cell))[c8];
            *(uint4*) (sL + r * MT_LD + 8 * c8) = v;
        }
        __syncthreads();
        // S = Q . L^T: warp w -> m-tile w / 4 (16 heads), n-tile w % 4 (8 cells); 32 k-steps of 16
        {
            const int mt = warp >> 2, nt = warp & 3;
            float sacc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
            for (int ks = 0; ks < MT_KV / 16; ++ks) {
                uint32_t a0, a1, a2, a3, b0, b1;
                mt_ldsm_x4(a0, a1, a2, a3, sQ + (mt * 16 + (lane & 15)) * MT_LD + ks * 16 + (lane >> 4) * 8);
                mt_ldsm_x2(b0, b1, sL + (nt * 8 + (lane & 7)) * MT_LD + ks * 16 + ((lane >> 3) & 1) * 8);
                mt_mma(sacc, a0, a1, a2, a3, b0, b1);
            }
            const int r0 = mt * 16 + g, c0 = nt * 8 + q2;
            const float fa = scale * s_qs[r0], fb = scale * s_qs[r0 + 8];
            sS[r0 * MT_C + c0] = sacc[0] * fa;
            sS[r0 * MT_C + c0 + 1] = sacc[1] * fa;
            sS[(r0 + 8) * MT_C + c0] = sacc[2] * fb;
            sS[(r0 + 8) * MT_C + c0 + 1] = sacc[3] * fb;
        }
        __syncthreads();
        // the online softmax: 8 threads a head row, 4 cells each
        {
            const int r = tid >> 3, j0 = (tid & 7) * 4;
            float v[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] = s_cell[j0 + j] >= 0 ? sS[r * MT_C + j0 + j] : -INFINITY;
                mx = fmaxf(mx, v[j]);
            }
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = s_m[r], m_new = fmaxf(m_old, mx);
            float sum = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = v[j] == -INFINITY ? 0.f : __expf(v[j] - m_new);
                sum += e;
                sP[r * (MT_C + 8) + j0 + j] = __float2half(e);
            }
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if ((tid & 7) == 0) {
                const float sc = m_old == -INFINITY ? 0.f : __expf(m_old - m_new);
                s_sc[r] = sc;
                s_l[r] = s_l[r] * sc + sum;
                s_m[r] = m_new;
            }
        }
        __syncthreads();
        // O = O * scale(row) + P . L: warp w's 8 n-tiles of both m-tiles, 2 k-steps of 16 cells
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float sa = s_sc[mt * 16 + g], sb = s_sc[mt * 16 + g + 8];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                acc[mt][nt][0] *= sa;
                acc[mt][nt][1] *= sa;
                acc[mt][nt][2] *= sb;
                acc[mt][nt][3] *= sb;
            }
        }
#pragma unroll
        for (int ks = 0; ks < MT_C / 16; ++ks) {
            uint32_t pa[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                mt_ldsm_x4(pa[mt][0], pa[mt][1], pa[mt][2], pa[mt][3],
                           sP + (mt * 16 + (lane & 15)) * (MT_C + 8) + ks * 16 + (lane >> 4) * 8);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                uint32_t b0, b1;
                mt_ldsm_x2_t(b0, b1, sL + (ks * 16 + (lane & 15)) * MT_LD + warp * 64 + nt * 8);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) mt_mma(acc[mt][nt], pa[mt][0], pa[mt][1], pa[mt][2], pa[mt][3], b0, b1);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int ra = mt * 16 + g, rb = ra + 8;
        const bool ok_a = (h0 + ra) < n_head, ok_b = (h0 + rb) < n_head;
        const float ia = s_l[ra] > 0.f ? 1.f / s_l[ra] : 0.f, ib = s_l[rb] > 0.f ? 1.f / s_l[rb] : 0.f;
        float* oa = ok_a ? ctx + ((size_t) t * n_head + h0 + ra) * MT_KV : nullptr;
        float* ob = ok_b ? ctx + ((size_t) t * n_head + h0 + rb) * MT_KV : nullptr;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c = warp * 64 + nt * 8 + q2;
            if (ok_a) *(float2*) (oa + c) = make_float2(acc[mt][nt][0] * ia, acc[mt][nt][1] * ia);
            if (ok_b) *(float2*) (ob + c) = make_float2(acc[mt][nt][2] * ib, acc[mt][nt][3] * ib);
        }
    }
}

// 64-head prefetched mma.sync prompt attention (sm_80+, 94,464 B dyn smem <= 99 KB sm_86/89/120):
// 1 block owns all 64 heads (512 threads = 16 warps, tiles of 16 cells with register prefetching of the next 16
// cells), cutting scattered latent DRAM gathers and INT8 dequants in half vs the 32-head kernel.
constexpr int M64_H = 64, M64_C = 16, M64_KV = 512, M64_LD = M64_KV + 8;
constexpr size_t kM64Smem = ((size_t) (M64_H + M64_C) * M64_LD + (size_t) M64_H * (M64_C + 8)) * sizeof(__half) +
                            (size_t) 2 * M64_H * M64_C * sizeof(float);
template <bool F16Acc = false, bool Q8 = true, bool Q16 = false>
__global__ void __launch_bounds__(512, 1) mla_attn_mma64_kernel(const void* __restrict__ q_abs_v,
                                                                const uint16_t* __restrict__ lat,
                                                                const int* __restrict__ cells_all,
                                                                const int* __restrict__ n_sel_arr, int n_sel_max,
                                                                int n_head, float scale, float* __restrict__ ctx) {
    extern __shared__ __align__(16) unsigned char m64_sm[];
    __half* sQ = (__half*) m64_sm;
    __half* sL = sQ + M64_H * M64_LD;
    __half* sP = sL + M64_C * M64_LD;
    float* sS = (float*) (sP + M64_H * (M64_C + 8));
    __shared__ float s_m[M64_H], s_l[M64_H], s_sc[M64_H], s_qs[M64_H];
    __shared__ int s_cell[M64_C];

    const int t = blockIdx.x, h0 = blockIdx.y * M64_H, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t) t * n_sel_max;

    for (int rr = 0; rr < M64_H / 16; ++rr) {
        const int r = warp * (M64_H / 16) + rr;
        const size_t row_off = ((size_t) t * n_head + h0 + r) * M64_KV;
        float mx = 0.f;
        if constexpr (Q16) {
            const __half2* qr2 = reinterpret_cast<const __half2*>(reinterpret_cast<const uint16_t*>(q_abs_v) + row_off);
            for (int c = lane; c < M64_KV / 2; c += 32) {
                const float2 v = __half22float2(qr2[c]);
                mx = fmaxf(mx, fmaxf(fabsf(v.x), fabsf(v.y)));
            }
            mx = warp_max(mx);
            int ex = 0;
            if (mx > 0.f) {
                frexpf(mx, &ex);
                ex = max(-60, min(60, (F16Acc ? 5 : 14) - ex));
            }
            const float f = ldexpf(1.0f, ex);
            for (int c = lane; c < M64_KV / 2; c += 32) {
                const float2 v = __half22float2(qr2[c]);
                *(__half2*) (sQ + r * M64_LD + 2 * c) = __floats2half2_rn(v.x * f, v.y * f);
            }
            if (lane == 0) s_qs[r] = ldexpf(1.0f, -ex);
        } else {
            const float* qr = reinterpret_cast<const float*>(q_abs_v) + row_off;
            for (int c = lane; c < M64_KV; c += 32) mx = fmaxf(mx, fabsf(qr[c]));
            mx = warp_max(mx);
            int ex = 0;
            if (mx > 0.f) {
                frexpf(mx, &ex);
                ex = max(-60, min(60, (F16Acc ? 5 : 14) - ex));
            }
            const float f = ldexpf(1.0f, ex);
            for (int c = 2 * lane; c < M64_KV; c += 64)
                *(__half2*) (sQ + r * M64_LD + c) = __floats2half2_rn(qr[c] * f, qr[c + 1] * f);
            if (lane == 0) s_qs[r] = ldexpf(1.0f, -ex);
        }
    }
    if (tid < M64_H) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }

    float acc[2][8][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 8; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.0f;

    const int r_a = tid >> 6, c8_a = tid & 63;
    const int r_b = (tid + 512) >> 6, c8_b = (tid + 512) & 63;
    // Defer Q8 dequant until after the mma.sync loops so LDG.E.64 + LDG.E.U16 DRAM latency overlaps compute.
    Lat8Raw raw0{{0u, 0u}, 0u}, raw1{{0u, 0u}, 0u};
    bool v0 = false, v1 = false;
    uint4 pre0 = make_uint4(0u, 0u, 0u, 0u), pre1 = make_uint4(0u, 0u, 0u, 0u);
    auto fetch = [&](int base) {
        const int cell_a = base + r_a < ns ? cl[base + r_a] : -1;
        const int cell_b = base + r_b < ns ? cl[base + r_b] : -1;
        if constexpr (Q8) {
            v0 = cell_a >= 0;
            v1 = cell_b >= 0;
            if (v0) raw0 = lat8_fetch_raw(lat8_rec(lat, M64_KV, cell_a), M64_KV, c8_a);
            if (v1) raw1 = lat8_fetch_raw(lat8_rec(lat, M64_KV, cell_b), M64_KV, c8_b);
        } else {
            pre0 = cell_a < 0 ? make_uint4(0u, 0u, 0u, 0u) : ((const uint4*) (lat + (size_t) M64_KV * cell_a))[c8_a];
            pre1 = cell_b < 0 ? make_uint4(0u, 0u, 0u, 0u) : ((const uint4*) (lat + (size_t) M64_KV * cell_b))[c8_b];
        }
    };
    if (ns > 0) fetch(0);

    const int g = lane >> 2, q2 = (lane & 3) * 2;
    const int kp = warp >> 3, w8 = warp & 7;
    const int s_mt = w8 >> 1, s_nt = w8 & 1;
    const int wg = warp >> 3, cw = warp & 7;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned q_sm_base = (unsigned) __cvta_generic_to_shared(
        sQ + (s_mt * 16 + (lane & 15)) * M64_LD + kp * 16 * 16 + (lane >> 4) * 8);
    const unsigned lk_sm_base = (unsigned) __cvta_generic_to_shared(
        sL + (s_nt * 8 + (lane & 7)) * M64_LD + kp * 16 * 16 + ((lane >> 3) & 1) * 8);
    const unsigned lv_sm_base = (unsigned) __cvta_generic_to_shared(
        sL + (lane & 15) * M64_LD + cw * 64);
#endif

    for (int s0 = 0; s0 < ns; s0 += M64_C) {
        __syncthreads();
        if (tid < M64_C) s_cell[tid] = s0 + tid < ns ? cl[s0 + tid] : -1;
        if constexpr (Q8) {
            *(uint4*) (sL + r_a * M64_LD + 8 * c8_a) = v0 ? lat8_unpack_raw(raw0) : make_uint4(0u, 0u, 0u, 0u);
            *(uint4*) (sL + r_b * M64_LD + 8 * c8_b) = v1 ? lat8_unpack_raw(raw1) : make_uint4(0u, 0u, 0u, 0u);
        } else {
            *(uint4*) (sL + r_a * M64_LD + 8 * c8_a) = pre0;
            *(uint4*) (sL + r_b * M64_LD + 8 * c8_b) = pre1;
        }
        __syncthreads();
        if (s0 + M64_C < ns) fetch(s0 + M64_C);

        {
            float sacc[4] = {0.f, 0.f, 0.f, 0.f};
            const int ks0 = kp * 16;
            if constexpr (F16Acc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                uint32_t af[2][4], bf[2][2];
                mt_ldsm_x4_addr(af[0][0], af[0][1], af[0][2], af[0][3], q_sm_base);
                mt_ldsm_x2_addr(bf[0][0], bf[0][1], lk_sm_base);
#pragma unroll
                for (int blk = 0; blk < 4; ++blk) {
                    uint32_t p16[2] = {0u, 0u};
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const int ks = blk * 4 + sub;
                        if (ks + 1 < 16) {
                            const unsigned off = (unsigned) ((ks + 1) * 32);
                            mt_ldsm_x4_addr(af[(ks + 1) & 1][0], af[(ks + 1) & 1][1], af[(ks + 1) & 1][2], af[(ks + 1) & 1][3], q_sm_base + off);
                            mt_ldsm_x2_addr(bf[(ks + 1) & 1][0], bf[(ks + 1) & 1][1], lk_sm_base + off);
                        }
                        mt_mma_f16(p16, af[ks & 1][0], af[ks & 1][1], af[ks & 1][2], af[ks & 1][3], bf[ks & 1][0], bf[ks & 1][1]);
                    }
                    mt_acc_add_f16(sacc, p16);
                }
#else
#pragma unroll
                for (int blk = 0; blk < 4; ++blk) {
                    uint32_t p16[2] = {0u, 0u};
#pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        const int ks = blk * 4 + sub;
                        uint32_t a0, a1, a2, a3, b0, b1;
                        mt_ldsm_x4(a0, a1, a2, a3, sQ + (s_mt * 16 + (lane & 15)) * M64_LD + (ks0 + ks) * 16 + (lane >> 4) * 8);
                        mt_ldsm_x2(b0, b1, sL + (s_nt * 8 + (lane & 7)) * M64_LD + (ks0 + ks) * 16 + ((lane >> 3) & 1) * 8);
                        mt_mma_f16(p16, a0, a1, a2, a3, b0, b1);
                    }
                    mt_acc_add_f16(sacc, p16);
                }
#endif
            } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                uint32_t af[2][4], bf[2][2];
                mt_ldsm_x4_addr(af[0][0], af[0][1], af[0][2], af[0][3], q_sm_base);
                mt_ldsm_x2_addr(bf[0][0], bf[0][1], lk_sm_base);
#pragma unroll
                for (int ks = 0; ks < 16; ++ks) {
                    if (ks + 1 < 16) {
                        const unsigned off = (unsigned) ((ks + 1) * 32);
                        mt_ldsm_x4_addr(af[(ks + 1) & 1][0], af[(ks + 1) & 1][1], af[(ks + 1) & 1][2], af[(ks + 1) & 1][3], q_sm_base + off);
                        mt_ldsm_x2_addr(bf[(ks + 1) & 1][0], bf[(ks + 1) & 1][1], lk_sm_base + off);
                    }
                    mt_mma(sacc, af[ks & 1][0], af[ks & 1][1], af[ks & 1][2], af[ks & 1][3], bf[ks & 1][0], bf[ks & 1][1]);
                }
#else
#pragma unroll 4
                for (int ks = 0; ks < 16; ++ks) {
                    uint32_t a0, a1, a2, a3, b0, b1;
                    mt_ldsm_x4(a0, a1, a2, a3, sQ + (s_mt * 16 + (lane & 15)) * M64_LD + (ks0 + ks) * 16 + (lane >> 4) * 8);
                    mt_ldsm_x2(b0, b1, sL + (s_nt * 8 + (lane & 7)) * M64_LD + (ks0 + ks) * 16 + ((lane >> 3) & 1) * 8);
                    mt_mma(sacc, a0, a1, a2, a3, b0, b1);
                }
#endif
            }
            const int r0 = s_mt * 16 + g, c0 = s_nt * 8 + q2;
            float* sSk = sS + kp * M64_H * M64_C;
            sSk[r0 * M64_C + c0] = sacc[0];
            sSk[r0 * M64_C + c0 + 1] = sacc[1];
            sSk[(r0 + 8) * M64_C + c0] = sacc[2];
            sSk[(r0 + 8) * M64_C + c0 + 1] = sacc[3];
        }
        __syncthreads();

        {
            const int r = tid >> 3, j0 = (tid & 7) * 2;
            const float fa = scale * s_qs[r];
            const float v0 = s_cell[j0] >= 0 ? (sS[r * M64_C + j0] + sS[(M64_H + r) * M64_C + j0]) * fa : -INFINITY;
            const float v1 = s_cell[j0 + 1] >= 0 ? (sS[r * M64_C + j0 + 1] + sS[(M64_H + r) * M64_C + j0 + 1]) * fa : -INFINITY;
            float mx = fmaxf(v0, v1);
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = s_m[r], m_new = fmaxf(m_old, mx);
            const float e0 = v0 == -INFINITY ? 0.f : __expf(v0 - m_new);
            const float e1 = v1 == -INFINITY ? 0.f : __expf(v1 - m_new);
            float sum = e0 + e1;
            *(__half2*) (sP + r * (M64_C + 8) + j0) = __floats2half2_rn(e0, e1);
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            __syncwarp();
            if ((tid & 7) == 0) {
                const float sc = m_old == -INFINITY ? 0.f : __expf(m_old - m_new);
                s_sc[r] = sc;
                s_l[r] = s_l[r] * sc + sum;
                s_m[r] = m_new;
            }
        }
        __syncthreads();

        const int hbase = wg * 32;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const float sa = s_sc[hbase + mt * 16 + g], sb = s_sc[hbase + mt * 16 + g + 8];
            if (__any_sync(0xffffffffu, sa != 1.0f)) {
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    acc[mt][nt][0] *= sa;
                    acc[mt][nt][1] *= sa;
                }
            }
            if (__any_sync(0xffffffffu, sb != 1.0f)) {
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    acc[mt][nt][2] *= sb;
                    acc[mt][nt][3] *= sb;
                }
            }
        }
        uint32_t pa[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
            mt_ldsm_x4(pa[mt][0], pa[mt][1], pa[mt][2], pa[mt][3],
                       sP + (hbase + mt * 16 + (lane & 15)) * (M64_C + 8) + (lane >> 4) * 8);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        uint32_t bv[2][2];
        mt_ldsm_x2_t_addr(bv[0][0], bv[0][1], lv_sm_base);
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            if (nt + 1 < 8) mt_ldsm_x2_t_addr(bv[(nt + 1) & 1][0], bv[(nt + 1) & 1][1], lv_sm_base + (unsigned) ((nt + 1) * 16));
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                if constexpr (F16Acc) {
                    uint32_t p16[2] = {0u, 0u};
                    mt_mma_f16(p16, pa[mt][0], pa[mt][1], pa[mt][2], pa[mt][3], bv[nt & 1][0], bv[nt & 1][1]);
                    mt_acc_add_f16(acc[mt][nt], p16);
                } else {
                    mt_mma(acc[mt][nt], pa[mt][0], pa[mt][1], pa[mt][2], pa[mt][3], bv[nt & 1][0], bv[nt & 1][1]);
                }
            }
        }
#else
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            uint32_t b0, b1;
            mt_ldsm_x2_t(b0, b1, sL + (lane & 15) * M64_LD + cw * 64 + nt * 8);
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                if constexpr (F16Acc) {
                    uint32_t p16[2] = {0u, 0u};
                    mt_mma_f16(p16, pa[mt][0], pa[mt][1], pa[mt][2], pa[mt][3], b0, b1);
                    mt_acc_add_f16(acc[mt][nt], p16);
                } else {
                    mt_mma(acc[mt][nt], pa[mt][0], pa[mt][1], pa[mt][2], pa[mt][3], b0, b1);
                }
            }
        }
#endif
    }
    __syncthreads();
    const int hbase = wg * 32;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int ra = hbase + mt * 16 + g, rb = ra + 8;
        const float ia = s_l[ra] > 0.f ? 1.f / s_l[ra] : 0.f, ib = s_l[rb] > 0.f ? 1.f / s_l[rb] : 0.f;
        float* oa = ctx + ((size_t) t * n_head + h0 + ra) * M64_KV;
        float* ob = ctx + ((size_t) t * n_head + h0 + rb) * M64_KV;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int c = cw * 64 + nt * 8 + q2;
            *(float2*) (oa + c) = make_float2(acc[mt][nt][0] * ia, acc[mt][nt][1] * ia);
            *(float2*) (ob + c) = make_float2(acc[mt][nt][2] * ib, acc[mt][nt][3] * ib);
        }
    }
}
#endif

#if defined(MAYA_USE_HIP)
// mla_attn_tc_kernel on RDNA3 WMMA (rocWMMA).  RDNA allows 64 KiB of LDS a workgroup, the CUDA kernel takes 91,
// so Q (FP16, from the q_abs product) stays in registers - each warp holds its 64-wide K slice of the 16 heads as four
// A fragments - and the cells go in chunks of 16: O 32 KiB (F32) + L 16 KiB + score partials 8 KiB + P 0.5 KiB.
// Same arithmetic as the CUDA kernel: FP16 operands, F32 accumulation, the online softmax in F32.
constexpr int HW_HG = 16, HW_CH = 16;
constexpr size_t kHwSmem = (size_t) HW_HG * 512 * 4 + (size_t) HW_CH * 512 * 2 + (size_t) 8 * HW_HG * HW_CH * 4 +
                           (size_t) HW_HG * HW_CH * 2;
__global__ void __launch_bounds__(256) mla_attn_wmma_kernel(const _Float16* __restrict__ q16,
                                                            const uint16_t* __restrict__ lat,
                                                            const int* __restrict__ cells_all,
                                                            const int* __restrict__ n_sel_arr, int n_sel_max,
                                                            int n_head, float scale, float* __restrict__ ctx, bool q8) {
#if !MAYA_ROCWMMA
    __builtin_trap();   // (a device pass without rocWMMA: never launched there)
#else
    namespace wm = rocwmma;
    constexpr int KV = 512;
    extern __shared__ __align__(128) unsigned char hw_sm[];
    float* sO = (float*) hw_sm;                              // HW_HG x KV, F32
    _Float16* sL = (_Float16*) (sO + HW_HG * KV);            // HW_CH x KV
    float* sPart = (float*) (sL + HW_CH * KV);               // 8 x HW_HG x HW_CH: the scores' K eighths
    _Float16* sP = (_Float16*) (sPart + 8 * HW_HG * HW_CH);  // HW_HG x HW_CH: exp(s - m)
    __shared__ float s_m[HW_HG], s_l[HW_HG], s_sc[HW_HG];
    __shared__ int s_cell[HW_CH];
    const int t = blockIdx.x, h0 = blockIdx.y * HW_HG, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t) t * n_sel_max;
    const _Float16* qa = q16 + ((size_t) t * n_head + h0) * KV;
    for (int i = tid; i < HW_HG * KV; i += blockDim.x) sO[i] = 0.0f;
    if (tid < HW_HG) {
        s_m[tid] = -INFINITY;
        s_l[tid] = 0.0f;
    }
    wm::fragment<wm::matrix_a, 16, 16, 16, _Float16, wm::row_major> qf[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) wm::load_matrix_sync(qf[k], qa + warp * 64 + k * 16, KV);
    constexpr int PRE = HW_CH * (KV / 8) / 256;
    uint4 pre[PRE];
    const auto issue = [&](int c0) {
#pragma unroll
        for (int k = 0; k < PRE; ++k) {
            const int i = tid + k * 256, s = i / (KV / 8), c8 = i - s * (KV / 8);
            const int cell = c0 + s < ns ? cl[c0 + s] : -1;
            pre[k] = cell < 0 ? make_uint4(0u, 0u, 0u, 0u)
                     : q8 ? lat8_h8(lat8_rec(lat, KV, cell), KV, c8)
                          : ((const uint4*) (lat + (size_t) KV * cell))[c8];
        }
    };
    issue(0);
    for (int s0 = 0; s0 < ns; s0 += HW_CH) {
        __syncthreads();   // the previous chunk's product has read sL and sP
        if (tid < HW_CH) s_cell[tid] = s0 + tid < ns ? cl[s0 + tid] : -1;
#pragma unroll
        for (int k = 0; k < PRE; ++k) {
            const int i = tid + k * 256, s = i / (KV / 8), c8 = i - s * (KV / 8);
            ((uint4*) (sL + s * KV))[c8] = pre[k];
        }
        if (s0 + HW_CH < ns) issue(s0 + HW_CH);
        __syncthreads();
        {
            wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
            wm::fill_fragment(acc, 0.0f);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                wm::fragment<wm::matrix_b, 16, 16, 16, _Float16, wm::col_major> b;
                wm::load_matrix_sync(b, sL + warp * 64 + k * 16, KV);
                wm::mma_sync(acc, qf[k], b, acc);
            }
            wm::store_matrix_sync(sPart + warp * HW_HG * HW_CH, acc, HW_CH, wm::mem_row_major);
        }
        __syncthreads();
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int h = 2 * warp + hh;
            float v = -INFINITY;
            if (lane < HW_CH) {
                float a = 0.0f;
#pragma unroll
                for (int q = 0; q < 8; ++q) a += sPart[q * HW_HG * HW_CH + h * HW_CH + lane];
                v = s_cell[lane] >= 0 ? a * scale : -INFINITY;
            }
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, warp_max(v));
            const float e = (v == -INFINITY) ? 0.0f : expf(v - m_new);
            const float l = warp_sum(e);
            if (lane < HW_CH) sP[h * HW_CH + lane] = (_Float16) e;
            if (lane == 0) {
                const float sc = (m_old == -INFINITY) ? 0.0f : expf(m_old - m_new);
                s_sc[h] = sc;
                s_l[h] = s_l[h] * sc + l;
                s_m[h] = m_new;
            }
        }
        __syncthreads();
        for (int i = tid; i < HW_HG * KV; i += blockDim.x) sO[i] *= s_sc[i / KV];
        __syncthreads();
        {
            wm::fragment<wm::matrix_a, 16, 16, 16, _Float16, wm::row_major> a;
            wm::load_matrix_sync(a, sP, HW_CH);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c0 = (warp * 4 + j) * 16;
                wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
                wm::fragment<wm::matrix_b, 16, 16, 16, _Float16, wm::row_major> b;
                wm::load_matrix_sync(acc, sO + c0, KV, wm::mem_row_major);
                wm::load_matrix_sync(b, sL + c0, KV);
                wm::mma_sync(acc, a, b, acc);
                wm::store_matrix_sync(sO + c0, acc, KV, wm::mem_row_major);
            }
        }
    }
    __syncthreads();
    float* o = ctx + ((size_t) t * n_head + h0) * KV;
    for (int i = tid; i < HW_HG * KV; i += blockDim.x) {
        const float L = s_l[i / KV];
        o[i] = L > 0.0f ? sO[i] / L : 0.0f;
    }
#endif
}

using mla2_h16 = _Float16 __attribute__((ext_vector_type(16)));
using mla2_f8 = float __attribute__((ext_vector_type(8)));
__device__ __forceinline__ mla2_f8 mla2_wmma(mla2_h16 a, mla2_h16 b, mla2_f8 c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1150__) || defined(__gfx1151__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#elif defined(__gfx1200__) || defined(__gfx1201__)
    using h8 = _Float16 __attribute__((ext_vector_type(8)));
    const int k0 = (threadIdx.x & 31) / 16 * 8;
    h8 aa, bb;
#pragma unroll
    for (int i = 0; i < 8; ++i) { aa[i] = a[k0 + i]; bb[i] = b[k0 + i]; }
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(aa, bb, c);
#else
    __builtin_trap();
    return c;
#endif
}
__device__ __forceinline__ int mla2_wmma_row(int i, int hi) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return 8 * hi + i;
#else
    return 2 * i + hi;
#endif
}

// One token, 16 heads, 16 selected cells per step. Eight waves split QK's
// 512 columns and own 64 output columns apiece. The FP32 query and softmax
// probability are each split into FP16 high + residual: both products go
// through WMMA with FP32 accumulation, retaining substantially more precision
// than a single FP16 attention product. FP16 latents are loaded directly;
// INT8 records are expanded to the same FP16 tile, shared by QK and PV.
// Padded sl[16][520] eliminates 16-way LDS bank conflicts; pre[4] prefetches
// the next 16 cells across QK+softmax+PV (0-ULP identical to unpadded).
__global__ void __launch_bounds__(256) mla_attn_wmma2_kernel(
        const float* __restrict__ q_abs, const uint16_t* __restrict__ lat,
        const int* __restrict__ cells_all, const int* __restrict__ n_sel_arr,
        int n_sel_max, int n_head, float scale, float* __restrict__ ctx, bool q8) {
    constexpr int SL_LD = 520;
    __shared__ __align__(16) _Float16 sl[16][SL_LD];
    __shared__ __align__(16) _Float16 ph[16][16], pl[16][16];
    __shared__ float scores[8][16][16], qi[8][16];
    __shared__ float sm[16], denom[16], rescale[16];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int t = blockIdx.x, h0 = blockIdx.y * 16, ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t)t * n_sel_max;
    const float* qr = q_abs + ((size_t)t * n_head + h0 + l16) * 512 + wave * 64;
    float mx = 0;
#pragma unroll
    for (int k = 0; k < 64; ++k) mx = fmaxf(mx, fabsf(qr[k]));
    int ex = 0;
    if (mx > 0) { frexpf(mx, &ex); ex = max(-60, min(60, 14 - ex)); }
    const float f = ldexpf(1.0f, ex);
    if (hi == 0) qi[wave][l16] = ldexpf(1.0f, -ex);
    mla2_h16 qh[4], ql[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const float v = qr[16 * k + j] * f;
            qh[k][j] = (_Float16)v;
            ql[k][j] = (_Float16)(v - (float)qh[k][j]);
        }
    mla2_f8 acc[4] = {};
    if (tid < 16) { sm[tid] = -INFINITY; denom[tid] = 0; }
    uint4 pre[4];
    const auto issue = [&](int c0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + 256 * k, r = i >> 6, c8 = i & 63;
            const int cell = c0 + r < ns ? cl[c0 + r] : -1;
            pre[k] = cell < 0 ? make_uint4(0, 0, 0, 0)
                : q8 ? lat8_h8(lat8_rec(lat, 512, cell), 512, c8)
                     : *(const uint4*)(lat + (size_t)cell * 512 + c8 * 8);
        }
    };
    if (ns > 0) issue(0);
    for (int s0 = 0; s0 < ns; s0 += 16) {
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + 256 * k, r = i >> 6, c8 = i & 63;
            *(uint4*)(&sl[r][c8 * 8]) = pre[k];
        }
        __syncthreads();
        if (s0 + 16 < ns) issue(s0 + 16);
        mla2_f8 dot = {};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const mla2_h16 b = *(const mla2_h16*)(&sl[l16][wave * 64 + 16 * k]);
            dot = mla2_wmma(qh[k], b, dot);
            dot = mla2_wmma(ql[k], b, dot);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = mla2_wmma_row(i, hi);
            scores[wave][row][l16] = dot[i] * qi[wave][row];
        }
        __syncthreads();
        const int r = tid >> 4, col = tid & 15;
        float v = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) v += scores[w][r][col];
        const bool valid = s0 + col < ns && cl[s0 + col] >= 0;
        v = valid ? v * scale : -INFINITY;
        float m = v;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float old_m = sm[r], new_m = fmaxf(old_m, m);
        const float p = v == -INFINITY ? 0 : expf(v - new_m);
        float sum = p;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        ph[r][col] = (_Float16)p;
        pl[r][col] = (_Float16)(p - (float)ph[r][col]);
        if (col == 0) {
            const float sc = old_m == -INFINITY ? 0 : expf(old_m - new_m);
            rescale[r] = sc; denom[r] = denom[r] * sc + sum; sm[r] = new_m;
        }
        __syncthreads();
        const mla2_h16 a_hi = *(const mla2_h16*)ph[l16], a_lo = *(const mla2_h16*)pl[l16];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[nt][i] *= rescale[mla2_wmma_row(i, hi)];
            mla2_h16 b;
#pragma unroll
            for (int k = 0; k < 16; ++k) b[k] = sl[k][wave * 64 + nt * 16 + l16];
            acc[nt] = mla2_wmma(a_hi, b, acc[nt]);
            acc[nt] = mla2_wmma(a_lo, b, acc[nt]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            // Keep all matrix lanes live before the output mask/normalization.
            asm volatile("" :: "v"(acc[nt][i]));
            const int r = mla2_wmma_row(i, hi);
            const float inv = denom[r] > 0 ? 1 / denom[r] : 0;
            ctx[((size_t)t * n_head + h0 + r) * 512 + wave * 64 + nt * 16 + l16] = acc[nt][i] * inv;
        }
}

// 32 heads per block (2x fewer INT8 latent dequants/loads and shared PV loads),
// per-wave-quarter exponent-scaled FP16 Q + FP16 P with FP32 accumulation and online softmax.
__global__ void __launch_bounds__(256) mla_attn_wmma2_32h_kernel(
        const float* __restrict__ q_abs, const uint16_t* __restrict__ lat,
        const int* __restrict__ cells_all, const int* __restrict__ n_sel_arr,
        int n_sel_max, int n_head, float scale, float* __restrict__ ctx, bool q8) {
    constexpr int SL_LD = 520;
    __shared__ __align__(16) _Float16 sl[16][SL_LD];
    __shared__ __align__(16) _Float16 p_sm[2][16][16];
    __shared__ float scores[8][16][16], qi[2][8][16];
    __shared__ float sm[2][16], denom[2][16], rescale[2][16];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int t = blockIdx.x, h0 = blockIdx.y * 32, ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t)t * n_sel_max;

    mla2_h16 q0[4], q1[4];
    for (int hg = 0; hg < 2; ++hg) {
        const float* qr = q_abs + ((size_t)t * n_head + h0 + hg * 16 + l16) * 512 + wave * 64;
        float mx = 0;
#pragma unroll
        for (int k = 0; k < 64; ++k) mx = fmaxf(mx, fabsf(qr[k]));
        int ex = 0;
        if (mx > 0) { frexpf(mx, &ex); ex = max(-60, min(60, 14 - ex)); }
        const float f = ldexpf(1.0f, ex);
        if (hi == 0) qi[hg][wave][l16] = ldexpf(1.0f, -ex);
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const _Float16 hv = (_Float16)(qr[16 * k + j] * f);
                if (hg == 0) q0[k][j] = hv; else q1[k][j] = hv;
            }
    }
    mla2_f8 acc0[4] = {}, acc1[4] = {};
    if (tid < 32) { sm[tid >> 4][tid & 15] = -INFINITY; denom[tid >> 4][tid & 15] = 0; }
    uint4 pre[4];
    const auto issue = [&](int c0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + 256 * k, r = i >> 6, c8 = i & 63;
            const int cell = c0 + r < ns ? cl[c0 + r] : -1;
            pre[k] = cell < 0 ? make_uint4(0, 0, 0, 0)
                : q8 ? lat8_h8(lat8_rec(lat, 512, cell), 512, c8)
                     : *(const uint4*)(lat + (size_t)cell * 512 + c8 * 8);
        }
    };
    if (ns > 0) issue(0);
    for (int s0 = 0; s0 < ns; s0 += 16) {
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + 256 * k, r = i >> 6, c8 = i & 63;
            *(uint4*)(&sl[r][c8 * 8]) = pre[k];
        }
        __syncthreads();
        if (s0 + 16 < ns) issue(s0 + 16);
        mla2_f8 dot0 = {}, dot1 = {};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const mla2_h16 b = *(const mla2_h16*)(&sl[l16][wave * 64 + 16 * k]);
            dot0 = mla2_wmma(q0[k], b, dot0);
            dot1 = mla2_wmma(q1[k], b, dot1);
        }
        const int r = tid >> 4, col = tid & 15;
        const bool valid = s0 + col < ns && cl[s0 + col] >= 0;
#pragma unroll
        for (int hg = 0; hg < 2; ++hg) {
            const mla2_f8& dot = hg == 0 ? dot0 : dot1;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = mla2_wmma_row(i, hi);
                scores[wave][row][l16] = dot[i] * qi[hg][wave][row];
            }
            __syncthreads();
            float v = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) v += scores[w][r][col];
            v = valid ? v * scale : -INFINITY;
            float m = v;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            const float old_m = sm[hg][r], new_m = fmaxf(old_m, m);
            const float p = v == -INFINITY ? 0 : expf(v - new_m);
            float sum = p;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            p_sm[hg][r][col] = (_Float16)p;
            if (col == 0) {
                const float sc = old_m == -INFINITY ? 0 : expf(old_m - new_m);
                rescale[hg][r] = sc; denom[hg][r] = denom[hg][r] * sc + sum; sm[hg][r] = new_m;
            }
            __syncthreads();
        }
        const mla2_h16 a0 = *(const mla2_h16*)p_sm[0][l16];
        const mla2_h16 a1 = *(const mla2_h16*)p_sm[1][l16];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rr = mla2_wmma_row(i, hi);
                acc0[nt][i] *= rescale[0][rr];
                acc1[nt][i] *= rescale[1][rr];
            }
            mla2_h16 b;
#pragma unroll
            for (int k = 0; k < 16; ++k) b[k] = sl[k][wave * 64 + nt * 16 + l16];
            acc0[nt] = mla2_wmma(a0, b, acc0[nt]);
            acc1[nt] = mla2_wmma(a1, b, acc1[nt]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            asm volatile("" :: "v"(acc0[nt][i]));
            asm volatile("" :: "v"(acc1[nt][i]));
            const int r = mla2_wmma_row(i, hi);
            const float inv0 = denom[0][r] > 0 ? 1 / denom[0][r] : 0;
            const float inv1 = denom[1][r] > 0 ? 1 / denom[1][r] : 0;
            ctx[((size_t)t * n_head + h0 + r) * 512 + wave * 64 + nt * 16 + l16] = acc0[nt][i] * inv0;
            ctx[((size_t)t * n_head + h0 + 16 + r) * 512 + wave * 64 + nt * 16 + l16] = acc1[nt][i] * inv1;
        }
}

// The wmma2 attention on CDNA matrix cores (gfx942 / gfx950, wave64 MFMA 16x16x16 f16): one token, 16 heads,
// 16 selected cells per step, four waves.  Each wave takes a 128-wide quarter of QK's K = 512 (partial scores summed
// in LDS) and owns 128 output columns (eight 16-column tiles).  Same arithmetic as mla_attn_wmma2_kernel: the F32
// query (scaled by a power of two per wave quarter and head) and the softmax probabilities are split into FP16
// high + residual, both products accumulate in F32, the online softmax is F32.
// MFMA 16x16x16 f16 operand layout (lane l, item i < 4): A[row = l % 16][k = 4 (l / 16) + i],
// B[k = 4 (l / 16) + i][col = l % 16], D[row = 4 (l / 16) + i][col = l % 16].
// The latent tile rows are padded by 4 halves so the PV B reads (4 rows apart per lane group) hit distinct banks.
constexpr int MF_LD = 512 + 4;
using mf_h4 = _Float16 __attribute__((ext_vector_type(4)));
using mf_f4 = float __attribute__((ext_vector_type(4)));
__global__ void __launch_bounds__(256) mla_attn_mfma_kernel(
        const float* __restrict__ q_abs, const uint16_t* __restrict__ lat,
        const int* __restrict__ cells_all, const int* __restrict__ n_sel_arr,
        int n_sel_max, int n_head, float scale, float* __restrict__ ctx, bool q8) {
#if defined(__gfx942__) || defined(__gfx950__)
    __shared__ __align__(16) _Float16 sl[16 * MF_LD];
    __shared__ __align__(16) _Float16 ph[16][16], pl[16][16];
    __shared__ float scores[4][16][16], qi[4][16], qmx[4][4][16];
    __shared__ float sm[16], denom[16], rescale[16];
    __shared__ int cells[16];
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6, l16 = lane & 15, g = lane >> 4;
    const int t = blockIdx.x, h0 = blockIdx.y * 16, ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t) t * n_sel_max;
    // this lane's query values: head h0 + l16, columns wave * 128 + 16 kk + 4 g + i
    const float* qr = q_abs + ((size_t) t * n_head + h0 + l16) * 512 + wave * 128 + 4 * g;
    float qv[8][4];
    float mx = 0;
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const float4 v = *(const float4*) (qr + 16 * kk);
        qv[kk][0] = v.x; qv[kk][1] = v.y; qv[kk][2] = v.z; qv[kk][3] = v.w;
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    qmx[wave][g][l16] = mx;
    if (tid < 16) { sm[tid] = -INFINITY; denom[tid] = 0; }
    __syncthreads();
    mx = fmaxf(fmaxf(qmx[wave][0][l16], qmx[wave][1][l16]), fmaxf(qmx[wave][2][l16], qmx[wave][3][l16]));
    int ex = 0;
    if (mx > 0) { frexpf(mx, &ex); ex = max(-60, min(60, 14 - ex)); }
    const float f = ldexpf(1.0f, ex);
    if (g == 0) qi[wave][l16] = ldexpf(1.0f, -ex);
    mf_h4 qh[8], ql[8];
#pragma unroll
    for (int kk = 0; kk < 8; ++kk)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float v = qv[kk][i] * f;
            qh[kk][i] = (_Float16) v;
            ql[kk][i] = (_Float16) (v - (float) qh[kk][i]);
        }
    mf_f4 acc[8];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc[nt] = mf_f4{0, 0, 0, 0};
    for (int s0 = 0; s0 < ns; s0 += 16) {
        __syncthreads();
        if (tid < 16) cells[tid] = s0 + tid < ns ? cl[s0 + tid] : -1;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + 256 * k, r = i >> 6, col = (i & 63) * 8, cell = cells[r];
            const uint4 v = cell < 0 ? make_uint4(0, 0, 0, 0)
                : q8 ? lat8_h8(lat8_rec(lat, 512, cell), 512, col / 8)
                     : *(const uint4*) (lat + (size_t) cell * 512 + col);
            uint2* d = (uint2*) (&sl[r * MF_LD + col]);   // row stride 1032 bytes: 8-byte aligned only
            d[0] = make_uint2(v.x, v.y);
            d[1] = make_uint2(v.z, v.w);
        }
        __syncthreads();
        mf_f4 dot = {0, 0, 0, 0};
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const mf_h4 b = *(const mf_h4*) (&sl[l16 * MF_LD + wave * 128 + 16 * kk + 4 * g]);
            dot = __builtin_amdgcn_mfma_f32_16x16x16f16(qh[kk], b, dot, 0, 0, 0);
            dot = __builtin_amdgcn_mfma_f32_16x16x16f16(ql[kk], b, dot, 0, 0, 0);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = 4 * g + i;
            scores[wave][row][l16] = dot[i] * qi[wave][row];
        }
        __syncthreads();
        {
            const int r = tid >> 4, col = tid & 15;
            float v = scores[0][r][col] + scores[1][r][col] + scores[2][r][col] + scores[3][r][col];
            v = cells[col] < 0 ? -INFINITY : v * scale;
            float m = v;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 16));
            const float old_m = sm[r], new_m = fmaxf(old_m, m);
            const float p = v == -INFINITY ? 0 : expf(v - new_m);
            float sum = p;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 16);
            ph[r][col] = (_Float16) p;
            pl[r][col] = (_Float16) (p - (float) ph[r][col]);
            // every lane of the row group has read sm[r] above (the shuffles are a wave-wide exchange)
            if (col == 0) {
                const float sc = old_m == -INFINITY ? 0 : expf(old_m - new_m);
                rescale[r] = sc; denom[r] = denom[r] * sc + sum; sm[r] = new_m;
            }
        }
        __syncthreads();
        const mf_h4 a_hi = *(const mf_h4*) (&ph[l16][4 * g]), a_lo = *(const mf_h4*) (&pl[l16][4 * g]);
        float rs[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) rs[i] = rescale[4 * g + i];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[nt][i] *= rs[i];
            const int c = wave * 128 + nt * 16 + l16;
            mf_h4 b;
#pragma unroll
            for (int i = 0; i < 4; ++i) b[i] = sl[(4 * g + i) * MF_LD + c];
            acc[nt] = __builtin_amdgcn_mfma_f32_16x16x16f16(a_hi, b, acc[nt], 0, 0, 0);
            acc[nt] = __builtin_amdgcn_mfma_f32_16x16x16f16(a_lo, b, acc[nt], 0, 0, 0);
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = 4 * g + i;
        const float inv = denom[r] > 0 ? 1 / denom[r] : 0;
        float* o = ctx + ((size_t) t * n_head + h0 + r) * 512 + wave * 128 + l16;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) o[nt * 16] = acc[nt][i] * inv;
    }
#else
    __builtin_trap();   // (only gfx942/gfx950 launch it: mla_wmma2_arch() == 5)
#endif
}

// Per device, the wave32 WMMA path (5: the wave64 MFMA twin on gfx942/gfx950): 0 not probed yet, 1 gfx12, 2 other gfx11 (gfx1100/1101/1102/1150),
// 4 gfx1151 (Strix Halo), 3 anything else (unsupported).
// Default wmma2 on gfx12 and gfx1151; other gfx11 stay on f16q.
int mla_wmma2_arch() {
    static std::atomic<int> cache[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 3;
    int c = cache[dev].load(std::memory_order_relaxed);
    if (!c) {
        cudaDeviceProp prop{};
        c = 3;
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            const char* arch = prop.gcnArchName;
            if (std::strncmp(arch, "gfx1200", 7) == 0 || std::strncmp(arch, "gfx1201", 7) == 0)
                c = 1;
            else if (std::strncmp(arch, "gfx1151", 7) == 0)
                c = 4;
            else if (std::strncmp(arch, "gfx1100", 7) == 0 || std::strncmp(arch, "gfx1101", 7) == 0 ||
                     std::strncmp(arch, "gfx1102", 7) == 0 || std::strncmp(arch, "gfx1150", 7) == 0)
                c = 2;
            else if (std::strncmp(arch, "gfx950", 6) == 0 || std::strncmp(arch, "gfx942", 6) == 0)
                c = 5;
        }
        cache[dev].store(c, std::memory_order_relaxed);
    }
    return c;
}
#endif

// ---------------------------------------------------------------- the NextN block's caches over a prompt
// NV values a thread: 16 (n_embd <= 4096, glm5-next) or 32 (up to kMaxEmbd 8192); the same sums for n_embd <= 4096
// h[t] = rms(mean_s R[t][s]) * w (the final hidden state the draft block reads; head_prep's arithmetic)
template<int NV>
__global__ void __launch_bounds__(256) head_rows_kernel(const float* __restrict__ R, const float* __restrict__ w,
                                                        float eps, int E, float* __restrict__ h) {
    __shared__ float sred[32];
    const int t = blockIdx.x, tid = threadIdx.x;
    const float* Rt = R + (size_t) t * 4 * E;
    float v[NV];
    float ss = 0.0f;
    const int per = E / (int) blockDim.x;
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        if (i >= per) break;
        const int e = tid + i * (int) blockDim.x;
        float acc = 0.0f;
        for (int s = 0; s < 4; ++s) acc += Rt[e + (size_t) E * s];
        acc = acc / 4.0f;
        v[i] = acc;
        ss += acc * acc;
    }
    ss = block_sum(ss, sred);
    const float inv = rsqrtf(ss / (float) E + eps);
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        if (i >= per) break;
        const int e = tid + i * (int) blockDim.x;
        h[(size_t) t * E + e] = v[i] * inv * w[e];
    }
}
// out16[t] = [rms(emb[t]) * enorm, rms(h[t]) * hnorm] (FP16, 2E per row)
template<int NV>
__global__ void __launch_bounds__(256) mtp_in_rows_kernel(const float* __restrict__ emb, const float* __restrict__ h,
                                                          const float* __restrict__ enorm,
                                                          const float* __restrict__ hnorm, float eps, int E,
                                                          __half* __restrict__ out) {
    __shared__ float sred[32];
    const int t = blockIdx.x, tid = threadIdx.x;
    float a[NV], b[NV];
    float sa = 0.0f, sb = 0.0f;
    const int per = E / (int) blockDim.x;
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        if (i >= per) break;
        const int e = tid + i * (int) blockDim.x;
        a[i] = emb[(size_t) t * E + e];
        b[i] = h[(size_t) t * E + e];
        sa += a[i] * a[i];
        sb += b[i] * b[i];
    }
    sa = block_sum(sa, sred);
    sb = block_sum(sb, sred);
    const float ia = rsqrtf(sa / (float) E + eps), ib = rsqrtf(sb / (float) E + eps);
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        if (i >= per) break;
        const int e = tid + i * (int) blockDim.x;
        out[(size_t) t * 2 * E + e] = __float2half(a[i] * ia * enorm[e]);
        out[(size_t) t * 2 * E + E + e] = __float2half(b[i] * ib * hnorm[e]);
    }
}
// x[t] = rms(in[t]) * w, F32 and FP16
template<int NV>
__global__ void __launch_bounds__(256) rms_rows_kernel(const float* __restrict__ in, const float* __restrict__ w, float eps,
                                                       int E, float* __restrict__ x, __half* __restrict__ x16) {
    __shared__ float sred[32];
    const int t = blockIdx.x, tid = threadIdx.x;
    float v[NV];
    float ss = 0.0f;
    const int per = E / (int) blockDim.x;
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        if (i >= per) break;
        const int e = tid + i * (int) blockDim.x;
        v[i] = in[(size_t) t * E + e];
        ss += v[i] * v[i];
    }
    ss = block_sum(ss, sred);
    const float inv = rsqrtf(ss / (float) E + eps);
#pragma unroll
    for (int i = 0; i < NV; ++i) {
        if (i >= per) break;
        const int e = tid + i * (int) blockDim.x;
        const float xv = v[i] * inv * w[e];
        x[(size_t) t * E + e] = xv;
        x16[(size_t) t * E + e] = __float2half(xv);
    }
}

// ---------------------------------------------------------------- the routed experts
__device__ void topk_argmax(float* sel, int E, int k, int* out, float* s_bv, int* s_bi) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = blockDim.x >> 5;
    for (int r = 0; r < k; ++r) {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int e = tid; e < E; e += blockDim.x) {
            const float v = sel[e];
            if (v > bv || (v == bv && e < bi)) {
                bv = v;
                bi = e;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_bv[warp] = bv;
            s_bi[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float v = s_bv[0];
            int i = s_bi[0];
            for (int w = 1; w < nw; ++w)
                if (s_bv[w] > v || (s_bv[w] == v && s_bi[w] < i)) {
                    v = s_bv[w];
                    i = s_bi[w];
                }
            out[r] = i >= 0 && i < E && isfinite(v) ? i : -1;
            if (out[r] >= 0) sel[i] = -INFINITY;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) route_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                                    int E, int k, float w_scale, int norm_w, int* __restrict__ ids,
                                                    float* __restrict__ w) {
    const int t = blockIdx.x, tid = threadIdx.x;
    __shared__ float s_p[512], s_sel[512];
    __shared__ int s_ids[8];
    __shared__ float s_bv[32];
    __shared__ int s_bi[32];
    __shared__ int bad;
    if (tid == 0) bad = 0;
    __syncthreads();
    for (int e = tid; e < E; e += blockDim.x) {
        const float p = 1.0f / (1.0f + expf(-logits[(size_t) t * E + e]));
        s_p[e] = p;
        s_sel[e] = bias ? p + bias[e] : p;
        if (!isfinite(logits[(size_t) t * E + e]) || !isfinite(s_sel[e])) atomicExch(&bad, 1);
    }
    __syncthreads();
    topk_argmax(s_sel, E, k, s_ids, s_bv, s_bi);
    if (tid == 0) {
        for (int i = 0; i < k; ++i) bad |= s_ids[i] < 0 || s_ids[i] >= E;
        if (bad) {
            // Invalid rows contribute no counts. The host rejects them before planning/scattering.
            for (int i = 0; i < k; ++i) {
                ids[(size_t) t * k + i] = -1;
                w[(size_t) t * k + i] = 0.0f;
            }
            return;
        }
        double sum = 0.0;
        for (int i = 0; i < k; ++i) sum += (double) s_p[s_ids[i]];
        const float inv = (float) (norm_w ? 1.0 / fmax(sum, 6.103515625e-5) : 1.0);
        for (int i = 0; i < k; ++i) {
            ids[(size_t) t * k + i] = s_ids[i];
            w[(size_t) t * k + i] = (float) ((double) s_p[s_ids[i]] * inv * w_scale);
        }
    }
}

__global__ void __launch_bounds__(256) expert_count_kernel(const int* __restrict__ ids, int n, int* __restrict__ counts,
                                                           int* __restrict__ rank) {
    const int e = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ int s_wc[8];
    int base = 0;
    for (int c0 = 0; c0 < n; c0 += 256) {
        const int i = c0 + tid;
        const bool m = i < n && ids[i] == e;
        const unsigned ballot = __ballot_sync(0xffffffffu, m);
        if (lane == 0) s_wc[warp] = __popc(ballot);
        __syncthreads();
        int off = base;
        for (int w2 = 0; w2 < warp; ++w2) off += s_wc[w2];
        if (m) rank[i] = off + __popc(ballot & ((1u << lane) - 1u));
        int tot = 0;
        for (int w2 = 0; w2 < 8; ++w2) tot += s_wc[w2];
        base += tot;
        __syncthreads();
    }
    if (tid == 0) counts[e] = base;
}

__global__ void expert_scatter_kernel(const int* __restrict__ ids, const int* __restrict__ rank,
                                      const int* __restrict__ base, int n, int k, int* __restrict__ row_tok,
                                      int* __restrict__ pos) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int row = base[ids[i]] + rank[i];
    row_tok[row] = i / k;
    pos[i] = row;
}

// (h may be gu: each thread reads its gate and up values before it writes the one place they came from)
__global__ void swiglu_rows_kernel(const float* gu, float* h, int rows, int n_ff, int ld_h, float limit) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) rows * n_ff) return;
    const int64_t r = i / n_ff;
    const int c = (int) (i - r * n_ff);
    const float* row = gu + r * 2 * n_ff;
    const float g = fminf(row[c], limit);
    const float u = fminf(fmaxf(row[n_ff + c], -limit), limit);
    h[r * ld_h + c] = (g / (1.0f + expf(-g))) * u;
}

// the same rows, FP16 out with its own stride (the Volta grouped-WMMA down product reads its activations as FP16)
__global__ void swiglu_rows_h16_kernel(const float* gu, uint16_t* h, int rows, int n_ff, int ld_h, float limit) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (int64_t) rows * n_ff) return;
    const int64_t r = i / n_ff;
    const int c = (int) (i - r * n_ff);
    const float* row = gu + r * 2 * n_ff;
    const float g = fminf(row[c], limit);
    const float u = fminf(fmaxf(row[n_ff + c], -limit), limit);
    h[r * ld_h + c] = __half_as_ushort(__float2half_rn((g / (1.0f + expf(-g))) * u));
}

__global__ void swiglu_f16_kernel(const float* __restrict__ gate, const float* __restrict__ up, __half* __restrict__ h,
                                  int64_t n, float limit) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = fminf(gate[i], limit);
    const float u = fminf(fmaxf(up[i], -limit), limit);
    h[i] = __float2half((g / (1.0f + expf(-g))) * u);
}

// ffn[t] += sum over t's routes j whose sorted row is in [lo, hi) of w[j] * out[row - base] (in route order)
__global__ void moe_combine_add_kernel(const float* __restrict__ out, int base, int lo, int hi,
                                       const int* __restrict__ pos, const float* __restrict__ w, int k, int E,
                                       float* __restrict__ ffn) {
    const int t = blockIdx.x;
    __shared__ int s_pos[8];
    __shared__ float s_w[8];
    __shared__ int s_n;
    if (threadIdx.x == 0) {
        int n = 0;
        for (int j = 0; j < k; ++j) {
            const int p = pos[t * k + j];
            if (p >= lo && p < hi) {
                s_pos[n] = p - base;
                s_w[n] = w[t * k + j];
                ++n;
            }
        }
        s_n = n;
    }
    __syncthreads();
    const int n = s_n;
    if (n == 0) return;
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        float m = 0.0f;
        for (int j = 0; j < n; ++j) m += s_w[j] * out[(size_t) s_pos[j] * E + e];
        ffn[(size_t) t * E + e] += m;
    }
}

__global__ void moe_combine_kernel(const float* __restrict__ out, const int* __restrict__ pos, const float* __restrict__ w,
                                   const float* __restrict__ sh, int k, int E, float* __restrict__ ffn) {
    const int t = blockIdx.x;
    __shared__ int s_pos[8];
    __shared__ float s_w[8];
    if (threadIdx.x < k) {
        s_pos[threadIdx.x] = pos[t * k + threadIdx.x];
        s_w[threadIdx.x] = w[t * k + threadIdx.x];
    }
    __syncthreads();
    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        float m = 0.0f;
        for (int j = 0; j < k; ++j) m += s_w[j] * out[(size_t) s_pos[j] * E + e];
        ffn[(size_t) t * E + e] = m + (sh ? sh[(size_t) t * E + e] : 0.0f);
    }
}

}  // namespace

int launch_errors() { return g_errors.load(std::memory_order_relaxed); }

void bf16_to_f32(const uint16_t* src, float* dst, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    bf16_to_f32_kernel<<<nblk(n), 256, 0, s>>>(src, dst, n);
    check("bf16_to_f32");
}

void bf16_to_f16(const uint16_t* src, void* dst, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    bf16_to_f16_kernel<<<nblk(n), 256, 0, s>>>(src, (__half*) dst, n);
    check("bf16_to_f16");
}

void f32_to_f16(const float* src, void* dst, int64_t n, cudaStream_t s) {
    if (n <= 0) return;
    f32_to_f16_kernel<<<nblk(n), 256, 0, s>>>(src, (__half*) dst, n);
    check("f32_to_f16");
}

void embed_rows(const float* emb, float* R, int T, int n_embd, cudaStream_t s) {
    if (T <= 0) return;
    embed_rows_kernel<<<nblk((int64_t) T * 4 * n_embd), 256, 0, s>>>(emb, R, T, n_embd);
    check("embed_rows");
}

void hc_update(const float* block_out, float* R, const float* post, const float* comb, float* ss, int T, int n_embd,
               cudaStream_t s) {
    if (T <= 0) return;
    hc_update_kernel<<<T, 256, 0, s>>>(block_out, R, post, comb, ss, n_embd);
    check("hc_update");
}

void hc_update_mix(const float* block_out, float* R, const float* post, const float* comb, const uint16_t* fn,
                   float* ss, float* mix, int T, int n_embd, cudaStream_t s) {
    if (T <= 0) return;
    hc_update_mix4_kernel<<<(T + 3) / 4, 256, 0, s>>>(block_out, R, post, comb, fn, ss, mix, T, n_embd);
    check("hc_update_mix");
}

void hc_finish(const HcFinishArgs& a, cudaStream_t s) {
    if (a.T <= 0) return;
    if (a.n_embd > 16 * 256 || a.n_embd % 256 != 0) {
        std::fprintf(stderr, "glm_batch hc_finish: n_embd %d unsupported\n", a.n_embd);
        g_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    hc_finish_kernel<<<a.T, 256, 0, s>>>(a);
    check("hc_finish");
}

void hc_fused(const float* block_out, const uint16_t* fn, const HcFinishArgs& a, cudaStream_t s) {
    if (a.T <= 0) return;
    hc_fused_kernel<<<a.T, 256, 0, s>>>(block_out, fn, a);
    check("hc_fused");
}

void kda_conv(const float* const proj[3], const float* const conv_w[3], const float* conv_state, float* const out[3],
              int T, int d_inner, int d_conv, cudaStream_t s) {
    if (T <= 0) return;
    Ptr3 p{{proj[0], proj[1], proj[2]}}, w{{conv_w[0], conv_w[1], conv_w[2]}};
    WPtr3 o{{out[0], out[1], out[2]}};
    const dim3 grid(nblk(d_inner), (unsigned) ((T + kConvRun - 1) / kConvRun), 3);
    switch (d_conv - 1) {
        case 0: kda_conv_kernel<0><<<grid, 256, 0, s>>>(p, w, conv_state, o, T, d_inner); break;
        case 1: kda_conv_kernel<1><<<grid, 256, 0, s>>>(p, w, conv_state, o, T, d_inner); break;
        case 2: kda_conv_kernel<2><<<grid, 256, 0, s>>>(p, w, conv_state, o, T, d_inner); break;
        case 3: kda_conv_kernel<3><<<grid, 256, 0, s>>>(p, w, conv_state, o, T, d_inner); break;
        case 4: kda_conv_kernel<4><<<grid, 256, 0, s>>>(p, w, conv_state, o, T, d_inner); break;
        case 5: kda_conv_kernel<5><<<grid, 256, 0, s>>>(p, w, conv_state, o, T, d_inner); break;
        case 6: kda_conv_kernel<6><<<grid, 256, 0, s>>>(p, w, conv_state, o, T, d_inner); break;
        case 7: kda_conv_kernel<7><<<grid, 256, 0, s>>>(p, w, conv_state, o, T, d_inner); break;
        default:
            std::fprintf(stderr, "glm batch: kda_conv: d_conv %d unsupported (1..8)\n", d_conv);
            g_errors.fetch_add(1, std::memory_order_relaxed);
            break;
    }
    check("kda_conv");
}

void kda_conv_state(const float* const proj[3], float* conv_state, int T, int d_inner, int d_conv, cudaStream_t s) {
    if (T <= 0) return;
    Ptr3 p{{proj[0], proj[1], proj[2]}};
    kda_conv_state_kernel<<<nblk(3 * (int64_t) d_inner), 256, 0, s>>>(p, conv_state, T, d_inner, d_conv);
    check("kda_conv_state");
}

void kda_rec(const float* q, const float* k, const float* v, const float* g1_raw, const float* dt_bias,
             const float* ssm_a, float lower_bound, const float* beta_raw, float* state, const float* g2_raw,
             const float* norm_w, float eps, int n_head, int T, void* out16, cudaStream_t s) {
    if (T <= 0) return;
    kda_rec_kernel<<<n_head, 256, 0, s>>>(q, k, v, g1_raw, dt_bias, ssm_a, lower_bound, beta_raw, state, g2_raw,
                                          norm_w, eps, n_head, T, (__half*) out16);
    check("kda_rec");
}

void kda_prep_g1_f16(const uint16_t* g1_f16, float* g1_out, const float* dt_bias, const float* ssm_a,
                     float lower_bound, int n_head, int T, cudaStream_t s) {
    if (T <= 0) return;
    const int DI = n_head * 128;
    const dim3 gg((unsigned) ((DI + 255) / 256), (unsigned) std::min(T, 128));
    kda_prep_g1_f16_kernel<<<gg, 256, 0, s>>>(g1_f16, g1_out, dt_bias, ssm_a, lower_bound, n_head, T);
    check("kda_prep_g1_f16");
}

void kda_rec_split(float* q, float* k, float* v, float* g1_raw, const float* dt_bias, const float* ssm_a,
                   float lower_bound, const float* beta_raw, float* state, const float* g2_raw, const float* norm_w,
                   float eps, int n_head, int T, void* out16, cudaStream_t s, int kv_split, bool qk_prepped,
                   bool g1_prepped, bool g2_f16) {
    if (T <= 0) return;
    if (qk_prepped) {
        if (!g1_prepped) {
            const int DI = n_head * 128;
            const dim3 gg((unsigned) ((DI + 255) / 256), (unsigned) std::min(T, 128));
            kda_prep_g1_kernel<<<gg, 256, 0, s>>>(g1_raw, dt_bias, ssm_a, lower_bound, n_head, T);
        }
    } else {
#if defined(MAYA_USE_HIP)
        const unsigned nblk = (unsigned) ((T * n_head + 3) / 4);
        kda_prep_hip_kernel<<<nblk, 128, 0, s>>>(q, k, g1_raw, dt_bias, ssm_a, lower_bound, n_head, T);
#else
        kda_prep_kernel<<<dim3((unsigned) T, (unsigned) n_head), 128, 0, s>>>(q, k, g1_raw, dt_bias, ssm_a, lower_bound,
                                                                             n_head);
#endif
    }
#if !defined(MAYA_USE_HIP)
    static const int kda_warp_mode = [] {
        const char* env = getenv("MAYA_GLM_KDA_WARP");
        return env != nullptr ? std::atoi(env) : 0;
    }();
    if (kda_warp_mode == 3) {
        kda_rec_cpasync_warp8_kernel<<<dim3((unsigned) n_head, 4), 256, 0, s>>>(q, k, v, g1_raw, beta_raw, state, n_head, T);
    } else if (kda_warp_mode == 8) {
        kda_rec_warp_cols_kernel<8><<<dim3((unsigned) n_head, 2), 256, 0, s>>>(q, k, v, g1_raw, beta_raw, state, n_head, T);
    } else if (kda_warp_mode == 4) {
        kda_rec_warp_cols_kernel<4><<<dim3((unsigned) n_head, 4), 256, 0, s>>>(q, k, v, g1_raw, beta_raw, state, n_head, T);
    } else if (kda_warp_mode == 1) {
        kda_rec_warp_kernel<<<dim3((unsigned) n_head, 16), 256, 0, s>>>(q, k, v, g1_raw, beta_raw, state, n_head, T);
    } else
#endif
    if (kv_split == 8)
        kda_rec_split_kernel<16><<<dim3((unsigned) n_head, 8), 256, 0, s>>>(q, k, v, g1_raw, beta_raw, state, n_head, T);
    else if (kv_split == 2) {
#if !defined(MAYA_USE_HIP)
        if (kda_warp_mode == 2)
            kda_rec_split_warp4_kernel<<<dim3((unsigned) n_head, 2), 256, 0, s>>>(q, k, v, g1_raw, beta_raw, state, n_head, T);
        else
#endif
        kda_rec_split_kernel<64><<<dim3((unsigned) n_head, 2), 256, 0, s>>>(q, k, v, g1_raw, beta_raw, state, n_head, T);
    }
    else
        kda_rec_split_kernel<32><<<dim3((unsigned) n_head, 4), 256, 0, s>>>(q, k, v, g1_raw, beta_raw, state, n_head, T);
#if defined(MAYA_USE_HIP)
    kda_out_hip_kernel<<<nblk, 128, 0, s>>>(v, g2_raw, norm_w, eps, n_head, T, (__half*) out16);
#else
    if (g2_f16)
        kda_out_kernel<true><<<dim3((unsigned) T, (unsigned) n_head), 128, 0, s>>>(v, g2_raw, norm_w, eps, n_head, (__half*) out16);
    else
        kda_out_kernel<false><<<dim3((unsigned) T, (unsigned) n_head), 128, 0, s>>>(v, g2_raw, norm_w, eps, n_head, (__half*) out16);
#endif
    check("kda_rec_split");
}

void kda_chunk_prep_all(float* q, float* k, float* g1_raw, const float* dt_bias, const float* ssm_a,
                        float lower_bound, int n_head, int T, cudaStream_t s) {
    if (T <= 0) return;
    kda_prep_log_kernel<<<dim3((unsigned) T, (unsigned) n_head), 128, 0, s>>>(q, k, g1_raw, dt_bias, ssm_a, lower_bound, n_head);
    check("kda_chunk_prep_all");
}

void kda_chunk_build(const float* q, const float* k, const float* log_d, const float* beta_raw,
                     float* K_dec, float* Q_dec, float* K_end, float* d_end, float* M_inv, float* A_qk,
                     int n_head, int c0, int L, cudaStream_t s) {
    kda_chunk_build_kernel<<<(unsigned) n_head, 256, 0, s>>>(q, k, log_d, beta_raw, K_dec, Q_dec, K_end, d_end, M_inv, A_qk, n_head, c0, L);
    check("kda_chunk_build");
}

void kda_chunk_wtilde(const float* v, const float* beta_raw, float* W_tilde, int n_head, int c0, int L, cudaStream_t s) {
    const int total = n_head * L * 128;
    kda_chunk_wtilde_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, s>>>(v, beta_raw, W_tilde, n_head, c0, L);
    check("kda_chunk_wtilde");
}

void kda_chunk_store_decay(const float* O_buf, float* v, float* state, const float* d_end,
                           int n_head, int c0, int L, cudaStream_t s) {
    const int o_tot = n_head * L * 128;
    const int s_tot = n_head * 128 * 128;
    const int blocks = (std::max(o_tot, s_tot) + 255) / 256;
    kda_chunk_store_decay_kernel<<<(unsigned) blocks, 256, 0, s>>>(O_buf, v, state, d_end, n_head, c0, L);
    check("kda_chunk_store_decay");
}

void kda_chunk_out_gate(const float* v, const float* g2_raw, const float* norm_w, float eps,
                        int n_head, int T, void* out16, cudaStream_t s) {
    if (T <= 0) return;
    kda_out_kernel<<<dim3((unsigned) T, (unsigned) n_head), 128, 0, s>>>(v, g2_raw, norm_w, eps, n_head, (__half*) out16);
    check("kda_chunk_out_gate");
}

void dsa_prep(const DsaPrepArgs& a, cudaStream_t s) {
    if (a.T <= 0) return;
    dsa_prep_kernel<<<dim3((unsigned) a.T, 3), 512, 0, s>>>(a);
    check("dsa_prep");
}

void dsa_pool(const float* ik_cache, const float* ig_cache, const float* ape, float* pooled, int idx_key, int kpool,
              int pool0, int n, cudaStream_t s, int ring) {
    if (n <= 0) return;
    dsa_pool_kernel<<<n, ((idx_key + 31) / 32) * 32, 0, s>>>(ik_cache, ig_cache, ape, pooled, idx_key, kpool, pool0,
                                                             ring);
    check("dsa_pool");
}

#if !defined(MAYA_USE_HIP)
// The tiled kernel's scores on the FP16 tensor cores (the default on CUDA; MAYA_GLM_DSA_SCORE=2 as well): the same tile - 4 tokens' 128 (token,
// head) query rows against 64 pools, the whole 128-long k in shared memory as FP16 - eight warps of 16 rows x 64 pools
// (four m16n16k16 accumulators), FP32 sums; the epilogue as the tiled one's (relu(dot) * w over the 32 heads, FP32).
constexpr int TC_LDA = 128 + 8, TC_LDC = 64 + 8;
constexpr size_t dsa_tc_smem() {
    return std::max((size_t) (128 + 64) * TC_LDA * 2, (size_t) 128 * TC_LDC * 4);
}
__global__ void __launch_bounds__(256) dsa_score_tc_kernel(const float* __restrict__ iq, const float* __restrict__ pooled,
                                                           const float* __restrict__ iw, int p0, int kpool, int T,
                                                           int max_vis, float* __restrict__ score, int score_ld) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    // Pascal (sm_6x): no tensor cores - dsa_score takes the FP32 tiled kernel there (major < 7), never this one
#else
    using namespace nvcuda;
    constexpr int H = 32, K = 128;
    extern __shared__ __align__(32) unsigned char sm_raw[];
    __shared__ float siw[4][H];
    __half* As = (__half*) sm_raw;            // [128 rows][TC_LDA]
    __half* Bs = As + 128 * TC_LDA;          // [64 pools][TC_LDA]
    float* Cs = (float*) sm_raw;             // [128 rows][TC_LDC] (after the products)
    const int t0 = blockIdx.y * TS_T, pbeg = blockIdx.x * TS_P;
    const int t_last = min(T, t0 + TS_T) - 1;
    if (pbeg >= (p0 + t_last + 1) / kpool) return;
    const int tid = threadIdx.x, warp = tid >> 5;
    if (tid < 4 * H) {
        const int ot = tid >> 5, h = tid & 31, tok = t0 + ot;
        siw[ot][h] = (tok < T) ? iw[(size_t) tok * H + h] : 0.0f;
    }
    for (int i = tid; i < 128 * (K / 4); i += 256) {
        const int r = i / (K / 4), k = (i % (K / 4)) * 4, t = t0 + (r >> 5);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (t < T) v = *(const float4*) (iq + ((size_t) t * H + (r & 31)) * K + k);
        __half2* d = (__half2*) (As + r * TC_LDA + k);
        d[0] = __floats2half2_rn(v.x, v.y);
        d[1] = __floats2half2_rn(v.z, v.w);
    }
    for (int i = tid; i < 64 * (K / 4); i += 256) {
        const int pp = i / (K / 4), k = (i % (K / 4)) * 4, p = pbeg + pp;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (p < max_vis) v = *(const float4*) (pooled + (size_t) p * K + k);
        __half2* d = (__half2*) (Bs + pp * TC_LDA + k);
        d[0] = __floats2half2_rn(v.x, v.y);
        d[1] = __floats2half2_rn(v.z, v.w);
    }
    __syncthreads();
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4];
#pragma unroll
    for (int n = 0; n < 4; ++n) wmma::fill_fragment(acc[n], 0.0f);
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
        wmma::load_matrix_sync(a, As + warp * 16 * TC_LDA + k, TC_LDA);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
            wmma::load_matrix_sync(b, Bs + n * 16 * TC_LDA + k, TC_LDA);
            wmma::mma_sync(acc[n], a, b, acc[n]);
        }
    }
    __syncthreads();   // (the operands are dead: the same storage holds the dots)
#pragma unroll
    for (int n = 0; n < 4; ++n) wmma::store_matrix_sync(Cs + warp * 16 * TC_LDC + n * 16, acc[n], TC_LDC, wmma::mem_row_major);
    __syncthreads();
    {   // 256 threads = 4 tokens x 64 pools: relu(dot) * w summed over the token's 32 heads
        const int ot = tid >> 6, op = tid & 63, tok = t0 + ot, p = pbeg + op;
        if (tok < T && p < (p0 + tok + 1) / kpool) {
            float sum = 0.0f;
#pragma unroll 8
            for (int h = 0; h < H; ++h) sum += fmaxf(Cs[(ot * 32 + h) * TC_LDC + op], 0.0f) * siw[ot][h];
            score[(size_t) tok * score_ld + p] = sum;
        }
    }
#endif
}
#endif

void dsa_score(const float* iq, const float* pooled, const float* iw, int key_dim, int idx_heads, int p0, int kpool,
               int T, int max_vis, float* score, int score_ld, cudaStream_t s) {
    if (T <= 0 || max_vis <= 0) return;
    // MAYA_GLM_DSA_SCORE=0: the warp-per-pool kernel (the tiled one needs idx_heads 32 and key_dim 128)
    static const bool tiled = [] {
        const char* v = getenv("MAYA_GLM_DSA_SCORE");
        return v == nullptr || std::atoi(v) != 0;
    }();
#if !defined(MAYA_USE_HIP)
    // (the default on CUDA; MAYA_GLM_DSA_SCORE=1: the FP32 tiled kernel, 0: the warp kernel) - 27K prompt dsa_index
    // 826 / 826 -> 495 / 495 ms, prompt 36.9 / 37.0 -> 36.6 / 36.6 s, the needle answered
    static const bool tc = getenv("MAYA_GLM_DSA_SCORE") == nullptr || std::atoi(getenv("MAYA_GLM_DSA_SCORE")) == 2;
    if (tc && idx_heads == 32 && key_dim == 128) {
        // per device (a split's cards each need the shared-memory opt-in; Pascal has no tensor cores): 0 not looked
        // at yet, 1 the tensor-core kernel, -1 the FP32 tiled one
        static int tc_dev[16] = {};
        int dev = 0;
        cudaGetDevice(&dev);
        if (dev < 0 || dev >= 16) dev = 0;
        if (tc_dev[dev] == 0) {
            int major = 0;
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
            tc_dev[dev] = major >= 7 && cudaFuncSetAttribute(dsa_score_tc_kernel,
                                                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                             (int) dsa_tc_smem()) == cudaSuccess
                              ? 1 : -1;
            cudaGetLastError();
        }
        if (tc_dev[dev] > 0) {
            dsa_score_tc_kernel<<<dim3((unsigned) ((max_vis + TS_P - 1) / TS_P), (unsigned) ((T + TS_T - 1) / TS_T)), 256,
                                  dsa_tc_smem(), s>>>(iq, pooled, iw, p0, kpool, T, max_vis, score, score_ld);
            check("dsa_score_tc");
            return;
        }
    }
#endif
    if (tiled && idx_heads == 32 && key_dim == 128) {
        dsa_score_tiled_kernel<<<dim3((unsigned) ((max_vis + TS_P - 1) / TS_P), (unsigned) ((T + TS_T - 1) / TS_T)), 256,
                                 0, s>>>(iq, pooled, iw, p0, kpool, T, max_vis, score, score_ld);
        check("dsa_score_tiled");
        return;
    }
    const size_t smem = ((size_t) idx_heads * key_dim + idx_heads) * sizeof(float);
    dsa_score_kernel<<<dim3((unsigned) ((max_vis + SCORE_POOLS - 1) / SCORE_POOLS), (unsigned) T), 256, smem, s>>>(
        iq, pooled, iw, key_dim, idx_heads, p0, kpool, score, score_ld);
    check("dsa_score");
}

void dsa_select(const float* score, int score_ld, int p0, int kpool, int top_pools_max, int tail, int T,
                int n_sel_max, int* cells, int* n_sel, cudaStream_t s) {
    if (T <= 0) return;
    dsa_select_kernel<<<T, 1024, 0, s>>>(score, score_ld, p0, kpool, top_pools_max, tail, n_sel_max, cells, n_sel);
    check("dsa_select");
}

#if !defined(MAYA_USE_HIP)
#include "glm_prompt_dsa_engine.cuh"   // dsa_indexer
#else
bool dsa_indexer(const float*, const float*, const float*, int, int, int, int, int, int, float*, int, int, int, int,
                 int*, int*, cudaStream_t, uint16_t*, int64_t) {
    return false;
}
#endif

bool mla_decode_v70(const float* q_abs, const uint16_t* lat, const int* cells, int n_sel, int n_head, int kv_lora,
                    float scale, float* ctx, float* part, int part_cap, cudaStream_t s, bool lat_q8) {
#if defined(MAYA_USE_HIP)
    (void) q_abs, (void) lat, (void) cells, (void) n_sel, (void) n_head, (void) kv_lora, (void) scale, (void) ctx;
    (void) part, (void) part_cap, (void) s, (void) lat_q8;
    return false;   // (Volta only)
#else
    // Volta (sm_70 / sm_72) only, and the v70 kernel's shapes; MAYA_GLM_MLA_V70=0: the F32 split kernel (A/B)
    static const bool want = [] {
        const char* v = getenv("MAYA_GLM_MLA_V70");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (!want || kv_lora != 512 || n_head % T2_H != 0 || n_sel <= 0 || part == nullptr) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 16) return false;
    static int ok[16] = {};
    static int sms[16] = {};
    if (ok[dev] == 0) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
        ok[dev] = major == 7 && minor < 5 &&
                          cudaFuncSetAttribute(mla_attn_v70_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               (int) kV7Smem) == cudaSuccess
                      ? 1
                      : -1;
        cudaGetLastError();
        if (ok[dev] == 1) std::fprintf(stderr, "glm_batch: CUDA%d decode attention: the split one-pass kernel (mma.m8n8k4)\n", dev);
    }
    if (ok[dev] != 1) return false;
    // splits of whole 32-cell tiles, about one block a multiprocessor over the head groups (MAYA_GLM_MLA_V70_SPLITS:
    // the splits a head group wants), at most 64 (the combine's weights) and the partial buffer's capacity
    static const int want_splits = [] {
        const char* v = getenv("MAYA_GLM_MLA_V70_SPLITS");
        return v ? std::max(1, std::atoi(v)) : 0;
    }();
    const int groups = n_head / T2_H;
    const int target = std::min(64, std::min(part_cap, want_splits > 0 ? want_splits : std::max(1, sms[dev] / groups)));
    const int tiles = (n_sel + T2_C - 1) / T2_C;
    const int cblk = T2_C * ((tiles + target - 1) / target);
    const int n_split = (n_sel + cblk - 1) / cblk;
    mla_attn_v70_kernel<true><<<dim3((unsigned) n_split, (unsigned) groups), 256, kV7Smem, s>>>(
        q_abs, lat, cells, nullptr, n_sel, n_head, scale, ctx, lat_q8, cblk, part);
    mla_dec_combine_kernel<<<dim3((unsigned) n_head, (unsigned) (kv_lora / 128)), 128, 0, s>>>(part, n_split, n_head, ctx);
    return true;
#endif
}

// whether the rows' v70 attention runs on this device (Volta sm_70/sm_72, the kernel's shared memory); the device
// check once, shared by mla_rows_v70_ok and mla_attend_rows_v70 (as mla_decode_v70's ok[16])
#if !defined(MAYA_USE_HIP)
static bool v70_rows_ready(int dev) {
    static int ok[16] = {};
    if (ok[dev] == 0) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        ok[dev] = major == 7 && minor < 5 &&
                          cudaFuncSetAttribute(mla_attn_rows_v70_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               (int) kV7Smem) == cudaSuccess
                      ? 1
                      : -1;
        cudaGetLastError();
        if (ok[dev] == 1)
            std::fprintf(stderr, "glm_batch: CUDA%d the rows' attention: the split one-pass kernel (mma.m8n8k4)\n", dev);
    }
    return ok[dev] == 1;
}
#endif

// glmf's mla_rows_ok's Volta tier: this device runs mla_attend_rows_v70 (sm_70, kv_lora 512, the opt-outs as
// mla_decode_v70's: MAYA_GLM_MLA_V70=0 keeps the rows per-row)
bool mla_rows_v70_ok(int kv_lora) {
#if defined(MAYA_USE_HIP)
    (void) kv_lora;
    return false;   // (Volta only)
#else
    static const bool want = [] {
        const char* v = getenv("MAYA_GLM_MLA_V70");
        return v == nullptr || std::atoi(v) != 0;
    }();
    if (!want || kv_lora != 512) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 16) return false;
    return v70_rows_ready(dev);
#endif
}

// the batched rows' attention on Volta (glmf::mla_attend_rows's second tier, as mla_split_attend's): up to kV7RTok
// rows a launch, each its own latents and cells, at most kV7NC splits a row into the caller's part
// (mla_rows_part_floats a token) and the merge into ctx.  The arithmetic is mla_decode_v70's per tile; a row's
// splits are its own 16 slots (mla_decode_v70 targets the SM count), so its sums match mla()'s only to rounding
bool mla_attend_rows_v70(const float* q_abs, int64_t q_stride, const uint16_t* const* lat, const int* const* cells,
                         const int* n_sel, int T, int n_head, int qk_nope, int kv_lora, float* ctx, int64_t ctx_stride,
                         float* part, int part_tokens, cudaStream_t s, bool lat_q8) {
#if defined(MAYA_USE_HIP)
    (void) q_abs, (void) q_stride, (void) lat, (void) cells, (void) n_sel, (void) T, (void) n_head, (void) qk_nope;
    (void) kv_lora, (void) ctx, (void) ctx_stride, (void) part, (void) part_tokens, (void) s, (void) lat_q8;
    return false;   // (Volta only)
#else
    if (T < 1 || n_head % T2_H != 0 || part == nullptr || part_tokens < 1 || !mla_rows_v70_ok(kv_lora)) return false;
    const int G = std::max(1, std::min(part_tokens, kV7RTok));
    const float scale = 1.0f / std::sqrt((float) qk_nope);   // (mla_split_attend's v70 tier's scale)
    for (int t0 = 0; t0 < T; t0 += G) {
        const int nt = std::min(G, T - t0);
        MlaV7Rows rt{};
        for (int i = 0; i < nt; ++i) {
            rt.n_sel[i] = n_sel[t0 + i];
            rt.lat[i] = lat[t0 + i];
            rt.cells[i] = cells[t0 + i];
        }
        mla_attn_rows_v70_kernel<<<dim3((unsigned) kV7NC, (unsigned) (n_head / T2_H), (unsigned) nt), 256, kV7Smem, s>>>(
            q_abs + (size_t) t0 * q_stride, q_stride, rt, n_head, scale, part, lat_q8);
        mla_dec_combine_rows_v70<<<dim3((unsigned) n_head, (unsigned) (kv_lora / 128), (unsigned) nt), 128, 0, s>>>(
            part, rt, n_head, ctx + (size_t) t0 * ctx_stride, ctx_stride);
    }
    return true;
#endif
}

void mla_attn(const float* q_abs, const uint16_t* lat, const int* cells, const int* n_sel, int n_sel_max, int n_head,
              int kv_lora, float scale, int T, float* ctx, cudaStream_t s, bool lat_q8) {
    if (T <= 0) return;
    if (kv_lora != 512 || n_head <= 0) {
        std::fprintf(stderr, "glm_batch mla_attn: kv_lora %d / n_head %d unsupported\n", kv_lora, n_head);
        g_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const dim3 grid((unsigned) T, (unsigned) ((n_head + MB_HG - 1) / MB_HG));
#if !defined(MAYA_USE_HIP)
    // per device, the prompt attention kernel: 0 not chosen yet, 1 tensor cores with O in shared memory (91 KB: Volta,
    // and Ampere+ with MAYA_GLM_PREFILL_ATTN=wmma), 2 tensor cores with O in registers (58 KB: Turing, sm_75 - its
    // rescale assumes the sm_75+ fragment layout), 3 mma.sync, 32 heads a block (Ampere and newer), -1 the F32 kernel
    static int tc_ok[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) dev = 0;
    // MAYA_GLM_PREFILL_ATTN=f32: the F32 kernel; =tcreg: the register kernel on sm_75+ (A/B, e.g. on Ampere); =wmma:
    // the 91 KB kernel on Ampere+ instead of the mma.sync one;
    // MAYA_GLM_PREFILL_ATTN_CHECK=1 (debug): the chosen tensor-core kernel and the F32 one, compared
    static const char* attn_mode = getenv("MAYA_GLM_PREFILL_ATTN");
    static const bool f32_only = attn_mode != nullptr && std::strcmp(attn_mode, "f32") == 0;
    static const bool want_reg = attn_mode != nullptr && std::strcmp(attn_mode, "tcreg") == 0;
    static const bool want_wmma = attn_mode != nullptr && std::strcmp(attn_mode, "wmma") == 0;
    static const bool want_mma64 = attn_mode != nullptr && std::strcmp(attn_mode, "mma64") == 0;
    static const bool check_tc = getenv("MAYA_GLM_PREFILL_ATTN_CHECK") != nullptr;
    if (tc_ok[dev] == 0) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        const bool reg_layout = major * 10 + minor >= 75;   // the register kernel's fragment layout
        const auto fits = [](const void* k, size_t bytes) {
            const bool ok = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes) ==
                            cudaSuccess;
            cudaGetLastError();
            return ok;
        };
        tc_ok[dev] = -1;
        static const bool mla_f16_acc = [] {
            const char* v = getenv("MAYA_GLM_MLA_F16_ACC");
            return v != nullptr && std::atoi(v) != 0;
        }();
        if (major >= 8 && want_mma64 && n_head % M64_H == 0 &&
            fits((const void*) (mla_f16_acc ? mla_attn_mma64_kernel<true, true, false> : mla_attn_mma64_kernel<false, true, false>), kM64Smem) &&
            fits((const void*) (mla_f16_acc ? mla_attn_mma64_kernel<true, false, false> : mla_attn_mma64_kernel<false, false, false>), kM64Smem))
            tc_ok[dev] = 4;
        else if (major >= 8 && !want_reg && !want_wmma &&
            fits((const void*) mla_attn_mma_kernel, kMtSmem))
            tc_ok[dev] = 3;
        else if (major >= 7 && n_head % MB_HG == 0 && !(want_reg && reg_layout) && fits((const void*) mla_attn_tc_kernel, kTcSmem))
            tc_ok[dev] = 1;
        else if (reg_layout && fits((const void*) mla_attn_tc_reg_kernel, kTcRegSmem))
            tc_ok[dev] = 2;
        std::fprintf(stderr, "glm_batch: CUDA%d prompt attention on the %s\n", dev,
                     f32_only || tc_ok[dev] < 0 ? "F32 cores"
                     : tc_ok[dev] == 2          ? "tensor cores (context in registers)"
                     : tc_ok[dev] == 4          ? "tensor cores (mma.sync, 64 heads a block)"
                     : tc_ok[dev] == 3          ? "tensor cores (mma.sync, 32 heads a block)"
                                                : "tensor cores");
    }
    if (tc_ok[dev] > 0 && !f32_only) {
        // Volta: the two-pass kernel, 32 heads a block, unless MAYA_GLM_PREFILL_ATTN=tc (the 16-head one).  V100,
        // Maya-S24, 27K prompts: dsa_attn 22.5 / 23.2 -> 12.2 / 12.5 s, the prompt's GPU time 78.5 / 82.1 -> 70.5 /
        // 72.3 s; rel L2 against the F32 kernel 4.4-5.2e-5 (the 16-head one's)
        static const bool want_tc2 = attn_mode == nullptr || std::strcmp(attn_mode, "tc") != 0;
        // the shared-memory attribute is per GPU: set on each one (once set only on the first, a split's later GPUs
        // failed the launch and their layers read stale attention)
        static int tc2_ok[16] = {};
        if (tc2_ok[dev] == 0) {
            tc2_ok[dev] = cudaFuncSetAttribute(mla_attn_tc2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               (int) kT2Smem) == cudaSuccess ? 1 : -1;
            cudaGetLastError();
        }
        // the one-pass kernel (mla_attn_v70_kernel) by default on Volta (sm_70 / sm_72); MAYA_GLM_PREFILL_ATTN=tc2:
        // the two-pass one.  Maya-S24, one V100: dsa_attn of a 27K prompt 6.87 -> 4.09 s, prompts 2K / 8K / 27K +4 / +9 /
        // +9 %; KL against tc2 0.0119 where the exact F32 kernel's is 0.0124; needles 6 / 6 at 40K and 100K (128K context)
        static const bool want_v70 = attn_mode == nullptr || std::strcmp(attn_mode, "v70") == 0;
        static int v70_ok[16] = {};
        if (v70_ok[dev] == 0) {
            int major = 0, minor = 0;
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
            v70_ok[dev] = want_v70 && major == 7 && minor < 5 &&
                          cudaFuncSetAttribute(mla_attn_v70_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               (int) kV7Smem) == cudaSuccess ? 1 : -1;
            cudaGetLastError();
            if (v70_ok[dev] == 1)
                std::fprintf(stderr, "glm_batch: CUDA%d prompt attention: the one-pass kernel (mma.m8n8k4)\n", dev);
        }
        if (tc_ok[dev] == 1 && v70_ok[dev] == 1 && n_head % T2_H == 0)
            mla_attn_v70_kernel<false><<<dim3((unsigned) T, (unsigned) (n_head / T2_H)), 256, kV7Smem, s>>>(
                q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, ctx, lat_q8);
        else if (tc_ok[dev] == 1 && want_tc2 && tc2_ok[dev] == 1 && n_head % T2_H == 0)
            mla_attn_tc2_kernel<<<dim3((unsigned) T, (unsigned) (n_head / T2_H)), 256, kT2Smem, s>>>(
                q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, ctx, lat_q8);
        else if (tc_ok[dev] == 4) {
            static const bool mla_f16_acc = [] {
                const char* v = getenv("MAYA_GLM_MLA_F16_ACC");
                return v != nullptr && std::atoi(v) != 0;
            }();
            if (mla_f16_acc) {
                if (lat_q8)
                    mla_attn_mma64_kernel<true, true, false><<<dim3((unsigned) T, (unsigned) (n_head / M64_H)), 512, kM64Smem, s>>>(
                        q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, ctx);
                else
                    mla_attn_mma64_kernel<true, false, false><<<dim3((unsigned) T, (unsigned) (n_head / M64_H)), 512, kM64Smem, s>>>(
                        q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, ctx);
            } else {
                if (lat_q8)
                    mla_attn_mma64_kernel<false, true, false><<<dim3((unsigned) T, (unsigned) (n_head / M64_H)), 512, kM64Smem, s>>>(
                        q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, ctx);
                else
                    mla_attn_mma64_kernel<false, false, false><<<dim3((unsigned) T, (unsigned) (n_head / M64_H)), 512, kM64Smem, s>>>(
                        q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, ctx);
            }
        }
        else if (tc_ok[dev] == 3)
            mla_attn_mma_kernel<<<dim3((unsigned) T, (unsigned) ((n_head + MT_H - 1) / MT_H)), 256, kMtSmem, s>>>(
                q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, ctx, lat_q8);
        else if (tc_ok[dev] == 2)
            mla_attn_tc_reg_kernel<<<grid, 256, kTcRegSmem, s>>>(q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, ctx, lat_q8);
        else
            mla_attn_tc_kernel<<<grid, 256, kTcSmem, s>>>(q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, ctx, lat_q8);
        check("mla_attn_tc");
        if (check_tc) {
            const size_t n = (size_t) T * n_head * 512;
            float* ref = nullptr;
            if (cudaMalloc(&ref, n * sizeof(float)) == cudaSuccess) {
                mla_attn_kernel<<<grid, 256, kF32Smem, s>>>(q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, ref, lat_q8);
                std::vector<float> A(n), B(n);
                cudaStreamSynchronize(s);
                cudaMemcpy(A.data(), ctx, n * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(B.data(), ref, n * sizeof(float), cudaMemcpyDeviceToHost);
                cudaFree(ref);
                double num = 0, den = 0, worst = 0;
                for (size_t r = 0; r < (size_t) T * n_head; ++r) {
                    double rn = 0, rd = 0;
                    for (int j = 0; j < 512; ++j) {
                        const double d = (double) A[r * 512 + j] - B[r * 512 + j];
                        rn += d * d;
                        rd += (double) B[r * 512 + j] * B[r * 512 + j];
                    }
                    num += rn;
                    den += rd;
                    worst = std::max(worst, std::sqrt(rn / std::max(1e-30, rd)));
                }
                std::fprintf(stderr, "glm_batch attention check: %d tokens, rel L2 %.3e, worst head %.3e\n", T,
                             std::sqrt(num / std::max(1e-30, den)), worst);
            }
            cudaGetLastError();
        }
        return;
    }
#endif
    mla_attn_kernel<<<grid, 256, kF32Smem, s>>>(q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, ctx, lat_q8);
    check("mla_attn");
}

#if !defined(MAYA_USE_HIP)
bool mla_attn_f16q_mma64_ok(int n_head, int kv_lora) {
    if (kv_lora != M64_KV || n_head <= 0 || n_head % M64_H != 0) return false;
    static const char* attn_mode = getenv("MAYA_GLM_PREFILL_ATTN");
    if (attn_mode == nullptr || std::strcmp(attn_mode, "mma64") != 0) return false;
    if (getenv("MAYA_GLM_PREFILL_ATTN_CHECK") != nullptr) return false;
    static const bool mla_f16_acc = [] {
        const char* v = getenv("MAYA_GLM_MLA_F16_ACC");
        return v != nullptr && std::atoi(v) != 0;
    }();
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int cached = ok[dev].load(std::memory_order_relaxed);
    if (cached == 0) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        auto fits = [](const void* k) {
            const bool r = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kM64Smem) == cudaSuccess;
            if (!r) cudaGetLastError();
            return r;
        };
        cached = (major >= 8 &&
                  fits((const void*) (mla_f16_acc ? mla_attn_mma64_kernel<true, true, true> : mla_attn_mma64_kernel<false, true, true>)) &&
                  fits((const void*) (mla_f16_acc ? mla_attn_mma64_kernel<true, false, true> : mla_attn_mma64_kernel<false, false, true>)))
                 ? 1 : -1;
        ok[dev].store(cached, std::memory_order_relaxed);
    }
    return cached == 1;
}

void mla_attn_f16q_mma64(const uint16_t* q16, const uint16_t* lat, const int* cells, const int* n_sel, int n_sel_max,
                         int n_head, int kv_lora, float scale, int T, float* ctx, cudaStream_t s, bool lat_q8) {
    if (T <= 0) return;
    static const bool mla_f16_acc = [] {
        const char* v = getenv("MAYA_GLM_MLA_F16_ACC");
        return v != nullptr && std::atoi(v) != 0;
    }();
    const dim3 gr((unsigned) T, (unsigned) (n_head / M64_H));
    if (mla_f16_acc) {
        if (lat_q8)
            mla_attn_mma64_kernel<true, true, true><<<gr, 512, kM64Smem, s>>>(
                q16, lat, cells, n_sel, n_sel_max, n_head, scale, ctx);
        else
            mla_attn_mma64_kernel<true, false, true><<<gr, 512, kM64Smem, s>>>(
                q16, lat, cells, n_sel, n_sel_max, n_head, scale, ctx);
    } else {
        if (lat_q8)
            mla_attn_mma64_kernel<false, true, true><<<gr, 512, kM64Smem, s>>>(
                q16, lat, cells, n_sel, n_sel_max, n_head, scale, ctx);
        else
            mla_attn_mma64_kernel<false, false, true><<<gr, 512, kM64Smem, s>>>(
                q16, lat, cells, n_sel, n_sel_max, n_head, scale, ctx);
    }
    check("mla_attn_f16q_mma64");
}
#endif

#if defined(MAYA_USE_HIP)
void mla_attn_f16q(const uint16_t* q16, const uint16_t* lat, const int* cells, const int* n_sel, int n_sel_max,
                   int n_head, int kv_lora, float scale, int T, float* ctx, cudaStream_t s, bool lat_q8) {
    if (T <= 0) return;
    if (kv_lora != 512 || n_head % HW_HG != 0) {
        std::fprintf(stderr, "glm_batch mla_attn_f16q: kv_lora %d / n_head %d unsupported\n", kv_lora, n_head);
        g_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    // kHwSmem is below the 64 KiB a workgroup may take without opting in
    const dim3 grid((unsigned) T, (unsigned) (n_head / HW_HG));
    mla_attn_wmma_kernel<<<grid, 256, kHwSmem, s>>>((const _Float16*) q16, lat, cells, n_sel, n_sel_max, n_head, scale, ctx,
                                                    lat_q8);
    check("mla_attn_wmma");
}

bool mla_wmma2_supported() { const int a = mla_wmma2_arch(); return a == 1 || a == 2 || a == 4; }
bool mla_wmma2_default() { const int a = mla_wmma2_arch(); return a == 1 || a == 2 || a == 4; }
bool mla_mfma_supported() { return mla_wmma2_arch() == 5; }

void mla_attn_wmma2(const float* q_abs, const uint16_t* lat, const int* cells, const int* n_sel, int n_sel_max,
                    int n_head, int kv_lora, float scale, int T, float* ctx, cudaStream_t s, bool lat_q8) {
    if (T <= 0) return;
    if (kv_lora != 512 || n_head % 16 != 0) {
        std::fprintf(stderr, "glm_batch mla_attn_wmma2: kv_lora %d / n_head %d unsupported\n", kv_lora, n_head);
        g_errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const dim3 grid((unsigned) T, (unsigned) (n_head / 16));
    if (mla_wmma2_arch() == 5)
        mla_attn_mfma_kernel<<<grid, 256, 0, s>>>(q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, ctx, lat_q8);
    else {
        static const bool use_32h = [] {
            const char* v = std::getenv("MAYA_GLM_MLA_W2_32H");
            return v == nullptr || std::atoi(v) != 0;
        }();
        if (use_32h && lat_q8 && n_head % 32 == 0) {
            const dim3 grid32((unsigned) T, (unsigned) (n_head / 32));
            mla_attn_wmma2_32h_kernel<<<grid32, 256, 0, s>>>(q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, ctx,
                                                             lat_q8);
        } else {
            mla_attn_wmma2_kernel<<<grid, 256, 0, s>>>(q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, ctx, lat_q8);
        }
    }
    check("mla_attn_wmma2");
}
#endif

// the row norms take n_embd a multiple of 256 up to 32 x 256 = 8192 (kMaxEmbd); anything else is refused and counted
bool rows_shape_ok(const char* what, int n_embd) {
    if (n_embd > 0 && n_embd <= 32 * 256 && n_embd % 256 == 0) return true;
    refused(what, n_embd);
    return false;
}

void head_rows(const float* R, const float* w, float eps, int T, int n_embd, float* h, cudaStream_t s) {
    if (T <= 0) return;
    if (!rows_shape_ok("head_rows", n_embd)) return;
    if (n_embd <= 16 * 256) head_rows_kernel<16><<<T, 256, 0, s>>>(R, w, eps, n_embd, h);
    else head_rows_kernel<32><<<T, 256, 0, s>>>(R, w, eps, n_embd, h);
    check("head_rows");
}

void mtp_in_rows(const float* emb, const float* h, const float* enorm, const float* hnorm, float eps, int T, int n_embd,
                 void* out16, cudaStream_t s) {
    if (T <= 0) return;
    if (!rows_shape_ok("mtp_in_rows", n_embd)) return;
    if (n_embd <= 16 * 256) mtp_in_rows_kernel<16><<<T, 256, 0, s>>>(emb, h, enorm, hnorm, eps, n_embd, (__half*) out16);
    else mtp_in_rows_kernel<32><<<T, 256, 0, s>>>(emb, h, enorm, hnorm, eps, n_embd, (__half*) out16);
    check("mtp_in_rows");
}

void rms_rows(const float* in, const float* w, float eps, int T, int n_embd, float* x, void* x16, cudaStream_t s) {
    if (T <= 0) return;
    if (!rows_shape_ok("rms_rows", n_embd)) return;
    if (n_embd <= 16 * 256) rms_rows_kernel<16><<<T, 256, 0, s>>>(in, w, eps, n_embd, x, (__half*) x16);
    else rms_rows_kernel<32><<<T, 256, 0, s>>>(in, w, eps, n_embd, x, (__half*) x16);
    check("rms_rows");
}

void route(const float* logits, const float* bias, int n_expert, int k, float w_scale, bool norm_w, int T, int* ids,
           float* w, cudaStream_t s) {
    if (T <= 0) return;
    route_kernel<<<T, 256, 0, s>>>(logits, bias, n_expert, k, w_scale, norm_w ? 1 : 0, ids, w);
    check("route");
}

__global__ void copy_i32_kernel(const int* __restrict__ src, int* dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

void copy_i32(const int* src, int* dst, int n, cudaStream_t s) {
    if (n <= 0) return;
    copy_i32_kernel<<<nblk(n), 256, 0, s>>>(src, dst, n);
    check("copy_i32");
}

void expert_count(const int* ids, int n, int n_expert, int* counts, int* rank, cudaStream_t s) {
    expert_count_kernel<<<n_expert, 256, 0, s>>>(ids, n, counts, rank);
    check("expert_count");
}

void expert_scatter(const int* ids, const int* rank, const int* base, int n, int k, int* row_tok, int* pos,
                    cudaStream_t s) {
    if (n <= 0) return;
    expert_scatter_kernel<<<nblk(n), 256, 0, s>>>(ids, rank, base, n, k, row_tok, pos);
    check("expert_scatter");
}

void swiglu_rows(const float* gu, float* h, int rows, int n_ff, float limit, cudaStream_t s, int ld_h) {
    if (rows <= 0) return;
    swiglu_rows_kernel<<<nblk((int64_t) rows * n_ff), 256, 0, s>>>(gu, h, rows, n_ff, ld_h > 0 ? ld_h : n_ff, limit);
    check("swiglu_rows");
}

void swiglu_rows_h16(const float* gu, void* h16, int rows, int n_ff, float limit, cudaStream_t s, int ld_h) {
    if (rows <= 0) return;
    swiglu_rows_h16_kernel<<<nblk((int64_t) rows * n_ff), 256, 0, s>>>(gu, (uint16_t*) h16, rows, n_ff,
                                                                       ld_h > 0 ? ld_h : n_ff, limit);
    check("swiglu_rows_h16");
}

void swiglu_f16(const float* gate, const float* up, void* h16, int64_t n, float limit, cudaStream_t s) {
    if (n <= 0) return;
    swiglu_f16_kernel<<<nblk(n), 256, 0, s>>>(gate, up, (__half*) h16, n, limit);
    check("swiglu_f16");
}

void moe_combine_add(const float* out, int base, int lo, int hi, const int* pos, const float* w, int T, int k, int n_embd,
                     float* ffn, cudaStream_t s) {
    if (T <= 0 || hi <= lo) return;
    moe_combine_add_kernel<<<T, 256, 0, s>>>(out, base, lo, hi, pos, w, k, n_embd, ffn);
    check("moe_combine_add");
}

void moe_combine(const float* out, const int* pos, const float* w, const float* sh, int T, int k, int n_embd,
                 float* ffn, cudaStream_t s) {
    if (T <= 0) return;
    moe_combine_kernel<<<T, 256, 0, s>>>(out, pos, w, sh, k, n_embd, ffn);
    check("moe_combine");
}

}  // namespace maya::kernels::glmb
