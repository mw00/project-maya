// Project Maya - nemochonk
//
// CUDA backend for NemoChonk: weights stay in their GGUF block formats (Q8_0, MXFP4, F32) on the devices; layers are
// split across the selected GPUs by weight bytes; a token runs through the layers in order (the activation crosses
// devices through a pinned host buffer). All sequences keep their GDP states and sparse-attention caches on the
// device of the layer they belong to.
#include "nc_cpu_moe.h"
#include "nc_cuda.h"
#include "nc_mixed_plan.h"
#include "nc_model.h"
#include "nc_uma_plan.h"
#include "nc_threads.h"
#include "nc_tiers.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
#include <mma.h>
#endif
#if defined(MAYA_USE_SYCL)
#include <cublas_v2.h>
#endif
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace {

#define NCCK(call)                                                                                   \
    do {                                                                                             \
        cudaError_t _e = (call);                                                                     \
        if (_e != cudaSuccess) {                                                                     \
            throw nc::error(std::string(#call " failed: ") + cudaGetErrorString(_e));                 \
        }                                                                                            \
    } while (0)

__device__ __forceinline__ float nc_e2m1_x2(int code) {
    const int m = code & 7;
    if (m == 0) { return 0.0f; }
    const uint32_t sign = (uint32_t) (code & 8) << 28;
    if (m == 1) { return __uint_as_float(sign | 0x3f800000u); }
    const uint32_t exp  = (uint32_t) ((m >> 1) + 127) << 23;
    const uint32_t mant = (uint32_t) (m & 1) << 22;
    return __uint_as_float(sign | exp | mant);
}

__device__ __forceinline__ float nc_load_f16(const uint8_t * p) {
    const uint16_t h = (uint16_t) p[0] | ((uint16_t) p[1] << 8);
    return __half2float(*reinterpret_cast<const __half *>(&h));
}

__device__ __forceinline__ float nc_load_bf16(uint16_t u) {
    return __uint_as_float((uint32_t) u << 16);
}
__device__ __forceinline__ float nc_bf16_lo(uint32_t u) {
    return __uint_as_float(u << 16);
}
__device__ __forceinline__ float nc_bf16_hi(uint32_t u) {
    return __uint_as_float(u & 0xffff0000u);
}
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
__device__ __forceinline__ uint4 nc_bf16x8_to_h8(uint4 wu) {
    alignas(16) __half2 h[4];
    h[0] = __floats2half2_rn(nc_bf16_lo(wu.x), nc_bf16_hi(wu.x));
    h[1] = __floats2half2_rn(nc_bf16_lo(wu.y), nc_bf16_hi(wu.y));
    h[2] = __floats2half2_rn(nc_bf16_lo(wu.z), nc_bf16_hi(wu.z));
    h[3] = __floats2half2_rn(nc_bf16_lo(wu.w), nc_bf16_hi(wu.w));
    return *reinterpret_cast<const uint4 *>(&h[0]);
}
#endif

#if defined(MAYA_USE_SYCL)
using nc_sumexp_t = float;
#else
using nc_sumexp_t = double;
#endif

// 2^(c - 128): the MXFP4 E8M0 scale that goes with the doubled E2M1 table
__device__ __forceinline__ float nc_e8m0_half(uint8_t c) {
    const uint32_t bits = (c >= 2) ? ((uint32_t) (c - 1u) << 23) : (1u << (21u + c));
    return __uint_as_float(bits);
}

#if defined(MAYA_USE_HIP) || defined(MAYA_USE_SYCL)
__device__ __forceinline__ void nc_dev_memcpy(void * dst, const void * src, size_t n) {
#if defined(__HIP_PLATFORM_AMD__) || defined(MAYA_USE_HIP) || defined(MAYA_USE_SYCL)
    __builtin_memcpy(dst, src, n);
#else
    memcpy(dst, src, n);
#endif
}
#endif

__device__ __forceinline__ float nc_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) { v += __shfl_down_sync(0xffffffffu, v, off); }
    return __shfl_sync(0xffffffffu, v, 0);
}
__device__ __forceinline__ float nc_warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) { v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off)); }
    return __shfl_sync(0xffffffffu, v, 0);
}
__device__ __forceinline__ float nc_block_sum(float v, float * red) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int nw   = blockDim.x >> 5;
    v = nc_warp_sum(v);
    if (lane == 0) { red[wid] = v; }
    __syncthreads();
    if (wid == 0) {
        float w = (lane < nw) ? red[lane] : 0.0f;
        w = nc_warp_sum(w);
        if (lane == 0) { red[0] = w; }
    }
    __syncthreads();
    return red[0];
}
__device__ __forceinline__ float nc_block_max(float v, float * red) {
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    const int nw   = blockDim.x >> 5;
    v = nc_warp_max(v);
    if (lane == 0) { red[wid] = v; }
    __syncthreads();
    if (wid == 0) {
        float w = (lane < nw) ? red[lane] : -3.402823466e+38f;
        w = nc_warp_max(w);
        if (lane == 0) { red[0] = w; }
    }
    __syncthreads();
    return red[0];
}

// ---------------------------------------------------------------- matrix-vector products

__global__ void gemv_f32_kernel(const float * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                                int n_out, int n_in) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= n_out) { return; }
    const float * r = W + (size_t) row * (size_t) n_in;
    float acc = 0.0f;
    if ((n_in & 3) == 0) {
        const int n4 = n_in >> 2;
        const float4 * r4 = reinterpret_cast<const float4 *>(r);
        const float4 * x4 = reinterpret_cast<const float4 *>(x);
        for (int i = lane; i < n4; i += 32) {
            const float4 wv = __ldg(&r4[i]);
            const float4 xv = __ldg(&x4[i]);
            acc += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
        }
    } else {
        for (int i = lane; i < n_in; i += 32) { acc += r[i] * x[i]; }
    }
    acc = nc_warp_sum(acc);
    if (lane == 0) { y[row] = acc; }
}

template <int NT, bool RELU2 = false>
__global__ void gemm_f32_tile_kernel(const float * __restrict__ W, const float * __restrict__ x, int x_stride,
                                     float * __restrict__ y, int y_stride, int n_out, int n_in, int T) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + warp;
    const int t0   = (int) blockIdx.y * NT;
    if (row >= n_out || t0 >= T) { return; }
    const int m = (T - t0 < NT) ? (T - t0) : NT;
    const float * r  = W + (size_t) row * (size_t) n_in;
    const float * xb = x + (size_t) t0 * (size_t) x_stride;
    float *       yb = y + (size_t) t0 * (size_t) y_stride;
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc[t] = 0.0f; }
    if ((n_in & 3) == 0 && (x_stride & 3) == 0) {
        const int n4  = n_in >> 2;
        const int xs4 = x_stride >> 2;
        const float4 * r4 = reinterpret_cast<const float4 *>(r);
        const float4 * x4 = reinterpret_cast<const float4 *>(xb);
        for (int i = lane; i < n4; i += 32) {
            const float4 wv = __ldg(&r4[i]);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < m) {
                    const float4 xv = __ldg(&x4[(size_t) t * xs4 + i]);
                    acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
                }
            }
        }
    } else {
        for (int i = lane; i < n_in; i += 32) {
            const float wv = r[i];
            for (int t = 0; t < m; ++t) { acc[t] += wv * xb[(size_t) t * x_stride + i]; }
        }
    }
    for (int t = 0; t < m; ++t) {
        float s = nc_warp_sum(acc[t]);
        if (lane == 0) {
            if (RELU2) {
                s = 16.0f * tanhf(s / 16.0f);
                s = fmaxf(s, 0.0f);
                s = s * s;
            }
            yb[(size_t) t * y_stride + row] = s;
        }
    }
}

__global__ void gemv_q8_0_kernel(const uint8_t * __restrict__ W, const float * __restrict__ x,
                                 float * __restrict__ y, int n_out, int n_in) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= n_out) { return; }
    const int     nb = n_in >> 5;
    const uint8_t * r = W + (size_t) row * (size_t) nb * 34u;
    float         acc0 = 0.0f, acc1 = 0.0f;
    int b = 0;
    for (; b + 1 < nb; b += 2) {
        const uint8_t * b0 = r + (size_t) b * 34u;
        const uint8_t * b1 = b0 + 34u;
        const float d0 = nc_load_f16(b0);
        const float d1 = nc_load_f16(b1);
        const int8_t q0 = reinterpret_cast<const int8_t *>(b0 + 2)[lane];
        const int8_t q1 = reinterpret_cast<const int8_t *>(b1 + 2)[lane];
        acc0 += (d0 * (float) q0) * x[(size_t) b * 32u + lane];
        acc1 += (d1 * (float) q1) * x[(size_t) (b + 1) * 32u + lane];
    }
    if (b < nb) {
        const uint8_t * blk = r + (size_t) b * 34u;
        const float     d   = nc_load_f16(blk);
        const int8_t *  q   = reinterpret_cast<const int8_t *>(blk + 2);
        acc0 += (d * (float) q[lane]) * x[(size_t) b * 32u + lane];
    }
    const float acc = nc_warp_sum(acc0 + acc1);
    if (lane == 0) { y[row] = acc; }
}

template <int NT>
__global__ void gemm_q8_0_tile_kernel(const uint8_t * __restrict__ W, const float * __restrict__ x, int x_stride,
                                      float * __restrict__ y, int y_stride, int n_out, int n_in, int T) {
    (void) T;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= n_out) { return; }
    const int     nb = n_in >> 5;
    const uint8_t * r = W + (size_t) row * (size_t) nb * 34u;
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc[t] = 0.0f; }
    int b = 0;
    for (; b + 1 < nb; b += 2) {
        const uint8_t * b0 = r + (size_t) b * 34u;
        const uint8_t * b1 = b0 + 34u;
        const float w0 = nc_load_f16(b0) * (float) reinterpret_cast<const int8_t *>(b0 + 2)[lane];
        const float w1 = nc_load_f16(b1) * (float) reinterpret_cast<const int8_t *>(b1 + 2)[lane];
        const size_t xi0 = (size_t) b * 32u + lane;
        const size_t xi1 = xi0 + 32u;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc[t] += w0 * x[(size_t) t * x_stride + xi0];
            acc[t] += w1 * x[(size_t) t * x_stride + xi1];
        }
    }
    if (b < nb) {
        const uint8_t * blk = r + (size_t) b * 34u;
        const float     wq  = nc_load_f16(blk) * (float) reinterpret_cast<const int8_t *>(blk + 2)[lane];
        const size_t    xi  = (size_t) b * 32u + lane;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc[t] += wq * x[(size_t) t * x_stride + xi];
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float s = nc_warp_sum(acc[t]);
        if (lane == 0) { y[(size_t) t * y_stride + row] = s; }
    }
}

__global__ void quant_x_q8_kernel(const float * __restrict__ x, int x_stride, int32_t * __restrict__ xq,
                                    float * __restrict__ xd, int n_in,
                                    const int32_t * __restrict__ router_ids = nullptr,
                                    const uint8_t * const * __restrict__ owner_table = nullptr) {
    const int nb   = n_in >> 5;
    const int b    = (int) blockIdx.x * ((int) blockDim.x >> 5) + ((int) threadIdx.x >> 5);
    const int t    = (int) blockIdx.y;
    if (b >= nb) { return; }
    if (owner_table && router_ids) {
        const int32_t eid = router_ids[t];
        if (eid < 0 || owner_table[eid] == nullptr) { return; }
    }
    const int lane = (int) (threadIdx.x & 31);
    const float v  = x[(size_t) t * x_stride + (size_t) b * 32u + lane];
    const float mx = nc_warp_max(fabsf(v));
    const float d  = mx / 127.0f;
    const float id = mx > 1e-30f ? (127.0f / mx) : 0.0f;
    int qi = (int) rintf(v * id);
    if (qi > 127) { qi = 127; }
    if (qi < -127) { qi = -127; }
    uint32_t u = ((uint32_t) (uint8_t) (int8_t) qi) << ((lane & 3) * 8);
    u |= __shfl_xor_sync(0xffffffffu, u, 1);
    u |= __shfl_xor_sync(0xffffffffu, u, 2);
    if ((lane & 3) == 0) {
        xq[((size_t) t * nb + b) * 8u + (lane >> 2)] = static_cast<int32_t>(u);
    }
    if (lane == 0) {
        xd[(size_t) t * nb + b] = d;
    }
}

template <int NT>
__global__ void gemm_q8_0_dp4a_tile_kernel(const uint8_t * __restrict__ W, const int32_t * __restrict__ xq,
                                           const float * __restrict__ xd, float * __restrict__ y, int y_stride,
                                           int n_out, int n_in) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= n_out) { return; }
    const int     nb = n_in >> 5;
    const uint8_t * r = W + (size_t) row * (size_t) nb * 34u;
    const int     blk_off = lane >> 3;
    const int     word    = lane & 7;
    float acc0[NT], acc1[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
    int b = 0;
    for (; b + 7 < nb; b += 8) {
        const int       bi0  = b + blk_off;
        const int       bi1  = bi0 + 4;
        const uint8_t * blk0 = r + (size_t) bi0 * 34u;
        const uint8_t * blk1 = r + (size_t) bi1 * 34u;
        const float     dw0  = nc_load_f16(blk0);
        const float     dw1  = nc_load_f16(blk1);
        const uint8_t * p0   = blk0 + 2 + word * 4;
        const uint8_t * p1   = blk1 + 2 + word * 4;
        const uint32_t  wu0  = (uint32_t) (__ldg(reinterpret_cast<const uint16_t *>(p0))) |
                               ((uint32_t) (__ldg(reinterpret_cast<const uint16_t *>(p0 + 2))) << 16);
        const uint32_t  wu1  = (uint32_t) (__ldg(reinterpret_cast<const uint16_t *>(p1))) |
                               ((uint32_t) (__ldg(reinterpret_cast<const uint16_t *>(p1 + 2))) << 16);
        const int32_t   wi0  = static_cast<int32_t>(wu0);
        const int32_t   wi1  = static_cast<int32_t>(wu1);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int32_t xi0 = __ldg(&xq[((size_t) t * nb + bi0) * 8u + word]);
            const int32_t xi1 = __ldg(&xq[((size_t) t * nb + bi1) * 8u + word]);
            const int32_t dp0 = __dp4a(wi0, xi0, 0);
            const int32_t dp1 = __dp4a(wi1, xi1, 0);
            acc0[t] += (dw0 * __ldg(&xd[(size_t) t * nb + bi0])) * (float) dp0;
            acc1[t] += (dw1 * __ldg(&xd[(size_t) t * nb + bi1])) * (float) dp1;
        }
    }
    for (; b < nb; b += 4) {
        const int       bi  = b + blk_off;
        const uint8_t * blk = r + (size_t) bi * 34u;
        const float     dw  = nc_load_f16(blk);
        const uint8_t * p   = blk + 2 + word * 4;
        const uint32_t  wu  = (uint32_t) (__ldg(reinterpret_cast<const uint16_t *>(p))) |
                              ((uint32_t) (__ldg(reinterpret_cast<const uint16_t *>(p + 2))) << 16);
        const int32_t   wi  = static_cast<int32_t>(wu);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int32_t xi = __ldg(&xq[((size_t) t * nb + bi) * 8u + word]);
            const int32_t dp = __dp4a(wi, xi, 0);
            acc0[t] += (dw * __ldg(&xd[(size_t) t * nb + bi])) * (float) dp;
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float s = nc_warp_sum(acc0[t] + acc1[t]);
        if (lane == 0) { y[(size_t) t * y_stride + row] = s; }
    }
}

__device__ __forceinline__ int4 nc_ld_stream_i4(const int4 * p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    int4 r;
    asm volatile("ld.global.nc.L1::no_allocate.v4.s32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
#elif !defined(MAYA_USE_SYCL)
    return __ldg(p);
#else
    return *p;
#endif
}

__global__ void bw_probe_kernel(const int4 * __restrict__ src, int n4, float * __restrict__ out) {
    int32_t acc = 0;
    for (int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x; i < n4;
         i += (int) gridDim.x * (int) blockDim.x) {
        const int4 v = nc_ld_stream_i4(src + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x7fffffff) { out[0] = (float) acc; }
}

template <int NT, bool RELU2>
__global__ void gemm_q8_0_packed_dp4a_kernel(const int4 * __restrict__ Wq, const __half * __restrict__ Wd,
                                             const int4 * __restrict__ xq4, const float * __restrict__ xd,
                                             float * __restrict__ y, int y_stride, int n_out, int n_in) {
    const int warp = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31;
    const int row  = (int) blockIdx.x * ((int) blockDim.x >> 5) + warp;
    if (row >= n_out) { return; }
    const int     nb     = n_in >> 5;
    const int4 *  rq     = Wq + (size_t) row * (size_t) (nb * 2);
    const __half * rd    = Wd + (size_t) row * (size_t) nb;
    const int     blk_off = lane >> 1;
    const int     half_b  = lane & 1;
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc[t] = 0.0f; }
    for (int b = 0; b < nb; b += 16) {
        const int bi = b + blk_off;
        if (bi < nb) {
            const float dw = __half2float(__ldg(&rd[bi]));
            const int4  w4 = nc_ld_stream_i4(&rq[(size_t) bi * 2u + half_b]);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const int4 x4 = __ldg(&xq4[((size_t) t * nb + bi) * 2u + half_b]);
                int32_t dp = __dp4a(w4.x, x4.x, 0);
                dp         = __dp4a(w4.y, x4.y, dp);
                dp         = __dp4a(w4.z, x4.z, dp);
                dp         = __dp4a(w4.w, x4.w, dp);
                acc[t] += (dw * __ldg(&xd[(size_t) t * nb + bi])) * (float) dp;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        float s = nc_warp_sum(acc[t]);
        if (lane == 0) {
            if (RELU2) {
                const float tv = 16.0f * tanhf(s / 16.0f);
                const float rv = fmaxf(tv, 0.0f);
                s = rv * rv;
            }
            y[(size_t) t * y_stride + row] = s;
        }
    }
}

struct Q8ProjDesc {
    const int4 *   Wq;
    const __half * Wd;
    float *        y;
    int            y_stride;
    int            n_out;
    int            blk_start;
    int            blk_end;
};

struct Q8MultiBatch {
    Q8ProjDesc p[6];
    int        n_proj;
};

template <int NT>
__global__ void gemm_q8_0_packed_multi_kernel(Q8MultiBatch mb, const int4 * __restrict__ xq4,
                                              const float * __restrict__ xd, int n_in) {
    const int bx = (int) blockIdx.x;
    int pk = 0;
    while (pk + 1 < mb.n_proj && bx >= mb.p[pk].blk_end) { ++pk; }
    const Q8ProjDesc & pr = mb.p[pk];
    const int warp = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31;
    const int row  = (bx - pr.blk_start) * ((int) blockDim.x >> 5) + warp;
    if (row >= pr.n_out) { return; }
    const int      nb     = n_in >> 5;
    const int4 *   rq     = pr.Wq + (size_t) row * (size_t) (nb * 2);
    const __half * rd     = pr.Wd + (size_t) row * (size_t) nb;
    const int      blk_off = lane >> 1;
    const int      half_b  = lane & 1;
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc[t] = 0.0f; }
    for (int b = 0; b < nb; b += 16) {
        const int bi = b + blk_off;
        if (bi < nb) {
            const float dw = __half2float(__ldg(&rd[bi]));
            const int4  w4 = nc_ld_stream_i4(&rq[(size_t) bi * 2u + half_b]);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                const int4 x4 = __ldg(&xq4[((size_t) t * nb + bi) * 2u + half_b]);
                int32_t dp = __dp4a(w4.x, x4.x, 0);
                dp         = __dp4a(w4.y, x4.y, dp);
                dp         = __dp4a(w4.z, x4.z, dp);
                dp         = __dp4a(w4.w, x4.w, dp);
                acc[t] += (dw * __ldg(&xd[(size_t) t * nb + bi])) * (float) dp;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float s = nc_warp_sum(acc[t]);
        if (lane == 0) { pr.y[(size_t) t * pr.y_stride + row] = s; }
    }
}

__global__ void prep_x_f16_kernel(const float * __restrict__ x, int x_stride, __half * __restrict__ x16,
                                  float * __restrict__ x16_scale, int n_in) {
    __shared__ float red[8];
    const int t   = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const float * xr = x + (size_t) t * x_stride;
    __half *      oh = x16 + (size_t) t * n_in;
    float mx = 0.0f;
    for (int i = tid; i < n_in; i += blockDim.x) { mx = fmaxf(mx, fabsf(xr[i])); }
    mx = nc_block_max(mx, red);
    const float scale = mx > 1e-30f ? (mx / 64.0f) : 0.0f;
    const float inv   = mx > 1e-30f ? (64.0f / mx) : 0.0f;
    if (tid == 0) { x16_scale[t] = scale; }
    for (int i = tid; i < n_in; i += blockDim.x) {
        oh[i] = __float2half_rn(xr[i] * inv);
    }
}

#if defined(MAYA_USE_HIP)
__device__ __forceinline__ uint16_t nc_f32_to_bf16_rn(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) { return 0x7fc0u; }
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

__global__ void prep_x_bf16_kernel(const float * __restrict__ x, int x_stride, uint16_t * __restrict__ xbf,
                                   int n_in) {
    const int t   = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const float * xr = x + (size_t) t * x_stride;
    uint16_t *    ob = xbf + (size_t) t * n_in;
    if ((n_in & 3) == 0 && (x_stride & 3) == 0) {
        const int n4 = n_in >> 2;
        const float4 * x4 = reinterpret_cast<const float4 *>(xr);
        uint2 *        o4 = reinterpret_cast<uint2 *>(ob);
        for (int i = tid; i < n4; i += blockDim.x) {
            const float4 v = x4[i];
            const uint32_t a = (uint32_t) nc_f32_to_bf16_rn(v.x) | ((uint32_t) nc_f32_to_bf16_rn(v.y) << 16);
            const uint32_t b = (uint32_t) nc_f32_to_bf16_rn(v.z) | ((uint32_t) nc_f32_to_bf16_rn(v.w) << 16);
            o4[i] = make_uint2(a, b);
        }
    } else {
        for (int i = tid; i < n_in; i += blockDim.x) { ob[i] = nc_f32_to_bf16_rn(xr[i]); }
    }
}
#endif

#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
template <bool RELU2 = false>
__global__ void gemm_q8_0_wmma_kernel(const uint8_t * __restrict__ W, const int4 * __restrict__ Wq,
                                      const __half * __restrict__ Wd, const __half * __restrict__ x16,
                                      const float * __restrict__ x16_scale, float * __restrict__ y, int y_stride,
                                      int n_out, int n_in, int T) {
    // 64x128x32 CTA, 8 warps (2x4), each warp computes 2x2 = four 16x16 WMMA tiles (32x32 output, zero register spill).
    // All 256 threads unpack Q8_0 (8 int8/thread via int2 + __hmul2) + uint4 x16 loads + fused RELU2 epilogue.
    using namespace nvcuda;
    __shared__ union {
        struct {
            __half W[64 * 40];
            __half X[128 * 40];
        } ab;
        float C[8 * 16 * 16];
    } sm;

    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int w_row = warp & 1;   // 0..1 -> 2x32 = 64 rows
    const int w_col = warp >> 1;  // 0..3 -> 4x32 = 128 cols
    const int row0  = (int) blockIdx.x * 64;
    const int col0  = (int) blockIdx.y * 128;
    const int nb    = n_in >> 5;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float>                fc[2][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) { wmma::fill_fragment(fc[mi][ni], 0.0f); }
    }

    auto unpack4_h2 = [](int32_t word, __half2 dh2, __half2 & h0, __half2 & h1) {
        const int8_t b0 = (int8_t) (word & 0xff);
        const int8_t b1 = (int8_t) ((word >> 8) & 0xff);
        const int8_t b2 = (int8_t) ((word >> 16) & 0xff);
        const int8_t b3 = (int8_t) (word >> 24);
        h0 = __hmul2(__halves2half2(__int2half_rn((int) b0), __int2half_rn((int) b1)), dh2);
        h1 = __hmul2(__halves2half2(__int2half_rn((int) b2), __int2half_rn((int) b3)), dh2);
    };

    const int2 * Wq2 = reinterpret_cast<const int2 *>(Wq);

    for (int b = 0; b < nb; ++b) {
        // All 256 threads load W[row0..row0+63, b*32..b*32+31] into sm.ab.W[64][40] (8 int8/thread, zero idle threads).
        {
            const int rr = tid >> 2;
            const int q8 = tid & 3;
            const int gr = row0 + rr;
            uint4 * dst4 = reinterpret_cast<uint4 *>(sm.ab.W + rr * 40 + q8 * 8);
            if (gr < n_out) {
                __half dh;
                int2   q2;
                if (Wq2 != nullptr) {
                    dh = __ldg(&Wd[(size_t) gr * (size_t) nb + (size_t) b]);
                    q2 = __ldg(&Wq2[((size_t) gr * (size_t) nb + (size_t) b) * 4u + (size_t) q8]);
                } else {
                    const uint8_t * blk = W + ((size_t) gr * (size_t) nb + (size_t) b) * 34u;
                    dh = __float2half_rn(nc_load_f16(blk));
                    const uint8_t * qp = blk + 2 + q8 * 8;
                    uint32_t w0 = (uint32_t) qp[0] | ((uint32_t) qp[1] << 8) | ((uint32_t) qp[2] << 16) | ((uint32_t) qp[3] << 24);
                    uint32_t w1 = (uint32_t) qp[4] | ((uint32_t) qp[5] << 8) | ((uint32_t) qp[6] << 16) | ((uint32_t) qp[7] << 24);
                    q2 = make_int2((int32_t) w0, (int32_t) w1);
                }
                const __half2 dh2 = __half2half2(dh);
                __half2 h[4];
                unpack4_h2(q2.x, dh2, h[0], h[1]);
                unpack4_h2(q2.y, dh2, h[2], h[3]);
                *dst4 = *reinterpret_cast<const uint4 *>(&h[0]);
            } else {
                *dst4 = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int i  = tid + it * 256;
            const int tt = i >> 2;
            const int c8 = (i & 3) * 8;
            const int gc = col0 + tt;
            const uint4 xv = (gc < T)
                ? __ldg(reinterpret_cast<const uint4 *>(x16 + (size_t) gc * (size_t) n_in + (size_t) b * 32u + c8))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4 *>(sm.ab.X + tt * 40 + c8) = xv;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            wmma::load_matrix_sync(fa[0], sm.ab.W + (w_row * 32 + 0) * 40 + kk, 40);
            wmma::load_matrix_sync(fa[1], sm.ab.W + (w_row * 32 + 16) * 40 + kk, 40);
            wmma::load_matrix_sync(fb[0], sm.ab.X + (w_col * 32 + 0) * 40 + kk, 40);
            wmma::load_matrix_sync(fb[1], sm.ab.X + (w_col * 32 + 16) * 40 + kk, 40);
            wmma::mma_sync(fc[0][0], fa[0], fb[0], fc[0][0]);
            wmma::mma_sync(fc[0][1], fa[0], fb[1], fc[0][1]);
            wmma::mma_sync(fc[1][0], fa[1], fb[0], fc[1][0]);
            wmma::mma_sync(fc[1][1], fa[1], fb[1], fc[1][1]);
        }
        __syncthreads();
    }

    float * warp_C = sm.C + warp * 256;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            wmma::store_matrix_sync(warp_C, fc[mi][ni], 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int lr = e >> 4;
                const int lc = e & 15;
                const int gr = row0 + w_row * 32 + mi * 16 + lr;
                const int gc = col0 + w_col * 32 + ni * 16 + lc;
                if (gr < n_out && gc < T) {
                    float v = warp_C[e] * x16_scale[gc];
                    if (RELU2) {
                        v = 16.0f * tanhf(v / 16.0f);
                        v = fmaxf(v, 0.0f);
                        v = v * v;
                    }
                    y[(size_t) gc * (size_t) y_stride + (size_t) gr] = v;
                }
            }
            __syncwarp();
        }
    }
}

// TF32 Tensor Core GEMM for F32 weight matrices (router, decay, beta, idx_proj) during prefill (T >= 32, n_in % 16 == 0).
// 64x128x16 CTA, 8 warps (2x4), each warp computes 2x2 = four 16x16x8 TF32 WMMA tiles (full FP32 exponent range).
template <bool RELU2 = false>
__global__ void gemm_f32_tf32_wmma_kernel(const float * __restrict__ W, const float * __restrict__ x, int x_stride,
                                          float * __restrict__ y, int y_stride, int n_out, int n_in, int T) {
#if __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    __shared__ union {
        struct {
            float W[64 * 20];
            float X[128 * 20];
        } ab;
        float C[8 * 16 * 16];
    } sm;

    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int w_row = warp & 1;   // 0..1 -> 2x32 = 64 rows
    const int w_col = warp >> 1;  // 0..3 -> 4x32 = 128 cols
    const int row0  = (int) blockIdx.x * 64;
    const int col0  = (int) blockIdx.y * 128;

    wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> fa[2];
    wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major> fb[2];
    wmma::fragment<wmma::accumulator, 16, 16, 8, float>                               fc[2][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) { wmma::fill_fragment(fc[mi][ni], 0.0f); }
    }

    for (int k0 = 0; k0 < n_in; k0 += 16) {
        // 256 threads load 64x16 W (1 float4 each)
        {
            const int rr = tid >> 2;
            const int c4 = (tid & 3) * 4;
            const int gr = row0 + rr;
            float4 wv = (gr < n_out)
                ? __ldg(reinterpret_cast<const float4 *>(W + (size_t) gr * (size_t) n_in + (size_t) k0 + c4))
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<float4 *>(sm.ab.W + rr * 20 + c4) = wv;
        }
        // 256 threads load 128x16 X (2 float4 each)
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int i  = tid + it * 256;
            const int tt = i >> 2;
            const int c4 = (i & 3) * 4;
            const int gc = col0 + tt;
            float4 xv = (gc < T)
                ? __ldg(reinterpret_cast<const float4 *>(x + (size_t) gc * (size_t) x_stride + (size_t) k0 + c4))
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *reinterpret_cast<float4 *>(sm.ab.X + tt * 20 + c4) = xv;
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 16; kk += 8) {
            wmma::load_matrix_sync(fa[0], sm.ab.W + (w_row * 32 + 0) * 20 + kk, 20);
            wmma::load_matrix_sync(fa[1], sm.ab.W + (w_row * 32 + 16) * 20 + kk, 20);
            wmma::load_matrix_sync(fb[0], sm.ab.X + (w_col * 32 + 0) * 20 + kk, 20);
            wmma::load_matrix_sync(fb[1], sm.ab.X + (w_col * 32 + 16) * 20 + kk, 20);
            wmma::mma_sync(fc[0][0], fa[0], fb[0], fc[0][0]);
            wmma::mma_sync(fc[0][1], fa[0], fb[1], fc[0][1]);
            wmma::mma_sync(fc[1][0], fa[1], fb[0], fc[1][0]);
            wmma::mma_sync(fc[1][1], fa[1], fb[1], fc[1][1]);
        }
        __syncthreads();
    }

    float * warp_C = sm.C + warp * 256;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            wmma::store_matrix_sync(warp_C, fc[mi][ni], 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int lr = e >> 4;
                const int lc = e & 15;
                const int gr = row0 + w_row * 32 + mi * 16 + lr;
                const int gc = col0 + w_col * 32 + ni * 16 + lc;
                if (gr < n_out && gc < T) {
                    float v = warp_C[e];
                    if (RELU2) {
                        v = 16.0f * tanhf(v / 16.0f);
                        v = fmaxf(v, 0.0f);
                        v = v * v;
                    }
                    y[(size_t) gc * (size_t) y_stride + (size_t) gr] = v;
                }
            }
            __syncwarp();
        }
    }
#else
    (void) W; (void) x; (void) x_stride; (void) y; (void) y_stride; (void) n_out; (void) n_in; (void) T;
#endif
}
#elif defined(MAYA_USE_HIP)
using nc_hip_h16v  = _Float16 __attribute__((ext_vector_type(16)));
using nc_hip_bf16v = short __attribute__((ext_vector_type(16)));
using nc_hip_f8v   = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ nc_hip_f8v nc_hip_wmma_f16(nc_hip_h16v a, nc_hip_h16v b, nc_hip_f8v c) {
#if defined(__GFX11__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#elif defined(__GFX12__)
    using h8v = _Float16 __attribute__((ext_vector_type(8)));
    const int k0 = ((int) (threadIdx.x & 31) >> 4) * 8;
    h8v aa, bb;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { aa[i] = a[k0 + i]; bb[i] = b[k0 + i]; }
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(aa, bb, c);
#else
    __builtin_trap();
    return c;
#endif
}

__device__ __forceinline__ nc_hip_f8v nc_hip_wmma_bf16(nc_hip_bf16v a, nc_hip_bf16v b, nc_hip_f8v c) {
#if defined(__GFX11__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#elif defined(__GFX12__)
    using bf8v = short __attribute__((ext_vector_type(8)));
    const int k0 = ((int) (threadIdx.x & 31) >> 4) * 8;
    bf8v aa, bb;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { aa[i] = a[k0 + i]; bb[i] = b[k0 + i]; }
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(aa, bb, c);
#else
    __builtin_trap();
    return c;
#endif
}

__device__ __forceinline__ int nc_hip_wmma_row(int i, int hi) {
#if defined(__GFX12__)
    return 8 * hi + i;
#else
    return 2 * i + hi;
#endif
}

__global__ void gemm_q8_0_wmma_kernel(const uint8_t * __restrict__ W, const __half * __restrict__ x16,
                                      const float * __restrict__ x16_scale, float * __restrict__ y, int y_stride,
                                      int n_out, int n_in, int T) {
    __shared__ _Float16 sm_W[64 * 40];
    __shared__ _Float16 sm_X[32 * 40];

    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int w_row = warp & 3;
    const int w_col = warp >> 2;
    const int row0  = (int) blockIdx.x * 64;
    const int col0  = (int) blockIdx.y * 32;
    const int nb    = n_in >> 5;
    const _Float16 * x16f = reinterpret_cast<const _Float16 *>(x16);

    nc_hip_f8v fc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (int b = 0; b < nb; ++b) {
        for (int e = tid; e < 64 * 32; e += 256) {
            const int rr = e >> 5;
            const int cc = e & 31;
            const int gr = row0 + rr;
            _Float16 h = (_Float16) 0.0f;
            if (gr < n_out) {
                const uint8_t * blk = W + ((size_t) gr * nb + b) * 34u;
                h = (_Float16) (nc_load_f16(blk) * (float) reinterpret_cast<const int8_t *>(blk + 2)[cc]);
            }
            sm_W[rr * 40 + cc] = h;
        }
        for (int e = tid; e < 32 * 32; e += 256) {
            const int tt = e >> 5;
            const int cc = e & 31;
            const int gc = col0 + tt;
            sm_X[tt * 40 + cc] = (gc < T) ? x16f[(size_t) gc * n_in + (size_t) b * 32u + cc] : (_Float16) 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            nc_hip_h16v av, bv;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                av[i] = sm_W[(w_row * 16 + l16) * 40 + kk + i];
                bv[i] = sm_X[(w_col * 16 + l16) * 40 + kk + i];
            }
            fc = nc_hip_wmma_f16(av, bv, fc);
        }
        __syncthreads();
    }
    const int gc = col0 + w_col * 16 + l16;
    if (gc < T) {
        const float sc = x16_scale[gc];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gr = row0 + w_row * 16 + nc_hip_wmma_row(i, hi);
            if (gr < n_out) {
                y[(size_t) gc * y_stride + gr] = fc[i] * sc;
            }
        }
    }
}
#else
__global__ void dequant_q8_0_to_f16_kernel(const uint8_t * __restrict__ W, __half * __restrict__ dst,
                                           int row0, int rows, int n_in) {
    const int nb = n_in >> 5;
    const size_t total = (size_t) rows * (size_t) nb;
    const size_t idx = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    const size_t blk_i = idx >> 5;
    const int lane = (int) (idx & 31u);
    if (blk_i >= total) { return; }
    const int r = (int) (blk_i / (size_t) nb);
    const int b = (int) (blk_i - (size_t) r * (size_t) nb);
    const uint8_t * blk = W + ((size_t) (row0 + r) * (size_t) nb + (size_t) b) * 34u;
    const float v = nc_load_f16(blk) * (float) reinterpret_cast<const int8_t *>(blk + 2)[lane];
    dst[((size_t) r * (size_t) n_in) + (size_t) b * 32u + (size_t) lane] = __float2half_rn(v);
}

__global__ void dequant_bf16_to_f16_kernel(const uint16_t * __restrict__ W, __half * __restrict__ dst,
                                           int row0, int rows, int n_in) {
    const size_t total = (size_t) rows * (size_t) n_in;
    const size_t idx = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    if (idx >= total) { return; }
    float v = nc_load_bf16(W[(size_t) row0 * (size_t) n_in + idx]);
    if (v > 65504.0f) { v = 65504.0f; }
    if (v < -65504.0f) { v = -65504.0f; }
    dst[idx] = __float2half_rn(v);
}

__global__ void scale_y_cols_kernel(float * __restrict__ y, const float * __restrict__ x16_scale,
                                    int row0, int rows, int y_stride, int T) {
    const int r = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int t = (int) blockIdx.y;
    if (r >= rows || t >= T) { return; }
    y[(size_t) t * (size_t) y_stride + (size_t) (row0 + r)] *= x16_scale[t];
}

__global__ void dequant_mxfp4_to_f16_kernel(const uint8_t * __restrict__ W, __half * __restrict__ dst,
                                            int n_out, int n_in, float w_scale) {
    const int nb = n_in >> 5;
    const int warp = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const int blk_idx = (int) blockIdx.x * ((int) blockDim.x >> 5) + warp;
    if (blk_idx >= n_out * nb) { return; }
    const uint8_t * blk = W + (size_t) blk_idx * 17u;
    const float d = nc_e8m0_half(blk[0]) * w_scale;
    const int j = lane & 15;
    const uint8_t v = blk[1 + j];
    const int code = (lane >= 16) ? (v >> 4) : (v & 15);
    float val = d * nc_e2m1_x2(code);
    if (val > 65504.0f) { val = 65504.0f; }
    if (val < -65504.0f) { val = -65504.0f; }
    dst[(size_t) blk_idx * 32u + (size_t) lane] = __float2half_rn(val);
}

__global__ void prep_x_moe_up_f16_kernel(const float * __restrict__ latent, const int32_t * __restrict__ pairs,
                                         int k, int n_in, __half * __restrict__ x16, float * __restrict__ x16_scale) {
    __shared__ float red[8];
    const int j   = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int t   = pairs[j] / k;
    const float * xr = latent + (size_t) t * (size_t) n_in;
    __half *      oh = x16 + (size_t) j * (size_t) n_in;
    float mx = 0.0f;
    for (int i = tid; i < n_in; i += (int) blockDim.x) { mx = fmaxf(mx, fabsf(xr[i])); }
    mx = nc_block_max(mx, red);
    const float scale = mx > 1e-30f ? (mx / 64.0f) : 0.0f;
    const float inv   = mx > 1e-30f ? (64.0f / mx) : 0.0f;
    if (tid == 0) { x16_scale[j] = scale; }
    for (int i = tid; i < n_in; i += (int) blockDim.x) {
        oh[i] = __float2half_rn(xr[i] * inv);
    }
}

__global__ void moe_up_scale_relu2_prep_f16_kernel(float * __restrict__ y, float * __restrict__ x16_scale,
                                                   int n_out, __half * __restrict__ x16) {
    __shared__ float red[8];
    const int j   = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    float * yr    = y + (size_t) j * (size_t) n_out;
    __half * oh   = x16 + (size_t) j * (size_t) n_out;
    const float sc = x16_scale[j];
    float mx = 0.0f;
    for (int i = tid; i < n_out; i += (int) blockDim.x) {
        const float v  = yr[i] * sc;
        const float tv = 16.0f * tanhf(v / 16.0f);
        const float rv = fmaxf(tv, 0.0f);
        const float a  = rv * rv;
        yr[i] = a;
        mx = fmaxf(mx, a);
    }
    mx = nc_block_max(mx, red);
    const float scale = mx > 1e-30f ? (mx / 64.0f) : 0.0f;
    const float inv   = mx > 1e-30f ? (64.0f / mx) : 0.0f;
    if (tid == 0) { x16_scale[j] = scale; }
    for (int i = tid; i < n_out; i += (int) blockDim.x) {
        oh[i] = __float2half_rn(yr[i] * inv);
    }
}

__global__ void moe_down_scale_scatter_kernel(const float * __restrict__ y, const float * __restrict__ x16_scale,
                                              const float * __restrict__ router_wts, const int32_t * __restrict__ pairs,
                                              int n_out, float * __restrict__ slot_out) {
    const int r = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int j = (int) blockIdx.y;
    if (r >= n_out) { return; }
    const int pr = pairs[j];
    slot_out[(size_t) pr * (size_t) n_out + (size_t) r] = y[(size_t) j * (size_t) n_out + (size_t) r] * (x16_scale[j] * router_wts[pr]);
}
#endif

#if defined(MAYA_USE_HIP) || defined(MAYA_USE_SYCL)
__global__ void quant_x_q8_indexed_kernel(const float * __restrict__ x, int x_stride,
                                          const int32_t * __restrict__ pair_ids, int n_pairs,
                                          int32_t * __restrict__ xq, float * __restrict__ xd, int n_in) {
    const int nb   = n_in >> 5;
    const int b    = (int) blockIdx.x * ((int) blockDim.x >> 5) + ((int) threadIdx.x >> 5);
    const int pi   = (int) blockIdx.y;
    if (pi >= n_pairs || b >= nb) { return; }
    const int t    = pair_ids[pi];
    const int lane = (int) (threadIdx.x & 31);
    const float v  = x[(size_t) t * x_stride + (size_t) b * 32u + lane];
    const float mx = nc_warp_max(fabsf(v));
    const float d  = mx / 127.0f;
    const float id = mx > 1e-30f ? (127.0f / mx) : 0.0f;
    int qi = (int) rintf(v * id);
    if (qi > 127) { qi = 127; }
    if (qi < -127) { qi = -127; }
    uint32_t u = ((uint32_t) (uint8_t) (int8_t) qi) << ((lane & 3) * 8);
    u |= __shfl_xor_sync(0xffffffffu, u, 1);
    u |= __shfl_xor_sync(0xffffffffu, u, 2);
    if ((lane & 3) == 0) {
        xq[((size_t) t * nb + b) * 8u + (lane >> 2)] = static_cast<int32_t>(u);
    }
    if (lane == 0) {
        xd[(size_t) t * nb + b] = d;
    }
}
#endif

__global__ void gemv_mxfp4_kernel(const uint8_t * __restrict__ W, const float * __restrict__ x,
                                  float * __restrict__ y, int n_out, int n_in) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= n_out) { return; }
    const int     nb = n_in >> 5;
    const uint8_t * r = W + (size_t) row * (size_t) nb * 17u;
    float         acc = 0.0f;
    const int     j    = lane & 15;
    const bool    high = lane >= 16;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * blk = r + (size_t) b * 17u;
        const float     d   = nc_e8m0_half(blk[0]);
        const uint8_t   v   = blk[1 + j];
        const int       code = high ? (v >> 4) : (v & 15);
        acc += (d * nc_e2m1_x2(code)) * x[(size_t) b * 32u + lane];
    }
    acc = nc_warp_sum(acc);
    if (lane == 0) { y[row] = acc; }
}

__global__ void gemv_bf16_kernel(const uint16_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                                 int n_out, int n_in) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= n_out) { return; }
    const uint16_t * r = W + (size_t) row * (size_t) n_in;
    float acc0 = 0.0f, acc1 = 0.0f;
    if ((n_in & 7) == 0) {
        const int n8 = n_in >> 3;
        const uint4 *  r8 = reinterpret_cast<const uint4 *>(r);
        const float4 * x4 = reinterpret_cast<const float4 *>(x);
        for (int i = lane; i < n8; i += 32) {
            const uint4  wu = __ldg(&r8[i]);
            const float4 x0 = __ldg(&x4[2 * i]);
            const float4 x1 = __ldg(&x4[2 * i + 1]);
            acc0 += nc_load_bf16((uint16_t) (wu.x & 0xffffu)) * x0.x +
                    nc_load_bf16((uint16_t) (wu.x >> 16)) * x0.y +
                    nc_load_bf16((uint16_t) (wu.y & 0xffffu)) * x0.z +
                    nc_load_bf16((uint16_t) (wu.y >> 16)) * x0.w;
            acc1 += nc_load_bf16((uint16_t) (wu.z & 0xffffu)) * x1.x +
                    nc_load_bf16((uint16_t) (wu.z >> 16)) * x1.y +
                    nc_load_bf16((uint16_t) (wu.w & 0xffffu)) * x1.z +
                    nc_load_bf16((uint16_t) (wu.w >> 16)) * x1.w;
        }
    } else if ((n_in & 3) == 0) {
        const int n4 = n_in >> 2;
        const uint2 *  r4 = reinterpret_cast<const uint2 *>(r);
        const float4 * x4 = reinterpret_cast<const float4 *>(x);
        for (int i = lane; i < n4; i += 32) {
            const uint2  wu = __ldg(&r4[i]);
            const float4 xv = __ldg(&x4[i]);
            acc0 += nc_load_bf16((uint16_t) (wu.x & 0xffffu)) * xv.x +
                    nc_load_bf16((uint16_t) (wu.x >> 16)) * xv.y +
                    nc_load_bf16((uint16_t) (wu.y & 0xffffu)) * xv.z +
                    nc_load_bf16((uint16_t) (wu.y >> 16)) * xv.w;
        }
    } else {
        for (int i = lane; i < n_in; i += 32) { acc0 += nc_load_bf16(__ldg(&r[i])) * x[i]; }
    }
    const float acc = nc_warp_sum(acc0 + acc1);
    if (lane == 0) { y[row] = acc; }
}

template <bool RELU2 = false>
__global__ void gemv_bf16_2r_kernel(const uint16_t * __restrict__ W, const float * __restrict__ x,
                                    float * __restrict__ y, int n_out, int n_in) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * (blockDim.x >> 5) + warp) * 2;
    if (row0 >= n_out) { return; }
    const bool has1 = (row0 + 1) < n_out;
    const int  n8   = n_in >> 3;
    const uint4 *  r0 = reinterpret_cast<const uint4 *>(W + (size_t) row0 * (size_t) n_in);
    const uint4 *  r1 = has1 ? reinterpret_cast<const uint4 *>(W + (size_t) (row0 + 1) * (size_t) n_in) : r0;
    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
    if (has1) {
        #pragma unroll 2
        for (int i = lane; i < n8; i += 32) {
            const float4 x0 = __ldg(&x4[2 * i]);
            const float4 x1 = __ldg(&x4[2 * i + 1]);
            const uint4  w0 = __ldg(&r0[i]);
            const uint4  w1 = __ldg(&r1[i]);
            a0 += nc_bf16_lo(w0.x) * x0.x + nc_bf16_hi(w0.x) * x0.y +
                  nc_bf16_lo(w0.y) * x0.z + nc_bf16_hi(w0.y) * x0.w;
            a1 += nc_bf16_lo(w0.z) * x1.x + nc_bf16_hi(w0.z) * x1.y +
                  nc_bf16_lo(w0.w) * x1.z + nc_bf16_hi(w0.w) * x1.w;
            b0 += nc_bf16_lo(w1.x) * x0.x + nc_bf16_hi(w1.x) * x0.y +
                  nc_bf16_lo(w1.y) * x0.z + nc_bf16_hi(w1.y) * x0.w;
            b1 += nc_bf16_lo(w1.z) * x1.x + nc_bf16_hi(w1.z) * x1.y +
                  nc_bf16_lo(w1.w) * x1.z + nc_bf16_hi(w1.w) * x1.w;
        }
    } else {
        for (int i = lane; i < n8; i += 32) {
            const float4 x0 = __ldg(&x4[2 * i]);
            const float4 x1 = __ldg(&x4[2 * i + 1]);
            const uint4  w0 = __ldg(&r0[i]);
            a0 += nc_bf16_lo(w0.x) * x0.x + nc_bf16_hi(w0.x) * x0.y +
                  nc_bf16_lo(w0.y) * x0.z + nc_bf16_hi(w0.y) * x0.w;
            a1 += nc_bf16_lo(w0.z) * x1.x + nc_bf16_hi(w0.z) * x1.y +
                  nc_bf16_lo(w0.w) * x1.z + nc_bf16_hi(w0.w) * x1.w;
        }
    }
    float y0 = nc_warp_sum(a0 + a1);
    if (lane == 0) {
        if (RELU2) { const float tv = 16.0f * tanhf(y0 / 16.0f); const float rv = fmaxf(tv, 0.0f); y0 = rv * rv; }
        y[row0] = y0;
    }
    if (has1) {
        float y1 = nc_warp_sum(b0 + b1);
        if (lane == 0) {
            if (RELU2) { const float tv = 16.0f * tanhf(y1 / 16.0f); const float rv = fmaxf(tv, 0.0f); y1 = rv * rv; }
            y[row0 + 1] = y1;
        }
    }
}

__global__ void gemv_bf16_4r_kernel(const uint16_t * __restrict__ W, const float * __restrict__ x,
                                    float * __restrict__ y, int n_out, int n_in) {
    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    const int n8 = n_in >> 3;
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    // Cache x (12 KB for E=3072) in shared memory so 1.6 GB output.weight streaming never evicts x from L1/L2.
    __shared__ float4 sx[1024];
    const bool use_sx = (n_in <= 4096);
    if (use_sx) {
        const int n4 = n_in >> 2;
        for (int j = (int) threadIdx.x; j < n4; j += (int) blockDim.x) { sx[j] = __ldg(&x4[j]); }
        __syncthreads();
    }
#endif
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * (blockDim.x >> 5) + warp) * 4;
    if (row0 >= n_out) { return; }
    const bool has1 = (row0 + 1) < n_out;
    const bool has2 = (row0 + 2) < n_out;
    const bool has3 = (row0 + 3) < n_out;
    const uint4 *  r0 = reinterpret_cast<const uint4 *>(W + (size_t) row0 * (size_t) n_in);
    const uint4 *  r1 = has1 ? reinterpret_cast<const uint4 *>(W + (size_t) (row0 + 1) * (size_t) n_in) : r0;
    const uint4 *  r2 = has2 ? reinterpret_cast<const uint4 *>(W + (size_t) (row0 + 2) * (size_t) n_in) : r0;
    const uint4 *  r3 = has3 ? reinterpret_cast<const uint4 *>(W + (size_t) (row0 + 3) * (size_t) n_in) : r0;
    float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
    float c0 = 0.0f, c1 = 0.0f, d0 = 0.0f, d1 = 0.0f;
    if (has3) {
        #pragma unroll 2
        for (int i = lane; i < n8; i += 32) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
            const float4 x0 = use_sx ? sx[2 * i]     : __ldg(&x4[2 * i]);
            const float4 x1 = use_sx ? sx[2 * i + 1] : __ldg(&x4[2 * i + 1]);
#else
            const float4 x0 = __ldg(&x4[2 * i]);
            const float4 x1 = __ldg(&x4[2 * i + 1]);
#endif
            const uint4  w0 = __ldg(&r0[i]);
            const uint4  w1 = __ldg(&r1[i]);
            const uint4  w2 = __ldg(&r2[i]);
            const uint4  w3 = __ldg(&r3[i]);
            a0 += nc_bf16_lo(w0.x) * x0.x + nc_bf16_hi(w0.x) * x0.y + nc_bf16_lo(w0.y) * x0.z + nc_bf16_hi(w0.y) * x0.w;
            a1 += nc_bf16_lo(w0.z) * x1.x + nc_bf16_hi(w0.z) * x1.y + nc_bf16_lo(w0.w) * x1.z + nc_bf16_hi(w0.w) * x1.w;
            b0 += nc_bf16_lo(w1.x) * x0.x + nc_bf16_hi(w1.x) * x0.y + nc_bf16_lo(w1.y) * x0.z + nc_bf16_hi(w1.y) * x0.w;
            b1 += nc_bf16_lo(w1.z) * x1.x + nc_bf16_hi(w1.z) * x1.y + nc_bf16_lo(w1.w) * x1.z + nc_bf16_hi(w1.w) * x1.w;
            c0 += nc_bf16_lo(w2.x) * x0.x + nc_bf16_hi(w2.x) * x0.y + nc_bf16_lo(w2.y) * x0.z + nc_bf16_hi(w2.y) * x0.w;
            c1 += nc_bf16_lo(w2.z) * x1.x + nc_bf16_hi(w2.z) * x1.y + nc_bf16_lo(w2.w) * x1.z + nc_bf16_hi(w2.w) * x1.w;
            d0 += nc_bf16_lo(w3.x) * x0.x + nc_bf16_hi(w3.x) * x0.y + nc_bf16_lo(w3.y) * x0.z + nc_bf16_hi(w3.y) * x0.w;
            d1 += nc_bf16_lo(w3.z) * x1.x + nc_bf16_hi(w3.z) * x1.y + nc_bf16_lo(w3.w) * x1.z + nc_bf16_hi(w3.w) * x1.w;
        }
    } else {
        for (int i = lane; i < n8; i += 32) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
            const float4 x0 = use_sx ? sx[2 * i]     : __ldg(&x4[2 * i]);
            const float4 x1 = use_sx ? sx[2 * i + 1] : __ldg(&x4[2 * i + 1]);
#else
            const float4 x0 = __ldg(&x4[2 * i]);
            const float4 x1 = __ldg(&x4[2 * i + 1]);
#endif
            const uint4  w0 = __ldg(&r0[i]);
            a0 += nc_bf16_lo(w0.x) * x0.x + nc_bf16_hi(w0.x) * x0.y + nc_bf16_lo(w0.y) * x0.z + nc_bf16_hi(w0.y) * x0.w;
            a1 += nc_bf16_lo(w0.z) * x1.x + nc_bf16_hi(w0.z) * x1.y + nc_bf16_lo(w0.w) * x1.z + nc_bf16_hi(w0.w) * x1.w;
            if (has1) {
                const uint4 w1 = __ldg(&r1[i]);
                b0 += nc_bf16_lo(w1.x) * x0.x + nc_bf16_hi(w1.x) * x0.y + nc_bf16_lo(w1.y) * x0.z + nc_bf16_hi(w1.y) * x0.w;
                b1 += nc_bf16_lo(w1.z) * x1.x + nc_bf16_hi(w1.z) * x1.y + nc_bf16_lo(w1.w) * x1.z + nc_bf16_hi(w1.w) * x1.w;
            }
            if (has2) {
                const uint4 w2 = __ldg(&r2[i]);
                c0 += nc_bf16_lo(w2.x) * x0.x + nc_bf16_hi(w2.x) * x0.y + nc_bf16_lo(w2.y) * x0.z + nc_bf16_hi(w2.y) * x0.w;
                c1 += nc_bf16_lo(w2.z) * x1.x + nc_bf16_hi(w2.z) * x1.y + nc_bf16_lo(w2.w) * x1.z + nc_bf16_hi(w2.w) * x1.w;
            }
        }
    }
    const float y0 = nc_warp_sum(a0 + a1);
    if (lane == 0) { y[row0] = y0; }
    if (has1) { const float y1 = nc_warp_sum(b0 + b1); if (lane == 0) { y[row0 + 1] = y1; } }
    if (has2) { const float y2 = nc_warp_sum(c0 + c1); if (lane == 0) { y[row0 + 2] = y2; } }
    if (has3) { const float y3 = nc_warp_sum(d0 + d1); if (lane == 0) { y[row0 + 3] = y3; } }
}

struct Bf16Proj6 {
    const uint16_t * W[6];
    float *          y[6];
    int              n_out[6];
    int              y_stride[6];
    int              cum_out[7];
    int              n_mats;
};

__global__ void gemv_bf16_fused6_2r_kernel(Bf16Proj6 p, const float * __restrict__ x, int n_in) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g_pair = blockIdx.x * (blockDim.x >> 5) + warp;
    const int g_row0 = g_pair * 2;
    const int total  = p.cum_out[p.n_mats];
    if (g_row0 >= total) { return; }
    int m = 0;
    while (m + 1 < p.n_mats && g_row0 >= p.cum_out[m + 1]) { ++m; }
    const int row0 = g_row0 - p.cum_out[m];
    const bool has1 = (row0 + 1) < p.n_out[m];
    const uint16_t * Wm = p.W[m];
    float *          ym = p.y[m];
    const int        n8 = n_in >> 3;
    const uint4 *    r0 = reinterpret_cast<const uint4 *>(Wm + (size_t) row0 * (size_t) n_in);
    const uint4 *    r1 = has1 ? reinterpret_cast<const uint4 *>(Wm + (size_t) (row0 + 1) * (size_t) n_in) : r0;
    const float4 *   x4 = reinterpret_cast<const float4 *>(x);
    float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
    if (has1) {
        #pragma unroll 2
        for (int i = lane; i < n8; i += 32) {
            const float4 x0 = __ldg(&x4[2 * i]);
            const float4 x1 = __ldg(&x4[2 * i + 1]);
            const uint4  w0 = __ldg(&r0[i]);
            const uint4  w1 = __ldg(&r1[i]);
            a0 += nc_bf16_lo(w0.x) * x0.x + nc_bf16_hi(w0.x) * x0.y + nc_bf16_lo(w0.y) * x0.z + nc_bf16_hi(w0.y) * x0.w;
            a1 += nc_bf16_lo(w0.z) * x1.x + nc_bf16_hi(w0.z) * x1.y + nc_bf16_lo(w0.w) * x1.z + nc_bf16_hi(w0.w) * x1.w;
            b0 += nc_bf16_lo(w1.x) * x0.x + nc_bf16_hi(w1.x) * x0.y + nc_bf16_lo(w1.y) * x0.z + nc_bf16_hi(w1.y) * x0.w;
            b1 += nc_bf16_lo(w1.z) * x1.x + nc_bf16_hi(w1.z) * x1.y + nc_bf16_lo(w1.w) * x1.z + nc_bf16_hi(w1.w) * x1.w;
        }
    } else {
        for (int i = lane; i < n8; i += 32) {
            const float4 x0 = __ldg(&x4[2 * i]);
            const float4 x1 = __ldg(&x4[2 * i + 1]);
            const uint4  w0 = __ldg(&r0[i]);
            a0 += nc_bf16_lo(w0.x) * x0.x + nc_bf16_hi(w0.x) * x0.y + nc_bf16_lo(w0.y) * x0.z + nc_bf16_hi(w0.y) * x0.w;
            a1 += nc_bf16_lo(w0.z) * x1.x + nc_bf16_hi(w0.z) * x1.y + nc_bf16_lo(w0.w) * x1.z + nc_bf16_hi(w0.w) * x1.w;
        }
    }
    const float y0 = nc_warp_sum(a0 + a1);
    if (lane == 0) { ym[row0] = y0; }
    if (has1) {
        const float y1 = nc_warp_sum(b0 + b1);
        if (lane == 0) { ym[row0 + 1] = y1; }
    }
}

template <int NT>
__global__ void gemm_bf16_fused6_tile_kernel(Bf16Proj6 p, const float * __restrict__ x, int x_stride,
                                             int n_in, int T) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int grow = blockIdx.x * (blockDim.x >> 5) + warp;
    if (grow >= p.cum_out[p.n_mats]) { return; }
    int m = 0;
    while (m + 1 < p.n_mats && grow >= p.cum_out[m + 1]) { ++m; }
    const int row = grow - p.cum_out[m];
    const uint4 *  r8  = reinterpret_cast<const uint4 *>(p.W[m] + (size_t) row * (size_t) n_in);
    const float4 * x4  = reinterpret_cast<const float4 *>(x);
    const int      n8  = n_in >> 3;
    const int      xs4 = x_stride >> 2;
    float acc0[NT], acc1[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
    #pragma unroll 2
    for (int i = lane; i < n8; i += 32) {
        const uint4 wu = __ldg(&r8[i]);
        const float w0 = nc_bf16_lo(wu.x);
        const float w1 = nc_bf16_hi(wu.x);
        const float w2 = nc_bf16_lo(wu.y);
        const float w3 = nc_bf16_hi(wu.y);
        const float w4 = nc_bf16_lo(wu.z);
        const float w5 = nc_bf16_hi(wu.z);
        const float w6 = nc_bf16_lo(wu.w);
        const float w7 = nc_bf16_hi(wu.w);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t < T) {
                const float4 xa = __ldg(&x4[(size_t) t * xs4 + 2 * i]);
                const float4 xb = __ldg(&x4[(size_t) t * xs4 + 2 * i + 1]);
                acc0[t] += w0 * xa.x + w1 * xa.y + w2 * xa.z + w3 * xa.w;
                acc1[t] += w4 * xb.x + w5 * xb.y + w6 * xb.z + w7 * xb.w;
            }
        }
    }
    float * ym = p.y[m];
    const int ys = p.y_stride[m];
    for (int t = 0; t < T; ++t) {
        const float s = nc_warp_sum(acc0[t] + acc1[t]);
        if (lane == 0) { ym[(size_t) t * ys + row] = s; }
    }
}

template <int NT, bool RELU2 = false>
__global__ void gemm_bf16_tile_kernel(const uint16_t * __restrict__ W, const float * __restrict__ x, int x_stride,
                                      float * __restrict__ y, int y_stride, int n_out, int n_in, int T) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= n_out) { return; }
    const uint16_t * r = W + (size_t) row * (size_t) n_in;
    float acc0[NT], acc1[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }
    if ((n_in & 7) == 0 && (x_stride & 7) == 0) {
        const int n8  = n_in >> 3;
        const int xs4 = x_stride >> 2;
        const uint4 *  r8 = reinterpret_cast<const uint4 *>(r);
        const float4 * x4 = reinterpret_cast<const float4 *>(x);
        #pragma unroll 2
        for (int i = lane; i < n8; i += 32) {
            const uint4 wu = __ldg(&r8[i]);
            const float w0 = nc_bf16_lo(wu.x);
            const float w1 = nc_bf16_hi(wu.x);
            const float w2 = nc_bf16_lo(wu.y);
            const float w3 = nc_bf16_hi(wu.y);
            const float w4 = nc_bf16_lo(wu.z);
            const float w5 = nc_bf16_hi(wu.z);
            const float w6 = nc_bf16_lo(wu.w);
            const float w7 = nc_bf16_hi(wu.w);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < T) {
                    const float4 xa = __ldg(&x4[(size_t) t * xs4 + 2 * i]);
                    const float4 xb = __ldg(&x4[(size_t) t * xs4 + 2 * i + 1]);
                    acc0[t] += w0 * xa.x + w1 * xa.y + w2 * xa.z + w3 * xa.w;
                    acc1[t] += w4 * xb.x + w5 * xb.y + w6 * xb.z + w7 * xb.w;
                }
            }
        }
    } else if ((n_in & 3) == 0 && (x_stride & 3) == 0) {
        const int n4  = n_in >> 2;
        const int xs4 = x_stride >> 2;
        const uint2 *  r4 = reinterpret_cast<const uint2 *>(r);
        const float4 * x4 = reinterpret_cast<const float4 *>(x);
        for (int i = lane; i < n4; i += 32) {
            const uint2 wu = __ldg(&r4[i]);
            const float w0 = nc_bf16_lo(wu.x);
            const float w1 = nc_bf16_hi(wu.x);
            const float w2 = nc_bf16_lo(wu.y);
            const float w3 = nc_bf16_hi(wu.y);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < T) {
                    const float4 xv = __ldg(&x4[(size_t) t * xs4 + i]);
                    acc0[t] += w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w;
                }
            }
        }
    } else {
        for (int i = lane; i < n_in; i += 32) {
            const float wv = nc_load_bf16(__ldg(&r[i]));
            for (int t = 0; t < T; ++t) { acc0[t] += wv * x[(size_t) t * x_stride + i]; }
        }
    }
    for (int t = 0; t < T; ++t) {
        float s = nc_warp_sum(acc0[t] + acc1[t]);
        if (lane == 0) {
            if (RELU2) { const float tv = 16.0f * tanhf(s / 16.0f); const float rv = fmaxf(tv, 0.0f); s = rv * rv; }
            y[(size_t) t * y_stride + row] = s;
        }
    }
}

#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
// Shared-memory x-tiled 2-rows/warp BF16 GEMM for large-n_out matrices (output.weight 262K/87K x 3072) during
// MTP verify (T = 2..4): caches 512-float K-tiles of x[0..NT-1] in smem (8 KB for NT=4) so streaming W never
// evicts x from L1/L2, and pairs 2 rows/warp for HBM2 MLP. 0-ULP exact to gemm_bf16_tile_kernel.
template <int NT>
__global__ void gemm_bf16_tile_sx_kernel(const uint16_t * __restrict__ W, const float * __restrict__ x, int x_stride,
                                         float * __restrict__ y, int y_stride, int n_out, int n_in) {
    __shared__ float4 sx[NT][128];
    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int row0  = ((int) blockIdx.x * ((int) blockDim.x >> 5) + warp) * 2;
    const bool valid = (row0 < n_out);
    const bool has1  = (row0 + 1) < n_out;
    const int n8  = n_in >> 3;
    const int xs4 = x_stride >> 2;
    const uint4 *  r0 = valid ? reinterpret_cast<const uint4 *>(W + (size_t) row0 * (size_t) n_in) : nullptr;
    const uint4 *  r1 = has1  ? reinterpret_cast<const uint4 *>(W + (size_t) (row0 + 1) * (size_t) n_in) : r0;
    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    float a0[NT], a1[NT], b0[NT], b1[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; b0[t] = 0.0f; b1[t] = 0.0f; }

    for (int k0 = 0; k0 < n8; k0 += 64) {
        const int tile_n8 = (n8 - k0 < 64) ? (n8 - k0) : 64;
        const int tile_n4 = tile_n8 << 1;
        if (tile_n4 == 128) {
            for (int j = tid; j < NT * 128; j += 256) {
                const int t = j >> 7;
                const int f = j & 127;
                sx[t][f] = __ldg(&x4[(size_t) t * xs4 + (size_t) (k0 << 1) + f]);
            }
        } else {
            for (int j = tid; j < NT * tile_n4; j += 256) {
                const int t = j / tile_n4;
                const int f = j - t * tile_n4;
                sx[t][f] = __ldg(&x4[(size_t) t * xs4 + (size_t) (k0 << 1) + f]);
            }
        }
        __syncthreads();
        if (valid) {
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const int li = u * 32 + lane;
                if (li < tile_n8) {
                    const int i = k0 + li;
                    const uint4 wu0 = __ldg(&r0[i]);
                    const float w00 = nc_bf16_lo(wu0.x), w01 = nc_bf16_hi(wu0.x);
                    const float w02 = nc_bf16_lo(wu0.y), w03 = nc_bf16_hi(wu0.y);
                    const float w04 = nc_bf16_lo(wu0.z), w05 = nc_bf16_hi(wu0.z);
                    const float w06 = nc_bf16_lo(wu0.w), w07 = nc_bf16_hi(wu0.w);
                    if (has1) {
                        const uint4 wu1 = __ldg(&r1[i]);
                        const float w10 = nc_bf16_lo(wu1.x), w11 = nc_bf16_hi(wu1.x);
                        const float w12 = nc_bf16_lo(wu1.y), w13 = nc_bf16_hi(wu1.y);
                        const float w14 = nc_bf16_lo(wu1.z), w15 = nc_bf16_hi(wu1.z);
                        const float w16 = nc_bf16_lo(wu1.w), w17 = nc_bf16_hi(wu1.w);
                        #pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            const float4 xa = sx[t][2 * li];
                            const float4 xb = sx[t][2 * li + 1];
                            a0[t] += w00 * xa.x + w01 * xa.y + w02 * xa.z + w03 * xa.w;
                            a1[t] += w04 * xb.x + w05 * xb.y + w06 * xb.z + w07 * xb.w;
                            b0[t] += w10 * xa.x + w11 * xa.y + w12 * xa.z + w13 * xa.w;
                            b1[t] += w14 * xb.x + w15 * xb.y + w16 * xb.z + w17 * xb.w;
                        }
                    } else {
                        #pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            const float4 xa = sx[t][2 * li];
                            const float4 xb = sx[t][2 * li + 1];
                            a0[t] += w00 * xa.x + w01 * xa.y + w02 * xa.z + w03 * xa.w;
                            a1[t] += w04 * xb.x + w05 * xb.y + w06 * xb.z + w07 * xb.w;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    if (valid) {
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float s0 = nc_warp_sum(a0[t] + a1[t]);
            if (lane == 0) { y[(size_t) t * y_stride + row0] = s0; }
            if (has1) {
                const float s1 = nc_warp_sum(b0[t] + b1[t]);
                if (lane == 0) { y[(size_t) t * y_stride + row0 + 1] = s1; }
            }
        }
    }
}
#endif

#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
// Software-pipelined, L2-swizzled 128x64x32 CUDA BF16->FP16 WMMA GEMM with STS.128 and fused RELU2 epilogue.
// Used for T < 128 or (n_in % 64) != 0 where 128x64 keeps all 8 warps busy on smaller token chunks.
template <bool RELU2 = false>
__global__ __launch_bounds__(256, 2) void gemm_bf16_wmma_kernel(const uint16_t * __restrict__ W,
                                                                const __half * __restrict__ x16,
                                                                const float * __restrict__ x16_scale,
                                                                float * __restrict__ y, int y_stride,
                                                                int n_out, int n_in, int T) {
    using namespace nvcuda;
    __shared__ __align__(16) union {
        struct {
            __half W[128 * 40];
            __half X[64 * 40];
        } ab;
        float C[8 * 16 * 16];
    } sm;

    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int w_row = warp & 3;
    const int w_col = warp >> 2;
    const int num_n = (int) gridDim.x;
    const int num_m = (int) gridDim.y;
    constexpr int kGroupM = 4;
    const int linear     = (int) blockIdx.y * num_n + (int) blockIdx.x;
    const int group_size = kGroupM * num_n;
    const int group_id   = linear / group_size;
    const int first_m    = group_id * kGroupM;
    const int gm         = (num_m - first_m < kGroupM) ? (num_m - first_m) : kGroupM;
    const int in_group   = linear - group_id * group_size;
    const int row0       = (first_m + (in_group % gm)) * 128;
    const int col0       = (in_group / gm) * 64;
    const int nb         = n_in >> 5;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa0, fa1;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0, fb1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float>                fc00, fc01, fc10, fc11;
    wmma::fill_fragment(fc00, 0.0f);
    wmma::fill_fragment(fc01, 0.0f);
    wmma::fill_fragment(fc10, 0.0f);
    wmma::fill_fragment(fc11, 0.0f);

    const int r_base = tid >> 2;
    const int cc0    = (tid & 3) << 3;
    const uint16_t * wp0 = (row0 + r_base      < n_out) ? (W   + (size_t) (row0 + r_base)      * (size_t) n_in + cc0) : nullptr;
    const uint16_t * wp1 = (row0 + r_base + 64 < n_out) ? (W   + (size_t) (row0 + r_base + 64) * (size_t) n_in + cc0) : nullptr;
    const __half *   xp0 = (col0 + r_base      < T)     ? (x16 + (size_t) (col0 + r_base)      * (size_t) n_in + cc0) : nullptr;

    uint4 * dst_w0 = reinterpret_cast<uint4 *>(sm.ab.W + (r_base + 0)  * 40 + cc0);
    uint4 * dst_w1 = reinterpret_cast<uint4 *>(sm.ab.W + (r_base + 64) * 40 + cc0);
    uint4 * dst_x0 = reinterpret_cast<uint4 *>(sm.ab.X + r_base        * 40 + cc0);

    if (nb > 0) {
        const uint4 w0 = wp0 ? __ldg(reinterpret_cast<const uint4 *>(wp0)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 w1 = wp1 ? __ldg(reinterpret_cast<const uint4 *>(wp1)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 x0 = xp0 ? __ldg(reinterpret_cast<const uint4 *>(xp0)) : make_uint4(0u, 0u, 0u, 0u);
        *dst_w0 = wp0 ? nc_bf16x8_to_h8(w0) : make_uint4(0u, 0u, 0u, 0u);
        *dst_w1 = wp1 ? nc_bf16x8_to_h8(w1) : make_uint4(0u, 0u, 0u, 0u);
        *dst_x0 = x0;
        __syncthreads();
    }

    for (int b = 0; b < nb; ++b) {
        uint4 nw0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 nw1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 nx0 = make_uint4(0u, 0u, 0u, 0u);
        if (b + 1 < nb) {
            const size_t ko = (size_t) (b + 1) * 32u;
            if (wp0) { nw0 = __ldg(reinterpret_cast<const uint4 *>(wp0 + ko)); }
            if (wp1) { nw1 = __ldg(reinterpret_cast<const uint4 *>(wp1 + ko)); }
            if (xp0) { nx0 = __ldg(reinterpret_cast<const uint4 *>(xp0 + ko)); }
        }
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            wmma::load_matrix_sync(fa0, sm.ab.W + (w_row * 32)      * 40 + kk, 40);
            wmma::load_matrix_sync(fa1, sm.ab.W + (w_row * 32 + 16) * 40 + kk, 40);
            wmma::load_matrix_sync(fb0, sm.ab.X + (w_col * 32)      * 40 + kk, 40);
            wmma::load_matrix_sync(fb1, sm.ab.X + (w_col * 32 + 16) * 40 + kk, 40);
            wmma::mma_sync(fc00, fa0, fb0, fc00);
            wmma::mma_sync(fc01, fa0, fb1, fc01);
            wmma::mma_sync(fc10, fa1, fb0, fc10);
            wmma::mma_sync(fc11, fa1, fb1, fc11);
        }
        if (b + 1 < nb) {
            __syncthreads();
            *dst_w0 = wp0 ? nc_bf16x8_to_h8(nw0) : make_uint4(0u, 0u, 0u, 0u);
            *dst_w1 = wp1 ? nc_bf16x8_to_h8(nw1) : make_uint4(0u, 0u, 0u, 0u);
            *dst_x0 = nx0;
            __syncthreads();
        }
    }
    __syncthreads();
    auto store_tile = [&](const wmma::fragment<wmma::accumulator, 16, 16, 16, float> & fc, int r_off, int c_off) {
        wmma::store_matrix_sync(sm.C + warp * 256, fc, 16, wmma::mem_row_major);
        __syncwarp();
        for (int e = lane; e < 256; e += 32) {
            const int lr = e >> 4;
            const int lc = e & 15;
            const int gr = row0 + w_row * 32 + r_off + lr;
            const int gc = col0 + w_col * 32 + c_off + lc;
            if (gr < n_out && gc < T) {
                float v = sm.C[warp * 256 + e] * __ldg(&x16_scale[gc]);
                if (RELU2) {
                    v = 16.0f * tanhf(v / 16.0f);
                    v = fmaxf(v, 0.0f);
                    v = v * v;
                }
                y[(size_t) gc * (size_t) y_stride + (size_t) gr] = v;
            }
        }
        __syncwarp();
    };
    store_tile(fc00, 0, 0);
    store_tile(fc01, 0, 16);
    store_tile(fc10, 16, 0);
    store_tile(fc11, 16, 16);
}

// High-throughput 64x128x64 (BK=64) software-pipelined, L2-swizzled CUDA BF16->FP16 WMMA GEMM with fused RELU2.
// 8 warps (2x4), 2x2 WMMA tiles/warp (32x32 output), 27 KB smem -> 2 CTAs/SM on Volta sm_70, 0 register spill.
// Cuts __syncthreads() in half, coalesces 128B global loads, and hides HBM2/L2 latency behind 16 HMMA ops/tile.
template <bool RELU2 = false>
__global__ __launch_bounds__(256, 2) void gemm_bf16_wmma_64x128_k64_kernel(const uint16_t * __restrict__ W,
                                                                           const __half * __restrict__ x16,
                                                                           const float * __restrict__ x16_scale,
                                                                           float * __restrict__ y, int y_stride,
                                                                           int n_out, int n_in, int T) {
    using namespace nvcuda;
    __shared__ __align__(16) union {
        struct {
            __half W[64 * 72];
            __half X[128 * 72];
        } ab;
        float C[8 * 16 * 16];
    } sm;

    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int w_row = warp & 1;   // 0..1 -> 2x32 = 64 rows
    const int w_col = warp >> 1;  // 0..3 -> 4x32 = 128 cols
    const int num_n = (int) gridDim.x;
    const int num_m = (int) gridDim.y;
    constexpr int kGroupM = 4;
    const int linear     = (int) blockIdx.y * num_n + (int) blockIdx.x;
    const int group_size = kGroupM * num_n;
    const int group_id   = linear / group_size;
    const int first_m    = group_id * kGroupM;
    const int gm         = (num_m - first_m < kGroupM) ? (num_m - first_m) : kGroupM;
    const int in_group   = linear - group_id * group_size;
    const int row0       = (first_m + (in_group % gm)) * 64;
    const int col0       = (in_group / gm) * 128;
    const int nk         = n_in >> 6;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa[2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float>                fc[2][2];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) { wmma::fill_fragment(fc[mi][ni], 0.0f); }
    }

    const int r_w = tid >> 3;         // 0..31
    const int c8  = (tid & 7) << 3;   // 0, 8, ..., 56 (8 threads = 128B contiguous row)
    const uint16_t * wp0 = (row0 + r_w      < n_out) ? (W   + (size_t) (row0 + r_w)      * (size_t) n_in + c8) : nullptr;
    const uint16_t * wp1 = (row0 + r_w + 32 < n_out) ? (W   + (size_t) (row0 + r_w + 32) * (size_t) n_in + c8) : nullptr;
    const __half *   xp0 = (col0 + r_w      < T)     ? (x16 + (size_t) (col0 + r_w)      * (size_t) n_in + c8) : nullptr;
    const __half *   xp1 = (col0 + r_w + 32 < T)     ? (x16 + (size_t) (col0 + r_w + 32) * (size_t) n_in + c8) : nullptr;
    const __half *   xp2 = (col0 + r_w + 64 < T)     ? (x16 + (size_t) (col0 + r_w + 64) * (size_t) n_in + c8) : nullptr;
    const __half *   xp3 = (col0 + r_w + 96 < T)     ? (x16 + (size_t) (col0 + r_w + 96) * (size_t) n_in + c8) : nullptr;

    uint4 * dst_w0 = reinterpret_cast<uint4 *>(sm.ab.W + (r_w + 0)  * 72 + c8);
    uint4 * dst_w1 = reinterpret_cast<uint4 *>(sm.ab.W + (r_w + 32) * 72 + c8);
    uint4 * dst_x0 = reinterpret_cast<uint4 *>(sm.ab.X + (r_w + 0)  * 72 + c8);
    uint4 * dst_x1 = reinterpret_cast<uint4 *>(sm.ab.X + (r_w + 32) * 72 + c8);
    uint4 * dst_x2 = reinterpret_cast<uint4 *>(sm.ab.X + (r_w + 64) * 72 + c8);
    uint4 * dst_x3 = reinterpret_cast<uint4 *>(sm.ab.X + (r_w + 96) * 72 + c8);

    if (nk > 0) {
        const uint4 w0 = wp0 ? __ldg(reinterpret_cast<const uint4 *>(wp0)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 w1 = wp1 ? __ldg(reinterpret_cast<const uint4 *>(wp1)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 x0 = xp0 ? __ldg(reinterpret_cast<const uint4 *>(xp0)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 x1 = xp1 ? __ldg(reinterpret_cast<const uint4 *>(xp1)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 x2 = xp2 ? __ldg(reinterpret_cast<const uint4 *>(xp2)) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 x3 = xp3 ? __ldg(reinterpret_cast<const uint4 *>(xp3)) : make_uint4(0u, 0u, 0u, 0u);
        *dst_w0 = wp0 ? nc_bf16x8_to_h8(w0) : make_uint4(0u, 0u, 0u, 0u);
        *dst_w1 = wp1 ? nc_bf16x8_to_h8(w1) : make_uint4(0u, 0u, 0u, 0u);
        *dst_x0 = x0;
        *dst_x1 = x1;
        *dst_x2 = x2;
        *dst_x3 = x3;
        __syncthreads();
    }

    for (int b = 0; b < nk; ++b) {
        uint4 nw0 = make_uint4(0u, 0u, 0u, 0u), nw1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 nx0 = make_uint4(0u, 0u, 0u, 0u), nx1 = make_uint4(0u, 0u, 0u, 0u);
        uint4 nx2 = make_uint4(0u, 0u, 0u, 0u), nx3 = make_uint4(0u, 0u, 0u, 0u);
        if (b + 1 < nk) {
            const size_t ko = (size_t) (b + 1) * 64u;
            if (wp0) { nw0 = __ldg(reinterpret_cast<const uint4 *>(wp0 + ko)); }
            if (wp1) { nw1 = __ldg(reinterpret_cast<const uint4 *>(wp1 + ko)); }
            if (xp0) { nx0 = __ldg(reinterpret_cast<const uint4 *>(xp0 + ko)); }
            if (xp1) { nx1 = __ldg(reinterpret_cast<const uint4 *>(xp1 + ko)); }
            if (xp2) { nx2 = __ldg(reinterpret_cast<const uint4 *>(xp2 + ko)); }
            if (xp3) { nx3 = __ldg(reinterpret_cast<const uint4 *>(xp3 + ko)); }
        }
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            wmma::load_matrix_sync(fa[0], sm.ab.W + (w_row * 32 + 0)  * 72 + kk, 72);
            wmma::load_matrix_sync(fa[1], sm.ab.W + (w_row * 32 + 16) * 72 + kk, 72);
            wmma::load_matrix_sync(fb[0], sm.ab.X + (w_col * 32 + 0)  * 72 + kk, 72);
            wmma::load_matrix_sync(fb[1], sm.ab.X + (w_col * 32 + 16) * 72 + kk, 72);
            wmma::mma_sync(fc[0][0], fa[0], fb[0], fc[0][0]);
            wmma::mma_sync(fc[0][1], fa[0], fb[1], fc[0][1]);
            wmma::mma_sync(fc[1][0], fa[1], fb[0], fc[1][0]);
            wmma::mma_sync(fc[1][1], fa[1], fb[1], fc[1][1]);
        }
        if (b + 1 < nk) {
            __syncthreads();
            *dst_w0 = wp0 ? nc_bf16x8_to_h8(nw0) : make_uint4(0u, 0u, 0u, 0u);
            *dst_w1 = wp1 ? nc_bf16x8_to_h8(nw1) : make_uint4(0u, 0u, 0u, 0u);
            *dst_x0 = nx0;
            *dst_x1 = nx1;
            *dst_x2 = nx2;
            *dst_x3 = nx3;
            __syncthreads();
        }
    }
    __syncthreads();
    float * warp_C = sm.C + warp * 256;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            wmma::store_matrix_sync(warp_C, fc[mi][ni], 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int lr = e >> 4;
                const int lc = e & 15;
                const int gr = row0 + w_row * 32 + mi * 16 + lr;
                const int gc = col0 + w_col * 32 + ni * 16 + lc;
                if (gr < n_out && gc < T) {
                    float v = warp_C[e] * __ldg(&x16_scale[gc]);
                    if (RELU2) {
                        v = 16.0f * tanhf(v / 16.0f);
                        v = fmaxf(v, 0.0f);
                        v = v * v;
                    }
                    y[(size_t) gc * (size_t) y_stride + (size_t) gr] = v;
                }
            }
            __syncwarp();
        }
    }
}
#elif defined(MAYA_USE_HIP)
// Native RDNA3/3.5/4 BF16 WMMA prefill kernel: 128x64 block tile (8 warps, 2x2 WMMA tiles per warp),
// L2-friendly N-fast/M-slow grid order (all N-tiles for a 128-row strip of W share L2),
// software-pipelined uint4 global prefetch overlapping WMMA execution, zero FP16 conversion/scaling.
template <bool RELU2 = false>
__global__ __launch_bounds__(256, 3) void gemm_bf16_wmma_kernel(const uint16_t * __restrict__ W,
                                                                const uint16_t * __restrict__ xbf,
                                                                float * __restrict__ y, int y_stride,
                                                                int n_out, int n_in, int T) {
    __shared__ __align__(16) short sm_W[128 * 40];
    __shared__ __align__(16) short sm_X[64 * 40];

    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int w_row = warp & 3;
    const int w_col = warp >> 2;
    const int col0  = (int) blockIdx.x * 64;
    const int row0  = (int) blockIdx.y * 128;
    const int nb    = n_in >> 5;
    if (nb <= 0) { return; }

    nc_hip_f8v fc00 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    nc_hip_f8v fc01 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    nc_hip_f8v fc10 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    nc_hip_f8v fc11 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int ld_r = tid >> 2;          // 0..63
    const int ld_c = (tid & 3) << 3;    // 0, 8, 16, 24
    const int gr0  = row0 + ld_r;
    const int gr1  = row0 + 64 + ld_r;
    const int gc0  = col0 + ld_r;
    const bool ok_r0 = (gr0 < n_out);
    const bool ok_r1 = (gr1 < n_out);
    const bool ok_c0 = (gc0 < T);
    const uint16_t * wp0 = ok_r0 ? (W + (size_t) gr0 * n_in + ld_c) : nullptr;
    const uint16_t * wp1 = ok_r1 ? (W + (size_t) gr1 * n_in + ld_c) : nullptr;
    const uint16_t * xp0 = ok_c0 ? (xbf + (size_t) gc0 * n_in + ld_c) : nullptr;

    uint4 wv0 = ok_r0 ? *reinterpret_cast<const uint4 *>(wp0) : make_uint4(0u, 0u, 0u, 0u);
    uint4 wv1 = ok_r1 ? *reinterpret_cast<const uint4 *>(wp1) : make_uint4(0u, 0u, 0u, 0u);
    uint4 xv0 = ok_c0 ? *reinterpret_cast<const uint4 *>(xp0) : make_uint4(0u, 0u, 0u, 0u);

    for (int b = 0; b < nb; ++b) {
        *reinterpret_cast<uint4 *>(&sm_W[ld_r * 40 + ld_c])        = wv0;
        *reinterpret_cast<uint4 *>(&sm_W[(64 + ld_r) * 40 + ld_c]) = wv1;
        *reinterpret_cast<uint4 *>(&sm_X[ld_r * 40 + ld_c])        = xv0;
        __syncthreads();

        // Prefetch next K=32 tile into registers while WMMA executes on current LDS tile.
        if (b + 1 < nb) {
            const size_t nxt = (size_t) (b + 1) * 32u;
            wv0 = ok_r0 ? *reinterpret_cast<const uint4 *>(wp0 + nxt) : make_uint4(0u, 0u, 0u, 0u);
            wv1 = ok_r1 ? *reinterpret_cast<const uint4 *>(wp1 + nxt) : make_uint4(0u, 0u, 0u, 0u);
            xv0 = ok_c0 ? *reinterpret_cast<const uint4 *>(xp0 + nxt) : make_uint4(0u, 0u, 0u, 0u);
        }

        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            nc_hip_bf16v a, b0, b1;
            nc_dev_memcpy(&b0, &sm_X[(w_col * 32 + l16) * 40 + kk], 32);
            nc_dev_memcpy(&b1, &sm_X[(w_col * 32 + 16 + l16) * 40 + kk], 32);
            nc_dev_memcpy(&a,  &sm_W[(w_row * 32 + l16) * 40 + kk], 32);
            fc00 = nc_hip_wmma_bf16(a, b0, fc00);
            fc01 = nc_hip_wmma_bf16(a, b1, fc01);
            nc_dev_memcpy(&a,  &sm_W[(w_row * 32 + 16 + l16) * 40 + kk], 32);
            fc10 = nc_hip_wmma_bf16(a, b0, fc10);
            fc11 = nc_hip_wmma_bf16(a, b1, fc11);
        }
        __syncthreads();
    }

    const int gc_a = col0 + w_col * 32 + l16;
    const int gc_b = gc_a + 16;
    if (gc_a < T) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r_off = nc_hip_wmma_row(i, hi);
            const int gr_a  = row0 + w_row * 32 + r_off;
            const int gr_b  = gr_a + 16;
            if (gr_a < n_out) {
                float v = fc00[i];
                if (RELU2) { const float tv = 16.0f * tanhf(v / 16.0f); const float rv = fmaxf(tv, 0.0f); v = rv * rv; }
                y[(size_t) gc_a * y_stride + gr_a] = v;
            }
            if (gr_b < n_out) {
                float v = fc10[i];
                if (RELU2) { const float tv = 16.0f * tanhf(v / 16.0f); const float rv = fmaxf(tv, 0.0f); v = rv * rv; }
                y[(size_t) gc_a * y_stride + gr_b] = v;
            }
        }
    }
    if (gc_b < T) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r_off = nc_hip_wmma_row(i, hi);
            const int gr_a  = row0 + w_row * 32 + r_off;
            const int gr_b  = gr_a + 16;
            if (gr_a < n_out) {
                float v = fc01[i];
                if (RELU2) { const float tv = 16.0f * tanhf(v / 16.0f); const float rv = fmaxf(tv, 0.0f); v = rv * rv; }
                y[(size_t) gc_b * y_stride + gr_a] = v;
            }
            if (gr_b < n_out) {
                float v = fc11[i];
                if (RELU2) { const float tv = 16.0f * tanhf(v / 16.0f); const float rv = fmaxf(tv, 0.0f); v = rv * rv; }
                y[(size_t) gc_b * y_stride + gr_b] = v;
            }
        }
    }
}

// Native RDNA3/3.5/4 BF16 WMMA prefill kernel (64 W-rows x 128 tokens x 64 K):
// Full 128-byte cache-line coalesced uint4 loads (8 lanes x 16 B per row), 2x fewer W reads across
// 128-token tiles, and 2x fewer barriers than K=32, preserving fused clamped-ReLU^2 epilogue.
template <bool RELU2 = false>
__global__ __launch_bounds__(256, 2) void gemm_bf16_wmma_64x128_k64_kernel(const uint16_t * __restrict__ W,
                                                                           const uint16_t * __restrict__ xbf,
                                                                           float * __restrict__ y, int y_stride,
                                                                           int n_out, int n_in, int T) {
    __shared__ __align__(16) short sm_W[64 * 72];
    __shared__ __align__(16) short sm_X[128 * 72];

    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int w_row = warp & 1;         // 0..1 (2 x 32 = 64 rows)
    const int w_col = warp >> 1;        // 0..3 (4 x 32 = 128 cols)
    const int col0  = (int) blockIdx.x * 128;
    const int row0  = (int) blockIdx.y * 64;
    const int nb    = n_in >> 6;
    if (nb <= 0) { return; }

    nc_hip_f8v fc00 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    nc_hip_f8v fc01 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    nc_hip_f8v fc10 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    nc_hip_f8v fc11 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int ld_r = tid >> 3;          // 0..31
    const int ld_c = (tid & 7) << 3;    // 0, 8, 16, 24, 32, 40, 48, 56 (8 lanes = 128B full cache line)
    const int gr0  = row0 + ld_r;
    const int gr1  = row0 + 32 + ld_r;
    const int gc0  = col0 + ld_r;
    const int gc1  = col0 + 32 + ld_r;
    const int gc2  = col0 + 64 + ld_r;
    const int gc3  = col0 + 96 + ld_r;
    const bool ok_r0 = (gr0 < n_out);
    const bool ok_r1 = (gr1 < n_out);
    const bool ok_c0 = (gc0 < T);
    const bool ok_c1 = (gc1 < T);
    const bool ok_c2 = (gc2 < T);
    const bool ok_c3 = (gc3 < T);
    const uint16_t * wp0 = ok_r0 ? (W + (size_t) gr0 * n_in + ld_c) : nullptr;
    const uint16_t * wp1 = ok_r1 ? (W + (size_t) gr1 * n_in + ld_c) : nullptr;
    const uint16_t * xp0 = ok_c0 ? (xbf + (size_t) gc0 * n_in + ld_c) : nullptr;
    const uint16_t * xp1 = ok_c1 ? (xbf + (size_t) gc1 * n_in + ld_c) : nullptr;
    const uint16_t * xp2 = ok_c2 ? (xbf + (size_t) gc2 * n_in + ld_c) : nullptr;
    const uint16_t * xp3 = ok_c3 ? (xbf + (size_t) gc3 * n_in + ld_c) : nullptr;

    uint4 wv0 = ok_r0 ? *reinterpret_cast<const uint4 *>(wp0) : make_uint4(0u, 0u, 0u, 0u);
    uint4 wv1 = ok_r1 ? *reinterpret_cast<const uint4 *>(wp1) : make_uint4(0u, 0u, 0u, 0u);
    uint4 xv0 = ok_c0 ? *reinterpret_cast<const uint4 *>(xp0) : make_uint4(0u, 0u, 0u, 0u);
    uint4 xv1 = ok_c1 ? *reinterpret_cast<const uint4 *>(xp1) : make_uint4(0u, 0u, 0u, 0u);
    uint4 xv2 = ok_c2 ? *reinterpret_cast<const uint4 *>(xp2) : make_uint4(0u, 0u, 0u, 0u);
    uint4 xv3 = ok_c3 ? *reinterpret_cast<const uint4 *>(xp3) : make_uint4(0u, 0u, 0u, 0u);

    for (int b = 0; b < nb; ++b) {
        *reinterpret_cast<uint4 *>(&sm_W[ld_r * 72 + ld_c])        = wv0;
        *reinterpret_cast<uint4 *>(&sm_W[(32 + ld_r) * 72 + ld_c]) = wv1;
        *reinterpret_cast<uint4 *>(&sm_X[ld_r * 72 + ld_c])        = xv0;
        *reinterpret_cast<uint4 *>(&sm_X[(32 + ld_r) * 72 + ld_c]) = xv1;
        *reinterpret_cast<uint4 *>(&sm_X[(64 + ld_r) * 72 + ld_c]) = xv2;
        *reinterpret_cast<uint4 *>(&sm_X[(96 + ld_r) * 72 + ld_c]) = xv3;
        __syncthreads();

        if (b + 1 < nb) {
            const size_t nxt = (size_t) (b + 1) * 64u;
            wv0 = ok_r0 ? *reinterpret_cast<const uint4 *>(wp0 + nxt) : make_uint4(0u, 0u, 0u, 0u);
            wv1 = ok_r1 ? *reinterpret_cast<const uint4 *>(wp1 + nxt) : make_uint4(0u, 0u, 0u, 0u);
            xv0 = ok_c0 ? *reinterpret_cast<const uint4 *>(xp0 + nxt) : make_uint4(0u, 0u, 0u, 0u);
            xv1 = ok_c1 ? *reinterpret_cast<const uint4 *>(xp1 + nxt) : make_uint4(0u, 0u, 0u, 0u);
            xv2 = ok_c2 ? *reinterpret_cast<const uint4 *>(xp2 + nxt) : make_uint4(0u, 0u, 0u, 0u);
            xv3 = ok_c3 ? *reinterpret_cast<const uint4 *>(xp3 + nxt) : make_uint4(0u, 0u, 0u, 0u);
        }

        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            nc_hip_bf16v a, b0, b1;
            nc_dev_memcpy(&b0, &sm_X[(w_col * 32 + l16) * 72 + kk], 32);
            nc_dev_memcpy(&b1, &sm_X[(w_col * 32 + 16 + l16) * 72 + kk], 32);
            nc_dev_memcpy(&a,  &sm_W[(w_row * 32 + l16) * 72 + kk], 32);
            fc00 = nc_hip_wmma_bf16(a, b0, fc00);
            fc01 = nc_hip_wmma_bf16(a, b1, fc01);
            nc_dev_memcpy(&a,  &sm_W[(w_row * 32 + 16 + l16) * 72 + kk], 32);
            fc10 = nc_hip_wmma_bf16(a, b0, fc10);
            fc11 = nc_hip_wmma_bf16(a, b1, fc11);
        }
        __syncthreads();
    }

    const int gc_a = col0 + w_col * 32 + l16;
    const int gc_b = gc_a + 16;
    if (gc_a < T) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r_off = nc_hip_wmma_row(i, hi);
            const int gr_a  = row0 + w_row * 32 + r_off;
            const int gr_b  = gr_a + 16;
            if (gr_a < n_out) {
                float v = fc00[i];
                if (RELU2) { const float tv = 16.0f * tanhf(v / 16.0f); const float rv = fmaxf(tv, 0.0f); v = rv * rv; }
                y[(size_t) gc_a * y_stride + gr_a] = v;
            }
            if (gr_b < n_out) {
                float v = fc10[i];
                if (RELU2) { const float tv = 16.0f * tanhf(v / 16.0f); const float rv = fmaxf(tv, 0.0f); v = rv * rv; }
                y[(size_t) gc_a * y_stride + gr_b] = v;
            }
        }
    }
    if (gc_b < T) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r_off = nc_hip_wmma_row(i, hi);
            const int gr_a  = row0 + w_row * 32 + r_off;
            const int gr_b  = gr_a + 16;
            if (gr_a < n_out) {
                float v = fc01[i];
                if (RELU2) { const float tv = 16.0f * tanhf(v / 16.0f); const float rv = fmaxf(tv, 0.0f); v = rv * rv; }
                y[(size_t) gc_b * y_stride + gr_a] = v;
            }
            if (gr_b < n_out) {
                float v = fc11[i];
                if (RELU2) { const float tv = 16.0f * tanhf(v / 16.0f); const float rv = fmaxf(tv, 0.0f); v = rv * rv; }
                y[(size_t) gc_b * y_stride + gr_b] = v;
            }
        }
    }
}
#endif

__global__ void embed_tokens_bf16_kernel(const uint16_t * __restrict__ table, uint64_t rb,
                                         const int32_t * __restrict__ tokens, float * __restrict__ streams,
                                         int n_in, int n_streams) {
    const int t = (int) blockIdx.y;
    const uint16_t * row = reinterpret_cast<const uint16_t *>(reinterpret_cast<const uint8_t *>(table) +
                                                              (size_t) tokens[t] * rb);
    float * dst = streams + (size_t) t * n_streams * n_in;
    for (int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x; i < n_in;
         i += (int) gridDim.x * (int) blockDim.x) {
        const float val = nc_load_bf16(row[i]);
        for (int s = 0; s < n_streams; ++s) { dst[(size_t) s * n_in + i] = val; }
    }
}

__global__ void embed_bf16_kernel(const uint16_t * __restrict__ row, float * __restrict__ streams, int n_in,
                                  int n_streams) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_in; i += gridDim.x * blockDim.x) {
        const float val = nc_load_bf16(row[i]);
        for (int s = 0; s < n_streams; ++s) { streams[(size_t) s * n_in + i] = val; }
    }
}

__global__ void embed_row_bf16_kernel(const uint16_t * __restrict__ row, float * __restrict__ dst, int n_in) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_in; i += gridDim.x * blockDim.x) {
        dst[i] = nc_load_bf16(row[i]);
    }
}

__global__ void embed_tokens_q8_0_kernel(const uint8_t * __restrict__ table, uint64_t rb,
                                         const int32_t * __restrict__ tokens, float * __restrict__ streams,
                                         int n_in, int n_streams) {
    const int t   = (int) blockIdx.y;
    const int nb  = n_in >> 5;
    const uint8_t * row = table + (size_t) tokens[t] * rb;
    float *         dst = streams + (size_t) t * n_streams * n_in;
    for (int b = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x; b < nb; b += (int) gridDim.x * (int) blockDim.x) {
        const uint8_t * blk = row + (size_t) b * 34u;
        const float     d   = nc_load_f16(blk);
        const int8_t *  q   = reinterpret_cast<const int8_t *>(blk + 2);
        for (int j = 0; j < 32; ++j) {
            const float val = d * (float) q[j];
            for (int s = 0; s < n_streams; ++s) { dst[(size_t) s * n_in + (size_t) b * 32 + j] = val; }
        }
    }
}

__global__ void embed_tokens_f32_kernel(const float * __restrict__ table, uint64_t rb,
                                        const int32_t * __restrict__ tokens, float * __restrict__ streams,
                                        int n_in, int n_streams) {
    const int t   = (int) blockIdx.y;
    const float * row = reinterpret_cast<const float *>(reinterpret_cast<const uint8_t *>(table) + (size_t) tokens[t] * rb);
    float *       dst = streams + (size_t) t * n_streams * n_in;
    for (int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x; i < n_in; i += (int) gridDim.x * (int) blockDim.x) {
        const float val = row[i];
        for (int s = 0; s < n_streams; ++s) { dst[(size_t) s * n_in + i] = val; }
    }
}

__global__ void embed_q8_0_kernel(const uint8_t * __restrict__ row, float * __restrict__ streams, int n_in,
                                  int n_streams) {
    const int nb = n_in >> 5;
    for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < nb; b += gridDim.x * blockDim.x) {
        const uint8_t * blk = row + (size_t) b * 34u;
        const float     d   = nc_load_f16(blk);
        const int8_t *  q   = reinterpret_cast<const int8_t *>(blk + 2);
        for (int j = 0; j < 32; ++j) {
            const float val = d * (float) q[j];
            for (int s = 0; s < n_streams; ++s) { streams[(size_t) s * n_in + (size_t) b * 32 + j] = val; }
        }
    }
}

__global__ void embed_f32_kernel(const float * __restrict__ row, float * __restrict__ streams, int n_in,
                                 int n_streams) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_in; i += gridDim.x * blockDim.x) {
        for (int s = 0; s < n_streams; ++s) { streams[(size_t) s * n_in + i] = row[i]; }
    }
}

__global__ void embed_f32_rows_kernel(const float * __restrict__ rows, float * __restrict__ streams, int n_in,
                                      int n_streams) {
    const int t = (int) blockIdx.y;
    const float * row = rows + (size_t) t * (size_t) n_in;
    float *       dst = streams + (size_t) t * (size_t) n_streams * (size_t) n_in;
    for (int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x; i < n_in;
         i += (int) gridDim.x * (int) blockDim.x) {
        const float val = row[i];
        for (int s = 0; s < n_streams; ++s) { dst[(size_t) s * (size_t) n_in + (size_t) i] = val; }
    }
}

__global__ void embed_row_q8_0_kernel(const uint8_t * __restrict__ row, float * __restrict__ dst, int n_in) {
    const int nb = n_in >> 5;
    for (int b = blockIdx.x * blockDim.x + threadIdx.x; b < nb; b += gridDim.x * blockDim.x) {
        const uint8_t * blk = row + (size_t) b * 34u;
        const float     d   = nc_load_f16(blk);
        const int8_t *  q   = reinterpret_cast<const int8_t *>(blk + 2);
        for (int j = 0; j < 32; ++j) {
            dst[(size_t) b * 32u + (size_t) j] = d * (float) q[j];
        }
    }
}

__global__ void embed_row_f32_kernel(const float * __restrict__ row, float * __restrict__ dst, int n_in) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_in; i += gridDim.x * blockDim.x) {
        dst[i] = row[i];
    }
}

__global__ void concat2_kernel(const float * __restrict__ a, const float * __restrict__ b, float * __restrict__ dst,
                               int E) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < E; i += gridDim.x * blockDim.x) {
        dst[i]     = a[i];
        dst[E + i] = b[i];
    }
}

__global__ void concat2_batch_f4_kernel(const float * __restrict__ a, const float * __restrict__ b,
                                        float * __restrict__ dst, int E4, int T) {
    const int t = (int) blockIdx.y;
    const float4 * a4 = reinterpret_cast<const float4 *>(a) + (size_t) t * (size_t) E4;
    const float4 * b4 = reinterpret_cast<const float4 *>(b) + (size_t) t * (size_t) E4;
    float4 *       d4 = reinterpret_cast<float4 *>(dst) + (size_t) t * (size_t) (2 * E4);
    for (int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x; i < E4;
         i += (int) gridDim.x * (int) blockDim.x) {
        d4[i]      = a4[i];
        d4[E4 + i] = b4[i];
    }
}

__global__ void logits_max_part_kernel(const float * __restrict__ logits, int n_vocab, float * __restrict__ part_max,
                                       int32_t * __restrict__ part_id) {
    __shared__ float   s_val[256];
    __shared__ int32_t s_id[256];
    const int tid = (int) threadIdx.x;
    float   best_v = -3.402823466e+38f;
    int32_t best_i = 0x7fffffff;
    for (int i = (int) blockIdx.x * (int) blockDim.x + tid; i < n_vocab; i += (int) gridDim.x * (int) blockDim.x) {
        const float x = logits[i];
        if (isfinite(x)) {
            if (best_i == 0x7fffffff || x > best_v || (x == best_v && i < best_i)) {
                best_v = x;
                best_i = (int32_t) i;
            }
        }
    }
    s_val[tid] = best_v;
    s_id[tid]  = best_i;
    __syncthreads();
    for (int st = (int) blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) {
            const float   rv = s_val[tid + st];
            const int32_t ri = s_id[tid + st];
            if (ri != 0x7fffffff &&
                (s_id[tid] == 0x7fffffff || rv > s_val[tid] || (rv == s_val[tid] && ri < s_id[tid]))) {
                s_val[tid] = rv;
                s_id[tid]  = ri;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        part_max[blockIdx.x] = s_val[0];
        part_id[blockIdx.x]  = s_id[0];
    }
}

__global__ void logits_sumexp_part_kernel(const float * __restrict__ logits, int n_vocab,
                                          const float * __restrict__ part_max, const int32_t * __restrict__ part_id,
                                          int n_parts, float * __restrict__ mx_out, int32_t * __restrict__ id_out,
                                          nc_sumexp_t * __restrict__ part_sum) {
    __shared__ float       s_mx;
    __shared__ int32_t     s_id;
    __shared__ nc_sumexp_t s_sum[256];
    const int tid = (int) threadIdx.x;
    if (tid == 0) {
        float   bv = -3.402823466e+38f;
        int32_t bi = 0x7fffffff;
        for (int p = 0; p < n_parts; ++p) {
            const float   rv = part_max[p];
            const int32_t ri = part_id[p];
            if (ri != 0x7fffffff && (bi == 0x7fffffff || rv > bv || (rv == bv && ri < bi))) {
                bv = rv;
                bi = ri;
            }
        }
        s_mx = bv;
        s_id = bi;
        if (blockIdx.x == 0) {
            *mx_out = bv;
            *id_out = bi;
        }
    }
    __syncthreads();
    const float mx = s_mx;
    const bool  ok = s_id != 0x7fffffff;
    nc_sumexp_t sum = (nc_sumexp_t) 0;
    if (ok) {
        for (int i = (int) blockIdx.x * (int) blockDim.x + tid; i < n_vocab; i += (int) gridDim.x * (int) blockDim.x) {
            const float x = logits[i];
            if (isfinite(x)) {
#if defined(MAYA_USE_SYCL)
                sum += expf(x - mx);
#else
                sum += exp((double) (x - mx));
#endif
            }
        }
    }
    s_sum[tid] = sum;
    __syncthreads();
    for (int st = (int) blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) { s_sum[tid] += s_sum[tid + st]; }
        __syncthreads();
    }
    if (tid == 0) { part_sum[blockIdx.x] = s_sum[0]; }
}

__global__ void logits_sumexp_final_kernel(const nc_sumexp_t * __restrict__ part_sum, int n_parts,
                                           const int32_t * __restrict__ id_in, float * __restrict__ p_top_out) {
    __shared__ nc_sumexp_t s_tot[256];
    const int tid = (int) threadIdx.x;
    nc_sumexp_t v = (nc_sumexp_t) 0;
    for (int p = tid; p < n_parts; p += (int) blockDim.x) { v += part_sum[p]; }
    s_tot[tid] = v;
    __syncthreads();
    for (int st = (int) blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) { s_tot[tid] += s_tot[tid + st]; }
        __syncthreads();
    }
    if (tid == 0) {
        if (*id_in == 0x7fffffff) {
            *p_top_out = -1.0f;
            return;
        }
        const nc_sumexp_t total = s_tot[0];
        *p_top_out = total > (nc_sumexp_t) 0 ? (float) ((nc_sumexp_t) 1 / total) : 0.0f;
    }
}

// ---------------------------------------------------------------- norms / elementwise

__global__ void rmsnorm_kernel(const float * x, const float * __restrict__ w, float * y,
                               int n, float eps) {
    __shared__ float red[8];
    const int row = (int) blockIdx.x;
    const float * xr = x + (size_t) row * n;
    float *       yr = y + (size_t) row * n;
    float sum = 0.0f;
    for (int i = (int) threadIdx.x; i < n; i += (int) blockDim.x) {
        const float v = xr[i];
        sum += v * v;
    }
    const float tot = nc_block_sum(sum, red);
    const float scale = rsqrtf(tot / (float) n + eps);
    for (int i = (int) threadIdx.x; i < n; i += (int) blockDim.x) { yr[i] = (xr[i] * scale) * w[i]; }
}

__global__ void layernorm_kernel(const float * __restrict__ x, const float * __restrict__ w,
                                 const float * __restrict__ b, float * __restrict__ y, int n, float eps) {
    __shared__ float red[8];
    const int row = (int) blockIdx.x;
    const float * xr = x + (size_t) row * n;
    float *       yr = y + (size_t) row * n;
    float sum = 0.0f;
    for (int i = (int) threadIdx.x; i < n; i += (int) blockDim.x) { sum += xr[i]; }
    const float mu = nc_block_sum(sum, red) / (float) n;
    float var = 0.0f;
    for (int i = (int) threadIdx.x; i < n; i += (int) blockDim.x) {
        const float d = xr[i] - mu;
        var += d * d;
    }
    const float inv = rsqrtf(nc_block_sum(var, red) / (float) n + eps);
    for (int i = (int) threadIdx.x; i < n; i += (int) blockDim.x) {
        yr[i] = ((xr[i] - mu) * inv) * w[i] + b[i];
    }
}

__global__ void wide_read_kernel(const float * __restrict__ streams, const float * __restrict__ factors,
                                 float * __restrict__ out, int n_embd, int n_streams) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = (int) blockIdx.y;
    if (i >= n_embd) { return; }
    const float * st = streams + (size_t) t * n_streams * n_embd;
    float acc = 0.0f;
    for (int s = 0; s < n_streams; ++s) { acc += factors[s] * st[(size_t) s * n_embd + i]; }
    out[(size_t) t * n_embd + i] = acc;
}

__global__ void wide_read_rmsnorm_kernel(const float * __restrict__ streams, const float * __restrict__ factors,
                                         const float * __restrict__ norm, float * __restrict__ out, int n_embd,
                                         int n_streams, float eps) {
    extern __shared__ float sh_acc[];
    __shared__ float red[8];
    const int t  = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const float * st = streams + (size_t) t * n_streams * n_embd;
    float *       yr = out + (size_t) t * n_embd;
    const float f0 = factors[0];
    const float f1 = n_streams > 1 ? factors[1] : 0.0f;
    const float f2 = n_streams > 2 ? factors[2] : 0.0f;
    float sum = 0.0f;
    if ((n_embd & 3) == 0 && n_streams == 3) {
        const int n4 = n_embd >> 2;
        const float4 * s0 = reinterpret_cast<const float4 *>(st);
        const float4 * s1 = reinterpret_cast<const float4 *>(st + n_embd);
        const float4 * s2 = reinterpret_cast<const float4 *>(st + 2 * n_embd);
        float4 * sh4 = reinterpret_cast<float4 *>(sh_acc);
        for (int i = tid; i < n4; i += (int) blockDim.x) {
            const float4 a = s0[i], b = s1[i], c = s2[i];
            const float4 r = make_float4(f0 * a.x + f1 * b.x + f2 * c.x,
                                         f0 * a.y + f1 * b.y + f2 * c.y,
                                         f0 * a.z + f1 * b.z + f2 * c.z,
                                         f0 * a.w + f1 * b.w + f2 * c.w);
            sh4[i] = r;
            sum += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        }
        const float scale = rsqrtf(nc_block_sum(sum, red) / (float) n_embd + eps);
        const float4 * n4w = reinterpret_cast<const float4 *>(norm);
        float4 * y4 = reinterpret_cast<float4 *>(yr);
        for (int i = tid; i < n4; i += (int) blockDim.x) {
            const float4 r = sh4[i];
            const float4 w = n4w[i];
            y4[i] = make_float4((r.x * scale) * w.x, (r.y * scale) * w.y,
                                (r.z * scale) * w.z, (r.w * scale) * w.w);
        }
        return;
    }
    for (int i = tid; i < n_embd; i += (int) blockDim.x) {
        float acc = f0 * st[i];
        for (int s = 1; s < n_streams; ++s) { acc += factors[s] * st[(size_t) s * n_embd + i]; }
        sh_acc[i] = acc;
        sum += acc * acc;
    }
    const float scale = rsqrtf(nc_block_sum(sum, red) / (float) n_embd + eps);
    for (int i = tid; i < n_embd; i += (int) blockDim.x) {
        yr[i] = (sh_acc[i] * scale) * norm[i];
    }
}

__global__ void wide_write_kernel(float * __restrict__ streams, const float * __restrict__ update,
                                  const float * __restrict__ ret, const float * __restrict__ wfac, int n_embd,
                                  int n_streams) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = (int) blockIdx.y;
    if (i >= n_embd) { return; }
    float *       st = streams + (size_t) t * n_streams * n_embd;
    const float * up = update + (size_t) t * n_embd;
    for (int s = 0; s < n_streams; ++s) {
        const size_t at = (size_t) s * n_embd + i;
        st[at] = st[at] * ret[s] + up[i] * wfac[s];
    }
}

__global__ void wide_write_add2_kernel(float * __restrict__ streams, const float * __restrict__ u1,
                                       const float * __restrict__ u2, const float * __restrict__ ret,
                                       const float * __restrict__ wfac, int n_embd4, int n_streams) {
    const int i4 = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int t  = (int) blockIdx.y;
    if (i4 >= n_embd4) { return; }
    float4 *       st = reinterpret_cast<float4 *>(streams) + (size_t) t * (size_t) n_streams * (size_t) n_embd4;
    const float4   a  = reinterpret_cast<const float4 *>(u1)[(size_t) t * (size_t) n_embd4 + (size_t) i4];
    const float4   b  = reinterpret_cast<const float4 *>(u2)[(size_t) t * (size_t) n_embd4 + (size_t) i4];
    const float4   u  = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    for (int s = 0; s < n_streams; ++s) {
        const size_t at = (size_t) s * (size_t) n_embd4 + (size_t) i4;
        const float  r  = ret[s];
        const float  w  = wfac[s];
        float4 cur = st[at];
        cur.x = cur.x * r + u.x * w;
        cur.y = cur.y * r + u.y * w;
        cur.z = cur.z * r + u.z * w;
        cur.w = cur.w * r + u.w * w;
        st[at] = cur;
    }
}

__global__ void gated_rmsnorm_kernel(const float * __restrict__ x, const float * __restrict__ gate,
                                     const float * __restrict__ w, float * __restrict__ y, int dim, float eps,
                                     int G) {
    __shared__ float red[256];
    const int g = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int base = (t * G + g) * dim;
    const int wbase = g * dim;
    float val = 0.0f;
    if ((int) threadIdx.x < dim) {
        const float gv = gate[base + threadIdx.x];
        const float sv = gv / (1.0f + expf(-gv));
        val = x[base + threadIdx.x] * sv;
    }
    red[threadIdx.x] = ((int) threadIdx.x < dim) ? (val * val) : 0.0f;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if ((int) threadIdx.x < st) { red[threadIdx.x] += red[threadIdx.x + st]; }
        __syncthreads();
    }
    if ((int) threadIdx.x < dim) {
        const float scale = rsqrtf(red[0] / (float) dim + eps);
        y[base + threadIdx.x] = (val * scale) * w[wbase + threadIdx.x];
    }
}

__global__ void clamped_relu2_kernel(float * __restrict__ v, int n, float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) { return; }
    const float t = scale * tanhf(v[i] / scale);
    const float r = fmaxf(t, 0.0f);
    v[i] = r * r;
}

__global__ void add_kernel(float * __restrict__ dst, const float * __restrict__ src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { dst[i] += src[i]; }
}
__global__ void scale_kernel(float * __restrict__ x, float s, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { x[i] *= s; }
}

// ---------------------------------------------------------------- GDP

__global__ void gdp_conv_kernel(const float * __restrict__ qkv, const float * __restrict__ conv_w,
                                float * __restrict__ hist, float * __restrict__ conv_out, int channels,
                                float * __restrict__ vw_hist_dst) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) { return; }
    const float * w  = conv_w + (size_t) c * 4u;
    const float   h0 = hist[c];
    const float   h1 = hist[channels + c];
    const float   h2 = hist[2 * channels + c];
    const float   y  = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * qkv[c];
    conv_out[c]      = y / (1.0f + expf(-y));
    hist[c]          = h1;
    hist[channels + c] = h2;
    hist[2 * channels + c] = qkv[c];
    if (vw_hist_dst) {
        vw_hist_dst[c]                = h1;
        vw_hist_dst[channels + c]     = h2;
        vw_hist_dst[2 * channels + c] = qkv[c];
    }
}

__global__ void gdp_step_kernel(const float * __restrict__ conv, const float * __restrict__ decay_log,
                                const float * __restrict__ beta_log, const float * __restrict__ ssm_a,
                                const float * __restrict__ dt_bias, float * __restrict__ S,
                                float * __restrict__ o, int G, int K, int Vh,
                                float * __restrict__ vw_s_dst) {
    extern __shared__ float sh[];
    float * sm  = sh;
    float * qn  = sm + (size_t) Vh * K;
    float * kn  = qn + K;
    float * red = kn + K;
    const int head  = blockIdx.x;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int nw    = blockDim.x >> 5;
    const int d     = G * K;
    const int dv    = G * Vh;
    const int v_off = d + 3 * d;

    float qs = 0.0f;
    for (int i = tid; i < K; i += blockDim.x) {
        const float v = conv[head * K + i];
        qs += v * v;
    }
    qs = nc_block_sum(qs, red);
    const float qscale = 1.0f / sqrtf(qs + 1e-6f) / sqrtf((float) K);
    for (int i = tid; i < K; i += blockDim.x) { qn[i] = conv[head * K + i] * qscale; }

    const float dl = decay_log[head] + dt_bias[head];
    const float sp = dl > 20.0f ? dl : log1pf(expf(dl));
    const float g  = ssm_a[head] * sp;
    const float dec = expf(g > -80.0f ? g : -80.0f);
    float *     Sh  = S + (size_t) head * Vh * K;
    for (int idx = tid; idx < Vh * K; idx += blockDim.x) { sm[idx] = Sh[idx] * dec; }
    __syncthreads();

    for (int step = 0; step < 3; ++step) {
        const float * kraw = conv + (size_t) d + (size_t) step * d + (size_t) head * K;
        float         ks   = 0.0f;
        for (int i = tid; i < K; i += blockDim.x) {
            const float v = kraw[i];
            ks += v * v;
        }
        ks = nc_block_sum(ks, red);
        const float kinv = 1.0f / sqrtf(ks + 1e-6f);
        for (int i = tid; i < K; i += blockDim.x) { kn[i] = kraw[i] * kinv; }
        __syncthreads();
        const float b = 1.0f / (1.0f + expf(-beta_log[step * G + head]));
        const float * vraw = conv + (size_t) v_off + (size_t) step * dv + (size_t) head * Vh;
        for (int rr = warp; rr < Vh; rr += nw) {
            float * row = sm + (size_t) rr * K;
            float   u   = 0.0f;
            for (int i = lane; i < K; i += 32) { u += row[i] * kn[i]; }
            u = nc_warp_sum(u);
            const float delta = b * (vraw[rr] - u);
            for (int i = lane; i < K; i += 32) { row[i] += delta * kn[i]; }
        }
        __syncthreads();
    }
    for (int rr = warp; rr < Vh; rr += nw) {
        const float * row = sm + (size_t) rr * K;
        float         ov  = 0.0f;
        for (int i = lane; i < K; i += 32) { ov += row[i] * qn[i]; }
        ov = nc_warp_sum(ov);
        if (lane == 0) { o[head * Vh + rr] = ov; }
    }
    __syncthreads();
    for (int idx = tid; idx < Vh * K; idx += blockDim.x) { Sh[idx] = sm[idx]; }
    if (vw_s_dst) {
        float * Vh_dst = vw_s_dst + (size_t) head * Vh * K;
        for (int idx = tid; idx < Vh * K; idx += blockDim.x) { Vh_dst[idx] = sm[idx]; }
    }
}

__global__ void gdp_conv_batch_kernel(const float * __restrict__ qkv, const float * __restrict__ conv_w,
                                      float * __restrict__ hist, float * __restrict__ conv_out, int channels, int T,
                                      float * __restrict__ vw_hist_dst) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) { return; }
    const float * w  = conv_w + (size_t) c * 4u;
    const float   w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float         h0 = hist[c];
    float         h1 = hist[channels + c];
    float         h2 = hist[2 * channels + c];
    const size_t  vw_stride = (size_t) 3 * (size_t) channels;
    for (int t = 0; t < T; ++t) {
        const float   x = qkv[(size_t) t * channels + c];
        const float   y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        conv_out[(size_t) t * channels + c] = y / (1.0f + __expf(-y));
        h0 = h1;
        h1 = h2;
        h2 = x;
        if (vw_hist_dst) {
            float * dst = vw_hist_dst + (size_t) t * vw_stride;
            dst[c]                = h0;
            dst[channels + c]     = h1;
            dst[2 * channels + c] = h2;
        }
    }
    hist[c]                = h0;
    hist[channels + c]     = h1;
    hist[2 * channels + c] = h2;
}

// Pre-normalizes Q (with 1/sqrt(128)) and K[0..2] in-place in conv for K == 128 across all (G, T) in parallel,
// eliminating 10 __syncthreads() per token inside gdp_step_reg_batch_kernel.
__global__ void gdp_norm_qk_128_kernel(float * __restrict__ conv, int G, int ch) {
    __shared__ float s_w[4];
    const int head = (int) blockIdx.x;
    const int t    = (int) blockIdx.y;
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d    = G * 128;
    float * ct     = conv + (size_t) t * (size_t) ch;

    auto norm_vec = [&](float * p, float extra) {
        const float v  = p[tid];
        const float ws = nc_warp_sum(v * v);
        if (lane == 0) { s_w[warp] = ws; }
        __syncthreads();
        const float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        p[tid] = v * rsqrtf(tot + 1e-6f) * extra;
        __syncthreads();
    };
    norm_vec(ct + (size_t) head * 128u, rsqrtf(128.0f));
    #pragma unroll
    for (int step = 0; step < 3; ++step) {
        norm_vec(ct + (size_t) d + (size_t) step * (size_t) d + (size_t) head * 128u, 1.0f);
    }
}

__global__ void gdp_step_reg_batch_kernel(const float * __restrict__ conv, const float * __restrict__ decay_log,
                                          const float * __restrict__ beta_log, const float * __restrict__ ssm_a,
                                          const float * __restrict__ dt_bias, float * __restrict__ S,
                                          float * __restrict__ o, int G, int Vh, int T,
                                          float * __restrict__ vw_s_dst, int pre_normed = 0) {
#if defined(MAYA_USE_HIP)
    // HIP 4-warp / 16-row-chunk specialization: K == 128, Vh <= 64, blockDim.x == 128 (4 warps, 4 rows/warp).
    // Grid is (G, ceil(Vh/16)) -> 64 blocks on 40 CUs instead of 16 blocks, half VGPRs, bit-identical reductions.
    (void) pre_normed;
    __shared__ float qn[128], kn[128], red[4];
    const int head     = (int) blockIdx.x;
    const int row_base = (int) blockIdx.y * 16;
    const int tid      = (int) threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int d        = G * 128;
    const int dv       = G * Vh;
    const int v_off    = d + 3 * d;
    const int ch       = v_off + 3 * dv;
    const float a_val  = ssm_a[head];
    const float dt_val = dt_bias[head];

    float4 * Sh4 = reinterpret_cast<float4 *>(S + (size_t) head * Vh * 128);
    float4   r[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int rr = row_base + warp + j * 4;
        if (rr < Vh) { r[j] = Sh4[rr * 32 + lane]; }
    }

    for (int t = 0; t < T; ++t) {
        const float * ct = conv + (size_t) t * ch;
        const float   qv = ct[head * 128 + tid];
        const float   qs = nc_block_sum(qv * qv, red);
        qn[tid] = qv * rsqrtf(qs + 1e-6f) * rsqrtf(128.0f);
        const float dl  = decay_log[(size_t) t * G + head] + dt_val;
        const float sp  = dl > 20.0f ? dl : log1pf(expf(dl));
        const float g   = a_val * sp;
        const float dec = expf(g > -80.0f ? g : -80.0f);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (row_base + warp + j * 4 < Vh) {
                r[j].x *= dec; r[j].y *= dec; r[j].z *= dec; r[j].w *= dec;
            }
        }
        const float * bt = beta_log + (size_t) t * (G * 3);
        for (int step = 0; step < 3; ++step) {
            const float * kraw = ct + (size_t) d + (size_t) step * d + (size_t) head * 128;
            const float   kv   = kraw[tid];
            const float   ks   = nc_block_sum(kv * kv, red);
            kn[tid] = kv * rsqrtf(ks + 1e-6f);
            __syncthreads();
            const float4  k4   = reinterpret_cast<const float4 *>(kn)[lane];
            const float   b    = 1.0f / (1.0f + expf(-bt[step * G + head]));
            const float * vraw = ct + (size_t) v_off + (size_t) step * dv + (size_t) head * Vh;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int rr = row_base + warp + j * 4;
                if (rr < Vh) {
                    float u = r[j].x * k4.x + r[j].y * k4.y + r[j].z * k4.z + r[j].w * k4.w;
                    u = nc_warp_sum(u);
                    const float delta = b * (vraw[rr] - u);
                    r[j].x += delta * k4.x;
                    r[j].y += delta * k4.y;
                    r[j].z += delta * k4.z;
                    r[j].w += delta * k4.w;
                }
            }
            __syncthreads();
        }
        const float4 q4 = reinterpret_cast<const float4 *>(qn)[lane];
        float * ot = o + (size_t) t * dv + (size_t) head * Vh;
        float4 * vw4 = vw_s_dst
            ? reinterpret_cast<float4 *>(vw_s_dst + (size_t) t * G * Vh * 128 + (size_t) head * Vh * 128)
            : nullptr;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int rr = row_base + warp + j * 4;
            if (rr < Vh) {
                float ov = r[j].x * q4.x + r[j].y * q4.y + r[j].z * q4.z + r[j].w * q4.w;
                ov = nc_warp_sum(ov);
                if (lane == 0) { ot[rr] = ov; }
                if (vw4) { vw4[rr * 32 + lane] = r[j]; }
            }
        }
        if (t + 1 < T) { __syncthreads(); }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int rr = row_base + warp + j * 4;
        if (rr < Vh) { Sh4[rr * 32 + lane] = r[j]; }
    }
#else
    // Specialized for K == 128, Vh <= 64, blockDim.x == 256 (8 warps); gridDim.y splits Vh into tiles of 16 rows
    __shared__ float qn[128], kn[128], red[8];
    const int head   = (int) blockIdx.x;
    const int n_tile = (int) gridDim.y;
    const int tile   = (int) blockIdx.y;
    const int r_per  = (Vh + n_tile - 1) / n_tile;
    const int r_beg  = tile * r_per;
    const int r_end  = (r_beg + r_per < Vh) ? (r_beg + r_per) : Vh;
    const int tid    = (int) threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int d      = G * 128;
    const int dv     = G * Vh;
    const int v_off  = d + 3 * d;
    const int ch     = v_off + 3 * dv;
    const float a_val  = ssm_a[head];
    const float dt_val = dt_bias[head];

    float4 * Sh4 = reinterpret_cast<float4 *>(S + (size_t) head * Vh * 128);
    if (n_tile == 8 && Vh == 64 && pre_normed) {
        // 8 blocks/head, 8 rows/block, 1 row/warp -> 2x SM occupancy & half register footprint for prefill!
        const int r0 = r_beg + warp;
        float4 v0 = Sh4[r0 * 32 + lane];
        for (int t = 0; t < T; ++t) {
            const float * ct  = conv + (size_t) t * ch;
            const float   dl  = __ldg(&decay_log[(size_t) t * G + head]) + dt_val;
            const float   sp  = dl > 20.0f ? dl : log1pf(__expf(dl));
            const float   g   = a_val * sp;
            const float   dec = __expf(g > -80.0f ? g : -80.0f);
            v0.x *= dec; v0.y *= dec; v0.z *= dec; v0.w *= dec;
            const float * bt = beta_log + (size_t) t * (G * 3);
            #pragma unroll
            for (int step = 0; step < 3; ++step) {
                const float4  k4   = __ldg(reinterpret_cast<const float4 *>(
                    ct + (size_t) d + (size_t) step * d + (size_t) head * 128) + lane);
                const float   b    = 1.0f / (1.0f + __expf(-__ldg(&bt[step * G + head])));
                const float * vraw = ct + (size_t) v_off + (size_t) step * dv + (size_t) head * Vh;
                const float   u0   = nc_warp_sum(v0.x * k4.x + v0.y * k4.y + v0.z * k4.z + v0.w * k4.w);
                const float   d0   = b * (__ldg(&vraw[r0]) - u0);
                v0.x += d0 * k4.x; v0.y += d0 * k4.y; v0.z += d0 * k4.z; v0.w += d0 * k4.w;
            }
            const float4 q4 = __ldg(reinterpret_cast<const float4 *>(ct + (size_t) head * 128) + lane);
            float * ot = o + (size_t) t * dv + (size_t) head * Vh;
            float4 * vw4 = vw_s_dst
                ? reinterpret_cast<float4 *>(vw_s_dst + (size_t) t * G * Vh * 128 + (size_t) head * Vh * 128)
                : nullptr;
            const float ov0 = nc_warp_sum(v0.x * q4.x + v0.y * q4.y + v0.z * q4.z + v0.w * q4.w);
            if (lane == 0) { ot[r0] = ov0; }
            if (vw4) { vw4[r0 * 32 + lane] = v0; }
        }
        Sh4[r0 * 32 + lane] = v0;
        return;
    }
    if (n_tile == 4 && Vh == 64) {
        // 4 blocks/head, 16 rows/block, 2 rows/warp -> 4x higher SM occupancy & 4x smaller register footprint.
        // When pre_normed != 0, all 8 warps run completely barrier-free across t = 0..T-1!
        const int r0 = r_beg + warp;
        const int r1 = r0 + 8;
        float4 v0 = Sh4[r0 * 32 + lane];
        float4 v1 = Sh4[r1 * 32 + lane];
        if (pre_normed) {
            for (int t = 0; t < T; ++t) {
                const float * ct = conv + (size_t) t * ch;
                const float dl  = __ldg(&decay_log[(size_t) t * G + head]) + dt_val;
                const float sp  = dl > 20.0f ? dl : log1pf(expf(dl));
                const float g   = a_val * sp;
                const float dec = expf(g > -80.0f ? g : -80.0f);
                v0.x *= dec; v0.y *= dec; v0.z *= dec; v0.w *= dec;
                v1.x *= dec; v1.y *= dec; v1.z *= dec; v1.w *= dec;
                const float * bt = beta_log + (size_t) t * (G * 3);
                #pragma unroll
                for (int step = 0; step < 3; ++step) {
                    const float4 k4   = __ldg(reinterpret_cast<const float4 *>(
                        ct + (size_t) d + (size_t) step * d + (size_t) head * 128) + lane);
                    const float  b    = 1.0f / (1.0f + expf(-__ldg(&bt[step * G + head])));
                    const float * vraw = ct + (size_t) v_off + (size_t) step * dv + (size_t) head * Vh;
                    const float u0 = nc_warp_sum(v0.x * k4.x + v0.y * k4.y + v0.z * k4.z + v0.w * k4.w);
                    const float u1 = nc_warp_sum(v1.x * k4.x + v1.y * k4.y + v1.z * k4.z + v1.w * k4.w);
                    const float d0 = b * (__ldg(&vraw[r0]) - u0);
                    const float d1 = b * (__ldg(&vraw[r1]) - u1);
                    v0.x += d0 * k4.x; v0.y += d0 * k4.y; v0.z += d0 * k4.z; v0.w += d0 * k4.w;
                    v1.x += d1 * k4.x; v1.y += d1 * k4.y; v1.z += d1 * k4.z; v1.w += d1 * k4.w;
                }
                const float4 q4 = __ldg(reinterpret_cast<const float4 *>(ct + (size_t) head * 128) + lane);
                float * ot = o + (size_t) t * dv + (size_t) head * Vh;
                float4 * vw4 = vw_s_dst
                    ? reinterpret_cast<float4 *>(vw_s_dst + (size_t) t * G * Vh * 128 + (size_t) head * Vh * 128)
                    : nullptr;
                const float ov0 = nc_warp_sum(v0.x * q4.x + v0.y * q4.y + v0.z * q4.z + v0.w * q4.w);
                const float ov1 = nc_warp_sum(v1.x * q4.x + v1.y * q4.y + v1.z * q4.z + v1.w * q4.w);
                if (lane == 0) { ot[r0] = ov0; ot[r1] = ov1; }
                if (vw4) { vw4[r0 * 32 + lane] = v0; vw4[r1 * 32 + lane] = v1; }
            }
            Sh4[r0 * 32 + lane] = v0;
            Sh4[r1 * 32 + lane] = v1;
            return;
        }
        for (int t = 0; t < T; ++t) {
            const float * ct = conv + (size_t) t * ch;
            const float   qv = (tid < 128) ? ct[head * 128 + tid] : 0.0f;
            const float   qs = nc_block_sum(qv * qv, red);
            if (tid < 128) { qn[tid] = qv * rsqrtf(qs + 1e-6f) * rsqrtf(128.0f); }
            const float dl  = decay_log[(size_t) t * G + head] + dt_val;
            const float sp  = dl > 20.0f ? dl : log1pf(expf(dl));
            const float g   = a_val * sp;
            const float dec = expf(g > -80.0f ? g : -80.0f);
            v0.x *= dec; v0.y *= dec; v0.z *= dec; v0.w *= dec;
            v1.x *= dec; v1.y *= dec; v1.z *= dec; v1.w *= dec;
            const float * bt = beta_log + (size_t) t * (G * 3);
            for (int step = 0; step < 3; ++step) {
                const float * kraw = ct + (size_t) d + (size_t) step * d + (size_t) head * 128;
                const float   kv   = (tid < 128) ? kraw[tid] : 0.0f;
                const float   ks   = nc_block_sum(kv * kv, red);
                if (tid < 128) { kn[tid] = kv * rsqrtf(ks + 1e-6f); }
                __syncthreads();
                const float4  k4   = reinterpret_cast<const float4 *>(kn)[lane];
                const float   b    = 1.0f / (1.0f + expf(-bt[step * G + head]));
                const float * vraw = ct + (size_t) v_off + (size_t) step * dv + (size_t) head * Vh;
                float u0 = nc_warp_sum(v0.x * k4.x + v0.y * k4.y + v0.z * k4.z + v0.w * k4.w);
                float u1 = nc_warp_sum(v1.x * k4.x + v1.y * k4.y + v1.z * k4.z + v1.w * k4.w);
                const float d0 = b * (vraw[r0] - u0);
                const float d1 = b * (vraw[r1] - u1);
                v0.x += d0 * k4.x; v0.y += d0 * k4.y; v0.z += d0 * k4.z; v0.w += d0 * k4.w;
                v1.x += d1 * k4.x; v1.y += d1 * k4.y; v1.z += d1 * k4.z; v1.w += d1 * k4.w;
                __syncthreads();
            }
            const float4 q4 = reinterpret_cast<const float4 *>(qn)[lane];
            float * ot = o + (size_t) t * dv + (size_t) head * Vh;
            float4 * vw4 = vw_s_dst
                ? reinterpret_cast<float4 *>(vw_s_dst + (size_t) t * G * Vh * 128 + (size_t) head * Vh * 128)
                : nullptr;
            const float ov0 = nc_warp_sum(v0.x * q4.x + v0.y * q4.y + v0.z * q4.z + v0.w * q4.w);
            const float ov1 = nc_warp_sum(v1.x * q4.x + v1.y * q4.y + v1.z * q4.z + v1.w * q4.w);
            if (lane == 0) { ot[r0] = ov0; ot[r1] = ov1; }
            if (vw4) { vw4[r0 * 32 + lane] = v0; vw4[r1 * 32 + lane] = v1; }
            if (t + 1 < T) { __syncthreads(); }
        }
        Sh4[r0 * 32 + lane] = v0;
        Sh4[r1 * 32 + lane] = v1;
        return;
    }

    float4 r[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int rr = r_beg + warp + j * 8;
        if (rr < r_end) { r[j] = Sh4[rr * 32 + lane]; }
    }

    for (int t = 0; t < T; ++t) {
        const float * ct = conv + (size_t) t * ch;
        const float   qv = (tid < 128) ? ct[head * 128 + tid] : 0.0f;
        const float   qs = nc_block_sum(qv * qv, red);
        if (tid < 128) { qn[tid] = qv * rsqrtf(qs + 1e-6f) * rsqrtf(128.0f); }
        const float dl  = decay_log[(size_t) t * G + head] + dt_val;
        const float sp  = dl > 20.0f ? dl : log1pf(expf(dl));
        const float g   = a_val * sp;
        const float dec = expf(g > -80.0f ? g : -80.0f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (r_beg + warp + j * 8 < r_end) {
                r[j].x *= dec; r[j].y *= dec; r[j].z *= dec; r[j].w *= dec;
            }
        }
        const float * bt = beta_log + (size_t) t * (G * 3);
        for (int step = 0; step < 3; ++step) {
            const float * kraw = ct + (size_t) d + (size_t) step * d + (size_t) head * 128;
            const float   kv   = (tid < 128) ? kraw[tid] : 0.0f;
            const float   ks   = nc_block_sum(kv * kv, red);
            if (tid < 128) { kn[tid] = kv * rsqrtf(ks + 1e-6f); }
            __syncthreads();
            const float4  k4   = reinterpret_cast<const float4 *>(kn)[lane];
            const float   b    = 1.0f / (1.0f + expf(-bt[step * G + head]));
            const float * vraw = ct + (size_t) v_off + (size_t) step * dv + (size_t) head * Vh;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int rr = r_beg + warp + j * 8;
                if (rr < r_end) {
                    float u = r[j].x * k4.x + r[j].y * k4.y + r[j].z * k4.z + r[j].w * k4.w;
                    u = nc_warp_sum(u);
                    const float delta = b * (vraw[rr] - u);
                    r[j].x += delta * k4.x;
                    r[j].y += delta * k4.y;
                    r[j].z += delta * k4.z;
                    r[j].w += delta * k4.w;
                }
            }
            __syncthreads();
        }
        const float4 q4 = reinterpret_cast<const float4 *>(qn)[lane];
        float * ot = o + (size_t) t * dv + (size_t) head * Vh;
        float4 * vw4 = vw_s_dst
            ? reinterpret_cast<float4 *>(vw_s_dst + (size_t) t * G * Vh * 128 + (size_t) head * Vh * 128)
            : nullptr;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int rr = r_beg + warp + j * 8;
            if (rr < r_end) {
                float ov = r[j].x * q4.x + r[j].y * q4.y + r[j].z * q4.z + r[j].w * q4.w;
                ov = nc_warp_sum(ov);
                if (lane == 0) { ot[rr] = ov; }
                if (vw4) { vw4[rr * 32 + lane] = r[j]; }
            }
        }
        if (t + 1 < T) { __syncthreads(); }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int rr = r_beg + warp + j * 8;
        if (rr < r_end) { Sh4[rr * 32 + lane] = r[j]; }
    }
#endif
}

// Parallel time-tiled causal conv1d + SiLU for prefill (T > 16, !save_vw): bit-identical to gdp_conv_batch_kernel.
__global__ void gdp_conv_batch_pf_kernel(const float * __restrict__ qkv, const float * __restrict__ conv_w,
                                         float * __restrict__ hist, float * __restrict__ conv_out, int channels,
                                         int T) {
    const int c = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (c >= channels) { return; }
    const int t0 = (int) blockIdx.y * 16;
    if (t0 >= T) { return; }
    const int t1 = (t0 + 16 < T) ? (t0 + 16) : T;
    const float * w = conv_w + (size_t) c * 4u;
    const float   w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float         h0, h1, h2;
    if (t0 == 0) {
        h0 = hist[c];
        h1 = hist[channels + c];
        h2 = hist[2 * channels + c];
    } else {
        h0 = qkv[(size_t) (t0 - 3) * channels + c];
        h1 = qkv[(size_t) (t0 - 2) * channels + c];
        h2 = qkv[(size_t) (t0 - 1) * channels + c];
    }
    for (int t = t0; t < t1; ++t) {
        const float x = qkv[(size_t) t * channels + c];
        const float y = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        conv_out[(size_t) t * channels + c] = y / (1.0f + expf(-y));
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
    if (t0 == 0) {
        hist[c]                = qkv[(size_t) (T - 3) * channels + c];
        hist[channels + c]     = qkv[(size_t) (T - 2) * channels + c];
        hist[2 * channels + c] = qkv[(size_t) (T - 1) * channels + c];
    }
}

// ---------------------------------------------------------------- Chunk-Parallel WY / UT GDP Prefill
// Native Gated Delta Product (R = 3 Householder steps/token, K = 128, Vh <= 64):
//   CT = 16 tokens/chunk -> M = 48 micro-steps/chunk.
//   Only step 0 of each token applies log-decay g_t; steps 1,2 have g = 0; only step 2 reads with q_t.
//   Thus D(p, s) = D_tok(p/3, s/3) (16x16 table) and Wq is rectangular 16x48 (3x smaller than expanded GDN).

static constexpr int    kGdpWyCT          = 16;
static constexpr int    kGdpWyWaveChunks  = 16;      // 256 tokens/wave -> <=26.7 MiB scratch (aliases w.exp_up at C=512 & caps VRAM at C=2048)
static constexpr size_t kGdpWyBlkFloats   = 18240u;  // FP32: Khat(6144)+Qhat(2048)+Wk(6144)+Uv(3072)+Wq(768)+eG(16)+dC(16)+pad
static constexpr size_t kGdpWyTcBlkFloats = 11264u;  // TC:   K16(3072)+Q16(1024)+Wk16(3072)+Uv(3072)+Wq(768)+sc(160)+eG/dC(32)+pad

// Stage 1 (FP32, chunk-parallel, grid = (ceil(T/16), G), block = 256):
// Computes Khat, Qhat, Wq, Wk = TI*diag(beta*eG)*Khat, Uv = TI*diag(beta)*V, eG, dC for each (chunk, head).
__global__ void gdp_wy_mat_fp32_kernel(const float * __restrict__ conv, const float * __restrict__ decay_log,
                                       const float * __restrict__ beta_log, const float * __restrict__ ssm_a,
                                       const float * __restrict__ dt_bias, float * __restrict__ wy_base,
                                       int G, int Vh, int T) {
    __shared__ float sm[5200];  // 20.8 KiB: scratch [0..4800), meta [4800..5200)
    float * sm_gv = sm + 4800;  // 16
    float * sm_bv = sm_gv + 16; // 48
    float * sm_eG = sm_bv + 48; // 16
    float * sm_dC = sm_eG + 16; // 16
    float * sm_D  = sm_dC + 16; // 256 (16x16)
    float * sm_bw = sm_D + 256; // 48

    const int c    = (int) blockIdx.x;
    const int head = (int) blockIdx.y;
    const int t0   = c * kGdpWyCT;
    if (t0 >= T) { return; }
    const int Cc   = (T - t0 < kGdpWyCT) ? (T - t0) : kGdpWyCT;
    const int Mc   = 3 * Cc;
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int d     = G * 128;
    const int dv    = G * Vh;
    const int v_off = d + 3 * d;
    const int ch    = v_off + 3 * dv;
    const bool ch_a16 = ((ch & 3) == 0);

    float * blk    = wy_base + ((size_t) c * (size_t) G + (size_t) head) * kGdpWyBlkFloats;
    float * Khat_g = blk;
    float * Qhat_g = Khat_g + 48 * 128;
    float * Wk_g   = Qhat_g + 16 * 128;
    float * Uv_g   = Wk_g + 48 * 128;
    float * Wq_g   = Uv_g + 48 * 64;
    float * eG_g   = Wq_g + 16 * 48;
    float * dC_g   = eG_g + 16;

    // Phase 0: Normalize 48 K rows and 16 Q rows into Khat_g / Qhat_g (8 warps, 8 rows/warp, 1 warp/row)
    const float inv_sqrt_k = rsqrtf(128.0f);
    for (int r_idx = warp; r_idx < 64; r_idx += 8) {
        if (r_idx < 48) {
            const int tau  = r_idx / 3;
            const int step = r_idx - tau * 3;
            float4 kv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (tau < Cc) {
                const float * kraw = conv + (size_t) (t0 + tau) * ch + (size_t) d + (size_t) step * d + head * 128;
                if (ch_a16) {
                    kv = reinterpret_cast<const float4 *>(kraw)[lane];
                } else {
                    kv.x = kraw[lane * 4 + 0]; kv.y = kraw[lane * 4 + 1];
                    kv.z = kraw[lane * 4 + 2]; kv.w = kraw[lane * 4 + 3];
                }
                const float ks  = nc_warp_sum(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
                const float inv = rsqrtf(ks + 1e-6f);
                kv.x *= inv; kv.y *= inv; kv.z *= inv; kv.w *= inv;
            }
            reinterpret_cast<float4 *>(Khat_g + (size_t) r_idx * 128)[lane] = kv;
        } else {
            const int tau = r_idx - 48;
            float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (tau < Cc) {
                const float * qraw = conv + (size_t) (t0 + tau) * ch + head * 128;
                if (ch_a16) {
                    qv = reinterpret_cast<const float4 *>(qraw)[lane];
                } else {
                    qv.x = qraw[lane * 4 + 0]; qv.y = qraw[lane * 4 + 1];
                    qv.z = qraw[lane * 4 + 2]; qv.w = qraw[lane * 4 + 3];
                }
                const float qs  = nc_warp_sum(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
                const float inv = rsqrtf(qs + 1e-6f) * inv_sqrt_k;
                qv.x *= inv; qv.y *= inv; qv.z *= inv; qv.w *= inv;
            }
            reinterpret_cast<float4 *>(Qhat_g + (size_t) tau * 128)[lane] = qv;
        }
    }
    if (tid < 16) {
        if (tid < Cc) {
            const float dl = decay_log[(size_t) (t0 + tid) * G + head] + dt_bias[head];
            const float sp = dl > 20.0f ? dl : log1pf(expf(dl));
            const float g  = ssm_a[head] * sp;
            sm_gv[tid]     = g > -80.0f ? g : -80.0f;
        } else {
            sm_gv[tid] = 0.0f;
        }
    }
    if (tid < 48) {
        const int tau  = tid / 3;
        const int step = tid - tau * 3;
        if (tau < Cc) {
            const float bl = beta_log[(size_t) (t0 + tau) * (G * 3) + step * G + head];
            sm_bv[tid] = 1.0f / (1.0f + expf(-bl));
        } else {
            sm_bv[tid] = 0.0f;
        }
    }
    __syncthreads();

    // Backward segment decay table D_tok[16][16], eG[16], dC[16]
    if (tid < 16) {
        const int tau = tid;
        for (int sig = 0; sig < 16; ++sig) { sm_D[tau * 16 + sig] = 0.0f; }
        if (tau < Cc) {
            sm_D[tau * 16 + tau] = 1.0f;
            float sr = 0.0f;
            for (int sig = tau - 1; sig >= 0; --sig) {
                sr += sm_gv[sig + 1];
                sm_D[tau * 16 + sig] = expf(sr);
            }
            const float eg = expf(sr + sm_gv[0]);
            sm_eG[tau] = eg;
            eG_g[tau]  = eg;
            if (tau == Cc - 1) {
                for (int sig = 0; sig < 16; ++sig) {
                    dC_g[sig] = (sig < Cc) ? sm_D[tau * 16 + sig] : 0.0f;
                }
            }
        } else {
            sm_eG[tau] = 0.0f;
            eG_g[tau]  = 0.0f;
        }
    }
    __syncthreads();
    if (tid < 48) { sm_bw[tid] = sm_bv[tid] * sm_eG[tid / 3]; }
    __syncthreads();

    // Phase 1: [Khat; Qhat] * Khat^T (64 x 48, K = 128 in 4 slabs of 32)
    float * sm_slab = sm; // 64 * 33 = 2112 floats
    const int ty = tid >> 4; // 0..15
    const int tx = tid & 15; // 0..15
    float acc[4][3];
    #pragma unroll
    for (int rm = 0; rm < 4; ++rm) {
        #pragma unroll
        for (int cm = 0; cm < 3; ++cm) { acc[rm][cm] = 0.0f; }
    }
    for (int k0 = 0; k0 < 128; k0 += 32) {
        for (int e = tid; e < 512; e += 256) {
            const int r  = e >> 3;
            const int c4 = e & 7;
            const float * src = (r < 48) ? (Khat_g + (size_t) r * 128 + k0 + c4 * 4)
                                         : (Qhat_g + (size_t) (r - 48) * 128 + k0 + c4 * 4);
            const float4 v = *reinterpret_cast<const float4 *>(src);
            float * dst = sm_slab + r * 33 + c4 * 4;
            dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
        }
        __syncthreads();
        #pragma unroll 8
        for (int k = 0; k < 32; ++k) {
            const float a0 = sm_slab[(ty +  0) * 33 + k];
            const float a1 = sm_slab[(ty + 16) * 33 + k];
            const float a2 = sm_slab[(ty + 32) * 33 + k];
            const float a3 = sm_slab[(ty + 48) * 33 + k];
            const float b0 = sm_slab[(tx +  0) * 33 + k];
            const float b1 = sm_slab[(tx + 16) * 33 + k];
            const float b2 = sm_slab[(tx + 32) * 33 + k];
            acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2;
            acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2;
            acc[2][0] += a2 * b0; acc[2][1] += a2 * b1; acc[2][2] += a2 * b2;
            acc[3][0] += a3 * b0; acc[3][1] += a3 * b1; acc[3][2] += a3 * b2;
        }
        __syncthreads();
    }

    // Write strictly-lower A into sm_Amat[48][49] and causal Wq into Wq_g[16][48]
    float * sm_Amat = sm;        // 48 * 49 = 2352
    float * sm_TI   = sm + 2352; // 48 * 49 = 2352 (total 4704 <= 4800)
    #pragma unroll
    for (int rm = 0; rm < 3; ++rm) {
        const int r = ty + rm * 16;
        const int tr = r / 3;
        const float br = sm_bv[r];
        #pragma unroll
        for (int cm = 0; cm < 3; ++cm) {
            const int col = tx + cm * 16;
            sm_Amat[r * 49 + col] = (col < r && r < Mc) ? (br * sm_D[tr * 16 + (col / 3)] * acc[rm][cm]) : 0.0f;
        }
    }
    #pragma unroll
    for (int cm = 0; cm < 3; ++cm) {
        const int col = tx + cm * 16;
        Wq_g[ty * 48 + col] = (ty < Cc && col <= 3 * ty + 2) ? (sm_D[ty * 16 + (col / 3)] * acc[3][cm]) : 0.0f;
    }
    __syncthreads();

    // Phase 2: TI = (I + A)^-1 (unit lower triangular, 48 threads forward substitution)
    if (tid < 48) {
        const int col = tid;
        for (int r = 0; r < col; ++r) { sm_TI[r * 49 + col] = 0.0f; }
        sm_TI[col * 49 + col] = (col < Mc) ? 1.0f : 0.0f;
        for (int r = col + 1; r < 48; ++r) {
            if (r < Mc) {
                float s_ = 0.0f;
                const float * arow = sm_Amat + r * 49;
                for (int s = col; s < r; ++s) { s_ += arow[s] * sm_TI[s * 49 + col]; }
                sm_TI[r * 49 + col] = -s_;
            } else {
                sm_TI[r * 49 + col] = 0.0f;
            }
        }
    }
    __syncthreads();

    // Phase 3a: Wk = (TI * diag(bw)) * Khat (48 x 128 in 4 slabs of 32 cols)
    float * sm_B = sm; // 48 * 33 = 1584 floats (does not touch sm_TI at sm + 2352)
    for (int j0 = 0; j0 < 128; j0 += 32) {
        for (int e = tid; e < 384; e += 256) {
            const int s  = e >> 3;
            const int c4 = e & 7;
            const float4 kv = *reinterpret_cast<const float4 *>(Khat_g + (size_t) s * 128 + j0 + c4 * 4);
            const float bws = sm_bw[s];
            float * dst = sm_B + s * 33 + c4 * 4;
            dst[0] = kv.x * bws; dst[1] = kv.y * bws; dst[2] = kv.z * bws; dst[3] = kv.w * bws;
        }
        __syncthreads();
        float w00 = 0.0f, w01 = 0.0f, w10 = 0.0f, w11 = 0.0f, w20 = 0.0f, w21 = 0.0f;
        const int s_lim = (ty + 33 < Mc) ? (ty + 33) : Mc;
        #pragma unroll 8
        for (int s = 0; s < s_lim; ++s) {
            const float t0v = sm_TI[(ty +  0) * 49 + s];
            const float t1v = sm_TI[(ty + 16) * 49 + s];
            const float t2v = sm_TI[(ty + 32) * 49 + s];
            const float b0  = sm_B[s * 33 + tx];
            const float b1  = sm_B[s * 33 + tx + 16];
            w00 += t0v * b0; w01 += t0v * b1;
            w10 += t1v * b0; w11 += t1v * b1;
            w20 += t2v * b0; w21 += t2v * b1;
        }
        Wk_g[(size_t) (ty +  0) * 128 + j0 + tx]      = w00;
        Wk_g[(size_t) (ty +  0) * 128 + j0 + tx + 16] = w01;
        Wk_g[(size_t) (ty + 16) * 128 + j0 + tx]      = w10;
        Wk_g[(size_t) (ty + 16) * 128 + j0 + tx + 16] = w11;
        Wk_g[(size_t) (ty + 32) * 128 + j0 + tx]      = w20;
        Wk_g[(size_t) (ty + 32) * 128 + j0 + tx + 16] = w21;
        __syncthreads();
    }

    // Phase 3b: Uv = (TI * diag(bv)) * V (48 x Vh in slabs of 32 cols)
    for (int j0 = 0; j0 < Vh; j0 += 32) {
        for (int e = tid; e < 48 * 32; e += 256) {
            const int s    = e >> 5;
            const int j    = e & 31;
            const int tau  = s / 3;
            const int step = s - tau * 3;
            const int gj   = j0 + j;
            sm_B[s * 33 + j] = (tau < Cc && gj < Vh)
                ? (conv[(size_t) (t0 + tau) * ch + (size_t) v_off + (size_t) step * dv + head * Vh + gj] * sm_bv[s])
                : 0.0f;
        }
        __syncthreads();
        float u00 = 0.0f, u01 = 0.0f, u10 = 0.0f, u11 = 0.0f, u20 = 0.0f, u21 = 0.0f;
        const int s_lim = (ty + 33 < Mc) ? (ty + 33) : Mc;
        #pragma unroll 8
        for (int s = 0; s < s_lim; ++s) {
            const float t0v = sm_TI[(ty +  0) * 49 + s];
            const float t1v = sm_TI[(ty + 16) * 49 + s];
            const float t2v = sm_TI[(ty + 32) * 49 + s];
            const float b0  = sm_B[s * 33 + tx];
            const float b1  = sm_B[s * 33 + tx + 16];
            u00 += t0v * b0; u01 += t0v * b1;
            u10 += t1v * b0; u11 += t1v * b1;
            u20 += t2v * b0; u21 += t2v * b1;
        }
        const int gj0 = j0 + tx;
        const int gj1 = j0 + tx + 16;
        if (gj0 < Vh) {
            Uv_g[(size_t) (ty +  0) * Vh + gj0] = u00;
            Uv_g[(size_t) (ty + 16) * Vh + gj0] = u10;
            Uv_g[(size_t) (ty + 32) * Vh + gj0] = u20;
        }
        if (gj1 < Vh) {
            Uv_g[(size_t) (ty +  0) * Vh + gj1] = u01;
            Uv_g[(size_t) (ty + 16) * Vh + gj1] = u11;
            Uv_g[(size_t) (ty + 32) * Vh + gj1] = u21;
        }
        __syncthreads();
    }
}

// Stage 2 (FP32, chunk-sequential state recurrence, grid = (G, ceil(Vh/16)), block = 256):
// Maintains S_tile[16][128] in shared memory across all chunks, updates S and writes o_all.
__global__ void gdp_wy_state_fp32_kernel(const float * __restrict__ wy_base, float * __restrict__ S,
                                         float * __restrict__ o_all, int G, int Vh, int T) {
    __shared__ float sm_S[16 * 129];  // 2064
    __shared__ float sm_B[64 * 33];   // 2112
    __shared__ float sm_U[48 * 17];   // 816
    __shared__ float sm_Wq[16 * 49];  // 784
    __shared__ float sm_eG[16];
    __shared__ float sm_dC[16];

    const int head = (int) blockIdx.x;
    const int v0   = (int) blockIdx.y * 16;
    const int tid  = (int) threadIdx.x;
    const int ty   = tid >> 4; // 0..15
    const int tx   = tid & 15; // 0..15
    const int dv   = G * Vh;
    const int nch  = (T + kGdpWyCT - 1) / kGdpWyCT;

    float * Sh = S + (size_t) head * Vh * 128;
    for (int e = tid; e < 16 * 128; e += 256) {
        const int lv = e >> 7;
        const int k  = e & 127;
        const int gv = v0 + lv;
        sm_S[lv * 129 + k] = (gv < Vh) ? Sh[(size_t) gv * 128 + k] : 0.0f;
    }
    __syncthreads();

    for (int c = 0; c < nch; ++c) {
        const int t0 = c * kGdpWyCT;
        const int Cc = (T - t0 < kGdpWyCT) ? (T - t0) : kGdpWyCT;
        const int Mc = 3 * Cc;

        const float * blk    = wy_base + ((size_t) c * (size_t) G + (size_t) head) * kGdpWyBlkFloats;
        const float * Khat_g = blk;
        const float * Qhat_g = Khat_g + 48 * 128;
        const float * Wk_g   = Qhat_g + 16 * 128;
        const float * Uv_g   = Wk_g + 48 * 128;
        const float * Wq_g   = Uv_g + 48 * 64;
        const float * eG_g   = Wq_g + 16 * 48;
        const float * dC_g   = eG_g + 16;

        // Step 2a: [Wk; Qhat] * S^T (64 x 16, K = 128 in 4 slabs of 32)
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (int k0 = 0; k0 < 128; k0 += 32) {
            for (int e = tid; e < 512; e += 256) {
                const int r  = e >> 3;
                const int c4 = e & 7;
                const float * src = (r < 48) ? (Wk_g + (size_t) r * 128 + k0 + c4 * 4)
                                             : (Qhat_g + (size_t) (r - 48) * 128 + k0 + c4 * 4);
                const float4 v = *reinterpret_cast<const float4 *>(src);
                float * dst = sm_B + r * 33 + c4 * 4;
                dst[0] = v.x; dst[1] = v.y; dst[2] = v.z; dst[3] = v.w;
            }
            __syncthreads();
            const float * srow = sm_S + tx * 129 + k0;
            #pragma unroll 8
            for (int k = 0; k < 32; ++k) {
                const float sv = srow[k];
                acc0 += sm_B[(ty +  0) * 33 + k] * sv;
                acc1 += sm_B[(ty + 16) * 33 + k] * sv;
                acc2 += sm_B[(ty + 32) * 33 + k] * sv;
                acc3 += sm_B[(ty + 48) * 33 + k] * sv;
            }
            __syncthreads();
        }

        const int gv_tx = v0 + tx;
        sm_U[(ty +  0) * 17 + tx] = (ty +  0 < Mc && gv_tx < Vh) ? (Uv_g[(size_t) (ty +  0) * Vh + gv_tx] - acc0) : 0.0f;
        sm_U[(ty + 16) * 17 + tx] = (ty + 16 < Mc && gv_tx < Vh) ? (Uv_g[(size_t) (ty + 16) * Vh + gv_tx] - acc1) : 0.0f;
        sm_U[(ty + 32) * 17 + tx] = (ty + 32 < Mc && gv_tx < Vh) ? (Uv_g[(size_t) (ty + 32) * Vh + gv_tx] - acc2) : 0.0f;

        // Step 2b: Load Wq, eG, dC and compute O = eG * Yq + Wq * U
        for (int e = tid; e < 16 * 48; e += 256) {
            const int r = e / 48;
            const int col = e - r * 48;
            sm_Wq[r * 49 + col] = Wq_g[e];
        }
        if (tid < 16) {
            sm_eG[tid] = eG_g[tid];
            sm_dC[tid] = dC_g[tid];
        }
        __syncthreads();

        if (ty < Cc && gv_tx < Vh) {
            const float * wrow = sm_Wq + ty * 49;
            const int lim = 3 * ty + 3;
            float wu = 0.0f;
            for (int s = 0; s < lim; ++s) { wu += wrow[s] * sm_U[s * 17 + tx]; }
            o_all[(size_t) (t0 + ty) * dv + head * Vh + gv_tx] = sm_eG[ty] * acc3 + wu;
        }
        __syncthreads();

        // Step 2c: S = eG[Cc-1] * S + (U^T * diag(dC)) * Khat
        sm_U[(ty +  0) * 17 + tx] = (ty +  0 < Mc) ? (sm_U[(ty +  0) * 17 + tx] * sm_dC[(ty +  0) / 3]) : 0.0f;
        sm_U[(ty + 16) * 17 + tx] = (ty + 16 < Mc) ? (sm_U[(ty + 16) * 17 + tx] * sm_dC[(ty + 16) / 3]) : 0.0f;
        sm_U[(ty + 32) * 17 + tx] = (ty + 32 < Mc) ? (sm_U[(ty + 32) * 17 + tx] * sm_dC[(ty + 32) / 3]) : 0.0f;
        __syncthreads();

        const float egl = sm_eG[Cc - 1];
        for (int k0 = 0; k0 < 128; k0 += 32) {
            for (int e = tid; e < 384; e += 256) {
                const int s  = e >> 3;
                const int c4 = e & 7;
                const float4 kv = *reinterpret_cast<const float4 *>(Khat_g + (size_t) s * 128 + k0 + c4 * 4);
                float * dst = sm_B + s * 33 + c4 * 4;
                dst[0] = kv.x; dst[1] = kv.y; dst[2] = kv.z; dst[3] = kv.w;
            }
            __syncthreads();
            float u0 = 0.0f, u1 = 0.0f;
            #pragma unroll 8
            for (int s = 0; s < Mc; ++s) {
                const float us = sm_U[s * 17 + ty];
                u0 += us * sm_B[s * 33 + tx];
                u1 += us * sm_B[s * 33 + tx + 16];
            }
            sm_S[ty * 129 + k0 + tx]      = sm_S[ty * 129 + k0 + tx]      * egl + u0;
            sm_S[ty * 129 + k0 + tx + 16] = sm_S[ty * 129 + k0 + tx + 16] * egl + u1;
            __syncthreads();
        }
    }

    for (int e = tid; e < 16 * 128; e += 256) {
        const int lv = e >> 7;
        const int k  = e & 127;
        const int gv = v0 + lv;
        if (gv < Vh) { Sh[(size_t) gv * 128 + k] = sm_S[lv * 129 + k]; }
    }
}

#if !defined(MAYA_USE_SYCL)
// Scaled-FP16 Tensor-Core WY GDP helpers & kernels (CUDA Volta sm_70+ wmma & HIP RDNA3/3.5/4 nc_hip_wmma_f16)
__device__ __forceinline__ float nc_pow2_scale_from_amax(float amax, float & inv_out) {
    if (amax <= 0.0f) { inv_out = 1.0f; return 1.0f; }
    uint32_t u = __float_as_uint(amax);
    int e = (int) ((u >> 23) & 0xffu) - 127;
    if (e < -120) { e = -120; }
    if (e > 120)  { e = 120; }
    inv_out = __uint_as_float((uint32_t) (127 - e) << 23);
    return __uint_as_float((uint32_t) (127 + e) << 23);
}

#if defined(MAYA_USE_HIP)
using nc_tc_half_t = _Float16;
__device__ __forceinline__ nc_tc_half_t nc_f2h(float x) { return (_Float16) x; }
__device__ __forceinline__ void nc_wmma_16x16_abt(const nc_tc_half_t * A, int ldA,
                                                  const nc_tc_half_t * B, int ldB,
                                                  int K, float * dst_c16, int lane) {
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    nc_hip_f8v fc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int kk = 0; kk < K; kk += 16) {
        nc_hip_h16v av, bv;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            av[i] = A[l16 * ldA + kk + i];
            bv[i] = B[l16 * ldB + kk + i];
        }
        fc = nc_hip_wmma_f16(av, bv, fc);
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst_c16[nc_hip_wmma_row(i, hi) * 16 + l16] = fc[i];
    }
    __syncwarp();
}
#else
using nc_tc_half_t = __half;
__device__ __forceinline__ nc_tc_half_t nc_f2h(float x) { return __float2half_rn(x); }
__device__ __forceinline__ void nc_wmma_16x16_abt(const nc_tc_half_t * A, int ldA,
                                                  const nc_tc_half_t * B, int ldB,
                                                  int K, float * dst_c16, int lane) {
    (void) lane;
    using namespace nvcuda;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float>                fc;
    wmma::fill_fragment(fc, 0.0f);
    for (int kk = 0; kk < K; kk += 16) {
        wmma::load_matrix_sync(fa, A + kk, ldA);
        wmma::load_matrix_sync(fb, B + kk, ldB);
        wmma::mma_sync(fc, fa, fb, fc);
    }
    wmma::store_matrix_sync(dst_c16, fc, 16, wmma::mem_row_major);
    __syncwarp();
}
#endif

// Stage 1 (Tensor-Core scaled FP16, grid = (ceil(T/16), G), block = 256):
__global__ void gdp_wy_mat_tc_kernel(const float * __restrict__ conv, const float * __restrict__ decay_log,
                                     const float * __restrict__ beta_log, const float * __restrict__ ssm_a,
                                     const float * __restrict__ dt_bias, float * __restrict__ wy_base,
                                     int G, int Vh, int T) {
    __shared__ nc_tc_half_t sm_H[64 * 136]; // 17408 B
    __shared__ float        sm_A[48 * 49];  // 9408 B
    __shared__ float        sm_C[8 * 256];  // 8192 B
    __shared__ float        sm_gv[16];
    __shared__ float        sm_bv[48];
    __shared__ float        sm_scK[48];
    __shared__ float        sm_scQ[16];
    __shared__ float        sm_scTw[48];
    __shared__ float        sm_eG[16];
    __shared__ float        sm_D[16 * 16];
    __shared__ float        sm_rmax[48 * 4];

    const int c    = (int) blockIdx.x;
    const int head = (int) blockIdx.y;
    const int t0   = c * kGdpWyCT;
    if (t0 >= T) { return; }
    const int Cc   = (T - t0 < kGdpWyCT) ? (T - t0) : kGdpWyCT;
    const int Mc   = 3 * Cc;
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int d     = G * 128;
    const int dv    = G * Vh;
    const int v_off = d + 3 * d;
    const int ch    = v_off + 3 * dv;
    const bool ch_a16 = ((ch & 3) == 0);

    float * blk    = wy_base + ((size_t) c * (size_t) G + (size_t) head) * kGdpWyTcBlkFloats;
    nc_tc_half_t * K16_g  = reinterpret_cast<nc_tc_half_t *>(blk);             // 48*128 halfs = 3072 floats
    nc_tc_half_t * Q16_g  = reinterpret_cast<nc_tc_half_t *>(blk + 3072);      // 16*128 halfs = 1024 floats
    nc_tc_half_t * Wk16_g = reinterpret_cast<nc_tc_half_t *>(blk + 4096);      // 48*128 halfs = 3072 floats
    float * Uv_g   = blk + 7168;                                               // 48*64 floats = 3072 floats
    float * Wq_g   = blk + 10240;                                              // 16*48 floats = 768 floats
    float * scK_g  = blk + 11008;                                              // 48
    float * scQ_g  = blk + 11056;                                              // 16
    float * scWk_g = blk + 11072;                                              // 2*48 = 96
    float * eG_g   = blk + 11168;                                              // 16
    float * dC_g   = blk + 11184;                                              // 16

    // Phase 0: Normalize & power-of-2 scaled FP16 quantize 48 K rows + 16 Q rows into sm_H and global K16/Q16
    const float inv_sqrt_k = rsqrtf(128.0f);
    for (int r_idx = warp; r_idx < 64; r_idx += 8) {
        const bool is_k = (r_idx < 48);
        const int  tau  = is_k ? (r_idx / 3) : (r_idx - 48);
        const int  step = is_k ? (r_idx - tau * 3) : 0;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float sc = 1.0f;
        if (tau < Cc) {
            const float * raw = is_k
                ? (conv + (size_t) (t0 + tau) * ch + (size_t) d + (size_t) step * d + head * 128)
                : (conv + (size_t) (t0 + tau) * ch + head * 128);
            if (ch_a16) {
                v = reinterpret_cast<const float4 *>(raw)[lane];
            } else {
                v.x = raw[lane * 4 + 0]; v.y = raw[lane * 4 + 1];
                v.z = raw[lane * 4 + 2]; v.w = raw[lane * 4 + 3];
            }
            const float ss  = nc_warp_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
            const float inv = rsqrtf(ss + 1e-6f) * (is_k ? 1.0f : inv_sqrt_k);
            v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            amax = nc_warp_max(amax);
            float qinv = 1.0f;
            sc = nc_pow2_scale_from_amax(amax, qinv);
            v.x *= qinv; v.y *= qinv; v.z *= qinv; v.w *= qinv;
        }
        nc_tc_half_t h0 = nc_f2h(v.x), h1 = nc_f2h(v.y), h2 = nc_f2h(v.z), h3 = nc_f2h(v.w);
        nc_tc_half_t * sm_row = sm_H + r_idx * 136 + lane * 4;
        sm_row[0] = h0; sm_row[1] = h1; sm_row[2] = h2; sm_row[3] = h3;
        nc_tc_half_t * g_row = is_k ? (K16_g + (size_t) r_idx * 128 + lane * 4)
                                    : (Q16_g + (size_t) tau * 128 + lane * 4);
        g_row[0] = h0; g_row[1] = h1; g_row[2] = h2; g_row[3] = h3;
        if (lane == 0) {
            if (is_k) { sm_scK[r_idx] = sc; scK_g[r_idx] = sc; }
            else      { sm_scQ[tau]   = sc; scQ_g[tau]   = sc; }
        }
    }
    if (tid < 16) {
        if (tid < Cc) {
            const float dl = decay_log[(size_t) (t0 + tid) * G + head] + dt_bias[head];
            const float sp = dl > 20.0f ? dl : log1pf(expf(dl));
            const float g  = ssm_a[head] * sp;
            sm_gv[tid]     = g > -80.0f ? g : -80.0f;
        } else {
            sm_gv[tid] = 0.0f;
        }
    }
    if (tid < 48) {
        const int tau  = tid / 3;
        const int step = tid - tau * 3;
        if (tau < Cc) {
            const float bl = beta_log[(size_t) (t0 + tau) * (G * 3) + step * G + head];
            sm_bv[tid] = 1.0f / (1.0f + expf(-bl));
        } else {
            sm_bv[tid] = 0.0f;
        }
    }
    __syncthreads();

    if (tid < 16) {
        const int tau = tid;
        for (int sig = 0; sig < 16; ++sig) { sm_D[tau * 16 + sig] = 0.0f; }
        if (tau < Cc) {
            sm_D[tau * 16 + tau] = 1.0f;
            float sr = 0.0f;
            for (int sig = tau - 1; sig >= 0; --sig) {
                sr += sm_gv[sig + 1];
                sm_D[tau * 16 + sig] = expf(sr);
            }
            const float eg = expf(sr + sm_gv[0]);
            sm_eG[tau] = eg;
            eG_g[tau]  = eg;
            if (tau == Cc - 1) {
                for (int sig = 0; sig < 16; ++sig) {
                    dC_g[sig] = (sig < Cc) ? sm_D[tau * 16 + sig] : 0.0f;
                }
            }
        } else {
            sm_eG[tau] = 0.0f;
            eG_g[tau]  = 0.0f;
        }
    }
    __syncthreads();

    // Phase 1: [K16; Q16] * K16^T (64 x 48 x 128) = 4 x 3 tiles of 16x16
    // 8 warps: w_m = warp >> 1 (0..3), w_n = warp & 1 (0..1); w_n==0 does N-tiles 0,1; w_n==1 does N-tile 2
    {
        const int w_m = warp >> 1;
        const int w_n = warp & 1;
        float * my_c  = sm_C + warp * 256;
        const int n_cnt = (w_n == 0) ? 2 : 1;
        for (int ni = 0; ni < n_cnt; ++ni) {
            const int nt = (w_n == 0) ? ni : 2;
            nc_wmma_16x16_abt(sm_H + w_m * 16 * 136, 136, sm_H + nt * 16 * 136, 136, 128, my_c, lane);
            for (int e = lane; e < 256; e += 32) {
                const int lr  = e >> 4;
                const int lc  = e & 15;
                const int col = nt * 16 + lc;
                if (w_m < 3) {
                    const int r = w_m * 16 + lr;
                    sm_A[r * 49 + col] = (col < r && r < Mc)
                        ? (sm_bv[r] * sm_D[(r / 3) * 16 + (col / 3)] * my_c[e] * sm_scK[r] * sm_scK[col])
                        : 0.0f;
                } else {
                    const int tau = lr;
                    Wq_g[tau * 48 + col] = (tau < Cc && col <= 3 * tau + 2)
                        ? (sm_D[tau * 16 + (col / 3)] * my_c[e] * sm_scQ[tau] * sm_scK[col])
                        : 0.0f;
                }
            }
        }
    }
    __syncthreads();

    // Phase 2: TI = (I + A)^-1 in FP32 (using sm_H as temp sm_TI, then copy into sm_A)
    float * sm_TI = reinterpret_cast<float *>(sm_H);
    if (tid < 48) {
        const int col = tid;
        for (int r = 0; r < col; ++r) { sm_TI[r * 49 + col] = 0.0f; }
        sm_TI[col * 49 + col] = (col < Mc) ? 1.0f : 0.0f;
        for (int r = col + 1; r < 48; ++r) {
            if (r < Mc) {
                float s_ = 0.0f;
                const float * arow = sm_A + r * 49;
                for (int s = col; s < r; ++s) { s_ += arow[s] * sm_TI[s * 49 + col]; }
                sm_TI[r * 49 + col] = -s_;
            } else {
                sm_TI[r * 49 + col] = 0.0f;
            }
        }
    }
    __syncthreads();
    for (int e = tid; e < 48 * 49; e += 256) { sm_A[e] = sm_TI[e]; }
    __syncthreads();

    // Phase 3a: Wk16 = (TI * diag(bv * eG * scK)) * K16 via WMMA (48 x 128 in 2 slabs of 64 cols)
    // Quantize Tw[48][48] into sm_Tw16[48][56] inside sm_H[0..2688)
    nc_tc_half_t * sm_Tw16 = sm_H;        // 48 * 56 = 2688 halfs
    nc_tc_half_t * sm_K16T = sm_H + 2688; // 64 * 56 = 3584 halfs (total 6272 <= 8704)
    for (int r = warp; r < 48; r += 8) {
        float v0 = 0.0f, v1 = 0.0f;
        if (r < Mc) {
            if (lane < Mc && lane <= r) {
                v0 = sm_A[r * 49 + lane] * sm_bv[lane] * sm_eG[lane / 3] * sm_scK[lane];
            }
            if (lane + 32 < Mc && lane + 32 <= r) {
                v1 = sm_A[r * 49 + lane + 32] * sm_bv[lane + 32] * sm_eG[(lane + 32) / 3] * sm_scK[lane + 32];
            }
        }
        float amax = nc_warp_max(fmaxf(fabsf(v0), fabsf(v1)));
        float qinv = 1.0f;
        const float sc = nc_pow2_scale_from_amax(amax, qinv);
        sm_Tw16[r * 56 + lane] = nc_f2h(v0 * qinv);
        if (lane < 16) { sm_Tw16[r * 56 + 32 + lane] = nc_f2h(v1 * qinv); }
        if (lane == 0) { sm_scTw[r] = sc; }
    }
    __syncthreads();

    for (int slab = 0; slab < 2; ++slab) {
        const int j0 = slab * 64;
        // Load K16_g[0..47][j0..j0+63] transposed into sm_K16T[64][56]
        for (int e = tid; e < 48 * 64; e += 256) {
            const int s = e >> 6;
            const int j = e & 63;
            sm_K16T[j * 56 + s] = K16_g[(size_t) s * 128 + j0 + j];
        }
        __syncthreads();

        // 3 M-bands x 4 N-tiles: pass 0 does M-bands 0,1 (8 warps); pass 1 does M-band 2 (warps 0..3)
        for (int pass = 0; pass < 2; ++pass) {
            const int w_m  = (pass == 0) ? (warp >> 2) : 2;
            const int w_n  = warp & 3;
            const bool act = (pass == 0) || (warp < 4);
            float * my_c   = sm_C + warp * 256;
            if (act) {
                nc_wmma_16x16_abt(sm_Tw16 + w_m * 16 * 56, 56, sm_K16T + w_n * 16 * 56, 56, 48, my_c, lane);
                // Compute row max per 16-col tile into sm_rmax[r * 4 + w_n]
                const int lr0 = lane & 15;
                const int half_w = lane >> 4; // 0: cols 0..7, 1: cols 8..15
                const int r = w_m * 16 + lr0;
                float lm = 0.0f;
                const float sct = sm_scTw[r];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float val = my_c[lr0 * 16 + half_w * 8 + k] * sct;
                    my_c[lr0 * 16 + half_w * 8 + k] = val;
                    lm = fmaxf(lm, fabsf(val));
                }
                const float partner = __shfl_xor_sync(0xffffffffu, lm, 16);
                if (half_w == 0) { sm_rmax[r * 4 + w_n] = fmaxf(lm, partner); }
            }
            __syncthreads();
            if (act) {
                for (int e = lane; e < 256; e += 32) {
                    const int lr  = e >> 4;
                    const int lc  = e & 15;
                    const int r   = w_m * 16 + lr;
                    const float amax = fmaxf(fmaxf(sm_rmax[r * 4 + 0], sm_rmax[r * 4 + 1]),
                                             fmaxf(sm_rmax[r * 4 + 2], sm_rmax[r * 4 + 3]));
                    float qinv = 1.0f;
                    const float sc = nc_pow2_scale_from_amax(amax, qinv);
                    Wk16_g[(size_t) r * 128 + j0 + w_n * 16 + lc] = nc_f2h(my_c[e] * qinv);
                    if (w_n == 0 && lc == 0) { scWk_g[slab * 48 + r] = sc; }
                }
            }
            __syncthreads();
        }
    }

    // Phase 3b: Uv = (TI * diag(bv)) * V in exact FP32 (using sm_H as float sm_V[48][65])
    float * sm_V = reinterpret_cast<float *>(sm_H); // 48 * 65 = 3120 floats = 12480 B <= 17408 B
    for (int e = tid; e < 48 * 64; e += 256) {
        const int s    = e >> 6;
        const int j    = e & 63;
        const int tau  = s / 3;
        const int step = s - tau * 3;
        sm_V[s * 65 + j] = (tau < Cc && j < Vh)
            ? (conv[(size_t) (t0 + tau) * ch + (size_t) v_off + (size_t) step * dv + head * Vh + j] * sm_bv[s])
            : 0.0f;
    }
    __syncthreads();
    {
        const int ty = tid >> 4; // 0..15
        const int tx = tid & 15; // 0..15
        for (int j0 = 0; j0 < Vh; j0 += 32) {
            float u00 = 0.0f, u01 = 0.0f, u10 = 0.0f, u11 = 0.0f, u20 = 0.0f, u21 = 0.0f;
            for (int s = 0; s < Mc; ++s) {
                const float t0v = sm_A[(ty +  0) * 49 + s];
                const float t1v = sm_A[(ty + 16) * 49 + s];
                const float t2v = sm_A[(ty + 32) * 49 + s];
                const float b0  = sm_V[s * 65 + j0 + tx];
                const float b1  = sm_V[s * 65 + j0 + tx + 16];
                u00 += t0v * b0; u01 += t0v * b1;
                u10 += t1v * b0; u11 += t1v * b1;
                u20 += t2v * b0; u21 += t2v * b1;
            }
            const int gj0 = j0 + tx;
            const int gj1 = j0 + tx + 16;
            if (gj0 < Vh) {
                Uv_g[(size_t) (ty +  0) * Vh + gj0] = u00;
                Uv_g[(size_t) (ty + 16) * Vh + gj0] = u10;
                Uv_g[(size_t) (ty + 32) * Vh + gj0] = u20;
            }
            if (gj1 < Vh) {
                Uv_g[(size_t) (ty +  0) * Vh + gj1] = u01;
                Uv_g[(size_t) (ty + 16) * Vh + gj1] = u11;
                Uv_g[(size_t) (ty + 32) * Vh + gj1] = u21;
            }
        }
    }
}

// Stage 2 (Tensor-Core scaled FP16, grid = (G, ceil(Vh/16)), block = 256):
__global__ void gdp_wy_state_tc_kernel(const float * __restrict__ wy_base, float * __restrict__ S,
                                       float * __restrict__ o_all, int G, int Vh, int T) {
    __shared__ float        sm_S[16 * 129];   // 8256 B
    __shared__ nc_tc_half_t sm_S16[16 * 72];  // 2304 B
    __shared__ nc_tc_half_t sm_B16[64 * 72];  // 9216 B
    __shared__ float        sm_C[8 * 256];    // 8192 B
    __shared__ float        sm_U[48 * 17];    // 3264 B
    __shared__ float        sm_Wq[16 * 49];   // 3136 B
    __shared__ float        sm_Yq[16 * 17];   // 1088 B
    __shared__ float        sm_sc[256];       // 1024 B: scS(16), scW(64), eG(16), dC(16), scK(48), scUd(16)

    float * sm_scS  = sm_sc;
    float * sm_scW  = sm_scS + 16;
    float * sm_eG   = sm_scW + 64;
    float * sm_dC   = sm_eG + 16;
    float * sm_scK  = sm_dC + 16;
    float * sm_scUd = sm_scK + 48;

    const int head = (int) blockIdx.x;
    const int v0   = (int) blockIdx.y * 16;
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ty   = tid >> 4;
    const int tx   = tid & 15;
    const int dv   = G * Vh;
    const int nch  = (T + kGdpWyCT - 1) / kGdpWyCT;

    float * Sh = S + (size_t) head * Vh * 128;
    for (int e = tid; e < 16 * 128; e += 256) {
        const int lv = e >> 7;
        const int k  = e & 127;
        const int gv = v0 + lv;
        sm_S[lv * 129 + k] = (gv < Vh) ? Sh[(size_t) gv * 128 + k] : 0.0f;
    }
    __syncthreads();

    for (int c = 0; c < nch; ++c) {
        const int t0 = c * kGdpWyCT;
        const int Cc = (T - t0 < kGdpWyCT) ? (T - t0) : kGdpWyCT;
        const int Mc = 3 * Cc;

        const float * blk = wy_base + ((size_t) c * (size_t) G + (size_t) head) * kGdpWyTcBlkFloats;
        const nc_tc_half_t * K16_g  = reinterpret_cast<const nc_tc_half_t *>(blk);
        const nc_tc_half_t * Q16_g  = reinterpret_cast<const nc_tc_half_t *>(blk + 3072);
        const nc_tc_half_t * Wk16_g = reinterpret_cast<const nc_tc_half_t *>(blk + 4096);
        const float * Uv_g   = blk + 7168;
        const float * Wq_g   = blk + 10240;
        const float * scK_g  = blk + 11008;
        const float * scQ_g  = blk + 11056;
        const float * scWk_g = blk + 11072;
        const float * eG_g   = blk + 11168;
        const float * dC_g   = blk + 11184;

        // Init sm_U = Uv_g, sm_Yq = 0
        const int gv_tx = v0 + tx;
        sm_U[(ty +  0) * 17 + tx] = (ty +  0 < Mc && gv_tx < Vh) ? Uv_g[(size_t) (ty +  0) * Vh + gv_tx] : 0.0f;
        sm_U[(ty + 16) * 17 + tx] = (ty + 16 < Mc && gv_tx < Vh) ? Uv_g[(size_t) (ty + 16) * Vh + gv_tx] : 0.0f;
        sm_U[(ty + 32) * 17 + tx] = (ty + 32 < Mc && gv_tx < Vh) ? Uv_g[(size_t) (ty + 32) * Vh + gv_tx] : 0.0f;
        sm_Yq[ty * 17 + tx] = 0.0f;

        // Step 2a: [Wk16; Q16] * S16^T in 2 slabs of 64 cols
        for (int slab = 0; slab < 2; ++slab) {
            const int k0 = slab * 64;
            for (int lv = warp; lv < 16; lv += 8) {
                const float s0 = sm_S[lv * 129 + k0 + lane * 2 + 0];
                const float s1 = sm_S[lv * 129 + k0 + lane * 2 + 1];
                const float amax = nc_warp_max(fmaxf(fabsf(s0), fabsf(s1)));
                float qinv = 1.0f;
                const float sc = nc_pow2_scale_from_amax(amax, qinv);
                sm_S16[lv * 72 + lane * 2 + 0] = nc_f2h(s0 * qinv);
                sm_S16[lv * 72 + lane * 2 + 1] = nc_f2h(s1 * qinv);
                if (lane == 0) { sm_scS[lv] = sc; }
            }
            for (int e = tid; e < 64 * 64; e += 256) {
                const int r = e >> 6;
                const int k = e & 63;
                sm_B16[r * 72 + k] = (r < 48) ? Wk16_g[(size_t) r * 128 + k0 + k]
                                              : Q16_g[(size_t) (r - 48) * 128 + k0 + k];
            }
            if (tid < 48) { sm_scW[tid] = scWk_g[slab * 48 + tid]; }
            else if (tid < 64) { sm_scW[tid] = scQ_g[tid - 48]; }
            __syncthreads();

            const int w_m = warp >> 1; // 0..3
            const int w_k = warp & 1;  // 0..1
            nc_wmma_16x16_abt(sm_B16 + w_m * 16 * 72 + w_k * 32, 72,
                              sm_S16 + w_k * 32, 72, 32, sm_C + warp * 256, lane);
            __syncthreads();

            for (int e = tid; e < 64 * 16; e += 256) {
                const int r  = e >> 4;
                const int lv = e & 15;
                const int mb = r >> 4;
                const int lr = r & 15;
                const float val = (sm_C[(mb * 2 + 0) * 256 + lr * 16 + lv] +
                                   sm_C[(mb * 2 + 1) * 256 + lr * 16 + lv]) * sm_scW[r] * sm_scS[lv];
                if (r < 48) {
                    if (r < Mc && v0 + lv < Vh) { sm_U[r * 17 + lv] -= val; }
                } else {
                    sm_Yq[(r - 48) * 17 + lv] += val;
                }
            }
            __syncthreads();
        }

        // Step 2b: Load Wq, eG, dC, scK and compute exact FP32 O = eG * Yq + Wq * U
        for (int e = tid; e < 16 * 48; e += 256) {
            const int r = e / 48;
            const int col = e - r * 48;
            sm_Wq[r * 49 + col] = Wq_g[e];
        }
        if (tid < 16) { sm_eG[tid] = eG_g[tid]; sm_dC[tid] = dC_g[tid]; }
        if (tid < 48) { sm_scK[tid] = scK_g[tid]; }
        __syncthreads();

        if (ty < Cc && gv_tx < Vh) {
            const float * wrow = sm_Wq + ty * 49;
            const int lim = 3 * ty + 3;
            float wu = 0.0f;
            for (int s = 0; s < lim; ++s) { wu += wrow[s] * sm_U[s * 17 + tx]; }
            o_all[(size_t) (t0 + ty) * dv + head * Vh + gv_tx] = sm_eG[ty] * sm_Yq[ty * 17 + tx] + wu;
        }
        __syncthreads();

        // Step 2c: S = eG[Cc-1] * S + (U^T * diag(dC * scK)) * K16 via WMMA
        // Quantize U_scaled[16][48] into sm_U16 = sm_B16 + 64 * 56 (16 * 56 = 896 halfs; 3584+896 = 4480 <= 4608)
        nc_tc_half_t * sm_K16T = sm_B16;
        nc_tc_half_t * sm_U16  = sm_B16 + 64 * 56;
        for (int lv = warp; lv < 16; lv += 8) {
            const float v0u = (lane < Mc) ? (sm_U[lane * 17 + lv] * sm_dC[lane / 3] * sm_scK[lane]) : 0.0f;
            const float v1u = (lane + 32 < Mc) ? (sm_U[(lane + 32) * 17 + lv] * sm_dC[(lane + 32) / 3] * sm_scK[lane + 32]) : 0.0f;
            const float amax = nc_warp_max(fmaxf(fabsf(v0u), fabsf(v1u)));
            float qinv = 1.0f;
            const float sc = nc_pow2_scale_from_amax(amax, qinv);
            sm_U16[lv * 56 + lane] = nc_f2h(v0u * qinv);
            if (lane < 16) { sm_U16[lv * 56 + 32 + lane] = nc_f2h(v1u * qinv); }
            if (lane == 0) { sm_scUd[lv] = sc; }
        }
        __syncthreads();

        const float egl = sm_eG[Cc - 1];
        for (int slab = 0; slab < 2; ++slab) {
            const int k0 = slab * 64;
            for (int e = tid; e < 48 * 64; e += 256) {
                const int s = e >> 6;
                const int j = e & 63;
                sm_K16T[j * 56 + s] = (s < Mc) ? K16_g[(size_t) s * 128 + k0 + j] : nc_f2h(0.0f);
            }
            __syncthreads();

            const int w_n = warp & 3;  // 0..3
            const int w_k = warp >> 2; // 0: kk=0..31 (K=32), 1: kk=32..47 (K=16)
            if (w_k == 0) {
                nc_wmma_16x16_abt(sm_U16, 56, sm_K16T + w_n * 16 * 56, 56, 32, sm_C + warp * 256, lane);
            } else {
                nc_wmma_16x16_abt(sm_U16 + 32, 56, sm_K16T + w_n * 16 * 56 + 32, 56, 16, sm_C + warp * 256, lane);
            }
            __syncthreads();

            for (int e = tid; e < 16 * 64; e += 256) {
                const int lv = e >> 6;
                const int j  = e & 63;
                const int nb = j >> 4;
                const int lj = j & 15;
                const float upd = (sm_C[nb * 256 + lv * 16 + lj] + sm_C[(nb + 4) * 256 + lv * 16 + lj]) * sm_scUd[lv];
                sm_S[lv * 129 + k0 + j] = sm_S[lv * 129 + k0 + j] * egl + upd;
            }
            __syncthreads();
        }
    }

    for (int e = tid; e < 16 * 128; e += 256) {
        const int lv = e >> 7;
        const int k  = e & 127;
        const int gv = v0 + lv;
        if (gv < Vh) { Sh[(size_t) gv * 128 + k] = sm_S[lv * 129 + k]; }
    }
}
#endif  // !MAYA_USE_SYCL

// ---------------------------------------------------------------- sparse MQA + DSA indexer

// mode: 0 f32, 1 f16, 2 q8_0 (when n % 32 == 0, else f16 fallback).
// Each block of 32 elements for q8_0 is 34 bytes: f16 d + 32 int8 q.
__device__ __forceinline__ int kv_effective_mode(int mode, int dim) {
    return (mode == 2 && (dim & 31) != 0) ? 1 : mode;
}
__device__ __forceinline__ float kv_read_elem(const uint8_t * base, int mode, int dim, int64_t row, int i) {
    const int m = kv_effective_mode(mode, dim);
    if (m == 0) {
        return reinterpret_cast<const float *>(base)[(size_t) row * dim + i];
    }
    if (m == 1) {
        return __half2float(reinterpret_cast<const __half *>(base)[(size_t) row * dim + i]);
    }
    const size_t    rb  = (size_t) (dim >> 5) * 34u;
    const uint8_t * blk = base + (size_t) row * rb + (size_t) (i >> 5) * 34u;
    const float     d   = nc_load_f16(blk);
    return d * (float) reinterpret_cast<const int8_t *>(blk + 2)[i & 31];
}

__global__ void kv_store_kernel(uint8_t * __restrict__ dst_base, const float * __restrict__ src_base, int dim,
                                int mode, int64_t pos0_imm, const int64_t * __restrict__ d_pos0 = nullptr) {
    const int t      = (int) blockIdx.y;
    const int lane   = (int) (threadIdx.x & 31);
    const int b      = (int) blockIdx.x;
    const int idx    = b * 32 + lane;
    const bool active = idx < dim;
    const float * src = src_base + (size_t) t * dim;
    const int64_t pos0 = d_pos0 ? *d_pos0 : pos0_imm;
    const int64_t row  = pos0 + t;
    const int     m    = kv_effective_mode(mode, dim);
    const float   v    = active ? src[idx] : 0.0f;
    if (m == 0) {
        if (active) {
            reinterpret_cast<float *>(dst_base)[(size_t) row * dim + idx] = v;
        }
    } else if (m == 1) {
        if (active) {
            reinterpret_cast<__half *>(dst_base)[(size_t) row * dim + idx] = __float2half_rn(v);
        }
    } else {
        const float     mx = nc_warp_max(fabsf(v));
        const size_t    rb = (size_t) (dim >> 5) * 34u;
        uint8_t *       blk = dst_base + (size_t) row * rb + (size_t) b * 34u;
        if (!(mx > 1e-30f)) {
            if (lane == 0) { blk[0] = 0; blk[1] = 0; }
            if (active) { reinterpret_cast<int8_t *>(blk + 2)[lane] = 0; }
        } else {
            const __half dh = __float2half_rn(mx / 127.0f);
            const float  df = __half2float(dh);
            const float  id = df > 0.0f ? (1.0f / df) : 0.0f;
            if (lane == 0) {
                const uint16_t bits = *reinterpret_cast<const uint16_t *>(&dh);
                blk[0] = (uint8_t) (bits & 0xffu);
                blk[1] = (uint8_t) (bits >> 8);
            }
            int qi = (int) rintf(v * id);
            if (qi > 127) { qi = 127; }
            if (qi < -127) { qi = -127; }
            if (active) { reinterpret_cast<int8_t *>(blk + 2)[lane] = (int8_t) qi; }
        }
    }
}

__device__ __forceinline__ uint32_t nc_float_to_ord(float f) {
    if (isnan(f)) { return 0u; }
    if (f == 0.0f) { return 0x80000000u; }
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ void indexer_scores_kernel(const float * __restrict__ idx_q, const float * __restrict__ idx_w,
                                      const uint8_t * __restrict__ idx_k_cache, float * __restrict__ scores,
                                      int n_vis_imm, int Ih, int Id, int mode,
                                      const int64_t * __restrict__ d_pos0 = nullptr, int t_off = 0) {
    const int n_vis = d_pos0 ? (int) (*d_pos0 + t_off + 1) : n_vis_imm;
    if (Id <= 256) {
        // 1 warp (32 lanes) per key position: loads idx_k_cache[n] ONCE into registers instead of Ih times.
        const int warp_g = ((int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x) >> 5;
        const int lane   = (int) threadIdx.x & 31;
        const int stride = ((int) gridDim.x * (int) blockDim.x) >> 5;
        const int m      = kv_effective_mode(mode, Id);
        for (int n = warp_g; n < n_vis; n += stride) {
            float kv[8];
            int cnt = 0;
            if (m == 1) {
                const __half * kr = reinterpret_cast<const __half *>(idx_k_cache) + (size_t) n * Id;
                for (int i = lane; i < Id; i += 32, ++cnt) { kv[cnt] = __half2float(__ldg(&kr[i])); }
            } else if (m == 0) {
                const float * kr = reinterpret_cast<const float *>(idx_k_cache) + (size_t) n * Id;
                for (int i = lane; i < Id; i += 32, ++cnt) { kv[cnt] = __ldg(&kr[i]); }
            } else {
                for (int i = lane; i < Id; i += 32, ++cnt) { kv[cnt] = kv_read_elem(idx_k_cache, mode, Id, n, i); }
            }
            float sc = 0.0f;
            for (int h = 0; h < Ih; ++h) {
                const float * q = idx_q + (size_t) h * Id;
                float dot = 0.0f;
                int j = 0;
                for (int i = lane; i < Id; i += 32, ++j) { dot += __ldg(&q[i]) * kv[j]; }
                dot = nc_warp_sum(dot);
                if (lane == 0 && dot > 0.0f) { sc += idx_w[h] * dot; }
            }
            if (lane == 0) { scores[n] = sc; }
        }
        return;
    }
    for (int n = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x; n < n_vis;
         n += (int) gridDim.x * (int) blockDim.x) {
        float sc = 0.0f;
        for (int h = 0; h < Ih; ++h) {
            const float * q = idx_q + (size_t) h * Id;
            float         dot = 0.0f;
            for (int i = 0; i < Id; ++i) { dot += q[i] * kv_read_elem(idx_k_cache, mode, Id, n, i); }
            if (dot > 0.0f) { sc += idx_w[h] * dot; }
        }
        scores[n] = sc;
    }
}

__global__ void indexer_topk_kernel(const float * __restrict__ scores, int n_vis_imm, int n_sel,
                                    int32_t * __restrict__ sel,
                                    const int64_t * __restrict__ d_pos0 = nullptr, int t_off = 0) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_gt_count;
    __shared__ uint32_t s_eq_count;
    __shared__ uint32_t s_warp_cnt[8];
    const int n_vis = d_pos0 ? (int) (*d_pos0 + t_off + 1) : n_vis_imm;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    if (n_vis <= n_sel) {
        for (int i = tid; i < n_vis; i += 256) { sel[i] = (int32_t) i; }
        return;
    }
    if (tid == 0) {
        s_prefix = 0u;
        s_rem    = (uint32_t) n_sel;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = pass == 0 ? 0u : (~0u << (shift + 8));
        const uint32_t pfx  = s_prefix;
        hist[tid] = 0u;
        __syncthreads();

        for (int i = tid; i < n_vis; i += 256) {
            const uint32_t ord = nc_float_to_ord(scores[i]);
            if ((ord & mask) == pfx) {
                atomicAdd(&hist[(ord >> shift) & 255u], 1u);
            }
        }
        __syncthreads();

        const int b = 255 - tid;
        const uint32_t val = hist[b];
        uint32_t inc = val;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t v = __shfl_up_sync(0xffffffffu, inc, off);
            if (lane >= off) { inc += v; }
        }
        if (lane == 31) { s_warp_cnt[warp] = inc; }
        __syncthreads();
        if (warp == 0) {
            uint32_t wt = (lane < 8) ? s_warp_cnt[lane] : 0u;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t v = __shfl_up_sync(0xffffffffu, wt, off);
                if (lane >= off) { wt += v; }
            }
            if (lane < 8) { s_warp_cnt[lane] = wt; }
        }
        __syncthreads();
        const uint32_t warp_base = (warp > 0) ? s_warp_cnt[warp - 1] : 0u;
        const uint32_t excl = warp_base + inc - val;
        const uint32_t incl = warp_base + inc;
        const uint32_t rem  = s_rem;
        if (excl < rem && incl >= rem) {
            s_prefix = pfx | ((uint32_t) b << shift);
            s_rem    = rem - excl;
        }
        __syncthreads();
    }

    const uint32_t pivot = s_prefix;
    if (tid == 0) { s_gt_count = 0u; s_eq_count = 0u; }
    __syncthreads();

    const int n_chunks = (n_vis + 255) >> 8;
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int i = (ch << 8) + tid;
        const uint32_t ord = (i < n_vis) ? nc_float_to_ord(scores[i]) : 0u;
        const bool is_gt = (i < n_vis) && (ord > pivot);
        const uint32_t m = __ballot_sync(0xffffffffu, is_gt);
        const uint32_t w_cnt = (uint32_t) __popc(m);
        const uint32_t w_off = (uint32_t) __popc(m & ((1u << lane) - 1u));
        if (lane == 0) { s_warp_cnt[warp] = w_cnt; }
        __syncthreads();
        if (warp == 0) {
            const uint32_t wt = (lane < 8) ? s_warp_cnt[lane] : 0u;
            uint32_t inc = wt;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t v = __shfl_up_sync(0xffffffffu, inc, off);
                if (lane >= off) { inc += v; }
            }
            if (lane < 8) { s_warp_cnt[lane] = inc - wt; }
            if (lane == 7) {
                s_prefix = s_gt_count;
                s_gt_count += inc;
            }
        }
        __syncthreads();
        if (is_gt) {
            sel[s_prefix + s_warp_cnt[warp] + w_off] = (int32_t) i;
        }
        __syncthreads();
    }

    const uint32_t gt_tot = s_gt_count;
    if ((int) gt_tot >= n_sel) { return; }
    const uint32_t eq_need = (uint32_t) n_sel - gt_tot;
    for (int ch = 0; ch < n_chunks; ++ch) {
        if (s_eq_count >= eq_need) { break; }
        const int i = (ch << 8) + tid;
        const uint32_t ord = (i < n_vis) ? nc_float_to_ord(scores[i]) : 0u;
        const bool is_eq = (i < n_vis) && (ord == pivot);
        const uint32_t m = __ballot_sync(0xffffffffu, is_eq);
        const uint32_t w_cnt = (uint32_t) __popc(m);
        const uint32_t w_off = (uint32_t) __popc(m & ((1u << lane) - 1u));
        if (lane == 0) { s_warp_cnt[warp] = w_cnt; }
        __syncthreads();
        if (warp == 0) {
            const uint32_t wt = (lane < 8) ? s_warp_cnt[lane] : 0u;
            uint32_t inc = wt;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t v = __shfl_up_sync(0xffffffffu, inc, off);
                if (lane >= off) { inc += v; }
            }
            if (lane < 8) { s_warp_cnt[lane] = inc - wt; }
            if (lane == 7) {
                s_prefix = s_eq_count;
                s_eq_count += inc;
            }
        }
        __syncthreads();
        if (is_eq) {
            const uint32_t pos = s_prefix + s_warp_cnt[warp] + w_off;
            if (pos < eq_need) {
                sel[gt_tot + pos] = (int32_t) i;
            }
        }
        __syncthreads();
    }
}

__global__ void attn_scores_kernel(const float * __restrict__ q, const uint8_t * __restrict__ k_cache,
                                   const int32_t * __restrict__ sel, int n_sel_imm, float * __restrict__ scores,
                                   int H, int D, float scale, int mode,
                                   const int64_t * __restrict__ d_pos0 = nullptr, int t_off = 0, int topk = 0) {
    int n_sel = n_sel_imm;
    if (d_pos0) {
        const int n_vis = (int) (*d_pos0 + t_off + 1);
        n_sel = (n_vis < topk) ? n_vis : topk;
    }
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= H * n_sel) { return; }
    const int     head = idx / n_sel;
    const int     j    = idx - head * n_sel;
    const int64_t key  = sel ? (int64_t) sel[j] : (int64_t) j;
    const float * qh   = q + (size_t) head * D;
    float         dot  = 0.0f;
    const int     m    = kv_effective_mode(mode, D);
    if (m == 0) {
        const float * kh = reinterpret_cast<const float *>(k_cache) + (size_t) key * D;
        for (int i = 0; i < D; ++i) { dot += qh[i] * kh[i]; }
    } else if (m == 1) {
        const __half * kh = reinterpret_cast<const __half *>(k_cache) + (size_t) key * D;
        for (int i = 0; i < D; ++i) { dot += qh[i] * __half2float(kh[i]); }
    } else {
        const int     nb  = D >> 5;
        const uint8_t * r = k_cache + (size_t) key * (size_t) nb * 34u;
        for (int b = 0; b < nb; ++b) {
            const uint8_t * blk = r + (size_t) b * 34u;
            const float     d   = nc_load_f16(blk);
            const int8_t *  kq  = reinterpret_cast<const int8_t *>(blk + 2);
            float           sub = 0.0f;
            for (int i = 0; i < 32; ++i) { sub += qh[(size_t) b * 32u + i] * (float) kq[i]; }
            dot += d * sub;
        }
    }
    scores[(size_t) head * n_sel + j] = dot * scale;
}

__global__ void attn_reduce_kernel(const float * __restrict__ scores, const uint8_t * __restrict__ v_cache,
                                   const int32_t * __restrict__ sel, float * __restrict__ out, int n_sel_imm, int H,
                                   int Vd, int mode,
                                   const int64_t * __restrict__ d_pos0 = nullptr, int t_off = 0, int topk = 0) {
    extern __shared__ float sh[];
    int n_sel = n_sel_imm;
    if (d_pos0) {
        const int n_vis = (int) (*d_pos0 + t_off + 1);
        n_sel = (n_vis < topk) ? n_vis : topk;
    }
    float * sc  = sh;
    float * red = sc + n_sel;
    const int head = blockIdx.x;
    const int tid  = threadIdx.x;
    const float * srow = scores + (size_t) head * n_sel;
    float lmax = -3.402823466e+38f;
    for (int j = tid; j < n_sel; j += blockDim.x) {
        const float v = srow[j];
        sc[j]         = v;
        lmax          = fmaxf(lmax, v);
    }
    lmax = nc_block_max(lmax, red);
    float lsum = 0.0f;
    for (int j = tid; j < n_sel; j += blockDim.x) {
        const float e = expf(sc[j] - lmax);
        sc[j]         = e;
        lsum += e;
    }
    const float inv = 1.0f / nc_block_sum(lsum, red);
    if (tid < Vd) {
        float acc = 0.0f;
        for (int j = 0; j < n_sel; ++j) {
            const int64_t key = sel ? (int64_t) sel[j] : (int64_t) j;
            acc += sc[j] * kv_read_elem(v_cache, mode, Vd, key, tid);
        }
        out[(size_t) head * Vd + tid] = acc * inv;
    }
}

#if defined(MAYA_USE_HIP)
// Batched indexer scores for B tokens in parallel (grid.y = t, 1 warp per key n).
__global__ void indexer_scores_batch_kernel(const float * __restrict__ idx_q_all, const float * __restrict__ idx_w_all,
                                            const uint8_t * __restrict__ idx_k_cache, float * __restrict__ scores_all,
                                            int64_t pos0, int n_ctx_stride, int Ih, int Id, int mode) {
    const int t      = (int) blockIdx.y;
    const int n_vis  = (int) (pos0 + (int64_t) t + 1);
    const int warp_g = ((int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x) >> 5;
    const int lane   = (int) threadIdx.x & 31;
    const int stride = ((int) gridDim.x * (int) blockDim.x) >> 5;
    const int m      = kv_effective_mode(mode, Id);
    const float * idx_q = idx_q_all + (size_t) t * (size_t) Ih * (size_t) Id;
    const float * idx_w = idx_w_all + (size_t) t * (size_t) Ih;
    float * scores = scores_all + (size_t) t * (size_t) n_ctx_stride;

    for (int n = warp_g; n < n_vis; n += stride) {
        float kv[8];
        int cnt = 0;
        if (m == 1) {
            const __half * kr = reinterpret_cast<const __half *>(idx_k_cache) + (size_t) n * Id;
            for (int i = lane; i < Id; i += 32, ++cnt) { kv[cnt] = __half2float(__ldg(&kr[i])); }
        } else if (m == 0) {
            const float * kr = reinterpret_cast<const float *>(idx_k_cache) + (size_t) n * Id;
            for (int i = lane; i < Id; i += 32, ++cnt) { kv[cnt] = __ldg(&kr[i]); }
        } else {
            for (int i = lane; i < Id; i += 32, ++cnt) { kv[cnt] = kv_read_elem(idx_k_cache, mode, Id, n, i); }
        }
        float sc = 0.0f;
        for (int h = 0; h < Ih; ++h) {
            const float * q = idx_q + (size_t) h * Id;
            float dot = 0.0f;
            int j = 0;
            for (int i = lane; i < Id; i += 32, ++j) { dot += __ldg(&q[i]) * kv[j]; }
            dot = nc_warp_sum(dot);
            if (lane == 0 && dot > 0.0f) { sc += idx_w[h] * dot; }
        }
        if (lane == 0) { scores[n] = sc; }
    }
}

// Batched radix top-k: 1 block of 256 threads per token (grid.x = B tokens in parallel).
__global__ void indexer_topk_batch_kernel(const float * __restrict__ scores_all, int64_t pos0, int n_ctx_stride,
                                          int topk, int32_t * __restrict__ sel_all) {
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_gt_count;
    __shared__ uint32_t s_eq_count;
    __shared__ uint32_t s_warp_cnt[8];
    const int t     = (int) blockIdx.x;
    const int n_vis = (int) (pos0 + (int64_t) t + 1);
    const int n_sel = (n_vis < topk) ? n_vis : topk;
    const float * scores = scores_all + (size_t) t * (size_t) n_ctx_stride;
    int32_t * sel        = sel_all + (size_t) t * (size_t) topk;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    if (n_vis <= n_sel) {
        for (int i = tid; i < n_vis; i += 256) { sel[i] = (int32_t) i; }
        return;
    }
    if (tid == 0) {
        s_prefix = 0u;
        s_rem    = (uint32_t) n_sel;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t mask = pass == 0 ? 0u : (~0u << (shift + 8));
        const uint32_t pfx  = s_prefix;
        hist[tid] = 0u;
        __syncthreads();
        for (int i = tid; i < n_vis; i += 256) {
            const uint32_t ord = nc_float_to_ord(scores[i]);
            if ((ord & mask) == pfx) { atomicAdd(&hist[(ord >> shift) & 255u], 1u); }
        }
        __syncthreads();
        const int b = 255 - tid;
        const uint32_t val = hist[b];
        uint32_t inc = val;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t v = __shfl_up_sync(0xffffffffu, inc, off);
            if (lane >= off) { inc += v; }
        }
        if (lane == 31) { s_warp_cnt[warp] = inc; }
        __syncthreads();
        if (warp == 0) {
            uint32_t wt = (lane < 8) ? s_warp_cnt[lane] : 0u;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t v = __shfl_up_sync(0xffffffffu, wt, off);
                if (lane >= off) { wt += v; }
            }
            if (lane < 8) { s_warp_cnt[lane] = wt; }
        }
        __syncthreads();
        const uint32_t warp_base = (warp > 0) ? s_warp_cnt[warp - 1] : 0u;
        const uint32_t excl = warp_base + inc - val;
        const uint32_t incl = warp_base + inc;
        const uint32_t rem  = s_rem;
        if (excl < rem && incl >= rem) {
            s_prefix = pfx | ((uint32_t) b << shift);
            s_rem    = rem - excl;
        }
        __syncthreads();
    }

    const uint32_t pivot = s_prefix;
    if (tid == 0) { s_gt_count = 0u; s_eq_count = 0u; }
    __syncthreads();

    const int n_chunks = (n_vis + 255) >> 8;
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int i = (ch << 8) + tid;
        const uint32_t ord = (i < n_vis) ? nc_float_to_ord(scores[i]) : 0u;
        const bool is_gt = (i < n_vis) && (ord > pivot);
        const uint32_t m = __ballot_sync(0xffffffffu, is_gt);
        const uint32_t w_cnt = (uint32_t) __popc(m);
        const uint32_t w_off = (uint32_t) __popc(m & ((1u << lane) - 1u));
        if (lane == 0) { s_warp_cnt[warp] = w_cnt; }
        __syncthreads();
        if (warp == 0) {
            const uint32_t wt = (lane < 8) ? s_warp_cnt[lane] : 0u;
            uint32_t inc = wt;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t v = __shfl_up_sync(0xffffffffu, inc, off);
                if (lane >= off) { inc += v; }
            }
            if (lane < 8) { s_warp_cnt[lane] = inc - wt; }
            if (lane == 7) { s_prefix = s_gt_count; s_gt_count += inc; }
        }
        __syncthreads();
        if (is_gt) { sel[s_prefix + s_warp_cnt[warp] + w_off] = (int32_t) i; }
        __syncthreads();
    }

    const uint32_t gt_tot = s_gt_count;
    if ((int) gt_tot >= n_sel) { return; }
    const uint32_t eq_need = (uint32_t) n_sel - gt_tot;
    for (int ch = 0; ch < n_chunks; ++ch) {
        if (s_eq_count >= eq_need) { break; }
        const int i = (ch << 8) + tid;
        const uint32_t ord = (i < n_vis) ? nc_float_to_ord(scores[i]) : 0u;
        const bool is_eq = (i < n_vis) && (ord == pivot);
        const uint32_t m = __ballot_sync(0xffffffffu, is_eq);
        const uint32_t w_cnt = (uint32_t) __popc(m);
        const uint32_t w_off = (uint32_t) __popc(m & ((1u << lane) - 1u));
        if (lane == 0) { s_warp_cnt[warp] = w_cnt; }
        __syncthreads();
        if (warp == 0) {
            const uint32_t wt = (lane < 8) ? s_warp_cnt[lane] : 0u;
            uint32_t inc = wt;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t v = __shfl_up_sync(0xffffffffu, inc, off);
                if (lane >= off) { inc += v; }
            }
            if (lane < 8) { s_warp_cnt[lane] = inc - wt; }
            if (lane == 7) { s_prefix = s_eq_count; s_eq_count += inc; }
        }
        __syncthreads();
        if (is_eq) {
            const uint32_t pos = s_prefix + s_warp_cnt[warp] + w_off;
            if (pos < eq_need) { sel[gt_tot + pos] = (int32_t) i; }
        }
        __syncthreads();
    }
}

// Single-launch batched online-softmax attention for prefill (causal when sel_all == nullptr, sparse top-k when sel_all != nullptr).
// Grid: (H, B), Block: 256 (8 warps). Supports D <= 256, Vd <= 256.
__global__ void attn_causal_batch_kernel(const float * __restrict__ q_all, const uint8_t * __restrict__ k_cache,
                                         const uint8_t * __restrict__ v_cache, float * __restrict__ out_all,
                                         int64_t pos0, int H, int D, int Vd, float scale, int mode,
                                         const int32_t * __restrict__ sel_all = nullptr, int topk = 0) {
    __shared__ float   sh_q[256];
    __shared__ float   sh_sc[8];
    __shared__ int64_t sh_key[8];
    __shared__ float   sh_m;
    __shared__ float   sh_l;
    __shared__ float   sh_alpha;

    const int head  = (int) blockIdx.x;
    const int t     = (int) blockIdx.y;
    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int n_vis = (int) (pos0 + (int64_t) t + 1);
    const bool use_sel = (sel_all != nullptr) && (n_vis > topk);
    const int n_sel = use_sel ? topk : n_vis;
    const int32_t * sel_row = use_sel ? (sel_all + (size_t) t * (size_t) topk) : nullptr;
    const int m_k   = kv_effective_mode(mode, D);
    const int m_v   = kv_effective_mode(mode, Vd);

    const float * qh = q_all + ((size_t) t * (size_t) H + (size_t) head) * (size_t) D;
    if (tid < D) { sh_q[tid] = qh[tid]; }
    if (tid == 0) {
        sh_m = -3.402823466e+38f;
        sh_l = 0.0f;
    }
    __syncthreads();

    float o_acc = 0.0f;
    for (int j0 = 0; j0 < n_sel; j0 += 8) {
        const int j_idx = j0 + warp;
        const int64_t k_idx = (j_idx < n_sel) ? (sel_row ? (int64_t) sel_row[j_idx] : (int64_t) j_idx) : 0;
        if (lane == 0) { sh_key[warp] = k_idx; }
        float dot = 0.0f;
        if (j_idx < n_sel) {
            if (m_k == 1) {
                const __half * kh = reinterpret_cast<const __half *>(k_cache) + (size_t) k_idx * D;
                for (int i = lane; i < D; i += 32) { dot += sh_q[i] * __half2float(__ldg(&kh[i])); }
            } else if (m_k == 0) {
                const float * kh = reinterpret_cast<const float *>(k_cache) + (size_t) k_idx * D;
                for (int i = lane; i < D; i += 32) { dot += sh_q[i] * __ldg(&kh[i]); }
            } else {
                for (int i = lane; i < D; i += 32) { dot += sh_q[i] * kv_read_elem(k_cache, mode, D, k_idx, i); }
            }
        }
        dot = nc_warp_sum(dot);
        if (lane == 0) {
            sh_sc[warp] = (j_idx < n_sel) ? (dot * scale) : -3.402823466e+38f;
        }
        __syncthreads();

        const int lim = (n_sel - j0 < 8) ? (n_sel - j0) : 8;
        if (tid == 0) {
            float tmax = sh_m;
            for (int s = 0; s < lim; ++s) { tmax = fmaxf(tmax, sh_sc[s]); }
            const float alpha = (sh_l > 0.0f) ? expf(sh_m - tmax) : 0.0f;
            float tsum = sh_l * alpha;
            for (int s = 0; s < lim; ++s) {
                const float p = expf(sh_sc[s] - tmax);
                sh_sc[s] = p;
                tsum += p;
            }
            sh_m = tmax;
            sh_l = tsum;
            sh_alpha = alpha;
        }
        __syncthreads();

        if (tid < Vd) {
            o_acc *= sh_alpha;
            if (m_v == 1) {
                const __half * vbase = reinterpret_cast<const __half *>(v_cache) + tid;
                for (int s = 0; s < lim; ++s) {
                    o_acc += sh_sc[s] * __half2float(__ldg(vbase + (size_t) sh_key[s] * Vd));
                }
            } else if (m_v == 0) {
                const float * vbase = reinterpret_cast<const float *>(v_cache) + tid;
                for (int s = 0; s < lim; ++s) {
                    o_acc += sh_sc[s] * __ldg(vbase + (size_t) sh_key[s] * Vd);
                }
            } else {
                for (int s = 0; s < lim; ++s) {
                    o_acc += sh_sc[s] * kv_read_elem(v_cache, mode, Vd, sh_key[s], tid);
                }
            }
        }
        __syncthreads();
    }
    if (tid < Vd) {
        out_all[((size_t) t * (size_t) H + (size_t) head) * (size_t) Vd + tid] = o_acc / sh_l;
    }
}

// All-heads-shared MQA FlashAttention for prefill (D == 256, Vd == 256, H <= 16, f16 KV cache).
// One block handles 1 query token across all H heads (1 wave32 per head, 8 dims/lane in registers),
// loading each BK=32 tile of the single shared MQA K/V head into LDS once via 128-bit uint4 transactions.
__global__ void attn_causal_mqa_256_f16_kernel(const float * __restrict__ q_all, const uint8_t * __restrict__ k_cache,
                                               const uint8_t * __restrict__ v_cache, float * __restrict__ out_all,
                                               int64_t pos0, int H, float scale,
                                               const int32_t * __restrict__ sel_all = nullptr, int topk = 0) {
    __shared__ __half  sh_k[32][256];
    __shared__ __half  sh_v[32][256];
    __shared__ int32_t sh_key[32];

    const int t     = (int) blockIdx.y;
    const int tid   = (int) threadIdx.x;
    const int h     = tid >> 5;
    const int lane  = tid & 31;
    const int n_vis = (int) (pos0 + (int64_t) t + 1);
    const bool use_sel = (sel_all != nullptr) && (n_vis > topk);
    const int n_sel = use_sel ? topk : n_vis;
    const int32_t * sel_row = use_sel ? (sel_all + (size_t) t * (size_t) topk) : nullptr;

    float4 q0{0.0f, 0.0f, 0.0f, 0.0f}, q1{0.0f, 0.0f, 0.0f, 0.0f};
    if (h < H) {
        const float4 * qp = reinterpret_cast<const float4 *>(q_all + ((size_t) t * (size_t) H + (size_t) h) * 256u);
        q0 = qp[lane * 2 + 0];
        q1 = qp[lane * 2 + 1];
    }
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;
    float m_i = -3.402823466e+38f;
    float l_i = 0.0f;

    const uint4 * k4_base = reinterpret_cast<const uint4 *>(k_cache);
    const uint4 * v4_base = reinterpret_cast<const uint4 *>(v_cache);

    for (int j0 = 0; j0 < n_sel; j0 += 32) {
        const int lim = (n_sel - j0 < 32) ? (n_sel - j0) : 32;
        if (use_sel) {
            if (tid < 32) { sh_key[tid] = (tid < lim) ? sel_row[j0 + tid] : 0; }
            __syncthreads();
        }
        const int n_vecs = lim * 32;
        for (int idx = tid; idx < n_vecs; idx += (int) blockDim.x) {
            const int s = idx >> 5;
            const int c = idx & 31;
            const int64_t ki = use_sel ? (int64_t) sh_key[s] : (int64_t) (j0 + s);
            reinterpret_cast<uint4 *>(sh_k[s])[c] = k4_base[(size_t) ki * 32u + (size_t) c];
            reinterpret_cast<uint4 *>(sh_v[s])[c] = v4_base[(size_t) ki * 32u + (size_t) c];
        }
        __syncthreads();

        if (h < H) {
            float my_sc = -3.402823466e+38f;
            for (int s = 0; s < lim; ++s) {
                const uint4 kv4 = reinterpret_cast<const uint4 *>(sh_k[s])[lane];
                const __half * kh = reinterpret_cast<const __half *>(&kv4);
                float dot = q0.x * __half2float(kh[0]) + q0.y * __half2float(kh[1])
                          + q0.z * __half2float(kh[2]) + q0.w * __half2float(kh[3])
                          + q1.x * __half2float(kh[4]) + q1.y * __half2float(kh[5])
                          + q1.z * __half2float(kh[6]) + q1.w * __half2float(kh[7]);
                dot = nc_warp_sum(dot);
                if (lane == s) { my_sc = dot * scale; }
            }
            const float bmax  = nc_warp_max(my_sc);
            const float tmax  = fmaxf(m_i, bmax);
            const float alpha = (l_i > 0.0f) ? expf(m_i - tmax) : 0.0f;
            const float my_p  = (lane < lim) ? expf(my_sc - tmax) : 0.0f;
            const float tsum  = l_i * alpha + nc_warp_sum(my_p);
            m_i = tmax;
            l_i = tsum;
            o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
            o4 *= alpha; o5 *= alpha; o6 *= alpha; o7 *= alpha;

            for (int s = 0; s < lim; ++s) {
                const float ps = __shfl_sync(0xffffffffu, my_p, s);
                const uint4 vv4 = reinterpret_cast<const uint4 *>(sh_v[s])[lane];
                const __half * vh = reinterpret_cast<const __half *>(&vv4);
                o0 += ps * __half2float(vh[0]); o1 += ps * __half2float(vh[1]);
                o2 += ps * __half2float(vh[2]); o3 += ps * __half2float(vh[3]);
                o4 += ps * __half2float(vh[4]); o5 += ps * __half2float(vh[5]);
                o6 += ps * __half2float(vh[6]); o7 += ps * __half2float(vh[7]);
            }
        }
        __syncthreads();
    }

    if (h < H) {
        const float inv = 1.0f / l_i;
        float4 * op = reinterpret_cast<float4 *>(out_all + ((size_t) t * (size_t) H + (size_t) h) * 256u);
        op[lane * 2 + 0] = make_float4(o0 * inv, o1 * inv, o2 * inv, o3 * inv);
        op[lane * 2 + 1] = make_float4(o4 * inv, o5 * inv, o6 * inv, o7 * inv);
    }
}

// Tiled DSA indexer scores for Ih == 4, Id == 128, f16 idx_k cache: reuses each idx_k row across 8 query tokens.
__global__ void indexer_scores_batch_tiled_f16_kernel(const float * __restrict__ idx_q_all,
                                                      const float * __restrict__ idx_w_all,
                                                      const uint8_t * __restrict__ idx_k_cache,
                                                      float * __restrict__ scores_all,
                                                      int64_t pos0, int n_ctx_stride, int B) {
    __shared__ float sh_iq[8][4][128];
    __shared__ float sh_iw[8][4];

    const int t_base = (int) blockIdx.y * 8;
    const int bt     = (B - t_base < 8) ? (B - t_base) : 8;
    const int tid    = (int) threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;

    const int n_q4 = bt * 128;  // bt * 4 * 128 floats / 4
    const float4 * q4_src = reinterpret_cast<const float4 *>(idx_q_all + (size_t) t_base * 512u);
    float4 *       q4_dst = reinterpret_cast<float4 *>(&sh_iq[0][0][0]);
    for (int i = tid; i < n_q4; i += 256) { q4_dst[i] = q4_src[i]; }
    if (tid < bt * 4) { sh_iw[tid >> 2][tid & 3] = idx_w_all[(size_t) (t_base + (tid >> 2)) * 4u + (tid & 3)]; }
    __syncthreads();

    const int n = (int) blockIdx.x * 8 + warp;
    const int max_n = (int) (pos0 + (int64_t) (t_base + bt));
    if (n >= max_n) { return; }

    const uint2 kv2 = reinterpret_cast<const uint2 *>(
        reinterpret_cast<const __half *>(idx_k_cache) + (size_t) n * 128u)[lane];
    const __half * kh = reinterpret_cast<const __half *>(&kv2);
    const float k0 = __half2float(kh[0]);
    const float k1 = __half2float(kh[1]);
    const float k2 = __half2float(kh[2]);
    const float k3 = __half2float(kh[3]);

    for (int dt = 0; dt < bt; ++dt) {
        const int t = t_base + dt;
        const int n_vis = (int) (pos0 + (int64_t) t + 1);
        if (n >= n_vis) { continue; }
        float sc = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float4 q4 = reinterpret_cast<const float4 *>(sh_iq[dt][h])[lane];
            const float dot = nc_warp_sum(q4.x * k0 + q4.y * k1 + q4.z * k2 + q4.w * k3);
            if (lane == 0 && dot > 0.0f) { sc += sh_iw[dt][h] * dot; }
        }
        if (lane == 0) { scores_all[(size_t) t * (size_t) n_ctx_stride + (size_t) n] = sc; }
    }
}

__device__ __forceinline__ short nc_f32_to_bf16_s(float v) {
    uint32_t u = __float_as_uint(v);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (short) (u >> 16);
}

__device__ __forceinline__ short nc_hip_mxfp4_nib_to_bf16(uint32_t nib, uint32_t e_base) {
    const uint32_t m = nib & 7u;
    const uint32_t s = (nib & 8u) << 12;
    const uint32_t v = (m != 0u) ? (s | (e_base + ((m >= 2u) ? (m << 6) : 0u))) : s;
    return (short) v;
}

__device__ __forceinline__ void nc_hip_mxfp4_unpack_8b_to_bf16(uint32_t w0, uint32_t w1, uint8_t c,
                                                               short * dst_lo, short * dst_hi) {
    if (c >= 2u && c <= 251u) {
        const uint32_t e_base = (uint32_t) (c - 1u) << 7;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t b0 = (w0 >> (i * 8)) & 0xffu;
            const uint32_t b1 = (w1 >> (i * 8)) & 0xffu;
            dst_lo[i]     = nc_hip_mxfp4_nib_to_bf16(b0 & 15u, e_base);
            dst_hi[i]     = nc_hip_mxfp4_nib_to_bf16(b0 >> 4,  e_base);
            dst_lo[i + 4] = nc_hip_mxfp4_nib_to_bf16(b1 & 15u, e_base);
            dst_hi[i + 4] = nc_hip_mxfp4_nib_to_bf16(b1 >> 4,  e_base);
        }
        return;
    }
    const float dw = nc_e8m0_half(c);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b0 = (w0 >> (i * 8)) & 0xffu;
        const uint32_t b1 = (w1 >> (i * 8)) & 0xffu;
        dst_lo[i]     = (short) (__float_as_uint(dw * nc_e2m1_x2((int) (b0 & 15u))) >> 16);
        dst_hi[i]     = (short) (__float_as_uint(dw * nc_e2m1_x2((int) (b0 >> 4)))  >> 16);
        dst_lo[i + 4] = (short) (__float_as_uint(dw * nc_e2m1_x2((int) (b1 & 15u))) >> 16);
        dst_hi[i + 4] = (short) (__float_as_uint(dw * nc_e2m1_x2((int) (b1 >> 4)))  >> 16);
    }
}

__global__ void pack_helper_req_bf16_kernel(const float * __restrict__ latent, const int32_t * __restrict__ ids,
                                            const float * __restrict__ wts, int n_lat, int n_kw,
                                            uint32_t * __restrict__ dst_u32) {
    const int n_lat_u = n_lat >> 1;  // 2 BF16 values packed per uint32
    const int tot     = n_lat_u + 2 * n_kw;
    const int i       = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= tot) { return; }
    if (i < n_lat_u) {
        const uint16_t b0 = (uint16_t) nc_f32_to_bf16_s(latent[2 * i + 0]);
        const uint16_t b1 = (uint16_t) nc_f32_to_bf16_s(latent[2 * i + 1]);
        dst_u32[i] = (uint32_t) b0 | ((uint32_t) b1 << 16);
    } else if (i < n_lat_u + n_kw) {
        dst_u32[i] = static_cast<uint32_t>(ids[i - n_lat_u]);
    } else {
        dst_u32[i] = __float_as_uint(wts[i - n_lat_u - n_kw]);
    }
}

// RDNA3/3.5 BF16 WMMA grouped MXFP4 MoE up-projection (64 rows x up to 32 tokens/chunk, 128 threads = 4 warps).
// MXFP4 weights dequantize 0-ULP-exact into BF16; outputs BF16 clamped-ReLU^2 activations directly into y_bf16
// to halve activation bandwidth and eliminate Q8_0 requantization before moe_down.
__global__ void moe_up_mxfp4_grouped_wmma_kernel(const uint8_t * __restrict__ W,
                                                 const uint8_t * const * __restrict__ table,
                                                 uint64_t expert_stride, int n_in, int n_out, int k,
                                                 const int32_t * __restrict__ uniq_eids,
                                                 const int32_t * __restrict__ exp_off,
                                                 const int32_t * __restrict__ sorted_pairs,
                                                 const int32_t * __restrict__ d_n_uniq,
                                                 const float * __restrict__ latent_d,
                                                 const short * __restrict__ latent_bf16,
                                                 short * __restrict__ y_bf16) {
    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int row0 = (int) blockIdx.x * 64;
    if (row0 >= n_out) { return; }

    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

    __shared__ alignas(16) short sm_W[64 * 40];
    __shared__ alignas(16) short sm_X[32 * 40];
    __shared__ int32_t           sm_pairs[32];

    const int tid    = (int) threadIdx.x;
    const int w_row  = tid >> 5;
    const int lane   = tid & 31;
    const int l16    = lane & 15;
    const int hi     = lane >> 4;
    const int nb     = n_in >> 5;
    const int p0     = exp_off[u];
    const int p1     = exp_off[u + 1];
    const int rr     = tid >> 1;
    const int half_b = tid & 1;
    const int gr_ld  = row0 + rr;
    const bool ok_r  = (gr_ld < n_out);
    const uint8_t * row_w = ok_r ? (exp_base + (size_t) gr_ld * (size_t) nb * 17u) : nullptr;

    for (int c0 = p0; c0 < p1; c0 += 32) {
        const int  m      = (p1 - c0 < 32) ? (p1 - c0) : 32;
        const bool has_c1 = (m > 16);
        if (tid < m) { sm_pairs[tid] = sorted_pairs[c0 + tid]; }
        __syncthreads();

        nc_hip_f8v fc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        nc_hip_f8v fc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const int n_f4 = (has_c1 ? 32 : 16) * 8;
        const int n_u4 = (has_c1 ? 32 : 16) * 4;

        // Prefetch b=0 MXFP4 block into registers
        uint8_t  cur_c = 0;
        uint32_t cur_w0 = 0, cur_w1 = 0;
        if (ok_r && nb > 0) {
            cur_c = __ldg(row_w);
            nc_dev_memcpy(&cur_w0, row_w + 1 + half_b * 8, 4);
            nc_dev_memcpy(&cur_w1, row_w + 5 + half_b * 8, 4);
        }

        for (int b = 0; b < nb; ++b) {
            short * w_lo = &sm_W[rr * 40 + half_b * 8];
            short * w_hi = &sm_W[rr * 40 + 16 + half_b * 8];
            if (ok_r) {
                nc_hip_mxfp4_unpack_8b_to_bf16(cur_w0, cur_w1, cur_c, w_lo, w_hi);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) { w_lo[i] = 0; w_hi[i] = 0; }
            }

            if (latent_bf16) {
                for (int e = tid; e < n_u4; e += 128) {
                    const int tt = e >> 2;
                    const int c4 = e & 3;
                    uint4 * dst4 = reinterpret_cast<uint4 *>(&sm_X[tt * 40 + c4 * 8]);
                    if (tt < m) {
                        const int tok = sm_pairs[tt] / k;
                        *dst4 = reinterpret_cast<const uint4 *>(
                            latent_bf16 + (size_t) tok * (size_t) n_in + (size_t) b * 32u)[c4];
                    } else {
                        *dst4 = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            } else {
                for (int e = tid; e < n_f4; e += 128) {
                    const int tt = e >> 3;
                    const int q4 = e & 7;
                    short * xd = &sm_X[tt * 40 + q4 * 4];
                    if (tt < m) {
                        const int tok = sm_pairs[tt] / k;
                        const float4 fv = *reinterpret_cast<const float4 *>(
                            latent_d + (size_t) tok * (size_t) n_in + (size_t) b * 32u + (size_t) q4 * 4u);
                        xd[0] = nc_f32_to_bf16_s(fv.x);
                        xd[1] = nc_f32_to_bf16_s(fv.y);
                        xd[2] = nc_f32_to_bf16_s(fv.z);
                        xd[3] = nc_f32_to_bf16_s(fv.w);
                    } else {
                        xd[0] = 0; xd[1] = 0; xd[2] = 0; xd[3] = 0;
                    }
                }
            }
            __syncthreads();

            if (ok_r && b + 1 < nb) {
                const uint8_t * nblk = row_w + (size_t) (b + 1) * 17u;
                cur_c = __ldg(nblk);
                nc_dev_memcpy(&cur_w0, nblk + 1 + half_b * 8, 4);
                nc_dev_memcpy(&cur_w1, nblk + 5 + half_b * 8, 4);
            }

            #pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                nc_hip_bf16v av, b0;
                nc_dev_memcpy(&av, &sm_W[(w_row * 16 + l16) * 40 + kk], 32);
                nc_dev_memcpy(&b0, &sm_X[l16 * 40 + kk], 32);
                fc0 = nc_hip_wmma_bf16(av, b0, fc0);
                if (has_c1) {
                    nc_hip_bf16v b1;
                    nc_dev_memcpy(&b1, &sm_X[(16 + l16) * 40 + kk], 32);
                    fc1 = nc_hip_wmma_bf16(av, b1, fc1);
                }
            }
            __syncthreads();
        }

        if (l16 < m) {
            const int pair0 = sm_pairs[l16];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gr = row0 + w_row * 16 + nc_hip_wmma_row(i, hi);
                if (gr < n_out) {
                    const float tv = 16.0f * tanhf(fc0[i] / 16.0f);
                    const float rv = fmaxf(tv, 0.0f);
                    y_bf16[(size_t) pair0 * (size_t) n_out + (size_t) gr] = nc_f32_to_bf16_s(rv * rv);
                }
            }
        }
        if (has_c1 && (16 + l16) < m) {
            const int pair1 = sm_pairs[16 + l16];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gr = row0 + w_row * 16 + nc_hip_wmma_row(i, hi);
                if (gr < n_out) {
                    const float tv = 16.0f * tanhf(fc1[i] / 16.0f);
                    const float rv = fmaxf(tv, 0.0f);
                    y_bf16[(size_t) pair1 * (size_t) n_out + (size_t) gr] = nc_f32_to_bf16_s(rv * rv);
                }
            }
        }
        if (c0 + 32 < p1) { __syncthreads(); }
    }
}

// RDNA3/3.5/4 BF16 WMMA grouped MXFP4 MoE down-projection (64 W-rows x 32 tokens x 64 K, 256 threads).
// Reads 2 contiguous MXFP4 blocks (34 B/row) and full 128-byte coalesced uint4 BF16 lines per step,
// halving barriers and avoiding L1D thrashing on wide K=4096 rows (~2.7x faster than BK=32 on gfx1151).
__global__ __launch_bounds__(256, 4) void moe_down_slot_mxfp4_grouped_wmma_64x32_k64_kernel(
        const uint8_t * __restrict__ W, const uint8_t * const * __restrict__ table,
        uint64_t expert_stride, int n_in, int n_out,
        const int32_t * __restrict__ uniq_eids, const int32_t * __restrict__ exp_off,
        const int32_t * __restrict__ sorted_pairs, const int32_t * __restrict__ d_n_uniq,
        const float * __restrict__ wts, const short * __restrict__ x_bf16, float * __restrict__ slot_out) {
    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int row0 = (int) blockIdx.x * 64;
    if (row0 >= n_out) { return; }
    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

    __shared__ __align__(16) short sm_W[64 * 72];
    __shared__ __align__(16) short sm_X[32 * 72];
    __shared__ int32_t sh_pairs[32];
    __shared__ float   sh_wt[32];

    const int tid    = (int) threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int l16    = lane & 15;
    const int hi     = lane >> 4;
    const int w_row  = warp & 3;         // 0..3 -> 4 x 16 = 64 W rows
    const int w_col  = warp >> 2;        // 0..1 -> 2 x 16 = 32 tokens
    const int nb     = n_in >> 5;
    const size_t rbytes = (size_t) nb * 17u;

    const int w_ld_r  = tid >> 2;        // 0..63 W rows
    const int w_ld_b2 = (tid >> 1) & 1;  // 0..1 MXFP4 block within BK=64
    const int w_ld_h  = tid & 1;         // 0..1 half-block (8 bytes = 8 lo + 8 hi nibbles)
    const int gr_ld   = row0 + w_ld_r;
    const bool ok_w   = (gr_ld < n_out);
    const uint8_t * w_row_ptr = ok_w ? (exp_base + (size_t) gr_ld * rbytes) : nullptr;

    const int x_ld_t = tid >> 3;         // 0..31 tokens
    const int x_ld_k = (tid & 7) << 3;   // 0,8,16,24,32,40,48,56 (128B full cache line)

    const int p0 = exp_off[u];
    const int p1 = exp_off[u + 1];

    for (int c0 = p0; c0 < p1; c0 += 32) {
        const int m = (p1 - c0 < 32) ? (p1 - c0) : 32;
        if (tid < m) {
            const int32_t pr = sorted_pairs[c0 + tid];
            sh_pairs[tid] = pr;
            sh_wt[tid]    = wts[pr];
        }
        __syncthreads();

        nc_hip_f8v fc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const short * x_row_ptr = (x_ld_t < m) ? (x_bf16 + (size_t) sh_pairs[x_ld_t] * (size_t) n_in + x_ld_k) : nullptr;

        for (int b = 0; b < nb; b += 2) {
            const int k_base = w_ld_b2 * 32;
            short * w_lo = &sm_W[w_ld_r * 72 + k_base + w_ld_h * 8];
            short * w_hi = &sm_W[w_ld_r * 72 + k_base + 16 + w_ld_h * 8];
            if (ok_w) {
                const uint8_t * blk = w_row_ptr + (size_t) (b + w_ld_b2) * 17u;
                const uint8_t   sc  = __ldg(blk);
                uint32_t v0 = 0, v1 = 0;
                nc_dev_memcpy(&v0, blk + 1 + w_ld_h * 8, 4);
                nc_dev_memcpy(&v1, blk + 5 + w_ld_h * 8, 4);
                nc_hip_mxfp4_unpack_8b_to_bf16(v0, v1, sc, w_lo, w_hi);
            } else {
                const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4 *>(w_lo) = z4;
                *reinterpret_cast<uint4 *>(w_hi) = z4;
            }

            if (x_row_ptr) {
                *reinterpret_cast<uint4 *>(&sm_X[x_ld_t * 72 + x_ld_k]) =
                    *reinterpret_cast<const uint4 *>(x_row_ptr + (size_t) b * 32u);
            } else {
                *reinterpret_cast<uint4 *>(&sm_X[x_ld_t * 72 + x_ld_k]) = make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                nc_hip_bf16v wa, xb;
                nc_dev_memcpy(&xb, &sm_X[(w_col * 16 + l16) * 72 + kk], 32);
                nc_dev_memcpy(&wa, &sm_W[(w_row * 16 + l16) * 72 + kk], 32);
                fc = nc_hip_wmma_bf16(wa, xb, fc);
            }
            __syncthreads();
        }

        const int gc = w_col * 16 + l16;
        if (gc < m) {
            const size_t prow = (size_t) sh_pairs[gc] * (size_t) n_out;
            const float  wtv  = sh_wt[gc];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gr = row0 + w_row * 16 + nc_hip_wmma_row(i, hi);
                if (gr < n_out) { slot_out[prow + gr] = wtv * fc[i]; }
            }
        }
        if (c0 + 32 < p1) { __syncthreads(); }
    }
}

// RDNA3/3.5 BF16 WMMA grouped MXFP4 MoE down-projection reading BF16 activations directly from moe_up.
__global__ void moe_down_slot_mxfp4_grouped_wmma_kernel(const uint8_t * __restrict__ W,
                                                        const uint8_t * const * __restrict__ table,
                                                        uint64_t expert_stride, int n_in, int n_out,
                                                        const int32_t * __restrict__ uniq_eids,
                                                        const int32_t * __restrict__ exp_off,
                                                        const int32_t * __restrict__ sorted_pairs,
                                                        const int32_t * __restrict__ d_n_uniq,
                                                        const float * __restrict__ wts,
                                                        const short * __restrict__ x_bf16,
                                                        float * __restrict__ slot_out) {
    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int row0 = (int) blockIdx.x * 64;
    if (row0 >= n_out) { return; }

    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }

    __shared__ alignas(16) short sm_W[64 * 40];
    __shared__ alignas(16) short sm_X[32 * 40];
    __shared__ int32_t           sm_pairs[32];
    __shared__ float             sm_wts[32];

    const int tid    = (int) threadIdx.x;
    const int w_row  = tid >> 5;
    const int lane   = tid & 31;
    const int l16    = lane & 15;
    const int hi     = lane >> 4;
    const int nb     = n_in >> 5;
    const int p0     = exp_off[u];
    const int p1     = exp_off[u + 1];
    const int rr     = tid >> 1;
    const int half_b = tid & 1;
    const int gr_ld  = row0 + rr;
    const bool ok_r  = (gr_ld < n_out);
    const uint8_t * row_w = ok_r ? (exp_base + (size_t) gr_ld * (size_t) nb * 17u) : nullptr;

    for (int c0 = p0; c0 < p1; c0 += 32) {
        const int  m      = (p1 - c0 < 32) ? (p1 - c0) : 32;
        const bool has_c1 = (m > 16);
        if (tid < m) {
            const int pr  = sorted_pairs[c0 + tid];
            sm_pairs[tid] = pr;
            sm_wts[tid]   = wts[pr];
        }
        __syncthreads();

        nc_hip_f8v fc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        nc_hip_f8v fc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const int n_u4 = (has_c1 ? 32 : 16) * 4;

        uint8_t  cur_c = 0;
        uint32_t cur_w0 = 0, cur_w1 = 0;
        if (ok_r && nb > 0) {
            cur_c = __ldg(row_w);
            nc_dev_memcpy(&cur_w0, row_w + 1 + half_b * 8, 4);
            nc_dev_memcpy(&cur_w1, row_w + 5 + half_b * 8, 4);
        }

        for (int b = 0; b < nb; ++b) {
            short * w_lo = &sm_W[rr * 40 + half_b * 8];
            short * w_hi = &sm_W[rr * 40 + 16 + half_b * 8];
            if (ok_r) {
                nc_hip_mxfp4_unpack_8b_to_bf16(cur_w0, cur_w1, cur_c, w_lo, w_hi);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) { w_lo[i] = 0; w_hi[i] = 0; }
            }

            for (int e = tid; e < n_u4; e += 128) {
                const int tt = e >> 2;
                const int c4 = e & 3;
                uint4 * dst4 = reinterpret_cast<uint4 *>(&sm_X[tt * 40 + c4 * 8]);
                if (tt < m) {
                    const int pair = sm_pairs[tt];
                    *dst4 = reinterpret_cast<const uint4 *>(
                        x_bf16 + (size_t) pair * (size_t) n_in + (size_t) b * 32u)[c4];
                } else {
                    *dst4 = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();

            if (ok_r && b + 1 < nb) {
                const uint8_t * nblk = row_w + (size_t) (b + 1) * 17u;
                cur_c = __ldg(nblk);
                nc_dev_memcpy(&cur_w0, nblk + 1 + half_b * 8, 4);
                nc_dev_memcpy(&cur_w1, nblk + 5 + half_b * 8, 4);
            }

            #pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                nc_hip_bf16v av, b0;
                nc_dev_memcpy(&av, &sm_W[(w_row * 16 + l16) * 40 + kk], 32);
                nc_dev_memcpy(&b0, &sm_X[l16 * 40 + kk], 32);
                fc0 = nc_hip_wmma_bf16(av, b0, fc0);
                if (has_c1) {
                    nc_hip_bf16v b1;
                    nc_dev_memcpy(&b1, &sm_X[(16 + l16) * 40 + kk], 32);
                    fc1 = nc_hip_wmma_bf16(av, b1, fc1);
                }
            }
            __syncthreads();
        }

        if (l16 < m) {
            const int   pair0 = sm_pairs[l16];
            const float wt0   = sm_wts[l16];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gr = row0 + w_row * 16 + nc_hip_wmma_row(i, hi);
                if (gr < n_out) {
                    slot_out[(size_t) pair0 * (size_t) n_out + (size_t) gr] = wt0 * fc0[i];
                }
            }
        }
        if (has_c1 && (16 + l16) < m) {
            const int   pair1 = sm_pairs[16 + l16];
            const float wt1   = sm_wts[16 + l16];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gr = row0 + w_row * 16 + nc_hip_wmma_row(i, hi);
                if (gr < n_out) {
                    slot_out[(size_t) pair1 * (size_t) n_out + (size_t) gr] = wt1 * fc1[i];
                }
            }
        }
        if (c0 + 32 < p1) { __syncthreads(); }
    }
}
#endif

static constexpr int kMqaSplits = 16;

// Coalesced batched DSA indexer score kernel for Id == 128 (all 3 KV modes: F32, F16, Q8_0).
// Loads idx_k[n] ONCE per warp across all Ih heads and all T tokens in the batch.
__global__ void indexer_scores_fast_128_kernel(const float * __restrict__ idx_q, const float * __restrict__ idx_w,
                                               const uint8_t * __restrict__ idx_k_cache, float * __restrict__ scores,
                                               int score_stride, int T, int n_vis_base, int t_base, int Ih, int mode,
                                               const int64_t * __restrict__ d_pos0 = nullptr) {
    extern __shared__ float sh[];
    float * sh_q = sh;
    float * sh_w = sh_q + (size_t) T * (size_t) Ih * 128u;
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q_tot = T * Ih * 128;
    for (int i = tid; i < q_tot; i += (int) blockDim.x) { sh_q[i] = idx_q[i]; }
    const int w_tot = T * Ih;
    for (int i = tid; i < w_tot; i += (int) blockDim.x) { sh_w[i] = idx_w[i]; }
    __syncthreads();

    const int n_vis0   = d_pos0 ? (int) (*d_pos0 + t_base + 1) : n_vis_base;
    const int n_vis_mx = n_vis0 + T - 1;
    const int m        = kv_effective_mode(mode, 128);
    const int n_warps  = (int) blockDim.x >> 5;
    const int wid      = (int) blockIdx.x * n_warps + warp;
    const int stride   = (int) gridDim.x * n_warps;

    for (int n = wid; n < n_vis_mx; n += stride) {
        float k0, k1, k2, k3;
        if (m == 1) {
            const uint2 raw = reinterpret_cast<const uint2 *>(idx_k_cache + (size_t) n * 256u)[lane];
            const __half2 * h2 = reinterpret_cast<const __half2 *>(&raw);
            const float2 f0 = __half22float2(h2[0]);
            const float2 f1 = __half22float2(h2[1]);
            k0 = f0.x; k1 = f0.y; k2 = f1.x; k3 = f1.y;
        } else if (m == 0) {
            const float4 f4 = reinterpret_cast<const float4 *>(idx_k_cache + (size_t) n * 512u)[lane];
            k0 = f4.x; k1 = f4.y; k2 = f4.z; k3 = f4.w;
        } else {
            const int b = lane >> 3;
            const int off = (lane & 7) * 4;
            const uint8_t * blk = idx_k_cache + (size_t) n * 136u + (size_t) b * 34u;
            const float d = nc_load_f16(blk);
            const int8_t * q = reinterpret_cast<const int8_t *>(blk + 2) + off;
            k0 = d * (float) q[0]; k1 = d * (float) q[1]; k2 = d * (float) q[2]; k3 = d * (float) q[3];
        }
        for (int t = 0; t < T; ++t) {
            if (n < n_vis0 + t) {
                float sc = 0.0f;
                for (int h = 0; h < Ih; ++h) {
                    const float4 q4 = reinterpret_cast<const float4 *>(sh_q + (size_t) (t * Ih + h) * 128u)[lane];
                    float dot = q4.x * k0 + q4.y * k1 + q4.z * k2 + q4.w * k3;
                    dot = nc_warp_sum(dot);
                    if (lane == 0 && dot > 0.0f) { sc += sh_w[t * Ih + h] * dot; }
                }
                if (lane == 0) { scores[(size_t) t * (size_t) score_stride + (size_t) n] = sc; }
            }
        }
    }
}

// Tensor Core WMMA DSA indexer score kernel for prefill (Id == 128, Ih == 4, mode == 1 F16 KV, T >= 16).
// 64 keys x 64 query rows (16 tokens x 4 heads), 256 threads (8 warps, 4x2), 2 WMMA 16x16 tiles/warp.
// Reads each cached idx_k once per 16 tokens and computes ReLU(q*k)*w fused in the epilogue.
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
__global__ void indexer_scores_wmma_128_f16_kernel(const float * __restrict__ idx_q, const float * __restrict__ idx_w,
                                                   const uint8_t * __restrict__ idx_k_cache, float * __restrict__ scores,
                                                   int score_stride, int T, int n_vis_base) {
    using namespace nvcuda;
    __shared__ union {
        struct {
            __half K[64 * 40];
            __half Q[64 * 40];
        } ab;
        float C[8 * 256];
    } sm;
    __shared__ float s_w[16 * 4];

    const int n0   = (int) blockIdx.x * 64;
    const int t0   = (int) blockIdx.y * 16;
    const int m_t  = (T - t0 < 16) ? (T - t0) : 16;
    const int n_mx = n_vis_base + t0 + m_t - 1;
    if (n0 >= n_mx) { return; }

    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int w_row = warp & 3;   // 0..3 -> 4x16 = 64 keys
    const int w_col = warp >> 2;  // 0..1 -> 2x32 = 64 query rows (16 tokens x 4 heads)

    if (tid < 64) {
        const int dt = tid >> 2;
        const int h  = tid & 3;
        s_w[tid] = (dt < m_t) ? idx_w[(size_t) (t0 + dt) * 4u + (size_t) h] : 0.0f;
    }

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0, fb1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float>                fc0, fc1;
    wmma::fill_fragment(fc0, 0.0f);
    wmma::fill_fragment(fc1, 0.0f);

    const int q_rows = m_t * 4;
    for (int b = 0; b < 4; ++b) {
        // 256 threads load 64 keys x 32 half (1 uint4 each)
        {
            const int kr = tid >> 2;
            const int c8 = (tid & 3) * 8;
            const int gn = n0 + kr;
            const uint4 kv = (gn < n_mx)
                ? __ldg(reinterpret_cast<const uint4 *>(idx_k_cache + (size_t) gn * 256u + (size_t) (b * 32 + c8) * 2u))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4 *>(sm.ab.K + kr * 40 + c8) = kv;
        }
        // 256 threads load 64 query rows x 32 float -> half (2 float4 -> 1 uint4 each)
        {
            const int qr = tid >> 2;
            const int c8 = (tid & 3) * 8;
            uint4 * dst4 = reinterpret_cast<uint4 *>(sm.ab.Q + qr * 40 + c8);
            if (qr < q_rows) {
                const float * qp = idx_q + (size_t) (t0 * 4 + qr) * 128u + (size_t) (b * 32 + c8);
                const float4 f0 = __ldg(reinterpret_cast<const float4 *>(qp));
                const float4 f1 = __ldg(reinterpret_cast<const float4 *>(qp + 4));
                __half2 h[4];
                h[0] = __float22half2_rn(make_float2(f0.x, f0.y));
                h[1] = __float22half2_rn(make_float2(f0.z, f0.w));
                h[2] = __float22half2_rn(make_float2(f1.x, f1.y));
                h[3] = __float22half2_rn(make_float2(f1.z, f1.w));
                *dst4 = *reinterpret_cast<const uint4 *>(h);
            } else {
                *dst4 = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            wmma::load_matrix_sync(fa, sm.ab.K + w_row * 16 * 40 + kk, 40);
            wmma::load_matrix_sync(fb0, sm.ab.Q + (w_col * 32 + 0) * 40 + kk, 40);
            wmma::load_matrix_sync(fb1, sm.ab.Q + (w_col * 32 + 16) * 40 + kk, 40);
            wmma::mma_sync(fc0, fa, fb0, fc0);
            wmma::mma_sync(fc1, fa, fb1, fc1);
        }
        __syncthreads();
    }

    float * warp_C = sm.C + warp * 256;
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        wmma::store_matrix_sync(warp_C, (sub == 0) ? fc0 : fc1, 16, wmma::mem_row_major);
        __syncwarp();
        // 16 keys x 4 tokens (each token has 4 consecutive head columns) = 64 (key, token) outputs per warp
        for (int e = lane; e < 64; e += 32) {
            const int kr  = e >> 2;
            const int dt  = w_col * 8 + sub * 4 + (e & 3);
            const int gn  = n0 + w_row * 16 + kr;
            const int tok = t0 + dt;
            if (dt < m_t && gn < n_vis_base + tok) {
                const float * d4 = warp_C + kr * 16 + (e & 3) * 4;
                const float * w4 = s_w + dt * 4;
                float sc = 0.0f;
                if (d4[0] > 0.0f) { sc += w4[0] * d4[0]; }
                if (d4[1] > 0.0f) { sc += w4[1] * d4[1]; }
                if (d4[2] > 0.0f) { sc += w4[2] * d4[2]; }
                if (d4[3] > 0.0f) { sc += w4[3] * d4[3]; }
                scores[(size_t) tok * (size_t) score_stride + (size_t) gn] = sc;
            }
        }
        __syncwarp();
    }
}
#elif defined(MAYA_USE_HIP) && defined(MAYA_HAS_WMMA) && MAYA_HAS_WMMA
__global__ void indexer_scores_wmma_128_f16_kernel(const float * __restrict__ idx_q, const float * __restrict__ idx_w,
                                                   const uint8_t * __restrict__ idx_k_cache, float * __restrict__ scores,
                                                   int score_stride, int T, int n_vis_base) {
    __shared__ union {
        struct {
            _Float16 K[64 * 40];
            _Float16 Q[64 * 40];
        } ab;
        float C[8 * 256];
    } sm;
    __shared__ float s_w[16 * 4];

    const int n0   = (int) blockIdx.x * 64;
    const int t0   = (int) blockIdx.y * 16;
    const int m_t  = (T - t0 < 16) ? (T - t0) : 16;
    const int n_mx = n_vis_base + t0 + m_t - 1;
    if (n0 >= n_mx) { return; }

    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int hi    = lane >> 4;
    const int w_row = warp & 3;
    const int w_col = warp >> 2;

    if (tid < 64) {
        const int dt = tid >> 2;
        const int h  = tid & 3;
        s_w[tid] = (dt < m_t) ? idx_w[(size_t) (t0 + dt) * 4u + (size_t) h] : 0.0f;
    }

    nc_hip_f8v fc0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    nc_hip_f8v fc1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int q_rows = m_t * 4;
    for (int b = 0; b < 4; ++b) {
        {
            const int kr = tid >> 2;
            const int c8 = (tid & 3) * 8;
            const int gn = n0 + kr;
            const uint4 kv = (gn < n_mx)
                ? __ldg(reinterpret_cast<const uint4 *>(idx_k_cache + (size_t) gn * 256u + (size_t) (b * 32 + c8) * 2u))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4 *>(sm.ab.K + kr * 40 + c8) = kv;
        }
        {
            const int qr = tid >> 2;
            const int c8 = (tid & 3) * 8;
            _Float16 * dst = sm.ab.Q + qr * 40 + c8;
            if (qr < q_rows) {
                const float * qp = idx_q + (size_t) (t0 * 4 + qr) * 128u + (size_t) (b * 32 + c8);
                #pragma unroll
                for (int j = 0; j < 8; ++j) { dst[j] = (_Float16) qp[j]; }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) { dst[j] = (_Float16) 0.0f; }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            nc_hip_h16v av, b0v, b1v;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                av[i]  = sm.ab.K[(w_row * 16 + l16) * 40 + kk + i];
                b0v[i] = sm.ab.Q[(w_col * 32 + 0  + l16) * 40 + kk + i];
                b1v[i] = sm.ab.Q[(w_col * 32 + 16 + l16) * 40 + kk + i];
            }
            fc0 = nc_hip_wmma_f16(av, b0v, fc0);
            fc1 = nc_hip_wmma_f16(av, b1v, fc1);
        }
        __syncthreads();
    }

    float * warp_C = sm.C + warp * 256;
    #pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const nc_hip_f8v fc = (sub == 0) ? fc0 : fc1;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            warp_C[nc_hip_wmma_row(i, hi) * 16 + l16] = fc[i];
        }
        __syncwarp();
        for (int e = lane; e < 64; e += 32) {
            const int kr  = e >> 2;
            const int dt  = w_col * 8 + sub * 4 + (e & 3);
            const int gn  = n0 + w_row * 16 + kr;
            const int tok = t0 + dt;
            if (dt < m_t && gn < n_vis_base + tok) {
                const float * d4 = warp_C + kr * 16 + (e & 3) * 4;
                const float * w4 = s_w + dt * 4;
                float sc = 0.0f;
                if (d4[0] > 0.0f) { sc += w4[0] * d4[0]; }
                if (d4[1] > 0.0f) { sc += w4[1] * d4[1]; }
                if (d4[2] > 0.0f) { sc += w4[2] * d4[2]; }
                if (d4[3] > 0.0f) { sc += w4[3] * d4[3]; }
                scores[(size_t) tok * (size_t) score_stride + (size_t) gn] = sc;
            }
        }
        __syncwarp();
    }
}
#endif

// Batched 3-pass (11/11/10-bit) radix top-k across grid.y = T tokens in parallel (512 threads/block).
// Exact pivot + lock-free warp-aggregated gt gather + exact lowest-index tie-break for eq.
__global__ void indexer_topk_batched_kernel(const float * __restrict__ scores, int score_stride,
                                            int n_vis_base, int t_base, int n_sel, int32_t * __restrict__ sel,
                                            const int64_t * __restrict__ d_pos0 = nullptr) {
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t s_warp_cnt[16];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_gt_count;
    __shared__ uint32_t s_eq_count;

    const int t     = (int) blockIdx.y;
    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const float * s_in = scores + (size_t) t * (size_t) score_stride;
    int32_t * sel_out  = sel + (size_t) t * (size_t) n_sel;
    const int n_vis    = d_pos0 ? (int) (*d_pos0 + t_base + t + 1) : (n_vis_base + t);

    if (n_vis <= n_sel) {
        for (int i = tid; i < n_vis; i += 512) { sel_out[i] = (int32_t) i; }
        return;
    }
    if (tid == 0) {
        s_prefix = 0u;
        s_rem    = (uint32_t) n_sel;
    }
    __syncthreads();

    const int      shifts[3]    = { 21, 10, 0 };
    const int      nbins_arr[3] = { 2048, 2048, 1024 };
    const uint32_t bmasks[3]    = { 2047u, 2047u, 1023u };
    const uint32_t pmasks[3]    = { 0u, 0xffe00000u, 0xfffffc00u };

    const int n4 = n_vis >> 2;
    const float4 * s4 = reinterpret_cast<const float4 *>(s_in);

    for (int pass = 0; pass < 3; ++pass) {
        const int      shift    = shifts[pass];
        const int      n_bins   = nbins_arr[pass];
        const uint32_t bin_mask = bmasks[pass];
        const uint32_t pfx_mask = pmasks[pass];
        const uint32_t pfx      = s_prefix;

        for (int b = tid; b < n_bins; b += 512) { hist[b] = 0u; }
        __syncthreads();

        for (int i4 = tid; i4 < n4; i4 += 512) {
            const float4 v = s4[i4];
            const uint32_t o0 = nc_float_to_ord(v.x);
            const uint32_t o1 = nc_float_to_ord(v.y);
            const uint32_t o2 = nc_float_to_ord(v.z);
            const uint32_t o3 = nc_float_to_ord(v.w);
            if ((o0 & pfx_mask) == pfx) { atomicAdd(&hist[(o0 >> shift) & bin_mask], 1u); }
            if ((o1 & pfx_mask) == pfx) { atomicAdd(&hist[(o1 >> shift) & bin_mask], 1u); }
            if ((o2 & pfx_mask) == pfx) { atomicAdd(&hist[(o2 >> shift) & bin_mask], 1u); }
            if ((o3 & pfx_mask) == pfx) { atomicAdd(&hist[(o3 >> shift) & bin_mask], 1u); }
        }
        for (int i = (n4 << 2) + tid; i < n_vis; i += 512) {
            const uint32_t o = nc_float_to_ord(s_in[i]);
            if ((o & pfx_mask) == pfx) { atomicAdd(&hist[(o >> shift) & bin_mask], 1u); }
        }
        __syncthreads();

        const int base_d = tid * 4;
        uint32_t v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u;
        if (base_d < n_bins) {
            v0 = hist[n_bins - 1 - base_d];
            v1 = hist[n_bins - 2 - base_d];
            v2 = hist[n_bins - 3 - base_d];
            v3 = hist[n_bins - 4 - base_d];
        }
        const uint32_t vsum = v0 + v1 + v2 + v3;
        uint32_t inc = vsum;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t v = __shfl_up_sync(0xffffffffu, inc, off);
            if (lane >= off) { inc += v; }
        }
        if (lane == 31) { s_warp_cnt[warp] = inc; }
        __syncthreads();
        if (warp == 0) {
            uint32_t wt = (lane < 16) ? s_warp_cnt[lane] : 0u;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const uint32_t v = __shfl_up_sync(0xffffffffu, wt, off);
                if (lane >= off) { wt += v; }
            }
            if (lane < 16) { s_warp_cnt[lane] = wt; }
        }
        __syncthreads();

        const uint32_t warp_base = (warp > 0) ? s_warp_cnt[warp - 1] : 0u;
        uint32_t cur = warp_base + inc - vsum;
        const uint32_t rem = s_rem;
        if (base_d < n_bins) {
            const uint32_t vals[4] = { v0, v1, v2, v3 };
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t nxt = cur + vals[k];
                if (cur < rem && nxt >= rem) {
                    s_prefix = pfx | ((uint32_t) (n_bins - 1 - (base_d + k)) << shift);
                    s_rem    = rem - cur;
                }
                cur = nxt;
            }
        }
        __syncthreads();
    }

    const uint32_t pivot = s_prefix;
    if (tid == 0) { s_gt_count = 0u; s_eq_count = 0u; }
    __syncthreads();

    const int n_chunks = (n_vis + 511) >> 9;
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int i = (ch << 9) + tid;
        const bool is_gt = (i < n_vis) && (nc_float_to_ord(s_in[i]) > pivot);
        const uint32_t m = __ballot_sync(0xffffffffu, is_gt);
        const uint32_t w_cnt = (uint32_t) __popc(m);
        const uint32_t w_off = (uint32_t) __popc(m & ((1u << lane) - 1u));
        if (lane == 0) { s_warp_cnt[warp] = w_cnt; }
        __syncthreads();
        if (warp == 0) {
            const uint32_t wt = (lane < 16) ? s_warp_cnt[lane] : 0u;
            uint32_t inc = wt;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const uint32_t v = __shfl_up_sync(0xffffffffu, inc, off);
                if (lane >= off) { inc += v; }
            }
            if (lane < 16) { s_warp_cnt[lane] = inc - wt; }
            if (lane == 15) {
                s_prefix = s_gt_count;
                s_gt_count += inc;
            }
        }
        __syncthreads();
        if (is_gt) {
            sel_out[s_prefix + s_warp_cnt[warp] + w_off] = (int32_t) i;
        }
        __syncthreads();
    }

    const uint32_t gt_tot = s_gt_count;
    if ((int) gt_tot >= n_sel) { return; }
    const uint32_t eq_need = (uint32_t) n_sel - gt_tot;
    for (int ch = 0; ch < n_chunks; ++ch) {
        if (s_eq_count >= eq_need) { break; }
        const int i = (ch << 9) + tid;
        const bool is_eq = (i < n_vis) && (nc_float_to_ord(s_in[i]) == pivot);
        const uint32_t m = __ballot_sync(0xffffffffu, is_eq);
        const uint32_t w_cnt = (uint32_t) __popc(m);
        const uint32_t w_off = (uint32_t) __popc(m & ((1u << lane) - 1u));
        if (lane == 0) { s_warp_cnt[warp] = w_cnt; }
        __syncthreads();
        if (warp == 0) {
            const uint32_t wt = (lane < 16) ? s_warp_cnt[lane] : 0u;
            uint32_t inc = wt;
            #pragma unroll
            for (int off = 1; off < 16; off <<= 1) {
                const uint32_t v = __shfl_up_sync(0xffffffffu, inc, off);
                if (lane >= off) { inc += v; }
            }
            if (lane < 16) { s_warp_cnt[lane] = inc - wt; }
            if (lane == 15) {
                s_prefix = s_eq_count;
                s_eq_count += inc;
            }
        }
        __syncthreads();
        if (is_eq) {
            const uint32_t pos = s_prefix + s_warp_cnt[warp] + w_off;
            if (pos < eq_need) {
                sel_out[gt_tot + pos] = (int32_t) i;
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void nc_load_kv_256_lane8(const uint8_t * cache, int m, int64_t key, int lane, float out[8]) {
    if (m == 1) {
        const uint4 raw = reinterpret_cast<const uint4 *>(cache + (size_t) key * 512u)[lane];
        const __half2 * h2 = reinterpret_cast<const __half2 *>(&raw);
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float2 f2 = __half22float2(h2[e]);
            out[2 * e]     = f2.x;
            out[2 * e + 1] = f2.y;
        }
    } else if (m == 0) {
        const float4 * p4 = reinterpret_cast<const float4 *>(cache + (size_t) key * 1024u);
        const float4 a = p4[lane * 2];
        const float4 b = p4[lane * 2 + 1];
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
        out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
    } else {
        const int b = lane >> 2;
        const int off = (lane & 3) * 8;
        const uint8_t * blk = cache + (size_t) key * 272u + (size_t) b * 34u;
        const float d = nc_load_f16(blk);
        const int8_t * q = reinterpret_cast<const int8_t *>(blk + 2) + off;
        #pragma unroll
        for (int e = 0; e < 8; ++e) { out[e] = d * (float) q[e]; }
    }
}

// Fused Split-K (or single-pass NOSPLIT for prefill tb >= 16) MQA FlashDecoding kernel for D == 256, Vd == 256.
// Grid: dim3(NOSPLIT ? 1 : kMqaSplits, T, (H + 3) / 4), Block: 128 threads (4 warps).
// Shares each coalesced 16B K/V load across up to 4 query heads with online softmax in registers.
template <bool NOSPLIT = false>
__global__ void mqa_splitk_256_kernel(const float * __restrict__ q, const uint8_t * __restrict__ k_cache,
                                      const uint8_t * __restrict__ v_cache, const int32_t * __restrict__ sel,
                                      float * __restrict__ part_o, float * __restrict__ part_ml,
                                      int H, int topk, float scale, int mode, int n_vis_base, int t_base,
                                      const int64_t * __restrict__ d_pos0 = nullptr) {
    __shared__ float sh_buf[4 * 256];
    __shared__ float sh_m[4];
    __shared__ float sh_l[4];

    const int sp   = NOSPLIT ? 0 : (int) blockIdx.x;
    const int t    = (int) blockIdx.y;
    const int h0   = (int) blockIdx.z * 4;
    const int hc   = (H - h0 < 4) ? (H - h0) : 4;
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n_vis = d_pos0 ? (int) (*d_pos0 + t_base + t + 1) : (n_vis_base + t);
    const int n_sel = (n_vis < topk) ? n_vis : topk;
    const int j_beg = NOSPLIT ? 0 : ((sp * n_sel) / kMqaSplits);
    const int j_end = NOSPLIT ? n_sel : (((sp + 1) * n_sel) / kMqaSplits);

    if (j_beg >= j_end) {
        if (!NOSPLIT && tid < hc) {
            const size_t idx = (size_t) (t * H + (h0 + tid)) * (size_t) kMqaSplits + (size_t) sp;
            part_ml[idx * 2u + 0u] = -3.402823466e+38f;
            part_ml[idx * 2u + 1u] = 0.0f;
        }
        return;
    }

    // Load Q[t, h0..h0+hc-1, 0..255] into sh_buf[0..hc-1][0..255]
    const float * qt = q + (size_t) (t * H + h0) * 256u;
    const int q_tot4 = (hc * 256) >> 2;
    const float4 * qt4 = reinterpret_cast<const float4 *>(qt);
    float4 * sh4 = reinterpret_cast<float4 *>(sh_buf);
    for (int i = tid; i < q_tot4; i += 128) { sh4[i] = qt4[i]; }
    __syncthreads();

    float mx[4]   = { -3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f };
    float lsum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float acc[4][8];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) { acc[h][e] = 0.0f; }
    }

    const int m = kv_effective_mode(mode, 256);
    const int32_t * sel_t = sel ? (sel + (size_t) t * (size_t) topk) : nullptr;

    for (int j = j_beg + warp; j < j_end; j += 4) {
        const int64_t key = sel_t ? (int64_t) sel_t[j] : (int64_t) j;
        float kv[8];
        nc_load_kv_256_lane8(k_cache, m, key, lane, kv);

        float sc[4];
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            if (h < hc) {
                const float4 * qh4 = reinterpret_cast<const float4 *>(sh_buf + (size_t) h * 256u);
                const float4 q0 = qh4[lane * 2];
                const float4 q1 = qh4[lane * 2 + 1];
                float d = q0.x * kv[0] + q0.y * kv[1] + q0.z * kv[2] + q0.w * kv[3]
                        + q1.x * kv[4] + q1.y * kv[5] + q1.z * kv[6] + q1.w * kv[7];
                sc[h] = nc_warp_sum(d) * scale;
            }
        }

        float vv[8];
        nc_load_kv_256_lane8(v_cache, m, key, lane, vv);

        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            if (h < hc) {
                const float s = sc[h];
                if (lsum[h] == 0.0f) {
                    mx[h]   = s;
                    lsum[h] = 1.0f;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) { acc[h][e] = vv[e]; }
                } else if (s > mx[h]) {
                    const float alpha = expf(mx[h] - s);
                    lsum[h] = lsum[h] * alpha + 1.0f;
                    mx[h]   = s;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) { acc[h][e] = acc[h][e] * alpha + vv[e]; }
                } else {
                    const float w = expf(s - mx[h]);
                    lsum[h] += w;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) { acc[h][e] += w * vv[e]; }
                }
            }
        }
    }
    __syncthreads();

    // Merge the 4 warps' online softmax states into one partial per head
    for (int h = 0; h < hc; ++h) {
        if (lane == 0) {
            sh_m[warp] = mx[h];
            sh_l[warp] = lsum[h];
        }
        float4 * dst4 = reinterpret_cast<float4 *>(sh_buf + (size_t) warp * 256u);
        dst4[lane * 2]     = make_float4(acc[h][0], acc[h][1], acc[h][2], acc[h][3]);
        dst4[lane * 2 + 1] = make_float4(acc[h][4], acc[h][5], acc[h][6], acc[h][7]);
        __syncthreads();

        float bm = -3.402823466e+38f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sh_l[w] > 0.0f && sh_m[w] > bm) { bm = sh_m[w]; }
        }
        float ww[4];
        float bl = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            ww[w] = (sh_l[w] > 0.0f) ? expf(sh_m[w] - bm) : 0.0f;
            bl += sh_l[w] * ww[w];
        }
        const int d0 = tid;
        const int d1 = tid + 128;
        const float v0 = ww[0] * sh_buf[d0] + ww[1] * sh_buf[256 + d0]
                       + ww[2] * sh_buf[512 + d0] + ww[3] * sh_buf[768 + d0];
        const float v1 = ww[0] * sh_buf[d1] + ww[1] * sh_buf[256 + d1]
                       + ww[2] * sh_buf[512 + d1] + ww[3] * sh_buf[768 + d1];
        if (NOSPLIT) {
            const float inv = (bl > 0.0f) ? (1.0f / bl) : 0.0f;
            float * dst = part_o + (size_t) (t * H + (h0 + h)) * 256u;
            dst[d0] = v0 * inv;
            dst[d1] = v1 * inv;
        } else {
            const size_t idx = (size_t) (t * H + (h0 + h)) * (size_t) kMqaSplits + (size_t) sp;
            float * po = part_o + idx * 256u;
            po[d0] = v0;
            po[d1] = v1;
            if (tid == 0) {
                part_ml[idx * 2u + 0u] = bm;
                part_ml[idx * 2u + 1u] = bl;
            }
        }
        __syncthreads();
    }
}

#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
// Volta+ FP16 Tensor Core dense causal MQA FlashAttention for prefill (D == 256, Vd == 256, mode == 1 FP16 KV).
// Flattens (t, h) -> q_idx = t * H + h into 32-query CTAs (100% query occupancy for any H_loc: 5, 6, 8, 16)
// against BKV=64 K/V tiles, cutting K/V HBM2 reads by 16-32x and running Q*K^T & P*V on FP16 WMMA Tensor Cores.
__global__ __launch_bounds__(256, 2) void mqa_flash_prefill_256_wmma_kernel(
    const float * __restrict__ q, const uint8_t * __restrict__ k_cache, const uint8_t * __restrict__ v_cache,
    float * __restrict__ out, int H, int tb, float scale, int n_vis_base) {
    using namespace nvcuda;
    __shared__ __align__(16) __half sh_Q[32 * 264];   // 16,896 B
    __shared__ __align__(16) __half sh_KV[64 * 72];   //  9,216 B (64 keys x 64 dims slice)
    __shared__ __align__(16) float  sh_S[32 * 64];    //  8,192 B (also 8 x 256 warp store buffer for dO)
    __shared__ __align__(16) __half sh_P[32 * 72];    //  4,608 B
    __shared__ float s_qsc[32];
    __shared__ int   s_nvis[32];
    __shared__ float s_m[32];
    __shared__ float s_l[32];
    __shared__ float s_alpha[32];

    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int q_base  = (int) blockIdx.x * 32;
    const int n_q_tot = tb * H;
    if (q_base >= n_q_tot) { return; }

    // 1. Load & per-row scale 32 Q rows [256] into sh_Q (each warp handles 4 query rows, STS.128)
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int r    = warp * 4 + u;
        const int qidx = q_base + r;
        if (qidx < n_q_tot) {
            const float4 * qp = reinterpret_cast<const float4 *>(q + (size_t) qidx * 256u);
            const float4 a = __ldg(&qp[lane * 2]);
            const float4 b = __ldg(&qp[lane * 2 + 1]);
            float mx = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)), fmaxf(fabsf(b.z), fabsf(b.w))));
            mx = nc_warp_max(mx);
            const float sc     = (mx > 1e-6f) ? (mx * (1.0f / 16.0f)) : 1.0f;
            const float inv_sc = 1.0f / sc;
            alignas(16) __half2 h[4];
            h[0] = __floats2half2_rn(a.x * inv_sc, a.y * inv_sc);
            h[1] = __floats2half2_rn(a.z * inv_sc, a.w * inv_sc);
            h[2] = __floats2half2_rn(b.x * inv_sc, b.y * inv_sc);
            h[3] = __floats2half2_rn(b.z * inv_sc, b.w * inv_sc);
            *reinterpret_cast<uint4 *>(sh_Q + r * 264 + lane * 8) = *reinterpret_cast<const uint4 *>(h);
            if (lane == 0) {
                const int t_r = qidx / H;
                s_qsc[r]  = sc * scale;
                s_nvis[r] = n_vis_base + t_r;
                s_m[r]    = -3.402823466e+38f;
                s_l[r]    = 0.0f;
                s_alpha[r] = 1.0f;
            }
        } else {
            *reinterpret_cast<uint4 *>(sh_Q + r * 264 + lane * 8) = make_uint4(0u, 0u, 0u, 0u);
            if (lane == 0) {
                s_qsc[r]  = 0.0f;
                s_nvis[r] = 0;
                s_m[r]    = -3.402823466e+38f;
                s_l[r]    = 0.0f;
                s_alpha[r] = 1.0f;
            }
        }
    }
    __syncthreads();

    const int last_q    = (q_base + 31 < n_q_tot) ? (q_base + 31) : (n_q_tot - 1);
    const int max_n_vis = n_vis_base + (last_q / H);

    const __half * k_h = reinterpret_cast<const __half *>(k_cache);
    const __half * v_h = reinterpret_cast<const __half *>(v_cache);

    const int w_q = warp >> 2;   // 0..1 -> 2x16 = 32 queries
    const int w_c = warp & 3;    // 0..3 -> 4x16 = 64 keys (for S) or 64 dims slice (for dO)
    const int lr_kv = tid >> 3;       // 0..31
    const int lc_kv = (tid & 7) << 3; // 0, 8, ..., 56

    float o_acc[4][8];
    #pragma unroll
    for (int db = 0; db < 4; ++db) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) { o_acc[db][e] = 0.0f; }
    }

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb_k;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb_v;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float>                fs;

    for (int j0 = 0; j0 < max_n_vis; j0 += 64) {
        // 2. S[32][64] = Q[32][256] @ K[j0..j0+63, 0..255]^T
        wmma::fill_fragment(fs, 0.0f);
        #pragma unroll
        for (int db = 0; db < 4; ++db) {
            const int d_blk = db * 64;
            const int k0_g = j0 + lr_kv;
            const int k1_g = j0 + lr_kv + 32;
            *reinterpret_cast<uint4 *>(sh_KV + lr_kv * 72 + lc_kv) = (k0_g < max_n_vis)
                ? __ldg(reinterpret_cast<const uint4 *>(k_h + (size_t) k0_g * 256u + d_blk + lc_kv))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4 *>(sh_KV + (lr_kv + 32) * 72 + lc_kv) = (k1_g < max_n_vis)
                ? __ldg(reinterpret_cast<const uint4 *>(k_h + (size_t) k1_g * 256u + d_blk + lc_kv))
                : make_uint4(0u, 0u, 0u, 0u);
            __syncthreads();
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                wmma::load_matrix_sync(fa,   sh_Q  + w_q * 16 * 264 + d_blk + kk, 264);
                wmma::load_matrix_sync(fb_k, sh_KV + w_c * 16 * 72  + kk,         72);
                wmma::mma_sync(fs, fa, fb_k, fs);
            }
            __syncthreads();
        }
        wmma::store_matrix_sync(sh_S + w_q * 16 * 64 + w_c * 16, fs, 64, wmma::mem_row_major);
        __syncthreads();

        // 3. Online FP32 softmax + causal mask + sh_P[32][72] FP16
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int r  = warp * 4 + u;
            const int nv = s_nvis[r];
            if (j0 < nv) {
                const float qsc = s_qsc[r];
                const bool  m0  = (j0 + lane < nv);
                const bool  m1  = (j0 + 32 + lane < nv);
                const float v0  = m0 ? (sh_S[r * 64 + lane]      * qsc) : -3.402823466e+38f;
                const float v1  = m1 ? (sh_S[r * 64 + 32 + lane] * qsc) : -3.402823466e+38f;
                const float tmx = nc_warp_max(fmaxf(v0, v1));
                const float m_old = s_m[r];
                const float l_old = s_l[r];
                const float m_new = fmaxf(m_old, tmx);
                const float alpha = (l_old > 0.0f) ? expf(m_old - m_new) : 0.0f;
                const float p0    = m0 ? expf(v0 - m_new) : 0.0f;
                const float p1    = m1 ? expf(v1 - m_new) : 0.0f;
                const float tsum  = nc_warp_sum(p0 + p1);
                sh_P[r * 72 + lane]      = __float2half_rn(p0);
                sh_P[r * 72 + 32 + lane] = __float2half_rn(p1);
                if (lane == 0) {
                    s_m[r]     = m_new;
                    s_l[r]     = l_old * alpha + tsum;
                    s_alpha[r] = alpha;
                }
            } else {
                sh_P[r * 72 + lane]      = __float2half_rn(0.0f);
                sh_P[r * 72 + 32 + lane] = __float2half_rn(0.0f);
                if (lane == 0) { s_alpha[r] = 1.0f; }
            }
        }
        __syncthreads();

        // 4. dO = P[32][64] @ V[j0..j0+63, 0..255] in 4 slices of 64 dims, rescaling o_acc[db][0..7] in registers
        float * warp_C = sh_S + warp * 256;
        #pragma unroll
        for (int db = 0; db < 4; ++db) {
            const int d_blk = db * 64;
            const int k0_g = j0 + lr_kv;
            const int k1_g = j0 + lr_kv + 32;
            *reinterpret_cast<uint4 *>(sh_KV + lr_kv * 72 + lc_kv) = (k0_g < max_n_vis)
                ? __ldg(reinterpret_cast<const uint4 *>(v_h + (size_t) k0_g * 256u + d_blk + lc_kv))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4 *>(sh_KV + (lr_kv + 32) * 72 + lc_kv) = (k1_g < max_n_vis)
                ? __ldg(reinterpret_cast<const uint4 *>(v_h + (size_t) k1_g * 256u + d_blk + lc_kv))
                : make_uint4(0u, 0u, 0u, 0u);
            __syncthreads();

            wmma::fill_fragment(fs, 0.0f);
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                wmma::load_matrix_sync(fa,   sh_P  + w_q * 16 * 72 + kk,       72);
                wmma::load_matrix_sync(fb_v, sh_KV + kk * 72       + w_c * 16, 72);
                wmma::mma_sync(fs, fa, fb_v, fs);
            }
            wmma::store_matrix_sync(warp_C, fs, 16, wmma::mem_row_major);
            __syncwarp();
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int e  = lane + k * 32;
                const int lr = e >> 4;
                const int r  = w_q * 16 + lr;
                o_acc[db][k] = o_acc[db][k] * s_alpha[r] + warp_C[e];
            }
            __syncthreads();
        }
    }

    // 5. Finalize O / s_l[r] -> out[q_idx, 0..255]
    #pragma unroll
    for (int db = 0; db < 4; ++db) {
        const int d_base = db * 64 + w_c * 16;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int e    = lane + k * 32;
            const int lr   = e >> 4;
            const int lc   = e & 15;
            const int r    = w_q * 16 + lr;
            const int qidx = q_base + r;
            if (qidx < n_q_tot) {
                const float inv = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
                out[(size_t) qidx * 256u + (size_t) (d_base + lc)] = o_acc[db][k] * inv;
            }
        }
    }
}
#endif

__global__ void mqa_merge_256_kernel(const float * __restrict__ part_o, const float * __restrict__ part_ml,
                                     float * __restrict__ out, int H) {
    const int h   = (int) blockIdx.x;
    const int t   = (int) blockIdx.y;
    const int d   = (int) threadIdx.x;
    const size_t base = (size_t) (t * H + h) * (size_t) kMqaSplits;

    float ms[kMqaSplits], ls[kMqaSplits];
    float gmax = -3.402823466e+38f;
    #pragma unroll
    for (int s = 0; s < kMqaSplits; ++s) {
        const float m = part_ml[(base + (size_t) s) * 2u + 0u];
        const float l = part_ml[(base + (size_t) s) * 2u + 1u];
        ms[s] = m;
        ls[s] = l;
        if (l > 0.0f && m > gmax) { gmax = m; }
    }
    float gsum = 0.0f;
    float acc  = 0.0f;
    #pragma unroll
    for (int s = 0; s < kMqaSplits; ++s) {
        if (ls[s] > 0.0f) {
            const float w = expf(ms[s] - gmax);
            gsum += ls[s] * w;
            acc  += part_o[(base + (size_t) s) * 256u + (size_t) d] * w;
        }
    }
    out[(size_t) (t * H + h) * 256u + (size_t) d] = (gsum > 0.0f) ? (acc / gsum) : 0.0f;
}

__global__ void router_topk_256_kernel(const float * __restrict__ logits, const float * __restrict__ bias, int n_exp,
                                       int k, int bias_logit, float scale, int32_t * __restrict__ ids,
                                       float * __restrict__ wts) {
    // 1 block of 256 threads per token; supports n_exp <= 512.
    __shared__ float   s_wk[8], s_ws[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_best_id;
    const int t    = (int) blockIdx.x;
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float * lrow = logits + (size_t) t * n_exp;
    int32_t *     irow = ids + (size_t) t * k;
    float *       wrow = wts + (size_t) t * k;

    const int e0 = tid;
    const int e1 = tid + 256;
    float k0 = -3.402823466e+38f, s0 = 0.0f;
    float k1 = -3.402823466e+38f, s1 = 0.0f;
    if (e0 < n_exp) {
        const float x = lrow[e0];
        s0 = x >= 0.0f ? 1.0f / (1.0f + expf(-x)) : expf(x) / (1.0f + expf(x));
        k0 = (bias_logit ? x : s0) + bias[e0];
        if (isnan(k0)) { k0 = 3.402823466e+38f; }
    }
    if (e1 < n_exp) {
        const float x = lrow[e1];
        s1 = x >= 0.0f ? 1.0f / (1.0f + expf(-x)) : expf(x) / (1.0f + expf(x));
        k1 = (bias_logit ? x : s1) + bias[e1];
        if (isnan(k1)) { k1 = 3.402823466e+38f; }
    }

    float sum = 0.0f;
    for (int j = 0; j < k; ++j) {
        float   lk = k0;
        int32_t li = (e0 < n_exp) ? e0 : 0x7fffffff;
        float   ls = s0;
        if (e1 < n_exp && (li == 0x7fffffff || k1 > lk || (k1 == lk && e1 < li))) {
            lk = k1; li = e1; ls = s1;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   rk = __shfl_down_sync(0xffffffffu, lk, off);
            const int32_t ri = __shfl_down_sync(0xffffffffu, li, off);
            const float   rs = __shfl_down_sync(0xffffffffu, ls, off);
            if (ri != 0x7fffffff && (li == 0x7fffffff || rk > lk || (rk == lk && ri < li))) {
                lk = rk; li = ri; ls = rs;
            }
        }
        if (lane == 0) {
            s_wk[warp] = lk;
            s_wi[warp] = li;
            s_ws[warp] = ls;
        }
        __syncthreads();
        if (warp == 0) {
            float   bk = (lane < 8) ? s_wk[lane] : -3.402823466e+38f;
            int32_t bi = (lane < 8) ? s_wi[lane] : 0x7fffffff;
            float   bs = (lane < 8) ? s_ws[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   rk = __shfl_down_sync(0xffffffffu, bk, off);
                const int32_t ri = __shfl_down_sync(0xffffffffu, bi, off);
                const float   rs = __shfl_down_sync(0xffffffffu, bs, off);
                if (ri != 0x7fffffff && (bi == 0x7fffffff || rk > bk || (rk == bk && ri < bi))) {
                    bk = rk; bi = ri; bs = rs;
                }
            }
            if (lane == 0) {
                s_best_id = bi;
                irow[j]   = bi;
                wrow[j]   = bs;
                sum += bs;
            }
        }
        __syncthreads();
        const int32_t best = s_best_id;
        if (best == e0) { k0 = -3.402823466e+38f; }
        else if (best == e1) { k1 = -3.402823466e+38f; }
    }
    if (tid == 0) {
        const float norm = sum > 0.0f ? (scale / sum) : 0.0f;
        for (int j = 0; j < k; ++j) { wrow[j] *= norm; }
    }
}

template <int MAX_SLOTS>
__global__ void router_topk_kernel(const float * __restrict__ logits, const float * __restrict__ bias, int n_exp,
                                   int k, int bias_logit, float scale, int32_t * __restrict__ ids,
                                   float * __restrict__ wts) {
    // 1 warp per token (32 threads): each thread scans stride-32 elements of n_exp.
    const int t = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    const float * lrow = logits + (size_t) t * n_exp;
    int32_t *     irow = ids + (size_t) t * k;
    float *       wrow = wts + (size_t) t * k;

    float sc[MAX_SLOTS];
    float ky[MAX_SLOTS];
    int   n_slots = 0;
    for (int e = lane; e < n_exp && n_slots < MAX_SLOTS; e += 32, ++n_slots) {
        const float x = lrow[e];
        const float s = x >= 0.0f ? 1.0f / (1.0f + expf(-x)) : expf(x) / (1.0f + expf(x));
        float key = (bias_logit ? x : s) + bias[e];
        if (isnan(key)) { key = 3.402823466e+38f; }
        sc[n_slots] = s;
        ky[n_slots] = key;
    }

    float sum = 0.0f;
    for (int j = 0; j < k; ++j) {
        float   lk = -3.402823466e+38f;
        int32_t li = 0x7fffffff;
        float   ls = 0.0f;
        int     lslot = -1;
        for (int s = 0; s < n_slots; ++s) {
            const float   v = ky[s];
            const int32_t e = lane + s * 32;
            if (li == 0x7fffffff || v > lk || (v == lk && e < li)) {
                lk = v; li = e; ls = sc[s]; lslot = s;
            }
        }
        // warp argmax reduction with tie-break to smaller expert id
        for (int off = 16; off > 0; off >>= 1) {
            const float   rk = __shfl_xor_sync(0xffffffffu, lk, off);
            const int32_t ri = __shfl_xor_sync(0xffffffffu, li, off);
            const float   rs = __shfl_xor_sync(0xffffffffu, ls, off);
            if (ri != 0x7fffffff && (li == 0x7fffffff || rk > lk || (rk == lk && ri < li))) {
                lk = rk; li = ri; ls = rs;
            }
        }
        if (li == lane + lslot * 32 && lslot >= 0) {
            ky[lslot] = -3.402823466e+38f;
        }
        if (lane == 0) {
            irow[j] = li;
            wrow[j] = ls;
            sum += ls;
        }
    }
    if (lane == 0) {
        const float norm = sum > 0.0f ? (scale / sum) : 0.0f;
        for (int j = 0; j < k; ++j) { wrow[j] *= norm; }
    }
}

__global__ void moe_up_mxfp4_kernel(const uint8_t * __restrict__ W, const uint8_t * const * __restrict__ table,
                                    uint64_t expert_stride, int n_in, int n_out,
                                    const int32_t * __restrict__ ids, int k, const float * __restrict__ x,
                                    float * __restrict__ y) {
    extern __shared__ float sx[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int slot = blockIdx.y;
    const int t    = (int) blockIdx.z;
    if (slot >= k) { return; }
    const float * xt = x + (size_t) t * n_in;
    for (int i = (int) threadIdx.x; i < n_in; i += (int) blockDim.x) { sx[i] = xt[i]; }
    __syncthreads();
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= n_out) { return; }
    const int     nb = n_in >> 5;
    const int32_t eid = ids[(size_t) t * k + slot];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }
    const uint8_t * r = exp_base + (size_t) row * (size_t) nb * 17u;
    float         acc0 = 0.0f, acc1 = 0.0f;
    if ((nb & 3) == 0) {
        const int sub = lane >> 4;
        const int jl  = lane & 15;
        for (int b = 0; b < nb; b += 4) {
            const int       bi0  = b + sub;
            const int       bi1  = bi0 + 2;
            const uint8_t * blk0 = r + (size_t) bi0 * 17u;
            const uint8_t * blk1 = r + (size_t) bi1 * 17u;
            const float     d0   = nc_e8m0_half(__ldg(blk0));
            const float     d1   = nc_e8m0_half(__ldg(blk1));
            const uint8_t   v0   = __ldg(blk0 + 1 + jl);
            const uint8_t   v1   = __ldg(blk1 + 1 + jl);
            acc0 += d0 * (nc_e2m1_x2(v0 & 15) * sx[(size_t) bi0 * 32u + jl] +
                          nc_e2m1_x2(v0 >> 4) * sx[(size_t) bi0 * 32u + 16u + jl]);
            acc1 += d1 * (nc_e2m1_x2(v1 & 15) * sx[(size_t) bi1 * 32u + jl] +
                          nc_e2m1_x2(v1 >> 4) * sx[(size_t) bi1 * 32u + 16u + jl]);
        }
    } else if ((nb & 1) == 0) {
        const int sub = lane >> 4;
        const int jl  = lane & 15;
        for (int b = 0; b < nb; b += 2) {
            const int       bi  = b + sub;
            const uint8_t * blk = r + (size_t) bi * 17u;
            const float     d   = nc_e8m0_half(__ldg(blk));
            const uint8_t   v   = __ldg(blk + 1 + jl);
            acc0 += d * (nc_e2m1_x2(v & 15) * sx[(size_t) bi * 32u + jl] +
                         nc_e2m1_x2(v >> 4) * sx[(size_t) bi * 32u + 16u + jl]);
        }
    } else {
        const int  jl   = lane & 15;
        const bool high = lane >= 16;
        for (int b = 0; b < nb; ++b) {
            const uint8_t * blk = r + (size_t) b * 17u;
            const float     d   = nc_e8m0_half(__ldg(blk));
            const uint8_t   v   = __ldg(blk + 1 + jl);
            const int       code = high ? (v >> 4) : (v & 15);
            acc0 += (d * nc_e2m1_x2(code)) * sx[(size_t) b * 32u + lane];
        }
    }
    const float acc = nc_warp_sum(acc0 + acc1);
    if (lane == 0) {
        const float tv = 16.0f * tanhf(acc / 16.0f);
        const float rv = fmaxf(tv, 0.0f);
        y[((size_t) t * k + slot) * n_out + row] = rv * rv;
    }
}

__global__ void moe_down_slot_mxfp4_kernel(const uint8_t * __restrict__ W, const uint8_t * const * __restrict__ table,
                                           uint64_t expert_stride, int n_in, int n_out,
                                           const int32_t * __restrict__ ids, const float * __restrict__ wts, int k,
                                           const float * __restrict__ xup, float * __restrict__ slot_out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + warp;
    const int slot = (int) blockIdx.y;
    const int t    = (int) blockIdx.z;
    if (row >= n_out || slot >= k) { return; }
    const int nb = n_in >> 5;
    const int32_t eid = ids[(size_t) t * k + slot];
    const float   wt  = wts[(size_t) t * k + slot];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }
    const uint8_t * r = exp_base + (size_t) row * (size_t) nb * 17u;
    const float *   x = xup + ((size_t) t * k + slot) * n_in;
    float           acc0 = 0.0f, acc1 = 0.0f;
    if ((nb & 3) == 0) {
        const int sub = lane >> 4;
        const int jl  = lane & 15;
        for (int b = 0; b < nb; b += 4) {
            const int       bi0  = b + sub;
            const int       bi1  = bi0 + 2;
            const uint8_t * blk0 = r + (size_t) bi0 * 17u;
            const uint8_t * blk1 = r + (size_t) bi1 * 17u;
            const float     d0   = nc_e8m0_half(__ldg(blk0));
            const float     d1   = nc_e8m0_half(__ldg(blk1));
            const uint8_t   v0   = __ldg(blk0 + 1 + jl);
            const uint8_t   v1   = __ldg(blk1 + 1 + jl);
            acc0 += d0 * (nc_e2m1_x2(v0 & 15) * __ldg(&x[(size_t) bi0 * 32u + jl]) +
                          nc_e2m1_x2(v0 >> 4) * __ldg(&x[(size_t) bi0 * 32u + 16u + jl]));
            acc1 += d1 * (nc_e2m1_x2(v1 & 15) * __ldg(&x[(size_t) bi1 * 32u + jl]) +
                          nc_e2m1_x2(v1 >> 4) * __ldg(&x[(size_t) bi1 * 32u + 16u + jl]));
        }
    } else if ((nb & 1) == 0) {
        const int sub = lane >> 4;
        const int jl  = lane & 15;
        for (int b = 0; b < nb; b += 2) {
            const int       bi  = b + sub;
            const uint8_t * blk = r + (size_t) bi * 17u;
            const float     d   = nc_e8m0_half(__ldg(blk));
            const uint8_t   v   = __ldg(blk + 1 + jl);
            acc0 += d * (nc_e2m1_x2(v & 15) * __ldg(&x[(size_t) bi * 32u + jl]) +
                         nc_e2m1_x2(v >> 4) * __ldg(&x[(size_t) bi * 32u + 16u + jl]));
        }
    } else {
        const int  jl   = lane & 15;
        const bool high = lane >= 16;
        for (int b = 0; b < nb; ++b) {
            const uint8_t * blk = r + (size_t) b * 17u;
            const float     d   = nc_e8m0_half(__ldg(blk));
            const uint8_t   v   = __ldg(blk + 1 + jl);
            const int       code = high ? (v >> 4) : (v & 15);
            acc0 += (d * nc_e2m1_x2(code)) * __ldg(&x[(size_t) b * 32u + lane]);
        }
    }
    const float acc = nc_warp_sum(acc0 + acc1);
    if (lane == 0) { slot_out[((size_t) t * k + slot) * n_out + row] = wt * acc; }
}

#if defined(MAYA_USE_HIP) || defined(MAYA_USE_SYCL)
__device__ __forceinline__ uint8_t nc_e2m1_i8_u8(int c) {
    const int m = c & 7;
    const int v = (m <= 1) ? m : ((2 + (m & 1)) << ((m >> 1) - 1));
    return static_cast<uint8_t>(static_cast<int8_t>((c & 8) ? -v : v));
}
#endif

#if defined(MAYA_USE_HIP)
// Zero-LDS, zero-barrier exact MXFP4 E2M1 x2 int8 unpack for 4 packed bytes using v_perm_b32.
__device__ __forceinline__ void nc_hip_mxfp4_unpack_4b(uint32_t w4, int32_t & wlo, int32_t & whi) {
    const uint32_t m_lo = w4 & 0x07070707u;
    const uint32_t p_lo = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, m_lo);
    const uint32_t n_lo = __builtin_amdgcn_perm(0xf4f8fafcu, 0xfdfeff00u, m_lo);
    uint32_t       s_lo = w4 & 0x08080808u;
    s_lo |= s_lo >> 1;
    s_lo |= s_lo >> 2;
    s_lo |= s_lo << 4;
    wlo = static_cast<int32_t>((p_lo & ~s_lo) | (n_lo & s_lo));

    const uint32_t w4h  = w4 >> 4;
    const uint32_t m_hi = w4h & 0x07070707u;
    const uint32_t p_hi = __builtin_amdgcn_perm(0x0c080604u, 0x03020100u, m_hi);
    const uint32_t n_hi = __builtin_amdgcn_perm(0xf4f8fafcu, 0xfdfeff00u, m_hi);
    uint32_t       s_hi = w4h & 0x08080808u;
    s_hi |= s_hi >> 1;
    s_hi |= s_hi >> 2;
    s_hi |= s_hi << 4;
    whi = static_cast<int32_t>((p_hi & ~s_hi) | (n_hi & s_hi));
}
#endif

#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
// Register-only exact E2M1*2 int8 unpack for 4 packed MXFP4 bytes via Volta+ __byte_perm (zero smem LUT/bank conflicts).
__device__ __forceinline__ int32_t nc_cuda_e2m1_4nibs_i8(uint32_t nibs) {
    const uint32_t sel = (nibs & 7u) | ((nibs >> 4) & 0x0070u) |
                         ((nibs >> 8) & 0x0700u) | ((nibs >> 12) & 0x7000u);
    const uint32_t pos = __byte_perm(0x03020100u, 0x0c080604u, sel);
    const uint32_t neg = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, sel);
    const uint32_t s1  = (nibs & 0x08080808u) >> 3;
    const uint32_t msk = s1 * 255u;
    return static_cast<int32_t>((pos & ~msk) | (neg & msk));
}
__device__ __forceinline__ void nc_cuda_mxfp4_unpack_4b(uint32_t w4, int32_t & wlo, int32_t & whi) {
    wlo = nc_cuda_e2m1_4nibs_i8(w4 & 0x0f0f0f0fu);
    whi = nc_cuda_e2m1_4nibs_i8((w4 >> 4) & 0x0f0f0f0fu);
}
// Warp-cooperative 4-byte-aligned coalesced load of up to 8 MXFP4 blocks (136 B) into per-warp smem.
// Replaces 160 unaligned 1-byte LDG.E.U8 loads/warp with 35 coalesced 4-byte LDG.E.U32 loads (huge win on HBM2 & PCIe).
__device__ __forceinline__ void nc_cuda_load_8blk_warp(const uint8_t * r_b, int n_blks_here, int lane,
                                                       uint32_t * s_w36, uint8_t & scale_out, uint32_t & w4_out) {
    const uintptr_t  addr    = reinterpret_cast<uintptr_t>(r_b);
    const uint32_t   boff    = (uint32_t) (addr & 3u);
    const uint32_t * ap      = reinterpret_cast<const uint32_t *>(addr & ~uintptr_t(3u));
    const int        n_words = (int) ((boff + (uint32_t) (n_blks_here * 17) + 3u) >> 2);
    if (lane < n_words) { s_w36[lane] = __ldg(&ap[lane]); }
    if (lane + 32 < n_words) { s_w36[lane + 32] = __ldg(&ap[lane + 32]); }
    __syncwarp();
    const int blk_in_8 = lane >> 2;
    const int qword    = lane & 3;
    if (blk_in_8 < n_blks_here) {
        const uint8_t * blk = reinterpret_cast<const uint8_t *>(s_w36) + boff + blk_in_8 * 17;
        scale_out = blk[0];
        const uint8_t * p = blk + 1 + qword * 4;
        w4_out = (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
    } else {
        scale_out = 0u;
        w4_out    = 0u;
    }
    __syncwarp();
}
#endif

__global__ void moe_up_mxfp4_dp4a_kernel(const uint8_t * __restrict__ W, const uint8_t * const * __restrict__ table,
                                         uint64_t expert_stride, int n_in, int n_out,
                                         const int32_t * __restrict__ ids, int k, const int32_t * __restrict__ xq,
                                         const float * __restrict__ xd, float * __restrict__ y) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    __shared__ uint32_t s_w[8][36];
#else
    __shared__ uint16_t lut[256];
    if (threadIdx.x < 256u) {
        const int idx = (int) threadIdx.x;
        lut[idx] = (uint16_t) nc_e2m1_i8_u8(idx & 15) | ((uint16_t) nc_e2m1_i8_u8(idx >> 4) << 8);
    }
    __syncthreads();
#endif
    const int warp = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31;
    const int slot = (int) blockIdx.y;
    const int t    = (int) blockIdx.z;
    if (slot >= k) { return; }
    const int row = (int) blockIdx.x * ((int) blockDim.x >> 5) + warp;
    if (row >= n_out) { return; }
    const int     nb       = n_in >> 5;
    const int32_t eid      = ids[(size_t) t * k + slot];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }
    const uint8_t * r      = exp_base + (size_t) row * (size_t) nb * 17u;
    const int32_t * xqt    = xq + (size_t) t * (size_t) nb * 8u;
    const float *   xdt    = xd + (size_t) t * (size_t) nb;
    float           acc    = 0.0f;
    const int       blk_in_8 = lane >> 2;
    const int       qword    = lane & 3;
    for (int b = 0; b < nb; b += 8) {
        const int bi = b + blk_in_8;
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
        const int n_here = (nb - b < 8) ? (nb - b) : 8;
        uint8_t   sc_b   = 0u;
        uint32_t  w4     = 0u;
        nc_cuda_load_8blk_warp(r + (size_t) b * 17u, n_here, lane, s_w[warp], sc_b, w4);
        if (bi < nb) {
            const float d = nc_e8m0_half(sc_b) * __ldg(&xdt[bi]);
            int32_t wlo, whi;
            nc_cuda_mxfp4_unpack_4b(w4, wlo, whi);
            const int32_t xlo = __ldg(&xqt[(size_t) bi * 8u + qword]);
            const int32_t xhi = __ldg(&xqt[(size_t) bi * 8u + 4 + qword]);
            int32_t       dp  = __dp4a(wlo, xlo, 0);
            dp                = __dp4a(whi, xhi, dp);
            acc += d * (float) dp;
        }
#else
        if (bi < nb) {
            const uint8_t * blk = r + (size_t) bi * 17u;
            const float     d   = nc_e8m0_half(__ldg(blk)) * __ldg(&xdt[bi]);
            const uint8_t * p   = blk + 1 + qword * 4;
            uint32_t        w4  = 0;
            nc_dev_memcpy(&w4, p, 4);
            const uint16_t  lh0 = lut[w4 & 0xffu];
            const uint16_t  lh1 = lut[(w4 >> 8) & 0xffu];
            const uint16_t  lh2 = lut[(w4 >> 16) & 0xffu];
            const uint16_t  lh3 = lut[w4 >> 24];
            const uint32_t  lo4 = (uint32_t) (lh0 & 0xffu) | ((uint32_t) (lh1 & 0xffu) << 8) |
                                  ((uint32_t) (lh2 & 0xffu) << 16) | ((uint32_t) (lh3 & 0xffu) << 24);
            const uint32_t  hi4 = (uint32_t) (lh0 >> 8) | ((uint32_t) (lh1 >> 8) << 8) |
                                  ((uint32_t) (lh2 >> 8) << 16) | ((uint32_t) (lh3 >> 8) << 24);
            const int32_t xlo = __ldg(&xqt[(size_t) bi * 8u + qword]);
            const int32_t xhi = __ldg(&xqt[(size_t) bi * 8u + 4 + qword]);
            int32_t       dp  = __dp4a(static_cast<int32_t>(lo4), xlo, 0);
            dp                = __dp4a(static_cast<int32_t>(hi4), xhi, dp);
            acc += d * (float) dp;
        }
#endif
    }
    acc = nc_warp_sum(acc);
    if (lane == 0) {
        const float tv = 16.0f * tanhf(acc / 16.0f);
        const float rv = fmaxf(tv, 0.0f);
        y[((size_t) t * k + slot) * n_out + row] = rv * rv;
    }
}

__global__ void moe_down_slot_mxfp4_dp4a_kernel(const uint8_t * __restrict__ W,
                                                const uint8_t * const * __restrict__ table,
                                                uint64_t expert_stride, int n_in, int n_out,
                                                const int32_t * __restrict__ ids, const float * __restrict__ wts, int k,
                                                const int32_t * __restrict__ xq, const float * __restrict__ xd,
                                                float * __restrict__ slot_out) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    __shared__ uint32_t s_w[8][36];
#else
    __shared__ uint16_t lut[256];
    if (threadIdx.x < 256u) {
        const int idx = (int) threadIdx.x;
        lut[idx] = (uint16_t) nc_e2m1_i8_u8(idx & 15) | ((uint16_t) nc_e2m1_i8_u8(idx >> 4) << 8);
    }
    __syncthreads();
#endif
    const int warp = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31;
    const int row  = (int) blockIdx.x * ((int) blockDim.x >> 5) + warp;
    const int slot = (int) blockIdx.y;
    const int t    = (int) blockIdx.z;
    if (row >= n_out || slot >= k) { return; }
    const int       nb       = n_in >> 5;
    const int32_t   eid      = ids[(size_t) t * k + slot];
    const float     wt       = wts[(size_t) t * k + slot];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }
    const uint8_t * r        = exp_base + (size_t) row * (size_t) nb * 17u;
    const int32_t * xqs      = xq + ((size_t) t * k + slot) * (size_t) nb * 8u;
    const float *   xds      = xd + ((size_t) t * k + slot) * (size_t) nb;
    float           acc      = 0.0f;
    const int       blk_in_8 = lane >> 2;
    const int       qword    = lane & 3;
    for (int b = 0; b < nb; b += 8) {
        const int bi = b + blk_in_8;
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
        const int n_here = (nb - b < 8) ? (nb - b) : 8;
        uint8_t   sc_b   = 0u;
        uint32_t  w4     = 0u;
        nc_cuda_load_8blk_warp(r + (size_t) b * 17u, n_here, lane, s_w[warp], sc_b, w4);
        if (bi < nb) {
            const float d = nc_e8m0_half(sc_b) * __ldg(&xds[bi]);
            int32_t wlo, whi;
            nc_cuda_mxfp4_unpack_4b(w4, wlo, whi);
            const int32_t xlo = __ldg(&xqs[(size_t) bi * 8u + qword]);
            const int32_t xhi = __ldg(&xqs[(size_t) bi * 8u + 4 + qword]);
            int32_t       dp  = __dp4a(wlo, xlo, 0);
            dp                = __dp4a(whi, xhi, dp);
            acc += d * (float) dp;
        }
#else
        if (bi < nb) {
            const uint8_t * blk = r + (size_t) bi * 17u;
            const float     d   = nc_e8m0_half(__ldg(blk)) * __ldg(&xds[bi]);
            const uint8_t * p   = blk + 1 + qword * 4;
            uint32_t        w4  = 0;
            nc_dev_memcpy(&w4, p, 4);
            const uint16_t  lh0 = lut[w4 & 0xffu];
            const uint16_t  lh1 = lut[(w4 >> 8) & 0xffu];
            const uint16_t  lh2 = lut[(w4 >> 16) & 0xffu];
            const uint16_t  lh3 = lut[w4 >> 24];
            const uint32_t  lo4 = (uint32_t) (lh0 & 0xffu) | ((uint32_t) (lh1 & 0xffu) << 8) |
                                  ((uint32_t) (lh2 & 0xffu) << 16) | ((uint32_t) (lh3 & 0xffu) << 24);
            const uint32_t  hi4 = (uint32_t) (lh0 >> 8) | ((uint32_t) (lh1 >> 8) << 8) |
                                  ((uint32_t) (lh2 >> 8) << 16) | ((uint32_t) (lh3 >> 8) << 24);
            const int32_t xlo = __ldg(&xqs[(size_t) bi * 8u + qword]);
            const int32_t xhi = __ldg(&xqs[(size_t) bi * 8u + 4 + qword]);
            int32_t       dp  = __dp4a(static_cast<int32_t>(lo4), xlo, 0);
            dp                = __dp4a(static_cast<int32_t>(hi4), xhi, dp);
            acc += d * (float) dp;
        }
#endif
    }
    acc = nc_warp_sum(acc);
    if (lane == 0) { slot_out[((size_t) t * k + slot) * n_out + row] = wt * acc; }
}

__global__ void moe_group_kernel(const int32_t * __restrict__ router_ids, int n_pairs, int n_exp,
                                 int32_t * __restrict__ uniq_eids, int32_t * __restrict__ exp_off,
                                 int32_t * __restrict__ sorted_pairs, int32_t * __restrict__ n_uniq_out,
                                 const uint8_t * const * __restrict__ owner_table = nullptr) {
    // 1 block of 256 threads; supports n_exp <= 512.
    __shared__ uint32_t cnt[512];
    __shared__ uint32_t cur[512];
    __shared__ uint32_t s_wc[8], s_wh[8];
    __shared__ uint32_t s_tot_c, s_tot_h;
    const int tid  = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    cnt[tid] = 0u;
    if (tid + 256 < 512) { cnt[tid + 256] = 0u; }
    if (tid == 0) { s_tot_c = 0u; s_tot_h = 0u; }
    __syncthreads();

    for (int i = tid; i < n_pairs; i += 256) {
        const int32_t eid = router_ids[i];
        if (eid >= 0 && eid < n_exp && (!owner_table || owner_table[eid] != nullptr)) { atomicAdd(&cnt[eid], 1u); }
    }
    __syncthreads();

    for (int base = 0; base < n_exp; base += 256) {
        const int      e = base + tid;
        const uint32_t c = (e < n_exp) ? cnt[e] : 0u;
        const uint32_t h = (c > 0u) ? 1u : 0u;
        uint32_t       ic = c, ih = h;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t vc = __shfl_up_sync(0xffffffffu, ic, off);
            const uint32_t vh = __shfl_up_sync(0xffffffffu, ih, off);
            if (lane >= off) { ic += vc; ih += vh; }
        }
        if (lane == 31) { s_wc[warp] = ic; s_wh[warp] = ih; }
        __syncthreads();
        if (warp == 0) {
            const uint32_t wc = (lane < 8) ? s_wc[lane] : 0u;
            const uint32_t wh = (lane < 8) ? s_wh[lane] : 0u;
            uint32_t       iwc = wc, iwh = wh;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t vc = __shfl_up_sync(0xffffffffu, iwc, off);
                const uint32_t vh = __shfl_up_sync(0xffffffffu, iwh, off);
                if (lane >= off) { iwc += vc; iwh += vh; }
            }
            if (lane < 8) { s_wc[lane] = iwc - wc; s_wh[lane] = iwh - wh; }
        }
        __syncthreads();
        const uint32_t c_excl = s_tot_c + s_wc[warp] + ic - c;
        const uint32_t h_excl = s_tot_h + s_wh[warp] + ih - h;
        if (e < n_exp && c > 0u) {
            uniq_eids[h_excl] = (int32_t) e;
            exp_off[h_excl]   = (int32_t) c_excl;
            cur[e]            = c_excl;
        }
        if (tid == 255) {
            s_tot_c = s_tot_c + s_wc[7] + ic;
            s_tot_h = s_tot_h + s_wh[7] + ih;
        }
        __syncthreads();
    }
    if (tid == 0) {
        exp_off[s_tot_h] = (int32_t) s_tot_c;
        *n_uniq_out      = (int32_t) s_tot_h;
    }
    __syncthreads();

    for (int i = tid; i < n_pairs; i += 256) {
        const int32_t eid = router_ids[i];
        if (eid >= 0 && eid < n_exp && (!owner_table || owner_table[eid] != nullptr)) {
            const uint32_t pos = atomicAdd(&cur[eid], 1u);
            sorted_pairs[pos]  = (int32_t) i;
        }
    }
}

#if defined(MAYA_USE_HIP)
template <int M>
__device__ __forceinline__ void nc_hip_moe_up_chunk_2r(const uint8_t * r0, const uint8_t * r1, bool has_r1,
                                                       int row0, int row1, int nb, int n_out, int k,
                                                       const int32_t * sorted_pairs, int c0, int m,
                                                       int lane, int blk_in_8, int qword,
                                                       const int32_t * xq, const float * xd, float * y) {
    int32_t pairs[M];
    int32_t toks[M];
    float   acc0[M];
    float   acc1[M];
    #pragma unroll
    for (int j = 0; j < M; ++j) {
        const int idx = (j < m) ? j : (m - 1);
        pairs[j] = sorted_pairs[c0 + idx];
        toks[j]  = pairs[j] / k;
        acc0[j]  = 0.0f;
        acc1[j]  = 0.0f;
    }
    for (int b = 0; b < nb; b += 8) {
        const int       bi   = b + blk_in_8;
        const uint8_t * blk0 = r0 + (size_t) bi * 17u;
        const float     dw0  = nc_e8m0_half(__ldg(blk0));
        uint32_t        w4_0 = 0;
        nc_dev_memcpy(&w4_0, blk0 + 1 + qword * 4, 4);
        int32_t wlo0, whi0;
        nc_hip_mxfp4_unpack_4b(w4_0, wlo0, whi0);

        float   dw1  = 0.0f;
        int32_t wlo1 = 0, whi1 = 0;
        if (has_r1) {
            const uint8_t * blk1 = r1 + (size_t) bi * 17u;
            dw1 = nc_e8m0_half(__ldg(blk1));
            uint32_t w4_1 = 0;
            nc_dev_memcpy(&w4_1, blk1 + 1 + qword * 4, 4);
            nc_hip_mxfp4_unpack_4b(w4_1, wlo1, whi1);
        }

        #pragma unroll
        for (int j = 0; j < M; ++j) {
            const size_t  t_nb = (size_t) toks[j] * (size_t) nb + (size_t) bi;
            const float   xdv  = __ldg(&xd[t_nb]);
            const int32_t xlo  = __ldg(&xq[t_nb * 8u + (size_t) qword]);
            const int32_t xhi  = __ldg(&xq[t_nb * 8u + 4u + (size_t) qword]);
            int32_t       dp0  = __dp4a(wlo0, xlo, 0);
            dp0                = __dp4a(whi0, xhi, dp0);
            acc0[j] += (dw0 * xdv) * (float) dp0;
            if (has_r1) {
                int32_t dp1 = __dp4a(wlo1, xlo, 0);
                dp1         = __dp4a(whi1, xhi, dp1);
                acc1[j] += (dw1 * xdv) * (float) dp1;
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < M; ++j) {
        if (j < m) {
            const float s0 = nc_warp_sum(acc0[j]);
            if (lane == 0) {
                const float tv = 16.0f * tanhf(s0 / 16.0f);
                const float rv = fmaxf(tv, 0.0f);
                y[(size_t) pairs[j] * n_out + row0] = rv * rv;
            }
            if (has_r1) {
                const float s1 = nc_warp_sum(acc1[j]);
                if (lane == 0) {
                    const float tv = 16.0f * tanhf(s1 / 16.0f);
                    const float rv = fmaxf(tv, 0.0f);
                    y[(size_t) pairs[j] * n_out + row1] = rv * rv;
                }
            }
        }
    }
}

template <int M>
__device__ __forceinline__ void nc_hip_moe_down_chunk_2r(const uint8_t * r0, const uint8_t * r1, bool has_r1,
                                                         int row0, int row1, int nb, int n_out,
                                                         const int32_t * sorted_pairs, const float * wts, int c0, int m,
                                                         int lane, int blk_in_8, int qword,
                                                         const int32_t * xq, const float * xd, float * slot_out) {
    int32_t pairs[M];
    float   wt[M];
    float   acc0[M];
    float   acc1[M];
    #pragma unroll
    for (int j = 0; j < M; ++j) {
        const int idx = (j < m) ? j : (m - 1);
        pairs[j] = sorted_pairs[c0 + idx];
        wt[j]    = wts[pairs[j]];
        acc0[j]  = 0.0f;
        acc1[j]  = 0.0f;
    }
    for (int b = 0; b < nb; b += 8) {
        const int       bi   = b + blk_in_8;
        const uint8_t * blk0 = r0 + (size_t) bi * 17u;
        const float     dw0  = nc_e8m0_half(__ldg(blk0));
        uint32_t        w4_0 = 0;
        nc_dev_memcpy(&w4_0, blk0 + 1 + qword * 4, 4);
        int32_t wlo0, whi0;
        nc_hip_mxfp4_unpack_4b(w4_0, wlo0, whi0);

        float   dw1  = 0.0f;
        int32_t wlo1 = 0, whi1 = 0;
        if (has_r1) {
            const uint8_t * blk1 = r1 + (size_t) bi * 17u;
            dw1 = nc_e8m0_half(__ldg(blk1));
            uint32_t w4_1 = 0;
            nc_dev_memcpy(&w4_1, blk1 + 1 + qword * 4, 4);
            nc_hip_mxfp4_unpack_4b(w4_1, wlo1, whi1);
        }

        #pragma unroll
        for (int j = 0; j < M; ++j) {
            const size_t  p_nb = (size_t) pairs[j] * (size_t) nb + (size_t) bi;
            const float   xdv  = __ldg(&xd[p_nb]);
            const int32_t xlo  = __ldg(&xq[p_nb * 8u + (size_t) qword]);
            const int32_t xhi  = __ldg(&xq[p_nb * 8u + 4u + (size_t) qword]);
            int32_t       dp0  = __dp4a(wlo0, xlo, 0);
            dp0                = __dp4a(whi0, xhi, dp0);
            acc0[j] += (dw0 * xdv) * (float) dp0;
            if (has_r1) {
                int32_t dp1 = __dp4a(wlo1, xlo, 0);
                dp1         = __dp4a(whi1, xhi, dp1);
                acc1[j] += (dw1 * xdv) * (float) dp1;
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < M; ++j) {
        if (j < m) {
            const float s0 = nc_warp_sum(acc0[j]);
            if (lane == 0) { slot_out[(size_t) pairs[j] * n_out + row0] = wt[j] * s0; }
            if (has_r1) {
                const float s1 = nc_warp_sum(acc1[j]);
                if (lane == 0) { slot_out[(size_t) pairs[j] * n_out + row1] = wt[j] * s1; }
            }
        }
    }
}
#endif

__global__ void moe_up_mxfp4_grouped_dp4a_kernel(const uint8_t * __restrict__ W,
                                                 const uint8_t * const * __restrict__ table,
                                                 uint64_t expert_stride, int n_in, int n_out, int k,
                                                 const int32_t * __restrict__ uniq_eids,
                                                 const int32_t * __restrict__ exp_off,
                                                 const int32_t * __restrict__ sorted_pairs,
                                                 const int32_t * __restrict__ d_n_uniq,
                                                 const int32_t * __restrict__ xq,
                                                 const float * __restrict__ xd, float * __restrict__ y,
                                                 bool compact_y = false) {
    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
#if defined(MAYA_USE_SYCL)
    __shared__ uint16_t lut[256];
    if (threadIdx.x < 256u) {
        const int idx = (int) threadIdx.x;
        lut[idx] = (uint16_t) nc_e2m1_i8_u8(idx & 15) | ((uint16_t) nc_e2m1_i8_u8(idx >> 4) << 8);
    }
    __syncthreads();
#elif !defined(MAYA_USE_HIP)
    __shared__ uint32_t s_w[8][36];
#endif
    const int warp = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31;
#if defined(MAYA_USE_HIP)
    const int row0 = (int) blockIdx.x * 16 + warp;
    if (row0 >= n_out) { return; }
    const int  row1   = row0 + 8;
    const bool has_r1 = (row1 < n_out);

    const int       nb       = n_in >> 5;
    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }
    const uint8_t * r0       = exp_base + (size_t) row0 * (size_t) nb * 17u;
    const uint8_t * r1       = has_r1 ? (exp_base + (size_t) row1 * (size_t) nb * 17u) : r0;
    const int       p0       = exp_off[u];
    const int       p1       = exp_off[u + 1];
    const int       blk_in_8 = lane >> 2;
    const int       qword    = lane & 3;

    // 2 rows/warp + compile-time unrolled chunk sizes M in {1,2,4,8,12,16}: zero v_movrels, 2x less X loads, 1-pass W!
    for (int c0 = p0; c0 < p1; c0 += 16) {
        const int m = (p1 - c0 < 16) ? (p1 - c0) : 16;
        if (m <= 1) {
            nc_hip_moe_up_chunk_2r<1>(r0, r1, has_r1, row0, row1, nb, n_out, k, sorted_pairs, c0, m, lane, blk_in_8, qword, xq, xd, y);
        } else if (m <= 2) {
            nc_hip_moe_up_chunk_2r<2>(r0, r1, has_r1, row0, row1, nb, n_out, k, sorted_pairs, c0, m, lane, blk_in_8, qword, xq, xd, y);
        } else if (m <= 4) {
            nc_hip_moe_up_chunk_2r<4>(r0, r1, has_r1, row0, row1, nb, n_out, k, sorted_pairs, c0, m, lane, blk_in_8, qword, xq, xd, y);
        } else if (m <= 8) {
            nc_hip_moe_up_chunk_2r<8>(r0, r1, has_r1, row0, row1, nb, n_out, k, sorted_pairs, c0, m, lane, blk_in_8, qword, xq, xd, y);
        } else if (m <= 12) {
            nc_hip_moe_up_chunk_2r<12>(r0, r1, has_r1, row0, row1, nb, n_out, k, sorted_pairs, c0, m, lane, blk_in_8, qword, xq, xd, y);
        } else {
            nc_hip_moe_up_chunk_2r<16>(r0, r1, has_r1, row0, row1, nb, n_out, k, sorted_pairs, c0, m, lane, blk_in_8, qword, xq, xd, y);
        }
    }
#else
    const int row  = (int) blockIdx.x * ((int) blockDim.x >> 5) + warp;
    if (row >= n_out) { return; }

    const int       nb       = n_in >> 5;
    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }
    const uint8_t * r        = exp_base + (size_t) row * (size_t) nb * 17u;
    const int       p0       = exp_off[u];
    const int       p1       = exp_off[u + 1];
    const int       blk_in_8 = lane >> 2;
    const int       qword    = lane & 3;

    if (p1 - p0 == 1) {
        const int pair0 = sorted_pairs[p0];
        const int t0    = pair0 / k;
        const int32_t * xqt = xq + (size_t) t0 * (size_t) nb * 8u;
        const float *   xdt = xd + (size_t) t0 * (size_t) nb;
        float acc = 0.0f;
        for (int b = 0; b < nb; b += 8) {
            const int bi = b + blk_in_8;
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
            const int n_here = (nb - b < 8) ? (nb - b) : 8;
            uint8_t   sc_b   = 0u;
            uint32_t  w4     = 0u;
            nc_cuda_load_8blk_warp(r + (size_t) b * 17u, n_here, lane, s_w[warp], sc_b, w4);
            if (bi < nb) {
                const float d = nc_e8m0_half(sc_b) * __ldg(&xdt[bi]);
                int32_t wlo, whi;
                nc_cuda_mxfp4_unpack_4b(w4, wlo, whi);
                int32_t dp = __dp4a(wlo, __ldg(&xqt[(size_t) bi * 8u + qword]), 0);
                dp         = __dp4a(whi, __ldg(&xqt[(size_t) bi * 8u + 4 + qword]), dp);
                acc += d * (float) dp;
            }
#else
            if (bi < nb) {
                const uint8_t * blk = r + (size_t) bi * 17u;
                const float     d   = nc_e8m0_half(__ldg(blk)) * __ldg(&xdt[bi]);
                uint32_t        w4  = 0;
                nc_dev_memcpy(&w4, blk + 1 + qword * 4, 4);
                const uint16_t  lh0 = lut[w4 & 0xffu];
                const uint16_t  lh1 = lut[(w4 >> 8) & 0xffu];
                const uint16_t  lh2 = lut[(w4 >> 16) & 0xffu];
                const uint16_t  lh3 = lut[w4 >> 24];
                const uint32_t  lo4 = (uint32_t) (lh0 & 0xffu) | ((uint32_t) (lh1 & 0xffu) << 8) |
                                      ((uint32_t) (lh2 & 0xffu) << 16) | ((uint32_t) (lh3 & 0xffu) << 24);
                const uint32_t  hi4 = (uint32_t) (lh0 >> 8) | ((uint32_t) (lh1 >> 8) << 8) |
                                      ((uint32_t) (lh2 >> 8) << 16) | ((uint32_t) (lh3 >> 8) << 24);
                int32_t dp = __dp4a(static_cast<int32_t>(lo4), __ldg(&xqt[(size_t) bi * 8u + qword]), 0);
                dp         = __dp4a(static_cast<int32_t>(hi4), __ldg(&xqt[(size_t) bi * 8u + 4 + qword]), dp);
                acc += d * (float) dp;
            }
#endif
        }
        const float s = nc_warp_sum(acc);
        if (lane == 0) {
            const float tv = 16.0f * tanhf(s / 16.0f);
            const float rv = fmaxf(tv, 0.0f);
            y[(size_t) (compact_y ? p0 : pair0) * n_out + row] = rv * rv;
        }
        return;
    }
    for (int c0 = p0; c0 < p1; c0 += 8) {
        const int m = (p1 - c0 < 8) ? (p1 - c0) : 8;
        int32_t   pairs[8];
        const int32_t * xqp[8];
        const float *   xdp[8];
        float     acc[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < m) {
                pairs[j] = sorted_pairs[c0 + j];
                const int t = pairs[j] / k;
                xqp[j] = xq + (size_t) t * (size_t) nb * 8u + qword;
                xdp[j] = xd + (size_t) t * (size_t) nb;
            } else {
                pairs[j] = 0;
                xqp[j] = xq + qword;
                xdp[j] = xd;
            }
            acc[j] = 0.0f;
        }
        if (m == 8) {
            for (int b = 0; b < nb; b += 8) {
                const int bi = b + blk_in_8;
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
                const int n_here = (nb - b < 8) ? (nb - b) : 8;
                uint8_t   sc_b   = 0u;
                uint32_t  w4     = 0u;
                nc_cuda_load_8blk_warp(r + (size_t) b * 17u, n_here, lane, s_w[warp], sc_b, w4);
                if (bi < nb) {
                    const float dw = nc_e8m0_half(sc_b);
                    int32_t wlo, whi;
                    nc_cuda_mxfp4_unpack_4b(w4, wlo, whi);
                    const size_t bi8 = (size_t) bi * 8u;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float   d   = dw * __ldg(&xdp[j][bi]);
                        const int32_t xlo = __ldg(&xqp[j][bi8]);
                        const int32_t xhi = __ldg(&xqp[j][bi8 + 4u]);
                        int32_t       dp  = __dp4a(wlo, xlo, 0);
                        dp                = __dp4a(whi, xhi, dp);
                        acc[j] += d * (float) dp;
                    }
                }
#else
                if (bi < nb) {
                    const uint8_t * blk = r + (size_t) bi * 17u;
                    const float     dw  = nc_e8m0_half(__ldg(blk));
                    uint32_t        w4  = 0;
                    nc_dev_memcpy(&w4, blk + 1 + qword * 4, 4);
                    const uint16_t  lh0 = lut[w4 & 0xffu];
                    const uint16_t  lh1 = lut[(w4 >> 8) & 0xffu];
                    const uint16_t  lh2 = lut[(w4 >> 16) & 0xffu];
                    const uint16_t  lh3 = lut[w4 >> 24];
                    const int32_t   wlo = static_cast<int32_t>((uint32_t) (lh0 & 0xffu) | ((uint32_t) (lh1 & 0xffu) << 8) |
                                                               ((uint32_t) (lh2 & 0xffu) << 16) | ((uint32_t) (lh3 & 0xffu) << 24));
                    const int32_t   whi = static_cast<int32_t>((uint32_t) (lh0 >> 8) | ((uint32_t) (lh1 >> 8) << 8) |
                                                               ((uint32_t) (lh2 >> 8) << 16) | ((uint32_t) (lh3 >> 8) << 24));
                    const size_t bi8 = (size_t) bi * 8u;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float   d   = dw * __ldg(&xdp[j][bi]);
                        const int32_t xlo = __ldg(&xqp[j][bi8]);
                        const int32_t xhi = __ldg(&xqp[j][bi8 + 4u]);
                        int32_t       dp  = __dp4a(wlo, xlo, 0);
                        dp                = __dp4a(whi, xhi, dp);
                        acc[j] += d * (float) dp;
                    }
                }
#endif
            }
        } else {
            for (int b = 0; b < nb; b += 8) {
                const int bi = b + blk_in_8;
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
                const int n_here = (nb - b < 8) ? (nb - b) : 8;
                uint8_t   sc_b   = 0u;
                uint32_t  w4     = 0u;
                nc_cuda_load_8blk_warp(r + (size_t) b * 17u, n_here, lane, s_w[warp], sc_b, w4);
                if (bi < nb) {
                    const float dw = nc_e8m0_half(sc_b);
                    int32_t wlo, whi;
                    nc_cuda_mxfp4_unpack_4b(w4, wlo, whi);
                    const size_t bi8 = (size_t) bi * 8u;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (j < m) {
                            const float   d   = dw * __ldg(&xdp[j][bi]);
                            const int32_t xlo = __ldg(&xqp[j][bi8]);
                            const int32_t xhi = __ldg(&xqp[j][bi8 + 4u]);
                            int32_t       dp  = __dp4a(wlo, xlo, 0);
                            dp                = __dp4a(whi, xhi, dp);
                            acc[j] += d * (float) dp;
                        }
                    }
                }
#else
                if (bi < nb) {
                    const uint8_t * blk = r + (size_t) bi * 17u;
                    const float     dw  = nc_e8m0_half(__ldg(blk));
                    uint32_t        w4  = 0;
                    nc_dev_memcpy(&w4, blk + 1 + qword * 4, 4);
                    const uint16_t  lh0 = lut[w4 & 0xffu];
                    const uint16_t  lh1 = lut[(w4 >> 8) & 0xffu];
                    const uint16_t  lh2 = lut[(w4 >> 16) & 0xffu];
                    const uint16_t  lh3 = lut[w4 >> 24];
                    const int32_t   wlo = static_cast<int32_t>((uint32_t) (lh0 & 0xffu) | ((uint32_t) (lh1 & 0xffu) << 8) |
                                                               ((uint32_t) (lh2 & 0xffu) << 16) | ((uint32_t) (lh3 & 0xffu) << 24));
                    const int32_t   whi = static_cast<int32_t>((uint32_t) (lh0 >> 8) | ((uint32_t) (lh1 >> 8) << 8) |
                                                               ((uint32_t) (lh2 >> 8) << 16) | ((uint32_t) (lh3 >> 8) << 24));
                    const size_t bi8 = (size_t) bi * 8u;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (j < m) {
                            const float   d   = dw * __ldg(&xdp[j][bi]);
                            const int32_t xlo = __ldg(&xqp[j][bi8]);
                            const int32_t xhi = __ldg(&xqp[j][bi8 + 4u]);
                            int32_t       dp  = __dp4a(wlo, xlo, 0);
                            dp                = __dp4a(whi, xhi, dp);
                            acc[j] += d * (float) dp;
                        }
                    }
                }
#endif
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < m) {
                const float s = nc_warp_sum(acc[j]);
                if (lane == 0) {
                    const float tv = 16.0f * tanhf(s / 16.0f);
                    const float rv = fmaxf(tv, 0.0f);
                    y[(size_t) (compact_y ? (c0 + j) : pairs[j]) * n_out + row] = rv * rv;
                }
            }
        }
    }
#endif
}

__global__ void moe_down_slot_mxfp4_grouped_dp4a_kernel(const uint8_t * __restrict__ W,
                                                        const uint8_t * const * __restrict__ table,
                                                        uint64_t expert_stride, int n_in, int n_out,
                                                        const int32_t * __restrict__ uniq_eids,
                                                        const int32_t * __restrict__ exp_off,
                                                        const int32_t * __restrict__ sorted_pairs,
                                                        const int32_t * __restrict__ d_n_uniq,
                                                        const float * __restrict__ wts,
                                                        const int32_t * __restrict__ xq,
                                                        const float * __restrict__ xd,
                                                        float * __restrict__ slot_out,
                                                        bool compact_x = false) {
    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
#if defined(MAYA_USE_SYCL)
    __shared__ uint16_t lut[256];
    if (threadIdx.x < 256u) {
        const int idx = (int) threadIdx.x;
        lut[idx] = (uint16_t) nc_e2m1_i8_u8(idx & 15) | ((uint16_t) nc_e2m1_i8_u8(idx >> 4) << 8);
    }
    __syncthreads();
#elif !defined(MAYA_USE_HIP)
    __shared__ uint32_t s_w[8][36];
#endif
    const int warp = (int) threadIdx.x >> 5, lane = (int) threadIdx.x & 31;
#if defined(MAYA_USE_HIP)
    const int row0 = (int) blockIdx.x * 16 + warp;
    if (row0 >= n_out) { return; }
    const int  row1   = row0 + 8;
    const bool has_r1 = (row1 < n_out);

    const int       nb       = n_in >> 5;
    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }
    const uint8_t * r0       = exp_base + (size_t) row0 * (size_t) nb * 17u;
    const uint8_t * r1       = has_r1 ? (exp_base + (size_t) row1 * (size_t) nb * 17u) : r0;
    const int       p0       = exp_off[u];
    const int       p1       = exp_off[u + 1];
    const int       blk_in_8 = lane >> 2;
    const int       qword    = lane & 3;

    for (int c0 = p0; c0 < p1; c0 += 16) {
        const int m = (p1 - c0 < 16) ? (p1 - c0) : 16;
        if (m <= 1) {
            nc_hip_moe_down_chunk_2r<1>(r0, r1, has_r1, row0, row1, nb, n_out, sorted_pairs, wts, c0, m, lane, blk_in_8, qword, xq, xd, slot_out);
        } else if (m <= 2) {
            nc_hip_moe_down_chunk_2r<2>(r0, r1, has_r1, row0, row1, nb, n_out, sorted_pairs, wts, c0, m, lane, blk_in_8, qword, xq, xd, slot_out);
        } else if (m <= 4) {
            nc_hip_moe_down_chunk_2r<4>(r0, r1, has_r1, row0, row1, nb, n_out, sorted_pairs, wts, c0, m, lane, blk_in_8, qword, xq, xd, slot_out);
        } else if (m <= 8) {
            nc_hip_moe_down_chunk_2r<8>(r0, r1, has_r1, row0, row1, nb, n_out, sorted_pairs, wts, c0, m, lane, blk_in_8, qword, xq, xd, slot_out);
        } else if (m <= 12) {
            nc_hip_moe_down_chunk_2r<12>(r0, r1, has_r1, row0, row1, nb, n_out, sorted_pairs, wts, c0, m, lane, blk_in_8, qword, xq, xd, slot_out);
        } else {
            nc_hip_moe_down_chunk_2r<16>(r0, r1, has_r1, row0, row1, nb, n_out, sorted_pairs, wts, c0, m, lane, blk_in_8, qword, xq, xd, slot_out);
        }
    }
#else
    const int row  = (int) blockIdx.x * ((int) blockDim.x >> 5) + warp;
    if (row >= n_out) { return; }

    const int       nb       = n_in >> 5;
    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    if (!exp_base) { return; }
    const uint8_t * r        = exp_base + (size_t) row * (size_t) nb * 17u;
    const int       p0       = exp_off[u];
    const int       p1       = exp_off[u + 1];
    const int       blk_in_8 = lane >> 2;
    const int       qword    = lane & 3;

    if (p1 - p0 == 1) {
        const int   pr  = sorted_pairs[p0];
        const int   sp  = compact_x ? p0 : pr;
        const float wt0 = wts[pr];
        const int32_t * xqs = xq + (size_t) sp * (size_t) nb * 8u;
        const float *   xds = xd + (size_t) sp * (size_t) nb;
        float acc = 0.0f;
        for (int b = 0; b < nb; b += 8) {
            const int bi = b + blk_in_8;
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
            const int n_here = (nb - b < 8) ? (nb - b) : 8;
            uint8_t   sc_b   = 0u;
            uint32_t  w4     = 0u;
            nc_cuda_load_8blk_warp(r + (size_t) b * 17u, n_here, lane, s_w[warp], sc_b, w4);
            if (bi < nb) {
                const float d = nc_e8m0_half(sc_b) * __ldg(&xds[bi]);
                int32_t wlo, whi;
                nc_cuda_mxfp4_unpack_4b(w4, wlo, whi);
                int32_t dp = __dp4a(wlo, __ldg(&xqs[(size_t) bi * 8u + qword]), 0);
                dp         = __dp4a(whi, __ldg(&xqs[(size_t) bi * 8u + 4 + qword]), dp);
                acc += d * (float) dp;
            }
#else
            if (bi < nb) {
                const uint8_t * blk = r + (size_t) bi * 17u;
                const float     d   = nc_e8m0_half(__ldg(blk)) * __ldg(&xds[bi]);
                uint32_t        w4  = 0;
                nc_dev_memcpy(&w4, blk + 1 + qword * 4, 4);
                const uint16_t  lh0 = lut[w4 & 0xffu];
                const uint16_t  lh1 = lut[(w4 >> 8) & 0xffu];
                const uint16_t  lh2 = lut[(w4 >> 16) & 0xffu];
                const uint16_t  lh3 = lut[w4 >> 24];
                const uint32_t  lo4 = (uint32_t) (lh0 & 0xffu) | ((uint32_t) (lh1 & 0xffu) << 8) |
                                      ((uint32_t) (lh2 & 0xffu) << 16) | ((uint32_t) (lh3 & 0xffu) << 24);
                const uint32_t  hi4 = (uint32_t) (lh0 >> 8) | ((uint32_t) (lh1 >> 8) << 8) |
                                      ((uint32_t) (lh2 >> 8) << 16) | ((uint32_t) (lh3 >> 8) << 24);
                int32_t dp = __dp4a(static_cast<int32_t>(lo4), __ldg(&xqs[(size_t) bi * 8u + qword]), 0);
                dp         = __dp4a(static_cast<int32_t>(hi4), __ldg(&xqs[(size_t) bi * 8u + 4 + qword]), dp);
                acc += d * (float) dp;
            }
#endif
        }
        const float s = nc_warp_sum(acc);
        if (lane == 0) { slot_out[(size_t) pr * n_out + row] = wt0 * s; }
        return;
    }
    for (int c0 = p0; c0 < p1; c0 += 8) {
        const int m = (p1 - c0 < 8) ? (p1 - c0) : 8;
        int32_t   pairs[8];
        const int32_t * xqp[8];
        const float *   xdp[8];
        float     wt[8];
        float     acc[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < m) {
                pairs[j] = sorted_pairs[c0 + j];
                const int sp = compact_x ? (c0 + j) : pairs[j];
                wt[j]    = wts[pairs[j]];
                xqp[j]   = xq + (size_t) sp * (size_t) nb * 8u + qword;
                xdp[j]   = xd + (size_t) sp * (size_t) nb;
            } else {
                pairs[j] = 0;
                wt[j]    = 0.0f;
                xqp[j]   = xq + qword;
                xdp[j]   = xd;
            }
            acc[j] = 0.0f;
        }
        if (m == 8) {
            for (int b = 0; b < nb; b += 8) {
                const int bi = b + blk_in_8;
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
                const int n_here = (nb - b < 8) ? (nb - b) : 8;
                uint8_t   sc_b   = 0u;
                uint32_t  w4     = 0u;
                nc_cuda_load_8blk_warp(r + (size_t) b * 17u, n_here, lane, s_w[warp], sc_b, w4);
                if (bi < nb) {
                    const float dw = nc_e8m0_half(sc_b);
                    int32_t wlo, whi;
                    nc_cuda_mxfp4_unpack_4b(w4, wlo, whi);
                    const size_t bi8 = (size_t) bi * 8u;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float   d   = dw * __ldg(&xdp[j][bi]);
                        const int32_t xlo = __ldg(&xqp[j][bi8]);
                        const int32_t xhi = __ldg(&xqp[j][bi8 + 4u]);
                        int32_t       dp  = __dp4a(wlo, xlo, 0);
                        dp                = __dp4a(whi, xhi, dp);
                        acc[j] += d * (float) dp;
                    }
                }
#else
                if (bi < nb) {
                    const uint8_t * blk = r + (size_t) bi * 17u;
                    const float     dw  = nc_e8m0_half(__ldg(blk));
                    uint32_t        w4  = 0;
                    nc_dev_memcpy(&w4, blk + 1 + qword * 4, 4);
                    const uint16_t  lh0 = lut[w4 & 0xffu];
                    const uint16_t  lh1 = lut[(w4 >> 8) & 0xffu];
                    const uint16_t  lh2 = lut[(w4 >> 16) & 0xffu];
                    const uint16_t  lh3 = lut[w4 >> 24];
                    const int32_t   wlo = static_cast<int32_t>((uint32_t) (lh0 & 0xffu) | ((uint32_t) (lh1 & 0xffu) << 8) |
                                                               ((uint32_t) (lh2 & 0xffu) << 16) | ((uint32_t) (lh3 & 0xffu) << 24));
                    const int32_t   whi = static_cast<int32_t>((uint32_t) (lh0 >> 8) | ((uint32_t) (lh1 >> 8) << 8) |
                                                               ((uint32_t) (lh2 >> 8) << 16) | ((uint32_t) (lh3 >> 8) << 24));
                    const size_t bi8 = (size_t) bi * 8u;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const float   d   = dw * __ldg(&xdp[j][bi]);
                        const int32_t xlo = __ldg(&xqp[j][bi8]);
                        const int32_t xhi = __ldg(&xqp[j][bi8 + 4u]);
                        int32_t       dp  = __dp4a(wlo, xlo, 0);
                        dp                = __dp4a(whi, xhi, dp);
                        acc[j] += d * (float) dp;
                    }
                }
#endif
            }
        } else {
            for (int b = 0; b < nb; b += 8) {
                const int bi = b + blk_in_8;
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
                const int n_here = (nb - b < 8) ? (nb - b) : 8;
                uint8_t   sc_b   = 0u;
                uint32_t  w4     = 0u;
                nc_cuda_load_8blk_warp(r + (size_t) b * 17u, n_here, lane, s_w[warp], sc_b, w4);
                if (bi < nb) {
                    const float dw = nc_e8m0_half(sc_b);
                    int32_t wlo, whi;
                    nc_cuda_mxfp4_unpack_4b(w4, wlo, whi);
                    const size_t bi8 = (size_t) bi * 8u;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (j < m) {
                            const float   d   = dw * __ldg(&xdp[j][bi]);
                            const int32_t xlo = __ldg(&xqp[j][bi8]);
                            const int32_t xhi = __ldg(&xqp[j][bi8 + 4u]);
                            int32_t       dp  = __dp4a(wlo, xlo, 0);
                            dp                = __dp4a(whi, xhi, dp);
                            acc[j] += d * (float) dp;
                        }
                    }
                }
#else
                if (bi < nb) {
                    const uint8_t * blk = r + (size_t) bi * 17u;
                    const float     dw  = nc_e8m0_half(__ldg(blk));
                    uint32_t        w4  = 0;
                    nc_dev_memcpy(&w4, blk + 1 + qword * 4, 4);
                    const uint16_t  lh0 = lut[w4 & 0xffu];
                    const uint16_t  lh1 = lut[(w4 >> 8) & 0xffu];
                    const uint16_t  lh2 = lut[(w4 >> 16) & 0xffu];
                    const uint16_t  lh3 = lut[w4 >> 24];
                    const int32_t   wlo = static_cast<int32_t>((uint32_t) (lh0 & 0xffu) | ((uint32_t) (lh1 & 0xffu) << 8) |
                                                               ((uint32_t) (lh2 & 0xffu) << 16) | ((uint32_t) (lh3 & 0xffu) << 24));
                    const int32_t   whi = static_cast<int32_t>((uint32_t) (lh0 >> 8) | ((uint32_t) (lh1 >> 8) << 8) |
                                                               ((uint32_t) (lh2 >> 8) << 16) | ((uint32_t) (lh3 >> 8) << 24));
                    const size_t bi8 = (size_t) bi * 8u;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (j < m) {
                            const float   d   = dw * __ldg(&xdp[j][bi]);
                            const int32_t xlo = __ldg(&xqp[j][bi8]);
                            const int32_t xhi = __ldg(&xqp[j][bi8 + 4u]);
                            int32_t       dp  = __dp4a(wlo, xlo, 0);
                            dp                = __dp4a(whi, xhi, dp);
                            acc[j] += d * (float) dp;
                        }
                    }
                }
#endif
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < m) {
                const float s = nc_warp_sum(acc[j]);
                if (lane == 0) { slot_out[(size_t) pairs[j] * n_out + row] = wt[j] * s; }
            }
        }
    }
#endif
}

__global__ void pack_helper_req_kernel(const float * __restrict__ latent, const int32_t * __restrict__ ids,
                                       const float * __restrict__ wts, int n_lat, int n_kw,
                                       uint32_t * __restrict__ dst_u32) {
    const int tot = n_lat + 2 * n_kw;
    const int i   = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= tot) { return; }
    if (i < n_lat) {
        dst_u32[i] = __float_as_uint(latent[i]);
    } else if (i < n_lat + n_kw) {
        dst_u32[i] = static_cast<uint32_t>(ids[i - n_lat]);
    } else {
        dst_u32[i] = __float_as_uint(wts[i - n_lat - n_kw]);
    }
}

#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
// Zero-LUT branchless E2M1*2 -> IEEE-754 FP16 bit decoder:
// m = c & 7: 0->0x0000, 1->0x3C00 (1.0), 2..7 -> 0x3C00 + (m << 9) (2,3,4,6,8,12), sign = (c & 8) << 12.
__device__ __forceinline__ uint16_t nc_e2m1_x2_f16_bits(uint32_t c) {
    const uint32_t m = c & 7u;
    const uint32_t mag = (m == 0u) ? 0u : (0x3c00u + ((m >= 2u) ? (m << 9) : 0u));
    return (uint16_t) (((c & 8u) << 12) | mag);
}
__device__ __forceinline__ __half2 nc_e2m1_pair_h2(uint32_t c0, uint32_t c1) {
    const uint32_t packed = (uint32_t) nc_e2m1_x2_f16_bits(c0) | ((uint32_t) nc_e2m1_x2_f16_bits(c1) << 16);
    return *reinterpret_cast<const __half2 *>(&packed);
}

// Grouped MXFP4 WMMA Tensor Core kernels for prefill (T >= 32): 64x64x32 CTA, 256 threads (8 warps, 4x2, 1x2 WMMA tiles/warp).
// Branchless register FP16 E2M1 decode + __hmul2 (zero LUT bank conflicts, 4 bytes/thread, 2x larger token tile BN=64).
__global__ void moe_up_mxfp4_grouped_wmma_kernel(const uint8_t * __restrict__ W,
                                                 const uint8_t * const * __restrict__ table,
                                                 uint64_t expert_stride, int n_in, int n_out, int k,
                                                 const int32_t * __restrict__ uniq_eids,
                                                 const int32_t * __restrict__ exp_off,
                                                 const int32_t * __restrict__ sorted_pairs,
                                                 const int32_t * __restrict__ d_n_uniq,
                                                 const __half * __restrict__ x16,
                                                 const float * __restrict__ x16_scale,
                                                 __half * __restrict__ y_h) {
    using namespace nvcuda;
    __shared__ union {
        struct {
            __half W[64 * 40];
            __half X[64 * 40];
        } ab;
        float C[8 * 256];
    } sm;
    __shared__ int32_t s_pairs[64];
    __shared__ int32_t s_toks[64];
    __shared__ float   s_xsc[64];

    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int w_row = warp & 3;   // 0..3 -> 64 rows
    const int w_col = warp >> 2;  // 0..1 -> 2x32 = 64 cols
    const int row0  = (int) blockIdx.x * 64;
    const int nb    = n_in >> 5;
    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    const int       p0       = exp_off[u];
    const int       p1       = exp_off[u + 1];

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0, fb1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float>                fc0, fc1;

    for (int c0 = p0; c0 < p1; c0 += 64) {
        const int m = (p1 - c0 < 64) ? (p1 - c0) : 64;
        if (tid < 64) {
            if (tid < m) {
                const int32_t pr = sorted_pairs[c0 + tid];
                const int32_t tk = pr / k;
                s_pairs[tid] = pr;
                s_toks[tid]  = tk;
                s_xsc[tid]   = x16_scale[tk];
            } else {
                s_pairs[tid] = 0; s_toks[tid] = 0; s_xsc[tid] = 0.0f;
            }
        }
        __syncthreads();
        wmma::fill_fragment(fc0, 0.0f);
        wmma::fill_fragment(fc1, 0.0f);
        const bool do0 = (w_col * 32 < m);
        const bool do1 = (w_col * 32 + 16 < m);

        for (int b = 0; b < nb; ++b) {
            // 256 threads load 64 rows x 16 bytes = 4 bytes/thread (8 FP4 elements -> two uint2 stores)
            {
                const int rr = tid >> 2;
                const int q4 = tid & 3;
                const int gr = row0 + rr;
                uint2 * dst_lo = reinterpret_cast<uint2 *>(sm.ab.W + rr * 40 + q4 * 4);
                uint2 * dst_hi = reinterpret_cast<uint2 *>(sm.ab.W + rr * 40 + 16 + q4 * 4);
                if (gr < n_out) {
                    const uint8_t * blk = exp_base + ((size_t) gr * (size_t) nb + (size_t) b) * 17u;
                    const __half2   dh2 = __half2half2(__float2half_rn(nc_e8m0_half(__ldg(blk))));
                    const uint8_t * p   = blk + 1 + q4 * 4;
                    const uint32_t v0 = (uint32_t) __ldg(p);
                    const uint32_t v1 = (uint32_t) __ldg(p + 1);
                    const uint32_t v2 = (uint32_t) __ldg(p + 2);
                    const uint32_t v3 = (uint32_t) __ldg(p + 3);
                    __half2 lo_h[2], hi_h[2];
                    lo_h[0] = __hmul2(nc_e2m1_pair_h2(v0 & 15u, v1 & 15u), dh2);
                    lo_h[1] = __hmul2(nc_e2m1_pair_h2(v2 & 15u, v3 & 15u), dh2);
                    hi_h[0] = __hmul2(nc_e2m1_pair_h2(v0 >> 4, v1 >> 4), dh2);
                    hi_h[1] = __hmul2(nc_e2m1_pair_h2(v2 >> 4, v3 >> 4), dh2);
                    *dst_lo = *reinterpret_cast<const uint2 *>(lo_h);
                    *dst_hi = *reinterpret_cast<const uint2 *>(hi_h);
                } else {
                    *dst_lo = make_uint2(0u, 0u);
                    *dst_hi = make_uint2(0u, 0u);
                }
            }
            // 256 threads load 64 tokens x 32 half (1 uint4/thread)
            {
                const int tt = tid >> 2;
                const int c8 = (tid & 3) * 8;
                const uint4 xv = (tt < m)
                    ? __ldg(reinterpret_cast<const uint4 *>(x16 + (size_t) s_toks[tt] * (size_t) n_in + (size_t) b * 32u + c8))
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4 *>(sm.ab.X + tt * 40 + c8) = xv;
            }
            __syncthreads();
            if (do0) {
                #pragma unroll
                for (int kk = 0; kk < 32; kk += 16) {
                    wmma::load_matrix_sync(fa, sm.ab.W + w_row * 16 * 40 + kk, 40);
                    wmma::load_matrix_sync(fb0, sm.ab.X + (w_col * 32 + 0) * 40 + kk, 40);
                    wmma::mma_sync(fc0, fa, fb0, fc0);
                    if (do1) {
                        wmma::load_matrix_sync(fb1, sm.ab.X + (w_col * 32 + 16) * 40 + kk, 40);
                        wmma::mma_sync(fc1, fa, fb1, fc1);
                    }
                }
            }
            __syncthreads();
        }
        float * warp_C = sm.C + warp * 256;
        if (do0) {
            wmma::store_matrix_sync(warp_C, fc0, 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int lr = e >> 4;
                const int lc = w_col * 32 + (e & 15);
                const int gr = row0 + w_row * 16 + lr;
                if (gr < n_out && lc < m) {
                    float v = warp_C[e] * s_xsc[lc];
                    v = 16.0f * tanhf(v / 16.0f);
                    v = fmaxf(v, 0.0f);
                    y_h[(size_t) s_pairs[lc] * (size_t) n_out + (size_t) gr] = __float2half_rn(v * v);
                }
            }
            __syncwarp();
        }
        if (do1) {
            wmma::store_matrix_sync(warp_C, fc1, 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int lr = e >> 4;
                const int lc = w_col * 32 + 16 + (e & 15);
                const int gr = row0 + w_row * 16 + lr;
                if (gr < n_out && lc < m) {
                    float v = warp_C[e] * s_xsc[lc];
                    v = 16.0f * tanhf(v / 16.0f);
                    v = fmaxf(v, 0.0f);
                    y_h[(size_t) s_pairs[lc] * (size_t) n_out + (size_t) gr] = __float2half_rn(v * v);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void moe_down_slot_mxfp4_grouped_wmma_kernel(const uint8_t * __restrict__ W,
                                                        const uint8_t * const * __restrict__ table,
                                                        uint64_t expert_stride, int n_in, int n_out,
                                                        const int32_t * __restrict__ uniq_eids,
                                                        const int32_t * __restrict__ exp_off,
                                                        const int32_t * __restrict__ sorted_pairs,
                                                        const int32_t * __restrict__ d_n_uniq,
                                                        const float * __restrict__ wts,
                                                        const __half * __restrict__ x_h,
                                                        float * __restrict__ slot_out) {
    using namespace nvcuda;
    __shared__ union {
        struct {
            __half W[64 * 40];
            __half X[64 * 40];
        } ab;
        float C[8 * 256];
    } sm;
    __shared__ int32_t s_pairs[64];
    __shared__ float   s_wts[64];

    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int w_row = warp & 3;
    const int w_col = warp >> 2;
    const int row0  = (int) blockIdx.x * 64;
    const int nb    = n_in >> 5;
    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    const int       p0       = exp_off[u];
    const int       p1       = exp_off[u + 1];

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0, fb1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float>                fc0, fc1;

    for (int c0 = p0; c0 < p1; c0 += 64) {
        const int m = (p1 - c0 < 64) ? (p1 - c0) : 64;
        if (tid < 64) {
            if (tid < m) {
                const int32_t pr = sorted_pairs[c0 + tid];
                s_pairs[tid] = pr;
                s_wts[tid]   = wts[pr];
            } else {
                s_pairs[tid] = 0; s_wts[tid] = 0.0f;
            }
        }
        __syncthreads();
        wmma::fill_fragment(fc0, 0.0f);
        wmma::fill_fragment(fc1, 0.0f);
        const bool do0 = (w_col * 32 < m);
        const bool do1 = (w_col * 32 + 16 < m);

        for (int b = 0; b < nb; ++b) {
            {
                const int rr = tid >> 2;
                const int q4 = tid & 3;
                const int gr = row0 + rr;
                uint2 * dst_lo = reinterpret_cast<uint2 *>(sm.ab.W + rr * 40 + q4 * 4);
                uint2 * dst_hi = reinterpret_cast<uint2 *>(sm.ab.W + rr * 40 + 16 + q4 * 4);
                if (gr < n_out) {
                    const uint8_t * blk = exp_base + ((size_t) gr * (size_t) nb + (size_t) b) * 17u;
                    const __half2   dh2 = __half2half2(__float2half_rn(nc_e8m0_half(__ldg(blk))));
                    const uint8_t * p   = blk + 1 + q4 * 4;
                    const uint32_t v0 = (uint32_t) __ldg(p);
                    const uint32_t v1 = (uint32_t) __ldg(p + 1);
                    const uint32_t v2 = (uint32_t) __ldg(p + 2);
                    const uint32_t v3 = (uint32_t) __ldg(p + 3);
                    __half2 lo_h[2], hi_h[2];
                    lo_h[0] = __hmul2(nc_e2m1_pair_h2(v0 & 15u, v1 & 15u), dh2);
                    lo_h[1] = __hmul2(nc_e2m1_pair_h2(v2 & 15u, v3 & 15u), dh2);
                    hi_h[0] = __hmul2(nc_e2m1_pair_h2(v0 >> 4, v1 >> 4), dh2);
                    hi_h[1] = __hmul2(nc_e2m1_pair_h2(v2 >> 4, v3 >> 4), dh2);
                    *dst_lo = *reinterpret_cast<const uint2 *>(lo_h);
                    *dst_hi = *reinterpret_cast<const uint2 *>(hi_h);
                } else {
                    *dst_lo = make_uint2(0u, 0u);
                    *dst_hi = make_uint2(0u, 0u);
                }
            }
            {
                const int tt = tid >> 2;
                const int c8 = (tid & 3) * 8;
                const uint4 xv = (tt < m)
                    ? __ldg(reinterpret_cast<const uint4 *>(x_h + (size_t) s_pairs[tt] * (size_t) n_in + (size_t) b * 32u + c8))
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4 *>(sm.ab.X + tt * 40 + c8) = xv;
            }
            __syncthreads();
            if (do0) {
                #pragma unroll
                for (int kk = 0; kk < 32; kk += 16) {
                    wmma::load_matrix_sync(fa, sm.ab.W + w_row * 16 * 40 + kk, 40);
                    wmma::load_matrix_sync(fb0, sm.ab.X + (w_col * 32 + 0) * 40 + kk, 40);
                    wmma::mma_sync(fc0, fa, fb0, fc0);
                    if (do1) {
                        wmma::load_matrix_sync(fb1, sm.ab.X + (w_col * 32 + 16) * 40 + kk, 40);
                        wmma::mma_sync(fc1, fa, fb1, fc1);
                    }
                }
            }
            __syncthreads();
        }
        float * warp_C = sm.C + warp * 256;
        if (do0) {
            wmma::store_matrix_sync(warp_C, fc0, 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int lr = e >> 4;
                const int lc = w_col * 32 + (e & 15);
                const int gr = row0 + w_row * 16 + lr;
                if (gr < n_out && lc < m) {
                    slot_out[(size_t) s_pairs[lc] * (size_t) n_out + (size_t) gr] = warp_C[e] * s_wts[lc];
                }
            }
            __syncwarp();
        }
        if (do1) {
            wmma::store_matrix_sync(warp_C, fc1, 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int lr = e >> 4;
                const int lc = w_col * 32 + 16 + (e & 15);
                const int gr = row0 + w_row * 16 + lr;
                if (gr < n_out && lc < m) {
                    slot_out[(size_t) s_pairs[lc] * (size_t) n_out + (size_t) gr] = warp_C[e] * s_wts[lc];
                }
            }
        }
        __syncthreads();
    }
}

// Adaptive BK=64 grouped MXFP4 WMMA kernels for (n_in % 64) == 0:
// - Cuts __syncthreads() in half, uses STS.128 for W & X (18 KB smem -> 4 CTAs/SM on Volta sm_70).
// - When an expert has m <= 32 tokens (~55% of experts at T=2048, ~98% at T<=1024), tiles 64x32 across all 8 warps
//   (4x2 warps of 16x16 -> 2x Tensor Core utilization vs 64x64 where warps 4..7 were idle) and halves X loads!
// - When m > 32, tiles 64x64 across all 8 warps (4x2 warps of 16x32), reading W once for up to 64 tokens.
__global__ __launch_bounds__(256, 2) void moe_up_mxfp4_grouped_wmma_k64_kernel(
    const uint8_t * __restrict__ W, const uint8_t * const * __restrict__ table, uint64_t expert_stride,
    int n_in, int n_out, int k, const int32_t * __restrict__ uniq_eids, const int32_t * __restrict__ exp_off,
    const int32_t * __restrict__ sorted_pairs, const int32_t * __restrict__ d_n_uniq,
    const __half * __restrict__ x16, const float * __restrict__ x16_scale, __half * __restrict__ y_h) {
    using namespace nvcuda;
    __shared__ __align__(16) union {
        struct {
            __half W[64 * 72];
            __half X[64 * 72];
        } ab;
        float C[8 * 256];
    } sm;
    __shared__ int32_t s_pairs[64];
    __shared__ int32_t s_toks[64];
    __shared__ float   s_xsc[64];

    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int w_row = warp & 3;
    const int w_col = warp >> 2;
    const int row0  = (int) blockIdx.x * 64;
    const int nb    = n_in >> 5;
    const int nk    = n_in >> 6;
    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    const int       p0       = exp_off[u];
    const int       p1       = exp_off[u + 1];

    const int rr = tid >> 2;         // 0..63
    const int bi = (tid >> 1) & 1;   // 0..1 (block within BK=64)
    const int hb = tid & 1;          // 0..1 (bytes 0..7 vs 8..15)
    const int gr_w = row0 + rr;
    uint4 * dst_w_lo = reinterpret_cast<uint4 *>(sm.ab.W + rr * 72 + bi * 32 + hb * 8);
    uint4 * dst_w_hi = reinterpret_cast<uint4 *>(sm.ab.W + rr * 72 + bi * 32 + 16 + hb * 8);

    const int xt = tid >> 3;         // 0..31
    const int xc = (tid & 7) << 3;   // 0, 8, ..., 56

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0, fb1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float>                fc0, fc1;

    for (int c0 = p0; c0 < p1; c0 += 64) {
        const int m = (p1 - c0 < 64) ? (p1 - c0) : 64;
        if (tid < 64) {
            if (tid < m) {
                const int32_t pr = sorted_pairs[c0 + tid];
                const int32_t tk = pr / k;
                s_pairs[tid] = pr;
                s_toks[tid]  = tk;
                s_xsc[tid]   = __ldg(&x16_scale[tk]);
            } else {
                s_pairs[tid] = 0; s_toks[tid] = 0; s_xsc[tid] = 0.0f;
            }
        }
        __syncthreads();
        const bool small_m = (m <= 32);
        wmma::fill_fragment(fc0, 0.0f);
        if (!small_m) { wmma::fill_fragment(fc1, 0.0f); }
        const bool do0 = small_m ? (w_col * 16 < m) : (w_col * 32 < m);
        const bool do1 = (!small_m) && (w_col * 32 + 16 < m);

        for (int b = 0; b < nk; ++b) {
            if (gr_w < n_out) {
                const uint8_t * blk = exp_base + ((size_t) gr_w * (size_t) nb + (size_t) (b * 2 + bi)) * 17u;
                const __half2   dh2 = __half2half2(__float2half_rn(nc_e8m0_half(__ldg(blk))));
                const uint8_t * p   = blk + 1 + hb * 8;
                const uint32_t v0 = (uint32_t) __ldg(p + 0), v1 = (uint32_t) __ldg(p + 1);
                const uint32_t v2 = (uint32_t) __ldg(p + 2), v3 = (uint32_t) __ldg(p + 3);
                const uint32_t v4 = (uint32_t) __ldg(p + 4), v5 = (uint32_t) __ldg(p + 5);
                const uint32_t v6 = (uint32_t) __ldg(p + 6), v7 = (uint32_t) __ldg(p + 7);
                alignas(16) __half2 lo_h[4];
                alignas(16) __half2 hi_h[4];
                lo_h[0] = __hmul2(nc_e2m1_pair_h2(v0 & 15u, v1 & 15u), dh2);
                lo_h[1] = __hmul2(nc_e2m1_pair_h2(v2 & 15u, v3 & 15u), dh2);
                lo_h[2] = __hmul2(nc_e2m1_pair_h2(v4 & 15u, v5 & 15u), dh2);
                lo_h[3] = __hmul2(nc_e2m1_pair_h2(v6 & 15u, v7 & 15u), dh2);
                hi_h[0] = __hmul2(nc_e2m1_pair_h2(v0 >> 4, v1 >> 4), dh2);
                hi_h[1] = __hmul2(nc_e2m1_pair_h2(v2 >> 4, v3 >> 4), dh2);
                hi_h[2] = __hmul2(nc_e2m1_pair_h2(v4 >> 4, v5 >> 4), dh2);
                hi_h[3] = __hmul2(nc_e2m1_pair_h2(v6 >> 4, v7 >> 4), dh2);
                *dst_w_lo = *reinterpret_cast<const uint4 *>(lo_h);
                *dst_w_hi = *reinterpret_cast<const uint4 *>(hi_h);
            } else {
                *dst_w_lo = make_uint4(0u, 0u, 0u, 0u);
                *dst_w_hi = make_uint4(0u, 0u, 0u, 0u);
            }
            const size_t k_off = (size_t) b * 64u + (size_t) xc;
            *reinterpret_cast<uint4 *>(sm.ab.X + xt * 72 + xc) = (xt < m)
                ? __ldg(reinterpret_cast<const uint4 *>(x16 + (size_t) s_toks[xt] * (size_t) n_in + k_off))
                : make_uint4(0u, 0u, 0u, 0u);
            if (!small_m) {
                const int tt1 = xt + 32;
                *reinterpret_cast<uint4 *>(sm.ab.X + tt1 * 72 + xc) = (tt1 < m)
                    ? __ldg(reinterpret_cast<const uint4 *>(x16 + (size_t) s_toks[tt1] * (size_t) n_in + k_off))
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();
            if (small_m) {
                if (do0) {
                    #pragma unroll
                    for (int kk = 0; kk < 64; kk += 16) {
                        wmma::load_matrix_sync(fa,  sm.ab.W + w_row * 16 * 72 + kk, 72);
                        wmma::load_matrix_sync(fb0, sm.ab.X + w_col * 16 * 72 + kk, 72);
                        wmma::mma_sync(fc0, fa, fb0, fc0);
                    }
                }
            } else if (do0) {
                #pragma unroll
                for (int kk = 0; kk < 64; kk += 16) {
                    wmma::load_matrix_sync(fa,  sm.ab.W + w_row * 16 * 72 + kk, 72);
                    wmma::load_matrix_sync(fb0, sm.ab.X + (w_col * 32 + 0) * 72 + kk, 72);
                    wmma::mma_sync(fc0, fa, fb0, fc0);
                    if (do1) {
                        wmma::load_matrix_sync(fb1, sm.ab.X + (w_col * 32 + 16) * 72 + kk, 72);
                        wmma::mma_sync(fc1, fa, fb1, fc1);
                    }
                }
            }
            __syncthreads();
        }
        float * warp_C = sm.C + warp * 256;
        const int c_base = small_m ? (w_col * 16) : (w_col * 32);
        if (do0) {
            wmma::store_matrix_sync(warp_C, fc0, 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int lr = e >> 4;
                const int lc = c_base + (e & 15);
                const int gr = row0 + w_row * 16 + lr;
                if (gr < n_out && lc < m) {
                    float v = warp_C[e] * s_xsc[lc];
                    v = 16.0f * tanhf(v / 16.0f);
                    v = fmaxf(v, 0.0f);
                    y_h[(size_t) s_pairs[lc] * (size_t) n_out + (size_t) gr] = __float2half_rn(v * v);
                }
            }
            __syncwarp();
        }
        if (do1) {
            wmma::store_matrix_sync(warp_C, fc1, 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int lr = e >> 4;
                const int lc = c_base + 16 + (e & 15);
                const int gr = row0 + w_row * 16 + lr;
                if (gr < n_out && lc < m) {
                    float v = warp_C[e] * s_xsc[lc];
                    v = 16.0f * tanhf(v / 16.0f);
                    v = fmaxf(v, 0.0f);
                    y_h[(size_t) s_pairs[lc] * (size_t) n_out + (size_t) gr] = __float2half_rn(v * v);
                }
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256, 2) void moe_down_slot_mxfp4_grouped_wmma_k64_kernel(
    const uint8_t * __restrict__ W, const uint8_t * const * __restrict__ table, uint64_t expert_stride,
    int n_in, int n_out, const int32_t * __restrict__ uniq_eids, const int32_t * __restrict__ exp_off,
    const int32_t * __restrict__ sorted_pairs, const int32_t * __restrict__ d_n_uniq,
    const float * __restrict__ wts, const __half * __restrict__ x_h, float * __restrict__ slot_out) {
    using namespace nvcuda;
    __shared__ __align__(16) union {
        struct {
            __half W[64 * 72];
            __half X[64 * 72];
        } ab;
        float C[8 * 256];
    } sm;
    __shared__ int32_t s_pairs[64];
    __shared__ float   s_wts[64];

    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int w_row = warp & 3;
    const int w_col = warp >> 2;
    const int row0  = (int) blockIdx.x * 64;
    const int nb    = n_in >> 5;
    const int nk    = n_in >> 6;
    const int32_t   eid      = uniq_eids[u];
    const uint8_t * exp_base = table ? table[eid] : (W + (uint64_t) eid * expert_stride);
    const int       p0       = exp_off[u];
    const int       p1       = exp_off[u + 1];

    const int rr = tid >> 2;
    const int bi = (tid >> 1) & 1;
    const int hb = tid & 1;
    const int gr_w = row0 + rr;
    uint4 * dst_w_lo = reinterpret_cast<uint4 *>(sm.ab.W + rr * 72 + bi * 32 + hb * 8);
    uint4 * dst_w_hi = reinterpret_cast<uint4 *>(sm.ab.W + rr * 72 + bi * 32 + 16 + hb * 8);

    const int xt = tid >> 3;
    const int xc = (tid & 7) << 3;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb0, fb1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float>                fc0, fc1;

    for (int c0 = p0; c0 < p1; c0 += 64) {
        const int m = (p1 - c0 < 64) ? (p1 - c0) : 64;
        if (tid < 64) {
            if (tid < m) {
                const int32_t pr = sorted_pairs[c0 + tid];
                s_pairs[tid] = pr;
                s_wts[tid]   = __ldg(&wts[pr]);
            } else {
                s_pairs[tid] = 0; s_wts[tid] = 0.0f;
            }
        }
        __syncthreads();
        const bool small_m = (m <= 32);
        wmma::fill_fragment(fc0, 0.0f);
        if (!small_m) { wmma::fill_fragment(fc1, 0.0f); }
        const bool do0 = small_m ? (w_col * 16 < m) : (w_col * 32 < m);
        const bool do1 = (!small_m) && (w_col * 32 + 16 < m);

        for (int b = 0; b < nk; ++b) {
            if (gr_w < n_out) {
                const uint8_t * blk = exp_base + ((size_t) gr_w * (size_t) nb + (size_t) (b * 2 + bi)) * 17u;
                const __half2   dh2 = __half2half2(__float2half_rn(nc_e8m0_half(__ldg(blk))));
                const uint8_t * p   = blk + 1 + hb * 8;
                const uint32_t v0 = (uint32_t) __ldg(p + 0), v1 = (uint32_t) __ldg(p + 1);
                const uint32_t v2 = (uint32_t) __ldg(p + 2), v3 = (uint32_t) __ldg(p + 3);
                const uint32_t v4 = (uint32_t) __ldg(p + 4), v5 = (uint32_t) __ldg(p + 5);
                const uint32_t v6 = (uint32_t) __ldg(p + 6), v7 = (uint32_t) __ldg(p + 7);
                alignas(16) __half2 lo_h[4];
                alignas(16) __half2 hi_h[4];
                lo_h[0] = __hmul2(nc_e2m1_pair_h2(v0 & 15u, v1 & 15u), dh2);
                lo_h[1] = __hmul2(nc_e2m1_pair_h2(v2 & 15u, v3 & 15u), dh2);
                lo_h[2] = __hmul2(nc_e2m1_pair_h2(v4 & 15u, v5 & 15u), dh2);
                lo_h[3] = __hmul2(nc_e2m1_pair_h2(v6 & 15u, v7 & 15u), dh2);
                hi_h[0] = __hmul2(nc_e2m1_pair_h2(v0 >> 4, v1 >> 4), dh2);
                hi_h[1] = __hmul2(nc_e2m1_pair_h2(v2 >> 4, v3 >> 4), dh2);
                hi_h[2] = __hmul2(nc_e2m1_pair_h2(v4 >> 4, v5 >> 4), dh2);
                hi_h[3] = __hmul2(nc_e2m1_pair_h2(v6 >> 4, v7 >> 4), dh2);
                *dst_w_lo = *reinterpret_cast<const uint4 *>(lo_h);
                *dst_w_hi = *reinterpret_cast<const uint4 *>(hi_h);
            } else {
                *dst_w_lo = make_uint4(0u, 0u, 0u, 0u);
                *dst_w_hi = make_uint4(0u, 0u, 0u, 0u);
            }
            const size_t k_off = (size_t) b * 64u + (size_t) xc;
            *reinterpret_cast<uint4 *>(sm.ab.X + xt * 72 + xc) = (xt < m)
                ? __ldg(reinterpret_cast<const uint4 *>(x_h + (size_t) s_pairs[xt] * (size_t) n_in + k_off))
                : make_uint4(0u, 0u, 0u, 0u);
            if (!small_m) {
                const int tt1 = xt + 32;
                *reinterpret_cast<uint4 *>(sm.ab.X + tt1 * 72 + xc) = (tt1 < m)
                    ? __ldg(reinterpret_cast<const uint4 *>(x_h + (size_t) s_pairs[tt1] * (size_t) n_in + k_off))
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            __syncthreads();
            if (small_m) {
                if (do0) {
                    #pragma unroll
                    for (int kk = 0; kk < 64; kk += 16) {
                        wmma::load_matrix_sync(fa,  sm.ab.W + w_row * 16 * 72 + kk, 72);
                        wmma::load_matrix_sync(fb0, sm.ab.X + w_col * 16 * 72 + kk, 72);
                        wmma::mma_sync(fc0, fa, fb0, fc0);
                    }
                }
            } else if (do0) {
                #pragma unroll
                for (int kk = 0; kk < 64; kk += 16) {
                    wmma::load_matrix_sync(fa,  sm.ab.W + w_row * 16 * 72 + kk, 72);
                    wmma::load_matrix_sync(fb0, sm.ab.X + (w_col * 32 + 0) * 72 + kk, 72);
                    wmma::mma_sync(fc0, fa, fb0, fc0);
                    if (do1) {
                        wmma::load_matrix_sync(fb1, sm.ab.X + (w_col * 32 + 16) * 72 + kk, 72);
                        wmma::mma_sync(fc1, fa, fb1, fc1);
                    }
                }
            }
            __syncthreads();
        }
        float * warp_C = sm.C + warp * 256;
        const int c_base = small_m ? (w_col * 16) : (w_col * 32);
        if (do0) {
            wmma::store_matrix_sync(warp_C, fc0, 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int lr = e >> 4;
                const int lc = c_base + (e & 15);
                const int gr = row0 + w_row * 16 + lr;
                if (gr < n_out && lc < m) {
                    slot_out[(size_t) s_pairs[lc] * (size_t) n_out + (size_t) gr] = warp_C[e] * s_wts[lc];
                }
            }
            __syncwarp();
        }
        if (do1) {
            wmma::store_matrix_sync(warp_C, fc1, 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int lr = e >> 4;
                const int lc = c_base + 16 + (e & 15);
                const int gr = row0 + w_row * 16 + lr;
                if (gr < n_out && lc < m) {
                    slot_out[(size_t) s_pairs[lc] * (size_t) n_out + (size_t) gr] = warp_C[e] * s_wts[lc];
                }
            }
        }
        __syncthreads();
    }
}
#endif

__global__ void moe_down_reduce_kernel(const float * __restrict__ slot_out, float * __restrict__ out, int n_out,
                                       int k, const int32_t * __restrict__ router_ids = nullptr,
                                       const uint8_t * const * __restrict__ owner_table = nullptr) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int t   = (int) blockIdx.y;
    if (row >= n_out) { return; }
    float sum = 0.0f;
    const float * base = slot_out + (size_t) t * k * n_out + row;
    for (int slot = 0; slot < k; ++slot) {
        if (owner_table && router_ids) {
            const int32_t eid = router_ids[(size_t) t * k + slot];
            if (eid < 0 || owner_table[eid] == nullptr) { continue; }
        }
        sum += base[(size_t) slot * n_out];
    }
    out[(size_t) t * n_out + row] = sum;
}

__global__ void moe_track_hits_kernel(const int32_t * __restrict__ router_ids, int n_sel, int n_exp,
                                      const uint8_t * __restrict__ exp_tier_d, uint32_t * __restrict__ exp_counts_d,
                                      uint64_t * __restrict__ stats_d) {
    if (threadIdx.x != 0 || blockIdx.x != 0) { return; }
    uint64_t vram = 0, ram = 0, ssd = 0, total = 0;
    for (int i = 0; i < n_sel; ++i) {
        const int32_t eid = router_ids[i];
        if (eid < 0 || eid >= n_exp) { continue; }
        ++total;
        if (exp_counts_d) { ++exp_counts_d[eid]; }
        const uint8_t tier = exp_tier_d ? exp_tier_d[eid] : 0u;
        if (tier == 0u) { ++vram; }
        else if (tier == 1u) { ++ram; }
        else { ++ssd; }
    }
    if (stats_d) {
        stats_d[0] += vram;
        stats_d[1] += total;
        stats_d[2] += ram;
        stats_d[3] += ssd;
    }
}

static constexpr int kMaxTpDevs  = 32;
static constexpr int kMaxP2pMesh = 8;
static constexpr int kArBlocks   = 32;
static constexpr int kArSlots    = 2;

__device__ __forceinline__ uint32_t nc_sys_load_u32(const volatile uint32_t * p) {
#if defined(MAYA_USE_HIP)
    return __hip_atomic_load(const_cast<uint32_t *>(p),
                             __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#elif defined(MAYA_USE_SYCL)
    return *p;
#else
    uint32_t r;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
#endif
}

__device__ __forceinline__ void nc_sys_store_u32(volatile uint32_t * p, uint32_t v) {
#if defined(MAYA_USE_HIP)
    __hip_atomic_store(const_cast<uint32_t *>(p),
                       v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#elif defined(MAYA_USE_SYCL)
    *p = v;
#else
    __threadfence_system();
    *p = v;
#endif
}

__device__ __forceinline__ uint32_t nc_ld_fresh_u32(const uint32_t * p) {
    return nc_sys_load_u32(p);
}

__device__ __forceinline__ uint2 nc_ld_fresh_u2(const uint2 * p) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    uint2 r;
    asm volatile("ld.global.cv.v2.u32 {%0, %1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
#else
    const volatile uint32_t * vp = reinterpret_cast<const volatile uint32_t *>(p);
    return make_uint2(vp[0], vp[1]);
#endif
}

__device__ __forceinline__ float4 nc_ld_fresh_f4(const float4 * p) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
    float4 r;
    asm volatile("ld.global.cv.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                 : "l"(p));
    return r;
#else
    const volatile float * vp = reinterpret_cast<const volatile float *>(p);
    return make_float4(vp[0], vp[1], vp[2], vp[3]);
#endif
}

__device__ __forceinline__ void nc_wait_flag(const uint32_t * flag, uint32_t seq) {
    while (nc_ld_fresh_u32(flag) < seq) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
        __nanosleep(40);
#endif
    }
}

__device__ __forceinline__ float4 nc_sat4(float4 v) {
    const float m = 65504.0f;
    return make_float4(fminf(fmaxf(v.x, -m), m), fminf(fmaxf(v.y, -m), m),
                       fminf(fmaxf(v.z, -m), m), fminf(fmaxf(v.w, -m), m));
}

__device__ __forceinline__ uint2 nc_to_h4(float4 v) {
#if defined(MAYA_USE_SYCL)
    const __half h0 = __float2half_rn(v.x);
    const __half h1 = __float2half_rn(v.y);
    const __half h2 = __float2half_rn(v.z);
    const __half h3 = __float2half_rn(v.w);
    uint16_t u0, u1, u2, u3;
    nc_dev_memcpy(&u0, &h0, 2);
    nc_dev_memcpy(&u1, &h1, 2);
    nc_dev_memcpy(&u2, &h2, 2);
    nc_dev_memcpy(&u3, &h3, 2);
    return make_uint2((uint32_t) u0 | ((uint32_t) u1 << 16), (uint32_t) u2 | ((uint32_t) u3 << 16));
#else
    const __half2 a = __floats2half2_rn(v.x, v.y);
    const __half2 b = __floats2half2_rn(v.z, v.w);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t *>(&a);
    u.y = *reinterpret_cast<const uint32_t *>(&b);
    return u;
#endif
}

__device__ __forceinline__ float4 nc_from_h4(uint2 u) {
#if defined(MAYA_USE_SYCL)
    const uint16_t u0 = (uint16_t) (u.x & 0xffffu);
    const uint16_t u1 = (uint16_t) (u.x >> 16);
    const uint16_t u2 = (uint16_t) (u.y & 0xffffu);
    const uint16_t u3 = (uint16_t) (u.y >> 16);
    __half h0, h1, h2, h3;
    nc_dev_memcpy(&h0, &u0, 2);
    nc_dev_memcpy(&h1, &u1, 2);
    nc_dev_memcpy(&h2, &u2, 2);
    nc_dev_memcpy(&h3, &u3, 2);
    return make_float4(__half2float(h0), __half2float(h1), __half2float(h2), __half2float(h3));
#else
    const float2 a = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
#endif
}

struct TpArBuf {
    void *     rows;      // nm * kArSlots * stride_f4 * sizeof(float4)
    void *     sums;      // kArSlots * stride_f4 * sizeof(float4)
    uint32_t * bflags;    // 2 * nm * kArSlots * kArBlocks * 8
    size_t     stride_f4;
    int        nm;
    int        use_f16;
    // Distributed push-only full-mesh P2P buffers (each pointer lives in GPU m's local HBM2):
    void *     peer_rows[kMaxP2pMesh];
    void *     peer_sums[kMaxP2pMesh];
    uint32_t * peer_bflags[kMaxP2pMesh];
    size_t     peer_rows_stride_f4;
    int        p2p_push;
};

struct TpArgmaxPtrs {
    const volatile float *       vals[kMaxTpDevs];
    const volatile int32_t *     ids[kMaxTpDevs];
    const volatile nc_sumexp_t * sums[kMaxTpDevs];
    const volatile uint32_t *    flags[kMaxTpDevs];
    int                          n_devs;
};

__global__ void tp_bcast_write_f4_kernel(const float * __restrict__ src, float * __restrict__ h_dst,
                                         uint32_t * __restrict__ flag, const uint32_t * __restrict__ d_seq,
                                         uint32_t seq_off, int n4) {
    const uint32_t s = (*d_seq) + seq_off;
    const float4 * s4 = reinterpret_cast<const float4 *>(src);
    float4 *       d4 = reinterpret_cast<float4 *>(h_dst);
    for (int i = (int) threadIdx.x; i < n4; i += (int) blockDim.x) { d4[i] = s4[i]; }
    __syncthreads();
    if (threadIdx.x == 0u) {
        nc_sys_store_u32(flag, s);
    }
}

__global__ void tp_bcast_read_f4_kernel(const float * __restrict__ h_src, float * __restrict__ dst,
                                        const uint32_t * __restrict__ flag, const uint32_t * __restrict__ d_seq,
                                        uint32_t seq_off, int n4) {
    const uint32_t s = (*d_seq) + seq_off;
    if (threadIdx.x == 0u) {
        nc_wait_flag(flag, s);
        __threadfence_system();
    }
    __syncthreads();
    const float4 * s4 = reinterpret_cast<const float4 *>(h_src);
    float4 *       d4 = reinterpret_cast<float4 *>(dst);
    for (int i = (int) threadIdx.x; i < n4; i += (int) blockDim.x) { d4[i] = nc_ld_fresh_f4(s4 + i); }
}

// Multi-block reduce-scatter + all-gather in one kernel launch (FP16 or FP32 on wire), with optional fused epilogue:
//   MODE 0: plain in-place (x1 <- sum)
//   MODE 1: fused wide_write (streams[t, s, i] = streams[t, s, i]*ret[s] + sum[t, i]*wfac[s])
//   MODE 2: pair (x1[0..n1_f4), x2[0..n2_f4) reduced together)
//   MODE 3: fused residual add (dst[q] += sum[q])
template <int MODE>
__global__ void tp_ar_rs_kernel(TpArBuf ar, int mi, const uint32_t * __restrict__ d_seq, uint32_t seq_off,
                                float * __restrict__ x1, int n1_f4, float * __restrict__ x2, int n2_f4,
                                float * __restrict__ dst, const float * __restrict__ ret,
                                const float * __restrict__ wfac, int n_embd4, int n_streams) {
    __shared__ float s_ret[16];
    __shared__ float s_wfac[16];
    const int tid = (int) threadIdx.x;
    if (MODE == 1 && tid < n_streams && tid < 16) {
        s_ret[tid]  = ret[tid];
        s_wfac[tid] = wfac[tid];
    }
    const uint32_t seq  = (*d_seq) + seq_off;
    const int      slot = (int) (seq_off & (uint32_t) (kArSlots - 1));
    const int      nm   = ar.nm;
    const int      n4   = (MODE == 2) ? (n1_f4 + n2_f4) : n1_f4;
    const int      per  = (n4 + (int) gridDim.x - 1) / (int) gridDim.x;
    const int      lo   = (int) blockIdx.x * per;
    const int      hi   = (lo + per < n4) ? (lo + per) : n4;
    const int      cs   = (hi - lo + nm - 1) / nm;
    const int      c0   = (lo + mi * cs < hi) ? (lo + mi * cs) : hi;
    const int      c1   = (c0 + cs < hi) ? (c0 + cs) : hi;

    auto rflag = [&](int m) -> uint32_t * {
        return ar.bflags + ((((size_t) m * kArSlots + (size_t) slot) * kArBlocks + (size_t) blockIdx.x) * 8u);
    };
    auto sflag = [&](int m) -> uint32_t * {
        return ar.bflags + ((((size_t) (nm + m) * kArSlots + (size_t) slot) * kArBlocks + (size_t) blockIdx.x) * 8u);
    };

    float4 * x1_4 = reinterpret_cast<float4 *>(x1);
    float4 * x2_4 = reinterpret_cast<float4 *>(x2);
    float4 * d4   = reinterpret_cast<float4 *>(dst);

    auto load_x = [&](int q) -> float4 {
        if (MODE == 2) { return (q < n1_f4) ? x1_4[q] : x2_4[q - n1_f4]; }
        return x1_4[q];
    };
    auto store_out = [&](int q, float4 v) {
        if (MODE == 0) {
            x1_4[q] = v;
        } else if (MODE == 2) {
            if (q < n1_f4) { x1_4[q] = v; }
            else { x2_4[q - n1_f4] = v; }
        } else if (MODE == 3) {
            float4 cur = d4[q];
            cur.x += v.x; cur.y += v.y; cur.z += v.z; cur.w += v.w;
            d4[q] = cur;
        } else if (MODE == 1) {
            const int t  = q / n_embd4;
            const int i4 = q - t * n_embd4;
            float4 *  st = d4 + (size_t) t * (size_t) n_streams * (size_t) n_embd4;
            for (int ss = 0; ss < n_streams; ++ss) {
                const size_t at = (size_t) ss * (size_t) n_embd4 + (size_t) i4;
                float4 cur = st[at];
                cur.x = cur.x * s_ret[ss] + v.x * s_wfac[ss];
                cur.y = cur.y * s_ret[ss] + v.y * s_wfac[ss];
                cur.z = cur.z * s_ret[ss] + v.z * s_wfac[ss];
                cur.w = cur.w * s_ret[ss] + v.w * s_wfac[ss];
                st[at] = cur;
            }
        }
    };

    if (ar.use_f16) {
        auto row_h = [&](int m) -> uint2 * {
            return reinterpret_cast<uint2 *>(ar.rows) + ((size_t) m * kArSlots + (size_t) slot) * ar.stride_f4;
        };
        uint2 * sum_h = reinterpret_cast<uint2 *>(ar.sums) + (size_t) slot * ar.stride_f4;
        if (lo < hi) {
            uint2 * mine = row_h(mi);
            for (int q = lo + tid; q < hi; q += (int) blockDim.x) { mine[q] = nc_to_h4(nc_sat4(load_x(q))); }
        }
        __syncthreads();
        if (tid == 0) { nc_sys_store_u32(rflag(mi), seq); }
        if (tid < nm && tid != mi) { nc_wait_flag(rflag(tid), seq); }
        __syncthreads();

        for (int q = c0 + tid; q < c1; q += (int) blockDim.x) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int m = 0; m < nm; ++m) {
                const uint2  u = (m == mi) ? nc_to_h4(nc_sat4(load_x(q))) : nc_ld_fresh_u2(row_h(m) + q);
                const float4 p = nc_from_h4(u);
                if (m == 0) { acc = p; }
                else {
                    acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
                }
            }
            const uint2 s16 = nc_to_h4(nc_sat4(acc));
            sum_h[q] = s16;
            store_out(q, nc_from_h4(s16));
        }
        __syncthreads();
        if (tid == 0) { nc_sys_store_u32(sflag(mi), seq); }
        if (tid < nm && tid != mi) { nc_wait_flag(sflag(tid), seq); }
        __syncthreads();

        for (int q = lo + tid; q < hi; q += (int) blockDim.x) {
            if (q < c0 || q >= c1) { store_out(q, nc_from_h4(nc_ld_fresh_u2(sum_h + q))); }
        }
    } else {
        auto row_f = [&](int m) -> float4 * {
            return reinterpret_cast<float4 *>(ar.rows) + ((size_t) m * kArSlots + (size_t) slot) * ar.stride_f4;
        };
        float4 * sum_f = reinterpret_cast<float4 *>(ar.sums) + (size_t) slot * ar.stride_f4;
        if (lo < hi) {
            float4 * mine = row_f(mi);
            for (int q = lo + tid; q < hi; q += (int) blockDim.x) { mine[q] = load_x(q); }
        }
        __syncthreads();
        if (tid == 0) { nc_sys_store_u32(rflag(mi), seq); }
        if (tid < nm && tid != mi) { nc_wait_flag(rflag(tid), seq); }
        __syncthreads();

        for (int q = c0 + tid; q < c1; q += (int) blockDim.x) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int m = 0; m < nm; ++m) {
                const float4 p = (m == mi) ? load_x(q) : nc_ld_fresh_f4(row_f(m) + q);
                if (m == 0) { acc = p; }
                else {
                    acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
                }
            }
            sum_f[q] = acc;
            store_out(q, acc);
        }
        __syncthreads();
        if (tid == 0) { nc_sys_store_u32(sflag(mi), seq); }
        if (tid < nm && tid != mi) { nc_wait_flag(sflag(tid), seq); }
        __syncthreads();

        for (int q = lo + tid; q < hi; q += (int) blockDim.x) {
            if (q < c0 || q >= c1) { store_out(q, nc_ld_fresh_f4(sum_f + q)); }
        }
    }
}

#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
// Distributed push-only full-mesh P2P AllReduce (100% bit-exact to tp_ar_rs_kernel):
// - Zero remote PCIe reads and zero PCIe barrier polling: every GPU pushes via PCIe posted writes directly into
//   peers' local HBM2 and polls its own local HBM2 flags.
// - Small payloads (n4 <= 4096, decode T <= 4): 1-stage direct push (cuts cross-GPU barriers in half: 160 -> 80/tok).
// - Large payloads (n4 > 4096, prefill): 2-stage push-only reduce-scatter + all-gather across all GPU links symmetrically.
template <int MODE>
__global__ void tp_ar_p2p_push_kernel(TpArBuf ar, int mi, const uint32_t * __restrict__ d_seq, uint32_t seq_off,
                                      float * __restrict__ x1, int n1_f4, float * __restrict__ x2, int n2_f4,
                                      float * __restrict__ dst, const float * __restrict__ ret,
                                      const float * __restrict__ wfac, int n_embd4, int n_streams) {
    __shared__ float s_ret[16];
    __shared__ float s_wfac[16];
    const int tid = (int) threadIdx.x;
    if (MODE == 1 && tid < n_streams && tid < 16) {
        s_ret[tid]  = ret[tid];
        s_wfac[tid] = wfac[tid];
    }
    const uint32_t seq  = (*d_seq) + seq_off;
    const int      slot = (int) (seq_off & (uint32_t) (kArSlots - 1));
    const int      nm   = ar.nm;
    const int      n4   = (MODE == 2) ? (n1_f4 + n2_f4) : n1_f4;
    const int      per  = (n4 + (int) gridDim.x - 1) / (int) gridDim.x;
    const int      lo   = (int) blockIdx.x * per;
    const int      hi   = (lo + per < n4) ? (lo + per) : n4;

    auto rflag_on = [&](int dev, int src) -> uint32_t * {
        return ar.peer_bflags[dev] + ((((size_t) src * kArSlots + (size_t) slot) * kArBlocks + (size_t) blockIdx.x) * 8u);
    };
    auto sflag_on = [&](int dev, int src) -> uint32_t * {
        return ar.peer_bflags[dev] + ((((size_t) (nm + src) * kArSlots + (size_t) slot) * kArBlocks + (size_t) blockIdx.x) * 8u);
    };
    auto post_u32 = [](uint32_t * p, uint32_t v) {
        asm volatile("st.global.wt.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
    };

    float4 * x1_4 = reinterpret_cast<float4 *>(x1);
    float4 * x2_4 = reinterpret_cast<float4 *>(x2);
    float4 * d4   = reinterpret_cast<float4 *>(dst);

    auto load_x = [&](int q) -> float4 {
        if (MODE == 2) { return (q < n1_f4) ? x1_4[q] : x2_4[q - n1_f4]; }
        return x1_4[q];
    };
    auto store_out = [&](int q, float4 v) {
        if (MODE == 0) {
            x1_4[q] = v;
        } else if (MODE == 2) {
            if (q < n1_f4) { x1_4[q] = v; }
            else { x2_4[q - n1_f4] = v; }
        } else if (MODE == 3) {
            float4 cur = d4[q];
            cur.x += v.x; cur.y += v.y; cur.z += v.z; cur.w += v.w;
            d4[q] = cur;
        } else if (MODE == 1) {
            const int t  = q / n_embd4;
            const int i4 = q - t * n_embd4;
            float4 *  st = d4 + (size_t) t * (size_t) n_streams * (size_t) n_embd4;
            for (int ss = 0; ss < n_streams; ++ss) {
                const size_t at = (size_t) ss * (size_t) n_embd4 + (size_t) i4;
                float4 cur = st[at];
                cur.x = cur.x * s_ret[ss] + v.x * s_wfac[ss];
                cur.y = cur.y * s_ret[ss] + v.y * s_wfac[ss];
                cur.z = cur.z * s_ret[ss] + v.z * s_wfac[ss];
                cur.w = cur.w * s_ret[ss] + v.w * s_wfac[ss];
                st[at] = cur;
            }
        }
    };

    if (n4 <= 4096) {
        // 1-stage direct push: push full block slice to every peer's local HBM2, 1 local barrier, local reduce + store.
        if (ar.use_f16) {
            auto row_on_h = [&](int dev, int src) -> uint2 * {
                return reinterpret_cast<uint2 *>(ar.peer_rows[dev]) +
                       ((size_t) src * kArSlots + (size_t) slot) * ar.peer_rows_stride_f4;
            };
            for (int q = lo + tid; q < hi; q += (int) blockDim.x) {
                const uint2 h = nc_to_h4(nc_sat4(load_x(q)));
                for (int pd = 0; pd < nm; ++pd) {
                    if (pd != mi) { row_on_h(pd, mi)[q] = h; }
                }
            }
            __threadfence_system();
            __syncthreads();
            if (tid < nm && tid != mi) { post_u32(rflag_on(tid, mi), seq); }
            if (tid < nm && tid != mi) { nc_wait_flag(rflag_on(mi, tid), seq); }
            __syncthreads();
            for (int q = lo + tid; q < hi; q += (int) blockDim.x) {
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int m = 0; m < nm; ++m) {
                    const uint2  u = (m == mi) ? nc_to_h4(nc_sat4(load_x(q))) : nc_ld_fresh_u2(row_on_h(mi, m) + q);
                    const float4 p = nc_from_h4(u);
                    if (m == 0) { acc = p; }
                    else { acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w; }
                }
                const uint2 s16 = nc_to_h4(nc_sat4(acc));
                store_out(q, nc_from_h4(s16));
            }
        } else {
            auto row_on_f = [&](int dev, int src) -> float4 * {
                return reinterpret_cast<float4 *>(ar.peer_rows[dev]) +
                       ((size_t) src * kArSlots + (size_t) slot) * ar.peer_rows_stride_f4;
            };
            for (int q = lo + tid; q < hi; q += (int) blockDim.x) {
                const float4 v = load_x(q);
                for (int pd = 0; pd < nm; ++pd) {
                    if (pd != mi) { row_on_f(pd, mi)[q] = v; }
                }
            }
            __threadfence_system();
            __syncthreads();
            if (tid < nm && tid != mi) { post_u32(rflag_on(tid, mi), seq); }
            if (tid < nm && tid != mi) { nc_wait_flag(rflag_on(mi, tid), seq); }
            __syncthreads();
            for (int q = lo + tid; q < hi; q += (int) blockDim.x) {
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int m = 0; m < nm; ++m) {
                    const float4 p = (m == mi) ? load_x(q) : nc_ld_fresh_f4(row_on_f(mi, m) + q);
                    if (m == 0) { acc = p; }
                    else { acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w; }
                }
                store_out(q, acc);
            }
        }
        return;
    }

    // 2-stage push-only reduce-scatter + all-gather for large prefill payloads (n4 > 4096).
    const int    cs        = (hi - lo + nm - 1) / nm;
    const int    c0        = (lo + mi * cs < hi) ? (lo + mi * cs) : hi;
    const int    c1        = (c0 + cs < hi) ? (c0 + cs) : hi;
    const int    shard_per = (per + nm - 1) / nm;
    const size_t blk_base  = (size_t) blockIdx.x * (size_t) shard_per;

    if (ar.use_f16) {
        auto row_on_h = [&](int dev, int src) -> uint2 * {
            return reinterpret_cast<uint2 *>(ar.peer_rows[dev]) +
                   ((size_t) src * kArSlots + (size_t) slot) * ar.peer_rows_stride_f4;
        };
        auto sum_on_h = [&](int dev) -> uint2 * {
            return reinterpret_cast<uint2 *>(ar.peer_sums[dev]) + (size_t) slot * ar.stride_f4;
        };
        // Stage 1: push each peer's shard directly to its local HBM2 (100% posted writes)
        for (int pd = 0; pd < nm; ++pd) {
            if (pd == mi) { continue; }
            const int d_c0 = (lo + pd * cs < hi) ? (lo + pd * cs) : hi;
            const int d_c1 = (d_c0 + cs < hi) ? (d_c0 + cs) : hi;
            uint2 * dst_buf = row_on_h(pd, mi) + blk_base;
            for (int q = d_c0 + tid; q < d_c1; q += (int) blockDim.x) {
                dst_buf[q - d_c0] = nc_to_h4(nc_sat4(load_x(q)));
            }
        }
        __threadfence_system();
        __syncthreads();
        if (tid < nm && tid != mi) { post_u32(rflag_on(tid, mi), seq); }
        if (tid < nm && tid != mi) { nc_wait_flag(rflag_on(mi, tid), seq); }
        __syncthreads();

        // Stage 2: local HBM2 reduce + push reduced shard to every peer's local HBM2
        for (int q = c0 + tid; q < c1; q += (int) blockDim.x) {
            const int off = q - c0;
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int m = 0; m < nm; ++m) {
                const uint2  u = (m == mi) ? nc_to_h4(nc_sat4(load_x(q)))
                                           : nc_ld_fresh_u2(row_on_h(mi, m) + blk_base + off);
                const float4 p = nc_from_h4(u);
                if (m == 0) { acc = p; }
                else { acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w; }
            }
            const uint2 s16 = nc_to_h4(nc_sat4(acc));
            store_out(q, nc_from_h4(s16));
            for (int pd = 0; pd < nm; ++pd) {
                if (pd != mi) { sum_on_h(pd)[q] = s16; }
            }
        }
        __threadfence_system();
        __syncthreads();
        if (tid < nm && tid != mi) { post_u32(sflag_on(tid, mi), seq); }
        if (tid < nm && tid != mi) { nc_wait_flag(sflag_on(mi, tid), seq); }
        __syncthreads();

        // Stage 3: local HBM2 unpack of remaining shards
        const uint2 * my_sum = sum_on_h(mi);
        for (int q = lo + tid; q < hi; q += (int) blockDim.x) {
            if (q < c0 || q >= c1) { store_out(q, nc_from_h4(nc_ld_fresh_u2(my_sum + q))); }
        }
    } else {
        auto row_on_f = [&](int dev, int src) -> float4 * {
            return reinterpret_cast<float4 *>(ar.peer_rows[dev]) +
                   ((size_t) src * kArSlots + (size_t) slot) * ar.peer_rows_stride_f4;
        };
        auto sum_on_f = [&](int dev) -> float4 * {
            return reinterpret_cast<float4 *>(ar.peer_sums[dev]) + (size_t) slot * ar.stride_f4;
        };
        for (int pd = 0; pd < nm; ++pd) {
            if (pd == mi) { continue; }
            const int d_c0 = (lo + pd * cs < hi) ? (lo + pd * cs) : hi;
            const int d_c1 = (d_c0 + cs < hi) ? (d_c0 + cs) : hi;
            float4 * dst_buf = row_on_f(pd, mi) + blk_base;
            for (int q = d_c0 + tid; q < d_c1; q += (int) blockDim.x) {
                dst_buf[q - d_c0] = load_x(q);
            }
        }
        __threadfence_system();
        __syncthreads();
        if (tid < nm && tid != mi) { post_u32(rflag_on(tid, mi), seq); }
        if (tid < nm && tid != mi) { nc_wait_flag(rflag_on(mi, tid), seq); }
        __syncthreads();

        for (int q = c0 + tid; q < c1; q += (int) blockDim.x) {
            const int off = q - c0;
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int m = 0; m < nm; ++m) {
                const float4 p = (m == mi) ? load_x(q) : nc_ld_fresh_f4(row_on_f(mi, m) + blk_base + off);
                if (m == 0) { acc = p; }
                else { acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w; }
            }
            store_out(q, acc);
            for (int pd = 0; pd < nm; ++pd) {
                if (pd != mi) { sum_on_f(pd)[q] = acc; }
            }
        }
        __threadfence_system();
        __syncthreads();
        if (tid < nm && tid != mi) { post_u32(sflag_on(tid, mi), seq); }
        if (tid < nm && tid != mi) { nc_wait_flag(sflag_on(mi, tid), seq); }
        __syncthreads();

        const float4 * my_sum = sum_on_f(mi);
        for (int q = lo + tid; q < hi; q += (int) blockDim.x) {
            if (q < c0 || q >= c1) { store_out(q, nc_ld_fresh_f4(my_sum + q)); }
        }
    }
}
#endif

// Fast local FP32 <-> FP16 pack/unpack kernels for PCIe DMA AllReduce on large non-P2P prefill batches.
template <int MODE>
__global__ void pack_f32_to_f16_ar_kernel(const float * __restrict__ x1, int n1_f4,
                                          const float * __restrict__ x2, int n2_f4,
                                          uint2 * __restrict__ out_h4) {
    const int n4 = (MODE == 2) ? (n1_f4 + n2_f4) : n1_f4;
    const float4 * x1_4 = reinterpret_cast<const float4 *>(x1);
    const float4 * x2_4 = reinterpret_cast<const float4 *>(x2);
    for (int q = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x; q < n4;
         q += (int) gridDim.x * (int) blockDim.x) {
        const float4 v = (MODE == 2 && q >= n1_f4) ? x2_4[q - n1_f4] : x1_4[q];
        out_h4[q] = nc_to_h4(nc_sat4(v));
    }
}

template <int MODE>
__global__ void unpack_f16_ar_kernel(const uint2 * __restrict__ in_h4, float * __restrict__ x1, int n1_f4,
                                     float * __restrict__ x2, int n2_f4, float * __restrict__ dst,
                                     const float * __restrict__ ret, const float * __restrict__ wfac,
                                     int n_embd4, int n_streams) {
    __shared__ float s_ret[16];
    __shared__ float s_wfac[16];
    if (MODE == 1 && (int) threadIdx.x < n_streams && (int) threadIdx.x < 16) {
        s_ret[threadIdx.x]  = ret[threadIdx.x];
        s_wfac[threadIdx.x] = wfac[threadIdx.x];
    }
    if (MODE == 1) { __syncthreads(); }
    const int n4 = (MODE == 2) ? (n1_f4 + n2_f4) : n1_f4;
    float4 * x1_4 = reinterpret_cast<float4 *>(x1);
    float4 * x2_4 = reinterpret_cast<float4 *>(x2);
    float4 * d4   = reinterpret_cast<float4 *>(dst);
    for (int q = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x; q < n4;
         q += (int) gridDim.x * (int) blockDim.x) {
        const float4 v = nc_from_h4(in_h4[q]);
        if (MODE == 0) {
            x1_4[q] = v;
        } else if (MODE == 2) {
            if (q < n1_f4) { x1_4[q] = v; }
            else { x2_4[q - n1_f4] = v; }
        } else if (MODE == 3) {
            float4 cur = d4[q];
            cur.x += v.x; cur.y += v.y; cur.z += v.z; cur.w += v.w;
            d4[q] = cur;
        } else if (MODE == 1) {
            const int t  = q / n_embd4;
            const int i4 = q - t * n_embd4;
            float4 *  st = d4 + (size_t) t * (size_t) n_streams * (size_t) n_embd4;
            for (int ss = 0; ss < n_streams; ++ss) {
                const size_t at = (size_t) ss * (size_t) n_embd4 + (size_t) i4;
                float4 cur = st[at];
                cur.x = cur.x * s_ret[ss] + v.x * s_wfac[ss];
                cur.y = cur.y * s_ret[ss] + v.y * s_wfac[ss];
                cur.z = cur.z * s_ret[ss] + v.z * s_wfac[ss];
                cur.w = cur.w * s_ret[ss] + v.w * s_wfac[ss];
                st[at] = cur;
            }
        }
    }
}

// Block-256 symmetric INT8 pack/unpack kernels for 2x-smaller full-duplex pipelined DMA AllReduce during prefill.
// 1 warp = 1 block of 256 floats (8 floats/lane -> int2 coalesced store).
__device__ __forceinline__ uint32_t nc_pack1_i8(float f, float inv) {
    int qi = (int) rintf(f * inv);
    if (qi > 127) { qi = 127; }
    else if (qi < -127) { qi = -127; }
    return (uint32_t) (uint8_t) (int8_t) qi;
}
__device__ __forceinline__ int32_t nc_pack4_i8(float4 v, float inv) {
    return (int32_t) (nc_pack1_i8(v.x, inv) | (nc_pack1_i8(v.y, inv) << 8) |
                      (nc_pack1_i8(v.z, inv) << 16) | (nc_pack1_i8(v.w, inv) << 24));
}

template <int MODE>
__global__ void pack_f32_to_i8_blk256_ar_kernel(const float * __restrict__ x1, int n1_f4,
                                                const float * __restrict__ x2, int n2_f4,
                                                int8_t * __restrict__ q_out, float * __restrict__ s_out) {
    const int n4     = (MODE == 2) ? (n1_f4 + n2_f4) : n1_f4;
    const int n_blks = n4 >> 6;  // 64 float4 = 256 floats per block
    const int warp   = (int) blockIdx.x * ((int) blockDim.x >> 5) + ((int) threadIdx.x >> 5);
    const int lane   = (int) threadIdx.x & 31;
    const int stride = (int) gridDim.x * ((int) blockDim.x >> 5);
    const float4 * x1_4 = reinterpret_cast<const float4 *>(x1);
    const float4 * x2_4 = reinterpret_cast<const float4 *>(x2);
    int2 * q2_out = reinterpret_cast<int2 *>(q_out);

    for (int b = warp; b < n_blks; b += stride) {
        const int q0 = b * 64 + lane * 2;
        const int q1 = q0 + 1;
        const float4 v0 = (MODE == 2 && q0 >= n1_f4) ? x2_4[q0 - n1_f4] : x1_4[q0];
        const float4 v1 = (MODE == 2 && q1 >= n1_f4) ? x2_4[q1 - n1_f4] : x1_4[q1];
        float mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        mx       = fmaxf(mx, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        mx       = nc_warp_max(mx);
        const float sc  = mx > 1e-30f ? (mx / 127.0f) : 0.0f;
        const float inv = mx > 1e-30f ? (127.0f / mx) : 0.0f;
        if (lane == 0) { s_out[b] = sc; }
        q2_out[(size_t) b * 32u + (size_t) lane] = make_int2(nc_pack4_i8(v0, inv), nc_pack4_i8(v1, inv));
    }
}

template <int MODE>
__global__ void unpack_i8_blk256_ar_kernel(const int8_t * __restrict__ q_in, const float * __restrict__ s_in,
                                           float * __restrict__ x1, int n1_f4, float * __restrict__ x2, int n2_f4,
                                           float * __restrict__ dst, const float * __restrict__ ret,
                                           const float * __restrict__ wfac, int n_embd4, int n_streams) {
    __shared__ float s_ret[16];
    __shared__ float s_wfac[16];
    if (MODE == 1 && (int) threadIdx.x < n_streams && (int) threadIdx.x < 16) {
        s_ret[threadIdx.x]  = ret[threadIdx.x];
        s_wfac[threadIdx.x] = wfac[threadIdx.x];
    }
    if (MODE == 1) { __syncthreads(); }
    const int n4 = (MODE == 2) ? (n1_f4 + n2_f4) : n1_f4;
    const int32_t * q4_in = reinterpret_cast<const int32_t *>(q_in);
    float4 * x1_4 = reinterpret_cast<float4 *>(x1);
    float4 * x2_4 = reinterpret_cast<float4 *>(x2);
    float4 * d4   = reinterpret_cast<float4 *>(dst);

    for (int q = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x; q < n4;
         q += (int) gridDim.x * (int) blockDim.x) {
        const float sc = __ldg(&s_in[q >> 6]);
        const int32_t w = q4_in[q];
        const float4 v = make_float4(
            sc * (float) (int8_t) (w & 0xff),
            sc * (float) (int8_t) ((w >> 8) & 0xff),
            sc * (float) (int8_t) ((w >> 16) & 0xff),
            sc * (float) (int8_t) (w >> 24));
        if (MODE == 0) {
            x1_4[q] = v;
        } else if (MODE == 2) {
            if (q < n1_f4) { x1_4[q] = v; }
            else { x2_4[q - n1_f4] = v; }
        } else if (MODE == 3) {
            float4 cur = d4[q];
            cur.x += v.x; cur.y += v.y; cur.z += v.z; cur.w += v.w;
            d4[q] = cur;
        } else if (MODE == 1) {
            const int t  = q / n_embd4;
            const int i4 = q - t * n_embd4;
            float4 *  st = d4 + (size_t) t * (size_t) n_streams * (size_t) n_embd4;
            for (int ss = 0; ss < n_streams; ++ss) {
                const size_t at = (size_t) ss * (size_t) n_embd4 + (size_t) i4;
                float4 cur = st[at];
                cur.x = cur.x * s_ret[ss] + v.x * s_wfac[ss];
                cur.y = cur.y * s_ret[ss] + v.y * s_wfac[ss];
                cur.z = cur.z * s_ret[ss] + v.z * s_wfac[ss];
                cur.w = cur.w * s_ret[ss] + v.w * s_wfac[ss];
                st[at] = cur;
            }
        }
    }
}

__global__ void fanout_streams_f4_kernel(const float * __restrict__ src_x, float * __restrict__ dst_streams,
                                         int n_embd4, int n_streams, int T) {
    const int n4 = T * n_embd4;
    const float4 * s4 = reinterpret_cast<const float4 *>(src_x);
    float4 *       d4 = reinterpret_cast<float4 *>(dst_streams);
    for (int q = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x; q < n4;
         q += (int) gridDim.x * (int) blockDim.x) {
        const int    t  = q / n_embd4;
        const int    i4 = q - t * n_embd4;
        const float4 v  = s4[q];
        float4 *     st = d4 + (size_t) t * (size_t) n_streams * (size_t) n_embd4;
        for (int ss = 0; ss < n_streams; ++ss) {
            st[(size_t) ss * (size_t) n_embd4 + (size_t) i4] = v;
        }
    }
}

__global__ void tp_logits_max_local_kernel(const float * __restrict__ part_max, const int32_t * __restrict__ part_id,
                                           int n_parts, int id_offset, volatile float * __restrict__ out_val,
                                           volatile int32_t * __restrict__ out_id,
                                           volatile uint32_t * __restrict__ flag,
                                           const uint32_t * __restrict__ d_seq, uint32_t seq_off, int t_idx) {
    if (threadIdx.x == 0u) {
        float   bv = -3.402823466e+38f;
        int32_t bi = 0x7fffffff;
        for (int p = 0; p < n_parts; ++p) {
            const float   rv = part_max[p];
            const int32_t ri = part_id[p];
            if (ri != 0x7fffffff && (bi == 0x7fffffff || rv > bv || (rv == bv && ri < bi))) {
                bv = rv;
                bi = ri;
            }
        }
        out_val[t_idx] = bv;
        out_id[t_idx]  = (bi == 0x7fffffff) ? 0x7fffffff : (bi + id_offset);
        if (flag && d_seq) {
            nc_sys_store_u32(flag, (*d_seq) + seq_off);
        }
    }
}

__global__ void tp_argmax_final_kernel(TpArgmaxPtrs p, int32_t * __restrict__ argmax_out,
                                       const uint32_t * __restrict__ d_seq, uint32_t seq_off, int T) {
    if (threadIdx.x == 0u) {
        const uint32_t s = (*d_seq) + seq_off;
        for (int g = 0; g < p.n_devs; ++g) {
            nc_wait_flag(const_cast<const uint32_t *>(reinterpret_cast<const volatile uint32_t *>(p.flags[g])), s);
        }
        __threadfence_system();
        for (int t = 0; t < T; ++t) {
            float   bv = -3.402823466e+38f;
            int32_t bi = 0x7fffffff;
            for (int g = 0; g < p.n_devs; ++g) {
                const float   rv = p.vals[g][t];
                const int32_t ri = p.ids[g][t];
                if (ri != 0x7fffffff && (bi == 0x7fffffff || rv > bv || (rv == bv && ri < bi))) {
                    bv = rv;
                    bi = ri;
                }
            }
            argmax_out[t] = (bi == 0x7fffffff) ? -1 : bi;
        }
    }
}

__global__ void logits_online_part_kernel(const float * __restrict__ logits, int n_vocab,
                                          float * __restrict__ part_max, int32_t * __restrict__ part_id,
                                          nc_sumexp_t * __restrict__ part_sum) {
    __shared__ float   s_val[256];
    __shared__ int32_t s_id[256];
    __shared__ float   s_sum[256];
    const int tid = (int) threadIdx.x;
    float   bv = -3.402823466e+38f;
    int32_t bi = 0x7fffffff;
    float   bs = 0.0f;
    for (int i = (int) blockIdx.x * (int) blockDim.x + tid; i < n_vocab; i += (int) gridDim.x * (int) blockDim.x) {
        const float x = logits[i];
        if (isfinite(x)) {
            if (bi == 0x7fffffff) {
                bv = x; bi = (int32_t) i; bs = 1.0f;
            } else if (x > bv) {
                bs = bs * __expf(bv - x) + 1.0f;
                bv = x; bi = (int32_t) i;
            } else {
                if (x == bv && i < bi) { bi = (int32_t) i; }
                bs += __expf(x - bv);
            }
        }
    }
    s_val[tid] = bv;
    s_id[tid]  = bi;
    s_sum[tid] = bs;
    __syncthreads();
    for (int st = (int) blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) {
            const float   rv = s_val[tid + st];
            const int32_t ri = s_id[tid + st];
            const float   rs = s_sum[tid + st];
            if (ri != 0x7fffffff) {
                if (s_id[tid] == 0x7fffffff) {
                    s_val[tid] = rv; s_id[tid] = ri; s_sum[tid] = rs;
                } else if (rv > s_val[tid]) {
                    s_sum[tid] = s_sum[tid] * __expf(s_val[tid] - rv) + rs;
                    s_val[tid] = rv; s_id[tid] = ri;
                } else {
                    if (rv == s_val[tid] && ri < s_id[tid]) { s_id[tid] = ri; }
                    s_sum[tid] += rs * __expf(rv - s_val[tid]);
                }
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        part_max[blockIdx.x] = s_val[0];
        part_id[blockIdx.x]  = s_id[0];
        part_sum[blockIdx.x] = (nc_sumexp_t) s_sum[0];
    }
}

__global__ void tp_online_local_kernel(const float * __restrict__ part_max, const int32_t * __restrict__ part_id,
                                       const nc_sumexp_t * __restrict__ part_sum, int n_parts, int id_offset,
                                       volatile float * __restrict__ out_val, volatile int32_t * __restrict__ out_id,
                                       volatile nc_sumexp_t * __restrict__ out_sum, volatile uint32_t * __restrict__ flag,
                                       const uint32_t * __restrict__ d_seq, uint32_t seq_off) {
    if (threadIdx.x == 0u) {
        float       bv = -3.402823466e+38f;
        int32_t     bi = 0x7fffffff;
        nc_sumexp_t bs = (nc_sumexp_t) 0;
        for (int p = 0; p < n_parts; ++p) {
            const float       rv = part_max[p];
            const int32_t     ri = part_id[p];
            const nc_sumexp_t rs = part_sum[p];
            if (ri != 0x7fffffff) {
                if (bi == 0x7fffffff) {
                    bv = rv; bi = ri; bs = rs;
                } else if (rv > bv) {
#if defined(MAYA_USE_SYCL)
                    bs = bs * expf(bv - rv) + rs;
#else
                    bs = bs * exp((double) (bv - rv)) + rs;
#endif
                    bv = rv; bi = ri;
                } else {
                    if (rv == bv && ri < bi) { bi = ri; }
#if defined(MAYA_USE_SYCL)
                    bs += rs * expf(rv - bv);
#else
                    bs += rs * exp((double) (rv - bv));
#endif
                }
            }
        }
        out_val[0] = bv;
        out_id[0]  = (bi == 0x7fffffff) ? 0x7fffffff : (bi + id_offset);
        out_sum[0] = bs;
        if (flag && d_seq) {
            nc_sys_store_u32(flag, (*d_seq) + seq_off);
        }
    }
}

__global__ void tp_online_draft_final_kernel(TpArgmaxPtrs p, const uint32_t * __restrict__ d_seq, uint32_t seq_off,
                                             volatile int32_t * __restrict__ out_id,
                                             volatile float * __restrict__ out_ptop) {
    if (threadIdx.x == 0u) {
        const uint32_t s = (*d_seq) + seq_off;
        for (int g = 0; g < p.n_devs; ++g) {
            nc_wait_flag(const_cast<const uint32_t *>(reinterpret_cast<const volatile uint32_t *>(p.flags[g])), s);
        }
        __threadfence_system();
        float       bv = -3.402823466e+38f;
        int32_t     bi = 0x7fffffff;
        nc_sumexp_t bs = (nc_sumexp_t) 0;
        for (int g = 0; g < p.n_devs; ++g) {
            const float       rv = p.vals[g][0];
            const int32_t     ri = p.ids[g][0];
            const nc_sumexp_t rs = p.sums[g][0];
            if (ri != 0x7fffffff) {
                if (bi == 0x7fffffff) {
                    bv = rv; bi = ri; bs = rs;
                } else if (rv > bv) {
#if defined(MAYA_USE_SYCL)
                    bs = bs * expf(bv - rv) + rs;
#else
                    bs = bs * exp((double) (bv - rv)) + rs;
#endif
                    bv = rv; bi = ri;
                } else {
                    if (rv == bv && ri < bi) { bi = ri; }
#if defined(MAYA_USE_SYCL)
                    bs += rs * expf(rv - bv);
#else
                    bs += rs * exp((double) (rv - bv));
#endif
                }
            }
        }
        *out_id   = (bi == 0x7fffffff) ? -1 : bi;
        *out_ptop = (bi != 0x7fffffff && bs > (nc_sumexp_t) 0) ? (float) ((nc_sumexp_t) 1 / bs) : 0.0f;
    }
}

// --- Exact GPU top_nucleus (matches nc_sampler.cpp::pow2_neg_q40 bit-for-bit) ---
static constexpr int kNucCandCap = 512;

#if !defined(MAYA_USE_SYCL)
__device__ __constant__ uint32_t kDevPow2Q31[64] = {
    2147483648u, 2124350982u, 2101467502u, 2078830522u, 2056437387u, 2034285470u, 2012372174u, 1990694927u,
    1969251188u, 1948038440u, 1927054196u, 1906295993u, 1885761398u, 1865448001u, 1845353420u, 1825475297u,
    1805811301u, 1786359126u, 1767116489u, 1748081133u, 1729250827u, 1710623359u, 1692196547u, 1673968228u,
    1655936265u, 1638098541u, 1620452965u, 1602997467u, 1585730000u, 1568648537u, 1551751076u, 1535035634u,
    1518500250u, 1502142985u, 1485961921u, 1469955159u, 1454120821u, 1438457051u, 1422962010u, 1407633882u,
    1392470869u, 1377471191u, 1362633090u, 1347954824u, 1333434672u, 1319070932u, 1304861917u, 1290805962u,
    1276901417u, 1263146652u, 1249540052u, 1236080024u, 1222764986u, 1209593378u, 1196563654u, 1183674286u,
    1170923762u, 1158310587u, 1145833280u, 1133490379u, 1121280436u, 1109202018u, 1097253708u, 1085434106u,
};

__device__ __forceinline__ uint64_t nc_dev_pow2_neg_q40(double y) {
    if (!(y < 41.0)) { return 0ull; }
    if (!(y > 0.0)) { return 1ull << 40; }
    const uint64_t q  = (uint64_t) (int64_t) (y * 4294967296.0);
    const uint32_t n  = (uint32_t) (q >> 32);
    const uint32_t f  = (uint32_t) (q & 0xffffffffu);
    const uint64_t r  = (uint64_t) (f & 0x3ffffffu);
    const uint64_t t  = (r * 2977044472ull) >> 32;
    const uint64_t t2 = (t * t) >> 32;
    const uint64_t t3 = (t2 * t) >> 32;
    const uint64_t e  = (1ull << 32) - t + (t2 >> 1) - t3 / 6ull;
    const uint64_t m  = (uint64_t) kDevPow2Q31[f >> 26] * e;
    return m >> (23u + n);
}

__global__ void logits_nf_max_part_kernel(const float * __restrict__ logits, int n_vocab,
                                          float * __restrict__ part_max, uint32_t * __restrict__ d_nf) {
    __shared__ float    s_mx[256];
    __shared__ uint32_t s_nf[256];
    const int tid = (int) threadIdx.x;
    float    mx = -3.402823466e+38f;
    uint32_t nf = 0u;
    bool     has = false;
    for (int i = (int) blockIdx.x * (int) blockDim.x + tid; i < n_vocab; i += (int) gridDim.x * (int) blockDim.x) {
        const float x = logits[i];
        if (!isfinite(x)) { nf = 1u; }
        else if (!has || x > mx) { mx = x; has = true; }
    }
    s_mx[tid] = has ? mx : -3.402823466e+38f;
    s_nf[tid] = nf;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            if (s_mx[tid + st] > s_mx[tid]) { s_mx[tid] = s_mx[tid + st]; }
            s_nf[tid] |= s_nf[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        part_max[blockIdx.x] = s_mx[0];
        if (s_nf[0]) { atomicOr(d_nf, 1u); }
    }
}

__global__ void logits_nf_max_reduce_kernel(const float * __restrict__ part_max, int n_parts,
                                            const uint32_t * __restrict__ d_nf,
                                            volatile float * __restrict__ h_max_out,
                                            volatile uint32_t * __restrict__ h_nf_out) {
    if (threadIdx.x == 0u) {
        float mx = -3.402823466e+38f;
        for (int p = 0; p < n_parts; ++p) {
            if (part_max[p] > mx) { mx = part_max[p]; }
        }
        *h_max_out = mx;
        *h_nf_out  = *d_nf;
    }
}

__global__ void logits_q40_hist_kernel(const float * __restrict__ logits, int n_vocab, float lmax,
                                       unsigned long long * __restrict__ d_q40_sum, uint32_t * __restrict__ d_hist) {
    __shared__ uint64_t s_sum[256];
    __shared__ uint32_t sh[256];
    const int tid = (int) threadIdx.x;
    sh[tid] = 0u;
    __syncthreads();
    uint64_t sum = 0ull;
    const double dlmax = (double) lmax;
    for (int i = (int) blockIdx.x * (int) blockDim.x + tid; i < n_vocab; i += (int) gridDim.x * (int) blockDim.x) {
        const float x = logits[i];
        const float delta = lmax - x;
        if (delta < 28.5f) {
            sum += nc_dev_pow2_neg_q40((dlmax - (double) x) * 1.4426950408889634);
        }
        if (delta < 31.875f) {
            const int b = (delta <= 0.0f) ? 0 : (int) (delta * 8.0f);
            atomicAdd(&sh[b < 255 ? b : 255], 1u);
        }
    }
    s_sum[tid] = sum;
    __syncthreads();
    if (sh[tid] > 0u) { atomicAdd(&d_hist[tid], sh[tid]); }
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) { s_sum[tid] += s_sum[tid + st]; }
        __syncthreads();
    }
    if (tid == 0 && s_sum[0] > 0ull) { atomicAdd(d_q40_sum, (unsigned long long) s_sum[0]); }
}

__global__ void logits_hist_thresh_kernel(uint32_t * __restrict__ d_hist, int k_want,
                                          float * __restrict__ d_thresh, uint32_t * __restrict__ d_cnt) {
    if (threadIdx.x == 0u) {
        uint32_t acc = 0u;
        int      cut = 255;
        for (int b = 0; b < 256; ++b) {
            acc += d_hist[b];
            d_hist[b] = 0u;
            if ((int) acc >= k_want && cut == 255) { cut = b; }
        }
        // cut == 255 means fewer than k_want tokens within 31.875 of lmax (all other tokens have Q40 weight == 0)
        *d_thresh = (cut < 255) ? ((float) (cut + 1) * 0.125f) : 31.875f;
        *d_cnt = 0u;
    }
}

__global__ void logits_q40_collect_kernel(const float * __restrict__ logits, int n_vocab, int id_offset, float lmax,
                                          const float * __restrict__ d_thresh, nc::top_logit * __restrict__ out_cands,
                                          uint32_t * __restrict__ d_cnt) {
    const float thresh = *d_thresh;
    for (int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x; i < n_vocab;
         i += (int) gridDim.x * (int) blockDim.x) {
        const float x = logits[i];
        if (lmax - x <= thresh) {
            const uint32_t pos = atomicAdd(d_cnt, 1u);
            if (pos < (uint32_t) kNucCandCap) {
                out_cands[pos] = nc::top_logit{x, (int32_t) (i + id_offset)};
            }
        }
    }
}

__global__ void logits_q40_copy_meta_kernel(const unsigned long long * __restrict__ d_q40_sum,
                                            const uint32_t * __restrict__ d_cnt,
                                            volatile uint64_t * __restrict__ h_q40_out,
                                            volatile uint32_t * __restrict__ h_cnt_out) {
    if (threadIdx.x == 0u) {
        *h_q40_out = (uint64_t) (*d_q40_sum);
        *h_cnt_out = *d_cnt;
    }
}
#endif  // !defined(MAYA_USE_SYCL)

}  // namespace

namespace nc {
namespace {

static uint64_t host_mem_available_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        return static_cast<uint64_t>(ms.ullAvailPhys);
    }
    return 8ull << 30;
#else
    std::ifstream f("/proc/meminfo");
    std::string key;
    uint64_t kb = 0;
    std::string unit;
    while (f >> key >> kb >> unit) {
        if (key == "MemAvailable:") { return kb * 1024ull; }
    }
    return 8ull << 30;
#endif
}

static uint64_t mul_div_u64(uint64_t a, uint64_t b, uint64_t c) {
    if (c == 0) { return 0; }
    return (uint64_t) ((long double) a * (long double) b / (long double) c);
}

static uint64_t host_mem_total_bytes() {
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        return static_cast<uint64_t>(ms.ullTotalPhys);
    }
    return 0;
#else
    std::ifstream f("/proc/meminfo");
    std::string key;
    uint64_t kb = 0;
    std::string unit;
    while (f >> key >> kb >> unit) {
        if (key == "MemTotal:") { return kb * 1024ull; }
    }
    return 0;
#endif
}

static double env_double(const char * name) {
    const char * v = std::getenv(name);
    if (!v || !*v) { return -1.0; }
    char * end = nullptr;
    const double x = std::strtod(v, &end);
    if (end == v + std::strlen(v) && std::isfinite(x) && x >= 0.0) { return x; }
    return -1.0;
}

#if !defined(_WIN32) && defined(MAYA_USE_HIP)
static bool hip_sysfs_vram_info(int runtime_dev, uint64_t * total, uint64_t * used) {
    char bus[32] = {0};
    if (cudaDeviceGetPCIBusId(bus, (int) sizeof(bus), runtime_dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    std::string b(bus);
    for (char & ch : b) { ch = (char) std::tolower((unsigned char) ch); }
    uint64_t t = 0, u = 0;
    std::ifstream ft("/sys/bus/pci/devices/" + b + "/mem_info_vram_total");
    std::ifstream fu("/sys/bus/pci/devices/" + b + "/mem_info_vram_used");
    if (!(ft >> t) || !(fu >> u) || t == 0) { return false; }
    *total = t;
    *used  = u;
    return true;
}
#endif

static void parse_helper_env(helper_policy & pol, int & explicit_dev) {
    pol = helper_policy::auto_mode;
    explicit_dev = -1;
    const char * v = std::getenv("MAYA_NC_HELPER");
    if (!v || !*v || std::strcmp(v, "auto") == 0) { return; }
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0) {
        pol = helper_policy::off;
        return;
    }
    char * end = nullptr;
    const long id = std::strtol(v, &end, 10);
    if (end == v + std::strlen(v) && id >= 0 && id < 64) {
        pol = helper_policy::explicit_dev;
        explicit_dev = (int) id;
    }
}

static uint64_t host_pin_limit_bytes() {
#if defined(MAYA_USE_HIP)
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        const uint64_t half_phys = static_cast<uint64_t>(ms.ullTotalPhys) / 2ull;
        const uint64_t avail_pf  = static_cast<uint64_t>(ms.ullAvailPageFile);
        const uint64_t lim = std::min(half_phys, avail_pf);
        const uint64_t headroom = std::min<uint64_t>(2ull << 30, lim / 8ull);
        return lim > headroom ? (lim - headroom) : (lim / 2ull);
    }
    const uint64_t tot = host_mem_total_bytes();
    return tot > 0 ? (tot / 2ull) : (8ull << 30);
#else
    std::ifstream f("/sys/module/ttm/parameters/pages_limit");
    uint64_t pages = 0;
    const uint64_t tot = host_mem_total_bytes();
    uint64_t lim = tot > 0 ? (tot / 2ull) : (8ull << 30);
    if (f >> pages && pages > 0) {
        const long ps = sysconf(_SC_PAGESIZE);
        const uint64_t page_sz = (ps > 0) ? static_cast<uint64_t>(ps) : 4096ull;
        lim = pages * page_sz;
    }
    const uint64_t headroom = std::min<uint64_t>(2ull << 30, lim / 8ull);
    return lim > headroom ? (lim - headroom) : (lim / 2ull);
#endif
#else
    return std::numeric_limits<uint64_t>::max();
#endif
}

static std::string str_lower(std::string s) {
    for (char & c : s) { c = (char) std::tolower((unsigned char) c); }
    return s;
}

static std::string hip_arch_short(const cudaDeviceProp & prop) {
#if defined(MAYA_USE_HIP)
    std::string a(prop.gcnArchName);
    const size_t colon = a.find(':');
    if (colon != std::string::npos) { a.resize(colon); }
    return a;
#else
    (void) prop;
    return {};
#endif
}

static bool query_device_integrated(int dev, const cudaDeviceProp & prop) {
    int integ = 0;
    if (cudaDeviceGetAttribute(&integ, cudaDevAttrIntegrated, dev) == cudaSuccess) {
        return integ != 0;
    }
    return prop.integrated != 0;
}

static int env_pct(const char * name) {
    const char * v = std::getenv(name);
    if (!v || !*v) { return -1; }
    char * end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (end == v + std::strlen(v) && x >= 0 && x <= 100) { return (int) x; }
    return -1;
}

static int env_flag(const char * name) {
    const char * v = std::getenv(name);
    if (!v || !*v) { return -1; }
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0) { return 0; }
    if (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 || std::strcmp(v, "true") == 0) { return 1; }
    return -1;
}

#if defined(MAYA_USE_HIP) && defined(__linux__)
static void hip_linux_prefilter_visible_devices(const cuda_backend_options & opt) {
    if (!opt.devices.empty()) { return; }
    if (const char * v = std::getenv("HIP_VISIBLE_DEVICES"); v && *v) { return; }
    if (const char * v = std::getenv("ROCR_VISIBLE_DEVICES"); v && *v) { return; }

    std::string arch_filter = opt.gpu_arch;
    if (arch_filter.empty()) {
        if (const char * v = std::getenv("MAYA_NC_GPU_ARCH"); v && *v) { arch_filter = v; }
    }
    const bool discrete_only = opt.discrete_only ||
                               (env_flag("MAYA_NC_DISCRETE_ONLY") == 1) ||
                               (env_flag("MAYA_NC_HIP_DISCRETE_ONLY") == 1);

    struct KfdGpu {
        int         hip_ord = 0;
        std::string arch;
        uint64_t    vram_bytes = 0;
        bool        is_discrete = false;
    };
    std::vector<KfdGpu> gpus;
    int ord = 0;
    for (int node = 0; node < 64; ++node) {
        std::ifstream f("/sys/class/kfd/kfd/topology/nodes/" + std::to_string(node) + "/properties");
        if (!f) {
            if (node > 16) { break; }
            continue;
        }
        std::string key;
        uint64_t val = 0;
        uint64_t simd = 0, gfx_ver = 0, render_minor = 0;
        while (f >> key >> val) {
            if (key == "simd_count") { simd = val; }
            else if (key == "gfx_target_version") { gfx_ver = val; }
            else if (key == "drm_render_minor") { render_minor = val; }
        }
        if (simd == 0 || gfx_ver == 0) { continue; }
        KfdGpu g;
        g.hip_ord = ord++;
        const unsigned maj = (unsigned) (gfx_ver / 10000ull);
        const unsigned min = (unsigned) ((gfx_ver / 100ull) % 100ull);
        const unsigned stp = (unsigned) (gfx_ver % 100ull);
        char abuf[32];
        std::snprintf(abuf, sizeof abuf, "gfx%u%x%x", maj, min, stp);
        g.arch = abuf;
        if (render_minor > 0) {
            std::ifstream vf("/sys/class/drm/renderD" + std::to_string(render_minor) + "/device/mem_info_vram_total");
            if (vf >> g.vram_bytes) {
                g.is_discrete = (g.vram_bytes >= (4ull << 30)) && (g.arch.rfind("gfx115", 0) != 0);
            }
        }
        gpus.push_back(std::move(g));
    }
    if (gpus.size() <= 1) { return; }

    bool any_discrete = false;
    for (const auto & g : gpus) { if (g.is_discrete) { any_discrete = true; } }

    std::vector<int> keep;
    if (!arch_filter.empty()) {
        const std::string needle = str_lower(arch_filter);
        if (needle.rfind("gfx", 0) != 0) { return; }
        for (const auto & g : gpus) {
            if (str_lower(g.arch).find(needle) != std::string::npos) { keep.push_back(g.hip_ord); }
        }
        if (keep.empty() || keep.size() == gpus.size()) { return; }
    } else if (discrete_only) {
        for (const auto & g : gpus) {
            if (g.is_discrete) { keep.push_back(g.hip_ord); }
        }
        if (keep.empty() || keep.size() == gpus.size()) { return; }
    } else {
        if (!any_discrete) { return; }
        for (const auto & g : gpus) {
            const bool is_small_desktop_igpu =
                !g.is_discrete && g.arch.rfind("gfx115", 0) != 0 && g.vram_bytes < (4ull << 30);
            if (!is_small_desktop_igpu) { keep.push_back(g.hip_ord); }
        }
        if (keep.empty() || keep.size() == gpus.size()) { return; }
    }

    std::string vis;
    for (size_t i = 0; i < keep.size(); ++i) {
        if (i) { vis += ","; }
        vis += std::to_string(keep[i]);
    }
    // Hide excluded GPU(s) before hipInit() so ROCm's fatbin loader does not fail with hipErrorInvalidImage
    // when an unused iGPU (e.g. Ryzen gfx1036) is not in the binary's --offload-arch list.
    setenv("HIP_VISIBLE_DEVICES", vis.c_str(), 0);
}
#endif

static constexpr int kBatchMax = 64;
static constexpr int kVerifyWindow = 8;

struct DevMat {
    uint8_t *      d = nullptr;
    uint32_t       type = 0;
    int64_t        n_in = 0, n_out = 0;
    uint64_t       rb = 0, expert_stride = 0;
    const int4 *   q8_q = nullptr;
    const __half * q8_d = nullptr;
};

struct Workspace {
    bool    has_wmma = false;
    bool    integrated = false;
    bool    x16_is_bf16 = false;
    float * streams = nullptr;
    float * x = nullptr, * shortcut = nullptr, * mixer = nullptr, * ffn_in = nullptr, * ffn_out = nullptr;
    float * hidden = nullptr, * final_mixed = nullptr;
    float * qkv = nullptr, * conv = nullptr, * buf_a = nullptr;
    float * gate = nullptr, * o_all = nullptr, * onorm = nullptr;
    float * decay = nullptr, * beta = nullptr;
    float * qin = nullptr, * idx_q = nullptr, * idx_k_raw = nullptr, * idx_w = nullptr, * idx_k_norm = nullptr;
    float * k = nullptr, * v = nullptr, * attn_out = nullptr;
    float * routed = nullptr, * routed_norm = nullptr, * latent = nullptr, * routed_out = nullptr;
    float * router_logits = nullptr, * scores_idx = nullptr, * scores_attn = nullptr, * logits = nullptr;
    float * mqa_part_o = nullptr, * mqa_part_ml = nullptr;
    uint2 * ar_dma_d = nullptr;
    float * ar_dma_sc_d = nullptr;
    int     idx_score_stride = 0, idx_batch_cap = 1, mqa_batch_cap = 8;
    float * exp_up = nullptr, * router_wts = nullptr;
    float * gdp_wy = nullptr;
    size_t  gdp_wy_elems = 0;
    float * xd = nullptr, * lat_xd = nullptr, * x16_scale = nullptr;
    __half * x16 = nullptr;
    float * part_max = nullptr, * mx_scalar = nullptr, * ptop_scalar = nullptr;
    nc_sumexp_t * part_sum = nullptr;
    int32_t * router_ids = nullptr;
    int32_t * moe_uniq_eids = nullptr, * moe_exp_off = nullptr, * moe_sorted_pairs = nullptr, * moe_n_uniq = nullptr;
    int32_t * d_tokens = nullptr, * argmax_buf = nullptr;
    int64_t * d_pos0 = nullptr;
    uint32_t * d_seq = nullptr;
    int32_t * xq = nullptr, * lat_xq = nullptr;
    uint32_t * helper_req = nullptr;
    int32_t * sel = nullptr;
    int32_t * part_id = nullptr, * id_scalar = nullptr;
    uint8_t * embd_row_d = nullptr;
    size_t    embd_row_cap = 0;
#if defined(MAYA_USE_SYCL)
    cublasHandle_t blas = nullptr;
    __half * w16 = nullptr;
    size_t   w16_cap = 0;
    const float * x16_src = nullptr;
    int      x16_T = 0;
    int      x16_n_in = 0;
#else
    uint32_t * d_nf = nullptr, * d_nuc_hist = nullptr, * d_nuc_cnt = nullptr;
    unsigned long long * d_q40_sum = nullptr;
    float * d_nuc_thresh = nullptr;
    nc::top_logit * d_nuc_cands = nullptr;
#endif
    std::vector<float *>       allocs;
    std::vector<nc_sumexp_t *> allocs_d;
    std::vector<int32_t *>     allocs_i;
    float * take(size_t floats) {
        float * p = nullptr;
        NCCK(cudaMalloc(&p, floats * sizeof(float)));
        NCCK(cudaMemset(p, 0, floats * sizeof(float)));
        allocs.push_back(p);
        return p;
    }
    nc_sumexp_t * take_d(size_t n) {
        nc_sumexp_t * p = nullptr;
        NCCK(cudaMalloc(&p, n * sizeof(nc_sumexp_t)));
        NCCK(cudaMemset(p, 0, n * sizeof(nc_sumexp_t)));
        allocs_d.push_back(p);
        return p;
    }
    int32_t * take_i(size_t ints) {
        int32_t * p = nullptr;
        NCCK(cudaMalloc(&p, ints * sizeof(int32_t)));
        NCCK(cudaMemset(p, 0, ints * sizeof(int32_t)));
        allocs_i.push_back(p);
        return p;
    }
};

struct LayerGpu {
    int        di = 0;
    mixer_kind mixer = mixer_kind::gdp;
    ffn_kind   ffn = ffn_kind::none;
    bool       is_mtp = false;
    int64_t    ffn_width = 0;
    int        gdp_index = -1, sparse_index = -1;

    DevMat wq, wk, wv, wo, wgate, ssm_alpha, ssm_beta;
    DevMat idx_q_b, idx_k, idx_proj;
    DevMat ffn_up, ffn_down;
    DevMat ffn_gate_inp, ffn_latent_down, ffn_latent_up, ffn_up_exps, ffn_down_exps, ffn_up_shexp, ffn_down_shexp;
    DevMat nextn_eh_proj;

    // 3-tier expert offloading (nullptr when all experts are contiguous in VRAM)
    const uint8_t ** up_table_d = nullptr;
    const uint8_t ** dn_table_d = nullptr;
    uint8_t *  exp_tier_d = nullptr;
    uint32_t * exp_counts_d = nullptr;
    uint8_t *  up_vram_d = nullptr;
    uint8_t *  dn_vram_d = nullptr;
    uint8_t *  up_ram_h = nullptr;
    uint8_t *  dn_ram_h = nullptr;
    uint8_t *  up_ram_d = nullptr;
    uint8_t *  dn_ram_d = nullptr;
    uint32_t   n_vram_slots = 0;
    uint32_t   n_ram_slots = 0;
    std::vector<const uint8_t *> up_ptrs_h, dn_ptrs_h;
    std::vector<const uint8_t *> backing_up_h, backing_dn_h;
    std::vector<uint8_t>  exp_tier;      // 0=VRAM, 1=RAM, 2=SSD
    std::vector<uint8_t>  backing_tier;  // original non-VRAM tier (1=RAM, 2=SSD, 0=VRAM-only)
    std::vector<int32_t>  ssd_slot;      // slot in DevCtx SSD LRU ring (-1 if not staged)
    std::vector<uint64_t> ssd_gen;
    std::vector<int32_t>  slot_eid;
    std::vector<int32_t>  eid_slot;
    std::vector<uint32_t> exp_hits;
    std::vector<int32_t>  vram_slot_of;
    std::vector<int32_t>  vram_slot_eid;
    std::vector<int32_t>  ram_slot_of;
    std::vector<uint32_t> ram_slot_eid;
    std::vector<uint32_t> exp_score_h;
    std::vector<uint64_t> exp_last_seen_h;
    uint8_t * up_ram_parts[nc::kMaxNumaPools] = {};
    uint8_t * dn_ram_parts[nc::kMaxNumaPools] = {};
    int       ram_n_parts = 0;
    uint64_t  up_part_stride = 0, dn_part_stride = 0;
    uint32_t  n_vram = 0, n_ram = 0;
    uint32_t  layer_idx = 0;
    const uint8_t * h_up_src = nullptr;
    const uint8_t * h_dn_src = nullptr;
    tiers::DirectFile * up_df = nullptr;
    tiers::DirectFile * dn_df = nullptr;
    uint64_t up_file_off = 0, dn_file_off = 0;
    uint64_t up_stride = 0, dn_stride = 0;
    bool has_ssd = false;
    bool has_host_stage = false;

    // Mixed-GPU helper expert split (non-null when part of this MoE layer runs on helper_di_)
    const uint8_t ** helper_up_table_d = nullptr;
    const uint8_t ** helper_dn_table_d = nullptr;
    std::vector<const uint8_t *> helper_up_ptrs_h, helper_dn_ptrs_h;
    const uint8_t * helper_up_direct = nullptr;
    const uint8_t * helper_dn_direct = nullptr;
    uint32_t n_lead_exp = 0;
    uint32_t n_helper_exp = 0;
    bool     has_helper = false;
    bool     has_lead_experts = true;
    std::vector<uint8_t>  exp_loc;        // 0=Lead VRAM, 1=Helper VRAM, 2=RAM/SSD
    std::vector<uint64_t> mixed_exp_hits; // cumulative hit count per expert (mixed helper)
    std::vector<float>    exp_score;    // decaying score for live hot-expert swapping
    int                   exch_idx = -1;
    int                   last_T_recorded = 0;
    bool                  has_ids_pending = false;
    bool                  last_req_bf16   = false;

    float * attn_norm = nullptr, * hc_attn_read = nullptr, * hc_attn_write = nullptr, * hc_attn_ret = nullptr;
    float * ssm_conv_w = nullptr, * ssm_a = nullptr, * ssm_dt = nullptr, * ssm_norm = nullptr;
    float * idx_q_norm_w = nullptr, * idx_q_norm_b = nullptr, * idx_k_norm_w = nullptr, * idx_k_norm_b = nullptr;
    float * ffn_norm = nullptr, * hc_ffn_read = nullptr, * hc_ffn_write = nullptr, * hc_ffn_ret = nullptr;
    float * hc_moe_read = nullptr, * ffn_pre_exp_norm = nullptr, * ffn_routed_norm = nullptr;
    float * router_bias_d = nullptr;
    float * nextn_enorm = nullptr, * nextn_hnorm = nullptr, * nextn_norm = nullptr;
};

struct TpShard {
    int64_t g0 = 0, g_n = 0;
    int64_t gdp_d0 = 0, gdp_d = 0;
    int64_t gdp_v0 = 0, gdp_v = 0;
    int64_t h0 = 0, h_n = 0;
    int64_t fx0 = 0, fx_n = 0;
    int64_t fd0 = 0, fd_n = 0;
    int64_t v0 = 0, v_n = 0;
};

static bool split_aligned(int64_t total, int64_t align, const std::vector<double> & w,
                          std::vector<int64_t> & off, std::vector<int64_t> & cnt) {
    const size_t N = w.size();
    off.assign(N, 0);
    cnt.assign(N, 0);
    if (total == 0) { return true; }
    if (align <= 0 || (total % align) != 0) { return false; }
    const int64_t units = total / align;
    if (units < (int64_t) N) { return false; }
    double wsum = 0.0;
    for (double x : w) { wsum += (x > 0.0 ? x : 1.0); }
    std::vector<int64_t> u(N, 1);
    int64_t rem = units - (int64_t) N;
    std::vector<double> frac(N, 0.0);
    for (size_t i = 0; i < N; ++i) {
        const double  exact = (double) units * ((w[i] > 0.0 ? w[i] : 1.0) / wsum);
        const int64_t want  = std::max<int64_t>(1, (int64_t) std::floor(exact));
        const int64_t add   = std::min<int64_t>(rem, want - 1);
        u[i] += add;
        rem  -= add;
        frac[i] = exact - (double) u[i];
    }
    while (rem > 0) {
        size_t best = 0;
        for (size_t i = 1; i < N; ++i) {
            if (frac[i] > frac[best]) { best = i; }
        }
        ++u[best];
        frac[best] -= 1.0;
        --rem;
    }
    int64_t cur = 0;
    for (size_t i = 0; i < N; ++i) {
        off[i] = cur;
        cnt[i] = u[i] * align;
        cur += cnt[i];
    }
    return cur == total;
}

struct DevCtx {
    int          runtime = 0;
    int          cc_major = 0;
    int          cc_minor = 0;
    bool         integrated = false;
    bool         can_map_host = false;
    bool         uma_direct = false;
    bool         has_wmma = false;
    uma_dev_plan uma_plan;
    std::string  arch;
    uint64_t     free_bytes = 0;
    uint64_t     total_bytes = 0;
    uint64_t     budget = 0;
    std::string  name;
    cudaStream_t stream = nullptr;
    cudaEvent_t  ev_req[2]  = {nullptr, nullptr};
    cudaEvent_t  ev_done[2] = {nullptr, nullptr};
    cudaStream_t copy_d2h_stream = nullptr;
    cudaStream_t copy_h2d_stream = nullptr;
    cudaEvent_t  ev_pack = nullptr;
    cudaEvent_t  ev_d2h[4] = {nullptr, nullptr, nullptr, nullptr};
    cudaEvent_t  ev_h2d_done = nullptr;
    float *      h_ar_sc_in = nullptr;
    float *      h_ar_sc_out = nullptr;
    uint8_t *    h_ar_dma_in = nullptr;
    uint8_t *    h_ar_dma_out = nullptr;
    Workspace    ws;
    TpShard      sh;
    DevMat       output_tp;
    float *      output_norm_tp = nullptr;
    float *      hc_head_read_tp = nullptr;
    // Mapped pinned buffers for TP argmax / draft_top (host + device pointers for HIP portability)
    uint32_t *    h_ar_f = nullptr;
    uint32_t *    d_ar_f = nullptr;
    float *       h_tp_v = nullptr;
    float *       d_tp_v = nullptr;
    int32_t *     h_tp_id = nullptr;
    int32_t *     d_tp_id = nullptr;
    nc_sumexp_t * h_tp_sum = nullptr;
    nc_sumexp_t * d_tp_sum = nullptr;
#if !defined(MAYA_USE_SYCL)
    // Mapped pinned host slots for compact GPU top_nucleus readback
    float *         h_nuc_max = nullptr;
    float *         d_nuc_max = nullptr;
    uint32_t *      h_nuc_nf = nullptr;
    uint32_t *      d_nuc_nf = nullptr;
    uint64_t *      h_nuc_q40 = nullptr;
    uint64_t *      d_nuc_q40 = nullptr;
    uint32_t *      h_nuc_cnt = nullptr;
    uint32_t *      d_nuc_cnt = nullptr;
    nc::top_logit * h_nuc_cands = nullptr;
    nc::top_logit * d_nuc_cands = nullptr;
#endif
    // Per-device pinned staging ring (LRU) for SSD-tier experts
    uint8_t *    ssd_ring_up_h = nullptr;
    uint8_t *    ssd_ring_dn_h = nullptr;
    uint8_t *    ssd_ring_up_d = nullptr;
    uint8_t *    ssd_ring_dn_d = nullptr;
    uint64_t     ssd_ring_up_stride = 0, ssd_ring_dn_stride = 0;
    int          ssd_ring_slots = 0;
    uint64_t     ssd_calls = 0;
    std::vector<int64_t>  ssd_slot_owner;  // (layer_idx << 20) | eid, -1 if free
    std::vector<uint64_t> ssd_slot_used;
    // Per-device VRAM staging buffer for plain-RAM / SSD experts on Intel SYCL
    uint8_t *    dev_stage_up_d = nullptr;
    uint8_t *    dev_stage_dn_d = nullptr;
    uint64_t     dev_stage_up_stride = 0, dev_stage_dn_stride = 0;
    int          dev_stage_slots = 0;
#if defined(MAYA_USE_SYCL)
    cudaStream_t     copy_stream = nullptr;
    cudaEvent_t      ev_rids_ready = nullptr;
    cudaEvent_t      ev_copy_done[2] = {nullptr, nullptr};
    cudaEvent_t      ev_comp_done[2] = {nullptr, nullptr};
    bool             stage_bank_busy[2] = {false, false};
    int              stage_cur_bank = 0;
    int              stage_bank_slots = 0;
    const uint8_t ** h_up_tbl_pin[2] = {nullptr, nullptr};
    const uint8_t ** h_dn_tbl_pin[2] = {nullptr, nullptr};
    const uint8_t ** h_vram_up_tbl_pin[2] = {nullptr, nullptr};
    const uint8_t ** h_vram_dn_tbl_pin[2] = {nullptr, nullptr};
    const uint8_t ** d_wave_up_tbl[2] = {nullptr, nullptr};
    const uint8_t ** d_wave_dn_tbl[2] = {nullptr, nullptr};
    int32_t *        h_rids_pin = nullptr;
    int32_t *        h_wave_uniq[2] = {nullptr, nullptr};
    int32_t *        h_wave_off[2] = {nullptr, nullptr};
    int32_t *        h_wave_pairs[2] = {nullptr, nullptr};
    int32_t *        h_wave_nuniq[2] = {nullptr, nullptr};
    int32_t *        d_wave_uniq[2] = {nullptr, nullptr};
    int32_t *        d_wave_off[2] = {nullptr, nullptr};
    int32_t *        d_wave_pairs[2] = {nullptr, nullptr};
    int32_t *        d_wave_nuniq[2] = {nullptr, nullptr};
#if !defined(_WIN32)
    uint8_t *        h_tier2_up[2] = {nullptr, nullptr};
    uint8_t *        h_tier2_dn[2] = {nullptr, nullptr};
#endif
#endif
    // Dynamic hot-expert VRAM cache stats & 1-expert pinned swap scratch
    uint64_t *   d_exp_stats = nullptr;
    uint8_t *    swap_tmp_up_h = nullptr;
    uint8_t *    swap_tmp_dn_h = nullptr;
#if defined(MAYA_USE_HIP)
    // Discrete-HIP async SDMA double-buffered staging for RAM/SSD-miss experts
    cudaStream_t     copy_stream = nullptr;
    cudaEvent_t      ev_rids_ready = nullptr;
    cudaEvent_t      ev_rids_done = nullptr;
    cudaEvent_t      ev_copy_done[2] = {nullptr, nullptr};
    cudaEvent_t      ev_comp_done[2] = {nullptr, nullptr};
    cudaEvent_t      ev_vram_meta_done = nullptr;
    uint8_t *        sdma_up_d[2] = {nullptr, nullptr};
    uint8_t *        sdma_dn_d[2] = {nullptr, nullptr};
    const uint8_t ** sdma_up_tbl_d[2] = {nullptr, nullptr};
    const uint8_t ** sdma_dn_tbl_d[2] = {nullptr, nullptr};
    const uint8_t ** sdma_up_tbl_h[2] = {nullptr, nullptr};
    const uint8_t ** sdma_dn_tbl_h[2] = {nullptr, nullptr};
    int32_t *        sdma_rids_h = nullptr;
    int32_t *        sdma_wave_uniq_h[3] = {nullptr, nullptr, nullptr};
    int32_t *        sdma_wave_off_h[3] = {nullptr, nullptr, nullptr};
    int32_t *        sdma_wave_pairs_h[3] = {nullptr, nullptr, nullptr};
    int32_t *        sdma_wave_n_uniq_h[3] = {nullptr, nullptr, nullptr};
    uint64_t         sdma_up_stride = 0, sdma_dn_stride = 0;
    int              sdma_slots = 0;
    int              sdma_buf_cur = 0;
    bool             sdma_buf_used[2] = {false, false};
    bool             sdma_wave_meta_used[2] = {false, false};
    bool             sdma_vram_meta_used = false;
#endif
    // Double-buffered VRAM staging for hybrid GPU+CPU prefill of heavy RAM-resident experts
    static constexpr int kStageBanks = 2;
    static constexpr int kStageBatch = 4;
    uint8_t *    stage_up_d[kStageBanks] = {nullptr, nullptr};
    uint8_t *    stage_dn_d[kStageBanks] = {nullptr, nullptr};
    int32_t *    stage_meta_d[kStageBanks] = {nullptr, nullptr};
    cudaEvent_t  ev_stage_h2d[kStageBanks] = {nullptr, nullptr};
    cudaEvent_t  ev_stage_done[kStageBanks] = {nullptr, nullptr};
    bool         stage_ready = false;
    double       pcie_gbps = 0.0;
};

class cuda_backend final : public backend {
  public:
    cuda_backend(const model & m, const cuda_backend_options & opt) : m_(m), opt_(opt) {
        const hparams & hp = m.hp;
        E_ = hp.n_embd;
        S_ = hp.hc_mult;
        H_ = hp.n_head;
        D_ = hp.head_dim;
        Vd_ = hp.value_dim;
        Id_ = hp.idx_head_dim;
        Ih_ = hp.idx_n_head;
        G_ = hp.ssm_group_count;
        K_ = hp.ssm_state_size;
        Vh_ = hp.gdp_v_head();
        GdpD_ = hp.gdp_d();
        GdpV_ = hp.gdp_v();
        R_ = 3;
        L_ = hp.moe_latent;
        Fx_ = hp.n_ff_exp_value;
        n_layer_ = hp.n_layer;
        n_exp_ = hp.n_expert;
        k_ = hp.n_expert_used;
        rms_eps_ = hp.rms_eps;
        ln_eps_ = hp.ln_eps;
        attn_scale_ = 1.0f / std::sqrt((float) D_);
        idx_scale_ = 1.0f / (std::sqrt((float) Id_) * std::sqrt((float) Ih_));
        topk_ = hp.idx_top_k;
        n_ctx_ = opt.n_ctx;
        n_seq_max_ = opt.n_seq_max;
        if (n_ctx_ <= 0 || n_seq_max_ <= 0) { throw error("cuda backend: bad context or sequence count"); }
        kv_mode_ = opt.kv == "f32" ? 0 : opt.kv == "f16" ? 1 : opt.kv == "q8" ? 2 : -1;
        if (kv_mode_ < 0) { throw error("cuda backend: --kv needs f16, q8 or f32"); }
        kv_str_ = kv_mode_ == 0 ? "f32" : kv_mode_ == 1 ? "f16" : "q8";
        mtp_ = opt.mtp && m.has_mtp();
        if (opt.mtp && !m.has_mtp()) {
            throw error("cuda backend: MTP was requested, but " + m.mtp_note());
        }

#if defined(MAYA_USE_HIP) && defined(__linux__)
        hip_linux_prefilter_visible_devices(opt);
#endif
        int visible = 0;
        NCCK(cudaGetDeviceCount(&visible));
        if (visible <= 0) { throw error("cuda backend: no GPU device is visible"); }
#if defined(MAYA_USE_SYCL)
        {
            std::string ierr;
            if (!::maya::sycl_compat::nc::discrete_ok(ierr)) { throw error(ierr); }
        }
        use_vram_stage_ = (env_flag("MAYA_NC_SYCL_ZERO_COPY") != 1);
        hot_swap_ = use_vram_stage_ && (env_flag("MAYA_NC_HOT_SWAP") != 0);
#endif
        std::vector<int> devs_list = opt.devices;
        if (devs_list.empty()) {
            std::string arch_filter = opt.gpu_arch;
            if (arch_filter.empty()) {
                if (const char * v = std::getenv("MAYA_NC_GPU_ARCH"); v && *v) { arch_filter = v; }
            }
            const bool discrete_only = opt.discrete_only ||
                                       (env_flag("MAYA_NC_DISCRETE_ONLY") == 1) ||
                                       (env_flag("MAYA_NC_HIP_DISCRETE_ONLY") == 1);
            struct ProbeDev {
                int         idx = 0;
                std::string name;
                std::string arch;
                bool        integrated = false;
                uint64_t    total_mem = 0;
            };
            std::vector<ProbeDev> probed;
            probed.reserve((size_t) visible);
#if defined(MAYA_USE_HIP)
            bool any_discrete = false;
#endif
            for (int i = 0; i < visible; ++i) {
                cudaDeviceProp prop{};
                NCCK(cudaGetDeviceProperties(&prop, i));
                ProbeDev pd;
                pd.idx = i;
                pd.name = prop.name;
                pd.arch = hip_arch_short(prop);
                pd.integrated = query_device_integrated(i, prop);
                pd.total_mem = (uint64_t) prop.totalGlobalMem;
#if defined(MAYA_USE_HIP)
                if (!pd.integrated) { any_discrete = true; }
#endif
                probed.push_back(std::move(pd));
            }
            if (!arch_filter.empty()) {
                const std::string needle = str_lower(arch_filter);
                for (const auto & pd : probed) {
                    if (str_lower(pd.arch).find(needle) != std::string::npos ||
                        str_lower(pd.name).find(needle) != std::string::npos) {
                        devs_list.push_back(pd.idx);
                    }
                }
                if (devs_list.empty()) {
                    std::string avail_str;
                    for (size_t i = 0; i < probed.size(); ++i) {
                        avail_str += (i ? ", " : "") + std::to_string(probed[i].idx) + ":" + probed[i].name;
                        if (!probed[i].arch.empty()) { avail_str += "[" + probed[i].arch + "]"; }
                    }
                    throw error("cuda backend: no visible GPU matches --gpu-arch \"" + arch_filter +
                                "\" (visible: " + avail_str + ")");
                }
            } else if (discrete_only) {
                for (const auto & pd : probed) {
                    if (!pd.integrated) { devs_list.push_back(pd.idx); }
                }
                if (devs_list.empty()) {
                    throw error("cuda backend: --discrete-only found no discrete GPU among visible devices");
                }
            } else {
                for (const auto & pd : probed) {
#if defined(MAYA_USE_HIP)
                    // On desktop Ryzen + Radeon PCs, skip small unsupported desktop iGPUs (<4 GiB, not Strix/Gorgon Halo)
                    // when a discrete Radeon card is present, so the iGPU cannot be picked by accident.
                    const bool is_small_desktop_igpu =
                        any_discrete && pd.integrated &&
                        pd.arch.rfind("gfx115", 0) != 0 &&
                        pd.total_mem < (4ull << 30);
                    if (is_small_desktop_igpu) {
                        std::fprintf(stderr, "nc-hip: skipping small desktop iGPU dev %d (%s, %s, %.0f MiB)\n",
                                     pd.idx, pd.name.c_str(), pd.arch.c_str(),
                                     (double) pd.total_mem / (double) (1u << 20));
                        continue;
                    }
#endif
                    devs_list.push_back(pd.idx);
                }
            }
        }
        for (int d : devs_list) {
            if (d < 0 || d >= visible) { throw error("cuda backend: device " + std::to_string(d) + " is not visible"); }
        }
        // per-layer state sizes and weight bytes (splitting mandatory non-expert vs routed expert bytes)
        std::vector<uint64_t> layer_bytes(n_layer_, 0);
        std::vector<uint64_t> layer_mand_bytes(n_layer_, 0);
        std::vector<uint64_t> layer_exp_bytes(n_layer_, 0);
        uint64_t              global_bytes = 0;
        uint64_t              mtp_mand_bytes = 0, mtp_exp_bytes = 0;
        auto add_t_bytes = [](const gguf_tensor * t, uint64_t & dst) {
            if (t) { dst += t->nbytes; }
        };
        auto add_f_bytes = [](const gguf_tensor * t, uint64_t & dst) {
            if (t) { dst += (uint64_t) t->nelements() * sizeof(float); }
        };
        auto count_layer = [&](const layer_tensors & lt, uint64_t & mand, uint64_t & exp) {
            add_f_bytes(lt.attn_norm, mand);
            add_f_bytes(lt.hc_attn_read, mand);
            add_f_bytes(lt.hc_attn_write, mand);
            add_f_bytes(lt.hc_attn_mix, mand);
            add_f_bytes(lt.nextn_enorm, mand);
            add_f_bytes(lt.nextn_hnorm, mand);
            add_t_bytes(lt.nextn_eh_proj, mand);
            add_f_bytes(lt.nextn_norm, mand);
            add_t_bytes(lt.wq, mand);
            add_t_bytes(lt.wk, mand);
            add_t_bytes(lt.wv, mand);
            add_t_bytes(lt.wo, mand);
            add_t_bytes(lt.wgate, mand);
            add_f_bytes(lt.ssm_conv1d, mand);
            add_t_bytes(lt.ssm_alpha, mand);
            add_t_bytes(lt.ssm_beta, mand);
            add_f_bytes(lt.ssm_a, mand);
            add_f_bytes(lt.ssm_dt, mand);
            add_f_bytes(lt.ssm_norm, mand);
            add_f_bytes(lt.idx_q_norm_w, mand);
            add_f_bytes(lt.idx_q_norm_b, mand);
            add_f_bytes(lt.idx_k_norm_w, mand);
            add_f_bytes(lt.idx_k_norm_b, mand);
            add_t_bytes(lt.idx_q_b, mand);
            add_t_bytes(lt.idx_k, mand);
            add_t_bytes(lt.idx_proj, mand);
            add_f_bytes(lt.ffn_norm, mand);
            add_f_bytes(lt.hc_ffn_read, mand);
            add_f_bytes(lt.hc_ffn_write, mand);
            add_f_bytes(lt.hc_ffn_mix, mand);
            add_t_bytes(lt.ffn_up, mand);
            add_t_bytes(lt.ffn_down, mand);
            add_f_bytes(lt.hc_moe_read, mand);
            add_f_bytes(lt.ffn_pre_exp_norm, mand);
            add_t_bytes(lt.ffn_gate_inp, mand);
            add_f_bytes(lt.ffn_exp_probs_b, mand);
            add_t_bytes(lt.ffn_latent_down, mand);
            add_t_bytes(lt.ffn_latent_up, mand);
            add_f_bytes(lt.ffn_routed_norm, mand);
            add_t_bytes(lt.ffn_up_shexp, mand);
            add_t_bytes(lt.ffn_down_shexp, mand);
            add_t_bytes(lt.ffn_up_exps, exp);
            add_t_bytes(lt.ffn_down_exps, exp);
        };
        for (uint32_t il = 0; il < n_layer_; ++il) {
            count_layer(m.layers[il], layer_mand_bytes[il], layer_exp_bytes[il]);
            layer_bytes[il] = layer_mand_bytes[il] + layer_exp_bytes[il];
        }
        if (mtp_) {
            count_layer(m.layers[n_layer_], mtp_mand_bytes, mtp_exp_bytes);
            if (m.mtp_token_embd && m.mtp_token_embd != m.token_embd) { mtp_mand_bytes += m.mtp_token_embd->nbytes; }
            if (m.mtp_output && m.mtp_output != m.output) { mtp_mand_bytes += m.mtp_output->nbytes; }
        }
        add_t_bytes(m.token_embd, global_bytes);
        add_t_bytes(m.output, global_bytes);
        add_f_bytes(m.output_norm, global_bytes);
        add_f_bytes(m.hc_head_read, global_bytes);
        const uint64_t gdp_state_bytes = (uint64_t) (3 * (int64_t) hp.gdp_channels() + G_ * Vh_ * K_) * sizeof(float) * n_seq_max_;
        const size_t   kv_rb_k = kv_row_bytes(kv_mode_, D_);
        const size_t   kv_rb_v = kv_row_bytes(kv_mode_, Vd_);
        const size_t   kv_rb_i = kv_row_bytes(kv_mode_, Id_);
        const uint64_t kv_bytes_per_layer_tok = (uint64_t) (kv_rb_k + kv_rb_v + kv_rb_i);
        const uint64_t kv_state_bytes  = (uint64_t) n_ctx_ * kv_bytes_per_layer_tok * (uint64_t) n_seq_max_;
        std::vector<uint64_t> layer_cost(n_layer_), layer_mand_cost(n_layer_);
        uint64_t total_exp_bytes = mtp_ ? mtp_exp_bytes : 0;
        for (uint32_t il = 0; il < n_layer_; ++il) {
            const uint64_t st_cost = (hp.head_count_kv[il] == 0 ? gdp_state_bytes : kv_state_bytes);
            layer_cost[il] = layer_bytes[il] + st_cost;
            layer_mand_cost[il] = layer_mand_bytes[il] + st_cost;
            total_exp_bytes += layer_exp_bytes[il];
        }

        uint32_t max_ff_dense = 0;
        const uint32_t lim_ff = mtp_ ? n_layer_ + 1 : n_layer_;
        for (uint32_t il = 0; il < lim_ff; ++il) {
            if (hp.n_ff_exp[il] == 0) { max_ff_dense = std::max(max_ff_dense, hp.n_ff[il]); }
        }
        Fdense_ = max_ff_dense;

        // devices
        devs_.resize(devs_list.size());
        std::vector<uint64_t> dev_bw(devs_list.size(), 1);
        const int no_wmma_env = env_flag("MAYA_NC_NO_WMMA");
#if defined(MAYA_USE_HIP)
        moe_wmma_enabled_ = (env_flag("MAYA_NC_NO_MOE_WMMA") != 1);
#endif
        // Chunk-parallel WY GDP prefill mode: MAYA_NC_GDP_WY = off|0, fp32|1, tc|2, auto (default fp32)
        gdp_wy_mode_ = 1;
        if (const char * wy_env = std::getenv("MAYA_NC_GDP_WY")) {
            std::string s(wy_env);
            for (char & ch : s) { ch = (char) std::tolower((unsigned char) ch); }
            if (s == "0" || s == "off" || s == "no" || s == "false") { gdp_wy_mode_ = 0; }
            else if (s == "2" || s == "tc" || s == "wmma") { gdp_wy_mode_ = 2; }
            else if (s == "1" || s == "fp32" || s == "on" || s == "auto") { gdp_wy_mode_ = 1; }
        }
        const int uma_cap_env = env_flag("MAYA_NC_UMA_CAP");
        const int uma_direct_env = env_flag("MAYA_NC_UMA_DIRECT");
        const double uma_headroom_ovr = env_double("MAYA_NC_UMA_HEADROOM_GIB");
        const uint64_t ram_total = host_mem_total_bytes();
        const uint64_t ram_avail = host_mem_available_bytes();
        for (size_t i = 0; i < devs_list.size(); ++i) {
            devs_[i].runtime = devs_list[i];
            cudaSetDevice(devs_[i].runtime);
            cudaDeviceProp prop;
            NCCK(cudaGetDeviceProperties(&prop, devs_[i].runtime));
            devs_[i].cc_major = prop.major;
            devs_[i].cc_minor = prop.minor;
            devs_[i].integrated = query_device_integrated(devs_[i].runtime, prop);
#if defined(MAYA_USE_SYCL)
            devs_[i].can_map_host = false;
#else
            devs_[i].can_map_host = (prop.canMapHostMemory != 0);
#endif
            devs_[i].arch = hip_arch_short(prop);
#if defined(MAYA_USE_HIP)
            tf32_ok_ = false;
#if defined(MAYA_HAS_WMMA) && MAYA_HAS_WMMA
            {
                const std::string arch(prop.gcnArchName);
                const bool arch_wmma =
                    (arch.rfind("gfx1100", 0) == 0 || arch.rfind("gfx1101", 0) == 0 ||
                     arch.rfind("gfx1102", 0) == 0 || arch.rfind("gfx1103", 0) == 0 ||
                     arch.rfind("gfx1150", 0) == 0 || arch.rfind("gfx1151", 0) == 0 ||
                     arch.rfind("gfx1152", 0) == 0 || arch.rfind("gfx1200", 0) == 0 ||
                     arch.rfind("gfx1201", 0) == 0);
                devs_[i].has_wmma = arch_wmma && (no_wmma_env != 1);
            }
#else
            devs_[i].has_wmma = false;
#endif
#elif defined(MAYA_USE_SYCL)
            tf32_ok_ = false;
            devs_[i].has_wmma = false;
#else
            if (prop.major < 8) { tf32_ok_ = false; }
            devs_[i].has_wmma = (prop.major >= 7) && (no_wmma_env != 1);
#endif
            devs_[i].ws.has_wmma = devs_[i].has_wmma;
            devs_[i].ws.integrated = devs_[i].integrated;
#if !defined(MAYA_USE_SYCL)
            int mem_clk = 1, bus_w = 1;
            cudaDeviceGetAttribute(&mem_clk, cudaDevAttrMemoryClockRate, devs_[i].runtime);
            cudaDeviceGetAttribute(&bus_w, cudaDevAttrGlobalMemoryBusWidth, devs_[i].runtime);
            if (mem_clk > 0 && bus_w > 0) {
                dev_bw[i] = (uint64_t) mem_clk * (uint64_t) bus_w;
            }
#endif
            NCCK(cudaStreamCreateWithFlags(&devs_[i].stream, cudaStreamNonBlocking));
            NCCK(cudaStreamCreateWithFlags(&devs_[i].copy_d2h_stream, cudaStreamNonBlocking));
            NCCK(cudaStreamCreateWithFlags(&devs_[i].copy_h2d_stream, cudaStreamNonBlocking));
            NCCK(cudaEventCreateWithFlags(&devs_[i].ev_pack, cudaEventDisableTiming));
            for (int e = 0; e < 4; ++e) {
                NCCK(cudaEventCreateWithFlags(&devs_[i].ev_d2h[e], cudaEventDisableTiming));
            }
            NCCK(cudaEventCreateWithFlags(&devs_[i].ev_h2d_done, cudaEventDisableTiming));
            size_t free_b = 0, total_b = 0;
            NCCK(cudaMemGetInfo(&free_b, &total_b));
            uma_dev_mem udm;
            udm.integrated   = devs_[i].integrated;
            udm.driver_free  = free_b;
            udm.driver_total = total_b;
#if !defined(_WIN32) && defined(MAYA_USE_HIP)
            if (udm.integrated) {
                udm.vram_known = hip_sysfs_vram_info(devs_[i].runtime, &udm.vram_total, &udm.vram_used);
            }
            udm.assume_shared_if_unknown = true;
#elif !defined(_WIN32)
            udm.assume_shared_if_unknown = true;
#else
            udm.assume_shared_if_unknown = false;
#endif
            devs_[i].uma_plan    = uma_plan_device(udm, ram_total, ram_avail, uma_headroom_ovr, uma_cap_env != 0);
            devs_[i].free_bytes  = devs_[i].uma_plan.effective_free;
            devs_[i].total_bytes = total_b;
            devs_[i].name        = std::string(prop.name);
#if defined(MAYA_USE_HIP)
            const uint64_t reserve = opt.vram_reserve_set
                                         ? opt.vram_reserve
                                         : (devs_[i].integrated ? (512ull << 20) : (1024ull << 20));
            devs_[i].budget = devs_[i].free_bytes > reserve ? devs_[i].free_bytes - reserve : 0;
            if (devs_[i].integrated) {
                const uint64_t head_b = uma_headroom_bytes(ram_total, uma_headroom_ovr);
                std::fprintf(stderr,
                             "nemochonk: GPU%zu (%s): unified memory (driver %.1f GiB free, RAM %.1f GiB avail, "
                             "%.1f GiB headroom -> %.1f GiB budget%s)\n",
                             i, prop.name, (double) free_b / (double) (1ull << 30),
                             (double) ram_avail / (double) (1ull << 30), (double) head_b / (double) (1ull << 30),
                             (double) devs_[i].budget / (double) (1ull << 30),
                             devs_[i].uma_plan.shares_ram ? ", shared RAM" : ", dedicated carve-out");
            }
            name_ += (i ? ", " : "") + devs_[i].name + " [" +
                     (devs_[i].arch.empty() ? std::string("hip") : devs_[i].arch) + ", " +
                     (devs_[i].integrated ? "iGPU" : "dGPU") + "]";
#else
            const uint64_t reserve = opt.vram_reserve;
            devs_[i].budget = devs_[i].free_bytes > reserve ? devs_[i].free_bytes - reserve : 0;
            if (devs_[i].integrated) {
                const uint64_t head_b = uma_headroom_bytes(ram_total, uma_headroom_ovr);
                std::fprintf(stderr,
                             "nemochonk: GPU%zu (%s): unified memory (driver %.1f GiB free, RAM %.1f GiB avail, "
                             "%.1f GiB headroom -> %.1f GiB budget%s)\n",
                             i, prop.name, (double) free_b / (double) (1ull << 30),
                             (double) ram_avail / (double) (1ull << 30), (double) head_b / (double) (1ull << 30),
                             (double) devs_[i].budget / (double) (1ull << 30),
                             devs_[i].uma_plan.shares_ram ? ", shared RAM" : ", dedicated carve-out");
            }
            name_ += (i ? ", " : "") + devs_[i].name;
#endif
        }
#if !defined(MAYA_USE_SYCL)
        // Measure sustained streaming DRAM read bandwidth (256 MiB > L2 cache on all GPUs) when running multi-GPU
        if (devs_.size() > 1 && env_flag("MAYA_NC_BW_PROBE") != 0) {
            constexpr size_t kProbeBytes = 256ull << 20;
            constexpr int    kProbeN4    = (int) (kProbeBytes / sizeof(int4));
            for (size_t i = 0; i < devs_.size(); ++i) {
                if (devs_[i].free_bytes < (512ull << 20)) { continue; }
                cudaSetDevice(devs_[i].runtime);
                int4 *  buf = nullptr;
                float * sink = nullptr;
                if (cudaMalloc(&buf, kProbeBytes) == cudaSuccess && cudaMalloc(&sink, 16) == cudaSuccess) {
                    NCCK(cudaMemsetAsync(buf, 1, kProbeBytes, devs_[i].stream));
                    bw_probe_kernel<<<256, 256, 0, devs_[i].stream>>>(buf, kProbeN4, sink);
                    NCCK(cudaStreamSynchronize(devs_[i].stream));
                    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                    NCCK(cudaEventCreate(&ev0));
                    NCCK(cudaEventCreate(&ev1));
                    NCCK(cudaEventRecord(ev0, devs_[i].stream));
                    for (int rep = 0; rep < 3; ++rep) {
                        bw_probe_kernel<<<256, 256, 0, devs_[i].stream>>>(buf, kProbeN4, sink);
                    }
                    NCCK(cudaEventRecord(ev1, devs_[i].stream));
                    NCCK(cudaEventSynchronize(ev1));
                    float ms = 0.0f;
                    NCCK(cudaEventElapsedTime(&ms, ev0, ev1));
                    cudaEventDestroy(ev0);
                    cudaEventDestroy(ev1);
                    if (ms > 0.01f) {
                        const double gbps = (3.0 * (double) kProbeBytes) / ((double) ms * 1e6);
                        dev_bw[i] = (uint64_t) std::max(10.0, gbps * 100.0);
                    }
                }
                if (buf) { cudaFree(buf); }
                if (sink) { cudaFree(sink); }
            }
            // Identical GPUs (same model name) have identical hardware bandwidth; equalize so transient
            // P0/P8 clock jitter during the 1 ms probe cannot tilt balanced splits unevenly.
            bool all_same_name = true;
            for (size_t i = 1; i < devs_.size(); ++i) {
                if (devs_[i].name != devs_[0].name) { all_same_name = false; break; }
            }
            if (all_same_name) {
                uint64_t bw_sum = 0;
                for (uint64_t v : dev_bw) { bw_sum += v; }
                const uint64_t bw_avg = std::max<uint64_t>(1ull, bw_sum / (uint64_t) devs_.size());
                for (uint64_t & v : dev_bw) { v = bw_avg; }
            }
        }
#endif
        // Workspace + verify-window + CUDA allocator margin per device
        const uint64_t vw_max_bytes = (uint64_t) kVerifyWindow *
                                      ((uint64_t) 32 * (uint64_t) (3 * (int64_t) hp.gdp_channels() + G_ * Vh_ * K_) * sizeof(float));
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
        bool all_volta = !devs_.empty();
        for (const auto & d : devs_) {
            if (d.cc_major != 7 || d.cc_minor != 0) { all_volta = false; break; }
        }
        const uint64_t volta_ws_extra =
            (all_volta && devs_.size() == 1 && devs_[0].budget >= (20ull << 30)) ? (256ull << 20) : 0;
#else
        const uint64_t volta_ws_extra = 0;
#endif
#if defined(MAYA_USE_SYCL)
        const uint64_t ws_margin_0 = (E_ >= 2048 ? (768ull << 20) : (256ull << 20)) + vw_max_bytes;
#elif defined(MAYA_USE_HIP)
        const uint64_t ws_margin_0 = (256ull << 20) + vw_max_bytes + volta_ws_extra;
#else
        const uint64_t ws_margin_0 = ((devs_[0].free_bytes > (10ull << 30)) ? (384ull << 20) : (256ull << 20)) +
                                     vw_max_bytes + volta_ws_extra;
#endif
        const uint64_t ws_margin_n = (192ull << 20) + vw_max_bytes;
        const uint64_t helper_ws_margin = (256ull << 20);
        uint64_t gpu0_fixed = global_bytes + ws_margin_0 + (mtp_ ? mtp_mand_bytes + kv_state_bytes : 0);
        uint64_t total_mand_est = 0;
        uint64_t total_full_est = mtp_ ? mtp_exp_bytes : 0;
        for (uint32_t il = 0; il < n_layer_; ++il) {
            total_mand_est += layer_mand_cost[il];
            total_full_est += layer_cost[il];
        }
        const int host_embd_env = env_flag("MAYA_NC_HOST_EMBD");
        const bool can_host_embd = (devs_.size() == 1 && m.token_embd != nullptr);
        const bool auto_host_embd = can_host_embd && m.token_embd->nbytes >= (256ull << 20) &&
                                    (gpu0_fixed + total_mand_est > devs_[0].budget
#if defined(MAYA_USE_SYCL)
                                     || gpu0_fixed + total_mand_est + (1536ull << 20) > devs_[0].budget
#elif defined(MAYA_USE_HIP)
                                     || (!devs_[0].integrated && gpu0_fixed + total_full_est > devs_[0].budget)
#endif
                                     );
        if (can_host_embd &&
            (host_embd_env == 1 ||
             (host_embd_env != 0 && auto_host_embd) ||
             (gpu0_fixed + total_mand_est > devs_[0].budget))) {
            token_embd_on_host_ = true;
            if (gpu0_fixed >= m.token_embd->nbytes) { gpu0_fixed -= m.token_embd->nbytes; }
        }
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
        // On 1x discrete CUDA offload, keep token_embd in pinned mapped host memory so token_embd_.d stays a
        // valid device pointer (preserving CUDA Graph capture for trunk + MTP) while freeing ~1.5 GiB VRAM for
        // ~470 more hot VRAM experts. Opt out via MAYA_NC_HOST_EMBD=0.
        if (can_host_embd && !devs_[0].integrated && !token_embd_on_host_ &&
            host_embd_env != 0 &&
            m.token_embd->nbytes >= (256ull << 20) &&
            (gpu0_fixed + total_full_est > devs_[0].budget) &&
            (opt.ram_gb <= 0.0 || (uint64_t) (opt.ram_gb * (double) (1ull << 30)) >= m.token_embd->nbytes * 2ull)) {
            cudaSetDevice(devs_[0].runtime);
            uint8_t * h_emb = nullptr;
            if (cudaHostAlloc(&h_emb, (size_t) m.token_embd->nbytes,
                              cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) {
                void * d_emb = nullptr;
                if (cudaHostGetDevicePointer(&d_emb, h_emb, 0) == cudaSuccess && d_emb != nullptr) {
                    std::memcpy(h_emb, m.token_embd->data, (size_t) m.token_embd->nbytes);
                    host_pinned_allocs_.push_back(h_emb);
                    ram_bytes_ += m.token_embd->nbytes;
                    token_embd_mapped_d_ = reinterpret_cast<uint8_t *>(d_emb);
                    if (gpu0_fixed >= m.token_embd->nbytes) { gpu0_fixed -= m.token_embd->nbytes; }
                } else {
                    cudaGetLastError();
                    cudaFreeHost(h_emb);
                }
            } else {
                cudaGetLastError();
            }
        }
#endif

        const int exp_vram_pct = env_pct("MAYA_NC_GPU_EXPERTS_VRAM");
        const int exp_ram_pct  = env_pct("MAYA_NC_GPU_EXPERTS_RAM");
        const size_t qkv_sz = (size_t) std::max<int64_t>({hp.gdp_channels(), H_ * D_, H_ * Vd_, 2 * E_, 1});
        const size_t buf_sz = (size_t) std::max<int64_t>({(int64_t) Fdense_, Fx_, (int64_t) k_ * L_, 1});
        const size_t q8_max_in = (size_t) std::max<int64_t>({2 * E_, H_ * Vd_, (int64_t) Fdense_, Fx_, L_,
                                                            (int64_t) std::max<uint32_t>(1, k_) * Fx_, 128});
        const size_t x16_max_in = (size_t) std::max<int64_t>({2 * E_, H_ * Vd_, (int64_t) Fdense_, Fx_, L_, 128});
        int pre_hip_batch_max = kBatchMax;
#if defined(MAYA_USE_HIP)
        const uint64_t pre_per_tok_f =
            (uint64_t) (S_ * E_ + 7 * E_ + (int64_t) qkv_sz + hp.gdp_channels() + (int64_t) buf_sz +
                        3 * GdpV_ + std::max<int64_t>(G_, 1) + G_ * R_ + E_ + Ih_ * Id_ + 2 * Id_ + Ih_ +
                        D_ + Vd_ + H_ * Vd_ + 3 * L_ + E_ + (int64_t) n_exp_ +
                        (int64_t) std::max<uint32_t>(1, k_) * Fx_ + (int64_t) std::max<uint32_t>(1, k_) * 3 +
                        (int64_t) (q8_max_in / 4u) + (int64_t) (q8_max_in / 32u) +
                        (int64_t) (L_ / 4u) + (int64_t) (L_ / 32u) +
                        (int64_t) ((x16_max_in + 1u) / 2u) + 2);
        const uint64_t pre_per_tok_b = pre_per_tok_f * sizeof(float);
        if (devs_.size() == 1 && !devs_[0].integrated && !use_vram_stage_) {
            const uint64_t headroom =
                devs_[0].budget > gpu0_fixed + total_mand_est ? (devs_[0].budget - gpu0_fixed - total_mand_est) : 0;
            const bool discrete_offload = (gpu0_fixed + total_full_est > devs_[0].budget);
            const int max_cap = discrete_offload ? 2048 : 512;
            const int target_cap = discrete_offload
                                       ? max_cap
                                       : std::min<int>(512, std::max<int>(kBatchMax, (int) opt.n_ubatch));
            if (const char * bm_env = std::getenv("MAYA_NC_BATCH_MAX")) {
                const int bm = std::atoi(bm_env);
                if (bm >= kBatchMax && bm <= 2048) { pre_hip_batch_max = bm; }
            } else if (headroom >= (2ull << 30)) {
                while (pre_hip_batch_max * 2 <= target_cap) {
                    const int next_b = pre_hip_batch_max * 2;
                    const uint64_t extra_b = (uint64_t) (next_b - kBatchMax) * pre_per_tok_b + (32ull << 20);
                    if (extra_b <= headroom / 8u) {
                        pre_hip_batch_max = next_b;
                    } else {
                        break;
                    }
                }
            }
            if (pre_hip_batch_max > kBatchMax) {
                const uint64_t extra_b = (uint64_t) (pre_hip_batch_max - kBatchMax) * pre_per_tok_b + (32ull << 20);
                if (gpu0_fixed + total_mand_est + extra_b <= devs_[0].budget) {
                    gpu0_fixed += extra_b;
                } else {
                    pre_hip_batch_max = kBatchMax;
                }
            }
        }
#endif
        const int tp_env = env_flag("MAYA_NC_TP");

        // Mixed-GPU planning (discrete lead GPU(s) + unified-memory APU expert helper)
        mixed_plan_result mplan;
        if (devs_.size() > 1) {
            std::vector<mixed_device_desc> md_devs(devs_.size());
            for (size_t i = 0; i < devs_.size(); ++i) {
                md_devs[i].runtime_id       = devs_[i].runtime;
                md_devs[i].integrated       = devs_[i].integrated;
                md_devs[i].bw_score         = dev_bw[i];
                md_devs[i].free_bytes       = devs_[i].free_bytes;
                md_devs[i].total_bytes      = devs_[i].total_bytes;
                md_devs[i].effective_budget = devs_[i].budget;
                md_devs[i].name             = devs_[i].name;
            }
            mixed_model_costs mc;
            mc.n_layer          = n_layer_;
            mc.n_exp            = n_exp_;
            mc.global_bytes     = global_bytes;
            mc.ws_margin_0      = ws_margin_0;
            mc.ws_margin_n      = ws_margin_n;
            mc.helper_ws_margin = helper_ws_margin;
            mc.mtp              = mtp_;
            mc.mtp_mand_bytes   = mtp_mand_bytes;
            mc.mtp_exp_bytes    = mtp_exp_bytes;
            mc.mtp_kv_bytes     = kv_state_bytes;
            if (mtp_ && m.layers[n_layer_].ffn == ffn_kind::moe && n_exp_ > 0) {
                mc.mtp_pair_bytes = mtp_exp_bytes / (uint64_t) n_exp_;
            }
            mc.layer_mand_cost = layer_mand_cost;
            mc.layer_exp_bytes = layer_exp_bytes;
            mc.layer_pair_bytes.assign(n_layer_, 0);
            for (uint32_t il = 0; il < n_layer_; ++il) {
                if (m.layers[il].ffn == ffn_kind::moe && n_exp_ > 0) {
                    mc.layer_pair_bytes[il] = layer_exp_bytes[il] / (uint64_t) n_exp_;
                }
            }
            mixed_plan_options mopt;
            parse_helper_env(mopt.policy, mopt.explicit_helper_runtime);
            if (tp_env == 1 && mopt.policy == helper_policy::auto_mode) {
                mopt.policy = helper_policy::off;
            }
            mopt.explicit_layer_split = !opt.layer_counts.empty();
            mopt.lead_exp_pct         = env_pct("MAYA_NC_HELPER_EXPERTS_LEAD");
            mopt.expert_cache_mib     = opt.expert_cache_mib;

            // Pre-reserve dynamic batch_max_ workspace headroom for HIP mixed-GPU prefill (up to 512)
            // BEFORE plan_mixed_devices fills spare Lead VRAM with hot experts.
            int mixed_bm = kBatchMax;
#if defined(MAYA_USE_HIP)
            {
                const size_t qkv_m = (size_t) std::max<int64_t>({hp.gdp_channels(), H_ * D_, H_ * Vd_, 2 * E_, 1});
                const size_t buf_m = (size_t) std::max<int64_t>({(int64_t) Fdense_, Fx_, (int64_t) k_ * L_, 1});
                const size_t q8_m  = (size_t) std::max<int64_t>({2 * E_, H_ * Vd_, (int64_t) Fdense_, Fx_, L_,
                                                                 (int64_t) std::max<uint32_t>(1, k_) * Fx_, 128});
                const uint64_t per_tok_f =
                    (uint64_t) (S_ * E_ + 7 * E_ + (int64_t) qkv_m + hp.gdp_channels() + (int64_t) buf_m +
                                3 * GdpV_ + std::max<int64_t>(G_, 1) + G_ * R_ + E_ + Ih_ * Id_ + 2 * Id_ + Ih_ +
                                D_ + Vd_ + H_ * Vd_ + 4 * L_ + E_ + (int64_t) n_exp_ +
                                (int64_t) std::max<uint32_t>(1, k_) * Fx_ + (int64_t) std::max<uint32_t>(1, k_) * 5 +
                                (int64_t) (q8_m / 4u) + (int64_t) (q8_m / 32u) +
                                (int64_t) ((q8_m + 1u) / 2u) + 2);
                const uint64_t per_tok_b = per_tok_f * sizeof(float);
                const int target_cap = std::min<int>(2048, std::max<int>(kBatchMax, (int) opt.n_ubatch));
                auto try_plan_bm = [&](int cand_bm) -> bool {
                    mixed_model_costs mc_try = mc;
                    const uint64_t extra_ws = (uint64_t) (cand_bm - kBatchMax) * per_tok_b + (32ull << 20);
                    mc_try.ws_margin_0      += extra_ws;
                    mc_try.ws_margin_n      += extra_ws;
                    mc_try.helper_ws_margin += extra_ws;
                    mixed_plan_result p = plan_mixed_devices(md_devs, mc_try, mopt);
                    if (!p.active || p.hybrid_tail_on_helper) { return false; }
                    uint64_t mand_sum = mc_try.global_bytes + mc_try.ws_margin_0 + mc_try.mtp_mand_bytes + mc_try.mtp_kv_bytes;
                    for (uint32_t il = 0; il < n_layer_; ++il) {
                        if (p.layer_lead_slot[il] == 0) { mand_sum += mc_try.layer_mand_cost[il]; }
                    }
                    const uint64_t lead0_bud = md_devs[(size_t) p.lead_indices[0]].effective_budget;
                    return lead0_bud >= mand_sum + (1ull << 30);
                };
                if (const char * bm_env = std::getenv("MAYA_NC_BATCH_MAX")) {
                    const int bm = std::atoi(bm_env);
                    if (bm >= kBatchMax && bm <= 2048) { mixed_bm = bm; }
                } else {
                    while (mixed_bm * 2 <= target_cap) {
                        if (try_plan_bm(mixed_bm * 2)) {
                            mixed_bm *= 2;
                        } else {
                            break;
                        }
                    }
                }
                if (mixed_bm > kBatchMax) {
                    const uint64_t extra_ws = (uint64_t) (mixed_bm - kBatchMax) * per_tok_b + (32ull << 20);
                    mc.ws_margin_0      += extra_ws;
                    mc.ws_margin_n      += extra_ws;
                    mc.helper_ws_margin += extra_ws;
                }
            }
#endif
            mplan = plan_mixed_devices(md_devs, mc, mopt);
            if (mplan.active) {
                batch_max_ = mixed_bm;
                std::vector<DevCtx> new_devs;
                std::vector<uint64_t> new_bw;
                new_devs.reserve(devs_.size());
                new_bw.reserve(dev_bw.size());
                for (int idx : mplan.lead_indices) {
                    new_devs.push_back(std::move(devs_[(size_t) idx]));
                    new_bw.push_back(dev_bw[(size_t) idx]);
                }
                new_devs.push_back(std::move(devs_[(size_t) mplan.helper_index]));
                new_bw.push_back(dev_bw[(size_t) mplan.helper_index]);
                devs_   = std::move(new_devs);
                dev_bw  = std::move(new_bw);
                name_.clear();
                for (size_t i = 0; i < devs_.size(); ++i) {
                    if (i) { name_ += ", "; }
                    name_ += devs_[i].name + (i + 1 == devs_.size() ? " [helper]" : " [lead]");
                }
                mixed_helper_        = true;
                n_lead_devs_         = (int) mplan.lead_indices.size();
                helper_di_           = (int) devs_.size() - 1;
                mixed_overlap_       = (env_flag("MAYA_NC_OVERLAP") != 0);
                const char * sync_ev = std::getenv("MAYA_NC_HELPER_SYNC");
                mixed_sync_host_     = (sync_ev && std::strcmp(sync_ev, "host") == 0);
                const int zc_env     = env_flag("MAYA_NC_HELPER_ZEROCOPY");
                mixed_zerocopy_      = (zc_env >= 0) ? (zc_env == 1) : devs_[(size_t) helper_di_].integrated;
                const int lzc_env    = env_flag("MAYA_NC_LEAD_ZEROCOPY");
                mixed_lead_zerocopy_ = (lzc_env >= 0) ? (lzc_env == 1) : devs_[(size_t) helper_di_].integrated;
                const int dha_env    = env_flag("MAYA_NC_DECODE_HELPER_ALL");
                mixed_decode_helper_all_ = (dha_env >= 0) ? (dha_env == 1) : devs_[(size_t) helper_di_].integrated;
                // When UMA Helper runs all decode experts in Lead's shadow (T<=8), mid-session expert swapping
                // gives no decode benefit and changes prefill partial-sum grouping between requests; default off
                // for strict cross-request and MTP determinism (still overridable via MAYA_NC_REBALANCE_EVERY).
                if (mixed_decode_helper_all_) { rebalance_every_ = 0; }
                const char * reb_ev  = std::getenv("MAYA_NC_REBALANCE_EVERY");
                if (reb_ev && *reb_ev) {
                    char * end = nullptr;
                    const long rv = std::strtol(reb_ev, &end, 10);
                    if (end == reb_ev + std::strlen(reb_ev) && rv >= 0) {
                        rebalance_every_ = (uint64_t) rv;
                    }
                }
                init_profile_path();
                load_expert_profile();
                init_helper_exchange();
            }
        }
        if (gpu0_fixed > devs_[0].budget) {
            throw error("cuda backend: GPU 0 does not have enough free VRAM for globals/MTP/workspaces");
        }
        std::vector<uint64_t> avail(devs_.size(), 0);
        uint64_t total_avail = 0;
        for (size_t d = 0; d < devs_.size(); ++d) {
            const uint64_t fixed = (d == 0) ? gpu0_fixed
                                            : ((mixed_helper_ && (int) d == helper_di_) ? helper_ws_margin : ws_margin_n);
            avail[d] = devs_[d].budget > fixed ? devs_[d].budget - fixed : 0;
            total_avail += avail[d];
        }

        const bool force_offload = (opt.expert_cache_mib >= 0 || exp_vram_pct >= 0);

        const int N_dev = (int) devs_.size();
        bool tp_homog = true;
        for (size_t i = 1; i < devs_.size(); ++i) {
            if (devs_[i].integrated != devs_[0].integrated) { tp_homog = false; break; }
#if defined(MAYA_USE_HIP)
            if (devs_[i].arch != devs_[0].arch) { tp_homog = false; break; }
#endif
        }
        const int64_t g_align = (Vh_ % 32 == 0) ? 1 : (32 / std::max<int64_t>(1, Vh_));
        const int64_t h_align = (Vd_ % 32 == 0) ? 1 : (32 / std::max<int64_t>(1, Vd_));
        const int64_t fx_align = (Fx_ >= 64 * (int64_t) N_dev && (Fx_ % 64) == 0) ? 64 : 32;
        const int64_t fd_align = (Fdense_ >= 64 * (int64_t) N_dev && (Fdense_ % 64) == 0) ? 64 : 32;
        const int64_t v_align  = (hp.n_vocab >= 256 * (uint32_t) N_dev && (hp.n_vocab % 256) == 0)
                                     ? 256
                                     : ((hp.n_vocab >= 32 * (uint32_t) N_dev && (hp.n_vocab % 32) == 0) ? 32 : 1);
        const bool tp_dims_ok = (!mixed_helper_ && tp_homog && N_dev > 1 && N_dev <= kMaxTpDevs &&
                                 opt.layer_counts.empty() && !force_offload &&
                                 g_align > 0 && (G_ % g_align) == 0 && (G_ / g_align) >= N_dev &&
                                 h_align > 0 && (H_ % h_align) == 0 && (H_ / h_align) >= N_dev &&
                                 (Fx_ == 0 || ((Fx_ % fx_align) == 0 && (Fx_ / fx_align) >= N_dev)) &&
                                 (Fdense_ == 0 || ((Fdense_ % fd_align) == 0 && (Fdense_ / fd_align) >= N_dev)) &&
                                 (hp.n_vocab % (uint32_t) v_align) == 0 && (hp.n_vocab / (uint32_t) v_align) >= (uint32_t) N_dev);
        if (tp_env != 0 && tp_dims_ok) {
            uint64_t tp_s_gdp = 0, tp_s_sparse = 0, tp_s_dense = 0, tp_s_exp = 0, tp_s_vocab = 0;
            uint64_t tp_replicated_bytes = 0;
            uint32_t trunk_gdp = 0, trunk_sparse = 0;
            auto account_layer = [&](const layer_tensors & lt, bool is_mtp_l) {
                auto add_r = [&](const gguf_tensor * p) { if (p) tp_replicated_bytes += p->nbytes; };
                auto add_to = [](uint64_t & dst, const gguf_tensor * p) { if (p) dst += p->nbytes; };
                if (is_mtp_l) {
                    add_r(lt.nextn_enorm); add_r(lt.nextn_hnorm); add_r(lt.nextn_eh_proj); add_r(lt.nextn_norm);
                }
                add_r(lt.attn_norm); add_r(lt.hc_attn_read); add_r(lt.hc_attn_write); add_r(lt.hc_attn_mix);
                if (lt.mixer == mixer_kind::gdp) {
                    if (!is_mtp_l) { ++trunk_gdp; }
                    add_to(tp_s_gdp, lt.wq); add_to(tp_s_gdp, lt.wo);
                    add_to(tp_s_gdp, lt.wk); add_to(tp_s_gdp, lt.wv); add_to(tp_s_gdp, lt.wgate);
                    add_to(tp_s_gdp, lt.ssm_alpha); add_to(tp_s_gdp, lt.ssm_beta);
                    add_to(tp_s_gdp, lt.ssm_conv1d); add_to(tp_s_gdp, lt.ssm_a); add_to(tp_s_gdp, lt.ssm_dt);
                    add_to(tp_s_gdp, lt.ssm_norm);
                } else {
                    if (!is_mtp_l) { ++trunk_sparse; }
                    add_to(tp_s_sparse, lt.wq); add_to(tp_s_sparse, lt.wo);
                    add_r(lt.wk); add_r(lt.wv);
                    add_r(lt.idx_q_b); add_r(lt.idx_k); add_r(lt.idx_proj);
                    add_r(lt.idx_q_norm_w); add_r(lt.idx_q_norm_b); add_r(lt.idx_k_norm_w); add_r(lt.idx_k_norm_b);
                }
                if (lt.ffn != ffn_kind::none) {
                    add_r(lt.ffn_norm); add_r(lt.hc_ffn_read); add_r(lt.hc_ffn_write); add_r(lt.hc_ffn_mix);
                    if (lt.ffn == ffn_kind::dense) {
                        add_to(tp_s_dense, lt.ffn_up); add_to(tp_s_dense, lt.ffn_down);
                    } else {
                        add_r(lt.hc_moe_read); add_r(lt.ffn_pre_exp_norm); add_r(lt.ffn_exp_probs_b); add_r(lt.ffn_routed_norm);
                        add_r(lt.ffn_gate_inp); add_r(lt.ffn_latent_down); add_r(lt.ffn_latent_up);
                        add_to(tp_s_exp, lt.ffn_up_shexp); add_to(tp_s_exp, lt.ffn_down_shexp);
                        add_to(tp_s_exp, lt.ffn_up_exps); add_to(tp_s_exp, lt.ffn_down_exps);
                    }
                }
            };
            for (uint32_t il = 0; il < n_layer_; ++il) { account_layer(m.layers[il], false); }
            if (mtp_) { account_layer(m.layers[n_layer_], true); }
            const bool mtp_out_shared = (!mtp_ || !m.mtp_output || m.mtp_output == m.output);
            tp_s_vocab += m.output->nbytes;
            if (mtp_ && !mtp_out_shared && m.mtp_output) { tp_s_vocab += m.mtp_output->nbytes; }

            // Start from measured-bandwidth-proportional weights, then clamp iteratively against per-device VRAM budgets
            std::vector<double> tp_w((size_t) N_dev, 1.0);
            for (int d = 0; d < N_dev; ++d) { tp_w[(size_t) d] = (double) std::max<uint64_t>(1, dev_bw[(size_t) d]); }
            std::vector<uint64_t> fixed_d((size_t) N_dev, 0);
            const uint64_t sparse_kv_tot = (uint64_t) (trunk_sparse + (mtp_ ? 1u : 0u)) * kv_state_bytes;
            for (int d = 0; d < N_dev; ++d) {
                const uint64_t ws_base = (d == 0) ? (128ull << 20) : (96ull << 20);
                const uint64_t g0_x = (d == 0) ? (m.token_embd->nbytes + (32ull << 20) +
                                                  (mtp_ && m.mtp_token_embd && m.mtp_token_embd != m.token_embd
                                                       ? m.mtp_token_embd->nbytes : 0ull))
                                               : 0ull;
                fixed_d[(size_t) d] = tp_replicated_bytes + sparse_kv_tot + ws_base + g0_x;
            }
            bool tp_fits = false;
            std::vector<int64_t> g0v, gnv, h0v, hnv, fx0v, fxnv, fd0v, fdnv, v0v, vnv;
            for (int iter = 0; iter < 12; ++iter) {
                if (!split_aligned(G_, g_align, tp_w, g0v, gnv) ||
                    !split_aligned(H_, h_align, tp_w, h0v, hnv) ||
                    !split_aligned(Fx_, fx_align, tp_w, fx0v, fxnv) ||
                    !split_aligned(Fdense_, fd_align, tp_w, fd0v, fdnv) ||
                    !split_aligned((int64_t) hp.n_vocab, v_align, tp_w, v0v, vnv)) {
                    break;
                }
                tp_fits = true;
                bool adjusted = false;
                for (int d = 0; d < N_dev; ++d) {
                    const double s_g  = G_ > 0 ? ((double) gnv[(size_t) d] / (double) G_) : 0.0;
                    const double s_h  = H_ > 0 ? ((double) hnv[(size_t) d] / (double) H_) : 0.0;
                    const double s_fx = Fx_ > 0 ? ((double) fxnv[(size_t) d] / (double) Fx_) : 0.0;
                    const double s_fd = Fdense_ > 0 ? ((double) fdnv[(size_t) d] / (double) Fdense_) : 0.0;
                    const double s_v  = (double) vnv[(size_t) d] / (double) hp.n_vocab;
                    const uint64_t sharded_d = (uint64_t) ((double) tp_s_gdp * s_g + (double) tp_s_sparse * s_h +
                                                           (double) tp_s_dense * s_fd + (double) tp_s_exp * s_fx +
                                                           (double) tp_s_vocab * s_v);
                    const uint64_t gdp_st_d = (uint64_t) trunk_gdp * (uint64_t) ((double) gdp_state_bytes * s_g);
                    const uint64_t vw_d     = (uint64_t) ((double) vw_max_bytes * s_g);
                    const uint64_t need_d   = sharded_d + gdp_st_d + vw_d + fixed_d[(size_t) d];
                    if (need_d > devs_[(size_t) d].budget) {
                        tp_fits = false;
                        if (devs_[(size_t) d].budget > fixed_d[(size_t) d] + (64ull << 20)) {
                            const double cap = (double) (devs_[(size_t) d].budget - fixed_d[(size_t) d] - (64ull << 20));
                            const double cur = (double) (sharded_d + gdp_st_d + vw_d);
                            tp_w[(size_t) d] *= std::max(0.15, (cap / std::max(1.0, cur)) * 0.98);
                            adjusted = true;
                        }
                    }
                }
                if (tp_fits || !adjusted) { break; }
            }
            if (tp_fits) {
                tp_ = true;
                tp_n_ = N_dev;
                tp_w_ = tp_w;
                for (int d = 0; d < N_dev; ++d) {
                    TpShard & sh = devs_[(size_t) d].sh;
                    sh.g0 = g0v[(size_t) d]; sh.g_n = gnv[(size_t) d];
                    sh.gdp_d0 = sh.g0 * K_; sh.gdp_d = sh.g_n * K_;
                    sh.gdp_v0 = sh.g0 * Vh_; sh.gdp_v = sh.g_n * Vh_;
                    sh.h0 = h0v[(size_t) d]; sh.h_n = hnv[(size_t) d];
                    sh.fx0 = fx0v[(size_t) d]; sh.fx_n = fxnv[(size_t) d];
                    sh.fd0 = fd0v[(size_t) d]; sh.fd_n = fdnv[(size_t) d];
                    sh.v0 = v0v[(size_t) d]; sh.v_n = vnv[(size_t) d];
                }
            }
        }
        if (!tp_ && uma_direct_env != 0) {
            register_uma_direct_files(uma_direct_env == 1);
        }

        uint64_t moe_layers = 0;
        uint64_t uploaded_vram = 0;
        uint64_t total_model_bytes = 0;
        uint64_t ram_bytes_pinned = 0;
        uint64_t ssd_bytes_total = 0;
        uint64_t exp_vram_cnt = 0, exp_helper_cnt = 0, exp_ram_cnt = 0, exp_ssd_cnt = 0;
        bool     any_ssd = false;
#if defined(MAYA_USE_HIP)
        int      want_sdma_slots = 0;
#endif
        const uint32_t total_layers_all = n_layer_ + (mtp_ ? 1u : 0u);
        if (const char * p = std::getenv("MAYA_NC_EXPERT_PROFILE")) {
            hot_order_ = tiers::load_expert_hot_order(p, total_layers_all, n_exp_);
        }
        if (const char * po = std::getenv("MAYA_NC_EXPERT_PROFILE_OUT")) {
            if (*po) { profile_out_path_ = po; }
        }
        exp_counts_.assign((size_t) total_layers_all * (size_t) n_exp_, 0);
        if (!tp_) {
            const bool want_dio = (env_flag("MAYA_NC_DIRECT_IO") != 0);
            m_files_.resize(m.file().n_parts());
            for (size_t p = 0; p < m.file().n_parts(); ++p) {
                m_files_[p] = std::make_unique<tiers::DirectFile>();
                if (m_files_[p]->open(m.file().part_path(p), m.file().part_size(p), want_dio) &&
                    m_files_[p]->is_direct()) {
                    direct_io_ok_ = true;
                }
            }
            if (m.mtp_file() != nullptr && mtp_) {
                mtp_files_.resize(m.mtp_file()->n_parts());
                for (size_t p = 0; p < m.mtp_file()->n_parts(); ++p) {
                    mtp_files_[p] = std::make_unique<tiers::DirectFile>();
                    if (mtp_files_[p]->open(m.mtp_file()->part_path(p), m.mtp_file()->part_size(p), want_dio) &&
                        mtp_files_[p]->is_direct()) {
                        direct_io_ok_ = true;
                    }
                }
            }
        }

        auto upload_raw_dev = [&](const gguf_tensor & t, int di, uint64_t & up) -> uint8_t * {
            cudaSetDevice(devs_[(size_t) di].runtime);
            uint8_t * p = nullptr;
            NCCK(cudaMalloc(&p, t.nbytes ? t.nbytes : 1));
            if (t.nbytes) { NCCK(cudaMemcpy(p, t.data, t.nbytes, cudaMemcpyHostToDevice)); }
            allocs_.emplace_back(di, p);
            up += t.nbytes;
            return p;
        };
        auto upload_float_dev = [&](const gguf_tensor & t, int di, uint64_t & up) -> float * {
            if (t.type == T_F32) { return reinterpret_cast<float *>(upload_raw_dev(t, di, up)); }
            const std::vector<float> v = tensor_f32(t);
            cudaSetDevice(devs_[(size_t) di].runtime);
            float * p = nullptr;
            NCCK(cudaMalloc(&p, v.size() * sizeof(float)));
            NCCK(cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
            allocs_.emplace_back(di, reinterpret_cast<uint8_t *>(p));
            up += v.size() * sizeof(float);
            return p;
        };
        auto upload_diag_dev = [&](const gguf_tensor & t, int di, uint64_t & up) -> float * {
            const std::vector<float> mix = tensor_f32(t);
            std::vector<float> d((size_t) S_, 1.0f);
            if ((int64_t) mix.size() == S_ * S_) {
                for (int64_t s = 0; s < S_; ++s) { d[(size_t) s] = mix[(size_t) (s * S_ + s)]; }
            }
            cudaSetDevice(devs_[(size_t) di].runtime);
            float * p = nullptr;
            NCCK(cudaMalloc(&p, d.size() * sizeof(float)));
            NCCK(cudaMemcpy(p, d.data(), d.size() * sizeof(float), cudaMemcpyHostToDevice));
            allocs_.emplace_back(di, reinterpret_cast<uint8_t *>(p));
            up += d.size() * sizeof(float);
            return p;
        };
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
        // Repack Q8_0 rows into 16B-aligned [int8 q[n_out, n_in], fp16 d[n_out, n_in/32]] for 100%-BW streaming int4 loads
        std::vector<uint8_t> q8_pack_tmp;
        auto upload_q8_packed = [&](const uint8_t * src_base, size_t src_row_stride, int64_t n_in, int64_t n_out,
                                    int di, uint64_t & up, int n_blocks = 1, int64_t block_rows = 0,
                                    size_t block_stride = 0) -> DevMat {
            DevMat dm;
            dm.type = T_Q8_0;
            dm.n_in = n_in;
            dm.n_out = n_out;
            dm.rb = row_bytes(T_Q8_0, n_in);
            dm.expert_stride = dm.rb * (uint64_t) n_out;
            const int64_t nb = n_in >> 5;
            const size_t  q_bytes = (size_t) n_out * (size_t) n_in;
            const size_t  d_off   = (q_bytes + 15u) & ~15u;
            const size_t  d_bytes = (size_t) n_out * (size_t) nb * 2u;
            const size_t  tot     = d_off + d_bytes;
            if (q8_pack_tmp.size() < tot) { q8_pack_tmp.resize(tot); }
            uint8_t * dst_q = q8_pack_tmp.data();
            uint8_t * dst_d = q8_pack_tmp.data() + d_off;
            const int64_t rows_per_blk = (n_blocks > 1) ? (n_out / n_blocks) : n_out;
            for (int blk = 0; blk < n_blocks; ++blk) {
                const uint8_t * bsrc = src_base + (size_t) blk * block_stride;
                for (int64_t r = 0; r < rows_per_blk; ++r) {
                    const int64_t   gr = (int64_t) blk * rows_per_blk + r;
                    const uint8_t * sr = bsrc + (size_t) r * src_row_stride;
                    uint8_t *       rq = dst_q + (size_t) gr * (size_t) n_in;
                    uint8_t *       rd = dst_d + (size_t) gr * (size_t) nb * 2u;
                    for (int64_t b = 0; b < nb; ++b) {
                        const uint8_t * sb = sr + (size_t) b * 34u;
                        rd[(size_t) b * 2u]      = sb[0];
                        rd[(size_t) b * 2u + 1u] = sb[1];
                        std::memcpy(rq + (size_t) b * 32u, sb + 2, 32u);
                    }
                }
            }
            (void) block_rows;
            cudaSetDevice(devs_[(size_t) di].runtime);
            uint8_t * p = nullptr;
            NCCK(cudaMalloc(&p, tot ? tot : 1));
            if (tot) { NCCK(cudaMemcpy(p, q8_pack_tmp.data(), tot, cudaMemcpyHostToDevice)); }
            allocs_.emplace_back(di, p);
            up += tot;
            dm.d    = p;
            dm.q8_q = reinterpret_cast<const int4 *>(p);
            dm.q8_d = reinterpret_cast<const __half *>(p + d_off);
            return dm;
        };
#endif
        auto upload_mat_dev = [&](const gguf_tensor * tp, int di, uint64_t & up, bool allow_pack = true) -> DevMat {
            DevMat dm;
            if (!tp) { return dm; }
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
            if (allow_pack && tp->type == T_Q8_0 && (tp->ne[0] % 32) == 0) {
                return upload_q8_packed(tp->data, (size_t) row_bytes(T_Q8_0, tp->ne[0]), tp->ne[0], tp->ne[1], di, up);
            }
#else
            (void) allow_pack;
#endif
            dm.d = upload_raw_dev(*tp, di, up);
            dm.type = tp->type;
            dm.n_in = tp->ne[0];
            dm.n_out = tp->ne[1];
            dm.rb = row_bytes(tp->type, tp->ne[0]);
            dm.expert_stride = dm.rb * (uint64_t) tp->ne[1];
            return dm;
        };
        auto upload_row_slice = [&](const gguf_tensor * tp, int di, int64_t row0, int64_t n_rows,
                                    uint64_t & up) -> DevMat {
            DevMat dm;
            if (!tp) { return dm; }
            const uint64_t rb = row_bytes(tp->type, tp->ne[0]);
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
            if (tp->type == T_Q8_0 && (tp->ne[0] % 32) == 0) {
                return upload_q8_packed(tp->data + (size_t) row0 * rb, (size_t) rb, tp->ne[0], n_rows, di, up);
            }
#endif
            const size_t   nb = (size_t) n_rows * rb;
            cudaSetDevice(devs_[(size_t) di].runtime);
            uint8_t * p = nullptr;
            NCCK(cudaMalloc(&p, nb ? nb : 1));
            if (nb) { NCCK(cudaMemcpy(p, tp->data + (size_t) row0 * rb, nb, cudaMemcpyHostToDevice)); }
            allocs_.emplace_back(di, p);
            up += nb;
            dm.d = p;
            dm.type = tp->type;
            dm.n_in = tp->ne[0];
            dm.n_out = n_rows;
            dm.rb = rb;
            dm.expert_stride = nb;
            return dm;
        };
        auto upload_col_slice = [&](const gguf_tensor * tp, int di, int64_t col0, int64_t n_cols,
                                    uint64_t & up) -> DevMat {
            DevMat dm;
            if (!tp) { return dm; }
            const uint64_t rb_full = row_bytes(tp->type, tp->ne[0]);
            const uint64_t rb_loc  = row_bytes(tp->type, n_cols);
            const size_t   off_b   = (size_t) row_bytes(tp->type, col0);
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
            if (tp->type == T_Q8_0 && (n_cols % 32) == 0) {
                return upload_q8_packed(tp->data + off_b, (size_t) rb_full, n_cols, tp->ne[1], di, up);
            }
#endif
            const size_t   nb      = (size_t) tp->ne[1] * rb_loc;
            cudaSetDevice(devs_[(size_t) di].runtime);
            uint8_t * p = nullptr;
            NCCK(cudaMalloc(&p, nb ? nb : 1));
            if (nb) {
                NCCK(cudaMemcpy2D(p, rb_loc, tp->data + off_b, rb_full, rb_loc, (size_t) tp->ne[1],
                                cudaMemcpyHostToDevice));
            }
            allocs_.emplace_back(di, p);
            up += nb;
            dm.d = p;
            dm.type = tp->type;
            dm.n_in = n_cols;
            dm.n_out = tp->ne[1];
            dm.rb = rb_loc;
            dm.expert_stride = nb;
            return dm;
        };
        auto upload_multi_row_slice = [&](const gguf_tensor * tp, int di, int n_blocks, int64_t block_rows,
                                          int64_t slice_row0, int64_t slice_rows, uint64_t & up) -> DevMat {
            DevMat dm;
            if (!tp) { return dm; }
            const uint64_t rb = row_bytes(tp->type, tp->ne[0]);
            const int64_t  n_out_tot = (int64_t) n_blocks * slice_rows;
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
            if (tp->type == T_Q8_0 && (tp->ne[0] % 32) == 0) {
                return upload_q8_packed(tp->data + (size_t) slice_row0 * rb, (size_t) rb, tp->ne[0], n_out_tot,
                                        di, up, n_blocks, block_rows, (size_t) block_rows * rb);
            }
#endif
            const size_t   nb = (size_t) n_out_tot * rb;
            cudaSetDevice(devs_[(size_t) di].runtime);
            uint8_t * p = nullptr;
            NCCK(cudaMalloc(&p, nb ? nb : 1));
            if (nb) {
                NCCK(cudaMemcpy2D(p, (size_t) slice_rows * rb, tp->data + (size_t) slice_row0 * rb,
                                (size_t) block_rows * rb, (size_t) slice_rows * rb, (size_t) n_blocks,
                                cudaMemcpyHostToDevice));
            }
            allocs_.emplace_back(di, p);
            up += nb;
            dm.d = p;
            dm.type = tp->type;
            dm.n_in = tp->ne[0];
            dm.n_out = n_out_tot;
            dm.rb = rb;
            dm.expert_stride = nb;
            return dm;
        };
        auto upload_vec_slice = [&](const gguf_tensor * tp, int di, int64_t off, int64_t cnt, uint64_t & up) -> float * {
            if (!tp) { return nullptr; }
            const std::vector<float> v = tensor_f32(*tp);
            cudaSetDevice(devs_[(size_t) di].runtime);
            float * p = nullptr;
            const size_t nb = (size_t) cnt * sizeof(float);
            NCCK(cudaMalloc(&p, nb ? nb : 4));
            if (nb) { NCCK(cudaMemcpy(p, v.data() + off, nb, cudaMemcpyHostToDevice)); }
            allocs_.emplace_back(di, reinterpret_cast<uint8_t *>(p));
            up += nb;
            return p;
        };
        auto upload_gdp_conv_slice = [&](const gguf_tensor * tp, int di, uint64_t & up) -> float * {
            if (!tp) { return nullptr; }
            const std::vector<float> full = tensor_f32(*tp);
            const TpShard & sh = devs_[(size_t) di].sh;
            const int64_t ch_loc = 4 * sh.gdp_d + 3 * sh.gdp_v;
            std::vector<float> out((size_t) ch_loc * 4u);
            auto copy_blk = [&](int64_t src_ch, int64_t dst_ch, int64_t n_ch) {
                std::memcpy(out.data() + (size_t) dst_ch * 4u, full.data() + (size_t) src_ch * 4u,
                            (size_t) n_ch * 4u * sizeof(float));
            };
            copy_blk(sh.gdp_d0, 0, sh.gdp_d);
            for (int r = 0; r < 3; ++r) {
                copy_blk(GdpD_ + (int64_t) r * GdpD_ + sh.gdp_d0,
                         sh.gdp_d + (int64_t) r * sh.gdp_d, sh.gdp_d);
            }
            for (int r = 0; r < 3; ++r) {
                copy_blk(4 * GdpD_ + (int64_t) r * GdpV_ + sh.gdp_v0,
                         4 * sh.gdp_d + (int64_t) r * sh.gdp_v, sh.gdp_v);
            }
            cudaSetDevice(devs_[(size_t) di].runtime);
            float * p = nullptr;
            const size_t nb = out.size() * sizeof(float);
            NCCK(cudaMalloc(&p, nb));
            NCCK(cudaMemcpy(p, out.data(), nb, cudaMemcpyHostToDevice));
            allocs_.emplace_back(di, reinterpret_cast<uint8_t *>(p));
            up += nb;
            return p;
        };

        bool any_host_stage = false;
        auto upload_pipeline_layer = [&](const layer_tensors & t, uint32_t il, int di, LayerGpu & l,
                                         std::vector<uint64_t> & vram_rem, uint64_t & ram_rem,
                                         uint32_t vram_quota, uint32_t ram_quota) {
            l.di = di;
            l.layer_idx = il;
            l.mixer = t.mixer;
            l.ffn = t.ffn;
            l.is_mtp = t.is_mtp;
            l.ffn_width = hp.n_ff_exp[il] ? hp.n_ff_exp[il] : hp.n_ff[il];
            if (!t.is_mtp) {
                if (t.mixer == mixer_kind::gdp) { l.gdp_index = (int) gdp_count_++; }
                else { l.sparse_index = (int) sparse_count_++; }
                if (t.ffn == ffn_kind::moe) { ++moe_layers; }
            }
            auto raw_ptr = [&](const gguf_tensor * tp) -> uint8_t * {
                if (!tp) { return nullptr; }
                total_model_bytes += tp->nbytes;
                return raw_view(*tp, di, uploaded_vram);
            };
            auto mat = [&](const gguf_tensor * tp) -> DevMat {
                DevMat dm;
                if (!tp) { return dm; }
                dm.d = raw_ptr(tp);
                dm.type = tp->type;
                dm.n_in = tp->ne[0];
                dm.n_out = tp->ne[1];
                dm.rb = row_bytes(tp->type, tp->ne[0]);
                dm.expert_stride = dm.rb * (uint64_t) tp->ne[1];
                return dm;
            };
            auto mat_meta = [&](const gguf_tensor * tp) -> DevMat {
                DevMat dm;
                if (!tp) { return dm; }
                dm.type = tp->type;
                dm.n_in = tp->ne[0];
                dm.n_out = tp->ne[1];
                dm.rb = row_bytes(tp->type, tp->ne[0]);
                dm.expert_stride = dm.rb * (uint64_t) tp->ne[1];
                return dm;
            };
            auto fptr = [&](const gguf_tensor * tp) -> float * {
                if (!tp) { return nullptr; }
                total_model_bytes += tp->nbytes;
                return float_view(*tp, di, uploaded_vram);
            };
            l.attn_norm = fptr(t.attn_norm);
            if (!t.is_mtp) {
                l.hc_attn_read = fptr(t.hc_attn_read);
                l.hc_attn_write = fptr(t.hc_attn_write);
                l.hc_attn_ret = diag_view(*t.hc_attn_mix, di, uploaded_vram);
            } else {
                l.nextn_enorm = fptr(t.nextn_enorm);
                l.nextn_hnorm = fptr(t.nextn_hnorm);
                l.nextn_eh_proj = mat(t.nextn_eh_proj);
                l.nextn_norm = fptr(t.nextn_norm);
            }
            l.wq = mat(t.wq); l.wk = mat(t.wk); l.wv = mat(t.wv); l.wo = mat(t.wo);
            if (t.mixer == mixer_kind::gdp) {
                l.wgate = mat(t.wgate);
                l.ssm_alpha = mat(t.ssm_alpha);
                l.ssm_beta = mat(t.ssm_beta);
                l.ssm_conv_w = fptr(t.ssm_conv1d);
                l.ssm_a = fptr(t.ssm_a);
                l.ssm_dt = fptr(t.ssm_dt);
                l.ssm_norm = fptr(t.ssm_norm);
            } else {
                l.idx_q_b = mat(t.idx_q_b);
                l.idx_k = mat(t.idx_k);
                l.idx_proj = mat(t.idx_proj);
                l.idx_q_norm_w = fptr(t.idx_q_norm_w);
                l.idx_q_norm_b = fptr(t.idx_q_norm_b);
                l.idx_k_norm_w = fptr(t.idx_k_norm_w);
                l.idx_k_norm_b = fptr(t.idx_k_norm_b);
            }
            if (t.ffn != ffn_kind::none) {
                l.ffn_norm = fptr(t.ffn_norm);
                if (!t.is_mtp) {
                    l.hc_ffn_read = fptr(t.hc_ffn_read);
                    l.hc_ffn_write = fptr(t.hc_ffn_write);
                    l.hc_ffn_ret = diag_view(*t.hc_ffn_mix, di, uploaded_vram);
                }
                if (t.ffn == ffn_kind::dense) {
                    l.ffn_up = mat(t.ffn_up);
                    l.ffn_down = mat(t.ffn_down);
                } else {
                    if (!t.is_mtp) { l.hc_moe_read = fptr(t.hc_moe_read); }
                    l.ffn_pre_exp_norm = fptr(t.ffn_pre_exp_norm);
                    l.router_bias_d = fptr(t.ffn_exp_probs_b);
                    l.ffn_routed_norm = fptr(t.ffn_routed_norm);
                    l.ffn_gate_inp = mat(t.ffn_gate_inp);
                    l.ffn_latent_down = mat(t.ffn_latent_down);
                    l.ffn_latent_up = mat(t.ffn_latent_up);
                    l.ffn_up_shexp = mat(t.ffn_up_shexp);
                    l.ffn_down_shexp = mat(t.ffn_down_shexp);

                    l.ffn_up_exps = mat_meta(t.ffn_up_exps);
                    l.ffn_down_exps = mat_meta(t.ffn_down_exps);
                    l.up_stride = l.ffn_up_exps.expert_stride;
                    l.dn_stride = l.ffn_down_exps.expert_stride;
                    l.h_up_src = t.ffn_up_exps->data;
                    l.h_dn_src = t.ffn_down_exps->data;
                    const uint64_t pair_bytes = l.up_stride + l.dn_stride;
                    total_model_bytes += (uint64_t) n_exp_ * pair_bytes;

                    const bool use_mixed_layer = mixed_helper_ && (di != helper_di_);
                    uint32_t n_vram = 0;
                    uint32_t n_helper = 0;
                    if (use_mixed_layer) {
                        n_vram   = t.is_mtp ? mplan.mtp_lead_exp   : mplan.layer_lead_exp[il];
                        n_helper = t.is_mtp ? mplan.mtp_helper_exp : mplan.layer_helper_exp[il];
                        n_vram   = (uint32_t) std::min<uint64_t>(n_vram, vram_rem[(size_t) di] / pair_bytes);
                        n_helper = (uint32_t) std::min<uint64_t>(n_helper,
                                       std::min<uint64_t>(n_exp_ - n_vram, vram_rem[(size_t) helper_di_] / pair_bytes));
                        vram_rem[(size_t) di]         -= (uint64_t) n_vram * pair_bytes;
                        vram_rem[(size_t) helper_di_] -= (uint64_t) n_helper * pair_bytes;
                    } else {
                        const uint32_t max_vram_fit = (uint32_t) std::min<uint64_t>(n_exp_, vram_rem[(size_t) di] / pair_bytes);
                        n_vram = std::min(max_vram_fit, vram_quota);
                        vram_rem[(size_t) di] -= (uint64_t) n_vram * pair_bytes;
                    }

                    if (n_vram == n_exp_) {
                        l.ffn_up_exps.d = raw_view(*t.ffn_up_exps, di, uploaded_vram);
                        l.ffn_down_exps.d = raw_view(*t.ffn_down_exps, di, uploaded_vram);
                        if (!t.is_mtp) {
                            if (mixed_helper_ && di == helper_di_) { exp_helper_cnt += n_exp_; }
                            else { exp_vram_cnt += n_exp_; }
                        }
                    } else if (use_mixed_layer && n_helper > 0) {
                        // Mixed Lead + Helper expert split (profile-ranked hot experts on Lead, rest on Helper)
                        const size_t prof_idx = t.is_mtp ? (size_t) n_layer_ : (size_t) il;
                        std::vector<uint64_t> init_hits;
                        if (prof_idx < loaded_profile_hits_.size() && loaded_profile_hits_[prof_idx].size() == n_exp_) {
                            init_hits = loaded_profile_hits_[prof_idx];
                        }
                        const std::vector<uint32_t> order = rank_experts_by_hits(n_exp_, init_hits);
                        bool is_identity = true;
                        for (uint32_t j = 0; j < n_exp_; ++j) {
                            if (order[j] != j) { is_identity = false; break; }
                        }

                        l.has_helper   = true;
                        l.n_lead_exp   = n_vram;
                        l.n_helper_exp = n_helper;
                        l.exp_tier.assign(n_exp_, 2);
                        l.exp_loc.assign(n_exp_, 2);
                        l.ssd_slot.assign(n_exp_, -1);
                        l.mixed_exp_hits = init_hits.empty() ? std::vector<uint64_t>(n_exp_, 0) : init_hits;
                        l.exp_score.assign(n_exp_, 0.0f);
                        if (!init_hits.empty()) {
                            uint64_t mx_h = 1;
                            for (uint64_t h : init_hits) { if (h > mx_h) { mx_h = h; } }
                            for (uint32_t e = 0; e < n_exp_; ++e) {
                                l.exp_score[e] = 8.0f * (float) ((double) init_hits[e] / (double) mx_h);
                            }
                        }
                        l.up_ptrs_h.assign(n_exp_, nullptr);
                        l.dn_ptrs_h.assign(n_exp_, nullptr);
                        l.helper_up_ptrs_h.assign(n_exp_, nullptr);
                        l.helper_dn_ptrs_h.assign(n_exp_, nullptr);
                        l.ssd_gen.assign(n_exp_, 0);
                        auto & files_vec = (t.is_mtp && m.mtp_file() != nullptr) ? mtp_files_ : m_files_;
                        l.up_df = t.ffn_up_exps->part < files_vec.size() ? files_vec[t.ffn_up_exps->part].get() : nullptr;
                        l.dn_df = t.ffn_down_exps->part < files_vec.size() ? files_vec[t.ffn_down_exps->part].get() : nullptr;
                        l.up_file_off = t.ffn_up_exps->file_offset;
                        l.dn_file_off = t.ffn_down_exps->file_offset;

                        // 1) Upload top n_vram hot experts to Lead VRAM
                        cudaSetDevice(devs_[(size_t) di].runtime);
                        if (n_vram > 0) {
                            const size_t ub = (size_t) n_vram * l.up_stride;
                            const size_t db = (size_t) n_vram * l.dn_stride;
                            uint8_t * up_vram_d = nullptr;
                            uint8_t * dn_vram_d = nullptr;
                            NCCK(cudaMalloc(&up_vram_d, ub));
                            NCCK(cudaMalloc(&dn_vram_d, db));
                            if (is_identity) {
                                NCCK(cudaMemcpy(up_vram_d, l.h_up_src, ub, cudaMemcpyHostToDevice));
                                NCCK(cudaMemcpy(dn_vram_d, l.h_dn_src, db, cudaMemcpyHostToDevice));
                            } else {
                                for (uint32_t j = 0; j < n_vram; ++j) {
                                    const uint32_t e = order[j];
                                    NCCK(cudaMemcpy(up_vram_d + (size_t) j * l.up_stride,
                                                    l.h_up_src + (size_t) e * l.up_stride, l.up_stride,
                                                    cudaMemcpyHostToDevice));
                                    NCCK(cudaMemcpy(dn_vram_d + (size_t) j * l.dn_stride,
                                                    l.h_dn_src + (size_t) e * l.dn_stride, l.dn_stride,
                                                    cudaMemcpyHostToDevice));
                                }
                            }
                            allocs_.emplace_back(di, up_vram_d);
                            allocs_.emplace_back(di, dn_vram_d);
                            uploaded_vram += ub + db;
                            for (uint32_t j = 0; j < n_vram; ++j) {
                                const uint32_t e = order[j];
                                l.exp_tier[e]  = 0;
                                l.exp_loc[e]   = 0;
                                l.up_ptrs_h[e] = up_vram_d + (size_t) j * l.up_stride;
                                l.dn_ptrs_h[e] = dn_vram_d + (size_t) j * l.dn_stride;
                            }
                            if (!t.is_mtp) { exp_vram_cnt += n_vram; }
                        }
                        // 2) Upload (or UMA direct-read) next n_helper experts on Helper unified-memory GPU
                        cudaSetDevice(devs_[(size_t) helper_di_].runtime);
                        {
                            uint8_t * h_up_dir = devs_[(size_t) helper_di_].uma_direct
                                                     ? lookup_direct_ptr(t.ffn_up_exps->data, t.ffn_up_exps->nbytes)
                                                     : nullptr;
                            uint8_t * h_dn_dir = devs_[(size_t) helper_di_].uma_direct
                                                     ? lookup_direct_ptr(t.ffn_down_exps->data, t.ffn_down_exps->nbytes)
                                                     : nullptr;
                            const size_t ub = (size_t) n_helper * l.up_stride;
                            const size_t db = (size_t) n_helper * l.dn_stride;
                            if (h_up_dir && h_dn_dir) {
                                l.helper_up_direct = h_up_dir;
                                l.helper_dn_direct = h_dn_dir;
                                for (uint32_t j = 0; j < n_helper; ++j) {
                                    const uint32_t e = order[n_vram + j];
                                    l.exp_tier[e]         = 0;
                                    l.exp_loc[e]          = 1;
                                    l.helper_up_ptrs_h[e] = h_up_dir + (size_t) e * l.up_stride;
                                    l.helper_dn_ptrs_h[e] = h_dn_dir + (size_t) e * l.dn_stride;
                                }
                                uploaded_vram    += ub + db;
                                uma_direct_bytes_ += ub + db;
                            } else {
                                uint8_t * h_up_d = nullptr;
                                uint8_t * h_dn_d = nullptr;
                                NCCK(cudaMalloc(&h_up_d, ub));
                                NCCK(cudaMalloc(&h_dn_d, db));
                                if (is_identity) {
                                    NCCK(cudaMemcpy(h_up_d, l.h_up_src + (size_t) n_vram * l.up_stride, ub,
                                                    cudaMemcpyHostToDevice));
                                    NCCK(cudaMemcpy(h_dn_d, l.h_dn_src + (size_t) n_vram * l.dn_stride, db,
                                                    cudaMemcpyHostToDevice));
                                } else {
                                    for (uint32_t j = 0; j < n_helper; ++j) {
                                        const uint32_t e = order[n_vram + j];
                                        NCCK(cudaMemcpy(h_up_d + (size_t) j * l.up_stride,
                                                        l.h_up_src + (size_t) e * l.up_stride, l.up_stride,
                                                        cudaMemcpyHostToDevice));
                                        NCCK(cudaMemcpy(h_dn_d + (size_t) j * l.dn_stride,
                                                        l.h_dn_src + (size_t) e * l.dn_stride, l.dn_stride,
                                                        cudaMemcpyHostToDevice));
                                    }
                                }
                                allocs_.emplace_back(helper_di_, h_up_d);
                                allocs_.emplace_back(helper_di_, h_dn_d);
                                uploaded_vram += ub + db;
                                for (uint32_t j = 0; j < n_helper; ++j) {
                                    const uint32_t e = order[n_vram + j];
                                    l.exp_tier[e]         = 0;
                                    l.exp_loc[e]          = 1;
                                    l.helper_up_ptrs_h[e] = h_up_d + (size_t) j * l.up_stride;
                                    l.helper_dn_ptrs_h[e] = h_dn_d + (size_t) j * l.dn_stride;
                                }
                            }
                            if (!t.is_mtp) { exp_helper_cnt += n_helper; }
                            const size_t tbytes = (size_t) n_exp_ * sizeof(const uint8_t *);
                            NCCK(cudaMalloc(reinterpret_cast<void **>(&l.helper_up_table_d), tbytes));
                            NCCK(cudaMalloc(reinterpret_cast<void **>(&l.helper_dn_table_d), tbytes));
                            NCCK(cudaMemcpy(const_cast<const uint8_t **>(l.helper_up_table_d),
                                            l.helper_up_ptrs_h.data(), tbytes, cudaMemcpyHostToDevice));
                            NCCK(cudaMemcpy(const_cast<const uint8_t **>(l.helper_dn_table_d),
                                            l.helper_dn_ptrs_h.data(), tbytes, cudaMemcpyHostToDevice));
                            allocs_.emplace_back(helper_di_, reinterpret_cast<uint8_t *>(const_cast<const uint8_t **>(l.helper_up_table_d)));
                            allocs_.emplace_back(helper_di_, reinterpret_cast<uint8_t *>(const_cast<const uint8_t **>(l.helper_dn_table_d)));
                            uploaded_vram += 2u * tbytes;
                        }

                        // 3) Any overflow experts beyond Lead + Helper fall back to Lead RAM / SSD (0 on Sun)
                        cudaSetDevice(devs_[(size_t) di].runtime);
                        const uint32_t n_rem = n_exp_ - n_vram - n_helper;
                        uint32_t n_ram_here = 0;
                        if (n_rem > 0) {
                            const uint32_t n_ram = (uint32_t) std::min<uint64_t>(n_rem, ram_rem / pair_bytes);
                            if (n_ram > 0) {
                                uint8_t * up_ram_h = nullptr, * dn_ram_h = nullptr;
                                uint8_t * up_ram_d = nullptr, * dn_ram_d = nullptr;
                                const size_t ub = (size_t) n_ram * l.up_stride;
                                const size_t db = (size_t) n_ram * l.dn_stride;
                                if (cudaHostAlloc(&up_ram_h, ub, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                                    cudaHostAlloc(&dn_ram_h, db, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) {
                                    NCCK(cudaHostGetDevicePointer(&up_ram_d, up_ram_h, 0));
                                    NCCK(cudaHostGetDevicePointer(&dn_ram_d, dn_ram_h, 0));
                                    for (uint32_t j = 0; j < n_ram; ++j) {
                                        const uint32_t e = order[n_vram + n_helper + j];
                                        std::memcpy(up_ram_h + (size_t) j * l.up_stride,
                                                    l.h_up_src + (size_t) e * l.up_stride, l.up_stride);
                                        std::memcpy(dn_ram_h + (size_t) j * l.dn_stride,
                                                    l.h_dn_src + (size_t) e * l.dn_stride, l.dn_stride);
                                        l.exp_tier[e]  = 1;
                                        l.exp_loc[e]   = 2;
                                        l.up_ptrs_h[e] = up_ram_d + (size_t) j * l.up_stride;
                                        l.dn_ptrs_h[e] = dn_ram_d + (size_t) j * l.dn_stride;
                                    }
                                    host_pinned_allocs_.push_back(up_ram_h);
                                    host_pinned_allocs_.push_back(dn_ram_h);
                                    ram_bytes_pinned += ub + db;
                                    ram_rem -= (uint64_t) n_ram * pair_bytes;
                                    n_ram_here = n_ram;
                                    if (!t.is_mtp) { exp_ram_cnt += n_ram; }
                                } else {
                                    if (up_ram_h) { cudaFreeHost(up_ram_h); }
                                    if (dn_ram_h) { cudaFreeHost(dn_ram_h); }
                                }
                            }
                        }
                        uint32_t ssd_here = 0;
                        for (uint32_t e = 0; e < n_exp_; ++e) {
                            if (l.exp_tier[e] == 2) { ++ssd_here; }
                        }
                        if (ssd_here > 0) {
                            l.has_ssd = true;
                            any_ssd = true;
                            ssd_bytes_total += (uint64_t) ssd_here * pair_bytes;
                            if (!t.is_mtp) { exp_ssd_cnt += ssd_here; }
                        }
                        l.has_lead_experts = (n_vram > 0 || n_ram_here > 0 || ssd_here > 0);
                        const size_t tbytes = (size_t) n_exp_ * sizeof(const uint8_t *);
                        NCCK(cudaMalloc(reinterpret_cast<void **>(&l.up_table_d), tbytes));
                        NCCK(cudaMalloc(reinterpret_cast<void **>(&l.dn_table_d), tbytes));
                        NCCK(cudaMemcpy(const_cast<const uint8_t **>(l.up_table_d), l.up_ptrs_h.data(), tbytes,
                                        cudaMemcpyHostToDevice));
                        NCCK(cudaMemcpy(const_cast<const uint8_t **>(l.dn_table_d), l.dn_ptrs_h.data(), tbytes,
                                        cudaMemcpyHostToDevice));
                        allocs_.emplace_back(di, reinterpret_cast<uint8_t *>(const_cast<const uint8_t **>(l.up_table_d)));
                        allocs_.emplace_back(di, reinterpret_cast<uint8_t *>(const_cast<const uint8_t **>(l.dn_table_d)));
                        uploaded_vram += 2u * tbytes;

                        // Per-layer packed exchange slot (single D2H DMA + zero-copy hit tracking)
                        l.exch_idx = alloc_helper_exch_slot();
                    } else {
                        any_offload_ = true;
                        cudaSetDevice(devs_[(size_t) di].runtime);
                        auto & files_vec = (t.is_mtp && m.mtp_file() != nullptr) ? mtp_files_ : m_files_;
                        l.up_df = t.ffn_up_exps->part < files_vec.size() ? files_vec[t.ffn_up_exps->part].get() : nullptr;
                        l.dn_df = t.ffn_down_exps->part < files_vec.size() ? files_vec[t.ffn_down_exps->part].get() : nullptr;
                        l.up_file_off = t.ffn_up_exps->file_offset;
                        l.dn_file_off = t.ffn_down_exps->file_offset;
                        std::vector<uint32_t> ord(n_exp_);
                        const bool has_hot = hot_order_.size() >= (size_t) (il + 1u) * (size_t) n_exp_;
                        if (has_hot) {
                            const size_t base = (size_t) il * (size_t) n_exp_;
                            for (uint32_t j = 0; j < n_exp_; ++j) { ord[j] = hot_order_[base + j]; }
                        } else {
                            for (uint32_t j = 0; j < n_exp_; ++j) { ord[j] = j; }
                        }
                        l.exp_tier.assign(n_exp_, 2);
                        l.backing_tier.assign(n_exp_, 2);
                        l.ssd_slot.assign(n_exp_, -1);
                        l.up_ptrs_h.assign(n_exp_, nullptr);
                        l.dn_ptrs_h.assign(n_exp_, nullptr);
                        l.backing_up_h.assign(n_exp_, nullptr);
                        l.backing_dn_h.assign(n_exp_, nullptr);
                        l.ssd_gen.assign(n_exp_, 0);
                        l.eid_slot.assign(n_exp_, -1);
                        l.exp_hits.assign(n_exp_, 0);
                        for (uint32_t e = 0; e < n_exp_; ++e) {
                            l.backing_up_h[e] = l.h_up_src + (size_t) e * l.up_stride;
                            l.backing_dn_h[e] = l.h_dn_src + (size_t) e * l.dn_stride;
                        }
                        l.vram_slot_of.assign(n_exp_, -1);
                        l.ram_slot_of.assign(n_exp_, -1);
                        l.exp_score_h.assign(n_exp_, 0);
                        l.exp_last_seen_h.assign(n_exp_, 0);
                        uint8_t * up_direct = devs_[(size_t) di].uma_direct
                                                  ? lookup_direct_ptr(t.ffn_up_exps->data, t.ffn_up_exps->nbytes)
                                                  : nullptr;
                        uint8_t * dn_direct = devs_[(size_t) di].uma_direct
                                                  ? lookup_direct_ptr(t.ffn_down_exps->data, t.ffn_down_exps->nbytes)
                                                  : nullptr;
                        if (up_direct && dn_direct) {
                            // Direct-reading integrated GPU: no VRAM/RAM/SSD landing copies.
                            for (uint32_t e = 0; e < n_exp_; ++e) {
                                l.exp_tier[e]  = (e < n_vram) ? 0 : 1;
                                l.up_ptrs_h[e] = up_direct + (size_t) e * l.up_stride;
                                l.dn_ptrs_h[e] = dn_direct + (size_t) e * l.dn_stride;
                            }
                            uploaded_vram += (uint64_t) n_vram * pair_bytes;
                            uma_direct_bytes_ += (uint64_t) n_exp_ * pair_bytes;
                            if (!t.is_mtp) {
                                exp_vram_cnt += n_vram;
                                exp_ram_cnt += (n_exp_ - n_vram);
                            }
                        } else {
                            if (n_vram > 0) {
                                const size_t ub = (size_t) n_vram * l.up_stride;
                                const size_t db = (size_t) n_vram * l.dn_stride;
                                NCCK(cudaMalloc(&l.up_vram_d, ub));
                                NCCK(cudaMalloc(&l.dn_vram_d, db));
                                if (!has_hot) {
                                    NCCK(cudaMemcpy(l.up_vram_d, l.h_up_src, ub, cudaMemcpyHostToDevice));
                                    NCCK(cudaMemcpy(l.dn_vram_d, l.h_dn_src, db, cudaMemcpyHostToDevice));
                                } else {
                                    for (uint32_t j = 0; j < n_vram; ++j) {
                                        const uint32_t e = ord[j];
                                        NCCK(cudaMemcpy(l.up_vram_d + (size_t) j * l.up_stride,
                                                        l.h_up_src + (size_t) e * l.up_stride, l.up_stride,
                                                        cudaMemcpyHostToDevice));
                                        NCCK(cudaMemcpy(l.dn_vram_d + (size_t) j * l.dn_stride,
                                                        l.h_dn_src + (size_t) e * l.dn_stride, l.dn_stride,
                                                        cudaMemcpyHostToDevice));
                                    }
                                }
                                allocs_.emplace_back(di, l.up_vram_d);
                                allocs_.emplace_back(di, l.dn_vram_d);
                                uploaded_vram += ub + db;
                                l.n_vram_slots = n_vram;
                                l.n_vram = n_vram;
                                l.slot_eid.resize(n_vram);
                                l.vram_slot_eid.resize(n_vram, -1);
                                for (uint32_t j = 0; j < n_vram; ++j) {
                                    const uint32_t e = ord[j];
                                    l.exp_tier[e] = 0;
                                    l.slot_eid[j] = (int32_t) e;
                                    l.eid_slot[e] = (int32_t) j;
                                    l.vram_slot_of[e] = (int32_t) j;
                                    l.vram_slot_eid[j] = (int32_t) e;
                                    l.up_ptrs_h[e] = l.up_vram_d + (size_t) j * l.up_stride;
                                    l.dn_ptrs_h[e] = l.dn_vram_d + (size_t) j * l.dn_stride;
                                }
                                if (!t.is_mtp) { exp_vram_cnt += n_vram; }
                            }
                            const uint32_t n_rem = n_exp_ - n_vram;
                            uint32_t try_ram = std::min(n_rem, std::min(ram_quota, (uint32_t) (ram_rem / pair_bytes)));
#if defined(MAYA_USE_SYCL)
                            const bool want_cpu_moe = (!tp_) && (env_flag("MAYA_NC_CPU_MOE") == 1) &&
                                                      (L_ % 32 == 0) && (Fx_ % 32 == 0) && (try_ram > 0) &&
                                                      (!use_vram_stage_ || try_ram >= n_rem);
                            if (use_vram_stage_ && !want_cpu_moe) {
                                if (try_ram > 0) {
                                    const size_t ub = (size_t) try_ram * l.up_stride;
                                    const size_t db = (size_t) try_ram * l.dn_stride;
                                    uint8_t * up_ram_h = static_cast<uint8_t *>(::maya::sycl_compat::nc::plain_ram_alloc(ub));
                                    uint8_t * dn_ram_h = static_cast<uint8_t *>(::maya::sycl_compat::nc::plain_ram_alloc(db));
                                    if (up_ram_h && dn_ram_h) {
                                        std::vector<tiers::SsdCopyJob> ram_jobs;
                                        ram_jobs.reserve((size_t) try_ram * 2u);
                                        for (uint32_t j = 0; j < try_ram; ++j) {
                                            const uint32_t e = ord[n_vram + j];
                                            ram_jobs.push_back({up_ram_h + (size_t) j * l.up_stride,
                                                                l.h_up_src + (size_t) e * l.up_stride,
                                                                l.up_df, l.up_file_off + (uint64_t) e * l.up_stride,
                                                                (size_t) l.up_stride});
                                            ram_jobs.push_back({dn_ram_h + (size_t) j * l.dn_stride,
                                                                l.h_dn_src + (size_t) e * l.dn_stride,
                                                                l.dn_df, l.dn_file_off + (uint64_t) e * l.dn_stride,
                                                                (size_t) l.dn_stride});
                                        }
                                        tiers::run_ssd_jobs(ram_jobs, true);
                                        plain_ram_allocs_.push_back(up_ram_h);
                                        plain_ram_allocs_.push_back(dn_ram_h);
                                        ram_bytes_pinned += ub + db;
                                        ram_rem -= (uint64_t) try_ram * pair_bytes;
                                        for (uint32_t j = 0; j < try_ram; ++j) {
                                            const uint32_t e = ord[n_vram + j];
                                            l.exp_tier[e] = 1;
                                            l.backing_tier[e] = 1;
                                            l.backing_up_h[e] = up_ram_h + (size_t) j * l.up_stride;
                                            l.backing_dn_h[e] = dn_ram_h + (size_t) j * l.dn_stride;
                                        }
                                        if (!t.is_mtp) { exp_ram_cnt += try_ram; }
                                    } else {
                                        ::maya::sycl_compat::nc::plain_ram_free(up_ram_h);
                                        ::maya::sycl_compat::nc::plain_ram_free(dn_ram_h);
                                    }
                                }
                            } else
#endif
#if !defined(MAYA_USE_SYCL)
                            const bool want_cpu_moe = (!tp_) && (env_flag("MAYA_NC_CPU_MOE") != 0) &&
                                                      (L_ % 32 == 0) && (Fx_ % 32 == 0) && (try_ram > 0);
#endif
                            if (want_cpu_moe) {
                                const uint32_t n_ram = try_ram;
                                const size_t ub = (size_t) n_ram * l.up_stride;
                                const size_t db = (size_t) n_ram * l.dn_stride;
                                if (moe_cpu_pools_.empty()) {
                                    auto node_cpus = nc::numa_physical_cpus();
                                    int nh = (int) node_cpus.size();
                                    if (nh > nc::kMaxNumaPools) { nh = 1; }
                                    const int req_nt = opt.n_threads > 0 ? opt.n_threads : nc::physical_core_count();
                                    if (nh > 1 && ((Fx_ % (nh * 32)) != 0 || (L_ % (nh * 32)) != 0 || req_nt < nh)) {
                                        nh = 1;
                                    }
                                    if (nh == 1) {
                                        std::vector<int> all_cpus;
                                        for (auto & v : node_cpus) { all_cpus.insert(all_cpus.end(), v.begin(), v.end()); }
                                        const int nt = std::max(1, req_nt);
                                        moe_cpu_pools_.emplace_back(new nc::thread_pool(nt, all_cpus, 200, /*caller_helps=*/true));
                                        moe_cpu_pool_ptrs_.push_back(moe_cpu_pools_.back().get());
                                        moe_numa_n_ = 1;
                                        moe_cpu_threads_ = nt;
                                    } else {
                                        moe_numa_n_ = nh;
                                        moe_cpu_threads_ = 0;
                                        int rem_nt = std::max(nh, req_nt);
                                        for (int X = 0; X < nh; ++X) {
                                            const int nodes_left = nh - X;
                                            const int share = (opt.n_threads > 0)
                                                ? std::max(1, (rem_nt + nodes_left - 1) / nodes_left)
                                                : std::max(1, (int) node_cpus[(size_t) X].size());
                                            rem_nt = std::max(0, rem_nt - share);
                                            moe_cpu_pools_.emplace_back(
                                                new nc::thread_pool(share, node_cpus[(size_t) X], 200, /*caller_helps=*/(X == 0)));
                                            moe_cpu_pool_ptrs_.push_back(moe_cpu_pools_.back().get());
                                            moe_cpu_threads_ += share;
                                        }
                                    }
                                }
                                auto alloc_aligned64 = [](size_t bytes) -> uint8_t * {
                                    void * p = nullptr;
                                    const size_t sz = bytes ? bytes : 64u;
#ifdef _WIN32
                                    p = _aligned_malloc(sz, 64u);
#else
                                    if (posix_memalign(&p, 64u, sz) != 0) { p = nullptr; }
#if defined(__linux__) && defined(MADV_HUGEPAGE)
                                    if (p && sz >= (2ull << 20)) { (void) madvise(p, sz, MADV_HUGEPAGE); }
#endif
#endif
                                    return reinterpret_cast<uint8_t *>(p);
                                };
                                const int nh = moe_numa_n_;
                                const uint64_t up_ps = l.up_stride / (uint64_t) nh;
                                const uint64_t dn_ps = l.dn_stride / (uint64_t) nh;
                                bool alloc_ok = true;
                                for (int X = 0; X < nh; ++X) {
                                    l.up_ram_parts[X] = alloc_aligned64((size_t) n_ram * (size_t) up_ps);
                                    l.dn_ram_parts[X] = alloc_aligned64((size_t) n_ram * (size_t) dn_ps);
                                    if (!l.up_ram_parts[X] || !l.dn_ram_parts[X]) { alloc_ok = false; break; }
                                }
                                if (alloc_ok) {
                                    std::function<void(int64_t, int64_t)> copy_fns[nc::kMaxNumaPools];
                                    for (int X = 0; X < nh; ++X) {
                                        copy_fns[X] = [&, X](int64_t j0, int64_t j1) {
                                            for (int64_t j = j0; j < j1; ++j) {
                                                const uint32_t e = ord[n_vram + (uint32_t) j];
                                                std::memcpy(l.up_ram_parts[X] + (size_t) j * (size_t) up_ps,
                                                            l.h_up_src + (size_t) e * (size_t) l.up_stride + (size_t) X * (size_t) up_ps,
                                                            (size_t) up_ps);
                                                std::memcpy(l.dn_ram_parts[X] + (size_t) j * (size_t) dn_ps,
                                                            l.h_dn_src + (size_t) e * (size_t) l.dn_stride + (size_t) X * (size_t) dn_ps,
                                                            (size_t) dn_ps);
                                            }
                                        };
                                    }
                                    if (nh == 1) {
                                        moe_cpu_pools_[0]->parallel_for((int64_t) n_ram, copy_fns[0], 1);
                                    } else {
                                        for (int X = 1; X < nh; ++X) { moe_cpu_pools_[(size_t) X]->start((int64_t) n_ram, copy_fns[X], 1); }
                                        moe_cpu_pools_[0]->start((int64_t) n_ram, copy_fns[0], 1);
                                        moe_cpu_pools_[0]->help();
                                        moe_cpu_pools_[0]->wait();
                                        for (int X = 1; X < nh; ++X) { moe_cpu_pools_[(size_t) X]->wait(); }
                                    }
                                    for (int X = 0; X < nh; ++X) {
                                        host_plain_allocs_.push_back(l.up_ram_parts[X]);
                                        host_plain_allocs_.push_back(l.dn_ram_parts[X]);
                                    }
                                    l.ram_n_parts    = nh;
                                    l.up_part_stride = up_ps;
                                    l.dn_part_stride = dn_ps;
                                    l.up_ram_h = l.up_ram_parts[0];
                                    l.dn_ram_h = l.dn_ram_parts[0];
                                    l.up_ram_d = nullptr;
                                    l.dn_ram_d = nullptr;
                                    ram_bytes_pinned += ub + db;
                                    ram_rem -= (uint64_t) n_ram * pair_bytes;
                                    l.n_ram = n_ram;
                                    l.n_ram_slots = n_ram;
                                    l.ram_slot_eid.resize(n_ram);
                                    any_ram_ = true;
                                    cpu_moe_ = true;
                                    for (uint32_t j = 0; j < n_ram; ++j) {
                                        const uint32_t e = ord[n_vram + j];
                                        l.exp_tier[e] = 1;
                                        l.backing_tier[e] = 1;
                                        l.ram_slot_of[e] = (int32_t) j;
                                        l.ram_slot_eid[j] = e;
                                        l.up_ptrs_h[e] = nullptr;
                                        l.dn_ptrs_h[e] = nullptr;
                                    }
                                    if (!t.is_mtp) { exp_ram_cnt += n_ram; }
                                } else {
                                    for (int X = 0; X < nh; ++X) {
#ifdef _WIN32
                                        if (l.up_ram_parts[X]) { _aligned_free(l.up_ram_parts[X]); l.up_ram_parts[X] = nullptr; }
                                        if (l.dn_ram_parts[X]) { _aligned_free(l.dn_ram_parts[X]); l.dn_ram_parts[X] = nullptr; }
#else
                                        if (l.up_ram_parts[X]) { std::free(l.up_ram_parts[X]); l.up_ram_parts[X] = nullptr; }
                                        if (l.dn_ram_parts[X]) { std::free(l.dn_ram_parts[X]); l.dn_ram_parts[X] = nullptr; }
#endif
                                    }
                                }
                            } else
                            {
                                uint32_t got_ram = 0;
                                bool ram_backoff = false;
                                while (try_ram > 0) {
                                    uint8_t * up_ram_h = nullptr, * dn_ram_h = nullptr;
                                    const size_t ub = (size_t) try_ram * l.up_stride;
                                    const size_t db = (size_t) try_ram * l.dn_stride;
                                    if (cudaHostAlloc(&up_ram_h, ub, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                                        cudaHostAlloc(&dn_ram_h, db, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess) {
                                        l.up_ram_h = up_ram_h;
                                        l.dn_ram_h = dn_ram_h;
                                        NCCK(cudaHostGetDevicePointer(&l.up_ram_d, l.up_ram_h, 0));
                                        NCCK(cudaHostGetDevicePointer(&l.dn_ram_d, l.dn_ram_h, 0));
                                        if (!has_hot) {
                                            std::memcpy(l.up_ram_h, l.h_up_src + (size_t) n_vram * l.up_stride, ub);
                                            std::memcpy(l.dn_ram_h, l.h_dn_src + (size_t) n_vram * l.dn_stride, db);
                                        } else {
                                            for (uint32_t j = 0; j < try_ram; ++j) {
                                                const uint32_t e = ord[n_vram + j];
                                                std::memcpy(l.up_ram_h + (size_t) j * l.up_stride,
                                                            l.h_up_src + (size_t) e * l.up_stride, l.up_stride);
                                                std::memcpy(l.dn_ram_h + (size_t) j * l.dn_stride,
                                                            l.h_dn_src + (size_t) e * l.dn_stride, l.dn_stride);
                                            }
                                        }
                                        host_pinned_allocs_.push_back(l.up_ram_h);
                                        host_pinned_allocs_.push_back(l.dn_ram_h);
                                        ram_bytes_pinned += ub + db;
                                        ram_rem -= (uint64_t) try_ram * pair_bytes;
                                        got_ram = try_ram;
                                        l.n_ram_slots = got_ram;
                                        for (uint32_t j = 0; j < got_ram; ++j) {
                                            const uint32_t e = ord[n_vram + j];
                                            l.exp_tier[e] = 1;
                                            l.backing_tier[e] = 1;
                                            l.backing_up_h[e] = l.up_ram_h + (size_t) j * l.up_stride;
                                            l.backing_dn_h[e] = l.dn_ram_h + (size_t) j * l.dn_stride;
                                            l.ram_slot_of[e] = (int32_t) j;
                                            l.up_ptrs_h[e] = l.up_ram_d + (size_t) j * l.up_stride;
                                            l.dn_ptrs_h[e] = l.dn_ram_d + (size_t) j * l.dn_stride;
                                        }
                                        if (!t.is_mtp) { exp_ram_cnt += got_ram; }
                                        break;
                                    }
                                    if (up_ram_h) { cudaFreeHost(up_ram_h); }
                                    if (dn_ram_h) { cudaFreeHost(dn_ram_h); }
                                    cudaGetLastError();  // clear sticky allocation error
                                    ram_backoff = true;
                                    if (try_ram <= 16u) { break; }
                                    try_ram /= 2u;
                                }
                                if (ram_backoff) {
                                    // Host pin pool is full (e.g. AMDGPU TTM / WDDM limit); spill remaining experts to SSD.
                                    ram_rem = 0;
                                }
                            }
                            uint32_t ssd_here = 0;
                            for (uint32_t e = 0; e < n_exp_; ++e) {
                                if (l.exp_tier[e] == 2) { ++ssd_here; }
                            }
                            if (ssd_here > 0) {
                                l.has_ssd = true;
                                any_ssd = true;
                                ssd_bytes_total += (uint64_t) ssd_here * pair_bytes;
                                if (!t.is_mtp) { exp_ssd_cnt += ssd_here; }
                            }
                            if (use_vram_stage_) {
                                l.has_host_stage = true;
                                any_host_stage = true;
                            }
                        }
                        const size_t tbytes = (size_t) n_exp_ * sizeof(const uint8_t *);
                        NCCK(cudaMalloc(reinterpret_cast<void **>(&l.up_table_d), tbytes));
                        NCCK(cudaMalloc(reinterpret_cast<void **>(&l.dn_table_d), tbytes));
                        NCCK(cudaMemcpy(const_cast<const uint8_t **>(l.up_table_d), l.up_ptrs_h.data(), tbytes,
                                        cudaMemcpyHostToDevice));
                        NCCK(cudaMemcpy(const_cast<const uint8_t **>(l.dn_table_d), l.dn_ptrs_h.data(), tbytes,
                                        cudaMemcpyHostToDevice));
                        allocs_.emplace_back(di, reinterpret_cast<uint8_t *>(const_cast<const uint8_t **>(l.up_table_d)));
                        allocs_.emplace_back(di, reinterpret_cast<uint8_t *>(const_cast<const uint8_t **>(l.dn_table_d)));
                        NCCK(cudaMalloc(&l.exp_tier_d, (size_t) n_exp_));
                        NCCK(cudaMemcpy(l.exp_tier_d, l.exp_tier.data(), (size_t) n_exp_, cudaMemcpyHostToDevice));
                        allocs_.emplace_back(di, l.exp_tier_d);
                        NCCK(cudaMalloc(&l.exp_counts_d, (size_t) n_exp_ * sizeof(uint32_t)));
                        NCCK(cudaMemset(l.exp_counts_d, 0, (size_t) n_exp_ * sizeof(uint32_t)));
                        allocs_.emplace_back(di, reinterpret_cast<uint8_t *>(l.exp_counts_d));
                        uploaded_vram += 2u * tbytes + (size_t) n_exp_ * (1u + sizeof(uint32_t));
                    }
                }
            }
        };

        if (tp_) {
            auto upload_tp_layer = [&](const layer_tensors & t, uint32_t il, int g_idx, int s_idx,
                                       std::vector<LayerGpu> & dst_vec) {
                dst_vec.resize((size_t) tp_n_);
                std::vector<int64_t> fd0_l, fdn_l;
                if (t.ffn == ffn_kind::dense) {
                    const int64_t fw = hp.n_ff[il];
                    const int64_t fa = (fw >= 64 * (int64_t) tp_n_ && (fw % 64) == 0) ? 64 : 32;
                    if (!split_aligned(fw, fa, tp_w_, fd0_l, fdn_l)) {
                        throw error("cuda backend: unable to split dense FFN width across TP devices");
                    }
                }
                for (int di = 0; di < tp_n_; ++di) {
                    const TpShard & sh = devs_[(size_t) di].sh;
                    LayerGpu & l = dst_vec[(size_t) di];
                    l.di = di;
                    l.mixer = t.mixer;
                    l.ffn = t.ffn;
                    l.is_mtp = t.is_mtp;
                    l.layer_idx = il;
                    l.ffn_width = hp.n_ff_exp[il] ? hp.n_ff_exp[il] : hp.n_ff[il];
                    l.gdp_index = g_idx;
                    l.sparse_index = s_idx;

                    if (t.is_mtp) {
                        l.nextn_enorm = upload_float_dev(*t.nextn_enorm, di, uploaded_vram);
                        l.nextn_hnorm = upload_float_dev(*t.nextn_hnorm, di, uploaded_vram);
                        l.nextn_eh_proj = upload_mat_dev(t.nextn_eh_proj, di, uploaded_vram);
                        l.nextn_norm = upload_float_dev(*t.nextn_norm, di, uploaded_vram);
                    } else {
                        l.hc_attn_read = upload_float_dev(*t.hc_attn_read, di, uploaded_vram);
                        l.hc_attn_write = upload_float_dev(*t.hc_attn_write, di, uploaded_vram);
                        l.hc_attn_ret = upload_diag_dev(*t.hc_attn_mix, di, uploaded_vram);
                    }
                    l.attn_norm = upload_float_dev(*t.attn_norm, di, uploaded_vram);
                    if (t.mixer == mixer_kind::gdp) {
                        l.wq = upload_row_slice(t.wq, di, sh.gdp_d0, sh.gdp_d, uploaded_vram);
                        l.wk = upload_multi_row_slice(t.wk, di, (int) R_, GdpD_, sh.gdp_d0, sh.gdp_d, uploaded_vram);
                        l.wv = upload_multi_row_slice(t.wv, di, (int) R_, GdpV_, sh.gdp_v0, sh.gdp_v, uploaded_vram);
                        l.wgate = upload_row_slice(t.wgate, di, sh.gdp_v0, sh.gdp_v, uploaded_vram);
                        l.ssm_alpha = upload_row_slice(t.ssm_alpha, di, sh.g0, sh.g_n, uploaded_vram);
                        l.ssm_beta = upload_multi_row_slice(t.ssm_beta, di, (int) R_, G_, sh.g0, sh.g_n, uploaded_vram);
                        l.ssm_conv_w = upload_gdp_conv_slice(t.ssm_conv1d, di, uploaded_vram);
                        l.ssm_a = upload_vec_slice(t.ssm_a, di, sh.g0, sh.g_n, uploaded_vram);
                        l.ssm_dt = upload_vec_slice(t.ssm_dt, di, sh.g0, sh.g_n, uploaded_vram);
                        l.ssm_norm = upload_vec_slice(t.ssm_norm, di, sh.gdp_v0, sh.gdp_v, uploaded_vram);
                        l.wo = upload_col_slice(t.wo, di, sh.gdp_v0, sh.gdp_v, uploaded_vram);
                    } else {
                        l.wq = upload_row_slice(t.wq, di, sh.h0 * D_, sh.h_n * D_, uploaded_vram);
                        l.wk = upload_mat_dev(t.wk, di, uploaded_vram);
                        l.wv = upload_mat_dev(t.wv, di, uploaded_vram);
                        l.idx_q_b = upload_mat_dev(t.idx_q_b, di, uploaded_vram);
                        l.idx_k = upload_mat_dev(t.idx_k, di, uploaded_vram);
                        l.idx_proj = upload_mat_dev(t.idx_proj, di, uploaded_vram);
                        l.idx_q_norm_w = upload_float_dev(*t.idx_q_norm_w, di, uploaded_vram);
                        l.idx_q_norm_b = upload_float_dev(*t.idx_q_norm_b, di, uploaded_vram);
                        l.idx_k_norm_w = upload_float_dev(*t.idx_k_norm_w, di, uploaded_vram);
                        l.idx_k_norm_b = upload_float_dev(*t.idx_k_norm_b, di, uploaded_vram);
                        l.wo = upload_col_slice(t.wo, di, sh.h0 * Vd_, sh.h_n * Vd_, uploaded_vram);
                    }
                    if (t.ffn != ffn_kind::none) {
                        l.ffn_norm = upload_float_dev(*t.ffn_norm, di, uploaded_vram);
                        if (!t.is_mtp) {
                            l.hc_ffn_read = upload_float_dev(*t.hc_ffn_read, di, uploaded_vram);
                            l.hc_ffn_write = upload_float_dev(*t.hc_ffn_write, di, uploaded_vram);
                            l.hc_ffn_ret = upload_diag_dev(*t.hc_ffn_mix, di, uploaded_vram);
                        }
                        if (t.ffn == ffn_kind::dense) {
                            l.ffn_width = fdn_l[(size_t) di];
                            l.ffn_up = upload_row_slice(t.ffn_up, di, fd0_l[(size_t) di], fdn_l[(size_t) di], uploaded_vram);
                            l.ffn_down = upload_col_slice(t.ffn_down, di, fd0_l[(size_t) di], fdn_l[(size_t) di], uploaded_vram);
                        } else {
                            if (!t.is_mtp) { l.hc_moe_read = upload_float_dev(*t.hc_moe_read, di, uploaded_vram); }
                            l.ffn_pre_exp_norm = upload_float_dev(*t.ffn_pre_exp_norm, di, uploaded_vram);
                            l.router_bias_d = upload_float_dev(*t.ffn_exp_probs_b, di, uploaded_vram);
                            l.ffn_routed_norm = upload_float_dev(*t.ffn_routed_norm, di, uploaded_vram);
                            l.ffn_gate_inp = upload_mat_dev(t.ffn_gate_inp, di, uploaded_vram);
                            l.ffn_latent_down = upload_mat_dev(t.ffn_latent_down, di, uploaded_vram);
                            l.ffn_latent_up = upload_mat_dev(t.ffn_latent_up, di, uploaded_vram);
                            l.ffn_up_shexp = upload_row_slice(t.ffn_up_shexp, di, sh.fx0, sh.fx_n, uploaded_vram);
                            l.ffn_down_shexp = upload_col_slice(t.ffn_down_shexp, di, sh.fx0, sh.fx_n, uploaded_vram);

                            // Sharded MXFP4 experts (weighted uneven shard per device)
                            const uint64_t up_rb = row_bytes(t.ffn_up_exps->type, L_);
                            const uint64_t up_st_full = up_rb * (uint64_t) Fx_;
                            const uint64_t up_st_loc  = up_rb * (uint64_t) sh.fx_n;
                            cudaSetDevice(devs_[(size_t) di].runtime);
                            uint8_t * p_up = nullptr;
                            NCCK(cudaMalloc(&p_up, (size_t) n_exp_ * up_st_loc));
                            NCCK(cudaMemcpy2D(p_up, up_st_loc, t.ffn_up_exps->data + (size_t) sh.fx0 * up_rb,
                                            up_st_full, up_st_loc, (size_t) n_exp_, cudaMemcpyHostToDevice));
                            allocs_.emplace_back(di, p_up);
                            uploaded_vram += (uint64_t) n_exp_ * up_st_loc;
                            l.ffn_up_exps = {p_up, t.ffn_up_exps->type, L_, sh.fx_n, up_rb, up_st_loc};

                            const uint64_t dn_rb_full = row_bytes(t.ffn_down_exps->type, Fx_);
                            const uint64_t dn_rb_loc  = row_bytes(t.ffn_down_exps->type, sh.fx_n);
                            const uint64_t dn_st_loc  = dn_rb_loc * (uint64_t) L_;
                            const size_t   dn_off_b   = (size_t) row_bytes(t.ffn_down_exps->type, sh.fx0);
                            uint8_t * p_dn = nullptr;
                            NCCK(cudaMalloc(&p_dn, (size_t) n_exp_ * dn_st_loc));
                            NCCK(cudaMemcpy2D(p_dn, dn_rb_loc, t.ffn_down_exps->data + dn_off_b,
                                            dn_rb_full, dn_rb_loc, (size_t) n_exp_ * (size_t) L_,
                                            cudaMemcpyHostToDevice));
                            allocs_.emplace_back(di, p_dn);
                            uploaded_vram += (uint64_t) n_exp_ * dn_st_loc;
                            l.ffn_down_exps = {p_dn, t.ffn_down_exps->type, sh.fx_n, L_, dn_rb_loc, dn_st_loc};
                        }
                    }
                }
            };

            layers_tp_.resize(n_layer_);
            for (uint32_t il = 0; il < n_layer_; ++il) {
                const layer_tensors & t = m.layers[il];
                int g_idx = -1, s_idx = -1;
                if (t.mixer == mixer_kind::gdp) { g_idx = (int) gdp_count_++; }
                else { s_idx = (int) sparse_count_++; }
                if (t.ffn == ffn_kind::moe) {
                    ++moe_layers;
                    exp_vram_cnt += n_exp_;
                }
                total_model_bytes += layer_bytes[il];
                upload_tp_layer(t, il, g_idx, s_idx, layers_tp_[il]);
            }
            if (mtp_) {
                total_model_bytes += mtp_mand_bytes + mtp_exp_bytes;
                upload_tp_layer(m.layers[n_layer_], n_layer_, -1, -1, mtp_tp_);
            }
            token_embd_ = upload_mat_dev(m.token_embd, 0, uploaded_vram, /*allow_pack=*/false);
            total_model_bytes += m.token_embd->nbytes + m.output->nbytes + m.output_norm->nbytes + m.hc_head_read->nbytes;
            for (int di = 0; di < tp_n_; ++di) {
                const TpShard & sh = devs_[(size_t) di].sh;
                devs_[(size_t) di].output_tp = upload_row_slice(m.output, di, sh.v0, sh.v_n, uploaded_vram);
                devs_[(size_t) di].output_norm_tp = upload_float_dev(*m.output_norm, di, uploaded_vram);
                devs_[(size_t) di].hc_head_read_tp = upload_float_dev(*m.hc_head_read, di, uploaded_vram);
            }
            output_norm_ = devs_[0].output_norm_tp;
            hc_head_read_ = devs_[0].hc_head_read_tp;
            if (mtp_) {
                if (!m.mtp_token_embd || m.mtp_token_embd == m.token_embd) {
                    mtp_token_embd_ = token_embd_;
                } else {
                    mtp_token_embd_ = upload_mat_dev(m.mtp_token_embd, 0, uploaded_vram, /*allow_pack=*/false);
                    total_model_bytes += m.mtp_token_embd->nbytes;
                }
                if (!m.mtp_output || m.mtp_output == m.output) {
                    mtp_output_shared_ = true;
                } else {
                    mtp_output_tp_.resize((size_t) tp_n_);
                    for (int di = 0; di < tp_n_; ++di) {
                        const TpShard & sh = devs_[(size_t) di].sh;
                        mtp_output_tp_[(size_t) di] = upload_row_slice(m.mtp_output, di, sh.v0, sh.v_n, uploaded_vram);
                    }
                    total_model_bytes += m.mtp_output->nbytes;
                    mtp_output_shared_ = false;
                }
            }
        } else {
            layer_dev_.assign(n_layer_, 0);
            if (mixed_helper_) {
                for (uint32_t il = 0; il < n_layer_; ++il) {
                    layer_dev_[il] = (mplan.layer_lead_slot[il] >= 0) ? mplan.layer_lead_slot[il] : helper_di_;
                }
            } else if (!opt.layer_counts.empty()) {
                uint32_t il = 0;
                for (size_t i = 0; i < devs_.size() && il < n_layer_; ++i) {
                    int cnt = i < opt.layer_counts.size() ? opt.layer_counts[i] : 0;
                    if (i + 1 == devs_.size()) { cnt = (int) (n_layer_ - il); }
                    for (int k = 0; k < cnt && il < n_layer_; ++k) { layer_dev_[il++] = (int) i; }
                }
                if (il < n_layer_) { layer_dev_[il] = (int) devs_.size() - 1; }
            } else {
                uint64_t total_full_cost = mtp_ ? mtp_exp_bytes : 0;
                uint64_t total_mand_cost = 0;
                for (uint32_t il = 0; il < n_layer_; ++il) {
                    total_full_cost += layer_cost[il];
                    total_mand_cost += layer_mand_cost[il];
                }
                if (total_avail < total_mand_cost) {
                    throw error("cuda backend: even mandatory non-expert weights and KV cache do not fit in VRAM; add GPUs or lower --max-context");
                }
                const bool fit_all = !force_offload && (total_avail >= total_full_cost);
                const auto & cost_vec = fit_all ? layer_cost : layer_mand_cost;
                const uint64_t total_cost = fit_all ? total_full_cost : total_mand_cost;
                std::vector<uint64_t> cap = avail;
                if (fit_all && mtp_) {
                    cap[0] = cap[0] > mtp_exp_bytes ? (cap[0] - mtp_exp_bytes) : 0;
                }
                std::vector<uint64_t> target(devs_.size(), 0);
                if (fit_all) {
                    uint64_t rem_cost = 0;
                    for (uint32_t il = 0; il < n_layer_; ++il) { rem_cost += cost_vec[il]; }
                    std::vector<bool> done(devs_.size(), false);
                    while (rem_cost > 0) {
                        uint64_t sum_bw = 0;
                        for (size_t d = 0; d < devs_.size(); ++d) {
                            if (!done[d]) { sum_bw += dev_bw[d]; }
                        }
                        if (sum_bw == 0) { break; }
                        bool any_capped = false;
                        for (size_t d = 0; d < devs_.size(); ++d) {
                            if (done[d]) { continue; }
                            const uint64_t share = mul_div_u64(rem_cost, dev_bw[d], sum_bw);
                            if (target[d] + share >= cap[d]) {
                                rem_cost -= (cap[d] - target[d]);
                                target[d] = cap[d];
                                done[d] = true;
                                any_capped = true;
                            }
                        }
                        if (!any_capped) {
                            for (size_t d = 0; d < devs_.size(); ++d) {
                                if (!done[d]) {
                                    target[d] += mul_div_u64(rem_cost, dev_bw[d], sum_bw);
                                }
                            }
                            rem_cost = 0;
                        }
                    }
                } else {
                    for (size_t d = 0; d < devs_.size(); ++d) {
                        target[d] = mul_div_u64(total_cost, avail[d], total_avail);
                    }
                }
                std::vector<uint64_t> rem_layer_cost((size_t) n_layer_ + 1, 0);
                for (int il = (int) n_layer_ - 1; il >= 0; --il) {
                    rem_layer_cost[(size_t) il] = rem_layer_cost[(size_t) il + 1] + cost_vec[(size_t) il];
                }
                std::vector<uint64_t> rem_cap_after(devs_.size(), 0);
                for (int k = (int) devs_.size() - 2; k >= 0; --k) {
                    rem_cap_after[(size_t) k] = rem_cap_after[(size_t) k + 1] + cap[(size_t) k + 1];
                }
                size_t d = 0;
                uint64_t cur_load = 0;
                for (uint32_t il = 0; il < n_layer_; ++il) {
                    while (d + 1 < devs_.size() &&
                           (cur_load + cost_vec[il] > cap[d] ||
                            (cur_load > 0 && cur_load + cost_vec[il] / 2 > target[d] &&
                             rem_layer_cost[il] <= rem_cap_after[d]))) {
                        ++d;
                        cur_load = 0;
                    }
                    if (cur_load + cost_vec[il] > avail[d]) {
                        throw error("cuda backend: the model's mandatory weights do not fit on GPU " +
                                    std::to_string(d) + " (layer " + std::to_string(il) + ")");
                    }
                    layer_dev_[il] = (int) d;
                    cur_load += cost_vec[il];
                }
            }

            // Compute per-device remaining VRAM budget for routed experts
            std::vector<uint64_t> vram_exp_rem(devs_.size(), 0);
            std::vector<uint64_t> dev_exp_total(devs_.size(), 0);
            for (size_t d = 0; d < devs_.size(); ++d) { vram_exp_rem[d] = avail[d]; }
            for (uint32_t il = 0; il < n_layer_; ++il) {
                const int d = layer_dev_[il];
                if (vram_exp_rem[(size_t) d] < layer_mand_cost[il]) {
                    throw error("cuda backend: GPU " + std::to_string(d) + " cannot hold layer " + std::to_string(il) +
                                " mandatory weights/KV");
                }
                vram_exp_rem[(size_t) d] -= layer_mand_cost[il];
                dev_exp_total[(size_t) d] += layer_exp_bytes[il];
            }
            if (mtp_) { dev_exp_total[0] += mtp_exp_bytes; }

            if (!mixed_helper_ && opt.expert_cache_mib >= 0) {
                uint64_t cap = (uint64_t) opt.expert_cache_mib << 20;
                uint64_t sum_rem = 0;
                for (uint64_t v : vram_exp_rem) { sum_rem += v; }
                if (cap < sum_rem) {
                    for (size_t d = 0; d < devs_.size(); ++d) {
                        vram_exp_rem[d] = sum_rem > 0 ? mul_div_u64(cap, vram_exp_rem[d], sum_rem) : 0;
                    }
                }
            }
            if (!mixed_helper_ && exp_vram_pct >= 0) {
                for (size_t d = 0; d < devs_.size(); ++d) {
                    const uint64_t pct_cap = mul_div_u64(dev_exp_total[d], (uint64_t) exp_vram_pct, 100ull);
                    vram_exp_rem[d] = std::min(vram_exp_rem[d], pct_cap);
                }
            }

            std::vector<uint32_t> moe_rem_dev(devs_.size(), 0);
            for (uint32_t il = 0; il < n_layer_; ++il) {
                if (m.layers[il].ffn == ffn_kind::moe) { ++moe_rem_dev[(size_t) layer_dev_[il]]; }
            }
            if (mtp_ && m.layers[n_layer_].ffn == ffn_kind::moe) { ++moe_rem_dev[0]; }
            std::vector<int> want_stage_slots(devs_.size(), 0);
            if (use_vram_stage_ && L_ > 0 && Fx_ > 0) {
                const uint64_t up_st = row_bytes(T_MXFP4, L_) * (uint64_t) Fx_;
                const uint64_t dn_st = row_bytes(T_MXFP4, Fx_) * (uint64_t) L_;
                const uint64_t pair_b = up_st + dn_st;
                for (size_t d = 0; d < devs_.size(); ++d) {
                    if (dev_exp_total[d] > vram_exp_rem[d] && pair_b > 0) {
                        int s = (int) std::min<uint64_t>(n_exp_, 48u);
                        const int min_s = std::min<int>((int) n_exp_, (int) std::max<uint32_t>(2u, 2u * std::max<uint32_t>(1u, k_)));
                        if (vram_exp_rem[d] > 0) {
                            const int max_by_quarter = (int) ((vram_exp_rem[d] / 4u) / pair_b);
                            s = std::min(s, std::max<int>(min_s, max_by_quarter));
                        } else {
                            s = min_s;
                        }
                        if (s > 1 && (s & 1)) { --s; }
                        s = std::max<int>(2, s);
                        const uint64_t stage_b = (uint64_t) s * pair_b;
                        if (vram_exp_rem[d] >= stage_b) { vram_exp_rem[d] -= stage_b; }
                        else { vram_exp_rem[d] = 0; }
                        want_stage_slots[d] = s;
                    }
                }
            }
#if defined(MAYA_USE_HIP)
            const int sdma_env = env_flag("MAYA_NC_SDMA_STAGE");
            if (sdma_env != 0 && !tp_ && !mixed_helper_ && !use_vram_stage_ &&
                devs_.size() == 1 && !devs_[0].integrated && !devs_[0].uma_direct &&
                L_ > 0 && Fx_ > 0 && dev_exp_total[0] > vram_exp_rem[0]) {
                const uint64_t up_st = row_bytes(T_MXFP4, L_) * (uint64_t) Fx_;
                const uint64_t dn_st = row_bytes(T_MXFP4, Fx_) * (uint64_t) L_;
                const uint64_t pair_b = up_st + dn_st;
                const uint64_t vram_slack = avail[0] > total_mand_est ? (avail[0] - total_mand_est) : 0;
                if (pair_b > 0 && vram_slack >= (uint64_t) (2u * std::max<uint32_t>(1u, k_)) * pair_b) {
                    int s = (int) std::min<uint64_t>(n_exp_, 32u);
                    if (vram_exp_rem[0] > 0) {
                        const int max_by_16th = (int) ((vram_exp_rem[0] / 16u) / pair_b);
                        s = std::min(s, std::max<int>((int) std::max<uint32_t>(1u, k_), max_by_16th));
                    } else {
                        const int max_by_16th = (int) ((vram_slack / 16u) / pair_b);
                        s = std::min(s, std::max<int>((int) std::max<uint32_t>(1u, k_), max_by_16th));
                    }
                    s = std::min<int>(s, (int) n_exp_);
                    const uint64_t sdma_b = (uint64_t) (2 * s) * pair_b + 2ull * (uint64_t) n_exp_ * sizeof(const uint8_t *) * 2ull;
                    if (vram_slack >= sdma_b) {
                        want_sdma_slots = s;
                        if (vram_exp_rem[0] >= sdma_b) { vram_exp_rem[0] -= sdma_b; }
                        else { vram_exp_rem[0] = 0; }
                    }
                }
            }
#endif

            // Host RAM budget for offloaded experts (no double-counting with shared APU memory)
            std::vector<uma_dev_plan> uma_plans(devs_.size());
            std::vector<uint64_t>     dev_planned(devs_.size(), 0);
            for (size_t d = 0; d < devs_.size(); ++d) {
                uma_plans[d]   = devs_[d].uma_plan;
                dev_planned[d] = (d == 0 ? gpu0_fixed : ws_margin_n) + std::min(dev_exp_total[d], vram_exp_rem[d]);
            }
            for (uint32_t il = 0; il < n_layer_; ++il) {
                dev_planned[(size_t) layer_dev_[il]] += layer_mand_cost[il];
                if (mixed_helper_ && m.layers[il].ffn == ffn_kind::moe && n_exp_ > 0 && mplan.layer_helper_exp[il] > 0) {
                    dev_planned[(size_t) helper_di_] +=
                        (uint64_t) mplan.layer_helper_exp[il] * (layer_exp_bytes[il] / (uint64_t) n_exp_);
                }
            }
            if (mixed_helper_ && mtp_ && m.layers[n_layer_].ffn == ffn_kind::moe && n_exp_ > 0 && mplan.mtp_helper_exp > 0) {
                dev_planned[(size_t) helper_di_] +=
                    (uint64_t) mplan.mtp_helper_exp * (mtp_exp_bytes / (uint64_t) n_exp_);
            }
            uint64_t ram_budget =
                uma_host_ram_budget(ram_total, ram_avail, uma_plans, dev_planned, opt.ram_gb, uma_headroom_ovr);
            if (opt.ram_gb < 0) {
                ram_budget = std::min(ram_budget, host_pin_limit_bytes());
            }
            if (exp_ram_pct >= 0) {
                const uint64_t pct_ram = mul_div_u64(total_exp_bytes, (uint64_t) exp_ram_pct, 100ull);
                ram_budget = std::min(ram_budget, pct_ram);
            }
#if defined(MAYA_USE_SYCL) && defined(_WIN32)
            // On Windows WDDM, duplicating 40+ GiB of mmap'd experts into private heap RAM
            // competes with the OS standby file cache and WDDM VRAM commit, causing pagefile
            // thrashing. Reading directly from the OS-cached mmap avoids double-buffering,
            // cuts load time ~20x, and delivers full PCIe H2D staging bandwidth.
            if (use_vram_stage_ && opt.ram_gb < 0 && exp_ram_pct < 0 && env_flag("MAYA_NC_SYCL_COPY_RAM") != 1) {
                ram_budget = 0;
            }
#endif
            uint64_t ram_exp_rem = ram_budget;

            // Even per-layer VRAM & RAM expert quota across MoE layers (keeps contiguous fast path when all fit).
            const uint64_t up_st_mxfp4 = row_bytes(T_MXFP4, L_) * (uint64_t) Fx_;
            const uint64_t dn_st_mxfp4 = row_bytes(T_MXFP4, Fx_) * (uint64_t) L_;
            const uint64_t pair_bytes_mxfp4 = up_st_mxfp4 + dn_st_mxfp4;
            std::vector<uint32_t> dev_moe_cnt(devs_.size(), 0);
            for (uint32_t il = 0; il < n_layer_; ++il) {
                if (m.layers[il].ffn == ffn_kind::moe) { ++dev_moe_cnt[(size_t) layer_dev_[il]]; }
            }
            const bool mtp_is_moe = mtp_ && m.layers[n_layer_].ffn == ffn_kind::moe;
            if (mtp_is_moe) { ++dev_moe_cnt[0]; }

            std::vector<uint32_t> layer_vram_q(n_layer_, n_exp_);
            uint32_t mtp_vram_q = n_exp_;
            if (pair_bytes_mxfp4 > 0 && n_exp_ > 0) {
                std::vector<uint32_t> dev_moe_seen(devs_.size(), 0);
                std::vector<uint64_t> dev_slots(devs_.size(), 0);
                for (size_t d = 0; d < devs_.size(); ++d) {
                    dev_slots[d] = vram_exp_rem[d] / pair_bytes_mxfp4;
                }
                auto quota_for = [&](int d) -> uint32_t {
                    const uint32_t cnt = dev_moe_cnt[(size_t) d];
                    if (cnt == 0) { return n_exp_; }
                    if (dev_slots[(size_t) d] >= (uint64_t) cnt * (uint64_t) n_exp_) { return n_exp_; }
                    const uint64_t base  = dev_slots[(size_t) d] / cnt;
                    const uint64_t extra = dev_slots[(size_t) d] % cnt;
                    const uint32_t idx   = dev_moe_seen[(size_t) d]++;
                    return (uint32_t) std::min<uint64_t>(n_exp_, base + (idx < extra ? 1ull : 0ull));
                };
                for (uint32_t il = 0; il < n_layer_; ++il) {
                    if (m.layers[il].ffn == ffn_kind::moe) { layer_vram_q[il] = quota_for(layer_dev_[il]); }
                }
                if (mtp_is_moe) { mtp_vram_q = quota_for(0); }
            }

            // Predict offloaded experts and pre-allocate SSD staging ring before Tier 1 RAM when SSD spill is expected.
            std::vector<bool> dev_has_offload(devs_.size(), false);
            std::vector<bool> dev_has_hybrid(devs_.size(), false);
            uint32_t n_offload_layers = 0;
            uint64_t total_offload_exps = 0;
            for (uint32_t il = 0; il < n_layer_; ++il) {
                if (m.layers[il].ffn == ffn_kind::moe && layer_vram_q[il] < n_exp_) {
                    const size_t d = (size_t) layer_dev_[il];
                    dev_has_offload[d] = true;
                    if (!devs_[d].uma_direct) {
                        if (layer_vram_q[il] > 0) { dev_has_hybrid[d] = true; }
                        ++n_offload_layers;
                        total_offload_exps += (uint64_t) (n_exp_ - layer_vram_q[il]);
                    }
                }
            }
            if (mtp_is_moe && mtp_vram_q < n_exp_) {
                dev_has_offload[0] = true;
                if (!devs_[0].uma_direct) {
                    if (mtp_vram_q > 0) { dev_has_hybrid[0] = true; }
                    ++n_offload_layers;
                    total_offload_exps += (uint64_t) (n_exp_ - mtp_vram_q);
                }
            }

            const int rids_slots = std::max<int>(batch_max_, pre_hip_batch_max) * (int) std::max<uint32_t>(1, k_);
            int ssd_slots  = std::min<int>(rids_slots, (int) std::max<uint32_t>(1, n_exp_));
#if defined(MAYA_USE_HIP)
            if (want_sdma_slots > 0) {
                ssd_slots = std::max<int>(ssd_slots, 2 * want_sdma_slots);
            }
#endif
            auto alloc_ssd_ring_for = [&](size_t di_idx) {
                DevCtx & d = devs_[di_idx];
                if (d.ssd_ring_up_h) { return; }
                cudaSetDevice(d.runtime);
                d.ssd_ring_slots = ssd_slots;
                d.ssd_ring_up_stride = up_st_mxfp4;
                d.ssd_ring_dn_stride = dn_st_mxfp4;
                d.ssd_slot_owner.assign((size_t) ssd_slots, -1);
                d.ssd_slot_used.assign((size_t) ssd_slots, 0);
                NCCK(cudaHostAlloc(&d.ssd_ring_up_h, (size_t) ssd_slots * up_st_mxfp4,
                                   cudaHostAllocMapped | cudaHostAllocPortable));
                NCCK(cudaHostAlloc(&d.ssd_ring_dn_h, (size_t) ssd_slots * dn_st_mxfp4,
                                   cudaHostAllocMapped | cudaHostAllocPortable));
                NCCK(cudaHostGetDevicePointer(&d.ssd_ring_up_d, d.ssd_ring_up_h, 0));
                NCCK(cudaHostGetDevicePointer(&d.ssd_ring_dn_d, d.ssd_ring_dn_h, 0));
                host_pinned_allocs_.push_back(d.ssd_ring_up_h);
                host_pinned_allocs_.push_back(d.ssd_ring_dn_h);
                ram_bytes_ += (uint64_t) ssd_slots * pair_bytes_mxfp4;
            };

            const uint64_t total_offload_bytes = total_offload_exps * pair_bytes_mxfp4;
            if (!use_vram_stage_ && !mixed_helper_ && total_offload_bytes > ram_exp_rem && pair_bytes_mxfp4 > 0) {
                uint64_t pre_ring_bytes = 0;
                for (size_t di_idx = 0; di_idx < devs_.size(); ++di_idx) {
                    if (!dev_has_offload[di_idx] || devs_[di_idx].uma_direct) { continue; }
                    alloc_ssd_ring_for(di_idx);
                    pre_ring_bytes += (uint64_t) ssd_slots * pair_bytes_mxfp4;
                }
                if (exp_ram_pct < 0 && ram_exp_rem >= pre_ring_bytes) {
                    ram_exp_rem -= pre_ring_bytes;
                }
            }

            // Even per-layer RAM expert quota across offloaded MoE layers.
            std::vector<uint32_t> layer_ram_q(n_layer_, n_exp_);
            uint32_t mtp_ram_q = n_exp_;
            if (n_offload_layers > 0 && pair_bytes_mxfp4 > 0) {
                const uint64_t total_ram_slots = ram_exp_rem / pair_bytes_mxfp4;
                if (total_ram_slots < total_offload_exps) {
                    const uint64_t base  = total_ram_slots / n_offload_layers;
                    const uint64_t extra = total_ram_slots % n_offload_layers;
                    uint32_t idx = 0;
                    for (uint32_t il = 0; il < n_layer_; ++il) {
                        if (m.layers[il].ffn == ffn_kind::moe && layer_vram_q[il] < n_exp_ &&
                            !devs_[(size_t) layer_dev_[il]].uma_direct) {
                            const uint32_t need = n_exp_ - layer_vram_q[il];
                            layer_ram_q[il] = (uint32_t) std::min<uint64_t>(need, base + (idx < extra ? 1ull : 0ull));
                            ++idx;
                        }
                    }
                    if (mtp_is_moe && mtp_vram_q < n_exp_ && !devs_[0].uma_direct) {
                        const uint32_t need = n_exp_ - mtp_vram_q;
                        mtp_ram_q = (uint32_t) std::min<uint64_t>(need, base + (idx < extra ? 1ull : 0ull));
                    }
                }
            }

            // Allocate hit-rate counters and 1-expert pinned swap scratch for hybrid VRAM/RAM/SSD devices.
            if (!use_vram_stage_ && !mixed_helper_) {
                for (size_t di_idx = 0; di_idx < devs_.size(); ++di_idx) {
                    DevCtx & d = devs_[di_idx];
                    if (dev_has_offload[di_idx]) {
                        cudaSetDevice(d.runtime);
                        NCCK(cudaMalloc(&d.d_exp_stats, 4u * sizeof(uint64_t)));
                        NCCK(cudaMemset(d.d_exp_stats, 0, 4u * sizeof(uint64_t)));
                        allocs_.emplace_back((int) di_idx, reinterpret_cast<uint8_t *>(d.d_exp_stats));
                    }
                    if (dev_has_hybrid[di_idx] && pair_bytes_mxfp4 > 0) {
                        cudaSetDevice(d.runtime);
                        NCCK(cudaHostAlloc(&d.swap_tmp_up_h, up_st_mxfp4, cudaHostAllocPortable));
                        NCCK(cudaHostAlloc(&d.swap_tmp_dn_h, dn_st_mxfp4, cudaHostAllocPortable));
                        host_pinned_allocs_.push_back(d.swap_tmp_up_h);
                        host_pinned_allocs_.push_back(d.swap_tmp_dn_h);
                        ram_bytes_ += pair_bytes_mxfp4;
                    }
                }
            }

            layers_.resize(n_layer_);
            for (uint32_t il = 0; il < n_layer_; ++il) {
                upload_pipeline_layer(m.layers[il], il, layer_dev_[il], layers_[il],
                                      vram_exp_rem, ram_exp_rem, layer_vram_q[il], layer_ram_q[il]);
            }
            if (mtp_) {
                upload_pipeline_layer(m.layers[n_layer_], n_layer_, 0, mtp_layer_,
                                      vram_exp_rem, ram_exp_rem, mtp_vram_q, mtp_ram_q);
            }
            uint64_t globals_vram = 0;
            upload_globals(globals_vram);
            uploaded_vram += globals_vram;
            total_model_bytes += globals_vram;
            if ((token_embd_on_host_ || token_embd_mapped_d_ != nullptr) && m.token_embd) {
                total_model_bytes += m.token_embd->nbytes;
            }
            any_ssd_ = any_ssd;
            if (any_host_stage) {
                const uint64_t up_st = row_bytes(T_MXFP4, L_) * (uint64_t) Fx_;
                const uint64_t dn_st = row_bytes(T_MXFP4, Fx_) * (uint64_t) L_;
                for (size_t di_idx = 0; di_idx < devs_.size(); ++di_idx) {
                    bool dev_needs = false;
                    for (const auto & l : layers_) {
                        if (l.di == (int) di_idx && l.has_host_stage) { dev_needs = true; break; }
                    }
                    if (mtp_ && di_idx == 0 && mtp_layer_.has_host_stage) { dev_needs = true; }
                    if (!dev_needs) { continue; }
                    DevCtx & d = devs_[di_idx];
                    cudaSetDevice(d.runtime);
                    const int s_raw = std::max<int>(want_stage_slots[di_idx], (int) std::max<uint32_t>(2u, 2u * std::max<uint32_t>(1u, k_)));
                    const int s = (s_raw & 1) ? (s_raw + 1) : s_raw;
                    d.dev_stage_slots = s;
                    d.dev_stage_up_stride = up_st;
                    d.dev_stage_dn_stride = dn_st;
                    NCCK(cudaMalloc(&d.dev_stage_up_d, (size_t) s * up_st));
                    NCCK(cudaMalloc(&d.dev_stage_dn_d, (size_t) s * dn_st));
                    allocs_.emplace_back((int) di_idx, d.dev_stage_up_d);
                    allocs_.emplace_back((int) di_idx, d.dev_stage_dn_d);
                    uploaded_vram += (uint64_t) s * (up_st + dn_st);
                }
                h_rids_.resize((size_t) rids_slots);
            } else if (any_ssd) {
                for (size_t di_idx = 0; di_idx < devs_.size(); ++di_idx) {
                    bool dev_needs = false;
                    for (const auto & l : layers_) {
                        if (l.di == (int) di_idx && l.has_ssd) { dev_needs = true; break; }
                    }
                    if (mtp_ && di_idx == 0 && mtp_layer_.has_ssd) { dev_needs = true; }
                    if (!dev_needs) { continue; }
                    alloc_ssd_ring_for(di_idx);
                }
                h_rids_.resize((size_t) rids_slots);
            }
            {
                uint32_t il = 0;
                while (il < n_layer_) {
                    const int di = layer_dev_[il];
                    uint32_t il1 = il + 1;
                    while (il1 < n_layer_ && layer_dev_[il1] == di) { ++il1; }
                    pipe_segs_.push_back({di, il, il1});
                    il = il1;
                }
            }
            bool any_hybrid = false;
            for (bool h : dev_has_hybrid) { if (h) { any_hybrid = true; break; } }
            const int promote_env = env_flag("MAYA_NC_EXP_PROMOTE");
            promote_enabled_ = !use_vram_stage_ && !mixed_helper_ && !cpu_moe_ && any_hybrid && (promote_env != 0);
        }
        weights_bytes_ = uploaded_vram;
        ram_bytes_ += ram_bytes_pinned;

        // Dynamically pick batch_max_ (up to 4096 on CUDA; capped to pre-reserved/512 on HIP/SYCL offload)
        // from actual remaining VRAM headroom across all devices using the exact pooled workspace footprint.
        auto align64 = [](size_t n) -> size_t { return (n + 63u) & ~size_t(63u); };
        auto dev_uses_moe_wmma = [&](size_t di_idx, int64_t fx_w) -> bool {
            if ((L_ % 32) != 0 || (fx_w % 32) != 0 || n_exp_ > 512) { return false; }
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
            return devs_[di_idx].has_wmma;
#elif defined(MAYA_USE_HIP) && defined(MAYA_HAS_WMMA) && MAYA_HAS_WMMA
            return !tp_ && !use_vram_stage_ && want_sdma_slots == 0 && devs_[di_idx].has_wmma &&
                   moe_wmma_enabled_ && (L_ % 256) == 0 && (fx_w % 256) == 0;
#else
            (void) di_idx;
            return false;
#endif
        };
        const bool ar_f16_plan = (env_flag("MAYA_NC_AR_F16") != 0);
        auto ws_bytes_for_dev = [&](size_t di_idx, int bm) -> uint64_t {
            const DevCtx & d   = devs_[di_idx];
            const int64_t g_w  = tp_ ? d.sh.g_n : G_;
            const int64_t gv_w = tp_ ? d.sh.gdp_v : GdpV_;
            const int64_t ch_w = tp_ ? (4 * d.sh.gdp_d + 3 * d.sh.gdp_v) : (int64_t) hp.gdp_channels();
            const int64_t h_w  = tp_ ? d.sh.h_n : H_;
            const int64_t fx_w = tp_ ? d.sh.fx_n : Fx_;
            const int64_t fd_w = tp_ ? d.sh.fd_n : (int64_t) Fdense_;
            const size_t qkv_sz     = (size_t) std::max<int64_t>({ch_w, h_w * D_, h_w * Vd_, 2 * E_, 1});
            const size_t buf_sz     = (size_t) std::max<int64_t>({fd_w, fx_w, (int64_t) k_ * L_, 1});
            const size_t q8_max_in  = (size_t) std::max<int64_t>({2 * E_, h_w * Vd_, fd_w, fx_w, L_,
                                                                  (int64_t) std::max<uint32_t>(1, k_) * fx_w, 128});
            const size_t x16_max_in = (size_t) std::max<int64_t>({2 * E_, h_w * Vd_, fd_w, fx_w, L_, 128});
            const bool   moe_wmma   = dev_uses_moe_wmma(di_idx, fx_w);
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
            const bool   slim_q8    = moe_wmma && !use_vram_stage_ && !mixed_helper_;
#else
            const bool   slim_q8    = false;
#endif
            const int    q8_cap     = slim_q8 ? std::min(bm, 32) : bm;
            const size_t exp_up_fl  = moe_wmma
                ? std::max<size_t>(((size_t) bm * std::max<uint32_t>(1, k_) * (size_t) fx_w + 1u) / 2u,
                                   (size_t) std::min(bm, 32) * std::max<uint32_t>(1, k_) * (size_t) fx_w)
                : (size_t) bm * std::max<uint32_t>(1, k_) * (size_t) fx_w;
            const size_t wy_fl  = (gdp_count_ > 0 && K_ == 128 && Vh_ <= 64)
                ? align64(std::min<size_t>((size_t) ((bm + kGdpWyCT - 1) / kGdpWyCT), (size_t) kGdpWyWaveChunks) *
                          (size_t) g_w * kGdpWyBlkFloats)
                : 0u;
            const size_t gdp_fl = align64((size_t) bm * qkv_sz) + align64((size_t) bm * (size_t) ch_w) +
                                  3u * align64((size_t) bm * (size_t) gv_w) +
                                  align64((size_t) bm * (size_t) std::max<int64_t>(g_w, 1)) +
                                  align64((size_t) bm * (size_t) (g_w * R_)) + wy_fl;
            const size_t sp_fl = align64((size_t) bm * qkv_sz) + align64((size_t) bm * E_) +
                                 align64((size_t) bm * (Ih_ * Id_)) + align64((size_t) bm * Id_) +
                                 align64((size_t) bm * Ih_) + align64((size_t) bm * Id_) +
                                 align64((size_t) bm * D_) + align64((size_t) bm * Vd_) +
                                 align64((size_t) bm * (size_t) (h_w * Vd_));
            const size_t moe_base = align64((size_t) bm * buf_sz) + 2u * align64((size_t) bm * L_);
            const size_t moe_c1   = align64(exp_up_fl) + align64((size_t) bm * L_) +
                                    align64((size_t) bm * n_exp_) +
                                    3u * align64((size_t) bm * std::max<uint32_t>(1, k_));
            const size_t moe_c2   = align64((size_t) bm * E_);
            const size_t scr_fl   = std::max({gdp_fl, sp_fl, moe_base + std::max(moe_c1, moe_c2)});
            const size_t x16_fl   = (size_t) bm * ((x16_max_in + 1u) / 2u);
            const size_t dma_el   = tp_ ? (size_t) bm * (size_t) std::max<int64_t>({L_ + E_, E_, 1}) : 0u;
            const size_t dma_fl   = ((dma_el + 3u) / 4u) * 2u;
            const size_t helper_fl = mixed_helper_
                ? (size_t) bm * (size_t) std::max<int64_t>(1, 2 * L_ + 4 * (int64_t) std::max<uint32_t>(1, k_))
                : 0u;
            const size_t ded_fl   = (size_t) bm * (size_t) (S_ + 4u + (S_ < 2u ? 1u : 0u)) * (size_t) E_ +
                                    std::max(x16_fl, dma_fl) + scr_fl + helper_fl +
                                    (size_t) q8_cap * (q8_max_in / 4u + q8_max_in / 32u) +
                                    (size_t) bm * 2u + ((dma_el + 255u) / 256u);
            const uint64_t idx_row_b = (uint64_t) n_ctx_ * sizeof(float) + (uint64_t) topk_ * sizeof(int32_t);
            const int idx_b_lim   = (bm > kBatchMax && n_ctx_ > 0)
                ? std::min<int>(bm, (int) std::min<uint64_t>(64ull, std::max<uint64_t>(1ull, (32ull << 20) / std::max<uint64_t>(1ull, idx_row_b))))
                : 1;
            const int idx_cap     = std::max<int>(
                (n_ctx_ <= 262144) ? (bm >= 512 ? 32 : (bm >= 256 ? 16 : kVerifyWindow)) : 1,
                idx_b_lim);
            const int mqa_cap     = (bm >= 256) ? 64 : kVerifyWindow;
            const size_t sc_str   = (size_t) ((n_ctx_ + 3u) & ~3u);
            const size_t attn_fl  = (size_t) idx_cap * sc_str + (size_t) (h_w * topk_) +
                                    (size_t) std::max(idx_cap, kVerifyWindow) * (size_t) topk_ +
                                    (size_t) mqa_cap * (size_t) h_w * (size_t) kMqaSplits * ((size_t) Vd_ + 2u);
            const size_t log_fl   = tp_ ? (size_t) kVerifyWindow * (size_t) d.sh.v_n
                                        : (di_idx == 0 ? (size_t) kVerifyWindow * hp.n_vocab : 1u);
            const uint64_t ar_f4_est = (((uint64_t) bm * (uint64_t) std::max<int64_t>({S_ * E_, L_ + E_, 1}) + 3ull) / 4ull);
            const uint64_t ar_es_est = (uint64_t) (ar_f16_plan ? sizeof(uint2) : sizeof(float4));
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
            const bool ar_push_plan = (tp_ && tp_n_ <= kMaxP2pMesh && env_flag("MAYA_NC_AR_P2P") != 0 && env_flag("MAYA_NC_AR_PUSH") != 0);
            const uint64_t ar_vram_b = ar_push_plan
                ? (2ull * (uint64_t) kArSlots * ar_f4_est * ar_es_est + (1ull << 20))
                : ((tp_ && di_idx == 0) ? ((uint64_t) (tp_n_ + 1) * (uint64_t) kArSlots * ar_f4_est * ar_es_est) : 0ull);
#else
            const uint64_t ar_vram_b = (tp_ && di_idx == 0)
                ? ((uint64_t) (tp_n_ + 1) * (uint64_t) kArSlots * ar_f4_est * ar_es_est)
                : 0ull;
#endif
            return (uint64_t) (ded_fl + attn_fl + log_fl) * sizeof(float) + ar_vram_b + (16ull << 20);
        };
        if (!mixed_helper_) {
#if defined(MAYA_USE_HIP)
            if (pre_hip_batch_max > kBatchMax && !tp_ && !use_vram_stage_) {
                batch_max_ = pre_hip_batch_max;
            } else
#endif
            {
                std::vector<uint32_t> sp_on_dev(devs_.size(), 0);
                std::vector<uint32_t> gdp_on_dev(devs_.size(), 0);
                for (uint32_t il = 0; il < n_layer_; ++il) {
                    if (tp_) {
                        for (size_t d = 0; d < devs_.size(); ++d) {
                            if (hp.head_count_kv[il] > 0) { ++sp_on_dev[d]; }
                            else { ++gdp_on_dev[d]; }
                        }
                    } else {
                        const size_t d = (size_t) layer_dev_[il];
                        if (hp.head_count_kv[il] > 0) { ++sp_on_dev[d]; }
                        else { ++gdp_on_dev[d]; }
                    }
                }
                if (mtp_) {
                    if (tp_) {
                        for (size_t d = 0; d < devs_.size(); ++d) { ++sp_on_dev[d]; }
                    } else {
                        ++sp_on_dev[0];
                    }
                }
                const uint64_t safety  = 160ull << 20;
                std::vector<uint64_t> dev_avail(devs_.size(), 0);
                for (size_t di_idx = 0; di_idx < devs_.size(); ++di_idx) {
                    cudaSetDevice(devs_[di_idx].runtime);
                    const uint64_t kv_need = (uint64_t) sp_on_dev[di_idx] * kv_state_bytes;
                    const uint64_t vw_need = (uint64_t) kVerifyWindow * (uint64_t) gdp_on_dev[di_idx] *
                                             ((uint64_t) (3 * (int64_t) hp.gdp_channels() + G_ * Vh_ * K_) * sizeof(float)) /
                                             (uint64_t) std::max<int>(1, tp_ ? tp_n_ : 1);
                    const uint64_t need = kv_need + vw_need + safety;
                    size_t f = 0, t = 0;
                    if (devs_[di_idx].integrated) {
                        const uint64_t used_uma = uploaded_vram + uma_direct_bytes_;
                        const uint64_t free_eff = (devs_[di_idx].budget > used_uma) ? (devs_[di_idx].budget - used_uma) : 0;
                        dev_avail[di_idx] = (free_eff > need) ? (free_eff - need) : 0;
                    } else if (cudaMemGetInfo(&f, &t) == cudaSuccess) {
                        const uint64_t free_eff = (uint64_t) f;
                        dev_avail[di_idx] = (free_eff > need) ? (free_eff - need) : 0;
                    }
                }
                if (any_ssd_) {
                    batch_max_ = 64;
                } else {
                    batch_max_ = 64;
#if defined(MAYA_USE_SYCL)
                    const int bm_cap = 2048;
#elif defined(MAYA_USE_HIP)
                    const int bm_cap = (devs_.size() == 1 && devs_[0].uma_direct)
                        ? 2048
                        : (devs_[0].integrated ? 512 : 1024);
#else
                    const int bm_cap = (any_ram_ && cpu_moe_) ? 2048 : 4096;
#endif
                    const int cands[] = {4096, 2048, 1024, 512, 256, 128, 64};
                    for (int bm : cands) {
                        if (bm > bm_cap) { continue; }
                        bool fits = true;
                        for (size_t di_idx = 0; di_idx < devs_.size(); ++di_idx) {
                            if (ws_bytes_for_dev(di_idx, bm) > dev_avail[di_idx]) { fits = false; break; }
                        }
                        if (fits) { batch_max_ = bm; break; }
                    }
                }
                if (const char * bm_env = std::getenv("MAYA_NC_BATCH_MAX")) {
                    const int v = std::atoi(bm_env);
                    if (v >= 16 && v <= 4096) { batch_max_ = v; }
                }
            }
        }
#if defined(MAYA_USE_SYCL)
        if (!tp_ && !mixed_helper_) {
            batch_max_ = (E_ >= 2048) ? 2048 : kBatchMax;
            if (const char * bm_env = std::getenv("MAYA_NC_BATCH_MAX")) {
                const int bm = std::atoi(bm_env);
                if (bm >= kBatchMax && bm <= 2048) { batch_max_ = bm; }
            }
            wave_pair_cap_ = std::max<int>(2048, batch_max_);
        }
#endif
        if (!h_rids_.empty()) {
            h_rids_.resize((size_t) batch_max_ * std::max<uint32_t>(1, k_));
        }
#if defined(MAYA_USE_HIP)
        if (want_sdma_slots > 0 && !tp_ && !mixed_helper_ && !use_vram_stage_ && !cpu_moe_ && devs_.size() == 1 &&
            !devs_[0].integrated && !devs_[0].uma_direct && (exp_ram_cnt > 0 || exp_ssd_cnt > 0)) {
            if (L_ > 0 && Fx_ > 0) {
                DevCtx & d = devs_[0];
                const uint64_t up_st = row_bytes(T_MXFP4, L_) * (uint64_t) Fx_;
                const uint64_t dn_st = row_bytes(T_MXFP4, Fx_) * (uint64_t) L_;
                const int s = want_sdma_slots;
                if (s > 0 && up_st > 0 && dn_st > 0) {
                    cudaSetDevice(d.runtime);
                    d.sdma_slots = s;
                    d.sdma_up_stride = up_st;
                    d.sdma_dn_stride = dn_st;
                    NCCK(cudaStreamCreateWithFlags(&d.copy_stream, cudaStreamNonBlocking));
                    NCCK(cudaEventCreateWithFlags(&d.ev_rids_ready, cudaEventDisableTiming));
                    NCCK(cudaEventCreateWithFlags(&d.ev_rids_done, cudaEventDisableTiming));
                    NCCK(cudaEventCreateWithFlags(&d.ev_vram_meta_done, cudaEventDisableTiming));
                    const size_t tbytes = (size_t) n_exp_ * sizeof(const uint8_t *);
                    for (int b = 0; b < 2; ++b) {
                        NCCK(cudaEventCreateWithFlags(&d.ev_copy_done[b], cudaEventDisableTiming));
                        NCCK(cudaEventCreateWithFlags(&d.ev_comp_done[b], cudaEventDisableTiming));
                        NCCK(cudaMalloc(&d.sdma_up_d[b], (size_t) s * up_st));
                        NCCK(cudaMalloc(&d.sdma_dn_d[b], (size_t) s * dn_st));
                        NCCK(cudaMalloc(reinterpret_cast<void **>(&d.sdma_up_tbl_d[b]), tbytes));
                        NCCK(cudaMalloc(reinterpret_cast<void **>(&d.sdma_dn_tbl_d[b]), tbytes));
                        allocs_.emplace_back(0, d.sdma_up_d[b]);
                        allocs_.emplace_back(0, d.sdma_dn_d[b]);
                        allocs_.emplace_back(0, reinterpret_cast<uint8_t *>(const_cast<const uint8_t **>(d.sdma_up_tbl_d[b])));
                        allocs_.emplace_back(0, reinterpret_cast<uint8_t *>(const_cast<const uint8_t **>(d.sdma_dn_tbl_d[b])));
                        NCCK(cudaHostAlloc(reinterpret_cast<void **>(&d.sdma_up_tbl_h[b]), tbytes, cudaHostAllocPortable));
                        NCCK(cudaHostAlloc(reinterpret_cast<void **>(&d.sdma_dn_tbl_h[b]), tbytes, cudaHostAllocPortable));
                        host_pinned_allocs_.push_back(d.sdma_up_tbl_h[b]);
                        host_pinned_allocs_.push_back(d.sdma_dn_tbl_h[b]);
                        weights_bytes_ += (uint64_t) s * (up_st + dn_st) + 2u * tbytes;
                    }
                    const size_t max_pairs = (size_t) batch_max_ * std::max<uint32_t>(1, k_);
                    NCCK(cudaHostAlloc(&d.sdma_rids_h, max_pairs * sizeof(int32_t), cudaHostAllocPortable));
                    host_pinned_allocs_.push_back(d.sdma_rids_h);
                    for (int h = 0; h < 3; ++h) {
                        NCCK(cudaHostAlloc(&d.sdma_wave_uniq_h[h], (size_t) std::max<uint32_t>(1, n_exp_) * sizeof(int32_t), cudaHostAllocPortable));
                        NCCK(cudaHostAlloc(&d.sdma_wave_off_h[h], ((size_t) std::max<uint32_t>(1, n_exp_) + 1u) * sizeof(int32_t), cudaHostAllocPortable));
                        NCCK(cudaHostAlloc(&d.sdma_wave_pairs_h[h], max_pairs * sizeof(int32_t), cudaHostAllocPortable));
                        NCCK(cudaHostAlloc(&d.sdma_wave_n_uniq_h[h], sizeof(int32_t), cudaHostAllocPortable));
                        host_pinned_allocs_.push_back(d.sdma_wave_uniq_h[h]);
                        host_pinned_allocs_.push_back(d.sdma_wave_off_h[h]);
                        host_pinned_allocs_.push_back(d.sdma_wave_pairs_h[h]);
                        host_pinned_allocs_.push_back(d.sdma_wave_n_uniq_h[h]);
                    }
                    if (any_ssd && d.ssd_ring_slots < 2 * s) {
                        d.sdma_slots = std::min<int>(d.sdma_slots, std::max<int>(1, d.ssd_ring_slots / 2));
                    }
                }
            }
        }
#endif
        idx_batch_max_ = 1;
        if (batch_max_ > kBatchMax && n_ctx_ > 0) {
            const uint64_t row_b = (uint64_t) n_ctx_ * sizeof(float) + (uint64_t) topk_ * sizeof(int32_t);
#if defined(MAYA_USE_SYCL)
            const uint64_t cap_b = 16ull << 20;
#else
            const uint64_t cap_b = 32ull << 20;  // cap extra batched-indexer scratch at 32 MiB
#endif
            const int max_b = (int) std::min<uint64_t>(64ull, std::max<uint64_t>(1ull, cap_b / std::max<uint64_t>(1ull, row_b)));
            idx_batch_max_ = std::min<int>(batch_max_, max_b);
        }
#if defined(MAYA_USE_HIP)
        const unsigned int tp_mapped_flags = cudaHostAllocMapped | cudaHostAllocPortable | hipHostMallocCoherent;
#else
        const unsigned int tp_mapped_flags = cudaHostAllocMapped | cudaHostAllocPortable;
#endif
#if defined(MAYA_USE_SYCL)
        if (any_host_stage) {
            const size_t max_pairs = (size_t) batch_max_ * (size_t) std::max<uint32_t>(1u, k_);
            if (h_rids_.size() < max_pairs) { h_rids_.resize(max_pairs); }
            for (size_t di_idx = 0; di_idx < devs_.size(); ++di_idx) {
                DevCtx & d = devs_[di_idx];
                if (d.dev_stage_slots <= 0) { continue; }
                cudaSetDevice(d.runtime);
                NCCK(cudaStreamCreateWithFlags(&d.copy_stream, cudaStreamNonBlocking));
                NCCK(cudaEventCreateWithFlags(&d.ev_rids_ready, cudaEventDisableTiming));
                d.stage_bank_slots = std::max(1, d.dev_stage_slots / 2);
                NCCK(cudaMallocHost(&d.h_rids_pin, max_pairs * sizeof(int32_t)));
                host_pinned_allocs_.push_back(d.h_rids_pin);
                const size_t tbl_b = (size_t) std::max<uint32_t>(1u, n_exp_) * sizeof(const uint8_t *);
                const size_t uniq_b = (size_t) std::max<uint32_t>(1u, n_exp_) * sizeof(int32_t);
                const size_t off_b = (size_t) (std::max<uint32_t>(1u, n_exp_) + 1u) * sizeof(int32_t);
                const size_t pairs_b = max_pairs * sizeof(int32_t);
                for (int b = 0; b < 2; ++b) {
                    NCCK(cudaEventCreateWithFlags(&d.ev_copy_done[b], cudaEventDisableTiming));
                    NCCK(cudaEventCreateWithFlags(&d.ev_comp_done[b], cudaEventDisableTiming));
                    NCCK(cudaMallocHost(&d.h_up_tbl_pin[b], tbl_b));
                    NCCK(cudaMallocHost(&d.h_dn_tbl_pin[b], tbl_b));
                    NCCK(cudaMallocHost(&d.h_vram_up_tbl_pin[b], tbl_b));
                    NCCK(cudaMallocHost(&d.h_vram_dn_tbl_pin[b], tbl_b));
                    NCCK(cudaMallocHost(&d.h_wave_uniq[b], uniq_b));
                    NCCK(cudaMallocHost(&d.h_wave_off[b], off_b));
                    NCCK(cudaMallocHost(&d.h_wave_pairs[b], pairs_b));
                    NCCK(cudaMallocHost(&d.h_wave_nuniq[b], sizeof(int32_t)));
                    host_pinned_allocs_.push_back(d.h_up_tbl_pin[b]);
                    host_pinned_allocs_.push_back(d.h_dn_tbl_pin[b]);
                    host_pinned_allocs_.push_back(d.h_vram_up_tbl_pin[b]);
                    host_pinned_allocs_.push_back(d.h_vram_dn_tbl_pin[b]);
                    host_pinned_allocs_.push_back(d.h_wave_uniq[b]);
                    host_pinned_allocs_.push_back(d.h_wave_off[b]);
                    host_pinned_allocs_.push_back(d.h_wave_pairs[b]);
                    host_pinned_allocs_.push_back(d.h_wave_nuniq[b]);
                    NCCK(cudaMalloc(&d.d_wave_up_tbl[b], tbl_b));
                    NCCK(cudaMalloc(&d.d_wave_dn_tbl[b], tbl_b));
                    NCCK(cudaMalloc(&d.d_wave_uniq[b], uniq_b));
                    NCCK(cudaMalloc(&d.d_wave_off[b], off_b));
                    NCCK(cudaMalloc(&d.d_wave_pairs[b], pairs_b));
                    NCCK(cudaMalloc(&d.d_wave_nuniq[b], sizeof(int32_t)));
                    allocs_.emplace_back((int) di_idx, reinterpret_cast<uint8_t *>(d.d_wave_up_tbl[b]));
                    allocs_.emplace_back((int) di_idx, reinterpret_cast<uint8_t *>(d.d_wave_dn_tbl[b]));
                    allocs_.emplace_back((int) di_idx, reinterpret_cast<uint8_t *>(d.d_wave_uniq[b]));
                    allocs_.emplace_back((int) di_idx, reinterpret_cast<uint8_t *>(d.d_wave_off[b]));
                    allocs_.emplace_back((int) di_idx, reinterpret_cast<uint8_t *>(d.d_wave_pairs[b]));
                    allocs_.emplace_back((int) di_idx, reinterpret_cast<uint8_t *>(d.d_wave_nuniq[b]));
#if !defined(_WIN32)
                    if (any_ssd && d.dev_stage_up_stride > 0 && d.dev_stage_dn_stride > 0) {
                        const size_t t2_ub = (size_t) d.stage_bank_slots * (size_t) d.dev_stage_up_stride;
                        const size_t t2_db = (size_t) d.stage_bank_slots * (size_t) d.dev_stage_dn_stride;
                        if (cudaMallocHost(&d.h_tier2_up[b], t2_ub) == cudaSuccess &&
                            cudaMallocHost(&d.h_tier2_dn[b], t2_db) == cudaSuccess) {
                            host_pinned_allocs_.push_back(d.h_tier2_up[b]);
                            host_pinned_allocs_.push_back(d.h_tier2_dn[b]);
                        } else {
                            if (d.h_tier2_up[b]) { cudaFreeHost(d.h_tier2_up[b]); d.h_tier2_up[b] = nullptr; }
                            if (d.h_tier2_dn[b]) { cudaFreeHost(d.h_tier2_dn[b]); d.h_tier2_dn[b] = nullptr; }
                        }
                    }
#endif
                }
            }
        }
#endif
        // workspaces per device (sized to each device's shard in TP mode + phase-pooled scratch arena to save VRAM)
        for (size_t di_idx = 0; di_idx < devs_.size(); ++di_idx) {
            DevCtx & d = devs_[di_idx];
            const int64_t g_w   = tp_ ? d.sh.g_n : G_;
            const int64_t gv_w  = tp_ ? d.sh.gdp_v : GdpV_;
            const int64_t ch_w  = tp_ ? (4 * d.sh.gdp_d + 3 * d.sh.gdp_v) : (int64_t) hp.gdp_channels();
            const int64_t h_w   = tp_ ? d.sh.h_n : H_;
            const int64_t fx_w  = tp_ ? d.sh.fx_n : Fx_;
            const int64_t fd_w  = tp_ ? d.sh.fd_n : (int64_t) Fdense_;
            const size_t qkv_sz = (size_t) std::max<int64_t>({ch_w, h_w * D_, h_w * Vd_, 2 * E_, 1});
            const size_t buf_sz = (size_t) std::max<int64_t>({fd_w, fx_w, (int64_t) k_ * L_, 1});
            const size_t q8_max_in = (size_t) std::max<int64_t>({2 * E_, h_w * Vd_, fd_w, fx_w, L_,
                                                                (int64_t) std::max<uint32_t>(1, k_) * fx_w, 128});
            const size_t x16_max_in = (size_t) std::max<int64_t>({2 * E_, h_w * Vd_, fd_w, fx_w, L_, 128});
            const bool moe_wmma     = dev_uses_moe_wmma(di_idx, fx_w);
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
            const bool slim_q8      = moe_wmma && !use_vram_stage_ && !mixed_helper_;
#else
            const bool slim_q8      = false;
#endif
            const int q8_batch_cap  = slim_q8 ? std::min(batch_max_, 32) : batch_max_;
#if defined(MAYA_USE_HIP)
            const int lat_q8_cap    = (d.sdma_slots > 0) ? batch_max_ : 1;
#else
            const int lat_q8_cap    = 1;
#endif
            const size_t exp_up_fl  = moe_wmma
                ? std::max<size_t>(((size_t) batch_max_ * std::max<uint32_t>(1, k_) * (size_t) fx_w + 1u) / 2u,
                                   (size_t) std::min(batch_max_, 32) * std::max<uint32_t>(1, k_) * (size_t) fx_w)
                : (size_t) batch_max_ * std::max<uint32_t>(1, k_) * (size_t) fx_w;
            cudaSetDevice(d.runtime);
            Workspace & w = d.ws;
#if defined(MAYA_USE_SYCL)
            w.streams = w.take((size_t) batch_max_ * S_ * E_);
            w.x = w.take((size_t) batch_max_ * E_);
            w.shortcut = w.take((size_t) batch_max_ * E_);
            w.mixer = w.take((size_t) batch_max_ * E_);
            w.ffn_in = w.take((size_t) batch_max_ * E_);
            w.ffn_out = w.take((size_t) batch_max_ * E_);
            w.hidden = w.ffn_in;
            w.final_mixed = w.take((size_t) batch_max_ * E_);
            const size_t exp_up_sz = (size_t) std::max<int>(wave_pair_cap_, batch_max_) * (size_t) std::max<int64_t>(Fx_, 1);
            const size_t slab1_sz = std::max(
                (size_t) batch_max_ * (qkv_sz + (size_t) hp.gdp_channels()),
                exp_up_sz + (size_t) batch_max_ * buf_sz);
            float * slab1 = w.take(slab1_sz);
            w.qkv = slab1;
            w.conv = slab1 + (size_t) batch_max_ * qkv_sz;
            w.exp_up = slab1;
            w.buf_a = slab1 + exp_up_sz;
            const size_t slab2_sz = std::max(
                (size_t) batch_max_ * (size_t) (3 * GdpV_),
                (size_t) batch_max_ * (size_t) (Ih_ * Id_ + H_ * Vd_));
            float * slab2 = w.take(slab2_sz);
            w.gate = slab2;
            w.o_all = slab2 + (size_t) batch_max_ * GdpV_;
            w.onorm = slab2 + (size_t) batch_max_ * (2 * GdpV_);
            w.decay = w.take((size_t) batch_max_ * std::max<int64_t>(G_, 1));
            w.beta = w.take((size_t) batch_max_ * (G_ * R_));
            w.qin = w.ffn_in;
            w.idx_q = slab2;
            w.idx_k_raw = w.take((size_t) batch_max_ * Id_);
            w.idx_w = w.take((size_t) batch_max_ * Ih_);
            w.idx_k_norm = w.take((size_t) batch_max_ * Id_);
            w.k = w.take((size_t) batch_max_ * D_);
            w.v = w.take((size_t) batch_max_ * Vd_);
            w.attn_out = slab2 + (size_t) batch_max_ * (Ih_ * Id_);
            w.routed = w.take((size_t) batch_max_ * L_);
            w.routed_norm = w.take((size_t) batch_max_ * L_);
            w.latent = w.take((size_t) batch_max_ * L_);
            w.routed_out = w.mixer;
            w.router_logits = w.take((size_t) batch_max_ * n_exp_);
            w.router_wts = w.take((size_t) batch_max_ * std::max<uint32_t>(1, k_));
            w.router_ids = w.take_i((size_t) batch_max_ * std::max<uint32_t>(1, k_));
            w.moe_sorted_pairs = w.take_i((size_t) batch_max_ * std::max<uint32_t>(1, k_));
            if (gdp_count_ > 0 && K_ == 128 && Vh_ <= 64) {
                const size_t nch_max = std::min<size_t>((size_t) ((batch_max_ + kGdpWyCT - 1) / kGdpWyCT),
                                                        (size_t) kGdpWyWaveChunks);
                const size_t wy_need = nch_max * (size_t) g_w * kGdpWyBlkFloats;
                w.gdp_wy       = w.take(wy_need);
                w.gdp_wy_elems = wy_need;
            }
#else
            // Persistent across phases within a layer / step
            w.streams     = w.take((size_t) batch_max_ * S_ * E_);
            w.x           = w.take((size_t) batch_max_ * E_);
            w.shortcut    = w.take((size_t) batch_max_ * E_);
            w.ffn_in      = w.take((size_t) batch_max_ * E_);
            // mixer, ffn_out, and hidden have strictly disjoint lifetimes
            w.mixer       = w.take((size_t) batch_max_ * E_);
            w.ffn_out     = w.mixer;
            w.hidden      = w.mixer;
            // final_mixed is only used in MTP where streams[0..batch_max_*E_) holds h_in
            w.final_mixed = (S_ >= 2u) ? (w.streams + (size_t) batch_max_ * E_)
                                       : w.take((size_t) batch_max_ * E_);

            // Phase-pooled scratch arena shared across mutually exclusive GDP, Sparse Attn, and FFN/MoE phases
            size_t off = 0;
            const size_t o_qkv   = off; off += align64((size_t) batch_max_ * qkv_sz);
            const size_t o_conv  = off; off += align64((size_t) batch_max_ * (size_t) ch_w);
            const size_t o_gate  = off; off += align64((size_t) batch_max_ * (size_t) gv_w);
            const size_t o_oall  = off; off += align64((size_t) batch_max_ * (size_t) gv_w);
            const size_t o_onorm = off; off += align64((size_t) batch_max_ * (size_t) gv_w);
            const size_t o_decay = off; off += align64((size_t) batch_max_ * (size_t) std::max<int64_t>(g_w, 1));
            const size_t o_beta  = off; off += align64((size_t) batch_max_ * (size_t) (g_w * R_));
            const size_t o_gdp_wy = off;
            size_t wy_need = 0;
            if (gdp_count_ > 0 && K_ == 128 && Vh_ <= 64) {
                const size_t nch_max = std::min<size_t>((size_t) ((batch_max_ + kGdpWyCT - 1) / kGdpWyCT),
                                                        (size_t) kGdpWyWaveChunks);
                wy_need = nch_max * (size_t) g_w * kGdpWyBlkFloats;
                off += align64(wy_need);
            }
            const size_t gdp_end = off;

            off = align64((size_t) batch_max_ * qkv_sz);  // qkv at offset 0 for Sparse Attn + MTP too
            const size_t o_qin      = off; off += align64((size_t) batch_max_ * E_);
            const size_t o_idx_q    = off; off += align64((size_t) batch_max_ * (Ih_ * Id_));
            const size_t o_idx_kraw = off; off += align64((size_t) batch_max_ * Id_);
            const size_t o_idx_w    = off; off += align64((size_t) batch_max_ * Ih_);
            const size_t o_idx_knrm = off; off += align64((size_t) batch_max_ * Id_);
            const size_t o_k        = off; off += align64((size_t) batch_max_ * D_);
            const size_t o_v        = off; off += align64((size_t) batch_max_ * Vd_);
            const size_t o_attn_out = off; off += align64((size_t) batch_max_ * (size_t) (h_w * Vd_));
            const size_t sp_end     = off;

            off = 0;
            const size_t o_buf_a   = off; off += align64((size_t) batch_max_ * buf_sz);
            const size_t o_routed  = off; off += align64((size_t) batch_max_ * L_);
            const size_t o_rnrm    = off; off += align64((size_t) batch_max_ * L_);
            const size_t moe_split = off;
            // Sub-phase C1 (routing + routed experts) vs C2 (post-reduce routed_out) are strictly disjoint
            const size_t o_exp_up  = off; off += align64(exp_up_fl);
            const size_t o_latent  = off; off += align64((size_t) batch_max_ * L_);
            const size_t o_rlog    = off; off += align64((size_t) batch_max_ * n_exp_);
            const size_t o_rwts    = off; off += align64((size_t) batch_max_ * std::max<uint32_t>(1, k_));
            const size_t o_rids    = off; off += align64((size_t) batch_max_ * std::max<uint32_t>(1, k_));
            const size_t o_mpairs  = off; off += align64((size_t) batch_max_ * std::max<uint32_t>(1, k_));
            const size_t c1_end    = off;
            const size_t o_rout    = moe_split;
            const size_t c2_end    = moe_split + align64((size_t) batch_max_ * E_);
            const size_t moe_end   = std::max(c1_end, c2_end);

            float * scratch   = w.take(std::max({gdp_end, sp_end, moe_end}));
            w.qkv             = scratch + o_qkv;
            w.conv            = scratch + o_conv;
            w.gate            = scratch + o_gate;
            w.o_all           = scratch + o_oall;
            w.onorm           = scratch + o_onorm;
            w.decay           = scratch + o_decay;
            w.beta            = scratch + o_beta;
            w.gdp_wy          = (wy_need > 0) ? (scratch + o_gdp_wy) : nullptr;
            w.gdp_wy_elems    = wy_need;
            w.qin             = scratch + o_qin;
            w.idx_q           = scratch + o_idx_q;
            w.idx_k_raw       = scratch + o_idx_kraw;
            w.idx_w           = scratch + o_idx_w;
            w.idx_k_norm      = scratch + o_idx_knrm;
            w.k               = scratch + o_k;
            w.v               = scratch + o_v;
            w.attn_out        = scratch + o_attn_out;
            w.buf_a           = scratch + o_buf_a;
            w.routed          = scratch + o_routed;
            w.routed_norm     = scratch + o_rnrm;
            w.exp_up          = scratch + o_exp_up;
            w.router_logits   = scratch + o_rlog;
            w.moe_sorted_pairs = reinterpret_cast<int32_t *>(scratch + o_mpairs);
            w.routed_out      = scratch + o_rout;
            if (mixed_helper_) {
                // With mixed_overlap_, dispatch_moe_router_and_helper runs before GDP/Sparse and
                // finish_helper_moe consumes latent/router_ids/router_wts after the mixer phase.
                w.latent      = w.take((size_t) batch_max_ * L_);
                w.router_wts  = w.take((size_t) batch_max_ * std::max<uint32_t>(1, k_));
                w.router_ids  = w.take_i((size_t) batch_max_ * std::max<uint32_t>(1, k_));
            } else {
                w.latent      = scratch + o_latent;
                w.router_wts  = scratch + o_rwts;
                w.router_ids  = reinterpret_cast<int32_t *>(scratch + o_rids);
            }
#endif
            w.moe_uniq_eids = w.take_i((size_t) std::max<uint32_t>(1, n_exp_));
            w.moe_exp_off = w.take_i((size_t) std::max<uint32_t>(1, n_exp_) + 1u);
            w.moe_n_uniq = w.take_i(1);
            w.d_tokens = w.take_i((size_t) batch_max_);
            w.argmax_buf = w.take_i((size_t) kVerifyWindow);
            w.d_pos0 = reinterpret_cast<int64_t *>(w.take_i(2));
            w.d_seq  = reinterpret_cast<uint32_t *>(w.take_i(1));
#if defined(MAYA_USE_SYCL)
            const size_t q8_dense_in = (size_t) std::max<int64_t>({2 * E_, h_w * Vd_, fd_w, fx_w, L_, 128});
            const size_t xq_elems = std::max(
                (size_t) batch_max_ * (q8_dense_in / 4u),
                (size_t) std::max<int>(wave_pair_cap_, batch_max_) * ((size_t) std::max<int64_t>(Fx_, 128) / 4u));
            const size_t xd_elems = std::max(
                (size_t) batch_max_ * (q8_dense_in / 32u),
                (size_t) std::max<int>(wave_pair_cap_, batch_max_) * ((size_t) std::max<int64_t>(Fx_, 128) / 32u));
            w.xq = w.take_i(xq_elems);
            w.xd = w.take(xd_elems);
            w.lat_xq = w.take_i((size_t) lat_q8_cap * std::max<size_t>(1u, (size_t) L_ / 4u));
            w.lat_xd = w.take((size_t) lat_q8_cap * std::max<size_t>(1u, (size_t) L_ / 32u));
#else
            w.xq = w.take_i((size_t) q8_batch_cap * (q8_max_in / 4u));
            w.lat_xq = w.take_i((size_t) lat_q8_cap * std::max<size_t>(1u, (size_t) L_ / 4u));
            if (mixed_helper_) {
                w.helper_req = reinterpret_cast<uint32_t *>(w.take_i(
                    (size_t) batch_max_ * (size_t) std::max<int64_t>(1, L_ + 2 * (int64_t) std::max<uint32_t>(1, k_))));
            }
            w.xd = w.take((size_t) q8_batch_cap * (q8_max_in / 32u));
            w.lat_xd = w.take((size_t) lat_q8_cap * std::max<size_t>(1u, (size_t) L_ / 32u));
#endif
            w.x16_scale = w.take((size_t) batch_max_);
            const size_t x16_floats = (size_t) batch_max_ * ((x16_max_in + 1u) / 2u);
            const size_t dma_elems  = tp_ ? (size_t) batch_max_ * (size_t) std::max<int64_t>({L_ + E_, E_, 1}) : 0u;
            const size_t dma_f4     = (dma_elems + 3u) / 4u;
            const size_t dma_blks   = (dma_elems + 255u) / 256u;
            // x16 (transient inside GEMM/MoE) and ar_dma_d (transient inside inter-layer AllReduce) never overlap
            float * x16_dma_buf = w.take(std::max(x16_floats, dma_f4 * 2u));
            w.x16 = reinterpret_cast<__half *>(x16_dma_buf);
            w.idx_score_stride = (int) ((n_ctx_ + 3u) & ~3u);
            w.idx_batch_cap    = std::max<int>(
                (n_ctx_ <= 262144) ? (batch_max_ >= 512 ? 32 : (batch_max_ >= 256 ? 16 : kVerifyWindow)) : 1,
                idx_batch_max_);
            w.mqa_batch_cap    = (batch_max_ >= 256) ? 64 : kVerifyWindow;
            w.scores_idx       = w.take((size_t) w.idx_batch_cap * (size_t) w.idx_score_stride);
            w.scores_attn      = w.take((size_t) (h_w * topk_));
            w.sel              = w.take_i((size_t) std::max(w.idx_batch_cap, kVerifyWindow) * (size_t) topk_);
            w.mqa_part_o       = w.take((size_t) w.mqa_batch_cap * (size_t) h_w * (size_t) kMqaSplits * (size_t) Vd_);
            w.mqa_part_ml      = w.take((size_t) w.mqa_batch_cap * (size_t) h_w * (size_t) kMqaSplits * 2u);
            if (tp_) {
                w.ar_dma_d             = reinterpret_cast<uint2 *>(x16_dma_buf);
                w.ar_dma_sc_d          = w.take(dma_blks);
                // Plain cudaHostAllocPortable (NOT Mapped!) so every GPU uses its own PCIe DMA engine in parallel!
                NCCK(cudaHostAlloc(&d.h_ar_dma_in, dma_f4 * sizeof(uint2), cudaHostAllocPortable));
                NCCK(cudaHostAlloc(&d.h_ar_sc_in, dma_blks * sizeof(float), cudaHostAllocPortable));
                host_pinned_allocs_.push_back(d.h_ar_dma_in);
                host_pinned_allocs_.push_back(d.h_ar_sc_in);
                if (di_idx == 0) {
                    NCCK(cudaHostAlloc(&d.h_ar_dma_out, dma_f4 * sizeof(uint2), cudaHostAllocPortable));
                    NCCK(cudaHostAlloc(&d.h_ar_sc_out, dma_blks * sizeof(float), cudaHostAllocPortable));
                    host_pinned_allocs_.push_back(d.h_ar_dma_out);
                    host_pinned_allocs_.push_back(d.h_ar_sc_out);
                }
            }
            if (tp_) {
                const size_t lsz = (size_t) kVerifyWindow * (size_t) d.sh.v_n;
                w.logits      = w.take(lsz);
                w.part_max    = w.take(256);
                w.part_id     = w.take_i(256);
                w.part_sum    = w.take_d(256);
                w.mx_scalar   = w.take(1);
                w.ptop_scalar = w.take(1);
                w.id_scalar   = w.take_i(1);
#if !defined(MAYA_USE_SYCL)
                w.d_nf         = reinterpret_cast<uint32_t *>(w.take_i((size_t) kVerifyWindow));
                w.d_nuc_hist   = reinterpret_cast<uint32_t *>(w.take_i((size_t) kVerifyWindow * 256u));
                w.d_nuc_cnt    = reinterpret_cast<uint32_t *>(w.take_i((size_t) kVerifyWindow));
                w.d_q40_sum    = reinterpret_cast<unsigned long long *>(w.take_d((size_t) kVerifyWindow));
                w.d_nuc_thresh = w.take((size_t) kVerifyWindow);
                w.d_nuc_cands  = nullptr;
                NCCK(cudaMemset(w.d_nuc_hist, 0, (size_t) kVerifyWindow * 256u * sizeof(uint32_t)));
#endif
            } else {
                w.logits = w.take(di_idx == 0 ? (size_t) kVerifyWindow * hp.n_vocab : 1u);
                if (di_idx == 0) {
                    w.part_max    = w.take(256);
                    w.part_id     = w.take_i(256);
                    w.part_sum    = w.take_d(256);
                    w.mx_scalar   = w.take(1);
                    w.ptop_scalar = w.take(1);
                    w.id_scalar   = w.take_i(1);
#if !defined(MAYA_USE_SYCL)
                    w.d_nf         = reinterpret_cast<uint32_t *>(w.take_i((size_t) kVerifyWindow));
                    w.d_nuc_hist   = reinterpret_cast<uint32_t *>(w.take_i((size_t) kVerifyWindow * 256u));
                    w.d_nuc_cnt    = reinterpret_cast<uint32_t *>(w.take_i((size_t) kVerifyWindow));
                    w.d_q40_sum    = reinterpret_cast<unsigned long long *>(w.take_d((size_t) kVerifyWindow));
                    w.d_nuc_thresh = w.take((size_t) kVerifyWindow);
                    w.d_nuc_cands  = nullptr;
                    NCCK(cudaMemset(w.d_nuc_hist, 0, (size_t) kVerifyWindow * 256u * sizeof(uint32_t)));
#endif
                }
            }
#if !defined(MAYA_USE_SYCL)
            if (tp_ || di_idx == 0) {
                NCCK(cudaHostAlloc(&d.h_nuc_max, (size_t) kVerifyWindow * sizeof(float), tp_mapped_flags));
                NCCK(cudaHostAlloc(&d.h_nuc_nf, (size_t) kVerifyWindow * sizeof(uint32_t), tp_mapped_flags));
                NCCK(cudaHostAlloc(&d.h_nuc_q40, (size_t) kVerifyWindow * sizeof(uint64_t), tp_mapped_flags));
                NCCK(cudaHostAlloc(&d.h_nuc_cnt, (size_t) kVerifyWindow * sizeof(uint32_t), tp_mapped_flags));
                NCCK(cudaHostAlloc(&d.h_nuc_cands, (size_t) kVerifyWindow * (size_t) kNucCandCap * sizeof(nc::top_logit),
                                   tp_mapped_flags));
                NCCK(cudaHostGetDevicePointer(&d.d_nuc_max, d.h_nuc_max, 0));
                NCCK(cudaHostGetDevicePointer(&d.d_nuc_nf, d.h_nuc_nf, 0));
                NCCK(cudaHostGetDevicePointer(&d.d_nuc_q40, d.h_nuc_q40, 0));
                NCCK(cudaHostGetDevicePointer(&d.d_nuc_cnt, d.h_nuc_cnt, 0));
                NCCK(cudaHostGetDevicePointer(&d.d_nuc_cands, d.h_nuc_cands, 0));
                host_pinned_allocs_.push_back(d.h_nuc_max);
                host_pinned_allocs_.push_back(d.h_nuc_nf);
                host_pinned_allocs_.push_back(d.h_nuc_q40);
                host_pinned_allocs_.push_back(d.h_nuc_cnt);
                host_pinned_allocs_.push_back(d.h_nuc_cands);
            }
#endif
            if (di_idx == 0 && token_embd_on_host_ && m.token_embd) {
                const size_t rb = (size_t) row_bytes(m.token_embd->type, m.token_embd->ne[0]);
                w.embd_row_cap = (size_t) batch_max_ * rb;
                NCCK(cudaMalloc(&w.embd_row_d, w.embd_row_cap ? w.embd_row_cap : 1u));
            }
#if defined(MAYA_USE_SYCL)
            if (cublasCreate(&w.blas) != CUBLAS_STATUS_SUCCESS) {
                throw error("sycl backend: cublasCreate failed");
            }
            w.w16_cap = (size_t) 8u << 20;  // 16 MiB FP16 strip buffer for prefill GEMM
            NCCK(cudaMalloc(&w.w16, w.w16_cap * sizeof(__half)));
#endif
        }
        if (tp_) {
            // Auto-detect full peer-to-peer access across selected GPUs (opt-out via MAYA_NC_AR_P2P=0)
            bool p2p_ok = (env_flag("MAYA_NC_AR_P2P") != 0);
            if (p2p_ok) {
                for (int i = 0; i < tp_n_ && p2p_ok; ++i) {
                    for (int j = 0; j < tp_n_ && p2p_ok; ++j) {
                        if (i == j) { continue; }
                        int can = 0;
                        if (cudaDeviceCanAccessPeer(&can, devs_[(size_t) i].runtime, devs_[(size_t) j].runtime) != cudaSuccess || !can) {
                            p2p_ok = false;
                        }
                    }
                }
                bool mesh_ok = false;
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
                if (p2p_ok && tp_n_ <= kMaxP2pMesh && env_flag("MAYA_NC_AR_PUSH") != 0) {
                    mesh_ok = true;
                    for (int i = 0; i < tp_n_ && mesh_ok; ++i) {
                        cudaSetDevice(devs_[(size_t) i].runtime);
                        for (int j = 0; j < tp_n_ && mesh_ok; ++j) {
                            if (i == j) { continue; }
                            cudaError_t pe = cudaDeviceEnablePeerAccess(devs_[(size_t) j].runtime, 0);
                            if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) {
                                cudaGetLastError();
                                mesh_ok = false;
                            }
                        }
                    }
                }
#endif
                if (p2p_ok && !mesh_ok) {
                    for (int i = 1; i < tp_n_ && p2p_ok; ++i) {
                        cudaSetDevice(devs_[(size_t) i].runtime);
                        cudaError_t pe = cudaDeviceEnablePeerAccess(devs_[0].runtime, 0);
                        if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) {
                            cudaGetLastError();
                            p2p_ok = false;
                        }
                    }
                }
                ar_buf_.p2p_push = (p2p_ok && mesh_ok) ? 1 : 0;
            }
            ar_p2p_ = p2p_ok;
            ar_f16_ = (env_flag("MAYA_NC_AR_F16") != 0);
            if (!ar_p2p_ && ar_f16_) {
                ar_pool_.reset(new nc::thread_pool(std::min(16, nc::physical_core_count())));
            }

            const int ar_mapped_cap = (!ar_p2p_ && ar_f16_) ? std::min(batch_max_, 32) : batch_max_;
            const size_t ar_elems = (size_t) ar_mapped_cap * (size_t) std::max<int64_t>({S_ * E_, L_ + E_, 1});
            const size_t ar_f4    = (ar_elems + 3u) / 4u;
            const size_t ar_esize = ar_f16_ ? sizeof(uint2) : sizeof(float4);
            const size_t rows_b   = (size_t) tp_n_ * (size_t) kArSlots * ar_f4 * ar_esize;
            const size_t sums_b   = (size_t) kArSlots * ar_f4 * ar_esize;
            const size_t bflg_b   = (size_t) 2 * (size_t) tp_n_ * (size_t) kArSlots * (size_t) kArBlocks * 8u * sizeof(uint32_t);
            const size_t bcast_elems = (size_t) std::max<int64_t>(
                (int64_t) ar_mapped_cap * S_ * E_, (int64_t) batch_max_ * E_);
            cudaSetDevice(devs_[0].runtime);
            ar_buf_.stride_f4 = ar_f4;
            ar_buf_.nm        = tp_n_;
            ar_buf_.use_f16   = ar_f16_ ? 1 : 0;
            if (ar_p2p_ && ar_buf_.p2p_push) {
                const size_t pr_stride = std::max<size_t>(
                    (ar_f4 + (size_t) tp_n_ - 1u) / (size_t) tp_n_ + 2u * (size_t) kArBlocks, 4096u);
                const size_t pr_b = (size_t) tp_n_ * (size_t) kArSlots * pr_stride * ar_esize;
                ar_buf_.peer_rows_stride_f4 = pr_stride;
                for (int di = 0; di < tp_n_; ++di) {
                    cudaSetDevice(devs_[(size_t) di].runtime);
                    NCCK(cudaMalloc(&ar_buf_.peer_rows[di], pr_b));
                    NCCK(cudaMalloc(&ar_buf_.peer_sums[di], sums_b));
                    NCCK(cudaMalloc(&ar_buf_.peer_bflags[di], bflg_b));
                    NCCK(cudaMemset(ar_buf_.peer_bflags[di], 0, bflg_b));
                    allocs_.emplace_back(di, reinterpret_cast<uint8_t *>(ar_buf_.peer_rows[di]));
                    allocs_.emplace_back(di, reinterpret_cast<uint8_t *>(ar_buf_.peer_sums[di]));
                    allocs_.emplace_back(di, reinterpret_cast<uint8_t *>(ar_buf_.peer_bflags[di]));
                }
                cudaSetDevice(devs_[0].runtime);
            } else if (ar_p2p_) {
                NCCK(cudaMalloc(&ar_buf_.rows, rows_b));
                NCCK(cudaMalloc(&ar_buf_.sums, sums_b));
                NCCK(cudaMalloc(&ar_buf_.bflags, bflg_b));
                NCCK(cudaMemset(ar_buf_.bflags, 0, bflg_b));
                allocs_.emplace_back(0, reinterpret_cast<uint8_t *>(ar_buf_.rows));
                allocs_.emplace_back(0, reinterpret_cast<uint8_t *>(ar_buf_.sums));
                allocs_.emplace_back(0, reinterpret_cast<uint8_t *>(ar_buf_.bflags));
            } else {
                void * h_rows = nullptr, * h_sums = nullptr;
                uint32_t * h_bflags = nullptr;
                NCCK(cudaHostAlloc(&h_rows, rows_b, tp_mapped_flags));
                NCCK(cudaHostAlloc(&h_sums, sums_b, tp_mapped_flags));
                NCCK(cudaHostAlloc(&h_bflags, bflg_b, tp_mapped_flags));
                std::memset(h_bflags, 0, bflg_b);
                NCCK(cudaHostGetDevicePointer(&ar_buf_.rows, h_rows, 0));
                NCCK(cudaHostGetDevicePointer(&ar_buf_.sums, h_sums, 0));
                NCCK(cudaHostGetDevicePointer(&ar_buf_.bflags, h_bflags, 0));
                host_pinned_allocs_.push_back(h_rows);
                host_pinned_allocs_.push_back(h_sums);
                host_pinned_allocs_.push_back(h_bflags);
            }
            NCCK(cudaHostAlloc(&h_ar_out_, bcast_elems * sizeof(float), tp_mapped_flags));
            NCCK(cudaHostAlloc(&h_ar_fout_, 64, tp_mapped_flags));
            NCCK(cudaHostAlloc(&h_draft_id_, 64, tp_mapped_flags));
            NCCK(cudaHostAlloc(&h_draft_ptop_, 64, tp_mapped_flags));
            NCCK(cudaHostGetDevicePointer(&d_ar_out_, h_ar_out_, 0));
            NCCK(cudaHostGetDevicePointer(&d_ar_fout_, h_ar_fout_, 0));
            NCCK(cudaHostGetDevicePointer(&d_draft_id_, h_draft_id_, 0));
            NCCK(cudaHostGetDevicePointer(&d_draft_ptop_, h_draft_ptop_, 0));
            *h_ar_fout_   = 0;
            *h_draft_id_  = -1;
            *h_draft_ptop_ = 0.0f;
            host_pinned_allocs_.push_back(h_ar_out_);
            host_pinned_allocs_.push_back(h_ar_fout_);
            host_pinned_allocs_.push_back(h_draft_id_);
            host_pinned_allocs_.push_back(h_draft_ptop_);
            for (int di = 0; di < tp_n_; ++di) {
                DevCtx & d = devs_[(size_t) di];
                NCCK(cudaHostAlloc(&d.h_ar_f, 64, tp_mapped_flags));
                NCCK(cudaHostAlloc(&d.h_tp_v, (size_t) kVerifyWindow * sizeof(float), tp_mapped_flags));
                NCCK(cudaHostAlloc(&d.h_tp_id, (size_t) kVerifyWindow * sizeof(int32_t), tp_mapped_flags));
                NCCK(cudaHostAlloc(&d.h_tp_sum, 64, tp_mapped_flags));
                NCCK(cudaHostGetDevicePointer(&d.d_ar_f, d.h_ar_f, 0));
                NCCK(cudaHostGetDevicePointer(&d.d_tp_v, d.h_tp_v, 0));
                NCCK(cudaHostGetDevicePointer(&d.d_tp_id, d.h_tp_id, 0));
                NCCK(cudaHostGetDevicePointer(&d.d_tp_sum, d.h_tp_sum, 0));
                *d.h_ar_f = 0;
                *d.h_tp_sum = (nc_sumexp_t) 0;
                host_pinned_allocs_.push_back(d.h_ar_f);
                host_pinned_allocs_.push_back(d.h_tp_v);
                host_pinned_allocs_.push_back(d.h_tp_id);
                host_pinned_allocs_.push_back(d.h_tp_sum);
            }
        }
        NCCK(cudaMallocHost(reinterpret_cast<void **>(&h_streams_), (size_t) batch_max_ * S_ * E_ * sizeof(float)));
        // verify-window GDP snapshots
        vw_gdp_.resize((size_t) gdp_count_ * (size_t) tp_n_);
        for (uint32_t il = 0; il < n_layer_; ++il) {
            if (tp_) {
                for (int di = 0; di < tp_n_; ++di) {
                    const LayerGpu & l = layers_tp_[il][(size_t) di];
                    if (l.mixer != mixer_kind::gdp) { continue; }
                    const TpShard & sh = devs_[(size_t) di].sh;
                    auto & v = vw_gdp_[(size_t) l.gdp_index * (size_t) tp_n_ + (size_t) di];
                    v.di = di;
                    const int64_t ch_loc = 4 * sh.gdp_d + 3 * sh.gdp_v;
                    v.conv_bytes = (size_t) 3 * (size_t) ch_loc * sizeof(float);
                    v.s_bytes    = (size_t) sh.g_n * (size_t) Vh_ * (size_t) K_ * sizeof(float);
                    cudaSetDevice(devs_[(size_t) di].runtime);
                    NCCK(cudaMalloc(&v.conv, (size_t) kVerifyWindow * v.conv_bytes));
                    NCCK(cudaMalloc(&v.s, (size_t) kVerifyWindow * v.s_bytes));
                    allocs_.emplace_back(di, reinterpret_cast<uint8_t *>(v.conv));
                    allocs_.emplace_back(di, reinterpret_cast<uint8_t *>(v.s));
                }
            } else {
                const LayerGpu & l = layers_[il];
                if (l.mixer != mixer_kind::gdp) { continue; }
                auto & v = vw_gdp_[(size_t) l.gdp_index];
                v.di = l.di;
                v.conv_bytes = (size_t) 3 * (size_t) m_.hp.gdp_channels() * sizeof(float);
                v.s_bytes    = (size_t) G_ * (size_t) Vh_ * (size_t) K_ * sizeof(float);
                cudaSetDevice(devs_[(size_t) l.di].runtime);
                NCCK(cudaMalloc(&v.conv, (size_t) kVerifyWindow * v.conv_bytes));
                NCCK(cudaMalloc(&v.s, (size_t) kVerifyWindow * v.s_bytes));
                allocs_.emplace_back(l.di, reinterpret_cast<uint8_t *>(v.conv));
                allocs_.emplace_back(l.di, reinterpret_cast<uint8_t *>(v.s));
            }
        }
        if (mtp_) {
            if (tp_) {
                vw_last_h_tp_.resize((size_t) tp_n_, nullptr);
                for (int di = 0; di < tp_n_; ++di) {
                    cudaSetDevice(devs_[(size_t) di].runtime);
                    NCCK(cudaMalloc(&vw_last_h_tp_[(size_t) di], (size_t) kVerifyWindow * (size_t) E_ * sizeof(float)));
                    allocs_.emplace_back(di, reinterpret_cast<uint8_t *>(vw_last_h_tp_[(size_t) di]));
                }
                vw_last_h_ = vw_last_h_tp_[0];
            } else {
                cudaSetDevice(devs_[0].runtime);
                NCCK(cudaMalloc(&vw_last_h_, (size_t) kVerifyWindow * (size_t) E_ * sizeof(float)));
                allocs_.emplace_back(0, reinterpret_cast<uint8_t *>(vw_last_h_));
            }
        }
        if (cpu_moe_ && any_ram_) {
            cudaSetDevice(devs_[0].runtime);
            const size_t max_pairs = (size_t) batch_max_ * (size_t) std::max<uint32_t>(1, k_);
            const size_t max_lat   = (size_t) batch_max_ * (size_t) std::max<int64_t>(L_, 1);
            NCCK(cudaHostAlloc(&h_moe_ids_,    max_pairs * sizeof(int32_t), cudaHostAllocPortable));
            NCCK(cudaHostAlloc(&h_moe_wts_,    max_pairs * sizeof(float),   cudaHostAllocPortable));
            NCCK(cudaHostAlloc(&h_moe_lat_,    max_lat   * sizeof(float),   cudaHostAllocPortable));
            NCCK(cudaHostAlloc(&h_moe_routed_, max_lat   * sizeof(float),   cudaHostAllocPortable));
            NCCK(cudaHostAlloc(&h_vram_uniq_,  ((size_t) std::max<uint32_t>(1, n_exp_) + 1u) * sizeof(int32_t), cudaHostAllocPortable));
            NCCK(cudaHostAlloc(&h_vram_off_,   ((size_t) std::max<uint32_t>(1, n_exp_) + 1u) * sizeof(int32_t), cudaHostAllocPortable));
            NCCK(cudaHostAlloc(&h_vram_pairs_, max_pairs * sizeof(int32_t), cudaHostAllocPortable));
            host_pinned_allocs_.push_back(h_moe_ids_);
            host_pinned_allocs_.push_back(h_moe_wts_);
            host_pinned_allocs_.push_back(h_moe_lat_);
            host_pinned_allocs_.push_back(h_moe_routed_);
            host_pinned_allocs_.push_back(h_vram_uniq_);
            host_pinned_allocs_.push_back(h_vram_off_);
            host_pinned_allocs_.push_back(h_vram_pairs_);

#if !defined(MAYA_USE_SYCL)
            // Optional double-buffered PCIe DMA -> WMMA staging for heavy RAM experts during prefill (T >= 128)
            if (env_flag("MAYA_NC_PREFILL_STAGE") != 0 && (L_ % 32) == 0 && (Fx_ % 32) == 0 && n_exp_ <= 512) {
                const uint64_t up_st = row_bytes(T_MXFP4, L_) * (uint64_t) Fx_;
                const uint64_t dn_st = row_bytes(T_MXFP4, Fx_) * (uint64_t) L_;
                const uint64_t bank_up_b = (uint64_t) DevCtx::kStageBatch * up_st;
                const uint64_t bank_dn_b = (uint64_t) DevCtx::kStageBatch * dn_st;
                const uint64_t dev_stage_b = (uint64_t) DevCtx::kStageBanks * (bank_up_b + bank_dn_b);
                bool any_dev_staged = false;
                for (size_t di_idx = 0; di_idx < devs_.size(); ++di_idx) {
                    bool dev_has_ram = false;
                    for (const auto & l : layers_) {
                        if (l.di == (int) di_idx && l.n_ram > 0 && l.ram_n_parts > 0) { dev_has_ram = true; break; }
                    }
                    if (!dev_has_ram && mtp_ && di_idx == 0 && mtp_layer_.n_ram > 0 && mtp_layer_.ram_n_parts > 0) {
                        dev_has_ram = true;
                    }
                    if (!dev_has_ram) { continue; }
                    DevCtx & d = devs_[di_idx];
                    cudaSetDevice(d.runtime);
                    size_t f = 0, t = 0;
                    if (cudaMemGetInfo(&f, &t) != cudaSuccess || f < dev_stage_b + (96ull << 20)) { continue; }
                    bool ok = true;
                    for (int b = 0; b < DevCtx::kStageBanks; ++b) {
                        if (cudaMalloc(&d.stage_up_d[b], (size_t) bank_up_b) != cudaSuccess ||
                            cudaMalloc(&d.stage_dn_d[b], (size_t) bank_dn_b) != cudaSuccess ||
                            cudaMalloc(&d.stage_meta_d[b], 16u * sizeof(int32_t)) != cudaSuccess) {
                            ok = false;
                            break;
                        }
                        allocs_.emplace_back((int) di_idx, d.stage_up_d[b]);
                        allocs_.emplace_back((int) di_idx, d.stage_dn_d[b]);
                        allocs_.emplace_back((int) di_idx, reinterpret_cast<uint8_t *>(d.stage_meta_d[b]));
                        NCCK(cudaEventCreateWithFlags(&d.ev_stage_h2d[b], cudaEventDisableTiming));
                        NCCK(cudaEventCreateWithFlags(&d.ev_stage_done[b], cudaEventDisableTiming));
                    }
                    if (ok) {
                        d.stage_ready = true;
                        any_dev_staged = true;
                    }
                }
                if (any_dev_staged) {
                    cudaSetDevice(devs_[0].runtime);
                    bool host_ok = true;
                    for (int b = 0; b < DevCtx::kStageBanks; ++b) {
                        if (cudaHostAlloc(&h_stage_up_[b], (size_t) bank_up_b, cudaHostAllocPortable) != cudaSuccess ||
                            cudaHostAlloc(&h_stage_dn_[b], (size_t) bank_dn_b, cudaHostAllocPortable) != cudaSuccess ||
                            cudaHostAlloc(&h_stage_meta_[b], 16u * sizeof(int32_t), cudaHostAllocPortable) != cudaSuccess) {
                            host_ok = false;
                            break;
                        }
                        host_pinned_allocs_.push_back(h_stage_up_[b]);
                        host_pinned_allocs_.push_back(h_stage_dn_[b]);
                        host_pinned_allocs_.push_back(h_stage_meta_[b]);
                    }
                    if (host_ok && cudaHostAlloc(&h_stage_pairs_, max_pairs * sizeof(int32_t), cudaHostAllocPortable) == cudaSuccess) {
                        host_pinned_allocs_.push_back(h_stage_pairs_);
                        // Quick 4-rep H2D PCIe DMA bandwidth probe (~4 ms) to seed adaptive GPU/CPU split
                        for (size_t di_idx = 0; di_idx < devs_.size(); ++di_idx) {
                            DevCtx & d = devs_[di_idx];
                            if (!d.stage_ready) { continue; }
                            cudaSetDevice(d.runtime);
                            NCCK(cudaMemcpyAsync(d.stage_up_d[0], h_stage_up_[0], (size_t) bank_up_b,
                                                 cudaMemcpyHostToDevice, d.copy_h2d_stream));
                            NCCK(cudaStreamSynchronize(d.copy_h2d_stream));
                            const auto t0 = std::chrono::steady_clock::now();
                            for (int rep = 0; rep < 4; ++rep) {
                                NCCK(cudaMemcpyAsync(d.stage_up_d[0], h_stage_up_[0], (size_t) bank_up_b,
                                                     cudaMemcpyHostToDevice, d.copy_h2d_stream));
                            }
                            NCCK(cudaStreamSynchronize(d.copy_h2d_stream));
                            const double us = (double) std::chrono::duration_cast<std::chrono::microseconds>(
                                                  std::chrono::steady_clock::now() - t0).count();
                            d.pcie_gbps = (us > 10.0) ? ((4.0 * (double) bank_up_b) / (us * 1e3)) : 6.0;
                            if (est_gpu_us_per_exp_ <= 0.0) {
                                est_gpu_us_per_exp_ = ((double) (up_st + dn_st) / (std::max(1.0, d.pcie_gbps) * 1e3)) + 50.0;
                            }
                        }
                        est_cpu_us_per_pair_ = 280.0 / (double) std::max(1, moe_cpu_threads_);
                        prefill_stage_ok_ = true;
                    } else {
                        for (DevCtx & d : devs_) { d.stage_ready = false; }
                    }
                }
            }
#endif
        }
        h_scores_.resize((size_t) n_ctx_);
        h_scored_.resize((size_t) n_ctx_);
        h_sel_.resize((size_t) topk_);

#if defined(MAYA_USE_HIP)
        info_.name = "hip";
        const std::string be_tag = "HIP";
#elif defined(MAYA_USE_SYCL)
        info_.name = "sycl";
        const std::string be_tag = "SYCL";
#else
        info_.name = "cuda";
        const std::string be_tag = "CUDA";
#endif
        info_.n_vocab = hp.n_vocab;
        info_.n_embd = hp.n_embd;
        info_.n_ctx = n_ctx_;
        info_.n_seq_max = n_seq_max_;
        info_.n_threads = (cpu_moe_ && moe_cpu_threads_ > 0) ? moe_cpu_threads_ : 1;
        info_.kv_type = kv_str_;
        info_.experts_total = moe_layers * hp.n_expert;
        info_.experts_vram = exp_vram_cnt;
        info_.experts_ram = exp_helper_cnt + exp_ram_cnt;
        info_.embd_input = true;
        info_.mtp = mtp_;
        info_.verify_window = kVerifyWindow;
        info_.fast_greedy_argmax = true;
        if (tp_) {
            std::string desc = be_tag + ", " + std::to_string(devs_.size()) + " GPU(s) (" + name_ + "), tensor-parallel (TP=" +
                               std::to_string(tp_n_);
            if (Fx_ > 0) {
                desc += ", split";
                for (int di = 0; di < tp_n_; ++di) {
                    const int pct = (int) std::llround(100.0 * (double) devs_[(size_t) di].sh.fx_n / (double) Fx_);
                    desc += (di ? "/" : " ") + std::to_string(pct) + "%";
                }
            }
            desc += ar_p2p_ ? (ar_buf_.p2p_push ? ", P2P-push" : ", P2P") : ", host-AR";
            desc += ar_f16_ ? "-f16)" : "-f32)";
            if (mtp_) { desc += " +MTP"; }
#if defined(MAYA_USE_SYCL)
            desc += " [" + ::maya::sycl_compat::nc::gemm_product_line() + "]";
#endif
            info_.description = desc;
        } else if (mixed_helper_) {
            std::string desc = be_tag + ", " + std::to_string(devs_.size()) + " GPU(s) (" + name_ + "), mixed lead+helper";
            for (size_t i = 0; i < devs_.size(); ++i) {
                int cnt = 0;
                for (uint32_t il = 0; il < n_layer_; ++il) {
                    if (layer_dev_[il] == (int) i) { ++cnt; }
                }
                if (cnt > 0) {
                    desc += " GPU" + std::to_string(i) + ":" + std::to_string(cnt) + "L";
                }
            }
            desc += " [experts: " + std::to_string(exp_vram_cnt) + " lead VRAM, " +
                    std::to_string(exp_helper_cnt) + " helper VRAM";
            if (exp_ram_cnt > 0 || exp_ssd_cnt > 0) {
                desc += ", " + std::to_string(exp_ram_cnt) + " RAM, " + std::to_string(exp_ssd_cnt) + " SSD";
            }
            desc += "; overlap=" + std::string(mixed_overlap_ ? "on" : "off") +
                    ", sync=" + std::string(mixed_sync_host_ ? "host" : "event");
            if (uma_direct_bytes_ > 0) {
                desc += ", helper=direct(" + strf_gib((double) uma_direct_bytes_) + ")";
            }
            desc += "]";
            if (mtp_) { desc += " +MTP"; }
            info_.description = desc;
        } else {
            std::string desc = be_tag + ", " + std::to_string(devs_.size()) + " GPU(s) (" + name_ + "), layer split";
            for (size_t i = 0; i < devs_.size(); ++i) {
                int cnt = 0;
                uint64_t b = 0;
                for (uint32_t il = 0; il < n_layer_; ++il) {
                    if (layer_dev_[il] == (int) i) { ++cnt; b += layer_bytes[il]; }
                }
                if (mtp_ && i == 0) { b += mtp_mand_bytes + mtp_exp_bytes; }
                desc += " GPU" + std::to_string(i) + ":" + std::to_string(cnt) + "L/" +
                        strf_gib((double) b);
            }
            if (mtp_) { desc += " +MTP"; }
            if (uma_direct_bytes_ > 0) {
                desc += " [UMA direct-read " + strf_gib((double) uma_direct_bytes_) + "]";
            }
            if (token_embd_on_host_) { desc += " [embd: host]"; }
            else if (token_embd_mapped_d_ != nullptr) { desc += " [embd: mapped]"; }
            if (exp_ram_cnt > 0 || exp_ssd_cnt > 0) {
                desc += " [experts: " + std::to_string(exp_vram_cnt) + " VRAM, " +
                        std::to_string(exp_ram_cnt) + " RAM" +
                        ((cpu_moe_ && !moe_cpu_pools_.empty())
                             ? (" (CPU " + std::to_string(moe_cpu_threads_) + "T/" + std::to_string(moe_numa_n_) + "N " +
                                std::string(nc::mxfp4_cpu_tier_name()) + ")")
                             : "") +
                        ", " + std::to_string(exp_ssd_cnt) + " SSD";
                if (promote_enabled_) { desc += ", hot-cache"; }
#if defined(MAYA_USE_HIP)
                if (!devs_.empty() && devs_[0].sdma_slots > 0) { desc += ", sdma-stage"; }
#endif
                if (exp_ssd_cnt > 0) {
                    desc += direct_io_ok_ ? " (O_DIRECT)" : " (buffered)";
                }
                desc += "]";
            }
#if defined(MAYA_USE_SYCL)
            desc += " [" + ::maya::sycl_compat::nc::gemm_product_line() + "]";
#endif
            info_.description = desc;
        }
#if defined(MAYA_USE_HIP)
        if (!tp_ && !mixed_helper_ && !use_vram_stage_ && !devs_.empty() && !devs_[0].integrated && batch_max_ > 512) {
            info_.preferred_prefill_chunk = batch_max_;
        }
#elif defined(MAYA_USE_SYCL)
        if (use_vram_stage_ && batch_max_ > 512) {
            info_.preferred_prefill_chunk = batch_max_;
        }
#endif
        mem_.weights = total_model_bytes;
        const uint64_t state_per = (uint64_t) gdp_count_ *
                                   (uint64_t) (3 * (int64_t) hp.gdp_channels() + G_ * Vh_ * K_) * sizeof(float) +
                                   (mtp_ ? (uint64_t) E_ * sizeof(float) : 0ull);
        mem_.state_per_seq = state_per;
        mem_.kv_per_input = (uint64_t) (sparse_count_ * (uint32_t) tp_n_ + (mtp_ ? 1u : 0u)) * kv_bytes_per_layer_tok;
        mem_.vram_used = weights_bytes_;
        mem_.ram_used = ram_bytes_;
        rp_bytes_ = 100 + 16ull * gdp_count_ + state_per;
    }

    ~cuda_backend() override {
        if (mixed_helper_ && !profile_path_.empty() && counters_.expert_lookups > 0) {
            save_expert_profile();
        }
        if (!profile_out_path_.empty() && !exp_counts_.empty()) {
            const uint32_t nl = n_layer_ + (mtp_ ? 1u : 0u);
            tiers::save_expert_profile(profile_out_path_, nl, n_exp_, exp_counts_);
        }
        for (auto & kv : tp_graphs_) {
            for (int d = 0; d < tp_n_; ++d) {
                if (kv.second.execs[d]) {
                    cudaSetDevice(devs_[(size_t) d].runtime);
                    cudaGraphExecDestroy(kv.second.execs[d]);
                }
            }
        }
        tp_graphs_.clear();
        for (auto & kv : mtp_graphs_) {
            for (int d = 0; d < tp_n_; ++d) {
                if (kv.second.execs[d]) {
                    cudaSetDevice(devs_[(size_t) d].runtime);
                    cudaGraphExecDestroy(kv.second.execs[d]);
                }
            }
        }
        mtp_graphs_.clear();
        for (auto & kv : pipe_graphs_) {
            for (size_t s = 0; s < kv.second.execs.size(); ++s) {
                if (kv.second.execs[s]) {
                    const int di = s < pipe_segs_.size() ? pipe_segs_[s].di : 0;
                    cudaSetDevice(devs_[(size_t) di].runtime);
                    cudaGraphExecDestroy(kv.second.execs[s]);
                }
            }
            if (kv.second.head_exec) {
                cudaSetDevice(devs_[0].runtime);
                cudaGraphExecDestroy(kv.second.head_exec);
            }
        }
        pipe_graphs_.clear();
        for (auto & s : seqs_) {
            if (s) { free_seq(*s); }
        }
        for (DevCtx & d : devs_) {
            cudaSetDevice(d.runtime);
            for (int i = 0; i < 2; ++i) {
                if (d.ev_req[i])  { cudaEventDestroy(d.ev_req[i]);  d.ev_req[i]  = nullptr; }
                if (d.ev_done[i]) { cudaEventDestroy(d.ev_done[i]); d.ev_done[i] = nullptr; }
            }
            if (d.stream) { cudaStreamDestroy(d.stream); d.stream = nullptr; }
#if defined(MAYA_USE_HIP)
            if (d.ev_rids_ready)     { cudaEventDestroy(d.ev_rids_ready);     d.ev_rids_ready = nullptr; }
            if (d.ev_rids_done)      { cudaEventDestroy(d.ev_rids_done);      d.ev_rids_done = nullptr; }
            if (d.ev_vram_meta_done) { cudaEventDestroy(d.ev_vram_meta_done); d.ev_vram_meta_done = nullptr; }
            for (int i = 0; i < 2; ++i) {
                if (d.ev_copy_done[i]) { cudaEventDestroy(d.ev_copy_done[i]); d.ev_copy_done[i] = nullptr; }
                if (d.ev_comp_done[i]) { cudaEventDestroy(d.ev_comp_done[i]); d.ev_comp_done[i] = nullptr; }
            }
            if (d.copy_stream) { cudaStreamDestroy(d.copy_stream); d.copy_stream = nullptr; }
#endif
            if (d.copy_d2h_stream) { cudaStreamDestroy(d.copy_d2h_stream); d.copy_d2h_stream = nullptr; }
            if (d.copy_h2d_stream) { cudaStreamDestroy(d.copy_h2d_stream); d.copy_h2d_stream = nullptr; }
            if (d.ev_pack) { cudaEventDestroy(d.ev_pack); d.ev_pack = nullptr; }
            for (int e = 0; e < 4; ++e) {
                if (d.ev_d2h[e]) { cudaEventDestroy(d.ev_d2h[e]); d.ev_d2h[e] = nullptr; }
            }
            if (d.ev_h2d_done) { cudaEventDestroy(d.ev_h2d_done); d.ev_h2d_done = nullptr; }
            for (int b = 0; b < DevCtx::kStageBanks; ++b) {
                if (d.ev_stage_h2d[b]) { cudaEventDestroy(d.ev_stage_h2d[b]); d.ev_stage_h2d[b] = nullptr; }
                if (d.ev_stage_done[b]) { cudaEventDestroy(d.ev_stage_done[b]); d.ev_stage_done[b] = nullptr; }
            }
            for (float * p : d.ws.allocs) { if (p) cudaFree(p); }
            for (nc_sumexp_t * p : d.ws.allocs_d) { if (p) cudaFree(p); }
            for (int32_t * p : d.ws.allocs_i) { if (p) cudaFree(p); }
            if (d.ws.embd_row_d) { cudaFree(d.ws.embd_row_d); d.ws.embd_row_d = nullptr; }
#if defined(MAYA_USE_SYCL)
            for (int i = 0; i < 2; ++i) {
                if (d.ev_copy_done[i]) { cudaEventDestroy(d.ev_copy_done[i]); d.ev_copy_done[i] = nullptr; }
                if (d.ev_comp_done[i]) { cudaEventDestroy(d.ev_comp_done[i]); d.ev_comp_done[i] = nullptr; }
            }
            if (d.ev_rids_ready) { cudaEventDestroy(d.ev_rids_ready); d.ev_rids_ready = nullptr; }
            if (d.copy_stream) { cudaStreamDestroy(d.copy_stream); d.copy_stream = nullptr; }
            if (d.ws.w16) { cudaFree(d.ws.w16); d.ws.w16 = nullptr; }
            if (d.ws.blas) { cublasDestroy(d.ws.blas); d.ws.blas = nullptr; }
#endif
            d.ws.allocs.clear();
            d.ws.allocs_d.clear();
            d.ws.allocs_i.clear();
        }
        for (auto & kv : allocs_) {
            cudaSetDevice(devs_[(size_t) kv.first].runtime);
            cudaFree(kv.second);
        }
        for (void * hp : host_pinned_allocs_) {
            if (hp) { cudaFreeHost(hp); }
        }
        host_pinned_allocs_.clear();
#if defined(MAYA_USE_SYCL)
        for (void * pr : plain_ram_allocs_) {
            ::maya::sycl_compat::nc::plain_ram_free(pr);
        }
        plain_ram_allocs_.clear();
#endif
        for (void * pp : host_plain_allocs_) {
#ifdef _WIN32
            if (pp) { _aligned_free(pp); }
#else
            if (pp) { std::free(pp); }
#endif
        }
        host_plain_allocs_.clear();
        if (h_streams_) {
            cudaSetDevice(devs_.empty() ? 0 : devs_[0].runtime);
            cudaFreeHost(h_streams_);
            h_streams_ = nullptr;
        }
        host_regs_.clear();
    }

    const backend_info & info() const override { return info_; }
    backend_memory memory() const override {
        backend_memory r = mem_;
        r.sequences = 0;
        const uint64_t kv_tok_bytes = (uint64_t) (kv_row_bytes(kv_mode_, D_) + kv_row_bytes(kv_mode_, Vd_) +
                                                  kv_row_bytes(kv_mode_, Id_));
        for (auto & s : seqs_) {
            if (!s) { continue; }
            r.sequences += mem_.state_per_seq;
            for (auto & kv : s->kv) {
                r.sequences += (uint64_t) kv.n * kv_tok_bytes;
            }
            if (mtp_) {
                const int64_t mn = std::max<int64_t>(0, s->len - 1);
                r.sequences += (uint64_t) mn * kv_tok_bytes;
            }
        }
        r.restore_points = 0;
        for (auto & kv : rps_) { r.restore_points += kv.second.bytes.size(); }
        r.vram_used = weights_bytes_ + r.sequences;
        r.ram_used  = ram_bytes_;
        return r;
    }
    backend_counters counters() const override { return counters_; }

    int32_t seq_new() override {
        if ((int32_t) live_.size() >= n_seq_max_) {
            throw error(strf_("cuda backend: all %d sequences are in use", n_seq_max_));
        }
        std::unique_ptr<SeqGpu> s(new SeqGpu());
        alloc_seq(*s);
        int32_t id = 0;
        while (id < (int32_t) seqs_.size() && seqs_[(size_t) id]) { ++id; }
        if (id == (int32_t) seqs_.size()) { seqs_.emplace_back(); }
        seqs_[(size_t) id] = std::move(s);
        live_.push_back(id);
        return id;
    }
    void seq_free(int32_t seq) override {
        need(seq);
        const SeqGpu * sp = seqs_[(size_t) seq].get();
        for (auto it = tp_graphs_.begin(); it != tp_graphs_.end(); ) {
            if (it->first.seq == sp) {
                for (int d = 0; d < tp_n_; ++d) {
                    if (it->second.execs[d]) {
                        cudaSetDevice(devs_[(size_t) d].runtime);
                        cudaGraphExecDestroy(it->second.execs[d]);
                    }
                }
                it = tp_graphs_.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = mtp_graphs_.begin(); it != mtp_graphs_.end(); ) {
            if (it->first.seq == sp) {
                for (int d = 0; d < tp_n_; ++d) {
                    if (it->second.execs[d]) {
                        cudaSetDevice(devs_[(size_t) d].runtime);
                        cudaGraphExecDestroy(it->second.execs[d]);
                    }
                }
                it = mtp_graphs_.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = pipe_graphs_.begin(); it != pipe_graphs_.end(); ) {
            if (it->first.seq == sp) {
                for (size_t s = 0; s < it->second.execs.size(); ++s) {
                    if (it->second.execs[s]) {
                        const int di = s < pipe_segs_.size() ? pipe_segs_[s].di : 0;
                        cudaSetDevice(devs_[(size_t) di].runtime);
                        cudaGraphExecDestroy(it->second.execs[s]);
                    }
                }
                if (it->second.head_exec) {
                    cudaSetDevice(devs_[0].runtime);
                    cudaGraphExecDestroy(it->second.head_exec);
                }
                it = pipe_graphs_.erase(it);
            } else {
                ++it;
            }
        }
        free_seq(*seqs_[(size_t) seq]);
        seqs_[(size_t) seq].reset();
        live_.erase(std::find(live_.begin(), live_.end(), seq));
    }
    void seq_clear(int32_t seq) override {
        need(seq);
        SeqGpu & s = *seqs_[(size_t) seq];
        s.len = 0;
        for (auto & g : s.gdp) {
            cudaSetDevice(devs_[(size_t) g.di].runtime);
            NCCK(cudaMemset(g.conv_hist, 0, g.conv_bytes));
            NCCK(cudaMemset(g.s, 0, g.s_bytes));
        }
        for (auto & kv : s.kv) { kv.n = 0; }
        s.mtp_kv.n = 0;
        for (auto & kv : s.mtp_kv_tp) { kv.n = 0; }
        s.mtp_pend_toks.clear();
        s.mtp_pend_from_pos0 = false;
        if (tp_) {
            for (int di = 0; di < (int) s.last_h_tp.size(); ++di) {
                if (s.last_h_tp[(size_t) di]) {
                    cudaSetDevice(devs_[(size_t) di].runtime);
                    NCCK(cudaMemset(s.last_h_tp[(size_t) di], 0, (size_t) E_ * sizeof(float)));
                }
            }
        } else if (s.last_h) {
            cudaSetDevice(devs_[0].runtime);
            NCCK(cudaMemset(s.last_h, 0, (size_t) E_ * sizeof(float)));
        }
        if (mixed_helper_) {
            process_expert_hits_and_rebalance(0, /*force_boundary=*/true);
        }
    }
    void seq_copy(int32_t src, int32_t dst) override {
        need(src); need(dst);
        const SeqGpu & a = *seqs_[(size_t) src];
        SeqGpu & b = *seqs_[(size_t) dst];
        if (&a == &b) { return; }
        b.len = a.len;
        for (size_t i = 0; i < a.gdp.size(); ++i) {
            const auto & ga = a.gdp[i];
            auto & gb = b.gdp[i];
            cudaSetDevice(devs_[(size_t) ga.di].runtime);
            NCCK(cudaMemcpy(gb.conv_hist, ga.conv_hist, ga.conv_bytes, cudaMemcpyDeviceToDevice));
            NCCK(cudaMemcpy(gb.s, ga.s, ga.s_bytes, cudaMemcpyDeviceToDevice));
        }
        const size_t rb_k = kv_row_bytes(kv_mode_, D_);
        const size_t rb_v = kv_row_bytes(kv_mode_, Vd_);
        const size_t rb_i = kv_row_bytes(kv_mode_, Id_);
        for (size_t i = 0; i < a.kv.size(); ++i) {
            const auto & ka = a.kv[i];
            auto & kb = b.kv[i];
            if (ka.di != kb.di) { throw error("cuda backend: seq_copy across devices"); }
            kb.n = ka.n;
            cudaSetDevice(devs_[(size_t) ka.di].runtime);
            if (ka.n > 0) {
                NCCK(cudaMemcpy(kb.k, ka.k, (size_t) ka.n * rb_k, cudaMemcpyDeviceToDevice));
                NCCK(cudaMemcpy(kb.v, ka.v, (size_t) ka.n * rb_v, cudaMemcpyDeviceToDevice));
                NCCK(cudaMemcpy(kb.idx_k, ka.idx_k, (size_t) ka.n * rb_i, cudaMemcpyDeviceToDevice));
            }
        }
        if (mtp_) {
            if (tp_) { flush_mtp_tp(*seqs_[(size_t) src]); }
            const int64_t mn = std::max<int64_t>(0, a.len - 1);
            b.mtp_pend_toks.clear();
            b.mtp_pend_from_pos0 = false;
            if (tp_) {
                for (int di = 0; di < tp_n_; ++di) {
                    cudaSetDevice(devs_[(size_t) di].runtime);
                    const auto & ka = a.mtp_kv_tp[(size_t) di];
                    auto & kb = b.mtp_kv_tp[(size_t) di];
                    kb.n = mn;
                    if (mn > 0) {
                        NCCK(cudaMemcpy(kb.k, ka.k, (size_t) mn * rb_k, cudaMemcpyDeviceToDevice));
                        NCCK(cudaMemcpy(kb.v, ka.v, (size_t) mn * rb_v, cudaMemcpyDeviceToDevice));
                        NCCK(cudaMemcpy(kb.idx_k, ka.idx_k, (size_t) mn * rb_i, cudaMemcpyDeviceToDevice));
                    }
                    NCCK(cudaMemcpy(b.last_h_tp[(size_t) di], a.last_h_tp[(size_t) di],
                                    (size_t) E_ * sizeof(float), cudaMemcpyDeviceToDevice));
                }
            } else {
                cudaSetDevice(devs_[0].runtime);
                b.mtp_kv.n = mn;
                if (mn > 0) {
                    NCCK(cudaMemcpy(b.mtp_kv.k, a.mtp_kv.k, (size_t) mn * rb_k, cudaMemcpyDeviceToDevice));
                    NCCK(cudaMemcpy(b.mtp_kv.v, a.mtp_kv.v, (size_t) mn * rb_v, cudaMemcpyDeviceToDevice));
                    NCCK(cudaMemcpy(b.mtp_kv.idx_k, a.mtp_kv.idx_k, (size_t) mn * rb_i, cudaMemcpyDeviceToDevice));
                }
                NCCK(cudaMemcpy(b.last_h, a.last_h, (size_t) E_ * sizeof(float), cudaMemcpyDeviceToDevice));
            }
        }
    }
    int64_t seq_len(int32_t seq) const override { need(seq); return seqs_[(size_t) seq]->len; }

    append_result append(int32_t seq, const seq_input & in, const append_options & opt) override {
        need(seq);
        SeqGpu & st = *seqs_[(size_t) seq];
        if (in.n < 0) { throw error("append: a negative input count"); }
        if (in.tokens && in.embd) { throw error("append: both tokens and embeddings given"); }
        if (in.n > 0 && !in.tokens && !in.embd) { throw error("append: no tokens or embeddings"); }
        const int64_t len0 = st.len;
        if (in.n > 0 && len0 + in.n > n_ctx_) {
            throw error(strf_("append: the sequence would hold %lld inputs; the context holds %lld",
                              (long long) (len0 + in.n), (long long) n_ctx_));
        }
        if (in.tokens) {
            for (int64_t i = 0; i < in.n; ++i) {
                if (in.tokens[i] < 0 || (uint32_t) in.tokens[i] >= info_.n_vocab) {
                    throw error(strf_("append: token %d is outside the vocabulary (0..%u)", in.tokens[i],
                                      info_.n_vocab - 1));
                }
            }
        }
        int64_t prev = len0;
        for (int64_t p : opt.snap_at) {
            if (p <= prev || p > len0 + in.n) {
                throw error(strf_("append: restore point at %lld is not between %lld and %lld, ascending",
                                  (long long) p, (long long) len0 + 1, (long long) (len0 + in.n)));
            }
            prev = p;
        }
        if (opt.verify_window && (in.n < 2 || in.n > kVerifyWindow)) {
            throw error("append: invalid verify_window size");
        }
        st.vw_active = false;
        append_result r;
        int64_t step = opt.chunk > 0 ? opt.chunk
                                     : std::max<int64_t>({1, (int64_t) opt_.n_ubatch, (int64_t) batch_max_});
#if defined(MAYA_USE_HIP)
        if (devs_.size() == 1 && devs_[0].uma_direct && batch_max_ > step &&
            (opt.chunk == 0 || opt.chunk >= 512) && opt.logits != logits_mode::all) {
            step = batch_max_;
        }
#endif
        size_t si = 0;
        int64_t done = 0;
        rows_.clear();
        struct guard_t {
            cuda_backend & be;
            append_result & r;
            bool armed = true;
            ~guard_t() {
                if (armed) { for (const restore_point & p : r.snaps) { be.rps_.erase(p.id); } }
            }
        } guard{*this, r};
        const bool want_argmax = (opt.argmax_out != nullptr && opt.logits != logits_mode::none);
        if (want_argmax) { opt.argmax_out->clear(); }
        const bool want_nuc = (!want_argmax && opt.want_nucleus && opt.nucleus_out != nullptr &&
                               opt.logits != logits_mode::none && in.n <= kVerifyWindow);
        const bool want_top = (!want_argmax && !want_nuc && opt.top_out != nullptr && opt.top_k >= 1 &&
                               opt.top_k <= top_nucleus::kMax && opt.logits != logits_mode::none && in.n <= kVerifyWindow);
        if (opt.nucleus_out) { opt.nucleus_out->clear(); }
        if (opt.top_out) { opt.top_out->clear(); }
        while (done < in.n) {
            int64_t end = std::min(in.n, done + step);
            if (si < opt.snap_at.size()) { end = std::min(end, opt.snap_at[si] - len0); }
            const bool last_chunk = end == in.n;
            int64_t cur = done;
            while (cur < end) {
                const int64_t tb = std::min<int64_t>(end - cur, batch_max_);
                const bool sub_last = last_chunk && (cur + tb == end);
                const logits_mode sub_mode =
                    opt.logits == logits_mode::all ? logits_mode::all
                    : (opt.logits == logits_mode::last && sub_last ? logits_mode::last : logits_mode::none);
                const bool save_vw = opt.verify_window && done == 0 && end == in.n && tb == in.n;
                if (save_vw) {
                    st.vw_len0 = len0;
                    st.vw_n    = in.n;
                }
                const int32_t * sub_tok  = in.tokens ? (in.tokens + cur) : nullptr;
                const float *   sub_embd = in.embd ? (in.embd + cur * E_) : nullptr;
                if (want_argmax && sub_mode != logits_mode::none) {
                    std::vector<int32_t> argmax_tmp;
                    run_tokens_batch(st, sub_tok, sub_embd, (int) tb, sub_mode, logits_tmp_, save_vw, &argmax_tmp);
                    opt.argmax_out->insert(opt.argmax_out->end(), argmax_tmp.begin(), argmax_tmp.end());
                } else if ((want_nuc || want_top) && sub_mode != logits_mode::none && done == 0 && end == in.n && tb == in.n) {
                    std::vector<top_nucleus> nuc_tmp;
                    const int32_t nk = want_nuc ? opt.nucleus_top_k : opt.top_k;
                    const float   np = want_nuc ? opt.nucleus_top_p : 1.0f;
                    const float   nm = want_nuc ? opt.nucleus_min_p : 0.0f;
                    run_tokens_batch(st, sub_tok, sub_embd, (int) tb, sub_mode, logits_tmp_, save_vw, nullptr,
                                     &nuc_tmp, nk, np, nm);
                    if (!nuc_tmp.empty()) {
                        if (want_nuc) {
                            opt.nucleus_out->swap(nuc_tmp);
                        } else {
                            opt.top_out->reserve(nuc_tmp.size() * (size_t) opt.top_k);
                            for (const top_nucleus & tn : nuc_tmp) {
                                for (int32_t j = 0; j < opt.top_k; ++j) {
                                    opt.top_out->push_back(tn.top[j]);
                                }
                            }
                        }
                    } else if (!logits_tmp_.empty()) {
                        rows_.insert(rows_.end(), logits_tmp_.begin(), logits_tmp_.end());
                    }
                } else {
                    run_tokens_batch(st, sub_tok, sub_embd, (int) tb, sub_mode, logits_tmp_, save_vw, nullptr);
                    if (sub_mode != logits_mode::none && !logits_tmp_.empty()) {
                        rows_.insert(rows_.end(), logits_tmp_.begin(), logits_tmp_.end());
                    }
                }
                if (save_vw) { st.vw_active = true; }
                counters_.inputs += (uint64_t) tb;
                cur += tb;
            }
            done = end;
            while (si < opt.snap_at.size() && opt.snap_at[si] == len0 + done) {
                r.snaps.push_back(rp_take(seq));
                ++si;
            }
            if (opt.progress && !opt.progress(done, in.n)) { break; }
        }
        r.n_done = done;
        const bool got_fast = (opt.nucleus_out && !opt.nucleus_out->empty()) || (opt.top_out && !opt.top_out->empty());
        if (done == in.n && !want_argmax && !got_fast && opt.logits_out && opt.logits != logits_mode::none) {
            opt.logits_out->swap(rows_);
        }
        sync_exp_stats();
        guard.armed = false;
        return r;
    }

    void window_keep(int32_t seq, int64_t keep_len) override {
        need(seq);
        SeqGpu & st = *seqs_[(size_t) seq];
        if (!st.vw_active) { throw error("window_keep: no active verify window"); }
        st.vw_active = false;
        if (keep_len <= st.vw_len0 || keep_len > st.vw_len0 + st.vw_n) {
            throw error("window_keep: keep length outside active verify window");
        }
        if (keep_len == st.len) { return; }
        const int keep_idx = (int) (keep_len - st.vw_len0 - 1);
        if (!st.mtp_pend_toks.empty() && (size_t) (keep_idx + 1) < st.mtp_pend_toks.size()) {
            st.mtp_pend_toks.resize((size_t) (keep_idx + 1));
        }
        for (size_t di = 0; di < devs_.size(); ++di) {
            cudaSetDevice(devs_[di].runtime);
            const cudaStream_t s = devs_[di].stream;
            for (size_t gi = 0; gi < st.gdp.size(); ++gi) {
                auto & g = st.gdp[gi];
                if (g.di != (int) di) { continue; }
                const auto & v = vw_gdp_[gi];
                NCCK(cudaMemcpyAsync(g.conv_hist, v.conv + (size_t) keep_idx * (v.conv_bytes / sizeof(float)),
                                     v.conv_bytes, cudaMemcpyDeviceToDevice, s));
                NCCK(cudaMemcpyAsync(g.s, v.s + (size_t) keep_idx * (v.s_bytes / sizeof(float)),
                                     v.s_bytes, cudaMemcpyDeviceToDevice, s));
            }
            if (mtp_ && tp_) {
                NCCK(cudaMemcpyAsync(st.last_h_tp[di], vw_last_h_tp_[di] + (size_t) keep_idx * (size_t) E_,
                                     (size_t) E_ * sizeof(float), cudaMemcpyDeviceToDevice, s));
                st.mtp_kv_tp[di].n = std::max<int64_t>(0, keep_len - 1);
            } else if (mtp_ && di == 0) {
                NCCK(cudaMemcpyAsync(st.last_h, vw_last_h_ + (size_t) keep_idx * (size_t) E_,
                                     (size_t) E_ * sizeof(float), cudaMemcpyDeviceToDevice, s));
                st.mtp_kv.n = std::max<int64_t>(0, keep_len - 1);
            }
        }
        for (size_t di = 0; di < devs_.size(); ++di) {
            cudaSetDevice(devs_[di].runtime);
            NCCK(cudaStreamSynchronize(devs_[di].stream));
        }
        for (auto & kv : st.kv) { kv.n = keep_len; }
        st.len = keep_len;
    }

    restore_point rp_take(int32_t seq) override {
        need(seq);
        SeqGpu & st = *seqs_[(size_t) seq];
        if (tp_ && mtp_) { flush_mtp_tp(st); }
        if (st.len <= 0) { throw error("a restore point needs a sequence that holds inputs"); }
        RpData & d = rps_[next_rp_];
        d.pos = st.len;
        d.bytes = serialize_fixed(st);
        return restore_point{next_rp_++, st.len, (uint64_t) d.bytes.size()};
    }
    void rp_free(int32_t rp) override { rps_.erase(rp); }
    void seq_restore(int32_t seq, int32_t rp) override {
        need(seq);
        const auto it = rps_.find(rp);
        if (it == rps_.end()) { throw error(strf_("no restore point %d", rp)); }
        SeqGpu & st = *seqs_[(size_t) seq];
        if (st.len < it->second.pos) {
            throw error(strf_("restore point %d is at %lld, the sequence holds %lld inputs", rp,
                              (long long) it->second.pos, (long long) st.len));
        }
        st.mtp_pend_toks.clear();
        st.mtp_pend_from_pos0 = false;
        load_fixed(st, it->second.bytes);
    }
    uint64_t rp_bytes_at(int64_t) const override { return rp_bytes_; }
    bool state_io() const override { return false; }

    int32_t draft(int32_t seq, int32_t last, int32_t n_max, float p_min, std::vector<int32_t> & out) override {
        std::vector<float> p;
        return draft_p(seq, last, n_max, p_min, out, p);
    }

    int32_t draft_p(int32_t seq, int32_t last, int32_t n_max, float p_min, std::vector<int32_t> & out,
                    std::vector<float> & p_out) override {
        out.clear();
        p_out.clear();
        need(seq);
        if (!mtp_ || n_max <= 0) { return 0; }
        SeqGpu & st = *seqs_[(size_t) seq];
        if (st.len <= 0) { throw error("draft: sequence is empty"); }
        if (last < 0 || (uint32_t) last >= info_.n_vocab) {
            throw error("draft: token " + std::to_string(last) + " is outside the vocabulary");
        }
        const int64_t n_keep = std::max<int64_t>(0, st.len - 1);
        int32_t tok = last;
        if (tp_) {
            try {
                for (int32_t i = 0; i < n_max; ++i) {
                    int32_t best = -1;
                    float   p_top = 0.0f;
                    if (i == 0 && !st.mtp_pend_toks.empty() && !st.mtp_pend_from_pos0 &&
                        (int) st.mtp_pend_toks.size() + 1 <= kVerifyWindow) {
                        // Fuse deferred MTP catchup of accepted tokens + draft 0 into ONE TP CUDA Graph launch!
                        const int k = (int) st.mtp_pend_toks.size();
                        const int64_t kv_n0 = std::max<int64_t>(0, st.len - (int64_t) k - 1);
                        std::vector<int32_t> fused_toks(st.mtp_pend_toks);
                        fused_toks.push_back(tok);
                        for (int di = 0; di < tp_n_; ++di) {
                            DevCtx & d = devs_[(size_t) di];
                            cudaSetDevice(d.runtime);
                            st.mtp_kv_tp[(size_t) di].n = kv_n0;
                            NCCK(cudaMemcpyAsync(d.ws.streams, st.prev_h_tp[(size_t) di], (size_t) E_ * sizeof(float),
                                                 cudaMemcpyDeviceToDevice, d.stream));
                            if (k > 1) {
                                NCCK(cudaMemcpyAsync(d.ws.streams + E_, vw_last_h_tp_[(size_t) di],
                                                     (size_t) (k - 1) * E_ * sizeof(float),
                                                     cudaMemcpyDeviceToDevice, d.stream));
                            }
                            NCCK(cudaMemcpyAsync(d.ws.streams + (size_t) k * E_, st.last_h_tp[(size_t) di],
                                                 (size_t) E_ * sizeof(float), cudaMemcpyDeviceToDevice, d.stream));
                        }
                        st.mtp_pend_toks.clear();
                        st.mtp_pend_from_pos0 = false;
                        run_mtp_batch_tp(st, fused_toks.data(), k + 1, /*h_src_mode=*/0, /*want_h_out=*/true,
                                         /*want_logits=*/true, /*want_top=*/true, &best, &p_top);
                    } else {
                        if (i == 0) {
                            flush_mtp_tp(st);
                            for (int di = 0; di < tp_n_; ++di) {
                                cudaSetDevice(devs_[(size_t) di].runtime);
                                st.mtp_kv_tp[(size_t) di].n = n_keep;
                                NCCK(cudaMemcpyAsync(st.draft_h_tp[(size_t) di], st.last_h_tp[(size_t) di],
                                                     (size_t) E_ * sizeof(float), cudaMemcpyDeviceToDevice,
                                                     devs_[(size_t) di].stream));
                            }
                        }
                        run_mtp_batch_tp(st, &tok, 1, /*h_src_mode=*/1, /*want_h_out=*/true,
                                         /*want_logits=*/true, /*want_top=*/true, &best, &p_top);
                    }
                    if (best < 0 || p_top < p_min) { break; }
                    out.push_back(best);
                    p_out.push_back(p_top);
                    tok = best;
                }
            } catch (...) {
                for (auto & kv : st.mtp_kv_tp) { kv.n = n_keep; }
                throw;
            }
            for (auto & kv : st.mtp_kv_tp) { kv.n = n_keep; }
            return (int32_t) out.size();
        }
        cudaSetDevice(devs_[0].runtime);
        st.mtp_kv.n = n_keep;
        NCCK(cudaMemcpy(st.draft_h, st.last_h, (size_t) E_ * sizeof(float), cudaMemcpyDeviceToDevice));
        try {
            for (int32_t i = 0; i < n_max; ++i) {
                run_mtp_step(st, tok, st.draft_h, /*want_h_out=*/true, st.prev_h, /*want_logits=*/true);
                NCCK(cudaMemcpy(st.draft_h, st.prev_h, (size_t) E_ * sizeof(float), cudaMemcpyDeviceToDevice));
                int32_t best = -1;
                float   p_top = 0.0f;
                compute_logits_top(devs_[0].ws, best, p_top);
                if (best < 0 || p_top < p_min) { break; }
                out.push_back(best);
                p_out.push_back(p_top);
                tok = best;
            }
        } catch (...) {
            st.mtp_kv.n = n_keep;
            throw;
        }
        st.mtp_kv.n = n_keep;
        sync_exp_stats();
        return (int32_t) out.size();
    }

    bool draft_row(int32_t seq, int32_t last, bool first, std::vector<float> & row, float & p_top) override {
        row.clear();
        p_top = 0.0f;
        need(seq);
        if (!mtp_) { return false; }
        SeqGpu & st = *seqs_[(size_t) seq];
        if (st.len <= 0) { return false; }
        if (last < 0 || (uint32_t) last >= info_.n_vocab) {
            throw error("draft_row: token " + std::to_string(last) + " is outside the vocabulary");
        }
        if (tp_) {
            if (first) {
                flush_mtp_tp(st);
                const int64_t n_keep = std::max<int64_t>(0, st.len - 1);
                for (int di = 0; di < tp_n_; ++di) {
                    cudaSetDevice(devs_[(size_t) di].runtime);
                    st.mtp_kv_tp[(size_t) di].n = n_keep;
                    NCCK(cudaMemcpyAsync(st.draft_h_tp[(size_t) di], st.last_h_tp[(size_t) di],
                                         (size_t) E_ * sizeof(float), cudaMemcpyDeviceToDevice,
                                         devs_[(size_t) di].stream));
                }
            }
            int32_t best = -1;
            run_mtp_batch_tp(st, &last, 1, /*h_src_mode=*/1, /*want_h_out=*/true,
                             /*want_logits=*/true, /*want_top=*/true, &best, &p_top);
            if (best < 0) { return false; }
            row.resize((size_t) m_.hp.n_vocab);
            for (int di = 0; di < tp_n_; ++di) {
                const TpShard & sh = devs_[(size_t) di].sh;
                cudaSetDevice(devs_[(size_t) di].runtime);
                NCCK(cudaMemcpy(row.data() + (size_t) sh.v0, devs_[(size_t) di].ws.logits,
                                (size_t) sh.v_n * sizeof(float), cudaMemcpyDeviceToHost));
            }
            return true;
        }
        cudaSetDevice(devs_[0].runtime);
        if (first) {
            st.mtp_kv.n = std::max<int64_t>(0, st.len - 1);
            NCCK(cudaMemcpy(st.draft_h, st.last_h, (size_t) E_ * sizeof(float), cudaMemcpyDeviceToDevice));
        }
        run_mtp_step(st, last, st.draft_h, /*want_h_out=*/true, st.prev_h, /*want_logits=*/true);
        NCCK(cudaMemcpy(st.draft_h, st.prev_h, (size_t) E_ * sizeof(float), cudaMemcpyDeviceToDevice));
        int32_t best = -1;
        compute_logits_top(devs_[0].ws, best, p_top);
        if (best < 0) { return false; }
        row.resize((size_t) m_.hp.n_vocab);
        NCCK(cudaMemcpy(row.data(), devs_[0].ws.logits, (size_t) m_.hp.n_vocab * sizeof(float),
                        cudaMemcpyDeviceToHost));
        sync_exp_stats();
        return true;
    }

    bool draft_nucleus(int32_t seq, int32_t last, bool first, top_nucleus & out, float & p_top) override {
        out.ok = false;
        out.n  = 0;
        p_top  = 0.0f;
#if defined(MAYA_USE_SYCL)
        (void) seq; (void) last; (void) first;
        return false;
#else
        need(seq);
        if (!mtp_) { return false; }
        SeqGpu & st = *seqs_[(size_t) seq];
        if (st.len <= 0) { return false; }
        if (last < 0 || (uint32_t) last >= info_.n_vocab) {
            throw error("draft_nucleus: token " + std::to_string(last) + " is outside the vocabulary");
        }
        if (tp_) {
            int32_t best = -1;
            if (first && !st.mtp_pend_toks.empty() && !st.mtp_pend_from_pos0 &&
                (int) st.mtp_pend_toks.size() + 1 <= kVerifyWindow) {
                const int k = (int) st.mtp_pend_toks.size();
                const int64_t kv_n0 = std::max<int64_t>(0, st.len - (int64_t) k - 1);
                std::vector<int32_t> fused_toks(st.mtp_pend_toks);
                fused_toks.push_back(last);
                for (int di = 0; di < tp_n_; ++di) {
                    DevCtx & d = devs_[(size_t) di];
                    cudaSetDevice(d.runtime);
                    st.mtp_kv_tp[(size_t) di].n = kv_n0;
                    NCCK(cudaMemcpyAsync(d.ws.streams, st.prev_h_tp[(size_t) di], (size_t) E_ * sizeof(float),
                                         cudaMemcpyDeviceToDevice, d.stream));
                    if (k > 1) {
                        NCCK(cudaMemcpyAsync(d.ws.streams + E_, vw_last_h_tp_[(size_t) di],
                                             (size_t) (k - 1) * E_ * sizeof(float),
                                             cudaMemcpyDeviceToDevice, d.stream));
                    }
                    NCCK(cudaMemcpyAsync(d.ws.streams + (size_t) k * E_, st.last_h_tp[(size_t) di],
                                         (size_t) E_ * sizeof(float), cudaMemcpyDeviceToDevice, d.stream));
                }
                st.mtp_pend_toks.clear();
                st.mtp_pend_from_pos0 = false;
                run_mtp_batch_tp(st, fused_toks.data(), k + 1, /*h_src_mode=*/0, /*want_h_out=*/true,
                                 /*want_logits=*/true, /*want_top=*/true, &best, &p_top);
            } else {
                if (first) {
                    flush_mtp_tp(st);
                    const int64_t n_keep = std::max<int64_t>(0, st.len - 1);
                    for (int di = 0; di < tp_n_; ++di) {
                        cudaSetDevice(devs_[(size_t) di].runtime);
                        st.mtp_kv_tp[(size_t) di].n = n_keep;
                        NCCK(cudaMemcpyAsync(st.draft_h_tp[(size_t) di], st.last_h_tp[(size_t) di],
                                             (size_t) E_ * sizeof(float), cudaMemcpyDeviceToDevice,
                                             devs_[(size_t) di].stream));
                    }
                }
                run_mtp_batch_tp(st, &last, 1, /*h_src_mode=*/1, /*want_h_out=*/true,
                                 /*want_logits=*/true, /*want_top=*/true, &best, &p_top);
            }
            if (best < 0) { return false; }
            std::vector<top_nucleus> nucs;
            if (!extract_nucleus_rows(1, 0, 1.0f, 0.0f, nucs, /*check_cover=*/false) || nucs.empty()) {
                return false;
            }
            out = nucs[0];
            return out.ok;
        }
        cudaSetDevice(devs_[0].runtime);
        if (first) {
            st.mtp_kv.n = std::max<int64_t>(0, st.len - 1);
            NCCK(cudaMemcpy(st.draft_h, st.last_h, (size_t) E_ * sizeof(float), cudaMemcpyDeviceToDevice));
        }
        run_mtp_step(st, last, st.draft_h, /*want_h_out=*/true, st.prev_h, /*want_logits=*/true);
        NCCK(cudaMemcpy(st.draft_h, st.prev_h, (size_t) E_ * sizeof(float), cudaMemcpyDeviceToDevice));
        int32_t best = -1;
        compute_logits_top(devs_[0].ws, best, p_top);
        if (best < 0) { return false; }
        std::vector<top_nucleus> nucs;
        if (!extract_nucleus_rows(1, 0, 1.0f, 0.0f, nucs, /*check_cover=*/false) || nucs.empty()) {
            return false;
        }
        out = nucs[0];
        sync_exp_stats();
        return out.ok;
#endif
    }

  private:
    struct SeqGpu {
        int64_t len = 0;
        struct GdpSt { int di = 0; float * conv_hist = nullptr; float * s = nullptr; size_t conv_bytes = 0, s_bytes = 0; };
        struct KvSt { int di = 0; uint8_t * k = nullptr, * v = nullptr, * idx_k = nullptr; int64_t n = 0; };
        std::vector<GdpSt> gdp;
        std::vector<KvSt> kv;
        KvSt mtp_kv;
        std::vector<KvSt> mtp_kv_tp;
        float * last_h = nullptr;
        float * prev_h = nullptr;
        float * draft_h = nullptr;
        std::vector<float *> last_h_tp, prev_h_tp, draft_h_tp;
        std::vector<int32_t> mtp_pend_toks;
        bool                 mtp_pend_from_pos0 = false;
        bool    vw_active = false;
        int64_t vw_len0 = 0;
        int64_t vw_n = 0;
    };
    struct VwGdp {
        int     di = 0;
        float * conv = nullptr;
        float * s = nullptr;
        size_t  conv_bytes = 0, s_bytes = 0;
    };
    std::vector<VwGdp> vw_gdp_;
    float * vw_last_h_ = nullptr;
    std::vector<float *> vw_last_h_tp_;
    struct RpData { int64_t pos = 0; std::vector<uint8_t> bytes; };

    static size_t kv_row_bytes(int mode, int64_t dim) {
        if (mode == 0) { return (size_t) dim * sizeof(float); }
        if (mode == 1) { return (size_t) dim * sizeof(uint16_t); }
        if (dim % 32 == 0) { return (size_t) (dim / 32) * 34u; }
        return (size_t) dim * sizeof(uint16_t);
    }

    static std::string strf_(const char * f, ...) {
        char buf[512];
        va_list ap;
        va_start(ap, f);
        std::vsnprintf(buf, sizeof buf, f, ap);
        va_end(ap);
        return buf;
    }
    static std::string strf_gib(double bytes) {
        return strf_("%.1fGiB", bytes / (double) (1u << 30));
    }
    void need(int32_t seq) const {
        if (seq < 0 || (size_t) seq >= seqs_.size() || !seqs_[(size_t) seq]) {
            throw error(strf_("cuda backend: no sequence %d", seq));
        }
    }
    const model & m_;
    cuda_backend_options opt_;
    backend_info info_;
    backend_memory mem_;
    backend_counters counters_;
    uint64_t weights_bytes_ = 0;
    uint64_t uma_direct_bytes_ = 0;
    int      batch_max_ = kBatchMax;
    int      idx_batch_max_ = 1;
    int      gdp_wy_mode_ = 1;
    uint64_t ram_bytes_ = 0;
    uint64_t rp_bytes_ = 0;
    struct RegRegion {
        const uint8_t * host_base = nullptr;
        uint8_t *       dev_base  = nullptr;
        uint64_t        size      = 0;
        int             runtime_dev = 0;
    };
    struct HostRegGuard {
        std::vector<RegRegion> regions;
        void clear() {
            for (const auto & r : regions) {
                if (r.host_base) {
                    cudaSetDevice(r.runtime_dev);
                    (void) cudaHostUnregister(const_cast<uint8_t *>(r.host_base));
                }
            }
            regions.clear();
        }
        ~HostRegGuard() { clear(); }
    };
    HostRegGuard host_regs_;
    bool     any_offload_ = false;
    bool     promote_enabled_ = false;
    uint64_t promote_tok_acc_ = 0;
    uint64_t promote_step_ = 0;
    uint64_t host_vram_hits_ = 0;
    uint64_t host_vram_lookups_ = 0;
    uint64_t exp_ram_hits_ = 0;
    uint64_t exp_ssd_hits_ = 0;
    uint64_t exp_swaps_ = 0;
    std::vector<uint32_t> h_exp_counts_tmp_;
    std::vector<void *> host_pinned_allocs_;
    std::vector<void *> plain_ram_allocs_;
    std::vector<int32_t> h_rids_;
#if defined(MAYA_USE_HIP)
    std::vector<int32_t> sdma_csr_pairs_;
#endif
    bool token_embd_on_host_ = false;
    bool mtp_token_embd_on_host_ = false;
    uint8_t * token_embd_mapped_d_ = nullptr;
    bool use_vram_stage_ = false;
    bool hot_swap_ = false;
    int wave_pair_cap_ = 2048;
    int64_t E_ = 0, S_ = 0, H_ = 0, D_ = 0, Vd_ = 0, Id_ = 0, Ih_ = 0, G_ = 0, K_ = 0, Vh_ = 0;
    int64_t GdpD_ = 0, GdpV_ = 0, R_ = 3, L_ = 0, Fx_ = 0, Fdense_ = 0;
    uint32_t n_layer_ = 0, n_exp_ = 0, k_ = 0, topk_ = 0;
    float rms_eps_ = 0, ln_eps_ = 0, attn_scale_ = 0, idx_scale_ = 0;
    int kv_mode_ = 0;
    std::string kv_str_;
    std::vector<DevCtx> devs_;
    std::vector<LayerGpu> layers_;
    std::vector<std::vector<LayerGpu>> layers_tp_;
    std::vector<LayerGpu> mtp_tp_;
    std::vector<DevMat> mtp_output_tp_;
    LayerGpu mtp_layer_;
    bool mtp_ = false;
    bool tp_ = false;
    bool mtp_output_shared_ = false;
    bool ar_p2p_ = false;
    bool ar_f16_ = true;
    bool tf32_ok_ = true;
    std::unique_ptr<nc::thread_pool> ar_pool_;
    int tp_n_ = 1;
    // Mixed-GPU (discrete lead(s) + unified-memory helper) state
    bool mixed_helper_ = false;
    bool mixed_overlap_ = true;
    bool mixed_sync_host_ = false;
    bool mixed_zerocopy_ = false;
    bool mixed_lead_zerocopy_ = false;
    bool mixed_decode_helper_all_ = false;
#if defined(MAYA_USE_HIP)
    bool moe_wmma_enabled_ = true;
#endif
    int  helper_di_ = -1;
    int  n_lead_devs_ = 0;
    int  exch_slot_ = 0;
    uint64_t rebalance_tokens_ = 0;
    uint64_t rebalance_every_ = 512;
    uint64_t mixed_rebalance_swaps_ = 0;
    std::string profile_path_;
    std::vector<std::vector<uint64_t>> loaded_profile_hits_;
    struct HelperExchSlot {
        uint32_t * h_req = nullptr;  // packed [T*L floats | T*k int32 | T*k floats]
        float *    h_out = nullptr;  // [T*L floats]
        uint32_t * d_helper_req = nullptr;
        float *    d_helper_out = nullptr;
        uint32_t * d_lead_req = nullptr;
        float *    d_lead_out = nullptr;
    };
    std::vector<HelperExchSlot> exch_;

    void init_profile_path() {
        const char * env = std::getenv("MAYA_NC_PROFILE");
        if (env && *env) {
            if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 ||
                std::strcmp(env, "false") == 0 || std::strcmp(env, "none") == 0) {
                profile_path_.clear();
                return;
            }
            if (std::strcmp(env, "auto") != 0) {
                profile_path_ = env;
                return;
            }
        }
        if (!m_.files().empty()) {
            profile_path_ = m_.files()[0] + ".nc_eprof";
        }
    }

    void load_expert_profile() {
        loaded_profile_hits_.clear();
        if (profile_path_.empty() || n_exp_ == 0) { return; }
        std::ifstream f(profile_path_, std::ios::binary);
        if (!f) { return; }
        char magic[8] = {};
        f.read(magic, 8);
        if (!f || std::memcmp(magic, "NCEPROF1", 8) != 0) { return; }
        uint32_t nl = 0, ne = 0, hm = 0;
        f.read(reinterpret_cast<char *>(&nl), 4);
        f.read(reinterpret_cast<char *>(&ne), 4);
        f.read(reinterpret_cast<char *>(&hm), 4);
        if (!f || nl != n_layer_ || ne != n_exp_) { return; }
        const size_t total_layers = (size_t) nl + (hm ? 1u : 0u);
        std::vector<std::vector<uint64_t>> hits(total_layers, std::vector<uint64_t>(ne, 0));
        for (size_t il = 0; il < total_layers; ++il) {
            f.read(reinterpret_cast<char *>(hits[il].data()), (std::streamsize) ((size_t) ne * sizeof(uint64_t)));
            if (!f) { return; }
        }
        loaded_profile_hits_ = std::move(hits);
    }

    void save_expert_profile() const {
        if (profile_path_.empty() || n_exp_ == 0) { return; }
        const std::string tmp = profile_path_ + ".tmp";
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) { return; }
        const char magic[8] = {'N', 'C', 'E', 'P', 'R', 'O', 'F', '1'};
        const uint32_t nl = n_layer_;
        const uint32_t ne = n_exp_;
        const uint32_t hm = mtp_ ? 1u : 0u;
        f.write(magic, 8);
        f.write(reinterpret_cast<const char *>(&nl), 4);
        f.write(reinterpret_cast<const char *>(&ne), 4);
        f.write(reinterpret_cast<const char *>(&hm), 4);
        std::vector<uint64_t> zeros(ne, 0);
        for (uint32_t il = 0; il < n_layer_; ++il) {
            const auto & v = (il < layers_.size() && layers_[il].mixed_exp_hits.size() == ne) ? layers_[il].mixed_exp_hits : zeros;
            f.write(reinterpret_cast<const char *>(v.data()), (std::streamsize) ((size_t) ne * sizeof(uint64_t)));
        }
        if (mtp_) {
            const auto & v = (mtp_layer_.mixed_exp_hits.size() == ne) ? mtp_layer_.mixed_exp_hits : zeros;
            f.write(reinterpret_cast<const char *>(v.data()), (std::streamsize) ((size_t) ne * sizeof(uint64_t)));
        }
        f.flush();
        if (!f.good()) {
            f.close();
            std::remove(tmp.c_str());
            return;
        }
        f.close();
        std::remove(profile_path_.c_str());
        std::rename(tmp.c_str(), profile_path_.c_str());
    }

    void init_helper_exchange() {
        for (size_t di = 0; di < devs_.size(); ++di) {
            cudaSetDevice(devs_[di].runtime);
            for (int s = 0; s < 2; ++s) {
                if ((int) di == helper_di_) {
                    NCCK(cudaEventCreateWithFlags(&devs_[di].ev_done[s], cudaEventDisableTiming));
                } else {
                    NCCK(cudaEventCreateWithFlags(&devs_[di].ev_req[s], cudaEventDisableTiming));
                }
            }
        }
    }

    int alloc_helper_exch_slot() {
#if defined(MAYA_USE_HIP)
        const unsigned int exch_flags = cudaHostAllocMapped | cudaHostAllocPortable | hipHostMallocCoherent;
#else
        const unsigned int exch_flags = cudaHostAllocMapped | cudaHostAllocPortable;
#endif
        const size_t req_words = (size_t) batch_max_ * (size_t) std::max<int64_t>(1, L_ + 2 * (int64_t) std::max<uint32_t>(1, k_));
        const size_t req_b = req_words * sizeof(uint32_t);
        const size_t out_b = (size_t) batch_max_ * (size_t) std::max<int64_t>(L_, 1) * sizeof(float);
        HelperExchSlot slot;
        cudaSetDevice(devs_[0].runtime);
        NCCK(cudaHostAlloc(&slot.h_req, req_b, exch_flags));
        NCCK(cudaHostAlloc(&slot.h_out, out_b, exch_flags));
        host_pinned_allocs_.push_back(slot.h_req);
        host_pinned_allocs_.push_back(slot.h_out);
        ram_bytes_ += (uint64_t) (req_b + out_b);
        if (mixed_lead_zerocopy_) {
            cudaSetDevice(devs_[0].runtime);
            if (cudaHostGetDevicePointer(&slot.d_lead_req, slot.h_req, 0) != cudaSuccess ||
                cudaHostGetDevicePointer(&slot.d_lead_out, slot.h_out, 0) != cudaSuccess) {
                mixed_lead_zerocopy_ = false;
                slot.d_lead_req = nullptr;
                slot.d_lead_out = nullptr;
            }
        }
        if (mixed_zerocopy_) {
            cudaSetDevice(devs_[(size_t) helper_di_].runtime);
            if (cudaHostGetDevicePointer(&slot.d_helper_req, slot.h_req, 0) != cudaSuccess ||
                cudaHostGetDevicePointer(&slot.d_helper_out, slot.h_out, 0) != cudaSuccess) {
                mixed_zerocopy_ = false;
                slot.d_helper_req = nullptr;
                slot.d_helper_out = nullptr;
            }
        }
        const int idx = (int) exch_.size();
        exch_.push_back(slot);
        return idx;
    }

    void process_expert_hits_and_rebalance(int T, bool force_boundary = false) {
        if (!mixed_helper_) { return; }
        auto tally_layer = [&](LayerGpu & l) {
            if (!l.has_helper || !l.has_ids_pending || l.exch_idx < 0) { return; }
            l.has_ids_pending = false;
            const size_t lat_u32 = l.last_req_bf16
                                       ? ((size_t) l.last_T_recorded * (size_t) L_ / 2u)
                                       : ((size_t) l.last_T_recorded * (size_t) L_);
            const int32_t * ids = reinterpret_cast<const int32_t *>(
                exch_[(size_t) l.exch_idx].h_req + lat_u32);
            const int n = l.last_T_recorded * (int) k_;
            for (int i = 0; i < n; ++i) {
                const int32_t eid = ids[i];
                if (eid < 0 || (uint32_t) eid >= n_exp_) { continue; }
                ++l.mixed_exp_hits[(size_t) eid];
                l.exp_score[(size_t) eid] += 1.0f;
                ++counters_.expert_lookups;
                if (l.exp_loc[(size_t) eid] == 0) {
                    ++counters_.expert_hits;
                }
            }
        };
        for (auto & l : layers_) { tally_layer(l); }
        if (mtp_) { tally_layer(mtp_layer_); }

        rebalance_tokens_ += (uint64_t) std::max(0, T);
        if (rebalance_every_ == 0) { return; }
        const uint64_t thresh = force_boundary ? std::min<uint64_t>(64, rebalance_every_) : rebalance_every_;
        if (rebalance_tokens_ < thresh) { return; }
        rebalance_tokens_ = 0;

        auto rebalance_layer = [&](LayerGpu & l) {
            if (!l.has_helper || l.n_lead_exp == 0 || l.n_helper_exp == 0) { return; }
            std::vector<uint32_t> lead_es, helper_es;
            lead_es.reserve(l.n_lead_exp);
            helper_es.reserve(l.n_helper_exp);
            for (uint32_t e = 0; e < n_exp_; ++e) {
                if (l.exp_loc[e] == 0) { lead_es.push_back(e); }
                else if (l.exp_loc[e] == 1) { helper_es.push_back(e); }
            }
            if (lead_es.empty() || helper_es.empty()) { return; }
            std::sort(lead_es.begin(), lead_es.end(), [&](uint32_t a, uint32_t b) {
                return l.exp_score[a] < l.exp_score[b];
            });
            std::sort(helper_es.begin(), helper_es.end(), [&](uint32_t a, uint32_t b) {
                return l.exp_score[a] > l.exp_score[b];
            });
            static constexpr size_t kMaxSwapsPerLayer = 2;
            const size_t lim = std::min({kMaxSwapsPerLayer, lead_es.size(), helper_es.size()});
            bool swapped = false;
            for (size_t i = 0; i < lim; ++i) {
                const uint32_t cold_e = lead_es[i];
                const uint32_t hot_e  = helper_es[i];
                if (l.exp_score[hot_e] <= l.exp_score[cold_e] * 1.25f + 2.0f) { break; }
                const uint8_t * lead_up_slot   = l.up_ptrs_h[cold_e];
                const uint8_t * lead_dn_slot   = l.dn_ptrs_h[cold_e];
                const uint8_t * helper_up_slot = l.helper_up_ptrs_h[hot_e];
                const uint8_t * helper_dn_slot = l.helper_dn_ptrs_h[hot_e];
                if (!lead_up_slot || !lead_dn_slot || !helper_up_slot || !helper_dn_slot) { break; }

                cudaSetDevice(devs_[(size_t) l.di].runtime);
                NCCK(cudaMemcpy(const_cast<uint8_t *>(lead_up_slot),
                                l.h_up_src + (size_t) hot_e * l.up_stride, l.up_stride, cudaMemcpyHostToDevice));
                NCCK(cudaMemcpy(const_cast<uint8_t *>(lead_dn_slot),
                                l.h_dn_src + (size_t) hot_e * l.dn_stride, l.dn_stride, cudaMemcpyHostToDevice));

                if (l.helper_up_direct && l.helper_dn_direct) {
                    l.helper_up_ptrs_h[cold_e] = l.helper_up_direct + (size_t) cold_e * l.up_stride;
                    l.helper_dn_ptrs_h[cold_e] = l.helper_dn_direct + (size_t) cold_e * l.dn_stride;
                } else {
                    cudaSetDevice(devs_[(size_t) helper_di_].runtime);
                    NCCK(cudaMemcpy(const_cast<uint8_t *>(helper_up_slot),
                                    l.h_up_src + (size_t) cold_e * l.up_stride, l.up_stride, cudaMemcpyHostToDevice));
                    NCCK(cudaMemcpy(const_cast<uint8_t *>(helper_dn_slot),
                                    l.h_dn_src + (size_t) cold_e * l.dn_stride, l.dn_stride, cudaMemcpyHostToDevice));
                    l.helper_up_ptrs_h[cold_e] = helper_up_slot;
                    l.helper_dn_ptrs_h[cold_e] = helper_dn_slot;
                }

                l.up_ptrs_h[hot_e]          = lead_up_slot;
                l.dn_ptrs_h[hot_e]          = lead_dn_slot;
                l.up_ptrs_h[cold_e]         = nullptr;
                l.dn_ptrs_h[cold_e]         = nullptr;
                l.helper_up_ptrs_h[hot_e]   = nullptr;
                l.helper_dn_ptrs_h[hot_e]   = nullptr;
                l.exp_loc[hot_e]            = 0;
                l.exp_loc[cold_e]           = 1;
                ++mixed_rebalance_swaps_;
                swapped = true;
            }
            if (swapped) {
                const size_t tbytes = (size_t) n_exp_ * sizeof(const uint8_t *);
                cudaSetDevice(devs_[(size_t) l.di].runtime);
                NCCK(cudaMemcpy(const_cast<const uint8_t **>(l.up_table_d), l.up_ptrs_h.data(), tbytes,
                                cudaMemcpyHostToDevice));
                NCCK(cudaMemcpy(const_cast<const uint8_t **>(l.dn_table_d), l.dn_ptrs_h.data(), tbytes,
                                cudaMemcpyHostToDevice));
                cudaSetDevice(devs_[(size_t) helper_di_].runtime);
                NCCK(cudaMemcpy(const_cast<const uint8_t **>(l.helper_up_table_d), l.helper_up_ptrs_h.data(), tbytes,
                                cudaMemcpyHostToDevice));
                NCCK(cudaMemcpy(const_cast<const uint8_t **>(l.helper_dn_table_d), l.helper_dn_ptrs_h.data(), tbytes,
                                cudaMemcpyHostToDevice));
            }
            for (float & s : l.exp_score) { s *= 0.95f; }
        };
        for (auto & l : layers_) { rebalance_layer(l); }
        if (mtp_) { rebalance_layer(mtp_layer_); }
    }
    std::vector<double> tp_w_;
    TpArBuf ar_buf_{};
    uint32_t ar_seq_base_ = 0;
    float * h_ar_out_ = nullptr;
    float * d_ar_out_ = nullptr;
    uint32_t * h_ar_fout_ = nullptr;
    uint32_t * d_ar_fout_ = nullptr;
    int32_t * h_draft_id_ = nullptr;
    int32_t * d_draft_id_ = nullptr;
    float * h_draft_ptop_ = nullptr;
    float * d_draft_ptop_ = nullptr;
    struct TpGraphKey {
        const SeqGpu * seq = nullptr;
        int            T = 0;
        uint8_t        use_sel = 0;
        uint8_t        save_vw = 0;
        uint8_t        mode = 0;  // 0: no logits, 1: last argmax, 2: last full, 3: all argmax, 4: all full
        bool operator<(const TpGraphKey & o) const {
            if (seq != o.seq) { return seq < o.seq; }
            if (T != o.T) { return T < o.T; }
            if (use_sel != o.use_sel) { return use_sel < o.use_sel; }
            if (save_vw != o.save_vw) { return save_vw < o.save_vw; }
            return mode < o.mode;
        }
    };
    struct TpGraphEntry {
        cudaGraphExec_t execs[kMaxTpDevs] = {};
        uint32_t        n_syncs = 0;
    };
    std::map<TpGraphKey, TpGraphEntry> tp_graphs_;
    std::map<TpGraphKey, TpGraphEntry> mtp_graphs_;
    struct PipeSeg {
        int      di = 0;
        uint32_t il0 = 0, il1 = 0;
    };
    struct PipeGraphEntry {
        std::vector<cudaGraphExec_t> execs;
        cudaGraphExec_t              head_exec = nullptr;
    };
    std::vector<PipeSeg> pipe_segs_;
    std::map<TpGraphKey, PipeGraphEntry> pipe_graphs_;
    std::vector<std::unique_ptr<tiers::DirectFile>> m_files_, mtp_files_;
    bool any_ssd_ = false, any_ram_ = false, cpu_moe_ = false, direct_io_ok_ = false;
    std::vector<std::unique_ptr<nc::thread_pool>> moe_cpu_pools_;
    std::vector<nc::thread_pool *> moe_cpu_pool_ptrs_;
    int moe_numa_n_ = 1, moe_cpu_threads_ = 0;
    nc::CpuMoeScratch moe_cpu_scratch_;
    std::vector<int32_t> moe_g_cnt_, moe_c_cnt_, moe_g_pos_, moe_c_pos_, moe_c_off_, moe_c_toks_;
    std::vector<float>   moe_c_wts_;
    std::vector<const uint8_t *> moe_c_up_ptrs_[nc::kMaxNumaPools];
    std::vector<const uint8_t *> moe_c_dn_ptrs_[nc::kMaxNumaPools];
    std::vector<void *> host_plain_allocs_;
    int32_t * h_moe_ids_ = nullptr;
    float *   h_moe_wts_ = nullptr;
    float *   h_moe_lat_ = nullptr;
    float *   h_moe_routed_ = nullptr;
    int32_t * h_vram_uniq_ = nullptr;
    int32_t * h_vram_off_ = nullptr;
    int32_t * h_vram_pairs_ = nullptr;
    uint8_t * h_stage_up_[DevCtx::kStageBanks] = {nullptr, nullptr};
    uint8_t * h_stage_dn_[DevCtx::kStageBanks] = {nullptr, nullptr};
    int32_t * h_stage_meta_[DevCtx::kStageBanks] = {nullptr, nullptr};
    int32_t * h_stage_pairs_ = nullptr;
    std::vector<int32_t> moe_ram_eids_, moe_stage_rslots_, moe_stage_off_;
    std::vector<uint8_t> moe_is_staged_;
    bool   prefill_stage_ok_ = false;
    double est_cpu_us_per_pair_ = 0.0;
    double est_gpu_us_per_exp_ = 0.0;
    std::vector<uint32_t> hot_order_;
    std::vector<uint64_t> exp_counts_;
    std::string profile_out_path_;
    uint64_t ssd_lookups_ = 0, ssd_hits_ = 0;
    std::vector<int> layer_dev_;
    std::vector<int32_t> live_;
    std::vector<std::unique_ptr<SeqGpu>> seqs_;
    uint32_t gdp_count_ = 0, sparse_count_ = 0;
    int32_t n_ctx_ = 0, n_seq_max_ = 0;
    // upload caches: keyed by tensor pointer; all device memory kept and freed in the destructor
    std::unordered_map<const gguf_tensor *, uint8_t *> raw_cache_;
    std::unordered_map<const gguf_tensor *, float *>   vec_cache_;
    std::vector<std::pair<int, uint8_t *>> allocs_;
    // globals
    DevMat token_embd_, output_, mtp_token_embd_, mtp_output_;
    float * output_norm_ = nullptr, * hc_head_read_ = nullptr;
    // host staging and scratch
    float * h_streams_ = nullptr;
    std::vector<float> h_scores_, logits_tmp_;
    std::vector<std::pair<float, int32_t>> h_scored_;
    std::vector<int32_t> h_sel_;
    std::map<int32_t, RpData> rps_;
    int32_t next_rp_ = 0;
    std::vector<float> rows_;
    std::string name_;

    void register_uma_direct_files(bool force_direct) {
        int reg_dev = -1;
        uint64_t reg_budget = 0;
        for (const DevCtx & d : devs_) {
            if (d.integrated && d.can_map_host) {
                reg_dev = d.runtime;
                reg_budget = d.budget;
                break;
            }
        }
        if (reg_dev < 0) { return; }
        std::vector<std::pair<const uint8_t *, uint64_t>> parts;
        uint64_t total_reg_bytes = 0;
        auto collect = [&](const gguf_model_file * gf) {
            if (!gf) { return; }
            for (size_t i = 0; i < gf->mapped_part_count(); ++i) {
                const uint8_t * p = gf->part_data(i);
                const uint64_t  s = gf->part_size(i);
                if (!p || s == 0) { continue; }
                bool dup = false;
                for (const auto & e : parts) {
                    if (e.first == p) { dup = true; break; }
                }
                if (!dup) {
                    parts.emplace_back(p, s);
                    total_reg_bytes += s;
                }
            }
        };
        collect(&m_.file());
        collect(m_.mtp_file());
        if (parts.empty()) { return; }
        if (!force_direct && total_reg_bytes > reg_budget) {
            std::fprintf(stderr,
                         "nemochonk: skipping whole-file UMA direct-read (files %.1f GiB > budget %.1f GiB); using tiered placement\n",
                         (double) total_reg_bytes / (double) (1ull << 30),
                         (double) reg_budget / (double) (1ull << 30));
            return;
        }

        cudaSetDevice(reg_dev);
        for (const auto & part : parts) {
            void * hp = const_cast<uint8_t *>(part.first);
            const size_t sz = (size_t) part.second;
            cudaError_t err = cudaHostRegister(hp, sz, cudaHostRegisterMapped | cudaHostRegisterReadOnly);
            if (err != cudaSuccess) {
                (void) cudaGetLastError();
                err = cudaHostRegister(hp, sz, cudaHostRegisterMapped);
            }
            if (err != cudaSuccess) {
                std::fprintf(stderr,
                             "nemochonk: UMA direct-read registration failed for %.1f GiB shard (%s); falling back to device copy\n",
                             (double) part.second / (double) (1ull << 30), cudaGetErrorString(err));
                (void) cudaGetLastError();
                host_regs_.clear();
                return;
            }
            uint8_t * dp = nullptr;
            err = cudaHostGetDevicePointer(&dp, hp, 0);
            if (err != cudaSuccess || !dp) {
                std::fprintf(stderr,
                             "nemochonk: UMA direct-read device pointer lookup failed (%s); falling back to device copy\n",
                             cudaGetErrorString(err));
                (void) cudaGetLastError();
                (void) cudaHostUnregister(hp);
                host_regs_.clear();
                return;
            }
            host_regs_.regions.push_back(RegRegion{part.first, dp, part.second, reg_dev});
        }
        for (DevCtx & d : devs_) {
            if (d.integrated && d.can_map_host && d.runtime == reg_dev) {
                d.uma_direct = true;
            }
        }
    }

    uint8_t * lookup_direct_ptr(const uint8_t * host_ptr, uint64_t nbytes) const {
        if (!host_ptr || nbytes == 0) { return nullptr; }
        const uintptr_t p = reinterpret_cast<uintptr_t>(host_ptr);
        for (const RegRegion & r : host_regs_.regions) {
            const uintptr_t base = reinterpret_cast<uintptr_t>(r.host_base);
            if (p >= base && p <= base + (uintptr_t) r.size && nbytes <= (uint64_t) ((base + (uintptr_t) r.size) - p)) {
                uint8_t * dp = r.dev_base + (p - base);
                if ((reinterpret_cast<uintptr_t>(dp) & 15u) == 0) {
                    return dp;
                }
            }
        }
        return nullptr;
    }

    uint8_t * raw_view(const gguf_tensor & t, int di, uint64_t & uploaded) {
        auto it = raw_cache_.find(&t);
        if (it != raw_cache_.end()) { return it->second; }
        if (devs_[(size_t) di].uma_direct && t.nbytes > 0) {
            if (uint8_t * dp = lookup_direct_ptr(t.data, t.nbytes)) {
                raw_cache_[&t] = dp;
                uploaded += t.nbytes;
                uma_direct_bytes_ += t.nbytes;
                return dp;
            }
        }
        cudaSetDevice(devs_[(size_t) di].runtime);
        uint8_t * p = nullptr;
        NCCK(cudaMalloc(&p, t.nbytes ? t.nbytes : 1));
        if (t.nbytes) { NCCK(cudaMemcpy(p, t.data, t.nbytes, cudaMemcpyHostToDevice)); }
        raw_cache_[&t] = p;
        allocs_.emplace_back(di, p);
        uploaded += t.nbytes;
        return p;
    }
    float * float_view(const gguf_tensor & t, int di, uint64_t & uploaded) {
        if (t.type == T_F32) { return reinterpret_cast<float *>(raw_view(t, di, uploaded)); }
        auto it = vec_cache_.find(&t);
        if (it != vec_cache_.end()) { return it->second; }
        const std::vector<float> v = tensor_f32(t);
        cudaSetDevice(devs_[(size_t) di].runtime);
        float * p = nullptr;
        NCCK(cudaMalloc(&p, v.size() * sizeof(float)));
        NCCK(cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
        vec_cache_[&t] = p;
        allocs_.emplace_back(di, reinterpret_cast<uint8_t *>(p));
        uploaded += v.size() * sizeof(float);
        return p;
    }
    float * diag_view(const gguf_tensor & t, int di, uint64_t & uploaded) {
        auto it = vec_cache_.find(&t);
        if (it != vec_cache_.end()) { return it->second; }
        const std::vector<float> mix = tensor_f32(t);
        std::vector<float> d((size_t) S_, 1.0f);
        if ((int64_t) mix.size() == S_ * S_) {
            for (int64_t s = 0; s < S_; ++s) { d[(size_t) s] = mix[(size_t) (s * S_ + s)]; }
        }
        cudaSetDevice(devs_[(size_t) di].runtime);
        float * p = nullptr;
        NCCK(cudaMalloc(&p, d.size() * sizeof(float)));
        NCCK(cudaMemcpy(p, d.data(), d.size() * sizeof(float), cudaMemcpyHostToDevice));
        vec_cache_[&t] = p;
        allocs_.emplace_back(di, reinterpret_cast<uint8_t *>(p));
        uploaded += d.size() * sizeof(float);
        return p;
    }

    void upload_globals(uint64_t & uploaded) {
        const int di = 0;
        auto raw = [&](const gguf_tensor * t) -> uint8_t * { return raw_view(*t, di, uploaded); };
        auto mat = [&](const gguf_tensor * t) -> DevMat {
            DevMat dm;
            dm.d = raw(t);
            dm.type = t->type;
            dm.n_in = t->ne[0];
            dm.n_out = t->ne[1];
            dm.rb = row_bytes(t->type, t->ne[0]);
            dm.expert_stride = dm.rb * (uint64_t) t->ne[1];
            return dm;
        };
        auto mat_host = [&](const gguf_tensor * t) -> DevMat {
            DevMat dm;
            dm.d = nullptr;
            dm.type = t->type;
            dm.n_in = t->ne[0];
            dm.n_out = t->ne[1];
            dm.rb = row_bytes(t->type, t->ne[0]);
            dm.expert_stride = dm.rb * (uint64_t) t->ne[1];
            return dm;
        };
        if (token_embd_on_host_) {
            token_embd_ = mat_host(m_.token_embd);
        } else if (token_embd_mapped_d_ != nullptr) {
            token_embd_ = mat_host(m_.token_embd);
            token_embd_.d = token_embd_mapped_d_;
        } else {
            token_embd_ = mat(m_.token_embd);
        }
        output_ = mat(m_.output);
        output_norm_ = float_view(*m_.output_norm, di, uploaded);
        hc_head_read_ = float_view(*m_.hc_head_read, di, uploaded);
        if (mtp_) {
            const gguf_tensor * me = m_.mtp_token_embd ? m_.mtp_token_embd : m_.token_embd;
            if ((token_embd_on_host_ || token_embd_mapped_d_ != nullptr) && me == m_.token_embd) {
                mtp_token_embd_ = token_embd_;
                mtp_token_embd_on_host_ = token_embd_on_host_;
            } else {
                mtp_token_embd_ = mat(me);
                mtp_token_embd_on_host_ = false;
            }
            mtp_output_ = mat(m_.mtp_output ? m_.mtp_output : m_.output);
        }
    }

    void alloc_seq(SeqGpu & s) {
        s.gdp.resize((size_t) gdp_count_ * (size_t) tp_n_);
        s.kv.resize((size_t) sparse_count_ * (size_t) tp_n_);
        const size_t kb = (size_t) n_ctx_ * kv_row_bytes(kv_mode_, D_);
        const size_t vb = (size_t) n_ctx_ * kv_row_bytes(kv_mode_, Vd_);
        const size_t ib = (size_t) n_ctx_ * kv_row_bytes(kv_mode_, Id_);
        if (tp_) {
            for (uint32_t il = 0; il < n_layer_; ++il) {
                const LayerGpu & l0 = layers_tp_[il][0];
                for (int di = 0; di < tp_n_; ++di) {
                    const TpShard & sh = devs_[(size_t) di].sh;
                    cudaSetDevice(devs_[(size_t) di].runtime);
                    if (l0.mixer == mixer_kind::gdp) {
                        const uint64_t conv_bytes = (uint64_t) 3 * (uint64_t) (4 * sh.gdp_d + 3 * sh.gdp_v) * sizeof(float);
                        const uint64_t s_bytes    = (uint64_t) sh.g_n * (uint64_t) Vh_ * (uint64_t) K_ * sizeof(float);
                        auto & g = s.gdp[(size_t) l0.gdp_index * (size_t) tp_n_ + (size_t) di];
                        g.di = di;
                        g.conv_bytes = (size_t) conv_bytes;
                        g.s_bytes = (size_t) s_bytes;
                        NCCK(cudaMalloc(&g.conv_hist, conv_bytes));
                        NCCK(cudaMemset(g.conv_hist, 0, conv_bytes));
                        NCCK(cudaMalloc(&g.s, s_bytes));
                        NCCK(cudaMemset(g.s, 0, s_bytes));
                    } else {
                        auto & kv = s.kv[(size_t) l0.sparse_index * (size_t) tp_n_ + (size_t) di];
                        kv.di = di;
                        kv.n = 0;
                        NCCK(cudaMalloc(&kv.k, kb));
                        NCCK(cudaMalloc(&kv.v, vb));
                        NCCK(cudaMalloc(&kv.idx_k, ib));
                        NCCK(cudaMemset(kv.k, 0, kb));
                        NCCK(cudaMemset(kv.v, 0, vb));
                        NCCK(cudaMemset(kv.idx_k, 0, ib));
                    }
                }
            }
        } else {
            const uint64_t conv_bytes = (uint64_t) 3 * (uint64_t) m_.hp.gdp_channels() * sizeof(float);
            const uint64_t s_bytes = (uint64_t) G_ * Vh_ * K_ * sizeof(float);
            for (uint32_t il = 0; il < n_layer_; ++il) {
                const LayerGpu & l = layers_[il];
                if (l.mixer != mixer_kind::gdp) { continue; }
                auto & g = s.gdp[(size_t) l.gdp_index];
                g.di = l.di;
                g.conv_bytes = (size_t) conv_bytes;
                g.s_bytes = (size_t) s_bytes;
                cudaSetDevice(devs_[(size_t) l.di].runtime);
                NCCK(cudaMalloc(&g.conv_hist, conv_bytes));
                NCCK(cudaMemset(g.conv_hist, 0, conv_bytes));
                NCCK(cudaMalloc(&g.s, s_bytes));
                NCCK(cudaMemset(g.s, 0, s_bytes));
            }
            for (uint32_t il = 0; il < n_layer_; ++il) {
                const LayerGpu & l = layers_[il];
                if (l.mixer != mixer_kind::sparse) { continue; }
                auto & kv = s.kv[(size_t) l.sparse_index];
                kv.di = l.di;
                kv.n = 0;
                cudaSetDevice(devs_[(size_t) l.di].runtime);
                NCCK(cudaMalloc(&kv.k, kb));
                NCCK(cudaMalloc(&kv.v, vb));
                NCCK(cudaMalloc(&kv.idx_k, ib));
                NCCK(cudaMemset(kv.k, 0, kb));
                NCCK(cudaMemset(kv.v, 0, vb));
                NCCK(cudaMemset(kv.idx_k, 0, ib));
            }
        }
        if (mtp_) {
            const size_t hb = (size_t) E_ * sizeof(float);
            if (tp_) {
                s.mtp_kv_tp.resize((size_t) tp_n_);
                s.last_h_tp.assign((size_t) tp_n_, nullptr);
                s.prev_h_tp.assign((size_t) tp_n_, nullptr);
                s.draft_h_tp.assign((size_t) tp_n_, nullptr);
                for (int di = 0; di < tp_n_; ++di) {
                    cudaSetDevice(devs_[(size_t) di].runtime);
                    auto & kv = s.mtp_kv_tp[(size_t) di];
                    kv.di = di;
                    kv.n = 0;
                    NCCK(cudaMalloc(&kv.k, kb));
                    NCCK(cudaMalloc(&kv.v, vb));
                    NCCK(cudaMalloc(&kv.idx_k, ib));
                    NCCK(cudaMemset(kv.k, 0, kb));
                    NCCK(cudaMemset(kv.v, 0, vb));
                    NCCK(cudaMemset(kv.idx_k, 0, ib));
                    NCCK(cudaMalloc(&s.last_h_tp[(size_t) di], hb));
                    NCCK(cudaMalloc(&s.prev_h_tp[(size_t) di], hb));
                    NCCK(cudaMalloc(&s.draft_h_tp[(size_t) di], hb));
                    NCCK(cudaMemset(s.last_h_tp[(size_t) di], 0, hb));
                    NCCK(cudaMemset(s.prev_h_tp[(size_t) di], 0, hb));
                    NCCK(cudaMemset(s.draft_h_tp[(size_t) di], 0, hb));
                }
                s.last_h  = s.last_h_tp[0];
                s.prev_h  = s.prev_h_tp[0];
                s.draft_h = s.draft_h_tp[0];
            } else {
                cudaSetDevice(devs_[0].runtime);
                s.mtp_kv.di = 0;
                s.mtp_kv.n = 0;
                NCCK(cudaMalloc(&s.mtp_kv.k, kb));
                NCCK(cudaMalloc(&s.mtp_kv.v, vb));
                NCCK(cudaMalloc(&s.mtp_kv.idx_k, ib));
                NCCK(cudaMemset(s.mtp_kv.k, 0, kb));
                NCCK(cudaMemset(s.mtp_kv.v, 0, vb));
                NCCK(cudaMemset(s.mtp_kv.idx_k, 0, ib));
                NCCK(cudaMalloc(&s.last_h, hb));
                NCCK(cudaMalloc(&s.prev_h, hb));
                NCCK(cudaMalloc(&s.draft_h, hb));
                NCCK(cudaMemset(s.last_h, 0, hb));
                NCCK(cudaMemset(s.prev_h, 0, hb));
                NCCK(cudaMemset(s.draft_h, 0, hb));
            }
        }
    }
    void free_seq(SeqGpu & s) {
        for (auto & g : s.gdp) {
            cudaSetDevice(devs_[(size_t) g.di].runtime);
            if (g.conv_hist) { cudaFree(g.conv_hist); g.conv_hist = nullptr; }
            if (g.s) { cudaFree(g.s); g.s = nullptr; }
        }
        for (auto & kv : s.kv) {
            cudaSetDevice(devs_[(size_t) kv.di].runtime);
            if (kv.k) { cudaFree(kv.k); kv.k = nullptr; }
            if (kv.v) { cudaFree(kv.v); kv.v = nullptr; }
            if (kv.idx_k) { cudaFree(kv.idx_k); kv.idx_k = nullptr; }
        }
        if (!s.mtp_kv_tp.empty()) {
            for (int di = 0; di < (int) s.mtp_kv_tp.size(); ++di) {
                cudaSetDevice(devs_[(size_t) di].runtime);
                auto & kv = s.mtp_kv_tp[(size_t) di];
                if (kv.k) { cudaFree(kv.k); kv.k = nullptr; }
                if (kv.v) { cudaFree(kv.v); kv.v = nullptr; }
                if (kv.idx_k) { cudaFree(kv.idx_k); kv.idx_k = nullptr; }
                if (di < (int) s.last_h_tp.size() && s.last_h_tp[(size_t) di]) { cudaFree(s.last_h_tp[(size_t) di]); }
                if (di < (int) s.prev_h_tp.size() && s.prev_h_tp[(size_t) di]) { cudaFree(s.prev_h_tp[(size_t) di]); }
                if (di < (int) s.draft_h_tp.size() && s.draft_h_tp[(size_t) di]) { cudaFree(s.draft_h_tp[(size_t) di]); }
            }
            s.mtp_kv_tp.clear();
            s.last_h_tp.clear();
            s.prev_h_tp.clear();
            s.draft_h_tp.clear();
            s.last_h = s.prev_h = s.draft_h = nullptr;
        } else if (s.mtp_kv.k || s.last_h) {
            cudaSetDevice(devs_[0].runtime);
            if (s.mtp_kv.k) { cudaFree(s.mtp_kv.k); s.mtp_kv.k = nullptr; }
            if (s.mtp_kv.v) { cudaFree(s.mtp_kv.v); s.mtp_kv.v = nullptr; }
            if (s.mtp_kv.idx_k) { cudaFree(s.mtp_kv.idx_k); s.mtp_kv.idx_k = nullptr; }
            if (s.last_h) { cudaFree(s.last_h); s.last_h = nullptr; }
            if (s.prev_h) { cudaFree(s.prev_h); s.prev_h = nullptr; }
            if (s.draft_h) { cudaFree(s.draft_h); s.draft_h = nullptr; }
        }
        s.gdp.clear();
        s.kv.clear();
    }

    // serialize GDP states (and MTP last_h) for a restore point (same NCRF v2 layout as the CPU engine)
    std::vector<uint8_t> serialize_fixed(const SeqGpu & st) {
        std::vector<uint8_t> out;
        auto u32 = [&](uint32_t v) { out.insert(out.end(), (uint8_t *) &v, (uint8_t *) &v + 4); };
        auto u64 = [&](uint64_t v) { out.insert(out.end(), (uint8_t *) &v, (uint8_t *) &v + 8); };
        auto f32v = [&](const std::vector<float> & v) {
            u64((uint64_t) v.size());
            const uint8_t * p = reinterpret_cast<const uint8_t *>(v.data());
            out.insert(out.end(), p, p + v.size() * sizeof(float));
        };
        u32(0x4652434Eu);  // NCRF
        u32(2);
        u64((uint64_t) E_); u64((uint64_t) S_); u64((uint64_t) n_layer_); u64((uint64_t) gdp_count_);
        u64((uint64_t) sparse_count_); u64((uint64_t) G_); u64((uint64_t) K_); u64((uint64_t) Vh_);
        u64((uint64_t) D_); u64((uint64_t) Id_);
        u32((uint32_t) kv_mode_);
        u32(mtp_ ? 1u : 0u);
        u64((uint64_t) st.len);
        const size_t conv_n = (size_t) 3 * (size_t) m_.hp.gdp_channels();
        const size_t s_n = (size_t) G_ * (size_t) Vh_ * (size_t) K_;
        std::vector<float> conv(conv_n), ss(s_n);
        if (tp_) {
            const size_t ch_full = (size_t) (4 * GdpD_ + 3 * GdpV_);
            for (uint32_t gi = 0; gi < gdp_count_; ++gi) {
                for (int di = 0; di < tp_n_; ++di) {
                    const TpShard & sh = devs_[(size_t) di].sh;
                    const size_t ch_loc = (size_t) (4 * sh.gdp_d + 3 * sh.gdp_v);
                    const size_t s_loc  = (size_t) (sh.g_n * Vh_ * K_);
                    std::vector<float> conv_loc(3u * ch_loc);
                    const auto & g = st.gdp[(size_t) gi * (size_t) tp_n_ + (size_t) di];
                    cudaSetDevice(devs_[(size_t) di].runtime);
                    NCCK(cudaMemcpy(conv_loc.data(), g.conv_hist, 3u * ch_loc * sizeof(float), cudaMemcpyDeviceToHost));
                    NCCK(cudaMemcpy(ss.data() + (size_t) sh.g0 * (size_t) Vh_ * (size_t) K_, g.s,
                                    s_loc * sizeof(float), cudaMemcpyDeviceToHost));
                    for (size_t slot = 0; slot < 3u; ++slot) {
                        const float * src = conv_loc.data() + slot * ch_loc;
                        float *       dst = conv.data() + slot * ch_full;
                        std::memcpy(dst + (size_t) sh.gdp_d0, src, (size_t) sh.gdp_d * sizeof(float));
                        for (int r = 0; r < 3; ++r) {
                            std::memcpy(dst + GdpD_ + (size_t) r * GdpD_ + (size_t) sh.gdp_d0,
                                        src + sh.gdp_d + (size_t) r * sh.gdp_d, (size_t) sh.gdp_d * sizeof(float));
                        }
                        for (int r = 0; r < 3; ++r) {
                            std::memcpy(dst + 4 * GdpD_ + (size_t) r * GdpV_ + (size_t) sh.gdp_v0,
                                        src + 4 * sh.gdp_d + (size_t) r * sh.gdp_v, (size_t) sh.gdp_v * sizeof(float));
                        }
                    }
                }
                f32v(conv);
                f32v(ss);
            }
        } else {
            for (const auto & g : st.gdp) {
                cudaSetDevice(devs_[(size_t) g.di].runtime);
                NCCK(cudaMemcpy(conv.data(), g.conv_hist, conv_n * sizeof(float), cudaMemcpyDeviceToHost));
                NCCK(cudaMemcpy(ss.data(), g.s, s_n * sizeof(float), cudaMemcpyDeviceToHost));
                f32v(conv);
                f32v(ss);
            }
        }
        if (mtp_) {
            std::vector<float> lh((size_t) E_);
            cudaSetDevice(devs_[0].runtime);
            NCCK(cudaMemcpy(lh.data(), st.last_h, (size_t) E_ * sizeof(float), cudaMemcpyDeviceToHost));
            f32v(lh);
        }
        return out;
    }
    void load_fixed(SeqGpu & st, const std::vector<uint8_t> & b) {
        size_t off = 0;
        auto rd32 = [&]() -> uint32_t {
            if (off + 4 > b.size()) { throw error("restore point: truncated"); }
            uint32_t v; std::memcpy(&v, b.data() + off, 4); off += 4; return v;
        };
        auto rd64 = [&]() -> uint64_t {
            if (off + 8 > b.size()) { throw error("restore point: truncated"); }
            uint64_t v; std::memcpy(&v, b.data() + off, 8); off += 8; return v;
        };
        auto rdvec = [&](std::vector<float> & v, uint64_t expect) {
            if (rd64() != expect) { throw error("restore point: unexpected buffer size"); }
            if (expect * 4 > b.size() - off) { throw error("restore point: truncated"); }
            v.resize((size_t) expect);
            if (expect) { std::memcpy(v.data(), b.data() + off, (size_t) expect * 4); }
            off += (size_t) expect * 4;
        };
        if (rd32() != 0x4652434Eu || rd32() != 2) { throw error("restore point: bad magic or version"); }
        for (int i = 0; i < 10; ++i) {
            const uint64_t g = rd64();
            const uint64_t want = i == 0 ? (uint64_t) E_ : i == 1 ? (uint64_t) S_ : i == 2 ? (uint64_t) n_layer_
                                  : i == 3 ? (uint64_t) gdp_count_ : i == 4 ? (uint64_t) sparse_count_
                                  : i == 5 ? (uint64_t) G_ : i == 6 ? (uint64_t) K_ : i == 7 ? (uint64_t) Vh_
                                  : i == 8 ? (uint64_t) D_ : (uint64_t) Id_;
            if (g != want) { throw error("restore point: another model geometry"); }
        }
        if ((int) rd32() != kv_mode_) { throw error("restore point: another KV type"); }
        if (rd32() != (mtp_ ? 1u : 0u)) { throw error("restore point: MTP mode mismatch"); }
        const uint64_t len = rd64();
        if ((int64_t) len > st.len) { throw error("restore point: longer than the sequence"); }
        const uint64_t conv_n = (uint64_t) 3 * (uint64_t) m_.hp.gdp_channels();
        const uint64_t s_n = (uint64_t) G_ * (uint64_t) Vh_ * (uint64_t) K_;
        std::vector<float> conv((size_t) conv_n), ss((size_t) s_n);
        if (tp_) {
            const size_t ch_full = (size_t) (4 * GdpD_ + 3 * GdpV_);
            for (uint32_t gi = 0; gi < gdp_count_; ++gi) {
                uint64_t c = rd64();
                if (c != conv_n) { throw error("restore point: unexpected conv size"); }
                if (conv_n * 4 > b.size() - off) { throw error("restore point: truncated"); }
                std::memcpy(conv.data(), b.data() + off, (size_t) conv_n * 4); off += (size_t) conv_n * 4;
                rdvec(ss, s_n);
                for (int di = 0; di < tp_n_; ++di) {
                    const TpShard & sh = devs_[(size_t) di].sh;
                    const size_t ch_loc = (size_t) (4 * sh.gdp_d + 3 * sh.gdp_v);
                    const size_t s_loc  = (size_t) (sh.g_n * Vh_ * K_);
                    std::vector<float> conv_loc(3u * ch_loc);
                    auto & g = st.gdp[(size_t) gi * (size_t) tp_n_ + (size_t) di];
                    for (size_t slot = 0; slot < 3u; ++slot) {
                        const float * src = conv.data() + slot * ch_full;
                        float *       dst = conv_loc.data() + slot * ch_loc;
                        std::memcpy(dst, src + (size_t) sh.gdp_d0, (size_t) sh.gdp_d * sizeof(float));
                        for (int r = 0; r < 3; ++r) {
                            std::memcpy(dst + sh.gdp_d + (size_t) r * sh.gdp_d,
                                        src + GdpD_ + (size_t) r * GdpD_ + (size_t) sh.gdp_d0,
                                        (size_t) sh.gdp_d * sizeof(float));
                        }
                        for (int r = 0; r < 3; ++r) {
                            std::memcpy(dst + 4 * sh.gdp_d + (size_t) r * sh.gdp_v,
                                        src + 4 * GdpD_ + (size_t) r * GdpV_ + (size_t) sh.gdp_v0,
                                        (size_t) sh.gdp_v * sizeof(float));
                        }
                    }
                    cudaSetDevice(devs_[(size_t) di].runtime);
                    NCCK(cudaMemcpy(g.conv_hist, conv_loc.data(), 3u * ch_loc * sizeof(float), cudaMemcpyHostToDevice));
                    NCCK(cudaMemcpy(g.s, ss.data() + (size_t) sh.g0 * (size_t) Vh_ * (size_t) K_,
                                    s_loc * sizeof(float), cudaMemcpyHostToDevice));
                }
            }
        } else {
            for (auto & g : st.gdp) {
                uint64_t c = rd64();
                if (c != conv_n) { throw error("restore point: unexpected conv size"); }
                if (conv_n * 4 > b.size() - off) { throw error("restore point: truncated"); }
                std::memcpy(conv.data(), b.data() + off, (size_t) conv_n * 4); off += (size_t) conv_n * 4;
                rdvec(ss, s_n);
                cudaSetDevice(devs_[(size_t) g.di].runtime);
                NCCK(cudaMemcpy(g.conv_hist, conv.data(), (size_t) conv_n * 4, cudaMemcpyHostToDevice));
                NCCK(cudaMemcpy(g.s, ss.data(), (size_t) s_n * 4, cudaMemcpyHostToDevice));
            }
        }
        if (mtp_) {
            std::vector<float> lh;
            rdvec(lh, (uint64_t) E_);
            if (tp_) {
                for (int di = 0; di < tp_n_; ++di) {
                    cudaSetDevice(devs_[(size_t) di].runtime);
                    NCCK(cudaMemcpy(st.last_h_tp[(size_t) di], lh.data(), (size_t) E_ * 4, cudaMemcpyHostToDevice));
                }
            } else {
                cudaSetDevice(devs_[0].runtime);
                NCCK(cudaMemcpy(st.last_h, lh.data(), (size_t) E_ * 4, cudaMemcpyHostToDevice));
            }
        }
        if (off != b.size()) { throw error("restore point: trailing bytes"); }
        st.len = (int64_t) len;
        for (auto & kv : st.kv) { kv.n = st.len; }
        if (mtp_) {
            const int64_t mn = std::max<int64_t>(0, st.len - 1);
            st.mtp_kv.n = mn;
            for (auto & kv : st.mtp_kv_tp) { kv.n = mn; }
        }
    }

    // ---- kernels (current device must be the workspace's device)
    static int grid_for(int n, int block) { return (n + block - 1) / block; }

    void launch_gemv(const DevMat & w, const float * x, float * y, int expert = -1, Workspace * ws = nullptr,
                     bool reuse_q = false, cudaStream_t st = 0, bool relu2 = false) {
        if (w.n_out <= 0 || w.n_in <= 0) { return; }
        const uint8_t * p = w.d + (expert >= 0 ? (uint64_t) expert * w.expert_stride : 0);
        const int       n_out = (int) w.n_out, n_in = (int) w.n_in;
        const int       blocks = grid_for(n_out, 8);
        if (w.type == T_F32) {
            gemv_f32_kernel<<<blocks, 256, 0, st>>>(reinterpret_cast<const float *>(p), x, y, n_out, n_in);
            if (relu2) { clamped_relu2_kernel<<<grid_for(n_out, 256), 256, 0, st>>>(y, n_out, 16.0f); }
        } else if (w.type == T_BF16) {
            const uint16_t * wb = reinterpret_cast<const uint16_t *>(p);
            if (ws != nullptr && !ws->integrated && n_out >= 16384 && (n_in & 7) == 0 && !relu2) {
                gemv_bf16_4r_kernel<<<grid_for(n_out, 32), 256, 0, st>>>(wb, x, y, n_out, n_in);
            } else if (ws != nullptr && !ws->integrated && n_out >= 1024 && (n_in & 7) == 0) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
                const int blk_t = (n_out <= 8192) ? 128 : 256;
                const int rpb   = (blk_t >> 5) * 2;
#else
                const int blk_t = 256;
                const int rpb   = 16;
#endif
                if (relu2) {
                    gemv_bf16_2r_kernel<true><<<grid_for(n_out, rpb), blk_t, 0, st>>>(wb, x, y, n_out, n_in);
                } else {
                    gemv_bf16_2r_kernel<false><<<grid_for(n_out, rpb), blk_t, 0, st>>>(wb, x, y, n_out, n_in);
                }
            } else {
                gemv_bf16_kernel<<<blocks, 256, 0, st>>>(wb, x, y, n_out, n_in);
                if (relu2) { clamped_relu2_kernel<<<grid_for(n_out, 256), 256, 0, st>>>(y, n_out, 16.0f); }
            }
        } else if (w.type == T_Q8_0) {
            if (n_in % 32) { throw error("Q8_0 matrix with n_in not a multiple of 32"); }
            if (ws != nullptr && w.q8_q != nullptr && expert < 0) {
                if (!reuse_q) {
                    quant_x_q8_kernel<<<dim3((unsigned) (n_in >> 5), 1u, 1u), 32, 0, st>>>(x, n_in, ws->xq, ws->xd, n_in);
                }
                const int4 * xq4 = reinterpret_cast<const int4 *>(ws->xq);
                if (relu2) {
                    gemm_q8_0_packed_dp4a_kernel<1, true><<<blocks, 256, 0, st>>>(w.q8_q, w.q8_d, xq4, ws->xd, y, n_out, n_out, n_in);
                } else {
                    gemm_q8_0_packed_dp4a_kernel<1, false><<<blocks, 256, 0, st>>>(w.q8_q, w.q8_d, xq4, ws->xd, y, n_out, n_out, n_in);
                }
            } else if (ws != nullptr && (n_in % 128) == 0) {
                if (!reuse_q) {
                    quant_x_q8_kernel<<<dim3((unsigned) (n_in >> 5), 1u, 1u), 32, 0, st>>>(x, n_in, ws->xq, ws->xd, n_in);
                }
                gemm_q8_0_dp4a_tile_kernel<1><<<blocks, 256, 0, st>>>(p, ws->xq, ws->xd, y, n_out, n_out, n_in);
                if (relu2) { clamped_relu2_kernel<<<grid_for(n_out, 256), 256, 0, st>>>(y, n_out, 16.0f); }
            } else {
                gemv_q8_0_kernel<<<blocks, 256, 0, st>>>(p, x, y, n_out, n_in);
                if (relu2) { clamped_relu2_kernel<<<grid_for(n_out, 256), 256, 0, st>>>(y, n_out, 16.0f); }
            }
        } else if (w.type == T_MXFP4) {
            if (n_in % 32) { throw error("MXFP4 matrix with n_in not a multiple of 32"); }
            gemv_mxfp4_kernel<<<blocks, 256, 0, st>>>(p, x, y, n_out, n_in);
            if (relu2) { clamped_relu2_kernel<<<grid_for(n_out, 256), 256, 0, st>>>(y, n_out, 16.0f); }
        } else {
            throw error("cuda backend: unsupported matrix weight type " + std::string(type_name(w.type)));
        }
        NCCK(cudaGetLastError());
    }

    void launch_gemm(Workspace & ws, const DevMat & w, const float * x, int x_stride, float * y, int y_stride,
                     int T, bool reuse_q = false, cudaStream_t st = 0, bool relu2 = false) {
        if (T <= 0 || w.n_out <= 0 || w.n_in <= 0) { return; }
        if (T == 1) {
            launch_gemv(w, x, y, -1, &ws, reuse_q, st, relu2);
            return;
        }
        const int n_out = (int) w.n_out, n_in = (int) w.n_in;
        auto apply_relu2 = [&](float * dst, int rows) {
            if (!relu2) { return; }
            if (y_stride == n_out) {
                clamped_relu2_kernel<<<grid_for(rows * n_out, 256), 256, 0, st>>>(dst, rows * n_out, 16.0f);
            } else {
                for (int t = 0; t < rows; ++t) {
                    clamped_relu2_kernel<<<grid_for(n_out, 256), 256, 0, st>>>(dst + (size_t) t * y_stride, n_out, 16.0f);
                }
            }
        };
#if !defined(MAYA_USE_SYCL)
        if (ws.has_wmma && (w.type == T_Q8_0 || w.type == T_BF16) && T > 8 && (n_in % 32) == 0) {
#if defined(MAYA_USE_HIP)
            bool relu2_done = false;
            if (w.type == T_BF16) {
                if (!reuse_q || !ws.x16_is_bf16) {
                    prep_x_bf16_kernel<<<T, 256, 0, st>>>(x, x_stride, reinterpret_cast<uint16_t *>(ws.x16), n_in);
                    ws.x16_is_bf16 = true;
                }
                static const bool no_wmma_k64 = (env_flag("MAYA_NC_NO_WMMA_K64") == 1);
                if (!no_wmma_k64 && T >= 128 && (n_in % 64) == 0) {
                    if (relu2) {
                        gemm_bf16_wmma_64x128_k64_kernel<true><<<dim3((unsigned) grid_for(T, 128), (unsigned) grid_for(n_out, 64), 1), 256, 0, st>>>(
                            reinterpret_cast<const uint16_t *>(w.d), reinterpret_cast<const uint16_t *>(ws.x16),
                            y, y_stride, n_out, n_in, T);
                        relu2_done = true;
                    } else {
                        gemm_bf16_wmma_64x128_k64_kernel<false><<<dim3((unsigned) grid_for(T, 128), (unsigned) grid_for(n_out, 64), 1), 256, 0, st>>>(
                            reinterpret_cast<const uint16_t *>(w.d), reinterpret_cast<const uint16_t *>(ws.x16),
                            y, y_stride, n_out, n_in, T);
                    }
                } else if (relu2) {
                    gemm_bf16_wmma_kernel<true><<<dim3((unsigned) grid_for(T, 64), (unsigned) grid_for(n_out, 128), 1), 256, 0, st>>>(
                        reinterpret_cast<const uint16_t *>(w.d), reinterpret_cast<const uint16_t *>(ws.x16),
                        y, y_stride, n_out, n_in, T);
                    relu2_done = true;
                } else {
                    gemm_bf16_wmma_kernel<false><<<dim3((unsigned) grid_for(T, 64), (unsigned) grid_for(n_out, 128), 1), 256, 0, st>>>(
                        reinterpret_cast<const uint16_t *>(w.d), reinterpret_cast<const uint16_t *>(ws.x16),
                        y, y_stride, n_out, n_in, T);
                }
            } else {
                if (!reuse_q || ws.x16_is_bf16) {
                    prep_x_f16_kernel<<<T, 256, 0, st>>>(x, x_stride, ws.x16, ws.x16_scale, n_in);
                    ws.x16_is_bf16 = false;
                }
                gemm_q8_0_wmma_kernel<<<dim3((unsigned) grid_for(n_out, 64), (unsigned) grid_for(T, 32), 1), 256, 0, st>>>(
                    w.d, ws.x16, ws.x16_scale, y, y_stride, n_out, n_in, T);
            }
            if (!relu2_done) { apply_relu2(y, T); }
#else
            if (!reuse_q) {
                prep_x_f16_kernel<<<T, 256, 0, st>>>(x, x_stride, ws.x16, ws.x16_scale, n_in);
            }
            if (w.type == T_Q8_0) {
                const dim3 grid((unsigned) grid_for(n_out, 64), (unsigned) grid_for(T, 128), 1u);
                if (relu2) {
                    gemm_q8_0_wmma_kernel<true><<<grid, 256, 0, st>>>(
                        w.d, w.q8_q, w.q8_d, ws.x16, ws.x16_scale, y, y_stride, n_out, n_in, T);
                } else {
                    gemm_q8_0_wmma_kernel<false><<<grid, 256, 0, st>>>(
                        w.d, w.q8_q, w.q8_d, ws.x16, ws.x16_scale, y, y_stride, n_out, n_in, T);
                }
            } else {
                static const bool no_wmma_k64 = (env_flag("MAYA_NC_NO_WMMA_K64") == 1);
                if (!no_wmma_k64 && T >= 128 && (n_in % 64) == 0) {
                    const dim3 grid((unsigned) grid_for(T, 128), (unsigned) grid_for(n_out, 64), 1u);
                    if (relu2) {
                        gemm_bf16_wmma_64x128_k64_kernel<true><<<grid, 256, 0, st>>>(
                            reinterpret_cast<const uint16_t *>(w.d), ws.x16, ws.x16_scale, y, y_stride, n_out, n_in, T);
                    } else {
                        gemm_bf16_wmma_64x128_k64_kernel<false><<<grid, 256, 0, st>>>(
                            reinterpret_cast<const uint16_t *>(w.d), ws.x16, ws.x16_scale, y, y_stride, n_out, n_in, T);
                    }
                } else {
                    const dim3 grid((unsigned) grid_for(T, 64), (unsigned) grid_for(n_out, 128), 1u);
                    if (relu2) {
                        gemm_bf16_wmma_kernel<true><<<grid, 256, 0, st>>>(
                            reinterpret_cast<const uint16_t *>(w.d), ws.x16, ws.x16_scale, y, y_stride, n_out, n_in, T);
                    } else {
                        gemm_bf16_wmma_kernel<false><<<grid, 256, 0, st>>>(
                            reinterpret_cast<const uint16_t *>(w.d), ws.x16, ws.x16_scale, y, y_stride, n_out, n_in, T);
                    }
                }
            }
#endif
            NCCK(cudaGetLastError());
            return;
        }
#else
        if (!reuse_q) { ws.x16_src = nullptr; }
        if (T > 8 && ws.blas && w.type == T_F32) {
            cublasSetStream(ws.blas, st);
            const float alpha = 1.0f, beta = 0.0f;
            if (cublasGemmEx(ws.blas, CUBLAS_OP_T, CUBLAS_OP_N, n_out, T, n_in, &alpha,
                             w.d, CUDA_R_32F, n_in, x, CUDA_R_32F, x_stride, &beta,
                             y, CUDA_R_32F, y_stride, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_SUCCESS) {
                apply_relu2(y, T);
                NCCK(cudaGetLastError());
                return;
            }
        }
        if (T > 8 && ws.blas && ws.w16 &&
            ((w.type == T_Q8_0 && (n_in % 32) == 0) || w.type == T_BF16)) {
            const int max_rows = (int) (ws.w16_cap / (size_t) n_in);
            if (max_rows > 0) {
                if (!reuse_q || ws.x16_src != x || ws.x16_T != T || ws.x16_n_in != n_in) {
                    prep_x_f16_kernel<<<T, 256, 0, st>>>(x, x_stride, ws.x16, ws.x16_scale, n_in);
                    ws.x16_src = x;
                    ws.x16_T = T;
                    ws.x16_n_in = n_in;
                }
                cublasSetStream(ws.blas, st);
                const float alpha = 1.0f, beta = 0.0f;
                for (int r0 = 0; r0 < n_out; r0 += max_rows) {
                    const int chunk = std::min(max_rows, n_out - r0);
                    const size_t elems = (size_t) chunk * (size_t) n_in;
                    if (w.type == T_Q8_0) {
                        dequant_q8_0_to_f16_kernel<<<grid_for((int) elems, 256), 256, 0, st>>>(
                            w.d, ws.w16, r0, chunk, n_in);
                    } else {
                        dequant_bf16_to_f16_kernel<<<grid_for((int) elems, 256), 256, 0, st>>>(
                            reinterpret_cast<const uint16_t *>(w.d), ws.w16, r0, chunk, n_in);
                    }
                    cublasGemmEx(ws.blas, CUBLAS_OP_T, CUBLAS_OP_N, chunk, T, n_in, &alpha,
                                 ws.w16, CUDA_R_16F, n_in, ws.x16, CUDA_R_16F, n_in, &beta,
                                 y + r0, CUDA_R_32F, y_stride, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                    scale_y_cols_kernel<<<dim3((unsigned) grid_for(chunk, 256), (unsigned) T, 1u), 256, 0, st>>>(
                        y, ws.x16_scale, r0, chunk, y_stride, T);
                }
                apply_relu2(y, T);
                NCCK(cudaGetLastError());
                return;
            }
        }
#endif
        const int blocks = grid_for(n_out, 8);
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
        if (w.type == T_F32 && T >= 32 && tf32_ok_ && (n_in % 16) == 0 && (x_stride % 4) == 0) {
            const float * wf = reinterpret_cast<const float *>(w.d);
            const dim3 grid((unsigned) grid_for(n_out, 64), (unsigned) grid_for(T, 128), 1u);
            if (relu2) {
                gemm_f32_tf32_wmma_kernel<true><<<grid, 256, 0, st>>>(wf, x, x_stride, y, y_stride, n_out, n_in, T);
            } else {
                gemm_f32_tf32_wmma_kernel<false><<<grid, 256, 0, st>>>(wf, x, x_stride, y, y_stride, n_out, n_in, T);
            }
            NCCK(cudaGetLastError());
            return;
        }
#endif
        if (w.type == T_F32 && T > 8) {
            const float * wf = reinterpret_cast<const float *>(w.d);
            const dim3 grid((unsigned) blocks, (unsigned) grid_for(T, 8), 1u);
            if (relu2) {
                gemm_f32_tile_kernel<8, true><<<grid, 256, 0, st>>>(wf, x, x_stride, y, y_stride, n_out, n_in, T);
            } else {
                gemm_f32_tile_kernel<8, false><<<grid, 256, 0, st>>>(wf, x, x_stride, y, y_stride, n_out, n_in, T);
            }
            NCCK(cudaGetLastError());
            return;
        }
        for (int t0 = 0; t0 < T; t0 += 8) {
            const int b = std::min(8, T - t0);
            const float * xb = x + (size_t) t0 * x_stride;
            float *       yb = y + (size_t) t0 * y_stride;
            if (w.type == T_F32) {
                const float * wf = reinterpret_cast<const float *>(w.d);
                if (b == 1)      { gemv_f32_kernel<<<blocks, 256, 0, st>>>(wf, xb, yb, n_out, n_in); }
                else if (b == 2) { gemm_f32_tile_kernel<2><<<blocks, 256, 0, st>>>(wf, xb, x_stride, yb, y_stride, n_out, n_in, 2); }
                else if (b == 3) { gemm_f32_tile_kernel<3><<<blocks, 256, 0, st>>>(wf, xb, x_stride, yb, y_stride, n_out, n_in, 3); }
                else if (b == 4) { gemm_f32_tile_kernel<4><<<blocks, 256, 0, st>>>(wf, xb, x_stride, yb, y_stride, n_out, n_in, 4); }
                else             { gemm_f32_tile_kernel<8><<<blocks, 256, 0, st>>>(wf, xb, x_stride, yb, y_stride, n_out, n_in, b); }
                apply_relu2(yb, b);
            } else if (w.type == T_BF16) {
                const uint16_t * wb = reinterpret_cast<const uint16_t *>(w.d);
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
                const int bf_t = (n_out <= 4096) ? 128 : 256;
                const int bf_b = grid_for(n_out, bf_t >> 5);
#else
                const int bf_t = 256;
                const int bf_b = blocks;
#endif
                if (b == 1) {
                    launch_gemv(w, xb, yb, -1, &ws, reuse_q, st, relu2);
                }
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
                else if (!relu2 && !ws.integrated && n_out >= 16384 && b <= 4 && (n_in & 7) == 0 && (x_stride & 7) == 0) {
                    const int sx_b = grid_for(n_out, 16);
                    if (b == 2)      { gemm_bf16_tile_sx_kernel<2><<<sx_b, 256, 0, st>>>(wb, xb, x_stride, yb, y_stride, n_out, n_in); }
                    else if (b == 3) { gemm_bf16_tile_sx_kernel<3><<<sx_b, 256, 0, st>>>(wb, xb, x_stride, yb, y_stride, n_out, n_in); }
                    else             { gemm_bf16_tile_sx_kernel<4><<<sx_b, 256, 0, st>>>(wb, xb, x_stride, yb, y_stride, n_out, n_in); }
                }
#endif
                else if (relu2) {
                    if (b == 2)      { gemm_bf16_tile_kernel<2, true><<<bf_b, bf_t, 0, st>>>(wb, xb, x_stride, yb, y_stride, n_out, n_in, 2); }
                    else if (b == 3) { gemm_bf16_tile_kernel<3, true><<<bf_b, bf_t, 0, st>>>(wb, xb, x_stride, yb, y_stride, n_out, n_in, 3); }
                    else if (b == 4) { gemm_bf16_tile_kernel<4, true><<<bf_b, bf_t, 0, st>>>(wb, xb, x_stride, yb, y_stride, n_out, n_in, 4); }
                    else             { gemm_bf16_tile_kernel<8, true><<<bf_b, bf_t, 0, st>>>(wb, xb, x_stride, yb, y_stride, n_out, n_in, b); }
                } else {
                    if (b == 2)      { gemm_bf16_tile_kernel<2, false><<<bf_b, bf_t, 0, st>>>(wb, xb, x_stride, yb, y_stride, n_out, n_in, 2); }
                    else if (b == 3) { gemm_bf16_tile_kernel<3, false><<<bf_b, bf_t, 0, st>>>(wb, xb, x_stride, yb, y_stride, n_out, n_in, 3); }
                    else if (b == 4) { gemm_bf16_tile_kernel<4, false><<<bf_b, bf_t, 0, st>>>(wb, xb, x_stride, yb, y_stride, n_out, n_in, 4); }
                    else             { gemm_bf16_tile_kernel<8, false><<<bf_b, bf_t, 0, st>>>(wb, xb, x_stride, yb, y_stride, n_out, n_in, b); }
                }
            } else if (w.type == T_Q8_0) {
                if (n_in % 32) { throw error("Q8_0 matrix with n_in not a multiple of 32"); }
                if (w.q8_q != nullptr && b <= 8) {
                    if (!reuse_q || t0 > 0) {
                        quant_x_q8_kernel<<<dim3((unsigned) (n_in >> 5), (unsigned) b, 1u), 32, 0, st>>>(
                            xb, x_stride, ws.xq, ws.xd, n_in);
                    }
                    const int4 * xq4 = reinterpret_cast<const int4 *>(ws.xq);
                    if (relu2) {
                        if (b == 1)      { gemm_q8_0_packed_dp4a_kernel<1, true><<<blocks, 256, 0, st>>>(w.q8_q, w.q8_d, xq4, ws.xd, yb, y_stride, n_out, n_in); }
                        else if (b == 2) { gemm_q8_0_packed_dp4a_kernel<2, true><<<blocks, 256, 0, st>>>(w.q8_q, w.q8_d, xq4, ws.xd, yb, y_stride, n_out, n_in); }
                        else if (b == 3) { gemm_q8_0_packed_dp4a_kernel<3, true><<<blocks, 256, 0, st>>>(w.q8_q, w.q8_d, xq4, ws.xd, yb, y_stride, n_out, n_in); }
                        else if (b == 4) { gemm_q8_0_packed_dp4a_kernel<4, true><<<blocks, 256, 0, st>>>(w.q8_q, w.q8_d, xq4, ws.xd, yb, y_stride, n_out, n_in); }
                        else if (b == 5) { gemm_q8_0_packed_dp4a_kernel<5, true><<<blocks, 256, 0, st>>>(w.q8_q, w.q8_d, xq4, ws.xd, yb, y_stride, n_out, n_in); }
                        else if (b == 6) { gemm_q8_0_packed_dp4a_kernel<6, true><<<blocks, 256, 0, st>>>(w.q8_q, w.q8_d, xq4, ws.xd, yb, y_stride, n_out, n_in); }
                        else if (b == 7) { gemm_q8_0_packed_dp4a_kernel<7, true><<<blocks, 256, 0, st>>>(w.q8_q, w.q8_d, xq4, ws.xd, yb, y_stride, n_out, n_in); }
                        else             { gemm_q8_0_packed_dp4a_kernel<8, true><<<blocks, 256, 0, st>>>(w.q8_q, w.q8_d, xq4, ws.xd, yb, y_stride, n_out, n_in); }
                    } else {
                        if (b == 1)      { gemm_q8_0_packed_dp4a_kernel<1, false><<<blocks, 256, 0, st>>>(w.q8_q, w.q8_d, xq4, ws.xd, yb, y_stride, n_out, n_in); }
                        else if (b == 2) { gemm_q8_0_packed_dp4a_kernel<2, false><<<blocks, 256, 0, st>>>(w.q8_q, w.q8_d, xq4, ws.xd, yb, y_stride, n_out, n_in); }
                        else if (b == 3) { gemm_q8_0_packed_dp4a_kernel<3, false><<<blocks, 256, 0, st>>>(w.q8_q, w.q8_d, xq4, ws.xd, yb, y_stride, n_out, n_in); }
                        else if (b == 4) { gemm_q8_0_packed_dp4a_kernel<4, false><<<blocks, 256, 0, st>>>(w.q8_q, w.q8_d, xq4, ws.xd, yb, y_stride, n_out, n_in); }
                        else if (b == 5) { gemm_q8_0_packed_dp4a_kernel<5, false><<<blocks, 256, 0, st>>>(w.q8_q, w.q8_d, xq4, ws.xd, yb, y_stride, n_out, n_in); }
                        else if (b == 6) { gemm_q8_0_packed_dp4a_kernel<6, false><<<blocks, 256, 0, st>>>(w.q8_q, w.q8_d, xq4, ws.xd, yb, y_stride, n_out, n_in); }
                        else if (b == 7) { gemm_q8_0_packed_dp4a_kernel<7, false><<<blocks, 256, 0, st>>>(w.q8_q, w.q8_d, xq4, ws.xd, yb, y_stride, n_out, n_in); }
                        else             { gemm_q8_0_packed_dp4a_kernel<8, false><<<blocks, 256, 0, st>>>(w.q8_q, w.q8_d, xq4, ws.xd, yb, y_stride, n_out, n_in); }
                    }
                } else if ((n_in % 128) == 0 && b <= 8) {
                    if (!reuse_q || t0 > 0) {
                        quant_x_q8_kernel<<<dim3((unsigned) (n_in >> 5), (unsigned) b, 1u), 32, 0, st>>>(
                            xb, x_stride, ws.xq, ws.xd, n_in);
                    }
                    if (b == 1)      { gemm_q8_0_dp4a_tile_kernel<1><<<blocks, 256, 0, st>>>(w.d, ws.xq, ws.xd, yb, y_stride, n_out, n_in); }
                    else if (b == 2) { gemm_q8_0_dp4a_tile_kernel<2><<<blocks, 256, 0, st>>>(w.d, ws.xq, ws.xd, yb, y_stride, n_out, n_in); }
                    else if (b == 3) { gemm_q8_0_dp4a_tile_kernel<3><<<blocks, 256, 0, st>>>(w.d, ws.xq, ws.xd, yb, y_stride, n_out, n_in); }
                    else if (b == 4) { gemm_q8_0_dp4a_tile_kernel<4><<<blocks, 256, 0, st>>>(w.d, ws.xq, ws.xd, yb, y_stride, n_out, n_in); }
                    else if (b == 5) { gemm_q8_0_dp4a_tile_kernel<5><<<blocks, 256, 0, st>>>(w.d, ws.xq, ws.xd, yb, y_stride, n_out, n_in); }
                    else if (b == 6) { gemm_q8_0_dp4a_tile_kernel<6><<<blocks, 256, 0, st>>>(w.d, ws.xq, ws.xd, yb, y_stride, n_out, n_in); }
                    else if (b == 7) { gemm_q8_0_dp4a_tile_kernel<7><<<blocks, 256, 0, st>>>(w.d, ws.xq, ws.xd, yb, y_stride, n_out, n_in); }
                    else             { gemm_q8_0_dp4a_tile_kernel<8><<<blocks, 256, 0, st>>>(w.d, ws.xq, ws.xd, yb, y_stride, n_out, n_in); }
                    if (relu2) {
                        for (int t = 0; t < b; ++t) {
                            clamped_relu2_kernel<<<grid_for(n_out, 256), 256, 0, st>>>(yb + (size_t) t * y_stride, n_out, 16.0f);
                        }
                    }
                } else {
                    if (b == 1)      { gemv_q8_0_kernel<<<blocks, 256, 0, st>>>(w.d, xb, yb, n_out, n_in); }
                    else if (b == 2) { gemm_q8_0_tile_kernel<2><<<blocks, 256, 0, st>>>(w.d, xb, x_stride, yb, y_stride, n_out, n_in, 2); }
                    else if (b == 3) { gemm_q8_0_tile_kernel<3><<<blocks, 256, 0, st>>>(w.d, xb, x_stride, yb, y_stride, n_out, n_in, 3); }
                    else if (b == 4) { gemm_q8_0_tile_kernel<4><<<blocks, 256, 0, st>>>(w.d, xb, x_stride, yb, y_stride, n_out, n_in, 4); }
                    else             { gemm_q8_0_tile_kernel<8><<<blocks, 256, 0, st>>>(w.d, xb, x_stride, yb, y_stride, n_out, n_in, b); }
                    if (relu2) {
                        for (int t = 0; t < b; ++t) {
                            clamped_relu2_kernel<<<grid_for(n_out, 256), 256, 0, st>>>(yb + (size_t) t * y_stride, n_out, 16.0f);
                        }
                    }
                }
            } else {
                for (int t = 0; t < b; ++t) {
                    launch_gemv(w, xb + (size_t) t * x_stride, yb + (size_t) t * y_stride, -1, &ws, false, st, relu2);
                }
            }
            NCCK(cudaGetLastError());
        }
    }

    // Fuse up to 6 packed Q8_0 projections sharing the same input x into a single kernel launch for T <= 8
    bool launch_gemm_multi(Workspace & ws, const float * x, int x_stride, int n_in, int T,
                           const DevMat * const * mats, float * const * ys, const int * y_strides, int n_proj,
                           cudaStream_t st = 0) {
        if (T <= 0 || T > 8 || n_proj <= 1 || n_proj > 6 || (n_in % 32) != 0) { return false; }
        Q8MultiBatch mb{};
        mb.n_proj = n_proj;
        int cur_blk = 0;
        for (int i = 0; i < n_proj; ++i) {
            const DevMat & w = *mats[i];
            if (w.type != T_Q8_0 || w.q8_q == nullptr || w.n_in != n_in || w.n_out <= 0) { return false; }
            const int nb = grid_for((int) w.n_out, 8);
            mb.p[i] = Q8ProjDesc{w.q8_q, w.q8_d, ys[i], y_strides[i], (int) w.n_out, cur_blk, cur_blk + nb};
            cur_blk += nb;
        }
        quant_x_q8_kernel<<<dim3((unsigned) (n_in >> 5), (unsigned) T, 1u), 32, 0, st>>>(x, x_stride, ws.xq, ws.xd, n_in);
        const int4 * xq4 = reinterpret_cast<const int4 *>(ws.xq);
        if (T == 1)      { gemm_q8_0_packed_multi_kernel<1><<<cur_blk, 256, 0, st>>>(mb, xq4, ws.xd, n_in); }
        else if (T == 2) { gemm_q8_0_packed_multi_kernel<2><<<cur_blk, 256, 0, st>>>(mb, xq4, ws.xd, n_in); }
        else if (T == 3) { gemm_q8_0_packed_multi_kernel<3><<<cur_blk, 256, 0, st>>>(mb, xq4, ws.xd, n_in); }
        else if (T == 4) { gemm_q8_0_packed_multi_kernel<4><<<cur_blk, 256, 0, st>>>(mb, xq4, ws.xd, n_in); }
        else if (T == 5) { gemm_q8_0_packed_multi_kernel<5><<<cur_blk, 256, 0, st>>>(mb, xq4, ws.xd, n_in); }
        else if (T == 6) { gemm_q8_0_packed_multi_kernel<6><<<cur_blk, 256, 0, st>>>(mb, xq4, ws.xd, n_in); }
        else if (T == 7) { gemm_q8_0_packed_multi_kernel<7><<<cur_blk, 256, 0, st>>>(mb, xq4, ws.xd, n_in); }
        else             { gemm_q8_0_packed_multi_kernel<8><<<cur_blk, 256, 0, st>>>(mb, xq4, ws.xd, n_in); }
        NCCK(cudaGetLastError());
        return true;
    }

    void launch_rmsnorm(const float * x, const float * w, float * y, int n, int T = 1, cudaStream_t st = 0) {
        if (T <= 0) { return; }
        rmsnorm_kernel<<<T, 256, 0, st>>>(x, w, y, n, rms_eps_);
        NCCK(cudaGetLastError());
    }
    void launch_layernorm(const float * x, const float * w, const float * b, float * y, int n, int T = 1,
                          cudaStream_t st = 0) {
        if (T <= 0) { return; }
        layernorm_kernel<<<T, 256, 0, st>>>(x, w, b, y, n, ln_eps_);
        NCCK(cudaGetLastError());
    }
    void launch_wide_read(Workspace & w, const float * factors, const float * norm, float * out, int T = 1,
                          cudaStream_t st = 0) {
        if (T <= 0) { return; }
        if (E_ <= 4096) {
            wide_read_rmsnorm_kernel<<<T, 256, (size_t) E_ * sizeof(float), st>>>(
                w.streams, factors, norm, out, (int) E_, (int) S_, rms_eps_);
        } else {
            wide_read_kernel<<<dim3((unsigned) grid_for((int) E_, 256), (unsigned) T, 1), 256, 0, st>>>(
                w.streams, factors, out, (int) E_, (int) S_);
            rmsnorm_kernel<<<T, 256, 0, st>>>(out, norm, out, (int) E_, rms_eps_);
        }
        NCCK(cudaGetLastError());
    }
    void launch_wide_write(Workspace & w, const float * ret, const float * wfac, const float * update, int T = 1,
                           cudaStream_t st = 0) {
        if (T <= 0) { return; }
        wide_write_kernel<<<dim3((unsigned) grid_for((int) E_, 256), (unsigned) T, 1), 256, 0, st>>>(
            w.streams, update, ret, wfac, (int) E_, (int) S_);
        NCCK(cudaGetLastError());
    }
    void launch_clamped_relu2(float * v, int n, cudaStream_t st = 0) {
        clamped_relu2_kernel<<<grid_for(n, 256), 256, 0, st>>>(v, n, 16.0f);
        NCCK(cudaGetLastError());
    }

    bool try_launch_bf16_fused(Workspace & ws, const Bf16Proj6 & p, const float * x, int x_stride,
                               int n_in, int T, cudaStream_t st) {
        if (T <= 0 || T > 8 || (n_in & 7) != 0 || (x_stride & 7) != 0) { return false; }
        const int tot = p.cum_out[p.n_mats];
        if (tot <= 0) { return true; }
        if (T == 1 && !ws.integrated) {
            bool all_even = true;
            for (int m = 0; m < p.n_mats; ++m) {
                if ((p.n_out[m] & 1) != 0) { all_even = false; break; }
            }
            if (all_even) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
                const int blk_t = (tot <= 8192) ? 128 : 256;
                const int rpb   = (blk_t >> 5) * 2;
                gemv_bf16_fused6_2r_kernel<<<grid_for(tot, rpb), blk_t, 0, st>>>(p, x, n_in);
#else
                gemv_bf16_fused6_2r_kernel<<<grid_for(tot, 16), 256, 0, st>>>(p, x, n_in);
#endif
                NCCK(cudaGetLastError());
                return true;
            }
        }
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
        const int f_t  = (tot <= 4096) ? 128 : 256;
        const int blks = grid_for(tot, f_t >> 5);
#else
        const int f_t  = 256;
        const int blks = grid_for(tot, 8);
#endif
        if (T == 1)      { gemm_bf16_fused6_tile_kernel<1><<<blks, f_t, 0, st>>>(p, x, x_stride, n_in, 1); }
        else if (T == 2) { gemm_bf16_fused6_tile_kernel<2><<<blks, f_t, 0, st>>>(p, x, x_stride, n_in, 2); }
        else if (T == 3) { gemm_bf16_fused6_tile_kernel<3><<<blks, f_t, 0, st>>>(p, x, x_stride, n_in, 3); }
        else if (T == 4) { gemm_bf16_fused6_tile_kernel<4><<<blks, f_t, 0, st>>>(p, x, x_stride, n_in, 4); }
        else             { gemm_bf16_fused6_tile_kernel<8><<<blks, f_t, 0, st>>>(p, x, x_stride, n_in, T); }
        NCCK(cudaGetLastError());
        return true;
    }

    void run_gdp(LayerGpu & l, SeqGpu & seq, Workspace & w, int T, bool save_vw, cudaStream_t st = 0) {
        auto & gs = seq.gdp[(size_t) l.gdp_index];
        const int ch = (int) m_.hp.gdp_channels();
        bool fused_ok = false;
        if (T <= 8 && l.wq.type == T_BF16 && l.wk.type == T_BF16 && l.wv.type == T_BF16 &&
            l.wgate.type == T_BF16 && l.ssm_alpha.type == T_BF16 && l.ssm_beta.type == T_BF16) {
            Bf16Proj6 p{};
            p.n_mats = 6;
            const DevMat * ms[6] = {&l.wq, &l.wk, &l.wv, &l.wgate, &l.ssm_alpha, &l.ssm_beta};
            float *        ys[6] = {w.qkv, w.qkv + GdpD_, w.qkv + GdpD_ + R_ * GdpD_, w.gate, w.decay, w.beta};
            int            st6[6] = {ch, ch, ch, (int) GdpV_, (int) G_, (int) (G_ * R_)};
            p.cum_out[0] = 0;
            for (int i = 0; i < 6; ++i) {
                p.W[i]        = reinterpret_cast<const uint16_t *>(ms[i]->d);
                p.y[i]        = ys[i];
                p.n_out[i]    = (int) ms[i]->n_out;
                p.y_stride[i] = st6[i];
                p.cum_out[i + 1] = p.cum_out[i] + p.n_out[i];
            }
            fused_ok = try_launch_bf16_fused(w, p, w.x, (int) E_, (int) E_, T, st);
        }
        if (!fused_ok) {
            const DevMat * gmats[6] = {&l.wq, &l.wk, &l.wv, &l.wgate, &l.ssm_alpha, &l.ssm_beta};
            float *        gys[6]   = {w.qkv, w.qkv + GdpD_, w.qkv + GdpD_ + R_ * GdpD_,
                                       w.gate, w.decay, w.beta};
            const int      glds[6]  = {ch, ch, ch, (int) GdpV_, (int) G_, (int) (G_ * R_)};
            fused_ok = launch_gemm_multi(w, w.x, (int) E_, (int) E_, T, gmats, gys, glds, 6, st);
        }
        if (!fused_ok) {
            const bool rq = (T <= 8 || T > 8);
            launch_gemm(w, l.wq, w.x, (int) E_, w.qkv, ch, T, false, st);
            launch_gemm(w, l.wk, w.x, (int) E_, w.qkv + GdpD_, ch, T, rq, st);
            launch_gemm(w, l.wv, w.x, (int) E_, w.qkv + GdpD_ + R_ * GdpD_, ch, T, rq, st);
            launch_gemm(w, l.wgate, w.x, (int) E_, w.gate, (int) GdpV_, T, rq, st);
            launch_gemm(w, l.ssm_alpha, w.x, (int) E_, w.decay, (int) G_, T, rq, st);
            launch_gemm(w, l.ssm_beta, w.x, (int) E_, w.beta, (int) (G_ * R_), T, rq, st);
        }
        const auto & vw = vw_gdp_[(size_t) l.gdp_index];
        if (K_ == 128 && Vh_ <= 64) {
            if (!save_vw && T > 16) {
                gdp_conv_batch_pf_kernel<<<dim3((unsigned) grid_for(ch, 256), (unsigned) grid_for(T, 16), 1u), 256, 0, st>>>(
                    w.qkv, l.ssm_conv_w, gs.conv_hist, w.conv, ch, T);
            } else {
                gdp_conv_batch_kernel<<<grid_for(ch, 256), 256, 0, st>>>(
                    w.qkv, l.ssm_conv_w, gs.conv_hist, w.conv, ch, T, save_vw ? vw.conv : nullptr);
            }
            NCCK(cudaGetLastError());
            const int nch_tot = (T + kGdpWyCT - 1) / kGdpWyCT;
            const int wave_ch = std::min<int>(nch_tot, kGdpWyWaveChunks);
            const bool can_wy = (!save_vw && T >= 16 && gdp_wy_mode_ != 0 && w.gdp_wy != nullptr &&
                                 (size_t) wave_ch * (size_t) G_ * kGdpWyBlkFloats <= w.gdp_wy_elems);
            if (can_wy) {
                const int wave_t = kGdpWyWaveChunks * kGdpWyCT;
                for (int tw0 = 0; tw0 < T; tw0 += wave_t) {
                    const int Tw  = std::min<int>(wave_t, T - tw0);
                    const int nch = (Tw + kGdpWyCT - 1) / kGdpWyCT;
                    const float * conv_w  = w.conv  + (size_t) tw0 * ch;
                    const float * decay_w = w.decay + (size_t) tw0 * G_;
                    const float * beta_w  = w.beta  + (size_t) tw0 * (G_ * R_);
                    float *       o_w     = w.o_all + (size_t) tw0 * GdpV_;
#if !defined(MAYA_USE_SYCL)
                    if (gdp_wy_mode_ == 2 && w.has_wmma) {
                        gdp_wy_mat_tc_kernel<<<dim3((unsigned) nch, (unsigned) G_, 1u), 256, 0, st>>>(
                            conv_w, decay_w, beta_w, l.ssm_a, l.ssm_dt, w.gdp_wy, (int) G_, (int) Vh_, Tw);
                        NCCK(cudaGetLastError());
                        gdp_wy_state_tc_kernel<<<dim3((unsigned) G_, (unsigned) grid_for((int) Vh_, 16), 1u), 256, 0, st>>>(
                            w.gdp_wy, gs.s, o_w, (int) G_, (int) Vh_, Tw);
                        NCCK(cudaGetLastError());
                    } else
#endif
                    {
                        gdp_wy_mat_fp32_kernel<<<dim3((unsigned) nch, (unsigned) G_, 1u), 256, 0, st>>>(
                            conv_w, decay_w, beta_w, l.ssm_a, l.ssm_dt, w.gdp_wy, (int) G_, (int) Vh_, Tw);
                        NCCK(cudaGetLastError());
                        gdp_wy_state_fp32_kernel<<<dim3((unsigned) G_, (unsigned) grid_for((int) Vh_, 16), 1u), 256, 0, st>>>(
                            w.gdp_wy, gs.s, o_w, (int) G_, (int) Vh_, Tw);
                        NCCK(cudaGetLastError());
                    }
                }
            } else {
#if defined(MAYA_USE_HIP)
                gdp_step_reg_batch_kernel<<<dim3((unsigned) G_, (unsigned) grid_for((int) Vh_, 16), 1u), 128, 0, st>>>(
                    w.conv, w.decay, w.beta, l.ssm_a, l.ssm_dt, gs.s, w.o_all, (int) G_, (int) Vh_, T,
                    save_vw ? vw.s : nullptr, 0);
#else
                const unsigned gy = (Vh_ == 64) ? (T >= 32 ? 8u : 4u) : 1u;
                const int pre_norm = (Vh_ == 64) ? 1 : 0;
                if (pre_norm) {
                    gdp_norm_qk_128_kernel<<<dim3((unsigned) G_, (unsigned) T, 1u), 128, 0, st>>>(
                        w.conv, (int) G_, ch);
                    NCCK(cudaGetLastError());
                }
                gdp_step_reg_batch_kernel<<<dim3((unsigned) G_, gy, 1u), 256, 0, st>>>(
                    w.conv, w.decay, w.beta, l.ssm_a, l.ssm_dt, gs.s, w.o_all, (int) G_, (int) Vh_, T,
                    save_vw ? vw.s : nullptr, pre_norm);
#endif
                NCCK(cudaGetLastError());
            }
        } else {
            const size_t smem = (size_t) (Vh_ * K_ + K_ + K_ + 32) * sizeof(float);
            for (int t = 0; t < T; ++t) {
                float * vw_h = save_vw ? (vw.conv + (size_t) t * (vw.conv_bytes / sizeof(float))) : nullptr;
                float * vw_s = save_vw ? (vw.s + (size_t) t * (vw.s_bytes / sizeof(float))) : nullptr;
                gdp_conv_kernel<<<grid_for(ch, 256), 256, 0, st>>>(
                    w.qkv + (size_t) t * ch, l.ssm_conv_w, gs.conv_hist, w.conv, ch, vw_h);
                NCCK(cudaGetLastError());
                gdp_step_kernel<<<(int) G_, 256, smem, st>>>(
                    w.conv, w.decay + (size_t) t * G_, w.beta + (size_t) t * (G_ * R_), l.ssm_a, l.ssm_dt, gs.s,
                    w.o_all + (size_t) t * GdpV_, (int) G_, (int) K_, (int) Vh_, vw_s);
                NCCK(cudaGetLastError());
            }
        }
        gated_rmsnorm_kernel<<<dim3((unsigned) G_, (unsigned) T, 1), (int) Vh_, 0, st>>>(
            w.o_all, w.gate, l.ssm_norm, w.onorm, (int) Vh_, rms_eps_, (int) G_);
        NCCK(cudaGetLastError());
        launch_gemm(w, l.wo, w.onorm, (int) GdpV_, w.mixer, (int) E_, T, false, st);
    }

    void launch_moe_experts_core(const DevMat & up_m, const DevMat & dn_m,
                                 const uint8_t * const * up_tbl, const uint8_t * const * dn_tbl,
                                 Workspace & w, const float * latent_d, const int32_t * ids_d,
                                 const float * wts_d, float * routed_out_d, int T, cudaStream_t st,
                                 int max_owned = 0, const short * latent_bf16 = nullptr) {
        (void) latent_bf16;
        const int group_min_t = (up_tbl != nullptr && !mixed_helper_) ? 2 : 9;
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
        if (w.has_wmma && T >= 32 && (L_ % 32) == 0 && (Fx_ % 32) == 0 && n_exp_ <= 512) {
            const int n_pairs = T * (int) k_;
            const int cap_u   = (max_owned > 0 && max_owned < (int) n_exp_) ? max_owned : (int) n_exp_;
            const int max_u   = std::min<int>(cap_u, n_pairs);
            moe_group_kernel<<<1, 256, 0, st>>>(ids_d, n_pairs, (int) n_exp_,
                                                w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, up_tbl);
            NCCK(cudaGetLastError());
            prep_x_f16_kernel<<<T, 256, 0, st>>>(latent_d, (int) L_, w.x16, w.x16_scale, (int) L_);
            NCCK(cudaGetLastError());
            __half * exp_up_h = reinterpret_cast<__half *>(w.exp_up);
            static const bool no_moe_k64 = (env_flag("MAYA_NC_NO_MOE_K64") == 1);
            if (!no_moe_k64 && (L_ % 64) == 0 && (Fx_ % 64) == 0) {
                moe_up_mxfp4_grouped_wmma_k64_kernel<<<dim3((unsigned) grid_for((int) Fx_, 64), (unsigned) max_u, 1u), 256, 0, st>>>(
                    up_m.d, up_tbl, up_m.expert_stride, (int) L_, (int) Fx_, (int) k_,
                    w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, w.x16, w.x16_scale, exp_up_h);
                NCCK(cudaGetLastError());
                moe_down_slot_mxfp4_grouped_wmma_k64_kernel<<<dim3((unsigned) grid_for((int) L_, 64), (unsigned) max_u, 1u), 256, 0, st>>>(
                    dn_m.d, dn_tbl, dn_m.expert_stride, (int) Fx_, (int) L_,
                    w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, wts_d,
                    exp_up_h, w.buf_a);
            } else {
                moe_up_mxfp4_grouped_wmma_kernel<<<dim3((unsigned) grid_for((int) Fx_, 64), (unsigned) max_u, 1u), 256, 0, st>>>(
                    up_m.d, up_tbl, up_m.expert_stride, (int) L_, (int) Fx_, (int) k_,
                    w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, w.x16, w.x16_scale, exp_up_h);
                NCCK(cudaGetLastError());
                moe_down_slot_mxfp4_grouped_wmma_kernel<<<dim3((unsigned) grid_for((int) L_, 64), (unsigned) max_u, 1u), 256, 0, st>>>(
                    dn_m.d, dn_tbl, dn_m.expert_stride, (int) Fx_, (int) L_,
                    w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, wts_d,
                    exp_up_h, w.buf_a);
            }
        } else
#endif
        if (T >= group_min_t && (L_ % 256) == 0 && (Fx_ % 256) == 0 && n_exp_ <= 512) {
            const int n_pairs = T * (int) k_;
            const int cap_u   = (max_owned > 0 && max_owned < (int) n_exp_) ? max_owned : (int) n_exp_;
            const int max_u   = std::min<int>(cap_u, n_pairs);
            moe_group_kernel<<<1, 256, 0, st>>>(ids_d, n_pairs, (int) n_exp_,
                                                w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, up_tbl);
            NCCK(cudaGetLastError());
#if defined(MAYA_USE_HIP)
            if (w.has_wmma && moe_wmma_enabled_ && (L_ % 32) == 0 && (Fx_ % 32) == 0) {
                short * exp_up_bf16 = reinterpret_cast<short *>(w.exp_up);
                moe_up_mxfp4_grouped_wmma_kernel<<<dim3((unsigned) grid_for((int) Fx_, 64), (unsigned) max_u, 1u), 128, 0, st>>>(
                    up_m.d, up_tbl, up_m.expert_stride, (int) L_, (int) Fx_, (int) k_,
                    w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, latent_d, latent_bf16, exp_up_bf16);
                NCCK(cudaGetLastError());
                if (T >= 128 && (Fx_ % 64) == 0) {
                    moe_down_slot_mxfp4_grouped_wmma_64x32_k64_kernel<<<dim3((unsigned) grid_for((int) L_, 64), (unsigned) max_u, 1u), 256, 0, st>>>(
                        dn_m.d, dn_tbl, dn_m.expert_stride, (int) Fx_, (int) L_,
                        w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, wts_d, exp_up_bf16, w.buf_a);
                } else {
                    moe_down_slot_mxfp4_grouped_wmma_kernel<<<dim3((unsigned) grid_for((int) L_, 64), (unsigned) max_u, 1u), 128, 0, st>>>(
                        dn_m.d, dn_tbl, dn_m.expert_stride, (int) Fx_, (int) L_,
                        w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, wts_d, exp_up_bf16, w.buf_a);
                }
            } else
#endif
            {
                quant_x_q8_kernel<<<dim3((unsigned) grid_for((int) (L_ >> 5), 8), (unsigned) T, 1u), 256, 0, st>>>(
                    latent_d, (int) L_, w.xq, w.xd, (int) L_);
                NCCK(cudaGetLastError());
#if defined(MAYA_USE_HIP)
                const int grp_r = 16;
#else
                const int grp_r = 8;
#endif
                moe_up_mxfp4_grouped_dp4a_kernel<<<dim3((unsigned) grid_for((int) Fx_, grp_r), (unsigned) max_u, 1u), 256, 0, st>>>(
                    up_m.d, up_tbl, up_m.expert_stride, (int) L_, (int) Fx_, (int) k_,
                    w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, w.xq, w.xd, w.exp_up);
                NCCK(cudaGetLastError());
                quant_x_q8_kernel<<<dim3((unsigned) grid_for((int) (Fx_ >> 5), 8), (unsigned) n_pairs, 1u), 256, 0, st>>>(
                    w.exp_up, (int) Fx_, w.xq, w.xd, (int) Fx_, up_tbl ? ids_d : nullptr, up_tbl);
                NCCK(cudaGetLastError());
                moe_down_slot_mxfp4_grouped_dp4a_kernel<<<dim3((unsigned) grid_for((int) L_, grp_r), (unsigned) max_u, 1u), 256, 0, st>>>(
                    dn_m.d, dn_tbl, dn_m.expert_stride, (int) Fx_, (int) L_,
                    w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, wts_d,
                    w.xq, w.xd, w.buf_a);
            }
        } else {
            const dim3 up_grid((unsigned) grid_for((int) Fx_, 8), k_, (unsigned) T);
            if ((L_ % 256) == 0) {
                quant_x_q8_kernel<<<dim3((unsigned) grid_for((int) (L_ >> 5), 8), (unsigned) T, 1u), 256, 0, st>>>(
                    latent_d, (int) L_, w.xq, w.xd, (int) L_);
                NCCK(cudaGetLastError());
                moe_up_mxfp4_dp4a_kernel<<<up_grid, 256, 0, st>>>(
                    up_m.d, up_tbl, up_m.expert_stride,
                    (int) L_, (int) Fx_, ids_d, (int) k_, w.xq, w.xd, w.exp_up);
            } else {
                moe_up_mxfp4_kernel<<<up_grid, 256, (size_t) L_ * sizeof(float), st>>>(
                    up_m.d, up_tbl, up_m.expert_stride,
                    (int) L_, (int) Fx_, ids_d, (int) k_, latent_d, w.exp_up);
            }
            NCCK(cudaGetLastError());
            // Reuse w.buf_a as temporary [T][k][L] slot output (k*L = 7680 <= buf_sz = 12288)
            if ((Fx_ % 256) == 0) {
                quant_x_q8_kernel<<<dim3((unsigned) grid_for((int) (Fx_ >> 5), 8), (unsigned) (T * (int) k_), 1u), 256, 0, st>>>(
                    w.exp_up, (int) Fx_, w.xq, w.xd, (int) Fx_, up_tbl ? ids_d : nullptr, up_tbl);
                NCCK(cudaGetLastError());
                const dim3 dn_grid((unsigned) grid_for((int) L_, 8), k_, (unsigned) T);
                moe_down_slot_mxfp4_dp4a_kernel<<<dn_grid, 256, 0, st>>>(
                    dn_m.d, dn_tbl, dn_m.expert_stride,
                    (int) Fx_, (int) L_, ids_d, wts_d,
                    (int) k_, w.xq, w.xd, w.buf_a);
            } else {
                const dim3 dn_grid((unsigned) grid_for((int) L_, 4), k_, (unsigned) T);
                moe_down_slot_mxfp4_kernel<<<dn_grid, 128, 0, st>>>(
                    dn_m.d, dn_tbl, dn_m.expert_stride,
                    (int) Fx_, (int) L_, ids_d, wts_d,
                    (int) k_, w.exp_up, w.buf_a);
            }
        }
        NCCK(cudaGetLastError());
        moe_down_reduce_kernel<<<dim3((unsigned) grid_for((int) L_, 256), (unsigned) T, 1), 256, 0, st>>>(
            w.buf_a, routed_out_d, (int) L_, (int) k_, up_tbl ? ids_d : nullptr, up_tbl);
        NCCK(cudaGetLastError());
    }

    void stage_ssd_experts_if_needed(LayerGpu & l, Workspace & w, int T, cudaStream_t st) {
        if (!l.has_ssd) { return; }
        DevCtx & d = devs_[(size_t) l.di];
        const int n_sel = T * (int) k_;
        if ((int) h_rids_.size() < n_sel) { h_rids_.resize((size_t) n_sel); }
        NCCK(cudaMemcpyAsync(h_rids_.data(), w.router_ids, (size_t) n_sel * sizeof(int32_t),
                             cudaMemcpyDeviceToHost, st));
        NCCK(cudaStreamSynchronize(st));
        if (!exp_counts_.empty()) {
            const size_t cbase = (size_t) l.layer_idx * (size_t) n_exp_;
            for (int i = 0; i < n_sel; ++i) {
                const int32_t eid = h_rids_[(size_t) i];
                if (eid >= 0 && (uint32_t) eid < n_exp_) {
                    ++exp_counts_[cbase + (size_t) eid];
                }
            }
        }
        ++d.ssd_calls;
        std::vector<int32_t> miss;
        for (int i = 0; i < n_sel; ++i) {
            const int32_t eid = h_rids_[(size_t) i];
            if (eid < 0 || (uint32_t) eid >= n_exp_ || l.exp_tier[(size_t) eid] != 2) { continue; }
            const int32_t sl = l.ssd_slot[(size_t) eid];
            if (sl >= 0 && d.ssd_slot_used[(size_t) sl] == d.ssd_calls) { continue; }
            ++ssd_lookups_;
            if (sl >= 0) {
                ++ssd_hits_;
                d.ssd_slot_used[(size_t) sl] = d.ssd_calls;
            } else if (std::find(miss.begin(), miss.end(), eid) == miss.end()) {
                miss.push_back(eid);
            } else {
                --ssd_lookups_;
            }
        }
        if (!miss.empty()) {
            std::vector<uint32_t> dirty_layers;
            auto mark_dirty = [&](uint32_t li) {
                if (std::find(dirty_layers.begin(), dirty_layers.end(), li) == dirty_layers.end()) {
                    dirty_layers.push_back(li);
                }
            };
            std::vector<tiers::SsdCopyJob> jobs;
            jobs.reserve(miss.size() * 2u);
            for (int32_t eid : miss) {
                int best = -1;
                uint64_t best_used = UINT64_MAX;
                for (int s = 0; s < d.ssd_ring_slots; ++s) {
                    if (d.ssd_slot_owner[(size_t) s] < 0) { best = s; break; }
                    if (d.ssd_slot_used[(size_t) s] < d.ssd_calls && d.ssd_slot_used[(size_t) s] < best_used) {
                        best = s;
                        best_used = d.ssd_slot_used[(size_t) s];
                    }
                }
                if (best < 0) {
                    throw error("cuda backend: SSD staging ring out of slots (" + std::to_string(d.ssd_ring_slots) + ")");
                }
                const int64_t old = d.ssd_slot_owner[(size_t) best];
                if (old >= 0) {
                    const uint32_t oil = (uint32_t) (old >> 20);
                    const uint32_t oe  = (uint32_t) (old & 0xfffffu);
                    LayerGpu & ol = (oil == n_layer_) ? mtp_layer_ : layers_[oil];
                    ol.ssd_slot[oe] = -1;
                    ol.up_ptrs_h[oe] = nullptr;
                    ol.dn_ptrs_h[oe] = nullptr;
                    mark_dirty(oil);
                }
                l.ssd_slot[(size_t) eid] = best;
                d.ssd_slot_owner[(size_t) best] = ((int64_t) l.layer_idx << 20) | (int64_t) eid;
                d.ssd_slot_used[(size_t) best] = d.ssd_calls;
                l.up_ptrs_h[(size_t) eid] = d.ssd_ring_up_d + (size_t) best * d.ssd_ring_up_stride;
                l.dn_ptrs_h[(size_t) eid] = d.ssd_ring_dn_d + (size_t) best * d.ssd_ring_dn_stride;
                mark_dirty(l.layer_idx);
                jobs.push_back({d.ssd_ring_up_h + (size_t) best * d.ssd_ring_up_stride,
                                l.h_up_src + (size_t) eid * l.up_stride,
                                l.up_df, l.up_file_off + (uint64_t) eid * l.up_stride, (size_t) l.up_stride});
                jobs.push_back({d.ssd_ring_dn_h + (size_t) best * d.ssd_ring_dn_stride,
                                l.h_dn_src + (size_t) eid * l.dn_stride,
                                l.dn_df, l.dn_file_off + (uint64_t) eid * l.dn_stride, (size_t) l.dn_stride});
            }
            tiers::run_ssd_jobs(jobs, direct_io_ok_);
            const size_t tbytes = (size_t) n_exp_ * sizeof(const uint8_t *);
            for (uint32_t li : dirty_layers) {
                LayerGpu & dl = (li == n_layer_) ? mtp_layer_ : layers_[li];
                NCCK(cudaMemcpyAsync(const_cast<const uint8_t **>(dl.up_table_d), dl.up_ptrs_h.data(), tbytes,
                                     cudaMemcpyHostToDevice, st));
                NCCK(cudaMemcpyAsync(const_cast<const uint8_t **>(dl.dn_table_d), dl.dn_ptrs_h.data(), tbytes,
                                     cudaMemcpyHostToDevice, st));
            }
        }
    }

    void dispatch_moe_router_and_helper(LayerGpu & l, Workspace & w, int T, int slot, cudaStream_t st) {
        if (l.ffn_up_exps.type != T_MXFP4 || l.ffn_down_exps.type != T_MXFP4) {
            throw error("cuda backend: routed experts are expected to be MXFP4");
        }
        DevCtx & lead   = devs_[(size_t) l.di];
        DevCtx & helper = devs_[(size_t) helper_di_];
        HelperExchSlot & ex = exch_[(size_t) l.exch_idx];

        // 1. Router + latent_down on Lead (both read ONLY w.shortcut — fuse into 1 launch for T<=8)
        bool fused_rl = false;
        if (T <= 8 && l.ffn_gate_inp.type == T_BF16 && l.ffn_latent_down.type == T_BF16) {
            Bf16Proj6 p{};
            p.n_mats = 2;
            p.W[0] = reinterpret_cast<const uint16_t *>(l.ffn_gate_inp.d);
            p.y[0] = w.router_logits; p.n_out[0] = (int) l.ffn_gate_inp.n_out; p.y_stride[0] = (int) n_exp_;
            p.W[1] = reinterpret_cast<const uint16_t *>(l.ffn_latent_down.d);
            p.y[1] = w.latent;        p.n_out[1] = (int) l.ffn_latent_down.n_out; p.y_stride[1] = (int) L_;
            p.cum_out[0] = 0; p.cum_out[1] = p.n_out[0]; p.cum_out[2] = p.n_out[0] + p.n_out[1];
            fused_rl = try_launch_bf16_fused(w, p, w.shortcut, (int) E_, (int) E_, T, st);
        }
        if (!fused_rl) {
            launch_gemm(w, l.ffn_gate_inp, w.shortcut, (int) E_, w.router_logits, (int) n_exp_, T, false, st);
        }
        if (n_exp_ <= 512) {
            router_topk_256_kernel<<<T, 256, 0, st>>>(w.router_logits, l.router_bias_d, (int) n_exp_, (int) k_,
                                                      m_.hp.router_bias_space == "logit" ? 1 : 0,
                                                      m_.hp.expert_weights_scale, w.router_ids, w.router_wts);
        } else {
            router_topk_kernel<32><<<T, 32, 0, st>>>(w.router_logits, l.router_bias_d, (int) n_exp_, (int) k_,
                                                     m_.hp.router_bias_space == "logit" ? 1 : 0,
                                                     m_.hp.expert_weights_scale, w.router_ids, w.router_wts);
        }
        NCCK(cudaGetLastError());
        stage_ssd_experts_if_needed(l, w, T, st);
        if (!fused_rl) {
            const bool reuse_sc = (T > 8 && l.ffn_gate_inp.type == l.ffn_latent_down.type &&
                                   (l.ffn_gate_inp.type == T_BF16 || l.ffn_gate_inp.type == T_Q8_0));
            launch_gemm(w, l.ffn_latent_down, w.shortcut, (int) E_, w.latent, (int) L_, T, reuse_sc, st);
        }

        // 2. Pack latent + router_ids + router_wts into ONE single contiguous transfer (or zero-copy write for small T)
        const int n_lat = T * (int) L_;
        const int n_kw  = T * (int) k_;
        bool req_bf16 = false;
#if defined(MAYA_USE_HIP)
        req_bf16 = (T >= 9 && helper.has_wmma && moe_wmma_enabled_ &&
                    (L_ % 256) == 0 && (Fx_ % 256) == 0 && n_exp_ <= 512);
#endif
        const int n_lat_u = req_bf16 ? (n_lat >> 1) : n_lat;
        const int tot_u = n_lat_u + 2 * n_kw;
        const size_t req_bytes = (size_t) tot_u * sizeof(uint32_t);
        const size_t lat_bytes = (size_t) n_lat * sizeof(float);
        const size_t req_lat_bytes = (size_t) n_lat_u * sizeof(uint32_t);
        const bool lead_zc = (T <= 8 && mixed_lead_zerocopy_ && l.di == 0 && ex.d_lead_req != nullptr);
        if (lead_zc) {
            pack_helper_req_kernel<<<grid_for(tot_u, 256), 256, 0, st>>>(
                w.latent, w.router_ids, w.router_wts, n_lat, n_kw, ex.d_lead_req);
            NCCK(cudaGetLastError());
        } else {
#if defined(MAYA_USE_HIP)
            if (req_bf16) {
                pack_helper_req_bf16_kernel<<<grid_for(tot_u, 256), 256, 0, st>>>(
                    w.latent, w.router_ids, w.router_wts, n_lat, n_kw, w.helper_req);
            } else
#endif
            {
                pack_helper_req_kernel<<<grid_for(tot_u, 256), 256, 0, st>>>(
                    w.latent, w.router_ids, w.router_wts, n_lat, n_kw, w.helper_req);
            }
            NCCK(cudaGetLastError());
            NCCK(cudaMemcpyAsync(ex.h_req, w.helper_req, req_bytes, cudaMemcpyDeviceToHost, st));
        }
        l.last_T_recorded = T;
        l.has_ids_pending = true;
        l.last_req_bf16   = req_bf16;
        NCCK(cudaEventRecord(lead.ev_req[slot], st));

        // 3. Enqueue Helper's offloaded routed experts on helper.stream
        if (mixed_sync_host_) {
            NCCK(cudaEventSynchronize(lead.ev_req[slot]));
            cudaSetDevice(helper.runtime);
        } else {
            cudaSetDevice(helper.runtime);
            NCCK(cudaStreamWaitEvent(helper.stream, lead.ev_req[slot], 0));
        }
        Workspace & hw = helper.ws;
        const float *   h_lat_d    = nullptr;
        const short *   h_lat_bf16 = nullptr;
        const int32_t * h_ids_d    = nullptr;
        const float *   h_wts_d    = nullptr;
        float *         h_out_d    = nullptr;
        if (mixed_zerocopy_ && ex.d_helper_req) {
            if (req_bf16) {
                h_lat_bf16 = reinterpret_cast<const short *>(ex.d_helper_req);
            } else {
                h_lat_d = reinterpret_cast<const float *>(ex.d_helper_req);
            }
            h_ids_d = reinterpret_cast<const int32_t *>(ex.d_helper_req + n_lat_u);
            h_wts_d = reinterpret_cast<const float *>(ex.d_helper_req + n_lat_u + n_kw);
            h_out_d = ex.d_helper_out;
        } else {
            NCCK(cudaMemcpyAsync(hw.latent,     ex.h_req,                  req_lat_bytes,                   cudaMemcpyHostToDevice, helper.stream));
            NCCK(cudaMemcpyAsync(hw.router_ids, ex.h_req + n_lat_u,        (size_t) n_kw * sizeof(int32_t), cudaMemcpyHostToDevice, helper.stream));
            NCCK(cudaMemcpyAsync(hw.router_wts, ex.h_req + n_lat_u + n_kw, (size_t) n_kw * sizeof(float),   cudaMemcpyHostToDevice, helper.stream));
            if (req_bf16) {
                h_lat_bf16 = reinterpret_cast<const short *>(hw.latent);
            } else {
                h_lat_d = hw.latent;
            }
            h_ids_d = hw.router_ids;
            h_wts_d = hw.router_wts;
            h_out_d = hw.routed;
        }
        const bool helper_all_decode = (T <= 8 && mixed_decode_helper_all_ && l.helper_up_direct != nullptr &&
                                        l.helper_dn_direct != nullptr &&
                                        (l.n_lead_exp + l.n_helper_exp) == n_exp_);
        if (helper_all_decode) {
            DevMat up_all = l.ffn_up_exps;
            DevMat dn_all = l.ffn_down_exps;
            up_all.d = const_cast<uint8_t *>(l.helper_up_direct);
            dn_all.d = const_cast<uint8_t *>(l.helper_dn_direct);
            up_all.expert_stride = l.up_stride;
            dn_all.expert_stride = l.dn_stride;
            launch_moe_experts_core(up_all, dn_all, nullptr, nullptr,
                                    hw, h_lat_d, h_ids_d, h_wts_d, h_out_d, T, helper.stream, (int) n_exp_, h_lat_bf16);
        } else {
            launch_moe_experts_core(l.ffn_up_exps, l.ffn_down_exps, l.helper_up_table_d, l.helper_dn_table_d,
                                    hw, h_lat_d, h_ids_d, h_wts_d, h_out_d, T, helper.stream, (int) l.n_helper_exp, h_lat_bf16);
        }
        if (!(mixed_zerocopy_ && ex.d_helper_req)) {
            NCCK(cudaMemcpyAsync(ex.h_out, hw.routed, lat_bytes, cudaMemcpyDeviceToHost, helper.stream));
        }
        NCCK(cudaEventRecord(helper.ev_done[slot], helper.stream));

        // Restore Lead as active device
        cudaSetDevice(lead.runtime);
    }

    void finish_helper_moe(LayerGpu & l, Workspace & w, int T, int slot, cudaStream_t st, bool combine_add = true) {
        DevCtx & lead   = devs_[(size_t) l.di];
        DevCtx & helper = devs_[(size_t) helper_di_];
        HelperExchSlot & ex = exch_[(size_t) l.exch_idx];

        // 1. Run shared expert on Lead (still overlapping Helper)
        launch_gemm(w, l.ffn_up_shexp, w.ffn_in, (int) E_, w.buf_a, (int) Fx_, T, false, st, /*relu2=*/true);
        launch_gemm(w, l.ffn_down_shexp, w.buf_a, (int) Fx_, w.ffn_out, (int) E_, T, false, st);

        // 2. Run Lead's hot routed experts on Lead (still overlapping Helper; skipped on small-T when Helper runs all k)
        const bool helper_all_decode = (T <= 8 && mixed_decode_helper_all_ && l.helper_up_direct != nullptr &&
                                        l.helper_dn_direct != nullptr &&
                                        (l.n_lead_exp + l.n_helper_exp) == n_exp_);
        const bool run_lead = l.has_lead_experts && !helper_all_decode;
        if (run_lead) {
            launch_moe_experts_core(l.ffn_up_exps, l.ffn_down_exps, l.up_table_d, l.dn_table_d,
                                    w, w.latent, w.router_ids, w.router_wts, w.routed, T, st, (int) l.n_lead_exp);
        }

        // 3. Join Helper partial latent routed sum
        if (mixed_sync_host_) {
            cudaSetDevice(helper.runtime);
            NCCK(cudaEventSynchronize(helper.ev_done[slot]));
            cudaSetDevice(lead.runtime);
        } else {
            NCCK(cudaStreamWaitEvent(st, helper.ev_done[slot], 0));
        }
        const size_t lat_bytes = (size_t) T * (size_t) L_ * sizeof(float);
        const bool lead_zc = (T <= 8 && mixed_lead_zerocopy_ && l.di == 0 && ex.d_lead_out != nullptr);
        const float * routed_in = w.routed;
        if (run_lead) {
            if (lead_zc) {
                add_kernel<<<grid_for(T * (int) L_, 256), 256, 0, st>>>(w.routed, ex.d_lead_out, T * (int) L_);
            } else {
                NCCK(cudaMemcpyAsync(w.routed_norm, ex.h_out, lat_bytes, cudaMemcpyHostToDevice, st));
                add_kernel<<<grid_for(T * (int) L_, 256), 256, 0, st>>>(w.routed, w.routed_norm, T * (int) L_);
            }
            NCCK(cudaGetLastError());
        } else if (lead_zc) {
            routed_in = ex.d_lead_out;
        } else {
            NCCK(cudaMemcpyAsync(w.routed, ex.h_out, lat_bytes, cudaMemcpyHostToDevice, st));
        }

        // 4. Routed RMSNorm + latent_up + combine with shared expert (or leave split for fused wide_write_add2)
        launch_rmsnorm(routed_in, l.ffn_routed_norm, w.routed_norm, (int) L_, T, st);
        launch_gemm(w, l.ffn_latent_up, w.routed_norm, (int) L_, w.routed_out, (int) E_, T, false, st);
        if (combine_add) {
            add_kernel<<<grid_for(T * (int) E_, 256), 256, 0, st>>>(w.ffn_out, w.routed_out, T * (int) E_);
            NCCK(cudaGetLastError());
        }
    }

    void run_moe(LayerGpu & l, Workspace & w, int T, cudaStream_t st = 0) {
        if (l.has_helper) {
            const int slot = exch_slot_;
            exch_slot_ ^= 1;
            dispatch_moe_router_and_helper(l, w, T, slot, st);
            finish_helper_moe(l, w, T, slot, st);
            return;
        }
        bool fused_rl = false;
        if (T <= 8 && !l.has_host_stage && l.ffn_gate_inp.type == T_BF16 && l.ffn_latent_down.type == T_BF16
#if defined(MAYA_USE_HIP)
            && devs_[(size_t) l.di].sdma_slots == 0
#endif
        ) {
            Bf16Proj6 p{};
            p.n_mats = 2;
            p.W[0] = reinterpret_cast<const uint16_t *>(l.ffn_gate_inp.d);
            p.y[0] = w.router_logits; p.n_out[0] = (int) l.ffn_gate_inp.n_out; p.y_stride[0] = (int) n_exp_;
            p.W[1] = reinterpret_cast<const uint16_t *>(l.ffn_latent_down.d);
            p.y[1] = w.latent;        p.n_out[1] = (int) l.ffn_latent_down.n_out; p.y_stride[1] = (int) L_;
            p.cum_out[0] = 0; p.cum_out[1] = p.n_out[0]; p.cum_out[2] = p.n_out[0] + p.n_out[1];
            fused_rl = try_launch_bf16_fused(w, p, w.shortcut, (int) E_, (int) E_, T, st);
        }
        if (!fused_rl) {
            launch_gemm(w, l.ffn_gate_inp, w.shortcut, (int) E_, w.router_logits, (int) n_exp_, T, false, st);
        }
        if (l.ffn_up_exps.type != T_MXFP4 || l.ffn_down_exps.type != T_MXFP4) {
            throw error("cuda backend: routed experts are expected to be MXFP4");
        }
        if (n_exp_ <= 512) {
            router_topk_256_kernel<<<T, 256, 0, st>>>(w.router_logits, l.router_bias_d, (int) n_exp_, (int) k_,
                                                      m_.hp.router_bias_space == "logit" ? 1 : 0,
                                                      m_.hp.expert_weights_scale, w.router_ids, w.router_wts);
        } else {
            router_topk_kernel<32><<<T, 32, 0, st>>>(w.router_logits, l.router_bias_d, (int) n_exp_, (int) k_,
                                                     m_.hp.router_bias_space == "logit" ? 1 : 0,
                                                     m_.hp.expert_weights_scale, w.router_ids, w.router_wts);
        }
        NCCK(cudaGetLastError());
#if !defined(MAYA_USE_SYCL)
        if (l.exp_tier_d) {
            moe_track_hits_kernel<<<1, 1, 0, st>>>(w.router_ids, T * (int) k_, (int) n_exp_,
                                                   l.exp_tier_d, l.exp_counts_d, devs_[(size_t) l.di].d_exp_stats);
            NCCK(cudaGetLastError());
        } else {
            host_vram_hits_    += (uint64_t) T * (uint64_t) k_;
            host_vram_lookups_ += (uint64_t) T * (uint64_t) k_;
        }
#endif
        bool moe_done = false;
        bool moe_reduced = false;
        bool shexp_done = false;
        if (cpu_moe_ && l.n_ram > 0 && l.ram_n_parts > 0 && !moe_cpu_pool_ptrs_.empty() &&
            (L_ % 32) == 0 && (Fx_ % 32) == 0) {
            stage_ssd_experts_if_needed(l, w, T, st);
            if (!fused_rl) {
                const bool reuse_sc = (T > 8 && l.ffn_gate_inp.type == l.ffn_latent_down.type &&
                                       (l.ffn_gate_inp.type == T_BF16 || l.ffn_gate_inp.type == T_Q8_0));
                launch_gemm(w, l.ffn_latent_down, w.shortcut, (int) E_, w.latent, (int) L_, T, reuse_sc, st);
            }
            DevCtx & d = devs_[(size_t) l.di];
            const int n_pairs = T * (int) k_;
            const int nh = l.ram_n_parts;
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
            static const bool cpu_moe_overlap = (env_flag("MAYA_NC_CPU_MOE_OVERLAP") != 0);
            if (cpu_moe_overlap && T <= 8 && n_pairs <= 64 && !l.has_ssd &&
                l.up_table_d != nullptr && l.dn_table_d != nullptr) {
                // Zero-stall T<=8 decode/MTP fast path:
                // 1. Copy routing + latent D2H and record ev_pack.
                NCCK(cudaMemcpyAsync(h_moe_ids_, w.router_ids, (size_t) n_pairs * sizeof(int32_t),
                                     cudaMemcpyDeviceToHost, st));
                NCCK(cudaMemcpyAsync(h_moe_wts_, w.router_wts, (size_t) n_pairs * sizeof(float),
                                     cudaMemcpyDeviceToHost, st));
                NCCK(cudaMemcpyAsync(h_moe_lat_, w.latent, (size_t) T * (size_t) L_ * sizeof(float),
                                     cudaMemcpyDeviceToHost, st));
                NCCK(cudaEventRecord(d.ev_pack, st));
                // 2. Immediately enqueue BOTH shared expert AND all GPU-resident VRAM experts before waiting!
                //    up_table_d[eid]==nullptr for RAM experts, so dp4a & reduce kernels skip RAM slots natively
                //    with zero cudaMemsetAsync and zero 4x H2D bucketing copies.
                launch_gemm(w, l.ffn_up_shexp, w.ffn_in, (int) E_, w.buf_a, (int) Fx_, T, false, st, /*relu2=*/true);
                launch_gemm(w, l.ffn_down_shexp, w.buf_a, (int) Fx_, w.ffn_out, (int) E_, T, false, st);
                launch_moe_experts_core(l.ffn_up_exps, l.ffn_down_exps, l.up_table_d, l.dn_table_d,
                                        w, w.latent, w.router_ids, w.router_wts, w.routed, T, st);
                // 3. Synchronize ONLY the tiny D2H event while GPU executes shared + VRAM experts in parallel.
                NCCK(cudaEventSynchronize(d.ev_pack));
                bool any_ram_hit = false;
                for (int p = 0; p < n_pairs; ++p) {
                    const int32_t eid = h_moe_ids_[p];
                    if (eid >= 0 && (uint32_t) eid < n_exp_ && l.exp_tier[(size_t) eid] == 1) {
                        any_ram_hit = true;
                        break;
                    }
                }
                if (any_ram_hit) {
                    // Sparse-bucket only the few touched RAM experts (no O(n_exp) memset/scan).
                    int32_t ram_eids[64];
                    int32_t ram_cnt[64];
                    int32_t n_cpu_u = 0;
                    int32_t c_tot = 0;
                    for (int p = 0; p < n_pairs; ++p) {
                        const int32_t eid = h_moe_ids_[p];
                        if (eid < 0 || (uint32_t) eid >= n_exp_ || l.exp_tier[(size_t) eid] != 1) { continue; }
                        int idx = -1;
                        for (int j = 0; j < n_cpu_u; ++j) {
                            if (ram_eids[j] == eid) { idx = j; break; }
                        }
                        if (idx < 0) {
                            idx = n_cpu_u++;
                            ram_eids[idx] = eid;
                            ram_cnt[idx]  = 0;
                        }
                        ++ram_cnt[idx];
                        ++c_tot;
                    }
                    moe_c_off_.clear();
                    for (int X = 0; X < nh; ++X) {
                        moe_c_up_ptrs_[X].clear();
                        moe_c_dn_ptrs_[X].clear();
                    }
                    moe_c_off_.push_back(0);
                    int32_t pos_arr[64];
                    int32_t cur = 0;
                    for (int j = 0; j < n_cpu_u; ++j) {
                        const int32_t e     = ram_eids[j];
                        const int32_t rslot = l.ram_slot_of[(size_t) e];
                        for (int X = 0; X < nh; ++X) {
                            moe_c_up_ptrs_[X].push_back(l.up_ram_parts[X] + (size_t) rslot * (size_t) l.up_part_stride);
                            moe_c_dn_ptrs_[X].push_back(l.dn_ram_parts[X] + (size_t) rslot * (size_t) l.dn_part_stride);
                        }
                        pos_arr[j] = cur;
                        cur += ram_cnt[j];
                        moe_c_off_.push_back(cur);
                    }
                    if ((int) moe_c_toks_.size() < c_tot) {
                        moe_c_toks_.resize((size_t) c_tot);
                        moe_c_wts_.resize((size_t) c_tot);
                    }
                    for (int p = 0; p < n_pairs; ++p) {
                        const int32_t eid = h_moe_ids_[p];
                        if (eid < 0 || (uint32_t) eid >= n_exp_ || l.exp_tier[(size_t) eid] != 1) { continue; }
                        for (int j = 0; j < n_cpu_u; ++j) {
                            if (ram_eids[j] == eid) {
                                const int idx = pos_arr[j]++;
                                moe_c_toks_[(size_t) idx] = p / (int) k_;
                                moe_c_wts_[(size_t) idx]  = h_moe_wts_[p];
                                break;
                            }
                        }
                    }
                    const uint8_t * const * up_arr[nc::kMaxNumaPools];
                    const uint8_t * const * dn_arr[nc::kMaxNumaPools];
                    for (int X = 0; X < nh; ++X) {
                        up_arr[X] = moe_c_up_ptrs_[X].data();
                        dn_arr[X] = moe_c_dn_ptrs_[X].data();
                    }
                    nc::mxfp4_moe_cpu_batch(moe_cpu_pool_ptrs_.data(), nh, moe_cpu_scratch_,
                                            n_cpu_u, up_arr, dn_arr,
                                            moe_c_off_.data(), moe_c_toks_.data(), moe_c_wts_.data(),
                                            h_moe_lat_, h_moe_routed_, T, (int) L_, (int) Fx_);
                    NCCK(cudaMemcpyAsync(w.routed_norm, h_moe_routed_, (size_t) T * (size_t) L_ * sizeof(float),
                                         cudaMemcpyHostToDevice, st));
                    add_kernel<<<grid_for(T * (int) L_, 256), 256, 0, st>>>(w.routed, w.routed_norm, T * (int) L_);
                    NCCK(cudaGetLastError());
                }
                launch_rmsnorm(w.routed, l.ffn_routed_norm, w.routed_norm, (int) L_, T, st);
                launch_gemm(w, l.ffn_latent_up, w.routed_norm, (int) L_, w.routed_out, (int) E_, T, false, st);
                add_kernel<<<grid_for(T * (int) E_, 256), 256, 0, st>>>(w.ffn_out, w.routed_out, T * (int) E_);
                NCCK(cudaGetLastError());
                return;
            }
#endif
            // 1. Copy tiny routing + latent buffers D2H and record event
            NCCK(cudaMemcpyAsync(h_moe_ids_, w.router_ids, (size_t) n_pairs * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, st));
            NCCK(cudaMemcpyAsync(h_moe_wts_, w.router_wts, (size_t) n_pairs * sizeof(float),
                                 cudaMemcpyDeviceToHost, st));
            NCCK(cudaMemcpyAsync(h_moe_lat_, w.latent, (size_t) T * (size_t) L_ * sizeof(float),
                                 cudaMemcpyDeviceToHost, st));
            NCCK(cudaEventRecord(d.ev_pack, st));
            // 2. Overlap: immediately enqueue shared expert on GPU while D2H finishes and CPU prepares buckets
            launch_gemm(w, l.ffn_up_shexp, w.ffn_in, (int) E_, w.buf_a, (int) Fx_, T, false, st, /*relu2=*/true);
            launch_gemm(w, l.ffn_down_shexp, w.buf_a, (int) Fx_, w.ffn_out, (int) E_, T, false, st);
            NCCK(cudaEventSynchronize(d.ev_pack));

            // 3. Bucket pairs into GPU-side (tier 0 VRAM + tier 2 staged SSD) vs CPU-side (tier 1 RAM) (zero heap allocs)
            if (moe_g_cnt_.size() < (size_t) n_exp_) {
                moe_g_cnt_.resize((size_t) n_exp_);
                moe_c_cnt_.resize((size_t) n_exp_);
                moe_g_pos_.resize((size_t) n_exp_);
                moe_c_pos_.resize((size_t) n_exp_);
            }
            std::memset(moe_g_cnt_.data(), 0, (size_t) n_exp_ * sizeof(int32_t));
            std::memset(moe_c_cnt_.data(), 0, (size_t) n_exp_ * sizeof(int32_t));
            for (int p = 0; p < n_pairs; ++p) {
                const int32_t eid = h_moe_ids_[p];
                if (eid < 0 || (uint32_t) eid >= n_exp_) { continue; }
                if (l.exp_tier[(size_t) eid] == 1) { ++moe_c_cnt_[(size_t) eid]; }
                else                               { ++moe_g_cnt_[(size_t) eid]; }
            }
            int32_t n_gpu_u = 0, n_cpu_u = 0, n_stage_u = 0;
            int32_t g_tot = 0, c_tot = 0, s_tot = 0;
            moe_c_off_.clear();
            for (int X = 0; X < nh; ++X) {
                moe_c_up_ptrs_[X].clear();
                moe_c_dn_ptrs_[X].clear();
            }
            h_vram_off_[0] = 0;
            moe_c_off_.push_back(0);
            moe_ram_eids_.clear();
            for (uint32_t e = 0; e < n_exp_; ++e) {
                if (moe_g_cnt_[e] > 0) {
                    h_vram_uniq_[n_gpu_u] = (int32_t) e;
                    moe_g_pos_[e] = g_tot;
                    g_tot += moe_g_cnt_[e];
                    h_vram_off_[++n_gpu_u] = g_tot;
                }
                if (moe_c_cnt_[e] > 0) {
                    moe_ram_eids_.push_back((int32_t) e);
                }
            }
            // Adaptive hybrid GPU+CPU split for prefill (T >= 128): stream heaviest RAM experts via double-buffered
            // PCIe DMA -> GPU WMMA Tensor Cores in parallel while CPU INT8 lane computes the remaining lighter experts!
            if (moe_is_staged_.size() < (size_t) n_exp_) { moe_is_staged_.resize((size_t) n_exp_, 0); }
            std::memset(moe_is_staged_.data(), 0, (size_t) n_exp_);
            moe_stage_rslots_.clear();
            moe_stage_off_.clear();
#if !defined(MAYA_USE_SYCL)
            const bool can_stage_wmma =
#if defined(MAYA_USE_HIP)
                w.has_wmma && moe_wmma_enabled_ && (L_ % 256) == 0 && (Fx_ % 256) == 0;
#else
                w.has_wmma;
#endif
            if (prefill_stage_ok_ && d.stage_ready && can_stage_wmma && T >= 128 &&
                (int) moe_ram_eids_.size() >= DevCtx::kStageBatch) {
                std::sort(moe_ram_eids_.begin(), moe_ram_eids_.end(), [&](int32_t a, int32_t b) {
                    return moe_c_cnt_[(size_t) a] != moe_c_cnt_[(size_t) b]
                        ? (moe_c_cnt_[(size_t) a] > moe_c_cnt_[(size_t) b]) : (a < b);
                });
                int64_t total_ram_pairs = 0;
                for (int32_t e : moe_ram_eids_) { total_ram_pairs += moe_c_cnt_[(size_t) e]; }
                const double gpu_u = std::max(50.0, est_gpu_us_per_exp_);
                const double cpu_p = std::max(0.5, est_cpu_us_per_pair_);
                int best_k = 0;
                double best_t = (double) total_ram_pairs * cpu_p;
                int64_t staged_p = 0;
                for (size_t idx = 0; idx < moe_ram_eids_.size(); ++idx) {
                    staged_p += moe_c_cnt_[(size_t) moe_ram_eids_[idx]];
                    const int k = (int) idx + 1;
                    const double t_gpu = (double) k * gpu_u;
                    const double t_cpu = (double) (total_ram_pairs - staged_p) * cpu_p;
                    const double t_mx  = std::max(t_gpu, t_cpu);
                    if (t_mx < best_t) {
                        best_t = t_mx;
                        best_k = k;
                    }
                    if (t_gpu > t_cpu) { break; }
                }
                if (best_k >= DevCtx::kStageBatch) {
                    n_stage_u = best_k;
                    moe_stage_off_.push_back(0);
                    for (int i = 0; i < n_stage_u; ++i) {
                        const int32_t e = moe_ram_eids_[(size_t) i];
                        moe_is_staged_[(size_t) e] = 1;
                        moe_stage_rslots_.push_back(l.ram_slot_of[(size_t) e]);
                        moe_c_pos_[(size_t) e] = s_tot;
                        s_tot += moe_c_cnt_[(size_t) e];
                        moe_stage_off_.push_back(s_tot);
                    }
                }
            }
#endif
            for (size_t i = (size_t) n_stage_u; i < moe_ram_eids_.size(); ++i) {
                const int32_t e = moe_ram_eids_[i];
                const int32_t rslot = l.ram_slot_of[(size_t) e];
                for (int X = 0; X < nh; ++X) {
                    moe_c_up_ptrs_[X].push_back(l.up_ram_parts[X] + (size_t) rslot * (size_t) l.up_part_stride);
                    moe_c_dn_ptrs_[X].push_back(l.dn_ram_parts[X] + (size_t) rslot * (size_t) l.dn_part_stride);
                }
                moe_c_pos_[(size_t) e] = c_tot;
                c_tot += moe_c_cnt_[(size_t) e];
                moe_c_off_.push_back(c_tot);
                ++n_cpu_u;
            }
            if ((int) moe_c_toks_.size() < c_tot) {
                moe_c_toks_.resize((size_t) c_tot);
                moe_c_wts_.resize((size_t) c_tot);
            }
            for (int p = 0; p < n_pairs; ++p) {
                const int32_t eid = h_moe_ids_[p];
                if (eid < 0 || (uint32_t) eid >= n_exp_) { continue; }
                if (l.exp_tier[(size_t) eid] == 1) {
                    if (moe_is_staged_[(size_t) eid]) {
                        h_stage_pairs_[moe_c_pos_[(size_t) eid]++] = p;
                    } else {
                        const int idx = moe_c_pos_[(size_t) eid]++;
                        moe_c_toks_[(size_t) idx] = p / (int) k_;
                        moe_c_wts_[(size_t) idx]  = h_moe_wts_[p];
                    }
                } else {
                    h_vram_pairs_[moe_g_pos_[(size_t) eid]++] = p;
                }
            }

            // 4. Prepare GPU buf_a + VRAM/SSD experts (and stage sorted pairs if GPU prefill staging is active)
            if (n_gpu_u > 0 || n_stage_u > 0) {
                NCCK(cudaMemsetAsync(w.buf_a, 0, (size_t) n_pairs * (size_t) L_ * sizeof(float), st));
            }
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
            if ((n_gpu_u > 0 && w.has_wmma && T >= 32) || n_stage_u > 0) {
                prep_x_f16_kernel<<<T, 256, 0, st>>>(w.latent, (int) L_, w.x16, w.x16_scale, (int) L_);
                NCCK(cudaGetLastError());
            }
#endif
            if (n_gpu_u > 0) {
                NCCK(cudaMemcpyAsync(w.moe_uniq_eids, h_vram_uniq_, (size_t) n_gpu_u * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, st));
                NCCK(cudaMemcpyAsync(w.moe_exp_off, h_vram_off_, (size_t) (n_gpu_u + 1) * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, st));
                NCCK(cudaMemcpyAsync(w.moe_sorted_pairs, h_vram_pairs_, (size_t) g_tot * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, st));
                h_vram_uniq_[n_exp_] = n_gpu_u;
                NCCK(cudaMemcpyAsync(w.moe_n_uniq, h_vram_uniq_ + n_exp_, sizeof(int32_t), cudaMemcpyHostToDevice, st));
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
                if (w.has_wmma && T >= 32) {
                    __half * exp_up_h = reinterpret_cast<__half *>(w.exp_up);
                    static const bool no_moe_k64 = (env_flag("MAYA_NC_NO_MOE_K64") == 1);
                    if (!no_moe_k64 && (L_ % 64) == 0 && (Fx_ % 64) == 0) {
                        moe_up_mxfp4_grouped_wmma_k64_kernel<<<dim3((unsigned) grid_for((int) Fx_, 64), (unsigned) n_gpu_u, 1u), 256, 0, st>>>(
                            l.ffn_up_exps.d, l.up_table_d, l.ffn_up_exps.expert_stride, (int) L_, (int) Fx_, (int) k_,
                            w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, w.x16, w.x16_scale, exp_up_h);
                        NCCK(cudaGetLastError());
                        moe_down_slot_mxfp4_grouped_wmma_k64_kernel<<<dim3((unsigned) grid_for((int) L_, 64), (unsigned) n_gpu_u, 1u), 256, 0, st>>>(
                            l.ffn_down_exps.d, l.dn_table_d, l.ffn_down_exps.expert_stride, (int) Fx_, (int) L_,
                            w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, w.router_wts,
                            exp_up_h, w.buf_a);
                    } else {
                        moe_up_mxfp4_grouped_wmma_kernel<<<dim3((unsigned) grid_for((int) Fx_, 64), (unsigned) n_gpu_u, 1u), 256, 0, st>>>(
                            l.ffn_up_exps.d, l.up_table_d, l.ffn_up_exps.expert_stride, (int) L_, (int) Fx_, (int) k_,
                            w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, w.x16, w.x16_scale, exp_up_h);
                        NCCK(cudaGetLastError());
                        moe_down_slot_mxfp4_grouped_wmma_kernel<<<dim3((unsigned) grid_for((int) L_, 64), (unsigned) n_gpu_u, 1u), 256, 0, st>>>(
                            l.ffn_down_exps.d, l.dn_table_d, l.ffn_down_exps.expert_stride, (int) Fx_, (int) L_,
                            w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, w.router_wts,
                            exp_up_h, w.buf_a);
                    }
                } else
#elif defined(MAYA_USE_HIP)
                if (w.has_wmma && moe_wmma_enabled_ && T >= 9 && (L_ % 256) == 0 && (Fx_ % 256) == 0) {
                    short * exp_up_bf16 = reinterpret_cast<short *>(w.exp_up);
                    moe_up_mxfp4_grouped_wmma_kernel<<<dim3((unsigned) grid_for((int) Fx_, 64), (unsigned) n_gpu_u, 1u), 128, 0, st>>>(
                        l.ffn_up_exps.d, l.up_table_d, l.ffn_up_exps.expert_stride, (int) L_, (int) Fx_, (int) k_,
                        w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, w.latent, nullptr, exp_up_bf16);
                    NCCK(cudaGetLastError());
                    if (T >= 128 && (Fx_ % 64) == 0) {
                        moe_down_slot_mxfp4_grouped_wmma_64x32_k64_kernel<<<dim3((unsigned) grid_for((int) L_, 64), (unsigned) n_gpu_u, 1u), 256, 0, st>>>(
                            l.ffn_down_exps.d, l.dn_table_d, l.ffn_down_exps.expert_stride, (int) Fx_, (int) L_,
                            w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, w.router_wts, exp_up_bf16, w.buf_a);
                    } else {
                        moe_down_slot_mxfp4_grouped_wmma_kernel<<<dim3((unsigned) grid_for((int) L_, 64), (unsigned) n_gpu_u, 1u), 128, 0, st>>>(
                            l.ffn_down_exps.d, l.dn_table_d, l.ffn_down_exps.expert_stride, (int) Fx_, (int) L_,
                            w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, w.router_wts, exp_up_bf16, w.buf_a);
                    }
                } else
#endif
                {
                    quant_x_q8_kernel<<<dim3((unsigned) grid_for((int) (L_ >> 5), 8), (unsigned) T, 1u), 256, 0, st>>>(
                        w.latent, (int) L_, w.xq, w.xd, (int) L_);
                    NCCK(cudaGetLastError());
                    moe_up_mxfp4_grouped_dp4a_kernel<<<dim3((unsigned) grid_for((int) Fx_, 8), (unsigned) n_gpu_u, 1u), 256, 0, st>>>(
                        l.ffn_up_exps.d, l.up_table_d, l.ffn_up_exps.expert_stride, (int) L_, (int) Fx_, (int) k_,
                        w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, w.xq, w.xd, w.exp_up);
                    NCCK(cudaGetLastError());
                    quant_x_q8_kernel<<<dim3((unsigned) grid_for((int) (Fx_ >> 5), 8), (unsigned) n_pairs, 1u), 256, 0, st>>>(
                        w.exp_up, (int) Fx_, w.xq, w.xd, (int) Fx_);
                    NCCK(cudaGetLastError());
                    moe_down_slot_mxfp4_grouped_dp4a_kernel<<<dim3((unsigned) grid_for((int) L_, 8), (unsigned) n_gpu_u, 1u), 256, 0, st>>>(
                        l.ffn_down_exps.d, l.dn_table_d, l.ffn_down_exps.expert_stride, (int) Fx_, (int) L_,
                        w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, w.router_wts,
                        w.xq, w.xd, w.buf_a);
                }
                NCCK(cudaGetLastError());
            }
#if !defined(MAYA_USE_SYCL)
            if (n_stage_u > 0) {
                NCCK(cudaMemcpyAsync(w.moe_sorted_pairs + g_tot, h_stage_pairs_, (size_t) s_tot * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, st));
            }
            // 5. Run double-buffered GPU PCIe DMA -> WMMA staging AND CPU INT8 RAM experts 100% IN PARALLEL!
            double gpu_stage_us = 0.0;
            auto run_stage_feeder = [&]() {
                cudaSetDevice(d.runtime);
                const auto tg0 = std::chrono::steady_clock::now();
                int banks_used = 0;
                for (int b = 0; b < n_stage_u; b += DevCtx::kStageBatch) {
                    const int bc = std::min(DevCtx::kStageBatch, n_stage_u - b);
                    const int bank = (b / DevCtx::kStageBatch) & 1;
                    if (b >= DevCtx::kStageBanks * DevCtx::kStageBatch) {
                        NCCK(cudaEventSynchronize(d.ev_stage_done[bank]));
                    }
                    for (int i = 0; i < bc; ++i) {
                        const int32_t rslot = moe_stage_rslots_[(size_t) (b + i)];
                        uint8_t * dst_up = h_stage_up_[bank] + (size_t) i * (size_t) l.up_stride;
                        uint8_t * dst_dn = h_stage_dn_[bank] + (size_t) i * (size_t) l.dn_stride;
                        for (int X = 0; X < nh; ++X) {
                            std::memcpy(dst_up + (size_t) X * (size_t) l.up_part_stride,
                                        l.up_ram_parts[X] + (size_t) rslot * (size_t) l.up_part_stride,
                                        (size_t) l.up_part_stride);
                            std::memcpy(dst_dn + (size_t) X * (size_t) l.dn_part_stride,
                                        l.dn_ram_parts[X] + (size_t) rslot * (size_t) l.dn_part_stride,
                                        (size_t) l.dn_part_stride);
                        }
                    }
                    const int base_p = moe_stage_off_[(size_t) b];
                    for (int i = 0; i < bc; ++i) { h_stage_meta_[bank][i] = i; }
                    for (int i = 0; i <= bc; ++i) { h_stage_meta_[bank][4 + i] = moe_stage_off_[(size_t) (b + i)] - base_p; }
                    h_stage_meta_[bank][9] = bc;

                    NCCK(cudaMemcpyAsync(d.stage_up_d[bank], h_stage_up_[bank], (size_t) bc * (size_t) l.up_stride,
                                         cudaMemcpyHostToDevice, d.copy_h2d_stream));
                    NCCK(cudaMemcpyAsync(d.stage_dn_d[bank], h_stage_dn_[bank], (size_t) bc * (size_t) l.dn_stride,
                                         cudaMemcpyHostToDevice, d.copy_h2d_stream));
                    NCCK(cudaMemcpyAsync(d.stage_meta_d[bank], h_stage_meta_[bank], 10u * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, d.copy_h2d_stream));
                    NCCK(cudaEventRecord(d.ev_stage_h2d[bank], d.copy_h2d_stream));

                    NCCK(cudaStreamWaitEvent(st, d.ev_stage_h2d[bank], 0));
#if defined(MAYA_USE_HIP)
                    short * exp_up_bf16 = reinterpret_cast<short *>(w.exp_up);
                    moe_up_mxfp4_grouped_wmma_kernel<<<dim3((unsigned) grid_for((int) Fx_, 64), (unsigned) bc, 1u), 128, 0, st>>>(
                        d.stage_up_d[bank], nullptr, l.up_stride, (int) L_, (int) Fx_, (int) k_,
                        d.stage_meta_d[bank], d.stage_meta_d[bank] + 4, w.moe_sorted_pairs + g_tot + base_p,
                        d.stage_meta_d[bank] + 9, w.latent, nullptr, exp_up_bf16);
                    NCCK(cudaGetLastError());
                    if (T >= 128 && (Fx_ % 64) == 0) {
                        moe_down_slot_mxfp4_grouped_wmma_64x32_k64_kernel<<<dim3((unsigned) grid_for((int) L_, 64), (unsigned) bc, 1u), 256, 0, st>>>(
                            d.stage_dn_d[bank], nullptr, l.dn_stride, (int) Fx_, (int) L_,
                            d.stage_meta_d[bank], d.stage_meta_d[bank] + 4, w.moe_sorted_pairs + g_tot + base_p,
                            d.stage_meta_d[bank] + 9, w.router_wts, exp_up_bf16, w.buf_a);
                    } else {
                        moe_down_slot_mxfp4_grouped_wmma_kernel<<<dim3((unsigned) grid_for((int) L_, 64), (unsigned) bc, 1u), 128, 0, st>>>(
                            d.stage_dn_d[bank], nullptr, l.dn_stride, (int) Fx_, (int) L_,
                            d.stage_meta_d[bank], d.stage_meta_d[bank] + 4, w.moe_sorted_pairs + g_tot + base_p,
                            d.stage_meta_d[bank] + 9, w.router_wts, exp_up_bf16, w.buf_a);
                    }
#else
                    __half * exp_up_h = reinterpret_cast<__half *>(w.exp_up);
                    static const bool no_moe_k64 = (env_flag("MAYA_NC_NO_MOE_K64") == 1);
                    if (!no_moe_k64 && (L_ % 64) == 0 && (Fx_ % 64) == 0) {
                        moe_up_mxfp4_grouped_wmma_k64_kernel<<<dim3((unsigned) grid_for((int) Fx_, 64), (unsigned) bc, 1u), 256, 0, st>>>(
                            d.stage_up_d[bank], nullptr, l.up_stride, (int) L_, (int) Fx_, (int) k_,
                            d.stage_meta_d[bank], d.stage_meta_d[bank] + 4, w.moe_sorted_pairs + g_tot + base_p,
                            d.stage_meta_d[bank] + 9, w.x16, w.x16_scale, exp_up_h);
                        NCCK(cudaGetLastError());
                        moe_down_slot_mxfp4_grouped_wmma_k64_kernel<<<dim3((unsigned) grid_for((int) L_, 64), (unsigned) bc, 1u), 256, 0, st>>>(
                            d.stage_dn_d[bank], nullptr, l.dn_stride, (int) Fx_, (int) L_,
                            d.stage_meta_d[bank], d.stage_meta_d[bank] + 4, w.moe_sorted_pairs + g_tot + base_p,
                            d.stage_meta_d[bank] + 9, w.router_wts, exp_up_h, w.buf_a);
                    } else {
                        moe_up_mxfp4_grouped_wmma_kernel<<<dim3((unsigned) grid_for((int) Fx_, 64), (unsigned) bc, 1u), 256, 0, st>>>(
                            d.stage_up_d[bank], nullptr, l.up_stride, (int) L_, (int) Fx_, (int) k_,
                            d.stage_meta_d[bank], d.stage_meta_d[bank] + 4, w.moe_sorted_pairs + g_tot + base_p,
                            d.stage_meta_d[bank] + 9, w.x16, w.x16_scale, exp_up_h);
                        NCCK(cudaGetLastError());
                        moe_down_slot_mxfp4_grouped_wmma_kernel<<<dim3((unsigned) grid_for((int) L_, 64), (unsigned) bc, 1u), 256, 0, st>>>(
                            d.stage_dn_d[bank], nullptr, l.dn_stride, (int) Fx_, (int) L_,
                            d.stage_meta_d[bank], d.stage_meta_d[bank] + 4, w.moe_sorted_pairs + g_tot + base_p,
                            d.stage_meta_d[bank] + 9, w.router_wts, exp_up_h, w.buf_a);
                    }
#endif
                    NCCK(cudaGetLastError());
                    NCCK(cudaEventRecord(d.ev_stage_done[bank], st));
                    ++banks_used;
                }
                const int sync_n = std::min(banks_used, DevCtx::kStageBanks);
                for (int b = 0; b < sync_n; ++b) {
                    NCCK(cudaEventSynchronize(d.ev_stage_done[b]));
                }
                gpu_stage_us = (double) std::chrono::duration_cast<std::chrono::microseconds>(
                                   std::chrono::steady_clock::now() - tg0).count();
            };

            std::thread stage_th;
            std::exception_ptr stage_err;
            if (n_stage_u > 0 && n_cpu_u > 0) {
                stage_th = std::thread([&]() {
                    try { run_stage_feeder(); }
                    catch (...) { stage_err = std::current_exception(); }
                });
            }
#endif
            if (n_cpu_u > 0) {
                const uint8_t * const * up_arr[nc::kMaxNumaPools];
                const uint8_t * const * dn_arr[nc::kMaxNumaPools];
                for (int X = 0; X < nh; ++X) {
                    up_arr[X] = moe_c_up_ptrs_[X].data();
                    dn_arr[X] = moe_c_dn_ptrs_[X].data();
                }
                const auto tc0 = (T >= 128 && prefill_stage_ok_) ? std::chrono::steady_clock::now()
                                                                 : std::chrono::steady_clock::time_point{};
                nc::mxfp4_moe_cpu_batch(moe_cpu_pool_ptrs_.data(), nh, moe_cpu_scratch_,
                                        n_cpu_u, up_arr, dn_arr,
                                        moe_c_off_.data(), moe_c_toks_.data(), moe_c_wts_.data(),
                                        h_moe_lat_, h_moe_routed_, T, (int) L_, (int) Fx_);
                if (T >= 128 && prefill_stage_ok_ && c_tot >= 64) {
                    const double cpu_us = (double) std::chrono::duration_cast<std::chrono::microseconds>(
                                              std::chrono::steady_clock::now() - tc0).count();
                    const double obs = cpu_us / (double) c_tot;
                    est_cpu_us_per_pair_ = (est_cpu_us_per_pair_ > 0.0) ? (0.7 * est_cpu_us_per_pair_ + 0.3 * obs) : obs;
                }
            }
#if !defined(MAYA_USE_SYCL)
            if (n_stage_u > 0) {
                if (stage_th.joinable()) {
                    stage_th.join();
                    if (stage_err) { std::rethrow_exception(stage_err); }
                } else {
                    run_stage_feeder();
                }
                if (gpu_stage_us > 100.0) {
                    const double obs = gpu_stage_us / (double) n_stage_u;
                    est_gpu_us_per_exp_ = (est_gpu_us_per_exp_ > 0.0) ? (0.7 * est_gpu_us_per_exp_ + 0.3 * obs) : obs;
                }
            }
#endif
            if (n_gpu_u > 0 || n_stage_u > 0) {
                moe_down_reduce_kernel<<<dim3((unsigned) grid_for((int) L_, 256), (unsigned) T, 1), 256, 0, st>>>(
                    w.buf_a, w.routed, (int) L_, (int) k_);
                NCCK(cudaGetLastError());
            }
            if (n_cpu_u > 0) {
                if (n_gpu_u > 0 || n_stage_u > 0) {
                    NCCK(cudaMemcpyAsync(w.routed_norm, h_moe_routed_, (size_t) T * (size_t) L_ * sizeof(float),
                                         cudaMemcpyHostToDevice, st));
                    add_kernel<<<grid_for(T * (int) L_, 256), 256, 0, st>>>(w.routed, w.routed_norm, T * (int) L_);
                } else {
                    NCCK(cudaMemcpyAsync(w.routed, h_moe_routed_, (size_t) T * (size_t) L_ * sizeof(float),
                                         cudaMemcpyHostToDevice, st));
                }
                NCCK(cudaGetLastError());
            } else if (n_gpu_u == 0 && n_stage_u == 0) {
                NCCK(cudaMemsetAsync(w.routed, 0, (size_t) T * (size_t) L_ * sizeof(float), st));
            }

            // 6. Post-routed norm + latent_up + combine with shared expert output already in w.ffn_out
            launch_rmsnorm(w.routed, l.ffn_routed_norm, w.routed_norm, (int) L_, T, st);
            launch_gemm(w, l.ffn_latent_up, w.routed_norm, (int) L_, w.routed_out, (int) E_, T, false, st);
            add_kernel<<<grid_for(T * (int) E_, 256), 256, 0, st>>>(w.ffn_out, w.routed_out, T * (int) E_);
            NCCK(cudaGetLastError());
            return;
        }
#if defined(MAYA_USE_SYCL)
        if (l.has_host_stage) {
            DevCtx & d = devs_[(size_t) l.di];
            const int n_pairs = T * (int) k_;
            NCCK(cudaMemcpyAsync(d.h_rids_pin, w.router_ids, (size_t) n_pairs * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, st));
            NCCK(cudaEventRecord(d.ev_rids_ready, st));

            // Overlap dense latent_down and shared expert on compute queue while router_ids transfers
            // and host prepares/streams miss experts on copy_stream.
            launch_gemm(w, l.ffn_latent_down, w.shortcut, (int) E_, w.latent, (int) L_, T, false, st);
            launch_gemm(w, l.ffn_up_shexp, w.ffn_in, (int) E_, w.buf_a, (int) Fx_, T, false, st);
            launch_clamped_relu2(w.buf_a, T * (int) Fx_, st);
            launch_gemm(w, l.ffn_down_shexp, w.buf_a, (int) Fx_, w.ffn_out, (int) E_, T, false, st);
            shexp_done = true;

            NCCK(cudaEventSynchronize(d.ev_rids_ready));

            std::vector<uint8_t> seen(n_exp_, 0);
            std::vector<int32_t> vram_eids, miss_eids;
            vram_eids.reserve((size_t) std::min<int>(n_pairs, (int) n_exp_));
            miss_eids.reserve((size_t) std::min<int>(n_pairs, (int) n_exp_));
            for (int i = 0; i < n_pairs; ++i) {
                const int32_t eid = d.h_rids_pin[i];
                if (eid < 0 || (uint32_t) eid >= n_exp_) { continue; }
                if (hot_swap_ && l.n_vram_slots > 0 && T > 8) { ++l.exp_hits[(size_t) eid]; }
                if (seen[(size_t) eid]) { continue; }
                seen[(size_t) eid] = 1;
                if (l.exp_tier[(size_t) eid] == 0) { vram_eids.push_back(eid); }
                else { miss_eids.push_back(eid); }
            }

            struct PromoItem { int32_t eid; int32_t slot; };
            std::vector<PromoItem> promoted;
            if (hot_swap_ && l.n_vram_slots > 0 && T <= 8) {
                for (int32_t eid : vram_eids) { ++l.exp_hits[(size_t) eid]; }
                for (int32_t eid : miss_eids) { ++l.exp_hits[(size_t) eid]; }
                std::vector<int32_t> rem_miss;
                rem_miss.reserve(miss_eids.size());
                for (int32_t eid : miss_eids) {
                    int32_t victim_slot = -1;
                    const uint32_t hits = l.exp_hits[(size_t) eid];
                    uint32_t min_hits = hits;
                    for (uint32_t sl = 0; sl < l.n_vram_slots; ++sl) {
                        const int32_t veid = l.slot_eid[sl];
                        if (veid >= 0 && seen[(size_t) veid]) { continue; }
                        const uint32_t vh = (veid >= 0) ? l.exp_hits[(size_t) veid] : 0u;
                        if (vh < min_hits) {
                            min_hits = vh;
                            victim_slot = (int32_t) sl;
                        }
                    }
                    if (victim_slot >= 0) {
                        const int32_t old_eid = l.slot_eid[(size_t) victim_slot];
                        if (old_eid >= 0) {
                            l.exp_tier[(size_t) old_eid] = l.backing_tier[(size_t) old_eid];
                            l.eid_slot[(size_t) old_eid] = -1;
                            l.up_ptrs_h[(size_t) old_eid] = nullptr;
                            l.dn_ptrs_h[(size_t) old_eid] = nullptr;
                        }
                        uint8_t * dst_up = l.up_vram_d + (size_t) victim_slot * l.up_stride;
                        uint8_t * dst_dn = l.dn_vram_d + (size_t) victim_slot * l.dn_stride;
                        l.exp_tier[(size_t) eid] = 0;
                        l.slot_eid[(size_t) victim_slot] = eid;
                        l.eid_slot[(size_t) eid] = victim_slot;
                        l.up_ptrs_h[(size_t) eid] = dst_up;
                        l.dn_ptrs_h[(size_t) eid] = dst_dn;
                        vram_eids.push_back(eid);
                        promoted.push_back({eid, victim_slot});
                    } else {
                        rem_miss.push_back(eid);
                    }
                }
                miss_eids.swap(rem_miss);
            }

            static const int async_env = env_flag("MAYA_NC_SYCL_ASYNC");
            const bool single_wave = ((int) miss_eids.size() <= d.stage_bank_slots) && (T <= 8) && (n_pairs <= wave_pair_cap_);
            // Single-wave decode (T<=8) avoids cross-queue barrier overhead on st;
            // multi-wave prefill overlaps wave w+1 H2D DMA with wave w compute on copy_stream.
            const bool use_copy_st = (async_env == 1) || (async_env != 0 && !single_wave);
            const cudaStream_t copy_st = use_copy_st ? d.copy_stream : st;
            const size_t tbytes = (size_t) n_exp_ * sizeof(const uint8_t *);
            auto acquire_bank = [&]() -> int {
                const int bank = d.stage_cur_bank;
                d.stage_cur_bank ^= 1;
                if (d.stage_bank_busy[bank]) {
                    NCCK(cudaEventSynchronize(d.ev_comp_done[bank]));
                    d.stage_bank_busy[bank] = false;
                }
                return bank;
            };
            auto stage_promoted_on = [&](int bank) {
                for (size_t pi = 0; pi < promoted.size(); ++pi) {
                    const int32_t eid = promoted[pi].eid;
                    const int32_t vsl = promoted[pi].slot;
                    uint8_t * dst_up = l.up_vram_d + (size_t) vsl * l.up_stride;
                    uint8_t * dst_dn = l.dn_vram_d + (size_t) vsl * l.dn_stride;
                    NCCK(cudaMemcpyAsync(dst_up, l.backing_up_h[(size_t) eid], l.up_stride, cudaMemcpyHostToDevice, copy_st));
                    NCCK(cudaMemcpyAsync(dst_dn, l.backing_dn_h[(size_t) eid], l.dn_stride, cudaMemcpyHostToDevice, copy_st));
                }
                if (!promoted.empty()) {
                    std::memcpy(d.h_vram_up_tbl_pin[bank], l.up_ptrs_h.data(), tbytes);
                    std::memcpy(d.h_vram_dn_tbl_pin[bank], l.dn_ptrs_h.data(), tbytes);
                    NCCK(cudaMemcpyAsync(const_cast<const uint8_t **>(l.up_table_d), d.h_vram_up_tbl_pin[bank], tbytes,
                                         cudaMemcpyHostToDevice, copy_st));
                    NCCK(cudaMemcpyAsync(const_cast<const uint8_t **>(l.dn_table_d), d.h_vram_dn_tbl_pin[bank], tbytes,
                                         cudaMemcpyHostToDevice, copy_st));
                }
            };

            if (single_wave) {
                if (miss_eids.empty() && promoted.empty()) {
                    launch_moe_experts_core(l.ffn_up_exps, l.ffn_down_exps, l.up_table_d, l.dn_table_d,
                                            w, w.latent, w.router_ids, w.router_wts, w.routed, T, st);
                } else {
                    const int bank = acquire_bank();
                    stage_promoted_on(bank);
                    const uint8_t * const * use_up_tbl = l.up_table_d;
                    const uint8_t * const * use_dn_tbl = l.dn_table_d;
                    if (!miss_eids.empty()) {
                        uint8_t * d_up_base = d.dev_stage_up_d + (size_t) bank * (size_t) d.stage_bank_slots * d.dev_stage_up_stride;
                        uint8_t * d_dn_base = d.dev_stage_dn_d + (size_t) bank * (size_t) d.stage_bank_slots * d.dev_stage_dn_stride;
                        std::memcpy(d.h_up_tbl_pin[bank], l.up_ptrs_h.data(), tbytes);
                        std::memcpy(d.h_dn_tbl_pin[bank], l.dn_ptrs_h.data(), tbytes);
                        for (size_t si = 0; si < miss_eids.size(); ++si) {
                            const int32_t eid = miss_eids[si];
                            uint8_t * dst_up = d_up_base + si * d.dev_stage_up_stride;
                            uint8_t * dst_dn = d_dn_base + si * d.dev_stage_dn_stride;
                            NCCK(cudaMemcpyAsync(dst_up, l.backing_up_h[(size_t) eid], l.up_stride,
                                                 cudaMemcpyHostToDevice, copy_st));
                            NCCK(cudaMemcpyAsync(dst_dn, l.backing_dn_h[(size_t) eid], l.dn_stride,
                                                 cudaMemcpyHostToDevice, copy_st));
                            d.h_up_tbl_pin[bank][(size_t) eid] = dst_up;
                            d.h_dn_tbl_pin[bank][(size_t) eid] = dst_dn;
                        }
                        NCCK(cudaMemcpyAsync(const_cast<const uint8_t **>(d.d_wave_up_tbl[bank]), d.h_up_tbl_pin[bank], tbytes,
                                             cudaMemcpyHostToDevice, copy_st));
                        NCCK(cudaMemcpyAsync(const_cast<const uint8_t **>(d.d_wave_dn_tbl[bank]), d.h_dn_tbl_pin[bank], tbytes,
                                             cudaMemcpyHostToDevice, copy_st));
                        use_up_tbl = d.d_wave_up_tbl[bank];
                        use_dn_tbl = d.d_wave_dn_tbl[bank];
                    }
                    if (use_copy_st) {
                        NCCK(cudaEventRecord(d.ev_copy_done[bank], copy_st));
                        NCCK(cudaStreamWaitEvent(st, d.ev_copy_done[bank], 0));
                    }
                    launch_moe_experts_core(l.ffn_up_exps, l.ffn_down_exps, use_up_tbl, use_dn_tbl,
                                            w, w.latent, w.router_ids, w.router_wts, w.routed, T, st);
                    NCCK(cudaEventRecord(d.ev_comp_done[bank], st));
                    d.stage_bank_busy[bank] = true;
                }
                moe_done = true;
                moe_reduced = true;
            } else {
                if ((L_ % 256) == 0 && (Fx_ % 256) == 0 && n_exp_ <= 512) {
                    std::vector<std::vector<int32_t>> exp_pairs(n_exp_);
                    for (int i = 0; i < n_pairs; ++i) {
                        const int32_t eid = d.h_rids_pin[i];
                        if (eid >= 0 && (uint32_t) eid < n_exp_) { exp_pairs[(size_t) eid].push_back(i); }
                    }
                    std::sort(miss_eids.begin(), miss_eids.end());
                    static const int xmx_moe_env = env_flag("MAYA_NC_SYCL_MOE_XMX");
                    const bool use_xmx_moe = (xmx_moe_env != 0) && (T >= 128) && w.blas != nullptr && w.w16 != nullptr &&
                                             w.w16_cap >= (size_t) L_ * (size_t) Fx_;
#if !defined(_WIN32)
                    static const int t2_pread_env = env_flag("MAYA_NC_SYCL_T2_PREAD");
                    const bool use_t2_pread = (t2_pread_env != 0) && (l.up_df != nullptr) && l.up_df->is_open() &&
                                              (l.dn_df != nullptr) && l.dn_df->is_open();
#endif
                    bool promo_flushed = promoted.empty();
                    auto run_wave = [&](const int32_t * wave_eids, int w_u, bool stage_from_host) {
                        if (w_u <= 0) { return; }
                        const int bank = acquire_bank();
                        if (!promo_flushed) {
                            stage_promoted_on(bank);
                            promo_flushed = true;
                        }
                        const uint8_t * const * use_up_tbl = l.up_table_d;
                        const uint8_t * const * use_dn_tbl = l.dn_table_d;
                        uint8_t * d_up_base = d.dev_stage_up_d + (size_t) bank * (size_t) d.stage_bank_slots * d.dev_stage_up_stride;
                        uint8_t * d_dn_base = d.dev_stage_dn_d + (size_t) bank * (size_t) d.stage_bank_slots * d.dev_stage_dn_stride;
                        if (stage_from_host) {
#if !defined(_WIN32)
                            if (use_t2_pread && d.h_tier2_up[bank] && d.h_tier2_dn[bank]) {
                                std::vector<tiers::SsdCopyJob> t2_jobs;
                                t2_jobs.reserve((size_t) w_u * 2u);
                                for (int si = 0; si < w_u; ++si) {
                                    const int32_t eid = wave_eids[si];
                                    if (l.exp_tier[(size_t) eid] == 2) {
                                        t2_jobs.push_back({d.h_tier2_up[bank] + (size_t) si * d.dev_stage_up_stride,
                                                           l.backing_up_h[(size_t) eid], l.up_df,
                                                           l.up_file_off + (uint64_t) eid * l.up_stride, (size_t) l.up_stride});
                                        t2_jobs.push_back({d.h_tier2_dn[bank] + (size_t) si * d.dev_stage_dn_stride,
                                                           l.backing_dn_h[(size_t) eid], l.dn_df,
                                                           l.dn_file_off + (uint64_t) eid * l.dn_stride, (size_t) l.dn_stride});
                                    }
                                }
                                if (!t2_jobs.empty()) { tiers::run_ssd_jobs(t2_jobs, false); }
                            }
#endif
                            if (!use_xmx_moe) {
                                std::memcpy(d.h_up_tbl_pin[bank], l.up_ptrs_h.data(), tbytes);
                                std::memcpy(d.h_dn_tbl_pin[bank], l.dn_ptrs_h.data(), tbytes);
                            }
                            for (int si = 0; si < w_u; ++si) {
                                const int32_t eid = wave_eids[si];
                                uint8_t * dst_up = d_up_base + (size_t) si * d.dev_stage_up_stride;
                                uint8_t * dst_dn = d_dn_base + (size_t) si * d.dev_stage_dn_stride;
                                const uint8_t * src_up = l.backing_up_h[(size_t) eid];
                                const uint8_t * src_dn = l.backing_dn_h[(size_t) eid];
#if !defined(_WIN32)
                                if (use_t2_pread && d.h_tier2_up[bank] && d.h_tier2_dn[bank] && l.exp_tier[(size_t) eid] == 2) {
                                    src_up = d.h_tier2_up[bank] + (size_t) si * d.dev_stage_up_stride;
                                    src_dn = d.h_tier2_dn[bank] + (size_t) si * d.dev_stage_dn_stride;
                                }
#endif
                                NCCK(cudaMemcpyAsync(dst_up, src_up, l.up_stride, cudaMemcpyHostToDevice, copy_st));
                                NCCK(cudaMemcpyAsync(dst_dn, src_dn, l.dn_stride, cudaMemcpyHostToDevice, copy_st));
                                if (!use_xmx_moe) {
                                    d.h_up_tbl_pin[bank][(size_t) eid] = dst_up;
                                    d.h_dn_tbl_pin[bank][(size_t) eid] = dst_dn;
                                }
                            }
                            if (!use_xmx_moe) {
                                NCCK(cudaMemcpyAsync(const_cast<const uint8_t **>(d.d_wave_up_tbl[bank]), d.h_up_tbl_pin[bank], tbytes,
                                                     cudaMemcpyHostToDevice, copy_st));
                                NCCK(cudaMemcpyAsync(const_cast<const uint8_t **>(d.d_wave_dn_tbl[bank]), d.h_dn_tbl_pin[bank], tbytes,
                                                     cudaMemcpyHostToDevice, copy_st));
                                use_up_tbl = d.d_wave_up_tbl[bank];
                                use_dn_tbl = d.d_wave_dn_tbl[bank];
                            }
                        }
                        int n_wp = 0;
                        for (int u = 0; u < w_u; ++u) {
                            d.h_wave_uniq[bank][u] = wave_eids[u];
                            d.h_wave_off[bank][u] = n_wp;
                            const auto & pv = exp_pairs[(size_t) wave_eids[u]];
                            if (!pv.empty()) {
                                std::memcpy(d.h_wave_pairs[bank] + n_wp, pv.data(), pv.size() * sizeof(int32_t));
                                n_wp += (int) pv.size();
                            }
                        }
                        d.h_wave_off[bank][w_u] = n_wp;
                        d.h_wave_nuniq[bank][0] = (int32_t) w_u;
                        NCCK(cudaMemcpyAsync(d.d_wave_pairs[bank], d.h_wave_pairs[bank], (size_t) n_wp * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, copy_st));
                        if (!use_xmx_moe) {
                            NCCK(cudaMemcpyAsync(d.d_wave_uniq[bank], d.h_wave_uniq[bank], (size_t) w_u * sizeof(int32_t),
                                                 cudaMemcpyHostToDevice, copy_st));
                            NCCK(cudaMemcpyAsync(d.d_wave_off[bank], d.h_wave_off[bank], (size_t) (w_u + 1) * sizeof(int32_t),
                                                 cudaMemcpyHostToDevice, copy_st));
                            NCCK(cudaMemcpyAsync(d.d_wave_nuniq[bank], d.h_wave_nuniq[bank], sizeof(int32_t),
                                                 cudaMemcpyHostToDevice, copy_st));
                        }
                        if (use_copy_st) {
                            NCCK(cudaEventRecord(d.ev_copy_done[bank], copy_st));
                            NCCK(cudaStreamWaitEvent(st, d.ev_copy_done[bank], 0));
                        }

                        if (use_xmx_moe) {
                            cublasSetStream(w.blas, st);
                            const float w_scale = 64.0f;
                            const float alpha_w = 1.0f / w_scale;
                            const float beta0   = 0.0f;
                            const int up_blks = grid_for((int) (Fx_ * (L_ >> 5)), 8);
                            const int dn_blks = grid_for((int) (L_ * (Fx_ >> 5)), 8);
                            for (int u = 0; u < w_u; ++u) {
                                const int p0 = d.h_wave_off[bank][u];
                                const int m  = d.h_wave_off[bank][u + 1] - p0;
                                if (m <= 0) { continue; }
                                const int32_t eid = wave_eids[u];
                                const uint8_t * up_ptr = stage_from_host ? (d_up_base + (size_t) u * d.dev_stage_up_stride)
                                                                         : l.up_ptrs_h[(size_t) eid];
                                const uint8_t * dn_ptr = stage_from_host ? (d_dn_base + (size_t) u * d.dev_stage_dn_stride)
                                                                         : l.dn_ptrs_h[(size_t) eid];
                                if (!up_ptr || !dn_ptr) { continue; }
                                const int32_t * pairs_d = d.d_wave_pairs[bank] + p0;
                                prep_x_moe_up_f16_kernel<<<(unsigned) m, 256, 0, st>>>(
                                    w.latent, pairs_d, (int) k_, (int) L_, w.x16, w.x16_scale);
                                dequant_mxfp4_to_f16_kernel<<<(unsigned) up_blks, 256, 0, st>>>(
                                    up_ptr, w.w16, (int) Fx_, (int) L_, w_scale);
                                cublasGemmEx(w.blas, CUBLAS_OP_T, CUBLAS_OP_N, (int) Fx_, m, (int) L_, &alpha_w,
                                             w.w16, CUDA_R_16F, (int) L_, w.x16, CUDA_R_16F, (int) L_, &beta0,
                                             w.exp_up, CUDA_R_32F, (int) Fx_, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                                moe_up_scale_relu2_prep_f16_kernel<<<(unsigned) m, 256, 0, st>>>(
                                    w.exp_up, w.x16_scale, (int) Fx_, w.x16);
                                dequant_mxfp4_to_f16_kernel<<<(unsigned) dn_blks, 256, 0, st>>>(
                                    dn_ptr, w.w16, (int) L_, (int) Fx_, w_scale);
                                cublasGemmEx(w.blas, CUBLAS_OP_T, CUBLAS_OP_N, (int) L_, m, (int) Fx_, &alpha_w,
                                             w.w16, CUDA_R_16F, (int) Fx_, w.x16, CUDA_R_16F, (int) Fx_, &beta0,
                                             w.exp_up, CUDA_R_32F, (int) L_, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                                moe_down_scale_scatter_kernel<<<dim3((unsigned) grid_for((int) L_, 256), (unsigned) m, 1u), 256, 0, st>>>(
                                    w.exp_up, w.x16_scale, w.router_wts, pairs_d, (int) L_, w.buf_a);
                            }
                            w.x16_src = nullptr;
                        } else {
                            quant_x_q8_kernel<<<dim3((unsigned) (L_ >> 5), (unsigned) T, 1u), 32, 0, st>>>(
                                w.latent, (int) L_, w.xq, w.xd, (int) L_);
                            moe_up_mxfp4_grouped_dp4a_kernel<<<dim3((unsigned) grid_for((int) Fx_, 8), (unsigned) w_u, 1u), 256, 0, st>>>(
                                l.ffn_up_exps.d, use_up_tbl, l.ffn_up_exps.expert_stride, (int) L_, (int) Fx_, (int) k_,
                                d.d_wave_uniq[bank], d.d_wave_off[bank], d.d_wave_pairs[bank], d.d_wave_nuniq[bank],
                                w.xq, w.xd, w.exp_up, true);
                            quant_x_q8_kernel<<<dim3((unsigned) grid_for((int) (Fx_ >> 5), 8), (unsigned) n_wp, 1u), 256, 0, st>>>(
                                w.exp_up, (int) Fx_, w.xq, w.xd, (int) Fx_);
                            moe_down_slot_mxfp4_grouped_dp4a_kernel<<<dim3((unsigned) grid_for((int) L_, 8), (unsigned) w_u, 1u), 256, 0, st>>>(
                                l.ffn_down_exps.d, use_dn_tbl, l.ffn_down_exps.expert_stride, (int) Fx_, (int) L_,
                                d.d_wave_uniq[bank], d.d_wave_off[bank], d.d_wave_pairs[bank], d.d_wave_nuniq[bank],
                                w.router_wts, w.xq, w.xd, w.buf_a, true);
                        }
                        NCCK(cudaGetLastError());
                        NCCK(cudaEventRecord(d.ev_comp_done[bank], st));
                        d.stage_bank_busy[bank] = true;
                    };
                    auto run_batched = [&](const std::vector<int32_t> & eids, int max_u, bool stage_from_host) {
                        size_t off = 0;
                        while (off < eids.size()) {
                            int cnt = 0;
                            int wp = 0;
                            while (off + (size_t) cnt < eids.size() && cnt < max_u) {
                                const int psz = (int) exp_pairs[(size_t) eids[off + (size_t) cnt]].size();
                                if (cnt > 0 && !use_xmx_moe && wp + psz > wave_pair_cap_) { break; }
                                wp += psz;
                                ++cnt;
                            }
                            run_wave(eids.data() + off, cnt, stage_from_host);
                            off += (size_t) cnt;
                        }
                    };
                    run_batched(vram_eids, (int) std::max<size_t>(1u, vram_eids.size()), false);
                    run_batched(miss_eids, d.stage_bank_slots, true);
                } else {
                    for (int b = 0; b < 2; ++b) {
                        if (d.stage_bank_busy[b]) {
                            NCCK(cudaEventSynchronize(d.ev_comp_done[b]));
                            d.stage_bank_busy[b] = false;
                        }
                    }
                    if (!promoted.empty()) {
                        stage_promoted_on(0);
                        NCCK(cudaEventRecord(d.ev_copy_done[0], d.copy_stream));
                        NCCK(cudaStreamWaitEvent(st, d.ev_copy_done[0], 0));
                        NCCK(cudaStreamSynchronize(st));
                    }
                    for (int t = 0; t < T; ++t) {
                        int slot = 0;
                        bool t_dirty = false;
                        std::memcpy(d.h_up_tbl_pin[0], l.up_ptrs_h.data(), tbytes);
                        std::memcpy(d.h_dn_tbl_pin[0], l.dn_ptrs_h.data(), tbytes);
                        for (int j = 0; j < (int) k_; ++j) {
                            const int32_t eid = d.h_rids_pin[(size_t) t * k_ + (size_t) j];
                            if (eid < 0 || (uint32_t) eid >= n_exp_ || l.exp_tier[(size_t) eid] == 0) { continue; }
                            bool dup = false;
                            for (int jj = 0; jj < j; ++jj) {
                                if (d.h_rids_pin[(size_t) t * k_ + (size_t) jj] == eid) { dup = true; break; }
                            }
                            if (dup) { continue; }
                            uint8_t * dst_up = d.dev_stage_up_d + (size_t) slot * d.dev_stage_up_stride;
                            uint8_t * dst_dn = d.dev_stage_dn_d + (size_t) slot * d.dev_stage_dn_stride;
                            NCCK(cudaMemcpyAsync(dst_up, l.backing_up_h[(size_t) eid], l.up_stride, cudaMemcpyHostToDevice, st));
                            NCCK(cudaMemcpyAsync(dst_dn, l.backing_dn_h[(size_t) eid], l.dn_stride, cudaMemcpyHostToDevice, st));
                            d.h_up_tbl_pin[0][(size_t) eid] = dst_up;
                            d.h_dn_tbl_pin[0][(size_t) eid] = dst_dn;
                            ++slot;
                            t_dirty = true;
                        }
                        const uint8_t * const * use_up_tbl = l.up_table_d;
                        const uint8_t * const * use_dn_tbl = l.dn_table_d;
                        if (t_dirty) {
                            NCCK(cudaMemcpyAsync(const_cast<const uint8_t **>(d.d_wave_up_tbl[0]), d.h_up_tbl_pin[0], tbytes,
                                                 cudaMemcpyHostToDevice, st));
                            NCCK(cudaMemcpyAsync(const_cast<const uint8_t **>(d.d_wave_dn_tbl[0]), d.h_dn_tbl_pin[0], tbytes,
                                                 cudaMemcpyHostToDevice, st));
                            use_up_tbl = d.d_wave_up_tbl[0];
                            use_dn_tbl = d.d_wave_dn_tbl[0];
                        }
                        const dim3 up_grid((unsigned) grid_for((int) Fx_, 8), k_, 1u);
                        if ((L_ % 256) == 0) {
                            quant_x_q8_kernel<<<dim3((unsigned) (L_ >> 5), 1u, 1u), 32, 0, st>>>(
                                w.latent + (size_t) t * L_, (int) L_, w.xq, w.xd, (int) L_);
                            moe_up_mxfp4_dp4a_kernel<<<up_grid, 256, 0, st>>>(
                                l.ffn_up_exps.d, use_up_tbl, l.ffn_up_exps.expert_stride,
                                (int) L_, (int) Fx_, w.router_ids + (size_t) t * k_, (int) k_,
                                w.xq, w.xd, w.exp_up + (size_t) t * k_ * Fx_);
                        } else {
                            moe_up_mxfp4_kernel<<<up_grid, 256, (size_t) L_ * sizeof(float), st>>>(
                                l.ffn_up_exps.d, use_up_tbl, l.ffn_up_exps.expert_stride,
                                (int) L_, (int) Fx_, w.router_ids + (size_t) t * k_, (int) k_,
                                w.latent + (size_t) t * L_, w.exp_up + (size_t) t * k_ * Fx_);
                        }
                        if ((Fx_ % 256) == 0) {
                            quant_x_q8_kernel<<<dim3((unsigned) (Fx_ >> 5), k_, 1u), 32, 0, st>>>(
                                w.exp_up + (size_t) t * k_ * Fx_, (int) Fx_, w.xq, w.xd, (int) Fx_);
                            const dim3 dn_grid((unsigned) grid_for((int) L_, 8), k_, 1u);
                            moe_down_slot_mxfp4_dp4a_kernel<<<dn_grid, 256, 0, st>>>(
                                l.ffn_down_exps.d, use_dn_tbl, l.ffn_down_exps.expert_stride,
                                (int) Fx_, (int) L_, w.router_ids + (size_t) t * k_,
                                w.router_wts + (size_t) t * k_, (int) k_,
                                w.xq, w.xd, w.buf_a + (size_t) t * k_ * L_);
                        } else {
                            const dim3 dn_grid((unsigned) grid_for((int) L_, 4), k_, 1u);
                            moe_down_slot_mxfp4_kernel<<<dn_grid, 128, 0, st>>>(
                                l.ffn_down_exps.d, use_dn_tbl, l.ffn_down_exps.expert_stride,
                                (int) Fx_, (int) L_, w.router_ids + (size_t) t * k_,
                                w.router_wts + (size_t) t * k_, (int) k_,
                                w.exp_up + (size_t) t * k_ * Fx_, w.buf_a + (size_t) t * k_ * L_);
                        }
                        NCCK(cudaGetLastError());
                        NCCK(cudaStreamSynchronize(st));
                    }
                }
                moe_done = true;
            }
        } else
#elif defined(MAYA_USE_HIP)
        if (devs_[(size_t) l.di].sdma_slots > 0 && l.up_table_d != nullptr && !mixed_helper_) {
            DevCtx & d = devs_[(size_t) l.di];
            const int n_pairs = T * (int) k_;
            const size_t tbytes = (size_t) n_exp_ * sizeof(const uint8_t *);

            // 1. Kick off async D2H of router_ids on copy_stream while shared expert + latent_down run on compute stream.
            NCCK(cudaEventRecord(d.ev_rids_ready, st));
            NCCK(cudaStreamWaitEvent(d.copy_stream, d.ev_rids_ready, 0));
            NCCK(cudaMemcpyAsync(d.sdma_rids_h, w.router_ids, (size_t) n_pairs * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, d.copy_stream));
            NCCK(cudaEventRecord(d.ev_rids_done, d.copy_stream));

            const bool reuse_lat = (l.ffn_gate_inp.type == l.ffn_latent_down.type);
            launch_gemm(w, l.ffn_latent_down, w.shortcut, (int) E_, w.latent, (int) L_, T, reuse_lat, st);
            launch_gemm(w, l.ffn_up_shexp, w.ffn_in, (int) E_, w.buf_a, (int) Fx_, T, false, st);
            launch_clamped_relu2(w.buf_a, T * (int) Fx_, st);
            launch_gemm(w, l.ffn_down_shexp, w.buf_a, (int) Fx_, w.ffn_out, (int) E_, T, false, st);
            shexp_done = true;

            NCCK(cudaEventSynchronize(d.ev_rids_done));
            std::vector<uint8_t> seen(n_exp_, 0);
            std::vector<int32_t> vram_eids, miss_eids;
            vram_eids.reserve((size_t) std::min<int>(n_pairs, (int) n_exp_));
            miss_eids.reserve((size_t) std::min<int>(n_pairs, (int) n_exp_));
            for (int i = 0; i < n_pairs; ++i) {
                const int32_t eid = d.sdma_rids_h[(size_t) i];
                if (eid < 0 || (uint32_t) eid >= n_exp_ || seen[(size_t) eid]) { continue; }
                seen[(size_t) eid] = 1;
                if (l.exp_tier[(size_t) eid] == 0u) { vram_eids.push_back(eid); }
                else { miss_eids.push_back(eid); }
            }

            auto stage_wave = [&](size_t w_off, size_t w_cnt, int b) {
                if (d.sdma_buf_used[b]) {
                    NCCK(cudaEventSynchronize(d.ev_copy_done[b]));
                    NCCK(cudaStreamWaitEvent(d.copy_stream, d.ev_comp_done[b], 0));
                }
                std::memcpy(d.sdma_up_tbl_h[b], l.up_ptrs_h.data(), tbytes);
                std::memcpy(d.sdma_dn_tbl_h[b], l.dn_ptrs_h.data(), tbytes);
                const uint8_t * src_ups[64];
                const uint8_t * src_dns[64];
                std::vector<tiers::SsdCopyJob> ssd_jobs;
                for (size_t si = 0; si < w_cnt; ++si) {
                    const int32_t eid = miss_eids[w_off + si];
                    if (l.exp_tier[(size_t) eid] == 1u && l.ram_slot_of[(size_t) eid] >= 0) {
                        const size_t rslot = (size_t) l.ram_slot_of[(size_t) eid];
                        src_ups[si] = l.up_ram_h + rslot * l.up_stride;
                        src_dns[si] = l.dn_ram_h + rslot * l.dn_stride;
                    } else {
                        const size_t rpos = (size_t) b * (size_t) d.sdma_slots + si;
                        uint8_t * dst_h_up = d.ssd_ring_up_h + rpos * d.ssd_ring_up_stride;
                        uint8_t * dst_h_dn = d.ssd_ring_dn_h + rpos * d.ssd_ring_dn_stride;
                        ssd_jobs.push_back({dst_h_up, l.h_up_src + (size_t) eid * l.up_stride,
                                            l.up_df, l.up_file_off + (uint64_t) eid * l.up_stride, (size_t) l.up_stride});
                        ssd_jobs.push_back({dst_h_dn, l.h_dn_src + (size_t) eid * l.dn_stride,
                                            l.dn_df, l.dn_file_off + (uint64_t) eid * l.dn_stride, (size_t) l.dn_stride});
                        src_ups[si] = dst_h_up;
                        src_dns[si] = dst_h_dn;
                    }
                }
                if (!ssd_jobs.empty()) {
                    tiers::run_ssd_jobs(ssd_jobs, direct_io_ok_);
                }
                for (size_t si = 0; si < w_cnt; ++si) {
                    const int32_t eid = miss_eids[w_off + si];
                    uint8_t * dst_up = d.sdma_up_d[b] + si * d.sdma_up_stride;
                    uint8_t * dst_dn = d.sdma_dn_d[b] + si * d.sdma_dn_stride;
                    NCCK(cudaMemcpyAsync(dst_up, src_ups[si], l.up_stride, cudaMemcpyHostToDevice, d.copy_stream));
                    NCCK(cudaMemcpyAsync(dst_dn, src_dns[si], l.dn_stride, cudaMemcpyHostToDevice, d.copy_stream));
                    d.sdma_up_tbl_h[b][(size_t) eid] = dst_up;
                    d.sdma_dn_tbl_h[b][(size_t) eid] = dst_dn;
                }
                NCCK(cudaMemcpyAsync(const_cast<const uint8_t **>(d.sdma_up_tbl_d[b]), d.sdma_up_tbl_h[b],
                                     tbytes, cudaMemcpyHostToDevice, d.copy_stream));
                NCCK(cudaMemcpyAsync(const_cast<const uint8_t **>(d.sdma_dn_tbl_d[b]), d.sdma_dn_tbl_h[b],
                                     tbytes, cudaMemcpyHostToDevice, d.copy_stream));
                NCCK(cudaEventRecord(d.ev_copy_done[b], d.copy_stream));
                d.sdma_buf_used[b] = true;
            };

            if (miss_eids.empty()) {
                launch_moe_experts_core(l.ffn_up_exps, l.ffn_down_exps, l.up_table_d, l.dn_table_d,
                                        w, w.latent, w.router_ids, w.router_wts, w.routed, T, st);
                moe_done = true;
                moe_reduced = true;
            } else if (miss_eids.size() <= (size_t) d.sdma_slots) {
                const int b = d.sdma_buf_cur;
                d.sdma_buf_cur ^= 1;
                stage_wave(0, miss_eids.size(), b);
                NCCK(cudaStreamWaitEvent(st, d.ev_copy_done[b], 0));
                launch_moe_experts_core(l.ffn_up_exps, l.ffn_down_exps, d.sdma_up_tbl_d[b], d.sdma_dn_tbl_d[b],
                                        w, w.latent, w.router_ids, w.router_wts, w.routed, T, st);
                NCCK(cudaEventRecord(d.ev_comp_done[b], st));
                moe_done = true;
                moe_reduced = true;
            } else if ((L_ % 256) == 0 && (Fx_ % 256) == 0 && n_exp_ <= 512) {
                // Flat zero-malloc CSR of token-expert pairs
                int32_t exp_cnt[512];
                int32_t exp_off[513];
                int32_t exp_cur[512];
                std::memset(exp_cnt, 0, (size_t) n_exp_ * sizeof(int32_t));
                for (int i = 0; i < n_pairs; ++i) {
                    const int32_t eid = d.sdma_rids_h[(size_t) i];
                    if (eid >= 0 && (uint32_t) eid < n_exp_) { ++exp_cnt[(size_t) eid]; }
                }
                int32_t tot_p = 0;
                for (uint32_t e = 0; e < n_exp_; ++e) {
                    exp_off[e] = tot_p;
                    exp_cur[e] = tot_p;
                    tot_p += exp_cnt[e];
                }
                exp_off[n_exp_] = tot_p;
                sdma_csr_pairs_.resize((size_t) tot_p);
                for (int i = 0; i < n_pairs; ++i) {
                    const int32_t eid = d.sdma_rids_h[(size_t) i];
                    if (eid >= 0 && (uint32_t) eid < n_exp_) {
                        sdma_csr_pairs_[(size_t) exp_cur[(size_t) eid]++] = i;
                    }
                }
                // Quantize w.latent ONCE per MoE layer into dedicated w.lat_xq/w.lat_xd (reused by all waves)
                quant_x_q8_kernel<<<dim3((unsigned) grid_for((int) (L_ >> 5), 8), (unsigned) T, 1u), 256, 0, st>>>(
                    w.latent, (int) L_, w.lat_xq, w.lat_xd, (int) L_);
                NCCK(cudaGetLastError());

                auto exec_wave = [&](const int32_t * eids, int w_u, const uint8_t * const * up_tbl_d,
                                     const uint8_t * const * dn_tbl_d, int hslot, int comp_buf) {
                    if (w_u <= 0) { return; }
                    if (hslot == 2) {
                        if (d.sdma_vram_meta_used) { NCCK(cudaEventSynchronize(d.ev_vram_meta_done)); }
                    } else if (d.sdma_wave_meta_used[hslot]) {
                        NCCK(cudaEventSynchronize(d.ev_comp_done[hslot]));
                    }
                    int32_t * hu = d.sdma_wave_uniq_h[hslot];
                    int32_t * ho = d.sdma_wave_off_h[hslot];
                    int32_t * hp_arr = d.sdma_wave_pairs_h[hslot];
                    int32_t n_wp = 0;
                    for (int u = 0; u < w_u; ++u) {
                        const int32_t eid = eids[u];
                        hu[u] = eid;
                        ho[u] = n_wp;
                        const int32_t p0 = exp_off[(size_t) eid];
                        const int32_t p1 = exp_off[(size_t) eid + 1u];
                        const int32_t pc = p1 - p0;
                        if (pc > 0) {
                            std::memcpy(hp_arr + n_wp, sdma_csr_pairs_.data() + p0, (size_t) pc * sizeof(int32_t));
                            n_wp += pc;
                        }
                    }
                    ho[w_u] = n_wp;
                    d.sdma_wave_n_uniq_h[hslot][0] = (int32_t) w_u;

                    NCCK(cudaMemcpyAsync(w.moe_uniq_eids, hu, (size_t) w_u * sizeof(int32_t), cudaMemcpyHostToDevice, st));
                    NCCK(cudaMemcpyAsync(w.moe_exp_off, ho, (size_t) (w_u + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, st));
                    NCCK(cudaMemcpyAsync(w.moe_sorted_pairs, hp_arr, (size_t) n_wp * sizeof(int32_t), cudaMemcpyHostToDevice, st));
                    NCCK(cudaMemcpyAsync(w.moe_n_uniq, d.sdma_wave_n_uniq_h[hslot], sizeof(int32_t), cudaMemcpyHostToDevice, st));
                    if (hslot == 2) {
                        NCCK(cudaEventRecord(d.ev_vram_meta_done, st));
                        d.sdma_vram_meta_used = true;
                    }
                    moe_up_mxfp4_grouped_dp4a_kernel<<<dim3((unsigned) grid_for((int) Fx_, 16), (unsigned) w_u, 1u), 256, 0, st>>>(
                        l.ffn_up_exps.d, up_tbl_d, l.ffn_up_exps.expert_stride, (int) L_, (int) Fx_, (int) k_,
                        w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, w.lat_xq, w.lat_xd, w.exp_up);
                    quant_x_q8_indexed_kernel<<<dim3((unsigned) grid_for((int) (Fx_ >> 5), 8), (unsigned) n_wp, 1u), 256, 0, st>>>(
                        w.exp_up, (int) Fx_, w.moe_sorted_pairs, n_wp, w.xq, w.xd, (int) Fx_);
                    moe_down_slot_mxfp4_grouped_dp4a_kernel<<<dim3((unsigned) grid_for((int) L_, 16), (unsigned) w_u, 1u), 256, 0, st>>>(
                        l.ffn_down_exps.d, dn_tbl_d, l.ffn_down_exps.expert_stride, (int) Fx_, (int) L_,
                        w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, w.router_wts,
                        w.xq, w.xd, w.buf_a);
                    NCCK(cudaGetLastError());
                    if (comp_buf >= 0) {
                        NCCK(cudaEventRecord(d.ev_comp_done[comp_buf], st));
                        d.sdma_wave_meta_used[comp_buf] = true;
                    }
                };

                const size_t stride_w = (size_t) d.sdma_slots;
                const size_t n_waves = (miss_eids.size() + stride_w - 1u) / stride_w;
                const int b0 = d.sdma_buf_cur;
                stage_wave(0, std::min<size_t>(stride_w, miss_eids.size()), b0);
                if (!vram_eids.empty()) {
                    exec_wave(vram_eids.data(), (int) vram_eids.size(), l.up_table_d, l.dn_table_d, 2, -1);
                }
                for (size_t wi = 0; wi < n_waves; ++wi) {
                    const int bw = (b0 + (int) wi) & 1;
                    const size_t off_w = wi * stride_w;
                    const size_t cnt_w = std::min<size_t>(stride_w, miss_eids.size() - off_w);
                    if (wi + 1u < n_waves) {
                        const int bn = bw ^ 1;
                        const size_t off_n = (wi + 1u) * stride_w;
                        const size_t cnt_n = std::min<size_t>(stride_w, miss_eids.size() - off_n);
                        stage_wave(off_n, cnt_n, bn);
                    }
                    NCCK(cudaStreamWaitEvent(st, d.ev_copy_done[bw], 0));
                    exec_wave(miss_eids.data() + off_w, (int) cnt_w, d.sdma_up_tbl_d[bw], d.sdma_dn_tbl_d[bw], bw, bw);
                }
                d.sdma_buf_cur = (b0 + (int) n_waves) & 1;
                moe_done = true;
            } else {
                stage_ssd_experts_if_needed(l, w, T, st);
                launch_moe_experts_core(l.ffn_up_exps, l.ffn_down_exps, l.up_table_d, l.dn_table_d,
                                        w, w.latent, w.router_ids, w.router_wts, w.routed, T, st);
                moe_done = true;
                moe_reduced = true;
            }
        } else
#endif
        {
            stage_ssd_experts_if_needed(l, w, T, st);
        }
        if (!moe_done) {
            if (!fused_rl) {
                const bool reuse_sc = (T > 8 && l.ffn_gate_inp.type == l.ffn_latent_down.type &&
                                       (l.ffn_gate_inp.type == T_BF16 || l.ffn_gate_inp.type == T_Q8_0));
                launch_gemm(w, l.ffn_latent_down, w.shortcut, (int) E_, w.latent, (int) L_, T, reuse_sc, st);
            }
            launch_moe_experts_core(l.ffn_up_exps, l.ffn_down_exps, l.up_table_d, l.dn_table_d,
                                    w, w.latent, w.router_ids, w.router_wts, w.routed, T, st);
        } else if (!moe_reduced) {
            moe_down_reduce_kernel<<<dim3((unsigned) grid_for((int) L_, 256), (unsigned) T, 1), 256, 0, st>>>(
                w.buf_a, w.routed, (int) L_, (int) k_);
            NCCK(cudaGetLastError());
        }
        launch_rmsnorm(w.routed, l.ffn_routed_norm, w.routed_norm, (int) L_, T, st);
        launch_gemm(w, l.ffn_latent_up, w.routed_norm, (int) L_, w.routed_out, (int) E_, T, false, st);
        if (!shexp_done) {
            launch_gemm(w, l.ffn_up_shexp, w.ffn_in, (int) E_, w.buf_a, (int) Fx_, T, false, st);
            launch_clamped_relu2(w.buf_a, T * (int) Fx_, st);
            launch_gemm(w, l.ffn_down_shexp, w.buf_a, (int) Fx_, w.ffn_out, (int) E_, T, false, st);
        }
        add_kernel<<<grid_for(T * (int) E_, 256), 256, 0, st>>>(w.ffn_out, w.routed_out, T * (int) E_);
        NCCK(cudaGetLastError());
    }

    void run_sparse_attn_core(SeqGpu::KvSt & kv, Workspace & w, int H_loc, int64_t pos0, int T,
                              bool use_sel, bool use_d_pos0, cudaStream_t st) {
        const int       mode     = kv_mode_;
        const int64_t * d_p      = use_d_pos0 ? w.d_pos0 : nullptr;
        const int       qdim_loc = H_loc * (int) D_;
        const int       adim_loc = H_loc * (int) Vd_;
        const int       iqdim    = (int) (Ih_ * Id_);
        const bool      fast_idx = (Id_ == 128u) && (Ih_ <= 8u);
        const bool      fast_mqa = (D_ == 256u) && (Vd_ == 256u);

        for (int t0 = 0; t0 < T; ) {
            bool do_sel = false;
            int  tb     = 0;
            if (use_d_pos0) {
                do_sel = use_sel;
                const int fast_idx_cap =
                    std::min(w.idx_batch_cap,
                             std::max(1, (int) (36864u / (((size_t) Ih_ * 128u + (size_t) Ih_) * sizeof(float)))));
                tb     = std::min(T - t0, do_sel ? fast_idx_cap : kVerifyWindow);
            } else {
                const int64_t n_vis0 = pos0 + t0 + 1;
                do_sel               = (n_vis0 > (int64_t) topk_);
                const int mqa_cap    = fast_mqa ? w.mqa_batch_cap : kVerifyWindow;
#if !defined(MAYA_USE_SYCL) && (!defined(MAYA_USE_HIP) || (defined(MAYA_HAS_WMMA) && MAYA_HAS_WMMA))
                const bool wmma_idx_ok = w.has_wmma && fast_idx && Ih_ == 4u && mode == 1;
#else
                const bool wmma_idx_ok = false;
#endif
                const int fast_idx_cap =
                    std::min(w.idx_batch_cap,
                             std::max(1, (int) (36864u / (((size_t) Ih_ * 128u + (size_t) Ih_) * sizeof(float)))));
                const int idx_cap    = wmma_idx_ok ? w.idx_batch_cap : std::min(fast_idx_cap, 16);
                int max_tb           = std::min(T - t0, do_sel ? idx_cap : mqa_cap);
                if (!do_sel && pos0 + t0 + max_tb > (int64_t) topk_) {
                    max_tb = (int) ((int64_t) topk_ - (pos0 + t0));
                }
                tb = std::max(1, max_tb);
            }
            if (do_sel) {
                if (fast_idx) {
#if !defined(MAYA_USE_SYCL) && (!defined(MAYA_USE_HIP) || (defined(MAYA_HAS_WMMA) && MAYA_HAS_WMMA))
                    if (w.has_wmma && !use_d_pos0 && tb >= 16 && Ih_ == 4u && mode == 1) {
                        const int n_vis_mx = (int) (pos0 + t0 + tb);
                        indexer_scores_wmma_128_f16_kernel<<<dim3((unsigned) grid_for(n_vis_mx, 64),
                                                                  (unsigned) grid_for(tb, 16), 1u), 256, 0, st>>>(
                            w.idx_q + (size_t) t0 * (size_t) iqdim, w.idx_w + (size_t) t0 * (size_t) Ih_,
                            kv.idx_k, w.scores_idx, w.idx_score_stride, tb, (int) (pos0 + t0 + 1));
                        NCCK(cudaGetLastError());
                    } else
#endif
                    {
                        const size_t sh_bytes = ((size_t) tb * (size_t) Ih_ * 128u + (size_t) tb * (size_t) Ih_) *
                                                sizeof(float);
                        const int idx_blocks = use_d_pos0 ? 128 : std::min(128, grid_for((int) (pos0 + t0 + tb), 8));
                        indexer_scores_fast_128_kernel<<<idx_blocks, 256, sh_bytes, st>>>(
                            w.idx_q + (size_t) t0 * (size_t) iqdim, w.idx_w + (size_t) t0 * (size_t) Ih_,
                            kv.idx_k, w.scores_idx, w.idx_score_stride, tb, (int) (pos0 + t0 + 1), t0, (int) Ih_,
                            mode, d_p);
                        NCCK(cudaGetLastError());
                    }
                    indexer_topk_batched_kernel<<<dim3(1u, (unsigned) tb, 1u), 512, 0, st>>>(
                        w.scores_idx, w.idx_score_stride, (int) (pos0 + t0 + 1), t0, (int) topk_, w.sel, d_p);
                    NCCK(cudaGetLastError());
                } else {
                    for (int tt = 0; tt < tb; ++tt) {
                        const int     t          = t0 + tt;
                        const int64_t n_vis      = pos0 + t + 1;
                        const int     idx_blocks = use_d_pos0 ? 128 : std::min(128, grid_for((int) n_vis, 256));
                        float *       sc_t       = w.scores_idx + (size_t) tt * (size_t) w.idx_score_stride;
                        int32_t *     sel_t      = w.sel + (size_t) tt * (size_t) topk_;
                        indexer_scores_kernel<<<idx_blocks, 256, 0, st>>>(
                            w.idx_q + (size_t) t * (size_t) iqdim, w.idx_w + (size_t) t * (size_t) Ih_,
                            kv.idx_k, sc_t, (int) n_vis, (int) Ih_, (int) Id_, mode, d_p, t);
                        NCCK(cudaGetLastError());
                        indexer_topk_kernel<<<1, 256, 0, st>>>(sc_t, (int) n_vis, (int) topk_, sel_t, d_p, t);
                        NCCK(cudaGetLastError());
                    }
                }
            }
            const int32_t * sel_d = do_sel ? w.sel : nullptr;
            if (fast_mqa) {
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
                static const bool no_mqa_wmma = (env_flag("MAYA_NC_NO_MQA_WMMA") == 1);
                if (!no_mqa_wmma && w.has_wmma && !do_sel && !use_d_pos0 && tb >= 16 && mode == 1) {
                    const int n_q_tot = tb * H_loc;
                    mqa_flash_prefill_256_wmma_kernel<<<grid_for(n_q_tot, 32), 256, 0, st>>>(
                        w.qkv + (size_t) t0 * (size_t) qdim_loc, kv.k, kv.v,
                        w.attn_out + (size_t) t0 * (size_t) adim_loc, H_loc, tb, attn_scale_,
                        (int) (pos0 + t0 + 1));
                    NCCK(cudaGetLastError());
                } else
#endif
                if (tb >= 16) {
                    const int h_tiles = (H_loc + 3) / 4;
                    mqa_splitk_256_kernel<true><<<dim3(1u, (unsigned) tb, (unsigned) h_tiles), 128, 0, st>>>(
                        w.qkv + (size_t) t0 * (size_t) qdim_loc, kv.k, kv.v, sel_d,
                        w.attn_out + (size_t) t0 * (size_t) adim_loc, nullptr,
                        H_loc, (int) topk_, attn_scale_, mode, (int) (pos0 + t0 + 1), t0, d_p);
                    NCCK(cudaGetLastError());
                } else {
                    const int h_tiles = (H_loc + 3) / 4;
                    mqa_splitk_256_kernel<false><<<dim3((unsigned) kMqaSplits, (unsigned) tb, (unsigned) h_tiles), 128, 0, st>>>(
                        w.qkv + (size_t) t0 * (size_t) qdim_loc, kv.k, kv.v, sel_d, w.mqa_part_o, w.mqa_part_ml,
                        H_loc, (int) topk_, attn_scale_, mode, (int) (pos0 + t0 + 1), t0, d_p);
                    NCCK(cudaGetLastError());
                    mqa_merge_256_kernel<<<dim3((unsigned) H_loc, (unsigned) tb, 1u), 256, 0, st>>>(
                        w.mqa_part_o, w.mqa_part_ml, w.attn_out + (size_t) t0 * (size_t) adim_loc, H_loc);
                    NCCK(cudaGetLastError());
                }
            } else {
                for (int tt = 0; tt < tb; ++tt) {
                    const int       t          = t0 + tt;
                    const int64_t   n_vis      = pos0 + t + 1;
                    const int       n_sel      = (int) std::min<int64_t>((int64_t) topk_, n_vis);
                    const int32_t * sel_t      = do_sel ? (w.sel + (size_t) tt * (size_t) topk_) : nullptr;
                    const int       n_sel_grid = do_sel ? (int) topk_ : (use_d_pos0 ? (int) topk_ : n_sel);
                    const int       n_sel_arg  = do_sel ? (int) topk_ : n_sel;
                    attn_scores_kernel<<<grid_for(H_loc * n_sel_grid, 256), 256, 0, st>>>(
                        w.qkv + (size_t) t * (size_t) qdim_loc, kv.k, sel_t, n_sel_arg, w.scores_attn, H_loc,
                        (int) D_, attn_scale_, mode, d_p, t, (int) topk_);
                    NCCK(cudaGetLastError());
                    const size_t sm = ((size_t) topk_ + 32) * sizeof(float);
                    attn_reduce_kernel<<<H_loc, 256, sm, st>>>(
                        w.scores_attn, kv.v, sel_t, w.attn_out + (size_t) t * (size_t) adim_loc, n_sel_arg, H_loc,
                        (int) Vd_, mode, d_p, t, (int) topk_);
                    NCCK(cudaGetLastError());
                }
            }
            t0 += tb;
        }
    }

    void run_sparse_kv(LayerGpu & l, SeqGpu::KvSt & kv, Workspace & w, int64_t pos0, int T, cudaStream_t st = 0,
                       bool use_sel = false, bool use_d_pos0 = false) {
        const int qdim = (int) (H_ * D_);
        const int adim = (int) (H_ * Vd_);
        const int iqdim = (int) (Ih_ * Id_);
        bool fused_sp = false;
        if (T <= 8 && l.wq.type == T_BF16 && l.wk.type == T_BF16 && l.wv.type == T_BF16 &&
            l.idx_k.type == T_BF16 && l.idx_proj.type == T_BF16) {
            Bf16Proj6 p{};
            p.n_mats = 5;
            const DevMat * ms[5] = {&l.wq, &l.wk, &l.wv, &l.idx_k, &l.idx_proj};
            float *        ys[5] = {w.qkv, w.k, w.v, w.idx_k_raw, w.idx_w};
            int            st5[5] = {qdim, (int) D_, (int) Vd_, (int) Id_, (int) Ih_};
            p.cum_out[0] = 0;
            for (int i = 0; i < 5; ++i) {
                p.W[i]        = reinterpret_cast<const uint16_t *>(ms[i]->d);
                p.y[i]        = ys[i];
                p.n_out[i]    = (int) ms[i]->n_out;
                p.y_stride[i] = st5[i];
                p.cum_out[i + 1] = p.cum_out[i] + p.n_out[i];
            }
            fused_sp = try_launch_bf16_fused(w, p, w.x, (int) E_, (int) E_, T, st);
        }
        if (!fused_sp) {
            launch_gemm(w, l.wq, w.x, (int) E_, w.qkv, qdim, T, false, st);
            launch_gemm(w, l.wk, w.x, (int) E_, w.k, (int) D_, T, true, st);
            launch_gemm(w, l.wv, w.x, (int) E_, w.v, (int) Vd_, T, true, st);
            launch_gemm(w, l.idx_k, w.x, (int) E_, w.idx_k_raw, (int) Id_, T, true, st);
            launch_gemm(w, l.idx_proj, w.x, (int) E_, w.idx_w, (int) Ih_, T, true, st);
        }
        launch_layernorm(w.x, l.idx_q_norm_w, l.idx_q_norm_b, w.qin, (int) E_, T, st);
        launch_gemm(w, l.idx_q_b, w.qin, (int) E_, w.idx_q, iqdim, T, false, st);
        launch_layernorm(w.idx_k_raw, l.idx_k_norm_w, l.idx_k_norm_b, w.idx_k_norm, (int) Id_, T, st);
        scale_kernel<<<grid_for(T * (int) Ih_, 256), 256, 0, st>>>(w.idx_w, idx_scale_, T * (int) Ih_);
        NCCK(cudaGetLastError());

        const int mode = kv_mode_;
        const int64_t * d_p = use_d_pos0 ? w.d_pos0 : nullptr;
        kv_store_kernel<<<dim3((unsigned) grid_for((int) D_, 32), (unsigned) T, 1), 32, 0, st>>>(
            kv.k, w.k, (int) D_, mode, pos0, d_p);
        kv_store_kernel<<<dim3((unsigned) grid_for((int) Vd_, 32), (unsigned) T, 1), 32, 0, st>>>(
            kv.v, w.v, (int) Vd_, mode, pos0, d_p);
        kv_store_kernel<<<dim3((unsigned) grid_for((int) Id_, 32), (unsigned) T, 1), 32, 0, st>>>(
            kv.idx_k, w.idx_k_norm, (int) Id_, mode, pos0, d_p);
        NCCK(cudaGetLastError());
        if (!use_d_pos0) { kv.n = pos0 + T; }

#if defined(MAYA_USE_HIP)
        if (!use_d_pos0 && T > 8 && pos0 + (int64_t) T <= (int64_t) topk_ && D_ <= 256 && Vd_ <= 256) {
            if (mode == 1 && D_ == 256 && Vd_ == 256 && H_ <= 16) {
                attn_causal_mqa_256_f16_kernel<<<dim3(1u, (unsigned) T, 1u), (unsigned) (H_ * 32), 0, st>>>(
                    w.qkv, kv.k, kv.v, w.attn_out, pos0, (int) H_, attn_scale_);
            } else {
                attn_causal_batch_kernel<<<dim3((unsigned) H_, (unsigned) T, 1), 256, 0, st>>>(
                    w.qkv, kv.k, kv.v, w.attn_out, pos0, (int) H_, (int) D_, (int) Vd_, attn_scale_, mode);
            }
            NCCK(cudaGetLastError());
        } else if (!use_d_pos0 && T > 8 && idx_batch_max_ > 1 && D_ <= 256 && Vd_ <= 256 && Id_ <= 256) {
            for (int t0 = 0; t0 < T; t0 += idx_batch_max_) {
                const int B = std::min<int>(idx_batch_max_, T - t0);
                const int64_t p0 = pos0 + (int64_t) t0;
                const int max_vis = (int) (p0 + (int64_t) B);
                if (max_vis > (int) topk_) {
                    if (mode == 1 && Ih_ == 4 && Id_ == 128) {
                        indexer_scores_batch_tiled_f16_kernel<<<
                            dim3((unsigned) grid_for(max_vis, 8), (unsigned) grid_for(B, 8), 1u), 256, 0, st>>>(
                            w.idx_q + (size_t) t0 * iqdim, w.idx_w + (size_t) t0 * Ih_, kv.idx_k, w.scores_idx,
                            p0, w.idx_score_stride, B);
                    } else {
                        const int idx_blocks = std::min(512, grid_for(max_vis, 8));
                        indexer_scores_batch_kernel<<<dim3((unsigned) idx_blocks, (unsigned) B, 1), 256, 0, st>>>(
                            w.idx_q + (size_t) t0 * iqdim, w.idx_w + (size_t) t0 * Ih_, kv.idx_k, w.scores_idx,
                            p0, w.idx_score_stride, (int) Ih_, (int) Id_, mode);
                    }
                    NCCK(cudaGetLastError());
                    indexer_topk_batch_kernel<<<B, 256, 0, st>>>(
                        w.scores_idx, p0, w.idx_score_stride, (int) topk_, w.sel);
                    NCCK(cudaGetLastError());
                    if (mode == 1 && D_ == 256 && Vd_ == 256 && H_ <= 16) {
                        attn_causal_mqa_256_f16_kernel<<<dim3(1u, (unsigned) B, 1u), (unsigned) (H_ * 32), 0, st>>>(
                            w.qkv + (size_t) t0 * qdim, kv.k, kv.v, w.attn_out + (size_t) t0 * adim,
                            p0, (int) H_, attn_scale_, w.sel, (int) topk_);
                    } else {
                        attn_causal_batch_kernel<<<dim3((unsigned) H_, (unsigned) B, 1), 256, 0, st>>>(
                            w.qkv + (size_t) t0 * qdim, kv.k, kv.v, w.attn_out + (size_t) t0 * adim,
                            p0, (int) H_, (int) D_, (int) Vd_, attn_scale_, mode, w.sel, (int) topk_);
                    }
                } else {
                    if (mode == 1 && D_ == 256 && Vd_ == 256 && H_ <= 16) {
                        attn_causal_mqa_256_f16_kernel<<<dim3(1u, (unsigned) B, 1u), (unsigned) (H_ * 32), 0, st>>>(
                            w.qkv + (size_t) t0 * qdim, kv.k, kv.v, w.attn_out + (size_t) t0 * adim,
                            p0, (int) H_, attn_scale_);
                    } else {
                        attn_causal_batch_kernel<<<dim3((unsigned) H_, (unsigned) B, 1), 256, 0, st>>>(
                            w.qkv + (size_t) t0 * qdim, kv.k, kv.v, w.attn_out + (size_t) t0 * adim,
                            p0, (int) H_, (int) D_, (int) Vd_, attn_scale_, mode);
                    }
                }
                NCCK(cudaGetLastError());
            }
        } else {
            run_sparse_attn_core(kv, w, (int) H_, pos0, T, use_sel, use_d_pos0, st);
        }
#else
        run_sparse_attn_core(kv, w, (int) H_, pos0, T, use_sel, use_d_pos0, st);
#endif
        launch_gemm(w, l.wo, w.attn_out, adim, w.mixer, (int) E_, T, false, st);
    }

    void run_sparse(LayerGpu & l, SeqGpu & seq, Workspace & w, int64_t pos0, int T, cudaStream_t st = 0,
                    bool use_sel = false, bool use_d_pos0 = false) {
        run_sparse_kv(l, seq.kv[(size_t) l.sparse_index], w, pos0, T, st, use_sel, use_d_pos0);
    }

    void run_layer(LayerGpu & l, SeqGpu & seq, Workspace & w, int64_t pos0, int T, bool save_vw,
                   cudaStream_t st = 0, bool use_sel = false, bool use_d_pos0 = false) {
        cudaSetDevice(devs_[(size_t) l.di].runtime);
        launch_wide_read(w, l.hc_attn_read, l.attn_norm, w.x, T, st);
        int helper_slot = -1;
        if (l.ffn == ffn_kind::moe) {
            launch_wide_read(w, l.hc_moe_read, l.ffn_pre_exp_norm, w.shortcut, T, st);
            if (l.has_helper && mixed_overlap_) {
                helper_slot = exch_slot_;
                exch_slot_ ^= 1;
                dispatch_moe_router_and_helper(l, w, T, helper_slot, st);
            }
        }
        if (l.mixer == mixer_kind::gdp) { run_gdp(l, seq, w, T, save_vw, st); }
        else { run_sparse(l, seq, w, pos0, T, st, use_sel, use_d_pos0); }
        launch_wide_write(w, l.hc_attn_ret, l.hc_attn_write, w.mixer, T, st);
        if (l.ffn != ffn_kind::none) {
            launch_wide_read(w, l.hc_ffn_read, l.ffn_norm, w.ffn_in, T, st);
            if (l.ffn == ffn_kind::dense) {
                launch_gemm(w, l.ffn_up, w.ffn_in, (int) E_, w.buf_a, (int) l.ffn_width, T, false, st, /*relu2=*/true);
                launch_gemm(w, l.ffn_down, w.buf_a, (int) l.ffn_width, w.ffn_out, (int) E_, T, false, st);
            } else if (helper_slot >= 0) {
                const bool fuse_ww = ((E_ & 3) == 0);
                finish_helper_moe(l, w, T, helper_slot, st, !fuse_ww);
                if (fuse_ww) {
                    const int e4 = (int) (E_ >> 2);
                    wide_write_add2_kernel<<<dim3((unsigned) grid_for(e4, 256), (unsigned) T, 1), 256, 0, st>>>(
                        w.streams, w.ffn_out, w.routed_out, l.hc_ffn_ret, l.hc_ffn_write, e4, (int) S_);
                    NCCK(cudaGetLastError());
                    return;
                }
            } else {
                run_moe(l, w, T, st);
            }
            launch_wide_write(w, l.hc_ffn_ret, l.hc_ffn_write, w.ffn_out, T, st);
        }
    }

    void compute_logits_top(Workspace & w, int32_t & best_id, float & p_top) {
        const int nv = (int) m_.hp.n_vocab;
        const int parts = std::min(256, std::max(1, (nv + 255) / 256));
        logits_max_part_kernel<<<parts, 256>>>(w.logits, nv, w.part_max, w.part_id);
        logits_sumexp_part_kernel<<<parts, 256>>>(w.logits, nv, w.part_max, w.part_id, parts, w.mx_scalar,
                                                  w.id_scalar, w.part_sum);
        logits_sumexp_final_kernel<<<1, 256>>>(w.part_sum, parts, w.id_scalar, w.ptop_scalar);
        NCCK(cudaGetLastError());
        NCCK(cudaMemcpy(&best_id, w.id_scalar, sizeof(int32_t), cudaMemcpyDeviceToHost));
        NCCK(cudaMemcpy(&p_top, w.ptop_scalar, sizeof(float), cudaMemcpyDeviceToHost));
        if (best_id == 0x7fffffff || p_top < 0.0f) {
            best_id = -1;
            p_top = 0.0f;
        }
    }

    void run_mtp_batch(SeqGpu & st, const int32_t * tokens, const float * embd, const float * h_in, int T,
                       bool want_h_out, float * h_out, bool want_logits) {
        if (T <= 0) { return; }
        DevCtx & d = devs_[0];
        Workspace & w = d.ws;
        const cudaStream_t st0 = mixed_helper_ ? d.stream : 0;
        cudaSetDevice(d.runtime);
        if (embd) {
            NCCK(cudaMemcpyAsync(w.x, embd, (size_t) T * (size_t) E_ * sizeof(float), cudaMemcpyHostToDevice, st0));
        } else if (T > 1 && !mtp_token_embd_on_host_) {
            NCCK(cudaMemcpyAsync(w.d_tokens, tokens, (size_t) T * sizeof(int32_t), cudaMemcpyHostToDevice, st0));
            if (mtp_token_embd_.type == T_Q8_0) {
                embed_tokens_q8_0_kernel<<<dim3((unsigned) grid_for((int) (E_ / 32), 256), (unsigned) T, 1u), 256, 0, st0>>>(
                    mtp_token_embd_.d, mtp_token_embd_.rb, w.d_tokens, w.x, (int) E_, 1);
            } else if (mtp_token_embd_.type == T_BF16) {
                embed_tokens_bf16_kernel<<<dim3((unsigned) grid_for((int) E_, 256), (unsigned) T, 1u), 256, 0, st0>>>(
                    reinterpret_cast<const uint16_t *>(mtp_token_embd_.d), mtp_token_embd_.rb, w.d_tokens, w.x, (int) E_, 1);
            } else if (mtp_token_embd_.type == T_F32) {
                embed_tokens_f32_kernel<<<dim3((unsigned) grid_for((int) E_, 256), (unsigned) T, 1u), 256, 0, st0>>>(
                    reinterpret_cast<const float *>(mtp_token_embd_.d), mtp_token_embd_.rb, w.d_tokens, w.x, (int) E_, 1);
            } else {
                throw error("cuda backend: mtp_token_embd type is not supported");
            }
        } else {
            for (int t = 0; t < T; ++t) {
                const uint8_t * row_d = nullptr;
                if (mtp_token_embd_on_host_) {
                    uint8_t * dst_r = w.embd_row_d + (size_t) t * mtp_token_embd_.rb;
                    const uint8_t * src_r = m_.token_embd->data + (size_t) tokens[t] * mtp_token_embd_.rb;
                    NCCK(cudaMemcpyAsync(dst_r, src_r, mtp_token_embd_.rb, cudaMemcpyHostToDevice, st0));
                    row_d = dst_r;
                } else {
                    row_d = mtp_token_embd_.d + (size_t) tokens[t] * mtp_token_embd_.rb;
                }
                if (mtp_token_embd_.type == T_Q8_0) {
                    embed_row_q8_0_kernel<<<grid_for((int) (E_ / 32), 256), 256, 0, st0>>>(row_d, w.x + (size_t) t * E_, (int) E_);
                } else if (mtp_token_embd_.type == T_BF16) {
                    const uint16_t * row = reinterpret_cast<const uint16_t *>(row_d);
                    embed_row_bf16_kernel<<<grid_for((int) E_, 256), 256, 0, st0>>>(row, w.x + (size_t) t * E_, (int) E_);
                } else if (mtp_token_embd_.type == T_F32) {
                    const float * row = reinterpret_cast<const float *>(row_d);
                    embed_row_f32_kernel<<<grid_for((int) E_, 256), 256, 0, st0>>>(row, w.x + (size_t) t * E_, (int) E_);
                } else {
                    throw error("cuda backend: mtp_token_embd type is not supported");
                }
            }
        }
        NCCK(cudaGetLastError());
        launch_rmsnorm(w.x, mtp_layer_.nextn_enorm, w.ffn_in, (int) E_, T, st0);
        launch_rmsnorm(h_in, mtp_layer_.nextn_hnorm, w.mixer, (int) E_, T, st0);
        if ((E_ & 3) == 0) {
            const int e4 = (int) (E_ >> 2);
            concat2_batch_f4_kernel<<<dim3((unsigned) grid_for(e4, 256), (unsigned) T, 1u), 256, 0, st0>>>(
                w.ffn_in, w.mixer, w.qkv, e4, T);
        } else {
            for (int t = 0; t < T; ++t) {
                concat2_kernel<<<grid_for((int) E_, 256), 256, 0, st0>>>(
                    w.ffn_in + (size_t) t * E_, w.mixer + (size_t) t * E_, w.qkv + (size_t) t * (2 * E_), (int) E_);
            }
        }
        NCCK(cudaGetLastError());
        launch_gemm(w, mtp_layer_.nextn_eh_proj, w.qkv, (int) (2 * E_), w.final_mixed, (int) E_, T, false, st0);
        launch_rmsnorm(w.final_mixed, mtp_layer_.attn_norm, w.x, (int) E_, T, st0);
        int helper_slot = -1;
        if (mtp_layer_.ffn == ffn_kind::moe) {
            launch_rmsnorm(w.final_mixed, mtp_layer_.ffn_pre_exp_norm, w.shortcut, (int) E_, T, st0);
            if (mtp_layer_.has_helper && mixed_overlap_) {
                helper_slot = exch_slot_;
                exch_slot_ ^= 1;
                dispatch_moe_router_and_helper(mtp_layer_, w, T, helper_slot, st0);
            }
        }
        run_sparse_kv(mtp_layer_, st.mtp_kv, w, st.mtp_kv.n, T, st0);
        add_kernel<<<grid_for(T * (int) E_, 256), 256, 0, st0>>>(w.final_mixed, w.mixer, T * (int) E_);
        NCCK(cudaGetLastError());
        if (mtp_layer_.ffn != ffn_kind::none) {
            launch_rmsnorm(w.final_mixed, mtp_layer_.ffn_norm, w.ffn_in, (int) E_, T, st0);
            if (mtp_layer_.ffn == ffn_kind::dense) {
                launch_gemm(w, mtp_layer_.ffn_up, w.ffn_in, (int) E_, w.buf_a, (int) mtp_layer_.ffn_width, T, false, st0, /*relu2=*/true);
                launch_gemm(w, mtp_layer_.ffn_down, w.buf_a, (int) mtp_layer_.ffn_width, w.ffn_out, (int) E_, T, false, st0);
            } else if (helper_slot >= 0) {
                finish_helper_moe(mtp_layer_, w, T, helper_slot, st0);
            } else {
                run_moe(mtp_layer_, w, T, st0);
            }
            add_kernel<<<grid_for(T * (int) E_, 256), 256, 0, st0>>>(w.final_mixed, w.ffn_out, T * (int) E_);
            NCCK(cudaGetLastError());
        }
        launch_rmsnorm(w.final_mixed, mtp_layer_.nextn_norm, w.hidden, (int) E_, T, st0);
        if (want_h_out && h_out) {
            NCCK(cudaMemcpyAsync(h_out, w.hidden, (size_t) T * (size_t) E_ * sizeof(float),
                                 cudaMemcpyDeviceToDevice, st0));
        }
        if (want_logits) {
            launch_gemm(w, mtp_output_, w.hidden, (int) E_, w.logits, (int) m_.hp.n_vocab, T, false, st0);
        }
        if (mixed_helper_) {
            cudaSetDevice(d.runtime);
            NCCK(cudaStreamSynchronize(st0));
            if (mtp_layer_.has_helper) {
                process_expert_hits_and_rebalance(0);
            }
        }
    }

    void run_mtp_step(SeqGpu & st, int32_t token, const float * h_in, bool want_h_out, float * h_out,
                      bool want_logits) {
        run_mtp_batch(st, &token, nullptr, h_in, 1, want_h_out, h_out, want_logits);
    }

    void compute_logits_argmax(const float * logits_d, int32_t & best_id, cudaStream_t st = 0) {
        Workspace & w = devs_[0].ws;
        const int nv = (int) m_.hp.n_vocab;
        const int parts = std::min(256, std::max(1, (nv + 255) / 256));
        logits_max_part_kernel<<<parts, 256, 0, st>>>(logits_d, nv, w.part_max, w.part_id);
        logits_sumexp_part_kernel<<<1, 256, 0, st>>>(logits_d, 0, w.part_max, w.part_id, parts, w.mx_scalar,
                                                     w.id_scalar, w.part_sum);
        NCCK(cudaGetLastError());
        if (st != 0) {
            NCCK(cudaMemcpyAsync(&best_id, w.id_scalar, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
            NCCK(cudaStreamSynchronize(st));
        } else {
            NCCK(cudaMemcpy(&best_id, w.id_scalar, sizeof(int32_t), cudaMemcpyDeviceToHost));
        }
        if (best_id == 0x7fffffff) { best_id = -1; }
    }

    TpArgmaxPtrs tp_argmax_ptrs() const {
        TpArgmaxPtrs p{};
        p.n_devs = tp_n_;
        for (int di = 0; di < tp_n_; ++di) {
            p.vals[di]  = devs_[(size_t) di].d_tp_v;
            p.ids[di]   = devs_[(size_t) di].d_tp_id;
            p.sums[di]  = devs_[(size_t) di].d_tp_sum;
            p.flags[di] = devs_[(size_t) di].d_ar_f;
        }
        return p;
    }

    static int ar_blocks_for(int n4) {
        if (n4 <= 4096) { return std::min<int>(8, std::max<int>(1, (n4 + 95) / 96)); }
        return std::min<int>(kArBlocks, std::max<int>(8, (n4 + 1023) / 1024));
    }

    template <int MODE>
    void launch_tp_ar_kernel(int di, Workspace & w, uint32_t sync_off, float * x1, int n1_f4, float * x2, int n2_f4,
                             float * dst, const float * ret, const float * wfac, int n_embd4, int n_streams,
                             cudaStream_t st) {
        const int n4 = (MODE == 2) ? (n1_f4 + n2_f4) : n1_f4;
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
        if (ar_buf_.p2p_push) {
            const int blks = (n4 <= 1024) ? 2 : ((n4 <= 4096) ? 4 : ar_blocks_for(n4));
            tp_ar_p2p_push_kernel<MODE><<<blks, 256, 0, st>>>(
                ar_buf_, di, w.d_seq, sync_off, x1, n1_f4, x2, n2_f4, dst, ret, wfac, n_embd4, n_streams);
            return;
        }
#endif
        tp_ar_rs_kernel<MODE><<<ar_blocks_for(n4), 256, 0, st>>>(
            ar_buf_, di, w.d_seq, sync_off, x1, n1_f4, x2, n2_f4, dst, ret, wfac, n_embd4, n_streams);
    }

    void run_gdp_tp_dev(int di, LayerGpu & l, SeqGpu & seq, Workspace & w, int T, bool save_vw, cudaStream_t st) {
        const TpShard & sh = devs_[(size_t) di].sh;
        auto & gs = seq.gdp[(size_t) l.gdp_index * (size_t) tp_n_ + (size_t) di];
        const int ch_loc = (int) (4 * sh.gdp_d + 3 * sh.gdp_v);
        const DevMat * gmats[6] = {&l.wq, &l.wk, &l.wv, &l.wgate, &l.ssm_alpha, &l.ssm_beta};
        float *        gys[6]   = {w.qkv, w.qkv + sh.gdp_d, w.qkv + sh.gdp_d + R_ * sh.gdp_d,
                                   w.gate, w.decay, w.beta};
        const int      glds[6]  = {ch_loc, ch_loc, ch_loc, (int) sh.gdp_v, (int) sh.g_n, (int) (sh.g_n * R_)};
        bool fused_gdp = false;
        if (T <= 8 && l.wq.type == T_BF16 && l.wk.type == T_BF16 && l.wv.type == T_BF16 &&
            l.wgate.type == T_BF16 && l.ssm_alpha.type == T_BF16 && l.ssm_beta.type == T_BF16) {
            Bf16Proj6 p{};
            p.n_mats = 6;
            p.cum_out[0] = 0;
            for (int i = 0; i < 6; ++i) {
                p.W[i]           = reinterpret_cast<const uint16_t *>(gmats[i]->d);
                p.y[i]           = gys[i];
                p.n_out[i]       = (int) gmats[i]->n_out;
                p.y_stride[i]    = glds[i];
                p.cum_out[i + 1] = p.cum_out[i] + p.n_out[i];
            }
            fused_gdp = try_launch_bf16_fused(w, p, w.x, (int) E_, (int) E_, T, st);
        }
        if (!fused_gdp && !launch_gemm_multi(w, w.x, (int) E_, (int) E_, T, gmats, gys, glds, 6, st)) {
            const bool rq = (T <= 8 || T > 8);
            launch_gemm(w, l.wq, w.x, (int) E_, w.qkv, ch_loc, T, false, st);
            launch_gemm(w, l.wk, w.x, (int) E_, w.qkv + sh.gdp_d, ch_loc, T, rq, st);
            launch_gemm(w, l.wv, w.x, (int) E_, w.qkv + sh.gdp_d + R_ * sh.gdp_d, ch_loc, T, rq, st);
            launch_gemm(w, l.wgate, w.x, (int) E_, w.gate, (int) sh.gdp_v, T, rq, st);
            launch_gemm(w, l.ssm_alpha, w.x, (int) E_, w.decay, (int) sh.g_n, T, rq, st);
            launch_gemm(w, l.ssm_beta, w.x, (int) E_, w.beta, (int) (sh.g_n * R_), T, rq, st);
        }
        const auto & vw = vw_gdp_[(size_t) l.gdp_index * (size_t) tp_n_ + (size_t) di];
        if (K_ == 128 && Vh_ <= 64) {
            if (!save_vw && T > 16) {
                gdp_conv_batch_pf_kernel<<<dim3((unsigned) grid_for(ch_loc, 256), (unsigned) grid_for(T, 16), 1u), 256, 0, st>>>(
                    w.qkv, l.ssm_conv_w, gs.conv_hist, w.conv, ch_loc, T);
            } else {
                gdp_conv_batch_kernel<<<grid_for(ch_loc, 256), 256, 0, st>>>(
                    w.qkv, l.ssm_conv_w, gs.conv_hist, w.conv, ch_loc, T, save_vw ? vw.conv : nullptr);
            }
            NCCK(cudaGetLastError());
            const int nch_tot = (T + kGdpWyCT - 1) / kGdpWyCT;
            const int wave_ch = std::min<int>(nch_tot, kGdpWyWaveChunks);
            const bool can_wy = (!save_vw && T >= 16 && gdp_wy_mode_ != 0 && w.gdp_wy != nullptr &&
                                 (size_t) wave_ch * (size_t) sh.g_n * kGdpWyBlkFloats <= w.gdp_wy_elems);
            if (can_wy) {
                const int wave_t = kGdpWyWaveChunks * kGdpWyCT;
                for (int tw0 = 0; tw0 < T; tw0 += wave_t) {
                    const int Tw  = std::min<int>(wave_t, T - tw0);
                    const int nch = (Tw + kGdpWyCT - 1) / kGdpWyCT;
                    const float * conv_w  = w.conv  + (size_t) tw0 * ch_loc;
                    const float * decay_w = w.decay + (size_t) tw0 * sh.g_n;
                    const float * beta_w  = w.beta  + (size_t) tw0 * (sh.g_n * R_);
                    float *       o_w     = w.o_all + (size_t) tw0 * sh.gdp_v;
#if !defined(MAYA_USE_SYCL)
                    if (gdp_wy_mode_ == 2 && w.has_wmma) {
                        gdp_wy_mat_tc_kernel<<<dim3((unsigned) nch, (unsigned) sh.g_n, 1u), 256, 0, st>>>(
                            conv_w, decay_w, beta_w, l.ssm_a, l.ssm_dt, w.gdp_wy, (int) sh.g_n, (int) Vh_, Tw);
                        NCCK(cudaGetLastError());
                        gdp_wy_state_tc_kernel<<<dim3((unsigned) sh.g_n, (unsigned) grid_for((int) Vh_, 16), 1u), 256, 0, st>>>(
                            w.gdp_wy, gs.s, o_w, (int) sh.g_n, (int) Vh_, Tw);
                        NCCK(cudaGetLastError());
                    } else
#endif
                    {
                        gdp_wy_mat_fp32_kernel<<<dim3((unsigned) nch, (unsigned) sh.g_n, 1u), 256, 0, st>>>(
                            conv_w, decay_w, beta_w, l.ssm_a, l.ssm_dt, w.gdp_wy, (int) sh.g_n, (int) Vh_, Tw);
                        NCCK(cudaGetLastError());
                        gdp_wy_state_fp32_kernel<<<dim3((unsigned) sh.g_n, (unsigned) grid_for((int) Vh_, 16), 1u), 256, 0, st>>>(
                            w.gdp_wy, gs.s, o_w, (int) sh.g_n, (int) Vh_, Tw);
                        NCCK(cudaGetLastError());
                    }
                }
            } else {
#if defined(MAYA_USE_HIP)
                gdp_step_reg_batch_kernel<<<dim3((unsigned) sh.g_n, (unsigned) grid_for((int) Vh_, 16), 1u), 128, 0, st>>>(
                    w.conv, w.decay, w.beta, l.ssm_a, l.ssm_dt, gs.s, w.o_all, (int) sh.g_n, (int) Vh_, T,
                    save_vw ? vw.s : nullptr, 0);
#else
                const unsigned gy = (Vh_ == 64) ? (T >= 32 ? 8u : 4u) : 1u;
                const int pre_norm = (Vh_ == 64) ? 1 : 0;
                if (pre_norm) {
                    gdp_norm_qk_128_kernel<<<dim3((unsigned) sh.g_n, (unsigned) T, 1u), 128, 0, st>>>(
                        w.conv, (int) sh.g_n, ch_loc);
                    NCCK(cudaGetLastError());
                }
                gdp_step_reg_batch_kernel<<<dim3((unsigned) sh.g_n, gy, 1u), 256, 0, st>>>(
                    w.conv, w.decay, w.beta, l.ssm_a, l.ssm_dt, gs.s, w.o_all, (int) sh.g_n, (int) Vh_, T,
                    save_vw ? vw.s : nullptr, pre_norm);
#endif
                NCCK(cudaGetLastError());
            }
        } else {
            const size_t smem = (size_t) (Vh_ * K_ + K_ + K_ + 32) * sizeof(float);
            for (int t = 0; t < T; ++t) {
                float * vw_h = save_vw ? (vw.conv + (size_t) t * (vw.conv_bytes / sizeof(float))) : nullptr;
                float * vw_s = save_vw ? (vw.s + (size_t) t * (vw.s_bytes / sizeof(float))) : nullptr;
                gdp_conv_kernel<<<grid_for(ch_loc, 256), 256, 0, st>>>(
                    w.qkv + (size_t) t * ch_loc, l.ssm_conv_w, gs.conv_hist, w.conv, ch_loc, vw_h);
                NCCK(cudaGetLastError());
                gdp_step_kernel<<<(int) sh.g_n, 256, smem, st>>>(
                    w.conv, w.decay + (size_t) t * sh.g_n, w.beta + (size_t) t * (sh.g_n * R_), l.ssm_a, l.ssm_dt,
                    gs.s, w.o_all + (size_t) t * sh.gdp_v, (int) sh.g_n, (int) K_, (int) Vh_, vw_s);
                NCCK(cudaGetLastError());
            }
        }
        gated_rmsnorm_kernel<<<dim3((unsigned) sh.g_n, (unsigned) T, 1), (int) Vh_, 0, st>>>(
            w.o_all, w.gate, l.ssm_norm, w.onorm, (int) Vh_, rms_eps_, (int) sh.g_n);
        NCCK(cudaGetLastError());
        launch_gemm(w, l.wo, w.onorm, (int) sh.gdp_v, w.mixer, (int) E_, T, false, st);
    }

    void run_sparse_kv_tp_dev(int di, LayerGpu & l, SeqGpu::KvSt & kv, Workspace & w, int64_t pos0, int T,
                              bool use_sel, bool use_d_pos0, cudaStream_t st) {
        const TpShard & sh = devs_[(size_t) di].sh;
        const int qdim_loc = (int) (sh.h_n * D_);
        const int adim_loc = (int) (sh.h_n * Vd_);
        const int iqdim = (int) (Ih_ * Id_);
        const DevMat * smats[5] = {&l.wq, &l.wk, &l.wv, &l.idx_k, &l.idx_proj};
        float *        sys[5]   = {w.qkv, w.k, w.v, w.idx_k_raw, w.idx_w};
        const int      slds[5]  = {qdim_loc, (int) D_, (int) Vd_, (int) Id_, (int) Ih_};
        bool fused_sp = false;
        if (T <= 8 && l.wq.type == T_BF16 && l.wk.type == T_BF16 && l.wv.type == T_BF16 &&
            l.idx_k.type == T_BF16 && l.idx_proj.type == T_BF16) {
            Bf16Proj6 p{};
            p.n_mats = 5;
            p.cum_out[0] = 0;
            for (int i = 0; i < 5; ++i) {
                p.W[i]           = reinterpret_cast<const uint16_t *>(smats[i]->d);
                p.y[i]           = sys[i];
                p.n_out[i]       = (int) smats[i]->n_out;
                p.y_stride[i]    = slds[i];
                p.cum_out[i + 1] = p.cum_out[i] + p.n_out[i];
            }
            fused_sp = try_launch_bf16_fused(w, p, w.x, (int) E_, (int) E_, T, st);
        }
        if (!fused_sp && !launch_gemm_multi(w, w.x, (int) E_, (int) E_, T, smats, sys, slds, 5, st)) {
            launch_gemm(w, l.wq, w.x, (int) E_, w.qkv, qdim_loc, T, false, st);
            launch_gemm(w, l.wk, w.x, (int) E_, w.k, (int) D_, T, true, st);
            launch_gemm(w, l.wv, w.x, (int) E_, w.v, (int) Vd_, T, true, st);
            launch_gemm(w, l.idx_k, w.x, (int) E_, w.idx_k_raw, (int) Id_, T, true, st);
            launch_gemm(w, l.idx_proj, w.x, (int) E_, w.idx_w, (int) Ih_, T, true, st);
        }
        launch_layernorm(w.x, l.idx_q_norm_w, l.idx_q_norm_b, w.qin, (int) E_, T, st);
        launch_gemm(w, l.idx_q_b, w.qin, (int) E_, w.idx_q, iqdim, T, false, st);
        launch_layernorm(w.idx_k_raw, l.idx_k_norm_w, l.idx_k_norm_b, w.idx_k_norm, (int) Id_, T, st);
        scale_kernel<<<grid_for(T * (int) Ih_, 256), 256, 0, st>>>(w.idx_w, idx_scale_, T * (int) Ih_);
        NCCK(cudaGetLastError());

        const int mode = kv_mode_;
        const int64_t * d_p = use_d_pos0 ? w.d_pos0 : nullptr;
        kv_store_kernel<<<dim3((unsigned) grid_for((int) D_, 32), (unsigned) T, 1), 32, 0, st>>>(
            kv.k, w.k, (int) D_, mode, pos0, d_p);
        kv_store_kernel<<<dim3((unsigned) grid_for((int) Vd_, 32), (unsigned) T, 1), 32, 0, st>>>(
            kv.v, w.v, (int) Vd_, mode, pos0, d_p);
        kv_store_kernel<<<dim3((unsigned) grid_for((int) Id_, 32), (unsigned) T, 1), 32, 0, st>>>(
            kv.idx_k, w.idx_k_norm, (int) Id_, mode, pos0, d_p);
        NCCK(cudaGetLastError());

        run_sparse_attn_core(kv, w, (int) sh.h_n, pos0, T, use_sel, use_d_pos0, st);
        launch_gemm(w, l.wo, w.attn_out, adim_loc, w.mixer, (int) E_, T, false, st);
    }

    void run_sparse_tp_dev(int di, LayerGpu & l, SeqGpu & seq, Workspace & w, int64_t pos0, int T,
                           bool use_sel, bool use_d_pos0, cudaStream_t st) {
        run_sparse_kv_tp_dev(di, l, seq.kv[(size_t) l.sparse_index * (size_t) tp_n_ + (size_t) di],
                             w, pos0, T, use_sel, use_d_pos0, st);
    }

    void run_moe_tp_dev(int di, LayerGpu & l, Workspace & w, int T, cudaStream_t st) {
        const int64_t fx_loc = devs_[(size_t) di].sh.fx_n;
        bool fused_rl = false;
        if (T <= 8 && l.ffn_gate_inp.type == T_BF16 && l.ffn_latent_down.type == T_BF16) {
            Bf16Proj6 p{};
            p.n_mats = 2;
            p.W[0] = reinterpret_cast<const uint16_t *>(l.ffn_gate_inp.d);
            p.y[0] = w.router_logits; p.n_out[0] = (int) l.ffn_gate_inp.n_out; p.y_stride[0] = (int) n_exp_;
            p.W[1] = reinterpret_cast<const uint16_t *>(l.ffn_latent_down.d);
            p.y[1] = w.latent;        p.n_out[1] = (int) l.ffn_latent_down.n_out; p.y_stride[1] = (int) L_;
            p.cum_out[0] = 0; p.cum_out[1] = p.n_out[0]; p.cum_out[2] = p.n_out[0] + p.n_out[1];
            fused_rl = try_launch_bf16_fused(w, p, w.shortcut, (int) E_, (int) E_, T, st);
        }
        if (!fused_rl) {
            launch_gemm(w, l.ffn_gate_inp, w.shortcut, (int) E_, w.router_logits, (int) n_exp_, T, false, st);
        }
        if (n_exp_ <= 512) {
            router_topk_256_kernel<<<T, 256, 0, st>>>(w.router_logits, l.router_bias_d, (int) n_exp_, (int) k_,
                                                      m_.hp.router_bias_space == "logit" ? 1 : 0,
                                                      m_.hp.expert_weights_scale, w.router_ids, w.router_wts);
        } else {
            router_topk_kernel<32><<<T, 32, 0, st>>>(w.router_logits, l.router_bias_d, (int) n_exp_, (int) k_,
                                                     m_.hp.router_bias_space == "logit" ? 1 : 0,
                                                     m_.hp.expert_weights_scale, w.router_ids, w.router_wts);
        }
        NCCK(cudaGetLastError());
        if (!fused_rl) {
            const bool reuse_sc = (T > 8 && l.ffn_gate_inp.type == l.ffn_latent_down.type &&
                                   (l.ffn_gate_inp.type == T_BF16 || l.ffn_gate_inp.type == T_Q8_0));
            launch_gemm(w, l.ffn_latent_down, w.shortcut, (int) E_, w.latent, (int) L_, T, reuse_sc, st);
        }
#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
        if (w.has_wmma && T >= 32 && (L_ % 32) == 0 && (fx_loc % 32) == 0 && n_exp_ <= 512) {
            const int n_pairs = T * (int) k_;
            const int max_u   = std::min<int>((int) n_exp_, n_pairs);
            moe_group_kernel<<<1, 256, 0, st>>>(w.router_ids, n_pairs, (int) n_exp_,
                                                w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq);
            NCCK(cudaGetLastError());
            prep_x_f16_kernel<<<T, 256, 0, st>>>(w.latent, (int) L_, w.x16, w.x16_scale, (int) L_);
            NCCK(cudaGetLastError());
            __half * exp_up_h = reinterpret_cast<__half *>(w.exp_up);
            static const bool no_moe_k64 = (env_flag("MAYA_NC_NO_MOE_K64") == 1);
            if (!no_moe_k64 && (L_ % 64) == 0 && (fx_loc % 64) == 0) {
                moe_up_mxfp4_grouped_wmma_k64_kernel<<<dim3((unsigned) grid_for((int) fx_loc, 64), (unsigned) max_u, 1u), 256, 0, st>>>(
                    l.ffn_up_exps.d, nullptr, l.ffn_up_exps.expert_stride, (int) L_, (int) fx_loc, (int) k_,
                    w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, w.x16, w.x16_scale, exp_up_h);
                NCCK(cudaGetLastError());
                moe_down_slot_mxfp4_grouped_wmma_k64_kernel<<<dim3((unsigned) grid_for((int) L_, 64), (unsigned) max_u, 1u), 256, 0, st>>>(
                    l.ffn_down_exps.d, nullptr, l.ffn_down_exps.expert_stride, (int) fx_loc, (int) L_,
                    w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, w.router_wts,
                    exp_up_h, w.buf_a);
            } else {
                moe_up_mxfp4_grouped_wmma_kernel<<<dim3((unsigned) grid_for((int) fx_loc, 64), (unsigned) max_u, 1u), 256, 0, st>>>(
                    l.ffn_up_exps.d, nullptr, l.ffn_up_exps.expert_stride, (int) L_, (int) fx_loc, (int) k_,
                    w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, w.x16, w.x16_scale, exp_up_h);
                NCCK(cudaGetLastError());
                moe_down_slot_mxfp4_grouped_wmma_kernel<<<dim3((unsigned) grid_for((int) L_, 64), (unsigned) max_u, 1u), 256, 0, st>>>(
                    l.ffn_down_exps.d, nullptr, l.ffn_down_exps.expert_stride, (int) fx_loc, (int) L_,
                    w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, w.router_wts,
                    exp_up_h, w.buf_a);
            }
        } else
#endif
        if (T >= 3 && (!w.has_wmma || T <= 32 ||
#if defined(MAYA_USE_HIP) || defined(MAYA_USE_SYCL)
                       true
#else
                       false
#endif
                       ) && (L_ % 32) == 0 && (fx_loc % 32) == 0 && n_exp_ <= 512) {
            const int n_pairs = T * (int) k_;
            const int max_u   = std::min<int>((int) n_exp_, n_pairs);
            moe_group_kernel<<<1, 256, 0, st>>>(w.router_ids, n_pairs, (int) n_exp_,
                                                w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq);
            NCCK(cudaGetLastError());
            quant_x_q8_kernel<<<dim3((unsigned) (L_ >> 5), (unsigned) T, 1u), 32, 0, st>>>(
                w.latent, (int) L_, w.xq, w.xd, (int) L_);
            NCCK(cudaGetLastError());
#if defined(MAYA_USE_HIP)
            const int grp_r = 16;
#else
            const int grp_r = 8;
#endif
            moe_up_mxfp4_grouped_dp4a_kernel<<<dim3((unsigned) grid_for((int) fx_loc, grp_r), (unsigned) max_u, 1u), 256, 0, st>>>(
                l.ffn_up_exps.d, nullptr, l.ffn_up_exps.expert_stride, (int) L_, (int) fx_loc, (int) k_,
                w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, w.xq, w.xd, w.exp_up);
            NCCK(cudaGetLastError());
            quant_x_q8_kernel<<<dim3((unsigned) (fx_loc >> 5), (unsigned) n_pairs, 1u), 32, 0, st>>>(
                w.exp_up, (int) fx_loc, w.xq, w.xd, (int) fx_loc);
            NCCK(cudaGetLastError());
            moe_down_slot_mxfp4_grouped_dp4a_kernel<<<dim3((unsigned) grid_for((int) L_, grp_r), (unsigned) max_u, 1u), 256, 0, st>>>(
                l.ffn_down_exps.d, nullptr, l.ffn_down_exps.expert_stride, (int) fx_loc, (int) L_,
                w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, w.router_wts,
                w.xq, w.xd, w.buf_a);
        } else {
            const dim3 up_grid((unsigned) grid_for((int) fx_loc, 8), k_, (unsigned) T);
            if (T <= 32 && (L_ % 32) == 0) {
                quant_x_q8_kernel<<<dim3((unsigned) (L_ >> 5), (unsigned) T, 1u), 32, 0, st>>>(
                    w.latent, (int) L_, w.xq, w.xd, (int) L_);
                NCCK(cudaGetLastError());
                moe_up_mxfp4_dp4a_kernel<<<up_grid, 256, 0, st>>>(
                    l.ffn_up_exps.d, nullptr, l.ffn_up_exps.expert_stride,
                    (int) L_, (int) fx_loc, w.router_ids, (int) k_, w.xq, w.xd, w.exp_up);
            } else {
                moe_up_mxfp4_kernel<<<up_grid, 256, (size_t) L_ * sizeof(float), st>>>(
                    l.ffn_up_exps.d, nullptr, l.ffn_up_exps.expert_stride,
                    (int) L_, (int) fx_loc, w.router_ids, (int) k_, w.latent, w.exp_up);
            }
            NCCK(cudaGetLastError());
            if (T <= 32 && (fx_loc % 32) == 0) {
                quant_x_q8_kernel<<<dim3((unsigned) (fx_loc >> 5), (unsigned) (T * (int) k_), 1u), 32, 0, st>>>(
                    w.exp_up, (int) fx_loc, w.xq, w.xd, (int) fx_loc);
                NCCK(cudaGetLastError());
                const dim3 dn_grid((unsigned) grid_for((int) L_, 8), k_, (unsigned) T);
                moe_down_slot_mxfp4_dp4a_kernel<<<dn_grid, 256, 0, st>>>(
                    l.ffn_down_exps.d, nullptr, l.ffn_down_exps.expert_stride,
                    (int) fx_loc, (int) L_, w.router_ids, w.router_wts,
                    (int) k_, w.xq, w.xd, w.buf_a);
            } else {
                const dim3 dn_grid((unsigned) grid_for((int) L_, 4), k_, (unsigned) T);
                moe_down_slot_mxfp4_kernel<<<dn_grid, 128, 0, st>>>(
                    l.ffn_down_exps.d, nullptr, l.ffn_down_exps.expert_stride,
                    (int) fx_loc, (int) L_, w.router_ids, w.router_wts,
                    (int) k_, w.exp_up, w.buf_a);
            }
        }
        NCCK(cudaGetLastError());
        moe_down_reduce_kernel<<<dim3((unsigned) grid_for((int) L_, 256), (unsigned) T, 1), 256, 0, st>>>(
            w.buf_a, w.routed, (int) L_, (int) k_);
        NCCK(cudaGetLastError());
        launch_gemm(w, l.ffn_up_shexp, w.ffn_in, (int) E_, w.buf_a, (int) fx_loc, T, false, st, /*relu2=*/true);
        launch_gemm(w, l.ffn_down_shexp, w.buf_a, (int) fx_loc, w.ffn_out, (int) E_, T, false, st);
    }

    uint32_t run_mtp_batch_tp_impl(SeqGpu & st, const int32_t * tokens, const float * embd, int64_t pos0, int T,
                                   int h_src_mode, bool want_h_out, bool want_logits, bool want_top,
                                   bool use_sel, bool use_d_pos0) {
        uint32_t sync_off = 0;
        const bool use_dma_ar = (!ar_p2p_ && ar_f16_ && !use_d_pos0 && T >= 32 && ar_pool_ != nullptr);
        const int te  = T * (int) E_;
        const int tl  = T * (int) L_;
        const int te4 = te >> 2;
        const int tl4 = tl >> 2;
        const int e4  = (int) (E_ >> 2);
        // 1. Embed tokens on GPU 0 and broadcast w.x (T * E_ floats) to all TP devices
        if (use_dma_ar) {
            DevCtx & d0 = devs_[0];
            cudaSetDevice(d0.runtime);
            if (embd) {
                NCCK(cudaMemcpyAsync(d0.ws.x, embd, (size_t) T * (size_t) E_ * sizeof(float),
                                     cudaMemcpyHostToDevice, d0.stream));
            } else {
                NCCK(cudaMemcpyAsync(d0.ws.d_tokens, tokens, (size_t) T * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, d0.stream));
                if (mtp_token_embd_.type == T_Q8_0) {
                    embed_tokens_q8_0_kernel<<<dim3((unsigned) grid_for((int) (E_ / 32), 256), (unsigned) T, 1), 256, 0, d0.stream>>>(
                        mtp_token_embd_.d, mtp_token_embd_.rb, d0.ws.d_tokens, d0.ws.x, (int) E_, 1);
                } else if (mtp_token_embd_.type == T_BF16) {
                    embed_tokens_bf16_kernel<<<dim3((unsigned) grid_for((int) E_, 256), (unsigned) T, 1), 256, 0, d0.stream>>>(
                        reinterpret_cast<const uint16_t *>(mtp_token_embd_.d), mtp_token_embd_.rb, d0.ws.d_tokens,
                        d0.ws.x, (int) E_, 1);
                } else {
                    embed_tokens_f32_kernel<<<dim3((unsigned) grid_for((int) E_, 256), (unsigned) T, 1), 256, 0, d0.stream>>>(
                        reinterpret_cast<const float *>(mtp_token_embd_.d), mtp_token_embd_.rb, d0.ws.d_tokens,
                        d0.ws.x, (int) E_, 1);
                }
            }
            NCCK(cudaMemcpyAsync(h_ar_out_, d0.ws.x, (size_t) te * sizeof(float), cudaMemcpyDeviceToHost, d0.stream));
            NCCK(cudaStreamSynchronize(d0.stream));
            for (int di = 1; di < tp_n_; ++di) {
                DevCtx & d = devs_[(size_t) di];
                cudaSetDevice(d.runtime);
                NCCK(cudaMemcpyAsync(d.ws.x, h_ar_out_, (size_t) te * sizeof(float), cudaMemcpyHostToDevice, d.stream));
            }
        } else {
            {
                DevCtx & d0 = devs_[0];
                cudaSetDevice(d0.runtime);
                if (embd) {
                    NCCK(cudaMemcpyAsync(d0.ws.x, embd, (size_t) T * (size_t) E_ * sizeof(float),
                                         cudaMemcpyHostToDevice, d0.stream));
                } else if (use_d_pos0 || T >= 32) {
                    if (!use_d_pos0) {
                        NCCK(cudaMemcpyAsync(d0.ws.d_tokens, tokens, (size_t) T * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, d0.stream));
                    }
                    if (mtp_token_embd_.type == T_Q8_0) {
                        embed_tokens_q8_0_kernel<<<dim3((unsigned) grid_for((int) (E_ / 32), 256), (unsigned) T, 1), 256, 0, d0.stream>>>(
                            mtp_token_embd_.d, mtp_token_embd_.rb, d0.ws.d_tokens, d0.ws.x, (int) E_, 1);
                    } else if (mtp_token_embd_.type == T_BF16) {
                        embed_tokens_bf16_kernel<<<dim3((unsigned) grid_for((int) E_, 256), (unsigned) T, 1), 256, 0, d0.stream>>>(
                            reinterpret_cast<const uint16_t *>(mtp_token_embd_.d), mtp_token_embd_.rb, d0.ws.d_tokens,
                            d0.ws.x, (int) E_, 1);
                    } else {
                        embed_tokens_f32_kernel<<<dim3((unsigned) grid_for((int) E_, 256), (unsigned) T, 1), 256, 0, d0.stream>>>(
                            reinterpret_cast<const float *>(mtp_token_embd_.d), mtp_token_embd_.rb, d0.ws.d_tokens,
                            d0.ws.x, (int) E_, 1);
                    }
                } else {
                    for (int t = 0; t < T; ++t) {
                        if (mtp_token_embd_.type == T_Q8_0) {
                            const uint8_t * row = mtp_token_embd_.d + (size_t) tokens[t] * mtp_token_embd_.rb;
                            embed_row_q8_0_kernel<<<grid_for((int) (E_ / 32), 256), 256, 0, d0.stream>>>(
                                row, d0.ws.x + (size_t) t * E_, (int) E_);
                        } else if (mtp_token_embd_.type == T_BF16) {
                            const uint16_t * row = reinterpret_cast<const uint16_t *>(mtp_token_embd_.d + (size_t) tokens[t] * mtp_token_embd_.rb);
                            embed_row_bf16_kernel<<<grid_for((int) E_, 256), 256, 0, d0.stream>>>(
                                row, d0.ws.x + (size_t) t * E_, (int) E_);
                        } else {
                            const float * row = reinterpret_cast<const float *>(mtp_token_embd_.d + (size_t) tokens[t] * mtp_token_embd_.rb);
                            embed_row_f32_kernel<<<grid_for((int) E_, 256), 256, 0, d0.stream>>>(
                                row, d0.ws.x + (size_t) t * E_, (int) E_);
                        }
                    }
                }
                tp_bcast_write_f4_kernel<<<1, 512, 0, d0.stream>>>(
                    d0.ws.x, d_ar_out_, d_ar_fout_, d0.ws.d_seq, sync_off, te4);
                NCCK(cudaGetLastError());
            }
            for (int di = 1; di < tp_n_; ++di) {
                DevCtx & d = devs_[(size_t) di];
                cudaSetDevice(d.runtime);
                tp_bcast_read_f4_kernel<<<1, 512, 0, d.stream>>>(
                    d_ar_out_, d.ws.x, d_ar_fout_, d.ws.d_seq, sync_off, te4);
                NCCK(cudaGetLastError());
            }
            ++sync_off;
        }

        // 2. Eh projection + attention across all TP GPUs
        for (int di = 0; di < tp_n_; ++di) {
            DevCtx & d = devs_[(size_t) di];
            LayerGpu & l = mtp_tp_[(size_t) di];
            Workspace & w = d.ws;
            cudaSetDevice(d.runtime);
            const float * h_in = (h_src_mode == 1) ? st.draft_h_tp[(size_t) di] : w.streams;
            launch_rmsnorm(w.x, l.nextn_enorm, w.ffn_in, (int) E_, T, d.stream);
            launch_rmsnorm(h_in, l.nextn_hnorm, w.mixer, (int) E_, T, d.stream);
            if (T > 1 && (E_ & 3u) == 0u) {
                concat2_batch_f4_kernel<<<dim3((unsigned) grid_for(e4, 256), (unsigned) T, 1u), 256, 0, d.stream>>>(
                    w.ffn_in, w.mixer, w.qkv, e4, T);
            } else {
                for (int t = 0; t < T; ++t) {
                    concat2_kernel<<<grid_for((int) E_, 256), 256, 0, d.stream>>>(
                        w.ffn_in + (size_t) t * E_, w.mixer + (size_t) t * E_, w.qkv + (size_t) t * (2 * E_), (int) E_);
                }
            }
            launch_gemm(w, l.nextn_eh_proj, w.qkv, (int) (2 * E_), w.final_mixed, (int) E_, T, false, d.stream);
            launch_rmsnorm(w.final_mixed, l.attn_norm, w.x, (int) E_, T, d.stream);
            if (l.ffn == ffn_kind::moe) {
                launch_rmsnorm(w.final_mixed, l.ffn_pre_exp_norm, w.shortcut, (int) E_, T, d.stream);
            }
            run_sparse_kv_tp_dev(di, l, st.mtp_kv_tp[(size_t) di], w, pos0, T, use_sel, use_d_pos0, d.stream);
            if (!use_dma_ar) {
                launch_tp_ar_kernel<3>(di, w, sync_off, w.mixer, te4, nullptr, 0, w.final_mixed, nullptr, nullptr, 0, 0, d.stream);
            }
            NCCK(cudaGetLastError());
        }
        if (use_dma_ar) {
            tp_allreduce_dma_host<3>(
                te4, 0, e4,
                [&](int di) { return devs_[(size_t) di].ws.mixer; },
                [&](int) -> float * { return nullptr; },
                [&](int di) { return devs_[(size_t) di].ws.final_mixed; },
                [&](int) -> const float * { return nullptr; },
                [&](int) -> const float * { return nullptr; });
        } else {
            ++sync_off;
        }

        // 3. MTP FFN across all TP GPUs
        if (mtp_tp_[0].ffn != ffn_kind::none) {
            const bool is_moe = (mtp_tp_[0].ffn == ffn_kind::moe);
            for (int di = 0; di < tp_n_; ++di) {
                DevCtx & d = devs_[(size_t) di];
                LayerGpu & l = mtp_tp_[(size_t) di];
                Workspace & w = d.ws;
                cudaSetDevice(d.runtime);
                launch_rmsnorm(w.final_mixed, l.ffn_norm, w.ffn_in, (int) E_, T, d.stream);
                if (!is_moe) {
                    const int w_loc = (int) l.ffn_up.n_out;
                    launch_gemm(w, l.ffn_up, w.ffn_in, (int) E_, w.buf_a, w_loc, T, false, d.stream, /*relu2=*/true);
                    launch_gemm(w, l.ffn_down, w.buf_a, w_loc, w.ffn_out, (int) E_, T, false, d.stream);
                    if (!use_dma_ar) {
                        launch_tp_ar_kernel<3>(di, w, sync_off, w.ffn_out, te4, nullptr, 0, w.final_mixed, nullptr, nullptr, 0, 0, d.stream);
                    }
                } else {
                    run_moe_tp_dev(di, l, w, T, d.stream);
                    if (!use_dma_ar) {
                        launch_tp_ar_kernel<2>(di, w, sync_off, w.routed, tl4, w.ffn_out, te4, nullptr, nullptr, nullptr, 0, 0, d.stream);
                        launch_rmsnorm(w.routed, l.ffn_routed_norm, w.routed_norm, (int) L_, T, d.stream);
                        launch_gemm(w, l.ffn_latent_up, w.routed_norm, (int) L_, w.routed_out, (int) E_, T, false, d.stream);
                        add_kernel<<<grid_for(te, 256), 256, 0, d.stream>>>(w.ffn_out, w.routed_out, te);
                        add_kernel<<<grid_for(te, 256), 256, 0, d.stream>>>(w.final_mixed, w.ffn_out, te);
                    }
                }
                NCCK(cudaGetLastError());
            }
            if (use_dma_ar) {
                if (!is_moe) {
                    tp_allreduce_dma_host<3>(
                        te4, 0, e4,
                        [&](int di) { return devs_[(size_t) di].ws.ffn_out; },
                        [&](int) -> float * { return nullptr; },
                        [&](int di) { return devs_[(size_t) di].ws.final_mixed; },
                        [&](int) -> const float * { return nullptr; },
                        [&](int) -> const float * { return nullptr; });
                } else {
                    tp_allreduce_dma_host<2>(
                        tl4, te4, e4,
                        [&](int di) { return devs_[(size_t) di].ws.routed; },
                        [&](int di) { return devs_[(size_t) di].ws.ffn_out; },
                        [&](int) -> float * { return nullptr; },
                        [&](int) -> const float * { return nullptr; },
                        [&](int) -> const float * { return nullptr; });
                    for (int di = 0; di < tp_n_; ++di) {
                        DevCtx & d = devs_[(size_t) di];
                        LayerGpu & l = mtp_tp_[(size_t) di];
                        Workspace & w = d.ws;
                        cudaSetDevice(d.runtime);
                        launch_rmsnorm(w.routed, l.ffn_routed_norm, w.routed_norm, (int) L_, T, d.stream);
                        launch_gemm(w, l.ffn_latent_up, w.routed_norm, (int) L_, w.routed_out, (int) E_, T, false, d.stream);
                        add_kernel<<<grid_for(te, 256), 256, 0, d.stream>>>(w.ffn_out, w.routed_out, te);
                        add_kernel<<<grid_for(te, 256), 256, 0, d.stream>>>(w.final_mixed, w.ffn_out, te);
                        NCCK(cudaGetLastError());
                    }
                }
            } else {
                ++sync_off;
            }
        }

        // 4. Final norm, save next draft_h (last row), and optional sharded lm_head (last row) + single-pass online draft_top
        for (int di = 0; di < tp_n_; ++di) {
            DevCtx & d = devs_[(size_t) di];
            LayerGpu & l = mtp_tp_[(size_t) di];
            Workspace & w = d.ws;
            cudaSetDevice(d.runtime);
            launch_rmsnorm(w.final_mixed, l.nextn_norm, w.hidden, (int) E_, T, d.stream);
            float * h_last = w.hidden + (size_t) (T - 1) * (size_t) E_;
            if (want_h_out) {
                NCCK(cudaMemcpyAsync(st.draft_h_tp[(size_t) di], h_last, (size_t) E_ * sizeof(float),
                                     cudaMemcpyDeviceToDevice, d.stream));
            }
            if (want_logits) {
                const DevMat & out_m = mtp_output_shared_ ? d.output_tp : mtp_output_tp_[(size_t) di];
                const int nv_loc = (int) d.sh.v_n;
                launch_gemm(w, out_m, h_last, (int) E_, w.logits, nv_loc, 1, false, d.stream);
                if (want_top) {
                    const int parts = std::min(256, std::max(1, (nv_loc + 255) / 256));
                    logits_online_part_kernel<<<parts, 256, 0, d.stream>>>(
                        w.logits, nv_loc, w.part_max, w.part_id, w.part_sum);
                    tp_online_local_kernel<<<1, 1, 0, d.stream>>>(
                        w.part_max, w.part_id, w.part_sum, parts, (int) d.sh.v0,
                        d.d_tp_v, d.d_tp_id, d.d_tp_sum, d.d_ar_f, w.d_seq, sync_off);
                }
            }
            NCCK(cudaGetLastError());
        }
        if (want_logits && want_top) {
            const uint32_t top_off = sync_off++;
            const TpArgmaxPtrs aptrs = tp_argmax_ptrs();
            cudaSetDevice(devs_[0].runtime);
            tp_online_draft_final_kernel<<<1, 32, 0, devs_[0].stream>>>(
                aptrs, devs_[0].ws.d_seq, top_off, d_draft_id_, d_draft_ptop_);
            NCCK(cudaGetLastError());
        }
        return sync_off;
    }

    void run_mtp_batch_tp(SeqGpu & st, const int32_t * tokens, int T, int h_src_mode, bool want_h_out,
                          bool want_logits, bool want_top, int32_t * best_id_out = nullptr,
                          float * p_top_out = nullptr, const float * embd = nullptr) {
        if (T <= 0) { return; }
        const int64_t pos0 = st.mtp_kv_tp[0].n;
#if defined(MAYA_USE_SYCL)
        const bool can_graph = false;
#else
#if defined(MAYA_USE_HIP)
        const bool graph_on = (env_flag("MAYA_NC_GRAPH") == 1);
#else
        const bool graph_on = (env_flag("MAYA_NC_GRAPH") != 0);
#endif
        const bool can_graph = graph_on && (embd == nullptr) && (T <= kVerifyWindow) &&
                               !(pos0 < (int64_t) topk_ && pos0 + T > (int64_t) topk_);
#endif
        const uint8_t use_sel = (pos0 + 1 > (int64_t) topk_) ? 1u : 0u;
        const uint8_t flag_k  = (uint8_t) ((h_src_mode & 1) | (want_h_out ? 2 : 0));
        const uint8_t mode_k  = (uint8_t) ((want_logits ? 1 : 0) | (want_top ? 2 : 0));
        if (can_graph) {
            TpGraphKey key{&st, T, use_sel, flag_k, mode_k};
            auto it = mtp_graphs_.find(key);
            if (it == mtp_graphs_.end()) {
                TpGraphEntry ent;
                std::vector<cudaGraph_t> graphs((size_t) tp_n_, nullptr);
                for (int di = 0; di < tp_n_; ++di) {
                    cudaSetDevice(devs_[(size_t) di].runtime);
                    NCCK(cudaStreamBeginCapture(devs_[(size_t) di].stream, cudaStreamCaptureModeRelaxed));
                }
                ent.n_syncs = run_mtp_batch_tp_impl(st, tokens, nullptr, pos0, T, h_src_mode, want_h_out,
                                                    want_logits, want_top, use_sel != 0, /*use_d_pos0=*/true);
                for (int di = 0; di < tp_n_; ++di) {
                    cudaSetDevice(devs_[(size_t) di].runtime);
                    NCCK(cudaStreamEndCapture(devs_[(size_t) di].stream, &graphs[(size_t) di]));
                    NCCK(cudaGraphInstantiate(&ent.execs[di], graphs[(size_t) di], 0));
                    NCCK(cudaGraphDestroy(graphs[(size_t) di]));
                }
                it = mtp_graphs_.emplace(key, ent).first;
            }
            const uint32_t seq_base = ar_seq_base_ + 1u;
            ar_seq_base_ += std::max<uint32_t>(1u, it->second.n_syncs);
            cudaSetDevice(devs_[0].runtime);
            NCCK(cudaMemcpyAsync(devs_[0].ws.d_tokens, tokens, (size_t) T * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, devs_[0].stream));
            for (int di = 0; di < tp_n_; ++di) {
                DevCtx & d = devs_[(size_t) di];
                cudaSetDevice(d.runtime);
                NCCK(cudaMemcpyAsync(d.ws.d_pos0, &pos0, sizeof(int64_t), cudaMemcpyHostToDevice, d.stream));
                NCCK(cudaMemcpyAsync(d.ws.d_seq, &seq_base, sizeof(uint32_t), cudaMemcpyHostToDevice, d.stream));
            }
            for (int di = 0; di < tp_n_; ++di) {
                DevCtx & d = devs_[(size_t) di];
                cudaSetDevice(d.runtime);
                NCCK(cudaGraphLaunch(it->second.execs[di], d.stream));
            }
            for (int di = 0; di < tp_n_; ++di) {
                cudaSetDevice(devs_[(size_t) di].runtime);
                NCCK(cudaStreamSynchronize(devs_[(size_t) di].stream));
            }
        } else {
            const uint32_t seq_base = ar_seq_base_ + 1u;
            for (int di = 0; di < tp_n_; ++di) {
                DevCtx & d = devs_[(size_t) di];
                cudaSetDevice(d.runtime);
                NCCK(cudaMemcpyAsync(d.ws.d_seq, &seq_base, sizeof(uint32_t), cudaMemcpyHostToDevice, d.stream));
            }
            const uint32_t used = run_mtp_batch_tp_impl(st, tokens, embd, pos0, T, h_src_mode, want_h_out,
                                                        want_logits, want_top, use_sel != 0, /*use_d_pos0=*/false);
            ar_seq_base_ += std::max<uint32_t>(1u, used);
            for (int di = 0; di < tp_n_; ++di) {
                cudaSetDevice(devs_[(size_t) di].runtime);
                NCCK(cudaStreamSynchronize(devs_[(size_t) di].stream));
            }
        }
        for (auto & kv : st.mtp_kv_tp) { kv.n = pos0 + T; }
        if (want_logits && want_top) {
            if (best_id_out) { *best_id_out = *h_draft_id_; }
            if (p_top_out)   { *p_top_out   = *h_draft_ptop_; }
        }
    }

    template <int MODE, typename Fx1, typename Fx2, typename Fdst, typename Fret, typename Fwf>
    void tp_allreduce_dma_host(int n1_f4, int n2_f4, int e4, Fx1 && x1_fn, Fx2 && x2_fn, Fdst && dst_fn,
                               Fret && ret_fn, Fwf && wfac_fn) {
        const int n4 = (MODE == 2) ? (n1_f4 + n2_f4) : n1_f4;
        static const bool use_i8 = (env_flag("MAYA_NC_PREFILL_AR_I8") != 0);
        if (use_i8 && (n4 & 63) == 0 && n4 >= 256) {
            // Full-duplex 4-slice pipelined block-256 INT8 DMA AllReduce:
            // D2H (slice s+1), CPU AVX2 sum (slice s), and H2D (slice s-1) overlap across PCIe simultaneously!
            const int n_blks = n4 >> 6;
            const int P = (n_blks >= 256) ? 4 : 1;
            const int8_t * h_q_ins[kMaxTpDevs];
            const float *  h_s_ins[kMaxTpDevs];
            int8_t * h_q_out = reinterpret_cast<int8_t *>(devs_[0].h_ar_dma_out);
            float *  h_s_out = devs_[0].h_ar_sc_out;
            const int pblk = std::min(1024, grid_for(n_blks, 8));
            for (int di = 0; di < tp_n_; ++di) {
                DevCtx & d = devs_[(size_t) di];
                cudaSetDevice(d.runtime);
                int8_t * h_q_in = reinterpret_cast<int8_t *>(d.h_ar_dma_in);
                h_q_ins[di] = h_q_in;
                h_s_ins[di] = d.h_ar_sc_in;
                pack_f32_to_i8_blk256_ar_kernel<MODE><<<pblk, 256, 0, d.stream>>>(
                    x1_fn(di), n1_f4, x2_fn(di), n2_f4,
                    reinterpret_cast<int8_t *>(d.ws.ar_dma_d), d.ws.ar_dma_sc_d);
                NCCK(cudaEventRecord(d.ev_pack, d.stream));
                NCCK(cudaStreamWaitEvent(d.copy_d2h_stream, d.ev_pack, 0));
                for (int s = 0; s < P; ++s) {
                    const int b0 = (s * n_blks) / P;
                    const int b1 = ((s + 1) * n_blks) / P;
                    const int bn = b1 - b0;
                    NCCK(cudaMemcpyAsync(h_q_in + (size_t) b0 * 256u,
                                         reinterpret_cast<const int8_t *>(d.ws.ar_dma_d) + (size_t) b0 * 256u,
                                         (size_t) bn * 256u, cudaMemcpyDeviceToHost, d.copy_d2h_stream));
                    NCCK(cudaMemcpyAsync(d.h_ar_sc_in + b0, d.ws.ar_dma_sc_d + b0,
                                         (size_t) bn * sizeof(float), cudaMemcpyDeviceToHost, d.copy_d2h_stream));
                    NCCK(cudaEventRecord(d.ev_d2h[s], d.copy_d2h_stream));
                }
                NCCK(cudaGetLastError());
            }
            for (int s = 0; s < P; ++s) {
                const int b0 = (s * n_blks) / P;
                const int b1 = ((s + 1) * n_blks) / P;
                const int bn = b1 - b0;
                for (int di = 0; di < tp_n_; ++di) {
                    cudaSetDevice(devs_[(size_t) di].runtime);
                    NCCK(cudaEventSynchronize(devs_[(size_t) di].ev_d2h[s]));
                }
                nc::i8_blk256_allreduce_sum_cpu(*ar_pool_, h_q_ins, h_s_ins, tp_n_,
                                                h_q_out, h_s_out, (size_t) b0, (size_t) bn);
                for (int di = 0; di < tp_n_; ++di) {
                    DevCtx & d = devs_[(size_t) di];
                    cudaSetDevice(d.runtime);
                    NCCK(cudaMemcpyAsync(reinterpret_cast<int8_t *>(d.ws.ar_dma_d) + (size_t) b0 * 256u,
                                         h_q_out + (size_t) b0 * 256u,
                                         (size_t) bn * 256u, cudaMemcpyHostToDevice, d.copy_h2d_stream));
                    NCCK(cudaMemcpyAsync(d.ws.ar_dma_sc_d + b0, h_s_out + b0,
                                         (size_t) bn * sizeof(float), cudaMemcpyHostToDevice, d.copy_h2d_stream));
                }
            }
            const int ublk = std::min(1024, grid_for(n4, 256));
            for (int di = 0; di < tp_n_; ++di) {
                DevCtx & d = devs_[(size_t) di];
                cudaSetDevice(d.runtime);
                NCCK(cudaEventRecord(d.ev_h2d_done, d.copy_h2d_stream));
                NCCK(cudaStreamWaitEvent(d.stream, d.ev_h2d_done, 0));
                unpack_i8_blk256_ar_kernel<MODE><<<ublk, 256, 0, d.stream>>>(
                    reinterpret_cast<const int8_t *>(d.ws.ar_dma_d), d.ws.ar_dma_sc_d,
                    x1_fn(di), n1_f4, x2_fn(di), n2_f4, dst_fn(di),
                    ret_fn(di), wfac_fn(di), e4, (int) S_);
                NCCK(cudaGetLastError());
            }
            return;
        }
        const size_t bytes = (size_t) n4 * sizeof(uint2);
        const uint16_t * h_ins[kMaxTpDevs];
        uint16_t * h_out = reinterpret_cast<uint16_t *>(devs_[0].h_ar_dma_out);
        const int blk = std::min(1024, grid_for(n4, 256));
        for (int di = 0; di < tp_n_; ++di) {
            DevCtx & d = devs_[(size_t) di];
            cudaSetDevice(d.runtime);
            uint16_t * h_in = reinterpret_cast<uint16_t *>(d.h_ar_dma_in);
            h_ins[di] = h_in;
            pack_f32_to_f16_ar_kernel<MODE><<<blk, 256, 0, d.stream>>>(
                x1_fn(di), n1_f4, x2_fn(di), n2_f4, d.ws.ar_dma_d);
            NCCK(cudaMemcpyAsync(h_in, d.ws.ar_dma_d, bytes, cudaMemcpyDeviceToHost, d.stream));
            NCCK(cudaGetLastError());
        }
        for (int di = 0; di < tp_n_; ++di) {
            cudaSetDevice(devs_[(size_t) di].runtime);
            NCCK(cudaStreamSynchronize(devs_[(size_t) di].stream));
        }
        nc::f16_allreduce_sum_cpu(*ar_pool_, h_ins, tp_n_, h_out, (size_t) n4 * 4u);
        for (int di = 0; di < tp_n_; ++di) {
            DevCtx & d = devs_[(size_t) di];
            cudaSetDevice(d.runtime);
            NCCK(cudaMemcpyAsync(d.ws.ar_dma_d, h_out, bytes, cudaMemcpyHostToDevice, d.stream));
            unpack_f16_ar_kernel<MODE><<<blk, 256, 0, d.stream>>>(
                d.ws.ar_dma_d, x1_fn(di), n1_f4, x2_fn(di), n2_f4, dst_fn(di),
                ret_fn(di), wfac_fn(di), e4, (int) S_);
            NCCK(cudaGetLastError());
        }
    }

    uint32_t run_tokens_batch_tp_impl(SeqGpu & st, const int32_t * tokens, const float * embd, int64_t pos0, int T,
                                      logits_mode lmode, bool want_argmax, bool save_vw,
                                      bool use_sel, bool use_d_pos0) {
        uint32_t sync_off = 0;
        const int n_streams_tot = T * (int) S_ * (int) E_;
        const int n_streams_f4  = n_streams_tot >> 2;
        const bool use_dma_ar   = (!ar_p2p_ && ar_f16_ && !use_d_pos0 && T >= 32 && ar_pool_ != nullptr);
        const int te  = T * (int) E_;
        const int tl  = T * (int) L_;
        const int te4 = te >> 2;
        const int tl4 = tl >> 2;
        const int e4  = (int) (E_ >> 2);
        // 1. Embed on GPU 0 and broadcast w.streams to all GPUs
        if (use_dma_ar) {
            DevCtx & d0 = devs_[0];
            cudaSetDevice(d0.runtime);
            if (embd) {
                NCCK(cudaMemcpyAsync(d0.ws.x, embd, (size_t) T * (size_t) E_ * sizeof(float),
                                     cudaMemcpyHostToDevice, d0.stream));
            } else {
                NCCK(cudaMemcpyAsync(d0.ws.d_tokens, tokens, (size_t) T * sizeof(int32_t),
                                     cudaMemcpyHostToDevice, d0.stream));
                if (token_embd_.type == T_Q8_0) {
                    embed_tokens_q8_0_kernel<<<dim3((unsigned) grid_for((int) (E_ / 32), 256), (unsigned) T, 1), 256, 0, d0.stream>>>(
                        token_embd_.d, token_embd_.rb, d0.ws.d_tokens, d0.ws.x, (int) E_, 1);
                } else if (token_embd_.type == T_BF16) {
                    embed_tokens_bf16_kernel<<<dim3((unsigned) grid_for((int) E_, 256), (unsigned) T, 1), 256, 0, d0.stream>>>(
                        reinterpret_cast<const uint16_t *>(token_embd_.d), token_embd_.rb, d0.ws.d_tokens,
                        d0.ws.x, (int) E_, 1);
                } else {
                    embed_tokens_f32_kernel<<<dim3((unsigned) grid_for((int) E_, 256), (unsigned) T, 1), 256, 0, d0.stream>>>(
                        reinterpret_cast<const float *>(token_embd_.d), token_embd_.rb, d0.ws.d_tokens,
                        d0.ws.x, (int) E_, 1);
                }
            }
            NCCK(cudaMemcpyAsync(h_ar_out_, d0.ws.x, (size_t) te * sizeof(float), cudaMemcpyDeviceToHost, d0.stream));
            NCCK(cudaStreamSynchronize(d0.stream));
            const int fblk = std::min(1024, grid_for(te4, 256));
            fanout_streams_f4_kernel<<<fblk, 256, 0, d0.stream>>>(d0.ws.x, d0.ws.streams, e4, (int) S_, T);
            for (int di = 1; di < tp_n_; ++di) {
                DevCtx & d = devs_[(size_t) di];
                cudaSetDevice(d.runtime);
                NCCK(cudaMemcpyAsync(d.ws.x, h_ar_out_, (size_t) te * sizeof(float), cudaMemcpyHostToDevice, d.stream));
                fanout_streams_f4_kernel<<<fblk, 256, 0, d.stream>>>(d.ws.x, d.ws.streams, e4, (int) S_, T);
                NCCK(cudaGetLastError());
            }
        } else {
            {
                DevCtx & d0 = devs_[0];
                cudaSetDevice(d0.runtime);
                if (embd) {
                    NCCK(cudaMemcpyAsync(d0.ws.x, embd, (size_t) T * (size_t) E_ * sizeof(float),
                                         cudaMemcpyHostToDevice, d0.stream));
                    embed_f32_rows_kernel<<<dim3((unsigned) grid_for((int) E_, 256), (unsigned) T, 1u), 256, 0, d0.stream>>>(
                        d0.ws.x, d0.ws.streams, (int) E_, (int) S_);
                } else if (use_d_pos0 || T >= 32) {
                    if (!use_d_pos0) {
                        NCCK(cudaMemcpyAsync(d0.ws.d_tokens, tokens, (size_t) T * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, d0.stream));
                    }
                    if (token_embd_.type == T_Q8_0) {
                        embed_tokens_q8_0_kernel<<<dim3((unsigned) grid_for((int) (E_ / 32), 256), (unsigned) T, 1), 256, 0, d0.stream>>>(
                            token_embd_.d, token_embd_.rb, d0.ws.d_tokens, d0.ws.streams, (int) E_, (int) S_);
                    } else if (token_embd_.type == T_BF16) {
                        embed_tokens_bf16_kernel<<<dim3((unsigned) grid_for((int) E_, 256), (unsigned) T, 1), 256, 0, d0.stream>>>(
                            reinterpret_cast<const uint16_t *>(token_embd_.d), token_embd_.rb, d0.ws.d_tokens,
                            d0.ws.streams, (int) E_, (int) S_);
                    } else {
                        embed_tokens_f32_kernel<<<dim3((unsigned) grid_for((int) E_, 256), (unsigned) T, 1), 256, 0, d0.stream>>>(
                            reinterpret_cast<const float *>(token_embd_.d), token_embd_.rb, d0.ws.d_tokens,
                            d0.ws.streams, (int) E_, (int) S_);
                    }
                } else {
                    for (int t = 0; t < T; ++t) {
                        float * dst = d0.ws.streams + (size_t) t * S_ * E_;
                        if (token_embd_.type == T_Q8_0) {
                            const uint8_t * row = token_embd_.d + (size_t) tokens[t] * token_embd_.rb;
                            embed_q8_0_kernel<<<grid_for((int) (E_ / 32), 256), 256, 0, d0.stream>>>(row, dst, (int) E_, (int) S_);
                        } else if (token_embd_.type == T_BF16) {
                            const uint16_t * row = reinterpret_cast<const uint16_t *>(token_embd_.d + (size_t) tokens[t] * token_embd_.rb);
                            embed_bf16_kernel<<<grid_for((int) E_, 256), 256, 0, d0.stream>>>(row, dst, (int) E_, (int) S_);
                        } else {
                            const float * row = reinterpret_cast<const float *>(token_embd_.d + (size_t) tokens[t] * token_embd_.rb);
                            embed_f32_kernel<<<grid_for((int) E_, 256), 256, 0, d0.stream>>>(row, dst, (int) E_, (int) S_);
                        }
                    }
                }
                tp_bcast_write_f4_kernel<<<1, 512, 0, d0.stream>>>(
                    d0.ws.streams, d_ar_out_, d_ar_fout_, d0.ws.d_seq, sync_off, n_streams_f4);
                NCCK(cudaGetLastError());
            }
            for (int di = 1; di < tp_n_; ++di) {
                DevCtx & d = devs_[(size_t) di];
                cudaSetDevice(d.runtime);
                tp_bcast_read_f4_kernel<<<1, 512, 0, d.stream>>>(
                    d_ar_out_, d.ws.streams, d_ar_fout_, d.ws.d_seq, sync_off, n_streams_f4);
                NCCK(cudaGetLastError());
            }
            ++sync_off;
        }

        // 2. Run all trunk layers in parallel across all N devices using fused RS/AG or DMA AllReduce
        for (uint32_t il = 0; il < n_layer_; ++il) {
            for (int di = 0; di < tp_n_; ++di) {
                DevCtx & d = devs_[(size_t) di];
                LayerGpu & l = layers_tp_[il][(size_t) di];
                Workspace & w = d.ws;
                cudaSetDevice(d.runtime);
                launch_wide_read(w, l.hc_attn_read, l.attn_norm, w.x, T, d.stream);
                if (l.ffn == ffn_kind::moe) {
                    launch_wide_read(w, l.hc_moe_read, l.ffn_pre_exp_norm, w.shortcut, T, d.stream);
                }
                if (l.mixer == mixer_kind::gdp) {
                    run_gdp_tp_dev(di, l, st, w, T, save_vw, d.stream);
                } else {
                    run_sparse_tp_dev(di, l, st, w, pos0, T, use_sel, use_d_pos0, d.stream);
                }
                if (!use_dma_ar) {
                    launch_tp_ar_kernel<1>(di, w, sync_off, w.mixer, te4, nullptr, 0,
                                           w.streams, l.hc_attn_ret, l.hc_attn_write, e4, (int) S_, d.stream);
                }
                NCCK(cudaGetLastError());
            }
            if (use_dma_ar) {
                tp_allreduce_dma_host<1>(
                    te4, 0, e4,
                    [&](int di) { return devs_[(size_t) di].ws.mixer; },
                    [&](int) -> float * { return nullptr; },
                    [&](int di) { return devs_[(size_t) di].ws.streams; },
                    [&](int di) { return layers_tp_[il][(size_t) di].hc_attn_ret; },
                    [&](int di) { return layers_tp_[il][(size_t) di].hc_attn_write; });
            } else {
                ++sync_off;
            }

            if (layers_tp_[il][0].ffn != ffn_kind::none) {
                const bool is_moe = (layers_tp_[il][0].ffn == ffn_kind::moe);
                for (int di = 0; di < tp_n_; ++di) {
                    DevCtx & d = devs_[(size_t) di];
                    LayerGpu & l = layers_tp_[il][(size_t) di];
                    Workspace & w = d.ws;
                    cudaSetDevice(d.runtime);
                    launch_wide_read(w, l.hc_ffn_read, l.ffn_norm, w.ffn_in, T, d.stream);
                    if (!is_moe) {
                        const int w_loc = (int) l.ffn_up.n_out;
                        launch_gemm(w, l.ffn_up, w.ffn_in, (int) E_, w.buf_a, w_loc, T, false, d.stream, /*relu2=*/true);
                        launch_gemm(w, l.ffn_down, w.buf_a, w_loc, w.ffn_out, (int) E_, T, false, d.stream);
                        if (!use_dma_ar) {
                            launch_tp_ar_kernel<1>(di, w, sync_off, w.ffn_out, te4, nullptr, 0,
                                                   w.streams, l.hc_ffn_ret, l.hc_ffn_write, e4, (int) S_, d.stream);
                        }
                    } else {
                        run_moe_tp_dev(di, l, w, T, d.stream);
                        if (!use_dma_ar) {
                            launch_tp_ar_kernel<2>(di, w, sync_off, w.routed, tl4, w.ffn_out, te4,
                                                   nullptr, nullptr, nullptr, 0, 0, d.stream);
                            launch_rmsnorm(w.routed, l.ffn_routed_norm, w.routed_norm, (int) L_, T, d.stream);
                            launch_gemm(w, l.ffn_latent_up, w.routed_norm, (int) L_, w.routed_out, (int) E_, T, false, d.stream);
                            wide_write_add2_kernel<<<dim3((unsigned) grid_for(e4, 256), (unsigned) T, 1), 256, 0, d.stream>>>(
                                w.streams, w.ffn_out, w.routed_out, l.hc_ffn_ret, l.hc_ffn_write, e4, (int) S_);
                        }
                    }
                    NCCK(cudaGetLastError());
                }
                if (use_dma_ar) {
                    if (!is_moe) {
                        tp_allreduce_dma_host<1>(
                            te4, 0, e4,
                            [&](int di) { return devs_[(size_t) di].ws.ffn_out; },
                            [&](int) -> float * { return nullptr; },
                            [&](int di) { return devs_[(size_t) di].ws.streams; },
                            [&](int di) { return layers_tp_[il][(size_t) di].hc_ffn_ret; },
                            [&](int di) { return layers_tp_[il][(size_t) di].hc_ffn_write; });
                    } else {
                        tp_allreduce_dma_host<2>(
                            tl4, te4, e4,
                            [&](int di) { return devs_[(size_t) di].ws.routed; },
                            [&](int di) { return devs_[(size_t) di].ws.ffn_out; },
                            [&](int) -> float * { return nullptr; },
                            [&](int) -> const float * { return nullptr; },
                            [&](int) -> const float * { return nullptr; });
                        for (int di = 0; di < tp_n_; ++di) {
                            DevCtx & d = devs_[(size_t) di];
                            LayerGpu & l = layers_tp_[il][(size_t) di];
                            Workspace & w = d.ws;
                            cudaSetDevice(d.runtime);
                            launch_rmsnorm(w.routed, l.ffn_routed_norm, w.routed_norm, (int) L_, T, d.stream);
                            launch_gemm(w, l.ffn_latent_up, w.routed_norm, (int) L_, w.routed_out, (int) E_, T, false, d.stream);
                            wide_write_add2_kernel<<<dim3((unsigned) grid_for(e4, 256), (unsigned) T, 1), 256, 0, d.stream>>>(
                                w.streams, w.ffn_out, w.routed_out, l.hc_ffn_ret, l.hc_ffn_write, e4, (int) S_);
                            NCCK(cudaGetLastError());
                        }
                    }
                } else {
                    ++sync_off;
                }
            }
        }

        // 3. Head norm + MTP hidden save + sharded output_
        if (lmode != logits_mode::none || mtp_) {
            for (int di = 0; di < tp_n_; ++di) {
                DevCtx & d = devs_[(size_t) di];
                cudaSetDevice(d.runtime);
                launch_wide_read(d.ws, d.hc_head_read_tp, d.output_norm_tp, d.ws.hidden, T, d.stream);
                if (mtp_) {
                    if (save_vw && di < (int) vw_last_h_tp_.size() && vw_last_h_tp_[(size_t) di]) {
                        NCCK(cudaMemcpyAsync(vw_last_h_tp_[(size_t) di], d.ws.hidden, (size_t) T * E_ * sizeof(float),
                                             cudaMemcpyDeviceToDevice, d.stream));
                    }
                    NCCK(cudaMemcpyAsync(st.last_h_tp[(size_t) di], d.ws.hidden + (size_t) (T - 1) * E_,
                                         (size_t) E_ * sizeof(float), cudaMemcpyDeviceToDevice, d.stream));
                }
            }
            if (lmode == logits_mode::last || (lmode == logits_mode::all && T <= kVerifyWindow)) {
                const int T_out = (lmode == logits_mode::last) ? 1 : T;
                const size_t h_off = (lmode == logits_mode::last) ? (size_t) (T - 1) * (size_t) E_ : 0u;
                for (int di = 0; di < tp_n_; ++di) {
                    DevCtx & d = devs_[(size_t) di];
                    const int nv_loc = (int) d.sh.v_n;
                    const int parts = std::min(256, std::max(1, (nv_loc + 255) / 256));
                    cudaSetDevice(d.runtime);
                    launch_gemm(d.ws, d.output_tp, d.ws.hidden + h_off, (int) E_, d.ws.logits, nv_loc,
                                T_out, false, d.stream);
                    if (want_argmax) {
                        for (int j = 0; j < T_out; ++j) {
                            logits_max_part_kernel<<<parts, 256, 0, d.stream>>>(
                                d.ws.logits + (size_t) j * nv_loc, nv_loc, d.ws.part_max, d.ws.part_id);
                            const bool is_last = (j + 1 == T_out);
                            tp_logits_max_local_kernel<<<1, 1, 0, d.stream>>>(
                                d.ws.part_max, d.ws.part_id, parts, (int) d.sh.v0, d.d_tp_v, d.d_tp_id,
                                is_last ? d.d_ar_f : nullptr, is_last ? d.ws.d_seq : nullptr, sync_off, j);
                        }
                        NCCK(cudaGetLastError());
                    }
                }
                if (want_argmax) {
                    cudaSetDevice(devs_[0].runtime);
                    tp_argmax_final_kernel<<<1, 32, 0, devs_[0].stream>>>(
                        tp_argmax_ptrs(), devs_[0].ws.argmax_buf, devs_[0].ws.d_seq, sync_off, T_out);
                    NCCK(cudaGetLastError());
                    ++sync_off;
                }
            }
        }
        return sync_off;
    }

    void flush_mtp_tp(SeqGpu & st) {
        if (!tp_ || !mtp_ || st.mtp_pend_toks.empty()) { return; }
        const int k = (int) st.mtp_pend_toks.size();
        const int64_t kv_n0 = std::max<int64_t>(0, st.len - (int64_t) k - 1);
        for (int di = 0; di < tp_n_; ++di) {
            st.mtp_kv_tp[(size_t) di].n = kv_n0;
        }
        if (st.mtp_pend_from_pos0) {
            if (k > 1) {
                for (int di = 0; di < tp_n_; ++di) {
                    DevCtx & d = devs_[(size_t) di];
                    cudaSetDevice(d.runtime);
                    NCCK(cudaMemcpyAsync(d.ws.streams, vw_last_h_tp_[(size_t) di],
                                         (size_t) (k - 1) * E_ * sizeof(float),
                                         cudaMemcpyDeviceToDevice, d.stream));
                }
                run_mtp_batch_tp(st, st.mtp_pend_toks.data() + 1, k - 1, /*h_src_mode=*/0, false, false, false);
            }
        } else {
            for (int di = 0; di < tp_n_; ++di) {
                DevCtx & d = devs_[(size_t) di];
                cudaSetDevice(d.runtime);
                NCCK(cudaMemcpyAsync(d.ws.streams, st.prev_h_tp[(size_t) di], (size_t) E_ * sizeof(float),
                                     cudaMemcpyDeviceToDevice, d.stream));
                if (k > 1) {
                    NCCK(cudaMemcpyAsync(d.ws.streams + E_, vw_last_h_tp_[(size_t) di],
                                         (size_t) (k - 1) * E_ * sizeof(float),
                                         cudaMemcpyDeviceToDevice, d.stream));
                }
            }
            run_mtp_batch_tp(st, st.mtp_pend_toks.data(), k, /*h_src_mode=*/0, false, false, false);
        }
        st.mtp_pend_toks.clear();
        st.mtp_pend_from_pos0 = false;
    }

    bool extract_nucleus_rows(int n_rows, int32_t top_k, float top_p, float min_p,
                              std::vector<top_nucleus> & out, bool check_cover,
                              cudaStream_t st0 = 0) {
        out.clear();
#if defined(MAYA_USE_SYCL)
        (void) n_rows; (void) top_k; (void) top_p; (void) min_p; (void) check_cover; (void) st0;
        return false;
#else
        if (n_rows <= 0 || n_rows > kVerifyWindow) { return false; }
        const int nd = tp_ ? tp_n_ : 1;
        // Pass 1: per-row non-finite check + shard max across all active devices.
        for (int di = 0; di < nd; ++di) {
            DevCtx & d = devs_[(size_t) di];
            Workspace & w = d.ws;
            const cudaStream_t st = tp_ ? d.stream : st0;
            const int nv_loc = tp_ ? (int) d.sh.v_n : (int) m_.hp.n_vocab;
            const int parts  = std::min(256, std::max(1, (nv_loc + 255) / 256));
            cudaSetDevice(d.runtime);
            NCCK(cudaMemsetAsync(w.d_nf, 0, (size_t) n_rows * sizeof(uint32_t), st));
            for (int r = 0; r < n_rows; ++r) {
                const float * lptr = w.logits + (size_t) r * (size_t) nv_loc;
                logits_nf_max_part_kernel<<<parts, 256, 0, st>>>(lptr, nv_loc, w.part_max, w.d_nf + r);
                logits_nf_max_reduce_kernel<<<1, 1, 0, st>>>(
                    w.part_max, parts, w.d_nf + r, d.d_nuc_max + r, d.d_nuc_nf + r);
            }
            NCCK(cudaGetLastError());
        }
        for (int di = 0; di < nd; ++di) {
            const cudaStream_t st = tp_ ? devs_[(size_t) di].stream : st0;
            cudaSetDevice(devs_[(size_t) di].runtime);
            NCCK(cudaStreamSynchronize(st));
        }
        float lmax[kVerifyWindow];
        for (int r = 0; r < n_rows; ++r) {
            float mx = -3.402823466e+38f;
            for (int di = 0; di < nd; ++di) {
                if (devs_[(size_t) di].h_nuc_nf[r] != 0u) { return false; }
                const float v = devs_[(size_t) di].h_nuc_max[r];
                if (!std::isfinite(v)) { return false; }
                if (v > mx) { mx = v; }
            }
            lmax[r] = mx;
        }
        // Pass 2 + 3: exact Q40 total1 sum + 256-bin histogram + threshold + candidate gather into mapped host buffer.
        for (int di = 0; di < nd; ++di) {
            DevCtx & d = devs_[(size_t) di];
            Workspace & w = d.ws;
            const cudaStream_t st = tp_ ? d.stream : st0;
            const int nv_loc = tp_ ? (int) d.sh.v_n : (int) m_.hp.n_vocab;
            const int id_off = tp_ ? (int) d.sh.v0 : 0;
            const int parts  = std::min(256, std::max(1, (nv_loc + 255) / 256));
            cudaSetDevice(d.runtime);
            NCCK(cudaMemsetAsync(w.d_q40_sum, 0, (size_t) n_rows * sizeof(unsigned long long), st));
            for (int r = 0; r < n_rows; ++r) {
                const float * lptr = w.logits + (size_t) r * (size_t) nv_loc;
                logits_q40_hist_kernel<<<parts, 256, 0, st>>>(
                    lptr, nv_loc, lmax[r], w.d_q40_sum + r, w.d_nuc_hist + (size_t) r * 256u);
                logits_hist_thresh_kernel<<<1, 1, 0, st>>>(
                    w.d_nuc_hist + (size_t) r * 256u, top_nucleus::kMax, w.d_nuc_thresh + r, w.d_nuc_cnt + r);
                logits_q40_collect_kernel<<<parts, 256, 0, st>>>(
                    lptr, nv_loc, id_off, lmax[r], w.d_nuc_thresh + r,
                    d.d_nuc_cands + (size_t) r * (size_t) kNucCandCap, w.d_nuc_cnt + r);
                logits_q40_copy_meta_kernel<<<1, 1, 0, st>>>(
                    w.d_q40_sum + r, w.d_nuc_cnt + r, d.d_nuc_q40 + r, d.d_nuc_cnt + r);
            }
            NCCK(cudaGetLastError());
        }
        for (int di = 0; di < nd; ++di) {
            const cudaStream_t st = tp_ ? devs_[(size_t) di].stream : st0;
            cudaSetDevice(devs_[(size_t) di].runtime);
            NCCK(cudaStreamSynchronize(st));
        }
        std::vector<top_logit> merged;
        merged.reserve((size_t) nd * 128u);
        out.resize((size_t) n_rows);
        for (int r = 0; r < n_rows; ++r) {
            uint64_t total1 = 0ull;
            merged.clear();
            for (int di = 0; di < nd; ++di) {
                const DevCtx & d = devs_[(size_t) di];
                const uint32_t cnt = d.h_nuc_cnt[r];
                if (cnt > (uint32_t) kNucCandCap) {
                    out.clear();
                    return false;
                }
                total1 += d.h_nuc_q40[r];
                const top_logit * base = d.h_nuc_cands + (size_t) r * (size_t) kNucCandCap;
                merged.insert(merged.end(), base, base + cnt);
            }
            const int keep = std::min<int>((int) merged.size(), top_nucleus::kMax);
            if (keep <= 0 || total1 == 0ull) {
                out.clear();
                return false;
            }
            std::partial_sort(merged.begin(), merged.begin() + keep, merged.end(),
                              [](const top_logit & a, const top_logit & b) {
                                  return a.v > b.v || (a.v == b.v && a.id < b.id);
                              });
            top_nucleus & tn = out[(size_t) r];
            tn.lmax   = lmax[r];
            tn.total1 = total1;
            tn.n      = keep;
            tn.ok     = true;
            for (int j = 0; j < keep; ++j) { tn.top[j] = merged[(size_t) j]; }
            if (check_cover && !sampler::nucleus_covers(tn, top_k, top_p, min_p, (int32_t) m_.hp.n_vocab)) {
                out.clear();
                return false;
            }
        }
        return true;
#endif
    }

    void run_tokens_batch_tp(SeqGpu & st, const int32_t * tokens, const float * embd, int T, logits_mode lmode,
                             std::vector<float> & logits_out, bool save_vw,
                             std::vector<int32_t> * argmax_out,
                             std::vector<top_nucleus> * nuc_out = nullptr,
                             int32_t nuc_top_k = 0, float nuc_top_p = 1.0f, float nuc_min_p = 0.0f) {
        if (mtp_) { flush_mtp_tp(st); }
        const int64_t pos0 = st.len;
        if (mtp_) {
            const int64_t mn = std::max<int64_t>(0, pos0 - 1);
            for (int di = 0; di < tp_n_; ++di) {
                cudaSetDevice(devs_[(size_t) di].runtime);
                st.mtp_kv_tp[(size_t) di].n = mn;
                if (pos0 > 0) {
                    NCCK(cudaMemcpyAsync(st.prev_h_tp[(size_t) di], st.last_h_tp[(size_t) di],
                                         (size_t) E_ * sizeof(float), cudaMemcpyDeviceToDevice,
                                         devs_[(size_t) di].stream));
                }
            }
        }
        const bool want_argmax = (argmax_out != nullptr);
#if defined(MAYA_USE_SYCL)
        const bool can_graph = false;
#else
#if defined(MAYA_USE_HIP)
        const bool graph_on = (env_flag("MAYA_NC_GRAPH") == 1);
#else
        const bool graph_on = (env_flag("MAYA_NC_GRAPH") != 0);
#endif
        const bool can_graph = graph_on && (embd == nullptr) && (T <= kVerifyWindow) &&
                               !(pos0 < (int64_t) topk_ && pos0 + T > (int64_t) topk_);
#endif
        const uint8_t use_sel = (pos0 + 1 > (int64_t) topk_) ? 1u : 0u;
        const uint8_t mode_k = (lmode == logits_mode::none) ? 0u
                             : (lmode == logits_mode::last ? (want_argmax ? 1u : 2u)
                                                           : (want_argmax ? 3u : 4u));
        if (can_graph) {
            TpGraphKey key{&st, T, use_sel, save_vw ? (uint8_t) 1 : (uint8_t) 0, mode_k};
            auto it = tp_graphs_.find(key);
            if (it == tp_graphs_.end()) {
                TpGraphEntry ent;
                std::vector<cudaGraph_t> graphs((size_t) tp_n_, nullptr);
                for (int di = 0; di < tp_n_; ++di) {
                    cudaSetDevice(devs_[(size_t) di].runtime);
                    NCCK(cudaStreamBeginCapture(devs_[(size_t) di].stream, cudaStreamCaptureModeRelaxed));
                }
                ent.n_syncs = run_tokens_batch_tp_impl(st, tokens, nullptr, pos0, T, lmode, want_argmax, save_vw,
                                                       use_sel != 0, /*use_d_pos0=*/true);
                for (int di = 0; di < tp_n_; ++di) {
                    cudaSetDevice(devs_[(size_t) di].runtime);
                    NCCK(cudaStreamEndCapture(devs_[(size_t) di].stream, &graphs[(size_t) di]));
                    NCCK(cudaGraphInstantiate(&ent.execs[di], graphs[(size_t) di], 0));
                    NCCK(cudaGraphDestroy(graphs[(size_t) di]));
                }
                it = tp_graphs_.emplace(key, ent).first;
            }
            const uint32_t seq_base = ar_seq_base_ + 1u;
            ar_seq_base_ += std::max<uint32_t>(1u, it->second.n_syncs);
            cudaSetDevice(devs_[0].runtime);
            NCCK(cudaMemcpyAsync(devs_[0].ws.d_tokens, tokens, (size_t) T * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, devs_[0].stream));
            for (int di = 0; di < tp_n_; ++di) {
                DevCtx & d = devs_[(size_t) di];
                cudaSetDevice(d.runtime);
                NCCK(cudaMemcpyAsync(d.ws.d_pos0, &pos0, sizeof(int64_t), cudaMemcpyHostToDevice, d.stream));
                NCCK(cudaMemcpyAsync(d.ws.d_seq, &seq_base, sizeof(uint32_t), cudaMemcpyHostToDevice, d.stream));
            }
            for (int di = 0; di < tp_n_; ++di) {
                DevCtx & d = devs_[(size_t) di];
                cudaSetDevice(d.runtime);
                NCCK(cudaGraphLaunch(it->second.execs[di], d.stream));
            }
            for (int di = 0; di < tp_n_; ++di) {
                cudaSetDevice(devs_[(size_t) di].runtime);
                NCCK(cudaStreamSynchronize(devs_[(size_t) di].stream));
            }
        } else {
            const uint32_t seq_base = ar_seq_base_ + 1u;
            for (int di = 0; di < tp_n_; ++di) {
                DevCtx & d = devs_[(size_t) di];
                cudaSetDevice(d.runtime);
                NCCK(cudaMemcpyAsync(d.ws.d_seq, &seq_base, sizeof(uint32_t), cudaMemcpyHostToDevice, d.stream));
            }
            const uint32_t used = run_tokens_batch_tp_impl(st, tokens, embd, pos0, T, lmode, want_argmax, save_vw,
                                                           use_sel != 0, /*use_d_pos0=*/false);
            ar_seq_base_ += std::max<uint32_t>(1u, used);
            for (int di = 0; di < tp_n_; ++di) {
                cudaSetDevice(devs_[(size_t) di].runtime);
                NCCK(cudaStreamSynchronize(devs_[(size_t) di].stream));
            }
        }
        for (auto & kv : st.kv) { kv.n = pos0 + T; }
        st.len = pos0 + T;

        if (lmode == logits_mode::last) {
            if (want_argmax) {
                int32_t id = -1;
                cudaSetDevice(devs_[0].runtime);
                NCCK(cudaMemcpy(&id, devs_[0].ws.argmax_buf, sizeof(int32_t), cudaMemcpyDeviceToHost));
                argmax_out->assign(1, id);
            } else if (nuc_out && extract_nucleus_rows(1, nuc_top_k, nuc_top_p, nuc_min_p, *nuc_out, true)) {
                logits_out.clear();
            } else {
                logits_out.resize((size_t) m_.hp.n_vocab);
                for (int di = 0; di < tp_n_; ++di) {
                    const TpShard & sh = devs_[(size_t) di].sh;
                    cudaSetDevice(devs_[(size_t) di].runtime);
                    NCCK(cudaMemcpy(logits_out.data() + (size_t) sh.v0,
                                    devs_[(size_t) di].ws.logits, (size_t) sh.v_n * sizeof(float),
                                    cudaMemcpyDeviceToHost));
                }
            }
        } else if (lmode == logits_mode::all) {
            const int nv = (int) m_.hp.n_vocab;
            if (want_argmax) {
                if (T <= kVerifyWindow) {
                    argmax_out->resize((size_t) T);
                    cudaSetDevice(devs_[0].runtime);
                    NCCK(cudaMemcpy(argmax_out->data(), devs_[0].ws.argmax_buf, (size_t) T * sizeof(int32_t),
                                    cudaMemcpyDeviceToHost));
                } else {
                    argmax_out->clear();
                    argmax_out->reserve((size_t) T);
                    for (int t0 = 0; t0 < T; t0 += kVerifyWindow) {
                        const int b = std::min(kVerifyWindow, T - t0);
                        const uint32_t seq_base = ++ar_seq_base_;
                        for (int di = 0; di < tp_n_; ++di) {
                            DevCtx & d = devs_[(size_t) di];
                            const int nv_loc = (int) d.sh.v_n;
                            const int parts = std::min(256, std::max(1, (nv_loc + 255) / 256));
                            cudaSetDevice(d.runtime);
                            NCCK(cudaMemcpyAsync(d.ws.d_seq, &seq_base, sizeof(uint32_t), cudaMemcpyHostToDevice, d.stream));
                            launch_gemm(d.ws, d.output_tp, d.ws.hidden + (size_t) t0 * E_, (int) E_,
                                        d.ws.logits, nv_loc, b, false, d.stream);
                            for (int j = 0; j < b; ++j) {
                                logits_max_part_kernel<<<parts, 256, 0, d.stream>>>(
                                    d.ws.logits + (size_t) j * nv_loc, nv_loc, d.ws.part_max, d.ws.part_id);
                                const bool is_last = (j + 1 == b);
                                tp_logits_max_local_kernel<<<1, 1, 0, d.stream>>>(
                                    d.ws.part_max, d.ws.part_id, parts, (int) d.sh.v0, d.d_tp_v, d.d_tp_id,
                                    is_last ? d.d_ar_f : nullptr, is_last ? d.ws.d_seq : nullptr, 0u, j);
                            }
                        }
                        cudaSetDevice(devs_[0].runtime);
                        tp_argmax_final_kernel<<<1, 32, 0, devs_[0].stream>>>(
                            tp_argmax_ptrs(), devs_[0].ws.argmax_buf, devs_[0].ws.d_seq, 0u, b);
                        for (int di = 0; di < tp_n_; ++di) {
                            cudaSetDevice(devs_[(size_t) di].runtime);
                            NCCK(cudaStreamSynchronize(devs_[(size_t) di].stream));
                        }
                        std::vector<int32_t> chunk((size_t) b);
                        cudaSetDevice(devs_[0].runtime);
                        NCCK(cudaMemcpy(chunk.data(), devs_[0].ws.argmax_buf, (size_t) b * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost));
                        argmax_out->insert(argmax_out->end(), chunk.begin(), chunk.end());
                    }
                }
            } else if (nuc_out && T <= kVerifyWindow &&
                       extract_nucleus_rows(T, nuc_top_k, nuc_top_p, nuc_min_p, *nuc_out, true)) {
                logits_out.clear();
            } else {
                logits_out.resize((size_t) T * (size_t) nv);
                if (T <= kVerifyWindow) {
                    for (int di = 0; di < tp_n_; ++di) {
                        const TpShard & sh = devs_[(size_t) di].sh;
                        cudaSetDevice(devs_[(size_t) di].runtime);
                        for (int j = 0; j < T; ++j) {
                            NCCK(cudaMemcpy(logits_out.data() + (size_t) j * nv + (size_t) sh.v0,
                                            devs_[(size_t) di].ws.logits + (size_t) j * sh.v_n,
                                            (size_t) sh.v_n * sizeof(float), cudaMemcpyDeviceToHost));
                        }
                    }
                } else {
                    for (int t0 = 0; t0 < T; t0 += kVerifyWindow) {
                        const int b = std::min(kVerifyWindow, T - t0);
                        for (int di = 0; di < tp_n_; ++di) {
                            DevCtx & d = devs_[(size_t) di];
                            const TpShard & sh = d.sh;
                            cudaSetDevice(d.runtime);
                            launch_gemm(d.ws, d.output_tp, d.ws.hidden + (size_t) t0 * E_, (int) E_,
                                        d.ws.logits, (int) sh.v_n, b, false, d.stream);
                            NCCK(cudaStreamSynchronize(d.stream));
                            for (int j = 0; j < b; ++j) {
                                NCCK(cudaMemcpy(logits_out.data() + (size_t) (t0 + j) * nv + (size_t) sh.v0,
                                                d.ws.logits + (size_t) j * sh.v_n,
                                                (size_t) sh.v_n * sizeof(float), cudaMemcpyDeviceToHost));
                            }
                        }
                    }
                }
            }
        }
        if (mtp_) {
            if (save_vw && embd == nullptr && T <= kVerifyWindow) {
                st.mtp_pend_toks.assign(tokens, tokens + T);
                st.mtp_pend_from_pos0 = (pos0 == 0);
            } else if (pos0 == 0) {
                if (T > 1) {
                    for (int di = 0; di < tp_n_; ++di) {
                        DevCtx & d = devs_[(size_t) di];
                        cudaSetDevice(d.runtime);
                        NCCK(cudaMemcpyAsync(d.ws.streams, d.ws.hidden, (size_t) (T - 1) * E_ * sizeof(float),
                                             cudaMemcpyDeviceToDevice, d.stream));
                    }
                    run_mtp_batch_tp(st, tokens ? tokens + 1 : nullptr, T - 1, /*h_src_mode=*/0, false, false, false,
                                     nullptr, nullptr, embd ? embd + E_ : nullptr);
                }
            } else {
                for (int di = 0; di < tp_n_; ++di) {
                    DevCtx & d = devs_[(size_t) di];
                    cudaSetDevice(d.runtime);
                    NCCK(cudaMemcpyAsync(d.ws.streams, st.prev_h_tp[(size_t) di], (size_t) E_ * sizeof(float),
                                         cudaMemcpyDeviceToDevice, d.stream));
                    if (T > 1) {
                        NCCK(cudaMemcpyAsync(d.ws.streams + E_, d.ws.hidden, (size_t) (T - 1) * E_ * sizeof(float),
                                             cudaMemcpyDeviceToDevice, d.stream));
                    }
                }
                run_mtp_batch_tp(st, tokens, T, /*h_src_mode=*/0, false, false, false, nullptr, nullptr, embd);
            }
        }
    }

    void run_pipe_head_ops(SeqGpu & st, int T, logits_mode lmode, bool want_argmax, bool save_vw, cudaStream_t s0) {
        DevCtx & d = devs_[0];
        launch_wide_read(d.ws, hc_head_read_, output_norm_, d.ws.hidden, T, s0);
        if (save_vw && vw_last_h_) {
            NCCK(cudaMemcpyAsync(vw_last_h_, d.ws.hidden, (size_t) T * E_ * sizeof(float),
                                 cudaMemcpyDeviceToDevice, s0));
        }
        if (mtp_) {
            NCCK(cudaMemcpyAsync(st.last_h, d.ws.hidden + (size_t) (T - 1) * E_, (size_t) E_ * sizeof(float),
                                 cudaMemcpyDeviceToDevice, s0));
        }
        if (lmode == logits_mode::last) {
            launch_gemv(output_, d.ws.hidden + (size_t) (T - 1) * E_, d.ws.logits, -1, &d.ws, false, s0);
            if (want_argmax) {
                const int nv = (int) m_.hp.n_vocab;
                const int parts = std::min(256, std::max(1, (nv + 255) / 256));
                logits_max_part_kernel<<<parts, 256, 0, s0>>>(d.ws.logits, nv, d.ws.part_max, d.ws.part_id);
                logits_sumexp_part_kernel<<<1, 256, 0, s0>>>(
                    d.ws.logits, 0, d.ws.part_max, d.ws.part_id, parts, d.ws.mx_scalar, d.ws.argmax_buf, d.ws.part_sum);
                NCCK(cudaGetLastError());
            }
        } else if (lmode == logits_mode::all && T <= kVerifyWindow) {
            const int nv = (int) m_.hp.n_vocab;
            launch_gemm(d.ws, output_, d.ws.hidden, (int) E_, d.ws.logits, nv, T, false, s0);
            if (want_argmax) {
                const int parts = std::min(256, std::max(1, (nv + 255) / 256));
                for (int j = 0; j < T; ++j) {
                    logits_max_part_kernel<<<parts, 256, 0, s0>>>(
                        d.ws.logits + (size_t) j * nv, nv, d.ws.part_max, d.ws.part_id);
                    logits_sumexp_part_kernel<<<1, 256, 0, s0>>>(
                        d.ws.logits + (size_t) j * nv, 0, d.ws.part_max, d.ws.part_id, parts,
                        d.ws.mx_scalar, d.ws.argmax_buf + j, d.ws.part_sum);
                }
                NCCK(cudaGetLastError());
            }
        }
    }

    void run_tokens_batch(SeqGpu & st, const int32_t * tokens, const float * embd, int T, logits_mode lmode,
                          std::vector<float> & logits_out, bool save_vw,
                          std::vector<int32_t> * argmax_out,
                          std::vector<top_nucleus> * nuc_out = nullptr,
                          int32_t nuc_top_k = 0, float nuc_top_p = 1.0f, float nuc_min_p = 0.0f) {
        if (T <= 0) { return; }
        if (tp_) {
            run_tokens_batch_tp(st, tokens, embd, T, lmode, logits_out, save_vw, argmax_out,
                                nuc_out, nuc_top_k, nuc_top_p, nuc_min_p);
            return;
        }
        const int64_t pos0 = st.len;
        const cudaStream_t st0 = mixed_helper_ ? devs_[0].stream : 0;
        const bool want_argmax = (argmax_out != nullptr);
#if defined(MAYA_USE_SYCL)
        const bool graph_on = false;
#elif defined(MAYA_USE_HIP)
        const bool graph_on = (env_flag("MAYA_NC_GRAPH") == 1);
#else
        const bool graph_on = (env_flag("MAYA_NC_GRAPH") != 0);
#endif
        const bool can_graph = graph_on && (embd == nullptr) && (!any_ssd_) && !(any_ram_ && cpu_moe_) && (!mixed_helper_) &&
                               (!token_embd_on_host_) && (!use_vram_stage_) &&
#if defined(MAYA_USE_HIP)
                               (!promote_enabled_) && (devs_[0].sdma_slots == 0) &&
#endif
                               (T <= kVerifyWindow) &&
                               !(pos0 < (int64_t) topk_ && pos0 + T > (int64_t) topk_);
        const bool use_pipe_graph = can_graph && !pipe_segs_.empty() && pipe_segs_[0].di == 0;
        if (use_pipe_graph) {
            // Drain any asynchronous legacy stream-0 work (prefill, MTP catch-up, restore) before non-blocking graph launch.
            for (size_t di = 0; di < devs_.size(); ++di) {
                cudaSetDevice(devs_[di].runtime);
                NCCK(cudaStreamSynchronize(0));
            }
        }
        if (mtp_) {
            cudaSetDevice(devs_[0].runtime);
            st.mtp_kv.n = std::max<int64_t>(0, pos0 - 1);
            if (pos0 > 0) {
                const cudaStream_t prev_st = use_pipe_graph ? devs_[0].stream : st0;
                NCCK(cudaMemcpyAsync(st.prev_h, st.last_h, (size_t) E_ * sizeof(float), cudaMemcpyDeviceToDevice, prev_st));
            }
        }
        const uint8_t use_sel = (pos0 + 1 > (int64_t) topk_) ? 1u : 0u;
        const uint8_t mode_k = (lmode == logits_mode::none) ? 0u
                             : (lmode == logits_mode::last ? (want_argmax ? 1u : 2u)
                                                           : (want_argmax ? 3u : 4u));
        const size_t stream_bytes = (size_t) T * S_ * E_ * sizeof(float);
        bool used_graph_head = false;
        int cur_di = 0;
        if (use_pipe_graph) {
            TpGraphKey key{&st, T, use_sel, save_vw ? (uint8_t) 1 : (uint8_t) 0, mode_k};
            auto it = pipe_graphs_.find(key);
            const bool need_head = (lmode != logits_mode::none || mtp_);
            const bool fuse_head = need_head && (pipe_segs_.back().di == 0);
            if (it == pipe_graphs_.end()) {
                PipeGraphEntry ent;
                ent.execs.resize(pipe_segs_.size(), nullptr);
                for (size_t si = 0; si < pipe_segs_.size(); ++si) {
                    const PipeSeg & seg = pipe_segs_[si];
                    DevCtx & d = devs_[(size_t) seg.di];
                    cudaSetDevice(d.runtime);
                    cudaGraph_t gr = nullptr;
                    NCCK(cudaStreamBeginCapture(d.stream, cudaStreamCaptureModeRelaxed));
                    if (si == 0) {
                        if (token_embd_.type == T_Q8_0) {
                            embed_tokens_q8_0_kernel<<<dim3((unsigned) grid_for((int) (E_ / 32), 256), (unsigned) T, 1), 256, 0, d.stream>>>(
                                token_embd_.d, token_embd_.rb, d.ws.d_tokens, d.ws.streams, (int) E_, (int) S_);
                        } else if (token_embd_.type == T_BF16) {
                            embed_tokens_bf16_kernel<<<dim3((unsigned) grid_for((int) E_, 256), (unsigned) T, 1), 256, 0, d.stream>>>(
                                reinterpret_cast<const uint16_t *>(token_embd_.d), token_embd_.rb, d.ws.d_tokens,
                                d.ws.streams, (int) E_, (int) S_);
                        } else {
                            embed_tokens_f32_kernel<<<dim3((unsigned) grid_for((int) E_, 256), (unsigned) T, 1), 256, 0, d.stream>>>(
                                reinterpret_cast<const float *>(token_embd_.d), token_embd_.rb, d.ws.d_tokens,
                                d.ws.streams, (int) E_, (int) S_);
                        }
                    }
                    for (uint32_t il = seg.il0; il < seg.il1; ++il) {
                        run_layer(layers_[il], st, d.ws, pos0, T, save_vw, d.stream, use_sel != 0, /*use_d_pos0=*/true);
                    }
                    if (si + 1 == pipe_segs_.size() && fuse_head) {
                        run_pipe_head_ops(st, T, lmode, want_argmax, save_vw, d.stream);
                    }
                    NCCK(cudaStreamEndCapture(d.stream, &gr));
                    NCCK(cudaGraphInstantiate(&ent.execs[si], gr, 0));
                    NCCK(cudaGraphDestroy(gr));
                }
                if (need_head && !fuse_head) {
                    DevCtx & d0 = devs_[0];
                    cudaSetDevice(d0.runtime);
                    cudaGraph_t gr = nullptr;
                    NCCK(cudaStreamBeginCapture(d0.stream, cudaStreamCaptureModeRelaxed));
                    run_pipe_head_ops(st, T, lmode, want_argmax, save_vw, d0.stream);
                    NCCK(cudaStreamEndCapture(d0.stream, &gr));
                    NCCK(cudaGraphInstantiate(&ent.head_exec, gr, 0));
                    NCCK(cudaGraphDestroy(gr));
                }
                it = pipe_graphs_.emplace(key, std::move(ent)).first;
            }
            cudaSetDevice(devs_[0].runtime);
            NCCK(cudaMemcpyAsync(devs_[0].ws.d_tokens, tokens, (size_t) T * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, devs_[0].stream));
            for (size_t di = 0; di < devs_.size(); ++di) {
                cudaSetDevice(devs_[di].runtime);
                NCCK(cudaMemcpyAsync(devs_[di].ws.d_pos0, &pos0, sizeof(int64_t),
                                     cudaMemcpyHostToDevice, devs_[di].stream));
            }
            for (size_t si = 0; si < pipe_segs_.size(); ++si) {
                const int di = pipe_segs_[si].di;
                DevCtx & d = devs_[(size_t) di];
                cudaSetDevice(d.runtime);
                if (si > 0) {
                    NCCK(cudaMemcpyAsync(d.ws.streams, h_streams_, stream_bytes, cudaMemcpyHostToDevice, d.stream));
                }
                NCCK(cudaGraphLaunch(it->second.execs[si], d.stream));
                NCCK(cudaStreamSynchronize(d.stream));
                if (si + 1 < pipe_segs_.size() || (need_head && !fuse_head)) {
                    NCCK(cudaMemcpyAsync(h_streams_, d.ws.streams, stream_bytes, cudaMemcpyDeviceToHost, d.stream));
                    NCCK(cudaStreamSynchronize(d.stream));
                }
            }
            if (need_head && !fuse_head) {
                DevCtx & d0 = devs_[0];
                cudaSetDevice(d0.runtime);
                NCCK(cudaMemcpyAsync(d0.ws.streams, h_streams_, stream_bytes, cudaMemcpyHostToDevice, d0.stream));
                NCCK(cudaGraphLaunch(it->second.head_exec, d0.stream));
                NCCK(cudaStreamSynchronize(d0.stream));
            }
            for (auto & kv : st.kv) { kv.n = pos0 + T; }
            st.len = pos0 + T;
            used_graph_head = true;
        } else {
            {
                DevCtx & d = devs_[0];
                cudaSetDevice(d.runtime);
                if (embd) {
                    NCCK(cudaMemcpyAsync(d.ws.x, embd, (size_t) T * (size_t) E_ * sizeof(float),
                                         cudaMemcpyHostToDevice, st0));
                    embed_f32_rows_kernel<<<dim3((unsigned) grid_for((int) E_, 256), (unsigned) T, 1u), 256, 0, st0>>>(
                        d.ws.x, d.ws.streams, (int) E_, (int) S_);
                } else {
                    for (int t = 0; t < T; ++t) {
                        float * dst = d.ws.streams + (size_t) t * S_ * E_;
                        const uint8_t * row_d = nullptr;
                        if (token_embd_on_host_) {
                            uint8_t * dst_r = d.ws.embd_row_d + (size_t) t * token_embd_.rb;
                            const uint8_t * src_r = m_.token_embd->data + (size_t) tokens[t] * token_embd_.rb;
                            NCCK(cudaMemcpyAsync(dst_r, src_r, token_embd_.rb, cudaMemcpyHostToDevice, st0));
                            row_d = dst_r;
                        } else {
                            row_d = token_embd_.d + (size_t) tokens[t] * token_embd_.rb;
                        }
                        if (token_embd_.type == T_Q8_0) {
                            embed_q8_0_kernel<<<grid_for((int) (E_ / 32), 256), 256, 0, st0>>>(row_d, dst, (int) E_, (int) S_);
                        } else if (token_embd_.type == T_BF16) {
                            const uint16_t * row = reinterpret_cast<const uint16_t *>(row_d);
                            embed_bf16_kernel<<<grid_for((int) E_, 256), 256, 0, st0>>>(row, dst, (int) E_, (int) S_);
                        } else if (token_embd_.type == T_F32) {
                            const float * row = reinterpret_cast<const float *>(row_d);
                            embed_f32_kernel<<<grid_for((int) E_, 256), 256, 0, st0>>>(row, dst, (int) E_, (int) S_);
                        } else {
                            throw error("cuda backend: token_embd type is not supported");
                        }
                    }
                }
                NCCK(cudaGetLastError());
            }
            for (uint32_t il = 0; il < n_layer_; ++il) {
                LayerGpu & l = layers_[il];
                if (l.di != cur_di) {
                    const cudaStream_t old_st = mixed_helper_ ? devs_[(size_t) cur_di].stream : 0;
                    cudaSetDevice(devs_[(size_t) cur_di].runtime);
                    NCCK(cudaMemcpyAsync(h_streams_, devs_[(size_t) cur_di].ws.streams, stream_bytes, cudaMemcpyDeviceToHost, old_st));
                    NCCK(cudaStreamSynchronize(old_st));
                    cur_di = l.di;
                    const cudaStream_t new_st = mixed_helper_ ? devs_[(size_t) cur_di].stream : 0;
                    cudaSetDevice(devs_[(size_t) cur_di].runtime);
                    NCCK(cudaMemcpyAsync(devs_[(size_t) cur_di].ws.streams, h_streams_, stream_bytes, cudaMemcpyHostToDevice, new_st));
                }
                const cudaStream_t cur_st = mixed_helper_ ? devs_[(size_t) cur_di].stream : 0;
                run_layer(l, st, devs_[(size_t) cur_di].ws, pos0, T, save_vw, cur_st);
            }
            st.len = pos0 + T;
        }
        if (lmode != logits_mode::none || mtp_) {
            DevCtx & d = devs_[0];
            const cudaStream_t head_st = used_graph_head ? d.stream : st0;
            if (!used_graph_head) {
                if (cur_di != 0) {
                    const cudaStream_t old_st = mixed_helper_ ? devs_[(size_t) cur_di].stream : 0;
                    cudaSetDevice(devs_[(size_t) cur_di].runtime);
                    NCCK(cudaMemcpyAsync(h_streams_, devs_[(size_t) cur_di].ws.streams, stream_bytes, cudaMemcpyDeviceToHost, old_st));
                    NCCK(cudaStreamSynchronize(old_st));
                    cudaSetDevice(d.runtime);
                    NCCK(cudaMemcpyAsync(d.ws.streams, h_streams_, stream_bytes, cudaMemcpyHostToDevice, st0));
                } else {
                    cudaSetDevice(d.runtime);
                }
                launch_wide_read(d.ws, hc_head_read_, output_norm_, d.ws.hidden, T, st0);
                if (save_vw && vw_last_h_) {
                    NCCK(cudaMemcpyAsync(vw_last_h_, d.ws.hidden, (size_t) T * E_ * sizeof(float), cudaMemcpyDeviceToDevice, st0));
                }
                if (mtp_) {
                    NCCK(cudaMemcpyAsync(st.last_h, d.ws.hidden + (size_t) (T - 1) * E_, (size_t) E_ * sizeof(float),
                                         cudaMemcpyDeviceToDevice, st0));
                }
            } else {
                cudaSetDevice(d.runtime);
            }
            if (lmode == logits_mode::last) {
                if (!used_graph_head) {
                    launch_gemv(output_, d.ws.hidden + (size_t) (T - 1) * E_, d.ws.logits, -1, &d.ws, false, st0);
                }
                if (argmax_out) {
                    int32_t id = -1;
                    if (used_graph_head) {
                        NCCK(cudaMemcpy(&id, d.ws.argmax_buf, sizeof(int32_t), cudaMemcpyDeviceToHost));
                        if (id == 0x7fffffff) { id = -1; }
                    } else {
                        compute_logits_argmax(d.ws.logits, id, st0);
                    }
                    argmax_out->assign(1, id);
                } else if (nuc_out && extract_nucleus_rows(1, nuc_top_k, nuc_top_p, nuc_min_p, *nuc_out, true, head_st)) {
                    logits_out.clear();
                } else {
                    logits_out.resize((size_t) m_.hp.n_vocab);
                    NCCK(cudaMemcpyAsync(logits_out.data(), d.ws.logits, (size_t) m_.hp.n_vocab * sizeof(float),
                                         cudaMemcpyDeviceToHost, head_st));
                    NCCK(cudaStreamSynchronize(head_st));
                }
            } else if (lmode == logits_mode::all) {
                const int nv = (int) m_.hp.n_vocab;
                if (argmax_out) {
                    if (used_graph_head && T <= kVerifyWindow) {
                        argmax_out->resize((size_t) T);
                        NCCK(cudaMemcpy(argmax_out->data(), d.ws.argmax_buf, (size_t) T * sizeof(int32_t),
                                        cudaMemcpyDeviceToHost));
                        for (int32_t & v : *argmax_out) { if (v == 0x7fffffff) { v = -1; } }
                    } else {
                        argmax_out->clear();
                        argmax_out->reserve((size_t) T);
                        for (int t0 = 0; t0 < T; t0 += kVerifyWindow) {
                            const int b = std::min(kVerifyWindow, T - t0);
                            launch_gemm(d.ws, output_, d.ws.hidden + (size_t) t0 * E_, (int) E_, d.ws.logits, nv, b, false, st0);
                            for (int j = 0; j < b; ++j) {
                                int32_t id = -1;
                                compute_logits_argmax(d.ws.logits + (size_t) j * nv, id, st0);
                                argmax_out->push_back(id);
                            }
                        }
                    }
                } else {
                    if (nuc_out && T <= kVerifyWindow) {
                        if (!used_graph_head) {
                            launch_gemm(d.ws, output_, d.ws.hidden, (int) E_, d.ws.logits, nv, T, false, st0);
                        }
                        if (extract_nucleus_rows(T, nuc_top_k, nuc_top_p, nuc_min_p, *nuc_out, true, head_st)) {
                            logits_out.clear();
                        } else {
                            logits_out.resize((size_t) T * nv);
                            NCCK(cudaMemcpyAsync(logits_out.data(), d.ws.logits, (size_t) T * nv * sizeof(float),
                                                 cudaMemcpyDeviceToHost, head_st));
                            NCCK(cudaStreamSynchronize(head_st));
                        }
                    } else {
                        logits_out.resize((size_t) T * nv);
                        if (used_graph_head && T <= kVerifyWindow) {
                            NCCK(cudaMemcpyAsync(logits_out.data(), d.ws.logits, (size_t) T * nv * sizeof(float),
                                                 cudaMemcpyDeviceToHost, head_st));
                            NCCK(cudaStreamSynchronize(head_st));
                        } else {
                            for (int t0 = 0; t0 < T; t0 += kVerifyWindow) {
                                const int b = std::min(kVerifyWindow, T - t0);
                                launch_gemm(d.ws, output_, d.ws.hidden + (size_t) t0 * E_, (int) E_, d.ws.logits, nv, b, false, st0);
                                NCCK(cudaMemcpyAsync(logits_out.data() + (size_t) t0 * nv, d.ws.logits,
                                                     (size_t) b * nv * sizeof(float), cudaMemcpyDeviceToHost, st0));
                                NCCK(cudaStreamSynchronize(st0));
                            }
                        }
                    }
                }
            }
            if (mtp_) {
                if (pos0 == 0) {
                    if (T > 1) {
                        // hidden[0..T-2] are in d.ws.hidden; st.kv/w.hidden will be overwritten by run_mtp_batch,
                        // so copy hidden[0..T-2] to d.ws.streams first as safe h_in storage.
                        NCCK(cudaMemcpyAsync(d.ws.streams, d.ws.hidden, (size_t) (T - 1) * E_ * sizeof(float),
                                             cudaMemcpyDeviceToDevice, st0));
                        run_mtp_batch(st, tokens ? tokens + 1 : nullptr, embd ? embd + E_ : nullptr,
                                      d.ws.streams, T - 1, false, nullptr, false);
                    }
                } else {
                    NCCK(cudaMemcpyAsync(d.ws.streams, st.prev_h, (size_t) E_ * sizeof(float), cudaMemcpyDeviceToDevice, st0));
                    if (T > 1) {
                        NCCK(cudaMemcpyAsync(d.ws.streams + E_, d.ws.hidden, (size_t) (T - 1) * E_ * sizeof(float),
                                             cudaMemcpyDeviceToDevice, st0));
                    }
                    run_mtp_batch(st, tokens, embd, d.ws.streams, T, false, nullptr, false);
                }
            }
            if (mixed_helper_ || embd != nullptr || (used_graph_head && mtp_)) {
                cudaSetDevice(d.runtime);
                NCCK(cudaStreamSynchronize(st0));
            }
        } else if (mixed_helper_ || cur_di != 0 || embd != nullptr) {
            const cudaStream_t cur_st = mixed_helper_ ? devs_[(size_t) cur_di].stream : 0;
            cudaSetDevice(devs_[(size_t) cur_di].runtime);
            NCCK(cudaStreamSynchronize(cur_st));
        }
        if (mixed_helper_) {
            process_expert_hits_and_rebalance(T);
        }
        maybe_promote_experts(T);
    }

    void sync_exp_stats() {
        uint64_t hits = host_vram_hits_;
        uint64_t lookups = host_vram_lookups_;
        uint64_t ram_h = 0, ssd_h = 0;
        if (any_offload_) {
            for (DevCtx & d : devs_) {
                if (!d.d_exp_stats) { continue; }
                uint64_t st_buf[4] = {0, 0, 0, 0};
                cudaSetDevice(d.runtime);
                NCCK(cudaMemcpy(st_buf, d.d_exp_stats, sizeof(st_buf), cudaMemcpyDeviceToHost));
                hits    += st_buf[0];
                lookups += st_buf[1];
                ram_h   += st_buf[2];
                ssd_h   += st_buf[3];
            }
        }
        counters_.expert_hits = hits;
        counters_.expert_lookups = lookups;
        exp_ram_hits_ = ram_h;
        exp_ssd_hits_ = ssd_h;
    }

    void promote_layer(LayerGpu & l, int max_swaps) {
        if (l.ffn != ffn_kind::moe || l.n_vram_slots == 0 || l.n_vram_slots >= n_exp_ || !l.exp_counts_d) {
            return;
        }
        DevCtx & d = devs_[(size_t) l.di];
        if (!d.swap_tmp_up_h || !d.swap_tmp_dn_h) { return; }
        cudaSetDevice(d.runtime);
        h_exp_counts_tmp_.resize(n_exp_);
        NCCK(cudaMemcpy(h_exp_counts_tmp_.data(), l.exp_counts_d, (size_t) n_exp_ * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost));
        NCCK(cudaMemset(l.exp_counts_d, 0, (size_t) n_exp_ * sizeof(uint32_t)));

        bool any_hit_outside = false;
        for (uint32_t e = 0; e < n_exp_; ++e) {
            const uint32_t c = h_exp_counts_tmp_[e];
            const uint32_t decayed = (l.exp_score_h[e] * 3u) >> 2;
            l.exp_score_h[e] = decayed + c * 4u;
            if (c > 0u) {
                l.exp_last_seen_h[e] = promote_step_;
                if (l.exp_tier[e] != 0u) { any_hit_outside = true; }
            }
        }
        if (!any_hit_outside) { return; }

        std::vector<uint32_t> cands;
        cands.reserve(32);
        for (uint32_t e = 0; e < n_exp_; ++e) {
            if (l.exp_tier[e] != 0u && h_exp_counts_tmp_[e] > 0u) {
                cands.push_back(e);
            }
        }
        if (cands.empty()) { return; }
        std::sort(cands.begin(), cands.end(), [&](uint32_t a, uint32_t b) {
            if (l.exp_score_h[a] != l.exp_score_h[b]) { return l.exp_score_h[a] > l.exp_score_h[b]; }
            return h_exp_counts_tmp_[a] > h_exp_counts_tmp_[b];
        });

        std::vector<uint32_t> vslots(l.n_vram_slots);
        for (uint32_t s = 0; s < l.n_vram_slots; ++s) { vslots[s] = s; }
        std::sort(vslots.begin(), vslots.end(), [&](uint32_t sa, uint32_t sb) {
            const uint32_t ea = (uint32_t) l.vram_slot_eid[sa];
            const uint32_t eb = (uint32_t) l.vram_slot_eid[sb];
            if (l.exp_score_h[ea] != l.exp_score_h[eb]) { return l.exp_score_h[ea] < l.exp_score_h[eb]; }
            return l.exp_last_seen_h[ea] < l.exp_last_seen_h[eb];
        });

        const uint32_t margin = (promote_step_ <= 4ull) ? 0u : 4u;
        const int lim = std::min<int>({max_swaps, (int) cands.size(), (int) vslots.size()});
#if defined(MAYA_USE_HIP)
        if (lim > 0 && d.copy_stream) {
            NCCK(cudaStreamSynchronize(d.copy_stream));
        }
#endif
        int swapped = 0;
        for (int i = 0; i < lim; ++i) {
            const uint32_t in_eid  = cands[(size_t) i];
            const uint32_t vslot   = vslots[(size_t) i];
            const uint32_t out_eid = (uint32_t) l.vram_slot_eid[vslot];
            if (l.exp_score_h[in_eid] <= l.exp_score_h[out_eid] + margin) { break; }

            uint8_t * v_up = l.up_vram_d + (size_t) vslot * l.up_stride;
            uint8_t * v_dn = l.dn_vram_d + (size_t) vslot * l.dn_stride;
            if (l.exp_tier[in_eid] == 1u && l.ram_slot_of[in_eid] >= 0) {
                const int32_t rslot = l.ram_slot_of[in_eid];
                uint8_t * r_up_h = l.up_ram_h + (size_t) rslot * l.up_stride;
                uint8_t * r_dn_h = l.dn_ram_h + (size_t) rslot * l.dn_stride;
                uint8_t * r_up_d = l.up_ram_d + (size_t) rslot * l.up_stride;
                uint8_t * r_dn_d = l.dn_ram_d + (size_t) rslot * l.dn_stride;
                NCCK(cudaMemcpyAsync(d.swap_tmp_up_h, v_up, l.up_stride, cudaMemcpyDeviceToHost, 0));
                NCCK(cudaMemcpyAsync(d.swap_tmp_dn_h, v_dn, l.dn_stride, cudaMemcpyDeviceToHost, 0));
                NCCK(cudaMemcpyAsync(v_up, r_up_h, l.up_stride, cudaMemcpyHostToDevice, 0));
                NCCK(cudaMemcpyAsync(v_dn, r_dn_h, l.dn_stride, cudaMemcpyHostToDevice, 0));
                NCCK(cudaStreamSynchronize(0));
                std::memcpy(r_up_h, d.swap_tmp_up_h, l.up_stride);
                std::memcpy(r_dn_h, d.swap_tmp_dn_h, l.dn_stride);

                l.exp_tier[out_eid] = 1u;
                l.backing_tier[out_eid] = 1u;
                l.backing_up_h[out_eid] = r_up_h;
                l.backing_dn_h[out_eid] = r_dn_h;
                l.vram_slot_of[out_eid] = -1;
                l.ram_slot_of[out_eid] = rslot;
                l.up_ptrs_h[out_eid] = r_up_d;
                l.dn_ptrs_h[out_eid] = r_dn_d;

                l.exp_tier[in_eid] = 0u;
                l.backing_tier[in_eid] = 0u;
                l.ram_slot_of[in_eid] = -1;
                l.vram_slot_of[in_eid] = (int32_t) vslot;
                l.vram_slot_eid[vslot] = (int32_t) in_eid;
                l.up_ptrs_h[in_eid] = v_up;
                l.dn_ptrs_h[in_eid] = v_dn;
            } else {
                std::memcpy(d.swap_tmp_up_h, l.h_up_src + (size_t) in_eid * l.up_stride, l.up_stride);
                std::memcpy(d.swap_tmp_dn_h, l.h_dn_src + (size_t) in_eid * l.dn_stride, l.dn_stride);
                NCCK(cudaMemcpyAsync(v_up, d.swap_tmp_up_h, l.up_stride, cudaMemcpyHostToDevice, 0));
                NCCK(cudaMemcpyAsync(v_dn, d.swap_tmp_dn_h, l.dn_stride, cudaMemcpyHostToDevice, 0));
                NCCK(cudaStreamSynchronize(0));

                if (!l.ssd_slot.empty()) {
                    const int32_t sl = l.ssd_slot[in_eid];
                    const int64_t expected_owner = ((int64_t) l.layer_idx << 20) | (int64_t) in_eid;
                    if (sl >= 0 && sl < (int32_t) d.ssd_slot_owner.size() &&
                        d.ssd_slot_owner[(size_t) sl] == expected_owner) {
                        d.ssd_slot_owner[(size_t) sl] = -1;
                    }
                    l.ssd_slot[in_eid] = -1;
                    l.ssd_slot[out_eid] = -1;
                }

                l.exp_tier[out_eid] = 2u;
                l.backing_tier[out_eid] = 2u;
                l.backing_up_h[out_eid] = l.h_up_src + (size_t) out_eid * l.up_stride;
                l.backing_dn_h[out_eid] = l.h_dn_src + (size_t) out_eid * l.dn_stride;
                l.vram_slot_of[out_eid] = -1;
                l.up_ptrs_h[out_eid] = nullptr;
                l.dn_ptrs_h[out_eid] = nullptr;
                l.ssd_gen[out_eid] = 0;
                l.has_ssd = true;

                l.exp_tier[in_eid] = 0u;
                l.backing_tier[in_eid] = 0u;
                l.vram_slot_of[in_eid] = (int32_t) vslot;
                l.vram_slot_eid[vslot] = (int32_t) in_eid;
                l.up_ptrs_h[in_eid] = v_up;
                l.dn_ptrs_h[in_eid] = v_dn;
                l.ssd_gen[in_eid] = 0;
            }
            ++swapped;
        }
        if (swapped > 0) {
            const size_t tbytes = (size_t) n_exp_ * sizeof(const uint8_t *);
            NCCK(cudaMemcpy(const_cast<const uint8_t **>(l.up_table_d), l.up_ptrs_h.data(), tbytes,
                            cudaMemcpyHostToDevice));
            NCCK(cudaMemcpy(const_cast<const uint8_t **>(l.dn_table_d), l.dn_ptrs_h.data(), tbytes,
                            cudaMemcpyHostToDevice));
            NCCK(cudaMemcpy(l.exp_tier_d, l.exp_tier.data(), (size_t) n_exp_, cudaMemcpyHostToDevice));
            exp_swaps_ += (uint64_t) swapped;
        }
    }

    void maybe_promote_experts(int T) {
        if (!promote_enabled_ || tp_) { return; }
        promote_tok_acc_ += (uint64_t) T;
        const uint64_t thresh = (promote_step_ == 0ull) ? 4ull : 16ull;
        if (promote_tok_acc_ < thresh) { return; }
        promote_tok_acc_ = 0;
        ++promote_step_;
        // Drain non-blocking graph streams before reading exp_counts_d or swapping VRAM/RAM expert tables.
        for (size_t di = 0; di < devs_.size(); ++di) {
            cudaSetDevice(devs_[di].runtime);
            NCCK(cudaStreamSynchronize(devs_[di].stream));
        }
        int max_swaps = (promote_step_ <= 4ull) ? 24 : 4;
        if (T >= 64) {
            max_swaps = std::max<int>(max_swaps, std::min<int>(48, T / 16));
        }
        for (auto & l : layers_) { promote_layer(l, max_swaps); }
        if (mtp_) { promote_layer(mtp_layer_, max_swaps); }
    }
};

}  // namespace

std::unique_ptr<backend> make_cuda_backend(const model & m, const cuda_backend_options & opt) {
    return std::unique_ptr<backend>(new cuda_backend(m, opt));
}

}  // namespace nc
