// Project Maya - nemochonk
//
// CUDA backend for NemoChonk: weights stay in their GGUF block formats (Q8_0, MXFP4, F32) on the devices; layers are
// split across the selected GPUs by weight bytes; a token runs through the layers in order (the activation crosses
// devices through a pinned host buffer). All sequences keep their GDP states and sparse-attention caches on the
// device of the layer they belong to.
#include "nc_cuda.h"
#include "nc_mixed_plan.h"
#include "nc_model.h"
#include "nc_uma_plan.h"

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
#include <unordered_map>
#include <utility>
#include <vector>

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

template <int NT>
__global__ void gemm_f32_tile_kernel(const float * __restrict__ W, const float * __restrict__ x, int x_stride,
                                     float * __restrict__ y, int y_stride, int n_out, int n_in, int T) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row  = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= n_out) { return; }
    const float * r = W + (size_t) row * (size_t) n_in;
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) { acc[t] = 0.0f; }
    if ((n_in & 3) == 0 && (x_stride & 3) == 0) {
        const int n4  = n_in >> 2;
        const int xs4 = x_stride >> 2;
        const float4 * r4 = reinterpret_cast<const float4 *>(r);
        const float4 * x4 = reinterpret_cast<const float4 *>(x);
        for (int i = lane; i < n4; i += 32) {
            const float4 wv = __ldg(&r4[i]);
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < T) {
                    const float4 xv = __ldg(&x4[(size_t) t * xs4 + i]);
                    acc[t] += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;
                }
            }
        }
    } else {
        for (int i = lane; i < n_in; i += 32) {
            const float wv = r[i];
            for (int t = 0; t < T; ++t) { acc[t] += wv * x[(size_t) t * x_stride + i]; }
        }
    }
    for (int t = 0; t < T; ++t) {
        const float s = nc_warp_sum(acc[t]);
        if (lane == 0) { y[(size_t) t * y_stride + row] = s; }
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
__global__ void gemm_q8_0_wmma_kernel(const uint8_t * __restrict__ W, const __half * __restrict__ x16,
                                      const float * __restrict__ x16_scale, float * __restrict__ y, int y_stride,
                                      int n_out, int n_in, int T) {
    using namespace nvcuda;
    __shared__ __half sm_W[64 * 40];
    __shared__ __half sm_X[32 * 40];
    __shared__ float  sm_C[8 * 16 * 16];

    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int w_row = warp & 3;
    const int w_col = warp >> 2;
    const int row0  = (int) blockIdx.x * 64;
    const int col0  = (int) blockIdx.y * 32;
    const int nb    = n_in >> 5;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float>                fc;
    wmma::fill_fragment(fc, 0.0f);

    for (int b = 0; b < nb; ++b) {
        for (int e = tid; e < 64 * 32; e += 256) {
            const int rr = e >> 5;
            const int cc = e & 31;
            const int gr = row0 + rr;
            __half h = __float2half_rn(0.0f);
            if (gr < n_out) {
                const uint8_t * blk = W + ((size_t) gr * nb + b) * 34u;
                h = __float2half_rn(nc_load_f16(blk) * (float) reinterpret_cast<const int8_t *>(blk + 2)[cc]);
            }
            sm_W[rr * 40 + cc] = h;
        }
        for (int e = tid; e < 32 * 32; e += 256) {
            const int tt = e >> 5;
            const int cc = e & 31;
            const int gc = col0 + tt;
            sm_X[tt * 40 + cc] = (gc < T) ? x16[(size_t) gc * n_in + (size_t) b * 32u + cc] : __float2half_rn(0.0f);
        }
        __syncthreads();
        wmma::load_matrix_sync(fa, sm_W + w_row * 16 * 40, 40);
        wmma::load_matrix_sync(fb, sm_X + w_col * 16 * 40, 40);
        wmma::mma_sync(fc, fa, fb, fc);
        wmma::load_matrix_sync(fa, sm_W + w_row * 16 * 40 + 16, 40);
        wmma::load_matrix_sync(fb, sm_X + w_col * 16 * 40 + 16, 40);
        wmma::mma_sync(fc, fa, fb, fc);
        __syncthreads();
    }
    wmma::store_matrix_sync(sm_C + warp * 256, fc, 16, wmma::mem_row_major);
    __syncwarp();
    for (int e = lane; e < 256; e += 32) {
        const int lr = e >> 4;
        const int lc = e & 15;
        const int gr = row0 + w_row * 16 + lr;
        const int gc = col0 + w_col * 16 + lc;
        if (gr < n_out && gc < T) {
            y[(size_t) gc * y_stride + gr] = sm_C[warp * 256 + e] * x16_scale[gc];
        }
    }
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
#endif

#if defined(MAYA_USE_HIP) || defined(MAYA_USE_SYCL)
__global__ void quant_x_q8_indexed_kernel(const float * __restrict__ x, int x_stride,
                                          const int32_t * __restrict__ pair_ids, int n_pairs,
                                          int32_t * __restrict__ xq, float * __restrict__ xd, int n_in) {
    const int b    = (int) blockIdx.x;
    const int pi   = (int) blockIdx.y;
    if (pi >= n_pairs) { return; }
    const int t    = pair_ids[pi];
    const int lane = (int) (threadIdx.x & 31);
    const int nb   = n_in >> 5;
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
    for (int i = lane; i < n8; i += 32) {
        const float4 x0 = __ldg(&x4[2 * i]);
        const float4 x1 = __ldg(&x4[2 * i + 1]);
        const uint4  w0 = __ldg(&r0[i]);
        const uint4  w1 = __ldg(&r1[i]);
        a0 += nc_load_bf16((uint16_t) (w0.x & 0xffffu)) * x0.x +
              nc_load_bf16((uint16_t) (w0.x >> 16))     * x0.y +
              nc_load_bf16((uint16_t) (w0.y & 0xffffu)) * x0.z +
              nc_load_bf16((uint16_t) (w0.y >> 16))     * x0.w;
        a1 += nc_load_bf16((uint16_t) (w0.z & 0xffffu)) * x1.x +
              nc_load_bf16((uint16_t) (w0.z >> 16))     * x1.y +
              nc_load_bf16((uint16_t) (w0.w & 0xffffu)) * x1.z +
              nc_load_bf16((uint16_t) (w0.w >> 16))     * x1.w;
        if (has1) {
            b0 += nc_load_bf16((uint16_t) (w1.x & 0xffffu)) * x0.x +
                  nc_load_bf16((uint16_t) (w1.x >> 16))     * x0.y +
                  nc_load_bf16((uint16_t) (w1.y & 0xffffu)) * x0.z +
                  nc_load_bf16((uint16_t) (w1.y >> 16))     * x0.w;
            b1 += nc_load_bf16((uint16_t) (w1.z & 0xffffu)) * x1.x +
                  nc_load_bf16((uint16_t) (w1.z >> 16))     * x1.y +
                  nc_load_bf16((uint16_t) (w1.w & 0xffffu)) * x1.z +
                  nc_load_bf16((uint16_t) (w1.w >> 16))     * x1.w;
        }
    }
    const float y0 = nc_warp_sum(a0 + a1);
    if (lane == 0) { y[row0] = y0; }
    if (has1) {
        const float y1 = nc_warp_sum(b0 + b1);
        if (lane == 0) { y[row0 + 1] = y1; }
    }
}

__global__ void gemv_bf16_4r_kernel(const uint16_t * __restrict__ W, const float * __restrict__ x,
                                    float * __restrict__ y, int n_out, int n_in) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * (blockDim.x >> 5) + warp) * 4;
    if (row0 >= n_out) { return; }
    const bool has1 = (row0 + 1) < n_out;
    const bool has2 = (row0 + 2) < n_out;
    const bool has3 = (row0 + 3) < n_out;
    const int  n8   = n_in >> 3;
    const uint4 *  r0 = reinterpret_cast<const uint4 *>(W + (size_t) row0 * (size_t) n_in);
    const uint4 *  r1 = has1 ? reinterpret_cast<const uint4 *>(W + (size_t) (row0 + 1) * (size_t) n_in) : r0;
    const uint4 *  r2 = has2 ? reinterpret_cast<const uint4 *>(W + (size_t) (row0 + 2) * (size_t) n_in) : r0;
    const uint4 *  r3 = has3 ? reinterpret_cast<const uint4 *>(W + (size_t) (row0 + 3) * (size_t) n_in) : r0;
    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    float a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
    float c0 = 0.0f, c1 = 0.0f, d0 = 0.0f, d1 = 0.0f;
    for (int i = lane; i < n8; i += 32) {
        const float4 x0 = __ldg(&x4[2 * i]);
        const float4 x1 = __ldg(&x4[2 * i + 1]);
        const uint4  w0 = __ldg(&r0[i]);
        const uint4  w1 = __ldg(&r1[i]);
        const uint4  w2 = __ldg(&r2[i]);
        const uint4  w3 = __ldg(&r3[i]);
        a0 += nc_load_bf16((uint16_t) (w0.x & 0xffffu)) * x0.x + nc_load_bf16((uint16_t) (w0.x >> 16)) * x0.y +
              nc_load_bf16((uint16_t) (w0.y & 0xffffu)) * x0.z + nc_load_bf16((uint16_t) (w0.y >> 16)) * x0.w;
        a1 += nc_load_bf16((uint16_t) (w0.z & 0xffffu)) * x1.x + nc_load_bf16((uint16_t) (w0.z >> 16)) * x1.y +
              nc_load_bf16((uint16_t) (w0.w & 0xffffu)) * x1.z + nc_load_bf16((uint16_t) (w0.w >> 16)) * x1.w;
        if (has1) {
            b0 += nc_load_bf16((uint16_t) (w1.x & 0xffffu)) * x0.x + nc_load_bf16((uint16_t) (w1.x >> 16)) * x0.y +
                  nc_load_bf16((uint16_t) (w1.y & 0xffffu)) * x0.z + nc_load_bf16((uint16_t) (w1.y >> 16)) * x0.w;
            b1 += nc_load_bf16((uint16_t) (w1.z & 0xffffu)) * x1.x + nc_load_bf16((uint16_t) (w1.z >> 16)) * x1.y +
                  nc_load_bf16((uint16_t) (w1.w & 0xffffu)) * x1.z + nc_load_bf16((uint16_t) (w1.w >> 16)) * x1.w;
        }
        if (has2) {
            c0 += nc_load_bf16((uint16_t) (w2.x & 0xffffu)) * x0.x + nc_load_bf16((uint16_t) (w2.x >> 16)) * x0.y +
                  nc_load_bf16((uint16_t) (w2.y & 0xffffu)) * x0.z + nc_load_bf16((uint16_t) (w2.y >> 16)) * x0.w;
            c1 += nc_load_bf16((uint16_t) (w2.z & 0xffffu)) * x1.x + nc_load_bf16((uint16_t) (w2.z >> 16)) * x1.y +
                  nc_load_bf16((uint16_t) (w2.w & 0xffffu)) * x1.z + nc_load_bf16((uint16_t) (w2.w >> 16)) * x1.w;
        }
        if (has3) {
            d0 += nc_load_bf16((uint16_t) (w3.x & 0xffffu)) * x0.x + nc_load_bf16((uint16_t) (w3.x >> 16)) * x0.y +
                  nc_load_bf16((uint16_t) (w3.y & 0xffffu)) * x0.z + nc_load_bf16((uint16_t) (w3.y >> 16)) * x0.w;
            d1 += nc_load_bf16((uint16_t) (w3.z & 0xffffu)) * x1.x + nc_load_bf16((uint16_t) (w3.z >> 16)) * x1.y +
                  nc_load_bf16((uint16_t) (w3.w & 0xffffu)) * x1.z + nc_load_bf16((uint16_t) (w3.w >> 16)) * x1.w;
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
    for (int i = lane; i < n8; i += 32) {
        const float4 x0 = __ldg(&x4[2 * i]);
        const float4 x1 = __ldg(&x4[2 * i + 1]);
        const uint4  w0 = __ldg(&r0[i]);
        const uint4  w1 = __ldg(&r1[i]);
        a0 += nc_load_bf16((uint16_t) (w0.x & 0xffffu)) * x0.x + nc_load_bf16((uint16_t) (w0.x >> 16)) * x0.y +
              nc_load_bf16((uint16_t) (w0.y & 0xffffu)) * x0.z + nc_load_bf16((uint16_t) (w0.y >> 16)) * x0.w;
        a1 += nc_load_bf16((uint16_t) (w0.z & 0xffffu)) * x1.x + nc_load_bf16((uint16_t) (w0.z >> 16)) * x1.y +
              nc_load_bf16((uint16_t) (w0.w & 0xffffu)) * x1.z + nc_load_bf16((uint16_t) (w0.w >> 16)) * x1.w;
        if (has1) {
            b0 += nc_load_bf16((uint16_t) (w1.x & 0xffffu)) * x0.x + nc_load_bf16((uint16_t) (w1.x >> 16)) * x0.y +
                  nc_load_bf16((uint16_t) (w1.y & 0xffffu)) * x0.z + nc_load_bf16((uint16_t) (w1.y >> 16)) * x0.w;
            b1 += nc_load_bf16((uint16_t) (w1.z & 0xffffu)) * x1.x + nc_load_bf16((uint16_t) (w1.z >> 16)) * x1.y +
                  nc_load_bf16((uint16_t) (w1.w & 0xffffu)) * x1.z + nc_load_bf16((uint16_t) (w1.w >> 16)) * x1.w;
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
    for (int i = lane; i < n8; i += 32) {
        const uint4 wu = __ldg(&r8[i]);
        const float w0 = nc_load_bf16((uint16_t) (wu.x & 0xffffu));
        const float w1 = nc_load_bf16((uint16_t) (wu.x >> 16));
        const float w2 = nc_load_bf16((uint16_t) (wu.y & 0xffffu));
        const float w3 = nc_load_bf16((uint16_t) (wu.y >> 16));
        const float w4 = nc_load_bf16((uint16_t) (wu.z & 0xffffu));
        const float w5 = nc_load_bf16((uint16_t) (wu.z >> 16));
        const float w6 = nc_load_bf16((uint16_t) (wu.w & 0xffffu));
        const float w7 = nc_load_bf16((uint16_t) (wu.w >> 16));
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

template <int NT>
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
        for (int i = lane; i < n8; i += 32) {
            const uint4 wu = __ldg(&r8[i]);
            const float w0 = nc_load_bf16((uint16_t) (wu.x & 0xffffu));
            const float w1 = nc_load_bf16((uint16_t) (wu.x >> 16));
            const float w2 = nc_load_bf16((uint16_t) (wu.y & 0xffffu));
            const float w3 = nc_load_bf16((uint16_t) (wu.y >> 16));
            const float w4 = nc_load_bf16((uint16_t) (wu.z & 0xffffu));
            const float w5 = nc_load_bf16((uint16_t) (wu.z >> 16));
            const float w6 = nc_load_bf16((uint16_t) (wu.w & 0xffffu));
            const float w7 = nc_load_bf16((uint16_t) (wu.w >> 16));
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
            const float w0 = nc_load_bf16((uint16_t) (wu.x & 0xffffu));
            const float w1 = nc_load_bf16((uint16_t) (wu.x >> 16));
            const float w2 = nc_load_bf16((uint16_t) (wu.y & 0xffffu));
            const float w3 = nc_load_bf16((uint16_t) (wu.y >> 16));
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
        const float s = nc_warp_sum(acc0[t] + acc1[t]);
        if (lane == 0) { y[(size_t) t * y_stride + row] = s; }
    }
}

#if !defined(MAYA_USE_HIP) && !defined(MAYA_USE_SYCL)
__global__ void gemm_bf16_wmma_kernel(const uint16_t * __restrict__ W, const __half * __restrict__ x16,
                                      const float * __restrict__ x16_scale, float * __restrict__ y, int y_stride,
                                      int n_out, int n_in, int T) {
    using namespace nvcuda;
    __shared__ __half sm_W[64 * 40];
    __shared__ __half sm_X[32 * 40];
    __shared__ float  sm_C[8 * 16 * 16];

    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int w_row = warp & 3;
    const int w_col = warp >> 2;
    const int row0  = (int) blockIdx.x * 64;
    const int col0  = (int) blockIdx.y * 32;
    const int nb    = n_in >> 5;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float>                fc;
    wmma::fill_fragment(fc, 0.0f);

    for (int b = 0; b < nb; ++b) {
        for (int e = tid; e < 64 * 32; e += 256) {
            const int rr = e >> 5;
            const int cc = e & 31;
            const int gr = row0 + rr;
            __half h = __float2half_rn(0.0f);
            if (gr < n_out) {
                const uint16_t u = __ldg(&W[(size_t) gr * n_in + (size_t) b * 32u + cc]);
                h = __float2half_rn(nc_load_bf16(u));
            }
            sm_W[rr * 40 + cc] = h;
        }
        for (int e = tid; e < 32 * 32; e += 256) {
            const int tt = e >> 5;
            const int cc = e & 31;
            const int gc = col0 + tt;
            sm_X[tt * 40 + cc] = (gc < T) ? x16[(size_t) gc * n_in + (size_t) b * 32u + cc] : __float2half_rn(0.0f);
        }
        __syncthreads();
        wmma::load_matrix_sync(fa, sm_W + w_row * 16 * 40, 40);
        wmma::load_matrix_sync(fb, sm_X + w_col * 16 * 40, 40);
        wmma::mma_sync(fc, fa, fb, fc);
        wmma::load_matrix_sync(fa, sm_W + w_row * 16 * 40 + 16, 40);
        wmma::load_matrix_sync(fb, sm_X + w_col * 16 * 40 + 16, 40);
        wmma::mma_sync(fc, fa, fb, fc);
        __syncthreads();
    }
    wmma::store_matrix_sync(sm_C + warp * 256, fc, 16, wmma::mem_row_major);
    __syncwarp();
    for (int e = lane; e < 256; e += 32) {
        const int lr = e >> 4;
        const int lc = e & 15;
        const int gr = row0 + w_row * 16 + lr;
        const int gc = col0 + w_col * 16 + lc;
        if (gr < n_out && gc < T) {
            y[(size_t) gc * y_stride + gr] = sm_C[warp * 256 + e] * x16_scale[gc];
        }
    }
}
#elif defined(MAYA_USE_HIP)
// Native RDNA3/3.5/4 BF16 WMMA prefill kernel: 128x64 block tile (8 warps, 2x2 WMMA tiles per warp),
// L2-friendly N-fast/M-slow grid order (all N-tiles for a 128-row strip of W share L2),
// software-pipelined uint4 global prefetch overlapping WMMA execution, zero FP16 conversion/scaling.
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
            std::memcpy(&b0, &sm_X[(w_col * 32 + l16) * 40 + kk], 32);
            std::memcpy(&b1, &sm_X[(w_col * 32 + 16 + l16) * 40 + kk], 32);
            std::memcpy(&a,  &sm_W[(w_row * 32 + l16) * 40 + kk], 32);
            fc00 = nc_hip_wmma_bf16(a, b0, fc00);
            fc01 = nc_hip_wmma_bf16(a, b1, fc01);
            std::memcpy(&a,  &sm_W[(w_row * 32 + 16 + l16) * 40 + kk], 32);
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
            if (gr_a < n_out) { y[(size_t) gc_a * y_stride + gr_a] = fc00[i]; }
            if (gr_b < n_out) { y[(size_t) gc_a * y_stride + gr_b] = fc10[i]; }
        }
    }
    if (gc_b < T) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r_off = nc_hip_wmma_row(i, hi);
            const int gr_a  = row0 + w_row * 32 + r_off;
            const int gr_b  = gr_a + 16;
            if (gr_a < n_out) { y[(size_t) gc_b * y_stride + gr_a] = fc01[i]; }
            if (gr_b < n_out) { y[(size_t) gc_b * y_stride + gr_b] = fc11[i]; }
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

__global__ void rmsnorm_kernel(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ y,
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
    float f0 = factors[0];
    float f1 = n_streams > 1 ? factors[1] : 0.0f;
    float f2 = n_streams > 2 ? factors[2] : 0.0f;
    float sum = 0.0f;
    for (int i = tid; i < n_embd; i += (int) blockDim.x) {
        float acc = f0 * st[i];
        if (n_streams == 3) {
            acc += f1 * st[n_embd + i] + f2 * st[2 * n_embd + i];
        } else {
            for (int s = 1; s < n_streams; ++s) { acc += factors[s] * st[(size_t) s * n_embd + i]; }
        }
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
        conv_out[(size_t) t * channels + c] = y / (1.0f + expf(-y));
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

__global__ void gdp_step_reg_batch_kernel(const float * __restrict__ conv, const float * __restrict__ decay_log,
                                          const float * __restrict__ beta_log, const float * __restrict__ ssm_a,
                                          const float * __restrict__ dt_bias, float * __restrict__ S,
                                          float * __restrict__ o, int G, int Vh, int T,
                                          float * __restrict__ vw_s_dst) {
#if defined(MAYA_USE_HIP)
    // HIP 4-warp / 16-row-chunk specialization: K == 128, Vh <= 64, blockDim.x == 128 (4 warps, 4 rows/warp).
    // Grid is (G, ceil(Vh/16)) -> 64 blocks on 40 CUs instead of 16 blocks, half VGPRs, bit-identical reductions.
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
    // Specialized for K == 128, Vh <= 64, blockDim.x == 256 (8 warps, <= 8 rows/warp, 4 floats/lane)
    __shared__ float qn[128], kn[128], red[8];
    const int head  = blockIdx.x;
    const int tid   = (int) threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int d     = G * 128;
    const int dv    = G * Vh;
    const int v_off = d + 3 * d;
    const int ch    = v_off + 3 * dv;
    const float a_val  = ssm_a[head];
    const float dt_val = dt_bias[head];

    float4 * Sh4 = reinterpret_cast<float4 *>(S + (size_t) head * Vh * 128);
    float4   r[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int rr = warp + j * 8;
        if (rr < Vh) { r[j] = Sh4[rr * 32 + lane]; }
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
            if (warp + j * 8 < Vh) {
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
                const int rr = warp + j * 8;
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
        for (int j = 0; j < 8; ++j) {
            const int rr = warp + j * 8;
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
    for (int j = 0; j < 8; ++j) {
        const int rr = warp + j * 8;
        if (rr < Vh) { Sh4[rr * 32 + lane] = r[j]; }
    }
#endif
}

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

__device__ __forceinline__ uint8_t nc_e2m1_i8_u8(int c) {
    const int m = c & 7;
    const int v = (m <= 1) ? m : ((2 + (m & 1)) << ((m >> 1) - 1));
    return static_cast<uint8_t>(static_cast<int8_t>((c & 8) ? -v : v));
}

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

__global__ void moe_up_mxfp4_dp4a_kernel(const uint8_t * __restrict__ W, const uint8_t * const * __restrict__ table,
                                         uint64_t expert_stride, int n_in, int n_out,
                                         const int32_t * __restrict__ ids, int k, const int32_t * __restrict__ xq,
                                         const float * __restrict__ xd, float * __restrict__ y) {
    __shared__ uint16_t lut[256];
    if (threadIdx.x < 256u) {
        const int idx = (int) threadIdx.x;
        lut[idx] = (uint16_t) nc_e2m1_i8_u8(idx & 15) | ((uint16_t) nc_e2m1_i8_u8(idx >> 4) << 8);
    }
    __syncthreads();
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
        const int       bi  = b + blk_in_8;
        const uint8_t * blk = r + (size_t) bi * 17u;
        const float     d   = nc_e8m0_half(__ldg(blk)) * __ldg(&xdt[bi]);
        const uint8_t * p   = blk + 1 + qword * 4;
        uint32_t        w4  = 0;
        std::memcpy(&w4, p, 4);
        const uint16_t  lh0 = lut[w4 & 0xffu];
        const uint16_t  lh1 = lut[(w4 >> 8) & 0xffu];
        const uint16_t  lh2 = lut[(w4 >> 16) & 0xffu];
        const uint16_t  lh3 = lut[w4 >> 24];
        const int32_t   wlo = static_cast<int32_t>((uint32_t) (lh0 & 0xffu) | ((uint32_t) (lh1 & 0xffu) << 8) |
                                                   ((uint32_t) (lh2 & 0xffu) << 16) | ((uint32_t) (lh3 & 0xffu) << 24));
        const int32_t   whi = static_cast<int32_t>((uint32_t) (lh0 >> 8) | ((uint32_t) (lh1 >> 8) << 8) |
                                                   ((uint32_t) (lh2 >> 8) << 16) | ((uint32_t) (lh3 >> 8) << 24));
        const int32_t xlo = __ldg(&xqt[(size_t) bi * 8u + qword]);
        const int32_t xhi = __ldg(&xqt[(size_t) bi * 8u + 4 + qword]);
        int32_t       dp  = __dp4a(wlo, xlo, 0);
        dp                = __dp4a(whi, xhi, dp);
        acc += d * (float) dp;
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
    __shared__ uint16_t lut[256];
    if (threadIdx.x < 256u) {
        const int idx = (int) threadIdx.x;
        lut[idx] = (uint16_t) nc_e2m1_i8_u8(idx & 15) | ((uint16_t) nc_e2m1_i8_u8(idx >> 4) << 8);
    }
    __syncthreads();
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
        const int       bi  = b + blk_in_8;
        const uint8_t * blk = r + (size_t) bi * 17u;
        const float     d   = nc_e8m0_half(__ldg(blk)) * __ldg(&xds[bi]);
        const uint8_t * p   = blk + 1 + qword * 4;
        uint32_t        w4  = 0;
        std::memcpy(&w4, p, 4);
        const uint16_t  lh0 = lut[w4 & 0xffu];
        const uint16_t  lh1 = lut[(w4 >> 8) & 0xffu];
        const uint16_t  lh2 = lut[(w4 >> 16) & 0xffu];
        const uint16_t  lh3 = lut[w4 >> 24];
        const int32_t   wlo = static_cast<int32_t>((uint32_t) (lh0 & 0xffu) | ((uint32_t) (lh1 & 0xffu) << 8) |
                                                   ((uint32_t) (lh2 & 0xffu) << 16) | ((uint32_t) (lh3 & 0xffu) << 24));
        const int32_t   whi = static_cast<int32_t>((uint32_t) (lh0 >> 8) | ((uint32_t) (lh1 >> 8) << 8) |
                                                   ((uint32_t) (lh2 >> 8) << 16) | ((uint32_t) (lh3 >> 8) << 24));
        const int32_t xlo = __ldg(&xqs[(size_t) bi * 8u + qword]);
        const int32_t xhi = __ldg(&xqs[(size_t) bi * 8u + 4 + qword]);
        int32_t       dp  = __dp4a(wlo, xlo, 0);
        dp                = __dp4a(whi, xhi, dp);
        acc += d * (float) dp;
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
        std::memcpy(&w4_0, blk0 + 1 + qword * 4, 4);
        int32_t wlo0, whi0;
        nc_hip_mxfp4_unpack_4b(w4_0, wlo0, whi0);

        float   dw1  = 0.0f;
        int32_t wlo1 = 0, whi1 = 0;
        if (has_r1) {
            const uint8_t * blk1 = r1 + (size_t) bi * 17u;
            dw1 = nc_e8m0_half(__ldg(blk1));
            uint32_t w4_1 = 0;
            std::memcpy(&w4_1, blk1 + 1 + qword * 4, 4);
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
        std::memcpy(&w4_0, blk0 + 1 + qword * 4, 4);
        int32_t wlo0, whi0;
        nc_hip_mxfp4_unpack_4b(w4_0, wlo0, whi0);

        float   dw1  = 0.0f;
        int32_t wlo1 = 0, whi1 = 0;
        if (has_r1) {
            const uint8_t * blk1 = r1 + (size_t) bi * 17u;
            dw1 = nc_e8m0_half(__ldg(blk1));
            uint32_t w4_1 = 0;
            std::memcpy(&w4_1, blk1 + 1 + qword * 4, 4);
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
                                                 const float * __restrict__ xd, float * __restrict__ y) {
    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
#if !defined(MAYA_USE_HIP)
    __shared__ uint16_t lut[256];
    if (threadIdx.x < 256u) {
        const int idx = (int) threadIdx.x;
        lut[idx] = (uint16_t) nc_e2m1_i8_u8(idx & 15) | ((uint16_t) nc_e2m1_i8_u8(idx >> 4) << 8);
    }
    __syncthreads();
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
                const int       bi  = b + blk_in_8;
                const uint8_t * blk = r + (size_t) bi * 17u;
                const float     dw  = nc_e8m0_half(__ldg(blk));
                uint32_t        w4  = 0;
                std::memcpy(&w4, blk + 1 + qword * 4, 4);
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
        } else {
            for (int b = 0; b < nb; b += 8) {
                const int       bi  = b + blk_in_8;
                const uint8_t * blk = r + (size_t) bi * 17u;
                const float     dw  = nc_e8m0_half(__ldg(blk));
                uint32_t        w4  = 0;
                std::memcpy(&w4, blk + 1 + qword * 4, 4);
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
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < m) {
                const float s = nc_warp_sum(acc[j]);
                if (lane == 0) {
                    const float tv = 16.0f * tanhf(s / 16.0f);
                    const float rv = fmaxf(tv, 0.0f);
                    y[(size_t) pairs[j] * n_out + row] = rv * rv;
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
                                                        float * __restrict__ slot_out) {
    const int u = (int) blockIdx.y;
    if (u >= *d_n_uniq) { return; }
#if !defined(MAYA_USE_HIP)
    __shared__ uint16_t lut[256];
    if (threadIdx.x < 256u) {
        const int idx = (int) threadIdx.x;
        lut[idx] = (uint16_t) nc_e2m1_i8_u8(idx & 15) | ((uint16_t) nc_e2m1_i8_u8(idx >> 4) << 8);
    }
    __syncthreads();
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
                wt[j]    = wts[pairs[j]];
                xqp[j]   = xq + (size_t) pairs[j] * (size_t) nb * 8u + qword;
                xdp[j]   = xd + (size_t) pairs[j] * (size_t) nb;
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
                const int       bi  = b + blk_in_8;
                const uint8_t * blk = r + (size_t) bi * 17u;
                const float     dw  = nc_e8m0_half(__ldg(blk));
                uint32_t        w4  = 0;
                std::memcpy(&w4, blk + 1 + qword * 4, 4);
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
        } else {
            for (int b = 0; b < nb; b += 8) {
                const int       bi  = b + blk_in_8;
                const uint8_t * blk = r + (size_t) bi * 17u;
                const float     dw  = nc_e8m0_half(__ldg(blk));
                uint32_t        w4  = 0;
                std::memcpy(&w4, blk + 1 + qword * 4, 4);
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

static constexpr int kMaxTpDevs = 32;

struct TpReducePtrs {
    const volatile float *    in[kMaxTpDevs];
    const volatile uint32_t * flags[kMaxTpDevs];
    int                       n_devs;
};

struct TpArgmaxPtrs {
    const volatile float *    vals[kMaxTpDevs];
    const volatile int32_t *  ids[kMaxTpDevs];
    const volatile uint32_t * flags[kMaxTpDevs];
    int                       n_devs;
};

__device__ __forceinline__ uint32_t nc_sys_load_u32(const volatile uint32_t * p) {
#if defined(MAYA_USE_HIP)
    return __hip_atomic_load(const_cast<uint32_t *>(p),
                             __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    return *p;
#endif
}

__device__ __forceinline__ void nc_sys_store_u32(volatile uint32_t * p, uint32_t v) {
#if defined(MAYA_USE_HIP)
    __hip_atomic_store(const_cast<uint32_t *>(p),
                       v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    __threadfence_system();
    *p = v;
#endif
}

__global__ void tp_bump_seq_kernel(uint32_t * __restrict__ d_seq) {
    ++(*d_seq);
}

__global__ void tp_bcast_write_kernel(const float * __restrict__ src, volatile float * __restrict__ h_dst,
                                      volatile uint32_t * __restrict__ flag, const uint32_t * __restrict__ d_seq,
                                      int n) {
    const uint32_t s = *d_seq;
    const int tid = (int) threadIdx.x, bd = (int) blockDim.x;
    int i = tid;
    for (; i + 3 * bd < n; i += 4 * bd) {
        const float v0 = src[i];
        const float v1 = src[i + bd];
        const float v2 = src[i + 2 * bd];
        const float v3 = src[i + 3 * bd];
        h_dst[i]          = v0;
        h_dst[i + bd]     = v1;
        h_dst[i + 2 * bd] = v2;
        h_dst[i + 3 * bd] = v3;
    }
    for (; i < n; i += bd) { h_dst[i] = src[i]; }
    __syncthreads();
    if (tid == 0) {
        nc_sys_store_u32(flag, s);
    }
}

__global__ void tp_bcast_read_kernel(const volatile float * h_src, float * __restrict__ dst,
                                     volatile uint32_t * __restrict__ flag, const uint32_t * __restrict__ d_seq,
                                     int n) {
    const uint32_t s = *d_seq;
    const int tid = (int) threadIdx.x, bd = (int) blockDim.x;
    if (tid == 0) {
        while (nc_sys_load_u32(flag) < s) {}
        __threadfence_system();
    }
    __syncthreads();
    int i = tid;
    for (; i + 3 * bd < n; i += 4 * bd) {
        const float v0 = h_src[i];
        const float v1 = h_src[i + bd];
        const float v2 = h_src[i + 2 * bd];
        const float v3 = h_src[i + 3 * bd];
        dst[i]          = v0;
        dst[i + bd]     = v1;
        dst[i + 2 * bd] = v2;
        dst[i + 3 * bd] = v3;
    }
    for (; i < n; i += bd) { dst[i] = h_src[i]; }
}

__global__ void tp_write_mapped_kernel(const float * __restrict__ src, volatile float * __restrict__ h_dst,
                                       volatile uint32_t * __restrict__ flag, const uint32_t * __restrict__ d_seq,
                                       int n) {
    const uint32_t s = *d_seq;
    const int tid = (int) threadIdx.x, bd = (int) blockDim.x;
    int i = tid;
    for (; i + 3 * bd < n; i += 4 * bd) {
        const float v0 = src[i];
        const float v1 = src[i + bd];
        const float v2 = src[i + 2 * bd];
        const float v3 = src[i + 3 * bd];
        h_dst[i]          = v0;
        h_dst[i + bd]     = v1;
        h_dst[i + 2 * bd] = v2;
        h_dst[i + 3 * bd] = v3;
    }
    for (; i < n; i += bd) { h_dst[i] = src[i]; }
    __syncthreads();
    if (tid == 0) {
        nc_sys_store_u32(flag, s);
    }
}

__global__ void tp_write_mapped2_kernel(const float * __restrict__ src1, int n1, const float * __restrict__ src2,
                                        int n2, volatile float * __restrict__ h_dst,
                                        volatile uint32_t * __restrict__ flag, const uint32_t * __restrict__ d_seq) {
    const uint32_t s = *d_seq;
    const int tid = (int) threadIdx.x, bd = (int) blockDim.x;
    int i = tid;
    for (; i + 3 * bd < n1; i += 4 * bd) {
        const float v0 = src1[i], v1 = src1[i + bd], v2 = src1[i + 2 * bd], v3 = src1[i + 3 * bd];
        h_dst[i] = v0; h_dst[i + bd] = v1; h_dst[i + 2 * bd] = v2; h_dst[i + 3 * bd] = v3;
    }
    for (; i < n1; i += bd) { h_dst[i] = src1[i]; }
    i = tid;
    for (; i + 3 * bd < n2; i += 4 * bd) {
        const float v0 = src2[i], v1 = src2[i + bd], v2 = src2[i + 2 * bd], v3 = src2[i + 3 * bd];
        h_dst[n1 + i] = v0; h_dst[n1 + i + bd] = v1; h_dst[n1 + i + 2 * bd] = v2; h_dst[n1 + i + 3 * bd] = v3;
    }
    for (; i < n2; i += bd) { h_dst[n1 + i] = src2[i]; }
    __syncthreads();
    if (tid == 0) {
        nc_sys_store_u32(flag, s);
    }
}

__global__ void tp_reduce_mapped_kernel(TpReducePtrs p, volatile float * h_out,
                                        volatile uint32_t * __restrict__ f_out,
                                        const uint32_t * __restrict__ d_seq, int n) {
    const uint32_t s = *d_seq;
    const int tid = (int) threadIdx.x, bd = (int) blockDim.x;
    if (tid == 0) {
        for (int g = 0; g < p.n_devs; ++g) {
            while (nc_sys_load_u32(p.flags[g]) < s) {}
        }
        __threadfence_system();
    }
    __syncthreads();
    int i = tid;
    for (; i + bd < n; i += 2 * bd) {
        float a0 = 0.0f, a1 = 0.0f;
        for (int g = 0; g < p.n_devs; ++g) {
            a0 += p.in[g][i];
            a1 += p.in[g][i + bd];
        }
        h_out[i]      = a0;
        h_out[i + bd] = a1;
    }
    for (; i < n; i += bd) {
        float acc = 0.0f;
        for (int g = 0; g < p.n_devs; ++g) { acc += p.in[g][i]; }
        h_out[i] = acc;
    }
    __syncthreads();
    if (tid == 0) {
        nc_sys_store_u32(f_out, s);
    }
}

__global__ void tp_read_wide_write_mapped_kernel(const volatile float * h_src, float * __restrict__ streams,
                                                 const float * __restrict__ ret, const float * __restrict__ wfac,
                                                 volatile uint32_t * __restrict__ f_out,
                                                 const uint32_t * __restrict__ d_seq, int n_embd, int n_streams,
                                                 int T) {
    __shared__ float s_ret[16];
    __shared__ float s_wfac[16];
    const uint32_t s = *d_seq;
    const int tid = (int) threadIdx.x, bd = (int) blockDim.x;
    if (tid == 0) {
        while (nc_sys_load_u32(f_out) < s) {}
        __threadfence_system();
    }
    if (tid < n_streams && tid < 16) {
        s_ret[tid]  = ret[tid];
        s_wfac[tid] = wfac[tid];
    }
    __syncthreads();
    for (int t = 0; t < T; ++t) {
        float *                st = streams + (size_t) t * n_streams * n_embd;
        const volatile float * up = h_src + (size_t) t * n_embd;
        for (int i = tid; i < n_embd; i += bd) {
            const float u = up[i];
            for (int ss = 0; ss < n_streams; ++ss) {
                const size_t at = (size_t) ss * n_embd + i;
                st[at] = st[at] * s_ret[ss] + u * s_wfac[ss];
            }
        }
    }
}

__global__ void tp_read_mapped2_kernel(const volatile float * h_src, float * __restrict__ dst1, int n1,
                                       float * __restrict__ dst2, int n2, volatile uint32_t * __restrict__ f_out,
                                       const uint32_t * __restrict__ d_seq) {
    const uint32_t s = *d_seq;
    const int tid = (int) threadIdx.x, bd = (int) blockDim.x;
    if (tid == 0) {
        while (nc_sys_load_u32(f_out) < s) {}
        __threadfence_system();
    }
    __syncthreads();
    int i = tid;
    for (; i + 3 * bd < n1; i += 4 * bd) {
        const float v0 = h_src[i], v1 = h_src[i + bd], v2 = h_src[i + 2 * bd], v3 = h_src[i + 3 * bd];
        dst1[i] = v0; dst1[i + bd] = v1; dst1[i + 2 * bd] = v2; dst1[i + 3 * bd] = v3;
    }
    for (; i < n1; i += bd) { dst1[i] = h_src[i]; }
    i = tid;
    for (; i + 3 * bd < n2; i += 4 * bd) {
        const float v0 = h_src[n1 + i], v1 = h_src[n1 + i + bd], v2 = h_src[n1 + i + 2 * bd], v3 = h_src[n1 + i + 3 * bd];
        dst2[i] = v0; dst2[i + bd] = v1; dst2[i + 2 * bd] = v2; dst2[i + 3 * bd] = v3;
    }
    for (; i < n2; i += bd) { dst2[i] = h_src[n1 + i]; }
}

__global__ void tp_logits_max_local_kernel(const float * __restrict__ part_max, const int32_t * __restrict__ part_id,
                                           int n_parts, int id_offset, volatile float * __restrict__ out_val,
                                           volatile int32_t * __restrict__ out_id,
                                           volatile uint32_t * __restrict__ flag,
                                           const uint32_t * __restrict__ d_seq, int t_idx) {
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
            nc_sys_store_u32(flag, *d_seq);
        }
    }
}

__global__ void tp_argmax_final_kernel(TpArgmaxPtrs p, int32_t * __restrict__ argmax_out,
                                       const uint32_t * __restrict__ d_seq, int T) {
    if (threadIdx.x == 0u) {
        const uint32_t s = *d_seq;
        for (int g = 0; g < p.n_devs; ++g) {
            while (nc_sys_load_u32(p.flags[g]) < s) {}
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

__global__ void tp_sumexp_with_mx_kernel(const float * __restrict__ logits, int n_vocab, float mx,
                                         nc_sumexp_t * __restrict__ part_sum) {
    __shared__ nc_sumexp_t s_sum[256];
    const int tid = (int) threadIdx.x;
    nc_sumexp_t sum = (nc_sumexp_t) 0;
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
    s_sum[tid] = sum;
    __syncthreads();
    for (int st = (int) blockDim.x >> 1; st > 0; st >>= 1) {
        if (tid < st) { s_sum[tid] += s_sum[tid + st]; }
        __syncthreads();
    }
    if (tid == 0) { part_sum[blockIdx.x] = s_sum[0]; }
}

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
#if !defined(_MSC_VER) && defined(__SIZEOF_INT128__)
    return (uint64_t) ((__uint128_t) a * (uint64_t) b / c);
#else
    return (uint64_t) ((long double) a * (long double) b / (long double) c);
#endif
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
    uint8_t * d = nullptr;
    uint32_t  type = 0;
    int64_t   n_in = 0, n_out = 0;
    uint64_t  rb = 0, expert_stride = 0;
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
    float * exp_up = nullptr, * router_wts = nullptr;
    float * xd = nullptr, * x16_scale = nullptr;
    __half * x16 = nullptr;
    float * part_max = nullptr, * mx_scalar = nullptr, * ptop_scalar = nullptr;
    nc_sumexp_t * part_sum = nullptr;
    int32_t * router_ids = nullptr;
    int32_t * moe_uniq_eids = nullptr, * moe_exp_off = nullptr, * moe_sorted_pairs = nullptr, * moe_n_uniq = nullptr;
    int32_t * d_tokens = nullptr, * argmax_buf = nullptr;
    int64_t * d_pos0 = nullptr;
    uint32_t * d_seq = nullptr;
    int32_t * xq = nullptr;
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
    std::vector<uint64_t> ssd_gen;
    std::vector<int32_t>  slot_eid;
    std::vector<int32_t>  eid_slot;
    std::vector<uint32_t> exp_hits;
    std::vector<int32_t>  vram_slot_of;
    std::vector<int32_t>  vram_slot_eid;
    std::vector<int32_t>  ram_slot_of;
    std::vector<uint32_t> exp_score_h;
    std::vector<uint64_t> exp_last_seen_h;
    const uint8_t * h_up_src = nullptr;
    const uint8_t * h_dn_src = nullptr;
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

    float * attn_norm = nullptr, * hc_attn_read = nullptr, * hc_attn_write = nullptr, * hc_attn_ret = nullptr;
    float * ssm_conv_w = nullptr, * ssm_a = nullptr, * ssm_dt = nullptr, * ssm_norm = nullptr;
    float * idx_q_norm_w = nullptr, * idx_q_norm_b = nullptr, * idx_k_norm_w = nullptr, * idx_k_norm_b = nullptr;
    float * ffn_norm = nullptr, * hc_ffn_read = nullptr, * hc_ffn_write = nullptr, * hc_ffn_ret = nullptr;
    float * hc_moe_read = nullptr, * ffn_pre_exp_norm = nullptr, * ffn_routed_norm = nullptr;
    float * router_bias_d = nullptr;
    float * nextn_enorm = nullptr, * nextn_hnorm = nullptr, * nextn_norm = nullptr;
};

struct DevCtx {
    int          runtime = 0;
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
    Workspace    ws;
    DevMat       output_tp;
    float *      output_norm_tp = nullptr;
    float *      hc_head_read_tp = nullptr;
    // Mapped pinned buffers for TP AllReduce / argmax (host + device pointers)
    float *      h_ar_in = nullptr;
    float *      d_ar_in = nullptr;
    uint32_t *   h_ar_f = nullptr;
    uint32_t *   d_ar_f = nullptr;
    float *      h_tp_v = nullptr;
    float *      d_tp_v = nullptr;
    int32_t *    h_tp_id = nullptr;
    int32_t *    d_tp_id = nullptr;
    // Per-device pinned staging ring for SSD-tier experts
    uint8_t *    ssd_ring_up_h = nullptr;
    uint8_t *    ssd_ring_dn_h = nullptr;
    uint8_t *    ssd_ring_up_d = nullptr;
    uint8_t *    ssd_ring_dn_d = nullptr;
    uint64_t     ssd_ring_up_stride = 0, ssd_ring_dn_stride = 0;
    int          ssd_ring_slots = 0;
    // Per-device VRAM staging buffer for plain-RAM / SSD experts on Intel SYCL
    uint8_t *    dev_stage_up_d = nullptr;
    uint8_t *    dev_stage_dn_d = nullptr;
    uint64_t     dev_stage_up_stride = 0, dev_stage_dn_stride = 0;
    int          dev_stage_slots = 0;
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
            devs_[i].integrated = query_device_integrated(devs_[i].runtime, prop);
#if defined(MAYA_USE_SYCL)
            devs_[i].can_map_host = false;
#else
            devs_[i].can_map_host = (prop.canMapHostMemory != 0);
#endif
            devs_[i].arch = hip_arch_short(prop);
#if defined(MAYA_USE_HIP)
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
#else
            devs_[i].has_wmma = (prop.major >= 7) && (no_wmma_env != 1);
#endif
            devs_[i].ws.has_wmma = devs_[i].has_wmma;
            devs_[i].ws.integrated = devs_[i].integrated;
            int mem_clk = 1, bus_w = 1;
            cudaDeviceGetAttribute(&mem_clk, cudaDevAttrMemoryClockRate, devs_[i].runtime);
            cudaDeviceGetAttribute(&bus_w, cudaDevAttrGlobalMemoryBusWidth, devs_[i].runtime);
            if (mem_clk > 0 && bus_w > 0) {
                dev_bw[i] = (uint64_t) mem_clk * (uint64_t) bus_w;
            }
            NCCK(cudaStreamCreateWithFlags(&devs_[i].stream, cudaStreamNonBlocking));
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
        // Workspace + verify-window + CUDA allocator margin per device
        const uint64_t vw_max_bytes = (uint64_t) kVerifyWindow *
                                      ((uint64_t) 32 * (uint64_t) (3 * (int64_t) hp.gdp_channels() + G_ * Vh_ * K_) * sizeof(float));
        const uint64_t ws_margin_0 = (256ull << 20) + vw_max_bytes;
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

        const int exp_vram_pct = env_pct("MAYA_NC_GPU_EXPERTS_VRAM");
        const int exp_ram_pct  = env_pct("MAYA_NC_GPU_EXPERTS_RAM");
        const size_t qkv_sz = (size_t) std::max<int64_t>({hp.gdp_channels(), H_ * D_, H_ * Vd_, 2 * E_, 1});
        const size_t buf_sz = (size_t) std::max<int64_t>({(int64_t) Fdense_, Fx_, (int64_t) k_ * L_, 1});
        const size_t q8_max_in = (size_t) std::max<int64_t>({2 * E_, H_ * Vd_, (int64_t) Fdense_, Fx_, L_,
                                                            (int64_t) std::max<uint32_t>(1, k_) * Fx_, 128});
        int pre_hip_batch_max = kBatchMax;
#if defined(MAYA_USE_HIP)
        const uint64_t per_tok_f =
            (uint64_t) (S_ * E_ + 7 * E_ + (int64_t) qkv_sz + hp.gdp_channels() + (int64_t) buf_sz +
                        3 * GdpV_ + std::max<int64_t>(G_, 1) + G_ * R_ + E_ + Ih_ * Id_ + 2 * Id_ + Ih_ +
                        D_ + Vd_ + H_ * Vd_ + 3 * L_ + E_ + (int64_t) n_exp_ +
                        (int64_t) std::max<uint32_t>(1, k_) * Fx_ + (int64_t) std::max<uint32_t>(1, k_) * 3 +
                        (int64_t) (q8_max_in / 4u) + (int64_t) (q8_max_in / 32u) +
                        (int64_t) ((q8_max_in + 1u) / 2u) + 2);
        const uint64_t per_tok_b = per_tok_f * sizeof(float);
        if (devs_.size() == 1 && !devs_[0].integrated && !use_vram_stage_) {
            const uint64_t headroom =
                devs_[0].budget > gpu0_fixed + total_mand_est ? (devs_[0].budget - gpu0_fixed - total_mand_est) : 0;
            const int target_cap = std::min<int>(512, std::max<int>(kBatchMax, (int) opt.n_ubatch));
            if (const char * bm_env = std::getenv("MAYA_NC_BATCH_MAX")) {
                const int bm = std::atoi(bm_env);
                if (bm >= kBatchMax && bm <= 512) { pre_hip_batch_max = bm; }
            } else if (headroom >= (2ull << 30)) {
                while (pre_hip_batch_max * 2 <= target_cap) {
                    const int next_b = pre_hip_batch_max * 2;
                    const uint64_t extra_b = (uint64_t) (next_b - kBatchMax) * per_tok_b + (32ull << 20);
                    if (extra_b <= headroom / 8u) {
                        pre_hip_batch_max = next_b;
                    } else {
                        break;
                    }
                }
            }
            if (pre_hip_batch_max > kBatchMax) {
                const uint64_t extra_b = (uint64_t) (pre_hip_batch_max - kBatchMax) * per_tok_b + (32ull << 20);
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
                const int target_cap = std::min<int>(512, std::max<int>(kBatchMax, (int) opt.n_ubatch));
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
                    if (bm >= kBatchMax && bm <= 512) { mixed_bm = bm; }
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

        auto tp_partition = [](int64_t total, int n_dev, int64_t align,
                               std::vector<int64_t> & off, std::vector<int64_t> & cnt) -> bool {
            off.assign((size_t) n_dev, 0);
            cnt.assign((size_t) n_dev, 0);
            if (total == 0) { return true; }
            if (align <= 0 || (total % align) != 0) { return false; }
            const int64_t units = total / align;
            if (units < n_dev) { return false; }
            const int64_t base = units / n_dev;
            const int64_t rem  = units % n_dev;
            int64_t cur = 0;
            for (int d = 0; d < n_dev; ++d) {
                const int64_t u = base + (d >= n_dev - rem ? 1 : 0);
                off[(size_t) d] = cur;
                cnt[(size_t) d] = u * align;
                cur += cnt[(size_t) d];
            }
            return cur == total;
        };

        const int N_dev  = (int) devs_.size();
        bool tp_homog = true;
        for (size_t i = 1; i < devs_.size(); ++i) {
            if (devs_[i].integrated != devs_[0].integrated) { tp_homog = false; break; }
#if defined(MAYA_USE_HIP)
            if (devs_[i].arch != devs_[0].arch) { tp_homog = false; break; }
#endif
        }
        std::vector<int64_t> cand_h_off, cand_h_cnt, cand_fx_off, cand_fx_cnt, cand_fd_off, cand_fd_cnt, cand_nv_off, cand_nv_cnt;
        const int64_t fx_align = (Fx_ > 0 && (Fx_ % 256) == 0 && Fx_ >= 256 * N_dev) ? 256 : 32;
        bool tp_dims_ok = (!mixed_helper_ && N_dev > 1 && N_dev <= kMaxTpDevs && tp_homog && opt.layer_counts.empty() && !force_offload &&
                           (G_ % N_dev) == 0 && ((GdpV_ / N_dev) % 32) == 0 &&
                           tp_partition(H_, N_dev, 1, cand_h_off, cand_h_cnt) &&
                           tp_partition(Fx_, N_dev, fx_align, cand_fx_off, cand_fx_cnt) &&
                           tp_partition(Fdense_, N_dev, 32, cand_fd_off, cand_fd_cnt) &&
                           tp_partition(hp.n_vocab, N_dev, 1, cand_nv_off, cand_nv_cnt));
        if (tp_dims_ok) {
            for (int d = 0; d < N_dev; ++d) {
                if (((cand_h_cnt[(size_t) d] * Vd_) % 32) != 0) { tp_dims_ok = false; break; }
            }
        }
        if (tp_env != 0 && tp_dims_ok) {
            std::vector<uint64_t> tp_sharded_d((size_t) N_dev, 0);
            uint64_t tp_replicated_bytes = 0;
            uint32_t trunk_gdp = 0, trunk_sparse = 0;
            auto add_s_frac = [&](const gguf_tensor * p, int64_t total, const std::vector<int64_t> & cnts) {
                if (!p || total <= 0) { return; }
                for (int d = 0; d < N_dev; ++d) {
                    tp_sharded_d[(size_t) d] += mul_div_u64(p->nbytes, (uint64_t) cnts[(size_t) d], (uint64_t) total);
                }
            };
            auto add_s_eq = [&](const gguf_tensor * p) {
                if (!p) { return; }
                for (int d = 0; d < N_dev; ++d) { tp_sharded_d[(size_t) d] += p->nbytes / (uint64_t) N_dev; }
            };
            auto add_r = [&](const gguf_tensor * p) { if (p) tp_replicated_bytes += p->nbytes; };
            for (uint32_t il = 0; il < n_layer_; ++il) {
                const layer_tensors & lt = m.layers[il];
                add_r(lt.attn_norm); add_r(lt.hc_attn_read); add_r(lt.hc_attn_write); add_r(lt.hc_attn_mix);
                if (lt.mixer == mixer_kind::gdp) {
                    ++trunk_gdp;
                    add_s_eq(lt.wq); add_s_eq(lt.wo);
                    add_s_eq(lt.wk); add_s_eq(lt.wv); add_s_eq(lt.wgate);
                    add_s_eq(lt.ssm_alpha); add_s_eq(lt.ssm_beta);
                    add_s_eq(lt.ssm_conv1d); add_s_eq(lt.ssm_a); add_s_eq(lt.ssm_dt); add_s_eq(lt.ssm_norm);
                } else {
                    ++trunk_sparse;
                    add_s_frac(lt.wq, H_, cand_h_cnt); add_s_frac(lt.wo, H_, cand_h_cnt);
                    add_r(lt.wk); add_r(lt.wv);
                    add_r(lt.idx_q_b); add_r(lt.idx_k); add_r(lt.idx_proj);
                    add_r(lt.idx_q_norm_w); add_r(lt.idx_q_norm_b); add_r(lt.idx_k_norm_w); add_r(lt.idx_k_norm_b);
                }
                if (lt.ffn != ffn_kind::none) {
                    add_r(lt.ffn_norm); add_r(lt.hc_ffn_read); add_r(lt.hc_ffn_write); add_r(lt.hc_ffn_mix);
                    if (lt.ffn == ffn_kind::dense) {
                        add_s_frac(lt.ffn_up, Fdense_, cand_fd_cnt); add_s_frac(lt.ffn_down, Fdense_, cand_fd_cnt);
                    } else {
                        add_r(lt.hc_moe_read); add_r(lt.ffn_pre_exp_norm); add_r(lt.ffn_exp_probs_b); add_r(lt.ffn_routed_norm);
                        add_r(lt.ffn_gate_inp); add_r(lt.ffn_latent_down); add_r(lt.ffn_latent_up);
                        add_s_frac(lt.ffn_up_shexp, Fx_, cand_fx_cnt); add_s_frac(lt.ffn_down_shexp, Fx_, cand_fx_cnt);
                        add_s_frac(lt.ffn_up_exps, Fx_, cand_fx_cnt); add_s_frac(lt.ffn_down_exps, Fx_, cand_fx_cnt);
                    }
                }
            }
            const uint64_t tp_states_per_dev = (uint64_t) trunk_gdp * (gdp_state_bytes / (uint64_t) N_dev) +
                                               (uint64_t) trunk_sparse * kv_state_bytes;
            bool tp_fits = true;
            for (int d = 0; d < N_dev; ++d) {
                const uint64_t tp_out_slice = mul_div_u64(m.output->nbytes, (uint64_t) cand_nv_cnt[(size_t) d], (uint64_t) hp.n_vocab);
                const uint64_t ws_m = (d == 0) ? (ws_margin_0 + (64ull << 20)) : (ws_margin_n + (64ull << 20));
                const uint64_t g0_x = (d == 0) ? (m.token_embd->nbytes + (64ull << 20) +
                                                  (mtp_ ? mtp_mand_bytes + mtp_exp_bytes + kv_state_bytes : 0))
                                               : 0ull;
                const uint64_t need_d = tp_sharded_d[(size_t) d] + tp_replicated_bytes +
                                        tp_states_per_dev + tp_out_slice + ws_m + g0_x;
                if (need_d > devs_[(size_t) d].budget) { tp_fits = false; break; }
            }
            if (tp_fits) {
                tp_ = true;
                tp_n_ = N_dev;
                G_loc_ = G_ / N_dev;
                GdpD_loc_ = G_loc_ * K_;
                GdpV_loc_ = G_loc_ * Vh_;
                tp_h_off_  = std::move(cand_h_off);  tp_h_cnt_  = std::move(cand_h_cnt);
                tp_fx_off_ = std::move(cand_fx_off); tp_fx_cnt_ = std::move(cand_fx_cnt);
                tp_fd_off_ = std::move(cand_fd_off); tp_fd_cnt_ = std::move(cand_fd_cnt);
                tp_nv_off_ = std::move(cand_nv_off); tp_nv_cnt_ = std::move(cand_nv_cnt);
                H_loc_ = tp_h_cnt_[0];
                Fx_loc_ = tp_fx_cnt_[0];
                n_vocab_loc_ = tp_nv_cnt_[0];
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
        auto upload_mat_dev = [&](const gguf_tensor * tp, int di, uint64_t & up) -> DevMat {
            DevMat dm;
            if (!tp) { return dm; }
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
            const int64_t ch_loc = 4 * GdpD_loc_ + 3 * GdpV_loc_;
            std::vector<float> out((size_t) ch_loc * 4u);
            auto copy_blk = [&](int64_t src_ch, int64_t dst_ch, int64_t n_ch) {
                std::memcpy(out.data() + (size_t) dst_ch * 4u, full.data() + (size_t) src_ch * 4u,
                            (size_t) n_ch * 4u * sizeof(float));
            };
            copy_blk((int64_t) di * GdpD_loc_, 0, GdpD_loc_);
            for (int r = 0; r < 3; ++r) {
                copy_blk(GdpD_ + (int64_t) r * GdpD_ + (int64_t) di * GdpD_loc_,
                         GdpD_loc_ + (int64_t) r * GdpD_loc_, GdpD_loc_);
            }
            for (int r = 0; r < 3; ++r) {
                copy_blk(4 * GdpD_ + (int64_t) r * GdpV_ + (int64_t) di * GdpV_loc_,
                         4 * GdpD_loc_ + (int64_t) r * GdpV_loc_, GdpV_loc_);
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
                        l.exp_tier.assign(n_exp_, 2);
                        l.backing_tier.assign(n_exp_, 2);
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
                                NCCK(cudaMemcpy(l.up_vram_d, l.h_up_src, ub, cudaMemcpyHostToDevice));
                                NCCK(cudaMemcpy(l.dn_vram_d, l.h_dn_src, db, cudaMemcpyHostToDevice));
                                allocs_.emplace_back(di, l.up_vram_d);
                                allocs_.emplace_back(di, l.dn_vram_d);
                                uploaded_vram += ub + db;
                                l.n_vram_slots = n_vram;
                                l.slot_eid.resize(n_vram);
                                l.vram_slot_eid.resize(n_vram, -1);
                                for (uint32_t e = 0; e < n_vram; ++e) {
                                    l.exp_tier[e] = 0;
                                    l.slot_eid[e] = (int32_t) e;
                                    l.eid_slot[e] = (int32_t) e;
                                    l.vram_slot_of[e] = (int32_t) e;
                                    l.vram_slot_eid[e] = (int32_t) e;
                                    l.up_ptrs_h[e] = l.up_vram_d + (size_t) e * l.up_stride;
                                    l.dn_ptrs_h[e] = l.dn_vram_d + (size_t) e * l.dn_stride;
                                }
                                if (!t.is_mtp) { exp_vram_cnt += n_vram; }
                            }
                            const uint32_t n_rem = n_exp_ - n_vram;
                            uint32_t try_ram = std::min(n_rem, std::min(ram_quota, (uint32_t) (ram_rem / pair_bytes)));
#if defined(MAYA_USE_SYCL)
                            if (use_vram_stage_) {
                                if (try_ram > 0) {
                                    const size_t ub = (size_t) try_ram * l.up_stride;
                                    const size_t db = (size_t) try_ram * l.dn_stride;
                                    uint8_t * up_ram_h = static_cast<uint8_t *>(::maya::sycl_compat::nc::plain_ram_alloc(ub));
                                    uint8_t * dn_ram_h = static_cast<uint8_t *>(::maya::sycl_compat::nc::plain_ram_alloc(db));
                                    if (up_ram_h && dn_ram_h) {
                                        std::memcpy(up_ram_h, l.h_up_src + (size_t) n_vram * l.up_stride, ub);
                                        std::memcpy(dn_ram_h, l.h_dn_src + (size_t) n_vram * l.dn_stride, db);
                                        plain_ram_allocs_.push_back(up_ram_h);
                                        plain_ram_allocs_.push_back(dn_ram_h);
                                        ram_bytes_pinned += ub + db;
                                        ram_rem -= (uint64_t) try_ram * pair_bytes;
                                        for (uint32_t j = 0; j < try_ram; ++j) {
                                            const uint32_t e = n_vram + j;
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
                                        std::memcpy(l.up_ram_h, l.h_up_src + (size_t) n_vram * l.up_stride, ub);
                                        std::memcpy(l.dn_ram_h, l.h_dn_src + (size_t) n_vram * l.dn_stride, db);
                                        host_pinned_allocs_.push_back(l.up_ram_h);
                                        host_pinned_allocs_.push_back(l.dn_ram_h);
                                        ram_bytes_pinned += ub + db;
                                        ram_rem -= (uint64_t) try_ram * pair_bytes;
                                        got_ram = try_ram;
                                        l.n_ram_slots = got_ram;
                                        for (uint32_t j = 0; j < got_ram; ++j) {
                                            const uint32_t e = n_vram + j;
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
            layers_tp_.resize(n_layer_);
            for (uint32_t il = 0; il < n_layer_; ++il) {
                const layer_tensors & t = m.layers[il];
                layers_tp_[il].resize((size_t) tp_n_);
                int g_idx = -1, s_idx = -1;
                if (t.mixer == mixer_kind::gdp) { g_idx = (int) gdp_count_++; }
                else { s_idx = (int) sparse_count_++; }
                if (t.ffn == ffn_kind::moe) {
                    ++moe_layers;
                    exp_vram_cnt += n_exp_;
                }
                total_model_bytes += layer_bytes[il];
                for (int di = 0; di < tp_n_; ++di) {
                    LayerGpu & l = layers_tp_[il][(size_t) di];
                    l.di = di;
                    l.mixer = t.mixer;
                    l.ffn = t.ffn;
                    l.is_mtp = false;
                    l.ffn_width = hp.n_ff_exp[il] ? hp.n_ff_exp[il] : hp.n_ff[il];
                    l.gdp_index = g_idx;
                    l.sparse_index = s_idx;

                    l.attn_norm = upload_float_dev(*t.attn_norm, di, uploaded_vram);
                    l.hc_attn_read = upload_float_dev(*t.hc_attn_read, di, uploaded_vram);
                    l.hc_attn_write = upload_float_dev(*t.hc_attn_write, di, uploaded_vram);
                    l.hc_attn_ret = upload_diag_dev(*t.hc_attn_mix, di, uploaded_vram);
                    if (t.mixer == mixer_kind::gdp) {
                        l.wq = upload_row_slice(t.wq, di, (int64_t) di * GdpD_loc_, GdpD_loc_, uploaded_vram);
                        l.wk = upload_multi_row_slice(t.wk, di, (int) R_, GdpD_, (int64_t) di * GdpD_loc_, GdpD_loc_, uploaded_vram);
                        l.wv = upload_multi_row_slice(t.wv, di, (int) R_, GdpV_, (int64_t) di * GdpV_loc_, GdpV_loc_, uploaded_vram);
                        l.wgate = upload_row_slice(t.wgate, di, (int64_t) di * GdpV_loc_, GdpV_loc_, uploaded_vram);
                        l.ssm_alpha = upload_row_slice(t.ssm_alpha, di, (int64_t) di * G_loc_, G_loc_, uploaded_vram);
                        l.ssm_beta = upload_multi_row_slice(t.ssm_beta, di, (int) R_, G_, (int64_t) di * G_loc_, G_loc_, uploaded_vram);
                        l.ssm_conv_w = upload_gdp_conv_slice(t.ssm_conv1d, di, uploaded_vram);
                        l.ssm_a = upload_vec_slice(t.ssm_a, di, (int64_t) di * G_loc_, G_loc_, uploaded_vram);
                        l.ssm_dt = upload_vec_slice(t.ssm_dt, di, (int64_t) di * G_loc_, G_loc_, uploaded_vram);
                        l.ssm_norm = upload_vec_slice(t.ssm_norm, di, (int64_t) di * GdpV_loc_, GdpV_loc_, uploaded_vram);
                        l.wo = upload_col_slice(t.wo, di, (int64_t) di * GdpV_loc_, GdpV_loc_, uploaded_vram);
                    } else {
                        const int64_t h_off = tp_h_off_[(size_t) di];
                        const int64_t h_cnt = tp_h_cnt_[(size_t) di];
                        l.wq = upload_row_slice(t.wq, di, h_off * D_, h_cnt * D_, uploaded_vram);
                        l.wk = upload_mat_dev(t.wk, di, uploaded_vram);
                        l.wv = upload_mat_dev(t.wv, di, uploaded_vram);
                        l.idx_q_b = upload_mat_dev(t.idx_q_b, di, uploaded_vram);
                        l.idx_k = upload_mat_dev(t.idx_k, di, uploaded_vram);
                        l.idx_proj = upload_mat_dev(t.idx_proj, di, uploaded_vram);
                        l.idx_q_norm_w = upload_float_dev(*t.idx_q_norm_w, di, uploaded_vram);
                        l.idx_q_norm_b = upload_float_dev(*t.idx_q_norm_b, di, uploaded_vram);
                        l.idx_k_norm_w = upload_float_dev(*t.idx_k_norm_w, di, uploaded_vram);
                        l.idx_k_norm_b = upload_float_dev(*t.idx_k_norm_b, di, uploaded_vram);
                        l.wo = upload_col_slice(t.wo, di, h_off * Vd_, h_cnt * Vd_, uploaded_vram);
                    }
                    if (t.ffn != ffn_kind::none) {
                        l.ffn_norm = upload_float_dev(*t.ffn_norm, di, uploaded_vram);
                        l.hc_ffn_read = upload_float_dev(*t.hc_ffn_read, di, uploaded_vram);
                        l.hc_ffn_write = upload_float_dev(*t.hc_ffn_write, di, uploaded_vram);
                        l.hc_ffn_ret = upload_diag_dev(*t.hc_ffn_mix, di, uploaded_vram);
                        if (t.ffn == ffn_kind::dense) {
                            std::vector<int64_t> fd_off, fd_cnt;
                            tp_partition(l.ffn_width, tp_n_, 32, fd_off, fd_cnt);
                            const int64_t w_off = fd_off[(size_t) di];
                            const int64_t w_loc = fd_cnt[(size_t) di];
                            l.ffn_width = (uint32_t) w_loc;
                            l.ffn_up = upload_row_slice(t.ffn_up, di, w_off, w_loc, uploaded_vram);
                            l.ffn_down = upload_col_slice(t.ffn_down, di, w_off, w_loc, uploaded_vram);
                        } else {
                            const int64_t fx_off = tp_fx_off_[(size_t) di];
                            const int64_t fx_loc = tp_fx_cnt_[(size_t) di];
                            l.hc_moe_read = upload_float_dev(*t.hc_moe_read, di, uploaded_vram);
                            l.ffn_pre_exp_norm = upload_float_dev(*t.ffn_pre_exp_norm, di, uploaded_vram);
                            l.router_bias_d = upload_float_dev(*t.ffn_exp_probs_b, di, uploaded_vram);
                            l.ffn_routed_norm = upload_float_dev(*t.ffn_routed_norm, di, uploaded_vram);
                            l.ffn_gate_inp = upload_mat_dev(t.ffn_gate_inp, di, uploaded_vram);
                            l.ffn_latent_down = upload_mat_dev(t.ffn_latent_down, di, uploaded_vram);
                            l.ffn_latent_up = upload_mat_dev(t.ffn_latent_up, di, uploaded_vram);
                            l.ffn_up_shexp = upload_row_slice(t.ffn_up_shexp, di, fx_off, fx_loc, uploaded_vram);
                            l.ffn_down_shexp = upload_col_slice(t.ffn_down_shexp, di, fx_off, fx_loc, uploaded_vram);

                            // Sharded MXFP4 experts
                            const uint64_t up_rb = row_bytes(t.ffn_up_exps->type, L_);
                            const uint64_t up_st_full = up_rb * (uint64_t) Fx_;
                            const uint64_t up_st_loc  = up_rb * (uint64_t) fx_loc;
                            cudaSetDevice(devs_[(size_t) di].runtime);
                            uint8_t * p_up = nullptr;
                            NCCK(cudaMalloc(&p_up, (size_t) n_exp_ * up_st_loc));
                            NCCK(cudaMemcpy2D(p_up, up_st_loc, t.ffn_up_exps->data + (size_t) fx_off * up_rb,
                                            up_st_full, up_st_loc, (size_t) n_exp_, cudaMemcpyHostToDevice));
                            allocs_.emplace_back(di, p_up);
                            uploaded_vram += (uint64_t) n_exp_ * up_st_loc;
                            l.ffn_up_exps = {p_up, t.ffn_up_exps->type, L_, fx_loc, up_rb, up_st_loc};

                            const uint64_t dn_rb_full = row_bytes(t.ffn_down_exps->type, Fx_);
                            const uint64_t dn_rb_loc  = row_bytes(t.ffn_down_exps->type, fx_loc);
                            const uint64_t dn_st_loc  = dn_rb_loc * (uint64_t) L_;
                            const size_t   dn_off_b   = (size_t) row_bytes(t.ffn_down_exps->type, fx_off);
                            uint8_t * p_dn = nullptr;
                            NCCK(cudaMalloc(&p_dn, (size_t) n_exp_ * dn_st_loc));
                            NCCK(cudaMemcpy2D(p_dn, dn_rb_loc, t.ffn_down_exps->data + dn_off_b,
                                            dn_rb_full, dn_rb_loc, (size_t) n_exp_ * (size_t) L_,
                                            cudaMemcpyHostToDevice));
                            allocs_.emplace_back(di, p_dn);
                            uploaded_vram += (uint64_t) n_exp_ * dn_st_loc;
                            l.ffn_down_exps = {p_dn, t.ffn_down_exps->type, fx_loc, L_, dn_rb_loc, dn_st_loc};
                        }
                    }
                }
            }
            if (mtp_) {
                std::vector<uint64_t> mtp_vram_rem(devs_.size(), devs_[0].budget);
                std::vector<uint32_t> mtp_moe_rem(devs_.size(), 1u);
                uint64_t mtp_ram_rem = 0;
                upload_pipeline_layer(m.layers[n_layer_], n_layer_, 0, mtp_layer_, mtp_vram_rem, mtp_ram_rem, n_exp_, 0u);
            }
            token_embd_ = upload_mat_dev(m.token_embd, 0, uploaded_vram);
            total_model_bytes += m.token_embd->nbytes + m.output->nbytes + m.output_norm->nbytes + m.hc_head_read->nbytes;
            for (int di = 0; di < tp_n_; ++di) {
                devs_[(size_t) di].output_tp = upload_row_slice(m.output, di, tp_nv_off_[(size_t) di],
                                                                tp_nv_cnt_[(size_t) di], uploaded_vram);
                devs_[(size_t) di].output_norm_tp = upload_float_dev(*m.output_norm, di, uploaded_vram);
                devs_[(size_t) di].hc_head_read_tp = upload_float_dev(*m.hc_head_read, di, uploaded_vram);
            }
            output_norm_ = devs_[0].output_norm_tp;
            hc_head_read_ = devs_[0].hc_head_read_tp;
            if (mtp_) {
                if (!m.mtp_token_embd || m.mtp_token_embd == m.token_embd) {
                    mtp_token_embd_ = token_embd_;
                } else {
                    mtp_token_embd_ = upload_mat_dev(m.mtp_token_embd, 0, uploaded_vram);
                    total_model_bytes += m.mtp_token_embd->nbytes;
                }
                if (!m.mtp_output || m.mtp_output == m.output) {
                    mtp_output_shared_ = true;
                } else {
                    mtp_output_ = upload_mat_dev(m.mtp_output, 0, uploaded_vram);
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
                size_t d = 0;
                uint64_t cur_load = 0;
                for (uint32_t il = 0; il < n_layer_; ++il) {
                    while (d + 1 < devs_.size() &&
                           (cur_load + cost_vec[il] > cap[d] ||
                            (cur_load > 0 && cur_load + cost_vec[il] / 2 > target[d]))) {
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
                        if (vram_exp_rem[d] > 0) {
                            const int max_by_quarter = (int) ((vram_exp_rem[d] / 4u) / pair_b);
                            s = std::min(s, std::max<int>((int) std::max<uint32_t>(1u, k_), max_by_quarter));
                        } else {
                            s = (int) std::max<uint32_t>(1u, k_);
                        }
                        s = std::min<int>(s, (int) n_exp_);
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
            if (token_embd_on_host_ && m.token_embd) {
                total_model_bytes += m.token_embd->nbytes;
            }
            if (any_host_stage) {
                const uint64_t up_st = row_bytes(T_MXFP4, L_) * (uint64_t) Fx_;
                const uint64_t dn_st = row_bytes(T_MXFP4, Fx_) * (uint64_t) L_;
                idx_batch_max_ = 1;
#if defined(MAYA_USE_HIP)
        if (batch_max_ > kBatchMax && n_ctx_ > 0) {
            const uint64_t row_b = (uint64_t) n_ctx_ * sizeof(float) + (uint64_t) topk_ * sizeof(int32_t);
            const uint64_t cap_b = 32ull << 20;  // cap extra batched-indexer scratch at 32 MiB
            const int max_b = (int) std::min<uint64_t>(64ull, std::max<uint64_t>(1ull, cap_b / std::max<uint64_t>(1ull, row_b)));
            idx_batch_max_ = std::min<int>(batch_max_, max_b);
        }
#endif
        for (size_t di_idx = 0; di_idx < devs_.size(); ++di_idx) {
                    bool dev_needs = false;
                    for (const auto & l : layers_) {
                        if (l.di == (int) di_idx && l.has_host_stage) { dev_needs = true; break; }
                    }
                    if (mtp_ && di_idx == 0 && mtp_layer_.has_host_stage) { dev_needs = true; }
                    if (!dev_needs) { continue; }
                    DevCtx & d = devs_[di_idx];
                    cudaSetDevice(d.runtime);
                    const int s = std::max<int>(want_stage_slots[di_idx], (int) std::max<uint32_t>(1u, k_));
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
            bool any_hybrid = false;
            for (bool h : dev_has_hybrid) { if (h) { any_hybrid = true; break; } }
            const int promote_env = env_flag("MAYA_NC_EXP_PROMOTE");
            promote_enabled_ = !use_vram_stage_ && !mixed_helper_ && any_hybrid && (promote_env != 0);
        }
        weights_bytes_ = uploaded_vram;
        ram_bytes_ += ram_bytes_pinned;

        // workspaces per device
        if (!mixed_helper_) { batch_max_ = kBatchMax; }
#if defined(MAYA_USE_HIP)
        if (pre_hip_batch_max > kBatchMax && !tp_ && !mixed_helper_ && !use_vram_stage_) {
            batch_max_ = pre_hip_batch_max;
        } else if (!tp_ && !any_ssd && !mixed_helper_ && !promote_enabled_) {
            uint64_t min_slack = ~uint64_t{0};
            for (size_t d = 0; d < devs_.size(); ++d) {
                uint64_t used_d = (d == 0) ? gpu0_fixed : ws_margin_n;
                for (uint32_t il = 0; il < n_layer_; ++il) {
                    if (layer_dev_[il] == (int) d) { used_d += layer_cost[il]; }
                }
                if (mtp_ && d == 0) { used_d += mtp_exp_bytes; }
                const uint64_t sl = devs_[d].budget > used_d ? (devs_[d].budget - used_d) : 0;
                if (sl < min_slack) { min_slack = sl; }
            }
            const int target_cap = std::min<int>(512, std::max<int>(kBatchMax, (int) opt.n_ubatch));
            if (const char * bm_env = std::getenv("MAYA_NC_BATCH_MAX")) {
                const int bm = std::atoi(bm_env);
                if (bm >= kBatchMax && bm <= 512) { batch_max_ = bm; }
            } else if (min_slack >= (2ull << 30)) {
                while (batch_max_ * 2 <= target_cap) {
                    const int next_b = batch_max_ * 2;
                    if ((uint64_t) (next_b - kBatchMax) * per_tok_b <= min_slack / 8) {
                        batch_max_ = next_b;
                    } else {
                        break;
                    }
                }
            }
        }
#endif
        if (!h_rids_.empty()) {
            h_rids_.resize((size_t) batch_max_ * std::max<uint32_t>(1, k_));
        }
#if defined(MAYA_USE_HIP)
        if (want_sdma_slots > 0 && !tp_ && !mixed_helper_ && !use_vram_stage_ && devs_.size() == 1 &&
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
                    // Ensure SSD staging ring has at least 2*sdma_slots if SSD tier exists
                    if (any_ssd && d.ssd_ring_slots < 2 * s) {
                        d.sdma_slots = std::min<int>(d.sdma_slots, std::max<int>(1, d.ssd_ring_slots / 2));
                    }
                }
            }
        }
#endif
        idx_batch_max_ = 1;
#if defined(MAYA_USE_HIP)
        if (batch_max_ > kBatchMax && n_ctx_ > 0) {
            const uint64_t row_b = (uint64_t) n_ctx_ * sizeof(float) + (uint64_t) topk_ * sizeof(int32_t);
            const uint64_t cap_b = 32ull << 20;  // cap extra batched-indexer scratch at 32 MiB
            const int max_b = (int) std::min<uint64_t>(64ull, std::max<uint64_t>(1ull, cap_b / std::max<uint64_t>(1ull, row_b)));
            idx_batch_max_ = std::min<int>(batch_max_, max_b);
        }
#endif
        for (size_t di_idx = 0; di_idx < devs_.size(); ++di_idx) {
            DevCtx & d = devs_[di_idx];
            cudaSetDevice(d.runtime);
            Workspace & w = d.ws;
            w.streams = w.take((size_t) batch_max_ * S_ * E_);
            w.x = w.take((size_t) batch_max_ * E_);
            w.shortcut = w.take((size_t) batch_max_ * E_);
            w.mixer = w.take((size_t) batch_max_ * E_);
            w.ffn_in = w.take((size_t) batch_max_ * E_);
            w.ffn_out = w.take((size_t) batch_max_ * E_);
            w.hidden = w.take((size_t) batch_max_ * E_);
            w.final_mixed = w.take((size_t) batch_max_ * E_);
            w.qkv = w.take((size_t) batch_max_ * qkv_sz);
            w.conv = w.take((size_t) batch_max_ * (size_t) hp.gdp_channels());
            w.buf_a = w.take((size_t) batch_max_ * buf_sz);
            w.gate = w.take((size_t) batch_max_ * GdpV_);
            w.o_all = w.take((size_t) batch_max_ * GdpV_);
            w.onorm = w.take((size_t) batch_max_ * GdpV_);
            w.decay = w.take((size_t) batch_max_ * std::max<int64_t>(G_, 1));
            w.beta = w.take((size_t) batch_max_ * (G_ * R_));
            w.qin = w.take((size_t) batch_max_ * E_);
            w.idx_q = w.take((size_t) batch_max_ * (Ih_ * Id_));
            w.idx_k_raw = w.take((size_t) batch_max_ * Id_);
            w.idx_w = w.take((size_t) batch_max_ * Ih_);
            w.idx_k_norm = w.take((size_t) batch_max_ * Id_);
            w.k = w.take((size_t) batch_max_ * D_);
            w.v = w.take((size_t) batch_max_ * Vd_);
            w.attn_out = w.take((size_t) batch_max_ * (H_ * Vd_));
            w.routed = w.take((size_t) batch_max_ * L_);
            w.routed_norm = w.take((size_t) batch_max_ * L_);
            w.latent = w.take((size_t) batch_max_ * L_);
            w.routed_out = w.take((size_t) batch_max_ * E_);
            w.router_logits = w.take((size_t) batch_max_ * n_exp_);
            w.exp_up = w.take((size_t) batch_max_ * std::max<uint32_t>(1, k_) * (size_t) Fx_);
            w.router_wts = w.take((size_t) batch_max_ * std::max<uint32_t>(1, k_));
            w.router_ids = w.take_i((size_t) batch_max_ * std::max<uint32_t>(1, k_));
            w.moe_uniq_eids = w.take_i((size_t) std::max<uint32_t>(1, n_exp_));
            w.moe_exp_off = w.take_i((size_t) std::max<uint32_t>(1, n_exp_) + 1u);
            w.moe_sorted_pairs = w.take_i((size_t) batch_max_ * std::max<uint32_t>(1, k_));
            w.moe_n_uniq = w.take_i(1);
            w.d_tokens = w.take_i((size_t) batch_max_);
            w.argmax_buf = w.take_i((size_t) kVerifyWindow);
            w.d_pos0 = reinterpret_cast<int64_t *>(w.take_i(2));
            w.d_seq  = reinterpret_cast<uint32_t *>(w.take_i(1));
            w.xq = w.take_i((size_t) batch_max_ * (q8_max_in / 4u));
            w.helper_req = reinterpret_cast<uint32_t *>(w.take_i(
                (size_t) batch_max_ * (size_t) std::max<int64_t>(1, L_ + 2 * (int64_t) std::max<uint32_t>(1, k_))));
            w.xd = w.take((size_t) batch_max_ * (q8_max_in / 32u));
            w.x16_scale = w.take((size_t) batch_max_);
            w.x16 = reinterpret_cast<__half *>(w.take_i((size_t) batch_max_ * ((q8_max_in + 1u) / 2u)));
            w.scores_idx = w.take((size_t) idx_batch_max_ * (size_t) n_ctx_);
            w.scores_attn = w.take((size_t) (H_ * topk_));
            w.sel = w.take_i((size_t) idx_batch_max_ * (size_t) topk_);
            if (tp_) {
                const size_t lsz = di_idx == 0 ? (size_t) kVerifyWindow * hp.n_vocab
                                               : (size_t) kVerifyWindow * (size_t) tp_nv_cnt_[di_idx];
                w.logits      = w.take(lsz);
                w.part_max    = w.take(256);
                w.part_id     = w.take_i(256);
                w.part_sum    = w.take_d(256);
                w.mx_scalar   = w.take(1);
                w.ptop_scalar = w.take(1);
                w.id_scalar   = w.take_i(1);
            } else {
                w.logits = w.take(di_idx == 0 ? (size_t) kVerifyWindow * hp.n_vocab : 1u);
                if (di_idx == 0) {
                    w.part_max    = w.take(256);
                    w.part_id     = w.take_i(256);
                    w.part_sum    = w.take_d(256);
                    w.mx_scalar   = w.take(1);
                    w.ptop_scalar = w.take(1);
                    w.id_scalar   = w.take_i(1);
                }
            }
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
            cudaSetDevice(devs_[0].runtime);
            const size_t ar_elems = (size_t) kBatchMax * (size_t) std::max<int64_t>({S_ * E_, L_ + E_, 1});
#if defined(MAYA_USE_HIP)
            const unsigned int tp_mapped_flags = cudaHostAllocMapped | cudaHostAllocPortable | hipHostMallocCoherent;
#else
            const unsigned int tp_mapped_flags = cudaHostAllocMapped | cudaHostAllocPortable;
#endif
            NCCK(cudaHostAlloc(&h_ar_out_, ar_elems * sizeof(float), tp_mapped_flags));
            NCCK(cudaHostAlloc(&h_ar_fout_, 64, tp_mapped_flags));
            NCCK(cudaHostGetDevicePointer(&d_ar_out_, h_ar_out_, 0));
            NCCK(cudaHostGetDevicePointer(&d_ar_fout_, h_ar_fout_, 0));
            *h_ar_fout_ = 0;
            host_pinned_allocs_.push_back(h_ar_out_);
            host_pinned_allocs_.push_back(h_ar_fout_);
            for (int di = 0; di < tp_n_; ++di) {
                DevCtx & d = devs_[(size_t) di];
                NCCK(cudaHostAlloc(&d.h_ar_in, (size_t) kBatchMax * (size_t) (L_ + E_) * sizeof(float),
                                   tp_mapped_flags));
                NCCK(cudaHostAlloc(&d.h_ar_f, 64, tp_mapped_flags));
                NCCK(cudaHostAlloc(&d.h_tp_v, (size_t) kVerifyWindow * sizeof(float),
                                   tp_mapped_flags));
                NCCK(cudaHostAlloc(&d.h_tp_id, (size_t) kVerifyWindow * sizeof(int32_t),
                                   tp_mapped_flags));
                NCCK(cudaHostGetDevicePointer(&d.d_ar_in, d.h_ar_in, 0));
                NCCK(cudaHostGetDevicePointer(&d.d_ar_f, d.h_ar_f, 0));
                NCCK(cudaHostGetDevicePointer(&d.d_tp_v, d.h_tp_v, 0));
                NCCK(cudaHostGetDevicePointer(&d.d_tp_id, d.h_tp_id, 0));
                *d.h_ar_f = 0;
                host_pinned_allocs_.push_back(d.h_ar_in);
                host_pinned_allocs_.push_back(d.h_ar_f);
                host_pinned_allocs_.push_back(d.h_tp_v);
                host_pinned_allocs_.push_back(d.h_tp_id);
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
                    auto & v = vw_gdp_[(size_t) l.gdp_index * (size_t) tp_n_ + (size_t) di];
                    v.di = di;
                    const int64_t ch_loc = 4 * GdpD_loc_ + 3 * GdpV_loc_;
                    v.conv_bytes = (size_t) 3 * (size_t) ch_loc * sizeof(float);
                    v.s_bytes    = (size_t) G_loc_ * (size_t) Vh_ * (size_t) K_ * sizeof(float);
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
            cudaSetDevice(devs_[0].runtime);
            NCCK(cudaMalloc(&vw_last_h_, (size_t) kVerifyWindow * (size_t) E_ * sizeof(float)));
            allocs_.emplace_back(0, reinterpret_cast<uint8_t *>(vw_last_h_));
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
        info_.n_threads = 1;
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
                               std::to_string(tp_n_) + ")";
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
            if (exp_ram_cnt > 0 || exp_ssd_cnt > 0) {
                desc += " [experts: " + std::to_string(exp_vram_cnt) + " VRAM, " +
                        std::to_string(exp_ram_cnt) + " RAM, " +
                        std::to_string(exp_ssd_cnt) + " SSD";
                if (promote_enabled_) { desc += ", hot-cache"; }
#if defined(MAYA_USE_HIP)
                if (!devs_.empty() && devs_[0].sdma_slots > 0) { desc += ", sdma-stage"; }
#endif
                desc += "]";
            }
#if defined(MAYA_USE_SYCL)
            desc += " [" + ::maya::sycl_compat::nc::gemm_product_line() + "]";
#endif
            info_.description = desc;
        }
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
        for (auto & kv : tp_graphs_) {
            for (int d = 0; d < tp_n_; ++d) {
                if (kv.second.execs[d]) {
                    cudaSetDevice(devs_[(size_t) d].runtime);
                    cudaGraphExecDestroy(kv.second.execs[d]);
                }
            }
        }
        tp_graphs_.clear();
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
            for (float * p : d.ws.allocs) { if (p) cudaFree(p); }
            for (nc_sumexp_t * p : d.ws.allocs_d) { if (p) cudaFree(p); }
            for (int32_t * p : d.ws.allocs_i) { if (p) cudaFree(p); }
            if (d.ws.embd_row_d) { cudaFree(d.ws.embd_row_d); d.ws.embd_row_d = nullptr; }
#if defined(MAYA_USE_SYCL)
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
        if (s.last_h) {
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
            cudaSetDevice(devs_[0].runtime);
            const int64_t mn = std::max<int64_t>(0, a.len - 1);
            b.mtp_kv.n = mn;
            if (mn > 0) {
                NCCK(cudaMemcpy(b.mtp_kv.k, a.mtp_kv.k, (size_t) mn * rb_k, cudaMemcpyDeviceToDevice));
                NCCK(cudaMemcpy(b.mtp_kv.v, a.mtp_kv.v, (size_t) mn * rb_v, cudaMemcpyDeviceToDevice));
                NCCK(cudaMemcpy(b.mtp_kv.idx_k, a.mtp_kv.idx_k, (size_t) mn * rb_i, cudaMemcpyDeviceToDevice));
            }
            NCCK(cudaMemcpy(b.last_h, a.last_h, (size_t) E_ * sizeof(float), cudaMemcpyDeviceToDevice));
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
        const int64_t step = opt.chunk > 0 ? opt.chunk : std::max<int64_t>(1, (int64_t) opt_.n_ubatch);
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
        if (done == in.n && !want_argmax && opt.logits_out && opt.logits != logits_mode::none) {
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
        for (size_t gi = 0; gi < st.gdp.size(); ++gi) {
            auto & g = st.gdp[gi];
            const auto & v = vw_gdp_[gi];
            cudaSetDevice(devs_[(size_t) g.di].runtime);
            NCCK(cudaMemcpy(g.conv_hist, v.conv + (size_t) keep_idx * (v.conv_bytes / sizeof(float)),
                            v.conv_bytes, cudaMemcpyDeviceToDevice));
            NCCK(cudaMemcpy(g.s, v.s + (size_t) keep_idx * (v.s_bytes / sizeof(float)),
                            v.s_bytes, cudaMemcpyDeviceToDevice));
        }
        for (auto & kv : st.kv) { kv.n = keep_len; }
        if (mtp_) {
            cudaSetDevice(devs_[0].runtime);
            NCCK(cudaMemcpy(st.last_h, vw_last_h_ + (size_t) keep_idx * (size_t) E_,
                            (size_t) E_ * sizeof(float), cudaMemcpyDeviceToDevice));
            st.mtp_kv.n = std::max<int64_t>(0, keep_len - 1);
        }
        st.len = keep_len;
    }

    restore_point rp_take(int32_t seq) override {
        need(seq);
        SeqGpu & st = *seqs_[(size_t) seq];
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
        cudaSetDevice(devs_[0].runtime);
        st.mtp_kv.n = n_keep;
        NCCK(cudaMemcpy(st.draft_h, st.last_h, (size_t) E_ * sizeof(float), cudaMemcpyDeviceToDevice));
        int32_t tok = last;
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
        if (tp_ && mtp_output_shared_) {
            for (int di = 0; di < tp_n_; ++di) {
                cudaSetDevice(devs_[(size_t) di].runtime);
                NCCK(cudaMemcpy(row.data() + (size_t) tp_nv_off_[(size_t) di], devs_[(size_t) di].ws.logits,
                                (size_t) tp_nv_cnt_[(size_t) di] * sizeof(float), cudaMemcpyDeviceToHost));
            }
        } else {
            NCCK(cudaMemcpy(row.data(), devs_[0].ws.logits, (size_t) m_.hp.n_vocab * sizeof(float),
                            cudaMemcpyDeviceToHost));
        }
        sync_exp_stats();
        return true;
    }

  private:
    struct SeqGpu {
        int64_t len = 0;
        struct GdpSt { int di = 0; float * conv_hist = nullptr; float * s = nullptr; size_t conv_bytes = 0, s_bytes = 0; };
        struct KvSt { int di = 0; uint8_t * k = nullptr, * v = nullptr, * idx_k = nullptr; int64_t n = 0; };
        std::vector<GdpSt> gdp;
        std::vector<KvSt> kv;
        KvSt mtp_kv;
        float * last_h = nullptr;
        float * prev_h = nullptr;
        float * draft_h = nullptr;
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
    uint64_t ram_bytes_ = 0;
    uint64_t rp_bytes_ = 0;
    uint64_t ssd_gen_counter_ = 0;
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
    bool token_embd_on_host_ = false;
    bool mtp_token_embd_on_host_ = false;
    bool use_vram_stage_ = false;
    bool hot_swap_ = false;
    int64_t E_ = 0, S_ = 0, H_ = 0, D_ = 0, Vd_ = 0, Id_ = 0, Ih_ = 0, G_ = 0, K_ = 0, Vh_ = 0;
    int64_t GdpD_ = 0, GdpV_ = 0, R_ = 3, L_ = 0, Fx_ = 0, Fdense_ = 0;
    uint32_t n_layer_ = 0, n_exp_ = 0, k_ = 0, topk_ = 0;
    float rms_eps_ = 0, ln_eps_ = 0, attn_scale_ = 0, idx_scale_ = 0;
    int kv_mode_ = 0;
    std::string kv_str_;
    std::vector<DevCtx> devs_;
    std::vector<LayerGpu> layers_;
    std::vector<std::vector<LayerGpu>> layers_tp_;
    LayerGpu mtp_layer_;
    bool mtp_ = false;
    bool tp_ = false;
    bool mtp_output_shared_ = false;
    int tp_n_ = 1;
    // Mixed-GPU (discrete lead(s) + unified-memory helper) state
    bool mixed_helper_ = false;
    bool mixed_overlap_ = true;
    bool mixed_sync_host_ = false;
    bool mixed_zerocopy_ = false;
    bool mixed_lead_zerocopy_ = false;
    bool mixed_decode_helper_all_ = false;
    int  helper_di_ = -1;
    int  n_lead_devs_ = 0;
    int  exch_slot_ = 0;
    uint64_t rebalance_tokens_ = 0;
    uint64_t rebalance_every_ = 512;
    uint64_t rebalance_swaps_ = 0;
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
            const int32_t * ids = reinterpret_cast<const int32_t *>(
                exch_[(size_t) l.exch_idx].h_req + (size_t) l.last_T_recorded * (size_t) L_);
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
                ++rebalance_swaps_;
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
    int64_t G_loc_ = 0, H_loc_ = 0, GdpD_loc_ = 0, GdpV_loc_ = 0, Fx_loc_ = 0, n_vocab_loc_ = 0;
    std::vector<int64_t> tp_h_off_, tp_h_cnt_, tp_fx_off_, tp_fx_cnt_, tp_fd_off_, tp_fd_cnt_, tp_nv_off_, tp_nv_cnt_;
    float * h_ar_out_ = nullptr;
    float * d_ar_out_ = nullptr;
    uint32_t * h_ar_fout_ = nullptr;
    uint32_t * d_ar_fout_ = nullptr;
    struct TpGraphKey {
        const SeqGpu * seq = nullptr;
        int            T = 0;
        uint8_t        use_sel = 0;
        uint8_t        save_vw = 0;
        uint8_t        mode = 0;  // 0: no logits, 1: last argmax, 2: all argmax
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
    };
    std::map<TpGraphKey, TpGraphEntry> tp_graphs_;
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
        } else {
            token_embd_ = mat(m_.token_embd);
        }
        output_ = mat(m_.output);
        output_norm_ = float_view(*m_.output_norm, di, uploaded);
        hc_head_read_ = float_view(*m_.hc_head_read, di, uploaded);
        if (mtp_) {
            const gguf_tensor * me = m_.mtp_token_embd ? m_.mtp_token_embd : m_.token_embd;
            if (token_embd_on_host_ && me == m_.token_embd) {
                mtp_token_embd_ = token_embd_;
                mtp_token_embd_on_host_ = true;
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
            const uint64_t conv_bytes = (uint64_t) 3 * (uint64_t) (4 * GdpD_loc_ + 3 * GdpV_loc_) * sizeof(float);
            const uint64_t s_bytes = (uint64_t) G_loc_ * Vh_ * K_ * sizeof(float);
            for (uint32_t il = 0; il < n_layer_; ++il) {
                const LayerGpu & l0 = layers_tp_[il][0];
                for (int di = 0; di < tp_n_; ++di) {
                    cudaSetDevice(devs_[(size_t) di].runtime);
                    if (l0.mixer == mixer_kind::gdp) {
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
            cudaSetDevice(devs_[0].runtime);
            s.mtp_kv.di = 0;
            s.mtp_kv.n = 0;
            NCCK(cudaMalloc(&s.mtp_kv.k, kb));
            NCCK(cudaMalloc(&s.mtp_kv.v, vb));
            NCCK(cudaMalloc(&s.mtp_kv.idx_k, ib));
            NCCK(cudaMemset(s.mtp_kv.k, 0, kb));
            NCCK(cudaMemset(s.mtp_kv.v, 0, vb));
            NCCK(cudaMemset(s.mtp_kv.idx_k, 0, ib));
            const size_t hb = (size_t) E_ * sizeof(float);
            NCCK(cudaMalloc(&s.last_h, hb));
            NCCK(cudaMalloc(&s.prev_h, hb));
            NCCK(cudaMalloc(&s.draft_h, hb));
            NCCK(cudaMemset(s.last_h, 0, hb));
            NCCK(cudaMemset(s.prev_h, 0, hb));
            NCCK(cudaMemset(s.draft_h, 0, hb));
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
        if (s.mtp_kv.k || s.last_h) {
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
            const size_t ch_loc  = (size_t) (4 * GdpD_loc_ + 3 * GdpV_loc_);
            const size_t s_loc   = (size_t) (G_loc_ * Vh_ * K_);
            std::vector<float> conv_loc(3u * ch_loc);
            for (uint32_t gi = 0; gi < gdp_count_; ++gi) {
                for (int di = 0; di < tp_n_; ++di) {
                    const auto & g = st.gdp[(size_t) gi * (size_t) tp_n_ + (size_t) di];
                    cudaSetDevice(devs_[(size_t) di].runtime);
                    NCCK(cudaMemcpy(conv_loc.data(), g.conv_hist, 3u * ch_loc * sizeof(float), cudaMemcpyDeviceToHost));
                    NCCK(cudaMemcpy(ss.data() + (size_t) di * s_loc, g.s, s_loc * sizeof(float), cudaMemcpyDeviceToHost));
                    for (size_t slot = 0; slot < 3u; ++slot) {
                        const float * src = conv_loc.data() + slot * ch_loc;
                        float *       dst = conv.data() + slot * ch_full;
                        std::memcpy(dst + (size_t) di * GdpD_loc_, src, (size_t) GdpD_loc_ * sizeof(float));
                        for (int r = 0; r < 3; ++r) {
                            std::memcpy(dst + GdpD_ + (size_t) r * GdpD_ + (size_t) di * GdpD_loc_,
                                        src + GdpD_loc_ + (size_t) r * GdpD_loc_, (size_t) GdpD_loc_ * sizeof(float));
                        }
                        for (int r = 0; r < 3; ++r) {
                            std::memcpy(dst + 4 * GdpD_ + (size_t) r * GdpV_ + (size_t) di * GdpV_loc_,
                                        src + 4 * GdpD_loc_ + (size_t) r * GdpV_loc_, (size_t) GdpV_loc_ * sizeof(float));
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
            const size_t ch_loc  = (size_t) (4 * GdpD_loc_ + 3 * GdpV_loc_);
            const size_t s_loc   = (size_t) (G_loc_ * Vh_ * K_);
            std::vector<float> conv_loc(3u * ch_loc);
            for (uint32_t gi = 0; gi < gdp_count_; ++gi) {
                uint64_t c = rd64();
                if (c != conv_n) { throw error("restore point: unexpected conv size"); }
                if (conv_n * 4 > b.size() - off) { throw error("restore point: truncated"); }
                std::memcpy(conv.data(), b.data() + off, (size_t) conv_n * 4); off += (size_t) conv_n * 4;
                rdvec(ss, s_n);
                for (int di = 0; di < tp_n_; ++di) {
                    auto & g = st.gdp[(size_t) gi * (size_t) tp_n_ + (size_t) di];
                    for (size_t slot = 0; slot < 3u; ++slot) {
                        const float * src = conv.data() + slot * ch_full;
                        float *       dst = conv_loc.data() + slot * ch_loc;
                        std::memcpy(dst, src + (size_t) di * GdpD_loc_, (size_t) GdpD_loc_ * sizeof(float));
                        for (int r = 0; r < 3; ++r) {
                            std::memcpy(dst + GdpD_loc_ + (size_t) r * GdpD_loc_,
                                        src + GdpD_ + (size_t) r * GdpD_ + (size_t) di * GdpD_loc_,
                                        (size_t) GdpD_loc_ * sizeof(float));
                        }
                        for (int r = 0; r < 3; ++r) {
                            std::memcpy(dst + 4 * GdpD_loc_ + (size_t) r * GdpV_loc_,
                                        src + 4 * GdpD_ + (size_t) r * GdpV_ + (size_t) di * GdpV_loc_,
                                        (size_t) GdpV_loc_ * sizeof(float));
                        }
                    }
                    cudaSetDevice(devs_[(size_t) di].runtime);
                    NCCK(cudaMemcpy(g.conv_hist, conv_loc.data(), 3u * ch_loc * sizeof(float), cudaMemcpyHostToDevice));
                    NCCK(cudaMemcpy(g.s, ss.data() + (size_t) di * s_loc, s_loc * sizeof(float), cudaMemcpyHostToDevice));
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
            cudaSetDevice(devs_[0].runtime);
            NCCK(cudaMemcpy(st.last_h, lh.data(), (size_t) E_ * 4, cudaMemcpyHostToDevice));
        }
        if (off != b.size()) { throw error("restore point: trailing bytes"); }
        st.len = (int64_t) len;
        for (auto & kv : st.kv) { kv.n = st.len; }
        if (mtp_) { st.mtp_kv.n = std::max<int64_t>(0, st.len - 1); }
    }

    // ---- kernels (current device must be the workspace's device)
    static int grid_for(int n, int block) { return (n + block - 1) / block; }

    void launch_gemv(const DevMat & w, const float * x, float * y, int expert = -1, Workspace * ws = nullptr,
                     bool reuse_q = false, cudaStream_t st = 0) {
        if (w.n_out <= 0 || w.n_in <= 0) { return; }
        const uint8_t * p = w.d + (expert >= 0 ? (uint64_t) expert * w.expert_stride : 0);
        const int       n_out = (int) w.n_out, n_in = (int) w.n_in;
        const int       blocks = grid_for(n_out, 8);
        if (w.type == T_F32) {
            gemv_f32_kernel<<<blocks, 256, 0, st>>>(reinterpret_cast<const float *>(p), x, y, n_out, n_in);
        } else if (w.type == T_BF16) {
            const uint16_t * wb = reinterpret_cast<const uint16_t *>(p);
            if (ws != nullptr && !ws->integrated && n_out >= 16384 && (n_in & 7) == 0) {
                gemv_bf16_4r_kernel<<<grid_for(n_out, 32), 256, 0, st>>>(wb, x, y, n_out, n_in);
            } else if (ws != nullptr && !ws->integrated && n_out >= 1024 && (n_in & 7) == 0) {
                gemv_bf16_2r_kernel<<<grid_for(n_out, 16), 256, 0, st>>>(wb, x, y, n_out, n_in);
            } else {
                gemv_bf16_kernel<<<blocks, 256, 0, st>>>(wb, x, y, n_out, n_in);
            }
        } else if (w.type == T_Q8_0) {
            if (n_in % 32) { throw error("Q8_0 matrix with n_in not a multiple of 32"); }
            if (ws != nullptr && (n_in % 128) == 0) {
                if (!reuse_q) {
                    quant_x_q8_kernel<<<dim3((unsigned) (n_in >> 5), 1u, 1u), 32, 0, st>>>(x, n_in, ws->xq, ws->xd, n_in);
                }
                gemm_q8_0_dp4a_tile_kernel<1><<<blocks, 256, 0, st>>>(p, ws->xq, ws->xd, y, n_out, n_out, n_in);
            } else {
                gemv_q8_0_kernel<<<blocks, 256, 0, st>>>(p, x, y, n_out, n_in);
            }
        } else if (w.type == T_MXFP4) {
            if (n_in % 32) { throw error("MXFP4 matrix with n_in not a multiple of 32"); }
            gemv_mxfp4_kernel<<<blocks, 256, 0, st>>>(p, x, y, n_out, n_in);
        } else {
            throw error("cuda backend: unsupported matrix weight type " + std::string(type_name(w.type)));
        }
        NCCK(cudaGetLastError());
    }

    void launch_gemm(Workspace & ws, const DevMat & w, const float * x, int x_stride, float * y, int y_stride,
                     int T, bool reuse_q = false, cudaStream_t st = 0) {
        if (T <= 0 || w.n_out <= 0 || w.n_in <= 0) { return; }
        if (T == 1) {
            launch_gemv(w, x, y, -1, &ws, reuse_q, st);
            return;
        }
        const int n_out = (int) w.n_out, n_in = (int) w.n_in;
#if !defined(MAYA_USE_SYCL)
        if (ws.has_wmma && (w.type == T_Q8_0 || w.type == T_BF16) && T > 8 && (n_in % 32) == 0) {
#if defined(MAYA_USE_HIP)
            if (w.type == T_BF16) {
                if (!reuse_q || !ws.x16_is_bf16) {
                    prep_x_bf16_kernel<<<T, 256, 0, st>>>(x, x_stride, reinterpret_cast<uint16_t *>(ws.x16), n_in);
                    ws.x16_is_bf16 = true;
                }
                gemm_bf16_wmma_kernel<<<dim3((unsigned) grid_for(T, 64), (unsigned) grid_for(n_out, 128), 1), 256, 0, st>>>(
                    reinterpret_cast<const uint16_t *>(w.d), reinterpret_cast<const uint16_t *>(ws.x16),
                    y, y_stride, n_out, n_in, T);
            } else {
                if (!reuse_q || ws.x16_is_bf16) {
                    prep_x_f16_kernel<<<T, 256, 0, st>>>(x, x_stride, ws.x16, ws.x16_scale, n_in);
                    ws.x16_is_bf16 = false;
                }
                gemm_q8_0_wmma_kernel<<<dim3((unsigned) grid_for(n_out, 64), (unsigned) grid_for(T, 32), 1), 256, 0, st>>>(
                    w.d, ws.x16, ws.x16_scale, y, y_stride, n_out, n_in, T);
            }
#else
            if (!reuse_q) {
                prep_x_f16_kernel<<<T, 256, 0, st>>>(x, x_stride, ws.x16, ws.x16_scale, n_in);
            }
            if (w.type == T_Q8_0) {
                gemm_q8_0_wmma_kernel<<<dim3((unsigned) grid_for(n_out, 64), (unsigned) grid_for(T, 32), 1), 256, 0, st>>>(
                    w.d, ws.x16, ws.x16_scale, y, y_stride, n_out, n_in, T);
            } else {
                gemm_bf16_wmma_kernel<<<dim3((unsigned) grid_for(n_out, 64), (unsigned) grid_for(T, 32), 1), 256, 0, st>>>(
                    reinterpret_cast<const uint16_t *>(w.d), ws.x16, ws.x16_scale, y, y_stride, n_out, n_in, T);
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
                NCCK(cudaGetLastError());
                return;
            }
        }
#endif
        const int blocks = grid_for(n_out, 8);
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
            } else if (w.type == T_BF16) {
                const uint16_t * wb = reinterpret_cast<const uint16_t *>(w.d);
                if (b == 1)      { gemv_bf16_kernel<<<blocks, 256, 0, st>>>(wb, xb, yb, n_out, n_in); }
                else if (b == 2) { gemm_bf16_tile_kernel<2><<<blocks, 256, 0, st>>>(wb, xb, x_stride, yb, y_stride, n_out, n_in, 2); }
                else if (b == 3) { gemm_bf16_tile_kernel<3><<<blocks, 256, 0, st>>>(wb, xb, x_stride, yb, y_stride, n_out, n_in, 3); }
                else if (b == 4) { gemm_bf16_tile_kernel<4><<<blocks, 256, 0, st>>>(wb, xb, x_stride, yb, y_stride, n_out, n_in, 4); }
                else             { gemm_bf16_tile_kernel<8><<<blocks, 256, 0, st>>>(wb, xb, x_stride, yb, y_stride, n_out, n_in, b); }
            } else if (w.type == T_Q8_0) {
                if (n_in % 32) { throw error("Q8_0 matrix with n_in not a multiple of 32"); }
                if ((n_in % 128) == 0 && b <= 8) {
                    if (!reuse_q || T > 8) {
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
                } else {
                    if (b == 1)      { gemv_q8_0_kernel<<<blocks, 256, 0, st>>>(w.d, xb, yb, n_out, n_in); }
                    else if (b == 2) { gemm_q8_0_tile_kernel<2><<<blocks, 256, 0, st>>>(w.d, xb, x_stride, yb, y_stride, n_out, n_in, 2); }
                    else if (b == 3) { gemm_q8_0_tile_kernel<3><<<blocks, 256, 0, st>>>(w.d, xb, x_stride, yb, y_stride, n_out, n_in, 3); }
                    else if (b == 4) { gemm_q8_0_tile_kernel<4><<<blocks, 256, 0, st>>>(w.d, xb, x_stride, yb, y_stride, n_out, n_in, 4); }
                    else             { gemm_q8_0_tile_kernel<8><<<blocks, 256, 0, st>>>(w.d, xb, x_stride, yb, y_stride, n_out, n_in, b); }
                }
            } else {
                for (int t = 0; t < b; ++t) {
                    launch_gemv(w, xb + (size_t) t * x_stride, yb + (size_t) t * y_stride, -1, &ws, false, st);
                }
            }
            NCCK(cudaGetLastError());
        }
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
                gemv_bf16_fused6_2r_kernel<<<grid_for(tot, 16), 256, 0, st>>>(p, x, n_in);
                NCCK(cudaGetLastError());
                return true;
            }
        }
        const int blks = grid_for(tot, 8);
        if (T == 1)      { gemm_bf16_fused6_tile_kernel<1><<<blks, 256, 0, st>>>(p, x, x_stride, n_in, 1); }
        else if (T == 2) { gemm_bf16_fused6_tile_kernel<2><<<blks, 256, 0, st>>>(p, x, x_stride, n_in, 2); }
        else if (T == 3) { gemm_bf16_fused6_tile_kernel<3><<<blks, 256, 0, st>>>(p, x, x_stride, n_in, 3); }
        else if (T == 4) { gemm_bf16_fused6_tile_kernel<4><<<blks, 256, 0, st>>>(p, x, x_stride, n_in, 4); }
        else             { gemm_bf16_fused6_tile_kernel<8><<<blks, 256, 0, st>>>(p, x, x_stride, n_in, T); }
        NCCK(cudaGetLastError());
        return true;
    }

    void run_gdp(LayerGpu & l, SeqGpu & seq, Workspace & w, int T, bool save_vw, cudaStream_t st = 0) {
        auto & gs = seq.gdp[(size_t) l.gdp_index];
        const int ch = (int) m_.hp.gdp_channels();
        const bool rq = (T <= 8 || T > 8);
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
            launch_gemm(w, l.wq, w.x, (int) E_, w.qkv, ch, T, false, st);
            launch_gemm(w, l.wk, w.x, (int) E_, w.qkv + GdpD_, ch, T, rq, st);
            launch_gemm(w, l.wv, w.x, (int) E_, w.qkv + GdpD_ + R_ * GdpD_, ch, T, rq, st);
            launch_gemm(w, l.wgate, w.x, (int) E_, w.gate, (int) GdpV_, T, rq, st);
            launch_gemm(w, l.ssm_alpha, w.x, (int) E_, w.decay, (int) G_, T, rq, st);
            launch_gemm(w, l.ssm_beta, w.x, (int) E_, w.beta, (int) (G_ * R_), T, rq, st);
        }
        const auto & vw = vw_gdp_[(size_t) l.gdp_index];
        if (K_ == 128 && Vh_ <= 64) {
            gdp_conv_batch_kernel<<<grid_for(ch, 256), 256, 0, st>>>(
                w.qkv, l.ssm_conv_w, gs.conv_hist, w.conv, ch, T, save_vw ? vw.conv : nullptr);
            NCCK(cudaGetLastError());
#if defined(MAYA_USE_HIP)
            gdp_step_reg_batch_kernel<<<dim3((unsigned) G_, (unsigned) grid_for((int) Vh_, 16), 1u), 128, 0, st>>>(
                w.conv, w.decay, w.beta, l.ssm_a, l.ssm_dt, gs.s, w.o_all, (int) G_, (int) Vh_, T,
                save_vw ? vw.s : nullptr);
#else
            gdp_step_reg_batch_kernel<<<(int) G_, 256, 0, st>>>(
                w.conv, w.decay, w.beta, l.ssm_a, l.ssm_dt, gs.s, w.o_all, (int) G_, (int) Vh_, T,
                save_vw ? vw.s : nullptr);
#endif
            NCCK(cudaGetLastError());
        } else {
            const size_t smem = (size_t) (Vh_ * K_ + K_ + K_ + 32) * sizeof(float);
            for (int t = 0; t < T; ++t) {
                float * vw_h = save_vw ? (vw.conv + (size_t) t * (vw.conv_bytes / sizeof(float))) : nullptr;
                float * vw_s = save_vw ? (vw.s + (size_t) t * (vw.s_bytes / sizeof(float))) : nullptr;
                gdp_conv_kernel<<<grid_for(ch, 256), 256, 0, st>>>(w.qkv + (size_t) t * ch, l.ssm_conv_w, gs.conv_hist, w.conv,
                                                                   ch, vw_h);
                NCCK(cudaGetLastError());
                gdp_step_kernel<<<(int) G_, 256, smem, st>>>(w.conv, w.decay + (size_t) t * G_,
                                                             w.beta + (size_t) t * (G_ * R_), l.ssm_a, l.ssm_dt, gs.s,
                                                             w.o_all + (size_t) t * GdpV_, (int) G_, (int) K_, (int) Vh_,
                                                             vw_s);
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
                                 int max_owned = 0) {
        const int group_min_t = (up_tbl != nullptr && !mixed_helper_) ? 2 : 9;
        if (T >= group_min_t && (L_ % 256) == 0 && (Fx_ % 256) == 0 && n_exp_ <= 512) {
            const int n_pairs = T * (int) k_;
            const int cap_u   = (max_owned > 0 && max_owned < (int) n_exp_) ? max_owned : (int) n_exp_;
            const int max_u   = std::min<int>(cap_u, n_pairs);
            moe_group_kernel<<<1, 256, 0, st>>>(ids_d, n_pairs, (int) n_exp_,
                                                w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, up_tbl);
            NCCK(cudaGetLastError());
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
        NCCK(cudaMemcpyAsync(h_rids_.data(), w.router_ids, (size_t) n_sel * sizeof(int32_t),
                             cudaMemcpyDeviceToHost, st));
        NCCK(cudaStreamSynchronize(st));
        const uint64_t gen = ++ssd_gen_counter_;
        int rpos = 0;
        bool touched = false;
        for (int i = 0; i < n_sel; ++i) {
            const int32_t eid = h_rids_[(size_t) i];
            if (eid >= 0 && (uint32_t) eid < n_exp_ && l.exp_tier[(size_t) eid] == 2 &&
                l.ssd_gen[(size_t) eid] != gen) {
                l.ssd_gen[(size_t) eid] = gen;
                std::memcpy(d.ssd_ring_up_h + (size_t) rpos * d.ssd_ring_up_stride,
                            l.h_up_src + (size_t) eid * l.up_stride, l.up_stride);
                std::memcpy(d.ssd_ring_dn_h + (size_t) rpos * d.ssd_ring_dn_stride,
                            l.h_dn_src + (size_t) eid * l.dn_stride, l.dn_stride);
                l.up_ptrs_h[(size_t) eid] = d.ssd_ring_up_d + (size_t) rpos * d.ssd_ring_up_stride;
                l.dn_ptrs_h[(size_t) eid] = d.ssd_ring_dn_d + (size_t) rpos * d.ssd_ring_dn_stride;
                ++rpos;
                touched = true;
            }
        }
        if (touched) {
            const size_t tbytes = (size_t) n_exp_ * sizeof(const uint8_t *);
            NCCK(cudaMemcpyAsync(const_cast<const uint8_t **>(l.up_table_d), l.up_ptrs_h.data(), tbytes,
                                 cudaMemcpyHostToDevice, st));
            NCCK(cudaMemcpyAsync(const_cast<const uint8_t **>(l.dn_table_d), l.dn_ptrs_h.data(), tbytes,
                                 cudaMemcpyHostToDevice, st));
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
            router_topk_kernel<16><<<T, 32, 0, st>>>(w.router_logits, l.router_bias_d, (int) n_exp_, (int) k_,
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
            launch_gemm(w, l.ffn_latent_down, w.shortcut, (int) E_, w.latent, (int) L_, T, false, st);
        }

        // 2. Pack latent + router_ids + router_wts into ONE single contiguous transfer (or zero-copy write for small T)
        const int n_lat = T * (int) L_;
        const int n_kw  = T * (int) k_;
        const int tot_u = n_lat + 2 * n_kw;
        const size_t req_bytes = (size_t) tot_u * sizeof(uint32_t);
        const size_t lat_bytes = (size_t) n_lat * sizeof(float);
        const bool lead_zc = (T <= 8 && mixed_lead_zerocopy_ && l.di == 0 && ex.d_lead_req != nullptr);
        if (lead_zc) {
            pack_helper_req_kernel<<<grid_for(tot_u, 256), 256, 0, st>>>(
                w.latent, w.router_ids, w.router_wts, n_lat, n_kw, ex.d_lead_req);
            NCCK(cudaGetLastError());
        } else {
            pack_helper_req_kernel<<<grid_for(tot_u, 256), 256, 0, st>>>(
                w.latent, w.router_ids, w.router_wts, n_lat, n_kw, w.helper_req);
            NCCK(cudaGetLastError());
            NCCK(cudaMemcpyAsync(ex.h_req, w.helper_req, req_bytes, cudaMemcpyDeviceToHost, st));
        }
        l.last_T_recorded = T;
        l.has_ids_pending = true;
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
        const float *   h_lat_d = nullptr;
        const int32_t * h_ids_d = nullptr;
        const float *   h_wts_d = nullptr;
        float *         h_out_d = nullptr;
        if (mixed_zerocopy_ && ex.d_helper_req) {
            h_lat_d = reinterpret_cast<const float *>(ex.d_helper_req);
            h_ids_d = reinterpret_cast<const int32_t *>(ex.d_helper_req + n_lat);
            h_wts_d = reinterpret_cast<const float *>(ex.d_helper_req + n_lat + n_kw);
            h_out_d = ex.d_helper_out;
        } else {
            NCCK(cudaMemcpyAsync(hw.latent,     ex.h_req,                lat_bytes,                         cudaMemcpyHostToDevice, helper.stream));
            NCCK(cudaMemcpyAsync(hw.router_ids, ex.h_req + n_lat,        (size_t) n_kw * sizeof(int32_t),   cudaMemcpyHostToDevice, helper.stream));
            NCCK(cudaMemcpyAsync(hw.router_wts, ex.h_req + n_lat + n_kw, (size_t) n_kw * sizeof(float),     cudaMemcpyHostToDevice, helper.stream));
            h_lat_d = hw.latent;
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
                                    hw, h_lat_d, h_ids_d, h_wts_d, h_out_d, T, helper.stream, (int) n_exp_);
        } else {
            launch_moe_experts_core(l.ffn_up_exps, l.ffn_down_exps, l.helper_up_table_d, l.helper_dn_table_d,
                                    hw, h_lat_d, h_ids_d, h_wts_d, h_out_d, T, helper.stream, (int) l.n_helper_exp);
        }
        if (!(mixed_zerocopy_ && ex.d_helper_req)) {
            NCCK(cudaMemcpyAsync(ex.h_out, hw.routed, lat_bytes, cudaMemcpyDeviceToHost, helper.stream));
        }
        NCCK(cudaEventRecord(helper.ev_done[slot], helper.stream));

        // Restore Lead as active device
        cudaSetDevice(lead.runtime);
    }

    void finish_helper_moe(LayerGpu & l, Workspace & w, int T, int slot, cudaStream_t st) {
        DevCtx & lead   = devs_[(size_t) l.di];
        DevCtx & helper = devs_[(size_t) helper_di_];
        HelperExchSlot & ex = exch_[(size_t) l.exch_idx];

        // 1. Run shared expert on Lead (still overlapping Helper)
        launch_gemm(w, l.ffn_up_shexp, w.ffn_in, (int) E_, w.buf_a, (int) Fx_, T, false, st);
        launch_clamped_relu2(w.buf_a, T * (int) Fx_, st);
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

        // 4. Routed RMSNorm + latent_up + combine with shared expert
        launch_rmsnorm(routed_in, l.ffn_routed_norm, w.routed_norm, (int) L_, T, st);
        launch_gemm(w, l.ffn_latent_up, w.routed_norm, (int) L_, w.routed_out, (int) E_, T, false, st);
        add_kernel<<<grid_for(T * (int) E_, 256), 256, 0, st>>>(w.ffn_out, w.routed_out, T * (int) E_);
        NCCK(cudaGetLastError());
    }

    void run_moe(LayerGpu & l, Workspace & w, int T, cudaStream_t st = 0) {
        if (l.has_helper) {
            const int slot = exch_slot_;
            exch_slot_ ^= 1;
            dispatch_moe_router_and_helper(l, w, T, slot, st);
            finish_helper_moe(l, w, T, slot, st);
            return;
        }
        launch_gemm(w, l.ffn_gate_inp, w.shortcut, (int) E_, w.router_logits, (int) n_exp_, T, false, st);
        if (l.ffn_up_exps.type != T_MXFP4 || l.ffn_down_exps.type != T_MXFP4) {
            throw error("cuda backend: routed experts are expected to be MXFP4");
        }
        if (n_exp_ <= 512) {
            router_topk_kernel<16><<<T, 32, 0, st>>>(w.router_logits, l.router_bias_d, (int) n_exp_, (int) k_,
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
#if defined(MAYA_USE_SYCL)
        if (l.has_host_stage) {
            DevCtx & d = devs_[(size_t) l.di];
            const int n_pairs = T * (int) k_;
            NCCK(cudaMemcpyAsync(h_rids_.data(), w.router_ids, (size_t) n_pairs * sizeof(int32_t),
                                 cudaMemcpyDeviceToHost, st));
            NCCK(cudaStreamSynchronize(st));

            std::vector<uint8_t> seen(n_exp_, 0);
            std::vector<int32_t> vram_eids, miss_eids;
            vram_eids.reserve((size_t) std::min<int>(n_pairs, (int) n_exp_));
            miss_eids.reserve((size_t) std::min<int>(n_pairs, (int) n_exp_));
            for (int i = 0; i < n_pairs; ++i) {
                const int32_t eid = h_rids_[(size_t) i];
                if (eid < 0 || (uint32_t) eid >= n_exp_ || seen[(size_t) eid]) { continue; }
                seen[(size_t) eid] = 1;
                if (l.exp_tier[(size_t) eid] == 0) { vram_eids.push_back(eid); }
                else { miss_eids.push_back(eid); }
            }

            bool table_dirty = false;
            if (hot_swap_ && l.n_vram_slots > 0 && T <= 8) {
                for (int32_t eid : vram_eids) { ++l.exp_hits[(size_t) eid]; }
                for (int32_t eid : miss_eids) { ++l.exp_hits[(size_t) eid]; }
                std::vector<int32_t> rem_miss;
                rem_miss.reserve(miss_eids.size());
                for (int32_t eid : miss_eids) {
                    const uint32_t hits = l.exp_hits[(size_t) eid];
                    int32_t victim_slot = -1;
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
                        NCCK(cudaMemcpyAsync(dst_up, l.backing_up_h[(size_t) eid], l.up_stride, cudaMemcpyHostToDevice, st));
                        NCCK(cudaMemcpyAsync(dst_dn, l.backing_dn_h[(size_t) eid], l.dn_stride, cudaMemcpyHostToDevice, st));
                        l.exp_tier[(size_t) eid] = 0;
                        l.slot_eid[(size_t) victim_slot] = eid;
                        l.eid_slot[(size_t) eid] = victim_slot;
                        l.up_ptrs_h[(size_t) eid] = dst_up;
                        l.dn_ptrs_h[(size_t) eid] = dst_dn;
                        vram_eids.push_back(eid);
                        table_dirty = true;
                    } else {
                        rem_miss.push_back(eid);
                    }
                }
                miss_eids.swap(rem_miss);
            }

            if ((int) miss_eids.size() <= d.dev_stage_slots) {
                for (size_t si = 0; si < miss_eids.size(); ++si) {
                    const int32_t eid = miss_eids[si];
                    uint8_t * dst_up = d.dev_stage_up_d + si * d.dev_stage_up_stride;
                    uint8_t * dst_dn = d.dev_stage_dn_d + si * d.dev_stage_dn_stride;
                    NCCK(cudaMemcpyAsync(dst_up, l.backing_up_h[(size_t) eid], l.up_stride, cudaMemcpyHostToDevice, st));
                    NCCK(cudaMemcpyAsync(dst_dn, l.backing_dn_h[(size_t) eid], l.dn_stride, cudaMemcpyHostToDevice, st));
                    l.up_ptrs_h[(size_t) eid] = dst_up;
                    l.dn_ptrs_h[(size_t) eid] = dst_dn;
                    table_dirty = true;
                }
                if (table_dirty) {
                    const size_t tbytes = (size_t) n_exp_ * sizeof(const uint8_t *);
                    NCCK(cudaMemcpyAsync(const_cast<const uint8_t **>(l.up_table_d), l.up_ptrs_h.data(), tbytes,
                                         cudaMemcpyHostToDevice, st));
                    NCCK(cudaMemcpyAsync(const_cast<const uint8_t **>(l.dn_table_d), l.dn_ptrs_h.data(), tbytes,
                                         cudaMemcpyHostToDevice, st));
                }
            } else {
                launch_gemm(w, l.ffn_latent_down, w.shortcut, (int) E_, w.latent, (int) L_, T, false, st);
                if ((L_ % 256) == 0 && (Fx_ % 256) == 0 && n_exp_ <= 512) {
                    std::vector<std::vector<int32_t>> exp_pairs(n_exp_);
                    for (int i = 0; i < n_pairs; ++i) {
                        const int32_t eid = h_rids_[(size_t) i];
                        if (eid >= 0 && (uint32_t) eid < n_exp_) { exp_pairs[(size_t) eid].push_back(i); }
                    }
                    auto run_wave = [&](const std::vector<int32_t> & wave_eids, bool stage_from_host) {
                        if (wave_eids.empty()) { return; }
                        if (stage_from_host) {
                            for (size_t si = 0; si < wave_eids.size(); ++si) {
                                const int32_t eid = wave_eids[si];
                                uint8_t * dst_up = d.dev_stage_up_d + si * d.dev_stage_up_stride;
                                uint8_t * dst_dn = d.dev_stage_dn_d + si * d.dev_stage_dn_stride;
                                NCCK(cudaMemcpyAsync(dst_up, l.backing_up_h[(size_t) eid], l.up_stride, cudaMemcpyHostToDevice, st));
                                NCCK(cudaMemcpyAsync(dst_dn, l.backing_dn_h[(size_t) eid], l.dn_stride, cudaMemcpyHostToDevice, st));
                                l.up_ptrs_h[(size_t) eid] = dst_up;
                                l.dn_ptrs_h[(size_t) eid] = dst_dn;
                            }
                            const size_t tbytes = (size_t) n_exp_ * sizeof(const uint8_t *);
                            NCCK(cudaMemcpy(const_cast<const uint8_t **>(l.up_table_d), l.up_ptrs_h.data(), tbytes,
                                            cudaMemcpyHostToDevice));
                            NCCK(cudaMemcpy(const_cast<const uint8_t **>(l.dn_table_d), l.dn_ptrs_h.data(), tbytes,
                                            cudaMemcpyHostToDevice));
                        } else if (table_dirty) {
                            const size_t tbytes = (size_t) n_exp_ * sizeof(const uint8_t *);
                            NCCK(cudaMemcpy(const_cast<const uint8_t **>(l.up_table_d), l.up_ptrs_h.data(), tbytes,
                                            cudaMemcpyHostToDevice));
                            NCCK(cudaMemcpy(const_cast<const uint8_t **>(l.dn_table_d), l.dn_ptrs_h.data(), tbytes,
                                            cudaMemcpyHostToDevice));
                            table_dirty = false;
                        }
                        const int w_u = (int) wave_eids.size();
                        std::vector<int32_t> w_off((size_t) w_u + 1u, 0);
                        std::vector<int32_t> w_pairs;
                        for (int u = 0; u < w_u; ++u) {
                            w_off[(size_t) u] = (int32_t) w_pairs.size();
                            const auto & pv = exp_pairs[(size_t) wave_eids[(size_t) u]];
                            w_pairs.insert(w_pairs.end(), pv.begin(), pv.end());
                        }
                        w_off[(size_t) w_u] = (int32_t) w_pairs.size();
                        const int32_t w_n_uniq = (int32_t) w_u;
                        const int n_wp = (int) w_pairs.size();
                        NCCK(cudaMemcpy(w.moe_uniq_eids, wave_eids.data(), (size_t) w_u * sizeof(int32_t), cudaMemcpyHostToDevice));
                        NCCK(cudaMemcpy(w.moe_exp_off, w_off.data(), (size_t) (w_u + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));
                        NCCK(cudaMemcpy(w.moe_sorted_pairs, w_pairs.data(), (size_t) n_wp * sizeof(int32_t), cudaMemcpyHostToDevice));
                        NCCK(cudaMemcpy(w.moe_n_uniq, &w_n_uniq, sizeof(int32_t), cudaMemcpyHostToDevice));

                        quant_x_q8_kernel<<<dim3((unsigned) (L_ >> 5), (unsigned) T, 1u), 32, 0, st>>>(
                            w.latent, (int) L_, w.xq, w.xd, (int) L_);
#if defined(MAYA_USE_HIP)
                        const int grp_r = 16;
#else
                        const int grp_r = 8;
#endif
                        moe_up_mxfp4_grouped_dp4a_kernel<<<dim3((unsigned) grid_for((int) Fx_, grp_r), (unsigned) w_u, 1u), 256, 0, st>>>(
                            l.ffn_up_exps.d, l.up_table_d, l.ffn_up_exps.expert_stride, (int) L_, (int) Fx_, (int) k_,
                            w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, w.xq, w.xd, w.exp_up);
                        quant_x_q8_indexed_kernel<<<dim3((unsigned) (Fx_ >> 5), (unsigned) n_wp, 1u), 32, 0, st>>>(
                            w.exp_up, (int) Fx_, w.moe_sorted_pairs, n_wp, w.xq, w.xd, (int) Fx_);
                        moe_down_slot_mxfp4_grouped_dp4a_kernel<<<dim3((unsigned) grid_for((int) L_, grp_r), (unsigned) w_u, 1u), 256, 0, st>>>(
                            l.ffn_down_exps.d, l.dn_table_d, l.ffn_down_exps.expert_stride, (int) Fx_, (int) L_,
                            w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, w.router_wts,
                            w.xq, w.xd, w.buf_a);
                        NCCK(cudaGetLastError());
                        NCCK(cudaStreamSynchronize(st));
                    };
                    run_wave(vram_eids, false);
                    for (size_t off = 0; off < miss_eids.size(); off += (size_t) d.dev_stage_slots) {
                        const size_t cnt = std::min<size_t>((size_t) d.dev_stage_slots, miss_eids.size() - off);
                        std::vector<int32_t> chunk(miss_eids.begin() + (ptrdiff_t) off,
                                                   miss_eids.begin() + (ptrdiff_t) (off + cnt));
                        run_wave(chunk, true);
                    }
                } else {
                    for (int t = 0; t < T; ++t) {
                        int slot = 0;
                        bool t_dirty = table_dirty;
                        for (int j = 0; j < (int) k_; ++j) {
                            const int32_t eid = h_rids_[(size_t) t * k_ + (size_t) j];
                            if (eid < 0 || (uint32_t) eid >= n_exp_ || l.exp_tier[(size_t) eid] == 0) { continue; }
                            bool dup = false;
                            for (int jj = 0; jj < j; ++jj) {
                                if (h_rids_[(size_t) t * k_ + (size_t) jj] == eid) { dup = true; break; }
                            }
                            if (dup) { continue; }
                            uint8_t * dst_up = d.dev_stage_up_d + (size_t) slot * d.dev_stage_up_stride;
                            uint8_t * dst_dn = d.dev_stage_dn_d + (size_t) slot * d.dev_stage_dn_stride;
                            NCCK(cudaMemcpyAsync(dst_up, l.backing_up_h[(size_t) eid], l.up_stride, cudaMemcpyHostToDevice, st));
                            NCCK(cudaMemcpyAsync(dst_dn, l.backing_dn_h[(size_t) eid], l.dn_stride, cudaMemcpyHostToDevice, st));
                            l.up_ptrs_h[(size_t) eid] = dst_up;
                            l.dn_ptrs_h[(size_t) eid] = dst_dn;
                            ++slot;
                            t_dirty = true;
                        }
                        if (t_dirty) {
                            const size_t tbytes = (size_t) n_exp_ * sizeof(const uint8_t *);
                            NCCK(cudaMemcpy(const_cast<const uint8_t **>(l.up_table_d), l.up_ptrs_h.data(), tbytes,
                                            cudaMemcpyHostToDevice));
                            NCCK(cudaMemcpy(const_cast<const uint8_t **>(l.dn_table_d), l.dn_ptrs_h.data(), tbytes,
                                            cudaMemcpyHostToDevice));
                            table_dirty = false;
                        }
                        const dim3 up_grid((unsigned) grid_for((int) Fx_, 8), k_, 1u);
                        if ((L_ % 256) == 0) {
                            quant_x_q8_kernel<<<dim3((unsigned) (L_ >> 5), 1u, 1u), 32, 0, st>>>(
                                w.latent + (size_t) t * L_, (int) L_, w.xq, w.xd, (int) L_);
                            moe_up_mxfp4_dp4a_kernel<<<up_grid, 256, 0, st>>>(
                                l.ffn_up_exps.d, l.up_table_d, l.ffn_up_exps.expert_stride,
                                (int) L_, (int) Fx_, w.router_ids + (size_t) t * k_, (int) k_,
                                w.xq, w.xd, w.exp_up + (size_t) t * k_ * Fx_);
                        } else {
                            moe_up_mxfp4_kernel<<<up_grid, 256, (size_t) L_ * sizeof(float), st>>>(
                                l.ffn_up_exps.d, l.up_table_d, l.ffn_up_exps.expert_stride,
                                (int) L_, (int) Fx_, w.router_ids + (size_t) t * k_, (int) k_,
                                w.latent + (size_t) t * L_, w.exp_up + (size_t) t * k_ * Fx_);
                        }
                        if ((Fx_ % 256) == 0) {
                            quant_x_q8_kernel<<<dim3((unsigned) (Fx_ >> 5), k_, 1u), 32, 0, st>>>(
                                w.exp_up + (size_t) t * k_ * Fx_, (int) Fx_, w.xq, w.xd, (int) Fx_);
                            const dim3 dn_grid((unsigned) grid_for((int) L_, 8), k_, 1u);
                            moe_down_slot_mxfp4_dp4a_kernel<<<dn_grid, 256, 0, st>>>(
                                l.ffn_down_exps.d, l.dn_table_d, l.ffn_down_exps.expert_stride,
                                (int) Fx_, (int) L_, w.router_ids + (size_t) t * k_,
                                w.router_wts + (size_t) t * k_, (int) k_,
                                w.xq, w.xd, w.buf_a + (size_t) t * k_ * L_);
                        } else {
                            const dim3 dn_grid((unsigned) grid_for((int) L_, 4), k_, 1u);
                            moe_down_slot_mxfp4_kernel<<<dn_grid, 128, 0, st>>>(
                                l.ffn_down_exps.d, l.dn_table_d, l.ffn_down_exps.expert_stride,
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

            launch_gemm(w, l.ffn_up_shexp, w.ffn_in, (int) E_, w.buf_a, (int) Fx_, T, false, st);
            launch_clamped_relu2(w.buf_a, T * (int) Fx_, st);
            launch_gemm(w, l.ffn_down_shexp, w.buf_a, (int) Fx_, w.ffn_out, (int) E_, T, false, st);
            launch_gemm(w, l.ffn_latent_down, w.shortcut, (int) E_, w.latent, (int) L_, T, false, st);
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
                for (size_t si = 0; si < w_cnt; ++si) {
                    const int32_t eid = miss_eids[w_off + si];
                    const uint8_t * src_up = nullptr;
                    const uint8_t * src_dn = nullptr;
                    if (l.exp_tier[(size_t) eid] == 1u && l.ram_slot_of[(size_t) eid] >= 0) {
                        const size_t rslot = (size_t) l.ram_slot_of[(size_t) eid];
                        src_up = l.up_ram_h + rslot * l.up_stride;
                        src_dn = l.dn_ram_h + rslot * l.dn_stride;
                    } else {
                        const size_t rpos = (size_t) b * (size_t) d.sdma_slots + si;
                        uint8_t * dst_h_up = d.ssd_ring_up_h + rpos * d.ssd_ring_up_stride;
                        uint8_t * dst_h_dn = d.ssd_ring_dn_h + rpos * d.ssd_ring_dn_stride;
                        std::memcpy(dst_h_up, l.h_up_src + (size_t) eid * l.up_stride, l.up_stride);
                        std::memcpy(dst_h_dn, l.h_dn_src + (size_t) eid * l.dn_stride, l.dn_stride);
                        src_up = dst_h_up;
                        src_dn = dst_h_dn;
                    }
                    uint8_t * dst_up = d.sdma_up_d[b] + si * d.sdma_up_stride;
                    uint8_t * dst_dn = d.sdma_dn_d[b] + si * d.sdma_dn_stride;
                    NCCK(cudaMemcpyAsync(dst_up, src_up, l.up_stride, cudaMemcpyHostToDevice, d.copy_stream));
                    NCCK(cudaMemcpyAsync(dst_dn, src_dn, l.dn_stride, cudaMemcpyHostToDevice, d.copy_stream));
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
                std::vector<std::vector<int32_t>> exp_pairs(n_exp_);
                for (int i = 0; i < n_pairs; ++i) {
                    const int32_t eid = d.sdma_rids_h[(size_t) i];
                    if (eid >= 0 && (uint32_t) eid < n_exp_) { exp_pairs[(size_t) eid].push_back(i); }
                }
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
                        hu[u] = eids[u];
                        ho[u] = n_wp;
                        const auto & pv = exp_pairs[(size_t) eids[u]];
                        for (int32_t pid : pv) { hp_arr[n_wp++] = pid; }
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
                    quant_x_q8_kernel<<<dim3((unsigned) grid_for((int) (L_ >> 5), 8), (unsigned) T, 1u), 256, 0, st>>>(
                        w.latent, (int) L_, w.xq, w.xd, (int) L_);
                    moe_up_mxfp4_grouped_dp4a_kernel<<<dim3((unsigned) grid_for((int) Fx_, 8), (unsigned) w_u, 1u), 256, 0, st>>>(
                        l.ffn_up_exps.d, up_tbl_d, l.ffn_up_exps.expert_stride, (int) L_, (int) Fx_, (int) k_,
                        w.moe_uniq_eids, w.moe_exp_off, w.moe_sorted_pairs, w.moe_n_uniq, w.xq, w.xd, w.exp_up);
                    quant_x_q8_indexed_kernel<<<dim3((unsigned) (Fx_ >> 5), (unsigned) n_wp, 1u), 32, 0, st>>>(
                        w.exp_up, (int) Fx_, w.moe_sorted_pairs, n_wp, w.xq, w.xd, (int) Fx_);
                    moe_down_slot_mxfp4_grouped_dp4a_kernel<<<dim3((unsigned) grid_for((int) L_, 8), (unsigned) w_u, 1u), 256, 0, st>>>(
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
            launch_gemm(w, l.ffn_latent_down, w.shortcut, (int) E_, w.latent, (int) L_, T, false, st);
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

    void run_sparse_kv(LayerGpu & l, SeqGpu::KvSt & kv, Workspace & w, int64_t pos0, int T, cudaStream_t st = 0) {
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
        kv_store_kernel<<<dim3((unsigned) grid_for((int) D_, 32), (unsigned) T, 1), 32, 0, st>>>(
            kv.k, w.k, (int) D_, mode, pos0);
        kv_store_kernel<<<dim3((unsigned) grid_for((int) Vd_, 32), (unsigned) T, 1), 32, 0, st>>>(
            kv.v, w.v, (int) Vd_, mode, pos0);
        kv_store_kernel<<<dim3((unsigned) grid_for((int) Id_, 32), (unsigned) T, 1), 32, 0, st>>>(
            kv.idx_k, w.idx_k_norm, (int) Id_, mode, pos0);
        NCCK(cudaGetLastError());
        kv.n = pos0 + T;

        if (T > 8 && pos0 + (int64_t) T <= (int64_t) topk_ && D_ <= 256 && Vd_ <= 256) {
            attn_causal_batch_kernel<<<dim3((unsigned) H_, (unsigned) T, 1), 256, 0, st>>>(
                w.qkv, kv.k, kv.v, w.attn_out, pos0, (int) H_, (int) D_, (int) Vd_, attn_scale_, mode);
            NCCK(cudaGetLastError());
        } else if (T > 8 && idx_batch_max_ > 1 && D_ <= 256 && Vd_ <= 256 && Id_ <= 256) {
            for (int t0 = 0; t0 < T; t0 += idx_batch_max_) {
                const int B = std::min<int>(idx_batch_max_, T - t0);
                const int64_t p0 = pos0 + (int64_t) t0;
                const int max_vis = (int) (p0 + (int64_t) B);
                if (max_vis > (int) topk_) {
                    const int idx_blocks = std::min(512, grid_for(max_vis, 8));
                    indexer_scores_batch_kernel<<<dim3((unsigned) idx_blocks, (unsigned) B, 1), 256, 0, st>>>(
                        w.idx_q + (size_t) t0 * iqdim, w.idx_w + (size_t) t0 * Ih_, kv.idx_k, w.scores_idx,
                        p0, (int) n_ctx_, (int) Ih_, (int) Id_, mode);
                    NCCK(cudaGetLastError());
                    indexer_topk_batch_kernel<<<B, 256, 0, st>>>(
                        w.scores_idx, p0, (int) n_ctx_, (int) topk_, w.sel);
                    NCCK(cudaGetLastError());
                    attn_causal_batch_kernel<<<dim3((unsigned) H_, (unsigned) B, 1), 256, 0, st>>>(
                        w.qkv + (size_t) t0 * qdim, kv.k, kv.v, w.attn_out + (size_t) t0 * adim,
                        p0, (int) H_, (int) D_, (int) Vd_, attn_scale_, mode, w.sel, (int) topk_);
                } else {
                    attn_causal_batch_kernel<<<dim3((unsigned) H_, (unsigned) B, 1), 256, 0, st>>>(
                        w.qkv + (size_t) t0 * qdim, kv.k, kv.v, w.attn_out + (size_t) t0 * adim,
                        p0, (int) H_, (int) D_, (int) Vd_, attn_scale_, mode);
                }
                NCCK(cudaGetLastError());
            }
        } else {
            for (int t = 0; t < T; ++t) {
                const int64_t n_vis = pos0 + t + 1;
                const int     n_sel = (int) std::min<int64_t>((int64_t) topk_, n_vis);
                const int32_t * sel_d = nullptr;
                if (n_vis > (int64_t) topk_) {
                    const int idx_blocks = (Id_ <= 256) ? std::min(512, grid_for((int) n_vis, 8))
                                                        : std::min(128, grid_for((int) n_vis, 256));
                    indexer_scores_kernel<<<idx_blocks, 256, 0, st>>>(
                        w.idx_q + (size_t) t * iqdim, w.idx_w + (size_t) t * Ih_, kv.idx_k, w.scores_idx,
                        (int) n_vis, (int) Ih_, (int) Id_, mode);
                    NCCK(cudaGetLastError());
                    indexer_topk_kernel<<<1, 256, 0, st>>>(w.scores_idx, (int) n_vis, n_sel, w.sel);
                    NCCK(cudaGetLastError());
                    sel_d = w.sel;
                }
                attn_scores_kernel<<<grid_for((int) (H_ * n_sel), 256), 256, 0, st>>>(
                    w.qkv + (size_t) t * qdim, kv.k, sel_d, n_sel, w.scores_attn, (int) H_, (int) D_, attn_scale_, mode);
                NCCK(cudaGetLastError());
                const size_t sm = ((size_t) n_sel + 32) * sizeof(float);
                attn_reduce_kernel<<<(int) H_, 256, sm, st>>>(w.scores_attn, kv.v, sel_d, w.attn_out + (size_t) t * adim,
                                                              n_sel, (int) H_, (int) Vd_, mode);
                NCCK(cudaGetLastError());
            }
        }
        launch_gemm(w, l.wo, w.attn_out, adim, w.mixer, (int) E_, T, false, st);
    }

    void run_sparse(LayerGpu & l, SeqGpu & seq, Workspace & w, int64_t pos0, int T, cudaStream_t st = 0) {
        run_sparse_kv(l, seq.kv[(size_t) l.sparse_index], w, pos0, T, st);
    }

    void run_layer(LayerGpu & l, SeqGpu & seq, Workspace & w, int64_t pos0, int T, bool save_vw,
                   cudaStream_t st = 0) {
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
        else { run_sparse(l, seq, w, pos0, T, st); }
        launch_wide_write(w, l.hc_attn_ret, l.hc_attn_write, w.mixer, T, st);
        if (l.ffn != ffn_kind::none) {
            launch_wide_read(w, l.hc_ffn_read, l.ffn_norm, w.ffn_in, T, st);
            if (l.ffn == ffn_kind::dense) {
                launch_gemm(w, l.ffn_up, w.ffn_in, (int) E_, w.buf_a, (int) l.ffn_width, T, false, st);
                launch_clamped_relu2(w.buf_a, T * (int) l.ffn_width, st);
                launch_gemm(w, l.ffn_down, w.buf_a, (int) l.ffn_width, w.ffn_out, (int) E_, T, false, st);
            } else if (helper_slot >= 0) {
                finish_helper_moe(l, w, T, helper_slot, st);
            } else {
                run_moe(l, w, T, st);
            }
            launch_wide_write(w, l.hc_ffn_ret, l.hc_ffn_write, w.ffn_out, T, st);
        }
    }

    void compute_logits_top(Workspace & w, int32_t & best_id, float & p_top) {
        if (tp_ && mtp_output_shared_) {
            for (int di = 0; di < tp_n_; ++di) {
                DevCtx & d = devs_[(size_t) di];
                const int nv_loc = (int) tp_nv_cnt_[(size_t) di];
                const int nv_off = (int) tp_nv_off_[(size_t) di];
                const int parts = std::min(256, std::max(1, (nv_loc + 255) / 256));
                cudaSetDevice(d.runtime);
                logits_max_part_kernel<<<parts, 256, 0, d.stream>>>(d.ws.logits, nv_loc, d.ws.part_max, d.ws.part_id);
                tp_logits_max_local_kernel<<<1, 1, 0, d.stream>>>(
                    d.ws.part_max, d.ws.part_id, parts, nv_off, d.d_tp_v, d.d_tp_id, nullptr, nullptr, 0);
                NCCK(cudaGetLastError());
            }
            float mx = -3.402823466e+38f;
            best_id = 0x7fffffff;
            for (int di = 0; di < tp_n_; ++di) {
                cudaSetDevice(devs_[(size_t) di].runtime);
                NCCK(cudaStreamSynchronize(devs_[(size_t) di].stream));
                const float   rv = devs_[(size_t) di].h_tp_v[0];
                const int32_t ri = devs_[(size_t) di].h_tp_id[0];
                if (ri != 0x7fffffff && (best_id == 0x7fffffff || rv > mx || (rv == mx && ri < best_id))) {
                    mx = rv;
                    best_id = ri;
                }
            }
            if (best_id == 0x7fffffff) {
                best_id = -1;
                p_top = 0.0f;
                return;
            }
            for (int di = 0; di < tp_n_; ++di) {
                DevCtx & d = devs_[(size_t) di];
                const int nv_loc = (int) tp_nv_cnt_[(size_t) di];
                const int parts = std::min(256, std::max(1, (nv_loc + 255) / 256));
                cudaSetDevice(d.runtime);
                tp_sumexp_with_mx_kernel<<<parts, 256, 0, d.stream>>>(d.ws.logits, nv_loc, mx, d.ws.part_sum);
                NCCK(cudaGetLastError());
            }
            double total = 0.0;
            std::vector<nc_sumexp_t> ps(256);
            for (int di = 0; di < tp_n_; ++di) {
                DevCtx & d = devs_[(size_t) di];
                const int nv_loc = (int) tp_nv_cnt_[(size_t) di];
                const int parts = std::min(256, std::max(1, (nv_loc + 255) / 256));
                cudaSetDevice(d.runtime);
                NCCK(cudaStreamSynchronize(d.stream));
                NCCK(cudaMemcpy(ps.data(), d.ws.part_sum, (size_t) parts * sizeof(nc_sumexp_t), cudaMemcpyDeviceToHost));
                for (int p = 0; p < parts; ++p) { total += (double) ps[(size_t) p]; }
            }
            p_top = total > 0.0 ? (float) (1.0 / total) : 0.0f;
            return;
        }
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
        const cudaStream_t st0 = (tp_ || mixed_helper_) ? d.stream : 0;
        cudaSetDevice(d.runtime);
        if (embd) {
            NCCK(cudaMemcpyAsync(w.x, embd, (size_t) T * (size_t) E_ * sizeof(float), cudaMemcpyHostToDevice, st0));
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
        for (int t = 0; t < T; ++t) {
            concat2_kernel<<<grid_for((int) E_, 256), 256, 0, st0>>>(
                w.ffn_in + (size_t) t * E_, w.mixer + (size_t) t * E_, w.qkv + (size_t) t * (2 * E_), (int) E_);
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
                launch_gemm(w, mtp_layer_.ffn_up, w.ffn_in, (int) E_, w.buf_a, (int) mtp_layer_.ffn_width, T, false, st0);
                launch_clamped_relu2(w.buf_a, T * (int) mtp_layer_.ffn_width, st0);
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
            if (tp_ && mtp_output_shared_) {
                for (int di = 0; di < tp_n_; ++di) {
                    cudaSetDevice(devs_[(size_t) di].runtime);
                    tp_bump_seq_kernel<<<1, 1, 0, devs_[(size_t) di].stream>>>(devs_[(size_t) di].ws.d_seq);
                }
                cudaSetDevice(d.runtime);
                tp_bcast_write_kernel<<<1, 512, 0, st0>>>(w.hidden, d_ar_out_, d_ar_fout_, w.d_seq, T * (int) E_);
                for (int di = 1; di < tp_n_; ++di) {
                    DevCtx & dj = devs_[(size_t) di];
                    cudaSetDevice(dj.runtime);
                    tp_bcast_read_kernel<<<1, 512, 0, dj.stream>>>(
                        d_ar_out_, dj.ws.hidden, d_ar_fout_, dj.ws.d_seq, T * (int) E_);
                }
                for (int di = 0; di < tp_n_; ++di) {
                    DevCtx & dj = devs_[(size_t) di];
                    cudaSetDevice(dj.runtime);
                    launch_gemm(dj.ws, dj.output_tp, dj.ws.hidden, (int) E_, dj.ws.logits, (int) tp_nv_cnt_[(size_t) di], T,
                                false, dj.stream);
                }
            } else {
                launch_gemm(w, mtp_output_, w.hidden, (int) E_, w.logits, (int) m_.hp.n_vocab, T, false, st0);
            }
        }
        if (tp_ || mixed_helper_) {
            cudaSetDevice(d.runtime);
            NCCK(cudaStreamSynchronize(st0));
            if (mixed_helper_ && mtp_layer_.has_helper) {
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

    TpReducePtrs tp_reduce_ptrs() const {
        TpReducePtrs p{};
        p.n_devs = tp_n_;
        for (int di = 0; di < tp_n_; ++di) {
            p.in[di]    = devs_[(size_t) di].d_ar_in;
            p.flags[di] = devs_[(size_t) di].d_ar_f;
        }
        return p;
    }

    TpArgmaxPtrs tp_argmax_ptrs() const {
        TpArgmaxPtrs p{};
        p.n_devs = tp_n_;
        for (int di = 0; di < tp_n_; ++di) {
            p.vals[di]  = devs_[(size_t) di].d_tp_v;
            p.ids[di]   = devs_[(size_t) di].d_tp_id;
            p.flags[di] = devs_[(size_t) di].d_ar_f;
        }
        return p;
    }

    void run_gdp_tp_dev(int di, LayerGpu & l, SeqGpu & seq, Workspace & w, int T, bool save_vw, cudaStream_t st) {
        auto & gs = seq.gdp[(size_t) l.gdp_index * (size_t) tp_n_ + (size_t) di];
        const int ch_loc = (int) (4 * GdpD_loc_ + 3 * GdpV_loc_);
        const bool rq = (T <= 8 || T > 8);
        launch_gemm(w, l.wq, w.x, (int) E_, w.qkv, ch_loc, T, false, st);
        launch_gemm(w, l.wk, w.x, (int) E_, w.qkv + GdpD_loc_, ch_loc, T, rq, st);
        launch_gemm(w, l.wv, w.x, (int) E_, w.qkv + GdpD_loc_ + R_ * GdpD_loc_, ch_loc, T, rq, st);
        launch_gemm(w, l.wgate, w.x, (int) E_, w.gate, (int) GdpV_loc_, T, rq, st);
        launch_gemm(w, l.ssm_alpha, w.x, (int) E_, w.decay, (int) G_loc_, T, rq, st);
        launch_gemm(w, l.ssm_beta, w.x, (int) E_, w.beta, (int) (G_loc_ * R_), T, rq, st);
        const auto & vw = vw_gdp_[(size_t) l.gdp_index * (size_t) tp_n_ + (size_t) di];
        if (K_ == 128 && Vh_ <= 64) {
            gdp_conv_batch_kernel<<<grid_for(ch_loc, 256), 256, 0, st>>>(
                w.qkv, l.ssm_conv_w, gs.conv_hist, w.conv, ch_loc, T, save_vw ? vw.conv : nullptr);
            NCCK(cudaGetLastError());
#if defined(MAYA_USE_HIP)
            gdp_step_reg_batch_kernel<<<dim3((unsigned) G_loc_, (unsigned) grid_for((int) Vh_, 16), 1u), 128, 0, st>>>(
                w.conv, w.decay, w.beta, l.ssm_a, l.ssm_dt, gs.s, w.o_all, (int) G_loc_, (int) Vh_, T,
                save_vw ? vw.s : nullptr);
#else
            gdp_step_reg_batch_kernel<<<(int) G_loc_, 256, 0, st>>>(
                w.conv, w.decay, w.beta, l.ssm_a, l.ssm_dt, gs.s, w.o_all, (int) G_loc_, (int) Vh_, T,
                save_vw ? vw.s : nullptr);
#endif
            NCCK(cudaGetLastError());
        } else {
            const size_t smem = (size_t) (Vh_ * K_ + K_ + K_ + 32) * sizeof(float);
            for (int t = 0; t < T; ++t) {
                float * vw_h = save_vw ? (vw.conv + (size_t) t * (vw.conv_bytes / sizeof(float))) : nullptr;
                float * vw_s = save_vw ? (vw.s + (size_t) t * (vw.s_bytes / sizeof(float))) : nullptr;
                gdp_conv_kernel<<<grid_for(ch_loc, 256), 256, 0, st>>>(
                    w.qkv + (size_t) t * ch_loc, l.ssm_conv_w, gs.conv_hist, w.conv, ch_loc, vw_h);
                NCCK(cudaGetLastError());
                gdp_step_kernel<<<(int) G_loc_, 256, smem, st>>>(
                    w.conv, w.decay + (size_t) t * G_loc_, w.beta + (size_t) t * (G_loc_ * R_), l.ssm_a, l.ssm_dt,
                    gs.s, w.o_all + (size_t) t * GdpV_loc_, (int) G_loc_, (int) K_, (int) Vh_, vw_s);
                NCCK(cudaGetLastError());
            }
        }
        gated_rmsnorm_kernel<<<dim3((unsigned) G_loc_, (unsigned) T, 1), (int) Vh_, 0, st>>>(
            w.o_all, w.gate, l.ssm_norm, w.onorm, (int) Vh_, rms_eps_, (int) G_loc_);
        NCCK(cudaGetLastError());
        launch_gemm(w, l.wo, w.onorm, (int) GdpV_loc_, w.mixer, (int) E_, T, false, st);
    }

    void run_sparse_tp_dev(int di, LayerGpu & l, SeqGpu & seq, Workspace & w, int64_t pos0, int T,
                           bool use_sel, bool use_d_pos0, cudaStream_t st) {
        auto & kv = seq.kv[(size_t) l.sparse_index * (size_t) tp_n_ + (size_t) di];
        const int64_t h_loc = tp_h_cnt_[(size_t) di];
        const int qdim_loc = (int) (h_loc * D_);
        const int adim_loc = (int) (h_loc * Vd_);
        const int iqdim = (int) (Ih_ * Id_);
        launch_gemm(w, l.wq, w.x, (int) E_, w.qkv, qdim_loc, T, false, st);
        launch_gemm(w, l.wk, w.x, (int) E_, w.k, (int) D_, T, true, st);
        launch_gemm(w, l.wv, w.x, (int) E_, w.v, (int) Vd_, T, true, st);
        launch_gemm(w, l.idx_k, w.x, (int) E_, w.idx_k_raw, (int) Id_, T, true, st);
        launch_gemm(w, l.idx_proj, w.x, (int) E_, w.idx_w, (int) Ih_, T, true, st);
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

        for (int t = 0; t < T; ++t) {
            const int64_t n_vis = pos0 + t + 1;
            const int     n_sel = (int) std::min<int64_t>((int64_t) topk_, n_vis);
            const bool    do_sel = use_d_pos0 ? use_sel : (n_vis > (int64_t) topk_);
            const int32_t * sel_d = nullptr;
            if (do_sel) {
                const int idx_blocks = use_d_pos0 ? 128 : std::min(128, grid_for((int) n_vis, 256));
                indexer_scores_kernel<<<idx_blocks, 256, 0, st>>>(
                    w.idx_q + (size_t) t * iqdim, w.idx_w + (size_t) t * Ih_, kv.idx_k, w.scores_idx,
                    (int) n_vis, (int) Ih_, (int) Id_, mode, d_p, t);
                NCCK(cudaGetLastError());
                indexer_topk_kernel<<<1, 256, 0, st>>>(
                    w.scores_idx, (int) n_vis, (int) topk_, w.sel, d_p, t);
                NCCK(cudaGetLastError());
                sel_d = w.sel;
            }
            const int n_sel_grid = do_sel ? (int) topk_ : (use_d_pos0 ? (int) topk_ : n_sel);
            const int n_sel_arg  = do_sel ? (int) topk_ : n_sel;
            attn_scores_kernel<<<grid_for((int) h_loc * n_sel_grid, 256), 256, 0, st>>>(
                w.qkv + (size_t) t * qdim_loc, kv.k, sel_d, n_sel_arg, w.scores_attn, (int) h_loc, (int) D_,
                attn_scale_, mode, d_p, t, (int) topk_);
            NCCK(cudaGetLastError());
            const size_t sm = ((size_t) topk_ + 32) * sizeof(float);
            attn_reduce_kernel<<<(int) h_loc, 256, sm, st>>>(
                w.scores_attn, kv.v, sel_d, w.attn_out + (size_t) t * adim_loc, n_sel_arg, (int) h_loc, (int) Vd_,
                mode, d_p, t, (int) topk_);
            NCCK(cudaGetLastError());
        }
        launch_gemm(w, l.wo, w.attn_out, adim_loc, w.mixer, (int) E_, T, false, st);
    }

    void run_moe_tp_dev(LayerGpu & l, Workspace & w, int T, cudaStream_t st) {
        const int64_t fx_loc = tp_fx_cnt_[(size_t) l.di];
        launch_gemm(w, l.ffn_gate_inp, w.shortcut, (int) E_, w.router_logits, (int) n_exp_, T, false, st);
        if (n_exp_ <= 512) {
            router_topk_kernel<16><<<T, 32, 0, st>>>(w.router_logits, l.router_bias_d, (int) n_exp_, (int) k_,
                                                     m_.hp.router_bias_space == "logit" ? 1 : 0,
                                                     m_.hp.expert_weights_scale, w.router_ids, w.router_wts);
        } else {
            router_topk_kernel<32><<<T, 32, 0, st>>>(w.router_logits, l.router_bias_d, (int) n_exp_, (int) k_,
                                                     m_.hp.router_bias_space == "logit" ? 1 : 0,
                                                     m_.hp.expert_weights_scale, w.router_ids, w.router_wts);
        }
        NCCK(cudaGetLastError());
        launch_gemm(w, l.ffn_latent_down, w.shortcut, (int) E_, w.latent, (int) L_, T, false, st);
        if (T > 8 && (L_ % 256) == 0 && (fx_loc % 256) == 0 && n_exp_ <= 512) {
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
            if ((L_ % 256) == 0) {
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
            if ((fx_loc % 256) == 0) {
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
        launch_gemm(w, l.ffn_up_shexp, w.ffn_in, (int) E_, w.buf_a, (int) fx_loc, T, false, st);
        launch_clamped_relu2(w.buf_a, T * (int) fx_loc, st);
        launch_gemm(w, l.ffn_down_shexp, w.buf_a, (int) fx_loc, w.ffn_out, (int) E_, T, false, st);
    }

    void run_tokens_batch_tp_impl(SeqGpu & st, const int32_t * tokens, const float * embd, int64_t pos0, int T,
                                  logits_mode lmode, bool want_argmax, bool save_vw,
                                  bool use_sel, bool use_d_pos0) {
        const TpReducePtrs rptrs = tp_reduce_ptrs();
        const int n_streams_tot = T * (int) S_ * (int) E_;
        // 1. Embed on GPU 0 and broadcast w.streams to all GPUs
        for (int di = 0; di < tp_n_; ++di) {
            cudaSetDevice(devs_[(size_t) di].runtime);
            tp_bump_seq_kernel<<<1, 1, 0, devs_[(size_t) di].stream>>>(devs_[(size_t) di].ws.d_seq);
        }
        {
            DevCtx & d0 = devs_[0];
            cudaSetDevice(d0.runtime);
            if (embd) {
                NCCK(cudaMemcpyAsync(d0.ws.x, embd, (size_t) T * (size_t) E_ * sizeof(float),
                                     cudaMemcpyHostToDevice, d0.stream));
                embed_f32_rows_kernel<<<dim3((unsigned) grid_for((int) E_, 256), (unsigned) T, 1u), 256, 0, d0.stream>>>(
                    d0.ws.x, d0.ws.streams, (int) E_, (int) S_);
            } else if (use_d_pos0) {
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
            tp_bcast_write_kernel<<<1, 512, 0, d0.stream>>>(
                d0.ws.streams, d_ar_out_, d_ar_fout_, d0.ws.d_seq, n_streams_tot);
            NCCK(cudaGetLastError());
        }
        for (int di = 1; di < tp_n_; ++di) {
            DevCtx & d = devs_[(size_t) di];
            cudaSetDevice(d.runtime);
            tp_bcast_read_kernel<<<1, 512, 0, d.stream>>>(
                d_ar_out_, d.ws.streams, d_ar_fout_, d.ws.d_seq, n_streams_tot);
            NCCK(cudaGetLastError());
        }

        // 2. Run all trunk layers in parallel across all N devices
        const int te = T * (int) E_;
        const int tl = T * (int) L_;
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
                tp_bump_seq_kernel<<<1, 1, 0, d.stream>>>(w.d_seq);
                tp_write_mapped_kernel<<<1, 512, 0, d.stream>>>(w.mixer, d.d_ar_in, d.d_ar_f, w.d_seq, te);
                NCCK(cudaGetLastError());
            }
            {
                DevCtx & d0 = devs_[0];
                cudaSetDevice(d0.runtime);
                tp_reduce_mapped_kernel<<<1, 512, 0, d0.stream>>>(rptrs, d_ar_out_, d_ar_fout_, d0.ws.d_seq, te);
                NCCK(cudaGetLastError());
            }
            for (int di = 0; di < tp_n_; ++di) {
                DevCtx & d = devs_[(size_t) di];
                LayerGpu & l = layers_tp_[il][(size_t) di];
                Workspace & w = d.ws;
                cudaSetDevice(d.runtime);
                tp_read_wide_write_mapped_kernel<<<1, 512, 0, d.stream>>>(
                    d_ar_out_, w.streams, l.hc_attn_ret, l.hc_attn_write, d_ar_fout_, w.d_seq, (int) E_, (int) S_, T);
                NCCK(cudaGetLastError());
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
                        const int w_loc = (int) l.ffn_width;
                        launch_gemm(w, l.ffn_up, w.ffn_in, (int) E_, w.buf_a, w_loc, T, false, d.stream);
                        launch_clamped_relu2(w.buf_a, T * w_loc, d.stream);
                        launch_gemm(w, l.ffn_down, w.buf_a, w_loc, w.ffn_out, (int) E_, T, false, d.stream);
                        tp_bump_seq_kernel<<<1, 1, 0, d.stream>>>(w.d_seq);
                        tp_write_mapped_kernel<<<1, 512, 0, d.stream>>>(w.ffn_out, d.d_ar_in, d.d_ar_f, w.d_seq, te);
                    } else {
                        run_moe_tp_dev(l, w, T, d.stream);
                        tp_bump_seq_kernel<<<1, 1, 0, d.stream>>>(w.d_seq);
                        tp_write_mapped2_kernel<<<1, 512, 0, d.stream>>>(
                            w.routed, tl, w.ffn_out, te, d.d_ar_in, d.d_ar_f, w.d_seq);
                    }
                    NCCK(cudaGetLastError());
                }
                {
                    DevCtx & d0 = devs_[0];
                    cudaSetDevice(d0.runtime);
                    tp_reduce_mapped_kernel<<<1, 512, 0, d0.stream>>>(
                        rptrs, d_ar_out_, d_ar_fout_, d0.ws.d_seq, is_moe ? (tl + te) : te);
                    NCCK(cudaGetLastError());
                }
                for (int di = 0; di < tp_n_; ++di) {
                    DevCtx & d = devs_[(size_t) di];
                    LayerGpu & l = layers_tp_[il][(size_t) di];
                    Workspace & w = d.ws;
                    cudaSetDevice(d.runtime);
                    if (!is_moe) {
                        tp_read_wide_write_mapped_kernel<<<1, 512, 0, d.stream>>>(
                            d_ar_out_, w.streams, l.hc_ffn_ret, l.hc_ffn_write, d_ar_fout_, w.d_seq,
                            (int) E_, (int) S_, T);
                    } else {
                        tp_read_mapped2_kernel<<<1, 512, 0, d.stream>>>(
                            d_ar_out_, w.routed, tl, w.ffn_out, te, d_ar_fout_, w.d_seq);
                        launch_rmsnorm(w.routed, l.ffn_routed_norm, w.routed_norm, (int) L_, T, d.stream);
                        launch_gemm(w, l.ffn_latent_up, w.routed_norm, (int) L_, w.routed_out, (int) E_, T, false, d.stream);
                        add_kernel<<<grid_for(te, 256), 256, 0, d.stream>>>(w.ffn_out, w.routed_out, te);
                        launch_wide_write(w, l.hc_ffn_ret, l.hc_ffn_write, w.ffn_out, T, d.stream);
                    }
                    NCCK(cudaGetLastError());
                }
            }
        }

        // 3. Head norm + MTP hidden save + sharded output_
        if (lmode != logits_mode::none || mtp_) {
            for (int di = 0; di < tp_n_; ++di) {
                DevCtx & d = devs_[(size_t) di];
                cudaSetDevice(d.runtime);
                launch_wide_read(d.ws, d.hc_head_read_tp, d.output_norm_tp, d.ws.hidden, T, d.stream);
            }
            if (save_vw && vw_last_h_) {
                cudaSetDevice(devs_[0].runtime);
                NCCK(cudaMemcpyAsync(vw_last_h_, devs_[0].ws.hidden, (size_t) T * E_ * sizeof(float),
                                     cudaMemcpyDeviceToDevice, devs_[0].stream));
            }
            if (mtp_) {
                cudaSetDevice(devs_[0].runtime);
                NCCK(cudaMemcpyAsync(st.last_h, devs_[0].ws.hidden + (size_t) (T - 1) * E_,
                                     (size_t) E_ * sizeof(float), cudaMemcpyDeviceToDevice, devs_[0].stream));
            }
            if (lmode == logits_mode::last || (lmode == logits_mode::all && T <= kVerifyWindow)) {
                const int T_out = (lmode == logits_mode::last) ? 1 : T;
                const size_t h_off = (lmode == logits_mode::last) ? (size_t) (T - 1) * (size_t) E_ : 0u;
                for (int di = 0; di < tp_n_; ++di) {
                    DevCtx & d = devs_[(size_t) di];
                    const int nv_loc = (int) tp_nv_cnt_[(size_t) di];
                    const int nv_off = (int) tp_nv_off_[(size_t) di];
                    const int parts = std::min(256, std::max(1, (nv_loc + 255) / 256));
                    cudaSetDevice(d.runtime);
                    launch_gemm(d.ws, d.output_tp, d.ws.hidden + h_off, (int) E_, d.ws.logits, nv_loc,
                                T_out, false, d.stream);
                    if (want_argmax) {
                        tp_bump_seq_kernel<<<1, 1, 0, d.stream>>>(d.ws.d_seq);
                        for (int j = 0; j < T_out; ++j) {
                            logits_max_part_kernel<<<parts, 256, 0, d.stream>>>(
                                d.ws.logits + (size_t) j * nv_loc, nv_loc, d.ws.part_max, d.ws.part_id);
                            const bool is_last = (j + 1 == T_out);
                            tp_logits_max_local_kernel<<<1, 1, 0, d.stream>>>(
                                d.ws.part_max, d.ws.part_id, parts, nv_off, d.d_tp_v, d.d_tp_id,
                                is_last ? d.d_ar_f : nullptr, is_last ? d.ws.d_seq : nullptr, j);
                        }
                        NCCK(cudaGetLastError());
                    }
                }
                if (want_argmax) {
                    cudaSetDevice(devs_[0].runtime);
                    tp_argmax_final_kernel<<<1, 32, 0, devs_[0].stream>>>(
                        tp_argmax_ptrs(), devs_[0].ws.argmax_buf, devs_[0].ws.d_seq, T_out);
                    NCCK(cudaGetLastError());
                }
            }
        }
    }

    void run_tokens_batch_tp(SeqGpu & st, const int32_t * tokens, const float * embd, int T, logits_mode lmode,
                             std::vector<float> & logits_out, bool save_vw,
                             std::vector<int32_t> * argmax_out) {
        const int64_t pos0 = st.len;
        if (mtp_) {
            cudaSetDevice(devs_[0].runtime);
            st.mtp_kv.n = std::max<int64_t>(0, pos0 - 1);
            if (pos0 > 0) {
                NCCK(cudaMemcpyAsync(st.prev_h, st.last_h, (size_t) E_ * sizeof(float),
                                     cudaMemcpyDeviceToDevice, devs_[0].stream));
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
                run_tokens_batch_tp_impl(st, tokens, nullptr, pos0, T, lmode, want_argmax, save_vw,
                                         use_sel != 0, /*use_d_pos0=*/true);
                for (int di = 0; di < tp_n_; ++di) {
                    cudaSetDevice(devs_[(size_t) di].runtime);
                    NCCK(cudaStreamEndCapture(devs_[(size_t) di].stream, &graphs[(size_t) di]));
                    NCCK(cudaGraphInstantiate(&ent.execs[di], graphs[(size_t) di], 0));
                    NCCK(cudaGraphDestroy(graphs[(size_t) di]));
                }
                it = tp_graphs_.emplace(key, ent).first;
            }
            cudaSetDevice(devs_[0].runtime);
            NCCK(cudaMemcpyAsync(devs_[0].ws.d_tokens, tokens, (size_t) T * sizeof(int32_t),
                                 cudaMemcpyHostToDevice, devs_[0].stream));
            for (int di = 0; di < tp_n_; ++di) {
                DevCtx & d = devs_[(size_t) di];
                cudaSetDevice(d.runtime);
                NCCK(cudaMemcpyAsync(d.ws.d_pos0, &pos0, sizeof(int64_t), cudaMemcpyHostToDevice, d.stream));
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
            run_tokens_batch_tp_impl(st, tokens, embd, pos0, T, lmode, want_argmax, save_vw,
                                     use_sel != 0, /*use_d_pos0=*/false);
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
            } else {
                logits_out.resize((size_t) m_.hp.n_vocab);
                for (int di = 0; di < tp_n_; ++di) {
                    cudaSetDevice(devs_[(size_t) di].runtime);
                    NCCK(cudaMemcpy(logits_out.data() + (size_t) tp_nv_off_[(size_t) di],
                                    devs_[(size_t) di].ws.logits, (size_t) tp_nv_cnt_[(size_t) di] * sizeof(float),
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
                        for (int di = 0; di < tp_n_; ++di) {
                            DevCtx & d = devs_[(size_t) di];
                            const int nv_loc = (int) tp_nv_cnt_[(size_t) di];
                            const int nv_off = (int) tp_nv_off_[(size_t) di];
                            const int parts = std::min(256, std::max(1, (nv_loc + 255) / 256));
                            cudaSetDevice(d.runtime);
                            launch_gemm(d.ws, d.output_tp, d.ws.hidden + (size_t) t0 * E_, (int) E_,
                                        d.ws.logits, nv_loc, b, false, d.stream);
                            tp_bump_seq_kernel<<<1, 1, 0, d.stream>>>(d.ws.d_seq);
                            for (int j = 0; j < b; ++j) {
                                logits_max_part_kernel<<<parts, 256, 0, d.stream>>>(
                                    d.ws.logits + (size_t) j * nv_loc, nv_loc, d.ws.part_max, d.ws.part_id);
                                const bool is_last = (j + 1 == b);
                                tp_logits_max_local_kernel<<<1, 1, 0, d.stream>>>(
                                    d.ws.part_max, d.ws.part_id, parts, nv_off, d.d_tp_v, d.d_tp_id,
                                    is_last ? d.d_ar_f : nullptr, is_last ? d.ws.d_seq : nullptr, j);
                            }
                        }
                        cudaSetDevice(devs_[0].runtime);
                        tp_argmax_final_kernel<<<1, 32, 0, devs_[0].stream>>>(
                            tp_argmax_ptrs(), devs_[0].ws.argmax_buf, devs_[0].ws.d_seq, b);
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
            } else {
                logits_out.resize((size_t) T * (size_t) nv);
                if (T <= kVerifyWindow) {
                    for (int di = 0; di < tp_n_; ++di) {
                        const int nv_loc = (int) tp_nv_cnt_[(size_t) di];
                        const int nv_off = (int) tp_nv_off_[(size_t) di];
                        cudaSetDevice(devs_[(size_t) di].runtime);
                        for (int j = 0; j < T; ++j) {
                            NCCK(cudaMemcpy(logits_out.data() + (size_t) j * nv + (size_t) nv_off,
                                            devs_[(size_t) di].ws.logits + (size_t) j * nv_loc,
                                            (size_t) nv_loc * sizeof(float), cudaMemcpyDeviceToHost));
                        }
                    }
                } else {
                    for (int t0 = 0; t0 < T; t0 += kVerifyWindow) {
                        const int b = std::min(kVerifyWindow, T - t0);
                        for (int di = 0; di < tp_n_; ++di) {
                            DevCtx & d = devs_[(size_t) di];
                            const int nv_loc = (int) tp_nv_cnt_[(size_t) di];
                            const int nv_off = (int) tp_nv_off_[(size_t) di];
                            cudaSetDevice(d.runtime);
                            launch_gemm(d.ws, d.output_tp, d.ws.hidden + (size_t) t0 * E_, (int) E_,
                                        d.ws.logits, nv_loc, b, false, d.stream);
                            NCCK(cudaStreamSynchronize(d.stream));
                            for (int j = 0; j < b; ++j) {
                                NCCK(cudaMemcpy(logits_out.data() + (size_t) (t0 + j) * nv + (size_t) nv_off,
                                                d.ws.logits + (size_t) j * nv_loc,
                                                (size_t) nv_loc * sizeof(float), cudaMemcpyDeviceToHost));
                            }
                        }
                    }
                }
            }
        }
        if (mtp_) {
            DevCtx & d0 = devs_[0];
            cudaSetDevice(d0.runtime);
            if (pos0 == 0) {
                if (T > 1) {
                    NCCK(cudaMemcpyAsync(d0.ws.streams, d0.ws.hidden, (size_t) (T - 1) * E_ * sizeof(float),
                                         cudaMemcpyDeviceToDevice, d0.stream));
                    run_mtp_batch(st, tokens ? tokens + 1 : nullptr, embd ? embd + E_ : nullptr,
                                  d0.ws.streams, T - 1, false, nullptr, false);
                }
            } else {
                NCCK(cudaMemcpyAsync(d0.ws.streams, st.prev_h, (size_t) E_ * sizeof(float),
                                     cudaMemcpyDeviceToDevice, d0.stream));
                if (T > 1) {
                    NCCK(cudaMemcpyAsync(d0.ws.streams + E_, d0.ws.hidden, (size_t) (T - 1) * E_ * sizeof(float),
                                         cudaMemcpyDeviceToDevice, d0.stream));
                }
                run_mtp_batch(st, tokens, embd, d0.ws.streams, T, false, nullptr, false);
            }
        }
    }

    void run_tokens_batch(SeqGpu & st, const int32_t * tokens, const float * embd, int T, logits_mode lmode,
                          std::vector<float> & logits_out, bool save_vw,
                          std::vector<int32_t> * argmax_out) {
        if (T <= 0) { return; }
        if (tp_) {
            run_tokens_batch_tp(st, tokens, embd, T, lmode, logits_out, save_vw, argmax_out);
            return;
        }
        const int64_t pos0 = st.len;
        const cudaStream_t st0 = mixed_helper_ ? devs_[0].stream : 0;
        if (mtp_) {
            cudaSetDevice(devs_[0].runtime);
            st.mtp_kv.n = std::max<int64_t>(0, pos0 - 1);
            if (pos0 > 0) {
                NCCK(cudaMemcpyAsync(st.prev_h, st.last_h, (size_t) E_ * sizeof(float), cudaMemcpyDeviceToDevice, st0));
            }
        }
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
        int cur_di = 0;
        const size_t stream_bytes = (size_t) T * S_ * E_ * sizeof(float);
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
        if (lmode != logits_mode::none || mtp_) {
            DevCtx & d = devs_[0];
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
            if (lmode == logits_mode::last) {
                launch_gemv(output_, d.ws.hidden + (size_t) (T - 1) * E_, d.ws.logits, -1, &d.ws, false, st0);
                if (argmax_out) {
                    int32_t id = -1;
                    compute_logits_argmax(d.ws.logits, id, st0);
                    argmax_out->assign(1, id);
                } else {
                    logits_out.resize((size_t) m_.hp.n_vocab);
                    NCCK(cudaMemcpyAsync(logits_out.data(), d.ws.logits, (size_t) m_.hp.n_vocab * sizeof(float),
                                         cudaMemcpyDeviceToHost, st0));
                    NCCK(cudaStreamSynchronize(st0));
                }
            } else if (lmode == logits_mode::all) {
                const int nv = (int) m_.hp.n_vocab;
                if (argmax_out) {
                    argmax_out->clear();
                    argmax_out->reserve((size_t) T);
                } else {
                    logits_out.resize((size_t) T * nv);
                }
                for (int t0 = 0; t0 < T; t0 += kVerifyWindow) {
                    const int b = std::min(kVerifyWindow, T - t0);
                    launch_gemm(d.ws, output_, d.ws.hidden + (size_t) t0 * E_, (int) E_, d.ws.logits, nv, b, false, st0);
                    if (argmax_out) {
                        for (int j = 0; j < b; ++j) {
                            int32_t id = -1;
                            compute_logits_argmax(d.ws.logits + (size_t) j * nv, id, st0);
                            argmax_out->push_back(id);
                        }
                    } else {
                        NCCK(cudaMemcpyAsync(logits_out.data() + (size_t) t0 * nv, d.ws.logits,
                                             (size_t) b * nv * sizeof(float), cudaMemcpyDeviceToHost, st0));
                        NCCK(cudaStreamSynchronize(st0));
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
            if (mixed_helper_ || embd != nullptr) {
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
        const int max_swaps = (promote_step_ <= 4ull) ? 16 : 4;
        for (auto & l : layers_) { promote_layer(l, max_swaps); }
        if (mtp_) { promote_layer(mtp_layer_, max_swaps); }
    }
};

}  // namespace

std::unique_ptr<backend> make_cuda_backend(const model & m, const cuda_backend_options & opt) {
    return std::unique_ptr<backend>(new cuda_backend(m, opt));
}

}  // namespace nc
