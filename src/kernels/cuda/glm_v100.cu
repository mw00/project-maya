// src/kernels/cuda/glm_v100.cu - dedicated Volta (sm_70) kernels for GLM-5.3-Flash.
//
// Compiled with CUDA_ARCHITECTURES "70" ONLY. Non-Volta builds link glm_v100_stub.cpp.
#include "maya/kernels/glm_v100.hpp"
#include "maya/kernels/glm_fast.hpp"
#include "maya/kernels/iq_kernels.hpp"
#include "glm_lat8.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <mutex>

namespace maya::kernels::glm_v100 {
namespace {

using namespace nvcuda;

__device__ __forceinline__ uint32_t h2mul_u(uint32_t g, __half2 d) {
    __half2 v;
    memcpy(&v, &g, 4);
    v = __hmul2(v, d);
    uint32_t r;
    memcpy(&r, &v, 4);
    return r;
}

__device__ __forceinline__ uint4 sgn8_to_xor(uint32_t s) {
    return make_uint4(((s & 1u) << 15) | ((s & 2u) << 30),
                      ((s & 4u) << 13) | ((s & 8u) << 28),
                      ((s & 16u) << 11) | ((s & 32u) << 26),
                      ((s & 64u) << 9) | ((s & 128u) << 24));
}

// Pre-converted FP16 codebook LUTs in device global memory (initialized once per device).
// IQ2_XXS (4 KiB) and IQ3_XXS (2 KiB) + sign XOR masks (2 KiB) are copied to shared memory in 1 LDG.128/thread;
// IQ2_S (16 KiB) is read via __ldg from Volta's 128 KiB L1 cache (zero smem codebook, 2 blocks/SM).
__device__ uint4 g_iq2xxs_h2[256];
__device__ uint2 g_iq3xxs_h2[256];
__device__ uint4 g_iq2s_h2[1024];
__device__ uint4 g_sgn_xor[128];
__device__ uint4 g_sgn256_xor[256];

__global__ void v100_init_luts_kernel() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    const int tid = threadIdx.x;
    if (tid < 256) {
        const uint64_t g64 = iq2xxs_grid[tid];
        __half2 h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            h[j] = __floats2half2_rn((float) ((g64 >> (16 * j)) & 0xffu) * 0.25f,
                                     (float) ((g64 >> (16 * j + 8)) & 0xffu) * 0.25f);
        g_iq2xxs_h2[tid] = *reinterpret_cast<const uint4*>(h);

        const uint32_t g32 = iq3xxs_grid[tid];
        __half2 h3[2];
        h3[0] = __floats2half2_rn((float) ((g32 >> 0) & 0xffu) * 0.5f, (float) ((g32 >> 8) & 0xffu) * 0.5f);
        h3[1] = __floats2half2_rn((float) ((g32 >> 16) & 0xffu) * 0.5f, (float) ((g32 >> 24) & 0xffu) * 0.5f);
        g_iq3xxs_h2[tid] = *reinterpret_cast<const uint2*>(h3);

        g_sgn256_xor[tid] = sgn8_to_xor((uint32_t) tid);
    }
    if (tid < 128) {
        g_sgn_xor[tid] = sgn8_to_xor(ksigns_iq2xs[tid]);
    }
    for (int i = tid; i < 1024; i += blockDim.x) {
        const uint64_t g64 = iq2s_grid[i];
        __half2 h[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            h[j] = __floats2half2_rn((float) ((g64 >> (16 * j)) & 0xffu) * 0.25f,
                                     (float) ((g64 >> (16 * j + 8)) & 0xffu) * 0.25f);
        g_iq2s_h2[i] = *reinterpret_cast<const uint4*>(h);
    }
#endif
}

constexpr int V_THREADS = 256;
constexpr int V_BN = 128;

__host__ __device__ constexpr size_t v_gemm_smem(int bm, int wk, int xk) {
    const size_t tile = (size_t) V_BN * (wk + 8) * sizeof(__half) + (size_t) bm * (xk + 8) * sizeof(__half);
    const size_t out = (size_t) bm * (V_BN + 4) * sizeof(float);
    return tile > out ? tile : out;
}

__device__ __forceinline__ void dq_sub_h2(int ty, const uint8_t* wr, int ibs, int ib, int il, __half* dst,
                                          const uint4* sm_g16, const uint2* sm_g18, const uint4* sm_sgn) {
    if (ty == 16) {
        const block_iq2_xxs* blk = reinterpret_cast<const block_iq2_xxs*>(wr) + ibs;
        const uint16_t* q2 = blk->qs + 4 * ib;
        const uint32_t gidx = (((uint32_t) q2[0] | ((uint32_t) q2[1] << 16)) >> (8 * il)) & 0xffu;
        const uint32_t aux32 = (uint32_t) q2[2] | ((uint32_t) q2[3] << 16);
        const float sc = __uint_as_float(0x4b000000u | (aux32 >> 28)) - 8388607.5f;
        const __half2 dh2 = __float2half2_rn(__half2float(blk->d) * sc);
        const uint4 g = sm_g16[gidx];
        const uint4 s = sm_sgn[(aux32 >> (7 * il)) & 127u];
        uint4 o;
        o.x = h2mul_u(g.x ^ s.x, dh2);
        o.y = h2mul_u(g.y ^ s.y, dh2);
        o.z = h2mul_u(g.z ^ s.z, dh2);
        o.w = h2mul_u(g.w ^ s.w, dh2);
        *reinterpret_cast<uint4*>(dst) = o;
    } else if (ty == 18) {
        const block_iq3_xxs* blk = reinterpret_cast<const block_iq3_xxs*>(wr) + ibs;
        const uint8_t* q3 = blk->qs + 8 * ib;
        const uint16_t* gas = reinterpret_cast<const uint16_t*>(blk->qs + QK_K / 4) + 2 * ib;
        const uint2 g0 = sm_g18[q3[2 * il + 0]];
        const uint2 g1 = sm_g18[q3[2 * il + 1]];
        const uint32_t aux32 = (uint32_t) gas[0] | ((uint32_t) gas[1] << 16);
        const float sc = __uint_as_float(0x4b000000u | (aux32 >> 28)) - 8388607.5f;
        const __half2 dh2 = __float2half2_rn(__half2float(blk->d) * sc);
        const uint4 s = sm_sgn[(aux32 >> (7 * il)) & 127u];
        uint4 o;
        o.x = h2mul_u(g0.x ^ s.x, dh2);
        o.y = h2mul_u(g0.y ^ s.y, dh2);
        o.z = h2mul_u(g1.x ^ s.z, dh2);
        o.w = h2mul_u(g1.y ^ s.w, dh2);
        *reinterpret_cast<uint4*>(dst) = o;
    } else {
        const block_iq2_s* blk = reinterpret_cast<const block_iq2_s*>(wr) + ibs;
        const uint32_t idx = (uint32_t) blk->qs[4 * ib + il] | (((uint32_t) blk->qh[ib] << (8 - 2 * il)) & 0x300u);
        const uint32_t sc_u = (blk->scales[ib] >> (4 * (il >> 1))) & 0xfu;
        const float sc = __uint_as_float(0x4b000000u | sc_u) - 8388607.5f;
        const __half2 dh2 = __float2half2_rn(__half2float(blk->d) * sc);
        const uint4 g = __ldg(&g_iq2s_h2[idx]);
        const uint4 s = sm_sgn[blk->qs[QK_K / 8 + 4 * ib + il]];
        uint4 o;
        o.x = h2mul_u(g.x ^ s.x, dh2);
        o.y = h2mul_u(g.y ^ s.y, dh2);
        o.z = h2mul_u(g.z ^ s.z, dh2);
        o.w = h2mul_u(g.w ^ s.w, dh2);
        *reinterpret_cast<uint4*>(dst) = o;
    }
}

// Adaptive zero-spill Volta FP16-TC grouped IQ GEMM:
//   - BM=16, WK=128, XK=128, MT=1, OCC=2 (avg_rows <= 20)
//   - BM=32, WK=128, XK=64,  MT=1, OCC=2 (avg_rows <= 40)
//   - BM=64, WK=64,  XK=64,  MT=1, OCC=2 (avg_rows <= 96)  -> 33.3 TFLOPS IQ2_XXS, 30.1 TFLOPS IQ2_S
//   - BM=64, WK=256, XK=128, MT=4, OCC=1 (avg_rows > 96)   -> 42.0 TFLOPS IQ2_XXS
template <int TY, int BM, int WK, int XK, int MT, int OCC>
__global__ void __launch_bounds__(V_THREADS, OCC) v100_gemm_iq_kernel(
        const uint8_t* __restrict__ W, size_t expert_bytes, size_t row_bytes, int K,
        const __half* __restrict__ X, int ldx, const int32_t* __restrict__ bounds,
        const int2* __restrict__ tiles, int ch_per_e, float* __restrict__ Y, int ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    static_assert(BM == 16 || BM == 32 || BM == 64);
    static_assert(WK == 64 || WK == 128 || WK == 256);
    constexpr int LDW = WK + 8, LDX = XK + 8;
    constexpr int M_FRAGS = (BM == 64) ? 2 : 1;
    constexpr int N_FRAGS = (BM == 16) ? 1 : 2;
    constexpr int XQ = BM * (XK / 8) / V_THREADS;
    static_assert(XQ >= 1 && BM * (XK / 8) == XQ * V_THREADS);

    extern __shared__ __align__(16) unsigned char sm_raw[];
    __half* sw = reinterpret_cast<__half*>(sm_raw);
    __half* sx = sw + V_BN * LDW;

    int e, row_off;
    if (tiles != nullptr) {
        const int2 tl = tiles[blockIdx.y];
        e = tl.x;
        row_off = tl.y;
    } else {
        e = blockIdx.y / ch_per_e;
        row_off = (blockIdx.y % ch_per_e) * (MT * BM);
    }
    const int c0 = bounds[e] + row_off, r1 = bounds[e + 1];
    if (c0 >= r1) return;
    const int crow = min(MT * BM, r1 - c0);
    const int nmt = (crow + BM - 1) / BM;
    const int n0 = blockIdx.x * V_BN;
    const uint8_t* we = W + (size_t) e * expert_bytes;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    const int wm = (BM == 16) ? 0 : (warp >> 2);
    const int wn = (BM == 16) ? warp : (warp & 3);
    const int wm_row = wm * (M_FRAGS * 16);
    const int wn_col = wn * (N_FRAGS * 16);

    __shared__ __align__(16) uint4 sm_g16[TY == 16 ? 256 : 1];
    __shared__ __align__(8) uint2 sm_g18[TY == 18 ? 256 : 1];
    __shared__ __align__(16) uint4 sm_sgn[TY == 22 ? 256 : 128];

    if constexpr (TY == 16) {
        sm_g16[tid] = g_iq2xxs_h2[tid];
        if (tid < 128) sm_sgn[tid] = g_sgn_xor[tid];
        __syncthreads();
    } else if constexpr (TY == 18) {
        sm_g18[tid] = g_iq3xxs_h2[tid];
        if (tid < 128) sm_sgn[tid] = g_sgn_xor[tid];
        __syncthreads();
    } else {
        sm_sgn[tid] = g_sgn256_xor[tid];
        __syncthreads();
    }

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[MT][M_FRAGS][N_FRAGS];
#pragma unroll
    for (int t = 0; t < MT; ++t)
#pragma unroll
        for (int a = 0; a < M_FRAGS; ++a)
#pragma unroll
            for (int b = 0; b < N_FRAGS; ++b) wmma::fill_fragment(acc[t][a][b], 0.0f);

    if constexpr (WK == XK) {
        // Single-phase fast loop (WK == XK == 64 or 128): only 2 syncs per k0 (1 if MT==1)!
        for (int k0 = 0; k0 < K; k0 += WK) {
            const int ibs = k0 >> 8;
            if constexpr (WK == 64) {
                const int qh = (k0 >> 6) & 3;
                const int sub = lane & 7, rr = lane >> 3;
                const int ib = 2 * qh + (sub & 1), il = sub >> 1;
                const int col_off = 32 * (sub & 1) + 8 * il;
                for (int r = 4 * warp + rr; r < V_BN; r += 32)
                    dq_sub_h2(TY, we + (size_t) (n0 + r) * row_bytes, ibs, ib, il, sw + r * LDW + col_off,
                              sm_g16, sm_g18, sm_sgn);
            } else {
                const int kh = (k0 >> 7) & 1;
                const int sub = lane & 15, rr = lane >> 4;
                const int ib = 4 * kh + (sub & 3), il = sub >> 2;
                const int col_off = 32 * (sub & 3) + 8 * il;
                for (int r = 2 * warp + rr; r < V_BN; r += 16)
                    dq_sub_h2(TY, we + (size_t) (n0 + r) * row_bytes, ibs, ib, il, sw + r * LDW + col_off,
                              sm_g16, sm_g18, sm_sgn);
            }
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                if (t >= nmt) break;
                const int rows = min(BM, crow - t * BM);
                if (t > 0) __syncthreads();
#pragma unroll
                for (int q = 0; q < XQ; ++q) {
                    const int i = tid + q * V_THREADS;
                    const int r = i / (XK / 8), c = (i % (XK / 8)) * 8;
                    const int row = c0 + t * BM + r;
                    *reinterpret_cast<uint4*>(sx + r * LDX + c) =
                        r < rows ? *reinterpret_cast<const uint4*>(X + (size_t) row * ldx + k0 + c)
                                 : make_uint4(0, 0, 0, 0);
                }
                __syncthreads();
#pragma unroll
                for (int kk = 0; kk < WK; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[M_FRAGS];
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[N_FRAGS];
#pragma unroll
                    for (int fa = 0; fa < M_FRAGS; ++fa)
                        wmma::load_matrix_sync(a[fa], sx + (wm_row + fa * 16) * LDX + kk, LDX);
#pragma unroll
                    for (int fb = 0; fb < N_FRAGS; ++fb)
                        wmma::load_matrix_sync(b[fb], sw + (wn_col + fb * 16) * LDW + kk, LDW);
#pragma unroll
                    for (int fa = 0; fa < M_FRAGS; ++fa)
#pragma unroll
                        for (int fb = 0; fb < N_FRAGS; ++fb)
                            wmma::mma_sync(acc[t][fa][fb], a[fa], b[fb], acc[t][fa][fb]);
                }
            }
            __syncthreads();
        }
    } else {
        // Multi-half loop with register-prefetched X (WK=128/256, XK=64/128)
        const int nx = WK / XK, per_k = nmt * nx, total = (K / WK) * per_k;
        uint4 xr[XQ];
        auto load_x = [&](int it) {
            const int kb = it / per_k, rem = it % per_k, t = rem / nx, xh = rem % nx;
            const int rows = min(BM, crow - t * BM);
#pragma unroll
            for (int q = 0; q < XQ; ++q) {
                const int i = tid + q * V_THREADS;
                const int r = i / (XK / 8), c = (i % (XK / 8)) * 8;
                const int row = c0 + t * BM + r;
                xr[q] = r < rows ? *reinterpret_cast<const uint4*>(X + (size_t) row * ldx + kb * WK + xh * XK + c)
                                 : make_uint4(0, 0, 0, 0);
            }
        };
        load_x(0);
        int it = 0;
        for (int k0 = 0; k0 < K; k0 += WK) {
            const int ibs = k0 >> 8;
            if constexpr (WK == 128) {
                const int kh = (k0 >> 7) & 1;
                const int sub = lane & 15, rr = lane >> 4;
                const int ib = 4 * kh + (sub & 3), il = sub >> 2;
                const int col_off = 32 * (sub & 3) + 8 * il;
                for (int r = 2 * warp + rr; r < V_BN; r += 16)
                    dq_sub_h2(TY, we + (size_t) (n0 + r) * row_bytes, ibs, ib, il, sw + r * LDW + col_off,
                              sm_g16, sm_g18, sm_sgn);
            } else {
                const int ib = lane & 7, il = lane >> 3;
                const int col_off = 32 * ib + 8 * il;
                for (int r = warp; r < V_BN; r += 8)
                    dq_sub_h2(TY, we + (size_t) (n0 + r) * row_bytes, ibs, ib, il, sw + r * LDW + col_off,
                              sm_g16, sm_g18, sm_sgn);
            }
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                if (t >= nmt) break;
#pragma unroll 1
                for (int xh = 0; xh < WK / XK; ++xh, ++it) {
                    __syncthreads();
#pragma unroll
                    for (int q = 0; q < XQ; ++q) {
                        const int i = tid + q * V_THREADS;
                        const int r = i / (XK / 8), c = (i % (XK / 8)) * 8;
                        *reinterpret_cast<uint4*>(sx + r * LDX + c) = xr[q];
                    }
                    __syncthreads();
                    if (it + 1 < total) load_x(it + 1);
#pragma unroll
                    for (int kk = 0; kk < XK; kk += 16) {
                        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[M_FRAGS];
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[N_FRAGS];
#pragma unroll
                        for (int fa = 0; fa < M_FRAGS; ++fa)
                            wmma::load_matrix_sync(a[fa], sx + (wm_row + fa * 16) * LDX + kk, LDX);
#pragma unroll
                        for (int fb = 0; fb < N_FRAGS; ++fb)
                            wmma::load_matrix_sync(b[fb], sw + (wn_col + fb * 16) * LDW + xh * XK + kk, LDW);
#pragma unroll
                        for (int fa = 0; fa < M_FRAGS; ++fa)
#pragma unroll
                            for (int fb = 0; fb < N_FRAGS; ++fb)
                                wmma::mma_sync(acc[t][fa][fb], a[fa], b[fb], acc[t][fa][fb]);
                    }
                }
            }
            __syncthreads();
        }
    }

    float* so = reinterpret_cast<float*>(sm_raw);
    constexpr int LDO = V_BN + 4;
#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t >= nmt) break;
        const int rows = min(BM, crow - t * BM);
#pragma unroll
        for (int fa = 0; fa < M_FRAGS; ++fa)
#pragma unroll
            for (int fb = 0; fb < N_FRAGS; ++fb)
                wmma::store_matrix_sync(so + (wm_row + fa * 16) * LDO + wn_col + fb * 16,
                                        acc[t][fa][fb], LDO, wmma::mem_row_major);
        __syncthreads();
        for (int i = tid; i < rows * (V_BN / 4); i += V_THREADS) {
            const int r = i / (V_BN / 4), c = (i % (V_BN / 4)) * 4;
            *reinterpret_cast<float4*>(Y + (size_t) (c0 + t * BM + r) * ldy + n0 + c) =
                *reinterpret_cast<const float4*>(so + r * LDO + c);
        }
        __syncthreads();
    }
#endif
}

// ---- Volta FP16-TC sparse MLA prompt attention (64 heads/block sharing 1 load of sl, in-register sm_70 rescale, 0 spills).
__device__ __forceinline__ void rescale_acc_sm70(wmma::fragment<wmma::accumulator, 16, 16, 16, float>& f,
                                                 float s0, float s1) {
    f.x[0] *= s0; f.x[1] *= s0; f.x[4] *= s0; f.x[5] *= s0;
    f.x[2] *= s1; f.x[3] *= s1; f.x[6] *= s1; f.x[7] *= s1;
}

template <int MAX_H>
__global__ void __launch_bounds__((MAX_H / 16) * 64, 1) v100_mla_attn_kernel(
        const float* __restrict__ q_abs, const uint16_t* __restrict__ lat,
        const int* __restrict__ cells_all, const int* __restrict__ n_sel_arr,
        int n_sel_max, int n_head, float scale, float* __restrict__ ctx, bool q8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    constexpr int KV = 512, LDS = KV + 8, LDP = 24;
    constexpr int NWARPS = (MAX_H / 16) * 2;
    constexpr int NTHR = NWARPS * 32;
    constexpr int RSTEP = NTHR >> 4;
    extern __shared__ __align__(16) unsigned char sm_raw[];
    __half* sq = reinterpret_cast<__half*>(sm_raw);
    __half* sl = sq + MAX_H * LDS;
    __shared__ __align__(16) __half ph[MAX_H][LDP];
    __shared__ __align__(16) float scores[NWARPS][16][16];
    __shared__ float qi[MAX_H], sm[MAX_H], denom[MAX_H], rescale[MAX_H];
    __shared__ int cells[16];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int t = blockIdx.x, ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t) t * n_sel_max;

    for (int h = warp; h < MAX_H; h += NWARPS) {
        if (h < n_head) {
            const float* qr = q_abs + ((size_t) t * n_head + h) * KV;
            float mx = 0.0f;
            for (int c = lane; c < KV; c += 32) mx = fmaxf(mx, fabsf(qr[c]));
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            int ex = 0;
            if (mx > 0.0f) { frexpf(mx, &ex); ex = max(-60, min(60, 14 - ex)); }
            const float f = ldexpf(1.0f, ex);
            if (lane == 0) qi[h] = ldexpf(1.0f, -ex) * scale;
            for (int c = lane * 2; c < KV; c += 64)
                *reinterpret_cast<__half2*>(sq + h * LDS + c) = __floats2half2_rn(qr[c] * f, qr[c + 1] * f);
        } else {
            if (lane == 0) qi[h] = 0.0f;
            for (int c = lane * 2; c < KV; c += 64)
                *reinterpret_cast<__half2*>(sq + h * LDS + c) = __floats2half2_rn(0.0f, 0.0f);
        }
    }
    if (tid < MAX_H) { sm[tid] = -INFINITY; denom[tid] = 0.0f; }
    __syncthreads();

    const int hg = warp >> 1, dh = warp & 1;
    const int r0_lane = (lane & 1) | ((lane & 16) >> 2) | ((lane & 4) << 1);
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[16];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) wmma::fill_fragment(acc[nt], 0.0f);

    for (int s0 = 0; s0 < ns; s0 += 16) {
        if (tid < 16) cells[tid] = s0 + tid < ns ? cl[s0 + tid] : -1;
        __syncthreads();
        for (int i = tid; i < 16 * (KV / 8); i += NTHR) {
            const int rr = i >> 6, c8 = i & 63, cell = cells[rr];
            *reinterpret_cast<uint4*>(sl + rr * LDS + c8 * 8) =
                cell < 0 ? make_uint4(0, 0, 0, 0)
                         : q8 ? glmb::lat8_h8(glmb::lat8_rec(lat, KV, cell), KV, c8)
                              : *reinterpret_cast<const uint4*>(lat + (size_t) cell * KV + c8 * 8);
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> dot;
        wmma::fill_fragment(dot, 0.0f);
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
            wmma::load_matrix_sync(a, sq + (hg * 16) * LDS + dh * 256 + k * 16, LDS);
            wmma::load_matrix_sync(b, sl + dh * 256 + k * 16, LDS);
            wmma::mma_sync(dot, a, b, dot);
        }
        wmma::store_matrix_sync(&scores[warp][0][0], dot, 16, wmma::mem_row_major);
        __syncthreads();

        const int sr_loc = tid >> 4, sc = tid & 15;
#pragma unroll
        for (int sr0 = 0; sr0 < MAX_H; sr0 += RSTEP) {
            const int sr = sr0 + sr_loc;
            const int g = sr >> 4, rl = sr & 15;
            float v = (scores[g * 2 + 0][rl][sc] + scores[g * 2 + 1][rl][sc]) * qi[sr];
            v = cells[sc] < 0 ? -INFINITY : v;
            float m = v;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            const float old_m = sm[sr], new_m = fmaxf(old_m, m);
            const float p = (v == -INFINITY) ? 0.0f : __expf(v - new_m);
            float sum = p;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            ph[sr][sc] = __float2half(p);
            if (sc == 0) {
                const float rsc = (old_m == -INFINITY) ? 0.0f : __expf(old_m - new_m);
                rescale[sr] = rsc;
                denom[sr] = denom[sr] * rsc + sum;
                sm[sr] = new_m;
            }
        }
        __syncthreads();

        if (s0 > 0) {
            const float rs0 = rescale[hg * 16 + r0_lane];
            const float rs1 = rescale[hg * 16 + r0_lane + 2];
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) rescale_acc_sm70(acc[nt], rs0, rs1);
        }

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> ah;
        wmma::load_matrix_sync(ah, &ph[hg * 16][0], LDP);
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bv;
            wmma::load_matrix_sync(bv, sl + dh * 256 + nt * 16, LDS);
            wmma::mma_sync(acc[nt], ah, bv, acc[nt]);
        }
        __syncthreads();
    }

    const float inv0 = denom[hg * 16 + r0_lane] > 0.f ? 1.f / denom[hg * 16 + r0_lane] : 0.f;
    const float inv1 = denom[hg * 16 + r0_lane + 2] > 0.f ? 1.f / denom[hg * 16 + r0_lane + 2] : 0.f;
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        rescale_acc_sm70(acc[nt], inv0, inv1);
        wmma::store_matrix_sync(&scores[warp][0][0], acc[nt], 16, wmma::mem_row_major);
        __syncwarp();
        for (int idx = lane; idx < 256; idx += 32) {
            const int rr = idx >> 4, cc = idx & 15;
            if (hg * 16 + rr < n_head)
                ctx[((size_t) t * n_head + hg * 16 + rr) * KV + dh * 256 + nt * 16 + cc] = scores[warp][rr][cc];
        }
        __syncwarp();
    }
#endif
}

__global__ void v100_bf16_to_f16_kernel(const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, int64_t n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint32_t u = (uint32_t) src[i] << 16;
        dst[i] = __half_as_ushort(__float2half(__uint_as_float(u)));
    }
#endif
}

__global__ void v100_pack_heads_f16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst,
                                           int T, int n_head, int D) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    const int64_t total = (int64_t) T * n_head * D;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        const int d = (int) (i % D);
        const int64_t th = i / D;
        const int h = (int) (th % n_head);
        const int t = (int) (th / n_head);
        dst[((int64_t) h * T + t) * D + d] = __half_as_ushort(__float2half(src[i]));
    }
#endif
}

constexpr size_t kMla64Smem = (size_t) (64 + 16) * (512 + 8) * sizeof(__half);
constexpr size_t kMla32Smem = (size_t) (32 + 16) * (512 + 8) * sizeof(__half);
constexpr int kMaxTileBuf = 8192;

struct V100DevTileBuf {
    int2* d_tiles = nullptr;
    int cap = 0;
};

V100DevTileBuf& v100_tile_buf(int dev) {
    static V100DevTileBuf bufs[64];
    return bufs[dev & 63];
}

static std::atomic<unsigned> g_v100_per_dev[64]{};
static void v100_preload_decode_kernels();

unsigned v100_caps(int dev) {
    static std::mutex init_mu;
    if (dev < 0 || dev >= 64) return 0;
    unsigned cached = g_v100_per_dev[dev].load(std::memory_order_acquire);
    if (cached & 1u) return cached;
    std::lock_guard<std::mutex> lk(init_mu);
    cached = g_v100_per_dev[dev].load(std::memory_order_relaxed);
    if (!(cached & 1u)) {
        unsigned caps = 1u;
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            major == 7 && minor == 0) {
            caps |= 2u;  // is_sm70
            // Initialize pre-baked FP16 codebook LUTs once on this device.
            int prev_dev = dev;
            cudaGetDevice(&prev_dev);
            if (prev_dev != dev) cudaSetDevice(dev);
            v100_init_luts_kernel<<<1, 256>>>();
            cudaDeviceSynchronize();
            bool ok = cudaGetLastError() == cudaSuccess;
            v100_preload_decode_kernels();
            auto set_smem = [&](const void* fn, size_t bytes) {
                if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes) != cudaSuccess) {
                    (void) cudaGetLastError();
                    ok = false;
                }
#if !defined(MAYA_USE_HIP)
                if (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                         cudaSharedmemCarveoutMaxShared) != cudaSuccess) {
                    (void) cudaGetLastError();
                }
#endif
            };
            const size_t s16 = v_gemm_smem(16, 128, 128);
            const size_t s32 = v_gemm_smem(32, 128, 64);
            const size_t s64s = v_gemm_smem(64, 64, 64);
            const size_t s64w = v_gemm_smem(64, 256, 128);
            set_smem((const void*) v100_gemm_iq_kernel<16, 16, 128, 128, 1, 2>, s16);
            set_smem((const void*) v100_gemm_iq_kernel<18, 16, 128, 128, 1, 2>, s16);
            set_smem((const void*) v100_gemm_iq_kernel<22, 16, 128, 128, 1, 2>, s16);
            set_smem((const void*) v100_gemm_iq_kernel<16, 32, 128, 64, 1, 2>, s32);
            set_smem((const void*) v100_gemm_iq_kernel<18, 32, 128, 64, 1, 2>, s32);
            set_smem((const void*) v100_gemm_iq_kernel<22, 32, 128, 64, 1, 2>, s32);
            set_smem((const void*) v100_gemm_iq_kernel<16, 64, 64, 64, 1, 2>, s64s);
            set_smem((const void*) v100_gemm_iq_kernel<18, 64, 64, 64, 1, 2>, s64s);
            set_smem((const void*) v100_gemm_iq_kernel<22, 64, 64, 64, 1, 2>, s64s);
            set_smem((const void*) v100_gemm_iq_kernel<16, 64, 256, 128, 4, 1>, s64w);
            set_smem((const void*) v100_gemm_iq_kernel<18, 64, 256, 128, 4, 1>, s64w);
            set_smem((const void*) v100_gemm_iq_kernel<22, 64, 256, 128, 4, 1>, s64w);
            if (ok) caps |= 4u;
            bool mla_ok = cudaFuncSetAttribute((const void*) v100_mla_attn_kernel<64>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kMla64Smem) == cudaSuccess &&
                          cudaFuncSetAttribute((const void*) v100_mla_attn_kernel<32>,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kMla32Smem) == cudaSuccess;
            if (mla_ok) {
#if !defined(MAYA_USE_HIP)
                (void) cudaFuncSetAttribute((const void*) v100_mla_attn_kernel<64>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout,
                                            cudaSharedmemCarveoutMaxShared);
                (void) cudaFuncSetAttribute((const void*) v100_mla_attn_kernel<32>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout,
                                            cudaSharedmemCarveoutMaxShared);
#endif
                caps |= 8u;
            } else {
                (void) cudaGetLastError();
            }
            if (prev_dev != dev) cudaSetDevice(prev_dev);
        }
        g_v100_per_dev[dev].store(caps, std::memory_order_release);
        cached = caps;
    }
    return cached;
}

inline bool is_sm70_ready(int dev, cudaStream_t s) {
    if (dev < 0 || dev >= 64) return false;
    const unsigned cached = g_v100_per_dev[dev].load(std::memory_order_acquire);
    if (cached & 1u) return (cached & 2u) != 0;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) return false;
    return (v100_caps(dev) & 2u) != 0;
}

template <int TY>
bool launch_v100_gemm_iq(int dev, const uint8_t* w, size_t expert_bytes, size_t row_bytes, int n_out, int K,
                         const __half* x, int ldx, const int32_t* bounds, int n_experts, int max_rows,
                         int avg_rows, const int32_t* h_bounds, float* Y, int ldy, cudaStream_t s) {
    if (h_bounds != nullptr) {
        int n16 = 0, n32 = 0, n64 = 0, n256 = 0;
        for (int e = 0; e < n_experts; ++e) {
            const int r = h_bounds[e + 1] - h_bounds[e];
            if (r <= 0) continue;
            if (r <= 16) ++n16;
            else if (r <= 32) ++n32;
            else if (r <= 64) ++n64;
            else n256 += (r + 255) >> 8;
        }
        const int total = n16 + n32 + n64 + n256;
        if (total == 0) return true;
        if (total <= kMaxTileBuf) {
            auto& tb = v100_tile_buf(dev);
            if (tb.cap < total) {
                if (tb.d_tiles != nullptr) cudaFree(tb.d_tiles);
                tb.d_tiles = nullptr;
                tb.cap = 0;
                const int want = std::max(total, 1024);
                if (cudaMalloc(&tb.d_tiles, (size_t) want * sizeof(int2)) == cudaSuccess) {
                    tb.cap = want;
                } else {
                    (void) cudaGetLastError();
                }
            }
            if (tb.d_tiles != nullptr && tb.cap >= total) {
                int2 h_tiles[kMaxTileBuf];
                int o16 = 0, o32 = n16, o64 = n16 + n32, o256 = n16 + n32 + n64;
                for (int e = 0; e < n_experts; ++e) {
                    const int r = h_bounds[e + 1] - h_bounds[e];
                    if (r <= 0) continue;
                    if (r <= 16) h_tiles[o16++] = make_int2(e, 0);
                    else if (r <= 32) h_tiles[o32++] = make_int2(e, 0);
                    else if (r <= 64) h_tiles[o64++] = make_int2(e, 0);
                    else {
                        for (int off = 0; off < r; off += 256) h_tiles[o256++] = make_int2(e, off);
                    }
                }
                cudaMemcpyAsync(tb.d_tiles, h_tiles, (size_t) total * sizeof(int2), cudaMemcpyHostToDevice, s);
                const unsigned gx = (unsigned) (n_out / V_BN);
                if (n16 > 0)
                    v100_gemm_iq_kernel<TY, 16, 128, 128, 1, 2>
                        <<<dim3(gx, (unsigned) n16), V_THREADS, v_gemm_smem(16, 128, 128), s>>>(
                            w, expert_bytes, row_bytes, K, x, ldx, bounds, tb.d_tiles, 1, Y, ldy);
                if (n32 > 0)
                    v100_gemm_iq_kernel<TY, 32, 128, 64, 1, 2>
                        <<<dim3(gx, (unsigned) n32), V_THREADS, v_gemm_smem(32, 128, 64), s>>>(
                            w, expert_bytes, row_bytes, K, x, ldx, bounds, tb.d_tiles + n16, 1, Y, ldy);
                if (n64 > 0)
                    v100_gemm_iq_kernel<TY, 64, 64, 64, 1, 2>
                        <<<dim3(gx, (unsigned) n64), V_THREADS, v_gemm_smem(64, 64, 64), s>>>(
                            w, expert_bytes, row_bytes, K, x, ldx, bounds, tb.d_tiles + n16 + n32, 1, Y, ldy);
                if (n256 > 0)
                    v100_gemm_iq_kernel<TY, 64, 256, 128, 4, 1>
                        <<<dim3(gx, (unsigned) n256), V_THREADS, v_gemm_smem(64, 256, 128), s>>>(
                            w, expert_bytes, row_bytes, K, x, ldx, bounds, tb.d_tiles + n16 + n32 + n64, 1, Y, ldy);
                return cudaGetLastError() == cudaSuccess;
            }
        }
    }
    const int eff = avg_rows > 0 ? avg_rows : max_rows;
    if (eff <= 20) {
        constexpr int BM = 16, WK = 128, XK = 128, MT = 1, OCC = 2;
        const int chunks = (max_rows + BM - 1) / BM;
        const dim3 grid((unsigned) (n_out / V_BN), (unsigned) (n_experts * chunks));
        v100_gemm_iq_kernel<TY, BM, WK, XK, MT, OCC><<<grid, V_THREADS, v_gemm_smem(BM, WK, XK), s>>>(
            w, expert_bytes, row_bytes, K, x, ldx, bounds, nullptr, chunks, Y, ldy);
    } else if (eff <= 40) {
        constexpr int BM = 32, WK = 128, XK = 64, MT = 1, OCC = 2;
        const int chunks = (max_rows + BM - 1) / BM;
        const dim3 grid((unsigned) (n_out / V_BN), (unsigned) (n_experts * chunks));
        v100_gemm_iq_kernel<TY, BM, WK, XK, MT, OCC><<<grid, V_THREADS, v_gemm_smem(BM, WK, XK), s>>>(
            w, expert_bytes, row_bytes, K, x, ldx, bounds, nullptr, chunks, Y, ldy);
    } else if (eff <= 96) {
        constexpr int BM = 64, WK = 64, XK = 64, MT = 1, OCC = 2;
        const int chunks = (max_rows + BM - 1) / BM;
        const dim3 grid((unsigned) (n_out / V_BN), (unsigned) (n_experts * chunks));
        v100_gemm_iq_kernel<TY, BM, WK, XK, MT, OCC><<<grid, V_THREADS, v_gemm_smem(BM, WK, XK), s>>>(
            w, expert_bytes, row_bytes, K, x, ldx, bounds, nullptr, chunks, Y, ldy);
    } else {
        constexpr int BM = 64, WK = 256, XK = 128, MT = 4, OCC = 1;
        const int chunks = (max_rows + MT * BM - 1) / (MT * BM);
        const dim3 grid((unsigned) (n_out / V_BN), (unsigned) (n_experts * chunks));
        v100_gemm_iq_kernel<TY, BM, WK, XK, MT, OCC><<<grid, V_THREADS, v_gemm_smem(BM, WK, XK), s>>>(
            w, expert_bytes, row_bytes, K, x, ldx, bounds, nullptr, chunks, Y, ldy);
    }
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace

bool compiled() noexcept { return true; }

bool is_sm70_device(int dev) noexcept { return (v100_caps(dev) & 2u) != 0; }

bool gemm_iq_f16_grouped_supported(int dev) noexcept { return (v100_caps(dev) & 4u) != 0; }

bool gemm_iq_f16_grouped(int ty, const void* W, size_t expert_bytes, int n_out, int K, const void* X, int ldx,
                         const int32_t* bounds, int n_experts, int max_rows, float* Y, int ldy, void* stream,
                         int avg_rows, const int32_t* h_bounds) {
    if (ty != 16 && ty != 18 && ty != 22) return false;
    if (n_out <= 0 || K <= 0 || n_out % V_BN != 0 || K % 256 != 0 || n_experts <= 0 || max_rows <= 0) return false;
    if (ldx < K || ldx % 8 != 0 || ldy < n_out || ldy % 4 != 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || !gemm_iq_f16_grouped_supported(dev)) return false;
    const size_t row_bytes = iq_row_bytes(ty, K);
    cudaStream_t s = (cudaStream_t) stream;
    const auto* w = reinterpret_cast<const uint8_t*>(W);
    const auto* x = reinterpret_cast<const __half*>(X);
    if (ty == 16) return launch_v100_gemm_iq<16>(dev, w, expert_bytes, row_bytes, n_out, K, x, ldx, bounds, n_experts, max_rows, avg_rows, h_bounds, Y, ldy, s);
    if (ty == 18) return launch_v100_gemm_iq<18>(dev, w, expert_bytes, row_bytes, n_out, K, x, ldx, bounds, n_experts, max_rows, avg_rows, h_bounds, Y, ldy, s);
    return launch_v100_gemm_iq<22>(dev, w, expert_bytes, row_bytes, n_out, K, x, ldx, bounds, n_experts, max_rows, avg_rows, h_bounds, Y, ldy, s);
}

bool mla_attn_wmma(const float* q_abs, const uint16_t* lat, const int* cells, const int* n_sel, int n_sel_max,
                   int n_head, int kv_lora, float scale, int T, float* ctx, void* stream, bool lat_q8) {
    if (T <= 0) return true;
    if (kv_lora != 512 || n_head <= 0 || n_head > 64) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || (v100_caps(dev) & 8u) == 0) return false;
    cudaStream_t s = (cudaStream_t) stream;
    if (n_head <= 32)
        v100_mla_attn_kernel<32><<<(unsigned) T, 128, kMla32Smem, s>>>(
            q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, ctx, lat_q8);
    else
        v100_mla_attn_kernel<64><<<(unsigned) T, 256, kMla64Smem, s>>>(
            q_abs, lat, cells, n_sel, n_sel_max, n_head, scale, ctx, lat_q8);
    return cudaGetLastError() == cudaSuccess;
}

bool kda_rec_split(float*, float*, float*, float*, const float*, const float*, float, const float*, float*,
                   const float*, const float*, float, int, int, void*, void*) {
    // gb::kda_rec_split (glm_batch.cu) is faster on sm_70 than the warp-shuffle trial; fall back to it.
    return false;
}

bool bf16_to_f16(const uint16_t* src, uint16_t* dst, int64_t n, void* stream) {
    if (n <= 0) return true;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || !is_sm70_device(dev)) return false;
    v100_bf16_to_f16_kernel<<<1024, 256, 0, (cudaStream_t) stream>>>(src, dst, n);
    return cudaGetLastError() == cudaSuccess;
}

bool pack_heads_f16(const float* src, uint16_t* dst, int T, int n_head, int D, void* stream) {
    if (T <= 0 || n_head <= 0 || D <= 0) return true;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || !is_sm70_device(dev)) return false;
    v100_pack_heads_f16_kernel<<<2048, 256, 0, (cudaStream_t) stream>>>(src, dst, T, n_head, D);
    return cudaGetLastError() == cudaSuccess;
}

// ============================================================================
// Volta (sm_70) decode kernels (Lever 2): bit-identical math to glm_fast.cu
// ============================================================================
namespace {

unsigned v100_decode_mask() {
    static const unsigned mask = [] {
        const char* v = getenv("MAYA_V100_DECODE");
        if (v != nullptr && std::atoi(v) == 0) return 0u;
        const char* m = getenv("MAYA_V100_DECODE_MASK");
        if (m != nullptr && m[0] != '\0') return (unsigned) std::strtoul(m, nullptr, 0);
        return 0x3fu;
    }();
    return mask;
}
bool v100_decode_enabled(unsigned bit) { return (v100_decode_mask() & bit) != 0u; }

__device__ __forceinline__ int v_dp4a_s(int a, int b, int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    return __dp4a(a, b, c);
#else
    (void) a; (void) b; return c;
#endif
}

__device__ __forceinline__ int v_q6_m32(int q) { return (q + 0x60606060) ^ (int) 0x80808080u; }
__device__ __forceinline__ int v_mul_s16(int a, int b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    int r;
    asm("mul.wide.s16 %0, %1, %2;" : "=r"(r) : "h"((short) a), "h"((short) b));
    return r;
#else
    return a * b;
#endif
}
__device__ __forceinline__ float v_i2f_s22(int p) { return __int_as_float(p + 0x4B400000) - 12582912.0f; }
__device__ __forceinline__ int v_get_int_b2(const void* x, int i32) {
    const uint16_t* p = reinterpret_cast<const uint16_t*>(x);
    return (int) p[2 * i32] | ((int) p[2 * i32 + 1] << 16);
}
__device__ __forceinline__ float v_dsigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float v_mv_out(float alpha, float s, float bias) {
    return __fadd_rn(__fmul_rn(alpha, s), bias);
}

__device__ __forceinline__ float v_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float v_block_sum_seq(float v, float* sred) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = v_warp_sum(v);
    __syncthreads();
    if (lane == 0) sred[warp] = v;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < nw; ++i) t += sred[i];
    return t;
}

struct V100MvBatch {
    glmf::MvJob j[glmf::kMaxMvJobs];
    int blk_end[glmf::kMaxMvJobs];
    int n;
    const int* skip;
};

// Direct L1 1-column Q6_K GEMV (zero smem, zero shuffles, q6_m32 + i2f_s22(mul_s16), bit-identical to mv_kernel_t<14>).
template <int NW>
__global__ void __launch_bounds__(NW * 32) v100_mv_q6_kernel(const V100MvBatch b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    if (b.skip != nullptr && *b.skip) return;
    const int bid = blockIdx.x;
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const glmf::MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = (bid - blk0) * NW + warp;
    if (row >= J.n_out) return;
    const size_t rb = (size_t) (J.n_in / 256) * sizeof(block_q6_K);
    const block_q6_K* wp = reinterpret_cast<const block_q6_K*>(reinterpret_cast<const uint8_t*>(J.w) + (size_t) row * rb);
    const block_q8_1* xg = reinterpret_cast<const block_q8_1*>(J.xq);
    const int nblk = J.n_in / 256;
    const int bo = 4 * (lane / 16) + (lane % 16) / 8, ui = lane & 7;
    const int so = 8 * (lane / 16) + (lane % 16) / 4, vs = 2 * ((lane % 16) / 8), qi = 8 * (lane / 16) + ui;
    float acc = 0.0f;
    for (int kbx = 0; kbx < nblk; ++kbx) {
        const block_q8_1* bx = xg + kbx * 8 + bo;
        const float dx0 = __low2float(__ldg(&bx[0].ds)), dx2 = __low2float(__ldg(&bx[2].ds));
        const int u0 = __ldg(&reinterpret_cast<const int*>(bx[0].qs)[ui]);
        const int u2 = __ldg(&reinterpret_cast<const int*>(bx[2].qs)[ui]);
        const block_q6_K* blk = wp + kbx;
        const int vl = v_get_int_b2(blk->ql, lane);
        const int vh = v_get_int_b2(blk->qh, qi) >> vs;
        const int sc0 = blk->scales[so], sc1 = blk->scales[so + 4];
        const int v0 = v_q6_m32((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030));
        const int v1 = v_q6_m32(((vl >> 4) & 0x0f0f0f0f) | (vh & 0x30303030));
        float sf = 0.0f;
        sf += dx0 * v_i2f_s22(v_mul_s16(v_dp4a_s(v0, u0, 0), sc0));
        sf += dx2 * v_i2f_s22(v_mul_s16(v_dp4a_s(v1, u2, 0), sc1));
        acc += __half2float(blk->d) * sf;
    }
    const float v = v_warp_sum(acc);
    if (lane == 0) J.y[row] = v_mv_out(J.alpha, v, J.bias ? J.bias[row] : 0.0f);
#endif
}

// Multi-column Q6_K GEMV (nc = 2..8, e.g. DFlash2 7-column lm_head): smem-staged X + R=2 rows/warp + direct L1 Q6_K.
template <int NC, int R>
__global__ void __launch_bounds__(256) v100_mvc_q6_kernel(const V100MvBatch b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    if (b.skip != nullptr && *b.skip) return;
    extern __shared__ int s_x[];
    const int bid = blockIdx.x;
    int ji = 0;
    while (ji < b.n - 1 && bid >= b.blk_end[ji]) ++ji;
    const glmf::MvJob& J = b.j[ji];
    const int blk0 = ji ? b.blk_end[ji - 1] : 0;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int xw_col = (J.n_in / 32) * (int) (sizeof(block_q8_1) / 4);
    const uint8_t* xbase = reinterpret_cast<const uint8_t*>(J.xq);
    for (int c = 0; c < NC; ++c) {
        const int* src = reinterpret_cast<const int*>(xbase + (size_t) c * J.xq_cstride);
        int* dst = s_x + c * xw_col;
        for (int i = tid; i < xw_col; i += 256) dst[i] = src[i];
    }
    __syncthreads();
    const int row0 = ((bid - blk0) * 8 + warp) * R;
    if (row0 >= J.n_out) return;
    const size_t rb = (size_t) (J.n_in / 256) * sizeof(block_q6_K);
    const block_q6_K* wp[R];
    float acc[R][NC];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        wp[r] = reinterpret_cast<const block_q6_K*>(reinterpret_cast<const uint8_t*>(J.w) +
                                                    (size_t) min(row0 + r, J.n_out - 1) * rb);
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[r][c] = 0.0f;
    }
    const int nblk = J.n_in / 256;
    const int bo = 4 * (lane / 16) + (lane % 16) / 8, ui = lane & 7;
    const int so = 8 * (lane / 16) + (lane % 16) / 4, vs = 2 * ((lane % 16) / 8), qi = 8 * (lane / 16) + ui;
    for (int kbx = 0; kbx < nblk; ++kbx) {
        int v0[R], v1[R], sc0[R], sc1[R];
        float d[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const block_q6_K* blk = wp[r] + kbx;
            const int vl = v_get_int_b2(blk->ql, lane);
            const int vh = v_get_int_b2(blk->qh, qi) >> vs;
            sc0[r] = blk->scales[so];
            sc1[r] = blk->scales[so + 4];
            v0[r] = v_q6_m32((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030));
            v1[r] = v_q6_m32(((vl >> 4) & 0x0f0f0f0f) | (vh & 0x30303030));
            d[r] = __half2float(blk->d);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const block_q8_1* bx = reinterpret_cast<const block_q8_1*>(s_x + c * xw_col) + kbx * 8 + bo;
            const float dx0 = __low2float(bx[0].ds), dx2 = __low2float(bx[2].ds);
            const int u0 = reinterpret_cast<const int*>(bx[0].qs)[ui];
            const int u2 = reinterpret_cast<const int*>(bx[2].qs)[ui];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float sf = 0.0f;
                sf += dx0 * v_i2f_s22(v_mul_s16(v_dp4a_s(v0[r], u0, 0), sc0[r]));
                sf += dx2 * v_i2f_s22(v_mul_s16(v_dp4a_s(v1[r], u2, 0), sc1[r]));
                acc[r][c] += d[r] * sf;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (row0 + r >= J.n_out) continue;
        const float bias = J.bias ? J.bias[row0 + r] : 0.0f;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float v = v_warp_sum(acc[r][c]);
            if (lane == 0) J.y[(size_t) c * J.y_cstride + row0 + r] = v_mv_out(J.alpha, v, bias);
        }
    }
#endif
}

// Volta kda_prep: vectorized 64-bit uint2 BF16 loads into smem with bit-identical stride-32 sum.
__global__ void __launch_bounds__(128) v100_kda_prep_kernel(const glmf::KdaPrepArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int h = blockIdx.x, role = blockIdx.y;
    constexpr int HD = 128;
    const int d_inner = a.n_head * HD;
    __shared__ float sred[4];
    __shared__ float sv[HD];
    if (role < 3) {
        const int c = h * HD + tid;
        const int hist = a.d_conv - 1;
        float* st = a.conv_state + (size_t) role * d_inner * hist + (size_t) hist * c;
        const float* w = a.conv_w[role] + (size_t) a.d_conv * c;
        const float xp = a.proj[role][c];
        float acc = 0.0f;
        for (int tap = 0; tap < hist; ++tap) acc += w[tap] * st[tap];
        acc += w[hist] * xp;
        float y = acc / (1.0f + __expf(-acc));
        for (int j = 0; j + 1 < hist; ++j) st[j] = st[j + 1];
        st[hist - 1] = xp;
        if (role < 2) {
            const float ss = v_block_sum_seq(y * y, sred);
            y = y * rsqrtf(ss + 1e-6f);
        }
        a.out[role][c] = y;
        return;
    }
    const bool is_g1 = role < 7;
    const int quarter = (role - 3) & 3;
    const float* in = is_g1 ? a.fa : a.ga;
    const uint16_t* W = is_g1 ? a.f_b : a.g_b;
    sv[tid] = in[tid];
    __syncthreads();
    const float x0 = sv[lane], x1 = sv[lane + 32], x2 = sv[lane + 64], x3 = sv[lane + 96];
    __shared__ uint16_t sw[4][HD];
    const int rbase = quarter * 32 + warp * 8;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int c = h * HD + rbase + r;
        *reinterpret_cast<uint2*>(&sw[warp][4 * lane]) = *reinterpret_cast<const uint2*>(W + (size_t) c * HD + 4 * lane);
        __syncwarp();
        float acc = 0.0f;
        acc += __uint_as_float((uint32_t) sw[warp][lane] << 16) * x0;
        acc += __uint_as_float((uint32_t) sw[warp][lane + 32] << 16) * x1;
        acc += __uint_as_float((uint32_t) sw[warp][lane + 64] << 16) * x2;
        acc += __uint_as_float((uint32_t) sw[warp][lane + 96] << 16) * x3;
        acc = v_warp_sum(acc);
        if (lane == 0) {
            if (is_g1) {
                const float v = acc + a.dt_bias[c];
                a.g1[c] = a.lower_bound * v_dsigmoid(-v * a.ssm_a[h]);
            } else {
                a.g2[c] = acc;
            }
        }
    }
#endif
}

// ============================================================================
// Volta (sm_70) direct GPU-to-GPU P2P all-reduce kernels (Lever 3)
// ============================================================================
__device__ __forceinline__ unsigned v_ld_acq_sys_u32(const unsigned* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    unsigned r;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(r) : "l"(p) : "memory");
    return r;
#else
    return *(const volatile unsigned*) p;
#endif
}
__device__ __forceinline__ void v_st_rel_sys_u32(unsigned* p, unsigned v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    *(volatile unsigned*) p = v;
#endif
}
__device__ __forceinline__ float4 v_ldcv_f4(const float4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    float4 r;
    asm volatile("ld.global.cv.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p) : "memory");
    return r;
#else
    return *p;
#endif
}
__device__ __forceinline__ uint4 v_ldcv_u4(const uint4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    uint4 r;
    asm volatile("ld.global.cv.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
    return r;
#else
    return *p;
#endif
}
__device__ __forceinline__ uint16_t v_f32_to_bf16(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x0040u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
__device__ __forceinline__ float v_bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t) b << 16);
}
__device__ __forceinline__ uint4 v_f4x2_to_bf16_u4(float4 a, float4 b) {
    uint4 o;
    o.x = (uint32_t) v_f32_to_bf16(a.x) | ((uint32_t) v_f32_to_bf16(a.y) << 16);
    o.y = (uint32_t) v_f32_to_bf16(a.z) | ((uint32_t) v_f32_to_bf16(a.w) << 16);
    o.z = (uint32_t) v_f32_to_bf16(b.x) | ((uint32_t) v_f32_to_bf16(b.y) << 16);
    o.w = (uint32_t) v_f32_to_bf16(b.z) | ((uint32_t) v_f32_to_bf16(b.w) << 16);
    return o;
}
__device__ __forceinline__ void v_bf16_u4_to_f4x2(uint4 v, float4& a, float4& b) {
    a.x = v_bf16_to_f32((uint16_t) (v.x & 0xffffu));
    a.y = v_bf16_to_f32((uint16_t) (v.x >> 16));
    a.z = v_bf16_to_f32((uint16_t) (v.y & 0xffffu));
    a.w = v_bf16_to_f32((uint16_t) (v.y >> 16));
    b.x = v_bf16_to_f32((uint16_t) (v.z & 0xffffu));
    b.y = v_bf16_to_f32((uint16_t) (v.z >> 16));
    b.z = v_bf16_to_f32((uint16_t) (v.w & 0xffffu));
    b.w = v_bf16_to_f32((uint16_t) (v.w >> 16));
}

// 1-block decode P2P all-reduce (16 KB for E=4096): device-side seq counter (CUDA-graph-capturable),
// 4-slot ring, coalesced float4 posted PCIe writes, L1-bypass __ldcv reads, deterministic 0..n-1 sum order.
__global__ void __launch_bounds__(256) v100_tp_ar_f32_kernel(TpArDesc d, float* __restrict__ buf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    const int tid = threadIdx.x;
    const int rank = d.rank, n = d.n, n4 = d.n_elem >> 2, stride4 = d.stride >> 2;
    __shared__ unsigned s_seq;
    if (tid == 0) {
        const unsigned seq = *d.d_seq + 1u;
        *d.d_seq = seq;
        s_seq = seq;
    }
    __syncthreads();
    const unsigned seq = s_seq;
    const int slot = (int) (seq & 3u);
    float4* buf4 = reinterpret_cast<float4*>(buf);

    // Fast path for E <= 4096 (n4 <= 1024): keep local values in 4 float4 registers (0 self re-reads).
    float4 loc[4];
    const bool fast4 = n4 <= 1024;
    if (fast4) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int idx = tid + k * 256;
            if (idx < n4) {
                const float4 v = buf4[idx];
                loc[k] = v;
                for (int p = 0; p < n; ++p)
                    if (p != rank)
                        reinterpret_cast<float4*>(d.peer_recv[p])[(size_t) (slot * n + rank) * stride4 + idx] = v;
            }
        }
    } else {
        for (int idx = tid; idx < n4; idx += 256) {
            const float4 v = buf4[idx];
            for (int p = 0; p < n; ++p)
                if (p != rank)
                    reinterpret_cast<float4*>(d.peer_recv[p])[(size_t) (slot * n + rank) * stride4 + idx] = v;
        }
    }
    __syncthreads();
    if (tid < n && tid != rank) {
        v_st_rel_sys_u32(d.peer_flag[tid] + (size_t) (slot * n + rank) * 16, seq);
    }
    __syncwarp();
    if (tid < n && tid != rank) {
        const unsigned* fl = d.peer_flag[rank] + (size_t) (slot * n + tid) * 16;
        const long long t0 = clock64();
        while ((int) (v_ld_acq_sys_u32(fl) - seq) < 0)
            if (clock64() - t0 > (1ll << 33)) break;
    }
    __syncthreads();

    const float4* my_recv = reinterpret_cast<const float4*>(d.peer_recv[rank]);
    if (fast4) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int idx = tid + k * 256;
            if (idx < n4) {
                float4 acc = (rank == 0) ? loc[k] : v_ldcv_f4(my_recv + (size_t) (slot * n + 0) * stride4 + idx);
                for (int p = 1; p < n; ++p) {
                    const float4 q = (rank == p) ? loc[k] : v_ldcv_f4(my_recv + (size_t) (slot * n + p) * stride4 + idx);
                    acc.x += q.x; acc.y += q.y; acc.z += q.z; acc.w += q.w;
                }
                buf4[idx] = acc;
            }
        }
    } else {
        for (int idx = tid; idx < n4; idx += 256) {
            const float4 self = buf4[idx];
            float4 acc = (rank == 0) ? self : v_ldcv_f4(my_recv + (size_t) (slot * n + 0) * stride4 + idx);
            for (int p = 1; p < n; ++p) {
                const float4 q = (rank == p) ? self : v_ldcv_f4(my_recv + (size_t) (slot * n + p) * stride4 + idx);
                acc.x += q.x; acc.y += q.y; acc.z += q.z; acc.w += q.w;
            }
            buf4[idx] = acc;
        }
    }
#endif
}

// 1-warp P2P barrier for multi-block prefill reduce-scatter / all-gather (advances *d_seq by 1).
__global__ void __launch_bounds__(32) v100_tp_barrier_kernel(TpArRowsDesc d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    const int tid = threadIdx.x;
    const int rank = d.rank, n = d.n;
    __threadfence_system();
    __syncwarp();
    unsigned seq = 0;
    if (tid == 0) {
        seq = *d.d_seq + 1u;
        *d.d_seq = seq;
    }
    seq = __shfl_sync(0xffffffffu, seq, 0);
    const int fslot = (int) (seq & 3u);
    if (tid < n && tid != rank) {
        v_st_rel_sys_u32(d.peer_flag[tid] + (size_t) (fslot * n + rank) * 16, seq);
    }
    __syncwarp();
    if (tid < n && tid != rank) {
        const unsigned* fl = d.peer_flag[rank] + (size_t) (fslot * n + tid) * 16;
        const long long t0 = clock64();
        while ((int) (v_ld_acq_sys_u32(fl) - seq) < 0)
            if (clock64() - t0 > (1ll << 33)) break;
    }
    __syncwarp();
#endif
}

// Prefill P2P AR Phase 0 (BF16): locally pack F32 buf [T, E] -> BF16 local_src [T, E] at full HBM2 speed.
__global__ void __launch_bounds__(256) v100_tp_pack_bf16_kernel(const float4* __restrict__ src, uint4* __restrict__ dst,
                                                                size_t n8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    const size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t i = tid; i < n8; i += stride) dst[i] = v_f4x2_to_bf16_u4(src[2 * i], src[2 * i + 1]);
#endif
}

// Prefill P2P AR Phase 2: reduce owned slice locally from HBM2 in strict 0..n-1 order, write identical value to buf and local peer_ag[rank][slot][rank].
template <bool USE_BF16>
__global__ void __launch_bounds__(256) v100_tp_rs_reduce_local_kernel(TpArRowsDesc d, float* __restrict__ buf, int T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    const int rank = d.rank, n = d.n, E = d.E, slot = d.slot;
    const size_t slice_elems = (size_t) d.slice_cap * (size_t) E;
    const int r0 = (T * rank) / n, r1 = (T * (rank + 1)) / n;
    const size_t ne = (size_t) (r1 - r0) * (size_t) E;
    const size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    float4* own4 = reinterpret_cast<float4*>(buf + (size_t) r0 * E);
    if constexpr (USE_BF16) {
        const uint16_t* rs_base = reinterpret_cast<const uint16_t*>(d.peer_rs[rank]);
        const uint4* self8 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(d.local_src) + (size_t) r0 * E);
        uint4* ag_self8 = reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(d.peer_ag[rank]) +
                                                   (size_t) (slot * n + rank) * slice_elems);
        const size_t n8 = ne >> 3;
        for (size_t i = tid; i < n8; i += stride) {
            float4 a0, b0;
            if (rank == 0) {
                v_bf16_u4_to_f4x2(self8[i], a0, b0);
            } else {
                const uint4* rp = reinterpret_cast<const uint4*>(rs_base + (size_t) (slot * n + 0) * slice_elems);
                v_bf16_u4_to_f4x2(v_ldcv_u4(rp + i), a0, b0);
            }
            for (int p = 1; p < n; ++p) {
                float4 ap, bp;
                if (rank == p) {
                    v_bf16_u4_to_f4x2(self8[i], ap, bp);
                } else {
                    const uint4* rp = reinterpret_cast<const uint4*>(rs_base + (size_t) (slot * n + p) * slice_elems);
                    v_bf16_u4_to_f4x2(v_ldcv_u4(rp + i), ap, bp);
                }
                a0.x += ap.x; a0.y += ap.y; a0.z += ap.z; a0.w += ap.w;
                b0.x += bp.x; b0.y += bp.y; b0.z += bp.z; b0.w += bp.w;
            }
            const uint4 packed = v_f4x2_to_bf16_u4(a0, b0);
            float4 ao, bo;
            v_bf16_u4_to_f4x2(packed, ao, bo);
            own4[2 * i] = ao;
            own4[2 * i + 1] = bo;
            ag_self8[i] = packed;
        }
    } else {
        const float* rs_base = reinterpret_cast<const float*>(d.peer_rs[rank]);
        float4* ag_self4 = reinterpret_cast<float4*>(reinterpret_cast<float*>(d.peer_ag[rank]) +
                                                     (size_t) (slot * n + rank) * slice_elems);
        const size_t n4 = ne >> 2;
        for (size_t i = tid; i < n4; i += stride) {
            float4 acc = (rank == 0) ? own4[i]
                                     : v_ldcv_f4(reinterpret_cast<const float4*>(rs_base + (size_t) (slot * n + 0) * slice_elems) + i);
            for (int p = 1; p < n; ++p) {
                const float4 q = (rank == p) ? own4[i]
                                             : v_ldcv_f4(reinterpret_cast<const float4*>(rs_base + (size_t) (slot * n + p) * slice_elems) + i);
                acc.x += q.x; acc.y += q.y; acc.z += q.z; acc.w += q.w;
            }
            own4[i] = acc;
            ag_self4[i] = acc;
        }
    }
#endif
}

// Prefill P2P AR Phase 4: unpack peers' reduced slices from local peer_ag[rank][slot][p] into buf.
template <bool USE_BF16>
__global__ void __launch_bounds__(256) v100_tp_ag_pull_kernel(TpArRowsDesc d, float* __restrict__ buf, int T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    const int rank = d.rank, n = d.n, E = d.E, slot = d.slot;
    const size_t slice_elems = (size_t) d.slice_cap * (size_t) E;
    const size_t tid = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (int p = 0; p < n; ++p) {
        if (p == rank) continue;
        const int r0 = (T * p) / n, r1 = (T * (p + 1)) / n;
        const size_t ne = (size_t) (r1 - r0) * (size_t) E;
        float4* dst4 = reinterpret_cast<float4*>(buf + (size_t) r0 * E);
        if constexpr (USE_BF16) {
            const uint4* src8 = reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(d.peer_ag[rank]) +
                                                               (size_t) (slot * n + p) * slice_elems);
            const size_t n8 = ne >> 3;
            for (size_t i = tid; i < n8; i += stride) {
                float4 a, b;
                v_bf16_u4_to_f4x2(v_ldcv_u4(src8 + i), a, b);
                dst4[2 * i] = a;
                dst4[2 * i + 1] = b;
            }
        } else {
            const float4* src4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(d.peer_ag[rank]) +
                                                                 (size_t) (slot * n + p) * slice_elems);
            const size_t n4 = ne >> 2;
            for (size_t i = tid; i < n4; i += stride) dst4[i] = v_ldcv_f4(src4 + i);
        }
    }
#endif
}

static void v100_preload_decode_kernels() {
#if !defined(MAYA_USE_HIP)
    // Eagerly load every sm_70 decode kernel on the current device so CUDA 12.x lazy module loading never
    // triggers cudaErrorStreamCaptureUnsupported inside KDA/DSA CUDA graph capture.
    auto preload = [](const void* fn) {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, fn) != cudaSuccess) (void) cudaGetLastError();
    };
    preload((const void*) v100_mv_q6_kernel<2>);
    preload((const void*) v100_mv_q6_kernel<4>);
    preload((const void*) v100_mvc_q6_kernel<2, 2>);
    preload((const void*) v100_mvc_q6_kernel<3, 2>);
    preload((const void*) v100_mvc_q6_kernel<4, 2>);
    preload((const void*) v100_mvc_q6_kernel<5, 2>);
    preload((const void*) v100_mvc_q6_kernel<6, 2>);
    preload((const void*) v100_mvc_q6_kernel<7, 2>);
    preload((const void*) v100_mvc_q6_kernel<8, 2>);
    preload((const void*) v100_kda_prep_kernel);
    preload((const void*) v100_tp_ar_f32_kernel);
    preload((const void*) v100_tp_barrier_kernel);
    preload((const void*) v100_tp_pack_bf16_kernel);
    preload((const void*) v100_tp_rs_reduce_local_kernel<true>);
    preload((const void*) v100_tp_ag_pull_kernel<true>);
    preload((const void*) v100_tp_rs_reduce_local_kernel<false>);
    preload((const void*) v100_tp_ag_pull_kernel<false>);
    (void) cudaFuncSetAttribute((const void*) v100_mv_q6_kernel<2>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                cudaSharedmemCarveoutMaxL1);
    (void) cudaFuncSetAttribute((const void*) v100_mv_q6_kernel<4>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                cudaSharedmemCarveoutMaxL1);
    (void) cudaGetLastError();
#endif
}

}  // namespace

bool mv_q6_k(const glmf::MvJob* jobs, int n, const int* skip, void* stream) {
    if (!v100_decode_enabled(1u) || n <= 0 || n > glmf::kMaxMvJobs) return false;
    int dev = 0;
    cudaStream_t s = (cudaStream_t) stream;
    if (cudaGetDevice(&dev) != cudaSuccess || !is_sm70_ready(dev, s)) return false;
    int total_rows = 0;
    for (int i = 0; i < n; ++i) {
        if (jobs[i].type != 14 || jobs[i].ncol != 1 || jobs[i].n_in <= 0 || (jobs[i].n_in % 256) != 0) return false;
        total_rows += jobs[i].n_out;
    }
    if (total_rows < 256) return false;
    // NW=2 (64 thr) maximizes HBM2 BW on large projections (kda_proj, lm_head, shexp_gu); NW=4 (128 thr) avoids
    // wave-tail on 4096-row wide-K projections (kda_out, dsa_out).
    const bool use_nw4 = total_rows <= 4096 && jobs[0].n_in >= 8192;
    const int per = use_nw4 ? 4 : 2;
    V100MvBatch b{};
    b.skip = skip;
    b.n = n;
    int acc = 0;
    for (int i = 0; i < n; ++i) {
        b.j[i] = jobs[i];
        acc += (jobs[i].n_out + per - 1) / per;
        b.blk_end[i] = acc;
    }
    if (use_nw4) v100_mv_q6_kernel<4><<<acc, 128, 0, s>>>(b);
    else v100_mv_q6_kernel<2><<<acc, 64, 0, s>>>(b);
    return cudaGetLastError() == cudaSuccess;
}

bool mvc_q6_k(const glmf::MvJob* jobs, int n, int nc, const int* skip, void* stream) {
    if (!v100_decode_enabled(2u) || n <= 0 || n > glmf::kMaxMvJobs || nc < 2 || nc > 8) return false;
    int dev = 0;
    cudaStream_t s = (cudaStream_t) stream;
    if (cudaGetDevice(&dev) != cudaSuccess || !is_sm70_ready(dev, s)) return false;
    int max_in = 0;
    for (int i = 0; i < n; ++i) {
        if (jobs[i].type != 14 || jobs[i].ncol != nc || jobs[i].n_in <= 0 || (jobs[i].n_in % 256) != 0) return false;
        max_in = std::max(max_in, jobs[i].n_in);
    }
    const size_t xs_bytes = (size_t) nc * (size_t) (max_in / 32) * sizeof(block_q8_1);
    if (xs_bytes > 48 * 1024) return false;
    V100MvBatch b{};
    b.skip = skip;
    b.n = n;
    int acc = 0;
    for (int i = 0; i < n; ++i) {
        b.j[i] = jobs[i];
        acc += (jobs[i].n_out + 15) / 16;
        b.blk_end[i] = acc;
    }
    switch (nc) {
        case 2: v100_mvc_q6_kernel<2, 2><<<acc, 256, xs_bytes, s>>>(b); break;
        case 3: v100_mvc_q6_kernel<3, 2><<<acc, 256, xs_bytes, s>>>(b); break;
        case 4: v100_mvc_q6_kernel<4, 2><<<acc, 256, xs_bytes, s>>>(b); break;
        case 5: v100_mvc_q6_kernel<5, 2><<<acc, 256, xs_bytes, s>>>(b); break;
        case 6: v100_mvc_q6_kernel<6, 2><<<acc, 256, xs_bytes, s>>>(b); break;
        case 7: v100_mvc_q6_kernel<7, 2><<<acc, 256, xs_bytes, s>>>(b); break;
        case 8: v100_mvc_q6_kernel<8, 2><<<acc, 256, xs_bytes, s>>>(b); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool kda_prep(const glmf::KdaPrepArgs& a, void* stream) {
    if (!v100_decode_enabled(32u) || a.head_dim != 128 || a.n_head <= 0) return false;
    int dev = 0;
    cudaStream_t s = (cudaStream_t) stream;
    if (cudaGetDevice(&dev) != cudaSuccess || !is_sm70_ready(dev, s)) return false;
    v100_kda_prep_kernel<<<dim3((unsigned) a.n_head, 11), 128, 0, s>>>(a);
    return cudaGetLastError() == cudaSuccess;
}

bool tp_ar_f32(const TpArDesc& d, float* buf, void* stream) {
    if (d.n < 2 || d.n > 8 || d.n_elem <= 0 || (d.n_elem & 3) != 0 || d.d_seq == nullptr || buf == nullptr) return false;
    int dev = 0;
    cudaStream_t s = (cudaStream_t) stream;
    if (cudaGetDevice(&dev) != cudaSuccess || !is_sm70_ready(dev, s)) return false;
    v100_tp_ar_f32_kernel<<<1, 256, 0, s>>>(d, buf);
    return cudaGetLastError() == cudaSuccess;
}

bool tp_ar_rows(const TpArRowsDesc& d, float* buf, int T, void* stream) {
    if (T <= 0) return true;
    if (d.n < 2 || d.n > 8 || d.E <= 0 || (d.E & 7) != 0 || d.d_seq == nullptr || buf == nullptr) return false;
    if (!d.use_f32 && d.local_src == nullptr) return false;
    const int max_slice = (T + d.n - 1) / d.n;
    if (max_slice > d.slice_cap) return false;
    int dev = 0;
    cudaStream_t s = (cudaStream_t) stream;
    if (cudaGetDevice(&dev) != cudaSuccess || !is_sm70_ready(dev, s)) return false;
    const size_t elem_b = d.use_f32 ? sizeof(float) : sizeof(uint16_t);
    const size_t slice_elems = (size_t) d.slice_cap * (size_t) d.E;
    const unsigned nb = 128;
    // Phase 0: pack to contiguous BF16 locally at HBM2 bandwidth (720 GB/s).
    const char* my_src = reinterpret_cast<const char*>(d.use_f32 ? (const void*) buf : d.local_src);
    if (!d.use_f32) {
        v100_tp_pack_bf16_kernel<<<nb, 256, 0, s>>>(reinterpret_cast<const float4*>(buf),
                                                    reinterpret_cast<uint4*>(d.local_src),
                                                    ((size_t) T * (size_t) d.E) >> 3);
    }
    // Phase 1: Ring-ordered DMA Reduce-Scatter (full-duplex ~9-10 GB/s per GPU across PCIe/UPI).
    for (int step = 1; step < d.n; ++step) {
        const int p = (d.rank + step) % d.n;
        const int r0 = (T * p) / d.n, r1 = (T * (p + 1)) / d.n;
        const size_t bytes = (size_t) (r1 - r0) * (size_t) d.E * elem_b;
        if (bytes == 0) continue;
        char* dst = reinterpret_cast<char*>(d.peer_rs[p]) + (size_t) (d.slot * d.n + d.rank) * slice_elems * elem_b;
        const char* src = my_src + (size_t) r0 * (size_t) d.E * elem_b;
        cudaMemcpyPeerAsync(dst, d.peer_dev[p], src, d.peer_dev[d.rank], bytes, s);
    }
    v100_tp_barrier_kernel<<<1, 32, 0, s>>>(d);
    // Phase 2: Local HBM2 reduction of owned slice in deterministic 0..n-1 order.
    if (d.use_f32) v100_tp_rs_reduce_local_kernel<false><<<nb, 256, 0, s>>>(d, buf, T);
    else v100_tp_rs_reduce_local_kernel<true><<<nb, 256, 0, s>>>(d, buf, T);
    // Phase 3: Ring-ordered DMA All-Gather of reduced owned slice.
    {
        const int r0 = (T * d.rank) / d.n, r1 = (T * (d.rank + 1)) / d.n;
        const size_t bytes = (size_t) (r1 - r0) * (size_t) d.E * elem_b;
        if (bytes > 0) {
            const char* src = reinterpret_cast<const char*>(d.peer_ag[d.rank]) +
                              (size_t) (d.slot * d.n + d.rank) * slice_elems * elem_b;
            for (int step = 1; step < d.n; ++step) {
                const int p = (d.rank + step) % d.n;
                char* dst = reinterpret_cast<char*>(d.peer_ag[p]) +
                            (size_t) (d.slot * d.n + d.rank) * slice_elems * elem_b;
                cudaMemcpyPeerAsync(dst, d.peer_dev[p], src, d.peer_dev[d.rank], bytes, s);
            }
        }
    }
    v100_tp_barrier_kernel<<<1, 32, 0, s>>>(d);
    // Phase 4: Local HBM2 unpack of peers' reduced slices into buf.
    if (d.use_f32) v100_tp_ag_pull_kernel<false><<<nb, 256, 0, s>>>(d, buf, T);
    else v100_tp_ag_pull_kernel<true><<<nb, 256, 0, s>>>(d, buf, T);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace maya::kernels::glm_v100
