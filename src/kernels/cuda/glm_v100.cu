// src/kernels/cuda/glm_v100.cu - dedicated Volta (sm_70) kernels for GLM-5.3-Flash.
//
// Compiled with CUDA_ARCHITECTURES "70" ONLY. Non-Volta builds link glm_v100_stub.cpp.
#include "maya/kernels/glm_v100.hpp"
#include "maya/kernels/iq_kernels.hpp"
#include "glm_lat8.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>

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
    if (tid < 128) g_sgn_xor[tid] = sgn8_to_xor(ksigns_iq2xs[tid]);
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

__global__ void __launch_bounds__(256, 1) v100_mla_attn_64h_kernel(
        const float* __restrict__ q_abs, const uint16_t* __restrict__ lat,
        const int* __restrict__ cells_all, const int* __restrict__ n_sel_arr,
        int n_sel_max, int n_head, float scale, float* __restrict__ ctx, bool q8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    constexpr int KV = 512, LDS = KV + 8, LDP = 24;
    extern __shared__ __align__(16) unsigned char sm_raw[];
    __half* sq = reinterpret_cast<__half*>(sm_raw);               // [64][520] = 66,560 B
    __half* sl = sq + 64 * LDS;                                   // [16][520] = 16,640 B (total 83,200 B)
    __shared__ __align__(16) __half ph[64][LDP];                  // 3,072 B
    __shared__ __align__(16) float scores[8][16][16];             // 8,192 B
    __shared__ float qi[64], sm[64], denom[64], rescale[64];
    __shared__ int cells[16];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int t = blockIdx.x, ns = n_sel_arr[t];
    const int* cl = cells_all + (size_t) t * n_sel_max;

    for (int h = warp; h < 64; h += 8) {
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
    }
    if (tid < 64) { sm[tid] = -INFINITY; denom[tid] = 0.0f; }
    __syncthreads();

    const int hg = warp >> 1, dh = warp & 1;
    const int r0_lane = (lane & 1) | ((lane & 16) >> 2) | ((lane & 4) << 1);
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[16];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) wmma::fill_fragment(acc[nt], 0.0f);

    for (int s0 = 0; s0 < ns; s0 += 16) {
        if (tid < 16) cells[tid] = s0 + tid < ns ? cl[s0 + tid] : -1;
        __syncthreads();
        for (int i = tid; i < 16 * (KV / 8); i += 256) {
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
        for (int g = 0; g < 4; ++g) {
            const int sr = g * 16 + sr_loc;
            float v = (scores[g * 2 + 0][sr_loc][sc] + scores[g * 2 + 1][sr_loc][sc]) * qi[sr];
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
constexpr int kMaxTileBuf = 8192;

struct V100DevTileBuf {
    int2* d_tiles = nullptr;
    int cap = 0;
};

V100DevTileBuf& v100_tile_buf(int dev) {
    static V100DevTileBuf bufs[64];
    return bufs[dev & 63];
}

unsigned v100_caps(int dev) {
    static thread_local unsigned per_dev[64];
    if (dev < 0 || dev >= 64) return 0;
    if (!(per_dev[dev] & 1u)) {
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
            if (cudaFuncSetAttribute((const void*) v100_mla_attn_64h_kernel,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, (int) kMla64Smem) == cudaSuccess) {
#if !defined(MAYA_USE_HIP)
                (void) cudaFuncSetAttribute((const void*) v100_mla_attn_64h_kernel,
                                            cudaFuncAttributePreferredSharedMemoryCarveout,
                                            cudaSharedmemCarveoutMaxShared);
#endif
                caps |= 8u;
            } else {
                (void) cudaGetLastError();
            }
            if (prev_dev != dev) cudaSetDevice(prev_dev);
        }
        per_dev[dev] = caps;
    }
    return per_dev[dev];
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
    if (kv_lora != 512 || n_head != 64) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || (v100_caps(dev) & 8u) == 0) return false;
    cudaStream_t s = (cudaStream_t) stream;
    v100_mla_attn_64h_kernel<<<(unsigned) T, 256, kMla64Smem, s>>>(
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

}  // namespace maya::kernels::glm_v100
