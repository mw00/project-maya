// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// gpu/q4k_f32_p4.h - Pascal (sm_61..69) FP32 tiled SGEMM for T_I8G128 (precision-critical router/head prefill with
// exact FP32 activations, replacing 8-token strip GEMV fallback).
//
// Compiles as a no-op stub outside CUDA sm_61..69.

#pragma once

#include "../q4_gguf.h"
#include "q4_gpu.h"
#include "q4a_mm.h"
#include "q4k_gemv.h"

#include <cstddef>
#include <cstdint>

constexpr int q4k_f32_p4_nt = 256;

Q4_HD size_t q4k_i8g128_f32x_p4_lds() {
    // s_W[16][65] float + s_X[16][65] float = 8320 B (allows 4-5 blocks/SM on Tesla P4 48 KiB SMEM)
    return 2u * 16u * 65u * sizeof(float);
}

// Pascal FP32 tiled SGEMM for T_I8G128 with exact FP32 activations X (no activation quantization).
// Tile: BM=64 (rows of W), BN=64 (tokens of X), BK=16, NT=256 (16x16 thread grid, each thread computes 4x4 output).
// Grid: (ceil(n_out / 64), ceil(T / 64), 1), NT = 256.
template <int NT>
Q4_DEV void q4k_i8g128_f32x_p4_gemm(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    static_assert(NT == 256, "q4k_i8g128_f32x_p4_gemm: requires NT == 256");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && __CUDA_ARCH__ < 700
    const int32_t   N      = a.w.n_out;
    const int32_t   K      = a.w.n_in;
    const int32_t   T      = a.T;
    const uint64_t  w_rb   = a.w.row_bytes;
    const uint8_t * w_base = q4d_expert(a.w, 0);
    if (w_base == nullptr || a.x == nullptr || N <= 0 || K <= 0 || T <= 0 || (K & 127) != 0) {
        return;
    }

    const int32_t m0 = it.bx() << 6;  // 64 output rows
    const int32_t n0 = it.by() << 6;  // 64 tokens
    if (m0 >= N || n0 >= T) {
        return;
    }
    const int32_t row_n = (N - m0) < 64 ? (N - m0) : 64;
    const int32_t col_n = (T - n0) < 64 ? (T - n0) : 64;

    const int32_t tid = it.tid();
    const int32_t ty  = tid >> 4;   // 0..15 -> 4 rows of W (ty*4 + 0..3)
    const int32_t tx  = tid & 15;   // 0..15 -> 4 tokens of X (tx*4 + 0..3)

    float * const s_W = q4_lds_take<float>(lds, 16u * 65u);
    float * const s_X = q4_lds_take<float>(lds, 16u * 65u);

    const int32_t   ld_r  = tid >> 2;         // 0..63
    const int32_t   ld_k0 = (tid & 3) << 2;   // 0, 4, 8, 12
    const bool      w_ok  = ld_r < row_n;
    const bool      x_ok  = ld_r < col_n;
    const uint8_t * w_row = w_ok ? (w_base + (uint64_t) (m0 + ld_r) * w_rb) : nullptr;
    const float *   w_sc  = w_ok ? reinterpret_cast<const float *>(w_row + K) : nullptr;
    const float *   x_row = x_ok ? (a.x + (int64_t) (n0 + ld_r) * a.ldx) : nullptr;
    const bool      xa16  = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);

    float acc[4][4];
    Q4_UNROLL for (int i = 0; i < 4; ++i) {
        Q4_UNROLL for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    for (int32_t k0 = 0; k0 < K; k0 += 16) {
        if (w_ok) {
            const float    sw = w_sc[k0 >> 7];
            const uint32_t w4 = *reinterpret_cast<const uint32_t *>(w_row + k0 + ld_k0);
            s_W[(ld_k0 + 0) * 65 + ld_r] = (float) (int32_t) (int8_t) (w4 & 0xffu) * sw;
            s_W[(ld_k0 + 1) * 65 + ld_r] = (float) (int32_t) (int8_t) ((w4 >> 8) & 0xffu) * sw;
            s_W[(ld_k0 + 2) * 65 + ld_r] = (float) (int32_t) (int8_t) ((w4 >> 16) & 0xffu) * sw;
            s_W[(ld_k0 + 3) * 65 + ld_r] = (float) (int32_t) (int8_t) (w4 >> 24) * sw;
        } else {
            s_W[(ld_k0 + 0) * 65 + ld_r] = 0.0f;
            s_W[(ld_k0 + 1) * 65 + ld_r] = 0.0f;
            s_W[(ld_k0 + 2) * 65 + ld_r] = 0.0f;
            s_W[(ld_k0 + 3) * 65 + ld_r] = 0.0f;
        }

        if (x_ok) {
            if (xa16) {
                const float4 xv = *reinterpret_cast<const float4 *>(x_row + k0 + ld_k0);
                s_X[(ld_k0 + 0) * 65 + ld_r] = xv.x;
                s_X[(ld_k0 + 1) * 65 + ld_r] = xv.y;
                s_X[(ld_k0 + 2) * 65 + ld_r] = xv.z;
                s_X[(ld_k0 + 3) * 65 + ld_r] = xv.w;
            } else {
                s_X[(ld_k0 + 0) * 65 + ld_r] = x_row[k0 + ld_k0 + 0];
                s_X[(ld_k0 + 1) * 65 + ld_r] = x_row[k0 + ld_k0 + 1];
                s_X[(ld_k0 + 2) * 65 + ld_r] = x_row[k0 + ld_k0 + 2];
                s_X[(ld_k0 + 3) * 65 + ld_r] = x_row[k0 + ld_k0 + 3];
            }
        } else {
            s_X[(ld_k0 + 0) * 65 + ld_r] = 0.0f;
            s_X[(ld_k0 + 1) * 65 + ld_r] = 0.0f;
            s_X[(ld_k0 + 2) * 65 + ld_r] = 0.0f;
            s_X[(ld_k0 + 3) * 65 + ld_r] = 0.0f;
        }
        q4_sync(it);

        const int32_t r0 = ty << 2;
        const int32_t t0 = tx << 2;
        Q4_UNROLL for (int32_t kk = 0; kk < 16; ++kk) {
            const float * wp = s_W + kk * 65 + r0;
            const float * xp = s_X + kk * 65 + t0;
            const float   wa[4] = {wp[0], wp[1], wp[2], wp[3]};
            const float   xa[4] = {xp[0], xp[1], xp[2], xp[3]};
            Q4_UNROLL for (int i = 0; i < 4; ++i) {
                Q4_UNROLL for (int j = 0; j < 4; ++j) {
                    acc[i][j] = q4_fma(wa[i], xa[j], acc[i][j]);
                }
            }
        }
        q4_sync(it);
    }

    const int32_t r0 = ty << 2;
    const int32_t t0 = tx << 2;
    Q4_UNROLL for (int i = 0; i < 4; ++i) {
        const int32_t r = m0 + r0 + i;
        if (r < N) {
            Q4_UNROLL for (int j = 0; j < 4; ++j) {
                const int32_t t = n0 + t0 + j;
                if (t < T) {
                    q4k_mm_store<q4::T_I8G128>(a, r, t, acc[i][j]);
                }
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}
