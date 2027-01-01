// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// gpu/q4k_nc_q8_p4.h - Pascal (sm_61..69) tiled dp4a prompt GEMM for Q8_0 dense matrices (MAYA_NC_P4_Q8_PREFILL).
//
// A block computes 16 * RM rows x 16 * PN tokens; each thread keeps an RM x PN tile in registers (rows tx + 16 i, tokens
// ty * PN + j). The dot product goes in 64-value slices, staged in shared memory as 80-byte rows (no bank conflicts) and
// double-buffered through registers: one barrier a slice. Every 32 values are 8 dp4a and one multiply-add with the
// weight scale times the activation scale.
//
// The activations are int8 codes (q4k_quantf, P = 1), so the result is not the canonical FP32 GEMM's. The weights are
// the GGUF's 34-byte blocks (an FP16 scale, then 32 codes), which start at any even address: the codes are read as
// aligned 32-bit words and shifted into place. Compiled only in gpu/q4g_p4.cu.

#pragma once

#include "q4_gpu.h"
#include "q4a_mm.h"
#include "q4k_gemvf.h"

#include <cstdint>

constexpr int q4k_nc_q8_p4_nt = 256;

template <int RM, int PN>
__device__ __forceinline__ void q4k_nc_q8_p4_gemm(const q4a_mm & a) {
    constexpr int BM = 16 * RM, BN = 16 * PN, SW = 64 / 4 + 4;
    constexpr int WL = (BM * 4 + 255) / 256, XL = (BN * 4 + 255) / 256;
    __shared__ __align__(16) int32_t s_w[2][BM * SW];
    __shared__ __align__(16) int32_t s_x[2][BN * SW];
    __shared__ float s_wd[2][BM * 2], s_xd[2][BN * 2];
    const int       tid = (int) threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int       row0 = (int) blockIdx.x * BM, t0 = (int) blockIdx.y * BN;
    const int       n_out = a.w.n_out, nb = a.w.n_in >> 5, nst = a.w.n_in >> 6, T = a.T;
    const uint8_t * w  = a.w.data;
    const uint64_t  rb = a.w.row_bytes;
    int4            rw[WL], rx[XL];
    float           rwd = 0.0f, rxd = 0.0f;

    auto fetch = [&](int st) {
#pragma unroll
        for (int n = 0; n < WL; ++n) {  // quarter e & 3 of the slice: 16 codes of block 2 st + (e & 3) / 2
            const int e = tid + 256 * n, row = row0 + (e >> 2), q = e & 3;
            rw[n] = make_int4(0, 0, 0, 0);
            if (e < BM * 4 && row < n_out) {
                const uint8_t *  p  = w + (uint64_t) row * rb + (uint64_t) (2 * st + (q >> 1)) * 34u + 2u + 16u * (q & 1);
                const uint32_t   sh = ((uint32_t) (uintptr_t) p & 2u) * 8u;
                const uint32_t * v  = reinterpret_cast<const uint32_t *>((uintptr_t) p & ~(uintptr_t) 3u);
                const uint32_t   v0 = __ldg(v), v1 = __ldg(v + 1), v2 = __ldg(v + 2), v3 = __ldg(v + 3);
                const uint32_t   v4 = sh != 0u ? __ldg(v + 4) : 0u;  // (aligned: v[4] may be past the matrix)
                rw[n] = make_int4((int) __funnelshift_r(v0, v1, sh), (int) __funnelshift_r(v1, v2, sh),
                                  (int) __funnelshift_r(v2, v3, sh), (int) __funnelshift_r(v3, v4, sh));
            }
        }
#pragma unroll
        for (int n = 0; n < XL; ++n) {
            const int e = tid + 256 * n, t = t0 + (e >> 2);
            rx[n] = (e < BN * 4 && t < T)
                        ? __ldg(reinterpret_cast<const int4 *>(a.x + (size_t) t * (size_t) a.ldx) + st * 4 + (e & 3))
                        : make_int4(0, 0, 0, 0);
        }
        if (tid < BM * 2) {
            const int row = row0 + (tid >> 1);
            rwd = row < n_out ? q4_f16_to_f32(__ldg(reinterpret_cast<const uint16_t *>(
                                    w + (uint64_t) row * rb + (uint64_t) (2 * st + (tid & 1)) * 34u)))
                              : 0.0f;
        }
        if (tid < BN * 2) {
            const int t = t0 + (tid >> 1);
            rxd = t < T ? __ldg(a.x + (size_t) t * (size_t) a.ldx + 8 * nb + 2 * st + (tid & 1)) : 0.0f;
        }
    };
    auto store = [&](int buf) {
#pragma unroll
        for (int n = 0; n < WL; ++n) {
            const int e = tid + 256 * n;
            if (e < BM * 4) {
                *reinterpret_cast<int4 *>(&s_w[buf][(e >> 2) * SW + (e & 3) * 4]) = rw[n];
            }
        }
#pragma unroll
        for (int n = 0; n < XL; ++n) {
            const int e = tid + 256 * n;
            if (e < BN * 4) {
                *reinterpret_cast<int4 *>(&s_x[buf][(e >> 2) * SW + (e & 3) * 4]) = rx[n];
            }
        }
        if (tid < BM * 2) {
            s_wd[buf][tid] = rwd;
        }
        if (tid < BN * 2) {
            s_xd[buf][tid] = rxd;
        }
    };

    float acc[RM][PN];
#pragma unroll
    for (int i = 0; i < RM; ++i) {
#pragma unroll
        for (int j = 0; j < PN; ++j) {
            acc[i][j] = 0.0f;
        }
    }
    fetch(0);
    store(0);
    __syncthreads();
    for (int st = 0; st < nst; ++st) {
        const int buf = st & 1;
        if (st + 1 < nst) {
            fetch(st + 1);
        }
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            int32_t dot[RM][PN];
#pragma unroll
            for (int i = 0; i < RM; ++i) {
#pragma unroll
                for (int j = 0; j < PN; ++j) {
                    dot[i][j] = 0;
                }
            }
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                int4 wv[RM], xv[PN];
#pragma unroll
                for (int i = 0; i < RM; ++i) {
                    wv[i] = *reinterpret_cast<const int4 *>(&s_w[buf][(tx + 16 * i) * SW + b * 8 + g * 4]);
                }
#pragma unroll
                for (int j = 0; j < PN; ++j) {
                    xv[j] = *reinterpret_cast<const int4 *>(&s_x[buf][(ty * PN + j) * SW + b * 8 + g * 4]);
                }
#pragma unroll
                for (int i = 0; i < RM; ++i) {
#pragma unroll
                    for (int j = 0; j < PN; ++j) {
                        int32_t d = dot[i][j];
                        d         = __dp4a(wv[i].x, xv[j].x, d);
                        d         = __dp4a(wv[i].y, xv[j].y, d);
                        d         = __dp4a(wv[i].z, xv[j].z, d);
                        d         = __dp4a(wv[i].w, xv[j].w, d);
                        dot[i][j] = d;
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < RM; ++i) {
                const float wd = s_wd[buf][(tx + 16 * i) * 2 + b];
#pragma unroll
                for (int j = 0; j < PN; ++j) {
                    acc[i][j] = q4_fma(wd * s_xd[buf][(ty * PN + j) * 2 + b], (float) dot[i][j], acc[i][j]);
                }
            }
        }
        if (st + 1 < nst) {
            store(buf ^ 1);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < PN; ++j) {
        const int t = t0 + ty * PN + j;
        if (t < T) {
#pragma unroll
            for (int i = 0; i < RM; ++i) {
                const int row = row0 + tx + 16 * i;
                if (row < n_out) {
                    a.y[(size_t) t * (size_t) a.ldy + (size_t) row] = acc[i][j];
                }
            }
        }
    }
}
