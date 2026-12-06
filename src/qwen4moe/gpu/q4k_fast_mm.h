// Project Maya - qwen4moe
//
// gpu/q4k_fast_mm.h - fast-path BF16/F32 GEMV, BF16/F32 Tensor Core GEMM (sm_80+), and fast multi-warp RMSNorm
// (used when --repeatable is off):
//   q4k_gemv_dense_fast<NT, RPB, TYPE, TC>        vectorized 16-byte streaming loads, TPR = NT/RPB threads per row;
//   q4k_gemv_dense_multi_fast<NT, RPB, TYPE, TC>  fused multi-product launcher for BF16/F32 GEMV;
//   q4k_gemm_bf16_tc<128, TYPE>                   Ampere+ 64x64x32 double-buffered cp.async + BF16 m16n8k16 GEMM;
//   q4k_norm_fast<NT, RPB>                        vectorized multi-warp RMSNorm + optional weight/post/gate/RoPE.
#pragma once

#include "q4_gpu.h"
#include "q4a_fast.h"
#include "q4a_head.h"
#include "q4a_mm.h"
#include "q4a_norm.h"
#include "q4k_gemv.h"

#include <cstdint>

constexpr size_t q4kf_bf16_gemm_lds    = (size_t) 2 * 2 * 64 * 40 * sizeof(uint16_t);        // 20480 bytes (BM=64)
constexpr size_t q4kf_bf16_gemm32_lds  = (size_t) 2 * (32 + 64) * 40 * sizeof(uint16_t);     // 15360 bytes (BM=32)
constexpr size_t q4kf_hc_up_mix_lds    = (size_t) (64 * 264 + 2 * 64 * 40) * sizeof(uint16_t);  // 44032 bytes

// ----------------------------------------------------------------------------------------------------------------
// Fast row reduction over TPR = NT / RPB threads (TPR is a power of two >= 16, <= NT).
// Uses warp shuffle alone when TPR <= Q4_WARP (no barrier, no LDS), else warp shuffle + LDS.
// `red` has at least RPB * (NT / 16) floats when TPR > Q4_WARP (unused otherwise).

template <int NT, int RPB>
Q4_DEV float q4kf_row_sum(const q4_item & it, float v, float * red) {
    constexpr int TPR = NT / RPB;
    static_assert(NT % RPB == 0 && TPR >= 16 && (TPR & (TPR - 1)) == 0, "q4kf_row_sum: TPR");
    if constexpr (TPR <= Q4_WARP) {
        Q4_UNROLL
        for (int o = TPR / 2; o > 0; o >>= 1) {
            v = v + q4_shfl_xor(it, v, o);
        }
        return v;
    } else {
        constexpr int NW_ROW = TPR / Q4_WARP;
        const int     row    = it.tid() / TPR;
        const int     r_warp = (it.tid() % TPR) / Q4_WARP;
        v                    = q4_warp_sum_fast(it, v);
        if (q4_lane(it) == 0) {
            red[row * NW_ROW + r_warp] = v;
        }
        q4_sync(it);
        float s = 0.0f;
        Q4_UNROLL
        for (int w = 0; w < NW_ROW; ++w) {
            s = s + red[row * NW_ROW + w];
        }
        q4_sync(it);
        return s;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Fast vectorized BF16 / F32 GEMV (T = 1..8)

template <int NT, int RPB, uint32_t TYPE, int TC>
Q4_DEV void q4k_gemv_dense_at(const q4_item & it, unsigned char * lds, const q4a_mm & a, int bx) {
    static_assert(TYPE == q4::T_BF16 || TYPE == q4::T_F32, "q4k_gemv_dense_at: BF16 or F32");
    constexpr int TPR  = NT / RPB;
    const int     tid  = it.tid();
    const int     rloc = tid / TPR;
    const int     lane = tid % TPR;
    const int     r    = bx * RPB + rloc;
    const int     n    = a.w.n_in;

    const uint8_t * base = q4d_expert(a.w, 0);
    const bool      live = r < a.w.n_out && base != nullptr;

    const float * xp[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        xp[t] = a.x + (int64_t) q4k_mm_col(a, t) * a.ldx;
    }

    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }

    if (live) {
        const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
        if constexpr (TYPE == q4::T_BF16) {
            const bool aligned = ((n & 7) == 0) && (((uintptr_t) row & 15u) == 0u) &&
                                 ((a.ldx & 3) == 0) && (((uintptr_t) a.x & 15u) == 0u);
            if (aligned) {
                if constexpr (TC == 1) {
                    const float * x0p = xp[0];
                    float         s0  = 0.0f;
                    float         s1  = 0.0f;
                    int           k   = lane * 8;
                    for (; k + TPR * 8 < n; k += TPR * 16) {
                        const q4_u4 wA = q4_ldg_stream_u4(row + (uint64_t) k * 2u);
                        const q4_u4 wB = q4_ldg_stream_u4(row + (uint64_t) (k + TPR * 8) * 2u);
                        const q4_f4 xA0 = q4_ld_f4(x0p + k);
                        const q4_f4 xA1 = q4_ld_f4(x0p + k + 4);
                        const q4_f4 xB0 = q4_ld_f4(x0p + k + TPR * 8);
                        const q4_f4 xB1 = q4_ld_f4(x0p + k + TPR * 8 + 4);
                        s0 = q4_fma(q4_bf16_lo(wA.x), xA0.x, s0);
                        s0 = q4_fma(q4_bf16_hi(wA.x), xA0.y, s0);
                        s0 = q4_fma(q4_bf16_lo(wA.y), xA0.z, s0);
                        s0 = q4_fma(q4_bf16_hi(wA.y), xA0.w, s0);
                        s0 = q4_fma(q4_bf16_lo(wA.z), xA1.x, s0);
                        s0 = q4_fma(q4_bf16_hi(wA.z), xA1.y, s0);
                        s0 = q4_fma(q4_bf16_lo(wA.w), xA1.z, s0);
                        s0 = q4_fma(q4_bf16_hi(wA.w), xA1.w, s0);
                        s1 = q4_fma(q4_bf16_lo(wB.x), xB0.x, s1);
                        s1 = q4_fma(q4_bf16_hi(wB.x), xB0.y, s1);
                        s1 = q4_fma(q4_bf16_lo(wB.y), xB0.z, s1);
                        s1 = q4_fma(q4_bf16_hi(wB.y), xB0.w, s1);
                        s1 = q4_fma(q4_bf16_lo(wB.z), xB1.x, s1);
                        s1 = q4_fma(q4_bf16_hi(wB.z), xB1.y, s1);
                        s1 = q4_fma(q4_bf16_lo(wB.w), xB1.z, s1);
                        s1 = q4_fma(q4_bf16_hi(wB.w), xB1.w, s1);
                    }
                    if (k < n) {
                        const q4_u4 w  = q4_ldg_stream_u4(row + (uint64_t) k * 2u);
                        const q4_f4 x0 = q4_ld_f4(x0p + k);
                        const q4_f4 x1 = q4_ld_f4(x0p + k + 4);
                        s0 = q4_fma(q4_bf16_lo(w.x), x0.x, s0);
                        s0 = q4_fma(q4_bf16_hi(w.x), x0.y, s0);
                        s0 = q4_fma(q4_bf16_lo(w.y), x0.z, s0);
                        s0 = q4_fma(q4_bf16_hi(w.y), x0.w, s0);
                        s0 = q4_fma(q4_bf16_lo(w.z), x1.x, s0);
                        s0 = q4_fma(q4_bf16_hi(w.z), x1.y, s0);
                        s0 = q4_fma(q4_bf16_lo(w.w), x1.z, s0);
                        s0 = q4_fma(q4_bf16_hi(w.w), x1.w, s0);
                    }
                    acc[0] = s0 + s1;
                } else {
                    for (int k = lane * 8; k < n; k += TPR * 8) {
                        const q4_u4 w  = q4_ldg_stream_u4(row + (uint64_t) k * 2u);
                        const float w0 = q4_bf16_lo(w.x), w1 = q4_bf16_hi(w.x);
                        const float w2 = q4_bf16_lo(w.y), w3 = q4_bf16_hi(w.y);
                        const float w4 = q4_bf16_lo(w.z), w5 = q4_bf16_hi(w.z);
                        const float w6 = q4_bf16_lo(w.w), w7 = q4_bf16_hi(w.w);
                        Q4_UNROLL
                        for (int t = 0; t < TC; ++t) {
                            const q4_f4 x0 = q4_ld_f4(xp[t] + k);
                            const q4_f4 x1 = q4_ld_f4(xp[t] + k + 4);
                            float       s  = acc[t];
                            s = q4_fma(w0, x0.x, s);
                            s = q4_fma(w1, x0.y, s);
                            s = q4_fma(w2, x0.z, s);
                            s = q4_fma(w3, x0.w, s);
                            s = q4_fma(w4, x1.x, s);
                            s = q4_fma(w5, x1.y, s);
                            s = q4_fma(w6, x1.z, s);
                            s = q4_fma(w7, x1.w, s);
                            acc[t] = s;
                        }
                    }
                }
            } else {
                const uint16_t * wr = reinterpret_cast<const uint16_t *>(row);
                for (int k = lane; k < n; k += TPR) {
                    const float wv = q4_bf16_to_f32(wr[k]);
                    Q4_UNROLL
                    for (int t = 0; t < TC; ++t) {
                        acc[t] = q4_fma(wv, xp[t][k], acc[t]);
                    }
                }
            }
        } else {  // T_F32
            const bool aligned = ((n & 3) == 0) && (((uintptr_t) row & 15u) == 0u) &&
                                 ((a.ldx & 3) == 0) && (((uintptr_t) a.x & 15u) == 0u);
            if (aligned) {
                if constexpr (TC == 1) {
                    const float * x0p = xp[0];
                    float         s0  = 0.0f;
                    float         s1  = 0.0f;
                    int           k   = lane * 4;
                    for (; k + TPR * 4 < n; k += TPR * 8) {
                        const q4_u4 wA = q4_ldg_stream_u4(row + (uint64_t) k * 4u);
                        const q4_u4 wB = q4_ldg_stream_u4(row + (uint64_t) (k + TPR * 4) * 4u);
                        const q4_f4 xA = q4_ld_f4(x0p + k);
                        const q4_f4 xB = q4_ld_f4(x0p + k + TPR * 4);
                        s0 = q4_fma(q4_as_f32(wA.x), xA.x, s0);
                        s0 = q4_fma(q4_as_f32(wA.y), xA.y, s0);
                        s0 = q4_fma(q4_as_f32(wA.z), xA.z, s0);
                        s0 = q4_fma(q4_as_f32(wA.w), xA.w, s0);
                        s1 = q4_fma(q4_as_f32(wB.x), xB.x, s1);
                        s1 = q4_fma(q4_as_f32(wB.y), xB.y, s1);
                        s1 = q4_fma(q4_as_f32(wB.z), xB.z, s1);
                        s1 = q4_fma(q4_as_f32(wB.w), xB.w, s1);
                    }
                    if (k < n) {
                        const q4_u4 wu = q4_ldg_stream_u4(row + (uint64_t) k * 4u);
                        const q4_f4 x0 = q4_ld_f4(x0p + k);
                        s0 = q4_fma(q4_as_f32(wu.x), x0.x, s0);
                        s0 = q4_fma(q4_as_f32(wu.y), x0.y, s0);
                        s0 = q4_fma(q4_as_f32(wu.z), x0.z, s0);
                        s0 = q4_fma(q4_as_f32(wu.w), x0.w, s0);
                    }
                    acc[0] = s0 + s1;
                } else {
                    for (int k = lane * 4; k < n; k += TPR * 4) {
                        const q4_u4 wu = q4_ldg_stream_u4(row + (uint64_t) k * 4u);
                        const float w0 = q4_as_f32(wu.x), w1 = q4_as_f32(wu.y);
                        const float w2 = q4_as_f32(wu.z), w3 = q4_as_f32(wu.w);
                        Q4_UNROLL
                        for (int t = 0; t < TC; ++t) {
                            const q4_f4 x0 = q4_ld_f4(xp[t] + k);
                            float       s  = acc[t];
                            s = q4_fma(w0, x0.x, s);
                            s = q4_fma(w1, x0.y, s);
                            s = q4_fma(w2, x0.z, s);
                            s = q4_fma(w3, x0.w, s);
                            acc[t] = s;
                        }
                    }
                }
            } else {
                const float * wr = reinterpret_cast<const float *>(row);
                for (int k = lane; k < n; k += TPR) {
                    const float wv = wr[k];
                    Q4_UNROLL
                    for (int t = 0; t < TC; ++t) {
                        acc[t] = q4_fma(wv, xp[t][k], acc[t]);
                    }
                }
            }
        }
    }

    float * red = reinterpret_cast<float *>(lds);
    if constexpr (TPR <= Q4_WARP) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            float v = acc[t];
            Q4_UNROLL
            for (int o = TPR / 2; o > 0; o >>= 1) {
                v = v + q4_shfl_xor(it, v, o);
            }
            acc[t] = v;
        }
        if (live && lane < a.T) {
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (lane == t) {
                    q4k_mm_store<TYPE>(a, r, t, acc[t]);
                }
            }
        }
    } else {
        constexpr int NW_ROW = TPR / Q4_WARP;
        const int     r_warp = lane / Q4_WARP;
        const int     wlane  = q4_lane(it);
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const float v = q4_warp_sum_fast(it, acc[t]);
            if (wlane == 0) {
                red[(rloc * TC + t) * NW_ROW + r_warp] = v;
            }
        }
        q4_sync(it);
        if (live && lane < a.T) {
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (lane == t) {
                    float s = 0.0f;
                    Q4_UNROLL
                    for (int w = 0; w < NW_ROW; ++w) {
                        s = s + red[(rloc * TC + t) * NW_ROW + w];
                    }
                    q4k_mm_store<TYPE>(a, r, t, s);
                }
            }
        }
    }
}

template <int NT, int RPB, uint32_t TYPE, int TC>
Q4_DEV void q4k_gemv_dense_fast(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    q4k_gemv_dense_at<NT, RPB, TYPE, TC>(it, lds, a, it.bx());
}

template <int NT, int RPB, uint32_t TYPE, int TC>
Q4_DEV void q4k_gemv_dense_multi_fast(const q4_item & it, unsigned char * lds, const q4a_mm_multi & m) {
    const int b = it.bx();
    int       i = 0;
    while (i + 1 < m.n && b >= m.block0[i + 1]) {
        ++i;
    }
    q4k_gemv_dense_at<NT, RPB, TYPE, TC>(it, lds, m.mm[i], b - m.block0[i]);
}

// ----------------------------------------------------------------------------------------------------------------
// Fast small-N BF16 / F32 GEMM (T > 8, n_out <= MAX_R, e.g. hc_inj [4, 8192], shexp_gate_inp [1, 2048], ba [16, 2048]).
// 128 threads = 4 warps (1 token per warp -> 128 CTAs at T = 512); x is read once per token, tiny weights stay in L2.

template <int NT, uint32_t TYPE, int MAX_R, bool X_BF16 = false>
Q4_DEV void q4k_gemm_dense_small_n(const q4_item & it, const q4a_mm & a) {
    static_assert(NT == 128 && (TYPE == q4::T_BF16 || TYPE == q4::T_F32), "q4k_gemm_dense_small_n: NT=128");
    constexpr int WPB  = NT / Q4_WARP;
    const int     warp = q4_warp_id(it);
    const int     lane = q4_lane(it);
    const int     t    = it.bx() * WPB + warp;
    if (t >= a.T) {
        return;
    }
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr) {
        return;
    }
    const int     n_out = a.w.n_out;
    const int     n     = a.w.n_in;
    const int64_t col   = q4k_mm_col(a, t);
    float         acc[MAX_R];
    Q4_UNROLL
    for (int r = 0; r < MAX_R; ++r) {
        acc[r] = 0.0f;
    }
    if constexpr (X_BF16) {
        const uint16_t * xb = reinterpret_cast<const uint16_t *>(a.x) + col * a.ldx;
        if constexpr (TYPE == q4::T_BF16) {
            const bool aligned = ((n & 7) == 0) && ((a.w.row_bytes & 15u) == 0u) && (((uintptr_t) base & 15u) == 0u) &&
                                 (((uintptr_t) xb & 15u) == 0u);
            if (aligned) {
                for (int k = lane * 8; k < n; k += Q4_WARP * 8) {
                    const q4_u4 xv = q4_ld_u4(xb + k);
                    const float x0 = q4_bf16_lo(xv.x), x1 = q4_bf16_hi(xv.x);
                    const float x2 = q4_bf16_lo(xv.y), x3 = q4_bf16_hi(xv.y);
                    const float x4 = q4_bf16_lo(xv.z), x5 = q4_bf16_hi(xv.z);
                    const float x6 = q4_bf16_lo(xv.w), x7 = q4_bf16_hi(xv.w);
                    Q4_UNROLL
                    for (int r = 0; r < MAX_R; ++r) {
                        if (r < n_out) {
                            const q4_u4 w = q4_ldg_u4(base + (uint64_t) r * a.w.row_bytes + (uint64_t) k * 2u);
                            float       s = acc[r];
                            s = q4_fma(q4_bf16_lo(w.x), x0, s);
                            s = q4_fma(q4_bf16_hi(w.x), x1, s);
                            s = q4_fma(q4_bf16_lo(w.y), x2, s);
                            s = q4_fma(q4_bf16_hi(w.y), x3, s);
                            s = q4_fma(q4_bf16_lo(w.z), x4, s);
                            s = q4_fma(q4_bf16_hi(w.z), x5, s);
                            s = q4_fma(q4_bf16_lo(w.w), x6, s);
                            s = q4_fma(q4_bf16_hi(w.w), x7, s);
                            acc[r] = s;
                        }
                    }
                }
            } else {
                for (int k = lane; k < n; k += Q4_WARP) {
                    const float xv = q4_bf16_to_f32(xb[k]);
                    Q4_UNROLL
                    for (int r = 0; r < MAX_R; ++r) {
                        if (r < n_out) {
                            const uint16_t * wr = reinterpret_cast<const uint16_t *>(base + (uint64_t) r * a.w.row_bytes);
                            acc[r] = q4_fma(q4_bf16_to_f32(wr[k]), xv, acc[r]);
                        }
                    }
                }
            }
        } else {
            for (int k = lane; k < n; k += Q4_WARP) {
                const float xv = q4_bf16_to_f32(xb[k]);
                Q4_UNROLL
                for (int r = 0; r < MAX_R; ++r) {
                    if (r < n_out) {
                        const float * wr = reinterpret_cast<const float *>(base + (uint64_t) r * a.w.row_bytes);
                        acc[r] = q4_fma(wr[k], xv, acc[r]);
                    }
                }
            }
        }
    } else if constexpr (TYPE == q4::T_BF16) {
        const float * xr      = a.x + col * a.ldx;
        const bool    aligned = ((n & 7) == 0) && ((a.w.row_bytes & 15u) == 0u) && (((uintptr_t) base & 15u) == 0u) &&
                             (((uintptr_t) xr & 15u) == 0u);
        if (aligned) {
            for (int k = lane * 8; k < n; k += Q4_WARP * 8) {
                const q4_f4 x0 = q4_ld_f4(xr + k);
                const q4_f4 x1 = q4_ld_f4(xr + k + 4);
                Q4_UNROLL
                for (int r = 0; r < MAX_R; ++r) {
                    if (r < n_out) {
                        const q4_u4 w = q4_ldg_u4(base + (uint64_t) r * a.w.row_bytes + (uint64_t) k * 2u);
                        float       s = acc[r];
                        s = q4_fma(q4_bf16_lo(w.x), x0.x, s);
                        s = q4_fma(q4_bf16_hi(w.x), x0.y, s);
                        s = q4_fma(q4_bf16_lo(w.y), x0.z, s);
                        s = q4_fma(q4_bf16_hi(w.y), x0.w, s);
                        s = q4_fma(q4_bf16_lo(w.z), x1.x, s);
                        s = q4_fma(q4_bf16_hi(w.z), x1.y, s);
                        s = q4_fma(q4_bf16_lo(w.w), x1.z, s);
                        s = q4_fma(q4_bf16_hi(w.w), x1.w, s);
                        acc[r] = s;
                    }
                }
            }
        } else {
            for (int k = lane; k < n; k += Q4_WARP) {
                const float xv = xr[k];
                Q4_UNROLL
                for (int r = 0; r < MAX_R; ++r) {
                    if (r < n_out) {
                        const uint16_t * wr = reinterpret_cast<const uint16_t *>(base + (uint64_t) r * a.w.row_bytes);
                        acc[r] = q4_fma(q4_bf16_to_f32(wr[k]), xv, acc[r]);
                    }
                }
            }
        }
    } else {
        const float * xr      = a.x + col * a.ldx;
        const bool    aligned = ((n & 3) == 0) && ((a.w.row_bytes & 15u) == 0u) && (((uintptr_t) base & 15u) == 0u) &&
                             (((uintptr_t) xr & 15u) == 0u);
        if (aligned) {
            for (int k = lane * 4; k < n; k += Q4_WARP * 4) {
                const q4_f4 x0 = q4_ld_f4(xr + k);
                Q4_UNROLL
                for (int r = 0; r < MAX_R; ++r) {
                    if (r < n_out) {
                        const q4_u4 w = q4_ldg_u4(base + (uint64_t) r * a.w.row_bytes + (uint64_t) k * 4u);
                        float       s = acc[r];
                        s = q4_fma(q4_as_f32(w.x), x0.x, s);
                        s = q4_fma(q4_as_f32(w.y), x0.y, s);
                        s = q4_fma(q4_as_f32(w.z), x0.z, s);
                        s = q4_fma(q4_as_f32(w.w), x0.w, s);
                        acc[r] = s;
                    }
                }
            }
        } else {
            for (int k = lane; k < n; k += Q4_WARP) {
                const float xv = xr[k];
                Q4_UNROLL
                for (int r = 0; r < MAX_R; ++r) {
                    if (r < n_out) {
                        const float * wr = reinterpret_cast<const float *>(base + (uint64_t) r * a.w.row_bytes);
                        acc[r] = q4_fma(wr[k], xv, acc[r]);
                    }
                }
            }
        }
    }
    Q4_UNROLL
    for (int r = 0; r < MAX_R; ++r) {
        if (r < n_out) {
            const float sum = q4_warp_sum_fast(it, acc[r]);
            if (lane == 0) {
                q4k_mm_store<TYPE>(a, r, t, sum);
            }
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Fast Ampere+ (sm_80+) BF16 Tensor Core GEMM for BF16 and F32 weights (T > 8).
// Tile: BM (64 or 32) output rows x 64 tokens x 32 K-step, 128 threads (2x2 warps).
// Double-buffered cp.async for BF16 weights (and BF16 X when X_BF16=true) + coalesced float4 smem epilogue.

Q4_DEV float q4kf_apply_epi_fast(const q4a_mm & a, int r, float v) {
    if (a.epi == q4_epi_scale) {
        return v * a.alpha;
    }
    if (a.epi == q4_epi_scale_silu_lo) {
        v = v * a.alpha;
        if (r < a.n_lo) {
            v = v * q4_sigmoid_fast(v);
        }
        return v;
    }
    return v;
}

template <int NT, uint32_t TYPE, int BM = 64, bool X_BF16 = false>
Q4_DEV void q4k_gemm_bf16_tc(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    static_assert(NT == 128 && (BM == 64 || BM == 32) && (TYPE == q4::T_BF16 || TYPE == q4::T_F32),
                  "q4k_gemm_bf16_tc: NT=128, BM=32/64, BF16/F32");
#if defined(Q4_CUDA_MMA_SM80)
    constexpr int BN = 64, BK = 32, STR = 40, WM_TILES = BM / 32;
    const int     tid  = it.tid();
    const int     warp = tid >> 5;
    const int     lane = tid & 31;
    const int     wm   = warp >> 1;  // 0..1
    const int     wn   = warp & 1;   // 0..1
    const int     r0   = it.bx() * BM;
    const int     t0   = it.by() * BN;
    const int     n    = a.w.n_in;

    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr) {
        return;
    }

    unsigned char * lp = lds;
    uint16_t *      ws = q4_lds_take<uint16_t>(lp, 2 * BM * STR);
    uint16_t *      xs = q4_lds_take<uint16_t>(lp, 2 * BN * STR);

    const bool w_fast_cp = (TYPE == q4::T_BF16) && ((n & 7) == 0) && ((a.w.row_bytes & 15u) == 0u) &&
                           (((uintptr_t) base & 15u) == 0u);
    const uint8_t * x_bbase = reinterpret_cast<const uint8_t *>(a.x);
    const bool      x_fast_cp = X_BF16 && a.cols == nullptr && ((n & 7) == 0) && ((a.ldx & 7) == 0) &&
                           (((uintptr_t) x_bbase & 15u) == 0u);
    const bool      x_fast_ld = !X_BF16 && ((a.ldx & 3) == 0) && (((uintptr_t) a.x & 15u) == 0u);

    auto load_w = [&](int st, int k0) {
        uint16_t * dst_base = ws + st * (BM * STR);
        if constexpr (TYPE == q4::T_BF16) {
            if (w_fast_cp) {
                Q4_UNROLL
                for (int e = tid; e < BM * (BK / 8); e += NT) {
                    const int       rr   = e >> 2;
                    const int       vv   = e & 3;
                    const int       gr   = r0 + rr;
                    const int       ki   = k0 + vv * 8;
                    const bool      ok   = gr < a.w.n_out && ki < n;
                    uint16_t *      dp   = dst_base + rr * STR + vv * 8;
                    const uint8_t * gsrc = ok ? (base + (uint64_t) gr * a.w.row_bytes + (uint64_t) ki * 2u) : base;
                    q4_cp_async16(dp, gsrc, ok ? 16 : 0);
                }
                return;
            }
            Q4_UNROLL
            for (int e = tid; e < BM * (BK / 8); e += NT) {
                const int  rr = e >> 2;
                const int  vv = e & 3;
                const int  gr = r0 + rr;
                const int  ki = k0 + vv * 8;
                uint16_t * dp = dst_base + rr * STR + vv * 8;
                if (gr < a.w.n_out) {
                    const uint16_t * sr = reinterpret_cast<const uint16_t *>(base + (uint64_t) gr * a.w.row_bytes);
                    for (int j = 0; j < 8; ++j) {
                        dp[j] = (ki + j < n) ? sr[ki + j] : 0u;
                    }
                } else {
                    q4_st_u4(dp, q4_u4{ 0u, 0u, 0u, 0u });
                }
            }
        } else {
            Q4_UNROLL
            for (int e = tid; e < BM * (BK / 8); e += NT) {
                const int  rr = e >> 2;
                const int  vv = e & 3;
                const int  gr = r0 + rr;
                const int  ki = k0 + vv * 8;
                uint16_t * dp = dst_base + rr * STR + vv * 8;
                if (gr < a.w.n_out && ki + 8 <= n && ((a.w.row_bytes & 15u) == 0u) && (((uintptr_t) base & 15u) == 0u)) {
                    const float * sr = reinterpret_cast<const float *>(base + (uint64_t) gr * a.w.row_bytes) + ki;
                    const q4_f4   f0 = q4_ld_f4(sr);
                    const q4_f4   f1 = q4_ld_f4(sr + 4);
                    q4_u4         pk;
                    pk.x = q4_pack_bf16x2_fast(f0.x, f0.y);
                    pk.y = q4_pack_bf16x2_fast(f0.z, f0.w);
                    pk.z = q4_pack_bf16x2_fast(f1.x, f1.y);
                    pk.w = q4_pack_bf16x2_fast(f1.z, f1.w);
                    q4_st_u4(dp, pk);
                } else if (gr < a.w.n_out && ki < n) {
                    const float * sr = reinterpret_cast<const float *>(base + (uint64_t) gr * a.w.row_bytes);
                    for (int j = 0; j < 8; ++j) {
                        dp[j] = (ki + j < n) ? q4_f32_to_bf16(sr[ki + j]) : 0u;
                    }
                } else {
                    q4_st_u4(dp, q4_u4{ 0u, 0u, 0u, 0u });
                }
            }
        }
    };

    auto load_x = [&](int st, int k0) {
        uint16_t * dst_base = xs + st * (BN * STR);
        if constexpr (X_BF16) {
            if (x_fast_cp) {
                Q4_UNROLL
                for (int e = tid; e < BN * (BK / 8); e += NT) {
                    const int       cc   = e >> 2;
                    const int       vv   = e & 3;
                    const int       gt   = t0 + cc;
                    const int       ki   = k0 + vv * 8;
                    const bool      ok   = gt < a.T && ki < n;
                    uint16_t *      dp   = dst_base + cc * STR + vv * 8;
                    const uint8_t * gsrc = ok ? (x_bbase + ((uint64_t) gt * (uint64_t) a.ldx + (uint64_t) ki) * 2u) : x_bbase;
                    q4_cp_async16(dp, gsrc, ok ? 16 : 0);
                }
                return;
            }
            Q4_UNROLL
            for (int e = tid; e < BN * (BK / 8); e += NT) {
                const int  cc = e >> 2;
                const int  vv = e & 3;
                const int  gt = t0 + cc;
                const int  ki = k0 + vv * 8;
                uint16_t * dp = dst_base + cc * STR + vv * 8;
                if (gt < a.T && ki < n) {
                    const uint16_t * sr = reinterpret_cast<const uint16_t *>(a.x) + (int64_t) q4k_mm_col(a, gt) * a.ldx;
                    for (int j = 0; j < 8; ++j) {
                        dp[j] = (ki + j < n) ? sr[ki + j] : 0u;
                    }
                } else {
                    q4_st_u4(dp, q4_u4{ 0u, 0u, 0u, 0u });
                }
            }
        } else {
            Q4_UNROLL
            for (int e = tid; e < BN * (BK / 8); e += NT) {
                const int  cc = e >> 2;
                const int  vv = e & 3;
                const int  gt = t0 + cc;
                const int  ki = k0 + vv * 8;
                uint16_t * dp = dst_base + cc * STR + vv * 8;
                if (gt < a.T && ki + 8 <= n && x_fast_ld) {
                    const float * sr = a.x + (int64_t) q4k_mm_col(a, gt) * a.ldx + ki;
                    const q4_f4   f0 = q4_ld_f4(sr);
                    const q4_f4   f1 = q4_ld_f4(sr + 4);
                    q4_u4         pk;
                    pk.x = q4_pack_bf16x2_fast(f0.x, f0.y);
                    pk.y = q4_pack_bf16x2_fast(f0.z, f0.w);
                    pk.z = q4_pack_bf16x2_fast(f1.x, f1.y);
                    pk.w = q4_pack_bf16x2_fast(f1.z, f1.w);
                    q4_st_u4(dp, pk);
                } else if (gt < a.T && ki < n) {
                    const float * sr = a.x + (int64_t) q4k_mm_col(a, gt) * a.ldx;
                    for (int j = 0; j < 8; ++j) {
                        dp[j] = (ki + j < n) ? q4_f32_to_bf16(sr[ki + j]) : 0u;
                    }
                } else {
                    q4_st_u4(dp, q4_u4{ 0u, 0u, 0u, 0u });
                }
            }
        }
    };

    float c[WM_TILES][4][4];
    Q4_UNROLL
    for (int mi = 0; mi < WM_TILES; ++mi) {
        Q4_UNROLL
        for (int nj = 0; nj < 4; ++nj) {
            c[mi][nj][0] = 0.0f;
            c[mi][nj][1] = 0.0f;
            c[mi][nj][2] = 0.0f;
            c[mi][nj][3] = 0.0f;
        }
    }

    const int  n_steps  = (n + BK - 1) / BK;
    const bool any_cp   = w_fast_cp || x_fast_cp;
    const bool both_cp  = w_fast_cp && x_fast_cp;
    const int  m_base   = wm * (WM_TILES * 16);
    const int  n_base   = wn * 32;

    if (n_steps > 0) {
        load_w(0, 0);
        load_x(0, 0);
        if (any_cp) {
            q4_cp_async_commit();
        }
        if (both_cp && n_steps > 1) {
            load_w(1, BK);
            load_x(1, BK);
            q4_cp_async_commit();
        }
    }

    for (int step = 0; step < n_steps; ++step) {
        const int  st   = step & 1;
        const int  nxt  = st ^ 1;
        const bool more = step + 1 < n_steps;
        if (both_cp) {
            if (more) {
                q4_cp_async_wait1();
            } else {
                q4_cp_async_wait0();
            }
        } else if (any_cp) {
            q4_cp_async_wait0();
        }
        q4_sync(it);

        const uint16_t * w_cur = ws + st * (BM * STR);
        const uint16_t * x_cur = xs + st * (BN * STR);

        Q4_UNROLL
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 16;
            uint32_t  wa[WM_TILES][4], xb0[4], xb1[4];
            Q4_UNROLL
            for (int mi = 0; mi < WM_TILES; ++mi) {
                q4_ldmatrix4(wa[mi], &w_cur[(m_base + mi * 16 + (lane & 15)) * STR + k_off + (lane >> 4) * 8]);
            }
            q4_ldmatrix4(xb0, &x_cur[(n_base + 0 + (lane & 15)) * STR + k_off + (lane >> 4) * 8]);
            q4_ldmatrix4(xb1, &x_cur[(n_base + 16 + (lane & 15)) * STR + k_off + (lane >> 4) * 8]);
            Q4_UNROLL
            for (int mi = 0; mi < WM_TILES; ++mi) {
                q4_mma_bf16_m16n8k16(c[mi][0], wa[mi], xb0[0], xb0[2]);
                q4_mma_bf16_m16n8k16(c[mi][1], wa[mi], xb0[1], xb0[3]);
                q4_mma_bf16_m16n8k16(c[mi][2], wa[mi], xb1[0], xb1[2]);
                q4_mma_bf16_m16n8k16(c[mi][3], wa[mi], xb1[1], xb1[3]);
            }
        }

        if (both_cp) {
            if (step + 2 < n_steps) {
                q4_sync(it);
                load_w(st, (step + 2) * BK);
                load_x(st, (step + 2) * BK);
                q4_cp_async_commit();
            }
        } else if (more) {
            load_w(nxt, (step + 1) * BK);
            load_x(nxt, (step + 1) * BK);
            if (any_cp) {
                q4_cp_async_commit();
            }
        }
    }

    const int  g         = lane >> 2;
    const int  tr        = lane & 3;
    const bool fast_coal = a.cols == nullptr && a.y2 == nullptr && a.col_scale == nullptr &&
                           ((a.ldy & 3) == 0) && (((uintptr_t) a.y & 15u) == 0u) && (r0 + BM <= a.w.n_out) &&
                           (a.epi == q4_epi_none || a.epi == q4_epi_scale || a.epi == q4_epi_scale_silu_lo);
    if (fast_coal) {
        q4_sync(it);
        constexpr int EP_STR = BM + 4;
        float *       ep     = reinterpret_cast<float *>(lds);
        Q4_UNROLL
        for (int mi = 0; mi < WM_TILES; ++mi) {
            const int rl = m_base + mi * 16 + g;
            const int rh = rl + 8;
            Q4_UNROLL
            for (int nj = 0; nj < 4; ++nj) {
                const int tl = n_base + nj * 8 + 2 * tr;
                const int th = tl + 1;
                ep[tl * EP_STR + rl] = q4kf_apply_epi_fast(a, r0 + rl, c[mi][nj][0]);
                ep[th * EP_STR + rl] = q4kf_apply_epi_fast(a, r0 + rl, c[mi][nj][1]);
                ep[tl * EP_STR + rh] = q4kf_apply_epi_fast(a, r0 + rh, c[mi][nj][2]);
                ep[th * EP_STR + rh] = q4kf_apply_epi_fast(a, r0 + rh, c[mi][nj][3]);
            }
        }
        q4_sync(it);
        constexpr int NV = BM / 4;
        Q4_UNROLL
        for (int e = tid; e < BN * NV; e += NT) {
            const int tc = e / NV;
            const int rc = (e % NV) * 4;
            const int gt = t0 + tc;
            if (gt < a.T) {
                q4_st_f4(a.y + (int64_t) gt * a.ldy + (r0 + rc), q4_ld_f4(&ep[tc * EP_STR + rc]));
            }
        }
        return;
    }

    Q4_UNROLL
    for (int mi = 0; mi < WM_TILES; ++mi) {
        const int r_lo = r0 + m_base + mi * 16 + g;
        const int r_hi = r_lo + 8;
        Q4_UNROLL
        for (int nj = 0; nj < 4; ++nj) {
            const int t_lo = t0 + n_base + nj * 8 + 2 * tr;
            const int t_hi = t_lo + 1;
            if (r_lo < a.w.n_out && t_lo < a.T) {
                q4k_mm_store<TYPE>(a, r_lo, t_lo, c[mi][nj][0]);
            }
            if (r_lo < a.w.n_out && t_hi < a.T) {
                q4k_mm_store<TYPE>(a, r_lo, t_hi, c[mi][nj][1]);
            }
            if (r_hi < a.w.n_out && t_lo < a.T) {
                q4k_mm_store<TYPE>(a, r_hi, t_lo, c[mi][nj][2]);
            }
            if (r_hi < a.w.n_out && t_hi < a.T) {
                q4k_mm_store<TYPE>(a, r_hi, t_hi, c[mi][nj][3]);
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// Fused HC up-projection + sigmoid-gated stream mix (decode T <= 8): 16 threads/e (8 e-columns/CTA),
// streaming loads, 100% lane utilization at n_lo = 128 (8 BF16/lane * 16 lanes = 128 in 1 iteration).

template <int NT, uint32_t TYPE, int TC = 1>
Q4_DEV void q4k_hc_up_mix_mv(const q4_item & it, const q4a_hc_up_mix & a) {
    static_assert(NT == 128 && (TYPE == q4::T_BF16 || TYPE == q4::T_F32) && TC >= 1 && TC <= 4,
                  "q4k_hc_up_mix_mv: NT=128, TC=1..4");
    constexpr int WPB  = NT / Q4_WARP;
    const int     warp = q4_warp_id(it);
    const int     lane = q4_lane(it);
    const int     t0   = it.by() * TC;
    if (t0 >= a.T) {
        return;
    }
    const uint8_t * base = q4d_expert(a.up, 0);
    if (base == nullptr) {
        return;
    }
    const int n  = a.n_lo;
    const int E  = a.E;
    const int hc = a.hc;

    const float * lop[TC];
    const float * xnp[TC];
    Q4_UNROLL
    for (int i = 0; i < TC; ++i) {
        const int ti = (t0 + i < a.T) ? (t0 + i) : t0;
        lop[i]       = a.lo + (int64_t) ti * n;
        xnp[i]       = reinterpret_cast<const float *>(a.xn) + (int64_t) ti * hc * E;
    }

    for (int rloc = warp; rloc < 4; rloc += WPB) {
        const int e = it.bx() * 4 + rloc;
        if (e >= E) {
            break;
        }
        if (hc == 4) {
            float acc0[TC], acc1[TC], acc2[TC], acc3[TC];
            Q4_UNROLL
            for (int i = 0; i < TC; ++i) {
                acc0[i] = 0.0f;
                acc1[i] = 0.0f;
                acc2[i] = 0.0f;
                acc3[i] = 0.0f;
            }
            if constexpr (TYPE == q4::T_BF16) {
                const bool aligned = ((n & 7) == 0) && ((a.up.row_bytes & 15u) == 0u) && (((uintptr_t) base & 15u) == 0u) &&
                                     (((uintptr_t) a.lo & 15u) == 0u);
                if (aligned) {
                    for (int k = lane * 8; k < n; k += Q4_WARP * 8) {
                        const q4_u4 w0 = q4_ldg_stream_u4(base + (uint64_t) (0 * E + e) * a.up.row_bytes + (uint64_t) k * 2u);
                        const q4_u4 w1 = q4_ldg_stream_u4(base + (uint64_t) (1 * E + e) * a.up.row_bytes + (uint64_t) k * 2u);
                        const q4_u4 w2 = q4_ldg_stream_u4(base + (uint64_t) (2 * E + e) * a.up.row_bytes + (uint64_t) k * 2u);
                        const q4_u4 w3 = q4_ldg_stream_u4(base + (uint64_t) (3 * E + e) * a.up.row_bytes + (uint64_t) k * 2u);
                        Q4_UNROLL
                        for (int i = 0; i < TC; ++i) {
                            const q4_f4 x0 = q4_ld_f4(lop[i] + k);
                            const q4_f4 x1 = q4_ld_f4(lop[i] + k + 4);
                            float       s0 = acc0[i], s1 = acc1[i], s2 = acc2[i], s3 = acc3[i];
                            s0 = q4_fma(q4_bf16_lo(w0.x), x0.x, s0); s0 = q4_fma(q4_bf16_hi(w0.x), x0.y, s0);
                            s0 = q4_fma(q4_bf16_lo(w0.y), x0.z, s0); s0 = q4_fma(q4_bf16_hi(w0.y), x0.w, s0);
                            s0 = q4_fma(q4_bf16_lo(w0.z), x1.x, s0); s0 = q4_fma(q4_bf16_hi(w0.z), x1.y, s0);
                            s0 = q4_fma(q4_bf16_lo(w0.w), x1.z, s0); s0 = q4_fma(q4_bf16_hi(w0.w), x1.w, s0);
                            s1 = q4_fma(q4_bf16_lo(w1.x), x0.x, s1); s1 = q4_fma(q4_bf16_hi(w1.x), x0.y, s1);
                            s1 = q4_fma(q4_bf16_lo(w1.y), x0.z, s1); s1 = q4_fma(q4_bf16_hi(w1.y), x0.w, s1);
                            s1 = q4_fma(q4_bf16_lo(w1.z), x1.x, s1); s1 = q4_fma(q4_bf16_hi(w1.z), x1.y, s1);
                            s1 = q4_fma(q4_bf16_lo(w1.w), x1.z, s1); s1 = q4_fma(q4_bf16_hi(w1.w), x1.w, s1);
                            s2 = q4_fma(q4_bf16_lo(w2.x), x0.x, s2); s2 = q4_fma(q4_bf16_hi(w2.x), x0.y, s2);
                            s2 = q4_fma(q4_bf16_lo(w2.y), x0.z, s2); s2 = q4_fma(q4_bf16_hi(w2.y), x0.w, s2);
                            s2 = q4_fma(q4_bf16_lo(w2.z), x1.x, s2); s2 = q4_fma(q4_bf16_hi(w2.z), x1.y, s2);
                            s2 = q4_fma(q4_bf16_lo(w2.w), x1.z, s2); s2 = q4_fma(q4_bf16_hi(w2.w), x1.w, s2);
                            s3 = q4_fma(q4_bf16_lo(w3.x), x0.x, s3); s3 = q4_fma(q4_bf16_hi(w3.x), x0.y, s3);
                            s3 = q4_fma(q4_bf16_lo(w3.y), x0.z, s3); s3 = q4_fma(q4_bf16_hi(w3.y), x0.w, s3);
                            s3 = q4_fma(q4_bf16_lo(w3.z), x1.x, s3); s3 = q4_fma(q4_bf16_hi(w3.z), x1.y, s3);
                            s3 = q4_fma(q4_bf16_lo(w3.w), x1.z, s3); s3 = q4_fma(q4_bf16_hi(w3.w), x1.w, s3);
                            acc0[i] = s0; acc1[i] = s1; acc2[i] = s2; acc3[i] = s3;
                        }
                    }
                } else {
                    for (int k = lane; k < n; k += Q4_WARP) {
                        const float v0 = q4_bf16_to_f32(reinterpret_cast<const uint16_t *>(base + (uint64_t) (0 * E + e) * a.up.row_bytes)[k]);
                        const float v1 = q4_bf16_to_f32(reinterpret_cast<const uint16_t *>(base + (uint64_t) (1 * E + e) * a.up.row_bytes)[k]);
                        const float v2 = q4_bf16_to_f32(reinterpret_cast<const uint16_t *>(base + (uint64_t) (2 * E + e) * a.up.row_bytes)[k]);
                        const float v3 = q4_bf16_to_f32(reinterpret_cast<const uint16_t *>(base + (uint64_t) (3 * E + e) * a.up.row_bytes)[k]);
                        Q4_UNROLL
                        for (int i = 0; i < TC; ++i) {
                            const float xv = lop[i][k];
                            acc0[i] = q4_fma(v0, xv, acc0[i]);
                            acc1[i] = q4_fma(v1, xv, acc1[i]);
                            acc2[i] = q4_fma(v2, xv, acc2[i]);
                            acc3[i] = q4_fma(v3, xv, acc3[i]);
                        }
                    }
                }
            } else {
                for (int k = lane; k < n; k += Q4_WARP) {
                    const float v0 = reinterpret_cast<const float *>(base + (uint64_t) (0 * E + e) * a.up.row_bytes)[k];
                    const float v1 = reinterpret_cast<const float *>(base + (uint64_t) (1 * E + e) * a.up.row_bytes)[k];
                    const float v2 = reinterpret_cast<const float *>(base + (uint64_t) (2 * E + e) * a.up.row_bytes)[k];
                    const float v3 = reinterpret_cast<const float *>(base + (uint64_t) (3 * E + e) * a.up.row_bytes)[k];
                    Q4_UNROLL
                    for (int i = 0; i < TC; ++i) {
                        const float xv = lop[i][k];
                        acc0[i] = q4_fma(v0, xv, acc0[i]);
                        acc1[i] = q4_fma(v1, xv, acc1[i]);
                        acc2[i] = q4_fma(v2, xv, acc2[i]);
                        acc3[i] = q4_fma(v3, xv, acc3[i]);
                    }
                }
            }
            Q4_UNROLL
            for (int i = 0; i < TC; ++i) {
                const float g0 = q4_warp_sum_fast(it, acc0[i]);
                const float g1 = q4_warp_sum_fast(it, acc1[i]);
                const float g2 = q4_warp_sum_fast(it, acc2[i]);
                const float g3 = q4_warp_sum_fast(it, acc3[i]);
                if (lane == 0 && t0 + i < a.T) {
                    const float * xn = xnp[i];
                    float s = xn[0 * E + e] * q4_sigmoid_fast(g0);
                    s       = q4_fma(xn[1 * E + e], q4_sigmoid_fast(g1), s);
                    s       = q4_fma(xn[2 * E + e], q4_sigmoid_fast(g2), s);
                    s       = q4_fma(xn[3 * E + e], q4_sigmoid_fast(g3), s);
                    a.y[(int64_t) (t0 + i) * E + e] = s * a.alpha;
                }
            }
            continue;
        }

        float ysum[TC];
        Q4_UNROLL
        for (int i = 0; i < TC; ++i) {
            ysum[i] = 0.0f;
        }
        for (int s = 0; s < hc; ++s) {
            float acc[TC];
            Q4_UNROLL
            for (int i = 0; i < TC; ++i) {
                acc[i] = 0.0f;
            }
            if constexpr (TYPE == q4::T_BF16) {
                const uint16_t * wr = reinterpret_cast<const uint16_t *>(base + (uint64_t) (s * E + e) * a.up.row_bytes);
                for (int k = lane; k < n; k += Q4_WARP) {
                    const float wv = q4_bf16_to_f32(wr[k]);
                    Q4_UNROLL
                    for (int i = 0; i < TC; ++i) {
                        acc[i] = q4_fma(wv, lop[i][k], acc[i]);
                    }
                }
            } else {
                const float * wr = reinterpret_cast<const float *>(base + (uint64_t) (s * E + e) * a.up.row_bytes);
                for (int k = lane; k < n; k += Q4_WARP) {
                    const float wv = wr[k];
                    Q4_UNROLL
                    for (int i = 0; i < TC; ++i) {
                        acc[i] = q4_fma(wv, lop[i][k], acc[i]);
                    }
                }
            }
            Q4_UNROLL
            for (int i = 0; i < TC; ++i) {
                const float g = q4_warp_sum_fast(it, acc[i]);
                if (lane == 0) {
                    ysum[i] = q4_fma(xnp[i][s * E + e], q4_sigmoid_fast(g), ysum[i]);
                }
            }
        }
        if (lane == 0) {
            Q4_UNROLL
            for (int i = 0; i < TC; ++i) {
                if (t0 + i < a.T) {
                    a.y[(int64_t) (t0 + i) * E + e] = ysum[i] * a.alpha;
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Fused HC up-projection + sigmoid-gated stream mix (prompt T > 8, sm_80+, BF16 up, n_lo <= 256).
// Stages lo[64][n_lo] in LDS once, loops over hc streams via BF16 TC MMA with cp.async16 weights,
// accumulates sum_s xn[s] * sigmoid_fast(gate[s]) in registers, writes only mixed[T][E] via float4.

template <int NT, bool X_BF16 = false>
Q4_DEV void q4k_hc_up_mix_tc(const q4_item & it, unsigned char * lds, const q4a_hc_up_mix & a) {
    static_assert(NT == 128, "q4k_hc_up_mix_tc: NT=128");
#if defined(Q4_CUDA_MMA_SM80)
    constexpr int BM = 64, BN = 64, BK = 32, WSTR = 40, LO_STR = 264;
    const int     tid  = it.tid();
    const int     warp = tid >> 5;
    const int     lane = tid & 31;
    const int     wm   = warp >> 1;
    const int     wn   = warp & 1;
    const int     e0   = it.bx() * BM;
    const int     t0   = it.by() * BN;
    const int     n_lo = a.n_lo;
    const int     E    = a.E;
    const int     hc   = a.hc;

    const uint8_t * base = q4d_expert(a.up, 0);
    if (base == nullptr) {
        return;
    }

    unsigned char * lp   = lds;
    uint16_t *      lo_s = q4_lds_take<uint16_t>(lp, BN * LO_STR);
    uint16_t *      ws   = q4_lds_take<uint16_t>(lp, 2 * BM * WSTR);

    const int  n_steps  = (n_lo + BK - 1) / BK;
    const int  lo_vecs  = n_steps * 4;  // 8-element chunks per token row (<= 32)
    const bool lo_fast  = ((n_lo & 7) == 0) && (((uintptr_t) a.lo & 15u) == 0u);
    for (int idx = tid; idx < BN * lo_vecs; idx += NT) {
        const int  cc = idx / lo_vecs;
        const int  vv = idx % lo_vecs;
        const int  gt = t0 + cc;
        const int  ki = vv * 8;
        uint16_t * dp = lo_s + cc * LO_STR + ki;
        if (gt < a.T && ki + 8 <= n_lo && lo_fast) {
            const float * sr = a.lo + (int64_t) gt * n_lo + ki;
            const q4_f4   f0 = q4_ld_f4(sr);
            const q4_f4   f1 = q4_ld_f4(sr + 4);
            q4_u4         pk;
            pk.x = q4_pack_bf16x2_fast(f0.x, f0.y);
            pk.y = q4_pack_bf16x2_fast(f0.z, f0.w);
            pk.z = q4_pack_bf16x2_fast(f1.x, f1.y);
            pk.w = q4_pack_bf16x2_fast(f1.z, f1.w);
            q4_st_u4(dp, pk);
        } else if (gt < a.T && ki < n_lo) {
            const float * sr = a.lo + (int64_t) gt * n_lo;
            for (int j = 0; j < 8; ++j) {
                dp[j] = (ki + j < n_lo) ? q4_f32_to_bf16(sr[ki + j]) : 0u;
            }
        } else {
            q4_st_u4(dp, q4_u4{ 0u, 0u, 0u, 0u });
        }
    }

    const bool w_fast_cp = ((n_lo & 7) == 0) && ((a.up.row_bytes & 15u) == 0u) && (((uintptr_t) base & 15u) == 0u);
    auto       load_w    = [&](int st, int row_off, int k0) {
        uint16_t * dst_base = ws + st * (BM * WSTR);
        if (w_fast_cp) {
            Q4_UNROLL
            for (int idx = tid; idx < BM * (BK / 8); idx += NT) {
                const int       rr   = idx >> 2;
                const int       vv   = idx & 3;
                const int       gr   = row_off + rr;
                const int       ki   = k0 + vv * 8;
                const bool      ok   = (e0 + rr) < E && ki < n_lo;
                uint16_t *      dp   = dst_base + rr * WSTR + vv * 8;
                const uint8_t * gsrc = ok ? (base + (uint64_t) gr * a.up.row_bytes + (uint64_t) ki * 2u) : base;
                q4_cp_async16(dp, gsrc, ok ? 16 : 0);
            }
            q4_cp_async_commit();
            return;
        }
        Q4_UNROLL
        for (int idx = tid; idx < BM * (BK / 8); idx += NT) {
            const int  rr = idx >> 2;
            const int  vv = idx & 3;
            const int  gr = row_off + rr;
            const int  ki = k0 + vv * 8;
            uint16_t * dp = dst_base + rr * WSTR + vv * 8;
            if ((e0 + rr) < E && ki < n_lo) {
                const uint16_t * sr = reinterpret_cast<const uint16_t *>(base + (uint64_t) gr * a.up.row_bytes);
                for (int j = 0; j < 8; ++j) {
                    dp[j] = (ki + j < n_lo) ? sr[ki + j] : 0u;
                }
            } else {
                q4_st_u4(dp, q4_u4{ 0u, 0u, 0u, 0u });
            }
        }
    };

    float out[2][4][4];
    Q4_UNROLL
    for (int mi = 0; mi < 2; ++mi) {
        Q4_UNROLL
        for (int nj = 0; nj < 4; ++nj) {
            out[mi][nj][0] = 0.0f;
            out[mi][nj][1] = 0.0f;
            out[mi][nj][2] = 0.0f;
            out[mi][nj][3] = 0.0f;
        }
    }

    const int m_base = wm * 32;
    const int n_base = wn * 32;
    const int g      = lane >> 2;
    const int tr     = lane & 3;
    const int64_t D  = (int64_t) hc * (int64_t) E;

    const float *    xn_f = reinterpret_cast<const float *>(a.xn);
    const uint16_t * xn_b = reinterpret_cast<const uint16_t *>(a.xn);

    for (int s = 0; s < hc; ++s) {
        const int row_off = s * E + e0;
        float     c[2][4][4];
        Q4_UNROLL
        for (int mi = 0; mi < 2; ++mi) {
            Q4_UNROLL
            for (int nj = 0; nj < 4; ++nj) {
                c[mi][nj][0] = 0.0f;
                c[mi][nj][1] = 0.0f;
                c[mi][nj][2] = 0.0f;
                c[mi][nj][3] = 0.0f;
            }
        }
        if (s > 0) {
            q4_sync(it);
        }
        if (n_steps > 0) {
            load_w(0, row_off, 0);
            if (w_fast_cp && n_steps > 1) {
                load_w(1, row_off, BK);
            }
        }
        for (int step = 0; step < n_steps; ++step) {
            const int st = step & 1;
            if (w_fast_cp) {
                if (step + 1 < n_steps) {
                    q4_cp_async_wait1();
                } else {
                    q4_cp_async_wait0();
                }
            }
            q4_sync(it);

            const uint16_t * w_cur = ws + st * (BM * WSTR);
            const int        k_b   = step * BK;
            Q4_UNROLL
            for (int ks = 0; ks < 2; ++ks) {
                const int k_off = ks * 16;
                uint32_t  wa[2][4], xb0[4], xb1[4];
                q4_ldmatrix4(wa[0], &w_cur[(m_base + 0 + (lane & 15)) * WSTR + k_off + (lane >> 4) * 8]);
                q4_ldmatrix4(wa[1], &w_cur[(m_base + 16 + (lane & 15)) * WSTR + k_off + (lane >> 4) * 8]);
                q4_ldmatrix4(xb0, &lo_s[(n_base + 0 + (lane & 15)) * LO_STR + k_b + k_off + (lane >> 4) * 8]);
                q4_ldmatrix4(xb1, &lo_s[(n_base + 16 + (lane & 15)) * LO_STR + k_b + k_off + (lane >> 4) * 8]);
                Q4_UNROLL
                for (int mi = 0; mi < 2; ++mi) {
                    q4_mma_bf16_m16n8k16(c[mi][0], wa[mi], xb0[0], xb0[2]);
                    q4_mma_bf16_m16n8k16(c[mi][1], wa[mi], xb0[1], xb0[3]);
                    q4_mma_bf16_m16n8k16(c[mi][2], wa[mi], xb1[0], xb1[2]);
                    q4_mma_bf16_m16n8k16(c[mi][3], wa[mi], xb1[1], xb1[3]);
                }
            }
            if (w_fast_cp) {
                if (step + 2 < n_steps) {
                    q4_sync(it);
                    load_w(st, row_off, (step + 2) * BK);
                }
            } else if (step + 1 < n_steps) {
                q4_sync(it);
                load_w(st ^ 1, row_off, (step + 1) * BK);
            }
        }

        const int64_t s_off      = (int64_t) s * E;
        const bool    xn_fast_cp = X_BF16 && ((E & 7) == 0) && (((uintptr_t) xn_b & 15u) == 0u);
        if (xn_fast_cp) {
            q4_sync(it);
            constexpr int XN_STR = 72;
            uint16_t *    xn_s   = ws;  // 64 * 72 * 2 = 9216 B <= 10240 B ws
            Q4_UNROLL
            for (int idx = tid; idx < BN * (BM / 8); idx += NT) {
                const int       tc   = idx >> 3;
                const int       vc   = idx & 7;
                const int       gt   = t0 + tc;
                const int       ge   = e0 + vc * 8;
                const bool      ok   = gt < a.T && ge < E;
                uint16_t *      dp   = xn_s + tc * XN_STR + vc * 8;
                const uint8_t * gsrc = ok ? reinterpret_cast<const uint8_t *>(xn_b + (int64_t) gt * D + s_off + ge)
                                          : reinterpret_cast<const uint8_t *>(xn_b);
                q4_cp_async16(dp, gsrc, ok ? 16 : 0);
            }
            q4_cp_async_commit();
            q4_cp_async_wait0();
            q4_sync(it);
            Q4_UNROLL
            for (int mi = 0; mi < 2; ++mi) {
                const int rl = m_base + mi * 16 + g;
                const int rh = rl + 8;
                Q4_UNROLL
                for (int nj = 0; nj < 4; ++nj) {
                    const int tl = n_base + nj * 8 + 2 * tr;
                    const int th = tl + 1;
                    out[mi][nj][0] = q4_fma(q4_bf16_to_f32(xn_s[tl * XN_STR + rl]), q4_sigmoid_fast(c[mi][nj][0]), out[mi][nj][0]);
                    out[mi][nj][1] = q4_fma(q4_bf16_to_f32(xn_s[th * XN_STR + rl]), q4_sigmoid_fast(c[mi][nj][1]), out[mi][nj][1]);
                    out[mi][nj][2] = q4_fma(q4_bf16_to_f32(xn_s[tl * XN_STR + rh]), q4_sigmoid_fast(c[mi][nj][2]), out[mi][nj][2]);
                    out[mi][nj][3] = q4_fma(q4_bf16_to_f32(xn_s[th * XN_STR + rh]), q4_sigmoid_fast(c[mi][nj][3]), out[mi][nj][3]);
                }
            }
        } else {
            Q4_UNROLL
            for (int mi = 0; mi < 2; ++mi) {
                const int r_lo = e0 + m_base + mi * 16 + g;
                const int r_hi = r_lo + 8;
                Q4_UNROLL
                for (int nj = 0; nj < 4; ++nj) {
                    const int t_lo = t0 + n_base + nj * 8 + 2 * tr;
                    const int t_hi = t_lo + 1;
                    if (r_lo < E && t_lo < a.T) {
                        const int64_t idx = (int64_t) t_lo * D + s_off + r_lo;
                        const float   xv  = X_BF16 ? q4_bf16_to_f32(xn_b[idx]) : xn_f[idx];
                        out[mi][nj][0]    = q4_fma(xv, q4_sigmoid_fast(c[mi][nj][0]), out[mi][nj][0]);
                    }
                    if (r_lo < E && t_hi < a.T) {
                        const int64_t idx = (int64_t) t_hi * D + s_off + r_lo;
                        const float   xv  = X_BF16 ? q4_bf16_to_f32(xn_b[idx]) : xn_f[idx];
                        out[mi][nj][1]    = q4_fma(xv, q4_sigmoid_fast(c[mi][nj][1]), out[mi][nj][1]);
                    }
                    if (r_hi < E && t_lo < a.T) {
                        const int64_t idx = (int64_t) t_lo * D + s_off + r_hi;
                        const float   xv  = X_BF16 ? q4_bf16_to_f32(xn_b[idx]) : xn_f[idx];
                        out[mi][nj][2]    = q4_fma(xv, q4_sigmoid_fast(c[mi][nj][2]), out[mi][nj][2]);
                    }
                    if (r_hi < E && t_hi < a.T) {
                        const int64_t idx = (int64_t) t_hi * D + s_off + r_hi;
                        const float   xv  = X_BF16 ? q4_bf16_to_f32(xn_b[idx]) : xn_f[idx];
                        out[mi][nj][3]    = q4_fma(xv, q4_sigmoid_fast(c[mi][nj][3]), out[mi][nj][3]);
                    }
                }
            }
        }
    }

    q4_sync(it);
    constexpr int EP_STR = BM + 4;
    float *       ep     = reinterpret_cast<float *>(lds);
    Q4_UNROLL
    for (int mi = 0; mi < 2; ++mi) {
        const int rl = m_base + mi * 16 + g;
        const int rh = rl + 8;
        Q4_UNROLL
        for (int nj = 0; nj < 4; ++nj) {
            const int tl = n_base + nj * 8 + 2 * tr;
            const int th = tl + 1;
            ep[tl * EP_STR + rl] = out[mi][nj][0] * a.alpha;
            ep[th * EP_STR + rl] = out[mi][nj][1] * a.alpha;
            ep[tl * EP_STR + rh] = out[mi][nj][2] * a.alpha;
            ep[th * EP_STR + rh] = out[mi][nj][3] * a.alpha;
        }
    }
    q4_sync(it);
    const bool fast_coal = ((E & 3) == 0) && (((uintptr_t) a.y & 15u) == 0u) && (e0 + BM <= E);
    if (fast_coal) {
        constexpr int NV = BM / 4;
        Q4_UNROLL
        for (int idx = tid; idx < BN * NV; idx += NT) {
            const int tc = idx / NV;
            const int rc = (idx % NV) * 4;
            const int gt = t0 + tc;
            if (gt < a.T) {
                q4_st_f4(a.y + (int64_t) gt * E + (e0 + rc), q4_ld_f4(&ep[tc * EP_STR + rc]));
            }
        }
    } else {
        for (int idx = tid; idx < BN * BM; idx += NT) {
            const int tc = idx / BM;
            const int rc = idx % BM;
            const int gt = t0 + tc;
            const int ge = e0 + rc;
            if (gt < a.T && ge < E) {
                a.y[(int64_t) gt * E + ge] = ep[tc * EP_STR + rc];
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// Vectorized float4 HC mix and HC combine (fast mode: q4_sigmoid_fast, E % 4 == 0)

template <int NT>
Q4_DEV void q4k_hc_mix_fast(const q4_item & it, const float * xn, const float * gate, float * y, float alpha,
                            int32_t E, int32_t hc) {
    const int i = (it.bx() * NT + it.tid()) * 4;
    const int r = it.by();
    if (i >= E) {
        return;
    }
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int s = 0; s < hc; ++s) {
        const int64_t k = ((int64_t) r * hc + s) * E + i;
        const q4_f4   a = q4_ld_f4(xn + k);
        const q4_f4   b = q4_ld_f4(gate + k);
        s0 = q4_fma(a.x, q4_sigmoid_fast(b.x), s0);
        s1 = q4_fma(a.y, q4_sigmoid_fast(b.y), s1);
        s2 = q4_fma(a.z, q4_sigmoid_fast(b.z), s2);
        s3 = q4_fma(a.w, q4_sigmoid_fast(b.w), s3);
    }
    q4_st_f4(y + (int64_t) r * E + i, q4_f4{ s0 * alpha, s1 * alpha, s2 * alpha, s3 * alpha });
}

template <int NT>
Q4_DEV void q4k_hc_combine_fast(const q4_item & it, const float * blk, const float * inj, float * res, int32_t E,
                                int32_t hc) {
    const int i = (it.bx() * NT + it.tid()) * 4;
    const int r = it.by();
    if (i >= E) {
        return;
    }
    const float w   = q4_sigmoid_fast(inj[r]) * 2.0f;
    const q4_f4 a   = q4_ld_f4(blk + (int64_t) (r / hc) * E + i);
    float *     yp  = res + (int64_t) r * E + i;
    const q4_f4 cur = q4_ld_f4(yp);
    q4_st_f4(yp, q4_f4{ q4_fma(a.x, w, cur.x), q4_fma(a.y, w, cur.y), q4_fma(a.z, w, cur.z), q4_fma(a.w, w, cur.w) });
}

// ----------------------------------------------------------------------------------------------------------------
// Fast multi-warp RMSNorm (+ optional weight, post, sigmoid gate, NeoX RoPE, safe for in-place y == x)

template <int NT, int RPB, bool OUT_BF16 = false>
Q4_DEV void q4k_norm_fast(const q4_item & it, unsigned char * lds, const q4a_norm & a) {
    constexpr int TPR  = NT / RPB;
    const int     tid  = it.tid();
    const int     rloc = tid / TPR;
    const int     lane = tid % TPR;
    const int     r    = it.bx() * RPB + rloc;
    const bool    live = r < a.rows;
    const int     n    = a.n;

    const float * xr = live ? (a.x + (int64_t) r * a.ldx) : nullptr;
    float *       yr = (!OUT_BF16 && live) ? (a.y + (int64_t) r * a.ldy) : nullptr;
    const float * wr = (live && a.w != nullptr) ? (a.w + (int64_t) (r % a.w_groups) * n) : nullptr;
    const float * zr = (live && a.z != nullptr) ? (a.z + (int64_t) r * a.ldz) : nullptr;

    const bool vec4 = live && ((n & 3) == 0) && (((uintptr_t) xr & 15u) == 0u);
    float      ss   = 0.0f;
    if (vec4) {
        for (int i = lane * 4; i < n; i += TPR * 4) {
            const q4_f4 v = q4_ld_f4(xr + i);
            ss = q4_fma(v.x, v.x, ss);
            ss = q4_fma(v.y, v.y, ss);
            ss = q4_fma(v.z, v.z, ss);
            ss = q4_fma(v.w, v.w, ss);
        }
    } else if (live) {
        for (int i = lane; i < n; i += TPR) {
            const float v = xr[i];
            ss            = q4_fma(v, v, ss);
        }
    }

    const float total = q4kf_row_sum<NT, RPB>(it, ss, reinterpret_cast<float *>(lds));
    if (!live) {
        return;
    }
    const float scale = q4_rsqrtf_fast(total / (float) n + a.eps) * a.post;

    if constexpr (OUT_BF16) {
        uint16_t * yb      = reinterpret_cast<uint16_t *>(a.y) + (int64_t) r * a.ldy;
        const bool out_u4  = vec4 && ((n & 7) == 0) && (((uintptr_t) yb & 15u) == 0u) &&
                            (wr == nullptr || (((uintptr_t) wr & 15u) == 0u));
        if (out_u4) {
            for (int i = lane * 8; i < n; i += TPR * 8) {
                q4_f4 v0 = q4_ld_f4(xr + i);
                q4_f4 v1 = q4_ld_f4(xr + i + 4);
                v0.x = v0.x * scale; v0.y = v0.y * scale; v0.z = v0.z * scale; v0.w = v0.w * scale;
                v1.x = v1.x * scale; v1.y = v1.y * scale; v1.z = v1.z * scale; v1.w = v1.w * scale;
                if (wr != nullptr) {
                    const q4_f4 w0 = q4_ld_f4(wr + i);
                    const q4_f4 w1 = q4_ld_f4(wr + i + 4);
                    v0.x = v0.x * w0.x; v0.y = v0.y * w0.y; v0.z = v0.z * w0.z; v0.w = v0.w * w0.w;
                    v1.x = v1.x * w1.x; v1.y = v1.y * w1.y; v1.z = v1.z * w1.z; v1.w = v1.w * w1.w;
                }
                q4_u4 pk;
                pk.x = q4_pack_bf16x2_fast(v0.x, v0.y);
                pk.y = q4_pack_bf16x2_fast(v0.z, v0.w);
                pk.z = q4_pack_bf16x2_fast(v1.x, v1.y);
                pk.w = q4_pack_bf16x2_fast(v1.z, v1.w);
                q4_st_u4(yb + i, pk);
            }
        } else {
            for (int i = lane; i < n; i += TPR) {
                float v = xr[i] * scale;
                if (wr != nullptr) {
                    v = v * wr[i];
                }
                yb[i] = q4_f32_to_bf16(v);
            }
        }
        return;
    }

    if (a.rope != nullptr && a.n_rot > 0) {
        const float * rp   = a.rope + (int64_t) (r / a.rope_rows_per) * a.rope_ld;
        const int     half = a.n_rot / 2;
        for (int ic = lane; ic < half; ic += TPR) {
            const int   j  = ic + half;
            float       x0 = xr[ic] * scale;
            float       x1 = xr[j] * scale;
            if (wr != nullptr) {
                x0 = x0 * wr[ic];
                x1 = x1 * wr[j];
            }
            if (zr != nullptr) {
                x0 = x0 * q4_sigmoid_fast(zr[ic]);
                x1 = x1 * q4_sigmoid_fast(zr[j]);
            }
            const float c = rp[2 * ic];
            const float s = rp[2 * ic + 1];
            yr[ic]        = x0 * c - x1 * s;
            yr[j]         = x0 * s + x1 * c;
        }
        for (int i = a.n_rot + lane; i < n; i += TPR) {
            float v = xr[i] * scale;
            if (wr != nullptr) {
                v = v * wr[i];
            }
            if (zr != nullptr) {
                v = v * q4_sigmoid_fast(zr[i]);
            }
            yr[i] = v;
        }
        return;
    }

    const bool out_vec4 = vec4 && (((uintptr_t) yr & 15u) == 0u) &&
                          (wr == nullptr || (((uintptr_t) wr & 15u) == 0u)) &&
                          (zr == nullptr || (((uintptr_t) zr & 15u) == 0u));
    if (out_vec4) {
        for (int i = lane * 4; i < n; i += TPR * 4) {
            q4_f4 v = q4_ld_f4(xr + i);
            v.x     = v.x * scale;
            v.y     = v.y * scale;
            v.z     = v.z * scale;
            v.w     = v.w * scale;
            if (wr != nullptr) {
                const q4_f4 w = q4_ld_f4(wr + i);
                v.x           = v.x * w.x;
                v.y           = v.y * w.y;
                v.z           = v.z * w.z;
                v.w           = v.w * w.w;
            }
            if (zr != nullptr) {
                const q4_f4 z = q4_ld_f4(zr + i);
                v.x           = v.x * q4_sigmoid_fast(z.x);
                v.y           = v.y * q4_sigmoid_fast(z.y);
                v.z           = v.z * q4_sigmoid_fast(z.z);
                v.w           = v.w * q4_sigmoid_fast(z.w);
            }
            q4_st_f4(yr + i, v);
        }
    } else {
        for (int i = lane; i < n; i += TPR) {
            float v = xr[i] * scale;
            if (wr != nullptr) {
                v = v * wr[i];
            }
            if (zr != nullptr) {
                v = v * q4_sigmoid_fast(zr[i]);
            }
            yr[i] = v;
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Fast 2-stage top-10 of one logits row (bit-exact ordering with q4k_draft_pick: logit desc, id asc, NaN last).

constexpr int    q4kf_topk10_blocks   = 64;
constexpr size_t q4kf_topk10_part_lds = (size_t) (256 / 16) * (size_t) Q4A_DRAFT_K * sizeof(q4a_top);
constexpr size_t q4kf_topk10_mrg_lds  = (size_t) q4kf_topk10_blocks * (size_t) Q4A_DRAFT_K * sizeof(q4a_top);

Q4_DEV bool q4kf_top_before(float av, int32_t ai, float bv, int32_t bi) {
    if (ai < 0) {
        return false;
    }
    if (bi < 0) {
        return true;
    }
    const bool an = av != av, bn = bv != bv;
    if (an || bn) {
        return an != bn ? bn : ai < bi;
    }
    return av > bv || (av == bv && ai < bi);
}

// Fully unrolled register-resident top-K insertion (avoids dynamic indexing so v[K]/id[K] stay in registers).
Q4_DEV void q4kf_top_insert(float (&v)[Q4A_DRAFT_K], int32_t (&id)[Q4A_DRAFT_K], float av, int32_t ai) {
    if (!q4kf_top_before(av, ai, v[Q4A_DRAFT_K - 1], id[Q4A_DRAFT_K - 1])) {
        return;
    }
    v[Q4A_DRAFT_K - 1]  = av;
    id[Q4A_DRAFT_K - 1] = ai;
    Q4_UNROLL
    for (int j = Q4A_DRAFT_K - 1; j > 0; --j) {
        if (q4kf_top_before(v[j], id[j], v[j - 1], id[j - 1])) {
            const float   tv = v[j - 1];
            const int32_t ti = id[j - 1];
            v[j - 1]         = v[j];
            id[j - 1]        = id[j];
            v[j]             = tv;
            id[j]            = ti;
        }
    }
}

Q4_DEV void q4kf_top_merge(q4a_top * dst, const q4a_top * src) {
    q4a_top out[Q4A_DRAFT_K];
    int     ia = 0, ib = 0;
    for (int j = 0; j < Q4A_DRAFT_K; ++j) {
        const bool take_src = ib >= Q4A_DRAFT_K ? false
                              : ia >= Q4A_DRAFT_K ? true
                                                  : q4kf_top_before(src[ib].v, src[ib].id, dst[ia].v, dst[ia].id);
        if (take_src) {
            out[j] = src[ib];
            ++ib;
        } else {
            out[j] = dst[ia];
            ++ia;
        }
    }
    for (int j = 0; j < Q4A_DRAFT_K; ++j) {
        dst[j] = out[j];
    }
}

template <int NT>
Q4_DEV void q4k_topk10_part(const q4_item & it, unsigned char * lds, const float * logits, int32_t n, int32_t id_base,
                            q4a_top * out_part) {
    static_assert(NT == 256, "q4k_topk10_part: NT = 256");
    constexpr int NB     = q4kf_topk10_blocks;
    constexpr int STRIDE = NB * NT;
    float         ov[Q4A_DRAFT_K];
    int32_t       oi[Q4A_DRAFT_K];
    Q4_UNROLL
    for (int j = 0; j < Q4A_DRAFT_K; ++j) {
        ov[j] = q4_neg_inf();
        oi[j] = -1;
    }
    for (int i = it.bx() * NT + it.tid(); i < n; i += STRIDE) {
        const float v = logits[i];
        if (oi[Q4A_DRAFT_K - 1] < 0 || !(v < ov[Q4A_DRAFT_K - 1])) {
            q4kf_top_insert(ov, oi, v, id_base + i);
        }
    }
    // 4-step binary tree shuffle reduction across each 16-lane sub-warp (40 shuffles vs 150)
    const int lb  = q4_lane(it) & ~15;
    const int l16 = q4_lane16(it);
    Q4_UNROLL
    for (int step = 8; step >= 1; step >>= 1) {
        const int src = lb + (l16 ^ step);
        Q4_UNROLL
        for (int r = 0; r < Q4A_DRAFT_K; ++r) {
            const float   v  = q4_shfl(it, ov[r], src);
            const int32_t id = q4_shfl(it, oi[r], src);
            q4kf_top_insert(ov, oi, v, id);
        }
    }
    constexpr int NG = NT / 16;
    q4a_top * tab    = q4_lds_take<q4a_top>(lds, (size_t) NG * Q4A_DRAFT_K);
    if (l16 == 0) {
        q4a_top * g = tab + (size_t) q4_group16(it) * Q4A_DRAFT_K;
        Q4_UNROLL
        for (int j = 0; j < Q4A_DRAFT_K; ++j) {
            g[j].v  = ov[j];
            g[j].id = oi[j];
        }
    }
    q4_sync(it);
    for (int step = 1; step < NG; step <<= 1) {
        const int nmerge = NG / (2 * step);
        for (int m = it.tid(); m < nmerge; m += NT) {
            q4a_top *       dst = tab + (size_t) (m * 2 * step) * Q4A_DRAFT_K;
            const q4a_top * src = dst + (size_t) step * Q4A_DRAFT_K;
            q4kf_top_merge(dst, src);
        }
        q4_sync(it);
    }
    if (it.tid() < Q4A_DRAFT_K) {
        out_part[(size_t) it.bx() * Q4A_DRAFT_K + it.tid()] = tab[it.tid()];
    }
}

template <int NT>
Q4_DEV void q4k_topk10_merge(const q4_item & it, unsigned char * lds, const q4a_top * part, q4a_top * out) {
    static_assert(NT == 256, "q4k_topk10_merge: NT = 256");
    constexpr int NB  = q4kf_topk10_blocks;
    constexpr int TOT = NB * Q4A_DRAFT_K;
    q4a_top *     tab = q4_lds_take<q4a_top>(lds, (size_t) TOT);
    for (int i = it.tid(); i < TOT; i += NT) {
        tab[i] = part[i];
    }
    q4_sync(it);
    for (int step = 1; step < NB; step <<= 1) {
        const int nmerge = NB / (2 * step);
        for (int m = it.tid(); m < nmerge; m += NT) {
            q4a_top *       dst = tab + (size_t) (m * 2 * step) * Q4A_DRAFT_K;
            const q4a_top * src = dst + (size_t) step * Q4A_DRAFT_K;
            q4kf_top_merge(dst, src);
        }
        q4_sync(it);
    }
    if (it.tid() < Q4A_DRAFT_K) {
        out[it.tid()] = tab[it.tid()];
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Fast 2-stage multi-row greedy argmax + non-finite check (bit-exact with host check_row + greedy argmax).

constexpr int    q4kf_argmax_blocks   = 32;
constexpr size_t q4kf_argmax_part_lds = (size_t) (256 / 16) * sizeof(q4a_argmax);
constexpr size_t q4kf_argmax_mrg_lds  = (size_t) q4kf_argmax_blocks * sizeof(q4a_argmax);

Q4_DEV bool q4kf_argmax_better(float av, int32_t ai, float bv, int32_t bi) {
    if (ai < 0) {
        return false;
    }
    if (bi < 0) {
        return true;
    }
    return av > bv || (av == bv && ai < bi);
}

template <int NT>
Q4_DEV void q4k_argmax_part(const q4_item & it, unsigned char * lds, const float * logits, int32_t n_rows, int32_t ld,
                            int32_t n, int32_t id_base, q4a_argmax * out_part) {
    static_assert(NT == 256, "q4k_argmax_part: NT = 256");
    const int r = it.by();
    if (r >= n_rows) {
        return;
    }
    constexpr int NB     = q4kf_argmax_blocks;
    constexpr int STRIDE = NB * NT;
    const float * row    = logits + (int64_t) r * (int64_t) ld;
    float         bv     = q4_neg_inf();
    int32_t       bi     = -1;
    uint32_t      bad    = 0u;
    for (int i = it.bx() * NT + it.tid(); i < n; i += STRIDE) {
        const float v = row[i];
        if (!(v == v) || v > 3.402823466e38f || v < -3.402823466e38f) {
            bad = 1u;
        } else {
            const int32_t gid = id_base + i;
            if (bi < 0 || v > bv || (v == bv && gid < bi)) {
                bv = v;
                bi = gid;
            }
        }
    }
    const int lb  = q4_lane(it) & ~15;
    const int l16 = q4_lane16(it);
    Q4_UNROLL
    for (int step = 8; step >= 1; step >>= 1) {
        const int      src  = lb + (l16 ^ step);
        const float    ov   = q4_shfl(it, bv, src);
        const int32_t  oi   = q4_shfl(it, bi, src);
        const int32_t  obad = q4_shfl(it, (int32_t) bad, src);
        bad |= (uint32_t) obad;
        if (q4kf_argmax_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    constexpr int NG = NT / 16;
    q4a_argmax * tab = q4_lds_take<q4a_argmax>(lds, (size_t) NG);
    if (l16 == 0) {
        q4a_argmax x;
        x.v                   = bv;
        x.id                  = bi;
        x.bad                 = bad;
        x.pad                 = 0u;
        tab[q4_group16(it)]   = x;
    }
    q4_sync(it);
    if (it.tid() == 0) {
        q4a_argmax acc = tab[0];
        for (int g = 1; g < NG; ++g) {
            acc.bad |= tab[g].bad;
            if (q4kf_argmax_better(tab[g].v, tab[g].id, acc.v, acc.id)) {
                acc.v  = tab[g].v;
                acc.id = tab[g].id;
            }
        }
        out_part[(size_t) r * NB + (size_t) it.bx()] = acc;
    }
}

template <int NT>
Q4_DEV void q4k_argmax_merge(const q4_item & it, unsigned char * lds, const q4a_argmax * part, int32_t n_rows,
                             q4a_argmax * out) {
    static_assert(NT == 256, "q4k_argmax_merge: NT = 256");
    const int r = it.by();
    if (r >= n_rows) {
        return;
    }
    constexpr int NB  = q4kf_argmax_blocks;
    q4a_argmax *  tab = q4_lds_take<q4a_argmax>(lds, (size_t) NB);
    if (it.tid() < NB) {
        tab[it.tid()] = part[(size_t) r * NB + (size_t) it.tid()];
    }
    q4_sync(it);
    if (it.tid() == 0) {
        q4a_argmax acc = tab[0];
        for (int b = 1; b < NB; ++b) {
            acc.bad |= tab[b].bad;
            if (q4kf_argmax_better(tab[b].v, tab[b].id, acc.v, acc.id)) {
                acc.v  = tab[b].v;
                acc.id = tab[b].id;
            }
        }
        out[r] = acc;
    }
}
