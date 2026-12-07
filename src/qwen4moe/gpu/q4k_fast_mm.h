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

constexpr size_t q4kf_bf16_gemm_lds    = (size_t) 2 * 2 * 64 * 40 * sizeof(uint16_t);            // 20480 bytes (BM=64, BN=64)
constexpr size_t q4kf_bf16_gemm32_lds  = (size_t) 2 * (32 + 64) * 40 * sizeof(uint16_t);         // 15360 bytes (BM=32, BN=64)
constexpr size_t q4kf_bf16_pair_lds    = (size_t) 2 * (64 + 32) * 40 * sizeof(uint16_t);         // 15360 bytes (BM=64, BN=32)
constexpr size_t q4kf_bf16_gemm256_lds = (size_t) 2 * (64 + 128) * 40 * sizeof(uint16_t);        // 30720 bytes (BM=64, BN=128)
constexpr size_t q4kf_hc_up_mix_lds     = (size_t) (64 * 264 + 2 * 64 * 40) * sizeof(uint16_t);   // 44032 bytes (128t)
constexpr size_t q4kf_hc_up_mix256_lds  = (size_t) 2 * (64 + 128) * 40 * sizeof(uint16_t);        // 30720 bytes (256t)
constexpr size_t q4kf_i8g128_gemm256_lds     = 34304u;  // 2*(64+128)*80 + 4*(64+128)*4 = 33792 -> 34304 B (BM=64,BN=128,BK=64)
constexpr size_t q4kf_i8g128_gemm_narrow_lds = 16384u;  // 2*(32+64)*80 + 2*(32+64)*4 = 16128 -> 16384 B (BM=32,BN=64,BK=64)
constexpr size_t q4kf_i8g128_gemm64x64_lds   = 21504u;  // 2*(64+64)*80 + 2*128*4 = 21504 B -> 4 CTAs/SM (BM=64,BN=64,BK=64)
constexpr size_t q4kf_i8g128_gemm128x32_lds  = 21760u;  // XOR 2*(128+32)*64 + 2*160*4 = 21760 B -> 4 CTAs/SM (BM=128,BN=32,BK=64)
constexpr size_t q4kf_i8g128_gemm128x64_lds  = 27648u;  // XOR 2*(128+64)*64 + 4*192*4 = 27648 B -> 2 CTAs/SM (BM=128,BN=64,BK=64)
constexpr size_t q4kf_i8g128_hc_up_lds       = 32768u;  // 2*(64+128)*80 + 2*(64+128)*4 = 32256 -> 32768 B
constexpr size_t q4kf_i8g128_hc_up_n256_lds  = 32000u;  // 64*256 + 2*64*80 + 64*64 + 320*4 = 32000 B (true 3 CTAs/SM on sm_86!)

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
    const int  m_base   = wm * (WM_TILES * 16);
    const int  n_base   = wn * 32;

    if (n_steps > 0) {
        load_w(0, 0);
        load_x(0, 0);
        if (any_cp) {
            q4_cp_async_commit();
        }
    }

    for (int step = 0; step < n_steps; ++step) {
        const int  st   = step & 1;
        const int  nxt  = st ^ 1;
        const bool more = step + 1 < n_steps;
        if (any_cp) {
            q4_cp_async_wait0();
        }
        q4_sync(it);

        if (more) {
            load_w(nxt, (step + 1) * BK);
            load_x(nxt, (step + 1) * BK);
            if (any_cp) {
                q4_cp_async_commit();
            }
        }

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
// Fast 8-warp (256-thread) 64x128x32 BF16 Tensor Core GEMM (30 KiB smem, 1 sync/step, 2x weight reuse).

template <int NT, uint32_t TYPE, bool X_BF16 = false>
Q4_DEV void q4k_gemm_bf16_tc256(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    static_assert(NT == 256 && TYPE == q4::T_BF16, "q4k_gemm_bf16_tc256: NT=256, BF16");
#if defined(Q4_CUDA_MMA_SM80)
    constexpr int BM = 64, BN = 128, BK = 32, STR = 40;
    const int     tid  = it.tid();
    const int     warp = tid >> 5;   // 0..7
    const int     lane = tid & 31;
    const int     wm   = warp & 1;   // 0..1 (32 rows each)
    const int     wn   = warp >> 1;  // 0..3 (32 tokens each)
    const int     n    = a.w.n_in;
    int           bx_s = it.bx();
    int           by_s = it.by();
    if (n > 1024) {
        // 2D L2 CTA swizzle (GM = 4): keeps larger W slabs L2-resident across all token blocks
        constexpr int GM     = 4;
        const int     n_bx   = it.nbx();
        const int     n_by   = it.nby();
        const int     lin    = it.by() * n_bx + it.bx();
        const int     grp_sz = GM * n_by;
        const int     grp    = lin / grp_sz;
        const int     rem    = lin - grp * grp_sz;
        const int     bx0    = grp * GM;
        const int     gm_eff = (bx0 + GM <= n_bx) ? GM : (n_bx - bx0);
        by_s                 = rem / gm_eff;
        bx_s                 = bx0 + (rem - by_s * gm_eff);
    }
    const int     r0   = bx_s * BM;
    const int     t0   = by_s * BN;

    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr) {
        return;
    }

    unsigned char * lp = lds;
    uint16_t *      ws = q4_lds_take<uint16_t>(lp, 2 * BM * STR);
    uint16_t *      xs = q4_lds_take<uint16_t>(lp, 2 * BN * STR);

    const bool      w_fast_cp = ((n & 7) == 0) && ((a.w.row_bytes & 15u) == 0u) && (((uintptr_t) base & 15u) == 0u);
    const uint8_t * x_bbase   = reinterpret_cast<const uint8_t *>(a.x);
    const bool      x_fast_cp = X_BF16 && a.cols == nullptr && ((n & 7) == 0) && ((a.ldx & 7) == 0) &&
                                (((uintptr_t) x_bbase & 15u) == 0u);
    const bool      x_fast_ld = !X_BF16 && ((a.ldx & 3) == 0) && (((uintptr_t) a.x & 15u) == 0u);

    auto load_w = [&](int st, int k0) {
        uint16_t * dst_base = ws + st * (BM * STR);
        if (w_fast_cp) {
            const int       rr   = tid >> 2;
            const int       vv   = tid & 3;
            const int       gr   = r0 + rr;
            const int       ki   = k0 + vv * 8;
            const bool      ok   = gr < a.w.n_out && ki < n;
            uint16_t *      dp   = dst_base + rr * STR + vv * 8;
            const uint8_t * gsrc = ok ? (base + (uint64_t) gr * a.w.row_bytes + (uint64_t) ki * 2u) : base;
            q4_cp_async16(dp, gsrc, ok ? 16 : 0);
            return;
        }
        const int  rr = tid >> 2;
        const int  vv = tid & 3;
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
                    const uint8_t * gsrc = ok ? (x_bbase + ((uint64_t) gt * (uint64_t) a.ldx + (uint64_t) ki) * 2u)
                                              : x_bbase;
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
                    q4_st_u4(dp, q4_u4{ q4_pack_bf16x2_fast(f0.x, f0.y), q4_pack_bf16x2_fast(f0.z, f0.w),
                                        q4_pack_bf16x2_fast(f1.x, f1.y), q4_pack_bf16x2_fast(f1.z, f1.w) });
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

    float c[2][4][4];
    Q4_UNROLL
    for (int mi = 0; mi < 2; ++mi) {
        Q4_UNROLL
        for (int nj = 0; nj < 4; ++nj) {
            c[mi][nj][0] = 0.0f; c[mi][nj][1] = 0.0f; c[mi][nj][2] = 0.0f; c[mi][nj][3] = 0.0f;
        }
    }

    const int  n_steps = (n + BK - 1) / BK;
    const bool any_cp  = w_fast_cp || x_fast_cp;
    const int  m_base  = wm * 32;
    const int  n_base  = wn * 32;

    if (n_steps > 0) {
        load_w(0, 0);
        load_x(0, 0);
        if (any_cp) {
            q4_cp_async_commit();
        }
    }

    for (int step = 0; step < n_steps; ++step) {
        const int  st   = step & 1;
        const int  nxt  = st ^ 1;
        const bool more = step + 1 < n_steps;
        if (any_cp) {
            q4_cp_async_wait0();
        }
        q4_sync(it);

        if (more) {
            load_w(nxt, (step + 1) * BK);
            load_x(nxt, (step + 1) * BK);
            if (any_cp) {
                q4_cp_async_commit();
            }
        }

        const uint16_t * w_cur = ws + st * (BM * STR);
        const uint16_t * x_cur = xs + st * (BN * STR);

        Q4_UNROLL
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 16;
            uint32_t  wa0[4], wa1[4], xb0[4], xb1[4];
            q4_ldmatrix4(wa0, &w_cur[(m_base + 0 + (lane & 15)) * STR + k_off + (lane >> 4) * 8]);
            q4_ldmatrix4(wa1, &w_cur[(m_base + 16 + (lane & 15)) * STR + k_off + (lane >> 4) * 8]);
            q4_ldmatrix4(xb0, &x_cur[(n_base + 0 + (lane & 15)) * STR + k_off + (lane >> 4) * 8]);
            q4_ldmatrix4(xb1, &x_cur[(n_base + 16 + (lane & 15)) * STR + k_off + (lane >> 4) * 8]);
            q4_mma_bf16_m16n8k16(c[0][0], wa0, xb0[0], xb0[2]);
            q4_mma_bf16_m16n8k16(c[0][1], wa0, xb0[1], xb0[3]);
            q4_mma_bf16_m16n8k16(c[0][2], wa0, xb1[0], xb1[2]);
            q4_mma_bf16_m16n8k16(c[0][3], wa0, xb1[1], xb1[3]);
            q4_mma_bf16_m16n8k16(c[1][0], wa1, xb0[0], xb0[2]);
            q4_mma_bf16_m16n8k16(c[1][1], wa1, xb0[1], xb0[3]);
            q4_mma_bf16_m16n8k16(c[1][2], wa1, xb1[0], xb1[2]);
            q4_mma_bf16_m16n8k16(c[1][3], wa1, xb1[1], xb1[3]);
        }
    }

    const int  g         = lane >> 2;
    const int  tr        = lane & 3;
    const bool fast_coal = a.cols == nullptr && a.y2 == nullptr && a.col_scale == nullptr &&
                           ((a.ldy & 3) == 0) && (((uintptr_t) a.y & 15u) == 0u) && (r0 + BM <= a.w.n_out) &&
                           (a.epi == q4_epi_none || a.epi == q4_epi_scale || a.epi == q4_epi_scale_silu_lo);
    if (fast_coal) {
        constexpr int EP_STR = BM + 4;  // 64 * 68 * 4 = 17408 B <= 30720 B
        float *       ep     = reinterpret_cast<float *>(lds);
        const int     n_pass = (t0 + 64 < a.T) ? 2 : 1;
        for (int pass = 0; pass < n_pass; ++pass) {
            q4_sync(it);
            if ((wn >> 1) == pass) {
                const int lb = (wn & 1) * 32;
                Q4_UNROLL
                for (int mi = 0; mi < 2; ++mi) {
                    const int rl = m_base + mi * 16 + g;
                    const int rh = rl + 8;
                    Q4_UNROLL
                    for (int nj = 0; nj < 4; ++nj) {
                        const int tl = lb + nj * 8 + 2 * tr;
                        const int th = tl + 1;
                        ep[tl * EP_STR + rl] = q4kf_apply_epi_fast(a, r0 + rl, c[mi][nj][0]);
                        ep[th * EP_STR + rl] = q4kf_apply_epi_fast(a, r0 + rl, c[mi][nj][1]);
                        ep[tl * EP_STR + rh] = q4kf_apply_epi_fast(a, r0 + rh, c[mi][nj][2]);
                        ep[th * EP_STR + rh] = q4kf_apply_epi_fast(a, r0 + rh, c[mi][nj][3]);
                    }
                }
            }
            q4_sync(it);
            constexpr int NV = BM / 4;  // 16
            Q4_UNROLL
            for (int e = tid; e < 64 * NV; e += NT) {
                const int tc = e / NV;
                const int rc = (e % NV) * 4;
                const int gt = t0 + pass * 64 + tc;
                if (gt < a.T) {
                    q4_st_f4(a.y + (int64_t) gt * a.ldy + (r0 + rc), q4_ld_f4(&ep[tc * EP_STR + rc]));
                }
            }
        }
        return;
    }

    Q4_UNROLL
    for (int mi = 0; mi < 2; ++mi) {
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
// Fast 8-warp (256-thread) 64x128x32 fused HC up-projection + sigmoid-gated stream mix (30 KiB smem, 1 sync/step).

template <int NT, bool X_BF16 = false>
Q4_DEV void q4k_hc_up_mix_tc256(const q4_item & it, unsigned char * lds, const q4a_hc_up_mix & a) {
    static_assert(NT == 256, "q4k_hc_up_mix_tc256: NT=256");
#if defined(Q4_CUDA_MMA_SM80)
    constexpr int BM = 64, BN = 128, BK = 32, STR = 40;
    const int     tid  = it.tid();
    const int     warp = tid >> 5;   // 0..7
    const int     lane = tid & 31;
    const int     wm   = warp & 1;   // 0..1 (32 E-rows)
    const int     wn   = warp >> 1;  // 0..3 (32 tokens)
    const int     e0   = it.bx() * BM;
    const int     t0   = it.by() * BN;
    const int     n_lo = a.n_lo;
    const int     E    = a.E;
    const int     hc   = a.hc;

    const uint8_t * base = q4d_expert(a.up, 0);
    if (base == nullptr) {
        return;
    }

    unsigned char * lp = lds;
    uint16_t *      ws = q4_lds_take<uint16_t>(lp, 2 * BM * STR);  // 10240 B
    uint16_t *      xs = q4_lds_take<uint16_t>(lp, 2 * BN * STR);  // 20480 B

    const bool w_fast_cp = ((n_lo & 7) == 0) && ((a.up.row_bytes & 15u) == 0u) && (((uintptr_t) base & 15u) == 0u);
    const bool lo_fast   = ((n_lo & 7) == 0) && (((uintptr_t) a.lo & 15u) == 0u);

    auto load_w = [&](int st, int row_off, int k0) {
        uint16_t * dst_base = ws + st * (BM * STR);
        const int  rr       = tid >> 2;
        const int  vv       = tid & 3;
        const int  gr       = row_off + rr;
        const int  ki       = k0 + vv * 8;
        uint16_t * dp       = dst_base + rr * STR + vv * 8;
        if (w_fast_cp) {
            const bool      ok   = (e0 + rr) < E && ki < n_lo;
            const uint8_t * gsrc = ok ? (base + (uint64_t) gr * a.up.row_bytes + (uint64_t) ki * 2u) : base;
            q4_cp_async16(dp, gsrc, ok ? 16 : 0);
            q4_cp_async_commit();
            return;
        }
        if ((e0 + rr) < E && ki < n_lo) {
            const uint16_t * sr = reinterpret_cast<const uint16_t *>(base + (uint64_t) gr * a.up.row_bytes);
            for (int j = 0; j < 8; ++j) {
                dp[j] = (ki + j < n_lo) ? sr[ki + j] : 0u;
            }
        } else {
            q4_st_u4(dp, q4_u4{ 0u, 0u, 0u, 0u });
        }
    };

    auto load_lo = [&](int st, int k0) {
        uint16_t * dst_base = xs + st * (BN * STR);
        Q4_UNROLL
        for (int e = tid; e < BN * (BK / 8); e += NT) {
            const int  cc = e >> 2;
            const int  vv = e & 3;
            const int  gt = t0 + cc;
            const int  ki = k0 + vv * 8;
            uint16_t * dp = dst_base + cc * STR + vv * 8;
            if (gt < a.T && ki + 8 <= n_lo && lo_fast) {
                const float * sr = a.lo + (int64_t) gt * n_lo + ki;
                const q4_f4   f0 = q4_ld_f4(sr);
                const q4_f4   f1 = q4_ld_f4(sr + 4);
                q4_st_u4(dp, q4_u4{ q4_pack_bf16x2_fast(f0.x, f0.y), q4_pack_bf16x2_fast(f0.z, f0.w),
                                    q4_pack_bf16x2_fast(f1.x, f1.y), q4_pack_bf16x2_fast(f1.z, f1.w) });
            } else if (gt < a.T && ki < n_lo) {
                const float * sr = a.lo + (int64_t) gt * n_lo;
                for (int j = 0; j < 8; ++j) {
                    dp[j] = (ki + j < n_lo) ? q4_f32_to_bf16(sr[ki + j]) : 0u;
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
            out[mi][nj][0] = 0.0f; out[mi][nj][1] = 0.0f; out[mi][nj][2] = 0.0f; out[mi][nj][3] = 0.0f;
        }
    }

    const int        n_steps = (n_lo + BK - 1) / BK;
    const int        m_base  = wm * 32;
    const int        n_base  = wn * 32;
    const int        g       = lane >> 2;
    const int        tr      = lane & 3;
    const int64_t    D       = (int64_t) hc * (int64_t) E;
    const float *    xn_f    = reinterpret_cast<const float *>(a.xn);
    const uint16_t * xn_b    = reinterpret_cast<const uint16_t *>(a.xn);
    const bool       xn_fast = X_BF16 && ((E & 7) == 0) && (((uintptr_t) xn_b & 15u) == 0u);

    for (int s = 0; s < hc; ++s) {
        const int row_off = s * E + e0;
        float     c[2][4][4];
        Q4_UNROLL
        for (int mi = 0; mi < 2; ++mi) {
            Q4_UNROLL
            for (int nj = 0; nj < 4; ++nj) {
                c[mi][nj][0] = 0.0f; c[mi][nj][1] = 0.0f; c[mi][nj][2] = 0.0f; c[mi][nj][3] = 0.0f;
            }
        }
        if (s > 0) {
            q4_sync(it);
        }
        if (n_steps > 0) {
            load_w(0, row_off, 0);
            load_lo(0, 0);
        }
        for (int step = 0; step < n_steps; ++step) {
            const int  st   = step & 1;
            const int  nxt  = st ^ 1;
            const bool more = step + 1 < n_steps;
            if (w_fast_cp) {
                q4_cp_async_wait0();
            }
            q4_sync(it);

            if (more) {
                load_w(nxt, row_off, (step + 1) * BK);
                load_lo(nxt, (step + 1) * BK);
            }

            const uint16_t * w_cur = ws + st * (BM * STR);
            const uint16_t * x_cur = xs + st * (BN * STR);
            Q4_UNROLL
            for (int ks = 0; ks < 2; ++ks) {
                const int k_off = ks * 16;
                uint32_t  wa0[4], wa1[4], xb0[4], xb1[4];
                q4_ldmatrix4(wa0, &w_cur[(m_base + 0 + (lane & 15)) * STR + k_off + (lane >> 4) * 8]);
                q4_ldmatrix4(wa1, &w_cur[(m_base + 16 + (lane & 15)) * STR + k_off + (lane >> 4) * 8]);
                q4_ldmatrix4(xb0, &x_cur[(n_base + 0 + (lane & 15)) * STR + k_off + (lane >> 4) * 8]);
                q4_ldmatrix4(xb1, &x_cur[(n_base + 16 + (lane & 15)) * STR + k_off + (lane >> 4) * 8]);
                q4_mma_bf16_m16n8k16(c[0][0], wa0, xb0[0], xb0[2]);
                q4_mma_bf16_m16n8k16(c[0][1], wa0, xb0[1], xb0[3]);
                q4_mma_bf16_m16n8k16(c[0][2], wa0, xb1[0], xb1[2]);
                q4_mma_bf16_m16n8k16(c[0][3], wa0, xb1[1], xb1[3]);
                q4_mma_bf16_m16n8k16(c[1][0], wa1, xb0[0], xb0[2]);
                q4_mma_bf16_m16n8k16(c[1][1], wa1, xb0[1], xb0[3]);
                q4_mma_bf16_m16n8k16(c[1][2], wa1, xb1[0], xb1[2]);
                q4_mma_bf16_m16n8k16(c[1][3], wa1, xb1[1], xb1[3]);
            }
        }

        const int64_t s_off = (int64_t) s * E;
        if (xn_fast) {
            q4_sync(it);
            constexpr int XN_STR = 72;
            uint16_t *    xn_s   = xs;  // 128 * 72 * 2 = 18432 B <= 20480 B xs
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
                        out[mi][nj][0]    = q4_fma(X_BF16 ? q4_bf16_to_f32(xn_b[idx]) : xn_f[idx], q4_sigmoid_fast(c[mi][nj][0]), out[mi][nj][0]);
                    }
                    if (r_lo < E && t_hi < a.T) {
                        const int64_t idx = (int64_t) t_hi * D + s_off + r_lo;
                        out[mi][nj][1]    = q4_fma(X_BF16 ? q4_bf16_to_f32(xn_b[idx]) : xn_f[idx], q4_sigmoid_fast(c[mi][nj][1]), out[mi][nj][1]);
                    }
                    if (r_hi < E && t_lo < a.T) {
                        const int64_t idx = (int64_t) t_lo * D + s_off + r_hi;
                        out[mi][nj][2]    = q4_fma(X_BF16 ? q4_bf16_to_f32(xn_b[idx]) : xn_f[idx], q4_sigmoid_fast(c[mi][nj][2]), out[mi][nj][2]);
                    }
                    if (r_hi < E && t_hi < a.T) {
                        const int64_t idx = (int64_t) t_hi * D + s_off + r_hi;
                        out[mi][nj][3]    = q4_fma(X_BF16 ? q4_bf16_to_f32(xn_b[idx]) : xn_f[idx], q4_sigmoid_fast(c[mi][nj][3]), out[mi][nj][3]);
                    }
                }
            }
        }
    }

    constexpr int EP_STR    = BM + 4;  // 64 * 68 * 4 = 17408 B <= 30720 B
    float *       ep        = reinterpret_cast<float *>(lds);
    const bool    fast_coal = ((E & 3) == 0) && (((uintptr_t) a.y & 15u) == 0u) && (e0 + BM <= E);
    const int     n_pass    = (t0 + 64 < a.T) ? 2 : 1;
    for (int pass = 0; pass < n_pass; ++pass) {
        q4_sync(it);
        if ((wn >> 1) == pass) {
            const int lb = (wn & 1) * 32;
            Q4_UNROLL
            for (int mi = 0; mi < 2; ++mi) {
                const int rl = m_base + mi * 16 + g;
                const int rh = rl + 8;
                Q4_UNROLL
                for (int nj = 0; nj < 4; ++nj) {
                    const int tl = lb + nj * 8 + 2 * tr;
                    const int th = tl + 1;
                    ep[tl * EP_STR + rl] = out[mi][nj][0] * a.alpha;
                    ep[th * EP_STR + rl] = out[mi][nj][1] * a.alpha;
                    ep[tl * EP_STR + rh] = out[mi][nj][2] * a.alpha;
                    ep[th * EP_STR + rh] = out[mi][nj][3] * a.alpha;
                }
            }
        }
        q4_sync(it);
        if (fast_coal) {
            constexpr int NV = BM / 4;
            Q4_UNROLL
            for (int idx = tid; idx < 64 * NV; idx += NT) {
                const int tc = idx / NV;
                const int rc = (idx % NV) * 4;
                const int gt = t0 + pass * 64 + tc;
                if (gt < a.T) {
                    q4_st_f4(a.y + (int64_t) gt * E + (e0 + rc), q4_ld_f4(&ep[tc * EP_STR + rc]));
                }
            }
        } else {
            for (int idx = tid; idx < 64 * BM; idx += NT) {
                const int tc = idx / BM;
                const int rc = idx % BM;
                const int gt = t0 + pass * 64 + tc;
                const int ge = e0 + rc;
                if (gt < a.T && ge < E) {
                    a.y[(int64_t) gt * E + ge] = ep[tc * EP_STR + rc];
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

Q4_DEV uint64_t q4kf_i8g128_rb(int64_t n_in) {
    return (uint64_t) (((n_in + (n_in >> 7) * 4) + 15) & ~int64_t(15));
}

Q4_DEV int32_t q4kf_f32_to_i8_sym(float x) {
#if defined(Q4_GPU_CUDA)
    int32_t q = __float2int_rn(x);
#else
    int32_t q = (int32_t) (x >= 0.0f ? (x + 0.5f) : (x - 0.5f));
#endif
    if (q > 127) {
        q = 127;
    }
    if (q < -127) {
        q = -127;
    }
    return q;
}

Q4_DEV uint32_t q4kf_pack_i8x4(float a, float b, float c, float d) {
    return ((uint32_t) (uint8_t) (int8_t) q4kf_f32_to_i8_sym(a)) |
           (((uint32_t) (uint8_t) (int8_t) q4kf_f32_to_i8_sym(b)) << 8) |
           (((uint32_t) (uint8_t) (int8_t) q4kf_f32_to_i8_sym(c)) << 16) |
           (((uint32_t) (uint8_t) (int8_t) q4kf_f32_to_i8_sym(d)) << 24);
}

// Fused HC combine (optional when blk != nullptr) + next-layer RMSNorm -> BF16 (0), T_I8G128 (1), or F32 (2)
// (+ optional fused next_inj [4, hc*E] BF16).
// 1 CTA per token (NT = 256, lds = 256 B): reads blk once per token instead of hc times, updates res in-place,
// writes B_XN, and optionally computes next_inj_out[tok][0..3] while normed streams are in registers.
template <int NT, int OUT_MODE = 0, bool INJ_I8 = false, int RES_MODE = 0>
Q4_DEV void q4k_hc_combine_norm_bf16(const q4_item & it, unsigned char * lds, const float * blk, const float * inj,
                                     float * res, const q4a_norm & na, int32_t hc, const uint8_t * next_inj_w,
                                     uint64_t next_inj_rb, float * next_inj_out, float next_inj_alpha) {
    static_assert(NT == 256 && OUT_MODE >= 0 && OUT_MODE <= 2 && RES_MODE >= 0 && RES_MODE <= 3,
                  "q4k_hc_combine_norm_bf16: NT = 256");
    const int tok = it.bx();
    const int T   = na.rows / hc;
    if (tok >= T) {
        return;
    }
    const int     tid      = it.tid();
    const int     E        = na.n;
    const bool    do_comb  = (blk != nullptr && inj != nullptr);
    const float * bp       = do_comb ? (blk + (int64_t) tok * E) : nullptr;
    const bool    do_inj   = (RES_MODE != 3) && (next_inj_w != nullptr && next_inj_out != nullptr && hc == 4);
    const bool    reg8     = (E == 2048) && (hc == 4) && (!do_comb || (((uintptr_t) bp & 15u) == 0u)) &&
                             (((uintptr_t) res & 15u) == 0u) && (((uintptr_t) na.y & 15u) == 0u) &&
                             (na.w == nullptr || (((uintptr_t) na.w & 15u) == 0u)) &&
                             (!do_inj || (((next_inj_rb & 15u) == 0u) && (((uintptr_t) next_inj_w & 15u) == 0u)));
    if (reg8) {
        const int   i  = tid * 8;
        const q4_f4 b0 = do_comb ? q4_ld_f4(bp + i) : q4_f4{ 0.0f, 0.0f, 0.0f, 0.0f };
        const q4_f4 b1 = do_comb ? q4_ld_f4(bp + i + 4) : q4_f4{ 0.0f, 0.0f, 0.0f, 0.0f };
        float       ia0 = 0.0f, ia1 = 0.0f, ia2 = 0.0f, ia3 = 0.0f;
        uint8_t *   xrow = nullptr;
        float *     xsc  = nullptr;
        if constexpr (OUT_MODE == 1 && RES_MODE != 3) {
            const uint64_t rb = q4kf_i8g128_rb(8192);
            xrow              = reinterpret_cast<uint8_t *>(na.y) + (uint64_t) tok * rb;
            xsc               = reinterpret_cast<float *>(xrow + 8192u);
        }
        Q4_UNROLL
        for (int s = 0; s < 4; ++s) {
            const int     r  = tok * 4 + s;
            float *       rp = res + (int64_t) r * 2048;
            q4_f4         v0, v1;
            if constexpr (RES_MODE == 0) {
                const q4_f4 c0 = q4_ld_f4(rp + i);
                const q4_f4 c1 = q4_ld_f4(rp + i + 4);
                v0             = c0;
                v1             = c1;
                if (do_comb) {
                    const float w_inj = q4_sigmoid_fast(inj[r]) * 2.0f;
                    v0 = q4_f4{ q4_fma(b0.x, w_inj, c0.x), q4_fma(b0.y, w_inj, c0.y), q4_fma(b0.z, w_inj, c0.z),
                                q4_fma(b0.w, w_inj, c0.w) };
                    v1 = q4_f4{ q4_fma(b1.x, w_inj, c1.x), q4_fma(b1.y, w_inj, c1.y), q4_fma(b1.z, w_inj, c1.z),
                                q4_fma(b1.w, w_inj, c1.w) };
                    q4_st_f4(rp + i, v0);
                    q4_st_f4(rp + i + 4, v1);
                }
            } else if constexpr (RES_MODE == 1) {
                // FP32 -> BF16 in-place within stream s's 8 KiB slot ([0..4 KiB)); barrier prevents intra-CTA WAR hazard
                const q4_f4 c0 = q4_ld_f4(rp + i);
                const q4_f4 c1 = q4_ld_f4(rp + i + 4);
                q4_sync(it);
                v0 = c0;
                v1 = c1;
                if (do_comb) {
                    const float w_inj = q4_sigmoid_fast(inj[r]) * 2.0f;
                    v0 = q4_f4{ q4_fma(b0.x, w_inj, c0.x), q4_fma(b0.y, w_inj, c0.y), q4_fma(b0.z, w_inj, c0.z),
                                q4_fma(b0.w, w_inj, c0.w) };
                    v1 = q4_f4{ q4_fma(b1.x, w_inj, c1.x), q4_fma(b1.y, w_inj, c1.y), q4_fma(b1.z, w_inj, c1.z),
                                q4_fma(b1.w, w_inj, c1.w) };
                }
                q4_st_u4(reinterpret_cast<uint16_t *>(rp) + i,
                         q4_u4{ q4_pack_bf16x2_fast(v0.x, v0.y), q4_pack_bf16x2_fast(v0.z, v0.w),
                                q4_pack_bf16x2_fast(v1.x, v1.y), q4_pack_bf16x2_fast(v1.z, v1.w) });
            } else if constexpr (RES_MODE == 2) {
                // BF16 -> BF16 in-place (exact same 16 B address per thread -> 0 barrier, 2x less DRAM traffic!)
                uint16_t *  rp16 = reinterpret_cast<uint16_t *>(rp);
                const q4_u4 cu   = q4_ld_u4(rp16 + i);
                const q4_f4 c0{ q4_bf16_lo(cu.x), q4_bf16_hi(cu.x), q4_bf16_lo(cu.y), q4_bf16_hi(cu.y) };
                const q4_f4 c1{ q4_bf16_lo(cu.z), q4_bf16_hi(cu.z), q4_bf16_lo(cu.w), q4_bf16_hi(cu.w) };
                v0 = c0;
                v1 = c1;
                if (do_comb) {
                    const float w_inj = q4_sigmoid_fast(inj[r]) * 2.0f;
                    v0 = q4_f4{ q4_fma(b0.x, w_inj, c0.x), q4_fma(b0.y, w_inj, c0.y), q4_fma(b0.z, w_inj, c0.z),
                                q4_fma(b0.w, w_inj, c0.w) };
                    v1 = q4_f4{ q4_fma(b1.x, w_inj, c1.x), q4_fma(b1.y, w_inj, c1.y), q4_fma(b1.z, w_inj, c1.z),
                                q4_fma(b1.w, w_inj, c1.w) };
                    q4_st_u4(rp16 + i, q4_u4{ q4_pack_bf16x2_fast(v0.x, v0.y), q4_pack_bf16x2_fast(v0.z, v0.w),
                                              q4_pack_bf16x2_fast(v1.x, v1.y), q4_pack_bf16x2_fast(v1.z, v1.w) });
                }
            } else {
                // RES_MODE == 3: final BF16 -> FP32 combine-only (restores exact FP32 B_RES for head/MTP/last_h)
                uint16_t *  rp16 = reinterpret_cast<uint16_t *>(rp);
                const q4_u4 cu   = q4_ld_u4(rp16 + i);
                const q4_f4 c0{ q4_bf16_lo(cu.x), q4_bf16_hi(cu.x), q4_bf16_lo(cu.y), q4_bf16_hi(cu.y) };
                const q4_f4 c1{ q4_bf16_lo(cu.z), q4_bf16_hi(cu.z), q4_bf16_lo(cu.w), q4_bf16_hi(cu.w) };
                q4_sync(it);
                v0 = c0;
                v1 = c1;
                if (do_comb) {
                    const float w_inj = q4_sigmoid_fast(inj[r]) * 2.0f;
                    v0 = q4_f4{ q4_fma(b0.x, w_inj, c0.x), q4_fma(b0.y, w_inj, c0.y), q4_fma(b0.z, w_inj, c0.z),
                                q4_fma(b0.w, w_inj, c0.w) };
                    v1 = q4_f4{ q4_fma(b1.x, w_inj, c1.x), q4_fma(b1.y, w_inj, c1.y), q4_fma(b1.z, w_inj, c1.z),
                                q4_fma(b1.w, w_inj, c1.w) };
                }
                q4_st_f4(rp + i, v0);
                q4_st_f4(rp + i + 4, v1);
                continue;
            }
            const float * wr = na.w != nullptr ? (na.w + (int64_t) (r % na.w_groups) * 2048) : nullptr;
            float ss = q4_fma(v0.x, v0.x, 0.0f);
            ss       = q4_fma(v0.y, v0.y, ss);
            ss       = q4_fma(v0.z, v0.z, ss);
            ss       = q4_fma(v0.w, v0.w, ss);
            ss       = q4_fma(v1.x, v1.x, ss);
            ss       = q4_fma(v1.y, v1.y, ss);
            ss       = q4_fma(v1.z, v1.z, ss);
            ss       = q4_fma(v1.w, v1.w, ss);
            const float total = q4kf_row_sum<NT, 1>(it, ss, reinterpret_cast<float *>(lds));
            const float scale = q4_rsqrtf_fast(total / 2048.0f + na.eps) * na.post;
            v0.x *= scale; v0.y *= scale; v0.z *= scale; v0.w *= scale;
            v1.x *= scale; v1.y *= scale; v1.z *= scale; v1.w *= scale;
            if (wr != nullptr) {
                const q4_f4 w0 = q4_ld_f4(wr + i);
                const q4_f4 w1 = q4_ld_f4(wr + i + 4);
                v0.x *= w0.x; v0.y *= w0.y; v0.z *= w0.z; v0.w *= w0.w;
                v1.x *= w1.x; v1.y *= w1.y; v1.z *= w1.z; v1.w *= w1.w;
            }
            uint32_t q0_i8 = 0u, q1_i8 = 0u;
            float    sc_i8 = 0.0f;
            if constexpr (OUT_MODE == 1) {
                auto ab = [](float x) -> float { return x < 0.0f ? -x : x; };
                float am = ab(v0.x);
                float t1 = ab(v0.y); if (t1 > am) am = t1;
                t1 = ab(v0.z); if (t1 > am) am = t1;
                t1 = ab(v0.w); if (t1 > am) am = t1;
                t1 = ab(v1.x); if (t1 > am) am = t1;
                t1 = ab(v1.y); if (t1 > am) am = t1;
                t1 = ab(v1.z); if (t1 > am) am = t1;
                t1 = ab(v1.w); if (t1 > am) am = t1;
                Q4_UNROLL
                for (int d = 8; d >= 1; d >>= 1) {
                    const float o = q4_shfl_xor(it, am, d);
                    if (o > am) am = o;
                }
                const float sc  = am > 0.0f ? (am / 127.0f) : 0.0f;
                const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
                sc_i8           = sc;
                q0_i8           = q4kf_pack_i8x4(v0.x * inv, v0.y * inv, v0.z * inv, v0.w * inv);
                q1_i8           = q4kf_pack_i8x4(v1.x * inv, v1.y * inv, v1.z * inv, v1.w * inv);
                uint32_t * dp   = reinterpret_cast<uint32_t *>(xrow + (size_t) s * 2048u + (size_t) i);
                dp[0]           = q0_i8;
                dp[1]           = q1_i8;
                if ((tid & 15) == 0) {
                    xsc[s * 16 + (tid >> 4)] = sc;
                }
            } else if constexpr (OUT_MODE == 2) {
                float * yf = na.y + (int64_t) r * na.ldy;
                q4_st_f4(yf + i, v0);
                q4_st_f4(yf + i + 4, v1);
            } else {
                uint16_t *  yb = reinterpret_cast<uint16_t *>(na.y) + (int64_t) r * na.ldy;
                const q4_u4 pk{ q4_pack_bf16x2_fast(v0.x, v0.y), q4_pack_bf16x2_fast(v0.z, v0.w),
                                q4_pack_bf16x2_fast(v1.x, v1.y), q4_pack_bf16x2_fast(v1.z, v1.w) };
                q4_st_u4(yb + i, pk);
            }
            if (do_inj) {
                if constexpr (OUT_MODE == 1 && INJ_I8) {
                    const uint64_t off_b = (uint64_t) (s * 2048 + i);
                    const int      grp   = s * 16 + (tid >> 4);
                    auto           dot   = [&](const uint8_t * p, float acc) -> float {
                        const q4_u2 w  = q4_ldg_u2(p + off_b);
                        const float sw = q4_ldg_f32(reinterpret_cast<const float *>(p + 8192u) + grp);
                        int         d  = q4_dp4a((int) w.x, (int) q0_i8, 0);
                        d              = q4_dp4a((int) w.y, (int) q1_i8, d);
                        return q4_fma((float) d, sc_i8 * sw, acc);
                    };
                    ia0 = dot(next_inj_w + 0u * next_inj_rb, ia0);
                    ia1 = dot(next_inj_w + 1u * next_inj_rb, ia1);
                    ia2 = dot(next_inj_w + 2u * next_inj_rb, ia2);
                    ia3 = dot(next_inj_w + 3u * next_inj_rb, ia3);
                } else {
                    const uint64_t off = (uint64_t) (s * 2048 + i) * 2u;
                    auto           dot = [&](const uint8_t * p, float acc) -> float {
                        const q4_u4 w = q4_ldg_u4(p + off);
                        acc = q4_fma(q4_bf16_lo(w.x), v0.x, acc);
                        acc = q4_fma(q4_bf16_hi(w.x), v0.y, acc);
                        acc = q4_fma(q4_bf16_lo(w.y), v0.z, acc);
                        acc = q4_fma(q4_bf16_hi(w.y), v0.w, acc);
                        acc = q4_fma(q4_bf16_lo(w.z), v1.x, acc);
                        acc = q4_fma(q4_bf16_hi(w.z), v1.y, acc);
                        acc = q4_fma(q4_bf16_lo(w.w), v1.z, acc);
                        acc = q4_fma(q4_bf16_hi(w.w), v1.w, acc);
                        return acc;
                    };
                    ia0 = dot(next_inj_w + 0u * next_inj_rb, ia0);
                    ia1 = dot(next_inj_w + 1u * next_inj_rb, ia1);
                    ia2 = dot(next_inj_w + 2u * next_inj_rb, ia2);
                    ia3 = dot(next_inj_w + 3u * next_inj_rb, ia3);
                }
            }
        }
        if (do_inj) {
            constexpr int NW   = NT / Q4_WARP;
            const int     w    = q4_warp_id(it);
            const int     lane = q4_lane(it);
            float *       red  = reinterpret_cast<float *>(lds);  // [4 * NW] <= 32 floats = 128 B
            ia0                = q4_warp_sum_fast(it, ia0);
            ia1                = q4_warp_sum_fast(it, ia1);
            ia2                = q4_warp_sum_fast(it, ia2);
            ia3                = q4_warp_sum_fast(it, ia3);
            if (lane == 0) {
                red[0 * NW + w] = ia0;
                red[1 * NW + w] = ia1;
                red[2 * NW + w] = ia2;
                red[3 * NW + w] = ia3;
            }
            q4_sync(it);
            if (tid < 4) {
                float s = 0.0f;
                Q4_UNROLL
                for (int ww = 0; ww < NW; ++ww) {
                    s = s + red[tid * NW + ww];
                }
                next_inj_out[(int64_t) tok * 4 + tid] = s * next_inj_alpha;
            }
        }
        return;
    }
    if constexpr (OUT_MODE != 1) {
    float ia[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int s = 0; s < hc; ++s) {
        const int     r     = tok * hc + s;
        float *       rp    = res + (int64_t) r * E;
        const float * wr    = na.w != nullptr ? (na.w + (int64_t) (r % na.w_groups) * E) : nullptr;
        uint16_t *    yb    = reinterpret_cast<uint16_t *>(na.y) + (int64_t) r * na.ldy;
        float *       yf    = na.y + (int64_t) r * na.ldy;
        float         ss    = 0.0f;
        if (do_comb) {
            const float w_inj = q4_sigmoid_fast(inj[r]) * 2.0f;
            for (int i = tid; i < E; i += NT) {
                const float v = q4_fma(bp[i], w_inj, rp[i]);
                rp[i]         = v;
                ss            = q4_fma(v, v, ss);
            }
        } else {
            for (int i = tid; i < E; i += NT) {
                const float v = rp[i];
                ss            = q4_fma(v, v, ss);
            }
        }
        const float total = q4kf_row_sum<NT, 1>(it, ss, reinterpret_cast<float *>(lds));
        const float scale = q4_rsqrtf_fast(total / (float) E + na.eps) * na.post;
        for (int i = tid; i < E; i += NT) {
            float v = rp[i] * scale;
            if (wr != nullptr) {
                v = v * wr[i];
            }
            if constexpr (OUT_MODE == 2) {
                yf[i] = v;
            } else {
                yb[i] = q4_f32_to_bf16(v);
            }
            if (do_inj) {
                const int kk = s * E + i;
                for (int oj = 0; oj < 4; ++oj) {
                    const uint16_t * wi = reinterpret_cast<const uint16_t *>(next_inj_w + (uint64_t) oj * next_inj_rb);
                    ia[oj]              = q4_fma(q4_bf16_to_f32(wi[kk]), v, ia[oj]);
                }
            }
        }
    }
    if (do_inj) {
        constexpr int NW   = NT / Q4_WARP;
        const int     w    = q4_warp_id(it);
        const int     lane = q4_lane(it);
        float *       red  = reinterpret_cast<float *>(lds);
        Q4_UNROLL
        for (int oj = 0; oj < 4; ++oj) {
            const float vs = q4_warp_sum_fast(it, ia[oj]);
            if (lane == 0) {
                red[oj * NW + w] = vs;
            }
        }
        q4_sync(it);
        if (tid < 4) {
            float s = 0.0f;
            Q4_UNROLL
            for (int ww = 0; ww < NW; ++ww) {
                s = s + red[tid * NW + ww];
            }
            next_inj_out[(int64_t) tok * 4 + tid] = s * next_inj_alpha;
        }
    }
    }
}

// 4-stream parallel HC combine (optional) + RMSNorm -> T_I8G128 for decode (T <= 8, E == 2048, hc == 4).
// Grid dim3(T, 4, 1), NT = 256, lds = 64 B: 4x more CTAs than 1-CTA/token, 1 barrier instead of 4, zero next_inj reads
// (next_inj is fused into hc_down via dp4a_multi).
template <int NT>
Q4_DEV void q4k_hc_combine_norm_i8_4s(const q4_item & it, unsigned char * lds, const float * blk, const float * inj,
                                      float * res, const q4a_norm & na) {
    static_assert(NT == 256, "q4k_hc_combine_norm_i8_4s: NT = 256");
    const int tok = it.bx();
    const int s   = it.by();
    const int T   = na.rows >> 2;
    if (tok >= T || s >= 4) {
        return;
    }
    const int     tid = it.tid();
    const int     i   = tid * 8;
    const int     r   = tok * 4 + s;
    float *       rp  = res + (int64_t) r * 2048;
    const float * wr  = na.w != nullptr ? (na.w + (int64_t) (r % na.w_groups) * 2048) : nullptr;
    q4_f4         v0  = q4_ld_f4(rp + i);
    q4_f4         v1  = q4_ld_f4(rp + i + 4);
    if (blk != nullptr && inj != nullptr) {
        const float * bp    = blk + (int64_t) tok * 2048;
        const q4_f4   b0    = q4_ld_f4(bp + i);
        const q4_f4   b1    = q4_ld_f4(bp + i + 4);
        const float   w_inj = q4_sigmoid_fast(inj[r]) * 2.0f;
        v0 = q4_f4{ q4_fma(b0.x, w_inj, v0.x), q4_fma(b0.y, w_inj, v0.y), q4_fma(b0.z, w_inj, v0.z),
                    q4_fma(b0.w, w_inj, v0.w) };
        v1 = q4_f4{ q4_fma(b1.x, w_inj, v1.x), q4_fma(b1.y, w_inj, v1.y), q4_fma(b1.z, w_inj, v1.z),
                    q4_fma(b1.w, w_inj, v1.w) };
        q4_st_f4(rp + i, v0);
        q4_st_f4(rp + i + 4, v1);
    }
    float ss = q4_fma(v0.x, v0.x, 0.0f);
    ss       = q4_fma(v0.y, v0.y, ss);
    ss       = q4_fma(v0.z, v0.z, ss);
    ss       = q4_fma(v0.w, v0.w, ss);
    ss       = q4_fma(v1.x, v1.x, ss);
    ss       = q4_fma(v1.y, v1.y, ss);
    ss       = q4_fma(v1.z, v1.z, ss);
    ss       = q4_fma(v1.w, v1.w, ss);
    const float total = q4kf_row_sum<NT, 1>(it, ss, reinterpret_cast<float *>(lds));
    const float scale = q4_rsqrtf_fast(total / 2048.0f + na.eps) * na.post;
    v0.x *= scale; v0.y *= scale; v0.z *= scale; v0.w *= scale;
    v1.x *= scale; v1.y *= scale; v1.z *= scale; v1.w *= scale;
    if (wr != nullptr) {
        const q4_f4 w0 = q4_ld_f4(wr + i);
        const q4_f4 w1 = q4_ld_f4(wr + i + 4);
        v0.x *= w0.x; v0.y *= w0.y; v0.z *= w0.z; v0.w *= w0.w;
        v1.x *= w1.x; v1.y *= w1.y; v1.z *= w1.z; v1.w *= w1.w;
    }
    auto  ab = [](float x) -> float { return x < 0.0f ? -x : x; };
    float am = ab(v0.x);
    float t1 = ab(v0.y); if (t1 > am) am = t1;
    t1 = ab(v0.z); if (t1 > am) am = t1;
    t1 = ab(v0.w); if (t1 > am) am = t1;
    t1 = ab(v1.x); if (t1 > am) am = t1;
    t1 = ab(v1.y); if (t1 > am) am = t1;
    t1 = ab(v1.z); if (t1 > am) am = t1;
    t1 = ab(v1.w); if (t1 > am) am = t1;
    Q4_UNROLL
    for (int d = 8; d >= 1; d >>= 1) {
        const float o = q4_shfl_xor(it, am, d);
        if (o > am) am = o;
    }
    const float    sc   = am > 0.0f ? (am / 127.0f) : 0.0f;
    const float    inv  = am > 0.0f ? (127.0f / am) : 0.0f;
    const uint64_t rb   = q4kf_i8g128_rb(8192);
    uint8_t *      xrow = reinterpret_cast<uint8_t *>(na.y) + (uint64_t) tok * rb;
    float *        xsc  = reinterpret_cast<float *>(xrow + 8192u);
    uint32_t *     dp   = reinterpret_cast<uint32_t *>(xrow + (size_t) s * 2048u + (size_t) i);
    dp[0]               = q4kf_pack_i8x4(v0.x * inv, v0.y * inv, v0.z * inv, v0.w * inv);
    dp[1]               = q4kf_pack_i8x4(v1.x * inv, v1.y * inv, v1.z * inv, v1.w * inv);
    if ((tid & 15) == 0) {
        xsc[s * 16 + (tid >> 4)] = sc;
    }
}
// Tile: BM = 64 (rows 0..31 from a0, rows 32..63 from a1) x BN = 32 tokens x BK = 32, NT = 128 (4 warps: 2x2).
// Grid (1, ceil(T / 32)): 64 CTAs at T = 2048, reads X once instead of twice, 100% cp.async overlapped for BF16.
template <int NT, uint32_t TYPE = q4::T_BF16>
Q4_DEV void q4k_gemm_bf16_pair_tc(const q4_item & it, unsigned char * lds, const q4a_mm & a0, const q4a_mm & a1) {
    static_assert(NT == 128 && (TYPE == q4::T_BF16 || TYPE == q4::T_F32), "q4k_gemm_bf16_pair_tc: NT=128, BF16/F32");
#if defined(Q4_CUDA_MMA_SM80)
    constexpr int BM = 64, BN = 32, BK = 32, STR = 40;
    const int     tid  = it.tid();
    const int     warp = tid >> 5;
    const int     lane = tid & 31;
    const int     wm   = warp >> 1;  // 0..1 (32 rows: wm=0 -> a0, wm=1 -> a1)
    const int     wn   = warp & 1;   // 0..1 (16 tokens: 2 n8 tiles)
    const int     t0   = it.by() * BN;
    const int     n    = a0.w.n_in;

    const uint8_t * base0 = q4d_expert(a0.w, 0);
    const uint8_t * base1 = q4d_expert(a1.w, 0);
    if (base0 == nullptr || base1 == nullptr) {
        return;
    }

    unsigned char * lp = lds;
    uint16_t *      ws = q4_lds_take<uint16_t>(lp, 2 * BM * STR);  // 10240 B
    uint16_t *      xs = q4_lds_take<uint16_t>(lp, 2 * BN * STR);  //  5120 B

    const bool w_fast_cp = (TYPE == q4::T_BF16) && ((n & 7) == 0) && ((a0.w.row_bytes & 15u) == 0u) &&
                           ((a1.w.row_bytes & 15u) == 0u) && (((uintptr_t) base0 & 15u) == 0u) &&
                           (((uintptr_t) base1 & 15u) == 0u);
    const bool w_fast_f4 = (TYPE == q4::T_F32) && ((n & 7) == 0) && ((a0.w.row_bytes & 15u) == 0u) &&
                           ((a1.w.row_bytes & 15u) == 0u) && (((uintptr_t) base0 & 15u) == 0u) &&
                           (((uintptr_t) base1 & 15u) == 0u);
    const bool x_fast_ld = ((a0.ldx & 3) == 0) && (((uintptr_t) a0.x & 15u) == 0u);

    auto load_w = [&](int st, int k0) {
        uint16_t * dst_base = ws + st * (BM * STR);
        Q4_UNROLL
        for (int e = tid; e < BM * (BK / 8); e += NT) {
            const int       rr   = e >> 2;
            const int       vv   = e & 3;
            const int       ki   = k0 + vv * 8;
            const bool      s1   = rr >= 32;
            const int       gr   = s1 ? (rr - 32) : rr;
            const uint8_t * b    = s1 ? base1 : base0;
            const uint64_t  rb   = s1 ? a1.w.row_bytes : a0.w.row_bytes;
            const int       nout = s1 ? a1.w.n_out : a0.w.n_out;
            uint16_t *      dp   = dst_base + rr * STR + vv * 8;
            if constexpr (TYPE == q4::T_BF16) {
                if (w_fast_cp) {
                    const bool      ok   = gr < nout && ki < n;
                    const uint8_t * gsrc = ok ? (b + (uint64_t) gr * rb + (uint64_t) ki * 2u) : b;
                    q4_cp_async16(dp, gsrc, ok ? 16 : 0);
                } else if (gr < nout) {
                    const uint16_t * sr = reinterpret_cast<const uint16_t *>(b + (uint64_t) gr * rb);
                    for (int j = 0; j < 8; ++j) {
                        dp[j] = (ki + j < n) ? sr[ki + j] : 0u;
                    }
                } else {
                    q4_st_u4(dp, q4_u4{ 0u, 0u, 0u, 0u });
                }
            } else {
                if (gr < nout && ki + 8 <= n && w_fast_f4) {
                    const float * sr = reinterpret_cast<const float *>(b + (uint64_t) gr * rb) + ki;
                    const q4_f4   f0 = q4_ld_f4(sr);
                    const q4_f4   f1 = q4_ld_f4(sr + 4);
                    q4_st_u4(dp, q4_u4{ q4_pack_bf16x2_fast(f0.x, f0.y), q4_pack_bf16x2_fast(f0.z, f0.w),
                                        q4_pack_bf16x2_fast(f1.x, f1.y), q4_pack_bf16x2_fast(f1.z, f1.w) });
                } else if (gr < nout && ki < n) {
                    const float * sr = reinterpret_cast<const float *>(b + (uint64_t) gr * rb);
                    for (int j = 0; j < 8; ++j) {
                        dp[j] = (ki + j < n) ? q4_f32_to_bf16(sr[ki + j]) : 0u;
                    }
                } else {
                    q4_st_u4(dp, q4_u4{ 0u, 0u, 0u, 0u });
                }
            }
        }
        if constexpr (TYPE == q4::T_BF16) {
            if (w_fast_cp) {
                q4_cp_async_commit();
            }
        }
    };

    auto load_x = [&](int st, int k0) {
        uint16_t * dst_base = xs + st * (BN * STR);
        const int  cc       = tid >> 2;
        const int  vv       = tid & 3;
        const int  gt       = t0 + cc;
        const int  ki       = k0 + vv * 8;
        uint16_t * dp       = dst_base + cc * STR + vv * 8;
        if (gt < a0.T && ki + 8 <= n && x_fast_ld) {
            const float * sr = a0.x + (int64_t) gt * a0.ldx + ki;
            const q4_f4   f0 = q4_ld_f4(sr);
            const q4_f4   f1 = q4_ld_f4(sr + 4);
            q4_st_u4(dp, q4_u4{ q4_pack_bf16x2_fast(f0.x, f0.y), q4_pack_bf16x2_fast(f0.z, f0.w),
                                q4_pack_bf16x2_fast(f1.x, f1.y), q4_pack_bf16x2_fast(f1.z, f1.w) });
        } else if (gt < a0.T && ki < n) {
            const float * sr = a0.x + (int64_t) gt * a0.ldx;
            for (int j = 0; j < 8; ++j) {
                dp[j] = (ki + j < n) ? q4_f32_to_bf16(sr[ki + j]) : 0u;
            }
        } else {
            q4_st_u4(dp, q4_u4{ 0u, 0u, 0u, 0u });
        }
    };

    float c[2][2][4];
    Q4_UNROLL
    for (int mi = 0; mi < 2; ++mi) {
        Q4_UNROLL
        for (int nj = 0; nj < 2; ++nj) {
            c[mi][nj][0] = 0.0f; c[mi][nj][1] = 0.0f; c[mi][nj][2] = 0.0f; c[mi][nj][3] = 0.0f;
        }
    }

    const int n_steps = (n + BK - 1) / BK;
    const int m_base  = wm * 32;
    const int n_base  = wn * 16;
    if (n_steps > 0) {
        load_w(0, 0);
        load_x(0, 0);
    }
    for (int step = 0; step < n_steps; ++step) {
        const int  st   = step & 1;
        const int  nxt  = st ^ 1;
        const bool more = step + 1 < n_steps;
        if (w_fast_cp) {
            q4_cp_async_wait0();
        }
        q4_sync(it);
        if (more) {
            load_w(nxt, (step + 1) * BK);
            load_x(nxt, (step + 1) * BK);
        }
        const uint16_t * w_cur = ws + st * (BM * STR);
        const uint16_t * x_cur = xs + st * (BN * STR);
        Q4_UNROLL
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 16;
            uint32_t  wa0[4], wa1[4], xb[4];
            q4_ldmatrix4(wa0, &w_cur[(m_base + 0 + (lane & 15)) * STR + k_off + (lane >> 4) * 8]);
            q4_ldmatrix4(wa1, &w_cur[(m_base + 16 + (lane & 15)) * STR + k_off + (lane >> 4) * 8]);
            q4_ldmatrix4(xb, &x_cur[(n_base + (lane & 15)) * STR + k_off + (lane >> 4) * 8]);
            q4_mma_bf16_m16n8k16(c[0][0], wa0, xb[0], xb[2]);
            q4_mma_bf16_m16n8k16(c[0][1], wa0, xb[1], xb[3]);
            q4_mma_bf16_m16n8k16(c[1][0], wa1, xb[0], xb[2]);
            q4_mma_bf16_m16n8k16(c[1][1], wa1, xb[1], xb[3]);
        }
    }

    const q4a_mm & dst = (wm == 0) ? a0 : a1;
    const int      g   = lane >> 2;
    const int      tr  = lane & 3;
    Q4_UNROLL
    for (int mi = 0; mi < 2; ++mi) {
        const int r_lo = mi * 16 + g;
        const int r_hi = r_lo + 8;
        Q4_UNROLL
        for (int nj = 0; nj < 2; ++nj) {
            const int t_lo = t0 + n_base + nj * 8 + 2 * tr;
            const int t_hi = t_lo + 1;
            if (r_lo < dst.w.n_out && t_lo < dst.T) q4k_mm_store<q4::T_BF16>(dst, r_lo, t_lo, c[mi][nj][0]);
            if (r_lo < dst.w.n_out && t_hi < dst.T) q4k_mm_store<q4::T_BF16>(dst, r_lo, t_hi, c[mi][nj][1]);
            if (r_hi < dst.w.n_out && t_lo < dst.T) q4k_mm_store<q4::T_BF16>(dst, r_hi, t_lo, c[mi][nj][2]);
            if (r_hi < dst.w.n_out && t_hi < dst.T) q4k_mm_store<q4::T_BF16>(dst, r_hi, t_hi, c[mi][nj][3]);
        }
    }
#else
    (void) it; (void) lds; (void) a0; (void) a1;
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// Fast-mode T_I8G128 (group-128 symmetric INT8) kernels:
//   Row layout (n_in % 128 == 0): int8_t qw[n_in] followed by float sw[n_in / 128], padded to 16 B.
//   1. q4k_gemv_i8g128_fast / _multi_fast<NT, RPB, TC> (decode T <= 8, exact FP32 X, half DRAM traffic of BF16)
//   2. q4k_hc_up_mix_mv_i8g128<128, TC>                (decode T <= 8 fused HC up + mix)
//   3. q4k_gemm_i8g128_imma256<256, X_BF16>            (prefill T > 8, sm_80+ m16n8k32 INT8 IMMA, 4x BF16 TC peak)
//   4. q4k_hc_up_mix_i8g128_imma256<256, X_BF16>       (prefill T > 8 fused HC up + mix via INT8 IMMA)

Q4_DEV float q4kf_dot_i8x4_f4(uint32_t u, q4_f4 x) {
    const int32_t v0 = (int32_t) (int8_t) (u & 0xFFu);
    const int32_t v1 = (int32_t) (int8_t) ((u >> 8) & 0xFFu);
    const int32_t v2 = (int32_t) (int8_t) ((u >> 16) & 0xFFu);
    const int32_t v3 = (int32_t) (int8_t) ((u >> 24) & 0xFFu);
    return q4_fma((float) v3, x.w, q4_fma((float) v2, x.z, q4_fma((float) v1, x.y, (float) v0 * x.x)));
}

template <int NT, int RPB, int TC>
Q4_DEV void q4k_gemv_i8g128_at(const q4_item & it, unsigned char * lds, const q4a_mm & a, int bx) {
    constexpr int TPR = NT / RPB;
    static_assert(NT % RPB == 0 && TPR >= 16 && (TPR & (TPR - 1)) == 0 && TC >= 1 && TC <= 8,
                  "q4k_gemv_i8g128_at: TPR");
    const int tid  = it.tid();
    const int rloc = tid / TPR;
    const int lane = tid % TPR;
    const int r    = bx * RPB + rloc;
    const int n    = a.w.n_in;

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
        const uint8_t * row     = base + (uint64_t) r * a.w.row_bytes;
        const float *   sw      = reinterpret_cast<const float *>(row + n);
        const int       ng      = n >> 7;
        const int       g_step  = TPR >> 3;  // 8 lanes * 16 bytes = 128 elements = 1 group
        const int       sub     = lane & 7;
        const int       g0      = lane >> 3;
        const bool      aligned = ((a.ldx & 3) == 0) && (((uintptr_t) a.x & 15u) == 0u);
        if (aligned) {
            for (int g = g0; g < ng; g += g_step) {
                const float sc  = sw[g];
                const int   k   = (g << 7) + (sub << 4);
                const q4_u4 w16 = q4_ldg_stream_u4(row + k);
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    const float * xk = xp[t] + k;
                    float         d  = q4kf_dot_i8x4_f4(w16.x, q4_ld_f4(xk));
                    d                = d + q4kf_dot_i8x4_f4(w16.y, q4_ld_f4(xk + 4));
                    d                = d + q4kf_dot_i8x4_f4(w16.z, q4_ld_f4(xk + 8));
                    d                = d + q4kf_dot_i8x4_f4(w16.w, q4_ld_f4(xk + 12));
                    acc[t]           = q4_fma(d, sc, acc[t]);
                }
            }
        } else {
            const int8_t * qw = reinterpret_cast<const int8_t *>(row);
            for (int g = g0; g < ng; g += g_step) {
                const float sc = sw[g];
                const int   k  = (g << 7) + (sub << 4);
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    float d = 0.0f;
                    Q4_UNROLL
                    for (int j = 0; j < 16; ++j) {
                        d = q4_fma((float) qw[k + j], xp[t][k + j], d);
                    }
                    acc[t] = q4_fma(d, sc, acc[t]);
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
                    q4k_mm_store<q4::T_BF16>(a, r, t, acc[t]);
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
                    q4k_mm_store<q4::T_BF16>(a, r, t, s);
                }
            }
        }
    }
}

template <int NT, int RPB, int TC>
Q4_DEV void q4k_gemv_i8g128_fast(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    q4k_gemv_i8g128_at<NT, RPB, TC>(it, lds, a, it.bx());
}

template <int NT, int RPB, int TC>
Q4_DEV void q4k_gemv_i8g128_multi_fast(const q4_item & it, unsigned char * lds, const q4a_mm_multi & m) {
    const int bx = it.bx();
    int       j  = 0;
    while (j + 1 < m.n && bx >= m.block0[j + 1]) {
        ++j;
    }
    q4k_gemv_i8g128_at<NT, RPB, TC>(it, lds, m.mm[j], bx - m.block0[j]);
}

// Ultra-fast hardware dp4a GEMV for T_I8G128 weights against pre-quantized T_I8G128 activations (T = 1..8).
// 4x q4_dp4a per 16 weights (16x fewer ALU ops than scalar int8->f32 unpack) + 4x smaller X reads -> GDDR7 wire peak.
template <int NT, int RPB, int TC>
Q4_DEV void q4k_gemv_i8g128_dp4a_at(const q4_item & it, unsigned char * lds, const q4a_mm & a, const uint8_t * xq,
                                    uint64_t xq_rb, int bx) {
    constexpr int TPR = NT / RPB;
    static_assert(NT % RPB == 0 && TPR >= 16 && (TPR & (TPR - 1)) == 0 && TC >= 1 && TC <= 8,
                  "q4k_gemv_i8g128_dp4a_at: TPR");
    const int tid  = it.tid();
    const int rloc = tid / TPR;
    const int lane = tid % TPR;
    const int r    = bx * RPB + rloc;
    const int n    = a.w.n_in;

    const uint8_t * base = q4d_expert(a.w, 0);
    const bool      live = r < a.w.n_out && base != nullptr;

    const uint8_t * xqp[TC];
    const float *   xsp[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const int c = (t < a.T) ? t : 0;
        xqp[t]      = xq + (uint64_t) c * xq_rb;
        xsp[t]      = reinterpret_cast<const float *>(xqp[t] + n);
    }

    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }

    if (live) {
        const uint8_t * row    = base + (uint64_t) r * a.w.row_bytes;
        const float *   sw     = reinterpret_cast<const float *>(row + n);
        const int       ng     = n >> 7;
        const int       g_step = TPR >> 3;
        const int       sub    = lane & 7;
        const int       g0     = lane >> 3;
        if (g0 < ng) {
            float sc_cur  = q4_ldg_f32(sw + g0);
            q4_u4 w_cur   = q4_ldg_stream_u4(row + (g0 << 7) + (sub << 4));
            for (int g = g0; g < ng; g += g_step) {
                const int gn    = g + g_step;
                float     sc_nx = 0.0f;
                q4_u4     w_nx{};
                if (gn < ng) {
                    sc_nx = q4_ldg_f32(sw + gn);
                    w_nx  = q4_ldg_stream_u4(row + (gn << 7) + (sub << 4));
                }
                const int k = (g << 7) + (sub << 4);
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    const q4_u4 xv = q4_ldg_u4(xqp[t] + k);
                    int         d  = q4_dp4a((int) w_cur.x, (int) xv.x, 0);
                    d              = q4_dp4a((int) w_cur.y, (int) xv.y, d);
                    d              = q4_dp4a((int) w_cur.z, (int) xv.z, d);
                    d              = q4_dp4a((int) w_cur.w, (int) xv.w, d);
                    acc[t]         = q4_fma((float) d, sc_cur * q4_ldg_f32(xsp[t] + g), acc[t]);
                }
                sc_cur = sc_nx;
                w_cur  = w_nx;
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
                    q4k_mm_store<q4::T_BF16>(a, r, t, acc[t]);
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
                    q4k_mm_store<q4::T_BF16>(a, r, t, s);
                }
            }
        }
    }
}

// Fast small-N T_I8G128 GEMM (T > 8, n_out <= MAX_R, e.g. shexp_gate_inp [1, 2048]):
// 128 threads = 4 warps (1 token per warp); reads FP32 X directly, ZERO quant_x launch.
template <int NT, int MAX_R>
Q4_DEV void q4k_gemm_i8g128_small_n(const q4_item & it, const q4a_mm & a) {
    static_assert(NT == 128 && MAX_R >= 1 && MAX_R <= 4, "q4k_gemm_i8g128_small_n: NT=128, MAX_R=1..4");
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
    const int     ng    = n >> 7;
    const int64_t col   = q4k_mm_col(a, t);
    const float * xr    = a.x + col * a.ldx;
    float         acc[MAX_R];
    Q4_UNROLL
    for (int r = 0; r < MAX_R; ++r) {
        acc[r] = 0.0f;
    }
    if constexpr (Q4_WARP == 32) {
        const int sub = lane & 7;
        const int g0  = lane >> 3;
        for (int g = g0; g < ng; g += 4) {
            const int   k  = (g << 7) + (sub << 4);
            const q4_f4 x0 = q4_ld_f4(xr + k);
            const q4_f4 x1 = q4_ld_f4(xr + k + 4);
            const q4_f4 x2 = q4_ld_f4(xr + k + 8);
            const q4_f4 x3 = q4_ld_f4(xr + k + 12);
            Q4_UNROLL
            for (int r = 0; r < MAX_R; ++r) {
                if (r < n_out) {
                    const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
                    const q4_u4     w16 = q4_ldg_u4(row + k);
                    const float     sc  = q4_ldg_f32(reinterpret_cast<const float *>(row + n) + g);
                    const float     d   = (q4kf_dot_i8x4_f4(w16.x, x0) + q4kf_dot_i8x4_f4(w16.y, x1)) +
                                          (q4kf_dot_i8x4_f4(w16.z, x2) + q4kf_dot_i8x4_f4(w16.w, x3));
                    acc[r]              = q4_fma(d, sc, acc[r]);
                }
            }
        }
    } else {
        for (int g = 0; g < ng; ++g) {
            for (int j = lane; j < 128; j += Q4_WARP) {
                const int   k  = (g << 7) + j;
                const float xv = xr[k];
                Q4_UNROLL
                for (int r = 0; r < MAX_R; ++r) {
                    if (r < n_out) {
                        const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
                        const float     sc  = reinterpret_cast<const float *>(row + n)[g];
                        acc[r]              = q4_fma((float) (int8_t) row[k] * sc, xv, acc[r]);
                    }
                }
            }
        }
    }
    Q4_UNROLL
    for (int r = 0; r < MAX_R; ++r) {
        if (r < n_out) {
            const float s = q4_warp_sum_fast(it, acc[r]);
            if (lane == 0) {
                q4k_mm_store<q4::T_BF16>(a, r, t, s);
            }
        }
    }
}

template <int NT, int RPB, int TC>
Q4_DEV void q4k_gemv_i8g128_dp4a_fast(const q4_item & it, unsigned char * lds, const q4a_mm & a, const uint8_t * xq,
                                      uint64_t xq_rb) {
    q4k_gemv_i8g128_dp4a_at<NT, RPB, TC>(it, lds, a, xq, xq_rb, it.bx());
}

template <int NT, int RPB, int TC>
Q4_DEV void q4k_gemv_i8g128_dp4a_multi_fast(const q4_item & it, unsigned char * lds, const q4a_mm_multi & m,
                                            const uint8_t * xq, uint64_t xq_rb) {
    const int bx = it.bx();
    int       j  = 0;
    while (j + 1 < m.n && bx >= m.block0[j + 1]) {
        ++j;
    }
    q4k_gemv_i8g128_dp4a_at<NT, RPB, TC>(it, lds, m.mm[j], xq, xq_rb, bx - m.block0[j]);
}

// Ultra-fast dp4a HC up-projection + sigmoid-gated stream mix for T_I8G128 (T <= 8, n_lo == 256, hc == 4, xn in T_I8G128).
// Quantizes lo[0..TC-1][0..255] cooperatively in shared memory (<= 1.6 KiB, 0 extra launches!), then runs 1 warp per e
// (4 streams x 8 threads/stream = 32 lanes, NT=128 -> 4 rows/CTA, 25 warps/SM, 10 weight regs, parallel 4-stream sigmoid).
constexpr size_t q4kf_hc_up_dp4a_lds = 2048u;

template <int NT, int TC = 1>
Q4_DEV void q4k_hc_up_mix_mv_i8g128_dp4a(const q4_item & it, unsigned char * lds, const q4a_hc_up_mix & a) {
    static_assert((NT == 64 || NT == 128) && TC >= 1 && TC <= 5, "q4k_hc_up_mix_mv_i8g128_dp4a: NT=64/128, TC=1..5");
    const int tid = it.tid();
    const int t0  = it.by() * TC;
    if (t0 >= a.T) {
        return;
    }
    const uint8_t * base = q4d_expert(a.up, 0);
    if (base == nullptr) {
        return;
    }
    const int E = a.E;

    if constexpr (NT == 128 && Q4_WARP >= 32) {
        // 1 32-lane subgroup per output element e (4 rows/CTA -> 512 CTAs, 25 warps/SM): s = lane >> 3, l8 = lane & 7.
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int e    = it.bx() * 4 + warp;
        const int s    = lane >> 3;
        const int l8   = lane & 7;

        // Hoist the 2 uint4 weight loads + 2 scales for stream s BEFORE Phase 1 a.lo quant + barrier!
        q4_u4 wg0{}, wg1{};
        float sc0 = 0.0f, sc1 = 0.0f;
        if (e < E) {
            const uint8_t * rs = base + (uint64_t) (s * E + e) * a.up.row_bytes;
            wg0                = q4_ldg_stream_u4(rs + (l8 << 4));
            wg1                = q4_ldg_stream_u4(rs + 128 + (l8 << 4));
            sc0                = q4_ldg_f32(reinterpret_cast<const float *>(rs + 256) + 0);
            sc1                = q4_ldg_f32(reinterpret_cast<const float *>(rs + 256) + 1);
        }

        unsigned char * lp    = lds;
        uint8_t *       slo_q = q4_lds_take<uint8_t>(lp, (size_t) TC * 256u);
        float *         slo_s = q4_lds_take<float>(lp, (size_t) TC * 2u);

        // Phase 1: all 4 warps cooperatively quantize 2*TC groups of 128 floats (1-2 iters/warp, 1 barrier).
        Q4_UNROLL
        for (int gidx = warp; gidx < 2 * TC; gidx += 4) {
            const int   i      = gidx >> 1;
            const int   gh     = gidx & 1;
            const int   ti     = (t0 + i < a.T) ? (t0 + i) : t0;
            const int   kk     = (gh << 7) + (lane << 2);
            const q4_f4 v      = q4_ld_f4(a.lo + (int64_t) ti * 256 + kk);
            auto        ab     = [](float x) -> float { return x < 0.0f ? -x : x; };
            float       am     = ab(v.x);
            float       t1     = ab(v.y); if (t1 > am) am = t1;
            t1                 = ab(v.z); if (t1 > am) am = t1;
            t1                 = ab(v.w); if (t1 > am) am = t1;
            Q4_UNROLL
            for (int d = 16; d >= 1; d >>= 1) {
                const float o = q4_shfl_xor(it, am, d);
                if (o > am) am = o;
            }
            const float sc  = am > 0.0f ? (am / 127.0f) : 0.0f;
            const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
            reinterpret_cast<uint32_t *>(slo_q + i * 256 + kk)[0] =
                q4kf_pack_i8x4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
            if (lane == 0) {
                slo_s[i * 2 + gh] = sc;
            }
        }
        q4_sync(it);

        if (e >= E) {
            return;
        }
        const uint64_t  xn_rb   = q4kf_i8g128_rb((int64_t) E * 4);
        const uint8_t * xn_base = reinterpret_cast<const uint8_t *>(a.xn);
        const int       e_grp   = e >> 7;
        const int       ng_e    = E >> 7;

        Q4_UNROLL
        for (int i = 0; i < TC; ++i) {
            const q4_u4 xv0 = q4_ld_u4(slo_q + i * 256 + (l8 << 4));
            const q4_u4 xv1 = q4_ld_u4(slo_q + i * 256 + 128 + (l8 << 4));
            int         d0  = q4_dp4a((int) wg0.x, (int) xv0.x, 0);
            int         d1  = q4_dp4a((int) wg1.x, (int) xv1.x, 0);
            d0              = q4_dp4a((int) wg0.y, (int) xv0.y, d0);
            d1              = q4_dp4a((int) wg1.y, (int) xv1.y, d1);
            d0              = q4_dp4a((int) wg0.z, (int) xv0.z, d0);
            d1              = q4_dp4a((int) wg1.z, (int) xv1.z, d1);
            d0              = q4_dp4a((int) wg0.w, (int) xv0.w, d0);
            d1              = q4_dp4a((int) wg1.w, (int) xv1.w, d1);
            float       acc = q4_fma((float) d0, sc0 * slo_s[i * 2 + 0], (float) d1 * (sc1 * slo_s[i * 2 + 1]));
            Q4_UNROLL
            for (int d = 4; d >= 1; d >>= 1) {
                acc = acc + q4_shfl_xor(it, acc, d);
            }
            float sv = 0.0f;
            if (l8 == 0 && t0 + i < a.T) {
                const uint8_t * xrow = xn_base + (uint64_t) (t0 + i) * xn_rb;
                const float *   xsc  = reinterpret_cast<const float *>(xrow + (size_t) E * 4u);
                const float     xs   = (float) (int8_t) xrow[(size_t) s * E + e] * q4_ldg_f32(xsc + s * ng_e + e_grp);
                sv                   = q4_sigmoid_fast(acc) * xs;
            }
            sv = sv + q4_shfl_xor(it, sv, 16);
            sv = sv + q4_shfl_xor(it, sv, 8);
            if (lane == 0 && t0 + i < a.T) {
                a.y[(int64_t) (t0 + i) * E + e] = sv * a.alpha;
            }
        }
        return;
    }

    constexpr int NWARP = NT / Q4_WARP;
    constexpr int RPC   = NT / 16;  // 4 rows/CTA (NT=64) or 8 rows/CTA (NT=128)
    // Hoist W_up DRAM loads BEFORE Phase 1 a.lo quantization + barrier so Phase 1 hides behind DRAM latency!
    const int sg  = tid >> 4;
    const int l16 = tid & 15;
    const int e   = it.bx() * RPC + sg;
    const int g0  = l16 >> 3;  // 0 or 1
    const int k   = (g0 << 7) + ((l16 & 7) << 4);
    q4_u4     w0{}, w1{}, w2{}, w3{};
    float     c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    if (e < E) {
        const uint8_t * r0 = base + (uint64_t) (0 * E + e) * a.up.row_bytes;
        const uint8_t * r1 = base + (uint64_t) (1 * E + e) * a.up.row_bytes;
        const uint8_t * r2 = base + (uint64_t) (2 * E + e) * a.up.row_bytes;
        const uint8_t * r3 = base + (uint64_t) (3 * E + e) * a.up.row_bytes;
        w0                 = q4_ldg_stream_u4(r0 + k);
        w1                 = q4_ldg_stream_u4(r1 + k);
        w2                 = q4_ldg_stream_u4(r2 + k);
        w3                 = q4_ldg_stream_u4(r3 + k);
        c0                 = q4_ldg_f32(reinterpret_cast<const float *>(r0 + 256) + g0);
        c1                 = q4_ldg_f32(reinterpret_cast<const float *>(r1 + 256) + g0);
        c2                 = q4_ldg_f32(reinterpret_cast<const float *>(r2 + 256) + g0);
        c3                 = q4_ldg_f32(reinterpret_cast<const float *>(r3 + 256) + g0);
    }

    // Shared memory: s_lo_q[TC][256] (<=1280 B) | s_lo_s[TC][2] (<=40 B) | s_max[2][TC][NWARP] (<=320 B)
    unsigned char * lp    = lds;
    uint8_t *       slo_q = q4_lds_take<uint8_t>(lp, (size_t) TC * 256u);
    float *         slo_s = q4_lds_take<float>(lp, (size_t) TC * 2u);
    float *         smax  = q4_lds_take<float>(lp, (size_t) (2 * TC * NWARP));

    if constexpr (Q4_WARP >= 32) {
        // 1-sync fast path: warp 0 quantizes group 0 [0..127], warp 1 quantizes group 1 [128..255] via vectorized
        // q4_ld_f4 + pure warp shuffle + q4kf_pack_i8x4 (zero smem reduction, 1 barrier instead of 2).
        const int g32 = tid >> 5;
        const int l32 = tid & 31;
        if (g32 < 2) {
            const int kk = (g32 << 7) + (l32 << 2);
            Q4_UNROLL
            for (int i = 0; i < TC; ++i) {
                const int   ti = (t0 + i < a.T) ? (t0 + i) : t0;
                const q4_f4 v  = q4_ld_f4(a.lo + (int64_t) ti * 256 + kk);
                auto        ab = [](float x) -> float { return x < 0.0f ? -x : x; };
                float       am = ab(v.x);
                float       t1 = ab(v.y); if (t1 > am) am = t1;
                t1 = ab(v.z); if (t1 > am) am = t1;
                t1 = ab(v.w); if (t1 > am) am = t1;
                Q4_UNROLL
                for (int d = 16; d >= 1; d >>= 1) {
                    const float o = q4_shfl_xor(it, am, d);
                    if (o > am) am = o;
                }
                const float sc  = am > 0.0f ? (am / 127.0f) : 0.0f;
                const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
                reinterpret_cast<uint32_t *>(slo_q + i * 256 + kk)[0] =
                    q4kf_pack_i8x4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
                if (l32 == 0) {
                    slo_s[i * 2 + g32] = sc;
                }
            }
        }
        q4_sync(it);
    } else {
        const int wid  = q4_warp_id(it);
        const int lane = q4_lane(it);
        for (int i = 0; i < TC; ++i) {
            const int     ti  = (t0 + i < a.T) ? (t0 + i) : t0;
            const float * lp0 = a.lo + (int64_t) ti * 256;
            float         a0  = 0.0f, a1 = 0.0f;
            for (int j = tid; j < 128; j += NT) {
                const float x0 = lp0[j] < 0.0f ? -lp0[j] : lp0[j];
                const float x1 = lp0[j + 128] < 0.0f ? -lp0[j + 128] : lp0[j + 128];
                if (x0 > a0) a0 = x0;
                if (x1 > a1) a1 = x1;
            }
            Q4_UNROLL
            for (int d = Q4_WARP >> 1; d >= 1; d >>= 1) {
                const float o0 = q4_shfl_xor(it, a0, d);
                const float o1 = q4_shfl_xor(it, a1, d);
                if (o0 > a0) a0 = o0;
                if (o1 > a1) a1 = o1;
            }
            if (lane == 0) {
                smax[(0 * TC + i) * NWARP + wid] = a0;
                smax[(1 * TC + i) * NWARP + wid] = a1;
            }
        }
        q4_sync(it);
        for (int i = 0; i < TC; ++i) {
            float m0 = 0.0f, m1 = 0.0f;
            Q4_UNROLL
            for (int w = 0; w < NWARP; ++w) {
                const float x0 = smax[(0 * TC + i) * NWARP + w];
                const float x1 = smax[(1 * TC + i) * NWARP + w];
                if (x0 > m0) m0 = x0;
                if (x1 > m1) m1 = x1;
            }
            const float   sc0  = m0 > 0.0f ? (m0 / 127.0f) : 0.0f;
            const float   inv0 = m0 > 0.0f ? (127.0f / m0) : 0.0f;
            const float   sc1  = m1 > 0.0f ? (m1 / 127.0f) : 0.0f;
            const float   inv1 = m1 > 0.0f ? (127.0f / m1) : 0.0f;
            const int     ti   = (t0 + i < a.T) ? (t0 + i) : t0;
            const float * lp0  = a.lo + (int64_t) ti * 256;
            for (int j = tid; j < 128; j += NT) {
                slo_q[i * 256 + j]       = (uint8_t) (int8_t) ((int) q4_f2i8_bias(lp0[j] * inv0) & 255);
                slo_q[i * 256 + j + 128] = (uint8_t) (int8_t) ((int) q4_f2i8_bias(lp0[j + 128] * inv1) & 255);
            }
            if (tid == 0) {
                slo_s[i * 2 + 0] = sc0;
                slo_s[i * 2 + 1] = sc1;
            }
        }
        q4_sync(it);
    }

    if (e >= E) {
        return;
    }
    const uint64_t  xn_rb   = q4kf_i8g128_rb((int64_t) E * 4);
    const uint8_t * xn_base = reinterpret_cast<const uint8_t *>(a.xn);
    const int       e_grp   = e >> 7;
    const int       ng_e    = E >> 7;

    Q4_UNROLL
    for (int i = 0; i < TC; ++i) {
        const q4_u4 xv  = q4_ld_u4(slo_q + i * 256 + k);
        const float ls  = slo_s[i * 2 + g0];
        int         d0  = q4_dp4a((int) w0.x, (int) xv.x, 0);
        int         d1  = q4_dp4a((int) w1.x, (int) xv.x, 0);
        int         d2  = q4_dp4a((int) w2.x, (int) xv.x, 0);
        int         d3  = q4_dp4a((int) w3.x, (int) xv.x, 0);
        d0              = q4_dp4a((int) w0.y, (int) xv.y, d0);
        d1              = q4_dp4a((int) w1.y, (int) xv.y, d1);
        d2              = q4_dp4a((int) w2.y, (int) xv.y, d2);
        d3              = q4_dp4a((int) w3.y, (int) xv.y, d3);
        d0              = q4_dp4a((int) w0.z, (int) xv.z, d0);
        d1              = q4_dp4a((int) w1.z, (int) xv.z, d1);
        d2              = q4_dp4a((int) w2.z, (int) xv.z, d2);
        d3              = q4_dp4a((int) w3.z, (int) xv.z, d3);
        d0              = q4_dp4a((int) w0.w, (int) xv.w, d0);
        d1              = q4_dp4a((int) w1.w, (int) xv.w, d1);
        d2              = q4_dp4a((int) w2.w, (int) xv.w, d2);
        d3              = q4_dp4a((int) w3.w, (int) xv.w, d3);
        float       a0  = (float) d0 * (c0 * ls);
        float       a1  = (float) d1 * (c1 * ls);
        float       a2  = (float) d2 * (c2 * ls);
        float       a3  = (float) d3 * (c3 * ls);
        Q4_UNROLL
        for (int d = 8; d >= 1; d >>= 1) {
            a0 = a0 + q4_shfl_xor(it, a0, d);
            a1 = a1 + q4_shfl_xor(it, a1, d);
            a2 = a2 + q4_shfl_xor(it, a2, d);
            a3 = a3 + q4_shfl_xor(it, a3, d);
        }
        if (l16 == 0 && t0 + i < a.T) {
            const uint8_t * xrow = xn_base + (uint64_t) (t0 + i) * xn_rb;
            const float *   xsc  = reinterpret_cast<const float *>(xrow + (size_t) E * 4u);
            const float     x0   = (float) (int8_t) xrow[0 * E + e] * q4_ldg_f32(xsc + 0 * ng_e + e_grp);
            const float     x1   = (float) (int8_t) xrow[1 * E + e] * q4_ldg_f32(xsc + 1 * ng_e + e_grp);
            const float     x2   = (float) (int8_t) xrow[2 * E + e] * q4_ldg_f32(xsc + 2 * ng_e + e_grp);
            const float     x3   = (float) (int8_t) xrow[3 * E + e] * q4_ldg_f32(xsc + 3 * ng_e + e_grp);
            float           s    = q4_fma(q4_sigmoid_fast(a0), x0, 0.0f);
            s                    = q4_fma(q4_sigmoid_fast(a1), x1, s);
            s                    = q4_fma(q4_sigmoid_fast(a2), x2, s);
            s                    = q4_fma(q4_sigmoid_fast(a3), x3, s);
            a.y[(int64_t) (t0 + i) * E + e] = s * a.alpha;
        }
    }
}

// Fused SwiGLU(B_SHGU) + smem T_I8G128 quant + dp4a down_sh GEMV for decode (T <= 8, n_in == 512, T_I8G128).
// Eliminates elem(swiglu), global B_SHACT R/W, and quant_x(B_SHACT) (3 launches -> 1 launch, 3 KiB smem).
constexpr size_t q4kf_down_sh_swiglu_lds = 3072u;

template <int NT, int TC = 1>
Q4_DEV void q4k_down_sh_swiglu_dp4a(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    static_assert(NT == 128 && TC >= 1 && TC <= 5, "q4k_down_sh_swiglu_dp4a: NT=128, TC=1..5");
    const int tid = it.tid();
    const int t0  = it.by() * TC;
    if (t0 >= a.T) {
        return;
    }
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr) {
        return;
    }

    // Hoist down_sh DRAM weight loads BEFORE Phase 1 SwiGLU + quant + barrier so Phase 1 hides behind DRAM latency!
    const int sg  = tid >> 4;
    const int l16 = tid & 15;
    const int r   = it.bx() * 8 + sg;
    const int g0  = l16 >> 3;  // 0 or 1
    const int g1  = g0 + 2;    // 2 or 3
    const int k0  = (g0 << 7) + ((l16 & 7) << 4);
    const int k1  = (g1 << 7) + ((l16 & 7) << 4);
    q4_u4     w0{}, w1{};
    float     c0 = 0.0f, c1 = 0.0f;
    if (r < a.w.n_out) {
        const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
        const float *   sw  = reinterpret_cast<const float *>(row + 512);
        w0                  = q4_ldg_stream_u4(row + k0);
        w1                  = q4_ldg_stream_u4(row + k1);
        c0                  = q4_ldg_f32(sw + g0);
        c1                  = q4_ldg_f32(sw + g1);
    }

    unsigned char * lp   = lds;
    uint8_t *       sxq  = q4_lds_take<uint8_t>(lp, (size_t) TC * 512u);  // <= 2560 B
    float *         sxs  = q4_lds_take<float>(lp, (size_t) TC * 4u);      // <=   80 B
    float *         smax = q4_lds_take<float>(lp, 8u);                    //      32 B (only used if Q4_WARP < 32)

    // Phase 1: 4 groups of 32 threads (1 group of 128 elements each, 4 elements/thread).
    const int g32 = tid >> 5;  // 0..3
    const int l32 = tid & 31;  // 0..31
    const int kk  = (g32 << 7) + (l32 << 2);
    Q4_UNROLL
    for (int i = 0; i < TC; ++i) {
        const int     ti = (t0 + i < a.T) ? (t0 + i) : t0;
        const float * gu = a.x + (int64_t) ti * a.ldx;
        const q4_f4   gv = q4_ld_f4(gu + kk);
        const q4_f4   uv = q4_ld_f4(gu + 512 + kk);
        const float   v0 = gv.x * q4_sigmoid_fast(gv.x) * uv.x;
        const float   v1 = gv.y * q4_sigmoid_fast(gv.y) * uv.y;
        const float   v2 = gv.z * q4_sigmoid_fast(gv.z) * uv.z;
        const float   v3 = gv.w * q4_sigmoid_fast(gv.w) * uv.w;
        auto          ab = [](float x) -> float { return x < 0.0f ? -x : x; };
        float         am = ab(v0);
        float         t1 = ab(v1); if (t1 > am) am = t1;
        t1 = ab(v2); if (t1 > am) am = t1;
        t1 = ab(v3); if (t1 > am) am = t1;
        Q4_UNROLL
        for (int d = 8; d >= 1; d >>= 1) {
            const float o = q4_shfl_xor(it, am, d);
            if (o > am) am = o;
        }
        if constexpr (Q4_WARP >= 32) {
            const float o = q4_shfl_xor(it, am, 16);
            if (o > am) am = o;
        } else {
            if ((l32 & 15) == 0) {
                smax[g32 * 2 + (l32 >> 4)] = am;
            }
            q4_sync(it);
            const float m0 = smax[g32 * 2 + 0];
            const float m1 = smax[g32 * 2 + 1];
            am             = m0 > m1 ? m0 : m1;
            q4_sync(it);
        }
        const float sc  = am > 0.0f ? (am / 127.0f) : 0.0f;
        const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
        reinterpret_cast<uint32_t *>(sxq + i * 512 + kk)[0] = q4kf_pack_i8x4(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
        if (l32 == 0) {
            sxs[i * 4 + g32] = sc;
        }
    }
    q4_sync(it);

    // Phase 2: 16 threads/row (8 rows/CTA); each lane handles 2 groups (g0 and g0+2) via 8x q4_dp4a.
    if (r >= a.w.n_out) {
        return;
    }

    Q4_UNROLL
    for (int i = 0; i < TC; ++i) {
        const q4_u4 xv0 = q4_ld_u4(sxq + i * 512 + k0);
        const q4_u4 xv1 = q4_ld_u4(sxq + i * 512 + k1);
        int         d0  = q4_dp4a((int) w0.x, (int) xv0.x, 0);
        d0              = q4_dp4a((int) w0.y, (int) xv0.y, d0);
        d0              = q4_dp4a((int) w0.z, (int) xv0.z, d0);
        d0              = q4_dp4a((int) w0.w, (int) xv0.w, d0);
        int         d1  = q4_dp4a((int) w1.x, (int) xv1.x, 0);
        d1              = q4_dp4a((int) w1.y, (int) xv1.y, d1);
        d1              = q4_dp4a((int) w1.z, (int) xv1.z, d1);
        d1              = q4_dp4a((int) w1.w, (int) xv1.w, d1);
        float       acc = q4_fma((float) d1, c1 * sxs[i * 4 + g1], (float) d0 * (c0 * sxs[i * 4 + g0]));
        Q4_UNROLL
        for (int d = 8; d >= 1; d >>= 1) {
            acc = acc + q4_shfl_xor(it, acc, d);
        }
        if (l16 == 0 && t0 + i < a.T) {
            q4k_mm_store<q4::T_BF16>(a, r, t0 + i, acc);
        }
    }
}

// Vectorized BF16 -> FP32 state restore (for BF16 spec_snap_main in seq_cut()).
template <int NT>
Q4_DEV void q4k_bf16_to_f32(const q4_item & it, float * dst, const uint16_t * src, uint64_t n) {
    const uint64_t n8     = n >> 3;
    const uint64_t stride = (uint64_t) it.nbx() * (uint64_t) NT;
    for (uint64_t i = (uint64_t) it.bx() * (uint64_t) NT + (uint64_t) it.tid(); i < n8; i += stride) {
        const q4_u4 pk = q4_ld_u4(src + (i << 3));
        q4_st_f4(dst + (i << 3), q4_f4{ q4_bf16_lo(pk.x), q4_bf16_hi(pk.x), q4_bf16_lo(pk.y), q4_bf16_hi(pk.y) });
        q4_st_f4(dst + (i << 3) + 4u, q4_f4{ q4_bf16_lo(pk.z), q4_bf16_hi(pk.z), q4_bf16_lo(pk.w), q4_bf16_hi(pk.w) });
    }
    const uint64_t tail0 = n8 << 3;
    const uint64_t idx   = tail0 + (uint64_t) it.bx() * (uint64_t) NT + (uint64_t) it.tid();
    if (idx < n) {
        dst[idx] = q4_bf16_to_f32(src[idx]);
    }
}

// Fused HC up-projection + sigmoid-gated stream mix for T_I8G128 (decode T <= 8):
// 16 lanes per e-column (8 e-columns/CTA, grid (ceil(E/8), ceil(T/TC))). At n_lo == 256, 100% active in 1 pass.
template <int NT, int TC = 1>
Q4_DEV void q4k_hc_up_mix_mv_i8g128(const q4_item & it, const q4a_hc_up_mix & a) {
    static_assert(NT == 128 && TC >= 1 && TC <= 5, "q4k_hc_up_mix_mv_i8g128: NT=128, TC=1..5");
    const int tid  = it.tid();
    const int sg   = tid >> 4;   // 0..7
    const int l16  = tid & 15;   // 0..15
    const int e    = it.bx() * 8 + sg;
    const int t0   = it.by() * TC;
    if (t0 >= a.T || e >= a.E) {
        return;
    }
    const uint8_t * base = q4d_expert(a.up, 0);
    if (base == nullptr) {
        return;
    }
    const int n  = a.n_lo;
    const int ng = n >> 7;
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

    const int sub = l16 & 7;
    const int g0  = l16 >> 3;  // 0 or 1
    if constexpr (TC <= 3) {
        if (hc == 4) {
            const uint8_t * r0 = base + (uint64_t) (0 * E + e) * a.up.row_bytes;
            const uint8_t * r1 = base + (uint64_t) (1 * E + e) * a.up.row_bytes;
            const uint8_t * r2 = base + (uint64_t) (2 * E + e) * a.up.row_bytes;
            const uint8_t * r3 = base + (uint64_t) (3 * E + e) * a.up.row_bytes;
            const float *   s0 = reinterpret_cast<const float *>(r0 + n);
            const float *   s1 = reinterpret_cast<const float *>(r1 + n);
            const float *   s2 = reinterpret_cast<const float *>(r2 + n);
            const float *   s3 = reinterpret_cast<const float *>(r3 + n);
            float           a0[TC], a1[TC], a2[TC], a3[TC];
            Q4_UNROLL
            for (int i = 0; i < TC; ++i) {
                a0[i] = 0.0f; a1[i] = 0.0f; a2[i] = 0.0f; a3[i] = 0.0f;
            }
            for (int g = g0; g < ng; g += 2) {
                const int   k  = (g << 7) + (sub << 4);
                const q4_u4 w0 = q4_ldg_stream_u4(r0 + k);
                const q4_u4 w1 = q4_ldg_stream_u4(r1 + k);
                const q4_u4 w2 = q4_ldg_stream_u4(r2 + k);
                const q4_u4 w3 = q4_ldg_stream_u4(r3 + k);
                const float c0 = s0[g], c1 = s1[g], c2 = s2[g], c3 = s3[g];
                Q4_UNROLL
                for (int i = 0; i < TC; ++i) {
                    const float * xk = lop[i] + k;
                    const q4_f4   x0 = q4_ld_f4(xk);
                    const q4_f4   x1 = q4_ld_f4(xk + 4);
                    const q4_f4   x2 = q4_ld_f4(xk + 8);
                    const q4_f4   x3 = q4_ld_f4(xk + 12);
                    const float   d0 = (q4kf_dot_i8x4_f4(w0.x, x0) + q4kf_dot_i8x4_f4(w0.y, x1)) +
                                       (q4kf_dot_i8x4_f4(w0.z, x2) + q4kf_dot_i8x4_f4(w0.w, x3));
                    const float   d1 = (q4kf_dot_i8x4_f4(w1.x, x0) + q4kf_dot_i8x4_f4(w1.y, x1)) +
                                       (q4kf_dot_i8x4_f4(w1.z, x2) + q4kf_dot_i8x4_f4(w1.w, x3));
                    const float   d2 = (q4kf_dot_i8x4_f4(w2.x, x0) + q4kf_dot_i8x4_f4(w2.y, x1)) +
                                       (q4kf_dot_i8x4_f4(w2.z, x2) + q4kf_dot_i8x4_f4(w2.w, x3));
                    const float   d3 = (q4kf_dot_i8x4_f4(w3.x, x0) + q4kf_dot_i8x4_f4(w3.y, x1)) +
                                       (q4kf_dot_i8x4_f4(w3.z, x2) + q4kf_dot_i8x4_f4(w3.w, x3));
                    a0[i] = q4_fma(d0, c0, a0[i]);
                    a1[i] = q4_fma(d1, c1, a1[i]);
                    a2[i] = q4_fma(d2, c2, a2[i]);
                    a3[i] = q4_fma(d3, c3, a3[i]);
                }
            }
            Q4_UNROLL
            for (int i = 0; i < TC; ++i) {
                Q4_UNROLL
                for (int d = 8; d >= 1; d >>= 1) {
                    a0[i] = a0[i] + q4_shfl_xor(it, a0[i], d);
                    a1[i] = a1[i] + q4_shfl_xor(it, a1[i], d);
                    a2[i] = a2[i] + q4_shfl_xor(it, a2[i], d);
                    a3[i] = a3[i] + q4_shfl_xor(it, a3[i], d);
                }
                if (l16 == 0 && t0 + i < a.T) {
                    float s = q4_fma(q4_sigmoid_fast(a0[i]), xnp[i][0 * E + e], 0.0f);
                    s       = q4_fma(q4_sigmoid_fast(a1[i]), xnp[i][1 * E + e], s);
                    s       = q4_fma(q4_sigmoid_fast(a2[i]), xnp[i][2 * E + e], s);
                    s       = q4_fma(q4_sigmoid_fast(a3[i]), xnp[i][3 * E + e], s);
                    a.y[(int64_t) (t0 + i) * E + e] = s * a.alpha;
                }
            }
            return;
        }
    }
    // 2-stream paired loop for TC >= 4 (or hc != 4): keeps live registers <= ~72 (zero spill) while hiding global load latency
    float out[TC];
    Q4_UNROLL
    for (int i = 0; i < TC; ++i) {
        out[i] = 0.0f;
    }
    int s = 0;
    for (; s + 1 < hc; s += 2) {
        const uint8_t * r0 = base + (uint64_t) (s * E + e) * a.up.row_bytes;
        const uint8_t * r1 = base + (uint64_t) ((s + 1) * E + e) * a.up.row_bytes;
        const float *   s0 = reinterpret_cast<const float *>(r0 + n);
        const float *   s1 = reinterpret_cast<const float *>(r1 + n);
        float           a0[TC], a1[TC];
        Q4_UNROLL
        for (int i = 0; i < TC; ++i) {
            a0[i] = 0.0f; a1[i] = 0.0f;
        }
        for (int g = g0; g < ng; g += 2) {
            const int   k  = (g << 7) + (sub << 4);
            const q4_u4 w0 = q4_ldg_stream_u4(r0 + k);
            const q4_u4 w1 = q4_ldg_stream_u4(r1 + k);
            const float c0 = s0[g], c1 = s1[g];
            Q4_UNROLL
            for (int i = 0; i < TC; ++i) {
                const float * xk = lop[i] + k;
                const q4_f4   x0 = q4_ld_f4(xk);
                const q4_f4   x1 = q4_ld_f4(xk + 4);
                const q4_f4   x2 = q4_ld_f4(xk + 8);
                const q4_f4   x3 = q4_ld_f4(xk + 12);
                const float   d0 = (q4kf_dot_i8x4_f4(w0.x, x0) + q4kf_dot_i8x4_f4(w0.y, x1)) +
                                   (q4kf_dot_i8x4_f4(w0.z, x2) + q4kf_dot_i8x4_f4(w0.w, x3));
                const float   d1 = (q4kf_dot_i8x4_f4(w1.x, x0) + q4kf_dot_i8x4_f4(w1.y, x1)) +
                                   (q4kf_dot_i8x4_f4(w1.z, x2) + q4kf_dot_i8x4_f4(w1.w, x3));
                a0[i] = q4_fma(d0, c0, a0[i]);
                a1[i] = q4_fma(d1, c1, a1[i]);
            }
        }
        Q4_UNROLL
        for (int i = 0; i < TC; ++i) {
            Q4_UNROLL
            for (int d = 8; d >= 1; d >>= 1) {
                a0[i] = a0[i] + q4_shfl_xor(it, a0[i], d);
                a1[i] = a1[i] + q4_shfl_xor(it, a1[i], d);
            }
            if (l16 == 0) {
                out[i] = q4_fma(q4_sigmoid_fast(a0[i]), xnp[i][s * E + e], out[i]);
                out[i] = q4_fma(q4_sigmoid_fast(a1[i]), xnp[i][(s + 1) * E + e], out[i]);
            }
        }
    }
    for (; s < hc; ++s) {
        const uint8_t * rs = base + (uint64_t) (s * E + e) * a.up.row_bytes;
        const float *   ss = reinterpret_cast<const float *>(rs + n);
        float           acc[TC];
        Q4_UNROLL
        for (int i = 0; i < TC; ++i) {
            acc[i] = 0.0f;
        }
        for (int g = g0; g < ng; g += 2) {
            const int   k  = (g << 7) + (sub << 4);
            const q4_u4 w  = q4_ldg_stream_u4(rs + k);
            const float cs = ss[g];
            Q4_UNROLL
            for (int i = 0; i < TC; ++i) {
                const float * xk = lop[i] + k;
                const float   d  = (q4kf_dot_i8x4_f4(w.x, q4_ld_f4(xk)) + q4kf_dot_i8x4_f4(w.y, q4_ld_f4(xk + 4))) +
                                   (q4kf_dot_i8x4_f4(w.z, q4_ld_f4(xk + 8)) + q4kf_dot_i8x4_f4(w.w, q4_ld_f4(xk + 12)));
                acc[i] = q4_fma(d, cs, acc[i]);
            }
        }
        Q4_UNROLL
        for (int i = 0; i < TC; ++i) {
            Q4_UNROLL
            for (int d = 8; d >= 1; d >>= 1) {
                acc[i] = acc[i] + q4_shfl_xor(it, acc[i], d);
            }
            if (l16 == 0) {
                out[i] = q4_fma(q4_sigmoid_fast(acc[i]), xnp[i][s * E + e], out[i]);
            }
        }
    }
    if (l16 == 0) {
        Q4_UNROLL
        for (int i = 0; i < TC; ++i) {
            if (t0 + i < a.T) {
                a.y[(int64_t) (t0 + i) * E + e] = out[i] * a.alpha;
            }
        }
    }
}

// Pre-quantize activation matrix X[T, n_in] (FP32 or BF16) ONCE into planar T_I8G128 rows:
//   row t (row_bytes = xq_rb): int8_t q[n_in] followed by float s[n_in / 128].
// Grid: (n_in / 128, ceil(T / 8)), Block: 256 (8 warps = 1 warp per (token, 128-group), zero barriers, zero smem).
template <int NT, bool X_BF16 = false>
Q4_DEV void q4k_quant_x_i8g128(const q4_item & it, const float * x, int32_t ldx, int32_t T, int32_t n_in,
                               uint8_t * xq, uint64_t xq_rb, const int32_t * cols) {
    static_assert(NT == 256, "q4k_quant_x_i8g128: NT = 256");
    constexpr int WPB = NT / 32;  // 8
    const int     tid = it.tid();
    const int     w   = tid >> 5;
    const int     ln  = tid & 31;
    const int     grp = it.bx();
    const int     gt  = it.by() * WPB + w;
    if (gt >= T) {
        return;
    }
    const int col = cols != nullptr ? cols[gt] : gt;
    const int ki  = (grp << 7) + (ln << 2);
    float     v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if constexpr (X_BF16) {
        const uint16_t * sr = reinterpret_cast<const uint16_t *>(x) + (int64_t) col * ldx + ki;
        const uint32_t   u0 = reinterpret_cast<const uint32_t *>(sr)[0];
        const uint32_t   u1 = reinterpret_cast<const uint32_t *>(sr)[1];
        v0                  = q4_bf16_lo(u0);
        v1                  = q4_bf16_hi(u0);
        v2                  = q4_bf16_lo(u1);
        v3                  = q4_bf16_hi(u1);
    } else {
        const q4_f4 f = q4_ld_f4(x + (int64_t) col * ldx + ki);
        v0            = f.x;
        v1            = f.y;
        v2            = f.z;
        v3            = f.w;
    }
    float a0 = v0 < 0.0f ? -v0 : v0;
    float a1 = v1 < 0.0f ? -v1 : v1;
    float a2 = v2 < 0.0f ? -v2 : v2;
    float a3 = v3 < 0.0f ? -v3 : v3;
    float am = a0 > a1 ? a0 : a1;
    float b2 = a2 > a3 ? a2 : a3;
    if (b2 > am) {
        am = b2;
    }
    Q4_UNROLL
    for (int d = 16; d >= 1; d >>= 1) {
        const float o = q4_shfl_xor(it, am, d);
        if (o > am) {
            am = o;
        }
    }
    const float sc  = am > 0.0f ? (am / 127.0f) : 0.0f;
    const float inv = am > 0.0f ? (127.0f / am) : 0.0f;
    uint8_t *   dr  = xq + (uint64_t) gt * xq_rb;
    reinterpret_cast<uint32_t *>(dr + (grp << 7))[ln] = q4kf_pack_i8x4(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
    if (ln == 0) {
        reinterpret_cast<float *>(dr + n_in)[grp] = sc;
    }
}

// Fast 8-warp (256-thread) 64x128x64 INT8 IMMA GEMM for T_I8G128 with pre-quantized X (sm_80+, 31.5 KiB smem).
// 100% pure cp.async16 for BOTH W and X, 2x weight reuse, 1 FP32 scale dequant per 128 K-elements (2 BK=64 steps).
template <int NT>
Q4_DEV void q4k_gemm_i8g128_imma256(const q4_item & it, unsigned char * lds, const q4a_mm & a, const uint8_t * xq,
                                    uint64_t xq_rb) {
    static_assert(NT == 256, "q4k_gemm_i8g128_imma256: NT = 256");
#if defined(Q4_CUDA_MMA_SM80)
    constexpr int BM = 64, BN = 128, BK = 64, STR = 80;
    const int     tid  = it.tid();
    const int     warp = tid >> 5;   // 0..7
    const int     lane = tid & 31;
    const int     wm   = warp & 1;   // 0..1 (32 rows each)
    const int     wn   = warp >> 1;  // 0..3 (32 tokens each)
    const int     n    = a.w.n_in;
    int           bx_s = it.bx();
    int           by_s = it.by();
    if (n > 1024) {
        // 2D L2 CTA swizzle (GM = 4): keeps larger W slabs L2-resident across all token blocks
        constexpr int GM     = 4;
        const int     n_bx   = it.nbx();
        const int     n_by   = it.nby();
        const int     lin    = it.by() * n_bx + it.bx();
        const int     grp_sz = GM * n_by;
        const int     grp    = lin / grp_sz;
        const int     rem    = lin - grp * grp_sz;
        const int     bx0    = grp * GM;
        const int     gm_eff = (bx0 + GM <= n_bx) ? GM : (n_bx - bx0);
        by_s                 = rem / gm_eff;
        bx_s                 = bx0 + (rem - by_s * gm_eff);
    }
    const int     r0   = bx_s * BM;
    const int     t0   = by_s * BN;
    const int     ng   = n >> 7;
    const int     n_st = ng << 1;    // 2 BK=64 steps per 128-group

    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr || ng <= 0) {
        return;
    }

    unsigned char * lp  = lds;
    uint8_t *       ws  = q4_lds_take<uint8_t>(lp, 2 * BM * STR);  // 10240 B
    uint8_t *       xs  = q4_lds_take<uint8_t>(lp, 2 * BN * STR);  // 20480 B
    float *         sws = q4_lds_take<float>(lp, 4 * BM);          //  1024 B (4-group batched f4 scale loads!)
    float *         sxs = q4_lds_take<float>(lp, 4 * BN);          //  2048 B (total 33792 B)

    auto load_step = [&](int st, int step) {
        uint8_t * dst_w = ws + st * (BM * STR);
        uint8_t * dst_x = xs + st * (BN * STR);
        const int k0    = step * BK;
        // W: 64 rows * 4 chunks (16 B) = 256 chunks -> 1 cp.async16/thread
        {
            const int       rr   = tid >> 2;
            const int       vv   = tid & 3;
            const int       gr   = r0 + rr;
            const bool      ok   = gr < a.w.n_out;
            const uint8_t * gsrc = ok ? (base + (uint64_t) gr * a.w.row_bytes + (uint64_t) (k0 + vv * 16)) : base;
            q4_cp_async16(dst_w + rr * STR + vv * 16, gsrc, ok ? 16 : 0);
        }
        // X: 128 tokens * 4 chunks (16 B) = 512 chunks -> 2 cp.async16/thread
        Q4_UNROLL
        for (int e = tid; e < BN * (BK / 16); e += NT) {
            const int       cc   = e >> 2;
            const int       vv   = e & 3;
            const int       gt   = t0 + cc;
            const bool      ok   = gt < a.T;
            const uint8_t * gsrc = ok ? (xq + (uint64_t) gt * xq_rb + (uint64_t) (k0 + vv * 16)) : xq;
            q4_cp_async16(dst_x + cc * STR + vv * 16, gsrc, ok ? 16 : 0);
        }
        q4_cp_async_commit();
    };

    float c[2][4][4];
    Q4_UNROLL
    for (int mi = 0; mi < 2; ++mi) {
        Q4_UNROLL
        for (int nj = 0; nj < 4; ++nj) {
            c[mi][nj][0] = 0.0f; c[mi][nj][1] = 0.0f; c[mi][nj][2] = 0.0f; c[mi][nj][3] = 0.0f;
        }
    }

    const int m_base = wm * 32;
    const int n_base = wn * 32;
    const int g_l    = lane >> 2;
    const int tr     = lane & 3;

    int ci[2][4][4];
    load_step(0, 0);
    for (int step = 0; step < n_st; ++step) {
        const int  st   = step & 1;
        const int  nxt  = st ^ 1;
        const bool more = step + 1 < n_st;
        q4_cp_async_wait0();
        q4_sync(it);
        if (more) {
            load_step(nxt, step + 1);
        }
        if ((step & 1) == 0) {
            Q4_UNROLL
            for (int mi = 0; mi < 2; ++mi) {
                Q4_UNROLL
                for (int nj = 0; nj < 4; ++nj) {
                    ci[mi][nj][0] = 0; ci[mi][nj][1] = 0; ci[mi][nj][2] = 0; ci[mi][nj][3] = 0;
                }
            }
        }
        const uint8_t * w_cur = ws + st * (BM * STR);
        const uint8_t * x_cur = xs + st * (BN * STR);
        Q4_UNROLL
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 32;
            uint32_t  wa0[4], wa1[4], xb0[4], xb1[4];
            q4_ldmatrix4(wa0, &w_cur[(m_base + 0 + (lane & 15)) * STR + k_off + (lane >> 4) * 16]);
            q4_ldmatrix4(wa1, &w_cur[(m_base + 16 + (lane & 15)) * STR + k_off + (lane >> 4) * 16]);
            q4_ldmatrix4(xb0, &x_cur[(n_base + 0 + (lane & 15)) * STR + k_off + (lane >> 4) * 16]);
            q4_ldmatrix4(xb1, &x_cur[(n_base + 16 + (lane & 15)) * STR + k_off + (lane >> 4) * 16]);
            q4_mma_s8_m16n8k32(ci[0][0], wa0, xb0[0], xb0[2]);
            q4_mma_s8_m16n8k32(ci[0][1], wa0, xb0[1], xb0[3]);
            q4_mma_s8_m16n8k32(ci[0][2], wa0, xb1[0], xb1[2]);
            q4_mma_s8_m16n8k32(ci[0][3], wa0, xb1[1], xb1[3]);
            q4_mma_s8_m16n8k32(ci[1][0], wa1, xb0[0], xb0[2]);
            q4_mma_s8_m16n8k32(ci[1][1], wa1, xb0[1], xb0[3]);
            q4_mma_s8_m16n8k32(ci[1][2], wa1, xb1[0], xb1[2]);
            q4_mma_s8_m16n8k32(ci[1][3], wa1, xb1[1], xb1[3]);
        }
        if ((step & 7) == 0) {
            // Batch 4 consecutive FP32 group scales (16 B float4) once every 8 steps: 4x fewer uncoalesced scale LDGs!
            const int grp = step >> 1;
            if (tid < BM) {
                const int gr = r0 + tid;
                if (gr < a.w.n_out) {
                    const float * sp = reinterpret_cast<const float *>(base + (uint64_t) gr * a.w.row_bytes + n) + grp;
                    if (grp + 4 <= ng && (((uintptr_t) sp) & 15u) == 0u) {
                        const q4_f4 sv    = q4_ld_f4(sp);
                        sws[0 * BM + tid] = sv.x; sws[1 * BM + tid] = sv.y;
                        sws[2 * BM + tid] = sv.z; sws[3 * BM + tid] = sv.w;
                    } else {
                        Q4_UNROLL
                        for (int j = 0; j < 4; ++j) {
                            sws[j * BM + tid] = (grp + j < ng) ? sp[j] : 0.0f;
                        }
                    }
                } else {
                    sws[0 * BM + tid] = 0.0f; sws[1 * BM + tid] = 0.0f;
                    sws[2 * BM + tid] = 0.0f; sws[3 * BM + tid] = 0.0f;
                }
            } else if (tid < BM + BN) {
                const int cc = tid - BM;
                const int gt = t0 + cc;
                if (gt < a.T) {
                    const float * sp = reinterpret_cast<const float *>(xq + (uint64_t) gt * xq_rb + n) + grp;
                    if (grp + 4 <= ng && (((uintptr_t) sp) & 15u) == 0u) {
                        const q4_f4 sv   = q4_ld_f4(sp);
                        sxs[0 * BN + cc] = sv.x; sxs[1 * BN + cc] = sv.y;
                        sxs[2 * BN + cc] = sv.z; sxs[3 * BN + cc] = sv.w;
                    } else {
                        Q4_UNROLL
                        for (int j = 0; j < 4; ++j) {
                            sxs[j * BN + cc] = (grp + j < ng) ? sp[j] : 0.0f;
                        }
                    }
                } else {
                    sxs[0 * BN + cc] = 0.0f; sxs[1 * BN + cc] = 0.0f;
                    sxs[2 * BN + cc] = 0.0f; sxs[3 * BN + cc] = 0.0f;
                }
            }
        } else if ((step & 1) == 1) {
            const int     gslot  = (step >> 1) & 3;
            const float * sw_cur = sws + gslot * BM;
            const float * sx_cur = sxs + gslot * BN;
            const float   sw_lo[2] = { sw_cur[m_base + 0 + g_l], sw_cur[m_base + 16 + g_l] };
            const float   sw_hi[2] = { sw_cur[m_base + 8 + g_l], sw_cur[m_base + 24 + g_l] };
            Q4_UNROLL
            for (int nj = 0; nj < 4; ++nj) {
                const float sx_lo = sx_cur[n_base + nj * 8 + 2 * tr];
                const float sx_hi = sx_cur[n_base + nj * 8 + 2 * tr + 1];
                Q4_UNROLL
                for (int mi = 0; mi < 2; ++mi) {
                    c[mi][nj][0] = q4_fma((float) ci[mi][nj][0], sw_lo[mi] * sx_lo, c[mi][nj][0]);
                    c[mi][nj][1] = q4_fma((float) ci[mi][nj][1], sw_lo[mi] * sx_hi, c[mi][nj][1]);
                    c[mi][nj][2] = q4_fma((float) ci[mi][nj][2], sw_hi[mi] * sx_lo, c[mi][nj][2]);
                    c[mi][nj][3] = q4_fma((float) ci[mi][nj][3], sw_hi[mi] * sx_hi, c[mi][nj][3]);
                }
            }
        }
    }

    const bool fast_coal = a.cols == nullptr && a.y2 == nullptr && a.col_scale == nullptr &&
                           ((a.ldy & 3) == 0) && (((uintptr_t) a.y & 15u) == 0u) && (r0 + BM <= a.w.n_out) &&
                           (a.epi == q4_epi_none || a.epi == q4_epi_scale || a.epi == q4_epi_scale_silu_lo);
    if (fast_coal) {
        constexpr int EP_STR = BM + 4;  // 64 * 68 * 4 = 17408 B <= 32256 B
        float *       ep     = reinterpret_cast<float *>(lds);
        const int     n_pass = (t0 + 64 < a.T) ? 2 : 1;
        for (int pass = 0; pass < n_pass; ++pass) {
            q4_sync(it);
            if ((wn >> 1) == pass) {
                const int lb = (wn & 1) * 32;
                Q4_UNROLL
                for (int mi = 0; mi < 2; ++mi) {
                    const int rl = m_base + mi * 16 + g_l;
                    const int rh = rl + 8;
                    Q4_UNROLL
                    for (int nj = 0; nj < 4; ++nj) {
                        const int tl         = lb + nj * 8 + 2 * tr;
                        const int th         = tl + 1;
                        ep[tl * EP_STR + rl] = q4kf_apply_epi_fast(a, r0 + rl, c[mi][nj][0]);
                        ep[th * EP_STR + rl] = q4kf_apply_epi_fast(a, r0 + rl, c[mi][nj][1]);
                        ep[tl * EP_STR + rh] = q4kf_apply_epi_fast(a, r0 + rh, c[mi][nj][2]);
                        ep[th * EP_STR + rh] = q4kf_apply_epi_fast(a, r0 + rh, c[mi][nj][3]);
                    }
                }
            }
            q4_sync(it);
            constexpr int NV = BM / 4;
            Q4_UNROLL
            for (int e = tid; e < 64 * NV; e += NT) {
                const int tc = e / NV;
                const int rc = (e % NV) * 4;
                const int gt = t0 + pass * 64 + tc;
                if (gt < a.T) {
                    q4_st_f4(a.y + (int64_t) gt * a.ldy + (r0 + rc), q4_ld_f4(&ep[tc * EP_STR + rc]));
                }
            }
        }
        return;
    }

    Q4_UNROLL
    for (int mi = 0; mi < 2; ++mi) {
        const int r_lo = r0 + m_base + mi * 16 + g_l;
        const int r_hi = r_lo + 8;
        Q4_UNROLL
        for (int nj = 0; nj < 4; ++nj) {
            const int t_lo = t0 + n_base + nj * 8 + 2 * tr;
            const int t_hi = t_lo + 1;
            if (r_lo < a.w.n_out && t_lo < a.T) q4k_mm_store<q4::T_BF16>(a, r_lo, t_lo, c[mi][nj][0]);
            if (r_lo < a.w.n_out && t_hi < a.T) q4k_mm_store<q4::T_BF16>(a, r_lo, t_hi, c[mi][nj][1]);
            if (r_hi < a.w.n_out && t_lo < a.T) q4k_mm_store<q4::T_BF16>(a, r_hi, t_lo, c[mi][nj][2]);
            if (r_hi < a.w.n_out && t_hi < a.T) q4k_mm_store<q4::T_BF16>(a, r_hi, t_hi, c[mi][nj][3]);
        }
    }
#else
    (void) it; (void) lds; (void) a; (void) xq; (void) xq_rb;
#endif
}

// Fast 4-warp (128-thread) 32x64x64 INT8 IMMA GEMM for narrow T_I8G128 (n_out <= 512: hc_down, gate_inp, gate_sh/up_sh).
// Grid (ceil(n_out/32), ceil(T/64)) gives 4x more CTAs (256..512 CTAs) saturating all 82 SMs, 15.75 KiB smem -> 6 CTAs/SM.
template <int NT>
Q4_DEV void q4k_gemm_i8g128_imma_narrow(const q4_item & it, unsigned char * lds, const q4a_mm & a, const uint8_t * xq,
                                        uint64_t xq_rb) {
    static_assert(NT == 128, "q4k_gemm_i8g128_imma_narrow: NT = 128");
#if defined(Q4_CUDA_MMA_SM80)
    constexpr int BM = 32, BN = 64, BK = 64, STR = 80;
    const int     tid  = it.tid();
    const int     warp = tid >> 5;   // 0..3
    const int     lane = tid & 31;
    const int     wm   = warp & 1;   // 0..1 (16 rows each)
    const int     wn   = warp >> 1;  // 0..1 (32 tokens each)
    const int     r0   = it.bx() * BM;
    const int     t0   = it.by() * BN;
    const int     n    = a.w.n_in;
    const int     ng   = n >> 7;
    const int     n_st = ng << 1;

    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr || ng <= 0) {
        return;
    }

    unsigned char * lp  = lds;
    uint8_t *       ws  = q4_lds_take<uint8_t>(lp, 2 * BM * STR);  //  5120 B
    uint8_t *       xs  = q4_lds_take<uint8_t>(lp, 2 * BN * STR);  // 10240 B
    float *         sws = q4_lds_take<float>(lp, 2 * BM);          //   256 B
    float *         sxs = q4_lds_take<float>(lp, 2 * BN);          //   512 B

    auto load_step = [&](int st, int step) {
        uint8_t * dst_w = ws + st * (BM * STR);
        uint8_t * dst_x = xs + st * (BN * STR);
        const int k0    = step * BK;
        {
            const int       rr   = tid >> 2;
            const int       vv   = tid & 3;
            const int       gr   = r0 + rr;
            const bool      ok   = gr < a.w.n_out;
            const uint8_t * gsrc = ok ? (base + (uint64_t) gr * a.w.row_bytes + (uint64_t) (k0 + vv * 16)) : base;
            q4_cp_async16(dst_w + rr * STR + vv * 16, gsrc, ok ? 16 : 0);
        }
        Q4_UNROLL
        for (int e = tid; e < BN * (BK / 16); e += NT) {
            const int       cc   = e >> 2;
            const int       vv   = e & 3;
            const int       gt   = t0 + cc;
            const bool      ok   = gt < a.T;
            const uint8_t * gsrc = ok ? (xq + (uint64_t) gt * xq_rb + (uint64_t) (k0 + vv * 16)) : xq;
            q4_cp_async16(dst_x + cc * STR + vv * 16, gsrc, ok ? 16 : 0);
        }
        q4_cp_async_commit();
    };

    float c[4][4];
    Q4_UNROLL
    for (int nj = 0; nj < 4; ++nj) {
        c[nj][0] = 0.0f; c[nj][1] = 0.0f; c[nj][2] = 0.0f; c[nj][3] = 0.0f;
    }

    const int m_base = wm * 16;
    const int n_base = wn * 32;
    const int g_l    = lane >> 2;
    const int tr     = lane & 3;

    int ci[4][4];
    load_step(0, 0);
    for (int step = 0; step < n_st; ++step) {
        const int  st   = step & 1;
        const int  nxt  = st ^ 1;
        const bool more = step + 1 < n_st;
        q4_cp_async_wait0();
        q4_sync(it);
        if (more) {
            load_step(nxt, step + 1);
        }
        if ((step & 1) == 0) {
            Q4_UNROLL
            for (int nj = 0; nj < 4; ++nj) {
                ci[nj][0] = 0; ci[nj][1] = 0; ci[nj][2] = 0; ci[nj][3] = 0;
            }
        }
        const uint8_t * w_cur = ws + st * (BM * STR);
        const uint8_t * x_cur = xs + st * (BN * STR);
        Q4_UNROLL
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 32;
            uint32_t  wa0[4], xb0[4], xb1[4];
            q4_ldmatrix4(wa0, &w_cur[(m_base + (lane & 15)) * STR + k_off + (lane >> 4) * 16]);
            q4_ldmatrix4(xb0, &x_cur[(n_base + 0 + (lane & 15)) * STR + k_off + (lane >> 4) * 16]);
            q4_ldmatrix4(xb1, &x_cur[(n_base + 16 + (lane & 15)) * STR + k_off + (lane >> 4) * 16]);
            q4_mma_s8_m16n8k32(ci[0], wa0, xb0[0], xb0[2]);
            q4_mma_s8_m16n8k32(ci[1], wa0, xb0[1], xb0[3]);
            q4_mma_s8_m16n8k32(ci[2], wa0, xb1[0], xb1[2]);
            q4_mma_s8_m16n8k32(ci[3], wa0, xb1[1], xb1[3]);
        }
        if ((step & 1) == 0) {
            const int grp   = step >> 1;
            const int gslot = grp & 1;
            if (tid < BM) {
                const int gr = r0 + tid;
                sws[gslot * BM + tid] =
                    (gr < a.w.n_out) ? reinterpret_cast<const float *>(base + (uint64_t) gr * a.w.row_bytes + n)[grp]
                                     : 0.0f;
            } else if (tid < BM + BN) {
                const int cc = tid - BM;
                const int gt = t0 + cc;
                sxs[gslot * BN + cc] =
                    (gt < a.T) ? reinterpret_cast<const float *>(xq + (uint64_t) gt * xq_rb + n)[grp] : 0.0f;
            }
        } else {
            const int     gslot  = (step >> 1) & 1;
            const float * sw_cur = sws + gslot * BM;
            const float * sx_cur = sxs + gslot * BN;
            const float   sw_lo  = sw_cur[m_base + g_l];
            const float   sw_hi  = sw_cur[m_base + 8 + g_l];
            Q4_UNROLL
            for (int nj = 0; nj < 4; ++nj) {
                const float sx_lo = sx_cur[n_base + nj * 8 + 2 * tr];
                const float sx_hi = sx_cur[n_base + nj * 8 + 2 * tr + 1];
                c[nj][0] = q4_fma((float) ci[nj][0], sw_lo * sx_lo, c[nj][0]);
                c[nj][1] = q4_fma((float) ci[nj][1], sw_lo * sx_hi, c[nj][1]);
                c[nj][2] = q4_fma((float) ci[nj][2], sw_hi * sx_lo, c[nj][2]);
                c[nj][3] = q4_fma((float) ci[nj][3], sw_hi * sx_hi, c[nj][3]);
            }
        }
    }

    const bool fast_coal = a.cols == nullptr && a.y2 == nullptr && a.col_scale == nullptr &&
                           ((a.ldy & 3) == 0) && (((uintptr_t) a.y & 15u) == 0u) && (r0 + BM <= a.w.n_out) &&
                           (a.epi == q4_epi_none || a.epi == q4_epi_scale || a.epi == q4_epi_scale_silu_lo);
    if (fast_coal) {
        constexpr int EP_STR = BM + 4;  // 64 * 36 * 4 = 9216 B <= 16128 B
        float *       ep     = reinterpret_cast<float *>(lds);
        q4_sync(it);
        const int rl = m_base + g_l;
        const int rh = rl + 8;
        Q4_UNROLL
        for (int nj = 0; nj < 4; ++nj) {
            const int tl         = n_base + nj * 8 + 2 * tr;
            const int th         = tl + 1;
            ep[tl * EP_STR + rl] = q4kf_apply_epi_fast(a, r0 + rl, c[nj][0]);
            ep[th * EP_STR + rl] = q4kf_apply_epi_fast(a, r0 + rl, c[nj][1]);
            ep[tl * EP_STR + rh] = q4kf_apply_epi_fast(a, r0 + rh, c[nj][2]);
            ep[th * EP_STR + rh] = q4kf_apply_epi_fast(a, r0 + rh, c[nj][3]);
        }
        q4_sync(it);
        constexpr int NV = BM / 4;  // 8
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

    const int r_lo = r0 + m_base + g_l;
    const int r_hi = r_lo + 8;
    Q4_UNROLL
    for (int nj = 0; nj < 4; ++nj) {
        const int t_lo = t0 + n_base + nj * 8 + 2 * tr;
        const int t_hi = t_lo + 1;
        if (r_lo < a.w.n_out && t_lo < a.T) q4k_mm_store<q4::T_BF16>(a, r_lo, t_lo, c[nj][0]);
        if (r_lo < a.w.n_out && t_hi < a.T) q4k_mm_store<q4::T_BF16>(a, r_lo, t_hi, c[nj][1]);
        if (r_hi < a.w.n_out && t_lo < a.T) q4k_mm_store<q4::T_BF16>(a, r_hi, t_lo, c[nj][2]);
        if (r_hi < a.w.n_out && t_hi < a.T) q4k_mm_store<q4::T_BF16>(a, r_hi, t_hi, c[nj][3]);
    }
#else
    (void) it; (void) lds; (void) a; (void) xq; (void) xq_rb;
#endif
}

// Fast 8-warp (256-thread) 128x64x64 INT8 IMMA GEMM (26.1 KiB XOR-swizzled smem -> TRUE 3 CTAs/SM on sm_86!):
// Used for 256 < n_out <= 512, T >= 512 (gate_sh / up_sh / wk / wv / idx_q): 128 CTAs filling all 82 SMs!
template <int NT>
Q4_DEV void q4k_gemm_i8g128_imma128x64(const q4_item & it, unsigned char * lds, const q4a_mm & a, const uint8_t * xq,
                                       uint64_t xq_rb) {
    static_assert(NT == 256, "q4k_gemm_i8g128_imma128x64: NT = 256");
#if defined(Q4_CUDA_MMA_SM80)
    constexpr int BM = 128, BN = 64, BK = 64;
    const int     tid  = it.tid();
    const int     warp = tid >> 5;   // 0..7
    const int     lane = tid & 31;
    const int     wm   = warp & 3;   // 0..3 (32 rows each -> 128 rows total)
    const int     wn   = warp >> 2;  // 0..1 (32 tokens each -> 64 tokens total)
    const int     r0   = it.bx() * BM;
    const int     t0   = it.by() * BN;
    const int     n    = a.w.n_in;
    const int     ng   = n >> 7;
    const int     n_st = ng << 1;    // 2 BK=64 steps per 128-group

    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr || ng <= 0) {
        return;
    }

    unsigned char * lp  = lds;
    uint8_t *       ws  = q4_lds_take<uint8_t>(lp, 2 * BM * BK);   // 16384 B (XOR-swizzled)
    uint8_t *       xs  = q4_lds_take<uint8_t>(lp, 2 * BN * BK);   //  8192 B (XOR-swizzled)
    float *         sws = q4_lds_take<float>(lp, 4 * BM);          //  2048 B (4-group batched f4 scale loads!)
    float *         sxs = q4_lds_take<float>(lp, 4 * BN);          //  1024 B (total 27648 B)

    auto load_step = [&](int st, int step) {
        uint8_t * dst_w = ws + st * (BM * BK);
        uint8_t * dst_x = xs + st * (BN * BK);
        const int k0    = step * BK;
        Q4_UNROLL
        for (int e = tid; e < BM * (BK / 16); e += NT) {
            const int       rr   = e >> 2;
            const int       vv   = e & 3;
            const int       gr   = r0 + rr;
            const bool      ok   = gr < a.w.n_out;
            const uint8_t * gsrc = ok ? (base + (uint64_t) gr * a.w.row_bytes + (uint64_t) (k0 + vv * 16)) : base;
            q4_cp_async16(dst_w + rr * BK + ((vv ^ (rr & 3)) << 4), gsrc, ok ? 16 : 0);
        }
        {
            const int       cc   = tid >> 2;
            const int       vv   = tid & 3;
            const int       gt   = t0 + cc;
            const bool      ok   = gt < a.T;
            const uint8_t * gsrc = ok ? (xq + (uint64_t) gt * xq_rb + (uint64_t) (k0 + vv * 16)) : xq;
            q4_cp_async16(dst_x + cc * BK + ((vv ^ (cc & 3)) << 4), gsrc, ok ? 16 : 0);
        }
        q4_cp_async_commit();
    };

    float c[2][4][4];
    Q4_UNROLL
    for (int mi = 0; mi < 2; ++mi) {
        Q4_UNROLL
        for (int nj = 0; nj < 4; ++nj) {
            c[mi][nj][0] = 0.0f; c[mi][nj][1] = 0.0f; c[mi][nj][2] = 0.0f; c[mi][nj][3] = 0.0f;
        }
    }

    const int m_base = wm * 32;
    const int n_base = wn * 32;
    const int g_l    = lane >> 2;
    const int tr     = lane & 3;

    int ci[2][4][4];
    load_step(0, 0);
    for (int step = 0; step < n_st; ++step) {
        const int  st   = step & 1;
        const int  nxt  = st ^ 1;
        const bool more = step + 1 < n_st;
        q4_cp_async_wait0();
        q4_sync(it);
        if (more) {
            load_step(nxt, step + 1);
        }
        if ((step & 1) == 0) {
            Q4_UNROLL
            for (int mi = 0; mi < 2; ++mi) {
                Q4_UNROLL
                for (int nj = 0; nj < 4; ++nj) {
                    ci[mi][nj][0] = 0; ci[mi][nj][1] = 0; ci[mi][nj][2] = 0; ci[mi][nj][3] = 0;
                }
            }
        }
        const uint8_t * w_cur = ws + st * (BM * BK);
        const uint8_t * x_cur = xs + st * (BN * BK);
        Q4_UNROLL
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t  wa0[4], wa1[4], xb0[4], xb1[4];
            const int c16 = ks * 2 + (lane >> 4);
            const int rw0 = m_base + 0 + (lane & 15);
            const int rw1 = m_base + 16 + (lane & 15);
            const int rx0 = n_base + 0 + (lane & 15);
            const int rx1 = n_base + 16 + (lane & 15);
            q4_ldmatrix4(wa0, &w_cur[rw0 * BK + ((c16 ^ (rw0 & 3)) << 4)]);
            q4_ldmatrix4(wa1, &w_cur[rw1 * BK + ((c16 ^ (rw1 & 3)) << 4)]);
            q4_ldmatrix4(xb0, &x_cur[rx0 * BK + ((c16 ^ (rx0 & 3)) << 4)]);
            q4_ldmatrix4(xb1, &x_cur[rx1 * BK + ((c16 ^ (rx1 & 3)) << 4)]);
            q4_mma_s8_m16n8k32(ci[0][0], wa0, xb0[0], xb0[2]);
            q4_mma_s8_m16n8k32(ci[0][1], wa0, xb0[1], xb0[3]);
            q4_mma_s8_m16n8k32(ci[0][2], wa0, xb1[0], xb1[2]);
            q4_mma_s8_m16n8k32(ci[0][3], wa0, xb1[1], xb1[3]);
            q4_mma_s8_m16n8k32(ci[1][0], wa1, xb0[0], xb0[2]);
            q4_mma_s8_m16n8k32(ci[1][1], wa1, xb0[1], xb0[3]);
            q4_mma_s8_m16n8k32(ci[1][2], wa1, xb1[0], xb1[2]);
            q4_mma_s8_m16n8k32(ci[1][3], wa1, xb1[1], xb1[3]);
        }
        if ((step & 7) == 0) {
            const int grp = step >> 1;
            if (tid < BM) {
                const int gr = r0 + tid;
                if (gr < a.w.n_out) {
                    const float * sp = reinterpret_cast<const float *>(base + (uint64_t) gr * a.w.row_bytes + n) + grp;
                    if (grp + 4 <= ng && (((uintptr_t) sp) & 15u) == 0u) {
                        const q4_f4 sv    = q4_ld_f4(sp);
                        sws[0 * BM + tid] = sv.x; sws[1 * BM + tid] = sv.y;
                        sws[2 * BM + tid] = sv.z; sws[3 * BM + tid] = sv.w;
                    } else {
                        Q4_UNROLL
                        for (int j = 0; j < 4; ++j) {
                            sws[j * BM + tid] = (grp + j < ng) ? sp[j] : 0.0f;
                        }
                    }
                } else {
                    sws[0 * BM + tid] = 0.0f; sws[1 * BM + tid] = 0.0f;
                    sws[2 * BM + tid] = 0.0f; sws[3 * BM + tid] = 0.0f;
                }
            } else if (tid < BM + BN) {
                const int cc = tid - BM;
                const int gt = t0 + cc;
                if (gt < a.T) {
                    const float * sp = reinterpret_cast<const float *>(xq + (uint64_t) gt * xq_rb + n) + grp;
                    if (grp + 4 <= ng && (((uintptr_t) sp) & 15u) == 0u) {
                        const q4_f4 sv   = q4_ld_f4(sp);
                        sxs[0 * BN + cc] = sv.x; sxs[1 * BN + cc] = sv.y;
                        sxs[2 * BN + cc] = sv.z; sxs[3 * BN + cc] = sv.w;
                    } else {
                        Q4_UNROLL
                        for (int j = 0; j < 4; ++j) {
                            sxs[j * BN + cc] = (grp + j < ng) ? sp[j] : 0.0f;
                        }
                    }
                } else {
                    sxs[0 * BN + cc] = 0.0f; sxs[1 * BN + cc] = 0.0f;
                    sxs[2 * BN + cc] = 0.0f; sxs[3 * BN + cc] = 0.0f;
                }
            }
        } else if ((step & 1) == 1) {
            const int     gslot    = (step >> 1) & 3;
            const float * sw_cur   = sws + gslot * BM;
            const float * sx_cur   = sxs + gslot * BN;
            const float   sw_lo[2] = { sw_cur[m_base + 0 + g_l], sw_cur[m_base + 16 + g_l] };
            const float   sw_hi[2] = { sw_cur[m_base + 8 + g_l], sw_cur[m_base + 24 + g_l] };
            Q4_UNROLL
            for (int nj = 0; nj < 4; ++nj) {
                const float sx_lo = sx_cur[n_base + nj * 8 + 2 * tr];
                const float sx_hi = sx_cur[n_base + nj * 8 + 2 * tr + 1];
                Q4_UNROLL
                for (int mi = 0; mi < 2; ++mi) {
                    c[mi][nj][0] = q4_fma((float) ci[mi][nj][0], sw_lo[mi] * sx_lo, c[mi][nj][0]);
                    c[mi][nj][1] = q4_fma((float) ci[mi][nj][1], sw_lo[mi] * sx_hi, c[mi][nj][1]);
                    c[mi][nj][2] = q4_fma((float) ci[mi][nj][2], sw_hi[mi] * sx_lo, c[mi][nj][2]);
                    c[mi][nj][3] = q4_fma((float) ci[mi][nj][3], sw_hi[mi] * sx_hi, c[mi][nj][3]);
                }
            }
        }
    }

    const bool fast_coal = a.cols == nullptr && a.y2 == nullptr && a.col_scale == nullptr &&
                           ((a.ldy & 3) == 0) && (((uintptr_t) a.y & 15u) == 0u) && (r0 + BM <= a.w.n_out) &&
                           (a.epi == q4_epi_none || a.epi == q4_epi_scale || a.epi == q4_epi_scale_silu_lo);
    if (fast_coal) {
        constexpr int EP_STR = BM + 4;  // 2 passes of 32 * 132 * 4 = 16896 B <= 26112 B (3 CTAs/SM!)
        float *       ep     = reinterpret_cast<float *>(lds);
        const int     n_pass = (t0 + 32 < a.T) ? 2 : 1;
        for (int pass = 0; pass < n_pass; ++pass) {
            q4_sync(it);
            if (wn == pass) {
                Q4_UNROLL
                for (int mi = 0; mi < 2; ++mi) {
                    const int rl = m_base + mi * 16 + g_l;
                    const int rh = rl + 8;
                    Q4_UNROLL
                    for (int nj = 0; nj < 4; ++nj) {
                        const int tl         = nj * 8 + 2 * tr;
                        const int th         = tl + 1;
                        ep[tl * EP_STR + rl] = q4kf_apply_epi_fast(a, r0 + rl, c[mi][nj][0]);
                        ep[th * EP_STR + rl] = q4kf_apply_epi_fast(a, r0 + rl, c[mi][nj][1]);
                        ep[tl * EP_STR + rh] = q4kf_apply_epi_fast(a, r0 + rh, c[mi][nj][2]);
                        ep[th * EP_STR + rh] = q4kf_apply_epi_fast(a, r0 + rh, c[mi][nj][3]);
                    }
                }
            }
            q4_sync(it);
            constexpr int NV = BM / 4;  // 32
            Q4_UNROLL
            for (int e = tid; e < 32 * NV; e += NT) {
                const int tc = e / NV;
                const int rc = (e % NV) * 4;
                const int gt = t0 + pass * 32 + tc;
                if (gt < a.T) {
                    q4_st_f4(a.y + (int64_t) gt * a.ldy + (r0 + rc), q4_ld_f4(&ep[tc * EP_STR + rc]));
                }
            }
        }
        return;
    }

    Q4_UNROLL
    for (int mi = 0; mi < 2; ++mi) {
        const int r_lo = r0 + m_base + mi * 16 + g_l;
        const int r_hi = r_lo + 8;
        Q4_UNROLL
        for (int nj = 0; nj < 4; ++nj) {
            const int t_lo = t0 + n_base + nj * 8 + 2 * tr;
            const int t_hi = t_lo + 1;
            if (r_lo < a.w.n_out && t_lo < a.T) q4k_mm_store<q4::T_BF16>(a, r_lo, t_lo, c[mi][nj][0]);
            if (r_lo < a.w.n_out && t_hi < a.T) q4k_mm_store<q4::T_BF16>(a, r_lo, t_hi, c[mi][nj][1]);
            if (r_hi < a.w.n_out && t_lo < a.T) q4k_mm_store<q4::T_BF16>(a, r_hi, t_lo, c[mi][nj][2]);
            if (r_hi < a.w.n_out && t_hi < a.T) q4k_mm_store<q4::T_BF16>(a, r_hi, t_hi, c[mi][nj][3]);
        }
    }
#else
    (void) it; (void) lds; (void) a; (void) xq; (void) xq_rb;
#endif
}

// Fast 4-warp (128-thread) 128x32x64 INT8 IMMA GEMM (21.25 KiB XOR-swizzled smem -> TRUE 4 CTAs/SM on sm_86!):
// Used for n_out <= 256, T >= 512 (hc_down & gate_inp): keeps BM=128 (minimum 2x X reads, 2 MB W L2-resident!)
// while doubling CTA count from 64 -> 128 so ALL 82 SMs stay saturated!
template <int NT>
Q4_DEV void q4k_gemm_i8g128_imma128x32(const q4_item & it, unsigned char * lds, const q4a_mm & a, const uint8_t * xq,
                                       uint64_t xq_rb) {
    static_assert(NT == 128, "q4k_gemm_i8g128_imma128x32: NT = 128");
#if defined(Q4_CUDA_MMA_SM80)
    constexpr int BM = 128, BN = 32, BK = 64;
    const int     tid  = it.tid();
    const int     warp = tid >> 5;   // 0..3 (32 rows each -> 128 rows total, all 32 tokens)
    const int     lane = tid & 31;
    const int     r0   = it.bx() * BM;
    const int     t0   = it.by() * BN;
    const int     n    = a.w.n_in;
    const int     ng   = n >> 7;
    const int     n_st = ng << 1;

    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr || ng <= 0) {
        return;
    }

    unsigned char * lp  = lds;
    uint8_t *       ws  = q4_lds_take<uint8_t>(lp, 2 * BM * BK);   // 16384 B (XOR-swizzled)
    uint8_t *       xs  = q4_lds_take<uint8_t>(lp, 2 * BN * BK);   //  4096 B (XOR-swizzled)
    float *         sws = q4_lds_take<float>(lp, 2 * BM);          //  1024 B
    float *         sxs = q4_lds_take<float>(lp, 2 * BN);          //   256 B (total 21760 B -> 4 CTAs/SM!)

    auto load_step = [&](int st, int step) {
        uint8_t * dst_w = ws + st * (BM * BK);
        uint8_t * dst_x = xs + st * (BN * BK);
        const int k0    = step * BK;
        Q4_UNROLL
        for (int e = tid; e < BM * (BK / 16); e += NT) {
            const int       rr   = e >> 2;
            const int       vv   = e & 3;
            const int       gr   = r0 + rr;
            const bool      ok   = gr < a.w.n_out;
            const uint8_t * gsrc = ok ? (base + (uint64_t) gr * a.w.row_bytes + (uint64_t) (k0 + vv * 16)) : base;
            q4_cp_async16(dst_w + rr * BK + ((vv ^ (rr & 3)) << 4), gsrc, ok ? 16 : 0);
        }
        {
            const int       cc   = tid >> 2;
            const int       vv   = tid & 3;
            const int       gt   = t0 + cc;
            const bool      ok   = gt < a.T;
            const uint8_t * gsrc = ok ? (xq + (uint64_t) gt * xq_rb + (uint64_t) (k0 + vv * 16)) : xq;
            q4_cp_async16(dst_x + cc * BK + ((vv ^ (cc & 3)) << 4), gsrc, ok ? 16 : 0);
        }
        q4_cp_async_commit();
    };

    float c[2][4][4];
    Q4_UNROLL
    for (int mi = 0; mi < 2; ++mi) {
        Q4_UNROLL
        for (int nj = 0; nj < 4; ++nj) {
            c[mi][nj][0] = 0.0f; c[mi][nj][1] = 0.0f; c[mi][nj][2] = 0.0f; c[mi][nj][3] = 0.0f;
        }
    }

    const int m_base = warp * 32;
    const int g_l    = lane >> 2;
    const int tr     = lane & 3;

    int ci[2][4][4];
    load_step(0, 0);
    for (int step = 0; step < n_st; ++step) {
        const int  st   = step & 1;
        const int  nxt  = st ^ 1;
        const bool more = step + 1 < n_st;
        q4_cp_async_wait0();
        q4_sync(it);
        if (more) {
            load_step(nxt, step + 1);
        }
        if ((step & 1) == 0) {
            Q4_UNROLL
            for (int mi = 0; mi < 2; ++mi) {
                Q4_UNROLL
                for (int nj = 0; nj < 4; ++nj) {
                    ci[mi][nj][0] = 0; ci[mi][nj][1] = 0; ci[mi][nj][2] = 0; ci[mi][nj][3] = 0;
                }
            }
        }
        const uint8_t * w_cur = ws + st * (BM * BK);
        const uint8_t * x_cur = xs + st * (BN * BK);
        Q4_UNROLL
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t  wa0[4], wa1[4], xb0[4], xb1[4];
            const int c16 = ks * 2 + (lane >> 4);
            const int rw0 = m_base + 0 + (lane & 15);
            const int rw1 = m_base + 16 + (lane & 15);
            const int rx0 = 0 + (lane & 15);
            const int rx1 = 16 + (lane & 15);
            q4_ldmatrix4(wa0, &w_cur[rw0 * BK + ((c16 ^ (rw0 & 3)) << 4)]);
            q4_ldmatrix4(wa1, &w_cur[rw1 * BK + ((c16 ^ (rw1 & 3)) << 4)]);
            q4_ldmatrix4(xb0, &x_cur[rx0 * BK + ((c16 ^ (rx0 & 3)) << 4)]);
            q4_ldmatrix4(xb1, &x_cur[rx1 * BK + ((c16 ^ (rx1 & 3)) << 4)]);
            q4_mma_s8_m16n8k32(ci[0][0], wa0, xb0[0], xb0[2]);
            q4_mma_s8_m16n8k32(ci[0][1], wa0, xb0[1], xb0[3]);
            q4_mma_s8_m16n8k32(ci[0][2], wa0, xb1[0], xb1[2]);
            q4_mma_s8_m16n8k32(ci[0][3], wa0, xb1[1], xb1[3]);
            q4_mma_s8_m16n8k32(ci[1][0], wa1, xb0[0], xb0[2]);
            q4_mma_s8_m16n8k32(ci[1][1], wa1, xb0[1], xb0[3]);
            q4_mma_s8_m16n8k32(ci[1][2], wa1, xb1[0], xb1[2]);
            q4_mma_s8_m16n8k32(ci[1][3], wa1, xb1[1], xb1[3]);
        }
        if ((step & 1) == 0) {
            const int grp   = step >> 1;
            const int gslot = grp & 1;
            {
                const int gr = r0 + tid;
                sws[gslot * BM + tid] =
                    (gr < a.w.n_out) ? reinterpret_cast<const float *>(base + (uint64_t) gr * a.w.row_bytes + n)[grp]
                                     : 0.0f;
            }
            if (tid < BN) {
                const int gt = t0 + tid;
                sxs[gslot * BN + tid] =
                    (gt < a.T) ? reinterpret_cast<const float *>(xq + (uint64_t) gt * xq_rb + n)[grp] : 0.0f;
            }
        } else {
            const int     gslot    = (step >> 1) & 1;
            const float * sw_cur   = sws + gslot * BM;
            const float * sx_cur   = sxs + gslot * BN;
            const float   sw_lo[2] = { sw_cur[m_base + 0 + g_l], sw_cur[m_base + 16 + g_l] };
            const float   sw_hi[2] = { sw_cur[m_base + 8 + g_l], sw_cur[m_base + 24 + g_l] };
            Q4_UNROLL
            for (int nj = 0; nj < 4; ++nj) {
                const float sx_lo = sx_cur[nj * 8 + 2 * tr];
                const float sx_hi = sx_cur[nj * 8 + 2 * tr + 1];
                Q4_UNROLL
                for (int mi = 0; mi < 2; ++mi) {
                    c[mi][nj][0] = q4_fma((float) ci[mi][nj][0], sw_lo[mi] * sx_lo, c[mi][nj][0]);
                    c[mi][nj][1] = q4_fma((float) ci[mi][nj][1], sw_lo[mi] * sx_hi, c[mi][nj][1]);
                    c[mi][nj][2] = q4_fma((float) ci[mi][nj][2], sw_hi[mi] * sx_lo, c[mi][nj][2]);
                    c[mi][nj][3] = q4_fma((float) ci[mi][nj][3], sw_hi[mi] * sx_hi, c[mi][nj][3]);
                }
            }
        }
    }

    const bool fast_coal = a.cols == nullptr && a.y2 == nullptr && a.col_scale == nullptr &&
                           ((a.ldy & 3) == 0) && (((uintptr_t) a.y & 15u) == 0u) && (r0 + BM <= a.w.n_out) &&
                           (a.epi == q4_epi_none || a.epi == q4_epi_scale || a.epi == q4_epi_scale_silu_lo);
    if (fast_coal) {
        constexpr int EP_STR = BM + 4;  // 32 * 132 * 4 = 16896 B <= 21760 B (single pass!)
        float *       ep     = reinterpret_cast<float *>(lds);
        q4_sync(it);
        Q4_UNROLL
        for (int mi = 0; mi < 2; ++mi) {
            const int rl = m_base + mi * 16 + g_l;
            const int rh = rl + 8;
            Q4_UNROLL
            for (int nj = 0; nj < 4; ++nj) {
                const int tl         = nj * 8 + 2 * tr;
                const int th         = tl + 1;
                ep[tl * EP_STR + rl] = q4kf_apply_epi_fast(a, r0 + rl, c[mi][nj][0]);
                ep[th * EP_STR + rl] = q4kf_apply_epi_fast(a, r0 + rl, c[mi][nj][1]);
                ep[tl * EP_STR + rh] = q4kf_apply_epi_fast(a, r0 + rh, c[mi][nj][2]);
                ep[th * EP_STR + rh] = q4kf_apply_epi_fast(a, r0 + rh, c[mi][nj][3]);
            }
        }
        q4_sync(it);
        constexpr int NV = BM / 4;  // 32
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
    for (int mi = 0; mi < 2; ++mi) {
        const int r_lo = r0 + m_base + mi * 16 + g_l;
        const int r_hi = r_lo + 8;
        Q4_UNROLL
        for (int nj = 0; nj < 4; ++nj) {
            const int t_lo = t0 + nj * 8 + 2 * tr;
            const int t_hi = t_lo + 1;
            if (r_lo < a.w.n_out && t_lo < a.T) q4k_mm_store<q4::T_BF16>(a, r_lo, t_lo, c[mi][nj][0]);
            if (r_lo < a.w.n_out && t_hi < a.T) q4k_mm_store<q4::T_BF16>(a, r_lo, t_hi, c[mi][nj][1]);
            if (r_hi < a.w.n_out && t_lo < a.T) q4k_mm_store<q4::T_BF16>(a, r_hi, t_lo, c[mi][nj][2]);
            if (r_hi < a.w.n_out && t_hi < a.T) q4k_mm_store<q4::T_BF16>(a, r_hi, t_hi, c[mi][nj][3]);
        }
    }
#else
    (void) it; (void) lds; (void) a; (void) xq; (void) xq_rb;
#endif
}

// Fast 4-warp (128-thread) 64x64x64 INT8 IMMA GEMM for narrow large-T T_I8G128 (n_out <= 256, T >= 512, e.g. hc_down):
// Grid (ceil(n_out/64), ceil(T/64)) -> 128 CTAs on hc_down (fills all 82 SMs at 4 CTAs/SM) while bx=row blocks keeps
// each 64-token X slice (512 KB) shared in L2 across all 4 row blocks!
template <int NT>
Q4_DEV void q4k_gemm_i8g128_imma64x64(const q4_item & it, unsigned char * lds, const q4a_mm & a, const uint8_t * xq,
                                      uint64_t xq_rb) {
    static_assert(NT == 128, "q4k_gemm_i8g128_imma64x64: NT = 128");
#if defined(Q4_CUDA_MMA_SM80)
    constexpr int BM = 64, BN = 64, BK = 64, STR = 80;
    const int     tid  = it.tid();
    const int     warp = tid >> 5;   // 0..3
    const int     lane = tid & 31;
    const int     wm   = warp & 1;   // 0..1 (32 rows each)
    const int     wn   = warp >> 1;  // 0..1 (32 tokens each)
    const int     r0   = it.bx() * BM;
    const int     t0   = it.by() * BN;
    const int     n    = a.w.n_in;
    const int     ng   = n >> 7;
    const int     n_st = ng << 1;

    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr || ng <= 0) {
        return;
    }

    unsigned char * lp  = lds;
    uint8_t *       ws  = q4_lds_take<uint8_t>(lp, 2 * BM * STR);  // 10240 B
    uint8_t *       xs  = q4_lds_take<uint8_t>(lp, 2 * BN * STR);  // 10240 B
    float *         sws = q4_lds_take<float>(lp, 2 * BM);          //   512 B
    float *         sxs = q4_lds_take<float>(lp, 2 * BN);          //   512 B (total 21504 B)

    auto load_step = [&](int st, int step) {
        uint8_t * dst_w = ws + st * (BM * STR);
        uint8_t * dst_x = xs + st * (BN * STR);
        const int k0    = step * BK;
        Q4_UNROLL
        for (int e = tid; e < BM * (BK / 16); e += NT) {
            const int       rr   = e >> 2;
            const int       vv   = e & 3;
            const int       gr   = r0 + rr;
            const bool      ok   = gr < a.w.n_out;
            const uint8_t * gsrc = ok ? (base + (uint64_t) gr * a.w.row_bytes + (uint64_t) (k0 + vv * 16)) : base;
            q4_cp_async16(dst_w + rr * STR + vv * 16, gsrc, ok ? 16 : 0);
        }
        Q4_UNROLL
        for (int e = tid; e < BN * (BK / 16); e += NT) {
            const int       cc   = e >> 2;
            const int       vv   = e & 3;
            const int       gt   = t0 + cc;
            const bool      ok   = gt < a.T;
            const uint8_t * gsrc = ok ? (xq + (uint64_t) gt * xq_rb + (uint64_t) (k0 + vv * 16)) : xq;
            q4_cp_async16(dst_x + cc * STR + vv * 16, gsrc, ok ? 16 : 0);
        }
        q4_cp_async_commit();
    };

    float c[2][4][4];
    Q4_UNROLL
    for (int mi = 0; mi < 2; ++mi) {
        Q4_UNROLL
        for (int nj = 0; nj < 4; ++nj) {
            c[mi][nj][0] = 0.0f; c[mi][nj][1] = 0.0f; c[mi][nj][2] = 0.0f; c[mi][nj][3] = 0.0f;
        }
    }

    const int m_base = wm * 32;
    const int n_base = wn * 32;
    const int g_l    = lane >> 2;
    const int tr     = lane & 3;

    int ci[2][4][4];
    load_step(0, 0);
    for (int step = 0; step < n_st; ++step) {
        const int  st   = step & 1;
        const int  nxt  = st ^ 1;
        const bool more = step + 1 < n_st;
        q4_cp_async_wait0();
        q4_sync(it);
        if (more) {
            load_step(nxt, step + 1);
        }
        if ((step & 1) == 0) {
            Q4_UNROLL
            for (int mi = 0; mi < 2; ++mi) {
                Q4_UNROLL
                for (int nj = 0; nj < 4; ++nj) {
                    ci[mi][nj][0] = 0; ci[mi][nj][1] = 0; ci[mi][nj][2] = 0; ci[mi][nj][3] = 0;
                }
            }
        }
        const uint8_t * w_cur = ws + st * (BM * STR);
        const uint8_t * x_cur = xs + st * (BN * STR);
        Q4_UNROLL
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 32;
            uint32_t  wa0[4], wa1[4], xb0[4], xb1[4];
            q4_ldmatrix4(wa0, &w_cur[(m_base + 0 + (lane & 15)) * STR + k_off + (lane >> 4) * 16]);
            q4_ldmatrix4(wa1, &w_cur[(m_base + 16 + (lane & 15)) * STR + k_off + (lane >> 4) * 16]);
            q4_ldmatrix4(xb0, &x_cur[(n_base + 0 + (lane & 15)) * STR + k_off + (lane >> 4) * 16]);
            q4_ldmatrix4(xb1, &x_cur[(n_base + 16 + (lane & 15)) * STR + k_off + (lane >> 4) * 16]);
            q4_mma_s8_m16n8k32(ci[0][0], wa0, xb0[0], xb0[2]);
            q4_mma_s8_m16n8k32(ci[0][1], wa0, xb0[1], xb0[3]);
            q4_mma_s8_m16n8k32(ci[0][2], wa0, xb1[0], xb1[2]);
            q4_mma_s8_m16n8k32(ci[0][3], wa0, xb1[1], xb1[3]);
            q4_mma_s8_m16n8k32(ci[1][0], wa1, xb0[0], xb0[2]);
            q4_mma_s8_m16n8k32(ci[1][1], wa1, xb0[1], xb0[3]);
            q4_mma_s8_m16n8k32(ci[1][2], wa1, xb1[0], xb1[2]);
            q4_mma_s8_m16n8k32(ci[1][3], wa1, xb1[1], xb1[3]);
        }
        if ((step & 1) == 0) {
            const int grp   = step >> 1;
            const int gslot = grp & 1;
            if (tid < BM) {
                const int gr = r0 + tid;
                sws[gslot * BM + tid] =
                    (gr < a.w.n_out) ? reinterpret_cast<const float *>(base + (uint64_t) gr * a.w.row_bytes + n)[grp]
                                     : 0.0f;
            } else {
                const int cc = tid - BM;
                const int gt = t0 + cc;
                sxs[gslot * BN + cc] =
                    (gt < a.T) ? reinterpret_cast<const float *>(xq + (uint64_t) gt * xq_rb + n)[grp] : 0.0f;
            }
        } else {
            const int     gslot    = (step >> 1) & 1;
            const float * sw_cur   = sws + gslot * BM;
            const float * sx_cur   = sxs + gslot * BN;
            const float   sw_lo[2] = { sw_cur[m_base + 0 + g_l], sw_cur[m_base + 16 + g_l] };
            const float   sw_hi[2] = { sw_cur[m_base + 8 + g_l], sw_cur[m_base + 24 + g_l] };
            Q4_UNROLL
            for (int nj = 0; nj < 4; ++nj) {
                const float sx_lo = sx_cur[n_base + nj * 8 + 2 * tr];
                const float sx_hi = sx_cur[n_base + nj * 8 + 2 * tr + 1];
                Q4_UNROLL
                for (int mi = 0; mi < 2; ++mi) {
                    c[mi][nj][0] = q4_fma((float) ci[mi][nj][0], sw_lo[mi] * sx_lo, c[mi][nj][0]);
                    c[mi][nj][1] = q4_fma((float) ci[mi][nj][1], sw_lo[mi] * sx_hi, c[mi][nj][1]);
                    c[mi][nj][2] = q4_fma((float) ci[mi][nj][2], sw_hi[mi] * sx_lo, c[mi][nj][2]);
                    c[mi][nj][3] = q4_fma((float) ci[mi][nj][3], sw_hi[mi] * sx_hi, c[mi][nj][3]);
                }
            }
        }
    }

    const bool fast_coal = a.cols == nullptr && a.y2 == nullptr && a.col_scale == nullptr &&
                           ((a.ldy & 3) == 0) && (((uintptr_t) a.y & 15u) == 0u) && (r0 + BM <= a.w.n_out) &&
                           (a.epi == q4_epi_none || a.epi == q4_epi_scale || a.epi == q4_epi_scale_silu_lo);
    if (fast_coal) {
        constexpr int EP_STR = BM + 4;  // 64 * 68 * 4 = 17408 B <= 21504 B (1 single pass!)
        float *       ep     = reinterpret_cast<float *>(lds);
        q4_sync(it);
        Q4_UNROLL
        for (int mi = 0; mi < 2; ++mi) {
            const int rl = m_base + mi * 16 + g_l;
            const int rh = rl + 8;
            Q4_UNROLL
            for (int nj = 0; nj < 4; ++nj) {
                const int tl         = n_base + nj * 8 + 2 * tr;
                const int th         = tl + 1;
                ep[tl * EP_STR + rl] = q4kf_apply_epi_fast(a, r0 + rl, c[mi][nj][0]);
                ep[th * EP_STR + rl] = q4kf_apply_epi_fast(a, r0 + rl, c[mi][nj][1]);
                ep[tl * EP_STR + rh] = q4kf_apply_epi_fast(a, r0 + rh, c[mi][nj][2]);
                ep[th * EP_STR + rh] = q4kf_apply_epi_fast(a, r0 + rh, c[mi][nj][3]);
            }
        }
        q4_sync(it);
        constexpr int NV = BM / 4;  // 16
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
    for (int mi = 0; mi < 2; ++mi) {
        const int r_lo = r0 + m_base + mi * 16 + g_l;
        const int r_hi = r_lo + 8;
        Q4_UNROLL
        for (int nj = 0; nj < 4; ++nj) {
            const int t_lo = t0 + n_base + nj * 8 + 2 * tr;
            const int t_hi = t_lo + 1;
            if (r_lo < a.w.n_out && t_lo < a.T) q4k_mm_store<q4::T_BF16>(a, r_lo, t_lo, c[mi][nj][0]);
            if (r_lo < a.w.n_out && t_hi < a.T) q4k_mm_store<q4::T_BF16>(a, r_lo, t_hi, c[mi][nj][1]);
            if (r_hi < a.w.n_out && t_lo < a.T) q4k_mm_store<q4::T_BF16>(a, r_hi, t_lo, c[mi][nj][2]);
            if (r_hi < a.w.n_out && t_hi < a.T) q4k_mm_store<q4::T_BF16>(a, r_hi, t_hi, c[mi][nj][3]);
        }
    }
#else
    (void) it; (void) lds; (void) a; (void) xq; (void) xq_rb;
#endif
}

// Fast 8-warp (256-thread) 64x128x64 INT8 IMMA fused HC up + sigmoid-gated stream mix for T_I8G128 (sm_80+, 31.5 KiB).
// Uses pre-quantized lo (lo_q, lo_rb) via 100% pure cp.async16 for BOTH W_up and lo_q (2x weight reuse vs BN=64).
// X_MODE: 0 = FP32 xn, 1 = BF16 xn (coalesced staged), 2 = T_I8G128 xn (1-pass coalesced 8 KiB staged into xs[st]!).
template <int NT, int X_MODE = 0>
Q4_DEV void q4k_hc_up_mix_i8g128_imma256(const q4_item & it, unsigned char * lds, const q4a_hc_up_mix & a,
                                         const uint8_t * lo_q, uint64_t lo_rb) {
    static_assert(NT == 256, "q4k_hc_up_mix_i8g128_imma256: NT = 256");
#if defined(Q4_CUDA_MMA_SM80)
    constexpr int BM = 64, BN = 128, BK = 64, STR = 80;
    const int     tid  = it.tid();
    const int     warp = tid >> 5;
    const int     lane = tid & 31;
    const int     wm   = warp & 1;   // 0..1 (32 e-cols)
    const int     wn   = warp >> 1;  // 0..3 (32 tokens)
    const int     r0   = it.bx() * BM;
    const int     t0   = it.by() * BN;
    const int     n    = a.n_lo;
    const int     ng   = n >> 7;
    const int     n_st = ng << 1;    // steps per stream
    const int     E    = a.E;
    const int     hc   = a.hc;

    const uint8_t * base = q4d_expert(a.up, 0);
    if (base == nullptr || ng <= 0) {
        return;
    }

    unsigned char * lp  = lds;
    uint8_t *       ws  = q4_lds_take<uint8_t>(lp, 2 * BM * STR);  // 10240 B
    uint8_t *       xs  = q4_lds_take<uint8_t>(lp, 2 * BN * STR);  // 20480 B
    float *         sws = q4_lds_take<float>(lp, 2 * BM);          //   512 B
    float *         sxs = q4_lds_take<float>(lp, 2 * BN);          //  1024 B

    auto load_step = [&](int st, int s, int step) {
        uint8_t * dst_w = ws + st * (BM * STR);
        uint8_t * dst_x = xs + st * (BN * STR);
        const int k0    = step * BK;
        const int s_row = s * E;
        {
            const int       rr   = tid >> 2;
            const int       vv   = tid & 3;
            const int       ge   = r0 + rr;
            const bool      ok   = ge < E;
            const uint8_t * gsrc = ok ? (base + (uint64_t) (s_row + ge) * a.up.row_bytes + (uint64_t) (k0 + vv * 16))
                                      : base;
            q4_cp_async16(dst_w + rr * STR + vv * 16, gsrc, ok ? 16 : 0);
        }
        Q4_UNROLL
        for (int e = tid; e < BN * (BK / 16); e += NT) {
            const int       cc   = e >> 2;
            const int       vv   = e & 3;
            const int       gt   = t0 + cc;
            const bool      ok   = gt < a.T;
            const uint8_t * gsrc = ok ? (lo_q + (uint64_t) gt * lo_rb + (uint64_t) (k0 + vv * 16)) : lo_q;
            q4_cp_async16(dst_x + cc * STR + vv * 16, gsrc, ok ? 16 : 0);
        }
        q4_cp_async_commit();
        if ((step & 1) == 0) {
            const int grp   = step >> 1;
            const int gslot = grp & 1;
            if (tid < BM) {
                const int ge = r0 + tid;
                sws[gslot * BM + tid] =
                    (ge < E) ? reinterpret_cast<const float *>(base + (uint64_t) (s_row + ge) * a.up.row_bytes + n)[grp]
                             : 0.0f;
            } else if (tid < BM + BN) {
                const int cc = tid - BM;
                const int gt = t0 + cc;
                sxs[gslot * BN + cc] =
                    (gt < a.T) ? reinterpret_cast<const float *>(lo_q + (uint64_t) gt * lo_rb + n)[grp] : 0.0f;
            }
        }
    };

    float acc[2][4][4];
    Q4_UNROLL
    for (int mi = 0; mi < 2; ++mi) {
        Q4_UNROLL
        for (int nj = 0; nj < 4; ++nj) {
            acc[mi][nj][0] = 0.0f; acc[mi][nj][1] = 0.0f; acc[mi][nj][2] = 0.0f; acc[mi][nj][3] = 0.0f;
        }
    }

    const int m_base = wm * 32;
    const int n_base = wn * 32;
    const int g_l    = lane >> 2;
    const int tr     = lane & 3;
    const int total  = hc * n_st;

    load_step(0, 0, 0);
    float gate[2][4][4];
    int   ci[2][4][4];
    for (int idx = 0; idx < total; ++idx) {
        const int  s    = idx / n_st;
        const int  step = idx - s * n_st;
        const int  st   = idx & 1;
        const int  nxt  = st ^ 1;
        const bool more = idx + 1 < total;
        if (step == 0) {
            Q4_UNROLL
            for (int mi = 0; mi < 2; ++mi) {
                Q4_UNROLL
                for (int nj = 0; nj < 4; ++nj) {
                    gate[mi][nj][0] = 0.0f; gate[mi][nj][1] = 0.0f; gate[mi][nj][2] = 0.0f; gate[mi][nj][3] = 0.0f;
                }
            }
        }
        q4_cp_async_wait0();
        q4_sync(it);
        if (more) {
            const int ns  = (idx + 1) / n_st;
            const int nsp = (idx + 1) - ns * n_st;
            load_step(nxt, ns, nsp);
        }
        if ((step & 1) == 0) {
            Q4_UNROLL
            for (int mi = 0; mi < 2; ++mi) {
                Q4_UNROLL
                for (int nj = 0; nj < 4; ++nj) {
                    ci[mi][nj][0] = 0; ci[mi][nj][1] = 0; ci[mi][nj][2] = 0; ci[mi][nj][3] = 0;
                }
            }
        }
        const uint8_t * w_cur = ws + st * (BM * STR);
        const uint8_t * x_cur = xs + st * (BN * STR);
        Q4_UNROLL
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 32;
            uint32_t  wa0[4], wa1[4], xb0[4], xb1[4];
            q4_ldmatrix4(wa0, &w_cur[(m_base + 0 + (lane & 15)) * STR + k_off + (lane >> 4) * 16]);
            q4_ldmatrix4(wa1, &w_cur[(m_base + 16 + (lane & 15)) * STR + k_off + (lane >> 4) * 16]);
            q4_ldmatrix4(xb0, &x_cur[(n_base + 0 + (lane & 15)) * STR + k_off + (lane >> 4) * 16]);
            q4_ldmatrix4(xb1, &x_cur[(n_base + 16 + (lane & 15)) * STR + k_off + (lane >> 4) * 16]);
            q4_mma_s8_m16n8k32(ci[0][0], wa0, xb0[0], xb0[2]);
            q4_mma_s8_m16n8k32(ci[0][1], wa0, xb0[1], xb0[3]);
            q4_mma_s8_m16n8k32(ci[0][2], wa0, xb1[0], xb1[2]);
            q4_mma_s8_m16n8k32(ci[0][3], wa0, xb1[1], xb1[3]);
            q4_mma_s8_m16n8k32(ci[1][0], wa1, xb0[0], xb0[2]);
            q4_mma_s8_m16n8k32(ci[1][1], wa1, xb0[1], xb0[3]);
            q4_mma_s8_m16n8k32(ci[1][2], wa1, xb1[0], xb1[2]);
            q4_mma_s8_m16n8k32(ci[1][3], wa1, xb1[1], xb1[3]);
        }
        if ((step & 1) == 1) {
            const int     gslot    = (step >> 1) & 1;
            const float * sw_cur   = sws + gslot * BM;
            const float * sx_cur   = sxs + gslot * BN;
            const float   sw_lo[2] = { sw_cur[m_base + 0 + g_l], sw_cur[m_base + 16 + g_l] };
            const float   sw_hi[2] = { sw_cur[m_base + 8 + g_l], sw_cur[m_base + 24 + g_l] };
            Q4_UNROLL
            for (int nj = 0; nj < 4; ++nj) {
                const float sx_lo = sx_cur[n_base + nj * 8 + 2 * tr];
                const float sx_hi = sx_cur[n_base + nj * 8 + 2 * tr + 1];
                Q4_UNROLL
                for (int mi = 0; mi < 2; ++mi) {
                    gate[mi][nj][0] = q4_fma((float) ci[mi][nj][0], sw_lo[mi] * sx_lo, gate[mi][nj][0]);
                    gate[mi][nj][1] = q4_fma((float) ci[mi][nj][1], sw_lo[mi] * sx_hi, gate[mi][nj][1]);
                    gate[mi][nj][2] = q4_fma((float) ci[mi][nj][2], sw_hi[mi] * sx_lo, gate[mi][nj][2]);
                    gate[mi][nj][3] = q4_fma((float) ci[mi][nj][3], sw_hi[mi] * sx_hi, gate[mi][nj][3]);
                }
            }
        }
        if (step + 1 == n_st) {
            if constexpr (X_MODE == 2) {
                // Coalesced 16-byte staging of T_I8G128 xn[t0..t0+127][s*E + r0..r0+63] into xs[st] (10240 B)
                // and its 128 group scales into ws[st] (512 B <= 5120 B). load_step(nxt) stays in flight on [nxt]!
                q4_sync(it);
                const uint64_t  xn_rb  = q4kf_i8g128_rb((int64_t) hc * E);
                const uint8_t * xn_b   = reinterpret_cast<const uint8_t *>(a.xn);
                const int       xn_grp = (s * E + r0) >> 7;
                int8_t *        sxn    = reinterpret_cast<int8_t *>(xs + st * (BN * STR));
                float *         sxn_sc = reinterpret_cast<float *>(ws + st * (BM * STR));
                Q4_UNROLL
                for (int e = tid; e < BN * (BM / 16); e += NT) {
                    const int cc = e >> 2;
                    const int vv = e & 3;
                    const int gt = t0 + cc;
                    q4_u4     v{ 0u, 0u, 0u, 0u };
                    if (gt < a.T && r0 + vv * 16 + 16 <= E) {
                        v = q4_ld_u4(xn_b + (uint64_t) gt * xn_rb + (uint64_t) (s * E + r0 + vv * 16));
                    }
                    q4_st_u4(sxn + cc * STR + vv * 16, v);
                }
                if (tid < BN) {
                    const int gt = t0 + tid;
                    sxn_sc[tid]  = (gt < a.T) ? reinterpret_cast<const float *>(xn_b + (uint64_t) gt * xn_rb +
                                                                               (uint64_t) (hc * E))[xn_grp]
                                              : 0.0f;
                }
                q4_sync(it);
                Q4_UNROLL
                for (int nj = 0; nj < 4; ++nj) {
                    const int   tl    = n_base + nj * 8 + 2 * tr;
                    const int   th    = tl + 1;
                    const float sc_lo = sxn_sc[tl];
                    const float sc_hi = sxn_sc[th];
                    Q4_UNROLL
                    for (int mi = 0; mi < 2; ++mi) {
                        const int rl = m_base + mi * 16 + g_l;
                        const int rh = rl + 8;
                        acc[mi][nj][0] = q4_fma(q4_sigmoid_fast(gate[mi][nj][0]), (float) sxn[tl * STR + rl] * sc_lo,
                                                acc[mi][nj][0]);
                        acc[mi][nj][1] = q4_fma(q4_sigmoid_fast(gate[mi][nj][1]), (float) sxn[th * STR + rl] * sc_hi,
                                                acc[mi][nj][1]);
                        acc[mi][nj][2] = q4_fma(q4_sigmoid_fast(gate[mi][nj][2]), (float) sxn[tl * STR + rh] * sc_lo,
                                                acc[mi][nj][2]);
                        acc[mi][nj][3] = q4_fma(q4_sigmoid_fast(gate[mi][nj][3]), (float) sxn[th * STR + rh] * sc_hi,
                                                acc[mi][nj][3]);
                    }
                }
            } else {
                const uint16_t * xn16 = reinterpret_cast<const uint16_t *>(a.xn);
                const float *    xn32 = reinterpret_cast<const float *>(a.xn);
                auto ld_xn            = [&](int gt, int ge) -> float {
                    if (gt >= a.T || ge >= E) {
                        return 0.0f;
                    }
                    const int64_t off = ((int64_t) gt * hc + s) * E + ge;
                    if constexpr (X_MODE == 1) {
                        return q4_bf16_to_f32(xn16[off]);
                    } else {
                        return xn32[off];
                    }
                };
                Q4_UNROLL
                for (int mi = 0; mi < 2; ++mi) {
                    const int ge_lo = r0 + m_base + mi * 16 + g_l;
                    const int ge_hi = ge_lo + 8;
                    Q4_UNROLL
                    for (int nj = 0; nj < 4; ++nj) {
                        const int gt_lo = t0 + n_base + nj * 8 + 2 * tr;
                        const int gt_hi = gt_lo + 1;
                        acc[mi][nj][0]  = q4_fma(q4_sigmoid_fast(gate[mi][nj][0]), ld_xn(gt_lo, ge_lo), acc[mi][nj][0]);
                        acc[mi][nj][1]  = q4_fma(q4_sigmoid_fast(gate[mi][nj][1]), ld_xn(gt_hi, ge_lo), acc[mi][nj][1]);
                        acc[mi][nj][2]  = q4_fma(q4_sigmoid_fast(gate[mi][nj][2]), ld_xn(gt_lo, ge_hi), acc[mi][nj][2]);
                        acc[mi][nj][3]  = q4_fma(q4_sigmoid_fast(gate[mi][nj][3]), ld_xn(gt_hi, ge_hi), acc[mi][nj][3]);
                    }
                }
            }
        }
    }

    constexpr int EP_STR = BM + 4;  // 64 * 68 * 4 = 17408 B <= 32256 B
    float *       ep     = reinterpret_cast<float *>(lds);
    const int     n_pass = (t0 + 64 < a.T) ? 2 : 1;
    for (int pass = 0; pass < n_pass; ++pass) {
        q4_sync(it);
        if ((wn >> 1) == pass) {
            const int lb = (wn & 1) * 32;
            Q4_UNROLL
            for (int mi = 0; mi < 2; ++mi) {
                const int rl = m_base + mi * 16 + g_l;
                const int rh = rl + 8;
                Q4_UNROLL
                for (int nj = 0; nj < 4; ++nj) {
                    const int tl         = lb + nj * 8 + 2 * tr;
                    const int th         = tl + 1;
                    ep[tl * EP_STR + rl] = acc[mi][nj][0] * a.alpha;
                    ep[th * EP_STR + rl] = acc[mi][nj][1] * a.alpha;
                    ep[tl * EP_STR + rh] = acc[mi][nj][2] * a.alpha;
                    ep[th * EP_STR + rh] = acc[mi][nj][3] * a.alpha;
                }
            }
        }
        q4_sync(it);
        if (r0 + BM <= E && ((E & 3) == 0) && (((uintptr_t) a.y & 15u) == 0u)) {
            constexpr int NV = BM / 4;
            Q4_UNROLL
            for (int e = tid; e < 64 * NV; e += NT) {
                const int tc = e / NV;
                const int rc = (e % NV) * 4;
                const int gt = t0 + pass * 64 + tc;
                if (gt < a.T) {
                    q4_st_f4(a.y + (int64_t) gt * E + (r0 + rc), q4_ld_f4(&ep[tc * EP_STR + rc]));
                }
            }
        } else {
            for (int e = tid; e < 64 * BM; e += NT) {
                const int tc = e / BM;
                const int rc = e % BM;
                const int gt = t0 + pass * 64 + tc;
                const int ge = r0 + rc;
                if (gt < a.T && ge < E) {
                    a.y[(int64_t) gt * E + ge] = ep[tc * EP_STR + rc];
                }
            }
        }
    }
#else
    (void) it; (void) lds; (void) a; (void) lo_q; (void) lo_rb;
#endif
}

// Fast 8-warp (256-thread) 64x64x64 INT8 IMMA fused HC up + mix specialized for n_lo == 256, hc == 4 (32.25 KiB smem -> 3 CTAs/SM):
// Keeps all lo_q[64][256] resident in smem ONCE (8-way XOR swizzle, 0 bank conflicts, 4x fewer lo_q DRAM reads),
// overlaps cp.async16 of T_I8G128 xn[s] behind step 2->3 MMA (0 extra barriers), halves live acc regs (48 vs 96).
template <int NT, int X_MODE = 2>
Q4_DEV void q4k_hc_up_mix_i8g128_imma256_n256(const q4_item & it, unsigned char * lds, const q4a_hc_up_mix & a,
                                              const uint8_t * lo_q, uint64_t lo_rb) {
    static_assert(NT == 256, "q4k_hc_up_mix_i8g128_imma256_n256: NT = 256");
#if defined(Q4_CUDA_MMA_SM80)
    constexpr int BM = 64, BN = 64, BK = 64, STR = 80;
    const int     tid  = it.tid();
    const int     warp = tid >> 5;   // 0..7
    const int     lane = tid & 31;
    const int     wm   = warp & 1;   // 0..1 (32 e-cols)
    const int     wn   = warp >> 1;  // 0..3 (16 tokens)
    // 2D L2 CTA swizzle (GM = 4): keeps 4 W_up slabs (256 KB) + 256B contiguous xn cachelines L2-resident across all T
    constexpr int GM     = 4;
    const int     n_bx   = it.nbx();
    const int     n_by   = it.nby();
    const int     lin    = it.by() * n_bx + it.bx();
    const int     grp_sz = GM * n_by;
    const int     grp    = lin / grp_sz;
    const int     rem    = lin - grp * grp_sz;
    const int     bx0    = grp * GM;
    const int     gm_eff = (bx0 + GM <= n_bx) ? GM : (n_bx - bx0);
    const int     by_s   = rem / gm_eff;
    const int     bx_s   = bx0 + (rem - by_s * gm_eff);
    const int     r0     = bx_s * BM;
    const int     t0     = by_s * BN;
    const int     E    = a.E;

    const uint8_t * base = q4d_expert(a.up, 0);
    if (base == nullptr) {
        return;
    }

    unsigned char * lp     = lds;
    uint8_t *       xs_all = q4_lds_take<uint8_t>(lp, BN * 256);      // 16384 B (8-way XOR swizzle, 0 bank conflicts)
    uint8_t *       ws     = q4_lds_take<uint8_t>(lp, 2 * BM * STR);  // 10240 B (double-buffered W_up)
    int8_t *        sxn    = q4_lds_take<int8_t>(lp, BN * BM);        //  4096 B (XOR-swizzled overlapped xn[s])
    float *         sxs    = q4_lds_take<float>(lp, 2 * BN);          //   512 B (lo_q group scales, loaded once)
    float *         sws    = q4_lds_take<float>(lp, 2 * BM);          //   512 B (W_up group scales)
    float *         sxn_sc = q4_lds_take<float>(lp, BN);              //   256 B (total 32000 B -> true 3 CTAs/SM!)

    const uint64_t  xn_rb = X_MODE == 2 ? q4kf_i8g128_rb((int64_t) 4 * E) : 0u;
    const uint8_t * xn_b  = reinterpret_cast<const uint8_t *>(a.xn);

    // Stage all lo_q[64][256] ONCE via cp.async16 + W_up(s=0, step=0)
    Q4_UNROLL
    for (int e = tid; e < BN * 16; e += NT) {
        const int       cc   = e >> 4;
        const int       c16  = e & 15;
        const int       gt   = t0 + cc;
        const bool      ok   = gt < a.T;
        const uint8_t * gsrc = ok ? (lo_q + (uint64_t) gt * lo_rb + (uint64_t) (c16 << 4)) : lo_q;
        q4_cp_async16(xs_all + cc * 256 + ((c16 ^ (cc & 7)) << 4), gsrc, ok ? 16 : 0);
    }
    auto stage_w = [&](int st, int s, int step) {
        uint8_t *       dst_w = ws + st * (BM * STR);
        const int       rr    = tid >> 2;
        const int       vv    = tid & 3;
        const int       ge    = r0 + rr;
        const bool      ok    = ge < E;
        const uint8_t * gsrc =
            ok ? (base + (uint64_t) (s * E + ge) * a.up.row_bytes + (uint64_t) (step * BK + vv * 16)) : base;
        q4_cp_async16(dst_w + rr * STR + vv * 16, gsrc, ok ? 16 : 0);
    };
    stage_w(0, 0, 0);
    q4_cp_async_commit();
    if (tid < 2 * BN) {
        const int grp = tid >> 6;
        const int cc  = tid & 63;
        const int gt  = t0 + cc;
        sxs[tid]      = (gt < a.T) ? reinterpret_cast<const float *>(lo_q + (uint64_t) gt * lo_rb + 256)[grp] : 0.0f;
    }

    float acc[2][2][4];
    Q4_UNROLL
    for (int mi = 0; mi < 2; ++mi) {
        Q4_UNROLL
        for (int nj = 0; nj < 2; ++nj) {
            acc[mi][nj][0] = 0.0f; acc[mi][nj][1] = 0.0f; acc[mi][nj][2] = 0.0f; acc[mi][nj][3] = 0.0f;
        }
    }

    const int m_base = wm * 32;
    const int n_base = wn * 16;
    const int g_l    = lane >> 2;
    const int tr     = lane & 3;

    float gate[2][2][4];
    int   ci[2][2][4];
    for (int idx = 0; idx < 16; ++idx) {
        const int  s    = idx >> 2;
        const int  step = idx & 3;
        const int  st   = idx & 1;
        const int  nxt  = st ^ 1;
        q4_cp_async_wait0();
        q4_sync(it);
        if (idx + 1 < 16) {
            stage_w(nxt, (idx + 1) >> 2, (idx + 1) & 3);
            if constexpr (X_MODE == 2) {
                if (step == 2) {
                    const int       cc   = tid >> 2;
                    const int       vv   = tid & 3;
                    const int       gt   = t0 + cc;
                    const bool      ok   = (gt < a.T) && (r0 + vv * 16 + 16 <= E);
                    const uint8_t * gsrc =
                        ok ? (xn_b + (uint64_t) gt * xn_rb + (uint64_t) (s * E + r0 + vv * 16)) : xn_b;
                    q4_cp_async16(sxn + cc * BM + ((vv ^ (cc & 3)) << 4), gsrc, ok ? 16 : 0);
                }
            }
            q4_cp_async_commit();
        }
        if (step == 0) {
            Q4_UNROLL
            for (int mi = 0; mi < 2; ++mi) {
                Q4_UNROLL
                for (int nj = 0; nj < 2; ++nj) {
                    gate[mi][nj][0] = 0.0f; gate[mi][nj][1] = 0.0f; gate[mi][nj][2] = 0.0f; gate[mi][nj][3] = 0.0f;
                }
            }
        }
        if ((step & 1) == 0) {
            Q4_UNROLL
            for (int mi = 0; mi < 2; ++mi) {
                Q4_UNROLL
                for (int nj = 0; nj < 2; ++nj) {
                    ci[mi][nj][0] = 0; ci[mi][nj][1] = 0; ci[mi][nj][2] = 0; ci[mi][nj][3] = 0;
                }
            }
        }
        const uint8_t * w_cur = ws + st * (BM * STR);
        const int       xr    = n_base + (lane & 15);
        Q4_UNROLL
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 32;
            const int xc    = (step << 2) + (ks << 1) + (lane >> 4);
            uint32_t  wa0[4], wa1[4], xb0[4];
            q4_ldmatrix4(wa0, &w_cur[(m_base + 0 + (lane & 15)) * STR + k_off + (lane >> 4) * 16]);
            q4_ldmatrix4(wa1, &w_cur[(m_base + 16 + (lane & 15)) * STR + k_off + (lane >> 4) * 16]);
            q4_ldmatrix4(xb0, &xs_all[xr * 256 + ((xc ^ (xr & 7)) << 4)]);
            q4_mma_s8_m16n8k32(ci[0][0], wa0, xb0[0], xb0[2]);
            q4_mma_s8_m16n8k32(ci[0][1], wa0, xb0[1], xb0[3]);
            q4_mma_s8_m16n8k32(ci[1][0], wa1, xb0[0], xb0[2]);
            q4_mma_s8_m16n8k32(ci[1][1], wa1, xb0[1], xb0[3]);
        }
        if ((step & 1) == 0) {
            const int grp = step >> 1;
            if (tid < BM) {
                const int ge = r0 + tid;
                sws[grp * BM + tid] =
                    (ge < E) ? reinterpret_cast<const float *>(base + (uint64_t) (s * E + ge) * a.up.row_bytes + 256)[grp]
                             : 0.0f;
            } else if constexpr (X_MODE == 2) {
                if (step == 2 && tid < BM + BN) {
                    const int cc     = tid - BM;
                    const int gt     = t0 + cc;
                    const int xn_grp = (s * E + r0) >> 7;
                    sxn_sc[cc]       = (gt < a.T) ? reinterpret_cast<const float *>(xn_b + (uint64_t) gt * xn_rb +
                                                                                    (uint64_t) (4 * E))[xn_grp]
                                                  : 0.0f;
                }
            }
        } else {
            const int     grp      = step >> 1;
            const float * sw_cur   = sws + grp * BM;
            const float * sx_cur   = sxs + grp * BN;
            const float   sw_lo[2] = { sw_cur[m_base + 0 + g_l], sw_cur[m_base + 16 + g_l] };
            const float   sw_hi[2] = { sw_cur[m_base + 8 + g_l], sw_cur[m_base + 24 + g_l] };
            Q4_UNROLL
            for (int nj = 0; nj < 2; ++nj) {
                const float sx_lo = sx_cur[n_base + nj * 8 + 2 * tr];
                const float sx_hi = sx_cur[n_base + nj * 8 + 2 * tr + 1];
                Q4_UNROLL
                for (int mi = 0; mi < 2; ++mi) {
                    gate[mi][nj][0] = q4_fma((float) ci[mi][nj][0], sw_lo[mi] * sx_lo, gate[mi][nj][0]);
                    gate[mi][nj][1] = q4_fma((float) ci[mi][nj][1], sw_lo[mi] * sx_hi, gate[mi][nj][1]);
                    gate[mi][nj][2] = q4_fma((float) ci[mi][nj][2], sw_hi[mi] * sx_lo, gate[mi][nj][2]);
                    gate[mi][nj][3] = q4_fma((float) ci[mi][nj][3], sw_hi[mi] * sx_hi, gate[mi][nj][3]);
                }
            }
        }
        if (step == 3) {
            if constexpr (X_MODE == 2) {
                Q4_UNROLL
                for (int nj = 0; nj < 2; ++nj) {
                    const int   tl    = n_base + nj * 8 + 2 * tr;
                    const int   th    = tl + 1;
                    const float sc_lo = sxn_sc[tl];
                    const float sc_hi = sxn_sc[th];
                    Q4_UNROLL
                    for (int mi = 0; mi < 2; ++mi) {
                        const int rl = m_base + mi * 16 + g_l;
                        const int rh = rl + 8;
                        acc[mi][nj][0] = q4_fma(q4_sigmoid_fast(gate[mi][nj][0]), (float) sxn[tl * BM + (rl ^ ((tl & 3) << 4))] * sc_lo,
                                                acc[mi][nj][0]);
                        acc[mi][nj][1] = q4_fma(q4_sigmoid_fast(gate[mi][nj][1]), (float) sxn[th * BM + (rl ^ ((th & 3) << 4))] * sc_hi,
                                                acc[mi][nj][1]);
                        acc[mi][nj][2] = q4_fma(q4_sigmoid_fast(gate[mi][nj][2]), (float) sxn[tl * BM + (rh ^ ((tl & 3) << 4))] * sc_lo,
                                                acc[mi][nj][2]);
                        acc[mi][nj][3] = q4_fma(q4_sigmoid_fast(gate[mi][nj][3]), (float) sxn[th * BM + (rh ^ ((th & 3) << 4))] * sc_hi,
                                                acc[mi][nj][3]);
                    }
                }
            } else {
                const uint16_t * xn16 = reinterpret_cast<const uint16_t *>(a.xn);
                const float *    xn32 = reinterpret_cast<const float *>(a.xn);
                auto ld_xn            = [&](int gt, int ge) -> float {
                    if (gt >= a.T || ge >= E) {
                        return 0.0f;
                    }
                    const int64_t off = ((int64_t) gt * 4 + s) * E + ge;
                    if constexpr (X_MODE == 1) {
                        return q4_bf16_to_f32(xn16[off]);
                    } else {
                        return xn32[off];
                    }
                };
                Q4_UNROLL
                for (int mi = 0; mi < 2; ++mi) {
                    const int ge_lo = r0 + m_base + mi * 16 + g_l;
                    const int ge_hi = ge_lo + 8;
                    Q4_UNROLL
                    for (int nj = 0; nj < 2; ++nj) {
                        const int gt_lo = t0 + n_base + nj * 8 + 2 * tr;
                        const int gt_hi = gt_lo + 1;
                        acc[mi][nj][0]  = q4_fma(q4_sigmoid_fast(gate[mi][nj][0]), ld_xn(gt_lo, ge_lo), acc[mi][nj][0]);
                        acc[mi][nj][1]  = q4_fma(q4_sigmoid_fast(gate[mi][nj][1]), ld_xn(gt_hi, ge_lo), acc[mi][nj][1]);
                        acc[mi][nj][2]  = q4_fma(q4_sigmoid_fast(gate[mi][nj][2]), ld_xn(gt_lo, ge_hi), acc[mi][nj][2]);
                        acc[mi][nj][3]  = q4_fma(q4_sigmoid_fast(gate[mi][nj][3]), ld_xn(gt_hi, ge_hi), acc[mi][nj][3]);
                    }
                }
            }
        }
    }

    constexpr int EP_STR = BM + 4;  // 64 * 68 * 4 = 17408 B <= 33024 B (1 single pass!)
    float *       ep     = reinterpret_cast<float *>(lds);
    q4_sync(it);
    Q4_UNROLL
    for (int mi = 0; mi < 2; ++mi) {
        const int rl = m_base + mi * 16 + g_l;
        const int rh = rl + 8;
        Q4_UNROLL
        for (int nj = 0; nj < 2; ++nj) {
            const int tl         = n_base + nj * 8 + 2 * tr;
            const int th         = tl + 1;
            ep[tl * EP_STR + rl] = acc[mi][nj][0] * a.alpha;
            ep[th * EP_STR + rl] = acc[mi][nj][1] * a.alpha;
            ep[tl * EP_STR + rh] = acc[mi][nj][2] * a.alpha;
            ep[th * EP_STR + rh] = acc[mi][nj][3] * a.alpha;
        }
    }
    q4_sync(it);
    if (r0 + BM <= E && ((E & 3) == 0) && (((uintptr_t) a.y & 15u) == 0u)) {
        constexpr int NV = BM / 4;
        Q4_UNROLL
        for (int e = tid; e < BN * NV; e += NT) {
            const int tc = e / NV;
            const int rc = (e % NV) * 4;
            const int gt = t0 + tc;
            if (gt < a.T) {
                const q4_f4 v = q4_ld_f4(&ep[tc * EP_STR + rc]);
                float *     p = a.y + (int64_t) gt * E + (r0 + rc);
#if defined(__CUDA_ARCH__)
                asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                             :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
                q4_st_f4(p, v);
#endif
            }
        }
    } else {
        for (int e = tid; e < BN * BM; e += NT) {
            const int tc = e / BM;
            const int rc = e % BM;
            const int gt = t0 + tc;
            const int ge = r0 + rc;
            if (gt < a.T && ge < E) {
                a.y[(int64_t) gt * E + ge] = ep[tc * EP_STR + rc];
            }
        }
    }
#else
    (void) it; (void) lds; (void) a; (void) lo_q; (void) lo_rb;
#endif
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
    if constexpr (Q4_WARP == 32) {
        // Fast 10-round warp-extract (50 shuffles vs 400 top_insert swaps) + 1-barrier warp-0 merge of 8 sorted lists!
        constexpr int NW  = NT / 32;
        const int     wid = it.tid() >> 5;
        const int     ln  = it.tid() & 31;
        q4a_top *     tab = q4_lds_take<q4a_top>(lds, (size_t) NW * Q4A_DRAFT_K);
        Q4_UNROLL
        for (int r = 0; r < Q4A_DRAFT_K; ++r) {
            float   bv = ov[0];
            int32_t bi = oi[0];
            int32_t wl = ln;
            Q4_UNROLL
            for (int d = 16; d >= 1; d >>= 1) {
                const float   tv = q4_shfl_xor(it, bv, d);
                const int32_t ti = q4_shfl_xor(it, bi, d);
                const int32_t tl = q4_shfl_xor(it, wl, d);
                if (q4kf_top_before(tv, ti, bv, bi)) {
                    bv = tv;
                    bi = ti;
                    wl = tl;
                }
            }
            if (ln == 0) {
                tab[(size_t) wid * Q4A_DRAFT_K + r].v  = bv;
                tab[(size_t) wid * Q4A_DRAFT_K + r].id = bi;
            }
            if (ln == wl) {
                Q4_UNROLL
                for (int j = 0; j < Q4A_DRAFT_K - 1; ++j) {
                    ov[j] = ov[j + 1];
                    oi[j] = oi[j + 1];
                }
                ov[Q4A_DRAFT_K - 1] = q4_neg_inf();
                oi[Q4A_DRAFT_K - 1] = -1;
            }
        }
        q4_sync(it);
        if (wid == 0) {
            int     p  = 0;
            float   cv = (ln < NW) ? tab[(size_t) ln * Q4A_DRAFT_K].v : q4_neg_inf();
            int32_t ci = (ln < NW) ? tab[(size_t) ln * Q4A_DRAFT_K].id : -1;
            Q4_UNROLL
            for (int r = 0; r < Q4A_DRAFT_K; ++r) {
                float   bv = cv;
                int32_t bi = ci;
                int32_t wl = ln;
                Q4_UNROLL
                for (int d = NW / 2; d >= 1; d >>= 1) {
                    const float   tv = q4_shfl_xor(it, bv, d);
                    const int32_t ti = q4_shfl_xor(it, bi, d);
                    const int32_t tl = q4_shfl_xor(it, wl, d);
                    if (q4kf_top_before(tv, ti, bv, bi)) {
                        bv = tv;
                        bi = ti;
                        wl = tl;
                    }
                }
                if (ln == 0) {
                    out_part[(size_t) it.bx() * Q4A_DRAFT_K + r].v  = bv;
                    out_part[(size_t) it.bx() * Q4A_DRAFT_K + r].id = bi;
                }
                if (ln == wl && ln < NW) {
                    ++p;
                    if (p < Q4A_DRAFT_K) {
                        cv = tab[(size_t) ln * Q4A_DRAFT_K + p].v;
                        ci = tab[(size_t) ln * Q4A_DRAFT_K + p].id;
                    } else {
                        cv = q4_neg_inf();
                        ci = -1;
                    }
                }
            }
        }
        return;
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
    if constexpr (Q4_WARP == 32 && NB == 64) {
        // Fast 1-warp 64-way sorted stream merge (2 streams/lane, 10 rounds of 5-shfl max -> ~1.2 us vs 8.7 us!).
        if (it.tid() < 32) {
            const int ln = it.tid();
            int       p0 = 0, p1 = 0;
            float     v0 = tab[(size_t) ln * Q4A_DRAFT_K].v;
            int32_t   i0 = tab[(size_t) ln * Q4A_DRAFT_K].id;
            float     v1 = tab[(size_t) (ln + 32) * Q4A_DRAFT_K].v;
            int32_t   i1 = tab[(size_t) (ln + 32) * Q4A_DRAFT_K].id;
            Q4_UNROLL
            for (int r = 0; r < Q4A_DRAFT_K; ++r) {
                const bool pick1 = q4kf_top_before(v1, i1, v0, i0);
                float      bv    = pick1 ? v1 : v0;
                int32_t    bi    = pick1 ? i1 : i0;
                int        wb    = pick1 ? (ln + 32) : ln;
                Q4_UNROLL
                for (int d = 16; d >= 1; d >>= 1) {
                    const float   ov = q4_shfl_xor(it, bv, d);
                    const int32_t oi = q4_shfl_xor(it, bi, d);
                    const int     ob = q4_shfl_xor(it, wb, d);
                    if (q4kf_top_before(ov, oi, bv, bi)) {
                        bv = ov;
                        bi = oi;
                        wb = ob;
                    }
                }
                if (ln == 0) {
                    out[r].v  = bv;
                    out[r].id = bi;
                }
                if (wb == ln) {
                    ++p0;
                    if (p0 < Q4A_DRAFT_K) {
                        v0 = tab[(size_t) ln * Q4A_DRAFT_K + p0].v;
                        i0 = tab[(size_t) ln * Q4A_DRAFT_K + p0].id;
                    } else {
                        v0 = q4_neg_inf();
                        i0 = -1;
                    }
                } else if (wb == ln + 32) {
                    ++p1;
                    if (p1 < Q4A_DRAFT_K) {
                        v1 = tab[(size_t) (ln + 32) * Q4A_DRAFT_K + p1].v;
                        i1 = tab[(size_t) (ln + 32) * Q4A_DRAFT_K + p1].id;
                    } else {
                        v1 = q4_neg_inf();
                        i1 = -1;
                    }
                }
            }
        }
    } else {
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
