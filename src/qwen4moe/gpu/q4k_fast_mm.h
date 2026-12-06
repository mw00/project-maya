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
#include "q4a_mm.h"
#include "q4a_norm.h"
#include "q4k_gemv.h"

#include <cstdint>

constexpr size_t q4kf_bf16_gemm_lds    = (size_t) 2 * 2 * 64 * 40 * sizeof(uint16_t);        // 20480 bytes (BM=64)
constexpr size_t q4kf_bf16_gemm32_lds  = (size_t) 2 * (32 + 64) * 40 * sizeof(uint16_t);    // 15360 bytes (BM=32)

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
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = q4kf_row_sum<NT, RPB>(it, acc[t], red);
    }
    if (live && lane < a.T) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (lane == t) {
                q4k_mm_store<TYPE>(a, r, t, acc[t]);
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

template <int NT, uint32_t TYPE, int MAX_R>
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
    const float * xr    = a.x + (int64_t) q4k_mm_col(a, t) * a.ldx;
    float         acc[MAX_R];
    Q4_UNROLL
    for (int r = 0; r < MAX_R; ++r) {
        acc[r] = 0.0f;
    }
    if constexpr (TYPE == q4::T_BF16) {
        const bool aligned = ((n & 7) == 0) && ((a.w.row_bytes & 15u) == 0u) && (((uintptr_t) base & 15u) == 0u) &&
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
        const bool aligned = ((n & 3) == 0) && ((a.w.row_bytes & 15u) == 0u) && (((uintptr_t) base & 15u) == 0u) &&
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
// Double-buffered cp.async for BF16 weights + 1-sync double-buffered x staging.

template <int NT, uint32_t TYPE, int BM = 64>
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
    const bool x_fast_ld = ((a.ldx & 3) == 0) && (((uintptr_t) a.x & 15u) == 0u);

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
                q4_cp_async_commit();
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
        } else {  // T_F32 -> BF16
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

    const int n_steps = (n + BK - 1) / BK;
    if (n_steps > 0) {
        load_w(0, 0);
        load_x(0, 0);
    }

    const int m_base = wm * (WM_TILES * 16);
    const int n_base = wn * 32;

    for (int step = 0; step < n_steps; ++step) {
        const int  st   = step & 1;
        const int  nxt  = st ^ 1;
        const bool more = step + 1 < n_steps;
        if (w_fast_cp) {
            if (more) {
                load_w(nxt, (step + 1) * BK);
                q4_cp_async_wait1();
            } else {
                q4_cp_async_wait0();
            }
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

        if (more) {
            if (!w_fast_cp) {
                load_w(nxt, (step + 1) * BK);
            }
            load_x(nxt, (step + 1) * BK);
        }
    }

    const int g  = lane >> 2;
    const int tr = lane & 3;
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

template <int NT, int RPB>
Q4_DEV void q4k_norm_fast(const q4_item & it, unsigned char * lds, const q4a_norm & a) {
    constexpr int TPR  = NT / RPB;
    const int     tid  = it.tid();
    const int     rloc = tid / TPR;
    const int     lane = tid % TPR;
    const int     r    = it.bx() * RPB + rloc;
    const bool    live = r < a.rows;
    const int     n    = a.n;

    const float * xr = live ? (a.x + (int64_t) r * a.ldx) : nullptr;
    float *       yr = live ? (a.y + (int64_t) r * a.ldy) : nullptr;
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
