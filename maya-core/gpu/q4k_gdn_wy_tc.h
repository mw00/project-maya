// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
// Spec: docs/maya-core/spec/backend-table.md
//
// gpu/q4k_gdn_wy_tc.h - paired-head, 1-pass scaled FP16 Tensor-Core chunked WY GDN prefill kernels
// (q4k_gdn_wy_mat_tc<NT, C, PAIR> and q4k_gdn_wy_state_tc<NT, C, TILE_S>) for CUDA sm_70, sm_75, sm_80+ and AMD HIP
// RDNA 3/3.5/4 WMMA. Included from gpu/q4k_gdn.h. Fast mode only (never under --repeatable).
//
// Key design:
//   - Compact 256B-aligned FP16+FP32 chunk scratch (1.82 MiB/chunk for Qwen4 -> 58.25 MiB for 32 chunks / 2,048 tok,
//     fitting in a single pass inside the 64 MiB w16 scratch with zero extra VRAM).
//   - PAIR == 2 (when Hv == 2 * Hk): Stage 1 (K/Q quant + K16/Q16 mirror + K*K^T + Q*K^T) runs ONCE per key head
//     for both value heads (h = kh and h = kh + Hk).
//   - wy_state_tc loads pre-quantized Wk16, Q16, Wq16, K16 and Uv16 directly via 128-bit vector loads (zero redundant
//     per-CTA FP32->FP16 quantization of Wk, Q, Wq, or K; scK folded into Ut in Step 3).

#pragma once

#include "q4k_gdn.h"

template <int NT, int C, int PAIR = 1, bool X_F16 = false>
Q4_DEV void q4k_gdn_wy_mat_tc(const q4_item & it, unsigned char * lds, const q4a_gdn a, int chunk0) {
    static_assert(NT == 256 && C == 64 && (PAIR == 1 || PAIR == 2),
                  "q4k_gdn_wy_mat_tc: NT = 256, C = 64, PAIR = 1 or 2");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const int T_raw = a.seq.step->T;
    const int T     = (a.st.snap_prev != nullptr && T_raw >= 2) ? (T_raw - 1) : T_raw;
    const int c_loc = it.bx();
    const int c     = chunk0 + c_loc;
    const int h0    = it.by();
    const int t0    = c * C;
    if (t0 >= T) {
        return;
    }
    const int  Cc       = q4_min(C, T - t0);
    const int  S        = a.S;
    const int  Hk       = a.Hk;
    const int  Hv       = a.Hv;
    const int  kh       = (PAIR == 2) ? h0 : (h0 % Hk);
    const bool write_kq = (PAIR == 2) || (h0 < Hk);
    const int  kd       = q4a_gdn_kd(a);
    const int  cd       = q4a_gdn_cd(a);
    const int  tid      = it.tid();
    const int  warp     = tid >> 5;
    const int  lane     = tid & 31;

    uint8_t *                   wy_raw = reinterpret_cast<uint8_t *>(a.wy);
    const q4k_gdn_wy_tc_kh_ptrs kp     = q4k_gdn_wy_tc_get_kh(wy_raw, c_loc, kh, Hk, Hv, S);

    const float *    xk   = a.x + (size_t) t0 * cd + kd + kh * S;
    const float *    xq   = a.x + (size_t) t0 * cd + kh * S;
    const uint16_t * xk16 = reinterpret_cast<const uint16_t *>(a.x) + (size_t) t0 * cd + kd + kh * S;
    const uint16_t * xq16 = reinterpret_cast<const uint16_t *>(a.x) + (size_t) t0 * cd + kh * S;

    constexpr size_t P_H       = (size_t) C * Q4_GDN_SWZ_KSTR;
    uint16_t *       smA       = reinterpret_cast<uint16_t *>(lds);
    uint16_t *       smB       = smA + P_H;
    float *          scA       = reinterpret_cast<float *>(lds + 2u * P_H * sizeof(uint16_t));
    float *          scB       = scA + C;
    float *          smCol     = scB + C;
    float *          smRowMax  = smCol + 8u * C;
    float *          smScK     = smRowMax + 2u * C;
    float *          smBw_keep = reinterpret_cast<float *>(lds + 20480u);
    float *          smBv_keep = smBw_keep + C;
    float *          smKQ_save = reinterpret_cast<float *>(lds + 32768u);

    const int w_m = warp >> 1;
    const int w_n = warp & 1;
    const int y0  = w_m * 16;
    const int x0  = w_n * 32;

    // Stage 1 (ONCE per key head): scoped so acc_kk/acc_qk (32 regs) die before the pi loop -> STACK:0!
    {
        float acc_kk[4][4], acc_qk[4][4];
        Q4_UNROLL
        for (int nt = 0; nt < 4; ++nt) {
            Q4_UNROLL
            for (int i = 0; i < 4; ++i) {
                acc_kk[nt][i] = 0.0f;
                acc_qk[nt][i] = 0.0f;
            }
        }

        for (int i0 = 0; i0 < S; i0 += 64) {
            const int slab   = i0 >> 6;
            const int ks_lim = q4_min(64, S - i0);
            const int r      = tid >> 2;
            const int seg    = tid & 3;
            const int col0   = seg * 16;
            {
                float kv[16];
                if constexpr (X_F16) {
                    const uint16_t * rkp16 = xk16 + (size_t) r * cd + i0 + col0;
                    if (r < Cc && col0 + 16 <= ks_lim) {
                        const uint4 * p4 = reinterpret_cast<const uint4 *>(rkp16);
                        Q4_UNROLL
                        for (int g = 0; g < 2; ++g) {
                            const uint4  u  = p4[g];
                            const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
                            const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
                            const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&u.z));
                            const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&u.w));
                            kv[8 * g + 0] = f0.x; kv[8 * g + 1] = f0.y;
                            kv[8 * g + 2] = f1.x; kv[8 * g + 3] = f1.y;
                            kv[8 * g + 4] = f2.x; kv[8 * g + 5] = f2.y;
                            kv[8 * g + 6] = f3.x; kv[8 * g + 7] = f3.y;
                        }
                    } else {
                        Q4_UNROLL
                        for (int j = 0; j < 16; ++j) {
                            kv[j] = (r < Cc && col0 + j < ks_lim)
                                        ? __half2float(*reinterpret_cast<const __half *>(rkp16 + j))
                                        : 0.0f;
                        }
                    }
                } else {
                    const float * rkp = xk + (size_t) r * cd + i0 + col0;
                    if (r < Cc && col0 + 16 <= ks_lim) {
                        const float4 * p4 = reinterpret_cast<const float4 *>(rkp);
                        Q4_UNROLL
                        for (int j = 0; j < 4; ++j) {
                            const float4 f = p4[j];
                            kv[4 * j + 0]  = f.x;
                            kv[4 * j + 1]  = f.y;
                            kv[4 * j + 2]  = f.z;
                            kv[4 * j + 3]  = f.w;
                        }
                    } else {
                        Q4_UNROLL
                        for (int j = 0; j < 16; ++j) {
                            kv[j] = (r < Cc && col0 + j < ks_lim) ? rkp[j] : 0.0f;
                        }
                    }
                }
                uint16_t * g_k = write_kq ? (kp.K16 + (size_t) r * (size_t) S + i0 + col0) : nullptr;
                q4k_gdn_quant_row4_16_1p_swz(it, kv, seg, smA + (size_t) r * Q4_GDN_SWZ_KSTR, r, seg * 2, &scA[r], g_k,
                                             col0, ks_lim);
                if (write_kq && seg == 0) {
                    kp.scK[(size_t) slab * C + r] = scA[r];
                }
            }
            {
                float qv[16];
                if constexpr (X_F16) {
                    const uint16_t * rqp16 = xq16 + (size_t) r * cd + i0 + col0;
                    if (r < Cc && col0 + 16 <= ks_lim) {
                        const uint4 * p4 = reinterpret_cast<const uint4 *>(rqp16);
                        Q4_UNROLL
                        for (int g = 0; g < 2; ++g) {
                            const uint4  u  = p4[g];
                            const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&u.x));
                            const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&u.y));
                            const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(&u.z));
                            const float2 f3 = __half22float2(*reinterpret_cast<const __half2 *>(&u.w));
                            qv[8 * g + 0] = f0.x; qv[8 * g + 1] = f0.y;
                            qv[8 * g + 2] = f1.x; qv[8 * g + 3] = f1.y;
                            qv[8 * g + 4] = f2.x; qv[8 * g + 5] = f2.y;
                            qv[8 * g + 6] = f3.x; qv[8 * g + 7] = f3.y;
                        }
                    } else {
                        Q4_UNROLL
                        for (int j = 0; j < 16; ++j) {
                            qv[j] = (r < Cc && col0 + j < ks_lim)
                                        ? __half2float(*reinterpret_cast<const __half *>(rqp16 + j))
                                        : 0.0f;
                        }
                    }
                } else {
                    const float * rqp = xq + (size_t) r * cd + i0 + col0;
                    if (r < Cc && col0 + 16 <= ks_lim) {
                        const float4 * p4 = reinterpret_cast<const float4 *>(rqp);
                        Q4_UNROLL
                        for (int j = 0; j < 4; ++j) {
                            const float4 f = p4[j];
                            qv[4 * j + 0]  = f.x;
                            qv[4 * j + 1]  = f.y;
                            qv[4 * j + 2]  = f.z;
                            qv[4 * j + 3]  = f.w;
                        }
                    } else {
                        Q4_UNROLL
                        for (int j = 0; j < 16; ++j) {
                            qv[j] = (r < Cc && col0 + j < ks_lim) ? rqp[j] : 0.0f;
                        }
                    }
                }
                uint16_t * g_q = write_kq ? (kp.Q16 + (size_t) r * (size_t) S + i0 + col0) : nullptr;
                q4k_gdn_quant_row4_16_1p_swz(it, qv, seg, smB + (size_t) r * Q4_GDN_SWZ_KSTR, r, seg * 2, &scB[r], g_q,
                                             col0, ks_lim);
                if (write_kq && seg == 0) {
                    kp.scQ[(size_t) slab * C + r] = scB[r];
                }
            }
            q4_sync(it);

            const int row_a  = y0 + (lane & 15);
            const int hi8_a  = lane >> 4;
            const int row_b0 = x0 + ((lane >> 4) * 8) + (lane & 7);
            const int row_b1 = x0 + 16 + ((lane >> 4) * 8) + (lane & 7);
            const int hi8_b  = (lane >> 3) & 1;
            const int r0     = y0 + (lane >> 2);
            const int r1     = r0 + 8;

#if __CUDA_ARCH__ >= 800
            uint32_t dk[4][2], dq[4][2];
            Q4_UNROLL
            for (int nt = 0; nt < 4; ++nt) {
                dk[nt][0] = 0u; dk[nt][1] = 0u;
                dq[nt][0] = 0u; dq[nt][1] = 0u;
            }
            for (int ks = 0; ks < ks_lim; ks += 16) {
                const int c8_a = (ks >> 3) + hi8_a;
                const int c8_b = (ks >> 3) + hi8_b;
                uint32_t  ak0, ak1, ak2, ak3, aq0, aq1, aq2, aq3;
                uint32_t  bh0, bh1, bh2, bh3, bh4, bh5, bh6, bh7;
                q4k_gdn_ldmatrix_x4(ak0, ak1, ak2, ak3,
                                    smA + (size_t) row_a * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(row_a, c8_a) * 8);
                q4k_gdn_ldmatrix_x4(aq0, aq1, aq2, aq3,
                                    smB + (size_t) row_a * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(row_a, c8_a) * 8);
                q4k_gdn_ldmatrix_x4(bh0, bh1, bh2, bh3,
                                    smA + (size_t) row_b0 * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(row_b0, c8_b) * 8);
                q4k_gdn_ldmatrix_x4(bh4, bh5, bh6, bh7,
                                    smA + (size_t) row_b1 * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(row_b1, c8_b) * 8);
                q4k_gdn_mma_f16(dk[0][0], dk[0][1], ak0, ak1, ak2, ak3, bh0, bh1, dk[0][0], dk[0][1]);
                q4k_gdn_mma_f16(dk[1][0], dk[1][1], ak0, ak1, ak2, ak3, bh2, bh3, dk[1][0], dk[1][1]);
                q4k_gdn_mma_f16(dk[2][0], dk[2][1], ak0, ak1, ak2, ak3, bh4, bh5, dk[2][0], dk[2][1]);
                q4k_gdn_mma_f16(dk[3][0], dk[3][1], ak0, ak1, ak2, ak3, bh6, bh7, dk[3][0], dk[3][1]);
                q4k_gdn_mma_f16(dq[0][0], dq[0][1], aq0, aq1, aq2, aq3, bh0, bh1, dq[0][0], dq[0][1]);
                q4k_gdn_mma_f16(dq[1][0], dq[1][1], aq0, aq1, aq2, aq3, bh2, bh3, dq[1][0], dq[1][1]);
                q4k_gdn_mma_f16(dq[2][0], dq[2][1], aq0, aq1, aq2, aq3, bh4, bh5, dq[2][0], dq[2][1]);
                q4k_gdn_mma_f16(dq[3][0], dq[3][1], aq0, aq1, aq2, aq3, bh6, bh7, dq[3][0], dq[3][1]);
            }
            const float sak0 = scA[r0], sak1 = scA[r1];
            const float saq0 = scB[r0], saq1 = scB[r1];
            Q4_UNROLL
            for (int nt = 0; nt < 4; ++nt) {
                const int    c0   = x0 + nt * 8 + (lane & 3) * 2;
                const float  sck0 = scA[c0], sck1 = scA[c0 + 1];
                const float2 fk0  = __half22float2(*reinterpret_cast<const __half2 *>(&dk[nt][0]));
                const float2 fk1  = __half22float2(*reinterpret_cast<const __half2 *>(&dk[nt][1]));
                const float2 fq0  = __half22float2(*reinterpret_cast<const __half2 *>(&dq[nt][0]));
                const float2 fq1  = __half22float2(*reinterpret_cast<const __half2 *>(&dq[nt][1]));
                acc_kk[nt][0] = acc_kk[nt][0] + fk0.x * sak0 * sck0;
                acc_kk[nt][1] = acc_kk[nt][1] + fk0.y * sak0 * sck1;
                acc_kk[nt][2] = acc_kk[nt][2] + fk1.x * sak1 * sck0;
                acc_kk[nt][3] = acc_kk[nt][3] + fk1.y * sak1 * sck1;
                acc_qk[nt][0] = acc_qk[nt][0] + fq0.x * saq0 * sck0;
                acc_qk[nt][1] = acc_qk[nt][1] + fq0.y * saq0 * sck1;
                acc_qk[nt][2] = acc_qk[nt][2] + fq1.x * saq1 * sck0;
                acc_qk[nt][3] = acc_qk[nt][3] + fq1.y * saq1 * sck1;
            }
#else
            float dk[4][4], dq[4][4];
            Q4_UNROLL
            for (int nt = 0; nt < 4; ++nt) {
                dk[nt][0] = 0.0f; dk[nt][1] = 0.0f; dk[nt][2] = 0.0f; dk[nt][3] = 0.0f;
                dq[nt][0] = 0.0f; dq[nt][1] = 0.0f; dq[nt][2] = 0.0f; dq[nt][3] = 0.0f;
            }
            for (int ks = 0; ks < ks_lim; ks += 16) {
                const int c8_a = (ks >> 3) + hi8_a;
                const int c8_b = (ks >> 3) + hi8_b;
                uint32_t  ak0, ak1, ak2, ak3, aq0, aq1, aq2, aq3;
                uint32_t  bh0, bh1, bh2, bh3, bh4, bh5, bh6, bh7;
                q4k_gdn_ldmatrix_x4(ak0, ak1, ak2, ak3,
                                    smA + (size_t) row_a * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(row_a, c8_a) * 8);
                q4k_gdn_ldmatrix_x4(aq0, aq1, aq2, aq3,
                                    smB + (size_t) row_a * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(row_a, c8_a) * 8);
                q4k_gdn_ldmatrix_x4(bh0, bh1, bh2, bh3,
                                    smA + (size_t) row_b0 * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(row_b0, c8_b) * 8);
                q4k_gdn_ldmatrix_x4(bh4, bh5, bh6, bh7,
                                    smA + (size_t) row_b1 * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(row_b1, c8_b) * 8);
                q4k_gdn_mma_f32(dk[0][0], dk[0][1], dk[0][2], dk[0][3], ak0, ak1, ak2, ak3, bh0, bh1, dk[0][0], dk[0][1], dk[0][2], dk[0][3]);
                q4k_gdn_mma_f32(dk[1][0], dk[1][1], dk[1][2], dk[1][3], ak0, ak1, ak2, ak3, bh2, bh3, dk[1][0], dk[1][1], dk[1][2], dk[1][3]);
                q4k_gdn_mma_f32(dk[2][0], dk[2][1], dk[2][2], dk[2][3], ak0, ak1, ak2, ak3, bh4, bh5, dk[2][0], dk[2][1], dk[2][2], dk[2][3]);
                q4k_gdn_mma_f32(dk[3][0], dk[3][1], dk[3][2], dk[3][3], ak0, ak1, ak2, ak3, bh6, bh7, dk[3][0], dk[3][1], dk[3][2], dk[3][3]);
                q4k_gdn_mma_f32(dq[0][0], dq[0][1], dq[0][2], dq[0][3], aq0, aq1, aq2, aq3, bh0, bh1, dq[0][0], dq[0][1], dq[0][2], dq[0][3]);
                q4k_gdn_mma_f32(dq[1][0], dq[1][1], dq[1][2], dq[1][3], aq0, aq1, aq2, aq3, bh2, bh3, dq[1][0], dq[1][1], dq[1][2], dq[1][3]);
                q4k_gdn_mma_f32(dq[2][0], dq[2][1], dq[2][2], dq[2][3], aq0, aq1, aq2, aq3, bh4, bh5, dq[2][0], dq[2][1], dq[2][2], dq[2][3]);
                q4k_gdn_mma_f32(dq[3][0], dq[3][1], dq[3][2], dq[3][3], aq0, aq1, aq2, aq3, bh6, bh7, dq[3][0], dq[3][1], dq[3][2], dq[3][3]);
            }
            const float sak0 = scA[r0], sak1 = scA[r1];
            const float saq0 = scB[r0], saq1 = scB[r1];
            Q4_UNROLL
            for (int nt = 0; nt < 4; ++nt) {
                const int   c0   = x0 + nt * 8 + (lane & 3) * 2;
                const float sck0 = scA[c0], sck1 = scA[c0 + 1];
                acc_kk[nt][0] = acc_kk[nt][0] + dk[nt][0] * sak0 * sck0;
                acc_kk[nt][1] = acc_kk[nt][1] + dk[nt][1] * sak0 * sck1;
                acc_kk[nt][2] = acc_kk[nt][2] + dk[nt][2] * sak1 * sck0;
                acc_kk[nt][3] = acc_kk[nt][3] + dk[nt][3] * sak1 * sck1;
                acc_qk[nt][0] = acc_qk[nt][0] + dq[nt][0] * saq0 * sck0;
                acc_qk[nt][1] = acc_qk[nt][1] + dq[nt][1] * saq0 * sck1;
                acc_qk[nt][2] = acc_qk[nt][2] + dq[nt][2] * saq1 * sck0;
                acc_qk[nt][3] = acc_qk[nt][3] + dq[nt][3] * saq1 * sck1;
            }
#endif
            q4_sync(it);
        }

        // Pack lower-triangle acc_qk (r >= c) and strictly-lower acc_kk^T (r > c -> [c, r]) into smKQ_save[64][64]!
        auto store_kq = [&](int rr, int cc, float v_kk, float v_qk) {
            if (rr >= cc) {
                smKQ_save[rr * C + q4k_gdn_swz32(rr, cc)] = v_qk;
            }
            if (rr > cc) {
                smKQ_save[cc * C + q4k_gdn_swz32(cc, rr)] = v_kk;
            }
        };
        const int r0 = y0 + (lane >> 2);
        const int r1 = r0 + 8;
        Q4_UNROLL
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = x0 + nt * 8 + (lane & 3) * 2;
            store_kq(r0, c0,     acc_kk[nt][0], acc_qk[nt][0]);
            store_kq(r0, c0 + 1, acc_kk[nt][1], acc_qk[nt][1]);
            store_kq(r1, c0,     acc_kk[nt][2], acc_qk[nt][2]);
            store_kq(r1, c0 + 1, acc_kk[nt][3], acc_qk[nt][3]);
        }
        q4_sync(it);
    }

    // Loop over the 1 or 2 value heads sharing this key head (acc_kk/acc_qk are dead -> ZERO spills!)
    for (int pi = 0; pi < PAIR; ++pi) {
        const int                   h  = h0 + pi * Hk;
        const float *               xv = a.x + (size_t) t0 * cd + 2 * kd + h * S;
        const q4k_gdn_wy_tc_vh_ptrs vp = q4k_gdn_wy_tc_get_vh(wy_raw, c_loc, h, Hk, Hv, S);

        float ti_reg[16];
        float my_bw = 0.0f, my_bv = 0.0f;
        q4k_gdn_wy_mat_stage23_swz<NT, C>(it, lds, smKQ_save, a, t0, Cc, h, vp, my_bw, my_bv, ti_reg);
        if (tid < C) {
            smBw_keep[tid] = my_bw;
            smBv_keep[tid] = my_bv;
        }
        q4_sync(it);

        // Stage 4: Wk16 = (TI * diag(bw)) * K, Uv16 = (TI * diag(bv)) * V
        for (int mat = 0; mat < 2; ++mat) {
            const bool use_k16 = (mat == 0) && write_kq;
            if (!use_k16) {
                const int     r    = tid >> 2;
                const int     seg  = tid & 3;
                const int     col0 = seg * 16;
                const float * bvec = (mat == 0) ? smBw_keep : smBv_keep;
                float         mv[16];
                Q4_UNROLL
                for (int j = 0; j < 16; ++j) {
                    mv[j] = ti_reg[j] * bvec[col0 + j];
                }
                q4k_gdn_quant_row4_16_1p_swz(it, mv, seg, smA + (size_t) r * Q4_GDN_SWZ_KSTR, r, seg * 2, &scA[r]);
            }

            const float *    xsrc   = (mat == 0) ? xk : xv;
            const uint16_t * xsrc16 = (mat == 0) ? xk16 : (reinterpret_cast<const uint16_t *>(a.x) + (size_t) t0 * cd + 2 * kd + h * S);
            uint16_t *       ydst16  = (mat == 0) ? vp.Wk16 : vp.Uv16;
            float *          ydst_sc = (mat == 0) ? vp.scWk : vp.scUv;

            for (int j0 = 0; j0 < S; j0 += 64) {
                const int slab  = j0 >> 6;
                const int j_lim = q4_min(64, S - j0);
                if (use_k16) {
                    if (tid < C) {
                        smScK[tid] = kp.scK[(size_t) slab * C + tid];
                    }
                    q4_sync(it);
                    const int r    = tid >> 2;
                    const int seg  = tid & 3;
                    const int col0 = seg * 16;
                    float     mw[16];
                    Q4_UNROLL
                    for (int j = 0; j < 16; ++j) {
                        mw[j] = ti_reg[j] * smBw_keep[col0 + j] * smScK[col0 + j];
                    }
                    q4k_gdn_quant_row4_16_1p_swz(it, mw, seg, smA + (size_t) r * Q4_GDN_SWZ_KSTR, r, seg * 2, &scA[r]);
                    q4k_gdn_load_f16_slab_row_swz<NT>(tid, kp.K16 + j0, S, smB, j_lim);
                    q4_sync(it);
                } else {
                    const void * xsrc_p = X_F16 ? static_cast<const void *>(xsrc16 + j0)
                                                : static_cast<const void *>(xsrc + j0);
                    q4k_gdn_stage_b_col_1p_swz<NT, X_F16>(it, xsrc_p, cd, Cc, j_lim, smB, scB, smCol);
                    q4_sync(it);
                }

                float     d_hi[4][4];
                const int row_a  = y0 + (lane & 15);
                const int hi8_a  = lane >> 4;
                const int c8_b0  = (x0 >> 3) + (lane >> 4);
                const int c8_b1  = ((x0 + 16) >> 3) + (lane >> 4);
                const int row_b  = lane & 15;
#if __CUDA_ARCH__ >= 800
                uint32_t dh[4][2];
                Q4_UNROLL
                for (int nt = 0; nt < 4; ++nt) {
                    dh[nt][0] = 0u; dh[nt][1] = 0u;
                }
                for (int ks = 0; ks < Cc; ks += 16) {
                    const int c8_a = (ks >> 3) + hi8_a;
                    const int rb   = ks + row_b;
                    uint32_t  ah0, ah1, ah2, ah3, bh0, bh1, bh2, bh3, bh4, bh5, bh6, bh7;
                    q4k_gdn_ldmatrix_x4(ah0, ah1, ah2, ah3,
                                        smA + (size_t) row_a * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(row_a, c8_a) * 8);
                    q4k_gdn_ldmatrix_x4_trans(bh0, bh1, bh2, bh3,
                                              smB + (size_t) rb * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(rb, c8_b0) * 8);
                    q4k_gdn_ldmatrix_x4_trans(bh4, bh5, bh6, bh7,
                                              smB + (size_t) rb * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(rb, c8_b1) * 8);
                    q4k_gdn_mma_f16(dh[0][0], dh[0][1], ah0, ah1, ah2, ah3, bh0, bh1, dh[0][0], dh[0][1]);
                    q4k_gdn_mma_f16(dh[1][0], dh[1][1], ah0, ah1, ah2, ah3, bh2, bh3, dh[1][0], dh[1][1]);
                    q4k_gdn_mma_f16(dh[2][0], dh[2][1], ah0, ah1, ah2, ah3, bh4, bh5, dh[2][0], dh[2][1]);
                    q4k_gdn_mma_f16(dh[3][0], dh[3][1], ah0, ah1, ah2, ah3, bh6, bh7, dh[3][0], dh[3][1]);
                }
                Q4_UNROLL
                for (int nt = 0; nt < 4; ++nt) {
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&dh[nt][0]));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&dh[nt][1]));
                    d_hi[nt][0] = f0.x; d_hi[nt][1] = f0.y;
                    d_hi[nt][2] = f1.x; d_hi[nt][3] = f1.y;
                }
#else
                Q4_UNROLL
                for (int nt = 0; nt < 4; ++nt) {
                    d_hi[nt][0] = 0.0f; d_hi[nt][1] = 0.0f; d_hi[nt][2] = 0.0f; d_hi[nt][3] = 0.0f;
                }
                for (int ks = 0; ks < Cc; ks += 16) {
                    const int c8_a = (ks >> 3) + hi8_a;
                    const int rb   = ks + row_b;
                    uint32_t  ah0, ah1, ah2, ah3, bh0, bh1, bh2, bh3, bh4, bh5, bh6, bh7;
                    q4k_gdn_ldmatrix_x4(ah0, ah1, ah2, ah3,
                                        smA + (size_t) row_a * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(row_a, c8_a) * 8);
                    q4k_gdn_ldmatrix_x4_trans(bh0, bh1, bh2, bh3,
                                              smB + (size_t) rb * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(rb, c8_b0) * 8);
                    q4k_gdn_ldmatrix_x4_trans(bh4, bh5, bh6, bh7,
                                              smB + (size_t) rb * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(rb, c8_b1) * 8);
                    q4k_gdn_mma_f32(d_hi[0][0], d_hi[0][1], d_hi[0][2], d_hi[0][3], ah0, ah1, ah2, ah3, bh0, bh1, d_hi[0][0], d_hi[0][1], d_hi[0][2], d_hi[0][3]);
                    q4k_gdn_mma_f32(d_hi[1][0], d_hi[1][1], d_hi[1][2], d_hi[1][3], ah0, ah1, ah2, ah3, bh2, bh3, d_hi[1][0], d_hi[1][1], d_hi[1][2], d_hi[1][3]);
                    q4k_gdn_mma_f32(d_hi[2][0], d_hi[2][1], d_hi[2][2], d_hi[2][3], ah0, ah1, ah2, ah3, bh4, bh5, d_hi[2][0], d_hi[2][1], d_hi[2][2], d_hi[2][3]);
                    q4k_gdn_mma_f32(d_hi[3][0], d_hi[3][1], d_hi[3][2], d_hi[3][3], ah0, ah1, ah2, ah3, bh6, bh7, d_hi[3][0], d_hi[3][1], d_hi[3][2], d_hi[3][3]);
                }
#endif

                // Scale, compute 64-col row max via smRowMax[64][2], and store compact FP16 + row scale
                const int   r0  = y0 + (lane >> 2);
                const int   r1  = r0 + 8;
                const float sa0 = (r0 < Cc) ? scA[r0] : 0.0f;
                const float sa1 = (r1 < Cc) ? scA[r1] : 0.0f;
                float       m0  = 0.0f;
                float       m1  = 0.0f;
                Q4_UNROLL
                for (int nt = 0; nt < 4; ++nt) {
                    const int   c0  = x0 + nt * 8 + (lane & 3) * 2;
                    const float sb0 = (c0 < j_lim) ? (use_k16 ? 1.0f : scB[c0]) : 0.0f;
                    const float sb1 = (c0 + 1 < j_lim) ? (use_k16 ? 1.0f : scB[c0 + 1]) : 0.0f;
                    d_hi[nt][0]     = d_hi[nt][0] * sa0 * sb0;
                    d_hi[nt][1]     = d_hi[nt][1] * sa0 * sb1;
                    d_hi[nt][2]     = d_hi[nt][2] * sa1 * sb0;
                    d_hi[nt][3]     = d_hi[nt][3] * sa1 * sb1;
                    m0              = fmaxf(m0, fmaxf(fabsf(d_hi[nt][0]), fabsf(d_hi[nt][1])));
                    m1              = fmaxf(m1, fmaxf(fabsf(d_hi[nt][2]), fabsf(d_hi[nt][3])));
                }
                m0 = fmaxf(m0, q4_shfl_xor(it, m0, 1));
                m0 = fmaxf(m0, q4_shfl_xor(it, m0, 2));
                m1 = fmaxf(m1, q4_shfl_xor(it, m1, 1));
                m1 = fmaxf(m1, q4_shfl_xor(it, m1, 2));
                if ((lane & 3) == 0) {
                    smRowMax[r0 * 2 + w_n] = m0;
                    smRowMax[r1 * 2 + w_n] = m1;
                }
                q4_sync(it);

                const int   e0   = q4k_gdn_expo(fmaxf(smRowMax[r0 * 2], smRowMax[r0 * 2 + 1]));
                const int   e1   = q4k_gdn_expo(fmaxf(smRowMax[r1 * 2], smRowMax[r1 * 2 + 1]));
                const float inv0 = q4k_gdn_pow2(-e0);
                const float inv1 = q4k_gdn_pow2(-e1);
                if (w_n == 0 && (lane & 3) == 0) {
                    ydst_sc[(size_t) slab * C + r0] = q4k_gdn_pow2(e0);
                    ydst_sc[(size_t) slab * C + r1] = q4k_gdn_pow2(e1);
                }
                Q4_UNROLL
                for (int nt = 0; nt < 4; ++nt) {
                    const int c0 = x0 + nt * 8 + (lane & 3) * 2;
                    if (c0 + 1 < j_lim) {
                        *reinterpret_cast<uint32_t *>(ydst16 + (size_t) r0 * S + j0 + c0) =
                            q4k_gdn_pack_h2(d_hi[nt][0] * inv0, d_hi[nt][1] * inv0);
                        *reinterpret_cast<uint32_t *>(ydst16 + (size_t) r1 * S + j0 + c0) =
                            q4k_gdn_pack_h2(d_hi[nt][2] * inv1, d_hi[nt][3] * inv1);
                    } else if (c0 < j_lim) {
                        ydst16[(size_t) r0 * S + j0 + c0] = (uint16_t) q4k_gdn_pack_h2(d_hi[nt][0] * inv0, 0.0f);
                        ydst16[(size_t) r1 * S + j0 + c0] = (uint16_t) q4k_gdn_pack_h2(d_hi[nt][2] * inv1, 0.0f);
                    }
                }
                q4_sync(it);
            }
        }
        if (pi + 1 < PAIR) {
            q4_sync(it);
        }
    }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
    const int T     = a.seq.step->T;
    const int c_loc = it.bx();
    const int c     = chunk0 + c_loc;
    const int h0    = it.by();
    const int t0    = c * C;
    if (t0 >= T) {
        return;
    }
    const int  Cc       = q4_min(C, T - t0);
    const int  S        = a.S;
    const int  Hk       = a.Hk;
    const int  Hv       = a.Hv;
    const int  kh       = (PAIR == 2) ? h0 : (h0 % Hk);
    const bool write_kq = (PAIR == 2) || (h0 < Hk);
    const int  kd       = q4a_gdn_kd(a);
    const int  cd       = q4a_gdn_cd(a);
    const int  tid      = it.tid();
    const int  warp     = tid >> 5;
    const int  lane     = tid & 31;

    uint8_t *                   wy_raw = reinterpret_cast<uint8_t *>(a.wy);
    const q4k_gdn_wy_tc_kh_ptrs kp     = q4k_gdn_wy_tc_get_kh(wy_raw, c_loc, kh, Hk, Hv, S);

    const float * xk = a.x + (size_t) t0 * cd + kd + kh * S;
    const float * xq = a.x + (size_t) t0 * cd + kh * S;

    constexpr size_t P_H       = (size_t) C * Q4_GDN_TC_KSTR;
    uint16_t *       smA       = reinterpret_cast<uint16_t *>(lds);
    uint16_t *       smB       = smA + P_H;
    float *          scA       = reinterpret_cast<float *>(lds + 2u * P_H * sizeof(uint16_t));
    float *          scB       = scA + C;
    float *          smCol     = scB + C;
    float *          smRowMax  = smCol + 8u * C;
    float *          smScK     = smRowMax + 2u * C;
    float *          smBw_keep = reinterpret_cast<float *>(lds + q4k_gdn_wy_mat_tc_persist_off);
    float *          smBv_keep = smBw_keep + C;

    const int w_m = warp >> 1;
    const int w_n = warp & 1;
    const int y0  = w_m * 16;
    const int x0  = w_n * 32;
    const int r0  = y0 + (lane & 1) + ((lane & 16) ? 4 : 0) + ((lane & 4) ? 8 : 0);
    const int r2  = r0 + 2;
    const int lc0 = ((lane & 2) ? 2 : 0) + ((lane & 8) ? 8 : 0);

    float acc_kk[2][8], acc_qk[2][8];
    Q4_UNROLL
    for (int nt = 0; nt < 2; ++nt) {
        Q4_UNROLL
        for (int e = 0; e < 8; ++e) {
            acc_kk[nt][e] = 0.0f;
            acc_qk[nt][e] = 0.0f;
        }
    }

    for (int i0 = 0; i0 < S; i0 += 64) {
        const int     slab   = i0 >> 6;
        const int     ks_lim = q4_min(64, S - i0);
        const int     r      = tid >> 2;
        const int     seg    = tid & 3;
        const int     col0   = seg * 16;
        const float * rkp    = xk + (size_t) r * cd + i0 + col0;
        const float * rqp    = xq + (size_t) r * cd + i0 + col0;
        {
            float kv[16];
            if (r < Cc && col0 + 16 <= ks_lim) {
                const float4 * p4 = reinterpret_cast<const float4 *>(rkp);
                Q4_UNROLL
                for (int j = 0; j < 4; ++j) {
                    const float4 f = p4[j];
                    kv[4 * j + 0]  = f.x;
                    kv[4 * j + 1]  = f.y;
                    kv[4 * j + 2]  = f.z;
                    kv[4 * j + 3]  = f.w;
                }
            } else {
                Q4_UNROLL
                for (int j = 0; j < 16; ++j) {
                    kv[j] = (r < Cc && col0 + j < ks_lim) ? rkp[j] : 0.0f;
                }
            }
            uint16_t * dst_k = smA + (size_t) r * Q4_GDN_TC_KSTR + col0;
            q4k_gdn_v70_quant_row4_16(it, kv, seg, dst_k, &scA[r]);
            if (write_kq) {
                q4k_gdn_store_f16_row16(dst_k, kp.K16 + (size_t) r * (size_t) S + i0 + col0, col0, ks_lim);
                if (seg == 0) {
                    kp.scK[(size_t) slab * C + r] = scA[r];
                }
            }
        }
        {
            float qv[16];
            if (r < Cc && col0 + 16 <= ks_lim) {
                const float4 * p4 = reinterpret_cast<const float4 *>(rqp);
                Q4_UNROLL
                for (int j = 0; j < 4; ++j) {
                    const float4 f = p4[j];
                    qv[4 * j + 0]  = f.x;
                    qv[4 * j + 1]  = f.y;
                    qv[4 * j + 2]  = f.z;
                    qv[4 * j + 3]  = f.w;
                }
            } else {
                Q4_UNROLL
                for (int j = 0; j < 16; ++j) {
                    qv[j] = (r < Cc && col0 + j < ks_lim) ? rqp[j] : 0.0f;
                }
            }
            uint16_t * dst_q = smB + (size_t) r * Q4_GDN_TC_KSTR + col0;
            q4k_gdn_v70_quant_row4_16(it, qv, seg, dst_q, &scB[r]);
            if (write_kq) {
                q4k_gdn_store_f16_row16(dst_q, kp.Q16 + (size_t) r * (size_t) S + i0 + col0, col0, ks_lim);
                if (seg == 0) {
                    kp.scQ[(size_t) slab * C + r] = scB[r];
                }
            }
        }
        q4_sync(it);

        {
            float dk[2][8];
            Q4_UNROLL
            for (int nt = 0; nt < 2; ++nt) {
                Q4_UNROLL
                for (int e = 0; e < 8; ++e) {
                    dk[nt][e] = 0.0f;
                }
            }
            for (int ks = 0; ks < ks_lim; ks += 16) {
                Q4_UNROLL
                for (int nt = 0; nt < 2; ++nt) {
                    q4k_gdn_v70_mma16(dk[nt], smA, Q4_GDN_TC_KSTR, y0, ks, smA, Q4_GDN_TC_KSTR, x0 + nt * 16, ks, lane);
                }
            }
            const float ska0 = scA[r0], ska2 = scA[r2];
            Q4_UNROLL
            for (int nt = 0; nt < 2; ++nt) {
                const int   cc0 = x0 + nt * 16 + lc0;
                const float s0 = scA[cc0], s1 = scA[cc0 + 1], s4 = scA[cc0 + 4], s5 = scA[cc0 + 5];
                acc_kk[nt][0] += dk[nt][0] * ska0 * s0;
                acc_kk[nt][1] += dk[nt][1] * ska0 * s1;
                acc_kk[nt][2] += dk[nt][2] * ska2 * s0;
                acc_kk[nt][3] += dk[nt][3] * ska2 * s1;
                acc_kk[nt][4] += dk[nt][4] * ska0 * s4;
                acc_kk[nt][5] += dk[nt][5] * ska0 * s5;
                acc_kk[nt][6] += dk[nt][6] * ska2 * s4;
                acc_kk[nt][7] += dk[nt][7] * ska2 * s5;
            }
        }
        {
            float dq[2][8];
            Q4_UNROLL
            for (int nt = 0; nt < 2; ++nt) {
                Q4_UNROLL
                for (int e = 0; e < 8; ++e) {
                    dq[nt][e] = 0.0f;
                }
            }
            for (int ks = 0; ks < ks_lim; ks += 16) {
                Q4_UNROLL
                for (int nt = 0; nt < 2; ++nt) {
                    q4k_gdn_v70_mma16(dq[nt], smB, Q4_GDN_TC_KSTR, y0, ks, smA, Q4_GDN_TC_KSTR, x0 + nt * 16, ks, lane);
                }
            }
            const float sqa0 = scB[r0], sqa2 = scB[r2];
            Q4_UNROLL
            for (int nt = 0; nt < 2; ++nt) {
                const int   cc0 = x0 + nt * 16 + lc0;
                const float s0 = scA[cc0], s1 = scA[cc0 + 1], s4 = scA[cc0 + 4], s5 = scA[cc0 + 5];
                acc_qk[nt][0] += dq[nt][0] * sqa0 * s0;
                acc_qk[nt][1] += dq[nt][1] * sqa0 * s1;
                acc_qk[nt][2] += dq[nt][2] * sqa2 * s0;
                acc_qk[nt][3] += dq[nt][3] * sqa2 * s1;
                acc_qk[nt][4] += dq[nt][4] * sqa0 * s4;
                acc_qk[nt][5] += dq[nt][5] * sqa0 * s5;
                acc_qk[nt][6] += dq[nt][6] * sqa2 * s4;
                acc_qk[nt][7] += dq[nt][7] * sqa2 * s5;
            }
        }
        q4_sync(it);
    }

    constexpr int CP = C + 1;
    for (int pi = 0; pi < PAIR; ++pi) {
        const int                   h  = h0 + pi * Hk;
        const float *               xv = a.x + (size_t) t0 * cd + 2 * kd + h * S;
        const q4k_gdn_wy_tc_vh_ptrs vp = q4k_gdn_wy_tc_get_vh(wy_raw, c_loc, h, Hk, Hv, S);

        float * smP2 = reinterpret_cast<float *>(lds);
        float * smP1 = smP2 + (size_t) C * CP;
        Q4_UNROLL
        for (int nt = 0; nt < 2; ++nt) {
            const int cc0           = x0 + nt * 16 + lc0;
            smP1[r0 * CP + cc0]     = acc_kk[nt][0];
            smP1[r0 * CP + cc0 + 1] = acc_kk[nt][1];
            smP1[r2 * CP + cc0]     = acc_kk[nt][2];
            smP1[r2 * CP + cc0 + 1] = acc_kk[nt][3];
            smP1[r0 * CP + cc0 + 4] = acc_kk[nt][4];
            smP1[r0 * CP + cc0 + 5] = acc_kk[nt][5];
            smP1[r2 * CP + cc0 + 4] = acc_kk[nt][6];
            smP1[r2 * CP + cc0 + 5] = acc_kk[nt][7];
            smP2[r0 * CP + cc0]     = acc_qk[nt][0];
            smP2[r0 * CP + cc0 + 1] = acc_qk[nt][1];
            smP2[r2 * CP + cc0]     = acc_qk[nt][2];
            smP2[r2 * CP + cc0 + 1] = acc_qk[nt][3];
            smP2[r0 * CP + cc0 + 4] = acc_qk[nt][4];
            smP2[r0 * CP + cc0 + 5] = acc_qk[nt][5];
            smP2[r2 * CP + cc0 + 4] = acc_qk[nt][6];
            smP2[r2 * CP + cc0 + 5] = acc_qk[nt][7];
        }

        float ti_reg[16];
        q4k_gdn_wy_mat_stage23<NT, C>(it, lds, a, t0, Cc, h, vp, smBw_keep, smBv_keep, ti_reg);

        for (int mat = 0; mat < 2; ++mat) {
            const bool use_k16 = (mat == 0) && write_kq;
            if (!use_k16) {
                const int     r    = tid >> 2;
                const int     seg  = tid & 3;
                const int     col0 = seg * 16;
                const float * bvec = (mat == 0) ? smBw_keep : smBv_keep;
                float         mv[16];
                Q4_UNROLL
                for (int j = 0; j < 16; ++j) {
                    mv[j] = ti_reg[j] * bvec[col0 + j];
                }
                q4k_gdn_v70_quant_row4_16(it, mv, seg, smA + (size_t) r * Q4_GDN_TC_KSTR + col0, &scA[r]);
            }

            const float * xsrc    = (mat == 0) ? xk : xv;
            uint16_t *    ydst16  = (mat == 0) ? vp.Wk16 : vp.Uv16;
            float *       ydst_sc = (mat == 0) ? vp.scWk : vp.scUv;

            for (int j0 = 0; j0 < S; j0 += 64) {
                const int slab  = j0 >> 6;
                const int j_lim = q4_min(64, S - j0);
                if (use_k16) {
                    if (tid < C) {
                        smScK[tid] = kp.scK[(size_t) slab * C + tid];
                    }
                    q4_sync(it);
                    const int r    = tid >> 2;
                    const int seg  = tid & 3;
                    const int col0 = seg * 16;
                    float     mw[16];
                    Q4_UNROLL
                    for (int j = 0; j < 16; ++j) {
                        mw[j] = ti_reg[j] * smBw_keep[col0 + j] * smScK[col0 + j];
                    }
                    q4k_gdn_v70_quant_row4_16(it, mw, seg, smA + (size_t) r * Q4_GDN_TC_KSTR + col0, &scA[r]);
                    q4k_gdn_load_f16_slab_trans<NT>(tid, kp.K16 + j0, S, smB, j_lim);
                    q4_sync(it);
                } else {
                    q4k_gdn_v70_stage_bt<NT>(it, xsrc + j0, cd, Cc, j_lim, smB, scB, smCol);
                    q4_sync(it);
                }

                float d_hi[2][8];
                Q4_UNROLL
                for (int nt = 0; nt < 2; ++nt) {
                    Q4_UNROLL
                    for (int e = 0; e < 8; ++e) {
                        d_hi[nt][e] = 0.0f;
                    }
                }
                for (int ks = 0; ks < Cc; ks += 16) {
                    Q4_UNROLL
                    for (int nt = 0; nt < 2; ++nt) {
                        q4k_gdn_v70_mma16(d_hi[nt], smA, Q4_GDN_TC_KSTR, y0, ks, smB, Q4_GDN_TC_KSTR, x0 + nt * 16, ks, lane);
                    }
                }

                const float sa0 = (r0 < Cc) ? scA[r0] : 0.0f;
                const float sa2 = (r2 < Cc) ? scA[r2] : 0.0f;
                float       m0  = 0.0f;
                float       m2  = 0.0f;
                Q4_UNROLL
                for (int nt = 0; nt < 2; ++nt) {
                    const int   cc0 = x0 + nt * 16 + lc0;
                    const float sb0 = (cc0 + 0 < j_lim) ? (use_k16 ? 1.0f : scB[cc0 + 0]) : 0.0f;
                    const float sb1 = (cc0 + 1 < j_lim) ? (use_k16 ? 1.0f : scB[cc0 + 1]) : 0.0f;
                    const float sb4 = (cc0 + 4 < j_lim) ? (use_k16 ? 1.0f : scB[cc0 + 4]) : 0.0f;
                    const float sb5 = (cc0 + 5 < j_lim) ? (use_k16 ? 1.0f : scB[cc0 + 5]) : 0.0f;
                    d_hi[nt][0] *= sa0 * sb0;
                    d_hi[nt][1] *= sa0 * sb1;
                    d_hi[nt][2] *= sa2 * sb0;
                    d_hi[nt][3] *= sa2 * sb1;
                    d_hi[nt][4] *= sa0 * sb4;
                    d_hi[nt][5] *= sa0 * sb5;
                    d_hi[nt][6] *= sa2 * sb4;
                    d_hi[nt][7] *= sa2 * sb5;
                    m0 = fmaxf(m0, fmaxf(fmaxf(fabsf(d_hi[nt][0]), fabsf(d_hi[nt][1])),
                                         fmaxf(fabsf(d_hi[nt][4]), fabsf(d_hi[nt][5]))));
                    m2 = fmaxf(m2, fmaxf(fmaxf(fabsf(d_hi[nt][2]), fabsf(d_hi[nt][3])),
                                         fmaxf(fabsf(d_hi[nt][6]), fabsf(d_hi[nt][7]))));
                }
                // HMMA.884: lanes sharing (r0, r2) differ on bits 1 and 3 (XOR 2 and 8)
                m0 = fmaxf(m0, q4_shfl_xor(it, m0, 2));
                m0 = fmaxf(m0, q4_shfl_xor(it, m0, 8));
                m2 = fmaxf(m2, q4_shfl_xor(it, m2, 2));
                m2 = fmaxf(m2, q4_shfl_xor(it, m2, 8));
                if ((lane & 10) == 0) {
                    smRowMax[r0 * 2 + w_n] = m0;
                    smRowMax[r2 * 2 + w_n] = m2;
                }
                q4_sync(it);

                const int   e0   = q4k_gdn_expo(fmaxf(smRowMax[r0 * 2], smRowMax[r0 * 2 + 1]));
                const int   e2   = q4k_gdn_expo(fmaxf(smRowMax[r2 * 2], smRowMax[r2 * 2 + 1]));
                const float inv0 = q4k_gdn_pow2(-e0);
                const float inv2 = q4k_gdn_pow2(-e2);
                if (w_n == 0 && (lane & 10) == 0) {
                    ydst_sc[(size_t) slab * C + r0] = q4k_gdn_pow2(e0);
                    ydst_sc[(size_t) slab * C + r2] = q4k_gdn_pow2(e2);
                }
                Q4_UNROLL
                for (int nt = 0; nt < 2; ++nt) {
                    const int cc0 = x0 + nt * 16 + lc0;
                    if (cc0 + 1 < j_lim) {
                        *reinterpret_cast<uint32_t *>(ydst16 + (size_t) r0 * S + j0 + cc0) =
                            q4k_gdn_pack_h2(d_hi[nt][0] * inv0, d_hi[nt][1] * inv0);
                        *reinterpret_cast<uint32_t *>(ydst16 + (size_t) r2 * S + j0 + cc0) =
                            q4k_gdn_pack_h2(d_hi[nt][2] * inv2, d_hi[nt][3] * inv2);
                    }
                    if (cc0 + 5 < j_lim) {
                        *reinterpret_cast<uint32_t *>(ydst16 + (size_t) r0 * S + j0 + cc0 + 4) =
                            q4k_gdn_pack_h2(d_hi[nt][4] * inv0, d_hi[nt][5] * inv0);
                        *reinterpret_cast<uint32_t *>(ydst16 + (size_t) r2 * S + j0 + cc0 + 4) =
                            q4k_gdn_pack_h2(d_hi[nt][6] * inv2, d_hi[nt][7] * inv2);
                    }
                }
                q4_sync(it);
            }
        }
        if (pi + 1 < PAIR) {
            q4_sync(it);
        }
    }
#elif defined(Q4_MMA_AMD_WMMA)
    const int T     = a.seq.step->T;
    const int c_loc = it.bx();
    const int c     = chunk0 + c_loc;
    const int h0    = it.by();
    const int t0    = c * C;
    if (t0 >= T) {
        return;
    }
    const int  Cc       = q4_min(C, T - t0);
    const int  S        = a.S;
    const int  Hk       = a.Hk;
    const int  Hv       = a.Hv;
    const int  kh       = (PAIR == 2) ? h0 : (h0 % Hk);
    const bool write_kq = (PAIR == 2) || (h0 < Hk);
    const int  kd       = q4a_gdn_kd(a);
    const int  cd       = q4a_gdn_cd(a);
    const int  tid      = it.tid();
    const int  warp     = q4_warp_id(it);
    const int  lane     = (int) q4_lane(it);
    const int  row      = lane & 15;
    const int  hi       = lane >> 4;

    uint8_t *                   wy_raw = reinterpret_cast<uint8_t *>(a.wy);
    const q4k_gdn_wy_tc_kh_ptrs kp     = q4k_gdn_wy_tc_get_kh(wy_raw, c_loc, kh, Hk, Hv, S);

    const float * xk = a.x + (size_t) t0 * cd + kd + kh * S;
    const float * xq = a.x + (size_t) t0 * cd + kh * S;

    constexpr size_t P_H       = (size_t) C * Q4_GDN_TC_KSTR;
    uint16_t *       smA       = reinterpret_cast<uint16_t *>(lds);
    uint16_t *       smB       = smA + P_H;
    float *          scA       = reinterpret_cast<float *>(lds + 2u * P_H * sizeof(uint16_t));
    float *          scB       = scA + C;
    float *          smCol     = scB + C;
    float *          smRowMax  = smCol + 8u * C;
    float *          smScK     = smRowMax + 2u * C;
    float *          smBw_keep = reinterpret_cast<float *>(lds + q4k_gdn_wy_mat_tc_persist_off);
    float *          smBv_keep = smBw_keep + C;

    constexpr int    CP        = C + 1;
    float *          smKQ_save = reinterpret_cast<float *>(lds + q4k_gdn_wy_mat_tc_persist_off + 2u * (size_t) C * sizeof(float));

    const int w_m = warp >> 1;
    const int w_n = warp & 1;
    const int y0  = w_m * 16;
    const int x0  = w_n * 32;

    // Scope Stage 1 accumulators (32 VGPRs) so they die before the pi loop -> zero VGPR spills on gfx1100.
    // For PAIR == 2, pack acc_kk (r > c, stored transposed in upper triangle) and acc_qk (r >= c, lower+diag)
    // into one 64x65 LDS buffer smKQ_save (16.64 KiB) above smBw_keep/smBv_keep.
    {
        q4_wmma_f8 acc_kk[2], acc_qk[2];
        acc_kk[0] = q4_wmma_f8{};
        acc_kk[1] = q4_wmma_f8{};
        acc_qk[0] = q4_wmma_f8{};
        acc_qk[1] = q4_wmma_f8{};

        for (int i0 = 0; i0 < S; i0 += 64) {
            const int     slab   = i0 >> 6;
            const int     ks_lim = q4_min(64, S - i0);
            const int     r      = tid >> 2;
            const int     seg    = tid & 3;
            const int     col0   = seg * 16;
            const float * rkp    = xk + (size_t) r * cd + i0 + col0;
            const float * rqp    = xq + (size_t) r * cd + i0 + col0;
            {
                float kv[16];
#if defined(__gfx1151__) || defined(__gfx1100__)
                if (r < Cc && col0 + 16 <= ks_lim) {
                    const float4 * p4 = reinterpret_cast<const float4 *>(rkp);
                    Q4_UNROLL
                    for (int j = 0; j < 4; ++j) {
                        const float4 f = p4[j];
                        kv[4 * j + 0]  = f.x;
                        kv[4 * j + 1]  = f.y;
                        kv[4 * j + 2]  = f.z;
                        kv[4 * j + 3]  = f.w;
                    }
                } else {
                    Q4_UNROLL
                    for (int j = 0; j < 16; ++j) {
                        kv[j] = (r < Cc && col0 + j < ks_lim) ? rkp[j] : 0.0f;
                    }
                }
#else
                Q4_UNROLL
                for (int j = 0; j < 16; ++j) {
                    kv[j] = (r < Cc && col0 + j < ks_lim) ? rkp[j] : 0.0f;
                }
#endif
                uint16_t * dst_k = smA + (size_t) r * Q4_GDN_TC_KSTR + col0;
                q4k_gdn_amd_quant_row4_16(it, kv, seg, dst_k, &scA[r]);
                if (write_kq) {
                    q4k_gdn_store_f16_row16(dst_k, kp.K16 + (size_t) r * (size_t) S + i0 + col0, col0, ks_lim);
                    if (seg == 0) {
                        kp.scK[(size_t) slab * C + r] = scA[r];
                    }
                }
            }
            {
                float qv[16];
#if defined(__gfx1151__) || defined(__gfx1100__)
                if (r < Cc && col0 + 16 <= ks_lim) {
                    const float4 * p4 = reinterpret_cast<const float4 *>(rqp);
                    Q4_UNROLL
                    for (int j = 0; j < 4; ++j) {
                        const float4 f = p4[j];
                        qv[4 * j + 0]  = f.x;
                        qv[4 * j + 1]  = f.y;
                        qv[4 * j + 2]  = f.z;
                        qv[4 * j + 3]  = f.w;
                    }
                } else {
                    Q4_UNROLL
                    for (int j = 0; j < 16; ++j) {
                        qv[j] = (r < Cc && col0 + j < ks_lim) ? rqp[j] : 0.0f;
                    }
                }
#else
                Q4_UNROLL
                for (int j = 0; j < 16; ++j) {
                    qv[j] = (r < Cc && col0 + j < ks_lim) ? rqp[j] : 0.0f;
                }
#endif
                uint16_t * dst_q = smB + (size_t) r * Q4_GDN_TC_KSTR + col0;
                q4k_gdn_amd_quant_row4_16(it, qv, seg, dst_q, &scB[r]);
                if (write_kq) {
                    q4k_gdn_store_f16_row16(dst_q, kp.Q16 + (size_t) r * (size_t) S + i0 + col0, col0, ks_lim);
                    if (seg == 0) {
                        kp.scQ[(size_t) slab * C + r] = scB[r];
                    }
                }
            }
            q4_sync(it);

            {
                q4_wmma_f8 dk[2] = {q4_wmma_f8{}, q4_wmma_f8{}};
                q4_wmma_f8 dq[2] = {q4_wmma_f8{}, q4_wmma_f8{}};
                Q4_UNROLL_N(1)
                for (int ks = 0; ks < ks_lim; ks += 16) {
                    const q4_wmma_frag ak = q4p_frag_str(smA, y0 + row, Q4_GDN_TC_KSTR, ks, hi);
                    const q4_wmma_frag aq = q4p_frag_str(smB, y0 + row, Q4_GDN_TC_KSTR, ks, hi);
                    Q4_UNROLL
                    for (int nt = 0; nt < 2; ++nt) {
                        const q4_wmma_frag bk = q4p_frag_str(smA, x0 + nt * 16 + row, Q4_GDN_TC_KSTR, ks, hi);
                        dk[nt]                = q4p_mma_fast(ak, bk, dk[nt]);
                        dq[nt]                = q4p_mma_fast(aq, bk, dq[nt]);
                    }
                }
                Q4_UNROLL
                for (int nt = 0; nt < 2; ++nt) {
                    const float sc_c = scA[x0 + nt * 16 + row];
                    Q4_UNROLL
                    for (int i = 0; i < 8; ++i) {
                        const int rr  = y0 + q4p_mma_row(i, hi);
                        acc_kk[nt][i] = acc_kk[nt][i] + dk[nt][i] * scA[rr] * sc_c;
                        acc_qk[nt][i] = acc_qk[nt][i] + dq[nt][i] * scB[rr] * sc_c;
                    }
                }
            }
            q4_sync(it);
        }

        float * smP2 = reinterpret_cast<float *>(lds);
        float * smP1 = smP2 + (size_t) C * CP;
        Q4_UNROLL
        for (int nt = 0; nt < 2; ++nt) {
            const int cc = x0 + nt * 16 + row;
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) {
                const int rr       = y0 + q4p_mma_row(i, hi);
                smP1[rr * CP + cc] = acc_kk[nt][i];
                smP2[rr * CP + cc] = acc_qk[nt][i];
                if constexpr (PAIR == 2) {
                    if (rr > cc) {
                        smKQ_save[cc * CP + rr] = acc_kk[nt][i];
                    }
                    if (rr >= cc) {
                        smKQ_save[rr * CP + cc] = acc_qk[nt][i];
                    }
                }
            }
        }
    }

    for (int pi = 0; pi < PAIR; ++pi) {
        const int                   h  = h0 + pi * Hk;
        const float *               xv = a.x + (size_t) t0 * cd + 2 * kd + h * S;
        const q4k_gdn_wy_tc_vh_ptrs vp = q4k_gdn_wy_tc_get_vh(wy_raw, c_loc, h, Hk, Hv, S);

        if constexpr (PAIR == 2) {
            if (pi > 0) {
                float * smP2 = reinterpret_cast<float *>(lds);
                float * smP1 = smP2 + (size_t) C * CP;
                for (int idx = tid; idx < C * C; idx += NT) {
                    const int rr = idx / C;
                    const int cc = idx - rr * C;
                    if (rr > cc) {
                        smP1[rr * CP + cc] = smKQ_save[cc * CP + rr];
                    }
                    if (rr >= cc) {
                        smP2[rr * CP + cc] = smKQ_save[rr * CP + cc];
                    }
                }
            }
        }

        float ti_reg[16];
        q4k_gdn_wy_mat_stage23<NT, C>(it, lds, a, t0, Cc, h, vp, smBw_keep, smBv_keep, ti_reg);

        for (int mat = 0; mat < 2; ++mat) {
            const bool use_k16 = (mat == 0) && write_kq;
            if (!use_k16) {
                const int     r    = tid >> 2;
                const int     seg  = tid & 3;
                const int     col0 = seg * 16;
                const float * bvec = (mat == 0) ? smBw_keep : smBv_keep;
                float         mv[16];
                Q4_UNROLL
                for (int j = 0; j < 16; ++j) {
                    mv[j] = ti_reg[j] * bvec[col0 + j];
                }
                q4k_gdn_amd_quant_row4_16(it, mv, seg, smA + (size_t) r * Q4_GDN_TC_KSTR + col0, &scA[r]);
            }

            const float * xsrc    = (mat == 0) ? xk : xv;
            uint16_t *    ydst16  = (mat == 0) ? vp.Wk16 : vp.Uv16;
            float *       ydst_sc = (mat == 0) ? vp.scWk : vp.scUv;

            for (int j0 = 0; j0 < S; j0 += 64) {
                const int slab  = j0 >> 6;
                const int j_lim = q4_min(64, S - j0);
                if (use_k16) {
                    if (tid < C) {
                        smScK[tid] = kp.scK[(size_t) slab * C + tid];
                    }
                    q4_sync(it);
                    const int r    = tid >> 2;
                    const int seg  = tid & 3;
                    const int col0 = seg * 16;
                    float     mw[16];
                    Q4_UNROLL
                    for (int j = 0; j < 16; ++j) {
                        mw[j] = ti_reg[j] * smBw_keep[col0 + j] * smScK[col0 + j];
                    }
                    q4k_gdn_amd_quant_row4_16(it, mw, seg, smA + (size_t) r * Q4_GDN_TC_KSTR + col0, &scA[r]);
                    q4k_gdn_load_f16_slab_trans<NT>(tid, kp.K16 + j0, S, smB, j_lim);
                    q4_sync(it);
                } else {
                    q4k_gdn_amd_stage_bt<NT>(it, xsrc + j0, cd, Cc, j_lim, smB, scB, smCol);
                    q4_sync(it);
                }

                q4_wmma_f8 d_hi[2] = {q4_wmma_f8{}, q4_wmma_f8{}};
                Q4_UNROLL_N(1)
                for (int ks = 0; ks < Cc; ks += 16) {
                    const q4_wmma_frag ah = q4p_frag_str(smA, y0 + row, Q4_GDN_TC_KSTR, ks, hi);
                    Q4_UNROLL
                    for (int nt = 0; nt < 2; ++nt) {
                        const q4_wmma_frag bh = q4p_frag_str(smB, x0 + nt * 16 + row, Q4_GDN_TC_KSTR, ks, hi);
                        d_hi[nt]              = q4p_mma_fast(ah, bh, d_hi[nt]);
                    }
                }

                const int   cc0 = x0 + row;
                const int   cc1 = x0 + 16 + row;
                const float sb0 = (cc0 < j_lim) ? (use_k16 ? 1.0f : scB[cc0]) : 0.0f;
                const float sb1 = (cc1 < j_lim) ? (use_k16 ? 1.0f : scB[cc1]) : 0.0f;
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    const int   rr = y0 + q4p_mma_row(i, hi);
                    const float sa = (rr < Cc) ? scA[rr] : 0.0f;
                    const float v0 = d_hi[0][i] * sa * sb0;
                    const float v1 = d_hi[1][i] * sa * sb1;
                    d_hi[0][i]     = v0;
                    d_hi[1][i]     = v1;
                    float m        = q4_max(q4_fabsf(v0), q4_fabsf(v1));
                    m              = q4_max(m, q4_shfl_xor(it, m, 1));
                    m              = q4_max(m, q4_shfl_xor(it, m, 2));
                    m              = q4_max(m, q4_shfl_xor(it, m, 4));
                    m              = q4_max(m, q4_shfl_xor(it, m, 8));
                    if (row == 0) {
                        smRowMax[rr * 2 + w_n] = m;
                    }
                }
                q4_sync(it);

                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    const int   rr  = y0 + q4p_mma_row(i, hi);
                    const int   e   = q4k_gdn_expo(q4_max(smRowMax[rr * 2], smRowMax[rr * 2 + 1]));
                    const float inv = q4k_gdn_pow2(-e);
                    if (w_n == 0 && row == 0) {
                        ydst_sc[(size_t) slab * C + rr] = q4k_gdn_pow2(e);
                    }
                    if (cc0 < j_lim) {
                        ydst16[(size_t) rr * S + j0 + cc0] = q4p_f16_fast(d_hi[0][i] * inv);
                    }
                    if (cc1 < j_lim) {
                        ydst16[(size_t) rr * S + j0 + cc1] = q4p_f16_fast(d_hi[1][i] * inv);
                    }
                }
                q4_sync(it);
            }
        }
        if (pi + 1 < PAIR) {
            q4_sync(it);
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
    (void) chunk0;
#endif
}

template <int NT, int C, int TILE_S = 32>
Q4_DEV void q4k_gdn_wy_state_tc(const q4_item & it, unsigned char * lds, const q4a_gdn a, int chunk0, int nch) {
    static_assert(C == 64 && ((NT == 512 && TILE_S == 64) || (NT == 256 && TILE_S == 32) || (NT == 128 && TILE_S == 16)),
                  "q4k_gdn_wy_state_tc: (NT, C, TILE_S) must be (512, 64, 64), (256, 64, 32), or (128, 64, 16)");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr bool DB_SMEM = (TILE_S >= 32);
    constexpr int  U_STR   = TILE_S + 1;
    constexpr int  U16_STR = TILE_S + 8;
    constexpr int  NW_N    = TILE_S / 16;
    const int      T_raw   = a.seq.step->T;
    const bool     has_snap = (a.st.snap_prev != nullptr && T_raw >= 2);
    const int      T        = has_snap ? (T_raw - 1) : T_raw;
    if (T <= chunk0 * C) {
        return;
    }
    const int S      = a.S;
    const int j0     = it.bx() * TILE_S;
    const int JB_act = q4_min(TILE_S, S - j0);
    if (JB_act <= 0) {
        return;
    }
    const int Hk     = a.Hk;
    const int Hv     = a.Hv;
    const int by_raw = it.by();
    const int h      = (Hv == 2 * Hk && Hk > 0) ? ((by_raw >> 1) + (by_raw & 1) * Hk) : by_raw;
    const int kh     = h % Hk;
    const int vd     = q4a_gdn_vd(a);
    const int tid    = it.tid();
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int uv_slb = j0 >> 6;

    const int jm  = tid >> 3;
    const int ic0 = (tid & 7) * 16;
    float *   M_h = q4a_gdn_ssm(a, a.seq.step->slot) + ((size_t) h * S + (size_t) j0) * S;
    float     m_reg[16];
    Q4_UNROLL
    for (int e = 0; e < 16; ++e) {
        m_reg[e] = (jm < JB_act && ic0 + e < S) ? M_h[(size_t) jm * S + ic0 + e] : 0.0f;
    }

    constexpr size_t SM_U_F  = (size_t) C * (size_t) U_STR;
    constexpr size_t U_BYTES = (SM_U_F * sizeof(float) + 63u) & ~(size_t) 63u;
    constexpr size_t PERM_B  = ((8u * (size_t) C + 2u * (size_t) TILE_S) * sizeof(float) + 63u) & ~(size_t) 63u;
    float *          sm_eG   = reinterpret_cast<float *>(lds);
    float *          sm_dC   = sm_eG + C;
    float *          sm_scA  = sm_dC + C;
    float *          sm_scA2 = sm_scA + 2 * C;
    float *          sm_scB  = sm_scA2 + 2 * C;
    float *          sm_scK  = sm_scB + 2 * TILE_S;
    unsigned char *  scr     = lds + PERM_B;
    // smU aliases Step 1's scr (written only after Step 1 k0 loop finishes reading smM/smWk/smQ!).
    float *          smU     = reinterpret_cast<float *>(scr);
    unsigned char *  scr23   = scr + U_BYTES;

    uint8_t *   wy_raw   = reinterpret_cast<uint8_t *>(a.wy);
    const float scale    = 1.0f / q4_sqrtf((float) S);
    const int   nch_live = q4_min(nch, (T - chunk0 * C + C - 1) / C);
    const int   wm4      = (NW_N == 4) ? (warp >> 2) : ((NW_N == 2) ? (warp >> 1) : warp);
    const int   wn2      = (NW_N == 4) ? (warp & 3) : ((NW_N == 2) ? (warp & 1) : 0);
    const int   y0       = wm4 * 16;
    const int   x0       = wn2 * 16;

    for (int c_loc = 0; c_loc < nch_live; ++c_loc) {
        const int                   c  = chunk0 + c_loc;
        const int                   t0 = c * C;
        const int                   Cc = q4_min(C, T - t0);
        const q4k_gdn_wy_tc_kh_ptrs kp = q4k_gdn_wy_tc_get_kh(wy_raw, c_loc, kh, Hk, Hv, S);
        const q4k_gdn_wy_tc_vh_ptrs vp = q4k_gdn_wy_tc_get_vh(wy_raw, c_loc, h, Hk, Hv, S);

        if (tid < C) {
            sm_eG[tid]  = tid < Cc ? vp.eG[tid] : 0.0f;
            sm_dC[tid]  = tid < Cc ? vp.dC[tid] : 0.0f;
            sm_scK[tid] = kp.scK[tid];
        } else if (tid < 2 * C && S > 64) {
            sm_scK[tid] = kp.scK[tid];
        }

        // Step 1 (merged): overlap cp.async(Wk16+Q16) with m_reg quant + double-buffered k0=64 + smUv prefetch
        float acc_o[2][4];
        {
            uint16_t * smM    = reinterpret_cast<uint16_t *>(scr);
            uint16_t * smWk0  = smM + (size_t) TILE_S * Q4_GDN_SWZ_MSTR;
            uint16_t * smQ0   = smWk0 + (size_t) C * Q4_GDN_SWZ_KSTR;
            uint16_t * smWk1  = DB_SMEM ? (smQ0 + (size_t) C * Q4_GDN_SWZ_KSTR) : smWk0;
            uint16_t * smQ1   = DB_SMEM ? (smWk1 + (size_t) C * Q4_GDN_SWZ_KSTR) : smQ0;
            uint16_t * smUv   = smQ0;  // disjoint from smU [0..U_BYTES) and smWk1/smQ1 when DB_SMEM && S > 64!

            // Pre-issue slab 0 Wk16 + Q16 cp.async BEFORE quantizing m_reg into smM so DRAM latency hides behind quant!
            bool cp_p0 = q4k_gdn_load_f16_slab_row_async_swz<NT>(tid, vp.Wk16, S, smWk0, q4_min(64, S));
            cp_p0      = q4k_gdn_load_f16_slab_row_async_swz<NT>(tid, kp.Q16, S, smQ0, q4_min(64, S)) || cp_p0;
#if __CUDA_ARCH__ >= 800
            if (cp_p0) {
                q4k_gdn_cp_commit();
            }
#endif
            {
                const int m_slab = (tid >> 2) & 1;
                q4k_gdn_quant_row4_16_1p_swz(it, m_reg, tid & 3, smM + (size_t) jm * Q4_GDN_SWZ_MSTR, jm,
                                             (tid & 7) * 2, &sm_scB[m_slab * TILE_S + jm]);
            }

            float acc_wk[2][4];
            Q4_UNROLL
            for (int nt = 0; nt < 2; ++nt) {
                acc_wk[nt][0] = 0.0f; acc_wk[nt][1] = 0.0f; acc_wk[nt][2] = 0.0f; acc_wk[nt][3] = 0.0f;
                acc_o[nt][0]  = 0.0f; acc_o[nt][1]  = 0.0f; acc_o[nt][2]  = 0.0f; acc_o[nt][3]  = 0.0f;
            }
            bool uv_in_smem = false;
            bool cp_nxt_db  = false;
            for (int k0 = 0; k0 < S; k0 += 64) {
                const int        slab   = k0 >> 6;
                const int        ks_lim = q4_min(64, S - k0);
                uint16_t * const smWk   = (DB_SMEM && (slab & 1)) ? smWk1 : smWk0;
                uint16_t * const smQ    = (DB_SMEM && (slab & 1)) ? smQ1 : smQ0;
                float * const    scA    = sm_scA + ((DB_SMEM && (slab & 1)) ? C : 0);
                float * const    scA2   = sm_scA2 + ((DB_SMEM && (slab & 1)) ? C : 0);
                if (k0 > 0 && !DB_SMEM) {
                    bool cp_k = q4k_gdn_load_f16_slab_row_async_swz<NT>(tid, vp.Wk16 + k0, S, smWk, ks_lim);
                    cp_k      = q4k_gdn_load_f16_slab_row_async_swz<NT>(tid, kp.Q16 + k0, S, smQ, ks_lim) || cp_k;
#if __CUDA_ARCH__ >= 800
                    if (cp_k) {
                        q4k_gdn_cp_commit();
                    }
#else
                    (void) cp_k;
#endif
                }
                if (tid < C) {
                    scA[tid]  = vp.scWk[(size_t) slab * C + tid];
                    scA2[tid] = kp.scQ[(size_t) slab * C + tid];
                }
#if __CUDA_ARCH__ >= 800
                if (k0 == 0 ? cp_p0 : (DB_SMEM ? cp_nxt_db : (ks_lim >= 64 && ((S & 7) == 0)))) {
                    q4k_gdn_cp_wait0();
                }
#endif
                q4_sync(it);

                // Overlap next slab Wk16+Q16 OR Uv16 cp.async directly with this slab's 16 HMMAs!
                if constexpr (DB_SMEM) {
                    if (k0 + 64 < S) {
                        const int        nlim = q4_min(64, S - (k0 + 64));
                        uint16_t * const nWk  = ((slab + 1) & 1) ? smWk1 : smWk0;
                        uint16_t * const nQ   = ((slab + 1) & 1) ? smQ1 : smQ0;
                        cp_nxt_db = q4k_gdn_load_f16_slab_row_async_swz<NT>(tid, vp.Wk16 + k0 + 64, S, nWk, nlim);
                        cp_nxt_db = q4k_gdn_load_f16_slab_row_async_swz<NT>(tid, kp.Q16 + k0 + 64, S, nQ, nlim) || cp_nxt_db;
#if __CUDA_ARCH__ >= 800
                        if (cp_nxt_db) {
                            q4k_gdn_cp_commit();
                        }
#endif
                    } else if ((slab & 1) != 0) {
#if __CUDA_ARCH__ >= 800
                        const uint16_t * uv_src = vp.Uv16 + j0;
                        if (JB_act == TILE_S && ((S & 7) == 0) && (((uintptr_t) uv_src & 15u) == 0u)) {
                            constexpr int UV_CH = TILE_S / 8;  // 4 for TILE_S=32 (NT=256), 8 for TILE_S=64 (NT=512)
                            const int     ur    = tid / UV_CH;
                            const int     uc8   = tid % UV_CH;
                            q4k_gdn_cp_async16(smUv + (size_t) ur * TILE_S + uc8 * 8,
                                               uv_src + (size_t) ur * (size_t) S + uc8 * 8, true);
                            q4k_gdn_cp_commit();
                            uv_in_smem = true;
                        }
#endif
                    }
                }

                const int   row_a = y0 + (lane & 15);
                const int   hi8_a = lane >> 4;
                const int   row_b = x0 + ((lane >> 4) * 8) + (lane & 7);
                const int   hi8_b = (lane >> 3) & 1;
                const int   r0    = y0 + (lane >> 2);
                const int   r1    = r0 + 8;
                const int   mb    = slab * TILE_S;
                const float sw0   = scA[r0],  sw1 = scA[r1];
                const float sq0   = scA2[r0], sq1 = scA2[r1];

#if __CUDA_ARCH__ >= 800
                uint32_t dw[2][2], dq[2][2];
                Q4_UNROLL
                for (int nt = 0; nt < 2; ++nt) {
                    dw[nt][0] = 0u; dw[nt][1] = 0u;
                    dq[nt][0] = 0u; dq[nt][1] = 0u;
                }
                for (int ks = 0; ks < ks_lim; ks += 16) {
                    const int c8_a = (ks >> 3) + hi8_a;
                    const int c8_b = ((k0 + ks) >> 3) + hi8_b;
                    uint32_t  aw0, aw1, aw2, aw3, aq0, aq1, aq2, aq3, bh0, bh1, bh2, bh3;
                    q4k_gdn_ldmatrix_x4(aw0, aw1, aw2, aw3,
                                        smWk + (size_t) row_a * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(row_a, c8_a) * 8);
                    q4k_gdn_ldmatrix_x4(aq0, aq1, aq2, aq3,
                                        smQ + (size_t) row_a * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(row_a, c8_a) * 8);
                    q4k_gdn_ldmatrix_x4(bh0, bh1, bh2, bh3,
                                        smM + (size_t) row_b * Q4_GDN_SWZ_MSTR + q4k_gdn_swz8(row_b, c8_b) * 8);
                    q4k_gdn_mma_f16(dw[0][0], dw[0][1], aw0, aw1, aw2, aw3, bh0, bh1, dw[0][0], dw[0][1]);
                    q4k_gdn_mma_f16(dw[1][0], dw[1][1], aw0, aw1, aw2, aw3, bh2, bh3, dw[1][0], dw[1][1]);
                    q4k_gdn_mma_f16(dq[0][0], dq[0][1], aq0, aq1, aq2, aq3, bh0, bh1, dq[0][0], dq[0][1]);
                    q4k_gdn_mma_f16(dq[1][0], dq[1][1], aq0, aq1, aq2, aq3, bh2, bh3, dq[1][0], dq[1][1]);
                }
                Q4_UNROLL
                for (int nt = 0; nt < 2; ++nt) {
                    const int    c0  = x0 + nt * 8 + (lane & 3) * 2;
                    const float  sb0 = sm_scB[mb + c0], sb1 = sm_scB[mb + c0 + 1];
                    const float2 fw0 = __half22float2(*reinterpret_cast<const __half2 *>(&dw[nt][0]));
                    const float2 fw1 = __half22float2(*reinterpret_cast<const __half2 *>(&dw[nt][1]));
                    const float2 fq0 = __half22float2(*reinterpret_cast<const __half2 *>(&dq[nt][0]));
                    const float2 fq1 = __half22float2(*reinterpret_cast<const __half2 *>(&dq[nt][1]));
                    acc_wk[nt][0] = acc_wk[nt][0] + fw0.x * sw0 * sb0;
                    acc_wk[nt][1] = acc_wk[nt][1] + fw0.y * sw0 * sb1;
                    acc_wk[nt][2] = acc_wk[nt][2] + fw1.x * sw1 * sb0;
                    acc_wk[nt][3] = acc_wk[nt][3] + fw1.y * sw1 * sb1;
                    acc_o[nt][0]  = acc_o[nt][0]  + fq0.x * sq0 * sb0;
                    acc_o[nt][1]  = acc_o[nt][1]  + fq0.y * sq0 * sb1;
                    acc_o[nt][2]  = acc_o[nt][2]  + fq1.x * sq1 * sb0;
                    acc_o[nt][3]  = acc_o[nt][3]  + fq1.y * sq1 * sb1;
                }
#else
                float dw[2][4], dq[2][4];
                Q4_UNROLL
                for (int nt = 0; nt < 2; ++nt) {
                    dw[nt][0] = 0.0f; dw[nt][1] = 0.0f; dw[nt][2] = 0.0f; dw[nt][3] = 0.0f;
                    dq[nt][0] = 0.0f; dq[nt][1] = 0.0f; dq[nt][2] = 0.0f; dq[nt][3] = 0.0f;
                }
                for (int ks = 0; ks < ks_lim; ks += 16) {
                    const int c8_a = (ks >> 3) + hi8_a;
                    const int c8_b = ((k0 + ks) >> 3) + hi8_b;
                    uint32_t  aw0, aw1, aw2, aw3, aq0, aq1, aq2, aq3, bh0, bh1, bh2, bh3;
                    q4k_gdn_ldmatrix_x4(aw0, aw1, aw2, aw3,
                                        smWk + (size_t) row_a * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(row_a, c8_a) * 8);
                    q4k_gdn_ldmatrix_x4(aq0, aq1, aq2, aq3,
                                        smQ + (size_t) row_a * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(row_a, c8_a) * 8);
                    q4k_gdn_ldmatrix_x4(bh0, bh1, bh2, bh3,
                                        smM + (size_t) row_b * Q4_GDN_SWZ_MSTR + q4k_gdn_swz8(row_b, c8_b) * 8);
                    q4k_gdn_mma_f32(dw[0][0], dw[0][1], dw[0][2], dw[0][3], aw0, aw1, aw2, aw3, bh0, bh1, dw[0][0], dw[0][1], dw[0][2], dw[0][3]);
                    q4k_gdn_mma_f32(dw[1][0], dw[1][1], dw[1][2], dw[1][3], aw0, aw1, aw2, aw3, bh2, bh3, dw[1][0], dw[1][1], dw[1][2], dw[1][3]);
                    q4k_gdn_mma_f32(dq[0][0], dq[0][1], dq[0][2], dq[0][3], aq0, aq1, aq2, aq3, bh0, bh1, dq[0][0], dq[0][1], dq[0][2], dq[0][3]);
                    q4k_gdn_mma_f32(dq[1][0], dq[1][1], dq[1][2], dq[1][3], aq0, aq1, aq2, aq3, bh2, bh3, dq[1][0], dq[1][1], dq[1][2], dq[1][3]);
                }
                Q4_UNROLL
                for (int nt = 0; nt < 2; ++nt) {
                    const int   c0  = x0 + nt * 8 + (lane & 3) * 2;
                    const float sb0 = sm_scB[mb + c0], sb1 = sm_scB[mb + c0 + 1];
                    acc_wk[nt][0] = acc_wk[nt][0] + dw[nt][0] * sw0 * sb0;
                    acc_wk[nt][1] = acc_wk[nt][1] + dw[nt][1] * sw0 * sb1;
                    acc_wk[nt][2] = acc_wk[nt][2] + dw[nt][2] * sw1 * sb0;
                    acc_wk[nt][3] = acc_wk[nt][3] + dw[nt][3] * sw1 * sb1;
                    acc_o[nt][0]  = acc_o[nt][0]  + dq[nt][0] * sq0 * sb0;
                    acc_o[nt][1]  = acc_o[nt][1]  + dq[nt][1] * sq0 * sb1;
                    acc_o[nt][2]  = acc_o[nt][2]  + dq[nt][2] * sq1 * sb0;
                    acc_o[nt][3]  = acc_o[nt][3]  + dq[nt][3] * sq1 * sb1;
                }
#endif
                if (!DB_SMEM || (k0 + 64 >= S)) {
#if __CUDA_ARCH__ >= 800
                    if (uv_in_smem) {
                        q4k_gdn_cp_wait0();
                    }
#endif
                    q4_sync(it);
                }
            }

            const int   r0   = y0 + (lane >> 2);
            const int   r1   = r0 + 8;
            const float suv0 = (r0 < Cc) ? vp.scUv[(size_t) uv_slb * C + r0] : 0.0f;
            const float suv1 = (r1 < Cc) ? vp.scUv[(size_t) uv_slb * C + r1] : 0.0f;
            const float eg0  = sm_eG[r0], eg1 = sm_eG[r1];
            Q4_UNROLL
            for (int nt = 0; nt < 2; ++nt) {
                const int c0 = x0 + nt * 8 + (lane & 3) * 2;
                float u00 = 0.0f, u01 = 0.0f, u10 = 0.0f, u11 = 0.0f;
                if (uv_in_smem) {
                    if (r0 < Cc) {
                        const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(smUv + (size_t) r0 * TILE_S + c0));
                        u00 = f0.x * suv0; u01 = f0.y * suv0;
                    }
                    if (r1 < Cc) {
                        const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(smUv + (size_t) r1 * TILE_S + c0));
                        u10 = f1.x * suv1; u11 = f1.y * suv1;
                    }
                } else if (c0 + 1 < JB_act) {
                    if (r0 < Cc) {
                        const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(vp.Uv16 + (size_t) r0 * S + j0 + c0));
                        u00 = f0.x * suv0; u01 = f0.y * suv0;
                    }
                    if (r1 < Cc) {
                        const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(vp.Uv16 + (size_t) r1 * S + j0 + c0));
                        u10 = f1.x * suv1; u11 = f1.y * suv1;
                    }
                } else if (c0 < JB_act) {
                    if (r0 < Cc) u00 = q4k_gdn_f16_to_f32(vp.Uv16[(size_t) r0 * S + j0 + c0]) * suv0;
                    if (r1 < Cc) u10 = q4k_gdn_f16_to_f32(vp.Uv16[(size_t) r1 * S + j0 + c0]) * suv1;
                }
                smU[r0 * U_STR + c0]     = (r0 < Cc && c0 < JB_act) ? (u00 - acc_wk[nt][0]) : 0.0f;
                smU[r0 * U_STR + c0 + 1] = (r0 < Cc && c0 + 1 < JB_act) ? (u01 - acc_wk[nt][1]) : 0.0f;
                smU[r1 * U_STR + c0]     = (r1 < Cc && c0 < JB_act) ? (u10 - acc_wk[nt][2]) : 0.0f;
                smU[r1 * U_STR + c0 + 1] = (r1 < Cc && c0 + 1 < JB_act) ? (u11 - acc_wk[nt][3]) : 0.0f;
                acc_o[nt][0] *= eg0; acc_o[nt][1] *= eg0;
                acc_o[nt][2] *= eg1; acc_o[nt][3] *= eg1;
            }
            q4_sync(it);
        }

        // Step 2: overlap cp.async(Wq16) with smU quant -> o = scale * (acc_o + Wq16 * smU)
        {
            uint16_t * smWq   = reinterpret_cast<uint16_t *>(scr23);
            uint16_t * smU_hi = smWq + (size_t) C * Q4_GDN_SWZ_KSTR;

            const bool cp_wq = q4k_gdn_load_f16_slab_row_async_swz<NT>(tid, vp.Wq16, C, smWq, C);
#if __CUDA_ARCH__ >= 800
            if (cp_wq) {
                q4k_gdn_cp_commit();
            }
#else
            (void) cp_wq;
#endif
            if (tid < C) {
                sm_scA[tid] = vp.scWq[tid];
            }
            {
                const int j   = tid >> 3;
                const int seg = tid & 7;
                const int s0  = seg * 8;
                float     uv[8];
                float     amax = 0.0f;
                Q4_UNROLL
                for (int m = 0; m < 8; ++m) {
                    const float v = (s0 + m < Cc && j < JB_act) ? smU[(s0 + m) * U_STR + j] : 0.0f;
                    uv[m]         = v;
                    amax          = fmaxf(amax, fabsf(v));
                }
                amax = fmaxf(amax, q4_shfl_xor(it, amax, 1));
                amax = fmaxf(amax, q4_shfl_xor(it, amax, 2));
                amax = fmaxf(amax, q4_shfl_xor(it, amax, 4));
                const int   e      = q4k_gdn_expo(amax);
                const float sc_inv = q4k_gdn_pow2(-e);
                if (seg == 0) {
                    sm_scB[j] = q4k_gdn_pow2(e);
                }
                __half * uh = reinterpret_cast<__half *>(smU_hi);
                Q4_UNROLL
                for (int m = 0; m < 8; ++m) {
                    uh[(s0 + m) * U16_STR + j] = __float2half_rn(uv[m] * sc_inv);
                }
            }
#if __CUDA_ARCH__ >= 800
            if (cp_wq) {
                q4k_gdn_cp_wait0();
            }
#endif
            q4_sync(it);

            float     d_hi[2][4];
            const int row_a  = y0 + (lane & 15);
            const int hi8_a  = lane >> 4;
            const int row_b  = lane & 15;
            const int col_b0 = x0 + (lane >> 4) * 8;
#if __CUDA_ARCH__ >= 800
            uint32_t dh[2][2];
            dh[0][0] = 0u; dh[0][1] = 0u; dh[1][0] = 0u; dh[1][1] = 0u;
            for (int ks = 0; ks < Cc; ks += 16) {
                const int c8_a = (ks >> 3) + hi8_a;
                uint32_t  ah0, ah1, ah2, ah3, bh0, bh1, bh2, bh3;
                q4k_gdn_ldmatrix_x4(ah0, ah1, ah2, ah3,
                                    smWq + (size_t) row_a * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(row_a, c8_a) * 8);
                q4k_gdn_ldmatrix_x4_trans(bh0, bh1, bh2, bh3, smU_hi + (size_t) (ks + row_b) * (size_t) U16_STR + col_b0);
                q4k_gdn_mma_f16(dh[0][0], dh[0][1], ah0, ah1, ah2, ah3, bh0, bh1, dh[0][0], dh[0][1]);
                q4k_gdn_mma_f16(dh[1][0], dh[1][1], ah0, ah1, ah2, ah3, bh2, bh3, dh[1][0], dh[1][1]);
            }
            Q4_UNROLL
            for (int nt = 0; nt < 2; ++nt) {
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&dh[nt][0]));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&dh[nt][1]));
                d_hi[nt][0] = f0.x; d_hi[nt][1] = f0.y;
                d_hi[nt][2] = f1.x; d_hi[nt][3] = f1.y;
            }
#else
            Q4_UNROLL
            for (int nt = 0; nt < 2; ++nt) {
                d_hi[nt][0] = 0.0f; d_hi[nt][1] = 0.0f; d_hi[nt][2] = 0.0f; d_hi[nt][3] = 0.0f;
            }
            for (int ks = 0; ks < Cc; ks += 16) {
                const int c8_a = (ks >> 3) + hi8_a;
                uint32_t  ah0, ah1, ah2, ah3, bh0, bh1, bh2, bh3;
                q4k_gdn_ldmatrix_x4(ah0, ah1, ah2, ah3,
                                    smWq + (size_t) row_a * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(row_a, c8_a) * 8);
                q4k_gdn_ldmatrix_x4_trans(bh0, bh1, bh2, bh3, smU_hi + (size_t) (ks + row_b) * (size_t) U16_STR + col_b0);
                q4k_gdn_mma_f32(d_hi[0][0], d_hi[0][1], d_hi[0][2], d_hi[0][3], ah0, ah1, ah2, ah3, bh0, bh1, d_hi[0][0], d_hi[0][1], d_hi[0][2], d_hi[0][3]);
                q4k_gdn_mma_f32(d_hi[1][0], d_hi[1][1], d_hi[1][2], d_hi[1][3], ah0, ah1, ah2, ah3, bh2, bh3, d_hi[1][0], d_hi[1][1], d_hi[1][2], d_hi[1][3]);
            }
#endif

            const int   r0  = y0 + (lane >> 2);
            const int   r1  = r0 + 8;
            const float sa0 = sm_scA[r0], sa1 = sm_scA[r1];
            Q4_UNROLL
            for (int nt = 0; nt < 2; ++nt) {
                const int   c0  = x0 + nt * 8 + (lane & 3) * 2;
                const float sb0 = sm_scB[c0], sb1 = sm_scB[c0 + 1];
                if (a.o_bf16 != 0) {
                    uint16_t * const o16 = reinterpret_cast<uint16_t *>(a.o);
                    if (c0 + 1 < JB_act) {
                        if (r0 < Cc) {
                            const uint32_t p0 = (uint32_t) q4_f32_to_bf16(scale * (acc_o[nt][0] + d_hi[nt][0] * sa0 * sb0)) |
                                                ((uint32_t) q4_f32_to_bf16(scale * (acc_o[nt][1] + d_hi[nt][1] * sa0 * sb1)) << 16);
                            *reinterpret_cast<uint32_t *>(o16 + (size_t) (t0 + r0) * (size_t) vd + (size_t) (h * S + j0 + c0)) = p0;
                        }
                        if (r1 < Cc) {
                            const uint32_t p1 = (uint32_t) q4_f32_to_bf16(scale * (acc_o[nt][2] + d_hi[nt][2] * sa1 * sb0)) |
                                                ((uint32_t) q4_f32_to_bf16(scale * (acc_o[nt][3] + d_hi[nt][3] * sa1 * sb1)) << 16);
                            *reinterpret_cast<uint32_t *>(o16 + (size_t) (t0 + r1) * (size_t) vd + (size_t) (h * S + j0 + c0)) = p1;
                        }
                    } else if (c0 < JB_act) {
                        if (r0 < Cc) {
                            o16[(size_t) (t0 + r0) * (size_t) vd + (size_t) (h * S + j0 + c0)] =
                                q4_f32_to_bf16(scale * (acc_o[nt][0] + d_hi[nt][0] * sa0 * sb0));
                        }
                        if (r1 < Cc) {
                            o16[(size_t) (t0 + r1) * (size_t) vd + (size_t) (h * S + j0 + c0)] =
                                q4_f32_to_bf16(scale * (acc_o[nt][2] + d_hi[nt][2] * sa1 * sb0));
                        }
                    }
                } else if (c0 + 1 < JB_act) {
                    if (r0 < Cc) {
                        *reinterpret_cast<float2 *>(a.o + (size_t) (t0 + r0) * (size_t) vd + (size_t) (h * S + j0 + c0)) =
                            make_float2(scale * (acc_o[nt][0] + d_hi[nt][0] * sa0 * sb0),
                                        scale * (acc_o[nt][1] + d_hi[nt][1] * sa0 * sb1));
                    }
                    if (r1 < Cc) {
                        *reinterpret_cast<float2 *>(a.o + (size_t) (t0 + r1) * (size_t) vd + (size_t) (h * S + j0 + c0)) =
                            make_float2(scale * (acc_o[nt][2] + d_hi[nt][2] * sa1 * sb0),
                                        scale * (acc_o[nt][3] + d_hi[nt][3] * sa1 * sb1));
                    }
                } else if (c0 < JB_act) {
                    if (r0 < Cc) {
                        a.o[(size_t) (t0 + r0) * (size_t) vd + (size_t) (h * S + j0 + c0)] =
                            scale * (acc_o[nt][0] + d_hi[nt][0] * sa0 * sb0);
                    }
                    if (r1 < Cc) {
                        a.o[(size_t) (t0 + r1) * (size_t) vd + (size_t) (h * S + j0 + c0)] =
                            scale * (acc_o[nt][2] + d_hi[nt][2] * sa1 * sb0);
                    }
                }
            }
            q4_sync(it);
        }

        // Step 3: M_sub = eG[Cc - 1] * M_sub + ((dC * scK) * u)^T * K16 (double-buffered smK when DB_SMEM)
        {
            const float egl = sm_eG[Cc - 1];
            Q4_UNROLL
            for (int e = 0; e < 16; ++e) {
                m_reg[e] *= egl;
            }

            uint16_t * smUt = reinterpret_cast<uint16_t *>(scr23);
            uint16_t * smK0 = smUt + (size_t) TILE_S * Q4_GDN_SWZ_KSTR;
            uint16_t * smK1 = DB_SMEM ? (smK0 + (size_t) C * Q4_GDN_SWZ_KSTR) : smK0;
            float *    smDm = reinterpret_cast<float *>(smK1 + (size_t) C * Q4_GDN_SWZ_KSTR);
            const int  y0m  = (TILE_S >= 32) ? ((warp >> 2) * 16) : 0;
            const int  x0i  = (warp & 3) * 16;

            bool cp_k_cur = false;
            if constexpr (DB_SMEM) {
                cp_k_cur = q4k_gdn_load_f16_slab_row_async_swz<NT>(tid, kp.K16, S, smK0, q4_min(64, S));
#if __CUDA_ARCH__ >= 800
                if (cp_k_cur) {
                    q4k_gdn_cp_commit();
                }
#endif
            }

            for (int k0 = 0; k0 < S; k0 += 64) {
                const int        slab     = k0 >> 6;
                const int        j_lim    = q4_min(64, S - k0);
                const float *    scK_slab = sm_scK + (size_t) slab * C;
                uint16_t * const smK      = (DB_SMEM && (slab & 1)) ? smK1 : smK0;
                if constexpr (!DB_SMEM) {
                    cp_k_cur = q4k_gdn_load_f16_slab_row_async_swz<NT>(tid, kp.K16 + k0, S, smK, j_lim);
#if __CUDA_ARCH__ >= 800
                    if (cp_k_cur) {
                        q4k_gdn_cp_commit();
                    }
#endif
                }
                {
                    const int j   = tid >> 3;
                    const int seg = tid & 7;
                    const int s0  = seg * 8;
                    float     usv[8];
                    float     amax = 0.0f;
                    Q4_UNROLL
                    for (int m = 0; m < 8; ++m) {
                        const int   s = s0 + m;
                        const float v = (s < Cc && j < JB_act) ? (sm_dC[s] * scK_slab[s]) * smU[s * U_STR + j] : 0.0f;
                        usv[m]        = v;
                        amax          = fmaxf(amax, fabsf(v));
                    }
                    amax = fmaxf(amax, q4_shfl_xor(it, amax, 1));
                    amax = fmaxf(amax, q4_shfl_xor(it, amax, 2));
                    amax = fmaxf(amax, q4_shfl_xor(it, amax, 4));
                    const int   e      = q4k_gdn_expo(amax);
                    const float sc_inv = q4k_gdn_pow2(-e);
                    if (seg == 0) {
                        sm_scA[j] = q4k_gdn_pow2(e);
                    }
                    __half2 h2[4];
                    Q4_UNROLL
                    for (int m = 0; m < 4; ++m) {
                        h2[m] = __floats2half2_rn(usv[2 * m] * sc_inv, usv[2 * m + 1] * sc_inv);
                    }
                    *reinterpret_cast<uint4 *>(smUt + (size_t) j * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(j, seg) * 8) =
                        *reinterpret_cast<const uint4 *>(h2);
                }
#if __CUDA_ARCH__ >= 800
                if (cp_k_cur) {
                    q4k_gdn_cp_wait0();
                }
#endif
                q4_sync(it);

                if constexpr (DB_SMEM) {
                    if (k0 + 64 < S) {
                        uint16_t * const nK = ((slab + 1) & 1) ? smK1 : smK0;
                        cp_k_cur = q4k_gdn_load_f16_slab_row_async_swz<NT>(tid, kp.K16 + k0 + 64, S, nK,
                                                                           q4_min(64, S - (k0 + 64)));
#if __CUDA_ARCH__ >= 800
                        if (cp_k_cur) {
                            q4k_gdn_cp_commit();
                        }
#endif
                    }
                }

                const int   row_a = y0m + (lane & 15);
                const int   hi8_a = lane >> 4;
                const int   row_b = lane & 15;
                const int   c8_b0 = (x0i >> 3) + (lane >> 4);
                const int   r0    = y0m + (lane >> 2);
                const int   r1    = r0 + 8;
                const float sa0   = sm_scA[r0], sa1 = sm_scA[r1];

#if __CUDA_ARCH__ >= 800
                uint32_t dh[2][2];
                dh[0][0] = 0u; dh[0][1] = 0u; dh[1][0] = 0u; dh[1][1] = 0u;
                for (int ks = 0; ks < Cc; ks += 16) {
                    const int c8_a = (ks >> 3) + hi8_a;
                    const int rb   = ks + row_b;
                    uint32_t  ah0, ah1, ah2, ah3, bh0, bh1, bh2, bh3;
                    q4k_gdn_ldmatrix_x4(ah0, ah1, ah2, ah3,
                                        smUt + (size_t) row_a * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(row_a, c8_a) * 8);
                    q4k_gdn_ldmatrix_x4_trans(bh0, bh1, bh2, bh3,
                                              smK + (size_t) rb * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(rb, c8_b0) * 8);
                    q4k_gdn_mma_f16(dh[0][0], dh[0][1], ah0, ah1, ah2, ah3, bh0, bh1, dh[0][0], dh[0][1]);
                    q4k_gdn_mma_f16(dh[1][0], dh[1][1], ah0, ah1, ah2, ah3, bh2, bh3, dh[1][0], dh[1][1]);
                }
                Q4_UNROLL
                for (int nt = 0; nt < 2; ++nt) {
                    const int    c0 = x0i + nt * 8 + (lane & 3) * 2;
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&dh[nt][0]));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&dh[nt][1]));
                    smDm[r0 * 65 + c0]     = f0.x * sa0;
                    smDm[r0 * 65 + c0 + 1] = f0.y * sa0;
                    smDm[r1 * 65 + c0]     = f1.x * sa1;
                    smDm[r1 * 65 + c0 + 1] = f1.y * sa1;
                }
#else
                float d_hi[2][4];
                Q4_UNROLL
                for (int nt = 0; nt < 2; ++nt) {
                    d_hi[nt][0] = 0.0f; d_hi[nt][1] = 0.0f; d_hi[nt][2] = 0.0f; d_hi[nt][3] = 0.0f;
                }
                for (int ks = 0; ks < Cc; ks += 16) {
                    const int c8_a = (ks >> 3) + hi8_a;
                    const int rb   = ks + row_b;
                    uint32_t  ah0, ah1, ah2, ah3, bh0, bh1, bh2, bh3;
                    q4k_gdn_ldmatrix_x4(ah0, ah1, ah2, ah3,
                                        smUt + (size_t) row_a * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(row_a, c8_a) * 8);
                    q4k_gdn_ldmatrix_x4_trans(bh0, bh1, bh2, bh3,
                                              smK + (size_t) rb * Q4_GDN_SWZ_KSTR + q4k_gdn_swz8(rb, c8_b0) * 8);
                    q4k_gdn_mma_f32(d_hi[0][0], d_hi[0][1], d_hi[0][2], d_hi[0][3], ah0, ah1, ah2, ah3, bh0, bh1, d_hi[0][0], d_hi[0][1], d_hi[0][2], d_hi[0][3]);
                    q4k_gdn_mma_f32(d_hi[1][0], d_hi[1][1], d_hi[1][2], d_hi[1][3], ah0, ah1, ah2, ah3, bh2, bh3, d_hi[1][0], d_hi[1][1], d_hi[1][2], d_hi[1][3]);
                }
                Q4_UNROLL
                for (int nt = 0; nt < 2; ++nt) {
                    const int c0           = x0i + nt * 8 + (lane & 3) * 2;
                    smDm[r0 * 65 + c0]     = d_hi[nt][0] * sa0;
                    smDm[r0 * 65 + c0 + 1] = d_hi[nt][1] * sa0;
                    smDm[r1 * 65 + c0]     = d_hi[nt][2] * sa1;
                    smDm[r1 * 65 + c0 + 1] = d_hi[nt][3] * sa1;
                }
#endif
                q4_sync(it);

                if (((tid >> 2) & 1) == slab) {
                    const int c_loc_base = (tid & 3) * 16;
                    Q4_UNROLL
                    for (int e = 0; e < 16; ++e) {
                        m_reg[e] = m_reg[e] + smDm[jm * 65 + c_loc_base + e];
                    }
                }
                if (k0 + 64 < S) {
                    q4_sync(it);
                }
            }
            if (c_loc + 1 < nch_live) {
                q4_sync(it);
            }
        }
    }

    if (has_snap && (chunk0 + nch) * C >= T) {
        if (jm < JB_act) {
            float * M_snap = reinterpret_cast<float *>(a.st.snap_prev + a.ssm_off) + ((size_t) h * S + (size_t) j0) * S;
            Q4_UNROLL
            for (int e = 0; e < 16; ++e) {
                if (ic0 + e < S) {
                    M_snap[(size_t) jm * S + ic0 + e] = m_reg[e];
                }
            }
        }
        q4_sync(it);
        const int t_last = T_raw - 1;
        const int kd     = q4a_gdn_kd(a);
        const int cd     = q4a_gdn_cd(a);
        float *   sm_q   = sm_eG;
        float *   sm_k   = sm_q + 128;
        float *   sm_v   = sm_k + 128;
        for (int i = tid; i < S; i += NT) {
            const size_t base_t = (size_t) t_last * (size_t) cd;
            if (a.x_f16 != 0) {
                const uint16_t * x16 = reinterpret_cast<const uint16_t *>(a.x);
                sm_q[i]              = q4k_gdn_f16_to_f32(x16[base_t + (size_t) kh * S + (size_t) i]);
                sm_k[i]              = q4k_gdn_f16_to_f32(x16[base_t + (size_t) kd + (size_t) kh * S + (size_t) i]);
            } else {
                sm_q[i] = a.x[base_t + (size_t) kh * S + (size_t) i];
                sm_k[i] = a.x[base_t + (size_t) kd + (size_t) kh * S + (size_t) i];
            }
        }
        if (tid < JB_act) {
            const size_t v_idx = (size_t) t_last * (size_t) cd + (size_t) (2 * kd + h * S + j0 + tid);
            sm_v[tid]          = (a.x_f16 != 0) ? q4k_gdn_f16_to_f32(reinterpret_cast<const uint16_t *>(a.x)[v_idx])
                                                : a.x[v_idx];
        }
        q4_sync(it);
        const float decay = q4k_gdn_tc_expf(a.g[(size_t) t_last * (size_t) Hv + (size_t) h]);
        const float beta  = a.beta[(size_t) t_last * (size_t) Hv + (size_t) h];
        float       pred  = 0.0f;
        Q4_UNROLL
        for (int e = 0; e < 16; ++e) {
            m_reg[e]       = m_reg[e] * decay;
            const float kv = (ic0 + e < S) ? sm_k[ic0 + e] : 0.0f;
            pred           = q4_fma(m_reg[e], kv, pred);
        }
        pred = pred + q4_shfl_xor(it, pred, 4);
        pred = pred + q4_shfl_xor(it, pred, 2);
        pred = pred + q4_shfl_xor(it, pred, 1);
        const float delta = (jm < JB_act) ? ((sm_v[jm] - pred) * beta) : 0.0f;
        float       o_acc = 0.0f;
        Q4_UNROLL
        for (int e = 0; e < 16; ++e) {
            const float kv = (ic0 + e < S) ? sm_k[ic0 + e] : 0.0f;
            const float qv = (ic0 + e < S) ? sm_q[ic0 + e] : 0.0f;
            m_reg[e]       = q4_fma(kv, delta, m_reg[e]);
            o_acc          = q4_fma(m_reg[e], qv, o_acc);
        }
        o_acc = o_acc + q4_shfl_xor(it, o_acc, 4);
        o_acc = o_acc + q4_shfl_xor(it, o_acc, 2);
        o_acc = o_acc + q4_shfl_xor(it, o_acc, 1);
        if ((tid & 7) == 0 && jm < JB_act) {
            const float ov = o_acc * scale;
            if (a.o_bf16 != 0) {
                reinterpret_cast<uint16_t *>(a.o)[(size_t) t_last * (size_t) vd + (size_t) (h * S + j0 + jm)] =
                    q4_f32_to_bf16(ov);
            } else {
                a.o[(size_t) t_last * (size_t) vd + (size_t) (h * S + j0 + jm)] = ov;
            }
        }
    }

    if (jm < JB_act) {
        Q4_UNROLL
        for (int e = 0; e < 16; ++e) {
            if (ic0 + e < S) {
                M_h[(size_t) jm * S + ic0 + e] = m_reg[e];
            }
        }
    }
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
    if constexpr (TILE_S <= 32) {
    constexpr int U_STR = TILE_S + 1;
    constexpr int NW_N  = TILE_S / 16;
    const int     T     = a.seq.step->T;
    if (T <= chunk0 * C) {
        return;
    }
    const int S      = a.S;
    const int j0     = it.bx() * TILE_S;
    const int JB_act = q4_min(TILE_S, S - j0);
    if (JB_act <= 0) {
        return;
    }
    const int h      = it.by();
    const int Hk     = a.Hk;
    const int Hv     = a.Hv;
    const int kh     = h % Hk;
    const int vd     = q4a_gdn_vd(a);
    const int tid    = it.tid();
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int uv_slb = j0 >> 6;

    const int jm  = tid >> 3;
    const int ic0 = (tid & 7) * 16;
    float *   M_h = q4a_gdn_ssm(a, a.seq.step->slot) + ((size_t) h * S + (size_t) j0) * S;
    float     m_reg[16];
    Q4_UNROLL
    for (int e = 0; e < 16; ++e) {
        m_reg[e] = (jm < JB_act && ic0 + e < S) ? M_h[(size_t) jm * S + ic0 + e] : 0.0f;
    }

    constexpr size_t SM_U_F = (size_t) C * (size_t) U_STR;
    constexpr size_t PERM_B = ((SM_U_F + 5u * (size_t) C) * sizeof(float) + 63u) & ~(size_t) 63u;
    float *          smU    = reinterpret_cast<float *>(lds);
    float *          sm_eG  = smU + SM_U_F;
    float *          sm_dC  = sm_eG + C;
    float *          sm_scA = sm_dC + C;
    float *          sm_scB = sm_scA + C;
    unsigned char *  scr    = lds + PERM_B;

    uint8_t *   wy_raw   = reinterpret_cast<uint8_t *>(a.wy);
    const float scale    = 1.0f / q4_sqrtf((float) S);
    const int   nch_live = q4_min(nch, (T - chunk0 * C + C - 1) / C);
    const int   w_m      = (NW_N == 2) ? (warp >> 1) : warp;
    const int   w_n      = (NW_N == 2) ? (warp & 1) : 0;
    const int   y0       = w_m * 16;
    const int   x0       = w_n * 16;
    const int   r0       = y0 + (lane & 1) + ((lane & 16) ? 4 : 0) + ((lane & 4) ? 8 : 0);
    const int   r2       = r0 + 2;
    const int   c0       = x0 + ((lane & 2) ? 2 : 0) + ((lane & 8) ? 8 : 0);

    for (int c_loc = 0; c_loc < nch_live; ++c_loc) {
        const int                   c  = chunk0 + c_loc;
        const int                   t0 = c * C;
        const int                   Cc = q4_min(C, T - t0);
        const q4k_gdn_wy_tc_kh_ptrs kp = q4k_gdn_wy_tc_get_kh(wy_raw, c_loc, kh, Hk, Hv, S);
        const q4k_gdn_wy_tc_vh_ptrs vp = q4k_gdn_wy_tc_get_vh(wy_raw, c_loc, h, Hk, Hv, S);

        if (tid < C) {
            sm_eG[tid] = tid < Cc ? vp.eG[tid] : 0.0f;
            sm_dC[tid] = tid < Cc ? vp.dC[tid] : 0.0f;
        }

        float acc_o[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        // Step 1: stage M_sub [TILE_S][S], compute u = Uv16*scUv - Wk16*M^T and acc_o = eG*(Q16*M^T)
        {
            uint16_t * smM  = reinterpret_cast<uint16_t *>(scr);
            uint16_t * smX  = smM + (size_t) TILE_S * Q4_GDN_TC_MSTR;
            const int  slab = (tid >> 2) & 1;
            q4k_gdn_v70_quant_row4_16(it, m_reg, tid & 3, smM + (size_t) jm * Q4_GDN_TC_MSTR + ic0,
                                      &sm_scB[slab * TILE_S + jm]);

            float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int k0 = 0; k0 < S; k0 += 64) {
                const int slb    = k0 >> 6;
                const int ks_lim = q4_min(64, S - k0);
                q4k_gdn_load_f16_slab_row<NT>(tid, vp.Wk16 + k0, S, smX, ks_lim);
                if (tid < C) {
                    sm_scA[tid] = vp.scWk[(size_t) slb * C + tid];
                }
                q4_sync(it);

                float d_hi[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (int ks = 0; ks < ks_lim; ks += 16) {
                    q4k_gdn_v70_mma16(d_hi, smX, Q4_GDN_TC_KSTR, y0, ks, smM, Q4_GDN_TC_MSTR, x0, k0 + ks, lane);
                }
                const int   mb  = slb * TILE_S;
                const float sa0 = sm_scA[r0], sa2 = sm_scA[r2];
                const float sb0 = sm_scB[mb + c0], sb1 = sm_scB[mb + c0 + 1];
                const float sb4 = sm_scB[mb + c0 + 4], sb5 = sm_scB[mb + c0 + 5];
                acc_u[0] += d_hi[0] * sa0 * sb0;
                acc_u[1] += d_hi[1] * sa0 * sb1;
                acc_u[2] += d_hi[2] * sa2 * sb0;
                acc_u[3] += d_hi[3] * sa2 * sb1;
                acc_u[4] += d_hi[4] * sa0 * sb4;
                acc_u[5] += d_hi[5] * sa0 * sb5;
                acc_u[6] += d_hi[6] * sa2 * sb4;
                acc_u[7] += d_hi[7] * sa2 * sb5;
                q4_sync(it);
            }

            {
                const float suv0    = (r0 < Cc) ? vp.scUv[(size_t) uv_slb * C + r0] : 0.0f;
                const float suv2    = (r2 < Cc) ? vp.scUv[(size_t) uv_slb * C + r2] : 0.0f;
                const int   cols[4] = {c0, c0 + 1, c0 + 4, c0 + 5};
                const float u0[4]   = {acc_u[0], acc_u[1], acc_u[4], acc_u[5]};
                const float u2[4]   = {acc_u[2], acc_u[3], acc_u[6], acc_u[7]};
                Q4_UNROLL
                for (int q = 0; q < 4; ++q) {
                    const int cc = cols[q];
                    smU[r0 * U_STR + cc] = (r0 < Cc && cc < JB_act)
                                               ? (q4k_gdn_f16_to_f32(vp.Uv16[(size_t) r0 * S + j0 + cc]) * suv0 - u0[q])
                                               : 0.0f;
                    smU[r2 * U_STR + cc] = (r2 < Cc && cc < JB_act)
                                               ? (q4k_gdn_f16_to_f32(vp.Uv16[(size_t) r2 * S + j0 + cc]) * suv2 - u2[q])
                                               : 0.0f;
                }
            }

            for (int k0 = 0; k0 < S; k0 += 64) {
                const int slb    = k0 >> 6;
                const int ks_lim = q4_min(64, S - k0);
                q4k_gdn_load_f16_slab_row<NT>(tid, kp.Q16 + k0, S, smX, ks_lim);
                if (tid < C) {
                    sm_scA[tid] = kp.scQ[(size_t) slb * C + tid];
                }
                q4_sync(it);

                float d_hi[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (int ks = 0; ks < ks_lim; ks += 16) {
                    q4k_gdn_v70_mma16(d_hi, smX, Q4_GDN_TC_KSTR, y0, ks, smM, Q4_GDN_TC_MSTR, x0, k0 + ks, lane);
                }
                const int   mb  = slb * TILE_S;
                const float sa0 = sm_scA[r0], sa2 = sm_scA[r2];
                const float sb0 = sm_scB[mb + c0], sb1 = sm_scB[mb + c0 + 1];
                const float sb4 = sm_scB[mb + c0 + 4], sb5 = sm_scB[mb + c0 + 5];
                acc_o[0] += d_hi[0] * sa0 * sb0;
                acc_o[1] += d_hi[1] * sa0 * sb1;
                acc_o[2] += d_hi[2] * sa2 * sb0;
                acc_o[3] += d_hi[3] * sa2 * sb1;
                acc_o[4] += d_hi[4] * sa0 * sb4;
                acc_o[5] += d_hi[5] * sa0 * sb5;
                acc_o[6] += d_hi[6] * sa2 * sb4;
                acc_o[7] += d_hi[7] * sa2 * sb5;
                q4_sync(it);
            }
            const float eg0 = sm_eG[r0], eg2 = sm_eG[r2];
            acc_o[0] *= eg0; acc_o[1] *= eg0; acc_o[4] *= eg0; acc_o[5] *= eg0;
            acc_o[2] *= eg2; acc_o[3] *= eg2; acc_o[6] *= eg2; acc_o[7] *= eg2;
        }

        // Step 2: o = scale * (acc_o + Wq16 * smU)
        {
            uint16_t * smWq = reinterpret_cast<uint16_t *>(scr);
            uint16_t * smUt = smWq + (size_t) C * Q4_GDN_TC_KSTR;

            q4k_gdn_load_f16_slab_row<NT>(tid, vp.Wq16, C, smWq, C);
            if (tid < C) {
                sm_scA[tid] = vp.scWq[tid];
            }
            {
                const int j   = tid >> 3;
                const int seg = tid & 7;
                const int s0  = seg * 8;
                float     uv[8];
                float     amax = 0.0f;
                Q4_UNROLL
                for (int m = 0; m < 8; ++m) {
                    const float v = (s0 + m < Cc && j < JB_act) ? smU[(s0 + m) * U_STR + j] : 0.0f;
                    uv[m]         = v;
                    amax          = fmaxf(amax, fabsf(v));
                }
                amax = fmaxf(amax, q4_shfl_xor(it, amax, 1));
                amax = fmaxf(amax, q4_shfl_xor(it, amax, 2));
                amax = fmaxf(amax, q4_shfl_xor(it, amax, 4));
                const int   e      = q4k_gdn_expo(amax);
                const float sc_inv = q4k_gdn_pow2(-e);
                if (seg == 0) {
                    sm_scB[j] = q4k_gdn_pow2(e);
                }
                uint32_t * oh = reinterpret_cast<uint32_t *>(smUt + (size_t) j * Q4_GDN_TC_KSTR + s0);
                Q4_UNROLL
                for (int m = 0; m < 4; ++m) {
                    oh[m] = q4k_gdn_v70_pack_h2(uv[2 * m] * sc_inv, uv[2 * m + 1] * sc_inv);
                }
            }
            q4_sync(it);

            float d_hi[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int ks = 0; ks < Cc; ks += 16) {
                q4k_gdn_v70_mma16(d_hi, smWq, Q4_GDN_TC_KSTR, y0, ks, smUt, Q4_GDN_TC_KSTR, x0, ks, lane);
            }

            const float sa0     = sm_scA[r0], sa2 = sm_scA[r2];
            const int   cols[4] = {c0, c0 + 1, c0 + 4, c0 + 5};
            const float o0[4]   = {acc_o[0], acc_o[1], acc_o[4], acc_o[5]};
            const float o2[4]   = {acc_o[2], acc_o[3], acc_o[6], acc_o[7]};
            const float d0[4]   = {d_hi[0], d_hi[1], d_hi[4], d_hi[5]};
            const float d2[4]   = {d_hi[2], d_hi[3], d_hi[6], d_hi[7]};
            Q4_UNROLL
            for (int q = 0; q < 4; ++q) {
                const int cc = cols[q];
                if (cc < JB_act) {
                    const float sb = sm_scB[cc];
                    if (r0 < Cc) {
                        a.o[(size_t) (t0 + r0) * (size_t) vd + (size_t) (h * S + j0 + cc)] =
                            scale * (o0[q] + d0[q] * sa0 * sb);
                    }
                    if (r2 < Cc) {
                        a.o[(size_t) (t0 + r2) * (size_t) vd + (size_t) (h * S + j0 + cc)] =
                            scale * (o2[q] + d2[q] * sa2 * sb);
                    }
                }
            }
            q4_sync(it);
        }

        // Step 3: M_sub = eG[Cc - 1] * M_sub + ((dC * scK) * u)^T * K16
        {
            const float egl = sm_eG[Cc - 1];
            Q4_UNROLL
            for (int e = 0; e < 16; ++e) {
                m_reg[e] *= egl;
            }

            uint16_t * smUt = reinterpret_cast<uint16_t *>(scr);
            uint16_t * smK  = smUt + (size_t) TILE_S * Q4_GDN_TC_KSTR;
            const int  y0m  = (TILE_S == 32) ? ((warp >> 2) * 16) : 0;
            const int  x0i  = (warp & 3) * 16;
            const int  rm0  = y0m + (lane & 1) + ((lane & 16) ? 4 : 0) + ((lane & 4) ? 8 : 0);
            const int  rm2  = rm0 + 2;
            const int  cm0  = x0i + ((lane & 2) ? 2 : 0) + ((lane & 8) ? 8 : 0);

            for (int k0 = 0; k0 < S; k0 += 64) {
                const int slb   = k0 >> 6;
                const int j_lim = q4_min(64, S - k0);
                if (tid < C) {
                    sm_scB[tid] = kp.scK[(size_t) slb * C + tid];
                }
                q4_sync(it);
                {
                    const int j   = tid >> 3;
                    const int seg = tid & 7;
                    const int s0  = seg * 8;
                    float     usv[8];
                    float     amax = 0.0f;
                    Q4_UNROLL
                    for (int m = 0; m < 8; ++m) {
                        const int   s = s0 + m;
                        const float v = (s < Cc && j < JB_act) ? (sm_dC[s] * sm_scB[s]) * smU[s * U_STR + j] : 0.0f;
                        usv[m]        = v;
                        amax          = fmaxf(amax, fabsf(v));
                    }
                    amax = fmaxf(amax, q4_shfl_xor(it, amax, 1));
                    amax = fmaxf(amax, q4_shfl_xor(it, amax, 2));
                    amax = fmaxf(amax, q4_shfl_xor(it, amax, 4));
                    const int   e      = q4k_gdn_expo(amax);
                    const float sc_inv = q4k_gdn_pow2(-e);
                    if (seg == 0) {
                        sm_scA[j] = q4k_gdn_pow2(e);
                    }
                    uint32_t * oh = reinterpret_cast<uint32_t *>(smUt + (size_t) j * Q4_GDN_TC_KSTR + s0);
                    Q4_UNROLL
                    for (int m = 0; m < 4; ++m) {
                        oh[m] = q4k_gdn_v70_pack_h2(usv[2 * m] * sc_inv, usv[2 * m + 1] * sc_inv);
                    }
                }
                q4k_gdn_load_f16_slab_trans<NT>(tid, kp.K16 + k0, S, smK, j_lim);
                q4_sync(it);

                float d_hi[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                for (int ks = 0; ks < Cc; ks += 16) {
                    q4k_gdn_v70_mma16(d_hi, smUt, Q4_GDN_TC_KSTR, y0m, ks, smK, Q4_GDN_TC_KSTR, x0i, ks, lane);
                }
                q4_sync(it);

                float *     smDm = reinterpret_cast<float *>(smK);
                const float sa0 = sm_scA[rm0], sa2 = sm_scA[rm2];
                smDm[rm0 * 65 + cm0]     = d_hi[0] * sa0;
                smDm[rm0 * 65 + cm0 + 1] = d_hi[1] * sa0;
                smDm[rm2 * 65 + cm0]     = d_hi[2] * sa2;
                smDm[rm2 * 65 + cm0 + 1] = d_hi[3] * sa2;
                smDm[rm0 * 65 + cm0 + 4] = d_hi[4] * sa0;
                smDm[rm0 * 65 + cm0 + 5] = d_hi[5] * sa0;
                smDm[rm2 * 65 + cm0 + 4] = d_hi[6] * sa2;
                smDm[rm2 * 65 + cm0 + 5] = d_hi[7] * sa2;
                q4_sync(it);

                if (((tid >> 2) & 1) == slb) {
                    const int c_loc_base = (tid & 3) * 16;
                    Q4_UNROLL
                    for (int e = 0; e < 16; ++e) {
                        m_reg[e] = m_reg[e] + smDm[jm * 65 + c_loc_base + e];
                    }
                }
                q4_sync(it);
            }
        }
    }

    if (jm < JB_act) {
        Q4_UNROLL
        for (int e = 0; e < 16; ++e) {
            if (ic0 + e < S) {
                M_h[(size_t) jm * S + ic0 + e] = m_reg[e];
            }
        }
    }
    }
#elif defined(Q4_MMA_AMD_WMMA)
    if constexpr (TILE_S <= 32) {
    constexpr int U_STR = TILE_S + 1;
    constexpr int NW_N  = TILE_S / 16;
    const int     T     = a.seq.step->T;
    if (T <= chunk0 * C) {
        return;
    }
    const int S      = a.S;
    const int j0     = it.bx() * TILE_S;
    const int JB_act = q4_min(TILE_S, S - j0);
    if (JB_act <= 0) {
        return;
    }
    const int h      = it.by();
    const int Hk     = a.Hk;
    const int Hv     = a.Hv;
    const int kh     = h % Hk;
    const int vd     = q4a_gdn_vd(a);
    const int tid    = it.tid();
    const int warp   = q4_warp_id(it);
    const int lane   = (int) q4_lane(it);
    const int row    = lane & 15;
    const int hi     = lane >> 4;
    const int uv_slb = j0 >> 6;

    const int jm  = tid >> 3;
    const int ic0 = (tid & 7) * 16;
    float *   M_h = q4a_gdn_ssm(a, a.seq.step->slot) + ((size_t) h * S + (size_t) j0) * S;
    float     m_reg[16];
    Q4_UNROLL
    for (int e = 0; e < 16; ++e) {
        m_reg[e] = (jm < JB_act && ic0 + e < S) ? M_h[(size_t) jm * S + ic0 + e] : 0.0f;
    }

    constexpr size_t SM_U_F = (size_t) C * (size_t) U_STR;
    constexpr size_t PERM_B = ((SM_U_F + 7u * (size_t) C) * sizeof(float) + 63u) & ~(size_t) 63u;
    float *          smU    = reinterpret_cast<float *>(lds);
    float *          sm_eG  = smU + SM_U_F;
    float *          sm_dC  = sm_eG + C;
    float *          sm_scA = sm_dC + C;
    float *          sm_scB = sm_scA + C;
    float *          sm_scQ = sm_scB + C;
    unsigned char *  scr    = lds + PERM_B;

    uint8_t *   wy_raw   = reinterpret_cast<uint8_t *>(a.wy);
    const float scale    = 1.0f / q4_sqrtf((float) S);
    const int   nch_live = q4_min(nch, (T - chunk0 * C + C - 1) / C);
    const int   w_m      = (NW_N == 2) ? (warp >> 1) : warp;
    const int   w_n      = (NW_N == 2) ? (warp & 1) : 0;
    const int   y0       = w_m * 16;
    const int   x0       = w_n * 16;

    for (int c_loc = 0; c_loc < nch_live; ++c_loc) {
        const int                   c  = chunk0 + c_loc;
        const int                   t0 = c * C;
        const int                   Cc = q4_min(C, T - t0);
        const q4k_gdn_wy_tc_kh_ptrs kp = q4k_gdn_wy_tc_get_kh(wy_raw, c_loc, kh, Hk, Hv, S);
        const q4k_gdn_wy_tc_vh_ptrs vp = q4k_gdn_wy_tc_get_vh(wy_raw, c_loc, h, Hk, Hv, S);

        if (tid < C) {
            sm_eG[tid] = tid < Cc ? vp.eG[tid] : 0.0f;
            sm_dC[tid] = tid < Cc ? vp.dC[tid] : 0.0f;
        }

        q4_wmma_f8 acc_o = q4_wmma_f8{};

        // Step 1 (merged): stage M_sub[TILE_S][S] once, load Wk16 & Q16 together, share smM fragment loads for both
        // u = Uv16*scUv - Wk16*M^T and acc_o = eG*(Q16*M^T) (halves smM LDS loads and Step 1 barriers).
        {
            uint16_t * smM  = reinterpret_cast<uint16_t *>(scr);
            uint16_t * smWk = smM + (size_t) TILE_S * Q4_GDN_TC_MSTR;
            uint16_t * smQ  = smWk + (size_t) C * Q4_GDN_TC_KSTR;
            const int  slab = (tid >> 2) & 1;
            q4k_gdn_amd_quant_row4_16(it, m_reg, tid & 3, smM + (size_t) jm * Q4_GDN_TC_MSTR + ic0,
                                      &sm_scB[slab * TILE_S + jm]);

            q4_wmma_f8 acc_u = q4_wmma_f8{};
            for (int k0 = 0; k0 < S; k0 += 64) {
                const int slb    = k0 >> 6;
                const int ks_lim = q4_min(64, S - k0);
                q4k_gdn_load_f16_slab_row<NT>(tid, vp.Wk16 + k0, S, smWk, ks_lim);
                q4k_gdn_load_f16_slab_row<NT>(tid, kp.Q16 + k0, S, smQ, ks_lim);
                if (tid < C) {
                    sm_scA[tid] = vp.scWk[(size_t) slb * C + tid];
                    sm_scQ[tid] = kp.scQ[(size_t) slb * C + tid];
                }
                q4_sync(it);

                q4_wmma_f8 d_u = q4_wmma_f8{};
                q4_wmma_f8 d_o = q4_wmma_f8{};
                Q4_UNROLL_N(1)
                for (int ks = 0; ks < ks_lim; ks += 16) {
                    const q4_wmma_frag bh   = q4p_frag_str(smM, x0 + row, Q4_GDN_TC_MSTR, k0 + ks, hi);
                    const q4_wmma_frag ah_w = q4p_frag_str(smWk, y0 + row, Q4_GDN_TC_KSTR, ks, hi);
                    const q4_wmma_frag ah_q = q4p_frag_str(smQ, y0 + row, Q4_GDN_TC_KSTR, ks, hi);
                    d_u                     = q4p_mma_fast(ah_w, bh, d_u);
                    d_o                     = q4p_mma_fast(ah_q, bh, d_o);
                }
                const float sb = sm_scB[slb * TILE_S + x0 + row];
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    const int rr = y0 + q4p_mma_row(i, hi);
                    acc_u[i]     = acc_u[i] + d_u[i] * sm_scA[rr] * sb;
                    acc_o[i]     = acc_o[i] + d_o[i] * sm_scQ[rr] * sb;
                }
                q4_sync(it);
            }

            const int cc = x0 + row;
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) {
                const int rr = y0 + q4p_mma_row(i, hi);
                if (rr < Cc && cc < JB_act) {
                    const float suv = vp.scUv[(size_t) uv_slb * C + rr];
                    smU[rr * U_STR + cc] = q4k_gdn_f16_to_f32(vp.Uv16[(size_t) rr * S + j0 + cc]) * suv - acc_u[i];
                } else {
                    smU[rr * U_STR + cc] = 0.0f;
                }
                acc_o[i] = acc_o[i] * sm_eG[rr];
            }
            q4_sync(it);
        }

        // Step 2: o = scale * (acc_o + Wq16 * smU)
        {
            uint16_t * smWq = reinterpret_cast<uint16_t *>(scr);
            uint16_t * smUt = smWq + (size_t) C * Q4_GDN_TC_KSTR;

            q4k_gdn_load_f16_slab_row<NT>(tid, vp.Wq16, C, smWq, C);
            if (tid < C) {
                sm_scA[tid] = vp.scWq[tid];
            }
            {
                const int j   = tid >> 3;
                const int seg = tid & 7;
                const int s0  = seg * 8;
                float     uv[8];
                float     amax = 0.0f;
                Q4_UNROLL
                for (int m = 0; m < 8; ++m) {
                    const float v = (s0 + m < Cc && j < JB_act) ? smU[(s0 + m) * U_STR + j] : 0.0f;
                    uv[m]         = v;
                    amax          = q4_max(amax, q4_fabsf(v));
                }
                amax = q4_max(amax, q4_shfl_xor(it, amax, 1));
                amax = q4_max(amax, q4_shfl_xor(it, amax, 2));
                amax = q4_max(amax, q4_shfl_xor(it, amax, 4));
                const int   e      = q4k_gdn_expo(amax);
                const float sc_inv = q4k_gdn_pow2(-e);
                if (seg == 0) {
                    sm_scB[j] = q4k_gdn_pow2(e);
                }
                uint32_t * oh = reinterpret_cast<uint32_t *>(smUt + (size_t) j * Q4_GDN_TC_KSTR + s0);
                Q4_UNROLL
                for (int m = 0; m < 4; ++m) {
                    oh[m] = q4p_pack_h2_amd(uv[2 * m] * sc_inv, uv[2 * m + 1] * sc_inv);
                }
            }
            q4_sync(it);

            q4_wmma_f8 d_hi = q4_wmma_f8{};
            Q4_UNROLL_N(1)
            for (int ks = 0; ks < Cc; ks += 16) {
                const q4_wmma_frag ah = q4p_frag_str(smWq, y0 + row, Q4_GDN_TC_KSTR, ks, hi);
                const q4_wmma_frag bh = q4p_frag_str(smUt, x0 + row, Q4_GDN_TC_KSTR, ks, hi);
                d_hi                  = q4p_mma_fast(ah, bh, d_hi);
            }

            const int cc = x0 + row;
            if (cc < JB_act) {
                const float sb = sm_scB[cc];
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    const int rr = y0 + q4p_mma_row(i, hi);
                    if (rr < Cc) {
                        const float v = acc_o[i] + d_hi[i] * sm_scA[rr] * sb;
                        a.o[(size_t) (t0 + rr) * (size_t) vd + (size_t) (h * S + j0 + cc)] = scale * v;
                    }
                }
            }
            q4_sync(it);
        }

        // Step 3: M_sub = eG[Cc - 1] * M_sub + ((dC * scK) * u)^T * K16
        {
            const float egl = sm_eG[Cc - 1];
            Q4_UNROLL
            for (int e = 0; e < 16; ++e) {
                m_reg[e] *= egl;
            }

            uint16_t * smUt = reinterpret_cast<uint16_t *>(scr);
            uint16_t * smK  = smUt + (size_t) TILE_S * Q4_GDN_TC_KSTR;
            float *    smDm = reinterpret_cast<float *>(smK + (size_t) C * Q4_GDN_TC_KSTR);
            const int  y0m  = (TILE_S == 32) ? ((warp >> 2) * 16) : 0;
            const int  x0i  = (warp & 3) * 16;

            for (int k0 = 0; k0 < S; k0 += 64) {
                const int slb   = k0 >> 6;
                const int j_lim = q4_min(64, S - k0);
                if (tid < C) {
                    sm_scB[tid] = kp.scK[(size_t) slb * C + tid];
                }
                q4_sync(it);
                {
                    const int j   = tid >> 3;
                    const int seg = tid & 7;
                    const int s0  = seg * 8;
                    float     usv[8];
                    float     amax = 0.0f;
                    Q4_UNROLL
                    for (int m = 0; m < 8; ++m) {
                        const int   s = s0 + m;
                        const float v = (s < Cc && j < JB_act) ? (sm_dC[s] * sm_scB[s]) * smU[s * U_STR + j] : 0.0f;
                        usv[m]        = v;
                        amax          = q4_max(amax, q4_fabsf(v));
                    }
                    amax = q4_max(amax, q4_shfl_xor(it, amax, 1));
                    amax = q4_max(amax, q4_shfl_xor(it, amax, 2));
                    amax = q4_max(amax, q4_shfl_xor(it, amax, 4));
                    const int   e      = q4k_gdn_expo(amax);
                    const float sc_inv = q4k_gdn_pow2(-e);
                    if (seg == 0) {
                        sm_scA[j] = q4k_gdn_pow2(e);
                    }
                    uint32_t * oh = reinterpret_cast<uint32_t *>(smUt + (size_t) j * Q4_GDN_TC_KSTR + s0);
                    Q4_UNROLL
                    for (int m = 0; m < 4; ++m) {
                        oh[m] = q4p_pack_h2_amd(usv[2 * m] * sc_inv, usv[2 * m + 1] * sc_inv);
                    }
                }
                q4k_gdn_load_f16_slab_trans<NT>(tid, kp.K16 + k0, S, smK, j_lim);
                q4_sync(it);

                q4_wmma_f8 d_hi = q4_wmma_f8{};
                Q4_UNROLL_N(1)
                for (int ks = 0; ks < Cc; ks += 16) {
                    const q4_wmma_frag ah = q4p_frag_str(smUt, y0m + row, Q4_GDN_TC_KSTR, ks, hi);
                    const q4_wmma_frag bh = q4p_frag_str(smK, x0i + row, Q4_GDN_TC_KSTR, ks, hi);
                    d_hi                  = q4p_mma_fast(ah, bh, d_hi);
                }

                const int cc = x0i + row;
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    const int rr       = y0m + q4p_mma_row(i, hi);
                    smDm[rr * 65 + cc] = d_hi[i] * sm_scA[rr];
                }
                q4_sync(it);

                if (((tid >> 2) & 1) == slb) {
                    const int c_loc_base = (tid & 3) * 16;
                    Q4_UNROLL
                    for (int e = 0; e < 16; ++e) {
                        m_reg[e] = m_reg[e] + smDm[jm * 65 + c_loc_base + e];
                    }
                }
                if (k0 + 64 < S || c_loc + 1 < nch_live) {
                    q4_sync(it);
                }
            }
        }
    }

    if (jm < JB_act) {
        Q4_UNROLL
        for (int e = 0; e < 16; ++e) {
            if (ic0 + e < S) {
                M_h[(size_t) jm * S + ic0 + e] = m_reg[e];
            }
        }
    }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
    (void) chunk0;
    (void) nch;
#endif
}
