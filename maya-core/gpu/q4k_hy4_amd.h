// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4k_hy4_amd.h - Clean-room AMD RDNA 3 / 3.5 / 4 wave32 HIP device kernels for Hy4.1:
//   1. Fused int8 (v_dot4_i32_iu8) gate+up+clamped-SiLU and down+accum experts (#1805)
//   2. One-pass RDNA WMMA sliding-window / MLA prefill attention + wave-parallel
//      split-KV F16/F32 decode attention (#1806)
//   3. Tiled RDNA WMMA batched per-head GEMM for absorbed MLA k_b / v_b (Q8_0, Q6_K)
//
// Every RDNA builtin is guarded under Q4_GPU_HIP && !Q4_GPU_EMU && Q4_MMA_AMD_WMMA
// (defined only on HIP device passes for __GFX11__ and __GFX12__). Non-RDNA, CUDA,
// CPU-EMU, and --repeatable execute exact fallback kernels.
#pragma once

#include "q4_gpu.h"
#include "q4a_hy4.h"
#include "q4k_amd_mma.h"
#include "q4k_gemvf.h"
#include "q4k_hy4.h"

#include <cfloat>
#include <cstdint>

// -----------------------------------------------------------------------------
// 1. Hy4.1 RDNA 3/3.5/4 int8 fused gate+up+clamped-SiLU (#1805)
// -----------------------------------------------------------------------------

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)

template <int NT, uint32_t TYPE, bool GROUPED = (TYPE == q4::T_IQ2_XXS), int MAX_NB = 128>
Q4_DEV void q4k_hy4_moe_gu_clamp_rdna_body(const q4_item & it, const q4a_hy4 a) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
    static_assert(NT == 256, "q4k_hy4_moe_gu_clamp_rdna_body: NT is 256");
    using D = q4d<TYPE>;
    using Q = q4fq<TYPE>;
    const int j = it.by();
    const int t = it.bz();
    if (j >= a.top_k || t >= a.T) return;
    const int e = a.sel_idx[(size_t) t * (size_t) a.top_k + (size_t) j];
    const uint8_t * const bg = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_g, e) : nullptr;
    const uint8_t * const bu = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_u, e) : nullptr;
    if (bg == nullptr || bu == nullptr) return;

    const int n_in  = a.w_g.n_in;
    const int n_out = a.w_g.n_out;
    const int nb    = n_in >> 5;
    const float * const x_src = a.x + (size_t) t * (size_t) n_in;

    constexpr bool kGroupedIqs = GROUPED && (TYPE == q4::T_IQ2_S || TYPE == q4::T_IQ4_XS);
    constexpr int  kLdsBlocks  = (TYPE == q4::T_IQ2_XXS) ? 256 : (kGroupedIqs ? 192 : MAX_NB);
    alignas(16) __shared__ int      q_lds[kLdsBlocks * 8];
    __shared__ float                d_lds[kLdsBlocks];
    __shared__ float                s_lds[(Q::OFF || TYPE == q4::T_Q4_0) ? MAX_NB : 1];
    __shared__ uint64_t             g256_lds[TYPE == q4::T_IQ2_XXS ? 256 : 1];
    __shared__ uint32_t             g3_lds[TYPE == q4::T_IQ3_XXS ? 256 : 1];
    if constexpr (TYPE == q4::T_IQ3_XXS) {
        g3_lds[it.tid()] = mq::grids.threeRows256[it.tid()];
    }
    if constexpr (TYPE == q4::T_IQ2_XXS) {
        __shared__ int s_dup;
        __shared__ int s_match_cnt;
        __shared__ int s_match_slots[128];
        if (a.T > 1 && a.T <= 8 && a.top_k <= 16 && nb <= 64) {
            const int n_slots = a.T * a.top_k;
            const int my_idx  = t * a.top_k + j;
            if (it.tid() == 0) {
                int dup = 0;
                int cnt = 0;
                for (int idx = 0; idx < n_slots; ++idx) {
                    if (a.sel_idx[idx] == e) {
                        if (idx < my_idx) {
                            dup = 1;
                            break;
                        }
                        s_match_slots[cnt++] = idx;
                    }
                }
                s_dup       = dup;
                s_match_cnt = cnt;
            }
            q4_sync(it);
            if (s_dup != 0) return;
            if (s_match_cnt > 1) {
                g256_lds[it.tid()] = mq::grids.twoRows256[it.tid()];
                const int  u0    = it.tid() >> 3;
                const int  l8    = it.tid() & 7;
                constexpr int USTEP = NT >> 3;
                const int  r     = it.bx() * 32 + (it.tid() >> 3);
                const int  lane  = it.tid() & 7;
                const bool on    = (r < n_out);
                const uint8_t * const rg = on ? (bg + (uint64_t) r * a.w_g.row_bytes) : bg;
                const uint8_t * const ru = on ? (bu + (uint64_t) r * a.w_u.row_bytes) : bu;
                const int total_m = s_match_cnt;
                for (int m0 = 0; m0 < total_m; m0 += 4) {
                    const int mc = (total_m - m0 < 4) ? (total_m - m0) : 4;
                    for (int m = 0; m < mc; ++m) {
                        const int tm = s_match_slots[m0 + m] / a.top_k;
                        const float * const xm_src = a.x + (size_t) tm * (size_t) n_in;
                        for (int b0 = 0; b0 < nb; b0 += USTEP) {
                            const int  u      = b0 + u0;
                            const bool active = (u < nb);
                            float    x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
                            uint32_t bad = 0u;
                            if (active) {
                                q4w34_ld4f(xm_src + (size_t) (u * 32 + l8 * 4), x0, x1, x2, x3);
                                x0 = q4_q8_finite_or_zero(x0, bad);
                                x1 = q4_q8_finite_or_zero(x1, bad);
                                x2 = q4_q8_finite_or_zero(x2, bad);
                                x3 = q4_q8_finite_or_zero(x3, bad);
                            }
                            float amax = q4_max(q4_max(q4_fabsf(x0), q4_fabsf(x1)), q4_max(q4_fabsf(x2), q4_fabsf(x3)));
                            amax = q4_max(amax, q4_shfl_xor(it, amax, 4));
                            amax = q4_max(amax, q4_shfl_xor(it, amax, 2));
                            amax = q4_max(amax, q4_shfl_xor(it, amax, 1));
                            bad |= (uint32_t) q4_shfl_xor(it, (int) bad, 4);
                            bad |= (uint32_t) q4_shfl_xor(it, (int) bad, 2);
                            bad |= (uint32_t) q4_shfl_xor(it, (int) bad, 1);
                            float d = 0.0f, inv = 0.0f;
                            q4_q8_block_scale(amax, bad, d, inv);
                            const int q0 = q4_q8_quant_val(x0, amax, d, inv);
                            const int q1 = q4_q8_quant_val(x1, amax, d, inv);
                            const int q2 = q4_q8_quant_val(x2, amax, d, inv);
                            const int q3 = q4_q8_quant_val(x3, amax, d, inv);
                            const uint32_t w = ((uint32_t) (q0 & 0xff)) |
                                               (((uint32_t) (q1 & 0xff)) << 8) |
                                               (((uint32_t) (q2 & 0xff)) << 16) |
                                               (((uint32_t) (q3 & 0xff)) << 24);
                            if (active) {
                                q_lds[(m * nb + u) * 8 + l8] = (int) w;
                                if (l8 == 0) d_lds[m * nb + u] = d;
                            }
                        }
                    }
                    q4_sync(it);
                    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (on) {
                        for (int u = lane; u < nb; u += 8) {
                            const uint64_t sb_off = (uint64_t) (u >> 3) * 66u;
                            const uint64_t g_off  = sb_off + 2u + (uint64_t) (u & 7) * 8u;
                            const float    dg     = q4_f16_to_f32(q4f_gld16_u16(rg + sb_off));
                            const uint64_t g64    = q4f_gld64_u16(rg + g_off);
                            const float    du_w   = q4_f16_to_f32(q4f_gld16_u16(ru + sb_off));
                            const uint64_t u64    = q4f_gld64_u16(ru + g_off);
                            const uint32_t idx_g  = (uint32_t) g64;
                            const uint32_t aux_g  = (uint32_t) (g64 >> 32);
                            const uint32_t idx_u  = (uint32_t) u64;
                            const uint32_t aux_u  = (uint32_t) (u64 >> 32);
                            const float    sc_g   = dg * (0.5f + (float) (aux_g >> 28)) * 0.25f;
                            const float    sc_u   = du_w * (0.5f + (float) (aux_u >> 28)) * 0.25f;
                            int wg[8], wu[8];
                            Q4_UNROLL
                            for (int l = 0; l < 4; ++l) {
                                const uint64_t gg  = g256_lds[(idx_g >> (8 * l)) & 0xffu];
                                const uint32_t s7g = (aux_g >> (7 * l)) & 127u;
                                const uint32_t sgg = s7g | (((uint32_t) __builtin_popcount(s7g) & 1u) << 7);
                                wg[2 * l]     = (int) q4f_signed4((uint32_t) gg, sgg);
                                wg[2 * l + 1] = (int) q4f_signed4((uint32_t) (gg >> 32), sgg >> 4);
                                const uint64_t gu  = g256_lds[(idx_u >> (8 * l)) & 0xffu];
                                const uint32_t s7u = (aux_u >> (7 * l)) & 127u;
                                const uint32_t sgu = s7u | (((uint32_t) __builtin_popcount(s7u) & 1u) << 7);
                                wu[2 * l]     = (int) q4f_signed4((uint32_t) gu, sgu);
                                wu[2 * l + 1] = (int) q4f_signed4((uint32_t) (gu >> 32), sgu >> 4);
                            }
                            for (int m = 0; m < mc; ++m) {
                                const float du = d_lds[m * nb + u];
                                if (du == 0.0f) continue;
                                const q4f_w4 q0 = q4f_ld16(q_lds + (m * nb + u) * 8);
                                const q4f_w4 q1 = q4f_ld16(q_lds + (m * nb + u) * 8 + 4);
                                int ig = 0, iu = 0;
                                ig = q4_dp4a(wg[0], (int) q0.v[0], ig);
                                ig = q4_dp4a(wg[1], (int) q0.v[1], ig);
                                ig = q4_dp4a(wg[2], (int) q0.v[2], ig);
                                ig = q4_dp4a(wg[3], (int) q0.v[3], ig);
                                ig = q4_dp4a(wg[4], (int) q1.v[0], ig);
                                ig = q4_dp4a(wg[5], (int) q1.v[1], ig);
                                ig = q4_dp4a(wg[6], (int) q1.v[2], ig);
                                ig = q4_dp4a(wg[7], (int) q1.v[3], ig);
                                iu = q4_dp4a(wu[0], (int) q0.v[0], iu);
                                iu = q4_dp4a(wu[1], (int) q0.v[1], iu);
                                iu = q4_dp4a(wu[2], (int) q0.v[2], iu);
                                iu = q4_dp4a(wu[3], (int) q0.v[3], iu);
                                iu = q4_dp4a(wu[4], (int) q1.v[0], iu);
                                iu = q4_dp4a(wu[5], (int) q1.v[1], iu);
                                iu = q4_dp4a(wu[6], (int) q1.v[2], iu);
                                iu = q4_dp4a(wu[7], (int) q1.v[3], iu);
                                ag[m] = q4_fma(du * sc_g, (float) ig, ag[m]);
                                au[m] = q4_fma(du * sc_u, (float) iu, au[m]);
                            }
                        }
                    }
                    for (int m = 0; m < mc; ++m) {
                        float agm = ag[m];
                        float aum = au[m];
                        agm += q4_shfl_xor(it, agm, 4);
                        agm += q4_shfl_xor(it, agm, 2);
                        agm += q4_shfl_xor(it, agm, 1);
                        aum += q4_shfl_xor(it, aum, 4);
                        aum += q4_shfl_xor(it, aum, 2);
                        aum += q4_shfl_xor(it, aum, 1);
                        if (on && lane == 0) {
                            float gv = agm * a.w_g.scale;
                            float uv = aum * a.w_u.scale;
                            if (a.clamp_limit > 0.0f) {
                                if (gv > a.clamp_limit) gv = a.clamp_limit;
                                if (uv > a.clamp_limit) uv = a.clamp_limit;
                                if (uv < -a.clamp_limit) uv = -a.clamp_limit;
                            }
                            a.out[(size_t) s_match_slots[m0 + m] * (size_t) n_out + (size_t) r] = q4x_silu(gv) * uv;
                        }
                    }
                    q4_sync(it);
                }
                return;
            }
        }
        g256_lds[it.tid()] = mq::grids.twoRows256[it.tid()];
    } else if constexpr (kGroupedIqs) {
        __shared__ int s_dup;
        __shared__ int s_match_cnt;
        __shared__ int s_match_slots[256];
        if (a.T > 1 && a.T <= 16 && a.top_k <= 16 && nb <= 64) {
            const int n_slots = a.T * a.top_k;
            const int my_idx  = t * a.top_k + j;
            if (it.tid() == 0) {
                int dup = 0;
                int cnt = 0;
                for (int idx = 0; idx < n_slots; ++idx) {
                    if (a.sel_idx[idx] == e) {
                        if (idx < my_idx) {
                            dup = 1;
                            break;
                        }
                        s_match_slots[cnt++] = idx;
                    }
                }
                s_dup       = dup;
                s_match_cnt = cnt;
            }
            q4_sync(it);
            if (s_dup != 0) return;
            if (s_match_cnt > 1) {
                const int     u0    = it.tid() >> 3;
                const int     l8    = it.tid() & 7;
                constexpr int USTEP = NT >> 3;
                const int     r     = it.bx() * 32 + (it.tid() >> 3);
                const int     lane  = it.tid() & 7;
                const bool    on    = (r < n_out);
                const uint8_t * const rg = on ? (bg + (uint64_t) r * a.w_g.row_bytes) : bg;
                const uint8_t * const ru = on ? (bu + (uint64_t) r * a.w_u.row_bytes) : bu;
                const int total_m = s_match_cnt;
                const int batch_m = (nb <= 48) ? 4 : 3;
                for (int m0 = 0; m0 < total_m; m0 += batch_m) {
                    const int mc = (total_m - m0 < batch_m) ? (total_m - m0) : batch_m;
                    for (int m = 0; m < mc; ++m) {
                        const int tm = s_match_slots[m0 + m] / a.top_k;
                        const float * const xm_src = a.x + (size_t) tm * (size_t) n_in;
                        for (int b0 = 0; b0 < nb; b0 += USTEP) {
                            const int  u      = b0 + u0;
                            const bool active = (u < nb);
                            float    x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
                            uint32_t bad = 0u;
                            if (active) {
                                q4w34_ld4f(xm_src + (size_t) (u * 32 + l8 * 4), x0, x1, x2, x3);
                                x0 = q4_q8_finite_or_zero(x0, bad);
                                x1 = q4_q8_finite_or_zero(x1, bad);
                                x2 = q4_q8_finite_or_zero(x2, bad);
                                x3 = q4_q8_finite_or_zero(x3, bad);
                            }
                            float amax = q4_max(q4_max(q4_fabsf(x0), q4_fabsf(x1)), q4_max(q4_fabsf(x2), q4_fabsf(x3)));
                            amax = q4_max(amax, q4_shfl_xor(it, amax, 4));
                            amax = q4_max(amax, q4_shfl_xor(it, amax, 2));
                            amax = q4_max(amax, q4_shfl_xor(it, amax, 1));
                            bad |= (uint32_t) q4_shfl_xor(it, (int) bad, 4);
                            bad |= (uint32_t) q4_shfl_xor(it, (int) bad, 2);
                            bad |= (uint32_t) q4_shfl_xor(it, (int) bad, 1);
                            float d = 0.0f, inv = 0.0f;
                            q4_q8_block_scale(amax, bad, d, inv);
                            const int q0 = q4_q8_quant_val(x0, amax, d, inv);
                            const int q1 = q4_q8_quant_val(x1, amax, d, inv);
                            const int q2 = q4_q8_quant_val(x2, amax, d, inv);
                            const int q3 = q4_q8_quant_val(x3, amax, d, inv);
                            const uint32_t w = ((uint32_t) (q0 & 0xff)) |
                                               (((uint32_t) (q1 & 0xff)) << 8) |
                                               (((uint32_t) (q2 & 0xff)) << 16) |
                                               (((uint32_t) (q3 & 0xff)) << 24);
                            if (active) {
                                q_lds[(m * nb + u) * 8 + l8] = (int) w;
                                if (l8 == 0) d_lds[m * nb + u] = d;
                            }
                        }
                    }
                    q4_sync(it);
                    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    if (on) {
                        for (int u = lane; u < nb; u += 8) {
                            const int      e0   = u << 5;
                            const uint64_t boff = (uint64_t) (e0 / D::QK) * (uint64_t) D::BYTES;
                            const int      i0   = e0 % D::QK;
                            int            c[8];
                            float          sc[Q::NS];
                            float          off = 0.0f;
                            Q::run(rg + boff, i0, c, sc, off);
                            Q4_UNROLL
                            for (int m = 0; m < 4; ++m) {
                                if (m < mc) {
                                    const float du = d_lds[m * nb + u];
                                    if (du == 0.0f) continue;
                                    const q4f_w4 q0 = q4f_ld16(q_lds + (m * nb + u) * 8);
                                    const q4f_w4 q1 = q4f_ld16(q_lds + (m * nb + u) * 8 + 4);
                                    const int qv[8] = {(int) q0.v[0], (int) q0.v[1], (int) q0.v[2], (int) q0.v[3],
                                                       (int) q1.v[0], (int) q1.v[1], (int) q1.v[2], (int) q1.v[3]};
                                    ag[m] = q4_fma(du, q4f_unit_dot<Q, 1>(c, sc, off, qv, 0.0f), ag[m]);
                                }
                            }
                            off = 0.0f;
                            Q::run(ru + boff, i0, c, sc, off);
                            Q4_UNROLL
                            for (int m = 0; m < 4; ++m) {
                                if (m < mc) {
                                    const float du = d_lds[m * nb + u];
                                    if (du == 0.0f) continue;
                                    const q4f_w4 q0 = q4f_ld16(q_lds + (m * nb + u) * 8);
                                    const q4f_w4 q1 = q4f_ld16(q_lds + (m * nb + u) * 8 + 4);
                                    const int qv[8] = {(int) q0.v[0], (int) q0.v[1], (int) q0.v[2], (int) q0.v[3],
                                                       (int) q1.v[0], (int) q1.v[1], (int) q1.v[2], (int) q1.v[3]};
                                    au[m] = q4_fma(du, q4f_unit_dot<Q, 1>(c, sc, off, qv, 0.0f), au[m]);
                                }
                            }
                        }
                    }
                    Q4_UNROLL
                    for (int m = 0; m < 4; ++m) {
                        if (m < mc) {
                            float agm = ag[m];
                            float aum = au[m];
                            agm += q4_shfl_xor(it, agm, 4);
                            agm += q4_shfl_xor(it, agm, 2);
                            agm += q4_shfl_xor(it, agm, 1);
                            aum += q4_shfl_xor(it, aum, 4);
                            aum += q4_shfl_xor(it, aum, 2);
                            aum += q4_shfl_xor(it, aum, 1);
                            if (on && lane == 0) {
                                float gv = agm * a.w_g.scale;
                                float uv = aum * a.w_u.scale;
                                if (a.clamp_limit > 0.0f) {
                                    if (gv > a.clamp_limit) gv = a.clamp_limit;
                                    if (uv > a.clamp_limit) uv = a.clamp_limit;
                                    if (uv < -a.clamp_limit) uv = -a.clamp_limit;
                                }
                                a.out[(size_t) s_match_slots[m0 + m] * (size_t) n_out + (size_t) r] = q4x_silu(gv) * uv;
                            }
                        }
                    }
                    q4_sync(it);
                }
                return;
            }
        }
    }

    // Cooperative 8-lanes-per-block P=1 int8 activation quantizer (wave32 shuffles, 128-bit loads).
    const int u0 = it.tid() >> 3;
    const int l8 = it.tid() & 7;
    constexpr int USTEP = NT >> 3;
    for (int b0 = 0; b0 < nb; b0 += USTEP) {
        const int  u      = b0 + u0;
        const bool active = (u < nb);
        float    x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        uint32_t bad = 0u;
        if (active) {
            q4w34_ld4f(x_src + (size_t) (u * 32 + l8 * 4), x0, x1, x2, x3);
            x0 = q4_q8_finite_or_zero(x0, bad);
            x1 = q4_q8_finite_or_zero(x1, bad);
            x2 = q4_q8_finite_or_zero(x2, bad);
            x3 = q4_q8_finite_or_zero(x3, bad);
        }
        float amax = q4_max(q4_max(q4_fabsf(x0), q4_fabsf(x1)), q4_max(q4_fabsf(x2), q4_fabsf(x3)));
        amax = q4_max(amax, q4_shfl_xor(it, amax, 4));
        amax = q4_max(amax, q4_shfl_xor(it, amax, 2));
        amax = q4_max(amax, q4_shfl_xor(it, amax, 1));
        bad |= (uint32_t) q4_shfl_xor(it, (int) bad, 4);
        bad |= (uint32_t) q4_shfl_xor(it, (int) bad, 2);
        bad |= (uint32_t) q4_shfl_xor(it, (int) bad, 1);
        float d = 0.0f, inv = 0.0f;
        q4_q8_block_scale(amax, bad, d, inv);
        const int q0 = q4_q8_quant_val(x0, amax, d, inv);
        const int q1 = q4_q8_quant_val(x1, amax, d, inv);
        const int q2 = q4_q8_quant_val(x2, amax, d, inv);
        const int q3 = q4_q8_quant_val(x3, amax, d, inv);
        const uint32_t w = ((uint32_t) (q0 & 0xff)) |
                           (((uint32_t) (q1 & 0xff)) << 8) |
                           (((uint32_t) (q2 & 0xff)) << 16) |
                           (((uint32_t) (q3 & 0xff)) << 24);
        if constexpr (Q::OFF || TYPE == q4::T_Q4_0) {
            int sum_q = q0 + q1 + q2 + q3;
            sum_q += q4_shfl_xor(it, sum_q, 4);
            sum_q += q4_shfl_xor(it, sum_q, 2);
            sum_q += q4_shfl_xor(it, sum_q, 1);
            if (active && l8 == 0) {
                s_lds[u] = (TYPE == q4::T_Q4_0) ? (-8.0f * (float) sum_q * d) : (float) sum_q;
            }
        }
        if (active) {
            q_lds[8 * u + l8] = (int) w;
            if (l8 == 0) {
                d_lds[u] = d;
            }
        }
    }
    q4_sync(it);

    // 32 output rows per workgroup (8 lanes per row), zero-spill single-row overlapped gate+up loads.
    const int  r    = it.bx() * 32 + (it.tid() >> 3);
    const int  lane = it.tid() & 7;
    const bool on   = (r < n_out);
    const uint8_t * const rg = on ? (bg + (uint64_t) r * a.w_g.row_bytes) : bg;
    const uint8_t * const ru = on ? (bu + (uint64_t) r * a.w_u.row_bytes) : bu;

    float ag = 0.0f;
    float au = 0.0f;
    if (on) {
        for (int u = lane; u < nb; u += 8) {
            const float du = d_lds[u];
            if (du == 0.0f) continue;
            const q4f_w4 q0 = q4f_ld16(q_lds + 8 * u);
            const q4f_w4 q1 = q4f_ld16(q_lds + 8 * u + 4);
            const int qv[8] = {(int) q0.v[0], (int) q0.v[1], (int) q0.v[2], (int) q0.v[3],
                               (int) q1.v[0], (int) q1.v[1], (int) q1.v[2], (int) q1.v[3]};

            if constexpr (TYPE == q4::T_Q4_0) {
                const float su = s_lds[u];
                uint16_t dhg, dhu;
                uint32_t wg[4], wu[4];
                const uint8_t * const bg_blk = rg + (uint64_t) u * 18u;
                const uint8_t * const bu_blk = ru + (uint64_t) u * 18u;
                __builtin_memcpy(&dhg, bg_blk, 2);
                __builtin_memcpy(wg, bg_blk + 2, 16);
                __builtin_memcpy(&dhu, bu_blk, 2);
                __builtin_memcpy(wu, bu_blk + 2, 16);
                int ig = 0, iu = 0;
                Q4_UNROLL
                for (int k = 0; k < 4; ++k) {
                    ig = q4_dp4a((int) (wg[k] & 0x0f0f0f0fu), qv[k], ig);
                    ig = q4_dp4a((int) ((wg[k] >> 4) & 0x0f0f0f0fu), qv[k + 4], ig);
                    iu = q4_dp4a((int) (wu[k] & 0x0f0f0f0fu), qv[k], iu);
                    iu = q4_dp4a((int) ((wu[k] >> 4) & 0x0f0f0f0fu), qv[k + 4], iu);
                }
                ag = q4_fma(q4_f16_to_f32(dhg), q4_fma((float) ig, du, su), ag);
                au = q4_fma(q4_f16_to_f32(dhu), q4_fma((float) iu, du, su), au);
            } else if constexpr (TYPE == q4::T_Q8_0) {
                uint16_t dhg, dhu;
                int wg[8], wu[8];
                const uint8_t * const bg_blk = rg + (uint64_t) u * 34u;
                const uint8_t * const bu_blk = ru + (uint64_t) u * 34u;
                __builtin_memcpy(&dhg, bg_blk, 2);
                __builtin_memcpy(wg, bg_blk + 2, 32);
                __builtin_memcpy(&dhu, bu_blk, 2);
                __builtin_memcpy(wu, bu_blk + 2, 32);
                int ig = 0, iu = 0;
                Q4_UNROLL
                for (int k = 0; k < 8; ++k) {
                    ig = q4_dp4a(wg[k], qv[k], ig);
                    iu = q4_dp4a(wu[k], qv[k], iu);
                }
                ag = q4_fma(q4_f16_to_f32(dhg) * du, (float) ig, ag);
                au = q4_fma(q4_f16_to_f32(dhu) * du, (float) iu, au);
            } else if constexpr (TYPE == q4::T_IQ2_XXS) {
                const uint64_t sb_off = (uint64_t) (u >> 3) * 66u;
                const uint64_t g_off  = sb_off + 2u + (uint64_t) (u & 7) * 8u;
                // Overlap gate + up loads before decoding (0 extra VGPR spill, 2x MLP)
                const float    dg    = q4_f16_to_f32(q4f_gld16_u16(rg + sb_off));
                const uint64_t g64   = q4f_gld64_u16(rg + g_off);
                const uint32_t idx_g = (uint32_t) g64;
                const uint32_t aux_g = (uint32_t) (g64 >> 32);
                const float    du_w  = q4_f16_to_f32(q4f_gld16_u16(ru + sb_off));
                const uint64_t u64   = q4f_gld64_u16(ru + g_off);
                const uint32_t idx_u = (uint32_t) u64;
                const uint32_t aux_u = (uint32_t) (u64 >> 32);
                const float    sc_g  = dg * (0.5f + (float) (aux_g >> 28)) * 0.25f;
                const float    sc_u  = du_w * (0.5f + (float) (aux_u >> 28)) * 0.25f;
                int ig = 0, iu = 0;
                Q4_UNROLL
                for (int l = 0; l < 4; ++l) {
                    const uint64_t gg  = g256_lds[(idx_g >> (8 * l)) & 0xffu];
                    const uint32_t s7g = (aux_g >> (7 * l)) & 127u;
                    const uint32_t sgg = s7g | (((uint32_t) __builtin_popcount(s7g) & 1u) << 7);
                    ig = q4_dp4a((int) q4f_signed4((uint32_t) gg, sgg), qv[2 * l], ig);
                    ig = q4_dp4a((int) q4f_signed4((uint32_t) (gg >> 32), sgg >> 4), qv[2 * l + 1], ig);
                    const uint64_t gu  = g256_lds[(idx_u >> (8 * l)) & 0xffu];
                    const uint32_t s7u = (aux_u >> (7 * l)) & 127u;
                    const uint32_t sgu = s7u | (((uint32_t) __builtin_popcount(s7u) & 1u) << 7);
                    iu = q4_dp4a((int) q4f_signed4((uint32_t) gu, sgu), qv[2 * l], iu);
                    iu = q4_dp4a((int) q4f_signed4((uint32_t) (gu >> 32), sgu >> 4), qv[2 * l + 1], iu);
                }
                ag = q4_fma(du * sc_g, (float) ig, ag);
                au = q4_fma(du * sc_u, (float) iu, au);
            } else if constexpr (TYPE == q4::T_IQ3_XXS) {
                const uint64_t sb_off = (uint64_t) (u >> 3) * 98u;
                const int      ib     = u & 7;
                const float    dg     = q4_f16_to_f32(q4f_gld16_u16(rg + sb_off));
                const uint64_t qg64   = q4f_gld64_u16(rg + sb_off + 2u + 8u * (uint64_t) ib);
                const uint32_t auxg   = q4f_ld32_u16_fast(rg + sb_off + 66u + 4u * (uint64_t) ib);
                const float    du_w   = q4_f16_to_f32(q4f_gld16_u16(ru + sb_off));
                const uint64_t qu64   = q4f_gld64_u16(ru + sb_off + 2u + 8u * (uint64_t) ib);
                const uint32_t auxu   = q4f_ld32_u16_fast(ru + sb_off + 66u + 4u * (uint64_t) ib);
                const float    sc_g   = dg * (0.5f + (float) (auxg >> 28)) * 0.5f;
                const float    sc_u   = du_w * (0.5f + (float) (auxu >> 28)) * 0.5f;
                const uint32_t qg0 = (uint32_t) qg64, qg1 = (uint32_t) (qg64 >> 32);
                const uint32_t qu0 = (uint32_t) qu64, qu1 = (uint32_t) (qu64 >> 32);
                int ig = 0, iu = 0;
                Q4_UNROLL
                for (int l = 0; l < 4; ++l) {
                    const uint32_t s7g = (auxg >> (7 * l)) & 127u;
                    const uint32_t sgg = s7g | (((uint32_t) __builtin_popcount(s7g) & 1u) << 7);
                    const uint32_t qgw = (l < 2) ? qg0 : qg1;
                    const int      sh  = 16 * (l & 1);
                    ig = q4_dp4a((int) q4f_signed4(g3_lds[(qgw >> sh) & 0xffu], sgg), qv[2 * l], ig);
                    ig = q4_dp4a((int) q4f_signed4(g3_lds[(qgw >> (sh + 8)) & 0xffu], sgg >> 4), qv[2 * l + 1], ig);
                    const uint32_t s7u = (auxu >> (7 * l)) & 127u;
                    const uint32_t sgu = s7u | (((uint32_t) __builtin_popcount(s7u) & 1u) << 7);
                    const uint32_t quw = (l < 2) ? qu0 : qu1;
                    iu = q4_dp4a((int) q4f_signed4(g3_lds[(quw >> sh) & 0xffu], sgu), qv[2 * l], iu);
                    iu = q4_dp4a((int) q4f_signed4(g3_lds[(quw >> (sh + 8)) & 0xffu], sgu >> 4), qv[2 * l + 1], iu);
                }
                ag = q4_fma(du * sc_g, (float) ig, ag);
                au = q4_fma(du * sc_u, (float) iu, au);
            } else {
                const float    su   = Q::OFF ? s_lds[u] : 0.0f;
                const int      e0   = u << 5;
                const uint64_t boff = (uint64_t) (e0 / D::QK) * (uint64_t) D::BYTES;
                const int      i0   = e0 % D::QK;
                int            c[8];
                float          sc[Q::NS];
                float          off = 0.0f;
                Q::run(rg + boff, i0, c, sc, off);
                ag = q4_fma(du, q4f_unit_dot<Q, 1>(c, sc, off, qv, su), ag);
                off = 0.0f;
                Q::run(ru + boff, i0, c, sc, off);
                au = q4_fma(du, q4f_unit_dot<Q, 1>(c, sc, off, qv, su), au);
            }
        }
    }

    ag += q4_shfl_xor(it, ag, 4);
    ag += q4_shfl_xor(it, ag, 2);
    ag += q4_shfl_xor(it, ag, 1);
    au += q4_shfl_xor(it, au, 4);
    au += q4_shfl_xor(it, au, 2);
    au += q4_shfl_xor(it, au, 1);
    float gv = ag * a.w_g.scale;
    float uv = au * a.w_u.scale;
    if (on && lane == 0) {
        if (a.clamp_limit > 0.0f) {
            if (gv > a.clamp_limit) gv = a.clamp_limit;
            if (uv > a.clamp_limit) uv = a.clamp_limit;
            if (uv < -a.clamp_limit) uv = -a.clamp_limit;
        }
        a.out[((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r] = q4x_silu(gv) * uv;
    }
#else
    (void) it;
    (void) a;
#endif
}

// Dedicated low-LDS (4.3 KiB -> 4 WGs/CU vs 2) bit-exact T==1 IQ2_XXS gate+up+SiLU*up kernel for Hy4.1.
// Uses identical P=1 int8 quantization, dp4a, and FMA accumulation order to q4k_hy4_moe_gu_clamp_rdna_body.
template <int NT = 256>
Q4_DEV void q4k_hy4_moe_gu_t1_iq2xxs_rdna_body(const q4_item & it, const q4a_hy4 a) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
    static_assert(NT == 256, "q4k_hy4_moe_gu_t1_iq2xxs_rdna_body: NT is 256");
    const int j = it.by();
    if (j >= a.top_k) return;
    const int e = a.sel_idx[j];
    const uint8_t * const bg = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_g, e) : nullptr;
    const uint8_t * const bu = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_u, e) : nullptr;
    if (bg == nullptr || bu == nullptr) return;

    const int n_in  = a.w_g.n_in;
    const int n_out = a.w_g.n_out;
    const int nb    = n_in >> 5;
    const float * const x_src = a.x;

    alignas(16) __shared__ int      q_lds[64 * 8];
    __shared__ float                d_lds[64];
    __shared__ uint64_t             g256_lds[256];

    g256_lds[it.tid()] = mq::grids.twoRows256[it.tid()];
    const int u0 = it.tid() >> 3;
    const int l8 = it.tid() & 7;
    constexpr int USTEP = NT >> 3;
    for (int b0 = 0; b0 < nb; b0 += USTEP) {
        const int  u      = b0 + u0;
        const bool active = (u < nb);
        float    x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        uint32_t bad = 0u;
        if (active) {
            q4w34_ld4f(x_src + (size_t) (u * 32 + l8 * 4), x0, x1, x2, x3);
            x0 = q4_q8_finite_or_zero(x0, bad);
            x1 = q4_q8_finite_or_zero(x1, bad);
            x2 = q4_q8_finite_or_zero(x2, bad);
            x3 = q4_q8_finite_or_zero(x3, bad);
        }
        float amax = q4_max(q4_max(q4_fabsf(x0), q4_fabsf(x1)), q4_max(q4_fabsf(x2), q4_fabsf(x3)));
        amax = q4_max(amax, q4_shfl_xor(it, amax, 4));
        amax = q4_max(amax, q4_shfl_xor(it, amax, 2));
        amax = q4_max(amax, q4_shfl_xor(it, amax, 1));
        bad |= (uint32_t) q4_shfl_xor(it, (int) bad, 4);
        bad |= (uint32_t) q4_shfl_xor(it, (int) bad, 2);
        bad |= (uint32_t) q4_shfl_xor(it, (int) bad, 1);
        float d = 0.0f, inv = 0.0f;
        q4_q8_block_scale(amax, bad, d, inv);
        const int q0 = q4_q8_quant_val(x0, amax, d, inv);
        const int q1 = q4_q8_quant_val(x1, amax, d, inv);
        const int q2 = q4_q8_quant_val(x2, amax, d, inv);
        const int q3 = q4_q8_quant_val(x3, amax, d, inv);
        const uint32_t w = ((uint32_t) (q0 & 0xff)) |
                           (((uint32_t) (q1 & 0xff)) << 8) |
                           (((uint32_t) (q2 & 0xff)) << 16) |
                           (((uint32_t) (q3 & 0xff)) << 24);
        if (active) {
            q_lds[8 * u + l8] = (int) w;
            if (l8 == 0) d_lds[u] = d;
        }
    }
    q4_sync(it);

    // 64 output rows per workgroup (2 rows per 8-lane group): halves redundant a.x quantization,
    // g256_lds fills, and q_lds reads while doubling memory-level parallelism (4x 64-bit loads in flight).
    const int  r0    = it.bx() * 64 + (it.tid() >> 3) * 2;
    const int  r1    = r0 + 1;
    const int  lane  = it.tid() & 7;
    const bool on0   = (r0 < n_out);
    const bool on1   = (r1 < n_out);
    const uint8_t * const rg0 = on0 ? (bg + (uint64_t) r0 * a.w_g.row_bytes) : bg;
    const uint8_t * const ru0 = on0 ? (bu + (uint64_t) r0 * a.w_u.row_bytes) : bu;
    const uint8_t * const rg1 = on1 ? (rg0 + a.w_g.row_bytes) : rg0;
    const uint8_t * const ru1 = on1 ? (ru0 + a.w_u.row_bytes) : ru0;

    float ag0 = 0.0f, au0 = 0.0f;
    float ag1 = 0.0f, au1 = 0.0f;
    if (on0) {
        for (int u = lane; u < nb; u += 8) {
            const float du = d_lds[u];
            if (du == 0.0f) continue;
            const uint64_t sb_off = (uint64_t) (u >> 3) * 66u;
            const uint64_t g_off  = sb_off + 2u + (uint64_t) (u & 7) * 8u;
            // Issue all 4x 64-bit weight loads + 4x f16 scales before LDS/dp4a (4x MLP, zero spills).
            const uint64_t g64_0 = q4f_gld64_u16(rg0 + g_off);
            const uint64_t u64_0 = q4f_gld64_u16(ru0 + g_off);
            const float    dg_0  = q4_f16_to_f32(q4f_gld16_u16(rg0 + sb_off));
            const float    du_0  = q4_f16_to_f32(q4f_gld16_u16(ru0 + sb_off));
            const uint64_t g64_1 = q4f_gld64_u16(rg1 + g_off);
            const uint64_t u64_1 = q4f_gld64_u16(ru1 + g_off);
            const float    dg_1  = q4_f16_to_f32(q4f_gld16_u16(rg1 + sb_off));
            const float    du_1  = q4_f16_to_f32(q4f_gld16_u16(ru1 + sb_off));

            const q4f_w4 q0 = q4f_ld16(q_lds + 8 * u);
            const q4f_w4 q1 = q4f_ld16(q_lds + 8 * u + 4);
            const int qv[8] = {(int) q0.v[0], (int) q0.v[1], (int) q0.v[2], (int) q0.v[3],
                               (int) q1.v[0], (int) q1.v[1], (int) q1.v[2], (int) q1.v[3]};
            auto dot_pair = [&](uint64_t g64, uint64_t u64, float dg, float duw, float & ag_r, float & au_r) {
                const uint32_t idx_g = (uint32_t) g64;
                const uint32_t aux_g = (uint32_t) (g64 >> 32);
                const uint32_t idx_u = (uint32_t) u64;
                const uint32_t aux_u = (uint32_t) (u64 >> 32);
                const float    sc_g  = dg * (0.5f + (float) (aux_g >> 28)) * 0.25f;
                const float    sc_u  = duw * (0.5f + (float) (aux_u >> 28)) * 0.25f;
                int ig = 0, iu = 0;
                Q4_UNROLL
                for (int l = 0; l < 4; ++l) {
                    const uint64_t gg  = g256_lds[(idx_g >> (8 * l)) & 0xffu];
                    const uint32_t s7g = (aux_g >> (7 * l)) & 127u;
                    const uint32_t sgg = s7g | (((uint32_t) __builtin_popcount(s7g) & 1u) << 7);
                    ig = q4_dp4a((int) q4f_signed4((uint32_t) gg, sgg), qv[2 * l], ig);
                    ig = q4_dp4a((int) q4f_signed4((uint32_t) (gg >> 32), sgg >> 4), qv[2 * l + 1], ig);
                    const uint64_t gu  = g256_lds[(idx_u >> (8 * l)) & 0xffu];
                    const uint32_t s7u = (aux_u >> (7 * l)) & 127u;
                    const uint32_t sgu = s7u | (((uint32_t) __builtin_popcount(s7u) & 1u) << 7);
                    iu = q4_dp4a((int) q4f_signed4((uint32_t) gu, sgu), qv[2 * l], iu);
                    iu = q4_dp4a((int) q4f_signed4((uint32_t) (gu >> 32), sgu >> 4), qv[2 * l + 1], iu);
                }
                ag_r = q4_fma(du * sc_g, (float) ig, ag_r);
                au_r = q4_fma(du * sc_u, (float) iu, au_r);
            };
            dot_pair(g64_0, u64_0, dg_0, du_0, ag0, au0);
            dot_pair(g64_1, u64_1, dg_1, du_1, ag1, au1);
        }
    }

    auto emit_row = [&](int r, bool on, float ag, float au) {
        ag += q4_shfl_xor(it, ag, 4);
        ag += q4_shfl_xor(it, ag, 2);
        ag += q4_shfl_xor(it, ag, 1);
        au += q4_shfl_xor(it, au, 4);
        au += q4_shfl_xor(it, au, 2);
        au += q4_shfl_xor(it, au, 1);
        float gv = ag * a.w_g.scale;
        float uv = au * a.w_u.scale;
        if (on && lane == 0) {
            if (a.clamp_limit > 0.0f) {
                if (gv > a.clamp_limit) gv = a.clamp_limit;
                if (uv > a.clamp_limit) uv = a.clamp_limit;
                if (uv < -a.clamp_limit) uv = -a.clamp_limit;
            }
            a.out[(size_t) j * (size_t) n_out + (size_t) r] = q4x_silu(gv) * uv;
        }
    };
    emit_row(r0, on0, ag0, au0);
    emit_row(r1, on1, ag1, au1);
#else
    (void) it;
    (void) a;
#endif
}

// Fused int8 down + weighted expert combine across top_k experts per token (wave32 = 1 row/wave,
// 8 rows/block, zero inter-wave LDS reduction, single output write per row).
struct q4a_hy4_down_rdna {
    q4_wdesc        w_d{};
    const float *   act      = nullptr;  // [T, top_k, n_in]
    const int32_t * sel_idx  = nullptr;  // [T, top_k]
    const float *   wts      = nullptr;  // [T, top_k]
    float *         out      = nullptr;  // [T, n_out]
    int32_t         T        = 0;
    int32_t         top_k    = 0;
    int32_t         n_expert = 0;
};

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_hy4_moe_down_i8_rdna_body(const q4_item & it, const q4a_hy4_down_rdna a) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
    static_assert(NT == 256, "q4k_hy4_moe_down_i8_rdna_body: NT is 256");
    using D = q4d<TYPE>;
    using Q = q4fq<TYPE>;
    const int t = it.by();
    if (t >= a.T || a.top_k <= 0) return;
    const int n_in  = a.w_d.n_in;
    const int n_out = a.w_d.n_out;
    const int nb    = n_in >> 5;
    const int wv    = it.tid() >> 5;  // 0..7 waves -> 8 rows per block
    const int lane  = it.tid() & 31;  // 32 lanes per row
    const int r     = it.bx() * 8 + wv;
    const bool on   = (r < n_out);

    alignas(16) __shared__ int q_lds[128 * 8];
    __shared__ float d_lds[128];
    __shared__ float s_lds[128];

    const int u0 = it.tid() >> 3;
    const int l8 = it.tid() & 7;
    constexpr int USTEP = NT >> 3;

    float total = 0.0f;
    for (int k = 0; k < a.top_k; ++k) {
        const size_t slot = (size_t) t * (size_t) a.top_k + (size_t) k;
        const int    e    = a.sel_idx[slot];
        const uint8_t * const base = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_d, e) : nullptr;
        if (base == nullptr) continue;

        const float * const xk = a.act + slot * (size_t) n_in;
        for (int b0 = 0; b0 < nb; b0 += USTEP) {
            const int  u      = b0 + u0;
            const bool active = (u < nb);
            float    x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
            uint32_t bad = 0u;
            if (active) {
                q4w34_ld4f(xk + (size_t) (u * 32 + l8 * 4), x0, x1, x2, x3);
                x0 = q4_q8_finite_or_zero(x0, bad);
                x1 = q4_q8_finite_or_zero(x1, bad);
                x2 = q4_q8_finite_or_zero(x2, bad);
                x3 = q4_q8_finite_or_zero(x3, bad);
            }
            float amax = q4_max(q4_max(q4_fabsf(x0), q4_fabsf(x1)), q4_max(q4_fabsf(x2), q4_fabsf(x3)));
            amax = q4_max(amax, q4_shfl_xor(it, amax, 4));
            amax = q4_max(amax, q4_shfl_xor(it, amax, 2));
            amax = q4_max(amax, q4_shfl_xor(it, amax, 1));
            bad |= (uint32_t) q4_shfl_xor(it, (int) bad, 4);
            bad |= (uint32_t) q4_shfl_xor(it, (int) bad, 2);
            bad |= (uint32_t) q4_shfl_xor(it, (int) bad, 1);
            float d = 0.0f, inv = 0.0f;
            q4_q8_block_scale(amax, bad, d, inv);
            const int q0 = q4_q8_quant_val(x0, amax, d, inv);
            const int q1 = q4_q8_quant_val(x1, amax, d, inv);
            const int q2 = q4_q8_quant_val(x2, amax, d, inv);
            const int q3 = q4_q8_quant_val(x3, amax, d, inv);
            const uint32_t w = ((uint32_t) (q0 & 0xff)) |
                               (((uint32_t) (q1 & 0xff)) << 8) |
                               (((uint32_t) (q2 & 0xff)) << 16) |
                               (((uint32_t) (q3 & 0xff)) << 24);
            if constexpr (Q::OFF || TYPE == q4::T_Q4_0) {
                int sum_q = q0 + q1 + q2 + q3;
                sum_q += q4_shfl_xor(it, sum_q, 4);
                sum_q += q4_shfl_xor(it, sum_q, 2);
                sum_q += q4_shfl_xor(it, sum_q, 1);
                if (active && l8 == 0) {
                    s_lds[u] = (TYPE == q4::T_Q4_0) ? (-8.0f * (float) sum_q * d) : (float) sum_q;
                }
            }
            if (active) {
                q_lds[8 * u + l8] = (int) w;
                if (l8 == 0) d_lds[u] = d;
            }
        }
        q4_sync(it);

        if (on) {
            const uint8_t * const row = base + (uint64_t) r * a.w_d.row_bytes;
            float acc = 0.0f;
            for (int u = lane; u < nb; u += 32) {
                const float du = d_lds[u];
                if (du == 0.0f) continue;
                const int * const qu = q_lds + 8 * u;
                if constexpr (TYPE == q4::T_Q4_0) {
                    uint16_t dh;
                    uint32_t wb[4];
                    const uint8_t * const blk = row + (uint64_t) u * 18u;
                    __builtin_memcpy(&dh, blk, 2);
                    __builtin_memcpy(wb, blk + 2, 16);
                    int id = 0;
                    Q4_UNROLL
                    for (int m = 0; m < 4; ++m) {
                        id = q4_dp4a((int) (wb[m] & 0x0f0f0f0fu), qu[m], id);
                        id = q4_dp4a((int) ((wb[m] >> 4) & 0x0f0f0f0fu), qu[m + 4], id);
                    }
                    acc = q4_fma(q4_f16_to_f32(dh), q4_fma((float) id, du, s_lds[u]), acc);
                } else if constexpr (TYPE == q4::T_Q8_0) {
                    uint16_t dh;
                    int wb[8];
                    const uint8_t * const blk = row + (uint64_t) u * 34u;
                    __builtin_memcpy(&dh, blk, 2);
                    __builtin_memcpy(wb, blk + 2, 32);
                    int id = 0;
                    Q4_UNROLL
                    for (int m = 0; m < 8; ++m) id = q4_dp4a(wb[m], qu[m], id);
                    acc = q4_fma(q4_f16_to_f32(dh) * du, (float) id, acc);
                } else {
                    const float    su   = Q::OFF ? s_lds[u] : 0.0f;
                    const int      e0   = u << 5;
                    const uint64_t boff = (uint64_t) (e0 / D::QK) * (uint64_t) D::BYTES;
                    const int      i0   = e0 % D::QK;
                    int            c[8];
                    float          sc[Q::NS];
                    float          off = 0.0f;
                    Q::run(row + boff, i0, c, sc, off);
                    acc = q4_fma(du, q4f_unit_dot<Q, 1>(c, sc, off, qu, su), acc);
                }
            }
            total = q4_fma(a.wts[slot], acc, total);
        }
        if (k + 1 < a.top_k) q4_sync(it);
    }

    // Wave32 butterfly reduction across all 32 lanes of this row.
    float sum = q4_sum16(it, total);
    sum       = sum + q4_shfl_xor(it, sum, 16);
    if (on && lane == 0) {
        a.out[(size_t) t * (size_t) n_out + (size_t) r] = sum * a.w_d.scale;
    }
#else
    (void) it;
    (void) a;
#endif
}

// -----------------------------------------------------------------------------
// 2. Hy4.1 RDNA one-pass window WMMA attention (#1806) + split-KV decode
// -----------------------------------------------------------------------------

// One-pass RDNA wave32 WMMA sliding-window / MLA prefill attention (BQ=16, BKV=16, NT=256).
// Loads each 16-key KV tile from global memory ONCE into LDS, computes S = Q @ K^T via
// native RDNA WMMA (q4p_frag_str + q4p_mma_fast), performs online softmax with optional
// per-head sinks, and computes O += P @ V via RDNA WMMA directly into register-resident
// accumulators (4 column tiles = 64 dims/wave across 8 waves = full KL=512).
Q4_DEV void q4k_hy4_mla_window_wmma_rdna_body(const q4_item & it, const q4a_hy4 a) {
#if defined(Q4_MMA_AMD_WMMA)
    constexpr int BQ     = 16;
    constexpr int BKV    = 16;
    constexpr int KL_FIX = 512;
    constexpr int KV_STR = 584;  // >= 512 + 64 = 576, 8-half padded (16B aligned, bank-friendly)
    constexpr int P_STR  = 24;   // >= 16, padded

    const int h  = it.bx();
    const int t0 = it.by() * BQ;
    if (h >= a.H || t0 >= a.T || a.KL != KL_FIX || a.ROT > 64) return;

    const int tid  = it.tid();
    const int wv   = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int row  = lane & 15;  // 0..15
    const int hi   = lane >> 4;  // 0..1
    const int KR   = a.KL + a.ROT;
    const int nq   = (a.T - t0 < BQ) ? (a.T - t0) : BQ;
    const int64_t p0 = (a.d_pos != nullptr) ? (int64_t) a.d_pos[0] : (int64_t) a.pos0;

    __shared__ uint16_t sm_KV[BKV * KV_STR];
    __shared__ float    sm_part[8 * BQ * BKV];
    __shared__ uint16_t sm_P[BQ * P_STR];
    __shared__ float    sm_qsc[BQ];
    __shared__ float    sm_qinv[BQ];
    __shared__ float    sm_m[BQ];
    __shared__ float    sm_d[BQ];
    __shared__ float    sm_alpha[BQ];
    __shared__ float    sm_kv_blk_max[8];

    // Step 0: Compute per-query exact power-of-two scale (16 lanes per query row = 256 threads).
    {
        const int qi  = tid >> 4;  // 0..15
        const int l16 = tid & 15;
        float qmax = 0.0f;
        const float * const qsrc = (qi < nq) ? (a.x + ((size_t) (t0 + qi) * (size_t) a.H + (size_t) h) * (size_t) KR)
                                             : nullptr;
        if (qsrc != nullptr) {
            for (int d = l16; d < KR; d += 16) {
                qmax = q4_max(qmax, q4_fabsf(qsrc[d]));
            }
        }
        qmax = q4_max16(it, qmax);
        const float qsc = q4k_pow2(-q4k_f16_expo(qmax));
        if (l16 == 0) {
            sm_qsc[qi]   = qsc;
            sm_qinv[qi]  = 1.0f / qsc;
            const bool has_sink = (a.w != nullptr) && q4k_hy4_isfinite(a.w[h]);
            sm_m[qi]     = has_sink ? a.w[h] : -FLT_MAX;
            sm_d[qi]     = has_sink ? 1.0f : 0.0f;
            sm_alpha[qi] = 1.0f;
        }
    }
    q4_sync(it);

    // Preload each wave's 5 Q slices (80 dims out of 576) directly into registers (eliminates 18.7 KiB sm_Q -> 2 WGs/CU!).
    const int n_kslices = (KR + 15) >> 4;  // 36 for KR=576
    q4_wmma_frag q_reg[5];
    {
        const float * const qrow = (row < nq) ? (a.x + ((size_t) (t0 + row) * (size_t) a.H + (size_t) h) * (size_t) KR)
                                              : nullptr;
        const float qsc_r = sm_qsc[row];
        Q4_UNROLL
        for (int s_idx = 0; s_idx < 5; ++s_idx) {
            const int ks = wv + s_idx * 8;
            q_reg[s_idx] = q4_wmma_frag{};
            if (ks < n_kslices && qrow != nullptr) {
                const int d0 = ks << 4;
#    if Q4_MMA_AMD_WMMA == 12
                Q4_UNROLL
                for (int k = 0; k < 8; ++k) {
                    const int dk = d0 + hi * 8 + k;
                    q_reg[s_idx][k] = (dk < KR) ? __builtin_bit_cast(_Float16, q4p_f16_fast(qrow[dk] * qsc_r))
                                                : (_Float16) 0.0f;
                }
#    else
                Q4_UNROLL
                for (int k = 0; k < 16; ++k) {
                    const int dk = d0 + k;
                    q_reg[s_idx][k] = (dk < KR) ? __builtin_bit_cast(_Float16, q4p_f16_fast(qrow[dk] * qsc_r))
                                                : (_Float16) 0.0f;
                }
#    endif
            }
        }
    }

    // Determine contiguous causal/window key range [k_min, k_max] for this 16-query block (P1.10 wide arithmetic).
    const int64_t cap = (int64_t) a.kv_cap;
    if (cap <= 0 || p0 < 0 || p0 > cap || (int64_t) a.T > cap - p0) {
        return;
    }
    const int64_t p_first = p0 + (int64_t) t0;
    const int64_t p_last  = p0 + (int64_t) (t0 + nq - 1);
    int64_t       k_min64 = 0;
    if (a.mode == 0 && a.N_SWA > 0 && p_first + 1 > (int64_t) a.N_SWA) {
        k_min64 = p_first + 1 - (int64_t) a.N_SWA;
    }
    int64_t k_max64 = p_last;
    if (k_max64 >= cap) k_max64 = cap - 1;
    const int k_min = (int) k_min64;
    const int k_max = (int) k_max64;

    // Register-resident output accumulators: 8 waves x 4 column tiles (16 dims each) = 512 dims.
    q4_wmma_f8 acc_o[4];
    Q4_UNROLL
    for (int c = 0; c < 4; ++c) {
        acc_o[c] = q4_wmma_f8{};
    }

    const float scale = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) a.KM));
    const uint16_t * const kv16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.state) : nullptr;
    const uint8_t * const  kv8_base  = (a.kv_fmt == 3) ? reinterpret_cast<const uint8_t *>(a.state) : nullptr;
    const size_t           q8_stride = (a.kv_fmt == 3) ? q4hy4_q8_stride(KR) : 0u;
    const bool             q8_split  = ((KR & 3) == 0);
    constexpr float kLog2E = 1.44269504088896340736f;

    // Precompute the 8 query indices owned by this lane's accumulator registers.
    int q_rows[8];
    Q4_UNROLL
    for (int i = 0; i < 8; ++i) q_rows[i] = q4p_mma_row(i, hi);

    for (int k0 = k_min; k0 <= k_max; k0 += BKV) {
        const int nk_tile = (k_max - k0 + 1 < BKV) ? (k_max - k0 + 1) : BKV;
        float inv_kv_sc = 1.0f;

        // Step 1: Load 16 KV rows ONCE into sm_KV as F16 (F16, Q8 split-scale, or F32).
        if (a.kv_fmt == 1) {
            const int qi  = tid >> 4;
            const int l16 = tid & 15;
            uint16_t * const kdst = sm_KV + (size_t) qi * KV_STR;
            if (qi < nk_tile && (KR & 7) == 0 && (((uintptr_t) kv16_base) & 15u) == 0u) {
                const uint16_t * const ksrc = kv16_base + (size_t) (k0 + qi) * (size_t) KR;
                const q4f_w4 z4 = {{0u, 0u, 0u, 0u}};
                for (int d8 = l16 * 8; d8 < 576; d8 += 128) {
                    q4f_st16(kdst + d8, (d8 < KR) ? q4f_ld16(ksrc + d8) : z4);
                }
            } else if (qi < nk_tile) {
                const uint16_t * const ksrc = kv16_base + (size_t) (k0 + qi) * (size_t) KR;
                for (int d = l16; d < 576; d += 16) {
                    kdst[d] = (d < KR) ? ksrc[d] : (uint16_t) 0;
                }
            } else {
                const q4f_w4 z4 = {{0u, 0u, 0u, 0u}};
                for (int d8 = l16 * 8; d8 < 576; d8 += 128) {
                    q4f_st16(kdst + d8, z4);
                }
            }
        } else if (a.kv_fmt == 3) {
            if (tid < BKV) {
                float rmax = 0.0f;
                if (tid < nk_tile) {
                    const uint8_t * const krow8 = kv8_base + (size_t) (k0 + tid) * q8_stride;
                    const uint16_t sf16_l = (uint16_t) krow8[KR] | ((uint16_t) krow8[KR + 1] << 8);
                    const uint16_t sf16_r = q8_split ? ((uint16_t) krow8[KR + 2] | ((uint16_t) krow8[KR + 3] << 8))
                                                     : sf16_l;
                    const float sl = q4_fabsf(q4_f16_to_f32(q4k_hy4_sanitize_f16_bits(sf16_l)));
                    const float sr = q4_fabsf(q4_f16_to_f32(q4k_hy4_sanitize_f16_bits(sf16_r)));
                    rmax           = q4_max(sl, sr) * 127.0f;
                }
                rmax = q4_max16(it, rmax);
                if (tid == 0) sm_kv_blk_max[0] = rmax;
            }
            q4_sync(it);
            const float kv_sc = q4k_pow2(-q4k_f16_expo(sm_kv_blk_max[0]));
            inv_kv_sc         = 1.0f / kv_sc;
            const int qi      = tid >> 4;
            const int l16     = tid & 15;
            uint16_t * const kdst = sm_KV + (size_t) qi * KV_STR;
            if (qi < nk_tile) {
                const uint8_t * const krow8 = kv8_base + (size_t) (k0 + qi) * q8_stride;
                const uint16_t sf16_l = (uint16_t) krow8[KR] | ((uint16_t) krow8[KR + 1] << 8);
                const uint16_t sf16_r = q8_split ? ((uint16_t) krow8[KR + 2] | ((uint16_t) krow8[KR + 3] << 8))
                                                 : sf16_l;
                const float rsc_l = q4_f16_to_f32(q4k_hy4_sanitize_f16_bits(sf16_l)) * kv_sc;
                const float rsc_r = q4_f16_to_f32(q4k_hy4_sanitize_f16_bits(sf16_r)) * kv_sc;
                if (q8_split) {
                    for (int d4 = l16 * 4; d4 < 576; d4 += 64) {
                        if (d4 < KR) {
                            const float rsc = (d4 < KL_FIX) ? rsc_l : rsc_r;
                            uint32_t    w4  = 0u;
                            __builtin_memcpy(&w4, krow8 + d4, 4);
                            kdst[d4 + 0] = q4p_f16_fast((float) (int) (int8_t) (w4 & 0xffu) * rsc);
                            kdst[d4 + 1] = q4p_f16_fast((float) (int) (int8_t) ((w4 >> 8) & 0xffu) * rsc);
                            kdst[d4 + 2] = q4p_f16_fast((float) (int) (int8_t) ((w4 >> 16) & 0xffu) * rsc);
                            kdst[d4 + 3] = q4p_f16_fast((float) (int) (int8_t) (w4 >> 24) * rsc);
                        } else {
                            kdst[d4 + 0] = 0u;
                            kdst[d4 + 1] = 0u;
                            kdst[d4 + 2] = 0u;
                            kdst[d4 + 3] = 0u;
                        }
                    }
                } else {
                    for (int d = l16; d < 576; d += 16) {
                        kdst[d] = (d < KR) ? q4p_f16_fast((float) (int) (int8_t) krow8[d] * ((d < KL_FIX) ? rsc_l : rsc_r))
                                           : (uint16_t) 0;
                    }
                }
            } else {
                const q4f_w4 z4 = {{0u, 0u, 0u, 0u}};
                for (int d8 = l16 * 8; d8 < 576; d8 += 128) q4f_st16(kdst + d8, z4);
            }
        } else {
            // F32 KV: compute one exact power-of-two scale across the 16 keys in this tile.
            const int qi  = tid >> 4;
            const int l16 = tid & 15;
            float tmax = 0.0f;
            if (qi < nk_tile) {
                const float * const ksrc = a.state + (size_t) (k0 + qi) * (size_t) KR;
                for (int d = l16; d < KR; d += 16) {
                    tmax = q4_max(tmax, q4_fabsf(ksrc[d]));
                }
            }
            tmax = q4_warp_max(it, tmax);
            if (lane == 0) sm_kv_blk_max[wv] = tmax;
            q4_sync(it);
            float gmax = sm_kv_blk_max[0];
            Q4_UNROLL
            for (int w = 1; w < 8; ++w) gmax = q4_max(gmax, sm_kv_blk_max[w]);
            const float kv_sc = q4k_pow2(-q4k_f16_expo(gmax));
            inv_kv_sc = 1.0f / kv_sc;
            uint16_t * const kdst = sm_KV + (size_t) qi * KV_STR;
            if (qi < nk_tile) {
                const float * const ksrc = a.state + (size_t) (k0 + qi) * (size_t) KR;
                for (int d = l16; d < 576; d += 16) {
                    kdst[d] = (d < KR) ? q4p_f16_fast(ksrc[d] * kv_sc) : (uint16_t) 0;
                }
            } else {
                for (int d = l16; d < 576; d += 16) kdst[d] = 0;
            }
        }
        q4_sync(it);

        // Step 2: S[16][16] = Q[16][KR] @ K[16][KR]^T via RDNA WMMA split across 8 waves (Q from registers!).
        q4_wmma_f8 s_acc{};
        Q4_UNROLL
        for (int s_idx = 0; s_idx < 5; ++s_idx) {
            const int ks = wv + s_idx * 8;
            if (ks < n_kslices) {
                const int d0 = ks << 4;
                const q4_wmma_frag kf = q4p_frag_str(sm_KV, row, KV_STR, d0, hi);
                s_acc = q4p_mma_fast(q_reg[s_idx], kf, s_acc);
            }
        }
        float * const wp = sm_part + (size_t) wv * (BQ * BKV);
        Q4_UNROLL
        for (int i = 0; i < 8; ++i) {
            wp[q_rows[i] * BKV + row] = s_acc[i];
        }
        q4_sync(it);

        // Step 3: Reduce 8 wave partials + causal/window mask + online softmax (16 lanes/query).
        {
            const int qi      = tid >> 4;  // 0..15
            const int kj      = tid & 15;  // 0..15
            const int64_t pos = p0 + (int64_t) t0 + (int64_t) qi;
            const int64_t j   = (int64_t) k0 + (int64_t) kj;
            const int64_t lo  =
                (a.mode == 0 && a.N_SWA > 0 && pos + 1 > (int64_t) a.N_SWA) ? (pos + 1 - (int64_t) a.N_SWA) : 0;
            const bool valid = (qi < nq) && (kj < nk_tile) && (j >= lo) && (j <= pos) && (j >= 0) && (j < cap);
            float score = -FLT_MAX;
            bool  score_ok = false;
            if (valid) {
                float sum = sm_part[0 * 256 + qi * BKV + kj];
                Q4_UNROLL
                for (int w = 1; w < 8; ++w) {
                    sum += sm_part[w * 256 + qi * BKV + kj];
                }
                const float sc = sum * sm_qinv[qi] * inv_kv_sc * scale;
                if (q4k_hy4_isfinite(sc)) {
                    score    = sc;
                    score_ok = true;
                }
            }
            const bool  tile_has_valid = (q4_sum16(it, score_ok ? 1.0f : 0.0f) > 0.0f);
            const float tmax           = q4_max16(it, score_ok ? score : -FLT_MAX);
            const float m_old          = sm_m[qi];
            const float d_old          = sm_d[qi];
            float m_new = m_old;
            float alpha = 1.0f;
            q4k_hy4_online_softmax_step(d_old > 0.0f, m_old, tile_has_valid, tmax, m_new, alpha);
            const float p_val = (tile_has_valid && score_ok) ? exp2f((score - m_new) * kLog2E) : 0.0f;
            const float p_sum = q4_sum16(it, p_val);
            // Scale P by 1024 in F16 to preserve small probabilities without subnormal underflow.
            sm_P[qi * P_STR + kj] = q4p_f16_fast(p_val * 1024.0f);
            if (kj == 0) {
                sm_m[qi]     = m_new;
                sm_d[qi]     = d_old * alpha + p_sum;
                sm_alpha[qi] = alpha;
            }
        }
        q4_sync(it);

        // Step 4: O[16][512] = alpha * O + P[16][16] @ V[16][512] via RDNA WMMA.
        // Wave wv owns columns [wv*64 .. wv*64 + 63] in 4 column tiles of 16 dims.
        const q4_wmma_frag pf = q4p_frag_str(sm_P, row, P_STR, 0, hi);
        float alpha_r[8];
        Q4_UNROLL
        for (int i = 0; i < 8; ++i) alpha_r[i] = sm_alpha[q_rows[i]];
        const float pv_scale = inv_kv_sc * (1.0f / 1024.0f);

        Q4_UNROLL
        for (int c = 0; c < 4; ++c) {
            const int d_col = wv * 64 + c * 16 + row;
            q4_wmma_frag vf;
#    if Q4_MMA_AMD_WMMA == 12
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                vf[k] = __builtin_bit_cast(_Float16, sm_KV[(8 * hi + k) * KV_STR + d_col]);
            }
#    else
            Q4_UNROLL
            for (int k = 0; k < 16; ++k) {
                vf[k] = __builtin_bit_cast(_Float16, sm_KV[k * KV_STR + d_col]);
            }
#    endif
            const q4_wmma_f8 tile_o = q4p_mma_fast(pf, vf, q4_wmma_f8{});
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) {
                acc_o[c][i] = q4_fma(tile_o[i], pv_scale, acc_o[c][i] * alpha_r[i]);
            }
        }
        q4_sync(it);
    }

    // Step 5: Final normalize and store O[t0 .. t0 + nq - 1][h][0 .. 511].
    float inv_d[8];
    Q4_UNROLL
    for (int i = 0; i < 8; ++i) {
        const float dv = sm_d[q_rows[i]];
        inv_d[i] = (dv > 0.0f) ? (1.0f / dv) : 0.0f;
    }
    Q4_UNROLL
    for (int c = 0; c < 4; ++c) {
        const int d_col = wv * 64 + c * 16 + row;
        Q4_UNROLL
        for (int i = 0; i < 8; ++i) {
            const int qi = q_rows[i];
            if (qi < nq) {
                a.out[((size_t) (t0 + qi) * (size_t) a.H + (size_t) h) * (size_t) KL_FIX + (size_t) d_col] =
                    acc_o[c][i] * inv_d[i];
            }
        }
    }
#else
    (void) it;
    (void) a;
#endif
}

// One-pass 16-head shared-KV RDNA WMMA MLA attention for T >= 1 (decode T=1..3, DFly2.1 verify T=2..16,
// and prefill T > 16) supporting BOTH indexed (MODE == 1) and dense/SWA window (MODE == 0) layers with
// kv_fmt in {0:F32, 1:F16, 3:Q8}. Each CTA processes 16 heads of 1 token independently (100% bit-exact
// between T=1 decode and T=2..16 verify, sharing every 16-key KV load across 16 heads, <28 KiB LDS).
// Shared-KV 16-head RDNA WMMA MLA kernel parameterized on MODE (0 = window/SWA, 1 = indexed)
// and compile-time KV_FMT (0 = F32, 1 = F16, 3 = Q8 split-scale) to eliminate cross-format VGPR pressure
// and scratch spills under __launch_bounds__(256, 2).
template <int MODE, int KV_FMT>
Q4_DEV void q4k_hy4_mla_heads16_wmma_rdna_body(const q4_item & it, const q4a_hy4 a) {
#if defined(Q4_MMA_AMD_WMMA)
    constexpr int BH     = 16;
    constexpr int BKV    = 16;
    constexpr int KL_FIX = 512;
    constexpr int KV_STR = 584;
    const int h0   = it.bx() * BH;
    const int t    = it.by();
    if (h0 >= a.H || t >= a.T || a.KL != KL_FIX || a.ROT > 64) return;

    const int nh   = (a.H - h0 < BH) ? (a.H - h0) : BH;
    const int KR   = KL_FIX + a.ROT;
    const int tid  = it.tid();
    const int wv   = tid >> 5;
    const int lane = tid & 31;
    const int row  = lane & 15;
    const int hi   = lane >> 4;
    const int n_kslices = (KR + 15) >> 4;  // 32..36 (<= 40 -> 5 slices/wave)

    __shared__ uint16_t sm_KV[BKV * KV_STR];  // 18.7 KiB
    __shared__ float    sm_part[8 * 256];     // 8.0 KiB
    __shared__ uint16_t sm_P[BH * 24];        // 768 B
    __shared__ float    sm_m[BH];
    __shared__ float    sm_l[BH];
    __shared__ float    sm_alpha[BH];
    __shared__ float    sm_qsc[BH];
    __shared__ float    sm_inv_qsc[BH];
    __shared__ int32_t  sm_kidx[BKV];
    __shared__ float    sm_rsc_l[BKV];
    __shared__ float    sm_rsc_r[BKV];
    __shared__ float    sm_kv_blk_max[8];

    // Per-head power-of-two Q scale so FP16 Q fragments never overflow/underflow.
    {
        const int rh  = tid >> 4;
        const int l16 = tid & 15;
        float mx = 0.0f;
        if (rh < nh) {
            const float * const qrow = a.x + ((size_t) t * (size_t) a.H + (size_t) (h0 + rh)) * (size_t) KR;
            for (int d = l16; d < KR; d += 16) {
                mx = q4_max(mx, q4_fabsf(qrow[d]));
            }
        }
        mx = q4_max16(it, mx);
        if (l16 == 0) {
            const int ex = q4k_f16_expo(mx);
            sm_qsc[rh]     = q4k_pow2(-ex);
            sm_inv_qsc[rh] = q4k_pow2(ex);
            const bool has_sink = (a.w != nullptr) && (rh < nh) && q4k_hy4_isfinite(a.w[h0 + rh]);
            sm_m[rh]       = has_sink ? a.w[h0 + rh] : -FLT_MAX;
            sm_l[rh]       = has_sink ? 1.0f : 0.0f;
            sm_alpha[rh]   = 1.0f;
        }
    }
    q4_sync(it);

    q4_wmma_frag q_reg[5];
    {
        const float qsc_r = sm_qsc[row];
        const float * const qrow =
            (row < nh) ? (a.x + ((size_t) t * (size_t) a.H + (size_t) (h0 + row)) * (size_t) KR) : nullptr;
        Q4_UNROLL
        for (int s_idx = 0; s_idx < 5; ++s_idx) {
            const int ks = wv + s_idx * 8;
            q_reg[s_idx] = q4_wmma_frag{};
            if (ks < n_kslices && qrow != nullptr) {
                const int d0 = ks << 4;
#    if Q4_MMA_AMD_WMMA == 12
                Q4_UNROLL
                for (int k = 0; k < 8; ++k) {
                    const int dk = d0 + hi * 8 + k;
                    q_reg[s_idx][k] = (dk < KR) ? __builtin_bit_cast(_Float16, q4p_f16_fast(qrow[dk] * qsc_r))
                                                : (_Float16) 0.0f;
                }
#    else
                Q4_UNROLL
                for (int k = 0; k < 16; ++k) {
                    const int dk = d0 + k;
                    q_reg[s_idx][k] = (dk < KR) ? __builtin_bit_cast(_Float16, q4p_f16_fast(qrow[dk] * qsc_r))
                                                : (_Float16) 0.0f;
                }
#    endif
            }
        }
    }

    int64_t lo = 0;
    int64_t nk = 0;
    if constexpr (MODE == 1) {
        int nk_i = (a.sel_nk != nullptr) ? a.sel_nk[t] : 0;
        if (nk_i < 0) nk_i = 0;
        if (nk_i > a.ldk) nk_i = a.ldk;
        nk = (int64_t) nk_i;
    } else {
        q4hy4_mla_active_span(a, t, lo, nk);
    }

    q4_wmma_f8 acc_o[4];
    Q4_UNROLL
    for (int c = 0; c < 4; ++c) acc_o[c] = q4_wmma_f8{};

    const float scale = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) a.KM));
    const uint16_t * const kv16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.state) : nullptr;
    const uint8_t * const  kv8_base  = (a.kv_fmt == 3) ? reinterpret_cast<const uint8_t *>(a.state) : nullptr;
    const size_t           q8_stride = (a.kv_fmt == 3) ? q4hy4_q8_stride(KR) : 0u;
    const bool             q8_split  = ((KR & 3) == 0);
    const int32_t * const  sel_row   = (MODE == 1) ? (a.sel_idx + (size_t) t * (size_t) a.ldk) : nullptr;
    constexpr float kLog2E = 1.44269504088896340736f;

    int h_rows[8];
    Q4_UNROLL
    for (int i = 0; i < 8; ++i) h_rows[i] = q4p_mma_row(i, hi);

    for (int64_t k0 = 0; k0 < nk; k0 += BKV) {
        const int nk_tile = (nk - k0 < (int64_t) BKV) ? (int) (nk - k0) : BKV;
        if (tid < BKV) {
            int64_t j64 = -1;
            if (tid < nk_tile) {
                j64 = (MODE == 1) ? (int64_t) sel_row[k0 + tid] : (lo + k0 + (int64_t) tid);
            }
            if (j64 < 0 || j64 >= (int64_t) a.kv_cap) j64 = -1;
            sm_kidx[tid] = (int32_t) j64;
            if constexpr (KV_FMT == 3) {
                float sl = 0.0f;
                float sr = 0.0f;
                if (j64 >= 0) {
                    const uint8_t * const krow8 = kv8_base + (size_t) j64 * q8_stride;
                    const uint16_t sf16_l = (uint16_t) krow8[KR] | ((uint16_t) krow8[KR + 1] << 8);
                    const uint16_t sf16_r = q8_split ? ((uint16_t) krow8[KR + 2] | ((uint16_t) krow8[KR + 3] << 8))
                                                     : sf16_l;
                    sl = q4_f16_to_f32(q4k_hy4_sanitize_f16_bits(sf16_l));
                    sr = q4_f16_to_f32(q4k_hy4_sanitize_f16_bits(sf16_r));
                }
                sm_rsc_l[tid] = sl;
                sm_rsc_r[tid] = sr;
                const float rmax = q4_max16(it, q4_max(q4_fabsf(sl), q4_fabsf(sr)) * 127.0f);
                if (tid == 0) sm_kv_blk_max[0] = rmax;
            }
        }
        q4_sync(it);

        float inv_kv_sc = 1.0f;
        const int kj  = tid >> 4;
        const int l16 = tid & 15;
        const int j   = sm_kidx[kj];
        uint16_t * const kdst = sm_KV + (size_t) kj * KV_STR;
        if constexpr (KV_FMT == 1) {
            if (j >= 0 && (KR & 7) == 0 && (((uintptr_t) kv16_base) & 15u) == 0u) {
                const uint16_t * const ksrc = kv16_base + (size_t) j * (size_t) KR;
                const q4f_w4 z4 = {{0u, 0u, 0u, 0u}};
                for (int d8 = l16 * 8; d8 < 576; d8 += 128) {
                    q4f_st16(kdst + d8, (d8 < KR) ? q4f_ld16(ksrc + d8) : z4);
                }
            } else if (j >= 0) {
                const uint16_t * const ksrc = kv16_base + (size_t) j * (size_t) KR;
                for (int d = l16; d < 576; d += 16) kdst[d] = (d < KR) ? ksrc[d] : (uint16_t) 0;
            } else {
                const q4f_w4 z4 = {{0u, 0u, 0u, 0u}};
                for (int d8 = l16 * 8; d8 < 576; d8 += 128) q4f_st16(kdst + d8, z4);
            }
        } else if constexpr (KV_FMT == 3) {
            const float kv_sc = q4k_pow2(-q4k_f16_expo(sm_kv_blk_max[0]));
            inv_kv_sc         = 1.0f / kv_sc;
            if (j >= 0) {
                const uint8_t * const krow8 = kv8_base + (size_t) j * q8_stride;
                const float           rsc_l = sm_rsc_l[kj] * kv_sc;
                const float           rsc_r = sm_rsc_r[kj] * kv_sc;
                if (q8_split) {
                    for (int d4 = l16 * 4; d4 < 576; d4 += 64) {
                        uint2 p = {0u, 0u};
                        if (d4 < KR) {
                            const float rsc = (d4 < KL_FIX) ? rsc_l : rsc_r;
                            uint32_t    w4  = 0u;
                            __builtin_memcpy(&w4, krow8 + d4, 4);
                            const uint32_t h0 = (uint32_t) q4p_f16_fast((float) (int) (int8_t) (w4 & 0xffu) * rsc);
                            const uint32_t h1 = (uint32_t) q4p_f16_fast((float) (int) (int8_t) ((w4 >> 8) & 0xffu) * rsc);
                            const uint32_t h2 = (uint32_t) q4p_f16_fast((float) (int) (int8_t) ((w4 >> 16) & 0xffu) * rsc);
                            const uint32_t h3 = (uint32_t) q4p_f16_fast((float) (int) (int8_t) (w4 >> 24) * rsc);
                            p.x = h0 | (h1 << 16);
                            p.y = h2 | (h3 << 16);
                        }
                        *reinterpret_cast<uint2 *>(kdst + d4) = p;
                    }
                } else {
                    for (int d = l16; d < 576; d += 16) {
                        kdst[d] = (d < KR) ? q4p_f16_fast((float) (int) (int8_t) krow8[d] * ((d < KL_FIX) ? rsc_l : rsc_r))
                                           : (uint16_t) 0;
                    }
                }
            } else {
                const q4f_w4 z4 = {{0u, 0u, 0u, 0u}};
                for (int d8 = l16 * 8; d8 < 576; d8 += 128) q4f_st16(kdst + d8, z4);
            }
        } else {
            if ((KR & 3) == 0) {
                float tmax = 0.0f;
                const float * const ksrc = (j >= 0) ? (a.state + (size_t) j * (size_t) KR) : nullptr;
                if (ksrc != nullptr) {
                    for (int d4 = l16 * 4; d4 < KR; d4 += 64) {
                        float f0, f1, f2, f3;
                        q4w34_ld4f(ksrc + d4, f0, f1, f2, f3);
                        tmax = q4_max(tmax, q4_max(q4_max(q4_fabsf(f0), q4_fabsf(f1)),
                                                   q4_max(q4_fabsf(f2), q4_fabsf(f3))));
                    }
                }
                tmax = q4_warp_max(it, tmax);
                if (lane == 0) sm_kv_blk_max[wv] = tmax;
                q4_sync(it);
                float gmax = sm_kv_blk_max[0];
                Q4_UNROLL
                for (int w = 1; w < 8; ++w) gmax = q4_max(gmax, sm_kv_blk_max[w]);
                const float kv_sc = q4k_pow2(-q4k_f16_expo(gmax));
                inv_kv_sc         = 1.0f / kv_sc;
                for (int d4 = l16 * 4; d4 < 576; d4 += 64) {
                    uint2 p = {0u, 0u};
                    if (ksrc != nullptr && d4 < KR) {
                        float f0, f1, f2, f3;
                        q4w34_ld4f(ksrc + d4, f0, f1, f2, f3);
                        const uint32_t h0 = (uint32_t) q4p_f16_fast(f0 * kv_sc);
                        const uint32_t h1 = (uint32_t) q4p_f16_fast(f1 * kv_sc);
                        const uint32_t h2 = (uint32_t) q4p_f16_fast(f2 * kv_sc);
                        const uint32_t h3 = (uint32_t) q4p_f16_fast(f3 * kv_sc);
                        p.x = h0 | (h1 << 16);
                        p.y = h2 | (h3 << 16);
                    }
                    *reinterpret_cast<uint2 *>(kdst + d4) = p;
                }
            } else {
                float tmax = 0.0f;
                if (j >= 0) {
                    const float * const ksrc = a.state + (size_t) j * (size_t) KR;
                    for (int d = l16; d < KR; d += 16) tmax = q4_max(tmax, q4_fabsf(ksrc[d]));
                }
                tmax = q4_warp_max(it, tmax);
                if (lane == 0) sm_kv_blk_max[wv] = tmax;
                q4_sync(it);
                float gmax = sm_kv_blk_max[0];
                Q4_UNROLL
                for (int w = 1; w < 8; ++w) gmax = q4_max(gmax, sm_kv_blk_max[w]);
                const float kv_sc = q4k_pow2(-q4k_f16_expo(gmax));
                inv_kv_sc         = 1.0f / kv_sc;
                if (j >= 0) {
                    const float * const ksrc = a.state + (size_t) j * (size_t) KR;
                    for (int d = l16; d < 576; d += 16) kdst[d] = (d < KR) ? q4p_f16_fast(ksrc[d] * kv_sc) : (uint16_t) 0;
                } else {
                    for (int d = l16; d < 576; d += 16) kdst[d] = 0;
                }
            }
        }
        q4_sync(it);

        q4_wmma_f8 s_acc{};
        Q4_UNROLL
        for (int s_idx = 0; s_idx < 5; ++s_idx) {
            const int ks = wv + s_idx * 8;
            if (ks < n_kslices) {
                const int d0 = ks << 4;
                const q4_wmma_frag kf = q4p_frag_str(sm_KV, row, KV_STR, d0, hi);
                s_acc = q4p_mma_fast(q_reg[s_idx], kf, s_acc);
            }
        }
        float * const wp = sm_part + (size_t) wv * 256u;
        Q4_UNROLL
        for (int i = 0; i < 8; ++i) wp[h_rows[i] * BKV + row] = s_acc[i];
        q4_sync(it);

        {
            const int rh = tid >> 4;
            const int rk = tid & 15;
            const bool valid = (rh < nh) && (rk < nk_tile) && (sm_kidx[rk] >= 0);
            float score = -FLT_MAX;
            bool  score_ok = false;
            if (valid) {
                const float sum = sm_part[0 * 256 + tid] + sm_part[1 * 256 + tid] +
                                  sm_part[2 * 256 + tid] + sm_part[3 * 256 + tid] +
                                  sm_part[4 * 256 + tid] + sm_part[5 * 256 + tid] +
                                  sm_part[6 * 256 + tid] + sm_part[7 * 256 + tid];
                const float sc = sum * sm_inv_qsc[rh] * inv_kv_sc * scale;
                if (q4k_hy4_isfinite(sc)) {
                    score    = sc;
                    score_ok = true;
                }
            }
            const bool  tile_has_valid = (q4_sum16(it, score_ok ? 1.0f : 0.0f) > 0.0f);
            const float bmax           = q4_max16(it, score_ok ? score : -FLT_MAX);
            const float mold           = sm_m[rh];
            const float lold           = sm_l[rh];
            float mnew = mold;
            float alpha = 1.0f;
            q4k_hy4_online_softmax_step(lold > 0.0f, mold, tile_has_valid, bmax, mnew, alpha);
            const float pv   = (tile_has_valid && score_ok) ? exp2f((score - mnew) * kLog2E) : 0.0f;
            const float lsum = q4_sum16(it, pv);
            sm_P[rh * 24 + rk] = q4p_f16_fast(pv * 1024.0f);
            if (rk == 0) {
                sm_alpha[rh] = alpha;
                sm_l[rh]     = lold * alpha + lsum;
                sm_m[rh]     = mnew;
            }
        }
        q4_sync(it);

        const q4_wmma_frag pf = q4p_frag_str(sm_P, row, 24, 0, hi);
        float a_loc[8];
        Q4_UNROLL
        for (int i = 0; i < 8; ++i) a_loc[i] = sm_alpha[h_rows[i]];
        const int c_base = wv * 64;
        Q4_UNROLL
        for (int c = 0; c < 4; ++c) {
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) acc_o[c][i] *= a_loc[i];
            q4_wmma_frag vf;
            const int dcol = c_base + c * 16 + row;
#    if Q4_MMA_AMD_WMMA == 12
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                vf[k] = __builtin_bit_cast(_Float16, sm_KV[(size_t) (hi * 8 + k) * KV_STR + (size_t) dcol]);
            }
#    else
            Q4_UNROLL
            for (int k = 0; k < 16; ++k) {
                vf[k] = __builtin_bit_cast(_Float16, sm_KV[(size_t) k * KV_STR + (size_t) dcol]);
            }
#    endif
            const q4_wmma_f8 pv_tile = q4p_mma_fast(pf, vf, q4_wmma_f8{});
            const float pv_sc = inv_kv_sc * (1.0f / 1024.0f);
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) acc_o[c][i] += pv_tile[i] * pv_sc;
        }
        if (k0 + BKV < nk) q4_sync(it);
    }

    const int c_base = wv * 64;
    Q4_UNROLL
    for (int i = 0; i < 8; ++i) {
        const int rh = h_rows[i];
        if (rh < nh) {
            const float inv_l = (sm_l[rh] > 0.0f) ? (1.0f / sm_l[rh]) : 0.0f;
            float * const dst = a.out + ((size_t) t * (size_t) a.H + (size_t) (h0 + rh)) * 512u + (size_t) c_base;
            Q4_UNROLL
            for (int c = 0; c < 4; ++c) {
                dst[c * 16 + row] = acc_o[c][i] * inv_l;
            }
        }
    }
#else
    (void) it;
    (void) a;
#endif
}

template <int KV_FMT = 1>
Q4_DEV void q4k_hy4_mla_indexed_wmma_rdna_body(const q4_item & it, const q4a_hy4 a) {
    q4k_hy4_mla_heads16_wmma_rdna_body<1, KV_FMT>(it, a);
}

template <int KV_FMT = 1>
Q4_DEV void q4k_hy4_mla_window_heads16_wmma_rdna_body(const q4_item & it, const q4a_hy4 a) {
    q4k_hy4_mla_heads16_wmma_rdna_body<0, KV_FMT>(it, a);
}

// One-pass wave-parallel split-KV RDNA MLA attention for decode (T >= 1) and sparse indexed
// layers: 8 wave32s split the KV keys with ZERO inner workgroup barriers, register-resident
// q (16 floats/lane) and acc (16 floats/lane) for KL=512, ROT<=64, supporting BOTH F16 & F32 KV.
Q4_DEV void q4k_hy4_mla_attn_splitkv_rdna_body(const q4_item & it, const q4a_hy4 a) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__GFX12__))
    const int h = it.bx();
    const int t = it.by();
    if (h >= a.H || t >= a.T || a.KL != 512 || a.ROT > 64) return;

    const int tid  = it.tid();
    const int wv   = tid >> 5;
    const int lane = tid & 31;
    const int KR   = 512 + a.ROT;

    const float * const qh = a.x + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) KR;

    float qr[16];
    float ar[16];
    Q4_UNROLL
    for (int seg = 0; seg < 4; ++seg) {
        const int off = seg * 128 + lane * 4;
        q4w34_ld4f(qh + off, qr[seg * 4 + 0], qr[seg * 4 + 1], qr[seg * 4 + 2], qr[seg * 4 + 3]);
        ar[seg * 4 + 0] = 0.0f;
        ar[seg * 4 + 1] = 0.0f;
        ar[seg * 4 + 2] = 0.0f;
        ar[seg * 4 + 3] = 0.0f;
    }
    const float qrot0 = (lane < a.ROT) ? qh[512 + lane] : 0.0f;
    const float qrot1 = (lane + 32 < a.ROT) ? qh[512 + 32 + lane] : 0.0f;

    const float scale = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) a.KM));

    int64_t lo = 0;
    int64_t nk = 0;
    q4hy4_mla_active_span(a, t, lo, nk);

    float mw = -FLT_MAX;
    float lw = 0.0f;
    const uint16_t * const kv16_base = (a.kv_fmt == 1) ? reinterpret_cast<const uint16_t *>(a.state) : nullptr;
    const uint8_t * const  kv8_base  = (a.kv_fmt == 3) ? reinterpret_cast<const uint8_t *>(a.state) : nullptr;
    const size_t           q8_stride = (a.kv_fmt == 3) ? q4hy4_q8_stride(KR) : 0u;
    const bool             q8_split  = ((KR & 3) == 0);
    constexpr float kLog2E = 1.44269504088896340736f;

    for (int64_t idx = wv; idx < nk; idx += 8) {
        const int64_t j = (a.mode == 1) ? (int64_t) a.sel_idx[(size_t) t * (size_t) a.ldk + (size_t) idx] : (lo + idx);
        if (j < 0 || j >= (int64_t) a.kv_cap) {
            continue;
        }

        float kv[16];
        float dot_p = 0.0f;
        if (a.kv_fmt == 1) {
            const uint16_t * const krow = kv16_base + (size_t) j * (size_t) KR;
            Q4_UNROLL
            for (int seg = 0; seg < 4; ++seg) {
                const int off = seg * 128 + lane * 4;
                uint64_t w64;
                __builtin_memcpy(&w64, krow + off, 8);
                const uint32_t w0 = (uint32_t) (w64 & 0xffffffffull);
                const uint32_t w1 = (uint32_t) (w64 >> 32);
                const float k0 = q4_f16_to_f32((uint16_t) (w0 & 0xffffu));
                const float k1 = q4_f16_to_f32((uint16_t) (w0 >> 16));
                const float k2 = q4_f16_to_f32((uint16_t) (w1 & 0xffffu));
                const float k3 = q4_f16_to_f32((uint16_t) (w1 >> 16));
                kv[seg * 4 + 0] = k0;
                kv[seg * 4 + 1] = k1;
                kv[seg * 4 + 2] = k2;
                kv[seg * 4 + 3] = k3;
                dot_p = q4_fma(qr[seg * 4 + 0], k0,
                        q4_fma(qr[seg * 4 + 1], k1,
                        q4_fma(qr[seg * 4 + 2], k2,
                        q4_fma(qr[seg * 4 + 3], k3, dot_p))));
            }
            if (lane < a.ROT) dot_p = q4_fma(qrot0, q4_f16_to_f32(krow[512 + lane]), dot_p);
            if (lane + 32 < a.ROT) dot_p = q4_fma(qrot1, q4_f16_to_f32(krow[512 + 32 + lane]), dot_p);
        } else if (a.kv_fmt == 3) {
            const uint8_t * const krow8  = kv8_base + (size_t) j * q8_stride;
            const uint16_t        sf16_l = (uint16_t) krow8[KR] | ((uint16_t) krow8[KR + 1] << 8);
            const float           rsc_l  = q4_f16_to_f32(sf16_l);
            Q4_UNROLL
            for (int seg = 0; seg < 4; ++seg) {
                const int off = seg * 128 + lane * 4;
                uint32_t  w4  = 0u;
                __builtin_memcpy(&w4, krow8 + off, 4);
                const float k0 = (float) (int) (int8_t) (w4 & 0xffu) * rsc_l;
                const float k1 = (float) (int) (int8_t) ((w4 >> 8) & 0xffu) * rsc_l;
                const float k2 = (float) (int) (int8_t) ((w4 >> 16) & 0xffu) * rsc_l;
                const float k3 = (float) (int) (int8_t) (w4 >> 24) * rsc_l;
                kv[seg * 4 + 0] = k0;
                kv[seg * 4 + 1] = k1;
                kv[seg * 4 + 2] = k2;
                kv[seg * 4 + 3] = k3;
                dot_p = q4_fma(qr[seg * 4 + 0], k0,
                        q4_fma(qr[seg * 4 + 1], k1,
                        q4_fma(qr[seg * 4 + 2], k2,
                        q4_fma(qr[seg * 4 + 3], k3, dot_p))));
            }
            if (lane < a.ROT) {
                const uint16_t sf16_r = q8_split ? ((uint16_t) krow8[KR + 2] | ((uint16_t) krow8[KR + 3] << 8))
                                                 : sf16_l;
                const float    rsc_r  = q4_f16_to_f32(sf16_r);
                dot_p = q4_fma(qrot0, (float) (int) (int8_t) krow8[512 + lane] * rsc_r, dot_p);
                if (lane + 32 < a.ROT) {
                    dot_p = q4_fma(qrot1, (float) (int) (int8_t) krow8[512 + 32 + lane] * rsc_r, dot_p);
                }
            }
        } else {
            const float * const krow = a.state + (size_t) j * (size_t) KR;
            Q4_UNROLL
            for (int seg = 0; seg < 4; ++seg) {
                const int off = seg * 128 + lane * 4;
                float k0, k1, k2, k3;
                q4w34_ld4f(krow + off, k0, k1, k2, k3);
                kv[seg * 4 + 0] = k0;
                kv[seg * 4 + 1] = k1;
                kv[seg * 4 + 2] = k2;
                kv[seg * 4 + 3] = k3;
                dot_p = q4_fma(qr[seg * 4 + 0], k0,
                        q4_fma(qr[seg * 4 + 1], k1,
                        q4_fma(qr[seg * 4 + 2], k2,
                        q4_fma(qr[seg * 4 + 3], k3, dot_p))));
            }
            if (lane < a.ROT) dot_p = q4_fma(qrot0, krow[512 + lane], dot_p);
            if (lane + 32 < a.ROT) dot_p = q4_fma(qrot1, krow[512 + 32 + lane], dot_p);
        }

        float dot = q4_sum16(it, dot_p);
        dot       = dot + q4_shfl_xor(it, dot, 16);
        const float sc = dot * scale;
        if (q4k_hy4_isfinite(sc)) {
            if (lw == 0.0f || sc > mw) {
                const float alpha = (lw > 0.0f) ? exp2f((mw - sc) * kLog2E) : 0.0f;
                lw                = lw * alpha + 1.0f;
                mw                = sc;
                Q4_UNROLL
                for (int i = 0; i < 16; ++i) {
                    ar[i] = q4_fma(ar[i], alpha, kv[i]);
                }
            } else {
                const float pj = exp2f((sc - mw) * kLog2E);
                lw += pj;
                Q4_UNROLL
                for (int i = 0; i < 16; ++i) {
                    ar[i] = q4_fma(pj, kv[i], ar[i]);
                }
            }
        }
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8 * 128];
    if (lane == 0) {
        sm_m[wv] = mw;
        sm_l[wv] = lw;
    }
    q4_sync(it);

    const bool has_sink = (a.w != nullptr) && q4k_hy4_isfinite(a.w[h]);
    bool  has_m = has_sink;
    float m_all = has_sink ? a.w[h] : -FLT_MAX;
    Q4_UNROLL
    for (int w = 0; w < 8; ++w) {
        if (sm_l[w] > 0.0f && (!has_m || sm_m[w] > m_all)) {
            m_all = sm_m[w];
            has_m = true;
        }
    }
    float l_all = (has_sink && has_m) ? exp2f((a.w[h] - m_all) * kLog2E) : 0.0f;
    float wsc[8];
    Q4_UNROLL
    for (int w = 0; w < 8; ++w) {
        if (sm_l[w] > 0.0f) {
            wsc[w] = exp2f((sm_m[w] - m_all) * kLog2E);
            l_all += sm_l[w] * wsc[w];
        } else {
            wsc[w] = 0.0f;
        }
    }
    const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    float * const dst = a.out + ((size_t) t * (size_t) a.H + (size_t) h) * 512u;

    Q4_UNROLL
    for (int seg = 0; seg < 4; ++seg) {
        const int l_off = lane * 4;
        sm_o[wv * 128 + l_off + 0] = ar[seg * 4 + 0];
        sm_o[wv * 128 + l_off + 1] = ar[seg * 4 + 1];
        sm_o[wv * 128 + l_off + 2] = ar[seg * 4 + 2];
        sm_o[wv * 128 + l_off + 3] = ar[seg * 4 + 3];
        q4_sync(it);
        if (tid < 128) {
            float s_val = 0.0f;
            Q4_UNROLL
            for (int w = 0; w < 8; ++w) {
                s_val = q4_fma(wsc[w], sm_o[w * 128 + tid], s_val);
            }
            dst[seg * 128 + tid] = s_val * inv_l;
        }
        q4_sync(it);
    }
#else
    (void) it;
    (void) a;
#endif
}

template <uint32_t TYPE>
Q4_DEV void q4k_hy4_head_mm_wmma_rdna_body(const q4_item & it, const q4a_hy4 a) {
#if defined(Q4_MMA_AMD_WMMA)
    constexpr int BM  = 64;
    constexpr int BN  = 128;
    constexpr int BK  = 32;
    constexpr int STR = BK + 8;  // 40 halves (15.4 KiB total LDS -> 4 WGs/CU)

    const int r0 = it.bx() * BM;
    const int t0 = it.by() * BN;
    const int h  = it.bz();
    if (h >= a.H || r0 >= a.w_g.n_out || t0 >= a.T) return;

    const int n_in  = a.w_g.n_in;
    const int n_out = a.w_g.n_out;
    const int ncol  = (a.T - t0 < BN) ? (a.T - t0) : BN;
    const int tid   = it.tid();
    const int wv    = tid >> 5;   // 0..7
    const int lane  = tid & 31;   // 0..31
    const int row   = lane & 15;  // 0..15
    const int hi    = lane >> 4;  // 0..1

    const uint8_t * const base = a.w_g.data + (uint64_t) h * a.w_g.expert_stride;

    __shared__ uint16_t ws[BM * STR];
    __shared__ uint16_t xs[BN * STR];
    __shared__ float    wr[BM];
    __shared__ float    cs[BN];

    // Skip redundant weight-header scan for standard bounded quant types (weights fit natively in FP16).
    if constexpr (TYPE == q4::T_Q8_0 || TYPE == q4::T_Q6_K || TYPE == q4::T_Q4_0 || TYPE == q4::T_F16) {
        if (tid < BM) wr[tid] = 1.0f;
    } else if (tid < BM) {
        const int r = r0 + tid;
        float     m = 0.0f;
        if (r < n_out) {
            m = q4p_row_absmax<TYPE>(base + (uint64_t) r * a.w_g.row_bytes, n_in);
        }
        wr[tid] = q4k_pow2(-q4k_f16_expo(m));
    }
    // Eliminates redundant 128 KiB-strided full-X scan pass; clamp to FP16 finite range in stage loop.
    if (tid < BN) cs[tid] = 1.0f;
    q4_sync(it);

    // 8 waves cover 64x128: wave wv owns rows (wv & 3)*16 .. +15 and cols (wv >> 2)*64 .. +63 (4 column tiles).
    const int rt = (wv & 3) * 16;
    const int ct = (wv >> 2) * 64;
    q4_wmma_f8 acc[4];
    Q4_UNROLL
    for (int j = 0; j < 4; ++j) acc[j] = q4_wmma_f8{};

    auto pack_h2 = [](float a0, float a1) -> uint32_t {
        if (a0 > 65500.0f) a0 = 65500.0f; else if (a0 < -65500.0f) a0 = -65500.0f;
        if (a1 > 65500.0f) a1 = 65500.0f; else if (a1 < -65500.0f) a1 = -65500.0f;
        return (uint32_t) q4p_f16_fast(a0) | ((uint32_t) q4p_f16_fast(a1) << 16);
    };

    // All 256 threads load W (64x32 = 8 vals/thread: 4 threads/row) and X (128x32 = 16 vals/thread: 2 threads/col).
    const int             wr_l = tid >> 2;  // 0..63
    const int             wc_l = tid & 3;   // 0..3 (8 vals each)
    const int             gr   = r0 + wr_l;
    const uint8_t * const wrow = (gr < n_out) ? (base + (uint64_t) gr * a.w_g.row_bytes) : nullptr;
    const float           w_sc = wr[wr_l];

    // 8 lanes/token x float4 = 128B fully coalesced cacheline loads per token (4 passes -> 128 tokens).
    const int x_tok0 = tid >> 3;  // 0..31
    const int x_l8   = tid & 7;   // 0..7 (4 floats each -> 32 floats/row)

    for (int k0 = 0; k0 < n_in; k0 += BK) {
        const int nr = (n_in - k0 < BK) ? (n_in - k0) : BK;
        // Stage W[64, 32] with inline vectorized register decoders for Q8_0 and Q6_K.
        uint32_t * const wdst = reinterpret_cast<uint32_t *>(ws + (size_t) wr_l * STR + 8 * wc_l);
        if (wrow != nullptr && k0 + 8 * wc_l + 8 <= n_in) {
            if constexpr (TYPE == q4::T_Q8_0) {
                const uint8_t * const b = wrow + (uint64_t) (k0 >> 5) * 34u;
                const float           d = q4d_f16(q4d_le16(b)) * w_sc;
                uint32_t w0, w1;
                __builtin_memcpy(&w0, b + 2 + 8 * wc_l, 4);
                __builtin_memcpy(&w1, b + 6 + 8 * wc_l, 4);
                wdst[0] = pack_h2((float) (int) (int8_t) (w0 & 0xffu) * d, (float) (int) (int8_t) ((w0 >> 8) & 0xffu) * d);
                wdst[1] = pack_h2((float) (int) (int8_t) ((w0 >> 16) & 0xffu) * d, (float) (int) (int8_t) (w0 >> 24) * d);
                wdst[2] = pack_h2((float) (int) (int8_t) (w1 & 0xffu) * d, (float) (int) (int8_t) ((w1 >> 8) & 0xffu) * d);
                wdst[3] = pack_h2((float) (int) (int8_t) ((w1 >> 16) & 0xffu) * d, (float) (int) (int8_t) (w1 >> 24) * d);
            } else if constexpr (TYPE == q4::T_Q6_K) {
                const uint8_t * const b  = wrow + (uint64_t) (k0 >> 8) * 210u;
                const int             hh = (k0 >> 7) & 1;
                const int             qq = (k0 >> 5) & 3;
                const int             ls = (qq >> 1) << 2;
                const int             hs = 2 * qq;
                const float           d  = q4d_f16(q4d_le16(b + 208)) * w_sc;
                const float           sc = d * (float) (int) (int8_t) b[192 + 8 * hh + 2 * qq + (wc_l >> 1)];
                const uint8_t * const lo = b + 64 * hh + ((qq & 1) << 5) + 8 * wc_l;
                const uint8_t * const hi_p = b + 128 + 32 * hh + 8 * wc_l;
                uint32_t wl0, wl1, wh0, wh1;
                __builtin_memcpy(&wl0, lo, 4);
                __builtin_memcpy(&wl1, lo + 4, 4);
                __builtin_memcpy(&wh0, hi_p, 4);
                __builtin_memcpy(&wh1, hi_p + 4, 4);
                const uint32_t v0 = ((wl0 >> ls) & 0x0f0f0f0fu) | (((wh0 >> hs) & 0x03030303u) << 4);
                const uint32_t v1 = ((wl1 >> ls) & 0x0f0f0f0fu) | (((wh1 >> hs) & 0x03030303u) << 4);
                wdst[0] = pack_h2((float) ((int) (v0 & 63u) - 32) * sc, (float) ((int) ((v0 >> 8) & 63u) - 32) * sc);
                wdst[1] = pack_h2((float) ((int) ((v0 >> 16) & 63u) - 32) * sc, (float) ((int) ((v0 >> 24) & 63u) - 32) * sc);
                wdst[2] = pack_h2((float) ((int) (v1 & 63u) - 32) * sc, (float) ((int) ((v1 >> 8) & 63u) - 32) * sc);
                wdst[3] = pack_h2((float) ((int) ((v1 >> 16) & 63u) - 32) * sc, (float) ((int) ((v1 >> 24) & 63u) - 32) * sc);
            } else if constexpr (TYPE == q4::T_F16) {
                const uint16_t * const p = reinterpret_cast<const uint16_t *>(wrow) + k0 + 8 * wc_l;
                Q4_UNROLL
                for (int i = 0; i < 4; ++i) {
                    wdst[i] = pack_h2(q4d_f16(p[2 * i + 0]) * w_sc, q4d_f16(p[2 * i + 1]) * w_sc);
                }
            } else if constexpr (TYPE == q4::T_F32) {
                const float * const p = reinterpret_cast<const float *>(wrow) + k0 + 8 * wc_l;
                Q4_UNROLL
                for (int i = 0; i < 4; ++i) {
                    wdst[i] = pack_h2(p[2 * i + 0] * w_sc, p[2 * i + 1] * w_sc);
                }
            } else {
                if ((wc_l & 1) == 0) {
                    const int k = k0 + 8 * wc_l;
                    const int nv = (k0 + nr - k < 16) ? (k0 + nr - k) : 16;
                    q4p_row16<TYPE>(wrow, k, nv, w_sc, ws + (size_t) wr_l * STR + 8 * wc_l);
                }
            }
        } else {
            wdst[0] = 0u; wdst[1] = 0u; wdst[2] = 0u; wdst[3] = 0u;
        }

        // Stage X[128, 32] with 8-lanes/token coalesced 128B cacheline loads (4 passes x 32 tokens).
        const int kc = k0 + x_l8 * 4;
        Q4_UNROLL
        for (int xp = 0; xp < 4; ++xp) {
            const int        xc   = xp * 32 + x_tok0;
            uint32_t * const xdst = reinterpret_cast<uint32_t *>(xs + (size_t) xc * STR + x_l8 * 4);
            if (xc < ncol && kc + 4 <= n_in) {
                const float * const src = a.x + ((size_t) (t0 + xc) * (size_t) a.H + (size_t) h) * (size_t) a.ldx_h + kc;
                const float x_sc = cs[xc];
                float f0, f1, f2, f3;
                q4w34_ld4f(src, f0, f1, f2, f3);
                xdst[0] = pack_h2(f0 * x_sc, f1 * x_sc);
                xdst[1] = pack_h2(f2 * x_sc, f3 * x_sc);
            } else if (xc < ncol && kc < n_in) {
                const float * const src = a.x + ((size_t) (t0 + xc) * (size_t) a.H + (size_t) h) * (size_t) a.ldx_h + kc;
                const float x_sc = cs[xc];
                const int nvc = n_in - kc;
                uint16_t * const xd16 = xs + (size_t) xc * STR + x_l8 * 4;
                Q4_UNROLL
                for (int i = 0; i < 4; ++i) xd16[i] = (i < nvc) ? q4p_f16_fast(src[i] * x_sc) : (uint16_t) 0;
            } else {
                xdst[0] = 0u;
                xdst[1] = 0u;
            }
        }
        q4_sync(it);

        Q4_UNROLL
        for (int kk = 0; kk < 32; kk += 16) {
            if (kk < nr) {
                const q4_wmma_frag af  = q4p_frag_str(ws, rt + row, STR, kk, hi);
                Q4_UNROLL
                for (int j = 0; j < 4; ++j) {
                    const q4_wmma_frag bf = q4p_frag_str(xs, ct + j * 16 + row, STR, kk, hi);
                    acc[j] = q4p_mma_fast(af, bf, acc[j]);
                }
            }
        }
        q4_sync(it);
    }

    // Store directly with exact power-of-two inverse scales and weight scale.
    const float wscale = a.w_g.scale;
    Q4_UNROLL
    for (int j = 0; j < 4; ++j) {
        const int c = ct + j * 16 + row;
        if (c < ncol) {
            const float inv_c = (1.0f / cs[c]) * wscale;
            float * const yrow = a.out + ((size_t) (t0 + c) * (size_t) a.H + (size_t) h) * (size_t) a.ldy_h;
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) {
                const int rr = rt + q4p_mma_row(i, hi);
                const int gr = r0 + rr;
                if (gr < n_out) {
                    yrow[gr] = acc[j][i] * inv_c * (1.0f / wr[rr]);
                }
            }
        }
    }
#else
    (void) it;
    (void) a;
#endif
}


// High-reuse BM=128 BN=128 BK=32 swizzled WMMA per-head GEMM for Q8_0 / Q6_K (16 KiB LDS -> 4 WGs/WGP, 2x X reuse).
template <uint32_t TYPE>
Q4_DEV void q4k_hy4_head_mm_wmma_128_rdna_body(const q4_item & it, const q4a_hy4 a) {
#if defined(Q4_MMA_AMD_WMMA)
    constexpr int BM = 128;
    constexpr int BN = 128;
    constexpr int BK = 32;

    const int r0 = it.bx() * BM;
    const int t0 = it.by() * BN;
    const int h  = it.bz();
    if (h >= a.H || r0 >= a.w_g.n_out || t0 >= a.T) return;

    const int n_in  = a.w_g.n_in;
    const int n_out = a.w_g.n_out;
    const int ncol  = (a.T - t0 < BN) ? (a.T - t0) : BN;
    const int tid   = it.tid();
    const int wv    = tid >> 5;   // 0..7
    const int lane  = tid & 31;   // 0..31
    const int row   = lane & 15;  // 0..15
    const int hi    = lane >> 4;  // 0..1

    const uint8_t * const base = a.w_g.data + (uint64_t) h * a.w_g.expert_stride;

    alignas(16) __shared__ uint16_t ws[BM * BK];
    alignas(16) __shared__ uint16_t xs[BN * BK];

    // 8 waves cover 128x128: WM=4 (32 rows/wave = 2 M_FRAGS), WN=2 (64 cols/wave = 4 N_FRAGS) -> 64 acc VGPRs.
    const int rt = (wv & 3) * 32;
    const int ct = (wv >> 2) * 64;
    q4_wmma_f8 acc[2][4];
    Q4_UNROLL
    for (int mi = 0; mi < 2; ++mi) {
        Q4_UNROLL
        for (int j = 0; j < 4; ++j) acc[mi][j] = q4_wmma_f8{};
    }

    auto pack_h2 = [](float a0, float a1) -> uint32_t {
        if (a0 > 65500.0f) a0 = 65500.0f; else if (a0 < -65500.0f) a0 = -65500.0f;
        if (a1 > 65500.0f) a1 = 65500.0f; else if (a1 < -65500.0f) a1 = -65500.0f;
        return (uint32_t) q4p_f16_fast(a0) | ((uint32_t) q4p_f16_fast(a1) << 16);
    };

    const int wr_l  = tid >> 2;  // 0..63 (2 passes for 128 rows)
    const int wc_l  = tid & 3;   // 0..3 (8 vals each -> 32 vals/row)
    const int wswz0 = (wc_l ^ ((wr_l >> 1) & 3)) * 8;
    const int wswz1 = (wc_l ^ (((wr_l + 64) >> 1) & 3)) * 8;

    const int x_tok0 = tid >> 2;  // 0..63 (2 passes for 128 tokens)
    const int x_c4   = tid & 3;   // 0..3 (8 floats each -> 32 floats/row)
    const int xswz0  = (x_c4 ^ ((x_tok0 >> 1) & 3)) * 8;
    const int xswz1  = (x_c4 ^ (((x_tok0 + 64) >> 1) & 3)) * 8;

    auto stage_w = [&](int rl, int swz, int k0) {
        const int gr = r0 + rl;
        uint32_t * const wdst = reinterpret_cast<uint32_t *>(ws + (size_t) rl * BK + swz);
        if (gr < n_out && k0 + 8 * wc_l + 8 <= n_in) {
            const uint8_t * const wrow = base + (uint64_t) gr * a.w_g.row_bytes;
            if constexpr (TYPE == q4::T_Q8_0) {
                const uint8_t * const b = wrow + (uint64_t) (k0 >> 5) * 34u;
                const float           d = q4d_f16(q4d_le16(b));
                uint32_t w0, w1;
                __builtin_memcpy(&w0, b + 2 + 8 * wc_l, 4);
                __builtin_memcpy(&w1, b + 6 + 8 * wc_l, 4);
                wdst[0] = pack_h2((float) (int) (int8_t) (w0 & 0xffu) * d, (float) (int) (int8_t) ((w0 >> 8) & 0xffu) * d);
                wdst[1] = pack_h2((float) (int) (int8_t) ((w0 >> 16) & 0xffu) * d, (float) (int) (int8_t) (w0 >> 24) * d);
                wdst[2] = pack_h2((float) (int) (int8_t) (w1 & 0xffu) * d, (float) (int) (int8_t) ((w1 >> 8) & 0xffu) * d);
                wdst[3] = pack_h2((float) (int) (int8_t) ((w1 >> 16) & 0xffu) * d, (float) (int) (int8_t) (w1 >> 24) * d);
            } else if constexpr (TYPE == q4::T_Q6_K) {
                const uint8_t * const b    = wrow + (uint64_t) (k0 >> 8) * 210u;
                const int             hh   = (k0 >> 7) & 1;
                const int             qq   = (k0 >> 5) & 3;
                const int             ls   = (qq >> 1) << 2;
                const int             hs   = 2 * qq;
                const float           d    = q4d_f16(q4d_le16(b + 208));
                const float           sc   = d * (float) (int) (int8_t) b[192 + 8 * hh + 2 * qq + (wc_l >> 1)];
                const uint8_t * const lo   = b + 64 * hh + ((qq & 1) << 5) + 8 * wc_l;
                const uint8_t * const hi_p = b + 128 + 32 * hh + 8 * wc_l;
                uint32_t wl0, wl1, wh0, wh1;
                __builtin_memcpy(&wl0, lo, 4);
                __builtin_memcpy(&wl1, lo + 4, 4);
                __builtin_memcpy(&wh0, hi_p, 4);
                __builtin_memcpy(&wh1, hi_p + 4, 4);
                const uint32_t v0 = ((wl0 >> ls) & 0x0f0f0f0fu) | (((wh0 >> hs) & 0x03030303u) << 4);
                const uint32_t v1 = ((wl1 >> ls) & 0x0f0f0f0fu) | (((wh1 >> hs) & 0x03030303u) << 4);
                wdst[0] = pack_h2((float) ((int) (v0 & 63u) - 32) * sc, (float) ((int) ((v0 >> 8) & 63u) - 32) * sc);
                wdst[1] = pack_h2((float) ((int) ((v0 >> 16) & 63u) - 32) * sc, (float) ((int) ((v0 >> 24) & 63u) - 32) * sc);
                wdst[2] = pack_h2((float) ((int) (v1 & 63u) - 32) * sc, (float) ((int) ((v1 >> 8) & 63u) - 32) * sc);
                wdst[3] = pack_h2((float) ((int) ((v1 >> 16) & 63u) - 32) * sc, (float) ((int) ((v1 >> 24) & 63u) - 32) * sc);
            }
        } else {
            wdst[0] = 0u; wdst[1] = 0u; wdst[2] = 0u; wdst[3] = 0u;
        }
    };

    auto stage_x = [&](int xc, int swz, int k0) {
        const int kc = k0 + x_c4 * 8;
        uint32_t * const xdst = reinterpret_cast<uint32_t *>(xs + (size_t) xc * BK + swz);
        if (xc < ncol && kc + 8 <= n_in) {
            const float * const src = a.x + ((size_t) (t0 + xc) * (size_t) a.H + (size_t) h) * (size_t) a.ldx_h + kc;
            float f0, f1, f2, f3, f4, f5, f6, f7;
            q4w34_ld4f(src, f0, f1, f2, f3);
            q4w34_ld4f(src + 4, f4, f5, f6, f7);
            xdst[0] = pack_h2(f0, f1);
            xdst[1] = pack_h2(f2, f3);
            xdst[2] = pack_h2(f4, f5);
            xdst[3] = pack_h2(f6, f7);
        } else {
            xdst[0] = 0u; xdst[1] = 0u; xdst[2] = 0u; xdst[3] = 0u;
        }
    };

    for (int k0 = 0; k0 < n_in; k0 += BK) {
        stage_w(wr_l, wswz0, k0);
        stage_w(wr_l + 64, wswz1, k0);
        stage_x(x_tok0, xswz0, k0);
        stage_x(x_tok0 + 64, xswz1, k0);
        q4_sync(it);

        Q4_UNROLL
        for (int kk = 0; kk < 32; kk += 16) {
            const q4_wmma_frag af0 = q4p_frag_swz32(ws, rt + 0 + row, kk, hi);
            const q4_wmma_frag af1 = q4p_frag_swz32(ws, rt + 16 + row, kk, hi);
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                const q4_wmma_frag bf = q4p_frag_swz32(xs, ct + j * 16 + row, kk, hi);
                acc[0][j] = q4p_mma_fast(af0, bf, acc[0][j]);
                acc[1][j] = q4p_mma_fast(af1, bf, acc[1][j]);
            }
        }
        if (k0 + BK < n_in) q4_sync(it);
    }

    const float wscale = a.w_g.scale;
    Q4_UNROLL
    for (int j = 0; j < 4; ++j) {
        const int c = ct + j * 16 + row;
        if (c < ncol) {
            float * const yrow = a.out + ((size_t) (t0 + c) * (size_t) a.H + (size_t) h) * (size_t) a.ldy_h;
            Q4_UNROLL
            for (int mi = 0; mi < 2; ++mi) {
                Q4_UNROLL
                for (int i = 0; i < 8; ++i) {
                    const int gr = r0 + rt + mi * 16 + q4p_mma_row(i, hi);
                    if (gr < n_out) {
                        yrow[gr] = acc[mi][j][i] * wscale;
                    }
                }
            }
        }
    }
#else
    (void) it; (void) a;
#endif
}

template <int NT = 256>
Q4_DEV void q4k_hy4_hc_pre_rdna_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(NT == 256, "q4k_hy4_hc_pre_rdna_body: NT is 256");
    const int t = it.bx();
    if (t >= a.T) return;
    const int tid = it.tid();
    const int HC  = a.HC;
    const int E   = a.E;
    const int HE  = HC * E;
    const int NM  = 2 * HC;

    float * const red   = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    float * const s_pre = q4_lds_take<float>(lds, 8);
    const float * const xt = a.x + (size_t) t * HE;

    float ss_part = 0.0f;
    const int he4 = HE >> 2;
    for (int i = tid; i < he4; i += NT) {
        float v0, v1, v2, v3;
        q4w34_ld4f(xt + (size_t) (i << 2), v0, v1, v2, v3);
        ss_part = q4_fma(v0, v0, q4_fma(v1, v1, q4_fma(v2, v2, q4_fma(v3, v3, ss_part))));
    }
    const float ss_he = q4_block_sum16<NT>(it, ss_part, red);
    const float r_he  = 1.0f / q4_sqrtf(ss_he / (float) HE + a.eps);
    if (tid < NM) {
        const float m = a.x2[(size_t) t * NM + tid] * r_he;
        if (tid < HC) {
            s_pre[tid] = q4x_sigmoid(m * a.x4[0] + a.x3[tid]) + a.hc_eps;
        } else {
            const int s = tid - HC;
            a.out2[(size_t) t * HC + s] = q4x_sigmoid(m * a.x4[1] + a.x3[tid]) * a.hc_mag + a.hc_eps;
        }
    }
    q4_sync(it);

    float * const dst = a.out + (size_t) t * E;
    const int e4 = E >> 2;
    float sp[8];
    for (int s = 0; s < HC; ++s) sp[s] = s_pre[s];
    float r0[4] = {0, 0, 0, 0}, r1[4] = {0, 0, 0, 0}, r2[4] = {0, 0, 0, 0}, r3[4] = {0, 0, 0, 0};
    float cur_ss = 0.0f;
    auto mix4 = [&](int idx, float (&rv)[4]) {
        if (idx < e4) {
            const int d0 = idx << 2;
            for (int s = 0; s < HC; ++s) {
                float x0, x1, x2, x3;
                q4w34_ld4f(xt + (size_t) s * E + d0, x0, x1, x2, x3);
                const float c = sp[s];
                rv[0] = q4_fma(c, x0, rv[0]); rv[1] = q4_fma(c, x1, rv[1]);
                rv[2] = q4_fma(c, x2, rv[2]); rv[3] = q4_fma(c, x3, rv[3]);
            }
            cur_ss = q4_fma(rv[0], rv[0], q4_fma(rv[1], rv[1], q4_fma(rv[2], rv[2], q4_fma(rv[3], rv[3], cur_ss))));
        }
    };
    mix4(tid + 0 * NT, r0);
    mix4(tid + 1 * NT, r1);
    mix4(tid + 2 * NT, r2);
    mix4(tid + 3 * NT, r3);

    float r = 1.0f;
    if (a.w != nullptr) {
        const float ss = q4_block_sum16<NT>(it, cur_ss, red);
        r = 1.0f / q4_sqrtf(ss / (float) E + a.eps);
    }
    auto emit4 = [&](int idx, const float (&rv)[4]) {
        if (idx < e4) {
            const int d0 = idx << 2;
            float4 out4;
            if (a.w != nullptr) {
                float w0, w1, w2, w3;
                q4w34_ld4f(a.w + d0, w0, w1, w2, w3);
                out4 = make_float4(rv[0] * r * w0, rv[1] * r * w1, rv[2] * r * w2, rv[3] * r * w3);
            } else {
                out4 = make_float4(rv[0], rv[1], rv[2], rv[3]);
            }
            *reinterpret_cast<float4 *>(dst + d0) = out4;
        }
    };
    emit4(tid + 0 * NT, r0);
    emit4(tid + 1 * NT, r1);
    emit4(tid + 2 * NT, r2);
    emit4(tid + 3 * NT, r3);

    if (a.state2 != nullptr && a.slot == 2 && (E & 31) == 0) {
        q4_sync(it);
        const int      nb        = E >> 5;
        const int      warp      = tid >> 5;
        const int      lane      = tid & 31;
        const size_t   q_plane_b = (size_t) a.T * (size_t) E;
        uint8_t * const qbase    = reinterpret_cast<uint8_t *>(a.state2);
        int8_t * const  xq_h     = reinterpret_cast<int8_t *>(qbase);
        float * const   xd_h     = reinterpret_cast<float *>(qbase + 2u * q_plane_b);
        for (int b = warp; b < nb; b += (NT >> 5)) {
            const int   blk_id = t * nb + b;
            uint32_t    bad    = 0u;
            const float v      = q4_q8_finite_or_zero(dst[(size_t) b * 32u + (size_t) lane], bad);
            float       amax   = q4_fabsf(v);
            amax = q4_max(amax, q4_shfl_xor(it, amax, 16));
            amax = q4_max(amax, q4_shfl_xor(it, amax, 8));
            amax = q4_max(amax, q4_shfl_xor(it, amax, 4));
            amax = q4_max(amax, q4_shfl_xor(it, amax, 2));
            amax = q4_max(amax, q4_shfl_xor(it, amax, 1));
            bad |= (uint32_t) q4_shfl_xor(it, (int) bad, 16);
            bad |= (uint32_t) q4_shfl_xor(it, (int) bad, 8);
            bad |= (uint32_t) q4_shfl_xor(it, (int) bad, 4);
            bad |= (uint32_t) q4_shfl_xor(it, (int) bad, 2);
            bad |= (uint32_t) q4_shfl_xor(it, (int) bad, 1);
            float d = 0.0f, id = 0.0f;
            q4_q8_block_scale(amax, bad, d, id);
            const int qh = q4_q8_quant_val(v, amax, d, id);
            xq_h[(size_t) blk_id * 32u + (size_t) lane] = (int8_t) qh;
            if (lane == 0) xd_h[blk_id] = d;
        }
    }
#else
    (void) it; (void) lds; (void) a;
#endif
}

// Vectorized RDNA Hy4.1 hc_post_norm (E <= 4096 -> e4 <= 4*NT, float4 loads + stores).
template <int NT = 256>
Q4_DEV void q4k_hy4_hc_post_norm_rdna_body(const q4_item & it, unsigned char * lds, const q4a_hy4 a) {
#if defined(__HIP_DEVICE_COMPILE__)
    static_assert(NT == 256, "q4k_hy4_hc_post_norm_rdna_body: NT is 256");
    const int t = it.bx();
    if (t >= a.T) return;
    const int tid = it.tid();
    const int HC  = a.HC;
    const int E   = a.E;
    const int e4  = E >> 2;

    float * const red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const float * const yt = a.x + (size_t) t * E;
    const float * const pt = a.x2 + (size_t) t * HC;
    float * const       xt = a.out + (size_t) t * HC * E;

    float pv[8];
    for (int s = 0; s < HC; ++s) pv[s] = pt[s];

    float y0[4] = {0, 0, 0, 0}, y1[4] = {0, 0, 0, 0}, y2[4] = {0, 0, 0, 0}, y3[4] = {0, 0, 0, 0};
    float ss = 0.0f;
    auto ld_y = [&](int idx, float (&yv)[4]) {
        if (idx < e4) {
            q4w34_ld4f(yt + (size_t) (idx << 2), yv[0], yv[1], yv[2], yv[3]);
            ss = q4_fma(yv[0], yv[0], q4_fma(yv[1], yv[1], q4_fma(yv[2], yv[2], q4_fma(yv[3], yv[3], ss))));
        }
    };
    ld_y(tid + 0 * NT, y0);
    ld_y(tid + 1 * NT, y1);
    ld_y(tid + 2 * NT, y2);
    ld_y(tid + 3 * NT, y3);

    float r = 1.0f;
    if (a.w != nullptr) {
        ss = q4_block_sum16<NT>(it, ss, red);
        r  = 1.0f / q4_sqrtf(ss / (float) E + a.eps);
    }
    auto scatter4 = [&](int idx, const float (&yv)[4]) {
        if (idx < e4) {
            const int d0 = idx << 2;
            float n0 = yv[0], n1 = yv[1], n2 = yv[2], n3 = yv[3];
            if (a.w != nullptr) {
                float w0, w1, w2, w3;
                q4w34_ld4f(a.w + d0, w0, w1, w2, w3);
                n0 = n0 * r * w0; n1 = n1 * r * w1; n2 = n2 * r * w2; n3 = n3 * r * w3;
            }
            for (int s = 0; s < HC; ++s) {
                float * const xs = xt + (size_t) s * E + d0;
                float x0, x1, x2, x3;
                q4w34_ld4f(xs, x0, x1, x2, x3);
                const float ps = pv[s];
                *reinterpret_cast<float4 *>(xs) =
                    make_float4(q4_fma(n0, ps, x0), q4_fma(n1, ps, x1),
                                q4_fma(n2, ps, x2), q4_fma(n3, ps, x3));
            }
        }
    };
    scatter4(tid + 0 * NT, y0);
    scatter4(tid + 1 * NT, y1);
    scatter4(tid + 2 * NT, y2);
    scatter4(tid + 3 * NT, y3);
#else
    (void) it; (void) lds; (void) a;
#endif
}

// Grouped-input P=1 Q8_1 quantization for DS4 attention output projection wo_a (OG groups x T tokens, 0 LDS).
template <int NT = 256>
Q4_DEV void q4k_ds4_woa_quant_q8p1_rdna_body(const q4_item & it, const float * x, float * q8_out,
                                             int32_t n_in, int32_t OG, int32_t T, int32_t q8_stride_f) {
    const int gi = it.bx();
    const int t  = it.by();
    if (gi >= OG || t >= T) return;
    const int           nb    = n_in >> 5;
    const int           u0    = it.tid() >> 3;
    const int           l8    = it.tid() & 7;
    constexpr int       USTEP = NT >> 3;
    const float * const x_src = x + ((size_t) t * (size_t) OG + (size_t) gi) * (size_t) n_in;
    float * const       dst_f = q8_out + ((size_t) t * (size_t) OG + (size_t) gi) * (size_t) q8_stride_f;
    int32_t * const     q_dst = reinterpret_cast<int32_t *>(dst_f);
    float * const       d_dst = dst_f + (n_in >> 2);

    for (int b0 = 0; b0 < nb; b0 += USTEP) {
        const int u = b0 + u0;
        if (u < nb) {
            const float * p  = x_src + (size_t) (u * 32 + l8 * 4);
            uint32_t      bad = 0u;
            const float   x0 = q4_q8_finite_or_zero(p[0], bad);
            const float   x1 = q4_q8_finite_or_zero(p[1], bad);
            const float   x2 = q4_q8_finite_or_zero(p[2], bad);
            const float   x3 = q4_q8_finite_or_zero(p[3], bad);
            float amax = q4_max(q4_max(q4_fabsf(x0), q4_fabsf(x1)), q4_max(q4_fabsf(x2), q4_fabsf(x3)));
            amax       = q4_max(amax, q4_shfl_xor(it, amax, 4));
            amax       = q4_max(amax, q4_shfl_xor(it, amax, 2));
            amax       = q4_max(amax, q4_shfl_xor(it, amax, 1));
            bad       |= (uint32_t) q4_shfl_xor(it, (int) bad, 4);
            bad       |= (uint32_t) q4_shfl_xor(it, (int) bad, 2);
            bad       |= (uint32_t) q4_shfl_xor(it, (int) bad, 1);
            float d = 0.0f, inv = 0.0f;
            q4_q8_block_scale(amax, bad, d, inv);
            const float xv[4] = {x0, x1, x2, x3};
            uint32_t    wh    = 0u;
            Q4_UNROLL
            for (int k = 0; k < 4; ++k) {
                const int q = q4_q8_quant_val(xv[k], amax, d, inv);
                wh |= ((uint32_t) (q & 0xff)) << (8 * k);
            }
            q_dst[8 * u + l8] = (int32_t) wh;
            if (l8 == 0) {
                d_dst[u] = d;
            }
        }
    }
}

// 4-row-per-8-lane-group direct Q6_K burst kernel for DS4 grouped attention output projection wo_a
// (NT=64 -> 8 groups x 4 rows = 32 rows/WG, 0 LDS, 0 barriers).
// Preserves the exact original 8-lane ordered half-0 then half-1 FMA sequence and 8-lane reduction order
// of q4k_ds4_moe_proj_fast_body so default DS4 output is 100% bit-exact vs db250b843.
template <int NT = 64>
Q4_DEV void q4k_ds4_woa_q6k_r4_rdna_body(const q4_item & it, q4_wdesc w, const float * q8_in, float * out,
                                         int32_t OG, int32_t OL, int32_t T, int32_t q8_stride_f) {
    static_assert(NT == 64, "q4k_ds4_woa_q6k_r4_rdna_body: NT must be 64");
    const int gi = it.by();
    const int t  = it.bz();
    if (gi >= OG || t >= T) return;
    const int g8 = it.tid() >> 3;
    const int m  = it.tid() & 7;
    const int r0 = ((NT / 8) * it.bx() + g8) * 4;
    if (r0 >= OL) return;

    const int             n_in   = w.n_in;
    const int             nblk   = n_in >> 8;
    const int             half16 = m >> 2;
    const int             sh_s   = 8 * half16;
    const uint64_t        rb     = w.row_bytes;
    const uint8_t * const base   = w.data + (uint64_t) gi * w.expert_stride;
    const float * const   xr     = q8_in + ((size_t) t * (size_t) OG + (size_t) gi) * (size_t) q8_stride_f;
    const int32_t * const q_in   = reinterpret_cast<const int32_t *>(xr);
    const float * const   ds     = xr + (n_in >> 2);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool live1 = (r0 + 1 < OL);
    const bool live2 = (r0 + 2 < OL);
    const bool live3 = (r0 + 3 < OL);
    const uint64_t r_off0 = (uint64_t) r0 * rb;
    const uint64_t r_off1 = live1 ? (r_off0 + rb) : r_off0;
    const uint64_t r_off2 = live2 ? (r_off0 + 2u * rb) : r_off0;
    const uint64_t r_off3 = live3 ? (r_off0 + 3u * rb) : r_off0;

    for (int blk = 0; blk < nblk; ++blk) {
        const uint64_t boff = (uint64_t) blk * 210u;
        const uint8_t * const b0 = base + r_off0 + boff;
        const uint8_t * const b1 = base + r_off1 + boff;
        const uint8_t * const b2 = base + r_off2 + boff;
        const uint8_t * const b3 = base + r_off3 + boff;

        const float d_0 = q4_f16_to_f32(q4f_gld16_u16(b0 + 208));
        const float d_1 = q4_f16_to_f32(q4f_gld16_u16(b1 + 208));
        const float d_2 = q4_f16_to_f32(q4f_gld16_u16(b2 + 208));
        const float d_3 = q4_f16_to_f32(q4f_gld16_u16(b3 + 208));

        Q4_UNROLL
        for (int h = 0; h < 2; ++h) {
            const int ql0_d = 64 * h + 4 * m;
            const int ql1_d = ql0_d + 32;
            const int qh0_d = 128 + 32 * h + 4 * m;
            const int sc_d  = 192 + 8 * h;

            const uint32_t ql0_0 = q4f_gld32_u16(b0 + ql0_d);
            const uint32_t ql1_0 = q4f_gld32_u16(b0 + ql1_d);
            const uint32_t qh0_0 = q4f_gld32_u16(b0 + qh0_d);
            const uint64_t sc8_0 = q4f_gld64_u16(b0 + sc_d);

            const uint32_t ql0_1 = q4f_gld32_u16(b1 + ql0_d);
            const uint32_t ql1_1 = q4f_gld32_u16(b1 + ql1_d);
            const uint32_t qh0_1 = q4f_gld32_u16(b1 + qh0_d);
            const uint64_t sc8_1 = q4f_gld64_u16(b1 + sc_d);

            const uint32_t ql0_2 = q4f_gld32_u16(b2 + ql0_d);
            const uint32_t ql1_2 = q4f_gld32_u16(b2 + ql1_d);
            const uint32_t qh0_2 = q4f_gld32_u16(b2 + qh0_d);
            const uint64_t sc8_2 = q4f_gld64_u16(b2 + sc_d);

            const uint32_t ql0_3 = q4f_gld32_u16(b3 + ql0_d);
            const uint32_t ql1_3 = q4f_gld32_u16(b3 + ql1_d);
            const uint32_t qh0_3 = q4f_gld32_u16(b3 + qh0_d);
            const uint64_t sc8_3 = q4f_gld64_u16(b3 + sc_d);

            const int ub = 8 * blk + 4 * h;
            const int32_t * const qb = q_in + 8 * ub + m;
            const float * const   db = ds + ub;
            const int q0h = qb[0];
            const int q1h = qb[8];
            const int q2h = qb[16];
            const int q3h = qb[24];
            const int neg0 = -32 * q4_dp4a(0x01010101, q0h, 0);
            const int neg1 = -32 * q4_dp4a(0x01010101, q1h, 0);
            const int neg2 = -32 * q4_dp4a(0x01010101, q2h, 0);
            const int neg3 = -32 * q4_dp4a(0x01010101, q3h, 0);
            const float db0 = db[0], db1 = db[1], db2 = db[2], db3 = db[3];

            auto do_row = [&](int k, float d, uint32_t ql0, uint32_t ql1, uint32_t qh0, uint64_t sc8) {
                const float s0 = d * (float) (int) (int8_t) ((sc8 >> (sh_s + 0)) & 0xffu);
                const float s1 = d * (float) (int) (int8_t) ((sc8 >> (sh_s + 16)) & 0xffu);
                const float s2 = d * (float) (int) (int8_t) ((sc8 >> (sh_s + 32)) & 0xffu);
                const float s3 = d * (float) (int) (int8_t) ((sc8 >> (sh_s + 48)) & 0xffu);
                const int u0 = (int) ((ql0 & 0x0f0f0f0fu) | ((qh0 & 0x03030303u) << 4));
                const int u1 = (int) ((ql1 & 0x0f0f0f0fu) | (((qh0 >> 2) & 0x03030303u) << 4));
                const int u2 = (int) (((ql0 >> 4) & 0x0f0f0f0fu) | (((qh0 >> 4) & 0x03030303u) << 4));
                const int u3 = (int) (((ql1 >> 4) & 0x0f0f0f0fu) | (((qh0 >> 6) & 0x03030303u) << 4));
                const int d0 = q4_dp4a(u0, q0h, neg0);
                const int d1 = q4_dp4a(u1, q1h, neg1);
                const int d2 = q4_dp4a(u2, q2h, neg2);
                const int d3 = q4_dp4a(u3, q3h, neg3);
                acc[k] = q4_fma(db0, s0 * (float) d0, acc[k]);
                acc[k] = q4_fma(db1, s1 * (float) d1, acc[k]);
                acc[k] = q4_fma(db2, s2 * (float) d2, acc[k]);
                acc[k] = q4_fma(db3, s3 * (float) d3, acc[k]);
            };
            do_row(0, d_0, ql0_0, ql1_0, qh0_0, sc8_0);
            do_row(1, d_1, ql0_1, ql1_1, qh0_1, sc8_1);
            do_row(2, d_2, ql0_2, ql1_2, qh0_2, sc8_2);
            do_row(3, d_3, ql0_3, ql1_3, qh0_3, sc8_3);
        }
    }

    float * dst = out + ((size_t) t * (size_t) OG + (size_t) gi) * (size_t) OL;
    Q4_UNROLL
    for (int k = 0; k < 4; ++k) {
        float s8 = acc[k];
        s8 += q4_shfl_xor(it, s8, 4);
        s8 += q4_shfl_xor(it, s8, 2);
        s8 += q4_shfl_xor(it, s8, 1);
        const float v = s8 * w.scale;
        if (m == 0 && (r0 + k < OL)) {
            dst[r0 + k] = v;
        }
    }
}

#endif  // defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
