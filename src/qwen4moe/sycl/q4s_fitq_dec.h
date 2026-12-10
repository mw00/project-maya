// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// sycl/q4s_fitq_dec.h - Fast Intel SYCL decode & verify kernels for FITQ 1.0 (SG=16 and SG=32):
//   1. q4s_fitq_plain8_mv_body<TC>: coalesced 256B/512B plain8 GEMV for unrotated projections (e.g. lm_head),
//      zero barriers, zero SLM, with general packed fallback.
//   2. q4s_fitq_dec_slab128_body<TC>: fused 128-row slab decode/verify for dense and MoE (rot_out == 128, ks == 1):
//      - plain8: 256B/512B coalesced 4-row-per-pass loads (1 barrier total)
//      - packed t3..t6: coalesced 64B Q3 tile loads with select_from_group c0 reuse (2 barriers total)
//      - shared zero-barrier in-subgroup 128-pt output FWHT epilogue (q4s_fitq_epi128_sg)
//      - supports both per-slot MoE and device-grouped verify-window MoE (deduplicates experts across T = 2..8
//        so RAM-held and VRAM experts are read and decoded once per distinct expert in the window).
//   3. q4s_fitq_moe_group_slots_body: 1-WG device mini-grouper (in scratch, zero host sync, skips null CPU-lane experts).
// All launch decisions come from q4_gpu_caps; zero FP64, zero external allocations, bit-identical int32 sums to dp4a.

#pragma once

#include "../gpu/q4_gpu.h"
#include "../gpu/q4k_fitq_canon.h"
#include "../gpu/q4k_fitq_dp4a.h"
#include "../gpu/q4k_fitq_moe_grp.h"
#include "../q4_fitq_scratch.h"
#include "q4s_ctx.h"
#include "q4s_fitq_xmx.h"  // q4s_fitq_epi128_sg

#include <cstddef>
#include <cstdint>

constexpr int q4s_fitq_plain8_mv_nt = 128;
constexpr int q4s_fitq_slab128_nt   = 256;
constexpr int q4s_fitq_moe_grp_nt   = q4k_fitq_moe_grp_nt;
constexpr int q4s_fitq_moe_grp_max  = q4k_fitq_moe_grp_max;

using q4s_fitq_moe_grp = q4k_fitq_moe_grp;

struct q4a_fitq_dec {
    q4a_mm                   mm{};              // mode 0 (dense) descriptor
    q4_wdesc                 w{};               // mode 1 (MoE) weight descriptor
    const int32_t *          xq         = nullptr;
    const float *            x_scale    = nullptr;
    const int32_t *          x_sum      = nullptr;
    const int32_t *          sel        = nullptr;  // mode 1 per-slot expert ids [T][lsel]
    const q4s_fitq_moe_grp * groups     = nullptr;  // mode 1 device-grouped verify window (optional)
    const int32_t *          groups_cnt = nullptr;  // [1] active group count
    float *                  y_moe      = nullptr;  // mode 1 output buffer
    int32_t                  ldy_moe    = 0;
    int32_t                  t_off      = 0;
    int32_t                  t_count    = 0;
    int32_t                  k_il       = 1;
    int32_t                  lsel       = 0;
    int32_t                  mode       = 0;  // 0 = dense, 1 = MoE
    int32_t                  shared_x   = 0;  // mode 1: 1 when experts share one rotated input per token
    int32_t *                sk_acc     = nullptr;  // self-zeroing split-K int32 accumulators [cap_slabs * max_tc * 128]
    uint32_t *               sk_cnt     = nullptr;  // self-zeroing split-K done counters [cap_slabs]
    int32_t                  ks         = 1;        // split-K slices (>= 1; gz = ks when > 1)
};

inline size_t q4s_fitq_dec_slab128_lds(int32_t tc) {
    // s_dot[tc][128] + s_tmp[tc][128] int32 (at most 8192 B for tc=8)
    return 2u * q4k_fitq_align16((size_t) tc * 128u * sizeof(int32_t));
}

// Decide whether to use fused ks=1 slab128 decode from q4_gpu_caps::n_cu and shape.
// Requires >= 2 WGs per compute unit so narrow shapes (e.g. out_proj/z_proj on high-CU cards) keep split-K occupancy.
inline bool q4s_fitq_use_slab128(int32_t N, int32_t n_slots, int32_t rot_out, const q4_gpu_caps * caps) {
    if (rot_out != 128 || (N & 127) != 0 || n_slots <= 0) {
        return false;
    }
    const int     eff_cu = q4_fitq_eff_cu(caps);
    const int64_t ctas   = (int64_t) (N / 128) * (int64_t) n_slots;
    return ctas >= (int64_t) eff_cu * 2;
}

// Sub-group coalesced row-4 decoder for Q3 codes (4, 5, 6), works for both Q4_SYCL_SG == 16 and Q4_SYCL_SG == 32.
// For SG=16: all 16 lanes share one 16x16 tile (rr = lane 0..15).
// For SG=32: lanes 0..15 (kh=0) share one tile, lanes 16..31 (kh=1) share another.
template <int CODE>
inline void q4s_fitq_dec_decode_row4(const sycl::sub_group & sg, const uint32_t * w, int32_t rr, int32_t kh,
                                     uint32_t & q0, uint32_t & q1, uint32_t & q2, uint32_t & q3) {
    if constexpr (CODE == 4 || CODE == 5 || CODE == 6) {
        const uint32_t c1     = w[rr];
        const uint32_t src_ln = (Q4_SYCL_SG == 32) ? (uint32_t) ((kh << 4) | ((rr - 1) & 15))
                                                   : (uint32_t) ((rr - 1) & 15);
        const uint32_t c0     = sycl::select_from_group(sg, c1, src_ln);
        const uint32_t x0     = (c0 << 8) | (c1 >> 24);
        const uint32_t x1     = (c0 << 16) | (c1 >> 16);
        const uint32_t x2     = (c0 << 24) | (c1 >> 8);
        const uint32_t x3     = c1;

        const uint32_t a0 = x0 * 0xA4B0A0D3u, b0 = x0 * 0xCA260199u;
        const uint32_t a1 = x1 * 0x56A38BFBu, b1 = x1 * 0xE0A3BAE7u;
        const uint32_t a2 = x2 * 0x67BC822Du, b2 = x2 * 0x30541CA5u;
        const uint32_t a3 = x3 * 0xED744423u, b3 = x3 * 0x6764AA37u;

        const uint32_t cv0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4) & 0x0F0F0F0Fu) + (b0 & 0x0F0F0F0Fu);
        const uint32_t cv1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4) & 0x0F0F0F0Fu) + (b1 & 0x0F0F0F0Fu);
        const uint32_t cv2 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4) & 0x0F0F0F0Fu) + (b2 & 0x0F0F0F0Fu);
        const uint32_t cv3 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4) & 0x0F0F0F0Fu) + (b3 & 0x0F0F0F0Fu);

        if constexpr (CODE == 4) {
            const uint32_t f = w[16 + rr];
            q0               = cv0 + 4u * (f & 0x03030303u);
            q1               = cv1 + 4u * ((f >> 2) & 0x03030303u);
            q2               = cv2 + 4u * ((f >> 4) & 0x03030303u);
            q3               = cv3 + 4u * ((f >> 6) & 0x03030303u);
        } else if constexpr (CODE == 5) {
            const uint32_t * wf = w + 16 + 3 * (rr >> 1);
            uint32_t         f0, f1, f2, f3;
            if ((rr & 1) == 0) {
                const uint32_t u0 = wf[0];
                const uint32_t u1 = wf[1];
                f0                = u0 & 0x07070707u;
                f1                = (u0 >> 3) & 0x07070707u;
                f2                = u1 & 0x07070707u;
                f3                = (u1 >> 3) & 0x07070707u;
            } else {
                const uint32_t u0 = wf[0];
                const uint32_t u1 = wf[1];
                const uint32_t u2 = wf[2];
                f0                = u2 & 0x07070707u;
                f1                = (u2 >> 3) & 0x07070707u;
                f2                = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                f3                = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            }
            q0 = 4u * cv0 + 7u * f0;
            q1 = 4u * cv1 + 7u * f1;
            q2 = 4u * cv2 + 7u * f2;
            q3 = 4u * cv3 + 7u * f3;
        } else {
            const uint32_t u0 = w[16 + (rr << 1)];
            const uint32_t u1 = w[16 + (rr << 1) + 1];
            q0                = 4u * cv0 + 3u * (u0 & 0x0F0F0F0Fu);
            q1                = 4u * cv1 + 3u * ((u0 >> 4) & 0x0F0F0F0Fu);
            q2                = 4u * cv2 + 3u * (u1 & 0x0F0F0F0Fu);
            q3                = 4u * cv3 + 3u * ((u1 >> 4) & 0x0F0F0F0Fu);
        }
    } else {
        (void) sg;
        (void) kh;
        q4k_fitq_decode_row4<CODE>(w, rr, q0, q1, q2, q3);
    }
}

// 1-WG deterministic device mini-grouper for MoE verify windows (slots <= 64).
// Groups resident GPU experts (skips experts[e] == nullptr computed on the CPU lane) so duplicate experts across
// T = 2..8 tokens are fetched over PCIe / VRAM and decoded once per unique expert.
inline void q4s_fitq_moe_group_slots_body(const q4_item & it, const q4a_fitq_moe_grp & a) {
    if (it.tid() != 0) {
        return;
    }
    const int32_t slots   = a.tn * a.k_il;
    const int32_t max_grp = (a.max_grp > 0 && a.max_grp <= 8) ? a.max_grp : 8;
    int32_t       ng      = 0;
    for (int32_t s = 0; s < slots; ++s) {
        const int32_t lt = s / a.k_il;
        const int32_t j  = s - lt * a.k_il;
        const int32_t e  = a.sel[(int64_t) (a.t_off + lt) * a.lsel + j];
        if (e < 0 || a.experts == nullptr || a.experts[e] == nullptr) {
            continue;
        }
        int32_t found = -1;
        for (int32_t g = 0; g < ng; ++g) {
            if (a.groups[g].expert == e && a.groups[g].count < max_grp) {
                found = g;
                break;
            }
        }
        if (found >= 0) {
            const int32_t idx        = a.groups[found].count;
            a.groups[found].slots[idx] = s;
            a.groups[found].count    = idx + 1;
        } else if (ng < q4s_fitq_moe_grp_max) {
            a.groups[ng].expert   = e;
            a.groups[ng].count    = 1;
            a.groups[ng].slots[0] = s;
            ++ng;
        }
    }
    a.groups_cnt[0] = ng;
}

// Coalesced 256B/512B plain8 GEMV for rot_out <= 1 (e.g. lm_head), zero barriers, zero SLM.
// Grid: (ceil(N / (128 / Q4_SYCL_SG)), ceil(t_count / TC), 1), NT = 128.
template <int TC>
inline void q4s_fitq_plain8_mv_body(const q4_item & it, const q4a_fitq_dec & a) {
    constexpr int rows_per_wg = q4s_fitq_plain8_mv_nt / Q4_SYCL_SG;
    const int32_t N           = a.mm.w.n_out;
    const int32_t K           = a.mm.w.n_in;
    const int32_t sgi         = q4_warp_id(it);
    const int32_t ln          = (int32_t) q4_lane(it);
    const int32_t gr          = it.bx() * rows_per_wg + sgi;
    const int32_t t_local0    = it.by() * TC;
    if (gr >= N || t_local0 >= a.t_count || a.mm.w.data == nullptr) {
        return;
    }
    const int32_t            tn   = (a.t_count - t_local0) < TC ? (a.t_count - t_local0) : TC;
    const uint8_t * const    base = a.mm.w.data;
    const q4_fitq_slice_desc d    = a.mm.w.fitq[0];

    const int32_t log_blk = (d.row_block > 0) ? (gr / d.row_block) : 0;
    const int32_t raw_blk = (d.rows_map != nullptr) ? d.rows_map[log_blk] : log_blk;
    const int32_t raw_r   = (d.row_block > 0) ? (raw_blk * d.row_block + (gr - log_blk * d.row_block)) : gr;
    const int32_t k4      = K >> 2;
    const int32_t * const xq_base = a.xq + (int64_t) t_local0 * k4;

    int32_t acc[TC];
    Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
        acc[ti] = 0;
    }

    if (d.code < 0) {
        const uint8_t * const row_ptr = base + d.off_streams + (uint64_t) raw_r * (uint64_t) K;
        constexpr int32_t     step_b  = Q4_SYCL_SG << 4;
        int32_t               k_b     = ln << 4;
        if constexpr (TC <= 4 && Q4_SYCL_SG == 16) {
            for (; k_b + step_b < K; k_b += 2 * step_b) {
                const sycl::uint4 qv0  = *reinterpret_cast<const sycl::uint4 *>(row_ptr + k_b);
                const sycl::uint4 qv1  = *reinterpret_cast<const sycl::uint4 *>(row_ptr + k_b + step_b);
                const int32_t     w0   = (int32_t) (qv0.x() ^ 0x80808080u);
                const int32_t     w1   = (int32_t) (qv0.y() ^ 0x80808080u);
                const int32_t     w2   = (int32_t) (qv0.z() ^ 0x80808080u);
                const int32_t     w3   = (int32_t) (qv0.w() ^ 0x80808080u);
                const int32_t     w4   = (int32_t) (qv1.x() ^ 0x80808080u);
                const int32_t     w5   = (int32_t) (qv1.y() ^ 0x80808080u);
                const int32_t     w6   = (int32_t) (qv1.z() ^ 0x80808080u);
                const int32_t     w7   = (int32_t) (qv1.w() ^ 0x80808080u);
                const int32_t     k4_0 = k_b >> 2;
                const int32_t     k4_1 = (k_b + step_b) >> 2;
                Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                    if (ti < tn) {
                        const sycl::int4 xv0 =
                            *reinterpret_cast<const sycl::int4 *>(xq_base + (int64_t) ti * k4 + k4_0);
                        const sycl::int4 xv1 =
                            *reinterpret_cast<const sycl::int4 *>(xq_base + (int64_t) ti * k4 + k4_1);
                        int32_t s = acc[ti];
                        s         = q4_dp4a(w0, xv0.x(), s);
                        s         = q4_dp4a(w1, xv0.y(), s);
                        s         = q4_dp4a(w2, xv0.z(), s);
                        s         = q4_dp4a(w3, xv0.w(), s);
                        s         = q4_dp4a(w4, xv1.x(), s);
                        s         = q4_dp4a(w5, xv1.y(), s);
                        s         = q4_dp4a(w6, xv1.z(), s);
                        s         = q4_dp4a(w7, xv1.w(), s);
                        acc[ti]   = s;
                    }
                }
            }
        }
        for (; k_b < K; k_b += step_b) {
            const sycl::uint4 qv   = *reinterpret_cast<const sycl::uint4 *>(row_ptr + k_b);
            const int32_t     w0   = (int32_t) (qv.x() ^ 0x80808080u);
            const int32_t     w1   = (int32_t) (qv.y() ^ 0x80808080u);
            const int32_t     w2   = (int32_t) (qv.z() ^ 0x80808080u);
            const int32_t     w3   = (int32_t) (qv.w() ^ 0x80808080u);
            const int32_t     k4_0 = k_b >> 2;
            Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                if (ti < tn) {
                    const sycl::int4 xv = *reinterpret_cast<const sycl::int4 *>(xq_base + (int64_t) ti * k4 + k4_0);
                    int32_t          s  = acc[ti];
                    s                   = q4_dp4a(w0, xv.x(), s);
                    s                   = q4_dp4a(w1, xv.y(), s);
                    s                   = q4_dp4a(w2, xv.z(), s);
                    s                   = q4_dp4a(w3, xv.w(), s);
                    acc[ti]             = s;
                }
            }
        }
    } else {
        const int32_t         n_kt    = K >> 4;
        const int32_t         tb      = q4k_fitq_tile_words(d.code) * 4;
        const int32_t         raw_rt  = raw_r >> 4;
        const int32_t         rr      = raw_r & 15;
        const uint8_t * const streams = base + d.off_streams + (uint64_t) raw_rt * (uint64_t) n_kt * (uint64_t) tb;
        for (int32_t kt = ln; kt < n_kt; kt += Q4_SYCL_SG) {
            const uint32_t * tw = reinterpret_cast<const uint32_t *>(streams + (uint64_t) kt * (uint64_t) tb);
            const int32_t    t0 = rr << 2;
            const int32_t    w0 = (int32_t) (q4k_fitq_decode_step(d.code, tw, t0 + 0) ^ 0x80808080u);
            const int32_t    w1 = (int32_t) (q4k_fitq_decode_step(d.code, tw, t0 + 1) ^ 0x80808080u);
            const int32_t    w2 = (int32_t) (q4k_fitq_decode_step(d.code, tw, t0 + 2) ^ 0x80808080u);
            const int32_t    w3 = (int32_t) (q4k_fitq_decode_step(d.code, tw, t0 + 3) ^ 0x80808080u);
            const int32_t    k4_0 = kt << 2;
            Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                if (ti < tn) {
                    const sycl::int4 xv = *reinterpret_cast<const sycl::int4 *>(xq_base + (int64_t) ti * k4 + k4_0);
                    int32_t          s  = acc[ti];
                    s                   = q4_dp4a(w0, xv.x(), s);
                    s                   = q4_dp4a(w1, xv.y(), s);
                    s                   = q4_dp4a(w2, xv.z(), s);
                    s                   = q4_dp4a(w3, xv.w(), s);
                    acc[ti]             = s;
                }
            }
        }
    }

    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const bool             is_plain  = (d.code < 0);
    const float            centre_s8 = (is_plain ? 128.0f : ((float) d.centre256 * (1.0f / 256.0f))) - 128.0f;
    const float            unit      = is_plain ? 1.0f : d.unit;
    const float            sr        = ln == 0 ? q4_f16_to_f32(s_row_ptr[raw_r]) : 0.0f;

    Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
        if (ti < tn) {
            int32_t dot = acc[ti];
            Q4_UNROLL for (int off = Q4_SYCL_SG >> 1; off > 0; off >>= 1) {
                dot += q4_shfl_xor(it, dot, off);
            }
            if (ln == 0) {
                const int32_t rid = t_local0 + ti;
                const float   val = ((float) dot - centre_s8 * (float) a.x_sum[rid]) * (unit * a.x_scale[rid] * sr);
                q4k_fitq_store_epi(a.mm, gr, a.t_off + rid, val);
            }
        }
    }
}

template <int TC, int CODE>
inline void q4s_fitq_dec_packed_kloop(const sycl::sub_group & sg, const uint8_t * streams, int32_t tb, int32_t rr,
                                      int32_t kh, int32_t kt_lo, int32_t kt_hi, const int32_t * xq, int32_t k4,
                                      const int32_t x_rids[TC], int32_t tc_n, int32_t rt_code, int32_t acc[TC]) {
    for (int32_t kt = kt_lo + kh; kt < kt_hi; kt += 2) {
        const uint32_t * tw = reinterpret_cast<const uint32_t *>(streams + (uint64_t) kt * (uint64_t) tb);
        uint32_t         q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
        if constexpr (CODE >= 0) {
            q4s_fitq_dec_decode_row4<CODE>(sg, tw, rr, kh, q0, q1, q2, q3);
        } else {
            const int32_t t0 = rr << 2;
            q0               = q4k_fitq_decode_step((int8_t) rt_code, tw, t0 + 0);
            q1               = q4k_fitq_decode_step((int8_t) rt_code, tw, t0 + 1);
            q2               = q4k_fitq_decode_step((int8_t) rt_code, tw, t0 + 2);
            q3               = q4k_fitq_decode_step((int8_t) rt_code, tw, t0 + 3);
        }
        const int32_t w0   = (int32_t) (q0 ^ 0x80808080u);
        const int32_t w1   = (int32_t) (q1 ^ 0x80808080u);
        const int32_t w2   = (int32_t) (q2 ^ 0x80808080u);
        const int32_t w3   = (int32_t) (q3 ^ 0x80808080u);
        const int32_t k4_0 = kt << 2;
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            if (ti < tc_n) {
                const sycl::int4 xv = *reinterpret_cast<const sycl::int4 *>(xq + (int64_t) x_rids[ti] * k4 + k4_0);
                int32_t          s  = acc[ti];
                s                   = q4_dp4a(w0, xv.x(), s);
                s                   = q4_dp4a(w1, xv.y(), s);
                s                   = q4_dp4a(w2, xv.z(), s);
                s                   = q4_dp4a(w3, xv.w(), s);
                acc[ti]             = s;
            }
        }
    }
}

// Fused 128-row slab decode/verify kernel (rot_out == 128, N % 128 == 0, ks == 1) for dense and MoE.
// Grid:
//   mode 0 (dense):  (N / 128, ceil(t_count / TC), 1)
//   mode 1 (MoE):    (N / 128, slots, 1)  [both per-slot and device-grouped verify windows]
template <int TC>
inline void q4s_fitq_dec_slab128_body(const q4_item & it, unsigned char * lds, const q4a_fitq_dec & a) {
    constexpr int R_PER_LANE = 128 / Q4_SYCL_SG;  // 8 on SG=16, 4 on SG=32
    constexpr int N_SGS      = q4s_fitq_slab128_nt / Q4_SYCL_SG;

    const int32_t tid    = it.tid();
    const int32_t sgi    = q4_warp_id(it);
    const int32_t ln     = (int32_t) q4_lane(it);
    const int32_t log_r0 = it.bx() * 128;

    int32_t            N    = 0;
    int32_t            K    = 0;
    int32_t            tc_n = 0;
    bool               use_mm_epi = true;
    const uint8_t *    base = nullptr;
    q4_fitq_slice_desc d{};
    int32_t            x_rids[TC];
    int32_t            out_cols[TC];
    Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
        x_rids[ti]   = 0;
        out_cols[ti] = 0;
    }

    if (a.mode == 0) {
        N = a.mm.w.n_out;
        K = a.mm.w.n_in;
        const int32_t t_local0 = it.by() * TC;
        if (log_r0 >= N || t_local0 >= a.t_count || a.mm.w.data == nullptr) {
            return;
        }
        base       = a.mm.w.data;
        d          = a.mm.w.fitq[0];
        tc_n       = (a.t_count - t_local0) < TC ? (a.t_count - t_local0) : TC;
        use_mm_epi = true;
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            if (ti < tc_n) {
                x_rids[ti]   = t_local0 + ti;
                out_cols[ti] = a.t_off + t_local0 + ti;
            }
        }
    } else if (a.groups != nullptr) {
        N = a.w.n_out;
        K = a.w.n_in;
        const int32_t g = it.by();
        if (log_r0 >= N || g >= a.groups_cnt[0]) {
            return;
        }
        const q4s_fitq_moe_grp grp = a.groups[g];
        if (grp.expert < 0 || grp.count <= 0 || a.w.experts == nullptr) {
            return;
        }
        base = a.w.experts[grp.expert];
        if (base == nullptr) {
            return;
        }
        d          = a.w.fitq[grp.expert];
        tc_n       = grp.count < TC ? grp.count : TC;
        use_mm_epi = false;
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            if (ti < tc_n) {
                const int32_t sl = grp.slots[ti];
                out_cols[ti]     = sl;
                x_rids[ti]       = a.shared_x != 0 ? (sl / a.k_il) : sl;
            }
        }
    } else {
        N = a.w.n_out;
        K = a.w.n_in;
        const int32_t slot = it.by();
        if (log_r0 >= N || slot >= a.t_count * a.k_il) {
            return;
        }
        const int32_t lt = slot / a.k_il;
        const int32_t j  = slot - lt * a.k_il;
        const int32_t e  = a.sel[(int64_t) (a.t_off + lt) * a.lsel + j];
        if (e < 0 || a.w.experts == nullptr) {
            return;
        }
        base = a.w.experts[e];
        if (base == nullptr) {
            return;
        }
        d           = a.w.fitq[e];
        tc_n        = 1;
        use_mm_epi  = false;
        x_rids[0]   = a.shared_x != 0 ? lt : slot;
        out_cols[0] = slot;
    }

    auto map_row = [&](int32_t gr) -> int32_t {
        const int32_t lb = (d.row_block > 0) ? (gr / d.row_block) : 0;
        const int32_t rb = (d.rows_map != nullptr) ? d.rows_map[lb] : lb;
        return (d.row_block > 0) ? (rb * d.row_block + (gr - lb * d.row_block)) : gr;
    };

    int32_t * const s_dot = q4_lds_take<int32_t>(lds, (size_t) TC * 128u);
    int32_t * const s_tmp = q4_lds_take<int32_t>(lds, (size_t) TC * 128u);
    const int32_t   k4    = K >> 2;

    if (d.code < 0) {
        // Coalesced 256B/512B plain8 slab128: each SG owns R_SG = 128 / N_SGS rows in chunks of 4 rows (4x xq reuse)
        constexpr int     R_SG     = 128 / N_SGS;  // 8 on SG=16, 16 on SG=32
        constexpr int32_t step_b   = Q4_SYCL_SG << 4;
        const int32_t     n_chunks = (K + step_b - 1) / step_b;
        const int32_t     c_lo     = (a.ks > 1) ? (n_chunks * it.bz()) / a.ks : 0;
        const int32_t     c_hi     = (a.ks > 1) ? (n_chunks * (it.bz() + 1)) / a.ks : n_chunks;
        const int32_t     r_start  = sgi * R_SG;
        for (int32_t h = 0; h < R_SG; h += 4) {
            const uint8_t * rp[4];
            Q4_UNROLL for (int p = 0; p < 4; ++p) {
                const int32_t raw_r = map_row(log_r0 + r_start + h + p);
                rp[p]               = base + d.off_streams + (uint64_t) raw_r * (uint64_t) K;
            }
            int32_t acc[4][TC];
            Q4_UNROLL for (int p = 0; p < 4; ++p) {
                Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                    acc[p][ti] = 0;
                }
            }
            for (int32_t ci = c_lo; ci < c_hi; ++ci) {
                const int32_t k_b = ci * step_b + (ln << 4);
                if (k_b >= K) {
                    continue;
                }
                const int32_t k4_0 = k_b >> 2;
                sycl::int4    xv[TC];
                Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                    if (ti < tc_n) {
                        xv[ti] = *reinterpret_cast<const sycl::int4 *>(a.xq + (int64_t) x_rids[ti] * k4 + k4_0);
                    }
                }
                Q4_UNROLL for (int p = 0; p < 4; ++p) {
                    const sycl::uint4 qv = *reinterpret_cast<const sycl::uint4 *>(rp[p] + k_b);
                    const int32_t     w0 = (int32_t) (qv.x() ^ 0x80808080u);
                    const int32_t     w1 = (int32_t) (qv.y() ^ 0x80808080u);
                    const int32_t     w2 = (int32_t) (qv.z() ^ 0x80808080u);
                    const int32_t     w3 = (int32_t) (qv.w() ^ 0x80808080u);
                    Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                        if (ti < tc_n) {
                            int32_t s  = acc[p][ti];
                            s          = q4_dp4a(w0, xv[ti].x(), s);
                            s          = q4_dp4a(w1, xv[ti].y(), s);
                            s          = q4_dp4a(w2, xv[ti].z(), s);
                            s          = q4_dp4a(w3, xv[ti].w(), s);
                            acc[p][ti] = s;
                        }
                    }
                }
            }
            Q4_UNROLL for (int p = 0; p < 4; ++p) {
                Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                    if (ti < tc_n) {
                        int32_t dot = acc[p][ti];
                        Q4_UNROLL for (int off = Q4_SYCL_SG >> 1; off > 0; off >>= 1) {
                            dot += q4_shfl_xor(it, dot, off);
                        }
                        if (ln == 0) {
                            s_dot[ti * 128 + r_start + h + p] = dot;
                        }
                    }
                }
            }
        }
        q4_sync(it);
    } else {
        // Packed trellis codes: 8 strips x 2 K-halves x 16 rows = 256 threads
        const int32_t         strip   = tid >> 5;       // 0..7
        const int32_t         kh      = (tid >> 4) & 1; // 0..1
        const int32_t         rr      = tid & 15;       // 0..15
        const int32_t         raw_rt  = map_row(log_r0 + strip * 16) >> 4;
        const int32_t         n_kt    = K >> 4;
        const int32_t         kt_lo   = (a.ks > 1) ? (n_kt * it.bz()) / a.ks : 0;
        const int32_t         kt_hi   = (a.ks > 1) ? (n_kt * (it.bz() + 1)) / a.ks : n_kt;
        const int32_t         tb      = q4k_fitq_tile_words(d.code) * 4;
        const uint8_t * const streams = base + d.off_streams + (uint64_t) raw_rt * (uint64_t) n_kt * (uint64_t) tb;
        const sycl::sub_group sg      = it.ndi.get_sub_group();

        int32_t acc[TC];
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            acc[ti] = 0;
        }
        switch (d.code) {
            case 4:
                q4s_fitq_dec_packed_kloop<TC, 4>(sg, streams, tb, rr, kh, kt_lo, kt_hi, a.xq, k4, x_rids, tc_n, d.code,
                                                 acc);
                break;
            case 5:
                q4s_fitq_dec_packed_kloop<TC, 5>(sg, streams, tb, rr, kh, kt_lo, kt_hi, a.xq, k4, x_rids, tc_n, d.code,
                                                 acc);
                break;
            case 6:
                q4s_fitq_dec_packed_kloop<TC, 6>(sg, streams, tb, rr, kh, kt_lo, kt_hi, a.xq, k4, x_rids, tc_n, d.code,
                                                 acc);
                break;
            case 3:
                q4s_fitq_dec_packed_kloop<TC, 3>(sg, streams, tb, rr, kh, kt_lo, kt_hi, a.xq, k4, x_rids, tc_n, d.code,
                                                 acc);
                break;
            default:
                q4s_fitq_dec_packed_kloop<TC, -1>(sg, streams, tb, rr, kh, kt_lo, kt_hi, a.xq, k4, x_rids, tc_n, d.code,
                                                  acc);
                break;
        }

        const int32_t r_idx = strip * 16 + rr;
        if (kh == 1) {
            Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                if (ti < tc_n) {
                    s_tmp[ti * 128 + r_idx] = acc[ti];
                }
            }
        }
        q4_sync(it);
        if (kh == 0) {
            Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                if (ti < tc_n) {
                    s_dot[ti * 128 + r_idx] = acc[ti] + s_tmp[ti * 128 + r_idx];
                }
            }
        }
        q4_sync(it);
    }

    // Self-zeroing atomic split-K reduction when ks > 1 (last K-slice runs fused 128-pt FWHT epilogue)
    if (a.ks > 1) {
        const int32_t   slab_id = it.by() * (N / 128) + it.bx();
        int32_t * const g_acc   = a.sk_acc + (size_t) slab_id * (size_t) TC * 128u;
        if (tid < 128) {
            Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                if (ti < tc_n) {
                    sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                     sycl::access::address_space::global_space>
                        aref(g_acc[ti * 128 + tid]);
                    aref.fetch_add(s_dot[ti * 128 + tid]);
                }
            }
        }
        q4_sync(it);
        sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::device);
        if (tid == 0) {
            sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>
                cref(a.sk_cnt[slab_id]);
            const uint32_t prev = cref.fetch_add(1u);
            s_tmp[0]            = (prev + 1u == (uint32_t) a.ks) ? 1 : 0;
        }
        q4_sync(it);
        if (s_tmp[0] == 0) {
            return;
        }
        sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
        if (tid < 128) {
            Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                if (ti < tc_n) {
                    s_dot[ti * 128 + tid] = g_acc[ti * 128 + tid];
                    g_acc[ti * 128 + tid] = 0;
                }
            }
        }
        if (tid == 0) {
            a.sk_cnt[slab_id] = 0u;
        }
        q4_sync(it);
    }

    // Fused zero-barrier in-subgroup 128-pt output FWHT epilogue (parallel across all tc_n <= 8 tokens/slots!)
    if (sgi < tc_n) {
        const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
        const uint32_t * const out_signs =
            d.off_out_signs != UINT64_MAX ? reinterpret_cast<const uint32_t *>(base + d.off_out_signs) : nullptr;
        const int32_t r_base = ln * R_PER_LANE;
        const int32_t raw_r  = map_row(log_r0 + r_base);
        float         sr[R_PER_LANE];
        Q4_UNROLL for (int k = 0; k < R_PER_LANE; ++k) {
            sr[k] = q4_f16_to_f32(s_row_ptr[raw_r + k]);
        }
        const uint32_t sign_mask = (R_PER_LANE == 8) ? 0xFFu : 0xFu;
        const uint32_t sign_bits =
            (out_signs != nullptr) ? ((out_signs[raw_r >> 5] >> (raw_r & 31)) & sign_mask) : 0u;

        int32_t dot[R_PER_LANE];
        const int32_t * src = s_dot + sgi * 128 + r_base;
        Q4_UNROLL for (int k = 0; k < R_PER_LANE; ++k) {
            dot[k] = src[k];
        }
        const bool    is_plain  = (d.code < 0);
        const float   centre_s8 = (is_plain ? 128.0f : ((float) d.centre256 * (1.0f / 256.0f))) - 128.0f;
        const float   unit      = is_plain ? 1.0f : d.unit;
        const int32_t xrid      = x_rids[sgi];
        q4s_fitq_epi128_sg<R_PER_LANE>(it, dot, sr, sign_bits, centre_s8, unit, a.x_scale[xrid], (float) a.x_sum[xrid],
                                       log_r0, r_base, N, out_cols[sgi], xrid, true, true, use_mm_epi, a.mm, a.y_moe,
                                       a.ldy_moe, nullptr);
    }
}

// ============================================================================================================
// In-place 4-bit bit-plane plain8 output head (rot_out <= 1) + 2-stage Cauchy-Schwarz greedy argmax (SYCL).
// Reuses q4_dev_weights.cpp's [hi_plane (N*K/2) | lo_plane (N*K/2)] split (zero extra VRAM):
//   - Path A (plain8_bp4_full): exact full logits, 0-ULP bit-identical to plain8_mv (sampled/KLD/PPL/MTP/T>16).
//   - Path B (bp4_prep -> bp4_stage1 -> bp4_seed -> bp4_stage2 -> bp4_fin): reads only hi_plane (half DRAM) +
//     exact lo_plane for Cauchy-Schwarz survivors (~0.01-0.08% of vocab), 100% exact greedy argmax.
// Works for both Q4_SYCL_SG == 16 and Q4_SYCL_SG == 32, zero FP64.
// ============================================================================================================

constexpr int32_t q4s_bp4_max_t = 16;
constexpr int     q4s_bp4_nt    = 256;

struct q4s_bp4_ctrl {
    int32_t  out_argmax[q4s_bp4_max_t];  // offset 0: final argmax token id per output row (-1: non-finite/fallback)
    float    x_norm2[q4s_bp4_max_t];
    float    thresh[q4s_bp4_max_t];
    uint32_t non_finite[q4s_bp4_max_t];
    uint64_t best_seed[q4s_bp4_max_t];
    uint64_t best_exact[q4s_bp4_max_t];
};

static_assert(sizeof(q4s_bp4_ctrl) <= 512, "q4s_bp4_ctrl must fit in 512 bytes");
static_assert(offsetof(q4s_bp4_ctrl, out_argmax) == 0, "q4s_bp4_ctrl::out_argmax must be at offset 0");

struct q4a_fitq_sycl_bp4 {
    q4a_mm          mm{};
    const int32_t * xq         = nullptr;
    const float *   x_scale    = nullptr;
    const int32_t * x_sum      = nullptr;
    int32_t *       dot_hi_buf = nullptr;  // aliases mm.y (f.logits) in argmax mode
    q4s_bp4_ctrl *  ctrl       = nullptr;
    int32_t         t_off      = 0;
    int32_t         t_count    = 0;
    int32_t         full_n_out = 0;        // full matrix N (used for lo_plane offset even when mm.w.n_out < N)
    float           max_lo_n2  = 0.0f;     // max_r ||lo_r - 7.5||_2 + 0.5
};

inline int32_t q4s_bp4_dp32(sycl::uint4 pv, sycl::int4 x0, sycl::int4 x1, int32_t acc) {
    acc = q4_dp4a((int32_t) (pv.x() & 0x0f0f0f0fu), x0.x(), acc);
    acc = q4_dp4a((int32_t) ((pv.x() >> 4) & 0x0f0f0f0fu), x0.y(), acc);
    acc = q4_dp4a((int32_t) (pv.y() & 0x0f0f0f0fu), x0.z(), acc);
    acc = q4_dp4a((int32_t) ((pv.y() >> 4) & 0x0f0f0f0fu), x0.w(), acc);
    acc = q4_dp4a((int32_t) (pv.z() & 0x0f0f0f0fu), x1.x(), acc);
    acc = q4_dp4a((int32_t) ((pv.z() >> 4) & 0x0f0f0f0fu), x1.y(), acc);
    acc = q4_dp4a((int32_t) (pv.w() & 0x0f0f0f0fu), x1.z(), acc);
    acc = q4_dp4a((int32_t) ((pv.w() >> 4) & 0x0f0f0f0fu), x1.w(), acc);
    return acc;
}

inline uint64_t q4s_bp4_pack(float v, int32_t r) {
    if (v == 0.0f) {
        v = 0.0f;  // canonicalize -0.0f to +0.0f so ties follow lowest row id
    }
    const uint32_t u   = sycl::bit_cast<uint32_t>(v);
    const uint32_t ord = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((uint64_t) ord << 32) | (uint64_t) (0xFFFFFFFFu - (uint32_t) r);
}

inline void q4s_bp4_atomic_or_u32(uint32_t * p, uint32_t v) {
    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>(*p)
        .fetch_or(v);
}

inline void q4s_bp4_atomic_max_u64(uint64_t * p, uint64_t v) {
    sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                     sycl::access::address_space::global_space>(*p)
        .fetch_max(v);
}

// Path A: Exact full logits from [hi_plane | lo_plane] (0-ULP bit-identical to plain8_mv).
// Grid: (ceil(N / (256 / Q4_SYCL_SG)), ceil(t_count / TC), 1), NT = 256.
template <int TC>
inline void q4s_fitq_plain8_bp4_full_body(const q4_item & it, const q4a_fitq_sycl_bp4 & a) {
    constexpr int rows_per_wg = q4s_bp4_nt / Q4_SYCL_SG;
    const int32_t N           = a.mm.w.n_out;
    const int32_t K           = a.mm.w.n_in;
    const int32_t sgi         = q4_warp_id(it);
    const int32_t ln          = (int32_t) q4_lane(it);
    const int32_t log_r       = it.bx() * rows_per_wg + sgi;
    const int32_t local_t0    = it.by() * TC;
    if (log_r >= N || local_t0 >= a.t_count || a.mm.w.data == nullptr) {
        return;
    }
    const uint8_t * const    base     = a.mm.w.data;
    const q4_fitq_slice_desc d        = a.mm.w.fitq[0];
    const int32_t            tc_n     = (a.t_count - local_t0) < TC ? (a.t_count - local_t0) : TC;
    const int32_t            k4_n     = K >> 2;
    const int32_t            u4_n     = K >> 5;
    const uint64_t           row_half = (uint64_t) (K >> 1);
    const uint8_t * const    hi_row   = base + d.off_streams + (uint64_t) log_r * row_half;
    const uint8_t * const    lo_row =
        base + d.off_streams + (uint64_t) a.full_n_out * row_half + (uint64_t) log_r * row_half;
    const int32_t * const xq_base = a.xq + (int64_t) local_t0 * k4_n;

    int32_t acc_hi[TC];
    int32_t acc_lo[TC];
    Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
        acc_hi[ti] = 0;
        acc_lo[ti] = 0;
    }
    for (int32_t u4 = ln; u4 < u4_n; u4 += Q4_SYCL_SG) {
        const sycl::uint4 hv = *reinterpret_cast<const sycl::uint4 *>(hi_row + (uint64_t) u4 * 16ull);
        const sycl::uint4 lv = *reinterpret_cast<const sycl::uint4 *>(lo_row + (uint64_t) u4 * 16ull);
        const int32_t     k4 = u4 << 3;
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            if (ti < tc_n) {
                const sycl::int4 x0 = *reinterpret_cast<const sycl::int4 *>(xq_base + (int64_t) ti * k4_n + k4);
                const sycl::int4 x1 = *reinterpret_cast<const sycl::int4 *>(xq_base + (int64_t) ti * k4_n + k4 + 4);
                acc_hi[ti]          = q4s_bp4_dp32(hv, x0, x1, acc_hi[ti]);
                acc_lo[ti]          = q4s_bp4_dp32(lv, x0, x1, acc_lo[ti]);
            }
        }
    }
    if ((K & 16) != 0 && ln == 0) {
        const sycl::uint2 hv = *reinterpret_cast<const sycl::uint2 *>(hi_row + (uint64_t) u4_n * 16ull);
        const sycl::uint2 lv = *reinterpret_cast<const sycl::uint2 *>(lo_row + (uint64_t) u4_n * 16ull);
        const int32_t     k4 = u4_n << 3;
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            if (ti < tc_n) {
                const sycl::int4 x0 = *reinterpret_cast<const sycl::int4 *>(xq_base + (int64_t) ti * k4_n + k4);
                int32_t          sh = acc_hi[ti];
                int32_t          sl = acc_lo[ti];
                sh                  = q4_dp4a((int32_t) (hv.x() & 0x0f0f0f0fu), x0.x(), sh);
                sh                  = q4_dp4a((int32_t) ((hv.x() >> 4) & 0x0f0f0f0fu), x0.y(), sh);
                sh                  = q4_dp4a((int32_t) (hv.y() & 0x0f0f0f0fu), x0.z(), sh);
                sh                  = q4_dp4a((int32_t) ((hv.y() >> 4) & 0x0f0f0f0fu), x0.w(), sh);
                sl                  = q4_dp4a((int32_t) (lv.x() & 0x0f0f0f0fu), x0.x(), sl);
                sl                  = q4_dp4a((int32_t) ((lv.x() >> 4) & 0x0f0f0f0fu), x0.y(), sl);
                sl                  = q4_dp4a((int32_t) (lv.y() & 0x0f0f0f0fu), x0.z(), sl);
                sl                  = q4_dp4a((int32_t) ((lv.y() >> 4) & 0x0f0f0f0fu), x0.w(), sl);
                acc_hi[ti]          = sh;
                acc_lo[ti]          = sl;
            }
        }
    }
    const auto             sg        = it.ndi.get_sub_group();
    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const float            sr        = ln == 0 ? q4_f16_to_f32(s_row_ptr[log_r]) : 0.0f;
    Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
        if (ti < tc_n) {
            const int32_t sh = sycl::reduce_over_group(sg, acc_hi[ti], sycl::plus<int32_t>());
            const int32_t sl = sycl::reduce_over_group(sg, acc_lo[ti], sycl::plus<int32_t>());
            if (ln == 0) {
                const int32_t rid       = local_t0 + ti;
                const int32_t exact_sum = (sh << 4) + sl - (a.x_sum[rid] << 7);
                const float   val       = (float) exact_sum * (a.x_scale[rid] * sr);
                q4k_fitq_store_epi(a.mm, log_r, a.t_off + rid, val);
            }
        }
    }
}

// Path B, Kernel 0: Compute ||xq[rid]||_2 and zero per-row control fields.
// Grid: (t_count, 1, 1), NT = 256, SLM = (256 / Q4_SYCL_SG) * sizeof(int32_t).
inline void q4s_fitq_bp4_prep_body(const q4_item & it, unsigned char * lds, const q4a_fitq_sycl_bp4 & a) {
    const int32_t rid = it.bx();
    const int32_t tid = it.tid();
    if (rid >= a.t_count) {
        return;
    }
    const int32_t         k4_n   = a.mm.w.n_in >> 2;
    const int32_t * const xq_row = a.xq + (int64_t) rid * k4_n;
    int32_t               sq     = 0;
    for (int32_t k4 = tid; k4 < k4_n; k4 += q4s_bp4_nt) {
        const int32_t v = xq_row[k4];
        sq              = q4_dp4a(v, v, sq);
    }
    const auto        sg   = it.ndi.get_sub_group();
    sq                     = sycl::reduce_over_group(sg, sq, sycl::plus<int32_t>());
    int32_t * const   s_sq = reinterpret_cast<int32_t *>(lds);
    const int32_t     sgi  = q4_warp_id(it);
    const int32_t     ln   = (int32_t) q4_lane(it);
    constexpr int32_t nsg  = q4s_bp4_nt / Q4_SYCL_SG;
    if (ln == 0) {
        s_sq[sgi] = sq;
    }
    q4_sync(it);
    if (tid == 0) {
        int32_t tot = 0;
        for (int32_t w = 0; w < nsg; ++w) {
            tot += s_sq[w];
        }
        a.ctrl->x_norm2[rid]    = sycl::sqrt((float) tot);
        a.ctrl->thresh[rid]     = -3.402823466e+38f;
        a.ctrl->best_seed[rid]  = 0ull;
        a.ctrl->best_exact[rid] = 0ull;
        a.ctrl->non_finite[rid] = sycl::isfinite(a.x_scale[rid]) ? 0u : 1u;
    }
}

// Path B, Kernel 1: Read ONLY hi_plane (half DRAM, coalesced 256B/512B loads), store dot_hi, track best midpoint seed.
// Grid: (ceil(N / (256 / Q4_SYCL_SG)), ceil(t_count / TC), 1), NT = 256, SLM = TC * rows_per_wg * sizeof(uint64_t).
template <int TC>
inline void q4s_fitq_bp4_stage1_body(const q4_item & it, unsigned char * lds, const q4a_fitq_sycl_bp4 & a) {
    constexpr int rows_per_wg = q4s_bp4_nt / Q4_SYCL_SG;
    const int32_t N           = a.mm.w.n_out;
    const int32_t K           = a.mm.w.n_in;
    const int32_t tid         = it.tid();
    const int32_t sgi         = q4_warp_id(it);
    const int32_t ln          = (int32_t) q4_lane(it);
    const int32_t local_t0    = it.by() * TC;
    const int32_t log_r       = it.bx() * rows_per_wg + sgi;
    if (local_t0 >= a.t_count || a.mm.w.data == nullptr) {
        return;
    }
    const int32_t    tc_n   = (a.t_count - local_t0) < TC ? (a.t_count - local_t0) : TC;
    uint64_t * const s_best = reinterpret_cast<uint64_t *>(lds);
    if (ln == 0) {
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            s_best[ti * rows_per_wg + sgi] = 0ull;
        }
    }
    if (log_r < N) {
        const uint8_t * const    base     = a.mm.w.data;
        const q4_fitq_slice_desc d        = a.mm.w.fitq[0];
        const int32_t            k4_n     = K >> 2;
        const int32_t            u4_n     = K >> 5;
        const uint64_t           row_half = (uint64_t) (K >> 1);
        const uint8_t * const    hi_row   = base + d.off_streams + (uint64_t) log_r * row_half;
        const int32_t * const    xq_base  = a.xq + (int64_t) local_t0 * k4_n;

        int32_t acc[TC];
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            acc[ti] = 0;
        }
        if constexpr (TC == 1) {
            int32_t s  = 0;
            int32_t u4 = ln;
            for (; u4 + Q4_SYCL_SG < u4_n; u4 += 2 * Q4_SYCL_SG) {
                const sycl::uint4 h0  = *reinterpret_cast<const sycl::uint4 *>(hi_row + (uint64_t) u4 * 16ull);
                const sycl::uint4 h1  = *reinterpret_cast<const sycl::uint4 *>(hi_row + (uint64_t) (u4 + Q4_SYCL_SG) * 16ull);
                const int32_t     k4a = u4 << 3;
                const int32_t     k4b = (u4 + Q4_SYCL_SG) << 3;
                const sycl::int4  xa0 = *reinterpret_cast<const sycl::int4 *>(xq_base + k4a);
                const sycl::int4  xa1 = *reinterpret_cast<const sycl::int4 *>(xq_base + k4a + 4);
                const sycl::int4  xb0 = *reinterpret_cast<const sycl::int4 *>(xq_base + k4b);
                const sycl::int4  xb1 = *reinterpret_cast<const sycl::int4 *>(xq_base + k4b + 4);
                s                     = q4s_bp4_dp32(h0, xa0, xa1, s);
                s                     = q4s_bp4_dp32(h1, xb0, xb1, s);
            }
            for (; u4 < u4_n; u4 += Q4_SYCL_SG) {
                const sycl::uint4 h0  = *reinterpret_cast<const sycl::uint4 *>(hi_row + (uint64_t) u4 * 16ull);
                const int32_t     k4a = u4 << 3;
                const sycl::int4  xa0 = *reinterpret_cast<const sycl::int4 *>(xq_base + k4a);
                const sycl::int4  xa1 = *reinterpret_cast<const sycl::int4 *>(xq_base + k4a + 4);
                s                     = q4s_bp4_dp32(h0, xa0, xa1, s);
            }
            acc[0] = s;
        } else {
            for (int32_t u4 = ln; u4 < u4_n; u4 += Q4_SYCL_SG) {
                const sycl::uint4 hv = *reinterpret_cast<const sycl::uint4 *>(hi_row + (uint64_t) u4 * 16ull);
                const int32_t     k4 = u4 << 3;
                Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                    if (ti < tc_n) {
                        const sycl::int4 x0 = *reinterpret_cast<const sycl::int4 *>(xq_base + (int64_t) ti * k4_n + k4);
                        const sycl::int4 x1 = *reinterpret_cast<const sycl::int4 *>(xq_base + (int64_t) ti * k4_n + k4 + 4);
                        acc[ti]             = q4s_bp4_dp32(hv, x0, x1, acc[ti]);
                    }
                }
            }
        }
        if ((K & 16) != 0 && ln == 0) {
            const sycl::uint2 hv = *reinterpret_cast<const sycl::uint2 *>(hi_row + (uint64_t) u4_n * 16ull);
            const int32_t     k4 = u4_n << 3;
            Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                if (ti < tc_n) {
                    const sycl::int4 x0 = *reinterpret_cast<const sycl::int4 *>(xq_base + (int64_t) ti * k4_n + k4);
                    int32_t          sh = acc[ti];
                    sh                  = q4_dp4a((int32_t) (hv.x() & 0x0f0f0f0fu), x0.x(), sh);
                    sh                  = q4_dp4a((int32_t) ((hv.x() >> 4) & 0x0f0f0f0fu), x0.y(), sh);
                    sh                  = q4_dp4a((int32_t) (hv.y() & 0x0f0f0f0fu), x0.z(), sh);
                    sh                  = q4_dp4a((int32_t) ((hv.y() >> 4) & 0x0f0f0f0fu), x0.w(), sh);
                    acc[ti]             = sh;
                }
            }
        }
        const auto             sg        = it.ndi.get_sub_group();
        const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
        const float            sr        = ln == 0 ? q4_f16_to_f32(s_row_ptr[log_r]) : 0.0f;
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            if (ti < tc_n) {
                const int32_t sh = sycl::reduce_over_group(sg, acc[ti], sycl::plus<int32_t>());
                if (ln == 0) {
                    const int32_t rid = local_t0 + ti;
                    a.dot_hi_buf[(int64_t) (a.t_off + rid) * a.mm.ldy + log_r] = sh;
                    const float mid = (16.0f * (float) sh - 120.5f * (float) a.x_sum[rid]) * (a.x_scale[rid] * sr);
                    if (!sycl::isfinite(mid)) {
                        q4s_bp4_atomic_or_u32(&a.ctrl->non_finite[rid], 1u);
                    } else {
                        s_best[ti * rows_per_wg + sgi] = q4s_bp4_pack(mid, log_r);
                    }
                }
            }
        }
    }
    q4_sync(it);
    if (tid < tc_n) {
        uint64_t wg_best = 0ull;
        for (int i = 0; i < rows_per_wg; ++i) {
            const uint64_t v = s_best[tid * rows_per_wg + i];
            if (v > wg_best) {
                wg_best = v;
            }
        }
        const int32_t rid = local_t0 + tid;
        if (wg_best > a.ctrl->best_seed[rid]) {
            q4s_bp4_atomic_max_u64(&a.ctrl->best_seed[rid], wg_best);
        }
    }
}

// Path B, Kernel 2: Exact lo_plane evaluation of the best midpoint seed row to establish a tight threshold.
// Grid: (t_count, 1, 1), NT = 64, SLM = (64 / Q4_SYCL_SG) * sizeof(int32_t).
inline void q4s_fitq_bp4_seed_body(const q4_item & it, unsigned char * lds, const q4a_fitq_sycl_bp4 & a) {
    const int32_t rid = it.bx();
    const int32_t tid = it.tid();
    if (rid >= a.t_count || a.mm.w.data == nullptr) {
        return;
    }
    const int32_t  N      = a.mm.w.n_out;
    const int32_t  K      = a.mm.w.n_in;
    const uint64_t pk_s   = a.ctrl->best_seed[rid];
    int32_t        r_seed = (pk_s != 0ull) ? (int32_t) (0xFFFFFFFFu - (uint32_t) pk_s) : 0;
    if (r_seed < 0 || r_seed >= N) {
        r_seed = 0;
    }
    const uint8_t * const    base     = a.mm.w.data;
    const q4_fitq_slice_desc d        = a.mm.w.fitq[0];
    const int32_t            k4_n     = K >> 2;
    const int32_t            u4_n     = K >> 5;
    const uint64_t           row_half = (uint64_t) (K >> 1);
    const uint8_t * const    lo_row =
        base + d.off_streams + (uint64_t) a.full_n_out * row_half + (uint64_t) r_seed * row_half;
    const int32_t * const xq_row = a.xq + (int64_t) rid * k4_n;

    int32_t dlo = 0;
    for (int32_t u4 = tid; u4 < u4_n; u4 += 64) {
        const sycl::uint4 pv = *reinterpret_cast<const sycl::uint4 *>(lo_row + (uint64_t) u4 * 16ull);
        const sycl::int4  x0 = *reinterpret_cast<const sycl::int4 *>(xq_row + (u4 << 3));
        const sycl::int4  x1 = *reinterpret_cast<const sycl::int4 *>(xq_row + (u4 << 3) + 4);
        dlo                  = q4s_bp4_dp32(pv, x0, x1, dlo);
    }
    if ((K & 16) != 0 && tid == 0) {
        const sycl::uint2 pv = *reinterpret_cast<const sycl::uint2 *>(lo_row + (uint64_t) u4_n * 16ull);
        const sycl::int4  x0 = *reinterpret_cast<const sycl::int4 *>(xq_row + (u4_n << 3));
        dlo                  = q4_dp4a((int32_t) (pv.x() & 0x0f0f0f0fu), x0.x(), dlo);
        dlo                  = q4_dp4a((int32_t) ((pv.x() >> 4) & 0x0f0f0f0fu), x0.y(), dlo);
        dlo                  = q4_dp4a((int32_t) (pv.y() & 0x0f0f0f0fu), x0.z(), dlo);
        dlo                  = q4_dp4a((int32_t) ((pv.y() >> 4) & 0x0f0f0f0fu), x0.w(), dlo);
    }
    const auto        sg    = it.ndi.get_sub_group();
    dlo                     = sycl::reduce_over_group(sg, dlo, sycl::plus<int32_t>());
    int32_t * const   s_dlo = reinterpret_cast<int32_t *>(lds);
    constexpr int32_t nsg   = 64 / Q4_SYCL_SG;
    if (q4_lane(it) == 0) {
        s_dlo[q4_warp_id(it)] = dlo;
    }
    q4_sync(it);
    if (tid == 0) {
        int32_t tot = 0;
        for (int32_t w = 0; w < nsg; ++w) {
            tot += s_dlo[w];
        }
        const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
        const float            sr        = q4_f16_to_f32(s_row_ptr[r_seed]);
        const int32_t          dh        = a.dot_hi_buf[(int64_t) (a.t_off + rid) * a.mm.ldy + r_seed];
        const int32_t          exact_sum = (dh << 4) + tot - (a.x_sum[rid] << 7);
        const float            val       = (float) exact_sum * (a.x_scale[rid] * sr);
        if (!sycl::isfinite(val)) {
            q4s_bp4_atomic_or_u32(&a.ctrl->non_finite[rid], 1u);
        } else {
            a.ctrl->thresh[rid]     = val;
            a.ctrl->best_exact[rid] = q4s_bp4_pack(val, r_seed);
        }
    }
}

// Path B, Kernel 3: Cauchy-Schwarz survivor scan + exact lo_plane refinement per subgroup.
// Grid: (64, t_count, 1), NT = 256.
inline void q4s_fitq_bp4_stage2_body(const q4_item & it, const q4a_fitq_sycl_bp4 & a) {
    const int32_t rid = it.by();
    const int32_t tid = it.tid();
    if (rid >= a.t_count || a.mm.w.data == nullptr) {
        return;
    }
    const int32_t            N         = a.mm.w.n_out;
    const int32_t            K         = a.mm.w.n_in;
    const uint8_t * const    base      = a.mm.w.data;
    const q4_fitq_slice_desc d         = a.mm.w.fitq[0];
    const uint16_t * const   s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const int32_t * const    dh_row    = a.dot_hi_buf + (int64_t) (a.t_off + rid) * a.mm.ldy;
    const int32_t            k4_n      = K >> 2;
    const int32_t            u4_n      = K >> 5;
    const uint64_t           row_half  = (uint64_t) (K >> 1);
    const uint8_t * const    lo_base   = base + d.off_streams + (uint64_t) a.full_n_out * row_half;
    const int32_t * const    xq_row    = a.xq + (int64_t) rid * k4_n;
    const auto               sg        = it.ndi.get_sub_group();
    const int32_t            ln        = (int32_t) q4_lane(it);
    const float              xs        = a.x_scale[rid];
    const int32_t            xsum_i    = a.x_sum[rid];
    const float              xsum_f    = (float) xsum_i;
    const float              rad_k     = a.max_lo_n2 * a.ctrl->x_norm2[rid];
    float                    thresh    = a.ctrl->thresh[rid];
    uint64_t                 best_loc  = 0ull;

    const int32_t stride = 64 * q4s_bp4_nt;
    for (int32_t r0 = it.bx() * q4s_bp4_nt; r0 < N; r0 += stride) {
        const int32_t r    = r0 + tid;
        const bool    in_b = (r < N);
        int32_t       dh   = 0;
        float         sc   = 0.0f;
        bool          hit  = false;
        if (in_b) {
            dh              = dh_row[r];
            const float sr  = q4_f16_to_f32(s_row_ptr[r]);
            sc              = xs * sr;
            const float mid = (16.0f * (float) dh - 120.5f * xsum_f) * sc;
            const float rad = rad_k * sycl::fabs(sc);
            const float ub  = mid + rad + 1e-3f * sycl::fabs(mid) + 1e-3f * rad + 1e-4f;
            if (!sycl::isfinite(mid) || !sycl::isfinite(ub)) {
                q4s_bp4_atomic_or_u32(&a.ctrl->non_finite[rid], 1u);
            } else {
                hit = (ub >= thresh);
            }
        }
        uint32_t mask = sycl::reduce_over_group(sg, hit ? (1u << (uint32_t) ln) : 0u, sycl::bit_or<uint32_t>());
        while (mask != 0u) {
            const uint32_t src = sycl::ctz(mask);
            mask &= (mask - 1u);
            const int32_t         r_s    = sycl::select_from_group(sg, r, src);
            const int32_t         dh_s   = sycl::select_from_group(sg, dh, src);
            const float           sc_s   = sycl::select_from_group(sg, sc, src);
            const uint8_t * const lo_row = lo_base + (uint64_t) r_s * row_half;
            int32_t               dlo    = 0;
            for (int32_t u4 = ln; u4 < u4_n; u4 += Q4_SYCL_SG) {
                const sycl::uint4 pv = *reinterpret_cast<const sycl::uint4 *>(lo_row + (uint64_t) u4 * 16ull);
                const sycl::int4  x0 = *reinterpret_cast<const sycl::int4 *>(xq_row + (u4 << 3));
                const sycl::int4  x1 = *reinterpret_cast<const sycl::int4 *>(xq_row + (u4 << 3) + 4);
                dlo                  = q4s_bp4_dp32(pv, x0, x1, dlo);
            }
            if ((K & 16) != 0 && ln == 0) {
                const sycl::uint2 pv = *reinterpret_cast<const sycl::uint2 *>(lo_row + (uint64_t) u4_n * 16ull);
                const sycl::int4  x0 = *reinterpret_cast<const sycl::int4 *>(xq_row + (u4_n << 3));
                dlo                  = q4_dp4a((int32_t) (pv.x() & 0x0f0f0f0fu), x0.x(), dlo);
                dlo                  = q4_dp4a((int32_t) ((pv.x() >> 4) & 0x0f0f0f0fu), x0.y(), dlo);
                dlo                  = q4_dp4a((int32_t) (pv.y() & 0x0f0f0f0fu), x0.z(), dlo);
                dlo                  = q4_dp4a((int32_t) ((pv.y() >> 4) & 0x0f0f0f0fu), x0.w(), dlo);
            }
            dlo = sycl::reduce_over_group(sg, dlo, sycl::plus<int32_t>());
            if (ln == 0) {
                const int32_t exact_sum = (dh_s << 4) + dlo - (xsum_i << 7);
                const float   val       = (float) exact_sum * sc_s;
                if (!sycl::isfinite(val)) {
                    q4s_bp4_atomic_or_u32(&a.ctrl->non_finite[rid], 1u);
                } else {
                    const uint64_t pk = q4s_bp4_pack(val, r_s);
                    if (pk > best_loc) {
                        best_loc = pk;
                    }
                    if (val > thresh) {
                        thresh = val;
                    }
                }
            }
            thresh = sycl::group_broadcast(sg, thresh, 0);
        }
    }
    if (ln == 0 && best_loc > a.ctrl->best_exact[rid]) {
        q4s_bp4_atomic_max_u64(&a.ctrl->best_exact[rid], best_loc);
    }
}

// Path B, Kernel 4: Unpack final argmax token IDs into ctrl->out_argmax[0..t_count-1].
// Grid: (1, 1, 1), NT = 32.
inline void q4s_fitq_bp4_fin_body(const q4_item & it, const q4a_fitq_sycl_bp4 & a) {
    const int32_t rid = it.tid();
    if (rid >= a.t_count) {
        return;
    }
    const uint64_t pk = a.ctrl->best_exact[rid];
    if (a.ctrl->non_finite[rid] != 0u || pk == 0ull) {
        a.ctrl->out_argmax[rid] = -1;
    } else {
        a.ctrl->out_argmax[rid] = (int32_t) (0xFFFFFFFFu - (uint32_t) pk);
    }
}
