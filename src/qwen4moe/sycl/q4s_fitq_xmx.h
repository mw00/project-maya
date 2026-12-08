// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// sycl/q4s_fitq_xmx.h - Intel Xe2+ INT8 XMX GEMM for FITQ 1.0 prompt prefill (2-D dense T > 32 and grouped MoE tiles).
// Uses exact int8 x int8 -> int32 joint_matrix<8, 16, 32> on Xe2+ (sub-group 16), consuming packed int8 activations
// xq + x_scale + x_sum from gpu/q4k_fitq_rot_a8.h directly (zero FP16 activation buffer) and feeding
// gpu/q4k_fitq_a8_finalize when rot_out > 1 (or storing directly via q4k_fitq_store_epi when rot_out <= 1).
// Zero Q4_WARP, zero FP64, zero fixed GPU grids, zero arch-name checks.

#pragma once

#include "../gpu/q4_gpu.h"
#include "../gpu/q4k_fitq_canon.h"
#include "../gpu/q4k_fitq_tc_f16.h"  // q4k_fitq_plan_swizzle
#include "q4s_ctx.h"

#include <cstddef>
#include <cstdint>

struct q4a_fitq_xmx {
    q4a_mm          mm{};
    const int32_t * xq         = nullptr;  // packed int8 rotated activations [t_count or bt*64][K / 4]
    const float *   x_scale    = nullptr;  // per-row activation scale [t_count or bt*64]
    const int32_t * x_sum      = nullptr;  // per-row exact sum of int8 xq [t_count or bt*64]
    float *         part_f32   = nullptr;  // pre-FWHT float output [rows][N] when direct_out == 0
    int32_t         t_off      = 0;        // starting token (grouped == 0) or starting tile (grouped == 1)
    int32_t         t_count    = 0;        // tokens in chunk (grouped == 0) or tiles in batch (grouped == 1)
    int32_t         gm         = 1;        // L2 CTA swizzle width (from q4k_fitq_plan_swizzle)
    int32_t         grouped    = 0;        // 0 = 2-D dense, 1 = grouped MoE tiles
    int32_t         direct_out = 0;        // 1 when rot_out <= 1 (store via q4k_fitq_store_epi directly)
};

constexpr int q4k_fitq_xmx_nt  = 256;  // 16 sub-groups of 16 (4 x 4 grid of 16x16 tiles = 64x64)
constexpr int q4k_fitq_xmx_bm  = 64;
constexpr int q4k_fitq_xmx_bn  = 64;
constexpr int q4k_fitq_xmx_bk  = 64;
constexpr int q4k_fitq_xmx_bk4 = q4k_fitq_xmx_bk / 4;  // 16 int32s (64 int8s) per K-round

inline size_t q4k_fitq_xmx_lds() {
    // Reused main scratch: max(ws_i[64*16] + xs_i[64*16] = 8192 B, c_lds[64*64] = 16384 B) + sr/xs/xm (768 B) = 17152 B
    const size_t main_b = q4k_fitq_align16((size_t) q4k_fitq_xmx_bm * q4k_fitq_xmx_bn * sizeof(int32_t));
    return main_b + q4k_fitq_align16((size_t) q4k_fitq_xmx_bm * sizeof(float)) +
           q4k_fitq_align16((size_t) q4k_fitq_xmx_bn * sizeof(float)) +
           q4k_fitq_align16((size_t) q4k_fitq_xmx_bn * sizeof(float));
}

#if defined(Q4_SYCL_HAS_XMX) || defined(Q4_SYCL_XMX)
bool q4s_fitq_xmx_ready(sycl::queue & q);
void q4s_fitq_xmx_launch(sycl::queue & q, const q4a_fitq_xmx & a, size_t gx, size_t gy);
#else
inline bool q4s_fitq_xmx_ready(sycl::queue &) { return false; }
inline void q4s_fitq_xmx_launch(sycl::queue &, const q4a_fitq_xmx &, size_t, size_t) {
    throw q4::error("q4s_fitq_xmx_launch: XMX not built");
}
#endif

#if defined(Q4_SYCL_XMX) && Q4_SYCL_SG == 16

#    include <sycl/ext/oneapi/matrix/matrix.hpp>

template <int NT>
inline void q4s_fitq_xmx_body(const q4_item & it, unsigned char * lds, const q4a_fitq_xmx & a) {
    static_assert(NT == q4k_fitq_xmx_nt, "q4s_fitq_xmx_body: requires NT == 256");
    namespace mx = sycl::ext::oneapi::experimental::matrix;

    const int32_t N   = a.mm.w.n_out;
    const int32_t K   = a.mm.w.n_in;
    const int32_t tid = it.tid();

    int32_t            m_tile   = 0;
    int32_t            col_base = 0;
    int32_t            nc       = 0;
    int32_t            rid_base = 0;
    int32_t            out_base = 0;
    const uint8_t *    base     = nullptr;
    q4_fitq_slice_desc d{};

    if (a.grouped == 0) {
        const int32_t n_m = (N + 63) / 64;
        const int32_t n_n = (a.t_count + 63) / 64;
        const int32_t lin = it.bx();
        if (lin >= n_m * n_n) {
            return;
        }
        const int32_t gm       = a.gm > 1 ? a.gm : 1;
        const int32_t grp_size = gm * n_n;
        const int32_t grp      = lin / grp_size;
        const int32_t rem      = lin - grp * grp_size;
        const int32_t m0       = grp * gm;
        const int32_t cur_gm   = (n_m - m0) < gm ? (n_m - m0) : gm;
        const int32_t n_tile   = rem / cur_gm;
        m_tile                 = m0 + (rem - n_tile * cur_gm);
        col_base               = n_tile * 64;
        nc                     = (a.t_count - col_base) < 64 ? (a.t_count - col_base) : 64;
        rid_base               = col_base;
        out_base               = a.t_off + col_base;
        base                   = a.mm.w.data;
        d                      = a.mm.w.fitq[0];
    } else {
        m_tile            = it.bx();
        const int32_t lti = it.by();
        if (m_tile * 64 >= N || lti >= a.t_count) {
            return;
        }
        const int32_t ti = a.t_off + lti;
        const int32_t e  = a.mm.tiles[3 * ti + 0];
        const int32_t c0 = a.mm.tiles[3 * ti + 1];
        nc               = a.mm.tiles[3 * ti + 2];
        if (e < 0 || nc <= 0) {
            return;
        }
        base     = a.mm.w.experts != nullptr ? a.mm.w.experts[e] : nullptr;
        d        = a.mm.w.fitq[e];
        rid_base = lti * 64;
        out_base = c0;
    }

    const int32_t m_base = m_tile * 64;
    if (base == nullptr || m_base >= N || nc <= 0) {
        return;
    }

    unsigned char * p     = lds;
    int32_t * const c_lds = q4_lds_take<int32_t>(p, (size_t) q4k_fitq_xmx_bm * q4k_fitq_xmx_bn);
    float * const   sr_s  = q4_lds_take<float>(p, (size_t) q4k_fitq_xmx_bm);
    float * const   xs_s  = q4_lds_take<float>(p, (size_t) q4k_fitq_xmx_bn);
    float * const   xm_s  = q4_lds_take<float>(p, (size_t) q4k_fitq_xmx_bn);

    // ws_i and xs_i alias c_lds during the K-loop (8192 B <= 16384 B)
    int32_t * const ws_i  = c_lds;
    int32_t * const xs_i  = c_lds + (size_t) q4k_fitq_xmx_bm * q4k_fitq_xmx_bk4;
    int8_t * const  ws_b  = reinterpret_cast<int8_t *>(ws_i);
    int8_t * const  xs_b  = reinterpret_cast<int8_t *>(xs_i);

    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const bool             is_plain  = (d.code < 0);
    const float            centre_s8 = (is_plain ? 128.0f : ((float) d.centre256 * (1.0f / 256.0f))) - 128.0f;
    const float            unit      = is_plain ? 1.0f : d.unit;
    const int32_t          n_kt      = K >> 4;
    const int32_t          k4_stride = K >> 2;
    const int32_t          nw        = !is_plain ? q4k_fitq_tile_words(d.code) : 0;
    const int32_t          tb        = nw * 4;

    if (tid < 64) {
        const int32_t gr = m_base + tid;
        if (gr < N) {
            const int32_t log_blk = (d.row_block > 0) ? (gr / d.row_block) : 0;
            const int32_t raw_blk = (d.rows_map != nullptr) ? d.rows_map[log_blk] : log_blk;
            const int32_t raw_r   = (d.row_block > 0) ? (raw_blk * d.row_block + (gr - log_blk * d.row_block)) : gr;
            sr_s[tid]             = q4_f16_to_f32(s_row_ptr[raw_r]);
        } else {
            sr_s[tid] = 0.0f;
        }
    } else if (tid < 128) {
        const int32_t lc = tid - 64;
        if (lc < nc) {
            xs_s[lc] = a.x_scale[rid_base + lc];
            xm_s[lc] = (float) a.x_sum[rid_base + lc];
        } else {
            xs_s[lc] = 0.0f;
            xm_s[lc] = 0.0f;
        }
    }

    int32_t raw_r0_strip[4];
    Q4_UNROLL for (int s = 0; s < 4; ++s) {
        const int32_t gr      = m_base + s * 16;
        const int32_t log_blk = (d.row_block > 0) ? (gr / d.row_block) : 0;
        const int32_t raw_blk = (d.rows_map != nullptr) ? d.rows_map[log_blk] : log_blk;
        raw_r0_strip[s]       = (d.row_block > 0) ? (raw_blk * d.row_block + (gr - log_blk * d.row_block)) : gr;
    }

    const int32_t tg     = tid >> 4;
    const int32_t rr     = tid & 15;
    const int32_t mr     = tg >> 2;
    const int32_t kt_off = tg & 3;
    const int32_t gr_s   = m_base + mr * 16;
    const int32_t raw_r0 = raw_r0_strip[mr];
    const int32_t raw_rt = raw_r0 >> 4;

    const int32_t x_col = tid >> 2;
    const int32_t x_seg = (tid & 3) << 2;

    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const int32_t         sgi  = tid >> 4;  // 0..15 (16 sub-groups of 16)
    const int32_t         sg_m = sgi & 3;
    const int32_t         sg_n = sgi >> 2;
    const int32_t         rt   = sg_m * 16;
    const int32_t         ct   = sg_n * 16;

    mx::joint_matrix<sycl::sub_group, int8_t, mx::use::a, 8, 32, mx::layout::row_major>         fa0;
    mx::joint_matrix<sycl::sub_group, int8_t, mx::use::a, 8, 32, mx::layout::row_major>         fa1;
    mx::joint_matrix<sycl::sub_group, int8_t, mx::use::b, 32, 16, mx::layout::col_major>        fb;
    mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, 8, 16, mx::layout::dynamic> acc0;
    mx::joint_matrix<sycl::sub_group, int32_t, mx::use::accumulator, 8, 16, mx::layout::dynamic> acc1;
    mx::joint_matrix_fill(sg, acc0, 0);
    mx::joint_matrix_fill(sg, acc1, 0);

    for (int32_t k0 = 0; k0 < K; k0 += q4k_fitq_xmx_bk) {
        const int32_t kt = (k0 >> 4) + kt_off;
        int32_t *     wd = ws_i + (mr * 16 + rr) * q4k_fitq_xmx_bk4 + (kt_off << 2);
        if (gr_s < N && kt < n_kt) {
            if (!is_plain) {
                const uint8_t * const streams =
                    base + d.off_streams + (uint64_t) raw_rt * (uint64_t) n_kt * (uint64_t) tb;
                const uint32_t * tw = reinterpret_cast<const uint32_t *>(streams + (uint64_t) kt * (uint64_t) tb);
                Q4_UNROLL for (int32_t c4 = 0; c4 < 4; ++c4) {
                    wd[c4] = (int32_t) (q4k_fitq_decode_step(d.code, tw, (rr << 2) + c4) ^ 0x80808080u);
                }
            } else {
                const uint8_t * const rptr = base + d.off_streams + (uint64_t) (raw_r0 + rr) * (uint64_t) K;
                const uint32_t *      qw   = reinterpret_cast<const uint32_t *>(rptr + (uint64_t) (kt << 4));
                Q4_UNROLL for (int32_t c4 = 0; c4 < 4; ++c4) {
                    wd[c4] = (int32_t) (qw[c4] ^ 0x80808080u);
                }
            }
        } else {
            Q4_UNROLL for (int32_t c4 = 0; c4 < 4; ++c4) {
                wd[c4] = 0;
            }
        }

        int32_t *     xd = xs_i + x_col * q4k_fitq_xmx_bk4 + x_seg;
        const int32_t k4 = (k0 >> 2) + x_seg;
        if (x_col < nc && k4 < k4_stride) {
            const int32_t * src = a.xq + (int64_t) (rid_base + x_col) * k4_stride + k4;
            Q4_UNROLL for (int32_t c4 = 0; c4 < 4; ++c4) {
                xd[c4] = (k4 + c4 < k4_stride) ? src[c4] : 0;
            }
        } else {
            Q4_UNROLL for (int32_t c4 = 0; c4 < 4; ++c4) {
                xd[c4] = 0;
            }
        }

        q4_sync(it);

        Q4_UNROLL for (int32_t kk = 0; kk < q4k_fitq_xmx_bk; kk += 32) {
            const int8_t * pa0 = ws_b + (rt + 0) * q4k_fitq_xmx_bk + kk;
            const int8_t * pa1 = ws_b + (rt + 8) * q4k_fitq_xmx_bk + kk;
            const int8_t * pb  = xs_b + ct * q4k_fitq_xmx_bk + kk;
            mx::joint_matrix_load(
                sg, fa0,
                sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::yes>(pa0),
                q4k_fitq_xmx_bk);
            mx::joint_matrix_load(
                sg, fa1,
                sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::yes>(pa1),
                q4k_fitq_xmx_bk);
            mx::joint_matrix_load(
                sg, fb,
                sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::yes>(pb),
                q4k_fitq_xmx_bk);
            mx::joint_matrix_mad(sg, acc0, fa0, fb, acc0);
            mx::joint_matrix_mad(sg, acc1, fa1, fb, acc1);
        }

        q4_sync(it);
    }

    // Store int32 accumulators into c_lds[64][64] (row-major: row lr, col lc)
    int32_t * pc0 = c_lds + (rt + 0) * q4k_fitq_xmx_bn + ct;
    int32_t * pc1 = c_lds + (rt + 8) * q4k_fitq_xmx_bn + ct;
    mx::joint_matrix_store(
        sg, acc0,
        sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::yes>(pc0),
        q4k_fitq_xmx_bn, mx::layout::row_major);
    mx::joint_matrix_store(
        sg, acc1,
        sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::yes>(pc1),
        q4k_fitq_xmx_bn, mx::layout::row_major);
    q4_sync(it);

    for (int32_t idx = tid; idx < q4k_fitq_xmx_bm * q4k_fitq_xmx_bn; idx += NT) {
        const int32_t lc = idx >> 6;
        const int32_t lr = idx & 63;
        const int32_t gr = m_base + lr;
        if (lc < nc && gr < N) {
            const int32_t dot = c_lds[lr * q4k_fitq_xmx_bn + lc];
            const float   val = ((float) dot - centre_s8 * xm_s[lc]) * (unit * xs_s[lc] * sr_s[lr]);
            if (a.direct_out != 0) {
                q4k_fitq_store_epi(a.mm, gr, out_base + lc, val);
            } else {
                a.part_f32[(int64_t) (rid_base + lc) * N + gr] = val;
            }
        }
    }
}

#endif
