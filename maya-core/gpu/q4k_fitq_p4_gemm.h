// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// gpu/q4k_fitq_p4_gemm.h - Pascal (sm_61) tiled INT8 __dp4a GEMM for FITQ 1.0 dense (mode 0) and grouped MoE
// (mode 2) prompt prefill.
//
// Geometry: BM = 128 rows, BN = 64 tokens, BK = 16, NT = 256 (8 warps):
//   - Warps 0..3 (128 threads = 8 strips x 16 rows) decode 8 FITQ 16-row strips into s_W[4][128] (2 KiB).
//   - All 256 threads cooperatively load 64 tokens x 4 int32 into s_X[4][64] (1 KiB).
//   - Each warp wid (0..7) owns 8 tokens (wid*8 .. wid*8+7); its 32 lanes cover all 128 rows (4*lane + 0..3),
//     computing 4x8 int32 accumulators via 128 __dp4a instructions per BK=16 tile with LDS.128 loads & uniform
//     warp broadcasts (zero SMEM bank conflicts).
//   - Epilogue: each warp runs q4k_fitq_epi_128_warp32 directly in registers (0 barriers, 0 part_i32 DRAM traffic,
//     0 finalize launch, 0-ULP bit-identical to cu_slab128 and dp4a_mm + finalize).
//   - Grouped MoE tiles (nc <= 64) read each RAM-held expert over PCIe ONCE per tile instead of ceil(nc/8) times.
//
// Compiles as a no-op stub outside CUDA sm_61..69.

#pragma once

#include "q4_gpu.h"
#include "q4k_fitq_cu_dec.h"
#include "q4k_fitq_dp4a.h"

#include <cstddef>
#include <cstdint>

struct q4a_fitq_p4_gemm {
    q4a_mm          mm{};
    const int32_t * xq      = nullptr;  // [tot_rows][K / 4]
    const float *   x_scale = nullptr;  // [tot_rows]
    const int32_t * x_sum   = nullptr;  // [tot_rows]
    int32_t         t_off    = 0;        // grouped=0: starting col; grouped=1: starting tile idx
    int32_t         t_count  = 0;        // grouped=0: cols in chunk; grouped=1: tiles in batch
    int32_t         grouped  = 0;        // 0 = 2-D dense, 1 = grouped MoE tiles (mm.tiles)
    const int32_t * tile_map = nullptr;  // optional remapped local tile indices [t_count] for staged grouped MoE
};

constexpr int q4k_fitq_p4_gemm_nt = 256;

Q4_HD size_t q4k_fitq_p4_gemm_lds() {
    // Double-wide BK=32: s_W[8][128] int32 (4096 B) + s_X[8][64] int32 (2048 B) = 6144 B
    return (8u * 128u + 8u * 64u) * sizeof(int32_t);
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && __CUDA_ARCH__ < 700

template <int CODE>
static __device__ __forceinline__ void q4k_fitq_p4_gemm_kloop(
    const q4_item & it, int32_t * s_W, int32_t * s_X, const uint8_t * base, uint64_t off_streams, int32_t raw_r0,
    int32_t K, int32_t n_kt, const int32_t * xq_tile, int32_t tn, int32_t tid, int32_t wid, int32_t lane,
    int32_t acc[4][8]) {
    const int32_t k4 = K >> 2;
    // Double-wide BK = 32 weight loader:
    //   Warps 0..3 (tid 0..127, w_half=0) decode kt + 0 into s_W[0..3][128]
    //   Warps 4..7 (tid 128..255, w_half=1) decode kt + 1 into s_W[4..7][128]
    const int32_t w_half  = tid >> 7;        // 0 or 1
    const int32_t w_tid   = tid & 127;       // 0..127 (row within 128-row slab)
    const int32_t w_strip = w_tid >> 4;      // 0..7
    const int32_t w_rr    = w_tid & 15;      // 0..15
    const int32_t w_kh    = (w_tid >> 4) & 1;  // 0 or 1 half-warp for shuffle
    // Activation loader coordinates (128 threads load 64 tokens x 2 int4 = 64 x 8 int32 via 128-bit __ldg!)
    const int32_t   xt_idx  = tid >> 1;  // 0..63 (for tid < 128)
    const int32_t   xt_h    = tid & 1;   // 0 or 1 (which K-half of BK=32)
    const bool      xt_live = (tid < 128) && (xt_idx < tn);
    const int32_t * xq_row  = xt_live ? (xq_tile + (int64_t) xt_idx * k4) : nullptr;

    const int32_t   raw_rt      = (raw_r0 >> 4) + w_strip;
    const uint8_t * w_row_base  = nullptr;
    uint64_t        w_kt_stride = 0;
    if constexpr (CODE < 0) {
        w_row_base  = base + off_streams + (uint64_t) (raw_r0 + w_tid) * (uint64_t) K;
        w_kt_stride = 16u;
    } else {
        constexpr int32_t nw = (CODE == 0) ? 16 : (CODE == 1) ? 20 : (CODE == 2) ? 24 : (CODE == 3) ? 28
                             : (CODE == 4) ? 32 : (CODE == 5) ? 40 : 48;
        w_kt_stride = (uint64_t) (nw * 4);
        w_row_base  = base + off_streams + (uint64_t) raw_rt * (uint64_t) n_kt * w_kt_stride;
    }

    const int32_t r4_off = lane << 2;   // 0, 4, ..., 124
    const int32_t t8_off = wid << 3;    // 0, 8, ..., 56
    const int32_t wk0    = w_half << 2;
    const int32_t xk0    = xt_h << 2;

    auto load_tile = [&](int32_t kt0, int32_t * sw_dst, int32_t * sx_dst) {
        const int32_t kt   = kt0 + w_half;
        const bool    k_ok = (kt < n_kt);
        int32_t       w0 = 0, w1 = 0, w2 = 0, w3 = 0;
        if (k_ok) {
            if constexpr (CODE < 0) {
                const uint4 qv = __ldg(reinterpret_cast<const uint4 *>(w_row_base + (uint64_t) kt * 16u));
                w0             = (int32_t) (qv.x ^ 0x80808080u);
                w1             = (int32_t) (qv.y ^ 0x80808080u);
                w2             = (int32_t) (qv.z ^ 0x80808080u);
                w3             = (int32_t) (qv.w ^ 0x80808080u);
            } else {
                const uint32_t * tw = reinterpret_cast<const uint32_t *>(w_row_base + (uint64_t) kt * w_kt_stride);
                uint32_t         q0, q1, q2, q3;
                q4k_fitq_cu_decode_row4<CODE>(it, tw, w_rr, w_kh, q0, q1, q2, q3);
                w0 = (int32_t) (q0 ^ 0x80808080u);
                w1 = (int32_t) (q1 ^ 0x80808080u);
                w2 = (int32_t) (q2 ^ 0x80808080u);
                w3 = (int32_t) (q3 ^ 0x80808080u);
            }
        }
        sw_dst[(wk0 + 0) * 128 + w_tid] = w0;
        sw_dst[(wk0 + 1) * 128 + w_tid] = w1;
        sw_dst[(wk0 + 2) * 128 + w_tid] = w2;
        sw_dst[(wk0 + 3) * 128 + w_tid] = w3;

        if (tid < 128) {
            const int32_t kt_x = kt0 + xt_h;
            int4          xv   = make_int4(0, 0, 0, 0);
            if (xt_live && kt_x < n_kt) {
                xv = __ldg(reinterpret_cast<const int4 *>(xq_row + (kt_x << 2)));
            }
            sx_dst[(xk0 + 0) * 64 + xt_idx] = xv.x;
            sx_dst[(xk0 + 1) * 64 + xt_idx] = xv.y;
            sx_dst[(xk0 + 2) * 64 + xt_idx] = xv.z;
            sx_dst[(xk0 + 3) * 64 + xt_idx] = xv.w;
        }
    };

    for (int32_t kt0 = 0; kt0 < n_kt; kt0 += 2) {
        load_tile(kt0, s_W, s_X);
        q4_sync(it);

        Q4_UNROLL for (int32_t kk = 0; kk < 8; ++kk) {
            const int4    wv      = *reinterpret_cast<const int4 *>(s_W + kk * 128 + r4_off);
            const int4    xv0     = *reinterpret_cast<const int4 *>(s_X + kk * 64 + t8_off + 0);
            const int4    xv1     = *reinterpret_cast<const int4 *>(s_X + kk * 64 + t8_off + 4);
            const int32_t wv_a[4] = {wv.x, wv.y, wv.z, wv.w};
            const int32_t xv_a[8] = {xv0.x, xv0.y, xv0.z, xv0.w, xv1.x, xv1.y, xv1.z, xv1.w};
            Q4_UNROLL for (int32_t ir = 0; ir < 4; ++ir) {
                Q4_UNROLL for (int32_t jt = 0; jt < 8; ++jt) {
                    acc[ir][jt] = __dp4a(wv_a[ir], xv_a[jt], acc[ir][jt]);
                }
            }
        }
        q4_sync(it);
    }
}

#endif  // CUDA sm_61..69

template <int NT>
Q4_DEV void q4k_fitq_p4_gemm(const q4_item & it, unsigned char * lds, const q4a_fitq_p4_gemm & a) {
    static_assert(NT == 256, "q4k_fitq_p4_gemm: requires NT == 256");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610 && __CUDA_ARCH__ < 700
    const int32_t N      = a.mm.w.n_out;
    const int32_t K      = a.mm.w.n_in;
    const int32_t slab   = it.bx();
    const int32_t log_r0 = slab << 7;
    if (log_r0 >= N) {
        return;
    }

    const uint8_t *            base    = nullptr;
    const q4_fitq_slice_desc * dp      = nullptr;
    int32_t                    rid0    = 0;
    int32_t                    oc0     = 0;
    int32_t                    tn      = 0;

    if (a.grouped == 0) {
        const int32_t tile_t0 = it.by() << 6;
        if (tile_t0 >= a.t_count || a.mm.w.data == nullptr) {
            return;
        }
        base = a.mm.w.data;
        dp   = a.mm.w.fitq;
        rid0 = tile_t0;
        oc0  = a.t_off + tile_t0;
        tn   = (a.t_count - tile_t0) < 64 ? (a.t_count - tile_t0) : 64;
    } else {
        const int32_t bi = it.by();
        if (bi >= a.t_count) {
            return;
        }
        const int32_t lti = (a.tile_map != nullptr) ? a.tile_map[bi] : bi;
        const int32_t ti  = a.t_off + lti;
        const int32_t e  = a.mm.tiles[3 * ti + 0];
        const int32_t c0 = a.mm.tiles[3 * ti + 1];
        const int32_t nc = a.mm.tiles[3 * ti + 2];
        if (!q4k_fitq_tile_valid(e, c0, nc, a.mm.max_experts, a.mm.T, 64) || a.mm.w.experts == nullptr) {
            return;
        }
        base = a.mm.w.experts[e];
        if (base == nullptr) {
            return;
        }
        dp   = a.mm.w.fitq + e;
        rid0 = lti << 6;
        oc0  = c0;
        tn   = nc;
    }

    const int32_t tid  = it.tid();
    const int32_t wid  = tid >> 5;   // 0..7
    const int32_t lane = tid & 31;   // 0..31

    const int32_t d_code    = dp->code;
    const int32_t d_rot_out = dp->rot_out;
    const int32_t log_blk   = (dp->row_block > 0) ? (log_r0 / dp->row_block) : 0;
    const int32_t raw_blk   = (dp->rows_map != nullptr) ? dp->rows_map[log_blk] : log_blk;
    const int32_t raw_r0    = (dp->row_block > 0) ? (raw_blk * dp->row_block + (log_r0 - log_blk * dp->row_block)) : log_r0;
    const int32_t n_kt      = K >> 4;
    const int32_t k4        = K >> 2;

    int32_t * const s_W = q4_lds_take<int32_t>(lds, 8u * 128u);
    int32_t * const s_X = q4_lds_take<int32_t>(lds, 8u * 64u);

    int32_t acc[4][8];
    Q4_UNROLL for (int32_t ir = 0; ir < 4; ++ir) {
        Q4_UNROLL for (int32_t jt = 0; jt < 8; ++jt) {
            acc[ir][jt] = 0;
        }
    }

    const int32_t * const xq_tile = a.xq + (int64_t) rid0 * k4;
    switch (d_code) {
        case -1: q4k_fitq_p4_gemm_kloop<-1>(it, s_W, s_X, base, dp->off_streams, raw_r0, K, n_kt, xq_tile, tn, tid, wid, lane, acc); break;
        case 0:  q4k_fitq_p4_gemm_kloop<0>(it, s_W, s_X, base, dp->off_streams, raw_r0, K, n_kt, xq_tile, tn, tid, wid, lane, acc); break;
        case 1:  q4k_fitq_p4_gemm_kloop<1>(it, s_W, s_X, base, dp->off_streams, raw_r0, K, n_kt, xq_tile, tn, tid, wid, lane, acc); break;
        case 2:  q4k_fitq_p4_gemm_kloop<2>(it, s_W, s_X, base, dp->off_streams, raw_r0, K, n_kt, xq_tile, tn, tid, wid, lane, acc); break;
        case 3:  q4k_fitq_p4_gemm_kloop<3>(it, s_W, s_X, base, dp->off_streams, raw_r0, K, n_kt, xq_tile, tn, tid, wid, lane, acc); break;
        case 4:  q4k_fitq_p4_gemm_kloop<4>(it, s_W, s_X, base, dp->off_streams, raw_r0, K, n_kt, xq_tile, tn, tid, wid, lane, acc); break;
        case 5:  q4k_fitq_p4_gemm_kloop<5>(it, s_W, s_X, base, dp->off_streams, raw_r0, K, n_kt, xq_tile, tn, tid, wid, lane, acc); break;
        default: q4k_fitq_p4_gemm_kloop<6>(it, s_W, s_X, base, dp->off_streams, raw_r0, K, n_kt, xq_tile, tn, tid, wid, lane, acc); break;
    }

    // Epilogue: each warp owns tokens [wid*8 .. wid*8+7], all 32 lanes hold 128 rows (4*lane + 0..3)
    const int32_t t_base = wid << 3;
    if (t_base >= tn) {
        return;
    }
    const int32_t          r_base    = lane << 2;
    const int32_t          raw_ep    = raw_r0 + r_base;
    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + dp->off_s_row);
    const float            sr0       = q4_f16_to_f32(s_row_ptr[raw_ep + 0]);
    const float            sr1       = q4_f16_to_f32(s_row_ptr[raw_ep + 1]);
    const float            sr2       = q4_f16_to_f32(s_row_ptr[raw_ep + 2]);
    const float            sr3       = q4_f16_to_f32(s_row_ptr[raw_ep + 3]);

    const bool  is_plain  = (d_code < 0);
    const float centre_s8 = (is_plain ? 128.0f : ((float) dp->centre256 * (1.0f / 256.0f))) - 128.0f;
    const float unit      = is_plain ? 1.0f : dp->unit;

    uint32_t sign_mask = 0u;
    if (d_rot_out == 128 && dp->off_out_signs != UINT64_MAX) {
        const uint32_t * const out_signs = reinterpret_cast<const uint32_t *>(base + dp->off_out_signs);
        sign_mask                        = (out_signs[raw_ep >> 5] >> (raw_ep & 31)) & 0xFu;
    }
    const bool do_fwht128 = (d_rot_out == 128);

    Q4_UNROLL for (int32_t jt = 0; jt < 8; ++jt) {
        const int32_t lt = t_base + jt;
        if (lt >= tn) {
            break;
        }
        const int32_t rid  = rid0 + lt;
        const float   us   = unit * a.x_scale[rid];
        const float   bias = centre_s8 * (float) a.x_sum[rid];
        float         v0, v1, v2, v3;
        q4k_fitq_epi_128_warp32(it, lane, acc[0][jt], acc[1][jt], acc[2][jt], acc[3][jt], bias, us, sr0, sr1, sr2, sr3,
                                do_fwht128, sign_mask, v0, v1, v2, v3);
        const int32_t oc = oc0 + lt;
        q4k_fitq_store_epi(a.mm, log_r0 + r_base + 0, oc, v0);
        q4k_fitq_store_epi(a.mm, log_r0 + r_base + 1, oc, v1);
        q4k_fitq_store_epi(a.mm, log_r0 + r_base + 2, oc, v2);
        q4k_fitq_store_epi(a.mm, log_r0 + r_base + 3, oc, v3);
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}
