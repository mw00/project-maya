// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// gpu/q4k_fitq_dp4a.h - Portable FITQ 1.0 fast A8 dp4a kernels (decode/verify T <= 8, non-MMA prefill fallback,
// and shared output FWHT / split-K finalize). Compiles identically across CUDA, HIP, SYCL, and CPU emulation.
// Zero Q4_WARP assumptions, zero arch-name checks, zero FP64, zero GNU extensions.
// Split-K (ks) is sized from q4_gpu_caps and NEVER depends on T within T <= 8; split-K partials are exact int32_t,
// so off == mtp == on and MAYA_Q4_GPU_N_SM_OVERRIDE=36/170 stay bit-identical.

#pragma once

#include "q4_gpu.h"
#include "q4k_fitq_canon.h"

#include <cstddef>
#include <cstdint>

struct q4a_fitq_dp4a {
    q4a_mm                     mm{};             // 2-D dense or grouped tile descriptor (modes 0, 2)
    q4_wdesc                   w{};              // MoE weight descriptor (mode 1)
    const int32_t *            xq       = nullptr;  // packed int8 rotated activations [rows][K / 4]
    const float *              x_scale  = nullptr;  // per-row activation scale [rows]
    const int32_t *            x_sum    = nullptr;  // per-row exact sum of int8 xq [rows]
    int32_t *                  part_i32 = nullptr;  // split-K / pre-FWHT int32 partials [ks][rows][N]
    const int32_t *            sel      = nullptr;  // MoE expert ids [T][lsel] (mode 1)
    int32_t                    t_off    = 0;        // starting token / tile offset
    int32_t                    t_count  = 0;        // tokens in chunk (modes 0, 1) or tiles in batch (mode 2)
    int32_t                    k_il     = 1;        // active experts per token (mode 1)
    int32_t                    lsel     = 0;        // stride of sel (mode 1)
    int32_t                    ks       = 1;        // split-K factor (exact int32 reduction)
    int32_t                    total_rows = 0;      // stride between ks planes in part_i32
    int32_t                    mode     = 0;        // 0 = 2-D dense, 1 = per-slot MoE, 2 = grouped MoE tiles
    int32_t                    shared_x = 0;        // mode 1: 1 when all experts share one rotated input per token
    int32_t                    direct_out = 0;      // mode 0 only: 1 when ks == 1 && rot_out <= 1 (skip finalize)
};

struct q4a_fitq_fin {
    q4a_mm                     mm{};             // 2-D dense or grouped tile descriptor (modes 0, 2)
    q4_wdesc                   w{};              // MoE weight descriptor (mode 1)
    float *                    y        = nullptr;  // MoE output buffer (mode 1)
    const int32_t *            part_i32 = nullptr;  // int32 partials [ks][total_rows][N] (mutually exclusive w/ f32)
    const float *              part_f32 = nullptr;  // pre-scaled float pre-FWHT buffer [total_rows][N] (for FP16 TC)
    const float *              x_scale  = nullptr;  // [total_rows] or [t_count] when shared_x
    const int32_t *            x_sum    = nullptr;  // [total_rows] or [t_count] when shared_x
    const int32_t *            sel      = nullptr;  // MoE expert ids [T][lsel] (mode 1)
    int32_t                    t_off    = 0;
    int32_t                    t_count  = 0;
    int32_t                    k_il     = 1;
    int32_t                    lsel     = 0;
    int32_t                    ldy      = 0;
    int32_t                    ks       = 1;
    int32_t                    total_rows = 0;
    int32_t                    blk_rows = 16;
    int32_t                    mode     = 0;        // 0 = 2-D dense, 1 = per-slot MoE, 2 = grouped MoE tiles
    int32_t                    shared_x = 0;
};

constexpr int q4k_fitq_dp4a_nt = 256;  // 4 K-tile groups x 64 threads (multiple of 64, <= Q4_NT_MAX)
constexpr int q4k_fitq_fin_nt  = 128;  // 128 threads per rot_out block (multiple of 64)

Q4_HD size_t q4k_fitq_dp4a_lds() {
    // 256 int32_t reduction buffer (1024 B); weight tiles stream directly through L1 with zero K-loop barriers
    return q4k_fitq_align16((size_t) q4k_fitq_dp4a_nt * sizeof(int32_t));
}

Q4_HD size_t q4k_fitq_fin_lds(int32_t blk_rows) {
    return q4k_fitq_align16((size_t) blk_rows * sizeof(float));
}

// Adaptive split-K planner driven by q4_gpu_caps.
// Depends ONLY on (N, n_slots, K, caps) — NEVER on T within T <= 8 — so drafting off == mtp == on stays bit-exact.
inline int32_t q4k_fitq_plan_ks(int32_t N, int32_t n_slots, int32_t K, const q4_gpu_caps * caps,
                                uint64_t max_part_i32, int32_t total_rows) {
    const int32_t n_strips = N / 16;
    const int32_t n_kt     = K / 16;
    if (n_strips <= 0 || n_slots <= 0 || n_kt <= 8) {
        return 1;
    }
    const int     eff_cu      = (caps != nullptr && caps->n_cu > 0) ? caps->n_cu : 32;
    const int64_t target_ctas = (int64_t) (eff_cu * 4 > 128 ? eff_cu * 4 : 128);
    const int64_t active      = (int64_t) n_strips * (int64_t) n_slots;
    int32_t       ks          = (int32_t) ((target_ctas + active - 1) / active);
    int32_t       max_ks      = n_kt / 16;  // >= 16 K-tiles (1 full 16-tile iteration) per split
    if (max_ks > 8) {
        max_ks = 8;
    }
    if (total_rows > 0 && N > 0) {
        const uint64_t per_ks = (uint64_t) total_rows * (uint64_t) N;
        if (per_ks > 0 && max_part_i32 / per_ks < (uint64_t) max_ks) {
            max_ks = (int32_t) (max_part_i32 / per_ks);
        }
    }
    if (max_ks < 1) {
        max_ks = 1;
    }
    if (ks < 1) {
        ks = 1;
    } else if (ks > max_ks) {
        ks = max_ks;
    }
    return ks;
}

// Helper: compute 16-row strip dot products over K-tiles [kt0, kt1) for tc_n <= TC rows starting at xq_base
// (row stride = k4_stride int32s), reducing into red_i[0..15] for each token and writing direct or part_i32.
template <int NT, int TC>
Q4_DEV void q4k_fitq_dp4a_strip_run(const q4_item & it, int32_t * red_i, const uint8_t * base,
                                    const q4_fitq_slice_desc & d, int32_t K, int32_t N, int32_t log_r0, int32_t kt0,
                                    int32_t kt1, const int32_t * xq_base, int32_t k4_stride, int32_t tc_n,
                                    int32_t ks_idx, int32_t row_id0, int32_t total_rows, int32_t * part_i32,
                                    bool direct_out, const q4a_fitq_dp4a & a) {
    static_assert(NT == 256, "q4k_fitq_dp4a_strip_run: requires NT == 256");
    const int tid = it.tid();
    const int tg  = tid >> 4;  // 0..15: K-tile group (16 K-tiles in flight = 256 cols/iter, zero K-loop barriers)
    const int rr  = tid & 15;  // 0..15: row in 16-row strip

    const int32_t log_blk = (d.row_block > 0) ? (log_r0 / d.row_block) : 0;
    const int32_t raw_blk = (d.rows_map != nullptr) ? d.rows_map[log_blk] : log_blk;
    const int32_t raw_r0  = (d.row_block > 0) ? (raw_blk * d.row_block + (log_r0 - log_blk * d.row_block)) : log_r0;
    const int32_t raw_rt  = raw_r0 >> 4;
    const int32_t n_kt    = K >> 4;
    const int32_t nw      = d.code >= 0 ? q4k_fitq_tile_words(d.code) : 0;
    const int32_t tb      = nw * 4;

    int32_t acc[TC];
    Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
        acc[ti] = 0;
    }

    if (d.code >= 0) {
        const uint8_t * const streams = base + d.off_streams + (uint64_t) raw_rt * (uint64_t) n_kt * (uint64_t) tb;
        for (int32_t kt = kt0 + tg; kt < kt1; kt += 16) {
            const uint32_t * tw   = reinterpret_cast<const uint32_t *>(streams + (uint64_t) kt * (uint64_t) tb);
            const int32_t    k4_0 = kt << 2;
            Q4_UNROLL for (int32_t c4 = 0; c4 < 4; ++c4) {
                const uint32_t q  = q4k_fitq_decode_step(d.code, tw, (rr << 2) + c4);
                const int32_t  qs = (int32_t) (q ^ 0x80808080u);
                const int32_t  k4 = k4_0 + c4;
                Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                    if (ti < tc_n) {
                        acc[ti] = q4_dp4a(qs, xq_base[(int64_t) ti * k4_stride + k4], acc[ti]);
                    }
                }
            }
        }
    } else {
        // plain8: raw row-major uint8_t [raw_n_out, K]
        const uint8_t * const row_ptr = base + d.off_streams + (uint64_t) (raw_r0 + rr) * (uint64_t) K;
        for (int32_t kt = kt0 + tg; kt < kt1; kt += 16) {
            const uint32_t * qw   = reinterpret_cast<const uint32_t *>(row_ptr + (uint64_t) (kt << 4));
            const int32_t    k4_0 = kt << 2;
            Q4_UNROLL for (int32_t c4 = 0; c4 < 4; ++c4) {
                const int32_t qs = (int32_t) (qw[c4] ^ 0x80808080u);
                const int32_t k4 = k4_0 + c4;
                Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                    if (ti < tc_n) {
                        acc[ti] = q4_dp4a(qs, xq_base[(int64_t) ti * k4_stride + k4], acc[ti]);
                    }
                }
            }
        }
    }

    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const bool             is_plain  = (d.code < 0);
    const float            centre_s8 = (is_plain ? 128.0f : ((float) d.centre256 * (1.0f / 256.0f))) - 128.0f;
    const float            unit      = is_plain ? 1.0f : d.unit;

    for (int ti = 0; ti < tc_n; ++ti) {
        red_i[tid] = acc[ti];
        q4_sync(it);
        if (tid < 16) {
            const int r   = tid;
            int32_t   sum = 0;
            Q4_UNROLL for (int g = 0; g < 16; ++g) {
                sum += red_i[g * 16 + r];
            }
            const int32_t rid = row_id0 + ti;
            if (direct_out) {
                const float sr  = q4_f16_to_f32(s_row_ptr[raw_r0 + r]);
                const float val = ((float) sum - centre_s8 * (float) a.x_sum[rid]) * (unit * a.x_scale[rid] * sr);
                q4k_fitq_store_epi(a.mm, log_r0 + r, a.t_off + rid, val);
            } else {
                part_i32[((int64_t) ks_idx * total_rows + rid) * N + log_r0 + r] = sum;
            }
        }
        q4_sync(it);
    }
}

// Kernel body: fast A8 dp4a matmul (modes 0 = 2-D dense, 1 = per-slot MoE, 2 = grouped MoE tiles).
// Grid:
//   mode 0: (N / 16, ks, ceil(t_count / TC))
//   mode 1: (N / 16, ks, t_count * k_il)   [with TC == 1]
//   mode 2: (N / 16, ks, t_count)          [loops over nc <= 64 slots in tile in chunks of TC]
template <int NT, int TC>
Q4_DEV void q4k_fitq_dp4a_mm(const q4_item & it, unsigned char * lds, const q4a_fitq_dp4a & a) {
    static_assert(NT == 256, "q4k_fitq_dp4a_mm: requires NT == 256");
    int32_t * const red_i = q4_lds_take<int32_t>(lds, (size_t) NT);

    const int32_t log_r0 = it.bx() * 16;
    const int32_t ks_idx = it.by();
    if (ks_idx >= a.ks) {
        return;
    }

    if (a.mode == 0) {
        const int32_t N = a.mm.w.n_out;
        const int32_t K = a.mm.w.n_in;
        if (log_r0 >= N) {
            return;
        }
        const int32_t local_t0 = it.bz() * TC;
        if (local_t0 >= a.t_count) {
            return;
        }
        const uint8_t * const base = a.mm.w.data;
        if (base == nullptr) {
            return;
        }
        const int32_t tc_n = (a.t_count - local_t0) < TC ? (a.t_count - local_t0) : TC;
        const int32_t n_kt = K >> 4;
        const int32_t kt0  = (ks_idx * n_kt) / a.ks;
        const int32_t kt1  = ((ks_idx + 1) * n_kt) / a.ks;
        const int32_t k4   = K >> 2;
        q4k_fitq_dp4a_strip_run<NT, TC>(it, red_i, base, a.mm.w.fitq[0], K, N, log_r0, kt0, kt1,
                                        a.xq + (int64_t) local_t0 * k4, k4, tc_n, ks_idx, local_t0, a.total_rows,
                                        a.part_i32, a.direct_out != 0, a);
        return;
    }

    if (a.mode == 1) {
        const int32_t N    = a.w.n_out;
        const int32_t K    = a.w.n_in;
        const int32_t slot = it.bz();
        if (log_r0 >= N || slot >= a.t_count * a.k_il) {
            return;
        }
        const int32_t lt = slot / a.k_il;
        const int32_t j  = slot - lt * a.k_il;
        const int32_t e  = a.sel[(int64_t) (a.t_off + lt) * a.lsel + j];
        const uint8_t * const base = a.w.experts != nullptr ? a.w.experts[e] : nullptr;
        if (base == nullptr) {
            return;
        }
        const int32_t n_kt   = K >> 4;
        const int32_t kt0    = (ks_idx * n_kt) / a.ks;
        const int32_t kt1    = ((ks_idx + 1) * n_kt) / a.ks;
        const int32_t k4     = K >> 2;
        const int32_t x_slot = a.shared_x != 0 ? lt : slot;
        q4k_fitq_dp4a_strip_run<NT, 1>(it, red_i, base, a.w.fitq[e], K, N, log_r0, kt0, kt1,
                                       a.xq + (int64_t) x_slot * k4, k4, 1, ks_idx, slot, a.total_rows, a.part_i32,
                                       false, a);
        return;
    }

    // Mode 2: grouped MoE tiles (bz = local tile index in [0, a.t_count))
    const int32_t N   = a.mm.w.n_out;
    const int32_t K   = a.mm.w.n_in;
    const int32_t lti = it.bz();
    if (log_r0 >= N || lti >= a.t_count) {
        return;
    }
    const int32_t ti = a.t_off + lti;
    const int32_t e  = a.mm.tiles[3 * ti + 0];
    const int32_t nc = a.mm.tiles[3 * ti + 2];
    if (e < 0 || nc <= 0) {
        return;
    }
    const uint8_t * const base = a.mm.w.experts != nullptr ? a.mm.w.experts[e] : nullptr;
    if (base == nullptr) {
        return;
    }
    const q4_fitq_slice_desc d    = a.mm.w.fitq[e];
    const int32_t            n_kt = K >> 4;
    const int32_t            kt0  = (ks_idx * n_kt) / a.ks;
    const int32_t            kt1  = ((ks_idx + 1) * n_kt) / a.ks;
    const int32_t            k4   = K >> 2;
    for (int32_t j0 = 0; j0 < nc; j0 += TC) {
        const int32_t tc_n = (nc - j0) < TC ? (nc - j0) : TC;
        const int32_t rid0 = lti * 64 + j0;
        q4k_fitq_dp4a_strip_run<NT, TC>(it, red_i, base, d, K, N, log_r0, kt0, kt1,
                                        a.xq + (int64_t) rid0 * k4, k4, tc_n, ks_idx, rid0, a.total_rows, a.part_i32,
                                        false, a);
    }
}

// Shared finalize kernel: reduces ks int32 partials (or reads pre-scaled float pre-FWHT buffer), applies exact
// inverse output FWHT + out_signs + epilogue / store.
// Grid:
//   mode 0: (N / blk_rows, t_count)
//   mode 1: (N / blk_rows, t_count * k_il)
//   mode 2: (N / blk_rows, t_count)   [loops over nc <= 64 slots in tile]
template <int NT>
Q4_DEV void q4k_fitq_a8_finalize(const q4_item & it, unsigned char * lds, const q4a_fitq_fin & a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_fitq_a8_finalize: NT must be multiple of 64, <= Q4_NT_MAX");
    float * const y_lds  = q4_lds_take<float>(lds, (size_t) a.blk_rows);
    const int32_t tid    = it.tid();
    const int32_t log_r0 = it.bx() * a.blk_rows;

    auto finish_row = [&](const uint8_t * base, const q4_fitq_slice_desc & d, int32_t N, int32_t rid, int32_t x_rid,
                          int32_t out_col, bool use_mm_epi) {
        const int32_t log_blk = (d.row_block > 0) ? (log_r0 / d.row_block) : 0;
        const int32_t raw_blk = (d.rows_map != nullptr) ? d.rows_map[log_blk] : log_blk;
        const int32_t raw_r0  = (d.row_block > 0) ? (raw_blk * d.row_block + (log_r0 - log_blk * d.row_block)) : log_r0;

        if (a.part_i32 != nullptr) {
            const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
            const bool             is_plain  = (d.code < 0);
            const float            centre_s8 = (is_plain ? 128.0f : ((float) d.centre256 * (1.0f / 256.0f))) - 128.0f;
            const float            unit      = is_plain ? 1.0f : d.unit;
            const float            xs        = a.x_scale[x_rid];
            const float            xsum_f    = (float) a.x_sum[x_rid];
            const float            us        = unit * xs;
            for (int32_t r = tid; r < a.blk_rows; r += NT) {
                int32_t dot = 0;
                for (int32_t s = 0; s < a.ks; ++s) {
                    dot += a.part_i32[((int64_t) s * a.total_rows + rid) * N + log_r0 + r];
                }
                const float sr = q4_f16_to_f32(s_row_ptr[raw_r0 + r]);
                y_lds[r]       = ((float) dot - centre_s8 * xsum_f) * (us * sr);
            }
        } else {
            const float * src = a.part_f32 + (int64_t) rid * N + log_r0;
            for (int32_t r = tid; r < a.blk_rows; r += NT) {
                y_lds[r] = src[r];
            }
        }
        q4_sync(it);

        if (d.rot_out > 1) {
            const int32_t half_b = d.rot_out >> 1;
            for (int32_t h = 1; h < d.rot_out; h <<= 1) {
                for (int32_t p = tid; p < half_b; p += NT) {
                    const int32_t lo = p & (h - 1);
                    const int32_t i0 = ((p - lo) << 1) + lo;
                    const int32_t i1 = i0 + h;
                    const float   u  = y_lds[i0];
                    const float   v  = y_lds[i1];
                    y_lds[i0]        = u + v;
                    y_lds[i1]        = u - v;
                }
                q4_sync(it);
            }
            const float            inv_sqrt  = q4k_fitq_inv_sqrt_pow2(d.rot_out);
            const uint32_t * const out_signs =
                d.off_out_signs != UINT64_MAX ? reinterpret_cast<const uint32_t *>(base + d.off_out_signs) : nullptr;
            for (int32_t r = tid; r < a.blk_rows; r += NT) {
                float v = y_lds[r] * inv_sqrt;
                if (out_signs != nullptr) {
                    const int32_t  b  = raw_r0 + r;
                    const uint32_t sw = out_signs[b >> 5];
                    if ((sw >> (b & 31)) & 1u) {
                        v = -v;
                    }
                }
                y_lds[r] = v;
            }
            q4_sync(it);
        }

        for (int32_t r = tid; r < a.blk_rows; r += NT) {
            if (use_mm_epi) {
                q4k_fitq_store_epi(a.mm, log_r0 + r, out_col, y_lds[r]);
            } else {
                a.y[(int64_t) out_col * a.ldy + log_r0 + r] = y_lds[r];
            }
        }
    };

    if (a.mode == 0) {
        const int32_t N   = a.mm.w.n_out;
        const int32_t rid = it.by();
        if (log_r0 >= N || rid >= a.t_count || a.mm.w.data == nullptr) {
            return;
        }
        finish_row(a.mm.w.data, a.mm.w.fitq[0], N, rid, rid, a.t_off + rid, true);
        return;
    }

    if (a.mode == 1) {
        const int32_t N    = a.w.n_out;
        const int32_t slot = it.by();
        if (log_r0 >= N || slot >= a.t_count * a.k_il) {
            return;
        }
        const int32_t lt = slot / a.k_il;
        const int32_t j  = slot - lt * a.k_il;
        const int32_t e  = a.sel[(int64_t) (a.t_off + lt) * a.lsel + j];
        const uint8_t * const base = a.w.experts != nullptr ? a.w.experts[e] : nullptr;
        if (base == nullptr) {
            return;
        }
        const int32_t x_rid = a.shared_x != 0 ? lt : slot;
        finish_row(base, a.w.fitq[e], N, slot, x_rid, slot, false);
        return;
    }

    // Mode 2: grouped MoE tiles (by = local tile index in [0, a.t_count))
    const int32_t N   = a.mm.w.n_out;
    const int32_t lti = it.by();
    if (log_r0 >= N || lti >= a.t_count) {
        return;
    }
    const int32_t ti = a.t_off + lti;
    const int32_t e  = a.mm.tiles[3 * ti + 0];
    const int32_t c0 = a.mm.tiles[3 * ti + 1];
    const int32_t nc = a.mm.tiles[3 * ti + 2];
    if (e < 0 || nc <= 0) {
        return;
    }
    const uint8_t * const base = a.mm.w.experts != nullptr ? a.mm.w.experts[e] : nullptr;
    if (base == nullptr) {
        return;
    }
    const q4_fitq_slice_desc d = a.mm.w.fitq[e];
    for (int32_t j = 0; j < nc; ++j) {
        const int32_t rid = lti * 64 + j;
        finish_row(base, d, N, rid, rid, c0 + j, true);
        q4_sync(it);
    }
}
