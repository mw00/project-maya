// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// gpu/q4k_head_p4.h - Pascal (sm_61..69) in-place 2-stage bit-plane output head (plain8) + device greedy argmax.
// Compiled ONLY inside gpu/q4g_p4.cu for sm_6x architectures (zero code emitted for sm_70..120).
//
// Weight layout in [off_streams .. off_streams + raw_n_out * K):
//   Plane H: [0 .. raw_n_out * (K/2))              - high nibbles hu = u >> 4
//   Plane L: [raw_n_out * (K/2) .. raw_n_out * K)  - low  nibbles lu = u & 0x0F
// Within each row, 8 consecutive columns k..k+7 pack into one uint32_t:
//   low  nibbles (word & 0x0F0F0F0F) hold elements [0..3]
//   high nibbles ((word >> 4) & 0x0F0F0F0F) hold elements [4..7]
// Exact byte reconstruction:
//   u0 = ((h & 0x0F0F0F0F) << 4) | (l & 0x0F0F0F0F), w0 = u0 ^ 0x80808080
//   u1 = (h & 0xF0F0F0F0) | ((l >> 4) & 0x0F0F0F0F), w1 = u1 ^ 0x80808080
// Bit-identical to plain8 q4k_fitq_cu_slab128_body for both full-logits and 2-stage greedy argmax.

#pragma once

#include "q4_gpu.h"
#include "q4a_mm.h"
#include "q4k_fitq_dp4a.h"

#include <cstdint>

struct q4a_p4_bp_head {
    q4a_mm           mm{};
    const int32_t *  xq        = nullptr;
    const float *    x_scale   = nullptr;
    const int32_t *  x_sum     = nullptr;
    float            max_lo_n2 = 0.0f;     // global ceiling of ||lu - 7.5||_2 + 0.5 across vocab rows
    int32_t          raw_n_out = 0;
    int32_t          t_off     = 0;
    int32_t          t_count   = 0;
};

struct q4a_p4_bp_scratch {
    float *   x_l2      = nullptr;  // [8]
    int32_t * nonfinite = nullptr;  // [8]
    float *   blk_est   = nullptr;  // [8 * max_blocks]
    int32_t * blk_id    = nullptr;  // [8 * max_blocks]
    float *   blk_lb    = nullptr;  // [8 * max_blocks]
    float *   thresh    = nullptr;  // [8]
    int32_t * seed_id   = nullptr;  // [8]
    float *   seed_val  = nullptr;  // [8]
    uint32_t * cnt      = nullptr;  // [8]
    int32_t * surv      = nullptr;  // [8 * surv_cap]
    float *   s2_val    = nullptr;  // [8 * s2_blocks]
    int32_t * s2_id     = nullptr;  // [8 * s2_blocks]
    int32_t   max_blocks = 0;
    int32_t   surv_cap   = 0;
    int32_t   s2_blocks  = 0;
};

constexpr int q4k_p4_bp_nt = 256;

static __device__ __forceinline__ int32_t q4k_p4_dp4a(int32_t a, int32_t b, int32_t c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
    // sm_60 (Tesla P100) has no hardware dp4a: four PTX vmad.s32.s32.s32 (same form as include/maya/kernels/dp4a.hpp).
    int32_t r = c;
    asm("vmad.s32.s32.s32 %0, %1.b0, %2.b0, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b1, %2.b1, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b2, %2.b2, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b3, %2.b3, %0;"
        : "+r"(r) : "r"(a), "r"(b));
    return r;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    return q4_dp4a(a, b, c);
#endif
}

static __device__ __forceinline__ int32_t q4k_p4_bp_raw_row(
    int32_t row, int32_t d_row_blk, const int32_t * d_rows_map) {
    if (d_row_blk <= 0) {
        return row;
    }
    const int32_t lb = row / d_row_blk;
    const int32_t rb = (d_rows_map != nullptr) ? d_rows_map[lb] : lb;
    return rb * d_row_blk + (row - lb * d_row_blk);
}

static __device__ __forceinline__ bool q4k_p4_bp_better(float v, int32_t id, float bv, int32_t bid) {
    return (v > bv) || (v == bv && id < bid);
}

static __device__ __forceinline__ int32_t q4k_p4_bp_exact_row_warp(
    const q4_item & it, const uint8_t * hp, const uint8_t * lp, const int32_t * xq_row, int32_t half_k) {
    const int32_t lane = it.tid() & 31;
    int32_t       acc  = 0;
    for (int32_t off = lane * 16; off < half_k; off += 512) {
        const uint4 hv  = __ldg(reinterpret_cast<const uint4 *>(hp + off));
        const uint4 lv  = __ldg(reinterpret_cast<const uint4 *>(lp + off));
        const int4  xv0 = __ldg(reinterpret_cast<const int4 *>(xq_row + (off >> 1)));
        const int4  xv1 = __ldg(reinterpret_cast<const int4 *>(xq_row + (off >> 1) + 4));

        const int32_t w0 = (int32_t) ((((hv.x & 0x0F0F0F0Fu) << 4) | (lv.x & 0x0F0F0F0Fu)) ^ 0x80808080u);
        const int32_t w1 = (int32_t) (((hv.x & 0xF0F0F0F0u) | ((lv.x >> 4) & 0x0F0F0F0Fu)) ^ 0x80808080u);
        const int32_t w2 = (int32_t) ((((hv.y & 0x0F0F0F0Fu) << 4) | (lv.y & 0x0F0F0F0Fu)) ^ 0x80808080u);
        const int32_t w3 = (int32_t) (((hv.y & 0xF0F0F0F0u) | ((lv.y >> 4) & 0x0F0F0F0Fu)) ^ 0x80808080u);
        const int32_t w4 = (int32_t) ((((hv.z & 0x0F0F0F0Fu) << 4) | (lv.z & 0x0F0F0F0Fu)) ^ 0x80808080u);
        const int32_t w5 = (int32_t) (((hv.z & 0xF0F0F0F0u) | ((lv.z >> 4) & 0x0F0F0F0Fu)) ^ 0x80808080u);
        const int32_t w6 = (int32_t) ((((hv.w & 0x0F0F0F0Fu) << 4) | (lv.w & 0x0F0F0F0Fu)) ^ 0x80808080u);
        const int32_t w7 = (int32_t) (((hv.w & 0xF0F0F0F0u) | ((lv.w >> 4) & 0x0F0F0F0Fu)) ^ 0x80808080u);

        acc = q4k_p4_dp4a(w0, xv0.x, acc);
        acc = q4k_p4_dp4a(w1, xv0.y, acc);
        acc = q4k_p4_dp4a(w2, xv0.z, acc);
        acc = q4k_p4_dp4a(w3, xv0.w, acc);
        acc = q4k_p4_dp4a(w4, xv1.x, acc);
        acc = q4k_p4_dp4a(w5, xv1.y, acc);
        acc = q4k_p4_dp4a(w6, xv1.z, acc);
        acc = q4k_p4_dp4a(w7, xv1.w, acc);
    }
    acc += q4_shfl_xor(it, acc, 16);
    acc += q4_shfl_xor(it, acc, 8);
    acc += q4_shfl_xor(it, acc, 4);
    acc += q4_shfl_xor(it, acc, 2);
    acc += q4_shfl_xor(it, acc, 1);
    return acc;
}

// ----------------------------------------------------------------------------------------------------------------
// Full-logits exact reconstruction over Plane H + Plane L (temp > 0, --dump-logits, MTP draft_vocab prefix, etc.)
// ----------------------------------------------------------------------------------------------------------------
template <int TC>
static __device__ __forceinline__ void q4k_p4_bp_head_full_body(
    const q4_item & it, unsigned char * lds, const q4a_p4_bp_head & a) {
    const int32_t tid   = it.tid();
    const int32_t wid   = tid >> 5;
    const int32_t lane  = tid & 31;
    const int32_t sub   = lane & 7;
    const int32_t r_grp = lane >> 3;  // 0..3

    const int32_t K      = a.mm.w.n_in;
    const int32_t N      = a.mm.w.n_out;
    const int32_t k4     = K >> 2;
    const int32_t half_k = K >> 1;
    const int32_t t_blk  = it.bz() * TC;
    const int32_t tn     = (a.t_count - t_blk < TC) ? (a.t_count - t_blk) : TC;
    if (tn <= 0) {
        return;
    }
    const int32_t x_row0   = t_blk;
    const int32_t out_col0 = a.t_off + t_blk;
    const int32_t log_m0   = it.bx() * 128;

    const q4_fitq_slice_desc & d = a.mm.w.fitq[0];
    const uint8_t * const      base       = a.mm.w.data;
    const uint8_t * const      plane_h    = base + d.off_streams;
    const uint8_t * const      plane_l    = plane_h + (uint64_t) a.raw_n_out * (uint64_t) half_k;
    const uint16_t * const     s_row_ptr  = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const int32_t              d_row_blk  = d.row_block;
    const int32_t * const      d_rows_map = d.rows_map;

    int32_t * s_xq = reinterpret_cast<int32_t *>(lds);
    const bool use_smem_xq = (TC * k4 <= 4096);
    if (use_smem_xq) {
        for (int t = 0; t < tn; ++t) {
            const int32_t * src = a.xq + (int64_t) (x_row0 + t) * k4;
            int32_t *       dst = s_xq + t * k4;
            for (int32_t i = tid; i < k4; i += q4k_p4_bp_nt) {
                dst[i] = __ldg(src + i);
            }
        }
        q4_sync(it);
    }

    for (int32_t grp = 0; grp < 4; ++grp) {
        const int32_t row = log_m0 + wid * 16 + grp * 4 + r_grp;
        if (row >= N) {
            continue;
        }
        const int32_t   raw_r = q4k_p4_bp_raw_row(row, d_row_blk, d_rows_map);
        const uint8_t * hp    = plane_h + (uint64_t) raw_r * (uint64_t) half_k;
        const uint8_t * lp    = plane_l + (uint64_t) raw_r * (uint64_t) half_k;

        int32_t pacc[TC];
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            pacc[t] = 0;
        }

        for (int32_t off = sub * 16; off < half_k; off += 128) {
            const uint4   hv = __ldg(reinterpret_cast<const uint4 *>(hp + off));
            const uint4   lv = __ldg(reinterpret_cast<const uint4 *>(lp + off));
            const int32_t w0 = (int32_t) ((((hv.x & 0x0F0F0F0Fu) << 4) | (lv.x & 0x0F0F0F0Fu)) ^ 0x80808080u);
            const int32_t w1 = (int32_t) (((hv.x & 0xF0F0F0F0u) | ((lv.x >> 4) & 0x0F0F0F0Fu)) ^ 0x80808080u);
            const int32_t w2 = (int32_t) ((((hv.y & 0x0F0F0F0Fu) << 4) | (lv.y & 0x0F0F0F0Fu)) ^ 0x80808080u);
            const int32_t w3 = (int32_t) (((hv.y & 0xF0F0F0F0u) | ((lv.y >> 4) & 0x0F0F0F0Fu)) ^ 0x80808080u);
            const int32_t w4 = (int32_t) ((((hv.z & 0x0F0F0F0Fu) << 4) | (lv.z & 0x0F0F0F0Fu)) ^ 0x80808080u);
            const int32_t w5 = (int32_t) (((hv.z & 0xF0F0F0F0u) | ((lv.z >> 4) & 0x0F0F0F0Fu)) ^ 0x80808080u);
            const int32_t w6 = (int32_t) ((((hv.w & 0x0F0F0F0Fu) << 4) | (lv.w & 0x0F0F0F0Fu)) ^ 0x80808080u);
            const int32_t w7 = (int32_t) (((hv.w & 0xF0F0F0F0u) | ((lv.w >> 4) & 0x0F0F0F0Fu)) ^ 0x80808080u);
            const int32_t xoff = off >> 1;
            Q4_UNROLL for (int t = 0; t < TC; ++t) {
                if (t < tn) {
                    const int32_t * xp = use_smem_xq ? (s_xq + t * k4 + xoff)
                                                     : (a.xq + (int64_t) (x_row0 + t) * k4 + xoff);
                    const int4 xv0 = *reinterpret_cast<const int4 *>(xp);
                    const int4 xv1 = *reinterpret_cast<const int4 *>(xp + 4);
                    pacc[t]        = q4k_p4_dp4a(w0, xv0.x, pacc[t]);
                    pacc[t]        = q4k_p4_dp4a(w1, xv0.y, pacc[t]);
                    pacc[t]        = q4k_p4_dp4a(w2, xv0.z, pacc[t]);
                    pacc[t]        = q4k_p4_dp4a(w3, xv0.w, pacc[t]);
                    pacc[t]        = q4k_p4_dp4a(w4, xv1.x, pacc[t]);
                    pacc[t]        = q4k_p4_dp4a(w5, xv1.y, pacc[t]);
                    pacc[t]        = q4k_p4_dp4a(w6, xv1.z, pacc[t]);
                    pacc[t]        = q4k_p4_dp4a(w7, xv1.w, pacc[t]);
                }
            }
        }
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            pacc[t] += q4_shfl_xor(it, pacc[t], 4);
            pacc[t] += q4_shfl_xor(it, pacc[t], 2);
            pacc[t] += q4_shfl_xor(it, pacc[t], 1);
        }
        if (sub == 0) {
            const float sr = q4_f16_to_f32(s_row_ptr[raw_r]);
            Q4_UNROLL for (int t = 0; t < TC; ++t) {
                if (t < tn) {
                    const float val = (float) pacc[t] * (a.x_scale[x_row0 + t] * sr);
                    q4k_fitq_store_epi(a.mm, row, out_col0 + t, val);
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Stage 0: Compute ||xq[t]||_2 and initialize nonfinite flag (1 CTA, 256 threads = 8 warps, 1 warp per token t)
// ----------------------------------------------------------------------------------------------------------------
static __device__ __forceinline__ void q4k_p4_bp_x_l2_body(
    const q4_item & it, const q4a_p4_bp_head & a, const q4a_p4_bp_scratch & sc) {
    const int32_t wid  = it.tid() >> 5;
    const int32_t lane = it.tid() & 31;
    if (wid >= a.t_count) {
        return;
    }
    const int32_t   k4  = a.mm.w.n_in >> 2;
    const int32_t * xp  = a.xq + (int64_t) wid * k4;
    int32_t         s2  = 0;
    for (int32_t i = lane; i < k4; i += 32) {
        const int32_t v = xp[i];
        s2              = q4k_p4_dp4a(v, v, s2);
    }
    s2 += q4_shfl_xor(it, s2, 16);
    s2 += q4_shfl_xor(it, s2, 8);
    s2 += q4_shfl_xor(it, s2, 4);
    s2 += q4_shfl_xor(it, s2, 2);
    s2 += q4_shfl_xor(it, s2, 1);
    if (lane == 0) {
        const float xs       = a.x_scale[wid];
        sc.x_l2[wid]         = sqrtf((float) s2);
        sc.nonfinite[wid]    = isfinite(xs) ? 0 : 1;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Stage 1: Plane H scan only (242.5 MiB) -> write UB[t][row] to a.mm.y, emit per-block (max_est, seed_id, max_lb)
// ----------------------------------------------------------------------------------------------------------------
template <int TC>
static __device__ __forceinline__ void q4k_p4_bp_stage1_body(
    const q4_item & it, unsigned char * lds, const q4a_p4_bp_head & a, const q4a_p4_bp_scratch & sc) {
    const int32_t tid   = it.tid();
    const int32_t wid   = tid >> 5;
    const int32_t lane  = tid & 31;
    const int32_t sub   = lane & 7;
    const int32_t r_grp = lane >> 3;  // 0..3

    const int32_t K      = a.mm.w.n_in;
    const int32_t N      = a.mm.w.n_out;
    const int32_t k4     = K >> 2;
    const int32_t half_k = K >> 1;
    const int32_t tn     = a.t_count;
    const int32_t bid    = it.bx();
    const int32_t log_m0 = bid * 128;

    const q4_fitq_slice_desc & d          = a.mm.w.fitq[0];
    const uint8_t * const      base       = a.mm.w.data;
    const uint8_t * const      plane_h    = base + d.off_streams;
    const uint16_t * const     s_row_ptr  = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const int32_t              d_row_blk  = d.row_block;
    const int32_t * const      d_rows_map = d.rows_map;

    int32_t * s_xq = reinterpret_cast<int32_t *>(lds);
    const bool use_smem_xq = (TC * k4 <= 4096);
    if (use_smem_xq) {
        for (int t = 0; t < tn; ++t) {
            const int32_t * src = a.xq + (int64_t) t * k4;
            int32_t *       dst = s_xq + t * k4;
            for (int32_t i = tid; i < k4; i += q4k_p4_bp_nt) {
                dst[i] = __ldg(src + i);
            }
        }
        q4_sync(it);
    }

    float xs_arr[TC], xsum_arr[TC], xl2_arr[TC];
    float best_est[TC], best_lb[TC];
    int32_t best_id[TC];
    Q4_UNROLL for (int t = 0; t < TC; ++t) {
        xs_arr[t]   = (t < tn) ? a.x_scale[t] : 0.0f;
        xsum_arr[t] = (t < tn) ? (float) a.x_sum[t] : 0.0f;
        xl2_arr[t]  = (t < tn) ? sc.x_l2[t] : 0.0f;
        best_est[t] = q4_neg_inf();
        best_lb[t]  = q4_neg_inf();
        best_id[t]  = N;
    }
    int32_t any_nf = 0;

    for (int32_t grp = 0; grp < 4; ++grp) {
        const int32_t row = log_m0 + wid * 16 + grp * 4 + r_grp;
        if (row >= N) {
            continue;
        }
        const int32_t   raw_r = q4k_p4_bp_raw_row(row, d_row_blk, d_rows_map);
        const uint8_t * hp    = plane_h + (uint64_t) raw_r * (uint64_t) half_k;

        int32_t pacc[TC];
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            pacc[t] = 0;
        }

        for (int32_t off = sub * 16; off < half_k; off += 128) {
            const uint4   hv   = __ldg(reinterpret_cast<const uint4 *>(hp + off));
            const int32_t h0   = (int32_t) (hv.x & 0x0F0F0F0Fu);
            const int32_t h1   = (int32_t) ((hv.x >> 4) & 0x0F0F0F0Fu);
            const int32_t h2   = (int32_t) (hv.y & 0x0F0F0F0Fu);
            const int32_t h3   = (int32_t) ((hv.y >> 4) & 0x0F0F0F0Fu);
            const int32_t h4   = (int32_t) (hv.z & 0x0F0F0F0Fu);
            const int32_t h5   = (int32_t) ((hv.z >> 4) & 0x0F0F0F0Fu);
            const int32_t h6   = (int32_t) (hv.w & 0x0F0F0F0Fu);
            const int32_t h7   = (int32_t) ((hv.w >> 4) & 0x0F0F0F0Fu);
            const int32_t xoff = off >> 1;
            Q4_UNROLL for (int t = 0; t < TC; ++t) {
                if (t < tn) {
                    const int32_t * xp = use_smem_xq ? (s_xq + t * k4 + xoff)
                                                     : (a.xq + (int64_t) t * k4 + xoff);
                    const int4 xv0 = *reinterpret_cast<const int4 *>(xp);
                    const int4 xv1 = *reinterpret_cast<const int4 *>(xp + 4);
                    pacc[t]        = q4k_p4_dp4a(h0, xv0.x, pacc[t]);
                    pacc[t]        = q4k_p4_dp4a(h1, xv0.y, pacc[t]);
                    pacc[t]        = q4k_p4_dp4a(h2, xv0.z, pacc[t]);
                    pacc[t]        = q4k_p4_dp4a(h3, xv0.w, pacc[t]);
                    pacc[t]        = q4k_p4_dp4a(h4, xv1.x, pacc[t]);
                    pacc[t]        = q4k_p4_dp4a(h5, xv1.y, pacc[t]);
                    pacc[t]        = q4k_p4_dp4a(h6, xv1.z, pacc[t]);
                    pacc[t]        = q4k_p4_dp4a(h7, xv1.w, pacc[t]);
                }
            }
        }
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            pacc[t] += q4_shfl_xor(it, pacc[t], 4);
            pacc[t] += q4_shfl_xor(it, pacc[t], 2);
            pacc[t] += q4_shfl_xor(it, pacc[t], 1);
        }
        if (sub == 0) {
            const float sr = q4_f16_to_f32(s_row_ptr[raw_r]);
            const float ln = a.max_lo_n2;
            if (!isfinite(sr)) {
                any_nf = 1;
            }
            Q4_UNROLL for (int t = 0; t < TC; ++t) {
                if (t < tn) {
                    const float sc_f = xs_arr[t] * sr;
                    const float est  = (16.0f * (float) pacc[t] - 120.5f * xsum_arr[t]) * sc_f;
                    const float err  = ln * xl2_arr[t] * fabsf(sc_f) * 1.002f + 1e-2f;
                    const float ub   = est + err;
                    const float lb   = est - err;
                    if (!isfinite(ub) || !isfinite(lb)) {
                        any_nf = 1;
                    }
                    a.mm.y[(int64_t) t * a.mm.ldy + row] = ub;
                    if (q4k_p4_bp_better(est, row, best_est[t], best_id[t])) {
                        best_est[t] = est;
                        best_id[t]  = row;
                    }
                    if (lb > best_lb[t]) {
                        best_lb[t] = lb;
                    }
                }
            }
        }
    }

    if (any_nf) {
        for (int t = 0; t < tn; ++t) {
            atomicExch(&sc.nonfinite[t], 1);
        }
    }

    // Reduce CTA winners: only lanes 0, 8, 16, 24 hold valid values -> warp-reduce over offsets 8, 16
    q4_sync(it);  // reuse s_xq SMEM for tiny 8-warp reduction
    float *   s_est = reinterpret_cast<float *>(lds);
    int32_t * s_id  = reinterpret_cast<int32_t *>(s_est + 8 * TC);
    float *   s_lb  = reinterpret_cast<float *>(s_id + 8 * TC);

    Q4_UNROLL for (int t = 0; t < TC; ++t) {
        if (t < tn) {
            float   ve  = best_est[t];
            int32_t id  = best_id[t];
            float   vlb = best_lb[t];
            Q4_UNROLL for (int off = 16; off >= 8; off >>= 1) {
                const float   oe  = q4_shfl_xor(it, ve, off);
                const int32_t oid = q4_shfl_xor(it, id, off);
                const float   olb = q4_shfl_xor(it, vlb, off);
                if (q4k_p4_bp_better(oe, oid, ve, id)) {
                    ve = oe;
                    id = oid;
                }
                if (olb > vlb) {
                    vlb = olb;
                }
            }
            if (lane == 0) {
                s_est[t * 8 + wid] = ve;
                s_id[t * 8 + wid]  = id;
                s_lb[t * 8 + wid]  = vlb;
            }
        }
    }
    q4_sync(it);

    if (tid < tn) {
        const int32_t t   = tid;
        float         ve  = q4_neg_inf();
        int32_t       id  = N;
        float         vlb = q4_neg_inf();
        for (int w = 0; w < 8; ++w) {
            const float   we  = s_est[t * 8 + w];
            const int32_t wid_v = s_id[t * 8 + w];
            const float   wlb = s_lb[t * 8 + w];
            if (q4k_p4_bp_better(we, wid_v, ve, id)) {
                ve = we;
                id = wid_v;
            }
            if (wlb > vlb) {
                vlb = wlb;
            }
        }
        const int64_t idx = (int64_t) t * sc.max_blocks + bid;
        sc.blk_est[idx]   = ve;
        sc.blk_id[idx]    = id;
        sc.blk_lb[idx]    = vlb;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Stage 1.5: Reduce block winners -> evaluate exact seed_id -> write thresh[t], seed_id[t], seed_val[t], cnt[t]=0
// grid = (1, tn, 1), block = 256
// ----------------------------------------------------------------------------------------------------------------
static __device__ __forceinline__ void q4k_p4_bp_stage15_body(
    const q4_item & it, unsigned char * lds, const q4a_p4_bp_head & a, const q4a_p4_bp_scratch & sc,
    int32_t n_blocks) {
    const int32_t tid  = it.tid();
    const int32_t wid  = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t t    = it.by();
    const int32_t N    = a.mm.w.n_out;
    const int64_t base_idx = (int64_t) t * sc.max_blocks;

    float   ve  = q4_neg_inf();
    int32_t id  = N;
    float   vlb = q4_neg_inf();
    for (int32_t b = tid; b < n_blocks; b += q4k_p4_bp_nt) {
        const float   be  = sc.blk_est[base_idx + b];
        const int32_t bid = sc.blk_id[base_idx + b];
        const float   blb = sc.blk_lb[base_idx + b];
        if (q4k_p4_bp_better(be, bid, ve, id)) {
            ve = be;
            id = bid;
        }
        if (blb > vlb) {
            vlb = blb;
        }
    }
    Q4_UNROLL for (int off = 16; off >= 1; off >>= 1) {
        const float   oe  = q4_shfl_xor(it, ve, off);
        const int32_t oid = q4_shfl_xor(it, id, off);
        const float   olb = q4_shfl_xor(it, vlb, off);
        if (q4k_p4_bp_better(oe, oid, ve, id)) {
            ve = oe;
            id = oid;
        }
        if (olb > vlb) {
            vlb = olb;
        }
    }
    float *   s_est = reinterpret_cast<float *>(lds);
    int32_t * s_id  = reinterpret_cast<int32_t *>(s_est + 8);
    float *   s_lb  = reinterpret_cast<float *>(s_id + 8);
    if (lane == 0) {
        s_est[wid] = ve;
        s_id[wid]  = id;
        s_lb[wid]  = vlb;
    }
    q4_sync(it);

    if (wid == 0) {
        float   ge  = (lane < 8) ? s_est[lane] : q4_neg_inf();
        int32_t gid = (lane < 8) ? s_id[lane] : N;
        float   glb = (lane < 8) ? s_lb[lane] : q4_neg_inf();
        Q4_UNROLL for (int off = 4; off >= 1; off >>= 1) {
            const float   oe  = q4_shfl_xor(it, ge, off);
            const int32_t oid = q4_shfl_xor(it, gid, off);
            const float   olb = q4_shfl_xor(it, glb, off);
            if (q4k_p4_bp_better(oe, oid, ge, gid)) {
                ge  = oe;
                gid = oid;
            }
            if (olb > glb) {
                glb = olb;
            }
        }
        gid = __shfl_sync(0xFFFFFFFFu, gid, 0);
        glb = __shfl_sync(0xFFFFFFFFu, glb, 0);
        if (gid >= N) {
            gid = 0;
        }
        // Warp 0 evaluates exact 8-bit dot of seed row gid
        const q4_fitq_slice_desc & d       = a.mm.w.fitq[0];
        const int32_t              K       = a.mm.w.n_in;
        const int32_t              half_k  = K >> 1;
        const int32_t              raw_r   = q4k_p4_bp_raw_row(gid, d.row_block, d.rows_map);
        const uint8_t * const      base    = a.mm.w.data;
        const uint8_t * const      plane_h = base + d.off_streams;
        const uint8_t * const      plane_l = plane_h + (uint64_t) a.raw_n_out * (uint64_t) half_k;
        const uint16_t * const     s_row_p = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
        const int32_t              pacc    = q4k_p4_bp_exact_row_warp(
            it, plane_h + (uint64_t) raw_r * (uint64_t) half_k,
            plane_l + (uint64_t) raw_r * (uint64_t) half_k,
            a.xq + (int64_t) t * (K >> 2), half_k);
        if (lane == 0) {
            const float sr        = q4_f16_to_f32(s_row_p[raw_r]);
            const float exact_val = (float) pacc * (a.x_scale[t] * sr);
            sc.seed_id[t]         = gid;
            sc.seed_val[t]        = exact_val;
            sc.thresh[t]          = (exact_val > glb) ? exact_val : glb;
            sc.cnt[t]             = 0u;
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Stage 2 Filter: Scan UB[t][0..N-1] via float4, compact surviving row indices into sc.surv[t]
// grid = (ceil(N / 1024), tn, 1), block = 256
// ----------------------------------------------------------------------------------------------------------------
static __device__ __forceinline__ void q4k_p4_bp_stage2_filter_body(
    const q4_item & it, const q4a_p4_bp_head & a, const q4a_p4_bp_scratch & sc) {
    const int32_t tid   = it.tid();
    const int32_t lane  = tid & 31;
    const int32_t t     = it.by();
    const int32_t N     = a.mm.w.n_out;
    const float   thr   = sc.thresh[t];
    const float * ub_p  = a.mm.y + (int64_t) t * a.mm.ldy;
    int32_t *     dst   = sc.surv + (int64_t) t * sc.surv_cap;
    const int32_t base4 = (it.bx() * q4k_p4_bp_nt + tid) * 4;

    float4 v{};
    bool   p[4] = {false, false, false, false};
    if (base4 + 3 < N) {
        v    = *reinterpret_cast<const float4 *>(ub_p + base4);
        p[0] = (v.x >= thr);
        p[1] = (v.y >= thr);
        p[2] = (v.z >= thr);
        p[3] = (v.w >= thr);
    } else {
        for (int i = 0; i < 4; ++i) {
            if (base4 + i < N) {
                p[i] = (ub_p[base4 + i] >= thr);
            }
        }
    }
    const uint32_t local_n = (uint32_t) p[0] + (uint32_t) p[1] + (uint32_t) p[2] + (uint32_t) p[3];
    // Warp prefix sum of local_n (0..4)
    uint32_t prefix = local_n;
    Q4_UNROLL for (int off = 1; off < 32; off <<= 1) {
        const uint32_t other = __shfl_up_sync(0xFFFFFFFFu, prefix, off);
        if (lane >= off) {
            prefix += other;
        }
    }
    const uint32_t warp_tot = __shfl_sync(0xFFFFFFFFu, prefix, 31);
    if (warp_tot == 0u) {
        return;
    }
    uint32_t warp_base = 0u;
    if (lane == 0) {
        warp_base = atomicAdd(&sc.cnt[t], warp_tot);
    }
    warp_base = __shfl_sync(0xFFFFFFFFu, warp_base, 0);
    uint32_t pos = warp_base + prefix - local_n;
    for (int i = 0; i < 4; ++i) {
        if (p[i]) {
            if (pos < (uint32_t) sc.surv_cap) {
                dst[pos] = base4 + i;
            }
            ++pos;
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Stage 2 Exact: Exact 8-bit evaluation over survivors (or full 0..N-1 on overflow), 1 warp per row
// grid = (s2_blocks, tn, 1), block = 256 (8 warps/CTA)
// ----------------------------------------------------------------------------------------------------------------
static __device__ __forceinline__ void q4k_p4_bp_stage2_exact_body(
    const q4_item & it, unsigned char * lds, const q4a_p4_bp_head & a, const q4a_p4_bp_scratch & sc) {
    const int32_t tid      = it.tid();
    const int32_t wid      = tid >> 5;
    const int32_t lane     = tid & 31;
    const int32_t t        = it.by();
    const int32_t bid      = it.bx();
    const int32_t N        = a.mm.w.n_out;
    const int32_t K        = a.mm.w.n_in;
    const int32_t half_k   = K >> 1;
    const uint32_t cnt     = sc.cnt[t];
    const bool    overflow = (cnt > (uint32_t) sc.surv_cap);
    const int32_t total    = overflow ? N : (int32_t) cnt;
    const int32_t * surv_p = sc.surv + (int64_t) t * sc.surv_cap;
    const int32_t * xq_row = a.xq + (int64_t) t * (K >> 2);
    const float     xs     = a.x_scale[t];

    const q4_fitq_slice_desc & d          = a.mm.w.fitq[0];
    const uint8_t * const      base       = a.mm.w.data;
    const uint8_t * const      plane_h    = base + d.off_streams;
    const uint8_t * const      plane_l    = plane_h + (uint64_t) a.raw_n_out * (uint64_t) half_k;
    const uint16_t * const     s_row_ptr  = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const int32_t              d_row_blk  = d.row_block;
    const int32_t * const      d_rows_map = d.rows_map;

    float   best_v  = q4_neg_inf();
    int32_t best_id = N;

    const int32_t w_stride = sc.s2_blocks * 8;
    for (int32_t idx = bid * 8 + wid; idx < total; idx += w_stride) {
        const int32_t row   = overflow ? idx : surv_p[idx];
        const int32_t raw_r = q4k_p4_bp_raw_row(row, d_row_blk, d_rows_map);
        const int32_t pacc  = q4k_p4_bp_exact_row_warp(
            it, plane_h + (uint64_t) raw_r * (uint64_t) half_k,
            plane_l + (uint64_t) raw_r * (uint64_t) half_k, xq_row, half_k);
        if (lane == 0) {
            const float sr  = q4_f16_to_f32(s_row_ptr[raw_r]);
            const float val = (float) pacc * (xs * sr);
            if (q4k_p4_bp_better(val, row, best_v, best_id)) {
                best_v  = val;
                best_id = row;
            }
        }
    }

    float *   s_v  = reinterpret_cast<float *>(lds);
    int32_t * s_id = reinterpret_cast<int32_t *>(s_v + 8);
    if (lane == 0) {
        s_v[wid]  = best_v;
        s_id[wid] = best_id;
    }
    q4_sync(it);

    if (tid == 0) {
        float   bv  = q4_neg_inf();
        int32_t bid_v = N;
        for (int w = 0; w < 8; ++w) {
            if (q4k_p4_bp_better(s_v[w], s_id[w], bv, bid_v)) {
                bv    = s_v[w];
                bid_v = s_id[w];
            }
        }
        const int64_t out_i = (int64_t) t * sc.s2_blocks + bid;
        sc.s2_val[out_i]    = bv;
        sc.s2_id[out_i]     = bid_v;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// Stage 2 Merge: Reduce s2_blocks winners + seed -> write out_ids[t] (-1 if nonfinite)
// grid = (1, tn, 1), block = 256
// ----------------------------------------------------------------------------------------------------------------
static __device__ __forceinline__ void q4k_p4_bp_stage2_merge_body(
    const q4_item & it, unsigned char * lds, const q4a_p4_bp_head & a, const q4a_p4_bp_scratch & sc,
    int32_t * out_ids) {
    const int32_t tid  = it.tid();
    const int32_t wid  = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t t    = it.by();
    const int32_t N    = a.mm.w.n_out;

    float   bv  = q4_neg_inf();
    int32_t bid = N;
    if (tid == 0) {
        bv  = sc.seed_val[t];
        bid = sc.seed_id[t];
    }
    const int64_t base_i = (int64_t) t * sc.s2_blocks;
    for (int32_t b = tid; b < sc.s2_blocks; b += q4k_p4_bp_nt) {
        const float   v  = sc.s2_val[base_i + b];
        const int32_t id = sc.s2_id[base_i + b];
        if (q4k_p4_bp_better(v, id, bv, bid)) {
            bv  = v;
            bid = id;
        }
    }
    Q4_UNROLL for (int off = 16; off >= 1; off >>= 1) {
        const float   ov  = q4_shfl_xor(it, bv, off);
        const int32_t oid = q4_shfl_xor(it, bid, off);
        if (q4k_p4_bp_better(ov, oid, bv, bid)) {
            bv  = ov;
            bid = oid;
        }
    }
    float *   s_v  = reinterpret_cast<float *>(lds);
    int32_t * s_id = reinterpret_cast<int32_t *>(s_v + 8);
    if (lane == 0) {
        s_v[wid]  = bv;
        s_id[wid] = bid;
    }
    q4_sync(it);

    if (tid == 0) {
        float   gv  = q4_neg_inf();
        int32_t gid = N;
        for (int w = 0; w < 8; ++w) {
            if (q4k_p4_bp_better(s_v[w], s_id[w], gv, gid)) {
                gv  = s_v[w];
                gid = s_id[w];
            }
        }
        if (sc.nonfinite[t] != 0 || !isfinite(gv) || gid >= N) {
            out_ids[t] = -2;
        } else {
            out_ids[t] = gid;
        }
    }
}
