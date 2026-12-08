// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// gpu/q4k_fitq_cu_dec.h - CUDA (sm_70..120) fused 128-row slab decode/verify kernels for FITQ 1.0:
//   1. q4k_fitq_cu_slab128<TC>: 8 warps = 8 strips x (16 rows x 2 K-halves), coalesced 64B file-tile loads,
//      warp-shuffle c0 reuse, zero K-loop barriers, exact int32 atomic split-K (self-zeroing), and fused
//      zero-barrier 128-pt in-warp FWHT epilogue (bit-identical to q4k_fitq_dp4a_mm + q4k_fitq_a8_finalize).
//   2. q4k_fitq_cu_plain8_mv<TC>: coalesced 128B uint4 plain8 GEMV for unrotated large vocab heads (lm_head).
// Split-K is sized from q4_gpu_caps::n_cu (no arch-name checks, no fixed grids).
// Compiles cleanly as a no-op stub under HIP, SYCL, and -DQ4_GPU_EMU.

#pragma once

#include "q4_gpu.h"
#include "q4k_fitq_canon.h"
#include "q4k_fitq_dp4a.h"

#include <cstddef>
#include <cstdint>

struct q4a_fitq_cu_dec {
    q4a_mm          mm{};              // mode 0 (dense) descriptor
    q4_wdesc        w{};               // mode 1 (MoE) weight descriptor
    const int32_t * xq        = nullptr;
    const float *   x_scale   = nullptr;
    const int32_t * x_sum     = nullptr;
    const int32_t * sel       = nullptr;  // mode 1 expert ids [T][lsel]
    float *         y_moe     = nullptr;  // mode 1 output buffer
    int32_t *       acc_i32   = nullptr;  // persistent zero-initialized atomic split-K accumulators
    uint32_t *      done_cnt  = nullptr;  // persistent zero-initialized per-slab completion counters
    int32_t         ldy_moe   = 0;
    int32_t         t_off     = 0;
    int32_t         t_count   = 0;
    int32_t         k_il      = 1;
    int32_t         lsel      = 0;
    int32_t         ks        = 1;
    int32_t         mode      = 0;  // 0 = dense, 1 = per-slot MoE
    int32_t         shared_x  = 0;  // mode 1: 1 when experts share one rotated input per token
};

constexpr int q4k_fitq_cu_slab_nt   = 256;  // 8 warps = 8 strips x (16 rows x 2 K-halves)
constexpr int q4k_fitq_cu_plain8_nt = 128;  // 4 warps = 16 rows/CTA (8 lanes/row, 128B coalesced uint4 loads)

Q4_HD size_t q4k_fitq_cu_slab_lds(int32_t tc) {
    // s_dot[tc][128] int32 + 16B flag (at most 4112 B for tc=8)
    return q4k_fitq_align16((size_t) tc * 128u * sizeof(int32_t)) + 16u;
}

inline int32_t q4k_fitq_cu_plan_ks(int32_t N, int32_t n_slots, int32_t K, const q4_gpu_caps * caps, int32_t max_slabs) {
    const int32_t n_slabs = N / 128;
    const int32_t n_kt    = K / 16;
    if (n_slabs <= 0 || n_slots <= 0 || n_kt < 16 || (int64_t) n_slabs * (int64_t) n_slots > (int64_t) max_slabs) {
        return 1;
    }
    const int     eff_cu      = (caps != nullptr && caps->n_cu > 0) ? caps->n_cu : 32;
    const int64_t target_ctas = (int64_t) (eff_cu * 2 > 128 ? eff_cu * 2 : 128);
    const int64_t active      = (int64_t) n_slabs * (int64_t) n_slots;
    if (active >= target_ctas) {
        return 1;
    }
    int32_t       ks          = (int32_t) ((target_ctas + active - 1) / active);
    int32_t       max_ks      = n_kt / 8;  // >= 8 K-tiles (4 iterations per K-half) per split
    if (max_ks > 8) {
        max_ks = 8;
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

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700

// Fast branchless 4-step row decoder using warp shuffle for c0 = w[(rr - 1) & 15] on Q3 codes (4, 5, 6).
// All 32 lanes of the warp must execute together: lanes 0..15 (kh=0) share one tile, lanes 16..31 (kh=1) share another.
template <int CODE>
static __device__ __forceinline__ void q4k_fitq_cu_decode_row4(const uint32_t * w, int32_t rr, int32_t kh,
                                                               uint32_t & q0, uint32_t & q1, uint32_t & q2,
                                                               uint32_t & q3) {
    if constexpr (CODE == 4 || CODE == 5 || CODE == 6) {
        const uint32_t c1 = w[rr];
        const uint32_t c0 = __shfl_sync(0xffffffffu, c1, (kh << 4) | ((rr - 1) & 15));
        const uint32_t x0 = (c0 << 8) | (c1 >> 24);
        const uint32_t x1 = (c0 << 16) | (c1 >> 16);
        const uint32_t x2 = (c0 << 24) | (c1 >> 8);
        const uint32_t x3 = c1;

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
        q4k_fitq_decode_row4<CODE>(w, rr, q0, q1, q2, q3);
    }
}

template <int TC, int CODE>
static __device__ __forceinline__ void q4k_fitq_cu_slab_kloop(
    const uint8_t * base, uint64_t off_streams, int32_t raw_r0, int32_t rr, int32_t kh, int32_t K, int32_t n_kt,
    int32_t kt_b, int32_t kt_e, const int32_t * xq, int32_t x_row0, int32_t tn, int32_t acc[TC]) {
    const int32_t k4 = K >> 2;
    if constexpr (CODE < 0) {
        const uint8_t * row_p = base + off_streams + (uint64_t) (raw_r0 + rr) * (uint64_t) K;
        for (int32_t kt = kt_b + kh; kt < kt_e; kt += 2) {
            const uint4   qv = *reinterpret_cast<const uint4 *>(row_p + (uint64_t) kt * 16u);
            const int32_t w0 = (int32_t) (qv.x ^ 0x80808080u);
            const int32_t w1 = (int32_t) (qv.y ^ 0x80808080u);
            const int32_t w2 = (int32_t) (qv.z ^ 0x80808080u);
            const int32_t w3 = (int32_t) (qv.w ^ 0x80808080u);
            Q4_UNROLL for (int t = 0; t < TC; ++t) {
                if (t < tn) {
                    const int4 xv = *reinterpret_cast<const int4 *>(xq + (int64_t) (x_row0 + t) * k4 + kt * 4);
                    acc[t]        = __dp4a(w0, xv.x, acc[t]);
                    acc[t]        = __dp4a(w1, xv.y, acc[t]);
                    acc[t]        = __dp4a(w2, xv.z, acc[t]);
                    acc[t]        = __dp4a(w3, xv.w, acc[t]);
                }
            }
        }
    } else {
        constexpr int32_t nw = (CODE == 0) ? 16 : (CODE == 1) ? 20 : (CODE == 2) ? 24 : (CODE == 3) ? 28
                             : (CODE == 4) ? 32 : (CODE == 5) ? 40 : 48;
        const int32_t     raw_rt   = raw_r0 >> 4;
        const uint8_t *   row_base = base + off_streams + (uint64_t) raw_rt * (uint64_t) n_kt * (uint64_t) (nw * 4);
        // Keep all 32 lanes aligned for __shfl_sync: iterate full pairs of tiles (kt0, kt0 + 1)
        const int32_t kt_even_e = kt_b + (((kt_e - kt_b) + 1) & ~1);
        for (int32_t kt0 = kt_b; kt0 < kt_even_e; kt0 += 2) {
            const int32_t kt = kt0 + kh;
            const bool    ok = (kt < kt_e);
            const uint32_t * tw = reinterpret_cast<const uint32_t *>(row_base + (uint64_t) (ok ? kt : kt0) * (uint64_t) (nw * 4));
            uint32_t         q0, q1, q2, q3;
            q4k_fitq_cu_decode_row4<CODE>(tw, rr, kh, q0, q1, q2, q3);
            if (ok) {
                const int32_t w0 = (int32_t) (q0 ^ 0x80808080u);
                const int32_t w1 = (int32_t) (q1 ^ 0x80808080u);
                const int32_t w2 = (int32_t) (q2 ^ 0x80808080u);
                const int32_t w3 = (int32_t) (q3 ^ 0x80808080u);
                Q4_UNROLL for (int t = 0; t < TC; ++t) {
                    if (t < tn) {
                        const int4 xv = *reinterpret_cast<const int4 *>(xq + (int64_t) (x_row0 + t) * k4 + kt * 4);
                        acc[t]        = __dp4a(w0, xv.x, acc[t]);
                        acc[t]        = __dp4a(w1, xv.y, acc[t]);
                        acc[t]        = __dp4a(w2, xv.z, acc[t]);
                        acc[t]        = __dp4a(w3, xv.w, acc[t]);
                    }
                }
            }
        }
    }
}

#endif  // CUDA >= 700

// Grid:
//   mode 0 (dense):  (N/128, ks, ceil(t_count / TC))
//   mode 1 (MoE):    (N/128, ks, t_count * k_il)   [TC == 1]
template <int NT, int TC>
Q4_DEV void q4k_fitq_cu_slab128(const q4_item & it, unsigned char * lds, const q4a_fitq_cu_dec & a) {
    static_assert(NT == 256, "q4k_fitq_cu_slab128: requires NT == 256");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const int32_t slab = it.bx();
    const int32_t ks_i = it.by();
    const int32_t z_i  = it.bz();
    const int32_t tid  = it.tid();
    const int32_t wid  = tid >> 5;   // 0..7 (strip index in 128-row slab)
    const int32_t lane = tid & 31;
    const int32_t rr   = lane & 15;  // 0..15 (row within 16-row strip)
    const int32_t kh   = lane >> 4;  // 0 or 1 (K-half within warp)

    int32_t            N        = 0;
    int32_t            K        = 0;
    const uint8_t *    base     = nullptr;
    q4_fitq_slice_desc d{};
    int32_t            x_row0   = 0;
    int32_t            out_col0 = 0;
    int32_t            tn       = 1;
    bool               use_mm   = true;

    if (a.mode == 0) {
        N = a.mm.w.n_out;
        K = a.mm.w.n_in;
        if (slab * 128 >= N || ks_i >= a.ks) {
            return;
        }
        x_row0 = z_i * TC;
        if (x_row0 >= a.t_count) {
            return;
        }
        tn       = (a.t_count - x_row0) < TC ? (a.t_count - x_row0) : TC;
        out_col0 = a.t_off + x_row0;
        base     = a.mm.w.data;
        d        = a.mm.w.fitq[0];
        use_mm   = true;
    } else {
        N = a.w.n_out;
        K = a.w.n_in;
        if (slab * 128 >= N || ks_i >= a.ks || z_i >= a.t_count * a.k_il) {
            return;
        }
        const int32_t lt = z_i / a.k_il;
        const int32_t j  = z_i - lt * a.k_il;
        const int32_t e  = a.sel[(int64_t) (a.t_off + lt) * a.lsel + j];
        base             = a.w.experts != nullptr ? a.w.experts[e] : nullptr;
        d                = a.w.fitq[e];
        x_row0           = a.shared_x != 0 ? lt : z_i;
        out_col0         = z_i;
        tn               = 1;
        use_mm           = false;
    }
    if (base == nullptr) {
        return;
    }

    const int32_t log_m0 = slab * 128;

    // Coalesced 128B fast path for unrotated plain8 heads (e.g. lm_head, N=248320): 8 lanes/row loading uint4.
    if (a.mode == 0 && d.code < 0 && a.ks == 1 && d.rot_out <= 1 && (K & 127) == 0) {
        const int32_t          sub       = lane & 7;
        const int32_t          r_grp     = lane >> 3;  // 0..3
        const int32_t          k4        = K >> 2;
        const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
        for (int32_t grp = 0; grp < 4; ++grp) {
            const int32_t row   = log_m0 + wid * 16 + grp * 4 + r_grp;
            const int32_t lb    = (d.row_block > 0) ? (row / d.row_block) : 0;
            const int32_t rb    = (d.rows_map != nullptr) ? d.rows_map[lb] : lb;
            const int32_t raw_r = (d.row_block > 0) ? (rb * d.row_block + (row - lb * d.row_block)) : row;
            const uint8_t * wp  = base + d.off_streams + (uint64_t) raw_r * (uint64_t) K;
            int32_t         pacc[TC];
            Q4_UNROLL for (int t = 0; t < TC; ++t) {
                pacc[t] = 0;
            }
            for (int32_t k = sub * 16; k < K; k += 128) {
                const uint4   qv = *reinterpret_cast<const uint4 *>(wp + k);
                const int32_t w0 = (int32_t) (qv.x ^ 0x80808080u);
                const int32_t w1 = (int32_t) (qv.y ^ 0x80808080u);
                const int32_t w2 = (int32_t) (qv.z ^ 0x80808080u);
                const int32_t w3 = (int32_t) (qv.w ^ 0x80808080u);
                Q4_UNROLL for (int t = 0; t < TC; ++t) {
                    if (t < tn) {
                        const int4 xv = *reinterpret_cast<const int4 *>(a.xq + (int64_t) (x_row0 + t) * k4 + (k >> 2));
                        pacc[t]       = __dp4a(w0, xv.x, pacc[t]);
                        pacc[t]       = __dp4a(w1, xv.y, pacc[t]);
                        pacc[t]       = __dp4a(w2, xv.z, pacc[t]);
                        pacc[t]       = __dp4a(w3, xv.w, pacc[t]);
                    }
                }
            }
            Q4_UNROLL for (int t = 0; t < TC; ++t) {
                pacc[t] += __shfl_xor_sync(0xffffffffu, pacc[t], 4);
                pacc[t] += __shfl_xor_sync(0xffffffffu, pacc[t], 2);
                pacc[t] += __shfl_xor_sync(0xffffffffu, pacc[t], 1);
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
        return;
    }

    const int32_t lr_st  = log_m0 + wid * 16;
    const int32_t lb_st  = (d.row_block > 0) ? (lr_st / d.row_block) : 0;
    const int32_t rb_st  = (d.rows_map != nullptr) ? d.rows_map[lb_st] : lb_st;
    const int32_t raw_r0 = (d.row_block > 0) ? (rb_st * d.row_block + (lr_st - lb_st * d.row_block)) : lr_st;

    const int32_t n_kt = K >> 4;
    const int32_t kt_b = (ks_i * n_kt) / a.ks;
    const int32_t kt_e = ((ks_i + 1) * n_kt) / a.ks;

    int32_t acc[TC];
    Q4_UNROLL for (int t = 0; t < TC; ++t) {
        acc[t] = 0;
    }

    switch (d.code) {
        case -1: q4k_fitq_cu_slab_kloop<TC, -1>(base, d.off_streams, raw_r0, rr, kh, K, n_kt, kt_b, kt_e, a.xq, x_row0, tn, acc); break;
        case 0:  q4k_fitq_cu_slab_kloop<TC, 0>(base, d.off_streams, raw_r0, rr, kh, K, n_kt, kt_b, kt_e, a.xq, x_row0, tn, acc); break;
        case 1:  q4k_fitq_cu_slab_kloop<TC, 1>(base, d.off_streams, raw_r0, rr, kh, K, n_kt, kt_b, kt_e, a.xq, x_row0, tn, acc); break;
        case 2:  q4k_fitq_cu_slab_kloop<TC, 2>(base, d.off_streams, raw_r0, rr, kh, K, n_kt, kt_b, kt_e, a.xq, x_row0, tn, acc); break;
        case 3:  q4k_fitq_cu_slab_kloop<TC, 3>(base, d.off_streams, raw_r0, rr, kh, K, n_kt, kt_b, kt_e, a.xq, x_row0, tn, acc); break;
        case 4:  q4k_fitq_cu_slab_kloop<TC, 4>(base, d.off_streams, raw_r0, rr, kh, K, n_kt, kt_b, kt_e, a.xq, x_row0, tn, acc); break;
        case 5:  q4k_fitq_cu_slab_kloop<TC, 5>(base, d.off_streams, raw_r0, rr, kh, K, n_kt, kt_b, kt_e, a.xq, x_row0, tn, acc); break;
        default: q4k_fitq_cu_slab_kloop<TC, 6>(base, d.off_streams, raw_r0, rr, kh, K, n_kt, kt_b, kt_e, a.xq, x_row0, tn, acc); break;
    }

    // Combine kh=0 and kh=1 via 1 warp shuffle (0 barriers!)
    Q4_UNROLL for (int t = 0; t < TC; ++t) {
        acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], 16);
    }

    int32_t * const  s_dot  = reinterpret_cast<int32_t *>(lds);
    uint32_t * const s_last = reinterpret_cast<uint32_t *>(lds + q4k_fitq_align16((size_t) TC * 128u * sizeof(int32_t)));
    const int32_t    n_slabs   = N >> 7;
    const int32_t    slab_slot = z_i * n_slabs + slab;
    int32_t *        src_dots  = s_dot;

    if (a.ks == 1) {
        if (kh == 0) {
            Q4_UNROLL for (int t = 0; t < TC; ++t) {
                if (t < tn) {
                    s_dot[t * 128 + wid * 16 + rr] = acc[t];
                }
            }
        }
        q4_sync(it);
    } else {
        int32_t * const g_acc = a.acc_i32 + (int64_t) slab_slot * TC * 128;
        if (kh == 0) {
            const int32_t r = wid * 16 + rr;
            Q4_UNROLL for (int t = 0; t < TC; ++t) {
                if (t < tn) {
                    atomicAdd(g_acc + t * 128 + r, acc[t]);
                }
            }
        }
        __threadfence();
        q4_sync(it);
        if (tid == 0) {
            const uint32_t done = atomicAdd(a.done_cnt + slab_slot, 1u) + 1u;
            const uint32_t last = (done == (uint32_t) a.ks) ? 1u : 0u;
            if (last != 0u) {
                a.done_cnt[slab_slot] = 0u;
            }
            s_last[0] = last;
        }
        q4_sync(it);
        if (s_last[0] == 0u) {
            return;
        }
        src_dots = g_acc;
    }

    // Epilogue: warps wid < tn process tokens in parallel (1 warp = 128 rows = 4 rows/lane, 0-barrier FWHT!)
    if (wid >= tn) {
        return;
    }
    const int32_t r_base = lane << 2;
    const int32_t st_ep  = lane >> 2;
    const int32_t lr_ep  = log_m0 + st_ep * 16;
    const int32_t lb_ep  = (d.row_block > 0) ? (lr_ep / d.row_block) : 0;
    const int32_t rb_ep  = (d.rows_map != nullptr) ? d.rows_map[lb_ep] : lb_ep;
    const int32_t raw_ep =
        ((d.row_block > 0) ? (rb_ep * d.row_block + (lr_ep - lb_ep * d.row_block)) : lr_ep) + ((lane & 3) << 2);

    int4 dv;
    if (a.ks == 1) {
        dv = *reinterpret_cast<const int4 *>(src_dots + wid * 128 + r_base);
    } else {
        // atomicExch(..., 0) bypasses L1 (reads exact L2 atomicAdd sums) and self-zeroes for next launch!
        int32_t * const gp = src_dots + wid * 128 + r_base;
        dv.x               = atomicExch(gp + 0, 0);
        dv.y               = atomicExch(gp + 1, 0);
        dv.z               = atomicExch(gp + 2, 0);
        dv.w               = atomicExch(gp + 3, 0);
    }

    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const float            sr0       = q4_f16_to_f32(s_row_ptr[raw_ep + 0]);
    const float            sr1       = q4_f16_to_f32(s_row_ptr[raw_ep + 1]);
    const float            sr2       = q4_f16_to_f32(s_row_ptr[raw_ep + 2]);
    const float            sr3       = q4_f16_to_f32(s_row_ptr[raw_ep + 3]);

    const bool  is_plain  = (d.code < 0);
    const float centre_s8 = (is_plain ? 128.0f : ((float) d.centre256 * (1.0f / 256.0f))) - 128.0f;
    const float unit      = is_plain ? 1.0f : d.unit;
    const float xs        = a.x_scale[x_row0 + wid];
    const float xsum_f    = (float) a.x_sum[x_row0 + wid];
    const float us        = unit * xs;
    const float bias      = centre_s8 * xsum_f;

    float v0 = ((float) dv.x - bias) * (us * sr0);
    float v1 = ((float) dv.y - bias) * (us * sr1);
    float v2 = ((float) dv.z - bias) * (us * sr2);
    float v3 = ((float) dv.w - bias) * (us * sr3);

    if (d.rot_out == 128) {
        {
            const float a0 = v0 + v1, a1 = v0 - v1;
            const float a2 = v2 + v3, a3 = v2 - v3;
            v0 = a0 + a2;
            v2 = a0 - a2;
            v1 = a1 + a3;
            v3 = a1 - a3;
        }
        Q4_UNROLL for (int s = 1; s <= 16; s <<= 1) {
            const bool  hi = (lane & s) != 0;
            const float o0 = __shfl_xor_sync(0xffffffffu, v0, s);
            const float o1 = __shfl_xor_sync(0xffffffffu, v1, s);
            const float o2 = __shfl_xor_sync(0xffffffffu, v2, s);
            const float o3 = __shfl_xor_sync(0xffffffffu, v3, s);
            v0             = hi ? (o0 - v0) : (v0 + o0);
            v1             = hi ? (o1 - v1) : (v1 + o1);
            v2             = hi ? (o2 - v2) : (v2 + o2);
            v3             = hi ? (o3 - v3) : (v3 + o3);
        }
        const float inv_s128 = q4k_fitq_inv_sqrt_pow2(128);
        v0 *= inv_s128;
        v1 *= inv_s128;
        v2 *= inv_s128;
        v3 *= inv_s128;
        if (d.off_out_signs != UINT64_MAX) {
            const uint32_t * const out_signs = reinterpret_cast<const uint32_t *>(base + d.off_out_signs);
            const uint32_t         sm        = (out_signs[raw_ep >> 5] >> (raw_ep & 31)) & 0xFu;
            if (sm & 1u) v0 = -v0;
            if (sm & 2u) v1 = -v1;
            if (sm & 4u) v2 = -v2;
            if (sm & 8u) v3 = -v3;
        }
    }

    const int32_t oc = out_col0 + wid;
    if (use_mm) {
        q4k_fitq_store_epi(a.mm, log_m0 + r_base + 0, oc, v0);
        q4k_fitq_store_epi(a.mm, log_m0 + r_base + 1, oc, v1);
        q4k_fitq_store_epi(a.mm, log_m0 + r_base + 2, oc, v2);
        q4k_fitq_store_epi(a.mm, log_m0 + r_base + 3, oc, v3);
    } else {
        float * dst = a.y_moe + (int64_t) oc * a.ldy_moe + log_m0 + r_base;
        dst[0]      = v0;
        dst[1]      = v1;
        dst[2]      = v2;
        dst[3]      = v3;
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// Coalesced 128B plain8 GEMV for unrotated large vocab heads (lm_head, N=248320, rot_out<=1, ks==1).
// NT=128 (4 warps x 4 rows/warp = 16 rows/CTA; 8 lanes/row loading uint4 = 128B full cache line!).
// Grid: (ceil(N/16), ceil(t_count / TC), 1)
template <int NT, int TC>
Q4_DEV void q4k_fitq_cu_plain8_mv(const q4_item & it, unsigned char * /*lds*/, const q4a_fitq_cu_dec & a) {
    static_assert(NT == 128, "q4k_fitq_cu_plain8_mv: requires NT == 128");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    const int32_t N    = a.mm.w.n_out;
    const int32_t K    = a.mm.w.n_in;
    const int32_t tid  = it.tid();
    const int32_t row  = it.bx() * 16 + (tid >> 3);
    const int32_t sub  = tid & 7;  // 0..7 (each lane reads 16B -> 8 lanes = 128B coalesced!)
    const int32_t x0   = it.by() * TC;
    if (row >= N || x0 >= a.t_count) {
        return;
    }
    const int32_t            tn   = (a.t_count - x0) < TC ? (a.t_count - x0) : TC;
    const uint8_t * const    base = a.mm.w.data;
    const q4_fitq_slice_desc d    = a.mm.w.fitq[0];
    if (base == nullptr) {
        return;
    }
    const int32_t lb    = (d.row_block > 0) ? (row / d.row_block) : 0;
    const int32_t rb    = (d.rows_map != nullptr) ? d.rows_map[lb] : lb;
    const int32_t raw_r = (d.row_block > 0) ? (rb * d.row_block + (row - lb * d.row_block)) : row;

    const uint8_t * const wp = base + d.off_streams + (uint64_t) raw_r * (uint64_t) K;
    const int32_t         k4 = K >> 2;
    int32_t               acc[TC];
    Q4_UNROLL for (int t = 0; t < TC; ++t) {
        acc[t] = 0;
    }
    for (int32_t k = sub * 16; k < K; k += 128) {
        const uint4   qv = *reinterpret_cast<const uint4 *>(wp + k);
        const int32_t w0 = (int32_t) (qv.x ^ 0x80808080u);
        const int32_t w1 = (int32_t) (qv.y ^ 0x80808080u);
        const int32_t w2 = (int32_t) (qv.z ^ 0x80808080u);
        const int32_t w3 = (int32_t) (qv.w ^ 0x80808080u);
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            if (t < tn) {
                const int4 xv = *reinterpret_cast<const int4 *>(a.xq + (int64_t) (x0 + t) * k4 + (k >> 2));
                acc[t]        = __dp4a(w0, xv.x, acc[t]);
                acc[t]        = __dp4a(w1, xv.y, acc[t]);
                acc[t]        = __dp4a(w2, xv.z, acc[t]);
                acc[t]        = __dp4a(w3, xv.w, acc[t]);
            }
        }
    }
    Q4_UNROLL for (int t = 0; t < TC; ++t) {
        acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], 4);
        acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], 2);
        acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], 1);
    }
    if (sub == 0) {
        const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
        const float            sr        = q4_f16_to_f32(s_row_ptr[raw_r]);
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            if (t < tn) {
                const float val = (float) acc[t] * (a.x_scale[x0 + t] * sr);
                q4k_fitq_store_epi(a.mm, row, a.t_off + x0 + t, val);
            }
        }
    }
#else
    (void) it;
    (void) a;
#endif
}
