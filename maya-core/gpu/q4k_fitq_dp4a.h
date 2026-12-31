// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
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
    float *                    y_moe    = nullptr;  // mode 1 fused blk128 output buffer (optional)
    int32_t                    ldy_moe  = 0;        // stride of y_moe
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

// Unified adaptive split-K planner driven purely by q4_gpu_caps (no card literals or fixed CTA floors).
// Target work-groups per unit is derived from smem_per_sm / lds when lds > 0 (capped to reg/warp concurrency).
inline int32_t q4k_fitq_plan_ks_core(int64_t active_ctas, int32_t n_kt, int32_t min_kt_per_split,
                                     int32_t max_splits_cap, int32_t reg_wgs_per_cu, size_t lds_bytes,
                                     const q4_gpu_caps * caps) {
    if (active_ctas <= 0 || n_kt < min_kt_per_split * 2 || max_splits_cap <= 1) {
        return 1;
    }
    const int32_t eff_cu = (caps != nullptr && caps->n_cu > 0) ? caps->n_cu : 32;
    int32_t       wgs_cu = reg_wgs_per_cu > 0 ? reg_wgs_per_cu : 2;
    if (lds_bytes > 0 && caps != nullptr && caps->smem_per_sm > 0) {
        const int32_t smem_wgs = (int32_t) (caps->smem_per_sm / lds_bytes);
        if (smem_wgs > 0 && smem_wgs < wgs_cu) {
            wgs_cu = smem_wgs;
        }
    }
    const int64_t target_ctas = (int64_t) eff_cu * (int64_t) wgs_cu;
    if (active_ctas >= target_ctas) {
        return 1;
    }
    int32_t ks     = (int32_t) ((target_ctas + active_ctas - 1) / active_ctas);
    int32_t max_ks = n_kt / min_kt_per_split;
    if (max_ks > max_splits_cap) {
        max_ks = max_splits_cap;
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

// Adaptive split-K planner for portable dp4a kernels (depends ONLY on N, n_slots, K, caps - never T within T <= 8).
inline int32_t q4k_fitq_plan_ks(int32_t N, int32_t n_slots, int32_t K, const q4_gpu_caps * caps,
                                uint64_t max_part_i32, int32_t total_rows) {
    const int32_t n_strips = N / 16;
    const int32_t n_kt     = K / 16;
    int32_t       cap      = 16;
    if (total_rows > 0 && N > 0) {
        const uint64_t per_ks = (uint64_t) total_rows * (uint64_t) N;
        if (per_ks > 0 && max_part_i32 / per_ks < (uint64_t) cap) {
            cap = (int32_t) (max_part_i32 / per_ks);
        }
    }
    return q4k_fitq_plan_ks_core((int64_t) n_strips * (int64_t) n_slots, n_kt, 16, cap, 4, q4k_fitq_dp4a_lds(), caps);
}

// Shared inline 128-row float tail (scale + 128-pt in-warp FWHT + out_signs) for 32-lane CUDA kernels.
// Used by both q4k_fitq_cu_dec.h and q4k_fitq_tc_f16.h so decode, verify, and prefill execute the exact same
// floating-point sequence and remain 0-ULP bit-identical.
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
static __device__ __forceinline__ void q4k_fitq_epi_128_warp32(const q4_item & it, int32_t lane, int32_t d0, int32_t d1,
                                                               int32_t d2, int32_t d3, float bias, float us, float sr0,
                                                               float sr1, float sr2, float sr3, bool do_fwht128,
                                                               uint32_t sign_mask, float & v0, float & v1, float & v2,
                                                               float & v3) {
    v0 = ((float) d0 - bias) * (us * sr0);
    v1 = ((float) d1 - bias) * (us * sr1);
    v2 = ((float) d2 - bias) * (us * sr2);
    v3 = ((float) d3 - bias) * (us * sr3);
    if (do_fwht128) {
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
            const float o0 = q4_shfl_xor(it, v0, s);
            const float o1 = q4_shfl_xor(it, v1, s);
            const float o2 = q4_shfl_xor(it, v2, s);
            const float o3 = q4_shfl_xor(it, v3, s);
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
        if (sign_mask & 1u) v0 = -v0;
        if (sign_mask & 2u) v1 = -v1;
        if (sign_mask & 4u) v2 = -v2;
        if (sign_mask & 8u) v3 = -v3;
    }
}
#endif

// Decide whether to fuse dp4a + 128-pt output FWHT + store into q4k_fitq_dp4a_blk128 (bit-identical to dp4a + fin).
inline bool q4k_fitq_use_blk128(int32_t N, int32_t n_slots, int32_t ks, int32_t rot_out, const q4_gpu_caps * caps) {
    if (ks != 1 || rot_out != 128 || (N & 127) != 0 || n_slots <= 0) {
        return false;
    }
    const int     eff_cu = (caps != nullptr && caps->n_cu > 0) ? caps->n_cu : 32;
    const int64_t ctas   = (int64_t) (N / 128) * (int64_t) n_slots;
    return ctas >= (int64_t) (eff_cu * 2);
}

// Fast branchless 4-step row decoder for 16x16 FITQ tiles: decodes steps t = 4*rr + {0,1,2,3} into q0..q3
// (bit-identical to calling q4k_fitq_decode_step 4 times, with 3-4 uint32_t loads instead of 16 and zero switches).
template <int CODE>
Q4_DEV void q4k_fitq_decode_row4(const uint32_t * w, int32_t rr, uint32_t & q0, uint32_t & q1, uint32_t & q2,
                                 uint32_t & q3) {
    if constexpr (CODE == 4 || CODE == 5 || CODE == 6) {
        // Q3 coarse (kS_c = 8, L = 32, 16 coarse words) + 2/3/4-bit fine
        const uint32_t c0 = w[(rr - 1) & 15];
        const uint32_t c1 = w[rr];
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
    } else if constexpr (CODE == 3) {
        // t3p5: Q2 coarse (kS_c = 6, L = 24, 12 coarse words = 384 bits) + 2-bit fine
        const int32_t  s0 = rr == 0 ? 366 : (24 * rr - 18);
        const int32_t  wi = s0 >> 5;
        const int32_t  bo = s0 & 31;
        const int32_t  w1i = wi + 1 < 12 ? wi + 1 : 0;
        const int32_t  w2i = wi + 2 < 12 ? wi + 2 : wi - 10;
        const uint32_t w0 = w[wi];
        const uint32_t w1 = w[w1i];
        const uint32_t w2 = w[w2i];
        const uint32_t p0 = bo ? ((w0 << bo) | (w1 >> (32 - bo))) : w0;
        const uint32_t p1 = bo ? ((w1 << bo) | (w2 >> (32 - bo))) : w1;
        const uint32_t x0 = p0 >> 8;
        const uint32_t x1 = ((p0 << 6) | (p1 >> 26)) >> 8;
        const uint32_t x2 = ((p0 << 12) | (p1 >> 20)) >> 8;
        const uint32_t x3 = ((p0 << 18) | (p1 >> 14)) >> 8;

        const uint32_t a0 = x0 * 0xA4B0A0D3u;
        const uint32_t a1 = x1 * 0x56A38BFBu;
        const uint32_t a2 = x2 * 0x67BC822Du;
        const uint32_t a3 = x3 * 0xED744423u;
        const uint32_t f  = w[12 + rr];
        q0                = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4) & 0x0F0F0F0Fu) + 4u * (f & 0x03030303u);
        q1                = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4) & 0x0F0F0F0Fu) + 4u * ((f >> 2) & 0x03030303u);
        q2                = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4) & 0x0F0F0F0Fu) + 4u * ((f >> 4) & 0x03030303u);
        q3                = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4) & 0x0F0F0F0Fu) + 4u * ((f >> 6) & 0x03030303u);
    } else if constexpr (CODE == 2) {
        // t3: monolithic SyAv (kS = 12, L = 32, 24 words = 768 bits); s0 is a multiple of 4, bo <= 28 so 3 words suffice
        const int32_t  s0  = rr == 0 ? 748 : (48 * rr - 20);
        const int32_t  wi  = s0 >> 5;
        const int32_t  bo  = s0 & 31;
        const int32_t  w1i = wi + 1 < 24 ? wi + 1 : 0;
        const int32_t  w2i = wi + 2 < 24 ? wi + 2 : wi - 22;
        const uint32_t w0  = w[wi];
        const uint32_t w1  = w[w1i];
        const uint32_t w2  = w[w2i];
        const uint32_t p0  = bo ? ((w0 << bo) | (w1 >> (32 - bo))) : w0;
        const uint32_t p1  = bo ? ((w1 << bo) | (w2 >> (32 - bo))) : w1;
        const uint32_t p2  = w2 << bo;
        const uint32_t x0  = p0;
        const uint32_t x1  = (p0 << 12) | (p1 >> 20);
        const uint32_t x2  = (p0 << 24) | (p1 >> 8);
        const uint32_t x3  = (p1 << 4) | (p2 >> 28);

        const uint32_t m0 = x0 * 0x229C08B7u;
        const uint32_t m1 = x1 * 0x1721C301u;
        const uint32_t m2 = x2 * 0x1CBE79B1u;
        const uint32_t m3 = x3 * 0xEF93FDEDu;
        q0                = (m0 & 0x87878787u) * 0x11u + m0;
        q1                = (m1 & 0x87878787u) * 0x11u + m1;
        q2                = (m2 & 0x87878787u) * 0x11u + m2;
        q3                = (m3 & 0x87878787u) * 0x11u + m3;
    } else {
        const int32_t t0 = rr << 2;
        q0               = q4k_fitq_decode_step((int8_t) CODE, w, t0 + 0);
        q1               = q4k_fitq_decode_step((int8_t) CODE, w, t0 + 1);
        q2               = q4k_fitq_decode_step((int8_t) CODE, w, t0 + 2);
        q3               = q4k_fitq_decode_step((int8_t) CODE, w, t0 + 3);
    }
}

template <int TC, int CODE>
Q4_DEV void q4k_fitq_dp4a_loop(const uint8_t * streams, int32_t tb, int32_t tg, int32_t rr, int32_t kt0, int32_t kt1,
                               const int32_t * xq_base, int32_t k4_stride, int32_t tc_n, int32_t (&acc)[TC]) {
    for (int32_t kt = kt0 + tg; kt < kt1; kt += 16) {
        const uint32_t * tw = reinterpret_cast<const uint32_t *>(streams + (uint64_t) kt * (uint64_t) tb);
        uint32_t         q0, q1, q2, q3;
        q4k_fitq_decode_row4<CODE>(tw, rr, q0, q1, q2, q3);
        const int32_t qs0  = (int32_t) (q0 ^ 0x80808080u);
        const int32_t qs1  = (int32_t) (q1 ^ 0x80808080u);
        const int32_t qs2  = (int32_t) (q2 ^ 0x80808080u);
        const int32_t qs3  = (int32_t) (q3 ^ 0x80808080u);
        const int64_t k4_0 = (int64_t) kt << 2;
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            if (ti < tc_n) {
                const int32_t * xp = xq_base + (int64_t) ti * k4_stride + k4_0;
                int32_t         a  = acc[ti];
                a                  = q4_dp4a(qs0, xp[0], a);
                a                  = q4_dp4a(qs1, xp[1], a);
                a                  = q4_dp4a(qs2, xp[2], a);
                a                  = q4_dp4a(qs3, xp[3], a);
                acc[ti]            = a;
            }
        }
    }
}

// Helper: compute 16-row strip dot products over K-tiles [kt0, kt1) for tc_n <= TC rows starting at xq_base
// (row stride = k4_stride int32s), reducing into red_i[0..15] for each token and writing direct or part_i32.
template <int NT, int TC>
Q4_DEV void q4k_fitq_dp4a_strip_run(const q4_item & it, int32_t * red_i, const uint8_t * base,
                                    const q4_fitq_slice_desc & d, int32_t K, int32_t N, int32_t log_r0, int32_t kt0,
                                    int32_t kt1, const int32_t * xq_base, int32_t k4_stride, int32_t tc_n,
                                    int64_t row_id0, int32_t * part_base,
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
        switch (d.code) {
            case 4: q4k_fitq_dp4a_loop<TC, 4>(streams, tb, tg, rr, kt0, kt1, xq_base, k4_stride, tc_n, acc); break;
            case 5: q4k_fitq_dp4a_loop<TC, 5>(streams, tb, tg, rr, kt0, kt1, xq_base, k4_stride, tc_n, acc); break;
            case 2: q4k_fitq_dp4a_loop<TC, 2>(streams, tb, tg, rr, kt0, kt1, xq_base, k4_stride, tc_n, acc); break;
            case 3: q4k_fitq_dp4a_loop<TC, 3>(streams, tb, tg, rr, kt0, kt1, xq_base, k4_stride, tc_n, acc); break;
            case 6: q4k_fitq_dp4a_loop<TC, 6>(streams, tb, tg, rr, kt0, kt1, xq_base, k4_stride, tc_n, acc); break;
            case 1: q4k_fitq_dp4a_loop<TC, 1>(streams, tb, tg, rr, kt0, kt1, xq_base, k4_stride, tc_n, acc); break;
            default: q4k_fitq_dp4a_loop<TC, 0>(streams, tb, tg, rr, kt0, kt1, xq_base, k4_stride, tc_n, acc); break;
        }
    } else {
        // plain8: raw row-major uint8_t [raw_n_out, K]
        const uint8_t * const row_ptr = base + d.off_streams + (uint64_t) (raw_r0 + rr) * (uint64_t) K;
        for (int32_t kt = kt0 + tg; kt < kt1; kt += 16) {
            const uint32_t * qw   = reinterpret_cast<const uint32_t *>(row_ptr + ((uint64_t) kt << 4));
            const int32_t    qs0  = (int32_t) (qw[0] ^ 0x80808080u);
            const int32_t    qs1  = (int32_t) (qw[1] ^ 0x80808080u);
            const int32_t    qs2  = (int32_t) (qw[2] ^ 0x80808080u);
            const int32_t    qs3  = (int32_t) (qw[3] ^ 0x80808080u);
            const int64_t    k4_0 = (int64_t) kt << 2;
            Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                if (ti < tc_n) {
                    const int32_t * xp = xq_base + (int64_t) ti * k4_stride + k4_0;
                    int32_t         a  = acc[ti];
                    a                  = q4_dp4a(qs0, xp[0], a);
                    a                  = q4_dp4a(qs1, xp[1], a);
                    a                  = q4_dp4a(qs2, xp[2], a);
                    a                  = q4_dp4a(qs3, xp[3], a);
                    acc[ti]            = a;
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
            if (direct_out) {
                const int64_t rid = row_id0 + ti;
                const float   sr  = q4_f16_to_f32(s_row_ptr[raw_r0 + r]);
                const float   val = ((float) sum - centre_s8 * (float) a.x_sum[rid]) * (unit * a.x_scale[rid] * sr);
                q4k_fitq_store_epi(a.mm, log_r0 + r, a.t_off + (int32_t) rid, val);
            } else {
                part_base[(int64_t) ti * N + log_r0 + r] = sum;
            }
        }
        if (ti + 1 < tc_n) {
            q4_sync(it);
        }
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
        const int32_t k4 = K >> 2;
        int32_t * const part_base =
            a.direct_out != 0 ? nullptr : (a.part_i32 + ((int64_t) ks_idx * a.total_rows + local_t0) * N);
        q4k_fitq_dp4a_strip_run<NT, TC>(it, red_i, base, a.mm.w.fitq[0], K, N, log_r0, kt0, kt1,
                                        a.xq + (int64_t) local_t0 * k4, k4, tc_n, local_t0, part_base,
                                        a.direct_out != 0, a);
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
        const int32_t   k4        = K >> 2;
        const int32_t   x_slot    = a.shared_x != 0 ? lt : slot;
        int32_t * const part_base = a.part_i32 + ((int64_t) ks_idx * a.total_rows + slot) * N;
        q4k_fitq_dp4a_strip_run<NT, 1>(it, red_i, base, a.w.fitq[e], K, N, log_r0, kt0, kt1,
                                       a.xq + (int64_t) x_slot * k4, k4, 1, slot, part_base,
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
    const int32_t c0 = a.mm.tiles[3 * ti + 1];
    const int32_t nc = a.mm.tiles[3 * ti + 2];
    if (!q4k_fitq_tile_valid(e, c0, nc, a.mm.max_experts, a.mm.T, 64)) {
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
    const int32_t   k4       = K >> 2;
    const int64_t   base_row = (int64_t) lti * 64;
    const int32_t * xq_cur   = a.xq + base_row * k4;
    int32_t *       part_cur = a.part_i32 + ((int64_t) ks_idx * a.total_rows + base_row) * N;
    for (int32_t j0 = 0; j0 < nc; j0 += TC) {
        const int32_t tc_n = (nc - j0) < TC ? (nc - j0) : TC;
        q4k_fitq_dp4a_strip_run<NT, TC>(it, red_i, base, d, K, N, log_r0, kt0, kt1,
                                        xq_cur, k4, tc_n, 0, part_cur, false, a);
        xq_cur += (int64_t) TC * k4;
        part_cur += (int64_t) TC * N;
        if (j0 + TC < nc) {
            q4_sync(it);
        }
    }
}

// Kernel body: fused A8 dp4a + 128-pt inverse output FWHT + out_signs + store for ks == 1 && rot_out == 128.
// NT = 256 = 2 K-tile groups (kg = 0..1) x 128 output rows (r = 0..127); eliminates part_i32 global traffic
// and separate finalize kernel launches for moe_up, moe_down, and wide dense projections.
// Grid:
//   mode 0: (N / 128, ceil(t_count / TC), 1)
//   mode 1: (N / 128, t_count * k_il, 1)   [with TC == 1]
template <int NT, int TC, int CODE>
Q4_DEV void q4k_fitq_dp4a_blk128_loop_c(const uint8_t * streams, int32_t tb, int32_t kg, int32_t rr, int32_t n_kt,
                                        const int32_t * xq_base, int32_t k4_stride, int32_t tc_n,
                                        int32_t (&acc)[TC]) {
    for (int32_t kt = kg; kt < n_kt; kt += 2) {
        const uint32_t * tw = reinterpret_cast<const uint32_t *>(streams + (uint64_t) kt * (uint64_t) tb);
        uint32_t         q0, q1, q2, q3;
        q4k_fitq_decode_row4<CODE>(tw, rr, q0, q1, q2, q3);
        const int32_t qs0  = (int32_t) (q0 ^ 0x80808080u);
        const int32_t qs1  = (int32_t) (q1 ^ 0x80808080u);
        const int32_t qs2  = (int32_t) (q2 ^ 0x80808080u);
        const int32_t qs3  = (int32_t) (q3 ^ 0x80808080u);
        const int64_t k4_0 = (int64_t) kt << 2;
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            if (ti < tc_n) {
                const int32_t * xp = xq_base + (int64_t) ti * k4_stride + k4_0;
                int32_t         a  = acc[ti];
                a                  = q4_dp4a(qs0, xp[0], a);
                a                  = q4_dp4a(qs1, xp[1], a);
                a                  = q4_dp4a(qs2, xp[2], a);
                a                  = q4_dp4a(qs3, xp[3], a);
                acc[ti]            = a;
            }
        }
    }
}

template <int NT, int TC>
Q4_DEV void q4k_fitq_dp4a_blk128_loop(const uint8_t * streams, int32_t tb, int32_t kg, int32_t rr, int32_t n_kt,
                                      int8_t code, const int32_t * xq_base, int32_t k4_stride, int32_t tc_n,
                                      int32_t (&acc)[TC]) {
    switch (code) {
        case 4: q4k_fitq_dp4a_blk128_loop_c<NT, TC, 4>(streams, tb, kg, rr, n_kt, xq_base, k4_stride, tc_n, acc); break;
        case 5: q4k_fitq_dp4a_blk128_loop_c<NT, TC, 5>(streams, tb, kg, rr, n_kt, xq_base, k4_stride, tc_n, acc); break;
        case 2: q4k_fitq_dp4a_blk128_loop_c<NT, TC, 2>(streams, tb, kg, rr, n_kt, xq_base, k4_stride, tc_n, acc); break;
        case 3: q4k_fitq_dp4a_blk128_loop_c<NT, TC, 3>(streams, tb, kg, rr, n_kt, xq_base, k4_stride, tc_n, acc); break;
        case 6: q4k_fitq_dp4a_blk128_loop_c<NT, TC, 6>(streams, tb, kg, rr, n_kt, xq_base, k4_stride, tc_n, acc); break;
        case 1: q4k_fitq_dp4a_blk128_loop_c<NT, TC, 1>(streams, tb, kg, rr, n_kt, xq_base, k4_stride, tc_n, acc); break;
        default: q4k_fitq_dp4a_blk128_loop_c<NT, TC, 0>(streams, tb, kg, rr, n_kt, xq_base, k4_stride, tc_n, acc); break;
    }
}

template <int NT, int TC>
Q4_DEV void q4k_fitq_dp4a_blk128(const q4_item & it, unsigned char * lds, const q4a_fitq_dp4a & a) {
    static_assert(NT == 256, "q4k_fitq_dp4a_blk128: requires NT == 256");
    int32_t * const red_i = q4_lds_take<int32_t>(lds, (size_t) NT);
    float * const   y_lds = reinterpret_cast<float *>(red_i);

    const int     tid    = it.tid();
    const int     kg     = tid >> 7;   // 0..1: K-tile parity
    const int     r      = tid & 127;  // 0..127: row in 128-row output block
    const int     strip  = r >> 4;     // 0..7
    const int     rr     = r & 15;     // 0..15
    const int32_t log_r0 = it.bx() * 128;

    int32_t               N         = 0;
    int32_t               K         = 0;
    const uint8_t *       base      = nullptr;
    q4_fitq_slice_desc    d{};
    const int32_t *       xq_base   = nullptr;
    int32_t               tc_n      = 1;
    int32_t               x_rid0    = 0;
    int32_t               out_col0  = 0;
    bool                  use_epi   = true;

    if (a.mode == 0) {
        N = a.mm.w.n_out;
        K = a.mm.w.n_in;
        const int32_t local_t0 = it.by() * TC;
        if (log_r0 >= N || local_t0 >= a.t_count || a.mm.w.data == nullptr) {
            return;
        }
        base     = a.mm.w.data;
        d        = a.mm.w.fitq[0];
        tc_n     = (a.t_count - local_t0) < TC ? (a.t_count - local_t0) : TC;
        xq_base  = a.xq + (int64_t) local_t0 * (K >> 2);
        x_rid0   = local_t0;
        out_col0 = a.t_off + local_t0;
        use_epi  = true;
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
        base             = a.w.experts != nullptr ? a.w.experts[e] : nullptr;
        if (base == nullptr) {
            return;
        }
        d        = a.w.fitq[e];
        tc_n     = 1;
        x_rid0   = a.shared_x != 0 ? lt : slot;
        xq_base  = a.xq + (int64_t) x_rid0 * (K >> 2);
        out_col0 = slot;
        use_epi  = false;
    }

    const int32_t log_blk = (d.row_block > 0) ? (log_r0 / d.row_block) : 0;
    const int32_t raw_blk = (d.rows_map != nullptr) ? d.rows_map[log_blk] : log_blk;
    const int32_t raw_r0  = (d.row_block > 0) ? (raw_blk * d.row_block + (log_r0 - log_blk * d.row_block)) : log_r0;
    const int32_t raw_rt  = (raw_r0 >> 4) + strip;
    const int32_t n_kt    = K >> 4;
    const int32_t k4      = K >> 2;
    const int32_t nw      = d.code >= 0 ? q4k_fitq_tile_words(d.code) : 0;
    const int32_t tb      = nw * 4;

    int32_t acc[TC];
    Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
        acc[ti] = 0;
    }

    if (d.code >= 0) {
        const uint8_t * const streams = base + d.off_streams + (uint64_t) raw_rt * (uint64_t) n_kt * (uint64_t) tb;
        q4k_fitq_dp4a_blk128_loop<NT, TC>(streams, tb, kg, rr, n_kt, d.code, xq_base, k4, tc_n, acc);
    } else {
        const uint8_t * const row_ptr = base + d.off_streams + (uint64_t) (raw_r0 + r) * (uint64_t) K;
        for (int32_t kt = kg; kt < n_kt; kt += 2) {
            const uint32_t * qw   = reinterpret_cast<const uint32_t *>(row_ptr + (uint64_t) (kt << 4));
            const int32_t    qs0  = (int32_t) (qw[0] ^ 0x80808080u);
            const int32_t    qs1  = (int32_t) (qw[1] ^ 0x80808080u);
            const int32_t    qs2  = (int32_t) (qw[2] ^ 0x80808080u);
            const int32_t    qs3  = (int32_t) (qw[3] ^ 0x80808080u);
            const int32_t    k4_0 = kt << 2;
            Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                if (ti < tc_n) {
                    const int32_t * xp = xq_base + (int64_t) ti * k4 + k4_0;
                    int32_t         s  = acc[ti];
                    s                  = q4_dp4a(qs0, xp[0], s);
                    s                  = q4_dp4a(qs1, xp[1], s);
                    s                  = q4_dp4a(qs2, xp[2], s);
                    s                  = q4_dp4a(qs3, xp[3], s);
                    acc[ti]            = s;
                }
            }
        }
    }

    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const bool             is_plain  = (d.code < 0);
    const float            centre_s8 = (is_plain ? 128.0f : ((float) d.centre256 * (1.0f / 256.0f))) - 128.0f;
    const float            unit      = is_plain ? 1.0f : d.unit;
    const float            sr        = tid < 128 ? q4_f16_to_f32(s_row_ptr[raw_r0 + tid]) : 0.0f;
    const float            inv_sqrt  = q4k_fitq_inv_sqrt_pow2(128);
    const uint32_t * const out_signs =
        d.off_out_signs != UINT64_MAX ? reinterpret_cast<const uint32_t *>(base + d.off_out_signs) : nullptr;

    for (int ti = 0; ti < tc_n; ++ti) {
        red_i[tid] = acc[ti];
        q4_sync(it);

        float v = 0.0f;
        if (tid < 128) {
            const int32_t dot  = red_i[tid] + red_i[tid + 128];
            const int32_t xrid = x_rid0 + ti;
            v                  = ((float) dot - centre_s8 * (float) a.x_sum[xrid]) * (unit * a.x_scale[xrid] * sr);
            const float o1     = q4_shfl_xor(it, v, 1);
            v                  = (tid & 1) ? (o1 - v) : (v + o1);
            const float o2     = q4_shfl_xor(it, v, 2);
            v                  = (tid & 2) ? (o2 - v) : (v + o2);
            const float o4     = q4_shfl_xor(it, v, 4);
            v                  = (tid & 4) ? (o4 - v) : (v + o4);
            const float o8     = q4_shfl_xor(it, v, 8);
            v                  = (tid & 8) ? (o8 - v) : (v + o8);
        }
        q4_sync(it);
        if (tid < 128) {
            y_lds[tid] = v;
        }
        q4_sync(it);

        for (int32_t h = 16; h < 128; h <<= 1) {
            if (tid < 64) {
                const int32_t lo = tid & (h - 1);
                const int32_t i0 = ((tid - lo) << 1) + lo;
                const int32_t i1 = i0 + h;
                const float   u  = y_lds[i0];
                const float   w  = y_lds[i1];
                y_lds[i0]        = u + w;
                y_lds[i1]        = u - w;
            }
            q4_sync(it);
        }
        if (tid < 128) {
            float out = y_lds[tid] * inv_sqrt;
            if (out_signs != nullptr) {
                const int32_t  b  = raw_r0 + tid;
                const uint32_t sw = out_signs[b >> 5];
                if ((sw >> (b & 31)) & 1u) {
                    out = -out;
                }
            }
            if (use_epi) {
                q4k_fitq_store_epi(a.mm, log_r0 + tid, out_col0 + ti, out);
            } else {
                a.y_moe[(int64_t) (out_col0 + ti) * a.ldy_moe + log_r0 + tid] = out;
            }
        }
        if (ti + 1 < tc_n) {
            q4_sync(it);
        }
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

        // Fast path for the common rot_out == NT == 128 case: stages h = 1, 2, 4, 8 run in sub-group registers
        // via q4_shfl_xor (valid for all Q4_WARP >= 16), cutting barriers from 9 down to 4 with bit-identical math.
        if (a.blk_rows == NT && d.rot_out == NT) {
            float v = 0.0f;
            if (a.part_i32 != nullptr) {
                const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
                const bool             is_plain  = (d.code < 0);
                const float            centre_s8 = (is_plain ? 128.0f : ((float) d.centre256 * (1.0f / 256.0f))) - 128.0f;
                const float            unit      = is_plain ? 1.0f : d.unit;
                const float            xs        = a.x_scale[x_rid];
                const float            xsum_f    = (float) a.x_sum[x_rid];
                const float            us        = unit * xs;
                int32_t                dot       = 0;
                for (int32_t s = 0; s < a.ks; ++s) {
                    dot += a.part_i32[((int64_t) s * a.total_rows + rid) * N + log_r0 + tid];
                }
                const float sr = q4_f16_to_f32(s_row_ptr[raw_r0 + tid]);
                v              = ((float) dot - centre_s8 * xsum_f) * (us * sr);
            } else {
                v = a.part_f32[(int64_t) rid * N + log_r0 + tid];
            }
            const float o1 = q4_shfl_xor(it, v, 1);
            v              = (tid & 1) ? (o1 - v) : (v + o1);
            const float o2 = q4_shfl_xor(it, v, 2);
            v              = (tid & 2) ? (o2 - v) : (v + o2);
            const float o4 = q4_shfl_xor(it, v, 4);
            v              = (tid & 4) ? (o4 - v) : (v + o4);
            const float o8 = q4_shfl_xor(it, v, 8);
            v              = (tid & 8) ? (o8 - v) : (v + o8);
            y_lds[tid]     = v;
            q4_sync(it);

            constexpr int32_t half_b = NT >> 1;
            for (int32_t h = 16; h < NT; h <<= 1) {
                if (tid < half_b) {
                    const int32_t lo = tid & (h - 1);
                    const int32_t i0 = ((tid - lo) << 1) + lo;
                    const int32_t i1 = i0 + h;
                    const float   u  = y_lds[i0];
                    const float   w  = y_lds[i1];
                    y_lds[i0]        = u + w;
                    y_lds[i1]        = u - w;
                }
                q4_sync(it);
            }
            const float            inv_sqrt  = q4k_fitq_inv_sqrt_pow2(NT);
            const uint32_t * const out_signs =
                d.off_out_signs != UINT64_MAX ? reinterpret_cast<const uint32_t *>(base + d.off_out_signs) : nullptr;
            float out = y_lds[tid] * inv_sqrt;
            if (out_signs != nullptr) {
                const int32_t  b  = raw_r0 + tid;
                const uint32_t sw = out_signs[b >> 5];
                if ((sw >> (b & 31)) & 1u) {
                    out = -out;
                }
            }
            if (use_mm_epi) {
                q4k_fitq_store_epi(a.mm, log_r0 + tid, out_col, out);
            } else {
                a.y[(int64_t) out_col * a.ldy + log_r0 + tid] = out;
            }
            return;
        }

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
    if (!q4k_fitq_tile_valid(e, c0, nc, a.mm.max_experts, a.mm.T, 64)) {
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
