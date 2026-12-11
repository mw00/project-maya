// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// gpu/q4k_fitq_cu_dec.h - CUDA (cc >= 70) fused 128-row slab decode/verify kernels for FITQ 1.0:
//   1. q4k_fitq_cu_slab128<TC>: 8 warps = 8 strips x (16 rows x 2 K-halves), coalesced 64B file-tile loads,
//      warp-shuffle c0 reuse, zero K-loop barriers, exact int32 atomic split-K (self-zeroing), coalesced
//      128B plain8 fast path for unrotated heads, and fused zero-barrier 128-pt in-warp FWHT epilogue
//      (bit-identical to q4k_fitq_dp4a_mm + q4k_fitq_a8_finalize).
// Split-K is sized purely from q4_gpu_caps::n_cu and tensor shape (no arch-name checks, no fixed grids).
// Compiles cleanly as a no-op stub under HIP, SYCL, and -DQ4_GPU_EMU.

#pragma once

#include "q4_gpu.h"
#include "q4k_fitq_canon.h"
#include "q4k_fitq_dp4a.h"
#include "q4k_fitq_moe_grp.h"
#include "q4k_fitq_rot_a8.h"

#include <cstddef>
#include <cstdint>

struct q4a_fitq_cu_dec {
    q4a_mm          mm{};              // mode 0 (dense) descriptor
    q4_wdesc        w{};               // mode 1 (MoE) weight descriptor
    const int32_t * xq        = nullptr;
    const float *   x_scale   = nullptr;
    const int32_t * x_sum     = nullptr;
    const int32_t *          sel        = nullptr;  // mode 1 expert ids [T][lsel]
    const q4k_fitq_moe_grp * groups     = nullptr;  // mode 1 device-grouped verify window (optional)
    const int32_t *          groups_cnt = nullptr;  // [1] active group count
    float *                  y_moe      = nullptr;  // mode 1 output buffer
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
    const float *   x_in      = nullptr;  // mode 1 fused rot_a8 input (mode 0 reads mm.x)
    int32_t         ldx_in    = 0;        // mode 1 fused rot_a8 input stride
    int32_t         k0_in     = 0;        // mode 1 fused rot_a8: 0 = row t, >0 = row t * k0_in + j
};

constexpr int q4k_fitq_cu_slab_nt = 256;  // 8 warps = 8 strips x (16 rows x 2 K-halves)

Q4_HD size_t q4k_fitq_cu_slab_lds(int32_t tc, int32_t rot_k = 0) {
    if (rot_k > 0) {
        const size_t xq_b   = q4k_fitq_align16((size_t) (rot_k >> 2) * sizeof(int32_t));
        const size_t rot_b  = q4k_fitq_align16((size_t) rot_k * sizeof(float)) + 64u;
        const size_t dot_b  = (size_t) tc * 128u * sizeof(int32_t);
        const size_t work_b = rot_b > dot_b ? rot_b : dot_b;
        return xq_b + 16u + work_b;
    }
    // s_dot[tc][128] int32 + 16B flag (at most 4112 B for tc=8)
    return q4k_fitq_align16((size_t) tc * 128u * sizeof(int32_t)) + 16u;
}

inline int32_t q4k_fitq_cu_plan_ks(int32_t N, int32_t n_slots, int32_t K, const q4_gpu_caps * caps, int32_t max_slabs,
                                   int32_t tc = 1) {
    const int32_t n_slabs = N / 128;
    const int32_t n_kt    = K / 16;
    const int64_t active  = (int64_t) n_slabs * (int64_t) n_slots;
    if (n_slabs <= 0 || n_slots <= 0 || active > (int64_t) max_slabs) {
        return 1;
    }
    if (caps != nullptr && (caps->cc == 70 || (caps->cc >= 70 && tc == 1))) {
        // cu_slab128_t1 runs 4 CTAs/SM (LAUNCH_BOUNDS(256, 4)). Fill up to 4 CTAs/SM with
        // divisor-friendly K-splits (min 8 K-tiles = 128 elements per CTA) to saturate memory bandwidth.
        int32_t ks = q4k_fitq_plan_ks_core(active, n_kt, 8, 16, 4, q4k_fitq_cu_slab_lds(8), caps);
        if (ks > 1 && n_kt >= 16 && (n_kt % ks) != 0) {
            int32_t d = ks;
            while (d > 1 && (n_kt % d) != 0) {
                --d;
            }
            if (d >= 2 && active * d >= (int64_t) caps->n_cu * 3) {
                ks = d;
            }
        }
        return ks;
    }
    return q4k_fitq_plan_ks_core(active, n_kt, 8, 16, 2, q4k_fitq_cu_slab_lds(8), caps);
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 520

// Fast branchless 4-step row decoder using warp shuffle for c0 = w[(rr - 1) & 15] on Q3 codes (4, 5, 6).
// All 32 lanes of the warp must execute together: lanes 0..15 (kh=0) share one tile, lanes 16..31 (kh=1) share another.
template <int CODE>
static __device__ __forceinline__ void q4k_fitq_cu_decode_row4(const q4_item & it, const uint32_t * w, int32_t rr,
                                                               int32_t kh, uint32_t & q0, uint32_t & q1, uint32_t & q2,
                                                               uint32_t & q3) {
    if constexpr (CODE == 4 || CODE == 5 || CODE == 6) {
        const uint32_t c1 = w[rr];
        const uint32_t c0 = q4_shfl(it, c1, (kh << 4) | ((rr - 1) & 15));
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
            const int32_t  hb = kh << 4;
            const uint32_t fa = w[16 + rr];
            const uint32_t fb = (rr < 8) ? w[32 + rr] : 0u;
            const int32_t  fi = 3 * (rr >> 1);
            auto pick_f = [&](int32_t idx) -> uint32_t {
                const uint32_t lo = q4_shfl(it, fa, hb | (idx & 15));
                const uint32_t hi = q4_shfl(it, fb, hb | (idx & 7));
                return idx < 16 ? lo : hi;
            };
            const uint32_t u0 = pick_f(fi);
            const uint32_t u1 = pick_f(fi + 1);
            const uint32_t u2 = pick_f(fi + 2);
            uint32_t       f0, f1, f2, f3;
            if ((rr & 1) == 0) {
                f0 = u0 & 0x07070707u;
                f1 = (u0 >> 3) & 0x07070707u;
                f2 = u1 & 0x07070707u;
                f3 = (u1 >> 3) & 0x07070707u;
            } else {
                f0 = u2 & 0x07070707u;
                f1 = (u2 >> 3) & 0x07070707u;
                f2 = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                f3 = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            }
            q0 = 4u * cv0 + 7u * f0;
            q1 = 4u * cv1 + 7u * f1;
            q2 = 4u * cv2 + 7u * f2;
            q3 = 4u * cv3 + 7u * f3;
        } else {
            const uint2 fv = *reinterpret_cast<const uint2 *>(w + 16 + (rr << 1));
            q0             = 4u * cv0 + 3u * (fv.x & 0x0F0F0F0Fu);
            q1             = 4u * cv1 + 3u * ((fv.x >> 4) & 0x0F0F0F0Fu);
            q2             = 4u * cv2 + 3u * (fv.y & 0x0F0F0F0Fu);
            q3             = 4u * cv3 + 3u * ((fv.y >> 4) & 0x0F0F0F0Fu);
        }
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        const int32_t hb = kh << 4;
        if constexpr (CODE == 3) {
            const uint32_t r0  = (rr < 12) ? w[rr] : 0u;
            const uint32_t r1  = w[12 + rr];
            const int32_t  s0  = (rr == 0) ? 366 : (24 * rr - 18);
            const int32_t  wi  = s0 >> 5;
            const int32_t  bo  = s0 & 31;
            const int32_t  w1i = wi + 1 < 12 ? wi + 1 : 0;
            const int32_t  w2i = wi + 2 < 12 ? wi + 2 : wi - 10;
            const uint32_t w0  = q4_shfl(it, r0, hb | wi);
            const uint32_t w1  = q4_shfl(it, r0, hb | w1i);
            const uint32_t w2  = q4_shfl(it, r0, hb | w2i);
            const uint32_t p0  = bo ? ((w0 << bo) | (w1 >> (32 - bo))) : w0;
            const uint32_t p1  = bo ? ((w1 << bo) | (w2 >> (32 - bo))) : w1;
            const uint32_t x0  = p0 >> 8;
            const uint32_t x1  = ((p0 << 6) | (p1 >> 26)) >> 8;
            const uint32_t x2  = ((p0 << 12) | (p1 >> 20)) >> 8;
            const uint32_t x3  = ((p0 << 18) | (p1 >> 14)) >> 8;
            const uint32_t a0  = x0 * 0xA4B0A0D3u;
            const uint32_t a1  = x1 * 0x56A38BFBu;
            const uint32_t a2  = x2 * 0x67BC822Du;
            const uint32_t a3  = x3 * 0xED744423u;
            q0 = (a0 & 0x0F0F0F0Fu) + ((a0 >> 4) & 0x0F0F0F0Fu) + 4u * (r1 & 0x03030303u);
            q1 = (a1 & 0x0F0F0F0Fu) + ((a1 >> 4) & 0x0F0F0F0Fu) + 4u * ((r1 >> 2) & 0x03030303u);
            q2 = (a2 & 0x0F0F0F0Fu) + ((a2 >> 4) & 0x0F0F0F0Fu) + 4u * ((r1 >> 4) & 0x03030303u);
            q3 = (a3 & 0x0F0F0F0Fu) + ((a3 >> 4) & 0x0F0F0F0Fu) + 4u * ((r1 >> 6) & 0x03030303u);
        } else if constexpr (CODE == 0 || CODE == 1 || CODE == 2) {
            uint32_t x0, x1, x2, x3;
            if constexpr (CODE == 0) {
                const uint32_t c1 = w[rr];
                const uint32_t c0 = q4_shfl(it, c1, hb | ((rr - 1) & 15));
                x0                = (c0 << 8) | (c1 >> 24);
                x1                = (c0 << 16) | (c1 >> 16);
                x2                = (c0 << 24) | (c1 >> 8);
                x3                = c1;
            } else {
                constexpr int32_t nw  = (CODE == 2) ? 24 : 20;
                const uint32_t    r0  = w[rr];
                const uint32_t    r1  = (rr < (nw - 16)) ? w[16 + rr] : 0u;
                const int32_t     s0  = (CODE == 2) ? (rr == 0 ? 748 : (48 * rr - 20)) : (rr == 0 ? 618 : (40 * rr - 22));
                const int32_t     wi  = s0 >> 5;
                const int32_t     bo  = s0 & 31;
                const int32_t     w1i = wi + 1 < nw ? wi + 1 : 0;
                const int32_t     w2i = wi + 2 < nw ? wi + 2 : (wi + 2 - nw);
                auto pick = [&](int32_t idx) -> uint32_t {
                    const uint32_t lo = q4_shfl(it, r0, hb | (idx & 15));
                    const uint32_t hi = q4_shfl(it, r1, hb | (idx & 7));
                    return idx < 16 ? lo : hi;
                };
                const uint32_t w0 = pick(wi);
                const uint32_t w1 = pick(w1i);
                const uint32_t w2 = pick(w2i);
                const uint32_t p0 = bo ? ((w0 << bo) | (w1 >> (32 - bo))) : w0;
                const uint32_t p1 = bo ? ((w1 << bo) | (w2 >> (32 - bo))) : w1;
                if constexpr (CODE == 2) {
                    const uint32_t p2 = w2 << bo;
                    x0                = p0;
                    x1                = (p0 << 12) | (p1 >> 20);
                    x2                = (p0 << 24) | (p1 >> 8);
                    x3                = (p1 << 4) | (p2 >> 28);
                } else {
                    x0 = p0;
                    x1 = (p0 << 10) | (p1 >> 22);
                    x2 = (p0 << 20) | (p1 >> 12);
                    x3 = (p0 << 30) | (p1 >> 2);
                }
            }
            const uint32_t m0 = x0 * 0x229C08B7u;
            const uint32_t m1 = x1 * 0x1721C301u;
            const uint32_t m2 = x2 * 0x1CBE79B1u;
            const uint32_t m3 = x3 * 0xEF93FDEDu;
            q0                = (m0 & 0x87878787u) * 0x11u + m0;
            q1                = (m1 & 0x87878787u) * 0x11u + m1;
            q2                = (m2 & 0x87878787u) * 0x11u + m2;
            q3                = (m3 & 0x87878787u) * 0x11u + m3;
        } else {
            q4k_fitq_decode_row4<CODE>(w, rr, q0, q1, q2, q3);
        }
#else
        q4k_fitq_decode_row4<CODE>(w, rr, q0, q1, q2, q3);
#endif
    }
}

template <int TC, int CODE>
static __device__ __forceinline__ void q4k_fitq_cu_slab_kloop(
    const q4_item & it, const uint8_t * base, uint64_t off_streams, int32_t raw_r0, int32_t rr, int32_t kh, int32_t K,
    int32_t n_kt, int32_t kt_b, int32_t kt_e, const int32_t * xq, int32_t x_row0, int32_t tn, int32_t acc[TC]) {
    const int32_t   k4 = K >> 2;
    const int32_t * xp[TC];
    Q4_UNROLL for (int t = 0; t < TC; ++t) {
        xp[t] = xq + (int64_t) (x_row0 + (t < tn ? t : 0)) * k4;
    }
    if constexpr (CODE < 0) {
        const uint8_t * row_p = base + off_streams + (uint64_t) (raw_r0 + rr) * (uint64_t) K;
        for (int32_t kt = kt_b + kh; kt < kt_e; kt += 2) {
            const uint4   qv = *reinterpret_cast<const uint4 *>(row_p + (uint64_t) kt * 16u);
            const int32_t w0 = (int32_t) (qv.x ^ 0x80808080u);
            const int32_t w1 = (int32_t) (qv.y ^ 0x80808080u);
            const int32_t w2 = (int32_t) (qv.z ^ 0x80808080u);
            const int32_t w3 = (int32_t) (qv.w ^ 0x80808080u);
            Q4_UNROLL for (int t = 0; t < TC; ++t) {
                const int4 xv = *reinterpret_cast<const int4 *>(xp[t] + kt * 4);
                acc[t]        = q4_dp4a(w0, xv.x, acc[t]);
                acc[t]        = q4_dp4a(w1, xv.y, acc[t]);
                acc[t]        = q4_dp4a(w2, xv.z, acc[t]);
                acc[t]        = q4_dp4a(w3, xv.w, acc[t]);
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
            q4k_fitq_cu_decode_row4<CODE>(it, tw, rr, kh, q0, q1, q2, q3);
            if (ok) {
                const int32_t w0 = (int32_t) (q0 ^ 0x80808080u);
                const int32_t w1 = (int32_t) (q1 ^ 0x80808080u);
                const int32_t w2 = (int32_t) (q2 ^ 0x80808080u);
                const int32_t w3 = (int32_t) (q3 ^ 0x80808080u);
                Q4_UNROLL for (int t = 0; t < TC; ++t) {
                    const int4 xv = *reinterpret_cast<const int4 *>(xp[t] + kt * 4);
                    acc[t]        = q4_dp4a(w0, xv.x, acc[t]);
                    acc[t]        = q4_dp4a(w1, xv.y, acc[t]);
                    acc[t]        = q4_dp4a(w2, xv.z, acc[t]);
                    acc[t]        = q4_dp4a(w3, xv.w, acc[t]);
                }
            }
        }
    }
}

// Zero-bank-conflict, 256-thread (8-warp) in-CTA FWHT + A8 quantize prologue for ROT_K == 512.
// Bit-identical Sylvester butterfly order to q4k_fitq_rot_a8_one / q4k_fitq_rot_a8_fast_k_one; 3 barriers total
// (final barrier makes s_xq visible for the K-loop; s_xs/s_xsum are read only after the K-loop's barrier).
template <int ROT_K>
static __device__ __forceinline__ void q4k_fitq_cu_rot_a8_256(
    const q4_item & it, float * s_rot, float * red_f, const float * x_row, int32_t * s_xq, float * s_xs,
    int32_t * s_xsum, const q4_fitq_slice_desc & d) {
    static_assert(ROT_K == 512, "q4k_fitq_cu_rot_a8_256: ROT_K must be 512");
    const int  tid   = it.tid();
    const int  wid   = tid >> 5;
    const int  lane  = tid & 31;
    int32_t *  red_i = reinterpret_cast<int32_t *>(red_f + 8);

    if constexpr (ROT_K == 512) {
        const int      base = tid << 1;
        const uint32_t sw   = (d.in_signs != nullptr) ? d.in_signs[base >> 5] : 0u;
        const int      sb   = base & 31;
        float          v0, v1;
        if (d.in_perm == nullptr) {
            if ((((uintptr_t) x_row) & 7u) == 0u) {
                const float2 f2 = *reinterpret_cast<const float2 *>(x_row + base);
                v0              = f2.x;
                v1              = f2.y;
            } else {
                v0 = x_row[base + 0];
                v1 = x_row[base + 1];
            }
        } else {
            v0 = x_row[d.in_perm[base + 0]];
            v1 = x_row[d.in_perm[base + 1]];
        }
        if ((sw >> (sb + 0)) & 1u) v0 = -v0;
        if ((sw >> (sb + 1)) & 1u) v1 = -v1;

        {
            const float t0 = v0 + v1;
            const float t1 = v0 - v1;
            v0             = t0;
            v1             = t1;
        }
        Q4_UNROLL for (int st = 1; st <= 16; st <<= 1) {
            const bool  hi = (lane & st) != 0;
            const float o0 = q4_shfl_xor(it, v0, st);
            const float o1 = q4_shfl_xor(it, v1, st);
            v0             = hi ? (o0 - v0) : (v0 + o0);
            v1             = hi ? (o1 - v1) : (v1 + o1);
        }
        const int w_off                             = wid << 6;
        s_rot[w_off + 0 + (lane ^ (wid << 2))]      = v0;
        s_rot[w_off + 32 + (lane ^ (wid << 2) ^ 16)] = v1;
        q4_sync(it);

        const int pos       = tid >> 2;
        const int side      = tid & 3;
        const int orig_lane = pos >> 1;
        const int orig_k    = pos & 1;
        const int rd0       = (orig_k << 5) + (orig_lane ^ (side << 2) ^ (orig_k << 4));
        const int rd1       = (orig_k << 5) + (orig_lane ^ ((side + 4) << 2) ^ (orig_k << 4));
        float     u0        = s_rot[(side << 6) + rd0];
        float     u1        = s_rot[((side + 4) << 6) + rd1];
        {
            const float a0 = q4_shfl_xor(it, u0, 1);
            const float a1 = q4_shfl_xor(it, u1, 1);
            u0             = (side & 1) ? (a0 - u0) : (u0 + a0);
            u1             = (side & 1) ? (a1 - u1) : (u1 + a1);
            const float b0 = q4_shfl_xor(it, u0, 2);
            const float b1 = q4_shfl_xor(it, u1, 2);
            u0             = (side & 2) ? (b0 - u0) : (u0 + b0);
            u1             = (side & 2) ? (b1 - u1) : (u1 + b1);
            const float t0 = u0 + u1;
            const float t1 = u0 - u1;
            u0             = t0;
            u1             = t1;
        }
        const float inv_sqrt = q4k_fitq_inv_sqrt_pow2(512);
        u0 *= inv_sqrt;
        u1 *= inv_sqrt;
        const float wmx = q4_warp_max(it, q4_max(q4_fabsf(u0), q4_fabsf(u1)));
        if (lane == 0) {
            red_f[wid] = wmx;
        }
        q4_sync(it);
        float amax = 0.0f;
        Q4_UNROLL for (int w = 0; w < 8; ++w) {
            amax = q4_max(amax, red_f[w]);
        }
        const float scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_s = amax > 0.0f ? (127.0f / amax) : 0.0f;

        const int32_t  q0     = q4k_fitq_clamp_i8(u0 * inv_s);
        const int32_t  q1     = q4k_fitq_clamp_i8(u1 * inv_s);
        const bool     q_lead = (pos & 3) == 0;
        const int      q_col  = pos >> 2;
        {
            const uint32_t b0  = (uint32_t) (uint8_t) (int8_t) q0;
            const uint32_t b1  = (uint32_t) q4_shfl_xor(it, (int) b0, 4);
            const uint32_t p16 = b0 | (b1 << 8);
            const uint32_t p32 = p16 | ((uint32_t) q4_shfl_xor(it, (int) p16, 8) << 16);
            if (q_lead) {
                s_xq[(side << 4) + q_col] = (int32_t) p32;
            }
        }
        {
            const uint32_t b0  = (uint32_t) (uint8_t) (int8_t) q1;
            const uint32_t b1  = (uint32_t) q4_shfl_xor(it, (int) b0, 4);
            const uint32_t p16 = b0 | (b1 << 8);
            const uint32_t p32 = p16 | ((uint32_t) q4_shfl_xor(it, (int) p16, 8) << 16);
            if (q_lead) {
                s_xq[((side + 4) << 4) + q_col] = (int32_t) p32;
            }
        }
        int32_t wsum = q0 + q1;
        Q4_UNROLL for (int off = 16; off > 0; off >>= 1) {
            wsum += q4_shfl_xor(it, wsum, off);
        }
        if (lane == 0) {
            red_i[wid] = wsum;
        }
        q4_sync(it);
        if (tid == 0) {
            int32_t total = 0;
            Q4_UNROLL for (int w = 0; w < 8; ++w) {
                total += red_i[w];
            }
            s_xs[0]   = scale;
            s_xsum[0] = total;
        }
    }
}

#endif  // CUDA >= 700

// Grid:
//   mode 0 (dense):  (N/128, ks, ceil(t_count / TC))
//   mode 1 (MoE):    (N/128, ks, t_count * k_il)   [TC == 1]
// Optional fused in-CTA rot_a8 when ROT_K == 512 (TC == 1, bit-identical to q4k_fitq_rot_a8).
// SPEC_CODE == -2: runtime dispatch across all codes; SPEC_CODE >= -1: compile-time single-code kernel.
template <int NT, int TC, int ROT_K = 0, int SPEC_CODE = -2>
Q4_DEV void q4k_fitq_cu_slab128(const q4_item & it, unsigned char * lds, const q4a_fitq_cu_dec & a) {
    static_assert(NT == 256, "q4k_fitq_cu_slab128: requires NT == 256");
    static_assert(ROT_K == 0 || (TC == 1 && ROT_K == 512),
                  "q4k_fitq_cu_slab128: fused ROT_K requires TC == 1 and ROT_K == 512");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 520
    const int32_t slab = it.bx();
    const int32_t ks_i = it.by();
    const int32_t z_i  = it.bz();
    const int32_t tid  = it.tid();
    const int32_t wid  = tid >> 5;   // 0..7 (strip index in 128-row slab)
    const int32_t lane = tid & 31;
    const int32_t rr   = lane & 15;  // 0..15 (row within 16-row strip)
    const int32_t kh   = lane >> 4;  // 0 or 1 (K-half within warp)

    int32_t                    N        = 0;
    int32_t                    K        = 0;
    const uint8_t *            base     = nullptr;
    const q4_fitq_slice_desc * dp       = nullptr;
    int32_t                    x_row0   = 0;
    int32_t                    out_col0 = 0;
    int32_t                    tn       = 1;
    bool                       use_mm   = true;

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
        dp       = a.mm.w.fitq;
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
        dp               = a.w.fitq + e;
        x_row0           = a.shared_x != 0 ? lt : z_i;
        out_col0         = z_i;
        tn               = 1;
        use_mm           = false;
    }
    if (base == nullptr || dp == nullptr) {
        return;
    }

    const int32_t * xq_ptr    = a.xq;
    int32_t         x_row_eff = x_row0;

    if constexpr (ROT_K > 0) {
        const size_t    xq_off = q4k_fitq_align16((size_t) (ROT_K >> 2) * sizeof(int32_t));
        int32_t * const s_xq   = reinterpret_cast<int32_t *>(lds);
        float * const   s_xs   = reinterpret_cast<float *>(lds + xq_off);
        int32_t * const s_xsum = reinterpret_cast<int32_t *>(lds + xq_off + 4u);
        unsigned char * s_work = lds + xq_off + 16u;

        const float * x_row = nullptr;
        if (a.mode == 0) {
            const int32_t src_idx = (a.mm.cols != nullptr) ? a.mm.cols[a.t_off] : a.t_off;
            x_row                 = a.mm.x + (int64_t) src_idx * a.mm.ldx;
        } else {
            const int32_t lt = z_i / a.k_il;
            const int32_t j  = z_i - lt * a.k_il;
            const int32_t t  = a.t_off + lt;
            const int32_t xr = a.k0_in > 0 ? (t * a.k0_in + j) : t;
            x_row            = a.x_in + (int64_t) xr * a.ldx_in;
        }
        const q4_fitq_slice_desc d_rot = *dp;
        float * const            s_rot = reinterpret_cast<float *>(s_work);
        float * const            red_f = reinterpret_cast<float *>(s_work + q4k_fitq_align16((size_t) ROT_K * sizeof(float)));
        q4k_fitq_cu_rot_a8_256<ROT_K>(it, s_rot, red_f, x_row, s_xq, s_xs, s_xsum, d_rot);
        xq_ptr    = s_xq;
        x_row_eff = 0;
    }

    const int32_t          log_m0     = slab * 128;
    const int32_t          d_code     = dp->code;
    const int32_t          d_rot_out  = dp->rot_out;
    const int32_t          d_row_blk  = dp->row_block;
    const int32_t * const  d_rows_map = dp->rows_map;
    const uint64_t         d_off_str  = dp->off_streams;
    const uint64_t         d_off_srow = dp->off_s_row;

    // Coalesced 128B fast path for unrotated plain8 projections (e.g. lm_head): 8 lanes/row loading uint4.
    if (a.mode == 0 && d_code < 0 && a.ks == 1 && d_rot_out <= 1 && (K & 127) == 0) {
        const int32_t          sub       = lane & 7;
        const int32_t          r_grp     = lane >> 3;  // 0..3
        const int32_t          k4        = K >> 2;
        const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d_off_srow);
        for (int32_t grp = 0; grp < 4; ++grp) {
            const int32_t row   = log_m0 + wid * 16 + grp * 4 + r_grp;
            const int32_t lb    = (d_row_blk > 0) ? (row / d_row_blk) : 0;
            const int32_t rb    = (d_rows_map != nullptr) ? d_rows_map[lb] : lb;
            const int32_t raw_r = (d_row_blk > 0) ? (rb * d_row_blk + (row - lb * d_row_blk)) : row;
            const uint8_t * wp  = base + d_off_str + (uint64_t) raw_r * (uint64_t) K;
            int32_t         pacc[TC];
            Q4_UNROLL for (int t = 0; t < TC; ++t) {
                pacc[t] = 0;
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            if constexpr (TC == 1) {
                if ((K & 255) == 0) {
                    const int32_t * const x0p = xq_ptr + (int64_t) x_row_eff * k4;
                    for (int32_t k = sub * 16; k < K; k += 256) {
                        const uint4   qa = *reinterpret_cast<const uint4 *>(wp + k);
                        const uint4   qb = *reinterpret_cast<const uint4 *>(wp + k + 128);
                        const int4    xa = *reinterpret_cast<const int4 *>(x0p + (k >> 2));
                        const int4    xb = *reinterpret_cast<const int4 *>(x0p + ((k + 128) >> 2));
                        pacc[0] = q4_dp4a((int32_t) (qa.x ^ 0x80808080u), xa.x, pacc[0]);
                        pacc[0] = q4_dp4a((int32_t) (qa.y ^ 0x80808080u), xa.y, pacc[0]);
                        pacc[0] = q4_dp4a((int32_t) (qa.z ^ 0x80808080u), xa.z, pacc[0]);
                        pacc[0] = q4_dp4a((int32_t) (qa.w ^ 0x80808080u), xa.w, pacc[0]);
                        pacc[0] = q4_dp4a((int32_t) (qb.x ^ 0x80808080u), xb.x, pacc[0]);
                        pacc[0] = q4_dp4a((int32_t) (qb.y ^ 0x80808080u), xb.y, pacc[0]);
                        pacc[0] = q4_dp4a((int32_t) (qb.z ^ 0x80808080u), xb.z, pacc[0]);
                        pacc[0] = q4_dp4a((int32_t) (qb.w ^ 0x80808080u), xb.w, pacc[0]);
                    }
                } else {
                    for (int32_t k = sub * 16; k < K; k += 128) {
                        const uint4   qv = *reinterpret_cast<const uint4 *>(wp + k);
                        const int4    xv = *reinterpret_cast<const int4 *>(xq_ptr + (int64_t) x_row_eff * k4 + (k >> 2));
                        pacc[0]          = q4_dp4a((int32_t) (qv.x ^ 0x80808080u), xv.x, pacc[0]);
                        pacc[0]          = q4_dp4a((int32_t) (qv.y ^ 0x80808080u), xv.y, pacc[0]);
                        pacc[0]          = q4_dp4a((int32_t) (qv.z ^ 0x80808080u), xv.z, pacc[0]);
                        pacc[0]          = q4_dp4a((int32_t) (qv.w ^ 0x80808080u), xv.w, pacc[0]);
                    }
                }
            } else
#endif
            {
            for (int32_t k = sub * 16; k < K; k += 128) {
                const uint4   qv = *reinterpret_cast<const uint4 *>(wp + k);
                const int32_t w0 = (int32_t) (qv.x ^ 0x80808080u);
                const int32_t w1 = (int32_t) (qv.y ^ 0x80808080u);
                const int32_t w2 = (int32_t) (qv.z ^ 0x80808080u);
                const int32_t w3 = (int32_t) (qv.w ^ 0x80808080u);
                Q4_UNROLL for (int t = 0; t < TC; ++t) {
                    if (t < tn) {
                        const int4 xv = *reinterpret_cast<const int4 *>(xq_ptr + (int64_t) (x_row_eff + t) * k4 + (k >> 2));
                        pacc[t]       = q4_dp4a(w0, xv.x, pacc[t]);
                        pacc[t]       = q4_dp4a(w1, xv.y, pacc[t]);
                        pacc[t]       = q4_dp4a(w2, xv.z, pacc[t]);
                        pacc[t]       = q4_dp4a(w3, xv.w, pacc[t]);
                    }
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
                        float xs_p;
                        if constexpr (ROT_K > 0) {
                            xs_p = *reinterpret_cast<const float *>(lds + q4k_fitq_align16((size_t) (ROT_K >> 2) * sizeof(int32_t)));
                        } else {
                            xs_p = a.x_scale[x_row0 + t];
                        }
                        const float val  = (float) pacc[t] * (xs_p * sr);
                        q4k_fitq_store_epi(a.mm, row, out_col0 + t, val);
                    }
                }
            }
        }
        return;
    }

    int32_t *  s_dot  = nullptr;
    uint32_t * s_last = nullptr;
    if constexpr (ROT_K > 0) {
        const size_t xq_off = q4k_fitq_align16((size_t) (ROT_K >> 2) * sizeof(int32_t));
        s_last              = reinterpret_cast<uint32_t *>(lds + xq_off + 8u);
        s_dot               = reinterpret_cast<int32_t *>(lds + xq_off + 16u);
    } else {
        s_dot  = reinterpret_cast<int32_t *>(lds);
        s_last = reinterpret_cast<uint32_t *>(lds + q4k_fitq_align16((size_t) TC * 128u * sizeof(int32_t)));
    }
    const int32_t n_slabs   = N >> 7;
    const int32_t slab_slot = z_i * n_slabs + slab;
    int32_t *     src_dots  = s_dot;

    // Coalesced 128B fast path for rotated/split-K plain8 projections (e.g. ssm_out / wo):
    // 8 lanes/row loading uint4 (128B coalesced) across 4 groups of 4 rows per warp, exact int32 split-K.
    if ((SPEC_CODE == -1 || (SPEC_CODE == -2 && d_code < 0)) && (K & 127) == 0) {
        const int32_t sub   = lane & 7;
        const int32_t r_grp = lane >> 3;  // 0..3
        const int32_t k4    = K >> 2;
        const int32_t n_128 = K >> 7;
        const int32_t k_b   = ((ks_i * n_128) / a.ks) << 7;
        const int32_t k_e   = (((ks_i + 1) * n_128) / a.ks) << 7;
        const int32_t * xp[TC];
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            xp[t] = xq_ptr + (int64_t) (x_row_eff + (t < tn ? t : 0)) * k4;
        }
        int32_t * const g_acc = (a.ks > 1) ? (a.acc_i32 + (int64_t) slab_slot * TC * 128) : nullptr;
        for (int32_t grp = 0; grp < 4; ++grp) {
            const int32_t r_in_slab = wid * 16 + grp * 4 + r_grp;
            const int32_t row       = log_m0 + r_in_slab;
            const int32_t lb        = (d_row_blk > 0) ? (row / d_row_blk) : 0;
            const int32_t rb        = (d_rows_map != nullptr) ? d_rows_map[lb] : lb;
            const int32_t raw_r     = (d_row_blk > 0) ? (rb * d_row_blk + (row - lb * d_row_blk)) : row;
            const uint8_t * wp      = base + d_off_str + (uint64_t) raw_r * (uint64_t) K;
            int32_t         pacc[TC];
            Q4_UNROLL for (int t = 0; t < TC; ++t) {
                pacc[t] = 0;
            }
            for (int32_t k = k_b + sub * 16; k < k_e; k += 128) {
                const uint4   qv = *reinterpret_cast<const uint4 *>(wp + k);
                const int32_t w0 = (int32_t) (qv.x ^ 0x80808080u);
                const int32_t w1 = (int32_t) (qv.y ^ 0x80808080u);
                const int32_t w2 = (int32_t) (qv.z ^ 0x80808080u);
                const int32_t w3 = (int32_t) (qv.w ^ 0x80808080u);
                const int32_t k4o = k >> 2;
                Q4_UNROLL for (int t = 0; t < TC; ++t) {
                    const int4 xv = *reinterpret_cast<const int4 *>(xp[t] + k4o);
                    pacc[t]       = q4_dp4a(w0, xv.x, pacc[t]);
                    pacc[t]       = q4_dp4a(w1, xv.y, pacc[t]);
                    pacc[t]       = q4_dp4a(w2, xv.z, pacc[t]);
                    pacc[t]       = q4_dp4a(w3, xv.w, pacc[t]);
                }
            }
            Q4_UNROLL for (int t = 0; t < TC; ++t) {
                pacc[t] += q4_shfl_xor(it, pacc[t], 4);
                pacc[t] += q4_shfl_xor(it, pacc[t], 2);
                pacc[t] += q4_shfl_xor(it, pacc[t], 1);
            }
            if (sub == 0) {
                if (a.ks == 1) {
                    Q4_UNROLL for (int t = 0; t < TC; ++t) {
                        if (t < tn) {
                            s_dot[t * 128 + r_in_slab] = pacc[t];
                        }
                    }
                } else {
                    Q4_UNROLL for (int t = 0; t < TC; ++t) {
                        if (t < tn) {
                            atomicAdd(g_acc + t * 128 + r_in_slab, pacc[t]);
                        }
                    }
                }
            }
        }
        if (a.ks == 1) {
            q4_sync(it);
        } else {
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
    } else {
        const int32_t lr_st  = log_m0 + wid * 16;
        const int32_t lb_st  = (d_row_blk > 0) ? (lr_st / d_row_blk) : 0;
        const int32_t rb_st  = (d_rows_map != nullptr) ? d_rows_map[lb_st] : lb_st;
        const int32_t raw_r0 = (d_row_blk > 0) ? (rb_st * d_row_blk + (lr_st - lb_st * d_row_blk)) : lr_st;

        const int32_t n_kt = K >> 4;
        const int32_t kt_b = (ks_i * n_kt) / a.ks;
        const int32_t kt_e = ((ks_i + 1) * n_kt) / a.ks;

        int32_t acc[TC];
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            acc[t] = 0;
        }

        if constexpr (SPEC_CODE >= -1) {
            q4k_fitq_cu_slab_kloop<TC, SPEC_CODE>(it, base, d_off_str, raw_r0, rr, kh, K, n_kt, kt_b, kt_e, xq_ptr,
                                                  x_row_eff, tn, acc);
        } else {
            switch (d_code) {
                case -1: q4k_fitq_cu_slab_kloop<TC, -1>(it, base, d_off_str, raw_r0, rr, kh, K, n_kt, kt_b, kt_e, xq_ptr, x_row_eff, tn, acc); break;
                case 0:  q4k_fitq_cu_slab_kloop<TC, 0>(it, base, d_off_str, raw_r0, rr, kh, K, n_kt, kt_b, kt_e, xq_ptr, x_row_eff, tn, acc); break;
                case 1:  q4k_fitq_cu_slab_kloop<TC, 1>(it, base, d_off_str, raw_r0, rr, kh, K, n_kt, kt_b, kt_e, xq_ptr, x_row_eff, tn, acc); break;
                case 2:  q4k_fitq_cu_slab_kloop<TC, 2>(it, base, d_off_str, raw_r0, rr, kh, K, n_kt, kt_b, kt_e, xq_ptr, x_row_eff, tn, acc); break;
                case 3:  q4k_fitq_cu_slab_kloop<TC, 3>(it, base, d_off_str, raw_r0, rr, kh, K, n_kt, kt_b, kt_e, xq_ptr, x_row_eff, tn, acc); break;
                case 4:  q4k_fitq_cu_slab_kloop<TC, 4>(it, base, d_off_str, raw_r0, rr, kh, K, n_kt, kt_b, kt_e, xq_ptr, x_row_eff, tn, acc); break;
                case 5:  q4k_fitq_cu_slab_kloop<TC, 5>(it, base, d_off_str, raw_r0, rr, kh, K, n_kt, kt_b, kt_e, xq_ptr, x_row_eff, tn, acc); break;
                default: q4k_fitq_cu_slab_kloop<TC, 6>(it, base, d_off_str, raw_r0, rr, kh, K, n_kt, kt_b, kt_e, xq_ptr, x_row_eff, tn, acc); break;
            }
        }

        // Combine kh=0 and kh=1 via 1 warp shuffle (0 barriers!)
        Q4_UNROLL for (int t = 0; t < TC; ++t) {
            acc[t] += q4_shfl_xor(it, acc[t], 16);
        }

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
    }

    // Epilogue: warps wid < tn process tokens in parallel (1 warp = 128 rows = 4 rows/lane, 0-barrier FWHT!)
    if (wid >= tn) {
        return;
    }
    const int32_t r_base = lane << 2;
    const int32_t st_ep  = lane >> 2;
    const int32_t lr_ep  = log_m0 + st_ep * 16;
    const int32_t lb_ep  = (d_row_blk > 0) ? (lr_ep / d_row_blk) : 0;
    const int32_t rb_ep  = (d_rows_map != nullptr) ? d_rows_map[lb_ep] : lb_ep;
    const int32_t raw_ep =
        ((d_row_blk > 0) ? (rb_ep * d_row_blk + (lr_ep - lb_ep * d_row_blk)) : lr_ep) + ((lane & 3) << 2);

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

    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d_off_srow);
    const float            sr0       = q4_f16_to_f32(s_row_ptr[raw_ep + 0]);
    const float            sr1       = q4_f16_to_f32(s_row_ptr[raw_ep + 1]);
    const float            sr2       = q4_f16_to_f32(s_row_ptr[raw_ep + 2]);
    const float            sr3       = q4_f16_to_f32(s_row_ptr[raw_ep + 3]);

    const bool  is_plain  = (d_code < 0);
    const float centre_s8 = (is_plain ? 128.0f : ((float) dp->centre256 * (1.0f / 256.0f))) - 128.0f;
    const float unit      = is_plain ? 1.0f : dp->unit;
    float xs, xsum_f;
    if constexpr (ROT_K > 0) {
        const size_t xq_off = q4k_fitq_align16((size_t) (ROT_K >> 2) * sizeof(int32_t));
        xs                  = *reinterpret_cast<const float *>(lds + xq_off);
        xsum_f              = (float) (*reinterpret_cast<const int32_t *>(lds + xq_off + 4u));
    } else {
        xs     = a.x_scale[x_row0 + wid];
        xsum_f = (float) a.x_sum[x_row0 + wid];
    }
    const float us        = unit * xs;
    const float bias      = centre_s8 * xsum_f;

    uint32_t sign_mask = 0u;
    if (d_rot_out == 128 && dp->off_out_signs != UINT64_MAX) {
        const uint32_t * const out_signs = reinterpret_cast<const uint32_t *>(base + dp->off_out_signs);
        sign_mask                        = (out_signs[raw_ep >> 5] >> (raw_ep & 31)) & 0xFu;
    }
    float v0, v1, v2, v3;
    q4k_fitq_epi_128_warp32(it, lane, dv.x, dv.y, dv.z, dv.w, bias, us, sr0, sr1, sr2, sr3, d_rot_out == 128, sign_mask,
                            v0, v1, v2, v3);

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

Q4_HD size_t q4k_fitq_cu_moe_grp_lds(int32_t tc) {
    // s_dot[tc][128] int32 + 16B flag + 96B CTA-uniform x_off/x_rid/out_col metadata
    return q4k_fitq_align16((size_t) tc * 128u * sizeof(int32_t)) + 16u + 96u;
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 520

template <int TC, int CODE>
static __device__ __forceinline__ void q4k_fitq_cu_moe_grp_kloop(
    const q4_item & it, const uint8_t * base, uint64_t off_streams, int32_t raw_r0, int32_t rr, int32_t kh, int32_t K,
    int32_t n_kt, int32_t kt_b, int32_t kt_e, const int32_t * xq, const int32_t * s_xoff, int32_t tn,
    int32_t acc[TC]) {
    if constexpr (CODE < 0) {
        const uint8_t * row_p = base + off_streams + (uint64_t) (raw_r0 + rr) * (uint64_t) K;
        for (int32_t kt = kt_b + kh; kt < kt_e; kt += 2) {
            const uint4   qv = *reinterpret_cast<const uint4 *>(row_p + (uint64_t) kt * 16u);
            const int32_t w0 = (int32_t) (qv.x ^ 0x80808080u);
            const int32_t w1 = (int32_t) (qv.y ^ 0x80808080u);
            const int32_t w2 = (int32_t) (qv.z ^ 0x80808080u);
            const int32_t w3 = (int32_t) (qv.w ^ 0x80808080u);
            const int32_t * const xq_k = xq + (kt << 2);
            Q4_UNROLL for (int t = 0; t < TC; ++t) {
                if (t < tn) {
                    const int4 xv = *reinterpret_cast<const int4 *>(xq_k + s_xoff[t]);
                    acc[t]        = q4_dp4a(w0, xv.x, acc[t]);
                    acc[t]        = q4_dp4a(w1, xv.y, acc[t]);
                    acc[t]        = q4_dp4a(w2, xv.z, acc[t]);
                    acc[t]        = q4_dp4a(w3, xv.w, acc[t]);
                }
            }
        }
    } else {
        constexpr int32_t nw = (CODE == 0) ? 16 : (CODE == 1) ? 20 : (CODE == 2) ? 24 : (CODE == 3) ? 28
                             : (CODE == 4) ? 32 : (CODE == 5) ? 40 : 48;
        const int32_t     raw_rt    = raw_r0 >> 4;
        const uint8_t *   row_base  = base + off_streams + (uint64_t) raw_rt * (uint64_t) n_kt * (uint64_t) (nw * 4);
        const int32_t     kt_even_e = kt_b + (((kt_e - kt_b) + 1) & ~1);
        for (int32_t kt0 = kt_b; kt0 < kt_even_e; kt0 += 2) {
            const int32_t    kt = kt0 + kh;
            const bool       ok = (kt < kt_e);
            const uint32_t * tw =
                reinterpret_cast<const uint32_t *>(row_base + (uint64_t) (ok ? kt : kt0) * (uint64_t) (nw * 4));
            uint32_t q0, q1, q2, q3;
            q4k_fitq_cu_decode_row4<CODE>(it, tw, rr, kh, q0, q1, q2, q3);
            if (ok) {
                const int32_t w0 = (int32_t) (q0 ^ 0x80808080u);
                const int32_t w1 = (int32_t) (q1 ^ 0x80808080u);
                const int32_t w2 = (int32_t) (q2 ^ 0x80808080u);
                const int32_t w3 = (int32_t) (q3 ^ 0x80808080u);
                const int32_t * const xq_k = xq + (kt << 2);
                Q4_UNROLL for (int t = 0; t < TC; ++t) {
                    if (t < tn) {
                        const int4 xv = *reinterpret_cast<const int4 *>(xq_k + s_xoff[t]);
                        acc[t]        = q4_dp4a(w0, xv.x, acc[t]);
                        acc[t]        = q4_dp4a(w1, xv.y, acc[t]);
                        acc[t]        = q4_dp4a(w2, xv.z, acc[t]);
                        acc[t]        = q4_dp4a(w3, xv.w, acc[t]);
                    }
                }
            }
        }
    }
}

#endif  // CUDA >= 700

// Dedicated MoE device-grouped verify-window kernel: keeps CTA-uniform slot offsets in LDS so TC=2 compiles
// to <= 64 regs with 0 stack spills (4 CTAs/SM on cc 70+) without touching dense/ungrouped cu_slab128.
// Grid: (N/128, ks, t_count * k_il) with early exit when bz >= groups_cnt[0].
template <int NT, int TC>
Q4_DEV void q4k_fitq_cu_moe_grp_slab128(const q4_item & it, unsigned char * lds, const q4a_fitq_cu_dec & a) {
    static_assert(NT == 256, "q4k_fitq_cu_moe_grp_slab128: requires NT == 256");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 520
    const int32_t slab = it.bx();
    const int32_t ks_i = it.by();
    const int32_t z_i  = it.bz();
    const int32_t tid  = it.tid();
    const int32_t wid  = tid >> 5;
    const int32_t lane = tid & 31;
    const int32_t rr   = lane & 15;
    const int32_t kh   = lane >> 4;

    const int32_t N = a.w.n_out;
    const int32_t K = a.w.n_in;
    if (slab * 128 >= N || ks_i >= a.ks || a.groups == nullptr || a.groups_cnt == nullptr || z_i >= a.groups_cnt[0]) {
        return;
    }
    const int32_t ge = a.groups[z_i].expert;
    const int32_t gc = a.groups[z_i].count;
    if (ge < 0 || gc <= 0 || a.w.experts == nullptr) {
        return;
    }
    const uint8_t * const            base = a.w.experts[ge];
    const q4_fitq_slice_desc * const dp   = a.w.fitq + ge;
    if (base == nullptr || dp == nullptr) {
        return;
    }
    const int32_t tn = gc < TC ? gc : TC;

    int32_t * const  s_dot  = reinterpret_cast<int32_t *>(lds);
    const size_t     m_off  = q4k_fitq_align16((size_t) TC * 128u * sizeof(int32_t));
    uint32_t * const s_last = reinterpret_cast<uint32_t *>(lds + m_off);
    int32_t * const  s_xoff = reinterpret_cast<int32_t *>(lds + m_off + 16u);
    int32_t * const  s_xrid = reinterpret_cast<int32_t *>(lds + m_off + 16u + 32u);
    int32_t * const  s_ocol = reinterpret_cast<int32_t *>(lds + m_off + 16u + 64u);
    if (tid < tn) {
        const int32_t sl = a.groups[z_i].slots[tid];
        const int32_t xr = (a.shared_x != 0) ? (sl / a.k_il) : sl;
        s_xrid[tid]      = xr;
        s_ocol[tid]      = sl;
        s_xoff[tid]      = xr * (K >> 2);
    }
    q4_sync(it);

    const int32_t         log_m0     = slab * 128;
    const int32_t         d_code     = dp->code;
    const int32_t         d_rot_out  = dp->rot_out;
    const int32_t         d_row_blk  = dp->row_block;
    const int32_t * const d_rows_map = dp->rows_map;
    const uint64_t        d_off_str  = dp->off_streams;
    const uint64_t        d_off_srow = dp->off_s_row;

    const int32_t lr_st  = log_m0 + wid * 16;
    const int32_t lb_st  = (d_row_blk > 0) ? (lr_st / d_row_blk) : 0;
    const int32_t rb_st  = (d_rows_map != nullptr) ? d_rows_map[lb_st] : lb_st;
    const int32_t raw_r0 = (d_row_blk > 0) ? (rb_st * d_row_blk + (lr_st - lb_st * d_row_blk)) : lr_st;

    const int32_t n_kt = K >> 4;
    const int32_t kt_b = (ks_i * n_kt) / a.ks;
    const int32_t kt_e = ((ks_i + 1) * n_kt) / a.ks;

    int32_t acc[TC];
    Q4_UNROLL for (int t = 0; t < TC; ++t) {
        acc[t] = 0;
    }

    switch (d_code) {
        case -1: q4k_fitq_cu_moe_grp_kloop<TC, -1>(it, base, d_off_str, raw_r0, rr, kh, K, n_kt, kt_b, kt_e, a.xq, s_xoff, tn, acc); break;
        case 0:  q4k_fitq_cu_moe_grp_kloop<TC, 0>(it, base, d_off_str, raw_r0, rr, kh, K, n_kt, kt_b, kt_e, a.xq, s_xoff, tn, acc); break;
        case 1:  q4k_fitq_cu_moe_grp_kloop<TC, 1>(it, base, d_off_str, raw_r0, rr, kh, K, n_kt, kt_b, kt_e, a.xq, s_xoff, tn, acc); break;
        case 2:  q4k_fitq_cu_moe_grp_kloop<TC, 2>(it, base, d_off_str, raw_r0, rr, kh, K, n_kt, kt_b, kt_e, a.xq, s_xoff, tn, acc); break;
        case 3:  q4k_fitq_cu_moe_grp_kloop<TC, 3>(it, base, d_off_str, raw_r0, rr, kh, K, n_kt, kt_b, kt_e, a.xq, s_xoff, tn, acc); break;
        case 4:  q4k_fitq_cu_moe_grp_kloop<TC, 4>(it, base, d_off_str, raw_r0, rr, kh, K, n_kt, kt_b, kt_e, a.xq, s_xoff, tn, acc); break;
        case 5:  q4k_fitq_cu_moe_grp_kloop<TC, 5>(it, base, d_off_str, raw_r0, rr, kh, K, n_kt, kt_b, kt_e, a.xq, s_xoff, tn, acc); break;
        default: q4k_fitq_cu_moe_grp_kloop<TC, 6>(it, base, d_off_str, raw_r0, rr, kh, K, n_kt, kt_b, kt_e, a.xq, s_xoff, tn, acc); break;
    }

    Q4_UNROLL for (int t = 0; t < TC; ++t) {
        acc[t] += q4_shfl_xor(it, acc[t], 16);
    }

    const int32_t n_slabs   = N >> 7;
    const int32_t slab_slot = z_i * n_slabs + slab;
    int32_t *     src_dots  = s_dot;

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

    if (wid >= tn) {
        return;
    }
    const int32_t r_base = lane << 2;
    const int32_t st_ep  = lane >> 2;
    const int32_t lr_ep  = log_m0 + st_ep * 16;
    const int32_t lb_ep  = (d_row_blk > 0) ? (lr_ep / d_row_blk) : 0;
    const int32_t rb_ep  = (d_rows_map != nullptr) ? d_rows_map[lb_ep] : lb_ep;
    const int32_t raw_ep =
        ((d_row_blk > 0) ? (rb_ep * d_row_blk + (lr_ep - lb_ep * d_row_blk)) : lr_ep) + ((lane & 3) << 2);

    int4 dv;
    if (a.ks == 1) {
        dv = *reinterpret_cast<const int4 *>(src_dots + wid * 128 + r_base);
    } else {
        int32_t * const gp = src_dots + wid * 128 + r_base;
        dv.x               = atomicExch(gp + 0, 0);
        dv.y               = atomicExch(gp + 1, 0);
        dv.z               = atomicExch(gp + 2, 0);
        dv.w               = atomicExch(gp + 3, 0);
    }

    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d_off_srow);
    const float            sr0       = q4_f16_to_f32(s_row_ptr[raw_ep + 0]);
    const float            sr1       = q4_f16_to_f32(s_row_ptr[raw_ep + 1]);
    const float            sr2       = q4_f16_to_f32(s_row_ptr[raw_ep + 2]);
    const float            sr3       = q4_f16_to_f32(s_row_ptr[raw_ep + 3]);

    const bool    is_plain  = (d_code < 0);
    const float   centre_s8 = (is_plain ? 128.0f : ((float) dp->centre256 * (1.0f / 256.0f))) - 128.0f;
    const float   unit      = is_plain ? 1.0f : dp->unit;
    const int32_t my_xrid   = s_xrid[wid];
    const int32_t my_oc     = s_ocol[wid];
    const float   us        = unit * a.x_scale[my_xrid];
    const float   bias      = centre_s8 * (float) a.x_sum[my_xrid];

    uint32_t sign_mask = 0u;
    if (d_rot_out == 128 && dp->off_out_signs != UINT64_MAX) {
        const uint32_t * const out_signs = reinterpret_cast<const uint32_t *>(base + dp->off_out_signs);
        sign_mask                        = (out_signs[raw_ep >> 5] >> (raw_ep & 31)) & 0xFu;
    }
    float v0, v1, v2, v3;
    q4k_fitq_epi_128_warp32(it, lane, dv.x, dv.y, dv.z, dv.w, bias, us, sr0, sr1, sr2, sr3, d_rot_out == 128, sign_mask,
                            v0, v1, v2, v3);

    float * dst = a.y_moe + (int64_t) my_oc * a.ldy_moe + log_m0 + r_base;
    dst[0]      = v0;
    dst[1]      = v1;
    dst[2]      = v2;
    dst[3]      = v3;
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// ============================================================================================================
// In-place 4-bit bit-plane plain8 output head (rot_out == 1) + 2-stage Cauchy-Schwarz greedy argmax (CUDA cc >= 61).
// Weight stream bytes are split in place on upload into [hi_plane (N*K/2) | lo_plane (N*K/2)], zero extra VRAM.
// ============================================================================================================

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)

constexpr int32_t q4_cu_bp4_max_t = 16;

struct q4_cu_bp4_ctrl {
    int32_t  out_argmax[q4_cu_bp4_max_t];  // offset 0: final argmax token id per output row (-1: non-finite)
    float    x_norm2[q4_cu_bp4_max_t];
    float    thresh[q4_cu_bp4_max_t];
    uint32_t non_finite[q4_cu_bp4_max_t];
    uint64_t best_seed[q4_cu_bp4_max_t];
    uint64_t best_exact[q4_cu_bp4_max_t];
};

static_assert(sizeof(q4_cu_bp4_ctrl) <= 512, "q4_cu_bp4_ctrl must fit in 512 bytes");
static_assert(offsetof(q4_cu_bp4_ctrl, out_argmax) == 0, "q4_cu_bp4_ctrl::out_argmax must be at offset 0");

struct q4a_fitq_cu_bp4 {
    q4a_mm           mm{};
    const int32_t *  xq         = nullptr;
    const float *    x_scale    = nullptr;
    const int32_t *  x_sum      = nullptr;
    int32_t *        dot_hi_buf = nullptr;  // aliases mm.y (f.logits) in argmax mode
    q4_cu_bp4_ctrl * ctrl       = nullptr;
    int32_t          t_off      = 0;
    int32_t          t_count    = 0;
    int32_t          full_n_out = 0;        // full matrix N (used for lo_plane offset even when mm.w.n_out < N)
    float            max_lo_n2  = 0.0f;     // max_r ||lo_r - 7.5||_2 + 0.5
};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610

static __device__ __forceinline__ int32_t q4k_cu_bp4_dp32(uint4 pv, int4 x0, int4 x1, int32_t acc) {
    acc = q4_dp4a((int32_t) (pv.x & 0x0f0f0f0fu), x0.x, acc);
    acc = q4_dp4a((int32_t) ((pv.x >> 4) & 0x0f0f0f0fu), x0.y, acc);
    acc = q4_dp4a((int32_t) (pv.y & 0x0f0f0f0fu), x0.z, acc);
    acc = q4_dp4a((int32_t) ((pv.y >> 4) & 0x0f0f0f0fu), x0.w, acc);
    acc = q4_dp4a((int32_t) (pv.z & 0x0f0f0f0fu), x1.x, acc);
    acc = q4_dp4a((int32_t) ((pv.z >> 4) & 0x0f0f0f0fu), x1.y, acc);
    acc = q4_dp4a((int32_t) (pv.w & 0x0f0f0f0fu), x1.z, acc);
    acc = q4_dp4a((int32_t) ((pv.w >> 4) & 0x0f0f0f0fu), x1.w, acc);
    return acc;
}

static __device__ __forceinline__ uint64_t q4k_cu_bp4_pack(float v, int32_t r) {
    if (v == 0.0f) {
        v = 0.0f;  // canonicalize -0.0f to +0.0f so ties follow lowest row id
    }
    const uint32_t u   = __float_as_uint(v);
    const uint32_t ord = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((uint64_t) ord << 32) | (uint64_t) (0xFFFFFFFFu - (uint32_t) r);
}

static __device__ __forceinline__ int32_t q4k_cu_bp4_warp_sum(const q4_item & it, int32_t v) {
    v += q4_shfl_xor(it, v, 16);
    v += q4_shfl_xor(it, v, 8);
    v += q4_shfl_xor(it, v, 4);
    v += q4_shfl_xor(it, v, 2);
    v += q4_shfl_xor(it, v, 1);
    return v;
}

#endif  // __CUDA_ARCH__ >= 610

// Path A: Exact full logits from [hi_plane | lo_plane].
template <int NT, int TC>
Q4_DEV void q4k_fitq_cu_bp4_full(const q4_item & it, const q4a_fitq_cu_bp4 & a) {
    static_assert(NT == 256, "q4k_fitq_cu_bp4_full: NT must be 256");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    const int32_t N        = a.mm.w.n_out;
    const int32_t K        = a.mm.w.n_in;
    const int32_t tid      = it.tid();
    const int32_t local_t0 = it.by() * TC;
    const int32_t log_r    = it.bx() * 32 + (tid >> 3);
    const int32_t kl       = tid & 7;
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
    for (int32_t u4 = kl; u4 < u4_n; u4 += 8) {
        const uint4   hv = *reinterpret_cast<const uint4 *>(hi_row + (uint64_t) u4 * 16ull);
        const uint4   lv = *reinterpret_cast<const uint4 *>(lo_row + (uint64_t) u4 * 16ull);
        const int32_t k4 = u4 << 3;
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            if (ti < tc_n) {
                const int4 x0 = *reinterpret_cast<const int4 *>(xq_base + (int64_t) ti * k4_n + k4);
                const int4 x1 = *reinterpret_cast<const int4 *>(xq_base + (int64_t) ti * k4_n + k4 + 4);
                acc_hi[ti]    = q4k_cu_bp4_dp32(hv, x0, x1, acc_hi[ti]);
                acc_lo[ti]    = q4k_cu_bp4_dp32(lv, x0, x1, acc_lo[ti]);
            }
        }
    }
    if ((K & 16) != 0 && kl == 0) {
        const uint2   hv = *reinterpret_cast<const uint2 *>(hi_row + (uint64_t) u4_n * 16ull);
        const uint2   lv = *reinterpret_cast<const uint2 *>(lo_row + (uint64_t) u4_n * 16ull);
        const int32_t k4 = u4_n << 3;
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            if (ti < tc_n) {
                const int4 x0 = *reinterpret_cast<const int4 *>(xq_base + (int64_t) ti * k4_n + k4);
                int32_t    sh = acc_hi[ti];
                int32_t    sl = acc_lo[ti];
                sh            = q4_dp4a((int32_t) (hv.x & 0x0f0f0f0fu), x0.x, sh);
                sh            = q4_dp4a((int32_t) ((hv.x >> 4) & 0x0f0f0f0fu), x0.y, sh);
                sh            = q4_dp4a((int32_t) (hv.y & 0x0f0f0f0fu), x0.z, sh);
                sh            = q4_dp4a((int32_t) ((hv.y >> 4) & 0x0f0f0f0fu), x0.w, sh);
                sl            = q4_dp4a((int32_t) (lv.x & 0x0f0f0f0fu), x0.x, sl);
                sl            = q4_dp4a((int32_t) ((lv.x >> 4) & 0x0f0f0f0fu), x0.y, sl);
                sl            = q4_dp4a((int32_t) (lv.y & 0x0f0f0f0fu), x0.z, sl);
                sl            = q4_dp4a((int32_t) ((lv.y >> 4) & 0x0f0f0f0fu), x0.w, sl);
                acc_hi[ti]    = sh;
                acc_lo[ti]    = sl;
            }
        }
    }
    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const float            sr        = q4_f16_to_f32(s_row_ptr[log_r]);
    Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
        if (ti < tc_n) {
            int32_t sh = acc_hi[ti];
            int32_t sl = acc_lo[ti];
            sh += q4_shfl_xor(it, sh, 4);
            sh += q4_shfl_xor(it, sh, 2);
            sh += q4_shfl_xor(it, sh, 1);
            sl += q4_shfl_xor(it, sl, 4);
            sl += q4_shfl_xor(it, sl, 2);
            sl += q4_shfl_xor(it, sl, 1);
            if (kl == 0) {
                const int32_t rid = local_t0 + ti;
                const int32_t sum = 16 * sh + sl - 128 * a.x_sum[rid];
                const float   val = (float) sum * (a.x_scale[rid] * sr);
                q4k_fitq_store_epi(a.mm, log_r, a.t_off + rid, val);
            }
        }
    }
#else
    (void) it;
    (void) a;
#endif
}

// Path A-hi4: Compact 4-bit hi_plane-only draft logits for built-in MTP drafting (halves head bandwidth).
template <int NT, int TC>
Q4_DEV void q4k_fitq_cu_bp4_hi4(const q4_item & it, const q4a_fitq_cu_bp4 & a) {
    static_assert(NT == 256, "q4k_fitq_cu_bp4_hi4: NT must be 256");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    const int32_t N        = a.mm.w.n_out;
    const int32_t K        = a.mm.w.n_in;
    const int32_t tid      = it.tid();
    const int32_t local_t0 = it.by() * TC;
    const int32_t log_r    = it.bx() * 32 + (tid >> 3);
    const int32_t kl       = tid & 7;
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
    const int32_t * const    xq_base  = a.xq + (int64_t) local_t0 * k4_n;

    int32_t acc_hi[TC];
    Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
        acc_hi[ti] = 0;
    }
    for (int32_t u4 = kl; u4 < u4_n; u4 += 8) {
        const uint4   hv = *reinterpret_cast<const uint4 *>(hi_row + (uint64_t) u4 * 16ull);
        const int32_t k4 = u4 << 3;
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            if (ti < tc_n) {
                const int4 x0 = *reinterpret_cast<const int4 *>(xq_base + (int64_t) ti * k4_n + k4);
                const int4 x1 = *reinterpret_cast<const int4 *>(xq_base + (int64_t) ti * k4_n + k4 + 4);
                acc_hi[ti]    = q4k_cu_bp4_dp32(hv, x0, x1, acc_hi[ti]);
            }
        }
    }
    if ((K & 16) != 0 && kl == 0) {
        const uint2   hv = *reinterpret_cast<const uint2 *>(hi_row + (uint64_t) u4_n * 16ull);
        const int32_t k4 = u4_n << 3;
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            if (ti < tc_n) {
                const int4 x0 = *reinterpret_cast<const int4 *>(xq_base + (int64_t) ti * k4_n + k4);
                int32_t    sh = acc_hi[ti];
                sh            = q4_dp4a((int32_t) (hv.x & 0x0f0f0f0fu), x0.x, sh);
                sh            = q4_dp4a((int32_t) ((hv.x >> 4) & 0x0f0f0f0fu), x0.y, sh);
                sh            = q4_dp4a((int32_t) (hv.y & 0x0f0f0f0fu), x0.z, sh);
                sh            = q4_dp4a((int32_t) ((hv.y >> 4) & 0x0f0f0f0fu), x0.w, sh);
                acc_hi[ti]    = sh;
            }
        }
    }
    const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
    const float            sr        = q4_f16_to_f32(s_row_ptr[log_r]);
    Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
        if (ti < tc_n) {
            int32_t sh = acc_hi[ti];
            sh += q4_shfl_xor(it, sh, 4);
            sh += q4_shfl_xor(it, sh, 2);
            sh += q4_shfl_xor(it, sh, 1);
            if (kl == 0) {
                const int32_t rid = local_t0 + ti;
                const float   val = (16.0f * (float) sh - 120.5f * (float) a.x_sum[rid]) * (a.x_scale[rid] * sr);
                q4k_fitq_store_epi(a.mm, log_r, a.t_off + rid, val);
            }
        }
    }
#else
    (void) it;
    (void) a;
#endif
}

// Path B, Kernel 0: Compute ||xq[t]||_2 and initialize q4_cu_bp4_ctrl per output token.
Q4_DEV void q4k_fitq_cu_bp4_prep(const q4_item & it, unsigned char * lds, const q4a_fitq_cu_bp4 & a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    const int32_t rid = it.bx();
    const int32_t tid = it.tid();
    if (rid >= a.t_count) {
        return;
    }
    const int32_t         k4_n   = a.mm.w.n_in >> 2;
    const int32_t * const xq_row = a.xq + (int64_t) rid * k4_n;
    int32_t               sq     = 0;
    for (int32_t k4 = tid; k4 < k4_n; k4 += 256) {
        const int32_t v = xq_row[k4];
        sq              = q4_dp4a(v, v, sq);
    }
    sq = q4k_cu_bp4_warp_sum(it, sq);
    int32_t * const s_sq = reinterpret_cast<int32_t *>(lds);
    if ((tid & 31) == 0) {
        s_sq[tid >> 5] = sq;
    }
    q4_sync(it);
    if (tid == 0) {
        int32_t tot = 0;
        Q4_UNROLL for (int32_t w = 0; w < 8; ++w) {
            tot += s_sq[w];
        }
        a.ctrl->x_norm2[rid]    = sqrtf((float) tot);
        a.ctrl->thresh[rid]     = -3.402823466e+38f;
        a.ctrl->best_seed[rid]  = 0ull;
        a.ctrl->best_exact[rid] = 0ull;
        a.ctrl->non_finite[rid] = isfinite(a.x_scale[rid]) ? 0u : 1u;
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
static __device__ __forceinline__ void q4k_cu_bp4_atomic_max_u64(uint64_t * addr, uint64_t val) {
    asm volatile("red.global.max.u64 [%0], %1;" :: "l"(addr), "l"(val));
}
#endif

// Path B, Kernel 1: Read ONLY hi_plane (half DRAM), store dot_hi, track best midpoint seed row.
template <int NT, int TC>
Q4_DEV void q4k_fitq_cu_bp4_stage1(const q4_item & it, unsigned char * lds, const q4a_fitq_cu_bp4 & a) {
    static_assert(NT == 256, "q4k_fitq_cu_bp4_stage1: NT must be 256");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    const int32_t N        = a.mm.w.n_out;
    const int32_t K        = a.mm.w.n_in;
    const int32_t tid      = it.tid();
    const int32_t local_t0 = it.by() * TC;
    const int32_t row_in_b = tid >> 3;
    const int32_t log_r    = it.bx() * 32 + row_in_b;
    const int32_t kl       = tid & 7;
    if (local_t0 >= a.t_count || a.mm.w.data == nullptr) {
        return;
    }
    const int32_t    tc_n   = (a.t_count - local_t0) < TC ? (a.t_count - local_t0) : TC;
    uint64_t * const s_best = reinterpret_cast<uint64_t *>(lds);
    if (kl == 0) {
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            s_best[ti * 32 + row_in_b] = 0ull;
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
            int32_t u4 = kl;
            for (; u4 + 8 < u4_n; u4 += 16) {
                const uint4   h0  = *reinterpret_cast<const uint4 *>(hi_row + (uint64_t) u4 * 16ull);
                const uint4   h1  = *reinterpret_cast<const uint4 *>(hi_row + (uint64_t) (u4 + 8) * 16ull);
                const int32_t k4a = u4 << 3;
                const int32_t k4b = (u4 + 8) << 3;
                const int4    xa0 = *reinterpret_cast<const int4 *>(xq_base + k4a);
                const int4    xa1 = *reinterpret_cast<const int4 *>(xq_base + k4a + 4);
                const int4    xb0 = *reinterpret_cast<const int4 *>(xq_base + k4b);
                const int4    xb1 = *reinterpret_cast<const int4 *>(xq_base + k4b + 4);
                s                 = q4k_cu_bp4_dp32(h0, xa0, xa1, s);
                s                 = q4k_cu_bp4_dp32(h1, xb0, xb1, s);
            }
            for (; u4 < u4_n; u4 += 8) {
                const uint4   h0  = *reinterpret_cast<const uint4 *>(hi_row + (uint64_t) u4 * 16ull);
                const int32_t k4a = u4 << 3;
                const int4    xa0 = *reinterpret_cast<const int4 *>(xq_base + k4a);
                const int4    xa1 = *reinterpret_cast<const int4 *>(xq_base + k4a + 4);
                s                 = q4k_cu_bp4_dp32(h0, xa0, xa1, s);
            }
            acc[0] = s;
        } else {
            for (int32_t u4 = kl; u4 < u4_n; u4 += 8) {
                const uint4   hv = *reinterpret_cast<const uint4 *>(hi_row + (uint64_t) u4 * 16ull);
                const int32_t k4 = u4 << 3;
                Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                    if (ti < tc_n) {
                        const int4 x0 = *reinterpret_cast<const int4 *>(xq_base + (int64_t) ti * k4_n + k4);
                        const int4 x1 = *reinterpret_cast<const int4 *>(xq_base + (int64_t) ti * k4_n + k4 + 4);
                        acc[ti]       = q4k_cu_bp4_dp32(hv, x0, x1, acc[ti]);
                    }
                }
            }
        }
        if ((K & 16) != 0 && kl == 0) {
            const uint2   hv = *reinterpret_cast<const uint2 *>(hi_row + (uint64_t) u4_n * 16ull);
            const int32_t k4 = u4_n << 3;
            Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
                if (ti < tc_n) {
                    const int4 x0 = *reinterpret_cast<const int4 *>(xq_base + (int64_t) ti * k4_n + k4);
                    int32_t    sh = acc[ti];
                    sh            = q4_dp4a((int32_t) (hv.x & 0x0f0f0f0fu), x0.x, sh);
                    sh            = q4_dp4a((int32_t) ((hv.x >> 4) & 0x0f0f0f0fu), x0.y, sh);
                    sh            = q4_dp4a((int32_t) (hv.y & 0x0f0f0f0fu), x0.z, sh);
                    sh            = q4_dp4a((int32_t) ((hv.y >> 4) & 0x0f0f0f0fu), x0.w, sh);
                    acc[ti]       = sh;
                }
            }
        }
        const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
        const float            sr        = q4_f16_to_f32(s_row_ptr[log_r]);
        Q4_UNROLL for (int ti = 0; ti < TC; ++ti) {
            if (ti < tc_n) {
                int32_t sh = acc[ti];
                sh += q4_shfl_xor(it, sh, 4);
                sh += q4_shfl_xor(it, sh, 2);
                sh += q4_shfl_xor(it, sh, 1);
                if (kl == 0) {
                    const int32_t rid                                          = local_t0 + ti;
                    a.dot_hi_buf[(int64_t) (a.t_off + rid) * a.mm.ldy + log_r] = sh;
                    const float mid = (16.0f * (float) sh - 120.5f * (float) a.x_sum[rid]) * (a.x_scale[rid] * sr);
                    if (!isfinite(mid)) {
                        atomicOr(&a.ctrl->non_finite[rid], 1u);
                    } else {
                        s_best[ti * 32 + row_in_b] = q4k_cu_bp4_pack(mid, log_r);
                    }
                }
            }
        }
    }
    q4_sync(it);
    if (tid < tc_n) {
        uint64_t wg_best = 0ull;
        for (int i = 0; i < 32; ++i) {
            const uint64_t v = s_best[tid * 32 + i];
            if (v > wg_best) {
                wg_best = v;
            }
        }
        const int32_t rid = local_t0 + tid;
        q4k_cu_bp4_atomic_max_u64(&a.ctrl->best_seed[rid], wg_best);
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// Path B, Kernel 2: Exact lo_plane evaluation of the best midpoint seed row to establish a tight threshold.
Q4_DEV void q4k_fitq_cu_bp4_seed(const q4_item & it, unsigned char * lds, const q4a_fitq_cu_bp4 & a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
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
        const uint4 pv = *reinterpret_cast<const uint4 *>(lo_row + (uint64_t) u4 * 16ull);
        const int4  x0 = *reinterpret_cast<const int4 *>(xq_row + (u4 << 3));
        const int4  x1 = *reinterpret_cast<const int4 *>(xq_row + (u4 << 3) + 4);
        dlo            = q4k_cu_bp4_dp32(pv, x0, x1, dlo);
    }
    if ((K & 16) != 0 && tid == 0) {
        const uint2 pv = *reinterpret_cast<const uint2 *>(lo_row + (uint64_t) u4_n * 16ull);
        const int4  x0 = *reinterpret_cast<const int4 *>(xq_row + (u4_n << 3));
        dlo            = q4_dp4a((int32_t) (pv.x & 0x0f0f0f0fu), x0.x, dlo);
        dlo            = q4_dp4a((int32_t) ((pv.x >> 4) & 0x0f0f0f0fu), x0.y, dlo);
        dlo            = q4_dp4a((int32_t) (pv.y & 0x0f0f0f0fu), x0.z, dlo);
        dlo            = q4_dp4a((int32_t) ((pv.y >> 4) & 0x0f0f0f0fu), x0.w, dlo);
    }
    dlo = q4k_cu_bp4_warp_sum(it, dlo);
    int32_t * const s_dlo = reinterpret_cast<int32_t *>(lds);
    if ((tid & 31) == 0) {
        s_dlo[tid >> 5] = dlo;
    }
    q4_sync(it);
    if (tid == 0) {
        const int32_t          tot       = s_dlo[0] + s_dlo[1];
        const uint16_t * const s_row_ptr = reinterpret_cast<const uint16_t *>(base + d.off_s_row);
        const float            sr        = q4_f16_to_f32(s_row_ptr[r_seed]);
        const int32_t          dh        = a.dot_hi_buf[(int64_t) (a.t_off + rid) * a.mm.ldy + r_seed];
        const int32_t          exact_sum = 16 * dh + tot - 128 * a.x_sum[rid];
        const float            val       = (float) exact_sum * (a.x_scale[rid] * sr);
        if (!isfinite(val)) {
            atomicOr(&a.ctrl->non_finite[rid], 1u);
            a.ctrl->thresh[rid]     = -3.402823466e+38f;
            a.ctrl->best_exact[rid] = 0ull;
        } else {
            a.ctrl->thresh[rid]     = val;
            a.ctrl->best_exact[rid] = q4k_cu_bp4_pack(val, r_seed);
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// Path B, Kernel 3: Grid-strided Cauchy-Schwarz filter + warp-cooperative exact lo_plane evaluation on survivors.
Q4_DEV void q4k_fitq_cu_bp4_stage2(const q4_item & it, const q4a_fitq_cu_bp4 & a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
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
    const int32_t            lane      = tid & 31;
    const float              xs        = a.x_scale[rid];
    const int32_t            xsum_i    = a.x_sum[rid];
    const float              xsum_f    = (float) xsum_i;
    const float              rad_k     = a.max_lo_n2 * a.ctrl->x_norm2[rid];
    float                    thresh    = a.ctrl->thresh[rid];
    uint64_t                 best_loc  = 0ull;

    const int32_t stride = it.nbx() * 256;
    for (int32_t r0 = it.bx() * 256; r0 < N; r0 += stride) {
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
            const float rad = rad_k * fabsf(sc);
            const float ub  = mid + rad + 1e-3f * fabsf(mid) + 1e-3f * rad + 1e-4f;
            if (!isfinite(mid) || !isfinite(ub)) {
                atomicOr(&a.ctrl->non_finite[rid], 1u);
            } else {
                hit = (ub >= thresh);
            }
        }
        uint32_t mask = (uint32_t) q4_ballot(it, hit);
        while (mask != 0u) {
            const int             src    = __ffs((int) mask) - 1;
            mask &= (mask - 1u);
            const int32_t         r_s    = q4_shfl(it, r, src);
            const int32_t         dh_s   = q4_shfl(it, dh, src);
            const float           sc_s   = q4_shfl(it, sc, src);
            const uint8_t * const lo_row = lo_base + (uint64_t) r_s * row_half;
            int32_t               dlo    = 0;
            for (int32_t u4 = lane; u4 < u4_n; u4 += 32) {
                const uint4 pv = *reinterpret_cast<const uint4 *>(lo_row + (uint64_t) u4 * 16ull);
                const int4  x0 = *reinterpret_cast<const int4 *>(xq_row + (u4 << 3));
                const int4  x1 = *reinterpret_cast<const int4 *>(xq_row + (u4 << 3) + 4);
                dlo            = q4k_cu_bp4_dp32(pv, x0, x1, dlo);
            }
            if ((K & 16) != 0 && lane == 0) {
                const uint2 pv = *reinterpret_cast<const uint2 *>(lo_row + (uint64_t) u4_n * 16ull);
                const int4  x0 = *reinterpret_cast<const int4 *>(xq_row + (u4_n << 3));
                dlo            = q4_dp4a((int32_t) (pv.x & 0x0f0f0f0fu), x0.x, dlo);
                dlo            = q4_dp4a((int32_t) ((pv.x >> 4) & 0x0f0f0f0fu), x0.y, dlo);
                dlo            = q4_dp4a((int32_t) (pv.y & 0x0f0f0f0fu), x0.z, dlo);
                dlo            = q4_dp4a((int32_t) ((pv.y >> 4) & 0x0f0f0f0fu), x0.w, dlo);
            }
            dlo = q4k_cu_bp4_warp_sum(it, dlo);
            if (lane == 0) {
                const int32_t exact_sum = 16 * dh_s + dlo - 128 * xsum_i;
                const float   val       = (float) exact_sum * sc_s;
                if (!isfinite(val)) {
                    atomicOr(&a.ctrl->non_finite[rid], 1u);
                } else {
                    const uint64_t pk = q4k_cu_bp4_pack(val, r_s);
                    if (pk > best_loc) {
                        best_loc = pk;
                    }
                    if (val > thresh) {
                        thresh = val;
                    }
                }
            }
            thresh = q4_shfl(it, thresh, 0);
        }
    }
    if (lane == 0 && best_loc != 0ull) {
        q4k_cu_bp4_atomic_max_u64(&a.ctrl->best_exact[rid], best_loc);
    }
#else
    (void) it;
    (void) a;
#endif
}

// Path B, Kernel 4: Unpack final argmax token IDs into ctrl->out_argmax[0..t_count-1].
Q4_DEV void q4k_fitq_cu_bp4_fin(const q4_item & it, const q4a_fitq_cu_bp4 & a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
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
#else
    (void) it;
    (void) a;
#endif
}

#endif  // Q4_GPU_CUDA && !Q4_GPU_EMU
