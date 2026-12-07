// Project Maya - qwen4moe
//
// gpu/q4k_gemvx.h - the exact fast GEMV, T = 1 to 8 columns (repeatable off; docs/qwen4moe/GPU_DESIGN.md 4.2):
// y[t][r] = epilogue(row r of w . x[t]) with the canonical decoders and FP32 activations, at the bandwidth of the fast
// family (gpu/q4k_gemvf.h) instead of the canonical GEMV's one 16-lane group per row.
//
// Why it exists. The fast family multiplies integer codes of the weights against integer codes of x. For a projection
// whose output does not feed a recurrence that is enough (that family's bar, 4.2). The Gated DeltaNet's projections
// are the case where it is not: every step's q, k, v enter the delta rule's state, so the 2^-8..2^-16 rounding of x
// accumulates over the sequence, and the end-to-end check refuses the class on the integer body (docs/qwen4moe/
// results.md section 3). This body keeps the fast family's work split, its staging of a tile into group-local memory
// and its vector loads, and replaces only the arithmetic: the weight's 32-value unit is decoded by q4d<TYPE>
// (gpu/q4k_decode.h), the canonical decoder, into FP32, and multiplied against the FP32 activations of x with one
// q4_fma per value. The weights are therefore read exactly as the canonical path reads them (no code, no per-32
// scale of the fast family's own) and x is never quantised: the only difference from q4k_gemv is the order in which
// partial sums are added (four accumulators per column per unit, 16-lane and then G-group reduction), which moves the
// result by the rounding of an FP32 sum, not by the rounding of an 8- or 16-bit code.
//
// Work split, plan, staging, chunking, columns, epilogues, the cols gather / scatter and the F8 scale: those of
// q4k_gemvf (q4a_gemvf, q4f_plan_of, q4f_fetch / q4f_put, q4k_mm_store, q4k_mm_col), reused rather than copied.
// Per unit of 32 values a lane decodes the unit once and runs it against every column: TC * 32 q4_fma.
//
// Deterministic: no atomics, every order fixed by the plan; the same bits run to run and from one backend to the
// other at the same plan. Bar against q4k_gemv (the canonical path), tests/qwen4moe/gpu/test_gemvx.cpp:
//   |y - y_c| <= 2^-24 * (n_in / 4 + 64) * sum_i |w_i x_i| + 1e-6 * |y_c|
// (the FP32 sum's own rounding: the four chains per unit and the 16-lane / G-group tree, plus the slack every
// reordered FP32 reduction needs; the decoded values are the canonical ones, so no term of the fast family's bar
// appears here).
//
// The formats are those of ggml (llama.cpp ggml-quants.c, MIT) as the canonical decoders q4d<TYPE> read them; the
// architecture this serves is described by llama.cpp PR #33626 (MIT). The code here is written for this engine.

#pragma once

#include "q4k_gemvf.h"

#include <cstdint>

// The types this body is built for (the ones this engine's decode path asks it for at T <= 8: UD-IQ1_S's own quant,
// the Q8_0 / Q4_K / Q6_K paths, and the float weights a small file or a test carries). Any other type takes the
// canonical GEMV; the list keeps the kernel's instantiations to the ones the schedule can reach (four TCs each).
#define Q4_XTYPES(X)                                                                                                  \
    X(IQ1_S) X(IQ2_XXS) X(Q4_0) X(Q8_0) X(Q4_K) X(Q5_K) X(Q6_K) X(IQ4_XS) X(F32) X(F16) X(BF16)

// The types this body reads: those with a canonical device decoder. n_in must be a multiple of 32 so that a unit never
// crosses a block.
inline bool q4x_has(uint32_t type) {
    switch (type) {
#define Q4_CASE(T) \
    case q4::T_##T: return true;
        Q4_XTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            return false;
    }
}

// ----------------------------------------------------------------------------------------------------------------
// the kernel body

template <int NT, uint32_t TYPE, int TC>
Q4_DEV void q4k_gemvx(const q4_item & it, unsigned char * lds, const q4a_gemvf & g) {
    static_assert(NT == 256, "q4k_gemvx: NT is 256 (16 groups of 16)");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_gemvx: TC is 1, 2, 4 or 8");
    using D                 = q4d<TYPE>;
    constexpr bool  FLOATS  = D::QK == 1;
    const q4a_mm &  a       = g.mm;
    const uint8_t * base    = q4d_expert(a.w, 0);
    const int       G       = g.G;
    const int       R       = 16 / G;
    const int       nck     = g.nck;
    const int       n_out   = a.w.n_out;
    const int       nitems  = (n_out + R - 1) / R * nck;  // (tile, chunk) pairs, tile-major
    const int       item0   = it.bx() * g.tpw * nck;
    const int       item1   = item0 + g.tpw * nck < nitems ? item0 + g.tpw * nck : nitems;
    if (base == nullptr || item0 >= item1) {
        return;  // the same for the whole work-group
    }
    const int      g16 = q4_group16(it);
    const int      rho = g16 / G;
    const int      gi  = g16 - rho * G;
    const int      l   = q4_lane16(it);
    const int      u   = 16 * gi + l;
    const int      n   = a.w.n_in;
    const int      nb  = n / 32;
    const int      nuc = nb / nck;                          // units per chunk
    const uint64_t rb  = a.w.row_bytes;
    const uint32_t rbc = (uint32_t) (rb / (uint64_t) nck);   // bytes of a row's chunk
    const int      n16c = (int) ((rbc + 30u) / 16u);         // 16-byte chunks of a row's chunk (nck > 1)
    const float *  xr[TC];
    uint32_t       xa = 0;  // bit t: the column's rows are 16-byte aligned, so x is read with 16-byte loads
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        xr[t] = a.x + (int64_t) q4k_mm_col(a, t) * a.ldx;
        xa |= ((uintptr_t) xr[t] & 15u) == 0u ? (1u << t) : 0u;
    }
    // the segments of an item: nck == 1, the R rows of the tile as one; else chunk ck of each row
    auto seg = [&](int item, const uint8_t *& s0, int & nseg, uint32_t & len, int & n16) {
        const int tile  = item / nck;
        const int ck    = item - tile * nck;
        const int r0    = tile * R;
        const int nrows = n_out - r0 < R ? n_out - r0 : R;
        s0              = base + (uint64_t) r0 * rb + (uint64_t) ck * rbc;
        nseg            = nck == 1 ? 1 : nrows;
        len             = nck == 1 ? (uint32_t) nrows * rbc : rbc;
        n16             = nck == 1 ? (int) ((len + 30u) / 16u) : n16c;
    };
    q4f_w4          pf[q4f_kmax];
    const uint8_t * s0;
    int             nseg, n16;
    uint32_t        len;
    seg(item0, s0, nseg, len, n16);
    q4f_fetch<NT>(it, pf, s0, rb, nseg, len, n16);
    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    for (int item = item0; item < item1; ++item) {
        const int tile   = item / nck;
        const int ck     = item - tile * nck;
        const int r0     = tile * R;
        const int nrows  = n_out - r0 < R ? n_out - r0 : R;
        const int r      = r0 + rho;
        const bool live  = rho < nrows;
        const uint8_t * cs0 = s0;  // this item's segments
        if (item > item0) {
            q4_sync(it);  // every lane is done with the previous item's group-local memory
        }
        q4f_put<NT>(it, lds, pf, nseg * n16);
        q4_sync(it);
        if (item + 1 < item1) {
            seg(item + 1, s0, nseg, len, n16);
            q4f_fetch<NT>(it, pf, s0, rb, nseg, len, n16);  // in flight while this item is computed
        }
        if (ck == 0) {
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                acc[t] = 0.0f;
            }
        }
        if (live) {
            const uint8_t * rowl = nck == 1 ? lds + ((uintptr_t) cs0 & 15u) + (uint64_t) rho * rbc
                                            : lds + 16 * rho * n16c + ((uintptr_t) (cs0 + (uint64_t) rho * rb) & 15u);
            for (int j = u; j < nuc; j += 16 * G) {
                const int      ub = ck * nuc + j;  // the unit's first value in the row
                const int      e0 = 32 * j;        // and within the staged chunk (what rowl addresses)
                const uint8_t * p  = rowl + (uint64_t) (e0 / D::QK) * (uint32_t) D::BYTES;
                // the unit's 32 values, once, in FP32 (the canonical decoder; the fast family's own codes are not used)
                float wv[32];
                if constexpr (FLOATS) {
                    Q4_UNROLL
                    for (int k = 0; k < 32; ++k) {
                        wv[k] = q4f_fval<TYPE>(p, k);
                    }
                } else {
                    D::template run<32>(p, e0 % D::QK, wv);
                }
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    const float * xp = xr[t] + 32 * ub;
                    // four chains per column (the FP32 fma's latency against its throughput); their sum is the unit's
                    float s0v = 0.0f, s1v = 0.0f, s2v = 0.0f, s3v = 0.0f;
                    if (((xa >> t) & 1u) != 0u) {  // 16-byte loads of x when the row is aligned
                        Q4_UNROLL
                        for (int k = 0; k < 8; ++k) {
                            const q4f_w4 xv = q4f_ld16(xp + 4 * k);
                            s0v = q4_fma(wv[4 * k], q4_as_f32(xv.v[0]), s0v);
                            s1v = q4_fma(wv[4 * k + 1], q4_as_f32(xv.v[1]), s1v);
                            s2v = q4_fma(wv[4 * k + 2], q4_as_f32(xv.v[2]), s2v);
                            s3v = q4_fma(wv[4 * k + 3], q4_as_f32(xv.v[3]), s3v);
                        }
                    } else {
                        Q4_UNROLL
                        for (int k = 0; k < 32; k += 4) {
                            s0v = q4_fma(wv[k], xp[k], s0v);
                            s1v = q4_fma(wv[k + 1], xp[k + 1], s1v);
                            s2v = q4_fma(wv[k + 2], xp[k + 2], s2v);
                            s3v = q4_fma(wv[k + 3], xp[k + 3], s3v);
                        }
                    }
                    acc[t] = (acc[t] + (s0v + s1v)) + (s2v + s3v);
                }
            }
        }
        if (ck < nck - 1) {
            continue;
        }
        // the tile is done: every lane reduces (rule R5), rows past the end included
        float sum[TC];
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            sum[t] = q4_sum16(it, acc[t]);
        }
        if (G == 1) {
            if (live) {
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    if (l == t && t < a.T) {
                        q4k_mm_store<TYPE>(a, r, t, sum[t]);
                    }
                }
            }
            continue;
        }
        float * red = (float *) (lds + g.stage);  // [16 groups][TC]
        if (l == 0) {
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                red[g16 * TC + t] = sum[t];
            }
        }
        q4_sync(it);
        if (live && gi == 0) {
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (l == t && t < a.T) {
                    float v = red[g16 * TC + t];
                    for (int k = 1; k < G; ++k) {
                        v += red[(g16 + k) * TC + t];
                    }
                    q4k_mm_store<TYPE>(a, r, t, v);
                }
            }
        }
    }
}


// High-bandwidth T = 1 Q6_K exact GEMV: 32 threads cooperate per superblock (coalesced 32-byte ql/qh reads directly
// from global memory, zero weight staging in group-local memory, x staged once in FP32 shared memory). G32 is the
// number of 32-thread groups per row (1, 2 or 4 -> 8, 4 or 2 rows per 256-thread work-group). Reduction uses only
// q4_sum16 plus a 16-float scratch so it runs at every sub-group width (16, 32, 64) with deterministic order.
template <int NT, int G32>
Q4_DEV void q4k_gemvx_q6k_t1(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    static_assert(NT == 256, "q4k_gemvx_q6k_t1: NT is 256");
    static_assert(G32 == 1 || G32 == 2 || G32 == 4, "q4k_gemvx_q6k_t1: G32 is 1, 2 or 4");
    constexpr int  R    = 8 / G32;
    const int      n    = a.w.n_in;
    const int      tid  = it.tid();
    float *        xs   = (float *) lds;
    float *        red  = xs + n;
    const float *  x    = a.x + (int64_t) q4k_mm_col(a, it.by()) * a.ldx;
    if (((uintptr_t) x & 15u) == 0u) {
        for (int i = tid; i < n / 4; i += NT) {
            const q4f_w4 v = q4f_ld16(x + 4 * i);
            xs[4 * i]      = q4_as_f32(v.v[0]);
            xs[4 * i + 1]  = q4_as_f32(v.v[1]);
            xs[4 * i + 2]  = q4_as_f32(v.v[2]);
            xs[4 * i + 3]  = q4_as_f32(v.v[3]);
        }
    } else {
        for (int i = tid; i < n; i += NT) {
            xs[i] = x[i];
        }
    }
    q4_sync(it);

    const uint8_t * base = q4d_expert(a.w, 0);
    const int       w32  = tid >> 5;
    const int       lane = tid & 31;
    const int       rho  = w32 / G32;
    const int       gi   = w32 - rho * G32;
    const int       r    = it.bx() * R + rho;
    const bool      live = base != nullptr && r < a.w.n_out;
    float           acc  = 0.0f;
    if (live) {
        const uint8_t * row     = base + (uint64_t) r * a.w.row_bytes;
        const int       nb      = n / 256;
        const int       lane_hi = lane >> 4;
        for (int bi = gi; bi < nb; bi += G32) {
            const uint8_t * b  = row + (uint64_t) bi * 210u;
            const float     d  = q4d_f16(q4d_le16(b + 208));
            const int8_t *  sc = (const int8_t *) (b + 192);
            const float *   xb = xs + bi * 256 + lane;
            float           a0 = 0.0f;
            float           a1 = 0.0f;
            {
                const uint8_t l0 = b[lane];
                const uint8_t l1 = b[32 + lane];
                const uint8_t qh = b[128 + lane];
                const int     q0 = (int) ((l0 & 15u) | ((qh & 3u) << 4)) - 32;
                const int     q1 = (int) ((l1 & 15u) | (((qh >> 2) & 3u) << 4)) - 32;
                const int     q2 = (int) ((l0 >> 4) | (((qh >> 4) & 3u) << 4)) - 32;
                const int     q3 = (int) ((l1 >> 4) | (((qh >> 6) & 3u) << 4)) - 32;
                a0 = q4_fma((float) ((int) sc[lane_hi + 0] * q0), xb[0], a0);
                a0 = q4_fma((float) ((int) sc[lane_hi + 2] * q1), xb[32], a0);
                a0 = q4_fma((float) ((int) sc[lane_hi + 4] * q2), xb[64], a0);
                a0 = q4_fma((float) ((int) sc[lane_hi + 6] * q3), xb[96], a0);
            }
            {
                const uint8_t l0 = b[64 + lane];
                const uint8_t l1 = b[96 + lane];
                const uint8_t qh = b[160 + lane];
                const int     q0 = (int) ((l0 & 15u) | ((qh & 3u) << 4)) - 32;
                const int     q1 = (int) ((l1 & 15u) | (((qh >> 2) & 3u) << 4)) - 32;
                const int     q2 = (int) ((l0 >> 4) | (((qh >> 4) & 3u) << 4)) - 32;
                const int     q3 = (int) ((l1 >> 4) | (((qh >> 6) & 3u) << 4)) - 32;
                a1 = q4_fma((float) ((int) sc[8 + lane_hi + 0] * q0), xb[128], a1);
                a1 = q4_fma((float) ((int) sc[8 + lane_hi + 2] * q1), xb[160], a1);
                a1 = q4_fma((float) ((int) sc[8 + lane_hi + 4] * q2), xb[192], a1);
                a1 = q4_fma((float) ((int) sc[8 + lane_hi + 6] * q3), xb[224], a1);
            }
            acc = q4_fma(d, a0 + a1, acc);
        }
    }
    const float s16 = q4_sum16(it, acc);
    if (q4_lane16(it) == 0) {
        red[q4_group16(it)] = s16;
    }
    q4_sync(it);
    if (live && gi == 0 && lane == 0) {
        const int g0 = 2 * rho * G32;
        float     v  = red[g0];
        Q4_UNROLL
        for (int k = 1; k < 2 * G32; ++k) {
            v = v + red[g0 + k];
        }
        q4k_mm_store<q4::T_Q6_K>(a, r, it.by(), v);
    }
}


// High-bandwidth T = 1 Q4_K exact GEMV: 32 threads cooperate per 256-value superblock, each lane reading one
// 32-bit word of qs (one coalesced 128-byte load per superblock across the 32 lanes) and two 16-byte loads of
// FP32 x from shared memory. Zero weight staging, zero activation quantisation.
template <int NT, int G32, int TC = 1>
Q4_DEV void q4k_gemvx_q4k(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    static_assert(NT == 256, "q4k_gemvx_q4k: NT is 256");
    static_assert(G32 == 1 || G32 == 2 || G32 == 4, "q4k_gemvx_q4k: G32 is 1, 2 or 4");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_gemvx_q4k: TC is 1, 2, 4 or 8");
    constexpr int   R    = 8 / G32;
    const int       n    = a.w.n_in;
    const int       tid  = it.tid();
    float *         xs   = (float *) lds;
    const uint8_t * base = q4d_expert(a.w, 0);
    const int       w32  = tid >> 5;
    const int       lane = tid & 31;
    const int       rho  = w32 / G32;
    const int       gi   = w32 - rho * G32;
    const int       r    = it.bx() * R + rho;
    const bool      live = base != nullptr && r < a.w.n_out;
    float           acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    const uint8_t * row      = live ? base + (uint64_t) r * a.w.row_bytes : nullptr;
    const bool      aligned4 = live && (((uintptr_t) row & 3u) == 0u);
    const int       nb       = n / 256;
    const int       j64      = lane >> 3;
    const int       o        = (lane & 7) * 4;
    const int       s0_idx   = 2 * j64;
    const int       s1_idx   = s0_idx + 1;
    if (G32 == 1) {
        for (int bi = 0; bi < nb; ++bi) {
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                const int ct       = t < a.T ? t : 0;
                xs[t * 256 + tid]  = a.x[(int64_t) ct * a.ldx + bi * 256 + tid];
            }
            q4_sync(it);
            if (live) {
                const uint8_t * b    = row + (uint64_t) bi * 144u;
                const uint32_t  dm   = aligned4 ? q4q_ld32(b) : q4d_le32(b);
                const float     d    = q4_f16_to_f32((uint16_t) (dm & 0xffffu));
                const float     dmin = q4_f16_to_f32((uint16_t) (dm >> 16));
                const uint32_t  q4   = aligned4 ? q4q_ld32(b + 16 + 4 * lane) : q4d_le32(b + 16 + 4 * lane);
                int             sc0, mn0, sc1, mn1;
                q4d_k4_scale_min(b + 4, s0_idx, sc0, mn0);
                q4d_k4_scale_min(b + 4, s1_idx, sc1, mn1);
                const float dl0 = d * (float) sc0;
                const float ml0 = -(dmin * (float) mn0);
                const float dl1 = d * (float) sc1;
                const float ml1 = -(dmin * (float) mn1);
                const float q0  = (float) (q4 & 15u);
                const float q1  = (float) ((q4 >> 8) & 15u);
                const float q2  = (float) ((q4 >> 16) & 15u);
                const float q3  = (float) ((q4 >> 24) & 15u);
                const float p0  = (float) ((q4 >> 4) & 15u);
                const float p1  = (float) ((q4 >> 12) & 15u);
                const float p2  = (float) ((q4 >> 20) & 15u);
                const float p3  = (float) ((q4 >> 28) & 15u);
                const int   soff = 64 * j64 + o;
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    const float * xlo = xs + t * 256 + soff;
                    const q4f_w4  vlo = q4f_ld16(xlo);
                    const q4f_w4  vhi = q4f_ld16(xlo + 32);
                    const float   l0 = q4_as_f32(vlo.v[0]), l1 = q4_as_f32(vlo.v[1]);
                    const float   l2 = q4_as_f32(vlo.v[2]), l3 = q4_as_f32(vlo.v[3]);
                    const float   h0 = q4_as_f32(vhi.v[0]), h1 = q4_as_f32(vhi.v[1]);
                    const float   h2 = q4_as_f32(vhi.v[2]), h3 = q4_as_f32(vhi.v[3]);
                    float slo = q0 * l0;
                    slo       = q4_fma(q1, l1, slo);
                    slo       = q4_fma(q2, l2, slo);
                    slo       = q4_fma(q3, l3, slo);
                    float shi = p0 * h0;
                    shi       = q4_fma(p1, h1, shi);
                    shi       = q4_fma(p2, h2, shi);
                    shi       = q4_fma(p3, h3, shi);
                    acc[t]    = q4_fma(dl0, slo, acc[t]);
                    acc[t]    = q4_fma(ml0, (l0 + l1) + (l2 + l3), acc[t]);
                    acc[t]    = q4_fma(dl1, shi, acc[t]);
                    acc[t]    = q4_fma(ml1, (h0 + h1) + (h2 + h3), acc[t]);
                }
            }
            q4_sync(it);
        }
    } else if (live) {
        const bool xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
        for (int bi = gi; bi < nb; bi += G32) {
            const uint8_t * b    = row + (uint64_t) bi * 144u;
            const uint32_t  dm   = aligned4 ? q4q_ld32(b) : q4d_le32(b);
            const float     d    = q4_f16_to_f32((uint16_t) (dm & 0xffffu));
            const float     dmin = q4_f16_to_f32((uint16_t) (dm >> 16));
            const uint32_t  q4   = aligned4 ? q4q_ld32(b + 16 + 4 * lane) : q4d_le32(b + 16 + 4 * lane);
            int             sc0, mn0, sc1, mn1;
            q4d_k4_scale_min(b + 4, s0_idx, sc0, mn0);
            q4d_k4_scale_min(b + 4, s1_idx, sc1, mn1);
            const float dl0  = d * (float) sc0;
            const float ml0  = -(dmin * (float) mn0);
            const float dl1  = d * (float) sc1;
            const float ml1  = -(dmin * (float) mn1);
            const float q0   = (float) (q4 & 15u);
            const float q1   = (float) ((q4 >> 8) & 15u);
            const float q2   = (float) ((q4 >> 16) & 15u);
            const float q3   = (float) ((q4 >> 24) & 15u);
            const float p0   = (float) ((q4 >> 4) & 15u);
            const float p1   = (float) ((q4 >> 12) & 15u);
            const float p2   = (float) ((q4 >> 20) & 15u);
            const float p3   = (float) ((q4 >> 28) & 15u);
            const int   xoff = bi * 256 + 64 * j64 + o;
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                const int     ct  = t < a.T ? t : 0;
                const float * xlo = a.x + (int64_t) ct * a.ldx + xoff;
                float         l0, l1, l2, l3, h0, h1, h2, h3;
                if (xa16) {
                    const q4f_w4 vlo = q4f_ld16(xlo);
                    const q4f_w4 vhi = q4f_ld16(xlo + 32);
                    l0 = q4_as_f32(vlo.v[0]); l1 = q4_as_f32(vlo.v[1]);
                    l2 = q4_as_f32(vlo.v[2]); l3 = q4_as_f32(vlo.v[3]);
                    h0 = q4_as_f32(vhi.v[0]); h1 = q4_as_f32(vhi.v[1]);
                    h2 = q4_as_f32(vhi.v[2]); h3 = q4_as_f32(vhi.v[3]);
                } else {
                    l0 = xlo[0]; l1 = xlo[1]; l2 = xlo[2]; l3 = xlo[3];
                    h0 = xlo[32]; h1 = xlo[33]; h2 = xlo[34]; h3 = xlo[35];
                }
                float slo = q0 * l0;
                slo       = q4_fma(q1, l1, slo);
                slo       = q4_fma(q2, l2, slo);
                slo       = q4_fma(q3, l3, slo);
                float shi = p0 * h0;
                shi       = q4_fma(p1, h1, shi);
                shi       = q4_fma(p2, h2, shi);
                shi       = q4_fma(p3, h3, shi);
                acc[t]    = q4_fma(dl0, slo, acc[t]);
                acc[t]    = q4_fma(ml0, (l0 + l1) + (l2 + l3), acc[t]);
                acc[t]    = q4_fma(dl1, shi, acc[t]);
                acc[t]    = q4_fma(ml1, (h0 + h1) + (h2 + h3), acc[t]);
            }
        }
    }
    float * red = (float *) lds;
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float s16 = q4_sum16(it, acc[t]);
        if (q4_lane16(it) == 0) {
            red[q4_group16(it) * TC + t] = s16;
        }
    }
    q4_sync(it);
    if (live && gi == 0 && lane == 0) {
        const int g0 = 2 * rho * G32;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                float v = red[g0 * TC + t];
                Q4_UNROLL
                for (int k = 1; k < 2 * G32; ++k) {
                    v = v + red[(g0 + k) * TC + t];
                }
                q4k_mm_store<q4::T_Q4_K>(a, r, t, v);
            }
        }
    }
}

#if defined(Q4_GPU_HIP)
typedef uint32_t q4_v4u_hip __attribute__((ext_vector_type(4)));
typedef float    q4_v4f_hip __attribute__((ext_vector_type(4)));

// Multi-row wave32 exact Q4_K GEMV for HIP (RDNA 3.5): each wave processes MR consecutive rows sharing one
// register-loaded FP32 x slice (plus precomputed 4-element sums) and 4x 32-bit uniform scalar header loads.
// G32 == 1 uses zero LDS and zero barriers (wave32 butterfly reduction only).
template <int NT, int G32, int TC, int MR>
Q4_DEV void q4k_gemvx_q4k_hip(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    static_assert(NT == 256, "q4k_gemvx_q4k_hip: NT is 256");
    static_assert(G32 == 1 || G32 == 2 || G32 == 4, "q4k_gemvx_q4k_hip: G32 is 1, 2 or 4");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_gemvx_q4k_hip: TC is 1, 2, 4 or 8");
    static_assert(MR == 2 || MR == 4, "q4k_gemvx_q4k_hip: MR is 2 or 4");
    constexpr int   NG   = 8 / G32;
    constexpr int   RPB  = NG * MR;
    const int       n    = a.w.n_in;
    const int       tid  = it.tid();
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr) {
        return;
    }
    const int w32  = tid >> 5;
    const int lane = tid & 31;
    const int rho  = w32 / G32;
    const int gi   = w32 - rho * G32;
    const int r0   = it.bx() * RPB + rho * MR;
    if (G32 == 1 && r0 >= a.w.n_out) {
        return;
    }

    const float * xr[TC];
    bool          xa16[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const int col = t < a.T ? q4k_mm_col(a, t) : q4k_mm_col(a, 0);
        xr[t]         = a.x + (int64_t) col * a.ldx;
        xa16[t]       = ((uintptr_t) xr[t] & 15u) == 0u;
    }

    const uint8_t * rows[MR];
    bool            live[MR];
    bool            al16[MR];
    bool            al4[MR];
    Q4_UNROLL
    for (int m = 0; m < MR; ++m) {
        const int rm = r0 + m;
        live[m]      = rm < a.w.n_out;
        rows[m]      = live[m] ? base + (uint64_t) rm * a.w.row_bytes : base;
        al16[m]      = ((uintptr_t) rows[m] & 15u) == 0u;
        al4[m]       = ((uintptr_t) rows[m] & 3u) == 0u;
    }

    float acc[MR][TC];
    Q4_UNROLL
    for (int m = 0; m < MR; ++m) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            acc[m][t] = 0.0f;
        }
    }

    const int  nb    = n / 256;
    const int  j64   = lane >> 3;
    const int  o     = (lane & 7) * 4;
    const int  qoff  = 16 + 4 * lane;
    const int  xlane = 64 * j64 + o;
    const bool hi64  = j64 >= 2;
    const int  sh    = (2 * (j64 & 1)) * 8;

    if (r0 < a.w.n_out) {
        for (int bi = gi; bi < nb; bi += G32) {
            const int xoff = bi * 256 + xlane;
            float     xl0[TC], xl1[TC], xl2[TC], xl3[TC], xls[TC];
            float     xh0[TC], xh1[TC], xh2[TC], xh3[TC], xhs[TC];
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (TC == 1 || t < a.T) {
                    const float * xlo = xr[t] + xoff;
                    if (xa16[t]) {
                        const q4_v4f_hip vlo = *(const q4_v4f_hip *) (xlo);
                        const q4_v4f_hip vhi = *(const q4_v4f_hip *) (xlo + 32);
                        xl0[t] = vlo[0]; xl1[t] = vlo[1]; xl2[t] = vlo[2]; xl3[t] = vlo[3];
                        xh0[t] = vhi[0]; xh1[t] = vhi[1]; xh2[t] = vhi[2]; xh3[t] = vhi[3];
                    } else {
                        xl0[t] = xlo[0]; xl1[t] = xlo[1]; xl2[t] = xlo[2]; xl3[t] = xlo[3];
                        xh0[t] = xlo[32]; xh1[t] = xlo[33]; xh2[t] = xlo[34]; xh3[t] = xlo[35];
                    }
                    xls[t] = (xl0[t] + xl1[t]) + (xl2[t] + xl3[t]);
                    xhs[t] = (xh0[t] + xh1[t]) + (xh2[t] + xh3[t]);
                } else {
                    xl0[t] = xl1[t] = xl2[t] = xl3[t] = xls[t] = 0.0f;
                    xh0[t] = xh1[t] = xh2[t] = xh3[t] = xhs[t] = 0.0f;
                }
            }
            const uint64_t boff = (uint64_t) bi * 144u;
            Q4_UNROLL
            for (int m = 0; m < MR; ++m) {
                if (live[m]) {
                    const uint8_t * b = rows[m] + boff;
                    uint32_t dm, s0, s1, s2;
                    if (al16[m]) {
                        const q4_v4u_hip hdr = *(const q4_v4u_hip *) b;
                        dm = hdr[0]; s0 = hdr[1]; s1 = hdr[2]; s2 = hdr[3];
                    } else if (al4[m]) {
                        dm = q4q_ld32(b);
                        s0 = q4q_ld32(b + 4);
                        s1 = q4q_ld32(b + 8);
                        s2 = q4q_ld32(b + 12);
                    } else {
                        dm = q4d_le32(b);
                        s0 = q4d_le32(b + 4);
                        s1 = q4d_le32(b + 8);
                        s2 = q4d_le32(b + 12);
                    }
                    const uint32_t q4 = al4[m] ? q4q_ld32(b + qoff) : q4d_le32(b + qoff);
                    uint32_t sc0, sc1, mn0, mn1;
                    if (!hi64) {
                        sc0 = (s0 >> sh) & 63u;
                        sc1 = (s0 >> (sh + 8)) & 63u;
                        mn0 = (s1 >> sh) & 63u;
                        mn1 = (s1 >> (sh + 8)) & 63u;
                    } else {
                        const uint32_t b8 = (s2 >> sh) & 255u;
                        const uint32_t b9 = (s2 >> (sh + 8)) & 255u;
                        sc0 = (b8 & 15u) | (((s0 >> (sh + 6)) & 3u) << 4);
                        sc1 = (b9 & 15u) | (((s0 >> (sh + 14)) & 3u) << 4);
                        mn0 = (b8 >> 4)  | (((s1 >> (sh + 6)) & 3u) << 4);
                        mn1 = (b9 >> 4)  | (((s1 >> (sh + 14)) & 3u) << 4);
                    }
                    const float d    = q4_f16_to_f32((uint16_t) (dm & 0xffffu));
                    const float dmin = q4_f16_to_f32((uint16_t) (dm >> 16));
                    const float dl0  = d * (float) sc0;
                    const float ml0  = -(dmin * (float) mn0);
                    const float dl1  = d * (float) sc1;
                    const float ml1  = -(dmin * (float) mn1);
                    const float q0   = (float) (q4 & 15u);
                    const float q1   = (float) ((q4 >> 8) & 15u);
                    const float q2   = (float) ((q4 >> 16) & 15u);
                    const float q3   = (float) ((q4 >> 24) & 15u);
                    const float p0   = (float) ((q4 >> 4) & 15u);
                    const float p1   = (float) ((q4 >> 12) & 15u);
                    const float p2   = (float) ((q4 >> 20) & 15u);
                    const float p3   = (float) ((q4 >> 28) & 15u);
                    Q4_UNROLL
                    for (int t = 0; t < TC; ++t) {
                        if (TC == 1 || t < a.T) {
                            float slo = q0 * xl0[t];
                            slo       = q4_fma(q1, xl1[t], slo);
                            slo       = q4_fma(q2, xl2[t], slo);
                            slo       = q4_fma(q3, xl3[t], slo);
                            float shi = p0 * xh0[t];
                            shi       = q4_fma(p1, xh1[t], shi);
                            shi       = q4_fma(p2, xh2[t], shi);
                            shi       = q4_fma(p3, xh3[t], shi);
                            acc[m][t] = q4_fma(dl0, slo, acc[m][t]);
                            acc[m][t] = q4_fma(ml0, xls[t], acc[m][t]);
                            acc[m][t] = q4_fma(dl1, shi, acc[m][t]);
                            acc[m][t] = q4_fma(ml1, xhs[t], acc[m][t]);
                        }
                    }
                }
            }
        }
    }

    if constexpr (G32 == 1) {
        Q4_UNROLL
        for (int m = 0; m < MR; ++m) {
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                float v = q4_sum16(it, acc[m][t]);
                v       = v + q4_shfl_xor(it, v, 16);
                if (live[m] && lane == 0 && (TC == 1 || t < a.T)) {
                    q4k_mm_store<q4::T_Q4_K>(a, r0 + m, t, v);
                }
            }
        }
    } else {
        float * red = (float *) lds;
        Q4_UNROLL
        for (int m = 0; m < MR; ++m) {
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                float v = q4_sum16(it, acc[m][t]);
                v       = v + q4_shfl_xor(it, v, 16);
                if (lane == 0) {
                    red[((rho * G32 + gi) * MR + m) * TC + t] = v;
                }
            }
        }
        q4_sync(it);
        if (gi == 0 && lane == 0) {
            Q4_UNROLL
            for (int m = 0; m < MR; ++m) {
                if (live[m]) {
                    Q4_UNROLL
                    for (int t = 0; t < TC; ++t) {
                        if (TC == 1 || t < a.T) {
                            float v = red[(rho * G32 * MR + m) * TC + t];
                            Q4_UNROLL
                            for (int k = 1; k < G32; ++k) {
                                v = v + red[((rho * G32 + k) * MR + m) * TC + t];
                            }
                            q4k_mm_store<q4::T_Q4_K>(a, r0 + m, t, v);
                        }
                    }
                }
            }
        }
    }
}
#endif

#if defined(Q4_GPU_CUDA)
// 16-lane half-warp exact Q4_K GEMV for CUDA: 16-byte header load + 8-byte qs load per lane,
// zero SMEM and zero barriers for G16 == 1, bit-exact 8-lane+8-lane reduction order matching q4k_gemvx_q4k.
template <int NT, int G16, int TC>
Q4_DEV void q4k_gemvx_q4k_hw16(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    static_assert(NT == 64 || NT == 128, "q4k_gemvx_q4k_hw16: NT is 64 or 128");
    static_assert(G16 == 1 || G16 == 2 || G16 == 4, "q4k_gemvx_q4k_hw16: G16 is 1, 2 or 4");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_gemvx_q4k_hw16: TC is 1, 2, 4 or 8");
    constexpr int   NHW  = NT / 16;
    constexpr int   R    = NHW / G16;
    const int       n    = a.w.n_in;
    const int       tid  = it.tid();
    const uint8_t * base = q4d_expert(a.w, 0);
    const int       hw   = tid >> 4;
    const int       lane = tid & 15;
    const int       rho  = hw / G16;
    const int       gi   = hw - rho * G16;
    const int       r    = it.bx() * R + rho;
    const bool      live = base != nullptr && r < a.w.n_out;
    if (G16 == 1 && !live) {
        return;
    }

    float acc0[TC], acc1[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    if (live) {
        const uint8_t * row  = base + (uint64_t) r * a.w.row_bytes;
        const bool      al16 = ((uintptr_t) row & 15u) == 0u;
        const bool      al8  = ((uintptr_t) row & 7u) == 0u;
        const bool      al4  = ((uintptr_t) row & 3u) == 0u;
        const bool      xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
        const int       nb   = n / 256;
        const int       j64  = lane >> 2;
        const int       o    = (lane & 3) * 8;
        const int       qoff = 16 + 8 * lane;
        const bool      hi64 = j64 >= 2;
        const int       sh   = (2 * (j64 & 1)) * 8;
        const int       xl   = 64 * j64 + o;
        for (int bi = gi; bi < nb; bi += G16) {
            const uint8_t * b = row + (uint64_t) bi * 144u;
            uint32_t        dm, s0, s1, s2;
            if (al16) {
                const q4f_w4 hdr = q4f_ld16(b);
                dm               = hdr.v[0];
                s0               = hdr.v[1];
                s1               = hdr.v[2];
                s2               = hdr.v[3];
            } else if (al4) {
                dm = q4q_ld32(b);
                s0 = q4q_ld32(b + 4);
                s1 = q4q_ld32(b + 8);
                s2 = q4q_ld32(b + 12);
            } else {
                dm = q4d_le32(b);
                s0 = q4d_le32(b + 4);
                s1 = q4d_le32(b + 8);
                s2 = q4d_le32(b + 12);
            }
            uint32_t qa, qb;
            if (al8) {
                const uint2 q8 = *(const uint2 *) (b + qoff);
                qa             = q8.x;
                qb             = q8.y;
            } else if (al4) {
                qa = q4q_ld32(b + qoff);
                qb = q4q_ld32(b + qoff + 4);
            } else {
                qa = q4d_le32(b + qoff);
                qb = q4d_le32(b + qoff + 4);
            }
            uint32_t sc0, sc1, mn0, mn1;
            if (!hi64) {
                sc0 = (s0 >> sh) & 63u;
                sc1 = (s0 >> (sh + 8)) & 63u;
                mn0 = (s1 >> sh) & 63u;
                mn1 = (s1 >> (sh + 8)) & 63u;
            } else {
                const uint32_t b8 = (s2 >> sh) & 255u;
                const uint32_t b9 = (s2 >> (sh + 8)) & 255u;
                sc0               = (b8 & 15u) | (((s0 >> (sh + 6)) & 3u) << 4);
                sc1               = (b9 & 15u) | (((s0 >> (sh + 14)) & 3u) << 4);
                mn0               = (b8 >> 4) | (((s1 >> (sh + 6)) & 3u) << 4);
                mn1               = (b9 >> 4) | (((s1 >> (sh + 14)) & 3u) << 4);
            }
            const float d    = q4_f16_to_f32((uint16_t) (dm & 0xffffu));
            const float dmin = q4_f16_to_f32((uint16_t) (dm >> 16));
            const float dl0  = d * (float) sc0;
            const float ml0  = -(dmin * (float) mn0);
            const float dl1  = d * (float) sc1;
            const float ml1  = -(dmin * (float) mn1);

            const int xoff = bi * 256 + xl;
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (TC == 1 || t < a.T) {
                    const float * xlo = a.x + (int64_t) t * a.ldx + xoff;
                    float         l0, l1, l2, l3, h0, h1, h2, h3;
                    if (xa16) {
                        const q4f_w4 va0 = q4f_ld16(xlo);
                        const q4f_w4 vb0 = q4f_ld16(xlo + 32);
                        l0 = q4_as_f32(va0.v[0]); l1 = q4_as_f32(va0.v[1]); l2 = q4_as_f32(va0.v[2]); l3 = q4_as_f32(va0.v[3]);
                        h0 = q4_as_f32(vb0.v[0]); h1 = q4_as_f32(vb0.v[1]); h2 = q4_as_f32(vb0.v[2]); h3 = q4_as_f32(vb0.v[3]);
                    } else {
                        l0 = xlo[0];  l1 = xlo[1];  l2 = xlo[2];  l3 = xlo[3];
                        h0 = xlo[32]; h1 = xlo[33]; h2 = xlo[34]; h3 = xlo[35];
                    }
                    float slo = (float) (qa & 15u) * l0;
                    slo       = q4_fma((float) ((qa >> 8) & 15u), l1, slo);
                    slo       = q4_fma((float) ((qa >> 16) & 15u), l2, slo);
                    slo       = q4_fma((float) ((qa >> 24) & 15u), l3, slo);
                    float shi = (float) ((qa >> 4) & 15u) * h0;
                    shi       = q4_fma((float) ((qa >> 12) & 15u), h1, shi);
                    shi       = q4_fma((float) ((qa >> 20) & 15u), h2, shi);
                    shi       = q4_fma((float) ((qa >> 28) & 15u), h3, shi);
                    acc0[t]   = q4_fma(dl0, slo, acc0[t]);
                    acc0[t]   = q4_fma(ml0, (l0 + l1) + (l2 + l3), acc0[t]);
                    acc0[t]   = q4_fma(dl1, shi, acc0[t]);
                    acc0[t]   = q4_fma(ml1, (h0 + h1) + (h2 + h3), acc0[t]);

                    if (xa16) {
                        const q4f_w4 va1 = q4f_ld16(xlo + 4);
                        const q4f_w4 vb1 = q4f_ld16(xlo + 36);
                        l0 = q4_as_f32(va1.v[0]); l1 = q4_as_f32(va1.v[1]); l2 = q4_as_f32(va1.v[2]); l3 = q4_as_f32(va1.v[3]);
                        h0 = q4_as_f32(vb1.v[0]); h1 = q4_as_f32(vb1.v[1]); h2 = q4_as_f32(vb1.v[2]); h3 = q4_as_f32(vb1.v[3]);
                    } else {
                        l0 = xlo[4];  l1 = xlo[5];  l2 = xlo[6];  l3 = xlo[7];
                        h0 = xlo[36]; h1 = xlo[37]; h2 = xlo[38]; h3 = xlo[39];
                    }
                    slo     = (float) (qb & 15u) * l0;
                    slo     = q4_fma((float) ((qb >> 8) & 15u), l1, slo);
                    slo     = q4_fma((float) ((qb >> 16) & 15u), l2, slo);
                    slo     = q4_fma((float) ((qb >> 24) & 15u), l3, slo);
                    shi     = (float) ((qb >> 4) & 15u) * h0;
                    shi     = q4_fma((float) ((qb >> 12) & 15u), h1, shi);
                    shi     = q4_fma((float) ((qb >> 20) & 15u), h2, shi);
                    shi     = q4_fma((float) ((qb >> 28) & 15u), h3, shi);
                    acc1[t] = q4_fma(dl0, slo, acc1[t]);
                    acc1[t] = q4_fma(ml0, (l0 + l1) + (l2 + l3), acc1[t]);
                    acc1[t] = q4_fma(dl1, shi, acc1[t]);
                    acc1[t] = q4_fma(ml1, (h0 + h1) + (h2 + h3), acc1[t]);
                }
            }
        }
    }

    if constexpr (G16 == 1) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                float v0 = acc0[t];
                float v1 = acc1[t];
                v0       = v0 + q4_shfl_xor(it, v0, 4);
                v1       = v1 + q4_shfl_xor(it, v1, 4);
                v0       = v0 + q4_shfl_xor(it, v0, 2);
                v1       = v1 + q4_shfl_xor(it, v1, 2);
                v0       = v0 + q4_shfl_xor(it, v0, 1);
                v1       = v1 + q4_shfl_xor(it, v1, 1);
                float s16 = v0 + v1;
                float v   = s16 + q4_shfl_xor(it, s16, 8);
                if (live && lane == 0) {
                    q4k_mm_store<q4::T_Q4_K>(a, r, t, v);
                }
            }
        }
    } else {
        float *   red = (float *) lds;
        const int l8  = lane & 7;
        const int h8  = lane >> 3;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            float v0 = acc0[t];
            float v1 = acc1[t];
            v0       = v0 + q4_shfl_xor(it, v0, 4);
            v1       = v1 + q4_shfl_xor(it, v1, 4);
            v0       = v0 + q4_shfl_xor(it, v0, 2);
            v1       = v1 + q4_shfl_xor(it, v1, 2);
            v0       = v0 + q4_shfl_xor(it, v0, 1);
            v1       = v1 + q4_shfl_xor(it, v1, 1);
            if (l8 == 0) {
                red[t * (2 * NHW) + 2 * hw + h8] = v0 + v1;
            }
        }
        q4_sync(it);
        if (live && gi == 0 && lane == 0) {
            const int g0 = 2 * rho * G16;
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                if (TC == 1 || t < a.T) {
                    float v = red[t * (2 * NHW) + g0];
                    Q4_UNROLL
                    for (int k = 1; k < 2 * G16; ++k) {
                        v = v + red[t * (2 * NHW) + g0 + k];
                    }
                    q4k_mm_store<q4::T_Q4_K>(a, r, t, v);
                }
            }
        }
    }
}
#endif

// High-bandwidth T = 1 Q8_0 exact GEMV: 32 threads cooperate per 32-value block (coalesced 32-byte qs reads).
template <int NT, int G32, int TC = 1>
Q4_DEV void q4k_gemvx_q8_0(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    static_assert(NT == 256, "q4k_gemvx_q8_0: NT is 256");
    static_assert(G32 == 1 || G32 == 4 || G32 == 8, "q4k_gemvx_q8_0: G32 is 1, 4 or 8");
    static_assert(TC == 1 || TC == 2 || TC == 4 || TC == 8, "q4k_gemvx_q8_0: TC is 1, 2, 4 or 8");
    constexpr int  R    = 8 / G32;
    const int      n    = a.w.n_in;
    const int      tid  = it.tid();
    float *        xs   = (float *) lds;
    float *        red  = TC == 1 ? (xs + n) : (float *) lds;
    const float *  xr[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const int col = t < a.T ? q4k_mm_col(a, t) : q4k_mm_col(a, 0);
        xr[t]         = a.x + (int64_t) col * a.ldx;
    }
    if constexpr (TC == 1) {
        const float * x = xr[0];
        if (((uintptr_t) x & 15u) == 0u) {
            for (int i = tid; i < n / 4; i += NT) {
                const q4f_w4 v = q4f_ld16(x + 4 * i);
                xs[4 * i]      = q4_as_f32(v.v[0]);
                xs[4 * i + 1]  = q4_as_f32(v.v[1]);
                xs[4 * i + 2]  = q4_as_f32(v.v[2]);
                xs[4 * i + 3]  = q4_as_f32(v.v[3]);
            }
        } else {
            for (int i = tid; i < n; i += NT) {
                xs[i] = x[i];
            }
        }
        q4_sync(it);
    }

    const uint8_t * base = q4d_expert(a.w, 0);
    const int       w32  = tid >> 5;
    const int       lane = tid & 31;
    const int       rho  = w32 / G32;
    const int       gi   = w32 - rho * G32;
    const int       r    = it.bx() * R + rho;
    const bool      live = base != nullptr && r < a.w.n_out;
    float           acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    if (live) {
        const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
        const int       nb  = n / 32;
        for (int bi = gi; bi < nb; bi += G32) {
            const uint8_t * b  = row + (uint64_t) bi * 34u;
            const float     d  = q4d_f16(q4d_le16(b));
            const int8_t    q  = (int8_t) b[2 + lane];
            const float     w  = d * (float) (int) q;
            const int       xi = bi * 32 + lane;
            if constexpr (TC == 1) {
                acc[0] = q4_fma(w, xs[xi], acc[0]);
            } else {
                Q4_UNROLL
                for (int t = 0; t < TC; ++t) {
                    if (t < a.T) {
                        acc[t] = q4_fma(w, xr[t][xi], acc[t]);
                    }
                }
            }
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float s16 = q4_sum16(it, acc[t]);
        if (q4_lane16(it) == 0) {
            red[q4_group16(it) * TC + t] = s16;
        }
    }
    q4_sync(it);
    if (live && gi == 0 && lane == 0) {
        const int g0 = 2 * rho * G32;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                float v = red[g0 * TC + t];
                Q4_UNROLL
                for (int k = 1; k < 2 * G32; ++k) {
                    v = v + red[(g0 + k) * TC + t];
                }
                q4k_mm_store<q4::T_Q8_0>(a, r, t, v);
            }
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// host side (gpu/q4g_gemvx.cu)

// the checks of a launch, before anything is queued; throws q4::error naming what is wrong
inline void q4x_check(const q4a_mm & a, const char * what, const q4f_plan * p = nullptr) {
    std::string why;
    int         qk = 0, bytes = 0;
    const bool  known = q4d_block_of(a.w.type, qk, bytes);
    if (!known || !q4x_has(a.w.type)) {
        why = "no exact fast GEMV for this type (the canonical path reads it)";
    } else if (a.w.n_in <= 0 || a.w.n_out < 0 || a.w.n_in % 32 != 0 || a.w.n_in % qk != 0) {
        why = "n_in must be a positive multiple of 32 and of the block size";
    } else if (a.w.row_bytes != (uint64_t) (a.w.n_in / qk) * (uint64_t) bytes) {
        why = "row_bytes does not match the type and n_in";
    } else if (a.T < 1 || a.T > 8) {
        why = "T must be 1 to 8 (the GEMM takes more)";
    } else if (a.tiles != nullptr || a.n_tiles != 0) {
        why = "tiles belong to the grouped GEMM";
    } else if (a.x == nullptr || a.y == nullptr || (a.w.data == nullptr && a.w.experts == nullptr)) {
        why = "missing x, y or weight";
    } else if (a.ldx < a.w.n_in || a.ldy < a.w.n_out) {
        why = "ldx or ldy is smaller than a row";
    } else if (a.epi < q4_epi_none || a.epi > q4_epi_scale_silu_lo) {
        why = "unknown epilogue";
    } else if (a.epi == q4_epi_col && a.col_scale == nullptr) {
        why = "q4_epi_col needs col_scale";
    } else if (a.epi == q4_epi_scale_silu_lo && (a.n_lo < 0 || a.n_lo > a.w.n_out)) {
        why = "n_lo must be 0 to n_out";
    } else if (a.epi == q4_epi_scale_silu_lo && a.y2 != nullptr &&
               (a.ldy < a.n_lo || a.ldy2 < a.w.n_out - a.n_lo)) {
        why = "ldy or ldy2 is smaller than its rows of y";
    } else if (p != nullptr && (p->G < 1 || p->G > 16 || (p->G & (p->G - 1)) != 0 || p->nck < 1 ||
                                a.w.n_in % (p->nck * (qk > 32 ? qk : 32)) != 0 || p->stage > (int) q4f_budget)) {
        why = "no plan fits (G " + std::to_string(p->G) + ", chunks " + std::to_string(p->nck) + ", " +
              std::to_string(p->lds) + " bytes of group-local memory)";
    }
    if (!why.empty()) {
        throw q4::error(std::string(what) + ": " + why + " (type " + std::to_string(a.w.type) + ", n_in " +
                        std::to_string(a.w.n_in) + ", n_out " + std::to_string(a.w.n_out) + ", T " +
                        std::to_string(a.T) + ")");
    }
}

void q4g_gemv_exact(q4g_stream_t s, const q4a_mm & a, int force_g = 0, int force_nck = 0, bool tiled_decode = false);
bool q4g_gemv_exact_supported(uint32_t type);
void q4g_gemv_exact_check();  // at context creation (rule R4)
