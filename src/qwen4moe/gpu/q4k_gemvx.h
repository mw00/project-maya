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

void q4g_gemv_exact(q4g_stream_t s, const q4a_mm & a, int force_g = 0, int force_nck = 0);
bool q4g_gemv_exact_supported(uint32_t type);
void q4g_gemv_exact_check();  // at context creation (rule R4)
