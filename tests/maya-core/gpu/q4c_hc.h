// Project Maya - qwen4moe
//
// q4c_hc.h - the CPU twins of the hyper-connection kernels and of the two steps of a mixer an HC test needs on the CPU
// (docs/maya-core/GPU_DESIGN.md 4.6, 5.3; row G6 of section 8):
//
//   q4c_hc_norm_rows   the grouped RMSNorm a mixer starts with (design 4.4: one 16-group per row, the squares summed
//                      by the canonical dot, the gamma of stream r % w_groups). The norm kernel is G5's; this is the
//                      canonical arithmetic it computes, for this package's tests (B is not claimed against it, U(4) is).
//   q4c_hc_project     the down / inject projection (a GEMV of the G3 family): row r of a weight in its GGUF blocks
//                      dotted with the normed row by q4c_gemv_row, times 1/hc, then silu for r < n_lo (the merged
//                      hc_down_inject has the inject rows after the down rows) and plain for the others.
//   q4c_hc_up_mix      q4k_hc_up_mix: the hc gate dots and the sigmoid-gated stream sum.
//   q4c_hc_combine     q4k_hc_combine: res = blk * (2*sigmoid(inject)) + res.
//
// Everything here is the canonical arithmetic of q4_canon.h and q4_exact.h (q4c_dot16, q4c_gemv_row, q4x_sigmoid,
// q4x_silu, q4x_fma), so a kernel that matches it bit for bit is class B against this file. Build with
// -ffp-contract=off: the additions and the mul-then-add steps must stay separate roundings.

#pragma once

#include "gpu/q4a_hc.h"

#include "q4_canon.h"
#include "q4_exact.h"

#include <cmath>
#include <cstdint>
#include <vector>

// ----------------------------------------------------------------------------------------------------------------
// the norm and the projection a mixer is given (G5's and G3's canonical arithmetic, computed here)

// The grouped RMSNorm of `rows` rows of n values starting at x (row r at x + r*ldx, written to y + r*ldy):
//   ss = q4c_dot16(x, x, n); mean = ss / n; scale = 1/sqrt(mean + eps); y = (x*scale) * w[(r % w_groups)*n]
inline void q4c_hc_norm_rows(const float * x, int64_t ldx, const float * w, int64_t w_groups, int64_t n, int64_t rows,
                             float eps, float * y, int64_t ldy) {
    for (int64_t r = 0; r < rows; ++r) {
        const float * xr = x + r * ldx;
        const float   ss = q4c_dot16(xr, xr, n);
        const float   mean = ss / (float) n;
        const float   scale = 1.0f / std::sqrt(mean + eps);
        const float * g = w + (r % w_groups) * n;
        float *       yrw = y + r * ldy;
        for (int64_t i = 0; i < n; ++i) {
            yrw[i] = (xr[i] * scale) * g[i];
        }
    }
}

// one row of a weight in its GGUF blocks against x: q4c_gemv_row, then the descriptor's scale (F8_E4M3)
inline float q4c_hc_dot_row(const q4_wdesc & w, int64_t row, const float * x) {
    return q4c_gemv_row(w.type, w.data + (uint64_t) row * w.row_bytes, x, w.n_in) * w.scale;
}

// y[r] = silu(dot(row r, x) * inv_hc) for r < n_lo; rows n_lo .. n_out-1 (the merged inject rows) go to y2 when it is
// set, scaled and not silu'd. n_lo = w.n_out makes every row a down row.
inline void q4c_hc_project(const q4_wdesc & w, const float * x, float inv_hc, int64_t n_lo, float * y, float * y2) {
    for (int64_t r = 0; r < (int64_t) w.n_out; ++r) {
        const float v = q4c_hc_dot_row(w, r, x) * inv_hc;
        if (r < n_lo) {
            y[r] = q4x_silu(v);
        } else if (y2 != nullptr) {
            y2[r - n_lo] = v;
        }
    }
}

// ----------------------------------------------------------------------------------------------------------------
// the kernels' twins

// q4k_hc_up_mix over every token and element: the gate rows s*n_embd + i of w_up, dotted with lo by the canonical
// order, then sum over s of xn[s][i] * sigmoid(gate) (mul, then add) times 1/hc.
inline void q4c_hc_up_mix(const q4_wdesc & w_up, const float * xn, int64_t ldx, const float * lo, int64_t ldl,
                          float * mixed, int64_t ldm, int64_t T, int64_t hc, int64_t n_embd) {
    const float inv_hc = 1.0f / (float) hc;
    for (int64_t t = 0; t < T; ++t) {
        const float * xn_t = xn + t * ldx;
        const float * lo_t = lo + t * ldl;
        float *       m_t  = mixed + t * ldm;
        for (int64_t i = 0; i < n_embd; ++i) {
            float sum = 0.0f;
            for (int64_t s = 0; s < hc; ++s) {
                const float gate = q4c_hc_dot_row(w_up, s * n_embd + i, lo_t);
                const float p    = xn_t[s * n_embd + i] * q4x_sigmoid(gate);
                sum              = sum + p;
            }
            m_t[i] = sum * inv_hc;
        }
    }
}

// q4k_hc_combine over every token, stream and element: res = blk * (2*sigmoid(inject)) + res, mul then add.
inline void q4c_hc_combine(const float * blk, int64_t ldb, const float * inject, float * res, int64_t ldr, int64_t T,
                           int64_t hc, int64_t n_embd) {
    for (int64_t t = 0; t < T; ++t) {
        const float * b = blk + t * ldb;
        float *       r = res + t * ldr;
        for (int64_t s = 0; s < hc; ++s) {
            const float w = 2.0f * q4x_sigmoid(inject[t * hc + s]);
            for (int64_t i = 0; i < n_embd; ++i) {
                const float q = b[i] * w;
                r[s * n_embd + i] = q + r[s * n_embd + i];
            }
        }
    }
}

// the reference's own formula for the combine's weight (q4_ref.cpp:946, std::exp): for the U(2) sigmoid check
inline float q4c_hc_combine_w_ref(float inject) {
    return 2.0f * (1.0f / (1.0f + std::exp(-inject)));
}
