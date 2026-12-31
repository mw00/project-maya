// Project Maya - Maya-Core
//
// gpu/q4k_gemvp.h - two or three independent fast GEMVs of the same activation rows in one launch. Every segment of
// the grid runs the unchanged q4k_gemvf body on its own projection and its own plan (q4f_plan_of); a segment only
// subtracts the work-group offset of the segments before it. Each output is bit for bit the separate q4g_gemv_fast
// call of that projection: the same plan, the same order of loads and sums inside a work-group.
//
// The schedule uses it for the shared expert's gate and up rows (same shape), the attention q / k / v projections
// (different row counts, one type) and the router with the shared gate's logit.
//
// What the halves must share: the weight type (one template instantiation), n_in, T and the activation rows (x, ldx).
// What they may differ in: n_out, ldy, y and therefore the whole plan (G, nck, staging, work-groups).
//
// The branch is work-group uniform, as are all early returns and barriers inside q4k_gemvf; the group-local memory is
// the largest of the halves' (each half addresses it through its own plan's offsets, so a smaller plan uses less of
// it).
//
#pragma once

#include "q4k_gemvf.h"

#include <cstdint>

// s0, s1: the work-group counts of the first and second projection; the third runs on the rest of the grid. With two
// projections s0 + s1 is the grid, so the third branch is never taken.
template <int NT, uint32_t TYPE, int TC, int P>
Q4_DEV void q4k_gemvm(const q4_item & it, unsigned char * lds, const q4a_gemvf & a, const q4a_gemvf & b,
                      const q4a_gemvf & c, int s0, int s1) {
    const int bx = it.bx();
    if (bx < s0) {
        q4k_gemvf<NT, TYPE, TC, P>(it, lds, a, 0);
    } else if (bx < s0 + s1) {
        q4k_gemvf<NT, TYPE, TC, P>(it, lds, b, s0);
    } else {
        q4k_gemvf<NT, TYPE, TC, P>(it, lds, c, s0 + s1);
    }
}

// Two or three plain projections of the same rows, all of a type the fast family has. Epilogues, gathered columns and
// tiled views stay the single-projection kernels' business.
inline bool q4g_mm_multi_supported(const q4a_mm * a, int n) {
    if (a == nullptr || n < 2 || n > 4) {
        return false;
    }
    const q4a_mm & f = a[0];
    if (!q4f_has(f.w.type) || f.w.n_in <= 0 || f.w.n_in % 32 != 0 || f.w.n_out <= 0 || f.T < 1 || f.T > 8 ||
        f.x == nullptr || f.y == nullptr || f.ldx <= 0 || f.ldy <= 0 || f.cols != nullptr || f.tiles != nullptr ||
        f.epi != q4_epi_none || f.col_scale != nullptr || f.y2 != nullptr) {
        return false;
    }
    for (int i = 1; i < n; ++i) {
        const q4a_mm & g = a[i];
        if (g.w.type != f.w.type || g.w.n_in != f.w.n_in || g.T != f.T || g.x != f.x || g.ldx != f.ldx ||
            g.w.n_out <= 0 || g.y == nullptr || g.ldy <= 0 || g.cols != nullptr || g.tiles != nullptr ||
            g.epi != q4_epi_none || g.col_scale != nullptr || g.y2 != nullptr) {
            return false;
        }
        for (int j = 0; j < i; ++j) {
            if (g.y == a[j].y) {
                return false;
            }
        }
    }
    return true;
}

// n: 2 or 3. Throws q4::error for a set the kernel cannot take.
void q4g_gemv_multi(q4g_stream_t s, const q4a_mm * a, int n, int prec, int scale_cu = 0);
void q4g_gemv_multi_check();  // at context creation (rule R4): every instance runs 256 threads
