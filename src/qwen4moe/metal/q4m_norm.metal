// Project Maya - qwen4moe
//
// q4m_norm.metal - the Metal entry points of RMSNorm (with its RoPE), the rotation alone (gpu/q4k_norm.h,
// docs/qwen4moe/GPU_DESIGN.md 4.4, 4.5), the elementwise kernels and the refusal-direction projection
// (gpu/q4k_elem.h, G5 and 4.15): the twins of gpu/q4g_norm.cu and gpu/q4g_elem.cu.

#include "q4_metal.h"  // first: the shared headers below need its limits
#include "../gpu/q4k_elem.h"
#include "../gpu/q4k_norm.h"
#include "q4m_args.h"

// One work-group of 256 threads a row (grid (rows)): the first 16-group sums the row's squares by the canonical
// order with direct loads (q4k_sumsq16: the bits of the staged sum), the scale goes through group-local memory, and
// every thread then stores values of the row (each value's arithmetic as q4k_norm_row's, rotation pairs included).
// q4k_norm leaves a row to one 16-group, which is latency-bound on an Apple GPU (a row of 2048 values: 80 us at 4
// rows, 5 us here). y may be x: the row's loads for the sum finish before the barrier, and each value is loaded
// before its own store.
constant constexpr int q4m_norm_row_nt = 256;

inline void q4m_norm_row_body(const q4_item & it, unsigned char * lds, const q4a_norm & a) {
    const int     r   = it.bx();
    const float * x   = a.x + (int64_t) r * a.ldx;
    float *       sc  = reinterpret_cast<float *>(lds);
    if (q4_group16(it) == 0) {
        const float ss = q4k_sumsq16(it, x, a.n);
        if (q4_lane16(it) == 0) {
            const float mean = ss / (float) a.n;
            sc[0]            = 1.0f / q4_sqrtf(mean + a.eps);
        }
    }
    q4_sync(it);
    const float   scale  = sc[0];
    const float * w      = a.w != nullptr ? a.w + (int64_t) (r % a.w_groups) * a.n : nullptr;
    const float * z      = a.z != nullptr ? a.z + (int64_t) r * a.ldz : nullptr;
    const float * rope   = a.rope != nullptr ? a.rope + (int64_t) (r / a.rope_rows_per) * a.rope_ld : nullptr;
    const int     n_half = rope != nullptr ? a.n_rot / 2 : 0;
    const bool    has_w  = w != nullptr;
    const bool    has_z  = z != nullptr;
    float *       y      = a.y + (int64_t) r * a.ldy;
    for (int i = it.tid(); i < n_half; i += q4m_norm_row_nt) {
        const q4k_norm_in a0 = q4k_norm_load(x, w, z, i, true);
        const q4k_norm_in a1 = q4k_norm_load(x, w, z, i + n_half, true);
        const float       c  = rope[2 * i];
        const float       s  = rope[2 * i + 1];
        const float       x0 = q4k_norm_apply(a0, scale, has_w, a.post, has_z);
        const float       x1 = q4k_norm_apply(a1, scale, has_w, a.post, has_z);
        y[i]                 = x0 * c - x1 * s;
        y[i + n_half]        = x0 * s + x1 * c;
    }
    for (int e = 2 * n_half + it.tid(); e < a.n; e += q4m_norm_row_nt) {
        y[e] = q4k_norm_apply(q4k_norm_load(x, w, z, e, true), scale, has_w, a.post, has_z);
    }
}
Q4M_ENTRY(q4m_norm_row, q4m_norm_row_nt, q4a_norm, q4m_norm_row_body)

// hc_combine, then the grouped norm of the rows it wrote, in one launch (q4m_hc_combine_norm, metal/q4m_launch.h):
// one work-group of 256 threads a row r = t * hc + s (grid (T * hc)). The row's combine with q4k_hc_combine's
// arithmetic (w = 2 * sigmoid(inject), then blk * w, then that plus res), a barrier of the work-group that makes its
// device writes visible to it, then q4m_norm_row_body over row r: the bits of the two launches, with one launch and
// one buffer barrier fewer. The launcher checks that row r of the norm is stream s of token t of the combine.
inline void q4m_hc_combine_norm_body(const q4_item & it, unsigned char * lds, const q4m_hc_norm_args & a) {
    const q4a_hc_combine & c   = a.c;
    const int64_t          r   = it.bx();
    const int64_t          t   = r / c.hc;
    const int64_t          s   = r - t * c.hc;
    const float            w   = 2.0f * q4x_sigmoid(c.inject[t * c.hc + s]);
    float *                res = c.res + t * c.ldr + s * c.n_embd;
    const float *          blk = c.blk + t * c.ldb;
    for (int i = it.tid(); i < c.n_embd; i += q4m_norm_row_nt) {
        const float b = blk[i] * w;
        res[i]        = b + res[i];
    }
    q4_sync(it);
    q4m_norm_row_body(it, lds, a.n);
}
Q4M_ENTRY(q4m_hc_combine_norm, q4m_norm_row_nt, q4m_hc_norm_args, q4m_hc_combine_norm_body)
Q4M_ENTRY(q4m_rope, q4k_norm_nt, q4a_rope, q4k_rope<q4k_norm_nt>)

#define Q4M_ELEM(O) Q4M_ENTRY(q4m_elem_##O, q4k_elem_nt, q4a_elem, q4k_elem<q4k_elem_nt, q4_elem_##O>)
Q4M_ELEM(copy)
Q4M_ELEM(scale)
Q4M_ELEM(add)
Q4M_ELEM(mul)
Q4M_ELEM(sigmoid)
Q4M_ELEM(silu)
Q4M_ELEM(mul_sigmoid)
Q4M_ELEM(swiglu)
#undef Q4M_ELEM

Q4M_ENTRY(q4m_steer, q4k_steer_nt, q4a_steer, q4k_steer<q4k_steer_nt>)
