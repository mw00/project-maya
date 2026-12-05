// Project Maya - qwen4moe
//
// gpu/q4k_moefast.h - fused routed-expert gate + up + SwiGLU in one launch for split gate/up expert tensors.
// Computes the exact same integer dots as two q4k_moevf_rows calls followed by q4_elem_swiglu, eliminating the
// second expert launch, the SwiGLU launch, and the intermediate gate/up DRAM round-trip.
//
#pragma once

#include "q4k_gemvf.h"

#include <cstdint>

#define Q4_MOEF_TYPES(X) X(IQ1_S) X(IQ1_M) X(IQ2_XXS) X(IQ2_XS) X(Q4_K)

inline bool q4g_moef_gu_supported(uint32_t type, uint64_t row_bytes) {
    if (!q4g_moevf_supported(type, row_bytes)) {
        return false;
    }
    switch (type) {
#define Q4_CASE(T) case q4::T_##T: return true;
        Q4_MOEF_TYPES(Q4_CASE)
#undef Q4_CASE
        default: return false;
    }
}

template <int NT, uint32_t TYPE, int P>
Q4_DEV void q4k_moevf_gu_swiglu(const q4_item & it, unsigned char * lds, const q4a_moevf & g, const q4_wdesc & up) {
    using D                = q4d<TYPE>;
    using Q                = q4fq<TYPE>;
    static_assert(NT == 256, "q4k_moevf_gu_swiglu: NT is 256");
    static_assert(Q::ok, "q4k_moevf_gu_swiglu: integer decoder required");
    const q4a_mm & a     = g.mm;
    const int      t     = it.by() / g.k_il;
    const int      ju    = it.by() - t * g.k_il;
    const int      r0    = 16 * it.bx();
    const int      n     = a.w.n_in;
    const int      n_out = a.w.n_out;
    if (r0 >= n_out || t >= a.T) {
        return;
    }
    const int      nrows = n_out - r0 < 16 ? n_out - r0 : 16;
    const uint64_t rb    = a.w.row_bytes;
    const int      n16   = (int) (((uint64_t) nrows * rb + 30u) / 16u);
    const int      rho   = q4_group16(it);
    const int      l     = q4_lane16(it);
    const bool     live  = rho < nrows;
    const int      nb    = n / 32;
    const int      xoff  = P * (n / 4);
    const int64_t  s0    = (int64_t) t * g.k0;
    const int      e     = g.sel[s0 + ju] >= 0 ? g.sel[s0 + ju] : 0;
    const uint8_t * bg   = q4d_expert(a.w, e);
    const uint8_t * bu   = q4d_expert(up, e);
    if (bg == nullptr || bu == nullptr) {
        return;
    }
    const float * xr = g.x + (int64_t) t * g.ldx;
    q4f_w4        pf[q4f_kmax];

    // pass 1: gate
    const uint8_t * bsg = bg + (uint64_t) r0 * rb;
    q4f_fetch<NT>(it, pf, bsg, rb, 1, (uint32_t) ((uint64_t) nrows * rb), n16);
    q4f_put<NT>(it, lds, pf, n16);
    q4_sync(it);
    float accg = 0.0f;
    if (live) {
        const uint8_t * rowl = lds + ((uintptr_t) bsg & 15u) + (uint64_t) rho * rb;
        for (int u = l; u < nb; u += 16) {
            const int e0 = 32 * u;
            int       c[8];
            float     sc[Q::NS];
            float     off = 0.0f;
            Q::run(rowl + (uint64_t) (e0 / D::QK) * (uint32_t) D::BYTES, e0 % D::QK, c, sc, off);
            const int *   q  = (const int *) xr + 8 * P * u;
            const float * ds = xr + xoff;
            const float   wv = q4f_unit_dot<Q, P>(c, sc, off, q, Q::OFF ? ds[nb + u] : 0.0f);
            accg             = q4_fma(ds[u], wv, accg);
        }
    }
    const float sg = q4_sum16(it, accg);

    // pass 2: up (overlaps fetch before barrier, reuses same lds)
    const uint8_t * bsu = bu + (uint64_t) r0 * rb;
    q4f_fetch<NT>(it, pf, bsu, rb, 1, (uint32_t) ((uint64_t) nrows * rb), n16);
    q4_sync(it);
    q4f_put<NT>(it, lds, pf, n16);
    q4_sync(it);
    float accu = 0.0f;
    if (live) {
        const uint8_t * rowl = lds + ((uintptr_t) bsu & 15u) + (uint64_t) rho * rb;
        for (int u = l; u < nb; u += 16) {
            const int e0 = 32 * u;
            int       c[8];
            float     sc[Q::NS];
            float     off = 0.0f;
            Q::run(rowl + (uint64_t) (e0 / D::QK) * (uint32_t) D::BYTES, e0 % D::QK, c, sc, off);
            const int *   q  = (const int *) xr + 8 * P * u;
            const float * ds = xr + xoff;
            const float   wv = q4f_unit_dot<Q, P>(c, sc, off, q, Q::OFF ? ds[nb + u] : 0.0f);
            accu             = q4_fma(ds[u], wv, accu);
        }
    }
    const float su = q4_sum16(it, accu);
    if (live && l == 0) {
        g.y[(s0 + ju) * g.ldy + r0 + rho] = q4x_silu(sg) * su;
    }
}

void q4g_moef_gu_swiglu(q4g_stream_t s, const q4a_moevf & g, const q4_wdesc & up, int prec);
void q4g_moef_check();
