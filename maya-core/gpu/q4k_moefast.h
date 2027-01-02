// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// gpu/q4k_moefast.h - fused routed-expert gate + up + SwiGLU in one launch for split gate/up expert tensors.
// Computes the exact same integer dots as two q4k_moevf_rows calls followed by q4_elem_swiglu, eliminating the
// second expert launch, the SwiGLU launch, and the intermediate gate/up DRAM round-trip.
//
#pragma once

#include "q4a_moe.h"
#include "q4k_gemvf.h"

#include <cstdint>

#define Q4_MOEF_TYPES(X) X(IQ1_S) X(IQ1_M) X(IQ2_XXS) X(IQ2_XS) X(Q4_K)

#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
#define Q4_MOEF_EXTRA_TYPES(X) X(IQ3_S) X(IQ3_XXS) X(IQ2_S)
#else
#define Q4_MOEF_EXTRA_TYPES(X)
#endif

// Wider-row quant types for the zero-LDS direct-read cu kernels (q4k_moevf_gu_swiglu_cu / q4k_moevf_down_cu).
#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
#define Q4_MOEF_WIDE_TYPES(X) X(IQ4_XS) X(IQ4_NL) X(Q5_K) X(Q6_K) X(Q8_0)
#else
#define Q4_MOEF_WIDE_TYPES(X)
#endif

inline bool q4g_moef_cu_align_ok(uint32_t type, uint64_t row_bytes) {
    if ((row_bytes & 1u) != 0u) {
        return false;
    }
    if ((type == q4::T_Q4_K || type == q4::T_IQ1_M || type == q4::T_IQ4_XS || type == q4::T_Q5_K) &&
        (row_bytes & 3u) != 0u) {
        return false;
    }
    return true;
}

inline bool q4g_moef_gu_supported(uint32_t type, uint64_t row_bytes, bool extra_iq = false) {
#if !defined(Q4_GPU_CUDA) && !defined(Q4_GPU_HIP)
    (void) extra_iq;
#endif
    if (!q4g_moevf_supported(type, row_bytes)) {
        return false;
    }
    switch (type) {
#define Q4_CASE(T) case q4::T_##T: return true;
        Q4_MOEF_TYPES(Q4_CASE)
#undef Q4_CASE
#define Q4_CASE(T) case q4::T_##T: return extra_iq;
        Q4_MOEF_EXTRA_TYPES(Q4_CASE)
#undef Q4_CASE
        default: return false;
    }
}

// Zero-LDS fused gate+up+SwiGLU support check (decoupled from the 16 KiB LDS staging budget q4f_budget).
inline bool q4g_moef_gu_cu_supported(uint32_t type, uint64_t row_bytes, bool extra_iq = false, bool wide = false) {
#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
    if (!q4f_has(type) || !q4g_moef_cu_align_ok(type, row_bytes)) {
        return false;
    }
    switch (type) {
#define Q4_CASE(T) case q4::T_##T: return true;
        Q4_MOEF_TYPES(Q4_CASE)
#undef Q4_CASE
#define Q4_CASE(T) case q4::T_##T: return extra_iq;
        Q4_MOEF_EXTRA_TYPES(Q4_CASE)
#undef Q4_CASE
#define Q4_CASE(T) case q4::T_##T: return wide;
        Q4_MOEF_WIDE_TYPES(Q4_CASE)
#undef Q4_CASE
        default: return false;
    }
#else
    (void) type;
    (void) row_bytes;
    (void) extra_iq;
    (void) wide;
    return false;
#endif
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
    const int      e     = g.sel[s0 + ju];
    if (e < 0) {
        return;
    }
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


#if defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)
constexpr int q4k_moef_gu_cu_nt   = 128;
constexpr int q4k_moef_down_cu_nt = 64;

template <int NT, uint32_t TYPE, int P>
Q4_DEV void q4k_moevf_gu_swiglu_cu(const q4_item & it, unsigned char * lds, const q4a_moevf & g, const q4_wdesc & up) {
    using D = q4d<TYPE>;
    using Q = q4fq<TYPE>;
    static_assert(NT == 128, "q4k_moevf_gu_swiglu_cu: NT is 128");
    static_assert(Q::ok, "q4k_moevf_gu_swiglu_cu: integer decoder required");
    (void) lds;
    const q4a_mm & a     = g.mm;
    const int      t     = it.by() / g.k_il;
    const int      ju    = it.by() - t * g.k_il;
    const int      rho   = q4_group16(it);
    const int      l     = q4_lane16(it);
    const int      r     = 8 * it.bx() + rho;
    const int      n     = a.w.n_in;
    const int      n_out = a.w.n_out;
    if (r >= n_out || t >= a.T) {
        return;
    }
    const int64_t   s0 = (int64_t) t * g.k0;
    const int       e  = g.sel[s0 + ju];
    if (e < 0) {
        return;
    }
    const uint8_t * bg = q4d_expert(a.w, e);
    const uint8_t * bu = q4d_expert(up, e);
    if (bg == nullptr || bu == nullptr) {
        return;
    }

    // H29a: Neighbor-token expert weight sharing across T=2..8 verify columns (bit-exact).
    // When multiple tokens in [0..a.T) route to the same expert e, only the earliest (t, ju) leader streams
    // rowg/rowu once from DRAM and computes all matching verify columns in registers; later duplicates exit early.
    if (a.T >= 2 && a.T <= 8) {
        for (int tp = 0; tp <= t; ++tp) {
            const int j_end = (tp == t) ? ju : g.k_il;
            const int64_t sp0 = (int64_t) tp * g.k0;
            for (int jp = 0; jp < j_end; ++jp) {
                const int ep = g.sel[sp0 + jp];
                if (ep == e) {
                    return;
                }
            }
        }
        int     m_tok[8];
        int64_t m_slot[8];
        int     n_match = 0;
        for (int tn = t; tn < a.T && n_match < 8; ++tn) {
            const int j_start = (tn == t) ? ju : 0;
            const int64_t sn0 = (int64_t) tn * g.k0;
            for (int jn = j_start; jn < g.k_il && n_match < 8; ++jn) {
                const int en = g.sel[sn0 + jn];
                if (en == e) {
                    m_tok[n_match]  = tn;
                    m_slot[n_match] = sn0 + jn;
                    ++n_match;
                }
            }
        }
        if (n_match >= 2) {
            const uint64_t  rb   = a.w.row_bytes;
            const uint8_t * rowg = bg + (uint64_t) r * rb;
            const uint8_t * rowu = bu + (uint64_t) r * rb;
            const int       nb   = n / 32;
            const int       xoff = P * (n / 4);
            float accg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float accu[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int u = l; u < nb; u += 16) {
                const int      e0   = 32 * u;
                const uint64_t boff = (uint64_t) (e0 / D::QK) * (uint32_t) D::BYTES;
                const int      i0   = e0 % D::QK;
                int            cg[8];
                float          scg[Q::NS];
                float          offg = 0.0f;
                Q::run(rowg + boff, i0, cg, scg, offg);

                int   cu[8];
                float scu[Q::NS];
                float offu = 0.0f;
                Q::run(rowu + boff, i0, cu, scu, offu);

                for (int m = 0; m < n_match; ++m) {
                    const float * xrm = g.x + (int64_t) m_tok[m] * g.ldx;
                    const float * dsm = xrm + xoff;
                    const int *   qpm = (const int *) xrm + 8 * P * u;
                    int           qv[8 * P];
                    Q4_UNROLL
                    for (int k = 0; k < 8 * P; ++k) {
                        qv[k] = qpm[k];
                    }
                    const float du  = dsm[u];
                    const float s_o = Q::OFF ? dsm[nb + u] : 0.0f;
                    accg[m] = q4_fma(du, q4f_unit_dot<Q, P>(cg, scg, offg, qv, s_o), accg[m]);
                    accu[m] = q4_fma(du, q4f_unit_dot<Q, P>(cu, scu, offu, qv, s_o), accu[m]);
                }
            }
            for (int m = 0; m < n_match; ++m) {
                const float sg = q4_sum16(it, accg[m]);
                const float su = q4_sum16(it, accu[m]);
                if (l == 0) {
                    g.y[m_slot[m] * g.ldy + r] = q4x_silu(sg) * su;
                }
            }
            return;
        }
    }
    const uint64_t  rb   = a.w.row_bytes;
    const uint8_t * rowg = bg + (uint64_t) r * rb;
    const uint8_t * rowu = bu + (uint64_t) r * rb;
    const float *   xr   = g.x + (int64_t) t * g.ldx;
    const int       nb   = n / 32;
    const int       xoff = P * (n / 4);
    const float *   ds   = xr + xoff;
    float           accg = 0.0f;
    float           accu = 0.0f;
    for (int u = l; u < nb; u += 16) {
        const int    e0  = 32 * u;
        const int *  qp  = (const int *) xr + 8 * P * u;
        int          qv[8 * P];
        Q4_UNROLL
        for (int k = 0; k < 8 * P; ++k) {
            qv[k] = qp[k];
        }
        const float  du  = ds[u];
        const float  s_o = Q::OFF ? ds[nb + u] : 0.0f;
        const uint64_t boff = (uint64_t) (e0 / D::QK) * (uint32_t) D::BYTES;
        const int      i0   = e0 % D::QK;
        int            cg[8];
        float          scg[Q::NS];
        float          offg = 0.0f;
        Q::run(rowg + boff, i0, cg, scg, offg);
        accg = q4_fma(du, q4f_unit_dot<Q, P>(cg, scg, offg, qv, s_o), accg);

        int   cu[8];
        float scu[Q::NS];
        float offu = 0.0f;
        Q::run(rowu + boff, i0, cu, scu, offu);
        accu = q4_fma(du, q4f_unit_dot<Q, P>(cu, scu, offu, qv, s_o), accu);
    }
    const float sg = q4_sum16(it, accg);
    const float su = q4_sum16(it, accu);
    if (l == 0) {
        g.y[(s0 + ju) * g.ldy + r] = q4x_silu(sg) * su;
    }
}

template <int NT, uint32_t TYPE, int P>
Q4_DEV void q4k_moevf_down_cu(const q4_item & it, unsigned char * lds, const q4a_moevf & g) {
    using D = q4d<TYPE>;
    using Q = q4fq<TYPE>;
    static_assert(NT == 64, "q4k_moevf_down_cu: NT is 64");
    static_assert(Q::ok, "q4k_moevf_down_cu: integer decoder required");
    (void) lds;
    const q4a_mm & a     = g.mm;
    const int      t     = it.by();
    const int      rho   = q4_group16(it);
    const int      l     = q4_lane16(it);
    const int      r     = 4 * it.bx() + rho;
    const int      n     = a.w.n_in;
    const int      n_out = a.w.n_out;
    if (r >= n_out || t >= a.T) {
        return;
    }
    const uint64_t rb   = a.w.row_bytes;
    const int      nb   = n / 32;
    const int      xoff = P * (n / 4);
    const int64_t  s0   = (int64_t) t * g.k0;
    float          v    = 0.0f;
#if defined(__CUDA_ARCH__)
    if constexpr (TYPE == q4::T_IQ2_XXS) {
        if (nb == 16 && g.k_il > 0) {
            const int      sb = l >> 3;
            const int      ib = l & 7;
            auto           load_iq2xxs = [&](int j, bool & has_b, uint16_t & dh, uint32_t & idx, uint32_t & aux) {
                const int       e    = g.sel[s0 + j];
                const uint8_t * base = (e >= 0) ? q4d_expert(a.w, e) : nullptr;
                has_b                = base != nullptr;
                if (has_b) {
                    const uint8_t * b  = base + (uint64_t) r * rb + (uint64_t) sb * 66u;
                    dh                 = (uint16_t) q4q_ld16(b);
                    const uint8_t * gp = b + 2 + 8 * ib;
                    idx                = q4q_ld32h(gp);
                    aux                = q4q_ld32h(gp + 4);
                }
            };
            bool     has_cur = false, has_nxt = false;
            uint16_t dh_cur = 0, dh_nxt = 0;
            uint32_t idx_cur = 0, aux_cur = 0, idx_nxt = 0, aux_nxt = 0;
            load_iq2xxs(0, has_cur, dh_cur, idx_cur, aux_cur);
            for (int j = 0; j < g.k_il; ++j) {
                if (j + 1 < g.k_il) {
                    load_iq2xxs(j + 1, has_nxt, dh_nxt, idx_nxt, aux_nxt);
                }
                const float wt = g.wts[(int64_t) t * g.lwt + j];
                if (!has_cur) {
                    if (g.lane != nullptr) {
                        v = q4_fma(wt, g.lane[(int64_t) (s0 + j) * g.ldlane + r], v);
                    }
                } else {
                    const float * xr = g.src + (int64_t) (s0 + j) * g.ldq;
                    const float * ds = xr + xoff;
                    float         sc[1];
                    sc[0] = q4_f16_to_f32(dh_cur) * (0.5f + (float) (aux_cur >> 28)) * 0.25f;
                    int c[8];
                    Q4_UNROLL
                    for (int k = 0; k < 4; ++k) {
                        const uint64_t grid  = __ldg(&mq::grids.twoRows256[(idx_cur >> (8 * k)) & 0xffu]);
                        const uint32_t s7    = (aux_cur >> (7 * k)) & 127u;
                        const uint32_t signs = s7 | (((uint32_t) __popc(s7) & 1u) << 7);
                        c[2 * k]             = (int) q4f_signed4((uint32_t) grid, signs);
                        c[2 * k + 1]         = (int) q4f_signed4((uint32_t) (grid >> 32), signs >> 4);
                    }
                    const int * q   = (const int *) xr + 8 * P * l;
                    const float wv  = q4f_unit_dot<Q, P>(c, sc, 0.0f, q, 0.0f);
                    const float acc = q4_fma(ds[l], wv, 0.0f);
                    const float s   = q4_sum16(it, acc);
                    v               = q4_fma(wt, s, v);
                }
                has_cur = has_nxt;
                dh_cur  = dh_nxt;
                idx_cur = idx_nxt;
                aux_cur = aux_nxt;
            }
            if (l == 0) {
                float o = v;
                if (g.sh != nullptr) {
                    o = o + g.sh[(int64_t) t * g.ldsh + r];
                }
                g.y[(int64_t) t * g.ldy + r] = o;
            }
            return;
        }
    }
#endif
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU) && defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint64_t s_g256_cu[TYPE == q4::T_IQ2_XXS ? 256 : 1];
    if constexpr (TYPE == q4::T_IQ2_XXS) {
        for (int i = it.tid(); i < 256; i += NT) {
            s_g256_cu[i] = mq::grids.twoRows256[i];
        }
        q4_sync(it);
    }
#endif
    for (int j = 0; j < g.k_il; ++j) {
        const int       e    = g.sel[s0 + j];
        const uint8_t * base = (e >= 0) ? q4d_expert(a.w, e) : nullptr;
        const float     wt   = g.wts[(int64_t) t * g.lwt + j];
        if (base == nullptr) {
            if (g.lane != nullptr) {
                v = q4_fma(wt, g.lane[(int64_t) (s0 + j) * g.ldlane + r], v);
            }
            continue;
        }
        const uint8_t * row = base + (uint64_t) r * rb;
        const float *   xr  = g.src + (int64_t) (s0 + j) * g.ldq;
        const float *   ds  = xr + xoff;
        float           acc = 0.0f;
        for (int u = l; u < nb; u += 16) {
            const int * q = (const int *) xr + 8 * P * u;
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU) && defined(__HIP_DEVICE_COMPILE__)
            if constexpr (TYPE == q4::T_IQ2_XXS) {
                const uint64_t sb_off = (uint64_t) (u >> 3) * 66u;
                const uint64_t g_off  = sb_off + 2u + (uint64_t) (u & 7) * 8u;
                const uint32_t idx    = q4f_ld32_u16_fast(row + g_off);
                const uint32_t aux    = q4f_ld32_u16_fast(row + g_off + 4u);
                const float    sc0    = q4f_h16(row + sb_off) * (0.5f + (float) (aux >> 28)) * 0.25f;
                int            c[8];
                Q4_UNROLL
                for (int li = 0; li < 4; ++li) {
                    const uint64_t grid  = s_g256_cu[(idx >> (8 * li)) & 0xffu];
                    const uint32_t s7    = (aux >> (7 * li)) & 127u;
                    const uint32_t signs = s7 | (((uint32_t) __builtin_popcount(s7) & 1u) << 7);
                    c[2 * li]            = (int) q4f_signed4((uint32_t) grid, signs);
                    c[2 * li + 1]        = (int) q4f_signed4((uint32_t) (grid >> 32), signs >> 4);
                }
                float       sc[1] = {sc0};
                const float wv    = q4f_unit_dot<Q, P>(c, sc, 0.0f, q, 0.0f);
                acc               = q4_fma(ds[u], wv, acc);
                continue;
            }
#endif
            const int e0 = 32 * u;
            int       c[8];
            float     sc[Q::NS];
            float     off = 0.0f;
            Q::run(row + (uint64_t) (e0 / D::QK) * (uint32_t) D::BYTES, e0 % D::QK, c, sc, off);
            const float wv = q4f_unit_dot<Q, P>(c, sc, off, q, Q::OFF ? ds[nb + u] : 0.0f);
            acc            = q4_fma(ds[u], wv, acc);
        }
        const float s = q4_sum16(it, acc);
        v             = q4_fma(wt, s, v);
    }
    if (l == 0) {
        float o = v;
        if (g.sh != nullptr) {
            o = o + g.sh[(int64_t) t * g.ldsh + r];
        }
        g.y[(int64_t) t * g.ldy + r] = o;
    }
}

// 2-row-per-group direct MoE down projection for top-k > 8 (8 rows/WG at NT = 64, 16 lanes/group).
// Keeps 1 expert at a time per WG (maximizing DRAM row-buffer and L2 locality across T = 1..16 with zero
// inter-group reduction barriers) while doubling activation reuse and memory-level parallelism over down_cu.
// Exact 0..k_il-1 slot accumulation order -> 100% bit-identical to q4k_moevf_down_cu.
template <int NT, uint32_t TYPE, int P>
Q4_DEV void q4k_moevf_down_cu_r2(const q4_item & it, unsigned char * lds, const q4a_moevf & g) {
    using D = q4d<TYPE>;
    using Q = q4fq<TYPE>;
    static_assert(NT == 64, "q4k_moevf_down_cu_r2: NT is 64");
    static_assert(Q::ok, "q4k_moevf_down_cu_r2: integer decoder required");
    (void) lds;
    const q4a_mm & a     = g.mm;
    const int      t     = it.by();
    const int      rho   = q4_group16(it);
    const int      l     = q4_lane16(it);
    const int      r0    = 8 * it.bx() + 2 * rho;
    const int      r1    = r0 + 1;
    const int      n     = a.w.n_in;
    const int      n_out = a.w.n_out;
    const bool     has0  = (r0 < n_out && t < a.T);
    const bool     has1  = (r1 < n_out && t < a.T);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU) && defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint64_t s_g256_r2[TYPE == q4::T_IQ2_XXS ? 256 : 1];
    __shared__ uint64_t s_g1024_r2[TYPE == q4::T_IQ2_S ? 1024 : 1];
    __shared__ uint32_t s_g3_r2[TYPE == q4::T_IQ3_XXS ? 256 : 1];
    __shared__ uint32_t s_g3_512_r2[TYPE == q4::T_IQ3_S ? 512 : 1];
    if constexpr (TYPE == q4::T_IQ2_XXS) {
        for (int i = it.tid(); i < 256; i += NT) s_g256_r2[i] = mq::grids.twoRows256[i];
        q4_sync(it);
    } else if constexpr (TYPE == q4::T_IQ2_S) {
        for (int i = it.tid(); i < 1024; i += NT) s_g1024_r2[i] = mq::grids.twoRows1024[i];
        q4_sync(it);
    } else if constexpr (TYPE == q4::T_IQ3_XXS) {
        for (int i = it.tid(); i < 256; i += NT) s_g3_r2[i] = mq::grids.threeRows256[i];
        q4_sync(it);
    } else if constexpr (TYPE == q4::T_IQ3_S) {
        for (int i = it.tid(); i < 512; i += NT) s_g3_512_r2[i] = mq::grids.threeRows512[i];
        q4_sync(it);
    }
#endif
    if (!has0) return;

    const uint64_t rb   = a.w.row_bytes;
    const int      nb   = n / 32;
    const int      xoff = P * (n / 4);
    const int64_t  s0   = (int64_t) t * g.k0;
    float          v0   = 0.0f;
    float          v1   = 0.0f;

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU) && defined(__HIP_DEVICE_COMPILE__)
    if constexpr (TYPE == q4::T_IQ2_XXS) {
        if (nb == 16 && g.k_il > 0) {
            const uint64_t sb_off = (uint64_t) (l >> 3) * 66u;
            const uint64_t g_off  = sb_off + 2u + (uint64_t) (l & 7) * 8u;
            auto load_exp = [&](int j, bool & has_b, uint64_t & w0, uint16_t & dh0, uint64_t & w1, uint16_t & dh1) {
                const int       e    = g.sel[s0 + j];
                const uint8_t * base = (e >= 0) ? q4d_expert(a.w, e) : nullptr;
                has_b                = (base != nullptr);
                if (has_b) {
                    const uint8_t * row0 = base + (uint64_t) r0 * rb;
                    const uint8_t * row1 = has1 ? (row0 + rb) : row0;
                    w0  = q4f_gld64_u16(row0 + g_off);
                    dh0 = q4f_gld16_u16(row0 + sb_off);
                    w1  = q4f_gld64_u16(row1 + g_off);
                    dh1 = q4f_gld16_u16(row1 + sb_off);
                }
            };
            bool     has_cur = false, has_nxt = false;
            uint64_t w0_cur = 0, w1_cur = 0, w0_nxt = 0, w1_nxt = 0;
            uint16_t dh0_cur = 0, dh1_cur = 0, dh0_nxt = 0, dh1_nxt = 0;
            load_exp(0, has_cur, w0_cur, dh0_cur, w1_cur, dh1_cur);
            for (int j = 0; j < g.k_il; ++j) {
                if (j + 1 < g.k_il) {
                    load_exp(j + 1, has_nxt, w0_nxt, dh0_nxt, w1_nxt, dh1_nxt);
                }
                const float wt = g.wts[(int64_t) t * g.lwt + j];
                if (!has_cur) {
                    if (g.lane != nullptr) {
                        v0 = q4_fma(wt, g.lane[(int64_t) (s0 + j) * g.ldlane + r0], v0);
                        if (has1) v1 = q4_fma(wt, g.lane[(int64_t) (s0 + j) * g.ldlane + r1], v1);
                    }
                } else {
                    const float * const xr = g.src + (int64_t) (s0 + j) * g.ldq;
                    const float         du = xr[xoff + l];
                    const int * const   q  = (const int *) xr + 8 * P * l;
                    const q4f_w4        qha = q4f_ld16(q);
                    const q4f_w4        qhb = q4f_ld16(q + 4);
                    const int           qh[8] = {(int) qha.v[0], (int) qha.v[1], (int) qha.v[2], (int) qha.v[3],
                                                 (int) qhb.v[0], (int) qhb.v[1], (int) qhb.v[2], (int) qhb.v[3]};
                    int ql[8];
                    if constexpr (P == 2) {
                        const q4f_w4 qla = q4f_ld16(q + 8);
                        const q4f_w4 qlb = q4f_ld16(q + 12);
                        ql[0] = (int) qla.v[0]; ql[1] = (int) qla.v[1]; ql[2] = (int) qla.v[2]; ql[3] = (int) qla.v[3];
                        ql[4] = (int) qlb.v[0]; ql[5] = (int) qlb.v[1]; ql[6] = (int) qlb.v[2]; ql[7] = (int) qlb.v[3];
                    }
                    auto dot_iq2xxs_p = [&](uint64_t w64, uint16_t dh) -> float {
                        const uint32_t idx = (uint32_t) w64;
                        const uint32_t aux = (uint32_t) (w64 >> 32);
                        const float    sc0 = q4_f16_to_f32(dh) * (0.5f + (float) (aux >> 28)) * 0.25f;
                        int            ih  = 0, il = 0;
                        Q4_UNROLL
                        for (int li = 0; li < 4; ++li) {
                            const uint64_t grid  = s_g256_r2[(idx >> (8 * li)) & 0xffu];
                            const uint32_t s7    = (aux >> (7 * li)) & 127u;
                            const uint32_t signs = s7 | (((uint32_t) __builtin_popcount(s7) & 1u) << 7);
                            const int      c0    = (int) q4f_signed4((uint32_t) grid, signs);
                            const int      c1    = (int) q4f_signed4((uint32_t) (grid >> 32), signs >> 4);
                            ih = q4_dp4a(c0, qh[2 * li], ih);
                            ih = q4_dp4a(c1, qh[2 * li + 1], ih);
                            if constexpr (P == 2) {
                                il = q4_dp4a(c0, ql[2 * li], il);
                                il = q4_dp4a(c1, ql[2 * li + 1], il);
                            }
                        }
                        if constexpr (P == 2) ih = 254 * ih + il;
                        return sc0 * (float) ih;
                    };
                    const float acc0 = du * dot_iq2xxs_p(w0_cur, dh0_cur);
                    const float acc1 = du * dot_iq2xxs_p(w1_cur, dh1_cur);
                    v0 = q4_fma(wt, q4_sum16(it, acc0), v0);
                    if (has1) v1 = q4_fma(wt, q4_sum16(it, acc1), v1);
                }
                has_cur = has_nxt;
                w0_cur  = w0_nxt;
                dh0_cur = dh0_nxt;
                w1_cur  = w1_nxt;
                dh1_cur = dh1_nxt;
            }
            if (l == 0) {
                float o0 = v0;
                if (g.sh != nullptr) o0 = o0 + g.sh[(int64_t) t * g.ldsh + r0];
                g.y[(int64_t) t * g.ldy + r0] = o0;
                if (has1) {
                    float o1 = v1;
                    if (g.sh != nullptr) o1 = o1 + g.sh[(int64_t) t * g.ldsh + r1];
                    g.y[(int64_t) t * g.ldy + r1] = o1;
                }
            }
            return;
        }
    }
#endif

    for (int j = 0; j < g.k_il; ++j) {
        const int       e    = g.sel[s0 + j];
        const uint8_t * base = (e >= 0) ? q4d_expert(a.w, e) : nullptr;
        const float     wt   = g.wts[(int64_t) t * g.lwt + j];
        if (base == nullptr) {
            if (g.lane != nullptr) {
                v0 = q4_fma(wt, g.lane[(int64_t) (s0 + j) * g.ldlane + r0], v0);
                if (has1) v1 = q4_fma(wt, g.lane[(int64_t) (s0 + j) * g.ldlane + r1], v1);
            }
            continue;
        }
        const uint8_t * const row0 = base + (uint64_t) r0 * rb;
        const uint8_t * const row1 = has1 ? (row0 + rb) : row0;
        const float * const   xr   = g.src + (int64_t) (s0 + j) * g.ldq;
        const float * const   ds   = xr + xoff;
        float                 acc0 = 0.0f;
        float                 acc1 = 0.0f;
        for (int u = l; u < nb; u += 16) {
            const int * const q  = (const int *) xr + 8 * P * u;
            const float       du = ds[u];
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU) && defined(__HIP_DEVICE_COMPILE__)
            if constexpr (TYPE == q4::T_IQ2_XXS) {
                const uint64_t sb_off = (uint64_t) (u >> 3) * 66u;
                const uint64_t g_off  = sb_off + 2u + (uint64_t) (u & 7) * 8u;
                const uint64_t w0     = q4f_gld64_u16(row0 + g_off);
                const float    d0     = q4f_h16(row0 + sb_off);
                const uint64_t w1     = q4f_gld64_u16(row1 + g_off);
                const float    d1     = q4f_h16(row1 + sb_off);
                const q4f_w4   qh0    = q4f_ld16(q);
                const q4f_w4   qh1    = q4f_ld16(q + 4);
                const int      qh[8]  = {(int) qh0.v[0], (int) qh0.v[1], (int) qh0.v[2], (int) qh0.v[3],
                                         (int) qh1.v[0], (int) qh1.v[1], (int) qh1.v[2], (int) qh1.v[3]};
                int ql[8];
                if constexpr (P == 2) {
                    const q4f_w4 ql0 = q4f_ld16(q + 8);
                    const q4f_w4 ql1 = q4f_ld16(q + 12);
                    ql[0] = (int) ql0.v[0]; ql[1] = (int) ql0.v[1]; ql[2] = (int) ql0.v[2]; ql[3] = (int) ql0.v[3];
                    ql[4] = (int) ql1.v[0]; ql[5] = (int) ql1.v[1]; ql[6] = (int) ql1.v[2]; ql[7] = (int) ql1.v[3];
                }
                auto dot_iq2xxs = [&](uint64_t w64, float d_w) -> float {
                    const uint32_t idx = (uint32_t) w64;
                    const uint32_t aux = (uint32_t) (w64 >> 32);
                    const float    sc0 = d_w * (0.5f + (float) (aux >> 28)) * 0.25f;
                    int            ih  = 0, il = 0;
                    Q4_UNROLL
                    for (int li = 0; li < 4; ++li) {
                        const uint64_t grid  = s_g256_r2[(idx >> (8 * li)) & 0xffu];
                        const uint32_t s7    = (aux >> (7 * li)) & 127u;
                        const uint32_t signs = s7 | (((uint32_t) __builtin_popcount(s7) & 1u) << 7);
                        const int      c0    = (int) q4f_signed4((uint32_t) grid, signs);
                        const int      c1    = (int) q4f_signed4((uint32_t) (grid >> 32), signs >> 4);
                        ih = q4_dp4a(c0, qh[2 * li], ih);
                        ih = q4_dp4a(c1, qh[2 * li + 1], ih);
                        if constexpr (P == 2) {
                            il = q4_dp4a(c0, ql[2 * li], il);
                            il = q4_dp4a(c1, ql[2 * li + 1], il);
                        }
                    }
                    if constexpr (P == 2) ih = 254 * ih + il;
                    return sc0 * (float) ih;
                };
                acc0 = q4_fma(du, dot_iq2xxs(w0, d0), acc0);
                acc1 = q4_fma(du, dot_iq2xxs(w1, d1), acc1);
                continue;
            } else if constexpr (TYPE == q4::T_IQ2_S) {
                const uint64_t sb_off = (uint64_t) (u >> 3) * 82u;
                const int      ib     = u & 7;
                const uint8_t * b0    = row0 + sb_off;
                const uint8_t * b1    = row1 + sb_off;
                const float    d0     = q4f_h16(b0);
                const uint32_t idx0   = q4f_ld32_u16_fast(b0 + 2 + 4 * ib);
                const uint32_t sg0    = q4f_ld32_u16_fast(b0 + 34 + 4 * ib);
                const uint32_t qh0w   = b0[66 + ib];
                const uint32_t s0w    = b0[74 + ib];
                const float    d1     = q4f_h16(b1);
                const uint32_t idx1   = q4f_ld32_u16_fast(b1 + 2 + 4 * ib);
                const uint32_t sg1    = q4f_ld32_u16_fast(b1 + 34 + 4 * ib);
                const uint32_t qh1w   = b1[66 + ib];
                const uint32_t s1w    = b1[74 + ib];
                const q4f_w4   qha    = q4f_ld16(q);
                const q4f_w4   qhb    = q4f_ld16(q + 4);
                const int      qh[8]  = {(int) qha.v[0], (int) qha.v[1], (int) qha.v[2], (int) qha.v[3],
                                         (int) qhb.v[0], (int) qhb.v[1], (int) qhb.v[2], (int) qhb.v[3]};
                int ql[8];
                if constexpr (P == 2) {
                    const q4f_w4 qla = q4f_ld16(q + 8);
                    const q4f_w4 qlb = q4f_ld16(q + 12);
                    ql[0] = (int) qla.v[0]; ql[1] = (int) qla.v[1]; ql[2] = (int) qla.v[2]; ql[3] = (int) qla.v[3];
                    ql[4] = (int) qlb.v[0]; ql[5] = (int) qlb.v[1]; ql[6] = (int) qlb.v[2]; ql[7] = (int) qlb.v[3];
                }
                auto dot_iq2s = [&](float dw, uint32_t idx, uint32_t sg, uint32_t qhw, uint32_t sw) -> float {
                    const float sc0 = dw * (0.5f + (float) (sw & 15u)) * 0.25f;
                    const float sc1 = dw * (0.5f + (float) (sw >> 4)) * 0.25f;
                    int i0h = 0, i1h = 0, i0l = 0, i1l = 0;
                    Q4_UNROLL
                    for (int li = 0; li < 2; ++li) {
                        const uint64_t g0  = s_g1024_r2[((idx >> (8 * li)) & 0xffu) | ((qhw << (8 - 2 * li)) & 0x300u)];
                        const uint32_t s0_ = (sg >> (8 * li)) & 0xffu;
                        const int      c0  = (int) q4f_signed4((uint32_t) g0, s0_);
                        const int      c1  = (int) q4f_signed4((uint32_t) (g0 >> 32), s0_ >> 4);
                        i0h = q4_dp4a(c0, qh[2 * li], i0h);
                        i0h = q4_dp4a(c1, qh[2 * li + 1], i0h);
                        if constexpr (P == 2) {
                            i0l = q4_dp4a(c0, ql[2 * li], i0l);
                            i0l = q4_dp4a(c1, ql[2 * li + 1], i0l);
                        }
                    }
                    Q4_UNROLL
                    for (int li = 2; li < 4; ++li) {
                        const uint64_t g1  = s_g1024_r2[((idx >> (8 * li)) & 0xffu) | ((qhw << (8 - 2 * li)) & 0x300u)];
                        const uint32_t s1_ = (sg >> (8 * li)) & 0xffu;
                        const int      c0  = (int) q4f_signed4((uint32_t) g1, s1_);
                        const int      c1  = (int) q4f_signed4((uint32_t) (g1 >> 32), s1_ >> 4);
                        i1h = q4_dp4a(c0, qh[2 * li], i1h);
                        i1h = q4_dp4a(c1, qh[2 * li + 1], i1h);
                        if constexpr (P == 2) {
                            i1l = q4_dp4a(c0, ql[2 * li], i1l);
                            i1l = q4_dp4a(c1, ql[2 * li + 1], i1l);
                        }
                    }
                    if constexpr (P == 2) {
                        i0h = 254 * i0h + i0l;
                        i1h = 254 * i1h + i1l;
                    }
                    return q4_fma(sc1, (float) i1h, sc0 * (float) i0h);
                };
                acc0 = q4_fma(du, dot_iq2s(d0, idx0, sg0, qh0w, s0w), acc0);
                acc1 = q4_fma(du, dot_iq2s(d1, idx1, sg1, qh1w, s1w), acc1);
                continue;
            } else if constexpr (TYPE == q4::T_IQ3_XXS) {
                const uint64_t sb_off = (uint64_t) (u >> 3) * 98u;
                const int      ib     = u & 7;
                const uint8_t * b0    = row0 + sb_off;
                const uint8_t * b1    = row1 + sb_off;
                const float    d0     = q4f_h16(b0);
                const uint64_t q64_0  = q4f_gld64_u16(b0 + 2 + 8 * ib);
                const uint32_t aux0   = q4f_ld32_u16_fast(b0 + 66 + 4 * ib);
                const float    d1     = q4f_h16(b1);
                const uint64_t q64_1  = q4f_gld64_u16(b1 + 2 + 8 * ib);
                const uint32_t aux1   = q4f_ld32_u16_fast(b1 + 66 + 4 * ib);
                const q4f_w4   qha    = q4f_ld16(q);
                const q4f_w4   qhb    = q4f_ld16(q + 4);
                const int      qh[8]  = {(int) qha.v[0], (int) qha.v[1], (int) qha.v[2], (int) qha.v[3],
                                         (int) qhb.v[0], (int) qhb.v[1], (int) qhb.v[2], (int) qhb.v[3]};
                int ql[8];
                if constexpr (P == 2) {
                    const q4f_w4 qla = q4f_ld16(q + 8);
                    const q4f_w4 qlb = q4f_ld16(q + 12);
                    ql[0] = (int) qla.v[0]; ql[1] = (int) qla.v[1]; ql[2] = (int) qla.v[2]; ql[3] = (int) qla.v[3];
                    ql[4] = (int) qlb.v[0]; ql[5] = (int) qlb.v[1]; ql[6] = (int) qlb.v[2]; ql[7] = (int) qlb.v[3];
                }
                auto dot_iq3xxs = [&](float dw, uint64_t q64, uint32_t aux) -> float {
                    const float    sc0 = dw * (0.5f + (float) (aux >> 28)) * 0.5f;
                    const uint32_t q0w = (uint32_t) q64;
                    const uint32_t q1w = (uint32_t) (q64 >> 32);
                    int            ih  = 0, il = 0;
                    Q4_UNROLL
                    for (int li = 0; li < 4; ++li) {
                        const uint32_t s7    = (aux >> (7 * li)) & 127u;
                        const uint32_t signs = s7 | (((uint32_t) __builtin_popcount(s7) & 1u) << 7);
                        const uint32_t qw    = li < 2 ? q0w : q1w;
                        const int      sh    = 16 * (li & 1);
                        const int      c0    = (int) q4f_signed4(s_g3_r2[(qw >> sh) & 0xffu], signs);
                        const int      c1    = (int) q4f_signed4(s_g3_r2[(qw >> (sh + 8)) & 0xffu], signs >> 4);
                        ih = q4_dp4a(c0, qh[2 * li], ih);
                        ih = q4_dp4a(c1, qh[2 * li + 1], ih);
                        if constexpr (P == 2) {
                            il = q4_dp4a(c0, ql[2 * li], il);
                            il = q4_dp4a(c1, ql[2 * li + 1], il);
                        }
                    }
                    if constexpr (P == 2) ih = 254 * ih + il;
                    return sc0 * (float) ih;
                };
                acc0 = q4_fma(du, dot_iq3xxs(d0, q64_0, aux0), acc0);
                acc1 = q4_fma(du, dot_iq3xxs(d1, q64_1, aux1), acc1);
                continue;
            } else if constexpr (TYPE == q4::T_IQ3_S) {
                const uint64_t sb_off = (uint64_t) (u >> 3) * 110u;
                const int      ib     = u & 7;
                const int      pp     = ib >> 1;
                const int      tt     = ib & 1;
                const uint8_t * b0    = row0 + sb_off;
                const uint8_t * b1    = row1 + sb_off;
                const float    sc0    = q4f_h16(b0) * (float) (int) (1u + 2u * (((uint32_t) b0[106 + pp] >> (4 * tt)) & 15u));
                const uint64_t q64_0  = q4f_gld64_u16(b0 + 2 + 8 * ib);
                const uint32_t hb0    = b0[66 + ib];
                const uint32_t sg0    = q4f_ld32_u16_fast(b0 + 74 + 4 * ib);
                const float    sc1    = q4f_h16(b1) * (float) (int) (1u + 2u * (((uint32_t) b1[106 + pp] >> (4 * tt)) & 15u));
                const uint64_t q64_1  = q4f_gld64_u16(b1 + 2 + 8 * ib);
                const uint32_t hb1    = b1[66 + ib];
                const uint32_t sg1    = q4f_ld32_u16_fast(b1 + 74 + 4 * ib);
                const q4f_w4   qha    = q4f_ld16(q);
                const q4f_w4   qhb    = q4f_ld16(q + 4);
                const int      qh[8]  = {(int) qha.v[0], (int) qha.v[1], (int) qha.v[2], (int) qha.v[3],
                                         (int) qhb.v[0], (int) qhb.v[1], (int) qhb.v[2], (int) qhb.v[3]};
                int ql[8];
                if constexpr (P == 2) {
                    const q4f_w4 qla = q4f_ld16(q + 8);
                    const q4f_w4 qlb = q4f_ld16(q + 12);
                    ql[0] = (int) qla.v[0]; ql[1] = (int) qla.v[1]; ql[2] = (int) qla.v[2]; ql[3] = (int) qla.v[3];
                    ql[4] = (int) qlb.v[0]; ql[5] = (int) qlb.v[1]; ql[6] = (int) qlb.v[2]; ql[7] = (int) qlb.v[3];
                }
                auto dot_iq3s = [&](float scw, uint64_t q64, uint32_t hb, uint32_t sg) -> float {
                    const uint32_t q0w = (uint32_t) q64;
                    const uint32_t q1w = (uint32_t) (q64 >> 32);
                    int            ih  = 0, il = 0;
                    Q4_UNROLL
                    for (int li = 0; li < 4; ++li) {
                        const uint32_t qw  = li < 2 ? q0w : q1w;
                        const int      sh  = 16 * (li & 1);
                        const uint32_t sgn = (sg >> (8 * li)) & 0xffu;
                        const uint32_t i0g = ((qw >> sh) & 0xffu) | ((hb << (8 - 2 * li)) & 256u);
                        const uint32_t i1g = ((qw >> (sh + 8)) & 0xffu) | ((hb << (7 - 2 * li)) & 256u);
                        const int      c0  = (int) q4f_signed4(s_g3_512_r2[i0g], sgn);
                        const int      c1  = (int) q4f_signed4(s_g3_512_r2[i1g], sgn >> 4);
                        ih = q4_dp4a(c0, qh[2 * li], ih);
                        ih = q4_dp4a(c1, qh[2 * li + 1], ih);
                        if constexpr (P == 2) {
                            il = q4_dp4a(c0, ql[2 * li], il);
                            il = q4_dp4a(c1, ql[2 * li + 1], il);
                        }
                    }
                    if constexpr (P == 2) ih = 254 * ih + il;
                    return scw * (float) ih;
                };
                acc0 = q4_fma(du, dot_iq3s(sc0, q64_0, hb0, sg0), acc0);
                acc1 = q4_fma(du, dot_iq3s(sc1, q64_1, hb1, sg1), acc1);
                continue;
            } else if constexpr (TYPE == q4::T_Q4_K) {
                const uint64_t sb_off = (uint64_t) (u >> 3) * 144u;
                const int      jb     = u & 7;
                const int      sh     = (jb & 1) << 2;
                const uint64_t qoff   = 16u + 32u * (uint64_t) (jb >> 1);
                const uint8_t * b0    = row0 + sb_off;
                const uint8_t * b1    = row1 + sb_off;
                int s0i, mn0i, s1i, mn1i;
                q4d_k4_scale_min(b0 + 4, jb, s0i, mn0i);
                const float    sc0  = q4f_h16(b0) * (float) s0i;
                const float    off0 = -(q4f_h16(b0 + 2) * (float) mn0i);
                const uint64_t q0a  = q4f_gld64_u16(b0 + qoff);
                const uint64_t q0b  = q4f_gld64_u16(b0 + qoff + 8u);
                const uint64_t q0c  = q4f_gld64_u16(b0 + qoff + 16u);
                const uint64_t q0d  = q4f_gld64_u16(b0 + qoff + 24u);
                q4d_k4_scale_min(b1 + 4, jb, s1i, mn1i);
                const float    sc1  = q4f_h16(b1) * (float) s1i;
                const float    off1 = -(q4f_h16(b1 + 2) * (float) mn1i);
                const uint64_t q1a  = q4f_gld64_u16(b1 + qoff);
                const uint64_t q1b  = q4f_gld64_u16(b1 + qoff + 8u);
                const uint64_t q1c  = q4f_gld64_u16(b1 + qoff + 16u);
                const uint64_t q1d  = q4f_gld64_u16(b1 + qoff + 24u);
                const float    su   = ds[nb + u];
                const q4f_w4   qha  = q4f_ld16(q);
                const q4f_w4   qhb  = q4f_ld16(q + 4);
                const int      qh[8] = {(int) qha.v[0], (int) qha.v[1], (int) qha.v[2], (int) qha.v[3],
                                        (int) qhb.v[0], (int) qhb.v[1], (int) qhb.v[2], (int) qhb.v[3]};
                int ql[8];
                if constexpr (P == 2) {
                    const q4f_w4 qla = q4f_ld16(q + 8);
                    const q4f_w4 qlb = q4f_ld16(q + 12);
                    ql[0] = (int) qla.v[0]; ql[1] = (int) qla.v[1]; ql[2] = (int) qla.v[2]; ql[3] = (int) qla.v[3];
                    ql[4] = (int) qlb.v[0]; ql[5] = (int) qlb.v[1]; ql[6] = (int) qlb.v[2]; ql[7] = (int) qlb.v[3];
                }
                auto dot_q4k = [&](uint64_t wa, uint64_t wb, uint64_t wc, uint64_t wd, float scw, float offw) -> float {
                    const uint32_t ws[8] = {(uint32_t) wa, (uint32_t) (wa >> 32), (uint32_t) wb, (uint32_t) (wb >> 32),
                                            (uint32_t) wc, (uint32_t) (wc >> 32), (uint32_t) wd, (uint32_t) (wd >> 32)};
                    int ih = 0, il = 0;
                    Q4_UNROLL
                    for (int m = 0; m < 8; ++m) {
                        const int c = (int) ((ws[m] >> sh) & 0x0f0f0f0fu);
                        ih = q4_dp4a(c, qh[m], ih);
                        if constexpr (P == 2) {
                            il = q4_dp4a(c, ql[m], il);
                        }
                    }
                    if constexpr (P == 2) ih = 254 * ih + il;
                    return q4_fma(offw, su, scw * (float) ih);
                };
                acc0 = q4_fma(du, dot_q4k(q0a, q0b, q0c, q0d, sc0, off0), acc0);
                acc1 = q4_fma(du, dot_q4k(q1a, q1b, q1c, q1d, sc1, off1), acc1);
                continue;
            }
#endif
            const int      e0   = 32 * u;
            const uint64_t boff = (uint64_t) (e0 / D::QK) * (uint32_t) D::BYTES;
            const int      i0   = e0 % D::QK;
            const float    su   = Q::OFF ? ds[nb + u] : 0.0f;
            {
                int   c[8];
                float sc[Q::NS];
                float off = 0.0f;
                Q::run(row0 + boff, i0, c, sc, off);
                acc0 = q4_fma(du, q4f_unit_dot<Q, P>(c, sc, off, q, su), acc0);
            }
            if (has1) {
                int   c[8];
                float sc[Q::NS];
                float off = 0.0f;
                Q::run(row1 + boff, i0, c, sc, off);
                acc1 = q4_fma(du, q4f_unit_dot<Q, P>(c, sc, off, q, su), acc1);
            }
        }
        const float s0v = q4_sum16(it, acc0);
        v0              = q4_fma(wt, s0v, v0);
        if (has1) {
            const float s1v = q4_sum16(it, acc1);
            v1              = q4_fma(wt, s1v, v1);
        }
    }
    if (l == 0) {
        float o0 = v0;
        if (g.sh != nullptr) o0 = o0 + g.sh[(int64_t) t * g.ldsh + r0];
        g.y[(int64_t) t * g.ldy + r0] = o0;
        if (has1) {
            float o1 = v1;
            if (g.sh != nullptr) o1 = o1 + g.sh[(int64_t) t * g.ldsh + r1];
            g.y[(int64_t) t * g.ldy + r1] = o1;
        }
    }
}

// Parallel-expert MoE down projection ((NT/16) x 16-lane groups, 1 group per active expert).
// Supports NT = 64 (2 <= k_il <= 4) and NT = 128 (5 <= k_il <= 8).
// HIP processes 4 rows/CTA (R_CTA=4) to amortize LDS LUT + quantized-activation loads 4x and raise MLP.
// Threads 0..R_CTA-1 accumulate sm[rr*k_il + 0..k_il-1] in exact jj = 0..k_il-1 order (bit-identical to q4k_moevf_down_cu).
template <int NT, uint32_t TYPE, int P>
Q4_DEV void q4k_moevf_down_k8(const q4_item & it, unsigned char * lds, const q4a_moevf & g) {
    using D = q4d<TYPE>;
    using Q = q4fq<TYPE>;
    static_assert(NT == 64 || NT == 128, "q4k_moevf_down_k8: NT is 64 or 128");
    static_assert(Q::ok, "q4k_moevf_down_k8: integer decoder required");
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    constexpr int R_CTA = 4;
#else
    constexpr int R_CTA = 1;
#endif
    const q4a_mm & a     = g.mm;
    const int      t     = it.by();
    const int      r0    = it.bx() * R_CTA;
    const int      j     = q4_group16(it);
    const int      l     = q4_lane16(it);
    const int      n     = a.w.n_in;
    const int      n_out = a.w.n_out;
    float *        sm    = reinterpret_cast<float *>(lds);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU) && defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint64_t s_g256[TYPE == q4::T_IQ2_XXS ? 256 : 1];
    __shared__ uint64_t s_g1024[TYPE == q4::T_IQ2_S ? 1024 : 1];
    __shared__ uint32_t s_g3[TYPE == q4::T_IQ3_XXS ? 256 : 1];
    __shared__ uint32_t s_g3_512[TYPE == q4::T_IQ3_S ? 512 : 1];
    if constexpr (TYPE == q4::T_IQ2_XXS) {
        for (int i = it.tid(); i < 256; i += NT) s_g256[i] = mq::grids.twoRows256[i];
        q4_sync(it);
    } else if constexpr (TYPE == q4::T_IQ2_S) {
        for (int i = it.tid(); i < 1024; i += NT) s_g1024[i] = mq::grids.twoRows1024[i];
        q4_sync(it);
    } else if constexpr (TYPE == q4::T_IQ3_XXS) {
        for (int i = it.tid(); i < 256; i += NT) s_g3[i] = mq::grids.threeRows256[i];
        q4_sync(it);
    } else if constexpr (TYPE == q4::T_IQ3_S) {
        for (int i = it.tid(); i < 512; i += NT) s_g3_512[i] = mq::grids.threeRows512[i];
        q4_sync(it);
    }
#endif
    const bool active = (r0 < n_out && t < a.T && j < g.k_il);
    float      acc[R_CTA];
    Q4_UNROLL
    for (int rr = 0; rr < R_CTA; ++rr) acc[rr] = 0.0f;
    bool    has_b = false;
    int64_t s0    = 0;
    if (active) {
        const uint64_t  rb   = a.w.row_bytes;
        const int       nb   = n / 32;
        const int       xoff = P * (n / 4);
        s0                   = (int64_t) t * g.k0;
        const int       e    = g.sel[s0 + j];
        const uint8_t * base = (e >= 0) ? q4d_expert(a.w, e) : nullptr;
        has_b                = (base != nullptr);
        if (has_b) {
            const uint8_t * rows[R_CTA];
            Q4_UNROLL
            for (int rr = 0; rr < R_CTA; ++rr) {
                const int rk = (r0 + rr < n_out) ? (r0 + rr) : r0;
                rows[rr]     = base + (uint64_t) rk * rb;
            }
            const float * xr = g.src + (int64_t) (s0 + j) * g.ldq;
            const float * ds = xr + xoff;
            for (int u = l; u < nb; u += 16) {
                const int * q  = (const int *) xr + 8 * P * u;
                const float du = ds[u];
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU) && defined(__HIP_DEVICE_COMPILE__)
                if constexpr (TYPE == q4::T_IQ2_XXS) {
                    const uint64_t sb_off = (uint64_t) (u >> 3) * 66u;
                    const uint64_t g_off  = sb_off + 2u + (uint64_t) (u & 7) * 8u;
                    const q4f_w4   qh0    = q4f_ld16(q);
                    const q4f_w4   qh1    = q4f_ld16(q + 4);
                    const int      qh[8]  = {(int) qh0.v[0], (int) qh0.v[1], (int) qh0.v[2], (int) qh0.v[3],
                                             (int) qh1.v[0], (int) qh1.v[1], (int) qh1.v[2], (int) qh1.v[3]};
                    int            ql[8];
                    if constexpr (P == 2) {
                        const q4f_w4 ql0 = q4f_ld16(q + 8);
                        const q4f_w4 ql1 = q4f_ld16(q + 12);
                        ql[0] = (int) ql0.v[0]; ql[1] = (int) ql0.v[1]; ql[2] = (int) ql0.v[2]; ql[3] = (int) ql0.v[3];
                        ql[4] = (int) ql1.v[0]; ql[5] = (int) ql1.v[1]; ql[6] = (int) ql1.v[2]; ql[7] = (int) ql1.v[3];
                    }
                    uint64_t w64[R_CTA];
                    float    d_r[R_CTA];
                    Q4_UNROLL
                    for (int rr = 0; rr < R_CTA; ++rr) {
                        w64[rr] = q4f_gld64_u16(rows[rr] + g_off);
                        d_r[rr] = q4f_h16(rows[rr] + sb_off);
                    }
                    Q4_UNROLL
                    for (int rr = 0; rr < R_CTA; ++rr) {
                        const uint32_t idx = (uint32_t) w64[rr];
                        const uint32_t aux = (uint32_t) (w64[rr] >> 32);
                        const float    sc0 = d_r[rr] * (0.5f + (float) (aux >> 28)) * 0.25f;
                        int            ih  = 0;
                        int            il  = 0;
                        Q4_UNROLL
                        for (int li = 0; li < 4; ++li) {
                            const uint64_t grid  = s_g256[(idx >> (8 * li)) & 0xffu];
                            const uint32_t s7    = (aux >> (7 * li)) & 127u;
                            const uint32_t signs = s7 | (((uint32_t) __builtin_popcount(s7) & 1u) << 7);
                            const int      c0    = (int) q4f_signed4((uint32_t) grid, signs);
                            const int      c1    = (int) q4f_signed4((uint32_t) (grid >> 32), signs >> 4);
                            ih = q4_dp4a(c0, qh[2 * li], ih);
                            ih = q4_dp4a(c1, qh[2 * li + 1], ih);
                            if constexpr (P == 2) {
                                il = q4_dp4a(c0, ql[2 * li], il);
                                il = q4_dp4a(c1, ql[2 * li + 1], il);
                            }
                        }
                        if constexpr (P == 2) ih = 254 * ih + il;
                        acc[rr] = q4_fma(du, sc0 * (float) ih, acc[rr]);
                    }
                    continue;
                } else if constexpr (TYPE == q4::T_IQ2_S) {
                    const uint64_t sb_off = (uint64_t) (u >> 3) * 82u;
                    const int      ib     = u & 7;
                    const q4f_w4   qh0    = q4f_ld16(q);
                    const q4f_w4   qh1    = q4f_ld16(q + 4);
                    const int      qh[8]  = {(int) qh0.v[0], (int) qh0.v[1], (int) qh0.v[2], (int) qh0.v[3],
                                             (int) qh1.v[0], (int) qh1.v[1], (int) qh1.v[2], (int) qh1.v[3]};
                    int            ql[8];
                    if constexpr (P == 2) {
                        const q4f_w4 ql0 = q4f_ld16(q + 8);
                        const q4f_w4 ql1 = q4f_ld16(q + 12);
                        ql[0] = (int) ql0.v[0]; ql[1] = (int) ql0.v[1]; ql[2] = (int) ql0.v[2]; ql[3] = (int) ql0.v[3];
                        ql[4] = (int) ql1.v[0]; ql[5] = (int) ql1.v[1]; ql[6] = (int) ql1.v[2]; ql[7] = (int) ql1.v[3];
                    }
                    uint32_t idx_r[R_CTA], sg_r[R_CTA], s_r[R_CTA], qh_r[R_CTA];
                    float    d_r[R_CTA];
                    Q4_UNROLL
                    for (int rr = 0; rr < R_CTA; ++rr) {
                        const uint8_t * b = rows[rr] + sb_off;
                        d_r[rr]           = q4f_h16(b);
                        idx_r[rr]         = q4f_ld32_u16_fast(b + 2 + 4 * ib);
                        sg_r[rr]          = q4f_ld32_u16_fast(b + 34 + 4 * ib);
                        qh_r[rr]          = b[66 + ib];
                        s_r[rr]           = b[74 + ib];
                    }
                    Q4_UNROLL
                    for (int rr = 0; rr < R_CTA; ++rr) {
                        const float    sc0 = d_r[rr] * (0.5f + (float) (s_r[rr] & 15u)) * 0.25f;
                        const float    sc1 = d_r[rr] * (0.5f + (float) (s_r[rr] >> 4)) * 0.25f;
                        const uint32_t idx = idx_r[rr];
                        const uint32_t sg  = sg_r[rr];
                        const uint32_t qh_ = qh_r[rr];
                        int            i0h = 0, i1h = 0, i0l = 0, i1l = 0;
                        Q4_UNROLL
                        for (int li = 0; li < 2; ++li) {
                            const uint64_t g0  = s_g1024[((idx >> (8 * li)) & 0xffu) | ((qh_ << (8 - 2 * li)) & 0x300u)];
                            const uint32_t s0_ = (sg >> (8 * li)) & 0xffu;
                            const int      c0  = (int) q4f_signed4((uint32_t) g0, s0_);
                            const int      c1  = (int) q4f_signed4((uint32_t) (g0 >> 32), s0_ >> 4);
                            i0h = q4_dp4a(c0, qh[2 * li], i0h);
                            i0h = q4_dp4a(c1, qh[2 * li + 1], i0h);
                            if constexpr (P == 2) {
                                i0l = q4_dp4a(c0, ql[2 * li], i0l);
                                i0l = q4_dp4a(c1, ql[2 * li + 1], i0l);
                            }
                        }
                        Q4_UNROLL
                        for (int li = 2; li < 4; ++li) {
                            const uint64_t g1  = s_g1024[((idx >> (8 * li)) & 0xffu) | ((qh_ << (8 - 2 * li)) & 0x300u)];
                            const uint32_t s1_ = (sg >> (8 * li)) & 0xffu;
                            const int      c0  = (int) q4f_signed4((uint32_t) g1, s1_);
                            const int      c1  = (int) q4f_signed4((uint32_t) (g1 >> 32), s1_ >> 4);
                            i1h = q4_dp4a(c0, qh[2 * li], i1h);
                            i1h = q4_dp4a(c1, qh[2 * li + 1], i1h);
                            if constexpr (P == 2) {
                                i1l = q4_dp4a(c0, ql[2 * li], i1l);
                                i1l = q4_dp4a(c1, ql[2 * li + 1], i1l);
                            }
                        }
                        if constexpr (P == 2) {
                            i0h = 254 * i0h + i0l;
                            i1h = 254 * i1h + i1l;
                        }
                        acc[rr] = q4_fma(du, q4_fma(sc1, (float) i1h, sc0 * (float) i0h), acc[rr]);
                    }
                    continue;
                } else if constexpr (TYPE == q4::T_IQ3_XXS) {
                    const uint64_t sb_off = (uint64_t) (u >> 3) * 98u;
                    const int      ib     = u & 7;
                    const q4f_w4   qh0    = q4f_ld16(q);
                    const q4f_w4   qh1    = q4f_ld16(q + 4);
                    const int      qh[8]  = {(int) qh0.v[0], (int) qh0.v[1], (int) qh0.v[2], (int) qh0.v[3],
                                             (int) qh1.v[0], (int) qh1.v[1], (int) qh1.v[2], (int) qh1.v[3]};
                    int            ql[8];
                    if constexpr (P == 2) {
                        const q4f_w4 ql0 = q4f_ld16(q + 8);
                        const q4f_w4 ql1 = q4f_ld16(q + 12);
                        ql[0] = (int) ql0.v[0]; ql[1] = (int) ql0.v[1]; ql[2] = (int) ql0.v[2]; ql[3] = (int) ql0.v[3];
                        ql[4] = (int) ql1.v[0]; ql[5] = (int) ql1.v[1]; ql[6] = (int) ql1.v[2]; ql[7] = (int) ql1.v[3];
                    }
                    uint64_t q64_r[R_CTA];
                    uint32_t aux_r[R_CTA];
                    float    d_r[R_CTA];
                    Q4_UNROLL
                    for (int rr = 0; rr < R_CTA; ++rr) {
                        const uint8_t * b = rows[rr] + sb_off;
                        d_r[rr]           = q4f_h16(b);
                        q64_r[rr]         = q4f_gld64_u16(b + 2 + 8 * ib);
                        aux_r[rr]         = q4f_ld32_u16_fast(b + 66 + 4 * ib);
                    }
                    Q4_UNROLL
                    for (int rr = 0; rr < R_CTA; ++rr) {
                        const uint32_t aux = aux_r[rr];
                        const float    sc0 = d_r[rr] * (0.5f + (float) (aux >> 28)) * 0.5f;
                        const uint32_t q0  = (uint32_t) q64_r[rr];
                        const uint32_t q1  = (uint32_t) (q64_r[rr] >> 32);
                        int            ih  = 0, il = 0;
                        Q4_UNROLL
                        for (int li = 0; li < 4; ++li) {
                            const uint32_t s7    = (aux >> (7 * li)) & 127u;
                            const uint32_t signs = s7 | (((uint32_t) __builtin_popcount(s7) & 1u) << 7);
                            const uint32_t qw    = li < 2 ? q0 : q1;
                            const int      sh    = 16 * (li & 1);
                            const int      c0    = (int) q4f_signed4(s_g3[(qw >> sh) & 0xffu], signs);
                            const int      c1    = (int) q4f_signed4(s_g3[(qw >> (sh + 8)) & 0xffu], signs >> 4);
                            ih = q4_dp4a(c0, qh[2 * li], ih);
                            ih = q4_dp4a(c1, qh[2 * li + 1], ih);
                            if constexpr (P == 2) {
                                il = q4_dp4a(c0, ql[2 * li], il);
                                il = q4_dp4a(c1, ql[2 * li + 1], il);
                            }
                        }
                        if constexpr (P == 2) ih = 254 * ih + il;
                        acc[rr] = q4_fma(du, sc0 * (float) ih, acc[rr]);
                    }
                    continue;
                } else if constexpr (TYPE == q4::T_IQ3_S) {
                    const uint64_t sb_off = (uint64_t) (u >> 3) * 110u;
                    const int      ib     = u & 7;
                    const int      pp     = ib >> 1;
                    const int      tt     = ib & 1;
                    const q4f_w4   qh0    = q4f_ld16(q);
                    const q4f_w4   qh1    = q4f_ld16(q + 4);
                    const int      qh[8]  = {(int) qh0.v[0], (int) qh0.v[1], (int) qh0.v[2], (int) qh0.v[3],
                                             (int) qh1.v[0], (int) qh1.v[1], (int) qh1.v[2], (int) qh1.v[3]};
                    int            ql[8];
                    if constexpr (P == 2) {
                        const q4f_w4 ql0 = q4f_ld16(q + 8);
                        const q4f_w4 ql1 = q4f_ld16(q + 12);
                        ql[0] = (int) ql0.v[0]; ql[1] = (int) ql0.v[1]; ql[2] = (int) ql0.v[2]; ql[3] = (int) ql0.v[3];
                        ql[4] = (int) ql1.v[0]; ql[5] = (int) ql1.v[1]; ql[6] = (int) ql1.v[2]; ql[7] = (int) ql1.v[3];
                    }
                    uint64_t q64_r[R_CTA];
                    uint32_t sg_r[R_CTA], hb_r[R_CTA];
                    float    sc_r[R_CTA];
                    Q4_UNROLL
                    for (int rr = 0; rr < R_CTA; ++rr) {
                        const uint8_t * b = rows[rr] + sb_off;
                        sc_r[rr]          = q4f_h16(b) * (float) (int) (1u + 2u * (((uint32_t) b[106 + pp] >> (4 * tt)) & 15u));
                        q64_r[rr]         = q4f_gld64_u16(b + 2 + 8 * ib);
                        hb_r[rr]          = b[66 + ib];
                        sg_r[rr]          = q4f_ld32_u16_fast(b + 74 + 4 * ib);
                    }
                    Q4_UNROLL
                    for (int rr = 0; rr < R_CTA; ++rr) {
                        const uint32_t q0  = (uint32_t) q64_r[rr];
                        const uint32_t q1  = (uint32_t) (q64_r[rr] >> 32);
                        const uint32_t sg  = sg_r[rr];
                        const uint32_t hb  = hb_r[rr];
                        int            ih  = 0, il = 0;
                        Q4_UNROLL
                        for (int li = 0; li < 4; ++li) {
                            const uint32_t qw  = li < 2 ? q0 : q1;
                            const int      sh  = 16 * (li & 1);
                            const uint32_t sgn = (sg >> (8 * li)) & 0xffu;
                            const uint32_t i0g = ((qw >> sh) & 0xffu) | ((hb << (8 - 2 * li)) & 256u);
                            const uint32_t i1g = ((qw >> (sh + 8)) & 0xffu) | ((hb << (7 - 2 * li)) & 256u);
                            const int      c0  = (int) q4f_signed4(s_g3_512[i0g], sgn);
                            const int      c1  = (int) q4f_signed4(s_g3_512[i1g], sgn >> 4);
                            ih = q4_dp4a(c0, qh[2 * li], ih);
                            ih = q4_dp4a(c1, qh[2 * li + 1], ih);
                            if constexpr (P == 2) {
                                il = q4_dp4a(c0, ql[2 * li], il);
                                il = q4_dp4a(c1, ql[2 * li + 1], il);
                            }
                        }
                        if constexpr (P == 2) ih = 254 * ih + il;
                        acc[rr] = q4_fma(du, sc_r[rr] * (float) ih, acc[rr]);
                    }
                    continue;
                }
#endif
                const int   e0 = 32 * u;
                const float su = Q::OFF ? ds[nb + u] : 0.0f;
                Q4_UNROLL
                for (int rr = 0; rr < R_CTA; ++rr) {
                    int   c[8];
                    float sc[Q::NS];
                    float off = 0.0f;
                    Q::run(rows[rr] + (uint64_t) (e0 / D::QK) * (uint32_t) D::BYTES, e0 % D::QK, c, sc, off);
                    const float wv = q4f_unit_dot<Q, P>(c, sc, off, q, su);
                    acc[rr]        = q4_fma(du, wv, acc[rr]);
                }
            }
        }
    }
    Q4_UNROLL
    for (int rr = 0; rr < R_CTA; ++rr) {
        const float sum = q4_sum16(it, acc[rr]);
        if (active && l == 0 && (r0 + rr) < n_out) {
            sm[rr * g.k_il + j] =
                has_b ? sum : ((g.lane != nullptr) ? g.lane[(int64_t) (s0 + j) * g.ldlane + (r0 + rr)] : 0.0f);
        }
    }
    q4_sync(it);
    if (it.tid() < R_CTA && t < a.T) {
        const int rr = it.tid();
        const int r  = r0 + rr;
        if (r < n_out) {
            float v = 0.0f;
            for (int jj = 0; jj < g.k_il; ++jj) {
                v = q4_fma(g.wts[(int64_t) t * g.lwt + jj], sm[rr * g.k_il + jj], v);
            }
            if (g.sh != nullptr) {
                v = v + g.sh[(int64_t) t * g.ldsh + r];
            }
            g.y[(int64_t) t * g.ldy + r] = v;
        }
    }
}
#endif

Q4_DEV float q4m_q4k_blk_dot(const uint8_t * b, bool aligned4, int lane, int s0_idx, int s1_idx, float l0, float l1,
                             float l2, float l3, float sl, float h0, float h1, float h2, float h3, float sh) {
    const uint32_t dm   = aligned4 ? q4q_ld32(b) : q4d_le32(b);
    const float    d    = q4_f16_to_f32((uint16_t) (dm & 0xffffu));
    const float    dmin = q4_f16_to_f32((uint16_t) (dm >> 16));
    const uint32_t q4   = aligned4 ? q4q_ld32(b + 16 + 4 * lane) : q4d_le32(b + 16 + 4 * lane);
    int            sc0, mn0, sc1, mn1;
    q4d_k4_scale_min(b + 4, s0_idx, sc0, mn0);
    q4d_k4_scale_min(b + 4, s1_idx, sc1, mn1);
    float slo = (float) (q4 & 15u) * l0;
    slo       = q4_fma((float) ((q4 >> 8) & 15u), l1, slo);
    slo       = q4_fma((float) ((q4 >> 16) & 15u), l2, slo);
    slo       = q4_fma((float) ((q4 >> 24) & 15u), l3, slo);
    float shi = (float) ((q4 >> 4) & 15u) * h0;
    shi       = q4_fma((float) ((q4 >> 12) & 15u), h1, shi);
    shi       = q4_fma((float) ((q4 >> 20) & 15u), h2, shi);
    shi       = q4_fma((float) ((q4 >> 28) & 15u), h3, shi);
    float res = (d * (float) sc0) * slo;
    res       = q4_fma(-(dmin * (float) mn0), sl, res);
    res       = q4_fma(d * (float) sc1, shi, res);
    res       = q4_fma(-(dmin * (float) mn1), sh, res);
    return res;
}

template <int G32>
Q4_DEV void q4k_moef_q4k_up(const q4_item & it, unsigned char * lds, const q4a_moe & a) {
    static_assert(G32 == 1 || G32 == 2 || G32 == 4, "q4k_moef_q4k_up: G32 is 1, 2 or 4");
    constexpr int R    = 8 / G32;
    const int     t    = it.by() / a.k_il;
    const int     ju   = it.by() - t * a.k_il;
    if (t >= a.T || ju >= a.k_il) {
        return;
    }
    const int e = a.sel[(int64_t) t * a.lsel + ju];
    if (e < 0 || (a.down.experts != nullptr && a.down.experts[e] == nullptr)) {
        return;
    }
    const bool       merged = a.gate_up.data != nullptr || a.gate_up.experts != nullptr;
    const q4_wdesc & wg     = merged ? a.gate_up : a.gate;
    const q4_wdesc & wu     = merged ? a.gate_up : a.up;
    const uint8_t *  bg     = q4d_expert(wg, e);
    const uint8_t *  bu     = q4d_expert(wu, e);
    if (bg == nullptr || bu == nullptr) {
        return;
    }
    const int     tid  = it.tid();
    const int     w32  = tid >> 5;
    const int     lane = tid & 31;
    const int     rho  = w32 / G32;
    const int     gi   = w32 - rho * G32;
    const int     r    = it.bx() * R + rho;
    const bool    live = r < a.n_ff;
    const float * x    = a.cur + (int64_t) t * a.ldx;
    const bool    xa16 = ((uintptr_t) x & 15u) == 0u;
    float         ag   = 0.0f;
    float         au   = 0.0f;
    if (live) {
        const uint8_t * rg  = bg + (uint64_t) r * wg.row_bytes;
        const uint8_t * ru  = bu + (uint64_t) (merged ? r + a.n_ff : r) * wu.row_bytes;
        const bool      ag4 = ((uintptr_t) rg & 3u) == 0u;
        const bool      au4 = ((uintptr_t) ru & 3u) == 0u;
        const int       nb  = a.n_embd / 256;
        const int       j64 = lane >> 3;
        const int       o   = (lane & 7) * 4;
        const int       s0  = 2 * j64;
        const int       s1  = s0 + 1;
        for (int bi = gi; bi < nb; bi += G32) {
            const float * xlo = x + bi * 256 + 64 * j64 + o;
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
            const float sl = (l0 + l1) + (l2 + l3);
            const float sh = (h0 + h1) + (h2 + h3);
            ag = ag + q4m_q4k_blk_dot(rg + (uint64_t) bi * 144u, ag4, lane, s0, s1, l0, l1, l2, l3, sl, h0, h1, h2, h3, sh);
            au = au + q4m_q4k_blk_dot(ru + (uint64_t) bi * 144u, au4, lane, s0, s1, l0, l1, l2, l3, sl, h0, h1, h2, h3, sh);
        }
    }
    float *     red  = (float *) lds;
    const float sg16 = q4_sum16(it, ag);
    const float su16 = q4_sum16(it, au);
    if (q4_lane16(it) == 0) {
        const int g16 = q4_group16(it);
        red[g16]      = sg16;
        red[16 + g16] = su16;
    }
    q4_sync(it);
    if (live && gi == 0 && lane == 0) {
        const int g0 = 2 * rho * G32;
        float     vg = red[g0];
        float     vu = red[16 + g0];
        Q4_UNROLL
        for (int k = 1; k < 2 * G32; ++k) {
            vg = vg + red[g0 + k];
            vu = vu + red[16 + g0 + k];
        }
        a.act[(int64_t) (t * a.k0 + ju) * a.lda + r] = q4x_silu(vg) * vu;
    }
}

template <int G32>
Q4_DEV void q4k_moef_q4k_down(const q4_item & it, unsigned char * lds, const q4a_moe & a) {
    static_assert(G32 == 1 || G32 == 2 || G32 == 4, "q4k_moef_q4k_down: G32 is 1, 2 or 4");
    constexpr int R    = 8 / G32;
    const int     t    = it.by();
    if (t >= a.T) {
        return;
    }
    const int   tid  = it.tid();
    const int   w32  = tid >> 5;
    const int   lane = tid & 31;
    const int   rho  = w32 / G32;
    const int   gi   = w32 - rho * G32;
    const int   r    = it.bx() * R + rho;
    const bool  live = r < a.n_embd;
    const int   nb   = a.n_ff / 256;
    const int   j64  = lane >> 3;
    const int   o    = (lane & 7) * 4;
    const int   s0   = 2 * j64;
    const int   s1   = s0 + 1;
    float *     red  = (float *) lds;
    float       tot  = 0.0f;
    for (int ju = 0; ju < a.k_il; ++ju) {
        const int       e    = a.sel[(int64_t) t * a.lsel + ju];
        const float     wt   = a.wts[(int64_t) t * a.lwt + ju];
        const uint8_t * bd   = (e >= 0) ? q4d_expert(a.down, e) : nullptr;
        float           acc  = 0.0f;
        if (live && bd != nullptr) {
            const uint8_t * row = bd + (uint64_t) r * a.down.row_bytes;
            const bool      a4  = ((uintptr_t) row & 3u) == 0u;
            const float *   x   = a.act + (int64_t) (t * a.k0 + ju) * a.lda;
            const bool      x16 = ((uintptr_t) x & 15u) == 0u;
            for (int bi = gi; bi < nb; bi += G32) {
                const float * xlo = x + bi * 256 + 64 * j64 + o;
                float         l0, l1, l2, l3, h0, h1, h2, h3;
                if (x16) {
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
                const float sl = (l0 + l1) + (l2 + l3);
                const float sh = (h0 + h1) + (h2 + h3);
                acc = acc + q4m_q4k_blk_dot(row + (uint64_t) bi * 144u, a4, lane, s0, s1, l0, l1, l2, l3, sl, h0, h1, h2, h3, sh);
            }
        }
        const float s16 = q4_sum16(it, acc);
        if (q4_lane16(it) == 0) {
            red[q4_group16(it)] = s16;
        }
        q4_sync(it);
        if (live && gi == 0 && lane == 0) {
            float dj = 0.0f;
            if (bd != nullptr) {
                const int g0 = 2 * rho * G32;
                dj           = red[g0];
                Q4_UNROLL
                for (int k = 1; k < 2 * G32; ++k) {
                    dj = dj + red[g0 + k];
                }
            } else if (a.lane != nullptr) {
                dj = a.lane[(int64_t) (t * a.k0 + ju) * a.ldlane + r];
            }
            tot = tot + dj * wt;
        }
        q4_sync(it);
    }
    if (live && gi == 0 && lane == 0) {
        if (a.sh != nullptr) {
            tot = tot + a.sh[(int64_t) t * a.ldh + r];
        }
        a.out[(int64_t) t * a.ldo + r] = tot;
    }
}

inline bool q4g_moef_q4k_up_supported(const q4a_moe & a) {
    if (a.T < 1 || a.T > 8 || a.n_ff <= 0 || a.n_embd <= 0 || (a.n_embd % 256) != 0 || a.k_il <= 0 ||
        a.act == nullptr || a.cur == nullptr || a.sel == nullptr) {
        return false;
    }
    const bool merged = q4a_moe_merged(a);
    if (merged) {
        return a.gate_up.type == q4::T_Q4_K;
    }
    return a.gate.type == q4::T_Q4_K && a.up.type == q4::T_Q4_K;
}

inline bool q4g_moef_q4k_down_supported(const q4a_moe & a) {
    return a.T >= 1 && a.T <= 8 && a.n_ff > 0 && (a.n_ff % 256) == 0 && a.n_embd > 0 && a.k_il > 0 &&
           a.down.type == q4::T_Q4_K && a.act != nullptr && a.out != nullptr && a.sel != nullptr &&
           a.wts != nullptr;
}

void q4g_moef_q4k_up(q4g_stream_t s, const q4a_moe & a);
void q4g_moef_q4k_down(q4g_stream_t s, const q4a_moe & a);

void q4g_moef_gu_swiglu(q4g_stream_t s, const q4a_moevf & g, const q4_wdesc & up, int prec);
bool q4g_moef_down_cu_supported(uint32_t type, uint64_t row_bytes, bool wide = false);
void q4g_moef_down_cu(q4g_stream_t s, const q4a_moevf & g, int prec);
#if defined(Q4_GPU_CUDA)
inline bool q4g_moef_iq4xs_up_supported(const q4a_moe & a) {
    constexpr int row_bytes = 8 * q4d<q4::T_IQ4_XS>::BYTES;
    return a.T >= 1 && a.T <= 8 && !q4a_moe_merged(a) && a.n_embd == 2048 && a.n_ff > 0 && a.n_ff % 8 == 0 &&
           a.gate.type == q4::T_IQ4_XS && a.up.type == q4::T_IQ4_XS &&
           a.gate.row_bytes == row_bytes && a.up.row_bytes == row_bytes && a.gate.experts == nullptr &&
           a.up.experts == nullptr && a.gate.data != nullptr && a.up.data != nullptr &&
           ((reinterpret_cast<uintptr_t>(a.gate.data) | reinterpret_cast<uintptr_t>(a.up.data) |
             a.gate.expert_stride | a.up.expert_stride) & 15u) == 0;
}
void q4g_moef_iq4xs_up(q4g_stream_t s, const q4a_moe & a);
#endif
void q4g_moef_check();
