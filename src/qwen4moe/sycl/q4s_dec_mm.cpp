// Project Maya - qwen4moe
//
// sycl/q4s_dec_mm.cpp - SYCL launchers for coalesced T = 1..8 exact FP32 dense decode GEMVs and fused
// shared-expert gate+up+SwiGLU (gpu/q4k_dec_mm.h).

#include "q4s_dec_mm.h"

using q4g_stream_t = void *;

#include "../gpu/q4k_dec_mm.h"

template <int G32, int TC> class q4s_k_dec_f32;
template <int G32, int TC> class q4s_k_dec_f32_multi;
template <int G32, int TC> class q4s_k_dec_bf16;
template <int G32, int TC> class q4s_k_dec_bf16_multi;
template <int G32, int TC> class q4s_k_dec_q4k;
template <int G32, int TC> class q4s_k_dec_q4k_multi;
template <int G32, int TC> class q4s_k_dec_q5k;
template <int G32, int TC> class q4s_k_dec_q5k_multi;
template <int G32, int TC> class q4s_k_dec_q8_0;
template <int G32, int TC> class q4s_k_shexp_gu_swiglu_q5k;
#if Q4_SYCL_SG == 16
template <int RPB, int TC> class q4s_k_dec_q4k_sg16;
template <int RPB, int TC> class q4s_k_dec_q4k_multi_sg16;
template <int RPB, int TC> class q4s_k_dec_q5k_sg16;
template <int RPB, int TC> class q4s_k_dec_q5k_multi_sg16;
template <int TC> class q4s_k_dec_q8_0_sg16;
template <int RPB, int TC> class q4s_k_shexp_gu_swiglu_q5k_sg16;
#endif

namespace {

#if Q4_SYCL_SG == 16
// Choose rows per work-group (8 -> NT=128, 4 -> NT=64, 2 -> NT=32) from effective unit count (Xe-cores).
// q4s_ctx normalizes Intel GPUs to Xe-cores (20 on Arc B580, 32 on Arc A770), matching the uniform >80-unit
// threshold across CUDA/HIP/SYCL so GPUs <= 80 units stay on rpb = 8 (unchanged on Arc B580).
// On larger Intel GPUs (n_cu > 80 when scaling is enabled), step rpb down to 4 or 2 when grid < n_cu so
// smaller projections saturate all units without changing arithmetic or reduction order.
inline int q4s_sg16_rpb(int rows, int n_cu) {
    if (n_cu <= 80) {
        return 8;
    }
    if ((rows + 7) / 8 >= n_cu) {
        return 8;
    }
    if ((rows + 3) / 4 >= n_cu) {
        return 4;
    }
    return 2;
}

inline void q4s_k4_sc_pair(uint32_t sw0, uint32_t sw1, uint32_t sw2, int j64, int & sc0, int & mn0, int & sc1,
                           int & mn1) {
    if (j64 == 0) {
        sc0 = (int) (sw0 & 63u);
        mn0 = (int) (sw1 & 63u);
        sc1 = (int) ((sw0 >> 8) & 63u);
        mn1 = (int) ((sw1 >> 8) & 63u);
    } else if (j64 == 1) {
        sc0 = (int) ((sw0 >> 16) & 63u);
        mn0 = (int) ((sw1 >> 16) & 63u);
        sc1 = (int) ((sw0 >> 24) & 63u);
        mn1 = (int) ((sw1 >> 24) & 63u);
    } else if (j64 == 2) {
        sc0 = (int) ((sw2 & 15u) | ((sw0 >> 2) & 0x30u));
        mn0 = (int) (((sw2 >> 4) & 15u) | ((sw1 >> 2) & 0x30u));
        sc1 = (int) (((sw2 >> 8) & 15u) | ((sw0 >> 10) & 0x30u));
        mn1 = (int) (((sw2 >> 12) & 15u) | ((sw1 >> 10) & 0x30u));
    } else {
        sc0 = (int) (((sw2 >> 16) & 15u) | ((sw0 >> 18) & 0x30u));
        mn0 = (int) (((sw2 >> 20) & 15u) | ((sw1 >> 18) & 0x30u));
        sc1 = (int) (((sw2 >> 24) & 15u) | ((sw0 >> 26) & 0x30u));
        mn1 = (int) (((sw2 >> 28) & 15u) | ((sw1 >> 26) & 0x30u));
    }
}

inline void q4s_ld_q8_2(const uint8_t * p, bool aligned8, uint32_t & a, uint32_t & b) {
    if (aligned8) {
        const sycl::uint2 qv = *reinterpret_cast<const sycl::uint2 *>(p);
        a                    = qv.x();
        b                    = qv.y();
    } else {
        a = q4d_le32(p);
        b = q4d_le32(p + 4);
    }
}

template <int RPB, int TC>
inline void q4s_dec_q4k_sg16_body(const q4_item & it, const q4a_mm & a, int bx0) {
    const int             tid  = it.tid();
    const int             sgi  = tid >> 4;
    const int             l16  = tid & 15;
    const int             r    = (it.bx() - bx0) * RPB + sgi;
    const uint8_t *       base = q4d_expert(a.w, 0);
    if (base == nullptr || r >= a.w.n_out) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const uint8_t *       row  = base + (uint64_t) r * a.w.row_bytes;
    const bool            a4   = ((uintptr_t) row & 3u) == 0u;
    const bool            a8   = ((uintptr_t) row & 7u) == 0u;
    const bool            xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    const int             nb   = a.w.n_in / 256;
    const int             j64  = l16 >> 2;
    const int             o    = (l16 & 3) * 8;

    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    for (int bi = 0; bi < nb; ++bi) {
        const uint8_t * b   = row + (uint64_t) bi * 144u;
        const uint32_t  hdr = l16 < 4 ? (a4 ? q4q_ld32(b + 4 * l16) : q4d_le32(b + 4 * l16)) : 0u;
        const uint32_t  dm  = sycl::select_from_group(sg, hdr, 0);
        const uint32_t  sw0 = sycl::select_from_group(sg, hdr, 1);
        const uint32_t  sw1 = sycl::select_from_group(sg, hdr, 2);
        const uint32_t  sw2 = sycl::select_from_group(sg, hdr, 3);
        const float     d   = q4_f16_to_f32((uint16_t) (dm & 0xffffu));
        const float     dmn = q4_f16_to_f32((uint16_t) (dm >> 16));
        int             sc0, mn0, sc1, mn1;
        q4s_k4_sc_pair(sw0, sw1, sw2, j64, sc0, mn0, sc1, mn1);
        const float dl0 = d * (float) sc0;
        const float ml0 = -(dmn * (float) mn0);
        const float dl1 = d * (float) sc1;
        const float ml1 = -(dmn * (float) mn1);

        uint32_t q4a, q4b;
        q4s_ld_q8_2(b + 16 + 8 * l16, a8, q4a, q4b);
        const float qa0 = (float) (q4a & 15u);
        const float qa1 = (float) ((q4a >> 8) & 15u);
        const float qa2 = (float) ((q4a >> 16) & 15u);
        const float qa3 = (float) ((q4a >> 24) & 15u);
        const float qb0 = (float) (q4b & 15u);
        const float qb1 = (float) ((q4b >> 8) & 15u);
        const float qb2 = (float) ((q4b >> 16) & 15u);
        const float qb3 = (float) ((q4b >> 24) & 15u);
        const float pa0 = (float) ((q4a >> 4) & 15u);
        const float pa1 = (float) ((q4a >> 12) & 15u);
        const float pa2 = (float) ((q4a >> 20) & 15u);
        const float pa3 = (float) ((q4a >> 28) & 15u);
        const float pb0 = (float) ((q4b >> 4) & 15u);
        const float pb1 = (float) ((q4b >> 12) & 15u);
        const float pb2 = (float) ((q4b >> 20) & 15u);
        const float pb3 = (float) ((q4b >> 28) & 15u);

        const int xoff = bi * 256 + 64 * j64 + o;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const int     ct  = t < a.T ? t : 0;
            const float * xlo = a.x + (int64_t) ct * a.ldx + xoff;
            float         l0, l1, l2, l3, l4, l5, l6, l7;
            float         h0, h1, h2, h3, h4, h5, h6, h7;
            q4d_ld4_x(xlo, xa16, l0, l1, l2, l3);
            q4d_ld4_x(xlo + 4, xa16, l4, l5, l6, l7);
            q4d_ld4_x(xlo + 32, xa16, h0, h1, h2, h3);
            q4d_ld4_x(xlo + 36, xa16, h4, h5, h6, h7);
            float slo = qa0 * l0;
            slo       = q4_fma(qa1, l1, slo);
            slo       = q4_fma(qa2, l2, slo);
            slo       = q4_fma(qa3, l3, slo);
            slo       = q4_fma(qb0, l4, slo);
            slo       = q4_fma(qb1, l5, slo);
            slo       = q4_fma(qb2, l6, slo);
            slo       = q4_fma(qb3, l7, slo);
            float shi = pa0 * h0;
            shi       = q4_fma(pa1, h1, shi);
            shi       = q4_fma(pa2, h2, shi);
            shi       = q4_fma(pa3, h3, shi);
            shi       = q4_fma(pb0, h4, shi);
            shi       = q4_fma(pb1, h5, shi);
            shi       = q4_fma(pb2, h6, shi);
            shi       = q4_fma(pb3, h7, shi);
            const float sl = ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7));
            const float sh = ((h0 + h1) + (h2 + h3)) + ((h4 + h5) + (h6 + h7));
            acc[t]         = q4_fma(dl0, slo, acc[t]);
            acc[t]         = q4_fma(ml0, sl, acc[t]);
            acc[t]         = q4_fma(dl1, shi, acc[t]);
            acc[t]         = q4_fma(ml1, sh, acc[t]);
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float s = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
        if (l16 == 0 && t < a.T) {
            q4k_mm_store<q4::T_Q4_K>(a, r, t, s);
        }
    }
}

struct q4s_q5k_blk16 {
    float ql0, ql1, ql2, ql3, ql4, ql5, ql6, ql7;
    float qh0, qh1, qh2, qh3, qh4, qh5, qh6, qh7;
    float dl0, ml0, dl1, ml1;
};

inline q4s_q5k_blk16 q4s_q5k_decode16(const sycl::sub_group & sg, const uint8_t * b, bool a4, bool a8, int l16,
                                      int s0i, int s1i) {
    const uint32_t hdr  = l16 < 4 ? (a4 ? q4q_ld32(b + 4 * l16) : q4d_le32(b + 4 * l16)) : 0u;
    const uint32_t dm   = sycl::select_from_group(sg, hdr, 0);
    const uint32_t sw0  = sycl::select_from_group(sg, hdr, 1);
    const uint32_t sw1  = sycl::select_from_group(sg, hdr, 2);
    const uint32_t sw2  = sycl::select_from_group(sg, hdr, 3);
    const uint32_t qh_w = l16 < 8 ? (a4 ? q4q_ld32(b + 16 + 4 * l16) : q4d_le32(b + 16 + 4 * l16)) : 0u;
    const int      qi   = (l16 & 3) * 2;
    const uint32_t qha  = sycl::select_from_group(sg, qh_w, qi);
    const uint32_t qhb  = sycl::select_from_group(sg, qh_w, qi + 1);
    uint32_t       q4a, q4b;
    q4s_ld_q8_2(b + 48 + 8 * l16, a8, q4a, q4b);

    const float d   = q4_f16_to_f32((uint16_t) (dm & 0xffffu));
    const float dmn = q4_f16_to_f32((uint16_t) (dm >> 16));
    int         sc0, mn0, sc1, mn1;
    q4s_k4_sc_pair(sw0, sw1, sw2, s0i >> 1, sc0, mn0, sc1, mn1);

    q4s_q5k_blk16 w;
    w.ql0 = (float) ((q4a & 15u) + (((qha >> s0i) & 1u) << 4));
    w.ql1 = (float) (((q4a >> 8) & 15u) + (((qha >> (8 + s0i)) & 1u) << 4));
    w.ql2 = (float) (((q4a >> 16) & 15u) + (((qha >> (16 + s0i)) & 1u) << 4));
    w.ql3 = (float) (((q4a >> 24) & 15u) + (((qha >> (24 + s0i)) & 1u) << 4));
    w.ql4 = (float) ((q4b & 15u) + (((qhb >> s0i) & 1u) << 4));
    w.ql5 = (float) (((q4b >> 8) & 15u) + (((qhb >> (8 + s0i)) & 1u) << 4));
    w.ql6 = (float) (((q4b >> 16) & 15u) + (((qhb >> (16 + s0i)) & 1u) << 4));
    w.ql7 = (float) (((q4b >> 24) & 15u) + (((qhb >> (24 + s0i)) & 1u) << 4));
    w.qh0 = (float) (((q4a >> 4) & 15u) + (((qha >> s1i) & 1u) << 4));
    w.qh1 = (float) (((q4a >> 12) & 15u) + (((qha >> (8 + s1i)) & 1u) << 4));
    w.qh2 = (float) (((q4a >> 20) & 15u) + (((qha >> (16 + s1i)) & 1u) << 4));
    w.qh3 = (float) (((q4a >> 28) & 15u) + (((qha >> (24 + s1i)) & 1u) << 4));
    w.qh4 = (float) (((q4b >> 4) & 15u) + (((qhb >> s1i) & 1u) << 4));
    w.qh5 = (float) (((q4b >> 12) & 15u) + (((qhb >> (8 + s1i)) & 1u) << 4));
    w.qh6 = (float) (((q4b >> 20) & 15u) + (((qhb >> (16 + s1i)) & 1u) << 4));
    w.qh7 = (float) (((q4b >> 28) & 15u) + (((qhb >> (24 + s1i)) & 1u) << 4));
    w.dl0 = d * (float) sc0;
    w.ml0 = -(dmn * (float) mn0);
    w.dl1 = d * (float) sc1;
    w.ml1 = -(dmn * (float) mn1);
    return w;
}

inline float q4s_q5k_dot16(const q4s_q5k_blk16 & w, float l0, float l1, float l2, float l3, float l4, float l5,
                           float l6, float l7, float sl, float h0, float h1, float h2, float h3, float h4, float h5,
                           float h6, float h7, float sh) {
    float slo = w.ql0 * l0;
    slo       = q4_fma(w.ql1, l1, slo);
    slo       = q4_fma(w.ql2, l2, slo);
    slo       = q4_fma(w.ql3, l3, slo);
    slo       = q4_fma(w.ql4, l4, slo);
    slo       = q4_fma(w.ql5, l5, slo);
    slo       = q4_fma(w.ql6, l6, slo);
    slo       = q4_fma(w.ql7, l7, slo);
    float shi = w.qh0 * h0;
    shi       = q4_fma(w.qh1, h1, shi);
    shi       = q4_fma(w.qh2, h2, shi);
    shi       = q4_fma(w.qh3, h3, shi);
    shi       = q4_fma(w.qh4, h4, shi);
    shi       = q4_fma(w.qh5, h5, shi);
    shi       = q4_fma(w.qh6, h6, shi);
    shi       = q4_fma(w.qh7, h7, shi);
    float res = w.dl0 * slo;
    res       = q4_fma(w.ml0, sl, res);
    res       = q4_fma(w.dl1, shi, res);
    res       = q4_fma(w.ml1, sh, res);
    return res;
}

template <int RPB, int TC>
inline void q4s_dec_q5k_sg16_body(const q4_item & it, const q4a_mm & a, int bx0) {
    const int       tid  = it.tid();
    const int       sgi  = tid >> 4;
    const int       l16  = tid & 15;
    const int       r    = (it.bx() - bx0) * RPB + sgi;
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr || r >= a.w.n_out) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const uint8_t *       row  = base + (uint64_t) r * a.w.row_bytes;
    const bool            a4   = ((uintptr_t) row & 3u) == 0u;
    const bool            a8   = ((uintptr_t) row & 7u) == 0u;
    const bool            xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    const int             nb   = a.w.n_in / 256;
    const int             j64  = l16 >> 2;
    const int             o    = (l16 & 3) * 8;
    const int             s0i  = 2 * j64;
    const int             s1i  = s0i + 1;

    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    for (int bi = 0; bi < nb; ++bi) {
        const q4s_q5k_blk16 w    = q4s_q5k_decode16(sg, row + (uint64_t) bi * 176u, a4, a8, l16, s0i, s1i);
        const int           xoff = bi * 256 + 64 * j64 + o;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const int     ct  = t < a.T ? t : 0;
            const float * xlo = a.x + (int64_t) ct * a.ldx + xoff;
            float         l0, l1, l2, l3, l4, l5, l6, l7;
            float         h0, h1, h2, h3, h4, h5, h6, h7;
            q4d_ld4_x(xlo, xa16, l0, l1, l2, l3);
            q4d_ld4_x(xlo + 4, xa16, l4, l5, l6, l7);
            q4d_ld4_x(xlo + 32, xa16, h0, h1, h2, h3);
            q4d_ld4_x(xlo + 36, xa16, h4, h5, h6, h7);
            const float sl = ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7));
            const float sh = ((h0 + h1) + (h2 + h3)) + ((h4 + h5) + (h6 + h7));
            acc[t]         = acc[t] + q4s_q5k_dot16(w, l0, l1, l2, l3, l4, l5, l6, l7, sl, h0, h1, h2, h3, h4, h5, h6,
                                                    h7, sh);
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float s = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
        if (l16 == 0 && t < a.T) {
            q4k_mm_store<q4::T_Q5_K>(a, r, t, s);
        }
    }
}

template <int RPB, int TC>
inline void q4s_shexp_gu_swiglu_q5k_sg16_body(const q4_item & it, const q4a_mm & gate, const q4a_mm & up, float * y) {
    const int       tid = it.tid();
    const int       sgi = tid >> 4;
    const int       l16 = tid & 15;
    const int       r   = it.bx() * RPB + sgi;
    const uint8_t * bg  = q4d_expert(gate.w, 0);
    const uint8_t * bu  = q4d_expert(up.w, 0);
    if (bg == nullptr || bu == nullptr || r >= gate.w.n_out) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const uint8_t *       rg   = bg + (uint64_t) r * gate.w.row_bytes;
    const uint8_t *       ru   = bu + (uint64_t) r * up.w.row_bytes;
    const bool            ag4  = ((uintptr_t) rg & 3u) == 0u;
    const bool            ag8  = ((uintptr_t) rg & 7u) == 0u;
    const bool            au4  = ((uintptr_t) ru & 3u) == 0u;
    const bool            au8  = ((uintptr_t) ru & 7u) == 0u;
    const bool            xa16 = ((uintptr_t) gate.x & 15u) == 0u && ((gate.ldx & 3) == 0);
    const int             nb   = gate.w.n_in / 256;
    const int             j64  = l16 >> 2;
    const int             o    = (l16 & 3) * 8;
    const int             s0i  = 2 * j64;
    const int             s1i  = s0i + 1;

    float ag[TC];
    float au[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        ag[t] = 0.0f;
        au[t] = 0.0f;
    }
    for (int bi = 0; bi < nb; ++bi) {
        const q4s_q5k_blk16 wg   = q4s_q5k_decode16(sg, rg + (uint64_t) bi * 176u, ag4, ag8, l16, s0i, s1i);
        const q4s_q5k_blk16 wu   = q4s_q5k_decode16(sg, ru + (uint64_t) bi * 176u, au4, au8, l16, s0i, s1i);
        const int           xoff = bi * 256 + 64 * j64 + o;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const int     ct  = t < gate.T ? t : 0;
            const float * xlo = gate.x + (int64_t) ct * gate.ldx + xoff;
            float         l0, l1, l2, l3, l4, l5, l6, l7;
            float         h0, h1, h2, h3, h4, h5, h6, h7;
            q4d_ld4_x(xlo, xa16, l0, l1, l2, l3);
            q4d_ld4_x(xlo + 4, xa16, l4, l5, l6, l7);
            q4d_ld4_x(xlo + 32, xa16, h0, h1, h2, h3);
            q4d_ld4_x(xlo + 36, xa16, h4, h5, h6, h7);
            const float sl = ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7));
            const float sh = ((h0 + h1) + (h2 + h3)) + ((h4 + h5) + (h6 + h7));
            ag[t]          = ag[t] + q4s_q5k_dot16(wg, l0, l1, l2, l3, l4, l5, l6, l7, sl, h0, h1, h2, h3, h4, h5, h6,
                                                   h7, sh);
            au[t]          = au[t] + q4s_q5k_dot16(wu, l0, l1, l2, l3, l4, l5, l6, l7, sl, h0, h1, h2, h3, h4, h5, h6,
                                                   h7, sh);
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float vg = sycl::reduce_over_group(sg, ag[t], sycl::plus<float>());
        const float vu = sycl::reduce_over_group(sg, au[t], sycl::plus<float>());
        if (l16 == 0 && t < gate.T) {
            y[(int64_t) t * gate.w.n_out + r] = q4x_silu(vg) * vu;
        }
    }
}

template <int TC>
inline void q4s_dec_q8_0_sg16_body(const q4_item & it, unsigned char * lds, const q4a_mm & a) {
    const int       r    = it.bx();
    const uint8_t * base = q4d_expert(a.w, 0);
    const bool      live = base != nullptr && r < a.w.n_out;
    const int       tid  = it.tid();
    const int       p_id = tid >> 4;
    const int       l16  = tid & 15;
    const int       np   = a.w.n_in / 64;
    const bool      xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);

    const sycl::sub_group sg = it.ndi.get_sub_group();
    float                 acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    if (live) {
        const uint32_t * row32 = reinterpret_cast<const uint32_t *>(base + (uint64_t) r * a.w.row_bytes);
        for (int pi = p_id; pi < np; pi += 16) {
            const uint32_t * p      = row32 + (uint64_t) pi * 17u;
            const uint32_t   w0     = p[l16];
            uint32_t         w_next = sycl::shift_group_left(sg, w0, 1);
            const uint32_t   w16    = l16 == 15 ? p[16] : 0u;
            if (l16 == 15) {
                w_next = w16;
            }
            const uint32_t h0 = sycl::select_from_group(sg, w0, 0);
            const uint32_t h1 = sycl::select_from_group(sg, w0, 8);
            const float    d  = l16 < 8 ? q4_f16_to_f32((uint16_t) (h0 & 0xffffu))
                                        : q4_f16_to_f32((uint16_t) (h1 >> 16));
            const uint32_t q4 = l16 < 8 ? ((w0 >> 16) | (w_next << 16)) : w_next;
            const float    v0 = (float) (int) (int8_t) (q4 & 0xffu);
            const float    v1 = (float) (int) (int8_t) ((q4 >> 8) & 0xffu);
            const float    v2 = (float) (int) (int8_t) ((q4 >> 16) & 0xffu);
            const float    v3 = (float) (int) (int8_t) ((q4 >> 24) & 0xffu);
            const int      xo = pi * 64 + 4 * l16;
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                const int     ct = t < a.T ? t : 0;
                const float * xp = a.x + (int64_t) ct * a.ldx + xo;
                float         x0, x1, x2, x3;
                q4d_ld4_x(xp, xa16, x0, x1, x2, x3);
                float s = v0 * x0;
                s       = q4_fma(v1, x1, s);
                s       = q4_fma(v2, x2, s);
                s       = q4_fma(v3, x3, s);
                acc[t]  = q4_fma(d, s, acc[t]);
            }
        }
    }
    float * red = reinterpret_cast<float *>(lds);
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float s16 = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
        if (l16 == 0) {
            red[t * 16 + p_id] = s16;
        }
    }
    q4_sync(it);
    if (live && tid == 0) {
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (t < a.T) {
                float v = red[t * 16];
                Q4_UNROLL
                for (int k = 1; k < 16; ++k) {
                    v = v + red[t * 16 + k];
                }
                q4k_mm_store<q4::T_Q8_0>(a, r, t, v);
            }
        }
    }
}

template <int RPB, int TC> void launch_dec_q4k_sg16(sycl::queue & q, const q4a_mm & a, size_t grid) {
    constexpr int nt = RPB * 16;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_q4k_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                q4s_dec_q4k_sg16_body<RPB, TC>(q4_item(ndi), a, 0);
            });
    });
}

template <int RPB, int TC>
void launch_dec_q4k_multi_sg16(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                               size_t grid) {
    constexpr int nt = RPB * 16;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_q4k_multi_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                const q4_item it(ndi);
                const int     bx = it.bx();
                if (bx < s0) {
                    q4s_dec_q4k_sg16_body<RPB, TC>(it, a, 0);
                } else if (bx < s0 + s1) {
                    q4s_dec_q4k_sg16_body<RPB, TC>(it, b, s0);
                } else {
                    q4s_dec_q4k_sg16_body<RPB, TC>(it, c, s0 + s1);
                }
            });
    });
}

template <int RPB, int TC> void launch_dec_q5k_sg16(sycl::queue & q, const q4a_mm & a, size_t grid) {
    constexpr int nt = RPB * 16;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_q5k_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                q4s_dec_q5k_sg16_body<RPB, TC>(q4_item(ndi), a, 0);
            });
    });
}

template <int RPB, int TC>
void launch_dec_q5k_multi_sg16(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                               size_t grid) {
    constexpr int nt = RPB * 16;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_q5k_multi_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                const q4_item it(ndi);
                const int     bx = it.bx();
                if (bx < s0) {
                    q4s_dec_q5k_sg16_body<RPB, TC>(it, a, 0);
                } else if (bx < s0 + s1) {
                    q4s_dec_q5k_sg16_body<RPB, TC>(it, b, s0);
                } else {
                    q4s_dec_q5k_sg16_body<RPB, TC>(it, c, s0 + s1);
                }
            });
    });
}

template <int RPB, int TC>
void launch_shexp_q5k_sg16(sycl::queue & q, const q4a_mm & gate, const q4a_mm & up, float * y, size_t grid) {
    constexpr int nt = RPB * 16;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_shexp_gu_swiglu_q5k_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                q4s_shexp_gu_swiglu_q5k_sg16_body<RPB, TC>(q4_item(ndi), gate, up, y);
            });
    });
}

template <int TC> void launch_dec_q8_0_sg16(sycl::queue & q, const q4a_mm & a, size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_q8_0_sg16<TC>>(
            q4s_range(grid, 1, 1, q4k_dec_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                q4s_dec_q8_0_sg16_body<TC>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}
#endif

template <int G32, int TC> void launch_dec_f32(sycl::queue & q, const q4a_mm & a, size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_f32<G32, TC>>(q4s_range(grid, 1, 1, q4k_dec_nt),
                                               [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                                                   q4k_dec_f32<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, 0);
                                               });
    });
}

template <int G32, int TC>
void launch_dec_f32_multi(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                          size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_f32_multi<G32, TC>>(
            q4s_range(grid, 1, 1, q4k_dec_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                q4k_dec_f32_multi<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, b, c, s0, s1);
            });
    });
}

template <int G32, int TC> void launch_dec_bf16(sycl::queue & q, const q4a_mm & a, size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_bf16<G32, TC>>(q4s_range(grid, 1, 1, q4k_dec_nt),
                                                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                                                    q4k_dec_bf16<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, 0);
                                                });
    });
}

template <int G32, int TC>
void launch_dec_bf16_multi(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                           size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_bf16_multi<G32, TC>>(
            q4s_range(grid, 1, 1, q4k_dec_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                q4k_dec_bf16_multi<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, b, c, s0, s1);
            });
    });
}

#if Q4_SYCL_SG != 16
template <int G32, int TC> void launch_dec_q4k(sycl::queue & q, const q4a_mm & a, size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_q4k<G32, TC>>(q4s_range(grid, 1, 1, q4k_dec_nt),
                                               [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                                                   q4k_dec_q4k<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, 0);
                                               });
    });
}

template <int G32, int TC>
void launch_dec_q4k_multi(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                          size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_q4k_multi<G32, TC>>(
            q4s_range(grid, 1, 1, q4k_dec_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                q4k_dec_q4k_multi<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, b, c, s0, s1);
            });
    });
}

template <int G32, int TC> void launch_dec_q5k(sycl::queue & q, const q4a_mm & a, size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_q5k<G32, TC>>(q4s_range(grid, 1, 1, q4k_dec_nt),
                                               [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                                                   q4k_dec_q5k<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, 0);
                                               });
    });
}

template <int G32, int TC>
void launch_dec_q5k_multi(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                          size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_q5k_multi<G32, TC>>(
            q4s_range(grid, 1, 1, q4k_dec_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                q4k_dec_q5k_multi<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a, b, c, s0, s1);
            });
    });
}
#endif

template <int G32, int TC> void launch_dec_q8_0(sycl::queue & q, const q4a_mm & a, size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_q8_0<G32, TC>>(q4s_range(grid, 1, 1, q4k_dec_nt),
                                                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                                                    q4k_dec_q8_0<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                                });
    });
}

#if Q4_SYCL_SG != 16
template <int G32, int TC>
void launch_shexp_q5k(sycl::queue & q, const q4a_mm & gate, const q4a_mm & up, float * y, size_t grid,
                      size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_shexp_gu_swiglu_q5k<G32, TC>>(
            q4s_range(grid, 1, 1, q4k_dec_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                q4k_shexp_gu_swiglu_q5k<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), gate, up, y);
            });
    });
}
#endif

}  // namespace

bool q4s_dec_mm_supported(const q4a_mm & a) { return q4g_dec_mm_supported(a); }

void q4s_dec_mm(sycl::queue & q, const q4a_mm & a, int n_cu) {
    q4a_check_mm(a, "gemv");
    const int    tc      = q4_gemv_tc(a.T);
    const size_t lds     = (size_t) (16 * tc) * sizeof(float);
    const int    min_f32 = n_cu > 80 ? std::max(2048, 16 * n_cu) : 2048;
    if (a.w.type == q4::T_F32) {
        const int    g32  = a.w.n_out >= min_f32 ? 1 : 4;
        const int    rpb  = 8 / g32;
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#define Q4S_DF32(TC)                                             if (g32 == 1) {                                                  launch_dec_f32<1, TC>(q, a, grid, lds);                  } else {                                                         launch_dec_f32<4, TC>(q, a, grid, lds);                  }
        switch (tc) {
            case 1: Q4S_DF32(1); break;
            case 2: Q4S_DF32(2); break;
            case 4: Q4S_DF32(4); break;
            default: Q4S_DF32(8); break;
        }
#undef Q4S_DF32
    } else if (a.w.type == q4::T_BF16) {
        const int    g32  = a.w.n_out >= min_f32 ? 1 : 4;
        const int    rpb  = 8 / g32;
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#define Q4S_DBF16(TC)                                            if (g32 == 1) {                                                  launch_dec_bf16<1, TC>(q, a, grid, lds);                 } else {                                                         launch_dec_bf16<4, TC>(q, a, grid, lds);                 }
        switch (tc) {
            case 1: Q4S_DBF16(1); break;
            case 2: Q4S_DBF16(2); break;
            case 4: Q4S_DBF16(4); break;
            default: Q4S_DBF16(8); break;
        }
#undef Q4S_DBF16
    } else if (a.w.type == q4::T_Q4_K) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(a.w.n_out, n_cu);
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#    define Q4S_DQ4K_SG16(TC)                                        \
        if (rpb == 8) {                                              \
            launch_dec_q4k_sg16<8, TC>(q, a, grid);                  \
        } else if (rpb == 4) {                                       \
            launch_dec_q4k_sg16<4, TC>(q, a, grid);                  \
        } else {                                                     \
            launch_dec_q4k_sg16<2, TC>(q, a, grid);                  \
        }
        switch (tc) {
            case 1: Q4S_DQ4K_SG16(1); break;
            case 2: Q4S_DQ4K_SG16(2); break;
            case 4: Q4S_DQ4K_SG16(4); break;
            default: Q4S_DQ4K_SG16(8); break;
        }
#    undef Q4S_DQ4K_SG16
#else
        const int    nb     = a.w.n_in / 256;
        const int    min_qk = n_cu > 80 ? std::max(4096, 16 * n_cu) : 4096;
        const int    g32    = a.w.n_out >= min_qk ? 1 : (nb >= 4 ? 4 : (nb >= 2 ? 2 : 1));
        const int    rpb    = 8 / g32;
        const size_t grid   = (size_t) ((a.w.n_out + rpb - 1) / rpb);
        const size_t qlds   = (g32 == 1 ? (size_t) (256 * tc) : (size_t) (16 * tc)) * sizeof(float);
#    define Q4S_DQ4K(TC)                                             \
        if (g32 == 1) {                                              \
            launch_dec_q4k<1, TC>(q, a, grid, qlds);                 \
        } else if (g32 == 2) {                                       \
            launch_dec_q4k<2, TC>(q, a, grid, qlds);                 \
        } else {                                                     \
            launch_dec_q4k<4, TC>(q, a, grid, qlds);                 \
        }
        switch (tc) {
            case 1: Q4S_DQ4K(1); break;
            case 2: Q4S_DQ4K(2); break;
            case 4: Q4S_DQ4K(4); break;
            default: Q4S_DQ4K(8); break;
        }
#    undef Q4S_DQ4K
#endif
    } else if (a.w.type == q4::T_Q5_K) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(a.w.n_out, n_cu);
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#    define Q4S_DQ5K_SG16(TC)                                        \
        if (rpb == 8) {                                              \
            launch_dec_q5k_sg16<8, TC>(q, a, grid);                  \
        } else if (rpb == 4) {                                       \
            launch_dec_q5k_sg16<4, TC>(q, a, grid);                  \
        } else {                                                     \
            launch_dec_q5k_sg16<2, TC>(q, a, grid);                  \
        }
        switch (tc) {
            case 1: Q4S_DQ5K_SG16(1); break;
            case 2: Q4S_DQ5K_SG16(2); break;
            case 4: Q4S_DQ5K_SG16(4); break;
            default: Q4S_DQ5K_SG16(8); break;
        }
#    undef Q4S_DQ5K_SG16
#else
        const int    nb     = a.w.n_in / 256;
        const int    min_qk = n_cu > 80 ? std::max(4096, 16 * n_cu) : 4096;
        const int    g32    = a.w.n_out >= min_qk ? 1 : (nb >= 4 ? 4 : (nb >= 2 ? 2 : 1));
        const int    rpb    = 8 / g32;
        const size_t grid   = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#    define Q4S_DQ5K(TC)                                             \
        if (g32 == 1) {                                              \
            launch_dec_q5k<1, TC>(q, a, grid, lds);                  \
        } else if (g32 == 2) {                                       \
            launch_dec_q5k<2, TC>(q, a, grid, lds);                  \
        } else {                                                     \
            launch_dec_q5k<4, TC>(q, a, grid, lds);                  \
        }
        switch (tc) {
            case 1: Q4S_DQ5K(1); break;
            case 2: Q4S_DQ5K(2); break;
            case 4: Q4S_DQ5K(4); break;
            default: Q4S_DQ5K(8); break;
        }
#    undef Q4S_DQ5K
#endif
    } else if (a.w.type == q4::T_Q8_0) {
        const size_t grid = (size_t) a.w.n_out;
#if Q4_SYCL_SG == 16
        const bool fast_q8 = ((a.w.n_in / 32) & 1) == 0 && (a.w.row_bytes & 3u) == 0u && a.w.experts == nullptr &&
                             a.w.data != nullptr && ((uintptr_t) a.w.data & 3u) == 0u;
        if (fast_q8) {
            switch (tc) {
                case 1: launch_dec_q8_0_sg16<1>(q, a, grid, lds); break;
                case 2: launch_dec_q8_0_sg16<2>(q, a, grid, lds); break;
                case 4: launch_dec_q8_0_sg16<4>(q, a, grid, lds); break;
                default: launch_dec_q8_0_sg16<8>(q, a, grid, lds); break;
            }
            return;
        }
#endif
        switch (tc) {
            case 1: launch_dec_q8_0<8, 1>(q, a, grid, lds); break;
            case 2: launch_dec_q8_0<8, 2>(q, a, grid, lds); break;
            case 4: launch_dec_q8_0<8, 4>(q, a, grid, lds); break;
            default: launch_dec_q8_0<8, 8>(q, a, grid, lds); break;
        }
    } else {
        throw q4::error("q4s_dec_mm: unsupported type");
    }
}

bool q4s_dec_mm_multi_supported(const q4a_mm * a, int n) {
    return q4g_dec_mm_multi_supported(a, n) && a[0].w.type != q4::T_Q8_0;
}

void q4s_dec_mm_multi(sycl::queue & q, const q4a_mm * a, int n, int n_cu) {
    q4a_mm b[3]    = {};
    int    tot_out = 0;
    for (int i = 0; i < n; ++i) {
        q4a_check_mm(a[i], "gemv");
        b[i]     = a[i];
        tot_out += a[i].w.n_out;
    }
    const uint32_t ty      = a[0].w.type;
    const int      tc      = q4_gemv_tc(a[0].T);
    const size_t   lds     = (size_t) (16 * tc) * sizeof(float);
    const int      min_f32 = n_cu > 80 ? std::max(2048, 16 * n_cu) : 2048;
    if (ty == q4::T_F32) {
        const int    g32  = tot_out >= min_f32 ? 1 : 4;
        const int    rpb  = 8 / g32;
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#define Q4S_DM_F32(TC)                                                              if (g32 == 1) {                                                                     launch_dec_f32_multi<1, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);        } else {                                                                            launch_dec_f32_multi<4, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);        }
        switch (tc) {
            case 1: Q4S_DM_F32(1); break;
            case 2: Q4S_DM_F32(2); break;
            case 4: Q4S_DM_F32(4); break;
            default: Q4S_DM_F32(8); break;
        }
#undef Q4S_DM_F32
    } else if (ty == q4::T_BF16) {
        const int    g32  = tot_out >= min_f32 ? 1 : 4;
        const int    rpb  = 8 / g32;
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#define Q4S_DM_BF16(TC)                                                             if (g32 == 1) {                                                                     launch_dec_bf16_multi<1, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);       } else {                                                                            launch_dec_bf16_multi<4, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);       }
        switch (tc) {
            case 1: Q4S_DM_BF16(1); break;
            case 2: Q4S_DM_BF16(2); break;
            case 4: Q4S_DM_BF16(4); break;
            default: Q4S_DM_BF16(8); break;
        }
#undef Q4S_DM_BF16
    } else if (ty == q4::T_Q4_K) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(tot_out, n_cu);
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#    define Q4S_DM_Q4K_SG16(TC)                                                     \
        if (rpb == 8) {                                                             \
            launch_dec_q4k_multi_sg16<8, TC>(q, b[0], b[1], b[2], s0, s1, grid);    \
        } else if (rpb == 4) {                                                      \
            launch_dec_q4k_multi_sg16<4, TC>(q, b[0], b[1], b[2], s0, s1, grid);    \
        } else {                                                                    \
            launch_dec_q4k_multi_sg16<2, TC>(q, b[0], b[1], b[2], s0, s1, grid);    \
        }
        switch (tc) {
            case 1: Q4S_DM_Q4K_SG16(1); break;
            case 2: Q4S_DM_Q4K_SG16(2); break;
            case 4: Q4S_DM_Q4K_SG16(4); break;
            default: Q4S_DM_Q4K_SG16(8); break;
        }
#    undef Q4S_DM_Q4K_SG16
#else
        const int    nb     = a[0].w.n_in / 256;
        const int    min_qk = n_cu > 80 ? std::max(4096, 16 * n_cu) : 4096;
        const int    g32    = tot_out >= min_qk ? 1 : (nb >= 4 ? 4 : (nb >= 2 ? 2 : 1));
        const int    rpb    = 8 / g32;
        const int    s0     = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1     = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2     = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid   = (size_t) (s0 + s1 + s2);
        const size_t qlds   = (g32 == 1 ? (size_t) (256 * tc) : (size_t) (16 * tc)) * sizeof(float);
#    define Q4S_DM_Q4K(TC)                                                              \
        if (g32 == 1) {                                                                 \
            launch_dec_q4k_multi<1, TC>(q, b[0], b[1], b[2], s0, s1, grid, qlds);       \
        } else if (g32 == 2) {                                                          \
            launch_dec_q4k_multi<2, TC>(q, b[0], b[1], b[2], s0, s1, grid, qlds);       \
        } else {                                                                        \
            launch_dec_q4k_multi<4, TC>(q, b[0], b[1], b[2], s0, s1, grid, qlds);       \
        }
        switch (tc) {
            case 1: Q4S_DM_Q4K(1); break;
            case 2: Q4S_DM_Q4K(2); break;
            case 4: Q4S_DM_Q4K(4); break;
            default: Q4S_DM_Q4K(8); break;
        }
#    undef Q4S_DM_Q4K
#endif
    } else if (ty == q4::T_Q5_K) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(tot_out, n_cu);
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#    define Q4S_DM_Q5K_SG16(TC)                                                     \
        if (rpb == 8) {                                                             \
            launch_dec_q5k_multi_sg16<8, TC>(q, b[0], b[1], b[2], s0, s1, grid);    \
        } else if (rpb == 4) {                                                      \
            launch_dec_q5k_multi_sg16<4, TC>(q, b[0], b[1], b[2], s0, s1, grid);    \
        } else {                                                                    \
            launch_dec_q5k_multi_sg16<2, TC>(q, b[0], b[1], b[2], s0, s1, grid);    \
        }
        switch (tc) {
            case 1: Q4S_DM_Q5K_SG16(1); break;
            case 2: Q4S_DM_Q5K_SG16(2); break;
            case 4: Q4S_DM_Q5K_SG16(4); break;
            default: Q4S_DM_Q5K_SG16(8); break;
        }
#    undef Q4S_DM_Q5K_SG16
#else
        const int    nb     = a[0].w.n_in / 256;
        const int    min_qk = n_cu > 80 ? std::max(4096, 16 * n_cu) : 4096;
        const int    g32    = tot_out >= min_qk ? 1 : (nb >= 4 ? 4 : (nb >= 2 ? 2 : 1));
        const int    rpb  = 8 / g32;
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#    define Q4S_DM_Q5K(TC)                                                              \
        if (g32 == 1) {                                                                 \
            launch_dec_q5k_multi<1, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);        \
        } else if (g32 == 2) {                                                          \
            launch_dec_q5k_multi<2, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);        \
        } else {                                                                        \
            launch_dec_q5k_multi<4, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);        \
        }
        switch (tc) {
            case 1: Q4S_DM_Q5K(1); break;
            case 2: Q4S_DM_Q5K(2); break;
            case 4: Q4S_DM_Q5K(4); break;
            default: Q4S_DM_Q5K(8); break;
        }
#    undef Q4S_DM_Q5K
#endif
    } else {
        throw q4::error("q4s_dec_mm_multi: unsupported type");
    }
}

bool q4s_shexp_gu_swiglu_supported(const q4a_mm & gate, const q4a_mm & up, const float * y) {
    return q4g_shexp_gu_swiglu_supported(gate, up, y);
}

void q4s_shexp_gu_swiglu(sycl::queue & q, const q4a_mm & gate, const q4a_mm & up, float * y, int n_cu) {
    q4a_check_mm(gate, "gemv");
    q4a_check_mm(up, "gemv");
    const int tc = q4_gemv_tc(gate.T);
#if Q4_SYCL_SG == 16
    const int    rpb  = q4s_sg16_rpb(gate.w.n_out, n_cu);
    const size_t grid = (size_t) ((gate.w.n_out + rpb - 1) / rpb);
#    define Q4S_SHEXP_SG16(TC)                                        \
        if (rpb == 8) {                                               \
            launch_shexp_q5k_sg16<8, TC>(q, gate, up, y, grid);       \
        } else if (rpb == 4) {                                        \
            launch_shexp_q5k_sg16<4, TC>(q, gate, up, y, grid);       \
        } else {                                                      \
            launch_shexp_q5k_sg16<2, TC>(q, gate, up, y, grid);       \
        }
    switch (tc) {
        case 1: Q4S_SHEXP_SG16(1); break;
        case 2: Q4S_SHEXP_SG16(2); break;
        case 4: Q4S_SHEXP_SG16(4); break;
        default: Q4S_SHEXP_SG16(8); break;
    }
#    undef Q4S_SHEXP_SG16
#else
    (void) n_cu;
    const int    rpb  = 2;
    const size_t grid = (size_t) ((gate.w.n_out + rpb - 1) / rpb);
    const size_t lds  = (size_t) (32 * tc) * sizeof(float);
    switch (tc) {
        case 1: launch_shexp_q5k<4, 1>(q, gate, up, y, grid, lds); break;
        case 2: launch_shexp_q5k<4, 2>(q, gate, up, y, grid, lds); break;
        case 4: launch_shexp_q5k<4, 4>(q, gate, up, y, grid, lds); break;
        default: launch_shexp_q5k<4, 8>(q, gate, up, y, grid, lds); break;
    }
#endif
}

void q4s_dec_mm_check(sycl::queue & q) {
#define Q4S_DEC_CHK_TC(K, G, NAME)                                          \
    q4s_check_kernel<K<G, 1>>(q, q4k_dec_nt, NAME "<" #G ", 1>");           \
    q4s_check_kernel<K<G, 2>>(q, q4k_dec_nt, NAME "<" #G ", 2>");           \
    q4s_check_kernel<K<G, 4>>(q, q4k_dec_nt, NAME "<" #G ", 4>");           \
    q4s_check_kernel<K<G, 8>>(q, q4k_dec_nt, NAME "<" #G ", 8>");
    Q4S_DEC_CHK_TC(q4s_k_dec_f32, 1, "q4k_dec_f32")
    Q4S_DEC_CHK_TC(q4s_k_dec_f32, 4, "q4k_dec_f32")
    Q4S_DEC_CHK_TC(q4s_k_dec_f32_multi, 1, "q4k_dec_f32_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_f32_multi, 4, "q4k_dec_f32_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_bf16, 1, "q4k_dec_bf16")
    Q4S_DEC_CHK_TC(q4s_k_dec_bf16, 4, "q4k_dec_bf16")
    Q4S_DEC_CHK_TC(q4s_k_dec_bf16_multi, 1, "q4k_dec_bf16_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_bf16_multi, 4, "q4k_dec_bf16_multi")
#if Q4_SYCL_SG == 16
#    define Q4S_DEC_CHK_SG16_RPB(K, RPB, NAME)                                     \
        q4s_check_kernel<K<RPB, 1>>(q, (RPB) * 16, NAME "<" #RPB ", 1>");          \
        q4s_check_kernel<K<RPB, 2>>(q, (RPB) * 16, NAME "<" #RPB ", 2>");          \
        q4s_check_kernel<K<RPB, 4>>(q, (RPB) * 16, NAME "<" #RPB ", 4>");          \
        q4s_check_kernel<K<RPB, 8>>(q, (RPB) * 16, NAME "<" #RPB ", 8>");
#    define Q4S_DEC_CHK_SG16_ALL(K, NAME)                                          \
        Q4S_DEC_CHK_SG16_RPB(K, 8, NAME)                                           \
        Q4S_DEC_CHK_SG16_RPB(K, 4, NAME)                                           \
        Q4S_DEC_CHK_SG16_RPB(K, 2, NAME)
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_q4k_sg16, "q4s_dec_q4k_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_q4k_multi_sg16, "q4s_dec_q4k_multi_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_q5k_sg16, "q4s_dec_q5k_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_q5k_multi_sg16, "q4s_dec_q5k_multi_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_shexp_gu_swiglu_q5k_sg16, "q4s_shexp_gu_swiglu_q5k_sg16")
    q4s_check_kernel<q4s_k_dec_q8_0_sg16<1>>(q, q4k_dec_nt, "q4s_dec_q8_0_sg16<1>");
    q4s_check_kernel<q4s_k_dec_q8_0_sg16<2>>(q, q4k_dec_nt, "q4s_dec_q8_0_sg16<2>");
    q4s_check_kernel<q4s_k_dec_q8_0_sg16<4>>(q, q4k_dec_nt, "q4s_dec_q8_0_sg16<4>");
    q4s_check_kernel<q4s_k_dec_q8_0_sg16<8>>(q, q4k_dec_nt, "q4s_dec_q8_0_sg16<8>");
#    undef Q4S_DEC_CHK_SG16_ALL
#    undef Q4S_DEC_CHK_SG16_RPB
#else
    Q4S_DEC_CHK_TC(q4s_k_dec_q4k, 1, "q4k_dec_q4k")
    Q4S_DEC_CHK_TC(q4s_k_dec_q4k, 2, "q4k_dec_q4k")
    Q4S_DEC_CHK_TC(q4s_k_dec_q4k, 4, "q4k_dec_q4k")
    Q4S_DEC_CHK_TC(q4s_k_dec_q4k_multi, 1, "q4k_dec_q4k_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_q4k_multi, 2, "q4k_dec_q4k_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_q4k_multi, 4, "q4k_dec_q4k_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_q5k, 1, "q4k_dec_q5k")
    Q4S_DEC_CHK_TC(q4s_k_dec_q5k, 2, "q4k_dec_q5k")
    Q4S_DEC_CHK_TC(q4s_k_dec_q5k, 4, "q4k_dec_q5k")
    Q4S_DEC_CHK_TC(q4s_k_dec_q5k_multi, 1, "q4k_dec_q5k_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_q5k_multi, 2, "q4k_dec_q5k_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_q5k_multi, 4, "q4k_dec_q5k_multi")
    Q4S_DEC_CHK_TC(q4s_k_shexp_gu_swiglu_q5k, 4, "q4k_shexp_gu_swiglu_q5k")
#endif
    Q4S_DEC_CHK_TC(q4s_k_dec_q8_0, 8, "q4k_dec_q8_0")
#undef Q4S_DEC_CHK_TC
}
