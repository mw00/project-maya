// Project Maya - Maya-Core
//
// sycl/q4s_dec_mm.cpp - SYCL launchers for coalesced T = 1..8 exact FP32 dense decode GEMVs and fused
// shared-expert gate+up+SwiGLU (gpu/q4k_dec_mm.h).

#include "q4s_dec_mm.h"
#include "q4s_dec_helpers.h"
#include "q4s_xmx_info.h"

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
template <int RPB, int TC> class q4s_k_dec_bf16_sg16;
template <int RPB, int TC> class q4s_k_dec_bf16_multi_sg16;
template <int RPB, int TC> class q4s_k_dec_q4k_sg16;
template <int RPB, int TC> class q4s_k_dec_q4k_multi_sg16;
template <int RPB, int TC> class q4s_k_dec_q5k_sg16;
template <int RPB, int TC> class q4s_k_dec_q5k_multi_sg16;
template <int RPB, int TC> class q4s_k_dec_q6k_sg16;
template <int RPB, int TC> class q4s_k_dec_q6k_multi_sg16;
template <int RPB, int TC> class q4s_k_dec_q8_0_row_sg16;
template <int RPB, int TC> class q4s_k_dec_q8_0_multi_sg16;
template <int RPB, int TC> class q4s_k_dec_mxfp4_sg16;
template <int RPB, int TC> class q4s_k_dec_mxfp4_multi_sg16;
template <int RPB, int TC> class q4s_k_dec_nvfp4_sg16;
template <int RPB, int TC> class q4s_k_dec_nvfp4_multi_sg16;
template <int RPB, int TC> class q4s_k_dec_q4_0_sg16;
template <int RPB, int TC> class q4s_k_dec_q4_0_multi_sg16;
template <int RPB, int TC> class q4s_k_dec_iq2_xxs_sg16;
template <int RPB, int TC> class q4s_k_dec_iq2_xxs_multi_sg16;
template <int RPB, int TC> class q4s_k_dec_iq2_s_sg16;
template <int RPB, int TC> class q4s_k_dec_iq2_s_multi_sg16;
template <int RPB, int TC> class q4s_k_dec_iq3_xxs_sg16;
template <int RPB, int TC> class q4s_k_dec_iq3_xxs_multi_sg16;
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
inline void q4s_dec_q4k_sg16_body(const q4_item & it, const q4a_mm & a, int bx0, int r_mul = 1) {
    const int             tid  = it.tid();
    const int             sgi  = tid >> 4;
    const int             l16  = tid & 15;
    const uint8_t *       base = q4d_expert(a.w, 0);
    if (base == nullptr) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const bool            xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    const int             nb   = a.w.n_in / 256;
    const int             j64  = l16 >> 2;
    const int             o    = (l16 & 3) * 8;
    if constexpr (TC == 1) {
        if (r_mul == 2) {
            const int r0 = ((it.bx() - bx0) * RPB + sgi) * 2;
            if (r0 >= a.w.n_out) return;
            const int       r1   = r0 + 1;
            const bool      has1 = r1 < a.w.n_out;
            const uint8_t * row0 = base + (uint64_t) r0 * a.w.row_bytes;
            const uint8_t * row1 = has1 ? (base + (uint64_t) r1 * a.w.row_bytes) : row0;
            const bool      a4   = (((uintptr_t) row0 | (uintptr_t) row1) & 3u) == 0u;
            const bool      a8   = (((uintptr_t) row0 | (uintptr_t) row1) & 7u) == 0u;
            float           acc0 = 0.0f;
            float           acc1 = 0.0f;
            for (int bi = 0; bi < nb; ++bi) {
                const uint8_t * b0   = row0 + (uint64_t) bi * 144u;
                const uint8_t * b1   = row1 + (uint64_t) bi * 144u;
                const uint32_t  hdr0 = l16 < 4 ? (a4 ? q4q_ld32(b0 + 4 * l16) : q4d_le32(b0 + 4 * l16)) : 0u;
                const uint32_t  hdr1 = l16 < 4 ? (a4 ? q4q_ld32(b1 + 4 * l16) : q4d_le32(b1 + 4 * l16)) : 0u;
                uint32_t        q4a0, q4b0, q4a1, q4b1;
                q4s_ld_q8_2(b0 + 16 + 8 * l16, a8, q4a0, q4b0);
                q4s_ld_q8_2(b1 + 16 + 8 * l16, a8, q4a1, q4b1);

                const int     xoff = bi * 256 + 64 * j64 + o;
                const float * xlo  = a.x + xoff;
                float         l0, l1, l2, l3, l4, l5, l6, l7;
                float         h0, h1, h2, h3, h4, h5, h6, h7;
                q4d_ld4_x(xlo, xa16, l0, l1, l2, l3);
                q4d_ld4_x(xlo + 4, xa16, l4, l5, l6, l7);
                q4d_ld4_x(xlo + 32, xa16, h0, h1, h2, h3);
                q4d_ld4_x(xlo + 36, xa16, h4, h5, h6, h7);
                const float sl = ((l0 + l1) + (l2 + l3)) + ((l4 + l5) + (l6 + l7));
                const float sh = ((h0 + h1) + (h2 + h3)) + ((h4 + h5) + (h6 + h7));

                auto dot_row = [&](uint32_t hdr, uint32_t q4a, uint32_t q4b, float & acc) {
                    const uint32_t dm  = sycl::select_from_group(sg, hdr, 0);
                    const uint32_t sw0 = sycl::select_from_group(sg, hdr, 1);
                    const uint32_t sw1 = sycl::select_from_group(sg, hdr, 2);
                    const uint32_t sw2 = sycl::select_from_group(sg, hdr, 3);
                    const float    d   = q4_f16_to_f32((uint16_t) (dm & 0xffffu));
                    const float    dmn = q4_f16_to_f32((uint16_t) (dm >> 16));
                    int            sc0, mn0, sc1, mn1;
                    q4s_k4_sc_pair(sw0, sw1, sw2, j64, sc0, mn0, sc1, mn1);
                    float slo = (float) (q4a & 15u) * l0;
                    slo       = q4_fma((float) ((q4a >> 8) & 15u), l1, slo);
                    slo       = q4_fma((float) ((q4a >> 16) & 15u), l2, slo);
                    slo       = q4_fma((float) ((q4a >> 24) & 15u), l3, slo);
                    slo       = q4_fma((float) (q4b & 15u), l4, slo);
                    slo       = q4_fma((float) ((q4b >> 8) & 15u), l5, slo);
                    slo       = q4_fma((float) ((q4b >> 16) & 15u), l6, slo);
                    slo       = q4_fma((float) ((q4b >> 24) & 15u), l7, slo);
                    float shi = (float) ((q4a >> 4) & 15u) * h0;
                    shi       = q4_fma((float) ((q4a >> 12) & 15u), h1, shi);
                    shi       = q4_fma((float) ((q4a >> 20) & 15u), h2, shi);
                    shi       = q4_fma((float) ((q4a >> 28) & 15u), h3, shi);
                    shi       = q4_fma((float) ((q4b >> 4) & 15u), h4, shi);
                    shi       = q4_fma((float) ((q4b >> 12) & 15u), h5, shi);
                    shi       = q4_fma((float) ((q4b >> 20) & 15u), h6, shi);
                    shi       = q4_fma((float) ((q4b >> 28) & 15u), h7, shi);
                    acc       = q4_fma(d * (float) sc0, slo, acc);
                    acc       = q4_fma(-(dmn * (float) mn0), sl, acc);
                    acc       = q4_fma(d * (float) sc1, shi, acc);
                    acc       = q4_fma(-(dmn * (float) mn1), sh, acc);
                };
                dot_row(hdr0, q4a0, q4b0, acc0);
                dot_row(hdr1, q4a1, q4b1, acc1);
            }
            const float s0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>());
            const float s1 = sycl::reduce_over_group(sg, acc1, sycl::plus<float>());
            if (l16 == 0) {
                q4k_mm_store<q4::T_Q4_K>(a, r0, 0, s0);
                if (has1) q4k_mm_store<q4::T_Q4_K>(a, r1, 0, s1);
            }
            return;
        }
    }
    const int r = (it.bx() - bx0) * RPB + sgi;
    if (r >= a.w.n_out) {
        return;
    }
    const uint8_t *       row  = base + (uint64_t) r * a.w.row_bytes;
    const bool            a4   = ((uintptr_t) row & 3u) == 0u;
    const bool            a8   = ((uintptr_t) row & 7u) == 0u;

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

template <int RPB, int TC>
inline void q4s_dec_bf16_sg16_body(const q4_item & it, const q4a_mm & a, int bx0) {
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
    const bool            wa16 = ((uintptr_t) row & 15u) == 0u;
    const bool            xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    const int             n    = a.w.n_in;

    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    int base_i = 0;
    for (; base_i + 128 <= n; base_i += 128) {
        const int       off = base_i + l16 * 8;
        const uint8_t * wp  = row + (uint64_t) off * 2u;
        uint32_t        u0, u1, u2, u3;
        if (wa16) {
            const q4f_w4 u = q4f_ld16(wp);
            u0             = u.v[0];
            u1             = u.v[1];
            u2             = u.v[2];
            u3             = u.v[3];
        } else {
            u0 = q4d_le32(wp);
            u1 = q4d_le32(wp + 4);
            u2 = q4d_le32(wp + 8);
            u3 = q4d_le32(wp + 12);
        }
        const float w0 = q4_as_f32((u0 & 0xffffu) << 16);
        const float w1 = q4_as_f32(u0 & 0xffff0000u);
        const float w2 = q4_as_f32((u1 & 0xffffu) << 16);
        const float w3 = q4_as_f32(u1 & 0xffff0000u);
        const float w4 = q4_as_f32((u2 & 0xffffu) << 16);
        const float w5 = q4_as_f32(u2 & 0xffff0000u);
        const float w6 = q4_as_f32((u3 & 0xffffu) << 16);
        const float w7 = q4_as_f32(u3 & 0xffff0000u);
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const int     ct = t < a.T ? t : 0;
            const float * xp = a.x + (int64_t) ct * a.ldx + off;
            float         x0, x1, x2, x3, x4, x5, x6, x7;
            q4d_ld4_x(xp, xa16, x0, x1, x2, x3);
            q4d_ld4_x(xp + 4, xa16, x4, x5, x6, x7);
            float s = w0 * x0;
            s       = q4_fma(w1, x1, s);
            s       = q4_fma(w2, x2, s);
            s       = q4_fma(w3, x3, s);
            s       = q4_fma(w4, x4, s);
            s       = q4_fma(w5, x5, s);
            s       = q4_fma(w6, x6, s);
            s       = q4_fma(w7, x7, s);
            acc[t]  = acc[t] + s;
        }
    }
    for (int j = base_i + l16; j < n; j += 16) {
        const float wv = q4_as_f32(q4d_le16(row + (uint64_t) j * 2u) << 16);
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const int ct = t < a.T ? t : 0;
            acc[t]       = q4_fma(wv, a.x[(int64_t) ct * a.ldx + j], acc[t]);
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float s = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
        if (l16 == 0 && t < a.T) {
            q4k_mm_store<q4::T_BF16>(a, r, t, s);
        }
    }
}

template <int RPB, int TC>
inline void q4s_dec_q6k_sg16_body(const q4_item & it, const q4a_mm & a, int bx0) {
    const int       tid  = it.tid();
    const int       sgi  = tid >> 4;
    const int       l16  = tid & 15;
    const int       r    = (it.bx() - bx0) * RPB + sgi;
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr || r >= a.w.n_out) {
        return;
    }
    const sycl::sub_group sg     = it.ndi.get_sub_group();
    const uint8_t *       row    = base + (uint64_t) r * a.w.row_bytes;
    const bool            xa16   = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    const int             nb     = a.w.n_in / 256;
    const int             h      = l16 >> 3;
    const int             qq     = (l16 >> 1) & 3;
    const int             l_base = (l16 & 1) * 16;
    const int             ql_off = 64 * h + ((qq & 1) << 5) + l_base;
    const int             qh_off = 128 + 32 * h + l_base;
    const int             lo_sh  = (qq >> 1) << 2;
    const int             hi_sh  = 2 * qq;

    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    for (int bi = 0; bi < nb; ++bi) {
        const uint8_t * b     = row + (uint64_t) bi * 210u;
        const uint32_t  d_u16 = (l16 == 0) ? q4d_le16(b + 208) : 0u;
        const float     d     = q4_f16_to_f32((uint16_t) sycl::select_from_group(sg, d_u16, 0));
        const float     ds    = d * (float) (int) (int8_t) b[192 + l16];
        const uint8_t * qlp   = b + ql_off;
        const uint8_t * qhp   = b + qh_off;
        float           wv[16];
        Q4_UNROLL
        for (int k = 0; k < 4; ++k) {
            const uint32_t ql4 = q4d_le32(qlp + 4 * k);
            const uint32_t qh4 = q4d_le32(qhp + 4 * k);
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                const uint32_t lo = (ql4 >> (8 * j + lo_sh)) & 15u;
                const uint32_t hi = (qh4 >> (8 * j + hi_sh)) & 3u;
                wv[4 * k + j]     = (float) ((int) (lo | (hi << 4)) - 32);
            }
        }
        const int xoff = bi * 256 + l16 * 16;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const int     ct = t < a.T ? t : 0;
            const float * xp = a.x + (int64_t) ct * a.ldx + xoff;
            float         x0, x1, x2, x3;
            q4d_ld4_x(xp, xa16, x0, x1, x2, x3);
            float s = wv[0] * x0;
            s       = q4_fma(wv[1], x1, s);
            s       = q4_fma(wv[2], x2, s);
            s       = q4_fma(wv[3], x3, s);
            q4d_ld4_x(xp + 4, xa16, x0, x1, x2, x3);
            s = q4_fma(wv[4], x0, s);
            s = q4_fma(wv[5], x1, s);
            s = q4_fma(wv[6], x2, s);
            s = q4_fma(wv[7], x3, s);
            q4d_ld4_x(xp + 8, xa16, x0, x1, x2, x3);
            s = q4_fma(wv[8], x0, s);
            s = q4_fma(wv[9], x1, s);
            s = q4_fma(wv[10], x2, s);
            s = q4_fma(wv[11], x3, s);
            q4d_ld4_x(xp + 12, xa16, x0, x1, x2, x3);
            s      = q4_fma(wv[12], x0, s);
            s      = q4_fma(wv[13], x1, s);
            s      = q4_fma(wv[14], x2, s);
            s      = q4_fma(wv[15], x3, s);
            acc[t] = q4_fma(ds, s, acc[t]);
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float s = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
        if (l16 == 0 && t < a.T) {
            q4k_mm_store<q4::T_Q6_K>(a, r, t, s);
        }
    }
}

template <int RPB, int TC>
inline void q4s_dec_q8_0_row_sg16_body(const q4_item & it, const q4a_mm & a, int bx0, int r_mul = 1) {
    const int       tid  = it.tid();
    const int       sgi  = tid >> 4;
    const int       l16  = tid & 15;
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const bool            xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    if constexpr (TC == 1) {
        if (r_mul == 2) {
            const int r0 = ((it.bx() - bx0) * RPB + sgi) * 2;
            if (r0 >= a.w.n_out) return;
            const bool      has1 = (r0 + 1 < a.w.n_out);
            const uint8_t * row0 = base + (uint64_t) r0 * a.w.row_bytes;
            const uint8_t * row1 = has1 ? (row0 + a.w.row_bytes) : row0;
            float           acc0 = 0.0f, acc1 = 0.0f;
            q4s_dec::q8_0_2row_dot_sg16(sg, l16, row0, row1, a.w.n_in, xa16, a.x, acc0, acc1);
            const float s0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>());
            const float s1 = sycl::reduce_over_group(sg, acc1, sycl::plus<float>());
            if (l16 == 0) {
                q4k_mm_store<q4::T_Q8_0>(a, r0, 0, s0);
                if (has1) q4k_mm_store<q4::T_Q8_0>(a, r0 + 1, 0, s1);
            }
            return;
        }
    }
    const int r = (it.bx() - bx0) * RPB + sgi;
    if (r >= a.w.n_out) {
        return;
    }
    const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
    float           acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    q4s_dec::q8_0_row_dot_sg16<TC>(
        sg, l16, row, a.w.n_in, xa16, [&](int t) { return a.x + (int64_t) (t < a.T ? t : 0) * a.ldx; }, acc);
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float s = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
        if (l16 == 0 && t < a.T) {
            q4k_mm_store<q4::T_Q8_0>(a, r, t, s);
        }
    }
}

template <int RPB, int TC>
inline void q4s_dec_mxfp4_sg16_body(const q4_item & it, const q4a_mm & a, int bx0, int r_mul = 1) {
    const int       tid  = it.tid();
    const int       sgi  = tid >> 4;
    const int       l16  = tid & 15;
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const bool            xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    if constexpr (TC == 1) {
        if (r_mul == 2) {
            const int r0 = ((it.bx() - bx0) * RPB + sgi) * 2;
            if (r0 >= a.w.n_out) return;
            const bool      has1 = (r0 + 1 < a.w.n_out);
            const uint8_t * row0 = base + (uint64_t) r0 * a.w.row_bytes;
            const uint8_t * row1 = has1 ? (row0 + a.w.row_bytes) : row0;
            float           acc0 = 0.0f, acc1 = 0.0f;
            q4s_dec::mxfp4_2row_dot_sg16(sg, l16, row0, row1, a.w.n_in, xa16, a.x, acc0, acc1);
            const float s0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>());
            const float s1 = sycl::reduce_over_group(sg, acc1, sycl::plus<float>());
            if (l16 == 0) {
                q4k_mm_store<q4::T_MXFP4>(a, r0, 0, s0);
                if (has1) q4k_mm_store<q4::T_MXFP4>(a, r0 + 1, 0, s1);
            }
            return;
        }
    }
    const int r = (it.bx() - bx0) * RPB + sgi;
    if (r >= a.w.n_out) {
        return;
    }
    const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
    float           acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    q4s_dec::mxfp4_row_dot_sg16<TC>(
        sg, l16, row, a.w.n_in, xa16, [&](int t) { return a.x + (int64_t) (t < a.T ? t : 0) * a.ldx; }, acc);
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float s = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
        if (l16 == 0 && t < a.T) {
            q4k_mm_store<q4::T_MXFP4>(a, r, t, s);
        }
    }
}

template <int RPB, int TC>
inline void q4s_dec_q4_0_sg16_body(const q4_item & it, const q4a_mm & a, int bx0) {
    const int       tid  = it.tid();
    const int       sgi  = tid >> 4;
    const int       l16  = tid & 15;
    const int       r    = (it.bx() - bx0) * RPB + sgi;
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr || r >= a.w.n_out) {
        return;
    }
    const sycl::sub_group sg  = it.ndi.get_sub_group();
    const uint8_t *       row = base + (uint64_t) r * a.w.row_bytes;
    const int             nb  = a.w.n_in / 32;

    float acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    for (int bi = 0; bi < nb; ++bi) {
        const uint8_t * b  = row + (uint64_t) bi * 18u;
        const uint32_t  dh = (l16 == 0) ? q4d_le16(b) : 0u;
        const float     d  = q4_f16_to_f32((uint16_t) sycl::select_from_group(sg, dh, 0));
        const uint32_t  qb = b[2 + l16];
        const float     w0 = (float) ((int) (qb & 15u) - 8);
        const float     w1 = (float) ((int) (qb >> 4) - 8);
        const int       xo = bi * 32;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const int     ct = t < a.T ? t : 0;
            const float * xp = a.x + (int64_t) ct * a.ldx + xo;
            acc[t]           = q4_fma(d, q4_fma(w1, xp[16 + l16], w0 * xp[l16]), acc[t]);
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float s = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
        if (l16 == 0 && t < a.T) {
            q4k_mm_store<q4::T_Q4_0>(a, r, t, s);
        }
    }
}

template <int RPB, int TC>
inline void q4s_dec_nvfp4_sg16_body(const q4_item & it, const q4a_mm & a, int bx0, int r_mul = 1) {
    const int       tid  = it.tid();
    const int       sgi  = tid >> 4;
    const int       l16  = tid & 15;
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const bool            xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    if constexpr (TC == 1) {
        if (r_mul == 2) {
            const int r0 = ((it.bx() - bx0) * RPB + sgi) * 2;
            if (r0 >= a.w.n_out) return;
            const bool      has1 = (r0 + 1 < a.w.n_out);
            const uint8_t * row0 = base + (uint64_t) r0 * a.w.row_bytes;
            const uint8_t * row1 = has1 ? (row0 + a.w.row_bytes) : row0;
            float           acc0 = 0.0f, acc1 = 0.0f;
            q4s_dec::nvfp4_2row_dot_sg16(sg, l16, row0, row1, a.w.n_in, xa16, a.x, acc0, acc1);
            const float s0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>());
            const float s1 = sycl::reduce_over_group(sg, acc1, sycl::plus<float>());
            if (l16 == 0) {
                q4k_mm_store<q4::T_NVFP4>(a, r0, 0, s0);
                if (has1) q4k_mm_store<q4::T_NVFP4>(a, r0 + 1, 0, s1);
            }
            return;
        }
    }
    const int r = (it.bx() - bx0) * RPB + sgi;
    if (r >= a.w.n_out) {
        return;
    }
    const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
    float           acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    q4s_dec::nvfp4_row_dot_sg16<TC>(
        sg, l16, row, a.w.n_in, xa16, [&](int t) { return a.x + (int64_t) (t < a.T ? t : 0) * a.ldx; }, acc);
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float sv = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
        if (l16 == 0 && t < a.T) {
            q4k_mm_store<q4::T_NVFP4>(a, r, t, sv);
        }
    }
}

template <int RPB, int TC>
inline void q4s_dec_iq2_xxs_sg16_body(const q4_item & it, unsigned char * lds, const q4a_mm & a, int bx0,
                                      int r_mul = 1) {
    const int tid = it.tid();
    uint64_t * sm_iq2 = reinterpret_cast<uint64_t *>(lds);
    uint32_t * sm_sgn = reinterpret_cast<uint32_t *>(sm_iq2 + 256);
    constexpr int nt = RPB * 16;
    for (int i = tid; i < 256; i += nt) {
        sm_iq2[i] = mq::grids.twoRows256[i];
    }
    for (int i = tid; i < 128; i += nt) {
        sm_sgn[i] = mq::signs.evenMask[i];
    }
    q4_sync(it);

    const int       sgi  = tid >> 4;
    const int       l16  = tid & 15;
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const bool            xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    const int             r0   = ((it.bx() - bx0) * RPB + sgi) * r_mul;
    if constexpr (TC == 1) {
        if (r_mul >= 2) {
            for (int dr = 0; dr < r_mul; dr += 2) {
                const int ra = r0 + dr;
                if (ra >= a.w.n_out) break;
                const bool      has_b = (ra + 1 < a.w.n_out);
                const uint8_t * rowa  = base + (uint64_t) ra * a.w.row_bytes;
                const uint8_t * rowb  = has_b ? (rowa + a.w.row_bytes) : rowa;
                float           acca  = 0.0f, accb = 0.0f;
                q4s_dec::iq2_xxs_2row_dot_sg16(sg, l16, rowa, rowb, a.w.n_in, xa16, sm_iq2, sm_sgn, a.x, acca, accb);
                const float sa = sycl::reduce_over_group(sg, acca, sycl::plus<float>());
                const float sb = sycl::reduce_over_group(sg, accb, sycl::plus<float>());
                if (l16 == 0) {
                    q4k_mm_store<q4::T_IQ2_XXS>(a, ra, 0, sa);
                    if (has_b) q4k_mm_store<q4::T_IQ2_XXS>(a, ra + 1, 0, sb);
                }
            }
            return;
        }
    }
    for (int dr = 0; dr < r_mul; ++dr) {
        const int r = r0 + dr;
        if (r >= a.w.n_out) break;
        const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
        float           acc[TC];
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            acc[t] = 0.0f;
        }
        q4s_dec::iq2_xxs_row_dot_sg16<TC>(
            sg, l16, row, a.w.n_in, xa16, sm_iq2, sm_sgn,
            [&](int t) { return a.x + (int64_t) (t < a.T ? t : 0) * a.ldx; }, acc);
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const float s = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
            if (l16 == 0 && t < a.T) {
                q4k_mm_store<q4::T_IQ2_XXS>(a, r, t, s);
            }
        }
    }
}

template <int RPB, int TC>
inline void q4s_dec_iq2_s_sg16_body(const q4_item & it, unsigned char * lds, const q4a_mm & a, int bx0,
                                    int r_mul = 1) {
    const int tid    = it.tid();
    uint64_t * sm_iq2 = reinterpret_cast<uint64_t *>(lds);
    constexpr int nt = RPB * 16;
    for (int i = tid; i < 1024; i += nt) {
        sm_iq2[i] = mq::grids.twoRows1024[i];
    }
    q4_sync(it);

    const int       sgi  = tid >> 4;
    const int       l16  = tid & 15;
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const bool            xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    const int             nb   = a.w.n_in >> 8;
    const int             ib   = l16 >> 1;
    const int             l0   = (l16 & 1) * 2;
    const int             rr   = l0 >> 1;
    if constexpr (TC == 1) {
        if (r_mul == 4) {
            const int r0 = ((it.bx() - bx0) * RPB + sgi) * 4;
            if (r0 >= a.w.n_out) return;
            float           acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint8_t * rows[4];
            Q4_UNROLL
            for (int k = 0; k < 4; ++k) {
                const int rk = (r0 + k < a.w.n_out) ? (r0 + k) : r0;
                rows[k]      = base + (uint64_t) rk * a.w.row_bytes;
            }
            for (int bi = 0; bi < nb; ++bi) {
                const float * xp = a.x + bi * 256 + l16 * 16;
                float         x0, x1, x2, x3, x4, x5, x6, x7;
                float         y0, y1, y2, y3, y4, y5, y6, y7;
                q4s_dec::ld4_f32(xp, xa16, x0, x1, x2, x3);
                q4s_dec::ld4_f32(xp + 4, xa16, x4, x5, x6, x7);
                q4s_dec::ld4_f32(xp + 8, xa16, y0, y1, y2, y3);
                q4s_dec::ld4_f32(xp + 12, xa16, y4, y5, y6, y7);
                Q4_UNROLL
                for (int k = 0; k < 4; ++k) {
                    const uint8_t * b   = rows[k] + (uint64_t) bi * 82u;
                    const uint32_t  dh  = (l16 == 0) ? q4d_le16(b) : 0u;
                    const float     d   = q4_f16_to_f32((uint16_t) sycl::select_from_group(sg, dh, 0));
                    const uint32_t  qh  = b[66 + ib];
                    const uint32_t  sc  = ((uint32_t) b[74 + ib] >> (4 * rr)) & 15u;
                    const float     db  = d * (0.5f + (float) sc) * 0.25f;
                    const uint32_t  q01 = q4d_le16(b + 2 + 4 * ib + l0);
                    const uint32_t  s01 = q4d_le16(b + 34 + 4 * ib + l0);
                    const uint32_t  i0  = (q01 & 0xffu) | ((qh << (8 - 2 * l0)) & 0x300u);
                    const uint32_t  i1  = (q01 >> 8) | ((qh << (8 - 2 * (l0 + 1))) & 0x300u);
                    const uint64_t  gr0 = sm_iq2[i0];
                    const uint32_t  sg0 = s01 & 0xffu;
                    const uint64_t  gr1 = sm_iq2[i1];
                    const uint32_t  sg1 = s01 >> 8;
                    const float     s   = q4s_dec::iq2_dot8_vals(gr0, sg0, x0, x1, x2, x3, x4, x5, x6, x7) +
                                          q4s_dec::iq2_dot8_vals(gr1, sg1, y0, y1, y2, y3, y4, y5, y6, y7);
                    acc[k]              = q4_fma(db, s, acc[k]);
                }
            }
            Q4_UNROLL
            for (int k = 0; k < 4; ++k) {
                const float s = sycl::reduce_over_group(sg, acc[k], sycl::plus<float>());
                if (l16 == 0 && r0 + k < a.w.n_out) {
                    q4k_mm_store<q4::T_IQ2_S>(a, r0 + k, 0, s);
                }
            }
            return;
        }
    }
    const int r = (it.bx() - bx0) * RPB + sgi;
    if (r >= a.w.n_out) {
        return;
    }
    const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
    float           acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    for (int bi = 0; bi < nb; ++bi) {
        const uint8_t * b   = row + (uint64_t) bi * 82u;
        const uint32_t  dh  = (l16 == 0) ? q4d_le16(b) : 0u;
        const float     d   = q4_f16_to_f32((uint16_t) sycl::select_from_group(sg, dh, 0));
        const uint32_t  qh  = b[66 + ib];
        const uint32_t  sc  = ((uint32_t) b[74 + ib] >> (4 * rr)) & 15u;
        const float     db  = d * (0.5f + (float) sc) * 0.25f;
        const uint32_t  q01 = q4d_le16(b + 2 + 4 * ib + l0);
        const uint32_t  s01 = q4d_le16(b + 34 + 4 * ib + l0);
        const uint32_t  i0  = (q01 & 0xffu) | ((qh << (8 - 2 * l0)) & 0x300u);
        const uint32_t  i1  = (q01 >> 8) | ((qh << (8 - 2 * (l0 + 1))) & 0x300u);
        const uint64_t  gr0 = sm_iq2[i0];
        const uint32_t  sg0 = s01 & 0xffu;
        const uint64_t  gr1 = sm_iq2[i1];
        const uint32_t  sg1 = s01 >> 8;
        const int       xo  = bi * 256 + l16 * 16;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const float * xp = a.x + (int64_t) (t < a.T ? t : 0) * a.ldx + xo;
            acc[t] = q4_fma(db, q4s_dec::iq2_dot8_f4(gr0, sg0, xp, xa16) + q4s_dec::iq2_dot8_f4(gr1, sg1, xp + 8, xa16), acc[t]);
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float s = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
        if (l16 == 0 && t < a.T) {
            q4k_mm_store<q4::T_IQ2_S>(a, r, t, s);
        }
    }
}

template <int RPB, int TC>
inline void q4s_dec_iq3_xxs_sg16_body(const q4_item & it, unsigned char * lds, const q4a_mm & a, int bx0,
                                      int r_mul = 1) {
    const int tid     = it.tid();
    uint32_t * sm_iq3 = reinterpret_cast<uint32_t *>(lds);
    uint32_t * sm_sgn = sm_iq3 + 256;
    constexpr int nt  = RPB * 16;
    for (int i = tid; i < 256; i += nt) {
        sm_iq3[i] = mq::grids.threeRows256[i];
    }
    for (int i = tid; i < 128; i += nt) {
        sm_sgn[i] = mq::signs.evenMask[i];
    }
    q4_sync(it);

    const int       sgi  = tid >> 4;
    const int       l16  = tid & 15;
    const uint8_t * base = q4d_expert(a.w, 0);
    if (base == nullptr) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const bool            xa16 = ((uintptr_t) a.x & 15u) == 0u && ((a.ldx & 3) == 0);
    const int             nb   = a.w.n_in >> 8;
    const int             ib   = l16 >> 1;
    const int             l0   = (l16 & 1) * 2;
    if constexpr (TC == 1) {
        if (r_mul == 4) {
            const int r0 = ((it.bx() - bx0) * RPB + sgi) * 4;
            if (r0 >= a.w.n_out) return;
            float           acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const uint8_t * rows[4];
            Q4_UNROLL
            for (int k = 0; k < 4; ++k) {
                const int rk = (r0 + k < a.w.n_out) ? (r0 + k) : r0;
                rows[k]      = base + (uint64_t) rk * a.w.row_bytes;
            }
            for (int bi = 0; bi < nb; ++bi) {
                const float * xp = a.x + bi * 256 + l16 * 16;
                float         x0, x1, x2, x3, x4, x5, x6, x7;
                float         y0, y1, y2, y3, y4, y5, y6, y7;
                q4s_dec::ld4_f32(xp, xa16, x0, x1, x2, x3);
                q4s_dec::ld4_f32(xp + 4, xa16, x4, x5, x6, x7);
                q4s_dec::ld4_f32(xp + 8, xa16, y0, y1, y2, y3);
                q4s_dec::ld4_f32(xp + 12, xa16, y4, y5, y6, y7);
                Q4_UNROLL
                for (int k = 0; k < 4; ++k) {
                    const uint8_t * b   = rows[k] + (uint64_t) bi * 98u;
                    const uint32_t  dh  = (l16 == 0) ? q4d_le16(b) : 0u;
                    const float     d   = q4_f16_to_f32((uint16_t) sycl::select_from_group(sg, dh, 0));
                    const uint32_t  aux = q4d_le32(b + 66 + 4 * ib);
                    const float     db  = d * (0.5f + (float) (aux >> 28)) * 0.5f;
                    const uint32_t  sg0 = sm_sgn[(aux >> (7 * l0)) & 127u];
                    const uint32_t  sg1 = sm_sgn[(aux >> (7 * (l0 + 1))) & 127u];
                    const uint32_t  q4  = q4d_le32(b + 2 + 8 * ib + 2 * l0);
                    const uint32_t  g0a = sm_iq3[q4 & 0xffu];
                    const uint32_t  g0b = sm_iq3[(q4 >> 8) & 0xffu];
                    const uint32_t  g1a = sm_iq3[(q4 >> 16) & 0xffu];
                    const uint32_t  g1b = sm_iq3[q4 >> 24];
                    float           s   = q4s_dec::iq_signed_byte32(g0a, sg0, 0, 0) * x0;
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g0a, sg0, 1, 1), x1, s);
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g0a, sg0, 2, 2), x2, s);
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g0a, sg0, 3, 3), x3, s);
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g0b, sg0, 0, 4), x4, s);
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g0b, sg0, 1, 5), x5, s);
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g0b, sg0, 2, 6), x6, s);
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g0b, sg0, 3, 7), x7, s);
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g1a, sg1, 0, 0), y0, s);
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g1a, sg1, 1, 1), y1, s);
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g1a, sg1, 2, 2), y2, s);
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g1a, sg1, 3, 3), y3, s);
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g1b, sg1, 0, 4), y4, s);
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g1b, sg1, 1, 5), y5, s);
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g1b, sg1, 2, 6), y6, s);
                    s                   = q4_fma(q4s_dec::iq_signed_byte32(g1b, sg1, 3, 7), y7, s);
                    acc[k]              = q4_fma(db, s, acc[k]);
                }
            }
            Q4_UNROLL
            for (int k = 0; k < 4; ++k) {
                const float s = sycl::reduce_over_group(sg, acc[k], sycl::plus<float>());
                if (l16 == 0 && r0 + k < a.w.n_out) {
                    q4k_mm_store<q4::T_IQ3_XXS>(a, r0 + k, 0, s);
                }
            }
            return;
        }
    }
    const int r = (it.bx() - bx0) * RPB + sgi;
    if (r >= a.w.n_out) {
        return;
    }
    const uint8_t * row = base + (uint64_t) r * a.w.row_bytes;
    float           acc[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        acc[t] = 0.0f;
    }
    for (int bi = 0; bi < nb; ++bi) {
        const uint8_t * b   = row + (uint64_t) bi * 98u;
        const uint32_t  dh  = (l16 == 0) ? q4d_le16(b) : 0u;
        const float     d   = q4_f16_to_f32((uint16_t) sycl::select_from_group(sg, dh, 0));
        const uint32_t  aux = q4d_le32(b + 66 + 4 * ib);
        const float     db  = d * (0.5f + (float) (aux >> 28)) * 0.5f;
        const uint32_t  sg0 = sm_sgn[(aux >> (7 * l0)) & 127u];
        const uint32_t  sg1 = sm_sgn[(aux >> (7 * (l0 + 1))) & 127u];
        const uint32_t  q4  = q4d_le32(b + 2 + 8 * ib + 2 * l0);
        const uint32_t  g0a = sm_iq3[q4 & 0xffu];
        const uint32_t  g0b = sm_iq3[(q4 >> 8) & 0xffu];
        const uint32_t  g1a = sm_iq3[(q4 >> 16) & 0xffu];
        const uint32_t  g1b = sm_iq3[q4 >> 24];
        const int       xo  = bi * 256 + l16 * 16;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const float * xp = a.x + (int64_t) (t < a.T ? t : 0) * a.ldx + xo;
            float         x0, x1, x2, x3, x4, x5, x6, x7;
            q4s_dec::ld4_f32(xp, xa16, x0, x1, x2, x3);
            q4s_dec::ld4_f32(xp + 4, xa16, x4, x5, x6, x7);
            float s = q4s_dec::iq_signed_byte32(g0a, sg0, 0, 0) * x0;
            s       = q4_fma(q4s_dec::iq_signed_byte32(g0a, sg0, 1, 1), x1, s);
            s       = q4_fma(q4s_dec::iq_signed_byte32(g0a, sg0, 2, 2), x2, s);
            s       = q4_fma(q4s_dec::iq_signed_byte32(g0a, sg0, 3, 3), x3, s);
            s       = q4_fma(q4s_dec::iq_signed_byte32(g0b, sg0, 0, 4), x4, s);
            s       = q4_fma(q4s_dec::iq_signed_byte32(g0b, sg0, 1, 5), x5, s);
            s       = q4_fma(q4s_dec::iq_signed_byte32(g0b, sg0, 2, 6), x6, s);
            s       = q4_fma(q4s_dec::iq_signed_byte32(g0b, sg0, 3, 7), x7, s);
            q4s_dec::ld4_f32(xp + 8, xa16, x0, x1, x2, x3);
            q4s_dec::ld4_f32(xp + 12, xa16, x4, x5, x6, x7);
            s      = q4_fma(q4s_dec::iq_signed_byte32(g1a, sg1, 0, 0), x0, s);
            s      = q4_fma(q4s_dec::iq_signed_byte32(g1a, sg1, 1, 1), x1, s);
            s      = q4_fma(q4s_dec::iq_signed_byte32(g1a, sg1, 2, 2), x2, s);
            s      = q4_fma(q4s_dec::iq_signed_byte32(g1a, sg1, 3, 3), x3, s);
            s      = q4_fma(q4s_dec::iq_signed_byte32(g1b, sg1, 0, 4), x4, s);
            s      = q4_fma(q4s_dec::iq_signed_byte32(g1b, sg1, 1, 5), x5, s);
            s      = q4_fma(q4s_dec::iq_signed_byte32(g1b, sg1, 2, 6), x6, s);
            s      = q4_fma(q4s_dec::iq_signed_byte32(g1b, sg1, 3, 7), x7, s);
            acc[t] = q4_fma(db, s, acc[t]);
        }
    }
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        const float s = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
        if (l16 == 0 && t < a.T) {
            q4k_mm_store<q4::T_IQ3_XXS>(a, r, t, s);
        }
    }
}

template <int RPB, int TC> void launch_dec_bf16_sg16(sycl::queue & q, const q4a_mm & a, size_t grid) {
    constexpr int nt = RPB * 16;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_bf16_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                q4s_dec_bf16_sg16_body<RPB, TC>(q4_item(ndi), a, 0);
            });
    });
}

template <int RPB, int TC>
void launch_dec_bf16_multi_sg16(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                                size_t grid) {
    constexpr int nt = RPB * 16;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_bf16_multi_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                const q4_item it(ndi);
                const int     bx = it.bx();
                if (bx < s0) {
                    q4s_dec_bf16_sg16_body<RPB, TC>(it, a, 0);
                } else if (bx < s0 + s1) {
                    q4s_dec_bf16_sg16_body<RPB, TC>(it, b, s0);
                } else {
                    q4s_dec_bf16_sg16_body<RPB, TC>(it, c, s0 + s1);
                }
            });
    });
}

template <int RPB, int TC> void launch_dec_q6k_sg16(sycl::queue & q, const q4a_mm & a, size_t grid) {
    constexpr int nt = RPB * 16;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_q6k_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                q4s_dec_q6k_sg16_body<RPB, TC>(q4_item(ndi), a, 0);
            });
    });
}

template <int RPB, int TC>
void launch_dec_q6k_multi_sg16(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                               size_t grid) {
    constexpr int nt = RPB * 16;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_q6k_multi_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                const q4_item it(ndi);
                const int     bx = it.bx();
                if (bx < s0) {
                    q4s_dec_q6k_sg16_body<RPB, TC>(it, a, 0);
                } else if (bx < s0 + s1) {
                    q4s_dec_q6k_sg16_body<RPB, TC>(it, b, s0);
                } else {
                    q4s_dec_q6k_sg16_body<RPB, TC>(it, c, s0 + s1);
                }
            });
    });
}

template <int RPB, int TC> void launch_dec_q8_0_row_sg16(sycl::queue & q, const q4a_mm & a, size_t grid) {
    constexpr int nt    = RPB * 16;
    const int     r_mul = (TC == 1 && a.w.n_out >= 1024) ? 2 : 1;
    if (r_mul > 1) q4s_note_paired_mm_launch(q4::T_Q8_0);
    const size_t  g_use = (r_mul > 1) ? (size_t) ((a.w.n_out + RPB * r_mul - 1) / (RPB * r_mul)) : grid;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_q8_0_row_sg16<RPB, TC>>(
            q4s_range(g_use, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                q4s_dec_q8_0_row_sg16_body<RPB, TC>(q4_item(ndi), a, 0, r_mul);
            });
    });
}

template <int RPB, int TC>
void launch_dec_q8_0_multi_sg16(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                                size_t grid) {
    constexpr int nt = RPB * 16;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_q8_0_multi_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                const q4_item it(ndi);
                const int     bx = it.bx();
                if (bx < s0) {
                    q4s_dec_q8_0_row_sg16_body<RPB, TC>(it, a, 0);
                } else if (bx < s0 + s1) {
                    q4s_dec_q8_0_row_sg16_body<RPB, TC>(it, b, s0);
                } else {
                    q4s_dec_q8_0_row_sg16_body<RPB, TC>(it, c, s0 + s1);
                }
            });
    });
}

template <int RPB, int TC> void launch_dec_mxfp4_sg16(sycl::queue & q, const q4a_mm & a, size_t grid) {
    constexpr int nt    = RPB * 16;
    const int     r_mul = (TC == 1 && a.w.n_out >= 1024) ? 2 : 1;
    if (r_mul > 1) q4s_note_paired_mm_launch(q4::T_MXFP4);
    const size_t  g_use = (r_mul > 1) ? (size_t) ((a.w.n_out + RPB * r_mul - 1) / (RPB * r_mul)) : grid;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_mxfp4_sg16<RPB, TC>>(
            q4s_range(g_use, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                q4s_dec_mxfp4_sg16_body<RPB, TC>(q4_item(ndi), a, 0, r_mul);
            });
    });
}

template <int RPB, int TC>
void launch_dec_mxfp4_multi_sg16(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                                 size_t grid) {
    constexpr int nt = RPB * 16;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_mxfp4_multi_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                const q4_item it(ndi);
                const int     bx = it.bx();
                if (bx < s0) {
                    q4s_dec_mxfp4_sg16_body<RPB, TC>(it, a, 0);
                } else if (bx < s0 + s1) {
                    q4s_dec_mxfp4_sg16_body<RPB, TC>(it, b, s0);
                } else {
                    q4s_dec_mxfp4_sg16_body<RPB, TC>(it, c, s0 + s1);
                }
            });
    });
}

template <int RPB, int TC> void launch_dec_q4_0_sg16(sycl::queue & q, const q4a_mm & a, size_t grid) {
    constexpr int nt = RPB * 16;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_q4_0_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                q4s_dec_q4_0_sg16_body<RPB, TC>(q4_item(ndi), a, 0);
            });
    });
}

template <int RPB, int TC>
void launch_dec_q4_0_multi_sg16(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                                size_t grid) {
    constexpr int nt = RPB * 16;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_q4_0_multi_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                const q4_item it(ndi);
                const int     bx = it.bx();
                if (bx < s0) {
                    q4s_dec_q4_0_sg16_body<RPB, TC>(it, a, 0);
                } else if (bx < s0 + s1) {
                    q4s_dec_q4_0_sg16_body<RPB, TC>(it, b, s0);
                } else {
                    q4s_dec_q4_0_sg16_body<RPB, TC>(it, c, s0 + s1);
                }
            });
    });
}

template <int RPB, int TC> void launch_dec_nvfp4_sg16(sycl::queue & q, const q4a_mm & a, size_t grid) {
    constexpr int nt    = RPB * 16;
    const int     r_mul = (TC == 1 && a.w.n_out >= 1024) ? 2 : 1;
    if (r_mul > 1) q4s_note_paired_mm_launch(q4::T_NVFP4);
    const size_t  g_use = (r_mul > 1) ? (size_t) ((a.w.n_out + RPB * r_mul - 1) / (RPB * r_mul)) : grid;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_nvfp4_sg16<RPB, TC>>(
            q4s_range(g_use, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                q4s_dec_nvfp4_sg16_body<RPB, TC>(q4_item(ndi), a, 0, r_mul);
            });
    });
}

template <int RPB, int TC>
void launch_dec_nvfp4_multi_sg16(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                                 size_t grid) {
    constexpr int nt = RPB * 16;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_nvfp4_multi_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                const q4_item it(ndi);
                const int     bx = it.bx();
                if (bx < s0) {
                    q4s_dec_nvfp4_sg16_body<RPB, TC>(it, a, 0);
                } else if (bx < s0 + s1) {
                    q4s_dec_nvfp4_sg16_body<RPB, TC>(it, b, s0);
                } else {
                    q4s_dec_nvfp4_sg16_body<RPB, TC>(it, c, s0 + s1);
                }
            });
    });
}

template <int RPB, int TC> void launch_dec_iq2_xxs_sg16(sycl::queue & q, const q4a_mm & a, size_t grid) {
    constexpr int    nt    = RPB * 16;
    constexpr size_t lds   = 256u * sizeof(uint64_t) + 128u * sizeof(uint32_t);
    const int        r_mul = (TC == 1 && a.w.n_out >= 1024) ? 4 : 1;
    const size_t     g_use = (r_mul > 1) ? (size_t) ((a.w.n_out + RPB * r_mul - 1) / (RPB * r_mul)) : grid;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_dec_iq2_xxs_sg16<RPB, TC>>(
            q4s_range(g_use, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                q4s_dec_iq2_xxs_sg16_body<RPB, TC>(q4_item(ndi), q4s_lds_ptr(sm), a, 0, r_mul);
            });
    });
}

template <int RPB, int TC>
void launch_dec_iq2_xxs_multi_sg16(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0,
                                   int s1, size_t grid) {
    constexpr int    nt  = RPB * 16;
    constexpr size_t lds = 256u * sizeof(uint64_t) + 128u * sizeof(uint32_t);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_dec_iq2_xxs_multi_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                const q4_item it(ndi);
                const int     bx = it.bx();
                if (bx < s0) {
                    q4s_dec_iq2_xxs_sg16_body<RPB, TC>(it, q4s_lds_ptr(sm), a, 0);
                } else if (bx < s0 + s1) {
                    q4s_dec_iq2_xxs_sg16_body<RPB, TC>(it, q4s_lds_ptr(sm), b, s0);
                } else {
                    q4s_dec_iq2_xxs_sg16_body<RPB, TC>(it, q4s_lds_ptr(sm), c, s0 + s1);
                }
            });
    });
}

template <int RPB, int TC> void launch_dec_iq2_s_sg16(sycl::queue & q, const q4a_mm & a, size_t grid) {
    constexpr int    nt    = RPB * 16;
    constexpr size_t lds   = 1024u * sizeof(uint64_t);
    const int        r_mul = (TC == 1 && a.w.n_out >= 1024) ? 4 : 1;
    if (r_mul > 1) q4s_note_paired_mm_launch(q4::T_IQ2_S);
    const size_t     g_use = (r_mul > 1) ? (size_t) ((a.w.n_out + RPB * r_mul - 1) / (RPB * r_mul)) : grid;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_dec_iq2_s_sg16<RPB, TC>>(
            q4s_range(g_use, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                q4s_dec_iq2_s_sg16_body<RPB, TC>(q4_item(ndi), q4s_lds_ptr(sm), a, 0, r_mul);
            });
    });
}

template <int RPB, int TC>
void launch_dec_iq2_s_multi_sg16(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0, int s1,
                                 size_t grid) {
    constexpr int    nt  = RPB * 16;
    constexpr size_t lds = 1024u * sizeof(uint64_t);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_dec_iq2_s_multi_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                const q4_item it(ndi);
                const int     bx = it.bx();
                if (bx < s0) {
                    q4s_dec_iq2_s_sg16_body<RPB, TC>(it, q4s_lds_ptr(sm), a, 0);
                } else if (bx < s0 + s1) {
                    q4s_dec_iq2_s_sg16_body<RPB, TC>(it, q4s_lds_ptr(sm), b, s0);
                } else {
                    q4s_dec_iq2_s_sg16_body<RPB, TC>(it, q4s_lds_ptr(sm), c, s0 + s1);
                }
            });
    });
}

template <int RPB, int TC> void launch_dec_iq3_xxs_sg16(sycl::queue & q, const q4a_mm & a, size_t grid) {
    constexpr int    nt    = RPB * 16;
    constexpr size_t lds   = 256u * sizeof(uint32_t) + 128u * sizeof(uint32_t);
    const int        r_mul = (TC == 1 && a.w.n_out >= 1024) ? 4 : 1;
    const size_t     g_use = (r_mul > 1) ? (size_t) ((a.w.n_out + RPB * r_mul - 1) / (RPB * r_mul)) : grid;
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_dec_iq3_xxs_sg16<RPB, TC>>(
            q4s_range(g_use, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                q4s_dec_iq3_xxs_sg16_body<RPB, TC>(q4_item(ndi), q4s_lds_ptr(sm), a, 0, r_mul);
            });
    });
}

template <int RPB, int TC>
void launch_dec_iq3_xxs_multi_sg16(sycl::queue & q, const q4a_mm & a, const q4a_mm & b, const q4a_mm & c, int s0,
                                   int s1, size_t grid) {
    constexpr int    nt  = RPB * 16;
    constexpr size_t lds = 256u * sizeof(uint32_t) + 128u * sizeof(uint32_t);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc sm(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_dec_iq3_xxs_multi_sg16<RPB, TC>>(
            q4s_range(grid, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                const q4_item it(ndi);
                const int     bx = it.bx();
                if (bx < s0) {
                    q4s_dec_iq3_xxs_sg16_body<RPB, TC>(it, q4s_lds_ptr(sm), a, 0);
                } else if (bx < s0 + s1) {
                    q4s_dec_iq3_xxs_sg16_body<RPB, TC>(it, q4s_lds_ptr(sm), b, s0);
                } else {
                    q4s_dec_iq3_xxs_sg16_body<RPB, TC>(it, q4s_lds_ptr(sm), c, s0 + s1);
                }
            });
    });
}

template <int RPB, int TC> void launch_dec_q4k_sg16(sycl::queue & q, const q4a_mm & a, size_t grid) {
    constexpr int nt    = RPB * 16;
    const int     r_mul = (TC == 1 && a.w.n_out >= 1024) ? 2 : 1;
    const size_t  g_use = (r_mul == 2) ? (size_t) ((a.w.n_out + RPB * 2 - 1) / (RPB * 2)) : grid;
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_dec_q4k_sg16<RPB, TC>>(
            q4s_range(g_use, 1, 1, nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(nt) {
                q4s_dec_q4k_sg16_body<RPB, TC>(q4_item(ndi), a, 0, r_mul);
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

#if Q4_SYCL_SG != 16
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
#endif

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

#if Q4_SYCL_SG != 16
template <int G32, int TC> void launch_dec_q8_0(sycl::queue & q, const q4a_mm & a, size_t grid, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_dec_q8_0<G32, TC>>(q4s_range(grid, 1, 1, q4k_dec_nt),
                                                [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_dec_nt) {
                                                    q4k_dec_q8_0<G32, TC>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                                });
    });
}
#endif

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

bool q4s_dec_mm_supported(const q4a_mm & a) {
#if Q4_SYCL_SG == 16
    if (a.T < 1 || a.T > 8 || a.cols != nullptr || a.tiles != nullptr || a.w.data == nullptr || a.w.n_out <= 0 ||
        a.w.n_in <= 0 || a.x == nullptr || a.y == nullptr) {
        return false;
    }
    if (a.w.type == q4::T_BF16) {
        return (a.w.n_in % 16) == 0;
    }
    if (a.w.type == q4::T_Q6_K || a.w.type == q4::T_IQ2_XXS || a.w.type == q4::T_IQ2_S || a.w.type == q4::T_IQ3_XXS) {
        return (a.w.n_in % 256) == 0;
    }
    if (a.w.type == q4::T_NVFP4) {
        return (a.w.n_in % 64) == 0;
    }
    if (a.w.type == q4::T_Q8_0 || a.w.type == q4::T_MXFP4 || a.w.type == q4::T_Q4_0) {
        return (a.w.n_in % 32) == 0;
    }
#endif
    return q4g_dec_mm_supported(a);
}

void q4s_dec_mm(sycl::queue & q, const q4a_mm & a, int n_cu) {
    q4a_check_mm(a, "gemv");
    const int    tc      = q4_gemv_tc(a.T);
    const size_t lds     = (size_t) (16 * tc) * sizeof(float);
    const int    min_f32 = n_cu > 80 ? std::max(2048, 16 * n_cu) : 2048;
    if (a.w.type == q4::T_F32) {
        const int    g32  = a.w.n_out >= min_f32 ? 1 : 4;
        const int    rpb  = 8 / g32;
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#define Q4S_DF32(TC)                                             \
    if (g32 == 1) {                                              \
        launch_dec_f32<1, TC>(q, a, grid, lds);                  \
    } else {                                                     \
        launch_dec_f32<4, TC>(q, a, grid, lds);                  \
    }
        switch (tc) {
            case 1: Q4S_DF32(1); break;
            case 2: Q4S_DF32(2); break;
            case 4: Q4S_DF32(4); break;
            default: Q4S_DF32(8); break;
        }
#undef Q4S_DF32
    } else if (a.w.type == q4::T_BF16) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(a.w.n_out, n_cu);
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#    define Q4S_DBF16_SG16(TC)                                       \
        if (rpb == 8) {                                              \
            launch_dec_bf16_sg16<8, TC>(q, a, grid);                 \
        } else if (rpb == 4) {                                       \
            launch_dec_bf16_sg16<4, TC>(q, a, grid);                 \
        } else {                                                     \
            launch_dec_bf16_sg16<2, TC>(q, a, grid);                 \
        }
        switch (tc) {
            case 1: Q4S_DBF16_SG16(1); break;
            case 2: Q4S_DBF16_SG16(2); break;
            case 4: Q4S_DBF16_SG16(4); break;
            default: Q4S_DBF16_SG16(8); break;
        }
#    undef Q4S_DBF16_SG16
#else
        const int    g32  = a.w.n_out >= min_f32 ? 1 : 4;
        const int    rpb  = 8 / g32;
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#    define Q4S_DBF16(TC)                                            \
        if (g32 == 1) {                                              \
            launch_dec_bf16<1, TC>(q, a, grid, lds);                 \
        } else {                                                     \
            launch_dec_bf16<4, TC>(q, a, grid, lds);                 \
        }
        switch (tc) {
            case 1: Q4S_DBF16(1); break;
            case 2: Q4S_DBF16(2); break;
            case 4: Q4S_DBF16(4); break;
            default: Q4S_DBF16(8); break;
        }
#    undef Q4S_DBF16
#endif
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
    } else if (a.w.type == q4::T_Q6_K) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(a.w.n_out, n_cu);
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#    define Q4S_DQ6K_SG16(TC)                                        \
        if (rpb == 8) {                                              \
            launch_dec_q6k_sg16<8, TC>(q, a, grid);                  \
        } else if (rpb == 4) {                                       \
            launch_dec_q6k_sg16<4, TC>(q, a, grid);                  \
        } else {                                                     \
            launch_dec_q6k_sg16<2, TC>(q, a, grid);                  \
        }
        switch (tc) {
            case 1: Q4S_DQ6K_SG16(1); break;
            case 2: Q4S_DQ6K_SG16(2); break;
            case 4: Q4S_DQ6K_SG16(4); break;
            default: Q4S_DQ6K_SG16(8); break;
        }
#    undef Q4S_DQ6K_SG16
#else
        throw q4::error("q4s_dec_mm: Q6_K requires Q4_SYCL_SG == 16");
#endif
    } else if (a.w.type == q4::T_MXFP4) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(a.w.n_out, n_cu);
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#    define Q4S_DMXFP4_SG16(TC)                                      \
        if (rpb == 8) {                                              \
            launch_dec_mxfp4_sg16<8, TC>(q, a, grid);                \
        } else if (rpb == 4) {                                       \
            launch_dec_mxfp4_sg16<4, TC>(q, a, grid);                \
        } else {                                                     \
            launch_dec_mxfp4_sg16<2, TC>(q, a, grid);                \
        }
        switch (tc) {
            case 1: Q4S_DMXFP4_SG16(1); break;
            case 2: Q4S_DMXFP4_SG16(2); break;
            case 4: Q4S_DMXFP4_SG16(4); break;
            default: Q4S_DMXFP4_SG16(8); break;
        }
#    undef Q4S_DMXFP4_SG16
#else
        throw q4::error("q4s_dec_mm: MXFP4 requires Q4_SYCL_SG == 16");
#endif
    } else if (a.w.type == q4::T_Q4_0) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(a.w.n_out, n_cu);
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#    define Q4S_DQ40_SG16(TC)                                        \
        if (rpb == 8) {                                              \
            launch_dec_q4_0_sg16<8, TC>(q, a, grid);                 \
        } else if (rpb == 4) {                                       \
            launch_dec_q4_0_sg16<4, TC>(q, a, grid);                 \
        } else {                                                     \
            launch_dec_q4_0_sg16<2, TC>(q, a, grid);                 \
        }
        switch (tc) {
            case 1: Q4S_DQ40_SG16(1); break;
            case 2: Q4S_DQ40_SG16(2); break;
            case 4: Q4S_DQ40_SG16(4); break;
            default: Q4S_DQ40_SG16(8); break;
        }
#    undef Q4S_DQ40_SG16
#else
        throw q4::error("q4s_dec_mm: Q4_0 requires Q4_SYCL_SG == 16");
#endif
    } else if (a.w.type == q4::T_NVFP4) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(a.w.n_out, n_cu);
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#    define Q4S_DNVFP4_SG16(TC)                                      \
        if (rpb == 8) {                                              \
            launch_dec_nvfp4_sg16<8, TC>(q, a, grid);                \
        } else if (rpb == 4) {                                       \
            launch_dec_nvfp4_sg16<4, TC>(q, a, grid);                \
        } else {                                                     \
            launch_dec_nvfp4_sg16<2, TC>(q, a, grid);                \
        }
        switch (tc) {
            case 1: Q4S_DNVFP4_SG16(1); break;
            case 2: Q4S_DNVFP4_SG16(2); break;
            case 4: Q4S_DNVFP4_SG16(4); break;
            default: Q4S_DNVFP4_SG16(8); break;
        }
#    undef Q4S_DNVFP4_SG16
#else
        throw q4::error("q4s_dec_mm: NVFP4 requires Q4_SYCL_SG == 16");
#endif
    } else if (a.w.type == q4::T_IQ2_S) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(a.w.n_out, n_cu);
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#    define Q4S_DIQ2S_SG16(TC)                                       \
        if (rpb == 8) {                                              \
            launch_dec_iq2_s_sg16<8, TC>(q, a, grid);                \
        } else if (rpb == 4) {                                       \
            launch_dec_iq2_s_sg16<4, TC>(q, a, grid);                \
        } else {                                                     \
            launch_dec_iq2_s_sg16<2, TC>(q, a, grid);                \
        }
        switch (tc) {
            case 1: Q4S_DIQ2S_SG16(1); break;
            case 2: Q4S_DIQ2S_SG16(2); break;
            case 4: Q4S_DIQ2S_SG16(4); break;
            default: Q4S_DIQ2S_SG16(8); break;
        }
#    undef Q4S_DIQ2S_SG16
#else
        throw q4::error("q4s_dec_mm: IQ2_S requires Q4_SYCL_SG == 16");
#endif
    } else if (a.w.type == q4::T_IQ3_XXS) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(a.w.n_out, n_cu);
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#    define Q4S_DIQ3_SG16(TC)                                        \
        if (rpb == 8) {                                              \
            launch_dec_iq3_xxs_sg16<8, TC>(q, a, grid);              \
        } else if (rpb == 4) {                                       \
            launch_dec_iq3_xxs_sg16<4, TC>(q, a, grid);              \
        } else {                                                     \
            launch_dec_iq3_xxs_sg16<2, TC>(q, a, grid);              \
        }
        switch (tc) {
            case 1: Q4S_DIQ3_SG16(1); break;
            case 2: Q4S_DIQ3_SG16(2); break;
            case 4: Q4S_DIQ3_SG16(4); break;
            default: Q4S_DIQ3_SG16(8); break;
        }
#    undef Q4S_DIQ3_SG16
#else
        throw q4::error("q4s_dec_mm: IQ3_XXS requires Q4_SYCL_SG == 16");
#endif
    } else if (a.w.type == q4::T_IQ2_XXS) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(a.w.n_out, n_cu);
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#    define Q4S_DIQ2_SG16(TC)                                        \
        if (rpb == 8) {                                              \
            launch_dec_iq2_xxs_sg16<8, TC>(q, a, grid);              \
        } else if (rpb == 4) {                                       \
            launch_dec_iq2_xxs_sg16<4, TC>(q, a, grid);              \
        } else {                                                     \
            launch_dec_iq2_xxs_sg16<2, TC>(q, a, grid);              \
        }
        switch (tc) {
            case 1: Q4S_DIQ2_SG16(1); break;
            case 2: Q4S_DIQ2_SG16(2); break;
            case 4: Q4S_DIQ2_SG16(4); break;
            default: Q4S_DIQ2_SG16(8); break;
        }
#    undef Q4S_DIQ2_SG16
#else
        throw q4::error("q4s_dec_mm: IQ2_XXS requires Q4_SYCL_SG == 16");
#endif
    } else if (a.w.type == q4::T_Q8_0) {
#if Q4_SYCL_SG == 16
        const bool fast_q8 = a.w.n_out <= 256 && (a.w.n_in / 32) >= 32 && ((a.w.n_in / 32) & 1) == 0 &&
                             (a.w.row_bytes & 3u) == 0u && a.w.experts == nullptr && a.w.data != nullptr &&
                             ((uintptr_t) a.w.data & 3u) == 0u && q4s_slm_fits(q, lds);
        if (fast_q8) {
            const size_t grid = (size_t) a.w.n_out;
            switch (tc) {
                case 1: launch_dec_q8_0_sg16<1>(q, a, grid, lds); break;
                case 2: launch_dec_q8_0_sg16<2>(q, a, grid, lds); break;
                case 4: launch_dec_q8_0_sg16<4>(q, a, grid, lds); break;
                default: launch_dec_q8_0_sg16<8>(q, a, grid, lds); break;
            }
            return;
        }
        const int    rpb  = q4s_sg16_rpb(a.w.n_out, n_cu);
        const size_t grid = (size_t) ((a.w.n_out + rpb - 1) / rpb);
#    define Q4S_DQ8R_SG16(TC)                                        \
        if (rpb == 8) {                                              \
            launch_dec_q8_0_row_sg16<8, TC>(q, a, grid);             \
        } else if (rpb == 4) {                                       \
            launch_dec_q8_0_row_sg16<4, TC>(q, a, grid);             \
        } else {                                                     \
            launch_dec_q8_0_row_sg16<2, TC>(q, a, grid);             \
        }
        switch (tc) {
            case 1: Q4S_DQ8R_SG16(1); break;
            case 2: Q4S_DQ8R_SG16(2); break;
            case 4: Q4S_DQ8R_SG16(4); break;
            default: Q4S_DQ8R_SG16(8); break;
        }
#    undef Q4S_DQ8R_SG16
        return;
#else
        const size_t grid = (size_t) a.w.n_out;
        switch (tc) {
            case 1: launch_dec_q8_0<8, 1>(q, a, grid, lds); break;
            case 2: launch_dec_q8_0<8, 2>(q, a, grid, lds); break;
            case 4: launch_dec_q8_0<8, 4>(q, a, grid, lds); break;
            default: launch_dec_q8_0<8, 8>(q, a, grid, lds); break;
        }
#endif
    } else {
        throw q4::error("q4s_dec_mm: unsupported type");
    }
}

bool q4s_dec_mm_multi_supported(const q4a_mm * a, int n) {
#if Q4_SYCL_SG == 16
    if (a == nullptr || n < 2 || n > 3) {
        return false;
    }
    const uint32_t ty = a[0].w.type;
    if (ty == q4::T_BF16 || ty == q4::T_Q6_K || ty == q4::T_Q8_0 || ty == q4::T_MXFP4 || ty == q4::T_NVFP4 ||
        ty == q4::T_Q4_0 || ty == q4::T_IQ2_XXS || ty == q4::T_IQ2_S || ty == q4::T_IQ3_XXS) {
        for (int i = 0; i < n; ++i) {
            if (!q4s_dec_mm_supported(a[i]) || a[i].w.type != ty || a[i].T != a[0].T || a[i].w.n_in != a[0].w.n_in ||
                a[i].x != a[0].x || a[i].ldx != a[0].ldx) {
                return false;
            }
        }
        return true;
    }
#endif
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
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(tot_out, n_cu);
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#    define Q4S_DM_BF16_SG16(TC)                                                    \
        if (rpb == 8) {                                                             \
            launch_dec_bf16_multi_sg16<8, TC>(q, b[0], b[1], b[2], s0, s1, grid);   \
        } else if (rpb == 4) {                                                      \
            launch_dec_bf16_multi_sg16<4, TC>(q, b[0], b[1], b[2], s0, s1, grid);   \
        } else {                                                                    \
            launch_dec_bf16_multi_sg16<2, TC>(q, b[0], b[1], b[2], s0, s1, grid);   \
        }
        switch (tc) {
            case 1: Q4S_DM_BF16_SG16(1); break;
            case 2: Q4S_DM_BF16_SG16(2); break;
            case 4: Q4S_DM_BF16_SG16(4); break;
            default: Q4S_DM_BF16_SG16(8); break;
        }
#    undef Q4S_DM_BF16_SG16
#else
        const int    g32  = tot_out >= min_f32 ? 1 : 4;
        const int    rpb  = 8 / g32;
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#    define Q4S_DM_BF16(TC)                                                         \
        if (g32 == 1) {                                                             \
            launch_dec_bf16_multi<1, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);   \
        } else {                                                                    \
            launch_dec_bf16_multi<4, TC>(q, b[0], b[1], b[2], s0, s1, grid, lds);   \
        }
        switch (tc) {
            case 1: Q4S_DM_BF16(1); break;
            case 2: Q4S_DM_BF16(2); break;
            case 4: Q4S_DM_BF16(4); break;
            default: Q4S_DM_BF16(8); break;
        }
#    undef Q4S_DM_BF16
#endif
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
    } else if (ty == q4::T_Q6_K) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(tot_out, n_cu);
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#    define Q4S_DM_Q6K_SG16(TC)                                                     \
        if (rpb == 8) {                                                             \
            launch_dec_q6k_multi_sg16<8, TC>(q, b[0], b[1], b[2], s0, s1, grid);    \
        } else if (rpb == 4) {                                                      \
            launch_dec_q6k_multi_sg16<4, TC>(q, b[0], b[1], b[2], s0, s1, grid);    \
        } else {                                                                    \
            launch_dec_q6k_multi_sg16<2, TC>(q, b[0], b[1], b[2], s0, s1, grid);    \
        }
        switch (tc) {
            case 1: Q4S_DM_Q6K_SG16(1); break;
            case 2: Q4S_DM_Q6K_SG16(2); break;
            case 4: Q4S_DM_Q6K_SG16(4); break;
            default: Q4S_DM_Q6K_SG16(8); break;
        }
#    undef Q4S_DM_Q6K_SG16
#else
        throw q4::error("q4s_dec_mm_multi: Q6_K requires Q4_SYCL_SG == 16");
#endif
    } else if (ty == q4::T_Q8_0) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(tot_out, n_cu);
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#    define Q4S_DM_Q8_SG16(TC)                                                      \
        if (rpb == 8) {                                                             \
            launch_dec_q8_0_multi_sg16<8, TC>(q, b[0], b[1], b[2], s0, s1, grid);   \
        } else if (rpb == 4) {                                                      \
            launch_dec_q8_0_multi_sg16<4, TC>(q, b[0], b[1], b[2], s0, s1, grid);   \
        } else {                                                                    \
            launch_dec_q8_0_multi_sg16<2, TC>(q, b[0], b[1], b[2], s0, s1, grid);   \
        }
        switch (tc) {
            case 1: Q4S_DM_Q8_SG16(1); break;
            case 2: Q4S_DM_Q8_SG16(2); break;
            case 4: Q4S_DM_Q8_SG16(4); break;
            default: Q4S_DM_Q8_SG16(8); break;
        }
#    undef Q4S_DM_Q8_SG16
#else
        throw q4::error("q4s_dec_mm_multi: Q8_0 requires Q4_SYCL_SG == 16");
#endif
    } else if (ty == q4::T_MXFP4) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(tot_out, n_cu);
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#    define Q4S_DM_MXFP4_SG16(TC)                                                   \
        if (rpb == 8) {                                                             \
            launch_dec_mxfp4_multi_sg16<8, TC>(q, b[0], b[1], b[2], s0, s1, grid);  \
        } else if (rpb == 4) {                                                      \
            launch_dec_mxfp4_multi_sg16<4, TC>(q, b[0], b[1], b[2], s0, s1, grid);  \
        } else {                                                                    \
            launch_dec_mxfp4_multi_sg16<2, TC>(q, b[0], b[1], b[2], s0, s1, grid);  \
        }
        switch (tc) {
            case 1: Q4S_DM_MXFP4_SG16(1); break;
            case 2: Q4S_DM_MXFP4_SG16(2); break;
            case 4: Q4S_DM_MXFP4_SG16(4); break;
            default: Q4S_DM_MXFP4_SG16(8); break;
        }
#    undef Q4S_DM_MXFP4_SG16
#else
        throw q4::error("q4s_dec_mm_multi: MXFP4 requires Q4_SYCL_SG == 16");
#endif
    } else if (ty == q4::T_Q4_0) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(tot_out, n_cu);
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#    define Q4S_DM_Q40_SG16(TC)                                                     \
        if (rpb == 8) {                                                             \
            launch_dec_q4_0_multi_sg16<8, TC>(q, b[0], b[1], b[2], s0, s1, grid);   \
        } else if (rpb == 4) {                                                      \
            launch_dec_q4_0_multi_sg16<4, TC>(q, b[0], b[1], b[2], s0, s1, grid);   \
        } else {                                                                    \
            launch_dec_q4_0_multi_sg16<2, TC>(q, b[0], b[1], b[2], s0, s1, grid);   \
        }
        switch (tc) {
            case 1: Q4S_DM_Q40_SG16(1); break;
            case 2: Q4S_DM_Q40_SG16(2); break;
            case 4: Q4S_DM_Q40_SG16(4); break;
            default: Q4S_DM_Q40_SG16(8); break;
        }
#    undef Q4S_DM_Q40_SG16
#else
        throw q4::error("q4s_dec_mm_multi: Q4_0 requires Q4_SYCL_SG == 16");
#endif
    } else if (ty == q4::T_NVFP4) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(tot_out, n_cu);
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#    define Q4S_DM_NVFP4_SG16(TC)                                                   \
        if (rpb == 8) {                                                             \
            launch_dec_nvfp4_multi_sg16<8, TC>(q, b[0], b[1], b[2], s0, s1, grid);  \
        } else if (rpb == 4) {                                                      \
            launch_dec_nvfp4_multi_sg16<4, TC>(q, b[0], b[1], b[2], s0, s1, grid);  \
        } else {                                                                    \
            launch_dec_nvfp4_multi_sg16<2, TC>(q, b[0], b[1], b[2], s0, s1, grid);  \
        }
        switch (tc) {
            case 1: Q4S_DM_NVFP4_SG16(1); break;
            case 2: Q4S_DM_NVFP4_SG16(2); break;
            case 4: Q4S_DM_NVFP4_SG16(4); break;
            default: Q4S_DM_NVFP4_SG16(8); break;
        }
#    undef Q4S_DM_NVFP4_SG16
#else
        throw q4::error("q4s_dec_mm_multi: NVFP4 requires Q4_SYCL_SG == 16");
#endif
    } else if (ty == q4::T_IQ2_S) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(tot_out, n_cu);
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#    define Q4S_DM_IQ2S_SG16(TC)                                                    \
        if (rpb == 8) {                                                             \
            launch_dec_iq2_s_multi_sg16<8, TC>(q, b[0], b[1], b[2], s0, s1, grid);  \
        } else if (rpb == 4) {                                                      \
            launch_dec_iq2_s_multi_sg16<4, TC>(q, b[0], b[1], b[2], s0, s1, grid);  \
        } else {                                                                    \
            launch_dec_iq2_s_multi_sg16<2, TC>(q, b[0], b[1], b[2], s0, s1, grid);  \
        }
        switch (tc) {
            case 1: Q4S_DM_IQ2S_SG16(1); break;
            case 2: Q4S_DM_IQ2S_SG16(2); break;
            case 4: Q4S_DM_IQ2S_SG16(4); break;
            default: Q4S_DM_IQ2S_SG16(8); break;
        }
#    undef Q4S_DM_IQ2S_SG16
#else
        throw q4::error("q4s_dec_mm_multi: IQ2_S requires Q4_SYCL_SG == 16");
#endif
    } else if (ty == q4::T_IQ3_XXS) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(tot_out, n_cu);
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#    define Q4S_DM_IQ3_SG16(TC)                                                      \
        if (rpb == 8) {                                                              \
            launch_dec_iq3_xxs_multi_sg16<8, TC>(q, b[0], b[1], b[2], s0, s1, grid); \
        } else if (rpb == 4) {                                                       \
            launch_dec_iq3_xxs_multi_sg16<4, TC>(q, b[0], b[1], b[2], s0, s1, grid); \
        } else {                                                                     \
            launch_dec_iq3_xxs_multi_sg16<2, TC>(q, b[0], b[1], b[2], s0, s1, grid); \
        }
        switch (tc) {
            case 1: Q4S_DM_IQ3_SG16(1); break;
            case 2: Q4S_DM_IQ3_SG16(2); break;
            case 4: Q4S_DM_IQ3_SG16(4); break;
            default: Q4S_DM_IQ3_SG16(8); break;
        }
#    undef Q4S_DM_IQ3_SG16
#else
        throw q4::error("q4s_dec_mm_multi: IQ3_XXS requires Q4_SYCL_SG == 16");
#endif
    } else if (ty == q4::T_IQ2_XXS) {
#if Q4_SYCL_SG == 16
        const int    rpb  = q4s_sg16_rpb(tot_out, n_cu);
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        const size_t grid = (size_t) (s0 + s1 + s2);
#    define Q4S_DM_IQ2_SG16(TC)                                                     \
        if (rpb == 8) {                                                             \
            launch_dec_iq2_xxs_multi_sg16<8, TC>(q, b[0], b[1], b[2], s0, s1, grid);\
        } else if (rpb == 4) {                                                      \
            launch_dec_iq2_xxs_multi_sg16<4, TC>(q, b[0], b[1], b[2], s0, s1, grid);\
        } else {                                                                    \
            launch_dec_iq2_xxs_multi_sg16<2, TC>(q, b[0], b[1], b[2], s0, s1, grid);\
        }
        switch (tc) {
            case 1: Q4S_DM_IQ2_SG16(1); break;
            case 2: Q4S_DM_IQ2_SG16(2); break;
            case 4: Q4S_DM_IQ2_SG16(4); break;
            default: Q4S_DM_IQ2_SG16(8); break;
        }
#    undef Q4S_DM_IQ2_SG16
#else
        throw q4::error("q4s_dec_mm_multi: IQ2_XXS requires Q4_SYCL_SG == 16");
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
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_bf16_sg16, "q4s_dec_bf16_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_bf16_multi_sg16, "q4s_dec_bf16_multi_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_q4k_sg16, "q4s_dec_q4k_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_q4k_multi_sg16, "q4s_dec_q4k_multi_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_q5k_sg16, "q4s_dec_q5k_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_q5k_multi_sg16, "q4s_dec_q5k_multi_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_q6k_sg16, "q4s_dec_q6k_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_q6k_multi_sg16, "q4s_dec_q6k_multi_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_q8_0_row_sg16, "q4s_dec_q8_0_row_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_q8_0_multi_sg16, "q4s_dec_q8_0_multi_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_mxfp4_sg16, "q4s_dec_mxfp4_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_mxfp4_multi_sg16, "q4s_dec_mxfp4_multi_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_nvfp4_sg16, "q4s_dec_nvfp4_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_nvfp4_multi_sg16, "q4s_dec_nvfp4_multi_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_q4_0_sg16, "q4s_dec_q4_0_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_q4_0_multi_sg16, "q4s_dec_q4_0_multi_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_iq2_xxs_sg16, "q4s_dec_iq2_xxs_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_iq2_xxs_multi_sg16, "q4s_dec_iq2_xxs_multi_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_iq2_s_sg16, "q4s_dec_iq2_s_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_iq2_s_multi_sg16, "q4s_dec_iq2_s_multi_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_iq3_xxs_sg16, "q4s_dec_iq3_xxs_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_dec_iq3_xxs_multi_sg16, "q4s_dec_iq3_xxs_multi_sg16")
    Q4S_DEC_CHK_SG16_ALL(q4s_k_shexp_gu_swiglu_q5k_sg16, "q4s_shexp_gu_swiglu_q5k_sg16")
    q4s_check_kernel<q4s_k_dec_q8_0_sg16<1>>(q, q4k_dec_nt, "q4s_dec_q8_0_sg16<1>");
    q4s_check_kernel<q4s_k_dec_q8_0_sg16<2>>(q, q4k_dec_nt, "q4s_dec_q8_0_sg16<2>");
    q4s_check_kernel<q4s_k_dec_q8_0_sg16<4>>(q, q4k_dec_nt, "q4s_dec_q8_0_sg16<4>");
    q4s_check_kernel<q4s_k_dec_q8_0_sg16<8>>(q, q4k_dec_nt, "q4s_dec_q8_0_sg16<8>");
#    undef Q4S_DEC_CHK_SG16_ALL
#    undef Q4S_DEC_CHK_SG16_RPB
#else
    Q4S_DEC_CHK_TC(q4s_k_dec_bf16, 1, "q4k_dec_bf16")
    Q4S_DEC_CHK_TC(q4s_k_dec_bf16, 4, "q4k_dec_bf16")
    Q4S_DEC_CHK_TC(q4s_k_dec_bf16_multi, 1, "q4k_dec_bf16_multi")
    Q4S_DEC_CHK_TC(q4s_k_dec_bf16_multi, 4, "q4k_dec_bf16_multi")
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
    Q4S_DEC_CHK_TC(q4s_k_dec_q8_0, 8, "q4k_dec_q8_0")
#endif
#undef Q4S_DEC_CHK_TC
}
