// Project Maya - Maya-Core
//
// sycl/q4s_decode_fast.cpp - SYCL launchers for the portable T = 1..8 fast decode kernels:
//   - fast RMSNorm, fused HC combine + RMSNorm, coalesced Q4_K HC up-mix (gpu/q4k_hcfast.h)
//   - fused GDN conv+prep + float4 scan + gated RMSNorm out (gpu/q4k_gdn_fast.h)
//   - GQA split-K fast decode attention + fast MoE router (gpu/q4k_attn_fast.h)
//   - fused routed-expert gate+up+SwiGLU + zero-quant Q4_K routed experts (gpu/q4k_moefast.h)

#include "q4s_decode_fast.h"

#include "../gpu/q4k_gemvf.h"

void q4s_moe_up(sycl::queue & q, const q4a_moe & a);
void q4s_moe_down(sycl::queue & q, const q4a_moe & a);

// Satisfy the unused CUDA/HIP launcher declarations at the bottom of the portable gpu/q4k_*fast.h headers
// without modifying shared gpu/ headers.
using q4g_stream_t = void *;
inline bool q4g_moevf_supported(uint32_t type, uint64_t row_bytes) {
    return q4s_moevf_supported(type, row_bytes);
}

#include "../gpu/q4k_attn_fast.h"
#include "../gpu/q4k_gdn_fast.h"
#include "../gpu/q4k_hcfast.h"
#include "../gpu/q4k_moefast.h"

template <int NT> class q4s_k_norm_fast;
template <int NT> class q4s_k_hc_combine_norm;
template <int NT, int TC> class q4s_k_hc_up_mix_q4k;
template <int NT> class q4s_k_gdn_conv_prep_t1;
template <int NT> class q4s_k_gdn_scan_t1;
template <int NT> class q4s_k_gdn_out_t1;
template <int NT> class q4s_k_gdn_scan_out_t1;
template <int NT> class q4s_k_gdn_conv_prep_pf;
template <int NT> class q4s_k_gdn_out_pf;
template <int NT, int GRP_C, uint32_t KT_C> class q4s_k_attn_fast;
template <int NT> class q4s_k_attn_fast_merge;
template <int NT> class q4s_k_router_fast;
template <int NT, uint32_t TYPE, int P> class q4s_k_moevf_gu_swiglu;
template <int G32> class q4s_k_moef_q4k_up;
template <int G32> class q4s_k_moef_q4k_down;
#if Q4_SYCL_SG == 16
template <int TC> class q4s_k_hc_up_mix_q4k_sg16;
template <uint32_t TYPE> class q4s_k_moef_iq_up;
template <uint32_t TYPE> class q4s_k_moef_iq_down;
#endif

namespace {

#if Q4_SYCL_SG == 16
constexpr int q4s_dfast_sg16_nt = 128;

inline void q4s_df_k4_sc_pair(uint32_t sw0, uint32_t sw1, uint32_t sw2, int j64, int & sc0, int & mn0, int & sc1,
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

template <int TC>
inline void q4s_hc_up_mix_q4k_sg16_body(const q4_item & it, const q4a_hc_mix & a) {
    const int tid = it.tid();
    const int sgi = tid >> 4;
    const int l16 = tid & 15;
    const int i   = it.bx() * 8 + sgi;
    if (i >= a.n_embd) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const bool            a4   = ((uintptr_t) a.w_up.data & 3u) == 0u;
    const bool            a8   = ((uintptr_t) a.w_up.data & 7u) == 0u;
    const bool            xa16 = ((uintptr_t) a.lo & 15u) == 0u;
    const int             j64  = l16 >> 2;
    const int             o    = (l16 & 3) * 8;
    const int             xoff = 64 * j64 + o;

    float sum[TC];
    Q4_UNROLL
    for (int t = 0; t < TC; ++t) {
        sum[t] = 0.0f;
    }
    for (int s = 0; s < a.hc; ++s) {
        const uint8_t * b   = a.w_up.data + (uint64_t) (s * a.n_embd + i) * 144u;
        const uint32_t  hdr = l16 < 4 ? (a4 ? q4q_ld32(b + 4 * l16) : q4d_le32(b + 4 * l16)) : 0u;
        const uint32_t  dm  = sycl::select_from_group(sg, hdr, 0);
        const uint32_t  sw0 = sycl::select_from_group(sg, hdr, 1);
        const uint32_t  sw1 = sycl::select_from_group(sg, hdr, 2);
        const uint32_t  sw2 = sycl::select_from_group(sg, hdr, 3);
        const float     d   = q4_f16_to_f32((uint16_t) (dm & 0xffffu));
        const float     dmn = q4_f16_to_f32((uint16_t) (dm >> 16));
        int             sc0, mn0, sc1, mn1;
        q4s_df_k4_sc_pair(sw0, sw1, sw2, j64, sc0, mn0, sc1, mn1);
        const float dl0 = d * (float) sc0;
        const float ml0 = -(dmn * (float) mn0);
        const float dl1 = d * (float) sc1;
        const float ml1 = -(dmn * (float) mn1);

        uint32_t q4a, q4b;
        if (a8) {
            const sycl::uint2 qv = *reinterpret_cast<const sycl::uint2 *>(b + 16 + 8 * l16);
            q4a                  = qv.x();
            q4b                  = qv.y();
        } else {
            q4a = q4d_le32(b + 16 + 8 * l16);
            q4b = q4d_le32(b + 20 + 8 * l16);
        }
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

        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            float v = 0.0f;
            if (TC == 1 || t < a.T) {
                const float * xlo = a.lo + (int64_t) t * 256 + xoff;
                float         l0, l1, l2, l3, l4, l5, l6, l7;
                float         h0, h1, h2, h3, h4, h5, h6, h7;
                q4h_ld4(xlo, xa16, l0, l1, l2, l3);
                q4h_ld4(xlo + 4, xa16, l4, l5, l6, l7);
                q4h_ld4(xlo + 32, xa16, h0, h1, h2, h3);
                q4h_ld4(xlo + 36, xa16, h4, h5, h6, h7);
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
                v              = q4_fma(dl0, slo, 0.0f);
                v              = q4_fma(ml0, sl, v);
                v              = q4_fma(dl1, shi, v);
                v              = q4_fma(ml1, sh, v);
            }
            const float g = sycl::reduce_over_group(sg, v, sycl::plus<float>());
            if (l16 == 0 && (TC == 1 || t < a.T)) {
                const float gate = g * a.w_up.scale;
                sum[t]           = sum[t] + a.xn[((int64_t) t * a.hc + s) * a.n_embd + i] * q4x_sigmoid(gate);
            }
        }
    }
    if (l16 == 0) {
        const float inv_hc = 1.0f / (float) a.hc;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            if (TC == 1 || t < a.T) {
                a.mixed[(int64_t) t * a.n_embd + i] = sum[t] * inv_hc;
            }
        }
    }
}

template <int TC> void launch_hc_up_mix_q4k_sg16(sycl::queue & q, const q4a_hc_mix & a, size_t gx) {
    q.submit([&](sycl::handler & h) {
        h.parallel_for<q4s_k_hc_up_mix_q4k_sg16<TC>>(
            q4s_range(gx, 1, 1, q4s_dfast_sg16_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_dfast_sg16_nt) {
                q4s_hc_up_mix_q4k_sg16_body<TC>(q4_item(ndi), a);
            });
    });
}

inline size_t q4s_iq_lut_lds_bytes(uint32_t type) {
    if (type == q4::T_IQ1_S || type == q4::T_IQ1_M) {
        return 2048u * sizeof(uint32_t);
    }
    if (type == q4::T_IQ2_XXS) {
        return 256u * sizeof(uint64_t) + 128u * sizeof(uint32_t);
    }
    return 512u * sizeof(uint64_t) + 128u * sizeof(uint32_t);
}

template <uint32_t TYPE>
inline void q4s_iq_load_luts(const q4_item & it, unsigned char * lds, uint32_t *& sm_iq1, uint64_t *& sm_iq2,
                             uint32_t *& sm_sgn) {
    const int tid = it.tid();
    sm_iq1        = nullptr;
    sm_iq2        = nullptr;
    sm_sgn        = nullptr;
    if constexpr (TYPE == q4::T_IQ1_S || TYPE == q4::T_IQ1_M) {
        sm_iq1 = reinterpret_cast<uint32_t *>(lds);
        for (int i = tid; i < 2048; i += q4s_dfast_sg16_nt) {
            sm_iq1[i] = mq::packed.ternaryPairs[i];
        }
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        sm_iq2 = reinterpret_cast<uint64_t *>(lds);
        sm_sgn = reinterpret_cast<uint32_t *>(sm_iq2 + 256);
        for (int i = tid; i < 256; i += q4s_dfast_sg16_nt) {
            sm_iq2[i] = mq::grids.twoRows256[i];
        }
        sm_sgn[tid] = mq::signs.evenMask[tid];
    } else if constexpr (TYPE == q4::T_IQ2_XS) {
        sm_iq2 = reinterpret_cast<uint64_t *>(lds);
        sm_sgn = reinterpret_cast<uint32_t *>(sm_iq2 + 512);
        for (int i = tid; i < 512; i += q4s_dfast_sg16_nt) {
            sm_iq2[i] = mq::grids.twoRows512[i];
        }
        sm_sgn[tid] = mq::signs.evenMask[tid];
    }
    q4_sync(it);
}

inline float q4s_iq1_dot8(uint32_t grid, const float lut[3], float x0, float x1, float x2, float x3, float x4, float x5,
                          float x6, float x7) {
    float s = lut[grid & 3u] * x0;
    s       = q4_fma(lut[(grid >> 8) & 3u], x1, s);
    s       = q4_fma(lut[(grid >> 16) & 3u], x2, s);
    s       = q4_fma(lut[(grid >> 24) & 3u], x3, s);
    s       = q4_fma(lut[(grid >> 4) & 3u], x4, s);
    s       = q4_fma(lut[(grid >> 12) & 3u], x5, s);
    s       = q4_fma(lut[(grid >> 20) & 3u], x6, s);
    s       = q4_fma(lut[(grid >> 28) & 3u], x7, s);
    return s;
}

inline float q4s_iq2_dot8(uint64_t grid, uint32_t signs, float x0, float x1, float x2, float x3, float x4, float x5,
                          float x6, float x7) {
    float s = (q4d_byte(grid, 0) * q4d_sign(signs, 0)) * x0;
    s       = q4_fma(q4d_byte(grid, 1) * q4d_sign(signs, 1), x1, s);
    s       = q4_fma(q4d_byte(grid, 2) * q4d_sign(signs, 2), x2, s);
    s       = q4_fma(q4d_byte(grid, 3) * q4d_sign(signs, 3), x3, s);
    s       = q4_fma(q4d_byte(grid, 4) * q4d_sign(signs, 4), x4, s);
    s       = q4_fma(q4d_byte(grid, 5) * q4d_sign(signs, 5), x5, s);
    s       = q4_fma(q4d_byte(grid, 6) * q4d_sign(signs, 6), x6, s);
    s       = q4_fma(q4d_byte(grid, 7) * q4d_sign(signs, 7), x7, s);
    return s;
}

template <uint32_t TYPE>
inline float q4s_iq_dot16(const uint8_t * row, int sb, int ib, int l0, const uint32_t * sm_iq1, const uint64_t * sm_iq2,
                          const uint32_t * sm_sgn, float x0, float x1, float x2, float x3, float x4, float x5, float x6,
                          float x7, float y0, float y1, float y2, float y3, float y4, float y5, float y6, float y7) {
    (void) sm_iq1;
    (void) sm_iq2;
    (void) sm_sgn;
    if constexpr (TYPE == q4::T_IQ1_S) {
        const uint8_t * b     = row + (uint64_t) sb * 50u;
        const float     d     = q4d_f16(q4d_le16(b));
        const uint32_t  h     = q4d_le16(b + 34 + 2 * ib);
        const float     dl    = d * (float) (int) (2u * ((h >> 12) & 7u) + 1u);
        const float     delta = (h & 0x8000u) != 0u ? -mq::ternaryShift : mq::ternaryShift;
        const float     lut[3] = { -1.0f + delta, delta, 1.0f + delta };
        const uint32_t  g0    = sm_iq1[(uint32_t) b[2 + 4 * ib + l0] | (((h >> (3 * l0)) & 7u) << 8)];
        const uint32_t  g1    = sm_iq1[(uint32_t) b[2 + 4 * ib + l0 + 1] | (((h >> (3 * (l0 + 1))) & 7u) << 8)];
        return dl * (q4s_iq1_dot8(g0, lut, x0, x1, x2, x3, x4, x5, x6, x7) +
                     q4s_iq1_dot8(g1, lut, y0, y1, y2, y3, y4, y5, y6, y7));
    } else if constexpr (TYPE == q4::T_IQ1_M) {
        const uint8_t * b      = row + (uint64_t) sb * 56u;
        const uint32_t  s0     = q4d_le16(b + 48);
        const uint32_t  s1     = q4d_le16(b + 50);
        const uint32_t  s2     = q4d_le16(b + 52);
        const uint32_t  s3     = q4d_le16(b + 54);
        const float     d      = q4d_f16((s0 >> 12) | ((s1 >> 8) & 0xf0u) | ((s2 >> 4) & 0xf00u) | (s3 & 0xf000u));
        const uint32_t  sw     = q4d_le16(b + 48 + 2 * (ib >> 1));
        const int       rr     = l0 >> 1;
        const int       sh     = 6 * (ib & 1) + 3 * rr;
        const float     dl     = d * (float) (int) (2u * ((sw >> sh) & 7u) + 1u);
        const uint32_t  hq     = b[32 + 2 * ib + rr];
        const float     delta0 = (hq & 0x08u) != 0u ? -mq::ternaryShift : mq::ternaryShift;
        const float     delta1 = (hq & 0x80u) != 0u ? -mq::ternaryShift : mq::ternaryShift;
        const float     lut0[3] = { -1.0f + delta0, delta0, 1.0f + delta0 };
        const float     lut1[3] = { -1.0f + delta1, delta1, 1.0f + delta1 };
        const uint32_t  g0     = sm_iq1[(uint32_t) b[4 * ib + l0] | ((hq << 8) & 0x700u)];
        const uint32_t  g1     = sm_iq1[(uint32_t) b[4 * ib + l0 + 1] | ((hq << 4) & 0x700u)];
        return dl * (q4s_iq1_dot8(g0, lut0, x0, x1, x2, x3, x4, x5, x6, x7) +
                     q4s_iq1_dot8(g1, lut1, y0, y1, y2, y3, y4, y5, y6, y7));
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        const uint8_t * b    = row + (uint64_t) sb * 66u;
        const float     d    = q4d_f16(q4d_le16(b));
        const uint8_t * g    = b + 2 + 8 * ib;
        const uint32_t  aux  = q4d_le32(g + 4);
        const float     db   = d * (0.5f + (float) (aux >> 28)) * 0.25f;
        const uint64_t  gr0  = sm_iq2[g[l0]];
        const uint32_t  sg0  = sm_sgn[(aux >> (7 * l0)) & 127u];
        const uint64_t  gr1  = sm_iq2[g[l0 + 1]];
        const uint32_t  sg1  = sm_sgn[(aux >> (7 * (l0 + 1))) & 127u];
        return db * (q4s_iq2_dot8(gr0, sg0, x0, x1, x2, x3, x4, x5, x6, x7) +
                     q4s_iq2_dot8(gr1, sg1, y0, y1, y2, y3, y4, y5, y6, y7));
    } else {
        const uint8_t * b   = row + (uint64_t) sb * 74u;
        const float     d   = q4d_f16(q4d_le16(b));
        const int       rr  = l0 >> 1;
        const uint32_t  sc  = ((uint32_t) b[66 + ib] >> (4 * rr)) & 15u;
        const float     db  = d * (0.5f + (float) sc) * 0.25f;
        const uint32_t  q0  = q4d_le16(b + 2 + 2 * (4 * ib + l0));
        const uint32_t  q1  = q4d_le16(b + 2 + 2 * (4 * ib + l0 + 1));
        const uint64_t  gr0 = sm_iq2[q0 & 511u];
        const uint32_t  sg0 = sm_sgn[q0 >> 9];
        const uint64_t  gr1 = sm_iq2[q1 & 511u];
        const uint32_t  sg1 = sm_sgn[q1 >> 9];
        return db * (q4s_iq2_dot8(gr0, sg0, x0, x1, x2, x3, x4, x5, x6, x7) +
                     q4s_iq2_dot8(gr1, sg1, y0, y1, y2, y3, y4, y5, y6, y7));
    }
}

template <uint32_t TYPE>
inline void q4s_moef_iq_up_body(const q4_item & it, unsigned char * lds, const q4a_moe & a) {
    const int t  = it.by() / a.k_il;
    const int ju = it.by() - t * a.k_il;
    if (t >= a.T || ju >= a.k_il) {
        return;
    }
    const int e = a.sel[(int64_t) t * a.lsel + ju];
    if (e < 0 || (a.down.experts != nullptr && a.down.experts[e] == nullptr)) {
        return;
    }
    const uint8_t * bg = q4d_expert(a.gate, e);
    const uint8_t * bu = q4d_expert(a.up, e);
    if (bg == nullptr || bu == nullptr) {
        return;
    }
    uint32_t * sm_iq1;
    uint64_t * sm_iq2;
    uint32_t * sm_sgn;
    q4s_iq_load_luts<TYPE>(it, lds, sm_iq1, sm_iq2, sm_sgn);

    const int tid = it.tid();
    const int sgi = tid >> 4;
    const int l16 = tid & 15;
    const int r   = it.bx() * 8 + sgi;
    if (r >= a.n_ff) {
        return;
    }
    const sycl::sub_group sg   = it.ndi.get_sub_group();
    const uint8_t *       rg   = bg + (uint64_t) r * a.gate.row_bytes;
    const uint8_t *       ru   = bu + (uint64_t) r * a.up.row_bytes;
    const float *         x    = a.cur + (int64_t) t * a.ldx;
    const bool            xa16 = ((uintptr_t) x & 15u) == 0u;
    const int             nb   = a.n_embd / 256;
    const int             ib   = l16 >> 1;
    const int             l0   = (l16 & 1) * 2;
    float                 ag   = 0.0f;
    float                 au   = 0.0f;
    for (int sb = 0; sb < nb; ++sb) {
        const float * xp = x + sb * 256 + l16 * 16;
        float         x0, x1, x2, x3, x4, x5, x6, x7;
        float         y0, y1, y2, y3, y4, y5, y6, y7;
        q4h_ld4(xp, xa16, x0, x1, x2, x3);
        q4h_ld4(xp + 4, xa16, x4, x5, x6, x7);
        q4h_ld4(xp + 8, xa16, y0, y1, y2, y3);
        q4h_ld4(xp + 12, xa16, y4, y5, y6, y7);
        ag = ag + q4s_iq_dot16<TYPE>(rg, sb, ib, l0, sm_iq1, sm_iq2, sm_sgn, x0, x1, x2, x3, x4, x5, x6, x7, y0, y1, y2,
                                     y3, y4, y5, y6, y7);
        au = au + q4s_iq_dot16<TYPE>(ru, sb, ib, l0, sm_iq1, sm_iq2, sm_sgn, x0, x1, x2, x3, x4, x5, x6, x7, y0, y1, y2,
                                     y3, y4, y5, y6, y7);
    }
    const float vg = sycl::reduce_over_group(sg, ag, sycl::plus<float>());
    const float vu = sycl::reduce_over_group(sg, au, sycl::plus<float>());
    if (l16 == 0) {
        a.act[(int64_t) (t * a.k0 + ju) * a.lda + r] = q4x_silu(vg) * vu;
    }
}

template <uint32_t TYPE>
inline void q4s_moef_iq_down_body(const q4_item & it, unsigned char * lds, const q4a_moe & a) {
    const int t = it.by();
    if (t >= a.T) {
        return;
    }
    uint32_t * sm_iq1;
    uint64_t * sm_iq2;
    uint32_t * sm_sgn;
    q4s_iq_load_luts<TYPE>(it, lds, sm_iq1, sm_iq2, sm_sgn);

    const int tid = it.tid();
    const int sgi = tid >> 4;
    const int l16 = tid & 15;
    const int r   = it.bx() * 8 + sgi;
    if (r >= a.n_embd) {
        return;
    }
    const sycl::sub_group sg  = it.ndi.get_sub_group();
    const int             nb  = a.n_ff / 256;
    const int             ib  = l16 >> 1;
    const int             l0  = (l16 & 1) * 2;
    float                 tot = 0.0f;
    for (int ju = 0; ju < a.k_il; ++ju) {
        const int       e  = a.sel[(int64_t) t * a.lsel + ju];
        const float     wt = a.wts[(int64_t) t * a.lwt + ju];
        const uint8_t * bd = e >= 0 ? q4d_expert(a.down, e) : nullptr;
        if (bd == nullptr) {
            if (l16 == 0 && a.lane != nullptr) {
                tot = q4_fma(wt, a.lane[(int64_t) (t * a.k0 + ju) * a.ldlane + r], tot);
            }
            continue;
        }
        const uint8_t * row = bd + (uint64_t) r * a.down.row_bytes;
        const float *   x   = a.act + (int64_t) (t * a.k0 + ju) * a.lda;
        const bool      x16 = ((uintptr_t) x & 15u) == 0u;
        float           acc = 0.0f;
        for (int sb = 0; sb < nb; ++sb) {
            const float * xp = x + sb * 256 + l16 * 16;
            float         x0, x1, x2, x3, x4, x5, x6, x7;
            float         y0, y1, y2, y3, y4, y5, y6, y7;
            q4h_ld4(xp, x16, x0, x1, x2, x3);
            q4h_ld4(xp + 4, x16, x4, x5, x6, x7);
            q4h_ld4(xp + 8, x16, y0, y1, y2, y3);
            q4h_ld4(xp + 12, x16, y4, y5, y6, y7);
            acc = acc + q4s_iq_dot16<TYPE>(row, sb, ib, l0, sm_iq1, sm_iq2, sm_sgn, x0, x1, x2, x3, x4, x5, x6, x7, y0,
                                           y1, y2, y3, y4, y5, y6, y7);
        }
        const float s = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (l16 == 0) {
            tot = q4_fma(wt, s, tot);
        }
    }
    if (l16 == 0) {
        if (a.sh != nullptr) {
            tot = tot + a.sh[(int64_t) t * a.ldh + r];
        }
        a.out[(int64_t) t * a.ldo + r] = tot;
    }
}

template <uint32_t TYPE> void launch_moef_iq_up_t(sycl::queue & q, const q4a_moe & a, size_t gx, size_t gy) {
    const size_t lds_bytes = q4s_iq_lut_lds_bytes(TYPE);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_moef_iq_up<TYPE>>(
            q4s_range(gx, gy, 1, q4s_dfast_sg16_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_dfast_sg16_nt) {
                q4s_moef_iq_up_body<TYPE>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

template <uint32_t TYPE> void launch_moef_iq_down_t(sycl::queue & q, const q4a_moe & a, size_t gx, size_t gy) {
    const size_t lds_bytes = q4s_iq_lut_lds_bytes(TYPE);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_moef_iq_down<TYPE>>(
            q4s_range(gx, gy, 1, q4s_dfast_sg16_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4s_dfast_sg16_nt) {
                q4s_moef_iq_down_body<TYPE>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}
#endif

#if Q4_SYCL_SG != 16
template <int TC> void launch_hc_up_mix_q4k(sycl::queue & q, const q4a_hc_mix & a, size_t gx, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_hc_up_mix_q4k<q4k_hcfast_nt, TC>>(
            q4s_range(gx, 1, 1, q4k_hcfast_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_hcfast_nt) {
                q4k_hc_up_mix_q4k<q4k_hcfast_nt, TC>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}
#endif

template <int GRP_C, uint32_t KT_C>
void launch_attn_fast_t(sycl::queue & q, const q4a_attn & a, size_t slots, size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_attn_fast<q4k_attn_fast_nt, GRP_C, KT_C>>(
            q4s_range(slots, (size_t) a.kv.nkv, (size_t) a.seq.T_cap, q4k_attn_fast_nt),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_attn_fast_nt) {
                q4k_attn_fast<q4k_attn_fast_nt, GRP_C, KT_C>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

template <uint32_t TYPE, int P>
void launch_moef_gu_t(sycl::queue & q, const q4a_moevf & g, const q4_wdesc & up, size_t gx, size_t gy,
                      size_t lds_bytes) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_moevf_gu_swiglu<Q4_GEMV_NT, TYPE, P>>(
            q4s_range(gx, gy, 1, Q4_GEMV_NT), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_GEMV_NT) {
                q4k_moevf_gu_swiglu<Q4_GEMV_NT, TYPE, P>(q4_item(ndi), q4s_lds_ptr(lds), g, up);
            });
    });
}

template <int G32> void launch_moef_q4k_up_t(sycl::queue & q, const q4a_moe & a, size_t gx, size_t gy) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(32u * sizeof(float)), h);
        h.parallel_for<q4s_k_moef_q4k_up<G32>>(q4s_range(gx, gy, 1, Q4_GEMV_NT),
                                               [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_GEMV_NT) {
                                                   q4k_moef_q4k_up<G32>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                               });
    });
}

template <int G32> void launch_moef_q4k_down_t(sycl::queue & q, const q4a_moe & a, size_t gx, size_t gy) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(16u * sizeof(float)), h);
        h.parallel_for<q4s_k_moef_q4k_down<G32>>(q4s_range(gx, gy, 1, Q4_GEMV_NT),
                                                 [=](sycl::nd_item<3> ndi) Q4S_KERNEL(Q4_GEMV_NT) {
                                                     q4k_moef_q4k_down<G32>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                                 });
    });
}

}  // namespace

bool q4s_norm_fast_supported(const q4a_norm & a) {
    return a.rows > 0 && a.n >= 256 && (a.n % 4) == 0 && a.rope == nullptr && a.z == nullptr && a.post == 1.0f &&
           a.x != nullptr && a.y != nullptr;
}

void q4s_norm_fast(sycl::queue & q, const q4a_norm & a) {
    q4a_check_norm(a);
    if (a.rows == 0) {
        return;
    }
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(16u * sizeof(float)), h);
        h.parallel_for<q4s_k_norm_fast<q4k_hcfast_nt>>(q4s_range((size_t) a.rows, 1, 1, q4k_hcfast_nt),
                                                       [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_hcfast_nt) {
                                                           q4k_norm_fast<q4k_hcfast_nt>(q4_item(ndi), q4s_lds_ptr(lds),
                                                                                        a);
                                                       });
    });
}

bool q4s_hc_combine_norm_supported(const q4a_hc_combine & c, const q4a_norm & n) {
    return c.T >= 1 && c.hc >= 1 && c.hc <= 64 && c.n_embd >= 4 && c.n_embd <= 2048 && (c.n_embd % 4) == 0 &&
           n.n == c.n_embd && n.rows == c.T * c.hc && c.ldr == c.hc * c.n_embd && n.x == c.res && n.ldx == c.n_embd &&
           n.rope == nullptr && n.z == nullptr && n.post == 1.0f && c.res != nullptr && c.blk != nullptr &&
           c.inject != nullptr && n.y != nullptr;
}

void q4s_hc_combine_norm(sycl::queue & q, const q4a_hc_combine & c, const q4a_norm & n, bool allow_one_wg) {
    q4a_check_hc_combine(c);
    q4a_check_norm(n);
    const bool   one_wg = (allow_one_wg && c.hc == 4 && c.T > 8);
    const size_t gx     = (size_t) (one_wg ? c.T : n.rows);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(16u * sizeof(float)), h);
        h.parallel_for<q4s_k_hc_combine_norm<q4k_hcfast_nt>>(
            q4s_range(gx, 1, 1, q4k_hcfast_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_hcfast_nt) {
                q4k_hc_combine_norm<q4k_hcfast_nt>(q4_item(ndi), q4s_lds_ptr(lds), c, n, nullptr, 0, one_wg);
            });
    });
}

bool q4s_hc_up_mix_q4k_supported(const q4a_hc_mix & a) { return q4g_hc_up_mix_q4k_supported(a); }

void q4s_hc_up_mix_q4k(sycl::queue & q, const q4a_hc_mix & a) {
    q4a_check_hc_mix(a);
    const int    tc = a.T <= 1 ? 1 : (a.T <= 2 ? 2 : (a.T <= 4 ? 4 : 8));
    const size_t gx = (size_t) ((a.n_embd + 7) / 8);
#if Q4_SYCL_SG == 16
    switch (tc) {
        case 1: launch_hc_up_mix_q4k_sg16<1>(q, a, gx); break;
        case 2: launch_hc_up_mix_q4k_sg16<2>(q, a, gx); break;
        case 4: launch_hc_up_mix_q4k_sg16<4>(q, a, gx); break;
        default: launch_hc_up_mix_q4k_sg16<8>(q, a, gx); break;
    }
#else
    const size_t lds = (size_t) (tc * 256 + 16 * tc * a.hc) * sizeof(float);
    switch (tc) {
        case 1: launch_hc_up_mix_q4k<1>(q, a, gx, lds); break;
        case 2: launch_hc_up_mix_q4k<2>(q, a, gx, lds); break;
        case 4: launch_hc_up_mix_q4k<4>(q, a, gx, lds); break;
        default: launch_hc_up_mix_q4k<8>(q, a, gx, lds); break;
    }
#endif
}

bool q4s_gdn_fast_supported(const q4a_gdn & a) { return q4g_gdn_fast_supported(a); }

static void q4s_gdn_conv_prep_t1_launch(sycl::queue & q, const q4a_gdn & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(16u * sizeof(float)), h);
        h.parallel_for<q4s_k_gdn_conv_prep_t1<q4k_gdn_fast_nt>>(
            q4s_range((size_t) (q4a_gdn_cd(a) / q4k_gdn_fast_nt), 1, 1, q4k_gdn_fast_nt),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_gdn_fast_nt) {
                q4k_gdn_conv_prep_t1<q4k_gdn_fast_nt>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

void q4s_gdn_step_t1(sycl::queue & q, const q4a_gdn & a) {
    q4a_check_gdn(a, "conv");
    q4a_check_gdn(a, "scan");
    q4a_check_gdn(a, "out");
    q4s_gdn_conv_prep_t1_launch(q, a);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(256u * sizeof(float)), h);
        h.parallel_for<q4s_k_gdn_scan_t1<q4k_gdn_fast_nt>>(
            q4s_range((size_t) (a.Hv * 8), 1, 1, q4k_gdn_fast_nt),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_gdn_fast_nt) {
                q4k_gdn_scan_t1<q4k_gdn_fast_nt>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(16u * sizeof(float)), h);
        h.parallel_for<q4s_k_gdn_out_t1<q4k_gdn_fast_nt>>(
            q4s_range((size_t) (a.Hv / 2), (size_t) a.seq.T_cap, 1, q4k_gdn_fast_nt),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_gdn_fast_nt) {
                q4k_gdn_out_t1<q4k_gdn_fast_nt>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

void q4s_gdn_step_t1_v2(sycl::queue & q, const q4a_gdn & a, int n_cu) {
    if (n_cu > 2 * a.Hv) {
        q4s_gdn_step_t1(q, a);
        return;
    }
    q4a_check_gdn(a, "conv");
    q4a_check_gdn(a, "scan");
    q4a_check_gdn(a, "out");
    q4s_gdn_conv_prep_t1_launch(q, a);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size((128u + 128u + 128u + 8u) * sizeof(float)), h);
        h.parallel_for<q4s_k_gdn_scan_out_t1<512>>(
            q4s_range((size_t) a.Hv, 1, 1, 512u), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(512) {
                q4k_gdn_scan_out_t1<512>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

bool q4s_gdn_conv_prep_pf_supported(const q4a_gdn & a) { return q4g_gdn_conv_prep_pf_supported(a); }

void q4s_gdn_conv_prep_pf(sycl::queue & q, const q4a_gdn & a) {
    q4a_check_gdn(a, "conv");
    q4a_check_gdn(a, "prep");
    const size_t n_heads = (size_t) (2 * a.Hk + a.Hv);
    const size_t gx      = (n_heads + 7u) / 8u;
    const size_t gy      = (size_t) ((a.seq.T_cap + q4k_gdn_pf_conv_tt - 1) / q4k_gdn_pf_conv_tt);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(16u * sizeof(float)), h);
        h.parallel_for<q4s_k_gdn_conv_prep_pf<q4k_gdn_fast_nt>>(
            q4s_range(gx, gy, 1, q4k_gdn_fast_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_gdn_fast_nt) {
                q4k_gdn_conv_prep_pf<q4k_gdn_fast_nt>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

bool q4s_gdn_out_pf_supported(const q4a_gdn & a) { return q4g_gdn_out_pf_supported(a); }

void q4s_gdn_out_pf(sycl::queue & q, const q4a_gdn & a) {
    q4a_check_gdn(a, "out");
    const size_t gx = (size_t) ((a.Hv + 7) / 8);
    const size_t gy = (size_t) ((a.seq.T_cap + q4k_gdn_pf_out_tt - 1) / q4k_gdn_pf_out_tt);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(16u * sizeof(float)), h);
        h.parallel_for<q4s_k_gdn_out_pf<q4k_gdn_fast_nt>>(
            q4s_range(gx, gy, 1, q4k_gdn_fast_nt), [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_gdn_fast_nt) {
                q4k_gdn_out_pf<q4k_gdn_fast_nt>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

bool q4s_attn_fast_supported(const q4a_attn & a) { return q4g_attn_fast_supported(a); }

void q4s_attn_fast(sycl::queue & q, const q4a_attn & a0) {
    (void) q4k_attn_args_check(a0, a0.seq.T_cap);
    q4a_attn      a     = a0;
    a.t0                = 0;
    const int32_t slots = a.fast_slots > 0 ? a.fast_slots : q4a_attn_slots;
    if (slots < 1 || slots > q4k_attn_fast_nt) {
        throw q4::error("q4s_attn_fast: fast_slots out of range (1..256)");
    }
    a.fast_slots        = slots;
    const int    grp    = a.nh / a.kv.nkv;
    const size_t lds    = (size_t) q4k_attn_fast_lds(grp);
    if (grp == 8 && a.kv.kv_type == q4a_kv_q8_0) {
        launch_attn_fast_t<8, q4a_kv_q8_0>(q, a, (size_t) slots, lds);
    } else if (grp == 8 && a.kv.kv_type == q4a_kv_f16) {
        launch_attn_fast_t<8, q4a_kv_f16>(q, a, (size_t) slots, lds);
    } else if (grp == 8 && a.kv.kv_type == q4a_kv_f32) {
        launch_attn_fast_t<8, q4a_kv_f32>(q, a, (size_t) slots, lds);
    } else {
        launch_attn_fast_t<0, 0xffffffffu>(q, a, (size_t) slots, lds);
    }
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds_m(q4s_lds_size((size_t) (slots * 4)), h);
        h.parallel_for<q4s_k_attn_fast_merge<q4k_attn_fast_nt>>(
            q4s_range((size_t) a.nh, (size_t) a.seq.T_cap, 1, q4k_attn_fast_nt),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_attn_fast_nt) {
                q4k_attn_fast_merge<q4k_attn_fast_nt>(q4_item(ndi), q4s_lds_ptr(lds_m), a);
            });
    });
}

bool q4s_router_fast_supported(const q4a_router & a) { return q4g_router_fast_supported(a); }

void q4s_router_fast(sycl::queue & q, const q4a_router & a) {
    q4a_check_router(a);
    const size_t lds = (256u + 16u + 16u + 16u) * sizeof(float);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc l(q4s_lds_size(lds), h);
        h.parallel_for<q4s_k_router_fast<q4k_attn_fast_nt>>(q4s_range((size_t) a.T, 1, 1, q4k_attn_fast_nt),
                                                            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(q4k_attn_fast_nt) {
                                                                q4k_router_fast<q4k_attn_fast_nt>(q4_item(ndi),
                                                                                                  q4s_lds_ptr(l), a);
                                                            });
    });
}

bool q4s_moef_gu_supported(uint32_t type, uint64_t row_bytes) { return q4g_moef_gu_supported(type, row_bytes); }

void q4s_moef_gu_swiglu(sycl::queue & q, const q4a_moevf & g, const q4_wdesc & up, int prec) {
    q4f_moe_check(g, prec, "moevf_rows");
    const size_t gx  = (size_t) ((g.mm.w.n_out + 15) / 16);
    const size_t gy  = (size_t) (g.mm.T * g.k_il);
    const size_t lds = (size_t) q4f_moe_lds(g.mm.w.row_bytes);
    switch (g.mm.w.type) {
#define Q4_CASE(T)                                                   case q4::T_##T:                                                      if (prec == 2) {                                                     launch_moef_gu_t<q4::T_##T, 2>(q, g, up, gx, gy, lds);         } else {                                                             launch_moef_gu_t<q4::T_##T, 1>(q, g, up, gx, gy, lds);         }                                                                break;
        Q4_MOEF_TYPES(Q4_CASE)
#undef Q4_CASE
        default: throw q4::error("q4s_moef_gu_swiglu: unsupported type");
    }
}

bool q4s_moef_q4k_up_supported(const q4a_moe & a) { return q4g_moef_q4k_up_supported(a); }

void q4s_moef_q4k_up(sycl::queue & q, const q4a_moe & a) {
    const int    nb  = a.n_embd / 256;
    const int    g32 = nb >= 4 ? 4 : (nb >= 2 ? 2 : 1);
    const int    rpb = 8 / g32;
    const size_t gx  = (size_t) ((a.n_ff + rpb - 1) / rpb);
    const size_t gy  = (size_t) (a.T * a.k_il);
    if (g32 == 1) {
        launch_moef_q4k_up_t<1>(q, a, gx, gy);
    } else if (g32 == 2) {
        launch_moef_q4k_up_t<2>(q, a, gx, gy);
    } else {
        launch_moef_q4k_up_t<4>(q, a, gx, gy);
    }
}

bool q4s_moef_q4k_down_supported(const q4a_moe & a) { return q4g_moef_q4k_down_supported(a); }

void q4s_moef_q4k_down(sycl::queue & q, const q4a_moe & a) {
    const int    nb  = a.n_ff / 256;
    const int    g32 = nb >= 4 ? 4 : (nb >= 2 ? 2 : 1);
    const int    rpb = 8 / g32;
    const size_t gx  = (size_t) ((a.n_embd + rpb - 1) / rpb);
    const size_t gy  = (size_t) a.T;
    if (g32 == 1) {
        launch_moef_q4k_down_t<1>(q, a, gx, gy);
    } else if (g32 == 2) {
        launch_moef_q4k_down_t<2>(q, a, gx, gy);
    } else {
        launch_moef_q4k_down_t<4>(q, a, gx, gy);
    }
}

bool q4s_moef_iq_up_supported(const q4a_moe & a) {
#if Q4_SYCL_SG == 16
    if (a.T < 1 || a.T > 16 || q4a_moe_merged(a) || a.n_ff <= 0 || a.n_embd <= 0 || (a.n_embd % 256) != 0 ||
        a.k_il <= 0 || a.act == nullptr || a.cur == nullptr || a.sel == nullptr || a.gate.type != a.up.type) {
        return false;
    }
    const uint32_t ty = a.gate.type;
    return ty == q4::T_IQ1_S || ty == q4::T_IQ1_M || ty == q4::T_IQ2_XXS || ty == q4::T_IQ2_XS;
#else
    (void) a;
    return false;
#endif
}

void q4s_moef_iq_up(sycl::queue & q, const q4a_moe & a) {
#if Q4_SYCL_SG == 16
    if (!q4s_slm_fits(q, q4s_iq_lut_lds_bytes(a.gate.type))) {
        q4s_moe_up(q, a);
        return;
    }
    const size_t gx = (size_t) ((a.n_ff + 7) / 8);
    const size_t gy = (size_t) (a.T * a.k_il);
    switch (a.gate.type) {
        case q4::T_IQ1_S: launch_moef_iq_up_t<q4::T_IQ1_S>(q, a, gx, gy); break;
        case q4::T_IQ1_M: launch_moef_iq_up_t<q4::T_IQ1_M>(q, a, gx, gy); break;
        case q4::T_IQ2_XXS: launch_moef_iq_up_t<q4::T_IQ2_XXS>(q, a, gx, gy); break;
        case q4::T_IQ2_XS: launch_moef_iq_up_t<q4::T_IQ2_XS>(q, a, gx, gy); break;
        default: throw q4::error("q4s_moef_iq_up: unsupported type");
    }
#else
    (void) q;
    (void) a;
    throw q4::error("q4s_moef_iq_up: requires Q4_SYCL_SG == 16");
#endif
}

bool q4s_moef_iq_down_supported(const q4a_moe & a) {
#if Q4_SYCL_SG == 16
    if (a.T < 1 || a.T > 16 || a.n_ff <= 0 || (a.n_ff % 256) != 0 || a.n_embd <= 0 || a.k_il <= 0 ||
        a.act == nullptr || a.out == nullptr || a.sel == nullptr || a.wts == nullptr) {
        return false;
    }
    const uint32_t ty = a.down.type;
    return ty == q4::T_IQ1_S || ty == q4::T_IQ1_M || ty == q4::T_IQ2_XXS || ty == q4::T_IQ2_XS;
#else
    (void) a;
    return false;
#endif
}

void q4s_moef_iq_down(sycl::queue & q, const q4a_moe & a) {
#if Q4_SYCL_SG == 16
    if (!q4s_slm_fits(q, q4s_iq_lut_lds_bytes(a.down.type))) {
        q4s_moe_down(q, a);
        return;
    }
    const size_t gx = (size_t) ((a.n_embd + 7) / 8);
    const size_t gy = (size_t) a.T;
    switch (a.down.type) {
        case q4::T_IQ1_S: launch_moef_iq_down_t<q4::T_IQ1_S>(q, a, gx, gy); break;
        case q4::T_IQ1_M: launch_moef_iq_down_t<q4::T_IQ1_M>(q, a, gx, gy); break;
        case q4::T_IQ2_XXS: launch_moef_iq_down_t<q4::T_IQ2_XXS>(q, a, gx, gy); break;
        case q4::T_IQ2_XS: launch_moef_iq_down_t<q4::T_IQ2_XS>(q, a, gx, gy); break;
        default: throw q4::error("q4s_moef_iq_down: unsupported type");
    }
#else
    (void) q;
    (void) a;
    throw q4::error("q4s_moef_iq_down: requires Q4_SYCL_SG == 16");
#endif
}

void q4s_decode_fast_check(sycl::queue & q) {
    q4s_check_kernel<q4s_k_norm_fast<q4k_hcfast_nt>>(q, q4k_hcfast_nt, "q4k_norm_fast<256>");
    q4s_check_kernel<q4s_k_hc_combine_norm<q4k_hcfast_nt>>(q, q4k_hcfast_nt, "q4k_hc_combine_norm<256>");
#if Q4_SYCL_SG == 16
    q4s_check_kernel<q4s_k_hc_up_mix_q4k_sg16<1>>(q, q4s_dfast_sg16_nt, "q4s_hc_up_mix_q4k_sg16<1>");
    q4s_check_kernel<q4s_k_hc_up_mix_q4k_sg16<2>>(q, q4s_dfast_sg16_nt, "q4s_hc_up_mix_q4k_sg16<2>");
    q4s_check_kernel<q4s_k_hc_up_mix_q4k_sg16<4>>(q, q4s_dfast_sg16_nt, "q4s_hc_up_mix_q4k_sg16<4>");
    q4s_check_kernel<q4s_k_hc_up_mix_q4k_sg16<8>>(q, q4s_dfast_sg16_nt, "q4s_hc_up_mix_q4k_sg16<8>");
    q4s_check_kernel<q4s_k_moef_iq_up<q4::T_IQ1_S>>(q, q4s_dfast_sg16_nt, "q4s_moef_iq_up<IQ1_S>");
    q4s_check_kernel<q4s_k_moef_iq_up<q4::T_IQ1_M>>(q, q4s_dfast_sg16_nt, "q4s_moef_iq_up<IQ1_M>");
    q4s_check_kernel<q4s_k_moef_iq_up<q4::T_IQ2_XXS>>(q, q4s_dfast_sg16_nt, "q4s_moef_iq_up<IQ2_XXS>");
    q4s_check_kernel<q4s_k_moef_iq_up<q4::T_IQ2_XS>>(q, q4s_dfast_sg16_nt, "q4s_moef_iq_up<IQ2_XS>");
    q4s_check_kernel<q4s_k_moef_iq_down<q4::T_IQ1_S>>(q, q4s_dfast_sg16_nt, "q4s_moef_iq_down<IQ1_S>");
    q4s_check_kernel<q4s_k_moef_iq_down<q4::T_IQ1_M>>(q, q4s_dfast_sg16_nt, "q4s_moef_iq_down<IQ1_M>");
    q4s_check_kernel<q4s_k_moef_iq_down<q4::T_IQ2_XXS>>(q, q4s_dfast_sg16_nt, "q4s_moef_iq_down<IQ2_XXS>");
    q4s_check_kernel<q4s_k_moef_iq_down<q4::T_IQ2_XS>>(q, q4s_dfast_sg16_nt, "q4s_moef_iq_down<IQ2_XS>");
#else
    q4s_check_kernel<q4s_k_hc_up_mix_q4k<q4k_hcfast_nt, 1>>(q, q4k_hcfast_nt, "q4k_hc_up_mix_q4k<256, 1>");
    q4s_check_kernel<q4s_k_hc_up_mix_q4k<q4k_hcfast_nt, 2>>(q, q4k_hcfast_nt, "q4k_hc_up_mix_q4k<256, 2>");
    q4s_check_kernel<q4s_k_hc_up_mix_q4k<q4k_hcfast_nt, 4>>(q, q4k_hcfast_nt, "q4k_hc_up_mix_q4k<256, 4>");
    q4s_check_kernel<q4s_k_hc_up_mix_q4k<q4k_hcfast_nt, 8>>(q, q4k_hcfast_nt, "q4k_hc_up_mix_q4k<256, 8>");
#endif
    q4s_check_kernel<q4s_k_gdn_conv_prep_t1<q4k_gdn_fast_nt>>(q, q4k_gdn_fast_nt, "q4k_gdn_conv_prep_t1<256>");
    q4s_check_kernel<q4s_k_gdn_scan_t1<q4k_gdn_fast_nt>>(q, q4k_gdn_fast_nt, "q4k_gdn_scan_t1<256>");
    q4s_check_kernel<q4s_k_gdn_out_t1<q4k_gdn_fast_nt>>(q, q4k_gdn_fast_nt, "q4k_gdn_out_t1<256>");
    q4s_check_kernel<q4s_k_gdn_scan_out_t1<512>>(q, 512, "q4k_gdn_scan_out_t1<512>");
    q4s_check_kernel<q4s_k_gdn_conv_prep_pf<q4k_gdn_fast_nt>>(q, q4k_gdn_fast_nt, "q4k_gdn_conv_prep_pf<256>");
    q4s_check_kernel<q4s_k_gdn_out_pf<q4k_gdn_fast_nt>>(q, q4k_gdn_fast_nt, "q4k_gdn_out_pf<256>");
    q4s_check_kernel<q4s_k_attn_fast<q4k_attn_fast_nt, 0, 0xffffffffu>>(q, q4k_attn_fast_nt, "q4k_attn_fast<256>");
    q4s_check_kernel<q4s_k_attn_fast<q4k_attn_fast_nt, 8, q4a_kv_q8_0>>(q, q4k_attn_fast_nt,
                                                                        "q4k_attn_fast<256, 8, q8_0>");
    q4s_check_kernel<q4s_k_attn_fast<q4k_attn_fast_nt, 8, q4a_kv_f16>>(q, q4k_attn_fast_nt,
                                                                       "q4k_attn_fast<256, 8, f16>");
    q4s_check_kernel<q4s_k_attn_fast<q4k_attn_fast_nt, 8, q4a_kv_f32>>(q, q4k_attn_fast_nt,
                                                                       "q4k_attn_fast<256, 8, f32>");
    q4s_check_kernel<q4s_k_attn_fast_merge<q4k_attn_fast_nt>>(q, q4k_attn_fast_nt, "q4k_attn_fast_merge<256>");
    q4s_check_kernel<q4s_k_router_fast<q4k_attn_fast_nt>>(q, q4k_attn_fast_nt, "q4k_router_fast<256>");
#define Q4_CASE(T)                                                                                                      q4s_check_kernel<q4s_k_moevf_gu_swiglu<Q4_GEMV_NT, q4::T_##T, 1>>(q, Q4_GEMV_NT,                                                                                                      "q4k_moevf_gu_swiglu<256, " #T ", 1>");           q4s_check_kernel<q4s_k_moevf_gu_swiglu<Q4_GEMV_NT, q4::T_##T, 2>>(q, Q4_GEMV_NT,                                                                                                      "q4k_moevf_gu_swiglu<256, " #T ", 2>");
    Q4_MOEF_TYPES(Q4_CASE)
#undef Q4_CASE
    q4s_check_kernel<q4s_k_moef_q4k_up<1>>(q, Q4_GEMV_NT, "q4k_moef_q4k_up<1>");
    q4s_check_kernel<q4s_k_moef_q4k_up<2>>(q, Q4_GEMV_NT, "q4k_moef_q4k_up<2>");
    q4s_check_kernel<q4s_k_moef_q4k_up<4>>(q, Q4_GEMV_NT, "q4k_moef_q4k_up<4>");
    q4s_check_kernel<q4s_k_moef_q4k_down<1>>(q, Q4_GEMV_NT, "q4k_moef_q4k_down<1>");
    q4s_check_kernel<q4s_k_moef_q4k_down<2>>(q, Q4_GEMV_NT, "q4k_moef_q4k_down<2>");
    q4s_check_kernel<q4s_k_moef_q4k_down<4>>(q, Q4_GEMV_NT, "q4k_moef_q4k_down<4>");
}
