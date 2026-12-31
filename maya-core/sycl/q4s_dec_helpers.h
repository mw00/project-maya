// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// sycl/q4s_dec_helpers.h - Coalesced SG=16 vector-load decode helpers for Intel Xe2 / Arc GPUs:
//   - Bit-level zero-uitof FP4 E2M1 decode (zero memory LUT)
//   - Branchless 8-block uint2 (136 B) MXFP4 1-row and 2-row simultaneous dots
//   - Coalesced 2-block uint32 (72 B) NVFP4 1-row and 2-row simultaneous dots
//   - Branchless 4-block uint2 (136 B) / 2-block uint32 (68 B) Q8_0 1-row and 2-row simultaneous dots
//   - Coalesced 2-block uint32 (132 B) IQ2_XXS 1-row and 2-row simultaneous dots

#pragma once

#include "q4_sycl.h"
#include "../gpu/q4k_decode.h"

#if Q4_SYCL_SG == 16

namespace q4s_dec {

// Exact E2M1 doubled value {0,1,2,3,4,6,8,12} * (-1)^sign (zero memory LUT, +0.0f for both 0x0 and 0x8).
inline float fp4_twice(uint32_t c) {
    const uint32_t m   = (0xC8643210u >> ((c & 7u) << 2)) & 15u;
    const float    mag = (float) m;
    const uint32_t sgn = (m != 0u) ? ((c & 8u) << 28) : 0u;
    return q4_as_f32(q4_as_u32(mag) | sgn);
}

// Branchless sign-bit injection for positive lattice grid byte values (bit-exact with q4d_byte * q4d_sign).
inline float iq_signed_byte(uint64_t grid, uint32_t signs, int j) {
    const uint32_t u = q4_as_u32((float) (uint32_t) ((grid >> (8 * j)) & 0xffu));
    return q4_as_f32(u | ((signs << (31 - j)) & 0x80000000u));
}

inline float iq_signed_byte32(uint32_t grid, uint32_t signs, int j, int sj) {
    const uint32_t u = q4_as_u32((float) (uint32_t) ((grid >> (8 * j)) & 0xffu));
    return q4_as_f32(u | ((signs << (31 - sj)) & 0x80000000u));
}

inline void ld4_f32(const float * p, bool a16, float & v0, float & v1, float & v2, float & v3) {
    if (a16) {
        const sycl::float4 v = *reinterpret_cast<const sycl::float4 *>(p);
        v0                   = v.x();
        v1                   = v.y();
        v2                   = v.z();
        v3                   = v.w();
    } else {
        v0 = p[0];
        v1 = p[1];
        v2 = p[2];
        v3 = p[3];
    }
}

inline float mxfp4_dot4_vals(uint32_t q4, float l0, float l1, float l2, float l3,
                             float h0, float h1, float h2, float h3) {
    float s = fp4_twice(q4 & 15u) * l0;
    s       = q4_fma(fp4_twice((q4 >> 8) & 15u), l1, s);
    s       = q4_fma(fp4_twice((q4 >> 16) & 15u), l2, s);
    s       = q4_fma(fp4_twice((q4 >> 24) & 15u), l3, s);
    s       = q4_fma(fp4_twice((q4 >> 4) & 15u), h0, s);
    s       = q4_fma(fp4_twice((q4 >> 12) & 15u), h1, s);
    s       = q4_fma(fp4_twice((q4 >> 20) & 15u), h2, s);
    s       = q4_fma(fp4_twice((q4 >> 28) & 15u), h3, s);
    return s;
}

inline float mxfp4_dot4(uint32_t q4, const float * xlo, const float * xhi, bool xa16) {
    float l0, l1, l2, l3, h0, h1, h2, h3;
    ld4_f32(xlo, xa16, l0, l1, l2, l3);
    ld4_f32(xhi, xa16, h0, h1, h2, h3);
    return mxfp4_dot4_vals(q4, l0, l1, l2, l3, h0, h1, h2, h3);
}

inline float q8_dot4_vals(uint32_t q4, float x0, float x1, float x2, float x3) {
    float s = (float) (int) (int8_t) (q4 & 0xffu) * x0;
    s       = q4_fma((float) (int) (int8_t) ((q4 >> 8) & 0xffu), x1, s);
    s       = q4_fma((float) (int) (int8_t) ((q4 >> 16) & 0xffu), x2, s);
    s       = q4_fma((float) (int) (int8_t) ((q4 >> 24) & 0xffu), x3, s);
    return s;
}

inline float q8_dot4(uint32_t q4, const float * xp, bool xa16) {
    float x0, x1, x2, x3;
    ld4_f32(xp, xa16, x0, x1, x2, x3);
    return q8_dot4_vals(q4, x0, x1, x2, x3);
}

inline void mxfp4_unpack8(const sycl::sub_group & sg, int l16, int b, int e_src, uint32_t sh,
                          const sycl::uint2 * p, float & d, uint32_t & qlo, uint32_t & qhi) {
    (void) sh;
    const sycl::uint2 v0 = p[l16];
    uint32_t          n0 = sycl::shift_group_left(sg, v0.x(), 1);
    uint32_t          n1 = sycl::shift_group_left(sg, v0.y(), 1);
    if (l16 == 15) {
        const sycl::uint2 vt = p[16];
        n0                   = vt.x();
        n1                   = vt.y();
    }
    const uint32_t ew = (b < 4) ? v0.x() : v0.y();
    const uint32_t eb = sycl::select_from_group(sg, (ew >> ((b & 3) * 8)) & 0xffu, e_src);
    d                 = q4d_e8m0_half(eb);
    const int      ws = (b + 1) >> 2;
    const uint32_t a0 = (ws == 0) ? v0.x() : ((ws == 1) ? v0.y() : n0);
    const uint32_t a1 = (ws == 0) ? v0.y() : ((ws == 1) ? n0 : n1);
    const uint32_t a2 = (ws == 0) ? n0 : n1;
    const uint32_t bs = (uint32_t) (((b + 1) & 3) * 8);
    if (bs == 0u) {
        qlo = a0;
        qhi = a1;
    } else {
        qlo = (a0 >> bs) | (a1 << (32u - bs));
        qhi = (a1 >> bs) | (a2 << (32u - bs));
    }
}

template <int TC, class XPtrFn>
inline void mxfp4_row_dot_sg16(const sycl::sub_group & sg, int l16, const uint8_t * row, int n_in, bool xa16,
                               XPtrFn && x_ptr, float (&acc)[TC]) {
    const int nb = n_in >> 5;
    int       bi = 0;
    if (((uintptr_t) row & 7u) == 0u && nb >= 8) {
        const sycl::uint2 * row64 = reinterpret_cast<const sycl::uint2 *>(row);
        const int           b     = l16 >> 1;
        const int           k     = l16 & 1;
        const int           e_src = l16 & ~1;
        const uint32_t      sh    = (uint32_t) ((b == 7 ? 1 : (b + 1)) * 8);
        const int           n8    = nb >> 3;
        for (int qi = 0; qi < n8; ++qi) {
            float    d;
            uint32_t qlo, qhi;
            mxfp4_unpack8(sg, l16, b, e_src, sh, row64 + (uint64_t) qi * 17u, d, qlo, qhi);
            const int xo = (qi * 8 + b) * 32 + k * 8;
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                const float * xp = x_ptr(t) + xo;
                const float   s  = mxfp4_dot4(qlo, xp, xp + 16, xa16) + mxfp4_dot4(qhi, xp + 4, xp + 20, xa16);
                acc[t]           = q4_fma(d, s, acc[t]);
            }
        }
        bi = n8 * 8;
    }
    if (((uintptr_t) (row + (uint64_t) bi * 17u) & 3u) == 0u && (nb - bi) >= 4) {
        const uint32_t * row32 = reinterpret_cast<const uint32_t *>(row + (uint64_t) bi * 17u);
        const int        b     = l16 >> 2;
        const int        k     = l16 & 3;
        const int        e_src = b << 2;
        const uint32_t   sh    = (uint32_t) ((b == 3 ? 1 : (b + 1)) * 8);
        const int        n4    = (nb - bi) >> 2;
        for (int qi = 0; qi < n4; ++qi) {
            const uint32_t * p  = row32 + (uint64_t) qi * 17u;
            const uint32_t   w0 = p[l16];
            uint32_t         w1 = sycl::shift_group_left(sg, w0, 1);
            if (l16 == 15) w1 = p[16];
            const uint32_t eb = sycl::select_from_group(sg, (w0 >> (b * 8)) & 0xffu, e_src);
            const float    d  = q4d_e8m0_half(eb);
            const uint32_t q4 = (b == 3) ? w1 : ((w0 >> sh) | (w1 << (32u - sh)));
            const int      xo = (bi + qi * 4 + b) * 32 + k * 4;
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                const float * xp = x_ptr(t) + xo;
                acc[t]           = q4_fma(d, mxfp4_dot4(q4, xp, xp + 16, xa16), acc[t]);
            }
        }
        bi += n4 * 4;
    }
    for (; bi < nb; ++bi) {
        const uint8_t * b  = row + (uint64_t) bi * 17u;
        const uint32_t  e0 = (l16 == 0) ? (uint32_t) b[0] : 0u;
        const float     d  = q4d_e8m0_half(sycl::select_from_group(sg, e0, 0));
        const uint32_t  qb = b[1 + l16];
        const float     w0 = fp4_twice(qb & 15u);
        const float     w1 = fp4_twice(qb >> 4);
        const int       xo = bi * 32;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const float * xp = x_ptr(t) + xo;
            acc[t]           = q4_fma(d, q4_fma(w1, xp[16 + l16], w0 * xp[l16]), acc[t]);
        }
    }
}

inline void mxfp4_2row_dot_sg16(const sycl::sub_group & sg, int l16, const uint8_t * row0, const uint8_t * row1,
                                int n_in, bool xa16, const float * x, float & acc0, float & acc1) {
    const int nb = n_in >> 5;
    int       bi = 0;
    if (((uintptr_t) row0 & 7u) == 0u && ((uintptr_t) row1 & 7u) == 0u && nb >= 8) {
        const sycl::uint2 * r0_64 = reinterpret_cast<const sycl::uint2 *>(row0);
        const sycl::uint2 * r1_64 = reinterpret_cast<const sycl::uint2 *>(row1);
        const int           b     = l16 >> 1;
        const int           k     = l16 & 1;
        const int           e_src = l16 & ~1;
        const uint32_t      sh    = (uint32_t) ((b == 7 ? 1 : (b + 1)) * 8);
        const int           n8    = nb >> 3;
        for (int qi = 0; qi < n8; ++qi) {
            float    d0, d1;
            uint32_t qlo0, qhi0, qlo1, qhi1;
            mxfp4_unpack8(sg, l16, b, e_src, sh, r0_64 + (uint64_t) qi * 17u, d0, qlo0, qhi0);
            mxfp4_unpack8(sg, l16, b, e_src, sh, r1_64 + (uint64_t) qi * 17u, d1, qlo1, qhi1);
            const float * xp = x + (qi * 8 + b) * 32 + k * 8;
            float         l0, l1, l2, l3, h0, h1, h2, h3;
            ld4_f32(xp, xa16, l0, l1, l2, l3);
            ld4_f32(xp + 16, xa16, h0, h1, h2, h3);
            float s0 = mxfp4_dot4_vals(qlo0, l0, l1, l2, l3, h0, h1, h2, h3);
            float s1 = mxfp4_dot4_vals(qlo1, l0, l1, l2, l3, h0, h1, h2, h3);
            ld4_f32(xp + 4, xa16, l0, l1, l2, l3);
            ld4_f32(xp + 20, xa16, h0, h1, h2, h3);
            s0   = s0 + mxfp4_dot4_vals(qhi0, l0, l1, l2, l3, h0, h1, h2, h3);
            s1   = s1 + mxfp4_dot4_vals(qhi1, l0, l1, l2, l3, h0, h1, h2, h3);
            acc0 = q4_fma(d0, s0, acc0);
            acc1 = q4_fma(d1, s1, acc1);
        }
        bi = n8 * 8;
    }
    if (bi < nb) {
        float a0[1] = {acc0}, a1[1] = {acc1};
        const int rem = (nb - bi) * 32;
        mxfp4_row_dot_sg16<1>(sg, l16, row0 + (uint64_t) bi * 17u, rem, xa16, [&](int) { return x + bi * 32; }, a0);
        mxfp4_row_dot_sg16<1>(sg, l16, row1 + (uint64_t) bi * 17u, rem, xa16, [&](int) { return x + bi * 32; }, a1);
        acc0 = a0[0];
        acc1 = a1[0];
    }
}

template <int TC, class XPtrFn>
inline void nvfp4_row_dot_sg16(const sycl::sub_group & sg, int l16, const uint8_t * row, int n_in, bool xa16,
                               XPtrFn && x_ptr, float (&acc)[TC]) {
    const int nb = n_in >> 6;
    int       bi = 0;
    if (((uintptr_t) row & 3u) == 0u && nb >= 2) {
        const uint32_t * row32 = reinterpret_cast<const uint32_t *>(row);
        const int        b     = l16 >> 3;
        const int        k     = l16 & 7;
        const int        s     = k >> 1;
        const int        h     = k & 1;
        const int        n2    = nb >> 1;
        for (int qi = 0; qi < n2; ++qi) {
            const uint32_t * p  = row32 + (uint64_t) qi * 18u;
            const uint32_t   w0 = p[l16];
            const uint32_t   w1 = sycl::shift_group_left(sg, w0, 1);
            uint32_t         w2 = sycl::shift_group_left(sg, w0, 2);
            if (l16 == 14) w2 = p[16];
            if (l16 == 15) w2 = p[17];
            const uint32_t sc_lane = (b == 0) ? 0u : 9u;
            const uint32_t scw     = sycl::select_from_group(sg, w0, sc_lane);
            const float    d   = q4d_ue4m3_half((scw >> (s * 8)) & 0xffu);
            const uint32_t q4  = (b == 0) ? w1 : w2;
            const int      xo  = (qi * 2 + b) * 64 + s * 16 + h * 4;
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                const float * xp = x_ptr(t) + xo;
                acc[t]           = q4_fma(d, mxfp4_dot4(q4, xp, xp + 8, xa16), acc[t]);
            }
        }
        bi = n2 * 2;
    }
    const int s  = l16 >> 2;
    const int qi = (l16 & 3) * 2;
    for (; bi < nb; ++bi) {
        const uint8_t * b   = row + (uint64_t) bi * 36u;
        const float     d   = q4d_ue4m3_half(b[s]);
        const uint32_t  q01 = q4d_le16(b + 4 + 8 * s + qi);
        const uint32_t  q0  = q01 & 0xffu;
        const uint32_t  q1  = q01 >> 8;
        const float     w0  = fp4_twice(q0 & 15u);
        const float     w1  = fp4_twice(q1 & 15u);
        const float     w2  = fp4_twice(q0 >> 4);
        const float     w3  = fp4_twice(q1 >> 4);
        const int       xo  = bi * 64 + s * 16 + qi;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const float * xp = x_ptr(t) + xo;
            const float   v  = q4_fma(w3, xp[9], q4_fma(w2, xp[8], q4_fma(w1, xp[1], w0 * xp[0])));
            acc[t]           = q4_fma(d, v, acc[t]);
        }
    }
}

inline void nvfp4_2row_dot_sg16(const sycl::sub_group & sg, int l16, const uint8_t * row0, const uint8_t * row1,
                                int n_in, bool xa16, const float * x, float & acc0, float & acc1) {
    const int nb = n_in >> 6;
    int       bi = 0;
    if (((uintptr_t) row0 & 3u) == 0u && ((uintptr_t) row1 & 3u) == 0u && nb >= 2) {
        const uint32_t * r0_32 = reinterpret_cast<const uint32_t *>(row0);
        const uint32_t * r1_32 = reinterpret_cast<const uint32_t *>(row1);
        const int        b     = l16 >> 3;
        const int        k     = l16 & 7;
        const int        s     = k >> 1;
        const int        h     = k & 1;
        const int        n2    = nb >> 1;
        for (int qi = 0; qi < n2; ++qi) {
            const uint32_t * p0   = r0_32 + (uint64_t) qi * 18u;
            const uint32_t * p1   = r1_32 + (uint64_t) qi * 18u;
            const uint32_t   w0a  = p0[l16];
            const uint32_t   w0b  = p1[l16];
            const uint32_t   w1a  = sycl::shift_group_left(sg, w0a, 1);
            const uint32_t   w1b  = sycl::shift_group_left(sg, w0b, 1);
            uint32_t         w2a  = sycl::shift_group_left(sg, w0a, 2);
            uint32_t         w2b  = sycl::shift_group_left(sg, w0b, 2);
            if (l16 == 14) { w2a = p0[16]; w2b = p1[16]; }
            if (l16 == 15) { w2a = p0[17]; w2b = p1[17]; }
            const uint32_t sc_lane = (b == 0) ? 0u : 9u;
            const uint32_t scwa    = sycl::select_from_group(sg, w0a, sc_lane);
            const uint32_t scwb    = sycl::select_from_group(sg, w0b, sc_lane);
            const float    d0   = q4d_ue4m3_half((scwa >> (s * 8)) & 0xffu);
            const float    d1   = q4d_ue4m3_half((scwb >> (s * 8)) & 0xffu);
            const uint32_t q4a  = (b == 0) ? w1a : w2a;
            const uint32_t q4b  = (b == 0) ? w1b : w2b;
            const float *  xp   = x + (qi * 2 + b) * 64 + s * 16 + h * 4;
            float          l0, l1, l2, l3, h0, h1, h2, h3;
            ld4_f32(xp, xa16, l0, l1, l2, l3);
            ld4_f32(xp + 8, xa16, h0, h1, h2, h3);
            acc0 = q4_fma(d0, mxfp4_dot4_vals(q4a, l0, l1, l2, l3, h0, h1, h2, h3), acc0);
            acc1 = q4_fma(d1, mxfp4_dot4_vals(q4b, l0, l1, l2, l3, h0, h1, h2, h3), acc1);
        }
        bi = n2 * 2;
    }
    if (bi < nb) {
        float a0[1] = {acc0}, a1[1] = {acc1};
        const int rem = (nb - bi) * 64;
        nvfp4_row_dot_sg16<1>(sg, l16, row0 + (uint64_t) bi * 36u, rem, xa16, [&](int) { return x + bi * 64; }, a0);
        nvfp4_row_dot_sg16<1>(sg, l16, row1 + (uint64_t) bi * 36u, rem, xa16, [&](int) { return x + bi * 64; }, a1);
        acc0 = a0[0];
        acc1 = a1[0];
    }
}

inline void q8_0_unpack4(const sycl::sub_group & sg, int l16, int b, int d_src, uint32_t sh,
                         const sycl::uint2 * p, float & d, uint32_t & qlo, uint32_t & qhi) {
    (void) sh;
    const sycl::uint2 v0 = p[l16];
    uint32_t          n0 = sycl::shift_group_left(sg, v0.x(), 1);
    uint32_t          n1 = sycl::shift_group_left(sg, v0.y(), 1);
    if (l16 == 15) {
        const sycl::uint2 vt = p[16];
        n0                   = vt.x();
        n1                   = vt.y();
    }
    const uint32_t dw = (b < 2) ? v0.x() : v0.y();
    const uint32_t dh = sycl::select_from_group(sg, (dw >> ((b & 1) * 16)) & 0xffffu, d_src);
    d                 = q4_f16_to_f32((uint16_t) dh);
    const bool     hi = (b >= 2);
    const uint32_t a0 = hi ? v0.y() : v0.x();
    const uint32_t a1 = hi ? n0 : v0.y();
    const uint32_t a2 = hi ? n1 : n0;
    if ((b & 1) == 0) {
        qlo = (a0 >> 16) | (a1 << 16);
        qhi = (a1 >> 16) | (a2 << 16);
    } else {
        qlo = a1;
        qhi = a2;
    }
}

template <int TC, class XPtrFn>
inline void q8_0_row_dot_sg16(const sycl::sub_group & sg, int l16, const uint8_t * row, int n_in, bool xa16,
                              XPtrFn && x_ptr, float (&acc)[TC]) {
    const int nb = n_in >> 5;
    int       bi = 0;
    if (((uintptr_t) row & 7u) == 0u && nb >= 4) {
        const sycl::uint2 * row64 = reinterpret_cast<const sycl::uint2 *>(row);
        const int           b     = l16 >> 2;
        const int           k     = l16 & 3;
        const int           d_src = b << 2;
        const uint32_t      sh    = (uint32_t) ((b == 3 ? 1 : (b + 1)) * 16);
        const int           n4    = nb >> 2;
        for (int qi = 0; qi < n4; ++qi) {
            float    d;
            uint32_t qlo, qhi;
            q8_0_unpack4(sg, l16, b, d_src, sh, row64 + (uint64_t) qi * 17u, d, qlo, qhi);
            const int xo = (qi * 4 + b) * 32 + k * 8;
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                const float * xp = x_ptr(t) + xo;
                const float   s  = q8_dot4(qlo, xp, xa16) + q8_dot4(qhi, xp + 4, xa16);
                acc[t]           = q4_fma(d, s, acc[t]);
            }
        }
        bi = n4 * 4;
    }
    if (((uintptr_t) (row + (uint64_t) bi * 34u) & 3u) == 0u && (nb - bi) >= 2) {
        const uint32_t * row32 = reinterpret_cast<const uint32_t *>(row + (uint64_t) bi * 34u);
        const int        n2    = (nb - bi) >> 1;
        for (int qi = 0; qi < n2; ++qi) {
            const uint32_t * p  = row32 + (uint64_t) qi * 17u;
            const uint32_t   w0 = p[l16];
            uint32_t         w1 = sycl::shift_group_left(sg, w0, 1);
            if (l16 == 15) w1 = p[16];
            const uint32_t h0 = sycl::select_from_group(sg, w0, 0);
            const uint32_t h1 = sycl::select_from_group(sg, w0, 8);
            const float    d  = l16 < 8 ? q4_f16_to_f32((uint16_t) (h0 & 0xffffu))
                                        : q4_f16_to_f32((uint16_t) (h1 >> 16));
            const uint32_t q4 = l16 < 8 ? ((w0 >> 16) | (w1 << 16)) : w1;
            const int      xo = (bi + qi * 2) * 32 + l16 * 4;
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                acc[t] = q4_fma(d, q8_dot4(q4, x_ptr(t) + xo, xa16), acc[t]);
            }
        }
        bi += n2 * 2;
    }
    for (; bi < nb; ++bi) {
        const uint8_t * b  = row + (uint64_t) bi * 34u;
        const uint32_t  dh = (l16 == 0) ? q4d_le16(b) : 0u;
        const float     d  = q4_f16_to_f32((uint16_t) sycl::select_from_group(sg, dh, 0));
        const uint32_t  q2 = q4d_le16(b + 2 + 2 * l16);
        const float     w0 = (float) (int) (int8_t) (q2 & 0xffu);
        const float     w1 = (float) (int) (int8_t) (q2 >> 8);
        const int       xo = bi * 32 + 2 * l16;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const float * xp = x_ptr(t) + xo;
            acc[t]           = q4_fma(d, q4_fma(w1, xp[1], w0 * xp[0]), acc[t]);
        }
    }
}

inline void q8_0_2row_dot_sg16(const sycl::sub_group & sg, int l16, const uint8_t * row0, const uint8_t * row1,
                               int n_in, bool xa16, const float * x, float & acc0, float & acc1) {
    const int nb = n_in >> 5;
    int       bi = 0;
    if (((uintptr_t) row0 & 7u) == 0u && ((uintptr_t) row1 & 7u) == 0u && nb >= 4) {
        const sycl::uint2 * r0_64 = reinterpret_cast<const sycl::uint2 *>(row0);
        const sycl::uint2 * r1_64 = reinterpret_cast<const sycl::uint2 *>(row1);
        const int           b     = l16 >> 2;
        const int           k     = l16 & 3;
        const int           d_src = b << 2;
        const uint32_t      sh    = (uint32_t) ((b == 3 ? 1 : (b + 1)) * 16);
        const int           n4    = nb >> 2;
        for (int qi = 0; qi < n4; ++qi) {
            float    d0, d1;
            uint32_t qlo0, qhi0, qlo1, qhi1;
            q8_0_unpack4(sg, l16, b, d_src, sh, r0_64 + (uint64_t) qi * 17u, d0, qlo0, qhi0);
            q8_0_unpack4(sg, l16, b, d_src, sh, r1_64 + (uint64_t) qi * 17u, d1, qlo1, qhi1);
            const float * xp = x + (qi * 4 + b) * 32 + k * 8;
            float         x0, x1, x2, x3, x4, x5, x6, x7;
            ld4_f32(xp, xa16, x0, x1, x2, x3);
            ld4_f32(xp + 4, xa16, x4, x5, x6, x7);
            acc0 = q4_fma(d0, q8_dot4_vals(qlo0, x0, x1, x2, x3) + q8_dot4_vals(qhi0, x4, x5, x6, x7), acc0);
            acc1 = q4_fma(d1, q8_dot4_vals(qlo1, x0, x1, x2, x3) + q8_dot4_vals(qhi1, x4, x5, x6, x7), acc1);
        }
        bi = n4 * 4;
    }
    if (bi < nb) {
        float a0[1] = {acc0}, a1[1] = {acc1};
        const int rem = (nb - bi) * 32;
        q8_0_row_dot_sg16<1>(sg, l16, row0 + (uint64_t) bi * 34u, rem, xa16, [&](int) { return x + bi * 32; }, a0);
        q8_0_row_dot_sg16<1>(sg, l16, row1 + (uint64_t) bi * 34u, rem, xa16, [&](int) { return x + bi * 32; }, a1);
        acc0 = a0[0];
        acc1 = a1[0];
    }
}

inline float iq2_dot8_vals(uint64_t gr, uint32_t sgn,
                           float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7) {
    float s = iq_signed_byte(gr, sgn, 0) * x0;
    s       = q4_fma(iq_signed_byte(gr, sgn, 1), x1, s);
    s       = q4_fma(iq_signed_byte(gr, sgn, 2), x2, s);
    s       = q4_fma(iq_signed_byte(gr, sgn, 3), x3, s);
    s       = q4_fma(iq_signed_byte(gr, sgn, 4), x4, s);
    s       = q4_fma(iq_signed_byte(gr, sgn, 5), x5, s);
    s       = q4_fma(iq_signed_byte(gr, sgn, 6), x6, s);
    s       = q4_fma(iq_signed_byte(gr, sgn, 7), x7, s);
    return s;
}

inline float iq2_dot8_f4(uint64_t gr, uint32_t sgn, const float * xp, bool xa16) {
    float x0, x1, x2, x3, x4, x5, x6, x7;
    ld4_f32(xp, xa16, x0, x1, x2, x3);
    ld4_f32(xp + 4, xa16, x4, x5, x6, x7);
    return iq2_dot8_vals(gr, sgn, x0, x1, x2, x3, x4, x5, x6, x7);
}

template <int TC, class XPtrFn>
inline void iq2_xxs_row_dot_sg16(const sycl::sub_group & sg, int l16, const uint8_t * row, int n_in, bool xa16,
                                 const uint64_t * sm_iq2, const uint32_t * sm_sgn, XPtrFn && x_ptr,
                                 float (&acc)[TC]) {
    const int nb = n_in >> 8;
    const int ib = l16 >> 1;
    const int l0 = (l16 & 1) * 2;
    int       bi = 0;
    if (((uintptr_t) row & 3u) == 0u && nb >= 2) {
        const uint32_t * row32 = reinterpret_cast<const uint32_t *>(row);
        const int        n2    = nb >> 1;
        const int        even  = l16 & ~1;
        const int        odd   = l16 | 1;
        for (int qi = 0; qi < n2; ++qi) {
            const uint32_t * p   = row32 + (uint64_t) qi * 33u;
            const uint32_t   wa  = p[l16];
            const uint32_t   wb  = p[16 + l16];
            const uint32_t   w16 = sycl::select_from_group(sg, wb, 0);
            uint32_t         wan = sycl::shift_group_left(sg, wa, 1);
            if (l16 == 15) wan = w16;
            uint32_t wbn = sycl::shift_group_left(sg, wb, 1);
            if (l16 == 15) wbn = p[32];

            const float    d0   = q4_f16_to_f32((uint16_t) (sycl::select_from_group(sg, wa, 0) & 0xffffu));
            const uint32_t u0   = (wa >> 16) | (wan << 16);
            const uint32_t g4_0 = sycl::select_from_group(sg, u0, even);
            const uint32_t ax_0 = sycl::select_from_group(sg, u0, odd);
            const float    db0  = d0 * (0.5f + (float) (ax_0 >> 28)) * 0.25f;
            const uint64_t gr0a = sm_iq2[(g4_0 >> (8 * l0)) & 0xffu];
            const uint32_t sg0a = sm_sgn[(ax_0 >> (7 * l0)) & 127u];
            const uint64_t gr0b = sm_iq2[(g4_0 >> (8 * (l0 + 1))) & 0xffu];
            const uint32_t sg0b = sm_sgn[(ax_0 >> (7 * (l0 + 1))) & 127u];

            const float    d1   = q4_f16_to_f32((uint16_t) (w16 >> 16));
            const uint32_t g4_1 = sycl::select_from_group(sg, wbn, even);
            const uint32_t ax_1 = sycl::select_from_group(sg, wbn, odd);
            const float    db1  = d1 * (0.5f + (float) (ax_1 >> 28)) * 0.25f;
            const uint64_t gr1a = sm_iq2[(g4_1 >> (8 * l0)) & 0xffu];
            const uint32_t sg1a = sm_sgn[(ax_1 >> (7 * l0)) & 127u];
            const uint64_t gr1b = sm_iq2[(g4_1 >> (8 * (l0 + 1))) & 0xffu];
            const uint32_t sg1b = sm_sgn[(ax_1 >> (7 * (l0 + 1))) & 127u];

            const int xo0 = (qi * 2) * 256 + l16 * 16;
            const int xo1 = xo0 + 256;
            Q4_UNROLL
            for (int t = 0; t < TC; ++t) {
                const float * x0p = x_ptr(t) + xo0;
                const float * x1p = x_ptr(t) + xo1;
                acc[t] = q4_fma(db0, iq2_dot8_f4(gr0a, sg0a, x0p, xa16) + iq2_dot8_f4(gr0b, sg0b, x0p + 8, xa16), acc[t]);
                acc[t] = q4_fma(db1, iq2_dot8_f4(gr1a, sg1a, x1p, xa16) + iq2_dot8_f4(gr1b, sg1b, x1p + 8, xa16), acc[t]);
            }
        }
        bi = n2 * 2;
    }
    for (; bi < nb; ++bi) {
        const uint8_t * b   = row + (uint64_t) bi * 66u;
        const uint32_t  dh  = (l16 == 0) ? q4d_le16(b) : 0u;
        const float     d   = q4_f16_to_f32((uint16_t) sycl::select_from_group(sg, dh, 0));
        const uint8_t * g   = b + 2 + 8 * ib;
        const uint32_t  aux = q4d_le32(g + 4);
        const float     db  = d * (0.5f + (float) (aux >> 28)) * 0.25f;
        const uint64_t  gr0 = sm_iq2[g[l0]];
        const uint32_t  sg0 = sm_sgn[(aux >> (7 * l0)) & 127u];
        const uint64_t  gr1 = sm_iq2[g[l0 + 1]];
        const uint32_t  sg1 = sm_sgn[(aux >> (7 * (l0 + 1))) & 127u];
        const int       xo  = bi * 256 + l16 * 16;
        Q4_UNROLL
        for (int t = 0; t < TC; ++t) {
            const float * xp = x_ptr(t) + xo;
            acc[t]           = q4_fma(db, iq2_dot8_f4(gr0, sg0, xp, xa16) + iq2_dot8_f4(gr1, sg1, xp + 8, xa16), acc[t]);
        }
    }
}

inline void iq2_xxs_2row_dot_sg16(const sycl::sub_group & sg, int l16, const uint8_t * row0, const uint8_t * row1,
                                  int n_in, bool xa16, const uint64_t * sm_iq2, const uint32_t * sm_sgn,
                                  const float * x, float & acc0, float & acc1) {
    const int nb = n_in >> 8;
    const int l0 = (l16 & 1) * 2;
    int       bi = 0;
    if (((uintptr_t) row0 & 3u) == 0u && ((uintptr_t) row1 & 3u) == 0u && nb >= 2) {
        const uint32_t * r0_32 = reinterpret_cast<const uint32_t *>(row0);
        const uint32_t * r1_32 = reinterpret_cast<const uint32_t *>(row1);
        const int        n2    = nb >> 1;
        const int        even  = l16 & ~1;
        const int        odd   = l16 | 1;
        for (int qi = 0; qi < n2; ++qi) {
            const uint32_t * p0   = r0_32 + (uint64_t) qi * 33u;
            const uint32_t * p1   = r1_32 + (uint64_t) qi * 33u;
            const uint32_t   wa0  = p0[l16];
            const uint32_t   wb0  = p0[16 + l16];
            const uint32_t   wa1  = p1[l16];
            const uint32_t   wb1  = p1[16 + l16];
            const uint32_t   w160 = sycl::select_from_group(sg, wb0, 0);
            const uint32_t   w161 = sycl::select_from_group(sg, wb1, 0);
            uint32_t         wan0 = sycl::shift_group_left(sg, wa0, 1);
            uint32_t         wan1 = sycl::shift_group_left(sg, wa1, 1);
            if (l16 == 15) { wan0 = w160; wan1 = w161; }
            uint32_t wbn0 = sycl::shift_group_left(sg, wb0, 1);
            uint32_t wbn1 = sycl::shift_group_left(sg, wb1, 1);
            if (l16 == 15) { wbn0 = p0[32]; wbn1 = p1[32]; }

            const float * x0p = x + (qi * 2) * 256 + l16 * 16;
            float         a0, a1, a2, a3, a4, a5, a6, a7;
            ld4_f32(x0p, xa16, a0, a1, a2, a3);
            ld4_f32(x0p + 4, xa16, a4, a5, a6, a7);
            const float    d0_0   = q4_f16_to_f32((uint16_t) (sycl::select_from_group(sg, wa0, 0) & 0xffffu));
            const uint32_t u0_0   = (wa0 >> 16) | (wan0 << 16);
            const uint32_t g4_0_0 = sycl::select_from_group(sg, u0_0, even);
            const uint32_t ax_0_0 = sycl::select_from_group(sg, u0_0, odd);
            const float    db0_0  = d0_0 * (0.5f + (float) (ax_0_0 >> 28)) * 0.25f;
            float          s0_0   = iq2_dot8_vals(sm_iq2[(g4_0_0 >> (8 * l0)) & 0xffu],
                                                  sm_sgn[(ax_0_0 >> (7 * l0)) & 127u], a0, a1, a2, a3, a4, a5, a6, a7);

            const float    d0_1   = q4_f16_to_f32((uint16_t) (sycl::select_from_group(sg, wa1, 0) & 0xffffu));
            const uint32_t u0_1   = (wa1 >> 16) | (wan1 << 16);
            const uint32_t g4_0_1 = sycl::select_from_group(sg, u0_1, even);
            const uint32_t ax_0_1 = sycl::select_from_group(sg, u0_1, odd);
            const float    db0_1  = d0_1 * (0.5f + (float) (ax_0_1 >> 28)) * 0.25f;
            float          s0_1   = iq2_dot8_vals(sm_iq2[(g4_0_1 >> (8 * l0)) & 0xffu],
                                                  sm_sgn[(ax_0_1 >> (7 * l0)) & 127u], a0, a1, a2, a3, a4, a5, a6, a7);

            ld4_f32(x0p + 8, xa16, a0, a1, a2, a3);
            ld4_f32(x0p + 12, xa16, a4, a5, a6, a7);
            s0_0 = s0_0 + iq2_dot8_vals(sm_iq2[(g4_0_0 >> (8 * (l0 + 1))) & 0xffu],
                                        sm_sgn[(ax_0_0 >> (7 * (l0 + 1))) & 127u], a0, a1, a2, a3, a4, a5, a6, a7);
            s0_1 = s0_1 + iq2_dot8_vals(sm_iq2[(g4_0_1 >> (8 * (l0 + 1))) & 0xffu],
                                        sm_sgn[(ax_0_1 >> (7 * (l0 + 1))) & 127u], a0, a1, a2, a3, a4, a5, a6, a7);
            acc0 = q4_fma(db0_0, s0_0, acc0);
            acc1 = q4_fma(db0_1, s0_1, acc1);

            const float * x1p = x0p + 256;
            ld4_f32(x1p, xa16, a0, a1, a2, a3);
            ld4_f32(x1p + 4, xa16, a4, a5, a6, a7);
            const float    d1_0   = q4_f16_to_f32((uint16_t) (w160 >> 16));
            const uint32_t g4_1_0 = sycl::select_from_group(sg, wbn0, even);
            const uint32_t ax_1_0 = sycl::select_from_group(sg, wbn0, odd);
            const float    db1_0  = d1_0 * (0.5f + (float) (ax_1_0 >> 28)) * 0.25f;
            float          s1_0   = iq2_dot8_vals(sm_iq2[(g4_1_0 >> (8 * l0)) & 0xffu],
                                                  sm_sgn[(ax_1_0 >> (7 * l0)) & 127u], a0, a1, a2, a3, a4, a5, a6, a7);

            const float    d1_1   = q4_f16_to_f32((uint16_t) (w161 >> 16));
            const uint32_t g4_1_1 = sycl::select_from_group(sg, wbn1, even);
            const uint32_t ax_1_1 = sycl::select_from_group(sg, wbn1, odd);
            const float    db1_1  = d1_1 * (0.5f + (float) (ax_1_1 >> 28)) * 0.25f;
            float          s1_1   = iq2_dot8_vals(sm_iq2[(g4_1_1 >> (8 * l0)) & 0xffu],
                                                  sm_sgn[(ax_1_1 >> (7 * l0)) & 127u], a0, a1, a2, a3, a4, a5, a6, a7);

            ld4_f32(x1p + 8, xa16, a0, a1, a2, a3);
            ld4_f32(x1p + 12, xa16, a4, a5, a6, a7);
            s1_0 = s1_0 + iq2_dot8_vals(sm_iq2[(g4_1_0 >> (8 * (l0 + 1))) & 0xffu],
                                        sm_sgn[(ax_1_0 >> (7 * (l0 + 1))) & 127u], a0, a1, a2, a3, a4, a5, a6, a7);
            s1_1 = s1_1 + iq2_dot8_vals(sm_iq2[(g4_1_1 >> (8 * (l0 + 1))) & 0xffu],
                                        sm_sgn[(ax_1_1 >> (7 * (l0 + 1))) & 127u], a0, a1, a2, a3, a4, a5, a6, a7);
            acc0 = q4_fma(db1_0, s1_0, acc0);
            acc1 = q4_fma(db1_1, s1_1, acc1);
        }
        bi = n2 * 2;
    }
    if (bi < nb) {
        float a0[1] = {acc0}, a1[1] = {acc1};
        const int rem = (nb - bi) * 256;
        iq2_xxs_row_dot_sg16<1>(sg, l16, row0 + (uint64_t) bi * 66u, rem, xa16, sm_iq2, sm_sgn,
                                [&](int) { return x + bi * 256; }, a0);
        iq2_xxs_row_dot_sg16<1>(sg, l16, row1 + (uint64_t) bi * 66u, rem, xa16, sm_iq2, sm_sgn,
                                [&](int) { return x + bi * 256; }, a1);
        acc0 = a0[0];
        acc1 = a1[0];
    }
}

}  // namespace q4s_dec

#endif  // Q4_SYCL_SG == 16
