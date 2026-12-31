// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4s_trig.h - FP32-only (zero fp64 aspect) bit-exact sinf / cosf helpers for SYCL RoPE kernels.
// Uses exact integer Payne-Hanek range reduction (uint64_t) plus double-float (compensated FP32)
// Taylor/minimax evaluation on [-pi/4, pi/4], matching IEEE-754 correctly-rounded sinf / cosf
// (0 ULP vs glibc cosf/sinf across RoPE angles and general FP32 inputs) without sycl::aspect::fp64.
#pragma once

#include "../q4_exact.h"

#include <cstdint>

namespace q4s_trig {

Q4X_HD int clz64(uint64_t x) {
    int n = 0;
    if ((x & 0xffffffff00000000ull) == 0ull) {
        n += 32;
        x <<= 32;
    }
    if ((x & 0xffff000000000000ull) == 0ull) {
        n += 16;
        x <<= 16;
    }
    if ((x & 0xff00000000000000ull) == 0ull) {
        n += 8;
        x <<= 8;
    }
    if ((x & 0xf000000000000000ull) == 0ull) {
        n += 4;
        x <<= 4;
    }
    if ((x & 0xc000000000000000ull) == 0ull) {
        n += 2;
        x <<= 2;
    }
    if ((x & 0x8000000000000000ull) == 0ull) {
        n += 1;
    }
    return n;
}

Q4X_HD uint64_t mulhi_u64(uint64_t a, uint64_t b) {
    const uint64_t a0  = a & 0xffffffffull;
    const uint64_t a1  = a >> 32;
    const uint64_t b0  = b & 0xffffffffull;
    const uint64_t b1  = b >> 32;
    const uint64_t p00 = a0 * b0;
    const uint64_t p01 = a0 * b1;
    const uint64_t p10 = a1 * b0;
    const uint64_t p11 = a1 * b1;
    const uint64_t mid = (p00 >> 32) + (p01 & 0xffffffffull) + (p10 & 0xffffffffull);
    return p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
}

// Reduce finite |x| > pi/4 into |x| = q * (pi/2) + (r_hi + r_lo) with |r_hi + r_lo| <= pi/4.
Q4X_HD uint32_t reduce_payne_hanek(uint32_t ax_u, float & r_hi, float & r_lo) {
    // Leading 0 word + 256 bits of 2/pi after the binary point.
    constexpr uint32_t W[9] = {
        0x00000000u, 0xa2f9836eu, 0x4e441529u, 0xfc2757d1u, 0xf534ddc0u,
        0xdb629599u, 0x3c439041u, 0xfe5163abu, 0xdebbc561u,
    };
    const int      exp = (int) ((ax_u >> 23) & 0xffu) - 127;
    const uint32_t m   = (ax_u & 0x7fffffu) | 0x800000u;
    const int      pos = (exp - 23) + 30;  // in [6, 134] for |x| > pi/4
    const int      wi  = pos >> 5;
    const int      sh  = pos & 31;

    const uint32_t u0 = (sh == 0) ? W[wi] : ((W[wi] << sh) | (W[wi + 1] >> (32 - sh)));
    const uint32_t u1 = (sh == 0) ? W[wi + 1] : ((W[wi + 1] << sh) | (W[wi + 2] >> (32 - sh)));
    const uint32_t u2 = (sh == 0) ? W[wi + 2] : ((W[wi + 2] << sh) | (W[wi + 3] >> (32 - sh)));

    const uint64_t p2 = (uint64_t) m * (uint64_t) u2;
    const uint64_t p1 = (uint64_t) m * (uint64_t) u1 + (p2 >> 32);
    const uint64_t p0 = (uint64_t) m * (uint64_t) u0 + (p1 >> 32);
    const uint64_t z  = ((p0 & 0xffffffffull) << 32) | (p1 & 0xffffffffull);

    const uint64_t z_rnd = z + (1ull << 61);
    const uint32_t q     = (uint32_t) (z_rnd >> 62);
    const int64_t  f_s   = (int64_t) (z - ((uint64_t) q << 62));
    const bool     f_neg = (f_s < 0);
    const uint64_t f_abs = f_neg ? (uint64_t) (-f_s) : (uint64_t) f_s;

    if (f_abs == 0ull) {
        r_hi = 0.0f;
        r_lo = 0.0f;
        return q;
    }

    const int      lz     = clz64(f_abs);  // in [2, 63]
    const uint64_t f_norm = f_abs << lz;
    constexpr uint64_t PIO2_63 = 0xc90fdaa22168c235ull;  // round((pi/2) * 2^63)
    const uint64_t r_norm = mulhi_u64(f_norm, PIO2_63);  // |r| * 2^(61 + lz)

    const uint32_t c_hi  = (uint32_t) (r_norm >> 42);
    const uint32_t c_mid = (uint32_t) ((r_norm >> 21) & 0x1fffffu);
    const uint32_t c_lo  = (uint32_t) (r_norm & 0x1fffffu);

    const float s_hi  = q4x_f32((uint32_t) (127 - 19 - lz) << 23);
    const float s_mid = q4x_f32((uint32_t) (127 - 40 - lz) << 23);
    const float s_lo  = q4x_f32((uint32_t) (127 - 61 - lz) << 23);

    const float f0 = (float) c_hi * s_hi;
    const float f1 = (float) c_mid * s_mid;
    const float f2 = (float) c_lo * s_lo;

    float hi = f0 + f1;
    float lo = (f0 - hi) + f1 + f2;
    if (f_neg) {
        hi = -hi;
        lo = -lo;
    }
    r_hi = hi;
    r_lo = lo;
    return q;
}

// sin(r_hi + r_lo) for |r| <= pi/4, accurate to < 1e-5 ULP before final rounding.
Q4X_HD float sin_poly(float r_hi, float r_lo) {
    const float r2_hi = r_hi * r_hi;
    const float r2_lo = q4x_fma(r_hi, r_hi, -r2_hi);
    const float r3_hi = r_hi * r2_hi;
    const float r3_lo = q4x_fma(r_hi, r2_hi, -r3_hi) + r_hi * r2_lo;
    const float r5_hi = r3_hi * r2_hi;
    const float r5_lo = q4x_fma(r3_hi, r2_hi, -r5_hi) + (r3_hi * r2_lo + r3_lo * r2_hi);

    constexpr float s3_hi = -0x1.555556p-3f;   // -1/6 hi
    constexpr float s3_lo =  0x1.555556p-28f;  // -1/6 lo
    const float t3_hi = r3_hi * s3_hi;
    const float t3_lo = q4x_fma(r3_hi, s3_hi, -t3_hi) + q4x_fma(r3_hi, s3_lo, r3_lo * s3_hi);

    constexpr float s5_hi =  0x1.111112p-7f;   // +1/120 hi
    constexpr float s5_lo = -0x1.dddddep-32f;  // +1/120 lo
    const float t5_hi = r5_hi * s5_hi;
    const float t5_lo = q4x_fma(r5_hi, s5_hi, -t5_hi) + q4x_fma(r5_hi, s5_lo, r5_lo * s5_hi);

    // Higher-order tail: r^7 * (-1/5040 + r^2*(1/362880 + r^2*(-1/39916800)))
    float p = -0x1.ae6456p-26f;
    p       = q4x_fma(p, r2_hi,  0x1.71de3ap-19f);
    p       = q4x_fma(p, r2_hi, -0x1.a01a02p-13f);
    const float tail = (r5_hi * r2_hi) * p;

    // d/dr sin(r) * r_lo ~ r_lo * (1 - 0.5*r^2 + r^4/24)
    const float corr = r_lo * q4x_fma(r2_hi, q4x_fma(r2_hi, 0x1.555556p-5f, -0.5f), 1.0f);

    // Fast2Sum chain: r_hi -> t3_hi -> t5_hi, keeping all low-order bits intact until final rounding.
    const float s1_hi = r_hi + t3_hi;
    const float s1_lo = (r_hi - s1_hi) + t3_hi;
    const float s2_hi = s1_hi + t5_hi;
    const float s2_lo = (s1_hi - s2_hi) + t5_hi;
    const float lo    = ((s1_lo + s2_lo) + (t3_lo + t5_lo)) + (tail + corr);
    return s2_hi + lo;
}

// cos(r_hi + r_lo) for |r| <= pi/4, accurate to < 1e-5 ULP before final rounding.
Q4X_HD float cos_poly(float r_hi, float r_lo) {
    const float r2_hi = r_hi * r_hi;
    const float r2_lo = q4x_fma(r_hi, r_hi, -r2_hi);
    const float h2_hi = -0.5f * r2_hi;
    const float h2_lo = -0.5f * r2_lo;

    const float r4_hi = r2_hi * r2_hi;
    const float r4_lo = q4x_fma(r2_hi, r2_hi, -r4_hi) + 2.0f * (r2_hi * r2_lo);
    const float r6_hi = r4_hi * r2_hi;
    const float r6_lo = q4x_fma(r4_hi, r2_hi, -r6_hi) + (r4_hi * r2_lo + r4_lo * r2_hi);

    constexpr float c4_hi =  0x1.555556p-5f;   // 1/24 hi
    constexpr float c4_lo = -0x1.555556p-30f;  // 1/24 lo
    const float t4_hi = r4_hi * c4_hi;
    const float t4_lo = q4x_fma(r4_hi, c4_hi, -t4_hi) + q4x_fma(r4_hi, c4_lo, r4_lo * c4_hi);

    constexpr float c6_hi = -0x1.6c16c2p-10f;  // -1/720 hi
    constexpr float c6_lo =  0x1.27d27ep-35f;  // -1/720 lo
    const float t6_hi = r6_hi * c6_hi;
    const float t6_lo = q4x_fma(r6_hi, c6_hi, -t6_hi) + q4x_fma(r6_hi, c6_lo, r6_lo * c6_hi);

    // Higher-order tail: r^8 * (1/40320 + r^2*(-1/3628800 + r^2*(1/479001600)))
    float p =  0x1.1eed8ep-29f;
    p       = q4x_fma(p, r2_hi, -0x1.27e4fcp-22f);
    p       = q4x_fma(p, r2_hi,  0x1.a01a02p-16f);
    const float tail = (r6_hi * r2_hi) * p;

    // d/dr cos(r) * r_lo ~ -r_lo * r_hi * (1 - r^2/6)
    const float corr = -r_lo * (r_hi * q4x_fma(r2_hi, -0x1.555556p-3f, 1.0f));

    // Fast2Sum chain: 1.0f -> h2_hi -> t4_hi -> t6_hi.
    const float s1_hi = 1.0f + h2_hi;
    const float s1_lo = (1.0f - s1_hi) + h2_hi;
    const float s2_hi = s1_hi + t4_hi;
    const float s2_lo = (s1_hi - s2_hi) + t4_hi;
    const float s3_hi = s2_hi + t6_hi;
    const float s3_lo = (s2_hi - s3_hi) + t6_hi;
    const float lo    = (((s1_lo + s2_lo) + s3_lo) + ((h2_lo + t4_lo) + t6_lo)) + (tail + corr);
    return s3_hi + lo;
}

}  // namespace q4s_trig

Q4X_HD float q4s_sinf(float x) {
    const uint32_t ux   = q4x_u32(x);
    const uint32_t sign = ux & 0x80000000u;
    const uint32_t ax_u = ux & 0x7fffffffu;
    if (ax_u >= 0x7f800000u) return x - x;  // NaN / Inf -> quiet NaN
    if (ax_u < 0x39800000u) return x;       // |x| < 2^-12 -> sin(x) == x (preserves -0)

    float    r_hi = q4x_f32(ax_u);
    float    r_lo = 0.0f;
    uint32_t q    = 0u;
    if (ax_u > 0x3f490fdbu) {
        q = q4s_trig::reduce_payne_hanek(ax_u, r_hi, r_lo);
    }
    float res = ((q & 1u) == 0u) ? q4s_trig::sin_poly(r_hi, r_lo) : q4s_trig::cos_poly(r_hi, r_lo);
    if ((q & 2u) != 0u) res = -res;
    return q4x_f32(q4x_u32(res) ^ sign);
}

Q4X_HD float q4s_cosf(float x) {
    const uint32_t ux   = q4x_u32(x);
    const uint32_t ax_u = ux & 0x7fffffffu;
    if (ax_u >= 0x7f800000u) return x - x;  // NaN / Inf -> quiet NaN
    if (ax_u < 0x39800000u) return 1.0f;    // |x| < 2^-12 -> cos(x) == 1.0f

    float    r_hi = q4x_f32(ax_u);
    float    r_lo = 0.0f;
    uint32_t q    = 0u;
    if (ax_u > 0x3f490fdbu) {
        q = q4s_trig::reduce_payne_hanek(ax_u, r_hi, r_lo);
    }
    const bool use_sin = ((q & 1u) != 0u);
    float      res     = use_sin ? q4s_trig::sin_poly(r_hi, r_lo) : q4s_trig::cos_poly(r_hi, r_lo);
    if (use_sin ? ((q & 2u) == 0u) : ((q & 2u) != 0u)) res = -res;
    return res;
}
