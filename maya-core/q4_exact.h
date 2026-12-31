// Project Maya - Maya-Core
//
// q4_exact.h - the exact functions of the canonical GPU path (docs/maya-core/GPU_DESIGN.md, section 5.4): exp, log1p
// and the activations built on them, written with IEEE basic operations only (+, -, *, /, fma, compares and integer
// bit operations; no library call, no table, no double), so that they give the same bits on the host (the CPU lane,
// q4_canon.h, the tests), under the CPU emulation, under CUDA, HIP (wave32 and wave64) and SYCL. The GPU kernels use
// these on their canonical paths (rule R9); the host and every device must then agree bit for bit.
//
// Conditions for those bits (the build flags of the engine; checked on each GPU by the probe of q4_gpu.h): correctly
// rounded + - * / sqrt and fma (nvcc without --use_fast_math, clang HIP's default, DPC++ with -fno-fast-math and
// -foffload-fp32-prec-div -foffload-fp32-prec-sqrt), FP32 subnormals kept (no flush to zero), round to nearest, and
// no contraction of a*b + c (nvcc --fmad=false, clang and icpx -ffp-contract=off, MSVC /fp:precise). The code is
// also written so that no rounded product feeds an addition: every product that does is an explicit fma or exact.
//
//   q4x_expf      below 1 ulp on every input (tests/maya-core/test_exact.cpp checks all 2^32)
//   q4x_log1pf    below 1 ulp on every input
//   q4x_roundf    C roundf (half away from zero), bit for bit
//   q4x_sigmoid, q4x_silu, q4x_softplus: the reference's formulas (q4_ref.cpp op_*) on q4x_expf / q4x_log1pf; a
//                 few ulps (the composition rounds two or three times: test_exact prints the measured worst case)
//
// Header-only; C++17; no dependency beyond <cmath> and <cstdint> (and <sycl/sycl.hpp> in a SYCL compilation).

#pragma once

#if defined(__METAL_VERSION__)
#    include <metal_stdlib>
#else
#    include <cmath>
#    include <cstdint>
#    include <cstring>
#endif

#if defined(SYCL_LANGUAGE_VERSION)
#    include <sycl/sycl.hpp>
#endif

// Q4X_HD: callable from host and device code. __host__ __device__ under nvcc and clang HIP; a plain inline function
// on the host, in SYCL (which compiles the same function for the device) and in the CPU emulation.
#if defined(__CUDACC__) || defined(__HIP__)
#    define Q4X_HD __host__ __device__ inline
#else
#    define Q4X_HD inline
#endif

// ----------------------------------------------------------------------------------------------------------------
// building blocks

// the bits of a float, and the float of some bits
Q4X_HD uint32_t q4x_u32(float f) {
#if defined(__METAL_VERSION__)
    return as_type<uint32_t>(f);
#elif defined(__CUDA_ARCH__)
    return __float_as_uint(f);
#elif (defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 11)) && !defined(__CUDACC__)
    return __builtin_bit_cast(uint32_t, f);
#else
    uint32_t u;
    std::memcpy(&u, &f, sizeof u);
    return u;
#endif
}

Q4X_HD float q4x_f32(uint32_t u) {
#if defined(__METAL_VERSION__)
    return as_type<float>(u);
#elif defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#elif (defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 11)) && !defined(__CUDACC__)
    return __builtin_bit_cast(float, u);
#else
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
#endif
}

// a*b + c with one rounding (IEEE fusedMultiplyAdd), on every compiler and device
Q4X_HD float q4x_fma(float a, float b, float c) {
#if defined(__METAL_VERSION__)
    return metal::fma(a, b, c);
#elif defined(__SYCL_DEVICE_ONLY__)
    return sycl::fma(a, b, c);
#elif defined(__CUDA_ARCH__)
    return __fmaf_rn(a, b, c);
#elif defined(__HIP_DEVICE_COMPILE__)
    return __builtin_fmaf(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

// ----------------------------------------------------------------------------------------------------------------
// exp

// e^x, below 1 ulp (measured worst case: test_exact). x > 0x1.62e42ep+6 (88.7228317, the largest float whose exp is
// finite) gives +inf, x < -0x1.9fe368p+6 (-103.972076, the smallest whose exp rounds above zero) gives +0, a NaN
// stays a NaN.
//   n = rint(x*log2(e)): one fma with 1.5*2^23 added, then the shift subtracted (exact);
//   x - n*ln2 with ln2 = H + M + L: x - n*H is exact (H has 15 significant bits, |n| <= 150, Sterbenz), n*M is exact
//   (M has 15 bits), their difference r is rounded and its error kept exactly (TwoSum); n*L is tiny;
//   e^r = 1 + r + r^2*c(r), c of degree 4 (a minimax fit of (e^r - 1 - r)/r^2 on |r| <= 0.347), so the polynomial is
//   of degree 6 in r, in Horner form with fma; 1 + r is split exactly (Fast2Sum) and every small term is added to
//   its low part before the one final rounding;
//   the exponent is added in the integer bits; a subnormal result is scaled in two steps (2^(n+64) exactly, then
//   2^-64, which rounds once).
Q4X_HD float q4x_expf(float x) {
    if (x != x) {
        return x + x;  // NaN (made quiet)
    }
    if (x > 0x1.62e42ep+6f) {
        return q4x_f32(0x7f800000u);
    }
    if (x < -0x1.9fe368p+6f) {
        return 0.0f;
    }
    const float shift = 0x1.8p+23f;                         // 1.5 * 2^23
    const float t     = q4x_fma(x, 0x1.715476p+0f, shift);  // x*log2(e) + shift, rounded to an integer + shift
    const float fn    = t - shift;                          // n, exact (|n| <= 150)
    const float r_hi  = q4x_fma(-fn, 0x1.62e4p-1f, x);      // x - n*H: exact
    const float q     = fn * 0x1.7f7cp-20f;                 // n*M: exact
    const float r     = r_hi - q;                           // the reduced argument, rounded ...
    const float bv    = r - r_hi;
    const float r_err = (r_hi - (r - bv)) + (-q - bv);      // ... and its rounding error (TwoSum: r + r_err == r_hi - q)
    float       c     = 0x1.6a236ep-10f;                    // c(r) ~ (e^r - 1 - r) / r^2
    c                 = q4x_fma(c, r, 0x1.123a5ap-7f);
    c                 = q4x_fma(c, r, 0x1.5558f4p-5f);
    c                 = q4x_fma(c, r, 0x1.55549p-3f);
    c                 = q4x_fma(c, r, 0x1.fffffcp-2f);
    const float r2    = r * r;
    const float s_hi  = 1.0f + r;                              // 1 + r ...
    const float s_lo  = (1.0f - s_hi) + r;                     // ... exactly s_hi + s_lo (Fast2Sum, |r| < 1)
    const float lo0   = q4x_fma(fn, -0x1.1cf79ap-36f, r_err);  // r_err - n*L
    const float lo    = q4x_fma(r2, c, lo0) + s_lo;            // r^2*c(r) + the small terms
    const float y     = s_hi + lo;                             // e^r, one rounding, in [0.70, 1.42]
    const int   n     = (int) fn;
    if (n < -125) {  // a subnormal result (or the edge of one): 2^(n+64) exactly, then the rounding by 2^-64
        return q4x_f32(q4x_u32(y) + ((uint32_t) (n + 64) << 23)) * 0x1p-64f;
    }
    return q4x_f32(q4x_u32(y) + ((uint32_t) n << 23));  // exact: the result is normal (n <= 128 and y < 1 at n = 128)
}

// ----------------------------------------------------------------------------------------------------------------
// log1p

// log(1 + x), below 1 ulp (measured worst case: test_exact). x = -1 gives -inf, x < -1 a NaN, +inf gives +inf, a
// NaN stays a NaN.
//   1 + x = 2^k * (1 + f) with 1 + f in [sqrt(2)/2, sqrt(2)): f = x itself in that range (k = 0, nothing rounded);
//   otherwise u = 1 + x is rounded, its error c kept exactly (TwoSum), k and 1 + f taken from the bits of u (f exact,
//   Sterbenz), and log(1 + x) = log(u) + c/u to first order;
//   log(1 + f) = f - (f^2/2 - s*(f^2/2 + R(s^2))), s = f / (2 + f), R(z) = z*P(z) with P of degree 3 (a minimax fit
//   of 2*atanh(s)/s - 2 over z = s^2 <= 0.0295): the main term f is exact and only the small correction rounds;
//   the rounding error of f^2/2 is kept exactly (fma); k*ln2 = k*H (exact, 15-bit H) + k*L: k*H + f - T is summed
//   with two TwoSums and every small term is added to the low part before the one final rounding.
Q4X_HD float q4x_log1pf(float x) {
    if (x != x) {
        return x + x;  // NaN (made quiet)
    }
    if (x <= -1.0f) {
        return x == -1.0f ? q4x_f32(0xff800000u) : q4x_f32(0x7fc00000u);
    }
    if (x == q4x_f32(0x7f800000u) || x == 0.0f) {
        return x;  // +inf; +0 and -0 keep their sign
    }
    float f  = x;     // 1 + f is the mantissa part of 1 + x
    float kf = 0.0f;  // the exponent k, as a float
    float cu = 0.0f;  // c / u, the first-order correction for the rounding of 1 + x
    if (!(x > -0x1.2bec32p-2f && x < 0x1.a8279ap-2f)) {  // outside (sqrt(2)/2 - 1, sqrt(2) - 1)
        const float u  = 1.0f + x;
        const float bv = u - 1.0f;
        const float c  = (1.0f - (u - bv)) + (x - bv);  // TwoSum: u + c == 1 + x
        uint32_t    iu = q4x_u32(u) + (0x3f800000u - 0x3f3504f3u);
        kf             = (float) ((int) (iu >> 23) - 127);
        iu             = (iu & 0x007fffffu) + 0x3f3504f3u;  // 1 + f in [0x3f3504f3, 2 * 0x3f3504f3): ~[0.7071, 1.4142)
        f              = q4x_f32(iu) - 1.0f;                // exact (Sterbenz)
        cu             = c / u;
    }
    const float s     = f / (2.0f + f);
    const float z     = s * s;
    float       p     = 0x1.e2fa1cp-3f;  // P(z) ~ (2*atanh(s) - 2*s) / (s*z)
    p                 = q4x_fma(p, z, 0x1.2438cp-2f);
    p                 = q4x_fma(p, z, 0x1.999a7ap-2f);
    p                 = q4x_fma(p, z, 0x1.555554p-1f);
    const float R     = p * z;
    const float hf    = 0.5f * f;                              // exact
    const float hfsq  = hf * f;                                // f^2/2, rounded ...
    const float h_err = q4x_fma(hf, f, -hfsq);                 // ... and its error, exactly
    const float T     = q4x_fma(-s, q4x_fma(hf, f, R), hfsq);  // log(1 + f) = f - T - h_err
    const float hi    = kf * 0x1.62e4p-1f;                     // k*H: exact
    const float s1    = hi + f;                                // k*H + f ...
    const float bv1   = s1 - hi;
    const float e1    = (hi - (s1 - bv1)) + (f - bv1);         // ... exactly s1 + e1 (TwoSum)
    const float s2    = s1 - T;                                // - T ...
    const float bv2   = s2 - s1;
    const float e2    = (s1 - (s2 - bv2)) + (-T - bv2);        // ... exactly s2 + e2 (TwoSum)
    const float lo    = ((q4x_fma(kf, 0x1.7f7d1cp-20f, cu) - h_err) + e1) + e2;  // k*L + c/u - h_err + e1 + e2
    return s2 + lo;
}

// ----------------------------------------------------------------------------------------------------------------
// the activations, as the reference writes them (q4_ref.cpp: op_sigmoid, op_silu, op_softplus), on the exact exp/log1p

Q4X_HD float q4x_sigmoid(float x) {
    return 1.0f / (1.0f + q4x_expf(-x));
}

Q4X_HD float q4x_silu(float x) {
    return x / (1.0f + q4x_expf(-x));
}

Q4X_HD float q4x_softplus(float x) {
    return x > 20.0f ? x : q4x_log1pf(q4x_expf(x));
}

// ----------------------------------------------------------------------------------------------------------------
// roundf

// C roundf (halfway cases away from zero), bit for bit, the sign of zero included: t = trunc(x); |x - t| >= 0.5 ?
// t +- 1 : t. |x| >= 2^23, infinities and NaNs are returned as they are (they are integers, or not numbers).
Q4X_HD float q4x_roundf(float x) {
    const uint32_t u = q4x_u32(x);
    if ((u & 0x7fffffffu) >= 0x4b000000u) {
        return x;
    }
    const float t = (float) (int) x;  // trunc: exact for |x| < 2^23
    const float d = x - t;            // exact (t = 0, or t and x within a factor of two)
    float       r = t;
    if (d >= 0.5f) {
        r = t + 1.0f;
    } else if (d <= -0.5f) {
        r = t - 1.0f;
    }
    return q4x_f32(q4x_u32(r) | (u & 0x80000000u));  // roundf(-0.3) is -0
}
