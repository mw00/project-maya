// src/ds4/ds4_numerics.cuh - the BF16 and FP8 (E4M3) conversions of maya-ds4's kernels, on CUDA through its
// intrinsics (cuda_bf16.h / cuda_fp8.h) and on HIP in plain arithmetic that gives the same bits: BF16 round to
// nearest even; E4M3 (OCP "fn": no infinities, max 448) decoded exactly, rounded to nearest even and saturated.
#pragma once

#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <cstdint>
#if !defined(MAYA_USE_HIP)
#endif

namespace maya::ds4 {

/// F32 -> BF16 bits, round to nearest even (a NaN stays a NaN).
__dpct_inline__ uint16_t bf16_rn(float f) {
    // the bits, not __nv_bfloat16_raw(): under -std=c++20 (CUDA 12.1's cuda_bf16.hpp) that conversion turns
    // numeric (1.0f -> 0x0001) and every BF16 value this header writes becomes garbage (the DS4 vision tower
    // came out all zeros); the arithmetic below gives the same bits in C++17 and C++20.
    const uint32_t u = sycl::bit_cast<unsigned int>(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40u);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

/// An E4M3 code's value (exact in F32).
__dpct_inline__ float e4m3_value(uint8_t q) {
    const uint32_t e = (q >> 3) & 15u, m = q & 7u;
    float v;
    if (e == 15u && m == 7u) v = sycl::bit_cast<float>(0x7fc00000u);                         // NaN
    else if (e == 0u) v = (float) m * 0.001953125f;                                      // m 2^-9
    else v = sycl::bit_cast<float>(((e + 120u) << 23) | (m << 20));                           // (1 + m / 8) 2^(e - 7)
    return (q & 0x80u) ? -v : v;
}

/// v rounded to the nearest E4M3 value (ties to even), saturated at +-448.
__dpct_inline__ float e4m3_round(float v) {
    const float a = sycl::fabs(v);
    if (!(a == a)) return v;
    float r;
    if (a >= 448.0f) r = 448.0f;
    else {
        const int e = (int) ((sycl::bit_cast<uint32_t>(a) >> 23) & 0xffu) - 127;   // a's binade (a > 0)
        const float step = e < -6 ? 0.001953125f : sycl::bit_cast<float>((uint32_t) (e - 3 + 127) << 23);
        r = a == 0.0f ? 0.0f : sycl::rint(a / step) * step;                      // (a power of two: exact)
        r = sycl::fmin(r, 448.0f);
    }
    return v < 0.0f ? -r : r;
}

}  // namespace maya::ds4
