// include/strata/ling32/ling32_sk.hpp - CPU helpers of the Ling-3.2-Air S_K path on top of strata::quant::sk (the S_K codecs of
// src/quant/sk_codecs.cpp, which already decode the S4_K / S5_K / S6_K / S8_K superblocks of a `.strata v1.1` file): the FWHT-128
// and the Q8_1 activation quantiser used in front of the routed experts' W_gu / W_dn, and an fp16 conversion.  The GPU kernels
// (ling32_kernels.cu) are tested against these.
#pragma once

#include "strata/quant/sk_codecs.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::ling32 {

constexpr float kFwht128Norm = 0.08838834764831845f;  // 1 / sqrt(128)

// y = x @ H128 (block-diagonal, n % 128 == 0), H128 the normalised Sylvester Hadamard: an involution.  In place when src == dst.
inline void fwht128_f32(const float* src, float* dst, size_t n) noexcept {
    if (src != dst) std::memcpy(dst, src, n * sizeof(float));
    for (size_t base = 0; base < n; base += 128) {
        float* b = dst + base;
        for (size_t step = 1; step < 128; step <<= 1)
            for (size_t i = 0; i < 128; i += step << 1)
                for (size_t j = 0; j < step; ++j) {
                    const float u = b[i + j], v = b[i + j + step];
                    b[i + j] = u + v;
                    b[i + j + step] = u - v;
                }
        for (size_t i = 0; i < 128; ++i) b[i] *= kFwht128Norm;
    }
}

// FWHT-128 then Q8_1 (64-wide blocks): the activation form of the routed experts' W_gu and W_dn inputs.
inline void fwht128_quantize_q8_1(const float* x, quant::sk::BlockQ8_1_G64* out, size_t n) {
    std::vector<float> t(n);
    fwht128_f32(x, t.data(), n);
    quant::sk::quantize_q8_1_g64(t.data(), out, n);
}

inline float f16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    float v;
    if (e == 0) v = std::ldexp(static_cast<float>(m), -24);
    else if (e == 31) v = m ? std::nanf("") : INFINITY;
    else v = std::ldexp(static_cast<float>(m | 0x400u), static_cast<int>(e) - 25);
    return s ? -v : v;
}

// float -> binary16, round to nearest even (what numpy / torch .astype(float16) do)
inline uint16_t f32_to_f16_bits(float f) noexcept {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (((x >> 23) & 0xFF) == 0xFF) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x200u : 0));
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t h = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return static_cast<uint16_t>(sign | h);
    }
    uint32_t h = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return static_cast<uint16_t>(sign | h);
}

}  // namespace strata::ling32
