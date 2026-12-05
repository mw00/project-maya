// expert_oracle_parts.hpp - the two helper pieces of the CPU expert path's ORACLE mode (expert_oracle_q8_0), a test device that
// reproduces the 8-bit activation quantiser and the Q2_0 row dot of the reference CPU build so the VNNI path can be checked against it.
//
//   quantize_oracle_q8_0   activation floats -> Q8_0 chunks of 32 (stored scale = half(amax / 127), codes by half-even of x * (127 / amax))
//   chunk_dot_oracle       one chunk of 32 two-bit weight codes against 32 int8 activations, as an exact integer
//   row_dot_oracle         a Q2_0 row (64-weight blocks, two chunks each) against a quantised activation, float32 in a fixed order
//
// Written from the packet spec (phaseA-tests/clean/P2-INTERFACES.md, 2.5) and FORMAT-SPEC sections 12 and 19.  Included by expert.cpp inside
// the strata::kernels::cpu namespace scope (it opens that namespace itself).
//
// Float contract: every float operation below is a separate float32 operation, none may be fused (build this TU without -ffp-contract=fast;
// the clang pragma and the GCC attribute below make that explicit where the compiler honours them).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#include "maya/qwen/kernels/cpu/expert.hpp"

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

namespace maya::qwen::kernels::cpu {
namespace {   // internal linkage: expert.cpp is built with AVX-512 flags, so no weak (COMDAT) copy of this code may reach the linker (isa_guard_check)

namespace oracle_detail {

// half (IEEE binary16) -> float, exact
inline float half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    uint32_t u;
    if (e == 0x1Fu) {
        u = sign | 0x7F800000u | (m << 13);
    } else if (e == 0) {
        // subnormal half: m * 2^-24, exact in float32
        const float mag = (float)m * 5.9604644775390625e-08f;
        float f = sign ? -mag : mag;
        std::memcpy(&u, &f, 4);
    } else {
        u = sign | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// float -> half, round to nearest even (overflow gives infinity, subnormal results are kept, NaN stays NaN)
inline uint16_t float_to_half(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t abs_bits = u & 0x7FFFFFFFu;
    if (abs_bits > 0x7F800000u) return (uint16_t)(sign | 0x7E00u | ((abs_bits >> 13) & 0x3FFu));  // NaN
    if (abs_bits >= 0x477FF000u) return (uint16_t)(sign | 0x7C00u);                               // rounds to or beyond 65536: infinity
    if (abs_bits < 0x33000001u) return (uint16_t)sign;                                             // below half of the smallest subnormal
    const int exp = (int)(abs_bits >> 23) - 127;                                                   // unbiased exponent of the float
    uint32_t man = (abs_bits & 0x7FFFFFu) | 0x800000u;                                             // 24-bit significand
    int shift;
    uint32_t base;
    if (exp >= -14) {   // normal half: keep 10 mantissa bits
        shift = 13;
        base = (uint32_t)(exp + 15) << 10;
        man &= 0x7FFFFFu;
    } else {            // subnormal half: the significand moves right until the weight of its last bit is 2^-24
        shift = 13 + (-14 - exp);
        base = 0;
    }
    const uint32_t kept = man >> shift;
    const uint32_t rest = man & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1);
    uint32_t r = base + kept;
    if (rest > halfway || (rest == halfway && (r & 1u))) ++r;   // may carry into the exponent, which is correct
    return (uint16_t)(sign | r);
}

}  // namespace oracle_detail

#if defined(__GNUC__) && !defined(__clang__)
#define MAYA_QWEN_ORACLE_NO_CONTRACT __attribute__((optimize("fp-contract=off")))
#else
#define MAYA_QWEN_ORACLE_NO_CONTRACT
#endif

// n must be a multiple of QKA (32).  Per chunk: amax = max |x|; d = amax / 127 (float32); scale[c] = float(half(d)); id = 127 / amax (0 for
// amax == 0); q = half-even(x * id); sum[c] = sum of q; hx[c] = scale[c] * (float)sum[c].
MAYA_QWEN_ORACLE_NO_CONTRACT inline void quantize_oracle_q8_0(const float* x, int n, ActQ& a) {
    const int nchunks = n / QKA;
    for (int c = 0; c < nchunks; ++c) {
        const float* xc = x + (size_t)c * QKA;
        float amax = 0.0f;
        for (int i = 0; i < QKA; ++i) {
            const float v = std::fabs(xc[i]);
            if (v > amax) amax = v;
        }
        const float d = amax / 127.0f;
        const float id = amax != 0.0f ? 127.0f / amax : 0.0f;
        a.scale[c] = oracle_detail::half_to_float(oracle_detail::float_to_half(d));
        int32_t sum = 0;
        for (int i = 0; i < QKA; ++i) {
            const float p = xc[i] * id;
            const int q = (int)std::nearbyint(p);
            a.q[(size_t)c * QKA + i] = (int8_t)q;
            sum += q;
        }
        a.sum[c] = sum;
        a.hx[c] = a.scale[c] * (float)sum;
    }
    a.nchunks = nchunks;
    a.bp_pairs = 0;
}

// One chunk: `codes` holds 32 two-bit codes (8 bytes, code j in bits 2 (j mod 4) of byte j / 4); a code c stands for c - 1.
// The value is sum_i (code_i - 1) * q_i = sum_i code_i * q_i - sum, with sum = the chunk's sum of q.  Exact integer.
inline int chunk_dot_oracle(const uint8_t* codes, const int8_t* q, int sum) {
    int acc = 0;
    for (int j = 0; j < QKA; ++j) {
        const int code = (codes[j >> 2] >> (2 * (j & 3))) & 3;
        acc += code * (int)q[j];
    }
    return acc - sum;
}

// A Q2_0 row of nblocks 64-weight blocks: codes + 16 b are the 16 code bytes of block b, scales + 2 b its half scale.
// block_b = scale[2b] * (float)dot_2b, then + scale[2b+1] * (float)dot_2b+1 (starting from 0); result += h(b) * block_b in block order.
MAYA_QWEN_ORACLE_NO_CONTRACT inline float row_dot_oracle(const uint8_t* codes, const uint8_t* scales, const ActQ& a, int nblocks) {
    float result = 0.0f;
    for (int b = 0; b < nblocks; ++b) {
        const uint8_t* cb = codes + (size_t)b * 16;
        const int8_t* qb = a.q + (size_t)b * 64;
        const int d0 = chunk_dot_oracle(cb, qb, a.sum[2 * b]);
        const int d1 = chunk_dot_oracle(cb + 8, qb + 32, a.sum[2 * b + 1]);
        float block = 0.0f;
        const float t0 = a.scale[2 * b] * (float)d0;
        block = block + t0;
        const float t1 = a.scale[2 * b + 1] * (float)d1;
        block = block + t1;
        const uint16_t hs = (uint16_t)(scales[2 * b] | (scales[2 * b + 1] << 8));
        const float t2 = oracle_detail::half_to_float(hs) * block;
        result = result + t2;
    }
    return result;
}

}  // namespace
}  // namespace strata::kernels::cpu
