// src/ik2/ik2_exact.h - maya-ik2's "exact lane" arithmetic for a routed expert: the same bits on the CPU and on the
// GPU, so an answer does not depend on where an expert ran (the offload path's lane-parity mode, IK2_LANE).
//
//   * a weight decoded to an exact F32 (NVFP4: a code times its sub-block's E4M3 scale; Q8_0: q times the block's
//     FP16 d; IQ2_XXS / IQ2_XS / IQ1_S / IQ1_M (Inkling 2 Small): a small integer q - a grid value with its sign, or
//     IQ1's 8 (g + delta) - times the sub-block's exact scale - every product exact in F32);
//   * a row's dot product as fused multiply-adds in one fixed order: the row in sub-blocks of 16 values, sub-block s
//     summed into chain s % 4 lane by lane (16 lanes, value j of a sub-block in lane j), the four chains added as
//     (c0 + c1) + (c2 + c3), then the 16 lanes as a tree (j + j+8, j + j+4, j + j+2, j + j+1);
//   * the softcapped SwiGLU from IEEE operations only (our exp and tanh: no expf / tanhf, whose last bits differ
//     between CUDA and a C library), its h rounded to FP16 as the GPU stores it;
//   * every operation rounded once: the device's __fmaf_rn / __fmul_rn / __fadd_rn / __fdiv_rn (never contracted),
//     the host's plain operators in a file built without contraction (-ffp-contract=off; MSVC /fp:precise).
// Both sides include this header; tests/ik2_off_test.cu holds the two (and the CPU's SIMD forms) to the same bits.
#pragma once

#include <cstdint>
#include <cstring>
#if !defined(__CUDA_ARCH__)
#include <cmath>
#endif

#include "ik2_iq_tables.h"   // (ggml's IQ grids: the device's copy read with __ldg, the host's plainly)

#if defined(__CUDACC__) || defined(__HIPCC__)
#define IK2X_HD __host__ __device__ __forceinline__
#else
#define IK2X_HD inline
#endif
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)   // (the device's round-to-nearest intrinsics)
#define IK2X_DEVICE 1
#else
#define IK2X_DEVICE 0
#endif

namespace ik2::x {

constexpr int kNVFP4 = 40, kQ8_0 = 8, kIQ2_XXS = 16, kIQ2_XS = 17, kIQ1_S = 19, kIQ1_M = 29;   // (ik2_kernels.cuh's ids)
/// an IQ type of the exact lane (256 values a block)
IK2X_HD bool iq_type(int ty) { return ty == kIQ2_XXS || ty == kIQ2_XS || ty == kIQ1_S || ty == kIQ1_M; }
/// a type the exact lane has
IK2X_HD bool lane_type(int ty) { return ty == kNVFP4 || ty == kQ8_0 || iq_type(ty); }

IK2X_HD float add(float a, float b) {
#if IK2X_DEVICE
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}
IK2X_HD float sub(float a, float b) {
#if IK2X_DEVICE
    return __fsub_rn(a, b);
#else
    return a - b;
#endif
}
IK2X_HD float mul(float a, float b) {
#if IK2X_DEVICE
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}
IK2X_HD float div(float a, float b) {
#if IK2X_DEVICE
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}
IK2X_HD float fma(float a, float b, float c) {
#if IK2X_DEVICE
    return __fmaf_rn(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}
IK2X_HD float rint(float a) {   // (to nearest, ties to even: the default rounding mode on the host)
#if IK2X_DEVICE
    return rintf(a);
#else
    return std::nearbyint(a);
#endif
}
IK2X_HD uint32_t f2u(float f) {
#if IK2X_DEVICE
    return __float_as_uint(f);
#else
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
#endif
}
IK2X_HD float u2f(uint32_t u) {
#if IK2X_DEVICE
    return __uint_as_float(u);
#else
    float f;
    std::memcpy(&f, &u, 4);
    return f;
#endif
}

/// FP16 bits of f, to nearest even (overflow: infinity)
IK2X_HD uint16_t f2h(float f) {
    const uint32_t x = f2u(f), sign = (x >> 16) & 0x8000u, ax = x & 0x7fffffffu;
    if (ax >= 0x7f800000u) return (uint16_t) (sign | (ax > 0x7f800000u ? 0x7e00u : 0x7c00u));
    if (ax >= 0x477ff000u) return (uint16_t) (sign | 0x7c00u);   // (65520 and up: infinity)
    if (ax < 0x38800000u) {                                      // (under 2^-14: a subnormal half, or zero)
        if (ax < 0x33000000u) return (uint16_t) sign;
        const uint32_t e = ax >> 23, m = (ax & 0x7fffffu) | 0x800000u;
        const uint32_t sh = 126u - e, half = 1u << (sh - 1), rem = m & ((1u << sh) - 1u);
        uint32_t q = m >> sh;
        if (rem > half || (rem == half && (q & 1u))) ++q;
        return (uint16_t) (sign | q);
    }
    uint32_t h = (ax - 0x38000000u) >> 13;
    const uint32_t rem = ax & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) (sign | h);
}
IK2X_HD float h2f(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    if (e == 0) return u2f(sign | f2u(mul((float) m, 5.9604644775390625e-8f)));   // (m 2^-24, exact)
    if (e == 31) return u2f(sign | 0x7f800000u | (m << 13));
    return u2f(sign | ((e + 112u) << 23) | (m << 13));
}
IK2X_HD float round_f16(float f) { return h2f(f2h(f)); }

/// e^x for x in [-87, 88] (clamped), within ~2 ulp: x = n ln 2 + r, a degree-7 polynomial in r, times 2^n
IK2X_HD float exp(float x) {
    x = x < -87.0f ? -87.0f : (x > 88.0f ? 88.0f : x);
    const float n = rint(mul(x, 1.44269502162933349609375f));
    float r = fma(-n, 0.693145751953125f, x);
    r = fma(-n, 1.428606765330187045e-06f, r);
    float p = 1.98412698412698412526e-4f;
    p = fma(p, r, 1.38888888888888894189e-3f);
    p = fma(p, r, 8.33333333333333321769e-3f);
    p = fma(p, r, 4.16666666666666643537e-2f);
    p = fma(p, r, 1.66666666666666657415e-1f);
    p = fma(p, r, 0.5f);
    p = fma(p, r, 1.0f);
    p = fma(p, r, 1.0f);
    return mul(p, u2f((uint32_t) ((int) n + 127) << 23));
}
/// tanh(y): an odd polynomial under 1/16, else 1 - 2 / (e^{2|y|} + 1) with y's sign
IK2X_HD float tanh(float y) {
    const float a = u2f(f2u(y) & 0x7fffffffu);
    if (a < 0.0625f) {
        const float y2 = mul(y, y);
        float p = -5.3968253968253968e-2f;
        p = fma(p, y2, 1.3333333333333333e-1f);
        p = fma(p, y2, -3.3333333333333333e-1f);
        return fma(mul(p, y2), y, y);
    }
    const float t = sub(1.0f, div(2.0f, add(exp(mul(2.0f, a)), 1.0f)));
    return u2f(f2u(t) | (f2u(y) & 0x80000000u));
}
IK2X_HD float sigmoid(float g) { return div(1.0f, add(1.0f, exp(-g))); }
/// h = gcap tanh(g / gcap) sigmoid(g) ucap tanh(u / ucap), left to right, rounded to FP16
IK2X_HD float swiglu(float g, float u, float gcap, float ucap) {
    const float a = mul(gcap, tanh(div(g, gcap)));
    const float b = mul(mul(a, sigmoid(g)), ucap);
    return round_f16(mul(b, tanh(div(u, ucap))));
}

/// an E4M3 scale byte as ggml's NVFP4 reads it (half its value; 0x7F: 0)
IK2X_HD float ue4m3(uint8_t v) {
    const uint32_t e = (v >> 3) & 0xFu, m = v & 7u;
    const float f = e == 0u ? mul((float) m, 0x1.0p-10f) : u2f(((e + 119u) << 23) | (m << 20));
    return v == 0x7Fu ? 0.0f : f;
}
// ---- the IQ types (ggml's blocks of 256 values: IQ2_XXS 66 bytes, IQ2_XS 74, IQ1_S 50, IQ1_M 56)
IK2X_HD uint32_t rd16(const uint8_t* p) { return (uint32_t) p[0] | ((uint32_t) p[1] << 8); }
IK2X_HD uint32_t rd32(const uint8_t* p) { return rd16(p) | (rd16(p + 2) << 16); }
/// grid entry i: 8 int8 values, value j in byte j (IQ2_XXS / IQ2_XS: 8, 25 or 43; IQ1: -1, 0 or 1)
IK2X_HD uint64_t iq2xxs_g(uint32_t i) {
#if IK2X_DEVICE
    return __ldg(ik2_iq::dev::iq2xxs_grid + i);
#else
    return ik2_iq::host::iq2xxs_grid[i];
#endif
}
IK2X_HD uint64_t iq2xs_g(uint32_t i) {
#if IK2X_DEVICE
    return __ldg(ik2_iq::dev::iq2xs_grid + i);
#else
    return ik2_iq::host::iq2xs_grid[i];
#endif
}
IK2X_HD uint64_t iq1_g(uint32_t i) {
#if IK2X_DEVICE   // (the device's iq1s_grid_gpu: nibbles g + 1, values 0..3 low in its 4 bytes, 4..7 high)
    const uint32_t w = __ldg(ik2_iq::dev::iq1s_grid_gpu + i);
    const uint64_t n = (uint64_t) (w & 0x0F0F0F0Fu) | ((uint64_t) ((w >> 4) & 0x0F0F0F0Fu) << 32);
    return ((n | 0x8080808080808080ull) - 0x0101010101010101ull) ^ 0x8080808080808080ull;   // (each byte minus 1)
#else
    return ik2_iq::host::iq1s_grid[i];
#endif
}
/// ggml's ksigns_iq2xs[s7]: the 7 sign bits and an 8th that makes the count of set bits even
IK2X_HD uint32_t iq_signs8(uint32_t s7) {
#if IK2X_DEVICE
    return s7 | ((uint32_t) (__popc(s7) & 1) << 7);
#else
    return ik2_iq::host::ksigns_iq2xs[s7];
#endif
}
/// Sub-block s (16 values) of an IQ row as its parts: the grid entries g[0] (values 0-7) and g[1] (8-15); neg: bit j
/// set - value j negated (IQ2); dsg[e]: IQ1's delta sign of entry e (+1 / -1; IQ2: 0); d: the sub-block's exact
/// scale.  Value j = q d with q = +-g (IQ2) or 8 g + dsg (IQ1, its 1/8 in d) - a product exact in F32 (d: an FP16
/// times at most 31 / 2, a 2^-k; q at most 6 bits).  The CPU's SIMD rows build their weights from these parts.
IK2X_HD void iq_parts(int ty, const uint8_t* row, int s, uint64_t* g, uint32_t& neg, int* dsg, float& d) {
    const int ib = (s & 15) >> 1, h = s & 1;   // (the 32-value group, its half)
    if (ty == kIQ2_XXS) {
        const uint8_t* b = row + (size_t) (s >> 4) * 66;
        const uint8_t* q = b + 2 + 8 * ib;
        const uint32_t aux = rd32(q + 4);
        d = mul(mul(h2f((uint16_t) rd16(b)), add(0.5f, (float) (aux >> 28))), 0.25f);
        g[0] = iq2xxs_g(q[2 * h]), g[1] = iq2xxs_g(q[2 * h + 1]);
        neg = iq_signs8((aux >> (14 * h)) & 127u) | (iq_signs8((aux >> (14 * h + 7)) & 127u) << 8);
        dsg[0] = dsg[1] = 0;
    } else if (ty == kIQ2_XS) {
        const uint8_t* b = row + (size_t) (s >> 4) * 74;
        const uint8_t* q = b + 2 + 8 * ib;
        const uint32_t sc = b[66 + ib], q0 = rd16(q + 4 * h), q1 = rd16(q + 4 * h + 2);
        d = mul(mul(h2f((uint16_t) rd16(b)), add(0.5f, (float) (h ? sc >> 4 : sc & 15u))), 0.25f);
        g[0] = iq2xs_g(q0 & 511u), g[1] = iq2xs_g(q1 & 511u);
        neg = iq_signs8(q0 >> 9) | (iq_signs8(q1 >> 9) << 8);
        dsg[0] = dsg[1] = 0;
    } else if (ty == kIQ1_S) {
        const uint8_t* b = row + (size_t) (s >> 4) * 50;
        const uint8_t* q = b + 2 + 4 * ib;
        const uint32_t qh = rd16(b + 34 + 2 * ib);
        d = mul(mul(h2f((uint16_t) rd16(b)), (float) (2 * ((qh >> 12) & 7u) + 1)), 0.125f);
        g[0] = iq1_g(q[2 * h] | (((qh >> (6 * h)) & 7u) << 8));
        g[1] = iq1_g(q[2 * h + 1] | (((qh >> (6 * h + 3)) & 7u) << 8));
        dsg[0] = dsg[1] = (qh & 0x8000u) ? -1 : 1;
        neg = 0;
    } else {   // IQ1_M
        const uint8_t* b = row + (size_t) (s >> 4) * 56;
        const uint8_t *q = b + 4 * ib, *sc = b + 48;
        const uint32_t qh = b[32 + 2 * ib + h];   // (entries 2h, 2h + 1: its low and high nibble)
        const float df = h2f((uint16_t) ((uint32_t) (sc[1] >> 4) | (uint32_t) (sc[3] & 0xF0u) |
                                         ((uint32_t) (sc[5] & 0xF0u) << 4) | ((uint32_t) (sc[7] & 0xF0u) << 8)));
        const uint32_t k = (rd16(sc + 2 * (ib >> 1)) >> (6 * (ib & 1) + 3 * h)) & 7u;
        d = mul(mul(df, (float) (2 * k + 1)), 0.125f);
        g[0] = iq1_g(q[2 * h] | ((qh << 8) & 0x700u));
        g[1] = iq1_g(q[2 * h + 1] | ((qh << 4) & 0x700u));
        dsg[0] = (qh & 0x08u) ? -1 : 1, dsg[1] = (qh & 0x80u) ? -1 : 1;
        neg = 0;
    }
}
/// the 16 exact weights of sub-block s of an IQ row
IK2X_HD void iq_sub_weights(int ty, const uint8_t* row, int s, float* w) {
    uint64_t g[2];
    uint32_t neg;
    int dsg[2];
    float d;
    iq_parts(ty, row, s, g, neg, dsg, d);
#if defined(__CUDACC__) || defined(__HIPCC__)
#pragma unroll
#endif
    for (int j = 0; j < 16; ++j) {
        const int v = (int) (int8_t) (uint8_t) (g[j >> 3] >> (8 * (j & 7)));
        const int q = dsg[j >> 3] ? 8 * v + dsg[j >> 3] : ((neg >> j) & 1u) ? -v : v;
        w[j] = mul((float) q, d);
    }
}

/// the 16 weights of sub-block s of a row (exact F32): NVFP4 (36-byte blocks of 64), Q8_0 (34-byte blocks of 32) or
/// an IQ type
IK2X_HD void sub_weights(int ty, const uint8_t* row, int s, float* w) {
    if (iq_type(ty)) {
        iq_sub_weights(ty, row, s, w);
    } else if (ty == kNVFP4) {
        const int8_t kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        const uint8_t* b = row + (size_t) (s >> 2) * 36;
        const int c = s & 3;
        const float d = ue4m3(b[c]);
        const uint8_t* q = b + 4 + c * 8;
        for (int j = 0; j < 8; ++j) {
            w[j] = mul((float) kv[q[j] & 0xF], d);
            w[j + 8] = mul((float) kv[q[j] >> 4], d);
        }
    } else {
        const uint8_t* b = row + (size_t) (s >> 1) * 34;
        const float d = h2f((uint16_t) (b[0] | (b[1] << 8)));
        const int8_t* q = (const int8_t*) (b + 2 + (s & 1) * 16);
        for (int j = 0; j < 16; ++j) w[j] = mul((float) q[j], d);
    }
}
/// bytes of a row of K values
IK2X_HD size_t row_bytes(int ty, int K) {
    return ty == kNVFP4     ? (size_t) K / 64 * 36
           : ty == kQ8_0    ? (size_t) K / 32 * 34
           : ty == kIQ2_XXS ? (size_t) K / 256 * 66
           : ty == kIQ2_XS  ? (size_t) K / 256 * 74
           : ty == kIQ1_S   ? (size_t) K / 256 * 50
                            : (size_t) K / 256 * 56;
}
/// values a block (a row's K: a multiple of it)
IK2X_HD int block_values(int ty) { return ty == kNVFP4 ? 64 : ty == kQ8_0 ? 32 : 256; }
/// 16 lanes to one sum: j + j+8, j + j+4, j + j+2, j + j+1 (l is overwritten)
IK2X_HD float tree16(float* l) {
    for (int j = 0; j < 8; ++j) l[j] = add(l[j], l[j + 8]);
    for (int j = 0; j < 4; ++j) l[j] = add(l[j], l[j + 4]);
    for (int j = 0; j < 2; ++j) l[j] = add(l[j], l[j + 2]);
    return add(l[0], l[1]);
}
/// the row's dot product with x [K] in the fixed order (the reference every form matches)
IK2X_HD float row_dot(int ty, const uint8_t* row, int K, const float* x) {
    float acc[4][16];
    for (int c = 0; c < 4; ++c)
        for (int j = 0; j < 16; ++j) acc[c][j] = 0.0f;
    for (int s = 0; s < K / 16; ++s) {
        float w[16];
        sub_weights(ty, row, s, w);
        for (int j = 0; j < 16; ++j) acc[s & 3][j] = fma(x[16 * s + j], w[j], acc[s & 3][j]);
    }
    float l[16];
    for (int j = 0; j < 16; ++j) l[j] = add(add(acc[0][j], acc[1][j]), add(acc[2][j], acc[3][j]));
    return tree16(l);
}

}  // namespace ik2::x
