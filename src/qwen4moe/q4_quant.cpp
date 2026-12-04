// Project Maya - qwen4moe
//
// Weight formats on the CPU: see q4_quant.h.
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - ggml/src/ggml-quants.c (dequantize_row_* and the
// reference quantizers quantize_row_*_ref) and ggml/src/ggml-impl.h (FP16, BF16, FP8 E4M3, UE4M3 and E8M0).
//
// third_party/ggml/ggml-common.h (MIT, the ggml authors) is included unchanged, for the block structs (their sizes
// and field offsets) and the IQ lattice / value tables; all the code below is written for this engine.
//
// Bit-exactness: every output value is made with the same IEEE-754 single-precision operations, in the same order,
// as the reference code, so the results are identical bit for bit as long as a*b+c is not fused into a single
// rounding. (In the decoders every product is exact - an FP16 scale times small integers - so fusing could not change
// them; the encoders' roundings and the sums of dot_row_f32 would change.) Contraction is switched off below for clang
// and MSVC, and cmake/qwen4moe.cmake builds q4_core with -ffp-contract=off for GCC.
// tests/qwen4moe/test_quant.cpp checks every format against outputs of ggml itself.
// Multi-byte fields are read byte by byte (little-endian, as GGUF stores them), so blocks may sit at any address.

#include "q4_quant.h"

#include "q4_gguf.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "../../third_party/ggml/ggml-common.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace q4 {

namespace {

// ---------------------------------------------------------------------------------------------------------------
// small helpers

inline uint32_t bits_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float float_of(uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t le16(const uint8_t * p) { return (uint16_t) (p[0] | (p[1] << 8)); }

inline uint32_t le32(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

inline void put16(uint8_t * p, uint16_t v) {
    p[0] = (uint8_t) (v & 0xFF);
    p[1] = (uint8_t) (v >> 8);
}

inline void put32(uint8_t * p, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        p[i] = (uint8_t) (v >> (8 * i));
    }
}

inline float f16_at(const uint8_t * p) { return fp16_to_fp32(le16(p)); }

// byte j of a lattice entry (the tables hold little-endian packed bytes)
inline uint8_t lane8(uint64_t v, int j) { return (uint8_t) (v >> (8 * j)); }

// C converts float to an integer type by truncation; for a value that does not fit the result is undefined, and
// x86 (where the reference files are made) yields INT32_MIN. This does the same, so no input is undefined here.
inline int32_t trunc_i32(float v) {
    if (!(v > -2147483904.0f && v < 2147483648.0f)) {
        return INT32_MIN;
    }
    return (int32_t) v;
}

// float -> int8_t / uint8_t as the reference writes it: the low byte of the truncated value
inline int low_i8(float v) { return (int) (int8_t) (uint8_t) ((uint32_t) trunc_i32(v) & 0xFFu); }
inline int low_u8(float v) { return (int) ((uint32_t) trunc_i32(v) & 0xFFu); }

// roundf / lroundf: half away from zero
inline int32_t round_i32(float v) { return trunc_i32(std::round(v)); }

// the reference's MAX(a, b) macro: (a) > (b) ? (a) : (b)
inline float ref_max(float a, float b) { return a > b ? a : b; }

// ---------------------------------------------------------------------------------------------------------------
// 8-bit float codes: FP8 E4M3 values and the scale bytes of the 4-bit float formats

// The magnitude of a 7-bit E4M3 code (exponent bias 7, 3 mantissa bits): (8 + m) * 2^(e - 10) for an exponent
// field e > 0, m * 2^-9 for e = 0. Exact in FP32. The NaN code is the caller's business.
float e4m3_magnitude(unsigned code) {
    const int e = (int) ((code >> 3) & 15u);
    const int m = (int) (code & 7u);
    return std::ldexp((float) (e > 0 ? 8 + m : m), (e > 0 ? e : 1) - 10);
}

using table256 = std::array<float, 256>;

template <typename F> table256 make_table256(F value_of) {
    table256 t{};
    for (unsigned c = 0; c < 256; ++c) {
        t[c] = value_of(c);
    }
    return t;
}

// E8M0 scale bytes (MXFP4), halved because the 4-bit codes hold doubled E2M1 values: 2^(c - 128). Codes 0 and 1
// give the subnormal floats 2^-128 and 2^-127 (mantissa bit 21 or 22), the others exponent field c - 1. Built from
// the bits, so the table does not depend on a flush-to-zero mode.
const float * e8m0_half_table() {
    static const table256 t =
        make_table256([](unsigned c) { return float_of(c >= 2 ? (c - 1u) << 23 : 1u << (21 + c)); });
    return t.data();
}

// UE4M3 scale bytes as NVFP4 stores them, halved likewise. As in the reference, the top bit is ignored and 0x7f
// (the E4M3 NaN) reads as zero, while 0xff reads as 240.
const float * ue4m3_half_table() {
    static const table256 t =
        make_table256([](unsigned c) { return c == 0x7Fu ? 0.0f : 0.5f * e4m3_magnitude(c & 0x7Fu); });
    return t.data();
}

const float * e4m3_table() {
    static const table256 t = make_table256([](unsigned c) { return e4m3_to_fp32((uint8_t) c); });
    return t.data();
}

// The reference's UE4M3 encoder for the NVFP4 sub-block scales, which is not round-to-nearest-even: zero, negative
// and NaN give 0; below 2^-6 the value is counted in units of 2^-9 rounded half up (computed as x * 512 + 0.5 in
// FP32 and truncated), at most 7; from 256 up (infinity too) every value gives 0x7e (448); in between the 3 mantissa
// bits are rounded up when the first dropped bit is set, and a carry into exponent field 15 gives 0x7e as well.
uint8_t fp32_to_ue4m3(float x) {
    if (!(x > 0.0f)) {
        return 0;
    }
    if (x < 0.015625f) {
        return (uint8_t) std::min((int) (x * 512.0f + 0.5f), 7);
    }
    if (x >= 256.0f) {
        return 0x7E;
    }
    const uint32_t b = bits_of(x);
    const uint32_t q = ((b - (120u << 23)) >> 20) + ((b >> 19) & 1u);  // exponent rebiased 127 -> 7, 3 mantissa bits
    return q >= 0x78u ? (uint8_t) 0x7E : (uint8_t) q;
}

// ---------------------------------------------------------------------------------------------------------------
// block decoders: one block of the format from b into y

using block_decoder = void (*)(const uint8_t * b, float * y);
using block_encoder = void (*)(const float * x, uint8_t * b);

// q4_0: [d f16][16 bytes: element j in the low nibble, element j+16 in the high nibble], value (q - 8) * d
void dec_q4_0(const uint8_t * b, float * y) {
    const float d = f16_at(b);
    for (int j = 0; j < 16; ++j) {
        const uint8_t v = b[2 + j];
        y[j]      = (float) ((int) (v & 0x0F) - 8) * d;
        y[j + 16] = (float) ((int) (v >> 4) - 8) * d;
    }
}

// q4_1: [d f16][m f16][16 nibble bytes], value q * d + m
void dec_q4_1(const uint8_t * b, float * y) {
    const float d = f16_at(b);
    const float m = f16_at(b + 2);
    for (int j = 0; j < 16; ++j) {
        const uint8_t v = b[4 + j];
        y[j]      = (float) (v & 0x0F) * d + m;
        y[j + 16] = (float) (v >> 4) * d + m;
    }
}

// q5_0: [d f16][32 high bits][16 nibble bytes], value (q - 16) * d
void dec_q5_0(const uint8_t * b, float * y) {
    const float    d  = f16_at(b);
    const uint32_t hi = le32(b + 2);
    for (int j = 0; j < 16; ++j) {
        const uint8_t v  = b[6 + j];
        const int     q0 = (int) (v & 0x0F) | (int) (((hi >> j) & 1u) << 4);
        const int     q1 = (int) (v >> 4) | (int) (((hi >> (j + 16)) & 1u) << 4);
        y[j]      = (float) (q0 - 16) * d;
        y[j + 16] = (float) (q1 - 16) * d;
    }
}

// q5_1: [d f16][m f16][32 high bits][16 nibble bytes], value q * d + m
void dec_q5_1(const uint8_t * b, float * y) {
    const float    d  = f16_at(b);
    const float    m  = f16_at(b + 2);
    const uint32_t hi = le32(b + 4);
    for (int j = 0; j < 16; ++j) {
        const uint8_t v  = b[8 + j];
        const int     q0 = (int) (v & 0x0F) | (int) (((hi >> j) & 1u) << 4);
        const int     q1 = (int) (v >> 4) | (int) (((hi >> (j + 16)) & 1u) << 4);
        y[j]      = (float) q0 * d + m;
        y[j + 16] = (float) q1 * d + m;
    }
}

// q8_0: [d f16][32 x int8], value q * d
void dec_q8_0(const uint8_t * b, float * y) {
    const float d = f16_at(b);
    for (int j = 0; j < 32; ++j) {
        y[j] = (float) (int8_t) b[2 + j] * d;
    }
}

// q1_0: [d f16][128 sign bits], value +d or -d
void dec_q1_0(const uint8_t * b, float * y) {
    const float d  = f16_at(b);
    const float nd = -d;
    for (int j = 0; j < 128; ++j) {
        y[j] = ((b[2 + (j >> 3)] >> (j & 7)) & 1) ? d : nd;
    }
}

// q2_0: [d f16][64 x 2 bits, four per byte from the low bits up], value (q - 1) * d
void dec_q2_0(const uint8_t * b, float * y) {
    const float d = f16_at(b);
    for (int j = 0; j < 64; ++j) {
        const int q = (b[2 + (j >> 2)] >> (2 * (j & 3))) & 3;
        y[j] = (float) (q - 1) * d;
    }
}

// mxfp4: [E8M0 scale][16 nibble bytes of E2M1 codes]
void dec_mxfp4(const uint8_t * b, float * y) {
    const float d = e8m0_half_table()[b[0]];
    for (int j = 0; j < 16; ++j) {
        const uint8_t v = b[1 + j];
        y[j]      = (float) kvalues_mxfp4[v & 0x0F] * d;
        y[j + 16] = (float) kvalues_mxfp4[v >> 4] * d;
    }
}

// nvfp4: [4 UE4M3 scales][4 x 8 nibble bytes]: four sub-blocks of 16 values
void dec_nvfp4(const uint8_t * b, float * y) {
    const float * tab = ue4m3_half_table();
    for (int s = 0; s < 4; ++s) {
        const float     d  = tab[b[s]];
        const uint8_t * qs = b + 4 + 8 * s;
        float *         ys = y + 16 * s;
        for (int j = 0; j < 8; ++j) {
            ys[j]     = (float) kvalues_mxfp4[qs[j] & 0x0F] * d;
            ys[j + 8] = (float) kvalues_mxfp4[qs[j] >> 4] * d;
        }
    }
}

// q2_K: [16 scale bytes (low nibble scale, high nibble min)][64 bytes of 2-bit codes][d f16][dmin f16]
// Each half of 128 values uses 32 code bytes; the bit pair k of byte l gives value 32k + l of that half.
void dec_q2_K(const uint8_t * b, float * y) {
    const uint8_t * sc   = b;
    const float     d    = f16_at(b + 80);
    const float     dmin = f16_at(b + 82);
    for (int h = 0; h < 2; ++h) {
        const uint8_t * qs = b + 16 + 32 * h;
        for (int k = 0; k < 4; ++k) {
            for (int g = 0; g < 2; ++g) {
                const uint8_t s  = sc[8 * h + 2 * k + g];
                const float   dl = d * (float) (s & 0xF);
                const float   ml = dmin * (float) (s >> 4);
                const uint8_t * q = qs + 16 * g;
                float *         o = y + 128 * h + 32 * k + 16 * g;
                for (int l = 0; l < 16; ++l) {
                    o[l] = dl * (float) ((q[l] >> (2 * k)) & 3) - ml;
                }
            }
        }
    }
}

// q3_K: [32 bytes high bits][64 bytes 2-bit codes][12 bytes: sixteen 6-bit scales][d f16]
void dec_q3_K(const uint8_t * b, float * y) {
    const uint8_t * hm = b;
    const uint8_t * s  = b + 96;
    const float     d  = f16_at(b + 108);
    // scale i: 4 low bits from byte (i & 7) (low nibble for i < 8, high nibble after),
    // 2 high bits from byte 8 + (i & 3)
    int scale[16];
    for (int i = 0; i < 16; ++i) {
        const int lo = (i < 8) ? (s[i] & 0xF) : (s[i - 8] >> 4);
        const int up = (s[8 + (i & 3)] >> (2 * (i >> 2))) & 3;
        scale[i]     = (lo | (up << 4)) - 32;
    }
    for (int h = 0; h < 2; ++h) {
        const uint8_t * qs = b + 32 + 32 * h;
        for (int k = 0; k < 4; ++k) {
            const uint8_t bit = (uint8_t) (1u << (4 * h + k));
            for (int g = 0; g < 2; ++g) {
                const float dl = d * (float) scale[8 * h + 2 * k + g];
                float *     o  = y + 128 * h + 32 * k + 16 * g;
                for (int l = 0; l < 16; ++l) {
                    const int i = 16 * g + l;
                    const int q = ((qs[i] >> (2 * k)) & 3) - ((hm[i] & bit) ? 0 : 4);
                    o[l] = dl * (float) q;
                }
            }
        }
    }
}

// the 6-bit (scale, min) pair j of the 12 packed bytes used by q4_K and q5_K
inline void k4_scale_min(const uint8_t * s, int j, int & sc, int & mn) {
    if (j < 4) {
        sc = s[j] & 63;
        mn = s[j + 4] & 63;
    } else {
        sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4);
        mn = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}

// q4_K: [d f16][dmin f16][12 scale bytes][128 bytes: each 64 values = 32 bytes, low nibbles first]
void dec_q4_K(const uint8_t * b, float * y) {
    const float d    = f16_at(b);
    const float dmin = f16_at(b + 2);
    for (int c = 0; c < 4; ++c) {
        int sc0, mn0, sc1, mn1;
        k4_scale_min(b + 4, 2 * c, sc0, mn0);
        k4_scale_min(b + 4, 2 * c + 1, sc1, mn1);
        const float d0 = d * (float) sc0, m0 = dmin * (float) mn0;
        const float d1 = d * (float) sc1, m1 = dmin * (float) mn1;
        const uint8_t * q = b + 16 + 32 * c;
        float *         o = y + 64 * c;
        for (int l = 0; l < 32; ++l) {
            o[l] = d0 * (float) (q[l] & 0xF) - m0;
        }
        for (int l = 0; l < 32; ++l) {
            o[32 + l] = d1 * (float) (q[l] >> 4) - m1;
        }
    }
}

// q5_K: [d f16][dmin f16][12 scale bytes][32 bytes high bits][128 nibble bytes]
void dec_q5_K(const uint8_t * b, float * y) {
    const float     d    = f16_at(b);
    const float     dmin = f16_at(b + 2);
    const uint8_t * qh   = b + 16;
    for (int c = 0; c < 4; ++c) {
        int sc0, mn0, sc1, mn1;
        k4_scale_min(b + 4, 2 * c, sc0, mn0);
        k4_scale_min(b + 4, 2 * c + 1, sc1, mn1);
        const float d0 = d * (float) sc0, m0 = dmin * (float) mn0;
        const float d1 = d * (float) sc1, m1 = dmin * (float) mn1;
        const uint8_t * q = b + 48 + 32 * c;
        float *         o = y + 64 * c;
        for (int l = 0; l < 32; ++l) {
            const int v = (q[l] & 0xF) + (((qh[l] >> (2 * c)) & 1) ? 16 : 0);
            o[l] = d0 * (float) v - m0;
        }
        for (int l = 0; l < 32; ++l) {
            const int v = (q[l] >> 4) + (((qh[l] >> (2 * c + 1)) & 1) ? 16 : 0);
            o[32 + l] = d1 * (float) v - m1;
        }
    }
}

// q6_K: [128 bytes low nibbles][64 bytes 2-bit highs][16 x int8 scales][d f16]; value (d * scale) * (q - 32)
void dec_q6_K(const uint8_t * b, float * y) {
    const float d = f16_at(b + 208);
    float ds[16];
    for (int i = 0; i < 16; ++i) {
        ds[i] = d * (float) (int8_t) b[192 + i];
    }
    for (int h = 0; h < 2; ++h) {
        const uint8_t * ql = b + 64 * h;
        const uint8_t * qh = b + 128 + 32 * h;
        const float *   dh = ds + 8 * h;
        float *         o  = y + 128 * h;
        for (int l = 0; l < 32; ++l) {
            const int is = l >> 4;
            const int q0 = ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q1 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q2 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q3 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            o[l]      = dh[is] * (float) q0;
            o[l + 32] = dh[is + 2] * (float) q1;
            o[l + 64] = dh[is + 4] * (float) q2;
            o[l + 96] = dh[is + 6] * (float) q3;
        }
    }
}

// tq1_0: [48 bytes of five base-3 digits][4 bytes of four digits][d f16]. A byte is a fixed-point fraction of
// 3^5; digit n is the integer part of (byte * 3^n mod 256) * 3 / 256.
inline int ternary_digit(uint8_t byte, int n) {
    static const uint8_t pow3[5] = {1, 3, 9, 27, 81};
    const uint8_t q = (uint8_t) (byte * pow3[n]);
    return (int) (((unsigned) q * 3u) >> 8) - 1;
}

void dec_tq1_0(const uint8_t * b, float * y) {
    const float d = f16_at(b + 52);
    for (int n = 0; n < 5; ++n) {
        for (int m = 0; m < 32; ++m) {
            *y++ = (float) ternary_digit(b[m], n) * d;
        }
    }
    for (int n = 0; n < 5; ++n) {
        for (int m = 0; m < 16; ++m) {
            *y++ = (float) ternary_digit(b[32 + m], n) * d;
        }
    }
    for (int n = 0; n < 4; ++n) {
        for (int j = 0; j < 4; ++j) {
            *y++ = (float) ternary_digit(b[48 + j], n) * d;
        }
    }
}

// tq2_0: [64 bytes of four 2-bit codes][d f16]; value (q - 1) * d
void dec_tq2_0(const uint8_t * b, float * y) {
    const float d = f16_at(b + 64);
    for (int c = 0; c < 2; ++c) {
        for (int l = 0; l < 4; ++l) {
            for (int m = 0; m < 32; ++m) {
                const int q = (b[32 * c + m] >> (2 * l)) & 3;
                y[128 * c + 32 * l + m] = (float) (q - 1) * d;
            }
        }
    }
}

// sign of lattice value j under the 8-bit sign mask
inline float sign_of(uint8_t mask, int j) { return ((mask >> j) & 1) ? -1.0f : 1.0f; }

// iq2_xxs: [d f16] then per 32 values 8 bytes: four grid indices, then 32 bits = four 7-bit sign codes + 4-bit scale
void dec_iq2_xxs(const uint8_t * b, float * y) {
    const float d = f16_at(b);
    for (int ib = 0; ib < 8; ++ib) {
        const uint8_t * g   = b + 2 + 8 * ib;
        const uint32_t  aux = le32(g + 4);
        const float     db  = d * (0.5f + (float) (aux >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint64_t grid  = iq2xxs_grid[g[l]];
            const uint8_t  signs = ksigns_iq2xs[(aux >> (7 * l)) & 127];
            float *        o     = y + 32 * ib + 8 * l;
            for (int j = 0; j < 8; ++j) {
                o[j] = db * (float) lane8(grid, j) * sign_of(signs, j);
            }
        }
    }
}

// iq2_xs: [d f16][32 x u16: 9-bit grid index + 7-bit sign code][8 scale bytes, two 4-bit scales each]
void dec_iq2_xs(const uint8_t * b, float * y) {
    const float d = f16_at(b);
    for (int ib = 0; ib < 8; ++ib) {
        const uint8_t s     = b[66 + ib];
        const float   db[2] = {d * (0.5f + (float) (s & 0xF)) * 0.25f, d * (0.5f + (float) (s >> 4)) * 0.25f};
        for (int l = 0; l < 4; ++l) {
            const uint16_t v     = le16(b + 2 + 2 * (4 * ib + l));
            const uint64_t grid  = iq2xs_grid[v & 511];
            const uint8_t  signs = ksigns_iq2xs[v >> 9];
            float *        o     = y + 32 * ib + 8 * l;
            for (int j = 0; j < 8; ++j) {
                o[j] = db[l >> 1] * (float) lane8(grid, j) * sign_of(signs, j);
            }
        }
    }
}

// iq2_s: [d f16][32 grid index bytes][32 sign bytes][8 bytes: 2 high index bits x 4][8 scale bytes]
void dec_iq2_s(const uint8_t * b, float * y) {
    const float     d  = f16_at(b);
    const uint8_t * qs = b + 2;
    const uint8_t * sg = b + 34;
    const uint8_t * qh = b + 66;
    const uint8_t * sc = b + 74;
    for (int ib = 0; ib < 8; ++ib) {
        const float db[2] = {d * (0.5f + (float) (sc[ib] & 0xF)) * 0.25f, d * (0.5f + (float) (sc[ib] >> 4)) * 0.25f};
        for (int l = 0; l < 4; ++l) {
            const int      idx  = qs[4 * ib + l] | ((qh[ib] << (8 - 2 * l)) & 0x300);
            const uint64_t grid = iq2s_grid[idx];
            const uint8_t  sgn  = sg[4 * ib + l];
            float *        o    = y + 32 * ib + 8 * l;
            for (int j = 0; j < 8; ++j) {
                o[j] = db[l >> 1] * (float) lane8(grid, j) * sign_of(sgn, j);
            }
        }
    }
}

// iq3_xxs: [d f16][64 grid index bytes][8 x u32: four 7-bit sign codes + 4-bit scale]; each index gives 4 values
void dec_iq3_xxs(const uint8_t * b, float * y) {
    const float     d  = f16_at(b);
    const uint8_t * qs = b + 2;
    for (int ib = 0; ib < 8; ++ib) {
        const uint32_t aux = le32(b + 66 + 4 * ib);
        const float    db  = d * (0.5f + (float) (aux >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t  signs = ksigns_iq2xs[(aux >> (7 * l)) & 127];
            const uint32_t g0    = iq3xxs_grid[qs[8 * ib + 2 * l]];
            const uint32_t g1    = iq3xxs_grid[qs[8 * ib + 2 * l + 1]];
            float *        o     = y + 32 * ib + 8 * l;
            for (int j = 0; j < 4; ++j) {
                o[j]     = db * (float) lane8(g0, j) * sign_of(signs, j);
                o[j + 4] = db * (float) lane8(g1, j) * sign_of(signs, j + 4);
            }
        }
    }
}

// iq3_s: [d f16][64 index bytes][8 bytes: high index bits][32 sign bytes][4 scale bytes, two 4-bit scales each]
void dec_iq3_s(const uint8_t * b, float * y) {
    const float     d  = f16_at(b);
    const uint8_t * qs = b + 2;
    const uint8_t * qh = b + 66;
    const uint8_t * sg = b + 74;
    const uint8_t * sc = b + 106;
    for (int p = 0; p < 4; ++p) {
        const float db[2] = {d * (float) (1 + 2 * (sc[p] & 0xF)), d * (float) (1 + 2 * (sc[p] >> 4))};
        for (int t = 0; t < 2; ++t) {
            const uint8_t * q  = qs + 16 * p + 8 * t;
            const int       hb = qh[2 * p + t];
            const uint8_t * s  = sg + 8 * p + 4 * t;
            for (int l = 0; l < 4; ++l) {
                const uint32_t g0 = iq3s_grid[q[2 * l] | ((hb << (8 - 2 * l)) & 256)];
                const uint32_t g1 = iq3s_grid[q[2 * l + 1] | ((hb << (7 - 2 * l)) & 256)];
                float *        o  = y + 64 * p + 32 * t + 8 * l;
                for (int j = 0; j < 4; ++j) {
                    o[j]     = db[t] * (float) lane8(g0, j) * sign_of(s[l], j);
                    o[j + 4] = db[t] * (float) lane8(g1, j) * sign_of(s[l], j + 4);
                }
            }
        }
    }
}

// iq1_s: [d f16][32 index bytes][8 x u16: 4 x 3 high index bits, 3-bit scale, delta sign]
void dec_iq1_s(const uint8_t * b, float * y) {
    const float     d  = f16_at(b);
    const uint8_t * qs = b + 2;
    for (int ib = 0; ib < 8; ++ib) {
        const uint16_t h     = le16(b + 34 + 2 * ib);
        const float    dl    = d * (float) (2 * ((h >> 12) & 7) + 1);
        const float    delta = (h & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA;
        for (int l = 0; l < 4; ++l) {
            const uint64_t grid = iq1s_grid[qs[4 * ib + l] | (((h >> (3 * l)) & 7) << 8)];
            float *        o    = y + 32 * ib + 8 * l;
            for (int j = 0; j < 8; ++j) {
                o[j] = dl * ((float) (int8_t) lane8(grid, j) + delta);
            }
        }
    }
}

// iq1_m: [32 index bytes][16 bytes: per 8 values 3 high index bits + delta sign][8 scale bytes: 3-bit sub-scales,
// with the f16 super-scale spread over the top nibbles of the four u16]
void dec_iq1_m(const uint8_t * b, float * y) {
    const uint8_t * qs = b;
    const uint8_t * qh = b + 32;
    uint16_t sc[4];
    for (int i = 0; i < 4; ++i) {
        sc[i] = le16(b + 48 + 2 * i);
    }
    const uint16_t dbits =
        (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000));
    const float    d     = fp16_to_fp32(dbits);
    for (int ib = 0; ib < 8; ++ib) {
        const int   sh    = 6 * (ib & 1);
        const int   s     = sc[ib >> 1];
        const float dl[2] = {d * (float) (2 * ((s >> sh) & 7) + 1), d * (float) (2 * ((s >> (sh + 3)) & 7) + 1)};
        const int   h0 = qh[2 * ib], h1 = qh[2 * ib + 1];
        const int   idx[4]   = {qs[4 * ib + 0] | ((h0 << 8) & 0x700), qs[4 * ib + 1] | ((h0 << 4) & 0x700),
                                qs[4 * ib + 2] | ((h1 << 8) & 0x700), qs[4 * ib + 3] | ((h1 << 4) & 0x700)};
        const float delta[4] = {(h0 & 0x08) ? -IQ1M_DELTA : IQ1M_DELTA, (h0 & 0x80) ? -IQ1M_DELTA : IQ1M_DELTA,
                                (h1 & 0x08) ? -IQ1M_DELTA : IQ1M_DELTA, (h1 & 0x80) ? -IQ1M_DELTA : IQ1M_DELTA};
        for (int l = 0; l < 4; ++l) {
            const uint64_t grid = iq1s_grid[idx[l]];
            float *        o    = y + 32 * ib + 8 * l;
            for (int j = 0; j < 8; ++j) {
                o[j] = dl[l >> 1] * ((float) (int8_t) lane8(grid, j) + delta[l]);
            }
        }
    }
}

// iq4_nl: [d f16][16 nibble bytes indexing the non-linear table]
void dec_iq4_nl(const uint8_t * b, float * y) {
    const float d = f16_at(b);
    for (int j = 0; j < 16; ++j) {
        const uint8_t v = b[2 + j];
        y[j]      = d * (float) kvalues_iq4nl[v & 0xF];
        y[j + 16] = d * (float) kvalues_iq4nl[v >> 4];
    }
}

// iq4_xs: [d f16][u16: 2 high scale bits x 8][4 bytes: 4 low scale bits x 8][128 nibble bytes]
void dec_iq4_xs(const uint8_t * b, float * y) {
    const float    d   = f16_at(b);
    const uint16_t shi = le16(b + 2);
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((shi >> (2 * ib)) & 3) << 4);
        const float dl = d * (float) (ls - 32);
        const uint8_t * q = b + 8 + 16 * ib;
        float *         o = y + 32 * ib;
        for (int j = 0; j < 16; ++j) {
            o[j]      = dl * (float) kvalues_iq4nl[q[j] & 0xF];
            o[j + 16] = dl * (float) kvalues_iq4nl[q[j] >> 4];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// block encoders (the reference quantizers, quantize_row_*_ref)

void enc_q8_0(const float * x, uint8_t * b) {
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        amax = ref_max(amax, std::fabs(x[j]));
    }
    const float d  = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    put16(b, fp32_to_fp16(d));
    for (int j = 0; j < 32; ++j) {
        b[2 + j] = (uint8_t) low_u8(std::round(x[j] * id));
    }
}

// the value of largest magnitude (the first one on ties), for the symmetric formats
inline float signed_absmax(const float * x, int n) {
    float amax = 0.0f, vmax = 0.0f;
    for (int j = 0; j < n; ++j) {
        const float a = std::fabs(x[j]);
        if (amax < a) {
            amax = a;
            vmax = x[j];
        }
    }
    return vmax;
}

void enc_q4_0(const float * x, uint8_t * b) {
    const float d  = signed_absmax(x, 32) / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    put16(b, fp32_to_fp16(d));
    for (int j = 0; j < 16; ++j) {
        const float v0 = x[j] * id;
        const float v1 = x[j + 16] * id;
        const int   q0 = std::min(15, low_i8(v0 + 8.5f));
        const int   q1 = std::min(15, low_i8(v1 + 8.5f));
        b[2 + j] = (uint8_t) ((q0 & 0xFF) | ((q1 & 0xFF) << 4));
    }
}

inline void min_max(const float * x, int n, float & lo, float & hi) {
    lo = FLT_MAX;
    hi = -FLT_MAX;
    for (int j = 0; j < n; ++j) {
        if (x[j] < lo) lo = x[j];
        if (x[j] > hi) hi = x[j];
    }
}

void enc_q4_1(const float * x, uint8_t * b) {
    float lo, hi;
    min_max(x, 32, lo, hi);
    const float d  = (hi - lo) / 15.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    put16(b, fp32_to_fp16(d));
    put16(b + 2, fp32_to_fp16(lo));
    for (int j = 0; j < 16; ++j) {
        const float v0 = (x[j] - lo) * id;
        const float v1 = (x[j + 16] - lo) * id;
        const int   q0 = std::min(15, low_i8(v0 + 0.5f));
        const int   q1 = std::min(15, low_i8(v1 + 0.5f));
        b[4 + j] = (uint8_t) ((q0 & 0xFF) | ((q1 & 0xFF) << 4));
    }
}

void enc_q5_0(const float * x, uint8_t * b) {
    const float d  = signed_absmax(x, 32) / -16.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    put16(b, fp32_to_fp16(d));
    uint32_t hi = 0;
    for (int j = 0; j < 16; ++j) {
        const float   v0 = x[j] * id;
        const float   v1 = x[j + 16] * id;
        const uint8_t q0 = (uint8_t) std::min(31, low_i8(v0 + 16.5f));
        const uint8_t q1 = (uint8_t) std::min(31, low_i8(v1 + 16.5f));
        b[6 + j] = (uint8_t) ((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        hi |= (uint32_t) ((q0 >> 4) & 1) << j;
        hi |= (uint32_t) ((q1 >> 4) & 1) << (j + 16);
    }
    put32(b + 2, hi);
}

void enc_q5_1(const float * x, uint8_t * b) {
    float lo, hi;
    min_max(x, 32, lo, hi);
    const float d  = (hi - lo) / 31.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    put16(b, fp32_to_fp16(d));
    put16(b + 2, fp32_to_fp16(lo));
    uint32_t qh = 0;
    for (int j = 0; j < 16; ++j) {
        const float   v0 = (x[j] - lo) * id;
        const float   v1 = (x[j + 16] - lo) * id;
        const uint8_t q0 = (uint8_t) low_u8(v0 + 0.5f);
        const uint8_t q1 = (uint8_t) low_u8(v1 + 0.5f);
        b[8 + j] = (uint8_t) ((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        qh |= (uint32_t) ((q0 >> 4) & 1) << j;
        qh |= (uint32_t) ((q1 >> 4) & 1) << (j + 16);
    }
    put32(b + 4, qh);
}

void enc_q1_0(const float * x, uint8_t * b) {
    float sum = 0.0f;
    for (int j = 0; j < 128; ++j) {
        sum += std::fabs(x[j]);
    }
    put16(b, fp32_to_fp16(sum / 128.0f));
    std::memset(b + 2, 0, 16);
    for (int j = 0; j < 128; ++j) {
        if (x[j] >= 0.0f) {
            b[2 + (j >> 3)] |= (uint8_t) (1u << (j & 7));
        }
    }
}

void enc_q2_0(const float * x, uint8_t * b) {
    float amax = 0.0f;
    for (int j = 0; j < 64; ++j) {
        const float a = std::fabs(x[j]);
        if (a > amax) amax = a;
    }
    const float id = amax > 0.0f ? 1.0f / amax : 0.0f;
    put16(b, fp32_to_fp16(amax));
    std::memset(b + 2, 0, 16);
    for (int j = 0; j < 64; ++j) {
        const int q = std::max(0, std::min(3, round_i32(x[j] * id) + 1));
        b[2 + (j >> 2)] |= (uint8_t) (q << (2 * (j & 3)));
    }
}

// nearest E2M1 code (the first one on ties) for x at scale d
inline uint8_t nearest_fp4(float x, float d) {
    int   best = 0;
    float err  = std::fabs((float) kvalues_mxfp4[0] * d - x);
    for (int i = 1; i < 16; ++i) {
        const float e = std::fabs((float) kvalues_mxfp4[i] * d - x);
        if (e < err) {
            best = i;
            err  = e;
        }
    }
    return (uint8_t) best;
}

// floorf(log2f(a)) for a > 0, as glibc computes it: log2 in double, rounded once to float
inline float floor_log2f(float a) { return std::floor((float) std::log2((double) a)); }

void enc_mxfp4(const float * x, uint8_t * b) {
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) {
        if (amax < std::fabs(x[j])) amax = std::fabs(x[j]);
    }
    const uint8_t e = amax > 0.0f ? (uint8_t) low_u8(floor_log2f(amax) - 2.0f + 127.0f) : 0;
    const float   d = e8m0_half_table()[e];
    b[0] = e;
    for (int j = 0; j < 16; ++j) {
        b[1 + j] = (uint8_t) (nearest_fp4(x[j], d) | (nearest_fp4(x[j + 16], d) << 4));
    }
}

void enc_nvfp4(const float * x, uint8_t * b) {
    const float * tab = ue4m3_half_table();
    for (int s = 0; s < 4; ++s) {
        const float * xs   = x + 16 * s;
        float         amax = 0.0f;
        for (int j = 0; j < 16; ++j) {
            if (amax < std::fabs(xs[j])) amax = std::fabs(xs[j]);
        }
        const uint8_t ue = fp32_to_ue4m3(amax / 6.0f);
        const float   d  = tab[ue];
        b[s] = ue;
        for (int j = 0; j < 8; ++j) {
            b[4 + 8 * s + j] = (uint8_t) (nearest_fp4(xs[j], d) | (nearest_fp4(xs[j + 8], d) << 4));
        }
    }
}

// ternary digit of x at inverse scale id: -1, 0, 1 -> 0, 1, 2
inline int ternary_code(float x, float id) { return round_i32(x * id) + 1; }

// packs base-3 digits (most significant first) into a byte holding the fraction value / 3^5, rounded up
inline uint8_t pack_ternary(int value) { return (uint8_t) ((value * 256 + 242) / 243); }

void enc_tq1_0(const float * x, uint8_t * b) {
    float amax = 0.0f;
    for (int j = 0; j < 256; ++j) {
        amax = ref_max(amax, std::fabs(x[j]));
    }
    const float id = amax != 0.0f ? 1.0f / amax : 0.0f;
    put16(b + 52, fp32_to_fp16(amax));
    for (int m = 0; m < 32; ++m) {
        uint8_t q = 0;
        for (int n = 0; n < 5; ++n) {
            q = (uint8_t) (q * 3 + ternary_code(x[m + 32 * n], id));
        }
        b[m] = pack_ternary(q);
    }
    const float * x2 = x + 160;
    for (int m = 0; m < 16; ++m) {
        uint8_t q = 0;
        for (int n = 0; n < 5; ++n) {
            q = (uint8_t) (q * 3 + ternary_code(x2[m + 16 * n], id));
        }
        b[32 + m] = pack_ternary(q);
    }
    const float * x3 = x + 240;
    for (int j = 0; j < 4; ++j) {
        uint8_t q = 0;
        for (int m = 0; m < 4; ++m) {
            q = (uint8_t) (q * 3 + ternary_code(x3[j + 4 * m], id));
        }
        q = (uint8_t) (q * 3);
        b[48 + j] = pack_ternary(q);
    }
}

void enc_tq2_0(const float * x, uint8_t * b) {
    float amax = 0.0f;
    for (int j = 0; j < 256; ++j) {
        amax = ref_max(amax, std::fabs(x[j]));
    }
    const float id = amax != 0.0f ? 1.0f / amax : 0.0f;
    put16(b + 64, fp32_to_fp16(amax));
    for (int c = 0; c < 2; ++c) {
        const float * xc = x + 128 * c;
        for (int m = 0; m < 32; ++m) {
            int q = 0;
            for (int n = 0; n < 4; ++n) {
                q += (ternary_code(xc[m + 32 * n], id) & 3) << (2 * n);
            }
            b[32 * c + m] = (uint8_t) q;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// format table

struct format {
    int64_t       block = 0;  // elements per block
    int64_t       bytes = 0;  // bytes per block
    block_decoder dec   = nullptr;
    block_encoder enc   = nullptr;
};

// the element formats, one value per "block" (the row functions use the loops in decode_elements / encode_elements)
void dec_f32(const uint8_t * b, float * y) { std::memcpy(y, b, sizeof(float)); }
void dec_f16(const uint8_t * b, float * y) { *y = fp16_to_fp32(le16(b)); }
void dec_bf16(const uint8_t * b, float * y) { *y = bf16_to_fp32(le16(b)); }
void dec_e4m3(const uint8_t * b, float * y) { *y = e4m3_table()[b[0]]; }
void enc_f32(const float * x, uint8_t * b) { std::memcpy(b, x, sizeof(float)); }
void enc_f16(const float * x, uint8_t * b) { put16(b, fp32_to_fp16(*x)); }
void enc_bf16(const float * x, uint8_t * b) { put16(b, fp32_to_bf16(*x)); }
void enc_e4m3(const float * x, uint8_t * b) { *b = fp32_to_e4m3(*x); }

template <typename BLOCK> constexpr int64_t sz() { return (int64_t) sizeof(BLOCK); }

format make_format(uint32_t type) {
    format f;
    switch (type) {
        case T_F32:     f = {1, 4, dec_f32, enc_f32}; break;
        case T_F16:     f = {1, 2, dec_f16, enc_f16}; break;
        case T_BF16:    f = {1, 2, dec_bf16, enc_bf16}; break;
        case T_F8_E4M3: f = {1, 1, dec_e4m3, enc_e4m3}; break;
        case T_Q4_0:    f = {QK4_0, sz<block_q4_0>(), dec_q4_0, enc_q4_0}; break;
        case T_Q4_1:    f = {QK4_1, sz<block_q4_1>(), dec_q4_1, enc_q4_1}; break;
        case T_Q5_0:    f = {QK5_0, sz<block_q5_0>(), dec_q5_0, enc_q5_0}; break;
        case T_Q5_1:    f = {QK5_1, sz<block_q5_1>(), dec_q5_1, enc_q5_1}; break;
        case T_Q8_0:    f = {QK8_0, sz<block_q8_0>(), dec_q8_0, enc_q8_0}; break;
        case T_Q1_0:    f = {QK1_0, sz<block_q1_0>(), dec_q1_0, enc_q1_0}; break;
        case T_Q2_0:    f = {QK2_0, sz<block_q2_0>(), dec_q2_0, enc_q2_0}; break;
        case T_MXFP4:   f = {QK_MXFP4, sz<block_mxfp4>(), dec_mxfp4, enc_mxfp4}; break;
        case T_NVFP4:   f = {QK_NVFP4, sz<block_nvfp4>(), dec_nvfp4, enc_nvfp4}; break;
        case T_Q2_K:    f = {QK_K, sz<block_q2_K>(), dec_q2_K, nullptr}; break;
        case T_Q3_K:    f = {QK_K, sz<block_q3_K>(), dec_q3_K, nullptr}; break;
        case T_Q4_K:    f = {QK_K, sz<block_q4_K>(), dec_q4_K, nullptr}; break;
        case T_Q5_K:    f = {QK_K, sz<block_q5_K>(), dec_q5_K, nullptr}; break;
        case T_Q6_K:    f = {QK_K, sz<block_q6_K>(), dec_q6_K, nullptr}; break;
        case T_TQ1_0:   f = {QK_K, sz<block_tq1_0>(), dec_tq1_0, enc_tq1_0}; break;
        case T_TQ2_0:   f = {QK_K, sz<block_tq2_0>(), dec_tq2_0, enc_tq2_0}; break;
        case T_IQ2_XXS: f = {QK_K, sz<block_iq2_xxs>(), dec_iq2_xxs, nullptr}; break;
        case T_IQ2_XS:  f = {QK_K, sz<block_iq2_xs>(), dec_iq2_xs, nullptr}; break;
        case T_IQ2_S:   f = {QK_K, sz<block_iq2_s>(), dec_iq2_s, nullptr}; break;
        case T_IQ3_XXS: f = {QK_K, sz<block_iq3_xxs>(), dec_iq3_xxs, nullptr}; break;
        case T_IQ3_S:   f = {QK_K, sz<block_iq3_s>(), dec_iq3_s, nullptr}; break;
        case T_IQ1_S:   f = {QK_K, sz<block_iq1_s>(), dec_iq1_s, nullptr}; break;
        case T_IQ1_M:   f = {QK_K, sz<block_iq1_m>(), dec_iq1_m, nullptr}; break;
        case T_IQ4_NL:  f = {QK4_NL, sz<block_iq4_nl>(), dec_iq4_nl, nullptr}; break;
        case T_IQ4_XS:  f = {QK_K, sz<block_iq4_xs>(), dec_iq4_xs, nullptr}; break;
        default: break;
    }
    return f;
}

// the offsets the decoders use, checked against the structs
static_assert(sizeof(block_q2_K) == 84 && offsetof(block_q2_K, qs) == 16, "q2_K layout");
static_assert(sizeof(block_q3_K) == 110 && offsetof(block_q3_K, qs) == 32 && offsetof(block_q3_K, scales) == 96 &&
                  offsetof(block_q3_K, d) == 108, "q3_K layout");
static_assert(sizeof(block_q4_K) == 144 && offsetof(block_q4_K, scales) == 4 && offsetof(block_q4_K, qs) == 16,
              "q4_K layout");
static_assert(sizeof(block_q5_K) == 176 && offsetof(block_q5_K, qh) == 16 && offsetof(block_q5_K, qs) == 48,
              "q5_K layout");
static_assert(sizeof(block_q6_K) == 210 && offsetof(block_q6_K, qh) == 128 && offsetof(block_q6_K, scales) == 192 &&
                  offsetof(block_q6_K, d) == 208, "q6_K layout");
static_assert(sizeof(block_tq1_0) == 54 && offsetof(block_tq1_0, qh) == 48 && offsetof(block_tq1_0, d) == 52,
              "tq1_0 layout");
static_assert(sizeof(block_tq2_0) == 66 && offsetof(block_tq2_0, d) == 64, "tq2_0 layout");
static_assert(sizeof(block_iq2_xs) == 74 && offsetof(block_iq2_xs, scales) == 66, "iq2_xs layout");
static_assert(sizeof(block_iq2_s) == 82 && offsetof(block_iq2_s, qh) == 66 && offsetof(block_iq2_s, scales) == 74,
              "iq2_s layout");
static_assert(sizeof(block_iq3_xxs) == 98, "iq3_xxs layout");
static_assert(sizeof(block_iq3_s) == 110 && offsetof(block_iq3_s, qh) == 66 && offsetof(block_iq3_s, signs) == 74 &&
                  offsetof(block_iq3_s, scales) == 106, "iq3_s layout");
static_assert(sizeof(block_iq1_s) == 50 && offsetof(block_iq1_s, qh) == 34, "iq1_s layout");
static_assert(sizeof(block_iq1_m) == 56 && offsetof(block_iq1_m, qh) == 32 && offsetof(block_iq1_m, scales) == 48,
              "iq1_m layout");
static_assert(sizeof(block_iq4_xs) == 136 && offsetof(block_iq4_xs, scales_h) == 2 &&
                  offsetof(block_iq4_xs, scales_l) == 4 && offsetof(block_iq4_xs, qs) == 8, "iq4_xs layout");
static_assert(sizeof(block_q5_0) == 22 && offsetof(block_q5_0, qs) == 6, "q5_0 layout");
static_assert(sizeof(block_q5_1) == 24 && offsetof(block_q5_1, qh) == 4 && offsetof(block_q5_1, qs) == 8,
              "q5_1 layout");
static_assert(sizeof(block_nvfp4) == 36 && offsetof(block_nvfp4, qs) == 4, "nvfp4 layout");

const format & format_of(uint32_t type) {
    static const std::array<format, T_COUNT> table = [] {
        std::array<format, T_COUNT> t{};
        for (uint32_t i = 0; i < T_COUNT; ++i) {
            t[i] = make_format(i);
            // the layouts must agree with the GGUF reader's table
            const type_info * ti = get_type_info(i);
            if (t[i].dec && (!ti || ti->block != t[i].block || ti->bytes != t[i].bytes)) {
                t[i] = format{};
            }
        }
        return t;
    }();
    static const format none{};
    return type < T_COUNT ? table[type] : none;
}

std::string what_type(uint32_t type) {
    const type_info * ti = get_type_info(type);
    return ti ? std::string(ti->name) : "type " + std::to_string(type);
}

const format & checked(const char * fn, uint32_t type, int64_t n, bool encode) {
    const format & f = format_of(type);
    if (encode ? f.enc == nullptr : f.dec == nullptr) {
        throw error(std::string(fn) + ": " + what_type(type) + " is not supported");
    }
    if (n < 0 || n % f.block != 0) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "%s: %" PRId64 " values are not a whole number of %s blocks (%" PRId64 " each)",
                      fn, n, what_type(type).c_str(), f.block);
        throw error(buf);
    }
    return f;
}

// The element formats (one value per block) as straight loops, without a call per value; false for a block format.
bool decode_elements(uint32_t type, const uint8_t * s, float * y, int64_t m) {
    switch (type) {
        case T_F32:
            if (m > 0) {
                std::memcpy(y, s, (size_t) m * sizeof(float));
            }
            return true;
        case T_F16:
            for (int64_t i = 0; i < m; ++i) {
                y[i] = fp16_to_fp32(le16(s + 2 * i));
            }
            return true;
        case T_BF16:
            for (int64_t i = 0; i < m; ++i) {
                y[i] = bf16_to_fp32(le16(s + 2 * i));
            }
            return true;
        case T_F8_E4M3: {
            const float * t = e4m3_table();
            for (int64_t i = 0; i < m; ++i) {
                y[i] = t[s[i]];
            }
            return true;
        }
        default:
            return false;
    }
}

bool encode_elements(uint32_t type, const float * x, uint8_t * d, int64_t m) {
    switch (type) {
        case T_F32:
            if (m > 0) {
                std::memcpy(d, x, (size_t) m * sizeof(float));
            }
            return true;
        case T_F16:
            for (int64_t i = 0; i < m; ++i) {
                put16(d + 2 * i, fp32_to_fp16(x[i]));
            }
            return true;
        case T_BF16:
            for (int64_t i = 0; i < m; ++i) {
                put16(d + 2 * i, fp32_to_bf16(x[i]));
            }
            return true;
        case T_F8_E4M3:
            for (int64_t i = 0; i < m; ++i) {
                d[i] = fp32_to_e4m3(x[i]);
            }
            return true;
        default:
            return false;
    }
}

// FP32 dot of m values: eight lanes, summed in double at the end
inline double dot_run(const float * a, const float * b, int64_t m) {
    float   acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int64_t j      = 0;
    for (; j + 8 <= m; j += 8) {
        for (int k = 0; k < 8; ++k) {
            acc[k] += a[j + k] * b[j + k];
        }
    }
    float tail = 0.0f;
    for (; j < m; ++j) {
        tail += a[j] * b[j];
    }
    return (((double) acc[0] + (double) acc[4]) + ((double) acc[1] + (double) acc[5])) +
           (((double) acc[2] + (double) acc[6]) + ((double) acc[3] + (double) acc[7])) + (double) tail;
}

constexpr int64_t k_run = 256;  // values decoded at a time by dot_row_f32 (a multiple of every block size)

}  // namespace

// ---------------------------------------------------------------------------------------------------------------
// scalar conversions

float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000) << 16;
    const uint32_t em   = h & 0x7FFFu;  // exponent and mantissa
    if (em >= 0x7C00u) {
        // infinity, or a NaN made quiet with its payload kept (what the reference's float multiply does)
        const uint32_t m = em & 0x3FF;
        return float_of(sign | 0x7F800000u | (m << 13) | (m ? 0x00400000u : 0u));
    }
    if (em < 0x0400u) {
        // zero or subnormal: m * 2^-24, exact (the constant is 2^-24, written in decimal for older compilers)
        return float_of(sign | bits_of((float) em * 5.9604644775390625e-8f));
    }
    return float_of(sign | ((em + (112u << 10)) << 13));  // normal: rebias the exponent 15 -> 127
}

uint16_t fp32_to_fp16(float f) {
    const uint32_t x    = bits_of(f);
    const uint16_t sign = (uint16_t) ((x >> 16) & 0x8000);
    const uint32_t ax   = x & 0x7FFFFFFF;
    if (ax > 0x7F800000u) {
        return (uint16_t) (sign | 0x7E00);  // NaN: the reference keeps the sign and drops the payload
    }
    if (ax >= 0x477FF000u) {
        return (uint16_t) (sign | 0x7C00);  // >= 65520 (and infinity) rounds to infinity
    }
    if (ax >= 0x38800000u) {
        // normal half: rebias the exponent, round the 13 dropped bits to nearest even (a carry may bump the exponent)
        uint32_t       h    = (ax - (112u << 23)) >> 13;
        const uint32_t rest = ax & 0x1FFF;
        if (rest > 0x1000 || (rest == 0x1000 && (h & 1))) {
            ++h;
        }
        return (uint16_t) (sign | h);
    }
    if (ax <= 0x33000000u) {
        return sign;  // <= 2^-25: rounds to zero (2^-25 is a tie, zero is even)
    }
    // subnormal half: units of 2^-24
    const uint32_t e     = ax >> 23;
    const uint32_t m     = (ax & 0x7FFFFF) | 0x800000;
    const uint32_t shift = 126 - e;  // 14..24
    uint32_t       q     = m >> shift;
    const uint32_t rest  = m & ((1u << shift) - 1);
    const uint32_t half  = 1u << (shift - 1);
    if (rest > half || (rest == half && (q & 1))) {
        ++q;
    }
    return (uint16_t) (sign | q);
}

float bf16_to_fp32(uint16_t h) { return float_of((uint32_t) h << 16); }

uint16_t fp32_to_bf16(float f) {
    const uint32_t u = bits_of(f);
    if ((u & 0x7FFFFFFF) > 0x7F800000u) {
        return (uint16_t) ((u >> 16) | 64);  // NaN: keep the top payload bits, force quiet
    }
    return (uint16_t) ((u + (0x7FFFu + ((u >> 16) & 1))) >> 16);
}

float e4m3_to_fp32(uint8_t v) {
    if ((v & 0x7F) == 0x7F) {
        return float_of(0x7FC00000u);  // 0x7f and 0xff are NaN; the reference gives a positive quiet NaN
    }
    return float_of(bits_of(e4m3_magnitude(v & 0x7Fu)) | ((uint32_t) (v & 0x80) << 24));
}

uint8_t fp32_to_e4m3(float f) {
    const uint32_t x    = bits_of(f);
    const uint32_t sign = (x >> 24) & 0x80u;
    const uint32_t ax   = x & 0x7FFFFFFFu;
    if (ax > 0x7F800000u) {
        return 0x7F;  // NaN of either sign: the one NaN code
    }
    if (ax >= 0x43E00000u) {
        return (uint8_t) (sign | 0x7Eu);  // >= 448 and infinity saturate to 448
    }
    if (ax <= 0x3A800000u) {
        return (uint8_t) sign;  // <= 2^-10, half the smallest step: rounds to zero (2^-10 is a tie, zero is even)
    }
    uint32_t q, rest, half;
    if (ax < 0x3C800000u) {
        // below 2^-6: subnormal codes, in units of 2^-9
        const uint32_t shift = 141u - (ax >> 23);  // 21..24
        const uint32_t mant  = (ax & 0x7FFFFFu) | 0x800000u;
        q    = mant >> shift;
        rest = mant & ((1u << shift) - 1u);
        half = 1u << (shift - 1u);
    } else {
        // normal: rebias the exponent (127 -> 7) and keep 3 mantissa bits
        q    = (ax - (120u << 23)) >> 20;
        rest = ax & 0xFFFFFu;
        half = 0x80000u;
    }
    if (rest > half || (rest == half && (q & 1u))) {
        ++q;  // to nearest even; a carry moves on to the next exponent (0x7e at most, as the input is below 448)
    }
    return (uint8_t) (sign | q);
}

// ---------------------------------------------------------------------------------------------------------------
// rows

bool quant_can_dequantize(uint32_t type) { return format_of(type).dec != nullptr; }

bool quant_can_quantize(uint32_t type) { return format_of(type).enc != nullptr; }

void dequantize_row(uint32_t type, const void * src, float * dst, int64_t n) {
    const format &  f = checked("dequantize_row", type, n, false);
    const uint8_t * s = static_cast<const uint8_t *>(src);
    if (decode_elements(type, s, dst, n)) {
        return;
    }
    const int64_t nb = n / f.block;
    for (int64_t i = 0; i < nb; ++i) {
        f.dec(s + i * f.bytes, dst + i * f.block);
    }
}

void quantize_row(uint32_t type, const float * src, void * dst, int64_t n) {
    const format & f = checked("quantize_row", type, n, true);
    uint8_t *      d = static_cast<uint8_t *>(dst);
    if (encode_elements(type, src, d, n)) {
        return;
    }
    const int64_t nb = n / f.block;
    for (int64_t i = 0; i < nb; ++i) {
        f.enc(src + i * f.block, d + i * f.bytes);
    }
}

float dot_row_f32(uint32_t type, const void * row, const float * x, int64_t n) {
    const format &  f     = checked("dot_row_f32", type, n, false);
    const uint8_t * s     = static_cast<const uint8_t *>(row);
    double          total = 0.0;
    float           buf[k_run];  // also for F32: the row may be unaligned
    for (int64_t i = 0; i < n; i += k_run) {
        const int64_t   m  = std::min(k_run, n - i);  // a whole number of blocks: k_run is a multiple of the block
        const uint8_t * bs = s + (i / f.block) * f.bytes;
        if (!decode_elements(type, bs, buf, m)) {
            for (int64_t k = 0; k < m / f.block; ++k) {
                f.dec(bs + k * f.bytes, buf + k * f.block);
            }
        }
        total += dot_run(buf, x + i, m);
    }
    return (float) total;
}

}  // namespace q4
