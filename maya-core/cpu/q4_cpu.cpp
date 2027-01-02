// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// The CPU kernel lane (see q4_cpu.h): the dispatcher (CPUID + XGETBV, MAYA_Q4_CPU_LANE), the activation quantizers,
// the generic kernels of the 17 lane types, the scalar path of the other types, matmul and the MoE FFN.
//
// Spec: docs/maya-core/spec/gguf-quant-blocks.md
//
// The generic kernels decode a weight block into integer weights w[], integer multipliers per group of values and FP32
// factors, so that a block's contribution is
//     fd * dx * sum_g mul[g] * (sum_{j in g} w[j] * q[j])  -  fm * dx * sum_s mins[s] * (activation sum of sub-block s)
// with every sum exact in int32 (dx: the activation block's scale, q: its int8 values). The IQ types fold their
// fractions into the integers: IQ3_XXS's (0.5 + s) / 2 is (2 s + 1) / 4, IQ2_*'s (0.5 + s) / 4 is (2 s + 1) / 8, and
// IQ1's grid value + delta (+-1/8) is (8 grid +- 1) / 8, so fd is d, d/4 or d/8 (exact). vec_dot and gemm call the
// same block functions in the same order, which makes a gemm result bit-identical to the vec_dot of its row and token.

#include "q4_cpu.h"

#include "cpu_schedule_policy.h"
#include "q4_fitq.h"
#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_quant.h"
#include "q4_threads.h"

#include "../src/quant/iq_tables.h"

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define Q4_CPU_X86 1
#if defined(_MSC_VER)
#include <immintrin.h>
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#else
#define Q4_CPU_X86 0
#endif

// no fused multiply-add: the FP32 steps round as written (the reference's dot product, the bit-identity of gemm and
// vec_dot, the same results on every platform); cmake/maya-core.cmake also builds q4_core with -ffp-contract=off
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace q4 {
namespace cpu {

static_assert(wt::F32 == T_F32 && wt::F16 == T_F16 && wt::BF16 == T_BF16 && wt::Q4_0 == T_Q4_0 &&
                  wt::Q8_0 == T_Q8_0 && wt::Q5_1 == T_Q5_1 && wt::IQ4_NL == T_IQ4_NL && wt::Q3_K == T_Q3_K &&
                  wt::Q4_K == T_Q4_K && wt::Q5_K == T_Q5_K && wt::Q6_K == T_Q6_K && wt::IQ4_XS == T_IQ4_XS &&
                  wt::IQ3_XXS == T_IQ3_XXS && wt::IQ3_S == T_IQ3_S && wt::IQ2_XXS == T_IQ2_XXS &&
                  wt::IQ2_XS == T_IQ2_XS && wt::IQ2_S == T_IQ2_S && wt::IQ1_S == T_IQ1_S && wt::IQ1_M == T_IQ1_M &&
                  wt::COUNT == T_COUNT,
              "q4_cpu_kernels.h's type ids must equal q4_gguf.h's");

// The record sizes and field offsets are checked in quant_types.h.
namespace {

// ===============================================================================================================
// CPU features

#if Q4_CPU_X86
void cpuid(uint32_t leaf, uint32_t sub, uint32_t r[4]) {
#if defined(_MSC_VER)
    int v[4];
    __cpuidex(v, (int) leaf, (int) sub);
    for (int i = 0; i < 4; ++i) {
        r[i] = (uint32_t) v[i];
    }
#else
    unsigned a = 0, b = 0, c = 0, d = 0;
    __cpuid_count(leaf, sub, a, b, c, d);
    r[0] = a;
    r[1] = b;
    r[2] = c;
    r[3] = d;
#endif
}

// XCR0, the register state the OS saves (only call when CPUID reports OSXSAVE)
uint64_t xgetbv0() {
#if defined(_MSC_VER)
    return (uint64_t) _xgetbv(0);
#else
    uint32_t a = 0, d = 0;
    __asm__ volatile("xgetbv" : "=a"(a), "=d"(d) : "c"(0));
    return ((uint64_t) d << 32) | a;
#endif
}
#endif

cpu_features detect_features() {
    cpu_features f{};
#if Q4_CPU_X86
    f.x86 = true;
    uint32_t r[4];
    cpuid(0, 0, r);
    const uint32_t max_leaf = r[0];
    if (max_leaf < 1) {
        return f;
    }
    cpuid(1, 0, r);
    const uint32_t ecx1    = r[2];
    f.sse41                = (ecx1 >> 19) & 1;
    f.fma                  = (ecx1 >> 12) & 1;
    f.avx                  = (ecx1 >> 28) & 1;
    f.f16c                 = (ecx1 >> 29) & 1;
    const bool osxsave     = (ecx1 >> 27) & 1;
    if (osxsave) {
        const uint64_t xcr0 = xgetbv0();
        f.os_avx            = (xcr0 & 0x6) == 0x6;
        f.os_avx512         = f.os_avx && (xcr0 & 0xE0) == 0xE0;
    }
    if (max_leaf >= 7) {
        cpuid(7, 0, r);
        const uint32_t max_sub = r[0], ebx7 = r[1], ecx7 = r[2];
        f.avx2                 = (ebx7 >> 5) & 1;
        f.bmi2                 = (ebx7 >> 8) & 1;
        f.avx512f              = (ebx7 >> 16) & 1;
        f.avx512dq             = (ebx7 >> 17) & 1;
        f.avx512bw             = (ebx7 >> 30) & 1;
        f.avx512vl             = (ebx7 >> 31) & 1;
        f.avx512vnni           = (ecx7 >> 11) & 1;
        if (max_sub >= 1) {
            cpuid(7, 1, r);
            f.avxvnni    = (r[0] >> 4) & 1;
            f.avx512bf16 = (r[0] >> 5) & 1;
        }
    }
    // an instruction set whose registers the OS does not save is unusable
    if (!f.os_avx) {
        f.avx = f.avx2 = f.fma = f.f16c = f.avxvnni = false;
    }
    if (!f.os_avx512) {
        f.avx512f = f.avx512bw = f.avx512vl = f.avx512dq = f.avx512vnni = f.avx512bf16 = false;
    }
#endif
    return f;
}

// ===============================================================================================================
// activation quantizers (the definition of the q8 formats: see act_format in q4_cpu_kernels.h)

// one block of B values into q and its scale d
inline void quant_block(const float * x, int64_t B, int8_t * q, float * d) {
    float amax = 0.0f;
    int   bad  = 0;
    for (int64_t j = 0; j < B; ++j) {
        const float a = std::fabs(x[j]);
        bad |= !(a <= FLT_MAX);  // NaN or infinity
        amax = a > amax ? a : amax;
    }
    if (bad) {
        *d = std::numeric_limits<float>::quiet_NaN();
        std::memset(q, 0, (size_t) B);
        return;
    }
    if (!(amax >= k_act_tiny)) {
        *d = 0.0f;
        std::memset(q, 0, (size_t) B);
        return;
    }
    *d             = amax / 127.0f;
    const float id = 127.0f / amax;
    for (int64_t j = 0; j < B; ++j) {
        const float v = x[j] * id;
        // to the nearest integer, ties to even: 1.5 * 2^23 moves the fraction out of the mantissa (|v| <= 127)
        const float r = (v + 12582912.0f) - 12582912.0f;
        q[j]          = (int8_t) (int) r;
    }
}

void quant_q8_32_generic(const float * x, int64_t n, int8_t * q, float * d, int16_t * s) {
    const int64_t nb = n / k_act_block_32;
    for (int64_t b = 0; b < nb; ++b) {
        quant_block(x + 32 * b, 32, q + 32 * b, d + b);
        int sum = 0;
        for (int j = 0; j < 32; ++j) {
            sum += q[32 * b + j];
        }
        s[b] = (int16_t) sum;
    }
}

void quant_q8_256_generic(const float * x, int64_t n, int8_t * q, float * d, int16_t * s) {
    const int64_t nb = n / k_act_block_256;
    for (int64_t b = 0; b < nb; ++b) {
        quant_block(x + 256 * b, 256, q + 256 * b, d + b);
        for (int g = 0; g < 16; ++g) {
            int sum = 0;
            for (int j = 0; j < 16; ++j) {
                sum += q[256 * b + 16 * g + j];
            }
            s[16 * b + g] = (int16_t) sum;
        }
    }
}

// ===============================================================================================================
// generic kernels: F32, F16, BF16 (the reference's FP32 dot product)

// q4_ref.cpp's dot(): eight partial sums, then the tail (k_reduce8)
inline float dot8(const float * a, const float * b, int64_t n) {
    float   acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int64_t i      = 0;
    for (; i + 8 <= n; i += 8) {
        for (int k = 0; k < 8; ++k) {
            acc[k] += a[i + k] * b[i + k];
        }
    }
    float s = k_reduce8(acc);
    for (; i < n; ++i) {
        s += a[i] * b[i];
    }
    return s;
}

// element kinds: 0 F32, 1 F16, 2 BF16
template <int KIND> inline float elem(const uint8_t * p) {
    if constexpr (KIND == 0) {
        float v;
        std::memcpy(&v, p, 4);
        return v;
    } else if constexpr (KIND == 1) {
        return k_fp16(k_le16(p));
    } else {
        return k_bf16(k_le16(p));
    }
}

template <int KIND> constexpr int64_t elem_bytes() { return KIND == 0 ? 4 : 2; }

template <int KIND> void row_to_f32(const uint8_t * p, float * y, int64_t n) {
    if constexpr (KIND == 0) {
        std::memcpy(y, p, (size_t) n * 4);
    } else {
        for (int64_t i = 0; i < n; ++i) {
            y[i] = elem<KIND>(p + i * elem_bytes<KIND>());
        }
    }
}

// the row converted 256 values at a time into a buffer, the same products and sums as dot8 over the whole row
template <int KIND> float fdot(const void * w, const act_row & a, int64_t n) {
    const uint8_t * p      = static_cast<const uint8_t *>(w);
    const float *   x      = a.x;
    float           acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float           buf[256];
    int64_t         i = 0;
    while (n - i >= 8) {
        const int64_t m = std::min<int64_t>(256, (n - i) / 8 * 8);
        row_to_f32<KIND>(p + i * elem_bytes<KIND>(), buf, m);
        for (int64_t j = 0; j < m; j += 8) {
            for (int k = 0; k < 8; ++k) {
                acc[k] += buf[j + k] * x[i + j + k];
            }
        }
        i += m;
    }
    float s = k_reduce8(acc);
    for (; i < n; ++i) {
        s += elem<KIND>(p + i * elem_bytes<KIND>()) * x[i];
    }
    return s;
}

// rows converted once per tile, then dotted with every token (the same products and sums as fdot)
template <int KIND>
void fgemm(const void * w, size_t rb, int64_t nr, const act_row * a, int64_t nt, int64_t n, float * y, int64_t ys) {
    thread_local std::vector<float> buf;
    buf.resize((size_t) n);
    for (int64_t r = 0; r < nr; ++r) {
        row_to_f32<KIND>(static_cast<const uint8_t *>(w) + (size_t) r * rb, buf.data(), n);
        for (int64_t t = 0; t < nt; ++t) {
            y[t * ys + r] = dot8(buf.data(), a[t].x, n);
        }
    }
}

// ===============================================================================================================
// generic kernels: the 32-value block types (Q8_0, Q5_1, IQ4_NL) against q8_32 activations

struct blk32 {
    int8_t w[32];
    float  fd = 0.0f;  // times dx * sum w q
    float  fm = 0.0f;  // Q5_1: its min m, times dx * (the activation block's sum), added
};

// q4_0: [d f16][16 nibble bytes]; value (nibble - 8) * d, low nibbles 0..15, high nibbles 16..31
void dec32_q4_0(const uint8_t * b, blk32 & o) {
    o.fd = k_fp16_at(b);
    o.fm = 0.0f;
    for (int j = 0; j < 16; ++j) {
        o.w[j]      = (int8_t) ((b[2 + j] & 0x0F) - 8);
        o.w[j + 16] = (int8_t) ((b[2 + j] >> 4) - 8);
    }
}

// q8_0: [d f16][32 x int8]
void dec32_q8_0(const uint8_t * b, blk32 & o) {
    o.fd = k_fp16_at(b);
    o.fm = 0.0f;
    std::memcpy(o.w, b + 2, 32);
}

// q5_1: [d f16][m f16][32 high bits][16 nibble bytes]; value q * d + m, q in 0..31
void dec32_q5_1(const uint8_t * b, blk32 & o) {
    o.fd              = k_fp16_at(b);
    o.fm              = k_fp16_at(b + 2);
    const uint32_t qh = k_le32(b + 4);
    for (int j = 0; j < 16; ++j) {
        const uint8_t v = b[8 + j];
        o.w[j]          = (int8_t) ((v & 0x0F) | (((qh >> j) & 1u) << 4));
        o.w[j + 16]     = (int8_t) ((v >> 4) | (((qh >> (j + 16)) & 1u) << 4));
    }
}

// iq4_nl: [d f16][16 nibble bytes into the non-linear table]
void dec32_iq4_nl(const uint8_t * b, blk32 & o) {
    o.fd = k_fp16_at(b);
    o.fm = 0.0f;
    for (int j = 0; j < 16; ++j) {
        o.w[j]      = mq::grids.curveLevels[b[2 + j] & 0x0F];
        o.w[j + 16] = mq::grids.curveLevels[b[2 + j] >> 4];
    }
}

template <bool MINS> inline float blk32_dot(const blk32 & b, const int8_t * q, int16_t s, float dx) {
    int32_t isum = 0;
    for (int j = 0; j < 32; ++j) {
        isum += (int32_t) b.w[j] * (int32_t) q[j];
    }
    float r = (b.fd * dx) * (float) isum;
    if constexpr (MINS) {
        r = r + (b.fm * dx) * (float) s;
    }
    return r;
}

using dec32_fn = void (*)(const uint8_t *, blk32 &);

// the rows of a tile are decoded in groups of k_gemm_rows, then each group meets the tokens k_gemm_tokens at a time
constexpr int64_t k_gemm_rows   = 16;
constexpr int64_t k_gemm_tokens = 32;

template <dec32_fn DEC, int64_t BYTES, bool MINS> float gdot32(const void * w, const act_row & a, int64_t n) {
    const uint8_t * p      = static_cast<const uint8_t *>(w);
    const int64_t   nb     = n / 32;
    float           acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    blk32           b;
    for (int64_t i = 0; i < nb; ++i) {
        DEC(p + i * BYTES, b);
        acc[i & 7] = acc[i & 7] + blk32_dot<MINS>(b, a.q + 32 * i, a.s[i], a.d[i]);
    }
    return k_reduce8(acc);
}

template <dec32_fn DEC, int64_t BYTES, bool MINS>
void ggemm32(const void * w, size_t rb, int64_t nr, const act_row * a, int64_t nt, int64_t n, float * y, int64_t ys) {
    const int64_t                   nb = n / 32;
    thread_local std::vector<blk32> dec;
    dec.resize((size_t) (k_gemm_rows * nb));
    for (int64_t r0 = 0; r0 < nr; r0 += k_gemm_rows) {
        const int64_t r1 = std::min(nr, r0 + k_gemm_rows);
        for (int64_t r = r0; r < r1; ++r) {
            const uint8_t * p = static_cast<const uint8_t *>(w) + (size_t) r * rb;
            for (int64_t i = 0; i < nb; ++i) {
                DEC(p + i * BYTES, dec[(size_t) ((r - r0) * nb + i)]);
            }
        }
        for (int64_t t0 = 0; t0 < nt; t0 += k_gemm_tokens) {
            const int64_t t1 = std::min(nt, t0 + k_gemm_tokens);
            for (int64_t r = r0; r < r1; ++r) {
                const blk32 * rd = dec.data() + (r - r0) * nb;
                for (int64_t t = t0; t < t1; ++t) {
                    const act_row & at     = a[t];
                    float           acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    for (int64_t i = 0; i < nb; ++i) {
                        acc[i & 7] = acc[i & 7] + blk32_dot<MINS>(rd[i], at.q + 32 * i, at.s[i], at.d[i]);
                    }
                    y[t * ys + r] = k_reduce8(acc);
                }
            }
        }
    }
}

// ===============================================================================================================
// generic kernels: the 256-value super-block types against q8_256 activations

struct blk256 {
    int8_t  w[256];
    int16_t mul[16];     // per 16 values
    int16_t mins[8];     // per 32 values (Q4_K, Q5_K)
    float   fd = 0.0f;   // times dx * sum_g mul[g] * (sum w q)
    float   fm = 0.0f;   // times dx * sum_s mins[s] * (activation sum of sub-block s), subtracted
};

inline int bit_sign(uint8_t mask, int j) { return ((mask >> j) & 1) ? -1 : 1; }
inline int grid_byte(uint64_t v, int j) { return (int) ((v >> (8 * j)) & 0xFF); }

// the 6-bit (scale, min) pair j of the 12 packed bytes of q4_K and q5_K
inline void scale_min_k4(const uint8_t * s, int j, int & sc, int & mn) {
    if (j < 4) {
        sc = s[j] & 63;
        mn = s[j + 4] & 63;
    } else {
        sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4);
        mn = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}

// q3_K: [32 bytes high bits][64 bytes 2-bit codes][12 bytes: sixteen 6-bit scales][d f16]; value d * (sc - 32) * q
void dec256_q3_K(const uint8_t * b, blk256 & o) {
    o.fd               = k_fp16_at(b + 108);
    o.fm               = 0.0f;
    const uint8_t * hm = b;
    const uint8_t * s  = b + 96;
    for (int i = 0; i < 16; ++i) {
        const int lo = (i < 8) ? (s[i] & 0xF) : (s[i - 8] >> 4);
        const int up = (s[8 + (i & 3)] >> (2 * (i >> 2))) & 3;
        o.mul[i]     = (int16_t) ((lo | (up << 4)) - 32);
    }
    for (int h = 0; h < 2; ++h) {
        const uint8_t * qs = b + 32 + 32 * h;
        for (int k = 0; k < 4; ++k) {
            const uint8_t bit = (uint8_t) (1u << (4 * h + k));
            int8_t *      w   = o.w + 128 * h + 32 * k;
            for (int i = 0; i < 32; ++i) {
                w[i] = (int8_t) (((qs[i] >> (2 * k)) & 3) - ((hm[i] & bit) ? 0 : 4));
            }
        }
    }
}

// q4_K: [d f16][dmin f16][12 scale bytes][128 bytes: per 64 values, 32 bytes, low nibbles first]
void dec256_q4_K(const uint8_t * b, blk256 & o) {
    o.fd = k_fp16_at(b);
    o.fm = k_fp16_at(b + 2);
    for (int c = 0; c < 4; ++c) {
        int sc0, mn0, sc1, mn1;
        scale_min_k4(b + 4, 2 * c, sc0, mn0);
        scale_min_k4(b + 4, 2 * c + 1, sc1, mn1);
        o.mul[4 * c] = o.mul[4 * c + 1] = (int16_t) sc0;
        o.mul[4 * c + 2] = o.mul[4 * c + 3] = (int16_t) sc1;
        o.mins[2 * c]                       = (int16_t) mn0;
        o.mins[2 * c + 1]                   = (int16_t) mn1;
        const uint8_t * q                   = b + 16 + 32 * c;
        for (int l = 0; l < 32; ++l) {
            o.w[64 * c + l]      = (int8_t) (q[l] & 0xF);
            o.w[64 * c + 32 + l] = (int8_t) (q[l] >> 4);
        }
    }
}

// q5_K: [d f16][dmin f16][12 scale bytes][32 bytes of high bits][128 nibble bytes]
void dec256_q5_K(const uint8_t * b, blk256 & o) {
    o.fd              = k_fp16_at(b);
    o.fm              = k_fp16_at(b + 2);
    const uint8_t * qh = b + 16;
    for (int c = 0; c < 4; ++c) {
        int sc0, mn0, sc1, mn1;
        scale_min_k4(b + 4, 2 * c, sc0, mn0);
        scale_min_k4(b + 4, 2 * c + 1, sc1, mn1);
        o.mul[4 * c] = o.mul[4 * c + 1] = (int16_t) sc0;
        o.mul[4 * c + 2] = o.mul[4 * c + 3] = (int16_t) sc1;
        o.mins[2 * c]                       = (int16_t) mn0;
        o.mins[2 * c + 1]                   = (int16_t) mn1;
        const uint8_t * q                   = b + 48 + 32 * c;
        for (int l = 0; l < 32; ++l) {
            o.w[64 * c + l]      = (int8_t) ((q[l] & 0xF) | (((qh[l] >> (2 * c)) & 1) << 4));
            o.w[64 * c + 32 + l] = (int8_t) ((q[l] >> 4) | (((qh[l] >> (2 * c + 1)) & 1) << 4));
        }
    }
}

// q6_K: [128 bytes low nibbles][64 bytes of 2-bit highs][16 x int8 scales][d f16]; value d * scale * (q - 32). The
// scale of value group g (16 values) is scales[g].
void dec256_q6_K(const uint8_t * b, blk256 & o) {
    o.fd = k_fp16_at(b + 208);
    o.fm = 0.0f;
    for (int g = 0; g < 16; ++g) {
        o.mul[g] = (int16_t) (int8_t) b[192 + g];
    }
    for (int h = 0; h < 2; ++h) {
        const uint8_t * ql = b + 64 * h;
        const uint8_t * qh = b + 128 + 32 * h;
        int8_t *        w  = o.w + 128 * h;
        for (int l = 0; l < 32; ++l) {
            w[l]      = (int8_t) (((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32);
            w[l + 32] = (int8_t) (((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32);
            w[l + 64] = (int8_t) (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32);
            w[l + 96] = (int8_t) (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
        }
    }
}

// iq4_xs: [d f16][u16: 2 high scale bits x 8][4 bytes: 4 low scale bits x 8][128 nibble bytes]; value
// d * (ls - 32) * table[nibble] per 32 values
void dec256_iq4_xs(const uint8_t * b, blk256 & o) {
    o.fd               = k_fp16_at(b);
    o.fm               = 0.0f;
    const uint16_t shi = k_le16(b + 2);
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((shi >> (2 * ib)) & 3) << 4);
        o.mul[2 * ib] = o.mul[2 * ib + 1] = (int16_t) (ls - 32);
        const uint8_t * q                 = b + 8 + 16 * ib;
        for (int j = 0; j < 16; ++j) {
            o.w[32 * ib + j]      = mq::grids.curveLevels[q[j] & 0xF];
            o.w[32 * ib + 16 + j] = mq::grids.curveLevels[q[j] >> 4];
        }
    }
}

// iq3_xxs: [d f16][64 grid index bytes][8 x u32: four 7-bit sign codes + 4-bit scale s]; d (0.5 + s) / 2 per 32
// values = d/4 * (2 s + 1)
void dec256_iq3_xxs(const uint8_t * b, blk256 & o) {
    o.fd = k_fp16_at(b) * 0.25f;
    o.fm = 0.0f;
    for (int ib = 0; ib < 8; ++ib) {
        const uint32_t aux = k_le32(b + 66 + 4 * ib);
        o.mul[2 * ib] = o.mul[2 * ib + 1] = (int16_t) (2 * (int) (aux >> 28) + 1);
        for (int l = 0; l < 4; ++l) {
            const uint8_t  signs = mq::signs.evenMask[(aux >> (7 * l)) & 127];
            const uint32_t g0    = mq::grids.threeRows256[b[2 + 8 * ib + 2 * l]];
            const uint32_t g1    = mq::grids.threeRows256[b[2 + 8 * ib + 2 * l + 1]];
            int8_t *       w     = o.w + 32 * ib + 8 * l;
            for (int j = 0; j < 4; ++j) {
                w[j]     = (int8_t) (grid_byte(g0, j) * bit_sign(signs, j));
                w[j + 4] = (int8_t) (grid_byte(g1, j) * bit_sign(signs, j + 4));
            }
        }
    }
}

// iq3_s: [d f16][64 index bytes][8 bytes of high index bits][32 sign bytes][4 bytes: two 4-bit scales each];
// d (1 + 2 s) per 32 values
void dec256_iq3_s(const uint8_t * b, blk256 & o) {
    o.fd               = k_fp16_at(b);
    o.fm               = 0.0f;
    const uint8_t * qs = b + 2;
    const uint8_t * qh = b + 66;
    const uint8_t * sg = b + 74;
    const uint8_t * sc = b + 106;
    for (int p = 0; p < 4; ++p) {
        for (int t = 0; t < 2; ++t) {
            const int sub = 2 * p + t;
            const int s4  = t == 0 ? (sc[p] & 0xF) : (sc[p] >> 4);
            o.mul[2 * sub] = o.mul[2 * sub + 1] = (int16_t) (1 + 2 * s4);
            const uint8_t * q                   = qs + 16 * p + 8 * t;
            const int       hb                  = qh[2 * p + t];
            const uint8_t * s                   = sg + 8 * p + 4 * t;
            for (int l = 0; l < 4; ++l) {
                const uint32_t g0 = mq::grids.threeRows512[q[2 * l] | ((hb << (8 - 2 * l)) & 256)];
                const uint32_t g1 = mq::grids.threeRows512[q[2 * l + 1] | ((hb << (7 - 2 * l)) & 256)];
                int8_t *       w  = o.w + 64 * p + 32 * t + 8 * l;
                for (int j = 0; j < 4; ++j) {
                    w[j]     = (int8_t) (grid_byte(g0, j) * bit_sign(s[l], j));
                    w[j + 4] = (int8_t) (grid_byte(g1, j) * bit_sign(s[l], j + 4));
                }
            }
        }
    }
}

// iq2_xxs: [d f16] then per 32 values 8 bytes: four grid indices, then u32 = four 7-bit sign codes + 4-bit scale s;
// d (0.5 + s) / 4 = d/8 * (2 s + 1)
void dec256_iq2_xxs(const uint8_t * b, blk256 & o) {
    o.fd = k_fp16_at(b) * 0.125f;
    o.fm = 0.0f;
    for (int ib = 0; ib < 8; ++ib) {
        const uint8_t * g   = b + 2 + 8 * ib;
        const uint32_t  aux = k_le32(g + 4);
        o.mul[2 * ib] = o.mul[2 * ib + 1] = (int16_t) (2 * (int) (aux >> 28) + 1);
        for (int l = 0; l < 4; ++l) {
            const uint64_t grid  = mq::grids.twoRows256[g[l]];
            const uint8_t  signs = mq::signs.evenMask[(aux >> (7 * l)) & 127];
            int8_t *       w     = o.w + 32 * ib + 8 * l;
            for (int j = 0; j < 8; ++j) {
                w[j] = (int8_t) (grid_byte(grid, j) * bit_sign(signs, j));
            }
        }
    }
}

// iq2_xs: [d f16][32 x u16: 9-bit grid index + 7-bit sign code][8 bytes: two 4-bit scales, one per 16 values]
void dec256_iq2_xs(const uint8_t * b, blk256 & o) {
    o.fd = k_fp16_at(b) * 0.125f;
    o.fm = 0.0f;
    for (int ib = 0; ib < 8; ++ib) {
        const uint8_t s   = b[66 + ib];
        o.mul[2 * ib]     = (int16_t) (2 * (s & 0xF) + 1);
        o.mul[2 * ib + 1] = (int16_t) (2 * (s >> 4) + 1);
        for (int l = 0; l < 4; ++l) {
            const uint16_t v     = k_le16(b + 2 + 2 * (4 * ib + l));
            const uint64_t grid  = mq::grids.twoRows512[v & 511];
            const uint8_t  signs = mq::signs.evenMask[v >> 9];
            int8_t *       w     = o.w + 32 * ib + 8 * l;
            for (int j = 0; j < 8; ++j) {
                w[j] = (int8_t) (grid_byte(grid, j) * bit_sign(signs, j));
            }
        }
    }
}

// iq2_s: [d f16][32 grid index bytes][32 sign bytes][8 bytes: 2 high index bits x 4][8 scale bytes]
void dec256_iq2_s(const uint8_t * b, blk256 & o) {
    o.fd               = k_fp16_at(b) * 0.125f;
    o.fm               = 0.0f;
    const uint8_t * qs = b + 2;
    const uint8_t * sg = b + 34;
    const uint8_t * qh = b + 66;
    const uint8_t * sc = b + 74;
    for (int ib = 0; ib < 8; ++ib) {
        o.mul[2 * ib]     = (int16_t) (2 * (sc[ib] & 0xF) + 1);
        o.mul[2 * ib + 1] = (int16_t) (2 * (sc[ib] >> 4) + 1);
        for (int l = 0; l < 4; ++l) {
            const int      idx  = qs[4 * ib + l] | ((qh[ib] << (8 - 2 * l)) & 0x300);
            const uint64_t grid = mq::grids.twoRows1024[idx];
            const uint8_t  sgn  = sg[4 * ib + l];
            int8_t *       w    = o.w + 32 * ib + 8 * l;
            for (int j = 0; j < 8; ++j) {
                w[j] = (int8_t) (grid_byte(grid, j) * bit_sign(sgn, j));
            }
        }
    }
}

// iq1_s: [d f16][32 index bytes][8 x u16: 4 x 3 high index bits, 3-bit scale s, delta sign]; value
// d (2 s + 1) (grid + delta) with delta = +-1/8, = d/8 * (2 s + 1) * (8 grid +- 1)
void dec256_iq1_s(const uint8_t * b, blk256 & o) {
    o.fd = k_fp16_at(b) * 0.125f;
    o.fm = 0.0f;
    for (int ib = 0; ib < 8; ++ib) {
        const uint16_t h  = k_le16(b + 34 + 2 * ib);
        const int      ds = (h & 0x8000) ? -1 : 1;
        o.mul[2 * ib] = o.mul[2 * ib + 1] = (int16_t) (2 * ((h >> 12) & 7) + 1);
        for (int l = 0; l < 4; ++l) {
            const uint64_t grid = mq::books.ternaryRows[b[2 + 4 * ib + l] | (((h >> (3 * l)) & 7) << 8)];
            int8_t *       w    = o.w + 32 * ib + 8 * l;
            for (int j = 0; j < 8; ++j) {
                w[j] = (int8_t) (8 * (int) (int8_t) grid_byte(grid, j) + ds);
            }
        }
    }
}

// iq1_m: [32 index bytes][16 bytes: per 8 values 3 high index bits + delta sign][8 bytes: 3-bit sub-scales, with the
// f16 super-scale spread over the top nibbles of the four u16]; sub-scale per 16 values, delta per 8
void dec256_iq1_m(const uint8_t * b, blk256 & o) {
    uint16_t sc[4];
    for (int i = 0; i < 4; ++i) {
        sc[i] = k_le16(b + 48 + 2 * i);
    }
    const uint16_t dbits =
        (uint16_t) ((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000));
    o.fd = k_fp16(dbits) * 0.125f;
    o.fm = 0.0f;
    for (int ib = 0; ib < 8; ++ib) {
        const int sh      = 6 * (ib & 1);
        const int s       = sc[ib >> 1];
        o.mul[2 * ib]     = (int16_t) (2 * ((s >> sh) & 7) + 1);
        o.mul[2 * ib + 1] = (int16_t) (2 * ((s >> (sh + 3)) & 7) + 1);
        const int h0 = b[32 + 2 * ib], h1 = b[32 + 2 * ib + 1];
        const int idx[4] = {b[4 * ib + 0] | ((h0 << 8) & 0x700), b[4 * ib + 1] | ((h0 << 4) & 0x700),
                            b[4 * ib + 2] | ((h1 << 8) & 0x700), b[4 * ib + 3] | ((h1 << 4) & 0x700)};
        const int ds[4]  = {(h0 & 0x08) ? -1 : 1, (h0 & 0x80) ? -1 : 1, (h1 & 0x08) ? -1 : 1, (h1 & 0x80) ? -1 : 1};
        for (int l = 0; l < 4; ++l) {
            const uint64_t grid = mq::books.ternaryRows[idx[l]];
            int8_t *       w    = o.w + 32 * ib + 8 * l;
            for (int j = 0; j < 8; ++j) {
                w[j] = (int8_t) (8 * (int) (int8_t) grid_byte(grid, j) + ds[l]);
            }
        }
    }
}

template <bool MINS> inline float blk256_dot(const blk256 & b, const int8_t * q, const int16_t * s16, float dx) {
    int32_t isum = 0;
    for (int g = 0; g < 16; ++g) {
        int32_t gs = 0;
        for (int j = 0; j < 16; ++j) {
            gs += (int32_t) b.w[16 * g + j] * (int32_t) q[16 * g + j];
        }
        isum += (int32_t) b.mul[g] * gs;
    }
    float r = (b.fd * dx) * (float) isum;
    if constexpr (MINS) {
        int32_t msum = 0;
        for (int i = 0; i < 8; ++i) {
            msum += (int32_t) b.mins[i] * ((int32_t) s16[2 * i] + (int32_t) s16[2 * i + 1]);
        }
        r = r - (b.fm * dx) * (float) msum;
    }
    return r;
}

using dec256_fn = void (*)(const uint8_t *, blk256 &);

template <dec256_fn DEC, int64_t BYTES, bool MINS> float gdot256(const void * w, const act_row & a, int64_t n) {
    const uint8_t * p      = static_cast<const uint8_t *>(w);
    const int64_t   nb     = n / 256;
    float           acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    blk256          b;
    for (int64_t i = 0; i < nb; ++i) {
        DEC(p + i * BYTES, b);
        acc[i & 7] = acc[i & 7] + blk256_dot<MINS>(b, a.q + 256 * i, a.s + 16 * i, a.d[i]);
    }
    return k_reduce8(acc);
}

template <dec256_fn DEC, int64_t BYTES, bool MINS>
void ggemm256(const void * w, size_t rb, int64_t nr, const act_row * a, int64_t nt, int64_t n, float * y, int64_t ys) {
    const int64_t                    nb = n / 256;
    thread_local std::vector<blk256> dec;
    dec.resize((size_t) (k_gemm_rows * nb));
    for (int64_t r0 = 0; r0 < nr; r0 += k_gemm_rows) {
        const int64_t r1 = std::min(nr, r0 + k_gemm_rows);
        for (int64_t r = r0; r < r1; ++r) {
            const uint8_t * p = static_cast<const uint8_t *>(w) + (size_t) r * rb;
            for (int64_t i = 0; i < nb; ++i) {
                DEC(p + i * BYTES, dec[(size_t) ((r - r0) * nb + i)]);
            }
        }
        for (int64_t t0 = 0; t0 < nt; t0 += k_gemm_tokens) {
            const int64_t t1 = std::min(nt, t0 + k_gemm_tokens);
            for (int64_t r = r0; r < r1; ++r) {
                const blk256 * rd = dec.data() + (r - r0) * nb;
                for (int64_t t = t0; t < t1; ++t) {
                    const act_row & at     = a[t];
                    float           acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    for (int64_t i = 0; i < nb; ++i) {
                        acc[i & 7] = acc[i & 7] + blk256_dot<MINS>(rd[i], at.q + 256 * i, at.s + 16 * i, at.d[i]);
                    }
                    y[t * ys + r] = k_reduce8(acc);
                }
            }
        }
    }
}

// ===============================================================================================================
// the scalar path (types without lane kernels): rows decoded with q4_quant, dotted with the FP32 activations exactly
// as the reference does (dequantize_row, then dot8 over the whole row)

float scalar_dot(uint32_t type, const uint8_t * w, const float * x, int64_t n) {
    const type_info * ti     = get_type_info(type);
    const int64_t     blk    = ti->block;
    const int64_t     bytes  = ti->bytes;
    float             acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float             buf[256];
    float             s       = 0.0f;
    bool              reduced = false;
    for (int64_t i = 0; i < n;) {
        const int64_t m = std::min<int64_t>(256, n - i);  // a whole number of blocks: 256 is a multiple of each
        dequantize_row(type, w + (i / blk) * bytes, buf, m);
        int64_t j = 0;
        for (; j + 8 <= m; j += 8) {
            for (int k = 0; k < 8; ++k) {
                acc[k] += buf[j + k] * x[i + j + k];
            }
        }
        if (j < m) {  // the tail of the row: only the last run can have one
            s       = k_reduce8(acc);
            reduced = true;
            for (; j < m; ++j) {
                s += buf[j] * x[i + j];
            }
        }
        i += m;
    }
    return reduced ? s : k_reduce8(acc);
}

void scalar_tile(uint32_t type, const uint8_t * w, size_t rb, int64_t nr, const act_row * a, int64_t nt, int64_t n,
                 float * y, int64_t ys) {
    thread_local std::vector<float> buf;
    buf.resize((size_t) n);
    for (int64_t r = 0; r < nr; ++r) {
        dequantize_row(type, w + (size_t) r * rb, buf.data(), n);
        for (int64_t t = 0; t < nt; ++t) {
            y[t * ys + r] = dot8(buf.data(), a[t].x, n);
        }
    }
}

// ===============================================================================================================
// the generic table

void fill_generic(kernel_table & t) {
    t = kernel_table{};
    t.type[wt::F32]  = {fdot<0>, fgemm<0>};
    t.type[wt::F16]  = {fdot<1>, fgemm<1>};
    t.type[wt::BF16] = {fdot<2>, fgemm<2>};

    t.type[wt::Q4_0]   = {gdot32<dec32_q4_0, 18, false>, ggemm32<dec32_q4_0, 18, false>};
    t.type[wt::Q8_0]   = {gdot32<dec32_q8_0, 34, false>, ggemm32<dec32_q8_0, 34, false>};
    t.type[wt::Q5_1]   = {gdot32<dec32_q5_1, 24, true>, ggemm32<dec32_q5_1, 24, true>};
    t.type[wt::IQ4_NL] = {gdot32<dec32_iq4_nl, 18, false>, ggemm32<dec32_iq4_nl, 18, false>};

    t.type[wt::Q3_K]    = {gdot256<dec256_q3_K, 110, false>, ggemm256<dec256_q3_K, 110, false>};
    t.type[wt::Q4_K]    = {gdot256<dec256_q4_K, 144, true>, ggemm256<dec256_q4_K, 144, true>};
    t.type[wt::Q5_K]    = {gdot256<dec256_q5_K, 176, true>, ggemm256<dec256_q5_K, 176, true>};
    t.type[wt::Q6_K]    = {gdot256<dec256_q6_K, 210, false>, ggemm256<dec256_q6_K, 210, false>};
    t.type[wt::IQ4_XS]  = {gdot256<dec256_iq4_xs, 136, false>, ggemm256<dec256_iq4_xs, 136, false>};
    t.type[wt::IQ3_XXS] = {gdot256<dec256_iq3_xxs, 98, false>, ggemm256<dec256_iq3_xxs, 98, false>};
    t.type[wt::IQ3_S]   = {gdot256<dec256_iq3_s, 110, false>, ggemm256<dec256_iq3_s, 110, false>};
    t.type[wt::IQ2_XXS] = {gdot256<dec256_iq2_xxs, 66, false>, ggemm256<dec256_iq2_xxs, 66, false>};
    t.type[wt::IQ2_XS]  = {gdot256<dec256_iq2_xs, 74, false>, ggemm256<dec256_iq2_xs, 74, false>};
    t.type[wt::IQ2_S]   = {gdot256<dec256_iq2_s, 82, false>, ggemm256<dec256_iq2_s, 82, false>};
    t.type[wt::IQ1_S]   = {gdot256<dec256_iq1_s, 50, false>, ggemm256<dec256_iq1_s, 50, false>};
    t.type[wt::IQ1_M]   = {gdot256<dec256_iq1_m, 56, false>, ggemm256<dec256_iq1_m, 56, false>};

    t.quant[(int) act_format::q8_32]  = quant_q8_32_generic;
    t.quant[(int) act_format::q8_256] = quant_q8_256_generic;
    t.fitq_strip                      = [](int8_t code, const uint8_t * strip_data, int64_t K, const int8_t * a_q,
                      const int32_t * xsum, int64_t nt, int32_t * acc_out) {
        (void) xsum;
        std::memset(acc_out, 0, (size_t) (nt * 16) * sizeof(int32_t));
        if (code < 0) {
            for (int64_t t = 0; t < nt; ++t) {
                const int8_t * aq = a_q + t * K;
                for (int64_t r = 0; r < 16; ++r) {
                    const uint8_t * u = strip_data + (size_t) r * (size_t) K;
                    int32_t         s = 0;
                    for (int64_t c = 0; c < K; ++c) {
                        s += (int32_t) u[c] * (int32_t) aq[c];
                    }
                    acc_out[t * 16 + r] = s;
                }
            }
            return;
        }
        const fitq_code_info * ci      = fitq_code_spec(code);
        const int64_t          tiles_k = K / 16;
        const size_t           tstride = (size_t) ci->W * 4;
        uint32_t               wbuf[48];
        uint8_t                qtile[256];
        for (int64_t tc = 0; tc < tiles_k; ++tc) {
            std::memcpy(wbuf, strip_data + (size_t) tc * tstride, tstride);
            fitq_decode_tile_u8(code, wbuf, qtile);
            for (int64_t t = 0; t < nt; ++t) {
                const int8_t * aq = a_q + t * K + tc * 16;
                int32_t *      ao = acc_out + t * 16;
                for (int64_t r = 0; r < 16; ++r) {
                    const uint8_t * qr = qtile + r * 16;
                    int32_t         s  = ao[r];
                    for (int64_t c = 0; c < 16; ++c) {
                        s += (int32_t) qr[c] * (int32_t) aq[c];
                    }
                    ao[r] = s;
                }
            }
        }
    };
}

const uint32_t k_lane_types[] = {wt::F32,    wt::F16,    wt::BF16,    wt::Q4_0,   wt::Q8_0,    wt::Q5_1,
                                 wt::IQ4_NL, wt::Q3_K,   wt::Q4_K,    wt::Q5_K,   wt::Q6_K,    wt::IQ4_XS,
                                 wt::IQ3_XXS, wt::IQ3_S, wt::IQ2_XXS, wt::IQ2_XS, wt::IQ2_S,   wt::IQ1_S,
                                 wt::IQ1_M};

#if defined(Q4_CPU_HAVE_AVX2) || defined(Q4_CPU_HAVE_AVX512)
// an ISA file's entries over a table: a type's {dot, gemm} pair is taken whole, and only with its dot
void overlay(lane & L, const kernel_table & isa_t) {
    for (uint32_t ty = 0; ty < wt::COUNT; ++ty) {
        if (isa_t.type[ty].dot != nullptr && has_kernels(ty)) {
            L.k.type[ty]   = isa_t.type[ty];
            L.from_isa[ty] = true;
        }
    }
    for (int f = 0; f < k_act_formats; ++f) {
        if (isa_t.quant[f] != nullptr) {
            L.k.quant[f] = isa_t.quant[f];
        }
    }
    if (isa_t.fitq_strip != nullptr) {
        L.k.fitq_strip = isa_t.fitq_strip;
    }
    if (isa_t.fitq_fwht != nullptr) {
        L.k.fitq_fwht = isa_t.fitq_fwht;
    }
    if (isa_t.fitq_quant_a8 != nullptr) {
        L.k.fitq_quant_a8 = isa_t.fitq_quant_a8;
    }
    if (isa_t.fitq_fp16_scale != nullptr) {
        L.k.fitq_fp16_scale = isa_t.fitq_fp16_scale;
    }
    if (isa_t.fitq_swiglu8 != nullptr) {
        L.k.fitq_swiglu8 = isa_t.fitq_swiglu8;
    }
}

void add_extras(lane & L, const char * ex) {
    if (ex == nullptr || ex[0] == 0) {
        return;
    }
    std::string s = L.extras;
    if (s.find(ex) != std::string::npos) {
        return;
    }
    s += (s.empty() ? "" : " ") + std::string(ex);
    std::snprintf(L.extras, sizeof L.extras, "%s", s.c_str());
}
#endif

struct lane_set {
    lane L[k_isa_count];
    bool ok[k_isa_count] = {false, false, false};
};

lane_set build_lanes() {
    lane_set S;
    const cpu_features & f = features();
    for (int i = 0; i < k_isa_count; ++i) {
        S.L[i].level = (isa) i;
        fill_generic(S.L[i].k);
    }
    S.ok[0] = true;
#if defined(Q4_CPU_HAVE_AVX2)
    if (runs_avx2(f)) {
        kernel_table t{};
        char         ex[48] = {0};
        register_avx2(t, f, ex, sizeof ex);
        overlay(S.L[1], t);
        add_extras(S.L[1], ex);
        S.ok[1] = true;
        // the AVX-512 lane builds on the AVX2 kernels: a type without an AVX-512 kernel keeps its AVX2 one
        overlay(S.L[2], t);
        add_extras(S.L[2], ex);
    }
#endif
#if defined(Q4_CPU_HAVE_AVX512)
    if (runs_avx512(f) && S.ok[1]) {
        kernel_table t{};
        char         ex[48] = {0};
        register_avx512(t, f, ex, sizeof ex);
        overlay(S.L[2], t);
        add_extras(S.L[2], ex);
        S.ok[2] = true;
    }
#endif
    (void) f;
    return S;
}

const lane_set & lanes() {
    static const lane_set s = build_lanes();
    return s;
}

std::string lower(const char * s) {
    std::string r = s ? s : "";
    for (char & c : r) {
        c = (char) std::tolower((unsigned char) c);
    }
    return r;
}

std::string env_str(const char * name) {
    const char * v = std::getenv(name);
    return lower(v);
}

lane pick_default() {
    const lane_set &  S   = lanes();
    int               best = S.ok[2] ? 2 : S.ok[1] ? 1 : 0;
    const std::string req  = env_str("MAYA_Q4_CPU_LANE");
    std::string       note;
    if (!req.empty() && req != "auto" && req != "off") {
        int want = -1;
        for (int i = 0; i < k_isa_count; ++i) {
            if (req == isa_name((isa) i)) {
                want = i;
            }
        }
        if (want < 0) {
            note = "MAYA_Q4_CPU_LANE=" + req + " is not generic, avx2, avx512, off or auto: ignored";
        } else if (!S.ok[want]) {
            int got = want;
            while (got > 0 && !S.ok[got]) {
                --got;
            }
            note = "MAYA_Q4_CPU_LANE=" + req + ": this CPU, OS or build cannot run it, " + isa_name((isa) got) +
                   " instead";
            best = got;
        } else {
            note = "MAYA_Q4_CPU_LANE=" + req;
            best = want;
        }
    }
    lane L = S.L[best];
    L.note = note;
    return L;
}

// ===============================================================================================================
// operations: helpers

[[noreturn]] void fail(const std::string & what) { throw error(what); }

void check_view(const wmat_view & w, const char * fn) {
    const type_info * ti = get_type_info(w.type);
    if (w.data == nullptr || ti == nullptr || !quant_can_dequantize(w.type)) {
        fail(std::string(fn) + ": weight type " + type_name(w.type) + " cannot be read");
    }
    if (w.n_in <= 0 || w.n_out < 0 || w.n_in % ti->block != 0) {
        fail(std::string(fn) + ": " + std::to_string(w.n_in) + " values per row are not a whole number of " +
             type_name(w.type) + " blocks");
    }
    if (w.rb < (size_t) row_bytes(w.type, w.n_in)) {
        fail(std::string(fn) + ": the row stride is shorter than a row");
    }
}

// the format the operations feed a type's kernels: its partner format, or f32 for the scalar path
act_format exec_format(uint32_t type) {
    const act_format f = act_format_of(type);
    return f == act_format::none ? act_format::f32 : f;
}

// y[t * ys + (r - r0)] for rows [r0, r1) of w and the nt activation rows a
void run_tile(const lane & ln, const wmat_view & w, int64_t r0, int64_t r1, const act_row * a, int64_t nt, float * y,
              int64_t ys) {
    if (r1 <= r0 || nt <= 0) {
        return;
    }
    const uint8_t * base = static_cast<const uint8_t *>(w.data) + (size_t) r0 * w.rb;
    if (!has_kernels(w.type)) {
        scalar_tile(w.type, base, w.rb, r1 - r0, a, nt, w.n_in, y, ys);
        return;
    }
    const type_kernels & k = ln.k.type[w.type];
    if (k.gemm != nullptr) {
        k.gemm(base, w.rb, r1 - r0, a, nt, w.n_in, y, ys);
        return;
    }
    for (int64_t r = 0; r < r1 - r0; ++r) {
        for (int64_t t = 0; t < nt; ++t) {
            y[t * ys + r] = k.dot(base + (size_t) r * w.rb, a[t], w.n_in);
        }
    }
}

constexpr int64_t k_rows_per_item = 32;  // weight rows per work item

// rows [0, n_out) of w for the nt activation rows a, split over the pool in items of k_rows_per_item rows
void run_matrix(const lane & ln, thread_pool * pool, const wmat_view & w, const act_row * a, int64_t nt, float * y,
                int64_t ys) {
    const int64_t n_items = (w.n_out + k_rows_per_item - 1) / k_rows_per_item;
    auto          body    = [&](int64_t i0, int64_t i1) {
        const int64_t r0 = i0 * k_rows_per_item;
        const int64_t r1 = std::min(w.n_out, i1 * k_rows_per_item);
        run_tile(ln, w, r0, r1, a, nt, y + r0, ys);
    };
    const int64_t work      = k_rows_per_item * w.n_in * nt;  // multiply-adds per item
    const bool    rep_mode  = cpu_repeatable_mode_enabled();
    const int64_t min_chunk = rep_mode ? 1 : std::max<int64_t>(1, (int64_t) 65536 / std::max<int64_t>(1, work));
    if (pool != nullptr && pool->size() > 1 && n_items > min_chunk) {
        pool->parallel_for(n_items, body, min_chunk);
    } else {
        body(0, n_items);
    }
}

inline float op_silu(float v) { return v / (1.0f + std::exp(-v)); }
inline float op_sigmoid(float v) { return 1.0f / (1.0f + std::exp(-v)); }

// a work item of moe_ffn: rows [r0, r1) of one matrix for nt activation rows
struct mitem {
    const wmat_view * w  = nullptr;
    int64_t           r0 = 0, r1 = 0;
    const act_row *   a  = nullptr;
    int64_t           nt = 0;
    float *           y  = nullptr;
    int64_t           ys = 0;
};

void push_rows(std::vector<mitem> & items, const wmat_view * w, int64_t r0, int64_t r1, const act_row * a, int64_t nt,
               float * y, int64_t ys) {
    for (int64_t b = r0; b < r1; b += k_rows_per_item) {
        mitem it;
        it.w  = w;
        it.r0 = b;
        it.r1 = std::min(r1, b + k_rows_per_item);
        it.a  = a;
        it.nt = nt;
        it.y  = y + (b - r0);
        it.ys = ys;
        items.push_back(it);
    }
}

void run_items(const lane & ln, thread_pool * pool, const std::vector<mitem> & items) {
    auto body = [&](int64_t i0, int64_t i1) {
        for (int64_t i = i0; i < i1; ++i) {
            const mitem & it = items[(size_t) i];
            run_tile(ln, *it.w, it.r0, it.r1, it.a, it.nt, it.y, it.ys);
        }
    };
    const int64_t n = (int64_t) items.size();
    if (pool != nullptr && pool->size() > 1 && n > 1) {
        pool->parallel_for(n, body, 1);
    } else {
        body(0, n);
    }
}

// per-thread buffers of moe_ffn, kept between calls
struct moe_scratch {
    std::vector<int64_t> cnt, off, fill, order, pos, eorder;
    std::vector<act_row> grp[k_act_formats];  // the input rows of each format, in grouped (expert) order
    std::vector<float>   gu, act, dn, shgu, shact, shdn, sg;
    act_rows             x_in[k_act_formats];  // the input rows of each format, in token order
    act_rows             a_dn[k_act_formats];  // the SwiGLU rows of each format the down matrices read, grouped
    act_rows             a_shdn;
    std::vector<mitem>   items;
};

}  // namespace

// ===============================================================================================================
// public: lanes

const char * isa_name(isa level) {
    switch (level) {
        case isa::generic: return "generic";
        case isa::avx2:    return "avx2";
        case isa::avx512:  return "avx512";
    }
    return "?";
}

const cpu_features & features() {
    static const cpu_features f = detect_features();
    return f;
}

const lane * lane_for(isa level) {
    const lane_set & S = lanes();
    const int        i = (int) level;
    return (i >= 0 && i < k_isa_count && S.ok[i]) ? &S.L[i] : nullptr;
}

const lane & default_lane() {
    static const lane L = pick_default();
    return L;
}

std::vector<const lane *> available_lanes() {
    std::vector<const lane *> r;
    for (int i = 0; i < k_isa_count; ++i) {
        if (const lane * l = lane_for((isa) i)) {
            r.push_back(l);
        }
    }
    return r;
}

const lane * lane_for_reference(bool requested) {
    if (env_str("MAYA_Q4_CPU_LANE") == "off") {
        return nullptr;
    }
    const std::string force = env_str("MAYA_Q4_REF_LANE");
    if (!requested && force != "1" && force != "on") {
        return nullptr;
    }
    return &default_lane();
}

std::string lane_name(const lane & ln) {
    std::string s = isa_name(ln.level);
    if (ln.extras[0] != 0) {
        s += std::string("+") + ln.extras;
        std::replace(s.begin(), s.end(), ' ', '+');
    }
    return s;
}

std::string describe(const lane & ln, const model * m) {
    std::string s = "kernel lane " + lane_name(ln);
    if (ln.level != isa::generic) {
        std::string gen;
        int         n_gen = 0;
        for (uint32_t ty : k_lane_types) {
            if (!ln.from_isa[ty]) {
                gen += (gen.empty() ? "" : ",") + std::string(type_name(ty));
                ++n_gen;
            }
        }
        if (n_gen == (int) (sizeof k_lane_types / sizeof k_lane_types[0])) {
            s += ", every type on generic kernels";
        } else if (n_gen > 0) {
            s += ", generic kernels for " + gen;
        }
    }
    if (m != nullptr) {
        std::vector<uint32_t> seen;
        for (const gguf_tensor & t : m->file().tensors()) {
            if (t.n_dims >= 2 && t.type != T_FITQ && t.type != T_FITQ_TABLE && !has_kernels(t.type) &&
                std::find(seen.begin(), seen.end(), t.type) == seen.end()) {
                seen.push_back(t.type);
            }
        }
        std::sort(seen.begin(), seen.end());
        if (!seen.empty()) {
            std::string sc;
            for (uint32_t ty : seen) {
                sc += (sc.empty() ? "" : ",") + std::string(type_name(ty));
            }
            s += ", scalar path for " + sc;
        }
    }
    if (!ln.note.empty()) {
        s += " [" + ln.note + "]";
    }
    return s;
}

// ===============================================================================================================
// public: types and activations

bool has_kernels(uint32_t type) {
    for (uint32_t ty : k_lane_types) {
        if (ty == type) {
            return true;
        }
    }
    return false;
}

act_format act_format_of(uint32_t type) {
    switch (type) {
        case wt::F32:
        case wt::F16:
        case wt::BF16:
            return act_format::f32;
        case wt::Q4_0:
        case wt::Q8_0:
        case wt::Q5_1:
        case wt::IQ4_NL:
            return act_format::q8_32;
        case wt::Q3_K:
        case wt::Q4_K:
        case wt::Q5_K:
        case wt::Q6_K:
        case wt::IQ4_XS:
        case wt::IQ3_XXS:
        case wt::IQ3_S:
        case wt::IQ2_XXS:
        case wt::IQ2_XS:
        case wt::IQ2_S:
        case wt::IQ1_S:
        case wt::IQ1_M:
            return act_format::q8_256;
        default:
            return act_format::none;
    }
}

int64_t act_block(act_format f) {
    return f == act_format::q8_32 ? k_act_block_32 : f == act_format::q8_256 ? k_act_block_256 : 1;
}

void quantize_act(const lane & ln, act_format fmt, const float * x, int64_t n, int8_t * q, float * d, int16_t * s) {
    if (fmt != act_format::q8_32 && fmt != act_format::q8_256) {
        fail("quantize_act: not a quantized activation format");
    }
    if (n % act_block(fmt) != 0) {
        fail("quantize_act: " + std::to_string(n) + " values are not a whole number of blocks");
    }
    ln.k.quant[(int) fmt](x, n, q, d, s);
}

void act_rows::set(const lane & ln, act_format fmt, const float * x, int64_t xs, int64_t n_rows, int64_t n,
                   thread_pool * pool) {
    fmt_ = fmt;
    n_   = n;
    rows_.assign((size_t) std::max<int64_t>(0, n_rows), act_row{});
    if (fmt == act_format::f32 || fmt == act_format::none) {
        for (int64_t r = 0; r < n_rows; ++r) {
            rows_[(size_t) r].x = x + r * xs;
        }
        return;
    }
    const int64_t B = act_block(fmt);
    if (n % B != 0) {
        fail("act_rows: " + std::to_string(n) + " values are not a whole number of blocks of " + std::to_string(B));
    }
    const int64_t nb      = n / B;
    const int64_t ns      = fmt == act_format::q8_32 ? nb : n / 16;
    auto          up64    = [](int64_t v) { return (v + 63) / 64 * 64; };
    const int64_t q_bytes = up64(n);
    const int64_t d_bytes = up64(nb * 4);
    const int64_t s_bytes = up64(ns * 2);
    const int64_t stride  = q_bytes + d_bytes + s_bytes;
    mem_.resize((size_t) (stride * n_rows + 64));
    uint8_t * base = mem_.data() + ((64 - (reinterpret_cast<uintptr_t>(mem_.data()) & 63)) & 63);
    quant_fn  qf   = ln.k.quant[(int) fmt];
    auto      body = [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            uint8_t * p = base + r * stride;
            act_row & v = rows_[(size_t) r];
            v.q         = reinterpret_cast<const int8_t *>(p);
            v.d         = reinterpret_cast<const float *>(p + q_bytes);
            v.s         = reinterpret_cast<const int16_t *>(p + q_bytes + d_bytes);
            qf(x + r * xs, n, reinterpret_cast<int8_t *>(p), reinterpret_cast<float *>(p + q_bytes),
               reinterpret_cast<int16_t *>(p + q_bytes + d_bytes));
        }
    };
    if (pool != nullptr && pool->size() > 1 && n_rows > 1 && n_rows * n >= 65536) {
        pool->parallel_for(n_rows, body, std::max<int64_t>(1, 16384 / std::max<int64_t>(1, n)));
    } else {
        body(0, n_rows);
    }
}

// ===============================================================================================================
// public: operations

float vec_dot(const lane & ln, uint32_t type, const void * row, const act_row & a, int64_t n) {
    const type_info * ti = get_type_info(type);
    if (ti == nullptr || !quant_can_dequantize(type) || n < 0 || n % ti->block != 0) {
        fail(std::string("vec_dot: ") + type_name(type) + " rows of " + std::to_string(n) + " values cannot be read");
    }
    if (!has_kernels(type)) {
        return scalar_dot(type, static_cast<const uint8_t *>(row), a.x, n);
    }
    return ln.k.type[type].dot(row, a, n);
}

void matvec(const lane & ln, thread_pool * pool, const wmat_view & w, const float * x, float * y) {
    matmul(ln, pool, w, x, w.n_in, 1, y, w.n_out);
}

void fitq_strip(const lane & ln, int8_t code, const uint8_t * strip_data, int64_t K, const int8_t * a_q,
                const int32_t * xsum, int64_t nt, int32_t * acc) {
    if (nt <= 0 || K <= 0 || (K & 15) != 0) {
        return;
    }
    ln.k.fitq_strip(code, strip_data, K, a_q, xsum, nt, acc);
}

namespace {

void quant_fitq_a8_rows(const float * x, int64_t xs, int64_t T, int64_t K, int32_t rot_in, const uint32_t * in_signs,
                        const int32_t * in_perm, std::vector<int8_t> & a_q, std::vector<float> & amax_v,
                        std::vector<int32_t> & xsum_v, thread_pool * pool) {
    a_q.resize((size_t) (T * K));
    amax_v.resize((size_t) T);
    xsum_v.resize((size_t) T);
    auto body = [&](int64_t t0, int64_t t1) {
        std::vector<float> xrot((size_t) K);
        for (int64_t t = t0; t < t1; ++t) {
            fitq_rotate_in_f32(x + t * xs, xrot.data(), K, rot_in, in_signs, in_perm);
            float amax = 1e-8f;
            for (int64_t j = 0; j < K; ++j) {
                const float a = std::fabs(xrot[(size_t) j]);
                if (a > amax) {
                    amax = a;
                }
            }
            const float inv  = 127.0f / amax;
            int8_t *    dst  = a_q.data() + t * K;
            int32_t     xsum = 0;
            for (int64_t j = 0; j < K; ++j) {
                float v = std::nearbyint(xrot[(size_t) j] * inv);
                if (v > 127.0f) {
                    v = 127.0f;
                } else if (v < -127.0f) {
                    v = -127.0f;
                }
                const int8_t qi = (int8_t) (int32_t) v;
                dst[j]          = qi;
                xsum += (int32_t) qi;
            }
            amax_v[(size_t) t] = amax;
            xsum_v[(size_t) t] = xsum;
        }
    };
    if (pool != nullptr && pool->size() > 1 && T > 1 && T * K >= 32768) {
        pool->parallel_for(T, body, 1);
    } else {
        body(0, T);
    }
}

void fitq_run_block_a8(const lane & ln, const fitq_matrix_desc & m, int64_t lb, int32_t blk_rows, const int8_t * a_q,
                       const float * amax_v, const int32_t * xsum_v, int64_t T, float * y, int64_t ys) {
    const int64_t          K        = m.n_in;
    const int64_t          tiles_k  = K / 16;
    const bool             is_plain = (m.code == FITQ_PLAIN8);
    const fitq_code_info * ci       = is_plain ? nullptr : fitq_code_spec(m.code);
    const uint64_t         row_str  = is_plain ? (uint64_t) K * 16ull : (uint64_t) tiles_k * (uint64_t) ci->W * 4ull;
    const int64_t          sb       = m.rows_map != nullptr ? (int64_t) m.rows_map[lb] : lb;
    const int64_t          raw_r0   = sb * blk_rows;
    const int64_t          log_r0   = lb * blk_rows;
    const int64_t          c256     = (int64_t) m.centre256;
    const float            unit     = is_plain ? 1.0f : m.unit;

    std::vector<int32_t> acc((size_t) (T * 16));
    std::vector<float>   yblk((size_t) (T * blk_rows));

    for (int64_t r_off = 0; r_off < blk_rows; r_off += 16) {
        const int64_t   raw_row   = raw_r0 + r_off;
        const uint8_t * strip_ptr = m.streams + (uint64_t) (raw_row / 16) * row_str;
        ln.k.fitq_strip(m.code, strip_ptr, K, a_q, xsum_v, T, acc.data());
        for (int64_t t = 0; t < T; ++t) {
            const float   sx = amax_v[(size_t) t] * (1.0f / 127.0f);
            const int64_t xs = (int64_t) xsum_v[(size_t) t];
            float *       yt = yblk.data() + t * blk_rows + r_off;
            for (int64_t rr = 0; rr < 16; ++rr) {
                const int64_t num = 256LL * (int64_t) acc[(size_t) (t * 16 + rr)] - c256 * xs;
                const float   sr  = k_fp16(m.s_row[raw_row + rr]);
                yt[rr]            = (((float) num * (1.0f / 256.0f)) * sx) * (unit * sr);
            }
        }
    }
    for (int64_t t = 0; t < T; ++t) {
        float * yt = yblk.data() + t * blk_rows;
        fitq_rotate_out_inv_f32(yt, blk_rows, m.rot_out, m.out_signs, raw_r0);
        std::memcpy(y + t * ys + log_r0, yt, (size_t) blk_rows * sizeof(float));
    }
}

void fitq_matmul_prequant(const lane & ln, thread_pool * pool, const fitq_matrix_desc & m, const int8_t * a_q,
                          const float * amax_v, const int32_t * xsum_v, int64_t T, float * y, int64_t ys) {
    const int32_t blk_rows = m.rows_map != nullptr ? m.row_block : std::max<int32_t>(m.rot_out, 16);
    const int64_t n_blocks = m.n_out / blk_rows;
    auto          body     = [&](int64_t b0, int64_t b1) {
        for (int64_t lb = b0; lb < b1; ++lb) {
            fitq_run_block_a8(ln, m, lb, blk_rows, a_q, amax_v, xsum_v, T, y, ys);
        }
    };
    if (pool != nullptr && pool->size() > 1 && n_blocks > 1) {
        pool->parallel_for(n_blocks, body, 1);
    } else {
        body(0, n_blocks);
    }
}

void moe_ffn_fitq(const lane & ln, thread_pool * pool, const moe_weights & mw, const float * x, int64_t xs, int64_t N,
                  const int32_t * ids, const float * wts, int k, int k_use, float * out, int64_t os) {
    const int64_t D      = mw.n_embd;
    const int64_t F      = mw.n_ff;
    const int64_t E      = mw.n_expert;
    const bool    merged = mw.gate_up != nullptr;
    const bool    shared = mw.sh_down.data != nullptr || mw.sh_down.fq != nullptr;
    const bool    sgate  = shared && (mw.sh_gate_inp.data != nullptr || mw.sh_gate_inp.fq != nullptr);
    const int64_t Fs     = shared ? mw.n_ff_sh : 0;

    for (int64_t t = 0; t < N; ++t) {
        for (int j = 0; j < k_use; ++j) {
            const int32_t e = ids[t * k + j];
            if (e < 0 || e >= E) {
                fail("moe_ffn: expert id " + std::to_string(e) + " is outside 0.." + std::to_string(E - 1));
            }
        }
    }

    const int64_t        S = N * k_use;
    std::vector<int64_t> cnt((size_t) E, 0), off((size_t) E + 1, 0), order((size_t) S), pos((size_t) S);
    for (int64_t t = 0; t < N; ++t) {
        for (int j = 0; j < k_use; ++j) {
            ++cnt[(size_t) ids[t * k + j]];
        }
    }
    for (int64_t e = 0; e < E; ++e) {
        off[(size_t) e + 1] = off[(size_t) e] + cnt[(size_t) e];
    }
    std::vector<int64_t> fill(off.begin(), off.end() - 1);
    for (int64_t t = 0; t < N; ++t) {
        for (int j = 0; j < k_use; ++j) {
            const int64_t g                 = fill[(size_t) ids[t * k + j]]++;
            order[(size_t) g]               = t;
            pos[(size_t) (t * k_use + j)]   = g;
        }
    }
    std::vector<int64_t> eorder;
    for (int64_t e = 0; e < E; ++e) {
        if (cnt[(size_t) e] > 0) {
            eorder.push_back(e);
        }
    }
    std::stable_sort(eorder.begin(), eorder.end(), [&](int64_t a, int64_t b) { return cnt[(size_t) a] > cnt[(size_t) b]; });

    // Check whether all active routed gate_up experts share one FITQ input rotation (true for all Qwen4 FITQ layers).
    bool             shared_gu_rot = merged && !eorder.empty();
    const uint32_t * gu_signs      = nullptr;
    int32_t          gu_rot_in     = 0;
    if (shared_gu_rot) {
        for (size_t idx = 0; idx < eorder.size(); ++idx) {
            const wmat_view & v = mw.gate_up[eorder[idx]];
            if (v.type != T_FITQ || v.fq == nullptr || v.fq->rot_in <= 1 || v.fq->in_perm != nullptr) {
                shared_gu_rot = false;
                break;
            }
            if (idx == 0) {
                gu_signs  = v.fq->in_signs;
                gu_rot_in = v.fq->rot_in;
            } else if (v.fq->in_signs != gu_signs || v.fq->rot_in != gu_rot_in) {
                shared_gu_rot = false;
                break;
            }
        }
    }

    std::vector<float> gu((size_t) (S * 2 * F));
    if (shared_gu_rot) {
        // Rotate & quantize the N input tokens ONCE, then gather into grouped expert order.
        std::vector<int8_t>  tok_q;
        std::vector<float>   tok_amax;
        std::vector<int32_t> tok_xsum;
        quant_fitq_a8_rows(x, xs, N, D, gu_rot_in, gu_signs, nullptr, tok_q, tok_amax, tok_xsum, pool);

        std::vector<int8_t>  grp_q((size_t) (S * D));
        std::vector<float>   grp_amax((size_t) S);
        std::vector<int32_t> grp_xsum((size_t) S);
        for (int64_t g = 0; g < S; ++g) {
            const int64_t t = order[(size_t) g];
            std::memcpy(grp_q.data() + g * D, tok_q.data() + t * D, (size_t) D);
            grp_amax[(size_t) g] = tok_amax[(size_t) t];
            grp_xsum[(size_t) g] = tok_xsum[(size_t) t];
        }

        struct fitem {
            const fitq_matrix_desc * fq;
            int64_t                  lb;
            int32_t                  blk_rows;
            int64_t                  g0;
            int64_t                  nt;
            float *                  y;
        };
        std::vector<fitem> fitems;
        for (int64_t e : eorder) {
            const fitq_matrix_desc * fq = mw.gate_up[e].fq;
            const int32_t            br = fq->rows_map != nullptr ? fq->row_block : std::max<int32_t>(fq->rot_out, 16);
            const int64_t            nb = fq->n_out / br;
            const int64_t            g0 = off[(size_t) e];
            const int64_t            nt = cnt[(size_t) e];
            for (int64_t lb = 0; lb < nb; ++lb) {
                fitems.push_back({fq, lb, br, g0, nt, gu.data() + g0 * 2 * F});
            }
        }
        auto run_gu = [&](int64_t i0, int64_t i1) {
            for (int64_t i = i0; i < i1; ++i) {
                const fitem & it = fitems[(size_t) i];
                fitq_run_block_a8(ln, *it.fq, it.lb, it.blk_rows, grp_q.data() + it.g0 * D,
                                  grp_amax.data() + it.g0, grp_xsum.data() + it.g0, it.nt, it.y, 2 * F);
            }
        };
        if (pool != nullptr && pool->size() > 1 && fitems.size() > 1) {
            pool->parallel_for((int64_t) fitems.size(), run_gu, 1);
        } else {
            run_gu(0, (int64_t) fitems.size());
        }
    } else {
        std::vector<float> gx;
        for (int64_t e : eorder) {
            const int64_t g0 = off[(size_t) e];
            const int64_t nt = cnt[(size_t) e];
            gx.resize((size_t) (nt * D));
            for (int64_t r = 0; r < nt; ++r) {
                std::memcpy(gx.data() + r * D, x + order[(size_t) (g0 + r)] * xs, (size_t) D * sizeof(float));
            }
            if (merged) {
                matmul(ln, pool, mw.gate_up[e], gx.data(), D, nt, gu.data() + g0 * 2 * F, 2 * F);
            } else {
                matmul(ln, pool, mw.gate[e], gx.data(), D, nt, gu.data() + g0 * 2 * F, 2 * F);
                matmul(ln, pool, mw.up[e], gx.data(), D, nt, gu.data() + g0 * 2 * F + F, 2 * F);
            }
        }
    }

    // SwiGLU on routed experts
    std::vector<float> act((size_t) (S * F));
    for (int64_t r = 0; r < S; ++r) {
        const float * gt = gu.data() + r * 2 * F;
        float *       a  = act.data() + r * F;
        for (int64_t i = 0; i < F; ++i) {
            a[i] = op_silu(gt[i]) * gt[F + i];
        }
    }

    // Down projection per active expert
    std::vector<float> dn((size_t) (S * D));
    bool               all_down_fitq = !eorder.empty();
    for (int64_t e : eorder) {
        const wmat_view & v = mw.down[e];
        if (v.type != T_FITQ || v.fq == nullptr || v.fq->rot_in <= 1) {
            all_down_fitq = false;
            break;
        }
    }
    if (all_down_fitq) {
        std::vector<int8_t>  dn_q((size_t) (S * F));
        std::vector<float>   dn_amax((size_t) S);
        std::vector<int32_t> dn_xsum((size_t) S);
        // Each down expert has its own in_signs: quantize all active experts' slots in parallel over experts.
        auto quant_dn = [&](int64_t ei0, int64_t ei1) {
            std::vector<float> xrot((size_t) F);
            for (int64_t ei = ei0; ei < ei1; ++ei) {
                const int64_t            e  = eorder[(size_t) ei];
                const fitq_matrix_desc * fq = mw.down[e].fq;
                const int64_t            g0 = off[(size_t) e];
                const int64_t            nt = cnt[(size_t) e];
                for (int64_t r = 0; r < nt; ++r) {
                    const int64_t g = g0 + r;
                    fitq_rotate_in_f32(act.data() + g * F, xrot.data(), F, fq->rot_in, fq->in_signs, fq->in_perm);
                    float amax = 1e-8f;
                    for (int64_t j = 0; j < F; ++j) {
                        const float a = std::fabs(xrot[(size_t) j]);
                        if (a > amax) amax = a;
                    }
                    const float inv  = 127.0f / amax;
                    int8_t *    dst  = dn_q.data() + g * F;
                    int32_t     xsum = 0;
                    for (int64_t j = 0; j < F; ++j) {
                        float v = std::nearbyint(xrot[(size_t) j] * inv);
                        if (v > 127.0f) v = 127.0f;
                        else if (v < -127.0f) v = -127.0f;
                        const int8_t qi = (int8_t) (int32_t) v;
                        dst[j]          = qi;
                        xsum += (int32_t) qi;
                    }
                    dn_amax[(size_t) g] = amax;
                    dn_xsum[(size_t) g] = xsum;
                }
            }
        };
        if (pool != nullptr && pool->size() > 1 && eorder.size() > 1) {
            pool->parallel_for((int64_t) eorder.size(), quant_dn, 1);
        } else {
            quant_dn(0, (int64_t) eorder.size());
        }

        struct ditem {
            const fitq_matrix_desc * fq;
            int64_t                  lb;
            int32_t                  blk_rows;
            int64_t                  g0;
            int64_t                  nt;
        };
        std::vector<ditem> ditems;
        for (int64_t e : eorder) {
            const fitq_matrix_desc * fq = mw.down[e].fq;
            const int32_t            br = fq->rows_map != nullptr ? fq->row_block : std::max<int32_t>(fq->rot_out, 16);
            const int64_t            nb = fq->n_out / br;
            const int64_t            g0 = off[(size_t) e];
            const int64_t            nt = cnt[(size_t) e];
            for (int64_t lb = 0; lb < nb; ++lb) {
                ditems.push_back({fq, lb, br, g0, nt});
            }
        }
        auto run_dn = [&](int64_t i0, int64_t i1) {
            for (int64_t i = i0; i < i1; ++i) {
                const ditem & it = ditems[(size_t) i];
                fitq_run_block_a8(ln, *it.fq, it.lb, it.blk_rows, dn_q.data() + it.g0 * F,
                                  dn_amax.data() + it.g0, dn_xsum.data() + it.g0, it.nt, dn.data() + it.g0 * D, D);
            }
        };
        if (pool != nullptr && pool->size() > 1 && ditems.size() > 1) {
            pool->parallel_for((int64_t) ditems.size(), run_dn, 1);
        } else {
            run_dn(0, (int64_t) ditems.size());
        }
    } else {
        for (int64_t e : eorder) {
            const int64_t g0 = off[(size_t) e];
            const int64_t nt = cnt[(size_t) e];
            matmul(ln, pool, mw.down[e], act.data() + g0 * F, F, nt, dn.data() + g0 * D, D);
        }
    }

    // Shared expert (may be exact BF16 or T_FITQ)
    std::vector<float> shdn, sg;
    if (shared) {
        std::vector<float> sh_gt((size_t) (N * Fs)), sh_up((size_t) (N * Fs));
        matmul(ln, pool, mw.sh_gate, x, xs, N, sh_gt.data(), Fs);
        matmul(ln, pool, mw.sh_up, x, xs, N, sh_up.data(), Fs);
        for (int64_t i = 0; i < N * Fs; ++i) {
            sh_gt[(size_t) i] = op_silu(sh_gt[(size_t) i]) * sh_up[(size_t) i];
        }
        shdn.resize((size_t) (N * D));
        matmul(ln, pool, mw.sh_down, sh_gt.data(), Fs, N, shdn.data(), D);
        if (sgate) {
            sg.resize((size_t) N);
            matmul(ln, pool, mw.sh_gate_inp, x, xs, N, sg.data(), 1);
            for (float & v : sg) {
                v = op_sigmoid(v);
            }
        }
    }

    // Weighted slot sum + gated shared expert
    for (int64_t t = 0; t < N; ++t) {
        float *       o  = out + t * os;
        const float * d0 = dn.data() + pos[(size_t) (t * k_use)] * D;
        const float   w0 = wts[t * k];
        for (int64_t i = 0; i < D; ++i) {
            o[i] = d0[i] * w0;
        }
        for (int j = 1; j < k_use; ++j) {
            const float * dj = dn.data() + pos[(size_t) (t * k_use + j)] * D;
            const float   wj = wts[t * k + j];
            for (int64_t i = 0; i < D; ++i) {
                o[i] = o[i] + dj[i] * wj;
            }
        }
        if (!shared) {
            for (int64_t i = 0; i < D; ++i) {
                o[i] = o[i] + 0.0f;
            }
        } else {
            const float * sh = shdn.data() + t * D;
            const float   gs = sgate ? sg[(size_t) t] : 1.0f;
            for (int64_t i = 0; i < D; ++i) {
                o[i] = o[i] + sh[i] * gs;
            }
        }
    }
}

}  // namespace

void fitq_matmul(const lane & ln, thread_pool * pool, const fitq_matrix_desc & m, const float * x, int64_t xs,
                 int64_t T, float * y, int64_t ys) {
    if (T <= 0 || m.n_out <= 0) {
        return;
    }
    if (m.rot_in <= 1) {
        // Per FITQ 1.0 §9.2, unrotated-input matrices use the FP32 route.
        fitq_matmul_f32(pool, m, x, xs, T, y, ys);
        return;
    }
    std::vector<int8_t>  a_q;
    std::vector<float>   amax_v;
    std::vector<int32_t> xsum_v;
    quant_fitq_a8_rows(x, xs, T, m.n_in, m.rot_in, m.in_signs, m.in_perm, a_q, amax_v, xsum_v, pool);
    fitq_matmul_prequant(ln, pool, m, a_q.data(), amax_v.data(), xsum_v.data(), T, y, ys);
}

void matmul(const lane & ln, thread_pool * pool, const wmat_view & w, const float * x, int64_t xs, int64_t T,
            float * y, int64_t ys) {
    if (T <= 0 || w.n_out <= 0) {
        return;
    }
    if (w.type == T_FITQ) {
        if (w.fq == nullptr) {
            fail("matmul: T_FITQ view has null descriptor");
        }
        fitq_matmul(ln, pool, *w.fq, x, xs, T, y, ys);
        return;
    }
    check_view(w, "matmul");
    if (cpu_repeatable_mode_enabled()) {
        // #2073: cache-off repeatable path uses fresh per-call activation storage (no TLS reuse across calls).
        act_rows fresh_acts;
        fresh_acts.set(ln, exec_format(w.type), x, xs, T, w.n_in, pool);
        run_matrix(ln, pool, w, fresh_acts.rows(), T, y, ys);
        return;
    }
    thread_local act_rows tls;  // the calling thread's (the pool threads read it through acts.rows())
    act_rows &            acts = tls;
    acts.set(ln, exec_format(w.type), x, xs, T, w.n_in, pool);
    run_matrix(ln, pool, w, acts.rows(), T, y, ys);
}

void matmul_prequant(const lane & ln, thread_pool * pool, const wmat_view & w, const act_row * acts, int64_t T,
                     float * y, int64_t ys) {
    if (T <= 0 || w.n_out <= 0) {
        return;
    }
    if (w.type == T_FITQ || acts == nullptr) {
        fail("matmul_prequant: invalid view or null acts");
    }
    check_view(w, "matmul_prequant");
    run_matrix(ln, pool, w, acts, T, y, ys);
}

void moe_ffn(const lane & ln, thread_pool * pool, const moe_weights & mw, const float * x, int64_t xs, int64_t N,
             const int32_t * ids, const float * wts, int k, int k_use, float * out, int64_t os) {
    if (N <= 0) {
        return;
    }
    const int64_t D      = mw.n_embd;
    const int64_t F      = mw.n_ff;
    const int64_t E      = mw.n_expert;
    const bool    merged = mw.gate_up != nullptr;
    if (k <= 0 || k_use <= 0 || k_use > k || D <= 0 || F <= 0 || E <= 0 || mw.down == nullptr ||
        (!merged && (mw.gate == nullptr || mw.up == nullptr))) {
        fail("moe_ffn: the expert weights or the slot counts are incomplete");
    }
    bool any_fitq = (mw.sh_gate.type == T_FITQ || mw.sh_up.type == T_FITQ || mw.sh_down.type == T_FITQ ||
                     mw.sh_gate_inp.type == T_FITQ);
    if (!any_fitq) {
        for (int64_t e = 0; e < E; ++e) {
            if ((merged && mw.gate_up[e].type == T_FITQ) ||
                (!merged && (mw.gate[e].type == T_FITQ || mw.up[e].type == T_FITQ)) ||
                mw.down[e].type == T_FITQ) {
                any_fitq = true;
                break;
            }
        }
    }
    if (any_fitq) {
        moe_ffn_fitq(ln, pool, mw, x, xs, N, ids, wts, k, k_use, out, os);
        return;
    }
    const bool    shared = mw.sh_down.data != nullptr;
    const bool    sgate  = shared && mw.sh_gate_inp.data != nullptr;
    const int64_t Fs     = shared ? mw.n_ff_sh : 0;

    // the inputs: every used expert id in range, every view readable and of the layer's shapes
    for (int64_t t = 0; t < N; ++t) {
        for (int j = 0; j < k_use; ++j) {
            const int32_t e = ids[t * k + j];
            if (e < 0 || e >= E) {
                fail("moe_ffn: expert id " + std::to_string(e) + " is outside 0.." + std::to_string(E - 1));
            }
        }
    }
    auto expect = [&](const wmat_view & v, int64_t n_in, int64_t n_out, const char * what, int64_t e) {
        check_view(v, "moe_ffn");
        if (v.n_in != n_in || v.n_out != n_out) {
            fail(std::string("moe_ffn: ") + what + (e >= 0 ? " of expert " + std::to_string(e) : std::string()) +
                 " is " + std::to_string(v.n_out) + " x " + std::to_string(v.n_in) + ", not " + std::to_string(n_out) +
                 " x " + std::to_string(n_in));
        }
    };
    for (int64_t e = 0; e < E; ++e) {
        if (merged) {
            expect(mw.gate_up[e], D, 2 * F, "gate_up", e);
        } else {
            expect(mw.gate[e], D, F, "gate", e);
            expect(mw.up[e], D, F, "up", e);
        }
        expect(mw.down[e], F, D, "down", e);
    }
    if (shared) {
        if (Fs <= 0) {
            fail("moe_ffn: the shared expert has no width");
        }
        expect(mw.sh_gate, D, Fs, "the shared gate", -1);
        expect(mw.sh_up, D, Fs, "the shared up", -1);
        expect(mw.sh_down, Fs, D, "the shared down", -1);
        if (sgate) {
            expect(mw.sh_gate_inp, D, 1, "the shared expert's gate", -1);
        }
    }

    // the calling thread's buffers; in #2073 repeatable cache-off mode use fresh per-call buffers
    const bool               rep_mode = cpu_repeatable_mode_enabled();
    std::unique_ptr<moe_scratch> fresh_scratch;
    thread_local moe_scratch tls;
    if (rep_mode) {
        fresh_scratch = std::make_unique<moe_scratch>();
    }
    moe_scratch & W = rep_mode ? *fresh_scratch : tls;
    const int64_t S = N * k_use;  // used slots

    // 1. the slots grouped by expert (a counting sort, stable in (token, slot) order)
    W.cnt.assign((size_t) E, 0);
    for (int64_t t = 0; t < N; ++t) {
        for (int j = 0; j < k_use; ++j) {
            ++W.cnt[(size_t) ids[t * k + j]];
        }
    }
    W.off.assign((size_t) E + 1, 0);
    for (int64_t e = 0; e < E; ++e) {
        W.off[(size_t) e + 1] = W.off[(size_t) e] + W.cnt[(size_t) e];
    }
    W.fill.assign(W.off.begin(), W.off.end() - 1);
    W.order.resize((size_t) S);  // grouped index -> token
    W.pos.resize((size_t) S);    // slot t * k_use + j -> grouped index
    for (int64_t t = 0; t < N; ++t) {
        for (int j = 0; j < k_use; ++j) {
            const int64_t g                 = W.fill[(size_t) ids[t * k + j]]++;
            W.order[(size_t) g]             = t;
            W.pos[(size_t) (t * k_use + j)] = g;
        }
    }
    // the experts with tokens, the busiest first (the work items are taken in this order)
    W.eorder.clear();
    for (int64_t e = 0; e < E; ++e) {
        if (W.cnt[(size_t) e] > 0) {
            W.eorder.push_back(e);
        }
    }
    if (!rep_mode) {
        std::stable_sort(W.eorder.begin(), W.eorder.end(),
                         [&](int64_t a, int64_t b) { return W.cnt[(size_t) a] > W.cnt[(size_t) b]; });
    }

    // 2. the input rows in each format the gate/up matrices read, rounded once per token, and in grouped order
    bool need_in[k_act_formats] = {false, false, false, false};
    bool need_dn[k_act_formats] = {false, false, false, false};
    for (int64_t e : W.eorder) {
        if (merged) {
            need_in[(int) exec_format(mw.gate_up[e].type)] = true;
        } else {
            need_in[(int) exec_format(mw.gate[e].type)] = true;
            need_in[(int) exec_format(mw.up[e].type)]   = true;
        }
        need_dn[(int) exec_format(mw.down[e].type)] = true;
    }
    if (shared) {
        need_in[(int) exec_format(mw.sh_gate.type)] = true;
        need_in[(int) exec_format(mw.sh_up.type)]   = true;
        if (sgate) {
            need_in[(int) exec_format(mw.sh_gate_inp.type)] = true;
        }
    }
    for (int f = 1; f < k_act_formats; ++f) {
        if (!need_in[f]) {
            continue;
        }
        W.x_in[f].set(ln, (act_format) f, x, xs, N, D, pool);
        W.grp[f].resize((size_t) S);
        for (int64_t g = 0; g < S; ++g) {
            W.grp[f][(size_t) g] = W.x_in[f].row(W.order[(size_t) g]);
        }
    }
    auto in_rows = [&](const wmat_view & v) { return W.grp[(int) exec_format(v.type)].data(); };

    // 3. gate and up of every expert over its slots; the shared expert's gate and up, and its scalar gate
    W.gu.resize((size_t) (S * 2 * F));
    W.items.clear();
    if (shared) {
        W.shgu.resize((size_t) (N * 2 * Fs));
        push_rows(W.items, &mw.sh_gate, 0, Fs, W.x_in[(int) exec_format(mw.sh_gate.type)].rows(), N, W.shgu.data(),
                  2 * Fs);
        push_rows(W.items, &mw.sh_up, 0, Fs, W.x_in[(int) exec_format(mw.sh_up.type)].rows(), N,
                  W.shgu.data() + Fs, 2 * Fs);
        if (sgate) {
            W.sg.resize((size_t) N);
            push_rows(W.items, &mw.sh_gate_inp, 0, 1, W.x_in[(int) exec_format(mw.sh_gate_inp.type)].rows(), N,
                      W.sg.data(), 1);
        }
    }
    for (int64_t e : W.eorder) {
        const int64_t g0 = W.off[(size_t) e];
        const int64_t nt = W.cnt[(size_t) e];
        float *       y  = W.gu.data() + g0 * 2 * F;
        if (merged) {
            push_rows(W.items, &mw.gate_up[e], 0, 2 * F, in_rows(mw.gate_up[e]) + g0, nt, y, 2 * F);
        } else {
            push_rows(W.items, &mw.gate[e], 0, F, in_rows(mw.gate[e]) + g0, nt, y, 2 * F);
            push_rows(W.items, &mw.up[e], 0, F, in_rows(mw.up[e]) + g0, nt, y + F, 2 * F);
        }
    }
    run_items(ln, pool, W.items);

    // 4. SwiGLU as the reference computes it (silu(gate) * up), of the slots and of the shared expert; then the rows
    //    rounded for the down matrices
    W.act.resize((size_t) (S * F));
    if (shared) {
        W.shact.resize((size_t) (N * Fs));
    }
    auto swiglu = [&](int64_t r0, int64_t r1) {
        for (int64_t r = r0; r < r1; ++r) {
            const bool    sh = r >= S;
            const int64_t w  = sh ? Fs : F;
            const float * gt = sh ? W.shgu.data() + (r - S) * 2 * Fs : W.gu.data() + r * 2 * F;
            float *       a  = sh ? W.shact.data() + (r - S) * Fs : W.act.data() + r * F;
            for (int64_t i = 0; i < w; ++i) {
                a[i] = op_silu(gt[i]) * gt[w + i];
            }
        }
    };
    const int64_t n_sw = S + (shared ? N : 0);
    if (pool != nullptr && pool->size() > 1 && n_sw * F >= 65536) {
        pool->parallel_for(n_sw, swiglu, std::max<int64_t>(1, 8192 / F));
    } else {
        swiglu(0, n_sw);
    }
    for (int f = 1; f < k_act_formats; ++f) {
        if (need_dn[f]) {
            W.a_dn[f].set(ln, (act_format) f, W.act.data(), F, S, F, pool);
        }
    }
    if (shared) {
        W.a_shdn.set(ln, exec_format(mw.sh_down.type), W.shact.data(), Fs, N, Fs, pool);
    }

    // 5. down of every expert over its slots, and the shared expert's
    W.dn.resize((size_t) (S * D));
    W.items.clear();
    if (shared) {
        W.shdn.resize((size_t) (N * D));
        push_rows(W.items, &mw.sh_down, 0, D, W.a_shdn.rows(), N, W.shdn.data(), D);
    }
    for (int64_t e : W.eorder) {
        const int64_t g0 = W.off[(size_t) e];
        push_rows(W.items, &mw.down[e], 0, D, W.a_dn[(int) exec_format(mw.down[e].type)].rows() + g0,
                  W.cnt[(size_t) e], W.dn.data() + g0 * D, D);
    }
    run_items(ln, pool, W.items);

    // 6. per token: each expert's output times its weight, summed in slot order, plus the gated shared expert. Without
    //    a shared expert the reference adds its zero output (0 * sigmoid(0)): + 0.0f, kept for the sign of zeros.
    if (sgate) {
        for (int64_t t = 0; t < N; ++t) {
            W.sg[(size_t) t] = op_sigmoid(W.sg[(size_t) t]);
        }
    }
    auto combine = [&](int64_t t0, int64_t t1) {
        for (int64_t t = t0; t < t1; ++t) {
            float *       o  = out + t * os;
            const float * d0 = W.dn.data() + W.pos[(size_t) (t * k_use)] * D;
            const float   w0 = wts[t * k];
            for (int64_t i = 0; i < D; ++i) {
                o[i] = d0[i] * w0;
            }
            for (int j = 1; j < k_use; ++j) {
                const float * dj = W.dn.data() + W.pos[(size_t) (t * k_use + j)] * D;
                const float   wj = wts[t * k + j];
                for (int64_t i = 0; i < D; ++i) {
                    o[i] = o[i] + dj[i] * wj;
                }
            }
            if (!shared) {
                for (int64_t i = 0; i < D; ++i) {
                    o[i] = o[i] + 0.0f;
                }
            } else {
                const float * sh = W.shdn.data() + t * D;
                const float   gs = sgate ? W.sg[(size_t) t] : 1.0f;
                for (int64_t i = 0; i < D; ++i) {
                    o[i] = o[i] + sh[i] * gs;
                }
            }
        }
    };
    if (pool != nullptr && pool->size() > 1 && N * D * k_use >= 65536) {
        pool->parallel_for(N, combine, std::max<int64_t>(1, 16384 / (D * k_use)));
    } else {
        combine(0, N);
    }
}

}  // namespace cpu
}  // namespace q4
