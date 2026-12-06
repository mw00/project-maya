// Project Maya - qwen4moe
//
// The CPU kernel lane (see q4_cpu.h): the dispatcher (CPUID + XGETBV, MAYA_Q4_CPU_LANE), the activation quantizers,
// the generic kernels of the 17 lane types, the scalar path of the other types, matmul and the MoE FFN.
//
// Specification of the block formats: llama.cpp PR #33626 (commit c1ba741d), MIT, as q4_quant.cpp decodes them. The
// block layouts and the IQ lattice tables come from third_party/ggml/ggml-common.h (MIT, the ggml authors); the code is
// written for this engine.
//
// The generic kernels decode a weight block into integer weights w[], integer multipliers per group of values and FP32
// factors, so that a block's contribution is
//     fd * dx * sum_g mul[g] * (sum_{j in g} w[j] * q[j])  -  fm * dx * sum_s mins[s] * (activation sum of sub-block s)
// with every sum exact in int32 (dx: the activation block's scale, q: its int8 values). The IQ types fold their
// fractions into the integers: IQ3_XXS's (0.5 + s) / 2 is (2 s + 1) / 4, IQ2_*'s (0.5 + s) / 4 is (2 s + 1) / 8, and
// IQ1's grid value + delta (+-1/8) is (8 grid +- 1) / 8, so fd is d, d/4 or d/8 (exact). vec_dot and gemm call the
// same block functions in the same order, which makes a gemm result bit-identical to the vec_dot of its row and token.

#include "q4_cpu.h"

#include "q4_gguf.h"
#include "q4_model.h"
#include "q4_quant.h"
#include "q4_threads.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "../../../third_party/ggml/ggml-common.h"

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
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#else
#define Q4_CPU_X86 0
#endif

// no fused multiply-add: the FP32 steps round as written (the reference's dot product, the bit-identity of gemm and
// vec_dot, the same results on every platform); cmake/qwen4moe.cmake also builds q4_core with -ffp-contract=off
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace q4 {
namespace cpu {

static_assert(wt::F32 == T_F32 && wt::F16 == T_F16 && wt::BF16 == T_BF16 && wt::Q8_0 == T_Q8_0 &&
                  wt::Q5_1 == T_Q5_1 && wt::IQ4_NL == T_IQ4_NL && wt::Q4_K == T_Q4_K && wt::Q5_K == T_Q5_K &&
                  wt::Q6_K == T_Q6_K && wt::IQ4_XS == T_IQ4_XS && wt::IQ3_XXS == T_IQ3_XXS && wt::IQ3_S == T_IQ3_S &&
                  wt::IQ2_XXS == T_IQ2_XXS && wt::IQ2_XS == T_IQ2_XS && wt::IQ2_S == T_IQ2_S &&
                  wt::IQ1_S == T_IQ1_S && wt::IQ1_M == T_IQ1_M && wt::COUNT == T_COUNT,
              "q4_cpu_kernels.h's type ids must equal q4_gguf.h's");

// the block sizes the decoders below read (the offsets are those of q4_quant.cpp's decoders)
static_assert(sizeof(block_q8_0) == 34 && sizeof(block_q5_1) == 24 && sizeof(block_iq4_nl) == 18, "32-blocks");
static_assert(sizeof(block_q4_K) == 144 && sizeof(block_q5_K) == 176 && sizeof(block_q6_K) == 210 &&
                  sizeof(block_iq4_xs) == 136 && sizeof(block_iq3_xxs) == 98 && sizeof(block_iq3_s) == 110 &&
                  sizeof(block_iq2_xxs) == 66 && sizeof(block_iq2_xs) == 74 && sizeof(block_iq2_s) == 82 &&
                  sizeof(block_iq1_s) == 50 && sizeof(block_iq1_m) == 56,
              "256-blocks");

namespace {

// ===============================================================================================================
// CPU features

#if Q4_CPU_X86
void cpuid(uint32_t leaf, uint32_t sub, uint32_t r[4]) {
#if defined(_MSC_VER) && !defined(__clang__)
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
#if defined(_MSC_VER) && !defined(__clang__)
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
        o.w[j]      = kvalues_iq4nl[b[2 + j] & 0x0F];
        o.w[j + 16] = kvalues_iq4nl[b[2 + j] >> 4];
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
            o.w[32 * ib + j]      = kvalues_iq4nl[q[j] & 0xF];
            o.w[32 * ib + 16 + j] = kvalues_iq4nl[q[j] >> 4];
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
            const uint8_t  signs = ksigns_iq2xs[(aux >> (7 * l)) & 127];
            const uint32_t g0    = iq3xxs_grid[b[2 + 8 * ib + 2 * l]];
            const uint32_t g1    = iq3xxs_grid[b[2 + 8 * ib + 2 * l + 1]];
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
                const uint32_t g0 = iq3s_grid[q[2 * l] | ((hb << (8 - 2 * l)) & 256)];
                const uint32_t g1 = iq3s_grid[q[2 * l + 1] | ((hb << (7 - 2 * l)) & 256)];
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
            const uint64_t grid  = iq2xxs_grid[g[l]];
            const uint8_t  signs = ksigns_iq2xs[(aux >> (7 * l)) & 127];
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
            const uint64_t grid  = iq2xs_grid[v & 511];
            const uint8_t  signs = ksigns_iq2xs[v >> 9];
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
            const uint64_t grid = iq2s_grid[idx];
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
            const uint64_t grid = iq1s_grid[b[2 + 4 * ib + l] | (((h >> (3 * l)) & 7) << 8)];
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
            const uint64_t grid = iq1s_grid[idx[l]];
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

void fitq_tile16_generic(const uint8_t * q256, const float * x, int64_t xs, int64_t T, float * acc16) {
    for (int64_t t = 0; t < T; ++t) {
        const float * xt = x + t * xs;
        float *       at = acc16 + t * 16;
        for (int r = 0; r < 16; ++r) {
            const uint8_t * qr = q256 + r * 16;
            float           a  = 0.0f;
            for (int i = 0; i < 16; ++i) {
                a += (float) qr[i] * xt[i];
            }
            at[r] += a;
        }
    }
}

uint32_t fitq_sreg_generic(const uint32_t * w, int code, int s) {
    static constexpr uint32_t k0[4]  = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
    static constexpr uint32_t k1[4]  = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
    static constexpr uint32_t ksy[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
    if (code < 0) {
        return w[s];
    }
    static constexpr int kS_t[7]  = {8, 10, 12, 14, 16, 20, 24};
    static constexpr int W_t[7]   = {16, 20, 24, 28, 32, 40, 48};
    static constexpr int L_t[7]   = {32, 32, 32, 24, 32, 32, 32};
    static constexpr int kSc_t[7] = {0, 0, 0, 6, 8, 8, 8};
    static constexpr int f_t[7]   = {0, 0, 0, 2, 2, 3, 4};
    static constexpr int sc_t[7]  = {0, 0, 0, 1, 1, 4, 4};
    static constexpr int dl_t[7]  = {0, 0, 0, 4, 4, 7, 3};
    const int kSc = kSc_t[code];
    auto win = [&](int nw, int step) -> uint32_t {
        const int e  = (s + 1) * step;
        const int B  = 32 * nw;
        const int b  = ((e - 32) % B + B) % B;
        const int i0 = b >> 5;
        const int r  = b & 31;
        return r == 0 ? w[i0] : ((w[i0] << r) | (w[(i0 + 1) % nw] >> (32 - r)));
    };
    if (kSc == 0) {
        const uint32_t x  = win(W_t[code], kS_t[code]);
        const uint32_t r1 = x * ksy[s & 3];
        return (r1 & 0x87878787u) * 0x11u + r1;
    }
    const int      wc = 2 * kSc;
    uint32_t       x  = win(wc, kSc);
    if (L_t[code] < 32) {
        x &= (1u << L_t[code]) - 1u;
    }
    const uint32_t A  = x * k0[s & 3];
    uint32_t       cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
    if (code != 3) {
        const uint32_t B = x * k1[s & 3];
        cv += B & 0x0F0F0F0Fu;
    }
    uint32_t fv = 0u;
    const int f = f_t[code];
    if (f == 2) {
        const uint32_t wf = w[wc + (s >> 2)];
        const int      sh = 2 * (s & 3);
        fv                = (wf >> sh) & 0x03030303u;
    } else if (f == 4) {
        const uint32_t wf = w[wc + (s >> 1)];
        fv                = (s & 1) ? ((wf >> 4) & 0x0F0F0F0Fu) : (wf & 0x0F0F0F0Fu);
    } else {
        const int      g  = s >> 3;
        const int      m  = s & 7;
        const uint32_t u0 = w[wc + 3 * g];
        const uint32_t u1 = w[wc + 3 * g + 1];
        const uint32_t u2 = w[wc + 3 * g + 2];
        fv = m == 0 ? (u0 & 0x07070707u)
           : m == 1 ? ((u0 >> 3) & 0x07070707u)
           : m == 2 ? (u1 & 0x07070707u)
           : m == 3 ? ((u1 >> 3) & 0x07070707u)
           : m == 4 ? (u2 & 0x07070707u)
           : m == 5 ? ((u2 >> 3) & 0x07070707u)
           : m == 6 ? (((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u))
                    : (((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u));
    }
    return (uint32_t) sc_t[code] * cv + (uint32_t) dl_t[code] * fv;
}

void fitq_imma_slab_generic(const uint32_t * slab, int code, int K, const int8_t * xq, int T, int32_t * acc_out,
                            int row_half) {
    static constexpr int W_t[7] = {16, 20, 24, 28, 32, 40, 48};
    const int            W      = (code >= 0 && code < 7) ? W_t[code] : 64;
    const int            WCH    = W / 4;
    const int            kt_tot = K / 64;
    const int            g0     = (row_half == 1) ? 4 : 0;
    const int            g1     = (row_half == 0) ? 4 : 8;
    for (int t = 0; t < T; ++t) {
        std::memset(acc_out + (size_t) t * 128u + (size_t) g0 * 16u, 0, (size_t) (g1 - g0) * 16u * sizeof(int32_t));
    }
    uint32_t w[64];
    for (int kt = 0; kt < kt_tot; ++kt) {
        const uint32_t * wt = slab + (size_t) kt * (size_t) WCH * 128u;
        for (int g = g0; g < g1; ++g) {
            for (int tb = 0; tb < 4; ++tb) {
                const int lane = 4 * g + tb;
                for (int c = 0; c < WCH; ++c) {
                    const uint32_t * p = wt + (size_t) (c * 32 + lane) * 4u;
                    w[4 * c + 0]       = p[0];
                    w[4 * c + 1]       = p[1];
                    w[4 * c + 2]       = p[2];
                    w[4 * c + 3]       = p[3];
                }
                const int col0 = kt * 64 + tb * 16;
                for (int r = 0; r < 16; ++r) {
                    uint8_t row16[16];
                    for (int p = 0; p < 4; ++p) {
                        const uint32_t q = fitq_sreg_generic(w, code, 4 * r + p);
                        row16[4 * p + 0] = (uint8_t) (q & 255u);
                        row16[4 * p + 1] = (uint8_t) ((q >> 8) & 255u);
                        row16[4 * p + 2] = (uint8_t) ((q >> 16) & 255u);
                        row16[4 * p + 3] = (uint8_t) ((q >> 24) & 255u);
                    }
                    const int row = g * 16 + r;
                    for (int t = 0; t < T; ++t) {
                        const int8_t * xp = xq + (size_t) t * (size_t) K + col0;
                        int32_t        s  = 0;
                        for (int i = 0; i < 16; ++i) {
                            s += (int32_t) row16[i] * (int32_t) xp[i];
                        }
                        acc_out[t * 128 + row] += s;
                    }
                }
            }
        }
    }
}

void fill_generic(kernel_table & t) {
    t = kernel_table{};
    t.type[wt::F32]  = {fdot<0>, fgemm<0>};
    t.type[wt::F16]  = {fdot<1>, fgemm<1>};
    t.type[wt::BF16] = {fdot<2>, fgemm<2>};

    t.type[wt::Q8_0]   = {gdot32<dec32_q8_0, 34, false>, ggemm32<dec32_q8_0, 34, false>};
    t.type[wt::Q5_1]   = {gdot32<dec32_q5_1, 24, true>, ggemm32<dec32_q5_1, 24, true>};
    t.type[wt::IQ4_NL] = {gdot32<dec32_iq4_nl, 18, false>, ggemm32<dec32_iq4_nl, 18, false>};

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
    t.fitq_tile16                     = fitq_tile16_generic;
    t.fitq_imma_slab                  = fitq_imma_slab_generic;
}

const uint32_t k_lane_types[] = {wt::F32,    wt::F16,    wt::BF16,    wt::Q8_0,   wt::Q5_1,    wt::IQ4_NL,
                                 wt::Q4_K,   wt::Q5_K,   wt::Q6_K,    wt::IQ4_XS, wt::IQ3_XXS, wt::IQ3_S,
                                 wt::IQ2_XXS, wt::IQ2_XS, wt::IQ2_S, wt::IQ1_S,  wt::IQ1_M};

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
    if (isa_t.fitq_tile16 != nullptr) {
        L.k.fitq_tile16 = isa_t.fitq_tile16;
    }
    if (isa_t.fitq_imma_slab != nullptr) {
        L.k.fitq_imma_slab = isa_t.fitq_imma_slab;
    }
    if (isa_t.fitq_rot_quant != nullptr) {
        L.k.fitq_rot_quant = isa_t.fitq_rot_quant;
    }
    if (isa_t.fitq_swiglu_rot_quant != nullptr) {
        L.k.fitq_swiglu_rot_quant = isa_t.fitq_swiglu_rot_quant;
    }
    if (isa_t.fitq_imma_finish != nullptr) {
        L.k.fitq_imma_finish = isa_t.fitq_imma_finish;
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

constexpr int64_t k_rows_per_item = 16;  // weight rows per work item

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
    const int64_t min_chunk = std::max<int64_t>(1, (int64_t) 65536 / std::max<int64_t>(1, work));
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
            if (t.n_dims >= 2 && !has_kernels(t.type) &&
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
        case wt::Q8_0:
        case wt::Q5_1:
        case wt::IQ4_NL:
            return act_format::q8_32;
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

void matmul(const lane & ln, thread_pool * pool, const wmat_view & w, const float * x, int64_t xs, int64_t T,
            float * y, int64_t ys) {
    if (T <= 0 || w.n_out <= 0) {
        return;
    }
    check_view(w, "matmul");
    thread_local act_rows tls;  // the calling thread's (the pool threads read it through acts.rows())
    act_rows &            acts = tls;
    acts.set(ln, exec_format(w.type), x, xs, T, w.n_in, pool);
    run_matrix(ln, pool, w, acts.rows(), T, y, ys);
}

void moe_ffn(const lane & ln, thread_pool * pool, const moe_weights & mw, const float * x, int64_t xs, int64_t N,
             const int32_t * ids, const float * wts, int k, int k_use, float * out, int64_t os) {
    if (N <= 0) {
        return;
    }
    const int64_t D = mw.n_embd, F = mw.n_ff, E = mw.n_expert;
    const bool    merged = mw.gate_up != nullptr;
    if (k <= 0 || k_use <= 0 || k_use > k || D <= 0 || F <= 0 || E <= 0 || mw.down == nullptr ||
        (!merged && (mw.gate == nullptr || mw.up == nullptr))) {
        fail("moe_ffn: the expert weights or the slot counts are incomplete");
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

    // the calling thread's buffers; the work items and lambdas below reach them through this reference (a lambda run
    // by a pool thread that named the thread_local itself would get that thread's own, empty, copy)
    thread_local moe_scratch tls;
    moe_scratch &            W = tls;
    const int64_t            S = N * k_use;  // used slots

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
    std::stable_sort(W.eorder.begin(), W.eorder.end(),
                     [&](int64_t a, int64_t b) { return W.cnt[(size_t) a] > W.cnt[(size_t) b]; });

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
