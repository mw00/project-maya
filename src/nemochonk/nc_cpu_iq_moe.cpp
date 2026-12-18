// Project Maya - nemochonk
//
// Runtime-dispatched CPU IQ / K-quant MoE lane (AVX2+FMA with portable scalar fallback).
// Uses block-32 INT8 activation quantization (matching the GPU dp4a kernels) with per-16-element
// sums for Q2_K/Q4_K min terms, processes up to 4 tokens per weight-row read, and skips all-zero
// 256-value hidden blocks in down-projection after clamped_relu2.
#include "nc_cpu_iq_moe.h"
#include "nc_gguf.h"
#include "nc_quant.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "../../third_party/ggml/ggml-common.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__SYCL_DEVICE_ONLY__)
#define NC_IQ_CPU_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

#if defined(NC_IQ_CPU_X86) && (defined(__GNUC__) || defined(__clang__))
#define NC_IQ_AVX2 __attribute__((target("avx2,fma,f16c")))
#else
#define NC_IQ_AVX2
#endif

namespace nc {
namespace {

inline uint16_t le16(const uint8_t * p) { return (uint16_t) ((uint16_t) p[0] | ((uint16_t) p[1] << 8)); }
inline uint32_t le32(const uint8_t * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

inline float clamped_relu2_f32(float v) {
    if (v <= 0.0f) { return 0.0f; }
    if (v >= 160.0f) { return 256.0f; }
    const float t = 16.0f * std::tanh(v * 0.0625f);
    return t * t;
}

// Block-32 INT8 activation buffer layout for k elements (k % 256 == 0, nb = k / 256 super-blocks):
//   [0, k)                                  int8_t  q[k]
//   [k, k + (k/32)*4)                       float   d32[k/32]
//   [k + (k/32)*4, k + (k/32)*4 + (k/16)*2) int16_t s16[k/16] (sum of each 16-elem half-block)
//   [...+ (k/16)*2, ... + (k/256))          uint8_t nz256[k/256] (1 if any d32 in super-block != 0)
// Padded to 64-byte cache-line boundary.
inline size_t iq_act_bytes(int k) {
    const size_t q_b  = (size_t) k;
    const size_t d_b  = (size_t) (k >> 5) * sizeof(float);
    const size_t s_b  = (size_t) (k >> 4) * sizeof(int16_t);
    const size_t nz_b = (size_t) (k >> 8);
    return (q_b + d_b + s_b + nz_b + 63u) & ~size_t(63u);
}

struct IqActView {
    const int8_t *  q;
    const float *   d32;
    const int16_t * s16;
    const uint8_t * nz256;
};

inline IqActView act_view(const uint8_t * buf, int k) {
    const size_t q_b = (size_t) k;
    const size_t d_b = (size_t) (k >> 5) * sizeof(float);
    const size_t s_b = (size_t) (k >> 4) * sizeof(int16_t);
    return {
        reinterpret_cast<const int8_t *>(buf),
        reinterpret_cast<const float *>(buf + q_b),
        reinterpret_cast<const int16_t *>(buf + q_b + d_b),
        buf + q_b + d_b + s_b,
    };
}

void quant_act_scalar(const float * x, int k, uint8_t * dst) {
    const int nb32 = k >> 5;
    const int nb256 = k >> 8;
    int8_t *  q   = reinterpret_cast<int8_t *>(dst);
    float *   d32 = reinterpret_cast<float *>(dst + (size_t) k);
    int16_t * s16 = reinterpret_cast<int16_t *>(dst + (size_t) k + (size_t) nb32 * sizeof(float));
    uint8_t * nz  = dst + (size_t) k + (size_t) nb32 * sizeof(float) + (size_t) (k >> 4) * sizeof(int16_t);
    std::memset(nz, 0, (size_t) nb256);
    for (int b = 0; b < nb32; ++b) {
        const float * xb = x + (size_t) b * 32u;
        float am = 0.0f;
        for (int j = 0; j < 32; ++j) {
            const float a = std::fabs(xb[j]);
            if (a > am) { am = a; }
        }
        const float sc = am * (1.0f / 127.0f);
        d32[b] = sc;
        int8_t * qb = q + (size_t) b * 32u;
        if (am > 0.0f) {
            nz[b >> 3] = 1u;
            const float inv = 127.0f / am;
            int32_t s0 = 0, s1 = 0;
            for (int j = 0; j < 16; ++j) {
                int q0 = (int) std::lrintf(xb[j] * inv);
                int q1 = (int) std::lrintf(xb[16 + j] * inv);
                if (q0 > 127) { q0 = 127; } else if (q0 < -127) { q0 = -127; }
                if (q1 > 127) { q1 = 127; } else if (q1 < -127) { q1 = -127; }
                qb[j]      = (int8_t) q0;
                qb[16 + j] = (int8_t) q1;
                s0 += q0;
                s1 += q1;
            }
            s16[2 * b]     = (int16_t) s0;
            s16[2 * b + 1] = (int16_t) s1;
        } else {
            std::memset(qb, 0, 32);
            s16[2 * b]     = 0;
            s16[2 * b + 1] = 0;
        }
    }
}

// ================================================================================================
// Portable scalar path (works on any CPU architecture / compiler)
// ================================================================================================

void rows_scalar(uint32_t type, const uint8_t * w, size_t rb, int k, int r0, int r1,
                 const uint8_t * const * acts, int n, float * const * ys, bool check_nz) {
    float buf[256];
    const int nb256 = k >> 8;
    const size_t blk_b = (type == T_MXFP4) ? (8u * 17u) : (size_t) get_type_info(type)->bytes;
    for (int i0 = 0; i0 < n; i0 += 4) {
        const int c = std::min(4, n - i0);
        IqActView av[4];
        for (int i = 0; i < c; ++i) { av[i] = act_view(acts[i0 + i], k); }
        for (int r = r0; r < r1; ++r) {
            const uint8_t * rp = w + (size_t) r * rb;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (int sb = 0; sb < nb256; ++sb) {
                if (check_nz) {
                    bool any = false;
                    for (int i = 0; i < c; ++i) { if (av[i].nz256[sb]) { any = true; break; } }
                    if (!any) { continue; }
                }
                dequantize_row(type, rp + (size_t) sb * blk_b, buf, 256);
                for (int ib = 0; ib < 8; ++ib) {
                    const float * wb = buf + ib * 32;
                    const int bi = sb * 8 + ib;
                    for (int i = 0; i < c; ++i) {
                        const float dx = av[i].d32[bi];
                        if (dx == 0.0f) { continue; }
                        const int8_t * qb = av[i].q + (size_t) bi * 32u;
                        float s = 0.0f;
                        for (int j = 0; j < 32; ++j) { s += wb[j] * (float) qb[j]; }
                        acc[i] += s * dx;
                    }
                }
            }
            for (int i = 0; i < c; ++i) { ys[i0 + i][r - r0] = acc[i]; }
        }
    }
}

// ================================================================================================
// Runtime-dispatched x86_64 AVX2 + FMA + F16C path
// ================================================================================================

#if defined(NC_IQ_CPU_X86)

bool cpu_has_avx2_fma_f16c() {
    static const bool has = []() -> bool {
        unsigned r[4] = {0, 0, 0, 0};
        auto cpuid = [&](unsigned leaf, unsigned sub) {
#if defined(_MSC_VER)
            int x[4];
            __cpuidex(x, (int) leaf, (int) sub);
            for (int i = 0; i < 4; ++i) { r[i] = (unsigned) x[i]; }
#else
            __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
        };
        cpuid(0, 0);
        if (r[0] < 7u) { return false; }
        cpuid(1, 0);
        if (!((r[2] >> 27) & 1u) || !((r[2] >> 28) & 1u)) { return false; }
        const bool fma  = ((r[2] >> 12) & 1u) != 0u;
        const bool f16c = ((r[2] >> 29) & 1u) != 0u;
#if defined(_MSC_VER)
        const unsigned long long xcr0 = _xgetbv(0);
#else
        unsigned lo = 0, hi = 0;
        __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
        const unsigned long long xcr0 = ((unsigned long long) hi << 32) | lo;
#endif
        if ((xcr0 & 0x6ull) != 0x6ull) { return false; }
        cpuid(7, 0);
        const bool avx2 = ((r[1] >> 5) & 1u) != 0u;
        return avx2 && fma && f16c;
    }();
    return has;
}

NC_IQ_AVX2 inline __m256i ld256(const void * p) { return _mm256_loadu_si256(static_cast<const __m256i *>(p)); }
NC_IQ_AVX2 inline __m128i ld128(const void * p) { return _mm_loadu_si128(static_cast<const __m128i *>(p)); }

NC_IQ_AVX2 inline __m256i hsum8x8(const __m256i * v) {
    const __m256i a  = _mm256_hadd_epi32(v[0], v[1]);
    const __m256i b  = _mm256_hadd_epi32(v[2], v[3]);
    const __m256i c  = _mm256_hadd_epi32(v[4], v[5]);
    const __m256i d  = _mm256_hadd_epi32(v[6], v[7]);
    const __m256i ab = _mm256_hadd_epi32(a, b);
    const __m256i cd = _mm256_hadd_epi32(c, d);
    return _mm256_add_epi32(_mm256_permute2x128_si256(ab, cd, 0x20), _mm256_permute2x128_si256(ab, cd, 0x31));
}

NC_IQ_AVX2 inline float hsum_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s  = _mm_add_ps(lo, hi);
    s         = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s         = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

NC_IQ_AVX2 inline __m256i bits_to_mask_avx2(uint32_t bits) {
    const __m256i shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bit = _mm256_set1_epi64x((long long) 0x8040201008040201ULL);
    const __m256i v   = _mm256_shuffle_epi8(_mm256_set1_epi32((int) bits), shuf);
    return _mm256_cmpeq_epi8(_mm256_and_si256(v, bit), bit);
}

// Convert mask (0xFF = negative, 0x00 = positive) to sign vector (-1 where negative, +1 where positive) for _mm256_sign_epi8.
NC_IQ_AVX2 inline __m256i sign_op_avx2(__m256i neg_mask) {
    return _mm256_or_si256(neg_mask, _mm256_set1_epi8(1));
}

NC_IQ_AVX2 inline __m256i mul2_avx2(int lo, int hi) {
    return _mm256_set_m128i(_mm_set1_epi16((short) hi), _mm_set1_epi16((short) lo));
}

NC_IQ_AVX2 inline float f16_avx2(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
}

NC_IQ_AVX2 inline __m256i nibbles32_avx2(const uint8_t * p) {
    const __m128i x  = ld128(p);
    const __m128i lo = _mm_and_si128(x, _mm_set1_epi8(0x0F));
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(x, 4), _mm_set1_epi8(0x0F));
    return _mm256_set_m128i(hi, lo);
}

// Decoded 256-value super-block for AVX2 block-32 dot products.
struct Dec256Avx2 {
    __m256i u[8];   // |w| unsigned int8 (or raw unsigned w when !SGN)
    __m256i s[8];   // sign vector for _mm256_sign_epi8 (when SGN)
    __m256i m[8];   // int16 sub-scale per 16-elem half (for vpmaddwd)
    float   fd;     // super-block scale
    float   fm;     // super-block min scale (when MINS)
    int16_t mn[16]; // 16-elem min multipliers (when MINS)
};

struct AvxIq2Xxs {
    static constexpr int  B = 66;
    static constexpr bool SGN = true, MINS = false;
    static NC_IQ_AVX2 void decode(const uint8_t * b, Dec256Avx2 & o) {
        o.fd = f16_avx2(le16(b)) * 0.125f;
        o.fm = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const uint8_t * g   = b + 2 + 8 * j;
            const uint32_t  aux = le32(g + 4);
            o.u[j] = _mm256_setr_epi64x((long long) iq2xxs_grid[g[0]], (long long) iq2xxs_grid[g[1]],
                                        (long long) iq2xxs_grid[g[2]], (long long) iq2xxs_grid[g[3]]);
            o.s[j] = sign_op_avx2(_mm256_setr_epi64x(
                (long long) kmask_iq2xs_64(aux & 127u), (long long) kmask_iq2xs_64((aux >> 7) & 127u),
                (long long) kmask_iq2xs_64((aux >> 14) & 127u), (long long) kmask_iq2xs_64((aux >> 21) & 127u)));
            o.m[j] = _mm256_set1_epi16((short) (2 * (int) (aux >> 28) + 1));
        }
    }
    static inline uint64_t kmask_iq2xs_64(uint32_t idx) { return ksigns_iq2xs_64[idx]; }
    static const uint64_t ksigns_iq2xs_64[128];
};

// Precomputed 64-bit byte-sign masks for ksigns_iq2xs (0xFF where negative, 0x00 where positive).
static constexpr uint64_t expand_sign8_to_u64(uint8_t s) {
    uint64_t r = 0;
    for (int i = 0; i < 8; ++i) {
        if ((s >> i) & 1u) { r |= (uint64_t) 0xFFu << (8 * i); }
    }
    return r;
}

const uint64_t AvxIq2Xxs::ksigns_iq2xs_64[128] = {
    expand_sign8_to_u64(0),   expand_sign8_to_u64(129), expand_sign8_to_u64(130), expand_sign8_to_u64(3),
    expand_sign8_to_u64(132), expand_sign8_to_u64(5),   expand_sign8_to_u64(6),   expand_sign8_to_u64(135),
    expand_sign8_to_u64(136), expand_sign8_to_u64(9),   expand_sign8_to_u64(10),  expand_sign8_to_u64(139),
    expand_sign8_to_u64(12),  expand_sign8_to_u64(141), expand_sign8_to_u64(142), expand_sign8_to_u64(15),
    expand_sign8_to_u64(144), expand_sign8_to_u64(17),  expand_sign8_to_u64(18),  expand_sign8_to_u64(147),
    expand_sign8_to_u64(20),  expand_sign8_to_u64(149), expand_sign8_to_u64(150), expand_sign8_to_u64(23),
    expand_sign8_to_u64(24),  expand_sign8_to_u64(153), expand_sign8_to_u64(154), expand_sign8_to_u64(27),
    expand_sign8_to_u64(156), expand_sign8_to_u64(29),  expand_sign8_to_u64(30),  expand_sign8_to_u64(159),
    expand_sign8_to_u64(160), expand_sign8_to_u64(33),  expand_sign8_to_u64(34),  expand_sign8_to_u64(163),
    expand_sign8_to_u64(36),  expand_sign8_to_u64(165), expand_sign8_to_u64(166), expand_sign8_to_u64(39),
    expand_sign8_to_u64(40),  expand_sign8_to_u64(169), expand_sign8_to_u64(170), expand_sign8_to_u64(43),
    expand_sign8_to_u64(172), expand_sign8_to_u64(45),  expand_sign8_to_u64(46),  expand_sign8_to_u64(175),
    expand_sign8_to_u64(48),  expand_sign8_to_u64(177), expand_sign8_to_u64(178), expand_sign8_to_u64(51),
    expand_sign8_to_u64(180), expand_sign8_to_u64(53),  expand_sign8_to_u64(54),  expand_sign8_to_u64(183),
    expand_sign8_to_u64(184), expand_sign8_to_u64(57),  expand_sign8_to_u64(58),  expand_sign8_to_u64(187),
    expand_sign8_to_u64(60),  expand_sign8_to_u64(189), expand_sign8_to_u64(190), expand_sign8_to_u64(63),
    expand_sign8_to_u64(192), expand_sign8_to_u64(65),  expand_sign8_to_u64(66),  expand_sign8_to_u64(195),
    expand_sign8_to_u64(68),  expand_sign8_to_u64(197), expand_sign8_to_u64(198), expand_sign8_to_u64(71),
    expand_sign8_to_u64(72),  expand_sign8_to_u64(201), expand_sign8_to_u64(202), expand_sign8_to_u64(75),
    expand_sign8_to_u64(204), expand_sign8_to_u64(77),  expand_sign8_to_u64(78),  expand_sign8_to_u64(207),
    expand_sign8_to_u64(80),  expand_sign8_to_u64(209), expand_sign8_to_u64(210), expand_sign8_to_u64(83),
    expand_sign8_to_u64(212), expand_sign8_to_u64(85),  expand_sign8_to_u64(86),  expand_sign8_to_u64(215),
    expand_sign8_to_u64(216), expand_sign8_to_u64(89),  expand_sign8_to_u64(90),  expand_sign8_to_u64(219),
    expand_sign8_to_u64(92),  expand_sign8_to_u64(221), expand_sign8_to_u64(222), expand_sign8_to_u64(95),
    expand_sign8_to_u64(96),  expand_sign8_to_u64(225), expand_sign8_to_u64(226), expand_sign8_to_u64(99),
    expand_sign8_to_u64(228), expand_sign8_to_u64(101), expand_sign8_to_u64(102), expand_sign8_to_u64(231),
    expand_sign8_to_u64(232), expand_sign8_to_u64(105), expand_sign8_to_u64(106), expand_sign8_to_u64(235),
    expand_sign8_to_u64(108), expand_sign8_to_u64(237), expand_sign8_to_u64(238), expand_sign8_to_u64(111),
    expand_sign8_to_u64(240), expand_sign8_to_u64(113), expand_sign8_to_u64(114), expand_sign8_to_u64(243),
    expand_sign8_to_u64(116), expand_sign8_to_u64(245), expand_sign8_to_u64(246), expand_sign8_to_u64(119),
    expand_sign8_to_u64(120), expand_sign8_to_u64(249), expand_sign8_to_u64(250), expand_sign8_to_u64(123),
    expand_sign8_to_u64(252), expand_sign8_to_u64(125), expand_sign8_to_u64(126), expand_sign8_to_u64(255),
};

struct AvxIq2Xs {
    static constexpr int  B = 74;
    static constexpr bool SGN = true, MINS = false;
    static NC_IQ_AVX2 void decode(const uint8_t * b, Dec256Avx2 & o) {
        o.fd = f16_avx2(le16(b)) * 0.125f;
        o.fm = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const uint8_t * v = b + 2 + 8 * j;
            const int v0 = le16(v), v1 = le16(v + 2), v2 = le16(v + 4), v3 = le16(v + 6);
            o.u[j] = _mm256_setr_epi64x((long long) iq2xs_grid[v0 & 511], (long long) iq2xs_grid[v1 & 511],
                                        (long long) iq2xs_grid[v2 & 511], (long long) iq2xs_grid[v3 & 511]);
            o.s[j] = sign_op_avx2(_mm256_setr_epi64x(
                (long long) AvxIq2Xxs::ksigns_iq2xs_64[v0 >> 9], (long long) AvxIq2Xxs::ksigns_iq2xs_64[v1 >> 9],
                (long long) AvxIq2Xxs::ksigns_iq2xs_64[v2 >> 9], (long long) AvxIq2Xxs::ksigns_iq2xs_64[v3 >> 9]));
            const int sc = b[66 + j];
            o.m[j] = mul2_avx2(2 * (sc & 15) + 1, 2 * (sc >> 4) + 1);
        }
    }
};

struct AvxIq2S {
    static constexpr int  B = 82;
    static constexpr bool SGN = true, MINS = false;
    static NC_IQ_AVX2 void decode(const uint8_t * b, Dec256Avx2 & o) {
        o.fd = f16_avx2(le16(b)) * 0.125f;
        o.fm = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const uint8_t * qs = b + 2 + 4 * j;
            const int qh = b[66 + j];
            o.u[j] = _mm256_setr_epi64x(
                (long long) iq2s_grid[qs[0] | ((qh << 8) & 0x300)],
                (long long) iq2s_grid[qs[1] | ((qh << 6) & 0x300)],
                (long long) iq2s_grid[qs[2] | ((qh << 4) & 0x300)],
                (long long) iq2s_grid[qs[3] | ((qh << 2) & 0x300)]);
            o.s[j] = sign_op_avx2(bits_to_mask_avx2(le32(b + 34 + 4 * j)));
            const int sc = b[74 + j];
            o.m[j] = mul2_avx2(2 * (sc & 15) + 1, 2 * (sc >> 4) + 1);
        }
    }
};

struct AvxIq3Xxs {
    static constexpr int  B = 98;
    static constexpr bool SGN = true, MINS = false;
    static NC_IQ_AVX2 void decode(const uint8_t * b, Dec256Avx2 & o) {
        o.fd = f16_avx2(le16(b)) * 0.25f;
        o.fm = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const uint8_t * q   = b + 2 + 8 * j;
            const uint32_t  aux = le32(b + 66 + 4 * j);
            o.u[j] = _mm256_setr_epi32(
                (int) iq3xxs_grid[q[0]], (int) iq3xxs_grid[q[1]], (int) iq3xxs_grid[q[2]], (int) iq3xxs_grid[q[3]],
                (int) iq3xxs_grid[q[4]], (int) iq3xxs_grid[q[5]], (int) iq3xxs_grid[q[6]], (int) iq3xxs_grid[q[7]]);
            o.s[j] = sign_op_avx2(_mm256_setr_epi64x(
                (long long) AvxIq2Xxs::ksigns_iq2xs_64[aux & 127u],
                (long long) AvxIq2Xxs::ksigns_iq2xs_64[(aux >> 7) & 127u],
                (long long) AvxIq2Xxs::ksigns_iq2xs_64[(aux >> 14) & 127u],
                (long long) AvxIq2Xxs::ksigns_iq2xs_64[(aux >> 21) & 127u]));
            o.m[j] = _mm256_set1_epi16((short) (2 * (int) (aux >> 28) + 1));
        }
    }
};

struct AvxIq3S {
    static constexpr int  B = 110;
    static constexpr bool SGN = true, MINS = false;
    static NC_IQ_AVX2 void decode(const uint8_t * b, Dec256Avx2 & o) {
        o.fd = f16_avx2(le16(b));
        o.fm = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const uint8_t * q  = b + 2 + 8 * j;
            const int       hb = b[66 + j];
            const int       sc = b[106 + (j >> 1)];
            const int       s4 = (j & 1) ? (sc >> 4) : (sc & 15);
            o.u[j] = _mm256_setr_epi32(
                (int) iq3s_grid[q[0] | ((hb << 8) & 256)], (int) iq3s_grid[q[1] | ((hb << 7) & 256)],
                (int) iq3s_grid[q[2] | ((hb << 6) & 256)], (int) iq3s_grid[q[3] | ((hb << 5) & 256)],
                (int) iq3s_grid[q[4] | ((hb << 4) & 256)], (int) iq3s_grid[q[5] | ((hb << 3) & 256)],
                (int) iq3s_grid[q[6] | ((hb << 2) & 256)], (int) iq3s_grid[q[7] | ((hb << 1) & 256)]);
            o.s[j] = sign_op_avx2(bits_to_mask_avx2(le32(b + 74 + 4 * j)));
            o.m[j] = _mm256_set1_epi16((short) (1 + 2 * s4));
        }
    }
};

struct AvxIq4Xs {
    static constexpr int  B = 136;
    static constexpr bool SGN = true, MINS = false;
    static NC_IQ_AVX2 void decode(const uint8_t * b, Dec256Avx2 & o) {
        o.fd = f16_avx2(le16(b));
        o.fm = 0.0f;
        const uint16_t shi = le16(b + 2);
        const __m256i  lut = _mm256_broadcastsi128_si256(ld128(kvalues_iq4nl));
        for (int j = 0; j < 8; ++j) {
            const int ls = ((b[4 + (j >> 1)] >> (4 * (j & 1))) & 15) | (((shi >> (2 * j)) & 3) << 4);
            const __m256i w = _mm256_shuffle_epi8(lut, nibbles32_avx2(b + 8 + 16 * j));
            o.u[j] = _mm256_abs_epi8(w);
            o.s[j] = w;
            o.m[j] = _mm256_set1_epi16((short) (ls - 32));
        }
    }
};

struct AvxQ6K {
    static constexpr int  B = 210;
    static constexpr bool SGN = true, MINS = false;
    static NC_IQ_AVX2 void decode(const uint8_t * b, Dec256Avx2 & o) {
        o.fd = f16_avx2(le16(b + 208));
        o.fm = 0.0f;
        const __m256i m4   = _mm256_set1_epi8(0x0F);
        const __m256i m2   = _mm256_set1_epi8(0x03);
        const __m256i c32  = _mm256_set1_epi8(32);
        for (int hf = 0; hf < 2; ++hf) {
            const __m256i ql0 = ld256(b + 64 * hf);
            const __m256i ql1 = ld256(b + 64 * hf + 32);
            const __m256i qh  = ld256(b + 128 + 32 * hf);
            const int8_t * sc = reinterpret_cast<const int8_t *>(b + 192 + 8 * hf);
            const __m256i w0 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql0, m4),
                               _mm256_slli_epi16(_mm256_and_si256(qh, m2), 4)), c32);
            const __m256i w1 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(ql1, m4),
                               _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m2), 4)), c32);
            const __m256i w2 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                               _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m2), 4)), c32);
            const __m256i w3 = _mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
                               _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m2), 4)), c32);
            const __m256i ws[4] = {w0, w1, w2, w3};
            for (int qt = 0; qt < 4; ++qt) {
                const int j = 4 * hf + qt;
                o.u[j] = _mm256_abs_epi8(ws[qt]);
                o.s[j] = ws[qt];
                o.m[j] = mul2_avx2(sc[2 * qt], sc[2 * qt + 1]);
            }
        }
    }
};

template <class T>
NC_IQ_AVX2 void rows_avx2_t(const uint8_t * w, size_t rb, int k, int r0, int r1,
                            const uint8_t * const * acts, int n, float * const * ys, bool check_nz) {
    const int nb256 = k >> 8;
    Dec256Avx2 o;
    for (int i0 = 0; i0 < n; i0 += 4) {
        const int c = std::min(4, n - i0);
        IqActView av[4];
        for (int i = 0; i < c; ++i) { av[i] = act_view(acts[i0 + i], k); }
        for (int r = r0; r < r1; ++r) {
            const uint8_t * rp = w + (size_t) r * rb;
            __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
            for (int sb = 0; sb < nb256; ++sb) {
                if (check_nz) {
                    bool any = false;
                    for (int i = 0; i < c; ++i) { if (av[i].nz256[sb]) { any = true; break; } }
                    if (!any) { continue; }
                }
                T::decode(rp + (size_t) sb * (size_t) T::B, o);
                const __m256 vfd = _mm256_set1_ps(o.fd);
                for (int i = 0; i < c; ++i) {
                    if (check_nz && !av[i].nz256[sb]) { continue; }
                    const int8_t * qb = av[i].q + (size_t) sb * 256u;
                    __m256i dots[8];
                    for (int j = 0; j < 8; ++j) {
                        __m256i qv = ld256(qb + 32 * j);
                        if constexpr (T::SGN) { qv = _mm256_sign_epi8(qv, o.s[j]); }
                        dots[j] = _mm256_madd_epi16(_mm256_maddubs_epi16(o.u[j], qv), o.m[j]);
                    }
                    const __m256 isum = _mm256_cvtepi32_ps(hsum8x8(dots));
                    const __m256 dx   = _mm256_loadu_ps(av[i].d32 + (size_t) sb * 8u);
                    acc[i]            = _mm256_fmadd_ps(_mm256_mul_ps(vfd, dx), isum, acc[i]);
                }
            }
            for (int i = 0; i < c; ++i) { ys[i0 + i][r - r0] = hsum_ps(acc[i]); }
        }
    }
}

#endif  // NC_IQ_CPU_X86

void dispatch_rows(uint32_t type, const uint8_t * w, size_t rb, int k, int r0, int r1,
                   const uint8_t * const * acts, int n, float * const * ys, bool check_nz) {
#if defined(NC_IQ_CPU_X86)
    if (cpu_has_avx2_fma_f16c()) {
        switch (type) {
            case T_IQ2_XXS: rows_avx2_t<AvxIq2Xxs>(w, rb, k, r0, r1, acts, n, ys, check_nz); return;
            case T_IQ2_XS:  rows_avx2_t<AvxIq2Xs>(w, rb, k, r0, r1, acts, n, ys, check_nz);  return;
            case T_IQ2_S:   rows_avx2_t<AvxIq2S>(w, rb, k, r0, r1, acts, n, ys, check_nz);   return;
            case T_IQ3_XXS: rows_avx2_t<AvxIq3Xxs>(w, rb, k, r0, r1, acts, n, ys, check_nz); return;
            case T_IQ3_S:   rows_avx2_t<AvxIq3S>(w, rb, k, r0, r1, acts, n, ys, check_nz);   return;
            case T_IQ4_XS:  rows_avx2_t<AvxIq4Xs>(w, rb, k, r0, r1, acts, n, ys, check_nz);  return;
            case T_Q6_K:    rows_avx2_t<AvxQ6K>(w, rb, k, r0, r1, acts, n, ys, check_nz);    return;
            default: break;
        }
    }
#endif
    rows_scalar(type, w, rb, k, r0, r1, acts, n, ys, check_nz);
}

}  // namespace

const char * iq_cpu_tier_name() {
#if defined(NC_IQ_CPU_X86)
    if (cpu_has_avx2_fma_f16c()) { return "AVX2+FMA"; }
#endif
    return "scalar";
}

bool iq_cpu_expert_supported(uint32_t type) {
    switch (type) {
        case T_MXFP4:
        case T_IQ2_XXS:
        case T_IQ2_XS:
        case T_IQ2_S:
        case T_IQ3_XXS:
        case T_IQ3_S:
        case T_IQ4_XS:
        case T_Q2_K:
        case T_Q3_K:
        case T_Q4_K:
        case T_Q6_K:
            return true;
        default:
            return false;
    }
}

void iq_moe_cpu_batch(thread_pool * const * pools, int n_pools, CpuIqMoeScratch & scratch,
                      uint32_t up_type, uint32_t dn_type, int n_uniq,
                      const uint8_t * const * const * up_ptrs,
                      const uint8_t * const * const * dn_ptrs,
                      const int32_t * exp_off, const int32_t * pair_toks, const float * pair_wts,
                      const float * latent, float * out_routed,
                      int T, int L, int Fx) {
    if (n_uniq <= 0 || T <= 0 || L <= 0 || Fx <= 0 || n_pools <= 0 || !pools || !pools[0]) { return; }
    if ((L & 255) != 0 || (Fx & 255) != 0) {
        throw nc::error("iq_moe_cpu_batch: L and Fx must be multiples of 256");
    }
    const int    n_pairs = exp_off[n_uniq];
    if (n_pairs <= 0) { return; }

    const size_t x_ab  = iq_act_bytes(L);
    const size_t h_ab  = iq_act_bytes(Fx);
    const size_t up_rb = (size_t) row_bytes(up_type, L);
    const size_t dn_rb = (size_t) row_bytes(dn_type, Fx);

    scratch.xq.resize((size_t) T * x_ab);
    scratch.hq.resize((size_t) n_pairs * h_ab);
    scratch.slot_out.resize((size_t) n_pairs * (size_t) L);
    scratch.exp_ord.resize((size_t) n_uniq);
    for (int u = 0; u < n_uniq; ++u) { scratch.exp_ord[(size_t) u] = u; }
    std::sort(scratch.exp_ord.begin(), scratch.exp_ord.end(), [&](int32_t a, int32_t b) {
        return (exp_off[a + 1] - exp_off[a]) > (exp_off[b + 1] - exp_off[b]);
    });

    // 1. Quantize latent activations [T, L] into block-32 INT8 once.
    pools[0]->parallel_for((int64_t) T, [&](int64_t t0, int64_t t1) {
        for (int64_t t = t0; t < t1; ++t) {
            quant_act_scalar(latent + (size_t) t * (size_t) L, L, scratch.xq.data() + (size_t) t * x_ab);
        }
    });

    // 2. Up projection + clamped_relu2 + INT8 re-quantization into scratch.hq.
    //    For NH > 1 NUMA pools, all pools run concurrently (start / help / wait) on disjoint row shards.
    const int fx_loc = Fx / n_pools;
    const int l_loc  = L / n_pools;
    const int up_row_tile = 256;  // whole 256-value super-blocks for clean down quantization
    const int up_tiles_per_exp = (fx_loc + up_row_tile - 1) / up_row_tile;
    const int64_t up_total_jobs = (int64_t) n_uniq * (int64_t) up_tiles_per_exp;
    auto run_up_pool = [&](int p, int64_t j0, int64_t j1) {
        const int r_base = p * fx_loc;
        std::vector<const uint8_t *> acts;
        std::vector<float *> ys;
        std::vector<float> tmp;
        for (int64_t job = j0; job < j1; ++job) {
            const int u  = scratch.exp_ord[(size_t) (job / up_tiles_per_exp)];
            const int ti = (int) (job % up_tiles_per_exp);
            const int lr0 = ti * up_row_tile;
            const int lr1 = std::min(fx_loc, lr0 + up_row_tile);
            const int nr  = lr1 - lr0;
            const int p0  = exp_off[u];
            const int p1  = exp_off[u + 1];
            const int m   = p1 - p0;
            if (m <= 0 || !up_ptrs[p][u]) { continue; }
            acts.resize((size_t) m);
            ys.resize((size_t) m);
            tmp.resize((size_t) m * (size_t) nr);
            for (int i = 0; i < m; ++i) {
                const int tok = pair_toks[p0 + i];
                acts[(size_t) i] = scratch.xq.data() + (size_t) tok * x_ab;
                ys[(size_t) i]   = tmp.data() + (size_t) i * (size_t) nr;
            }
            dispatch_rows(up_type, up_ptrs[p][u], up_rb, L, lr0, lr1, acts.data(), m, ys.data(), false);
            for (int i = 0; i < m; ++i) {
                float * row_f = ys[(size_t) i];
                for (int r = 0; r < nr; ++r) { row_f[r] = clamped_relu2_f32(row_f[r]); }
                uint8_t * hbuf = scratch.hq.data() + (size_t) (p0 + i) * h_ab;
                const int gr0  = r_base + lr0;
                const int nb32 = nr >> 5;
                int8_t *  hq_dst = reinterpret_cast<int8_t *>(hbuf) + (size_t) gr0;
                float *   hd_dst = reinterpret_cast<float *>(hbuf + (size_t) Fx) + (size_t) (gr0 >> 5);
                int16_t * hs_dst = reinterpret_cast<int16_t *>(hbuf + (size_t) Fx + (size_t) (Fx >> 5) * sizeof(float)) + (size_t) (gr0 >> 4);
                uint8_t * nz_dst = hbuf + (size_t) Fx + (size_t) (Fx >> 5) * sizeof(float) + (size_t) (Fx >> 4) * sizeof(int16_t) + (size_t) (gr0 >> 8);
                const int n_sb = nr >> 8;
                std::memset(nz_dst, 0, (size_t) n_sb);
                for (int b = 0; b < nb32; ++b) {
                    const float * xb = row_f + (size_t) b * 32u;
                    float am = 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        if (xb[j] > am) { am = xb[j]; }
                    }
                    const float sc = am * (1.0f / 127.0f);
                    hd_dst[b] = sc;
                    int8_t * qb = hq_dst + (size_t) b * 32u;
                    if (am > 0.0f) {
                        nz_dst[b >> 3] = 1u;
                        const float inv = 127.0f / am;
                        int32_t s0 = 0, s1 = 0;
                        for (int j = 0; j < 16; ++j) {
                            int q0 = (int) std::lrintf(xb[j] * inv);
                            int q1 = (int) std::lrintf(xb[16 + j] * inv);
                            if (q0 > 127) { q0 = 127; }
                            if (q1 > 127) { q1 = 127; }
                            qb[j]      = (int8_t) q0;
                            qb[16 + j] = (int8_t) q1;
                            s0 += q0;
                            s1 += q1;
                        }
                        hs_dst[2 * b]     = (int16_t) s0;
                        hs_dst[2 * b + 1] = (int16_t) s1;
                    } else {
                        std::memset(qb, 0, 32);
                        hs_dst[2 * b]     = 0;
                        hs_dst[2 * b + 1] = 0;
                    }
                }
            }
        }
    };
    if (n_pools == 1) {
        pools[0]->parallel_for(up_total_jobs, [&](int64_t j0, int64_t j1) { run_up_pool(0, j0, j1); }, 0);
    } else {
        std::vector<std::function<void(int64_t, int64_t)>> up_fns((size_t) n_pools);
        for (int p = 0; p < n_pools; ++p) {
            up_fns[(size_t) p] = [&, p](int64_t j0, int64_t j1) { run_up_pool(p, j0, j1); };
        }
        for (int p = 0; p < n_pools; ++p) {
            pools[p]->start(up_total_jobs, up_fns[(size_t) p], 0);
        }
        pools[0]->help();
        for (int p = 0; p < n_pools; ++p) { pools[p]->wait(); }
    }

    // 3. Down projection: each pool computes its row shard [p*l_loc, (p+1)*l_loc) into scratch.slot_out concurrently.
    const int dn_row_tile = 64;
    const int dn_tiles_per_exp = (l_loc + dn_row_tile - 1) / dn_row_tile;
    const int64_t dn_total_jobs = (int64_t) n_uniq * (int64_t) dn_tiles_per_exp;
    auto run_dn_pool = [&](int p, int64_t j0, int64_t j1) {
        const int r_base = p * l_loc;
        std::vector<const uint8_t *> acts;
        std::vector<float *> ys;
        for (int64_t job = j0; job < j1; ++job) {
            const int u  = scratch.exp_ord[(size_t) (job / dn_tiles_per_exp)];
            const int ti = (int) (job % dn_tiles_per_exp);
            const int lr0 = ti * dn_row_tile;
            const int lr1 = std::min(l_loc, lr0 + dn_row_tile);
            const int nr  = lr1 - lr0;
            const int p0  = exp_off[u];
            const int p1  = exp_off[u + 1];
            const int m   = p1 - p0;
            if (m <= 0 || !dn_ptrs[p][u]) { continue; }
            acts.resize((size_t) m);
            ys.resize((size_t) m);
            for (int i = 0; i < m; ++i) {
                acts[(size_t) i] = scratch.hq.data() + (size_t) (p0 + i) * h_ab;
                ys[(size_t) i]   = scratch.slot_out.data() + (size_t) (p0 + i) * (size_t) L + (size_t) (r_base + lr0);
            }
            dispatch_rows(dn_type, dn_ptrs[p][u], dn_rb, Fx, lr0, lr1, acts.data(), m, ys.data(), true);
            for (int i = 0; i < m; ++i) {
                const float wt = pair_wts[p0 + i];
                float * dst_r  = ys[(size_t) i];
                for (int r = 0; r < nr; ++r) { dst_r[r] *= wt; }
            }
        }
    };
    if (n_pools == 1) {
        pools[0]->parallel_for(dn_total_jobs, [&](int64_t j0, int64_t j1) { run_dn_pool(0, j0, j1); }, 0);
    } else {
        std::vector<std::function<void(int64_t, int64_t)>> dn_fns((size_t) n_pools);
        for (int p = 0; p < n_pools; ++p) {
            dn_fns[(size_t) p] = [&, p](int64_t j0, int64_t j1) { run_dn_pool(p, j0, j1); };
        }
        for (int p = 0; p < n_pools; ++p) {
            pools[p]->start(dn_total_jobs, dn_fns[(size_t) p], 0);
        }
        pools[0]->help();
        for (int p = 0; p < n_pools; ++p) { pools[p]->wait(); }
    }

    // 4. Deterministic per-token reduction into out_routed[T, L] (accumulates on top of zeroed out_routed).
    scratch.tok_cnt.assign((size_t) T, 0);
    for (int i = 0; i < n_pairs; ++i) {
        const int tok = pair_toks[i];
        if (tok >= 0 && tok < T) { ++scratch.tok_cnt[(size_t) tok]; }
    }
    scratch.tok_off.resize((size_t) T + 1u);
    int32_t acc_off = 0;
    for (int t = 0; t < T; ++t) {
        scratch.tok_off[(size_t) t] = acc_off;
        acc_off += scratch.tok_cnt[(size_t) t];
        scratch.tok_cnt[(size_t) t] = scratch.tok_off[(size_t) t];
    }
    scratch.tok_off[(size_t) T] = acc_off;
    scratch.tok_slots.resize((size_t) n_pairs);
    for (int i = 0; i < n_pairs; ++i) {
        const int tok = pair_toks[i];
        if (tok >= 0 && tok < T) { scratch.tok_slots[(size_t) scratch.tok_cnt[(size_t) tok]++] = i; }
    }
    pools[0]->parallel_for((int64_t) T, [&](int64_t t0, int64_t t1) {
        for (int64_t t = t0; t < t1; ++t) {
            float * dst = out_routed + (size_t) t * (size_t) L;
            std::memset(dst, 0, (size_t) L * sizeof(float));
            const int s0 = scratch.tok_off[(size_t) t];
            const int s1 = scratch.tok_off[(size_t) t + 1u];
            for (int si = s0; si < s1; ++si) {
                const int p = scratch.tok_slots[(size_t) si];
                const float * src = scratch.slot_out.data() + (size_t) p * (size_t) L;
                for (int j = 0; j < L; ++j) { dst[j] += src[j]; }
            }
        }
    });
}

}  // namespace nc
