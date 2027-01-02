// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4_cpu_hybrid_sprint.cpp - Standalone CPU AVX2 / AVX-512 hybrid-lane speed kernels
// and DRAM ceiling GB/s microbenchmark for CpuRamExpertLane.

#include "q4_cpu_hybrid_sprint.h"

#include "cpu_schedule_policy.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_threads.h"

#include "../src/quant/iq_tables.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#define Q4_HS_X86_64 1
#include <immintrin.h>
#else
#define Q4_HS_X86_64 0
#endif

#if Q4_HS_X86_64 && (defined(__GNUC__) || defined(__clang__))
#define Q4_HS_CAN_AVX2   1
#define Q4_HS_CAN_AVX512 1
#define Q4_HS_AVX2_FN    __attribute__((target("avx2,fma,f16c"), noinline))
#define Q4_HS_AVX2_INL   inline __attribute__((always_inline, target("avx2,fma,f16c")))
#define Q4_HS_AVX512_FN  __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c"), noinline))
#define Q4_HS_AVX512_INL inline __attribute__((always_inline, target("avx512f,avx512bw,avx512vl,avx512dq,avx2,fma,f16c")))
#elif Q4_HS_X86_64 && defined(_MSC_VER)
#if defined(__AVX2__)
#define Q4_HS_CAN_AVX2 1
#else
#define Q4_HS_CAN_AVX2 0
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__) && defined(__AVX512DQ__)
#define Q4_HS_CAN_AVX512 1
#else
#define Q4_HS_CAN_AVX512 0
#endif
#define Q4_HS_AVX2_FN    __declspec(noinline)
#define Q4_HS_AVX2_INL   __forceinline
#define Q4_HS_AVX512_FN  __declspec(noinline)
#define Q4_HS_AVX512_INL __forceinline
#else
#define Q4_HS_CAN_AVX2   0
#define Q4_HS_CAN_AVX512 0
#endif

// Keep FP32 rounding bit-identical across scalar, AVX2, and AVX-512 (no implicit FMA contraction).
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace q4 {
namespace cpu {

namespace {

constexpr int64_t k_batch_tile = 8;

// ===============================================================================================================
// Portable helpers (subnormal-safe, unaligned-safe)

static inline void hs_prefetch_t0(const void * p) noexcept {
#if Q4_HS_X86_64
    _mm_prefetch(static_cast<const char *>(p), _MM_HINT_T0);
#elif defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(p, 0, 3);
#else
    (void) p;
#endif
}

static inline float hs_e8m0_half(uint8_t c) noexcept {
    const uint32_t bits = (c >= 2u) ? (static_cast<uint32_t>(c - 1u) << 23) : (1u << (21u + c));
    float          f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

static inline void hs_scale_min_k4(const uint8_t * s, int j, int & sc, int & mn) noexcept {
    if (j < 4) {
        sc = s[j] & 63;
        mn = s[j + 4] & 63;
    } else {
        sc = (s[j + 4] & 0x0F) | ((s[j - 4] >> 6) << 4);
        mn = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}

// Subnormal-safe activation quantizer matching q4_cpu.cpp's contract bit-for-bit.
static void hs_quant_block(const float * x, int64_t B, int8_t * q, float * d) noexcept {
    float amax = 0.0f;
    int   bad  = 0;
    for (int64_t j = 0; j < B; ++j) {
        const float a = std::fabs(x[j]);
        bad |= !(a <= FLT_MAX);
        amax = a > amax ? a : amax;
    }
    if (bad) {
        *d = std::numeric_limits<float>::quiet_NaN();
        std::memset(q, 0, static_cast<size_t>(B));
        return;
    }
    if (!(amax >= k_act_tiny)) {
        *d = 0.0f;
        std::memset(q, 0, static_cast<size_t>(B));
        return;
    }
    *d             = amax / 127.0f;
    const float id = 127.0f / amax;
    for (int64_t j = 0; j < B; ++j) {
        const float v = x[j] * id;
        const float r = (v + 12582912.0f) - 12582912.0f;
        q[j]          = static_cast<int8_t>(static_cast<int>(r));
    }
}

using ActPack = HybridActPack;

static void hs_quantize_q8_32(const float * x, int64_t xs, int64_t T, int64_t n, ActPack & ap) {
    ap.nb    = n / 32;
    ap.s_per = ap.nb;
    ap.n     = n;
    ap.T     = T;
    ap.block = 32;
    const size_t Tsz  = static_cast<size_t>(T);
    const size_t nsz  = static_cast<size_t>(n);
    const size_t nbsz = static_cast<size_t>(ap.nb);
    const size_t ssz  = static_cast<size_t>(ap.s_per);
    const size_t xssz = static_cast<size_t>(xs);
    ap.q.resize(Tsz * nsz);
    ap.d.resize(Tsz * nbsz);
    ap.s.resize(Tsz * ssz);
    bool any_zero = false;
    for (int64_t t = 0; t < T; ++t) {
        const size_t  ts = static_cast<size_t>(t);
        const float * xt = x + ts * xssz;
        int8_t *      qt = ap.q.data() + ts * nsz;
        float *       dt = ap.d.data() + ts * nbsz;
        int16_t *     st = ap.s.data() + ts * ssz;
        for (int64_t b = 0; b < ap.nb; ++b) {
            hs_quant_block(xt + 32 * b, 32, qt + 32 * b, dt + b);
            any_zero |= (dt[b] == 0.0f);
            int sum = 0;
            for (int j = 0; j < 32; ++j) {
                sum += qt[32 * b + j];
            }
            st[b] = static_cast<int16_t>(sum);
        }
    }
    ap.any_zero_block = any_zero;
}

static void hs_quantize_q8_256(const float * x, int64_t xs, int64_t T, int64_t n, ActPack & ap) {
    ap.nb    = n / 256;
    ap.s_per = ap.nb * 16;
    ap.n     = n;
    ap.T     = T;
    ap.block = 256;
    const size_t Tsz  = static_cast<size_t>(T);
    const size_t nsz  = static_cast<size_t>(n);
    const size_t nbsz = static_cast<size_t>(ap.nb);
    const size_t ssz  = static_cast<size_t>(ap.s_per);
    const size_t xssz = static_cast<size_t>(xs);
    ap.q.resize(Tsz * nsz);
    ap.d.resize(Tsz * nbsz);
    ap.s.resize(Tsz * ssz);
    bool any_zero = false;
    for (int64_t t = 0; t < T; ++t) {
        const size_t  ts = static_cast<size_t>(t);
        const float * xt = x + ts * xssz;
        int8_t *      qt = ap.q.data() + ts * nsz;
        float *       dt = ap.d.data() + ts * nbsz;
        int16_t *     st = ap.s.data() + ts * ssz;
        for (int64_t b = 0; b < ap.nb; ++b) {
            hs_quant_block(xt + 256 * b, 256, qt + 256 * b, dt + b);
            any_zero |= (dt[b] == 0.0f);
            for (int g = 0; g < 16; ++g) {
                int sum = 0;
                for (int j = 0; j < 16; ++j) {
                    sum += qt[256 * b + 16 * g + j];
                }
                st[16 * b + g] = static_cast<int16_t>(sum);
            }
        }
    }
    ap.any_zero_block = any_zero;
}

// --- Exact zero-block skip ---
//
// hs_quant_block() writes d == 0.0f (and all-zero q, all-zero sums) exactly when every |x| in the block is below
// k_act_tiny; a NaN/Inf input gives d = NaN, never 0. Such a block contributes (fd * 0) * 0 (Q4_K also
// - (fm * 0) * 0), which is +-0 whenever the weight scales are finite, and acc + (+-0) == acc bit-for-bit because
// an accumulator that starts at +0 can never become -0 under round-to-nearest. Skipping those blocks (no weight
// decode, no dot product) therefore leaves every output bit unchanged. A non-finite weight scale turns the same
// term into NaN, so a block is skipped only when its scales are finite.

// True when blocks [i, i + cnt) are exact-zero for every token of the tile [t0, t0 + tn).
static inline bool hs_tile_blocks_zero(const ActPack & ap, int64_t t0, int64_t tn, int64_t i, int64_t cnt) noexcept {
    if (!ap.any_zero_block) {
        return false;
    }
    const float * d = ap.d.data();
    for (int64_t t = 0; t < tn; ++t) {
        const float * dt = d + (t0 + t) * ap.nb + i;
        for (int64_t k = 0; k < cnt; ++k) {
            if (dt[k] != 0.0f) {
                return false;
            }
        }
    }
    return true;
}

static inline bool hs_finite(float v) noexcept {
    return std::isfinite(v);
}

// Single-block skip test for the 256-element kernels (fd, and fm for Q4_K, are the block's weight scales).
static inline bool hs_skip_block(const ActPack & ap, int64_t t0, int64_t tn, int64_t i, float fd) noexcept {
    return hs_tile_blocks_zero(ap, t0, tn, i, 1) && hs_finite(fd);
}

static inline bool hs_skip_block2(const ActPack & ap, int64_t t0, int64_t tn, int64_t i, float fa, float fb) noexcept {
    return hs_tile_blocks_zero(ap, t0, tn, i, 1) && hs_finite(fa) && hs_finite(fb);
}

// Group skip test for the 32-element kernels whose block scale is an fp16 at the start of each block: blocks
// [i, i + cnt) of the row at p (stride blk_bytes), and optionally of a second row p2, must all be finite.
static inline bool hs_skip_group_fp16(const ActPack & ap, int64_t t0, int64_t tn, int64_t i, int64_t cnt,
                                      const uint8_t * p, const uint8_t * p2, size_t blk_bytes) noexcept {
    if (!hs_tile_blocks_zero(ap, t0, tn, i, cnt)) {
        return false;
    }
    for (int64_t k = 0; k < cnt; ++k) {
        const size_t off = static_cast<size_t>(i + k) * blk_bytes;
        if (!hs_finite(k_fp16_at(p + off))) {
            return false;
        }
        if (p2 != nullptr && !hs_finite(k_fp16_at(p2 + off))) {
            return false;
        }
    }
    return true;
}

// ===============================================================================================================
// Part 1: iq2v / iq1v SIMD implementations (vpmovqd / AVX2 vpmovqd-equivalent)

#if Q4_HS_CAN_AVX2

// AVX2 exact equivalent of AVX-512 vpmovqd (_mm512_cvtepi64_epi32):
// Narrows 8x 64-bit lanes (lo64[0..3], hi64[0..3]) to 8x 32-bit low words in one __m256i.
Q4_HS_AVX2_INL __m256i vpmovqd_equiv_avx2(__m256i lo64, __m256i hi64) {
    const __m256  shuf = _mm256_shuffle_ps(_mm256_castsi256_ps(lo64), _mm256_castsi256_ps(hi64), _MM_SHUFFLE(2, 0, 2, 0));
    return _mm256_permute4x64_epi64(_mm256_castps_si256(shuf), _MM_SHUFFLE(3, 1, 2, 0));
}

Q4_HS_AVX2_INL __m256i expand_8bits_signmask_avx2(uint8_t bits) {
    const __m256i vb   = _mm256_set1_epi64x(static_cast<long long>(bits));
    const __m256i shlo = _mm256_setr_epi64x(0, 1, 2, 3);
    const __m256i shhi = _mm256_setr_epi64x(4, 5, 6, 7);
    const __m256i mask = _mm256_set1_epi64x(static_cast<long long>(0x80000000ULL));
    const __m256i lo64 = _mm256_and_si256(_mm256_slli_epi64(_mm256_srlv_epi64(vb, shlo), 31), mask);
    const __m256i hi64 = _mm256_and_si256(_mm256_slli_epi64(_mm256_srlv_epi64(vb, shhi), 31), mask);
    return vpmovqd_equiv_avx2(lo64, hi64);
}

Q4_HS_AVX2_FN void iq2v_unpack_signs_avx2(const uint8_t * packed_signs, const float * mag_in, float * dst, size_t n) {
    const __m256i v_one = _mm256_set1_epi32(0x3F800000);
    size_t        i     = 0;
    for (; i + 8 <= n; i += 8) {
        if (i + 64 < n) {
            prefetch_t2(packed_signs + ((i + 64) >> 3));
            if (mag_in != nullptr) {
                prefetch_t2(mag_in + i + 64);
            }
        }
        const __m256i sm  = expand_8bits_signmask_avx2(packed_signs[i >> 3]);
        const __m256i src = (mag_in != nullptr)
                                ? _mm256_loadu_si256(reinterpret_cast<const __m256i *>(mag_in + i))
                                : v_one;
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), _mm256_xor_si256(src, sm));
    }
    for (; i < n; ++i) {
        const uint32_t bit = (static_cast<uint32_t>(packed_signs[i >> 3]) >> (i & 7)) & 1u;
        uint32_t       u   = 0x3F800000u;
        if (mag_in != nullptr) {
            std::memcpy(&u, mag_in + i, sizeof(uint32_t));
        }
        u ^= (bit << 31);
        std::memcpy(dst + i, &u, sizeof(uint32_t));
    }
}

Q4_HS_AVX2_FN void iq2v_pack_signs_avx2(const float * src, uint8_t * packed_signs, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v       = _mm256_loadu_ps(src + i);
        packed_signs[i >> 3] = static_cast<uint8_t>(_mm256_movemask_ps(v));
    }
    if (i < n) {
        uint8_t b = 0;
        for (size_t k = 0; i + k < n; ++k) {
            uint32_t u = 0;
            std::memcpy(&u, src + i + k, sizeof(uint32_t));
            b |= static_cast<uint8_t>(((u >> 31) & 1u) << k);
        }
        packed_signs[i >> 3] = b;
    }
}

Q4_HS_AVX2_FN void iq2v_unpack_signs_i8_avx2(const uint8_t * packed_signs, const uint8_t * mag_u8, int8_t * dst_i8,
                                             size_t n) {
    const __m256i bit_lut = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80), 1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
        1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80), 1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80));
    const __m256i shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i zero = _mm256_setzero_si256();
    size_t        i    = 0;
    for (; i + 32 <= n; i += 32) {
        uint32_t s32 = 0;
        std::memcpy(&s32, packed_signs + (i >> 3), sizeof(uint32_t));
        const __m256i sb    = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(s32)), shuf);
        const __m256i isneg = _mm256_cmpeq_epi8(_mm256_and_si256(sb, bit_lut), bit_lut);  // 0xFF if bit==1
        const __m256i mag   = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(mag_u8 + i));
        const __m256i res   = _mm256_sub_epi8(_mm256_xor_si256(mag, isneg), isneg);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_i8 + i), res);
        (void) zero;
    }
    for (; i < n; ++i) {
        const uint32_t bit = (static_cast<uint32_t>(packed_signs[i >> 3]) >> (i & 7)) & 1u;
        const int      m   = static_cast<int>(mag_u8[i]);
        dst_i8[i]          = static_cast<int8_t>(bit ? -m : m);
    }
}

Q4_HS_AVX2_FN void iq1v_unpack_signs_avx2(const uint8_t * packed_octet_signs, const float * src, float * dst,
                                          size_t n) {
    const __m256i v_one = _mm256_set1_epi32(0x3F800000);
    size_t        i     = 0;
    for (; i + 64 <= n; i += 64) {
        const __m256i sm8 = expand_8bits_signmask_avx2(packed_octet_signs[i >> 6]);
        alignas(32) int32_t lanes[8];
        _mm256_store_si256(reinterpret_cast<__m256i *>(lanes), sm8);
        for (int g = 0; g < 8; ++g) {
            const __m256i vm = _mm256_set1_epi32(lanes[g]);
            const __m256i vs = (src != nullptr)
                                   ? _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i + 8 * g))
                                   : v_one;
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i + 8 * g), _mm256_xor_si256(vs, vm));
        }
    }
    for (; i + 8 <= n; i += 8) {
        const size_t   g   = i >> 3;
        const uint32_t bit = (static_cast<uint32_t>(packed_octet_signs[g >> 3]) >> (g & 7)) & 1u;
        const __m256i  vm  = _mm256_set1_epi32(static_cast<int>(bit << 31));
        const __m256i  vs  = (src != nullptr)
                                 ? _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i))
                                 : v_one;
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), _mm256_xor_si256(vs, vm));
    }
    for (; i < n; ++i) {
        const size_t   g   = i >> 3;
        const uint32_t bit = (static_cast<uint32_t>(packed_octet_signs[g >> 3]) >> (g & 7)) & 1u;
        uint32_t       u   = 0x3F800000u;
        if (src != nullptr) {
            std::memcpy(&u, src + i, sizeof(uint32_t));
        }
        u ^= (bit << 31);
        std::memcpy(dst + i, &u, sizeof(uint32_t));
    }
}

Q4_HS_AVX2_FN void iq1v_pack_signs_avx2(const float * src, uint8_t * packed_octet_signs, size_t n) {
    const size_t n_octets = (n + 7u) >> 3;
    size_t       g        = 0;
    for (; g + 8 <= n_octets; g += 8) {
        const float * p = src + (g << 3);
        const __m256  v = _mm256_setr_ps(p[0], p[8], p[16], p[24], p[32], p[40], p[48], p[56]);
        packed_octet_signs[g >> 3] = static_cast<uint8_t>(_mm256_movemask_ps(v));
    }
    if (g < n_octets) {
        uint8_t b = 0;
        for (size_t k = 0; g + k < n_octets; ++k) {
            uint32_t u = 0;
            std::memcpy(&u, src + ((g + k) << 3), sizeof(uint32_t));
            b |= static_cast<uint8_t>(((u >> 31) & 1u) << k);
        }
        packed_octet_signs[g >> 3] = b;
    }
}

Q4_HS_AVX2_FN void iq1v_unpack_delta_i8_avx2(const uint8_t * packed_octet_signs, const int8_t * ternary_grid,
                                             int8_t * dst_i8, size_t n) {
    const __m256i mask_f8 = _mm256_set1_epi8(static_cast<char>(0xF8));
    size_t        i       = 0;
    for (; i + 32 <= n; i += 32) {
        const size_t  g0 = i >> 3;
        const uint8_t b0 = (packed_octet_signs[(g0 + 0) >> 3] >> ((g0 + 0) & 7)) & 1u;
        const uint8_t b1 = (packed_octet_signs[(g0 + 1) >> 3] >> ((g0 + 1) & 7)) & 1u;
        const uint8_t b2 = (packed_octet_signs[(g0 + 2) >> 3] >> ((g0 + 2) & 7)) & 1u;
        const uint8_t b3 = (packed_octet_signs[(g0 + 3) >> 3] >> ((g0 + 3) & 7)) & 1u;
        const __m256i dl = _mm256_setr_epi64x(
            b0 ? static_cast<long long>(0xFFFFFFFFFFFFFFFFULL) : 0x0101010101010101LL,
            b1 ? static_cast<long long>(0xFFFFFFFFFFFFFFFFULL) : 0x0101010101010101LL,
            b2 ? static_cast<long long>(0xFFFFFFFFFFFFFFFFULL) : 0x0101010101010101LL,
            b3 ? static_cast<long long>(0xFFFFFFFFFFFFFFFFULL) : 0x0101010101010101LL);
        const __m256i tg = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ternary_grid + i));
        const __m256i w8 = _mm256_and_si256(_mm256_slli_epi16(tg, 3), mask_f8);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_i8 + i), _mm256_add_epi8(w8, dl));
    }
    for (; i < n; ++i) {
        const size_t g  = i >> 3;
        const int    ds = ((packed_octet_signs[g >> 3] >> (g & 7)) & 1u) ? -1 : 1;
        dst_i8[i]       = static_cast<int8_t>(8 * static_cast<int>(ternary_grid[i]) + ds);
    }
}

#endif  // Q4_HS_CAN_AVX2

#if Q4_HS_CAN_AVX512

// Hardware vpmovqd (_mm512_cvtepi64_epi32) sign-bit expander: expands 8 sign bits to 8x 32-bit sign masks.
Q4_HS_AVX512_INL __m256i expand_8bits_vpmovqd_avx512(uint8_t bits) {
    const __m512i vb   = _mm512_set1_epi64(static_cast<long long>(bits));
    const __m512i sh   = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
    const __m512i mask = _mm512_set1_epi64(static_cast<long long>(0x80000000ULL));
    const __m512i v64  = _mm512_and_si512(_mm512_slli_epi64(_mm512_srlv_epi64(vb, sh), 31), mask);
    return _mm512_cvtepi64_epi32(v64);  // vpmovqd
}

Q4_HS_AVX512_FN void iq2v_unpack_signs_avx512(const uint8_t * packed_signs, const float * mag_in, float * dst,
                                              size_t n) {
    const __m512i v_one = _mm512_set1_epi32(0x3F800000);
    size_t        i     = 0;
    for (; i + 16 <= n; i += 16) {
        if (i + 128 < n) {
            prefetch_t2(packed_signs + ((i + 128) >> 3));
            if (mag_in != nullptr) {
                prefetch_t2(mag_in + i + 128);
            }
        }
        const __m256i sm_lo = expand_8bits_vpmovqd_avx512(packed_signs[i >> 3]);
        const __m256i sm_hi = expand_8bits_vpmovqd_avx512(packed_signs[(i >> 3) + 1]);
        const __m512i sm    = _mm512_inserti64x4(_mm512_castsi256_si512(sm_lo), sm_hi, 1);
        const __m512i src   = (mag_in != nullptr) ? _mm512_loadu_si512(mag_in + i) : v_one;
        _mm512_storeu_si512(dst + i, _mm512_xor_si512(src, sm));
    }
    for (; i < n; ++i) {
        const uint32_t bit = (static_cast<uint32_t>(packed_signs[i >> 3]) >> (i & 7)) & 1u;
        uint32_t       u   = 0x3F800000u;
        if (mag_in != nullptr) {
            std::memcpy(&u, mag_in + i, sizeof(uint32_t));
        }
        u ^= (bit << 31);
        std::memcpy(dst + i, &u, sizeof(uint32_t));
    }
}

Q4_HS_AVX512_FN void iq2v_pack_signs_avx512(const float * src, uint8_t * packed_signs, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512i   v  = _mm512_loadu_si512(src + i);
        const uint16_t  m  = static_cast<uint16_t>(_mm512_movepi32_mask(v));
        packed_signs[i >> 3]       = static_cast<uint8_t>(m & 0xFFu);
        packed_signs[(i >> 3) + 1] = static_cast<uint8_t>(m >> 8);
    }
    for (; i + 8 <= n; i += 8) {
        const __m256 v       = _mm256_loadu_ps(src + i);
        packed_signs[i >> 3] = static_cast<uint8_t>(_mm256_movemask_ps(v));
    }
    if (i < n) {
        uint8_t b = 0;
        for (size_t k = 0; i + k < n; ++k) {
            uint32_t u = 0;
            std::memcpy(&u, src + i + k, sizeof(uint32_t));
            b |= static_cast<uint8_t>(((u >> 31) & 1u) << k);
        }
        packed_signs[i >> 3] = b;
    }
}

Q4_HS_AVX512_FN void iq2v_unpack_signs_i8_avx512(const uint8_t * packed_signs, const uint8_t * mag_u8, int8_t * dst_i8,
                                                 size_t n) {
    const __m512i zero = _mm512_setzero_si512();
    size_t        i    = 0;
    for (; i + 64 <= n; i += 64) {
        uint64_t kbits = 0;
        std::memcpy(&kbits, packed_signs + (i >> 3), sizeof(uint64_t));
        const __mmask64 k   = static_cast<__mmask64>(kbits);
        const __m512i   mag = _mm512_loadu_si512(mag_u8 + i);
        const __m512i   res = _mm512_mask_sub_epi8(mag, k, zero, mag);
        _mm512_storeu_si512(dst_i8 + i, res);
    }
    for (; i < n; ++i) {
        const uint32_t bit = (static_cast<uint32_t>(packed_signs[i >> 3]) >> (i & 7)) & 1u;
        const int      m   = static_cast<int>(mag_u8[i]);
        dst_i8[i]          = static_cast<int8_t>(bit ? -m : m);
    }
}

Q4_HS_AVX512_FN void iq1v_unpack_signs_avx512(const uint8_t * packed_octet_signs, const float * src, float * dst,
                                              size_t n) {
    const __m512i v_one = _mm512_set1_epi32(0x3F800000);
    size_t        i     = 0;
    for (; i + 64 <= n; i += 64) {
        const __m256i sm8 = expand_8bits_vpmovqd_avx512(packed_octet_signs[i >> 6]);
        alignas(32) int32_t lanes[8];
        _mm256_store_si256(reinterpret_cast<__m256i *>(lanes), sm8);
        for (int p = 0; p < 4; ++p) {
            const __m256i m0 = _mm256_set1_epi32(lanes[2 * p]);
            const __m256i m1 = _mm256_set1_epi32(lanes[2 * p + 1]);
            const __m512i vm = _mm512_inserti64x4(_mm512_castsi256_si512(m0), m1, 1);
            const __m512i vs = (src != nullptr) ? _mm512_loadu_si512(src + i + 16 * p) : v_one;
            _mm512_storeu_si512(dst + i + 16 * p, _mm512_xor_si512(vs, vm));
        }
    }
    for (; i + 8 <= n; i += 8) {
        const size_t   g   = i >> 3;
        const uint32_t bit = (static_cast<uint32_t>(packed_octet_signs[g >> 3]) >> (g & 7)) & 1u;
        const __m256i  vm  = _mm256_set1_epi32(static_cast<int>(bit << 31));
        const __m256i  vs  = (src != nullptr)
                                 ? _mm256_loadu_si256(reinterpret_cast<const __m256i *>(src + i))
                                 : _mm256_set1_epi32(0x3F800000);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst + i), _mm256_xor_si256(vs, vm));
    }
    for (; i < n; ++i) {
        const size_t   g   = i >> 3;
        const uint32_t bit = (static_cast<uint32_t>(packed_octet_signs[g >> 3]) >> (g & 7)) & 1u;
        uint32_t       u   = 0x3F800000u;
        if (src != nullptr) {
            std::memcpy(&u, src + i, sizeof(uint32_t));
        }
        u ^= (bit << 31);
        std::memcpy(dst + i, &u, sizeof(uint32_t));
    }
}

Q4_HS_AVX512_FN void iq1v_pack_signs_avx512(const float * src, uint8_t * packed_octet_signs, size_t n) {
    const size_t n_octets = (n + 7u) >> 3;
    size_t       g        = 0;
    for (; g + 16 <= n_octets; g += 16) {
        const float * p = src + (g << 3);
        const __m512  v = _mm512_setr_ps(p[0], p[8], p[16], p[24], p[32], p[40], p[48], p[56],
                                         p[64], p[72], p[80], p[88], p[96], p[104], p[112], p[120]);
        const uint16_t m = static_cast<uint16_t>(_mm512_movepi32_mask(_mm512_castps_si512(v)));
        packed_octet_signs[g >> 3]       = static_cast<uint8_t>(m & 0xFFu);
        packed_octet_signs[(g >> 3) + 1] = static_cast<uint8_t>(m >> 8);
    }
    if (g < n_octets) {
        iq1v_pack_signs_avx2(src + (g << 3), packed_octet_signs + (g >> 3), n - (g << 3));
    }
}

Q4_HS_AVX512_FN void iq1v_unpack_delta_i8_avx512(const uint8_t * packed_octet_signs, const int8_t * ternary_grid,
                                                 int8_t * dst_i8, size_t n) {
    const __m512i mask_f8 = _mm512_set1_epi8(static_cast<char>(0xF8));
    const __m512i pos1    = _mm512_set1_epi8(1);
    const __m512i neg1    = _mm512_set1_epi8(-1);
    size_t        i       = 0;
    for (; i + 64 <= n; i += 64) {
        const uint8_t  ob  = packed_octet_signs[i >> 6];
        const __m512i  dl  = _mm512_mask_blend_epi64(static_cast<__mmask8>(ob), pos1, neg1);
        const __m512i  tg  = _mm512_loadu_si512(ternary_grid + i);
        const __m512i  w8  = _mm512_and_si512(_mm512_slli_epi16(tg, 3), mask_f8);
        _mm512_storeu_si512(dst_i8 + i, _mm512_add_epi8(w8, dl));
    }
    for (; i < n; ++i) {
        const size_t g  = i >> 3;
        const int    ds = ((packed_octet_signs[g >> 3] >> (g & 7)) & 1u) ? -1 : 1;
        dst_i8[i]       = static_cast<int8_t>(8 * static_cast<int>(ternary_grid[i]) + ds);
    }
}

#endif  // Q4_HS_CAN_AVX512

// ===============================================================================================================
// Part 2: Prefetched multi-row (T = 1..8) batched GEMV/GEMM kernels
//
// Formats: Q8_0 (34 B / 32), MXFP4 (17 B / 32), Q4_K (144 B / 256), Q6_K (210 B / 256), FITQ (16-row strips).

// --- Scalar kernels (reference, exact bit-identical contract) ---

static void gemm_q4_0_rows_scalar(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                  int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb = ap.nb;
    float         acc[k_batch_tile][8];
    int8_t        wb[32];
    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) {
            prefetch_t2(p + rb);
        }
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 8 < nb) {
                prefetch_t2(p + static_cast<size_t>(i + 8) * 18u);
            }
            const uint8_t * b  = p + static_cast<size_t>(i) * 18u;
            const float     fd = k_fp16_at(b);
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            for (int j = 0; j < 16; ++j) {
                const uint8_t v = b[2 + j];
                wb[j]           = static_cast<int8_t>(static_cast<int>(v & 0x0Fu) - 8);
                wb[j + 16]      = static_cast<int8_t>(static_cast<int>(v >> 4) - 8);
            }
            for (int64_t t = 0; t < tn; ++t) {
                const int8_t * q    = ap.q.data() + (t0 + t) * ap.n + 32 * i;
                const float    dx   = ap.d[(t0 + t) * nb + i];
                int32_t        isum = 0;
                for (int j = 0; j < 32; ++j) {
                    isum += static_cast<int32_t>(wb[j]) * static_cast<int32_t>(q[j]);
                }
                acc[t][i & 7] = acc[t][i & 7] + (fd * dx) * static_cast<float>(isum);
            }
        }
        for (int64_t t = 0; t < tn; ++t) {
            y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
        }
    }
}

static void gemm_q8_0_rows_scalar(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                  int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb = ap.nb;
    float         acc[k_batch_tile][8];
    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) {
            prefetch_t2(p + rb);
        }
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 4 < nb) {
                prefetch_t2(p + static_cast<size_t>(i + 4) * 34u);
            }
            const uint8_t * b  = p + static_cast<size_t>(i) * 34u;
            const float     fd = k_fp16_at(b);
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            const int8_t *  wb = reinterpret_cast<const int8_t *>(b + 2);
            for (int64_t t = 0; t < tn; ++t) {
                const int8_t * q    = ap.q.data() + (t0 + t) * ap.n + 32 * i;
                const float    dx   = ap.d[(t0 + t) * nb + i];
                int32_t        isum = 0;
                for (int j = 0; j < 32; ++j) {
                    isum += static_cast<int32_t>(wb[j]) * static_cast<int32_t>(q[j]);
                }
                acc[t][i & 7] = acc[t][i & 7] + (fd * dx) * static_cast<float>(isum);
            }
        }
        for (int64_t t = 0; t < tn; ++t) {
            y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
        }
    }
}

static void gemm_mxfp4_rows_scalar(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                   int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb = ap.nb;
    float         acc[k_batch_tile][8];
    int8_t        wb[32];
    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) {
            prefetch_t2(p + rb);
        }
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 8 < nb) {
                prefetch_t2(p + static_cast<size_t>(i + 8) * 17u);
            }
            const uint8_t * b  = p + static_cast<size_t>(i) * 17u;
            const float     fd = hs_e8m0_half(b[0]);
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            for (int j = 0; j < 16; ++j) {
                const uint8_t v = b[1 + j];
                wb[j]           = mq::fp4.twiceE2M1[v & 0x0Fu];
                wb[j + 16]      = mq::fp4.twiceE2M1[v >> 4];
            }
            for (int64_t t = 0; t < tn; ++t) {
                const int8_t * q    = ap.q.data() + (t0 + t) * ap.n + 32 * i;
                const float    dx   = ap.d[(t0 + t) * nb + i];
                int32_t        isum = 0;
                for (int j = 0; j < 32; ++j) {
                    isum += static_cast<int32_t>(wb[j]) * static_cast<int32_t>(q[j]);
                }
                acc[t][i & 7] = acc[t][i & 7] + (fd * dx) * static_cast<float>(isum);
            }
        }
        for (int64_t t = 0; t < tn; ++t) {
            y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
        }
    }
}

static void gemm_q4_k_rows_scalar(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                  int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb = ap.nb;
    float         acc[k_batch_tile][8];
    int8_t        wb[256];
    int16_t       mul[16];
    int16_t       mins[8];
    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) {
            prefetch_t2(p + rb);
        }
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 2 < nb) {
                prefetch_t2(p + static_cast<size_t>(i + 2) * 144u);
            }
            const uint8_t * b  = p + static_cast<size_t>(i) * 144u;
            const float     fd = k_fp16_at(b);
            const float     fm = k_fp16_at(b + 2);
            if (hs_skip_block2(ap, t0, tn, i, fd, fm)) {
                continue;
            }
            for (int c = 0; c < 4; ++c) {
                int sc0, mn0, sc1, mn1;
                hs_scale_min_k4(b + 4, 2 * c, sc0, mn0);
                hs_scale_min_k4(b + 4, 2 * c + 1, sc1, mn1);
                mul[4 * c] = mul[4 * c + 1] = static_cast<int16_t>(sc0);
                mul[4 * c + 2] = mul[4 * c + 3] = static_cast<int16_t>(sc1);
                mins[2 * c]                     = static_cast<int16_t>(mn0);
                mins[2 * c + 1]                 = static_cast<int16_t>(mn1);
                const uint8_t * q               = b + 16 + 32 * c;
                for (int l = 0; l < 32; ++l) {
                    wb[64 * c + l]      = static_cast<int8_t>(q[l] & 0x0Fu);
                    wb[64 * c + 32 + l] = static_cast<int8_t>(q[l] >> 4);
                }
            }
            for (int64_t t = 0; t < tn; ++t) {
                const int8_t *  q   = ap.q.data() + (t0 + t) * ap.n + 256 * i;
                const int16_t * s16 = ap.s.data() + (t0 + t) * ap.s_per + 16 * i;
                const float     dx  = ap.d[(t0 + t) * nb + i];
                int32_t         isum = 0;
                for (int g = 0; g < 16; ++g) {
                    int32_t gs = 0;
                    for (int j = 0; j < 16; ++j) {
                        gs += static_cast<int32_t>(wb[16 * g + j]) * static_cast<int32_t>(q[16 * g + j]);
                    }
                    isum += static_cast<int32_t>(mul[g]) * gs;
                }
                int32_t msum = 0;
                for (int m = 0; m < 8; ++m) {
                    msum += static_cast<int32_t>(mins[m]) *
                            (static_cast<int32_t>(s16[2 * m]) + static_cast<int32_t>(s16[2 * m + 1]));
                }
                const float rb_val = (fd * dx) * static_cast<float>(isum) - (fm * dx) * static_cast<float>(msum);
                acc[t][i & 7]      = acc[t][i & 7] + rb_val;
            }
        }
        for (int64_t t = 0; t < tn; ++t) {
            y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
        }
    }
}

static void gemm_q6_k_rows_scalar(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                  int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb = ap.nb;
    float         acc[k_batch_tile][8];
    int8_t        wb[256];
    int16_t       mul[16];
    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) {
            prefetch_t2(p + rb);
        }
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 2 < nb) {
                prefetch_t2(p + static_cast<size_t>(i + 2) * 210u);
            }
            const uint8_t * b  = p + static_cast<size_t>(i) * 210u;
            const float     fd = k_fp16_at(b + 208);
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            for (int g = 0; g < 16; ++g) {
                mul[g] = static_cast<int16_t>(static_cast<int8_t>(b[192 + g]));
            }
            for (int h = 0; h < 2; ++h) {
                const uint8_t * ql = b + 64 * h;
                const uint8_t * qh = b + 128 + 32 * h;
                int8_t *        wo = wb + 128 * h;
                for (int l = 0; l < 32; ++l) {
                    wo[l]      = static_cast<int8_t>(((ql[l] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32);
                    wo[l + 32] = static_cast<int8_t>(((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32);
                    wo[l + 64] = static_cast<int8_t>(((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32);
                    wo[l + 96] = static_cast<int8_t>(((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32);
                }
            }
            for (int64_t t = 0; t < tn; ++t) {
                const int8_t * q    = ap.q.data() + (t0 + t) * ap.n + 256 * i;
                const float    dx   = ap.d[(t0 + t) * nb + i];
                int32_t        isum = 0;
                for (int g = 0; g < 16; ++g) {
                    int32_t gs = 0;
                    for (int j = 0; j < 16; ++j) {
                        gs += static_cast<int32_t>(wb[16 * g + j]) * static_cast<int32_t>(q[16 * g + j]);
                    }
                    isum += static_cast<int32_t>(mul[g]) * gs;
                }
                acc[t][i & 7] = acc[t][i & 7] + (fd * dx) * static_cast<float>(isum);
            }
        }
        for (int64_t t = 0; t < tn; ++t) {
            y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
        }
    }
}

// #2007: Scalar IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M prefetched multi-row kernels (exact q4_cpu.cpp arithmetic).
static inline int hs_grid_byte(uint64_t g, int j) noexcept {
    return static_cast<int>((g >> (8 * j)) & 0xFFu);
}
static inline int hs_bit_sign(uint8_t mask, int j) noexcept {
    return ((mask >> j) & 1u) ? -1 : 1;
}

static void hs_run_iq_scalar_block(const int8_t wb[256], const int16_t mul[16], float fd, int64_t i,
                                   const ActPack & ap, int64_t t0, int64_t tn, float acc[k_batch_tile][8]) noexcept {
    const int64_t nb = ap.nb;
    for (int64_t t = 0; t < tn; ++t) {
        const int8_t * q    = ap.q.data() + (t0 + t) * ap.n + 256 * i;
        const float    dx   = ap.d[(t0 + t) * nb + i];
        int32_t        isum = 0;
        for (int g = 0; g < 16; ++g) {
            int32_t gs = 0;
            for (int j = 0; j < 16; ++j) {
                gs += static_cast<int32_t>(wb[16 * g + j]) * static_cast<int32_t>(q[16 * g + j]);
            }
            isum += static_cast<int32_t>(mul[g]) * gs;
        }
        acc[t][i & 7] = acc[t][i & 7] + (fd * dx) * static_cast<float>(isum);
    }
}

static void gemm_iq2_xxs_rows_scalar(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                     int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb = ap.nb;
    float         acc[k_batch_tile][8];
    int8_t        wb[256];
    int16_t       mul[16];
    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) prefetch_t2(p + rb);
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 2 < nb) prefetch_t2(p + static_cast<size_t>(i + 2) * 66u);
            const uint8_t * b  = p + static_cast<size_t>(i) * 66u;
            const float     fd = k_fp16_at(b) * 0.125f;
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t * g   = b + 2 + 8 * ib;
                const uint32_t  aux = k_le32(g + 4);
                mul[2 * ib] = mul[2 * ib + 1] = static_cast<int16_t>(2 * static_cast<int>(aux >> 28) + 1);
                for (int l = 0; l < 4; ++l) {
                    const uint64_t grid  = mq::grids.twoRows256[g[l]];
                    const uint8_t  signs = mq::signs.evenMask[(aux >> (7 * l)) & 127u];
                    int8_t *       wo    = wb + 32 * ib + 8 * l;
                    for (int j = 0; j < 8; ++j) {
                        wo[j] = static_cast<int8_t>(hs_grid_byte(grid, j) * hs_bit_sign(signs, j));
                    }
                }
            }
            hs_run_iq_scalar_block(wb, mul, fd, i, ap, t0, tn, acc);
        }
        for (int64_t t = 0; t < tn; ++t) y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
    }
}

static void gemm_iq2_xs_rows_scalar(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                    int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb = ap.nb;
    float         acc[k_batch_tile][8];
    int8_t        wb[256];
    int16_t       mul[16];
    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) prefetch_t2(p + rb);
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 2 < nb) prefetch_t2(p + static_cast<size_t>(i + 2) * 74u);
            const uint8_t * b  = p + static_cast<size_t>(i) * 74u;
            const float     fd = k_fp16_at(b) * 0.125f;
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t s   = b[66 + ib];
                mul[2 * ib]       = static_cast<int16_t>(2 * (s & 0xF) + 1);
                mul[2 * ib + 1]   = static_cast<int16_t>(2 * (s >> 4) + 1);
                for (int l = 0; l < 4; ++l) {
                    const uint16_t v     = k_le16(b + 2 + 2 * (4 * ib + l));
                    const uint64_t grid  = mq::grids.twoRows512[v & 511u];
                    const uint8_t  signs = mq::signs.evenMask[v >> 9];
                    int8_t *       wo    = wb + 32 * ib + 8 * l;
                    for (int j = 0; j < 8; ++j) {
                        wo[j] = static_cast<int8_t>(hs_grid_byte(grid, j) * hs_bit_sign(signs, j));
                    }
                }
            }
            hs_run_iq_scalar_block(wb, mul, fd, i, ap, t0, tn, acc);
        }
        for (int64_t t = 0; t < tn; ++t) y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
    }
}

static void gemm_iq2_s_rows_scalar(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                   int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb = ap.nb;
    float         acc[k_batch_tile][8];
    int8_t        wb[256];
    int16_t       mul[16];
    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) prefetch_t2(p + rb);
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 2 < nb) prefetch_t2(p + static_cast<size_t>(i + 2) * 82u);
            const uint8_t * b  = p + static_cast<size_t>(i) * 82u;
            const float     fd = k_fp16_at(b) * 0.125f;
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            const uint8_t * qs = b + 2;
            const uint8_t * sg = b + 34;
            const uint8_t * qh = b + 66;
            const uint8_t * sc = b + 74;
            for (int ib = 0; ib < 8; ++ib) {
                mul[2 * ib]     = static_cast<int16_t>(2 * (sc[ib] & 0xF) + 1);
                mul[2 * ib + 1] = static_cast<int16_t>(2 * (sc[ib] >> 4) + 1);
                for (int l = 0; l < 4; ++l) {
                    const int      idx  = qs[4 * ib + l] | ((qh[ib] << (8 - 2 * l)) & 0x300);
                    const uint64_t grid = mq::grids.twoRows1024[idx];
                    const uint8_t  sgn  = sg[4 * ib + l];
                    int8_t *       wo   = wb + 32 * ib + 8 * l;
                    for (int j = 0; j < 8; ++j) {
                        wo[j] = static_cast<int8_t>(hs_grid_byte(grid, j) * hs_bit_sign(sgn, j));
                    }
                }
            }
            hs_run_iq_scalar_block(wb, mul, fd, i, ap, t0, tn, acc);
        }
        for (int64_t t = 0; t < tn; ++t) y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
    }
}

static void gemm_iq3_xxs_rows_scalar(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                     int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb = ap.nb;
    float         acc[k_batch_tile][8];
    int8_t        wb[256];
    int16_t       mul[16];
    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) prefetch_t2(p + rb);
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 2 < nb) prefetch_t2(p + static_cast<size_t>(i + 2) * 98u);
            const uint8_t * b  = p + static_cast<size_t>(i) * 98u;
            const float     fd = k_fp16_at(b) * 0.25f;
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            for (int ib = 0; ib < 8; ++ib) {
                const uint32_t aux = k_le32(b + 66 + 4 * ib);
                mul[2 * ib] = mul[2 * ib + 1] = static_cast<int16_t>(2 * (aux >> 28) + 1);
                const uint8_t * qs            = b + 2 + 8 * ib;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t g0  = mq::grids.threeRows256[qs[2 * l]];
                    const uint32_t g1  = mq::grids.threeRows256[qs[2 * l + 1]];
                    const uint32_t sgn = mq::signs.evenMask[(aux >> (7 * l)) & 127u];
                    int8_t *       wo  = wb + 32 * ib + 8 * l;
                    for (int j = 0; j < 4; ++j) {
                        wo[j]     = static_cast<int8_t>(static_cast<int>((g0 >> (8 * j)) & 0xFFu) * hs_bit_sign(sgn, j));
                        wo[j + 4] = static_cast<int8_t>(static_cast<int>((g1 >> (8 * j)) & 0xFFu) * hs_bit_sign(sgn, j + 4));
                    }
                }
            }
            hs_run_iq_scalar_block(wb, mul, fd, i, ap, t0, tn, acc);
        }
        for (int64_t t = 0; t < tn; ++t) y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
    }
}

static void gemm_iq3_s_rows_scalar(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                   int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb = ap.nb;
    float         acc[k_batch_tile][8];
    int8_t        wb[256];
    int16_t       mul[16];
    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) prefetch_t2(p + rb);
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 2 < nb) prefetch_t2(p + static_cast<size_t>(i + 2) * 110u);
            const uint8_t * b  = p + static_cast<size_t>(i) * 110u;
            const float     fd = k_fp16_at(b);
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            for (int p4 = 0; p4 < 4; ++p4) {
                const int s0    = b[106 + p4] & 0xF;
                const int s1    = b[106 + p4] >> 4;
                mul[4 * p4 + 0] = mul[4 * p4 + 1] = static_cast<int16_t>(1 + 2 * s0);
                mul[4 * p4 + 2] = mul[4 * p4 + 3] = static_cast<int16_t>(1 + 2 * s1);
            }
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t * qs = b + 2 + 8 * ib;
                const int       hb = b[66 + ib];
                const uint8_t * sg = b + 74 + 4 * ib;
                for (int l = 0; l < 4; ++l) {
                    const uint32_t g0  = mq::grids.threeRows512[qs[2 * l] | ((hb << (8 - 2 * l)) & 256)];
                    const uint32_t g1  = mq::grids.threeRows512[qs[2 * l + 1] | ((hb << (7 - 2 * l)) & 256)];
                    const uint8_t  sgn = sg[l];
                    int8_t *       wo  = wb + 32 * ib + 8 * l;
                    for (int j = 0; j < 4; ++j) {
                        wo[j]     = static_cast<int8_t>(static_cast<int>((g0 >> (8 * j)) & 0xFFu) * hs_bit_sign(sgn, j));
                        wo[j + 4] = static_cast<int8_t>(static_cast<int>((g1 >> (8 * j)) & 0xFFu) * hs_bit_sign(sgn, j + 4));
                    }
                }
            }
            hs_run_iq_scalar_block(wb, mul, fd, i, ap, t0, tn, acc);
        }
        for (int64_t t = 0; t < tn; ++t) y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
    }
}

static void gemm_iq1_s_rows_scalar(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                   int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb = ap.nb;
    float         acc[k_batch_tile][8];
    int8_t        wb[256];
    int16_t       mul[16];
    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) prefetch_t2(p + rb);
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 2 < nb) prefetch_t2(p + static_cast<size_t>(i + 2) * 50u);
            const uint8_t * b  = p + static_cast<size_t>(i) * 50u;
            const float     fd = k_fp16_at(b) * 0.125f;
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            for (int ib = 0; ib < 8; ++ib) {
                const uint16_t h  = k_le16(b + 34 + 2 * ib);
                const int      ds = (h & 0x8000u) ? -1 : 1;
                mul[2 * ib] = mul[2 * ib + 1] = static_cast<int16_t>(2 * ((h >> 12) & 7u) + 1);
                for (int l = 0; l < 4; ++l) {
                    const uint64_t grid = mq::books.ternaryRows[b[2 + 4 * ib + l] | (((h >> (3 * l)) & 7u) << 8)];
                    int8_t *       wo   = wb + 32 * ib + 8 * l;
                    for (int j = 0; j < 8; ++j) {
                        wo[j] = static_cast<int8_t>(8 * static_cast<int>(static_cast<int8_t>(hs_grid_byte(grid, j))) + ds);
                    }
                }
            }
            hs_run_iq_scalar_block(wb, mul, fd, i, ap, t0, tn, acc);
        }
        for (int64_t t = 0; t < tn; ++t) y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
    }
}

static void gemm_iq1_m_rows_scalar(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                   int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb = ap.nb;
    float         acc[k_batch_tile][8];
    int8_t        wb[256];
    int16_t       mul[16];
    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) prefetch_t2(p + rb);
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 2 < nb) prefetch_t2(p + static_cast<size_t>(i + 2) * 56u);
            const uint8_t * b = p + static_cast<size_t>(i) * 56u;
            uint16_t        sc[4];
            for (int k = 0; k < 4; ++k) sc[k] = k_le16(b + 48 + 2 * k);
            const uint16_t dbits = static_cast<uint16_t>(
                (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
            const float fd = k_fp16(dbits) * 0.125f;
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            for (int ib = 0; ib < 8; ++ib) {
                const int sh    = 6 * (ib & 1);
                const int s     = sc[ib >> 1];
                mul[2 * ib]     = static_cast<int16_t>(2 * ((s >> sh) & 7) + 1);
                mul[2 * ib + 1] = static_cast<int16_t>(2 * ((s >> (sh + 3)) & 7) + 1);
                const int h0 = b[32 + 2 * ib], h1 = b[33 + 2 * ib];
                const int idx[4] = {b[4 * ib + 0] | ((h0 << 8) & 0x700), b[4 * ib + 1] | ((h0 << 4) & 0x700),
                                    b[4 * ib + 2] | ((h1 << 8) & 0x700), b[4 * ib + 3] | ((h1 << 4) & 0x700)};
                const int ds[4]  = {(h0 & 0x08) ? -1 : 1, (h0 & 0x80) ? -1 : 1, (h1 & 0x08) ? -1 : 1,
                                    (h1 & 0x80) ? -1 : 1};
                for (int l = 0; l < 4; ++l) {
                    const uint64_t grid = mq::books.ternaryRows[idx[l]];
                    int8_t *       wo   = wb + 32 * ib + 8 * l;
                    for (int j = 0; j < 8; ++j) {
                        wo[j] = static_cast<int8_t>(8 * static_cast<int>(static_cast<int8_t>(hs_grid_byte(grid, j))) + ds[l]);
                    }
                }
            }
            hs_run_iq_scalar_block(wb, mul, fd, i, ap, t0, tn, acc);
        }
        for (int64_t t = 0; t < tn; ++t) y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
    }
}

static void gemm_iq4_xs_rows_scalar(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                    int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb = ap.nb;
    float         acc[k_batch_tile][8];
    int8_t        wb[256];
    int16_t       mul[16];
    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) prefetch_t2(p + rb);
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 2 < nb) prefetch_t2(p + static_cast<size_t>(i + 2) * 136u);
            const uint8_t * b  = p + static_cast<size_t>(i) * 136u;
            const float     fd = k_fp16_at(b);
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            const uint16_t shi = k_le16(b + 2);
            for (int ib = 0; ib < 8; ++ib) {
                const int ls    = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((shi >> (2 * ib)) & 3) << 4);
                mul[2 * ib]     = static_cast<int16_t>(ls - 32);
                mul[2 * ib + 1] = static_cast<int16_t>(ls - 32);
                const uint8_t * q = b + 8 + 16 * ib;
                for (int j = 0; j < 16; ++j) {
                    wb[32 * ib + j]      = mq::grids.curveLevels[q[j] & 0xF];
                    wb[32 * ib + 16 + j] = mq::grids.curveLevels[q[j] >> 4];
                }
            }
            hs_run_iq_scalar_block(wb, mul, fd, i, ap, t0, tn, acc);
        }
        for (int64_t t = 0; t < tn; ++t) y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
    }
}

static void fitq_strip_scalar(int8_t code, const uint8_t * strip_data, int64_t K, const int8_t * a_q,
                              const int32_t * xsum, int64_t nt, int32_t * acc_out) {
    (void) xsum;
    std::memset(acc_out, 0, static_cast<size_t>(nt * 16) * sizeof(int32_t));
    if (code < 0) {
        for (int64_t t = 0; t < nt; ++t) {
            const int8_t * aq = a_q + t * K;
            for (int64_t r = 0; r < 16; ++r) {
                const uint8_t * u = strip_data + static_cast<size_t>(r) * static_cast<size_t>(K);
                if (r + 1 < 16) {
                    prefetch_t2(u + K);
                }
                int32_t s = 0;
                for (int64_t c = 0; c < K; ++c) {
                    s += static_cast<int32_t>(u[c]) * static_cast<int32_t>(aq[c]);
                }
                acc_out[t * 16 + r] = s;
            }
        }
        return;
    }
    const fitq_code_info * ci      = fitq_code_spec(code);
    const int64_t          tiles_k = K / 16;
    const size_t           tstride = static_cast<size_t>(ci->W) * 4u;
    uint32_t               words[48];
    uint8_t                qtile[256];
    for (int64_t tc = 0; tc < tiles_k; ++tc) {
        if (tc + 4 < tiles_k) {
            prefetch_t2(strip_data + static_cast<size_t>(tc + 4) * tstride);
        }
        std::memcpy(words, strip_data + static_cast<size_t>(tc) * tstride, tstride);
        fitq_decode_tile_u8(code, words, qtile);
        for (int64_t t = 0; t < nt; ++t) {
            const int8_t * aq = a_q + t * K + tc * 16;
            for (int r = 0; r < 16; ++r) {
                int32_t s = 0;
                for (int c = 0; c < 16; ++c) {
                    s += static_cast<int32_t>(qtile[r * 16 + c]) * static_cast<int32_t>(aq[c]);
                }
                acc_out[t * 16 + r] += s;
            }
        }
    }
}

// --- AVX2 kernels (prefetched, multi-row T = 1..8 batched decode-once) ---

#if Q4_HS_CAN_AVX2

Q4_HS_AVX2_INL __m256i ld256_a2(const void * p) { return _mm256_loadu_si256(static_cast<const __m256i *>(p)); }
Q4_HS_AVX2_INL __m128i ld128_a2(const void * p) { return _mm_loadu_si128(static_cast<const __m128i *>(p)); }

Q4_HS_AVX2_INL int32_t hsum_i32_a2(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s         = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s         = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

Q4_HS_AVX2_INL __m256i hsum8x8_a2(const __m256i v[8]) {
    const __m256i a0 = _mm256_hadd_epi32(v[0], v[1]);
    const __m256i a1 = _mm256_hadd_epi32(v[2], v[3]);
    const __m256i a2 = _mm256_hadd_epi32(v[4], v[5]);
    const __m256i a3 = _mm256_hadd_epi32(v[6], v[7]);
    const __m256i b0 = _mm256_hadd_epi32(a0, a1);
    const __m256i b1 = _mm256_hadd_epi32(a2, a3);
    const __m256i lo = _mm256_permute2x128_si256(b0, b1, 0x20);
    const __m256i hi = _mm256_permute2x128_si256(b0, b1, 0x31);
    return _mm256_add_epi32(lo, hi);
}

Q4_HS_AVX2_FN void gemm_q4_0_rows_avx2(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                       int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb     = ap.nb;
    const int64_t nb8    = (nb / 8) * 8;
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m256        acc[k_batch_tile];
    __m256i       nib[8];
    uint16_t      dh[8];

    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) {
            prefetch_t2(p + rb);
        }
        for (int64_t t = 0; t < tn; ++t) {
            acc[t] = _mm256_setzero_ps();
        }
        for (int64_t i = 0; i < nb8; i += 8) {
            if (hs_skip_group_fp16(ap, t0, tn, i, 8, p, nullptr, 18u)) {
                continue;
            }
            if (i + 16 < nb) {
                const size_t pf = static_cast<size_t>(i + 16) * 18u;
                if (pf < rb) {
                    prefetch_t2(p + pf);
                }
                if (pf + 128u < rb) {
                    prefetch_t2(p + pf + 128u);
                }
            }
            for (int k = 0; k < 8; ++k) {
                const uint8_t * b  = p + static_cast<size_t>(i + k) * 18u;
                dh[k]              = k_le16(b);
                const __m128i x16  = ld128_a2(b + 2);
                const __m128i lo   = _mm_and_si128(x16, mask0f);
                const __m128i hi   = _mm_and_si128(_mm_srli_epi16(x16, 4), mask0f);
                nib[k]             = _mm256_set_m128i(hi, lo);
            }
            const __m256 fd8 = _mm256_cvtph_ps(ld128_a2(dh));
            for (int64_t t = 0; t < tn; ++t) {
                const int8_t *  qt = ap.q.data() + (t0 + t) * ap.n + 32 * i;
                const float *   dt = ap.d.data() + (t0 + t) * nb + i;
                const int16_t * st = ap.s.data() + (t0 + t) * nb + i;
                __m256i         v[8];
                for (int k = 0; k < 8; ++k) {
                    v[k] = _mm256_madd_epi16(_mm256_maddubs_epi16(nib[k], ld256_a2(qt + 32 * k)), ones16);
                }
                const __m256i s8_8 = _mm256_slli_epi32(_mm256_cvtepi16_epi32(ld128_a2(st)), 3);
                const __m256  is8  = _mm256_cvtepi32_ps(_mm256_sub_epi32(hsum8x8_a2(v), s8_8));
                const __m256  dx8  = _mm256_loadu_ps(dt);
                acc[t]             = _mm256_add_ps(acc[t], _mm256_mul_ps(_mm256_mul_ps(fd8, dx8), is8));
            }
        }
        for (int64_t t = 0; t < tn; ++t) {
            float s8[8];
            _mm256_storeu_ps(s8, acc[t]);
            for (int64_t i = nb8; i < nb; ++i) {
                const uint8_t * b   = p + static_cast<size_t>(i) * 18u;
                if (hs_skip_block(ap, t0 + t, 1, i, k_fp16_at(b))) {
                    continue;
                }
                const __m128i   x16 = ld128_a2(b + 2);
                const __m256i   nv  = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(x16, 4), mask0f),
                                                       _mm_and_si128(x16, mask0f));
                const __m256i   qv  = ld256_a2(ap.q.data() + (t0 + t) * ap.n + 32 * i);
                const int32_t   us  = hsum_i32_a2(_mm256_madd_epi16(_mm256_maddubs_epi16(nv, qv), ones16));
                const int32_t   is  = us - static_cast<int32_t>(ap.s[(t0 + t) * nb + i]) * 8;
                s8[i & 7]           = s8[i & 7] + (k_fp16_at(b) * ap.d[(t0 + t) * nb + i]) * static_cast<float>(is);
            }
            y[(t0 + t) * ys + r] = k_reduce8(s8);
        }
    }
}

Q4_HS_AVX2_FN void gemm_q8_0_rows_avx2(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                       int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb     = ap.nb;
    const int64_t nb8    = (nb / 8) * 8;
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256        acc[k_batch_tile];
    __m256i       u[8], sgn[8];
    uint16_t      dh[8];

    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) {
            prefetch_t2(p + rb);
        }
        for (int64_t t = 0; t < tn; ++t) {
            acc[t] = _mm256_setzero_ps();
        }
        for (int64_t i = 0; i < nb8; i += 8) {
            if (hs_skip_group_fp16(ap, t0, tn, i, 8, p, nullptr, 34u)) {
                continue;
            }
            if (i + 16 < nb) {
                prefetch_t2(p + static_cast<size_t>(i + 16) * 34u);
                prefetch_t2(p + static_cast<size_t>(i + 16) * 34u + 128u);
            }
            for (int k = 0; k < 8; ++k) {
                const uint8_t * b = p + static_cast<size_t>(i + k) * 34u;
                dh[k]             = k_le16(b);
                const __m256i wv  = ld256_a2(b + 2);
                u[k]              = _mm256_abs_epi8(wv);
                sgn[k]            = wv;
            }
            const __m256 fd8 = _mm256_cvtph_ps(ld128_a2(dh));
            for (int64_t t = 0; t < tn; ++t) {
                const int8_t * qt = ap.q.data() + (t0 + t) * ap.n + 32 * i;
                const float *  dt = ap.d.data() + (t0 + t) * nb + i;
                __m256i        v[8];
                for (int k = 0; k < 8; ++k) {
                    const __m256i qv = _mm256_sign_epi8(ld256_a2(qt + 32 * k), sgn[k]);
                    v[k]             = _mm256_madd_epi16(_mm256_maddubs_epi16(u[k], qv), ones16);
                }
                const __m256 is8 = _mm256_cvtepi32_ps(hsum8x8_a2(v));
                const __m256 dx8 = _mm256_loadu_ps(dt);
                acc[t]           = _mm256_add_ps(acc[t], _mm256_mul_ps(_mm256_mul_ps(fd8, dx8), is8));
            }
        }
        for (int64_t t = 0; t < tn; ++t) {
            float s8[8];
            _mm256_storeu_ps(s8, acc[t]);
            for (int64_t i = nb8; i < nb; ++i) {
                const uint8_t * b  = p + static_cast<size_t>(i) * 34u;
                if (hs_skip_block(ap, t0 + t, 1, i, k_fp16_at(b))) {
                    continue;
                }
                const __m256i   wv = ld256_a2(b + 2);
                const __m256i   qv = _mm256_sign_epi8(ld256_a2(ap.q.data() + (t0 + t) * ap.n + 32 * i), wv);
                const int32_t   is = hsum_i32_a2(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(wv), qv), ones16));
                s8[i & 7]          = s8[i & 7] + (k_fp16_at(b) * ap.d[(t0 + t) * nb + i]) * static_cast<float>(is);
            }
            y[(t0 + t) * ys + r] = k_reduce8(s8);
        }
    }
}

Q4_HS_AVX2_FN void gemm_mxfp4_rows_avx2(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                        int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb     = ap.nb;
    const int64_t nb8    = (nb / 8) * 8;
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i lut    = _mm256_broadcastsi128_si256(ld128_a2(mq::fp4.twiceE2M1));
    const __m128i m0f    = _mm_set1_epi8(0x0F);
    __m256        acc[k_batch_tile];
    __m256i       u[8], sgn[8];
    float         fd_arr[8];

    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) {
            prefetch_t2(p + rb);
        }
        for (int64_t t = 0; t < tn; ++t) {
            acc[t] = _mm256_setzero_ps();
        }
        for (int64_t i = 0; i < nb8; i += 8) {
            if (hs_tile_blocks_zero(ap, t0, tn, i, 8)) {
                continue;
            }
            if (i + 16 < nb) {
                prefetch_t2(p + static_cast<size_t>(i + 16) * 17u);
            }
            for (int k = 0; k < 8; ++k) {
                const uint8_t * b   = p + static_cast<size_t>(i + k) * 17u;
                fd_arr[k]           = hs_e8m0_half(b[0]);
                const __m128i   raw = ld128_a2(b + 1);
                const __m128i   lo  = _mm_and_si128(raw, m0f);
                const __m128i   hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
                const __m256i   nib = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
                const __m256i   wv  = _mm256_shuffle_epi8(lut, nib);
                u[k]                = _mm256_abs_epi8(wv);
                sgn[k]              = wv;
            }
            const __m256 fd8 = _mm256_loadu_ps(fd_arr);
            for (int64_t t = 0; t < tn; ++t) {
                const int8_t * qt = ap.q.data() + (t0 + t) * ap.n + 32 * i;
                const float *  dt = ap.d.data() + (t0 + t) * nb + i;
                __m256i        v[8];
                for (int k = 0; k < 8; ++k) {
                    const __m256i qv = _mm256_sign_epi8(ld256_a2(qt + 32 * k), sgn[k]);
                    v[k]             = _mm256_madd_epi16(_mm256_maddubs_epi16(u[k], qv), ones16);
                }
                const __m256 is8 = _mm256_cvtepi32_ps(hsum8x8_a2(v));
                const __m256 dx8 = _mm256_loadu_ps(dt);
                acc[t]           = _mm256_add_ps(acc[t], _mm256_mul_ps(_mm256_mul_ps(fd8, dx8), is8));
            }
        }
        for (int64_t t = 0; t < tn; ++t) {
            float s8[8];
            _mm256_storeu_ps(s8, acc[t]);
            for (int64_t i = nb8; i < nb; ++i) {
                const uint8_t * b   = p + static_cast<size_t>(i) * 17u;
                if (hs_tile_blocks_zero(ap, t0 + t, 1, i, 1)) {
                    continue;
                }
                const __m128i   raw = ld128_a2(b + 1);
                const __m128i   lo  = _mm_and_si128(raw, m0f);
                const __m128i   hi  = _mm_and_si128(_mm_srli_epi16(raw, 4), m0f);
                const __m256i   wv  = _mm256_shuffle_epi8(lut, _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1));
                const __m256i   qv  = _mm256_sign_epi8(ld256_a2(ap.q.data() + (t0 + t) * ap.n + 32 * i), wv);
                const int32_t   is  = hsum_i32_a2(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(wv), qv), ones16));
                s8[i & 7]           = s8[i & 7] + (hs_e8m0_half(b[0]) * ap.d[(t0 + t) * nb + i]) * static_cast<float>(is);
            }
            y[(t0 + t) * ys + r] = k_reduce8(s8);
        }
    }
}

Q4_HS_AVX2_FN void gemm_q4_k_rows_avx2(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                       int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb  = ap.nb;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    float         acc[k_batch_tile][8];
    __m256i       u[8], mv[8];
    int16_t       m2[16];

    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) {
            prefetch_t2(p + rb);
        }
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 2 < nb) {
                prefetch_t2(p + static_cast<size_t>(i + 2) * 144u);
                prefetch_t2(p + static_cast<size_t>(i + 2) * 144u + 64u);
            }
            const uint8_t * b  = p + static_cast<size_t>(i) * 144u;
            const float     fd = k_fp16_at(b);
            const float     fm = k_fp16_at(b + 2);
            if (hs_skip_block2(ap, t0, tn, i, fd, fm)) {
                continue;
            }
            for (int c = 0; c < 4; ++c) {
                int sc0, mn0, sc1, mn1;
                hs_scale_min_k4(b + 4, 2 * c, sc0, mn0);
                hs_scale_min_k4(b + 4, 2 * c + 1, sc1, mn1);
                mv[2 * c]         = _mm256_set1_epi16(static_cast<short>(sc0));
                mv[2 * c + 1]     = _mm256_set1_epi16(static_cast<short>(sc1));
                m2[4 * c]         = static_cast<int16_t>(mn0);
                m2[4 * c + 1]     = static_cast<int16_t>(mn0);
                m2[4 * c + 2]     = static_cast<int16_t>(mn1);
                m2[4 * c + 3]     = static_cast<int16_t>(mn1);
                const __m256i q   = ld256_a2(b + 16 + 32 * c);
                u[2 * c]          = _mm256_and_si256(q, m0f);
                u[2 * c + 1]      = _mm256_and_si256(_mm256_srli_epi16(q, 4), m0f);
            }
            const __m256i mn = ld256_a2(m2);
            for (int64_t t = 0; t < tn; ++t) {
                const int8_t *  q   = ap.q.data() + (t0 + t) * ap.n + 256 * i;
                const int16_t * s16 = ap.s.data() + (t0 + t) * ap.s_per + 16 * i;
                const float     dx  = ap.d[(t0 + t) * nb + i];
                __m256i         sum = _mm256_setzero_si256();
                for (int k = 0; k < 8; ++k) {
                    const __m256i p16 = _mm256_maddubs_epi16(u[k], ld256_a2(q + 32 * k));
                    sum               = _mm256_add_epi32(sum, _mm256_madd_epi16(p16, mv[k]));
                }
                const int32_t isum = hsum_i32_a2(sum);
                const int32_t msum = hsum_i32_a2(_mm256_madd_epi16(ld256_a2(s16), mn));
                const float   rv   = (fd * dx) * static_cast<float>(isum) - (fm * dx) * static_cast<float>(msum);
                acc[t][i & 7]      = acc[t][i & 7] + rv;
            }
        }
        for (int64_t t = 0; t < tn; ++t) {
            y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
        }
    }
}

Q4_HS_AVX2_FN void gemm_q6_k_rows_avx2(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                       int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb  = ap.nb;
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i c32 = _mm256_set1_epi8(32);
    float         acc[k_batch_tile][8];
    __m256i       u[8], sgn[8], mv[8];

    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) {
            prefetch_t2(p + rb);
        }
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 2 < nb) {
                prefetch_t2(p + static_cast<size_t>(i + 2) * 210u);
                prefetch_t2(p + static_cast<size_t>(i + 2) * 210u + 128u);
            }
            const uint8_t * b  = p + static_cast<size_t>(i) * 210u;
            const float     fd = k_fp16_at(b + 208);
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            for (int k = 0; k < 8; ++k) {
                const __m128i m_lo = _mm_set1_epi16(static_cast<short>(static_cast<int8_t>(b[192 + 2 * k])));
                const __m128i m_hi = _mm_set1_epi16(static_cast<short>(static_cast<int8_t>(b[192 + 2 * k + 1])));
                mv[k]              = _mm256_inserti128_si256(_mm256_castsi128_si256(m_lo), m_hi, 1);
            }
            for (int h = 0; h < 2; ++h) {
                const __m256i ql0 = ld256_a2(b + 64 * h);
                const __m256i ql1 = ld256_a2(b + 64 * h + 32);
                const __m256i qh  = ld256_a2(b + 128 + 32 * h);

                const __m256i w0 = _mm256_sub_epi8(
                    _mm256_or_si256(_mm256_and_si256(ql0, m0f),
                                    _mm256_slli_epi16(_mm256_and_si256(qh, m03), 4)),
                    c32);
                const __m256i w1 = _mm256_sub_epi8(
                    _mm256_or_si256(_mm256_and_si256(ql1, m0f),
                                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m03), 4)),
                    c32);
                const __m256i w2 = _mm256_sub_epi8(
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m0f),
                                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m03), 4)),
                    c32);
                const __m256i w3 = _mm256_sub_epi8(
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m0f),
                                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m03), 4)),
                    c32);
                sgn[4 * h + 0] = w0; u[4 * h + 0] = _mm256_abs_epi8(w0);
                sgn[4 * h + 1] = w1; u[4 * h + 1] = _mm256_abs_epi8(w1);
                sgn[4 * h + 2] = w2; u[4 * h + 2] = _mm256_abs_epi8(w2);
                sgn[4 * h + 3] = w3; u[4 * h + 3] = _mm256_abs_epi8(w3);
            }
            for (int64_t t = 0; t < tn; ++t) {
                const int8_t * q   = ap.q.data() + (t0 + t) * ap.n + 256 * i;
                const float    dx  = ap.d[(t0 + t) * nb + i];
                __m256i        sum = _mm256_setzero_si256();
                for (int k = 0; k < 8; ++k) {
                    const __m256i qv  = _mm256_sign_epi8(ld256_a2(q + 32 * k), sgn[k]);
                    const __m256i p16 = _mm256_maddubs_epi16(u[k], qv);
                    sum               = _mm256_add_epi32(sum, _mm256_madd_epi16(p16, mv[k]));
                }
                acc[t][i & 7] = acc[t][i & 7] + (fd * dx) * static_cast<float>(hsum_i32_a2(sum));
            }
        }
        for (int64_t t = 0; t < tn; ++t) {
            y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
        }
    }
}

Q4_HS_AVX2_INL __m256i fitq_acc_pair_a2(__m256i acc, __m256i u, __m256i a, __m256i v80, __m256i ones16) {
    const __m256i vs  = _mm256_xor_si256(u, v80);
    const __m256i vu  = _mm256_abs_epi8(vs);
    const __m256i vas = _mm256_sign_epi8(a, vs);
    const __m256i p16 = _mm256_maddubs_epi16(vu, vas);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones16));
}

Q4_HS_AVX2_INL void fitq_store_pair_a2(__m256i acc, int32_t bias, int32_t * out) {
    const __m256i s1 = _mm256_hadd_epi32(acc, acc);
    const __m256i s2 = _mm256_hadd_epi32(s1, s1);
    out[0]           = _mm256_cvtsi256_si32(s2) + bias;
    out[1]           = _mm256_extract_epi32(s2, 4) + bias;
}

template <int8_t Code>
Q4_HS_AVX2_INL void fitq_decode_tile_a2(const uint8_t * tile_ptr, __m256i qrows[8]) {
    if constexpr (Code == 0) {
        const __m256i vK = _mm256_setr_epi32(static_cast<int>(0x229C08B7u), static_cast<int>(0x1721C301u),
                                             static_cast<int>(0x1CBE79B1u), static_cast<int>(0xEF93FDEDu),
                                             static_cast<int>(0x229C08B7u), static_cast<int>(0x1721C301u),
                                             static_cast<int>(0x1CBE79B1u), static_cast<int>(0xEF93FDEDu));
        const __m256i vM      = _mm256_set1_epi32(static_cast<int>(0x87878787u));
        const __m256i shuf_k8 = _mm256_setr_epi8(7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7,
                                                 7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7);
        const __m128i w_lo = ld128_a2(tile_ptr);
        const __m128i w_hi = ld128_a2(tile_ptr + 48);
        for (int pair = 0; pair < 8; ++pair) {
            const __m128i lo = (pair == 0)
                                   ? _mm_alignr_epi8(w_lo, w_hi, 12)
                                   : _mm_loadl_epi64(reinterpret_cast<const __m128i *>(tile_ptr + 4 * (2 * pair - 1)));
            const __m128i hi = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(tile_ptr + 4 * (2 * pair)));
            const __m256i vx = _mm256_shuffle_epi8(_mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1), shuf_k8);
            const __m256i p  = _mm256_mullo_epi32(vx, vK);
            const __m256i y  = _mm256_and_si256(p, vM);
            qrows[pair]      = _mm256_add_epi32(p, _mm256_add_epi32(y, _mm256_slli_epi32(y, 4)));
        }
    } else if constexpr (Code == 4) {
        const __m256i vK0 = _mm256_setr_epi32(static_cast<int>(0xA4B0A0D3u), static_cast<int>(0x56A38BFBu),
                                              static_cast<int>(0x67BC822Du), static_cast<int>(0xED744423u),
                                              static_cast<int>(0xA4B0A0D3u), static_cast<int>(0x56A38BFBu),
                                              static_cast<int>(0x67BC822Du), static_cast<int>(0xED744423u));
        const __m256i vK1 = _mm256_setr_epi32(static_cast<int>(0xCA260199u), static_cast<int>(0xE0A3BAE7u),
                                              static_cast<int>(0x30541CA5u), static_cast<int>(0x6764AA37u),
                                              static_cast<int>(0xCA260199u), static_cast<int>(0xE0A3BAE7u),
                                              static_cast<int>(0x30541CA5u), static_cast<int>(0x6764AA37u));
        const __m256i v0F     = _mm256_set1_epi32(0x0F0F0F0F);
        const __m256i v03     = _mm256_set1_epi32(0x03030303);
        const __m256i shuf_k8 = _mm256_setr_epi8(7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7,
                                                 7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7);
        const __m256i idx_f2  = _mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1);
        const __m256i sh_f2   = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
        const __m128i w_lo    = ld128_a2(tile_ptr);
        const __m128i w_hi    = ld128_a2(tile_ptr + 48);
        const uint8_t * wf    = tile_ptr + 64;
        for (int pair = 0; pair < 8; ++pair) {
            const __m128i lo = (pair == 0)
                                   ? _mm_alignr_epi8(w_lo, w_hi, 12)
                                   : _mm_loadl_epi64(reinterpret_cast<const __m128i *>(tile_ptr + 4 * (2 * pair - 1)));
            const __m128i hi = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(tile_ptr + 4 * (2 * pair)));
            const __m256i vx = _mm256_shuffle_epi8(_mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1), shuf_k8);
            const __m256i a  = _mm256_mullo_epi32(vx, vK0);
            const __m256i b  = _mm256_mullo_epi32(vx, vK1);
            const __m256i cv = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_and_si256(a, v0F), _mm256_and_si256(_mm256_srli_epi32(a, 4), v0F)),
                _mm256_and_si256(b, v0F));
            const __m256i vf = _mm256_and_si256(
                _mm256_srlv_epi32(
                    _mm256_permutevar8x32_epi32(
                        _mm256_broadcastq_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(wf + 8 * pair))),
                        idx_f2),
                    sh_f2),
                v03);
            qrows[pair] = _mm256_add_epi32(cv, _mm256_slli_epi32(vf, 2));
        }
    } else {
        uint32_t words[48];
        uint8_t  qtile[256];
        const fitq_code_info * ci = fitq_code_spec(Code);
        std::memcpy(words, tile_ptr, static_cast<size_t>(ci->W) * 4u);
        fitq_decode_tile_u8(Code, words, qtile);
        for (int pair = 0; pair < 8; ++pair) {
            qrows[pair] = ld256_a2(qtile + 32 * pair);
        }
    }
}

template <int8_t Code>
Q4_HS_AVX2_FN void fitq_strip_avx2_impl(const uint8_t * strip_data, int64_t K, const int8_t * a_q,
                                        const int32_t * xsum, int64_t nt, int32_t * acc_out) {
    constexpr int    kW[7]   = {16, 20, 24, 28, 32, 40, 48};
    constexpr size_t tstride = (Code >= 0) ? static_cast<size_t>(kW[Code >= 0 ? Code : 0]) * 4u : 0u;
    const int64_t    tiles_k = K / 16;
    const __m256i    v80     = _mm256_set1_epi8(static_cast<char>(0x80u));
    const __m256i    ones16  = _mm256_set1_epi16(1);

    for (int64_t t0 = 0; t0 < nt; t0 += k_batch_tile) {
        const int64_t tn = (nt - t0) < k_batch_tile ? (nt - t0) : k_batch_tile;
        __m256i       acc[k_batch_tile][8];
        for (int64_t t = 0; t < tn; ++t) {
            for (int p = 0; p < 8; ++p) {
                acc[t][p] = _mm256_setzero_si256();
            }
        }
        for (int64_t tc = 0; tc < tiles_k; ++tc) {
            __m256i qrows[8];
            if constexpr (Code < 0) {
                if (tc + 4 < tiles_k) {
                    prefetch_t2(strip_data + static_cast<size_t>(tc + 4) * 16u);
                    prefetch_t2(strip_data + 8u * static_cast<size_t>(K) + static_cast<size_t>(tc + 4) * 16u);
                }
                for (int p = 0; p < 8; ++p) {
                    const __m128i lo = ld128_a2(strip_data + static_cast<size_t>(2 * p + 0) * static_cast<size_t>(K) +
                                                static_cast<size_t>(tc) * 16u);
                    const __m128i hi = ld128_a2(strip_data + static_cast<size_t>(2 * p + 1) * static_cast<size_t>(K) +
                                                static_cast<size_t>(tc) * 16u);
                    qrows[p]         = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
                }
            } else {
                if (tc + 4 < tiles_k) {
                    prefetch_t2(strip_data + static_cast<size_t>(tc + 4) * tstride);
                }
                fitq_decode_tile_a2<Code>(strip_data + static_cast<size_t>(tc) * tstride, qrows);
            }
            for (int64_t t = 0; t < tn; ++t) {
                const __m256i va = _mm256_broadcastsi128_si256(ld128_a2(a_q + (t0 + t) * K + tc * 16));
                for (int p = 0; p < 8; ++p) {
                    acc[t][p] = fitq_acc_pair_a2(acc[t][p], qrows[p], va, v80, ones16);
                }
            }
        }
        for (int64_t t = 0; t < tn; ++t) {
            const int32_t bt = 128 * xsum[t0 + t];
            for (int p = 0; p < 8; ++p) {
                fitq_store_pair_a2(acc[t][p], bt, acc_out + (t0 + t) * 16 + 2 * p);
            }
        }
    }
}

static void fitq_strip_avx2_dispatch(int8_t code, const uint8_t * strip_data, int64_t K, const int8_t * a_q,
                                     const int32_t * xsum, int64_t nt, int32_t * acc_out) {
    switch (code) {
        case -1: fitq_strip_avx2_impl<-1>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 0:  fitq_strip_avx2_impl<0>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 1:  fitq_strip_avx2_impl<1>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 2:  fitq_strip_avx2_impl<2>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 3:  fitq_strip_avx2_impl<3>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 4:  fitq_strip_avx2_impl<4>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 5:  fitq_strip_avx2_impl<5>(strip_data, K, a_q, xsum, nt, acc_out); return;
        default: fitq_strip_avx2_impl<6>(strip_data, K, a_q, xsum, nt, acc_out); return;
    }
}

Q4_HS_AVX2_INL __m256i bits_to_mask_a2(uint32_t bits) {
    const __m256i shuf = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3,
                                          3, 3, 3, 3, 3, 3);
    const __m256i bit  = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ULL));
    const __m256i v    = _mm256_shuffle_epi8(_mm256_set1_epi32(static_cast<int>(bits)), shuf);
    return _mm256_cmpeq_epi8(_mm256_and_si256(v, bit), bit);
}

Q4_HS_AVX2_INL __m256i sign_op_a2(__m256i neg) { return _mm256_or_si256(neg, _mm256_set1_epi8(1)); }

Q4_HS_AVX2_INL __m256i mul2_a2(int lo, int hi) {
    return _mm256_set_m128i(_mm_set1_epi16(static_cast<short>(hi)), _mm_set1_epi16(static_cast<short>(lo)));
}

Q4_HS_AVX2_INL __m256i iq1_w_a2(__m256i g, __m256i delta) {
    return _mm256_add_epi8(_mm256_and_si256(_mm256_slli_epi16(g, 3), _mm256_set1_epi8(static_cast<char>(0xF8))), delta);
}

Q4_HS_AVX2_INL void hs_run_iq_avx2_block(const __m256i u[8], const __m256i ws[8], const __m256i mv[8], float fd,
                                         int64_t i, const ActPack & ap, int64_t t0, int64_t tn,
                                         float acc[k_batch_tile][8]) {
    const int64_t nb = ap.nb;
    for (int64_t t = 0; t < tn; ++t) {
        const int8_t * q   = ap.q.data() + (t0 + t) * ap.n + 256 * i;
        const float    dx  = ap.d[(t0 + t) * nb + i];
        __m256i        sum = _mm256_setzero_si256();
        for (int j = 0; j < 8; ++j) {
            const __m256i qv  = _mm256_sign_epi8(ld256_a2(q + 32 * j), ws[j]);
            const __m256i p16 = _mm256_maddubs_epi16(u[j], qv);
            sum               = _mm256_add_epi32(sum, _mm256_madd_epi16(p16, mv[j]));
        }
        acc[t][i & 7] = acc[t][i & 7] + (fd * dx) * static_cast<float>(hsum_i32_a2(sum));
    }
}

Q4_HS_AVX2_FN void gemm_iq2_xxs_rows_avx2(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                          int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb = ap.nb;
    if (tn == 1) {
        const int8_t * q0   = ap.q.data() + t0 * ap.n;
        const float *  d0   = ap.d.data() + t0 * nb;
        float *        yout = y + t0 * ys;
        int64_t        r    = r0;
        for (; r + 1 < r1; r += 2) {
            const uint8_t * p0      = w + static_cast<size_t>(r) * rb;
            const uint8_t * p1      = p0 + rb;
            float           acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            float           acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int64_t i = 0; i < nb; ++i) {
                if (i + 2 < nb) {
                    prefetch_t2(p0 + static_cast<size_t>(i + 2) * 66u);
                    prefetch_t2(p1 + static_cast<size_t>(i + 2) * 66u);
                }
                const uint8_t * b0  = p0 + static_cast<size_t>(i) * 66u;
                const uint8_t * b1  = p1 + static_cast<size_t>(i) * 66u;
                const float     fd0 = k_fp16_at(b0) * 0.125f;
                const float     fd1 = k_fp16_at(b1) * 0.125f;
                if (hs_skip_block2(ap, t0, 1, i, fd0, fd1)) {
                    continue;
                }
                const int8_t * qi   = q0 + 256 * i;
                __m256i        sum0 = _mm256_setzero_si256();
                __m256i        sum1 = _mm256_setzero_si256();
                for (int j = 0; j < 8; ++j) {
                    const __m256i qx = ld256_a2(qi + 32 * j);

                    const uint8_t * g0   = b0 + 2 + 8 * j;
                    const uint32_t  aux0 = k_le32(g0 + 4);
                    const __m256i   u0   = _mm256_setr_epi64x(static_cast<long long>(mq::grids.twoRows256[g0[0]]),
                                                              static_cast<long long>(mq::grids.twoRows256[g0[1]]),
                                                              static_cast<long long>(mq::grids.twoRows256[g0[2]]),
                                                              static_cast<long long>(mq::grids.twoRows256[g0[3]]));
                    const __m256i   ws0  = sign_op_a2(_mm256_setr_epi64x(
                        static_cast<long long>(mq::signs.laneMask[aux0 & 127u]),
                        static_cast<long long>(mq::signs.laneMask[(aux0 >> 7) & 127u]),
                        static_cast<long long>(mq::signs.laneMask[(aux0 >> 14) & 127u]),
                        static_cast<long long>(mq::signs.laneMask[(aux0 >> 21) & 127u])));
                    const __m256i   mv0  = _mm256_set1_epi16(static_cast<short>(2 * static_cast<int>(aux0 >> 28) + 1));
                    sum0                 = _mm256_add_epi32(
                        sum0, _mm256_madd_epi16(_mm256_maddubs_epi16(u0, _mm256_sign_epi8(qx, ws0)), mv0));

                    const uint8_t * g1   = b1 + 2 + 8 * j;
                    const uint32_t  aux1 = k_le32(g1 + 4);
                    const __m256i   u1   = _mm256_setr_epi64x(static_cast<long long>(mq::grids.twoRows256[g1[0]]),
                                                              static_cast<long long>(mq::grids.twoRows256[g1[1]]),
                                                              static_cast<long long>(mq::grids.twoRows256[g1[2]]),
                                                              static_cast<long long>(mq::grids.twoRows256[g1[3]]));
                    const __m256i   ws1  = sign_op_a2(_mm256_setr_epi64x(
                        static_cast<long long>(mq::signs.laneMask[aux1 & 127u]),
                        static_cast<long long>(mq::signs.laneMask[(aux1 >> 7) & 127u]),
                        static_cast<long long>(mq::signs.laneMask[(aux1 >> 14) & 127u]),
                        static_cast<long long>(mq::signs.laneMask[(aux1 >> 21) & 127u])));
                    const __m256i   mv1  = _mm256_set1_epi16(static_cast<short>(2 * static_cast<int>(aux1 >> 28) + 1));
                    sum1                 = _mm256_add_epi32(
                        sum1, _mm256_madd_epi16(_mm256_maddubs_epi16(u1, _mm256_sign_epi8(qx, ws1)), mv1));
                }
                const float dx = d0[i];
                acc0[i & 7]    = acc0[i & 7] + (fd0 * dx) * static_cast<float>(hsum_i32_a2(sum0));
                acc1[i & 7]    = acc1[i & 7] + (fd1 * dx) * static_cast<float>(hsum_i32_a2(sum1));
            }
            yout[r]     = k_reduce8(acc0);
            yout[r + 1] = k_reduce8(acc1);
        }
        for (; r < r1; ++r) {
            const uint8_t * p      = w + static_cast<size_t>(r) * rb;
            float           acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int64_t i = 0; i < nb; ++i) {
                if (i + 2 < nb) prefetch_t2(p + static_cast<size_t>(i + 2) * 66u);
                const uint8_t * b  = p + static_cast<size_t>(i) * 66u;
                const float     fd = k_fp16_at(b) * 0.125f;
                if (hs_skip_block(ap, t0, 1, i, fd)) {
                    continue;
                }
                const int8_t * qi  = q0 + 256 * i;
                __m256i        sum = _mm256_setzero_si256();
                for (int j = 0; j < 8; ++j) {
                    const uint8_t * g   = b + 2 + 8 * j;
                    const uint32_t  aux = k_le32(g + 4);
                    const __m256i   uj  = _mm256_setr_epi64x(static_cast<long long>(mq::grids.twoRows256[g[0]]),
                                                             static_cast<long long>(mq::grids.twoRows256[g[1]]),
                                                             static_cast<long long>(mq::grids.twoRows256[g[2]]),
                                                             static_cast<long long>(mq::grids.twoRows256[g[3]]));
                    const __m256i   wsj = sign_op_a2(_mm256_setr_epi64x(
                        static_cast<long long>(mq::signs.laneMask[aux & 127u]),
                        static_cast<long long>(mq::signs.laneMask[(aux >> 7) & 127u]),
                        static_cast<long long>(mq::signs.laneMask[(aux >> 14) & 127u]),
                        static_cast<long long>(mq::signs.laneMask[(aux >> 21) & 127u])));
                    const __m256i   mvj = _mm256_set1_epi16(static_cast<short>(2 * static_cast<int>(aux >> 28) + 1));
                    const __m256i   qv  = _mm256_sign_epi8(ld256_a2(qi + 32 * j), wsj);
                    sum                 = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_maddubs_epi16(uj, qv), mvj));
                }
                acc[i & 7] = acc[i & 7] + (fd * d0[i]) * static_cast<float>(hsum_i32_a2(sum));
            }
            yout[r] = k_reduce8(acc);
        }
        return;
    }

    float   acc[k_batch_tile][8];
    __m256i u[8], ws[8], mv[8];
    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) prefetch_t2(p + rb);
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 2 < nb) prefetch_t2(p + static_cast<size_t>(i + 2) * 66u);
            const uint8_t * b  = p + static_cast<size_t>(i) * 66u;
            const float     fd = k_fp16_at(b) * 0.125f;
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            for (int j = 0; j < 8; ++j) {
                const uint8_t * g   = b + 2 + 8 * j;
                const uint32_t  aux = k_le32(g + 4);
                u[j] = _mm256_setr_epi64x(static_cast<long long>(mq::grids.twoRows256[g[0]]),
                                          static_cast<long long>(mq::grids.twoRows256[g[1]]),
                                          static_cast<long long>(mq::grids.twoRows256[g[2]]),
                                          static_cast<long long>(mq::grids.twoRows256[g[3]]));
                ws[j] = sign_op_a2(_mm256_setr_epi64x(static_cast<long long>(mq::signs.laneMask[aux & 127u]),
                                                      static_cast<long long>(mq::signs.laneMask[(aux >> 7) & 127u]),
                                                      static_cast<long long>(mq::signs.laneMask[(aux >> 14) & 127u]),
                                                      static_cast<long long>(mq::signs.laneMask[(aux >> 21) & 127u])));
                mv[j] = _mm256_set1_epi16(static_cast<short>(2 * static_cast<int>(aux >> 28) + 1));
            }
            hs_run_iq_avx2_block(u, ws, mv, fd, i, ap, t0, tn, acc);
        }
        for (int64_t t = 0; t < tn; ++t) y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
    }
}

Q4_HS_AVX2_FN void gemm_iq2_xs_rows_avx2(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                         int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb = ap.nb;
    float         acc[k_batch_tile][8];
    __m256i       u[8], ws[8], mv[8];
    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) prefetch_t2(p + rb);
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 2 < nb) prefetch_t2(p + static_cast<size_t>(i + 2) * 74u);
            const uint8_t * b  = p + static_cast<size_t>(i) * 74u;
            const float     fd = k_fp16_at(b) * 0.125f;
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            for (int j = 0; j < 8; ++j) {
                const uint8_t * v  = b + 2 + 8 * j;
                const int       v0 = k_le16(v), v1 = k_le16(v + 2), v2 = k_le16(v + 4), v3 = k_le16(v + 6);
                u[j] = _mm256_setr_epi64x(static_cast<long long>(mq::grids.twoRows512[v0 & 511]),
                                          static_cast<long long>(mq::grids.twoRows512[v1 & 511]),
                                          static_cast<long long>(mq::grids.twoRows512[v2 & 511]),
                                          static_cast<long long>(mq::grids.twoRows512[v3 & 511]));
                ws[j] = sign_op_a2(_mm256_setr_epi64x(static_cast<long long>(mq::signs.laneMask[v0 >> 9]),
                                                      static_cast<long long>(mq::signs.laneMask[v1 >> 9]),
                                                      static_cast<long long>(mq::signs.laneMask[v2 >> 9]),
                                                      static_cast<long long>(mq::signs.laneMask[v3 >> 9])));
                const int s = b[66 + j];
                mv[j]       = mul2_a2(2 * (s & 0xF) + 1, 2 * (s >> 4) + 1);
            }
            hs_run_iq_avx2_block(u, ws, mv, fd, i, ap, t0, tn, acc);
        }
        for (int64_t t = 0; t < tn; ++t) y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
    }
}

Q4_HS_AVX2_FN void gemm_iq2_s_rows_avx2(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                        int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb = ap.nb;
    float         acc[k_batch_tile][8];
    __m256i       u[8], ws[8], mv[8];
    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) prefetch_t2(p + rb);
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 2 < nb) prefetch_t2(p + static_cast<size_t>(i + 2) * 82u);
            const uint8_t * b  = p + static_cast<size_t>(i) * 82u;
            const float     fd = k_fp16_at(b) * 0.125f;
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            for (int j = 0; j < 8; ++j) {
                const uint8_t * qs = b + 2 + 4 * j;
                const int       qh = b[66 + j];
                u[j] = _mm256_setr_epi64x(static_cast<long long>(mq::grids.twoRows1024[qs[0] | ((qh << 8) & 0x300)]),
                                          static_cast<long long>(mq::grids.twoRows1024[qs[1] | ((qh << 6) & 0x300)]),
                                          static_cast<long long>(mq::grids.twoRows1024[qs[2] | ((qh << 4) & 0x300)]),
                                          static_cast<long long>(mq::grids.twoRows1024[qs[3] | ((qh << 2) & 0x300)]));
                ws[j]       = sign_op_a2(bits_to_mask_a2(k_le32(b + 34 + 4 * j)));
                const int s = b[74 + j];
                mv[j]       = mul2_a2(2 * (s & 0xF) + 1, 2 * (s >> 4) + 1);
            }
            hs_run_iq_avx2_block(u, ws, mv, fd, i, ap, t0, tn, acc);
        }
        for (int64_t t = 0; t < tn; ++t) y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
    }
}

Q4_HS_AVX2_FN void gemm_iq3_xxs_rows_avx2(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                          int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb = ap.nb;
    float         acc[k_batch_tile][8];
    __m256i       u[8], ws[8], mv[8];
    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) prefetch_t2(p + rb);
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 2 < nb) prefetch_t2(p + static_cast<size_t>(i + 2) * 98u);
            const uint8_t * b  = p + static_cast<size_t>(i) * 98u;
            const float     fd = k_fp16_at(b) * 0.25f;
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            for (int j = 0; j < 8; ++j) {
                const uint8_t * qs  = b + 2 + 8 * j;
                const uint32_t  aux = k_le32(b + 66 + 4 * j);
                u[j] = _mm256_setr_epi32(
                    static_cast<int>(mq::grids.threeRows256[qs[0]]), static_cast<int>(mq::grids.threeRows256[qs[1]]),
                    static_cast<int>(mq::grids.threeRows256[qs[2]]), static_cast<int>(mq::grids.threeRows256[qs[3]]),
                    static_cast<int>(mq::grids.threeRows256[qs[4]]), static_cast<int>(mq::grids.threeRows256[qs[5]]),
                    static_cast<int>(mq::grids.threeRows256[qs[6]]), static_cast<int>(mq::grids.threeRows256[qs[7]]));
                const uint32_t s32 = static_cast<uint32_t>(mq::signs.evenMask[aux & 127u]) |
                                     (static_cast<uint32_t>(mq::signs.evenMask[(aux >> 7) & 127u]) << 8) |
                                     (static_cast<uint32_t>(mq::signs.evenMask[(aux >> 14) & 127u]) << 16) |
                                     (static_cast<uint32_t>(mq::signs.evenMask[(aux >> 21) & 127u]) << 24);
                ws[j] = sign_op_a2(bits_to_mask_a2(s32));
                mv[j] = _mm256_set1_epi16(static_cast<short>(2 * (aux >> 28) + 1));
            }
            hs_run_iq_avx2_block(u, ws, mv, fd, i, ap, t0, tn, acc);
        }
        for (int64_t t = 0; t < tn; ++t) y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
    }
}

Q4_HS_AVX2_FN void gemm_iq3_s_rows_avx2(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                        int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb = ap.nb;
    float         acc[k_batch_tile][8];
    __m256i       u[8], ws[8], mv[8];
    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) prefetch_t2(p + rb);
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 2 < nb) prefetch_t2(p + static_cast<size_t>(i + 2) * 110u);
            const uint8_t * b  = p + static_cast<size_t>(i) * 110u;
            const float     fd = k_fp16_at(b);
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            for (int j = 0; j < 8; ++j) {
                const uint8_t * qs = b + 2 + 8 * j;
                const int       hb = b[66 + j];
                u[j] = _mm256_setr_epi32(
                    static_cast<int>(mq::grids.threeRows512[qs[0] | ((hb << 8) & 256)]),
                    static_cast<int>(mq::grids.threeRows512[qs[1] | ((hb << 7) & 256)]),
                    static_cast<int>(mq::grids.threeRows512[qs[2] | ((hb << 6) & 256)]),
                    static_cast<int>(mq::grids.threeRows512[qs[3] | ((hb << 5) & 256)]),
                    static_cast<int>(mq::grids.threeRows512[qs[4] | ((hb << 4) & 256)]),
                    static_cast<int>(mq::grids.threeRows512[qs[5] | ((hb << 3) & 256)]),
                    static_cast<int>(mq::grids.threeRows512[qs[6] | ((hb << 2) & 256)]),
                    static_cast<int>(mq::grids.threeRows512[qs[7] | ((hb << 1) & 256)]));
                ws[j]       = sign_op_a2(bits_to_mask_a2(k_le32(b + 74 + 4 * j)));
                const int s = (b[106 + (j >> 1)] >> (4 * (j & 1))) & 0xF;
                mv[j]       = _mm256_set1_epi16(static_cast<short>(1 + 2 * s));
            }
            hs_run_iq_avx2_block(u, ws, mv, fd, i, ap, t0, tn, acc);
        }
        for (int64_t t = 0; t < tn; ++t) y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
    }
}

Q4_HS_AVX2_FN void gemm_iq1_s_rows_avx2(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                        int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb = ap.nb;
    float         acc[k_batch_tile][8];
    __m256i       u[8], ws[8], mv[8];
    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) prefetch_t2(p + rb);
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 2 < nb) prefetch_t2(p + static_cast<size_t>(i + 2) * 50u);
            const uint8_t * b  = p + static_cast<size_t>(i) * 50u;
            const float     fd = k_fp16_at(b) * 0.125f;
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            for (int j = 0; j < 8; ++j) {
                const int       h = k_le16(b + 34 + 2 * j);
                const uint8_t * q = b + 2 + 4 * j;
                const __m256i   g = _mm256_setr_epi64x(
                    static_cast<long long>(mq::books.ternaryRows[q[0] | ((h << 8) & 0x700)]),
                    static_cast<long long>(mq::books.ternaryRows[q[1] | ((h << 5) & 0x700)]),
                    static_cast<long long>(mq::books.ternaryRows[q[2] | ((h << 2) & 0x700)]),
                    static_cast<long long>(mq::books.ternaryRows[q[3] | ((h >> 1) & 0x700)]));
                ws[j] = iq1_w_a2(g, _mm256_set1_epi8((h & 0x8000) ? static_cast<char>(-1) : static_cast<char>(1)));
                u[j]  = _mm256_abs_epi8(ws[j]);
                mv[j] = _mm256_set1_epi16(static_cast<short>(2 * ((h >> 12) & 7) + 1));
            }
            hs_run_iq_avx2_block(u, ws, mv, fd, i, ap, t0, tn, acc);
        }
        for (int64_t t = 0; t < tn; ++t) y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
    }
}

Q4_HS_AVX2_FN void gemm_iq1_m_rows_avx2(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                        int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb = ap.nb;
    float         acc[k_batch_tile][8];
    __m256i       u[8], ws[8], mv[8];
    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) prefetch_t2(p + rb);
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 2 < nb) prefetch_t2(p + static_cast<size_t>(i + 2) * 56u);
            const uint8_t * b = p + static_cast<size_t>(i) * 56u;
            uint16_t        sc[4];
            for (int k = 0; k < 4; ++k) sc[k] = k_le16(b + 48 + 2 * k);
            const uint16_t dbits = static_cast<uint16_t>(
                (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
            const float fd = k_fp16(dbits) * 0.125f;
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            for (int j = 0; j < 8; ++j) {
                const int       h0 = b[32 + 2 * j], h1 = b[33 + 2 * j];
                const uint8_t * q  = b + 4 * j;
                const __m256i   g  = _mm256_setr_epi64x(
                    static_cast<long long>(mq::books.ternaryRows[q[0] | ((h0 << 8) & 0x700)]),
                    static_cast<long long>(mq::books.ternaryRows[q[1] | ((h0 << 4) & 0x700)]),
                    static_cast<long long>(mq::books.ternaryRows[q[2] | ((h1 << 8) & 0x700)]),
                    static_cast<long long>(mq::books.ternaryRows[q[3] | ((h1 << 4) & 0x700)]));
                const long long neg = -1LL, pos = 0x0101010101010101LL;
                const __m256i   dl  = _mm256_setr_epi64x((h0 & 0x08) ? neg : pos, (h0 & 0x80) ? neg : pos,
                                                         (h1 & 0x08) ? neg : pos, (h1 & 0x80) ? neg : pos);
                ws[j]               = iq1_w_a2(g, dl);
                u[j]                = _mm256_abs_epi8(ws[j]);
                const int sh        = 6 * (j & 1);
                const int s         = sc[j >> 1];
                mv[j]               = mul2_a2(2 * ((s >> sh) & 7) + 1, 2 * ((s >> (sh + 3)) & 7) + 1);
            }
            hs_run_iq_avx2_block(u, ws, mv, fd, i, ap, t0, tn, acc);
        }
        for (int64_t t = 0; t < tn; ++t) y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
    }
}

Q4_HS_AVX2_FN void gemm_iq4_xs_rows_avx2(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                         int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb     = ap.nb;
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    const __m256i lut256 =
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(mq::grids.curveLevels)));
    float         acc[k_batch_tile][8];
    __m256i       u[8], ws[8], mv[8];

    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) prefetch_t2(p + rb);
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 2 < nb) {
                prefetch_t2(p + static_cast<size_t>(i + 2) * 136u);
                prefetch_t2(p + static_cast<size_t>(i + 2) * 136u + 64u);
            }
            const uint8_t * b  = p + static_cast<size_t>(i) * 136u;
            const float     fd = k_fp16_at(b);
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            const uint16_t shi = k_le16(b + 2);
            for (int ib = 0; ib < 8; ++ib) {
                const int     ls   = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((shi >> (2 * ib)) & 3) << 4);
                const __m128i q    = _mm_loadu_si128(reinterpret_cast<const __m128i *>(b + 8 + 16 * ib));
                const __m128i lo   = _mm_and_si128(q, m0f128);
                const __m128i hi   = _mm_and_si128(_mm_srli_epi16(q, 4), m0f128);
                const __m256i nibs = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
                ws[ib]             = _mm256_shuffle_epi8(lut256, nibs);
                u[ib]              = _mm256_abs_epi8(ws[ib]);
                mv[ib]             = _mm256_set1_epi16(static_cast<short>(ls - 32));
            }
            hs_run_iq_avx2_block(u, ws, mv, fd, i, ap, t0, tn, acc);
        }
        for (int64_t t = 0; t < tn; ++t) y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
    }
}

#endif  // Q4_HS_CAN_AVX2

// --- AVX-512 kernels (prefetched, multi-row T = 1..8 batched decode-once) ---

#if Q4_HS_CAN_AVX512

Q4_HS_AVX512_INL __m512i ld512_a5(const void * p) { return _mm512_loadu_si512(p); }
Q4_HS_AVX512_INL __m256i ld256_a5(const void * p) { return _mm256_loadu_si256(static_cast<const __m256i *>(p)); }
Q4_HS_AVX512_INL __m128i ld128_a5(const void * p) { return _mm_loadu_si128(static_cast<const __m128i *>(p)); }

Q4_HS_AVX512_INL __m512i join_a5(__m256i lo, __m256i hi) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

Q4_HS_AVX512_INL __m512i neg_q_a5(__m512i q, __mmask64 k) {
    return _mm512_mask_sub_epi8(q, k, _mm512_setzero_si512(), q);
}

Q4_HS_AVX512_INL int32_t hsum_i32_256_a5(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s         = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s         = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

Q4_HS_AVX512_INL int32_t hsum512_a5(__m512i v) {
    return hsum_i32_256_a5(_mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1)));
}

Q4_HS_AVX512_INL float hsum512_ps_a5(__m512 v) {
    const __m256 a = _mm256_add_ps(_mm512_castps512_ps256(v), _mm512_extractf32x8_ps(v, 1));
    __m128       s = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    s              = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s              = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

alignas(64) static constexpr int16_t k_iq_sc16[16] = {
    1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31};

Q4_HS_AVX512_INL void hs_iq_parity_masks4_a5(__m256i aux8, __mmask64 km[4]) {
    const __m256i s0   = _mm256_and_si256(aux8, _mm256_set1_epi32(0x0000007F));
    const __m256i s1   = _mm256_and_si256(_mm256_slli_epi32(aux8, 1), _mm256_set1_epi32(0x00007F00));
    const __m256i s2   = _mm256_and_si256(_mm256_slli_epi32(aux8, 2), _mm256_set1_epi32(0x007F0000));
    const __m256i s3   = _mm256_and_si256(_mm256_slli_epi32(aux8, 3), _mm256_set1_epi32(0x7F000000));
    const __m256i sb   = _mm256_or_si256(_mm256_or_si256(s0, s1), _mm256_or_si256(s2, s3));
    const __m256i kpar = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0));
    const __m256i plo  = _mm256_shuffle_epi8(kpar, _mm256_and_si256(sb, _mm256_set1_epi8(0x0F)));
    const __m256i phi  = _mm256_shuffle_epi8(kpar, _mm256_and_si256(_mm256_srli_epi16(sb, 4), _mm256_set1_epi8(0x07)));
    const __m256i sm   = _mm256_ternarylogic_epi32(sb, plo, phi, 0x96);
    const __m128i lo   = _mm256_castsi256_si128(sm);
    const __m128i hi   = _mm256_extracti128_si256(sm, 1);
    km[0]              = static_cast<__mmask64>(static_cast<uint64_t>(_mm_cvtsi128_si64(lo)));
    km[1]              = static_cast<__mmask64>(static_cast<uint64_t>(_mm_extract_epi64(lo, 1)));
    km[2]              = static_cast<__mmask64>(static_cast<uint64_t>(_mm_cvtsi128_si64(hi)));
    km[3]              = static_cast<__mmask64>(static_cast<uint64_t>(_mm_extract_epi64(hi, 1)));
}

Q4_HS_AVX512_INL void hs_iq2_xxs_decode_block_a5(const uint8_t * b, __m512i u[4], __mmask64 km[4], __m512i mv[4]) {
    const __m512i blk  = ld512_a5(b + 2);
    const __m256i q32  = _mm512_cvtepi64_epi32(blk);
    const __m256i aux8 = _mm512_cvtepi64_epi32(_mm512_srli_epi64(blk, 32));
    hs_iq_parity_masks4_a5(aux8, km);
    const __m128i q_lo = _mm256_castsi256_si128(q32);
    const __m128i q_hi = _mm256_extracti128_si256(q32, 1);
    u[0]               = _mm512_i32gather_epi64(_mm256_cvtepu8_epi32(q_lo), mq::grids.twoRows256, 8);
    u[1]               = _mm512_i32gather_epi64(_mm256_cvtepu8_epi32(_mm_srli_si128(q_lo, 8)), mq::grids.twoRows256, 8);
    u[2]               = _mm512_i32gather_epi64(_mm256_cvtepu8_epi32(q_hi), mq::grids.twoRows256, 8);
    u[3]               = _mm512_i32gather_epi64(_mm256_cvtepu8_epi32(_mm_srli_si128(q_hi, 8)), mq::grids.twoRows256, 8);
    const __mmask32 hi16 = static_cast<__mmask32>(0xFFFF0000u);
    for (int c = 0; c < 4; ++c) {
        const uint32_t s_lo = static_cast<uint32_t>(b[2 + 16 * c + 7]) >> 4;
        const uint32_t s_hi = static_cast<uint32_t>(b[2 + 16 * c + 15]) >> 4;
        mv[c]               = _mm512_mask_set1_epi16(_mm512_set1_epi16(k_iq_sc16[s_lo]), hi16, k_iq_sc16[s_hi]);
    }
}

Q4_HS_AVX512_INL __m512i hs_iq2_xxs_block_dot_a5(const uint8_t * b, const int8_t * qi) {
    __m512i   u[4], mv[4];
    __mmask64 km[4];
    hs_iq2_xxs_decode_block_a5(b, u, km, mv);
    __m512i sum = _mm512_madd_epi16(_mm512_maddubs_epi16(u[0], neg_q_a5(ld512_a5(qi + 0), km[0])), mv[0]);
    sum         = _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_maddubs_epi16(u[1], neg_q_a5(ld512_a5(qi + 64), km[1])), mv[1]));
    sum         = _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_maddubs_epi16(u[2], neg_q_a5(ld512_a5(qi + 128), km[2])), mv[2]));
    sum         = _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_maddubs_epi16(u[3], neg_q_a5(ld512_a5(qi + 192), km[3])), mv[3]));
    return sum;
}

Q4_HS_AVX512_INL void hs_iq2_s_decode_block_a5(const uint8_t * b, __m512i u[4], __mmask64 km[4], __m512i mv[4]) {
    const __m256i sh_qh = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    const __m256i m300  = _mm256_set1_epi32(0x300);
    for (int c = 0; c < 4; ++c) {
        const __m256i  qs8  = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(b + 2 + 8 * c)));
        const uint32_t qh16 = static_cast<uint32_t>(k_le16(b + 66 + 2 * c)) << 8;
        const __m256i  hi2  = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(qh16)), sh_qh), m300);
        u[c]                = _mm512_i32gather_epi64(_mm256_or_si256(qs8, hi2), mq::grids.twoRows1024, 8);
        uint64_t s64        = 0;
        std::memcpy(&s64, b + 34 + 8 * c, sizeof(uint64_t));
        km[c]               = static_cast<__mmask64>(s64);
        const int sc0       = b[74 + 2 * c];
        const int sc1       = b[74 + 2 * c + 1];
        __m512i   m         = _mm512_set1_epi16(k_iq_sc16[sc0 & 0xF]);
        m                   = _mm512_mask_set1_epi16(m, static_cast<__mmask32>(0x0000FF00u), k_iq_sc16[sc0 >> 4]);
        m                   = _mm512_mask_set1_epi16(m, static_cast<__mmask32>(0x00FF0000u), k_iq_sc16[sc1 & 0xF]);
        mv[c]               = _mm512_mask_set1_epi16(m, static_cast<__mmask32>(0xFF000000u), k_iq_sc16[sc1 >> 4]);
    }
}

Q4_HS_AVX512_INL __m512i hs_iq2_s_block_dot_a5(const uint8_t * b, const int8_t * qi) {
    __m512i   u[4], mv[4];
    __mmask64 km[4];
    hs_iq2_s_decode_block_a5(b, u, km, mv);
    __m512i sum = _mm512_madd_epi16(_mm512_maddubs_epi16(u[0], neg_q_a5(ld512_a5(qi + 0), km[0])), mv[0]);
    sum         = _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_maddubs_epi16(u[1], neg_q_a5(ld512_a5(qi + 64), km[1])), mv[1]));
    sum         = _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_maddubs_epi16(u[2], neg_q_a5(ld512_a5(qi + 128), km[2])), mv[2]));
    sum         = _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_maddubs_epi16(u[3], neg_q_a5(ld512_a5(qi + 192), km[3])), mv[3]));
    return sum;
}

Q4_HS_AVX512_INL void hs_iq3_xxs_decode_block_a5(const uint8_t * b, __m512i u[4], __mmask64 km[4], __m512i mv[4]) {
    hs_iq_parity_masks4_a5(ld256_a5(b + 66), km);
    const __mmask32 hi16 = static_cast<__mmask32>(0xFFFF0000u);
    for (int c = 0; c < 4; ++c) {
        const __m512i  idx16 = _mm512_cvtepu8_epi32(ld128_a5(b + 2 + 16 * c));
        u[c]                 = _mm512_i32gather_epi32(idx16, mq::grids.threeRows256, 4);
        const uint32_t s_lo  = static_cast<uint32_t>(b[66 + 8 * c + 3]) >> 4;
        const uint32_t s_hi  = static_cast<uint32_t>(b[66 + 8 * c + 7]) >> 4;
        mv[c]                = _mm512_mask_set1_epi16(_mm512_set1_epi16(k_iq_sc16[s_lo]), hi16, k_iq_sc16[s_hi]);
    }
}

Q4_HS_AVX512_INL __m512i hs_iq3_xxs_block_dot_a5(const uint8_t * b, const int8_t * qi) {
    __m512i   u[4], mv[4];
    __mmask64 km[4];
    hs_iq3_xxs_decode_block_a5(b, u, km, mv);
    __m512i sum = _mm512_madd_epi16(_mm512_maddubs_epi16(u[0], neg_q_a5(ld512_a5(qi + 0), km[0])), mv[0]);
    sum         = _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_maddubs_epi16(u[1], neg_q_a5(ld512_a5(qi + 64), km[1])), mv[1]));
    sum         = _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_maddubs_epi16(u[2], neg_q_a5(ld512_a5(qi + 128), km[2])), mv[2]));
    sum         = _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_maddubs_epi16(u[3], neg_q_a5(ld512_a5(qi + 192), km[3])), mv[3]));
    return sum;
}

Q4_HS_AVX512_INL __m512i hsum16x16_a5(const __m512i v[8]) {
    __m512i r[4];
    for (int k = 0; k < 4; ++k) {
        r[k] = _mm512_add_epi32(_mm512_shuffle_i64x2(v[2 * k], v[2 * k + 1], _MM_SHUFFLE(2, 0, 2, 0)),
                                _mm512_shuffle_i64x2(v[2 * k], v[2 * k + 1], _MM_SHUFFLE(3, 1, 3, 1)));
    }
    const __m512i t0 = _mm512_add_epi32(_mm512_unpacklo_epi32(r[0], r[1]), _mm512_unpackhi_epi32(r[0], r[1]));
    const __m512i t1 = _mm512_add_epi32(_mm512_unpacklo_epi32(r[2], r[3]), _mm512_unpackhi_epi32(r[2], r[3]));
    const __m512i s  = _mm512_add_epi32(_mm512_unpacklo_epi64(t0, t1), _mm512_unpackhi_epi64(t0, t1));
    const __m512i ix = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    return _mm512_permutexvar_epi32(ix, s);
}

Q4_HS_AVX512_INL __m256 add16_a5(__m256 acc, __m512 r) {
    acc = _mm256_add_ps(acc, _mm512_castps512_ps256(r));
    return _mm256_add_ps(acc, _mm512_extractf32x8_ps(r, 1));
}

Q4_HS_AVX512_INL __m512i zmul_a5(__m512i mul, int c) {
    const __m512i base = _mm512_set_epi64(0x0003000300030003LL, 0x0003000300030003LL, 0x0002000200020002LL,
                                          0x0002000200020002LL, 0x0001000100010001LL, 0x0001000100010001LL, 0, 0);
    return _mm512_permutexvar_epi16(_mm512_add_epi16(base, _mm512_set1_epi16(static_cast<short>(4 * c))), mul);
}

Q4_HS_AVX512_INL __m512 hs_e8m0_half16_a5(const __m128i c16_u8) {
    const __m512i   c32  = _mm512_cvtepu8_epi32(c16_u8);
    const __mmask16 ge2  = _mm512_cmpge_epu32_mask(c32, _mm512_set1_epi32(2));
    const __m512i   sub  = _mm512_sllv_epi32(_mm512_set1_epi32(1), _mm512_add_epi32(_mm512_set1_epi32(21), c32));
    const __m512i   norm = _mm512_slli_epi32(_mm512_sub_epi32(c32, _mm512_set1_epi32(1)), 23);
    return _mm512_castsi512_ps(_mm512_mask_mov_epi32(sub, ge2, norm));
}

Q4_HS_AVX512_INL __m512i q4_0_nib2_a5(const uint8_t * b0, const uint8_t * b1, __m512i mask0f) {
    const __m512i x = join_a5(_mm256_broadcastsi128_si256(ld128_a5(b0 + 2)),
                              _mm256_broadcastsi128_si256(ld128_a5(b1 + 2)));
    return _mm512_and_si512(_mm512_mask_blend_epi64(0xCC, x, _mm512_srli_epi16(x, 4)), mask0f);
}

Q4_HS_AVX512_FN void gemm_q4_0_rows_avx512(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                           int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb     = ap.nb;
    const int64_t nb16   = (nb / 16) * 16;
    const __m512i ones16 = _mm512_set1_epi16(1);
    const __m512i mask0f = _mm512_set1_epi8(0x0F);

    if (tn == 1) {
        const int8_t *  q0   = ap.q.data() + t0 * ap.n;
        const float *   d0   = ap.d.data() + t0 * nb;
        const int16_t * s0   = ap.s.data() + t0 * nb;
        float *         yout = y + t0 * ys;
        int64_t         r    = r0;
        for (; r + 1 < r1; r += 2) {
            const uint8_t * p0   = w + static_cast<size_t>(r) * rb;
            const uint8_t * p1   = p0 + rb;
            __m256          acc0 = _mm256_setzero_ps();
            __m256          acc1 = _mm256_setzero_ps();
            uint16_t        dh0[16], dh1[16];
            for (int64_t i = 0; i < nb16; i += 16) {
                if (hs_skip_group_fp16(ap, t0, 1, i, 16, p0, p1, 18u)) {
                    continue;
                }
                if (i + 32 < nb) {
                    const size_t pf = static_cast<size_t>(i + 32) * 18u;
                    if (pf < rb) {
                        hs_prefetch_t0(p0 + pf);
                        hs_prefetch_t0(p1 + pf);
                    }
                    if (pf + 128u < rb) {
                        hs_prefetch_t0(p0 + pf + 128u);
                        hs_prefetch_t0(p1 + pf + 128u);
                    }
                }
                const int8_t * qt = q0 + 32 * i;
                __m512i        v0[8], v1[8];
                for (int k = 0; k < 8; ++k) {
                    const __m512i   qv = ld512_a5(qt + 64 * k);
                    const uint8_t * a0 = p0 + static_cast<size_t>(i + 2 * k) * 18u;
                    const uint8_t * a1 = a0 + 18u;
                    dh0[2 * k]         = k_le16(a0);
                    dh0[2 * k + 1]     = k_le16(a1);
                    v0[k]              = _mm512_madd_epi16(_mm512_maddubs_epi16(q4_0_nib2_a5(a0, a1, mask0f), qv), ones16);

                    const uint8_t * b0 = p1 + static_cast<size_t>(i + 2 * k) * 18u;
                    const uint8_t * b1 = b0 + 18u;
                    dh1[2 * k]         = k_le16(b0);
                    dh1[2 * k + 1]     = k_le16(b1);
                    v1[k]              = _mm512_madd_epi16(_mm512_maddubs_epi16(q4_0_nib2_a5(b0, b1, mask0f), qv), ones16);
                }
                const __m512i s16_8 = _mm512_slli_epi32(_mm512_cvtepi16_epi32(ld256_a5(s0 + i)), 3);
                const __m512  dx16  = _mm512_loadu_ps(d0 + i);
                const __m512  fd0   = _mm512_cvtph_ps(ld256_a5(dh0));
                const __m512  fd1   = _mm512_cvtph_ps(ld256_a5(dh1));
                const __m512  is0   = _mm512_cvtepi32_ps(_mm512_sub_epi32(hsum16x16_a5(v0), s16_8));
                const __m512  is1   = _mm512_cvtepi32_ps(_mm512_sub_epi32(hsum16x16_a5(v1), s16_8));
                acc0                = add16_a5(acc0, _mm512_mul_ps(_mm512_mul_ps(fd0, dx16), is0));
                acc1                = add16_a5(acc1, _mm512_mul_ps(_mm512_mul_ps(fd1, dx16), is1));
            }
            float s8_0[8], s8_1[8];
            _mm256_storeu_ps(s8_0, acc0);
            _mm256_storeu_ps(s8_1, acc1);
            for (int64_t i = nb16; i < nb; ++i) {
                if (hs_skip_group_fp16(ap, t0, 1, i, 1, p0, p1, 18u)) {
                    continue;
                }
                const __m512i   qv  = _mm512_maskz_loadu_epi8(static_cast<__mmask64>(0xFFFFFFFFULL), q0 + 32 * i);
                const int32_t   sb8 = static_cast<int32_t>(s0[i]) * 8;
                const uint8_t * b0  = p0 + static_cast<size_t>(i) * 18u;
                const int32_t   is0 = hsum512_a5(_mm512_madd_epi16(_mm512_maddubs_epi16(q4_0_nib2_a5(b0, b0, mask0f), qv), ones16)) - sb8;
                s8_0[i & 7]         = s8_0[i & 7] + (k_fp16_at(b0) * d0[i]) * static_cast<float>(is0);
                const uint8_t * b1  = p1 + static_cast<size_t>(i) * 18u;
                const int32_t   is1 = hsum512_a5(_mm512_madd_epi16(_mm512_maddubs_epi16(q4_0_nib2_a5(b1, b1, mask0f), qv), ones16)) - sb8;
                s8_1[i & 7]         = s8_1[i & 7] + (k_fp16_at(b1) * d0[i]) * static_cast<float>(is1);
            }
            yout[r]     = k_reduce8(s8_0);
            yout[r + 1] = k_reduce8(s8_1);
        }
        for (; r < r1; ++r) {
            const uint8_t * p   = w + static_cast<size_t>(r) * rb;
            __m256          acc = _mm256_setzero_ps();
            uint16_t        dh[16];
            for (int64_t i = 0; i < nb16; i += 16) {
                if (hs_skip_group_fp16(ap, t0, 1, i, 16, p, nullptr, 18u)) {
                    continue;
                }
                if (i + 32 < nb) {
                    const size_t pf = static_cast<size_t>(i + 32) * 18u;
                    if (pf < rb) hs_prefetch_t0(p + pf);
                    if (pf + 128u < rb) hs_prefetch_t0(p + pf + 128u);
                }
                const int8_t * qt = q0 + 32 * i;
                __m512i        v[8];
                for (int k = 0; k < 8; ++k) {
                    const uint8_t * b0 = p + static_cast<size_t>(i + 2 * k) * 18u;
                    const uint8_t * b1 = b0 + 18u;
                    dh[2 * k]          = k_le16(b0);
                    dh[2 * k + 1]      = k_le16(b1);
                    v[k]               = _mm512_madd_epi16(_mm512_maddubs_epi16(q4_0_nib2_a5(b0, b1, mask0f), ld512_a5(qt + 64 * k)), ones16);
                }
                const __m512i s16_8 = _mm512_slli_epi32(_mm512_cvtepi16_epi32(ld256_a5(s0 + i)), 3);
                const __m512  fd16  = _mm512_cvtph_ps(ld256_a5(dh));
                const __m512  is16  = _mm512_cvtepi32_ps(_mm512_sub_epi32(hsum16x16_a5(v), s16_8));
                const __m512  dx16  = _mm512_loadu_ps(d0 + i);
                acc                 = add16_a5(acc, _mm512_mul_ps(_mm512_mul_ps(fd16, dx16), is16));
            }
            float s8[8];
            _mm256_storeu_ps(s8, acc);
            for (int64_t i = nb16; i < nb; ++i) {
                const uint8_t * b  = p + static_cast<size_t>(i) * 18u;
                if (hs_skip_block(ap, t0, 1, i, k_fp16_at(b))) {
                    continue;
                }
                const __m512i   qv = _mm512_maskz_loadu_epi8(static_cast<__mmask64>(0xFFFFFFFFULL), q0 + 32 * i);
                const int32_t   is = hsum512_a5(_mm512_madd_epi16(_mm512_maddubs_epi16(q4_0_nib2_a5(b, b, mask0f), qv), ones16)) -
                                     static_cast<int32_t>(s0[i]) * 8;
                s8[i & 7]          = s8[i & 7] + (k_fp16_at(b) * d0[i]) * static_cast<float>(is);
            }
            yout[r] = k_reduce8(s8);
        }
        return;
    }

    __m256   acc[k_batch_tile];
    __m512i  nib[8];
    uint16_t dh[16];

    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) {
            hs_prefetch_t0(p + rb);
        }
        for (int64_t t = 0; t < tn; ++t) {
            acc[t] = _mm256_setzero_ps();
        }
        for (int64_t i = 0; i < nb16; i += 16) {
            if (hs_skip_group_fp16(ap, t0, tn, i, 16, p, nullptr, 18u)) {
                continue;
            }
            if (i + 32 < nb) {
                const size_t pf = static_cast<size_t>(i + 32) * 18u;
                if (pf < rb) hs_prefetch_t0(p + pf);
                if (pf + 128u < rb) hs_prefetch_t0(p + pf + 128u);
            }
            for (int k = 0; k < 8; ++k) {
                const uint8_t * b0 = p + static_cast<size_t>(i + 2 * k) * 18u;
                const uint8_t * b1 = b0 + 18u;
                dh[2 * k]          = k_le16(b0);
                dh[2 * k + 1]      = k_le16(b1);
                nib[k]             = q4_0_nib2_a5(b0, b1, mask0f);
            }
            const __m512 fd16 = _mm512_cvtph_ps(ld256_a5(dh));
            for (int64_t t = 0; t < tn; ++t) {
                const int8_t *  qt = ap.q.data() + (t0 + t) * ap.n + 32 * i;
                const float *   dt = ap.d.data() + (t0 + t) * nb + i;
                const int16_t * st = ap.s.data() + (t0 + t) * nb + i;
                __m512i         v[8];
                for (int k = 0; k < 8; ++k) {
                    v[k] = _mm512_madd_epi16(_mm512_maddubs_epi16(nib[k], ld512_a5(qt + 64 * k)), ones16);
                }
                const __m512i s16_8 = _mm512_slli_epi32(_mm512_cvtepi16_epi32(ld256_a5(st)), 3);
                const __m512  is16  = _mm512_cvtepi32_ps(_mm512_sub_epi32(hsum16x16_a5(v), s16_8));
                const __m512  dx16  = _mm512_loadu_ps(dt);
                acc[t]              = add16_a5(acc[t], _mm512_mul_ps(_mm512_mul_ps(fd16, dx16), is16));
            }
        }
        for (int64_t t = 0; t < tn; ++t) {
            float s8[8];
            _mm256_storeu_ps(s8, acc[t]);
            for (int64_t i = nb16; i < nb; ++i) {
                const uint8_t * b  = p + static_cast<size_t>(i) * 18u;
                if (hs_skip_block(ap, t0 + t, 1, i, k_fp16_at(b))) {
                    continue;
                }
                const __m512i   qv = _mm512_maskz_loadu_epi8(static_cast<__mmask64>(0xFFFFFFFFULL),
                                                             ap.q.data() + (t0 + t) * ap.n + 32 * i);
                const int32_t   is = hsum512_a5(_mm512_madd_epi16(_mm512_maddubs_epi16(q4_0_nib2_a5(b, b, mask0f), qv), ones16)) -
                                     static_cast<int32_t>(ap.s[(t0 + t) * nb + i]) * 8;
                s8[i & 7]          = s8[i & 7] + (k_fp16_at(b) * ap.d[(t0 + t) * nb + i]) * static_cast<float>(is);
            }
            y[static_cast<size_t>(t0 + t) * static_cast<size_t>(ys) + static_cast<size_t>(r)] = k_reduce8(s8);
        }
    }
}

Q4_HS_AVX512_FN void gemm_q8_0_rows_avx512(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                           int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb     = ap.nb;
    const int64_t nb16   = (nb / 16) * 16;
    const __m512i ones16 = _mm512_set1_epi16(1);

    if (tn == 1) {
        const int8_t * q0   = ap.q.data() + t0 * ap.n;
        const float *  d0   = ap.d.data() + t0 * nb;
        float *        yout = y + t0 * ys;
        int64_t        r    = r0;
        for (; r + 1 < r1; r += 2) {
            const uint8_t * p0   = w + static_cast<size_t>(r) * rb;
            const uint8_t * p1   = p0 + rb;
            __m256          acc0 = _mm256_setzero_ps();
            __m256          acc1 = _mm256_setzero_ps();
            uint16_t        dh0[16], dh1[16];
            for (int64_t i = 0; i < nb16; i += 16) {
                if (hs_skip_group_fp16(ap, t0, 1, i, 16, p0, p1, 34u)) {
                    continue;
                }
                if (i + 32 < nb) {
                    const size_t pf = static_cast<size_t>(i + 32) * 34u;
                    if (pf < rb) {
                        hs_prefetch_t0(p0 + pf);
                        hs_prefetch_t0(p1 + pf);
                    }
                    if (pf + 256u < rb) {
                        hs_prefetch_t0(p0 + pf + 256u);
                        hs_prefetch_t0(p1 + pf + 256u);
                    }
                }
                const int8_t * qt = q0 + 32 * i;
                __m512i        v0[8], v1[8];
                for (int k = 0; k < 8; ++k) {
                    const __m512i   qv   = ld512_a5(qt + 64 * k);
                    const uint8_t * a0   = p0 + static_cast<size_t>(i + 2 * k) * 34u;
                    const uint8_t * a1   = a0 + 34u;
                    dh0[2 * k]           = k_le16(a0);
                    dh0[2 * k + 1]       = k_le16(a1);
                    const __m512i   wv0  = join_a5(ld256_a5(a0 + 2), ld256_a5(a1 + 2));
                    const __m512i   qs0  = neg_q_a5(qv, _mm512_movepi8_mask(wv0));
                    v0[k]                = _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_abs_epi8(wv0), qs0), ones16);

                    const uint8_t * b0   = p1 + static_cast<size_t>(i + 2 * k) * 34u;
                    const uint8_t * b1   = b0 + 34u;
                    dh1[2 * k]           = k_le16(b0);
                    dh1[2 * k + 1]       = k_le16(b1);
                    const __m512i   wv1  = join_a5(ld256_a5(b0 + 2), ld256_a5(b1 + 2));
                    const __m512i   qs1  = neg_q_a5(qv, _mm512_movepi8_mask(wv1));
                    v1[k]                = _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_abs_epi8(wv1), qs1), ones16);
                }
                const __m512 dx16 = _mm512_loadu_ps(d0 + i);
                const __m512 fd0  = _mm512_cvtph_ps(ld256_a5(dh0));
                const __m512 fd1  = _mm512_cvtph_ps(ld256_a5(dh1));
                acc0              = add16_a5(acc0, _mm512_mul_ps(_mm512_mul_ps(fd0, dx16), _mm512_cvtepi32_ps(hsum16x16_a5(v0))));
                acc1              = add16_a5(acc1, _mm512_mul_ps(_mm512_mul_ps(fd1, dx16), _mm512_cvtepi32_ps(hsum16x16_a5(v1))));
            }
            float s8_0[8], s8_1[8];
            _mm256_storeu_ps(s8_0, acc0);
            _mm256_storeu_ps(s8_1, acc1);
            for (int64_t i = nb16; i < nb; ++i) {
                if (hs_skip_group_fp16(ap, t0, 1, i, 1, p0, p1, 34u)) {
                    continue;
                }
                const __m512i   qv  = _mm512_maskz_loadu_epi8(static_cast<__mmask64>(0xFFFFFFFFULL), q0 + 32 * i);
                const uint8_t * b0  = p0 + static_cast<size_t>(i) * 34u;
                const __m512i   wv0 = join_a5(ld256_a5(b0 + 2), _mm256_setzero_si256());
                const int32_t   is0 = hsum512_a5(_mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_abs_epi8(wv0), neg_q_a5(qv, _mm512_movepi8_mask(wv0))), ones16));
                s8_0[i & 7]         = s8_0[i & 7] + (k_fp16_at(b0) * d0[i]) * static_cast<float>(is0);
                const uint8_t * b1  = p1 + static_cast<size_t>(i) * 34u;
                const __m512i   wv1 = join_a5(ld256_a5(b1 + 2), _mm256_setzero_si256());
                const int32_t   is1 = hsum512_a5(_mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_abs_epi8(wv1), neg_q_a5(qv, _mm512_movepi8_mask(wv1))), ones16));
                s8_1[i & 7]         = s8_1[i & 7] + (k_fp16_at(b1) * d0[i]) * static_cast<float>(is1);
            }
            yout[r]     = k_reduce8(s8_0);
            yout[r + 1] = k_reduce8(s8_1);
        }
        for (; r < r1; ++r) {
            const uint8_t * p   = w + static_cast<size_t>(r) * rb;
            __m256          acc = _mm256_setzero_ps();
            uint16_t        dh[16];
            for (int64_t i = 0; i < nb16; i += 16) {
                if (hs_skip_group_fp16(ap, t0, 1, i, 16, p, nullptr, 34u)) {
                    continue;
                }
                if (i + 32 < nb) {
                    const size_t pf = static_cast<size_t>(i + 32) * 34u;
                    if (pf < rb) hs_prefetch_t0(p + pf);
                    if (pf + 256u < rb) hs_prefetch_t0(p + pf + 256u);
                }
                const int8_t * qt = q0 + 32 * i;
                __m512i        v[8];
                for (int k = 0; k < 8; ++k) {
                    const uint8_t * b0 = p + static_cast<size_t>(i + 2 * k) * 34u;
                    const uint8_t * b1 = b0 + 34u;
                    dh[2 * k]          = k_le16(b0);
                    dh[2 * k + 1]      = k_le16(b1);
                    const __m512i wv   = join_a5(ld256_a5(b0 + 2), ld256_a5(b1 + 2));
                    const __m512i qv   = neg_q_a5(ld512_a5(qt + 64 * k), _mm512_movepi8_mask(wv));
                    v[k]               = _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_abs_epi8(wv), qv), ones16);
                }
                const __m512 fd16 = _mm512_cvtph_ps(ld256_a5(dh));
                const __m512 is16 = _mm512_cvtepi32_ps(hsum16x16_a5(v));
                const __m512 dx16 = _mm512_loadu_ps(d0 + i);
                acc               = add16_a5(acc, _mm512_mul_ps(_mm512_mul_ps(fd16, dx16), is16));
            }
            float s8[8];
            _mm256_storeu_ps(s8, acc);
            for (int64_t i = nb16; i < nb; ++i) {
                const uint8_t * b  = p + static_cast<size_t>(i) * 34u;
                if (hs_skip_block(ap, t0, 1, i, k_fp16_at(b))) {
                    continue;
                }
                const __m512i   wv = join_a5(ld256_a5(b + 2), _mm256_setzero_si256());
                const __m512i   qv = _mm512_maskz_loadu_epi8(static_cast<__mmask64>(0xFFFFFFFFULL), q0 + 32 * i);
                const __m512i   qs = neg_q_a5(qv, _mm512_movepi8_mask(wv));
                const int32_t   is = hsum512_a5(_mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_abs_epi8(wv), qs), ones16));
                s8[i & 7]          = s8[i & 7] + (k_fp16_at(b) * d0[i]) * static_cast<float>(is);
            }
            yout[r] = k_reduce8(s8);
        }
        return;
    }

    __m256    acc[k_batch_tile];
    __m512i   u[8];
    __mmask64 neg[8];
    uint16_t  dh[16];

    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) {
            hs_prefetch_t0(p + rb);
        }
        for (int64_t t = 0; t < tn; ++t) {
            acc[t] = _mm256_setzero_ps();
        }
        for (int64_t i = 0; i < nb16; i += 16) {
            if (hs_skip_group_fp16(ap, t0, tn, i, 16, p, nullptr, 34u)) {
                continue;
            }
            if (i + 32 < nb) {
                const size_t pf = static_cast<size_t>(i + 32) * 34u;
                if (pf < rb) hs_prefetch_t0(p + pf);
                if (pf + 256u < rb) hs_prefetch_t0(p + pf + 256u);
            }
            for (int k = 0; k < 8; ++k) {
                const uint8_t * b0 = p + static_cast<size_t>(i + 2 * k) * 34u;
                const uint8_t * b1 = b0 + 34u;
                dh[2 * k]          = k_le16(b0);
                dh[2 * k + 1]      = k_le16(b1);
                const __m512i wv   = join_a5(ld256_a5(b0 + 2), ld256_a5(b1 + 2));
                u[k]               = _mm512_abs_epi8(wv);
                neg[k]             = _mm512_movepi8_mask(wv);
            }
            const __m512 fd16 = _mm512_cvtph_ps(ld256_a5(dh));
            for (int64_t t = 0; t < tn; ++t) {
                const int8_t * qt = ap.q.data() + (t0 + t) * ap.n + 32 * i;
                const float *  dt = ap.d.data() + (t0 + t) * nb + i;
                __m512i        v[8];
                for (int k = 0; k < 8; ++k) {
                    const __m512i qv = neg_q_a5(ld512_a5(qt + 64 * k), neg[k]);
                    v[k]             = _mm512_madd_epi16(_mm512_maddubs_epi16(u[k], qv), ones16);
                }
                const __m512 is16 = _mm512_cvtepi32_ps(hsum16x16_a5(v));
                const __m512 dx16 = _mm512_loadu_ps(dt);
                acc[t]            = add16_a5(acc[t], _mm512_mul_ps(_mm512_mul_ps(fd16, dx16), is16));
            }
        }
        for (int64_t t = 0; t < tn; ++t) {
            float s8[8];
            _mm256_storeu_ps(s8, acc[t]);
            for (int64_t i = nb16; i < nb; ++i) {
                const uint8_t * b  = p + static_cast<size_t>(i) * 34u;
                if (hs_skip_block(ap, t0 + t, 1, i, k_fp16_at(b))) {
                    continue;
                }
                const __m512i   wv = join_a5(ld256_a5(b + 2), _mm256_setzero_si256());
                const __m512i   qv = _mm512_maskz_loadu_epi8(static_cast<__mmask64>(0xFFFFFFFFULL),
                                                             ap.q.data() + (t0 + t) * ap.n + 32 * i);
                const __m512i   qs = neg_q_a5(qv, _mm512_movepi8_mask(wv));
                const int32_t   is = hsum512_a5(_mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_abs_epi8(wv), qs), ones16));
                s8[i & 7]          = s8[i & 7] + (k_fp16_at(b) * ap.d[(t0 + t) * nb + i]) * static_cast<float>(is);
            }
            y[static_cast<size_t>(t0 + t) * static_cast<size_t>(ys) + static_cast<size_t>(r)] = k_reduce8(s8);
        }
    }
}

Q4_HS_AVX512_FN void gemm_mxfp4_rows_avx512(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                            int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb     = ap.nb;
    const int64_t nb16   = (nb / 16) * 16;
    const int64_t nb8    = (nb / 8) * 8;
    const __m512i ones16 = _mm512_set1_epi16(1);
    const __m512i lut    = _mm512_broadcast_i32x4(ld128_a5(mq::fp4.twiceE2M1));
    const __m512i m0f    = _mm512_set1_epi8(0x0F);

    if (tn == 1) {
        const int8_t * q0   = ap.q.data() + t0 * ap.n;
        const float *  d0   = ap.d.data() + t0 * nb;
        float *        yout = y + t0 * ys;
        int64_t        r    = r0;
        for (; r + 1 < r1; r += 2) {
            const uint8_t * p0   = w + static_cast<size_t>(r) * rb;
            const uint8_t * p1   = p0 + rb;
            __m256          acc0 = _mm256_setzero_ps();
            __m256          acc1 = _mm256_setzero_ps();
            uint8_t         e0[16], e1[16];
            for (int64_t i = 0; i < nb16; i += 16) {
                if (hs_tile_blocks_zero(ap, t0, 1, i, 16)) {
                    continue;
                }
                if (i + 32 < nb) {
                    const size_t pf = static_cast<size_t>(i + 32) * 17u;
                    if (pf < rb) {
                        hs_prefetch_t0(p0 + pf);
                        hs_prefetch_t0(p1 + pf);
                    }
                    if (pf + 128u < rb) {
                        hs_prefetch_t0(p0 + pf + 128u);
                        hs_prefetch_t0(p1 + pf + 128u);
                    }
                }
                const int8_t * qt = q0 + 32 * i;
                __m512i        v0[8], v1[8];
                for (int k = 0; k < 8; ++k) {
                    const __m512i   qv   = ld512_a5(qt + 64 * k);
                    const uint8_t * a0   = p0 + static_cast<size_t>(i + 2 * k) * 17u;
                    const uint8_t * a1   = a0 + 17u;
                    e0[2 * k]            = a0[0];
                    e0[2 * k + 1]        = a1[0];
                    const __m512i   raw0 = join_a5(_mm256_broadcastsi128_si256(ld128_a5(a0 + 1)),
                                                   _mm256_broadcastsi128_si256(ld128_a5(a1 + 1)));
                    const __m512i   nib0 = _mm512_and_si512(_mm512_mask_blend_epi64(0xCC, raw0, _mm512_srli_epi16(raw0, 4)), m0f);
                    const __m512i   wv0  = _mm512_shuffle_epi8(lut, nib0);
                    v0[k]                = _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_abs_epi8(wv0), neg_q_a5(qv, _mm512_movepi8_mask(wv0))), ones16);

                    const uint8_t * b0   = p1 + static_cast<size_t>(i + 2 * k) * 17u;
                    const uint8_t * b1   = b0 + 17u;
                    e1[2 * k]            = b0[0];
                    e1[2 * k + 1]        = b1[0];
                    const __m512i   raw1 = join_a5(_mm256_broadcastsi128_si256(ld128_a5(b0 + 1)),
                                                   _mm256_broadcastsi128_si256(ld128_a5(b1 + 1)));
                    const __m512i   nib1 = _mm512_and_si512(_mm512_mask_blend_epi64(0xCC, raw1, _mm512_srli_epi16(raw1, 4)), m0f);
                    const __m512i   wv1  = _mm512_shuffle_epi8(lut, nib1);
                    v1[k]                = _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_abs_epi8(wv1), neg_q_a5(qv, _mm512_movepi8_mask(wv1))), ones16);
                }
                const __m512 dx16 = _mm512_loadu_ps(d0 + i);
                const __m512 fd0  = hs_e8m0_half16_a5(ld128_a5(e0));
                const __m512 fd1  = hs_e8m0_half16_a5(ld128_a5(e1));
                acc0              = add16_a5(acc0, _mm512_mul_ps(_mm512_mul_ps(fd0, dx16), _mm512_cvtepi32_ps(hsum16x16_a5(v0))));
                acc1              = add16_a5(acc1, _mm512_mul_ps(_mm512_mul_ps(fd1, dx16), _mm512_cvtepi32_ps(hsum16x16_a5(v1))));
            }
            if (nb8 > nb16 && !hs_tile_blocks_zero(ap, t0, 1, nb16, 8)) {
                const int64_t  i  = nb16;
                const int8_t * qt = q0 + 32 * i;
                __m512i        v0[8], v1[8];
                for (int k = 0; k < 4; ++k) {
                    const __m512i   qv   = ld512_a5(qt + 64 * k);
                    const uint8_t * a0   = p0 + static_cast<size_t>(i + 2 * k) * 17u;
                    const uint8_t * a1   = a0 + 17u;
                    e0[2 * k]            = a0[0];
                    e0[2 * k + 1]        = a1[0];
                    const __m512i   raw0 = join_a5(_mm256_broadcastsi128_si256(ld128_a5(a0 + 1)),
                                                   _mm256_broadcastsi128_si256(ld128_a5(a1 + 1)));
                    const __m512i   nib0 = _mm512_and_si512(_mm512_mask_blend_epi64(0xCC, raw0, _mm512_srli_epi16(raw0, 4)), m0f);
                    const __m512i   wv0  = _mm512_shuffle_epi8(lut, nib0);
                    v0[k]                = _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_abs_epi8(wv0), neg_q_a5(qv, _mm512_movepi8_mask(wv0))), ones16);

                    const uint8_t * b0   = p1 + static_cast<size_t>(i + 2 * k) * 17u;
                    const uint8_t * b1   = b0 + 17u;
                    e1[2 * k]            = b0[0];
                    e1[2 * k + 1]        = b1[0];
                    const __m512i   raw1 = join_a5(_mm256_broadcastsi128_si256(ld128_a5(b0 + 1)),
                                                   _mm256_broadcastsi128_si256(ld128_a5(b1 + 1)));
                    const __m512i   nib1 = _mm512_and_si512(_mm512_mask_blend_epi64(0xCC, raw1, _mm512_srli_epi16(raw1, 4)), m0f);
                    const __m512i   wv1  = _mm512_shuffle_epi8(lut, nib1);
                    v1[k]                = _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_abs_epi8(wv1), neg_q_a5(qv, _mm512_movepi8_mask(wv1))), ones16);
                }
                for (int k = 4; k < 8; ++k) {
                    v0[k] = _mm512_setzero_si512();
                    v1[k] = _mm512_setzero_si512();
                    e0[2 * k] = e0[2 * k + 1] = 0u;
                    e1[2 * k] = e1[2 * k + 1] = 0u;
                }
                const __m256 dx8 = _mm256_loadu_ps(d0 + i);
                const __m256 fd0 = _mm512_castps512_ps256(hs_e8m0_half16_a5(ld128_a5(e0)));
                const __m256 fd1 = _mm512_castps512_ps256(hs_e8m0_half16_a5(ld128_a5(e1)));
                acc0             = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_mul_ps(fd0, dx8), _mm256_cvtepi32_ps(_mm512_castsi512_si256(hsum16x16_a5(v0)))));
                acc1             = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_mul_ps(fd1, dx8), _mm256_cvtepi32_ps(_mm512_castsi512_si256(hsum16x16_a5(v1)))));
            }
            float s8_0[8], s8_1[8];
            _mm256_storeu_ps(s8_0, acc0);
            _mm256_storeu_ps(s8_1, acc1);
            for (int64_t i = nb8; i < nb; ++i) {
                if (hs_tile_blocks_zero(ap, t0, 1, i, 1)) {
                    continue;
                }
                const __m512i   qv   = _mm512_maskz_loadu_epi8(static_cast<__mmask64>(0xFFFFFFFFULL), q0 + 32 * i);
                const uint8_t * b0   = p0 + static_cast<size_t>(i) * 17u;
                const __m512i   raw0 = join_a5(_mm256_broadcastsi128_si256(ld128_a5(b0 + 1)), _mm256_setzero_si256());
                const __m512i   wv0  = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_mask_blend_epi64(0xCC, raw0, _mm512_srli_epi16(raw0, 4)), m0f));
                const int32_t   is0  = hsum512_a5(_mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_abs_epi8(wv0), neg_q_a5(qv, _mm512_movepi8_mask(wv0))), ones16));
                s8_0[i & 7]          = s8_0[i & 7] + (hs_e8m0_half(b0[0]) * d0[i]) * static_cast<float>(is0);
                const uint8_t * b1   = p1 + static_cast<size_t>(i) * 17u;
                const __m512i   raw1 = join_a5(_mm256_broadcastsi128_si256(ld128_a5(b1 + 1)), _mm256_setzero_si256());
                const __m512i   wv1  = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_mask_blend_epi64(0xCC, raw1, _mm512_srli_epi16(raw1, 4)), m0f));
                const int32_t   is1  = hsum512_a5(_mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_abs_epi8(wv1), neg_q_a5(qv, _mm512_movepi8_mask(wv1))), ones16));
                s8_1[i & 7]          = s8_1[i & 7] + (hs_e8m0_half(b1[0]) * d0[i]) * static_cast<float>(is1);
            }
            yout[r]     = k_reduce8(s8_0);
            yout[r + 1] = k_reduce8(s8_1);
        }
        for (; r < r1; ++r) {
            const uint8_t * p   = w + static_cast<size_t>(r) * rb;
            __m256          acc = _mm256_setzero_ps();
            uint8_t         e0[16];
            for (int64_t i = 0; i < nb16; i += 16) {
                if (hs_tile_blocks_zero(ap, t0, 1, i, 16)) {
                    continue;
                }
                if (i + 32 < nb) {
                    const size_t pf = static_cast<size_t>(i + 32) * 17u;
                    if (pf < rb) hs_prefetch_t0(p + pf);
                    if (pf + 128u < rb) hs_prefetch_t0(p + pf + 128u);
                }
                const int8_t * qt = q0 + 32 * i;
                __m512i        v[8];
                for (int k = 0; k < 8; ++k) {
                    const uint8_t * b0  = p + static_cast<size_t>(i + 2 * k) * 17u;
                    const uint8_t * b1  = b0 + 17u;
                    e0[2 * k]           = b0[0];
                    e0[2 * k + 1]       = b1[0];
                    const __m512i   raw = join_a5(_mm256_broadcastsi128_si256(ld128_a5(b0 + 1)),
                                                  _mm256_broadcastsi128_si256(ld128_a5(b1 + 1)));
                    const __m512i   nib = _mm512_and_si512(_mm512_mask_blend_epi64(0xCC, raw, _mm512_srli_epi16(raw, 4)), m0f);
                    const __m512i   wv  = _mm512_shuffle_epi8(lut, nib);
                    const __m512i   qv  = neg_q_a5(ld512_a5(qt + 64 * k), _mm512_movepi8_mask(wv));
                    v[k]                = _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_abs_epi8(wv), qv), ones16);
                }
                const __m512 fd16 = hs_e8m0_half16_a5(ld128_a5(e0));
                const __m512 is16 = _mm512_cvtepi32_ps(hsum16x16_a5(v));
                const __m512 dx16 = _mm512_loadu_ps(d0 + i);
                acc               = add16_a5(acc, _mm512_mul_ps(_mm512_mul_ps(fd16, dx16), is16));
            }
            if (nb8 > nb16 && !hs_tile_blocks_zero(ap, t0, 1, nb16, 8)) {
                const int64_t  i  = nb16;
                const int8_t * qt = q0 + 32 * i;
                __m512i        v[8];
                for (int k = 0; k < 4; ++k) {
                    const uint8_t * b0  = p + static_cast<size_t>(i + 2 * k) * 17u;
                    const uint8_t * b1  = b0 + 17u;
                    e0[2 * k]           = b0[0];
                    e0[2 * k + 1]       = b1[0];
                    const __m512i   raw = join_a5(_mm256_broadcastsi128_si256(ld128_a5(b0 + 1)),
                                                  _mm256_broadcastsi128_si256(ld128_a5(b1 + 1)));
                    const __m512i   nib = _mm512_and_si512(_mm512_mask_blend_epi64(0xCC, raw, _mm512_srli_epi16(raw, 4)), m0f);
                    const __m512i   wv  = _mm512_shuffle_epi8(lut, nib);
                    const __m512i   qv  = neg_q_a5(ld512_a5(qt + 64 * k), _mm512_movepi8_mask(wv));
                    v[k]                = _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_abs_epi8(wv), qv), ones16);
                }
                for (int k = 4; k < 8; ++k) {
                    v[k] = _mm512_setzero_si512();
                    e0[2 * k] = e0[2 * k + 1] = 0u;
                }
                const __m256 fd8 = _mm512_castps512_ps256(hs_e8m0_half16_a5(ld128_a5(e0)));
                const __m256 is8 = _mm256_cvtepi32_ps(_mm512_castsi512_si256(hsum16x16_a5(v)));
                const __m256 dx8 = _mm256_loadu_ps(d0 + i);
                acc              = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_mul_ps(fd8, dx8), is8));
            }
            float s8[8];
            _mm256_storeu_ps(s8, acc);
            for (int64_t i = nb8; i < nb; ++i) {
                if (hs_tile_blocks_zero(ap, t0, 1, i, 1)) {
                    continue;
                }
                const uint8_t * b   = p + static_cast<size_t>(i) * 17u;
                const __m512i   raw = join_a5(_mm256_broadcastsi128_si256(ld128_a5(b + 1)), _mm256_setzero_si256());
                const __m512i   nib = _mm512_and_si512(_mm512_mask_blend_epi64(0xCC, raw, _mm512_srli_epi16(raw, 4)), m0f);
                const __m512i   wv  = _mm512_shuffle_epi8(lut, nib);
                const __m512i   qv  = _mm512_maskz_loadu_epi8(static_cast<__mmask64>(0xFFFFFFFFULL), q0 + 32 * i);
                const __m512i   qs  = neg_q_a5(qv, _mm512_movepi8_mask(wv));
                const int32_t   is  = hsum512_a5(_mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_abs_epi8(wv), qs), ones16));
                s8[i & 7]           = s8[i & 7] + (hs_e8m0_half(b[0]) * d0[i]) * static_cast<float>(is);
            }
            yout[r] = k_reduce8(s8);
        }
        return;
    }

    __m256    acc[k_batch_tile];
    __m512i   u[8];
    __mmask64 neg[8];
    uint8_t   e_arr[16];

    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) {
            hs_prefetch_t0(p + rb);
        }
        for (int64_t t = 0; t < tn; ++t) {
            acc[t] = _mm256_setzero_ps();
        }
        for (int64_t i = 0; i < nb16; i += 16) {
            if (hs_tile_blocks_zero(ap, t0, tn, i, 16)) {
                continue;
            }
            if (i + 32 < nb) {
                const size_t pf = static_cast<size_t>(i + 32) * 17u;
                if (pf < rb) hs_prefetch_t0(p + pf);
                if (pf + 128u < rb) hs_prefetch_t0(p + pf + 128u);
            }
            for (int k = 0; k < 8; ++k) {
                const uint8_t * b0  = p + static_cast<size_t>(i + 2 * k) * 17u;
                const uint8_t * b1  = b0 + 17u;
                e_arr[2 * k]        = b0[0];
                e_arr[2 * k + 1]    = b1[0];
                const __m512i   raw = join_a5(_mm256_broadcastsi128_si256(ld128_a5(b0 + 1)),
                                              _mm256_broadcastsi128_si256(ld128_a5(b1 + 1)));
                const __m512i   nib = _mm512_and_si512(_mm512_mask_blend_epi64(0xCC, raw, _mm512_srli_epi16(raw, 4)), m0f);
                const __m512i   wv  = _mm512_shuffle_epi8(lut, nib);
                u[k]                = _mm512_abs_epi8(wv);
                neg[k]              = _mm512_movepi8_mask(wv);
            }
            const __m512 fd16 = hs_e8m0_half16_a5(ld128_a5(e_arr));
            for (int64_t t = 0; t < tn; ++t) {
                const int8_t * qt = ap.q.data() + (t0 + t) * ap.n + 32 * i;
                const float *  dt = ap.d.data() + (t0 + t) * nb + i;
                __m512i        v[8];
                for (int k = 0; k < 8; ++k) {
                    const __m512i qv = neg_q_a5(ld512_a5(qt + 64 * k), neg[k]);
                    v[k]             = _mm512_madd_epi16(_mm512_maddubs_epi16(u[k], qv), ones16);
                }
                const __m512 is16 = _mm512_cvtepi32_ps(hsum16x16_a5(v));
                const __m512 dx16 = _mm512_loadu_ps(dt);
                acc[t]            = add16_a5(acc[t], _mm512_mul_ps(_mm512_mul_ps(fd16, dx16), is16));
            }
        }
        if (nb8 > nb16 && !hs_tile_blocks_zero(ap, t0, tn, nb16, 8)) {
            const int64_t i = nb16;
            for (int k = 0; k < 4; ++k) {
                const uint8_t * b0  = p + static_cast<size_t>(i + 2 * k) * 17u;
                const uint8_t * b1  = b0 + 17u;
                e_arr[2 * k]        = b0[0];
                e_arr[2 * k + 1]    = b1[0];
                const __m512i   raw = join_a5(_mm256_broadcastsi128_si256(ld128_a5(b0 + 1)),
                                              _mm256_broadcastsi128_si256(ld128_a5(b1 + 1)));
                const __m512i   nib = _mm512_and_si512(_mm512_mask_blend_epi64(0xCC, raw, _mm512_srli_epi16(raw, 4)), m0f);
                const __m512i   wv  = _mm512_shuffle_epi8(lut, nib);
                u[k]                = _mm512_abs_epi8(wv);
                neg[k]              = _mm512_movepi8_mask(wv);
            }
            for (int k = 4; k < 8; ++k) {
                e_arr[2 * k] = e_arr[2 * k + 1] = 0u;
            }
            const __m256 fd8 = _mm512_castps512_ps256(hs_e8m0_half16_a5(ld128_a5(e_arr)));
            for (int64_t t = 0; t < tn; ++t) {
                const int8_t * qt = ap.q.data() + (t0 + t) * ap.n + 32 * i;
                const float *  dt = ap.d.data() + (t0 + t) * nb + i;
                __m512i        v[8];
                for (int k = 0; k < 4; ++k) {
                    const __m512i qv = neg_q_a5(ld512_a5(qt + 64 * k), neg[k]);
                    v[k]             = _mm512_madd_epi16(_mm512_maddubs_epi16(u[k], qv), ones16);
                }
                for (int k = 4; k < 8; ++k) {
                    v[k] = _mm512_setzero_si512();
                }
                const __m256 is8 = _mm256_cvtepi32_ps(_mm512_castsi512_si256(hsum16x16_a5(v)));
                const __m256 dx8 = _mm256_loadu_ps(dt);
                acc[t]           = _mm256_add_ps(acc[t], _mm256_mul_ps(_mm256_mul_ps(fd8, dx8), is8));
            }
        }
        for (int64_t t = 0; t < tn; ++t) {
            float s8[8];
            _mm256_storeu_ps(s8, acc[t]);
            for (int64_t i = nb8; i < nb; ++i) {
                if (hs_tile_blocks_zero(ap, t0 + t, 1, i, 1)) {
                    continue;
                }
                const uint8_t * b   = p + static_cast<size_t>(i) * 17u;
                const __m512i   raw = join_a5(_mm256_broadcastsi128_si256(ld128_a5(b + 1)), _mm256_setzero_si256());
                const __m512i   nib = _mm512_and_si512(_mm512_mask_blend_epi64(0xCC, raw, _mm512_srli_epi16(raw, 4)), m0f);
                const __m512i   wv  = _mm512_shuffle_epi8(lut, nib);
                const __m512i   qv  = _mm512_maskz_loadu_epi8(static_cast<__mmask64>(0xFFFFFFFFULL),
                                                              ap.q.data() + (t0 + t) * ap.n + 32 * i);
                const __m512i   qs  = neg_q_a5(qv, _mm512_movepi8_mask(wv));
                const int32_t   is  = hsum512_a5(_mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_abs_epi8(wv), qs), ones16));
                s8[i & 7]           = s8[i & 7] + (hs_e8m0_half(b[0]) * ap.d[(t0 + t) * nb + i]) * static_cast<float>(is);
            }
            y[(t0 + t) * ys + r] = k_reduce8(s8);
        }
    }
}

Q4_HS_AVX512_INL void hs_q4k_unpack_sc_mn_a5(const uint8_t * b, uint32_t & sc_lo4, uint32_t & sc_hi4, __m256i & mn) {
    uint32_t ut0 = 0, ut1 = 0, ut2 = 0;
    std::memcpy(&ut0, b + 4, 4);
    std::memcpy(&ut1, b + 8, 4);
    std::memcpy(&ut2, b + 12, 4);
    sc_lo4                = ut0 & 0x3F3F3F3Fu;
    const uint32_t mn_lo4 = ut1 & 0x3F3F3F3Fu;
    sc_hi4                = (ut2 & 0x0F0F0F0Fu) | ((ut0 >> 2) & 0x30303030u);
    const uint32_t mn_hi4 = ((ut2 >> 4) & 0x0F0F0F0Fu) | ((ut1 >> 2) & 0x30303030u);
    const uint64_t mn_u64 = static_cast<uint64_t>(mn_lo4) | (static_cast<uint64_t>(mn_hi4) << 32);
    const __m128i  mn8    = _mm_cvtsi64_si128(static_cast<long long>(mn_u64));
    mn                    = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(mn8, mn8));
}

Q4_HS_AVX512_INL __m512i hs_q4k_sc_vec_a5(uint32_t sc_lo4, uint32_t sc_hi4, int c) {
    const uint32_t w   = (c < 2) ? sc_lo4 : sc_hi4;
    const int      sh  = (c & 1) * 16;
    const short    slo = static_cast<short>((w >> sh) & 0xFFu);
    const short    shi = static_cast<short>((w >> (sh + 8)) & 0xFFu);
    return join_a5(_mm256_set1_epi16(slo), _mm256_set1_epi16(shi));
}

Q4_HS_AVX512_FN void gemm_q4_k_rows_avx512(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                           int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb  = ap.nb;
    const __m512i m0f = _mm512_set1_epi8(0x0F);

    if (tn == 1) {
        const int8_t *  q0   = ap.q.data() + t0 * ap.n;
        const int16_t * s0   = ap.s.data() + t0 * ap.s_per;
        const float *   d0   = ap.d.data() + t0 * nb;
        float *         yout = y + t0 * ys;
        int64_t         r    = r0;
        for (; r + 1 < r1; r += 2) {
            const uint8_t * p0        = w + static_cast<size_t>(r) * rb;
            const uint8_t * p1        = p0 + rb;
            float           acc0[8]   = {0, 0, 0, 0, 0, 0, 0, 0};
            float           acc1[8]   = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int64_t i = 0; i < nb; ++i) {
                if (i + 4 < nb) {
                    const size_t pf = static_cast<size_t>(i + 4) * 144u;
                    if (pf < rb) {
                        hs_prefetch_t0(p0 + pf);
                        hs_prefetch_t0(p1 + pf);
                    }
                    if (pf + 64u < rb) {
                        hs_prefetch_t0(p0 + pf + 64u);
                        hs_prefetch_t0(p1 + pf + 64u);
                    }
                }
                const uint8_t * b0  = p0 + static_cast<size_t>(i) * 144u;
                const uint8_t * b1  = p1 + static_cast<size_t>(i) * 144u;
                const float     fd0 = k_fp16_at(b0);
                const float     fm0 = k_fp16_at(b0 + 2);
                const float     fd1 = k_fp16_at(b1);
                const float     fm1 = k_fp16_at(b1 + 2);
                if (hs_tile_blocks_zero(ap, t0, 1, i, 1) && hs_finite(fd0) && hs_finite(fm0) && hs_finite(fd1) && hs_finite(fm1)) {
                    continue;
                }
                uint32_t        sc_lo0, sc_hi0, sc_lo1, sc_hi1;
                __m256i         mn0, mn1;
                hs_q4k_unpack_sc_mn_a5(b0, sc_lo0, sc_hi0, mn0);
                hs_q4k_unpack_sc_mn_a5(b1, sc_lo1, sc_hi1, mn1);

                const int8_t * qi   = q0 + 256 * i;
                __m512i        sum0 = _mm512_setzero_si512();
                __m512i        sum1 = _mm512_setzero_si512();
                for (int c = 0; c < 4; ++c) {
                    const __m512i qx  = ld512_a5(qi + 64 * c);
                    const __m256i q0v = ld256_a5(b0 + 16 + 32 * c);
                    const __m512i u0  = _mm512_and_si512(join_a5(q0v, _mm256_srli_epi16(q0v, 4)), m0f);
                    sum0              = _mm512_add_epi32(sum0, _mm512_madd_epi16(_mm512_maddubs_epi16(u0, qx),
                                                                                 hs_q4k_sc_vec_a5(sc_lo0, sc_hi0, c)));
                    const __m256i q1v = ld256_a5(b1 + 16 + 32 * c);
                    const __m512i u1  = _mm512_and_si512(join_a5(q1v, _mm256_srli_epi16(q1v, 4)), m0f);
                    sum1              = _mm512_add_epi32(sum1, _mm512_madd_epi16(_mm512_maddubs_epi16(u1, qx),
                                                                                 hs_q4k_sc_vec_a5(sc_lo1, sc_hi1, c)));
                }
                const float   dx    = d0[i];
                const __m256i sv    = ld256_a5(s0 + 16 * i);
                const int32_t isum0 = hsum512_a5(sum0);
                const int32_t msum0 = hsum_i32_256_a5(_mm256_madd_epi16(sv, mn0));
                acc0[i & 7]         = acc0[i & 7] + ((fd0 * dx) * static_cast<float>(isum0) - (fm0 * dx) * static_cast<float>(msum0));
                const int32_t isum1 = hsum512_a5(sum1);
                const int32_t msum1 = hsum_i32_256_a5(_mm256_madd_epi16(sv, mn1));
                acc1[i & 7]         = acc1[i & 7] + ((fd1 * dx) * static_cast<float>(isum1) - (fm1 * dx) * static_cast<float>(msum1));
            }
            yout[r]     = k_reduce8(acc0);
            yout[r + 1] = k_reduce8(acc1);
        }
        for (; r < r1; ++r) {
            const uint8_t * p      = w + static_cast<size_t>(r) * rb;
            float           acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int64_t i = 0; i < nb; ++i) {
                if (i + 4 < nb) {
                    const size_t pf = static_cast<size_t>(i + 4) * 144u;
                    if (pf < rb) hs_prefetch_t0(p + pf);
                    if (pf + 64u < rb) hs_prefetch_t0(p + pf + 64u);
                }
                const uint8_t * b  = p + static_cast<size_t>(i) * 144u;
                const float     fd = k_fp16_at(b);
                const float     fm = k_fp16_at(b + 2);
                if (hs_skip_block2(ap, t0, 1, i, fd, fm)) {
                    continue;
                }
                uint32_t        sc_lo, sc_hi;
                __m256i         mn;
                hs_q4k_unpack_sc_mn_a5(b, sc_lo, sc_hi, mn);
                const int8_t * qi  = q0 + 256 * i;
                __m512i        sum = _mm512_setzero_si512();
                for (int c = 0; c < 4; ++c) {
                    const __m256i q   = ld256_a5(b + 16 + 32 * c);
                    const __m512i u   = _mm512_and_si512(join_a5(q, _mm256_srli_epi16(q, 4)), m0f);
                    const __m512i p16 = _mm512_maddubs_epi16(u, ld512_a5(qi + 64 * c));
                    sum               = _mm512_add_epi32(sum, _mm512_madd_epi16(p16, hs_q4k_sc_vec_a5(sc_lo, sc_hi, c)));
                }
                const float   dx   = d0[i];
                const int32_t isum = hsum512_a5(sum);
                const int32_t msum = hsum_i32_256_a5(_mm256_madd_epi16(ld256_a5(s0 + 16 * i), mn));
                acc[i & 7]         = acc[i & 7] + ((fd * dx) * static_cast<float>(isum) - (fm * dx) * static_cast<float>(msum));
            }
            yout[r] = k_reduce8(acc);
        }
        return;
    }

    float   acc[k_batch_tile][8];
    __m512i u[4], mv[4];
    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) {
            hs_prefetch_t0(p + rb);
        }
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 4 < nb) {
                const size_t pf = static_cast<size_t>(i + 4) * 144u;
                if (pf < rb) hs_prefetch_t0(p + pf);
                if (pf + 64u < rb) hs_prefetch_t0(p + pf + 64u);
            }
            const uint8_t * b  = p + static_cast<size_t>(i) * 144u;
            const float     fd = k_fp16_at(b);
            const float     fm = k_fp16_at(b + 2);
            if (hs_skip_block2(ap, t0, tn, i, fd, fm)) {
                continue;
            }
            uint32_t        sc_lo, sc_hi;
            __m256i         mn;
            hs_q4k_unpack_sc_mn_a5(b, sc_lo, sc_hi, mn);
            for (int c = 0; c < 4; ++c) {
                const __m256i q = ld256_a5(b + 16 + 32 * c);
                u[c]            = _mm512_and_si512(join_a5(q, _mm256_srli_epi16(q, 4)), m0f);
                mv[c]           = hs_q4k_sc_vec_a5(sc_lo, sc_hi, c);
            }
            for (int64_t t = 0; t < tn; ++t) {
                const int8_t *  q   = ap.q.data() + (t0 + t) * ap.n + 256 * i;
                const int16_t * s16 = ap.s.data() + (t0 + t) * ap.s_per + 16 * i;
                const float     dx  = ap.d[(t0 + t) * nb + i];
                __m512i         sum = _mm512_setzero_si512();
                for (int c = 0; c < 4; ++c) {
                    const __m512i p16 = _mm512_maddubs_epi16(u[c], ld512_a5(q + 64 * c));
                    sum               = _mm512_add_epi32(sum, _mm512_madd_epi16(p16, mv[c]));
                }
                const int32_t isum = hsum512_a5(sum);
                const int32_t msum = hsum_i32_256_a5(_mm256_madd_epi16(ld256_a5(s16), mn));
                const float   rv   = (fd * dx) * static_cast<float>(isum) - (fm * dx) * static_cast<float>(msum);
                acc[t][i & 7]      = acc[t][i & 7] + rv;
            }
        }
        for (int64_t t = 0; t < tn; ++t) {
            y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
        }
    }
}

Q4_HS_AVX512_FN void gemm_q6_k_rows_avx512(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                           int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb  = ap.nb;
    const __m512i m0f = _mm512_set1_epi8(0x0F);
    const __m512i m03 = _mm512_set1_epi8(0x03);
    const __m512i c32 = _mm512_set1_epi8(32);

    if (tn == 1) {
        const int8_t * q0   = ap.q.data() + t0 * ap.n;
        const float *  d0   = ap.d.data() + t0 * nb;
        float *        yout = y + t0 * ys;
        int64_t        r    = r0;
        for (; r + 1 < r1; r += 2) {
            const uint8_t * p0      = w + static_cast<size_t>(r) * rb;
            const uint8_t * p1      = p0 + rb;
            float           acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            float           acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int64_t i = 0; i < nb; ++i) {
                if (i + 4 < nb) {
                    const size_t pf = static_cast<size_t>(i + 4) * 210u;
                    if (pf < rb) {
                        hs_prefetch_t0(p0 + pf);
                        hs_prefetch_t0(p1 + pf);
                    }
                    if (pf + 128u < rb) {
                        hs_prefetch_t0(p0 + pf + 128u);
                        hs_prefetch_t0(p1 + pf + 128u);
                    }
                }
                const uint8_t * b0   = p0 + static_cast<size_t>(i) * 210u;
                const uint8_t * b1   = p1 + static_cast<size_t>(i) * 210u;
                const float     fd0  = k_fp16_at(b0 + 208);
                const float     fd1  = k_fp16_at(b1 + 208);
                if (hs_skip_block2(ap, t0, 1, i, fd0, fd1)) {
                    continue;
                }
                const __m512i   mv0  = _mm512_castsi256_si512(_mm256_cvtepi8_epi16(ld128_a5(b0 + 192)));
                const __m512i   mv1  = _mm512_castsi256_si512(_mm256_cvtepi8_epi16(ld128_a5(b1 + 192)));
                const int8_t *  qi   = q0 + 256 * i;
                __m512i         sum0 = _mm512_setzero_si512();
                __m512i         sum1 = _mm512_setzero_si512();
                for (int c = 0; c < 4; ++c) {
                    const int     h   = c >> 1;
                    const int     e   = c & 1;
                    const __m512i qx  = ld512_a5(qi + 64 * c);

                    const __m512i ql0  = join_a5(ld256_a5(b0 + 64 * h), ld256_a5(b0 + 64 * h + 32));
                    const __m512i lo0  = _mm512_and_si512(e ? _mm512_srli_epi16(ql0, 4) : ql0, m0f);
                    const __m256i qh0  = ld256_a5(b0 + 128 + 32 * h);
                    const __m512i qh02 = join_a5(_mm256_srli_epi16(qh0, 4 * e), _mm256_srli_epi16(qh0, 4 * e + 2));
                    const __m512i wv0  = _mm512_sub_epi8(_mm512_or_si512(lo0, _mm512_slli_epi16(_mm512_and_si512(qh02, m03), 4)), c32);
                    const __m512i p160 = _mm512_maddubs_epi16(_mm512_abs_epi8(wv0), neg_q_a5(qx, _mm512_movepi8_mask(wv0)));
                    sum0               = _mm512_add_epi32(sum0, _mm512_madd_epi16(p160, zmul_a5(mv0, c)));

                    const __m512i ql1  = join_a5(ld256_a5(b1 + 64 * h), ld256_a5(b1 + 64 * h + 32));
                    const __m512i lo1  = _mm512_and_si512(e ? _mm512_srli_epi16(ql1, 4) : ql1, m0f);
                    const __m256i qh1  = ld256_a5(b1 + 128 + 32 * h);
                    const __m512i qh12 = join_a5(_mm256_srli_epi16(qh1, 4 * e), _mm256_srli_epi16(qh1, 4 * e + 2));
                    const __m512i wv1  = _mm512_sub_epi8(_mm512_or_si512(lo1, _mm512_slli_epi16(_mm512_and_si512(qh12, m03), 4)), c32);
                    const __m512i p161 = _mm512_maddubs_epi16(_mm512_abs_epi8(wv1), neg_q_a5(qx, _mm512_movepi8_mask(wv1)));
                    sum1               = _mm512_add_epi32(sum1, _mm512_madd_epi16(p161, zmul_a5(mv1, c)));
                }
                const float dx = d0[i];
                acc0[i & 7]    = acc0[i & 7] + (fd0 * dx) * static_cast<float>(hsum512_a5(sum0));
                acc1[i & 7]    = acc1[i & 7] + (fd1 * dx) * static_cast<float>(hsum512_a5(sum1));
            }
            yout[r]     = k_reduce8(acc0);
            yout[r + 1] = k_reduce8(acc1);
        }
        for (; r < r1; ++r) {
            const uint8_t * p      = w + static_cast<size_t>(r) * rb;
            float           acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int64_t i = 0; i < nb; ++i) {
                if (i + 4 < nb) {
                    const size_t pf = static_cast<size_t>(i + 4) * 210u;
                    if (pf < rb) hs_prefetch_t0(p + pf);
                    if (pf + 128u < rb) hs_prefetch_t0(p + pf + 128u);
                }
                const uint8_t * b      = p + static_cast<size_t>(i) * 210u;
                const float     fd     = k_fp16_at(b + 208);
                if (hs_skip_block(ap, t0, 1, i, fd)) {
                    continue;
                }
                const __m512i   mulvec = _mm512_castsi256_si512(_mm256_cvtepi8_epi16(ld128_a5(b + 192)));
                const int8_t *  qi     = q0 + 256 * i;
                __m512i         sum    = _mm512_setzero_si512();
                for (int c = 0; c < 4; ++c) {
                    const int     h   = c >> 1;
                    const int     e   = c & 1;
                    const __m512i ql  = join_a5(ld256_a5(b + 64 * h), ld256_a5(b + 64 * h + 32));
                    const __m512i lo  = _mm512_and_si512(e ? _mm512_srli_epi16(ql, 4) : ql, m0f);
                    const __m256i qh  = ld256_a5(b + 128 + 32 * h);
                    const __m512i qh2 = join_a5(_mm256_srli_epi16(qh, 4 * e), _mm256_srli_epi16(qh, 4 * e + 2));
                    const __m512i hi  = _mm512_slli_epi16(_mm512_and_si512(qh2, m03), 4);
                    const __m512i wv  = _mm512_sub_epi8(_mm512_or_si512(lo, hi), c32);
                    const __m512i qv  = neg_q_a5(ld512_a5(qi + 64 * c), _mm512_movepi8_mask(wv));
                    const __m512i p16 = _mm512_maddubs_epi16(_mm512_abs_epi8(wv), qv);
                    sum               = _mm512_add_epi32(sum, _mm512_madd_epi16(p16, zmul_a5(mulvec, c)));
                }
                acc[i & 7] = acc[i & 7] + (fd * d0[i]) * static_cast<float>(hsum512_a5(sum));
            }
            yout[r] = k_reduce8(acc);
        }
        return;
    }

    float     acc[k_batch_tile][8];
    __m512i   u[4], mv[4];
    __mmask64 neg[4];

    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) {
            hs_prefetch_t0(p + rb);
        }
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 4 < nb) {
                const size_t pf = static_cast<size_t>(i + 4) * 210u;
                if (pf < rb) hs_prefetch_t0(p + pf);
                if (pf + 128u < rb) hs_prefetch_t0(p + pf + 128u);
            }
            const uint8_t * b      = p + static_cast<size_t>(i) * 210u;
            const float     fd     = k_fp16_at(b + 208);
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            const __m512i   mulvec = _mm512_castsi256_si512(_mm256_cvtepi8_epi16(ld128_a5(b + 192)));
            for (int c = 0; c < 4; ++c) {
                const int     h   = c >> 1;
                const int     e   = c & 1;
                const __m512i ql  = join_a5(ld256_a5(b + 64 * h), ld256_a5(b + 64 * h + 32));
                const __m512i lo  = _mm512_and_si512(e ? _mm512_srli_epi16(ql, 4) : ql, m0f);
                const __m256i qh  = ld256_a5(b + 128 + 32 * h);
                const __m512i qh2 = join_a5(_mm256_srli_epi16(qh, 4 * e), _mm256_srli_epi16(qh, 4 * e + 2));
                const __m512i hi  = _mm512_slli_epi16(_mm512_and_si512(qh2, m03), 4);
                const __m512i wv  = _mm512_sub_epi8(_mm512_or_si512(lo, hi), c32);
                u[c]              = _mm512_abs_epi8(wv);
                neg[c]            = _mm512_movepi8_mask(wv);
                mv[c]             = zmul_a5(mulvec, c);
            }
            for (int64_t t = 0; t < tn; ++t) {
                const int8_t * q   = ap.q.data() + (t0 + t) * ap.n + 256 * i;
                const float    dx  = ap.d[(t0 + t) * nb + i];
                __m512i        sum = _mm512_setzero_si512();
                for (int c = 0; c < 4; ++c) {
                    const __m512i qv  = neg_q_a5(ld512_a5(q + 64 * c), neg[c]);
                    const __m512i p16 = _mm512_maddubs_epi16(u[c], qv);
                    sum               = _mm512_add_epi32(sum, _mm512_madd_epi16(p16, mv[c]));
                }
                acc[t][i & 7] = acc[t][i & 7] + (fd * dx) * static_cast<float>(hsum512_a5(sum));
            }
        }
        for (int64_t t = 0; t < tn; ++t) {
            y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
        }
    }
}

Q4_HS_AVX512_INL __m512i fitq_acc_quad_a5(__m512i acc, __m512i u, __m512i a, __m512i v80, __m512i ones16) {
    const __m512i   vs  = _mm512_xor_si512(u, v80);
    const __mmask64 neg = _mm512_movepi8_mask(vs);
    const __m512i   vu  = _mm512_abs_epi8(vs);
    const __m512i   vas = _mm512_mask_sub_epi8(a, neg, _mm512_setzero_si512(), a);
    const __m512i   p16 = _mm512_maddubs_epi16(vu, vas);
    return _mm512_add_epi32(acc, _mm512_madd_epi16(p16, ones16));
}

Q4_HS_AVX512_INL void fitq_store_quad_a5(__m512i acc, int32_t bias, int32_t * out) {
    const __m256i lo  = _mm512_castsi512_si256(acc);
    const __m256i hi  = _mm512_extracti64x4_epi64(acc, 1);
    const __m256i s1  = _mm256_hadd_epi32(lo, hi);
    const __m256i s2  = _mm256_hadd_epi32(s1, s1);
    const __m128i r01 = _mm256_castsi256_si128(s2);
    const __m128i r23 = _mm256_extracti128_si256(s2, 1);
    out[0]            = _mm_cvtsi128_si32(r01) + bias;
    out[1]            = _mm_extract_epi32(r23, 0) + bias;
    out[2]            = _mm_extract_epi32(r01, 1) + bias;
    out[3]            = _mm_extract_epi32(r23, 1) + bias;
}

template <int8_t Code>
Q4_HS_AVX512_INL void fitq_decode_tile_a5(const uint8_t * tile_ptr, __m512i q4[4]) {
    if constexpr (Code == 0) {
        const __m512i vK = _mm512_broadcast_i32x4(
            _mm_setr_epi32(static_cast<int>(0x229C08B7u), static_cast<int>(0x1721C301u),
                           static_cast<int>(0x1CBE79B1u), static_cast<int>(0xEF93FDEDu)));
        const __m512i vM      = _mm512_set1_epi32(static_cast<int>(0x87878787u));
        const __m512i shuf_k8 = _mm512_broadcast_i32x4(_mm_setr_epi8(7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7));
        const __m512i W       = ld512_a5(tile_ptr);
        const __m512i idx[4]  = {
            _mm512_setr_epi32(15, 0, 0, 0, 0, 1, 0, 0, 1, 2, 0, 0, 2, 3, 0, 0),
            _mm512_setr_epi32(3, 4, 0, 0, 4, 5, 0, 0, 5, 6, 0, 0, 6, 7, 0, 0),
            _mm512_setr_epi32(7, 8, 0, 0, 8, 9, 0, 0, 9, 10, 0, 0, 10, 11, 0, 0),
            _mm512_setr_epi32(11, 12, 0, 0, 12, 13, 0, 0, 13, 14, 0, 0, 14, 15, 0, 0),
        };
        for (int grp = 0; grp < 4; ++grp) {
            const __m512i vx = _mm512_shuffle_epi8(_mm512_permutexvar_epi32(idx[grp], W), shuf_k8);
            const __m512i p  = _mm512_mullo_epi32(vx, vK);
            const __m512i y  = _mm512_and_si512(p, vM);
            q4[grp]          = _mm512_add_epi32(p, _mm512_add_epi32(y, _mm512_slli_epi32(y, 4)));
        }
    } else if constexpr (Code == 4) {
        const __m512i vK0 = _mm512_broadcast_i32x4(
            _mm_setr_epi32(static_cast<int>(0xA4B0A0D3u), static_cast<int>(0x56A38BFBu),
                           static_cast<int>(0x67BC822Du), static_cast<int>(0xED744423u)));
        const __m512i vK1 = _mm512_broadcast_i32x4(
            _mm_setr_epi32(static_cast<int>(0xCA260199u), static_cast<int>(0xE0A3BAE7u),
                           static_cast<int>(0x30541CA5u), static_cast<int>(0x6764AA37u)));
        const __m512i v0F     = _mm512_set1_epi32(0x0F0F0F0F);
        const __m512i v03     = _mm512_set1_epi32(0x03030303);
        const __m512i shuf_k8 = _mm512_broadcast_i32x4(_mm_setr_epi8(7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7));
        const __m512i idx_f2  = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
        const __m512i sh_f2   = _mm512_broadcast_i32x4(_mm_setr_epi32(0, 2, 4, 6));
        const __m512i W       = ld512_a5(tile_ptr);
        const uint8_t * wf    = tile_ptr + 64;
        const __m512i idx[4]  = {
            _mm512_setr_epi32(15, 0, 0, 0, 0, 1, 0, 0, 1, 2, 0, 0, 2, 3, 0, 0),
            _mm512_setr_epi32(3, 4, 0, 0, 4, 5, 0, 0, 5, 6, 0, 0, 6, 7, 0, 0),
            _mm512_setr_epi32(7, 8, 0, 0, 8, 9, 0, 0, 9, 10, 0, 0, 10, 11, 0, 0),
            _mm512_setr_epi32(11, 12, 0, 0, 12, 13, 0, 0, 13, 14, 0, 0, 14, 15, 0, 0),
        };
        for (int grp = 0; grp < 4; ++grp) {
            const __m512i vx = _mm512_shuffle_epi8(_mm512_permutexvar_epi32(idx[grp], W), shuf_k8);
            const __m512i a  = _mm512_mullo_epi32(vx, vK0);
            const __m512i b  = _mm512_mullo_epi32(vx, vK1);
            const __m512i cv = _mm512_add_epi32(
                _mm512_add_epi32(_mm512_and_si512(a, v0F), _mm512_and_si512(_mm512_srli_epi32(a, 4), v0F)),
                _mm512_and_si512(b, v0F));
            const __m512i f4 = _mm512_broadcast_i32x4(ld128_a5(wf + 16 * grp));
            const __m512i vf = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi32(idx_f2, f4), sh_f2), v03);
            q4[grp]          = _mm512_add_epi32(cv, _mm512_slli_epi32(vf, 2));
        }
    } else {
        uint32_t words[48];
        uint8_t  qtile[256];
        const fitq_code_info * ci = fitq_code_spec(Code);
        std::memcpy(words, tile_ptr, static_cast<size_t>(ci->W) * 4u);
        fitq_decode_tile_u8(Code, words, qtile);
        for (int grp = 0; grp < 4; ++grp) {
            q4[grp] = ld512_a5(qtile + 64 * grp);
        }
    }
}

template <int8_t Code>
Q4_HS_AVX512_FN void fitq_strip_avx512_impl(const uint8_t * strip_data, int64_t K, const int8_t * a_q,
                                            const int32_t * xsum, int64_t nt, int32_t * acc_out) {
    constexpr int    kW[7]   = {16, 20, 24, 28, 32, 40, 48};
    constexpr size_t tstride = (Code >= 0) ? static_cast<size_t>(kW[Code >= 0 ? Code : 0]) * 4u : 0u;
    const int64_t    tiles_k = K / 16;
    const __m512i    v80     = _mm512_set1_epi8(static_cast<char>(0x80u));
    const __m512i    ones16  = _mm512_set1_epi16(1);

    for (int64_t t0 = 0; t0 < nt; t0 += k_batch_tile) {
        const int64_t tn = (nt - t0) < k_batch_tile ? (nt - t0) : k_batch_tile;
        __m512i       acc[k_batch_tile][4];
        for (int64_t t = 0; t < tn; ++t) {
            for (int g = 0; g < 4; ++g) {
                acc[t][g] = _mm512_setzero_si512();
            }
        }
        for (int64_t tc = 0; tc < tiles_k; ++tc) {
            __m512i q4[4];
            if constexpr (Code < 0) {
                if (tc + 6 < tiles_k) {
                    hs_prefetch_t0(strip_data + static_cast<size_t>(tc + 6) * 16u);
                    hs_prefetch_t0(strip_data + 8u * static_cast<size_t>(K) + static_cast<size_t>(tc + 6) * 16u);
                }
                for (int g = 0; g < 4; ++g) {
                    const __m128i r0 = ld128_a5(strip_data + static_cast<size_t>(4 * g + 0) * static_cast<size_t>(K) +
                                                static_cast<size_t>(tc) * 16u);
                    const __m128i r1 = ld128_a5(strip_data + static_cast<size_t>(4 * g + 1) * static_cast<size_t>(K) +
                                                static_cast<size_t>(tc) * 16u);
                    const __m128i r2 = ld128_a5(strip_data + static_cast<size_t>(4 * g + 2) * static_cast<size_t>(K) +
                                                static_cast<size_t>(tc) * 16u);
                    const __m128i r3 = ld128_a5(strip_data + static_cast<size_t>(4 * g + 3) * static_cast<size_t>(K) +
                                                static_cast<size_t>(tc) * 16u);
                    const __m256i lo = _mm256_inserti128_si256(_mm256_castsi128_si256(r0), r1, 1);
                    const __m256i hi = _mm256_inserti128_si256(_mm256_castsi128_si256(r2), r3, 1);
                    q4[g]            = join_a5(lo, hi);
                }
            } else {
                if (tc + 6 < tiles_k) {
                    hs_prefetch_t0(strip_data + static_cast<size_t>(tc + 6) * tstride);
                }
                fitq_decode_tile_a5<Code>(strip_data + static_cast<size_t>(tc) * tstride, q4);
            }
            for (int64_t t = 0; t < tn; ++t) {
                const __m512i va = _mm512_broadcast_i32x4(ld128_a5(a_q + (t0 + t) * K + tc * 16));
                for (int g = 0; g < 4; ++g) {
                    acc[t][g] = fitq_acc_quad_a5(acc[t][g], q4[g], va, v80, ones16);
                }
            }
        }
        for (int64_t t = 0; t < tn; ++t) {
            const int32_t bt = 128 * xsum[t0 + t];
            for (int g = 0; g < 4; ++g) {
                fitq_store_quad_a5(acc[t][g], bt, acc_out + (t0 + t) * 16 + 4 * g);
            }
        }
    }
}

static void fitq_strip_avx512_dispatch(int8_t code, const uint8_t * strip_data, int64_t K, const int8_t * a_q,
                                       const int32_t * xsum, int64_t nt, int32_t * acc_out) {
    switch (code) {
        case -1: fitq_strip_avx512_impl<-1>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 0:  fitq_strip_avx512_impl<0>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 1:  fitq_strip_avx512_impl<1>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 2:  fitq_strip_avx512_impl<2>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 3:  fitq_strip_avx512_impl<3>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 4:  fitq_strip_avx512_impl<4>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 5:  fitq_strip_avx512_impl<5>(strip_data, K, a_q, xsum, nt, acc_out); return;
        default: fitq_strip_avx512_impl<6>(strip_data, K, a_q, xsum, nt, acc_out); return;
    }
}

// #2007: AVX-512 IQ2/IQ1 kernels using hardware vpmovqd (_mm512_cvtepi64_epi32) for sign/delta unpacking.
Q4_HS_AVX512_INL __m512i vpmovqd_iq1_delta64_a5(uint8_t octet_bits) {
    const __m256i sm8 = expand_8bits_vpmovqd_avx512(octet_bits);  // hardware vpmovqd
    const __m256i d32 = _mm256_or_si256(_mm256_srai_epi32(sm8, 31), _mm256_set1_epi32(1));
    const __m512i d64 = _mm512_cvtepi32_epi64(d32);
    const __m512i sh  = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 8, 8, 8, 8));
    return _mm512_shuffle_epi8(d64, sh);
}

Q4_HS_AVX512_INL void hs_run_iq_avx512_block(const __m512i u[4], const __mmask64 neg[4], const __m512i mv[4], float fd,
                                             int64_t i, const ActPack & ap, int64_t t0, int64_t tn,
                                             float acc[k_batch_tile][8]) {
    const int64_t nb = ap.nb;
    for (int64_t t = 0; t < tn; ++t) {
        const int8_t * q   = ap.q.data() + (t0 + t) * ap.n + 256 * i;
        const float    dx  = ap.d[(t0 + t) * nb + i];
        __m512i        sum = _mm512_setzero_si512();
        for (int c = 0; c < 4; ++c) {
            const __m512i qv  = neg_q_a5(ld512_a5(q + 64 * c), neg[c]);
            const __m512i p16 = _mm512_maddubs_epi16(u[c], qv);
            sum               = _mm512_add_epi32(sum, _mm512_madd_epi16(p16, mv[c]));
        }
        acc[t][i & 7] = acc[t][i & 7] + (fd * dx) * static_cast<float>(hsum512_a5(sum));
    }
}

Q4_HS_AVX512_INL __mmask64 hs_iq_even_sign_mask64(uint32_t a0, uint32_t a1) noexcept {
    const uint32_t s0 = static_cast<uint32_t>(mq::signs.evenMask[a0 & 127u]) |
                        (static_cast<uint32_t>(mq::signs.evenMask[(a0 >> 7) & 127u]) << 8) |
                        (static_cast<uint32_t>(mq::signs.evenMask[(a0 >> 14) & 127u]) << 16) |
                        (static_cast<uint32_t>(mq::signs.evenMask[(a0 >> 21) & 127u]) << 24);
    const uint32_t s1 = static_cast<uint32_t>(mq::signs.evenMask[a1 & 127u]) |
                        (static_cast<uint32_t>(mq::signs.evenMask[(a1 >> 7) & 127u]) << 8) |
                        (static_cast<uint32_t>(mq::signs.evenMask[(a1 >> 14) & 127u]) << 16) |
                        (static_cast<uint32_t>(mq::signs.evenMask[(a1 >> 21) & 127u]) << 24);
    return static_cast<__mmask64>(static_cast<uint64_t>(s0) | (static_cast<uint64_t>(s1) << 32));
}

Q4_HS_AVX512_INL __m512i hs_iq_mul2_a5(int m0, int m1) {
    return join_a5(_mm256_set1_epi16(static_cast<short>(m0)), _mm256_set1_epi16(static_cast<short>(m1)));
}

Q4_HS_AVX512_INL __m512i hs_iq_mul4_a5(int m0, int m1, int m2, int m3) {
    return join_a5(_mm256_set_m128i(_mm_set1_epi16(static_cast<short>(m1)), _mm_set1_epi16(static_cast<short>(m0))),
                   _mm256_set_m128i(_mm_set1_epi16(static_cast<short>(m3)), _mm_set1_epi16(static_cast<short>(m2))));
}

Q4_HS_AVX512_INL __m512i hs_iq2_xs_chunk_a5(const uint8_t * b, int c, __m512i qx) {
    const uint8_t * v  = b + 2 + 16 * c;
    const int       v0 = k_le16(v + 0), v1 = k_le16(v + 2), v2 = k_le16(v + 4), v3 = k_le16(v + 6);
    const int       v4 = k_le16(v + 8), v5 = k_le16(v + 10), v6 = k_le16(v + 12), v7 = k_le16(v + 14);
    const __m512i   u  = _mm512_set_epi64(static_cast<long long>(mq::grids.twoRows512[v7 & 511]),
                                          static_cast<long long>(mq::grids.twoRows512[v6 & 511]),
                                          static_cast<long long>(mq::grids.twoRows512[v5 & 511]),
                                          static_cast<long long>(mq::grids.twoRows512[v4 & 511]),
                                          static_cast<long long>(mq::grids.twoRows512[v3 & 511]),
                                          static_cast<long long>(mq::grids.twoRows512[v2 & 511]),
                                          static_cast<long long>(mq::grids.twoRows512[v1 & 511]),
                                          static_cast<long long>(mq::grids.twoRows512[v0 & 511]));
    const uint32_t  s0 = static_cast<uint32_t>(mq::signs.evenMask[v0 >> 9]) |
                         (static_cast<uint32_t>(mq::signs.evenMask[v1 >> 9]) << 8) |
                         (static_cast<uint32_t>(mq::signs.evenMask[v2 >> 9]) << 16) |
                         (static_cast<uint32_t>(mq::signs.evenMask[v3 >> 9]) << 24);
    const uint32_t  s1 = static_cast<uint32_t>(mq::signs.evenMask[v4 >> 9]) |
                         (static_cast<uint32_t>(mq::signs.evenMask[v5 >> 9]) << 8) |
                         (static_cast<uint32_t>(mq::signs.evenMask[v6 >> 9]) << 16) |
                         (static_cast<uint32_t>(mq::signs.evenMask[v7 >> 9]) << 24);
    const __mmask64 neg = static_cast<__mmask64>(static_cast<uint64_t>(s0) | (static_cast<uint64_t>(s1) << 32));
    const int       sc0 = b[66 + 2 * c];
    const int       sc1 = b[66 + 2 * c + 1];
    const __m512i   mv  = hs_iq_mul4_a5(2 * (sc0 & 0xF) + 1, 2 * (sc0 >> 4) + 1,
                                        2 * (sc1 & 0xF) + 1, 2 * (sc1 >> 4) + 1);
    return _mm512_madd_epi16(_mm512_maddubs_epi16(u, neg_q_a5(qx, neg)), mv);
}

Q4_HS_AVX512_INL __m512i hs_iq3_s_chunk_a5(const uint8_t * b, int c, __m512i qx) {
    const int       j0  = 2 * c;
    const int       j1  = 2 * c + 1;
    const uint8_t * q0  = b + 2 + 8 * j0;
    const uint8_t * q1  = b + 2 + 8 * j1;
    const int       hb0 = b[66 + j0];
    const int       hb1 = b[66 + j1];
    const __m512i   u   = _mm512_set_epi32(
        static_cast<int>(mq::grids.threeRows512[q1[7] | ((hb1 << 1) & 256)]),
        static_cast<int>(mq::grids.threeRows512[q1[6] | ((hb1 << 2) & 256)]),
        static_cast<int>(mq::grids.threeRows512[q1[5] | ((hb1 << 3) & 256)]),
        static_cast<int>(mq::grids.threeRows512[q1[4] | ((hb1 << 4) & 256)]),
        static_cast<int>(mq::grids.threeRows512[q1[3] | ((hb1 << 5) & 256)]),
        static_cast<int>(mq::grids.threeRows512[q1[2] | ((hb1 << 6) & 256)]),
        static_cast<int>(mq::grids.threeRows512[q1[1] | ((hb1 << 7) & 256)]),
        static_cast<int>(mq::grids.threeRows512[q1[0] | ((hb1 << 8) & 256)]),
        static_cast<int>(mq::grids.threeRows512[q0[7] | ((hb0 << 1) & 256)]),
        static_cast<int>(mq::grids.threeRows512[q0[6] | ((hb0 << 2) & 256)]),
        static_cast<int>(mq::grids.threeRows512[q0[5] | ((hb0 << 3) & 256)]),
        static_cast<int>(mq::grids.threeRows512[q0[4] | ((hb0 << 4) & 256)]),
        static_cast<int>(mq::grids.threeRows512[q0[3] | ((hb0 << 5) & 256)]),
        static_cast<int>(mq::grids.threeRows512[q0[2] | ((hb0 << 6) & 256)]),
        static_cast<int>(mq::grids.threeRows512[q0[1] | ((hb0 << 7) & 256)]),
        static_cast<int>(mq::grids.threeRows512[q0[0] | ((hb0 << 8) & 256)]));
    const uint64_t  s_lo = static_cast<uint64_t>(k_le32(b + 74 + 8 * c));
    const uint64_t  s_hi = static_cast<uint64_t>(k_le32(b + 74 + 8 * c + 4));
    const __mmask64 neg  = static_cast<__mmask64>(s_lo | (s_hi << 32));
    const int       s0   = b[106 + c] & 0xF;
    const int       s1   = b[106 + c] >> 4;
    const __m512i   mv   = hs_iq_mul2_a5(1 + 2 * s0, 1 + 2 * s1);
    return _mm512_madd_epi16(_mm512_maddubs_epi16(u, neg_q_a5(qx, neg)), mv);
}

template <bool FastVec>
Q4_HS_AVX512_FN void gemm_iq2_xxs_rows_avx512_impl(const uint8_t * w, size_t rb, int64_t r0, int64_t r1,
                                                   const ActPack & ap, int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb = ap.nb;
    if (tn == 1) {
        const int8_t * q0   = ap.q.data() + t0 * ap.n;
        const float *  d0   = ap.d.data() + t0 * nb;
        float *        yout = y + t0 * ys;
        for (int64_t r = r0; r < r1; ++r) {
            const uint8_t * p      = w + static_cast<size_t>(r) * rb;
            float           acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            __m512          vacc   = _mm512_setzero_ps();
            for (int64_t i = 0; i < nb; ++i) {
                if (i + 4 < nb) {
                    const size_t pf = static_cast<size_t>(i + 4) * 66u;
                    if (pf < rb) hs_prefetch_t0(p + pf);
                }
                const uint8_t * b  = p + static_cast<size_t>(i) * 66u;
                const float     fd = k_fp16_at(b) * 0.125f;
                if (hs_skip_block(ap, t0, 1, i, fd)) {
                    continue;
                }
                const __m512i sum = hs_iq2_xxs_block_dot_a5(b, q0 + 256 * i);
                if constexpr (FastVec) {
                    vacc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum), _mm512_set1_ps(fd * d0[i]), vacc);
                } else {
                    acc[i & 7] = acc[i & 7] + (fd * d0[i]) * static_cast<float>(hsum512_a5(sum));
                }
            }
            if constexpr (FastVec) {
                yout[r] = hsum512_ps_a5(vacc);
            } else {
                yout[r] = k_reduce8(acc);
            }
        }
        return;
    }

    float     acc[k_batch_tile][8];
    __m512    vacc[k_batch_tile];
    __m512i   u[4], mv[4];
    __mmask64 neg[4];

    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) hs_prefetch_t0(p + rb);
        if constexpr (FastVec) {
            for (int64_t t = 0; t < tn; ++t) vacc[t] = _mm512_setzero_ps();
        } else {
            std::memset(acc, 0, sizeof(acc));
        }
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 4 < nb) {
                const size_t pf = static_cast<size_t>(i + 4) * 66u;
                if (pf < rb) hs_prefetch_t0(p + pf);
            }
            const uint8_t * b  = p + static_cast<size_t>(i) * 66u;
            const float     fd = k_fp16_at(b) * 0.125f;
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            hs_iq2_xxs_decode_block_a5(b, u, neg, mv);
            if constexpr (FastVec) {
                for (int64_t t = 0; t < tn; ++t) {
                    const int8_t * qi = ap.q.data() + (t0 + t) * ap.n + 256 * i;
                    __m512i sum = _mm512_madd_epi16(_mm512_maddubs_epi16(u[0], neg_q_a5(ld512_a5(qi + 0), neg[0])), mv[0]);
                    sum = _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_maddubs_epi16(u[1], neg_q_a5(ld512_a5(qi + 64), neg[1])), mv[1]));
                    sum = _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_maddubs_epi16(u[2], neg_q_a5(ld512_a5(qi + 128), neg[2])), mv[2]));
                    sum = _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_maddubs_epi16(u[3], neg_q_a5(ld512_a5(qi + 192), neg[3])), mv[3]));
                    vacc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum), _mm512_set1_ps(fd * ap.d[(t0 + t) * nb + i]), vacc[t]);
                }
            } else {
                hs_run_iq_avx512_block(u, neg, mv, fd, i, ap, t0, tn, acc);
            }
        }
        if constexpr (FastVec) {
            for (int64_t t = 0; t < tn; ++t) y[(t0 + t) * ys + r] = hsum512_ps_a5(vacc[t]);
        } else {
            for (int64_t t = 0; t < tn; ++t) y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
        }
    }
}

Q4_HS_AVX512_FN void gemm_iq2_xxs_rows_avx512(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                              int64_t t0, int64_t tn, float * y, int64_t ys) {
    gemm_iq2_xxs_rows_avx512_impl<false>(w, rb, r0, r1, ap, t0, tn, y, ys);
}

Q4_HS_AVX512_FN void gemm_iq2_xxs_rows_avx512_fast(const uint8_t * w, size_t rb, int64_t r0, int64_t r1,
                                                   const ActPack & ap, int64_t t0, int64_t tn, float * y, int64_t ys) {
    gemm_iq2_xxs_rows_avx512_impl<true>(w, rb, r0, r1, ap, t0, tn, y, ys);
}

Q4_HS_AVX512_FN void gemm_iq2_xs_rows_avx512(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                             int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb = ap.nb;
    if (tn == 1) {
        const int8_t * q0   = ap.q.data() + t0 * ap.n;
        const float *  d0   = ap.d.data() + t0 * nb;
        float *        yout = y + t0 * ys;
        int64_t        r    = r0;
        for (; r + 1 < r1; r += 2) {
            const uint8_t * p0      = w + static_cast<size_t>(r) * rb;
            const uint8_t * p1      = p0 + rb;
            float           acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            float           acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int64_t i = 0; i < nb; ++i) {
                if (i + 4 < nb) {
                    const size_t pf = static_cast<size_t>(i + 4) * 74u;
                    if (pf < rb) {
                        hs_prefetch_t0(p0 + pf);
                        hs_prefetch_t0(p1 + pf);
                    }
                }
                const uint8_t * b0  = p0 + static_cast<size_t>(i) * 74u;
                const uint8_t * b1  = p1 + static_cast<size_t>(i) * 74u;
                const float     fd0 = k_fp16_at(b0) * 0.125f;
                const float     fd1 = k_fp16_at(b1) * 0.125f;
                if (hs_skip_block2(ap, t0, 1, i, fd0, fd1)) {
                    continue;
                }
                const int8_t * qi   = q0 + 256 * i;
                __m512i        sum0 = _mm512_setzero_si512();
                __m512i        sum1 = _mm512_setzero_si512();
                for (int c = 0; c < 4; ++c) {
                    const __m512i qx = ld512_a5(qi + 64 * c);
                    sum0             = _mm512_add_epi32(sum0, hs_iq2_xs_chunk_a5(b0, c, qx));
                    sum1             = _mm512_add_epi32(sum1, hs_iq2_xs_chunk_a5(b1, c, qx));
                }
                const float dx = d0[i];
                acc0[i & 7]    = acc0[i & 7] + (fd0 * dx) * static_cast<float>(hsum512_a5(sum0));
                acc1[i & 7]    = acc1[i & 7] + (fd1 * dx) * static_cast<float>(hsum512_a5(sum1));
            }
            yout[r]     = k_reduce8(acc0);
            yout[r + 1] = k_reduce8(acc1);
        }
        for (; r < r1; ++r) {
            const uint8_t * p      = w + static_cast<size_t>(r) * rb;
            float           acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int64_t i = 0; i < nb; ++i) {
                if (i + 4 < nb) {
                    const size_t pf = static_cast<size_t>(i + 4) * 74u;
                    if (pf < rb) hs_prefetch_t0(p + pf);
                }
                const uint8_t * b  = p + static_cast<size_t>(i) * 74u;
                const float     fd = k_fp16_at(b) * 0.125f;
                if (hs_skip_block(ap, t0, 1, i, fd)) {
                    continue;
                }
                const int8_t * qi  = q0 + 256 * i;
                __m512i        sum = _mm512_setzero_si512();
                for (int c = 0; c < 4; ++c) {
                    sum = _mm512_add_epi32(sum, hs_iq2_xs_chunk_a5(b, c, ld512_a5(qi + 64 * c)));
                }
                acc[i & 7] = acc[i & 7] + (fd * d0[i]) * static_cast<float>(hsum512_a5(sum));
            }
            yout[r] = k_reduce8(acc);
        }
        return;
    }

    float     acc[k_batch_tile][8];
    __m512i   u[4], mv[4];
    __mmask64 neg[4];

    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) prefetch_t2(p + rb);
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 2 < nb) prefetch_t2(p + static_cast<size_t>(i + 2) * 74u);
            const uint8_t * b  = p + static_cast<size_t>(i) * 74u;
            const float     fd = k_fp16_at(b) * 0.125f;
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            for (int c = 0; c < 4; ++c) {
                const uint8_t * v  = b + 2 + 16 * c;
                const int       v0 = k_le16(v + 0), v1 = k_le16(v + 2), v2 = k_le16(v + 4), v3 = k_le16(v + 6);
                const int       v4 = k_le16(v + 8), v5 = k_le16(v + 10), v6 = k_le16(v + 12), v7 = k_le16(v + 14);
                u[c] = _mm512_set_epi64(static_cast<long long>(mq::grids.twoRows512[v7 & 511]),
                                        static_cast<long long>(mq::grids.twoRows512[v6 & 511]),
                                        static_cast<long long>(mq::grids.twoRows512[v5 & 511]),
                                        static_cast<long long>(mq::grids.twoRows512[v4 & 511]),
                                        static_cast<long long>(mq::grids.twoRows512[v3 & 511]),
                                        static_cast<long long>(mq::grids.twoRows512[v2 & 511]),
                                        static_cast<long long>(mq::grids.twoRows512[v1 & 511]),
                                        static_cast<long long>(mq::grids.twoRows512[v0 & 511]));
                const uint32_t s0 = static_cast<uint32_t>(mq::signs.evenMask[v0 >> 9]) |
                                    (static_cast<uint32_t>(mq::signs.evenMask[v1 >> 9]) << 8) |
                                    (static_cast<uint32_t>(mq::signs.evenMask[v2 >> 9]) << 16) |
                                    (static_cast<uint32_t>(mq::signs.evenMask[v3 >> 9]) << 24);
                const uint32_t s1 = static_cast<uint32_t>(mq::signs.evenMask[v4 >> 9]) |
                                    (static_cast<uint32_t>(mq::signs.evenMask[v5 >> 9]) << 8) |
                                    (static_cast<uint32_t>(mq::signs.evenMask[v6 >> 9]) << 16) |
                                    (static_cast<uint32_t>(mq::signs.evenMask[v7 >> 9]) << 24);
                neg[c]          = static_cast<__mmask64>(static_cast<uint64_t>(s0) | (static_cast<uint64_t>(s1) << 32));
                const int sc0   = b[66 + 2 * c];
                const int sc1   = b[66 + 2 * c + 1];
                mv[c]           = hs_iq_mul4_a5(2 * (sc0 & 0xF) + 1, 2 * (sc0 >> 4) + 1,
                                                2 * (sc1 & 0xF) + 1, 2 * (sc1 >> 4) + 1);
            }
            hs_run_iq_avx512_block(u, neg, mv, fd, i, ap, t0, tn, acc);
        }
        for (int64_t t = 0; t < tn; ++t) y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
    }
}

template <bool FastVec>
Q4_HS_AVX512_FN void gemm_iq2_s_rows_avx512_impl(const uint8_t * w, size_t rb, int64_t r0, int64_t r1,
                                                 const ActPack & ap, int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb = ap.nb;
    if (tn == 1) {
        const int8_t * q0   = ap.q.data() + t0 * ap.n;
        const float *  d0   = ap.d.data() + t0 * nb;
        float *        yout = y + t0 * ys;
        for (int64_t r = r0; r < r1; ++r) {
            const uint8_t * p      = w + static_cast<size_t>(r) * rb;
            float           acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            __m512          vacc   = _mm512_setzero_ps();
            for (int64_t i = 0; i < nb; ++i) {
                if (i + 4 < nb) {
                    const size_t pf = static_cast<size_t>(i + 4) * 82u;
                    if (pf < rb) hs_prefetch_t0(p + pf);
                }
                const uint8_t * b  = p + static_cast<size_t>(i) * 82u;
                const float     fd = k_fp16_at(b) * 0.125f;
                if (hs_skip_block(ap, t0, 1, i, fd)) {
                    continue;
                }
                const __m512i sum = hs_iq2_s_block_dot_a5(b, q0 + 256 * i);
                if constexpr (FastVec) {
                    vacc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum), _mm512_set1_ps(fd * d0[i]), vacc);
                } else {
                    acc[i & 7] = acc[i & 7] + (fd * d0[i]) * static_cast<float>(hsum512_a5(sum));
                }
            }
            if constexpr (FastVec) {
                yout[r] = hsum512_ps_a5(vacc);
            } else {
                yout[r] = k_reduce8(acc);
            }
        }
        return;
    }

    float     acc[k_batch_tile][8];
    __m512    vacc[k_batch_tile];
    __m512i   u[4], mv[4];
    __mmask64 neg[4];

    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) hs_prefetch_t0(p + rb);
        if constexpr (FastVec) {
            for (int64_t t = 0; t < tn; ++t) vacc[t] = _mm512_setzero_ps();
        } else {
            std::memset(acc, 0, sizeof(acc));
        }
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 4 < nb) {
                const size_t pf = static_cast<size_t>(i + 4) * 82u;
                if (pf < rb) hs_prefetch_t0(p + pf);
            }
            const uint8_t * b  = p + static_cast<size_t>(i) * 82u;
            const float     fd = k_fp16_at(b) * 0.125f;
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            hs_iq2_s_decode_block_a5(b, u, neg, mv);
            if constexpr (FastVec) {
                for (int64_t t = 0; t < tn; ++t) {
                    const int8_t * qi = ap.q.data() + (t0 + t) * ap.n + 256 * i;
                    __m512i sum = _mm512_madd_epi16(_mm512_maddubs_epi16(u[0], neg_q_a5(ld512_a5(qi + 0), neg[0])), mv[0]);
                    sum = _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_maddubs_epi16(u[1], neg_q_a5(ld512_a5(qi + 64), neg[1])), mv[1]));
                    sum = _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_maddubs_epi16(u[2], neg_q_a5(ld512_a5(qi + 128), neg[2])), mv[2]));
                    sum = _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_maddubs_epi16(u[3], neg_q_a5(ld512_a5(qi + 192), neg[3])), mv[3]));
                    vacc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum), _mm512_set1_ps(fd * ap.d[(t0 + t) * nb + i]), vacc[t]);
                }
            } else {
                hs_run_iq_avx512_block(u, neg, mv, fd, i, ap, t0, tn, acc);
            }
        }
        if constexpr (FastVec) {
            for (int64_t t = 0; t < tn; ++t) y[(t0 + t) * ys + r] = hsum512_ps_a5(vacc[t]);
        } else {
            for (int64_t t = 0; t < tn; ++t) y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
        }
    }
}

Q4_HS_AVX512_FN void gemm_iq2_s_rows_avx512(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                            int64_t t0, int64_t tn, float * y, int64_t ys) {
    gemm_iq2_s_rows_avx512_impl<false>(w, rb, r0, r1, ap, t0, tn, y, ys);
}

Q4_HS_AVX512_FN void gemm_iq2_s_rows_avx512_fast(const uint8_t * w, size_t rb, int64_t r0, int64_t r1,
                                                 const ActPack & ap, int64_t t0, int64_t tn, float * y, int64_t ys) {
    gemm_iq2_s_rows_avx512_impl<true>(w, rb, r0, r1, ap, t0, tn, y, ys);
}

template <bool FastVec>
Q4_HS_AVX512_FN void gemm_iq3_xxs_rows_avx512_impl(const uint8_t * w, size_t rb, int64_t r0, int64_t r1,
                                                   const ActPack & ap, int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb = ap.nb;
    if (tn == 1) {
        const int8_t * q0   = ap.q.data() + t0 * ap.n;
        const float *  d0   = ap.d.data() + t0 * nb;
        float *        yout = y + t0 * ys;
        for (int64_t r = r0; r < r1; ++r) {
            const uint8_t * p      = w + static_cast<size_t>(r) * rb;
            float           acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            __m512          vacc   = _mm512_setzero_ps();
            for (int64_t i = 0; i < nb; ++i) {
                if (i + 4 < nb) {
                    const size_t pf = static_cast<size_t>(i + 4) * 98u;
                    if (pf < rb) hs_prefetch_t0(p + pf);
                }
                const uint8_t * b  = p + static_cast<size_t>(i) * 98u;
                const float     fd = k_fp16_at(b) * 0.25f;
                if (hs_skip_block(ap, t0, 1, i, fd)) {
                    continue;
                }
                const __m512i sum = hs_iq3_xxs_block_dot_a5(b, q0 + 256 * i);
                if constexpr (FastVec) {
                    vacc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum), _mm512_set1_ps(fd * d0[i]), vacc);
                } else {
                    acc[i & 7] = acc[i & 7] + (fd * d0[i]) * static_cast<float>(hsum512_a5(sum));
                }
            }
            if constexpr (FastVec) {
                yout[r] = hsum512_ps_a5(vacc);
            } else {
                yout[r] = k_reduce8(acc);
            }
        }
        return;
    }

    float     acc[k_batch_tile][8];
    __m512    vacc[k_batch_tile];
    __m512i   u[4], mv[4];
    __mmask64 neg[4];

    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) hs_prefetch_t0(p + rb);
        if constexpr (FastVec) {
            for (int64_t t = 0; t < tn; ++t) vacc[t] = _mm512_setzero_ps();
        } else {
            std::memset(acc, 0, sizeof(acc));
        }
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 4 < nb) {
                const size_t pf = static_cast<size_t>(i + 4) * 98u;
                if (pf < rb) hs_prefetch_t0(p + pf);
            }
            const uint8_t * b  = p + static_cast<size_t>(i) * 98u;
            const float     fd = k_fp16_at(b) * 0.25f;
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            hs_iq3_xxs_decode_block_a5(b, u, neg, mv);
            if constexpr (FastVec) {
                for (int64_t t = 0; t < tn; ++t) {
                    const int8_t * qi = ap.q.data() + (t0 + t) * ap.n + 256 * i;
                    __m512i sum = _mm512_madd_epi16(_mm512_maddubs_epi16(u[0], neg_q_a5(ld512_a5(qi + 0), neg[0])), mv[0]);
                    sum = _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_maddubs_epi16(u[1], neg_q_a5(ld512_a5(qi + 64), neg[1])), mv[1]));
                    sum = _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_maddubs_epi16(u[2], neg_q_a5(ld512_a5(qi + 128), neg[2])), mv[2]));
                    sum = _mm512_add_epi32(sum, _mm512_madd_epi16(_mm512_maddubs_epi16(u[3], neg_q_a5(ld512_a5(qi + 192), neg[3])), mv[3]));
                    vacc[t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(sum), _mm512_set1_ps(fd * ap.d[(t0 + t) * nb + i]), vacc[t]);
                }
            } else {
                hs_run_iq_avx512_block(u, neg, mv, fd, i, ap, t0, tn, acc);
            }
        }
        if constexpr (FastVec) {
            for (int64_t t = 0; t < tn; ++t) y[(t0 + t) * ys + r] = hsum512_ps_a5(vacc[t]);
        } else {
            for (int64_t t = 0; t < tn; ++t) y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
        }
    }
}

Q4_HS_AVX512_FN void gemm_iq3_xxs_rows_avx512(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                              int64_t t0, int64_t tn, float * y, int64_t ys) {
    gemm_iq3_xxs_rows_avx512_impl<false>(w, rb, r0, r1, ap, t0, tn, y, ys);
}

Q4_HS_AVX512_FN void gemm_iq3_xxs_rows_avx512_fast(const uint8_t * w, size_t rb, int64_t r0, int64_t r1,
                                                   const ActPack & ap, int64_t t0, int64_t tn, float * y, int64_t ys) {
    gemm_iq3_xxs_rows_avx512_impl<true>(w, rb, r0, r1, ap, t0, tn, y, ys);
}

Q4_HS_AVX512_FN void gemm_iq3_s_rows_avx512(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                            int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb = ap.nb;
    if (tn == 1) {
        const int8_t * q0   = ap.q.data() + t0 * ap.n;
        const float *  d0   = ap.d.data() + t0 * nb;
        float *        yout = y + t0 * ys;
        int64_t        r    = r0;
        for (; r + 1 < r1; r += 2) {
            const uint8_t * p0      = w + static_cast<size_t>(r) * rb;
            const uint8_t * p1      = p0 + rb;
            float           acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            float           acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int64_t i = 0; i < nb; ++i) {
                if (i + 4 < nb) {
                    const size_t pf = static_cast<size_t>(i + 4) * 110u;
                    if (pf < rb) {
                        hs_prefetch_t0(p0 + pf);
                        hs_prefetch_t0(p1 + pf);
                    }
                }
                const uint8_t * b0  = p0 + static_cast<size_t>(i) * 110u;
                const uint8_t * b1  = p1 + static_cast<size_t>(i) * 110u;
                const float     fd0 = k_fp16_at(b0);
                const float     fd1 = k_fp16_at(b1);
                if (hs_skip_block2(ap, t0, 1, i, fd0, fd1)) {
                    continue;
                }
                const int8_t * qi   = q0 + 256 * i;
                __m512i        sum0 = _mm512_setzero_si512();
                __m512i        sum1 = _mm512_setzero_si512();
                for (int c = 0; c < 4; ++c) {
                    const __m512i qx = ld512_a5(qi + 64 * c);
                    sum0             = _mm512_add_epi32(sum0, hs_iq3_s_chunk_a5(b0, c, qx));
                    sum1             = _mm512_add_epi32(sum1, hs_iq3_s_chunk_a5(b1, c, qx));
                }
                const float dx = d0[i];
                acc0[i & 7]    = acc0[i & 7] + (fd0 * dx) * static_cast<float>(hsum512_a5(sum0));
                acc1[i & 7]    = acc1[i & 7] + (fd1 * dx) * static_cast<float>(hsum512_a5(sum1));
            }
            yout[r]     = k_reduce8(acc0);
            yout[r + 1] = k_reduce8(acc1);
        }
        for (; r < r1; ++r) {
            const uint8_t * p      = w + static_cast<size_t>(r) * rb;
            float           acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int64_t i = 0; i < nb; ++i) {
                if (i + 4 < nb) {
                    const size_t pf = static_cast<size_t>(i + 4) * 110u;
                    if (pf < rb) hs_prefetch_t0(p + pf);
                }
                const uint8_t * b  = p + static_cast<size_t>(i) * 110u;
                const float     fd = k_fp16_at(b);
                if (hs_skip_block(ap, t0, 1, i, fd)) {
                    continue;
                }
                const int8_t * qi  = q0 + 256 * i;
                __m512i        sum = _mm512_setzero_si512();
                for (int c = 0; c < 4; ++c) {
                    sum = _mm512_add_epi32(sum, hs_iq3_s_chunk_a5(b, c, ld512_a5(qi + 64 * c)));
                }
                acc[i & 7] = acc[i & 7] + (fd * d0[i]) * static_cast<float>(hsum512_a5(sum));
            }
            yout[r] = k_reduce8(acc);
        }
        return;
    }

    float     acc[k_batch_tile][8];
    __m512i   u[4], mv[4];
    __mmask64 neg[4];

    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) prefetch_t2(p + rb);
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 2 < nb) prefetch_t2(p + static_cast<size_t>(i + 2) * 110u);
            const uint8_t * b  = p + static_cast<size_t>(i) * 110u;
            const float     fd = k_fp16_at(b);
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            for (int c = 0; c < 4; ++c) {
                const int       j0  = 2 * c;
                const int       j1  = 2 * c + 1;
                const uint8_t * q0  = b + 2 + 8 * j0;
                const uint8_t * q1  = b + 2 + 8 * j1;
                const int       hb0 = b[66 + j0];
                const int       hb1 = b[66 + j1];
                u[c] = _mm512_set_epi32(
                    static_cast<int>(mq::grids.threeRows512[q1[7] | ((hb1 << 1) & 256)]),
                    static_cast<int>(mq::grids.threeRows512[q1[6] | ((hb1 << 2) & 256)]),
                    static_cast<int>(mq::grids.threeRows512[q1[5] | ((hb1 << 3) & 256)]),
                    static_cast<int>(mq::grids.threeRows512[q1[4] | ((hb1 << 4) & 256)]),
                    static_cast<int>(mq::grids.threeRows512[q1[3] | ((hb1 << 5) & 256)]),
                    static_cast<int>(mq::grids.threeRows512[q1[2] | ((hb1 << 6) & 256)]),
                    static_cast<int>(mq::grids.threeRows512[q1[1] | ((hb1 << 7) & 256)]),
                    static_cast<int>(mq::grids.threeRows512[q1[0] | ((hb1 << 8) & 256)]),
                    static_cast<int>(mq::grids.threeRows512[q0[7] | ((hb0 << 1) & 256)]),
                    static_cast<int>(mq::grids.threeRows512[q0[6] | ((hb0 << 2) & 256)]),
                    static_cast<int>(mq::grids.threeRows512[q0[5] | ((hb0 << 3) & 256)]),
                    static_cast<int>(mq::grids.threeRows512[q0[4] | ((hb0 << 4) & 256)]),
                    static_cast<int>(mq::grids.threeRows512[q0[3] | ((hb0 << 5) & 256)]),
                    static_cast<int>(mq::grids.threeRows512[q0[2] | ((hb0 << 6) & 256)]),
                    static_cast<int>(mq::grids.threeRows512[q0[1] | ((hb0 << 7) & 256)]),
                    static_cast<int>(mq::grids.threeRows512[q0[0] | ((hb0 << 8) & 256)]));
                const uint64_t s_lo = static_cast<uint64_t>(k_le32(b + 74 + 8 * c));
                const uint64_t s_hi = static_cast<uint64_t>(k_le32(b + 74 + 8 * c + 4));
                neg[c]              = static_cast<__mmask64>(s_lo | (s_hi << 32));
                const int s0        = b[106 + c] & 0xF;
                const int s1        = b[106 + c] >> 4;
                mv[c]               = hs_iq_mul2_a5(1 + 2 * s0, 1 + 2 * s1);
            }
            hs_run_iq_avx512_block(u, neg, mv, fd, i, ap, t0, tn, acc);
        }
        for (int64_t t = 0; t < tn; ++t) y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
    }
}

Q4_HS_AVX512_FN void gemm_iq1_s_rows_avx512(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                            int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb  = ap.nb;
    const __m512i mf8 = _mm512_set1_epi8(static_cast<char>(0xF8));
    float         acc[k_batch_tile][8];
    __m512i       u[4], mv[4];
    __mmask64     neg[4];
    int16_t       mul[16];

    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) prefetch_t2(p + rb);
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 2 < nb) prefetch_t2(p + static_cast<size_t>(i + 2) * 50u);
            const uint8_t * b  = p + static_cast<size_t>(i) * 50u;
            const float     fd = k_fp16_at(b) * 0.125f;
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            for (int ib = 0; ib < 8; ++ib) {
                mul[2 * ib] = mul[2 * ib + 1] = static_cast<int16_t>(2 * ((k_le16(b + 34 + 2 * ib) >> 12) & 7u) + 1);
            }
            const __m512i mulvec = _mm512_castsi256_si512(ld256_a5(mul));
            for (int c = 0; c < 4; ++c) {
                const int       h0 = k_le16(b + 34 + 4 * c), h1 = k_le16(b + 36 + 4 * c);
                const uint8_t * q0 = b + 2 + 8 * c;
                const uint8_t * q1 = q0 + 4;
                const __m512i   g  = _mm512_set_epi64(
                    static_cast<long long>(mq::books.ternaryRows[q1[3] | ((h1 >> 1) & 0x700)]),
                    static_cast<long long>(mq::books.ternaryRows[q1[2] | ((h1 << 2) & 0x700)]),
                    static_cast<long long>(mq::books.ternaryRows[q1[1] | ((h1 << 5) & 0x700)]),
                    static_cast<long long>(mq::books.ternaryRows[q1[0] | ((h1 << 8) & 0x700)]),
                    static_cast<long long>(mq::books.ternaryRows[q0[3] | ((h0 >> 1) & 0x700)]),
                    static_cast<long long>(mq::books.ternaryRows[q0[2] | ((h0 << 2) & 0x700)]),
                    static_cast<long long>(mq::books.ternaryRows[q0[1] | ((h0 << 5) & 0x700)]),
                    static_cast<long long>(mq::books.ternaryRows[q0[0] | ((h0 << 8) & 0x700)]));
                const uint8_t oct_bits = static_cast<uint8_t>(((h0 & 0x8000) ? 0x0Fu : 0x00u) |
                                                              ((h1 & 0x8000) ? 0xF0u : 0x00u));
                const __m512i delta    = vpmovqd_iq1_delta64_a5(oct_bits);
                const __m512i wv       = _mm512_add_epi8(_mm512_and_si512(_mm512_slli_epi16(g, 3), mf8), delta);
                u[c]                   = _mm512_abs_epi8(wv);
                neg[c]                 = _mm512_movepi8_mask(wv);
                mv[c]                  = zmul_a5(mulvec, c);
            }
            hs_run_iq_avx512_block(u, neg, mv, fd, i, ap, t0, tn, acc);
        }
        for (int64_t t = 0; t < tn; ++t) y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
    }
}

Q4_HS_AVX512_FN void gemm_iq1_m_rows_avx512(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                            int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb  = ap.nb;
    const __m512i mf8 = _mm512_set1_epi8(static_cast<char>(0xF8));
    float         acc[k_batch_tile][8];
    __m512i       u[4], mv[4];
    __mmask64     neg[4];
    int16_t       mul[16];

    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) prefetch_t2(p + rb);
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 2 < nb) prefetch_t2(p + static_cast<size_t>(i + 2) * 56u);
            const uint8_t * b = p + static_cast<size_t>(i) * 56u;
            uint16_t        sc[4];
            for (int k = 0; k < 4; ++k) sc[k] = k_le16(b + 48 + 2 * k);
            const uint16_t dbits = static_cast<uint16_t>(
                (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
            const float fd = k_fp16(dbits) * 0.125f;
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            for (int ib = 0; ib < 8; ++ib) {
                const int sh    = 6 * (ib & 1);
                const int s     = sc[ib >> 1];
                mul[2 * ib]     = static_cast<int16_t>(2 * ((s >> sh) & 7) + 1);
                mul[2 * ib + 1] = static_cast<int16_t>(2 * ((s >> (sh + 3)) & 7) + 1);
            }
            const __m512i mulvec = _mm512_castsi256_si512(ld256_a5(mul));
            for (int c = 0; c < 4; ++c) {
                const int       h0 = b[32 + 4 * c + 0], h1 = b[32 + 4 * c + 1];
                const int       h2 = b[32 + 4 * c + 2], h3 = b[32 + 4 * c + 3];
                const uint8_t * q0 = b + 8 * c;
                const uint8_t * q1 = q0 + 4;
                const __m512i   g  = _mm512_set_epi64(
                    static_cast<long long>(mq::books.ternaryRows[q1[3] | ((h3 << 4) & 0x700)]),
                    static_cast<long long>(mq::books.ternaryRows[q1[2] | ((h3 << 8) & 0x700)]),
                    static_cast<long long>(mq::books.ternaryRows[q1[1] | ((h2 << 4) & 0x700)]),
                    static_cast<long long>(mq::books.ternaryRows[q1[0] | ((h2 << 8) & 0x700)]),
                    static_cast<long long>(mq::books.ternaryRows[q0[3] | ((h1 << 4) & 0x700)]),
                    static_cast<long long>(mq::books.ternaryRows[q0[2] | ((h1 << 8) & 0x700)]),
                    static_cast<long long>(mq::books.ternaryRows[q0[1] | ((h0 << 4) & 0x700)]),
                    static_cast<long long>(mq::books.ternaryRows[q0[0] | ((h0 << 8) & 0x700)]));
                const uint8_t oct_bits = static_cast<uint8_t>(
                    ((h0 & 0x08) ? 0x01u : 0u) | ((h0 & 0x80) ? 0x02u : 0u) |
                    ((h1 & 0x08) ? 0x04u : 0u) | ((h1 & 0x80) ? 0x08u : 0u) |
                    ((h2 & 0x08) ? 0x10u : 0u) | ((h2 & 0x80) ? 0x20u : 0u) |
                    ((h3 & 0x08) ? 0x40u : 0u) | ((h3 & 0x80) ? 0x80u : 0u));
                const __m512i delta = vpmovqd_iq1_delta64_a5(oct_bits);
                const __m512i wv    = _mm512_add_epi8(_mm512_and_si512(_mm512_slli_epi16(g, 3), mf8), delta);
                u[c]                = _mm512_abs_epi8(wv);
                neg[c]              = _mm512_movepi8_mask(wv);
                mv[c]               = zmul_a5(mulvec, c);
            }
            hs_run_iq_avx512_block(u, neg, mv, fd, i, ap, t0, tn, acc);
        }
        for (int64_t t = 0; t < tn; ++t) y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
    }
}

Q4_HS_AVX512_FN void gemm_iq4_xs_rows_avx512(const uint8_t * w, size_t rb, int64_t r0, int64_t r1, const ActPack & ap,
                                             int64_t t0, int64_t tn, float * y, int64_t ys) {
    const int64_t nb     = ap.nb;
    const __m128i m0f128 = _mm_set1_epi8(0x0F);
    const __m256i lut256 =
        _mm256_broadcastsi128_si256(ld128_a5(mq::grids.curveLevels));
    const __m512i lut512 = join_a5(lut256, lut256);
    float         acc[k_batch_tile][8];
    __m512i       u[4], mv[4];
    __mmask64     neg[4];
    int16_t       mul[16];

    for (int64_t r = r0; r < r1; ++r) {
        const uint8_t * p = w + static_cast<size_t>(r) * rb;
        if (r + 1 < r1) prefetch_t2(p + rb);
        std::memset(acc, 0, sizeof(acc));
        for (int64_t i = 0; i < nb; ++i) {
            if (i + 2 < nb) {
                prefetch_t2(p + static_cast<size_t>(i + 2) * 136u);
                prefetch_t2(p + static_cast<size_t>(i + 2) * 136u + 64u);
            }
            const uint8_t * b  = p + static_cast<size_t>(i) * 136u;
            const float     fd = k_fp16_at(b);
            if (hs_skip_block(ap, t0, tn, i, fd)) {
                continue;
            }
            const uint16_t shi = k_le16(b + 2);
            for (int ib = 0; ib < 8; ++ib) {
                const int ls    = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xF) | (((shi >> (2 * ib)) & 3) << 4);
                mul[2 * ib]     = static_cast<int16_t>(ls - 32);
                mul[2 * ib + 1] = static_cast<int16_t>(ls - 32);
            }
            const __m512i mulvec = _mm512_castsi256_si512(ld256_a5(mul));
            for (int c = 0; c < 4; ++c) {
                const __m128i q0   = ld128_a5(b + 8 + 32 * c);
                const __m128i q1   = ld128_a5(b + 8 + 32 * c + 16);
                const __m256i n0   = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(q0, m0f128)),
                                                             _mm_and_si128(_mm_srli_epi16(q0, 4), m0f128), 1);
                const __m256i n1   = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_and_si128(q1, m0f128)),
                                                             _mm_and_si128(_mm_srli_epi16(q1, 4), m0f128), 1);
                const __m512i wv   = _mm512_shuffle_epi8(lut512, join_a5(n0, n1));
                u[c]               = _mm512_abs_epi8(wv);
                neg[c]             = _mm512_movepi8_mask(wv);
                mv[c]              = zmul_a5(mulvec, c);
            }
            hs_run_iq_avx512_block(u, neg, mv, fd, i, ap, t0, tn, acc);
        }
        for (int64_t t = 0; t < tn; ++t) y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
    }
}

#endif  // Q4_HS_CAN_AVX512

// ===============================================================================================================
// Dispatch driver helpers

using rows_kernel_fn = void (*)(const uint8_t *, size_t, int64_t, int64_t, const ActPack &, int64_t, int64_t, float *,
                                int64_t);

static void run_rows_batched(rows_kernel_fn fn, const void * w, size_t rb, int64_t n_out, const ActPack & ap, float * y,
                             int64_t ys, thread_pool * pool) {
    const uint8_t * wp = static_cast<const uint8_t *>(w);
    auto            body = [&](int64_t r0, int64_t r1) {
        for (int64_t t0 = 0; t0 < ap.T; t0 += k_batch_tile) {
            const int64_t tn = (ap.T - t0) < k_batch_tile ? (ap.T - t0) : k_batch_tile;
            fn(wp, rb, r0, r1, ap, t0, tn, y, ys);
        }
    };
    if (pool != nullptr && pool->size() > 1 && n_out >= 16) {
        pool->parallel_for(n_out, body, 8);
    } else {
        body(0, n_out);
    }
}

// Subnormal-safe FITQ A8 input quantizer (mirrors q4_cpu.cpp's quant_fitq_a8_rows).
static void hs_quant_fitq_a8(const float * x, int64_t xs, int64_t T, int64_t K, int32_t rot_in,
                             const uint32_t * in_signs, const int32_t * in_perm, std::vector<int8_t> & a_q,
                             std::vector<float> & amax_v, std::vector<int32_t> & xsum_v) {
    const size_t Tsz  = static_cast<size_t>(T);
    const size_t Ksz  = static_cast<size_t>(K);
    const size_t xssz = static_cast<size_t>(xs);
    a_q.resize(Tsz * Ksz);
    amax_v.resize(Tsz);
    xsum_v.resize(Tsz);
    std::vector<float> xrot(Ksz);
    for (int64_t t = 0; t < T; ++t) {
        const float * xt = x + static_cast<size_t>(t) * xssz;
        if (rot_in > 1 || in_perm != nullptr || in_signs != nullptr) {
            fitq_rotate_in_f32(xt, xrot.data(), K, rot_in, in_signs, in_perm);
        } else {
            std::memcpy(xrot.data(), xt, static_cast<size_t>(K) * sizeof(float));
        }
        float amax = 1e-8f;
        int   bad  = 0;
        for (int64_t j = 0; j < K; ++j) {
            const float a = std::fabs(xrot[static_cast<size_t>(j)]);
            bad |= !(a <= FLT_MAX);
            if (a > amax) {
                amax = a;
            }
        }
        int8_t * dst = a_q.data() + t * K;
        if (bad) {
            std::memset(dst, 0, static_cast<size_t>(K));
            amax_v[static_cast<size_t>(t)] = std::numeric_limits<float>::quiet_NaN();
            xsum_v[static_cast<size_t>(t)] = 0;
            continue;
        }
        const float inv  = 127.0f / amax;
        int32_t     xsum = 0;
        for (int64_t j = 0; j < K; ++j) {
            const float xj = std::fabs(xrot[static_cast<size_t>(j)]) < k_act_tiny ? 0.0f : xrot[static_cast<size_t>(j)];
            float       v  = std::nearbyint(xj * inv);
            if (v > 127.0f) {
                v = 127.0f;
            } else if (v < -127.0f) {
                v = -127.0f;
            }
            const int8_t qi = static_cast<int8_t>(static_cast<int32_t>(v));
            dst[j]          = qi;
            xsum += static_cast<int32_t>(qi);
        }
        amax_v[static_cast<size_t>(t)] = amax;
        xsum_v[static_cast<size_t>(t)] = xsum;
    }
}

// ===============================================================================================================
// Part 3: Benchmark helpers

struct BenchRng {
    uint64_t s = 0xD1B54A32D192ED03ULL;
    explicit BenchRng(uint64_t seed) : s(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uniform() noexcept { return static_cast<float>((next() >> 40) * (1.0 / 16777216.0)); }
    float normal() noexcept { return (uniform() + uniform() + uniform() + uniform() - 2.0f) * 1.7320508f; }
};

static int resolve_bench_threads(int requested) {
    return resolve_hybrid_worker_threads(requested, 256);
}

static void put_le16(uint8_t * p, uint16_t v) noexcept {
    p[0] = static_cast<uint8_t>(v & 0xFFu);
    p[1] = static_cast<uint8_t>(v >> 8);
}

static double sanitize_json_num(double v) noexcept {
    return std::isfinite(v) ? v : 0.0;
}

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (char c : s) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(c);
        } else if (static_cast<unsigned char>(c) < 0x20u) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
            out.append(buf);
        } else {
            out.push_back(c);
        }
    }
    out.push_back('"');
    return out;
}

}  // namespace

// ===============================================================================================================
// Public API

SprintIsa resolve_sprint_isa(SprintIsa requested) noexcept {
    const cpu_features & f = features();
    if (requested == SprintIsa::Scalar) {
        return SprintIsa::Scalar;
    }
    if (requested == SprintIsa::Avx512) {
#if Q4_HS_CAN_AVX512
        if (runs_avx512(f)) {
            return SprintIsa::Avx512;
        }
#endif
#if Q4_HS_CAN_AVX2
        if (runs_avx2(f)) {
            return SprintIsa::Avx2;
        }
#endif
        return SprintIsa::Scalar;
    }
    if (requested == SprintIsa::Avx2) {
#if Q4_HS_CAN_AVX2
        if (runs_avx2(f)) {
            return SprintIsa::Avx2;
        }
#endif
        return SprintIsa::Scalar;
    }
    // Auto: highest supported ISA.
#if Q4_HS_CAN_AVX512
    if (runs_avx512(f)) {
        return SprintIsa::Avx512;
    }
#endif
#if Q4_HS_CAN_AVX2
    if (runs_avx2(f)) {
        return SprintIsa::Avx2;
    }
#endif
    return SprintIsa::Scalar;
}

const char * sprint_isa_name(SprintIsa isa) noexcept {
    switch (isa) {
        case SprintIsa::Scalar: return "scalar";
        case SprintIsa::Avx2:   return "avx2";
        case SprintIsa::Avx512: return "avx512";
        case SprintIsa::Auto:   return "auto";
    }
    return "scalar";
}

// --- iq2v / iq1v public entry points ---

void iq2v_unpack_signs_scalar(const uint8_t * packed_signs, const float * mag_in, float * dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const uint32_t bit = (static_cast<uint32_t>(packed_signs[i >> 3]) >> (i & 7)) & 1u;
        uint32_t       u   = 0x3F800000u;
        if (mag_in != nullptr) {
            std::memcpy(&u, mag_in + i, sizeof(uint32_t));
        }
        u ^= (bit << 31);
        std::memcpy(dst + i, &u, sizeof(uint32_t));
    }
}

void iq2v_unpack_signs_simd(const uint8_t * packed_signs, const float * mag_in, float * dst, size_t n, SprintIsa isa) {
    if (n == 0) {
        return;
    }
    const SprintIsa eff = resolve_sprint_isa(isa);
#if Q4_HS_CAN_AVX512
    if (eff == SprintIsa::Avx512) {
        iq2v_unpack_signs_avx512(packed_signs, mag_in, dst, n);
        return;
    }
#endif
#if Q4_HS_CAN_AVX2
    if (eff == SprintIsa::Avx2) {
        iq2v_unpack_signs_avx2(packed_signs, mag_in, dst, n);
        return;
    }
#endif
    iq2v_unpack_signs_scalar(packed_signs, mag_in, dst, n);
}

void iq2v_pack_signs_scalar(const float * src, uint8_t * packed_signs, size_t n) {
    const size_t n_bytes = (n + 7u) >> 3;
    std::memset(packed_signs, 0, n_bytes);
    for (size_t i = 0; i < n; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, src + i, sizeof(uint32_t));
        packed_signs[i >> 3] |= static_cast<uint8_t>(((u >> 31) & 1u) << (i & 7));
    }
}

void iq2v_pack_signs_simd(const float * src, uint8_t * packed_signs, size_t n, SprintIsa isa) {
    if (n == 0) {
        return;
    }
    const SprintIsa eff = resolve_sprint_isa(isa);
#if Q4_HS_CAN_AVX512
    if (eff == SprintIsa::Avx512) {
        iq2v_pack_signs_avx512(src, packed_signs, n);
        return;
    }
#endif
#if Q4_HS_CAN_AVX2
    if (eff == SprintIsa::Avx2) {
        iq2v_pack_signs_avx2(src, packed_signs, n);
        return;
    }
#endif
    iq2v_pack_signs_scalar(src, packed_signs, n);
}

void iq2v_unpack_signs_i8_scalar(const uint8_t * packed_signs, const uint8_t * mag_u8, int8_t * dst_i8, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const uint32_t bit = (static_cast<uint32_t>(packed_signs[i >> 3]) >> (i & 7)) & 1u;
        const int      m   = static_cast<int>(mag_u8[i]);
        dst_i8[i]          = static_cast<int8_t>(bit ? -m : m);
    }
}

void iq2v_unpack_signs_i8_simd(const uint8_t * packed_signs, const uint8_t * mag_u8, int8_t * dst_i8, size_t n,
                               SprintIsa isa) {
    if (n == 0) {
        return;
    }
    const SprintIsa eff = resolve_sprint_isa(isa);
#if Q4_HS_CAN_AVX512
    if (eff == SprintIsa::Avx512) {
        iq2v_unpack_signs_i8_avx512(packed_signs, mag_u8, dst_i8, n);
        return;
    }
#endif
#if Q4_HS_CAN_AVX2
    if (eff == SprintIsa::Avx2) {
        iq2v_unpack_signs_i8_avx2(packed_signs, mag_u8, dst_i8, n);
        return;
    }
#endif
    iq2v_unpack_signs_i8_scalar(packed_signs, mag_u8, dst_i8, n);
}

void iq1v_unpack_signs_scalar(const uint8_t * packed_octet_signs, const float * src, float * dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const size_t   g   = i >> 3;
        const uint32_t bit = (static_cast<uint32_t>(packed_octet_signs[g >> 3]) >> (g & 7)) & 1u;
        uint32_t       u   = 0x3F800000u;
        if (src != nullptr) {
            std::memcpy(&u, src + i, sizeof(uint32_t));
        }
        u ^= (bit << 31);
        std::memcpy(dst + i, &u, sizeof(uint32_t));
    }
}

void iq1v_unpack_signs_simd(const uint8_t * packed_octet_signs, const float * src, float * dst, size_t n,
                            SprintIsa isa) {
    if (n == 0) {
        return;
    }
    const SprintIsa eff = resolve_sprint_isa(isa);
#if Q4_HS_CAN_AVX512
    if (eff == SprintIsa::Avx512) {
        iq1v_unpack_signs_avx512(packed_octet_signs, src, dst, n);
        return;
    }
#endif
#if Q4_HS_CAN_AVX2
    if (eff == SprintIsa::Avx2) {
        iq1v_unpack_signs_avx2(packed_octet_signs, src, dst, n);
        return;
    }
#endif
    iq1v_unpack_signs_scalar(packed_octet_signs, src, dst, n);
}

void iq1v_pack_signs_scalar(const float * src, uint8_t * packed_octet_signs, size_t n) {
    const size_t n_octets = (n + 7u) >> 3;
    const size_t n_bytes  = (n_octets + 7u) >> 3;
    std::memset(packed_octet_signs, 0, n_bytes);
    for (size_t g = 0; g < n_octets; ++g) {
        uint32_t u = 0;
        std::memcpy(&u, src + (g << 3), sizeof(uint32_t));
        packed_octet_signs[g >> 3] |= static_cast<uint8_t>(((u >> 31) & 1u) << (g & 7));
    }
}

void iq1v_pack_signs_simd(const float * src, uint8_t * packed_octet_signs, size_t n, SprintIsa isa) {
    if (n == 0) {
        return;
    }
    const SprintIsa eff = resolve_sprint_isa(isa);
#if Q4_HS_CAN_AVX512
    if (eff == SprintIsa::Avx512) {
        iq1v_pack_signs_avx512(src, packed_octet_signs, n);
        return;
    }
#endif
#if Q4_HS_CAN_AVX2
    if (eff == SprintIsa::Avx2) {
        iq1v_pack_signs_avx2(src, packed_octet_signs, n);
        return;
    }
#endif
    iq1v_pack_signs_scalar(src, packed_octet_signs, n);
}

void iq1v_unpack_delta_i8_scalar(const uint8_t * packed_octet_signs, const int8_t * ternary_grid, int8_t * dst_i8,
                                 size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const size_t g  = i >> 3;
        const int    ds = ((packed_octet_signs[g >> 3] >> (g & 7)) & 1u) ? -1 : 1;
        dst_i8[i]       = static_cast<int8_t>(8 * static_cast<int>(ternary_grid[i]) + ds);
    }
}

void iq1v_unpack_delta_i8_simd(const uint8_t * packed_octet_signs, const int8_t * ternary_grid, int8_t * dst_i8,
                               size_t n, SprintIsa isa) {
    if (n == 0) {
        return;
    }
    const SprintIsa eff = resolve_sprint_isa(isa);
#if Q4_HS_CAN_AVX512
    if (eff == SprintIsa::Avx512) {
        iq1v_unpack_delta_i8_avx512(packed_octet_signs, ternary_grid, dst_i8, n);
        return;
    }
#endif
#if Q4_HS_CAN_AVX2
    if (eff == SprintIsa::Avx2) {
        iq1v_unpack_delta_i8_avx2(packed_octet_signs, ternary_grid, dst_i8, n);
        return;
    }
#endif
    iq1v_unpack_delta_i8_scalar(packed_octet_signs, ternary_grid, dst_i8, n);
}

// --- Multi-row prefetched GEMV/GEMM entry points ---

namespace {

uint64_t hs_checked_mul_u64(uint64_t a, uint64_t b, const char * label) {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) {
        throw std::overflow_error(std::string(label) + ": integer overflow");
    }
    return a * b;
}

void hs_check_span_bytes(uint64_t rows, uint64_t stride, uint64_t elem_bytes, const char * label) {
    const uint64_t max_i64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    const uint64_t max_sz  = static_cast<uint64_t>(std::numeric_limits<size_t>::max());
    const uint64_t max_lim = std::min(max_i64, max_sz);
    const uint64_t elems   = hs_checked_mul_u64(rows, stride, label);
    const uint64_t bytes   = hs_checked_mul_u64(elems, elem_bytes, label);
    if (elems > max_lim || bytes > max_lim) {
        throw std::overflow_error(std::string(label) + ": padded span overflow");
    }
}

void validate_hybrid_gemm_args(const char * label, const void * w, size_t rb, int64_t n_in, int64_t n_out,
                               int64_t blk_elems, size_t blk_bytes, const float * x, int64_t xs, int64_t T,
                               float * y, int64_t ys) {
    if (w == nullptr || x == nullptr || y == nullptr) {
        throw std::invalid_argument(std::string(label) + ": null buffer");
    }
    if ((n_in % blk_elems) != 0) {
        throw std::invalid_argument(std::string(label) + ": n_in must be a multiple of " + std::to_string(blk_elems));
    }
    if (xs < n_in || ys < n_out) {
        throw std::invalid_argument(std::string(label) + ": stride smaller than matrix dimension");
    }
    const uint64_t nb     = static_cast<uint64_t>(n_in / blk_elems);
    const uint64_t min_rb = hs_checked_mul_u64(nb, static_cast<uint64_t>(blk_bytes), label);
    if (min_rb > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) || rb < static_cast<size_t>(min_rb)) {
        throw std::invalid_argument(std::string(label) + ": row_bytes smaller than quantized row size");
    }
    const uint64_t Tu    = static_cast<uint64_t>(T);
    const uint64_t s_per = (blk_elems == 256) ? hs_checked_mul_u64(nb, 16u, label) : nb;
    hs_check_span_bytes(static_cast<uint64_t>(n_out), static_cast<uint64_t>(rb), 1u, label);
    hs_check_span_bytes(Tu, static_cast<uint64_t>(n_in), sizeof(int8_t), label);
    hs_check_span_bytes(Tu, nb, sizeof(float), label);
    hs_check_span_bytes(Tu, s_per, sizeof(int16_t), label);
    hs_check_span_bytes(Tu, static_cast<uint64_t>(xs), sizeof(float), label);
    hs_check_span_bytes(Tu, static_cast<uint64_t>(ys), sizeof(float), label);
}

}  // namespace

void hybrid_gemm_q4_0(const void * w, size_t rb, int64_t n_in, int64_t n_out, const float * x, int64_t xs, int64_t T,
                      float * y, int64_t ys, thread_pool * pool, SprintIsa isa) {
    if (T <= 0 || n_out <= 0 || n_in <= 0) {
        return;
    }
    validate_hybrid_gemm_args("hybrid_gemm_q4_0", w, rb, n_in, n_out, 32, 18u, x, xs, T, y, ys);
    ActPack              fresh_ap;
    thread_local ActPack tls_ap;
    ActPack &            ap = cpu_repeatable_mode_enabled() ? fresh_ap : tls_ap;
    hs_quantize_q8_32(x, xs, T, n_in, ap);
    const SprintIsa eff = resolve_sprint_isa(isa);
    rows_kernel_fn  fn  = gemm_q4_0_rows_scalar;
#if Q4_HS_CAN_AVX512
    if (eff == SprintIsa::Avx512) {
        fn = gemm_q4_0_rows_avx512;
    }
#endif
#if Q4_HS_CAN_AVX2
    if (eff == SprintIsa::Avx2) {
        fn = gemm_q4_0_rows_avx2;
    }
#endif
    run_rows_batched(fn, w, rb, n_out, ap, y, ys, pool);
}

void hybrid_gemm_q8_0(const void * w, size_t rb, int64_t n_in, int64_t n_out, const float * x, int64_t xs, int64_t T,
                      float * y, int64_t ys, thread_pool * pool, SprintIsa isa) {
    if (T <= 0 || n_out <= 0 || n_in <= 0) {
        return;
    }
    validate_hybrid_gemm_args("hybrid_gemm_q8_0", w, rb, n_in, n_out, 32, 34u, x, xs, T, y, ys);
    ActPack              fresh_ap;
    thread_local ActPack tls_ap;
    ActPack &            ap = cpu_repeatable_mode_enabled() ? fresh_ap : tls_ap;
    hs_quantize_q8_32(x, xs, T, n_in, ap);
    const SprintIsa eff = resolve_sprint_isa(isa);
    rows_kernel_fn  fn  = gemm_q8_0_rows_scalar;
#if Q4_HS_CAN_AVX512
    if (eff == SprintIsa::Avx512) {
        fn = gemm_q8_0_rows_avx512;
    }
#endif
#if Q4_HS_CAN_AVX2
    if (eff == SprintIsa::Avx2) {
        fn = gemm_q8_0_rows_avx2;
    }
#endif
    run_rows_batched(fn, w, rb, n_out, ap, y, ys, pool);
}

void hybrid_gemm_mxfp4(const void * w, size_t rb, int64_t n_in, int64_t n_out, const float * x, int64_t xs, int64_t T,
                       float * y, int64_t ys, thread_pool * pool, SprintIsa isa) {
    if (T <= 0 || n_out <= 0 || n_in <= 0) {
        return;
    }
    validate_hybrid_gemm_args("hybrid_gemm_mxfp4", w, rb, n_in, n_out, 32, 17u, x, xs, T, y, ys);
    ActPack              fresh_ap;
    thread_local ActPack tls_ap;
    ActPack &            ap = cpu_repeatable_mode_enabled() ? fresh_ap : tls_ap;
    hs_quantize_q8_32(x, xs, T, n_in, ap);
    const SprintIsa eff = resolve_sprint_isa(isa);
    rows_kernel_fn  fn  = gemm_mxfp4_rows_scalar;
#if Q4_HS_CAN_AVX512
    if (eff == SprintIsa::Avx512) {
        fn = gemm_mxfp4_rows_avx512;
    }
#endif
#if Q4_HS_CAN_AVX2
    if (eff == SprintIsa::Avx2) {
        fn = gemm_mxfp4_rows_avx2;
    }
#endif
    run_rows_batched(fn, w, rb, n_out, ap, y, ys, pool);
}

void hybrid_gemm_q4_k(const void * w, size_t rb, int64_t n_in, int64_t n_out, const float * x, int64_t xs, int64_t T,
                      float * y, int64_t ys, thread_pool * pool, SprintIsa isa) {
    if (T <= 0 || n_out <= 0 || n_in <= 0) {
        return;
    }
    validate_hybrid_gemm_args("hybrid_gemm_q4_k", w, rb, n_in, n_out, 256, 144u, x, xs, T, y, ys);
    ActPack              fresh_ap;
    thread_local ActPack tls_ap;
    ActPack &            ap = cpu_repeatable_mode_enabled() ? fresh_ap : tls_ap;
    hs_quantize_q8_256(x, xs, T, n_in, ap);
    const SprintIsa eff = resolve_sprint_isa(isa);
    rows_kernel_fn  fn  = gemm_q4_k_rows_scalar;
#if Q4_HS_CAN_AVX512
    if (eff == SprintIsa::Avx512) {
        fn = gemm_q4_k_rows_avx512;
    }
#endif
#if Q4_HS_CAN_AVX2
    if (eff == SprintIsa::Avx2) {
        fn = gemm_q4_k_rows_avx2;
    }
#endif
    run_rows_batched(fn, w, rb, n_out, ap, y, ys, pool);
}

void hybrid_gemm_q6_k(const void * w, size_t rb, int64_t n_in, int64_t n_out, const float * x, int64_t xs, int64_t T,
                      float * y, int64_t ys, thread_pool * pool, SprintIsa isa) {
    if (T <= 0 || n_out <= 0 || n_in <= 0) {
        return;
    }
    validate_hybrid_gemm_args("hybrid_gemm_q6_k", w, rb, n_in, n_out, 256, 210u, x, xs, T, y, ys);
    ActPack              fresh_ap;
    thread_local ActPack tls_ap;
    ActPack &            ap = cpu_repeatable_mode_enabled() ? fresh_ap : tls_ap;
    hs_quantize_q8_256(x, xs, T, n_in, ap);
    const SprintIsa eff = resolve_sprint_isa(isa);
    rows_kernel_fn  fn  = gemm_q6_k_rows_scalar;
#if Q4_HS_CAN_AVX512
    if (eff == SprintIsa::Avx512) {
        fn = gemm_q6_k_rows_avx512;
    }
#endif
#if Q4_HS_CAN_AVX2
    if (eff == SprintIsa::Avx2) {
        fn = gemm_q6_k_rows_avx2;
    }
#endif
    run_rows_batched(fn, w, rb, n_out, ap, y, ys, pool);
}

namespace {

void hybrid_gemm_iq256_impl(const char * label, size_t blk_bytes, rows_kernel_fn fn_scalar, rows_kernel_fn fn_avx2,
                            rows_kernel_fn fn_avx512, const void * w, size_t rb, int64_t n_in, int64_t n_out,
                            const float * x, int64_t xs, int64_t T, float * y, int64_t ys, thread_pool * pool,
                            SprintIsa isa) {
    if (T <= 0 || n_out <= 0 || n_in <= 0) {
        return;
    }
    validate_hybrid_gemm_args(label, w, rb, n_in, n_out, 256, blk_bytes, x, xs, T, y, ys);
    ActPack              fresh_ap;
    thread_local ActPack tls_ap;
    ActPack &            ap = cpu_repeatable_mode_enabled() ? fresh_ap : tls_ap;
    hs_quantize_q8_256(x, xs, T, n_in, ap);
    const SprintIsa eff = resolve_sprint_isa(isa);
    rows_kernel_fn  fn  = fn_scalar;
#if Q4_HS_CAN_AVX512
    if (eff == SprintIsa::Avx512 && fn_avx512 != nullptr) {
        fn = fn_avx512;
    }
#else
    (void) fn_avx512;
#endif
#if Q4_HS_CAN_AVX2
    if (eff == SprintIsa::Avx2 && fn_avx2 != nullptr) {
        fn = fn_avx2;
    }
#else
    (void) fn_avx2;
#endif
    run_rows_batched(fn, w, rb, n_out, ap, y, ys, pool);
}

}  // namespace

void hybrid_gemm_iq2_xxs(const void * w, size_t rb, int64_t n_in, int64_t n_out, const float * x, int64_t xs, int64_t T,
                         float * y, int64_t ys, thread_pool * pool, SprintIsa isa, bool fast_vec_acc) {
    hybrid_gemm_iq256_impl("hybrid_gemm_iq2_xxs", 66u, gemm_iq2_xxs_rows_scalar,
#if Q4_HS_CAN_AVX2
                           gemm_iq2_xxs_rows_avx2,
#else
                           nullptr,
#endif
#if Q4_HS_CAN_AVX512
                           fast_vec_acc ? gemm_iq2_xxs_rows_avx512_fast : gemm_iq2_xxs_rows_avx512,
#else
                           nullptr,
#endif
                           w, rb, n_in, n_out, x, xs, T, y, ys, pool, isa);
#if !Q4_HS_CAN_AVX512
    (void) fast_vec_acc;
#endif
}

void hybrid_gemm_iq2_xs(const void * w, size_t rb, int64_t n_in, int64_t n_out, const float * x, int64_t xs, int64_t T,
                        float * y, int64_t ys, thread_pool * pool, SprintIsa isa) {
    hybrid_gemm_iq256_impl("hybrid_gemm_iq2_xs", 74u, gemm_iq2_xs_rows_scalar,
#if Q4_HS_CAN_AVX2
                           gemm_iq2_xs_rows_avx2,
#else
                           nullptr,
#endif
#if Q4_HS_CAN_AVX512
                           gemm_iq2_xs_rows_avx512,
#else
                           nullptr,
#endif
                           w, rb, n_in, n_out, x, xs, T, y, ys, pool, isa);
}

void hybrid_gemm_iq2_s(const void * w, size_t rb, int64_t n_in, int64_t n_out, const float * x, int64_t xs, int64_t T,
                       float * y, int64_t ys, thread_pool * pool, SprintIsa isa, bool fast_vec_acc) {
    hybrid_gemm_iq256_impl("hybrid_gemm_iq2_s", 82u, gemm_iq2_s_rows_scalar,
#if Q4_HS_CAN_AVX2
                           gemm_iq2_s_rows_avx2,
#else
                           nullptr,
#endif
#if Q4_HS_CAN_AVX512
                           fast_vec_acc ? gemm_iq2_s_rows_avx512_fast : gemm_iq2_s_rows_avx512,
#else
                           nullptr,
#endif
                           w, rb, n_in, n_out, x, xs, T, y, ys, pool, isa);
#if !Q4_HS_CAN_AVX512
    (void) fast_vec_acc;
#endif
}

void hybrid_gemm_iq3_xxs(const void * w, size_t rb, int64_t n_in, int64_t n_out, const float * x, int64_t xs, int64_t T,
                         float * y, int64_t ys, thread_pool * pool, SprintIsa isa, bool fast_vec_acc) {
    hybrid_gemm_iq256_impl("hybrid_gemm_iq3_xxs", 98u, gemm_iq3_xxs_rows_scalar,
#if Q4_HS_CAN_AVX2
                           gemm_iq3_xxs_rows_avx2,
#else
                           nullptr,
#endif
#if Q4_HS_CAN_AVX512
                           fast_vec_acc ? gemm_iq3_xxs_rows_avx512_fast : gemm_iq3_xxs_rows_avx512,
#else
                           nullptr,
#endif
                           w, rb, n_in, n_out, x, xs, T, y, ys, pool, isa);
#if !Q4_HS_CAN_AVX512
    (void) fast_vec_acc;
#endif
}

void hybrid_gemm_iq3_s(const void * w, size_t rb, int64_t n_in, int64_t n_out, const float * x, int64_t xs, int64_t T,
                       float * y, int64_t ys, thread_pool * pool, SprintIsa isa) {
    hybrid_gemm_iq256_impl("hybrid_gemm_iq3_s", 110u, gemm_iq3_s_rows_scalar,
#if Q4_HS_CAN_AVX2
                           gemm_iq3_s_rows_avx2,
#else
                           nullptr,
#endif
#if Q4_HS_CAN_AVX512
                           gemm_iq3_s_rows_avx512,
#else
                           nullptr,
#endif
                           w, rb, n_in, n_out, x, xs, T, y, ys, pool, isa);
}

void hybrid_gemm_iq1_s(const void * w, size_t rb, int64_t n_in, int64_t n_out, const float * x, int64_t xs, int64_t T,
                       float * y, int64_t ys, thread_pool * pool, SprintIsa isa) {
    hybrid_gemm_iq256_impl("hybrid_gemm_iq1_s", 50u, gemm_iq1_s_rows_scalar,
#if Q4_HS_CAN_AVX2
                           gemm_iq1_s_rows_avx2,
#else
                           nullptr,
#endif
#if Q4_HS_CAN_AVX512
                           gemm_iq1_s_rows_avx512,
#else
                           nullptr,
#endif
                           w, rb, n_in, n_out, x, xs, T, y, ys, pool, isa);
}

void hybrid_gemm_iq1_m(const void * w, size_t rb, int64_t n_in, int64_t n_out, const float * x, int64_t xs, int64_t T,
                       float * y, int64_t ys, thread_pool * pool, SprintIsa isa) {
    hybrid_gemm_iq256_impl("hybrid_gemm_iq1_m", 56u, gemm_iq1_m_rows_scalar,
#if Q4_HS_CAN_AVX2
                           gemm_iq1_m_rows_avx2,
#else
                           nullptr,
#endif
#if Q4_HS_CAN_AVX512
                           gemm_iq1_m_rows_avx512,
#else
                           nullptr,
#endif
                           w, rb, n_in, n_out, x, xs, T, y, ys, pool, isa);
}

void hybrid_gemm_iq4_xs(const void * w, size_t rb, int64_t n_in, int64_t n_out, const float * x, int64_t xs, int64_t T,
                        float * y, int64_t ys, thread_pool * pool, SprintIsa isa) {
    hybrid_gemm_iq256_impl("hybrid_gemm_iq4_xs", 136u, gemm_iq4_xs_rows_scalar,
#if Q4_HS_CAN_AVX2
                           gemm_iq4_xs_rows_avx2,
#else
                           nullptr,
#endif
#if Q4_HS_CAN_AVX512
                           gemm_iq4_xs_rows_avx512,
#else
                           nullptr,
#endif
                           w, rb, n_in, n_out, x, xs, T, y, ys, pool, isa);
}

void hybrid_gemm_fitq(const fitq_matrix_desc & m, const float * x, int64_t xs, int64_t T, float * y, int64_t ys,
                      thread_pool * pool, SprintIsa isa) {
    if (T <= 0 || m.n_out <= 0 || m.n_in <= 0) {
        return;
    }
    if (m.streams == nullptr || m.s_row == nullptr || x == nullptr || y == nullptr) {
        throw std::invalid_argument("hybrid_gemm_fitq: null buffer");
    }
    if ((m.n_in % 16) != 0) {
        throw std::invalid_argument("hybrid_gemm_fitq: n_in must be a multiple of 16");
    }
    if (xs < m.n_in || ys < m.n_out) {
        throw std::invalid_argument("hybrid_gemm_fitq: stride smaller than matrix dimension");
    }
    const int64_t          K        = m.n_in;
    const int64_t          tiles_k  = K / 16;
    const bool             is_plain = (m.code == FITQ_PLAIN8);
    const fitq_code_info * ci       = is_plain ? nullptr : fitq_code_spec(m.code);
    if (!is_plain && ci == nullptr) {
        throw std::invalid_argument("hybrid_gemm_fitq: invalid FITQ code");
    }
    const int32_t blk_rows = m.rows_map != nullptr ? m.row_block : std::max<int32_t>(m.rot_out, 16);
    if (blk_rows <= 0 || (blk_rows % 16) != 0) {
        throw std::invalid_argument("hybrid_gemm_fitq: invalid block row size");
    }
    const uint64_t Tu = static_cast<uint64_t>(T);
    hs_check_span_bytes(Tu, static_cast<uint64_t>(K), sizeof(int8_t), "hybrid_gemm_fitq");
    hs_check_span_bytes(Tu, static_cast<uint64_t>(xs), sizeof(float), "hybrid_gemm_fitq");
    hs_check_span_bytes(Tu, static_cast<uint64_t>(ys), sizeof(float), "hybrid_gemm_fitq");
    hs_check_span_bytes(Tu, 16u, sizeof(int32_t), "hybrid_gemm_fitq");
    hs_check_span_bytes(Tu, static_cast<uint64_t>(blk_rows), sizeof(float), "hybrid_gemm_fitq");
    const uint64_t strip_bytes =
        is_plain ? hs_checked_mul_u64(static_cast<uint64_t>(K), 16ULL, "hybrid_gemm_fitq")
                 : hs_checked_mul_u64(hs_checked_mul_u64(static_cast<uint64_t>(tiles_k), static_cast<uint64_t>(ci->W),
                                                         "hybrid_gemm_fitq"),
                                      4ULL, "hybrid_gemm_fitq");

    thread_local std::vector<int8_t>  a_q;
    thread_local std::vector<float>   amax_v;
    thread_local std::vector<int32_t> xsum_v;
    hs_quant_fitq_a8(x, xs, T, K, m.rot_in, m.in_signs, m.in_perm, a_q, amax_v, xsum_v);
    const int8_t *  a_q_ptr  = a_q.data();
    const float *   amax_ptr = amax_v.data();
    const int32_t * xsum_ptr = xsum_v.data();

    const SprintIsa eff      = resolve_sprint_isa(isa);
    fitq_strip_fn   strip_fn = fitq_strip_scalar;
#if Q4_HS_CAN_AVX512
    if (eff == SprintIsa::Avx512) {
        strip_fn = fitq_strip_avx512_dispatch;
    }
#endif
#if Q4_HS_CAN_AVX2
    if (eff == SprintIsa::Avx2) {
        strip_fn = fitq_strip_avx2_dispatch;
    }
#endif

    const int64_t n_blocks = static_cast<int64_t>((static_cast<uint64_t>(m.n_out) + static_cast<uint64_t>(blk_rows) - 1u) /
                                                  static_cast<uint64_t>(blk_rows));
    const int64_t c256     = static_cast<int64_t>(m.centre256);
    const float   unit     = is_plain ? 1.0f : m.unit;

    auto body = [&](int64_t b0, int64_t b1) {
        thread_local std::vector<int32_t> acc;
        thread_local std::vector<float>   yblk;
        acc.resize(static_cast<size_t>(T) * 16u);
        yblk.resize(static_cast<size_t>(T) * static_cast<size_t>(blk_rows));
        for (int64_t lb = b0; lb < b1; ++lb) {
            const int64_t sb       = m.rows_map != nullptr ? static_cast<int64_t>(m.rows_map[lb]) : lb;
            const int64_t raw_r0   = sb * blk_rows;
            const int64_t log_r0   = lb * blk_rows;
            const int64_t out_rows = std::min<int64_t>(blk_rows, m.n_out - log_r0);
            for (int64_t r_off = 0; r_off < blk_rows; r_off += 16) {
                const int64_t   raw_row   = raw_r0 + r_off;
                const uint8_t * strip_ptr = m.streams + static_cast<uint64_t>(raw_row / 16) * strip_bytes;
                if (r_off + 16 < blk_rows) {
                    prefetch_t2(strip_ptr + strip_bytes);
                }
                strip_fn(m.code, strip_ptr, K, a_q_ptr, xsum_ptr, T, acc.data());
                for (int64_t t = 0; t < T; ++t) {
                    const float   sx   = amax_ptr[static_cast<size_t>(t)] * (1.0f / 127.0f);
                    const int64_t xs_i = static_cast<int64_t>(xsum_ptr[static_cast<size_t>(t)]);
                    float *       yt   = yblk.data() + t * blk_rows + r_off;
                    for (int64_t rr = 0; rr < 16; ++rr) {
                        const int64_t num = 256LL * static_cast<int64_t>(acc[static_cast<size_t>(t * 16 + rr)]) - c256 * xs_i;
                        const float   sr  = k_fp16(m.s_row[raw_row + rr]);
                        yt[rr]            = (((static_cast<float>(num) * (1.0f / 256.0f)) * sx) * (unit * sr));
                    }
                }
            }
            for (int64_t t = 0; t < T; ++t) {
                float * yt = yblk.data() + t * blk_rows;
                if (m.rot_out > 1 || m.out_signs != nullptr) {
                    fitq_rotate_out_inv_f32(yt, blk_rows, m.rot_out, m.out_signs, raw_r0);
                }
                std::memcpy(y + t * ys + log_r0, yt, static_cast<size_t>(out_rows) * sizeof(float));
            }
        }
    };
    if (pool != nullptr && pool->size() > 1 && n_blocks > 1) {
        pool->parallel_for(n_blocks, body, 1);
    } else {
        body(0, n_blocks);
    }
}

void hybrid_gemm(const wmat_view & w, const float * x, int64_t xs, int64_t T, float * y, int64_t ys, thread_pool * pool,
                 SprintIsa isa, bool fast_vec_acc) {
    if (w.type == T_FITQ && w.fq != nullptr) {
        hybrid_gemm_fitq(*w.fq, x, xs, T, y, ys, pool, isa);
        return;
    }
    switch (w.type) {
        case T_Q4_0:    hybrid_gemm_q4_0(w.data, w.rb, w.n_in, w.n_out, x, xs, T, y, ys, pool, isa); return;
        case T_Q8_0:    hybrid_gemm_q8_0(w.data, w.rb, w.n_in, w.n_out, x, xs, T, y, ys, pool, isa); return;
        case T_MXFP4:   hybrid_gemm_mxfp4(w.data, w.rb, w.n_in, w.n_out, x, xs, T, y, ys, pool, isa); return;
        case T_Q4_K:    hybrid_gemm_q4_k(w.data, w.rb, w.n_in, w.n_out, x, xs, T, y, ys, pool, isa); return;
        case T_Q6_K:    hybrid_gemm_q6_k(w.data, w.rb, w.n_in, w.n_out, x, xs, T, y, ys, pool, isa); return;
        case T_IQ4_XS:  hybrid_gemm_iq4_xs(w.data, w.rb, w.n_in, w.n_out, x, xs, T, y, ys, pool, isa); return;
        case T_IQ2_XXS: hybrid_gemm_iq2_xxs(w.data, w.rb, w.n_in, w.n_out, x, xs, T, y, ys, pool, isa, fast_vec_acc); return;
        case T_IQ2_XS:  hybrid_gemm_iq2_xs(w.data, w.rb, w.n_in, w.n_out, x, xs, T, y, ys, pool, isa); return;
        case T_IQ2_S:   hybrid_gemm_iq2_s(w.data, w.rb, w.n_in, w.n_out, x, xs, T, y, ys, pool, isa, fast_vec_acc); return;
        case T_IQ3_XXS: hybrid_gemm_iq3_xxs(w.data, w.rb, w.n_in, w.n_out, x, xs, T, y, ys, pool, isa, fast_vec_acc); return;
        case T_IQ3_S:   hybrid_gemm_iq3_s(w.data, w.rb, w.n_in, w.n_out, x, xs, T, y, ys, pool, isa); return;
        case T_IQ1_S:   hybrid_gemm_iq1_s(w.data, w.rb, w.n_in, w.n_out, x, xs, T, y, ys, pool, isa); return;
        case T_IQ1_M:   hybrid_gemm_iq1_m(w.data, w.rb, w.n_in, w.n_out, x, xs, T, y, ys, pool, isa); return;
        default:        throw std::invalid_argument("hybrid_gemm: unsupported weight type");
    }
}

int hybrid_act_block_elems(uint32_t type) noexcept {
    switch (type) {
        case T_Q4_0:
        case T_Q8_0:
        case T_MXFP4:
            return 32;
        case T_Q4_K:
        case T_Q6_K:
        case T_IQ4_XS:
        case T_IQ2_XXS:
        case T_IQ2_XS:
        case T_IQ2_S:
        case T_IQ3_XXS:
        case T_IQ3_S:
        case T_IQ1_S:
        case T_IQ1_M:
            return 256;
        default:
            return 0;
    }
}

void hybrid_pack_activations(int32_t block, const float * x, int64_t xs, int64_t T, int64_t n_in, HybridActPack & ap) {
    if (block != 32 && block != 256) {
        throw std::invalid_argument("hybrid_pack_activations: block must be 32 or 256");
    }
    if (x == nullptr) {
        throw std::invalid_argument("hybrid_pack_activations: null input buffer");
    }
    if (T <= 0 || n_in <= 0) {
        throw std::invalid_argument("hybrid_pack_activations: non-positive dimensions");
    }
    if ((n_in % block) != 0) {
        throw std::invalid_argument("hybrid_pack_activations: n_in must be a multiple of block");
    }
    if (xs < n_in) {
        throw std::invalid_argument("hybrid_pack_activations: stride smaller than n_in");
    }
    const uint64_t Tu    = static_cast<uint64_t>(T);
    const uint64_t nb    = static_cast<uint64_t>(n_in / block);
    const uint64_t s_per = (block == 256) ? hs_checked_mul_u64(nb, 16u, "hybrid_pack_activations") : nb;
    hs_check_span_bytes(Tu, static_cast<uint64_t>(n_in), sizeof(int8_t), "hybrid_pack_activations");
    hs_check_span_bytes(Tu, nb, sizeof(float), "hybrid_pack_activations");
    hs_check_span_bytes(Tu, s_per, sizeof(int16_t), "hybrid_pack_activations");
    hs_check_span_bytes(Tu, static_cast<uint64_t>(xs), sizeof(float), "hybrid_pack_activations");
    if (block == 32) {
        hs_quantize_q8_32(x, xs, T, n_in, ap);
    } else {
        hs_quantize_q8_256(x, xs, T, n_in, ap);
    }
}

void hybrid_gemm_prepacked(const wmat_view & w, const HybridActPack & ap, float * y, int64_t ys, thread_pool * pool,
                           SprintIsa isa, bool fast_vec_acc) {
    const int blk_elems = hybrid_act_block_elems(w.type);
    if (blk_elems == 0) {
        throw std::invalid_argument("hybrid_gemm_prepacked: unsupported weight type");
    }
    if (ap.block != blk_elems || ap.n != w.n_in) {
        throw std::invalid_argument("hybrid_gemm_prepacked: activation pack mismatch");
    }
    if (ap.T <= 0 || w.n_out <= 0 || w.n_in <= 0) {
        return;
    }
    if (w.data == nullptr || y == nullptr) {
        throw std::invalid_argument("hybrid_gemm_prepacked: null buffer");
    }
    if ((w.n_in % blk_elems) != 0 || ys < w.n_out) {
        throw std::invalid_argument("hybrid_gemm_prepacked: invalid dimensions or output stride");
    }
    size_t         blk_bytes = 0u;
    rows_kernel_fn fn_scalar = nullptr;
    rows_kernel_fn fn_avx2   = nullptr;
    rows_kernel_fn fn_avx512 = nullptr;
    auto select_kernels = [&](size_t bb, rows_kernel_fn sc, rows_kernel_fn a2, rows_kernel_fn a5) {
        blk_bytes = bb;
        fn_scalar = sc;
        fn_avx2   = a2;
        fn_avx512 = a5;
    };
#if Q4_HS_CAN_AVX2
#define Q4_HS_A2(fn) (fn)
#else
#define Q4_HS_A2(fn) nullptr
#endif
#if Q4_HS_CAN_AVX512
#define Q4_HS_A5(fn) (fn)
#else
#define Q4_HS_A5(fn) nullptr
#endif
    switch (w.type) {
        case T_Q4_0:    select_kernels(18u,  gemm_q4_0_rows_scalar,    Q4_HS_A2(gemm_q4_0_rows_avx2),    Q4_HS_A5(gemm_q4_0_rows_avx512));    break;
        case T_Q8_0:    select_kernels(34u,  gemm_q8_0_rows_scalar,    Q4_HS_A2(gemm_q8_0_rows_avx2),    Q4_HS_A5(gemm_q8_0_rows_avx512));    break;
        case T_MXFP4:   select_kernels(17u,  gemm_mxfp4_rows_scalar,   Q4_HS_A2(gemm_mxfp4_rows_avx2),   Q4_HS_A5(gemm_mxfp4_rows_avx512));   break;
        case T_Q4_K:    select_kernels(144u, gemm_q4_k_rows_scalar,    Q4_HS_A2(gemm_q4_k_rows_avx2),    Q4_HS_A5(gemm_q4_k_rows_avx512));    break;
        case T_Q6_K:    select_kernels(210u, gemm_q6_k_rows_scalar,    Q4_HS_A2(gemm_q6_k_rows_avx2),    Q4_HS_A5(gemm_q6_k_rows_avx512));    break;
        case T_IQ4_XS:  select_kernels(136u, gemm_iq4_xs_rows_scalar,  Q4_HS_A2(gemm_iq4_xs_rows_avx2),  Q4_HS_A5(gemm_iq4_xs_rows_avx512));  break;
        case T_IQ2_XXS: select_kernels(66u,  gemm_iq2_xxs_rows_scalar, Q4_HS_A2(gemm_iq2_xxs_rows_avx2), Q4_HS_A5(fast_vec_acc ? gemm_iq2_xxs_rows_avx512_fast : gemm_iq2_xxs_rows_avx512)); break;
        case T_IQ2_XS:  select_kernels(74u,  gemm_iq2_xs_rows_scalar,  Q4_HS_A2(gemm_iq2_xs_rows_avx2),  Q4_HS_A5(gemm_iq2_xs_rows_avx512));  break;
        case T_IQ2_S:   select_kernels(82u,  gemm_iq2_s_rows_scalar,   Q4_HS_A2(gemm_iq2_s_rows_avx2),   Q4_HS_A5(fast_vec_acc ? gemm_iq2_s_rows_avx512_fast : gemm_iq2_s_rows_avx512));   break;
        case T_IQ3_XXS: select_kernels(98u,  gemm_iq3_xxs_rows_scalar, Q4_HS_A2(gemm_iq3_xxs_rows_avx2), Q4_HS_A5(fast_vec_acc ? gemm_iq3_xxs_rows_avx512_fast : gemm_iq3_xxs_rows_avx512)); break;
        case T_IQ3_S:   select_kernels(110u, gemm_iq3_s_rows_scalar,   Q4_HS_A2(gemm_iq3_s_rows_avx2),   Q4_HS_A5(gemm_iq3_s_rows_avx512));   break;
        case T_IQ1_S:   select_kernels(50u,  gemm_iq1_s_rows_scalar,   Q4_HS_A2(gemm_iq1_s_rows_avx2),   Q4_HS_A5(gemm_iq1_s_rows_avx512));   break;
        case T_IQ1_M:   select_kernels(56u,  gemm_iq1_m_rows_scalar,   Q4_HS_A2(gemm_iq1_m_rows_avx2),   Q4_HS_A5(gemm_iq1_m_rows_avx512));   break;
        default:        throw std::invalid_argument("hybrid_gemm_prepacked: unsupported weight type");
    }
#if !Q4_HS_CAN_AVX512
    (void) fast_vec_acc;
#endif
#undef Q4_HS_A2
#undef Q4_HS_A5
    const uint64_t nb     = static_cast<uint64_t>(w.n_in / blk_elems);
    const uint64_t s_per  = (blk_elems == 256) ? hs_checked_mul_u64(nb, 16u, "hybrid_gemm_prepacked") : nb;
    const uint64_t min_rb = hs_checked_mul_u64(nb, static_cast<uint64_t>(blk_bytes), "hybrid_gemm_prepacked");
    if (min_rb > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) || w.rb < static_cast<size_t>(min_rb)) {
        throw std::invalid_argument("hybrid_gemm_prepacked: row_bytes smaller than quantized row size");
    }
    const uint64_t Tu = static_cast<uint64_t>(ap.T);
    hs_check_span_bytes(static_cast<uint64_t>(w.n_out), static_cast<uint64_t>(w.rb), 1u, "hybrid_gemm_prepacked");
    hs_check_span_bytes(Tu, static_cast<uint64_t>(ys), sizeof(float), "hybrid_gemm_prepacked");
    if (ap.nb != static_cast<int64_t>(nb) || ap.s_per != static_cast<int64_t>(s_per) ||
        ap.q.size() < static_cast<size_t>(Tu * static_cast<uint64_t>(w.n_in)) ||
        ap.d.size() < static_cast<size_t>(Tu * nb) ||
        ap.s.size() < static_cast<size_t>(Tu * s_per)) {
        throw std::invalid_argument("hybrid_gemm_prepacked: malformed activation pack");
    }
    const SprintIsa eff = resolve_sprint_isa(isa);
    rows_kernel_fn  fn  = fn_scalar;
    if (eff == SprintIsa::Avx512 && fn_avx512 != nullptr) {
        fn = fn_avx512;
    } else if (eff == SprintIsa::Avx2 && fn_avx2 != nullptr) {
        fn = fn_avx2;
    }
    run_rows_batched(fn, w.data, w.rb, w.n_out, ap, y, ys, pool);
}

// ===============================================================================================================
// Part 3: CpuRamExpertLane GB/s ceiling benchmark runner & JSON emitter

HybridBenchReport run_hybrid_lane_bench(const HybridBenchConfig & cfg) {
    if (cfg.n_in <= 0 || (cfg.n_in % 256) != 0) {
        throw std::invalid_argument("run_hybrid_lane_bench: n_in must be a positive multiple of 256");
    }
    if (cfg.n_out <= 0 || (cfg.n_out % 16) != 0) {
        throw std::invalid_argument("run_hybrid_lane_bench: n_out must be a positive multiple of 16");
    }
    if (cfg.batch_t <= 0) {
        throw std::invalid_argument("run_hybrid_lane_bench: batch_t must be positive");
    }

    const SprintIsa eff_isa   = resolve_sprint_isa(cfg.isa);
    const int       n_threads = resolve_bench_threads(cfg.n_threads);
    const int       warmups   = std::max(1, cfg.warmup_iters);
    const int       iters     = std::max(1, cfg.bench_iters);
    const size_t    copy_sz   = std::max<size_t>(cfg.memcpy_bytes, 1024u * 1024u);

    std::unique_ptr<thread_pool> pool = n_threads > 1 ? std::make_unique<thread_pool>(n_threads) : nullptr;

    HybridBenchReport rep{};
    rep.isa          = sprint_isa_name(eff_isa);
    rep.cpu_lane     = lane_name(default_lane());
    rep.n_threads    = n_threads;
    rep.n_in         = cfg.n_in;
    rep.n_out        = cfg.n_out;
    rep.batch_t      = cfg.batch_t;
    rep.memcpy_bytes = copy_sz;

    // 1. Measure host DRAM memcpy ceiling (multi-threaded chunked memcpy over copy_sz bytes,
    // with parallel first-touch allocation so multi-socket NUMA pages distribute evenly).
    {
        std::unique_ptr<uint8_t[]> src(new uint8_t[copy_sz]);
        std::unique_ptr<uint8_t[]> dst(new uint8_t[copy_sz]);
        const int64_t              n_chunks = std::max<int64_t>(1, static_cast<int64_t>(n_threads) * 4);
        const size_t               chunk    = (copy_sz + static_cast<size_t>(n_chunks) - 1u) / static_cast<size_t>(n_chunks);

        auto touch_init = [&](int64_t c0, int64_t c1) {
            for (int64_t c = c0; c < c1; ++c) {
                const size_t off = static_cast<size_t>(c) * chunk;
                if (off >= copy_sz) break;
                const size_t len = std::min(chunk, copy_sz - off);
                std::memset(src.get() + off, 0x5A, len);
                std::memset(dst.get() + off, 0xA5, len);
            }
        };
        if (pool != nullptr) {
            pool->parallel_for(n_chunks, touch_init, 1);
        } else {
            touch_init(0, n_chunks);
        }

        auto do_copy = [&]() {
            auto fn = [&](int64_t c0, int64_t c1) {
                for (int64_t c = c0; c < c1; ++c) {
                    const size_t off = static_cast<size_t>(c) * chunk;
                    if (off >= copy_sz) {
                        break;
                    }
                    const size_t len = std::min(chunk, copy_sz - off);
                    std::memcpy(dst.get() + off, src.get() + off, len);
                }
            };
            if (pool != nullptr) {
                pool->parallel_for(n_chunks, fn, 1);
            } else {
                fn(0, n_chunks);
            }
        };

        for (int w = 0; w < warmups; ++w) {
            do_copy();
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            do_copy();
        }
        const auto   t1       = std::chrono::steady_clock::now();
        const double sec      = std::chrono::duration<double>(t1 - t0).count();
        const double total_b  = static_cast<double>(copy_sz) * static_cast<double>(iters);
        rep.dram_copy_payload_gbs = (sec > 0.0) ? (total_b / sec / 1e9) : 0.0;
        rep.dram_memcpy_gbs       = (sec > 0.0) ? ((2.0 * total_b) / sec / 1e9) : 0.0;
        // Touch dst to prevent optimizing away the copy.
        volatile uint8_t sink = dst[copy_sz - 1u];
        (void) sink;
    }

    // 2. Prepare input activations [T, n_in] and output buffer [T, n_out].
    BenchRng           rng(20261226ULL);
    std::vector<float> X(static_cast<size_t>(cfg.batch_t * cfg.n_in));
    for (float & v : X) {
        v = rng.normal() * 0.5f;
    }
    std::vector<float> Y(static_cast<size_t>(cfg.batch_t * cfg.n_out), 0.0f);

    auto bench_quant = [&](const char * name, uint32_t type) {
        const size_t rb        = static_cast<size_t>(q4::row_bytes(type, cfg.n_in));
        const size_t slot_sz   = rb * static_cast<size_t>(cfg.n_out);
        const size_t n_slots   = std::max<size_t>(1u, (cfg.min_weight_bytes + slot_sz - 1u) / slot_sz);
        const size_t cap_slots = std::min<size_t>(n_slots, 16u);
        // Parallel first-touch raw allocation so multi-socket DRAM bandwidth is measured fairly.
        const size_t               total_sz  = slot_sz * cap_slots;
        const type_info *          ti        = get_type_info(type);
        const uint16_t             d         = fp32_to_fp16(0.005f);
        const uint64_t             base_seed = rng.next();
        std::unique_ptr<uint8_t[]> buf(new uint8_t[total_sz]);
        const int64_t              total_rows = static_cast<int64_t>(cap_slots) * cfg.n_out;
        auto                       fill_rows  = [&](int64_t r0, int64_t r1) {
            const size_t bpb = static_cast<size_t>(ti->bytes);
            const size_t npr = rb / bpb;
            for (int64_t r = r0; r < r1; ++r) {
                BenchRng  lrng(base_seed ^ (static_cast<uint64_t>(r) * 0x9E3779B97F4A7C15ULL + 1ULL));
                uint8_t * row = buf.get() + static_cast<size_t>(r) * rb;
                for (size_t i = 0; i < rb; i += 8) {
                    const uint64_t v = lrng.next();
                    std::memcpy(row + i, &v, std::min<size_t>(8, rb - i));
                }
                for (size_t b = 0; b < npr; ++b) {
                    uint8_t * p = row + b * bpb;
                    if (type == T_Q6_K) {
                        put_le16(p + 208, d);
                    } else if (type == T_Q4_K) {
                        put_le16(p, d);
                        put_le16(p + 2, d);
                    } else if (type == T_Q8_0) {
                        put_le16(p, d);
                    } else if (type == T_MXFP4) {
                        p[0] = 123u;
                    }
                }
            }
        };
        if (pool != nullptr && pool->size() > 1 && total_rows >= 16) {
            pool->parallel_for(total_rows, fill_rows, 8);
        } else {
            fill_rows(0, total_rows);
        }

        auto run_slot = [&](size_t slot) {
            wmat_view w{};
            w.data  = buf.get() + slot * slot_sz;
            w.type  = type;
            w.n_in  = cfg.n_in;
            w.n_out = cfg.n_out;
            w.rb    = rb;
            hybrid_gemm(w, X.data(), cfg.n_in, cfg.batch_t, Y.data(), cfg.n_out, pool.get(), eff_isa);
        };

        for (int w = 0; w < warmups; ++w) {
            run_slot(static_cast<size_t>(w) % cap_slots);
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            run_slot(static_cast<size_t>(it) % cap_slots);
        }
        const auto   t1  = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();

        double csum = 0.0;
        for (float v : Y) {
            csum += static_cast<double>(v);
        }

        HybridFormatBenchResult fr{};
        fr.format        = name;
        fr.weight_bytes  = slot_sz;
        fr.elapsed_ms    = (sec * 1000.0) / static_cast<double>(iters);
        fr.effective_gbs = (sec > 0.0) ? ((static_cast<double>(slot_sz) * static_cast<double>(iters)) / sec / 1e9) : 0.0;
        fr.pct_of_memcpy_ceiling = (rep.dram_memcpy_gbs > 0.0) ? (100.0 * fr.effective_gbs / rep.dram_memcpy_gbs) : 0.0;
        fr.checksum      = csum;
        rep.formats.push_back(std::move(fr));
    };

    bench_quant("Q4_K", T_Q4_K);
    bench_quant("Q6_K", T_Q6_K);
    bench_quant("MXFP4", T_MXFP4);
    bench_quant("Q8_0", T_Q8_0);

    // 3. FITQ (FITQ_T4 packed trellis, 4 bits/weight, 16-row strips).
    {
        const fitq_code_info * ci         = fitq_code_spec(FITQ_T4);
        const int64_t          n_strips   = cfg.n_out / 16;
        const int64_t          tiles_k    = cfg.n_in / 16;
        const size_t           slot_sz    = static_cast<size_t>(n_strips) * static_cast<size_t>(tiles_k) *
                                            static_cast<size_t>(ci->W) * 4u;
        const size_t           n_slots    = std::max<size_t>(1u, (cfg.min_weight_bytes + slot_sz - 1u) / slot_sz);
        const size_t           cap_slots  = std::min<size_t>(n_slots, 16u);
        const size_t               total_str = slot_sz * cap_slots;
        const uint64_t             fitq_seed = rng.next();
        std::unique_ptr<uint8_t[]> streams(new uint8_t[total_str]);
        const size_t               strip_sz  = static_cast<size_t>(tiles_k) * static_cast<size_t>(ci->W) * 4u;
        const int64_t              tot_str   = static_cast<int64_t>(cap_slots) * n_strips;
        auto                       fill_str  = [&](int64_t s0, int64_t s1) {
            for (int64_t s = s0; s < s1; ++s) {
                BenchRng  lrng(fitq_seed ^ (static_cast<uint64_t>(s) * 0x9E3779B97F4A7C15ULL + 3ULL));
                uint8_t * dst_p = streams.get() + static_cast<size_t>(s) * strip_sz;
                for (size_t i = 0; i < strip_sz; i += 8) {
                    const uint64_t v = lrng.next();
                    std::memcpy(dst_p + i, &v, std::min<size_t>(8, strip_sz - i));
                }
            }
        };
        if (pool != nullptr && pool->size() > 1 && tot_str >= 8) {
            pool->parallel_for(tot_str, fill_str, 4);
        } else {
            fill_str(0, tot_str);
        }
        std::vector<uint16_t> s_row(static_cast<size_t>(cfg.n_out), fp32_to_fp16(0.01f));

        auto run_slot = [&](size_t slot) {
            fitq_matrix_desc md{};
            md.code          = FITQ_T4;
            md.rot_in        = 1;
            md.rot_out       = 1;
            md.n_in          = cfg.n_in;
            md.n_out         = cfg.n_out;
            md.raw_n_out     = cfg.n_out;
            md.unit          = 0.05f;
            md.centre256     = ci->centre256;
            md.streams       = streams.get() + slot * slot_sz;
            md.streams_bytes = slot_sz;
            md.s_row         = s_row.data();
            hybrid_gemm_fitq(md, X.data(), cfg.n_in, cfg.batch_t, Y.data(), cfg.n_out, pool.get(), eff_isa);
        };

        for (int w = 0; w < warmups; ++w) {
            run_slot(static_cast<size_t>(w) % cap_slots);
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            run_slot(static_cast<size_t>(it) % cap_slots);
        }
        const auto   t1  = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();

        double csum = 0.0;
        for (float v : Y) {
            csum += static_cast<double>(v);
        }

        HybridFormatBenchResult fr{};
        fr.format        = "FITQ";
        fr.weight_bytes  = slot_sz;
        fr.elapsed_ms    = (sec * 1000.0) / static_cast<double>(iters);
        fr.effective_gbs = (sec > 0.0) ? ((static_cast<double>(slot_sz) * static_cast<double>(iters)) / sec / 1e9) : 0.0;
        fr.pct_of_memcpy_ceiling = (rep.dram_memcpy_gbs > 0.0) ? (100.0 * fr.effective_gbs / rep.dram_memcpy_gbs) : 0.0;
        fr.checksum      = csum;
        rep.formats.push_back(std::move(fr));
    }

    return rep;
}

std::string format_hybrid_lane_bench_json(const HybridBenchReport & rep) {
    char               nbuf[64];
    std::ostringstream oss;
    oss << "{\n";
    oss << "  \"isa\": " << json_escape(rep.isa) << ",\n";
    oss << "  \"cpu_lane\": " << json_escape(rep.cpu_lane) << ",\n";
    oss << "  \"n_threads\": " << rep.n_threads << ",\n";
    oss << "  \"n_in\": " << rep.n_in << ",\n";
    oss << "  \"n_out\": " << rep.n_out << ",\n";
    oss << "  \"batch_t\": " << rep.batch_t << ",\n";
    oss << "  \"memcpy_bytes\": " << rep.memcpy_bytes << ",\n";
    std::snprintf(nbuf, sizeof(nbuf), "%.3f", sanitize_json_num(rep.dram_memcpy_gbs));
    oss << "  \"dram_memcpy_gbs\": " << nbuf << ",\n";
    std::snprintf(nbuf, sizeof(nbuf), "%.3f", sanitize_json_num(rep.dram_copy_payload_gbs));
    oss << "  \"dram_copy_payload_gbs\": " << nbuf << ",\n";
    oss << "  \"formats\": [\n";
    for (size_t i = 0; i < rep.formats.size(); ++i) {
        const auto & fr = rep.formats[i];
        oss << "    {\n";
        oss << "      \"format\": " << json_escape(fr.format) << ",\n";
        oss << "      \"weight_bytes\": " << fr.weight_bytes << ",\n";
        std::snprintf(nbuf, sizeof(nbuf), "%.4f", sanitize_json_num(fr.elapsed_ms));
        oss << "      \"elapsed_ms\": " << nbuf << ",\n";
        std::snprintf(nbuf, sizeof(nbuf), "%.3f", sanitize_json_num(fr.effective_gbs));
        oss << "      \"effective_gbs\": " << nbuf << ",\n";
        std::snprintf(nbuf, sizeof(nbuf), "%.2f", sanitize_json_num(fr.pct_of_memcpy_ceiling));
        oss << "      \"pct_of_memcpy_ceiling\": " << nbuf << ",\n";
        std::snprintf(nbuf, sizeof(nbuf), "%.6f", sanitize_json_num(fr.checksum));
        oss << "      \"checksum\": " << nbuf << "\n";
        oss << "    }" << (i + 1 < rep.formats.size() ? "," : "") << "\n";
    }
    oss << "  ]\n";
    oss << "}\n";
    return oss.str();
}

std::string run_hybrid_lane_bench_json(const HybridBenchConfig & cfg) {
    return format_hybrid_lane_bench_json(run_hybrid_lane_bench(cfg));
}

}  // namespace cpu
}  // namespace q4
