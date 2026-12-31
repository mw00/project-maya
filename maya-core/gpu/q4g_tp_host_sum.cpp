// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4g_tp_host_sum.cpp - Host CPU BF16 and Q8s512 TP AllReduce reduction helpers.
//
// Kept in a plain C++ translation unit rather than q4g_tp_allreduce.cu because
// CUDA 12.4 nvcc with GCC 13 cannot parse <immintrin.h> (amxtileintrin.h builtins).

#include "q4g_tp_allreduce.h"
#include "../q4_quant.h"

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#    include <immintrin.h>
#endif

namespace maya::tp {

constexpr int      kTpMaxRanks        = 8;
constexpr uint32_t kTpQ8s512Bytes     = 544u;
// B10: Exact shared finite/underflow/rounding constants matching q4k_tp_allreduce.h.
constexpr float    kTpQ8s512MinAmax   = 0x1p-119f;       // ~1.5046e-36f: d >= FLT_MIN and 127/amax < FLT_MAX
constexpr float    kTpQ8s512MaxAbs    = 3.38953139e38f;  // max finite BF16 (0x7f7f)

// B10: Sanitize a float to finite [-kTpQ8s512MaxAbs, kTpQ8s512MaxAbs] (NaN -> 0, +/-Inf -> +/-max_bf16).
static inline float q4g_tp_q8s512_sanitize(float v) noexcept {
    if (!std::isfinite(v)) {
        if (v != v) return 0.0f;
        return (v < 0.0f) ? -kTpQ8s512MaxAbs : kTpQ8s512MaxAbs;
    }
    if (v > kTpQ8s512MaxAbs) return kTpQ8s512MaxAbs;
    if (v < -kTpQ8s512MaxAbs) return -kTpQ8s512MaxAbs;
    return v;
}

// B10: Exact IEEE round-to-nearest-even clamped to [-127, 127] BEFORE integer conversion,
// completely independent of host MXCSR/fesetround rounding mode.
static inline int q4g_tp_q8s512_rne_clamp127(float s) noexcept {
    if (!(s == s)) return 0;
    if (s >= 127.0f) return 127;
    if (s <= -127.0f) return -127;
    const float a = (s < 0.0f) ? -s : s;
    const int   i = static_cast<int>(a);
    const float f = a - static_cast<float>(i);
    int         r = i;
    if (f > 0.5f || (f == 0.5f && (i & 1) != 0)) ++r;
    return (s < 0.0f) ? -r : r;
}

static void q4g_tp_sum_bf16_scalar(const uint16_t *const *srcs, uint16_t *dst0, uint16_t *dst1, int nr, size_t lo,
                                   size_t hi) {
    for (size_t i = lo; i < hi; ++i) {
        float acc = 0.0f;
        for (int r = 0; r < nr; ++r) {
            acc = acc + q4::bf16_to_fp32(srcs[r][i]);
        }
        const uint16_t bv = q4::fp32_to_bf16(acc);
        dst0[i]           = bv;
        if (dst1 != nullptr) dst1[i] = bv;
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
__attribute__((target("avx512f,avx512bw,avx512vl")))
static void q4g_tp_sum_bf16_avx512(const uint16_t *const *srcs, uint16_t *dst0, uint16_t *dst1, int nr, size_t lo,
                                   size_t hi) {
    if (lo >= hi) return;
    size_t i = lo;
    const __m512i c7fff = _mm512_set1_epi32(0x7fff);
    const __m512i c1    = _mm512_set1_epi32(1);
    for (; hi - i >= 32u; i += 32u) {
        const __m256i h0a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(srcs[0] + i));
        const __m256i h0b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(srcs[0] + i + 16u));
        __m512 acc0       = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h0a), 16));
        __m512 acc1       = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h0b), 16));
        for (int r = 1; r < nr; ++r) {
            const uint16_t * const sr = srcs[r] + i;
            const __m256i hra = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(sr));
            const __m256i hrb = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(sr + 16u));
            acc0 = _mm512_add_ps(acc0, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(hra), 16)));
            acc1 = _mm512_add_ps(acc1, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(hrb), 16)));
        }
        const __m512i u0   = _mm512_castps_si512(acc0);
        const __m512i u1   = _mm512_castps_si512(acc1);
        const __m512i r0   = _mm512_add_epi32(u0, _mm512_add_epi32(c7fff, _mm512_and_si512(_mm512_srli_epi32(u0, 16), c1)));
        const __m512i r1   = _mm512_add_epi32(u1, _mm512_add_epi32(c7fff, _mm512_and_si512(_mm512_srli_epi32(u1, 16), c1)));
        const __m256i out0 = _mm512_cvtepi32_epi16(_mm512_srli_epi32(r0, 16));
        const __m256i out1 = _mm512_cvtepi32_epi16(_mm512_srli_epi32(r1, 16));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst0 + i), out0);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst0 + i + 16u), out1);
        if (dst1 != nullptr) {
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst1 + i), out0);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst1 + i + 16u), out1);
        }
    }
    for (; hi - i >= 16u; i += 16u) {
        const __m256i h0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(srcs[0] + i));
        __m512        acc = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h0), 16));
        for (int r = 1; r < nr; ++r) {
            const __m256i hr = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(srcs[r] + i));
            const __m512  vr = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(hr), 16));
            acc              = _mm512_add_ps(acc, vr);
        }
        const __m512i u   = _mm512_castps_si512(acc);
        const __m512i rne = _mm512_add_epi32(u, _mm512_add_epi32(c7fff, _mm512_and_si512(_mm512_srli_epi32(u, 16), c1)));
        const __m256i out = _mm512_cvtepi32_epi16(_mm512_srli_epi32(rne, 16));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst0 + i), out);
        if (dst1 != nullptr) {
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst1 + i), out);
        }
    }
    if (i < hi) q4g_tp_sum_bf16_scalar(srcs, dst0, dst1, nr, i, hi);
}
#endif

void q4g_tp_sum_bf16_chunk(const uint16_t *const *srcs, uint16_t *dst0, uint16_t *dst1, int nr, size_t lo,
                                  size_t hi) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    static const bool has_avx512 = []() {
        return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512vl");
    }();
    if (has_avx512) {
        q4g_tp_sum_bf16_avx512(srcs, dst0, dst1, nr, lo, hi);
        return;
    }
#endif
    q4g_tp_sum_bf16_scalar(srcs, dst0, dst1, nr, lo, hi);
}

static void q4g_tp_sum_q8s512_scalar(const uint8_t *const *srcs, uint8_t *dst0, uint8_t *dst1, int nr, size_t sb_lo,
                                     size_t sb_hi) {
    float acc[32];
    for (size_t sb = sb_lo; sb < sb_hi; ++sb) {
        const size_t sb_off = sb * (size_t) kTpQ8s512Bytes;
        int8_t * const   dq0 = reinterpret_cast<int8_t *>(dst0 + sb_off);
        uint16_t * const dd0 = reinterpret_cast<uint16_t *>(dst0 + sb_off + 512u);
        int8_t * const   dq1 = dst1 ? reinterpret_cast<int8_t *>(dst1 + sb_off) : nullptr;
        uint16_t * const dd1 = dst1 ? reinterpret_cast<uint16_t *>(dst1 + sb_off + 512u) : nullptr;
        for (int blk = 0; blk < 16; ++blk) {
            for (int k = 0; k < 32; ++k) acc[k] = 0.0f;
            for (int r = 0; r < nr; ++r) {
                const int8_t * const   sq = reinterpret_cast<const int8_t *>(srcs[r] + sb_off) + blk * 32;
                const uint16_t * const sd = reinterpret_cast<const uint16_t *>(srcs[r] + sb_off + 512u);
                const float            dr = q4::bf16_to_fp32(sd[blk]);
                for (int k = 0; k < 32; ++k) {
                    acc[k] += (float) sq[k] * dr;
                }
            }
            float amax = 0.0f;
            for (int k = 0; k < 32; ++k) {
                acc[k]         = q4g_tp_q8s512_sanitize(acc[k]);
                const float av = acc[k] < 0.0f ? -acc[k] : acc[k];
                if (av > amax) amax = av;
            }
            float d   = 0.0f;
            float inv = 0.0f;
            if (amax >= kTpQ8s512MinAmax) {
                d   = amax * (1.0f / 127.0f);
                inv = 127.0f / amax;
            }
            const uint16_t d16 = q4::fp32_to_bf16(d);
            dd0[blk] = d16;
            if (dd1) dd1[blk] = d16;
            for (int k = 0; k < 32; ++k) {
                const int q       = (inv > 0.0f) ? q4g_tp_q8s512_rne_clamp127(acc[k] * inv) : 0;
                dq0[blk * 32 + k] = (int8_t) q;
                if (dq1) dq1[blk * 32 + k] = (int8_t) q;
            }
        }
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
__attribute__((target("avx512f,avx512bw,avx512vl")))
static inline float q4g_tp_fast_amax16(__m512 v) {
    // Pure AVX-512F 4-step horizontal max (zero AVX-512DQ dependency).
    const __m128 a0 = _mm512_castps512_ps128(v);
    const __m128 a1 = _mm512_extractf32x4_ps(v, 1);
    const __m128 a2 = _mm512_extractf32x4_ps(v, 2);
    const __m128 a3 = _mm512_extractf32x4_ps(v, 3);
    const __m128 m4 = _mm_max_ps(_mm_max_ps(a0, a1), _mm_max_ps(a2, a3));
    const __m128 m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    const __m128 m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
    return _mm_cvtss_f32(m1);
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
static inline float q4g_tp_exact_inv127(float amax) {
    if (!std::isfinite(amax) || amax < kTpQ8s512MinAmax) return 0.0f;
    return 127.0f / amax;
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
static inline __m512 q4g_tp_avx512_sanitize(__m512 v) {
    const __m512  vzero = _mm512_setzero_ps();
    const __m512  vmax  = _mm512_set1_ps(kTpQ8s512MaxAbs);
    const __m512  vmin  = _mm512_set1_ps(-kTpQ8s512MaxAbs);
    const __mmask16 is_nan = _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q);
    v = _mm512_mask_mov_ps(v, is_nan, vzero);
    v = _mm512_min_ps(vmax, _mm512_max_ps(vmin, v));
    return v;
}

__attribute__((target("avx512f,avx512bw,avx512vl")))
static void q4g_tp_sum_q8s512_avx512(const uint8_t *const *srcs, uint8_t *dst0, uint8_t *dst1, int nr, size_t sb_lo,
                                     size_t sb_hi) {
    const __m512i absmask = _mm512_set1_epi32(0x7fffffff);
    const __m512  vfmin   = _mm512_set1_ps(-127.0f);
    const __m512  vfmax   = _mm512_set1_ps(127.0f);
    const __m512i c7fff   = _mm512_set1_epi32(0x7fff);
    const __m512i c1      = _mm512_set1_epi32(1);
    alignas(64) float sc_f[kTpMaxRanks][16];
    alignas(64) float out_d[16];
    if (nr == 8 && dst1 == nullptr) {
        const uint8_t * const b0 = srcs[0];
        const uint8_t * const b1 = srcs[1];
        const uint8_t * const b2 = srcs[2];
        const uint8_t * const b3 = srcs[3];
        const uint8_t * const b4 = srcs[4];
        const uint8_t * const b5 = srcs[5];
        const uint8_t * const b6 = srcs[6];
        const uint8_t * const b7 = srcs[7];
        for (size_t sb = sb_lo; sb < sb_hi; ++sb) {
            const size_t sb_off = sb * (size_t) kTpQ8s512Bytes;
            if (sb + 2u < sb_hi) {
                const size_t pf = (sb + 2u) * (size_t) kTpQ8s512Bytes;
                _mm_prefetch(reinterpret_cast<const char *>(b0 + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(b1 + pf), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(b0 + pf + 512u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(b1 + pf + 512u), _MM_HINT_T0);
            }
            const uint8_t * const s0 = b0 + sb_off;
            const uint8_t * const s1 = b1 + sb_off;
            const uint8_t * const s2 = b2 + sb_off;
            const uint8_t * const s3 = b3 + sb_off;
            const uint8_t * const s4 = b4 + sb_off;
            const uint8_t * const s5 = b5 + sb_off;
            const uint8_t * const s6 = b6 + sb_off;
            const uint8_t * const s7 = b7 + sb_off;
            uint8_t * const  dq0 = dst0 + sb_off;
            uint16_t * const dd0 = reinterpret_cast<uint16_t *>(dst0 + sb_off + 512u);

            #define Q4G_UNPACK_SC(R, SR) do {                                                                           \
                const __m256i h16_ = _mm256_loadu_si256(reinterpret_cast<const __m256i *>((SR) + 512u));                \
                _mm512_store_ps(sc_f[(R)], _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h16_), 16)));   \
            } while (0)
            Q4G_UNPACK_SC(0, s0); Q4G_UNPACK_SC(1, s1); Q4G_UNPACK_SC(2, s2); Q4G_UNPACK_SC(3, s3);
            Q4G_UNPACK_SC(4, s4); Q4G_UNPACK_SC(5, s5); Q4G_UNPACK_SC(6, s6); Q4G_UNPACK_SC(7, s7);
            #undef Q4G_UNPACK_SC

            #define Q4G_LOAD_R0(SR, QOFF, SC, A0, A1) do {                                                              \
                const __m512 vd_ = _mm512_set1_ps(SC);                                                                  \
                (A0) = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>((SR) + (QOFF))))), vd_); \
                (A1) = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>((SR) + (QOFF) + 16)))), vd_); \
            } while (0)
            // B10: Two-rounding mul+add matches scalar -ffp-contract=off bit-for-bit on exact ties.
            #define Q4G_ACC_R(SR, QOFF, SC, A0, A1) do {                                                                \
                const __m512 vd_ = _mm512_set1_ps(SC);                                                                  \
                (A0) = _mm512_add_ps((A0), _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>((SR) + (QOFF))))), vd_)); \
                (A1) = _mm512_add_ps((A1), _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>((SR) + (QOFF) + 16)))), vd_)); \
            } while (0)

            for (int blk = 0; blk < 16; blk += 2) {
                const int q0 = blk * 32;
                const int q1 = q0 + 32;
                __m512 a00, a01, a10, a11;
                Q4G_LOAD_R0(s0, q0, sc_f[0][blk], a00, a01);
                Q4G_LOAD_R0(s0, q1, sc_f[0][blk + 1], a10, a11);
                Q4G_ACC_R(s1, q0, sc_f[1][blk], a00, a01); Q4G_ACC_R(s1, q1, sc_f[1][blk + 1], a10, a11);
                Q4G_ACC_R(s2, q0, sc_f[2][blk], a00, a01); Q4G_ACC_R(s2, q1, sc_f[2][blk + 1], a10, a11);
                Q4G_ACC_R(s3, q0, sc_f[3][blk], a00, a01); Q4G_ACC_R(s3, q1, sc_f[3][blk + 1], a10, a11);
                Q4G_ACC_R(s4, q0, sc_f[4][blk], a00, a01); Q4G_ACC_R(s4, q1, sc_f[4][blk + 1], a10, a11);
                Q4G_ACC_R(s5, q0, sc_f[5][blk], a00, a01); Q4G_ACC_R(s5, q1, sc_f[5][blk + 1], a10, a11);
                Q4G_ACC_R(s6, q0, sc_f[6][blk], a00, a01); Q4G_ACC_R(s6, q1, sc_f[6][blk + 1], a10, a11);
                Q4G_ACC_R(s7, q0, sc_f[7][blk], a00, a01); Q4G_ACC_R(s7, q1, sc_f[7][blk + 1], a10, a11);

                a00 = q4g_tp_avx512_sanitize(a00);
                a01 = q4g_tp_avx512_sanitize(a01);
                a10 = q4g_tp_avx512_sanitize(a10);
                a11 = q4g_tp_avx512_sanitize(a11);

                const __m512 mx0 = _mm512_max_ps(
                    _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(a00), absmask)),
                    _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(a01), absmask)));
                const __m512 mx1 = _mm512_max_ps(
                    _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(a10), absmask)),
                    _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(a11), absmask)));
                const float am0 = q4g_tp_fast_amax16(mx0);
                const float am1 = q4g_tp_fast_amax16(mx1);
                const float i0v = q4g_tp_exact_inv127(am0);
                const float i1v = q4g_tp_exact_inv127(am1);
                out_d[blk]      = (i0v > 0.0f) ? (am0 * (1.0f / 127.0f)) : 0.0f;
                out_d[blk + 1]  = (i1v > 0.0f) ? (am1 * (1.0f / 127.0f)) : 0.0f;
                const __m512 iv0 = _mm512_set1_ps(i0v);
                const __m512 iv1 = _mm512_set1_ps(i1v);
                const __m512 s00 = _mm512_min_ps(vfmax, _mm512_max_ps(vfmin, _mm512_mul_ps(a00, iv0)));
                const __m512 s01 = _mm512_min_ps(vfmax, _mm512_max_ps(vfmin, _mm512_mul_ps(a01, iv0)));
                const __m512 s10 = _mm512_min_ps(vfmax, _mm512_max_ps(vfmin, _mm512_mul_ps(a10, iv1)));
                const __m512 s11 = _mm512_min_ps(vfmax, _mm512_max_ps(vfmin, _mm512_mul_ps(a11, iv1)));
                _mm_storeu_si128(reinterpret_cast<__m128i *>(dq0 + q0),
                                 _mm512_cvtsepi32_epi8(_mm512_cvt_roundps_epi32(s00, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
                _mm_storeu_si128(reinterpret_cast<__m128i *>(dq0 + q0 + 16),
                                 _mm512_cvtsepi32_epi8(_mm512_cvt_roundps_epi32(s01, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
                _mm_storeu_si128(reinterpret_cast<__m128i *>(dq0 + q1),
                                 _mm512_cvtsepi32_epi8(_mm512_cvt_roundps_epi32(s10, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
                _mm_storeu_si128(reinterpret_cast<__m128i *>(dq0 + q1 + 16),
                                 _mm512_cvtsepi32_epi8(_mm512_cvt_roundps_epi32(s11, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)));
            }
            const __m512i du   = _mm512_castps_si512(_mm512_load_ps(out_d));
            const __m512i drne = _mm512_add_epi32(du, _mm512_add_epi32(c7fff, _mm512_and_si512(_mm512_srli_epi32(du, 16), c1)));
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(dd0), _mm512_cvtepi32_epi16(_mm512_srli_epi32(drne, 16)));
        }
        #undef Q4G_LOAD_R0
        #undef Q4G_ACC_R
        return;
    }
    for (size_t sb = sb_lo; sb < sb_hi; ++sb) {
        const size_t sb_off = sb * (size_t) kTpQ8s512Bytes;
        uint8_t * const  dq0 = dst0 + sb_off;
        uint16_t * const dd0 = reinterpret_cast<uint16_t *>(dst0 + sb_off + 512u);
        uint8_t * const  dq1 = dst1 ? (dst1 + sb_off) : nullptr;
        uint16_t * const dd1 = dst1 ? reinterpret_cast<uint16_t *>(dst1 + sb_off + 512u) : nullptr;
        for (int r = 0; r < nr; ++r) {
            const __m256i h16 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(srcs[r] + sb_off + 512u));
            const __m512  sf  = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h16), 16));
            _mm512_store_ps(sc_f[r], sf);
        }
        for (int blk = 0; blk < 16; ++blk) {
            const int    qoff  = blk * 32;
            const __m512 vd0   = _mm512_set1_ps(sc_f[0][blk]);
            const __m128i raw0a = _mm_loadu_si128(reinterpret_cast<const __m128i *>(srcs[0] + sb_off + qoff));
            const __m128i raw0b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(srcs[0] + sb_off + qoff + 16));
            __m512 acc0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(raw0a)), vd0);
            __m512 acc1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(raw0b)), vd0);
            for (int r = 1; r < nr; ++r) {
                const uint8_t * const sr = srcs[r] + sb_off;
                const __m512          vdr = _mm512_set1_ps(sc_f[r][blk]);
                const __m128i         ra  = _mm_loadu_si128(reinterpret_cast<const __m128i *>(sr + qoff));
                const __m128i         rb  = _mm_loadu_si128(reinterpret_cast<const __m128i *>(sr + qoff + 16));
                acc0 = _mm512_add_ps(acc0, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(ra)), vdr));
                acc1 = _mm512_add_ps(acc1, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(rb)), vdr));
            }
            acc0 = q4g_tp_avx512_sanitize(acc0);
            acc1 = q4g_tp_avx512_sanitize(acc1);
            const __m512 abs0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(acc0), absmask));
            const __m512 abs1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(acc1), absmask));
            const float  amax = q4g_tp_fast_amax16(_mm512_max_ps(abs0, abs1));
            const float  inv  = q4g_tp_exact_inv127(amax);
            out_d[blk]        = (inv > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
            const __m512 vinv = _mm512_set1_ps(inv);
            const __m512 sc0  = _mm512_min_ps(vfmax, _mm512_max_ps(vfmin, _mm512_mul_ps(acc0, vinv)));
            const __m512 sc1  = _mm512_min_ps(vfmax, _mm512_max_ps(vfmin, _mm512_mul_ps(acc1, vinv)));
            const __m128i q0  = _mm512_cvtsepi32_epi8(_mm512_cvt_roundps_epi32(sc0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            const __m128i q1  = _mm512_cvtsepi32_epi8(_mm512_cvt_roundps_epi32(sc1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(dq0 + qoff), q0);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(dq0 + qoff + 16), q1);
            if (dq1) {
                _mm_storeu_si128(reinterpret_cast<__m128i *>(dq1 + qoff), q0);
                _mm_storeu_si128(reinterpret_cast<__m128i *>(dq1 + qoff + 16), q1);
            }
        }
        const __m512i du   = _mm512_castps_si512(_mm512_load_ps(out_d));
        const __m512i drne = _mm512_add_epi32(du, _mm512_add_epi32(c7fff, _mm512_and_si512(_mm512_srli_epi32(du, 16), c1)));
        const __m256i oh16 = _mm512_cvtepi32_epi16(_mm512_srli_epi32(drne, 16));
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dd0), oh16);
        if (dd1) _mm256_storeu_si256(reinterpret_cast<__m256i *>(dd1), oh16);
    }
}
#endif

void q4g_tp_sum_q8s512_chunk_scalar(const uint8_t *const *srcs, uint8_t *dst0, uint8_t *dst1, int nr, size_t sb_lo,
                                    size_t sb_hi) {
    q4g_tp_sum_q8s512_scalar(srcs, dst0, dst1, nr, sb_lo, sb_hi);
}

bool q4g_tp_host_has_avx512() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    static const bool has_avx512 = []() {
        return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512vl");
    }();
    return has_avx512;
#else
    return false;
#endif
}

bool q4g_tp_sum_q8s512_chunk_avx512_if_supported(const uint8_t *const *srcs, uint8_t *dst0, uint8_t *dst1, int nr,
                                                 size_t sb_lo, size_t sb_hi) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    if (q4g_tp_host_has_avx512()) {
        q4g_tp_sum_q8s512_avx512(srcs, dst0, dst1, nr, sb_lo, sb_hi);
        return true;
    }
#else
    (void) srcs; (void) dst0; (void) dst1; (void) nr; (void) sb_lo; (void) sb_hi;
#endif
    return false;
}

void q4g_tp_sum_q8s512_chunk(const uint8_t *const *srcs, uint8_t *dst0, uint8_t *dst1, int nr, size_t sb_lo,
                                    size_t sb_hi) {
    if (q4g_tp_sum_q8s512_chunk_avx512_if_supported(srcs, dst0, dst1, nr, sb_lo, sb_hi)) {
        return;
    }
    q4g_tp_sum_q8s512_scalar(srcs, dst0, dst1, nr, sb_lo, sb_hi);
}


}  // namespace maya::tp
