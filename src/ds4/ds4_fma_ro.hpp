// src/ds4/ds4_fma_ro.hpp - the correctly rounded binary32 fma, 8 lanes, for a CPU with AVX but without an FMA unit
// (Sandy / Ivy Bridge): what std::fma(float, float, float) gives, bit for bit, branch-free.
//
// a x b of two binary32 values is exact in binary64 (2 x 24 <= 53 bits).  The sum a x b + c is formed in binary64
// rounded to odd, then rounded once to binary32 (round to nearest): rounding to odd in 53 >= 24 + 2 bits and then to
// nearest in 24 is the correctly rounded result (S. Boldo, G. Melquiond, "Emulation of FMA and correctly rounded sums:
// proved algorithms using rounding to odd", IEEE Trans. Computers 57(4), 2008).  Plain (float)((double) a * b + c)
// rounds twice and is wrong where the binary64 sum lands on a binary32 midpoint that the exact sum missed.
//
// Rounding to odd from the round-to-nearest sum s and its exact error e (TwoSum: a x b + c = s + e exactly): where
// e != 0 the result is the odd one of the two binary64 neighbours around the exact sum - s itself or the neighbour on
// e's side.  Toward zero (e and s of opposite signs) that neighbour is t = s x (1 - 2^-53) rounded to nearest, s's
// predecessor in magnitude; away from zero it is s's successor.  Either way: OR the last bit into s (away) or into t
// (toward) - s odd: s | 1 = s, and t | 1 = s; s even: s | 1 = s's successor, t | 1 = t.  No binary64 subnormals occur
// (|a x b + c| is 0 or at least 2^-298), so the steps are exact as stated.  Needs round to nearest (MXCSR's default);
// infinities and NaNs go through unchanged (e is then NaN, an unordered compare: no adjustment).
#pragma once
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

#include <cmath>

#if defined(__GNUC__) || defined(__clang__)
#define FMA_RO_TARGET __attribute__((target("avx")))
#define FMA_RO_RARE(x) __builtin_expect(!!(x), 0)
#else
#define FMA_RO_TARGET   // (MSVC compiles the intrinsics as they are)
#define FMA_RO_RARE(x) (x)
#endif

namespace maya::ds4::gguf::fma_ro {

// four lanes: the binary64 sum a x b + c (a, b, c binary32 values held as binary64) rounded to odd
FMA_RO_TARGET inline __m256d sum_odd4(__m256d a, __m256d b, __m256d c) {
    const __m256d p = _mm256_mul_pd(a, b);                          // exact
    const __m256d s = _mm256_add_pd(p, c);                          // round to nearest
    const __m256d bv = _mm256_sub_pd(s, p);                         // TwoSum (Knuth): p + c = s + e exactly
    const __m256d e = _mm256_add_pd(_mm256_sub_pd(p, _mm256_sub_pd(s, bv)), _mm256_sub_pd(c, bv));
    const __m256d zero = _mm256_setzero_pd();
    const __m256d inexact = _mm256_cmp_pd(e, zero, _CMP_NEQ_OQ);
    const __m256d toward0 = _mm256_xor_pd(_mm256_cmp_pd(s, zero, _CMP_LT_OQ), _mm256_cmp_pd(e, zero, _CMP_LT_OQ));
    const __m256d t = _mm256_mul_pd(s, _mm256_set1_pd(0x1.fffffffffffffp-1));   // 1 - 2^-53: s's predecessor
    const __m256d one = _mm256_castsi256_pd(_mm256_set1_epi64x(1));
    const __m256d odd = _mm256_or_pd(_mm256_blendv_pd(s, t, toward0), one);
    return _mm256_blendv_pd(s, odd, inexact);
}

// eight lanes: std::fma(a, b, c) for each, bit for bit
FMA_RO_TARGET inline __m256 fma8(__m256 a, __m256 b, __m256 c) {
    const __m256d lo = sum_odd4(_mm256_cvtps_pd(_mm256_castps256_ps128(a)), _mm256_cvtps_pd(_mm256_castps256_ps128(b)),
                                _mm256_cvtps_pd(_mm256_castps256_ps128(c)));
    const __m256d hi = sum_odd4(_mm256_cvtps_pd(_mm256_extractf128_ps(a, 1)), _mm256_cvtps_pd(_mm256_extractf128_ps(b, 1)),
                                _mm256_cvtps_pd(_mm256_extractf128_ps(c, 1)));
    return _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(lo)), _mm256_cvtpd_ps(hi), 1);
}

// eight lanes, the same bits as fma8 with fewer instructions where nothing is at stake.  The twice-rounded
// f = (float)((double) a * b + c) is already std::fma's result unless the binary64 sum s is a binary32 midpoint: round
// to nearest to 53 bits never steps over a 24-bit midpoint, it can only land on one, and only there can the second
// rounding go the wrong way.  For a normal result a midpoint has the low 29 bits 1 << 28 (one mask and compare a
// half); where f is at most FLT_MIN in magnitude (zero included) or infinite, the binary32 grid differs, so those take
// the long way too (one compare on f's 8 lanes).  Where any lane hits - rare - the 8 lanes go through fma8.
FMA_RO_TARGET inline __m256 fma8_guarded(__m256 a, __m256 b, __m256 c) {
    const __m256d slo = _mm256_add_pd(_mm256_mul_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(a)),
                                                    _mm256_cvtps_pd(_mm256_castps256_ps128(b))),
                                      _mm256_cvtps_pd(_mm256_castps256_ps128(c)));
    const __m256d shi = _mm256_add_pd(_mm256_mul_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(a, 1)),
                                                    _mm256_cvtps_pd(_mm256_extractf128_ps(b, 1))),
                                      _mm256_cvtps_pd(_mm256_extractf128_ps(c, 1)));
    const __m256 f = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm256_cvtpd_ps(slo)), _mm256_cvtpd_ps(shi), 1);
    const __m256d low29 = _mm256_castsi256_pd(_mm256_set1_epi64x(0x1fffffffLL));
    const __m256d mid = _mm256_castsi256_pd(_mm256_set1_epi64x(0x10000000LL));
    const __m256d m = _mm256_or_pd(_mm256_cmp_pd(_mm256_and_pd(slo, low29), mid, _CMP_EQ_OQ),
                                   _mm256_cmp_pd(_mm256_and_pd(shi, low29), mid, _CMP_EQ_OQ));
    const __m256 af = _mm256_and_ps(f, _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff)));
    const __m256 edge = _mm256_or_ps(_mm256_cmp_ps(af, _mm256_set1_ps(0x1p-126f), _CMP_LE_OQ),
                                     _mm256_cmp_ps(af, _mm256_set1_ps(INFINITY), _CMP_EQ_OQ));
    if (FMA_RO_RARE(_mm256_movemask_pd(m) | _mm256_movemask_ps(edge))) return fma8(a, b, c);
    return f;
}

}  // namespace maya::ds4::gguf::fma_ro

#undef FMA_RO_TARGET
#undef FMA_RO_RARE
#endif  // x86-64
