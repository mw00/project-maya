// src/kernels/cpu/q8k_avx512.cpp - AVX-512 Q8_K activation quantization (ggml-cpu quantize_row_q8_K_ref, bit-exact).
// Built with -ffp-contract=off (GCC/Clang) or /arch:AVX512;/fp:strict (MSVC) so quantize_unfused never contracts
// mul+add into FMA, while quantize_fused explicitly uses _mm512_fmadd_ps. The caller self-checks both against
// ggml-cpu's own quantize_row_q8_K_ref with memcmp and picks whichever matches the host build of ggml-cpu.
#include "maya/kernels/cpu/q8k_avx512.hpp"

#include <bit>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"

#if defined(__GNUC__) || defined(__clang__)
#define Q8K_TARGET(s) __attribute__((target(s)))
#else
#define Q8K_TARGET(s)
#endif

namespace maya::kernels::cpu::q8k {

Q8K_TARGET("avx512f,avx512bw,avx512vl,avx512dq")
void quantize_unfused(const float* x, void* dst, int k) {
    auto* y = reinterpret_cast<block_q8_K*>(dst);
    const __m512 magic = _mm512_set1_ps(12582912.0f);
    const __m512i m23 = _mm512_set1_epi32(0x007fffff);
    const __m512i off = _mm512_set1_epi32(0x00400000);
    const __m512i c127 = _mm512_set1_epi32(127);
    const __m512i abs_mask = _mm512_set1_epi32(0x7fffffff);
    for (int i = 0; i < k / QK_K; ++i, x += QK_K) {
        __m512 am = _mm512_setzero_ps();
        for (int j = 0; j < QK_K; j += 16) {
            const __m512 ax = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(x + j)), abs_mask));
            // am is the second operand so vmaxps returns am when ax is NaN, matching `if (ax > amax) amax = ax`.
            am = _mm512_max_ps(ax, am);
        }
        const __m256 h8 = _mm256_max_ps(_mm512_castps512_ps256(am), _mm512_extractf32x8_ps(am, 1));
        __m128 h4 = _mm_max_ps(_mm256_castps256_ps128(h8), _mm256_extractf128_ps(h8, 1));
        h4 = _mm_max_ps(h4, _mm_movehl_ps(h4, h4));
        h4 = _mm_max_ss(h4, _mm_movehdup_ps(h4));
        const float amax = _mm_cvtss_f32(h4);
        if (!(amax > 0.0f)) {
            y[i].d = 0.0f;
            std::memset(y[i].qs, 0, QK_K);
            continue;
        }
        const __m512 vam = _mm512_set1_ps(amax);
        int jm = 0;
        for (int j = 0; j < QK_K; j += 16) {
            const __m512 ax = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(x + j)), abs_mask));
            const __mmask16 mm = _mm512_cmp_ps_mask(ax, vam, _CMP_EQ_OQ);
            if (mm != 0) {
                jm = j + std::countr_zero(static_cast<unsigned>(mm));
                break;
            }
        }
        const float iscale = -127.0f / x[jm];
        const __m512 vs = _mm512_set1_ps(iscale);
        for (int j = 0; j < QK_K; j += 16) {
            const __m512 xv = _mm512_loadu_ps(x + j);
            const __m512 v = _mm512_add_ps(_mm512_mul_ps(vs, xv), magic);
            const __m512i q = _mm512_min_epi32(_mm512_sub_epi32(_mm512_and_si512(_mm512_castps_si512(v), m23), off), c127);
            const __m128i q8 = _mm512_cvtepi32_epi8(q);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(y[i].qs + j), q8);
            const __m256i q16 = _mm256_cvtepi8_epi16(q8);
            const __m128i s8 = _mm_add_epi16(_mm256_castsi256_si128(q16), _mm256_extracti128_si256(q16, 1));
            const __m128i s4 = _mm_add_epi16(s8, _mm_srli_si128(s8, 8));
            const __m128i s2 = _mm_add_epi16(s4, _mm_srli_si128(s4, 4));
            const __m128i s1 = _mm_add_epi16(s2, _mm_srli_si128(s2, 2));
            y[i].bsums[j >> 4] = static_cast<int16_t>(_mm_extract_epi16(s1, 0));
        }
        y[i].d = 1.0f / iscale;
    }
}

Q8K_TARGET("avx512f,avx512bw,avx512vl,avx512dq,fma")
void quantize_fused(const float* x, void* dst, int k) {
    auto* y = reinterpret_cast<block_q8_K*>(dst);
    const __m512 magic = _mm512_set1_ps(12582912.0f);
    const __m512i m23 = _mm512_set1_epi32(0x007fffff);
    const __m512i off = _mm512_set1_epi32(0x00400000);
    const __m512i c127 = _mm512_set1_epi32(127);
    const __m512i abs_mask = _mm512_set1_epi32(0x7fffffff);
    for (int i = 0; i < k / QK_K; ++i, x += QK_K) {
        __m512 am = _mm512_setzero_ps();
        for (int j = 0; j < QK_K; j += 16) {
            const __m512 ax = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(x + j)), abs_mask));
            am = _mm512_max_ps(ax, am);
        }
        const __m256 h8 = _mm256_max_ps(_mm512_castps512_ps256(am), _mm512_extractf32x8_ps(am, 1));
        __m128 h4 = _mm_max_ps(_mm256_castps256_ps128(h8), _mm256_extractf128_ps(h8, 1));
        h4 = _mm_max_ps(h4, _mm_movehl_ps(h4, h4));
        h4 = _mm_max_ss(h4, _mm_movehdup_ps(h4));
        const float amax = _mm_cvtss_f32(h4);
        if (!(amax > 0.0f)) {
            y[i].d = 0.0f;
            std::memset(y[i].qs, 0, QK_K);
            continue;
        }
        const __m512 vam = _mm512_set1_ps(amax);
        int jm = 0;
        for (int j = 0; j < QK_K; j += 16) {
            const __m512 ax = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(x + j)), abs_mask));
            const __mmask16 mm = _mm512_cmp_ps_mask(ax, vam, _CMP_EQ_OQ);
            if (mm != 0) {
                jm = j + std::countr_zero(static_cast<unsigned>(mm));
                break;
            }
        }
        const float iscale = -127.0f / x[jm];
        const __m512 vs = _mm512_set1_ps(iscale);
        for (int j = 0; j < QK_K; j += 16) {
            const __m512 xv = _mm512_loadu_ps(x + j);
            const __m512 v = _mm512_fmadd_ps(vs, xv, magic);
            const __m512i q = _mm512_min_epi32(_mm512_sub_epi32(_mm512_and_si512(_mm512_castps_si512(v), m23), off), c127);
            const __m128i q8 = _mm512_cvtepi32_epi8(q);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(y[i].qs + j), q8);
            const __m256i q16 = _mm256_cvtepi8_epi16(q8);
            const __m128i s8 = _mm_add_epi16(_mm256_castsi256_si128(q16), _mm256_extracti128_si256(q16, 1));
            const __m128i s4 = _mm_add_epi16(s8, _mm_srli_si128(s8, 8));
            const __m128i s2 = _mm_add_epi16(s4, _mm_srli_si128(s4, 4));
            const __m128i s1 = _mm_add_epi16(s2, _mm_srli_si128(s2, 2));
            y[i].bsums[j >> 4] = static_cast<int16_t>(_mm_extract_epi16(s1, 0));
        }
        y[i].d = 1.0f / iscale;
    }
}

}  // namespace maya::kernels::cpu::q8k

#else

namespace maya::kernels::cpu::q8k {
void quantize_unfused(const float*, void*, int) {}
void quantize_fused(const float*, void*, int) {}
}  // namespace maya::kernels::cpu::q8k

#endif
