// src/kernels/cpu/exl3_cpu_vbmi2.cpp - specialized AVX-512 VNNI + VBMI2 EXL3 row kernels (K2=4, K2=5, K2=6, K2=8).
// Kept in a separate TU so MSVC builds it with /arch:AVX512 without emitting AVX-512 in scalar/AVX2 paths.
// Only called from exl3_cpu.cpp after runtime AVX-512 F/BW + VNNI + VBMI2 CPUID verification.
#include "maya/kernels/cpu/exl3_cpu.hpp"

#include <cstddef>
#include <cstdint>

#if defined(__x86_64__) || defined(_M_X64)
#define EXL3_X86 1
#include <immintrin.h>
#endif

#if defined(EXL3_X86) && (defined(__GNUC__) || defined(__clang__))
#define EXL3_AVX512_VBMI2 __attribute__((target("avx512f,avx512bw,avx512vnni,avx512vbmi2,fma")))
#else
#define EXL3_AVX512_VBMI2
#endif

namespace maya::kernels::cpu {
namespace detail {

#if defined(EXL3_X86)
namespace {

constexpr uint32_t kMul1 = 0x83DCD12Du;

namespace vnni_k8 {
alignas(64) static constexpr int32_t kIx0[16] = {0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28};
alignas(64) static constexpr int32_t kIx1[16] = {1, 5, 9, 13, 17, 21, 25, 29, 1, 5, 9, 13, 17, 21, 25, 29};
alignas(64) static constexpr int32_t kIx2[16] = {2, 6, 10, 14, 18, 22, 26, 30, 2, 6, 10, 14, 18, 22, 26, 30};
alignas(64) static constexpr int32_t kIx3[16] = {3, 7, 11, 15, 19, 23, 27, 31, 3, 7, 11, 15, 19, 23, 27, 31};
alignas(64) static constexpr int32_t kIxr[16] = {7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6};

template <int N>
EXL3_AVX512_VBMI2 void rows_avx512_k8(const Exl3Part& m, const float* const* xh, int ks0, int ks1, int t0, int t1,
                                      float* const* acc) {
    const int ld = m.n / 16;
    const size_t row_words = (size_t) ld * 32;
    const __m512i mult = _mm512_set1_epi32((int) kMul1);
    const __m512i ones = _mm512_set1_epi8(1);
    const __m512i low16 = _mm512_set1_epi32(0xffff);
    const __m512i z = _mm512_setzero_si512();
    const __m512i sr0 = _mm512_setr_epi32(28, 28, 28, 28, 28, 28, 28, 28, 12, 12, 12, 12, 12, 12, 12, 12);
    const __m512i sr1 = _mm512_setr_epi32(24, 24, 24, 24, 24, 24, 24, 24, 8, 8, 8, 8, 8, 8, 8, 8);
    const __m512i sr2 = _mm512_setr_epi32(20, 20, 20, 20, 20, 20, 20, 20, 4, 4, 4, 4, 4, 4, 4, 4);
    if (ks0 >= ks1) {
        for (int i = 0; i < N; ++i)
            for (int c = 16 * t0; c < 16 * t1; c += 16) _mm512_storeu_ps(acc[i] + c, _mm512_setzero_ps());
        return;
    }
    const int span = t1 - t0;
    const uint32_t* row = m.trellis + (size_t) ks0 * row_words;
    alignas(64) float xk[16][N];
#define EXL3_K8_STEP1(st, r) do { \
        const __m512 _f = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_mullo_epi32((st), mult), ones)); \
        const float* _xr = xkp + (r) * N; \
        for (int _i = 0; _i < N; ++_i) a[_i] = _mm512_fmadd_ps(_f, _mm512_set1_ps(_xr[_i]), a[_i]); \
    } while (0)
#define EXL3_K8_STEP2(sA, sB, r) do { \
        const __m512 _fA = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_mullo_epi32((sA), mult), ones)); \
        const __m512 _fB = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_mullo_epi32((sB), mult), ones)); \
        const float* _xr = xkp + (r) * N; \
        for (int _i = 0; _i < N; ++_i) { \
            const __m512 _xv = _mm512_set1_ps(_xr[_i]); \
            aA[_i] = _mm512_fmadd_ps(_fA, _xv, aA[_i]); \
            aB[_i] = _mm512_fmadd_ps(_fB, _xv, aB[_i]); \
        } \
    } while (0)
    for (int ks = ks0; ks < ks1; ++ks, row += row_words) {
        for (int r = 0; r < 16; ++r)
            for (int i = 0; i < N; ++i) xk[r][i] = xh[i][ks * 16 + r];
        const float* xkp = &xk[0][0];
#if defined(__GNUC__) || defined(__clang__)
        if constexpr (N >= 2) {
            asm volatile("" : "+r"(xkp) : : "memory");
        }
#endif
        int t = t0;
        if constexpr (N == 1) {
            for (; t + 1 < t1; t += 2) {
                const uint32_t* wA = row + (size_t) t * 32;
                const uint32_t* wB = wA + 32;
                const uint32_t* pf = t + 16 < t1 || span == ld ? wA + 16 * 32
                                                               : row + row_words + (size_t) (t + 16 - span) * 32;
                _mm_prefetch((const char*) pf, _MM_HINT_NTA);
                _mm_prefetch((const char*) pf + 64, _MM_HINT_NTA);
                _mm_prefetch((const char*) pf + 128, _MM_HINT_NTA);
                _mm_prefetch((const char*) pf + 192, _MM_HINT_NTA);
                __m512 aA[N], aB[N];
                if (ks == ks0) {
                    for (int i = 0; i < N; ++i) {
                        aA[i] = _mm512_setzero_ps();
                        aB[i] = _mm512_setzero_ps();
                    }
                } else {
                    for (int i = 0; i < N; ++i) {
                        aA[i] = _mm512_loadu_ps(acc[i] + t * 16);
                        aB[i] = _mm512_loadu_ps(acc[i] + (t + 1) * 16);
                    }
                }
                const __m512i pA0 = _mm512_loadu_si512(wA), pA1 = _mm512_loadu_si512(wA + 16);
                const __m512i pB0 = _mm512_loadu_si512(wB), pB1 = _mm512_loadu_si512(wB + 16);
                const __m512i ix0 = _mm512_load_si512(kIx0);
                const __m512i ix1 = _mm512_load_si512(kIx1);
                const __m512i ix2 = _mm512_load_si512(kIx2);
                const __m512i ix3 = _mm512_load_si512(kIx3);
                const __m512i ixr = _mm512_load_si512(kIxr);
                const __m512i A0 = _mm512_permutex2var_epi32(pA0, ix0, pA1);
                const __m512i B0 = _mm512_permutex2var_epi32(pB0, ix0, pB1);
                const __m512i A1 = _mm512_permutex2var_epi32(pA0, ix1, pA1);
                const __m512i B1 = _mm512_permutex2var_epi32(pB0, ix1, pB1);
                const __m512i A2 = _mm512_permutex2var_epi32(pA0, ix2, pA1);
                const __m512i B2 = _mm512_permutex2var_epi32(pB0, ix2, pB1);
                const __m512i A3 = _mm512_permutex2var_epi32(pA0, ix3, pA1);
                const __m512i B3 = _mm512_permutex2var_epi32(pB0, ix3, pB1);
                const __m512i Aa0 = _mm512_mask_blend_epi32(0x00FFu, A0, _mm512_permutexvar_epi32(ixr, A3));
                const __m512i Ba0 = _mm512_mask_blend_epi32(0x00FFu, B0, _mm512_permutexvar_epi32(ixr, B3));
                EXL3_K8_STEP2(_mm512_and_si512(_mm512_shrdv_epi32(A0, Aa0, sr0), low16),
                              _mm512_and_si512(_mm512_shrdv_epi32(B0, Ba0, sr0), low16), 0);
                EXL3_K8_STEP2(_mm512_and_si512(_mm512_shrdv_epi32(A0, Aa0, sr1), low16),
                              _mm512_and_si512(_mm512_shrdv_epi32(B0, Ba0, sr1), low16), 1);
                {
                    const __m512i Aa1 = _mm512_mask_blend_epi32(0x00FFu, A1, A0);
                    const __m512i Ba1 = _mm512_mask_blend_epi32(0x00FFu, B1, B0);
                    EXL3_K8_STEP2(_mm512_and_si512(_mm512_shrdv_epi32(A1, Aa1, sr0), low16),
                                  _mm512_and_si512(_mm512_shrdv_epi32(B1, Ba1, sr0), low16), 2);
                    EXL3_K8_STEP2(_mm512_and_si512(_mm512_shrdv_epi32(A1, Aa1, sr1), low16),
                                  _mm512_and_si512(_mm512_shrdv_epi32(B1, Ba1, sr1), low16), 3);
                }
                {
                    const __m512i Aa2 = _mm512_mask_blend_epi32(0x00FFu, A2, A1);
                    const __m512i Ba2 = _mm512_mask_blend_epi32(0x00FFu, B2, B1);
                    EXL3_K8_STEP2(_mm512_and_si512(_mm512_shrdv_epi32(A2, Aa2, sr0), low16),
                                  _mm512_and_si512(_mm512_shrdv_epi32(B2, Ba2, sr0), low16), 4);
                    EXL3_K8_STEP2(_mm512_and_si512(_mm512_shrdv_epi32(A2, Aa2, sr1), low16),
                                  _mm512_and_si512(_mm512_shrdv_epi32(B2, Ba2, sr1), low16), 5);
                }
                {
                    const __m512i Aa3 = _mm512_mask_blend_epi32(0x00FFu, A3, A2);
                    const __m512i Ba3 = _mm512_mask_blend_epi32(0x00FFu, B3, B2);
                    EXL3_K8_STEP2(_mm512_and_si512(_mm512_shrdv_epi32(A3, Aa3, sr0), low16),
                                  _mm512_and_si512(_mm512_shrdv_epi32(B3, Ba3, sr0), low16), 6);
                    EXL3_K8_STEP2(_mm512_and_si512(_mm512_shrdv_epi32(A3, Aa3, sr1), low16),
                                  _mm512_and_si512(_mm512_shrdv_epi32(B3, Ba3, sr1), low16), 7);
                }
                EXL3_K8_STEP2(_mm512_and_si512(_mm512_shrdv_epi32(A0, Aa0, sr2), low16),
                              _mm512_and_si512(_mm512_shrdv_epi32(B0, Ba0, sr2), low16), 8);
                EXL3_K8_STEP2(_mm512_and_si512(_mm512_mask_srli_epi32(A0, 0x00FFu, A0, 16), low16),
                              _mm512_and_si512(_mm512_mask_srli_epi32(B0, 0x00FFu, B0, 16), low16), 9);
                {
                    const __m512i Aa1 = _mm512_mask_blend_epi32(0x00FFu, A1, A0);
                    const __m512i Ba1 = _mm512_mask_blend_epi32(0x00FFu, B1, B0);
                    EXL3_K8_STEP2(_mm512_and_si512(_mm512_shrdv_epi32(A1, Aa1, sr2), low16),
                                  _mm512_and_si512(_mm512_shrdv_epi32(B1, Ba1, sr2), low16), 10);
                    EXL3_K8_STEP2(_mm512_and_si512(_mm512_mask_srli_epi32(A1, 0x00FFu, A1, 16), low16),
                                  _mm512_and_si512(_mm512_mask_srli_epi32(B1, 0x00FFu, B1, 16), low16), 11);
                }
                {
                    const __m512i Aa2 = _mm512_mask_blend_epi32(0x00FFu, A2, A1);
                    const __m512i Ba2 = _mm512_mask_blend_epi32(0x00FFu, B2, B1);
                    EXL3_K8_STEP2(_mm512_and_si512(_mm512_shrdv_epi32(A2, Aa2, sr2), low16),
                                  _mm512_and_si512(_mm512_shrdv_epi32(B2, Ba2, sr2), low16), 12);
                    EXL3_K8_STEP2(_mm512_and_si512(_mm512_mask_srli_epi32(A2, 0x00FFu, A2, 16), low16),
                                  _mm512_and_si512(_mm512_mask_srli_epi32(B2, 0x00FFu, B2, 16), low16), 13);
                }
                {
                    const __m512i Aa3 = _mm512_mask_blend_epi32(0x00FFu, A3, A2);
                    const __m512i Ba3 = _mm512_mask_blend_epi32(0x00FFu, B3, B2);
                    EXL3_K8_STEP2(_mm512_and_si512(_mm512_shrdv_epi32(A3, Aa3, sr2), low16),
                                  _mm512_and_si512(_mm512_shrdv_epi32(B3, Ba3, sr2), low16), 14);
                    EXL3_K8_STEP2(_mm512_and_si512(_mm512_mask_srli_epi32(A3, 0x00FFu, A3, 16), low16),
                                  _mm512_and_si512(_mm512_mask_srli_epi32(B3, 0x00FFu, B3, 16), low16), 15);
                }
                for (int i = 0; i < N; ++i) {
                    _mm512_storeu_ps(acc[i] + t * 16, aA[i]);
                    _mm512_storeu_ps(acc[i] + (t + 1) * 16, aB[i]);
                }
            }
        }
        for (; t < t1; ++t) {
            const uint32_t* w = row + (size_t) t * 32;
            const uint32_t* pf = t + 16 < t1 || span == ld ? w + 16 * 32
                                                           : row + row_words + (size_t) (t + 16 - span) * 32;
            _mm_prefetch((const char*) pf, _MM_HINT_NTA);
            _mm_prefetch((const char*) pf + 64, _MM_HINT_NTA);
            const __m512i p0 = _mm512_loadu_si512(w), p1 = _mm512_loadu_si512(w + 16);
            const __m512i w0 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx0), p1);
            const __m512i w1 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx1), p1);
            const __m512i w2 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx2), p1);
            const __m512i w3 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx3), p1);
            const __m512i wa0 = _mm512_mask_blend_epi32(0x00FFu, w0, _mm512_permutexvar_epi32(_mm512_load_si512(kIxr), w3));
            __m512 a[N];
            if (ks == ks0) {
                for (int i = 0; i < N; ++i) a[i] = _mm512_setzero_ps();
            } else {
                for (int i = 0; i < N; ++i) a[i] = _mm512_loadu_ps(acc[i] + t * 16);
            }
            if constexpr (N == 2) {
#define EXL3_K8_P(lo, hi, sL, sH) _mm512_and_si512(_mm512_mask_blend_epi32(0xFF00u, _mm512_shrdi_epi32((lo), (hi), sL), _mm512_shrdi_epi32((lo), (hi), sH)), low16)
                EXL3_K8_STEP1(EXL3_K8_P(w0, wa0, 28, 12), 0);
                EXL3_K8_STEP1(EXL3_K8_P(w0, wa0, 24, 8), 1);
                { const __m512i wa1 = _mm512_mask_blend_epi32(0x00FFu, w1, w0); EXL3_K8_STEP1(EXL3_K8_P(w1, wa1, 28, 12), 2); EXL3_K8_STEP1(EXL3_K8_P(w1, wa1, 24, 8), 3); }
                { const __m512i wa2 = _mm512_mask_blend_epi32(0x00FFu, w2, w1); EXL3_K8_STEP1(EXL3_K8_P(w2, wa2, 28, 12), 4); EXL3_K8_STEP1(EXL3_K8_P(w2, wa2, 24, 8), 5); }
                { const __m512i wa3 = _mm512_mask_blend_epi32(0x00FFu, w3, w2); EXL3_K8_STEP1(EXL3_K8_P(w3, wa3, 28, 12), 6); EXL3_K8_STEP1(EXL3_K8_P(w3, wa3, 24, 8), 7); }
                EXL3_K8_STEP1(EXL3_K8_P(w0, wa0, 20, 4), 8);
                EXL3_K8_STEP1(_mm512_and_si512(_mm512_mask_srli_epi32(w0, 0x00FFu, w0, 16), low16), 9);
                { const __m512i wa1 = _mm512_mask_blend_epi32(0x00FFu, w1, w0); EXL3_K8_STEP1(EXL3_K8_P(w1, wa1, 20, 4), 10); EXL3_K8_STEP1(_mm512_and_si512(_mm512_mask_srli_epi32(w1, 0x00FFu, w1, 16), low16), 11); }
                { const __m512i wa2 = _mm512_mask_blend_epi32(0x00FFu, w2, w1); EXL3_K8_STEP1(EXL3_K8_P(w2, wa2, 20, 4), 12); EXL3_K8_STEP1(_mm512_and_si512(_mm512_mask_srli_epi32(w2, 0x00FFu, w2, 16), low16), 13); }
                { const __m512i wa3 = _mm512_mask_blend_epi32(0x00FFu, w3, w2); EXL3_K8_STEP1(EXL3_K8_P(w3, wa3, 20, 4), 14); EXL3_K8_STEP1(_mm512_and_si512(_mm512_mask_srli_epi32(w3, 0x00FFu, w3, 16), low16), 15); }
#undef EXL3_K8_P
            } else {
                EXL3_K8_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(w0, wa0, sr0), low16), 0);
                EXL3_K8_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(w0, wa0, sr1), low16), 1);
                { const __m512i wa1 = _mm512_mask_blend_epi32(0x00FFu, w1, w0); EXL3_K8_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(w1, wa1, sr0), low16), 2); EXL3_K8_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(w1, wa1, sr1), low16), 3); }
                { const __m512i wa2 = _mm512_mask_blend_epi32(0x00FFu, w2, w1); EXL3_K8_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(w2, wa2, sr0), low16), 4); EXL3_K8_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(w2, wa2, sr1), low16), 5); }
                { const __m512i wa3 = _mm512_mask_blend_epi32(0x00FFu, w3, w2); EXL3_K8_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(w3, wa3, sr0), low16), 6); EXL3_K8_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(w3, wa3, sr1), low16), 7); }
                EXL3_K8_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(w0, wa0, sr2), low16), 8);
                EXL3_K8_STEP1(_mm512_and_si512(_mm512_mask_srli_epi32(w0, 0x00FFu, w0, 16), low16), 9);
                { const __m512i wa1 = _mm512_mask_blend_epi32(0x00FFu, w1, w0); EXL3_K8_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(w1, wa1, sr2), low16), 10); EXL3_K8_STEP1(_mm512_and_si512(_mm512_mask_srli_epi32(w1, 0x00FFu, w1, 16), low16), 11); }
                { const __m512i wa2 = _mm512_mask_blend_epi32(0x00FFu, w2, w1); EXL3_K8_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(w2, wa2, sr2), low16), 12); EXL3_K8_STEP1(_mm512_and_si512(_mm512_mask_srli_epi32(w2, 0x00FFu, w2, 16), low16), 13); }
                { const __m512i wa3 = _mm512_mask_blend_epi32(0x00FFu, w3, w2); EXL3_K8_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(w3, wa3, sr2), low16), 14); EXL3_K8_STEP1(_mm512_and_si512(_mm512_mask_srli_epi32(w3, 0x00FFu, w3, 16), low16), 15); }
            }
            for (int i = 0; i < N; ++i) _mm512_storeu_ps(acc[i] + t * 16, a[i]);
        }
    }
#undef EXL3_K8_STEP1
#undef EXL3_K8_STEP2
}
}  // namespace vnni_k8

namespace vnni_k4 {
// Specialized K2=4 (2 bpw, W=16 words/tile = one ZMM load): 3 vpermd per tile, no blends or RowTab loads.
// Executes FMAs in exact r=0..15 order (bit-for-bit identical to scalar and generic VNNI).
alignas(64) static constexpr int32_t kIxE[16]  = {0, 2, 4, 6, 8, 10, 12, 14, 0, 2, 4, 6, 8, 10, 12, 14};
alignas(64) static constexpr int32_t kIxO[16]  = {1, 3, 5, 7, 9, 11, 13, 15, 1, 3, 5, 7, 9, 11, 13, 15};
alignas(64) static constexpr int32_t kIxOr[16] = {15, 1, 3, 5, 7, 9, 11, 13, 15, 1, 3, 5, 7, 9, 11, 13};

template <int N>
EXL3_AVX512_VBMI2 void rows_avx512_k4(const Exl3Part& m, const float* const* xh, int ks0, int ks1, int t0, int t1,
                                      float* const* acc) {
    const int ld = m.n / 16;
    const size_t row_words = (size_t) ld * 16;
    const __m512i mult = _mm512_set1_epi32((int) kMul1);
    const __m512i ones = _mm512_set1_epi8(1);
    const __m512i low16 = _mm512_set1_epi32(0xffff);
    const __m512i z = _mm512_setzero_si512();
    const __m512i sr30 = _mm512_setr_epi32(30, 30, 30, 30, 30, 30, 30, 30, 22, 22, 22, 22, 22, 22, 22, 22);
    const __m512i sr28 = _mm512_setr_epi32(28, 28, 28, 28, 28, 28, 28, 28, 20, 20, 20, 20, 20, 20, 20, 20);
    const __m512i sr14 = _mm512_setr_epi32(14, 14, 14, 14, 14, 14, 14, 14, 6, 6, 6, 6, 6, 6, 6, 6);
    const __m512i sr12 = _mm512_setr_epi32(12, 12, 12, 12, 12, 12, 12, 12, 4, 4, 4, 4, 4, 4, 4, 4);
    const __m512i sr26 = _mm512_setr_epi32(26, 26, 26, 26, 26, 26, 26, 26, 18, 18, 18, 18, 18, 18, 18, 18);
    const __m512i sr24 = _mm512_setr_epi32(24, 24, 24, 24, 24, 24, 24, 24, 16, 16, 16, 16, 16, 16, 16, 16);
    const __m512i sr10 = _mm512_setr_epi32(10, 10, 10, 10, 10, 10, 10, 10, 2, 2, 2, 2, 2, 2, 2, 2);
    if (ks0 >= ks1) {
        for (int i = 0; i < N; ++i)
            for (int c = 16 * t0; c < 16 * t1; c += 16) _mm512_storeu_ps(acc[i] + c, _mm512_setzero_ps());
        return;
    }
    const int span = t1 - t0;
    const uint32_t* row = m.trellis + (size_t) ks0 * row_words;
    alignas(64) float xk[16][N];
#define EXL3_K4_STEP1(st, r) do { \
        const __m512 _f = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_mullo_epi32((st), mult), ones)); \
        const float* _xr = xkp + (r) * N; \
        for (int _i = 0; _i < N; ++_i) a[_i] = _mm512_fmadd_ps(_f, _mm512_set1_ps(_xr[_i]), a[_i]); \
    } while (0)
#define EXL3_K4_STEP2(sA, sB, r) do { \
        const __m512 _fA = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_mullo_epi32((sA), mult), ones)); \
        const __m512 _fB = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_mullo_epi32((sB), mult), ones)); \
        const float* _xr = xkp + (r) * N; \
        for (int _i = 0; _i < N; ++_i) { \
            const __m512 _xv = _mm512_set1_ps(_xr[_i]); \
            aA[_i] = _mm512_fmadd_ps(_fA, _xv, aA[_i]); \
            aB[_i] = _mm512_fmadd_ps(_fB, _xv, aB[_i]); \
        } \
    } while (0)
    for (int ks = ks0; ks < ks1; ++ks, row += row_words) {
        for (int r = 0; r < 16; ++r)
            for (int i = 0; i < N; ++i) xk[r][i] = xh[i][ks * 16 + r];
        const float* xkp = &xk[0][0];
#if defined(__GNUC__) || defined(__clang__)
        if constexpr (N >= 2) {
            asm volatile("" : "+r"(xkp) : : "memory");
        }
#endif
        int t = t0;
        if constexpr (N <= 2) {
            for (; t + 1 < t1; t += 2) {
                const uint32_t* wA = row + (size_t) t * 16;
                const uint32_t* wB = wA + 16;
                const uint32_t* pf = t + 16 < t1 || span == ld ? wA + 16 * 16
                                                               : row + row_words + (size_t) (t + 16 - span) * 16;
                _mm_prefetch((const char*) pf, _MM_HINT_NTA);
                _mm_prefetch((const char*) pf + 64, _MM_HINT_NTA);
                __m512 aA[N], aB[N];
                if (ks == ks0) {
                    for (int i = 0; i < N; ++i) {
                        aA[i] = _mm512_setzero_ps();
                        aB[i] = _mm512_setzero_ps();
                    }
                } else {
                    for (int i = 0; i < N; ++i) {
                        aA[i] = _mm512_loadu_ps(acc[i] + t * 16);
                        aB[i] = _mm512_loadu_ps(acc[i] + (t + 1) * 16);
                    }
                }
                const __m512i pA = _mm512_loadu_si512(wA);
                const __m512i pB = _mm512_loadu_si512(wB);
                const __m512i ixE = _mm512_load_si512(kIxE);
                const __m512i ixO = _mm512_load_si512(kIxO);
                const __m512i ixOr = _mm512_load_si512(kIxOr);
                const __m512i EA = _mm512_permutexvar_epi32(ixE, pA);
                const __m512i EB = _mm512_permutexvar_epi32(ixE, pB);
                const __m512i OA = _mm512_permutexvar_epi32(ixO, pA);
                const __m512i OB = _mm512_permutexvar_epi32(ixO, pB);
                const __m512i OrA = _mm512_permutexvar_epi32(ixOr, pA);
                const __m512i OrB = _mm512_permutexvar_epi32(ixOr, pB);
                EXL3_K4_STEP2(_mm512_and_si512(_mm512_shrdv_epi32(EA, OrA, sr30), low16),
                              _mm512_and_si512(_mm512_shrdv_epi32(EB, OrB, sr30), low16), 0);
                EXL3_K4_STEP2(_mm512_and_si512(_mm512_shrdv_epi32(EA, OrA, sr28), low16),
                              _mm512_and_si512(_mm512_shrdv_epi32(EB, OrB, sr28), low16), 1);
                EXL3_K4_STEP2(_mm512_and_si512(_mm512_srlv_epi32(EA, sr14), low16),
                              _mm512_and_si512(_mm512_srlv_epi32(EB, sr14), low16), 2);
                EXL3_K4_STEP2(_mm512_and_si512(_mm512_srlv_epi32(EA, sr12), low16),
                              _mm512_and_si512(_mm512_srlv_epi32(EB, sr12), low16), 3);
                EXL3_K4_STEP2(_mm512_and_si512(_mm512_shrdv_epi32(OA, EA, sr30), low16),
                              _mm512_and_si512(_mm512_shrdv_epi32(OB, EB, sr30), low16), 4);
                EXL3_K4_STEP2(_mm512_and_si512(_mm512_shrdv_epi32(OA, EA, sr28), low16),
                              _mm512_and_si512(_mm512_shrdv_epi32(OB, EB, sr28), low16), 5);
                EXL3_K4_STEP2(_mm512_and_si512(_mm512_srlv_epi32(OA, sr14), low16),
                              _mm512_and_si512(_mm512_srlv_epi32(OB, sr14), low16), 6);
                EXL3_K4_STEP2(_mm512_and_si512(_mm512_srlv_epi32(OA, sr12), low16),
                              _mm512_and_si512(_mm512_srlv_epi32(OB, sr12), low16), 7);
                EXL3_K4_STEP2(_mm512_and_si512(_mm512_shrdv_epi32(EA, OrA, sr26), low16),
                              _mm512_and_si512(_mm512_shrdv_epi32(EB, OrB, sr26), low16), 8);
                EXL3_K4_STEP2(_mm512_and_si512(_mm512_shrdv_epi32(EA, OrA, sr24), low16),
                              _mm512_and_si512(_mm512_shrdv_epi32(EB, OrB, sr24), low16), 9);
                EXL3_K4_STEP2(_mm512_and_si512(_mm512_srlv_epi32(EA, sr10), low16),
                              _mm512_and_si512(_mm512_srlv_epi32(EB, sr10), low16), 10);
                EXL3_K4_STEP2(_mm512_and_si512(_mm512_mask_srli_epi32(EA, 0x00FFu, EA, 8), low16),
                              _mm512_and_si512(_mm512_mask_srli_epi32(EB, 0x00FFu, EB, 8), low16), 11);
                EXL3_K4_STEP2(_mm512_and_si512(_mm512_shrdv_epi32(OA, EA, sr26), low16),
                              _mm512_and_si512(_mm512_shrdv_epi32(OB, EB, sr26), low16), 12);
                EXL3_K4_STEP2(_mm512_and_si512(_mm512_shrdv_epi32(OA, EA, sr24), low16),
                              _mm512_and_si512(_mm512_shrdv_epi32(OB, EB, sr24), low16), 13);
                EXL3_K4_STEP2(_mm512_and_si512(_mm512_srlv_epi32(OA, sr10), low16),
                              _mm512_and_si512(_mm512_srlv_epi32(OB, sr10), low16), 14);
                EXL3_K4_STEP2(_mm512_and_si512(_mm512_mask_srli_epi32(OA, 0x00FFu, OA, 8), low16),
                              _mm512_and_si512(_mm512_mask_srli_epi32(OB, 0x00FFu, OB, 8), low16), 15);
                for (int i = 0; i < N; ++i) {
                    _mm512_storeu_ps(acc[i] + t * 16, aA[i]);
                    _mm512_storeu_ps(acc[i] + (t + 1) * 16, aB[i]);
                }
            }
        }
        for (; t < t1; ++t) {
            const uint32_t* w = row + (size_t) t * 16;
            const uint32_t* pf = t + 16 < t1 || span == ld ? w + 16 * 16
                                                           : row + row_words + (size_t) (t + 16 - span) * 16;
            _mm_prefetch((const char*) pf, _MM_HINT_NTA);
            const __m512i p0 = _mm512_loadu_si512(w);
            const __m512i E = _mm512_permutexvar_epi32(_mm512_load_si512(kIxE), p0);
            const __m512i O = _mm512_permutexvar_epi32(_mm512_load_si512(kIxO), p0);
            const __m512i Or = _mm512_permutexvar_epi32(_mm512_load_si512(kIxOr), p0);
            __m512 a[N];
            if (ks == ks0) {
                for (int i = 0; i < N; ++i) a[i] = _mm512_setzero_ps();
            } else {
                for (int i = 0; i < N; ++i) a[i] = _mm512_loadu_ps(acc[i] + t * 16);
            }
            EXL3_K4_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(E, Or, sr30), low16), 0);
            EXL3_K4_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(E, Or, sr28), low16), 1);
            EXL3_K4_STEP1(_mm512_and_si512(_mm512_srlv_epi32(E, sr14), low16), 2);
            EXL3_K4_STEP1(_mm512_and_si512(_mm512_srlv_epi32(E, sr12), low16), 3);
            EXL3_K4_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(O, E, sr30), low16), 4);
            EXL3_K4_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(O, E, sr28), low16), 5);
            EXL3_K4_STEP1(_mm512_and_si512(_mm512_srlv_epi32(O, sr14), low16), 6);
            EXL3_K4_STEP1(_mm512_and_si512(_mm512_srlv_epi32(O, sr12), low16), 7);
            EXL3_K4_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(E, Or, sr26), low16), 8);
            EXL3_K4_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(E, Or, sr24), low16), 9);
            EXL3_K4_STEP1(_mm512_and_si512(_mm512_srlv_epi32(E, sr10), low16), 10);
            EXL3_K4_STEP1(_mm512_and_si512(_mm512_mask_srli_epi32(E, 0x00FFu, E, 8), low16), 11);
            EXL3_K4_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(O, E, sr26), low16), 12);
            EXL3_K4_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(O, E, sr24), low16), 13);
            EXL3_K4_STEP1(_mm512_and_si512(_mm512_srlv_epi32(O, sr10), low16), 14);
            EXL3_K4_STEP1(_mm512_and_si512(_mm512_mask_srli_epi32(O, 0x00FFu, O, 8), low16), 15);
            for (int i = 0; i < N; ++i) _mm512_storeu_ps(acc[i] + t * 16, a[i]);
        }
    }
#undef EXL3_K4_STEP1
#undef EXL3_K4_STEP2
}
}  // namespace vnni_k4

namespace vnni_k5 {
// Specialized K2=5 (2.5 bpw, W=20 words/tile): 5 vpermt2d + 1 vpermd + 4 blends replace 32 vpermt2d.
// Executes FMAs in exact r=0..15 order (bit-for-bit identical to scalar and generic VNNI).
alignas(64) static constexpr int32_t kIx0[16] = {0, 2, 5, 7, 10, 12, 15, 17, 0, 2, 5, 7, 10, 12, 15, 17};
alignas(64) static constexpr int32_t kIx1[16] = {0, 3, 5, 8, 10, 13, 15, 18, 0, 3, 5, 8, 10, 13, 15, 18};
alignas(64) static constexpr int32_t kIx2[16] = {1, 3, 6, 8, 11, 13, 16, 18, 1, 3, 6, 8, 11, 13, 16, 18};
alignas(64) static constexpr int32_t kIx3[16] = {1, 4, 6, 9, 11, 14, 16, 19, 1, 4, 6, 9, 11, 14, 16, 19};
alignas(64) static constexpr int32_t kIx4[16] = {2, 4, 7, 9, 12, 14, 17, 19, 2, 4, 7, 9, 12, 14, 17, 19};
alignas(64) static constexpr int32_t kIxr[16] = {7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6};
alignas(64) static constexpr int32_t kSr[16][16] = {
    {30, 14, 30, 14, 30, 14, 30, 14, 20, 4, 20, 4, 20, 4, 20, 4},
    {27, 11, 27, 11, 27, 11, 27, 11, 17, 1, 17, 1, 17, 1, 17, 1},
    {10, 26, 10, 26, 10, 26, 10, 26, 0, 16, 0, 16, 0, 16, 0, 16},
    {7, 23, 7, 23, 7, 23, 7, 23, 29, 13, 29, 13, 29, 13, 29, 13},
    {22, 6, 22, 6, 22, 6, 22, 6, 12, 28, 12, 28, 12, 28, 12, 28},
    {19, 3, 19, 3, 19, 3, 19, 3, 9, 25, 9, 25, 9, 25, 9, 25},
    {2, 18, 2, 18, 2, 18, 2, 18, 24, 8, 24, 8, 24, 8, 24, 8},
    {31, 15, 31, 15, 31, 15, 31, 15, 21, 5, 21, 5, 21, 5, 21, 5},
    {25, 9, 25, 9, 25, 9, 25, 9, 15, 31, 15, 31, 15, 31, 15, 31},
    {22, 6, 22, 6, 22, 6, 22, 6, 12, 28, 12, 28, 12, 28, 12, 28},
    {5, 21, 5, 21, 5, 21, 5, 21, 27, 11, 27, 11, 27, 11, 27, 11},
    {2, 18, 2, 18, 2, 18, 2, 18, 24, 8, 24, 8, 24, 8, 24, 8},
    {17, 1, 17, 1, 17, 1, 17, 1, 7, 23, 7, 23, 7, 23, 7, 23},
    {14, 30, 14, 30, 14, 30, 14, 30, 4, 20, 4, 20, 4, 20, 4, 20},
    {29, 13, 29, 13, 29, 13, 29, 13, 19, 3, 19, 3, 19, 3, 19, 3},
    {26, 10, 26, 10, 26, 10, 26, 10, 16, 0, 16, 0, 16, 0, 16, 0},
};

template <int N>
EXL3_AVX512_VBMI2 void rows_avx512_k5(const Exl3Part& m, const float* const* xh, int ks0, int ks1, int t0, int t1,
                                      float* const* acc) {
    const int ld = m.n / 16;
    const size_t row_words = (size_t) ld * 20;
    const __m512i mult = _mm512_set1_epi32((int) kMul1);
    const __m512i ones = _mm512_set1_epi8(1);
    const __m512i low16 = _mm512_set1_epi32(0xffff);
    const __m512i z = _mm512_setzero_si512();
    if (ks0 >= ks1) {
        for (int i = 0; i < N; ++i)
            for (int c = 16 * t0; c < 16 * t1; c += 16) _mm512_storeu_ps(acc[i] + c, _mm512_setzero_ps());
        return;
    }
    const int span = t1 - t0;
    const uint32_t* row = m.trellis + (size_t) ks0 * row_words;
    alignas(64) float xk[16][N];
#define EXL3_K5_STEP1(lo, hi, r) do { \
        const __m512i _st = _mm512_and_si512(_mm512_shrdv_epi32((lo), (hi), _mm512_load_si512(kSr[r])), low16); \
        const __m512 _f = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_mullo_epi32(_st, mult), ones)); \
        const float* _xr = xkp + (r) * N; \
        for (int _i = 0; _i < N; ++_i) a[_i] = _mm512_fmadd_ps(_f, _mm512_set1_ps(_xr[_i]), a[_i]); \
    } while (0)
#define EXL3_K5_STEP2(loA, hiA, loB, hiB, r) do { \
        const __m512i _sr = _mm512_load_si512(kSr[r]); \
        const __m512i _sA = _mm512_and_si512(_mm512_shrdv_epi32((loA), (hiA), _sr), low16); \
        const __m512i _sB = _mm512_and_si512(_mm512_shrdv_epi32((loB), (hiB), _sr), low16); \
        const __m512 _fA = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_mullo_epi32(_sA, mult), ones)); \
        const __m512 _fB = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_mullo_epi32(_sB, mult), ones)); \
        const float* _xr = xkp + (r) * N; \
        for (int _i = 0; _i < N; ++_i) { \
            const __m512 _xv = _mm512_set1_ps(_xr[_i]); \
            aA[_i] = _mm512_fmadd_ps(_fA, _xv, aA[_i]); \
            aB[_i] = _mm512_fmadd_ps(_fB, _xv, aB[_i]); \
        } \
    } while (0)
    for (int ks = ks0; ks < ks1; ++ks, row += row_words) {
        for (int r = 0; r < 16; ++r)
            for (int i = 0; i < N; ++i) xk[r][i] = xh[i][ks * 16 + r];
        const float* xkp = &xk[0][0];
#if defined(__GNUC__) || defined(__clang__)
        if constexpr (N >= 2) {
            asm volatile("" : "+r"(xkp) : : "memory");
        }
#endif
        int t = t0;
        if constexpr (N <= 2) {
            for (; t + 1 < t1; t += 2) {
                const uint32_t* wA = row + (size_t) t * 20;
                const uint32_t* wB = wA + 20;
                const uint32_t* pf = t + 16 < t1 || span == ld ? wA + 16 * 20
                                                               : row + row_words + (size_t) (t + 16 - span) * 20;
                _mm_prefetch((const char*) pf, _MM_HINT_NTA);
                _mm_prefetch((const char*) pf + 64, _MM_HINT_NTA);
                _mm_prefetch((const char*) pf + 128, _MM_HINT_NTA);
                __m512 aA[N], aB[N];
                if (ks == ks0) {
                    for (int i = 0; i < N; ++i) {
                        aA[i] = _mm512_setzero_ps();
                        aB[i] = _mm512_setzero_ps();
                    }
                } else {
                    for (int i = 0; i < N; ++i) {
                        aA[i] = _mm512_loadu_ps(acc[i] + t * 16);
                        aB[i] = _mm512_loadu_ps(acc[i] + (t + 1) * 16);
                    }
                }
                const __m512i pA0 = _mm512_loadu_si512(wA);
                const __m512i pA1 = _mm512_maskz_loadu_epi32((__mmask16) 0x000Fu, wA + 16);
                const __m512i pB0 = _mm512_loadu_si512(wB);
                const __m512i pB1 = _mm512_maskz_loadu_epi32((__mmask16) 0x000Fu, wB + 16);
                const __m512i ix0 = _mm512_load_si512(kIx0);
                const __m512i ix1 = _mm512_load_si512(kIx1);
                const __m512i ix2 = _mm512_load_si512(kIx2);
                const __m512i ix3 = _mm512_load_si512(kIx3);
                const __m512i ix4 = _mm512_load_si512(kIx4);
                const __m512i ixr = _mm512_load_si512(kIxr);
                const __m512i A0 = _mm512_permutex2var_epi32(pA0, ix0, pA1);
                const __m512i B0 = _mm512_permutex2var_epi32(pB0, ix0, pB1);
                const __m512i A1 = _mm512_permutex2var_epi32(pA0, ix1, pA1);
                const __m512i B1 = _mm512_permutex2var_epi32(pB0, ix1, pB1);
                const __m512i A2 = _mm512_permutex2var_epi32(pA0, ix2, pA1);
                const __m512i B2 = _mm512_permutex2var_epi32(pB0, ix2, pB1);
                const __m512i A3 = _mm512_permutex2var_epi32(pA0, ix3, pA1);
                const __m512i B3 = _mm512_permutex2var_epi32(pB0, ix3, pB1);
                const __m512i A4 = _mm512_permutex2var_epi32(pA0, ix4, pA1);
                const __m512i B4 = _mm512_permutex2var_epi32(pB0, ix4, pB1);
                const __m512i Aw = _mm512_permutexvar_epi32(ixr, A4);
                const __m512i Bw = _mm512_permutexvar_epi32(ixr, B4);
                EXL3_K5_STEP2(A0, Aw, B0, Bw, 0);
                EXL3_K5_STEP2(A0, Aw, B0, Bw, 1);
                EXL3_K5_STEP2(A1, A0, B1, B0, 2);
                {
                    const __m512i A12 = _mm512_mask_blend_epi32(0x00FFu, A2, A1);
                    const __m512i B12 = _mm512_mask_blend_epi32(0x00FFu, B2, B1);
                    EXL3_K5_STEP2(A12, A0, B12, B0, 3);
                }
                {
                    const __m512i A23 = _mm512_mask_blend_epi32(0x00FFu, A3, A2);
                    const __m512i B23 = _mm512_mask_blend_epi32(0x00FFu, B3, B2);
                    EXL3_K5_STEP2(A23, A1, B23, B1, 4);
                    EXL3_K5_STEP2(A23, A1, B23, B1, 5);
                }
                {
                    const __m512i A34 = _mm512_mask_blend_epi32(0x00FFu, A4, A3);
                    const __m512i B34 = _mm512_mask_blend_epi32(0x00FFu, B4, B3);
                    EXL3_K5_STEP2(A34, A2, B34, B2, 6);
                }
                EXL3_K5_STEP2(A4, A2, B4, B2, 7);
                {
                    const __m512i A01 = _mm512_mask_blend_epi32(0x00FFu, A1, A0);
                    const __m512i B01 = _mm512_mask_blend_epi32(0x00FFu, B1, B0);
                    EXL3_K5_STEP2(A01, Aw, B01, Bw, 8);
                    EXL3_K5_STEP2(A01, Aw, B01, Bw, 9);
                }
                {
                    const __m512i A12 = _mm512_mask_blend_epi32(0x00FFu, A2, A1);
                    const __m512i B12 = _mm512_mask_blend_epi32(0x00FFu, B2, B1);
                    EXL3_K5_STEP2(A12, A0, B12, B0, 10);
                    EXL3_K5_STEP2(A12, A0, B12, B0, 11);
                }
                {
                    const __m512i A23 = _mm512_mask_blend_epi32(0x00FFu, A3, A2);
                    const __m512i B23 = _mm512_mask_blend_epi32(0x00FFu, B3, B2);
                    EXL3_K5_STEP2(A23, A1, B23, B1, 12);
                }
                EXL3_K5_STEP2(A3, A1, B3, B1, 13);
                EXL3_K5_STEP2(A4, A2, B4, B2, 14);
                EXL3_K5_STEP2(A4, A2, B4, B2, 15);
                for (int i = 0; i < N; ++i) {
                    _mm512_storeu_ps(acc[i] + t * 16, aA[i]);
                    _mm512_storeu_ps(acc[i] + (t + 1) * 16, aB[i]);
                }
            }
        }
        for (; t < t1; ++t) {
            const uint32_t* w = row + (size_t) t * 20;
            const uint32_t* pf = t + 16 < t1 || span == ld ? w + 16 * 20
                                                           : row + row_words + (size_t) (t + 16 - span) * 20;
            _mm_prefetch((const char*) pf, _MM_HINT_NTA);
            _mm_prefetch((const char*) pf + 64, _MM_HINT_NTA);
            const __m512i p0 = _mm512_loadu_si512(w);
            const __m512i p1 = _mm512_maskz_loadu_epi32((__mmask16) 0x000Fu, w + 16);
            const __m512i V0 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx0), p1);
            const __m512i V1 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx1), p1);
            const __m512i V2 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx2), p1);
            const __m512i V3 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx3), p1);
            const __m512i V4 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx4), p1);
            const __m512i Vw = _mm512_permutexvar_epi32(_mm512_load_si512(kIxr), V4);
            const __m512i V01 = _mm512_mask_blend_epi32(0x00FFu, V1, V0);
            const __m512i V12 = _mm512_mask_blend_epi32(0x00FFu, V2, V1);
            const __m512i V23 = _mm512_mask_blend_epi32(0x00FFu, V3, V2);
            const __m512i V34 = _mm512_mask_blend_epi32(0x00FFu, V4, V3);
            __m512 a[N];
            if (ks == ks0) {
                for (int i = 0; i < N; ++i) a[i] = _mm512_setzero_ps();
            } else {
                for (int i = 0; i < N; ++i) a[i] = _mm512_loadu_ps(acc[i] + t * 16);
            }
            EXL3_K5_STEP1(V0, Vw, 0);
            EXL3_K5_STEP1(V0, Vw, 1);
            EXL3_K5_STEP1(V1, V0, 2);
            EXL3_K5_STEP1(V12, V0, 3);
            EXL3_K5_STEP1(V23, V1, 4);
            EXL3_K5_STEP1(V23, V1, 5);
            EXL3_K5_STEP1(V34, V2, 6);
            EXL3_K5_STEP1(V4, V2, 7);
            EXL3_K5_STEP1(V01, Vw, 8);
            EXL3_K5_STEP1(V01, Vw, 9);
            EXL3_K5_STEP1(V12, V0, 10);
            EXL3_K5_STEP1(V12, V0, 11);
            EXL3_K5_STEP1(V23, V1, 12);
            EXL3_K5_STEP1(V3, V1, 13);
            EXL3_K5_STEP1(V4, V2, 14);
            EXL3_K5_STEP1(V4, V2, 15);
            for (int i = 0; i < N; ++i) _mm512_storeu_ps(acc[i] + t * 16, a[i]);
        }
    }
#undef EXL3_K5_STEP1
#undef EXL3_K5_STEP2
}
}  // namespace vnni_k5

namespace vnni_k6 {
// Specialized K2=6 (3.0 bpw, W=24 words/tile): 3 vpermt2d + 1 vpermd + 3 blends replace 32 vpermt2d.
// Executes FMAs in exact r=0..15 order (bit-for-bit identical to scalar and generic VNNI).
alignas(64) static constexpr int32_t kIx0[16] = {0, 3, 6, 9, 12, 15, 18, 21, 0, 3, 6, 9, 12, 15, 18, 21};
alignas(64) static constexpr int32_t kIx1[16] = {1, 4, 7, 10, 13, 16, 19, 22, 1, 4, 7, 10, 13, 16, 19, 22};
alignas(64) static constexpr int32_t kIx2[16] = {2, 5, 8, 11, 14, 17, 20, 23, 2, 5, 8, 11, 14, 17, 20, 23};
alignas(64) static constexpr int32_t kIxr[16] = {7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6};
alignas(64) static constexpr int32_t kSr[16][16] = {
    {29, 29, 29, 29, 29, 29, 29, 29, 17, 17, 17, 17, 17, 17, 17, 17},
    {26, 26, 26, 26, 26, 26, 26, 26, 14, 14, 14, 14, 14, 14, 14, 14},
    {5, 5, 5, 5, 5, 5, 5, 5, 25, 25, 25, 25, 25, 25, 25, 25},
    {2, 2, 2, 2, 2, 2, 2, 2, 22, 22, 22, 22, 22, 22, 22, 22},
    {13, 13, 13, 13, 13, 13, 13, 13, 1, 1, 1, 1, 1, 1, 1, 1},
    {10, 10, 10, 10, 10, 10, 10, 10, 30, 30, 30, 30, 30, 30, 30, 30},
    {21, 21, 21, 21, 21, 21, 21, 21, 9, 9, 9, 9, 9, 9, 9, 9},
    {18, 18, 18, 18, 18, 18, 18, 18, 6, 6, 6, 6, 6, 6, 6, 6},
    {23, 23, 23, 23, 23, 23, 23, 23, 11, 11, 11, 11, 11, 11, 11, 11},
    {20, 20, 20, 20, 20, 20, 20, 20, 8, 8, 8, 8, 8, 8, 8, 8},
    {31, 31, 31, 31, 31, 31, 31, 31, 19, 19, 19, 19, 19, 19, 19, 19},
    {28, 28, 28, 28, 28, 28, 28, 28, 16, 16, 16, 16, 16, 16, 16, 16},
    {7, 7, 7, 7, 7, 7, 7, 7, 27, 27, 27, 27, 27, 27, 27, 27},
    {4, 4, 4, 4, 4, 4, 4, 4, 24, 24, 24, 24, 24, 24, 24, 24},
    {15, 15, 15, 15, 15, 15, 15, 15, 3, 3, 3, 3, 3, 3, 3, 3},
    {12, 12, 12, 12, 12, 12, 12, 12, 0, 0, 0, 0, 0, 0, 0, 0},
};

template <int N>
EXL3_AVX512_VBMI2 void rows_avx512_k6(const Exl3Part& m, const float* const* xh, int ks0, int ks1, int t0, int t1,
                                      float* const* acc) {
    const int ld = m.n / 16;
    const size_t row_words = (size_t) ld * 24;
    const __m512i mult = _mm512_set1_epi32((int) kMul1);
    const __m512i ones = _mm512_set1_epi8(1);
    const __m512i low16 = _mm512_set1_epi32(0xffff);
    const __m512i z = _mm512_setzero_si512();
    if (ks0 >= ks1) {
        for (int i = 0; i < N; ++i)
            for (int c = 16 * t0; c < 16 * t1; c += 16) _mm512_storeu_ps(acc[i] + c, _mm512_setzero_ps());
        return;
    }
    const int span = t1 - t0;
    const uint32_t* row = m.trellis + (size_t) ks0 * row_words;
    alignas(64) float xk[16][N];
#define EXL3_K6_STEP1(lo, hi, r) do { \
        const __m512i _st = _mm512_and_si512(_mm512_shrdv_epi32((lo), (hi), _mm512_load_si512(kSr[r])), low16); \
        const __m512 _f = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_mullo_epi32(_st, mult), ones)); \
        const float* _xr = xkp + (r) * N; \
        for (int _i = 0; _i < N; ++_i) a[_i] = _mm512_fmadd_ps(_f, _mm512_set1_ps(_xr[_i]), a[_i]); \
    } while (0)
#define EXL3_K6_STEP1_SRL(lo, r) do { \
        const __m512i _st = _mm512_and_si512(_mm512_srlv_epi32((lo), _mm512_load_si512(kSr[r])), low16); \
        const __m512 _f = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_mullo_epi32(_st, mult), ones)); \
        const float* _xr = xkp + (r) * N; \
        for (int _i = 0; _i < N; ++_i) a[_i] = _mm512_fmadd_ps(_f, _mm512_set1_ps(_xr[_i]), a[_i]); \
    } while (0)
#define EXL3_K6_STEP2(loA, hiA, loB, hiB, r) do { \
        const __m512i _sr = _mm512_load_si512(kSr[r]); \
        const __m512i _sA = _mm512_and_si512(_mm512_shrdv_epi32((loA), (hiA), _sr), low16); \
        const __m512i _sB = _mm512_and_si512(_mm512_shrdv_epi32((loB), (hiB), _sr), low16); \
        const __m512 _fA = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_mullo_epi32(_sA, mult), ones)); \
        const __m512 _fB = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_mullo_epi32(_sB, mult), ones)); \
        const float* _xr = xkp + (r) * N; \
        for (int _i = 0; _i < N; ++_i) { \
            const __m512 _xv = _mm512_set1_ps(_xr[_i]); \
            aA[_i] = _mm512_fmadd_ps(_fA, _xv, aA[_i]); \
            aB[_i] = _mm512_fmadd_ps(_fB, _xv, aB[_i]); \
        } \
    } while (0)
#define EXL3_K6_STEP2_SRL(loA, loB, r) do { \
        const __m512i _sr = _mm512_load_si512(kSr[r]); \
        const __m512i _sA = _mm512_and_si512(_mm512_srlv_epi32((loA), _sr), low16); \
        const __m512i _sB = _mm512_and_si512(_mm512_srlv_epi32((loB), _sr), low16); \
        const __m512 _fA = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_mullo_epi32(_sA, mult), ones)); \
        const __m512 _fB = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_mullo_epi32(_sB, mult), ones)); \
        const float* _xr = xkp + (r) * N; \
        for (int _i = 0; _i < N; ++_i) { \
            const __m512 _xv = _mm512_set1_ps(_xr[_i]); \
            aA[_i] = _mm512_fmadd_ps(_fA, _xv, aA[_i]); \
            aB[_i] = _mm512_fmadd_ps(_fB, _xv, aB[_i]); \
        } \
    } while (0)
    const __m512i ix0 = _mm512_load_si512(kIx0);
    const __m512i ix1 = _mm512_load_si512(kIx1);
    const __m512i ix2 = _mm512_load_si512(kIx2);
    const __m512i ixr = _mm512_load_si512(kIxr);
    for (int ks = ks0; ks < ks1; ++ks, row += row_words) {
        for (int r = 0; r < 16; ++r)
            for (int i = 0; i < N; ++i) xk[r][i] = xh[i][ks * 16 + r];
        const float* xkp = &xk[0][0];
#if defined(__GNUC__) || defined(__clang__)
        if constexpr (N >= 2) {
            asm volatile("" : "+r"(xkp) : : "memory");
        }
#endif
#define EXL3_SHRD_PAIR(lo, hi, sL, sH) \
    _mm512_mask_blend_epi32(0xFF00u, _mm512_shrdi_epi32((lo), (hi), (sL)), _mm512_shrdi_epi32((lo), (hi), (sH)))
#define EXL3_SRL_PAIR(lo, sL, sH) \
    _mm512_mask_blend_epi32(0xFF00u, _mm512_srli_epi32((lo), (sL)), _mm512_srli_epi32((lo), (sH)))
        int t = t0;
        if constexpr (N == 1) {
            for (; t + 1 < t1; t += 2) {
                const uint32_t* wA = row + (size_t) t * 24;
                const uint32_t* wB = wA + 24;
                const uint32_t* pf = t + 8 < t1 ? wA + 8 * 24
                                   : ks + 1 < ks1 ? (span == ld ? wA + 8 * 24
                                                                : row + row_words + (size_t) (t + 8 - span) * 24)
                                   : nullptr;
                if (pf != nullptr) {
                    _mm_prefetch((const char*) pf, _MM_HINT_NTA);
                    _mm_prefetch((const char*) pf + 64, _MM_HINT_NTA);
                    _mm_prefetch((const char*) pf + 128, _MM_HINT_NTA);
                }
                __m512 aA0 = ks == ks0 ? _mm512_setzero_ps() : _mm512_loadu_ps(acc[0] + t * 16);
                __m512 aB0 = ks == ks0 ? _mm512_setzero_ps() : _mm512_loadu_ps(acc[0] + (t + 1) * 16);
                const __m512i pA0 = _mm512_loadu_si512(wA);
                const __m512i pA1 = _mm512_maskz_loadu_epi32((__mmask16) 0x00FFu, wA + 16);
                const __m512i pB0 = _mm512_loadu_si512(wB);
                const __m512i pB1 = _mm512_maskz_loadu_epi32((__mmask16) 0x00FFu, wB + 16);
                const __m512i A0 = _mm512_permutex2var_epi32(pA0, ix0, pA1);
                const __m512i B0 = _mm512_permutex2var_epi32(pB0, ix0, pB1);
                const __m512i A1 = _mm512_permutex2var_epi32(pA0, ix1, pA1);
                const __m512i B1 = _mm512_permutex2var_epi32(pB0, ix1, pB1);
                const __m512i A2 = _mm512_permutex2var_epi32(pA0, ix2, pA1);
                const __m512i B2 = _mm512_permutex2var_epi32(pB0, ix2, pB1);
                const __m512i Aw = _mm512_permutexvar_epi32(ixr, A2);
                const __m512i Bw = _mm512_permutexvar_epi32(ixr, B2);
                const __m512i A0w = _mm512_mask_blend_epi32(0x00FFu, A0, Aw);
                const __m512i B0w = _mm512_mask_blend_epi32(0x00FFu, B0, Bw);
                const __m512i A10 = _mm512_mask_blend_epi32(0x00FFu, A1, A0);
                const __m512i B10 = _mm512_mask_blend_epi32(0x00FFu, B1, B0);
                const __m512i A21 = _mm512_mask_blend_epi32(0x00FFu, A2, A1);
                const __m512i B21 = _mm512_mask_blend_epi32(0x00FFu, B2, B1);
#define EXL3_K6_IMM2(loA, hiA, loB, hiB, sL, sH, r) do { \
        const __m512i _sA = _mm512_and_si512(EXL3_SHRD_PAIR((loA), (hiA), sL, sH), low16); \
        const __m512i _sB = _mm512_and_si512(EXL3_SHRD_PAIR((loB), (hiB), sL, sH), low16); \
        const __m512 _fA = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_mullo_epi32(_sA, mult), ones)); \
        const __m512 _fB = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_mullo_epi32(_sB, mult), ones)); \
        const __m512 _xv = _mm512_set1_ps(xkp[(r)]); \
        aA0 = _mm512_fmadd_ps(_fA, _xv, aA0); \
        aB0 = _mm512_fmadd_ps(_fB, _xv, aB0); \
    } while (0)
#define EXL3_K6_IMM2S(loA, loB, sL, sH, r) do { \
        const __m512i _sA = _mm512_and_si512(EXL3_SRL_PAIR((loA), sL, sH), low16); \
        const __m512i _sB = _mm512_and_si512(EXL3_SRL_PAIR((loB), sL, sH), low16); \
        const __m512 _fA = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_mullo_epi32(_sA, mult), ones)); \
        const __m512 _fB = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_mullo_epi32(_sB, mult), ones)); \
        const __m512 _xv = _mm512_set1_ps(xkp[(r)]); \
        aA0 = _mm512_fmadd_ps(_fA, _xv, aA0); \
        aB0 = _mm512_fmadd_ps(_fB, _xv, aB0); \
    } while (0)
                EXL3_K6_IMM2(A0, Aw, B0, Bw, 29, 17, 0);
                EXL3_K6_IMM2(A0, A0w, B0, B0w, 26, 14, 1);
                EXL3_K6_IMM2(A10, A0, B10, B0, 5, 25, 2);
                EXL3_K6_IMM2(A10, A0, B10, B0, 2, 22, 3);
                EXL3_K6_IMM2S(A1, B1, 13, 1, 4);
                EXL3_K6_IMM2(A21, A1, B21, B1, 10, 30, 5);
                EXL3_K6_IMM2(A2, A21, B2, B21, 21, 9, 6);
                EXL3_K6_IMM2(A2, A21, B2, B21, 18, 6, 7);
                EXL3_K6_IMM2(A0, A0w, B0, B0w, 23, 11, 8);
                EXL3_K6_IMM2(A0, A0w, B0, B0w, 20, 8, 9);
                EXL3_K6_IMM2(A1, A0, B1, B0, 31, 19, 10);
                EXL3_K6_IMM2(A1, A10, B1, B10, 28, 16, 11);
                EXL3_K6_IMM2(A21, A1, B21, B1, 7, 27, 12);
                EXL3_K6_IMM2(A21, A1, B21, B1, 4, 24, 13);
                EXL3_K6_IMM2S(A2, B2, 15, 3, 14);
                EXL3_K6_IMM2S(A2, B2, 12, 0, 15);
#undef EXL3_K6_IMM2
#undef EXL3_K6_IMM2S
                _mm512_storeu_ps(acc[0] + t * 16, aA0);
                _mm512_storeu_ps(acc[0] + (t + 1) * 16, aB0);
            }
        } else if constexpr (N == 3) {
            for (; t + 1 < t1; t += 2) {
                const uint32_t* wA = row + (size_t) t * 24;
                const uint32_t* wB = wA + 24;
                const uint32_t* pf = t + 8 < t1 ? wA + 8 * 24
                                   : ks + 1 < ks1 ? (span == ld ? wA + 8 * 24
                                                                : row + row_words + (size_t) (t + 8 - span) * 24)
                                   : nullptr;
                if (pf != nullptr) {
                    _mm_prefetch((const char*) pf, _MM_HINT_NTA);
                    _mm_prefetch((const char*) pf + 64, _MM_HINT_NTA);
                    _mm_prefetch((const char*) pf + 128, _MM_HINT_NTA);
                }
                __m512 aA[N], aB[N];
                if (ks == ks0) {
                    for (int i = 0; i < N; ++i) {
                        aA[i] = _mm512_setzero_ps();
                        aB[i] = _mm512_setzero_ps();
                    }
                } else {
                    for (int i = 0; i < N; ++i) {
                        aA[i] = _mm512_loadu_ps(acc[i] + t * 16);
                        aB[i] = _mm512_loadu_ps(acc[i] + (t + 1) * 16);
                    }
                }
                const __m512i pA0 = _mm512_loadu_si512(wA);
                const __m512i pA1 = _mm512_maskz_loadu_epi32((__mmask16) 0x00FFu, wA + 16);
                const __m512i pB0 = _mm512_loadu_si512(wB);
                const __m512i pB1 = _mm512_maskz_loadu_epi32((__mmask16) 0x00FFu, wB + 16);
                const __m512i A0 = _mm512_permutex2var_epi32(pA0, ix0, pA1);
                const __m512i B0 = _mm512_permutex2var_epi32(pB0, ix0, pB1);
                const __m512i A1 = _mm512_permutex2var_epi32(pA0, ix1, pA1);
                const __m512i B1 = _mm512_permutex2var_epi32(pB0, ix1, pB1);
                const __m512i A2 = _mm512_permutex2var_epi32(pA0, ix2, pA1);
                const __m512i B2 = _mm512_permutex2var_epi32(pB0, ix2, pB1);
                const __m512i Aw = _mm512_permutexvar_epi32(ixr, A2);
                const __m512i Bw = _mm512_permutexvar_epi32(ixr, B2);
                const __m512i A0w = _mm512_mask_blend_epi32(0x00FFu, A0, Aw);
                const __m512i B0w = _mm512_mask_blend_epi32(0x00FFu, B0, Bw);
                const __m512i A10 = _mm512_mask_blend_epi32(0x00FFu, A1, A0);
                const __m512i B10 = _mm512_mask_blend_epi32(0x00FFu, B1, B0);
                const __m512i A21 = _mm512_mask_blend_epi32(0x00FFu, A2, A1);
                const __m512i B21 = _mm512_mask_blend_epi32(0x00FFu, B2, B1);
                EXL3_K6_STEP2(A0, Aw, B0, Bw, 0);
                EXL3_K6_STEP2(A0, A0w, B0, B0w, 1);
                EXL3_K6_STEP2(A10, A0, B10, B0, 2);
                EXL3_K6_STEP2(A10, A0, B10, B0, 3);
                EXL3_K6_STEP2_SRL(A1, B1, 4);
                EXL3_K6_STEP2(A21, A1, B21, B1, 5);
                EXL3_K6_STEP2(A2, A21, B2, B21, 6);
                EXL3_K6_STEP2(A2, A21, B2, B21, 7);
                EXL3_K6_STEP2(A0, A0w, B0, B0w, 8);
                EXL3_K6_STEP2(A0, A0w, B0, B0w, 9);
                EXL3_K6_STEP2(A1, A0, B1, B0, 10);
                EXL3_K6_STEP2(A1, A10, B1, B10, 11);
                EXL3_K6_STEP2(A21, A1, B21, B1, 12);
                EXL3_K6_STEP2(A21, A1, B21, B1, 13);
                EXL3_K6_STEP2_SRL(A2, B2, 14);
                EXL3_K6_STEP2_SRL(A2, B2, 15);
                for (int i = 0; i < N; ++i) {
                    _mm512_storeu_ps(acc[i] + t * 16, aA[i]);
                    _mm512_storeu_ps(acc[i] + (t + 1) * 16, aB[i]);
                }
            }
        }
        for (; t < t1; ++t) {
            const uint32_t* w = row + (size_t) t * 24;
            const uint32_t* pf = t + 8 < t1 ? w + 8 * 24
                               : ks + 1 < ks1 ? (span == ld ? w + 8 * 24
                                                            : row + row_words + (size_t) (t + 8 - span) * 24)
                               : nullptr;
            if (pf != nullptr) {
                _mm_prefetch((const char*) pf, _MM_HINT_NTA);
                _mm_prefetch((const char*) pf + 64, _MM_HINT_NTA);
            }
            const __m512i p0 = _mm512_loadu_si512(w);
            const __m512i p1 = _mm512_maskz_loadu_epi32((__mmask16) 0x00FFu, w + 16);
            const __m512i V0 = _mm512_permutex2var_epi32(p0, ix0, p1);
            const __m512i V1 = _mm512_permutex2var_epi32(p0, ix1, p1);
            const __m512i V2 = _mm512_permutex2var_epi32(p0, ix2, p1);
            const __m512i Vw = _mm512_permutexvar_epi32(ixr, V2);
            const __m512i V0w = _mm512_mask_blend_epi32(0x00FFu, V0, Vw);
            const __m512i V10 = _mm512_mask_blend_epi32(0x00FFu, V1, V0);
            const __m512i V21 = _mm512_mask_blend_epi32(0x00FFu, V2, V1);
            __m512 a[N];
            if (ks == ks0) {
                for (int i = 0; i < N; ++i) a[i] = _mm512_setzero_ps();
            } else {
                for (int i = 0; i < N; ++i) a[i] = _mm512_loadu_ps(acc[i] + t * 16);
            }
            if constexpr (N == 2 || N == 4) {
#define EXL3_K6_IMM1(lo, hi, sL, sH, r) do { \
        const __m512i _st = _mm512_and_si512(EXL3_SHRD_PAIR((lo), (hi), sL, sH), low16); \
        const __m512 _f = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_mullo_epi32(_st, mult), ones)); \
        const float* _xr = xkp + (r) * N; \
        for (int _i = 0; _i < N; ++_i) a[_i] = _mm512_fmadd_ps(_f, _mm512_set1_ps(_xr[_i]), a[_i]); \
    } while (0)
#define EXL3_K6_IMM1S(lo, sL, sH, r) do { \
        const __m512i _st = _mm512_and_si512(EXL3_SRL_PAIR((lo), sL, sH), low16); \
        const __m512 _f = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_mullo_epi32(_st, mult), ones)); \
        const float* _xr = xkp + (r) * N; \
        for (int _i = 0; _i < N; ++_i) a[_i] = _mm512_fmadd_ps(_f, _mm512_set1_ps(_xr[_i]), a[_i]); \
    } while (0)
                EXL3_K6_IMM1(V0, Vw, 29, 17, 0);
                EXL3_K6_IMM1(V0, V0w, 26, 14, 1);
                EXL3_K6_IMM1(V10, V0, 5, 25, 2);
                EXL3_K6_IMM1(V10, V0, 2, 22, 3);
                EXL3_K6_IMM1S(V1, 13, 1, 4);
                EXL3_K6_IMM1(V21, V1, 10, 30, 5);
                EXL3_K6_IMM1(V2, V21, 21, 9, 6);
                EXL3_K6_IMM1(V2, V21, 18, 6, 7);
                EXL3_K6_IMM1(V0, V0w, 23, 11, 8);
                EXL3_K6_IMM1(V0, V0w, 20, 8, 9);
                EXL3_K6_IMM1(V1, V0, 31, 19, 10);
                EXL3_K6_IMM1(V1, V10, 28, 16, 11);
                EXL3_K6_IMM1(V21, V1, 7, 27, 12);
                EXL3_K6_IMM1(V21, V1, 4, 24, 13);
                EXL3_K6_IMM1S(V2, 15, 3, 14);
                EXL3_K6_IMM1S(V2, 12, 0, 15);
#undef EXL3_K6_IMM1
#undef EXL3_K6_IMM1S
            } else {
                EXL3_K6_STEP1(V0, Vw, 0);
                EXL3_K6_STEP1(V0, V0w, 1);
                EXL3_K6_STEP1(V10, V0, 2);
                EXL3_K6_STEP1(V10, V0, 3);
                EXL3_K6_STEP1_SRL(V1, 4);
                EXL3_K6_STEP1(V21, V1, 5);
                EXL3_K6_STEP1(V2, V21, 6);
                EXL3_K6_STEP1(V2, V21, 7);
                EXL3_K6_STEP1(V0, V0w, 8);
                EXL3_K6_STEP1(V0, V0w, 9);
                EXL3_K6_STEP1(V1, V0, 10);
                EXL3_K6_STEP1(V1, V10, 11);
                EXL3_K6_STEP1(V21, V1, 12);
                EXL3_K6_STEP1(V21, V1, 13);
                EXL3_K6_STEP1_SRL(V2, 14);
                EXL3_K6_STEP1_SRL(V2, 15);
            }
            for (int i = 0; i < N; ++i) _mm512_storeu_ps(acc[i] + t * 16, a[i]);
        }
#undef EXL3_SHRD_PAIR
#undef EXL3_SRL_PAIR
    }
#undef EXL3_K6_STEP1
#undef EXL3_K6_STEP1_SRL
#undef EXL3_K6_STEP2
#undef EXL3_K6_STEP2_SRL
}
}  // namespace vnni_k6

}  // namespace

void exl3_cpu_rows_vbmi2_k4(const Exl3Part& m, const float* const* xh, int n, int ks0, int ks1, int t0, int t1,
                            float* const* acc) {
    switch (n) {
        case 1: vnni_k4::rows_avx512_k4<1>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 2: vnni_k4::rows_avx512_k4<2>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 3: vnni_k4::rows_avx512_k4<3>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 4: vnni_k4::rows_avx512_k4<4>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 5: vnni_k4::rows_avx512_k4<5>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 6: vnni_k4::rows_avx512_k4<6>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 7: vnni_k4::rows_avx512_k4<7>(m, xh, ks0, ks1, t0, t1, acc); return;
        default: vnni_k4::rows_avx512_k4<8>(m, xh, ks0, ks1, t0, t1, acc); return;
    }
}

void exl3_cpu_rows_vbmi2_k5(const Exl3Part& m, const float* const* xh, int n, int ks0, int ks1, int t0, int t1,
                            float* const* acc) {
    switch (n) {
        case 1: vnni_k5::rows_avx512_k5<1>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 2: vnni_k5::rows_avx512_k5<2>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 3: vnni_k5::rows_avx512_k5<3>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 4: vnni_k5::rows_avx512_k5<4>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 5: vnni_k5::rows_avx512_k5<5>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 6: vnni_k5::rows_avx512_k5<6>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 7: vnni_k5::rows_avx512_k5<7>(m, xh, ks0, ks1, t0, t1, acc); return;
        default: vnni_k5::rows_avx512_k5<8>(m, xh, ks0, ks1, t0, t1, acc); return;
    }
}

void exl3_cpu_rows_vbmi2_k6(const Exl3Part& m, const float* const* xh, int n, int ks0, int ks1, int t0, int t1,
                            float* const* acc) {
    switch (n) {
        case 1: vnni_k6::rows_avx512_k6<1>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 2: vnni_k6::rows_avx512_k6<2>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 3: vnni_k6::rows_avx512_k6<3>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 4: vnni_k6::rows_avx512_k6<4>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 5: vnni_k6::rows_avx512_k6<5>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 6: vnni_k6::rows_avx512_k6<6>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 7: vnni_k6::rows_avx512_k6<7>(m, xh, ks0, ks1, t0, t1, acc); return;
        default: vnni_k6::rows_avx512_k6<8>(m, xh, ks0, ks1, t0, t1, acc); return;
    }
}

void exl3_cpu_rows_vbmi2_k8(const Exl3Part& m, const float* const* xh, int n, int ks0, int ks1, int t0, int t1,
                            float* const* acc) {
    switch (n) {
        case 1: vnni_k8::rows_avx512_k8<1>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 2: vnni_k8::rows_avx512_k8<2>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 3: vnni_k8::rows_avx512_k8<3>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 4: vnni_k8::rows_avx512_k8<4>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 5: vnni_k8::rows_avx512_k8<5>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 6: vnni_k8::rows_avx512_k8<6>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 7: vnni_k8::rows_avx512_k8<7>(m, xh, ks0, ks1, t0, t1, acc); return;
        default: vnni_k8::rows_avx512_k8<8>(m, xh, ks0, ks1, t0, t1, acc); return;
    }
}
#endif

}  // namespace detail
}  // namespace maya::kernels::cpu
