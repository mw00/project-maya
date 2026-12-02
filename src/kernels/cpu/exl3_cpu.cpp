// src/kernels/cpu/exl3_cpu.cpp - EXL3 routed experts on the CPU (see include/maya/kernels/cpu/exl3_cpu.hpp).
//
// The vector kernels follow exllamav3's CPU expert kernel (MIT, turboderp - exllamav3_ext/cpu/moe_mul1.cpp, its
// AVX-512 BW and AVX2 tiers): a tile row's 16 states come out of the tile's words with cross-lane permutes and a
// per-lane funnel shift from compile-time tables, the codebook product's bytes are added with vpmaddubsw against ones
// and vpmaddwd against ones.  Unlike there, the activations stay F32 (no int8 rows) and the affine offset is the
// device's FP16 constant, so the CPU lane computes what the device kernels compute up to the FP16 rounding of each
// weight.  The AVX-512 and AVX2 tiers do the same FMAs in the same order: they give the same bits (the bands,
// the split-K pieces, the GEMM's sums and the vectorised transforms alike).
#include "maya/kernels/cpu/exl3_cpu.hpp"

#include "maya/kernels/cpu/expert_layout.hpp"
#include "maya/kernels/f16_bits.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#define EXL3_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

#if defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

#if defined(EXL3_X86) && (defined(__GNUC__) || defined(__clang__))
#define EXL3_AVX512 __attribute__((target("avx512f,avx512bw,fma")))
#define EXL3_AVX512_VNNI __attribute__((target("avx512f,avx512bw,avx512vnni,fma")))
#define EXL3_AVX512_VBMI2 __attribute__((target("avx512f,avx512bw,avx512vnni,avx512vbmi2,fma")))
#define EXL3_AVX2 __attribute__((target("avx2,fma,f16c")))
#define EXL3_AVX2_INLINE __attribute__((target("avx2,fma,f16c"), always_inline)) inline
#elif defined(_MSC_VER)
#define EXL3_AVX512
#define EXL3_AVX512_VNNI
#define EXL3_AVX512_VBMI2
#define EXL3_AVX2
#define EXL3_AVX2_INLINE __forceinline
#else
#define EXL3_AVX512
#define EXL3_AVX512_VNNI
#define EXL3_AVX512_VBMI2
#define EXL3_AVX2
#define EXL3_AVX2_INLINE inline
#endif

#if defined(EXL3_X86) && defined(__linux__) && !defined(_MSC_VER) && \
    (defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 11))
#define EXL3_AMX_COMPILED 1
#define EXL3_AVX512_AMX \
    __attribute__((target("avx512f,avx512bw,avx512vnni,avx512vbmi2,avx512bf16,amx-tile,amx-bf16,fma")))
#endif

namespace maya::kernels::cpu {
namespace {

constexpr uint32_t kMul1 = 0x83DCD12Du;

float k_inv() { return f32_from_f16(0x1eee); }
float k_zero() { return 1024.0f * f32_from_f16(0x1eee) + f32_from_f16(0xc931); }   // w = s * k_inv + k_zero

// the 128-point Sylvester transform over sqrt(128), in place
void had128(float* v) {
    for (int h = 1; h < 128; h <<= 1)
        for (int i = 0; i < 128; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const float a = v[j], b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
    const float s = 0.088388347648f;
    for (int i = 0; i < 128; ++i) v[i] *= s;
}

// step p of a tile: row (p/8 % 4) * 2 + (p & 1) + 8 (p/2 & 1), column p/32 + 8 (p/4 & 1); inv[row * 16 + col] = p
constexpr std::array<uint16_t, 256> make_inv() {
    std::array<uint16_t, 256> inv{};
    for (int p = 0; p < 256; ++p) {
        const int lane = p >> 3, j = p & 7;
        const int r = (lane & 3) * 2 + (j & 1) + 8 * ((j >> 1) & 1);
        const int c = (lane >> 2) + 8 * (j >> 2);
        inv[(size_t) (r * 16 + c)] = (uint16_t) p;
    }
    return inv;
}

// The bitrate is K2 = 2 K throughout (Exl3Part::k2): a tile is W = 4 K2 words, step p's window ends at bit
// S(p) = floor((p + 1) K2 / 2) of the tile's ring of 128 K2 bits - (p + 1) K for an integer K, alternating KA- and
// (KA + 1)-bit steps for exllamav3 1.6's half-integer K = KA + 0.5.  One ring on, so a window never starts below 0.
constexpr int win_end(int p, int K2) { return ((p + 1) * K2) / 2 + 128 * K2; }

// a tile row's 16 states: column c's 16-bit window ends at bit b1 = win_end(p) of the tile's MSB-first stream;
// its words i0 (the window's first bit) and i1 (its last), and the right shift of (w[i0] : w[i1]) that aligns it
template <int K2>
struct RowTab {
    int32_t i0[16][16] = {}, i1[16][16] = {}, sr[16][16] = {}, sl[16][16] = {};
    uint16_t hi0[16] = {}, hi1[16] = {};   // columns whose word is in the second register pair (>= 32)
};
template <int K2>
constexpr RowTab<K2> make_rowtab() {
    RowTab<K2> t{};
    constexpr int W = 4 * K2;
    const auto inv = make_inv();
    for (int r = 0; r < 16; ++r)
        for (int c = 0; c < 16; ++c) {
            const int p = inv[(size_t) (r * 16 + c)];
            const int b1 = win_end(p, K2);
            const int w1 = ((b1 - 1) >> 5) % W, w0 = ((b1 - 16) >> 5) % W;
            const int sh = (((b1 - 1) >> 5) + 1) * 32 - b1;
            t.i0[r][c] = w0;
            t.i1[r][c] = w1;
            t.sr[r][c] = sh;
            t.sl[r][c] = 32 - sh;   // a shift by 32 clears the lane: a window inside one word
            if (w0 >= 32) t.hi0[r] = (uint16_t) (t.hi0[r] | (1u << c));
            if (w1 >= 32) t.hi1[r] = (uint16_t) (t.hi1[r] | (1u << c));
        }
    return t;
}

// ---------------------------------------------------------------- scalar
template <int K2>
void band_scalar(const Exl3Part& m, const float* xh, int tc0, int ks0, int ks1, float* acc /* 128 */) {
    constexpr int W = 4 * K2;
    static constexpr RowTab<K2> T = make_rowtab<K2>();
    const int ld = m.n / 16;
    for (int i = 0; i < 128; ++i) acc[i] = 0.0f;
    for (int ks = ks0; ks < ks1; ++ks)
        for (int t = 0; t < 8; ++t) {
            const uint32_t* w = m.trellis + ((size_t) ks * ld + tc0 + t) * W;
            for (int r = 0; r < 16; ++r) {
                const float xv = xh[ks * 16 + r];
                for (int c = 0; c < 16; ++c) {
                    const uint64_t a = w[T.i0[r][c]], b = w[T.i1[r][c]];
                    const uint32_t st = (uint32_t) (((a << 32) | b) >> T.sr[r][c]) & 0xffffu;
                    const uint32_t x = st * kMul1;
                    const int s = (int) ((x & 0xffu) + ((x >> 8) & 0xffu) + ((x >> 16) & 0xffu) + (x >> 24));
                    acc[t * 16 + c] += (float) s * xv;
                }
            }
        }
}

// ---------------------------------------------------------------- AVX-512
#if defined(EXL3_X86)
constexpr int kGemmK = 256;

#define EXL3_T EXL3_AVX512
#define EXL3_BSUM_CONSTS const __m512i ones8 = _mm512_set1_epi8(1), ones16 = _mm512_set1_epi16(1);
#define EXL3_BSUM(v) _mm512_madd_epi16(_mm512_maddubs_epi16((v), ones8), ones16)
namespace avx512 {
#include "exl3_cpu_avx512.inc"
}  // namespace avx512
#undef EXL3_T
#undef EXL3_BSUM_CONSTS
#undef EXL3_BSUM
#define EXL3_T EXL3_AVX512_VNNI
#define EXL3_BSUM_CONSTS const __m512i ones8 = _mm512_set1_epi8(1);
#define EXL3_BSUM(v) _mm512_dpbusd_epi32(_mm512_setzero_si512(), (v), ones8)
namespace vnni {
#include "exl3_cpu_avx512.inc"
}  // namespace vnni

namespace vnni_k8 {
// Specialized K2=8 (4 bpw, W=32 words/tile) AVX-512 VNNI + VBMI2 unpack:
// Each tile's 16 rows share just 4 strided word-residue vectors (w0..w3) + 1 rotated w3, cutting Port-5 permutes
// from 32 to 5 per tile (6.4x reduction) and replacing RowTab loads with constant VBMI2 funnel shifts (vpshrdvd).
// Executes FMAs in exact r=0..15 order -> bit-for-bit identical to scalar/AVX-512/VNNI tiers.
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
    for (int i = 0; i < N; ++i)
        for (int c = 16 * t0; c < 16 * t1; c += 16) _mm512_storeu_ps(acc[i] + c, _mm512_setzero_ps());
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
        if constexpr (N == 1 || N == 2) {
            for (; t + 1 < t1; t += 2) {
                const uint32_t* wA = row + (size_t) t * 32;
                const uint32_t* wB = wA + 32;
                const uint32_t* pf = t + 16 < t1 || span == ld ? wA + 16 * 32
                                                               : row + row_words + (size_t) (t + 16 - span) * 32;
                _mm_prefetch((const char*) pf, _MM_HINT_T0);
                _mm_prefetch((const char*) pf + 64, _MM_HINT_T0);
                _mm_prefetch((const char*) pf + 128, _MM_HINT_T0);
                _mm_prefetch((const char*) pf + 192, _MM_HINT_T0);
                __m512 aA[N], aB[N];
                for (int i = 0; i < N; ++i) {
                    aA[i] = _mm512_loadu_ps(acc[i] + t * 16);
                    aB[i] = _mm512_loadu_ps(acc[i] + (t + 1) * 16);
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
            _mm_prefetch((const char*) pf, _MM_HINT_T0);
            _mm_prefetch((const char*) pf + 64, _MM_HINT_T0);
            const __m512i p0 = _mm512_loadu_si512(w), p1 = _mm512_loadu_si512(w + 16);
            const __m512i w0 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx0), p1);
            const __m512i w1 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx1), p1);
            const __m512i w2 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx2), p1);
            const __m512i w3 = _mm512_permutex2var_epi32(p0, _mm512_load_si512(kIx3), p1);
            const __m512i wa0 = _mm512_mask_blend_epi32(0x00FFu, w0, _mm512_permutexvar_epi32(_mm512_load_si512(kIxr), w3));
            __m512 a[N];
#pragma GCC unroll 8
            for (int i = 0; i < N; ++i) a[i] = _mm512_loadu_ps(acc[i] + t * 16);
            EXL3_K8_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(w0, wa0, sr0), low16), 0);
            EXL3_K8_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(w0, wa0, sr1), low16), 1);
            {
                const __m512i wa1 = _mm512_mask_blend_epi32(0x00FFu, w1, w0);
                EXL3_K8_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(w1, wa1, sr0), low16), 2);
                EXL3_K8_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(w1, wa1, sr1), low16), 3);
            }
            {
                const __m512i wa2 = _mm512_mask_blend_epi32(0x00FFu, w2, w1);
                EXL3_K8_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(w2, wa2, sr0), low16), 4);
                EXL3_K8_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(w2, wa2, sr1), low16), 5);
            }
            {
                const __m512i wa3 = _mm512_mask_blend_epi32(0x00FFu, w3, w2);
                EXL3_K8_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(w3, wa3, sr0), low16), 6);
                EXL3_K8_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(w3, wa3, sr1), low16), 7);
            }
            EXL3_K8_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(w0, wa0, sr2), low16), 8);
            EXL3_K8_STEP1(_mm512_and_si512(_mm512_mask_srli_epi32(w0, 0x00FFu, w0, 16), low16), 9);
            {
                const __m512i wa1 = _mm512_mask_blend_epi32(0x00FFu, w1, w0);
                EXL3_K8_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(w1, wa1, sr2), low16), 10);
                EXL3_K8_STEP1(_mm512_and_si512(_mm512_mask_srli_epi32(w1, 0x00FFu, w1, 16), low16), 11);
            }
            {
                const __m512i wa2 = _mm512_mask_blend_epi32(0x00FFu, w2, w1);
                EXL3_K8_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(w2, wa2, sr2), low16), 12);
                EXL3_K8_STEP1(_mm512_and_si512(_mm512_mask_srli_epi32(w2, 0x00FFu, w2, 16), low16), 13);
            }
            {
                const __m512i wa3 = _mm512_mask_blend_epi32(0x00FFu, w3, w2);
                EXL3_K8_STEP1(_mm512_and_si512(_mm512_shrdv_epi32(w3, wa3, sr2), low16), 14);
                EXL3_K8_STEP1(_mm512_and_si512(_mm512_mask_srli_epi32(w3, 0x00FFu, w3, 16), low16), 15);
            }
#pragma GCC unroll 8
            for (int i = 0; i < N; ++i) _mm512_storeu_ps(acc[i] + t * 16, a[i]);
        }
    }
#undef EXL3_K8_STEP1
#undef EXL3_K8_STEP2
}
}  // namespace vnni_k8
#undef EXL3_T
#undef EXL3_BSUM_CONSTS
#undef EXL3_BSUM

// had128 in 8 registers: every butterfly takes the operands the scalar loop takes (a lane's partner by a permute; the
// lower lane a + b, the upper b's lane t - r = a - b), so the result is had128's bit for bit
EXL3_AVX512 inline __m512 bfly(__m512 r, __m512 t, __mmask16 upper) {
    return _mm512_mask_sub_ps(_mm512_add_ps(r, t), upper, t, r);
}
EXL3_AVX512 void had128_avx512(float* v) {
    __m512 r[8];
    for (int i = 0; i < 8; ++i) r[i] = _mm512_loadu_ps(v + 16 * i);
    for (int i = 0; i < 8; ++i) {
        r[i] = bfly(r[i], _mm512_permute_ps(r[i], 0b10110001), (__mmask16) 0xAAAA);              // h = 1
        r[i] = bfly(r[i], _mm512_permute_ps(r[i], 0b01001110), (__mmask16) 0xCCCC);              // h = 2
        r[i] = bfly(r[i], _mm512_shuffle_f32x4(r[i], r[i], 0b10110001), (__mmask16) 0xF0F0);   // h = 4
        r[i] = bfly(r[i], _mm512_shuffle_f32x4(r[i], r[i], 0b01001110), (__mmask16) 0xFF00);   // h = 8
    }
    for (int h = 1; h < 8; h <<= 1)   // h = 16, 32, 64: whole registers
        for (int i = 0; i < 8; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const __m512 a = r[j], b = r[j + h];
                r[j] = _mm512_add_ps(a, b);
                r[j + h] = _mm512_sub_ps(a, b);
            }
    const __m512 s = _mm512_set1_ps(0.088388347648f);
    for (int i = 0; i < 8; ++i) _mm512_storeu_ps(v + 16 * i, _mm512_mul_ps(r[i], s));
}

// exl3_cpu_prepare_block / exl3_cpu_band_out with the FP16 scales converted 16 at a time (vcvtph2ps: exact, as
// f32_from_f16) and the block's sum in eight double lanes
EXL3_AVX512 float prepare_block_avx512(const uint16_t* suh, const float* x, float* xh) {
    for (int i = 0; i < 128; i += 16) {
        const __m512 sc = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (suh + i)));
        _mm512_storeu_ps(xh + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), sc));
    }
    had128_avx512(xh);
    __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
    for (int i = 0; i < 128; i += 16) {
        s0 = _mm512_add_pd(s0, _mm512_cvtps_pd(_mm256_loadu_ps(xh + i)));
        s1 = _mm512_add_pd(s1, _mm512_cvtps_pd(_mm256_loadu_ps(xh + i + 8)));
    }
    return (float) _mm512_reduce_add_pd(_mm512_add_pd(s0, s1));
}
EXL3_AVX512 void band_out_avx512(const float* acc, float ki, float kz, const uint16_t* svh, float* y) {
    const __m512 vk = _mm512_set1_ps(ki), vz = _mm512_set1_ps(kz);
    for (int i = 0; i < 128; i += 16) _mm512_storeu_ps(y + i, _mm512_fmadd_ps(_mm512_loadu_ps(acc + i), vk, vz));
    had128_avx512(y);
    for (int i = 0; i < 128; i += 16) {
        const __m512 sc = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (svh + i)));
        _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_loadu_ps(y + i), sc));
    }
}

// ---------------------------------------------------------------- AVX2
// The AVX-512 tier on 8-lane registers, a tile row's 16 columns as two halves of 8 (after exllamav3's AVX2 tier).
// Column c' of a half reads the tile's words K c' + base (mod 8K) - its 8 words lie in one residue class of the word
// index mod K, and its funnel shift is the same for all 8 (the layout's row-shift invariant).  So each tile's K
// registers are regrouped once into its K classes, and every half's gather is then ONE vpermd of a class register
// (none where the lanes are in order already) instead of a permute and a blend per register the half reads: odd K
// takes each class lane from exactly one register (blends only), K 2 / 4 / 8 are shuffles / a 4x4 / an 8x8 transpose,
// K 6 a permute and a blend per register.  exllamav3 gets the same single permute from a planar order repacked at load
// (`_copy_repacked`); here the regrouping costs a few register ops a tile and the RAM tier and the GPUs keep the
// tiles as they are.  The shifts are immediates, and the byte sum and the FMA are the AVX-512 tier's, lane for lane
// in the same (slice, row) order: the two tiers give the same bits.

// the lane of tile word w in its class register (class w % K; avx2_classes builds them)
constexpr int avx2_slot(int K, int w) {
    return (K & 1)    ? (w & 7)
           : K == 2   ? (w & 4) | ((w >> 2) & 2) | ((w >> 1) & 1)
           : K == 4   ? (w >> 3) + 4 * ((w >> 2) & 1)
           : K == 8   ? (w >> 3)
                      : w / K;
}

// per row and half: the right shift, whether the 16-bit windows sit in one word (no second gather), and for the
// window's first and last word the class register and the vpermd lanes that put its 8 words in column order
template <int K>
struct Avx2Tab {
    int sh[16][2] = {};
    bool one[16][2] = {};
    int cls[16][2][2] = {};
    bool ident[16][2][2] = {};
    int32_t idx[16][2][2][8] = {};
    bool ok = true;   // the invariants above hold for every row and half
};
template <int K>
constexpr Avx2Tab<K> make_avx2tab() {
    Avx2Tab<K> t{};
    const RowTab<2 * K> rt = make_rowtab<2 * K>();
    for (int r = 0; r < 16; ++r)
        for (int h = 0; h < 2; ++h) {
            const int c0 = 8 * h;
            t.sh[r][h] = rt.sr[r][c0];
            t.one[r][h] = true;
            for (int c = c0; c < c0 + 8; ++c) {
                if (rt.sr[r][c] != t.sh[r][h]) t.ok = false;
                if (rt.i0[r][c] != rt.i1[r][c]) t.one[r][h] = false;
            }
            if (t.one[r][h] != (t.sh[r][h] <= 16)) t.ok = false;
            for (int wd = 0; wd < 2; ++wd) {
                const auto& ix = wd == 0 ? rt.i0 : rt.i1;
                t.cls[r][h][wd] = ix[r][c0] % K;
                t.ident[r][h][wd] = true;
                for (int c = 0; c < 8; ++c) {
                    if (ix[r][c0 + c] % K != t.cls[r][h][wd]) t.ok = false;
                    t.idx[r][h][wd][c] = avx2_slot(K, ix[r][c0 + c]);
                    if (t.idx[r][h][wd][c] != c) t.ident[r][h][wd] = false;
                }
            }
        }
    return t;
}
template <int K>
inline constexpr Avx2Tab<K> kAvx2Tab = make_avx2tab<K>();

// odd K: lane l of class rho is register j's, the one j with (8 j + l) % K == rho
template <int K, int RHO, int J>
constexpr int avx2_odd_mask() {
    int m = 0;
    for (int l = 0; l < 8; ++l)
        if ((8 * J + l) % K == RHO) m |= 1 << l;
    return m;
}
template <int K, int RHO, int J = 1>
EXL3_AVX2_INLINE __m256i avx2_odd_class(const __m256i (&R)[K], __m256i acc) {
    if constexpr (J == K) {
        return acc;
    } else {
        constexpr int m = avx2_odd_mask<K, RHO, J>();   // (clang's _mm256_blend_epi32 is a macro: no template commas)
        return avx2_odd_class<K, RHO, J + 1>(R, _mm256_blend_epi32(acc, R[J], m));
    }
}
template <int K, int... RHO>
EXL3_AVX2_INLINE void avx2_odd_classes(const __m256i (&R)[K], __m256i (&C)[K], std::integer_sequence<int, RHO...>) {
    ((C[RHO] = avx2_odd_class<K, RHO>(R, R[0])), ...);
}
// any K (used for K 6): class rho's word rho + K s at lane s - each register's words permuted there, then blended
template <int K, int RHO, int J>
constexpr int avx2_gen_mask() {
    int m = 0;
    for (int s = 0; s < 8; ++s)
        if ((RHO + K * s) / 8 == J) m |= 1 << s;
    return m;
}
template <int K, int RHO, int J, int S>
constexpr int avx2_gen_lane() {
    return (RHO + K * S) / 8 == J ? (RHO + K * S) % 8 : 0;
}
template <int K, int RHO, int J = 0>
EXL3_AVX2_INLINE __m256i avx2_gen_class(const __m256i (&R)[K], __m256i acc) {
    if constexpr (J == K) {
        return acc;
    } else if constexpr (avx2_gen_mask<K, RHO, J>() == 0) {
        return avx2_gen_class<K, RHO, J + 1>(R, acc);
    } else {
        const __m256i p = _mm256_permutevar8x32_epi32(
            R[J], _mm256_setr_epi32(avx2_gen_lane<K, RHO, J, 0>(), avx2_gen_lane<K, RHO, J, 1>(),
                                    avx2_gen_lane<K, RHO, J, 2>(), avx2_gen_lane<K, RHO, J, 3>(),
                                    avx2_gen_lane<K, RHO, J, 4>(), avx2_gen_lane<K, RHO, J, 5>(),
                                    avx2_gen_lane<K, RHO, J, 6>(), avx2_gen_lane<K, RHO, J, 7>()));
        constexpr int m = avx2_gen_mask<K, RHO, J>();   // (a macro under clang, as above)
        return avx2_gen_class<K, RHO, J + 1>(R, _mm256_blend_epi32(acc, p, m));
    }
}
template <int K, int... RHO>
EXL3_AVX2_INLINE void avx2_gen_classes(const __m256i (&R)[K], __m256i (&C)[K], std::integer_sequence<int, RHO...>) {
    ((C[RHO] = avx2_gen_class<K, RHO>(R, _mm256_setzero_si256())), ...);
}
// a 4x4 transpose in each 128-bit half: o[q] = lanes q and q + 4 of r0..r3
EXL3_AVX2_INLINE void avx2_t4(__m256i r0, __m256i r1, __m256i r2, __m256i r3, __m256i (&o)[4]) {
    const __m256i t0 = _mm256_unpacklo_epi32(r0, r1), t1 = _mm256_unpackhi_epi32(r0, r1);
    const __m256i t2 = _mm256_unpacklo_epi32(r2, r3), t3 = _mm256_unpackhi_epi32(r2, r3);
    o[0] = _mm256_unpacklo_epi64(t0, t2);
    o[1] = _mm256_unpackhi_epi64(t0, t2);
    o[2] = _mm256_unpacklo_epi64(t1, t3);
    o[3] = _mm256_unpackhi_epi64(t1, t3);
}
// a tile's 8K words as its K class registers (word w in C[w % K] at lane avx2_slot(K, w))
template <int K>
EXL3_AVX2_INLINE void avx2_classes(const uint32_t* w, __m256i (&C)[K]) {
    __m256i R[K];
    for (int j = 0; j < K; ++j) R[j] = _mm256_loadu_si256((const __m256i*) (w + 8 * j));
    if constexpr (K == 1) {
        C[0] = R[0];
    } else if constexpr (K % 2 == 1) {
        avx2_odd_classes<K>(R, C, std::make_integer_sequence<int, K>{});
    } else if constexpr (K == 2) {
        const __m256 a = _mm256_castsi256_ps(R[0]), b = _mm256_castsi256_ps(R[1]);
        C[0] = _mm256_castps_si256(_mm256_shuffle_ps(a, b, 0x88));   // words 0 2 8 10 | 4 6 12 14
        C[1] = _mm256_castps_si256(_mm256_shuffle_ps(a, b, 0xDD));   // words 1 3 9 11 | 5 7 13 15
    } else if constexpr (K == 4) {
        avx2_t4(R[0], R[1], R[2], R[3], C);
    } else if constexpr (K == 8) {
        __m256i A[4], B[4];
        avx2_t4(R[0], R[1], R[2], R[3], A);
        avx2_t4(R[4], R[5], R[6], R[7], B);
        for (int q = 0; q < 4; ++q) {
            C[q] = _mm256_permute2x128_si256(A[q], B[q], 0x20);
            C[q + 4] = _mm256_permute2x128_si256(A[q], B[q], 0x31);
        }
    } else {
        avx2_gen_classes<K>(R, C, std::make_integer_sequence<int, K>{});
    }
}

// the 8 words (first or last of each window) of row R's half H, in column order
template <int K, int R, int H, int WD>
EXL3_AVX2_INLINE __m256i avx2_gather(const __m256i (&C)[K]) {
    constexpr const Avx2Tab<K>& T = kAvx2Tab<K>;
    if constexpr (T.ident[R][H][WD]) {
        return C[T.cls[R][H][WD]];
    } else {
        return _mm256_permutevar8x32_epi32(C[T.cls[R][H][WD]],
                                           _mm256_loadu_si256((const __m256i*) T.idx[R][H][WD]));
    }
}

struct Avx2Consts {
    __m256i mult, ones8, ones16, low16;
};
EXL3_AVX2_INLINE Avx2Consts avx2_consts() {
    return {_mm256_set1_epi32((int) kMul1), _mm256_set1_epi8(1), _mm256_set1_epi16(1), _mm256_set1_epi32(0xffff)};
}

// MAYA_EXL3_AVX2_SHUF (the kernels' S = true): a window whose right shift is a whole number of bytes taken by byte
// moves.  Haswell and Broadwell run every vector shift on port 0 alone - beside vpmulld (2 uops), vpmaddubsw and
// vpmaddwd, the port this loop is bound by there - and vpshufb / vpblendw on port 5.  (b >> 8) & 0xffff and b >> 16
// are one vpshufb (bytes 1-2 or 2-3 of each lane to bytes 0-1, zeros above); ((b >> 24) | (a << 8)) & 0xffff is one
// vpblendw (a's low 16 bits, b's high 16) and one vpshufb (byte 3, then byte 0).  The same 16-bit states.
template <int Q>   // (b >> 8 Q) & 0xffff, Q = 1 or 2
EXL3_AVX2_INLINE __m256i avx2_bytes(__m256i b) {
    static_assert(Q == 1 || Q == 2, "a 16-bit window inside the lane");
    constexpr char z = (char) 0x80;
    __m256i mk = _mm256_setr_epi8(Q, Q + 1, z, z, Q + 4, Q + 5, z, z, Q + 8, Q + 9, z, z, Q + 12, Q + 13, z, z, Q, Q + 1,
                                  z, z, Q + 4, Q + 5, z, z, Q + 8, Q + 9, z, z, Q + 12, Q + 13, z, z);
#if defined(__clang__)
    __asm__("" : "+x"(mk));   // (clang turns the Q = 2 shuffle back into vpsrld; GCC 13 and MSVC keep vpshufb)
#endif
    return _mm256_shuffle_epi8(b, mk);
}
EXL3_AVX2_INLINE __m256i avx2_bytes3(__m256i a, __m256i b) {   // ((b >> 24) | (a << 8)) & 0xffff
    constexpr char z = (char) 0x80;
    return _mm256_shuffle_epi8(_mm256_blend_epi16(a, b, 0xAA),
                               _mm256_setr_epi8(3, 0, z, z, 7, 4, z, z, 11, 8, z, z, 15, 12, z, z, 3, 0, z, z, 7, 4, z, z,
                                                11, 8, z, z, 15, 12, z, z));
}

// row R's half H: its 8 states (16 bits in each 32-bit lane); S: MAYA_EXL3_AVX2_SHUF's byte moves
template <int K, int R, int H, bool S = false>
EXL3_AVX2_INLINE __m256i avx2_states(const __m256i (&C)[K], const Avx2Consts& k) {
    constexpr const Avx2Tab<K>& T = kAvx2Tab<K>;
    constexpr int sh = T.sh[R][H];
    const __m256i b = avx2_gather<K, R, H, 1>(C);
    __m256i st;
    if constexpr (S && T.one[R][H] && (sh == 8 || sh == 16)) {
        st = avx2_bytes<sh / 8>(b);
    } else if constexpr (S && !T.one[R][H] && sh == 24) {
        st = avx2_bytes3(avx2_gather<K, R, H, 0>(C), b);
    } else if constexpr (T.one[R][H] && sh == 16) {
        st = _mm256_srli_epi32(b, 16);
    } else if constexpr (T.one[R][H]) {
        st = _mm256_and_si256(_mm256_srli_epi32(b, sh), k.low16);
    } else {
        const __m256i a = avx2_gather<K, R, H, 0>(C);
        st = _mm256_and_si256(_mm256_or_si256(_mm256_srli_epi32(b, sh), _mm256_slli_epi32(a, 32 - sh)), k.low16);
    }
    return st;
}

// 8 states' codebook byte sums as F32: the 32-bit product's bytes added by vpmaddubsw and vpmaddwd against ones
EXL3_AVX2_INLINE __m256 avx2_bsum(__m256i st, const Avx2Consts& k) {
    return _mm256_cvtepi32_ps(
        _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_mullo_epi32(st, k.mult), k.ones8), k.ones16));
}

// exl3_cpu_set_w16: a tile row's two halves' byte sums at once in 16-bit lanes.  The states are under 2^16, so
// vpackusdw puts both halves in one register exactly (in each 128-bit lane half 0's four, then half 1's four), and
// st * kMul1 mod 2^32 = lo + 2^16 hi with lo = st * 0xD12D mod 2^16 (vpmullw) and hi = (st * 0xD12D >> 16) + st *
// 0x83DC mod 2^16 (vpmulhuw, vpmullw, vpaddw) - the product's bytes, two in each.  vpmaddubsw against ones adds each
// pair (at most 510: no saturation) and vpaddw the two (at most 1020): avx2_bsum's integers.  vpunpck{l,h}wd against
// zero undo the pack (half 0, then half 1, the columns in order) and the F32 conversion is exact, so the same floats.
// 5 multiply uops for 16 weights against avx2_bsum's 8 (a vpmulld is two): on Haswell / Broadwell every one is port 0's
EXL3_AVX2_INLINE void avx2_bsum2(__m256i st0, __m256i st1, const Avx2Consts& k, __m256& f0, __m256& f1) {
    const __m256i mlo = _mm256_set1_epi16((short) (kMul1 & 0xffffu)), mhi = _mm256_set1_epi16((short) (kMul1 >> 16));
    const __m256i s = _mm256_packus_epi32(st0, st1);
    const __m256i lo = _mm256_mullo_epi16(s, mlo);
    const __m256i hi = _mm256_add_epi16(_mm256_mulhi_epu16(s, mlo), _mm256_mullo_epi16(s, mhi));
    const __m256i b = _mm256_add_epi16(_mm256_maddubs_epi16(lo, k.ones8), _mm256_maddubs_epi16(hi, k.ones8));
    const __m256i z = _mm256_setzero_si256();
    f0 = _mm256_cvtepi32_ps(_mm256_unpacklo_epi16(b, z));
    f1 = _mm256_cvtepi32_ps(_mm256_unpackhi_epi16(b, z));
}

// row R's half H: its 8 states, and their codebook byte sums as F32
template <int K, int R, int H, bool S = false>
EXL3_AVX2_INLINE __m256 avx2_sums(const __m256i (&C)[K], const Avx2Consts& k) {
    return avx2_bsum(avx2_states<K, R, H, S>(C, k), k);
}

// A tile as the row kernels below read it: load() once a tile, then sums<R, H>() - row R's half H as 8 F32 byte sums,
// the columns in order - or sums2<R>() both halves through avx2_bsum2.  An integer K: the K class registers above.
// S: MAYA_EXL3_AVX2_SHUF's byte moves.
template <int K, bool S = false>
struct Avx2TileInt {
    static_assert(kAvx2Tab<K>.ok, "EXL3 tile layout: a half row's words must share a residue class and a shift");
    __m256i C[K];
    EXL3_AVX2_INLINE void load(const uint32_t* w) { avx2_classes<K>(w, C); }
    template <int R, int H>
    EXL3_AVX2_INLINE __m256 sums(const Avx2Consts& k) const { return avx2_sums<K, R, H, S>(C, k); }
    template <int R>
    EXL3_AVX2_INLINE void sums2(const Avx2Consts& k, __m256& f0, __m256& f1) const {
        avx2_bsum2(avx2_states<K, R, 0, S>(C, k), avx2_states<K, R, 1, S>(C, k), k, f0, f1);
    }
};

// A half-integer K (K2 = 2 KA + 1 odd: exllamav3 1.6's 1.5 / 2.5 / 3.5).  The integer path's invariant - a half row's
// 8 windows one residue class of words and one shift - does not hold: columns are 3.5 words apart at K 3.5, so even and
// odd columns alternate between two classes (mod K2) and two shifts 16 bits apart.  What holds instead (exllamav3's
// dq8_half): the 4 windows of a lane of the tensor-core layout that share a column - steps q .. q + 3, q = 32 c + 8 l +
// 4 h, rows 2 l, 2 l + 1, 2 l + 8, 2 l + 9 of column c + 8 h - span 18 + 3 KA <= 27 bits, so ONE 32-bit funnel shift
// of two words gives all four (their ends KA + 1, KA, KA + 1 bits apart, the same in every column).  Per tile: the K2
// "pair" registers P[rho] = [class rho | class rho + KA] (words rho + K2 m, m = 0..3, mod K2 - every half row's two
// classes are such a pair), then for each of the 8 groups (l, h) one vpermd each for the span's first and last words,
// two per-lane variable shifts and an or: X[g], the 32 bits ending at each column's window 3.  A row's states are then
// one immediate shift and a mask of X - fewer operations than the integer path's.
template <int K2>
struct HalfTab {
    int pa[8] = {}, pb[8] = {};           // group g's pair register for the spans' first / last words
    int32_t ia[8][8] = {}, ib[8][8] = {};  // the vpermd lanes (column order)
    int32_t sr[8][8] = {}, sl[8][8] = {};  // per column: the last word's right shift, the first word's left (32: none)
    int dsh[4] = {};                       // the span's window jj (rows 2l + (jj & 1) + 8 (jj >> 1)): its right shift
    bool ok = true;
};
template <int K2>
constexpr HalfTab<K2> make_halftab() {
    HalfTab<K2> t{};
    constexpr int KA = K2 / 2, W = 4 * K2;
    // the lane of word w in pair register rho: its lower half holds class rho, its upper half class rho + KA (mod K2),
    // word rho + K2 m at lane m; -1 if not there
    auto lane_of = [](int rho, int w) {
        const int c = w % K2, m = w / K2, sig = (rho + KA) % K2;
        return c == rho ? m : c == sig ? 4 + m : -1;
    };
    for (int jj = 0; jj < 4; ++jj) t.dsh[jj] = win_end(3, K2) - win_end(jj, K2);
    for (int g = 0; g < 8; ++g) {
        const int l = g >> 1, h = g & 1;
        int wa[8] = {}, wb[8] = {};
        for (int c = 0; c < 8; ++c) {
            const int q = 32 * c + 8 * l + 4 * h;   // the column's 4 steps q .. q + 3
            const int e = win_end(q + 3, K2);
            const int last = (e - 1) >> 5, sr = (last + 1) * 32 - e;
            wb[c] = last % W;
            wa[c] = (last - 1) % W;
            t.sr[g][c] = sr;
            t.sl[g][c] = 32 - sr;
            for (int jj = 0; jj < 4; ++jj)   // the same window offsets in every column, the first within the 32 bits
                if (e - win_end(q + jj, K2) != t.dsh[jj] || t.dsh[0] + 16 > 32) t.ok = false;
        }
        for (int which = 0; which < 2; ++which) {
            const int* ws = which == 0 ? wa : wb;
            int found = -1;
            for (int rho = 0; rho < K2 && found < 0; ++rho) {
                bool all = true;
                for (int c = 0; c < 8; ++c) all = all && lane_of(rho, ws[c]) >= 0;
                if (all) found = rho;
            }
            if (found < 0) {
                t.ok = false;
                continue;
            }
            (which == 0 ? t.pa : t.pb)[g] = found;
            for (int c = 0; c < 8; ++c) (which == 0 ? t.ia : t.ib)[g][c] = lane_of(found, ws[c]);
        }
    }
    return t;
}
template <int K2>
inline constexpr HalfTab<K2> kHalfTab = make_halftab<K2>();

// words lo..lo + 3 of a tile in the lower half, hi..hi + 3 in the upper (a function, not a lambda: a lambda does not
// inherit the target attribute)
EXL3_AVX2_INLINE __m256i half_ld2(const uint32_t* w, int lo, int hi) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*) (w + lo))),
                                   _mm_loadu_si128((const __m128i*) (w + hi)), 1);
}

// the K2 pair registers of a tile (P[rho] lanes 0-3: words rho + K2 m; lanes 4-7: words (rho + KA) % K2 + K2 m), from
// 128-bit loads inside the tile's 4 K2 words and 4x4 transposes
template <int K2>
EXL3_AVX2_INLINE void half_pairs(const uint32_t* w, __m256i (&P)[K2]) {
    if constexpr (K2 == 7) {   // 28 words: the transposes give [q | q + 3] = P[q], q < 4; P[4..6] by halves
        __m256i o[4];
        avx2_t4(half_ld2(w, 0, 3), half_ld2(w, 7, 10), half_ld2(w, 14, 17), half_ld2(w, 21, 24), o);
        for (int q = 0; q < 4; ++q) P[q] = o[q];
        P[4] = _mm256_permute2x128_si256(o[1], o[0], 0x21);   // [4 | 0]
        P[5] = _mm256_permute2x128_si256(o[2], o[1], 0x21);   // [5 | 1]
        P[6] = _mm256_permute2x128_si256(o[3], o[2], 0x21);   // [6 | 2]
    } else if constexpr (K2 == 5) {   // 20 words: o[q] = [q | q + 1]; P[rho] = [rho | rho + 2] by halves
        __m256i o[4];
        avx2_t4(half_ld2(w, 0, 1), half_ld2(w, 5, 6), half_ld2(w, 10, 11), half_ld2(w, 15, 16), o);
        P[0] = _mm256_permute2x128_si256(o[0], o[1], 0x30);   // [0 | 2]
        P[1] = _mm256_permute2x128_si256(o[1], o[2], 0x30);   // [1 | 3]
        P[2] = _mm256_permute2x128_si256(o[2], o[3], 0x30);   // [2 | 4]
        P[3] = _mm256_permute2x128_si256(o[3], o[0], 0x20);   // [3 | 0]
        P[4] = _mm256_permute2x128_si256(o[3], o[0], 0x31);   // [4 | 1]
    } else {   // K2 3, 12 words: the three classes by a 128-bit transpose (the last load moved inside the tile)
        static_assert(K2 == 3, "half-integer K: 1.5, 2.5 or 3.5");
        const __m128i r0 = _mm_loadu_si128((const __m128i*) w), r1 = _mm_loadu_si128((const __m128i*) (w + 3));
        const __m128i r2 = _mm_loadu_si128((const __m128i*) (w + 6));
        const __m128i r3 = _mm_shuffle_epi32(_mm_loadu_si128((const __m128i*) (w + 8)), _MM_SHUFFLE(0, 3, 2, 1));
        const __m128i t0 = _mm_unpacklo_epi32(r0, r1), t1 = _mm_unpackhi_epi32(r0, r1);
        const __m128i t2 = _mm_unpacklo_epi32(r2, r3), t3 = _mm_unpackhi_epi32(r2, r3);
        const __m128i c0 = _mm_unpacklo_epi64(t0, t2), c1 = _mm_unpackhi_epi64(t0, t2), c2 = _mm_unpacklo_epi64(t1, t3);
        P[0] = _mm256_inserti128_si256(_mm256_castsi128_si256(c0), c1, 1);   // [0 | 1]
        P[1] = _mm256_inserti128_si256(_mm256_castsi128_si256(c1), c2, 1);   // [1 | 2]
        P[2] = _mm256_inserti128_si256(_mm256_castsi128_si256(c2), c0, 1);   // [2 | 0]
    }
}

// group G's span: the 32 bits ending at each column's window 3, (b >> sr) | (a << (32 - sr)) per lane
template <int K2, int G>
EXL3_AVX2_INLINE __m256i half_span(const __m256i (&P)[K2]) {
    constexpr const HalfTab<K2>& T = kHalfTab<K2>;
    const __m256i a = _mm256_permutevar8x32_epi32(P[T.pa[G]], _mm256_loadu_si256((const __m256i*) T.ia[G]));
    const __m256i b = _mm256_permutevar8x32_epi32(P[T.pb[G]], _mm256_loadu_si256((const __m256i*) T.ib[G]));
    return _mm256_or_si256(_mm256_srlv_epi32(b, _mm256_loadu_si256((const __m256i*) T.sr[G])),
                           _mm256_sllv_epi32(a, _mm256_loadu_si256((const __m256i*) T.sl[G])));
}

template <int K2, bool S = false>
struct Avx2TileHalf {
    static_assert(kHalfTab<K2>.ok, "EXL3 half-integer tile layout: a span's words must lie in one pair register");
    __m256i X[8];   // group g = 2 l + h
    template <int... G>
    EXL3_AVX2_INLINE void spans(const __m256i (&P)[K2], std::integer_sequence<int, G...>) {
        ((X[G] = half_span<K2, G>(P)), ...);
    }
    EXL3_AVX2_INLINE void load(const uint32_t* w) {
        __m256i P[K2];
        half_pairs<K2>(w, P);
        spans(P, std::make_integer_sequence<int, 8>{});
    }
    template <int R, int H>
    EXL3_AVX2_INLINE __m256i states(const Avx2Consts& k) const {
        constexpr int G = 2 * ((R & 7) >> 1) + H, JJ = (R & 1) + 2 * (R >> 3);
        constexpr int sh = kHalfTab<K2>.dsh[JJ];
        __m256i st;
        if constexpr (sh == 0) st = _mm256_and_si256(X[G], k.low16);
        else if constexpr (S && (sh == 8 || sh == 16)) st = avx2_bytes<sh / 8>(X[G]);   // (K 2.5's window 0: 8)
        else st = _mm256_and_si256(_mm256_srli_epi32(X[G], sh), k.low16);
        return st;
    }
    template <int R, int H>
    EXL3_AVX2_INLINE __m256 sums(const Avx2Consts& k) const { return avx2_bsum(states<R, H>(k), k); }
    template <int R>
    EXL3_AVX2_INLINE void sums2(const Avx2Consts& k, __m256& f0, __m256& f1) const {
        avx2_bsum2(states<R, 0>(k), states<R, 1>(k), k, f0, f1);
    }
};

template <int K2, bool S = false, bool Half = (K2 & 1) != 0>
struct Avx2TileSel {
    using type = Avx2TileInt<K2 / 2, S>;
};
template <int K2, bool S>
struct Avx2TileSel<K2, S, true> {
    using type = Avx2TileHalf<K2, S>;
};
template <int K2, bool S = false>
using Avx2Tile = typename Avx2TileSel<K2, S>::type;

// whether S changes anything at this bitrate: a window shift of 8 or 16 bits inside a word, or 24 across two (K 1..8
// and 2.5 have some; 1.5 and 3.5 none, so their S kernels would be copies)
template <int K2>
constexpr bool avx2_shuf_any() {
    if constexpr ((K2 & 1) != 0) {
        for (int jj = 0; jj < 4; ++jj)
            if (kHalfTab<K2>.dsh[jj] == 8 || kHalfTab<K2>.dsh[jj] == 16) return true;
    } else {
        constexpr const Avx2Tab<K2 / 2>& T = kAvx2Tab<K2 / 2>;
        for (int r = 0; r < 16; ++r)
            for (int h = 0; h < 2; ++h)
                if (T.one[r][h] ? T.sh[r][h] == 8 || T.sh[r][h] == 16 : T.sh[r][h] == 24) return true;
    }
    return false;
}

// W16 (exl3_cpu_set_w16): every kernel below with a tile row's two halves summed together by avx2_bsum2 - the same
// sums, then the same FMAs in the same order, so the same bits; false is the kernels as they were
template <class Tile, int R, bool W16 = false>
EXL3_AVX2_INLINE void avx2_rows(const Tile& T, const float* xk, __m256& lo, __m256& hi, const Avx2Consts& k) {
    if constexpr (R < 16) {
        const __m256 xv = _mm256_broadcast_ss(xk + R);
        if constexpr (W16) {
            __m256 f0, f1;
            T.template sums2<R>(k, f0, f1);
            lo = _mm256_fmadd_ps(f0, xv, lo);
            hi = _mm256_fmadd_ps(f1, xv, hi);
        } else {
            lo = _mm256_fmadd_ps(T.template sums<R, 0>(k), xv, lo);
            hi = _mm256_fmadd_ps(T.template sums<R, 1>(k), xv, hi);
        }
        avx2_rows<Tile, R + 1, W16>(T, xk, lo, hi, k);
    }
}

template <int K2, bool W16 = false, bool S = false>
EXL3_AVX2 void band_avx2(const Exl3Part& m, const float* xh, int tc0, int ks0, int ks1, float* out /* 128 */) {
    using Tile = Avx2Tile<K2, S>;
    constexpr int W = 4 * K2;
    const int ld = m.n / 16;
    const size_t row_words = (size_t) ld * W;
    const Avx2Consts k = avx2_consts();
    __m256 acc[8][2];   // the band's 8 tiles (16 registers: in memory, a tile's two taken at a time)
    for (int t = 0; t < 8; ++t) acc[t][0] = acc[t][1] = _mm256_setzero_ps();
    const uint32_t* row = m.trellis + (size_t) ks0 * row_words + (size_t) tc0 * W;
    for (int ks = ks0; ks < ks1; ++ks, row += row_words) {
        // the band's 8 tiles of this slice are contiguous; the next slices' are one row of tiles on
        const char* pf = (const char*) (row + 4 * row_words);
        for (int l = 0; l < 8 * W * 4; l += 64) _mm_prefetch(pf + l, _MM_HINT_T0);
        const float* xk = xh + ks * 16;
        for (int t = 0; t < 8; ++t) {
            Tile T;
            T.load(row + t * W);
            __m256 lo = acc[t][0], hi = acc[t][1];
            avx2_rows<Tile, 0, W16>(T, xk, lo, hi, k);
            acc[t][0] = lo;
            acc[t][1] = hi;
        }
    }
    for (int t = 0; t < 8; ++t) {
        _mm256_storeu_ps(out + t * 16, acc[t][0]);
        _mm256_storeu_ps(out + t * 16 + 8, acc[t][1]);
    }
}

// band_avx2 for N activations at once, as band_avx512_n: a half row's states summed once, then one FMA per
// activation - activation i's FMAs are band_avx2's for it alone, in its order, so out[i] is the same bit for bit.
// Up to 3 activations both halves of a tile at once (2N accumulators, one broadcast a row and activation); more, a
// tile's halves one after the other (N accumulators, not 2N: 16 registers) - 2 activations 1.55 -> 1.34 ms an
// expert-token on one Zen 3 core, 3: 1.18 -> 1.11
template <int N, int... I>
EXL3_AVX2_INLINE void avx2_fma_n(__m256 f, const float* const (&xk)[N], int r, __m256 (&a)[N],
                                 std::integer_sequence<int, I...>) {
    ((a[I] = _mm256_fmadd_ps(f, _mm256_broadcast_ss(xk[I] + r), a[I])), ...);
}
template <class Tile, int N, int H, int R>
EXL3_AVX2_INLINE void avx2_rows_n(const Tile& T, const float* const (&xk)[N], __m256 (&a)[N], const Avx2Consts& k) {
    if constexpr (R < 16) {
        avx2_fma_n<N>(T.template sums<R, H>(k), xk, R, a, std::make_integer_sequence<int, N>{});
        avx2_rows_n<Tile, N, H, R + 1>(T, xk, a, k);
    }
}
template <int N, int... I>
EXL3_AVX2_INLINE void avx2_fma_n2(__m256 f0, __m256 f1, const float* const (&xk)[N], int r, __m256 (&lo)[N],
                                  __m256 (&hi)[N], std::integer_sequence<int, I...>) {
    ((lo[I] = _mm256_fmadd_ps(f0, _mm256_broadcast_ss(xk[I] + r), lo[I]),
      hi[I] = _mm256_fmadd_ps(f1, _mm256_broadcast_ss(xk[I] + r), hi[I])),
     ...);
}
template <class Tile, int N, int R, bool W16 = false>
EXL3_AVX2_INLINE void avx2_rows_n2(const Tile& T, const float* const (&xk)[N], __m256 (&lo)[N], __m256 (&hi)[N],
                                   const Avx2Consts& k) {
    if constexpr (R < 16) {
        if constexpr (W16) {
            __m256 f0, f1;
            T.template sums2<R>(k, f0, f1);
            avx2_fma_n2<N>(f0, f1, xk, R, lo, hi, std::make_integer_sequence<int, N>{});
        } else {
            avx2_fma_n2<N>(T.template sums<R, 0>(k), T.template sums<R, 1>(k), xk, R, lo, hi,
                           std::make_integer_sequence<int, N>{});
        }
        avx2_rows_n2<Tile, N, R + 1, W16>(T, xk, lo, hi, k);
    }
}
// W16 (exl3_cpu_set_w16) only with 1-3 activations: with more, the per-half passes below have no registers to keep a
// tile row's second half, and holding it on the stack measured slower than the 32-bit path - so they keep that path
template <int K2, int N, bool W16 = false, bool S = false>
EXL3_AVX2 void band_avx2_n(const Exl3Part& m, const float* const* xh, int tc0, int ks0, int ks1,
                           float* const* out /* N x 128 */) {
    static_assert(!W16 || N <= 3, "W16 with 1-3 activations only");
    using Tile = Avx2Tile<K2, S>;
    constexpr int W = 4 * K2;
    const int ld = m.n / 16;
    const size_t row_words = (size_t) ld * W;
    const Avx2Consts k = avx2_consts();
    __m256 acc[8][2][N];
    for (int t = 0; t < 8; ++t)
        for (int h = 0; h < 2; ++h)
            for (int i = 0; i < N; ++i) acc[t][h][i] = _mm256_setzero_ps();
    const uint32_t* row = m.trellis + (size_t) ks0 * row_words + (size_t) tc0 * W;
    for (int ks = ks0; ks < ks1; ++ks, row += row_words) {
        const char* pf = (const char*) (row + 4 * row_words);
        for (int l = 0; l < 8 * W * 4; l += 64) _mm_prefetch(pf + l, _MM_HINT_T0);
        const float* xk[N];
        for (int i = 0; i < N; ++i) xk[i] = xh[i] + ks * 16;
        for (int t = 0; t < 8; ++t) {
            Tile T;
            T.load(row + t * W);
            if constexpr (N <= 3) {
                __m256 lo[N], hi[N];
                for (int i = 0; i < N; ++i) lo[i] = acc[t][0][i], hi[i] = acc[t][1][i];
                avx2_rows_n2<Tile, N, 0, W16>(T, xk, lo, hi, k);
                for (int i = 0; i < N; ++i) acc[t][0][i] = lo[i], acc[t][1][i] = hi[i];
            } else {
                __m256 a[N];
                for (int i = 0; i < N; ++i) a[i] = acc[t][0][i];
                avx2_rows_n<Tile, N, 0, 0>(T, xk, a, k);
                for (int i = 0; i < N; ++i) acc[t][0][i] = a[i], a[i] = acc[t][1][i];
                avx2_rows_n<Tile, N, 1, 0>(T, xk, a, k);
                for (int i = 0; i < N; ++i) acc[t][1][i] = a[i];
            }
        }
    }
    for (int i = 0; i < N; ++i)
        for (int t = 0; t < 8; ++t) {
            _mm256_storeu_ps(out[i] + t * 16, acc[t][0][i]);
            _mm256_storeu_ps(out[i] + t * 16 + 8, acc[t][1][i]);
        }
}

// #188's split-K piece (rows_avx512_n) on the AVX2 tier: slices [ks0, ks1) of EVERY column for N activations, the
// tile rows in memory order, a tile's sums in acc between slices; each row's decode and FMAs are band_avx2's, so acc[i]
// is the band kernel's for its columns and xh[i] alone, bit for bit (and rows_avx512_n's)
template <int K2, int N, bool W16 = false, bool S = false>
EXL3_AVX2 void rows_avx2_n(const Exl3Part& m, const float* const* xh, int ks0, int ks1, int t0, int t1,
                           float* const* acc) {
    static_assert(!W16 || N <= 3, "W16 with 1-3 activations only (band_avx2_n)");
    using Tile = Avx2Tile<K2, S>;
    constexpr int W = 4 * K2;
    const int ld = m.n / 16;
    const size_t row_words = (size_t) ld * W;
    const Avx2Consts k = avx2_consts();
    for (int i = 0; i < N; ++i)
        for (int c = 16 * t0; c < 16 * t1; c += 8) _mm256_storeu_ps(acc[i] + c, _mm256_setzero_ps());
    const int span = t1 - t0;
    const uint32_t* row = m.trellis + (size_t) ks0 * row_words;
    for (int ks = ks0; ks < ks1; ++ks, row += row_words) {
        const float* xk[N];
        for (int i = 0; i < N; ++i) xk[i] = xh[i] + ks * 16;
        for (int t = t0; t < t1; ++t) {
            const uint32_t* w = row + (size_t) t * W;
            const uint32_t* pf = t + 16 < t1 || span == ld ? w + 16 * W : row + row_words + (size_t) (t + 16 - span) * W;
            for (int l = 0; l < W * 4; l += 64) _mm_prefetch((const char*) pf + l, _MM_HINT_T0);
            Tile T;
            T.load(w);
            if constexpr (N == 1) {
                __m256 lo = _mm256_loadu_ps(acc[0] + t * 16), hi = _mm256_loadu_ps(acc[0] + t * 16 + 8);
                avx2_rows<Tile, 0, W16>(T, xk[0], lo, hi, k);
                _mm256_storeu_ps(acc[0] + t * 16, lo);
                _mm256_storeu_ps(acc[0] + t * 16 + 8, hi);
            } else if constexpr (N <= 3) {
                __m256 lo[N], hi[N];
                for (int i = 0; i < N; ++i)
                    lo[i] = _mm256_loadu_ps(acc[i] + t * 16), hi[i] = _mm256_loadu_ps(acc[i] + t * 16 + 8);
                avx2_rows_n2<Tile, N, 0, W16>(T, xk, lo, hi, k);
                for (int i = 0; i < N; ++i)
                    _mm256_storeu_ps(acc[i] + t * 16, lo[i]), _mm256_storeu_ps(acc[i] + t * 16 + 8, hi[i]);
            } else {
                __m256 a[N];
                for (int i = 0; i < N; ++i) a[i] = _mm256_loadu_ps(acc[i] + t * 16);
                avx2_rows_n<Tile, N, 0, 0>(T, xk, a, k);
                for (int i = 0; i < N; ++i) _mm256_storeu_ps(acc[i] + t * 16, a[i]), a[i] = _mm256_loadu_ps(acc[i] + t * 16 + 8);
                avx2_rows_n<Tile, N, 1, 0>(T, xk, a, k);
                for (int i = 0; i < N; ++i) _mm256_storeu_ps(acc[i] + t * 16 + 8, a[i]);
            }
        }
    }
}

// #188's band GEMM (decode_chunk + gemm_tile) on the AVX2 tier: a chunk of a band's byte sums decoded once into F32,
// then TB activations x 32 columns a pass, the sums in registers (12 of the 16 with TB 3) - each column's FMAs in the
// band kernel's order (k ascending; x w + a as band_avx2's s x + a), so the same bits as gemm_tile on AVX-512
template <class Tile, int R, bool W16 = false>
EXL3_AVX2_INLINE void avx2_decode_rows(const Tile& T, float* wr, int t, const Avx2Consts& k) {
    if constexpr (R < 16) {
        if constexpr (W16) {
            __m256 f0, f1;
            T.template sums2<R>(k, f0, f1);
            _mm256_store_ps(wr + R * 128 + t * 16, f0);
            _mm256_store_ps(wr + R * 128 + t * 16 + 8, f1);
        } else {
            _mm256_store_ps(wr + R * 128 + t * 16, T.template sums<R, 0>(k));
            _mm256_store_ps(wr + R * 128 + t * 16 + 8, T.template sums<R, 1>(k));
        }
        avx2_decode_rows<Tile, R + 1, W16>(T, wr, t, k);
    }
}
template <int K2, bool W16 = false, bool S = false>
EXL3_AVX2 void decode_chunk_avx2(const Exl3Part& m, int tc0, int ks0, int ks1, float* wc /* (ks1 - ks0) 16 x 128 */) {
    using Tile = Avx2Tile<K2, S>;
    constexpr int W = 4 * K2;
    const size_t row_words = (size_t) (m.n / 16) * W;
    const Avx2Consts k = avx2_consts();
    const uint32_t* row = m.trellis + (size_t) ks0 * row_words + (size_t) tc0 * W;
    for (int ks = ks0; ks < ks1; ++ks, row += row_words) {
        const char* pf = (const char*) (row + 4 * row_words);
        for (int l = 0; l < 8 * W * 4; l += 64) _mm_prefetch(pf + l, _MM_HINT_T0);
        float* wr = wc + (size_t) (ks - ks0) * 16 * 128;
        for (int t = 0; t < 8; ++t) {
            Tile T;
            T.load(row + t * W);
            avx2_decode_rows<Tile, 0, W16>(T, wr, t, k);
        }
    }
}
// acc[t][0..128) += sum_{k < kr} x[t][k] wc[k][..] for TB activations
template <int TB>
EXL3_AVX2 void gemm_tile_avx2(const float* wc, int kr, const float* const* x, float* const* acc) {
    for (int cb = 0; cb < 128; cb += 32) {
        __m256 a[TB][4];
        for (int t = 0; t < TB; ++t)
            for (int j = 0; j < 4; ++j) a[t][j] = _mm256_loadu_ps(acc[t] + cb + j * 8);
        const float* w = wc + cb;
        for (int q = 0; q < kr; ++q, w += 128) {
            const __m256 w0 = _mm256_load_ps(w), w1 = _mm256_load_ps(w + 8), w2 = _mm256_load_ps(w + 16),
                         w3 = _mm256_load_ps(w + 24);
            for (int t = 0; t < TB; ++t) {
                const __m256 xv = _mm256_broadcast_ss(x[t] + q);
                a[t][0] = _mm256_fmadd_ps(xv, w0, a[t][0]);
                a[t][1] = _mm256_fmadd_ps(xv, w1, a[t][1]);
                a[t][2] = _mm256_fmadd_ps(xv, w2, a[t][2]);
                a[t][3] = _mm256_fmadd_ps(xv, w3, a[t][3]);
            }
        }
        for (int t = 0; t < TB; ++t)
            for (int j = 0; j < 4; ++j) _mm256_storeu_ps(acc[t] + cb + j * 8, a[t][j]);
    }
}
template <int K2, bool W16 = false, bool S = false>
EXL3_AVX2 void band_gemm_avx2(const Exl3Part& m, const float* const* xh, int n, int tc0, int nb, float* const* acc,
                              float* wc) {
    constexpr int KS = kGemmK / 16;
    constexpr int TB = 3;   // 12 sums + 4 weights of the 16 registers
    for (int t = 0; t < n; ++t) std::memset(acc[t], 0, (size_t) nb * 128 * sizeof(float));
    std::vector<float*> ab((size_t) n);
    for (int ks0 = 0; ks0 < m.k / 16; ks0 += KS) {
        const int ks1 = std::min(m.k / 16, ks0 + KS), kr = (ks1 - ks0) * 16;
        for (int bb = 0; bb < nb; ++bb) {
            decode_chunk_avx2<K2, W16, S>(m, tc0 + 8 * bb, ks0, ks1, wc);
            for (int t = 0; t < n; ++t) ab[(size_t) t] = acc[t] + bb * 128;
            float* const* ap = ab.data();
            int t = 0;
            for (; t + TB <= n; t += TB) {
                const float* xp[TB];
                for (int i = 0; i < TB; ++i) xp[i] = xh[t + i] + ks0 * 16;
                gemm_tile_avx2<TB>(wc, kr, xp, ap + t);
            }
            if (t < n) {
                const float* xp[TB];
                for (int i = 0; i < n - t; ++i) xp[i] = xh[t + i] + ks0 * 16;
                if (n - t == 1) gemm_tile_avx2<1>(wc, kr, xp, ap + t);
                else gemm_tile_avx2<2>(wc, kr, xp, ap + t);
            }
        }
    }
}

// had128 on 16 registers (exllamav3's hadamard_128_avx2): every butterfly takes the scalar loop's operands (a lane's
// partner by a permute; the lower lane a + b, the upper t - r = a - b), so the result is had128's bit for bit
EXL3_AVX2 void had128_avx2(float* v) {
    __m256 r[16];
    for (int i = 0; i < 16; ++i) r[i] = _mm256_loadu_ps(v + 8 * i);
    for (int i = 0; i < 16; ++i) {
        __m256 t = _mm256_permute_ps(r[i], 0b10110001);   // h = 1
        r[i] = _mm256_blend_ps(_mm256_add_ps(r[i], t), _mm256_sub_ps(t, r[i]), 0b10101010);
        t = _mm256_permute_ps(r[i], 0b01001110);          // h = 2
        r[i] = _mm256_blend_ps(_mm256_add_ps(r[i], t), _mm256_sub_ps(t, r[i]), 0b11001100);
        t = _mm256_permute2f128_ps(r[i], r[i], 0x01);     // h = 4
        r[i] = _mm256_blend_ps(_mm256_add_ps(r[i], t), _mm256_sub_ps(t, r[i]), 0b11110000);
    }
    for (int h = 1; h < 16; h <<= 1)   // h = 8 .. 64: whole registers
        for (int i = 0; i < 16; i += 2 * h)
            for (int j = i; j < i + h; ++j) {
                const __m256 a = r[j], b = r[j + h];
                r[j] = _mm256_add_ps(a, b);
                r[j + h] = _mm256_sub_ps(a, b);
            }
    const __m256 s = _mm256_set1_ps(0.088388347648f);
    for (int i = 0; i < 16; ++i) _mm256_storeu_ps(v + 8 * i, _mm256_mul_ps(r[i], s));
}

// prepare_block_avx512 / band_out_avx512 on the AVX2 tier, the same operations in the same order: the FP16 scales by
// vcvtph2ps (exact), the block's sum in the same eight double lanes (lanes 0-7 of the 16-float steps' first half, 8-15
// of the second, added) and reduced as GCC's _mm512_reduce_add_pd does (upper four + lower four, then the two pairs,
// then the last two), band_out's FMA - the same bits as the AVX-512 tier
EXL3_AVX2 float prepare_block_avx2(const uint16_t* suh, const float* x, float* xh) {
    for (int i = 0; i < 128; i += 8) {
        const __m256 sc = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (suh + i)));
        _mm256_storeu_ps(xh + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), sc));
    }
    had128_avx2(xh);
    __m256d s0a = _mm256_setzero_pd(), s0b = _mm256_setzero_pd(), s1a = _mm256_setzero_pd(), s1b = _mm256_setzero_pd();
    for (int i = 0; i < 128; i += 16) {
        s0a = _mm256_add_pd(s0a, _mm256_cvtps_pd(_mm_loadu_ps(xh + i)));
        s0b = _mm256_add_pd(s0b, _mm256_cvtps_pd(_mm_loadu_ps(xh + i + 4)));
        s1a = _mm256_add_pd(s1a, _mm256_cvtps_pd(_mm_loadu_ps(xh + i + 8)));
        s1b = _mm256_add_pd(s1b, _mm256_cvtps_pd(_mm_loadu_ps(xh + i + 12)));
    }
    const __m256d lo = _mm256_add_pd(s0a, s1a), hi = _mm256_add_pd(s0b, s1b);   // the 8 lanes of s0 + s1
    const __m256d t3 = _mm256_add_pd(hi, lo);
    const __m128d t6 = _mm_add_pd(_mm256_extractf128_pd(t3, 1), _mm256_castpd256_pd128(t3));
    return (float) (_mm_cvtsd_f64(t6) + _mm_cvtsd_f64(_mm_unpackhi_pd(t6, t6)));
}
EXL3_AVX2 void band_out_avx2(const float* acc, float ki, float kz, const uint16_t* svh, float* y) {
    const __m256 vk = _mm256_set1_ps(ki), vz = _mm256_set1_ps(kz);
    for (int i = 0; i < 128; i += 8) _mm256_storeu_ps(y + i, _mm256_fmadd_ps(_mm256_loadu_ps(acc + i), vk, vz));
    had128_avx2(y);
    for (int i = 0; i < 128; i += 8) {
        const __m256 sc = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (svh + i)));
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(y + i), sc));
    }
}

// the AVX2 kernels for n activations (1..kExl3CpuMaxN), S0 as MAYA_EXL3_AVX2_SHUF: the switch's path (S0 true) and
// its start check (both); S0 at a bitrate S changes nothing takes the default kernels
template <int K2, bool S0, bool S = S0 && avx2_shuf_any<K2>()>
void band_avx2_any(const Exl3Part& m, const float* const* xh, int n, int tc0, int ks0, int ks1, float* const* acc) {
    switch (n) {
        case 1: band_avx2<K2, false, S>(m, xh[0], tc0, ks0, ks1, acc[0]); return;
        case 2: band_avx2_n<K2, 2, false, S>(m, xh, tc0, ks0, ks1, acc); return;
        case 3: band_avx2_n<K2, 3, false, S>(m, xh, tc0, ks0, ks1, acc); return;
        case 4: band_avx2_n<K2, 4, false, S>(m, xh, tc0, ks0, ks1, acc); return;
        case 5: band_avx2_n<K2, 5, false, S>(m, xh, tc0, ks0, ks1, acc); return;
        case 6: band_avx2_n<K2, 6, false, S>(m, xh, tc0, ks0, ks1, acc); return;
        case 7: band_avx2_n<K2, 7, false, S>(m, xh, tc0, ks0, ks1, acc); return;
        default: band_avx2_n<K2, 8, false, S>(m, xh, tc0, ks0, ks1, acc); return;
    }
}
template <int K2, bool S0, bool S = S0 && avx2_shuf_any<K2>()>
void rows_avx2_any(const Exl3Part& m, const float* const* xh, int n, int ks0, int ks1, int t0, int t1,
                   float* const* acc) {
    switch (n) {
        case 1: rows_avx2_n<K2, 1, false, S>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 2: rows_avx2_n<K2, 2, false, S>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 3: rows_avx2_n<K2, 3, false, S>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 4: rows_avx2_n<K2, 4, false, S>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 5: rows_avx2_n<K2, 5, false, S>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 6: rows_avx2_n<K2, 6, false, S>(m, xh, ks0, ks1, t0, t1, acc); return;
        case 7: rows_avx2_n<K2, 7, false, S>(m, xh, ks0, ks1, t0, t1, acc); return;
        default: rows_avx2_n<K2, 8, false, S>(m, xh, ks0, ks1, t0, t1, acc); return;
    }
}
// MAYA_EXL3_AVX2_SHUF's start check for one bitrate: random tile words (8 slices x 128 columns), 1..8 activations,
// the band, the split-K rows and the band GEMM with the byte moves against the shifts - the outputs that differ
// (memcmp; each side's buffer poisoned with its own NaN first, so a side that skips one differs too) and compared
template <int K2>
void avx2_shuf_check(size_t& differ, size_t& compared) {
    if constexpr (!avx2_shuf_any<K2>()) return;
    constexpr int k = 128, n = 128, NM = kExl3CpuMaxN;
    uint64_t r = 0x9E3779B97F4A7C15ull + (uint64_t) K2;
    auto rnd = [&r] {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        return (uint32_t) (r >> 32);
    };
    std::vector<uint32_t> tr((size_t) (k / 16) * (n / 16) * 4 * K2);
    for (uint32_t& w : tr) w = rnd();
    Exl3Part m;   // (suh / svh: these kernels read neither)
    m.trellis = tr.data();
    m.k = k;
    m.n = n;
    m.k2 = K2;
    std::vector<float> x((size_t) NM * k), out((size_t) 2 * NM * n), wcb((size_t) kGemmK * 128 + 16);
    for (float& v : x) v = (float) ((int) (rnd() % 4001) - 2000) / 997.0f;
    float* wc = wcb.data();
    while (((uintptr_t) wc & 63) != 0) ++wc;
    const float* xp[NM];
    float* op[2][NM];
    for (int i = 0; i < NM; ++i) {
        xp[i] = x.data() + (size_t) i * k;
        for (int s = 0; s < 2; ++s) op[s][i] = out.data() + ((size_t) s * NM + i) * n;
    }
    for (int nn = 1; nn <= NM; ++nn)
        for (int path = 0; path < 3; ++path) {
            for (int s = 0; s < 2; ++s) {
                const uint32_t poison = 0x7fc0dead + (uint32_t) s;
                for (int i = 0; i < NM * n; ++i) std::memcpy(op[s][0] + i, &poison, 4);
            }
            if (path == 0) {
                band_avx2_any<K2, false>(m, xp, nn, 0, 0, k / 16, op[0]);
                band_avx2_any<K2, true>(m, xp, nn, 0, 0, k / 16, op[1]);
            } else if (path == 1) {
                rows_avx2_any<K2, false>(m, xp, nn, 0, k / 16, 0, n / 16, op[0]);
                rows_avx2_any<K2, true>(m, xp, nn, 0, k / 16, 0, n / 16, op[1]);
            } else {
                band_gemm_avx2<K2, false>(m, xp, nn, 0, n / 128, op[0], wc);
                band_gemm_avx2<K2, false, avx2_shuf_any<K2>()>(m, xp, nn, 0, n / 128, op[1], wc);
            }
            for (int i = 0; i < nn * n; ++i) differ += std::memcmp(op[0][0] + i, op[1][0] + i, 4) != 0;
            compared += (size_t) nn * n;
        }
}

// AVX-512 F and BW with FMA, the OS saving the state (MAYA_FORCE_AVX2 is the tier choice's, below)
bool cpu_avx512_exl3() {
    unsigned r[4] = {0, 0, 0, 0};
    auto cpuid = [&](unsigned leaf, unsigned sub) {
#if defined(_MSC_VER)
        int x[4];
        __cpuidex(x, (int) leaf, (int) sub);
        for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
        __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
    };
    cpuid(0, 0);
    if (r[0] < 7) return false;
    cpuid(1, 0);
    if (!((r[2] >> 27) & 1u) || !((r[2] >> 12) & 1u)) return false;   // OSXSAVE, FMA
#if defined(_MSC_VER)
    const unsigned long long xcr0 = _xgetbv(0);
#else
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    const unsigned long long xcr0 = ((unsigned long long) hi << 32) | lo;
#endif
    if ((xcr0 & 0xE6) != 0xE6) return false;   // the OS saves the AVX-512 state
    cpuid(7, 0);
    return ((r[1] >> 16) & 1u) && ((r[1] >> 30) & 1u);   // AVX-512F, AVX-512BW
}
// AVX-512 VNNI (on top of cpu_avx512_exl3: Ice Lake and later Xeons, Zen 4 and later; not Skylake-SP)
bool cpu_avx512_vnni() {
    unsigned r[4] = {0, 0, 0, 0};
#if defined(_MSC_VER)
    int x[4];
    __cpuidex(x, 7, 0);
    for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
    __cpuid_count(7, 0, r[0], r[1], r[2], r[3]);
#endif
    return ((r[2] >> 11) & 1u) != 0;
}
// AVX-512 VBMI2 (CPUID leaf 7 subleaf 0, ECX bit 6: vpshrdvd funnel shift)
bool cpu_avx512_vbmi2() {
    unsigned r[4] = {0, 0, 0, 0};
#if defined(_MSC_VER)
    int x[4];
    __cpuidex(x, 7, 0);
    for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
    __cpuid_count(7, 0, r[0], r[1], r[2], r[3]);
#endif
    return ((r[2] >> 6) & 1u) != 0;
}
bool use_vbmi2_k8() {
    static const bool on = [] {
        const char* v = std::getenv("MAYA_EXL3_NO_VBMI2");
        if (v != nullptr && v[0] == '1') return false;
        return cpu_avx512_vbmi2();
    }();
    return on;
}
#if defined(EXL3_AMX_COMPILED)
// Opt-in Intel AMX-BF16 K2=8 rows path (MAYA_EXL3_CPU_AMX=1, default 0): checks CPUID + Linux XCOMP permission.
bool cpu_amx_bf16() {
    unsigned r[4] = {0, 0, 0, 0};
    __cpuid_count(0, 0, r[0], r[1], r[2], r[3]);
    if (r[0] < 7) return false;
    __cpuid_count(7, 0, r[0], r[1], r[2], r[3]);
    if ((r[3] & ((1u << 22) | (1u << 24))) != ((1u << 22) | (1u << 24))) return false;   // AMX-BF16, AMX-TILE
    __cpuid_count(7, 1, r[0], r[1], r[2], r[3]);
    return ((r[0] >> 5) & 1u) != 0;   // AVX512-BF16
}
bool use_amx_k8() {
    static const bool hw_ok = [] {
        const char* v = std::getenv("MAYA_EXL3_CPU_AMX");
        if (v == nullptr || v[0] != '1') return false;
        return cpu_avx512_exl3() && cpu_avx512_vnni() && cpu_avx512_vbmi2() && cpu_amx_bf16();
    }();
    if (!hw_ok) return false;
#if defined(SYS_arch_prctl)
    thread_local const bool perm_ok = syscall(SYS_arch_prctl, 0x1023, 18) == 0;
    return perm_ok;
#else
    return false;
#endif
}
#endif
// F16C (the AVX2 tier's FP16 scale conversions; every AVX2 CPU has it, asked anyway)
bool cpu_f16c() {
    unsigned r[4] = {0, 0, 0, 0};
#if defined(_MSC_VER)
    int x[4];
    __cpuidex(x, 1, 0);
    for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
    __cpuid_count(1, 0, r[0], r[1], r[2], r[3]);
#endif
    return ((r[2] >> 29) & 1u) != 0;
}
#endif

// the AVX2 tier with exl3_cpu_set_w16 on, as the dispatch below and exl3_cpu_band_acc_on take it (never
// exl3_cpu_tier()'s: that stays 1), and the switch
constexpr int kTierW16 = 4;
std::atomic<bool> g_w16{false};

// the tiers this CPU runs (bit t: tier t - 0 scalar, 1 AVX2 + FMA + F16C, 2 AVX-512 F/BW, 3 AVX-512 VNNI, 4 tier 1
// with the 16-bit lanes), and the one the lane takes: the widest, but AVX2 on an AVX-512 CPU with MAYA_FORCE_AVX2=1
// (to compare the vector tiers)
int tier_mask() {
    static const int mask = [] {
        int t = 1;
#if defined(EXL3_X86)
        if (cpu_avx2_ok() && cpu_f16c()) t |= 2;
        if (cpu_avx512_exl3()) t |= 4;
        if ((t & 4) && cpu_avx512_vnni()) t |= 8;
        if (t & 2) t |= 1 << kTierW16;
#endif
        return t;
    }();
    return mask;
}
int detect_tier() {
    const int t = tier_mask();
    const char* f = std::getenv("MAYA_FORCE_AVX2");
    if ((t & 4) && !(f != nullptr && f[0] == '1')) return (t & 8) ? 3 : 2;
    return (t & 2) ? 1 : 0;
}

bool avx2_shuf();   // MAYA_EXL3_AVX2_SHUF (below)

template <int K2>
void band_on(int tier, const Exl3Part& m, const float* xh, int tc0, int ks0, int ks1, float* acc) {
#if defined(EXL3_X86)
    if (tier == 3) {
        vnni::band_avx512<K2>(m, xh, tc0, ks0, ks1, acc);
        return;
    }
    if (tier == 2) {
        avx512::band_avx512<K2>(m, xh, tc0, ks0, ks1, acc);
        return;
    }
    if (tier == kTierW16) {
        band_avx2<K2, true>(m, xh, tc0, ks0, ks1, acc);
        return;
    }
    if (tier == 1 && avx2_shuf()) {
        band_avx2_any<K2, true>(m, &xh, 1, tc0, ks0, ks1, &acc);
        return;
    }
    if (tier >= 1) {
        band_avx2<K2>(m, xh, tc0, ks0, ks1, acc);
        return;
    }
#endif
    band_scalar<K2>(m, xh, tc0, ks0, ks1, acc);
}

// n activations (1..kExl3CpuMaxN) on one band
template <int K2>
void band_on_n(int tier, const Exl3Part& m, const float* const* xh, int n, int tc0, int ks0, int ks1,
               float* const* acc) {
#if defined(EXL3_X86)
    if (tier == 3 && n > 1) {
        switch (n) {
            case 2: vnni::band_avx512_n<K2, 2>(m, xh, tc0, ks0, ks1, acc); return;
            case 3: vnni::band_avx512_n<K2, 3>(m, xh, tc0, ks0, ks1, acc); return;
            case 4: vnni::band_avx512_n<K2, 4>(m, xh, tc0, ks0, ks1, acc); return;
            case 5: vnni::band_avx512_n<K2, 5>(m, xh, tc0, ks0, ks1, acc); return;
            case 6: vnni::band_avx512_n<K2, 6>(m, xh, tc0, ks0, ks1, acc); return;
            case 7: vnni::band_avx512_n<K2, 7>(m, xh, tc0, ks0, ks1, acc); return;
            default: vnni::band_avx512_n<K2, 8>(m, xh, tc0, ks0, ks1, acc); return;
        }
    }
    if (tier == 2 && n > 1) {
        switch (n) {
            case 2: avx512::band_avx512_n<K2, 2>(m, xh, tc0, ks0, ks1, acc); return;
            case 3: avx512::band_avx512_n<K2, 3>(m, xh, tc0, ks0, ks1, acc); return;
            case 4: avx512::band_avx512_n<K2, 4>(m, xh, tc0, ks0, ks1, acc); return;
            case 5: avx512::band_avx512_n<K2, 5>(m, xh, tc0, ks0, ks1, acc); return;
            case 6: avx512::band_avx512_n<K2, 6>(m, xh, tc0, ks0, ks1, acc); return;
            case 7: avx512::band_avx512_n<K2, 7>(m, xh, tc0, ks0, ks1, acc); return;
            default: avx512::band_avx512_n<K2, 8>(m, xh, tc0, ks0, ks1, acc); return;
        }
    }
    if (tier == kTierW16 && (n == 2 || n == 3)) {   // (4 or more: the 32-bit kernels below, as band_avx2_n says)
        if (n == 2) band_avx2_n<K2, 2, true>(m, xh, tc0, ks0, ks1, acc);
        else band_avx2_n<K2, 3, true>(m, xh, tc0, ks0, ks1, acc);
        return;
    }
    if (tier == 1 && n > 1 && avx2_shuf()) {
        band_avx2_any<K2, true>(m, xh, n, tc0, ks0, ks1, acc);
        return;
    }
    if (tier >= 1 && n > 1) {
        switch (n) {
            case 2: band_avx2_n<K2, 2>(m, xh, tc0, ks0, ks1, acc); return;
            case 3: band_avx2_n<K2, 3>(m, xh, tc0, ks0, ks1, acc); return;
            case 4: band_avx2_n<K2, 4>(m, xh, tc0, ks0, ks1, acc); return;
            case 5: band_avx2_n<K2, 5>(m, xh, tc0, ks0, ks1, acc); return;
            case 6: band_avx2_n<K2, 6>(m, xh, tc0, ks0, ks1, acc); return;
            case 7: band_avx2_n<K2, 7>(m, xh, tc0, ks0, ks1, acc); return;
            default: band_avx2_n<K2, 8>(m, xh, tc0, ks0, ks1, acc); return;
        }
    }
#endif
    for (int i = 0; i < n; ++i) band_on<K2>(tier, m, xh[i], tc0, ks0, ks1, acc[i]);
}

#if defined(EXL3_AMX_COMPILED)
namespace amx_k8 {

alignas(64) static constexpr int32_t kIx0[16] = {0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28};
alignas(64) static constexpr int32_t kIx1[16] = {1, 5, 9, 13, 17, 21, 25, 29, 1, 5, 9, 13, 17, 21, 25, 29};
alignas(64) static constexpr int32_t kIx2[16] = {2, 6, 10, 14, 18, 22, 26, 30, 2, 6, 10, 14, 18, 22, 26, 30};
alignas(64) static constexpr int32_t kIx3[16] = {3, 7, 11, 15, 19, 23, 27, 31, 3, 7, 11, 15, 19, 23, 27, 31};
alignas(64) static constexpr int32_t kIxr[16] = {7, 0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6};
constexpr int8_t kZ = (int8_t) 0x80;
alignas(64) static constexpr int8_t kShufHiLo[64] = {
    2, 3, kZ, kZ, 6, 7, kZ, kZ, 10, 11, kZ, kZ, 14, 15, kZ, kZ,
    2, 3, kZ, kZ, 6, 7, kZ, kZ, 10, 11, kZ, kZ, 14, 15, kZ, kZ,
    0, 1, kZ, kZ, 4, 5, kZ, kZ,  8,  9, kZ, kZ, 12, 13, kZ, kZ,
    0, 1, kZ, kZ, 4, 5, kZ, kZ,  8,  9, kZ, kZ, 12, 13, kZ, kZ,
};
alignas(64) static constexpr int8_t kShuf24_8[64] = {
    3, 0, kZ, kZ, 7, 4, kZ, kZ, 11,  8, kZ, kZ, 15, 12, kZ, kZ,
    3, 0, kZ, kZ, 7, 4, kZ, kZ, 11,  8, kZ, kZ, 15, 12, kZ, kZ,
    1, 2, kZ, kZ, 5, 6, kZ, kZ,  9, 10, kZ, kZ, 13, 14, kZ, kZ,
    1, 2, kZ, kZ, 5, 6, kZ, kZ,  9, 10, kZ, kZ, 13, 14, kZ, kZ,
};

struct alignas(64) AmxTileCfg {
    uint8_t palette_id = 1;
    uint8_t start_row = 0;
    uint8_t reserved[14] = {};
    uint16_t colsb[16] = {};
    uint8_t rows[16] = {};
};

EXL3_AVX512_VBMI2 static void rows_k8_odd_tail(const Exl3Part& m, const float* const* xh, int n, int ks, int t0,
                                                int t1, float* const* acc, int out_t0, bool first_ks) {
    const int ld = m.n / 16;
    const size_t row_words = (size_t) ld * 32;
    const uint32_t* row = m.trellis + (size_t) ks * row_words;
    const __m512i mult = _mm512_set1_epi32((int) kMul1);
    const __m512i ones = _mm512_set1_epi8(1);
    const __m512i sh_hl = _mm512_load_si512(kShufHiLo);
    const __m512i sh_24 = _mm512_load_si512(kShuf24_8);
    const __m512i ix0 = _mm512_load_si512(kIx0), ix1 = _mm512_load_si512(kIx1);
    const __m512i ix2 = _mm512_load_si512(kIx2), ix3 = _mm512_load_si512(kIx3);
    const __m512i ixr = _mm512_load_si512(kIxr);
    const __mmask32 k55 = (__mmask32) 0x00005555u;
    const __m512i z = _mm512_setzero_si512();
    alignas(64) float xk[16][16];
    for (int r = 0; r < 16; ++r)
        for (int i = 0; i < n; ++i) xk[r][i] = xh[i][ks * 16 + r];
    for (int t = t0; t < t1; ++t) {
        const uint32_t* wp = row + (size_t) t * 32;
        const __m512i p0 = _mm512_loadu_si512(wp), p1 = _mm512_loadu_si512(wp + 16);
        const __m512i A0 = _mm512_permutex2var_epi32(p0, ix0, p1);
        const __m512i A1 = _mm512_permutex2var_epi32(p0, ix1, p1);
        const __m512i A2 = _mm512_permutex2var_epi32(p0, ix2, p1);
        const __m512i A3 = _mm512_permutex2var_epi32(p0, ix3, p1);
        const __m512i A3r = _mm512_permutexvar_epi32(ixr, A3);
        const __m512i uA0 = _mm512_shrdi_epi32(A0, A3r, 4), uA1 = _mm512_shrdi_epi32(A1, A0, 4);
        const __m512i uA2 = _mm512_shrdi_epi32(A2, A1, 4), uA3 = _mm512_shrdi_epi32(A3, A2, 4);
        const __m512i uA3r = _mm512_permutexvar_epi32(ixr, uA3);
        __m512 a[16];
        if (first_ks) {
            for (int i = 0; i < n; ++i) a[i] = _mm512_setzero_ps();
        } else {
            for (int i = 0; i < n; ++i) a[i] = _mm512_loadu_ps(acc[i] + (t - out_t0) * 16);
        }
#define EXL3_AMX_ODD_STEP(st, r) do { \
            const __m512 _f = _mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_mullo_epi32((st), mult), ones)); \
            for (int _i = 0; _i < n; ++_i) a[_i] = _mm512_fmadd_ps(_f, _mm512_set1_ps(xk[(r)][_i]), a[_i]); \
        } while (0)
        EXL3_AMX_ODD_STEP(_mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, uA0, uA3r), sh_24), 0);
        EXL3_AMX_ODD_STEP(_mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, A0,  A3r),  sh_24), 1);
        EXL3_AMX_ODD_STEP(_mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, uA1, uA0),  sh_24), 2);
        EXL3_AMX_ODD_STEP(_mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, A1,  A0),   sh_24), 3);
        EXL3_AMX_ODD_STEP(_mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, uA2, uA1),  sh_24), 4);
        EXL3_AMX_ODD_STEP(_mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, A2,  A1),   sh_24), 5);
        EXL3_AMX_ODD_STEP(_mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, uA3, uA2),  sh_24), 6);
        EXL3_AMX_ODD_STEP(_mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, A3,  A2),   sh_24), 7);
        EXL3_AMX_ODD_STEP(_mm512_shuffle_epi8(uA0, sh_hl), 8);
        EXL3_AMX_ODD_STEP(_mm512_shuffle_epi8(A0,  sh_hl), 9);
        EXL3_AMX_ODD_STEP(_mm512_shuffle_epi8(uA1, sh_hl), 10);
        EXL3_AMX_ODD_STEP(_mm512_shuffle_epi8(A1,  sh_hl), 11);
        EXL3_AMX_ODD_STEP(_mm512_shuffle_epi8(uA2, sh_hl), 12);
        EXL3_AMX_ODD_STEP(_mm512_shuffle_epi8(A2,  sh_hl), 13);
        EXL3_AMX_ODD_STEP(_mm512_shuffle_epi8(uA3, sh_hl), 14);
        EXL3_AMX_ODD_STEP(_mm512_shuffle_epi8(A3,  sh_hl), 15);
#undef EXL3_AMX_ODD_STEP
        for (int i = 0; i < n; ++i) _mm512_storeu_ps(acc[i] + (t - out_t0) * 16, a[i]);
    }
}

// Opt-in AMX-BF16 K2=8 kernel for n in [1, 16]: decodes trellis pairs into BF16 B-tiles and runs tdpbf16ps.
// Handles arbitrary [ks0, ks1) (even pairs on AMX + odd trailing slice on AVX-512) and arbitrary [t0, t1) + out_t0.
EXL3_AVX512_AMX void rows_k8_amx_fast(const Exl3Part& m, const float* const* xh, int n, int ks0, int ks1, int t0,
                                      int t1, float* const* acc, int out_t0 = 0) {
    if (ks0 >= ks1 || n <= 0) {
        for (int i = 0; i < n; ++i)
            for (int t = t0; t < t1; ++t) _mm512_storeu_ps(acc[i] + (t - out_t0) * 16, _mm512_setzero_ps());
        return;
    }
    const int ld = m.n / 16;
    const size_t row_words = (size_t) ld * 32;
    const int ks_even_end = ks0 + ((ks1 - ks0) & ~1);
    if (ks_even_end > ks0) {
        alignas(64) AmxTileCfg cfg{};
        cfg.palette_id = 1;
        const uint8_t nrows = (uint8_t) n;
        cfg.rows[0] = nrows; cfg.colsb[0] = 64;
        cfg.rows[1] = nrows; cfg.colsb[1] = 64;
        cfg.rows[2] = nrows; cfg.colsb[2] = 64;
        cfg.rows[3] = 16;    cfg.colsb[3] = 64;
        cfg.rows[4] = 16;    cfg.colsb[4] = 64;
        _tile_loadconfig(&cfg);

        const __m512i mult = _mm512_set1_epi32((int) kMul1);
        const __m512i ones = _mm512_set1_epi8(1);
        const __m512i sh_hl = _mm512_load_si512(kShufHiLo);
        const __m512i sh_24 = _mm512_load_si512(kShuf24_8);
        const __m512i ix0 = _mm512_load_si512(kIx0), ix1 = _mm512_load_si512(kIx1);
        const __m512i ix2 = _mm512_load_si512(kIx2), ix3 = _mm512_load_si512(kIx3);
        const __m512i ixr = _mm512_load_si512(kIxr);
        const __mmask32 k55 = (__mmask32) 0x00005555u;
        const __m512i z = _mm512_setzero_si512();
        const __m512i hi_mask = _mm512_set1_epi32((int) 0xFFFF0000u);
        const __m512i round_bias = _mm512_set1_epi32(0x7FFF);

#define dec_pair_fast(s0_, s1_, dst_) do { \
            const __m512i _s0 = (s0_); \
            const __m512i _s1 = (s1_); \
            const __m512i f0 = _mm512_castps_si512(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_mullo_epi32(_s0, mult), ones))); \
            const __m512i f1 = _mm512_castps_si512(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(z, _mm512_mullo_epi32(_s1, mult), ones))); \
            const __m512i lo = _mm512_srli_epi32(_mm512_add_epi32(f0, round_bias), 16); \
            const __m512i hi = _mm512_add_epi32(f1, round_bias); \
            _mm512_store_si512((dst_), _mm512_ternarylogic_epi32(hi_mask, hi, lo, 0xCA)); \
        } while (0)

        alignas(64) uint16_t Abuf[16][16][32];
        alignas(64) uint32_t B0[16 * 16], B1[16 * 16];
        alignas(64) float C0[16 * 16], C1[16 * 16];

        for (int k0 = ks0; k0 < ks_even_end; k0 += 32) {
            const int k1 = std::min(ks_even_end, k0 + 32);
            const int npairs = (k1 - k0) / 2;
            const bool first_k = (k0 == ks0);
            for (int p = 0; p < npairs; ++p) {
                const int ka = (k0 + 2 * p) * 16;
                for (int i = 0; i < n; ++i) {
                    const __m512 x0 = _mm512_loadu_ps(xh[i] + ka);
                    const __m512 x1 = _mm512_loadu_ps(xh[i] + ka + 16);
                    _mm512_store_si512(Abuf[p][i], (__m512i) _mm512_cvtne2ps_pbh(x1, x0));
                }
            }
            int t = t0;
            for (; t + 1 < t1; t += 2) {
                if (first_k) {
                    _tile_zero(0);
                    _tile_zero(1);
                } else {
                    for (int i = 0; i < n; ++i) {
                        _mm512_store_ps(C0 + i * 16, _mm512_loadu_ps(acc[i] + (t - out_t0) * 16));
                        _mm512_store_ps(C1 + i * 16, _mm512_loadu_ps(acc[i] + (t + 1 - out_t0) * 16));
                    }
                    _tile_loadd(0, C0, 64);
                    _tile_loadd(1, C1, 64);
                }
                const uint32_t* wA = m.trellis + (size_t) k0 * row_words + (size_t) t * 32;
                for (int p = 0; p < npairs; ++p, wA += 2 * row_words) {
                    if (p + 2 < npairs) {
                        const char* pf = (const char*) (wA + 4 * row_words);
                        _mm_prefetch(pf, _MM_HINT_T0); _mm_prefetch(pf + 64, _MM_HINT_T0);
                        _mm_prefetch(pf + 128, _MM_HINT_T0); _mm_prefetch(pf + 192, _MM_HINT_T0);
                    }
                    const uint32_t* w[2] = {wA, wA + row_words};
                    for (int half = 0; half < 2; ++half) {
                        const uint32_t* wpA = w[half];
                        const uint32_t* wpB = wpA + 32;
                        const __m512i pA0 = _mm512_loadu_si512(wpA), pA1 = _mm512_loadu_si512(wpA + 16);
                        const __m512i pB0 = _mm512_loadu_si512(wpB), pB1 = _mm512_loadu_si512(wpB + 16);
                        const __m512i A0 = _mm512_permutex2var_epi32(pA0, ix0, pA1), B0v = _mm512_permutex2var_epi32(pB0, ix0, pB1);
                        const __m512i A1 = _mm512_permutex2var_epi32(pA0, ix1, pA1), B1v = _mm512_permutex2var_epi32(pB0, ix1, pB1);
                        const __m512i A2 = _mm512_permutex2var_epi32(pA0, ix2, pA1), B2v = _mm512_permutex2var_epi32(pB0, ix2, pB1);
                        const __m512i A3 = _mm512_permutex2var_epi32(pA0, ix3, pA1), B3v = _mm512_permutex2var_epi32(pB0, ix3, pB1);
                        const __m512i A3r = _mm512_permutexvar_epi32(ixr, A3), B3r = _mm512_permutexvar_epi32(ixr, B3v);
                        const __m512i uA0 = _mm512_shrdi_epi32(A0, A3r, 4), uB0 = _mm512_shrdi_epi32(B0v, B3r, 4);
                        const __m512i uA1 = _mm512_shrdi_epi32(A1, A0, 4),  uB1 = _mm512_shrdi_epi32(B1v, B0v, 4);
                        const __m512i uA2 = _mm512_shrdi_epi32(A2, A1, 4),  uB2 = _mm512_shrdi_epi32(B2v, B1v, 4);
                        const __m512i uA3 = _mm512_shrdi_epi32(A3, A2, 4),  uB3 = _mm512_shrdi_epi32(B3v, B2v, 4);
                        const __m512i uA3r = _mm512_permutexvar_epi32(ixr, uA3), uB3r = _mm512_permutexvar_epi32(ixr, uB3);
                        uint32_t* bA = B0 + half * 8 * 16;
                        uint32_t* bB = B1 + half * 8 * 16;
                        dec_pair_fast(_mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, uA0, uA3r), sh_24), _mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, A0, A3r), sh_24), bA + 0 * 16);
                        dec_pair_fast(_mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, uA1, uA0), sh_24),  _mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, A1, A0), sh_24),  bA + 1 * 16);
                        dec_pair_fast(_mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, uA2, uA1), sh_24),  _mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, A2, A1), sh_24),  bA + 2 * 16);
                        dec_pair_fast(_mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, uA3, uA2), sh_24),  _mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, A3, A2), sh_24),  bA + 3 * 16);
                        dec_pair_fast(_mm512_shuffle_epi8(uA0, sh_hl), _mm512_shuffle_epi8(A0, sh_hl), bA + 4 * 16);
                        dec_pair_fast(_mm512_shuffle_epi8(uA1, sh_hl), _mm512_shuffle_epi8(A1, sh_hl), bA + 5 * 16);
                        dec_pair_fast(_mm512_shuffle_epi8(uA2, sh_hl), _mm512_shuffle_epi8(A2, sh_hl), bA + 6 * 16);
                        dec_pair_fast(_mm512_shuffle_epi8(uA3, sh_hl), _mm512_shuffle_epi8(A3, sh_hl), bA + 7 * 16);
                        dec_pair_fast(_mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, uB0, uB3r), sh_24), _mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, B0v, B3r), sh_24), bB + 0 * 16);
                        dec_pair_fast(_mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, uB1, uB0), sh_24),  _mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, B1v, B0v), sh_24), bB + 1 * 16);
                        dec_pair_fast(_mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, uB2, uB1), sh_24),  _mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, B2v, B1v), sh_24), bB + 2 * 16);
                        dec_pair_fast(_mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, uB3, uB2), sh_24),  _mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, B3v, B2v), sh_24), bB + 3 * 16);
                        dec_pair_fast(_mm512_shuffle_epi8(uB0, sh_hl), _mm512_shuffle_epi8(B0v, sh_hl), bB + 4 * 16);
                        dec_pair_fast(_mm512_shuffle_epi8(uB1, sh_hl), _mm512_shuffle_epi8(B1v, sh_hl), bB + 5 * 16);
                        dec_pair_fast(_mm512_shuffle_epi8(uB2, sh_hl), _mm512_shuffle_epi8(B2v, sh_hl), bB + 6 * 16);
                        dec_pair_fast(_mm512_shuffle_epi8(uB3, sh_hl), _mm512_shuffle_epi8(B3v, sh_hl), bB + 7 * 16);
                    }
                    _tile_loadd(2, Abuf[p][0], 64);
                    _tile_loadd(3, B0, 64);
                    _tile_dpbf16ps(0, 2, 3);
                    _tile_loadd(4, B1, 64);
                    _tile_dpbf16ps(1, 2, 4);
                }
                _tile_stored(0, C0, 64);
                _tile_stored(1, C1, 64);
                for (int i = 0; i < n; ++i) {
                    _mm512_storeu_ps(acc[i] + (t - out_t0) * 16, _mm512_load_ps(C0 + i * 16));
                    _mm512_storeu_ps(acc[i] + (t + 1 - out_t0) * 16, _mm512_load_ps(C1 + i * 16));
                }
            }
            for (; t < t1; ++t) {
                if (first_k) {
                    _tile_zero(0);
                } else {
                    for (int i = 0; i < n; ++i)
                        _mm512_store_ps(C0 + i * 16, _mm512_loadu_ps(acc[i] + (t - out_t0) * 16));
                    _tile_loadd(0, C0, 64);
                }
                const uint32_t* wA = m.trellis + (size_t) k0 * row_words + (size_t) t * 32;
                for (int p = 0; p < npairs; ++p, wA += 2 * row_words) {
                    const uint32_t* w[2] = {wA, wA + row_words};
                    for (int half = 0; half < 2; ++half) {
                        const uint32_t* wpA = w[half];
                        const __m512i pA0 = _mm512_loadu_si512(wpA), pA1 = _mm512_loadu_si512(wpA + 16);
                        const __m512i A0 = _mm512_permutex2var_epi32(pA0, ix0, pA1);
                        const __m512i A1 = _mm512_permutex2var_epi32(pA0, ix1, pA1);
                        const __m512i A2 = _mm512_permutex2var_epi32(pA0, ix2, pA1);
                        const __m512i A3 = _mm512_permutex2var_epi32(pA0, ix3, pA1);
                        const __m512i A3r = _mm512_permutexvar_epi32(ixr, A3);
                        const __m512i uA0 = _mm512_shrdi_epi32(A0, A3r, 4), uA1 = _mm512_shrdi_epi32(A1, A0, 4);
                        const __m512i uA2 = _mm512_shrdi_epi32(A2, A1, 4), uA3 = _mm512_shrdi_epi32(A3, A2, 4);
                        const __m512i uA3r = _mm512_permutexvar_epi32(ixr, uA3);
                        uint32_t* bA = B0 + half * 8 * 16;
                        dec_pair_fast(_mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, uA0, uA3r), sh_24), _mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, A0, A3r), sh_24), bA + 0 * 16);
                        dec_pair_fast(_mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, uA1, uA0), sh_24),  _mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, A1, A0), sh_24),  bA + 1 * 16);
                        dec_pair_fast(_mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, uA2, uA1), sh_24),  _mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, A2, A1), sh_24),  bA + 2 * 16);
                        dec_pair_fast(_mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, uA3, uA2), sh_24),  _mm512_shuffle_epi8(_mm512_mask_blend_epi16(k55, A3, A2), sh_24),  bA + 3 * 16);
                        dec_pair_fast(_mm512_shuffle_epi8(uA0, sh_hl), _mm512_shuffle_epi8(A0, sh_hl), bA + 4 * 16);
                        dec_pair_fast(_mm512_shuffle_epi8(uA1, sh_hl), _mm512_shuffle_epi8(A1, sh_hl), bA + 5 * 16);
                        dec_pair_fast(_mm512_shuffle_epi8(uA2, sh_hl), _mm512_shuffle_epi8(A2, sh_hl), bA + 6 * 16);
                        dec_pair_fast(_mm512_shuffle_epi8(uA3, sh_hl), _mm512_shuffle_epi8(A3, sh_hl), bA + 7 * 16);
                    }
                    _tile_loadd(2, Abuf[p][0], 64);
                    _tile_loadd(3, B0, 64);
                    _tile_dpbf16ps(0, 2, 3);
                }
                _tile_stored(0, C0, 64);
                for (int i = 0; i < n; ++i)
                    _mm512_storeu_ps(acc[i] + (t - out_t0) * 16, _mm512_load_ps(C0 + i * 16));
            }
        }
        #undef dec_pair_fast
        _tile_release();
    }
    if (ks_even_end < ks1)
        rows_k8_odd_tail(m, xh, n, ks_even_end, t0, t1, acc, out_t0, ks_even_end == ks0);
}

}  // namespace amx_k8
#endif

// a split-K piece's tile columns [t0, t1) for n activations (1..kExl3CpuMaxN); the scalar loop: each band's
// band_scalar (t0, t1 multiples of 8 there)
template <int K2>
void rows_on_n(int tier, const Exl3Part& m, const float* const* xh, int n, int ks0, int ks1, int t0, int t1,
               float* const* acc) {
#if defined(EXL3_X86)
    if (tier == 3) {
        if constexpr (K2 == 8) {
            if (use_vbmi2_k8()) {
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
        }
        switch (n) {
            case 1: vnni::rows_avx512_n<K2, 1>(m, xh, ks0, ks1, t0, t1, acc); return;
            case 2: vnni::rows_avx512_n<K2, 2>(m, xh, ks0, ks1, t0, t1, acc); return;
            case 3: vnni::rows_avx512_n<K2, 3>(m, xh, ks0, ks1, t0, t1, acc); return;
            case 4: vnni::rows_avx512_n<K2, 4>(m, xh, ks0, ks1, t0, t1, acc); return;
            case 5: vnni::rows_avx512_n<K2, 5>(m, xh, ks0, ks1, t0, t1, acc); return;
            case 6: vnni::rows_avx512_n<K2, 6>(m, xh, ks0, ks1, t0, t1, acc); return;
            case 7: vnni::rows_avx512_n<K2, 7>(m, xh, ks0, ks1, t0, t1, acc); return;
            default: vnni::rows_avx512_n<K2, 8>(m, xh, ks0, ks1, t0, t1, acc); return;
        }
    }
    if (tier == 2) {
        switch (n) {
            case 1: avx512::rows_avx512_n<K2, 1>(m, xh, ks0, ks1, t0, t1, acc); return;
            case 2: avx512::rows_avx512_n<K2, 2>(m, xh, ks0, ks1, t0, t1, acc); return;
            case 3: avx512::rows_avx512_n<K2, 3>(m, xh, ks0, ks1, t0, t1, acc); return;
            case 4: avx512::rows_avx512_n<K2, 4>(m, xh, ks0, ks1, t0, t1, acc); return;
            case 5: avx512::rows_avx512_n<K2, 5>(m, xh, ks0, ks1, t0, t1, acc); return;
            case 6: avx512::rows_avx512_n<K2, 6>(m, xh, ks0, ks1, t0, t1, acc); return;
            case 7: avx512::rows_avx512_n<K2, 7>(m, xh, ks0, ks1, t0, t1, acc); return;
            default: avx512::rows_avx512_n<K2, 8>(m, xh, ks0, ks1, t0, t1, acc); return;
        }
    }
    if (tier == kTierW16 && n <= 3) {   // (4 or more: the 32-bit kernels below, as band_avx2_n says)
        switch (n) {
            case 1: rows_avx2_n<K2, 1, true>(m, xh, ks0, ks1, t0, t1, acc); return;
            case 2: rows_avx2_n<K2, 2, true>(m, xh, ks0, ks1, t0, t1, acc); return;
            default: rows_avx2_n<K2, 3, true>(m, xh, ks0, ks1, t0, t1, acc); return;
        }
    }
    if (tier == 1 && avx2_shuf()) {
        rows_avx2_any<K2, true>(m, xh, n, ks0, ks1, t0, t1, acc);
        return;
    }
    if (tier >= 1) {
        switch (n) {
            case 1: rows_avx2_n<K2, 1>(m, xh, ks0, ks1, t0, t1, acc); return;
            case 2: rows_avx2_n<K2, 2>(m, xh, ks0, ks1, t0, t1, acc); return;
            case 3: rows_avx2_n<K2, 3>(m, xh, ks0, ks1, t0, t1, acc); return;
            case 4: rows_avx2_n<K2, 4>(m, xh, ks0, ks1, t0, t1, acc); return;
            case 5: rows_avx2_n<K2, 5>(m, xh, ks0, ks1, t0, t1, acc); return;
            case 6: rows_avx2_n<K2, 6>(m, xh, ks0, ks1, t0, t1, acc); return;
            case 7: rows_avx2_n<K2, 7>(m, xh, ks0, ks1, t0, t1, acc); return;
            default: rows_avx2_n<K2, 8>(m, xh, ks0, ks1, t0, t1, acc); return;
        }
    }
#endif
    for (int i = 0; i < n; ++i)
        for (int c0 = 16 * t0; c0 < 16 * t1; c0 += 128) band_scalar<K2>(m, xh[i], c0 / 16, ks0, ks1, acc[i] + c0);
}

// every bitrate the lane takes (exl3_cpu_k2_ok): K 1..8 and the half-integer 1.5 / 2.5 / 3.5
#define EXL3_LANE_K2(X) X(2) X(3) X(4) X(5) X(6) X(7) X(8) X(10) X(12) X(14) X(16)

// MAYA_EXL3_AVX2_SHUF: -1 until the first AVX2 call reads it (avx2_shuf), then 0 or 1; exl3_cpu_set_avx2_shuf sets it
std::atomic<int> g_avx2_shuf{-1};
// the variable, read once: 1 (its first character) on a CPU with the AVX2 tier turns the byte moves on if every
// bitrate's start check finds no output differing (else they stay off); one line on stderr whenever it is set
int avx2_shuf_env() {
    const char* v = std::getenv("MAYA_EXL3_AVX2_SHUF");
    if (v == nullptr || v[0] != '1') return 0;
#if defined(EXL3_X86)
    if ((tier_mask() & 2) != 0) {
        size_t differ = 0, compared = 0;
#define EXL3_CASE(K2) avx2_shuf_check<K2>(differ, compared);
        EXL3_LANE_K2(EXL3_CASE)
#undef EXL3_CASE
        std::fprintf(stderr, "EXL3 CPU lane: MAYA_EXL3_AVX2_SHUF=1, the AVX2 tier's byte-aligned windows by byte "
                             "shuffles: start check %zu of %zu outputs differ - %s%s\n", differ, compared,
                     differ == 0 ? "on" : "left off", detect_tier() == 1 ? "" : " (the lane runs another tier)");
        return differ == 0 ? 1 : 0;
    }
#endif
    std::fprintf(stderr, "EXL3 CPU lane: MAYA_EXL3_AVX2_SHUF=1 has no effect here (no AVX2 tier)\n");
    return 0;
}
bool avx2_shuf() {
    int v = g_avx2_shuf.load(std::memory_order_relaxed);
    if (v < 0) {
        static const int env = avx2_shuf_env();
        int unread = -1;
        g_avx2_shuf.compare_exchange_strong(unread, env, std::memory_order_relaxed);
        v = g_avx2_shuf.load(std::memory_order_relaxed);
    }
    return v != 0;
}

void band_acc_tier(int tier, const Exl3Part& m, const float* xh, int c0, int ks0, int ks1, float* acc) {
    const int tc0 = c0 / 16;
    switch (m.k2) {
#define EXL3_CASE(K2) case K2: band_on<K2>(tier, m, xh, tc0, ks0, ks1, acc); break;
        EXL3_LANE_K2(EXL3_CASE)
#undef EXL3_CASE
        default:
            for (int i = 0; i < 128; ++i) acc[i] = 0.0f;
    }
}

void band_acc_n_tier(int tier, const Exl3Part& m, const float* const* xh, int n, int c0, int ks0, int ks1,
                     float* const* acc) {
    const int tc0 = c0 / 16;
#if defined(EXL3_AMX_COMPILED)
    if (tier == 3 && m.k2 == 8 && n >= 6 && use_amx_k8()) {
        for (int i0 = 0; i0 < n;) {
            const int rem = n - i0;
            if (rem >= 6) {
                const int c = std::min(16, rem);
                amx_k8::rows_k8_amx_fast(m, xh + i0, c, ks0, ks1, tc0, tc0 + 8, acc + i0, tc0);
                i0 += c;
            } else {
                band_on_n<8>(tier, m, xh + i0, rem, tc0, ks0, ks1, acc + i0);
                i0 += rem;
            }
        }
        return;
    }
#endif
    for (int i0 = 0; i0 < n; i0 += kExl3CpuMaxN) {
        const int c = std::min(kExl3CpuMaxN, n - i0);
        switch (m.k2) {
#define EXL3_CASE(K2) case K2: band_on_n<K2>(tier, m, xh + i0, c, tc0, ks0, ks1, acc + i0); break;
            EXL3_LANE_K2(EXL3_CASE)
#undef EXL3_CASE
            default:
                for (int i = 0; i < c; ++i)
                    for (int j = 0; j < 128; ++j) acc[i0 + i][j] = 0.0f;
        }
    }
}

// the tier the lane's calls take: exl3_cpu_tier(), the AVX2 tier as kTierW16 while exl3_cpu_set_w16 is on
int lane_tier() {
    const int t = exl3_cpu_tier();
    return t == 1 && g_w16.load(std::memory_order_relaxed) ? kTierW16 : t;
}

}  // namespace

int exl3_cpu_tier() {
    static const int tier = detect_tier();
    return tier;
}

bool exl3_cpu_avx2_shuf() { return avx2_shuf(); }

void exl3_cpu_set_avx2_shuf(bool on) { g_avx2_shuf.store(on ? 1 : 0, std::memory_order_relaxed); }

bool exl3_cpu_vector() { return exl3_cpu_tier() > 0; }

bool exl3_cpu_available() { return true; }

float exl3_cpu_prepare_block(const uint16_t* suh, const float* x, float* xh) {
#if defined(EXL3_X86)
    if (exl3_cpu_tier() >= 2) return prepare_block_avx512(suh, x, xh);
    if (exl3_cpu_tier() == 1) return prepare_block_avx2(suh, x, xh);
#endif
    for (int i = 0; i < 128; ++i) xh[i] = x[i] * f32_from_f16(suh[i]);
    had128(xh);
    double sum = 0.0;
    for (int i = 0; i < 128; ++i) sum += xh[i];
    return (float) sum;
}

float exl3_cpu_prepare(const Exl3Part& m, const float* x, float* xh) {
    double sum = 0.0;
    for (int b = 0; b < m.k; b += 128) sum += exl3_cpu_prepare_block(m.suh + b, x + b, xh + b);
    return (float) sum;
}

void exl3_cpu_band_acc(const Exl3Part& m, const float* xh, int c0, int ks0, int ks1, float* acc) {
    band_acc_tier(lane_tier(), m, xh, c0, ks0, ks1, acc);
}

void exl3_cpu_band_acc_n(const Exl3Part& m, const float* const* xh, int n, int c0, int ks0, int ks1,
                         float* const* acc) {
    band_acc_n_tier(lane_tier(), m, xh, n, c0, ks0, ks1, acc);
}

bool exl3_cpu_band_acc_on(int tier, const Exl3Part& m, const float* const* xh, int n, int c0, int ks0, int ks1,
                          float* const* acc) {
    if (tier < 0 || tier > kTierW16 || ((tier_mask() >> tier) & 1) == 0 || n < 1) return false;
    if (n == 1) band_acc_tier(tier, m, xh[0], c0, ks0, ks1, acc[0]);
    else band_acc_n_tier(tier, m, xh, n, c0, ks0, ks1, acc);
    return true;
}

void exl3_cpu_set_w16(bool on) { g_w16.store(on, std::memory_order_relaxed); }

bool exl3_cpu_w16() { return lane_tier() == kTierW16; }

void exl3_cpu_rows_acc_cols_n(const Exl3Part& m, const float* const* xh, int n, int ks0, int ks1, int c0, int c1,
                              float* const* acc) {
    const int tier = lane_tier();
    const int t0 = c0 / 16, t1 = c1 / 16;
#if defined(EXL3_AMX_COMPILED)
    if (tier == 3 && m.k2 == 8 && n >= 6 && use_amx_k8()) {
        for (int i0 = 0; i0 < n;) {
            const int rem = n - i0;
            if (rem >= 6) {
                const int c = std::min(16, rem);
                amx_k8::rows_k8_amx_fast(m, xh + i0, c, ks0, ks1, t0, t1, acc + i0, 0);
                i0 += c;
            } else {
                rows_on_n<8>(tier, m, xh + i0, rem, ks0, ks1, t0, t1, acc + i0);
                i0 += rem;
            }
        }
        return;
    }
#endif
    for (int i0 = 0; i0 < n; i0 += kExl3CpuMaxN) {
        const int c = std::min(kExl3CpuMaxN, n - i0);
        switch (m.k2) {
#define EXL3_CASE(K2) case K2: rows_on_n<K2>(tier, m, xh + i0, c, ks0, ks1, t0, t1, acc + i0); break;
            EXL3_LANE_K2(EXL3_CASE)
#undef EXL3_CASE
            default:
                for (int i = 0; i < c; ++i)
                    for (int j = c0; j < c1; ++j) acc[i0 + i][j] = 0.0f;
        }
    }
}

void exl3_cpu_rows_acc_n(const Exl3Part& m, const float* const* xh, int n, int ks0, int ks1, float* const* acc) {
    exl3_cpu_rows_acc_cols_n(m, xh, n, ks0, ks1, 0, m.n, acc);
}

size_t exl3_cpu_gemm_scratch() { return (size_t) kGemmK * 128; }

void exl3_cpu_band_gemm(const Exl3Part& m, const float* const* xh, int n, int c0, int nb, float* const* acc,
                        float* wc) {
#if defined(EXL3_X86)
    if (exl3_cpu_tier() == 3) {
        switch (m.k2) {
#define EXL3_CASE(K2) case K2: vnni::band_gemm_avx512<K2>(m, xh, n, c0 / 16, nb, acc, wc); return;
            EXL3_LANE_K2(EXL3_CASE)
#undef EXL3_CASE
            default: break;
        }
    }
    if (exl3_cpu_tier() == 2) {
        switch (m.k2) {
#define EXL3_CASE(K2) case K2: avx512::band_gemm_avx512<K2>(m, xh, n, c0 / 16, nb, acc, wc); return;
            EXL3_LANE_K2(EXL3_CASE)
#undef EXL3_CASE
            default: break;
        }
    }
    if (lane_tier() == kTierW16) {
        switch (m.k2) {
#define EXL3_CASE(K2) case K2: band_gemm_avx2<K2, true>(m, xh, n, c0 / 16, nb, acc, wc); return;
            EXL3_LANE_K2(EXL3_CASE)
#undef EXL3_CASE
            default: break;
        }
    }
    if (exl3_cpu_tier() == 1 && avx2_shuf()) {
        switch (m.k2) {
#define EXL3_CASE(K2) case K2: band_gemm_avx2<K2, false, avx2_shuf_any<K2>()>(m, xh, n, c0 / 16, nb, acc, wc); return;
            EXL3_LANE_K2(EXL3_CASE)
#undef EXL3_CASE
            default: break;
        }
    }
    if (exl3_cpu_tier() >= 1) {
        switch (m.k2) {
#define EXL3_CASE(K2) case K2: band_gemm_avx2<K2>(m, xh, n, c0 / 16, nb, acc, wc); return;
            EXL3_LANE_K2(EXL3_CASE)
#undef EXL3_CASE
            default: break;
        }
    }
#endif
    (void) wc;
    for (int i = 0; i < n; ++i)
        for (int b = 0; b < nb; ++b) exl3_cpu_band_acc(m, xh[i], c0 + 128 * b, 0, m.k / 16, acc[i] + 128 * b);
}

void exl3_cpu_rows_acc(const Exl3Part& m, const float* xh, int ks0, int ks1, float* acc) {
    exl3_cpu_rows_acc_n(m, &xh, 1, ks0, ks1, &acc);
}

void exl3_cpu_band_out(const Exl3Part& m, const float* acc, float xsum, int c0, float* y) {
    const float ki = k_inv(), kz = k_zero() * xsum;
#if defined(EXL3_X86)
    if (exl3_cpu_tier() >= 2) {
        band_out_avx512(acc, ki, kz, m.svh + c0, y);
        return;
    }
    if (exl3_cpu_tier() == 1) {
        band_out_avx2(acc, ki, kz, m.svh + c0, y);
        return;
    }
#endif
    for (int i = 0; i < 128; ++i) y[i] = acc[i] * ki + kz;
    had128(y);
    for (int i = 0; i < 128; ++i) y[i] *= f32_from_f16(m.svh[c0 + i]);
}

void exl3_cpu_band(const Exl3Part& m, const float* xh, float xsum, int c0, float* y) {
    float acc[128];
    exl3_cpu_band_acc(m, xh, c0, 0, m.k / 16, acc);
    exl3_cpu_band_out(m, acc, xsum, c0, y);
}

}  // namespace maya::kernels::cpu
