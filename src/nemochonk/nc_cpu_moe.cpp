// Project Maya - nemochonk
//
// Runtime-dispatched INT8 MXFP4 MoE CPU lane (inspired by src/ds4/ds4_mx_kern.inc & ds4_gguf_cpu.cpp):
// - Quantizes F32 activations to block-32 INT8 in quad-interleaved layout (4x smaller cache footprint).
// - Decodes MXFP4 nibbles via shuffle LUT shifted by +12 -> u8 [0..24], computes exact integer block dots
//   using AVX-512VNNI (vpdpbusd), AVX-512BW (vpmaddubsw + vpmaddwd), AVX2 (vpmaddubsw + vpmaddwd), or scalar.
// - Processes up to 8 tokens per weight-row load (rows_n<1..8>), fuses clamped_relu2 + INT8 re-quantization
//   on stack (zero huge FP32 h_up buffer), skips all-zero 256-elem groups in down, and scales seamlessly
//   from 1 CPU socket (NH=1) to multi-socket NUMA row-split (NH=2..4).

#include "nc_cpu_moe.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__SYCL_DEVICE_ONLY__)
#define NC_MX_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

#if defined(NC_MX_X86) && !defined(MAYA_NO_AVXVNNI) && \
    ((defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11) || \
     (defined(__clang__) && __clang_major__ >= 12) || \
     (defined(_MSC_VER) && _MSC_VER >= 1930))
#define NC_MX_AVXVNNI 1
#endif

#if defined(NC_MX_X86) && (defined(__GNUC__) || defined(__clang__))
#define NC_MX_TARGET(s) __attribute__((target(s)))
#else
#define NC_MX_TARGET(s)
#endif

namespace nc {
namespace {

constexpr int kBlk = 32;
constexpr int kBlkBytes = 17;  // 1 E8M0 scale + 16 packed E2M1 bytes
constexpr int kCodes[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

inline float e8m0_half_f32(uint32_t c) {
    const uint32_t bits = (c >= 2u) ? ((c - 1u) << 23) : (0x00200000u << c);
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

struct E8m0Lut {
    float v[256];
    E8m0Lut() {
        for (int i = 0; i < 256; ++i) { v[i] = e8m0_half_f32((uint32_t) i); }
    }
};

inline const float * e8_lut() {
    static const E8m0Lut lut;
    return lut.v;
}

inline void cpu_relax_moe() {
#if defined(_MSC_VER)
    _mm_pause();
#elif defined(__x86_64__) || defined(_M_X64)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

inline int ctz64(uint64_t x) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
    unsigned long idx = 0;
    _BitScanForward64(&idx, x);
    return (int) idx;
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_ctzll(x);
#else
    int idx = 0;
    while ((x & 1u) == 0u) { x >>= 1; ++idx; }
    return idx;
#endif
}

inline float clamped_relu2_f32(float v) {
    if (v <= 0.0f) { return 0.0f; }
    if (v >= 160.0f) { return 256.0f; }
    const float t = 16.0f * std::tanh(v * 0.0625f);
    return t * t;
}

void clamped_relu2_vec_scalar(float * y, int n) {
    for (int i = 0; i < n; ++i) { y[i] = clamped_relu2_f32(y[i]); }
}

// Activation layout (for K % 256 == 0):
//   [0, K)             int8 q in quads of 4 blocks (128B/quad: 64B lo-16 of 4 blocks, 64B hi-16 of 4 blocks)
//   [K, K + K/8)       float dx[K/32] in 8-block group lane order {0, 2, 4, 6, 1, 3, 5, 7}
//   [K + K/8, K + K/4) int32 corr[K/32] = -12 * sum(q) in the same lane order
// Aligned up to 64 bytes so every slot starts on a cache-line boundary.
inline size_t mx_act_bytes(int k) {
    const size_t qbytes = (size_t) 128u * (size_t) ((k / kBlk + 3) / 4);
    const size_t groups = (size_t) ((k / kBlk + 7) / 8);
    const size_t raw    = qbytes + groups * 64u;
    return (raw + 63u) & ~size_t(63u);
}

inline int act_lane(int b) {
    return 8 * (b >> 3) + ((b & 7) & 1) * 4 + ((b & 7) >> 1);
}

inline int act_q_at(const uint8_t * act, int b, int j) {
    return reinterpret_cast<const int8_t *>(act)[(b >> 2) * 128 + (j >= 16 ? 64 : 0) + 16 * (b & 3) + (j & 15)];
}

void quant_blocks_scalar(const float * x, int b0, int b1, uint8_t * act, int k) {
    int8_t *  q    = reinterpret_cast<int8_t *>(act);
    const size_t qb = (size_t) 128u * (size_t) ((k / kBlk + 3) / 4);
    const size_t gr = (size_t) ((k / kBlk + 7) / 8);
    float *   dx   = reinterpret_cast<float *>(act + qb);
    int32_t * corr = reinterpret_cast<int32_t *>(act + qb + gr * 32u);
    for (int b = b0; b < b1; ++b, x += kBlk) {
        float am = 0.0f;
        for (int j = 0; j < kBlk; ++j) {
            const float a = std::fabs(x[j]);
            if (a > am) { am = a; }
        }
        int8_t * lo = q + (b >> 2) * 128 + 16 * (b & 3);
        int8_t * hi = lo + 64;
        int32_t s = 0;
        float sc = 0.0f;
        if (am > 1e-30f) {
            sc = am * (1.0f / 127.0f);
            const float inv = 127.0f / am;
            for (int j = 0; j < 16; ++j) {
                int q0 = (int) std::lrintf(x[j] * inv);
                int q1 = (int) std::lrintf(x[16 + j] * inv);
                if (q0 > 127) { q0 = 127; } else if (q0 < -127) { q0 = -127; }
                if (q1 > 127) { q1 = 127; } else if (q1 < -127) { q1 = -127; }
                lo[j] = (int8_t) q0;
                hi[j] = (int8_t) q1;
                s += q0 + q1;
            }
        } else {
            std::memset(lo, 0, 16);
            std::memset(hi, 0, 16);
        }
        const int lane = act_lane(b);
        dx[lane]   = sc;
        corr[lane] = -12 * s;
    }
}

void rows_q_scalar(const uint8_t * w, size_t rb, int k, int r0, int r1,
                   const uint8_t * const * act, int n, float * const * y, bool check_nz) {
    const float * e8 = e8_lut();
    const int nb = k / kBlk;
    const size_t qb = (size_t) 128u * (size_t) ((nb + 3) / 4);
    for (int i0 = 0; i0 < n; i0 += 8) {
        const int c = std::min(8, n - i0);
        for (int r = r0; r < r1; ++r) {
            const uint8_t * p = w + (size_t) r * rb;
            float acc[8][8] = {};
            for (int b = 0; b < nb; ++b, p += kBlkBytes) {
                const int ln = act_lane(b);
                if (check_nz) {
                    bool any = false;
                    for (int i = 0; i < c; ++i) {
                        if (reinterpret_cast<const float *>(act[i0 + i] + qb)[ln] != 0.0f) { any = true; break; }
                    }
                    if (!any) { continue; }
                }
                int wv[kBlk];
                for (int j = 0; j < 16; ++j) {
                    wv[j]      = kCodes[p[1 + j] & 15];
                    wv[j + 16] = kCodes[p[1 + j] >> 4];
                }
                const float dw = e8[p[0]];
                const int l8 = ln & 7;
                for (int i = 0; i < c; ++i) {
                    const uint8_t * a = act[i0 + i];
                    const float dx = reinterpret_cast<const float *>(a + qb)[ln];
                    if (dx == 0.0f) { continue; }
                    int s = 0;
                    for (int j = 0; j < kBlk; ++j) { s += wv[j] * act_q_at(a, b, j); }
                    acc[i][l8] = std::fmaf((float) s, dw * dx, acc[i][l8]);
                }
            }
            for (int i = 0; i < c; ++i) {
                const float * A = acc[i];
                y[i0 + i][r - r0] = ((A[0] + A[4]) + (A[2] + A[6])) + ((A[1] + A[5]) + (A[3] + A[7]));
            }
        }
    }
}

void f32_axpy_scalar(float * dst, const float * src, float w, int n) {
    for (int i = 0; i < n; ++i) { dst[i] += w * src[i]; }
}

#if defined(NC_MX_X86)

NC_MX_TARGET("avx2,fma")
inline float hsum256(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 b = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 1)));
}

NC_MX_TARGET("avx2,fma")
inline __m256 group_dw_avx2(const uint8_t * p, const float * e8) {
    return _mm256_setr_ps(
        e8[p[0]],             e8[p[2 * kBlkBytes]], e8[p[4 * kBlkBytes]], e8[p[6 * kBlkBytes]],
        e8[p[1 * kBlkBytes]], e8[p[3 * kBlkBytes]], e8[p[5 * kBlkBytes]], e8[p[7 * kBlkBytes]]);
}

NC_MX_TARGET("avx2,fma")
void quant_blocks_avx2(const float * x, int b0, int b1, uint8_t * act, int k) {
    int8_t *  q    = reinterpret_cast<int8_t *>(act);
    float *   dx   = reinterpret_cast<float *>(act + k);
    int32_t * corr = reinterpret_cast<int32_t *>(act + k + k / 8);
    const __m256  sign  = _mm256_set1_ps(-0.0f);
    const __m256i order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256  vmin  = _mm256_set1_ps(-127.0f);
    const __m256  vmax  = _mm256_set1_ps(127.0f);
    for (int b = b0; b < b1; ++b, x += kBlk) {
        const __m256 v0 = _mm256_loadu_ps(x);
        const __m256 v1 = _mm256_loadu_ps(x + 8);
        const __m256 v2 = _mm256_loadu_ps(x + 16);
        const __m256 v3 = _mm256_loadu_ps(x + 24);
        const __m256 m  = _mm256_max_ps(
            _mm256_max_ps(_mm256_andnot_ps(sign, v0), _mm256_andnot_ps(sign, v1)),
            _mm256_max_ps(_mm256_andnot_ps(sign, v2), _mm256_andnot_ps(sign, v3)));
        __m128 m2 = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
        m2 = _mm_max_ps(m2, _mm_movehl_ps(m2, m2));
        m2 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
        const float am = _mm_cvtss_f32(m2);
        int8_t * lo = q + (b >> 2) * 128 + 16 * (b & 3);
        int8_t * hi = lo + 64;
        int32_t s = 0;
        float sc = 0.0f;
        if (am > 1e-30f) {
            sc = am * (1.0f / 127.0f);
            const __m256 vinv = _mm256_set1_ps(127.0f / am);
            const __m256i q0 = _mm256_cvtps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_mul_ps(v0, vinv))));
            const __m256i q1 = _mm256_cvtps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_mul_ps(v1, vinv))));
            const __m256i q2 = _mm256_cvtps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_mul_ps(v2, vinv))));
            const __m256i q3 = _mm256_cvtps_epi32(_mm256_min_ps(vmax, _mm256_max_ps(vmin, _mm256_mul_ps(v3, vinv))));
            const __m256i pk = _mm256_permutevar8x32_epi32(
                _mm256_packs_epi16(_mm256_packs_epi32(q0, q1), _mm256_packs_epi32(q2, q3)), order);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(lo), _mm256_castsi256_si128(pk));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(hi), _mm256_extracti128_si256(pk, 1));
            __m256i t  = _mm256_add_epi32(_mm256_add_epi32(q0, q1), _mm256_add_epi32(q2, q3));
            __m128i t2 = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
            t2 = _mm_add_epi32(t2, _mm_shuffle_epi32(t2, 0x4E));
            t2 = _mm_add_epi32(t2, _mm_shuffle_epi32(t2, 0xB1));
            s = _mm_cvtsi128_si32(t2);
        } else {
            _mm_storeu_si128(reinterpret_cast<__m128i *>(lo), _mm_setzero_si128());
            _mm_storeu_si128(reinterpret_cast<__m128i *>(hi), _mm_setzero_si128());
        }
        const int lane = act_lane(b);
        dx[lane]   = sc;
        corr[lane] = -12 * s;
    }
}

NC_MX_TARGET("avx2,fma")
void f32_axpy_avx2(float * dst, const float * src, float w, int n) {
    const __m256 wv = _mm256_set1_ps(w);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm256_storeu_ps(dst + i,     _mm256_fmadd_ps(wv, _mm256_loadu_ps(src + i),     _mm256_loadu_ps(dst + i)));
        _mm256_storeu_ps(dst + i + 8, _mm256_fmadd_ps(wv, _mm256_loadu_ps(src + i + 8), _mm256_loadu_ps(dst + i + 8)));
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(wv, _mm256_loadu_ps(src + i), _mm256_loadu_ps(dst + i)));
    }
    for (; i < n; ++i) { dst[i] += w * src[i]; }
}

// --- AVX2 + FMA INT8 MXFP4 kernel ---

NC_MX_TARGET("avx2,fma")
inline __m256i pair_dot_avx2(__m256i a1, __m256i a2, __m256i x1, __m256i x2) {
    const __m256i p = _mm256_add_epi16(_mm256_maddubs_epi16(a1, x1), _mm256_maddubs_epi16(a2, x2));
    return _mm256_madd_epi16(p, _mm256_set1_epi16(1));
}

template <int N, bool CheckNz>
NC_MX_TARGET("avx2,fma")
void rows_n_avx2(const uint8_t * w, size_t rb, int k, int r0, int r1,
                 const uint8_t * const * act, float * const * y, const float * e8) {
    const __m256i lut = _mm256_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
        12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0);
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const int ng = k / 256;
    const int8_t *  xq[N];
    const float *   xd[N];
    const int32_t * xc[N];
    for (int i = 0; i < N; ++i) {
        xq[i] = reinterpret_cast<const int8_t *>(act[i]);
        xd[i] = reinterpret_cast<const float *>(act[i] + k);
        xc[i] = reinterpret_cast<const int32_t *>(act[i] + k + k / 8);
    }
    int r = r0;
    if constexpr (N <= 2) {
        // 2-row unroll for AVX2 decode (N=1..2): halves xq/xd/xc loads and fills both FMA ports.
        for (; r + 1 < r1; r += 2) {
            const uint8_t * p0 = w + (size_t) r * rb;
            const uint8_t * p1 = p0 + rb;
            __m256 acc0[N], acc1[N];
            for (int i = 0; i < N; ++i) {
                acc0[i] = _mm256_setzero_ps();
                acc1[i] = _mm256_setzero_ps();
            }
            for (int G = 0; G < ng; ++G, p0 += 8 * kBlkBytes, p1 += 8 * kBlkBytes) {
                if (CheckNz) {
                    __m256 any = _mm256_loadu_ps(xd[0] + 8 * G);
                    for (int i = 1; i < N; ++i) { any = _mm256_or_ps(any, _mm256_loadu_ps(xd[i] + 8 * G)); }
                    if (_mm256_testz_si256(_mm256_castps_si256(any), _mm256_castps_si256(any))) { continue; }
                }
                _mm_prefetch(reinterpret_cast<const char *>(p0 + 256), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(p1 + 256), _MM_HINT_T0);
                const __m256 dw0 = group_dw_avx2(p0, e8);
                const __m256 dw1 = group_dw_avx2(p1, e8);
                const int o = G * 256;
                if constexpr (N == 2) {
                    // Hoist weight unpack out of the 2-token loop so p0/p1 are loaded and shuffled once per group.
                    __m256i s0_0[2], s0_1[2], s0_2[2], s0_3[2];
                    __m256i s1_0[2], s1_1[2], s1_2[2], s1_3[2];
                    {
                        const __m256i c0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + 1))), _mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + 18)), 1);
                        const __m256i c1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + 1))), _mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + 18)), 1);
                        const __m256i a0_l = _mm256_shuffle_epi8(lut, _mm256_and_si256(c0, m4));
                        const __m256i a0_h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(c0, 4), m4));
                        const __m256i a1_l = _mm256_shuffle_epi8(lut, _mm256_and_si256(c1, m4));
                        const __m256i a1_h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(c1, 4), m4));
                        for (int i = 0; i < 2; ++i) {
                            const int8_t * x = xq[i] + o;
                            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x));
                            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 64));
                            s0_0[i] = pair_dot_avx2(a0_l, a0_h, x0, x1);
                            s1_0[i] = pair_dot_avx2(a1_l, a1_h, x0, x1);
                        }
                    }
                    {
                        const __m256i c0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + 2 * kBlkBytes + 1))), _mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + 2 * kBlkBytes + 18)), 1);
                        const __m256i c1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + 2 * kBlkBytes + 1))), _mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + 2 * kBlkBytes + 18)), 1);
                        const __m256i a0_l = _mm256_shuffle_epi8(lut, _mm256_and_si256(c0, m4));
                        const __m256i a0_h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(c0, 4), m4));
                        const __m256i a1_l = _mm256_shuffle_epi8(lut, _mm256_and_si256(c1, m4));
                        const __m256i a1_h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(c1, 4), m4));
                        for (int i = 0; i < 2; ++i) {
                            const int8_t * x = xq[i] + o;
                            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 32));
                            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 96));
                            s0_1[i] = pair_dot_avx2(a0_l, a0_h, x0, x1);
                            s1_1[i] = pair_dot_avx2(a1_l, a1_h, x0, x1);
                        }
                    }
                    {
                        const __m256i c0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + 4 * kBlkBytes + 1))), _mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + 4 * kBlkBytes + 18)), 1);
                        const __m256i c1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + 4 * kBlkBytes + 1))), _mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + 4 * kBlkBytes + 18)), 1);
                        const __m256i a0_l = _mm256_shuffle_epi8(lut, _mm256_and_si256(c0, m4));
                        const __m256i a0_h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(c0, 4), m4));
                        const __m256i a1_l = _mm256_shuffle_epi8(lut, _mm256_and_si256(c1, m4));
                        const __m256i a1_h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(c1, 4), m4));
                        for (int i = 0; i < 2; ++i) {
                            const int8_t * x = xq[i] + o;
                            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 128));
                            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 192));
                            s0_2[i] = pair_dot_avx2(a0_l, a0_h, x0, x1);
                            s1_2[i] = pair_dot_avx2(a1_l, a1_h, x0, x1);
                        }
                    }
                    {
                        const __m256i c0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + 6 * kBlkBytes + 1))), _mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + 6 * kBlkBytes + 18)), 1);
                        const __m256i c1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + 6 * kBlkBytes + 1))), _mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + 6 * kBlkBytes + 18)), 1);
                        const __m256i a0_l = _mm256_shuffle_epi8(lut, _mm256_and_si256(c0, m4));
                        const __m256i a0_h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(c0, 4), m4));
                        const __m256i a1_l = _mm256_shuffle_epi8(lut, _mm256_and_si256(c1, m4));
                        const __m256i a1_h = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(c1, 4), m4));
                        for (int i = 0; i < 2; ++i) {
                            const int8_t * x = xq[i] + o;
                            const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 160));
                            const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 224));
                            s0_3[i] = pair_dot_avx2(a0_l, a0_h, x0, x1);
                            s1_3[i] = pair_dot_avx2(a1_l, a1_h, x0, x1);
                        }
                    }
                    for (int i = 0; i < 2; ++i) {
                        const __m256i xci = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xc[i] + 8 * G));
                        const __m256  xdi = _mm256_loadu_ps(xd[i] + 8 * G);
                        const __m256i u0  = _mm256_hadd_epi32(_mm256_hadd_epi32(s0_0[i], s0_1[i]), _mm256_hadd_epi32(s0_2[i], s0_3[i]));
                        const __m256i u1  = _mm256_hadd_epi32(_mm256_hadd_epi32(s1_0[i], s1_1[i]), _mm256_hadd_epi32(s1_2[i], s1_3[i]));
                        acc0[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(u0, xci)), _mm256_mul_ps(dw0, xdi), acc0[i]);
                        acc1[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(u1, xci)), _mm256_mul_ps(dw1, xdi), acc1[i]);
                    }
                } else {
                for (int i = 0; i < N; ++i) {
                    const int8_t * x = xq[i] + o;
                    __m256i s0_0, s0_1, s0_2, s0_3;
                    __m256i s1_0, s1_1, s1_2, s1_3;
                    {
                        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x));
                        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 64));
                        const __m256i c0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + 1))), _mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + 18)), 1);
                        const __m256i c1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + 1))), _mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + 18)), 1);
                        s0_0 = pair_dot_avx2(_mm256_shuffle_epi8(lut, _mm256_and_si256(c0, m4)), _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(c0, 4), m4)), x0, x1);
                        s1_0 = pair_dot_avx2(_mm256_shuffle_epi8(lut, _mm256_and_si256(c1, m4)), _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(c1, 4), m4)), x0, x1);
                    }
                    {
                        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 32));
                        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 96));
                        const __m256i c0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + 2 * kBlkBytes + 1))), _mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + 2 * kBlkBytes + 18)), 1);
                        const __m256i c1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + 2 * kBlkBytes + 1))), _mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + 2 * kBlkBytes + 18)), 1);
                        s0_1 = pair_dot_avx2(_mm256_shuffle_epi8(lut, _mm256_and_si256(c0, m4)), _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(c0, 4), m4)), x0, x1);
                        s1_1 = pair_dot_avx2(_mm256_shuffle_epi8(lut, _mm256_and_si256(c1, m4)), _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(c1, 4), m4)), x0, x1);
                    }
                    {
                        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 128));
                        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 192));
                        const __m256i c0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + 4 * kBlkBytes + 1))), _mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + 4 * kBlkBytes + 18)), 1);
                        const __m256i c1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + 4 * kBlkBytes + 1))), _mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + 4 * kBlkBytes + 18)), 1);
                        s0_2 = pair_dot_avx2(_mm256_shuffle_epi8(lut, _mm256_and_si256(c0, m4)), _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(c0, 4), m4)), x0, x1);
                        s1_2 = pair_dot_avx2(_mm256_shuffle_epi8(lut, _mm256_and_si256(c1, m4)), _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(c1, 4), m4)), x0, x1);
                    }
                    {
                        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 160));
                        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 224));
                        const __m256i c0 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + 6 * kBlkBytes + 1))), _mm_loadu_si128(reinterpret_cast<const __m128i *>(p0 + 6 * kBlkBytes + 18)), 1);
                        const __m256i c1 = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + 6 * kBlkBytes + 1))), _mm_loadu_si128(reinterpret_cast<const __m128i *>(p1 + 6 * kBlkBytes + 18)), 1);
                        s0_3 = pair_dot_avx2(_mm256_shuffle_epi8(lut, _mm256_and_si256(c0, m4)), _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(c0, 4), m4)), x0, x1);
                        s1_3 = pair_dot_avx2(_mm256_shuffle_epi8(lut, _mm256_and_si256(c1, m4)), _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(c1, 4), m4)), x0, x1);
                    }
                    const __m256i xci = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xc[i] + 8 * G));
                    const __m256  xdi = _mm256_loadu_ps(xd[i] + 8 * G);
                    const __m256i u0  = _mm256_hadd_epi32(_mm256_hadd_epi32(s0_0, s0_1), _mm256_hadd_epi32(s0_2, s0_3));
                    const __m256i u1  = _mm256_hadd_epi32(_mm256_hadd_epi32(s1_0, s1_1), _mm256_hadd_epi32(s1_2, s1_3));
                    acc0[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(u0, xci)), _mm256_mul_ps(dw0, xdi), acc0[i]);
                    acc1[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(u1, xci)), _mm256_mul_ps(dw1, xdi), acc1[i]);
                }
                }
            }
            for (int i = 0; i < N; ++i) {
                y[i][r - r0]     = hsum256(acc0[i]);
                y[i][r + 1 - r0] = hsum256(acc1[i]);
            }
        }
    }
    for (; r < r1; ++r) {
        const uint8_t * p = w + (size_t) r * rb;
        __m256 acc[N];
        for (int i = 0; i < N; ++i) { acc[i] = _mm256_setzero_ps(); }
        for (int G = 0; G < ng; ++G, p += 8 * kBlkBytes) {
            if (CheckNz) {
                __m256 any = _mm256_loadu_ps(xd[0] + 8 * G);
                for (int i = 1; i < N; ++i) { any = _mm256_or_ps(any, _mm256_loadu_ps(xd[i] + 8 * G)); }
                if (_mm256_testz_si256(_mm256_castps_si256(any), _mm256_castps_si256(any))) { continue; }
            }
            _mm_prefetch(reinterpret_cast<const char *>(p + 256), _MM_HINT_T0);
            const __m256 dw = group_dw_avx2(p, e8);
            __m256i a1[4], a2[4];
            for (int q = 0; q < 4; ++q) {
                const uint8_t * pb = p + 2 * q * kBlkBytes;
                const __m256i c = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(pb + 1))),
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(pb + 18)), 1);
                a1[q] = _mm256_shuffle_epi8(lut, _mm256_and_si256(c, m4));
                a2[q] = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(c, 4), m4));
            }
            const int o = G * 256;
            for (int i = 0; i < N; ++i) {
                const int8_t * x = xq[i] + o;
                const __m256i s0 = pair_dot_avx2(a1[0], a2[0],
                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 64)));
                const __m256i s1 = pair_dot_avx2(a1[1], a2[1],
                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 32)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 96)));
                const __m256i s2 = pair_dot_avx2(a1[2], a2[2],
                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 128)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 192)));
                const __m256i s3 = pair_dot_avx2(a1[3], a2[3],
                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 160)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 224)));
                const __m256i u = _mm256_hadd_epi32(_mm256_hadd_epi32(s0, s1), _mm256_hadd_epi32(s2, s3));
                const __m256i tot = _mm256_add_epi32(u, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xc[i] + 8 * G)));
                acc[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot),
                                         _mm256_mul_ps(dw, _mm256_loadu_ps(xd[i] + 8 * G)), acc[i]);
            }
        }
        for (int i = 0; i < N; ++i) { y[i][r - r0] = hsum256(acc[i]); }
    }
}

NC_MX_TARGET("avx2,fma")
void rows_q_avx2(const uint8_t * w, size_t rb, int k, int r0, int r1,
                 const uint8_t * const * act, int n, float * const * y, bool check_nz) {
    const float * e8 = e8_lut();
    for (int i0 = 0; i0 < n; i0 += 8) {
        const int c = std::min(8, n - i0);
        if (check_nz) {
            switch (c) {
                case 1: rows_n_avx2<1, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 2: rows_n_avx2<2, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 3: rows_n_avx2<3, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 4: rows_n_avx2<4, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 5: rows_n_avx2<5, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 6: rows_n_avx2<6, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 7: rows_n_avx2<7, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                default: rows_n_avx2<8, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
            }
        } else {
            switch (c) {
                case 1: rows_n_avx2<1, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 2: rows_n_avx2<2, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 3: rows_n_avx2<3, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 4: rows_n_avx2<4, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 5: rows_n_avx2<5, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 6: rows_n_avx2<6, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 7: rows_n_avx2<7, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                default: rows_n_avx2<8, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
            }
        }
    }
}

NC_MX_TARGET("avx2,fma")
void clamped_relu2_vec_avx2(float * y, int n) {
    const __m256 v_zero   = _mm256_setzero_ps();
    const __m256 v_one    = _mm256_set1_ps(1.0f);
    const __m256 v_inv16  = _mm256_set1_ps(0.0625f);
    const __m256 v_16     = _mm256_set1_ps(16.0f);
    const __m256 v_u_max  = _mm256_set1_ps(9.0f);
    const __m256 v_u_sm   = _mm256_set1_ps(0.0625f);
    const __m256 v_m2     = _mm256_set1_ps(-2.0f);
    const __m256 v_log2e  = _mm256_set1_ps(1.4426950408889634f);
    const __m256 v_ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 v_ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    const __m256 v_c5     = _mm256_set1_ps(8.33333333e-3f);
    const __m256 v_c4     = _mm256_set1_ps(4.16666667e-2f);
    const __m256 v_c3     = _mm256_set1_ps(1.66666667e-1f);
    const __m256 v_c2     = _mm256_set1_ps(0.5f);
    const __m256 v_t3     = _mm256_set1_ps(-0.3333333333f);
    const __m256 v_t5     = _mm256_set1_ps(0.1333333333f);
    const __m256i v_127   = _mm256_set1_epi32(127);

    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v   = _mm256_loadu_ps(y + i);
        const __m256 pos = _mm256_cmp_ps(v, v_zero, _CMP_GT_OQ);
        if (_mm256_testz_ps(pos, pos)) {
            _mm256_storeu_ps(y + i, v_zero);
            continue;
        }
        const __m256 u    = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(v, v_inv16), v_zero), v_u_max);
        const __m256 z    = _mm256_mul_ps(u, v_m2);
        const __m256 nf   = _mm256_round_ps(_mm256_mul_ps(z, v_log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 r          = _mm256_fnmadd_ps(nf, v_ln2_hi, z);
        r                 = _mm256_fnmadd_ps(nf, v_ln2_lo, r);
        __m256 p          = _mm256_fmadd_ps(v_c5, r, v_c4);
        p                 = _mm256_fmadd_ps(p, r, v_c3);
        p                 = _mm256_fmadd_ps(p, r, v_c2);
        p                 = _mm256_fmadd_ps(p, r, v_one);
        p                 = _mm256_fmadd_ps(p, r, v_one);
        const __m256i ni  = _mm256_cvtps_epi32(nf);
        const __m256 pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ni, v_127), 23));
        const __m256 e    = _mm256_mul_ps(p, pow2);
        const __m256 th_e = _mm256_div_ps(_mm256_sub_ps(v_one, e), _mm256_add_ps(v_one, e));

        const __m256 u2   = _mm256_mul_ps(u, u);
        const __m256 th_s = _mm256_mul_ps(u, _mm256_fmadd_ps(u2, _mm256_fmadd_ps(u2, v_t5, v_t3), v_one));
        const __m256 sm   = _mm256_cmp_ps(u, v_u_sm, _CMP_LT_OQ);
        const __m256 th   = _mm256_blendv_ps(th_e, th_s, sm);
        const __m256 t    = _mm256_mul_ps(v_16, th);
        const __m256 out  = _mm256_and_ps(_mm256_mul_ps(t, t), pos);
        _mm256_storeu_ps(y + i, out);
    }
    for (; i < n; ++i) { y[i] = clamped_relu2_f32(y[i]); }
}

#if defined(NC_MX_AVXVNNI)
// --- AVX2 + FMA + AVX-VNNI (256-bit vpdpbusd) INT8 MXFP4 kernel ---

NC_MX_TARGET("avx2,fma,avxvnni")
inline __m256i pair_dot_avxvnni(__m256i a1, __m256i a2, __m256i x1, __m256i x2) {
    return _mm256_dpbusd_avx_epi32(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), a1, x1), a2, x2);
}

template <int N, bool CheckNz>
NC_MX_TARGET("avx2,fma,avxvnni")
void rows_n_avxvnni(const uint8_t * w, size_t rb, int k, int r0, int r1,
                    const uint8_t * const * act, float * const * y, const float * e8) {
    const __m256i lut = _mm256_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
        12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0);
    const __m256i m4 = _mm256_set1_epi8(0x0f);
    const int ng = k / 256;
    const int8_t *  xq[N];
    const float *   xd[N];
    const int32_t * xc[N];
    for (int i = 0; i < N; ++i) {
        xq[i] = reinterpret_cast<const int8_t *>(act[i]);
        xd[i] = reinterpret_cast<const float *>(act[i] + k);
        xc[i] = reinterpret_cast<const int32_t *>(act[i] + k + k / 8);
    }
    for (int r = r0; r < r1; ++r) {
        const uint8_t * p = w + (size_t) r * rb;
        __m256 acc[N];
        for (int i = 0; i < N; ++i) { acc[i] = _mm256_setzero_ps(); }
        for (int G = 0; G < ng; ++G, p += 8 * kBlkBytes) {
            if (CheckNz) {
                __m256 any = _mm256_loadu_ps(xd[0] + 8 * G);
                for (int i = 1; i < N; ++i) { any = _mm256_or_ps(any, _mm256_loadu_ps(xd[i] + 8 * G)); }
                if (_mm256_testz_si256(_mm256_castps_si256(any), _mm256_castps_si256(any))) { continue; }
            }
            _mm_prefetch(reinterpret_cast<const char *>(p + 256), _MM_HINT_T0);
            const __m256 dw = group_dw_avx2(p, e8);
            __m256i a1[4], a2[4];
            for (int q = 0; q < 4; ++q) {
                const uint8_t * pb = p + 2 * q * kBlkBytes;
                const __m256i c = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i *>(pb + 1))),
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(pb + 18)), 1);
                a1[q] = _mm256_shuffle_epi8(lut, _mm256_and_si256(c, m4));
                a2[q] = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(c, 4), m4));
            }
            const int o = G * 256;
            for (int i = 0; i < N; ++i) {
                const int8_t * x = xq[i] + o;
                const __m256i s0 = pair_dot_avxvnni(a1[0], a2[0],
                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 64)));
                const __m256i s1 = pair_dot_avxvnni(a1[1], a2[1],
                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 32)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 96)));
                const __m256i s2 = pair_dot_avxvnni(a1[2], a2[2],
                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 128)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 192)));
                const __m256i s3 = pair_dot_avxvnni(a1[3], a2[3],
                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 160)),
                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x + 224)));
                const __m256i u = _mm256_hadd_epi32(_mm256_hadd_epi32(s0, s1), _mm256_hadd_epi32(s2, s3));
                const __m256i tot = _mm256_add_epi32(u, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xc[i] + 8 * G)));
                acc[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot),
                                         _mm256_mul_ps(dw, _mm256_loadu_ps(xd[i] + 8 * G)), acc[i]);
            }
        }
        for (int i = 0; i < N; ++i) { y[i][r - r0] = hsum256(acc[i]); }
    }
}

NC_MX_TARGET("avx2,fma,avxvnni")
void rows_q_avxvnni(const uint8_t * w, size_t rb, int k, int r0, int r1,
                    const uint8_t * const * act, int n, float * const * y, bool check_nz) {
    const float * e8 = e8_lut();
    for (int i0 = 0; i0 < n; i0 += 8) {
        const int c = std::min(8, n - i0);
        if (check_nz) {
            switch (c) {
                case 1: rows_n_avxvnni<1, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 2: rows_n_avxvnni<2, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 3: rows_n_avxvnni<3, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 4: rows_n_avxvnni<4, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 5: rows_n_avxvnni<5, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 6: rows_n_avxvnni<6, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 7: rows_n_avxvnni<7, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                default: rows_n_avxvnni<8, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
            }
        } else {
            switch (c) {
                case 1: rows_n_avxvnni<1, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 2: rows_n_avxvnni<2, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 3: rows_n_avxvnni<3, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 4: rows_n_avxvnni<4, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 5: rows_n_avxvnni<5, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 6: rows_n_avxvnni<6, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 7: rows_n_avxvnni<7, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                default: rows_n_avxvnni<8, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
            }
        }
    }
}
#endif  // NC_MX_AVXVNNI

// --- AVX-512F + AVX-512BW INT8 MXFP4 kernel ---

NC_MX_TARGET("avx512f,avx512bw,fma")
inline __m512i quad_dot_avx512(__m512i a1, __m512i a2, __m512i x1, __m512i x2) {
    const __m512i p = _mm512_add_epi16(_mm512_maddubs_epi16(a1, x1), _mm512_maddubs_epi16(a2, x2));
    return _mm512_madd_epi16(p, _mm512_set1_epi16(1));
}

template <int N, bool CheckNz>
NC_MX_TARGET("avx512f,avx512bw,fma")
void rows_n_avx512(const uint8_t * w, size_t rb, int k, int r0, int r1,
                   const uint8_t * const * act, float * const * y, const float * e8) {
    const __m512i lut = _mm512_broadcast_i32x4(
        _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0));
    const __m512i m4 = _mm512_set1_epi8(0x0f);
    const __m512i pa = _mm512_setr_epi32(0, 8, 16, 24, 4, 12, 20, 28, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i pb = _mm512_setr_epi32(2, 10, 18, 26, 6, 14, 22, 30, 0, 0, 0, 0, 0, 0, 0, 0);
    const int ng = k / 256;
    const int8_t *  xq[N];
    const float *   xd[N];
    const int32_t * xc[N];
    for (int i = 0; i < N; ++i) {
        xq[i] = reinterpret_cast<const int8_t *>(act[i]);
        xd[i] = reinterpret_cast<const float *>(act[i] + k);
        xc[i] = reinterpret_cast<const int32_t *>(act[i] + k + k / 8);
    }
    int r = r0;
    if constexpr (N <= 4) {
        // 2-row unroll for Skylake-SP AVX-512BW (halves xq/xd/xc loads and fills both 512b FMA ports).
        for (; r + 1 < r1; r += 2) {
            const uint8_t * p0 = w + (size_t) r * rb;
            const uint8_t * p1 = p0 + rb;
            __m256 acc0[N], acc1[N];
            for (int i = 0; i < N; ++i) {
                acc0[i] = _mm256_setzero_ps();
                acc1[i] = _mm256_setzero_ps();
            }
            for (int G = 0; G < ng; ++G, p0 += 8 * kBlkBytes, p1 += 8 * kBlkBytes) {
                if (CheckNz) {
                    __m256 any = _mm256_loadu_ps(xd[0] + 8 * G);
                    for (int i = 1; i < N; ++i) { any = _mm256_or_ps(any, _mm256_loadu_ps(xd[i] + 8 * G)); }
                    if (_mm256_testz_si256(_mm256_castps_si256(any), _mm256_castps_si256(any))) { continue; }
                }
                _mm_prefetch(reinterpret_cast<const char *>(p0 + 256), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(p1 + 256), _MM_HINT_T0);
                const __m256 dw0 = group_dw_avx2(p0, e8);
                const __m256 dw1 = group_dw_avx2(p1, e8);
                __m512i h0_0[N], h0_1[N];
                for (int qd = 0; qd < 2; ++qd) {
                    const uint8_t * pq0 = p0 + 4 * qd * kBlkBytes;
                    const uint8_t * pq1 = p1 + 4 * qd * kBlkBytes;
                    __m512i c0 = _mm512_castsi128_si512(_mm_loadu_si128(reinterpret_cast<const __m128i *>(pq0 + 1)));
                    c0 = _mm512_inserti32x4(c0, _mm_loadu_si128(reinterpret_cast<const __m128i *>(pq0 + 18)), 1);
                    c0 = _mm512_inserti32x4(c0, _mm_loadu_si128(reinterpret_cast<const __m128i *>(pq0 + 35)), 2);
                    c0 = _mm512_inserti32x4(c0, _mm_loadu_si128(reinterpret_cast<const __m128i *>(pq0 + 52)), 3);
                    const __m512i a01 = _mm512_shuffle_epi8(lut, _mm512_and_si512(c0, m4));
                    const __m512i a02 = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(c0, 4), m4));

                    __m512i c1 = _mm512_castsi128_si512(_mm_loadu_si128(reinterpret_cast<const __m128i *>(pq1 + 1)));
                    c1 = _mm512_inserti32x4(c1, _mm_loadu_si128(reinterpret_cast<const __m128i *>(pq1 + 18)), 1);
                    c1 = _mm512_inserti32x4(c1, _mm_loadu_si128(reinterpret_cast<const __m128i *>(pq1 + 35)), 2);
                    c1 = _mm512_inserti32x4(c1, _mm_loadu_si128(reinterpret_cast<const __m128i *>(pq1 + 52)), 3);
                    const __m512i a11 = _mm512_shuffle_epi8(lut, _mm512_and_si512(c1, m4));
                    const __m512i a12 = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(c1, 4), m4));

                    const int o = (2 * G + qd) * 128;
                    for (int i = 0; i < N; ++i) {
                        const __m512i x1 = _mm512_loadu_si512(reinterpret_cast<const void *>(xq[i] + o));
                        const __m512i x2 = _mm512_loadu_si512(reinterpret_cast<const void *>(xq[i] + o + 64));
                        const __m512i s0 = quad_dot_avx512(a01, a02, x1, x2);
                        const __m512i s1 = quad_dot_avx512(a11, a12, x1, x2);
                        const __m512i h0 = _mm512_add_epi32(s0, _mm512_shuffle_epi32(s0, (_MM_PERM_ENUM) 0xB1));
                        const __m512i h1 = _mm512_add_epi32(s1, _mm512_shuffle_epi32(s1, (_MM_PERM_ENUM) 0xB1));
                        if (qd == 0) {
                            h0_0[i] = h0;
                            h0_1[i] = h1;
                            continue;
                        }
                        const __m256i xci = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xc[i] + 8 * G));
                        const __m256  xdi = _mm256_loadu_ps(xd[i] + 8 * G);
                        const __m512i ta0 = _mm512_permutex2var_epi32(h0_0[i], pa, h0);
                        const __m512i tb0 = _mm512_permutex2var_epi32(h0_0[i], pb, h0);
                        const __m256i tot0 = _mm256_add_epi32(
                            _mm256_add_epi32(_mm512_castsi512_si256(ta0), _mm512_castsi512_si256(tb0)), xci);
                        acc0[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot0), _mm256_mul_ps(dw0, xdi), acc0[i]);

                        const __m512i ta1 = _mm512_permutex2var_epi32(h0_1[i], pa, h1);
                        const __m512i tb1 = _mm512_permutex2var_epi32(h0_1[i], pb, h1);
                        const __m256i tot1 = _mm256_add_epi32(
                            _mm256_add_epi32(_mm512_castsi512_si256(ta1), _mm512_castsi512_si256(tb1)), xci);
                        acc1[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot1), _mm256_mul_ps(dw1, xdi), acc1[i]);
                    }
                }
            }
            for (int i = 0; i < N; ++i) {
                y[i][r - r0]     = hsum256(acc0[i]);
                y[i][r + 1 - r0] = hsum256(acc1[i]);
            }
        }
    }
    for (; r < r1; ++r) {
        const uint8_t * p = w + (size_t) r * rb;
        __m256 acc[N];
        for (int i = 0; i < N; ++i) { acc[i] = _mm256_setzero_ps(); }
        for (int G = 0; G < ng; ++G, p += 8 * kBlkBytes) {
            if (CheckNz) {
                __m256 any = _mm256_loadu_ps(xd[0] + 8 * G);
                for (int i = 1; i < N; ++i) { any = _mm256_or_ps(any, _mm256_loadu_ps(xd[i] + 8 * G)); }
                if (_mm256_testz_si256(_mm256_castps_si256(any), _mm256_castps_si256(any))) { continue; }
            }
            _mm_prefetch(reinterpret_cast<const char *>(p + 256), _MM_HINT_T0);
            const __m256 dw = group_dw_avx2(p, e8);
            __m512i h0[N];
            for (int qd = 0; qd < 2; ++qd) {
                const uint8_t * pq = p + 4 * qd * kBlkBytes;
                __m512i c = _mm512_castsi128_si512(_mm_loadu_si128(reinterpret_cast<const __m128i *>(pq + 1)));
                c = _mm512_inserti32x4(c, _mm_loadu_si128(reinterpret_cast<const __m128i *>(pq + 18)), 1);
                c = _mm512_inserti32x4(c, _mm_loadu_si128(reinterpret_cast<const __m128i *>(pq + 35)), 2);
                c = _mm512_inserti32x4(c, _mm_loadu_si128(reinterpret_cast<const __m128i *>(pq + 52)), 3);
                const __m512i a1 = _mm512_shuffle_epi8(lut, _mm512_and_si512(c, m4));
                const __m512i a2 = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(c, 4), m4));
                const int o = (2 * G + qd) * 128;
                for (int i = 0; i < N; ++i) {
                    const __m512i s = quad_dot_avx512(
                        a1, a2,
                        _mm512_loadu_si512(reinterpret_cast<const void *>(xq[i] + o)),
                        _mm512_loadu_si512(reinterpret_cast<const void *>(xq[i] + o + 64)));
                    const __m512i h = _mm512_add_epi32(s, _mm512_shuffle_epi32(s, (_MM_PERM_ENUM) 0xB1));
                    if (qd == 0) {
                        h0[i] = h;
                        continue;
                    }
                    const __m512i ta = _mm512_permutex2var_epi32(h0[i], pa, h);
                    const __m512i tb = _mm512_permutex2var_epi32(h0[i], pb, h);
                    const __m256i tot = _mm256_add_epi32(
                        _mm256_add_epi32(_mm512_castsi512_si256(ta), _mm512_castsi512_si256(tb)),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xc[i] + 8 * G)));
                    acc[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot),
                                             _mm256_mul_ps(dw, _mm256_loadu_ps(xd[i] + 8 * G)), acc[i]);
                }
            }
        }
        for (int i = 0; i < N; ++i) { y[i][r - r0] = hsum256(acc[i]); }
    }
}

NC_MX_TARGET("avx512f,avx512bw,fma")
void rows_q_avx512(const uint8_t * w, size_t rb, int k, int r0, int r1,
                   const uint8_t * const * act, int n, float * const * y, bool check_nz) {
    const float * e8 = e8_lut();
    for (int i0 = 0; i0 < n; i0 += 8) {
        const int c = std::min(8, n - i0);
        if (check_nz) {
            switch (c) {
                case 1: rows_n_avx512<1, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 2: rows_n_avx512<2, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 3: rows_n_avx512<3, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 4: rows_n_avx512<4, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 5: rows_n_avx512<5, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 6: rows_n_avx512<6, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 7: rows_n_avx512<7, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                default: rows_n_avx512<8, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
            }
        } else {
            switch (c) {
                case 1: rows_n_avx512<1, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 2: rows_n_avx512<2, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 3: rows_n_avx512<3, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 4: rows_n_avx512<4, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 5: rows_n_avx512<5, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 6: rows_n_avx512<6, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 7: rows_n_avx512<7, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                default: rows_n_avx512<8, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
            }
        }
    }
}

// --- AVX-512F + AVX-512BW + AVX-512VNNI INT8 MXFP4 kernel ---

NC_MX_TARGET("avx512f,avx512bw,avx512vnni,fma")
inline __m512i quad_dot_avx512vnni(__m512i a1, __m512i a2, __m512i x1, __m512i x2) {
    return _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), a1, x1), a2, x2);
}

template <int N, bool CheckNz>
NC_MX_TARGET("avx512f,avx512bw,avx512vnni,fma")
void rows_n_avx512vnni(const uint8_t * w, size_t rb, int k, int r0, int r1,
                       const uint8_t * const * act, float * const * y, const float * e8) {
    const __m512i lut = _mm512_broadcast_i32x4(
        _mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0));
    const __m512i m4 = _mm512_set1_epi8(0x0f);
    const __m512i pa = _mm512_setr_epi32(0, 8, 16, 24, 4, 12, 20, 28, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i pb = _mm512_setr_epi32(2, 10, 18, 26, 6, 14, 22, 30, 0, 0, 0, 0, 0, 0, 0, 0);
    const int ng = k / 256;
    const int8_t *  xq[N];
    const float *   xd[N];
    const int32_t * xc[N];
    for (int i = 0; i < N; ++i) {
        xq[i] = reinterpret_cast<const int8_t *>(act[i]);
        xd[i] = reinterpret_cast<const float *>(act[i] + k);
        xc[i] = reinterpret_cast<const int32_t *>(act[i] + k + k / 8);
    }
    for (int r = r0; r < r1; ++r) {
        const uint8_t * p = w + (size_t) r * rb;
        __m256 acc[N];
        for (int i = 0; i < N; ++i) { acc[i] = _mm256_setzero_ps(); }
        for (int G = 0; G < ng; ++G, p += 8 * kBlkBytes) {
            if (CheckNz) {
                __m256 any = _mm256_loadu_ps(xd[0] + 8 * G);
                for (int i = 1; i < N; ++i) { any = _mm256_or_ps(any, _mm256_loadu_ps(xd[i] + 8 * G)); }
                if (_mm256_testz_si256(_mm256_castps_si256(any), _mm256_castps_si256(any))) { continue; }
            }
            _mm_prefetch(reinterpret_cast<const char *>(p + 256), _MM_HINT_T0);
            const __m256 dw = group_dw_avx2(p, e8);
            __m512i h0[N];
            for (int qd = 0; qd < 2; ++qd) {
                const uint8_t * pq = p + 4 * qd * kBlkBytes;
                __m512i c = _mm512_castsi128_si512(_mm_loadu_si128(reinterpret_cast<const __m128i *>(pq + 1)));
                c = _mm512_inserti32x4(c, _mm_loadu_si128(reinterpret_cast<const __m128i *>(pq + 18)), 1);
                c = _mm512_inserti32x4(c, _mm_loadu_si128(reinterpret_cast<const __m128i *>(pq + 35)), 2);
                c = _mm512_inserti32x4(c, _mm_loadu_si128(reinterpret_cast<const __m128i *>(pq + 52)), 3);
                const __m512i a1 = _mm512_shuffle_epi8(lut, _mm512_and_si512(c, m4));
                const __m512i a2 = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(c, 4), m4));
                const int o = (2 * G + qd) * 128;
                for (int i = 0; i < N; ++i) {
                    const __m512i s = quad_dot_avx512vnni(
                        a1, a2,
                        _mm512_loadu_si512(reinterpret_cast<const void *>(xq[i] + o)),
                        _mm512_loadu_si512(reinterpret_cast<const void *>(xq[i] + o + 64)));
                    const __m512i h = _mm512_add_epi32(s, _mm512_shuffle_epi32(s, (_MM_PERM_ENUM) 0xB1));
                    if (qd == 0) {
                        h0[i] = h;
                        continue;
                    }
                    const __m512i ta = _mm512_permutex2var_epi32(h0[i], pa, h);
                    const __m512i tb = _mm512_permutex2var_epi32(h0[i], pb, h);
                    const __m256i tot = _mm256_add_epi32(
                        _mm256_add_epi32(_mm512_castsi512_si256(ta), _mm512_castsi512_si256(tb)),
                        _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xc[i] + 8 * G)));
                    acc[i] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(tot),
                                             _mm256_mul_ps(dw, _mm256_loadu_ps(xd[i] + 8 * G)), acc[i]);
                }
            }
        }
        for (int i = 0; i < N; ++i) { y[i][r - r0] = hsum256(acc[i]); }
    }
}

NC_MX_TARGET("avx512f,avx512bw,avx512vnni,fma")
void rows_q_avx512vnni(const uint8_t * w, size_t rb, int k, int r0, int r1,
                       const uint8_t * const * act, int n, float * const * y, bool check_nz) {
    const float * e8 = e8_lut();
    for (int i0 = 0; i0 < n; i0 += 8) {
        const int c = std::min(8, n - i0);
        if (check_nz) {
            switch (c) {
                case 1: rows_n_avx512vnni<1, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 2: rows_n_avx512vnni<2, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 3: rows_n_avx512vnni<3, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 4: rows_n_avx512vnni<4, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 5: rows_n_avx512vnni<5, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 6: rows_n_avx512vnni<6, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 7: rows_n_avx512vnni<7, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                default: rows_n_avx512vnni<8, true>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
            }
        } else {
            switch (c) {
                case 1: rows_n_avx512vnni<1, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 2: rows_n_avx512vnni<2, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 3: rows_n_avx512vnni<3, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 4: rows_n_avx512vnni<4, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 5: rows_n_avx512vnni<5, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 6: rows_n_avx512vnni<6, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                case 7: rows_n_avx512vnni<7, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
                default: rows_n_avx512vnni<8, false>(w, rb, k, r0, r1, act + i0, y + i0, e8); break;
            }
        }
    }
}

NC_MX_TARGET("avx512f")
void f32_axpy_avx512(float * dst, const float * src, float w, int n) {
    const __m512 wv = _mm512_set1_ps(w);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_fmadd_ps(wv, _mm512_loadu_ps(src + i), _mm512_loadu_ps(dst + i)));
    }
    for (; i < n; ++i) { dst[i] += w * src[i]; }
}

struct X86Caps {
    bool avx2 = false;
    bool avxvnni = false;
    bool avx512bw = false;
    bool avx512vnni = false;
};

X86Caps detect_x86_caps() {
    X86Caps c;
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
    if (r[0] < 7) { return c; }
    cpuid(1, 0);
    const bool fma = (r[2] >> 12) & 1u;
    const bool osxsave = (r[2] >> 27) & 1u;
    const bool avx = (r[2] >> 28) & 1u;
    if (!fma || !osxsave || !avx) { return c; }
#if defined(_MSC_VER)
    const unsigned long long xcr0 = _xgetbv(0);
#else
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    const unsigned long long xcr0 = ((unsigned long long) hi << 32) | lo;
#endif
    if ((xcr0 & 0x6u) != 0x6u) { return c; }
    cpuid(7, 0);
    const unsigned max_sub = r[0], b7 = r[1], c7 = r[2];
    c.avx2 = ((b7 >> 5) & 1u) != 0u;
    const bool zmm_os = (xcr0 & 0xE6u) == 0xE6u;
    c.avx512bw = c.avx2 && zmm_os && (((b7 >> 16) & 1u) != 0u) && (((b7 >> 30) & 1u) != 0u);
    c.avx512vnni = c.avx512bw && (((c7 >> 11) & 1u) != 0u);
    if (max_sub >= 1u) {
        cpuid(7, 1);
        c.avxvnni = c.avx2 && (((r[0] >> 4) & 1u) != 0u);
    }
    return c;
}

const X86Caps & get_x86_caps() {
    static const X86Caps caps = detect_x86_caps();
    return caps;
}

#endif  // NC_MX_X86

struct MxCpuOps {
    const char * name;
    void (*quant)(const float *, int, int, uint8_t *, int);
    void (*rows)(const uint8_t *, size_t, int, int, int, const uint8_t * const *, int, float * const *, bool);
    void (*act_relu2)(float *, int);
    void (*axpy)(float *, const float *, float, int);
    bool fast_256;
};

bool lookup_mx_ops(const char * name, MxCpuOps & out) {
    if (!name) { return false; }
    if (std::strcmp(name, "scalar") == 0) {
        out = {"scalar", quant_blocks_scalar, rows_q_scalar, clamped_relu2_vec_scalar, f32_axpy_scalar, false};
        return true;
    }
#if defined(NC_MX_X86)
    const X86Caps & c = get_x86_caps();
    if ((std::strcmp(name, "avx2") == 0 || std::strcmp(name, "avx2-i8") == 0) && c.avx2) {
        out = {"avx2-i8", quant_blocks_avx2, rows_q_avx2, clamped_relu2_vec_avx2, f32_axpy_avx2, true};
        return true;
    }
#if defined(NC_MX_AVXVNNI)
    if ((std::strcmp(name, "avxvnni") == 0 || std::strcmp(name, "avxvnni-i8") == 0) && c.avxvnni) {
        out = {"avxvnni-i8", quant_blocks_avx2, rows_q_avxvnni, clamped_relu2_vec_avx2, f32_axpy_avx2, true};
        return true;
    }
#endif
    if ((std::strcmp(name, "avx512") == 0 || std::strcmp(name, "avx512-i8") == 0) && c.avx512bw) {
        out = {"avx512-i8", quant_blocks_avx2, rows_q_avx512, clamped_relu2_vec_avx2, f32_axpy_avx512, true};
        return true;
    }
    if ((std::strcmp(name, "avx512vnni") == 0 || std::strcmp(name, "avx512vnni-i8") == 0) && c.avx512vnni) {
        out = {"avx512vnni-i8", quant_blocks_avx2, rows_q_avx512vnni, clamped_relu2_vec_avx2, f32_axpy_avx512, true};
        return true;
    }
#endif
    return false;
}

std::string g_tier_report;

MxCpuOps pick_mx_ops_mode(bool batched) {
    const char * forced = std::getenv("MAYA_NC_CPU_TIER");
    MxCpuOps out{};
    if (forced && lookup_mx_ops(forced, out)) {
        if (!batched) { g_tier_report = std::string("MAYA_NC_CPU_TIER=") + out.name; }
        return out;
    }
    std::vector<MxCpuOps> cands;
    const char * names[] = {"avx2", "avxvnni", "avx512", "avx512vnni"};
    for (const char * nm : names) {
        MxCpuOps op{};
        if (lookup_mx_ops(nm, op)) { cands.push_back(op); }
    }
    if (cands.empty()) {
        lookup_mx_ops("scalar", out);
        if (!batched) { g_tier_report = "scalar"; }
        return out;
    }
    if (cands.size() == 1) {
        if (!batched) { g_tier_report = cands[0].name; }
        return cands[0];
    }
    // Micro-benchmark available vector tiers on a small L2-warm MXFP4 tile (inspired by ds4_gguf_cpu.cpp)
    // so CPUs that throttle AVX-512 or have faster AVX-VNNI pick their empirically fastest tier (~1-2 ms).
    // Small-T decode (n=1,4) and batched prefill (n=8) are benchmarked independently (all tiers are bit-exact).
    constexpr int K = 768;
    constexpr int R = 256;
    const size_t rb = (size_t) (K / kBlk) * (size_t) kBlkBytes;
    std::vector<uint8_t> w((size_t) R * rb);
    for (size_t i = 0; i < w.size(); ++i) { w[i] = (uint8_t) ((i * 37u + 13u) & 0xffu); }
    const size_t ab = mx_act_bytes(K);
    std::vector<uint8_t> act_buf(8u * ab, 0);
    std::vector<float> xf(K);
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < K; ++j) { xf[j] = ((float) (((i * 19 + j * 11) & 31) - 16)) * 0.05f; }
        cands[0].quant(xf.data(), 0, K / kBlk, act_buf.data() + (size_t) i * ab, K);
    }
    const uint8_t * ap[8];
    alignas(64) float ybuf[8][R];
    float * yp[8];
    for (int i = 0; i < 8; ++i) { ap[i] = act_buf.data() + (size_t) i * ab; yp[i] = ybuf[i]; }
    // Warm up
    for (const auto & op : cands) { op.rows(w.data(), rb, K, 0, R, ap, batched ? 8 : 4, yp, false); }
    std::vector<double> best_us(cands.size(), 1e18);
    constexpr int kRounds = 5;
    const int kReps = batched ? 6 : 8;
    for (int r = 0; r < kRounds; ++r) {
        for (size_t c = 0; c < cands.size(); ++c) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int rep = 0; rep < kReps; ++rep) {
                if (batched) {
                    cands[c].rows(w.data(), rb, K, 0, R, ap, 8, yp, false);
                } else {
                    cands[c].rows(w.data(), rb, K, 0, R, ap, 1, yp, false);
                    cands[c].rows(w.data(), rb, K, 0, R, ap, 4, yp, false);
                }
            }
            const double us = (double) std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  std::chrono::steady_clock::now() - t0).count() * 1e-3;
            if (us < best_us[c]) { best_us[c] = us; }
        }
    }
    size_t best_idx = 0;
    for (size_t c = 1; c < cands.size(); ++c) {
        // Prefer wider/newer tier on near-ties (<= 3% slower) so startup jitter never downgrades AVX-512 VNNI.
        if (best_us[c] <= best_us[best_idx] * 1.03) { best_idx = c; }
    }
    if (!batched) {
        g_tier_report.clear();
        for (size_t c = 0; c < cands.size(); ++c) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%s%s %.0fus", c ? ", " : "", cands[c].name, best_us[c]);
            g_tier_report += buf;
        }
    }
    return cands[best_idx];
}

const MxCpuOps & get_mx_ops() {
    static const MxCpuOps ops = pick_mx_ops_mode(false);
    return ops;
}

const MxCpuOps & get_mx_ops_batch() {
    static const MxCpuOps ops = pick_mx_ops_mode(true);
    return ops;
}

inline void run_pools(thread_pool * const * pools, int n_pools, int64_t n_jobs,
                      const std::function<void(int64_t, int64_t)> * fns, int64_t min_chunk) {
    if (n_pools <= 1) {
        pools[0]->parallel_for(n_jobs, fns[0], min_chunk);
        return;
    }
    for (int X = 1; X < n_pools; ++X) {
        pools[X]->start(n_jobs, fns[X], min_chunk);
    }
    pools[0]->start(n_jobs, fns[0], min_chunk);
    pools[0]->help();
    pools[0]->wait();
    for (int X = 1; X < n_pools; ++X) {
        pools[X]->wait();
    }
}

void mxfp4_moe_cpu_batch_impl(const MxCpuOps & ops,
                              thread_pool * const * pools, int n_pools, CpuMoeScratch & scratch,
                              int n_uniq,
                              const uint8_t * const * const * up_ptrs,
                              const uint8_t * const * const * dn_ptrs,
                              const int32_t * exp_off, const int32_t * pair_toks, const float * pair_wts,
                              const float * latent, float * out_routed,
                              int T, int L, int Fx) {
    if (T <= 0 || L <= 0 || Fx <= 0) { return; }
    std::memset(out_routed, 0, (size_t) T * (size_t) L * sizeof(float));
    if (n_uniq <= 0 || n_pools <= 0 || !pools || !pools[0]) { return; }

    const int n_pairs = exp_off[n_uniq];
    if (n_pairs <= 0) { return; }

    const bool up_fast = ops.fast_256 && ((L % 256) == 0);
    const bool dn_fast = ops.fast_256 && ((Fx % 256) == 0);
    auto up_rows_fn = up_fast ? ops.rows : rows_q_scalar;
    auto dn_rows_fn = dn_fast ? ops.rows : rows_q_scalar;
    auto up_q_fn    = up_fast ? ops.quant : quant_blocks_scalar;
    auto dn_q_fn    = dn_fast ? ops.quant : quant_blocks_scalar;
    auto act_fn     = ops.act_relu2;

    const size_t up_rb = (size_t) (L / kBlk) * (size_t) kBlkBytes;
    const size_t dn_rb = (size_t) (Fx / kBlk) * (size_t) kBlkBytes;
    const size_t xa    = mx_act_bytes(L);
    const size_t ha    = mx_act_bytes(Fx);

    if (scratch.xq.size() < (size_t) T * xa)                 { scratch.xq.resize((size_t) T * xa); }
    if (scratch.hq.size() < (size_t) n_pairs * ha)           { scratch.hq.resize((size_t) n_pairs * ha); }
    if (scratch.slot_out.size() < (size_t) n_pairs * (size_t) L) {
        scratch.slot_out.resize((size_t) n_pairs * (size_t) L);
    }
    if ((int) scratch.exp_ord.size() < n_uniq)               { scratch.exp_ord.resize((size_t) n_uniq); }

    uint8_t * xq       = scratch.xq.data();
    uint8_t * hq       = scratch.hq.data();
    float *   slot_out = scratch.slot_out.data();
    int32_t * ord      = scratch.exp_ord.data();

    for (int u = 0; u < n_uniq; ++u) { ord[u] = u; }
    // Longest-Processing-Time-first ordering prevents heavy prefill experts from creating barrier stragglers
    if (T >= 4 && n_uniq > 1) {
        std::sort(ord, ord + n_uniq, [&](int32_t a, int32_t b) {
            const int ma = exp_off[a + 1] - exp_off[a];
            const int mb = exp_off[b + 1] - exp_off[b];
            return ma != mb ? (ma > mb) : (a < b);
        });
    }

    // Step 0: Quantize latent[0..T) once into INT8 quad layout
    const int nb_l = L / kBlk;
    if (T >= 16) {
        pools[0]->parallel_for((int64_t) T, [&](int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; ++t) {
                up_q_fn(latent + (size_t) t * (size_t) L, 0, nb_l, xq + (size_t) t * xa, L);
            }
        }, 4);
    } else {
        for (int t = 0; t < T; ++t) {
            up_q_fn(latent + (size_t) t * (size_t) L, 0, nb_l, xq + (size_t) t * xa, L);
        }
    }

    const int nh = std::min(n_pools, kMaxNumaPools);
    const int fx_h = Fx / nh;
    const int l_h  = L / nh;
    const int nt_p = std::max(1, pools[0]->size());

    // MAYA_NC_CPU_FLOW=0: take the two-pass up/down path below instead of the single-barrier flow pipeline.
    // Same bands and kernels either way; only how the lane's threads are scheduled changes.
    static const bool flow_on = [] {
        const char * e = std::getenv("MAYA_NC_CPU_FLOW");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    if (nh == 1 && n_uniq <= 64 && flow_on) {
        // Single-socket flow pipeline (ds4 lesson): 1 thread-pool barrier per layer instead of 2.
        // As soon as all up bands of an expert finish, its down bands immediately enter ready_bits
        // while hq[p] is still hot in L1/L2 cache.
        const int RB = (n_uniq <= 4) ? mxfp4_lane_wave_rows(Fx, n_uniq, nt_p, 32, 64) : 64;
        const int GB = (Fx + RB - 1) / RB;
        const int RD = (n_uniq <= 4) ? mxfp4_lane_wave_rows(L, n_uniq, nt_p, 16, 64)
                                     : ((n_uniq <= 32) ? 32 : 64);
        const int DB = (L + RD - 1) / RD;
        const int J0 = n_uniq * GB;
        const int J2 = n_uniq * DB;

        alignas(64) std::atomic<int32_t>  up_rem[64];
        alignas(64) std::atomic<int32_t>  dn_next[64];
        alignas(64) std::atomic<uint64_t> ready_bits{0};
        alignas(64) std::atomic<int32_t>  up_cursor{0};
        alignas(64) std::atomic<int32_t>  dn_done{0};
        for (int idx = 0; idx < n_uniq; ++idx) {
            up_rem[idx].store(GB, std::memory_order_relaxed);
            dn_next[idx].store(0, std::memory_order_relaxed);
        }

        auto run_up_band = [&](int u, int b) {
            const int r0 = b * RB;
            const int r1 = std::min(Fx, r0 + RB);
            const int nr = r1 - r0;
            const int p0 = exp_off[u];
            const int p1 = exp_off[u + 1];
            const uint8_t * W = up_ptrs[0][u];
            for (int c0 = p0; c0 < p1; c0 += 8) {
                const int c = std::min(8, p1 - c0);
                const uint8_t * ap[8];
                alignas(64) float ybuf[8][64];
                float * yp[8];
                for (int i = 0; i < c; ++i) {
                    ap[i] = xq + (size_t) pair_toks[c0 + i] * xa;
                    yp[i] = ybuf[i];
                }
                up_rows_fn(W, up_rb, L, r0, r1, ap, c, yp, false);
                for (int i = 0; i < c; ++i) {
                    act_fn(ybuf[i], nr);
                    dn_q_fn(ybuf[i], r0 / kBlk, (r0 + nr) / kBlk, hq + (size_t) (c0 + i) * ha, Fx);
                }
            }
        };

        auto run_dn_band = [&](int u, int b) {
            const int r0 = b * RD;
            const int r1 = std::min(L, r0 + RD);
            const int p0 = exp_off[u];
            const int p1 = exp_off[u + 1];
            const uint8_t * W = dn_ptrs[0][u];
            for (int c0 = p0; c0 < p1; c0 += 8) {
                const int c = std::min(8, p1 - c0);
                const uint8_t * ap[8];
                float * yp[8];
                for (int i = 0; i < c; ++i) {
                    ap[i] = hq + (size_t) (c0 + i) * ha;
                    yp[i] = slot_out + (size_t) (c0 + i) * (size_t) L + (size_t) r0;
                }
                dn_rows_fn(W, dn_rb, Fx, r0, r1, ap, c, yp, /*check_nz=*/true);
            }
        };

        const int64_t n_workers = std::max<int64_t>(1, pools[0]->size());
        pools[0]->parallel_for(n_workers, [&](int64_t, int64_t) {
            while (dn_done.load(std::memory_order_acquire) < J2) {
                bool did_dn = false;
                uint64_t bits = ready_bits.load(std::memory_order_acquire);
                while (bits != 0u) {
                    const int idx = ctz64(bits);
                    bits &= bits - 1u;
                    const int b = dn_next[idx].fetch_add(1, std::memory_order_relaxed);
                    if (b < DB) {
                        if (b + 1 == DB) {
                            ready_bits.fetch_and(~(uint64_t(1) << idx), std::memory_order_relaxed);
                        }
                        run_dn_band(ord[idx], b);
                        dn_done.fetch_add(1, std::memory_order_release);
                        did_dn = true;
                        break;
                    }
                    ready_bits.fetch_and(~(uint64_t(1) << idx), std::memory_order_relaxed);
                }
                if (did_dn) { continue; }
                const int j = up_cursor.fetch_add(1, std::memory_order_relaxed);
                if (j < J0) {
                    const int idx = j / GB;
                    const int b   = j % GB;
                    run_up_band(ord[idx], b);
                    if (up_rem[idx].fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        ready_bits.fetch_or(uint64_t(1) << idx, std::memory_order_release);
                    }
                    continue;
                }
                cpu_relax_moe();
            }
        }, /*min_chunk=*/0);
    } else {
        // Step 1: ffn_up + fused clamped_relu2 + fused INT8 block-32 quant into hq (zero huge FP32 h_up buffer!)
        // RB is always a multiple of 32 (whole MXFP4/INT8 blocks), <= 64 so outputs stay L1-resident on stack.
        const int RB = (n_uniq <= 4) ? mxfp4_lane_wave_rows(fx_h, n_uniq, nt_p, 32, 64)
                                     : ((n_uniq <= 32) ? 32 : 64);
        const int GB = (fx_h + RB - 1) / RB;
        const int64_t J0 = (int64_t) n_uniq * (int64_t) GB;

        std::function<void(int64_t, int64_t)> up_fns[kMaxNumaPools];
        for (int X = 0; X < nh; ++X) {
            up_fns[X] = [&, X](int64_t j0, int64_t j1) {
                for (int64_t j = j0; j < j1; ++j) {
                    const int u = ord[(int) (j / GB)];
                    const int b = (int) (j % GB);
                    const int r0 = b * RB;
                    const int r1 = std::min(fx_h, r0 + RB);
                    const int nr = r1 - r0;
                    const int global_r0 = X * fx_h + r0;
                    const int p0 = exp_off[u];
                    const int p1 = exp_off[u + 1];
                    const uint8_t * W = up_ptrs[X][u];

                    for (int c0 = p0; c0 < p1; c0 += 8) {
                        const int c = std::min(8, p1 - c0);
                        const uint8_t * ap[8];
                        alignas(64) float ybuf[8][64];
                        float * yp[8];
                        for (int i = 0; i < c; ++i) {
                            ap[i] = xq + (size_t) pair_toks[c0 + i] * xa;
                            yp[i] = ybuf[i];
                        }
                        up_rows_fn(W, up_rb, L, r0, r1, ap, c, yp, false);
                        for (int i = 0; i < c; ++i) {
                            act_fn(ybuf[i], nr);
                            dn_q_fn(ybuf[i], global_r0 / kBlk, (global_r0 + nr) / kBlk,
                                    hq + (size_t) (c0 + i) * ha, Fx);
                        }
                    }
                }
            };
        }
        run_pools(pools, nh, J0, up_fns, /*min_chunk=*/0);

        // Step 2: ffn_down with group-zero skipping and optional stack copy of hq on multi-socket NUMA decode
        const int RD = (n_uniq <= 4) ? mxfp4_lane_wave_rows(l_h, n_uniq, nt_p, 16, 64)
                                     : ((n_uniq <= 32) ? 32 : 64);
        const int DB = (l_h + RD - 1) / RD;
        const int64_t J2 = (int64_t) n_uniq * (int64_t) DB;
        const bool do_act_copy = (nh > 1) && (ha <= 6144u) && (n_uniq <= 32);

        std::function<void(int64_t, int64_t)> dn_fns[kMaxNumaPools];
        for (int X = 0; X < nh; ++X) {
            dn_fns[X] = [&, X](int64_t j0, int64_t j1) {
                alignas(64) uint8_t abuf[8 * 6144];
                for (int64_t j = j0; j < j1; ++j) {
                    const int u = ord[(int) (j / DB)];
                    const int b = (int) (j % DB);
                    const int r0 = b * RD;
                    const int r1 = std::min(l_h, r0 + RD);
                    const int global_r0 = X * l_h + r0;
                    const int p0 = exp_off[u];
                    const int p1 = exp_off[u + 1];
                    const uint8_t * W = dn_ptrs[X][u];

                    for (int c0 = p0; c0 < p1; c0 += 8) {
                        const int c = std::min(8, p1 - c0);
                        const uint8_t * ap[8];
                        float * yp[8];
                        for (int i = 0; i < c; ++i) {
                            const uint8_t * src = hq + (size_t) (c0 + i) * ha;
                            if (do_act_copy) {
                                std::memcpy(abuf + (size_t) i * 6144u, src, ha);
                                ap[i] = abuf + (size_t) i * 6144u;
                            } else {
                                ap[i] = src;
                            }
                            yp[i] = slot_out + (size_t) (c0 + i) * (size_t) L + (size_t) global_r0;
                        }
                        dn_rows_fn(W, dn_rb, Fx, r0, r1, ap, c, yp, /*check_nz=*/true);
                    }
                }
            };
        }
        run_pools(pools, nh, J2, dn_fns, /*min_chunk=*/0);
    }

    // Step 3: weighted reduction of slot_out into out_routed[T, L]
    if (T < 16) {
        for (int p = 0; p < n_pairs; ++p) {
            ops.axpy(out_routed + (size_t) pair_toks[p] * (size_t) L,
                     slot_out + (size_t) p * (size_t) L, pair_wts[p], L);
        }
    } else {
        if ((int) scratch.tok_cnt.size() < T)         { scratch.tok_cnt.resize((size_t) T); }
        if ((int) scratch.tok_off.size() < T + 1)     { scratch.tok_off.resize((size_t) T + 1u); }
        if ((int) scratch.tok_slots.size() < n_pairs) { scratch.tok_slots.resize((size_t) n_pairs); }
        int32_t * cnt   = scratch.tok_cnt.data();
        int32_t * off   = scratch.tok_off.data();
        int32_t * slots = scratch.tok_slots.data();
        std::memset(cnt, 0, (size_t) T * sizeof(int32_t));
        for (int p = 0; p < n_pairs; ++p) { ++cnt[pair_toks[p]]; }
        off[0] = 0;
        for (int t = 0; t < T; ++t) {
            off[t + 1] = off[t] + cnt[t];
            cnt[t] = off[t];
        }
        for (int p = 0; p < n_pairs; ++p) {
            slots[cnt[pair_toks[p]]++] = p;
        }
        pools[0]->parallel_for((int64_t) T, [&](int64_t t0, int64_t t1) {
            for (int64_t t = t0; t < t1; ++t) {
                float * dst = out_routed + (size_t) t * (size_t) L;
                const int s0 = off[t], s1 = off[t + 1];
                for (int s = s0; s < s1; ++s) {
                    const int p = slots[s];
                    ops.axpy(dst, slot_out + (size_t) p * (size_t) L, pair_wts[p], L);
                }
            }
        }, 4);
    }
}

}  // namespace

const char * mxfp4_cpu_tier_name() {
    return get_mx_ops().name;
}

const char * mxfp4_cpu_tier_report() {
    (void) get_mx_ops();
    return g_tier_report.c_str();
}

bool mxfp4_cpu_tier_supported(const char * tier_name) {
    MxCpuOps op{};
    return lookup_mx_ops(tier_name, op);
}

int mxfp4_lane_wave_rows(int rows_per_node, int ne, int pool_threads, int unit, int max_r) {
    const int fallback = std::min(64, std::max(1, max_r));
    if (ne <= 0 || ne > 4 || rows_per_node <= 0 || pool_threads <= 1 || unit <= 0 || max_r < unit) {
        return fallback;
    }
    const int u_max = (max_r / unit) * unit;
    if (u_max < unit) { return fallback; }
    auto cost_of = [&](int r) -> int64_t {
        const int64_t blocks = ((int64_t) rows_per_node + r - 1) / r;
        const int64_t jobs   = (int64_t) ne * blocks;
        const int64_t waves  = (jobs + pool_threads - 1) / pool_threads;
        return waves * (int64_t) r;
    };
    int best_r = std::max(unit, std::min(u_max, (fallback / unit) * unit));
    int64_t best_cost = cost_of(best_r);
    for (int r = unit; r <= u_max; r += unit) {
        const int64_t c = cost_of(r);
        if (c < best_cost || (c == best_cost && r > best_r)) {
            best_cost = c;
            best_r = r;
        }
    }
    return best_r;
}

double mxfp4_cpu_probe_gbps(thread_pool * const * pools, int n_pools, int L, int Fx) {
    if (n_pools <= 0 || !pools || !pools[0] || L <= 0 || Fx <= 0 || (L % 32) != 0 || (Fx % 32) != 0) {
        return 0.0;
    }
    const MxCpuOps & ops = get_mx_ops();
    const bool fast = ops.fast_256 && ((Fx % 256) == 0);
    auto rows_fn = fast ? ops.rows : rows_q_scalar;
    auto q_fn    = fast ? ops.quant : quant_blocks_scalar;

    // Stream ~32 MiB of MXFP4 rows across the pool(s) (exceeds typical L2/L3 caches -> true RAM read BW).
    const size_t rb = (size_t) (Fx / kBlk) * (size_t) kBlkBytes;
    const size_t target_bytes = 32ull << 20;
    const int n_rows = std::max(64, (int) ((target_bytes + rb - 1u) / rb));
    const size_t total_bytes = (size_t) n_rows * rb;
    const int nh = std::min(n_pools, kMaxNumaPools);
    const int rows_per_node = std::max(1, n_rows / nh);

    std::vector<std::vector<uint8_t>> w_nodes((size_t) nh);
    std::vector<float> y_out((size_t) nh * (size_t) rows_per_node, 0.0f);
    std::vector<uint8_t> act(mx_act_bytes(Fx), 0);
    std::vector<float> xf((size_t) Fx);
    for (int i = 0; i < Fx; ++i) { xf[(size_t) i] = ((float) ((i & 31) - 16)) * 0.05f; }
    q_fn(xf.data(), 0, Fx / kBlk, act.data(), Fx);

    // Parallel first-touch per NUMA node
    for (int X = 0; X < nh; ++X) { w_nodes[(size_t) X].resize((size_t) rows_per_node * rb); }
    const int band = 64;
    const int nb = (rows_per_node + band - 1) / band;
    std::function<void(int64_t, int64_t)> touch_fns[kMaxNumaPools];
    for (int X = 0; X < nh; ++X) {
        touch_fns[X] = [&, X](int64_t b0, int64_t b1) {
            for (int64_t b = b0; b < b1; ++b) {
                const size_t off = (size_t) b * (size_t) band * rb;
                const size_t len = std::min(w_nodes[(size_t) X].size() - off, (size_t) band * rb);
                std::memset(w_nodes[(size_t) X].data() + off, (int) ((b + X) & 0x7f), len);
            }
        };
    }
    run_pools(pools, nh, nb, touch_fns, 1);

    const uint8_t * ap[1] = {act.data()};
    std::function<void(int64_t, int64_t)> bench_fns[kMaxNumaPools];
    for (int X = 0; X < nh; ++X) {
        bench_fns[X] = [&, X](int64_t b0, int64_t b1) {
            for (int64_t b = b0; b < b1; ++b) {
                const int r0 = (int) b * band;
                const int r1 = std::min(rows_per_node, r0 + band);
                float * yp[1] = {y_out.data() + (size_t) X * (size_t) rows_per_node + (size_t) r0};
                rows_fn(w_nodes[(size_t) X].data(), rb, Fx, r0, r1, ap, 1, yp, false);
            }
        };
    }

    // 1 warmup + 3 timed passes
    run_pools(pools, nh, nb, bench_fns, 0);
    double best_gbps = 0.0;
    const double eff_bytes = (double) nh * (double) rows_per_node * (double) rb;
    for (int rep = 0; rep < 3; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        run_pools(pools, nh, nb, bench_fns, 0);
        const double ns = (double) std::chrono::duration_cast<std::chrono::nanoseconds>(
                              std::chrono::steady_clock::now() - t0).count();
        if (ns > 1e3) {
            const double gbps = eff_bytes / ns;
            if (gbps > best_gbps) { best_gbps = gbps; }
        }
    }
    (void) total_bytes;
    return best_gbps;
}

void mxfp4_moe_cpu_batch(thread_pool * const * pools, int n_pools, CpuMoeScratch & scratch,
                         int n_uniq,
                         const uint8_t * const * const * up_ptrs,
                         const uint8_t * const * const * dn_ptrs,
                         const int32_t * exp_off, const int32_t * pair_toks, const float * pair_wts,
                         const float * latent, float * out_routed,
                         int T, int L, int Fx) {
    const int n_pairs = (n_uniq > 0 && exp_off) ? exp_off[n_uniq] : 0;
    const MxCpuOps & ops = (T >= 32 && n_uniq > 0 && n_pairs >= 4 * n_uniq) ? get_mx_ops_batch() : get_mx_ops();
    mxfp4_moe_cpu_batch_impl(ops, pools, n_pools, scratch,
                             n_uniq, up_ptrs, dn_ptrs, exp_off, pair_toks, pair_wts,
                             latent, out_routed, T, L, Fx);
}

void mxfp4_moe_cpu_batch_tier(const char * tier_name,
                              thread_pool * const * pools, int n_pools, CpuMoeScratch & scratch,
                              int n_uniq,
                              const uint8_t * const * const * up_ptrs,
                              const uint8_t * const * const * dn_ptrs,
                              const int32_t * exp_off, const int32_t * pair_toks, const float * pair_wts,
                              const float * latent, float * out_routed,
                              int T, int L, int Fx) {
    MxCpuOps ops{};
    if (!tier_name || !lookup_mx_ops(tier_name, ops)) { ops = get_mx_ops(); }
    mxfp4_moe_cpu_batch_impl(ops, pools, n_pools, scratch,
                             n_uniq, up_ptrs, dn_ptrs, exp_off, pair_toks, pair_wts,
                             latent, out_routed, T, L, Fx);
}

}  // namespace nc
