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
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>

#if defined(__x86_64__) || defined(_M_X64)
#define NC_MX_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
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
constexpr float kVals[16] = {
    0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f,  12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f,
};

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

inline float clamped_relu2_f32(float v) {
    if (v <= 0.0f) { return 0.0f; }
    if (v >= 160.0f) { return 256.0f; }
    const float t = 16.0f * std::tanh(v * 0.0625f);
    return t * t;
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
        const float sc = am * (1.0f / 127.0f);
        int8_t * lo = q + (b >> 2) * 128 + 16 * (b & 3);
        int8_t * hi = lo + 64;
        int32_t s = 0;
        if (am > 0.0f) {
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
                    acc[i][l8] += (float) s * (dw * dx);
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
        const float sc = am * (1.0f / 127.0f);
        int8_t * lo = q + (b >> 2) * 128 + 16 * (b & 3);
        int8_t * hi = lo + 64;
        int32_t s = 0;
        if (am > 0.0f) {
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
    const unsigned b7 = r[1], c7 = r[2];
    c.avx2 = ((b7 >> 5) & 1u) != 0u;
    const bool zmm_os = (xcr0 & 0xE6u) == 0xE6u;
    c.avx512bw = c.avx2 && zmm_os && (((b7 >> 16) & 1u) != 0u) && (((b7 >> 30) & 1u) != 0u);
    c.avx512vnni = c.avx512bw && (((c7 >> 11) & 1u) != 0u);
    return c;
}

#endif  // NC_MX_X86

struct MxCpuOps {
    const char * name;
    void (*quant)(const float *, int, int, uint8_t *, int);
    void (*rows)(const uint8_t *, size_t, int, int, int, const uint8_t * const *, int, float * const *, bool);
    void (*axpy)(float *, const float *, float, int);
    bool fast_256;
};

const MxCpuOps & get_mx_ops() {
    static const MxCpuOps ops = []() -> MxCpuOps {
#if defined(NC_MX_X86)
        const X86Caps c = detect_x86_caps();
        const char * forced = std::getenv("MAYA_NC_CPU_TIER");
        if (forced) {
            if (std::strcmp(forced, "scalar") == 0) {
                return {"scalar", quant_blocks_scalar, rows_q_scalar, f32_axpy_scalar, false};
            }
            if (std::strcmp(forced, "avx2") == 0 && c.avx2) {
                return {"avx2-i8", quant_blocks_avx2, rows_q_avx2, f32_axpy_avx2, true};
            }
            if (std::strcmp(forced, "avx512") == 0 && c.avx512bw) {
                return {"avx512-i8", quant_blocks_avx2, rows_q_avx512, f32_axpy_avx512, true};
            }
        }
        if (c.avx512vnni) {
            return {"avx512vnni-i8", quant_blocks_avx2, rows_q_avx512vnni, f32_axpy_avx512, true};
        }
        if (c.avx512bw) {
            return {"avx512-i8", quant_blocks_avx2, rows_q_avx512, f32_axpy_avx512, true};
        }
        if (c.avx2) {
            return {"avx2-i8", quant_blocks_avx2, rows_q_avx2, f32_axpy_avx2, true};
        }
#endif
        return {"scalar", quant_blocks_scalar, rows_q_scalar, f32_axpy_scalar, false};
    }();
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

}  // namespace

const char * mxfp4_cpu_tier_name() {
    return get_mx_ops().name;
}

void mxfp4_moe_cpu_batch(thread_pool * const * pools, int n_pools, CpuMoeScratch & scratch,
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

    const MxCpuOps & ops = get_mx_ops();
    const bool up_fast = ops.fast_256 && ((L % 256) == 0);
    const bool dn_fast = ops.fast_256 && ((Fx % 256) == 0);
    auto up_rows_fn = up_fast ? ops.rows : rows_q_scalar;
    auto dn_rows_fn = dn_fast ? ops.rows : rows_q_scalar;
    auto up_q_fn    = up_fast ? ops.quant : quant_blocks_scalar;
    auto dn_q_fn    = dn_fast ? ops.quant : quant_blocks_scalar;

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

    // Step 1: ffn_up + fused clamped_relu2 + fused INT8 block-32 quant into hq (zero huge FP32 h_up buffer!)
    // RB is always a multiple of 32 (whole MXFP4/INT8 blocks), <= 64 so outputs stay L1-resident on stack.
    const int RB = (n_uniq <= 32) ? 32 : 64;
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
                        float * row_y = ybuf[i];
                        for (int k = 0; k < nr; ++k) {
                            row_y[k] = clamped_relu2_f32(row_y[k]);
                        }
                        dn_q_fn(row_y, global_r0 / kBlk, (global_r0 + nr) / kBlk,
                                hq + (size_t) (c0 + i) * ha, Fx);
                    }
                }
            }
        };
    }
    run_pools(pools, nh, J0, up_fns, /*min_chunk=*/0);

    // Step 2: ffn_down with group-zero skipping and optional stack copy of hq on multi-socket NUMA decode
    const int RD = (n_uniq <= 32) ? 32 : 64;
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

}  // namespace nc
