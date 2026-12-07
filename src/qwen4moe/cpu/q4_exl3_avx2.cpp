// Project Maya - qwen4moe
//
// cpu/q4_exl3_avx2.cpp - the EXL3 product on AVX2 with FMA and F16C: cpu/q4_exl3_simd.h. Compiled with the AVX2
// lane's flags; run only where the CPU has them. Eight positions a vector; a position's window words are gathered
// from the tile.

#include "q4_exl3_simd.h"

#include <immintrin.h>

#include <cstdint>
#include <vector>

namespace q4 {
namespace cpu {

namespace {

inline __m256 round16(__m256 v) {
    return _mm256_cvtph_ps(_mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
}

// eight 32-bit values of at most 16 bits as eight packed 16-bit ones
inline __m128i pack16(__m256i a) {
    const __m256i p = _mm256_packus_epi32(a, a);  // per 128-bit half: a0..a3 a0..a3 | a4..a7 a4..a7
    return _mm256_castsi256_si128(_mm256_permute4x64_epi64(p, 0x08));  // a0..a3 a4..a7
}

inline __m256 codebook(__m256i s, int cb, __m256 inv, __m256 bias) {
    if (cb == 2) {
        const __m256i x   = _mm256_mullo_epi32(s, _mm256_set1_epi32((int) 0x83DCD12Du));
        const __m256i m8  = _mm256_set1_epi32(0x00FF00FF);
        const __m256i t   = _mm256_add_epi32(_mm256_and_si256(x, m8), _mm256_and_si256(_mm256_srli_epi32(x, 8), m8));
        const __m256i sum = _mm256_add_epi32(_mm256_and_si256(t, _mm256_set1_epi32(0xFFFF)), _mm256_srli_epi32(t, 16));
        const __m256  h   = _mm256_cvtepi32_ps(_mm256_add_epi32(sum, _mm256_set1_epi32(1024)));
        return round16(_mm256_fmadd_ps(h, inv, bias));
    }
    __m256i x = _mm256_mullo_epi32(s, _mm256_set1_epi32(cb == 1 ? (int) 0xCBAC1FEDu : 89226354));
    if (cb == 0) {
        x = _mm256_add_epi32(x, _mm256_set1_epi32(64248484));
    }
    x = _mm256_xor_si256(_mm256_and_si256(x, _mm256_set1_epi32((int) 0x8fff8fffu)), _mm256_set1_epi32(0x3b603b60));
    const __m128i lo = pack16(_mm256_and_si256(x, _mm256_set1_epi32(0xFFFF)));
    const __m128i hi = pack16(_mm256_srli_epi32(x, 16));
    return round16(_mm256_add_ps(_mm256_cvtph_ps(lo), _mm256_cvtph_ps(hi)));
}

// the 128-point transform of v[0..15] (8 values each): strides 1, 2, 4 inside a register, 8 .. 64 between registers
inline void had128(__m256 * v) {
    for (int k = 0; k < 16; ++k) {
        __m256 x = v[k], t;
        t = _mm256_permute_ps(x, 0xB1);  // stride 1
        x = _mm256_blend_ps(_mm256_add_ps(x, t), _mm256_sub_ps(t, x), 0xAA);
        t = _mm256_permute_ps(x, 0x4E);  // stride 2
        x = _mm256_blend_ps(_mm256_add_ps(x, t), _mm256_sub_ps(t, x), 0xCC);
        t = _mm256_permute2f128_ps(x, x, 0x01);  // stride 4
        x = _mm256_blend_ps(_mm256_add_ps(x, t), _mm256_sub_ps(t, x), 0xF0);
        v[k] = x;
    }
    for (int h = 1; h < 16; h <<= 1) {  // strides 8 .. 64
        for (int k = 0; k < 16; ++k) {
            if ((k & h) == 0) {
                const __m256 a = v[k], b = v[k + h];
                v[k]     = _mm256_add_ps(a, b);
                v[k + h] = _mm256_sub_ps(a, b);
            }
        }
    }
    const __m256 sc = _mm256_set1_ps(0.08838834764831845f);
    for (int k = 0; k < 16; ++k) {
        v[k] = _mm256_mul_ps(v[k], sc);
    }
}

inline __m256 halves(const uint16_t * p) {
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(p)));
}

}  // namespace

void exl3_in_avx2(const float * x, const uint16_t * suh, int64_t n, float * xh) {
    for (int64_t b = 0; b < n; b += 128) {
        __m256 v[16];
        for (int k = 0; k < 16; ++k) {
            v[k] = _mm256_mul_ps(_mm256_loadu_ps(x + b + 8 * k), halves(suh + b + 8 * k));
        }
        had128(v);
        for (int k = 0; k < 16; ++k) {
            _mm256_storeu_ps(xh + b + 8 * k, v[k]);
        }
    }
}

void exl3_out_avx2(float * yr, const uint16_t * svh, int64_t n, float * y) {
    for (int64_t b = 0; b < n; b += 128) {
        __m256 v[16];
        for (int k = 0; k < 16; ++k) {
            v[k] = _mm256_loadu_ps(yr + b + 8 * k);
        }
        had128(v);
        for (int k = 0; k < 16; ++k) {
            _mm256_storeu_ps(y + b + 8 * k, _mm256_mul_ps(v[k], halves(svh + b + 8 * k)));
        }
    }
}

void exl3_cols_avx2(const exl3_layout & L, const uint8_t * trellis, int K, int cb, int64_t n_in, int64_t n_out,
                    const float * xh, int64_t T, int64_t nb0, int64_t nb1, float * yr) {
    const int64_t  kt  = n_in / 16, nt = n_out / 16;
    const uint64_t tb  = 32u * (uint64_t) K;
    const __m256   inv  = _mm256_set1_ps(0.00676727294921875f);  // fp16 0x1eee
    const __m256   bias = _mm256_set1_ps(-10.3828125f);          // fp16 0xc931
    // the input of each position: rows 0 .. 7 or 8 .. 15 of the tile's 16, by row mod 8
    __m256i rsel[32], rhi[32];
    for (int j = 0; j < 32; ++j) {
        const __m256i r = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(L.row + 8 * j));
        rsel[j]         = _mm256_and_si256(r, _mm256_set1_epi32(7));
        rhi[j]          = _mm256_cmpgt_epi32(r, _mm256_set1_epi32(7));
    }
    // the sums: T x 32 vectors, in a float buffer aligned by hand (a vector of __m256 would drop its alignment)
    std::vector<float> acc_buf((size_t) (T * 256 + 16));
    __m256 * const acc = reinterpret_cast<__m256 *>(acc_buf.data() + ((64 - (reinterpret_cast<uintptr_t>(acc_buf.data()) & 63)) & 63) / 4);
    __m256              v[32];
    float               pos[256];
    for (int64_t nb = nb0; nb < nb1; ++nb) {
        for (int64_t q = 0; q < T * 32; ++q) {
            acc[q] = _mm256_setzero_ps();
        }
        for (int64_t kb = 0; kb < kt; ++kb) {
            const int * tw = reinterpret_cast<const int *>(trellis + ((uint64_t) kb * (uint64_t) nt + (uint64_t) nb) * tb);
            for (int j = 0; j < 32; ++j) {
                const __m256i i0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(L.i0 + 8 * j));
                const __m256i i1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(L.i1 + 8 * j));
                const __m256i sh = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(L.sh + 8 * j));
                const __m256i w0 = _mm256_i32gather_epi32(tw, i0, 4), w1 = _mm256_i32gather_epi32(tw, i1, 4);
                const __m256i st = _mm256_and_si256(
                    _mm256_or_si256(_mm256_srlv_epi32(w1, sh),
                                    _mm256_sllv_epi32(w0, _mm256_sub_epi32(_mm256_set1_epi32(32), sh))),
                    _mm256_set1_epi32(0xFFFF));
                v[j] = codebook(st, cb, inv, bias);
            }
            for (int64_t t = 0; t < T; ++t) {
                const float * xr = xh + t * n_in + kb * 16;
                const __m256  xl = _mm256_loadu_ps(xr), xu = _mm256_loadu_ps(xr + 8);
                __m256 *      a  = acc + t * 32;
                for (int j = 0; j < 32; ++j) {
                    const __m256 xp = _mm256_blendv_ps(_mm256_permutevar8x32_ps(xl, rsel[j]),
                                                       _mm256_permutevar8x32_ps(xu, rsel[j]),
                                                       _mm256_castsi256_ps(rhi[j]));
                    a[j]            = _mm256_fmadd_ps(v[j], xp, a[j]);
                }
            }
        }
        for (int64_t t = 0; t < T; ++t) {
            for (int j = 0; j < 32; ++j) {
                _mm256_storeu_ps(pos + 8 * j, acc[t * 32 + j]);
            }
            float * out = yr + t * n_out + nb * 16;
            for (int c = 0; c < 16; ++c) {
                float s = 0.0f;
                for (int k = 0; k < 16; ++k) {
                    s += pos[L.col_pos[c][k]];
                }
                out[c] = s;
            }
        }
    }
}

}  // namespace cpu
}  // namespace q4
