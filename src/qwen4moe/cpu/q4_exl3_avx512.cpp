// Project Maya - qwen4moe
//
// cpu/q4_exl3_avx512.cpp - the EXL3 product on AVX-512 (F, BW, VL, DQ): cpu/q4_exl3_simd.h. Compiled with the AVX-512
// lane's flags; run only where the CPU has them.

#include "q4_exl3_simd.h"

#include <immintrin.h>

#include <cstdint>
#include <vector>

namespace q4 {
namespace cpu {

namespace {

// the words idx of the tile's words in w[0..3] (nw of them, at most 64)
inline __m512i words_at(const __m512i * w, int nw, __m512i idx) {
    const __m512i lo = _mm512_permutex2var_epi32(w[0], idx, w[1]);  // words 0 .. 31 (idx bit 4: w[1])
    if (nw <= 32) {
        return lo;
    }
    const __m512i   hi = _mm512_permutex2var_epi32(w[2], idx, w[3]);  // words 32 .. 63
    const __mmask16 m  = _mm512_test_epi32_mask(idx, _mm512_set1_epi32(32));
    return _mm512_mask_blend_epi32(m, lo, hi);
}

inline __m512 round16(__m512 v) {
    return _mm512_cvtph_ps(_mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
}

// the 16 values of states s (codebook cb)
inline __m512 codebook(__m512i s, int cb, __m512 inv, __m512 bias) {
    if (cb == 2) {
        const __m512i x   = _mm512_mullo_epi32(s, _mm512_set1_epi32((int) 0x83DCD12Du));
        const __m512i m8  = _mm512_set1_epi32(0x00FF00FF);
        const __m512i t   = _mm512_add_epi32(_mm512_and_si512(x, m8), _mm512_and_si512(_mm512_srli_epi32(x, 8), m8));
        const __m512i sum = _mm512_add_epi32(_mm512_and_si512(t, _mm512_set1_epi32(0xFFFF)), _mm512_srli_epi32(t, 16));
        const __m512  h   = _mm512_cvtepi32_ps(_mm512_add_epi32(sum, _mm512_set1_epi32(1024)));
        return round16(_mm512_fmadd_ps(h, inv, bias));  // exact before the rounding (q4_exl3.cpp cb_mul1)
    }
    __m512i x = _mm512_mullo_epi32(s, _mm512_set1_epi32(cb == 1 ? (int) 0xCBAC1FEDu : 89226354));
    if (cb == 0) {
        x = _mm512_add_epi32(x, _mm512_set1_epi32(64248484));
    }
    x                = _mm512_xor_si512(_mm512_and_si512(x, _mm512_set1_epi32((int) 0x8fff8fffu)),
                                        _mm512_set1_epi32(0x3b603b60));
    const __m256i lo = _mm512_cvtepi32_epi16(_mm512_and_si512(x, _mm512_set1_epi32(0xFFFF)));
    const __m256i hi = _mm512_cvtepi32_epi16(_mm512_srli_epi32(x, 16));
    return round16(_mm512_add_ps(_mm512_cvtph_ps(lo), _mm512_cvtph_ps(hi)));
}

// the 128-point transform of v[0..7] (16 values each), the scalar path's butterflies: strides 1, 2, 4, 8 inside a
// register (a + b in the lower lane of a pair, a - b in the upper), 16, 32, 64 between registers; then the scale
inline void had128(__m512 * v) {
    for (int k = 0; k < 8; ++k) {
        __m512 x = v[k], t;
        t = _mm512_permute_ps(x, 0xB1);  // stride 1
        x = _mm512_mask_blend_ps(0xAAAA, _mm512_add_ps(x, t), _mm512_sub_ps(t, x));
        t = _mm512_permute_ps(x, 0x4E);  // stride 2
        x = _mm512_mask_blend_ps(0xCCCC, _mm512_add_ps(x, t), _mm512_sub_ps(t, x));
        t = _mm512_shuffle_f32x4(x, x, 0xB1);  // stride 4
        x = _mm512_mask_blend_ps(0xF0F0, _mm512_add_ps(x, t), _mm512_sub_ps(t, x));
        t = _mm512_shuffle_f32x4(x, x, 0x4E);  // stride 8
        x = _mm512_mask_blend_ps(0xFF00, _mm512_add_ps(x, t), _mm512_sub_ps(t, x));
        v[k] = x;
    }
    for (int h = 1; h < 8; h <<= 1) {  // strides 16, 32, 64: registers k and k + h
        for (int k = 0; k < 8; ++k) {
            if ((k & h) == 0) {
                const __m512 a = v[k], b = v[k + h];
                v[k]     = _mm512_add_ps(a, b);
                v[k + h] = _mm512_sub_ps(a, b);
            }
        }
    }
    const __m512 sc = _mm512_set1_ps(0.08838834764831845f);
    for (int k = 0; k < 8; ++k) {
        v[k] = _mm512_mul_ps(v[k], sc);
    }
}

inline __m512 halves(const uint16_t * p) {
    return _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(p)));
}

}  // namespace

void exl3_in_avx512(const float * x, const uint16_t * suh, int64_t n, float * xh) {
    for (int64_t b = 0; b < n; b += 128) {
        __m512 v[8];
        for (int k = 0; k < 8; ++k) {
            v[k] = _mm512_mul_ps(_mm512_loadu_ps(x + b + 16 * k), halves(suh + b + 16 * k));
        }
        had128(v);
        for (int k = 0; k < 8; ++k) {
            _mm512_storeu_ps(xh + b + 16 * k, v[k]);
        }
    }
}

void exl3_out_avx512(float * yr, const uint16_t * svh, int64_t n, float * y) {
    for (int64_t b = 0; b < n; b += 128) {
        __m512 v[8];
        for (int k = 0; k < 8; ++k) {
            v[k] = _mm512_loadu_ps(yr + b + 16 * k);
        }
        had128(v);
        for (int k = 0; k < 8; ++k) {
            _mm512_storeu_ps(y + b + 16 * k, _mm512_mul_ps(v[k], halves(svh + b + 16 * k)));
        }
    }
}

void exl3_cols_avx512(const exl3_layout & L, const uint8_t * trellis, int K, int cb, int64_t n_in, int64_t n_out,
                      const float * xh, int64_t T, int64_t nb0, int64_t nb1, float * yr) {
    const int      nw  = 8 * K;
    const int64_t  kt  = n_in / 16, nt = n_out / 16;
    const uint64_t tb  = 32u * (uint64_t) K;
    const __m512   inv  = _mm512_set1_ps(_cvtsh_ss(0x1eee));
    const __m512   bias = _mm512_set1_ps(_cvtsh_ss(0xc931));
    // the sums: T x 16 vectors, in a float buffer aligned by hand (a vector of __m512 would drop its alignment)
    std::vector<float> acc_buf((size_t) (T * 256 + 16));
    __m512 * const acc = reinterpret_cast<__m512 *>(acc_buf.data() + ((64 - (reinterpret_cast<uintptr_t>(acc_buf.data()) & 63)) & 63) / 4);
    __m512              v[16];
    float               pos[256];
    for (int64_t nb = nb0; nb < nb1; ++nb) {
        for (int64_t q = 0; q < T * 16; ++q) {
            acc[q] = _mm512_setzero_ps();
        }
        for (int64_t kb = 0; kb < kt; ++kb) {
            const uint32_t * tw = reinterpret_cast<const uint32_t *>(trellis + ((uint64_t) kb * (uint64_t) nt +
                                                                                  (uint64_t) nb) * tb);
            __m512i w[4];
            for (int q = 0; q < 4; ++q) {
                w[q] = q * 16 < nw ? _mm512_loadu_si512(tw + q * 16) : _mm512_setzero_si512();
            }
            for (int j = 0; j < 16; ++j) {
                const __m512i i0 = _mm512_loadu_si512(L.i0 + 16 * j);
                const __m512i i1 = _mm512_loadu_si512(L.i1 + 16 * j);
                const __m512i sh = _mm512_loadu_si512(L.sh + 16 * j);
                const __m512i w0 = words_at(w, nw, i0), w1 = words_at(w, nw, i1);
                // ((w0 << 32 | w1) >> sh) & 0xffff with sh < 32: a shift by 32 gives 0 (sh 0: w1 alone)
                const __m512i st = _mm512_and_si512(
                    _mm512_or_si512(_mm512_srlv_epi32(w1, sh),
                                    _mm512_sllv_epi32(w0, _mm512_sub_epi32(_mm512_set1_epi32(32), sh))),
                    _mm512_set1_epi32(0xFFFF));
                v[j] = codebook(st, cb, inv, bias);
            }
            for (int64_t t = 0; t < T; ++t) {
                const __m512 xr = _mm512_loadu_ps(xh + t * n_in + kb * 16);
                __m512 *     a  = acc + t * 16;
                for (int j = 0; j < 16; ++j) {
                    a[j] = _mm512_fmadd_ps(v[j], _mm512_permutexvar_ps(_mm512_loadu_si512(L.row + 16 * j), xr), a[j]);
                }
            }
        }
        for (int64_t t = 0; t < T; ++t) {
            for (int j = 0; j < 16; ++j) {
                _mm512_storeu_ps(pos + 16 * j, acc[t * 16 + j]);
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
