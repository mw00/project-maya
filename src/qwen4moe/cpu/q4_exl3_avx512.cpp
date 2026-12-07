// Project Maya - qwen4moe
//
// cpu/q4_exl3_avx512.cpp - the EXL3 product on AVX-512 (F, BW, VL, DQ): cpu/q4_exl3_simd.h. Compiled with the AVX-512
// lane's flags; run only where the CPU has them.

#include "q4_exl3_simd.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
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

// Fast register-blocked K=4 MUL1 (cb==2) matmul over output tile columns [nb0, nb1).
// Uses valignd (alignr) + immediate shifts for zero-LUT bit extraction and keeps all 4*BT quad accumulators in ZMM
// registers across the entire kt loop. ROUND16=true matches the scalar FP16 codebook to <1e-6; ROUND16=false defers
// the linear scale/bias outside kt (matching the GPU fast MUL1 kernels).
template <bool ROUND16, int BT>
void exl3_k4_mul1_block(const uint8_t * trellis, int64_t kt, int64_t nt, int64_t n_out, const float * xpack,
                        const float * sum_x, int64_t nb0, int64_t nb1, float * yr_base, int64_t ldy, int64_t nb_off) {
    const __m512i vmul   = _mm512_set1_epi32((int) 0x83DCD12Du);
    const __m512i vm16   = _mm512_set1_epi32(0x0000FFFF);
    const __m512i v1u8   = _mm512_set1_epi8(1);
    const __m512i v1i16  = _mm512_set1_epi16(1);
    const __m512i v510   = _mm512_set1_epi32(510);
    const __m512i v1024  = _mm512_set1_epi32(1024);
    const __m512  vinv   = _mm512_set1_ps(0.00676727294921875f);  // fp16 0x1eee
    const __m512  vbias  = _mm512_set1_ps(-10.3828125f);          // fp16 0xc931
    const __m512  vkinv  = _mm512_set1_ps(0.00676727294921875f);
    const float   kresid = -0.0018157958984375f;
    const __m512i idx_lo = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m512i idx_hi = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 8, 12, 16, 20, 24, 28);
    (void) n_out;

    auto dec = [&](__m512i s) -> __m512 {
        const __m512i x   = _mm512_mullo_epi32(s, vmul);
        const __m512i t   = _mm512_maddubs_epi16(x, v1u8);
        const __m512i sum = _mm512_madd_epi16(t, v1i16);
        if constexpr (ROUND16) {
            return round16(_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(sum, v1024)), vinv, vbias));
        } else {
            return _mm512_cvtepi32_ps(_mm512_sub_epi32(sum, v510));
        }
    };
    auto hsum4 = [](__m512 v) -> __m512 {
        v = _mm512_add_ps(v, _mm512_permute_ps(v, 0xB1));
        return _mm512_add_ps(v, _mm512_permute_ps(v, 0x4E));
    };

    const uint64_t row_bytes = (uint64_t) nt * 128u;
    for (int64_t nb = nb0; nb < nb1; ++nb) {
        __m512 a03[BT], a47[BT], a8b[BT], acf[BT];
        for (int t = 0; t < BT; ++t) {
            a03[t] = _mm512_setzero_ps();
            a47[t] = _mm512_setzero_ps();
            a8b[t] = _mm512_setzero_ps();
            acf[t] = _mm512_setzero_ps();
        }
        const uint8_t * tp = trellis + (uint64_t) nb * 128u;
        for (int64_t kb = 0; kb < kt; ++kb) {
            if (kb + 4 < kt) {
                const char * pf = reinterpret_cast<const char *>(tp + 4u * row_bytes);
                _mm_prefetch(pf, _MM_HINT_T0);
                _mm_prefetch(pf + 64, _MM_HINT_T0);
            }
            const __m512i W0    = _mm512_loadu_si512(tp);
            const __m512i W1    = _mm512_loadu_si512(tp + 64);
            tp += row_bytes;
            const __m512i prev0 = _mm512_alignr_epi32(W0, W1, 15);
            const __m512i prev1 = _mm512_alignr_epi32(W1, W0, 15);
            const float * xpk   = xpack + (size_t) kb * (size_t) BT * 16u;

            auto acc_pair = [&](__m512i s0, __m512i s1, int q_off, __m512 * alo, __m512 * ahi) {
                const __m512 f0 = dec(s0);
                const __m512 f1 = dec(s1);
                for (int t = 0; t < BT; ++t) {
                    const __m512 xq = _mm512_broadcast_f32x4(_mm_loadu_ps(xpk + t * 16 + q_off));
                    alo[t]          = _mm512_fmadd_ps(f0, xq, alo[t]);
                    ahi[t]          = _mm512_fmadd_ps(f1, xq, ahi[t]);
                }
            };

            acc_pair(_mm512_and_si512(_mm512_or_si512(_mm512_slli_epi32(prev0, 4), _mm512_srli_epi32(W0, 28)), vm16),
                     _mm512_and_si512(_mm512_or_si512(_mm512_slli_epi32(prev1, 4), _mm512_srli_epi32(W1, 28)), vm16),
                     0, a03, a47);
            acc_pair(_mm512_and_si512(_mm512_or_si512(_mm512_slli_epi32(prev0, 8), _mm512_srli_epi32(W0, 24)), vm16),
                     _mm512_and_si512(_mm512_or_si512(_mm512_slli_epi32(prev1, 8), _mm512_srli_epi32(W1, 24)), vm16),
                     4, a03, a47);
            acc_pair(_mm512_and_si512(_mm512_or_si512(_mm512_slli_epi32(prev0, 12), _mm512_srli_epi32(W0, 20)), vm16),
                     _mm512_and_si512(_mm512_or_si512(_mm512_slli_epi32(prev1, 12), _mm512_srli_epi32(W1, 20)), vm16),
                     8, a03, a47);
            acc_pair(_mm512_srli_epi32(W0, 16), _mm512_srli_epi32(W1, 16), 12, a03, a47);
            acc_pair(_mm512_and_si512(_mm512_srli_epi32(W0, 12), vm16),
                     _mm512_and_si512(_mm512_srli_epi32(W1, 12), vm16), 0, a8b, acf);
            acc_pair(_mm512_and_si512(_mm512_srli_epi32(W0, 8), vm16),
                     _mm512_and_si512(_mm512_srli_epi32(W1, 8), vm16), 4, a8b, acf);
            acc_pair(_mm512_and_si512(_mm512_srli_epi32(W0, 4), vm16),
                     _mm512_and_si512(_mm512_srli_epi32(W1, 4), vm16), 8, a8b, acf);
            acc_pair(_mm512_and_si512(W0, vm16), _mm512_and_si512(W1, vm16), 12, a8b, acf);
        }
        for (int t = 0; t < BT; ++t) {
            const __m512 s03 = hsum4(a03[t]);
            const __m512 s47 = hsum4(a47[t]);
            const __m512 s8b = hsum4(a8b[t]);
            const __m512 scf = hsum4(acf[t]);
            const __m512 lo8 = _mm512_permutex2var_ps(s03, idx_lo, s47);
            const __m512 hi8 = _mm512_permutex2var_ps(s8b, idx_hi, scf);
            __m512       o16 = _mm512_mask_blend_ps(0xFF00, lo8, hi8);
            if constexpr (!ROUND16) {
                o16 = _mm512_fmadd_ps(vkinv, o16, _mm512_set1_ps(kresid * sum_x[t]));
            }
            _mm512_storeu_ps(yr_base + (size_t) t * (size_t) ldy + (size_t) (nb - nb_off) * 16u, o16);
        }
    }
}

template <bool ROUND16>
void exl3_k4_mul1_avx512(const uint8_t * trellis, int64_t n_in, int64_t n_out, const float * xh, int64_t T,
                         int64_t nb0, int64_t nb1, float * yr, int64_t ldy = -1, int64_t nb_off = 0) {
    if (ldy < 0) {
        ldy = n_out;
    }
    const int64_t kt = n_in / 16, nt = n_out / 16;
    alignas(64) float  xp_stk[4 * 256 * 16];
    std::vector<float> xp_heap;
    float *            xpack = xp_stk;
    if (kt > 256) {
        xp_heap.resize((size_t) (4 * kt * 16));
        xpack = xp_heap.data();
    }
    for (int64_t t0 = 0; t0 < T; t0 += 4) {
        const int bt       = (int) std::min<int64_t>(4, T - t0);
        float     sum_x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int64_t kb = 0; kb < kt; ++kb) {
            for (int t = 0; t < bt; ++t) {
                const float * xr = xh + (size_t) (t0 + t) * (size_t) n_in + (size_t) kb * 16u;
                float *       xp = xpack + ((size_t) kb * (size_t) bt + (size_t) t) * 16u;
                xp[0]            = xr[0];
                xp[1]            = xr[2];
                xp[2]            = xr[4];
                xp[3]            = xr[6];
                xp[4]            = xr[1];
                xp[5]            = xr[3];
                xp[6]            = xr[5];
                xp[7]            = xr[7];
                xp[8]            = xr[8];
                xp[9]            = xr[10];
                xp[10]           = xr[12];
                xp[11]           = xr[14];
                xp[12]           = xr[9];
                xp[13]           = xr[11];
                xp[14]           = xr[13];
                xp[15]           = xr[15];
                if constexpr (!ROUND16) {
                    sum_x[t] += ((xr[0] + xr[1]) + (xr[2] + xr[3])) + ((xr[4] + xr[5]) + (xr[6] + xr[7])) +
                                ((xr[8] + xr[9]) + (xr[10] + xr[11])) + ((xr[12] + xr[13]) + (xr[14] + xr[15]));
                }
            }
        }
        float * yr_base = yr + (size_t) t0 * (size_t) ldy;
        switch (bt) {
            case 1: exl3_k4_mul1_block<ROUND16, 1>(trellis, kt, nt, n_out, xpack, sum_x, nb0, nb1, yr_base, ldy, nb_off); break;
            case 2: exl3_k4_mul1_block<ROUND16, 2>(trellis, kt, nt, n_out, xpack, sum_x, nb0, nb1, yr_base, ldy, nb_off); break;
            case 3: exl3_k4_mul1_block<ROUND16, 3>(trellis, kt, nt, n_out, xpack, sum_x, nb0, nb1, yr_base, ldy, nb_off); break;
            default: exl3_k4_mul1_block<ROUND16, 4>(trellis, kt, nt, n_out, xpack, sum_x, nb0, nb1, yr_base, ldy, nb_off); break;
        }
    }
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
    if (K == 4 && cb == 2) {
        exl3_k4_mul1_avx512<true>(trellis, n_in, n_out, xh, T, nb0, nb1, yr);
        return;
    }
    const int      nw  = 8 * K;
    const int64_t  kt  = n_in / 16, nt = n_out / 16;
    const uint64_t tb  = 32u * (uint64_t) K;
    const __m512   inv  = _mm512_set1_ps(0.00676727294921875f);  // fp16 0x1eee
    const __m512   bias = _mm512_set1_ps(-10.3828125f);          // fp16 0xc931
    // the sums: T x 16 vectors, stack-allocated for T <= 32 (zero heap contention across threads)
    alignas(64) float  acc_stk[32 * 256];
    std::vector<float> acc_buf;
    __m512 *           acc = nullptr;
    if (T <= 32) {
        acc = reinterpret_cast<__m512 *>(acc_stk);
    } else {
        acc_buf.resize((size_t) (T * 256 + 16));
        acc = reinterpret_cast<__m512 *>(
            acc_buf.data() + ((64 - (reinterpret_cast<uintptr_t>(acc_buf.data()) & 63)) & 63) / 4);
    }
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

void exl3_moe_expert_k4_mul1_avx512(const uint8_t * gate_tr, const uint16_t * gate_suh, const uint16_t * gate_svh,
                                    const uint8_t * up_tr, const uint16_t * up_suh, const uint16_t * up_svh,
                                    const uint8_t * down_tr, const uint16_t * down_suh, const uint16_t * down_svh,
                                    int64_t n_embd, int64_t n_ff, int64_t T, const float * h_x,
                                    const int32_t * tok_ids, const float * wts, uint16_t * out_f16) {
    if (T <= 0) {
        return;
    }
    thread_local std::vector<float> xh_e, g_buf, u_buf, xh_f, d_buf;
    const size_t                    ne = (size_t) T * (size_t) n_embd;
    const size_t                    nf = (size_t) T * (size_t) n_ff;
    if (xh_e.size() < ne) xh_e.resize(ne);
    if (d_buf.size() < ne) d_buf.resize(ne);
    if (g_buf.size() < nf) g_buf.resize(nf);
    if (u_buf.size() < nf) u_buf.resize(nf);
    if (xh_f.size() < nf) xh_f.resize(nf);

    // Gate projection (gather from h_x fused with input Hadamard transform)
    for (int64_t t = 0; t < T; ++t) {
        exl3_in_avx512(h_x + (size_t) tok_ids[t] * (size_t) n_embd, gate_suh, n_embd,
                       xh_e.data() + (size_t) t * (size_t) n_embd);
    }
    exl3_k4_mul1_avx512<false>(gate_tr, n_embd, n_ff, xh_e.data(), T, 0, n_ff / 16, g_buf.data());
    for (int64_t t = 0; t < T; ++t) {
        float * gr = g_buf.data() + (size_t) t * (size_t) n_ff;
        exl3_out_avx512(gr, gate_svh, n_ff, gr);
    }

    // Up projection
    for (int64_t t = 0; t < T; ++t) {
        exl3_in_avx512(h_x + (size_t) tok_ids[t] * (size_t) n_embd, up_suh, n_embd,
                       xh_e.data() + (size_t) t * (size_t) n_embd);
    }
    exl3_k4_mul1_avx512<false>(up_tr, n_embd, n_ff, xh_e.data(), T, 0, n_ff / 16, u_buf.data());
    for (int64_t t = 0; t < T; ++t) {
        float * ur = u_buf.data() + (size_t) t * (size_t) n_ff;
        exl3_out_avx512(ur, up_svh, n_ff, ur);
    }

    // SwiGLU + Down input Hadamard transform
    for (int64_t t = 0; t < T; ++t) {
        float *       gr = g_buf.data() + (size_t) t * (size_t) n_ff;
        const float * ur = u_buf.data() + (size_t) t * (size_t) n_ff;
        for (int64_t c = 0; c < n_ff; ++c) {
            const float g = gr[c];
            gr[c]         = (g / (1.0f + std::exp(-g))) * ur[c];
        }
        exl3_in_avx512(gr, down_suh, n_ff, xh_f.data() + (size_t) t * (size_t) n_ff);
    }

    // Down projection
    exl3_k4_mul1_avx512<false>(down_tr, n_ff, n_embd, xh_f.data(), T, 0, n_embd / 16, d_buf.data());
    for (int64_t t = 0; t < T; ++t) {
        float *      dr  = d_buf.data() + (size_t) t * (size_t) n_embd;
        exl3_out_avx512(dr, down_svh, n_embd, dr);
        const __m512 vwt = _mm512_set1_ps(wts[t]);
        uint16_t *   oh  = out_f16 + (size_t) t * (size_t) n_embd;
        for (int64_t c = 0; c < n_embd; c += 16) {
            const __m512  v = _mm512_mul_ps(_mm512_loadu_ps(dr + c), vwt);
            const __m256i h = _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(oh + c), h);
        }
    }
}

void exl3_in_gather_avx512(const float * h_x, const int32_t * tok_ids, const uint16_t * suh, int64_t n_in, int64_t T,
                           float * xh) {
    for (int64_t t = 0; t < T; ++t) {
        exl3_in_avx512(h_x + (size_t) tok_ids[t] * (size_t) n_in, suh, n_in, xh + (size_t) t * (size_t) n_in);
    }
}

void exl3_k4_mul1_strip_out_avx512(const uint8_t * trellis, const uint16_t * svh, int64_t n_in, int64_t n_out,
                                   const float * xh, int64_t T, int64_t nb0, int64_t nb1, float * y_out) {
    if (T <= 0 || nb0 >= nb1) {
        return;
    }
    exl3_k4_mul1_avx512<false>(trellis, n_in, n_out, xh, T, nb0, nb1, y_out, n_out, 0);
    const int64_t col0  = nb0 * 16;
    const int64_t ncols = (nb1 - nb0) * 16;
    for (int64_t t = 0; t < T; ++t) {
        float * yr = y_out + (size_t) t * (size_t) n_out + (size_t) col0;
        exl3_out_avx512(yr, svh + col0, ncols, yr);
    }
}

void exl3_swiglu_in_avx512(const float * g_in, const float * u_in, const uint16_t * down_suh, int64_t n_ff, int64_t T,
                           float * xh_down) {
    thread_local std::vector<float> tmp;
    if (tmp.size() < (size_t) n_ff) {
        tmp.resize((size_t) n_ff);
    }
    float * tp = tmp.data();
    for (int64_t t = 0; t < T; ++t) {
        const float * gr = g_in + (size_t) t * (size_t) n_ff;
        const float * ur = u_in + (size_t) t * (size_t) n_ff;
        for (int64_t c = 0; c < n_ff; ++c) {
            const float g = gr[c];
            tp[c]         = (g / (1.0f + std::exp(-g))) * ur[c];
        }
        exl3_in_avx512(tp, down_suh, n_ff, xh_down + (size_t) t * (size_t) n_ff);
    }
}

void exl3_k4_mul1_down_strip_f16_avx512(const uint8_t * trellis, const uint16_t * svh, int64_t n_in, int64_t n_out,
                                        const float * xh, int64_t T, int64_t nb0, int64_t nb1, const float * wts,
                                        uint16_t * out_f16) {
    if (T <= 0 || nb0 >= nb1) {
        return;
    }
    const int64_t col0  = nb0 * 16;
    const int64_t ncols = (nb1 - nb0) * 16;
    thread_local std::vector<float> tmp;
    const size_t                    need = (size_t) T * (size_t) ncols;
    if (tmp.size() < need) {
        tmp.resize(need);
    }
    exl3_k4_mul1_avx512<false>(trellis, n_in, n_out, xh, T, nb0, nb1, tmp.data(), ncols, nb0);
    for (int64_t t = 0; t < T; ++t) {
        float *      dr  = tmp.data() + (size_t) t * (size_t) ncols;
        exl3_out_avx512(dr, svh + col0, ncols, dr);
        const __m512 vwt = _mm512_set1_ps(wts[t]);
        uint16_t *   oh  = out_f16 + (size_t) t * (size_t) n_out + (size_t) col0;
        for (int64_t c = 0; c < ncols; c += 16) {
            const __m512  v = _mm512_mul_ps(_mm512_loadu_ps(dr + c), vwt);
            const __m256i h = _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm256_storeu_si256(reinterpret_cast<__m256i *>(oh + c), h);
        }
    }
}

void exl3_in_chunk128_avx512(const float * x128, const uint16_t * suh128, float * xh128) {
    exl3_in_avx512(x128, suh128, 128, xh128);
}

void exl3_k4_mul1_raw_avx512(const uint8_t * trellis, int64_t n_in, int64_t n_out, const float * xh, int64_t T,
                             int64_t nb0, int64_t nb1, float * yr) {
    if (T <= 0 || nb0 >= nb1) {
        return;
    }
    exl3_k4_mul1_avx512<false>(trellis, n_in, n_out, xh, T, nb0, nb1, yr, n_out, 0);
}

void exl3_gu_swiglu_chunk128_avx512(const float * yr_g128, const uint16_t * g_svh128, const float * yr_u128,
                                    const uint16_t * u_svh128, const uint16_t * d_suh128, float * xh_d128) {
    __m512 vg[8], vu[8], va[8];
    for (int k = 0; k < 8; ++k) {
        vg[k] = _mm512_loadu_ps(yr_g128 + k * 16);
        vu[k] = _mm512_loadu_ps(yr_u128 + k * 16);
    }
    had128(vg);
    had128(vu);
    alignas(64) float gs[128], us[128], as[128];
    for (int k = 0; k < 8; ++k) {
        _mm512_store_ps(gs + k * 16, _mm512_mul_ps(vg[k], halves(g_svh128 + k * 16)));
        _mm512_store_ps(us + k * 16, _mm512_mul_ps(vu[k], halves(u_svh128 + k * 16)));
    }
    for (int i = 0; i < 128; ++i) {
        const float g = gs[i];
        as[i]         = (g / (1.0f + std::exp(-g))) * us[i];
    }
    for (int k = 0; k < 8; ++k) {
        va[k] = _mm512_mul_ps(_mm512_load_ps(as + k * 16), halves(d_suh128 + k * 16));
    }
    had128(va);
    for (int k = 0; k < 8; ++k) {
        _mm512_storeu_ps(xh_d128 + k * 16, va[k]);
    }
}

void exl3_down_out_chunk128_avx512(const float * yr_d128, const uint16_t * d_svh128, float wt, bool first,
                                   float * out128) {
    __m512 v[8];
    for (int k = 0; k < 8; ++k) {
        v[k] = _mm512_loadu_ps(yr_d128 + k * 16);
    }
    had128(v);
    const __m512 vwt = _mm512_set1_ps(wt);
    if (first) {
        for (int k = 0; k < 8; ++k) {
            _mm512_storeu_ps(out128 + k * 16, _mm512_mul_ps(_mm512_mul_ps(v[k], halves(d_svh128 + k * 16)), vwt));
        }
    } else {
        for (int k = 0; k < 8; ++k) {
            const __m512 s = _mm512_mul_ps(_mm512_mul_ps(v[k], halves(d_svh128 + k * 16)), vwt);
            _mm512_storeu_ps(out128 + k * 16, _mm512_add_ps(_mm512_loadu_ps(out128 + k * 16), s));
        }
    }
}

}  // namespace cpu
}  // namespace q4
