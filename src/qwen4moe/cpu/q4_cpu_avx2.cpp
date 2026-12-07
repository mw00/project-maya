// Project Maya - qwen4moe
//
// The AVX2 kernels of the CPU lane (q4_cpu.h; the arithmetic and the rules of this file: q4_cpu_kernels.h; the design:
// docs/qwen4moe/CPU_LANE.md). Built on x86-64 only, with -mavx2 -mfma -mf16c (GCC, clang) or /arch:AVX2 (MSVC); the
// dispatcher calls register_avx2 only on a CPU that reports AVX2, FMA and F16C, with an OS that saves the YMM state.
// The AVX-512 lane starts from the kernels registered here (for the types it does not implement itself).
//
// The kernels are in q4_cpu_x86_avx2.inc (shared with q4_cpu_avx512.cpp). What is there: vec_dot and gemm for the 17 lane types, each bit-identical to the generic lane
// (tests/qwen4moe/test_cpu_lane.cpp checks every one):
//   F32, F16, BF16   one 8-float accumulator per (row, token): _mm256_mul_ps then _mm256_add_ps (the reference's eight
//                    partial sums, never fused), k_reduce8, then the n % 8 tail in order. F16 through vcvtph2ps (equal
//                    to k_fp16), BF16 shifted left by 16.
//   32-value blocks  Q8_0, Q5_1, IQ4_NL against q8_32: each block's int32 sum with vpmaddubsw / vpmaddwd, the sums of
//                    8 blocks gathered into one vector, then the FP32 operations of the contract on 8 lanes at once
//                    (lane k = acc[b % 8] of block b = 8 g + k, so the order of every partial sum is kept).
//   256-value blocks the K and IQ types against q8_256: the block is decoded per 32 values into |w| (unsigned bytes) and
//                    the sign of w, the activations take the sign (vpsignb), vpmaddubsw pairs them (no saturation:
//                    |w| <= 128, |q| <= 127), vpmaddwd applies the multiplier of each 16 values, int32 sums; then the
//                    scalar FP32 operations of the contract. Unsigned weights (Q4_K, Q5_K, Q5_1) skip the sign step.
// A gemm decodes each weight block once per tile of tokens and gives every (row, token) the operations of its vec_dot;
// a gemm of one token (a matvec) runs the fused vec_dot.
// Not here: the activation quantizers (the generic ones run) and AVX-VNNI kernels (vpmaddwd applies each group's
// multiplier in the same instruction that widens the pairs, which VNNI cannot do; see CPU_LANE.md).
// Rules (q4_cpu_kernels.h): static functions only, no standard-library containers or algorithms, no global object with
// a constructor; the IQ tables come from third_party/ggml/ggml-common.h; unaligned loads only (blocks sit at any
// address); the code written from the block formats of q4_cpu_kernels.h and q4_quant.cpp.

#include "q4_cpu_kernels.h"

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__) && \
    (defined(_MSC_VER) || (defined(__FMA__) && defined(__F16C__)))
#define Q4_CPU_AVX2_KERNELS 1  // this file is compiled with its instruction-set flags
#include <immintrin.h>
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "../../../third_party/ggml/ggml-common.h"
#endif

// no fused multiply-add (see q4_cpu_kernels.h); GCC gets -ffp-contract=off from cmake/qwen4moe.cmake
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace q4 {
namespace cpu {

#if defined(Q4_CPU_AVX2_KERNELS)

#if defined(_MSC_VER) && !defined(__clang__)
#define K_INL          __forceinline
#define K_VNNI2        /* MSVC: the intrinsics need no attribute */
#define K_VNNI2_ENTRY  /* */
#else
#define K_INL          inline __attribute__((always_inline))
#define K_VNNI2        __attribute__((target("avxvnni")))
#define K_VNNI2_ENTRY  __attribute__((target("avxvnni"), flatten))
#endif

namespace {
#include "q4_cpu_x86_avx2.inc"

static void fitq_tile16_avx2(const uint8_t * q256, const float * x, int64_t xs, int64_t T, float * acc16) {
    for (int64_t t = 0; t < T; ++t) {
        const float * xt = x + t * xs;
        float *       at = acc16 + t * 16;
        const __m256  x0 = _mm256_loadu_ps(xt);
        const __m256  x1 = _mm256_loadu_ps(xt + 8);
        for (int r = 0; r < 16; ++r) {
            const uint8_t * qr = q256 + r * 16;
            const __m128i   b  = _mm_loadu_si128(reinterpret_cast<const __m128i *>(qr));
            const __m256    w0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b));
            const __m256    w1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(b, 8)));
            const __m256    s  = _mm256_add_ps(_mm256_mul_ps(w0, x0), _mm256_mul_ps(w1, x1));
            const __m128    lo = _mm256_castps256_ps128(s);
            const __m128    hi = _mm256_extractf128_ps(s, 1);
            __m128          p  = _mm_add_ps(lo, hi);
            p                  = _mm_add_ps(p, _mm_movehl_ps(p, p));
            p                  = _mm_add_ss(p, _mm_shuffle_ps(p, p, 1));
            at[r] += _mm_cvtss_f32(p);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// AVX2 + optional AVX-VNNI repacked FITQ IMMA slab kernel (128 stored rows x K inputs, K % 64 == 0)

template <int CODE> struct a2_fitq_code;
template <> struct a2_fitq_code<-1> { static constexpr int kS = 0,  W = 64, L = 32, kSc = 0, f = 0, q2 = 0, sc = 0, dl = 0; };
template <> struct a2_fitq_code<0>  { static constexpr int kS = 8,  W = 16, L = 32, kSc = 0, f = 0, q2 = 0, sc = 0, dl = 0; };
template <> struct a2_fitq_code<1>  { static constexpr int kS = 10, W = 20, L = 32, kSc = 0, f = 0, q2 = 0, sc = 0, dl = 0; };
template <> struct a2_fitq_code<2>  { static constexpr int kS = 12, W = 24, L = 32, kSc = 0, f = 0, q2 = 0, sc = 0, dl = 0; };
template <> struct a2_fitq_code<3>  { static constexpr int kS = 14, W = 28, L = 24, kSc = 6, f = 2, q2 = 1, sc = 1, dl = 4; };
template <> struct a2_fitq_code<4>  { static constexpr int kS = 16, W = 32, L = 32, kSc = 8, f = 2, q2 = 0, sc = 1, dl = 4; };
template <> struct a2_fitq_code<5>  { static constexpr int kS = 20, W = 40, L = 32, kSc = 8, f = 3, q2 = 0, sc = 4, dl = 7; };
template <> struct a2_fitq_code<6>  { static constexpr int kS = 24, W = 48, L = 32, kSc = 8, f = 4, q2 = 0, sc = 4, dl = 3; };

#if defined(Q4_CPU_CC_AVXVNNI)
K_VNNI2 static __m256i a2_vnni_dpbusd(__m256i acc, __m256i u, __m256i q) {
    return _mm256_dpbusd_epi32(acc, u, q);
}
#endif

template <bool VNNI>
static K_INL __m256i a2_fitq_dot4_add(__m256i acc, __m256i u, __m256i q, __m256i ones16) {
#if defined(Q4_CPU_CC_AVXVNNI)
    if constexpr (VNNI) {
        return a2_vnni_dpbusd(acc, u, q);
    }
#endif
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u, q), ones16));
}

template <bool VNNI>
static K_INL __m256i a2_fitq_dot4(__m256i u, __m256i q, __m256i ones16) {
#if defined(Q4_CPU_CC_AVXVNNI)
    if constexpr (VNNI) {
        return a2_vnni_dpbusd(_mm256_setzero_si256(), u, q);
    }
#endif
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u, q), ones16);
}

template <int NW, int STEP, int S>
static K_INL __m256i a2_fitq_win_c(const __m256i * Wv) {
    constexpr int e  = (S + 1) * STEP;
    constexpr int B  = 32 * NW;
    constexpr int b  = ((e - 32) % B + B) % B;
    constexpr int i0 = b >> 5;
    constexpr int r  = b & 31;
    if constexpr (r == 0) {
        return Wv[i0];
    } else {
        constexpr int i1 = (i0 + 1 < NW) ? (i0 + 1) : 0;
        return _mm256_or_si256(_mm256_slli_epi32(Wv[i0], r), _mm256_srli_epi32(Wv[i1], 32 - r));
    }
}

template <int CODE, int S>
static K_INL __m256i a2_fitq_sreg_c(const __m256i * Wv) {
    if constexpr (CODE < 0) {
        return Wv[S];
    } else {
        using C = a2_fitq_code<CODE>;
        static constexpr uint32_t k0[4]  = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
        static constexpr uint32_t k1[4]  = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
        static constexpr uint32_t ksy[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
        if constexpr (C::kSc == 0) {
            const __m256i x  = a2_fitq_win_c<C::W, C::kS, S>(Wv);
            const __m256i r1 = _mm256_mullo_epi32(x, _mm256_set1_epi32((int) ksy[S & 3]));
            const __m256i a  = _mm256_and_si256(r1, _mm256_set1_epi32((int) 0x87878787u));
            return _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(a, 4), a), r1);
        } else {
            constexpr int W_C = 2 * C::kSc;
            __m256i       x   = a2_fitq_win_c<W_C, C::kSc, S>(Wv);
            if constexpr (C::L < 32) {
                x = _mm256_and_si256(x, _mm256_set1_epi32((int) ((1u << C::L) - 1u)));
            }
            const __m256i m0f = _mm256_set1_epi32(0x0F0F0F0F);
            const __m256i A   = _mm256_mullo_epi32(x, _mm256_set1_epi32((int) k0[S & 3]));
            const __m256i hi4 = _mm256_and_si256(_mm256_srli_epi32(A, 4), m0f);
            __m256i       cv  = _mm256_sub_epi32(A, _mm256_sub_epi32(_mm256_slli_epi32(hi4, 4), hi4));
            if constexpr (!C::q2) {
                const __m256i B = _mm256_mullo_epi32(x, _mm256_set1_epi32((int) k1[S & 3]));
                cv              = _mm256_add_epi32(cv, _mm256_and_si256(B, m0f));
            }
            __m256i fv;
            if constexpr (C::f == 2) {
                const __m256i wf = Wv[W_C + (S >> 2)];
                constexpr int sh = 2 * (S & 3);
                const __m256i m3 = _mm256_set1_epi32(0x03030303);
                if constexpr (sh == 0) {
                    fv = _mm256_and_si256(wf, m3);
                } else {
                    fv = _mm256_and_si256(_mm256_srli_epi32(wf, sh), m3);
                }
            } else if constexpr (C::f == 4) {
                const __m256i wf = Wv[W_C + (S >> 1)];
                if constexpr ((S & 1) != 0) {
                    fv = _mm256_and_si256(_mm256_srli_epi32(wf, 4), m0f);
                } else {
                    fv = _mm256_and_si256(wf, m0f);
                }
            } else {
                constexpr int g  = S >> 3;
                constexpr int m  = S & 7;
                const __m256i m7 = _mm256_set1_epi32(0x07070707);
                if constexpr (m == 0) {
                    fv = _mm256_and_si256(Wv[W_C + 3 * g], m7);
                } else if constexpr (m == 1) {
                    fv = _mm256_and_si256(_mm256_srli_epi32(Wv[W_C + 3 * g], 3), m7);
                } else if constexpr (m == 2) {
                    fv = _mm256_and_si256(Wv[W_C + 3 * g + 1], m7);
                } else if constexpr (m == 3) {
                    fv = _mm256_and_si256(_mm256_srli_epi32(Wv[W_C + 3 * g + 1], 3), m7);
                } else if constexpr (m == 4) {
                    fv = _mm256_and_si256(Wv[W_C + 3 * g + 2], m7);
                } else if constexpr (m == 5) {
                    fv = _mm256_and_si256(_mm256_srli_epi32(Wv[W_C + 3 * g + 2], 3), m7);
                } else if constexpr (m == 6) {
                    fv = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi32(Wv[W_C + 3 * g], 6), _mm256_set1_epi32(0x03030303)),
                        _mm256_and_si256(_mm256_srli_epi32(Wv[W_C + 3 * g + 1], 4), _mm256_set1_epi32(0x04040404)));
                } else {
                    fv = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi32(Wv[W_C + 3 * g + 1], 7), _mm256_set1_epi32(0x01010101)),
                        _mm256_and_si256(_mm256_srli_epi32(Wv[W_C + 3 * g + 2], 5), _mm256_set1_epi32(0x06060606)));
                }
            }
            if constexpr (C::sc == 1 && C::dl == 4) {
                return _mm256_add_epi32(cv, _mm256_slli_epi32(fv, 2));
            } else if constexpr (C::sc == 4 && C::dl == 7) {
                return _mm256_add_epi32(_mm256_slli_epi32(cv, 2), _mm256_sub_epi32(_mm256_slli_epi32(fv, 3), fv));
            } else {
                return _mm256_add_epi32(_mm256_slli_epi32(cv, 2), _mm256_add_epi32(_mm256_slli_epi32(fv, 1), fv));
            }
        }
    }
}

static K_INL __m256i a2_fitq_pack4_i32(__m256i d0, __m256i d1, __m256i d2, __m256i d3) {
    const __m256i t0 = _mm256_add_epi32(_mm256_unpacklo_epi32(d0, d1), _mm256_unpackhi_epi32(d0, d1));
    const __m256i t1 = _mm256_add_epi32(_mm256_unpacklo_epi32(d2, d3), _mm256_unpackhi_epi32(d2, d3));
    return _mm256_add_epi32(_mm256_unpacklo_epi64(t0, t1), _mm256_unpackhi_epi64(t0, t1));
}

static K_INL __m128i a2_fitq_sum_lanes2(__m256i s4) {
    return _mm_add_epi32(_mm256_castsi256_si128(s4), _mm256_extracti128_si256(s4, 1));
}

template <int CODE, int R, bool VNNI>
static K_INL void a2_fitq_row_step_t1(const __m256i * Wv, const __m256i x, const __m256i ones16,
                                      __m256i (&acc16)[16]) {
    const __m256i q0     = a2_fitq_sreg_c<CODE, 4 * R + 0>(Wv);
    const __m256i q1     = a2_fitq_sreg_c<CODE, 4 * R + 1>(Wv);
    const __m256i q2     = a2_fitq_sreg_c<CODE, 4 * R + 2>(Wv);
    const __m256i q3     = a2_fitq_sreg_c<CODE, 4 * R + 3>(Wv);
    const __m256i u0     = _mm256_unpacklo_epi32(q0, q1);
    const __m256i u1     = _mm256_unpackhi_epi32(q0, q1);
    const __m256i u2     = _mm256_unpacklo_epi32(q2, q3);
    const __m256i u3     = _mm256_unpackhi_epi32(q2, q3);
    const __m256i row_g0 = _mm256_unpacklo_epi64(u0, u2);
    const __m256i row_g1 = _mm256_unpackhi_epi64(u0, u2);
    const __m256i row_g2 = _mm256_unpacklo_epi64(u1, u3);
    const __m256i row_g3 = _mm256_unpackhi_epi64(u1, u3);
    const __m256i d0     = a2_fitq_dot4<VNNI>(row_g0, x, ones16);
    const __m256i d1     = a2_fitq_dot4<VNNI>(row_g1, x, ones16);
    const __m256i d2     = a2_fitq_dot4<VNNI>(row_g2, x, ones16);
    const __m256i d3     = a2_fitq_dot4<VNNI>(row_g3, x, ones16);
    acc16[R]             = _mm256_add_epi32(acc16[R], a2_fitq_pack4_i32(d0, d1, d2, d3));
    if constexpr (R + 1 < 16) {
        a2_fitq_row_step_t1<CODE, R + 1, VNNI>(Wv, x, ones16, acc16);
    }
}

template <int CODE, int R>
static K_INL void a2_fitq_decode_ktq(const __m256i * Wv, uint8_t (*Wdec)[32][4][32], int kk) {
    const __m256i q0     = a2_fitq_sreg_c<CODE, 4 * R + 0>(Wv);
    const __m256i q1     = a2_fitq_sreg_c<CODE, 4 * R + 1>(Wv);
    const __m256i q2     = a2_fitq_sreg_c<CODE, 4 * R + 2>(Wv);
    const __m256i q3     = a2_fitq_sreg_c<CODE, 4 * R + 3>(Wv);
    const __m256i u0     = _mm256_unpacklo_epi32(q0, q1);
    const __m256i u1     = _mm256_unpackhi_epi32(q0, q1);
    const __m256i u2     = _mm256_unpacklo_epi32(q2, q3);
    const __m256i u3     = _mm256_unpackhi_epi32(q2, q3);
    const __m256i row_g0 = _mm256_unpacklo_epi64(u0, u2);
    const __m256i row_g1 = _mm256_unpackhi_epi64(u0, u2);
    const __m256i row_g2 = _mm256_unpacklo_epi64(u1, u3);
    const __m256i row_g3 = _mm256_unpackhi_epi64(u1, u3);
    _mm256_store_si256(reinterpret_cast<__m256i *>(Wdec[R][kk][0]), row_g0);
    _mm256_store_si256(reinterpret_cast<__m256i *>(Wdec[R][kk][1]), row_g1);
    _mm256_store_si256(reinterpret_cast<__m256i *>(Wdec[R][kk][2]), row_g2);
    _mm256_store_si256(reinterpret_cast<__m256i *>(Wdec[R][kk][3]), row_g3);
    if constexpr (R + 1 < 16) {
        a2_fitq_decode_ktq<CODE, R + 1>(Wv, Wdec, kk);
    }
}

template <int TN, bool VNNI>
static K_INL void a2_fitq_gemm_4xN(const uint8_t (*wR)[4][32], int kb_n2, const int8_t * x_base, int K,
                                   const __m256i ones16, int32_t * acc_base, int R, bool add_to_dst) {
    __m256i a0[TN], a1[TN], a2[TN], a3[TN];
    for (int ti = 0; ti < TN; ++ti) {
        a0[ti] = _mm256_setzero_si256();
        a1[ti] = _mm256_setzero_si256();
        a2[ti] = _mm256_setzero_si256();
        a3[ti] = _mm256_setzero_si256();
    }
    for (int kk = 0; kk < kb_n2; ++kk) {
        const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(wR[kk][0]));
        const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(wR[kk][1]));
        const __m256i w2 = _mm256_load_si256(reinterpret_cast<const __m256i *>(wR[kk][2]));
        const __m256i w3 = _mm256_load_si256(reinterpret_cast<const __m256i *>(wR[kk][3]));
        for (int ti = 0; ti < TN; ++ti) {
            const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(
                x_base + (size_t) ti * (size_t) K + (size_t) kk * 32u));
            a0[ti] = a2_fitq_dot4_add<VNNI>(a0[ti], w0, x, ones16);
            a1[ti] = a2_fitq_dot4_add<VNNI>(a1[ti], w1, x, ones16);
            a2[ti] = a2_fitq_dot4_add<VNNI>(a2[ti], w2, x, ones16);
            a3[ti] = a2_fitq_dot4_add<VNNI>(a3[ti], w3, x, ones16);
        }
    }
    alignas(16) int32_t tmp4[4];
    for (int ti = 0; ti < TN; ++ti) {
        _mm_store_si128(reinterpret_cast<__m128i *>(tmp4),
                        a2_fitq_sum_lanes2(a2_fitq_pack4_i32(a0[ti], a1[ti], a2[ti], a3[ti])));
        int32_t * dst = acc_base + (size_t) ti * 128u;
        if (add_to_dst) {
            dst[0 + R]  += tmp4[0];
            dst[16 + R] += tmp4[1];
            dst[32 + R] += tmp4[2];
            dst[48 + R] += tmp4[3];
        } else {
            dst[0 + R]  = tmp4[0];
            dst[16 + R] = tmp4[1];
            dst[32 + R] = tmp4[2];
            dst[48 + R] = tmp4[3];
        }
    }
}

template <int CODE, bool VNNI>
static K_INL void a2_fitq_imma_slab_t1_body(const uint32_t * slab, int K, const int8_t * xq, int32_t * acc_out,
                                            int row_half) {
    constexpr int W      = a2_fitq_code<CODE>::W;
    constexpr int WCH    = W / 4;
    const int     kt_tot = K / 64;
    const __m256i ones16 = _mm256_set1_epi16(1);
    const int     h0     = (row_half == 1) ? 1 : 0;
    const int     h1     = (row_half == 0) ? 1 : 2;

    for (int half = h0; half < h1; ++half) {
        const int l0 = half * 16;
        alignas(32) __m256i acc16[16];
        for (int r = 0; r < 16; ++r) {
            acc16[r] = _mm256_setzero_si256();
        }
        for (int kt = 0; kt < kt_tot; ++kt) {
            const uint32_t * wt = slab + (size_t) kt * (size_t) WCH * 128u;
            const int        kp = (kt == 0 && kt_tot > 1) ? 1 : (kt + 2);
            if (kp < kt_tot) {
                const uint32_t * wn = slab + (size_t) kp * (size_t) WCH * 128u + (size_t) l0 * 4u;
                for (int c = 0; c < WCH; ++c) {
                    _mm_prefetch(reinterpret_cast<const char *>(wn + (size_t) c * 128u), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(wn + (size_t) c * 128u + 16), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(wn + (size_t) c * 128u + 32), _MM_HINT_T0);
                    _mm_prefetch(reinterpret_cast<const char *>(wn + (size_t) c * 128u + 48), _MM_HINT_T0);
                }
            }
            for (int q = 0; q < 2; ++q) {
                alignas(32) __m256i Wv[W];
                for (int c = 0; c < WCH; ++c) {
                    const uint32_t * p  = wt + (size_t) c * 128u + (size_t) l0 * 4u + (size_t) q * 8u;
                    const __m256i    v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + 0));
                    const __m256i    v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + 16));
                    const __m256i    v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + 32));
                    const __m256i    v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + 48));
                    const __m256i    t0 = _mm256_unpacklo_epi32(v0, v1);
                    const __m256i    t1 = _mm256_unpackhi_epi32(v0, v1);
                    const __m256i    t2 = _mm256_unpacklo_epi32(v2, v3);
                    const __m256i    t3 = _mm256_unpackhi_epi32(v2, v3);
                    Wv[4 * c + 0]       = _mm256_unpacklo_epi64(t0, t2);
                    Wv[4 * c + 1]       = _mm256_unpackhi_epi64(t0, t2);
                    Wv[4 * c + 2]       = _mm256_unpacklo_epi64(t1, t3);
                    Wv[4 * c + 3]       = _mm256_unpackhi_epi64(t1, t3);
                }
                const __m256i x =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xq + (size_t) kt * 64u + (size_t) q * 32u));
                a2_fitq_row_step_t1<CODE, 0, VNNI>(Wv, x, ones16, acc16);
            }
        }
        int32_t *           dst = acc_out + (size_t) half * 64u;
        alignas(16) int32_t tmp4[4];
        for (int r = 0; r < 16; ++r) {
            _mm_store_si128(reinterpret_cast<__m128i *>(tmp4), a2_fitq_sum_lanes2(acc16[r]));
            dst[0 + r]  = tmp4[0];
            dst[16 + r] = tmp4[1];
            dst[32 + r] = tmp4[2];
            dst[48 + r] = tmp4[3];
        }
    }
}

template <int CODE, bool VNNI>
static K_INL void a2_fitq_imma_slab_many_body(const uint32_t * slab, int K, const int8_t * xq, int T,
                                              int32_t * acc_out, int row_half) {
    constexpr int W      = a2_fitq_code<CODE>::W;
    constexpr int WCH    = W / 4;
    constexpr int KB_MAX = 16;  // 16 kt tiles = 32 chunks of 32 bytes -> Wdec = 64 KiB (each R = 4 KiB in L1d)
    const int     kt_tot = K / 64;
    const __m256i ones16 = _mm256_set1_epi16(1);
    const int     h0     = (row_half == 1) ? 1 : 0;
    const int     h1     = (row_half == 0) ? 1 : 2;
    alignas(32) uint8_t Wdec[16][2 * KB_MAX][4][32];

    for (int half = h0; half < h1; ++half) {
        const int l0 = half * 16;
        for (int kb0 = 0; kb0 < kt_tot; kb0 += KB_MAX) {
            const int kb_n = (kt_tot - kb0) > KB_MAX ? KB_MAX : (kt_tot - kb0);
            for (int kk = 0; kk < kb_n; ++kk) {
                const int        kt = kb0 + kk;
                const uint32_t * wt = slab + (size_t) kt * (size_t) WCH * 128u;
                if (kk + 1 < kb_n) {
                    const uint32_t * wn = wt + (size_t) WCH * 128u + (size_t) l0 * 4u;
                    for (int c = 0; c < WCH; ++c) {
                        _mm_prefetch(reinterpret_cast<const char *>(wn + (size_t) c * 128u), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char *>(wn + (size_t) c * 128u + 16), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char *>(wn + (size_t) c * 128u + 32), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char *>(wn + (size_t) c * 128u + 48), _MM_HINT_T0);
                    }
                }
                for (int q = 0; q < 2; ++q) {
                    alignas(32) __m256i Wv[W];
                    for (int c = 0; c < WCH; ++c) {
                        const uint32_t * p   = wt + (size_t) c * 128u + (size_t) l0 * 4u + (size_t) q * 8u;
                        const __m256i    v0  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + 0));
                        const __m256i    v1  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + 16));
                        const __m256i    v2  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + 32));
                        const __m256i    v3  = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + 48));
                        const __m256i    t0v = _mm256_unpacklo_epi32(v0, v1);
                        const __m256i    t1v = _mm256_unpackhi_epi32(v0, v1);
                        const __m256i    t2v = _mm256_unpacklo_epi32(v2, v3);
                        const __m256i    t3v = _mm256_unpackhi_epi32(v2, v3);
                        Wv[4 * c + 0]        = _mm256_unpacklo_epi64(t0v, t2v);
                        Wv[4 * c + 1]        = _mm256_unpackhi_epi64(t0v, t2v);
                        Wv[4 * c + 2]        = _mm256_unpacklo_epi64(t1v, t3v);
                        Wv[4 * c + 3]        = _mm256_unpackhi_epi64(t1v, t3v);
                    }
                    a2_fitq_decode_ktq<CODE, 0>(Wv, Wdec, 2 * kk + q);
                }
            }
            const bool add_to_dst = (kb0 > 0);
            const int  kb_n2      = 2 * kb_n;
            for (int R = 0; R < 16; ++R) {
                const uint8_t (*wR)[4][32] = Wdec[R];
                int t0                     = 0;
                for (; t0 + 3 <= T; t0 += 3) {
                    a2_fitq_gemm_4xN<3, VNNI>(wR, kb_n2, xq + (size_t) t0 * (size_t) K + (size_t) kb0 * 64u, K, ones16,
                                              acc_out + (size_t) t0 * 128u + (size_t) half * 64u, R, add_to_dst);
                }
                const int rem = T - t0;
                if (rem == 2) {
                    a2_fitq_gemm_4xN<2, VNNI>(wR, kb_n2, xq + (size_t) t0 * (size_t) K + (size_t) kb0 * 64u, K, ones16,
                                              acc_out + (size_t) t0 * 128u + (size_t) half * 64u, R, add_to_dst);
                } else if (rem == 1) {
                    a2_fitq_gemm_4xN<1, VNNI>(wR, kb_n2, xq + (size_t) t0 * (size_t) K + (size_t) kb0 * 64u, K, ones16,
                                              acc_out + (size_t) t0 * 128u + (size_t) half * 64u, R, add_to_dst);
                }
            }
        }
    }
}

template <int CODE>
static void a2_fitq_imma_slab_code(const uint32_t * slab, int K, const int8_t * xq, int T, int32_t * acc_out,
                                   int row_half) {
    if (T >= 2) {
        a2_fitq_imma_slab_many_body<CODE, false>(slab, K, xq, T, acc_out, row_half);
    } else if (T == 1) {
        a2_fitq_imma_slab_t1_body<CODE, false>(slab, K, xq, acc_out, row_half);
    }
}

static void fitq_imma_slab_avx2(const uint32_t * slab, int code, int K, const int8_t * xq, int T, int32_t * acc_out,
                                int row_half) {
    switch (code) {
        case -1: a2_fitq_imma_slab_code<-1>(slab, K, xq, T, acc_out, row_half); break;
        case 0:  a2_fitq_imma_slab_code<0>(slab, K, xq, T, acc_out, row_half);  break;
        case 1:  a2_fitq_imma_slab_code<1>(slab, K, xq, T, acc_out, row_half);  break;
        case 2:  a2_fitq_imma_slab_code<2>(slab, K, xq, T, acc_out, row_half);  break;
        case 3:  a2_fitq_imma_slab_code<3>(slab, K, xq, T, acc_out, row_half);  break;
        case 4:  a2_fitq_imma_slab_code<4>(slab, K, xq, T, acc_out, row_half);  break;
        case 5:  a2_fitq_imma_slab_code<5>(slab, K, xq, T, acc_out, row_half);  break;
        case 6:  a2_fitq_imma_slab_code<6>(slab, K, xq, T, acc_out, row_half);  break;
        default: a2_fitq_imma_slab_code<-1>(slab, K, xq, T, acc_out, row_half); break;
    }
}

#if defined(Q4_CPU_CC_AVXVNNI)
template <int CODE>
K_VNNI2_ENTRY static void a2_fitq_imma_slab_code_vnni(const uint32_t * slab, int K, const int8_t * xq, int T,
                                                      int32_t * acc_out, int row_half) {
    if (T >= 2) {
        a2_fitq_imma_slab_many_body<CODE, true>(slab, K, xq, T, acc_out, row_half);
    } else if (T == 1) {
        a2_fitq_imma_slab_t1_body<CODE, true>(slab, K, xq, acc_out, row_half);
    }
}

static void fitq_imma_slab_avx2_vnni(const uint32_t * slab, int code, int K, const int8_t * xq, int T,
                                     int32_t * acc_out, int row_half) {
    switch (code) {
        case -1: a2_fitq_imma_slab_code_vnni<-1>(slab, K, xq, T, acc_out, row_half); break;
        case 0:  a2_fitq_imma_slab_code_vnni<0>(slab, K, xq, T, acc_out, row_half);  break;
        case 1:  a2_fitq_imma_slab_code_vnni<1>(slab, K, xq, T, acc_out, row_half);  break;
        case 2:  a2_fitq_imma_slab_code_vnni<2>(slab, K, xq, T, acc_out, row_half);  break;
        case 3:  a2_fitq_imma_slab_code_vnni<3>(slab, K, xq, T, acc_out, row_half);  break;
        case 4:  a2_fitq_imma_slab_code_vnni<4>(slab, K, xq, T, acc_out, row_half);  break;
        case 5:  a2_fitq_imma_slab_code_vnni<5>(slab, K, xq, T, acc_out, row_half);  break;
        case 6:  a2_fitq_imma_slab_code_vnni<6>(slab, K, xq, T, acc_out, row_half);  break;
        default: a2_fitq_imma_slab_code_vnni<-1>(slab, K, xq, T, acc_out, row_half); break;
    }
}
#endif

static K_INL __m256 a2_sign_mask8(uint32_t bits8) {
    const __m256i v   = _mm256_set1_epi32((int) bits8);
    const __m256i bit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i nz  = _mm256_cmpeq_epi32(_mm256_and_si256(v, bit), bit);
    return _mm256_castsi256_ps(_mm256_slli_epi32(nz, 31));
}

static K_INL __m256 a2_fitq_had8(__m256 v) {
    __m256 sw = _mm256_permute_ps(v, 0xB1);
    v         = _mm256_blend_ps(_mm256_add_ps(v, sw), _mm256_sub_ps(sw, v), 0xAA);
    sw        = _mm256_permute_ps(v, 0x4E);
    v         = _mm256_blend_ps(_mm256_add_ps(v, sw), _mm256_sub_ps(sw, v), 0xCC);
    sw        = _mm256_permute2f128_ps(v, v, 0x01);
    v         = _mm256_blend_ps(_mm256_add_ps(v, sw), _mm256_sub_ps(sw, v), 0xF0);
    return v;
}

static K_INL void a2_fitq_had128_regs(__m256 (&r)[16]) {
    for (int i = 0; i < 16; ++i) {
        r[i] = a2_fitq_had8(r[i]);
    }
    for (int i = 0; i < 16; i += 2) {
        const __m256 a = r[i], b = r[i + 1];
        r[i]     = _mm256_add_ps(a, b);
        r[i + 1] = _mm256_sub_ps(a, b);
    }
    for (int i = 0; i < 16; i += 4) {
        for (int j = 0; j < 2; ++j) {
            const __m256 a = r[i + j], b = r[i + j + 2];
            r[i + j]     = _mm256_add_ps(a, b);
            r[i + j + 2] = _mm256_sub_ps(a, b);
        }
    }
    for (int i = 0; i < 16; i += 8) {
        for (int j = 0; j < 4; ++j) {
            const __m256 a = r[i + j], b = r[i + j + 4];
            r[i + j]     = _mm256_add_ps(a, b);
            r[i + j + 4] = _mm256_sub_ps(a, b);
        }
    }
    for (int j = 0; j < 8; ++j) {
        const __m256 a = r[j], b = r[j + 8];
        r[j]     = _mm256_add_ps(a, b);
        r[j + 8] = _mm256_sub_ps(a, b);
    }
}

static K_INL void a2_fitq_had_buf(float * x, int64_t n, int64_t b) {
    if (b <= 1) {
        return;
    }
    const float  sc  = 1.0f / _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss((float) b)));
    const __m256 vsc = _mm256_set1_ps(sc);
    if ((b & (b - 1)) == 0 && (n % b) == 0 && b >= 128) {
        for (int64_t k = 0; k < n; k += b) {
            float * v = x + k;
            for (int64_t c = 0; c < b; c += 128) {
                __m256 r[16];
                for (int i = 0; i < 16; ++i) {
                    r[i] = _mm256_loadu_ps(v + c + i * 8);
                }
                a2_fitq_had128_regs(r);
                if (b == 128) {
                    for (int i = 0; i < 16; ++i) {
                        _mm256_storeu_ps(v + c + i * 8, _mm256_mul_ps(r[i], vsc));
                    }
                } else {
                    for (int i = 0; i < 16; ++i) {
                        _mm256_storeu_ps(v + c + i * 8, r[i]);
                    }
                }
            }
            for (int64_t h = 128; h < b; h <<= 1) {
                const bool last = (h * 2 == b);
                for (int64_t i = 0; i < b; i += 2 * h) {
                    for (int64_t j = 0; j < h; j += 8) {
                        const __m256 a = _mm256_loadu_ps(v + i + j);
                        const __m256 c = _mm256_loadu_ps(v + i + j + h);
                        __m256       s = _mm256_add_ps(a, c);
                        __m256       d = _mm256_sub_ps(a, c);
                        if (last) {
                            s = _mm256_mul_ps(s, vsc);
                            d = _mm256_mul_ps(d, vsc);
                        }
                        _mm256_storeu_ps(v + i + j, s);
                        _mm256_storeu_ps(v + i + j + h, d);
                    }
                }
            }
        }
        return;
    }
    if ((b & (b - 1)) == 0 && (n % b) == 0 && b >= 8) {
        for (int64_t k = 0; k < n; k += b) {
            float * v = x + k;
            for (int64_t c = 0; c < b; c += 8) {
                __m256 r = a2_fitq_had8(_mm256_loadu_ps(v + c));
                if (b == 8) {
                    r = _mm256_mul_ps(r, vsc);
                }
                _mm256_storeu_ps(v + c, r);
            }
            for (int64_t h = 8; h < b; h <<= 1) {
                const bool last = (h * 2 == b);
                for (int64_t i = 0; i < b; i += 2 * h) {
                    for (int64_t j = 0; j < h; j += 8) {
                        const __m256 a = _mm256_loadu_ps(v + i + j);
                        const __m256 c = _mm256_loadu_ps(v + i + j + h);
                        __m256       s = _mm256_add_ps(a, c);
                        __m256       d = _mm256_sub_ps(a, c);
                        if (last) {
                            s = _mm256_mul_ps(s, vsc);
                            d = _mm256_mul_ps(d, vsc);
                        }
                        _mm256_storeu_ps(v + i + j, s);
                        _mm256_storeu_ps(v + i + j + h, d);
                    }
                }
            }
        }
        return;
    }
    for (int64_t k = 0; k < n; k += b) {
        float * v = x + k;
        for (int64_t h = 1; h < b; h <<= 1) {
            for (int64_t i = 0; i < b; i += 2 * h) {
                for (int64_t j = i; j < i + h; ++j) {
                    const float a = v[j], c = v[j + h];
                    v[j]     = a + c;
                    v[j + h] = a - c;
                }
            }
        }
        for (int64_t i = 0; i < b; ++i) {
            v[i] *= sc;
        }
    }
}

static K_INL float a2_hmax_ps(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m        = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m        = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

static K_INL int32_t a2_hsum_i32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s         = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s         = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

static K_INL void a2_fitq_quantize_buf(const float * tmp, int64_t K, int8_t * q127, int32_t * sum127, int8_t * q63,
                                       int32_t * sum63, float * amax_out) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256       vmax      = _mm256_setzero_ps();
    int64_t      i         = 0;
    for (; i + 8 <= K; i += 8) {
        const __m256 v = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(tmp + i));
        vmax           = _mm256_max_ps(vmax, v);
    }
    float amax = a2_hmax_ps(vmax);
    for (; i < K; ++i) {
        const float a = tmp[i] < 0.0f ? -tmp[i] : tmp[i];
        if (a > amax) {
            amax = a;
        }
    }
    *amax_out = amax;
    if (!(amax > 0.0f) || !(amax <= 3.4e38f)) {
        if (q127 != nullptr) {
            std::memset(q127, 0, (size_t) K);
            *sum127 = 0;
        }
        if (q63 != nullptr) {
            std::memset(q63, 0, (size_t) K);
            *sum63 = 0;
        }
        return;
    }
    auto quant_one = [&](float qmax_f, int qmax_i, int8_t * dst, int32_t * sum_out) {
        const __m256  vsc  = _mm256_set1_ps(qmax_f / amax);
        const __m256i vlo  = _mm256_set1_epi32(-qmax_i);
        const __m256i vhi  = _mm256_set1_epi32(qmax_i);
        __m256i       vsum = _mm256_setzero_si256();
        int64_t       k    = 0;
        for (; k + 16 <= K; k += 16) {
            __m256i q0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(tmp + k), vsc));
            __m256i q1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(tmp + k + 8), vsc));
            q0         = _mm256_min_epi32(_mm256_max_epi32(q0, vlo), vhi);
            q1         = _mm256_min_epi32(_mm256_max_epi32(q1, vlo), vhi);
            vsum       = _mm256_add_epi32(vsum, _mm256_add_epi32(q0, q1));
            const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packs_epi32(q0, q1), 0xD8);
            const __m128i p8  = _mm_packs_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1));
            _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + k), p8);
        }
        int32_t sm = a2_hsum_i32(vsum);
        for (; k < K; ++k) {
            const float v = tmp[k] * (qmax_f / amax);
            int32_t     q = (int32_t) (v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
            q             = q > qmax_i ? qmax_i : (q < -qmax_i ? -qmax_i : q);
            dst[k]        = (int8_t) q;
            sm += q;
        }
        *sum_out = sm;
    };
    if (q127 != nullptr) {
        quant_one(127.0f, 127, q127, sum127);
    }
    if (q63 != nullptr) {
        quant_one(63.0f, 63, q63, sum63);
    }
}

static K_INL __m256 a2_fitq_expf_ps(__m256 x) {
    const __m256 lo = _mm256_set1_ps(-87.3f);
    const __m256 hi = _mm256_set1_ps(87.3f);
    x               = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
    const __m256 k  = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504088896341f)),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256       r  = _mm256_sub_ps(x, _mm256_mul_ps(k, _mm256_set1_ps(0.693145751953125f)));
    r               = _mm256_sub_ps(r, _mm256_mul_ps(k, _mm256_set1_ps(1.428606765330187045e-6f)));
    __m256       p  = _mm256_set1_ps(1.3888889e-3f);
    p               = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(8.3333338e-3f));
    p               = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(4.1666668e-2f));
    p               = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.6666667e-1f));
    p               = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(0.5f));
    p               = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.0f));
    p               = _mm256_add_ps(_mm256_mul_ps(p, r), _mm256_set1_ps(1.0f));
    const __m256i ki    = _mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127));
    const __m256  pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(ki, 23));
    return _mm256_mul_ps(p, pow2k);
}

static void fitq_rot_quant_avx2(const float * src, const uint32_t * in_signs, const int32_t * in_perm, int64_t K,
                                int64_t rot_in, float * tmp, int8_t * q127, int32_t * sum127, int8_t * q63,
                                int32_t * sum63, float * amax_out) {
    if (in_perm == nullptr && (K & 7) == 0) {
        if (in_signs != nullptr) {
            for (int64_t i = 0; i < K; i += 8) {
                const uint32_t w   = in_signs[i >> 5];
                const uint32_t sh  = (uint32_t) (i & 24);
                const __m256   sm  = a2_sign_mask8((w >> sh) & 0xFFu);
                const __m256   v   = _mm256_loadu_ps(src + i);
                _mm256_storeu_ps(tmp + i, _mm256_xor_ps(v, sm));
            }
        } else {
            for (int64_t i = 0; i < K; i += 8) {
                _mm256_storeu_ps(tmp + i, _mm256_loadu_ps(src + i));
            }
        }
    } else {
        for (int64_t i = 0; i < K; ++i) {
            float v = in_perm == nullptr ? src[i] : src[in_perm[i]];
            if (in_signs != nullptr && (((in_signs[i >> 5] >> (i & 31)) & 1u) != 0)) {
                v = -v;
            }
            tmp[i] = v;
        }
    }
    if (rot_in > 1) {
        a2_fitq_had_buf(tmp, K, rot_in);
    }
    a2_fitq_quantize_buf(tmp, K, q127, sum127, q63, sum63, amax_out);
}

static void fitq_swiglu_rot_quant_avx2(const float * gate, const float * up, const uint32_t * in_signs,
                                       const int32_t * in_perm, int64_t K, int64_t rot_in, float * tmp, int8_t * q127,
                                       int32_t * sum127, int8_t * q63, int32_t * sum63, float * amax_out) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 one       = _mm256_set1_ps(1.0f);
    if (in_perm == nullptr && (K & 7) == 0) {
        for (int64_t i = 0; i < K; i += 8) {
            const __m256 g = _mm256_loadu_ps(gate + i);
            const __m256 u = _mm256_loadu_ps(up + i);
            const __m256 e = a2_fitq_expf_ps(_mm256_xor_ps(g, sign_mask));
            __m256       v = _mm256_div_ps(_mm256_mul_ps(g, u), _mm256_add_ps(one, e));
            if (in_signs != nullptr) {
                const uint32_t w  = in_signs[i >> 5];
                const uint32_t sh = (uint32_t) (i & 24);
                v                 = _mm256_xor_ps(v, a2_sign_mask8((w >> sh) & 0xFFu));
            }
            _mm256_storeu_ps(tmp + i, v);
        }
    } else {
        for (int64_t i = 0; i < K; ++i) {
            const int64_t idx = in_perm == nullptr ? i : in_perm[i];
            const float   g   = gate[idx];
            const float   e   = _mm_cvtss_f32(_mm256_castps256_ps128(a2_fitq_expf_ps(_mm256_set1_ps(-g))));
            float         v   = (g * up[idx]) / (1.0f + e);
            if (in_signs != nullptr && (((in_signs[i >> 5] >> (i & 31)) & 1u) != 0)) {
                v = -v;
            }
            tmp[i] = v;
        }
    }
    if (rot_in > 1) {
        a2_fitq_had_buf(tmp, K, rot_in);
    }
    a2_fitq_quantize_buf(tmp, K, q127, sum127, q63, sum63, amax_out);
}

static void fitq_imma_finish_avx2(const int32_t * acc, const uint16_t * s_row, const uint32_t * out_signs,
                                  int64_t sr0, int64_t rot_out, float centre, float u_inv, int32_t T_s,
                                  const float * xamax, const int32_t * xsum, float * dst, int64_t dst_stride) {
    const __m256 vu     = _mm256_set1_ps(u_inv);
    const __m256 vsc128 = _mm256_set1_ps(1.0f / _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(128.0f))));
    __m256       rsc[16];
    for (int i = 0; i < 16; ++i) {
        rsc[i] = _mm256_mul_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(s_row + i * 8))), vu);
    }
    for (int32_t t = 0; t < T_s; ++t) {
        const int32_t * at  = acc + (size_t) t * 128u;
        const __m256    vcx = _mm256_set1_ps(centre * (float) xsum[t]);
        const __m256    vax = _mm256_set1_ps(xamax[t]);
        __m256          z[16];
        for (int i = 0; i < 16; ++i) {
            const __m256 f = _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(at + i * 8)));
            z[i]           = _mm256_mul_ps(_mm256_sub_ps(f, vcx), _mm256_mul_ps(vax, rsc[i]));
        }
        float * out_r = dst + (size_t) t * (size_t) dst_stride;
        if (rot_out == 128) {
            a2_fitq_had128_regs(z);
            for (int i = 0; i < 16; ++i) {
                z[i] = _mm256_mul_ps(z[i], vsc128);
            }
        } else if (rot_out > 1) {
            alignas(32) float zb[128];
            for (int i = 0; i < 16; ++i) {
                _mm256_store_ps(zb + i * 8, z[i]);
            }
            a2_fitq_had_buf(zb, 128, rot_out);
            for (int i = 0; i < 16; ++i) {
                z[i] = _mm256_load_ps(zb + i * 8);
            }
        }
        if (out_signs != nullptr && (sr0 & 31) == 0) {
            const uint32_t * sw = out_signs + (sr0 >> 5);
            for (int i = 0; i < 16; ++i) {
                const uint32_t w  = sw[i >> 2];
                const uint32_t sh = (uint32_t) ((i & 3) * 8);
                _mm256_storeu_ps(out_r + i * 8, _mm256_xor_ps(z[i], a2_sign_mask8((w >> sh) & 0xFFu)));
            }
        } else if (out_signs != nullptr) {
            alignas(32) float zb[128];
            for (int i = 0; i < 16; ++i) {
                _mm256_store_ps(zb + i * 8, z[i]);
            }
            for (int r = 0; r < 128; ++r) {
                const int64_t idx = sr0 + r;
                out_r[r] = (((out_signs[idx >> 5] >> (idx & 31)) & 1u) != 0) ? -zb[r] : zb[r];
            }
        } else {
            for (int i = 0; i < 16; ++i) {
                _mm256_storeu_ps(out_r + i * 8, z[i]);
            }
        }
    }
}
}  // namespace

#endif  // Q4_CPU_AVX2_KERNELS

void register_avx2(kernel_table & t, const cpu_features & f, char * extras, size_t extras_size) {
    (void) t;
    (void) f;
    if (extras != nullptr && extras_size > 0) {
        extras[0] = 0;
    }
#if defined(Q4_CPU_AVX2_KERNELS)
    t.type[wt::F32]         = {fdot<0>, fgemm<0>};
    t.type[wt::F16]         = {fdot<1>, fgemm<1>};
    t.type[wt::BF16]        = {fdot<2>, fgemm<2>};
    t.type[wt::Q8_0]        = {dot32<t_q8_0>, gemm32<t_q8_0>};
    t.type[wt::Q5_1]        = {dot32<t_q5_1>, gemm32<t_q5_1>};
    t.type[wt::IQ4_NL]      = {dot32<t_iq4_nl>, gemm32<t_iq4_nl>};
    t.type[wt::Q4_K]        = {dot256<t_q4_K>, gemm256<t_q4_K>};
    t.type[wt::Q5_K]        = {dot256<t_q5_K>, gemm256<t_q5_K>};
    t.type[wt::Q6_K]        = {dot256<t_q6_K>, gemm256<t_q6_K>};
    t.type[wt::IQ4_XS]      = {dot256<t_iq4_xs>, gemm256<t_iq4_xs>};
    t.type[wt::IQ3_XXS]     = {dot256<t_iq3_xxs>, gemm256<t_iq3_xxs>};
    t.type[wt::IQ3_S]       = {dot256<t_iq3_s>, gemm256<t_iq3_s>};
    t.type[wt::IQ2_XXS]     = {dot256<t_iq2_xxs>, gemm256<t_iq2_xxs>};
    t.type[wt::IQ2_XS]      = {dot256<t_iq2_xs>, gemm256<t_iq2_xs>};
    t.type[wt::IQ2_S]       = {dot256<t_iq2_s>, gemm256<t_iq2_s>};
    t.type[wt::IQ1_S]       = {dot256<t_iq1_s>, gemm256<t_iq1_s>};
    t.type[wt::IQ1_M]       = {dot256<t_iq1_m>, gemm256<t_iq1_m>};
    t.fitq_tile16           = fitq_tile16_avx2;
    t.fitq_imma_slab        = fitq_imma_slab_avx2;
    t.fitq_rot_quant        = fitq_rot_quant_avx2;
    t.fitq_swiglu_rot_quant = fitq_swiglu_rot_quant_avx2;
    t.fitq_imma_finish      = fitq_imma_finish_avx2;
#if defined(Q4_CPU_CC_AVXVNNI)
    if (f.avxvnni) {
        t.fitq_imma_slab = fitq_imma_slab_avx2_vnni;
        if (extras != nullptr && extras_size > 4) {
            std::memcpy(extras, "vnni", 5);
        }
    }
#endif
#endif
}

}  // namespace cpu
}  // namespace q4
