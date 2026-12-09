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
#define K_INL         __forceinline
#define K_VNNI2       /* MSVC: AVX-VNNI intrinsics need no attribute */
#define K_VNNI2_ENTRY /* */
#else
#define K_INL         inline __attribute__((always_inline))
#define K_VNNI2       __attribute__((target("avxvnni")))
#define K_VNNI2_ENTRY __attribute__((target("avxvnni"), flatten))
#endif

namespace {
#include "q4_cpu_x86_avx2.inc"

// ---------------------------------------------------------------------------------------------------------------
// FITQ 1.0 AVX2 (and optional AVX-VNNI) 16-row strip kernels

static K_INL uint32_t fitq_extract_msb_a2(const uint32_t * w, int32_t start, int32_t count) {
    const int32_t  wi   = start >> 5;
    const int32_t  bo   = start & 31;
    const uint64_t hi   = w[wi];
    const uint64_t lo   = (bo + count > 32) ? (uint64_t) w[wi + 1] : 0ull;
    const uint64_t pair = (hi << 32) | lo;
    const uint32_t mask = count == 32 ? 0xFFFFFFFFu : ((1u << count) - 1u);
    return (uint32_t) ((pair >> (64 - bo - count)) & (uint64_t) mask);
}

static K_INL uint32_t fitq_cwin_a2(const uint32_t * w, int32_t total_bits, int32_t end_bit, int32_t L) {
    if (end_bit >= L) {
        return fitq_extract_msb_a2(w, end_bit - L, L);
    }
    const int32_t wrap = L - end_bit;
    return (fitq_extract_msb_a2(w, total_bits - wrap, wrap) << end_bit) | fitq_extract_msb_a2(w, 0, end_bit);
}

// Decodes one 16x16 FITQ tile (code 0..6) into 8 __m256i vectors (each holds 2 tile rows = 32 uint8 weights).
static K_INL void fitq_decode_tile_avx2(int8_t code, const uint8_t * tile_ptr, __m256i qrows[8]) {
    uint32_t w[48];
    static const int kW[7] = {16, 20, 24, 28, 32, 40, 48};
    std::memcpy(w, tile_ptr, (size_t) kW[code] * 4);

    if (code <= 2) {
        // Monolithic SyAv family: t2 (kS=8), t2p5 (kS=10), t3 (kS=12)
        const __m256i vK = _mm256_setr_epi32((int) 0x229C08B7u, (int) 0x1721C301u, (int) 0x1CBE79B1u, (int) 0xEF93FDEDu,
                                             (int) 0x229C08B7u, (int) 0x1721C301u, (int) 0x1CBE79B1u, (int) 0xEF93FDEDu);
        const __m256i vM = _mm256_set1_epi32((int) 0x87878787u);
        if (code == 0) {
            uint32_t cw[17];
            cw[0] = w[15];
            std::memcpy(cw + 1, w, 64);
            for (int pair = 0; pair < 8; ++pair) {
                const int r0 = 2 * pair;
                const int r1 = r0 + 1;
                const __m256i vx = _mm256_setr_epi32(
                    (int) ((cw[r0] << 8) | (cw[r0 + 1] >> 24)), (int) ((cw[r0] << 16) | (cw[r0 + 1] >> 16)),
                    (int) ((cw[r0] << 24) | (cw[r0 + 1] >> 8)), (int) cw[r0 + 1],
                    (int) ((cw[r1] << 8) | (cw[r1 + 1] >> 24)), (int) ((cw[r1] << 16) | (cw[r1 + 1] >> 16)),
                    (int) ((cw[r1] << 24) | (cw[r1 + 1] >> 8)), (int) cw[r1 + 1]);
                const __m256i p = _mm256_mullo_epi32(vx, vK);
                const __m256i y = _mm256_and_si256(p, vM);
                qrows[pair]     = _mm256_add_epi32(p, _mm256_add_epi32(y, _mm256_slli_epi32(y, 4)));
            }
        } else {
            const int32_t kS = code == 1 ? 10 : 12;
            const int32_t B  = 64 * kS;
            for (int pair = 0; pair < 8; ++pair) {
                uint32_t x[8];
                for (int s = 0; s < 8; ++s) {
                    const int32_t t = pair * 8 + s;
                    x[s]            = fitq_cwin_a2(w, B, (t + 1) * kS, 32);
                }
                const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x));
                const __m256i p  = _mm256_mullo_epi32(vx, vK);
                const __m256i y  = _mm256_and_si256(p, vM);
                qrows[pair]      = _mm256_add_epi32(p, _mm256_add_epi32(y, _mm256_slli_epi32(y, 4)));
            }
        }
        return;
    }

    const __m256i vK0 = _mm256_setr_epi32((int) 0xA4B0A0D3u, (int) 0x56A38BFBu, (int) 0x67BC822Du, (int) 0xED744423u,
                                          (int) 0xA4B0A0D3u, (int) 0x56A38BFBu, (int) 0x67BC822Du, (int) 0xED744423u);
    const __m256i v0F = _mm256_set1_epi32(0x0F0F0F0F);

    if (code == 3) {
        // t3p5: Q2 (L=24, kS_c=6, W_c=12) + f=2 (sc=1, delta=4)
        const uint32_t * wf  = w + 12;
        const __m256i    v03 = _mm256_set1_epi32(0x03030303);
        for (int pair = 0; pair < 8; ++pair) {
            uint32_t x[8];
            for (int s = 0; s < 8; ++s) {
                const int32_t t = pair * 8 + s;
                x[s]            = fitq_cwin_a2(w, 384, (t + 1) * 6, 24);
            }
            const __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(x));
            const __m256i a  = _mm256_mullo_epi32(vx, vK0);
            const __m256i cv = _mm256_add_epi32(_mm256_and_si256(a, v0F), _mm256_and_si256(_mm256_srli_epi32(a, 4), v0F));
            const uint32_t f0 = wf[2 * pair + 0];
            const uint32_t f1 = wf[2 * pair + 1];
            const __m256i  vf = _mm256_and_si256(
                _mm256_setr_epi32((int) f0, (int) (f0 >> 2), (int) (f0 >> 4), (int) (f0 >> 6),
                                  (int) f1, (int) (f1 >> 2), (int) (f1 >> 4), (int) (f1 >> 6)),
                v03);
            qrows[pair] = _mm256_add_epi32(cv, _mm256_slli_epi32(vf, 2));
        }
        return;
    }

    // t4 (code=4), t5 (code=5), t6 (code=6): Q3 (L=32, kS_c=8, W_c=16) + f=2/3/4
    const __m256i vK1 = _mm256_setr_epi32((int) 0xCA260199u, (int) 0xE0A3BAE7u, (int) 0x30541CA5u, (int) 0x6764AA37u,
                                          (int) 0xCA260199u, (int) 0xE0A3BAE7u, (int) 0x30541CA5u, (int) 0x6764AA37u);
    uint32_t cw[17];
    cw[0] = w[15];
    std::memcpy(cw + 1, w, 64);
    const uint32_t * wf = w + 16;

    for (int pair = 0; pair < 8; ++pair) {
        const int r0 = 2 * pair;
        const int r1 = r0 + 1;
        const __m256i vx = _mm256_setr_epi32(
            (int) ((cw[r0] << 8) | (cw[r0 + 1] >> 24)), (int) ((cw[r0] << 16) | (cw[r0 + 1] >> 16)),
            (int) ((cw[r0] << 24) | (cw[r0 + 1] >> 8)), (int) cw[r0 + 1],
            (int) ((cw[r1] << 8) | (cw[r1 + 1] >> 24)), (int) ((cw[r1] << 16) | (cw[r1 + 1] >> 16)),
            (int) ((cw[r1] << 24) | (cw[r1 + 1] >> 8)), (int) cw[r1 + 1]);
        const __m256i a  = _mm256_mullo_epi32(vx, vK0);
        const __m256i b  = _mm256_mullo_epi32(vx, vK1);
        const __m256i cv = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_and_si256(a, v0F), _mm256_and_si256(_mm256_srli_epi32(a, 4), v0F)),
            _mm256_and_si256(b, v0F));

        if (code == 4) {
            const uint32_t f0 = wf[r0];
            const uint32_t f1 = wf[r1];
            const __m256i  vf = _mm256_and_si256(
                _mm256_setr_epi32((int) f0, (int) (f0 >> 2), (int) (f0 >> 4), (int) (f0 >> 6),
                                  (int) f1, (int) (f1 >> 2), (int) (f1 >> 4), (int) (f1 >> 6)),
                _mm256_set1_epi32(0x03030303));
            qrows[pair] = _mm256_add_epi32(cv, _mm256_slli_epi32(vf, 2));
        } else if (code == 5) {
            const uint32_t u0 = wf[3 * pair + 0];
            const uint32_t u1 = wf[3 * pair + 1];
            const uint32_t u2 = wf[3 * pair + 2];
            const uint32_t s6 = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
            const uint32_t s7 = ((u1 >> 7) & 0x01010101u) | ((u2 >> 5) & 0x06060606u);
            const __m256i  vf = _mm256_setr_epi32(
                (int) (u0 & 0x07070707u), (int) ((u0 >> 3) & 0x07070707u), (int) (u1 & 0x07070707u),
                (int) ((u1 >> 3) & 0x07070707u), (int) (u2 & 0x07070707u), (int) ((u2 >> 3) & 0x07070707u),
                (int) s6, (int) s7);
            // 4*cv + 7*vf = (cv << 2) + (vf << 3) - vf
            qrows[pair] = _mm256_add_epi32(_mm256_slli_epi32(cv, 2),
                                           _mm256_sub_epi32(_mm256_slli_epi32(vf, 3), vf));
        } else {
            // code == 6 (t6): 4*cv + 3*vf
            const uint32_t u0 = wf[2 * r0 + 0];
            const uint32_t u1 = wf[2 * r0 + 1];
            const uint32_t u2 = wf[2 * r1 + 0];
            const uint32_t u3 = wf[2 * r1 + 1];
            const __m256i  vf = _mm256_and_si256(
                _mm256_setr_epi32((int) u0, (int) (u0 >> 4), (int) u1, (int) (u1 >> 4),
                                  (int) u2, (int) (u2 >> 4), (int) u3, (int) (u3 >> 4)),
                v0F);
            // 4*cv + 3*vf = (cv << 2) + (vf << 1) + vf
            qrows[pair] = _mm256_add_epi32(_mm256_slli_epi32(cv, 2),
                                           _mm256_add_epi32(_mm256_slli_epi32(vf, 1), vf));
        }
    }
}

#if defined(Q4_CPU_CC_AVXVNNI)
K_VNNI2 static __m256i fitq_dpbusd_a2(__m256i acc, __m256i u, __m256i a) {
    return _mm256_dpbusd_avx_epi32(acc, u, a);
}
#endif

// Exact int32 accumulation of 2 rows (u: 32 uint8) against broadcast activation (a: 2x16 int8).
// SmallQ=true (t3p5, t4): q <= 57, direct maddubs never saturates.
// SmallQ=false (non-VNNI): bias-shifted (u ^ 0x80) = u - 128 -> |s8| <= 128, 2*128*127 = 32512 <= 32767, exact!
template <bool Vnni, bool SmallQ>
static K_INL __m256i fitq_acc_pair_avx2(__m256i acc, __m256i u, __m256i a, __m256i v80, __m256i ones16) {
#if defined(Q4_CPU_CC_AVXVNNI)
    if constexpr (Vnni) {
        (void) v80;
        (void) ones16;
        return fitq_dpbusd_a2(acc, u, a);
    }
#endif
    if constexpr (SmallQ) {
        (void) v80;
        const __m256i p16 = _mm256_maddubs_epi16(u, a);
        return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones16));
    } else {
        const __m256i vs  = _mm256_xor_si256(u, v80);
        const __m256i vu  = _mm256_abs_epi8(vs);
        const __m256i vas = _mm256_sign_epi8(a, vs);
        const __m256i p16 = _mm256_maddubs_epi16(vu, vas);
        return _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones16));
    }
}

static K_INL void fitq_store_pair_avx2(__m256i acc, int32_t bias, int32_t * out) {
    const __m256i s1 = _mm256_hadd_epi32(acc, acc);
    const __m256i s2 = _mm256_hadd_epi32(s1, s1);
    out[0]           = _mm256_cvtsi256_si32(s2) + bias;
    out[1]           = _mm256_extract_epi32(s2, 4) + bias;
}

template <bool Vnni, bool SmallQ>
static void fitq_strip_avx2_impl(int8_t code, const uint8_t * strip_data, int64_t K, const int8_t * a_q,
                                 const int32_t * xsum, int64_t nt, int32_t * acc_out) {
    static const int kW[7]     = {16, 20, 24, 28, 32, 40, 48};
    const int64_t    tiles_k   = K / 16;
    const size_t     tstride   = code >= 0 ? (size_t) kW[code] * 4 : 0;
    const __m256i    v80       = _mm256_set1_epi8((char) 0x80u);
    const __m256i    ones16    = _mm256_set1_epi16(1);
    const bool       add_bias  = (!Vnni && !SmallQ);

    constexpr int64_t TB = 4;
    for (int64_t t0 = 0; t0 < nt; t0 += TB) {
        const int64_t tn = (nt - t0) < TB ? (nt - t0) : TB;
        __m256i       a0[8], a1[8], a2[8], a3[8];
        for (int p = 0; p < 8; ++p) {
            a0[p] = _mm256_setzero_si256();
            a1[p] = _mm256_setzero_si256();
            a2[p] = _mm256_setzero_si256();
            a3[p] = _mm256_setzero_si256();
        }
        for (int64_t tc = 0; tc < tiles_k; ++tc) {
            __m256i qrows[8];
            if (code < 0) {
                for (int p = 0; p < 8; ++p) {
                    const __m128i lo = _mm_loadu_si128(
                        reinterpret_cast<const __m128i *>(strip_data + (size_t) (2 * p + 0) * (size_t) K + (size_t) tc * 16));
                    const __m128i hi = _mm_loadu_si128(
                        reinterpret_cast<const __m128i *>(strip_data + (size_t) (2 * p + 1) * (size_t) K + (size_t) tc * 16));
                    qrows[p] = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
                }
            } else {
                fitq_decode_tile_avx2(code, strip_data + (size_t) tc * tstride, qrows);
            }
            const __m256i va0 = _mm256_broadcastsi128_si256(
                _mm_loadu_si128(reinterpret_cast<const __m128i *>(a_q + (t0 + 0) * K + tc * 16)));
            for (int p = 0; p < 8; ++p) {
                a0[p] = fitq_acc_pair_avx2<Vnni, SmallQ>(a0[p], qrows[p], va0, v80, ones16);
            }
            if (tn > 1) {
                const __m256i va1 = _mm256_broadcastsi128_si256(
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(a_q + (t0 + 1) * K + tc * 16)));
                for (int p = 0; p < 8; ++p) {
                    a1[p] = fitq_acc_pair_avx2<Vnni, SmallQ>(a1[p], qrows[p], va1, v80, ones16);
                }
            }
            if (tn > 2) {
                const __m256i va2 = _mm256_broadcastsi128_si256(
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(a_q + (t0 + 2) * K + tc * 16)));
                for (int p = 0; p < 8; ++p) {
                    a2[p] = fitq_acc_pair_avx2<Vnni, SmallQ>(a2[p], qrows[p], va2, v80, ones16);
                }
            }
            if (tn > 3) {
                const __m256i va3 = _mm256_broadcastsi128_si256(
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(a_q + (t0 + 3) * K + tc * 16)));
                for (int p = 0; p < 8; ++p) {
                    a3[p] = fitq_acc_pair_avx2<Vnni, SmallQ>(a3[p], qrows[p], va3, v80, ones16);
                }
            }
        }
        const int32_t b0 = add_bias ? 128 * xsum[t0 + 0] : 0;
        for (int p = 0; p < 8; ++p) {
            fitq_store_pair_avx2(a0[p], b0, acc_out + (t0 + 0) * 16 + 2 * p);
        }
        if (tn > 1) {
            const int32_t b1 = add_bias ? 128 * xsum[t0 + 1] : 0;
            for (int p = 0; p < 8; ++p) {
                fitq_store_pair_avx2(a1[p], b1, acc_out + (t0 + 1) * 16 + 2 * p);
            }
        }
        if (tn > 2) {
            const int32_t b2 = add_bias ? 128 * xsum[t0 + 2] : 0;
            for (int p = 0; p < 8; ++p) {
                fitq_store_pair_avx2(a2[p], b2, acc_out + (t0 + 2) * 16 + 2 * p);
            }
        }
        if (tn > 3) {
            const int32_t b3 = add_bias ? 128 * xsum[t0 + 3] : 0;
            for (int p = 0; p < 8; ++p) {
                fitq_store_pair_avx2(a3[p], b3, acc_out + (t0 + 3) * 16 + 2 * p);
            }
        }
    }
}

static void fitq_strip_avx2(int8_t code, const uint8_t * strip_data, int64_t K, const int8_t * a_q,
                            const int32_t * xsum, int64_t nt, int32_t * acc_out) {
    if (code == 3 || code == 4) {
        fitq_strip_avx2_impl<false, true>(code, strip_data, K, a_q, xsum, nt, acc_out);
    } else {
        fitq_strip_avx2_impl<false, false>(code, strip_data, K, a_q, xsum, nt, acc_out);
    }
}

#if defined(Q4_CPU_CC_AVXVNNI)
K_VNNI2_ENTRY static void fitq_strip_avxvnni(int8_t code, const uint8_t * strip_data, int64_t K, const int8_t * a_q,
                                             const int32_t * xsum, int64_t nt, int32_t * acc_out) {
    fitq_strip_avx2_impl<true, false>(code, strip_data, K, a_q, xsum, nt, acc_out);
}
#endif

}  // namespace

#endif  // Q4_CPU_AVX2_KERNELS

void register_avx2(kernel_table & t, const cpu_features & f, char * extras, size_t extras_size) {
    (void) t;
    (void) f;
    if (extras != nullptr && extras_size > 0) {
        extras[0] = 0;
    }
#if defined(Q4_CPU_AVX2_KERNELS)
    t.type[wt::F32]     = {fdot<0>, fgemm<0>};
    t.type[wt::F16]     = {fdot<1>, fgemm<1>};
    t.type[wt::BF16]    = {fdot<2>, fgemm<2>};
    t.type[wt::Q8_0]    = {dot32<t_q8_0>, gemm32<t_q8_0>};
    t.type[wt::Q5_1]    = {dot32<t_q5_1>, gemm32<t_q5_1>};
    t.type[wt::IQ4_NL]  = {dot32<t_iq4_nl>, gemm32<t_iq4_nl>};
    t.type[wt::Q4_K]    = {dot256<t_q4_K>, gemm256<t_q4_K>};
    t.type[wt::Q5_K]    = {dot256<t_q5_K>, gemm256<t_q5_K>};
    t.type[wt::Q6_K]    = {dot256<t_q6_K>, gemm256<t_q6_K>};
    t.type[wt::IQ4_XS]  = {dot256<t_iq4_xs>, gemm256<t_iq4_xs>};
    t.type[wt::IQ3_XXS] = {dot256<t_iq3_xxs>, gemm256<t_iq3_xxs>};
    t.type[wt::IQ3_S]   = {dot256<t_iq3_s>, gemm256<t_iq3_s>};
    t.type[wt::IQ2_XXS] = {dot256<t_iq2_xxs>, gemm256<t_iq2_xxs>};
    t.type[wt::IQ2_XS]  = {dot256<t_iq2_xs>, gemm256<t_iq2_xs>};
    t.type[wt::IQ2_S]   = {dot256<t_iq2_s>, gemm256<t_iq2_s>};
    t.type[wt::IQ1_S]   = {dot256<t_iq1_s>, gemm256<t_iq1_s>};
    t.type[wt::IQ1_M]   = {dot256<t_iq1_m>, gemm256<t_iq1_m>};
    t.fitq_strip        = fitq_strip_avx2;
#if defined(Q4_CPU_CC_AVXVNNI)
    if (f.avxvnni) {
        t.fitq_strip = fitq_strip_avxvnni;
    }
#endif
#endif
}

}  // namespace cpu
}  // namespace q4
