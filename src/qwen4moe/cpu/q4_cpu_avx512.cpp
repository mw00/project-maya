// Project Maya - qwen4moe
//
// The AVX-512 kernels of the CPU lane (q4_cpu.h; the arithmetic and the rules of this file: q4_cpu_kernels.h; the
// design: docs/qwen4moe/CPU_LANE.md). Built on x86-64 only, with -mavx2 -mfma -mf16c -mavx512f -mavx512bw -mavx512vl
// -mavx512dq (GCC, clang) or /arch:AVX512 (MSVC); the dispatcher calls register_avx512 only on a CPU that runs the
// avx2 lane and reports AVX-512 F, BW, VL and DQ, with an OS that saves the opmask and ZMM state. The avx512 lane
// starts from the avx2 kernels: a type this file does not register keeps its AVX2 kernel.
//
// What is here (each bit-identical to the generic lane; tests/qwen4moe/test_cpu_lane.cpp checks every one):
//   Q8_0, IQ4_NL     q8_32 activations, two blocks per 512-bit register: |w| and the sign mask of w, the activations
//                    negated under the mask, vpmaddubsw + vpmaddwd (or, with AVX512-VNNI, vpdpbusd: the same exact
//                    int32 sums), the sums of 16 blocks gathered into one register, the FP32 operations of the contract
//                    on 16 lanes, then added to the 8 partial sums in block order (blocks j, then j + 8).
//   Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ1_S
//                    q8_256 activations, 64 values per register: |w|, the sign mask, vpmaddubsw, and vpmaddwd with the
//                    multipliers of the four 16-value groups (vpermw from the block's 16 multipliers); exact int32
//                    sums, then the scalar FP32 operations of the contract.
// A gemm of one token (every matvec) takes the type's matvec kernel: the 512-bit dot for IQ4_NL and Q6_K, the shared
// 256-bit dot of q4_cpu_x86_avx2.inc (compiled here) for the others, where it measured faster on Skylake-SP and Zen 5;
// the 512-bit tiles serve two tokens and more (prefill). All are bit-identical, so the pairs stay consistent.
// The other types (F32, F16, BF16, Q5_1, IQ4_XS, IQ3_XXS, IQ3_S, IQ2_S, IQ1_M) keep their AVX2 kernels: the F types
// cannot use 16 lanes for one row without changing the reference's 8 partial sums, and the rest gained nothing
// measurable over AVX2 (their time goes to the table lookups). AVX512-BF16 (vdpbf16ps) is not used: it rounds the
// activations to BF16 and sums differently, which the bit-exact contract excludes.
// Rules (q4_cpu_kernels.h): static functions only, no standard-library containers or algorithms, no global object with
// a constructor; the IQ tables come from third_party/ggml/ggml-common.h; unaligned loads only; the code written from
// the block formats of q4_cpu_kernels.h and q4_quant.cpp. VNNI code only inside functions with
// __attribute__((target("avx512vnni"))) (never a whole-file flag), compiled only when Q4_CPU_CC_AVX512VNNI is defined
// and registered only when the CPU reports it.

#include "q4_cpu_kernels.h"

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX512F__) && defined(__AVX512BW__) && \
    defined(__AVX512VL__) && defined(__AVX512DQ__)
#define Q4_CPU_AVX512_KERNELS 1  // this file is compiled with its instruction-set flags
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

#if defined(Q4_CPU_AVX512_KERNELS)

#if defined(_MSC_VER) && !defined(__clang__)
#define K_INL         __forceinline
#define K_VNNI        /* MSVC: the intrinsics need no attribute */
#define K_VNNI_ENTRY  /* */
#else
#define K_INL         inline __attribute__((always_inline))
#define K_VNNI        __attribute__((target("avx512vnni")))
#define K_VNNI_ENTRY  __attribute__((target("avx512vnni"), flatten))
#endif

namespace {

// the AVX2 kernels, compiled with this file's flags: their matvec serves some types on AVX-512 cores without VNNI
namespace y {
#include "q4_cpu_x86_avx2.inc"
}  // namespace y

// ---------------------------------------------------------------------------------------------------------------
// helpers

K_INL __m512i ld512(const void * p) { return _mm512_loadu_si512(p); }
K_INL __m256i ld256(const void * p) { return _mm256_loadu_si256(static_cast<const __m256i *>(p)); }
K_INL __m128i ld128(const void * p) { return _mm_loadu_si128(static_cast<const __m128i *>(p)); }

K_INL int32_t hsum_i32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s         = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s         = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

K_INL int32_t hsum512(__m512i v) {
    return hsum_i32(_mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1)));
}

K_INL __m512i join(__m256i lo, __m256i hi) { return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1); }

// the activations negated where the weight is negative (the sign step of |w| * q)
K_INL __m512i neg_q(__m512i q, __mmask64 k) { return _mm512_mask_sub_epi8(q, k, _mm512_setzero_si512(), q); }

#if defined(Q4_CPU_CC_AVX512VNNI)
K_VNNI static __m512i vnni_dot(__m512i u, __m512i q) { return _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, q); }
#endif

// |w| . q in int32: per 4 bytes (vpdpbusd) or per 4 bytes as two vpmaddubsw pairs widened by vpmaddwd (both exact)
template <bool V> K_INL __m512i dot4(__m512i u, __m512i q) {
#if defined(Q4_CPU_CC_AVX512VNNI)
    if constexpr (V) {
        return vnni_dot(u, q);
    }
#endif
    return _mm512_madd_epi16(_mm512_maddubs_epi16(u, q), _mm512_set1_epi16(1));
}

// eight registers of two blocks' 8 int32 each (block 2k: lanes 0..7 of v[k], block 2k + 1: lanes 8..15) into one
// register of the 16 block sums, in block order
K_INL __m512i hsum16x16(const __m512i * v) {
    __m512i r[4];
    for (int k = 0; k < 4; ++k) {
        // [blocks 4k .. 4k + 3] x 4 partial sums, one 128-bit lane each
        r[k] = _mm512_add_epi32(_mm512_shuffle_i64x2(v[2 * k], v[2 * k + 1], _MM_SHUFFLE(2, 0, 2, 0)),
                                _mm512_shuffle_i64x2(v[2 * k], v[2 * k + 1], _MM_SHUFFLE(3, 1, 3, 1)));
    }
    const __m512i t0 = _mm512_add_epi32(_mm512_unpacklo_epi32(r[0], r[1]), _mm512_unpackhi_epi32(r[0], r[1]));
    const __m512i t1 = _mm512_add_epi32(_mm512_unpacklo_epi32(r[2], r[3]), _mm512_unpackhi_epi32(r[2], r[3]));
    // 128-bit lane l: the blocks l, 4 + l, 8 + l, 12 + l
    const __m512i s  = _mm512_add_epi32(_mm512_unpacklo_epi64(t0, t1), _mm512_unpackhi_epi64(t0, t1));
    const __m512i ix = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    return _mm512_permutexvar_epi32(ix, s);
}

// 16 blocks' r_b into the 8 partial sums: blocks 0..7 first, then 8..15
K_INL __m256 add16(__m256 acc, __m512 r) {
    acc = _mm256_add_ps(acc, _mm512_castps512_ps256(r));
    return _mm256_add_ps(acc, _mm512_extractf32x8_ps(r, 1));
}

// ---------------------------------------------------------------------------------------------------------------
// 32-value blocks against q8_32: dec2(b0, b1, u, neg) decodes two blocks into one register

struct z_q8_0 {
    using ytype                  = y::t_q8_0;  // its 256-bit kernels (matvec when YMV)
    static constexpr bool    YMV = true;
    static constexpr int64_t bytes = 34;
    static K_INL void        dec2(const uint8_t * b0, const uint8_t * b1, __m512i & u, __mmask64 & neg) {
        const __m512i w = join(ld256(b0 + 2), ld256(b1 + 2));
        u               = _mm512_abs_epi8(w);
        neg             = _mm512_movepi8_mask(w);
    }
};

struct z_iq4_nl {
    using ytype                  = y::t_iq4_nl;  // its 256-bit kernels (matvec when YMV)
    static constexpr bool    YMV = false;
    static constexpr int64_t bytes = 18;
    static K_INL void        dec2(const uint8_t * b0, const uint8_t * b1, __m512i & u, __mmask64 & neg) {
        // [x0, x0, x1, x1]: low nibbles in the 128-bit lanes 0 and 2, high nibbles in 1 and 3
        const __m512i x   = join(_mm256_broadcastsi128_si256(ld128(b0 + 2)), _mm256_broadcastsi128_si256(ld128(b1 + 2)));
        const __m512i nib = _mm512_and_si512(_mm512_mask_blend_epi64(0xCC, x, _mm512_srli_epi16(x, 4)),
                                             _mm512_set1_epi8(0x0F));
        const __m512i w   = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(ld128(kvalues_iq4nl)), nib);
        u                 = _mm512_abs_epi8(w);
        neg               = _mm512_movepi8_mask(w);
    }
};

struct z32x16 {
    __m512i   u[8];
    __mmask64 neg[8];
    __m512    fd;
};

template <class T> K_INL void zdec32(const uint8_t * p, z32x16 & o) {
    uint16_t dh[16];
    for (int k = 0; k < 8; ++k) {
        const uint8_t * b0 = p + (2 * k) * T::bytes;
        T::dec2(b0, b0 + T::bytes, o.u[k], o.neg[k]);
        dh[2 * k]     = k_le16(b0);
        dh[2 * k + 1] = k_le16(b0 + T::bytes);
    }
    o.fd = _mm512_cvtph_ps(ld256(dh));
}

template <class T, bool V> K_INL __m512 zr32(const z32x16 & o, const int8_t * q, const float * dx) {
    __m512i v[8];
    for (int k = 0; k < 8; ++k) {
        v[k] = dot4<V>(o.u[k], neg_q(ld512(q + 64 * k), o.neg[k]));
    }
    const __m512 is = _mm512_cvtepi32_ps(hsum16x16(v));
    return _mm512_mul_ps(_mm512_mul_ps(o.fd, _mm512_loadu_ps(dx)), is);
}

// one block alone (the rest of a row after its groups of 16)
template <class T, bool V> K_INL float zr1(const uint8_t * b, const int8_t * q, float dx) {
    __m512i   u;
    __mmask64 neg;
    T::dec2(b, b, u, neg);
    const __m512i qv = _mm512_maskz_loadu_epi8((__mmask64) 0xFFFFFFFFull, q);  // the second copy meets zeros
    return (k_fp16(k_le16(b)) * dx) * (float) hsum512(dot4<V>(u, neg_q(qv, neg)));
}

template <class T, bool V> K_INL float ztail32(const uint8_t * p, const act_row & a, int64_t i0, int64_t nb, __m256 acc) {
    float s8[8];
    _mm256_storeu_ps(s8, acc);
    for (int64_t i = i0; i < nb; ++i) {
        s8[i & 7] = s8[i & 7] + zr1<T, V>(p + i * T::bytes, a.q + 32 * i, a.d[i]);
    }
    return k_reduce8(s8);
}

template <class T, bool V> float zdot32(const void * w, const act_row & a, int64_t n) {
    const uint8_t * p   = static_cast<const uint8_t *>(w);
    const int64_t   nb  = n / 32;
    __m256          acc = _mm256_setzero_ps();
    int64_t         i   = 0;
    z32x16          o;
    for (; i + 16 <= nb; i += 16) {
        zdec32<T>(p + i * T::bytes, o);
        acc = add16(acc, zr32<T, V>(o, a.q + 32 * i, a.d + i));
    }
    return ztail32<T, V>(p, a, i, nb, acc);
}

// the matvec of a type: the 512-bit dot, or (YMV) the shared 256-bit one, which measured faster for most types on both
// Skylake-SP and Zen 5 (its decode is the cost, and the 512-bit dot keeps more state live); both are bit-identical
template <class T, bool V> float zmv32(const void * w, const act_row & a, int64_t n) {
    if constexpr (T::YMV) {
        return y::dot32<typename T::ytype>(w, a, n);
    } else {
        return zdot32<T, V>(w, a, n);
    }
}

constexpr int64_t k_tile_tokens = 32;

template <class T, bool V>
void zgemm32(const void * w, size_t rb, int64_t nr, const act_row * a, int64_t nt, int64_t n, float * y, int64_t ys) {
    if (nt == 1) {  // one token (a matvec): no tile
        for (int64_t r = 0; r < nr; ++r) {
            y[r] = zmv32<T, V>(static_cast<const uint8_t *>(w) + (size_t) r * rb, a[0], n);
        }
        return;
    }
    const int64_t nb   = n / 32;
    const int64_t nb16 = nb / 16 * 16;
    z32x16        o;
    __m256        acc[k_tile_tokens];
    for (int64_t r = 0; r < nr; ++r) {
        const uint8_t * p = static_cast<const uint8_t *>(w) + (size_t) r * rb;
        for (int64_t t0 = 0; t0 < nt; t0 += k_tile_tokens) {
            const int64_t tn = nt - t0 < k_tile_tokens ? nt - t0 : k_tile_tokens;
            for (int64_t t = 0; t < tn; ++t) {
                acc[t] = _mm256_setzero_ps();
            }
            for (int64_t i = 0; i < nb16; i += 16) {
                zdec32<T>(p + i * T::bytes, o);
                for (int64_t t = 0; t < tn; ++t) {
                    acc[t] = add16(acc[t], zr32<T, V>(o, a[t0 + t].q + 32 * i, a[t0 + t].d + i));
                }
            }
            for (int64_t t = 0; t < tn; ++t) {
                y[(t0 + t) * ys + r] = ztail32<T, V>(p, a[t0 + t], nb16, nb, acc[t]);
            }
        }
    }
}

#if defined(Q4_CPU_CC_AVX512VNNI)
K_VNNI_ENTRY float zdot32v_q8_0(const void * w, const act_row & a, int64_t n) { return zmv32<z_q8_0, true>(w, a, n); }
K_VNNI_ENTRY float zdot32v_iq4_nl(const void * w, const act_row & a, int64_t n) {
    return zmv32<z_iq4_nl, true>(w, a, n);
}
K_VNNI_ENTRY void zgemm32v_q8_0(const void * w, size_t rb, int64_t nr, const act_row * a, int64_t nt, int64_t n,
                                float * y, int64_t ys) {
    zgemm32<z_q8_0, true>(w, rb, nr, a, nt, n, y, ys);
}
K_VNNI_ENTRY void zgemm32v_iq4_nl(const void * w, size_t rb, int64_t nr, const act_row * a, int64_t nt, int64_t n,
                                  float * y, int64_t ys) {
    zgemm32<z_iq4_nl, true>(w, rb, nr, a, nt, n, y, ys);
}
#endif

// ---------------------------------------------------------------------------------------------------------------
// 256-value blocks against q8_256. A type: bytes, SGN, MINS, a header h, head(b, h, fd, fm, mn, mul) (mul: the 16
// multipliers of the 16-value groups; mn: the 8 mins, each twice, for vpmaddwd with the activation sums) and
// pair(b, h, c, u, neg): values 64 c .. 64 c + 63 as |w| (or w when unsigned) and the mask of the negative ones.

K_INL void scale_min_k4(const uint8_t * s, int j, int & sc, int & mn) {
    if (j < 4) {
        sc = s[j] & 63;
        mn = s[j + 4] & 63;
    } else {
        sc = (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4);
        mn = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}

struct h_none {
    int unused;
};

K_INL void head_k4(const uint8_t * b, float & fd, float & fm, __m256i & mn, int16_t * mul) {
    fd = k_fp16_at(b);
    fm = k_fp16_at(b + 2);
    int16_t m2[16];
    for (int j = 0; j < 8; ++j) {
        int sc, m;
        scale_min_k4(b + 4, j, sc, m);
        mul[2 * j] = mul[2 * j + 1] = (int16_t) sc;
        m2[2 * j] = m2[2 * j + 1] = (int16_t) m;
    }
    mn = ld256(m2);
}

// the 64 nibbles of bytes 32 c .. 32 c + 31 of a K-quant nibble area: low nibbles first
K_INL __m512i knib64(const uint8_t * qs, int c) {
    const __m256i q = ld256(qs + 32 * c);
    return _mm512_and_si512(join(q, _mm256_srli_epi16(q, 4)), _mm512_set1_epi8(0x0F));
}

struct z_q4_K {
    using ytype                  = y::t_q4_K;  // its 256-bit kernels (matvec when YMV)
    static constexpr bool    YMV = true;
    static constexpr int64_t bytes = 144;
    static constexpr bool    SGN = false, MINS = true;
    using hdr                    = h_none;
    static K_INL void head(const uint8_t * b, hdr &, float & fd, float & fm, __m256i & mn, int16_t * mul) {
        head_k4(b, fd, fm, mn, mul);
    }
    static K_INL void pair(const uint8_t * b, const hdr &, int c, __m512i & u, __mmask64 & neg) {
        u   = knib64(b + 16, c);
        neg = 0;
    }
};

struct z_q5_K {
    using ytype                  = y::t_q5_K;  // its 256-bit kernels (matvec when YMV)
    static constexpr bool    YMV = true;
    static constexpr int64_t bytes = 176;
    static constexpr bool    SGN = false, MINS = true;
    using hdr                    = h_none;
    static K_INL void head(const uint8_t * b, hdr &, float & fd, float & fm, __m256i & mn, int16_t * mul) {
        head_k4(b, fd, fm, mn, mul);
    }
    static K_INL void pair(const uint8_t * b, const hdr &, int c, __m512i & u, __mmask64 & neg) {
        const __m512i   qh  = _mm512_broadcast_i64x4(ld256(b + 16));
        const __m512i   sel = join(_mm256_set1_epi8((char) (1 << (2 * c))), _mm256_set1_epi8((char) (2 << (2 * c))));
        const __mmask64 hb  = _mm512_test_epi8_mask(qh, sel);
        const __m512i   lo  = knib64(b + 48, c);
        u                   = _mm512_mask_add_epi8(lo, hb, lo, _mm512_set1_epi8(0x10));
        neg                 = 0;
    }
};

struct z_q6_K {
    using ytype                  = y::t_q6_K;  // its 256-bit kernels (matvec when YMV)
    static constexpr bool    YMV = false;
    static constexpr int64_t bytes = 210;
    static constexpr bool    SGN = true, MINS = false;
    using hdr                    = h_none;
    static K_INL void head(const uint8_t * b, hdr &, float & fd, float & fm, __m256i & mn, int16_t * mul) {
        fd = k_fp16_at(b + 208);
        fm = 0.0f;
        mn = _mm256_setzero_si256();
        for (int g = 0; g < 16; ++g) {
            mul[g] = (int16_t) (int8_t) b[192 + g];
        }
    }
    // pair c = 2 h + e: chunks 4 h + 2 e and 4 h + 2 e + 1, i.e. the low (e = 0) or high nibbles of ql[64 h ..] for the
    // values 128 h + 64 e .. + 31 and of ql[64 h + 32 ..] for the next 32, with the qh bit pairs 4 e and 4 e + 2
    static K_INL void pair(const uint8_t * b, const hdr &, int c, __m512i & u, __mmask64 & neg) {
        const int     h   = c >> 1;
        const int     e   = c & 1;
        const __m512i ql  = join(ld256(b + 64 * h), ld256(b + 64 * h + 32));
        const __m512i lo  = _mm512_and_si512(e ? _mm512_srli_epi16(ql, 4) : ql, _mm512_set1_epi8(0x0F));
        const __m256i qh  = ld256(b + 128 + 32 * h);
        const __m512i qh2 = join(_mm256_srli_epi16(qh, 4 * e), _mm256_srli_epi16(qh, 4 * e + 2));
        const __m512i hi  = _mm512_slli_epi16(_mm512_and_si512(qh2, _mm512_set1_epi8(3)), 4);
        const __m512i w   = _mm512_sub_epi8(_mm512_or_si512(lo, hi), _mm512_set1_epi8(32));
        u                 = _mm512_abs_epi8(w);
        neg               = _mm512_movepi8_mask(w);
    }
};

struct z_iq2_xxs {
    using ytype                  = y::t_iq2_xxs;  // its 256-bit kernels (matvec when YMV)
    static constexpr bool    YMV = true;
    static constexpr int64_t bytes = 66;
    static constexpr bool    SGN = true, MINS = false;
    using hdr                    = h_none;
    static K_INL void head(const uint8_t * b, hdr &, float & fd, float & fm, __m256i & mn, int16_t * mul) {
        fd = k_fp16_at(b) * 0.125f;
        fm = 0.0f;
        mn = _mm256_setzero_si256();
        for (int ib = 0; ib < 8; ++ib) {
            mul[2 * ib] = mul[2 * ib + 1] = (int16_t) (2 * (int) (b[2 + 8 * ib + 7] >> 4) + 1);
        }
    }
    static K_INL void pair(const uint8_t * b, const hdr &, int c, __m512i & u, __mmask64 & neg) {
        const uint8_t * g0 = b + 2 + 16 * c;
        const uint8_t * g1 = g0 + 8;
        const uint32_t  a0 = k_le32(g0 + 4), a1 = k_le32(g1 + 4);
        u = _mm512_set_epi64((long long) iq2xxs_grid[g1[3]], (long long) iq2xxs_grid[g1[2]],
                             (long long) iq2xxs_grid[g1[1]], (long long) iq2xxs_grid[g1[0]],
                             (long long) iq2xxs_grid[g0[3]], (long long) iq2xxs_grid[g0[2]],
                             (long long) iq2xxs_grid[g0[1]], (long long) iq2xxs_grid[g0[0]]);
        neg = _mm512_movepi8_mask(_mm512_set_epi64(
            (long long) ksigns64[(a1 >> 21) & 127], (long long) ksigns64[(a1 >> 14) & 127],
            (long long) ksigns64[(a1 >> 7) & 127], (long long) ksigns64[a1 & 127], (long long) ksigns64[(a0 >> 21) & 127],
            (long long) ksigns64[(a0 >> 14) & 127], (long long) ksigns64[(a0 >> 7) & 127], (long long) ksigns64[a0 & 127]));
    }
};

struct z_iq2_xs {
    using ytype                  = y::t_iq2_xs;  // its 256-bit kernels (matvec when YMV)
    static constexpr bool    YMV = true;
    static constexpr int64_t bytes = 74;
    static constexpr bool    SGN = true, MINS = false;
    using hdr                    = h_none;
    static K_INL void head(const uint8_t * b, hdr &, float & fd, float & fm, __m256i & mn, int16_t * mul) {
        fd = k_fp16_at(b) * 0.125f;
        fm = 0.0f;
        mn = _mm256_setzero_si256();
        for (int ib = 0; ib < 8; ++ib) {
            mul[2 * ib]     = (int16_t) (2 * (b[66 + ib] & 0xF) + 1);
            mul[2 * ib + 1] = (int16_t) (2 * (b[66 + ib] >> 4) + 1);
        }
    }
    static K_INL void pair(const uint8_t * b, const hdr &, int c, __m512i & u, __mmask64 & neg) {
        int v[8];
        for (int l = 0; l < 8; ++l) {
            v[l] = k_le16(b + 2 + 16 * c + 2 * l);
        }
        u   = _mm512_set_epi64((long long) iq2xs_grid[v[7] & 511], (long long) iq2xs_grid[v[6] & 511],
                               (long long) iq2xs_grid[v[5] & 511], (long long) iq2xs_grid[v[4] & 511],
                               (long long) iq2xs_grid[v[3] & 511], (long long) iq2xs_grid[v[2] & 511],
                               (long long) iq2xs_grid[v[1] & 511], (long long) iq2xs_grid[v[0] & 511]);
        neg = _mm512_movepi8_mask(_mm512_set_epi64(
            (long long) ksigns64[v[7] >> 9], (long long) ksigns64[v[6] >> 9], (long long) ksigns64[v[5] >> 9],
            (long long) ksigns64[v[4] >> 9], (long long) ksigns64[v[3] >> 9], (long long) ksigns64[v[2] >> 9],
            (long long) ksigns64[v[1] >> 9], (long long) ksigns64[v[0] >> 9]));
    }
};

struct z_iq1_s {
    using ytype                  = y::t_iq1_s;  // its 256-bit kernels (matvec when YMV)
    static constexpr bool    YMV = true;
    static constexpr int64_t bytes = 50;
    static constexpr bool    SGN = true, MINS = false;
    using hdr                    = h_none;
    static K_INL void head(const uint8_t * b, hdr &, float & fd, float & fm, __m256i & mn, int16_t * mul) {
        fd = k_fp16_at(b) * 0.125f;
        fm = 0.0f;
        mn = _mm256_setzero_si256();
        for (int ib = 0; ib < 8; ++ib) {
            mul[2 * ib] = mul[2 * ib + 1] = (int16_t) (2 * ((k_le16(b + 34 + 2 * ib) >> 12) & 7) + 1);
        }
    }
    static K_INL void pair(const uint8_t * b, const hdr &, int c, __m512i & u, __mmask64 & neg) {
        const int       h0 = k_le16(b + 34 + 4 * c), h1 = k_le16(b + 36 + 4 * c);
        const uint8_t * q0 = b + 2 + 8 * c;
        const uint8_t * q1 = q0 + 4;
        const __m512i   g  = _mm512_set_epi64(
            (long long) iq1s_grid[q1[3] | ((h1 >> 1) & 0x700)], (long long) iq1s_grid[q1[2] | ((h1 << 2) & 0x700)],
            (long long) iq1s_grid[q1[1] | ((h1 << 5) & 0x700)], (long long) iq1s_grid[q1[0] | ((h1 << 8) & 0x700)],
            (long long) iq1s_grid[q0[3] | ((h0 >> 1) & 0x700)], (long long) iq1s_grid[q0[2] | ((h0 << 2) & 0x700)],
            (long long) iq1s_grid[q0[1] | ((h0 << 5) & 0x700)], (long long) iq1s_grid[q0[0] | ((h0 << 8) & 0x700)]);
        const __m512i delta = join(_mm256_set1_epi8((h0 & 0x8000) ? (char) -1 : (char) 1),
                                   _mm256_set1_epi8((h1 & 0x8000) ? (char) -1 : (char) 1));
        // 8 g + delta, g in {-1, 0, 1} (the bits shifted into the next byte are masked off)
        const __m512i w =
            _mm512_add_epi8(_mm512_and_si512(_mm512_slli_epi16(g, 3), _mm512_set1_epi8((char) 0xF8)), delta);
        u   = _mm512_abs_epi8(w);
        neg = _mm512_movepi8_mask(w);
    }
};

struct z256 {
    __m512i   u[4], m[4];
    __mmask64 neg[4];
    __m256i   mn;
    float     fd, fm;
};

// the multipliers of pair c for vpmaddwd: the 16-bit lanes 8 g' .. 8 g' + 7 take group 4 c + g'
K_INL __m512i zmul(__m512i mul, int c) {
    const __m512i base = _mm512_set_epi64(0x0003000300030003LL, 0x0003000300030003LL, 0x0002000200020002LL,
                                          0x0002000200020002LL, 0x0001000100010001LL, 0x0001000100010001LL, 0, 0);
    return _mm512_permutexvar_epi16(_mm512_add_epi16(base, _mm512_set1_epi16((short) (4 * c))), mul);
}

template <class T> K_INL void zdec256(const uint8_t * b, z256 & o) {
    typename T::hdr h;
    int16_t         mul[16];
    T::head(b, h, o.fd, o.fm, o.mn, mul);
    const __m512i mv = _mm512_castsi256_si512(ld256(mul));
    for (int c = 0; c < 4; ++c) {
        T::pair(b, h, c, o.u[c], o.neg[c]);
        o.m[c] = zmul(mv, c);
    }
}

template <class T> K_INL __m512i zchunk(__m512i u, __mmask64 neg, __m512i m, const int8_t * q) {
    __m512i qv = ld512(q);
    if constexpr (T::SGN) {
        qv = neg_q(qv, neg);
    }
    return _mm512_madd_epi16(_mm512_maddubs_epi16(u, qv), m);
}

template <class T> K_INL float zfin(int32_t isum, __m256i mn, float fd, float fm, const int16_t * s16, float dx) {
    float r = (fd * dx) * (float) isum;
    if constexpr (T::MINS) {
        const int32_t msum = hsum_i32(_mm256_madd_epi16(ld256(s16), mn));
        r                  = r - (fm * dx) * (float) msum;
    }
    return r;
}

template <class T> float zdot256(const void * w, const act_row & a, int64_t n) {
    const uint8_t * p      = static_cast<const uint8_t *>(w);
    const int64_t   nb     = n / 256;
    float           acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t * b = p + i * T::bytes;
        const int8_t *  q = a.q + 256 * i;
        typename T::hdr h;
        float           fd, fm;
        __m256i         mn;
        int16_t         mul[16];
        T::head(b, h, fd, fm, mn, mul);
        const __m512i mv = _mm512_castsi256_si512(ld256(mul));
        __m512i       s  = _mm512_setzero_si512();
        for (int c = 0; c < 4; ++c) {
            __m512i   u;
            __mmask64 neg;
            T::pair(b, h, c, u, neg);
            s = _mm512_add_epi32(s, zchunk<T>(u, neg, zmul(mv, c), q + 64 * c));
        }
        acc[i & 7] = acc[i & 7] + zfin<T>(hsum512(s), mn, fd, fm, a.s + 16 * i, a.d[i]);
    }
    return k_reduce8(acc);
}

template <class T> float zmv256(const void * w, const act_row & a, int64_t n) {
    if constexpr (T::YMV) {
        return y::dot256<typename T::ytype>(w, a, n);
    } else {
        return zdot256<T>(w, a, n);
    }
}

template <class T>
void zgemm256(const void * w, size_t rb, int64_t nr, const act_row * a, int64_t nt, int64_t n, float * y, int64_t ys) {
    if (nt == 1) {  // one token (a matvec): the fused decode of zdot256, nothing stored
        for (int64_t r = 0; r < nr; ++r) {
            y[r] = zmv256<T>(static_cast<const uint8_t *>(w) + (size_t) r * rb, a[0], n);
        }
        return;
    }
    const int64_t nb = n / 256;
    z256          o;
    float         acc[k_tile_tokens][8];
    for (int64_t r = 0; r < nr; ++r) {
        const uint8_t * p = static_cast<const uint8_t *>(w) + (size_t) r * rb;
        for (int64_t t0 = 0; t0 < nt; t0 += k_tile_tokens) {
            const int64_t tn = nt - t0 < k_tile_tokens ? nt - t0 : k_tile_tokens;
            std::memset(acc, 0, sizeof acc);
            for (int64_t i = 0; i < nb; ++i) {
                zdec256<T>(p + i * T::bytes, o);
                for (int64_t t = 0; t < tn; ++t) {
                    const act_row & at = a[t0 + t];
                    const int8_t *  q  = at.q + 256 * i;
                    __m512i         s  = _mm512_setzero_si512();
                    for (int c = 0; c < 4; ++c) {
                        s = _mm512_add_epi32(s, zchunk<T>(o.u[c], o.neg[c], o.m[c], q + 64 * c));
                    }
                    acc[t][i & 7] = acc[t][i & 7] + zfin<T>(hsum512(s), o.mn, o.fd, o.fm, at.s + 16 * i, at.d[i]);
                }
            }
            for (int64_t t = 0; t < tn; ++t) {
                y[(t0 + t) * ys + r] = k_reduce8(acc[t]);
            }
        }
    }
}

static void fitq_tile16_avx512(const uint8_t * q256, const float * x, int64_t xs, int64_t T, float * acc16) {
    for (int64_t t = 0; t < T; ++t) {
        const float * xt = x + t * xs;
        float *       at = acc16 + t * 16;
        const __m512  xv = _mm512_loadu_ps(xt);
        for (int r = 0; r < 16; ++r) {
            const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i *>(q256 + r * 16));
            const __m512  w = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(b));
            at[r] += _mm512_reduce_add_ps(_mm512_mul_ps(w, xv));
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// AVX-512 repacked FITQ IMMA slab kernel (128 stored rows x K inputs, K % 64 == 0, T <= 8 int8 rotated activations)
// Processes 16 tiles (4 bands x 4 col-blocks = 64 cols x 4 rows per step) simultaneously with zero cross-lane shuffles.

template <int CODE> struct z_fitq_code;
template <> struct z_fitq_code<-1> { static constexpr int kS = 0,  W = 64, L = 32, kSc = 0, f = 0, q2 = 0, sc = 0, dl = 0; };
template <> struct z_fitq_code<0>  { static constexpr int kS = 8,  W = 16, L = 32, kSc = 0, f = 0, q2 = 0, sc = 0, dl = 0; };
template <> struct z_fitq_code<1>  { static constexpr int kS = 10, W = 20, L = 32, kSc = 0, f = 0, q2 = 0, sc = 0, dl = 0; };
template <> struct z_fitq_code<2>  { static constexpr int kS = 12, W = 24, L = 32, kSc = 0, f = 0, q2 = 0, sc = 0, dl = 0; };
template <> struct z_fitq_code<3>  { static constexpr int kS = 14, W = 28, L = 24, kSc = 6, f = 2, q2 = 1, sc = 1, dl = 4; };
template <> struct z_fitq_code<4>  { static constexpr int kS = 16, W = 32, L = 32, kSc = 8, f = 2, q2 = 0, sc = 1, dl = 4; };
template <> struct z_fitq_code<5>  { static constexpr int kS = 20, W = 40, L = 32, kSc = 8, f = 3, q2 = 0, sc = 4, dl = 7; };
template <> struct z_fitq_code<6>  { static constexpr int kS = 24, W = 48, L = 32, kSc = 8, f = 4, q2 = 0, sc = 4, dl = 3; };

template <int NW, int STEP, int S>
static K_INL __m512i z_fitq_win_c(const __m512i * Wv) {
    constexpr int e  = (S + 1) * STEP;
    constexpr int B  = 32 * NW;
    constexpr int b  = ((e - 32) % B + B) % B;
    constexpr int i0 = b >> 5;
    constexpr int r  = b & 31;
    if constexpr (r == 0) {
        return Wv[i0];
    } else {
        constexpr int i1 = (i0 + 1 < NW) ? (i0 + 1) : 0;
        return _mm512_or_si512(_mm512_slli_epi32(Wv[i0], r), _mm512_srli_epi32(Wv[i1], 32 - r));
    }
}

template <int CODE, int S>
static K_INL __m512i z_fitq_sreg_c(const __m512i * Wv) {
    if constexpr (CODE < 0) {
        return Wv[S];
    } else {
        using C = z_fitq_code<CODE>;
        static constexpr uint32_t k0[4]  = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
        static constexpr uint32_t k1[4]  = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
        static constexpr uint32_t ksy[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
        if constexpr (C::kSc == 0) {
            const __m512i x  = z_fitq_win_c<C::W, C::kS, S>(Wv);
            const __m512i r1 = _mm512_mullo_epi32(x, _mm512_set1_epi32((int) ksy[S & 3]));
            const __m512i a  = _mm512_and_si512(r1, _mm512_set1_epi32((int) 0x87878787u));
            return _mm512_add_epi32(_mm512_add_epi32(_mm512_slli_epi32(a, 4), a), r1);
        } else {
            constexpr int W_C = 2 * C::kSc;
            __m512i       x   = z_fitq_win_c<W_C, C::kSc, S>(Wv);
            if constexpr (C::L < 32) {
                x = _mm512_and_si512(x, _mm512_set1_epi32((int) ((1u << C::L) - 1u)));
            }
            const __m512i m0f = _mm512_set1_epi32(0x0F0F0F0F);
            const __m512i A   = _mm512_mullo_epi32(x, _mm512_set1_epi32((int) k0[S & 3]));
            const __m512i hi4 = _mm512_and_si512(_mm512_srli_epi32(A, 4), m0f);
            __m512i       cv  = _mm512_sub_epi32(A, _mm512_sub_epi32(_mm512_slli_epi32(hi4, 4), hi4));
            if constexpr (!C::q2) {
                const __m512i B = _mm512_mullo_epi32(x, _mm512_set1_epi32((int) k1[S & 3]));
                cv              = _mm512_add_epi32(cv, _mm512_and_si512(B, m0f));
            }
            __m512i fv;
            if constexpr (C::f == 2) {
                const __m512i wf = Wv[W_C + (S >> 2)];
                constexpr int sh = 2 * (S & 3);
                const __m512i m3 = _mm512_set1_epi32(0x03030303);
                if constexpr (sh == 0) {
                    fv = _mm512_and_si512(wf, m3);
                } else {
                    fv = _mm512_and_si512(_mm512_srli_epi32(wf, sh), m3);
                }
            } else if constexpr (C::f == 4) {
                const __m512i wf = Wv[W_C + (S >> 1)];
                if constexpr ((S & 1) != 0) {
                    fv = _mm512_and_si512(_mm512_srli_epi32(wf, 4), m0f);
                } else {
                    fv = _mm512_and_si512(wf, m0f);
                }
            } else {
                constexpr int g  = S >> 3;
                constexpr int m  = S & 7;
                const __m512i m7 = _mm512_set1_epi32(0x07070707);
                if constexpr (m == 0) {
                    fv = _mm512_and_si512(Wv[W_C + 3 * g], m7);
                } else if constexpr (m == 1) {
                    fv = _mm512_and_si512(_mm512_srli_epi32(Wv[W_C + 3 * g], 3), m7);
                } else if constexpr (m == 2) {
                    fv = _mm512_and_si512(Wv[W_C + 3 * g + 1], m7);
                } else if constexpr (m == 3) {
                    fv = _mm512_and_si512(_mm512_srli_epi32(Wv[W_C + 3 * g + 1], 3), m7);
                } else if constexpr (m == 4) {
                    fv = _mm512_and_si512(Wv[W_C + 3 * g + 2], m7);
                } else if constexpr (m == 5) {
                    fv = _mm512_and_si512(_mm512_srli_epi32(Wv[W_C + 3 * g + 2], 3), m7);
                } else if constexpr (m == 6) {
                    fv = _mm512_or_si512(
                        _mm512_and_si512(_mm512_srli_epi32(Wv[W_C + 3 * g], 6), _mm512_set1_epi32(0x03030303)),
                        _mm512_and_si512(_mm512_srli_epi32(Wv[W_C + 3 * g + 1], 4), _mm512_set1_epi32(0x04040404)));
                } else {
                    fv = _mm512_or_si512(
                        _mm512_and_si512(_mm512_srli_epi32(Wv[W_C + 3 * g + 1], 7), _mm512_set1_epi32(0x01010101)),
                        _mm512_and_si512(_mm512_srli_epi32(Wv[W_C + 3 * g + 2], 5), _mm512_set1_epi32(0x06060606)));
                }
            }
            if constexpr (C::sc == 1 && C::dl == 4) {
                return _mm512_add_epi32(cv, _mm512_slli_epi32(fv, 2));
            } else if constexpr (C::sc == 4 && C::dl == 7) {
                return _mm512_add_epi32(_mm512_slli_epi32(cv, 2), _mm512_sub_epi32(_mm512_slli_epi32(fv, 3), fv));
            } else {
                return _mm512_add_epi32(_mm512_slli_epi32(cv, 2), _mm512_add_epi32(_mm512_slli_epi32(fv, 1), fv));
            }
        }
    }
}

// Reduce 4 per-row 16xi32 partial sums (d0..d3) into 1 ZMM whose each 128-bit lane holds [sum4(d0), sum4(d1), sum4(d2), sum4(d3)].
static K_INL __m512i z_fitq_pack4_i32(__m512i d0, __m512i d1, __m512i d2, __m512i d3) {
    const __m512i t0 = _mm512_add_epi32(_mm512_unpacklo_epi32(d0, d1), _mm512_unpackhi_epi32(d0, d1));
    const __m512i t1 = _mm512_add_epi32(_mm512_unpacklo_epi32(d2, d3), _mm512_unpackhi_epi32(d2, d3));
    return _mm512_add_epi32(_mm512_unpacklo_epi64(t0, t1), _mm512_unpackhi_epi64(t0, t1));
}

// Sum the 4 128-bit lanes of a packed ZMM into one __m128i holding [row0, row16, row32, row48].
static K_INL __m128i z_fitq_sum_lanes4(__m512i s4) {
    const __m256i v256 = _mm256_add_epi32(_mm512_castsi512_si256(s4), _mm512_extracti32x8_epi32(s4, 1));
    return _mm_add_epi32(_mm256_castsi256_si128(v256), _mm256_extracti128_si256(v256, 1));
}

template <int CODE, int R>
static K_INL void z_fitq_row_step_t1(const __m512i * Wv, const __m512i x, const __m512i ones16,
                                     __m512i (&acc16)[16]) {
    const __m512i q0     = z_fitq_sreg_c<CODE, 4 * R + 0>(Wv);
    const __m512i q1     = z_fitq_sreg_c<CODE, 4 * R + 1>(Wv);
    const __m512i q2     = z_fitq_sreg_c<CODE, 4 * R + 2>(Wv);
    const __m512i q3     = z_fitq_sreg_c<CODE, 4 * R + 3>(Wv);
    const __m512i u0     = _mm512_unpacklo_epi32(q0, q1);
    const __m512i u1     = _mm512_unpackhi_epi32(q0, q1);
    const __m512i u2     = _mm512_unpacklo_epi32(q2, q3);
    const __m512i u3     = _mm512_unpackhi_epi32(q2, q3);
    const __m512i row_g0 = _mm512_unpacklo_epi64(u0, u2);
    const __m512i row_g1 = _mm512_unpackhi_epi64(u0, u2);
    const __m512i row_g2 = _mm512_unpacklo_epi64(u1, u3);
    const __m512i row_g3 = _mm512_unpackhi_epi64(u1, u3);
    const __m512i d0     = _mm512_madd_epi16(_mm512_maddubs_epi16(row_g0, x), ones16);
    const __m512i d1     = _mm512_madd_epi16(_mm512_maddubs_epi16(row_g1, x), ones16);
    const __m512i d2     = _mm512_madd_epi16(_mm512_maddubs_epi16(row_g2, x), ones16);
    const __m512i d3     = _mm512_madd_epi16(_mm512_maddubs_epi16(row_g3, x), ones16);
    acc16[R]             = _mm512_add_epi32(acc16[R], z_fitq_pack4_i32(d0, d1, d2, d3));
    if constexpr (R + 1 < 16) {
        z_fitq_row_step_t1<CODE, R + 1>(Wv, x, ones16, acc16);
    }
}

template <int CODE, int TN, int G, int K_SUB>
static K_INL void z_fitq_row_sub_tn(const __m512i * Wv, const __m512i * xv, const __m512i ones16,
                                    __m512i (&grp_tmp)[TN]) {
    constexpr int R      = 4 * G + K_SUB;
    const __m512i q0     = z_fitq_sreg_c<CODE, 4 * R + 0>(Wv);
    const __m512i q1     = z_fitq_sreg_c<CODE, 4 * R + 1>(Wv);
    const __m512i q2     = z_fitq_sreg_c<CODE, 4 * R + 2>(Wv);
    const __m512i q3     = z_fitq_sreg_c<CODE, 4 * R + 3>(Wv);
    const __m512i u0     = _mm512_unpacklo_epi32(q0, q1);
    const __m512i u1     = _mm512_unpackhi_epi32(q0, q1);
    const __m512i u2     = _mm512_unpacklo_epi32(q2, q3);
    const __m512i u3     = _mm512_unpackhi_epi32(q2, q3);
    const __m512i row_g0 = _mm512_unpacklo_epi64(u0, u2);
    const __m512i row_g1 = _mm512_unpackhi_epi64(u0, u2);
    const __m512i row_g2 = _mm512_unpacklo_epi64(u1, u3);
    const __m512i row_g3 = _mm512_unpackhi_epi64(u1, u3);
    for (int ti = 0; ti < TN; ++ti) {
        const __m512i x  = xv[ti];
        const __m512i d0 = _mm512_madd_epi16(_mm512_maddubs_epi16(row_g0, x), ones16);
        const __m512i d1 = _mm512_madd_epi16(_mm512_maddubs_epi16(row_g1, x), ones16);
        const __m512i d2 = _mm512_madd_epi16(_mm512_maddubs_epi16(row_g2, x), ones16);
        const __m512i d3 = _mm512_madd_epi16(_mm512_maddubs_epi16(row_g3, x), ones16);
        const __m128i v  = z_fitq_sum_lanes4(z_fitq_pack4_i32(d0, d1, d2, d3));
        if constexpr (K_SUB == 0) {
            grp_tmp[ti] = _mm512_castsi128_si512(v);
        } else {
            grp_tmp[ti] = _mm512_inserti32x4(grp_tmp[ti], v, K_SUB);
        }
    }
    if constexpr (K_SUB + 1 < 4) {
        z_fitq_row_sub_tn<CODE, TN, G, K_SUB + 1>(Wv, xv, ones16, grp_tmp);
    }
}

template <int CODE, int TN, int G>
static K_INL void z_fitq_row_grp_tn(const __m512i * Wv, const __m512i * xv, const __m512i ones16,
                                    __m512i (&acc4)[TN][4]) {
    __m512i grp_tmp[TN];
    z_fitq_row_sub_tn<CODE, TN, G, 0>(Wv, xv, ones16, grp_tmp);
    for (int ti = 0; ti < TN; ++ti) {
        acc4[ti][G] = _mm512_add_epi32(acc4[ti][G], grp_tmp[ti]);
    }
    if constexpr (G + 1 < 4) {
        z_fitq_row_grp_tn<CODE, TN, G + 1>(Wv, xv, ones16, acc4);
    }
}

template <int CODE, int TN>
static void z_fitq_imma_slab_tn(const uint32_t * slab, int K, const int8_t * xq, int32_t * acc_out, int row_half) {
    constexpr int W      = z_fitq_code<CODE>::W;
    constexpr int WCH    = W / 4;
    const int     kt_tot = K / 64;
    const __m512i ones16 = _mm512_set1_epi16(1);
    const int     h0     = (row_half == 1) ? 1 : 0;
    const int     h1     = (row_half == 0) ? 1 : 2;

    for (int half = h0; half < h1; ++half) {
        const int l0 = half * 16;
        if constexpr (TN == 1) {
            __m512i acc16[16];
            for (int r = 0; r < 16; ++r) {
                acc16[r] = _mm512_setzero_si512();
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
                alignas(64) __m512i Wv[W];
                for (int c = 0; c < WCH; ++c) {
                    const uint32_t * p  = wt + (size_t) c * 128u + (size_t) l0 * 4u;
                    const __m512i    v0 = _mm512_loadu_si512(p + 0);
                    const __m512i    v1 = _mm512_loadu_si512(p + 16);
                    const __m512i    v2 = _mm512_loadu_si512(p + 32);
                    const __m512i    v3 = _mm512_loadu_si512(p + 48);
                    const __m512i    t0 = _mm512_unpacklo_epi32(v0, v1);
                    const __m512i    t1 = _mm512_unpackhi_epi32(v0, v1);
                    const __m512i    t2 = _mm512_unpacklo_epi32(v2, v3);
                    const __m512i    t3 = _mm512_unpackhi_epi32(v2, v3);
                    Wv[4 * c + 0]       = _mm512_unpacklo_epi64(t0, t2);
                    Wv[4 * c + 1]       = _mm512_unpackhi_epi64(t0, t2);
                    Wv[4 * c + 2]       = _mm512_unpacklo_epi64(t1, t3);
                    Wv[4 * c + 3]       = _mm512_unpackhi_epi64(t1, t3);
                }
                const __m512i x = _mm512_loadu_si512(xq + (size_t) kt * 64u);
                z_fitq_row_step_t1<CODE, 0>(Wv, x, ones16, acc16);
            }
            int32_t * dst = acc_out + (size_t) half * 64u;
            alignas(16) int32_t tmp4[4];
            for (int r = 0; r < 16; ++r) {
                _mm_store_si128(reinterpret_cast<__m128i *>(tmp4), z_fitq_sum_lanes4(acc16[r]));
                dst[0 + r]  = tmp4[0];
                dst[16 + r] = tmp4[1];
                dst[32 + r] = tmp4[2];
                dst[48 + r] = tmp4[3];
            }
        } else {
            __m512i acc4[TN][4];
            for (int ti = 0; ti < TN; ++ti) {
                for (int g = 0; g < 4; ++g) {
                    acc4[ti][g] = _mm512_setzero_si512();
                }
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
                alignas(64) __m512i Wv[W];
                for (int c = 0; c < WCH; ++c) {
                    const uint32_t * p  = wt + (size_t) c * 128u + (size_t) l0 * 4u;
                    const __m512i    v0 = _mm512_loadu_si512(p + 0);
                    const __m512i    v1 = _mm512_loadu_si512(p + 16);
                    const __m512i    v2 = _mm512_loadu_si512(p + 32);
                    const __m512i    v3 = _mm512_loadu_si512(p + 48);
                    const __m512i    t0 = _mm512_unpacklo_epi32(v0, v1);
                    const __m512i    t1 = _mm512_unpackhi_epi32(v0, v1);
                    const __m512i    t2 = _mm512_unpacklo_epi32(v2, v3);
                    const __m512i    t3 = _mm512_unpackhi_epi32(v2, v3);
                    Wv[4 * c + 0]       = _mm512_unpacklo_epi64(t0, t2);
                    Wv[4 * c + 1]       = _mm512_unpackhi_epi64(t0, t2);
                    Wv[4 * c + 2]       = _mm512_unpacklo_epi64(t1, t3);
                    Wv[4 * c + 3]       = _mm512_unpackhi_epi64(t1, t3);
                }
                __m512i xv[TN];
                for (int ti = 0; ti < TN; ++ti) {
                    xv[ti] = _mm512_loadu_si512(xq + (size_t) ti * (size_t) K + (size_t) kt * 64u);
                }
                z_fitq_row_grp_tn<CODE, TN, 0>(Wv, xv, ones16, acc4);
            }
            alignas(64) int32_t tmp16[16];
            for (int ti = 0; ti < TN; ++ti) {
                int32_t * dst = acc_out + (size_t) ti * 128u + (size_t) half * 64u;
                for (int g = 0; g < 4; ++g) {
                    _mm512_store_si512(tmp16, acc4[ti][g]);
                    for (int k = 0; k < 4; ++k) {
                        dst[0 + 4 * g + k]  = tmp16[4 * k + 0];
                        dst[16 + 4 * g + k] = tmp16[4 * k + 1];
                        dst[32 + 4 * g + k] = tmp16[4 * k + 2];
                        dst[48 + 4 * g + k] = tmp16[4 * k + 3];
                    }
                }
            }
        }
    }
}

template <int CODE, int R>
static K_INL void z_fitq_decode_kt(const __m512i * Wv, uint8_t (*Wdec)[32][4][64], int kk) {
    const __m512i q0     = z_fitq_sreg_c<CODE, 4 * R + 0>(Wv);
    const __m512i q1     = z_fitq_sreg_c<CODE, 4 * R + 1>(Wv);
    const __m512i q2     = z_fitq_sreg_c<CODE, 4 * R + 2>(Wv);
    const __m512i q3     = z_fitq_sreg_c<CODE, 4 * R + 3>(Wv);
    const __m512i u0     = _mm512_unpacklo_epi32(q0, q1);
    const __m512i u1     = _mm512_unpackhi_epi32(q0, q1);
    const __m512i u2     = _mm512_unpacklo_epi32(q2, q3);
    const __m512i u3     = _mm512_unpackhi_epi32(q2, q3);
    const __m512i row_g0 = _mm512_unpacklo_epi64(u0, u2);
    const __m512i row_g1 = _mm512_unpackhi_epi64(u0, u2);
    const __m512i row_g2 = _mm512_unpacklo_epi64(u1, u3);
    const __m512i row_g3 = _mm512_unpackhi_epi64(u1, u3);
    _mm512_store_si512(Wdec[R][kk][0], row_g0);
    _mm512_store_si512(Wdec[R][kk][1], row_g1);
    _mm512_store_si512(Wdec[R][kk][2], row_g2);
    _mm512_store_si512(Wdec[R][kk][3], row_g3);
    if constexpr (R + 1 < 16) {
        z_fitq_decode_kt<CODE, R + 1>(Wv, Wdec, kk);
    }
}

template <int TN>
static K_INL void z_fitq_gemm_4xN(const uint8_t (*wR)[4][64], int kb_n, const int8_t * x_base, int K,
                                  const __m512i ones16, int32_t * acc_base, int R, bool add_to_dst) {
    __m512i a0[TN], a1[TN], a2[TN], a3[TN];
    for (int ti = 0; ti < TN; ++ti) {
        a0[ti] = _mm512_setzero_si512();
        a1[ti] = _mm512_setzero_si512();
        a2[ti] = _mm512_setzero_si512();
        a3[ti] = _mm512_setzero_si512();
    }
    for (int kk = 0; kk < kb_n; ++kk) {
        const __m512i w0 = _mm512_load_si512(wR[kk][0]);
        const __m512i w1 = _mm512_load_si512(wR[kk][1]);
        const __m512i w2 = _mm512_load_si512(wR[kk][2]);
        const __m512i w3 = _mm512_load_si512(wR[kk][3]);
        for (int ti = 0; ti < TN; ++ti) {
            const __m512i x = _mm512_loadu_si512(x_base + (size_t) ti * (size_t) K + (size_t) kk * 64u);
            a0[ti]          = _mm512_add_epi32(a0[ti], _mm512_madd_epi16(_mm512_maddubs_epi16(w0, x), ones16));
            a1[ti]          = _mm512_add_epi32(a1[ti], _mm512_madd_epi16(_mm512_maddubs_epi16(w1, x), ones16));
            a2[ti]          = _mm512_add_epi32(a2[ti], _mm512_madd_epi16(_mm512_maddubs_epi16(w2, x), ones16));
            a3[ti]          = _mm512_add_epi32(a3[ti], _mm512_madd_epi16(_mm512_maddubs_epi16(w3, x), ones16));
        }
    }
    alignas(16) int32_t tmp4[4];
    for (int ti = 0; ti < TN; ++ti) {
        _mm_store_si128(reinterpret_cast<__m128i *>(tmp4),
                        z_fitq_sum_lanes4(z_fitq_pack4_i32(a0[ti], a1[ti], a2[ti], a3[ti])));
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

template <int CODE>
static void z_fitq_imma_slab_many(const uint32_t * slab, int K, const int8_t * xq, int T, int32_t * acc_out,
                                  int row_half) {
    constexpr int W      = z_fitq_code<CODE>::W;
    constexpr int WCH    = W / 4;
    constexpr int KB_MAX = 32;
    const int     kt_tot = K / 64;
    const __m512i ones16 = _mm512_set1_epi16(1);
    const int     h0     = (row_half == 1) ? 1 : 0;
    const int     h1     = (row_half == 0) ? 1 : 2;
    // Decoded uint8 weight panel for 64 rows x up to 2048 K-bytes (128 KiB, fits in private L2; each R is 8 KiB in L1d).
    alignas(64) uint8_t Wdec[16][KB_MAX][4][64];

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
                alignas(64) __m512i Wv[W];
                for (int c = 0; c < WCH; ++c) {
                    const uint32_t * p   = wt + (size_t) c * 128u + (size_t) l0 * 4u;
                    const __m512i    v0  = _mm512_loadu_si512(p + 0);
                    const __m512i    v1  = _mm512_loadu_si512(p + 16);
                    const __m512i    v2  = _mm512_loadu_si512(p + 32);
                    const __m512i    v3  = _mm512_loadu_si512(p + 48);
                    const __m512i    t0v = _mm512_unpacklo_epi32(v0, v1);
                    const __m512i    t1v = _mm512_unpackhi_epi32(v0, v1);
                    const __m512i    t2v = _mm512_unpacklo_epi32(v2, v3);
                    const __m512i    t3v = _mm512_unpackhi_epi32(v2, v3);
                    Wv[4 * c + 0]        = _mm512_unpacklo_epi64(t0v, t2v);
                    Wv[4 * c + 1]        = _mm512_unpackhi_epi64(t0v, t2v);
                    Wv[4 * c + 2]        = _mm512_unpacklo_epi64(t1v, t3v);
                    Wv[4 * c + 3]        = _mm512_unpackhi_epi64(t1v, t3v);
                }
                z_fitq_decode_kt<CODE, 0>(Wv, Wdec, kk);
            }
            const bool add_to_dst = (kb0 > 0);
            for (int R = 0; R < 16; ++R) {
                const uint8_t (*wR)[4][64] = Wdec[R];
                int t0                     = 0;
                for (; t0 + 4 <= T; t0 += 4) {
                    z_fitq_gemm_4xN<4>(wR, kb_n, xq + (size_t) t0 * (size_t) K + (size_t) kb0 * 64u, K, ones16,
                                       acc_out + (size_t) t0 * 128u + (size_t) half * 64u, R, add_to_dst);
                }
                const int rem = T - t0;
                if (rem == 3) {
                    z_fitq_gemm_4xN<3>(wR, kb_n, xq + (size_t) t0 * (size_t) K + (size_t) kb0 * 64u, K, ones16,
                                       acc_out + (size_t) t0 * 128u + (size_t) half * 64u, R, add_to_dst);
                } else if (rem == 2) {
                    z_fitq_gemm_4xN<2>(wR, kb_n, xq + (size_t) t0 * (size_t) K + (size_t) kb0 * 64u, K, ones16,
                                       acc_out + (size_t) t0 * 128u + (size_t) half * 64u, R, add_to_dst);
                } else if (rem == 1) {
                    z_fitq_gemm_4xN<1>(wR, kb_n, xq + (size_t) t0 * (size_t) K + (size_t) kb0 * 64u, K, ones16,
                                       acc_out + (size_t) t0 * 128u + (size_t) half * 64u, R, add_to_dst);
                }
            }
        }
    }
}

template <int CODE>
static void z_fitq_imma_slab_code(const uint32_t * slab, int K, const int8_t * xq, int T, int32_t * acc_out,
                                  int row_half) {
    if (T >= 3) {
        z_fitq_imma_slab_many<CODE>(slab, K, xq, T, acc_out, row_half);
        return;
    }
    if (T == 2) {
        z_fitq_imma_slab_tn<CODE, 2>(slab, K, xq, acc_out, row_half);
    } else if (T == 1) {
        z_fitq_imma_slab_tn<CODE, 1>(slab, K, xq, acc_out, row_half);
    }
}

static void fitq_imma_slab_avx512(const uint32_t * slab, int code, int K, const int8_t * xq, int T, int32_t * acc_out,
                                  int row_half) {
    switch (code) {
        case -1: z_fitq_imma_slab_code<-1>(slab, K, xq, T, acc_out, row_half); break;
        case 0:  z_fitq_imma_slab_code<0>(slab, K, xq, T, acc_out, row_half);  break;
        case 1:  z_fitq_imma_slab_code<1>(slab, K, xq, T, acc_out, row_half);  break;
        case 2:  z_fitq_imma_slab_code<2>(slab, K, xq, T, acc_out, row_half);  break;
        case 3:  z_fitq_imma_slab_code<3>(slab, K, xq, T, acc_out, row_half);  break;
        case 4:  z_fitq_imma_slab_code<4>(slab, K, xq, T, acc_out, row_half);  break;
        case 5:  z_fitq_imma_slab_code<5>(slab, K, xq, T, acc_out, row_half);  break;
        case 6:  z_fitq_imma_slab_code<6>(slab, K, xq, T, acc_out, row_half);  break;
        default: z_fitq_imma_slab_code<-1>(slab, K, xq, T, acc_out, row_half); break;
    }
}

static K_INL __m512 z_fitq_had16(__m512 v) {
    __m512 sw = _mm512_permute_ps(v, 0xB1);
    v         = _mm512_mask_sub_ps(_mm512_add_ps(sw, v), (__mmask16) 0xAAAAu, sw, v);
    sw        = _mm512_permute_ps(v, 0x4E);
    v         = _mm512_mask_sub_ps(_mm512_add_ps(sw, v), (__mmask16) 0xCCCCu, sw, v);
    sw        = _mm512_shuffle_f32x4(v, v, 0xB1);
    v         = _mm512_mask_sub_ps(_mm512_add_ps(sw, v), (__mmask16) 0xF0F0u, sw, v);
    sw        = _mm512_shuffle_f32x4(v, v, 0x4E);
    v         = _mm512_mask_sub_ps(_mm512_add_ps(sw, v), (__mmask16) 0xFF00u, sw, v);
    return v;
}

static K_INL void z_fitq_had128_regs(__m512 (&r)[8]) {
    for (int i = 0; i < 8; ++i) {
        r[i] = z_fitq_had16(r[i]);
    }
    for (int i = 0; i < 8; i += 2) {
        const __m512 a = r[i], b = r[i + 1];
        r[i]     = _mm512_add_ps(a, b);
        r[i + 1] = _mm512_sub_ps(a, b);
    }
    for (int i = 0; i < 8; i += 4) {
        for (int j = 0; j < 2; ++j) {
            const __m512 a = r[i + j], b = r[i + j + 2];
            r[i + j]     = _mm512_add_ps(a, b);
            r[i + j + 2] = _mm512_sub_ps(a, b);
        }
    }
    for (int j = 0; j < 4; ++j) {
        const __m512 a = r[j], b = r[j + 4];
        r[j]     = _mm512_add_ps(a, b);
        r[j + 4] = _mm512_sub_ps(a, b);
    }
}

static K_INL void z_fitq_had_buf(float * x, int64_t n, int64_t b) {
    if (b <= 1) {
        return;
    }
    const float  sc  = 1.0f / _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss((float) b)));
    const __m512 vsc = _mm512_set1_ps(sc);
    if ((b & (b - 1)) == 0 && (n % b) == 0 && b >= 128) {
        for (int64_t k = 0; k < n; k += b) {
            float * v = x + k;
            for (int64_t c = 0; c < b; c += 128) {
                __m512 r[8];
                for (int i = 0; i < 8; ++i) {
                    r[i] = _mm512_loadu_ps(v + c + i * 16);
                }
                z_fitq_had128_regs(r);
                if (b == 128) {
                    for (int i = 0; i < 8; ++i) {
                        _mm512_storeu_ps(v + c + i * 16, _mm512_mul_ps(r[i], vsc));
                    }
                } else {
                    for (int i = 0; i < 8; ++i) {
                        _mm512_storeu_ps(v + c + i * 16, r[i]);
                    }
                }
            }
            for (int64_t h = 128; h < b; h <<= 1) {
                const bool last = (h * 2 == b);
                for (int64_t i = 0; i < b; i += 2 * h) {
                    for (int64_t j = 0; j < h; j += 16) {
                        const __m512 a = _mm512_loadu_ps(v + i + j);
                        const __m512 c = _mm512_loadu_ps(v + i + j + h);
                        __m512       s = _mm512_add_ps(a, c);
                        __m512       d = _mm512_sub_ps(a, c);
                        if (last) {
                            s = _mm512_mul_ps(s, vsc);
                            d = _mm512_mul_ps(d, vsc);
                        }
                        _mm512_storeu_ps(v + i + j, s);
                        _mm512_storeu_ps(v + i + j + h, d);
                    }
                }
            }
        }
        return;
    }
    if ((b & (b - 1)) == 0 && (n % b) == 0 && b >= 16) {
        for (int64_t k = 0; k < n; k += b) {
            float * v = x + k;
            for (int64_t c = 0; c < b; c += 16) {
                __m512 r = z_fitq_had16(_mm512_loadu_ps(v + c));
                if (b == 16) {
                    r = _mm512_mul_ps(r, vsc);
                }
                _mm512_storeu_ps(v + c, r);
            }
            for (int64_t h = 16; h < b; h <<= 1) {
                const bool last = (h * 2 == b);
                for (int64_t i = 0; i < b; i += 2 * h) {
                    for (int64_t j = 0; j < h; j += 16) {
                        const __m512 a = _mm512_loadu_ps(v + i + j);
                        const __m512 c = _mm512_loadu_ps(v + i + j + h);
                        __m512       s = _mm512_add_ps(a, c);
                        __m512       d = _mm512_sub_ps(a, c);
                        if (last) {
                            s = _mm512_mul_ps(s, vsc);
                            d = _mm512_mul_ps(d, vsc);
                        }
                        _mm512_storeu_ps(v + i + j, s);
                        _mm512_storeu_ps(v + i + j + h, d);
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

static K_INL void z_fitq_quantize_buf(const float * tmp, int64_t K, int8_t * q127, int32_t * sum127, int8_t * q63,
                                      int32_t * sum63, float * amax_out) {
    const __m512 sign_mask = _mm512_set1_ps(-0.0f);
    __m512       vmax      = _mm512_setzero_ps();
    int64_t      i         = 0;
    for (; i + 16 <= K; i += 16) {
        const __m512 v = _mm512_andnot_ps(sign_mask, _mm512_loadu_ps(tmp + i));
        vmax           = _mm512_max_ps(vmax, v);
    }
    float amax = _mm512_reduce_max_ps(vmax);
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
    if (q127 != nullptr) {
        const __m512  vsc  = _mm512_set1_ps(127.0f / amax);
        const __m512i vlo  = _mm512_set1_epi32(-127);
        const __m512i vhi  = _mm512_set1_epi32(127);
        __m512i       vsum = _mm512_setzero_si512();
        int64_t       k    = 0;
        for (; k + 16 <= K; k += 16) {
            __m512i q = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(tmp + k), vsc));
            q         = _mm512_min_epi32(_mm512_max_epi32(q, vlo), vhi);
            vsum      = _mm512_add_epi32(vsum, q);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(q127 + k), _mm512_cvtsepi32_epi8(q));
        }
        int32_t sm = _mm512_reduce_add_epi32(vsum);
        for (; k < K; ++k) {
            const float v = tmp[k] * (127.0f / amax);
            int32_t     q = (int32_t) (v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
            q             = q > 127 ? 127 : (q < -127 ? -127 : q);
            q127[k]       = (int8_t) q;
            sm += q;
        }
        *sum127 = sm;
    }
    if (q63 != nullptr) {
        const __m512  vsc  = _mm512_set1_ps(63.0f / amax);
        const __m512i vlo  = _mm512_set1_epi32(-63);
        const __m512i vhi  = _mm512_set1_epi32(63);
        __m512i       vsum = _mm512_setzero_si512();
        int64_t       k    = 0;
        for (; k + 16 <= K; k += 16) {
            __m512i q = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(tmp + k), vsc));
            q         = _mm512_min_epi32(_mm512_max_epi32(q, vlo), vhi);
            vsum      = _mm512_add_epi32(vsum, q);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(q63 + k), _mm512_cvtsepi32_epi8(q));
        }
        int32_t sm = _mm512_reduce_add_epi32(vsum);
        for (; k < K; ++k) {
            const float v = tmp[k] * (63.0f / amax);
            int32_t     q = (int32_t) (v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
            q             = q > 63 ? 63 : (q < -63 ? -63 : q);
            q63[k]        = (int8_t) q;
            sm += q;
        }
        *sum63 = sm;
    }
}

static K_INL __m512 z_fitq_expf_ps(__m512 x) {
    const __m512 lo = _mm512_set1_ps(-87.3f);
    const __m512 hi = _mm512_set1_ps(87.3f);
    x               = _mm512_min_ps(_mm512_max_ps(x, lo), hi);
    const __m512 k  = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)),
                                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512       r  = _mm512_sub_ps(x, _mm512_mul_ps(k, _mm512_set1_ps(0.693145751953125f)));
    r               = _mm512_sub_ps(r, _mm512_mul_ps(k, _mm512_set1_ps(1.428606765330187045e-6f)));
    __m512       p  = _mm512_set1_ps(1.3888889e-3f);
    p               = _mm512_add_ps(_mm512_mul_ps(p, r), _mm512_set1_ps(8.3333338e-3f));
    p               = _mm512_add_ps(_mm512_mul_ps(p, r), _mm512_set1_ps(4.1666668e-2f));
    p               = _mm512_add_ps(_mm512_mul_ps(p, r), _mm512_set1_ps(1.6666667e-1f));
    p               = _mm512_add_ps(_mm512_mul_ps(p, r), _mm512_set1_ps(0.5f));
    p               = _mm512_add_ps(_mm512_mul_ps(p, r), _mm512_set1_ps(1.0f));
    p               = _mm512_add_ps(_mm512_mul_ps(p, r), _mm512_set1_ps(1.0f));
    const __m512i ki    = _mm512_add_epi32(_mm512_cvtps_epi32(k), _mm512_set1_epi32(127));
    const __m512  pow2k = _mm512_castsi512_ps(_mm512_slli_epi32(ki, 23));
    return _mm512_mul_ps(p, pow2k);
}

static void fitq_rot_quant_avx512(const float * src, const uint32_t * in_signs, const int32_t * in_perm, int64_t K,
                                  int64_t rot_in, float * tmp, int8_t * q127, int32_t * sum127, int8_t * q63,
                                  int32_t * sum63, float * amax_out) {
    const __m512 sign_mask = _mm512_set1_ps(-0.0f);
    if (in_perm == nullptr && (K & 15) == 0) {
        if (in_signs != nullptr) {
            for (int64_t i = 0; i < K; i += 16) {
                const uint32_t  w  = in_signs[i >> 5];
                const __mmask16 mk = (__mmask16) ((i & 16) ? (w >> 16) : (w & 0xFFFFu));
                const __m512    v  = _mm512_loadu_ps(src + i);
                _mm512_storeu_ps(tmp + i, _mm512_mask_xor_ps(v, mk, v, sign_mask));
            }
        } else {
            for (int64_t i = 0; i < K; i += 16) {
                _mm512_storeu_ps(tmp + i, _mm512_loadu_ps(src + i));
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
        z_fitq_had_buf(tmp, K, rot_in);
    }
    z_fitq_quantize_buf(tmp, K, q127, sum127, q63, sum63, amax_out);
}

static void fitq_swiglu_rot_quant_avx512(const float * gate, const float * up, const uint32_t * in_signs,
                                         const int32_t * in_perm, int64_t K, int64_t rot_in, float * tmp, int8_t * q127,
                                         int32_t * sum127, int8_t * q63, int32_t * sum63, float * amax_out) {
    const __m512 sign_mask = _mm512_set1_ps(-0.0f);
    const __m512 one       = _mm512_set1_ps(1.0f);
    if (in_perm == nullptr && (K & 15) == 0) {
        for (int64_t i = 0; i < K; i += 16) {
            const __m512 g = _mm512_loadu_ps(gate + i);
            const __m512 u = _mm512_loadu_ps(up + i);
            const __m512 e = z_fitq_expf_ps(_mm512_xor_ps(g, sign_mask));
            __m512       v = _mm512_div_ps(_mm512_mul_ps(g, u), _mm512_add_ps(one, e));
            if (in_signs != nullptr) {
                const uint32_t  w  = in_signs[i >> 5];
                const __mmask16 mk = (__mmask16) ((i & 16) ? (w >> 16) : (w & 0xFFFFu));
                v                  = _mm512_mask_xor_ps(v, mk, v, sign_mask);
            }
            _mm512_storeu_ps(tmp + i, v);
        }
    } else {
        for (int64_t i = 0; i < K; ++i) {
            const int64_t idx = in_perm == nullptr ? i : in_perm[i];
            const float   g   = gate[idx];
            const float   e   = _mm_cvtss_f32(_mm512_castps512_ps128(z_fitq_expf_ps(_mm512_set1_ps(-g))));
            float         v   = (g * up[idx]) / (1.0f + e);
            if (in_signs != nullptr && (((in_signs[i >> 5] >> (i & 31)) & 1u) != 0)) {
                v = -v;
            }
            tmp[i] = v;
        }
    }
    if (rot_in > 1) {
        z_fitq_had_buf(tmp, K, rot_in);
    }
    z_fitq_quantize_buf(tmp, K, q127, sum127, q63, sum63, amax_out);
}

static void fitq_imma_finish_avx512(const int32_t * acc, const uint16_t * s_row, const uint32_t * out_signs,
                                    int64_t sr0, int64_t rot_out, float centre, float u_inv, int32_t T_s,
                                    const float * xamax, const int32_t * xsum, float * dst, int64_t dst_stride) {
    const __m512 vu   = _mm512_set1_ps(u_inv);
    const __m512 sgn  = _mm512_set1_ps(-0.0f);
    __m512       rsc[8];
    for (int i = 0; i < 8; ++i) {
        rsc[i] = _mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(s_row + i * 16))), vu);
    }
    const __m512 vsc128 = _mm512_set1_ps(1.0f / _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(128.0f))));
    for (int32_t t = 0; t < T_s; ++t) {
        const int32_t * at  = acc + (size_t) t * 128u;
        const __m512    vcx = _mm512_set1_ps(centre * (float) xsum[t]);
        const __m512    vax = _mm512_set1_ps(xamax[t]);
        __m512          z[8];
        for (int i = 0; i < 8; ++i) {
            const __m512 f = _mm512_cvtepi32_ps(_mm512_loadu_si512(at + i * 16));
            z[i]           = _mm512_mul_ps(_mm512_sub_ps(f, vcx), _mm512_mul_ps(vax, rsc[i]));
        }
        float * out_r = dst + (size_t) t * (size_t) dst_stride;
        if (rot_out == 128) {
            z_fitq_had128_regs(z);
            for (int i = 0; i < 8; ++i) {
                z[i] = _mm512_mul_ps(z[i], vsc128);
            }
        } else if (rot_out > 1) {
            alignas(64) float zb[128];
            for (int i = 0; i < 8; ++i) {
                _mm512_store_ps(zb + i * 16, z[i]);
            }
            z_fitq_had_buf(zb, 128, rot_out);
            for (int i = 0; i < 8; ++i) {
                z[i] = _mm512_load_ps(zb + i * 16);
            }
        }
        if (out_signs != nullptr && (sr0 & 31) == 0) {
            const uint32_t * sw = out_signs + (sr0 >> 5);
            for (int i = 0; i < 8; ++i) {
                const uint32_t  w  = sw[i >> 1];
                const __mmask16 mk = (__mmask16) ((i & 1) ? (w >> 16) : (w & 0xFFFFu));
                _mm512_storeu_ps(out_r + i * 16, _mm512_mask_xor_ps(z[i], mk, z[i], sgn));
            }
        } else if (out_signs != nullptr) {
            alignas(64) float zb[128];
            for (int i = 0; i < 8; ++i) {
                _mm512_store_ps(zb + i * 16, z[i]);
            }
            for (int r = 0; r < 128; ++r) {
                const int64_t idx = sr0 + r;
                out_r[r] = (((out_signs[idx >> 5] >> (idx & 31)) & 1u) != 0) ? -zb[r] : zb[r];
            }
        } else {
            for (int i = 0; i < 8; ++i) {
                _mm512_storeu_ps(out_r + i * 16, z[i]);
            }
        }
    }
}

}  // namespace

#endif  // Q4_CPU_AVX512_KERNELS

void register_avx512(kernel_table & t, const cpu_features & f, char * extras, size_t extras_size) {
    (void) t;
    (void) f;
    if (extras != nullptr && extras_size > 0) {
        extras[0] = 0;
    }
#if defined(Q4_CPU_AVX512_KERNELS)
    t.type[wt::Q8_0]        = {zmv32<z_q8_0, false>, zgemm32<z_q8_0, false>};
    t.type[wt::IQ4_NL]      = {zmv32<z_iq4_nl, false>, zgemm32<z_iq4_nl, false>};
    t.type[wt::Q4_K]        = {zmv256<z_q4_K>, zgemm256<z_q4_K>};
    t.type[wt::Q5_K]        = {zmv256<z_q5_K>, zgemm256<z_q5_K>};
    t.type[wt::Q6_K]        = {zmv256<z_q6_K>, zgemm256<z_q6_K>};
    t.type[wt::IQ2_XXS]     = {zmv256<z_iq2_xxs>, zgemm256<z_iq2_xxs>};
    t.type[wt::IQ2_XS]      = {zmv256<z_iq2_xs>, zgemm256<z_iq2_xs>};
    t.type[wt::IQ1_S]       = {zmv256<z_iq1_s>, zgemm256<z_iq1_s>};
    t.fitq_tile16           = fitq_tile16_avx512;
    t.fitq_imma_slab        = fitq_imma_slab_avx512;
    t.fitq_rot_quant        = fitq_rot_quant_avx512;
    t.fitq_swiglu_rot_quant = fitq_swiglu_rot_quant_avx512;
    t.fitq_imma_finish      = fitq_imma_finish_avx512;
#if defined(Q4_CPU_CC_AVX512VNNI)
    if (f.avx512vnni) {
        t.type[wt::Q8_0]   = {zdot32v_q8_0, zgemm32v_q8_0};
        t.type[wt::IQ4_NL] = {zdot32v_iq4_nl, zgemm32v_iq4_nl};
        if (extras != nullptr && extras_size > 4) {
            std::memcpy(extras, "vnni", 5);
        }
    }
#endif
#endif
}

}  // namespace cpu
}  // namespace q4
