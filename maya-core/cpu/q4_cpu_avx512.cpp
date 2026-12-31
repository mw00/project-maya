// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// The AVX-512 kernels of the CPU lane (q4_cpu.h; the arithmetic and the rules of this file: q4_cpu_kernels.h; the
// design: docs/maya-core/CPU_LANE.md). Built on x86-64 only, with -mavx2 -mfma -mf16c -mavx512f -mavx512bw -mavx512vl
// -mavx512dq (GCC, clang) or /arch:AVX512 (MSVC); the dispatcher calls register_avx512 only on a CPU that runs the
// avx2 lane and reports AVX-512 F, BW, VL and DQ, with an OS that saves the opmask and ZMM state. The avx512 lane
// starts from the avx2 kernels: a type this file does not register keeps its AVX2 kernel.
//
// What is here (each bit-identical to the generic lane; tests/maya-core/test_cpu_lane.cpp checks every one):
//   Q8_0, IQ4_NL     q8_32 activations, two blocks per 512-bit register: |w| and the sign mask of w, the activations
//                    negated under the mask, vpmaddubsw + vpmaddwd (or, with AVX512-VNNI, vpdpbusd: the same exact
//                    int32 sums), the sums of 16 blocks gathered into one register, the FP32 operations of the contract
//                    on 16 lanes, then added to the 8 partial sums in block order (blocks j, then j + 8).
//   Q3_K, Q4_K, Q5_K, Q6_K, IQ3_S, IQ2_XXS, IQ2_XS, IQ1_S
//                    q8_256 activations, 64 values per register: unsigned weights (or |w| + sign mask for IQ*),
//                    vpmaddubsw, and vpmaddwd + vpaddd (or, with AVX512-VNNI, fused vpdpwssd) with the multipliers of
//                    the four 16-value groups (vpermw from the block's 16 multipliers); Q3_K and Q6_K fold their
//                    constant weight bias (-4 / -32) via the precomputed 16-value activation sums; exact int32 sums,
//                    then the scalar FP32 operations of the contract.
// A gemm of one token (every matvec) takes the type's matvec kernel: the 512-bit dot for IQ4_NL and Q6_K, the shared
// 256-bit dot of q4_cpu_x86_avx2.inc (compiled here) for the others, where it measured faster on Skylake-SP and Zen 5;
// the 512-bit tiles serve two tokens and more (prefill). All are bit-identical, so the pairs stay consistent.
// The other types (F32, F16, BF16, Q5_1, IQ4_XS, IQ3_XXS, IQ3_S, IQ2_S, IQ1_M) keep their AVX2 kernels: the F types
// cannot use 16 lanes for one row without changing the reference's 8 partial sums, and the rest gained nothing
// measurable over AVX2 (their time goes to the table lookups). AVX512-BF16 (vdpbf16ps) is not used: it rounds the
// activations to BF16 and sums differently, which the bit-exact contract excludes.
// Rules (q4_cpu_kernels.h): static functions only, no standard-library containers or algorithms, no global object with
// a constructor; the IQ tables come from iq_tables.h; unaligned loads only; the code written from
// the block formats of q4_cpu_kernels.h and q4_quant.cpp. VNNI code only inside functions with
// __attribute__((target("avx512vnni"))) (never a whole-file flag), compiled only when Q4_CPU_CC_AVX512VNNI is defined
// and registered only when the CPU reports it.

#include "q4_cpu_kernels.h"

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX512F__) && defined(__AVX512BW__) && \
    defined(__AVX512VL__) && defined(__AVX512DQ__)
#define Q4_CPU_AVX512_KERNELS 1  // this file is compiled with its instruction-set flags
#include <immintrin.h>
#include "../src/quant/iq_tables.h"
#endif

// no fused multiply-add (see q4_cpu_kernels.h); GCC gets -ffp-contract=off from cmake/maya-core.cmake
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
#define K_NOINL       __declspec(noinline)
#define K_VNNI        /* MSVC: the intrinsics need no attribute */
#define K_VNNI_ENTRY  __declspec(noinline)
#else
#define K_INL         inline __attribute__((always_inline))
#define K_NOINL       __attribute__((noinline))
#define K_VNNI        __attribute__((target("avx512vnni")))
#define K_VNNI_ENTRY  __attribute__((target("avx512vnni"), flatten, noinline))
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
K_VNNI static __m512i vnni_dpwssd(__m512i s, __m512i a, __m512i b) { return _mm512_dpwssd_epi32(s, a, b); }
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

struct z_q4_0 {
    using ytype                    = y::t_q4_0;  // its 256-bit kernels (matvec when YMV)
    static constexpr bool    YMV   = false;
    static constexpr int64_t bytes = 18;
    static K_INL void        dec2(const uint8_t * b0, const uint8_t * b1, __m512i & u, __mmask64 & neg) {
        // [x0, x0, x1, x1]: low nibbles in 128-bit lanes 0 and 2, high nibbles in 1 and 3
        const __m512i x   = join(_mm256_broadcastsi128_si256(ld128(b0 + 2)), _mm256_broadcastsi128_si256(ld128(b1 + 2)));
        const __m512i nib = _mm512_and_si512(_mm512_mask_blend_epi64(0xCC, x, _mm512_srli_epi16(x, 4)),
                                             _mm512_set1_epi8(0x0F));
        const __m512i w   = _mm512_sub_epi8(nib, _mm512_set1_epi8(8));
        u                 = _mm512_abs_epi8(w);
        neg               = _mm512_movepi8_mask(w);
    }
};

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
        const __m512i w   = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(ld128(mq::grids.curveLevels)), nib);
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
K_VNNI_ENTRY float zdot32v_q4_0(const void * w, const act_row & a, int64_t n) { return zmv32<z_q4_0, true>(w, a, n); }
K_VNNI_ENTRY float zdot32v_q8_0(const void * w, const act_row & a, int64_t n) { return zmv32<z_q8_0, true>(w, a, n); }
K_VNNI_ENTRY float zdot32v_iq4_nl(const void * w, const act_row & a, int64_t n) {
    return zmv32<z_iq4_nl, true>(w, a, n);
}
K_VNNI_ENTRY void zgemm32v_q4_0(const void * w, size_t rb, int64_t nr, const act_row * a, int64_t nt, int64_t n,
                                float * y, int64_t ys) {
    zgemm32<z_q4_0, true>(w, rb, nr, a, nt, n, y, ys);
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

// Namespace-scope constexpr multiplier-spread tables (zero function-local static guard overhead).
alignas(64) constexpr int16_t kZmulIdx[4][32] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3},
    {4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7},
    {8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11},
    {12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13,
     14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15},
};

struct h_none {
    int unused;
};

K_INL void head_k4(const uint8_t * b, float & fd, float & fm, __m256i & mn, __m256i & mul) {
    fd = k_fp16_at(b);
    fm = k_fp16_at(b + 2);
    const uint32_t d0    = k_le32(b + 4);
    const uint32_t d1    = k_le32(b + 8);
    const uint32_t d2    = k_le32(b + 12);
    const uint32_t sc_lo = d0 & 0x3F3F3F3Fu;
    const uint32_t mn_lo = d1 & 0x3F3F3F3Fu;
    const uint32_t sc_hi = (d2 & 0x0F0F0F0Fu) | ((d0 >> 2) & 0x30303030u);
    const uint32_t mn_hi = ((d2 >> 4) & 0x0F0F0F0Fu) | ((d1 >> 2) & 0x30303030u);
    const __m128i  sc_b  = _mm_set_epi32(0, 0, (int) sc_hi, (int) sc_lo);
    const __m128i  mn_b  = _mm_set_epi32(0, 0, (int) mn_hi, (int) mn_lo);
    mul                  = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(sc_b, sc_b));
    mn                   = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(mn_b, mn_b));
}

// the 64 nibbles of bytes 32 c .. 32 c + 31 of a K-quant nibble area: low nibbles first
K_INL __m512i knib64(const uint8_t * qs, int c) {
    const __m256i q = ld256(qs + 32 * c);
    return _mm512_and_si512(join(q, _mm256_srli_epi16(q, 4)), _mm512_set1_epi8(0x0F));
}

// Register-resident unsigned-bias AVX-512BW Q3_K kernel: w = (q2 + 4*hbit) - 4 => sum(sc * u * q) - 4*sum(sc * s).
struct z_q3_K {
    using ytype                    = y::t_q3_K;
    static constexpr bool    YMV   = false;
    static constexpr int64_t bytes = 110;
    static constexpr bool    SGN   = false, MINS = false;
    static constexpr int32_t BIAS  = 4;
    using hdr                      = h_none;
    static K_INL void head(const uint8_t * b, hdr &, float & fd, float & fm, __m256i & mn, __m256i & mul) {
        fd                = k_fp16_at(b + 108);
        fm                = 0.0f;
        const uint32_t s0 = k_le32(b + 96);
        const uint32_t s1 = k_le32(b + 100);
        const uint32_t s2 = k_le32(b + 104);
        const uint32_t w0 = (s0 & 0x0F0F0F0Fu) | ((s2 & 0x03030303u) << 4);
        const uint32_t w1 = (s1 & 0x0F0F0F0Fu) | (((s2 >> 2) & 0x03030303u) << 4);
        const uint32_t w2 = ((s0 >> 4) & 0x0F0F0F0Fu) | (((s2 >> 4) & 0x03030303u) << 4);
        const uint32_t w3 = ((s1 >> 4) & 0x0F0F0F0Fu) | (((s2 >> 6) & 0x03030303u) << 4);
        const __m128i  sc = _mm_setr_epi32((int) w0, (int) w1, (int) w2, (int) w3);
        mul               = _mm256_sub_epi16(_mm256_cvtepu8_epi16(sc), _mm256_set1_epi16(32));
        mn                = mul;
    }
    static K_INL void pair(const uint8_t * b, const hdr &, int c, __m512i & u, __mmask64 & neg) {
        const int       h   = c >> 1;
        const int       e   = c & 1;
        const __m256i   qs  = ld256(b + 32 + 32 * h);
        const __m512i   q2  = _mm512_and_si512(join(_mm256_srli_epi16(qs, 4 * e), _mm256_srli_epi16(qs, 4 * e + 2)),
                                               _mm512_set1_epi8(3));
        const __m512i   hm  = _mm512_broadcast_i64x4(ld256(b));
        const __m512i   sel = join(_mm256_set1_epi8((char) (1 << (2 * c))), _mm256_set1_epi8((char) (2 << (2 * c))));
        const __mmask64 hb  = _mm512_test_epi8_mask(hm, sel);
        u                   = _mm512_mask_add_epi8(q2, hb, q2, _mm512_set1_epi8(4));
        neg                 = 0;
    }
};

struct z_q4_K {
    using ytype                  = y::t_q4_K;  // its 256-bit kernels (matvec when YMV)
    static constexpr bool    YMV = false;
    static constexpr int64_t bytes = 144;
    static constexpr bool    SGN = false, MINS = true;
    static constexpr int32_t BIAS = 0;
    using hdr                    = h_none;
    static K_INL void head(const uint8_t * b, hdr &, float & fd, float & fm, __m256i & mn, __m256i & mul) {
        head_k4(b, fd, fm, mn, mul);
    }
    static K_INL void pair(const uint8_t * b, const hdr &, int c, __m512i & u, __mmask64 & neg) {
        u   = knib64(b + 16, c);
        neg = 0;
    }
};

struct z_q5_K {
    using ytype                  = y::t_q5_K;  // its 256-bit kernels (matvec when YMV)
    static constexpr bool    YMV = false;
    static constexpr int64_t bytes = 176;
    static constexpr bool    SGN = false, MINS = true;
    static constexpr int32_t BIAS = 0;
    using hdr                    = h_none;
    static K_INL void head(const uint8_t * b, hdr &, float & fd, float & fm, __m256i & mn, __m256i & mul) {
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

// Unsigned-bias Q6_K: w = (lo | hi) - 32 => sum(sc * u * q) - 32*sum(sc * s) (exact int32; avoids abs/movemask/neg_q).
struct z_q6_K {
    using ytype                  = y::t_q6_K;  // its 256-bit kernels (matvec when YMV)
    static constexpr bool    YMV = false;
    static constexpr int64_t bytes = 210;
    static constexpr bool    SGN = false, MINS = false;
    static constexpr int32_t BIAS = 32;
    using hdr                    = h_none;
    static K_INL void head(const uint8_t * b, hdr &, float & fd, float & fm, __m256i & mn, __m256i & mul) {
        fd  = k_fp16_at(b + 208);
        fm  = 0.0f;
        mul = _mm256_cvtepi8_epi16(ld128(b + 192));
        mn  = mul;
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
        u                 = _mm512_or_si512(lo, hi);
        neg               = 0;
    }
};

// #1891: no-VBMI AVX-512BW IQ3_S kernel (uses AVX-512F+BW+VL+DQ only, zero AVX512VBMI / vpermb instructions).
struct z_iq3_s {
    using ytype                    = y::t_iq3_s;
    static constexpr bool    YMV   = false;  // execute 512-bit AVX-512BW kernel for both vec_dot and gemm
    static constexpr int64_t bytes = 110;
    static constexpr bool    SGN   = true, MINS = false;
    static constexpr int32_t BIAS  = 0;
    using hdr                      = h_none;
    static K_INL void head(const uint8_t * b, hdr &, float & fd, float & fm, __m256i & mn, __m256i & mul) {
        fd = k_fp16_at(b);
        fm = 0.0f;
        mn = _mm256_setzero_si256();
        int16_t m[16];
        for (int p = 0; p < 4; ++p) {
            const int s0 = b[106 + p] & 0xF;
            const int s1 = b[106 + p] >> 4;
            m[4 * p + 0] = m[4 * p + 1] = (int16_t) (1 + 2 * s0);
            m[4 * p + 2] = m[4 * p + 3] = (int16_t) (1 + 2 * s1);
        }
        mul = ld256(m);
    }
    static K_INL void pair(const uint8_t * b, const hdr &, int c, __m512i & u, __mmask64 & neg) {
        const int       j0  = 2 * c;
        const int       j1  = 2 * c + 1;
        const uint8_t * q0  = b + 2 + 8 * j0;
        const uint8_t * q1  = b + 2 + 8 * j1;
        const int       hb0 = b[66 + j0];
        const int       hb1 = b[66 + j1];
        u = _mm512_set_epi32(
            (int) mq::grids.threeRows512[q1[7] | ((hb1 << 1) & 256)],
            (int) mq::grids.threeRows512[q1[6] | ((hb1 << 2) & 256)],
            (int) mq::grids.threeRows512[q1[5] | ((hb1 << 3) & 256)],
            (int) mq::grids.threeRows512[q1[4] | ((hb1 << 4) & 256)],
            (int) mq::grids.threeRows512[q1[3] | ((hb1 << 5) & 256)],
            (int) mq::grids.threeRows512[q1[2] | ((hb1 << 6) & 256)],
            (int) mq::grids.threeRows512[q1[1] | ((hb1 << 7) & 256)],
            (int) mq::grids.threeRows512[q1[0] | ((hb1 << 8) & 256)],
            (int) mq::grids.threeRows512[q0[7] | ((hb0 << 1) & 256)],
            (int) mq::grids.threeRows512[q0[6] | ((hb0 << 2) & 256)],
            (int) mq::grids.threeRows512[q0[5] | ((hb0 << 3) & 256)],
            (int) mq::grids.threeRows512[q0[4] | ((hb0 << 4) & 256)],
            (int) mq::grids.threeRows512[q0[3] | ((hb0 << 5) & 256)],
            (int) mq::grids.threeRows512[q0[2] | ((hb0 << 6) & 256)],
            (int) mq::grids.threeRows512[q0[1] | ((hb0 << 7) & 256)],
            (int) mq::grids.threeRows512[q0[0] | ((hb0 << 8) & 256)]);
        const uint64_t s_lo = (uint64_t) k_le32(b + 74 + 8 * c);
        const uint64_t s_hi = (uint64_t) k_le32(b + 74 + 8 * c + 4);
        neg                 = (__mmask64) (s_lo | (s_hi << 32));
    }
};

struct z_iq2_xxs {
    using ytype                  = y::t_iq2_xxs;  // its 256-bit kernels (matvec when YMV)
    static constexpr bool    YMV = true;
    static constexpr int64_t bytes = 66;
    static constexpr bool    SGN = true, MINS = false;
    static constexpr int32_t BIAS = 0;
    using hdr                    = h_none;
    static K_INL void head(const uint8_t * b, hdr &, float & fd, float & fm, __m256i & mn, __m256i & mul) {
        fd = k_fp16_at(b) * 0.125f;
        fm = 0.0f;
        mn = _mm256_setzero_si256();
        int16_t m[16];
        for (int ib = 0; ib < 8; ++ib) {
            m[2 * ib] = m[2 * ib + 1] = (int16_t) (2 * (int) (b[2 + 8 * ib + 7] >> 4) + 1);
        }
        mul = ld256(m);
    }
    static K_INL void pair(const uint8_t * b, const hdr &, int c, __m512i & u, __mmask64 & neg) {
        const uint8_t * g0 = b + 2 + 16 * c;
        const uint8_t * g1 = g0 + 8;
        const uint32_t  a0 = k_le32(g0 + 4), a1 = k_le32(g1 + 4);
        u = _mm512_set_epi64((long long) mq::grids.twoRows256[g1[3]], (long long) mq::grids.twoRows256[g1[2]],
                             (long long) mq::grids.twoRows256[g1[1]], (long long) mq::grids.twoRows256[g1[0]],
                             (long long) mq::grids.twoRows256[g0[3]], (long long) mq::grids.twoRows256[g0[2]],
                             (long long) mq::grids.twoRows256[g0[1]], (long long) mq::grids.twoRows256[g0[0]]);
        neg = _mm512_movepi8_mask(_mm512_set_epi64(
            (long long) mq::signs.laneMask[(a1 >> 21) & 127], (long long) mq::signs.laneMask[(a1 >> 14) & 127],
            (long long) mq::signs.laneMask[(a1 >> 7) & 127], (long long) mq::signs.laneMask[a1 & 127], (long long) mq::signs.laneMask[(a0 >> 21) & 127],
            (long long) mq::signs.laneMask[(a0 >> 14) & 127], (long long) mq::signs.laneMask[(a0 >> 7) & 127], (long long) mq::signs.laneMask[a0 & 127]));
    }
};

struct z_iq2_xs {
    using ytype                  = y::t_iq2_xs;  // its 256-bit kernels (matvec when YMV)
    static constexpr bool    YMV = true;
    static constexpr int64_t bytes = 74;
    static constexpr bool    SGN = true, MINS = false;
    static constexpr int32_t BIAS = 0;
    using hdr                    = h_none;
    static K_INL void head(const uint8_t * b, hdr &, float & fd, float & fm, __m256i & mn, __m256i & mul) {
        fd = k_fp16_at(b) * 0.125f;
        fm = 0.0f;
        mn = _mm256_setzero_si256();
        int16_t m[16];
        for (int ib = 0; ib < 8; ++ib) {
            m[2 * ib]     = (int16_t) (2 * (b[66 + ib] & 0xF) + 1);
            m[2 * ib + 1] = (int16_t) (2 * (b[66 + ib] >> 4) + 1);
        }
        mul = ld256(m);
    }
    static K_INL void pair(const uint8_t * b, const hdr &, int c, __m512i & u, __mmask64 & neg) {
        int v[8];
        for (int l = 0; l < 8; ++l) {
            v[l] = k_le16(b + 2 + 16 * c + 2 * l);
        }
        u   = _mm512_set_epi64((long long) mq::grids.twoRows512[v[7] & 511], (long long) mq::grids.twoRows512[v[6] & 511],
                               (long long) mq::grids.twoRows512[v[5] & 511], (long long) mq::grids.twoRows512[v[4] & 511],
                               (long long) mq::grids.twoRows512[v[3] & 511], (long long) mq::grids.twoRows512[v[2] & 511],
                               (long long) mq::grids.twoRows512[v[1] & 511], (long long) mq::grids.twoRows512[v[0] & 511]);
        neg = _mm512_movepi8_mask(_mm512_set_epi64(
            (long long) mq::signs.laneMask[v[7] >> 9], (long long) mq::signs.laneMask[v[6] >> 9], (long long) mq::signs.laneMask[v[5] >> 9],
            (long long) mq::signs.laneMask[v[4] >> 9], (long long) mq::signs.laneMask[v[3] >> 9], (long long) mq::signs.laneMask[v[2] >> 9],
            (long long) mq::signs.laneMask[v[1] >> 9], (long long) mq::signs.laneMask[v[0] >> 9]));
    }
};

struct z_iq1_s {
    using ytype                  = y::t_iq1_s;  // its 256-bit kernels (matvec when YMV)
    static constexpr bool    YMV = true;
    static constexpr int64_t bytes = 50;
    static constexpr bool    SGN = true, MINS = false;
    static constexpr int32_t BIAS = 0;
    using hdr                    = h_none;
    static K_INL void head(const uint8_t * b, hdr &, float & fd, float & fm, __m256i & mn, __m256i & mul) {
        fd = k_fp16_at(b) * 0.125f;
        fm = 0.0f;
        mn = _mm256_setzero_si256();
        int16_t m[16];
        for (int ib = 0; ib < 8; ++ib) {
            m[2 * ib] = m[2 * ib + 1] = (int16_t) (2 * ((k_le16(b + 34 + 2 * ib) >> 12) & 7) + 1);
        }
        mul = ld256(m);
    }
    static K_INL void pair(const uint8_t * b, const hdr &, int c, __m512i & u, __mmask64 & neg) {
        const int       h0 = k_le16(b + 34 + 4 * c), h1 = k_le16(b + 36 + 4 * c);
        const uint8_t * q0 = b + 2 + 8 * c;
        const uint8_t * q1 = q0 + 4;
        const __m512i   g  = _mm512_set_epi64(
            (long long) mq::books.ternaryRows[q1[3] | ((h1 >> 1) & 0x700)], (long long) mq::books.ternaryRows[q1[2] | ((h1 << 2) & 0x700)],
            (long long) mq::books.ternaryRows[q1[1] | ((h1 << 5) & 0x700)], (long long) mq::books.ternaryRows[q1[0] | ((h1 << 8) & 0x700)],
            (long long) mq::books.ternaryRows[q0[3] | ((h0 >> 1) & 0x700)], (long long) mq::books.ternaryRows[q0[2] | ((h0 << 2) & 0x700)],
            (long long) mq::books.ternaryRows[q0[1] | ((h0 << 5) & 0x700)], (long long) mq::books.ternaryRows[q0[0] | ((h0 << 8) & 0x700)]);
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
    return _mm512_permutexvar_epi16(_mm512_load_si512(static_cast<const void *>(kZmulIdx[c])), mul);
}

template <class T> K_INL void zdec256(const uint8_t * b, z256 & o) {
    typename T::hdr h;
    __m256i         mul;
    T::head(b, h, o.fd, o.fm, o.mn, mul);
    const __m512i mv = _mm512_castsi256_si512(mul);
    for (int c = 0; c < 4; ++c) {
        T::pair(b, h, c, o.u[c], o.neg[c]);
        o.m[c] = zmul(mv, c);
    }
}

template <class T, bool V> K_INL __m512i zchunk_acc(__m512i s, __m512i u, __mmask64 neg, __m512i m, const int8_t * q) {
    __m512i qv = ld512(q);
    if constexpr (T::SGN) {
        qv = neg_q(qv, neg);
    }
    const __m512i p16 = _mm512_maddubs_epi16(u, qv);
#if defined(Q4_CPU_CC_AVX512VNNI)
    if constexpr (V) {
        return vnni_dpwssd(s, p16, m);
    }
#endif
    return _mm512_add_epi32(s, _mm512_madd_epi16(p16, m));
}

template <class T> K_INL float zfin(int32_t isum, __m256i mn, float fd, float fm, const int16_t * s16, float dx) {
    if constexpr (T::BIAS != 0) {
        const int32_t bsum = hsum_i32(_mm256_madd_epi16(ld256(s16), mn));
        isum               = isum - bsum * T::BIAS;
    }
    float r = (fd * dx) * (float) isum;
    if constexpr (T::MINS) {
        const int32_t msum = hsum_i32(_mm256_madd_epi16(ld256(s16), mn));
        r                  = r - (fm * dx) * (float) msum;
    }
    return r;
}

template <class T, bool V> K_INL float zdot256_impl(const void * w, const act_row & a, int64_t n) {
    const uint8_t * p      = static_cast<const uint8_t *>(w);
    const int64_t   nb     = n / 256;
    float           acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t * b = p + i * T::bytes;
        const int8_t *  q = a.q + 256 * i;
        typename T::hdr h;
        float           fd, fm;
        __m256i         mn, mul;
        T::head(b, h, fd, fm, mn, mul);
        const __m512i mv = _mm512_castsi256_si512(mul);
        __m512i       s  = _mm512_setzero_si512();
        for (int c = 0; c < 4; ++c) {
            __m512i   u;
            __mmask64 neg;
            T::pair(b, h, c, u, neg);
            s = zchunk_acc<T, V>(s, u, neg, zmul(mv, c), q + 64 * c);
        }
        acc[i & 7] = acc[i & 7] + zfin<T>(hsum512(s), mn, fd, fm, a.s + 16 * i, a.d[i]);
    }
    return k_reduce8(acc);
}

template <class T> float zmv256(const void * w, const act_row & a, int64_t n) {
    if constexpr (T::YMV) {
        return y::dot256<typename T::ytype>(w, a, n);
    } else {
        return zdot256_impl<T, false>(w, a, n);
    }
}

template <class T, bool V>
K_INL void zgemm256_impl(const void * w, size_t rb, int64_t nr, const act_row * a, int64_t nt, int64_t n, float * y,
                         int64_t ys) {
    if (nt == 1) {  // one token (a matvec): fused single-row decode (best L1/prefetch behavior)
        for (int64_t r = 0; r < nr; ++r) {
            const uint8_t * row = static_cast<const uint8_t *>(w) + (size_t) r * rb;
            if constexpr (T::YMV) {
                y[r] = y::dot256<typename T::ytype>(row, a[0], n);
            } else {
                y[r] = zdot256_impl<T, V>(row, a[0], n);
            }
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
                int64_t t = 0;
                for (; t + 4 <= tn; t += 4) {
                    const act_row & a0 = a[t0 + t + 0];
                    const act_row & a1 = a[t0 + t + 1];
                    const act_row & a2 = a[t0 + t + 2];
                    const act_row & a3 = a[t0 + t + 3];
                    const int8_t *  q0 = a0.q + 256 * i;
                    const int8_t *  q1 = a1.q + 256 * i;
                    const int8_t *  q2 = a2.q + 256 * i;
                    const int8_t *  q3 = a3.q + 256 * i;
                    __m512i         s0 = _mm512_setzero_si512();
                    __m512i         s1 = _mm512_setzero_si512();
                    __m512i         s2 = _mm512_setzero_si512();
                    __m512i         s3 = _mm512_setzero_si512();
                    for (int c = 0; c < 4; ++c) {
                        const __m512i   uc   = o.u[c];
                        const __mmask64 negc = o.neg[c];
                        const __m512i   mc   = o.m[c];
                        s0 = zchunk_acc<T, V>(s0, uc, negc, mc, q0 + 64 * c);
                        s1 = zchunk_acc<T, V>(s1, uc, negc, mc, q1 + 64 * c);
                        s2 = zchunk_acc<T, V>(s2, uc, negc, mc, q2 + 64 * c);
                        s3 = zchunk_acc<T, V>(s3, uc, negc, mc, q3 + 64 * c);
                    }
                    const int64_t bi = i & 7;
                    acc[t + 0][bi] = acc[t + 0][bi] + zfin<T>(hsum512(s0), o.mn, o.fd, o.fm, a0.s + 16 * i, a0.d[i]);
                    acc[t + 1][bi] = acc[t + 1][bi] + zfin<T>(hsum512(s1), o.mn, o.fd, o.fm, a1.s + 16 * i, a1.d[i]);
                    acc[t + 2][bi] = acc[t + 2][bi] + zfin<T>(hsum512(s2), o.mn, o.fd, o.fm, a2.s + 16 * i, a2.d[i]);
                    acc[t + 3][bi] = acc[t + 3][bi] + zfin<T>(hsum512(s3), o.mn, o.fd, o.fm, a3.s + 16 * i, a3.d[i]);
                }
                for (; t < tn; ++t) {
                    const act_row & at = a[t0 + t];
                    const int8_t *  q  = at.q + 256 * i;
                    __m512i         s  = _mm512_setzero_si512();
                    for (int c = 0; c < 4; ++c) {
                        s = zchunk_acc<T, V>(s, o.u[c], o.neg[c], o.m[c], q + 64 * c);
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

template <class T>
void zgemm256(const void * w, size_t rb, int64_t nr, const act_row * a, int64_t nt, int64_t n, float * y, int64_t ys) {
    zgemm256_impl<T, false>(w, rb, nr, a, nt, n, y, ys);
}

#if defined(Q4_CPU_CC_AVX512VNNI)
template <class T> K_VNNI_ENTRY float zdot256v(const void * w, const act_row & a, int64_t n) {
    return zdot256_impl<T, true>(w, a, n);
}

template <class T>
K_VNNI_ENTRY void zgemm256v(const void * w, size_t rb, int64_t nr, const act_row * a, int64_t nt, int64_t n, float * y,
                            int64_t ys) {
    zgemm256_impl<T, true>(w, rb, nr, a, nt, n, y, ys);
}
#endif

// ---------------------------------------------------------------------------------------------------------------
// FITQ 1.0 AVX-512 (and optional AVX-512 VNNI) 16-row strip kernels
//
// Pure-SIMD tile decoding (zero scalar bit extraction, zero stack-to-vector forwarding stalls) specialized per
// code at compile time, plus decode-once accumulation for batches up to 8 tokens (verify windows).

// Decodes one 16x16 FITQ tile (Code 0..6) into 4 __m512i vectors (each holds 4 tile rows = 64 uint8 weights).
template <int8_t Code>
static K_INL void fitq_decode_tile_avx512(const uint8_t * tile_ptr, __m512i q4[4]) {
    if constexpr (Code == 0) {
        // t2: monolithic SyAv, kS=8, L=32, W=16 (64 bytes)
        const __m512i vK = _mm512_broadcast_i32x4(
            _mm_setr_epi32((int) 0x229C08B7u, (int) 0x1721C301u, (int) 0x1CBE79B1u, (int) 0xEF93FDEDu));
        const __m512i vM      = _mm512_set1_epi32((int) 0x87878787u);
        const __m512i shuf_k8 = _mm512_broadcast_i32x4(_mm_setr_epi8(7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7));
        const __m512i W       = ld512(tile_ptr);
        const __m512i idx[4]  = {
            _mm512_setr_epi32(15, 0, 0, 0, 0, 1, 0, 0, 1, 2, 0, 0, 2, 3, 0, 0),
            _mm512_setr_epi32(3, 4, 0, 0, 4, 5, 0, 0, 5, 6, 0, 0, 6, 7, 0, 0),
            _mm512_setr_epi32(7, 8, 0, 0, 8, 9, 0, 0, 9, 10, 0, 0, 10, 11, 0, 0),
            _mm512_setr_epi32(11, 12, 0, 0, 12, 13, 0, 0, 13, 14, 0, 0, 14, 15, 0, 0),
        };
        for (int grp = 0; grp < 4; ++grp) {
            const __m512i vx = _mm512_shuffle_epi8(_mm512_permutexvar_epi32(idx[grp], W), shuf_k8);
            const __m512i p  = _mm512_mullo_epi32(vx, vK);
            const __m512i y  = _mm512_and_si512(p, vM);
            q4[grp]          = _mm512_add_epi32(p, _mm512_add_epi32(y, _mm512_slli_epi32(y, 4)));
        }
    } else if constexpr (Code == 1) {
        // t2p5: monolithic SyAv, kS=10, L=32, W=20 (80 bytes); period 16 steps = 5 words
        const __m512i vK = _mm512_broadcast_i32x4(
            _mm_setr_epi32((int) 0x229C08B7u, (int) 0x1721C301u, (int) 0x1CBE79B1u, (int) 0xEF93FDEDu));
        const __m512i vM     = _mm512_set1_epi32((int) 0x87878787u);
        const __m512i shl    = _mm512_setr_epi32(10, 20, 30, 8, 18, 28, 6, 16, 26, 4, 14, 24, 2, 12, 22, 0);
        const __m512i shr    = _mm512_setr_epi32(22, 12, 2, 24, 14, 4, 26, 16, 6, 28, 18, 8, 30, 20, 10, 32);
        const __m512i W0     = ld512(tile_ptr);
        const __m512i W1     = _mm512_broadcast_i32x4(ld128(tile_ptr + 64));
        const __m512i hi[4]  = {
            _mm512_setr_epi32(19, 19, 19, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4),
            _mm512_setr_epi32(4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9),
            _mm512_setr_epi32(9, 9, 9, 10, 10, 10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14),
            _mm512_setr_epi32(14, 14, 14, 15, 15, 15, 16, 16, 16, 17, 17, 17, 18, 18, 18, 19),
        };
        const __m512i lo[4] = {
            _mm512_setr_epi32(0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4),
            _mm512_setr_epi32(5, 5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 9),
            _mm512_setr_epi32(10, 10, 10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 14),
            _mm512_setr_epi32(15, 15, 15, 16, 16, 16, 17, 17, 17, 18, 18, 18, 19, 19, 19, 19),
        };
        for (int grp = 0; grp < 4; ++grp) {
            const __m512i vx = _mm512_or_si512(_mm512_sllv_epi32(_mm512_permutex2var_epi32(W0, hi[grp], W1), shl),
                                               _mm512_srlv_epi32(_mm512_permutex2var_epi32(W0, lo[grp], W1), shr));
            const __m512i p  = _mm512_mullo_epi32(vx, vK);
            const __m512i y  = _mm512_and_si512(p, vM);
            q4[grp]          = _mm512_add_epi32(p, _mm512_add_epi32(y, _mm512_slli_epi32(y, 4)));
        }
    } else if constexpr (Code == 2) {
        // t3: monolithic SyAv, kS=12, L=32, W=24 (96 bytes); period 16 steps = 6 words
        const __m512i vK = _mm512_broadcast_i32x4(
            _mm_setr_epi32((int) 0x229C08B7u, (int) 0x1721C301u, (int) 0x1CBE79B1u, (int) 0xEF93FDEDu));
        const __m512i vM     = _mm512_set1_epi32((int) 0x87878787u);
        const __m512i shl    = _mm512_setr_epi32(12, 24, 4, 16, 28, 8, 20, 0, 12, 24, 4, 16, 28, 8, 20, 0);
        const __m512i shr    = _mm512_setr_epi32(20, 8, 28, 16, 4, 24, 12, 32, 20, 8, 28, 16, 4, 24, 12, 32);
        const __m512i W0     = ld512(tile_ptr);
        const __m512i W1     = _mm512_broadcast_i64x4(ld256(tile_ptr + 64));
        const __m512i hi[4]  = {
            _mm512_setr_epi32(23, 23, 0, 0, 0, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 5),
            _mm512_setr_epi32(5, 5, 6, 6, 6, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10, 11),
            _mm512_setr_epi32(11, 11, 12, 12, 12, 13, 13, 14, 14, 14, 15, 15, 15, 16, 16, 17),
            _mm512_setr_epi32(17, 17, 18, 18, 18, 19, 19, 20, 20, 20, 21, 21, 21, 22, 22, 23),
        };
        const __m512i lo[4] = {
            _mm512_setr_epi32(0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 5, 5, 5),
            _mm512_setr_epi32(6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 10, 10, 10, 11, 11, 11),
            _mm512_setr_epi32(12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 16, 16, 16, 17, 17, 17),
            _mm512_setr_epi32(18, 18, 19, 19, 19, 20, 20, 20, 21, 21, 22, 22, 22, 23, 23, 23),
        };
        for (int grp = 0; grp < 4; ++grp) {
            const __m512i vx = _mm512_or_si512(_mm512_sllv_epi32(_mm512_permutex2var_epi32(W0, hi[grp], W1), shl),
                                               _mm512_srlv_epi32(_mm512_permutex2var_epi32(W0, lo[grp], W1), shr));
            const __m512i p  = _mm512_mullo_epi32(vx, vK);
            const __m512i y  = _mm512_and_si512(p, vM);
            q4[grp]          = _mm512_add_epi32(p, _mm512_add_epi32(y, _mm512_slli_epi32(y, 4)));
        }
    } else if constexpr (Code == 3) {
        // t3p5: Q2 (L=24, kS_c=6, W_c=12, 48 bytes; period 16 steps = 3 words) + f=2 (16 words at +48; tile = 112 bytes)
        const __m512i vK0 = _mm512_broadcast_i32x4(
            _mm_setr_epi32((int) 0xA4B0A0D3u, (int) 0x56A38BFBu, (int) 0x67BC822Du, (int) 0xED744423u));
        const __m512i v0F    = _mm512_set1_epi32(0x0F0F0F0F);
        const __m512i v03    = _mm512_set1_epi32(0x03030303);
        const __m512i shl    = _mm512_setr_epi32(14, 20, 26, 0, 6, 12, 18, 24, 30, 4, 10, 16, 22, 28, 2, 8);
        const __m512i shr    = _mm512_setr_epi32(18, 12, 6, 32, 26, 20, 14, 8, 2, 28, 22, 16, 10, 4, 30, 24);
        const __m512i idx_f2 = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
        const __m512i sh_f2  = _mm512_broadcast_i32x4(_mm_setr_epi32(0, 2, 4, 6));
        const __m512i W      = ld512(tile_ptr);  // 64 bytes <= 112 bytes; holds w[0..11] in lanes 0..11
        const uint8_t * wf   = tile_ptr + 48;
        const __m512i hi[4]  = {
            _mm512_setr_epi32(11, 11, 11, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2),
            _mm512_setr_epi32(2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 5, 5),
            _mm512_setr_epi32(5, 5, 5, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 8, 8),
            _mm512_setr_epi32(8, 8, 8, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 11, 11),
        };
        const __m512i lo[4] = {
            _mm512_setr_epi32(0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2),
            _mm512_setr_epi32(3, 3, 3, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5),
            _mm512_setr_epi32(6, 6, 6, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8),
            _mm512_setr_epi32(9, 9, 9, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11),
        };
        for (int grp = 0; grp < 4; ++grp) {
            const __m512i vx = _mm512_srli_epi32(
                _mm512_or_si512(_mm512_sllv_epi32(_mm512_permutexvar_epi32(hi[grp], W), shl),
                                _mm512_srlv_epi32(_mm512_permutexvar_epi32(lo[grp], W), shr)),
                8);
            const __m512i a  = _mm512_mullo_epi32(vx, vK0);
            const __m512i cv = _mm512_add_epi32(_mm512_and_si512(a, v0F), _mm512_and_si512(_mm512_srli_epi32(a, 4), v0F));
            const __m512i f4 = _mm512_broadcast_i32x4(ld128(wf + 16 * grp));
            const __m512i vf = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi32(idx_f2, f4), sh_f2), v03);
            q4[grp]          = _mm512_add_epi32(cv, _mm512_slli_epi32(vf, 2));
        }
    } else {
        // t4 (4), t5 (5), t6 (6): Q3 (L=32, kS_c=8, W_c=16, 64 bytes) + f=2/3/4 at +64
        const __m512i vK0 = _mm512_broadcast_i32x4(
            _mm_setr_epi32((int) 0xA4B0A0D3u, (int) 0x56A38BFBu, (int) 0x67BC822Du, (int) 0xED744423u));
        const __m512i vK1 = _mm512_broadcast_i32x4(
            _mm_setr_epi32((int) 0xCA260199u, (int) 0xE0A3BAE7u, (int) 0x30541CA5u, (int) 0x6764AA37u));
        const __m512i v0F     = _mm512_set1_epi32(0x0F0F0F0F);
        const __m512i shuf_k8 = _mm512_broadcast_i32x4(_mm_setr_epi8(7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7));
        const __m512i W       = ld512(tile_ptr);
        const uint8_t * wf    = tile_ptr + 64;
        const __m512i idx[4]  = {
            _mm512_setr_epi32(15, 0, 0, 0, 0, 1, 0, 0, 1, 2, 0, 0, 2, 3, 0, 0),
            _mm512_setr_epi32(3, 4, 0, 0, 4, 5, 0, 0, 5, 6, 0, 0, 6, 7, 0, 0),
            _mm512_setr_epi32(7, 8, 0, 0, 8, 9, 0, 0, 9, 10, 0, 0, 10, 11, 0, 0),
            _mm512_setr_epi32(11, 12, 0, 0, 12, 13, 0, 0, 13, 14, 0, 0, 14, 15, 0, 0),
        };

        const __m512i v03      = _mm512_set1_epi32(0x03030303);
        const __m512i idx_f2   = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
        const __m512i sh_f2    = _mm512_broadcast_i32x4(_mm_setr_epi32(0, 2, 4, 6));
        const __m512i idx_t5a  = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 0, 1, 3, 3, 4, 4, 5, 5, 3, 4);
        const __m512i sh_t5a   = _mm512_setr_epi32(0, 3, 0, 3, 0, 3, 6, 7, 0, 3, 0, 3, 0, 3, 6, 7);
        const __m512i m_t5a    = _mm512_setr_epi32(0x07070707, 0x07070707, 0x07070707, 0x07070707,
                                                   0x07070707, 0x07070707, 0x03030303, 0x01010101,
                                                   0x07070707, 0x07070707, 0x07070707, 0x07070707,
                                                   0x07070707, 0x07070707, 0x03030303, 0x01010101);
        const __m512i idx_t5b  = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 1, 2, 0, 0, 0, 0, 0, 0, 4, 5);
        const __m512i sh_t5b   = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 4, 5, 0, 0, 0, 0, 0, 0, 4, 5);
        const __m512i m_t5b    = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0x04040404, 0x06060606,
                                                   0, 0, 0, 0, 0, 0, 0x04040404, 0x06060606);
        const __m512i idx_t5g3 = _mm512_setr_epi32(2, 3, 4, 5, 6, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        const __m512i idx_f4   = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
        const __m512i sh_f4    = _mm512_broadcast_i32x4(_mm_setr_epi32(0, 4, 0, 4));
        (void) v03;
        (void) idx_f2;
        (void) sh_f2;
        (void) idx_t5a;
        (void) sh_t5a;
        (void) m_t5a;
        (void) idx_t5b;
        (void) sh_t5b;
        (void) m_t5b;
        (void) idx_t5g3;
        (void) idx_f4;
        (void) sh_f4;

        for (int grp = 0; grp < 4; ++grp) {
            const __m512i vx = _mm512_shuffle_epi8(_mm512_permutexvar_epi32(idx[grp], W), shuf_k8);
            const __m512i a  = _mm512_mullo_epi32(vx, vK0);
            const __m512i b  = _mm512_mullo_epi32(vx, vK1);
            const __m512i cv = _mm512_add_epi32(
                _mm512_add_epi32(_mm512_and_si512(a, v0F), _mm512_and_si512(_mm512_srli_epi32(a, 4), v0F)),
                _mm512_and_si512(b, v0F));

            if constexpr (Code == 4) {
                const __m512i f4 = _mm512_broadcast_i32x4(ld128(wf + 16 * grp));
                const __m512i vf = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi32(idx_f2, f4), sh_f2), v03);
                q4[grp]          = _mm512_add_epi32(cv, _mm512_slli_epi32(vf, 2));
            } else if constexpr (Code == 5) {
                const __m512i u = (grp < 3)
                                      ? _mm512_broadcast_i64x4(ld256(wf + 24 * grp))
                                      : _mm512_permutexvar_epi32(idx_t5g3, _mm512_broadcast_i64x4(ld256(wf + 64)));
                const __m512i va = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi32(idx_t5a, u), sh_t5a), m_t5a);
                const __m512i vb = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi32(idx_t5b, u), sh_t5b), m_t5b);
                const __m512i vf = _mm512_or_si512(va, vb);
                q4[grp]          = _mm512_add_epi32(_mm512_slli_epi32(cv, 2),
                                                    _mm512_sub_epi32(_mm512_slli_epi32(vf, 3), vf));
            } else {
                const __m512i u  = _mm512_broadcast_i64x4(ld256(wf + 32 * grp));
                const __m512i vf = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi32(idx_f4, u), sh_f4), v0F);
                q4[grp]          = _mm512_add_epi32(_mm512_slli_epi32(cv, 2),
                                                    _mm512_add_epi32(_mm512_slli_epi32(vf, 1), vf));
            }
        }
    }
}

#if defined(Q4_CPU_CC_AVX512VNNI)
K_VNNI static __m512i fitq_dpbusd_512(__m512i acc, __m512i u, __m512i a) {
    return _mm512_dpbusd_epi32(acc, u, a);
}
#endif

template <bool Vnni, bool SmallQ>
static K_INL __m512i fitq_acc_quad_512(__m512i acc, __m512i u, __m512i a, __m512i v80, __m512i ones16) {
#if defined(Q4_CPU_CC_AVX512VNNI)
    if constexpr (Vnni) {
        (void) v80;
        (void) ones16;
        return fitq_dpbusd_512(acc, u, a);
    } else
#endif
    if constexpr (SmallQ) {
        (void) v80;
        const __m512i p16 = _mm512_maddubs_epi16(u, a);
        return _mm512_add_epi32(acc, _mm512_madd_epi16(p16, ones16));
    } else {
        const __m512i   vs  = _mm512_xor_si512(u, v80);
        const __mmask64 neg = _mm512_movepi8_mask(vs);
        const __m512i   vu  = _mm512_abs_epi8(vs);
        const __m512i   vas = _mm512_mask_sub_epi8(a, neg, _mm512_setzero_si512(), a);
        const __m512i   p16 = _mm512_maddubs_epi16(vu, vas);
        return _mm512_add_epi32(acc, _mm512_madd_epi16(p16, ones16));
    }
}

static K_INL void fitq_store_quad_512(__m512i acc, int32_t bias, int32_t * out) {
    acc = _mm512_add_epi32(acc, _mm512_shuffle_epi32(acc, (_MM_PERM_ENUM) 0x4E));
    acc = _mm512_add_epi32(acc, _mm512_shuffle_epi32(acc, (_MM_PERM_ENUM) 0xB1));
    alignas(64) int32_t tmp[16];
    _mm512_store_si512(tmp, acc);
    out[0] = tmp[0] + bias;
    out[1] = tmp[4] + bias;
    out[2] = tmp[8] + bias;
    out[3] = tmp[12] + bias;
}

template <int8_t Code, bool Vnni>
static K_INL void fitq_strip_avx512_1_impl(const uint8_t * strip_data, int64_t K, const int8_t * a_q,
                                           const int32_t * xsum, int32_t * acc_out) {
    constexpr int    kW[7]    = {16, 20, 24, 28, 32, 40, 48};
    constexpr bool   SmallQ   = (!Vnni && (Code == 3 || Code == 4));
    constexpr bool   add_bias = (!Vnni && !SmallQ);
    constexpr size_t tstride  = (Code >= 0) ? (size_t) kW[Code >= 0 ? Code : 0] * 4 : 0;
    const int64_t    tiles_k  = K / 16;
    const __m512i    v80      = _mm512_set1_epi8((char) 0x80u);
    const __m512i    ones16   = _mm512_set1_epi16(1);

    __m512i a0 = _mm512_setzero_si512();
    __m512i a1 = _mm512_setzero_si512();
    __m512i a2 = _mm512_setzero_si512();
    __m512i a3 = _mm512_setzero_si512();

    for (int64_t tc = 0; tc < tiles_k; ++tc) {
        __m512i q4[4];
        if constexpr (Code < 0) {
            for (int g = 0; g < 4; ++g) {
                const __m128i r0 = ld128(strip_data + (size_t) (4 * g + 0) * (size_t) K + (size_t) tc * 16);
                const __m128i r1 = ld128(strip_data + (size_t) (4 * g + 1) * (size_t) K + (size_t) tc * 16);
                const __m128i r2 = ld128(strip_data + (size_t) (4 * g + 2) * (size_t) K + (size_t) tc * 16);
                const __m128i r3 = ld128(strip_data + (size_t) (4 * g + 3) * (size_t) K + (size_t) tc * 16);
                const __m256i lo = _mm256_inserti128_si256(_mm256_castsi128_si256(r0), r1, 1);
                const __m256i hi = _mm256_inserti128_si256(_mm256_castsi128_si256(r2), r3, 1);
                q4[g]            = join(lo, hi);
            }
        } else {
            fitq_decode_tile_avx512<Code>(strip_data + (size_t) tc * tstride, q4);
        }
        const __m512i va0 = _mm512_broadcast_i32x4(ld128(a_q + tc * 16));
        a0 = fitq_acc_quad_512<Vnni, SmallQ>(a0, q4[0], va0, v80, ones16);
        a1 = fitq_acc_quad_512<Vnni, SmallQ>(a1, q4[1], va0, v80, ones16);
        a2 = fitq_acc_quad_512<Vnni, SmallQ>(a2, q4[2], va0, v80, ones16);
        a3 = fitq_acc_quad_512<Vnni, SmallQ>(a3, q4[3], va0, v80, ones16);
    }
    const int32_t b0 = add_bias ? 128 * xsum[0] : 0;
    fitq_store_quad_512(a0, b0, acc_out + 0);
    fitq_store_quad_512(a1, b0, acc_out + 4);
    fitq_store_quad_512(a2, b0, acc_out + 8);
    fitq_store_quad_512(a3, b0, acc_out + 12);
}

template <int8_t Code, bool Vnni>
static K_INL void fitq_strip_avx512_n_impl(const uint8_t * strip_data, int64_t K, const int8_t * a_q,
                                           const int32_t * xsum, int64_t nt, int32_t * acc_out) {
    constexpr int    kW[7]    = {16, 20, 24, 28, 32, 40, 48};
    constexpr bool   SmallQ   = (!Vnni && (Code == 3 || Code == 4));
    constexpr bool   add_bias = (!Vnni && !SmallQ);
    constexpr size_t tstride  = (Code >= 0) ? (size_t) kW[Code >= 0 ? Code : 0] * 4 : 0;
    const int64_t    tiles_k  = K / 16;
    const __m512i    v80      = _mm512_set1_epi8((char) 0x80u);
    const __m512i    ones16   = _mm512_set1_epi16(1);

    // Decode-once across up to 8 tokens (verify windows): each tile is decoded once for TB=8 tokens.
    constexpr int64_t TB = 8;
    for (int64_t t0 = 0; t0 < nt; t0 += TB) {
        const int64_t tn = (nt - t0) < TB ? (nt - t0) : TB;
        __m512i       acc[TB][4];
        for (int64_t t = 0; t < tn; ++t) {
            for (int g = 0; g < 4; ++g) {
                acc[t][g] = _mm512_setzero_si512();
            }
        }
        for (int64_t tc = 0; tc < tiles_k; ++tc) {
            __m512i q4[4];
            if constexpr (Code < 0) {
                for (int g = 0; g < 4; ++g) {
                    const __m128i r0 = ld128(strip_data + (size_t) (4 * g + 0) * (size_t) K + (size_t) tc * 16);
                    const __m128i r1 = ld128(strip_data + (size_t) (4 * g + 1) * (size_t) K + (size_t) tc * 16);
                    const __m128i r2 = ld128(strip_data + (size_t) (4 * g + 2) * (size_t) K + (size_t) tc * 16);
                    const __m128i r3 = ld128(strip_data + (size_t) (4 * g + 3) * (size_t) K + (size_t) tc * 16);
                    const __m256i lo = _mm256_inserti128_si256(_mm256_castsi128_si256(r0), r1, 1);
                    const __m256i hi = _mm256_inserti128_si256(_mm256_castsi128_si256(r2), r3, 1);
                    q4[g]            = join(lo, hi);
                }
            } else {
                fitq_decode_tile_avx512<Code>(strip_data + (size_t) tc * tstride, q4);
            }
            for (int64_t t = 0; t < tn; ++t) {
                const __m512i va = _mm512_broadcast_i32x4(ld128(a_q + (t0 + t) * K + tc * 16));
                for (int g = 0; g < 4; ++g) {
                    acc[t][g] = fitq_acc_quad_512<Vnni, SmallQ>(acc[t][g], q4[g], va, v80, ones16);
                }
            }
        }
        for (int64_t t = 0; t < tn; ++t) {
            const int32_t bt = add_bias ? 128 * xsum[t0 + t] : 0;
            for (int g = 0; g < 4; ++g) {
                fitq_store_quad_512(acc[t][g], bt, acc_out + (t0 + t) * 16 + 4 * g);
            }
        }
    }
}

template <int8_t Code>
static K_NOINL void fitq_strip_avx512_1(const uint8_t * strip_data, int64_t K, const int8_t * a_q,
                                        const int32_t * xsum, int32_t * acc_out) {
    fitq_strip_avx512_1_impl<Code, false>(strip_data, K, a_q, xsum, acc_out);
}

template <int8_t Code>
static K_NOINL void fitq_strip_avx512_n(const uint8_t * strip_data, int64_t K, const int8_t * a_q,
                                        const int32_t * xsum, int64_t nt, int32_t * acc_out) {
    fitq_strip_avx512_n_impl<Code, false>(strip_data, K, a_q, xsum, nt, acc_out);
}

static void fitq_strip_avx512(int8_t code, const uint8_t * strip_data, int64_t K, const int8_t * a_q,
                              const int32_t * xsum, int64_t nt, int32_t * acc_out) {
    if (nt == 1) {
        switch (code) {
            case -1: fitq_strip_avx512_1<-1>(strip_data, K, a_q, xsum, acc_out); return;
            case 0:  fitq_strip_avx512_1<0>(strip_data, K, a_q, xsum, acc_out); return;
            case 1:  fitq_strip_avx512_1<1>(strip_data, K, a_q, xsum, acc_out); return;
            case 2:  fitq_strip_avx512_1<2>(strip_data, K, a_q, xsum, acc_out); return;
            case 3:  fitq_strip_avx512_1<3>(strip_data, K, a_q, xsum, acc_out); return;
            case 4:  fitq_strip_avx512_1<4>(strip_data, K, a_q, xsum, acc_out); return;
            case 5:  fitq_strip_avx512_1<5>(strip_data, K, a_q, xsum, acc_out); return;
            default: fitq_strip_avx512_1<6>(strip_data, K, a_q, xsum, acc_out); return;
        }
    }
    switch (code) {
        case -1: fitq_strip_avx512_n<-1>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 0:  fitq_strip_avx512_n<0>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 1:  fitq_strip_avx512_n<1>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 2:  fitq_strip_avx512_n<2>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 3:  fitq_strip_avx512_n<3>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 4:  fitq_strip_avx512_n<4>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 5:  fitq_strip_avx512_n<5>(strip_data, K, a_q, xsum, nt, acc_out); return;
        default: fitq_strip_avx512_n<6>(strip_data, K, a_q, xsum, nt, acc_out); return;
    }
}

#if defined(Q4_CPU_CC_AVX512VNNI)
template <int8_t Code>
K_VNNI_ENTRY static void fitq_strip_avx512vnni_1(const uint8_t * strip_data, int64_t K, const int8_t * a_q,
                                                 const int32_t * xsum, int32_t * acc_out) {
    fitq_strip_avx512_1_impl<Code, true>(strip_data, K, a_q, xsum, acc_out);
}

template <int8_t Code>
K_VNNI_ENTRY static void fitq_strip_avx512vnni_n(const uint8_t * strip_data, int64_t K, const int8_t * a_q,
                                                 const int32_t * xsum, int64_t nt, int32_t * acc_out) {
    fitq_strip_avx512_n_impl<Code, true>(strip_data, K, a_q, xsum, nt, acc_out);
}

static void fitq_strip_avx512vnni(int8_t code, const uint8_t * strip_data, int64_t K, const int8_t * a_q,
                                  const int32_t * xsum, int64_t nt, int32_t * acc_out) {
    if (nt == 1) {
        switch (code) {
            case -1: fitq_strip_avx512vnni_1<-1>(strip_data, K, a_q, xsum, acc_out); return;
            case 0:  fitq_strip_avx512vnni_1<0>(strip_data, K, a_q, xsum, acc_out); return;
            case 1:  fitq_strip_avx512vnni_1<1>(strip_data, K, a_q, xsum, acc_out); return;
            case 2:  fitq_strip_avx512vnni_1<2>(strip_data, K, a_q, xsum, acc_out); return;
            case 3:  fitq_strip_avx512vnni_1<3>(strip_data, K, a_q, xsum, acc_out); return;
            case 4:  fitq_strip_avx512vnni_1<4>(strip_data, K, a_q, xsum, acc_out); return;
            case 5:  fitq_strip_avx512vnni_1<5>(strip_data, K, a_q, xsum, acc_out); return;
            default: fitq_strip_avx512vnni_1<6>(strip_data, K, a_q, xsum, acc_out); return;
        }
    }
    switch (code) {
        case -1: fitq_strip_avx512vnni_n<-1>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 0:  fitq_strip_avx512vnni_n<0>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 1:  fitq_strip_avx512vnni_n<1>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 2:  fitq_strip_avx512vnni_n<2>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 3:  fitq_strip_avx512vnni_n<3>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 4:  fitq_strip_avx512vnni_n<4>(strip_data, K, a_q, xsum, nt, acc_out); return;
        case 5:  fitq_strip_avx512vnni_n<5>(strip_data, K, a_q, xsum, nt, acc_out); return;
        default: fitq_strip_avx512vnni_n<6>(strip_data, K, a_q, xsum, nt, acc_out); return;
    }
}
#endif

}  // namespace

#endif  // Q4_CPU_AVX512_KERNELS

void register_avx512(kernel_table & t, const cpu_features & f, char * extras, size_t extras_size) {
    (void) t;
    (void) f;
    if (extras != nullptr && extras_size > 0) {
        extras[0] = 0;
    }
#if defined(Q4_CPU_AVX512_KERNELS)
    t.type[wt::Q4_0]    = {zmv32<z_q4_0, false>, zgemm32<z_q4_0, false>};
    t.type[wt::Q8_0]    = {zmv32<z_q8_0, false>, zgemm32<z_q8_0, false>};
    t.type[wt::IQ4_NL]  = {zmv32<z_iq4_nl, false>, zgemm32<z_iq4_nl, false>};
    t.type[wt::Q3_K]    = {zmv256<z_q3_K>, zgemm256<z_q3_K>};
    t.type[wt::Q4_K]    = {zmv256<z_q4_K>, zgemm256<z_q4_K>};
    t.type[wt::Q5_K]    = {zmv256<z_q5_K>, zgemm256<z_q5_K>};
    t.type[wt::Q6_K]    = {zmv256<z_q6_K>, zgemm256<z_q6_K>};
    t.type[wt::IQ3_S]   = {zmv256<z_iq3_s>, zgemm256<z_iq3_s>};
    t.type[wt::IQ2_XXS] = {zmv256<z_iq2_xxs>, zgemm256<z_iq2_xxs>};
    t.type[wt::IQ2_XS]  = {zmv256<z_iq2_xs>, zgemm256<z_iq2_xs>};
    t.type[wt::IQ1_S]   = {zmv256<z_iq1_s>, zgemm256<z_iq1_s>};
    t.fitq_strip        = fitq_strip_avx512;
#if defined(Q4_CPU_CC_AVX512VNNI)
    if (f.avx512vnni) {
        t.type[wt::Q4_0]    = {zdot32v_q4_0, zgemm32v_q4_0};
        t.type[wt::Q8_0]    = {zdot32v_q8_0, zgemm32v_q8_0};
        t.type[wt::IQ4_NL]  = {zdot32v_iq4_nl, zgemm32v_iq4_nl};
        t.type[wt::Q3_K]    = {zdot256v<z_q3_K>, zgemm256v<z_q3_K>};
        t.type[wt::Q4_K]    = {zdot256v<z_q4_K>, zgemm256v<z_q4_K>};
        t.type[wt::Q5_K]    = {zdot256v<z_q5_K>, zgemm256v<z_q5_K>};
        t.type[wt::Q6_K]    = {zdot256v<z_q6_K>, zgemm256v<z_q6_K>};
        t.type[wt::IQ3_S]   = {zdot256v<z_iq3_s>, zgemm256v<z_iq3_s>};
        t.type[wt::IQ2_XXS] = {zmv256<z_iq2_xxs>, zgemm256v<z_iq2_xxs>};
        t.type[wt::IQ2_XS]  = {zmv256<z_iq2_xs>, zgemm256v<z_iq2_xs>};
        t.type[wt::IQ1_S]   = {zmv256<z_iq1_s>, zgemm256v<z_iq1_s>};
        t.fitq_strip        = fitq_strip_avx512vnni;
        if (extras != nullptr && extras_size > 4) {
            std::memcpy(extras, "vnni", 5);
        }
    }
#endif
#endif
}

}  // namespace cpu
}  // namespace q4
