// src/quant/x86/dot_avx2.cpp - the AVX2 tier of the quant layer's dot kernels.
//
// What is here: the registration table of the Avx2 contract (the plain kernels `avx2::dot_<N>` come from x86_dots.inc, which is included below
// and is also each optimised kernel's bit oracle) and Strata's optimised kernels
//
//     dot_{q8_0_q8_0, q4_K_q8_K, q5_K_q8_K, q6_K_q8_K, iq3_xxs_q8_K, iq4_xs_q8_K}_opt     one weight row x one activation row
//     dot_{q8_0_q8_0, q4_K_q8_K, iq4_xs_q8_K}_x4_avx2                                      four weight rows x one activation row
//
// All of them compute the same bits as the plain kernel of the same name.  What was measured on the plain kernels (probe_*.cpp / model_*.cpp in
// tests/clean_p2) and is reproduced here:
//   * The integer part of a block is exact and lands in 8 int32 lanes: lane l holds the products of elements 4l .. 4l+3 of every 32-element group
//     (Q6_K adds its bias term, -32 * scale * bsums, to lane t / 2 for sub-block t; Q4_K keeps 4 min lanes (sub-block pairs), Q5_K one min sum).
//   * The float part per block is acc[l] = fma(D, float(lane l), acc[l]) with D = float(d_w) * d_a (IQ3_XXS: times 0.25), blocks in order.
//   * Q5_K keeps its single min sum in a scalar float updated by ordinary C arithmetic (accm + dm * mtot), which the compiler fuses or not exactly as it
//     does in the plain kernel of the same translation unit (GCC / Clang fuse, MSVC does not): bit identity holds under either.
//   * The 8 float lanes are added as ((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7)); Q4_K / Q5_K subtract their min part (4 lanes added as
//     (m0 + m2) + (m1 + m3), or one float) from that sum.
//   * Where a kernel moves the sign of a weight (or of a grid sign) onto the activation with the usual abs / sign trick, an activation of -128
//     wraps; that is part of the bits and is kept (Q8_0, IQ4_XS, IQ3_XXS).  Q6_K / Q4_K / Q5_K weights are unsigned and have no such effect.
// The float chain acc = fma(D, lanes, acc) is sequential per row (it is the contract); the integer work of a block does not depend on it, so the
// blocks' integer parts overlap in the out-of-order core.
// Compiled with AVX2 + FMA + F16C only (no EVEX / ZMM instruction), MSVC-compatible intrinsics only.
#include "tier_common.hpp"

#include "../generic.hpp"
#include "../registry.hpp"
#include "maya/qwen/quant/dot.hpp"

#if defined(__GNUC__) || defined(__clang__)
#define D2_UNROLL4 _Pragma("GCC unroll 4")
#define D2_UNROLL8 _Pragma("GCC unroll 8")
#else
#define D2_UNROLL4
#define D2_UNROLL8
#endif

namespace maya::qwen::quant {
namespace avx2 {

#include "x86_helpers.inc"
#include "x86_dots.inc"

namespace d2_ {

// ---- small helpers ---------------------------------------------------------------------------------------------------------------------------

// ((v0 + v4) + (v2 + v6)) + ((v1 + v5) + (v3 + v7)): the lane order of the Avx2 contract
inline float tree8(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));   // (v0+v4, v1+v5, v2+v6, v3+v7)
    const __m128 b = _mm_add_ps(a, _mm_movehl_ps(a, a));                                    // (a0+a2, a1+a3, ..)
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 1)));
}
// (m0 + m2) + (m1 + m3)
inline float tree4(__m128 a) {
    const __m128 b = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 1)));
}

inline uint32_t ld32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t ld16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
inline float ldf(const uint8_t* p) { float v; std::memcpy(&v, p, 4); return v; }
inline __m256i ld256(const uint8_t* p) { return _mm256_loadu_si256((const __m256i*)p); }

// u8 x s8 products of 32 bytes -> int16 pair sums -> (times 16 x int16 scales) int32 lanes of 4 products
inline __m256i madd_group(__m256i u8, __m256i s8, __m256i scale16) { return _mm256_madd_epi16(_mm256_maddubs_epi16(u8, s8), scale16); }

// a block's float accumulation step: acc += D * float(lanes), fused
inline __m256 acc_step(__m256 acc, float D, __m256i lanes) { return _mm256_fmadd_ps(_mm256_set1_ps(D), _mm256_cvtepi32_ps(lanes), acc); }

#ifndef D2_NO_PREFETCH
inline void prefetch2(const uint8_t* p) {
    _mm_prefetch((const char*)p, _MM_HINT_T0);
    _mm_prefetch((const char*)p + 64, _MM_HINT_T0);
}
#else
inline void prefetch2(const uint8_t*) {}
#endif

// Q4_K / Q5_K 6-bit scales and mins of a block (12 bytes at s12).  The eight scales go to memory as 32-bit words (scale in both halves), so that
// each sub-block's scale is one broadcast load; the eight mins come back as a register of 32-bit words (min in the low half) for the min madd.
inline __m256i unpack_scales_mins(const uint8_t* s12, uint32_t sc32[8]) {
    const uint32_t u0 = ld32(s12), u1 = ld32(s12 + 4), u2 = ld32(s12 + 8);
    const uint32_t sc_lo = u0 & 0x3f3f3f3fu;
    const uint32_t m_lo = u1 & 0x3f3f3f3fu;
    const uint32_t sc_hi = (u2 & 0x0f0f0f0fu) | (((u0 >> 6) & 0x03030303u) << 4);
    const uint32_t m_hi = ((u2 >> 4) & 0x0f0f0f0fu) | (((u1 >> 6) & 0x03030303u) << 4);
    const __m256i scd = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)((uint64_t)sc_lo | ((uint64_t)sc_hi << 32))));
    _mm256_store_si256((__m256i*)sc32, _mm256_or_si256(scd, _mm256_slli_epi32(scd, 16)));
    const __m256i md = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)((uint64_t)m_lo | ((uint64_t)m_hi << 32))));
    return md;
}

// the min products of a block: lane j = m_j * B_j with B_j = bsums[2j] + bsums[2j+1] added as 16-bit integers (8 x int32)
inline __m256i min_products(__m256i m32, const uint8_t* bsums) {
    const __m256i bs = ld256(bsums);
    return _mm256_madd_epi16(_mm256_add_epi16(bs, _mm256_srli_epi32(bs, 16)), m32);   // the high half of each pair is multiplied by 0
}
// Q4_K: the four min lanes m_{2k} B_{2k} + m_{2k+1} B_{2k+1} sit in the even lanes (the odd lanes hold unused values)
inline __m256i min_lanes4(__m256i mm, const uint8_t* bsums) {
    const __m256i p = min_products(mm, bsums);
    return _mm256_add_epi32(p, _mm256_srli_epi64(p, 32));
}
// (k0 + k2) + (k1 + k3) of the four min lanes held in the even lanes of v
inline float tree4_even(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));   // lanes 0+4, 1+5, 2+6, 3+7
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_movehl_ps(a, a)));                              // (0+4) + (2+6)
}

inline __m256i bcast16p(const uint32_t* p) { return _mm256_set1_epi32((int)*p); }

// ============================================================================================================================================
// Q8_0 x Q8_0 : 34-byte blocks of 32 elements
// ============================================================================================================================================
inline __m256i q8_0_lanes(const uint8_t* w, const uint8_t* y) {
    const __m256i x = ld256(w + 2);
    const __m256i ax = _mm256_sign_epi8(x, x);                   // |x| (128 for -128, read as unsigned)
    const __m256i sy = _mm256_sign_epi8(ld256(y + 2), x);        // y with the sign of x (a y of -128 under a negative x wraps)
    return _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), _mm256_set1_epi16(1));
}

// ============================================================================================================================================
// Q4_K / Q5_K x Q8_K : 144 / 176-byte blocks of 256 elements; activation block 292 bytes (d float, qs[256], bsums[16] int16)
// ============================================================================================================================================
// sub-blocks j = 2g (low nibbles of qs[32g .. 32g+31]) and 2g+1 (high nibbles); aq = the activation's qs
inline __m256i q4_K_lanes(const uint8_t* wq, const uint32_t sc[8], const uint8_t* aq) {
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    D2_UNROLL4
    for (int g = 0; g < 4; ++g) {
        const __m256i q = ld256(wq + 32 * g);
        const __m256i lo = _mm256_and_si256(q, lowmask);
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), lowmask);
        s0 = _mm256_add_epi32(s0, madd_group(lo, ld256(aq + 64 * g), bcast16p(sc + 2 * g)));
        s1 = _mm256_add_epi32(s1, madd_group(hi, ld256(aq + 64 * g + 32), bcast16p(sc + 2 * g + 1)));
    }
    return _mm256_add_epi32(s0, s1);
}

// the fifth bit of sub-block J: bit J of qh[l] for element l of the 32-group, moved to bit 4
template <int J>
inline __m256i q5_bit(__m256i qh) {
    const __m256i sh = (J <= 4) ? _mm256_slli_epi16(qh, 4 - (J <= 4 ? J : 4)) : _mm256_srli_epi16(qh, (J > 4 ? J : 4) - 4);
    return _mm256_and_si256(sh, _mm256_set1_epi8(0x10));
}

template <int G>
inline void q5_pair(const uint8_t* wq, __m256i qh, const uint32_t sc[8], const uint8_t* aq, __m256i& s0, __m256i& s1) {
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m256i q = ld256(wq + 32 * G);
    const __m256i lo = _mm256_or_si256(_mm256_and_si256(q, lowmask), q5_bit<2 * G>(qh));
    const __m256i hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 4), lowmask), q5_bit<2 * G + 1>(qh));
    s0 = _mm256_add_epi32(s0, madd_group(lo, ld256(aq + 64 * G), bcast16p(sc + 2 * G)));
    s1 = _mm256_add_epi32(s1, madd_group(hi, ld256(aq + 64 * G + 32), bcast16p(sc + 2 * G + 1)));
}

inline __m256i q5_K_lanes(const uint8_t* qh_p, const uint8_t* wq, const uint32_t sc[8], const uint8_t* aq) {
    const __m256i qh = ld256(qh_p);
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    q5_pair<0>(wq, qh, sc, aq, s0, s1);
    q5_pair<1>(wq, qh, sc, aq, s0, s1);
    q5_pair<2>(wq, qh, sc, aq, s0, s1);
    q5_pair<3>(wq, qh, sc, aq, s0, s1);
    return _mm256_add_epi32(s0, s1);
}

// ============================================================================================================================================
// Q6_K x Q8_K : 210-byte blocks: ql[128], qh[64], scales[16] int8, d half
// ============================================================================================================================================
inline __m256i q6_K_lanes(const uint8_t* xb, const uint8_t* yb) {
    const uint8_t* ql = xb;
    const uint8_t* qh = xb + 128;
    alignas(32) int16_t sc16[16];
    const __m256i sc16v = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(xb + 192)));
    _mm256_store_si256((__m256i*)sc16, sc16v);
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m256i hmask = _mm256_set1_epi8(0x30);
    // scale pair (sc[s0], sc[s0+1]) broadcast as 32 bits, then word 0 to the low lane and word 1 to the high lane
    const __m256i pick = _mm256_set_epi8(3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0);
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    D2_UNROLL4
    for (int h = 0; h < 2; ++h) {
        const __m256i a = ld256(ql + 64 * h);          // low nibbles: group 0, high nibbles: group 2
        const __m256i b = ld256(ql + 64 * h + 32);     // low nibbles: group 1, high nibbles: group 3
        const __m256i hb = ld256(qh + 32 * h);         // two high bits for each of the four groups
        const __m256i q0 = _mm256_or_si256(_mm256_and_si256(a, lowmask), _mm256_and_si256(_mm256_slli_epi16(hb, 4), hmask));
        const __m256i q1 = _mm256_or_si256(_mm256_and_si256(b, lowmask), _mm256_and_si256(_mm256_slli_epi16(hb, 2), hmask));
        const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 4), lowmask), _mm256_and_si256(hb, hmask));
        const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 4), lowmask), _mm256_and_si256(_mm256_srli_epi16(hb, 2), hmask));
        const uint8_t* aq = yb + 4 + 128 * h;
        int32_t pr[4];
        std::memcpy(&pr[0], &sc16[8 * h + 0], 4);
        std::memcpy(&pr[1], &sc16[8 * h + 2], 4);
        std::memcpy(&pr[2], &sc16[8 * h + 4], 4);
        std::memcpy(&pr[3], &sc16[8 * h + 6], 4);
        s0 = _mm256_add_epi32(s0, madd_group(q0, ld256(aq), _mm256_shuffle_epi8(_mm256_set1_epi32(pr[0]), pick)));
        s1 = _mm256_add_epi32(s1, madd_group(q1, ld256(aq + 32), _mm256_shuffle_epi8(_mm256_set1_epi32(pr[1]), pick)));
        s0 = _mm256_add_epi32(s0, madd_group(q2, ld256(aq + 64), _mm256_shuffle_epi8(_mm256_set1_epi32(pr[2]), pick)));
        s1 = _mm256_add_epi32(s1, madd_group(q3, ld256(aq + 96), _mm256_shuffle_epi8(_mm256_set1_epi32(pr[3]), pick)));
    }
    // bias: -32 * sum over sub-block pairs of scale_t * bsums_t, lane t / 2
    const __m256i bias = _mm256_madd_epi16(ld256(yb + 260), sc16v);
    return _mm256_sub_epi32(_mm256_add_epi32(s0, s1), _mm256_slli_epi32(bias, 5));
}

// ============================================================================================================================================
// IQ4_XS x Q8_K : 136-byte blocks: d half, scales_h u16, scales_l[4], qs[128]
// ============================================================================================================================================
// the eight group scales (ls - 32) as int16
inline __m128i iq4_xs_scales(const uint8_t* xb) {
    const __m256i lo = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)ld32(xb + 4)), _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28)), _mm256_set1_epi32(15));
    const __m256i hi = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int)ld16(xb + 2)), _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14)),
                                                          _mm256_set1_epi32(3)), 4);
    const __m256i v = _mm256_sub_epi32(_mm256_or_si256(lo, hi), _mm256_set1_epi32(32));
    return _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
}

inline __m256i iq4_group(__m256i kv, const uint8_t* ay, __m256i scale16) {
    const __m256i ax = _mm256_sign_epi8(kv, kv);
    const __m256i sy = _mm256_sign_epi8(ld256(ay), kv);
    return madd_group(ax, sy, scale16);
}

inline __m256i iq4_xs_lanes(const uint8_t* xb, const uint8_t* aq) {
    const __m256i table = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)kvalues_iq4nl));
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    alignas(16) int16_t ls[8];
    _mm_store_si128((__m128i*)ls, iq4_xs_scales(xb));
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    D2_UNROLL4
    for (int k = 0; k < 4; ++k) {   // two groups per step: groups 2k and 2k + 1 share one 32-byte load
        const __m256i raw = ld256(xb + 8 + 32 * k);
        const __m256i lo = _mm256_shuffle_epi8(table, _mm256_and_si256(raw, lowmask));                     // low nibbles: elements 0..15 of groups 2k | 2k+1
        const __m256i hi = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(raw, 4), lowmask)); // high nibbles: elements 16..31
        const __m256i kv0 = _mm256_permute2x128_si256(lo, hi, 0x20);   // group 2k
        const __m256i kv1 = _mm256_permute2x128_si256(lo, hi, 0x31);   // group 2k + 1
        s0 = _mm256_add_epi32(s0, iq4_group(kv0, aq + 64 * k, _mm256_set1_epi16(ls[2 * k])));
        s1 = _mm256_add_epi32(s1, iq4_group(kv1, aq + 64 * k + 32, _mm256_set1_epi16(ls[2 * k + 1])));
    }
    return _mm256_add_epi32(s0, s1);
}

}  // namespace d2_

// ============================================================================================================================================
// the kernels
// ============================================================================================================================================
void dot_q8_0_q8_0_opt(int n, float* MAYA_QWEN_RESTRICT s, const void* MAYA_QWEN_RESTRICT vx, const void* MAYA_QWEN_RESTRICT vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 32;
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = x + (size_t)i * 34;
        const uint8_t* yb = y + (size_t)i * 34;
        const float D = h2f(d2_::ld16(xb)) * h2f(d2_::ld16(yb));
        acc = d2_::acc_step(acc, D, d2_::q8_0_lanes(xb, yb));
    }
    *s = d2_::tree8(acc);
}

void dot_q8_0_q8_0_x4_avx2(int n, float out[4], const void* MAYA_QWEN_RESTRICT w_base, size_t row_bytes, const void* MAYA_QWEN_RESTRICT a) {
    const uint8_t* y = (const uint8_t*)a;
    const uint8_t* w0 = (const uint8_t*)w_base;
    const int nb = n / 32;
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* yb = y + (size_t)i * 34;
        const float dy = h2f(d2_::ld16(yb));
        D2_UNROLL4
        for (int r = 0; r < 4; ++r) {
            const uint8_t* xb = w0 + r * row_bytes + (size_t)i * 34;
            acc[r] = d2_::acc_step(acc[r], h2f(d2_::ld16(xb)) * dy, d2_::q8_0_lanes(xb, yb));
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = d2_::tree8(acc[r]);
}

namespace d2_ {
// one Q4_K block of one row against the activation block: float accumulators updated
inline void q4_K_block(const uint8_t* xb, const uint8_t* yb, __m256& acc, __m256& accm) {
    const float da = ldf(yb);
    alignas(32) uint32_t sc[8];
    const __m256i m = unpack_scales_mins(xb + 4, sc);
    acc = acc_step(acc, h2f(ld16(xb)) * da, q4_K_lanes(xb + 16, sc, yb + 4));
#ifndef D2_NO_MIN
    const float dm = h2f(ld16(xb + 2)) * da;
    accm = _mm256_fmadd_ps(_mm256_set1_ps(dm), _mm256_cvtepi32_ps(min_lanes4(m, yb + 260)), accm);
#endif
}
}  // namespace d2_

void dot_q4_K_q8_K_opt(int n, float* MAYA_QWEN_RESTRICT s, const void* MAYA_QWEN_RESTRICT vx, const void* MAYA_QWEN_RESTRICT vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 256;
    __m256 acc = _mm256_setzero_ps();
    __m256 accm = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        d2_::prefetch2(x + (size_t)(i + 3) * 144);
        d2_::q4_K_block(x + (size_t)i * 144, y + (size_t)i * 292, acc, accm);
    }
    *s = d2_::tree8(acc) - d2_::tree4_even(accm);
}

void dot_q4_K_q8_K_x4_avx2(int n, float out[4], const void* MAYA_QWEN_RESTRICT w_base, size_t row_bytes, const void* MAYA_QWEN_RESTRICT a) {
    const uint8_t* y = (const uint8_t*)a;
    const uint8_t* w0 = (const uint8_t*)w_base;
    const int nb = n / 256;
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    __m256 accm[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* yb = y + (size_t)i * 292;
        D2_UNROLL4
        for (int r = 0; r < 4; ++r) {
            d2_::prefetch2(w0 + r * row_bytes + (size_t)(i + 2) * 144);
            d2_::q4_K_block(w0 + r * row_bytes + (size_t)i * 144, yb, acc[r], accm[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = d2_::tree8(acc[r]) - d2_::tree4_even(accm[r]);
}

void dot_q5_K_q8_K_opt(int n, float* MAYA_QWEN_RESTRICT s, const void* MAYA_QWEN_RESTRICT vx, const void* MAYA_QWEN_RESTRICT vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 256;
    __m256 acc = _mm256_setzero_ps();
    float accm = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = x + (size_t)i * 176;
        const uint8_t* yb = y + (size_t)i * 292;
        d2_::prefetch2(xb + 3 * 176);
        const float da = d2_::ldf(yb);
        alignas(32) uint32_t sc[8];
        const __m256i m = d2_::unpack_scales_mins(xb + 4, sc);
        acc = d2_::acc_step(acc, h2f(d2_::ld16(xb)) * da, d2_::q5_K_lanes(xb + 16, xb + 48, sc, yb + 4));
        // the min part of Q5_K is one integer per block: sum_j m_j * (bsums[2j] + bsums[2j+1])
        const __m256i p = d2_::min_products(m, yb + 260);
        const __m128i v4 = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
        const __m128i v2 = _mm_add_epi32(v4, _mm_shuffle_epi32(v4, 0x4e));
        const int mtot = _mm_cvtsi128_si32(_mm_add_epi32(v2, _mm_shuffle_epi32(v2, 0xb1)));
        // plain C arithmetic on purpose: the plain kernel's scalar tail contracts into an fma exactly where the translation unit's flags allow it
        // (GCC / Clang here, not MSVC), and this must follow the same flags
        const float dm = h2f(d2_::ld16(xb + 2)) * da;
        accm = accm + dm * (float)mtot;
    }
    *s = d2_::tree8(acc) - accm;
}

void dot_q6_K_q8_K_opt(int n, float* MAYA_QWEN_RESTRICT s, const void* MAYA_QWEN_RESTRICT vx, const void* MAYA_QWEN_RESTRICT vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 256;
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = x + (size_t)i * 210;
        const uint8_t* yb = y + (size_t)i * 292;
        d2_::prefetch2(xb + 3 * 210);
        acc = d2_::acc_step(acc, h2f(d2_::ld16(xb + 208)) * d2_::ldf(yb), d2_::q6_K_lanes(xb, yb));
    }
    *s = d2_::tree8(acc);
}

void dot_iq4_xs_q8_K_opt(int n, float* MAYA_QWEN_RESTRICT s, const void* MAYA_QWEN_RESTRICT vx, const void* MAYA_QWEN_RESTRICT vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 256;
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = x + (size_t)i * 136;
        const uint8_t* yb = y + (size_t)i * 292;
        d2_::prefetch2(xb + 3 * 136);
        acc = d2_::acc_step(acc, h2f(d2_::ld16(xb)) * d2_::ldf(yb), d2_::iq4_xs_lanes(xb, yb + 4));
    }
    *s = d2_::tree8(acc);
}

void dot_iq4_xs_q8_K_x4_avx2(int n, float out[4], const void* MAYA_QWEN_RESTRICT w_base, size_t row_bytes, const void* MAYA_QWEN_RESTRICT a) {
    const uint8_t* y = (const uint8_t*)a;
    const uint8_t* w0 = (const uint8_t*)w_base;
    const int nb = n / 256;
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* yb = y + (size_t)i * 292;
        const float da = d2_::ldf(yb);
        D2_UNROLL4
        for (int r = 0; r < 4; ++r) {
            const uint8_t* xb = w0 + r * row_bytes + (size_t)i * 136;
            d2_::prefetch2(xb + 2 * 136);
            acc[r] = d2_::acc_step(acc[r], h2f(d2_::ld16(xb)) * da, d2_::iq4_xs_lanes(xb, yb + 4));
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = d2_::tree8(acc[r]);
}

// ============================================================================================================================================
// IQ3_XXS x Q8_K : 98-byte blocks: d half, 64 grid indices, 8 x uint32 (four 7-bit sign indices + a 4-bit scale)
// ============================================================================================================================================
void dot_iq3_xxs_q8_K_opt(int n, float* MAYA_QWEN_RESTRICT s, const void* MAYA_QWEN_RESTRICT vx, const void* MAYA_QWEN_RESTRICT vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 256;
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = x + (size_t)i * 98;
        const uint8_t* yb = y + (size_t)i * 292;
        d2_::prefetch2(xb + 3 * 98);
        __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
        D2_UNROLL8
        for (int g = 0; g < 8; ++g) {
            const uint32_t wg = d2_::ld32(xb + 66 + 4 * g);
            const uint8_t* ip = xb + 2 + 8 * g;   // 8 grid points of 4 values (value k of a point in byte k of the 32-bit table entry)
            const __m128i g0 = _mm_set_epi32((int)iq3xxs_grid[ip[3]], (int)iq3xxs_grid[ip[2]], (int)iq3xxs_grid[ip[1]], (int)iq3xxs_grid[ip[0]]);
            const __m128i g1 = _mm_set_epi32((int)iq3xxs_grid[ip[7]], (int)iq3xxs_grid[ip[6]], (int)iq3xxs_grid[ip[5]], (int)iq3xxs_grid[ip[4]]);
            const __m256i grid = _mm256_set_m128i(g1, g0);
            // the signs of the four runs of 8 elements: ksigns64 spreads a sign byte to 8 bytes of 00 / ff
            const __m256i neg = _mm256_set_epi64x((long long)ksigns64[(wg >> 21) & 127], (long long)ksigns64[(wg >> 14) & 127],
                                                  (long long)ksigns64[(wg >> 7) & 127], (long long)ksigns64[wg & 127]);
            const __m256i sy = _mm256_sub_epi8(_mm256_xor_si256(d2_::ld256(yb + 4 + 32 * g), neg), neg);   // -y where neg (a y of -128 wraps)
            const __m256i t = d2_::madd_group(grid, sy, _mm256_set1_epi16((short)(2 * (wg >> 28) + 1)));
            if (g & 1) s1 = _mm256_add_epi32(s1, t); else s0 = _mm256_add_epi32(s0, t);
        }
        acc = d2_::acc_step(acc, h2f(d2_::ld16(xb)) * d2_::ldf(yb) * 0.25f, _mm256_add_epi32(s0, s1));
    }
    *s = d2_::tree8(acc);
}

}  // namespace avx2

namespace {

#define ENTRY(W, A, N) {avx2::dot_##N, Type::W, Type::A, Arith::Avx2, Isa::Avx2, "avx2_" #N}
#define ENTRY_OPT(W, A, N) {avx2::dot_##N##_opt, Type::W, Type::A, Arith::Avx2, Isa::Avx2, "avx2_" #N}
#define ENTRY_X4(W, A, N) {avx2::dot_##N##_x4_avx2, Type::W, Type::A, Arith::Avx2, Isa::Avx2, "avx2_" #N "_x4"}

const DotKernel kTable[] = {
    ENTRY(Q4_0, Q8_0, q4_0_q8_0),
    ENTRY(Q4_1, Q8_1, q4_1_q8_1),
    ENTRY(Q5_0, Q8_0, q5_0_q8_0),
    ENTRY(Q5_1, Q8_1, q5_1_q8_1),
    ENTRY(Q8_0, Q8_0, q8_0_q8_0),   // the plain kernel: the optimised one measures at the same latency floor (measured), so no slowdown risk
    ENTRY(IQ4_NL, Q8_0, iq4_nl_q8_0),
    ENTRY(MXFP4, Q8_0, mxfp4_q8_0),
    ENTRY(NVFP4, Q8_0, nvfp4_q8_0),
    ENTRY(Q2_K, Q8_K, q2_K_q8_K),
    ENTRY(Q3_K, Q8_K, q3_K_q8_K),
    ENTRY_OPT(Q4_K, Q8_K, q4_K_q8_K),
    ENTRY_OPT(Q5_K, Q8_K, q5_K_q8_K),
    ENTRY_OPT(Q6_K, Q8_K, q6_K_q8_K),
    ENTRY(IQ1_S, Q8_K, iq1_s_q8_K),
    ENTRY(IQ1_M, Q8_K, iq1_m_q8_K),
    ENTRY(IQ2_XXS, Q8_K, iq2_xxs_q8_K),
    ENTRY(IQ2_XS, Q8_K, iq2_xs_q8_K),
    ENTRY(IQ2_S, Q8_K, iq2_s_q8_K),
    ENTRY_OPT(IQ3_XXS, Q8_K, iq3_xxs_q8_K),
    ENTRY(IQ3_S, Q8_K, iq3_s_q8_K),
    ENTRY_OPT(IQ4_XS, Q8_K, iq4_xs_q8_K),
    {generic::dot_q2_0_q8_0_generic, Type::Q2_0, Type::Q8_0, Arith::Avx2, Isa::Scalar, "avx2_q2_0_generic"},
};

const DotX4Kernel kX4Table[] = {
    ENTRY_X4(Q8_0, Q8_0, q8_0_q8_0),
    ENTRY_X4(Q4_K, Q8_K, q4_K_q8_K),
    ENTRY_X4(IQ4_XS, Q8_K, iq4_xs_q8_K),
};

#undef ENTRY
#undef ENTRY_OPT
#undef ENTRY_X4

}  // namespace

DotTable avx2_dot_table() noexcept { return {kTable, (int)(sizeof kTable / sizeof kTable[0])}; }
DotX4Table avx2_dot_x4_table() noexcept { return {kX4Table, (int)(sizeof kX4Table / sizeof kX4Table[0])}; }

}  // namespace strata::quant
