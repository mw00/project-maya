// kq_dots_avx2.cpp - see kq_dots_avx2.hpp.  Written from FORMAT-SPEC (Q4_K, Q5_1, Q8_0, Q8_K, Q8_1 layouts) and the float composition measured on the
// single-token Avx2 dots of the quant layer (tests/clean_p2/probe_*.cpp, model_*.cpp):
//   * the integer part of a block is exact, in 8 int32 lanes (lane l = elements 4l .. 4l+3 of each 32-element group, scales applied inside the lane);
//   * acc[l] += fma(D, float(lane l)) per block with D = float(d_w) * d_a, blocks in order; the 8 lanes are added as ((l0+l4)+(l2+l6)) + ((l1+l5)+(l3+l7));
//   * Q4_K: min lanes (sub-block pairs) accumulated the same way with dm = float(dmin) * d_a, and the result is the sum minus their tree (k0+k2)+(k1+k3);
//   * Q5_1: the min part sum_b m_w * s_a (sequential float), added to the lane sum; Q8_0: the sign of a weight moves onto the activation (-128 wraps).
#include "kq_dots_avx2.hpp"

#include <immintrin.h>

#include <cstdint>
#include <cstring>

namespace maya::qwen::kernels::cpu::kqd {

static_assert(sizeof(block_q4_K) == 144 && sizeof(block_q5_1) == 24 && sizeof(block_q8_0) == 34 && sizeof(block_q8_K) == 292 && sizeof(block_q8_1) == 36,
              "block layouts of the format spec");

namespace {

#if defined(_MSC_VER)
inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h))); }
#else
inline float h2f(uint16_t h) { return _cvtsh_ss(h); }
#endif

inline uint32_t ld32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t ld16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
inline float ldf(const uint8_t* p) { float v; std::memcpy(&v, p, 4); return v; }
inline __m256i ld256(const uint8_t* p) { return _mm256_loadu_si256((const __m256i*)p); }

inline float tree8(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 b = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 1)));
}
// the four min lanes sit in the even lanes: (k0 + k2) + (k1 + k3)
inline float tree4_even(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_movehl_ps(a, a)));
}
inline __m256i madd_group(__m256i u8, __m256i s8, __m256i scale16) { return _mm256_madd_epi16(_mm256_maddubs_epi16(u8, s8), scale16); }
inline __m256 acc_step(__m256 acc, float D, __m256i lanes) { return _mm256_fmadd_ps(_mm256_set1_ps(D), _mm256_cvtepi32_ps(lanes), acc); }

}  // namespace

// ============================================================================================================================================
// Q4_K x Q8_K
// ============================================================================================================================================
void q4k_dot(const block_q4_K* x, int nb, const void* const* act, int nt, float* res) {
    const uint8_t* xr = (const uint8_t*)x;
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    __m256 acc[8], accm[8];
    for (int t = 0; t < nt; ++t) acc[t] = accm[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 144;
        // 6-bit scales and mins (12 bytes): sc32[j] = scale j in both halves of a 32-bit word, mm = the mins as 32-bit words
        const uint32_t u0 = ld32(xb + 4), u1 = ld32(xb + 8), u2 = ld32(xb + 12);
        const uint32_t sc_lo = u0 & 0x3f3f3f3fu, m_lo = u1 & 0x3f3f3f3fu;
        const uint32_t sc_hi = (u2 & 0x0f0f0f0fu) | (((u0 >> 6) & 0x03030303u) << 4);
        const uint32_t m_hi = ((u2 >> 4) & 0x0f0f0f0fu) | (((u1 >> 6) & 0x03030303u) << 4);
        const __m256i scd = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)((uint64_t)sc_lo | ((uint64_t)sc_hi << 32))));
        alignas(32) uint32_t sc32[8];
        _mm256_store_si256((__m256i*)sc32, _mm256_or_si256(scd, _mm256_slli_epi32(scd, 16)));
        const __m256i mm = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)((uint64_t)m_lo | ((uint64_t)m_hi << 32))));
        // the weights' nibbles, unpacked once for all tokens: sub-block 2g from the low and 2g + 1 from the high nibbles of qs[32g .. 32g+31]
        __m256i w[8];
        for (int g = 0; g < 4; ++g) {
            const __m256i q = ld256(xb + 16 + 32 * g);
            w[2 * g] = _mm256_and_si256(q, lowmask);
            w[2 * g + 1] = _mm256_and_si256(_mm256_srli_epi16(q, 4), lowmask);
        }
        const float dw = h2f(ld16(xb)), dmin = h2f(ld16(xb + 2));
        for (int t = 0; t < nt; ++t) {
            const uint8_t* yb = (const uint8_t*)act[t] + (size_t)i * 292;
            const float da = ldf(yb);
            __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
            for (int g = 0; g < 4; ++g) {
                s0 = _mm256_add_epi32(s0, madd_group(w[2 * g], ld256(yb + 4 + 64 * g), _mm256_set1_epi32((int)sc32[2 * g])));
                s1 = _mm256_add_epi32(s1, madd_group(w[2 * g + 1], ld256(yb + 4 + 64 * g + 32), _mm256_set1_epi32((int)sc32[2 * g + 1])));
            }
            acc[t] = acc_step(acc[t], dw * da, _mm256_add_epi32(s0, s1));
            // min lanes: m_j * (bsums[2j] + bsums[2j+1]) with the pair added as 16-bit integers; lane k = j = 2k and 2k + 1 added
            const __m256i bs = ld256(yb + 260);
            const __m256i p = _mm256_madd_epi16(_mm256_add_epi16(bs, _mm256_srli_epi32(bs, 16)), mm);
            const __m256i v = _mm256_add_epi32(p, _mm256_srli_epi64(p, 32));
            accm[t] = _mm256_fmadd_ps(_mm256_set1_ps(dmin * da), _mm256_cvtepi32_ps(v), accm[t]);
        }
    }
    for (int t = 0; t < nt; ++t) res[t] = tree8(acc[t]) - tree4_even(accm[t]);
}

// ============================================================================================================================================
// Q5_1 x Q8_1 : 24-byte weight blocks (d, m, qh[4], qs[16]) against 36-byte activation blocks (d, s, qs[32])
// ============================================================================================================================================
void q5_1_dot_nt(const block_q5_1* x, int nb, const void* const* act, int nt, float* res) {
    const uint8_t* xr = (const uint8_t*)x;
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m256i bitsel = _mm256_set1_epi64x((long long)0x8040201008040201ull);   // bit (k mod 8) in byte k
    const __m256i pick = _mm256_set_epi64x(0x0303030303030303ll, 0x0202020202020202ll, 0x0101010101010101ll, 0x0000000000000000ll);   // byte k of the 32-bit mask -> element k
    const __m256i ones = _mm256_set1_epi16(1);
    // the mask expansion needs, per element e, byte e / 8 of qh: lane 0 (elements 0..15) uses qh bytes 0, 1 and lane 1 (elements 16..31) bytes 2, 3
    const __m256i sel = _mm256_set_epi8(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    (void)pick;
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int n = (nt - t0) < 4 ? (nt - t0) : 4;
        __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
        float summs[4] = {0.f, 0.f, 0.f, 0.f};
        for (int i = 0; i < nb; ++i) {
            const uint8_t* xb = xr + (size_t)i * 24;
            // element e (0..31): nibble of qs[e % 16] (low for e < 16, high otherwise) plus 16 * bit e of qh
            const __m128i raw = _mm_loadu_si128((const __m128i*)(xb + 8));
            const __m256i nib = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), lowmask);
            const __m256i bits = _mm256_shuffle_epi8(_mm256_set1_epi32((int)ld32(xb + 4)), sel);
            const __m256i fifth = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(bits, bitsel), bitsel), _mm256_set1_epi8(0x10));
            const __m256i q5 = _mm256_or_si256(nib, fifth);
            const float dw = h2f(ld16(xb)), mw = h2f(ld16(xb + 2));
            for (int t = 0; t < n; ++t) {
                const uint8_t* yb = (const uint8_t*)act[t0 + t] + (size_t)i * 36;
                const __m256i lanes = _mm256_madd_epi16(_mm256_maddubs_epi16(q5, ld256(yb + 4)), ones);
                acc[t] = acc_step(acc[t], dw * h2f(ld16(yb)), lanes);
                summs[t] += mw * h2f(ld16(yb + 2));
            }
        }
        for (int t = 0; t < n; ++t) res[t0 + t] = tree8(acc[t]) + summs[t];
    }
}

// ============================================================================================================================================
// Q8_0 x Q8_0
// ============================================================================================================================================
void q8_0_dot_nt(const block_q8_0* x, int nb, const void* const* act, int nt, float* res) {
    const uint8_t* xr = (const uint8_t*)x;
    const __m256i ones = _mm256_set1_epi16(1);
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int n = (nt - t0) < 4 ? (nt - t0) : 4;
        __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
        for (int i = 0; i < nb; ++i) {
            const uint8_t* xb = xr + (size_t)i * 34;
            const __m256i w = ld256(xb + 2);
            const __m256i aw = _mm256_sign_epi8(w, w);          // |w| (128 for -128, read as unsigned)
            const float dw = h2f(ld16(xb));
            for (int t = 0; t < n; ++t) {
                const uint8_t* yb = (const uint8_t*)act[t0 + t] + (size_t)i * 34;
                const __m256i sy = _mm256_sign_epi8(ld256(yb + 2), w);   // y with the sign of w (-128 under a negative w wraps)
                acc[t] = acc_step(acc[t], dw * h2f(ld16(yb)), _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sy), ones));
            }
        }
        for (int t = 0; t < n; ++t) res[t0 + t] = tree8(acc[t]);
    }
}

}  // namespace strata::kernels::cpu::kqd
