// src/kernels/cpu/iq_avx1.cpp - the CPU expert lane's IQ2_XXS / IQ3_XXS / IQ3_S / IQ2_S / IQ4_XS / Q4_K / Q5_K rows in
// 128-bit lanes for a CPU with AVX but not AVX2 (Sandy / Ivy Bridge), several tokens at once.  See
// include/maya/kernels/cpu/iq_avx1.hpp.
//
// Each function mirrors ggml-cpu's __AVX__ dot of its type (ggml-cpu/arch/x86/quants.c) operand for operand - which
// 16 values make up which int32 lane, which bytes pair up in a maddubs, which scale a madd takes - and moves what does
// not depend on the token (the grid lookups and sign masks, the nibble and high-bit decode, the scales) out of the
// token loop.  Integer sums only change their order (exact); the float steps are ggml's, in ggml's order.  The IQ2 /
// IQ3 decode follows src/ds4/ds4_iq_cpu.cpp's iq_rows_avx1 (DeepSeek's lane on the same CPUs), with IQ3_S's 9-bit and
// IQ2_S's 10-bit grid indices built in vectors (a table of the high bits OR-ed onto the zero-extended low bytes; built
// in scalar registers they were most of an IQ3_S row's time at one token) and the explicit sign bits spread by pshufb.
//
// Compiled with -mavx -msse4.1 -mssse3 -mf16c and no FP contraction (CMakeLists.txt); nothing here runs before the
// caller has asked cpu_avx1_ok(), and the tables are constant-initialized (no constructor runs at startup).  F16C (the
// block scales' VCVTPH2PS) only in the instances picked where CPUID has it; Sandy Bridge takes the others (h2f_sw).
#include "maya/kernels/cpu/iq_avx1.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <atomic>
#include <cstring>

#include <immintrin.h>
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#else
#include <cpuid.h>
#endif

namespace maya::kernels::cpu {
namespace {

inline float h2f_sw(uint16_t h) {   // F16 -> F32 exactly, without F16C (Sandy Bridge; VCVTPH2PS gives the same value)
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    uint32_t b;
    if (e == 0) {
        const float f = (float) m * 5.9604644775390625e-8f;   // m 2^-24 (exact)
        std::memcpy(&b, &f, 4);
        b |= s;
    } else if (e == 31) {
        b = s | 0x7f800000u | (m << 13);
    } else {
        b = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &b, 4);
    return f;
}
// a block's F16 scale: VCVTPH2PS where the CPU has F16C (Ivy Bridge on), else h2f_sw - the same value either way
template <bool F16C>
inline float h2f(uint16_t h) {
    if constexpr (F16C) return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));   // (VCVTPH2PS: MSVC lacks _cvtsh_ss)
    else return h2f_sw(h);
}
inline uint16_t u16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

// ggml's hsum_float_8 (AVX): the same additions in the same order
inline float hsum8(__m256 x) {
    __m128 r = _mm256_extractf128_ps(x, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

// acc + d x the block's eight int32 lanes (lo: 0-3, hi: 4-7), as ggml: _mm256_add_ps(_mm256_mul_ps(d, lanes), acc)
inline __m256 block_acc(__m256 acc, float d, __m128i lo, __m128i hi) {
    const __m256 lanes = _mm256_cvtepi32_ps(_mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1));
    return _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(d), lanes), acc);
}

// IQ3_S's signs: a chunk pair's eight sign bytes -> four vectors of 16 bytes, -1 (bit set) / +1, for _mm_sign_epi8 -
// the same bytes as ggml's (q8 ^ s) - s with its cmpeq masks (both negate by two's complement, -128 staying -128).
// Vector v: sign bytes 2 v (values 0-7 of its 16) and 2 v + 1 (values 8-15) spread by pshufb, bit j % 8 of each.
struct SpreadTab {
    alignas(16) uint8_t v[4][16]{};
    constexpr SpreadTab() {
        for (unsigned k = 0; k < 4; ++k)
            for (unsigned j = 0; j < 16; ++j) v[k][j] = (uint8_t) (2 * k + j / 8);
    }
};
constexpr SpreadTab kSpread;

inline __m128i sg16(__m128i bytes, int v) {   // sign vector v of the pair whose sign bytes are `bytes` (low 8)
    const __m128i bitsel = _mm_set1_epi64x((long long) 0x8040201008040201ull);
    const __m128i m = _mm_shuffle_epi8(bytes, _mm_load_si128((const __m128i*) kSpread.v[v]));
    return _mm_or_si128(_mm_cmpeq_epi8(_mm_and_si128(m, bitsel), bitsel), _mm_set1_epi8(1));
}

// eight int16 lanes of 2 c + 1 (IQ3_S's chunk scale c, 0-15), from a table instead of a broadcast
struct ScTab {
    alignas(16) int16_t v[16][8]{};
    constexpr ScTab() {
        for (unsigned c = 0; c < 16; ++c)
            for (unsigned l = 0; l < 8; ++l) v[c][l] = (int16_t) (2 * c + 1);
    }
};
constexpr ScTab kSc;
inline __m128i grid4(const uint32_t* g, unsigned a, unsigned b, unsigned c, unsigned d) {   // g[a] g[b] g[c] g[d]
    return _mm_set_epi32((int) g[d], (int) g[c], (int) g[b], (int) g[a]);
}

// IQ3_S's ninth index bits: entry h = eight uint16 lanes, lane k (bit k of h) << 8 - OR-ed onto eight zero-extended qs
// bytes this gives a chunk's eight 9-bit grid indices in one vector (built in scalar registers they cost about 100
// instructions a chunk pair, most of the row's time at one token)
struct HiTab {
    alignas(16) uint16_t v[256][8]{};
    constexpr HiTab() {
        for (unsigned h = 0; h < 256; ++h)
            for (unsigned k = 0; k < 8; ++k) v[h][k] = (uint16_t) (((h >> k) & 1u) << 8);
    }
};
constexpr HiTab kHi;

// ---- IQ3_S (ggml_vec_dot_iq3_s_q8_K, __AVX__): per chunk pair ib, ib + 1 the grid entries of the 9-bit indices
// qs | (a bit of qh) << 8, the explicit signs on the activations, maddubs(grid, signed q8), madd by 2 ls + 1; lanes 0-3
// the chunks' values 0-15, 4-7 their values 16-31; per block acc + (d_x d_y) lanes
template <int NT, bool F16C>
void rows_iq3s(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        __m256 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t) i * sizeof(block_iq3_s);
            const uint8_t* qs = blk + offsetof(block_iq3_s, qs);
            const uint8_t* qh = blk + offsetof(block_iq3_s, qh);
            const uint8_t* sg = blk + offsetof(block_iq3_s, signs);
            const uint8_t* sc = blk + offsetof(block_iq3_s, scales);
            __m128i sl[NT], sh[NT];
            for (int t = 0; t < NT; ++t) sl[t] = sh[t] = _mm_setzero_si128();
            alignas(16) uint16_t idx[QK_K / 4];   // (the block's 64 grid indices, eight a chunk)
            for (int ib = 0; ib < QK_K / 32; ib += 2) {
                const __m128i q = _mm_loadu_si128((const __m128i*) (qs + 8 * ib));
                const __m128i lo = _mm_or_si128(_mm_cvtepu8_epi16(q), _mm_load_si128((const __m128i*) kHi.v[qh[ib]]));
                const __m128i hi = _mm_or_si128(_mm_cvtepu8_epi16(_mm_unpackhi_epi64(q, q)),
                                                _mm_load_si128((const __m128i*) kHi.v[qh[ib + 1]]));
                _mm_store_si128((__m128i*) (idx + 8 * ib), lo);
                _mm_store_si128((__m128i*) (idx + 8 * ib + 8), hi);
            }
            for (int ib = 0; ib < QK_K / 32; ib += 2) {
                const uint16_t* ix = idx + 8 * ib;
                const __m128i g1l = grid4(iq3s_grid, ix[0], ix[1], ix[2], ix[3]);
                const __m128i g1h = grid4(iq3s_grid, ix[4], ix[5], ix[6], ix[7]);
                const __m128i g2l = grid4(iq3s_grid, ix[8], ix[9], ix[10], ix[11]);
                const __m128i g2h = grid4(iq3s_grid, ix[12], ix[13], ix[14], ix[15]);
                const __m128i sb = _mm_loadl_epi64((const __m128i*) (sg + 4 * ib));
                const __m128i s1l = sg16(sb, 0), s1h = sg16(sb, 1), s2l = sg16(sb, 2), s2h = sg16(sb, 3);
                const unsigned ls = sc[ib / 2];
                const __m128i c1 = _mm_load_si128((const __m128i*) kSc.v[ls & 0xfu]);
                const __m128i c2 = _mm_load_si128((const __m128i*) kSc.v[ls >> 4]);
                for (int t = 0; t < NT; ++t) {
                    const int8_t* q8 = y[t][i].qs + 32 * ib;
                    const __m128i a0 = _mm_loadu_si128((const __m128i*) q8);
                    const __m128i a1 = _mm_loadu_si128((const __m128i*) (q8 + 16));
                    const __m128i a2 = _mm_loadu_si128((const __m128i*) (q8 + 32));
                    const __m128i a3 = _mm_loadu_si128((const __m128i*) (q8 + 48));
                    const __m128i d1l = _mm_maddubs_epi16(g1l, _mm_sign_epi8(a0, s1l));
                    const __m128i d1h = _mm_maddubs_epi16(g1h, _mm_sign_epi8(a1, s1h));
                    const __m128i d2l = _mm_maddubs_epi16(g2l, _mm_sign_epi8(a2, s2l));
                    const __m128i d2h = _mm_maddubs_epi16(g2h, _mm_sign_epi8(a3, s2h));
                    sl[t] = _mm_add_epi32(sl[t], _mm_add_epi32(_mm_madd_epi16(d1l, c1), _mm_madd_epi16(d2l, c2)));
                    sh[t] = _mm_add_epi32(sh[t], _mm_add_epi32(_mm_madd_epi16(d1h, c1), _mm_madd_epi16(d2h, c2)));
                }
            }
            const float dx = h2f<F16C>(u16(blk));
            for (int t = 0; t < NT; ++t) acc[t] = block_acc(acc[t], dx * y[t][i].d, sl[t], sh[t]);
        }
        for (int t = 0; t < NT; ++t) out[t][r] = hsum8(acc[t]);
    }
}

// ggml's keven_signs_q2xs (ggml-cpu/arch/x86/quants.c) as qwords: entry i the eight bytes -1 / +1 of the 7 bits of i
// and their parity as bit 7 (IQ2_XXS / IQ3_XXS's sign fields)
struct KsTab {
    alignas(16) uint64_t v[128]{};
    constexpr KsTab() {
        for (unsigned i = 0; i < 128; ++i) {
            unsigned par = 0;
            for (unsigned k = 0; k < 7; ++k) par ^= (i >> k) & 1u;
            const unsigned m = i | (par << 7);
            uint64_t q = 0;
            for (unsigned k = 0; k < 8; ++k) q |= (uint64_t) (((m >> k) & 1u) ? 0xFFu : 0x01u) << (8 * k);
            v[i] = q;
        }
    }
};
constexpr KsTab kKs;

// IQ2_S's two high index bits: entry h = four uint16 lanes, lane k ((h >> 2 k) & 3) << 8 (ggml's (qh << 8 - 2 k) & 0x300)
struct Hi2Tab {
    alignas(16) uint64_t v[256]{};
    constexpr Hi2Tab() {
        for (unsigned h = 0; h < 256; ++h) {
            uint64_t q = 0;
            for (unsigned k = 0; k < 4; ++k) q |= (uint64_t) (((h >> (2 * k)) & 3u) << 8) << (16 * k);
            v[h] = q;
        }
    }
};
constexpr Hi2Tab kHi2;

inline __m128i q2(const uint64_t* t, unsigned a, unsigned b) {   // qwords t[a] t[b]
    return _mm_set_epi64x((long long) t[b], (long long) t[a]);
}

// ---- IQ2_XXS (16) / IQ2_S (22) / IQ3_XXS (18) (ggml_vec_dot_iq2_xxs / iq2_s / iq3_xxs_q8_K, __AVX__): per chunk pair
// ib, ib + 1 the chunks' grid entries (IQ2_XXS: eight byte indices a chunk into 8-byte entries; IQ2_S: 10-bit indices,
// built in one vector as IQ3_S's; IQ3_XXS: byte indices into 4-byte entries), their signs (IQ2_XXS / IQ3_XXS: 7-bit
// fields through keven_signs_q2xs; IQ2_S: explicit bits), maddubs(grid, signed q8), madd by 2 s + 1 (IQ2_S: a scale
// for each 16 values); lanes 0-3 the chunks' values 0-15, 4-7 their values 16-31; per block acc + (d_x d_y) lanes;
// the result K hsum_float_8 (K: 0.125, 0.125, 0.25).  The decode is src/ds4/ds4_iq_cpu.cpp's iq_rows_avx1's.
template <int TY, int NT, bool F16C>
void rows_iq2(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0, int r1) {
    static_assert(TY == 16 || TY == 22 || TY == 18, "IQ2_XXS, IQ2_S or IQ3_XXS");
    constexpr float K = TY == 18 ? 0.25f : 0.125f;
    constexpr size_t BB = TY == 16 ? sizeof(block_iq2_xxs) : TY == 22 ? sizeof(block_iq2_s) : sizeof(block_iq3_xxs);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        __m256 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t) i * BB;
            __m128i sl[NT], sh[NT];
            for (int t = 0; t < NT; ++t) sl[t] = sh[t] = _mm_setzero_si128();
            alignas(16) uint16_t idx[QK_K / 8];   // (IQ2_S: the block's 32 grid indices)
            if constexpr (TY == 22) {
                const uint8_t* qs = blk + offsetof(block_iq2_s, qs);
                const uint8_t* qh = blk + offsetof(block_iq2_s, qh);
                for (int ib = 0; ib < QK_K / 32; ib += 2) {
                    const __m128i q = _mm_loadl_epi64((const __m128i*) (qs + 4 * ib));
                    const __m128i hi = _mm_set_epi64x((long long) kHi2.v[qh[ib + 1]], (long long) kHi2.v[qh[ib]]);
                    _mm_store_si128((__m128i*) (idx + 4 * ib), _mm_or_si128(_mm_cvtepu8_epi16(q), hi));
                }
            }
            for (int ib = 0; ib < QK_K / 32; ib += 2) {
                __m128i g1l, g1h, g2l, g2h, s1l, s1h, s2l, s2h, c1l, c1h, c2l, c2h;
                if constexpr (TY == 16) {
                    const uint8_t* q = blk + offsetof(block_iq2_xxs, qs) + 8 * ib;
                    uint32_t a1, b1;
                    std::memcpy(&a1, q + 4, 4);
                    std::memcpy(&b1, q + 12, 4);
                    g1l = q2(iq2xxs_grid, q[0], q[1]);
                    g1h = q2(iq2xxs_grid, q[2], q[3]);
                    g2l = q2(iq2xxs_grid, q[8], q[9]);
                    g2h = q2(iq2xxs_grid, q[10], q[11]);
                    s1l = q2(kKs.v, a1 & 127u, (a1 >> 7) & 127u);
                    s1h = q2(kKs.v, (a1 >> 14) & 127u, (a1 >> 21) & 127u);
                    s2l = q2(kKs.v, b1 & 127u, (b1 >> 7) & 127u);
                    s2h = q2(kKs.v, (b1 >> 14) & 127u, (b1 >> 21) & 127u);
                    c1l = c1h = _mm_load_si128((const __m128i*) kSc.v[a1 >> 28]);
                    c2l = c2h = _mm_load_si128((const __m128i*) kSc.v[b1 >> 28]);
                } else if constexpr (TY == 22) {
                    const uint16_t* ix = idx + 4 * ib;
                    g1l = q2(iq2s_grid, ix[0], ix[1]);
                    g1h = q2(iq2s_grid, ix[2], ix[3]);
                    g2l = q2(iq2s_grid, ix[4], ix[5]);
                    g2h = q2(iq2s_grid, ix[6], ix[7]);
                    const __m128i sb = _mm_loadl_epi64((const __m128i*) (blk + offsetof(block_iq2_s, qs) + QK_K / 8 + 4 * ib));
                    s1l = sg16(sb, 0);
                    s1h = sg16(sb, 1);
                    s2l = sg16(sb, 2);
                    s2h = sg16(sb, 3);
                    const uint8_t* scl = blk + offsetof(block_iq2_s, scales);
                    c1l = _mm_load_si128((const __m128i*) kSc.v[scl[ib] & 0xfu]);
                    c1h = _mm_load_si128((const __m128i*) kSc.v[scl[ib] >> 4]);
                    c2l = _mm_load_si128((const __m128i*) kSc.v[scl[ib + 1] & 0xfu]);
                    c2h = _mm_load_si128((const __m128i*) kSc.v[scl[ib + 1] >> 4]);
                } else {   // IQ3_XXS
                    const uint8_t* q = blk + offsetof(block_iq3_xxs, qs) + 8 * ib;
                    uint32_t a0, a1;
                    std::memcpy(&a0, blk + offsetof(block_iq3_xxs, qs) + QK_K / 4 + 4 * ib, 4);
                    std::memcpy(&a1, blk + offsetof(block_iq3_xxs, qs) + QK_K / 4 + 4 * ib + 4, 4);
                    g1l = grid4(iq3xxs_grid, q[0], q[1], q[2], q[3]);
                    g1h = grid4(iq3xxs_grid, q[4], q[5], q[6], q[7]);
                    g2l = grid4(iq3xxs_grid, q[8], q[9], q[10], q[11]);
                    g2h = grid4(iq3xxs_grid, q[12], q[13], q[14], q[15]);
                    s1l = q2(kKs.v, a0 & 127u, (a0 >> 7) & 127u);
                    s1h = q2(kKs.v, (a0 >> 14) & 127u, (a0 >> 21) & 127u);
                    s2l = q2(kKs.v, a1 & 127u, (a1 >> 7) & 127u);
                    s2h = q2(kKs.v, (a1 >> 14) & 127u, (a1 >> 21) & 127u);
                    c1l = c1h = _mm_load_si128((const __m128i*) kSc.v[a0 >> 28]);
                    c2l = c2h = _mm_load_si128((const __m128i*) kSc.v[a1 >> 28]);
                }
                for (int t = 0; t < NT; ++t) {
                    const int8_t* q8 = y[t][i].qs + 32 * ib;
                    const __m128i d1l = _mm_maddubs_epi16(g1l, _mm_sign_epi8(_mm_loadu_si128((const __m128i*) q8), s1l));
                    const __m128i d1h = _mm_maddubs_epi16(g1h, _mm_sign_epi8(_mm_loadu_si128((const __m128i*) (q8 + 16)), s1h));
                    const __m128i d2l = _mm_maddubs_epi16(g2l, _mm_sign_epi8(_mm_loadu_si128((const __m128i*) (q8 + 32)), s2l));
                    const __m128i d2h = _mm_maddubs_epi16(g2h, _mm_sign_epi8(_mm_loadu_si128((const __m128i*) (q8 + 48)), s2h));
                    sl[t] = _mm_add_epi32(sl[t], _mm_add_epi32(_mm_madd_epi16(d1l, c1l), _mm_madd_epi16(d2l, c2l)));
                    sh[t] = _mm_add_epi32(sh[t], _mm_add_epi32(_mm_madd_epi16(d1h, c1h), _mm_madd_epi16(d2h, c2h)));
                }
            }
            const float dx = h2f<F16C>(u16(blk));
            for (int t = 0; t < NT; ++t) acc[t] = block_acc(acc[t], dx * y[t][i].d, sl[t], sh[t]);
        }
        for (int t = 0; t < NT; ++t) out[t][r] = K * hsum8(acc[t]);
    }
}

// ---- IQ4_XS (ggml_vec_dot_iq4_xs_q8_K, __AVX__): the nibbles through kvalues_iq4nl (pshufb), mul_add_epi8_sse =
// maddubs(|w|, sign(q8, w)), madd by the 6-bit scale - 32; lanes 0-3 the chunks' low nibbles (values 0-15), 4-7 the
// high ones (16-31); per block acc + (d_x d_y) lanes
template <int NT, bool F16C>
void rows_iq4xs(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0, int r1) {
    const __m128i values = _mm_loadu_si128((const __m128i*) kvalues_iq4nl);
    const __m128i m4b = _mm_set1_epi8(0x0f);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        __m256 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t) i * sizeof(block_iq4_xs);
            const uint8_t* qs = blk + offsetof(block_iq4_xs, qs);
            const uint8_t* scl = blk + offsetof(block_iq4_xs, scales_l);
            unsigned shb = u16(blk + offsetof(block_iq4_xs, scales_h));
            __m128i sl[NT], sh[NT];
            for (int t = 0; t < NT; ++t) sl[t] = sh[t] = _mm_setzero_si128();
            for (int ib = 0; ib < QK_K / 32; ib += 2) {
                const __m128i b1 = _mm_loadu_si128((const __m128i*) (qs + 16 * ib));
                const __m128i b2 = _mm_loadu_si128((const __m128i*) (qs + 16 * ib + 16));
                const __m128i w1l = _mm_shuffle_epi8(values, _mm_and_si128(b1, m4b));
                const __m128i w1h = _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(b1, 4), m4b));
                const __m128i w2l = _mm_shuffle_epi8(values, _mm_and_si128(b2, m4b));
                const __m128i w2h = _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(b2, 4), m4b));
                const __m128i a1l = _mm_sign_epi8(w1l, w1l), a1h = _mm_sign_epi8(w1h, w1h);
                const __m128i a2l = _mm_sign_epi8(w2l, w2l), a2h = _mm_sign_epi8(w2h, w2h);
                const int ls1 = (int) ((scl[ib / 2] & 0xfu) | ((shb << 4) & 0x30u)) - 32;
                const int ls2 = (int) ((scl[ib / 2] >> 4) | ((shb << 2) & 0x30u)) - 32;
                shb >>= 4;
                const __m128i c1 = _mm_set1_epi16((short) ls1), c2 = _mm_set1_epi16((short) ls2);
                for (int t = 0; t < NT; ++t) {
                    const int8_t* q8 = y[t][i].qs + 32 * ib;
                    const __m128i q0 = _mm_loadu_si128((const __m128i*) q8);
                    const __m128i q1 = _mm_loadu_si128((const __m128i*) (q8 + 16));
                    const __m128i q2 = _mm_loadu_si128((const __m128i*) (q8 + 32));
                    const __m128i q3 = _mm_loadu_si128((const __m128i*) (q8 + 48));
                    const __m128i p1l = _mm_maddubs_epi16(a1l, _mm_sign_epi8(q0, w1l));
                    const __m128i p1h = _mm_maddubs_epi16(a1h, _mm_sign_epi8(q1, w1h));
                    const __m128i p2l = _mm_maddubs_epi16(a2l, _mm_sign_epi8(q2, w2l));
                    const __m128i p2h = _mm_maddubs_epi16(a2h, _mm_sign_epi8(q3, w2h));
                    sl[t] = _mm_add_epi32(sl[t], _mm_add_epi32(_mm_madd_epi16(p1l, c1), _mm_madd_epi16(p2l, c2)));
                    sh[t] = _mm_add_epi32(sh[t], _mm_add_epi32(_mm_madd_epi16(p1h, c1), _mm_madd_epi16(p2h, c2)));
                }
            }
            const float dx = h2f<F16C>(u16(blk));
            for (int t = 0; t < NT; ++t) acc[t] = block_acc(acc[t], dx * y[t][i].d, sl[t], sh[t]);
        }
        for (int t = 0; t < NT; ++t) out[t][r] = hsum8(acc[t]);
    }
}

// ---- Q4_K / Q5_K (ggml_vec_dot_q4_K_q8_K / _q5_K_q8_K, __AVX__): 64 values a step j - 32 low nibbles (chunk 2 j)
// and 32 high ones (chunk 2 j + 1) of qs bytes 32 j .. 32 j + 31 (Q5_K: each with its bit of qh as 16); maddubs(q, q8),
// madd by the chunk's 6-bit scale; lanes 0-3 from qs bytes 0-15, 4-7 from bytes 16-31; per block acc + (d_y d_x) lanes.
// The min term (-d_y dmin_x) x min_k (bsum_2k + bsum_2k+1) as ggml has it per type: Q5_K sums it to one int a block
// and adds that times dmin to a float (summs), Q4_K keeps four int32 lanes and adds them times dmin to four float lanes
// (acc_m), summed at the end as ggml does; the result hsum_float_8(acc) + the min term

// a qh vector's bit B of every byte as 16 (the byte's 5th bit), as ggml's ((qh & 1 << B) >> B) << 4
template <int B>
inline __m128i hbit(__m128i qh, __m128i m16) {
    if constexpr (B < 4) return _mm_and_si128(_mm_slli_epi16(qh, 4 - B), m16);
    else if constexpr (B == 4) return _mm_and_si128(qh, m16);
    else return _mm_and_si128(_mm_srli_epi16(qh, B - 4), m16);
}

// pshufb masks broadcasting int16 lane k of a vector to all eight lanes
struct Lane16Tab {
    alignas(16) uint8_t v[8][16]{};
    constexpr Lane16Tab() {
        for (unsigned k = 0; k < 8; ++k)
            for (unsigned j = 0; j < 16; ++j) v[k][j] = (uint8_t) (2 * k + (j & 1u));
    }
};
constexpr Lane16Tab kLane16;
inline __m128i lane16(__m128i v, int k) { return _mm_shuffle_epi8(v, _mm_load_si128((const __m128i*) kLane16.v[k])); }

template <int TY, int J, int NT>
inline void kq_step(const uint8_t* qs, __m128i hb0, __m128i hb1, __m128i scales, const block_q8_K* const* y,
                    int i, __m128i* s0, __m128i* s1) {
    const __m128i m4 = _mm_set1_epi8(0xF);
    const __m128i b0 = _mm_loadu_si128((const __m128i*) (qs + 32 * J));
    const __m128i b1 = _mm_loadu_si128((const __m128i*) (qs + 32 * J + 16));
    __m128i l0 = _mm_and_si128(b0, m4), l1 = _mm_and_si128(b1, m4);
    __m128i h0 = _mm_and_si128(_mm_srli_epi16(b0, 4), m4), h1 = _mm_and_si128(_mm_srli_epi16(b1, 4), m4);
    if constexpr (TY == 13) {
        const __m128i m16 = _mm_set1_epi8(0x10);
        l0 = _mm_or_si128(l0, hbit<2 * J>(hb0, m16));
        l1 = _mm_or_si128(l1, hbit<2 * J>(hb1, m16));
        h0 = _mm_or_si128(h0, hbit<2 * J + 1>(hb0, m16));
        h1 = _mm_or_si128(h1, hbit<2 * J + 1>(hb1, m16));
    } else {
        (void) hb0, (void) hb1;
    }
    const __m128i c0 = lane16(scales, 2 * J), c1 = lane16(scales, 2 * J + 1);
    for (int t = 0; t < NT; ++t) {
        const int8_t* q8 = y[t][i].qs + 64 * J;
        const __m128i p0 = _mm_madd_epi16(c0, _mm_maddubs_epi16(l0, _mm_loadu_si128((const __m128i*) q8)));
        const __m128i p1 = _mm_madd_epi16(c0, _mm_maddubs_epi16(l1, _mm_loadu_si128((const __m128i*) (q8 + 16))));
        const __m128i p2 = _mm_madd_epi16(c1, _mm_maddubs_epi16(h0, _mm_loadu_si128((const __m128i*) (q8 + 32))));
        const __m128i p3 = _mm_madd_epi16(c1, _mm_maddubs_epi16(h1, _mm_loadu_si128((const __m128i*) (q8 + 48))));
        s0[t] = _mm_add_epi32(s0[t], _mm_add_epi32(p0, p2));
        s1[t] = _mm_add_epi32(s1[t], _mm_add_epi32(p1, p3));
    }
}

template <int TY, int NT, bool F16C>
void rows_kq(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0, int r1) {
    static_assert(TY == 12 || TY == 13, "Q4_K or Q5_K");
    constexpr size_t BB = TY == 13 ? sizeof(block_q5_K) : sizeof(block_q4_K);
    constexpr size_t QS = TY == 13 ? offsetof(block_q5_K, qs) : offsetof(block_q4_K, qs);
    constexpr uint32_t kmask1 = 0x3f3f3f3f, kmask2 = 0x0f0f0f0f, kmask3 = 0x03030303;
    const __m128i zero = _mm_setzero_si128();
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        __m256 acc[NT];
        float summs[NT];    // (Q5_K's min term)
        __m128 acc_m[NT];   // (Q4_K's)
        for (int t = 0; t < NT; ++t) {
            acc[t] = _mm256_setzero_ps();
            summs[t] = 0.f;
            acc_m[t] = _mm_setzero_ps();
        }
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t) i * BB;
            uint32_t utmp[4];
            std::memcpy(utmp, blk + 4, 12);   // (after d and dmin)
            utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
            const uint32_t uaux = utmp[1] & kmask1;
            utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
            utmp[2] = uaux;
            utmp[0] &= kmask1;
            const __m128i utmps = _mm_set_epi32((int) utmp[3], (int) utmp[2], (int) utmp[1], (int) utmp[0]);
            const __m128i scales = _mm_cvtepu8_epi16(utmps);   // (the eight chunk scales; the mins: bytes 8-15)
            const __m128i mins = _mm_cvtepu8_epi16(_mm_unpackhi_epi64(utmps, utmps));
            const float dx = h2f<F16C>(u16(blk)), mx = h2f<F16C>(u16(blk + 2));
            for (int t = 0; t < NT; ++t) {   // the min term: exact int32 lanes, then ggml's float steps
                const __m128i q8s = _mm_hadd_epi16(_mm_loadu_si128((const __m128i*) &y[t][i].bsums[0]),
                                                   _mm_loadu_si128((const __m128i*) &y[t][i].bsums[8]));
                const __m128i prod = _mm_madd_epi16(mins, q8s);
                const float dmin = -y[t][i].d * mx;
                if constexpr (TY == 13) {
                    const __m128i hs = _mm_hadd_epi32(_mm_hadd_epi32(prod, zero), zero);
                    summs[t] += dmin * (float) _mm_extract_epi32(hs, 0);
                } else {
                    acc_m[t] = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod)), acc_m[t]);
                }
            }
            const uint8_t* qs = blk + QS;
            __m128i hb0 = zero, hb1 = zero;
            if constexpr (TY == 13) {
                const uint8_t* qh = blk + offsetof(block_q5_K, qh);
                hb0 = _mm_loadu_si128((const __m128i*) qh);
                hb1 = _mm_loadu_si128((const __m128i*) (qh + 16));
            }
            __m128i s0[NT], s1[NT];
            for (int t = 0; t < NT; ++t) s0[t] = s1[t] = _mm_setzero_si128();
            kq_step<TY, 0, NT>(qs, hb0, hb1, scales, y, i, s0, s1);
            kq_step<TY, 1, NT>(qs, hb0, hb1, scales, y, i, s0, s1);
            kq_step<TY, 2, NT>(qs, hb0, hb1, scales, y, i, s0, s1);
            kq_step<TY, 3, NT>(qs, hb0, hb1, scales, y, i, s0, s1);
            for (int t = 0; t < NT; ++t) acc[t] = block_acc(acc[t], y[t][i].d * dx, s0[t], s1[t]);
        }
        for (int t = 0; t < NT; ++t) {
            if constexpr (TY == 13) {
                out[t][r] = hsum8(acc[t]) + summs[t];
            } else {
                __m128 m = _mm_add_ps(acc_m[t], _mm_movehl_ps(acc_m[t], acc_m[t]));
                m = _mm_add_ss(m, _mm_movehdup_ps(m));
                out[t][r] = hsum8(acc[t]) + _mm_cvtss_f32(m);
            }
        }
    }
}

template <int NT, bool F16C>
void rows_nt(int type, const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0,
             int r1) {
    switch (type) {
        case 16: rows_iq2<16, NT, F16C>(w, rb, nb, y, out, r0, r1); break;
        case 18: rows_iq2<18, NT, F16C>(w, rb, nb, y, out, r0, r1); break;
        case 22: rows_iq2<22, NT, F16C>(w, rb, nb, y, out, r0, r1); break;
        case 21: rows_iq3s<NT, F16C>(w, rb, nb, y, out, r0, r1); break;
        case 23: rows_iq4xs<NT, F16C>(w, rb, nb, y, out, r0, r1); break;
        case 12: rows_kq<12, NT, F16C>(w, rb, nb, y, out, r0, r1); break;
        case 13: rows_kq<13, NT, F16C>(w, rb, nb, y, out, r0, r1); break;
        default: break;
    }
}

template <bool F16C>
void rows_any(int type, const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int c,
              int r0, int r1) {
    switch (c) {
        case 1: rows_nt<1, F16C>(type, w, rb, nb, y, out, r0, r1); break;
        case 2: rows_nt<2, F16C>(type, w, rb, nb, y, out, r0, r1); break;
        case 3: rows_nt<3, F16C>(type, w, rb, nb, y, out, r0, r1); break;
        default: rows_nt<4, F16C>(type, w, rb, nb, y, out, r0, r1); break;
    }
}

bool cpu_f16c() {   // CPUID leaf 1, ECX bit 29
    unsigned a = 0, b = 0, c = 0, d = 0;
#if defined(_MSC_VER) && !defined(__clang__)
    int x[4];
    __cpuidex(x, 1, 0);
    c = (unsigned) x[2];
    (void) a, (void) b, (void) d;
#else
    __cpuid_count(1, 0, a, b, c, d);
#endif
    return ((c >> 29) & 1u) != 0;
}
std::atomic<int> g_f16c_set{-1};   // (iq128_set_f16c: -1 = the CPU's, 0 = off, 1 = on; constant-initialized - no code
                                   //  of this AVX-compiled file runs before the caller's cpu_avx1_ok())

}  // namespace

void iq128_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                float* const* out, int r0, int r1) {
    if (!iq128_supported(ggml_type) || r1 <= r0) return;
    const int nb = n / QK_K;
    static const bool hw_f16c = cpu_f16c();
    const int set = g_f16c_set.load(std::memory_order_relaxed);
    const bool f16c = hw_f16c && set != 0;
    for (int t0 = 0; t0 < nt; t0 += 4) {   // (four tokens a pass: their accumulators stay in registers)
        const block_q8_K* y[4];
        float* o[4];
        const int c = nt - t0 < 4 ? nt - t0 : 4;
        for (int t = 0; t < c; ++t) {
            y[t] = (const block_q8_K*) act[t0 + t];
            o[t] = out[t0 + t];
        }
        if (f16c) rows_any<true>(ggml_type, w, row_bytes, nb, y, o, c, r0, r1);
        else rows_any<false>(ggml_type, w, row_bytes, nb, y, o, c, r0, r1);
    }
}

}  // namespace maya::kernels::cpu

namespace maya::kernels::cpu {
void iq128_set_f16c(bool on) noexcept { g_f16c_set.store(on ? 1 : 0, std::memory_order_relaxed); }
}  // namespace maya::kernels::cpu
