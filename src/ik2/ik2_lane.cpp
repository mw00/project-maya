// src/ik2/ik2_lane.cpp - maya-ik2's CPU lane (ik2_lane.hpp).  Built without contraction (-ffp-contract=off, MSVC
// /fp:strict): every sum is the fused multiply-add or the rounding ik2_exact.h names, so the rows are the GPU's bits.
#include "ik2_lane.hpp"

#include "hy4_lane.hpp"
#include "ik2_exact.h"
#include "ik2_exact_x3.h"
#include "ik2_off.cuh"
#include "maya/kernels/cpu/pool.hpp"

#include "maya/platform/cpu_relax.hpp"   // (the spin hint, per architecture: _mm_pause on x86, yield on aarch64)

#if defined(__x86_64__) || defined(_M_X64)
// (Windows on arm64 builds this with clang-cl, whose <immintrin.h> refuses ARM: there the lane runs ik2_exact.h's
//  reference rows - detect() says scalar - and only the vector forms below are left out)
#include <immintrin.h>   // (x86: the AVX-512 / AVX2 rows further down, taken only where detect() finds them)
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <fstream>
#include <sstream>
#include <string>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
// (the x86 `__cpuid` detect() uses: clang-cl on Windows on ARM defines _MSC_VER too, and its <intrin.h> has no __cpuid)
#include <intrin.h>
#endif
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace ik2::lane {
namespace {

#if defined(__GNUC__) || defined(__clang__)
#define IK2L_T512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,fma")))
#define IK2L_T256 __attribute__((target("avx2,fma")))
#else
#define IK2L_T512
#define IK2L_T256
#endif
#if defined(_MSC_VER)
#define IK2L_AI __forceinline
#else
#define IK2L_AI __attribute__((always_inline)) inline
#endif

// ---- the CPU's forms
enum Form { kScalar = 0, kAvx2 = 1, kAvx512 = 2 };
int detect() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    // (clang-cl on Windows on ARM: _MSC_VER, but no __cpuid and no x86 form - the reference rows below)
    int r[4];
    __cpuid(r, 0);
    const int max_leaf = r[0];
    __cpuid(r, 1);
    const bool fma = (r[2] >> 12) & 1, osx = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1;
    if (!(fma && osx && avx) || max_leaf < 7) return kScalar;
    const unsigned long long xcr = _xgetbv(0);
    if ((xcr & 6) != 6) return kScalar;
    __cpuidex(r, 7, 0);
    const bool avx2 = (r[1] >> 5) & 1, f = (r[1] >> 16) & 1, dq = (r[1] >> 17) & 1, bw = (r[1] >> 30) & 1,
               vl = (r[1] >> 31) & 1;
    if (f && dq && bw && vl && (xcr & 0xE6) == 0xE6) return kAvx512;
    return avx2 ? kAvx2 : kScalar;
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__SYCL_DEVICE_ONLY__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl") &&
        __builtin_cpu_supports("avx512dq"))
        return kAvx512;
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return kAvx2;
    return kScalar;
#else
    return kScalar;
#endif
}
int g_form = -1;
int form() {
    if (g_form < 0) g_form = detect();
    return g_form;
}

#if defined(__x86_64__) || defined(_M_X64)
// ---- the 16-lane sums (ik2_exact.h's tree16)
IK2L_T256 float tree256(__m256 lo, __m256 hi) {   // lanes 0-7 and 8-15
    const __m256 t8 = _mm256_add_ps(lo, hi);
    const __m128 t4 = _mm_add_ps(_mm256_castps256_ps128(t8), _mm256_extractf128_ps(t8, 1));
    const __m128 t2 = _mm_add_ps(t4, _mm_movehl_ps(t4, t4));
    return _mm_cvtss_f32(_mm_add_ss(t2, _mm_shuffle_ps(t2, t2, 1)));
}
IK2L_T512 float tree512(__m512 l) {
    const __m256 lo = _mm512_castps512_ps256(l), hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(l), 1));
    const __m256 t8 = _mm256_add_ps(lo, hi);
    const __m128 t4 = _mm_add_ps(_mm256_castps256_ps128(t8), _mm256_extractf128_ps(t8, 1));
    const __m128 t2 = _mm_add_ps(t4, _mm_movehl_ps(t4, t4));
    return _mm_cvtss_f32(_mm_add_ss(t2, _mm_shuffle_ps(t2, t2, 1)));
}

// an NVFP4 scale byte's value, ik2_exact.h's ue4m3 (exact), read from a table
struct ScaleLut {
    float v[256];
    ScaleLut() {
        for (int i = 0; i < 256; ++i) v[i] = x::ue4m3((uint8_t) i);
    }
};
const ScaleLut g_sl;

// ---- AVX-512: a sub-block = one register of 16 lanes
// An NVFP4 sub-block's 16 exact weights q d, by its scale byte: the 16 values of the nibbles' table times the scale -
// the products nvfp4's rows always made (each exact in F32), worked out once.  A sub-block's weights are then one
// permute of its scale's row by the nibbles (a permute reads an index's low 4 bits: the bytes widened, the high
// nibbles' lanes shifted down) - no conversion and no multiply a sub-block, the same bits.
struct Nvfp4Lut {
    alignas(64) float w[256][16];
    Nvfp4Lut() {
        static const int tab[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        for (int s = 0; s < 256; ++s)
            for (int i = 0; i < 16; ++i) w[s][i] = (float) tab[i] * g_sl.v[s];
    }
};
const Nvfp4Lut g_nl;
// the 16 exact weights of sub-block c of the 36-byte block at b
IK2L_T512 IK2L_AI __m512 nvfp4_w512(const uint8_t* b, int c, __m512i sh) {
    const __m128i raw = _mm_castpd_si128(_mm_loaddup_pd((const double*) (b + 4 + 8 * c)));   // (the 8 bytes, twice)
    const __m512i idx = _mm512_srlv_epi32(_mm512_cvtepu8_epi32(raw), sh);
    return _mm512_permutexvar_ps(idx, _mm512_load_ps(g_nl.w[b[c]]));
}
IK2L_T512 void nvfp4_512(const uint8_t* W, int K, int r0, int r1, const float* x, float* out) {
    const __m512i sh = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4);
    const int nb = K / 64;
    const size_t rb = (size_t) nb * 36;
    int r = r0;
    for (; r + 1 < r1; r += 2) {   // (two rows a pass: x read once, eight chains in flight - each by name, in a register)
        const uint8_t *b = W + (size_t) r * rb, *b2 = b + rb;
        __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, e0 = a0, e1 = a0, e2 = a0, e3 = a0;
        for (int i = 0; i < nb; ++i, b += 36, b2 += 36) {
            const float* xp = x + 64 * i;
            const __m512 x0 = _mm512_loadu_ps(xp), x1 = _mm512_loadu_ps(xp + 16), x2 = _mm512_loadu_ps(xp + 32),
                         x3 = _mm512_loadu_ps(xp + 48);
            a0 = _mm512_fmadd_ps(x0, nvfp4_w512(b, 0, sh), a0), e0 = _mm512_fmadd_ps(x0, nvfp4_w512(b2, 0, sh), e0);
            a1 = _mm512_fmadd_ps(x1, nvfp4_w512(b, 1, sh), a1), e1 = _mm512_fmadd_ps(x1, nvfp4_w512(b2, 1, sh), e1);
            a2 = _mm512_fmadd_ps(x2, nvfp4_w512(b, 2, sh), a2), e2 = _mm512_fmadd_ps(x2, nvfp4_w512(b2, 2, sh), e2);
            a3 = _mm512_fmadd_ps(x3, nvfp4_w512(b, 3, sh), a3), e3 = _mm512_fmadd_ps(x3, nvfp4_w512(b2, 3, sh), e3);
        }
        out[r - r0] = tree512(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
        out[r + 1 - r0] = tree512(_mm512_add_ps(_mm512_add_ps(e0, e1), _mm512_add_ps(e2, e3)));
    }
    for (; r < r1; ++r) {
        const uint8_t* b = W + (size_t) r * rb;
        __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        for (int i = 0; i < nb; ++i, b += 36) {
            const float* xp = x + 64 * i;
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(xp), nvfp4_w512(b, 0, sh), a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(xp + 16), nvfp4_w512(b, 1, sh), a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(xp + 32), nvfp4_w512(b, 2, sh), a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(xp + 48), nvfp4_w512(b, 3, sh), a3);
        }
        out[r - r0] = tree512(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
    }
}
IK2L_T512 void q8_512(const uint8_t* W, int K, int r0, int r1, const float* x, float* out) {
    const int nb = K / 32;
    const size_t rb = (size_t) nb * 34;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* b = W + (size_t) r * rb;
        __m512 a[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
        for (int i = 0; i < nb; ++i, b += 34) {   // (block i: sub-blocks 2i, 2i + 1 - chains (2i) % 4, (2i + 1) % 4)
            const __m512 d = _mm512_set1_ps(x::h2f((uint16_t) (b[0] | (b[1] << 8))));
            for (int h = 0; h < 2; ++h) {
                const int s = 2 * i + h;
                const __m512 w = _mm512_mul_ps(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*) (b + 2 + 16 * h)))), d);
                a[s & 3] = _mm512_fmadd_ps(_mm512_loadu_ps(x + 16 * s), w, a[s & 3]);
            }
        }
        out[r - r0] = tree512(_mm512_add_ps(_mm512_add_ps(a[0], a[1]), _mm512_add_ps(a[2], a[3])));
    }
}

// ---- AVX2: a sub-block = two registers (lanes 0-7: the low nibbles, 8-15: the high ones)
// NVFP4's weights from the scale's row too: a nibble's low 3 bits pick the magnitude (an 8-lane permute reads those
// bits only), its bit 3 is the sign - moved to the float's sign bit and xored in.  The values are the products'
// (the nibble 8's 0 comes out as -0: a chain starts at +0 and a sum with a zero keeps its own sign, so no bit of a
// row's sum can tell).
IK2L_T256 IK2L_AI void nvfp4_s256(const uint8_t* b, int c, const float* xp, __m256& lo, __m256& hi) {
    const __m256i z = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (b + 4 + 8 * c)));
    const __m256 t = _mm256_load_ps(g_nl.w[b[c]]);   // (the 8 magnitudes: the row's first half)
    const __m256 sb = _mm256_castsi256_ps(_mm256_set1_epi32((int) 0x80000000u));
    const __m256 wl = _mm256_xor_ps(_mm256_permutevar8x32_ps(t, z), _mm256_and_ps(_mm256_castsi256_ps(_mm256_slli_epi32(z, 28)), sb));
    const __m256 wh = _mm256_xor_ps(_mm256_permutevar8x32_ps(t, _mm256_srli_epi32(z, 4)),
                                    _mm256_and_ps(_mm256_castsi256_ps(_mm256_slli_epi32(z, 24)), sb));
    lo = _mm256_fmadd_ps(_mm256_loadu_ps(xp + 16 * c), wl, lo);
    hi = _mm256_fmadd_ps(_mm256_loadu_ps(xp + 16 * c + 8), wh, hi);
}
IK2L_T256 void nvfp4_256(const uint8_t* W, int K, int r0, int r1, const float* x, float* out) {
    const int nb = K / 64;
    const size_t rb = (size_t) nb * 36;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* b = W + (size_t) r * rb;
        __m256 l0 = _mm256_setzero_ps(), l1 = l0, l2 = l0, l3 = l0, h0 = l0, h1 = l0, h2 = l0, h3 = l0;
        for (int i = 0; i < nb; ++i, b += 36) {
            const float* xp = x + 64 * i;
            nvfp4_s256(b, 0, xp, l0, h0);
            nvfp4_s256(b, 1, xp, l1, h1);
            nvfp4_s256(b, 2, xp, l2, h2);
            nvfp4_s256(b, 3, xp, l3, h3);
        }
        const __m256 l = _mm256_add_ps(_mm256_add_ps(l0, l1), _mm256_add_ps(l2, l3));
        const __m256 h = _mm256_add_ps(_mm256_add_ps(h0, h1), _mm256_add_ps(h2, h3));
        out[r - r0] = tree256(l, h);
    }
}
IK2L_T256 void q8_256(const uint8_t* W, int K, int r0, int r1, const float* x, float* out) {
    const int nb = K / 32;
    const size_t rb = (size_t) nb * 34;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* b = W + (size_t) r * rb;
        __m256 lo[4], hi[4];
        for (int c = 0; c < 4; ++c) lo[c] = _mm256_setzero_ps(), hi[c] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i, b += 34) {
            const __m256 d = _mm256_set1_ps(x::h2f((uint16_t) (b[0] | (b[1] << 8))));
            for (int h = 0; h < 2; ++h) {
                const int s = 2 * i + h;
                const __m128i q = _mm_loadu_si128((const __m128i*) (b + 2 + 16 * h));
                const __m256 wl = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q)), d);
                const __m256 wh = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q, 8))), d);
                lo[s & 3] = _mm256_fmadd_ps(_mm256_loadu_ps(x + 16 * s), wl, lo[s & 3]);
                hi[s & 3] = _mm256_fmadd_ps(_mm256_loadu_ps(x + 16 * s + 8), wh, hi[s & 3]);
            }
        }
        const __m256 l = _mm256_add_ps(_mm256_add_ps(lo[0], lo[1]), _mm256_add_ps(lo[2], lo[3]));
        const __m256 hh = _mm256_add_ps(_mm256_add_ps(hi[0], hi[1]), _mm256_add_ps(hi[2], hi[3]));
        out[r - r0] = tree256(l, hh);
    }
}

#endif  // x86-64's vectorized rows

// the reference: ik2_exact.h's own row_dot, the same bits as the vector forms (they are only faster)
void rows_scalar(int ty, const uint8_t* W, int K, int r0, int r1, const float* x, float* out) {
    const size_t rb = x::row_bytes(ty, K);
    for (int r = r0; r < r1; ++r) out[r - r0] = x::row_dot(ty, W + (size_t) r * rb, K, x);
}

#if defined(__x86_64__) || defined(_M_X64)
// ---- the IQ types (IQ2_XXS / IQ2_XS / IQ1_S / IQ1_M, Inkling 2 Small): the exact weights q d of ik2_exact.h's
// iq_parts (IQ2: the grid's values with their signs; IQ1: 8 g plus the delta's sign), then the same chains and sums
// as NVFP4's rows

// (IQ2's grid entries as 8 floats each - exact: 8, 25, 43 - and its signs: ksigns_iq2xs and its sign-bit rows)
struct Iq2Lut {
    alignas(64) float gxxs[256][8];
    alignas(64) float gxs[512][8];
    alignas(32) uint32_t sg[128][8];   // (sign index s7: the float sign bits of ksigns_iq2xs[s7])
    uint8_t ks[128];
    Iq2Lut() {
        for (uint32_t i = 0; i < 512; ++i)
            for (int j = 0; j < 8; ++j) {
                if (i < 256) gxxs[i][j] = (float) (uint8_t) (x::iq2xxs_g(i) >> (8 * j));
                gxs[i][j] = (float) (uint8_t) (x::iq2xs_g(i) >> (8 * j));
            }
        for (uint32_t s = 0; s < 128; ++s) {
            ks[s] = (uint8_t) x::iq_signs8(s);
            for (int j = 0; j < 8; ++j) sg[s][j] = ((ks[s] >> j) & 1u) ? 0x80000000u : 0u;
        }
    }
};
const Iq2Lut g_iq2;

// IQ1_S / IQ1_M: a block's F16 scale
template <int TY>
inline float iq1_block_d(const uint8_t* b) {
    if constexpr (TY == x::kIQ1_S) {
        return x::h2f((uint16_t) x::rd16(b));
    } else {
        const uint8_t* sc = b + 48;
        return x::h2f((uint16_t) ((uint32_t) (sc[1] >> 4) | (uint32_t) (sc[3] & 0xF0u) | ((uint32_t) (sc[5] & 0xF0u) << 4) |
                                  ((uint32_t) (sc[7] & 0xF0u) << 8)));
    }
}

// ---- the IQ rows' fast forms: the same weights q d and the same chains and sums, fewer instructions a value.  The
// sub-block scales as d times a table's exact (2 s + 1) / 8 (= iq_parts' products: every one exact in F32, so any
// order gives the same bits); IQ2's sign masks of two 7-bit indices from one table; IQ1's weights from a float table
// of 8 g + 1 and 8 g - 1 (the delta folded in, a block's 32 table offsets worked out at once); two rows a pass (x read
// once for both, eight chains in flight).
struct IqFast {
    float sc[16];             // (2 s + 1) / 8 for IQ2's 4-bit s (0.5 + s) / 4 - and IQ1's (2 k + 1) / 8 below 8
    uint16_t m16[16384];      // two sign indices s7 | t7 << 7: ksigns_iq2xs[s7] | ksigns_iq2xs[t7] << 8
    alignas(64) float g1[2][2048][8];   // IQ1's 8 g + 1 (delta +) and 8 g - 1 (delta -), value j of entry i
    IqFast() {
        for (int s = 0; s < 16; ++s) sc[s] = (float) (2 * s + 1) * 0.125f;
        for (uint32_t i = 0; i < 16384; ++i) m16[i] = (uint16_t) (g_iq2.ks[i & 127u] | (g_iq2.ks[i >> 7] << 8));
        for (uint32_t i = 0; i < 2048; ++i) {
            const uint64_t g = x::iq1_g(i);
            for (int j = 0; j < 8; ++j) {
                const int v = (int) (int8_t) (uint8_t) (g >> (8 * j));
                g1[0][i][j] = (float) (8 * v + 1), g1[1][i][j] = (float) (8 * v - 1);
            }
        }
    }
};
const IqFast g_iqf;
inline uint32_t ld32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
inline uint64_t ld64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}
// a group's IQ2 parts (32 values): the 4 grid rows (as floats), the two 16-value sign masks, the two scales
template <int TY>
inline void iq2f_group(const uint8_t* b, float d, int ib, const float* (&t)[4], uint32_t& m0, uint32_t& m1, float& d0,
                       float& d1) {
    const uint8_t* q = b + 2 + 8 * ib;
    if constexpr (TY == x::kIQ2_XXS) {
        const uint32_t aux = ld32(q + 4);
        d0 = d1 = d * g_iqf.sc[aux >> 28];
        m0 = g_iqf.m16[aux & 0x3FFFu], m1 = g_iqf.m16[(aux >> 14) & 0x3FFFu];
        t[0] = g_iq2.gxxs[q[0]], t[1] = g_iq2.gxxs[q[1]], t[2] = g_iq2.gxxs[q[2]], t[3] = g_iq2.gxxs[q[3]];
    } else {
        const uint64_t w = ld64(q);
        const uint32_t sc = b[66 + ib];
        d0 = d * g_iqf.sc[sc & 15u], d1 = d * g_iqf.sc[sc >> 4];
        m0 = g_iqf.m16[((w >> 9) & 127u) | ((w >> 18) & 0x3F80u)];
        m1 = g_iqf.m16[((w >> 41) & 127u) | ((w >> 50) & 0x3F80u)];
        t[0] = g_iq2.gxs[w & 511u], t[1] = g_iq2.gxs[(w >> 16) & 511u];
        t[2] = g_iq2.gxs[(w >> 32) & 511u], t[3] = g_iq2.gxs[(w >> 48) & 511u];
    }
}
// (the chains' registers by name: a chain picked by a run-time index would live in memory, each multiply-add then
//  waiting on a store - the first rows' bottleneck)
// a group's two sub-blocks (IQ2, AVX-512): chains c0 (sub-block 2 ib) and c1 (2 ib + 1)
template <int TY>
IK2L_T512 IK2L_AI void iq2f_g512(const uint8_t* b, float d, int ib, __m512 x0, __m512 x1, __m512& c0, __m512& c1) {
    const float* t[4];
    uint32_t m0, m1;
    float d0, d1;
    iq2f_group<TY>(b, d, ib, t, m0, m1, d0, d1);
    const __m512 sbit = _mm512_set1_ps(-0.0f);
    __m512 v0 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_load_ps(t[0])), _mm256_load_ps(t[1]), 1);
    __m512 v1 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_load_ps(t[2])), _mm256_load_ps(t[3]), 1);
    v0 = _mm512_mask_xor_ps(v0, (__mmask16) m0, v0, sbit);
    v1 = _mm512_mask_xor_ps(v1, (__mmask16) m1, v1, sbit);
    c0 = _mm512_fmadd_ps(x0, _mm512_mul_ps(v0, _mm512_set1_ps(d0)), c0);
    c1 = _mm512_fmadd_ps(x1, _mm512_mul_ps(v1, _mm512_set1_ps(d1)), c1);
}
template <int TY, int NR>
IK2L_T512 inline void iq2f_512(const uint8_t* W, size_t rb, int nb, const float* x, float* out) {
    constexpr size_t bb = TY == x::kIQ2_XXS ? 66 : 74;
    __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, e0 = a0, e1 = a0, e2 = a0, e3 = a0;
    for (int i = 0; i < nb; ++i) {
        const float* xp = x + 256 * i;
        const uint8_t* b0 = W + (size_t) i * bb;
        const uint8_t* b1 = b0 + rb;
        const float d0 = x::h2f((uint16_t) x::rd16(b0));
        const float d1 = NR > 1 ? x::h2f((uint16_t) x::rd16(b1)) : 0.0f;
        for (int ib = 0; ib < 8; ib += 2) {   // (groups ib, ib + 1: sub-blocks 2 ib .. 2 ib + 3, chains 0 .. 3)
            const float* xq = xp + 32 * ib;
            const __m512 x0 = _mm512_loadu_ps(xq), x1 = _mm512_loadu_ps(xq + 16), x2 = _mm512_loadu_ps(xq + 32),
                         x3 = _mm512_loadu_ps(xq + 48);
            iq2f_g512<TY>(b0, d0, ib, x0, x1, a0, a1);
            if constexpr (NR > 1) iq2f_g512<TY>(b1, d1, ib, x0, x1, e0, e1);
            iq2f_g512<TY>(b0, d0, ib + 1, x2, x3, a2, a3);
            if constexpr (NR > 1) iq2f_g512<TY>(b1, d1, ib + 1, x2, x3, e2, e3);
        }
    }
    out[0] = tree512(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
    if constexpr (NR > 1) out[1] = tree512(_mm512_add_ps(_mm512_add_ps(e0, e1), _mm512_add_ps(e2, e3)));
}
// a group's two sub-blocks (IQ2, AVX2): sub-block 2 ib in (l0, h0), 2 ib + 1 in (l1, h1)
template <int TY>
IK2L_T256 IK2L_AI void iq2f_g256(const uint8_t* b, float d, int ib, const float* xq, __m256& l0, __m256& h0, __m256& l1,
                                 __m256& h1) {
    const uint8_t* q = b + 2 + 8 * ib;
    const float* t[4];
    uint32_t s7[4];
    float d0, d1;
    if constexpr (TY == x::kIQ2_XXS) {
        const uint32_t aux = ld32(q + 4);
        d0 = d1 = d * g_iqf.sc[aux >> 28];
        for (int l = 0; l < 4; ++l) t[l] = g_iq2.gxxs[q[l]], s7[l] = (aux >> (7 * l)) & 127u;
    } else {
        const uint64_t w = ld64(q);
        const uint32_t sc = b[66 + ib];
        d0 = d * g_iqf.sc[sc & 15u], d1 = d * g_iqf.sc[sc >> 4];
        for (int l = 0; l < 4; ++l) t[l] = g_iq2.gxs[(w >> (16 * l)) & 511u], s7[l] = (uint32_t) (w >> (16 * l + 9)) & 127u;
    }
    const __m256 dv0 = _mm256_set1_ps(d0), dv1 = _mm256_set1_ps(d1);
    const __m256 w0 = _mm256_xor_ps(_mm256_load_ps(t[0]), _mm256_load_ps((const float*) g_iq2.sg[s7[0]]));
    const __m256 w1 = _mm256_xor_ps(_mm256_load_ps(t[1]), _mm256_load_ps((const float*) g_iq2.sg[s7[1]]));
    const __m256 w2 = _mm256_xor_ps(_mm256_load_ps(t[2]), _mm256_load_ps((const float*) g_iq2.sg[s7[2]]));
    const __m256 w3 = _mm256_xor_ps(_mm256_load_ps(t[3]), _mm256_load_ps((const float*) g_iq2.sg[s7[3]]));
    l0 = _mm256_fmadd_ps(_mm256_loadu_ps(xq), _mm256_mul_ps(w0, dv0), l0);
    h0 = _mm256_fmadd_ps(_mm256_loadu_ps(xq + 8), _mm256_mul_ps(w1, dv0), h0);
    l1 = _mm256_fmadd_ps(_mm256_loadu_ps(xq + 16), _mm256_mul_ps(w2, dv1), l1);
    h1 = _mm256_fmadd_ps(_mm256_loadu_ps(xq + 24), _mm256_mul_ps(w3, dv1), h1);
}
template <int TY>
IK2L_T256 inline void iq2f_256(const uint8_t* W, int nb, const float* x, float* out) {
    constexpr size_t bb = TY == x::kIQ2_XXS ? 66 : 74;
    __m256 l0 = _mm256_setzero_ps(), l1 = l0, l2 = l0, l3 = l0, h0 = l0, h1 = l0, h2 = l0, h3 = l0;
    const uint8_t* b = W;
    for (int i = 0; i < nb; ++i, b += bb) {
        const float d = x::h2f((uint16_t) x::rd16(b));
        const float* xp = x + 256 * i;
        for (int ib = 0; ib < 8; ib += 2) {
            iq2f_g256<TY>(b, d, ib, xp + 32 * ib, l0, h0, l1, h1);
            iq2f_g256<TY>(b, d, ib + 1, xp + 32 * ib + 32, l2, h2, l3, h3);
        }
    }
    const __m256 l = _mm256_add_ps(_mm256_add_ps(l0, l1), _mm256_add_ps(l2, l3));
    const __m256 hh = _mm256_add_ps(_mm256_add_ps(h0, h1), _mm256_add_ps(h2, h3));
    *out = tree256(l, hh);
}

// IQ1: a block's 32 table offsets (bytes into g_iqf.g1: entry, delta) and its 16 sub-block scales
template <int TY>
IK2L_T512 inline void iq1f_block_512(const uint8_t* b, int32_t* off, float* ds) {
    const __m512i sh = TY == x::kIQ1_S ? _mm512_setr_epi32(0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9)
                                       : _mm512_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4);
    const __m512i seven = _mm512_set1_epi32(7), one = _mm512_set1_epi32(1);
    const float d = iq1_block_d<TY>(b);
    if constexpr (TY == x::kIQ1_S) {
        const __m512i qh = _mm512_castsi256_si512(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) (b + 34))));
        for (int p = 0; p < 2; ++p) {   // (entries 16 p .. 16 p + 15: groups 4 p .. 4 p + 3)
            const __m512i gi = _mm512_add_epi32(_mm512_srli_epi32(_mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
                                                                                    13, 14, 15), 2),
                                                _mm512_set1_epi32(4 * p));
            const __m512i h = _mm512_permutexvar_epi32(gi, qh);
            const __m512i q = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) (b + 2 + 16 * p)));
            const __m512i hi3 = _mm512_and_si512(_mm512_srlv_epi32(h, sh), seven);
            const __m512i dn = _mm512_and_si512(_mm512_srli_epi32(h, 15), one);
            _mm512_storeu_si512(off + 16 * p, _mm512_or_si512(_mm512_or_si512(_mm512_slli_epi32(q, 5), _mm512_slli_epi32(hi3, 13)),
                                                              _mm512_slli_epi32(dn, 16)));
        }
        for (int ib = 0; ib < 8; ++ib) ds[2 * ib] = ds[2 * ib + 1] = d * g_iqf.sc[(x::rd16(b + 34 + 2 * ib) >> 12) & 7u];
    } else {
        const __m512i qh = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) (b + 32)));
        for (int p = 0; p < 2; ++p) {
            const __m512i bi = _mm512_add_epi32(_mm512_srli_epi32(_mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
                                                                                    13, 14, 15), 1),
                                                _mm512_set1_epi32(8 * p));
            const __m512i h = _mm512_srlv_epi32(_mm512_permutexvar_epi32(bi, qh), sh);
            const __m512i q = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*) (b + 16 * p)));
            const __m512i hi3 = _mm512_and_si512(h, seven);
            const __m512i dn = _mm512_and_si512(_mm512_srli_epi32(h, 3), one);
            _mm512_storeu_si512(off + 16 * p, _mm512_or_si512(_mm512_or_si512(_mm512_slli_epi32(q, 5), _mm512_slli_epi32(hi3, 13)),
                                                              _mm512_slli_epi32(dn, 16)));
        }
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t w = x::rd16(b + 48 + 2 * (ib >> 1));
            ds[2 * ib] = d * g_iqf.sc[(w >> (6 * (ib & 1))) & 7u];
            ds[2 * ib + 1] = d * g_iqf.sc[(w >> (6 * (ib & 1) + 3)) & 7u];
        }
    }
}
template <int TY>
inline void iq1f_block(const uint8_t* b, int32_t* off, float* ds) {   // (the same, no vectors: AVX2's)
    const float d = iq1_block_d<TY>(b);
    for (int ib = 0; ib < 8; ++ib) {
        float d0, d1;
        if constexpr (TY == x::kIQ1_S) {
            const uint32_t qh = x::rd16(b + 34 + 2 * ib);
            for (int l = 0; l < 4; ++l)
                off[4 * ib + l] = (int32_t) (((uint32_t) b[2 + 4 * ib + l] << 5) | (((qh >> (3 * l)) & 7u) << 13) |
                                             ((qh >> 15) << 16));
            d0 = d1 = d * g_iqf.sc[(qh >> 12) & 7u];
        } else {
            const uint32_t qh0 = b[32 + 2 * ib], qh1 = b[33 + 2 * ib], w = x::rd16(b + 48 + 2 * (ib >> 1));
            const uint32_t hq[4] = {qh0 & 15u, qh0 >> 4, qh1 & 15u, qh1 >> 4};
            for (int l = 0; l < 4; ++l)
                off[4 * ib + l] = (int32_t) (((uint32_t) b[4 * ib + l] << 5) | ((hq[l] & 7u) << 13) | ((hq[l] >> 3) << 16));
            d0 = d * g_iqf.sc[(w >> (6 * (ib & 1))) & 7u];
            d1 = d * g_iqf.sc[(w >> (6 * (ib & 1) + 3)) & 7u];
        }
        ds[2 * ib] = d0, ds[2 * ib + 1] = d1;
    }
}
inline const float* g1_at(int32_t off) { return (const float*) ((const uint8_t*) g_iqf.g1 + off); }
// a group's two sub-blocks (IQ1, AVX-512): chains c0 (sub-block 2 ib) and c1 (2 ib + 1)
IK2L_T512 IK2L_AI void iq1f_g512(const int32_t* off, const float* ds, int ib, __m512 x0, __m512 x1, __m512& c0, __m512& c1) {
    const int32_t* o = off + 4 * ib;
    const __m512 v0 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_load_ps(g1_at(o[0]))), _mm256_load_ps(g1_at(o[1])), 1);
    const __m512 v1 = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_load_ps(g1_at(o[2]))), _mm256_load_ps(g1_at(o[3])), 1);
    c0 = _mm512_fmadd_ps(x0, _mm512_mul_ps(v0, _mm512_set1_ps(ds[2 * ib])), c0);
    c1 = _mm512_fmadd_ps(x1, _mm512_mul_ps(v1, _mm512_set1_ps(ds[2 * ib + 1])), c1);
}
template <int TY, int NR>
IK2L_T512 inline void iq1f_512(const uint8_t* W, size_t rb, int nb, const float* x, float* out) {
    constexpr size_t bb = TY == x::kIQ1_S ? 50 : 56;
    __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, e0 = a0, e1 = a0, e2 = a0, e3 = a0;
    alignas(64) int32_t off[2][32];
    alignas(64) float ds[2][16];
    for (int i = 0; i < nb; ++i) {
        const float* xp = x + 256 * i;
        iq1f_block_512<TY>(W + (size_t) i * bb, off[0], ds[0]);
        if constexpr (NR > 1) iq1f_block_512<TY>(W + rb + (size_t) i * bb, off[1], ds[1]);
        for (int ib = 0; ib < 8; ib += 2) {
            const float* xq = xp + 32 * ib;
            const __m512 x0 = _mm512_loadu_ps(xq), x1 = _mm512_loadu_ps(xq + 16), x2 = _mm512_loadu_ps(xq + 32),
                         x3 = _mm512_loadu_ps(xq + 48);
            iq1f_g512(off[0], ds[0], ib, x0, x1, a0, a1);
            if constexpr (NR > 1) iq1f_g512(off[1], ds[1], ib, x0, x1, e0, e1);
            iq1f_g512(off[0], ds[0], ib + 1, x2, x3, a2, a3);
            if constexpr (NR > 1) iq1f_g512(off[1], ds[1], ib + 1, x2, x3, e2, e3);
        }
    }
    out[0] = tree512(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
    if constexpr (NR > 1) out[1] = tree512(_mm512_add_ps(_mm512_add_ps(e0, e1), _mm512_add_ps(e2, e3)));
}
// a sub-block (IQ1, AVX2): entries 2 s, 2 s + 1 into its chain (l, h)
IK2L_T256 IK2L_AI void iq1f_s256(const int32_t* off, const float* ds, const float* xp, int s, __m256& l, __m256& h) {
    const __m256 dv = _mm256_set1_ps(ds[s]);
    l = _mm256_fmadd_ps(_mm256_loadu_ps(xp + 16 * s), _mm256_mul_ps(_mm256_load_ps(g1_at(off[2 * s])), dv), l);
    h = _mm256_fmadd_ps(_mm256_loadu_ps(xp + 16 * s + 8), _mm256_mul_ps(_mm256_load_ps(g1_at(off[2 * s + 1])), dv), h);
}
template <int TY>
IK2L_T256 inline void iq1f_256(const uint8_t* W, int nb, const float* x, float* out) {
    constexpr size_t bb = TY == x::kIQ1_S ? 50 : 56;
    __m256 l0 = _mm256_setzero_ps(), l1 = l0, l2 = l0, l3 = l0, h0 = l0, h1 = l0, h2 = l0, h3 = l0;
    alignas(64) int32_t off[32];
    alignas(64) float ds[16];
    for (int i = 0; i < nb; ++i) {
        const float* xp = x + 256 * i;
        iq1f_block<TY>(W + (size_t) i * bb, off, ds);
        for (int s = 0; s < 16; s += 4) {   // (sub-blocks s .. s + 3: chains 0 .. 3)
            iq1f_s256(off, ds, xp, s, l0, h0);
            iq1f_s256(off, ds, xp, s + 1, l1, h1);
            iq1f_s256(off, ds, xp, s + 2, l2, h2);
            iq1f_s256(off, ds, xp, s + 3, l3, h3);
        }
    }
    const __m256 l = _mm256_add_ps(_mm256_add_ps(l0, l1), _mm256_add_ps(l2, l3));
    const __m256 hh = _mm256_add_ps(_mm256_add_ps(h0, h1), _mm256_add_ps(h2, h3));
    *out = tree256(l, hh);
}
template <int TY>
IK2L_T512 void iqf_512(const uint8_t* W, int K, int r0, int r1, const float* x, float* out) {
    const size_t rb = x::row_bytes(TY, K);
    const int nb = K / 256;
    int r = r0;
    for (; r + 1 < r1; r += 2) {
        if constexpr (TY == x::kIQ2_XXS || TY == x::kIQ2_XS) iq2f_512<TY, 2>(W + (size_t) r * rb, rb, nb, x, out + (r - r0));
        else iq1f_512<TY, 2>(W + (size_t) r * rb, rb, nb, x, out + (r - r0));
    }
    if (r < r1) {
        if constexpr (TY == x::kIQ2_XXS || TY == x::kIQ2_XS) iq2f_512<TY, 1>(W + (size_t) r * rb, rb, nb, x, out + (r - r0));
        else iq1f_512<TY, 1>(W + (size_t) r * rb, rb, nb, x, out + (r - r0));
    }
}
template <int TY>
IK2L_T256 void iqf_256(const uint8_t* W, int K, int r0, int r1, const float* x, float* out) {
    const size_t rb = x::row_bytes(TY, K);
    const int nb = K / 256;
    for (int r = r0; r < r1; ++r) {
        if constexpr (TY == x::kIQ2_XXS || TY == x::kIQ2_XS) iq2f_256<TY>(W + (size_t) r * rb, nb, x, out + (r - r0));
        else iq1f_256<TY>(W + (size_t) r * rb, nb, x, out + (r - r0));
    }
}

void iq_rows(int f, int ty, const uint8_t* W, int K, int r0, int r1, const float* x, float* out) {
    if (f == kAvx512) {
        switch (ty) {
        case x::kIQ2_XXS: return iqf_512<x::kIQ2_XXS>(W, K, r0, r1, x, out);
        case x::kIQ2_XS: return iqf_512<x::kIQ2_XS>(W, K, r0, r1, x, out);
        case x::kIQ1_S: return iqf_512<x::kIQ1_S>(W, K, r0, r1, x, out);
        default: return iqf_512<x::kIQ1_M>(W, K, r0, r1, x, out);
        }
    }
    if (f == kAvx2) {
        switch (ty) {
        case x::kIQ2_XXS: return iqf_256<x::kIQ2_XXS>(W, K, r0, r1, x, out);
        case x::kIQ2_XS: return iqf_256<x::kIQ2_XS>(W, K, r0, r1, x, out);
        case x::kIQ1_S: return iqf_256<x::kIQ1_S>(W, K, r0, r1, x, out);
        default: return iqf_256<x::kIQ1_M>(W, K, r0, r1, x, out);
        }
    }
    rows_scalar(ty, W, K, r0, r1, x, out);
}
#endif  // x86-64's iq kernels: AVX-512 / AVX2, taken only where detect() finds them

#if defined(__x86_64__) || defined(_M_X64)
// ---- EXL3 experts (ik2_exact_x3.h).  AVX-512: a tile's 4 K2 words in two registers (K2 <= 8), a tile row's 16
// outputs at once - each lane's state cut from its two words by the position's shifts (a table a K2), the weights
// byte-summed by two multiply-adds and rounded to FP16 by the conversion instructions (to nearest even, every value a
// normal FP16), then one fused multiply-add into the lane's chain: the header's sums, lane c the tile's column c.
struct X3Tab {   // a K2's lanes for each tile row r: the words (ia, ib), the shifts of b (c1) and a (c2 left, c3 right)
    alignas(64) int32_t ia[16][16], ib[16][16], c1[16][16], c2[16][16], c3[16][16];
};
const X3Tab& x3_tab(int K2) {
    static const std::vector<X3Tab> tabs = [] {
        std::vector<X3Tab> v(17);
        for (int k2 = 2; k2 <= 16; ++k2) {
            X3Tab& T = v[(size_t) k2];
            const int R = 128 * k2, nw = 4 * k2;
            for (int r = 0; r < 16; ++r)
                for (int c = 0; c < 16; ++c) {
                    int b0 = x3x::ring_end(k2, x3x::tile_pos(r, c)) - 16;
                    if (b0 < 0) b0 += R;
                    const int wi = b0 >> 5, sh = 48 - (b0 & 31);   // (the window: (a:b) >> sh, 17 <= sh <= 48)
                    T.ia[r][c] = wi, T.ib[r][c] = wi + 1 == nw ? 0 : wi + 1;
                    T.c1[r][c] = sh, T.c2[r][c] = 32 - sh, T.c3[r][c] = sh - 32;   // (a negative count shifts to 0)
                }
        }
        return v;
    }();
    return tabs[(size_t) K2];
}
// the 128-point transform of v [128] in place, fwht128's pairs: h = 1 .. 8 inside a register, 16 .. 64 between them
IK2L_T512 void fwht128_512(float* v) {
    __m512 r[8];
    for (int q = 0; q < 8; ++q) r[q] = _mm512_loadu_ps(v + 16 * q);
    for (int q = 0; q < 8; ++q) {
        __m512 a = r[q], p;
        p = _mm512_permute_ps(a, 0xB1);   // (lane ^ 1)
        a = _mm512_mask_blend_ps(0xAAAA, _mm512_add_ps(a, p), _mm512_sub_ps(p, a));
        p = _mm512_permute_ps(a, 0x4E);   // (lane ^ 2)
        a = _mm512_mask_blend_ps(0xCCCC, _mm512_add_ps(a, p), _mm512_sub_ps(p, a));
        p = _mm512_shuffle_f32x4(a, a, 0xB1);   // (lane ^ 4)
        a = _mm512_mask_blend_ps(0xF0F0, _mm512_add_ps(a, p), _mm512_sub_ps(p, a));
        p = _mm512_shuffle_f32x4(a, a, 0x4E);   // (lane ^ 8)
        r[q] = _mm512_mask_blend_ps(0xFF00, _mm512_add_ps(a, p), _mm512_sub_ps(p, a));
    }
    for (int h = 1; h < 8; h <<= 1)
        for (int q = 0; q < 8; ++q)
            if (!(q & h)) {
                const __m512 a = r[q], b = r[q + h];
                r[q] = _mm512_add_ps(a, b), r[q + h] = _mm512_sub_ps(a, b);
            }
    for (int q = 0; q < 8; ++q) _mm512_storeu_ps(v + 16 * q, r[q]);
}
IK2L_T512 void x3_rot_in_512(const float* xin, const uint16_t* suh, int k, float* xr) {
    const __m512 sc = _mm512_set1_ps(x3x::kRScale);
    for (int b = 0; b < k; b += 128) {
        for (int i = 0; i < 128; i += 16)
            _mm512_storeu_ps(xr + b + i, _mm512_mul_ps(_mm512_loadu_ps(xin + b + i),
                                                       _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (suh + b + i)))));
        fwht128_512(xr + b);
        for (int i = 0; i < 128; i += 16) _mm512_storeu_ps(xr + b + i, _mm512_mul_ps(_mm512_loadu_ps(xr + b + i), sc));
    }
}
// chain j (tile rows kt = j mod 4) of outputs n0 .. n0 + 127: part [128]
IK2L_T512 void x3_chain_512(const uint32_t* tr, int k, int n, int K2, const float* xr, int n0, int j, float* part) {
    const X3Tab& T = x3_tab(K2);
    const int nw = 4 * K2;
    __m512 acc[8];
    for (int tc = 0; tc < 8; ++tc) acc[tc] = _mm512_setzero_ps();
    const __m512i m16 = _mm512_set1_epi32(0xffff), mul = _mm512_set1_epi32((int) x3x::kMul1);
    const __m512i one8 = _mm512_set1_epi8(1), one16 = _mm512_set1_epi16(1), k1024 = _mm512_set1_epi32(1024);
    const __m512 kinv = _mm512_set1_ps(x3x::kKInv), kbias = _mm512_set1_ps(x3x::kKBias);
    const size_t row_w = (size_t) (n / 16) * nw;
    const uint32_t* t0 = tr + (size_t) (n0 / 16) * nw;
    const __mmask16 ml = nw >= 16 ? (__mmask16) 0xffff : (__mmask16) ((1u << nw) - 1u);
    const __mmask16 mh = nw > 16 ? (__mmask16) ((1u << (nw - 16)) - 1u) : (__mmask16) 0;
    for (int kt = j; kt < k / 16; kt += 4) {
        const float* xk = xr + 16 * kt;
        for (int tc = 0; tc < 8; ++tc) {
            const uint32_t* w = t0 + kt * row_w + (size_t) tc * nw;
            const __m512i wl = _mm512_maskz_loadu_epi32(ml, w);
            const __m512i wh = nw > 16 ? _mm512_maskz_loadu_epi32(mh, w + 16) : wl;
            __m512 a = acc[tc];
            for (int r = 0; r < 16; ++r) {
                const __m512i A = _mm512_permutex2var_epi32(wl, _mm512_load_si512(T.ia[r]), wh);
                const __m512i B = _mm512_permutex2var_epi32(wl, _mm512_load_si512(T.ib[r]), wh);
                __m512i st = _mm512_or_si512(_mm512_srlv_epi32(B, _mm512_load_si512(T.c1[r])),
                                             _mm512_or_si512(_mm512_sllv_epi32(A, _mm512_load_si512(T.c2[r])),
                                                             _mm512_srlv_epi32(A, _mm512_load_si512(T.c3[r]))));
                st = _mm512_and_si512(st, m16);
                const __m512i bs = _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_mullo_epi32(st, mul), one8), one16);
                __m512 wv = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_add_epi32(bs, k1024)), kinv, kbias);   // (exact)
                wv = _mm512_cvtph_ps(_mm512_cvtps_ph(wv, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                a = _mm512_fmadd_ps(wv, _mm512_set1_ps(xk[r]), a);
            }
            acc[tc] = a;
        }
    }
    for (int tc = 0; tc < 8; ++tc) _mm512_storeu_ps(part + 16 * tc, acc[tc]);
}
// outputs n0 .. n0 + 127 from the four chains' parts [4][128]: (c0 + c1) + (c2 + c3), the transform, * kRScale * svh
IK2L_T512 void x3_finish_512(const float* parts, const uint16_t* svh, int n0, float* y) {
    alignas(64) float z[128];
    for (int i = 0; i < 128; i += 16)
        _mm512_store_ps(z + i, _mm512_add_ps(_mm512_add_ps(_mm512_loadu_ps(parts + i), _mm512_loadu_ps(parts + 128 + i)),
                                             _mm512_add_ps(_mm512_loadu_ps(parts + 256 + i), _mm512_loadu_ps(parts + 384 + i))));
    fwht128_512(z);
    const __m512 sc = _mm512_set1_ps(x3x::kRScale);
    for (int i = 0; i < 128; i += 16)
        _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(z + i), sc),
                                              _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (svh + n0 + i)))));
}
#endif  // x86-64's x3 kernels: the same AVX-512 island, named here because the compiler does not stop at the
        // guard above - x3_rot_in/x3_chain/x3_finish below reach for these names on every architecture
// the scalar forms (x3x's reference: chain j of col_z's sums)
void x3_chain_scalar(const uint32_t* tr, int k, int n, int K2, const float* xr, int n0, int j, float* part) {
    const int nw = 4 * K2;
    for (int i = 0; i < 128; ++i) {
        const int col = n0 + i, tc = col >> 4, c = col & 15;
        float a = 0.0f;
        for (int kt = j; kt < k / 16; kt += 4) {
            const uint32_t* w = tr + ((size_t) kt * (n / 16) + tc) * nw;
            for (int r = 0; r < 16; ++r)
                a = x::fma(x3x::wt(x3x::window(w, K2, x3x::ring_end(K2, x3x::tile_pos(r, c)))), xr[16 * kt + r], a);
        }
        part[i] = a;
    }
}
void x3_finish_scalar(const float* parts, const uint16_t* svh, int n0, float* y) {
    for (int i = 0; i < 128; ++i) y[i] = x::add(x::add(parts[i], parts[128 + i]), x::add(parts[256 + i], parts[384 + i]));
    x3x::rot_out(y, svh, n0);
}

}  // namespace

void x3_rot_in(const float* x, const uint16_t* suh, int k, float* xr) {
#if defined(__x86_64__) || defined(_M_X64)
    if (form() == kAvx512) return x3_rot_in_512(x, suh, k, xr);
#endif
    x3x::rot_in(x, suh, k, xr);   // (arm64: the header's scalar reference form, which is what x3_rot_in_512 mirrors)
}
bool x3_fast(int K2) { return form() == kAvx512 && K2 >= 2 && K2 <= 8; }
void x3_chain(const uint32_t* tr, int k, int n, int K2, const float* xr, int n0, int j, float* part) {
#if defined(__x86_64__) || defined(_M_X64)
    if (x3_fast(K2)) return x3_chain_512(tr, k, n, K2, xr, n0, j, part);
#endif
    x3_chain_scalar(tr, k, n, K2, xr, n0, j, part);
}
void x3_finish(const float* parts, const uint16_t* svh, int n0, float* y) {
#if defined(__x86_64__) || defined(_M_X64)
    if (form() == kAvx512) return x3_finish_512(parts, svh, n0, y);
#endif
    x3_finish_scalar(parts, svh, n0, y);
}
void x3_block(const uint32_t* tr, const uint16_t* svh, int k, int n, int K2, const float* xr, int n0, float* y) {
    float parts[4 * 128];
    for (int j = 0; j < 4; ++j) x3_chain(tr, k, n, K2, xr, n0, j, parts + 128 * j);
    x3_finish(parts, svh, n0, y);
}

void x3_expert(const LayerW& L, const uint8_t* b, const float* x, int C, int F, float gcap, float ucap, float* h,
               float* y) {
    std::vector<float> xr((size_t) std::max(C, F)), g((size_t) F), u((size_t) F);
    auto mat = [&](int r, const float* in, int kin, int nout, float* out) {
        x3_rot_in(in, (const uint16_t*) (b + L.x3_suh[r]), kin, xr.data());
        for (int n0 = 0; n0 < nout; n0 += 128)
            x3_block((const uint32_t*) (b + L.x3_tr[r]), (const uint16_t*) (b + L.x3_svh[r]), kin, nout, L.x3_k2[r],
                     xr.data(), n0, out + n0);
    };
    mat(0, x, C, F, g.data());
    mat(1, x, C, F, u.data());
    for (int f = 0; f < F; ++f) h[f] = x::swiglu(x::mul(g[f], 1.0f), x::mul(u[f], 1.0f), gcap, ucap);
    mat(2, h, F, C, y);
}

void rows(int ty, const uint8_t* W, int K, int r0, int r1, const float* x, float* out) {
    const int f = form();
#if defined(__x86_64__) || defined(_M_X64)
    // (upstream's iq kernels are AVX-512 / AVX2: on arm64 the IQ types take ik2_exact.h's scalar row_dot below)
    if (x::iq_type(ty)) return iq_rows(f, ty, W, K, r0, r1, x, out);
    if (f == kAvx512) return ty == x::kNVFP4 ? nvfp4_512(W, K, r0, r1, x, out) : q8_512(W, K, r0, r1, x, out);
    if (f == kAvx2) return ty == x::kNVFP4 ? nvfp4_256(W, K, r0, r1, x, out) : q8_256(W, K, r0, r1, x, out);
#endif
    rows_scalar(ty, W, K, r0, r1, x, out);
}
const char* rows_form() {
    const int f = form();
    return f == kAvx512 ? "avx512" : f == kAvx2 ? "avx2" : "scalar";
}
bool rows_force(const char* name) {
    const int have = detect();
    const int want = !std::strcmp(name, "avx512") ? kAvx512 : !std::strcmp(name, "avx2") ? kAvx2 : kScalar;
    if (want > have) return false;
    g_form = want;
    return true;
}

// ---- the NUMA placement
namespace {
int g_parts = 1;   // (the last place()'s nodes)
std::string slurp(const std::string& p) {
    std::ifstream f(p);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}
// the nodes with CPUs, in order (hy4::Lane's node q is the q-th of them), and each one's CPUs
std::vector<std::pair<int, std::vector<int>>> cpu_nodes() {
    std::vector<std::pair<int, std::vector<int>>> v;
#if defined(__linux__)
    for (int n = 0; n < 64; ++n) {
        const std::string cl = slurp("/sys/devices/system/node/node" + std::to_string(n) + "/cpulist");
        std::vector<int> cpus;
        std::stringstream ss(cl);
        for (std::string part; std::getline(ss, part, ',');) {
            if (part.empty() || part == "\n") continue;
            const size_t dash = part.find('-');
            const int a = std::atoi(part.c_str()), b = dash == std::string::npos ? a : std::atoi(part.c_str() + dash + 1);
            for (int c = a; c <= b; ++c) cpus.push_back(c);
        }
        if (!cpus.empty()) v.push_back({n, cpus});
    }
#endif
    return v;
}
#if defined(__linux__)
// a node's RAM the kernel could hand a bound allocation: free plus its page cache (bytes)
size_t node_room(int n) {
    const std::string m = slurp("/sys/devices/system/node/node" + std::to_string(n) + "/meminfo");
    auto kb = [&](const char* k) -> size_t {
        const size_t at = m.find(k);
        return at == std::string::npos ? 0 : (size_t) std::strtoull(m.c_str() + at + std::strlen(k), nullptr, 10) * 1024;
    };
    return kb("MemFree:") + kb("Active(file):") + kb("Inactive(file):");
}
#endif
}  // namespace

int numa_parts() {
    if (const char* e = std::getenv("IK2_LANE_NUMA"); e && !std::atoi(e)) return 1;
    // (worked out once, on the first caller's thread - the load's, before any thread is pinned.  A process kept to
    //  part of the PC's CPUs - taskset, a container's CPU set - gets no placement: its lane cannot sit on every node,
    //  and rows placed on a node without workers are only further away)
    static const int parts = [] {
        const auto nodes = cpu_nodes();
        const int n = (int) nodes.size();
        if (n < 2) return 1;
#if defined(__linux__)
        cpu_set_t cs;
        CPU_ZERO(&cs);
        if (sched_getaffinity(0, sizeof cs, &cs) == 0)
            for (const auto& nd : nodes)
                for (int c : nd.second)
                    if (c < CPU_SETSIZE && !CPU_ISSET(c, &cs)) return 1;
#endif
        return n;
    }();
    return parts;
}

int place(const std::vector<Span>& spans) {
    g_parts = 1;
#if defined(__linux__) && defined(SYS_set_mempolicy)
    const int parts = numa_parts();
    if (parts < 2 || spans.empty()) return 1;
    const auto nodes = cpu_nodes();
    std::vector<size_t> need((size_t) parts, 0);
    for (const Span& s : spans) need[(size_t) (s.node % parts)] += s.bytes;
    std::vector<std::thread> th;
    for (int q = 0; q < parts; ++q) {
        const int node = nodes[(size_t) q].first;
        const std::vector<int>& cpus = nodes[(size_t) q].second;
        // (bound where the node can hold its share - its page cache given up for it; preferred where it cannot,
        //  a bound allocation there ending in the OOM killer)
        const bool bind = node_room(node) > need[(size_t) q] + need[(size_t) q] / 8 + ((size_t) 1 << 30);
        const int nt = std::max(1, std::min(24, (int) cpus.size() / 2));   // (a thread a core: page faults are the work)
        for (int t = 0; t < nt; ++t)
            th.emplace_back([&spans, &cpus, parts, q, node, bind, nt, t] {
                cpu_set_t cs;
                CPU_ZERO(&cs);
                for (int c : cpus)
                    if (c < CPU_SETSIZE) CPU_SET(c, &cs);
                pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
                const unsigned long mask = 1ul << node;
                syscall(SYS_set_mempolicy, bind ? 2 /* MPOL_BIND */ : 1 /* MPOL_PREFERRED */, &mask, 64ul + 1);
                int i = 0;
                for (const Span& s : spans) {
                    if (s.node % parts != q || (i++ % nt) != t) continue;
                    // (the span's pages populated as written - one call, no fault a page - on this thread's node;
                    //  a kernel without MADV_POPULATE_WRITE (5.14): each page written once.  Nothing is in them yet:
                    //  place() runs before the reads)
                    const uintptr_t a = (uintptr_t) s.p & ~(uintptr_t) 4095, b = ((uintptr_t) s.p + s.bytes + 4095) & ~(uintptr_t) 4095;
                    if (madvise((void*) a, b - a, 23 /* MADV_POPULATE_WRITE */) == 0) continue;
                    for (uintptr_t p = a; p < b; p += 4096) *(volatile uint8_t*) p = 0;
                }
            });
    }
    for (auto& t : th) t.join();
    g_parts = parts;
    return parts;
#else
    (void) spans;
    return 1;
#endif
}

double on_node(const void* p, size_t bytes, int node) {
#if defined(__linux__) && defined(SYS_move_pages)
    const uintptr_t a = (uintptr_t) p & ~(uintptr_t) 4095, b = ((uintptr_t) p + bytes + 4095) & ~(uintptr_t) 4095;
    const size_t n = (b - a) / 4096, m = std::min<size_t>(64, n);
    if (m == 0) return -1.0;
    std::vector<void*> pg(m);
    std::vector<int> st(m, -1);
    for (size_t i = 0; i < m; ++i) pg[i] = (void*) (a + (n * i / m) * 4096);
    if (syscall(SYS_move_pages, 0, (unsigned long) m, pg.data(), nullptr, st.data(), 0) != 0) return -1.0;
    const auto nodes = cpu_nodes();
    const int id = node < (int) nodes.size() ? nodes[(size_t) node].first : node;
    size_t on = 0, known = 0;
    for (int s : st)
        if (s >= 0) ++known, on += s == id;
    return known ? (double) on / (double) known : -1.0;
#else
    (void) p;
    (void) bytes;
    (void) node;
    return -1.0;
#endif
}

// ---- the server
namespace {
// (a piece's rows: ~84 pieces a visit's expert, gate / up then down - small enough that a visit's 2-6 experts
//  spread evenly over a 38-thread lane)
constexpr int kGuRows = 32, kDownRows = 48;
// the part (node) of R rows over n parts that row r is in
int part_of(int r, int R, int n) {
    int q = 0;
    while (q + 1 < n && r >= part_row(q + 1, R, n)) ++q;
    return q;
}
}

Server::Server(int threads, int C, int F, float gcap, float ucap, std::vector<LayerW> layers, void* job, void* done)
    : C_(C), F_(F), gcap_(gcap), ucap_(ucap), L_(std::move(layers)), job_((uint8_t*) job), done_((uint8_t*) done) {
    (void) rows_form();   // (the CPU's form decided before the workers use it)
    lane_ = std::make_unique<hy4::Lane>(threads);
    h_.assign((size_t) k::kOffMaxK * F_, 0.0f);
    us_[0].store(0.0), us_[1].store(0.0);
    parts_setup();
    th_ = std::thread([this] { loop(); });
}
void Server::parts_setup() {
    parts_ = g_parts;
    gu_node_.clear(), d_node_.clear();
    if (parts_ < 2) return;
    const int pg = (F_ + kGuRows - 1) / kGuRows, pd = (C_ + kDownRows - 1) / kDownRows;
    for (int k = 0; k < k::kOffMaxK; ++k) {
        for (int p = 0; p < pg; ++p) gu_node_.push_back(part_of(p * kGuRows, F_, parts_));
        for (int p = 0; p < pd; ++p) d_node_.push_back(part_of(p * kDownRows, C_, parts_));
    }
}
void Server::set_threads(int n) {
    lane_.reset();
    lane_ = std::make_unique<hy4::Lane>(n);
}
Server::~Server() {
    quit_.store(true);
    if (th_.joinable()) th_.join();
    if (std::getenv("IK2_LANE_LOG"))
        for (size_t i = 0; i < hist_.size(); ++i)
            if (hist_[i].n)
                std::printf("lane jobs of %zu experts: %llu, %.0f us on average (gate / up %.0f), %.0f at most\n", i + 1,
                            hist_[i].n, hist_[i].sum / (double) hist_[i].n, hist_[i].gu / (double) hist_[i].n, hist_[i].max);
}
int Server::threads() const { return lane_->threads() + 1; }
void Server::set_active(int n) { lane_->set_active(n - 1); }
int Server::active() const { return lane_->active() + 1; }
int logical_cpus() { return hy4::Lane::cpus(); }
bool cpu_times(double& all_us, double& self_us) { return hy4::cpu_times(all_us, self_us); }
bool cpu_times_own(double& all_us, double& self_us, bool& exact) { return hy4::cpu_times_own(all_us, self_us, exact); }
void relax() {
#if defined(__x86_64__) || defined(_M_X64)
    // (by the clock: a pause is ~140 cycles on some CPUs and ~10 on others)
    const auto t0 = std::chrono::steady_clock::now();
    do {
        for (int i = 0; i < 16; ++i) _mm_pause();
    } while (std::chrono::steady_clock::now() - t0 < std::chrono::microseconds(20));
#else
    std::this_thread::yield();
#endif
}
double Server::us_expert(int fmt) const { return us_[fmt & 1].load(); }

void Server::compute(int layer, const int* e, const float* sg, const float* su, int n, const float* xin, float* y) {
    const LayerW& Ly = L_[(size_t) layer];
    const int pg = (F_ + kGuRows - 1) / kGuRows, pd = (C_ + kDownRows - 1) / kDownRows;
    const auto t0 = std::chrono::steady_clock::now();
    if (Ly.x3) {   // (an EXL3 pack's layer: ik2_exact_x3.h's sums in pieces of one chain of 128 outputs - the last of a
                   //  block's four chains finishes it (the chains' sum and the transform), the second of gate / up its
                   //  SwiGLU: the same values whichever worker does what)
        const int nbg = F_ / 128, nbd = C_ / 128;
        static std::atomic<unsigned long long> x3jobs{0};
        const unsigned long long job = ++x3jobs;
        if (x3p_.size() < (size_t) n * std::max(2 * nbg, nbd) * 512) x3p_.resize((size_t) k::kOffMaxK * std::max(2 * nbg, nbd) * 512);
        if (x3g_.size() < (size_t) n * 2 * F_) x3g_.resize((size_t) k::kOffMaxK * 2 * F_);
        const size_t ncnt = (size_t) k::kOffMaxK * std::max(2 * nbg + nbg, nbd);
        if (!x3c_) x3c_.reset(new std::atomic<int>[ncnt]);
        for (size_t i = 0; i < (size_t) n * (2 * nbg + nbg); ++i) x3c_[i].store(0, std::memory_order_relaxed);
        // (a piece's input rotation kept by the worker for the job's next piece of the same expert and matrix)
        auto rot = [&](int k, int r, const float* xv, int len) -> const float* {
            struct Rot {
                unsigned long long job = 0;
                int key = -1;
                std::vector<float> v;
            };
            thread_local Rot cache[3];
            Rot& R = cache[r];
            if (R.v.size() < (size_t) len) R.v.resize((size_t) len), R.job = 0;
            if (R.job != job || R.key != k) {
                const uint8_t* base = Ly.base + (size_t) e[k] * Ly.stride;
                x3_rot_in(xv, (const uint16_t*) (base + Ly.x3_suh[r]), len, R.v.data());
                R.job = job, R.key = k;
            }
            return R.v.data();
        };
        auto tr_of = [&](int k, int r) { return (const uint32_t*) (Ly.base + (size_t) e[k] * Ly.stride + Ly.x3_tr[r]); };
        auto svh_of = [&](int k, int r) { return (const uint16_t*) (Ly.base + (size_t) e[k] * Ly.stride + Ly.x3_svh[r]); };
        std::atomic<int>* cnt = x3c_.get();
        lane_->parallel_for(n * 2 * nbg * 4, [&](int p) {   // (gate / up: piece = chain j of (k, r, block b))
            const int j = p & 3, q = p >> 2, b = q % nbg, r = (q / nbg) & 1, k = q / (2 * nbg);
            float* part = x3p_.data() + ((size_t) (k * 2 + r) * nbg + b) * 512;
            x3_chain(tr_of(k, r), C_, F_, Ly.x3_k2[r], rot(k, r, xin, C_), b * 128, j, part + 128 * j);
            if (cnt[(k * 2 + r) * nbg + b].fetch_add(1, std::memory_order_acq_rel) != 3) return;
            float* g = x3g_.data() + (size_t) (k * 2 + r) * F_ + (size_t) b * 128;
            x3_finish(part, svh_of(k, r), b * 128, g);
            if (cnt[(size_t) n * 2 * nbg + (size_t) k * nbg + b].fetch_add(1, std::memory_order_acq_rel) != 1) return;
            const float* gg = x3g_.data() + (size_t) (k * 2) * F_ + (size_t) b * 128;
            const float* uu = gg + F_;
            float* h = h_.data() + (size_t) k * F_ + (size_t) b * 128;
            for (int i = 0; i < 128; ++i) h[i] = x::swiglu(x::mul(gg[i], sg[k]), x::mul(uu[i], su[k]), gcap_, ucap_);
        }, nullptr);
        t_gu_ = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        for (size_t i = 0; i < (size_t) n * nbd; ++i) cnt[i].store(0, std::memory_order_relaxed);
        lane_->parallel_for(n * nbd * 4, [&](int p) {   // (down: piece = chain j of (k, block b))
            const int j = p & 3, q = p >> 2, b = q % nbd, k = q / nbd;
            float* part = x3p_.data() + ((size_t) k * nbd + b) * 512;
            x3_chain(tr_of(k, 2), F_, C_, Ly.x3_k2[2], rot(k, 2, h_.data() + (size_t) k * F_, F_), b * 128, j, part + 128 * j);
            if (cnt[k * nbd + b].fetch_add(1, std::memory_order_acq_rel) != 3) return;
            x3_finish(part, svh_of(k, 2), b * 128, y + (size_t) k * C_ + (size_t) b * 128);
        }, nullptr);
        return;
    }
    // A piece's input read from the worker's own copy, made once a job and expert: the same values, so the same
    // bits.  The down pieces' input is the h the gate / up pieces have just written from every core: read in place,
    // a job's down pieces ran several times slower on all workers at once while those lines were still passed
    // between the cores (one-expert jobs mostly, in some starts and not in others; on two sockets ~5x on every
    // job).  The gate / up pieces' x is written by the GPU alone: copied only with the experts over the NUMA nodes
    // (place()), where its lines are shared across the sockets.
    const bool own = parts_ > 1;
    static std::atomic<unsigned long long> jobs{0};   // (every lane's jobs: a number names one job's input)
    const unsigned long long job = ++jobs;
    auto local = [&](const float* v, int len, int k) -> const float* {
        struct Own {
            unsigned long long job = 0;
            int k = 0;
            std::vector<float> buf;
        };
        thread_local Own o;
        if (o.buf.size() < (size_t) len + 16) o.buf.resize((size_t) len + 16), o.job = 0;
        float* b = (float*) (((uintptr_t) o.buf.data() + 63) & ~(uintptr_t) 63);
        if (o.job != job || o.k != k) {
            std::memcpy(b, v, (size_t) len * 4);
            o.job = job, o.k = k;
        }
        return b;
    };
    lane_->parallel_for(n * pg, [&](int p) {
        const int k = p / pg, r0 = (p % pg) * kGuRows, r1 = std::min(F_, r0 + kGuRows);
        const uint8_t* base = Ly.base + (size_t) e[k] * Ly.stride;
        const float* xv = own ? local(xin, C_, -1) : xin;
        float g[kGuRows], u[kGuRows];
        rows(Ly.ty_gu, base, C_, r0, r1, xv, g);
        rows(Ly.ty_gu, base + Ly.off_up, C_, r0, r1, xv, u);
        float* h = h_.data() + (size_t) k * F_;
        for (int r = r0; r < r1; ++r)
            h[r] = x::swiglu(x::mul(g[r - r0], sg[k]), x::mul(u[r - r0], su[k]), gcap_, ucap_);
    }, parts_ > 1 ? &gu_node_ : nullptr);
    t_gu_ = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    lane_->parallel_for(n * pd, [&](int p) {
        const int k = p / pd, r0 = (p % pd) * kDownRows, r1 = std::min(C_, r0 + kDownRows);
        const uint8_t* base = Ly.base + (size_t) e[k] * Ly.stride + Ly.off_down;
        const float* hk = h_.data() + (size_t) k * F_;
        rows(Ly.ty_d, base, F_, r0, r1, local(hk, F_, k), y + (size_t) k * C_ + r0);
    }, parts_ > 1 ? &d_node_ : nullptr);
}

double Server::time_experts(int layer, const int* e, int n, const float* xin, int reps) {
    std::vector<float> sg((size_t) n, 1.0f), y((size_t) n * C_);
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        compute(layer, e, sg.data(), sg.data(), n, xin, y.data());
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
    }
    return best / n;
}

void Server::run(uint32_t seq) {
    const auto* J = (const k::LaneJob*) job_;
    const int n = (int) std::min<uint32_t>(J->n, (uint32_t) k::kOffMaxK);
    const int layer = J->layer;
    int e[k::kOffMaxK];
    float sg[k::kOffMaxK], su[k::kOffMaxK];
    for (int i = 0; i < n; ++i) e[i] = J->e[i], sg[i] = J->sg[i], su[i] = J->su[i];
    const auto t0 = std::chrono::steady_clock::now();
    compute(layer, e, sg, su, n, (const float*) (job_ + k::kLaneJobX), (float*) (done_ + k::kLaneDoneY));
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    const int fmt = L_[(size_t) layer].fmt & 1;
    if (n > 0 && n <= k::kOffMaxK) {   // (IK2_LANE_LOG: a job's time by its size)
        Hist& hh = hist_[(size_t) n - 1];
        ++hh.n, hh.sum += us, hh.gu += t_gu_, hh.max = std::max(hh.max, us);
    }
    // (an expert's share: past the round trip the split already counts once a job - 30 us, LaneCost::lat - so small
    //  jobs do not make the lane look slower an expert than it is and push its share onto the bus)
    const double old = us_[fmt].load(), per = std::max(0.25 * us, us - 30.0) / std::max(1, n);
    us_[fmt].store(old > 0 ? 0.9 * old + 0.1 * per : per);
    n_done_.fetch_add((unsigned long long) n);
    std::atomic_thread_fence(std::memory_order_release);
    *(volatile uint32_t*) done_ = seq;
}

void Server::loop() {
    uint32_t last = *(volatile uint32_t*) job_;
    auto idle_since = std::chrono::steady_clock::now();
    while (!quit_.load(std::memory_order_relaxed)) {
        const uint32_t seq = *(volatile uint32_t*) job_;
        if (seq != last) {
            last = seq;
            std::atomic_thread_fence(std::memory_order_acquire);
            run(seq);
            idle_since = std::chrono::steady_clock::now();
            continue;
        }
        // (no job: spin for 20 ms after the last one - a token's visits come a fraction of a millisecond apart -
        //  then nap, longer once idle for a second)
        const double idle = std::chrono::duration<double>(std::chrono::steady_clock::now() - idle_since).count();
        if (idle < 0.02) {
            maya_cpu_pause();
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(idle < 1.0 ? 50 : 500));
        }
    }
}

}  // namespace ik2::lane
