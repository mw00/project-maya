// src/ds4/ds4_iq_cpu.cpp - a GGUF's low-bit experts on the CPU lane (see ds4_gguf_cpu.hpp): the GLM CPU lane's native
// experts (src/kernels/cpu/native_expert.cpp), whose arithmetic is ggml-cpu's - and for IQ3_XXS / IQ3_S (Maya-S's
// down, Maya-M's gate / up / down), the IQ2s and IQ4_XS rows of our own, the same numbers bit for bit, faster.  On a
// CPU with AVX but not AVX2 (Sandy / Ivy Bridge) the IQ2_XXS / IQ2_S / IQ3_XXS / IQ3_S rows in 128-bit integer form,
// from the call's token count where they time faster than ggml-cpu's dot (iq_rows_avx1).
#include "ds4_gguf_cpu.hpp"
#include "ds4_cpu_prepare_rows.hpp"

#if defined(MAYA_NATIVE_EXPERTS)
#include "maya/kernels/cpu/iq2v_rows.hpp"
#include "maya/kernels/cpu/iq3v_rows.hpp"
#include "maya/kernels/cpu/native_expert.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#include "ggml-cpu.h"
#include "ggml.h"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <random>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <vector>
#include <atomic>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64)
#define IQ_X86 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif
#if defined(IQ_X86) && (defined(__GNUC__) || defined(__clang__))
#define IQ_AVX2 __attribute__((target("avx2,fma")))
#define IQ_AVX1 __attribute__((target("avx,sse4.1,ssse3")))
#else
#define IQ_AVX2
#define IQ_AVX1
#endif

namespace maya::ds4::gguf {

#if defined(MAYA_NATIVE_EXPERTS)
namespace kc = maya::kernels::cpu;
namespace {
kc::NativeFmt native(const IqCpu& f) {   // (the fields the rows read; no lookups)
    kc::NativeFmt n;
    n.gu_type = f.tg;
    n.d_type = f.td;
    n.gu_act = f.gu_act;
    n.d_act = f.d_act;
    n.n_embd = f.n_embd;
    n.n_ff = f.n_ff;
    n.gu_row = f.gu_row;
    n.d_row = f.d_row;
    n.up_off = f.gu_row * (size_t) f.n_ff;
    n.down_off = 2 * n.up_off;
    n.bytes = n.down_off + f.d_row * (size_t) f.n_embd;
    n.act_bytes = f.act_bytes;
    n.h_bytes = f.h_bytes;
    return n;
}

// ---- what this CPU runs: AVX2 + FMA (the OS saving the YMM state), and AVX-512 F / BW + VBMI with BMI2 (the ZMM state);
// x512: AVX-512 F / BW / VL / DQ with BMI2 (no VBMI: Skylake-SP Xeons too), pop512: and VPOPCNTDQ; avx1: AVX with
// SSSE3 and SSE4.1 and the YMM state, without AVX2 / FMA (Sandy / Ivy Bridge: iq_rows_avx1)
struct IqCpuIsa {
    bool avx2 = false, w512 = false, bmi2 = false, f16c = false, x512 = false, pop512 = false, avx1 = false;
    bool vnni256 = false, z512 = false;   // AVX-VNNI; AVX-512 F BW VL DQ VBMI BITALG VNNI (IQ2_XXS's 512-bit form)
};
IqCpuIsa iq_isa() {
    IqCpuIsa c;
#if defined(IQ_X86)
    unsigned r[4] = {0, 0, 0, 0};
    auto cpuid = [&](unsigned leaf, unsigned sub) {
#if defined(_MSC_VER)
        int x[4];
        __cpuidex(x, (int) leaf, (int) sub);
        for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
        __cpuid_count(leaf, sub, r[0], r[1], r[2], r[3]);
#endif
    };
    cpuid(0, 0);
    if (r[0] < 7) return c;
    cpuid(1, 0);
    if (!((r[2] >> 27) & 1u) || !((r[2] >> 28) & 1u)) return c;   // OSXSAVE, AVX
    const bool fma = (r[2] >> 12) & 1u, sse41_ssse3 = ((r[2] >> 19) & 1u) && ((r[2] >> 9) & 1u);
    const bool f16c = (r[2] >> 29) & 1u;
#if defined(_MSC_VER)
    const unsigned long long xcr0 = _xgetbv(0);
#else
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    const unsigned long long xcr0 = ((unsigned long long) hi << 32) | lo;
#endif
    if ((xcr0 & 0x6) != 0x6) return c;
    cpuid(7, 0);
    c.avx2 = fma && ((r[1] >> 5) & 1u);   // (with FMA, as before)
    c.avx1 = !c.avx2 && sse41_ssse3;
    c.bmi2 = (r[1] >> 8) & 1u;
    c.f16c = f16c && c.avx2;   // (IQ1_S's rows: every FMA3 CPU has it)
    c.w512 = c.avx2 && (xcr0 & 0xE6) == 0xE6 && ((r[1] >> 16) & 1u) && ((r[1] >> 30) & 1u) && ((r[2] >> 1) & 1u) &&
             ((r[1] >> 8) & 1u);   // AVX-512 F, BW, VBMI; BMI2
    c.x512 = c.avx2 && (xcr0 & 0xE6) == 0xE6 && ((r[1] >> 16) & 1u) && ((r[1] >> 17) & 1u) && ((r[1] >> 30) & 1u) &&
             ((r[1] >> 31) & 1u) && ((r[1] >> 8) & 1u);   // AVX-512 F, DQ, BW, VL; BMI2
    c.pop512 = c.x512 && ((r[2] >> 14) & 1u);              // AVX-512 VPOPCNTDQ
    c.z512 = c.x512 && c.w512 && ((r[2] >> 12) & 1u) && ((r[2] >> 11) & 1u);   // and VBMI, BITALG, VNNI
    cpuid(7, 1);
    c.vnni256 = c.avx2 && ((r[0] >> 4) & 1u);              // AVX-VNNI
#endif
    return c;
}
const IqCpuIsa& isa() {
    static const IqCpuIsa c = iq_isa();
    return c;
}

// ---- the CPU's vendor (AMD or Hygon) and family (0x17 Zen / Zen+ / Zen 2, 0x19 Zen 3 / Zen 4, 0x1A Zen 5); fam 0 on
// any other vendor
struct CpuFam {
    bool amd = false, hygon = false;
    unsigned fam = 0;
};
CpuFam cpu_fam() {
    CpuFam f;
#if defined(IQ_X86)
    unsigned r[4] = {0, 0, 0, 0};
    auto cpuid = [&](unsigned leaf) {
#if defined(_MSC_VER)
        int x[4];
        __cpuidex(x, (int) leaf, 0);
        for (int i = 0; i < 4; ++i) r[i] = (unsigned) x[i];
#else
        __cpuid_count(leaf, 0, r[0], r[1], r[2], r[3]);
#endif
    };
    cpuid(0);
    char v[13];
    std::memcpy(v, &r[1], 4);   // (the vendor: ebx, edx, ecx)
    std::memcpy(v + 4, &r[3], 4);
    std::memcpy(v + 8, &r[2], 4);
    v[12] = 0;
    f.amd = std::strcmp(v, "AuthenticAMD") == 0;
    f.hygon = std::strcmp(v, "HygonGenuine") == 0;
    if ((!f.amd && !f.hygon) || r[0] < 1) return CpuFam{};
    cpuid(1);
    const unsigned base = (r[0] >> 8) & 0xfu;
    f.fam = base == 0xfu ? base + ((r[0] >> 20) & 0xffu) : base;
#endif
    return f;
}

// ---- CPUs whose BMI2 pdep / pext run in microcode: AMD family 17h (Zen, Zen+, Zen 2) and Hygon's family 18h (Zen's
// design) - one pdep there takes hundreds of cycles against one elsewhere (Intel since Haswell, Zen 3 and later).
// ggml-cpu builds IQ1_S's grid indices by pdep wherever it is compiled with BMI2 (-march=native, or the portable
// build's GGML_BMI2), so a Zen 2 CPU lane spent most of an IQ1_S expert there.
bool pdep_slow_cpu() {
    const CpuFam f = cpu_fam();
    return f.amd ? f.fam == 0x17u : f.hygon && f.fam == 0x18u;
}
// IQ1_S's own rows (none of them take pdep) on every setup (the one-GPU path's switch, iq_cpu_iq1s_rows, does not turn
// them off) and without timing them against ggml-cpu's dot, whose pdep runs in microcode here.  DS4_IQ1_PDEP=0 forces
// it on any CPU (tests); =1 keeps the measured choice (ours where they time faster, while iq_cpu_iq1s_rows allows);
// unset: 0 on the CPUs above
bool iq1_no_pdep() {
    static const bool v = [] {
        const char* e = std::getenv("DS4_IQ1_PDEP");
        if (e != nullptr && e[0] != '\0') return std::atoi(e) == 0;
        return pdep_slow_cpu();
    }();
    return v;
}

// ---- IQ3_XXS / IQ3_S rows of our own.  ggml-cpu's AVX2 dots build each 32-value chunk's grid magnitudes from eight
// scalar table loads and inserts, and redo it for every token; here the grid comes in with one vpgatherdd from the
// same table, the signs are built in registers (the GLM rows' sgn7_vec / sgn_vec), and every token of a call applies
// the decoded chunk.  The arithmetic is ggml's to the bit: the same exact int32 lanes per block (lane l: the chunks'
// grid entries l, each times its 2 s + 1), then for each block fma(d_x d_y, lanes, acc) and hsum_float_8 (IQ3_XXS:
// times 0.25) - checked against ggml-cpu's own dot once per type (iq3_check), else ggml's rows are used.
inline float h2f(uint16_t h) {   // F16 -> F32, exactly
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
inline uint32_t u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

#if defined(IQ_X86)
IQ_AVX2 inline float hsum_ggml(__m256 x) {   // ggml's hsum_float_8, the same additions in the same order
    __m128 r = _mm256_extractf128_ps(x, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}
// IQ2_S / IQ3_S: 32 explicit sign bits -> 32 bytes of -1 / +1 (ggml's bit selector)
IQ_AVX2 inline __m256i sgn32(uint32_t m) {
    const __m256i sh = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,   //
                                        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i sel = _mm256_set1_epi64x((long long) 0x8040201008040201ull);
    const __m256i b = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int) m), sh), sel);
    return _mm256_or_si256(_mm256_cmpeq_epi8(b, sel), _mm256_set1_epi8(1));
}
// table entries into a vector without the shuffle port (ggml's _mm256_set_epi64x / _epi32 of table loads ends up in
// inserts, one shuffle each; here each entry is a broadcast load and the lanes are put together by dword blends)
IQ_AVX2 inline __m256i bq(const void* p) { return _mm256_castpd_si256(_mm256_broadcast_sd((const double*) p)); }
IQ_AVX2 inline __m256i bd(const void* p) { return _mm256_castps_si256(_mm256_broadcast_ss((const float*) p)); }
IQ_AVX2 inline __m256i tab4(const uint64_t* t, unsigned a, unsigned b, unsigned c, unsigned d) {   // qwords t[a] t[b] t[c] t[d]
    return _mm256_blend_epi32(_mm256_blend_epi32(bq(t + a), bq(t + b), 0x0C), _mm256_blend_epi32(bq(t + c), bq(t + d), 0xC0),
                              0xF0);
}
IQ_AVX2 inline __m256i tab8(const uint32_t* t, const unsigned* i) {   // dwords t[i[0]] .. t[i[7]]
    const __m256i a = _mm256_blend_epi32(bd(t + i[0]), bd(t + i[1]), 0x02), b = _mm256_blend_epi32(bd(t + i[2]), bd(t + i[3]), 0x08);
    const __m256i c = _mm256_blend_epi32(bd(t + i[4]), bd(t + i[5]), 0x20), e = _mm256_blend_epi32(bd(t + i[6]), bd(t + i[7]), 0x80);
    return _mm256_blend_epi32(_mm256_blend_epi32(a, b, 0x0C), _mm256_blend_epi32(c, e, 0xC0), 0xF0);
}
// the 8 sign bytes (-1 / +1) of each 7-bit sign index with its parity bit: ggml's keven_signs_q2xs, as +-1 bytes
alignas(64) uint64_t g_ks64[128];
void build_ks64() {
    for (int i = 0; i < 128; ++i) {
        int par = 0;
        for (int b = 0; b < 7; ++b) par ^= (i >> b) & 1;
        const int s = i | (par << 7);
        uint64_t v = 0;
        for (int j = 0; j < 8; ++j) v |= (uint64_t) (((s >> j) & 1) ? 0xFFu : 0x01u) << (8 * j);
        g_ks64[i] = v;
    }
}
IQ_AVX2 inline __m256i sgn7t(uint32_t w) {   // a chunk's four 7-bit sign indices (bits 0..27 of w)
    return tab4(g_ks64, w & 127u, (w >> 7) & 127u, (w >> 14) & 127u, (w >> 21) & 127u);
}
IQ_AVX2 inline __m256i sc16(int a, int b) {   // int16 lanes 0-7 a (values 0-15), 8-15 b (values 16-31)
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_set1_epi16((short) a)), _mm_set1_epi16((short) b), 1);
}
bool g_gather18 = false, g_gather21 = false;   // the IQ3_XXS / IQ3_S grids by vpgatherdd (own(): if faster here)
// IQ2_XXS's grid entry with its signs applied, for every grid index g and sign index i, at g << 7 | i (256 KB, built on
// first use): one lookup instead of two; the products are then (q8 + 128) x signed grid less 128 x the grid's pair sums
// (vpmaddubsw takes u8 x s8), the same integers as ggml's |grid| x signed q8
alignas(64) uint64_t g_ct2x[256 * 128];
bool g_ct16 = false;   // (own(): if faster here)
// the AVX1 rows' constants as table loads (Ivy Bridge issues its vector shuffles on one port only; a broadcast is a
// vmovd and two of them, a sign expansion a broadcast and a pshufb): a scale's 8 int16 lanes 2 s + 1, and an explicit
// 8-bit sign mask's 8 bytes of -1 / +1 (IQ2_S, IQ3_S).  The rows' integer products and sums are unchanged, so are the
// bits.  One thread on a Xeon E5-2697 v2, ns a row and token at 1 / 2 / 4 tokens: IQ2_S -10% / -9% / -8%, IQ3_S
// -3% / -5% / -3%, IQ2_XXS and IQ3_XXS -1% to -3%
alignas(16) int16_t g_c16[16][8];
alignas(64) uint64_t g_sg8[256];
void build_avx1_tabs() {
    for (int c = 0; c < 16; ++c)
        for (int j = 0; j < 8; ++j) g_c16[c][j] = (int16_t) (2 * c + 1);
    for (int m = 0; m < 256; ++m) {
        uint64_t v = 0;
        for (int j = 0; j < 8; ++j) v |= (uint64_t) (((m >> j) & 1) ? 0xFFu : 0x01u) << (8 * j);
        g_sg8[m] = v;
    }
}
void build_ct2x() {
    for (int g = 0; g < 256; ++g)
        for (int i = 0; i < 128; ++i) {
            const uint64_t sg = g_ks64[i];   // (+-1 bytes)
            uint64_t v = 0;
            for (int j = 0; j < 8; ++j) {
                const int gb = (int) ((iq2xxs_grid[g] >> (8 * j)) & 255u);
                const int sb = ((sg >> (8 * j)) & 255u) == 0xFFu ? -gb : gb;
                v |= (uint64_t) (uint8_t) (int8_t) sb << (8 * j);
            }
            g_ct2x[(size_t) g << 7 | (size_t) i] = v;
        }
}

// rows [r0, r1) (out[t][r - r0]) of NT tokens; TY 16 = IQ2_XXS, 22 = IQ2_S, 18 = IQ3_XXS, 21 = IQ3_S.  A pair of
// 32-value chunks a step: grid magnitudes g1 / g2, sign vectors s1 / s2 (-1 / +1), scales c1 / c2 - decoded once - then
// every token: q8 times the signs, vpmaddubsw against the grid, vpmaddwd by the scales, into ggml's 8 int32 lanes
template <int TY, int NT>
IQ_AVX2 void iq_rows_avx2(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0,
                          int r1) {
    const __m256i sub = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const bool gat = TY == 18 ? g_gather18 : TY == 21 ? g_gather21 : false;
    const bool ct = TY == 16 && g_ct16;
    const __m256i k80 = _mm256_set1_epi8((char) 0x80);
    constexpr float K = TY == 18 ? 0.25f : TY == 21 ? 1.0f : 0.125f;
    constexpr size_t BB = TY == 16 ? sizeof(block_iq2_xxs) : TY == 22 ? sizeof(block_iq2_s) :
                          TY == 18 ? sizeof(block_iq3_xxs) : sizeof(block_iq3_s);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t) i * BB;
            __m256i sumi[NT];
            for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            for (int ib = 0; ib < QK_K / 32; ib += 2) {
                __m256i g1, g2, s1, s2, c1, c2;
                if (TY == 16) {   // IQ2_XXS: per chunk a word of 4 grid indices, a word of 4 sign indices + the scale
                    const uint8_t* q = blk + 2 + 8 * ib;
                    const uint32_t a0 = u32(q), a1 = u32(q + 4), b0 = u32(q + 8), b1 = u32(q + 12);
                    if (ct) {   // (g1 / g2 the signed grids; s1 / s2 their 128 x pair sums)
                        g1 = tab4(g_ct2x, (a0 & 255u) << 7 | (a1 & 127u), ((a0 >> 8) & 255u) << 7 | ((a1 >> 7) & 127u),
                                  ((a0 >> 16) & 255u) << 7 | ((a1 >> 14) & 127u), (a0 >> 24) << 7 | ((a1 >> 21) & 127u));
                        g2 = tab4(g_ct2x, (b0 & 255u) << 7 | (b1 & 127u), ((b0 >> 8) & 255u) << 7 | ((b1 >> 7) & 127u),
                                  ((b0 >> 16) & 255u) << 7 | ((b1 >> 14) & 127u), (b0 >> 24) << 7 | ((b1 >> 21) & 127u));
                        s1 = _mm256_maddubs_epi16(k80, g1);
                        s2 = _mm256_maddubs_epi16(k80, g2);
                    } else {
                        g1 = tab4(iq2xxs_grid, a0 & 255u, (a0 >> 8) & 255u, (a0 >> 16) & 255u, a0 >> 24);
                        g2 = tab4(iq2xxs_grid, b0 & 255u, (b0 >> 8) & 255u, (b0 >> 16) & 255u, b0 >> 24);
                        s1 = sgn7t(a1);
                        s2 = sgn7t(b1);
                    }
                    c1 = _mm256_set1_epi16((short) (2 * (a1 >> 28) + 1));
                    c2 = _mm256_set1_epi16((short) (2 * (b1 >> 28) + 1));
                } else if (TY == 22) {   // IQ2_S: 10-bit grid indices (qs | 2 bits of qh), explicit signs, 2 scales a chunk
                    const uint8_t* qs = blk + 2 + 4 * ib;
                    const uint8_t* qh = blk + 2 + QK_K / 4;
                    const uint8_t* sg = blk + 2 + QK_K / 8 + 4 * ib;
                    const uint8_t* scl = blk + 2 + QK_K / 4 + QK_K / 32;
                    const unsigned h0 = qh[ib], h1 = qh[ib + 1];
                    g1 = tab4(iq2s_grid, qs[0] | ((h0 << 8) & 0x300u), qs[1] | ((h0 << 6) & 0x300u), qs[2] | ((h0 << 4) & 0x300u),
                              qs[3] | ((h0 << 2) & 0x300u));
                    g2 = tab4(iq2s_grid, qs[4] | ((h1 << 8) & 0x300u), qs[5] | ((h1 << 6) & 0x300u), qs[6] | ((h1 << 4) & 0x300u),
                              qs[7] | ((h1 << 2) & 0x300u));
                    s1 = sgn32(u32(sg));
                    s2 = sgn32(u32(sg + 4));
                    c1 = sc16(2 * (scl[ib] & 0xf) + 1, 2 * (scl[ib] >> 4) + 1);
                    c2 = sc16(2 * (scl[ib + 1] & 0xf) + 1, 2 * (scl[ib + 1] >> 4) + 1);
                } else if (TY == 18) {   // IQ3_XXS: 8 grid indices a chunk, then the chunks' sign / scale words
                    const uint8_t* q3 = blk + 2 + 8 * ib;
                    const uint8_t* gas = blk + 2 + QK_K / 4 + 4 * ib;
                    if (gat) {
                        g1 = _mm256_i32gather_epi32((const int*) iq3xxs_grid, _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) q3)), 4);
                        g2 = _mm256_i32gather_epi32((const int*) iq3xxs_grid,
                                                    _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (q3 + 8))), 4);
                    } else {
                        unsigned i1[8], i2[8];
                        for (int k = 0; k < 8; ++k) {
                            i1[k] = q3[k];
                            i2[k] = q3[8 + k];
                        }
                        g1 = tab8(iq3xxs_grid, i1);
                        g2 = tab8(iq3xxs_grid, i2);
                    }
                    const uint32_t a0 = u32(gas), a1 = u32(gas + 4);
                    s1 = sgn7t(a0);
                    s2 = sgn7t(a1);
                    c1 = _mm256_set1_epi16((short) (2 * (a0 >> 28) + 1));
                    c2 = _mm256_set1_epi16((short) (2 * (a1 >> 28) + 1));
                } else {   // IQ3_S: 9-bit grid indices (qs | a bit of qh), explicit signs
                    const uint8_t* qs = blk + 2 + 8 * ib;
                    const uint8_t* qh = blk + 2 + QK_K / 4;
                    const uint8_t* sg = blk + 2 + QK_K / 4 + QK_K / 32 + 4 * ib;
                    const int sc = blk[2 + QK_K / 4 + QK_K / 32 + QK_K / 8 + ib / 2];
                    const unsigned h0 = qh[ib], h1 = qh[ib + 1];
                    if (gat) {
                        const __m256i hb1 = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) h0), sub), _mm256_set1_epi32(1)), 8);
                        const __m256i hb2 = _mm256_slli_epi32(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32((int) h1), sub), _mm256_set1_epi32(1)), 8);
                        g1 = _mm256_i32gather_epi32((const int*) iq3s_grid,
                                                    _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) qs)), hb1), 4);
                        g2 = _mm256_i32gather_epi32((const int*) iq3s_grid,
                                                    _mm256_or_si256(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) (qs + 8))), hb2), 4);
                    } else {
                        unsigned i1[8], i2[8];
                        for (int k = 0; k < 8; ++k) {
                            i1[k] = qs[k] | (((h0 >> k) & 1u) << 8);
                            i2[k] = qs[8 + k] | (((h1 >> k) & 1u) << 8);
                        }
                        g1 = tab8(iq3s_grid, i1);
                        g2 = tab8(iq3s_grid, i2);
                    }
                    s1 = sgn32(u32(sg));
                    s2 = sgn32(u32(sg + 4));
                    c1 = _mm256_set1_epi16((short) (2 * (sc & 0xf) + 1));
                    c2 = _mm256_set1_epi16((short) (2 * (sc >> 4) + 1));
                }
                if (ct) {
                    for (int t = 0; t < NT; ++t) {
                        const int8_t* q8 = y[t][i].qs + 32 * ib;
                        const __m256i u1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*) q8), k80);   // (q8 + 128)
                        const __m256i u2 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*) (q8 + 32)), k80);
                        const __m256i d1 = _mm256_sub_epi16(_mm256_maddubs_epi16(u1, g1), s1);
                        const __m256i d2 = _mm256_sub_epi16(_mm256_maddubs_epi16(u2, g2), s2);
                        sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(_mm256_madd_epi16(d1, c1), _mm256_madd_epi16(d2, c2)));
                    }
                    continue;
                }
                for (int t = 0; t < NT; ++t) {
                    const int8_t* q8 = y[t][i].qs + 32 * ib;
                    const __m256i d1 = _mm256_maddubs_epi16(g1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) q8), s1));
                    const __m256i d2 = _mm256_maddubs_epi16(g2, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (q8 + 32)), s2));
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(_mm256_madd_epi16(d1, c1), _mm256_madd_epi16(d2, c2)));
                }
            }
            const float dx = h2f(dh);
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(sumi[t]), accf[t]);
        }
        for (int t = 0; t < NT; ++t) out[t][r - r0] = K * hsum_ggml(accf[t]);
    }
}

// ---- IQ2_XXS re-coded at 4 bits a weight (the CPU lane's hottest experts, iq_cpu_q4x_*).  Every IQ2_XXS weight is
// one of six values (a grid byte 8, 25 or 43 with its sign), so a nibble holds it: codes 0-2 = +8 / +25 / +43, 3-5 =
// their negatives.  A row of n values: its blocks' codes (128 bytes a block: 32-byte pairs of chunks, the low nibble
// of byte w weight w of the pair's first chunk, the high nibble of its second), then the chunks' scales 2 s + 1 (8
// bytes a block), then the blocks' F16 d, padded to 32 bytes.  The rows are a nibble mask and a byte shuffle a 32
// values where the grid form is ~60 instructions a 64 (index fields, table loads, sign lookups), then the same per-
// token step as the one-table form ((q8 + 128) x signed value less 128 x the value's pair sums): the same exact int32
// lanes, the same float steps - ggml-cpu's dot to the bit (q4x_check), at twice the bytes.
size_t q4x_row_bytes(int n) {
    const size_t nb = (size_t) n / QK_K;
    return (nb * (128 + 8 + 2) + 31) & ~(size_t) 31;
}
// a grid entry's 8 magnitude codes (0-2, a byte each), a sign index's 8 sign offsets (3 where the weight is negative)
alignas(64) uint64_t g_q4m[256], g_q4s[128];
void build_q4x() {
    for (int g = 0; g < 256; ++g) {
        uint64_t v = 0;
        for (int j = 0; j < 8; ++j) {
            const int gb = (int) ((iq2xxs_grid[g] >> (8 * j)) & 255u);
            v |= (uint64_t) (gb == 0x08 ? 0 : gb == 0x19 ? 1 : 2) << (8 * j);
        }
        g_q4m[g] = v;
    }
    for (int i = 0; i < 128; ++i) {
        uint64_t v = 0;
        for (int j = 0; j < 8; ++j)
            if ((ksigns_iq2xs[i] >> j) & 1) v |= (uint64_t) 3 << (8 * j);
        g_q4s[i] = v;
    }
}
void q4x_convert_row(const uint8_t* src, int n, uint8_t* dst) {
    static std::once_flag once;
    std::call_once(once, build_q4x);
    const int nb = n / QK_K;
    int8_t* sc = (int8_t*) (dst + (size_t) nb * 128);
    uint8_t* dd = dst + (size_t) nb * (128 + 8);
    const size_t end = (size_t) nb * (128 + 8 + 2);
    std::memset(dst + end, 0, q4x_row_bytes(n) - end);
    for (int i = 0; i < nb; ++i) {
        const uint8_t* blk = src + (size_t) i * sizeof(block_iq2_xxs);
        std::memcpy(dd + 2 * i, blk, 2);
        for (int ib = 0; ib < QK_K / 32; ib += 2) {   // (a pair of chunks: 32 bytes, the second chunk's codes high)
            const uint8_t* q = blk + 2 + 8 * ib;
            const uint32_t a0 = u32(q), a1 = u32(q + 4), b0 = u32(q + 8), b1 = u32(q + 12);
            sc[i * 8 + ib] = (int8_t) (2 * (a1 >> 28) + 1);
            sc[i * 8 + ib + 1] = (int8_t) (2 * (b1 >> 28) + 1);
            for (int k = 0; k < 4; ++k) {   // (8 weights: codes 0-5 a byte, added without carries)
                const uint64_t lo = g_q4m[(a0 >> (8 * k)) & 255u] + g_q4s[(a1 >> (7 * k)) & 127u];
                const uint64_t hi = g_q4m[(b0 >> (8 * k)) & 255u] + g_q4s[(b1 >> (7 * k)) & 127u];
                const uint64_t v = lo | (hi << 4);
                std::memcpy(dst + (size_t) i * 128 + (size_t) (ib / 2) * 32 + 8 * (size_t) k, &v, 8);
            }
        }
    }
}
bool q4x_grid_ok() {   // (every IQ2_XXS grid byte one of 8, 25, 43: the codes' premise)
    for (int g = 0; g < 256; ++g)
        for (int j = 0; j < 8; ++j) {
            const int b = (int) ((iq2xxs_grid[g] >> (8 * j)) & 255u);
            if (b != 0x08 && b != 0x19 && b != 0x2b) return false;
        }
    return true;
}
template <int NT>
IQ_AVX2 void q4x_rows_avx2(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0,
                           int r1) {
    const __m256i k80 = _mm256_set1_epi8((char) 0x80), k0f = _mm256_set1_epi8(0x0F);
    const __m256i tbl = _mm256_setr_epi8(8, 25, 43, -8, -25, -43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,   //
                                         8, 25, 43, -8, -25, -43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        const int8_t* sc = (const int8_t*) (row + (size_t) nb * 128);
        const uint8_t* dd = row + (size_t) nb * (128 + 8);
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            __m256i sumi[NT];
            for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
            for (int p = 0; p < 4; ++p) {
                const __m256i x = _mm256_loadu_si256((const __m256i*) (row + (size_t) i * 128 + 32 * p));
                const __m256i v1 = _mm256_shuffle_epi8(tbl, _mm256_and_si256(x, k0f));
                const __m256i v2 = _mm256_shuffle_epi8(tbl, _mm256_and_si256(_mm256_srli_epi16(x, 4), k0f));
                const __m256i s1 = _mm256_maddubs_epi16(k80, v1), s2 = _mm256_maddubs_epi16(k80, v2);
                const __m256i c1 = _mm256_set1_epi16((short) sc[i * 8 + 2 * p]);
                const __m256i c2 = _mm256_set1_epi16((short) sc[i * 8 + 2 * p + 1]);
                for (int t = 0; t < NT; ++t) {
                    const int8_t* q8 = y[t][i].qs + 64 * p;
                    const __m256i u1 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*) q8), k80);   // (q8 + 128)
                    const __m256i u2 = _mm256_xor_si256(_mm256_loadu_si256((const __m256i*) (q8 + 32)), k80);
                    const __m256i d1 = _mm256_sub_epi16(_mm256_maddubs_epi16(u1, v1), s1);
                    const __m256i d2 = _mm256_sub_epi16(_mm256_maddubs_epi16(u2, v2), s2);
                    sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(_mm256_madd_epi16(d1, c1), _mm256_madd_epi16(d2, c2)));
                }
            }
            uint16_t dh;
            std::memcpy(&dh, dd + 2 * i, 2);
            const float dx = h2f(dh);
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(sumi[t]), accf[t]);
        }
        for (int t = 0; t < NT; ++t) out[t][r - r0] = 0.125f * hsum_ggml(accf[t]);
    }
}
// the form's second-generation rows (maya/kernels/cpu/iq3v_rows.hpp) iq_cpu_q4x_ok took: 0 the rows above
int g_q4xv = 0;
// out[t][r - r0] for rows [r0, r1) of the form (rb = q4x_row_bytes(n)), 4 tokens a pass
void q4x_rows_n(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    if (g_q4xv > 0) return kc::iq3v::rows_q4x(g_q4xv, w, rb, n, act, nt, out, r0, r1);
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const block_q8_K* y[4];
        float* o[4];
        const int c = nt - t0 < 4 ? nt - t0 : 4;
        for (int t = 0; t < c; ++t) {
            y[t] = (const block_q8_K*) act[t0 + t];
            o[t] = out[t0 + t];
        }
        switch (c) {
            case 1: q4x_rows_avx2<1>(w, rb, nb, y, o, r0, r1); break;
            case 2: q4x_rows_avx2<2>(w, rb, nb, y, o, r0, r1); break;
            case 3: q4x_rows_avx2<3>(w, rb, nb, y, o, r0, r1); break;
            default: q4x_rows_avx2<4>(w, rb, nb, y, o, r0, r1); break;
        }
    }
}

// ---- iq_rows_avx2's rows for a CPU with AVX but not AVX2 (Sandy / Ivy Bridge): each 32-value chunk as two 128-bit
// halves.
// ggml-cpu's AVX dots for these types (built where AVX2 is not) sum the same exact int32 lanes - lanes 0-3 a chunk's
// first 16 values, 4-7 its last 16 - then per block accumf + (d_x d_y) x lanes as a multiply and an add (no FMA on
// these CPUs) and hsum_float_8; here likewise, with each chunk pair decoded once for every token of the call.  Checked
// against ggml-cpu's own dot (own_check) like the AVX2 rows; taken from the call's token count where they time faster
IQ_AVX1 inline float hsum_ggml1(__m256 x) {   // ggml's hsum_float_8 (AVX), the same additions in the same order
    __m128 r = _mm256_extractf128_ps(x, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}
IQ_AVX1 inline __m128i tab2(const uint64_t* t, unsigned a, unsigned b) {   // qwords t[a] t[b]
    return _mm_set_epi64x((long long) t[b], (long long) t[a]);
}
IQ_AVX1 inline __m128i tab4d(const uint32_t* t, const unsigned* i) {   // dwords t[i[0]] .. t[i[3]]
    return _mm_set_epi32((int) t[i[3]], (int) t[i[2]], (int) t[i[1]], (int) t[i[0]]);
}
IQ_AVX1 inline __m128i c16v(unsigned c) {   // 8 int16 lanes 2 c + 1 (c 0-15)
    return _mm_load_si128((const __m128i*) g_c16[c]);
}
IQ_AVX1 inline __m128i sg16v(uint32_t m) {   // 16 explicit sign bits (the low 16 of m) -> 16 bytes of -1 / +1
    return tab2(g_sg8, m & 255u, (m >> 8) & 255u);
}
template <int TY, int NT>
IQ_AVX1 void iq_rows_avx1(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0,
                          int r1) {
    const bool ct = TY == 16 && g_ct16;
    const __m128i k80 = _mm_set1_epi8((char) 0x80);
    constexpr float K = TY == 18 ? 0.25f : TY == 21 ? 1.0f : 0.125f;
    constexpr size_t BB = TY == 16 ? sizeof(block_iq2_xxs) : TY == 22 ? sizeof(block_iq2_s) :
                          TY == 18 ? sizeof(block_iq3_xxs) : sizeof(block_iq3_s);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t) i * BB;
            __m128i sl[NT], sh[NT];   // (a block's int32 lanes 0-3 / 4-7)
            for (int t = 0; t < NT; ++t) sl[t] = sh[t] = _mm_setzero_si128();
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            for (int ib = 0; ib < QK_K / 32; ib += 2) {
                __m128i g1l, g1h, g2l, g2h, s1l, s1h, s2l, s2h, c1l, c1h, c2l, c2h;
                if (TY == 16) {   // IQ2_XXS
                    const uint8_t* q = blk + 2 + 8 * ib;
                    const uint32_t a0 = u32(q), a1 = u32(q + 4), b0 = u32(q + 8), b1 = u32(q + 12);
                    if (ct) {   // (the signed grids from one table; s the 128 x pair sums, as the AVX2 rows)
                        g1l = tab2(g_ct2x, (a0 & 255u) << 7 | (a1 & 127u), ((a0 >> 8) & 255u) << 7 | ((a1 >> 7) & 127u));
                        g1h = tab2(g_ct2x, ((a0 >> 16) & 255u) << 7 | ((a1 >> 14) & 127u), (a0 >> 24) << 7 | ((a1 >> 21) & 127u));
                        g2l = tab2(g_ct2x, (b0 & 255u) << 7 | (b1 & 127u), ((b0 >> 8) & 255u) << 7 | ((b1 >> 7) & 127u));
                        g2h = tab2(g_ct2x, ((b0 >> 16) & 255u) << 7 | ((b1 >> 14) & 127u), (b0 >> 24) << 7 | ((b1 >> 21) & 127u));
                        s1l = _mm_maddubs_epi16(k80, g1l);
                        s1h = _mm_maddubs_epi16(k80, g1h);
                        s2l = _mm_maddubs_epi16(k80, g2l);
                        s2h = _mm_maddubs_epi16(k80, g2h);
                    } else {
                        g1l = tab2(iq2xxs_grid, a0 & 255u, (a0 >> 8) & 255u);
                        g1h = tab2(iq2xxs_grid, (a0 >> 16) & 255u, a0 >> 24);
                        g2l = tab2(iq2xxs_grid, b0 & 255u, (b0 >> 8) & 255u);
                        g2h = tab2(iq2xxs_grid, (b0 >> 16) & 255u, b0 >> 24);
                        s1l = tab2(g_ks64, a1 & 127u, (a1 >> 7) & 127u);
                        s1h = tab2(g_ks64, (a1 >> 14) & 127u, (a1 >> 21) & 127u);
                        s2l = tab2(g_ks64, b1 & 127u, (b1 >> 7) & 127u);
                        s2h = tab2(g_ks64, (b1 >> 14) & 127u, (b1 >> 21) & 127u);
                    }
                    c1l = c1h = c16v(a1 >> 28);
                    c2l = c2h = c16v(b1 >> 28);
                } else if (TY == 22) {   // IQ2_S: 10-bit grid indices, explicit signs, a scale a 16 values
                    const uint8_t* qs = blk + 2 + 4 * ib;
                    const uint8_t* qh = blk + 2 + QK_K / 4;
                    const uint8_t* sg = blk + 2 + QK_K / 8 + 4 * ib;
                    const uint8_t* scl = blk + 2 + QK_K / 4 + QK_K / 32;
                    const unsigned h0 = qh[ib], h1 = qh[ib + 1];
                    g1l = tab2(iq2s_grid, qs[0] | ((h0 << 8) & 0x300u), qs[1] | ((h0 << 6) & 0x300u));
                    g1h = tab2(iq2s_grid, qs[2] | ((h0 << 4) & 0x300u), qs[3] | ((h0 << 2) & 0x300u));
                    g2l = tab2(iq2s_grid, qs[4] | ((h1 << 8) & 0x300u), qs[5] | ((h1 << 6) & 0x300u));
                    g2h = tab2(iq2s_grid, qs[6] | ((h1 << 4) & 0x300u), qs[7] | ((h1 << 2) & 0x300u));
                    const uint32_t m1 = u32(sg), m2 = u32(sg + 4);
                    s1l = sg16v(m1);
                    s1h = sg16v(m1 >> 16);
                    s2l = sg16v(m2);
                    s2h = sg16v(m2 >> 16);
                    c1l = c16v(scl[ib] & 0xfu);
                    c1h = c16v(scl[ib] >> 4);
                    c2l = c16v(scl[ib + 1] & 0xfu);
                    c2h = c16v(scl[ib + 1] >> 4);
                } else if (TY == 18) {   // IQ3_XXS: 8 grid indices a chunk, then the chunks' sign / scale words
                    const uint8_t* q3 = blk + 2 + 8 * ib;
                    const uint8_t* gas = blk + 2 + QK_K / 4 + 4 * ib;
                    unsigned ix[16];
                    for (int k = 0; k < 16; ++k) ix[k] = q3[k];
                    g1l = tab4d(iq3xxs_grid, ix);
                    g1h = tab4d(iq3xxs_grid, ix + 4);
                    g2l = tab4d(iq3xxs_grid, ix + 8);
                    g2h = tab4d(iq3xxs_grid, ix + 12);
                    const uint32_t a0 = u32(gas), a1 = u32(gas + 4);
                    s1l = tab2(g_ks64, a0 & 127u, (a0 >> 7) & 127u);
                    s1h = tab2(g_ks64, (a0 >> 14) & 127u, (a0 >> 21) & 127u);
                    s2l = tab2(g_ks64, a1 & 127u, (a1 >> 7) & 127u);
                    s2h = tab2(g_ks64, (a1 >> 14) & 127u, (a1 >> 21) & 127u);
                    c1l = c1h = c16v(a0 >> 28);
                    c2l = c2h = c16v(a1 >> 28);
                } else {   // IQ3_S: 9-bit grid indices (qs | a bit of qh), explicit signs
                    const uint8_t* qs = blk + 2 + 8 * ib;
                    const uint8_t* qh = blk + 2 + QK_K / 4;
                    const uint8_t* sg = blk + 2 + QK_K / 4 + QK_K / 32 + 4 * ib;
                    const int sc = blk[2 + QK_K / 4 + QK_K / 32 + QK_K / 8 + ib / 2];
                    const unsigned h0 = qh[ib], h1 = qh[ib + 1];
                    unsigned ix[16];
                    for (int k = 0; k < 8; ++k) {
                        ix[k] = qs[k] | (((h0 >> k) & 1u) << 8);
                        ix[8 + k] = qs[8 + k] | (((h1 >> k) & 1u) << 8);
                    }
                    g1l = tab4d(iq3s_grid, ix);
                    g1h = tab4d(iq3s_grid, ix + 4);
                    g2l = tab4d(iq3s_grid, ix + 8);
                    g2h = tab4d(iq3s_grid, ix + 12);
                    const uint32_t m1 = u32(sg), m2 = u32(sg + 4);
                    s1l = sg16v(m1);
                    s1h = sg16v(m1 >> 16);
                    s2l = sg16v(m2);
                    s2h = sg16v(m2 >> 16);
                    c1l = c1h = c16v((unsigned) sc & 0xfu);
                    c2l = c2h = c16v((unsigned) sc >> 4);
                }
                for (int t = 0; t < NT; ++t) {
                    const int8_t* q8 = y[t][i].qs + 32 * ib;
                    const __m128i q0 = _mm_loadu_si128((const __m128i*) q8), q1 = _mm_loadu_si128((const __m128i*) (q8 + 16));
                    const __m128i q2 = _mm_loadu_si128((const __m128i*) (q8 + 32)), q3 = _mm_loadu_si128((const __m128i*) (q8 + 48));
                    __m128i d1l, d1h, d2l, d2h;
                    if (ct) {   // ((q8 + 128) x signed grid less 128 x the grid's pair sums)
                        d1l = _mm_sub_epi16(_mm_maddubs_epi16(_mm_xor_si128(q0, k80), g1l), s1l);
                        d1h = _mm_sub_epi16(_mm_maddubs_epi16(_mm_xor_si128(q1, k80), g1h), s1h);
                        d2l = _mm_sub_epi16(_mm_maddubs_epi16(_mm_xor_si128(q2, k80), g2l), s2l);
                        d2h = _mm_sub_epi16(_mm_maddubs_epi16(_mm_xor_si128(q3, k80), g2h), s2h);
                    } else {
                        d1l = _mm_maddubs_epi16(g1l, _mm_sign_epi8(q0, s1l));
                        d1h = _mm_maddubs_epi16(g1h, _mm_sign_epi8(q1, s1h));
                        d2l = _mm_maddubs_epi16(g2l, _mm_sign_epi8(q2, s2l));
                        d2h = _mm_maddubs_epi16(g2h, _mm_sign_epi8(q3, s2h));
                    }
                    sl[t] = _mm_add_epi32(sl[t], _mm_add_epi32(_mm_madd_epi16(d1l, c1l), _mm_madd_epi16(d2l, c2l)));
                    sh[t] = _mm_add_epi32(sh[t], _mm_add_epi32(_mm_madd_epi16(d1h, c1h), _mm_madd_epi16(d2h, c2h)));
                }
            }
            const float dx = h2f(dh);
            for (int t = 0; t < NT; ++t) {
                const __m256 lanes = _mm256_cvtepi32_ps(_mm256_insertf128_si256(_mm256_castsi128_si256(sl[t]), sh[t], 1));
                accf[t] = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(dx * y[t][i].d), lanes), accf[t]);
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r - r0] = K * hsum_ggml1(accf[t]);
    }
}

// IQ1_S's two scalar float steps as the compiler built ggml-cpu's: accum1 += d * sumi1 (bit 0) and hsum_float_8 +
// IQ1S_DELTA * accum1 (bit 1) each one FMA when set (gcc contracts them, MSVC does not) - own() keeps the form whose
// rows own_check finds equal to ggml's, bit for bit
int g_iq1_fma = 3;
inline float mul_exact(float a, float b) {   // a * b rounded on its own (never contracted into an FMA)
    volatile float p = a * b;
    return p;
}

// IQ1_S (Maya-XS's experts) rows [r0, r1) of NT tokens: ggml_vec_dot_iq1_s_q8_K's AVX2 branch with each block's grid,
// scales and delta signs decoded once for all the tokens (ggml decodes them again for every token).  The int32 sums
// are the same; the float steps are ggml's: d = y.d * x.d, the 8 lanes by FMA, then g_iq1_fma's two.  What ggml does
// in scalar code a block, here a segment of 16 blocks at a time in vectors (ggml's one-token dot is ~95 instructions a
// pair of chunks, bound by issue, not by memory - a cached expert runs as fast as a cold one): the 11-bit grid indices
// (no pdep: the same on Zen 2), the blocks' F16 scales (F16C, exact) and the delta's integer sums (the signed scales
// times the bsums' pair sums, folded by hadd); then a block is its table loads and the vector products.  (Ryzen 9
// 5900X, an expert 4096 x 2048: 1 token 1.43 -> 1.14 ms a thread, 4 tokens 3.2 -> 2.5 ms; vpgatherqq, broadcast +
// blend assembly and prefetching the next row were no faster)
#if defined(IQ_X86) && (defined(__GNUC__) || defined(__clang__))
#define IQ_F16C __attribute__((target("avx2,fma,f16c")))
#else
#define IQ_F16C IQ_AVX2
#endif

template <int NT>
IQ_F16C void iq1s_rows_avx2(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0,
                            int r1) {
    const bool fa = (g_iq1_fma & 1) != 0, ff = (g_iq1_fma & 2) != 0;
    // index j of a block (chunk j / 4): qs[j] | bits 3 (j % 4) .. + 2 of qh[j / 4] at 8 - qh's word to each of its 4
    // indices (a byte shuffle), the field to bits 9-11 (a multiply by 512 / 64 / 8 / 1), masked, then down by one
    const __m256i ca = _mm256_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 4, 5, 4, 5, 4, 5, 4, 5, 6, 7, 6, 7, 6, 7, 6, 7);
    const __m256i cb = _mm256_add_epi8(ca, _mm256_set1_epi8(8));
    const __m256i mul = _mm256_setr_epi16(512, 64, 8, 1, 512, 64, 8, 1, 512, 64, 8, 1, 512, 64, 8, 1);
    const __m256i m0e = _mm256_set1_epi16(0x0E00), k14 = _mm256_set1_epi16(14), k1 = _mm256_set1_epi16(1);
    constexpr int S = 16;   // blocks a segment
    // the tokens' bsums pair sums (chunk c: bsums[2c] + bsums[2c + 1], as ggml adds them), 8 int16 a block, once a call
    thread_local std::vector<int16_t> pbuf;
    pbuf.resize((size_t) 8 * NT * nb);
    int16_t* P = pbuf.data();
    for (int t = 0; t < NT; ++t)
        for (int i = 0; i < nb; ++i)
            _mm_storeu_si128((__m128i*) (P + 8 * (t * nb + i)), _mm_hadd_epi16(_mm_loadu_si128((const __m128i*) y[t][i].bsums),
                                                                              _mm_loadu_si128((const __m128i*) (y[t][i].bsums + 8))));
    for (int r = r0; r < r1; ++r) {
        const block_iq1_s* x = (const block_iq1_s*) (w + (size_t) r * rb);
        __m256 accf[NT];
        float acc1[NT];
        for (int t = 0; t < NT; ++t) {
            accf[t] = _mm256_setzero_ps();
            acc1[t] = 0.0f;
        }
        alignas(32) uint16_t ix[S * 32];
        alignas(32) int32_t s1[NT][S];
        alignas(32) float dxs[S];
        alignas(16) uint16_t dh[S];
        for (int i0 = 0; i0 < nb; i0 += S) {
            const int ns = nb - i0 < S ? nb - i0 : S;
            for (int k = 0; k < S; ++k) dh[k] = k < ns ? x[i0 + k].d : 0;
            _mm256_store_ps(dxs, _mm256_cvtph_ps(_mm_load_si128((const __m128i*) dh)));
            _mm256_store_ps(dxs + 8, _mm256_cvtph_ps(_mm_load_si128((const __m128i*) (dh + 8))));
            // sumi1 of 8 blocks: each one's signed scales (2 s + 1, negated by qh's bit 15) times its pair sums, two
            // blocks a vector, the 8 sums by two hadd levels (lanes: blocks 0 2 4 6 | 1 3 5 7) - exact int32 either way
            for (int k0 = 0; k0 < ns; k0 += 8) {
                __m256i m[NT][4];
                for (int p = 0; p < 4; ++p) {
                    const int ka = std::min(i0 + k0 + 2 * p, nb - 1), kb = std::min(i0 + k0 + 2 * p + 1, nb - 1);
                    const __m256i q = _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*) x[ka].qh)),
                                                              _mm_loadu_si128((const __m128i*) x[kb].qh), 1);
                    const __m256i ls = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 11), k14), k1);
                    const __m256i sl = _mm256_sign_epi16(ls, _mm256_or_si256(q, k1));
                    for (int t = 0; t < NT; ++t)
                        m[t][p] = _mm256_madd_epi16(sl, _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*) (P + 8 * (t * nb + ka)))),
                                                                                _mm_loadu_si128((const __m128i*) (P + 8 * (t * nb + kb))), 1));
                }
                for (int t = 0; t < NT; ++t) {
                    const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(m[t][0], m[t][1]), _mm256_hadd_epi32(m[t][2], m[t][3]));
                    _mm256_store_si256((__m256i*) (s1[t] + k0), _mm256_permutevar8x32_epi32(h, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
                }
            }
            for (int k = 0; k < ns; ++k) {   // (stored: the table loads take them as address registers)
                const block_iq1_s& b = x[i0 + k];
                const __m256i h = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) b.qh));
                const __m256i ja = _mm256_or_si256(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*) b.qs)),
                                     _mm256_srli_epi16(_mm256_and_si256(_mm256_mullo_epi16(_mm256_shuffle_epi8(h, ca), mul), m0e), 1));
                const __m256i jb = _mm256_or_si256(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*) (b.qs + 16))),
                                     _mm256_srli_epi16(_mm256_and_si256(_mm256_mullo_epi16(_mm256_shuffle_epi8(h, cb), mul), m0e), 1));
                _mm256_store_si256((__m256i*) (ix + 32 * k), ja);
                _mm256_store_si256((__m256i*) (ix + 32 * k + 16), jb);
            }
            for (int k = 0; k < ns; ++k) {
                const int i = i0 + k;
                // the chunks' 2 s + 1 in both halves of int32 lane c; chunk c's broadcast by one in-lane shuffle
                const __m256i q2 = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) x[i].qh));
                const __m256i ls = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(q2, 11), _mm256_set1_epi32(14)), _mm256_set1_epi32(1));
                const __m256i lsd = _mm256_or_si256(ls, _mm256_slli_epi32(ls, 16));
                const __m256i L0 = _mm256_permute2x128_si256(lsd, lsd, 0x00), L1 = _mm256_permute2x128_si256(lsd, lsd, 0x11);
                __m256i sumi[NT];
                for (int t = 0; t < NT; ++t) sumi[t] = _mm256_setzero_si256();
#pragma GCC unroll 4
                for (int ib = 0; ib < QK_K / 32; ib += 2) {   // a pair of 32-value chunks: decoded once
                    const uint16_t* p = ix + 32 * k + 4 * ib;
                    const __m256i g1 = _mm256_set_epi64x(iq1s_grid[p[3]], iq1s_grid[p[2]], iq1s_grid[p[1]], iq1s_grid[p[0]]);
                    const __m256i g2 = _mm256_set_epi64x(iq1s_grid[p[7]], iq1s_grid[p[6]], iq1s_grid[p[5]], iq1s_grid[p[4]]);
                    const __m256i a1 = _mm256_sign_epi8(g1, g1), a2 = _mm256_sign_epi8(g2, g2);   // (mul_add_epi8)
                    const __m256i Lh = ib < 4 ? L0 : L1;
                    const __m256i c1 = (ib & 2) ? _mm256_shuffle_epi32(Lh, 0xAA) : _mm256_shuffle_epi32(Lh, 0x00);
                    const __m256i c2 = (ib & 2) ? _mm256_shuffle_epi32(Lh, 0xFF) : _mm256_shuffle_epi32(Lh, 0x55);
                    for (int t = 0; t < NT; ++t) {
                        const int8_t* q8 = y[t][i].qs + 32 * ib;
                        const __m256i d1 = _mm256_maddubs_epi16(a1, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) q8), g1));
                        const __m256i d2 = _mm256_maddubs_epi16(a2, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i*) (q8 + 32)), g2));
                        sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(_mm256_madd_epi16(d1, c1), _mm256_madd_epi16(d2, c2)));
                    }
                }
                const float dx = dxs[k];
                for (int t = 0; t < NT; ++t) {
                    const float d = y[t][i].d * dx;
                    accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[t]), accf[t]);
                    acc1[t] = fa ? std::fma(d, (float) s1[t][k], acc1[t]) : acc1[t] + mul_exact(d, (float) s1[t][k]);
                }
            }
        }
        for (int t = 0; t < NT; ++t)
            out[t][r - r0] = ff ? std::fma(IQ1S_DELTA, acc1[t], hsum_ggml(accf[t])) : hsum_ggml(accf[t]) + mul_exact(IQ1S_DELTA, acc1[t]);
    }
}

// ---- the same rows in 512-bit lanes (AVX-512 BW + VBMI, BMI2: Ice Lake and later Intel, Zen 4 / Zen 5), the GLM
// lane's one-token IQ2_XXS scheme (src/kernels/cpu/iq_avx512_one.cpp) for 3-bit grids: every grid byte is one of 8
// levels, so an entry is four 3-bit codes (a u16) and the grid's codes fit in registers - IQ3_XXS's 256 in 8 zmm,
// IQ3_S's 512 in 16; a block's 64 indices are looked up 32 at a time with two-register word permutes and blends, each
// 64 values' 16 codes spread to their bytes by a word permute, a multishift, an and and a byte shuffle; IQ3_XXS's signs
// come from pdep and a parity fold, IQ3_S's are a mask register's bits.  Two chunks a register, folded to ggml's 8
// lanes, then ggml's float steps: the same numbers to the bit (own_check).
#if defined(__GNUC__) || defined(__clang__)
#define IQ_512 __attribute__((target("avx512f,avx512bw,avx512vbmi,bmi2,avx2,fma")))
#define IQ_512BW __attribute__((target("avx512f,avx512bw,avx2,fma")))   // (fold, scales4: these rows' and the x512 tiers')
#define IQX_TARGET(s) __attribute__((target(s)))
#else
#define IQ_512
#define IQ_512BW
#define IQX_TARGET(s)
#endif
alignas(64) uint16_t g_code3x[256], g_code3s[512];
bool g_codes_ok = false;

IQ_512 inline uint32_t signs4(uint32_t w) {   // ksigns_iq2xs for the four 7-bit fields of w: i | parity(i) << 7
    const uint64_t s = _pdep_u64(w & 0x0FFFFFFFu, 0x7F7F7F7Full);
    uint64_t p = s ^ ((s >> 4) & 0x0F0F0F0Full);
    p ^= (p >> 2) & 0x03030303ull;
    p ^= (p >> 1) & 0x01010101ull;
    return (uint32_t) (s | ((p & 0x01010101ull) << 7));
}
// each grid entry as four 3-bit level codes; false if a byte is not one of the 8 levels (a grid this file does not know)
bool build_codes3() {
    static const int lx[8] = {4, 12, 20, 28, 36, 44, 52, 62}, ls[8] = {1, 3, 5, 7, 9, 11, 13, 15};
    auto code = [](uint32_t e, const int* lv) -> int {
        int c = 0;
        for (int k = 0; k < 4; ++k) {
            const int b = (int) ((e >> (8 * k)) & 255u);
            int l = -1;
            for (int j = 0; j < 8; ++j)
                if (lv[j] == b) l = j;
            if (l < 0) return -1;
            c |= l << (3 * k);
        }
        return c;
    };
    for (int i = 0; i < 256; ++i) {
        const int c = code(iq3xxs_grid[i], lx);
        if (c < 0) return false;
        g_code3x[i] = (uint16_t) c;
    }
    for (int i = 0; i < 512; ++i) {
        const int c = code(iq3s_grid[i], ls);
        if (c < 0) return false;
        g_code3s[i] = (uint16_t) c;
    }
    return true;
}
IQ_512BW inline __m256i fold(__m512i a) {   // a block's 16 int32 lanes -> ggml's 8 (lane k + lane k + 8), exact
    return _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1));
}
IQ_512BW inline __m512i scales4(int s0, int s1, int s2, int s3) {   // int16 lanes 0-7 s0, 8-15 s1, 16-23 s2, 24-31 s3
    const __m512i idx = _mm512_set_epi16(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1,   //
                                         0, 0, 0, 0, 0, 0, 0, 0);
    const uint64_t packed = (uint64_t) (uint16_t) s0 | ((uint64_t) (uint16_t) s1 << 16) |
                            ((uint64_t) (uint16_t) s2 << 32) | ((uint64_t) (uint16_t) s3 << 48);
    return _mm512_permutexvar_epi16(idx, _mm512_set1_epi64((long long) packed));
}
// the codes of 32 word indices: 64 entries a register pair, NP pairs, blended by the index's bits 6, 7 (and 8)
template <int NP>
IQ_512 inline __m512i lookup(const __m512i* T, __m512i idx) {
    __m512i r[NP];
    for (int j = 0; j < NP; ++j) r[j] = _mm512_permutex2var_epi16(T[2 * j], idx, T[2 * j + 1]);
    const __mmask32 m6 = _mm512_test_epi16_mask(idx, _mm512_set1_epi16(64));
    const __mmask32 m7 = _mm512_test_epi16_mask(idx, _mm512_set1_epi16(128));
    __m512i a = _mm512_mask_blend_epi16(m7, _mm512_mask_blend_epi16(m6, r[0], r[1]), _mm512_mask_blend_epi16(m6, r[2], r[3]));
    if (NP == 8) {
        const __mmask32 m8 = _mm512_test_epi16_mask(idx, _mm512_set1_epi16(256));
        const __m512i b = _mm512_mask_blend_epi16(m7, _mm512_mask_blend_epi16(m6, r[NP > 4 ? 4 : 0], r[NP > 5 ? 5 : 0]),
                                                  _mm512_mask_blend_epi16(m6, r[NP > 6 ? 6 : 0], r[NP > 7 ? 7 : 0]));
        a = _mm512_mask_blend_epi16(m8, a, b);
    }
    return a;
}

template <int TY, int NT>
IQ_512 void iq3_rows_512(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0,
                         int r1) {
    constexpr int NTAB = TY == 18 ? 8 : 16;
    constexpr size_t BB = TY == 18 ? sizeof(block_iq3_xxs) : sizeof(block_iq3_s);
    __m512i T[NTAB];
    for (int k = 0; k < NTAB; ++k)
        T[k] = _mm512_load_si512((const void*) ((TY == 18 ? g_code3x : g_code3s) + 32 * k));
    // code -> grid byte (IQ3_XXS 4 .. 62, IQ3_S 1 .. 15) in every 128-bit lane; byte b of an output qword <- 3 bits at
    // [0, 3, 6, 9] (its first entry's code, word 0) or [32, 35, 38, 41] (the second's, word 2)
    const __m512i lut = TY == 18 ? _mm512_set4_epi32(0, 0, 0x3E342C24, 0x1C140C04) : _mm512_set4_epi32(0, 0, 0x0F0D0B09, 0x07050301);
    const __m512i ctl = _mm512_set1_epi64(0x2926232009060300LL);
    const __m512i seven = _mm512_set1_epi8(7), zero = _mm512_setzero_si512();
    __m512i pidx[2];   // a 64-value group h of 32 codes: output qword m <- entries 16 h + 2 m (word 0), + 1 (word 2)
    for (int h = 0; h < 2; ++h) {
        alignas(64) uint16_t p[32];
        for (int m = 0; m < 8; ++m) {
            p[4 * m] = p[4 * m + 1] = (uint16_t) (16 * h + 2 * m);
            p[4 * m + 2] = p[4 * m + 3] = (uint16_t) (16 * h + 2 * m + 1);
        }
        pidx[h] = _mm512_load_si512((const void*) p);
    }
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t) i * BB;
            __m512i codes[2];
            if (TY == 18) {
                const __m512i q = _mm512_loadu_si512((const void*) (blk + 2));
                codes[0] = lookup<4>(T, _mm512_cvtepu8_epi16(_mm512_castsi512_si256(q)));
                codes[1] = lookup<4>(T, _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(q, 1)));
            } else {
                const uint8_t* qh = blk + 2 + QK_K / 4;
                const __m512i hi = _mm512_set1_epi16(256);
                const __m512i ia = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*) (blk + 2)));
                const __m512i ib = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*) (blk + 34)));
                // (index k of chunk c: qs[8 c + k] | bit k of qh[c] << 8 - the 32 bits of qh[0..3] are chunks 0..3's)
                codes[0] = lookup<8>(T, _mm512_or_si512(ia, _mm512_maskz_mov_epi16((__mmask32) u32(qh), hi)));
                codes[1] = lookup<8>(T, _mm512_or_si512(ib, _mm512_maskz_mov_epi16((__mmask32) u32(qh + 4), hi)));
            }
            __m512i acc[NT];
            for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_si512();
            for (int p = 0; p < 4; ++p) {
                const __m512i rep = _mm512_permutexvar_epi16(pidx[p & 1], codes[p >> 1]);
                const __m512i g = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_multishift_epi64_epi8(ctl, rep), seven));
                uint64_t sm;
                int sa, sb;
                if (TY == 18) {
                    const uint8_t* sw = blk + 2 + QK_K / 4 + 8 * p;
                    const uint32_t wa = u32(sw), wb = u32(sw + 4);
                    sm = (uint64_t) signs4(wa) | ((uint64_t) signs4(wb) << 32);
                    sa = 2 * (int) (wa >> 28) + 1;
                    sb = 2 * (int) (wb >> 28) + 1;
                } else {
                    std::memcpy(&sm, blk + 2 + QK_K / 4 + QK_K / 32 + 8 * p, 8);
                    const int sc = blk[2 + QK_K / 4 + QK_K / 32 + QK_K / 8 + p];
                    sa = 2 * (sc & 0xf) + 1;
                    sb = 2 * (sc >> 4) + 1;
                }
                const __mmask64 m = _cvtu64_mask64(sm);
                const __m512i S = scales4(sa, sa, sb, sb);
                for (int t = 0; t < NT; ++t) {
                    const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * p));
                    const __m512i ys = _mm512_mask_sub_epi8(yv, m, zero, yv);
                    acc[t] = _mm512_add_epi32(acc[t], _mm512_madd_epi16(_mm512_maddubs_epi16(g, ys), S));
                }
            }
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            const float dx = h2f(dh);
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(fold(acc[t])), accf[t]);
        }
        for (int t = 0; t < NT; ++t) out[t][r - r0] = (TY == 18 ? 0.25f : 1.0f) * hsum_ggml(accf[t]);
    }
}

// ---- the exact AVX-512 rows without VBMI (ds4_iq512_kern.inc): IQ2_XS and IQ3_XXS - their sign bytes' parities in a
// vector instead of a table load each, by VPOPCNTDQ where the CPU has it - and IQ1_M (its indices by pdep).  They need
// AVX-512 F / BW / VL / DQ and BMI2 (isa().x512); which calls take them: x512_from
bool g_iq1m_fma = true;   // IQ1_M's last step one FMA (gcc's build of ggml-cpu) or a multiply then an add (own())
#define IQX_NS iqx
#define IQX_ATTR IQX_TARGET("avx512f,avx512bw,avx512vl,avx512dq,bmi2,avx2,fma")
#include "ds4_iq512_kern.inc"
#define IQX_NS iqx_pop
#define IQX_ATTR IQX_TARGET("avx512f,avx512bw,avx512vl,avx512dq,avx512vpopcntdq,bmi2,avx2,fma")
#define IQX_POP 1
#include "ds4_iq512_kern.inc"
bool g_x512_18 = false;   // IQ3_XXS on these rows rather than the ones above (own())
// IQ2_XXS's / IQ2_S's second-generation rows (maya/kernels/cpu/iq2v_rows.hpp): the form own() took (0: the rows
// above), and whether a call of several tokens takes it on an AVX-512 CPU too (else the native lane's AVX-512 rows)
int g_iq2v = 0, g_iq2sv = 0;
bool g_iq2v_multi = false, g_iq2sv_multi = false;
// IQ3_XXS's / IQ4_XS's second-generation rows (maya/kernels/cpu/iq3v_rows.hpp): the form own() took (0: IQ3_XXS the
// rows above, IQ4_XS the native lane's), and whether a call of several tokens takes it too (else those rows)
int g_iq3v = 0, g_iq4v = 0;
bool g_iq3v_multi = false, g_iq4v_multi = false;
bool g_x512_21 = false, g_x512_22 = false;   // IQ3_S / IQ2_S on these rows
bool g_x512_16 = false;   // IQ2_XXS on these rows: DS4_X512_IQ2XXS=1 (=2: the register-grid rows below)
// ---- IQ2_XXS rows with the grid in registers, for AVX-512 without VBMI (Skylake-SP).  Every iq2xxs_grid byte
// is one of three magnitudes (8, 25, 43), so an entry is eight 2-bit codes: 16 bits, the whole grid 8 zmm.  Code layout
// c' = even weights 2m at bits 2m (low byte), odd weights 2m + 1 at bits 8 + 2m (high byte), so that one per-word shift
// by 2m leaves word m's two bytes holding their own weight's code in bits 0-1.  A block: its 32 grid indices to words
// by one vpshufb, their codes by 4 vpermi2w + blends; its 32 sign indices' bytes (ksigns, the parity by a nibble table)
// and 8 scales 2 s + 1 in vectors.  A 64-value step: vpermw (each code to its qword), vpsrlvw, and, vpshufb (code ->
// magnitude) - then the token loop as the x512 rows.  Integer lanes and float steps as those rows: ggml's bits.
alignas(64) uint16_t g_code2x[256];
bool g_code2x_ok = false;
bool g_iq2xxs_v2 = false;
bool build_code2x() {
    for (int i = 0; i < 256; ++i) {
        unsigned c = 0;
        for (int wv = 0; wv < 8; ++wv) {
            const unsigned b = (unsigned) ((iq2xxs_grid[i] >> (8 * wv)) & 255u);
            const unsigned l = b == 8 ? 0u : b == 25 ? 1u : b == 43 ? 2u : 3u;
            if (l == 3u) return false;
            c |= l << ((wv & 1) ? 8 + (wv & ~1) : wv);   // (weight 2m at 2m, 2m + 1 at 8 + 2m)
        }
        g_code2x[i] = (uint16_t) c;
    }
    return true;
}
#define IQV2_ATTR IQX_TARGET("avx512f,avx512bw,avx512vl,avx512dq,bmi2,avx2,fma")
int g_iq2xxs_sm = 0;
template <int NT, int SM = 0>
IQV2_ATTR void rows_iq2xxs_v2(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0,
                              int r1) {
    __m512i T[8];
    for (int k = 0; k < 8; ++k) T[k] = _mm512_load_si512((const void*) (g_code2x + 32 * k));
    const __m512i zero = _mm512_setzero_si512();
    const __m512i b6 = _mm512_set1_epi16(64), b7 = _mm512_set1_epi16(128);
    // grid index bytes -> words: in each 128-bit lane (two chunks: g g g g s s s s g g g g s s s s) bytes 0-3, 8-11
    const __m512i gsh = _mm512_broadcast_i32x4(_mm_setr_epi8(0, -1, 1, -1, 2, -1, 3, -1, 8, -1, 9, -1, 10, -1, 11, -1));
    // code -> magnitude (bits 0-1 after the and)
    const __m512i mag = _mm512_broadcast_i32x4(_mm_setr_epi8(8, 25, 43, 0, 8, 25, 43, 0, 8, 25, 43, 0, 8, 25, 43, 0));
    const __m512i k3 = _mm512_set1_epi8(3);
    const __m512i wsh = _mm512_set4_epi32(0x00060004, 0x00020000, 0x00060004, 0x00020000);   // word m of a qword: 2 m
    __m512i rep[4], spx[4];   // step j: word 4 k + m <- code 8 j + k; scale words 0-15 <- 8 j + 2, 16-31 <- 8 j + 6
    for (int j = 0; j < 4; ++j) {
        alignas(64) uint16_t p[32], s[32];
        for (int k = 0; k < 8; ++k)
            for (int m = 0; m < 4; ++m) p[4 * k + m] = (uint16_t) (8 * j + k);
        for (int k = 0; k < 32; ++k) s[k] = (uint16_t) (8 * j + (k < 16 ? 2 : 6));
        rep[j] = _mm512_load_si512((const void*) p);
        spx[j] = _mm512_load_si512((const void*) s);
    }
    // sign words (dwords 1, 3, .. 15 of the 64 bytes), each four times, shifted to its four 7-bit fields
    const __m512i sgA = _mm512_setr_epi32(1, 1, 1, 1, 3, 3, 3, 3, 5, 5, 5, 5, 7, 7, 7, 7);
    const __m512i sgB = _mm512_setr_epi32(9, 9, 9, 9, 11, 11, 11, 11, 13, 13, 13, 13, 15, 15, 15, 15);
    const __m512i sh7 = _mm512_set4_epi32(21, 14, 7, 0);
    const __m512i k127 = _mm512_set1_epi32(127), k15 = _mm512_set1_epi32(15), one32 = _mm512_set1_epi32(1);
    const __m512i oddn = _mm512_broadcast_i32x4(_mm_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0));
    __m512i sdx[4];   // (SM 2: step j's dwords 0-7 <- 4 j + 1, 8-15 <- 4 j + 3)
    for (int j = 0; j < 4; ++j) {
        alignas(64) int32_t p[16];
        for (int k = 0; k < 16; ++k) p[k] = 4 * j + (k < 8 ? 1 : 3);
        sdx[j] = _mm512_load_si512((const void*) p);
    }
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t) i * sizeof(block_iq2_xxs);
            _mm_prefetch((const char*) blk + 2048, _MM_HINT_T0);
            _mm_prefetch((const char*) blk + 2048 + 64, _MM_HINT_T0);
            const __m512i q = _mm512_loadu_si512((const void*) (blk + 2));
            // the block's 32 grid codes (word 8 j + k: step j's entry k)
            const __m512i idx = _mm512_shuffle_epi8(q, gsh);
            const __m512i r0v = _mm512_permutex2var_epi16(T[0], idx, T[1]);
            const __m512i r1v = _mm512_permutex2var_epi16(T[2], idx, T[3]);
            const __m512i r2v = _mm512_permutex2var_epi16(T[4], idx, T[5]);
            const __m512i r3v = _mm512_permutex2var_epi16(T[6], idx, T[7]);
            const __mmask32 m6 = _mm512_test_epi16_mask(idx, b6), m7 = _mm512_test_epi16_mask(idx, b7);
            const __m512i codes = _mm512_mask_blend_epi16(m7, _mm512_mask_blend_epi16(m6, r0v, r1v), _mm512_mask_blend_epi16(m6, r2v, r3v));
            // the block's 32 sign bytes (step j: bytes 8 j .. 8 j + 7)
            __m512i sa = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi32(sgA, q), sh7), k127);
            __m512i sb = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi32(sgB, q), sh7), k127);
            sa = _mm512_or_si512(sa, _mm512_shuffle_epi8(oddn, _mm512_and_si512(_mm512_xor_si512(sa, _mm512_srli_epi32(sa, 4)), k15)));
            sb = _mm512_or_si512(sb, _mm512_shuffle_epi8(oddn, _mm512_and_si512(_mm512_xor_si512(sb, _mm512_srli_epi32(sb, 4)), k15)));
            const __m128i xa = _mm512_cvtepi32_epi8(sa), xb = _mm512_cvtepi32_epi8(sb);
            uint64_t smv[4];
            smv[0] = (uint64_t) _mm_cvtsi128_si64(xa);
            smv[1] = (uint64_t) _mm_extract_epi64(xa, 1);
            smv[2] = (uint64_t) _mm_cvtsi128_si64(xb);
            smv[3] = (uint64_t) _mm_extract_epi64(xb, 1);
            // the 8 scales 2 s + 1 (word 4 c + 2: chunk c)
            const __m512i scl = _mm512_or_si512(_mm512_srli_epi32(q, 27), one32);
            const __m512i scl2 = _mm512_or_si512(scl, _mm512_slli_epi32(scl, 16));   // (SM 2: both words of a dword)
            __m512i acc[NT];
            for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_si512();
            for (int j = 0; j < 4; ++j) {
                const __m512i cw = _mm512_srlv_epi16(_mm512_permutexvar_epi16(rep[j], codes), wsh);
                const __m512i g = _mm512_shuffle_epi8(mag, _mm512_and_si512(cw, k3));
                __m512i sc;
                if constexpr (SM == 0) sc = _mm512_permutexvar_epi16(spx[j], scl);
                else sc = _mm512_permutexvar_epi32(sdx[j], scl2);
                const __mmask64 m = _cvtu64_mask64(smv[j]);
                for (int t = 0; t < NT; ++t) {
                    const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                    const __m512i ys = _mm512_mask_sub_epi8(yv, m, zero, yv);
                    acc[t] = _mm512_add_epi32(acc[t], _mm512_madd_epi16(_mm512_maddubs_epi16(g, ys), sc));
                }
            }
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            const float dx = h2f(dh);
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(fold(acc[t])), accf[t]);
        }
        for (int t = 0; t < NT; ++t) out[t][r - r0] = 0.125f * hsum_ggml(accf[t]);
    }
}


// ---- IQ3_XXS rows with the grid in registers: every iq3xxs_grid byte is one of 8 levels (4, 12, .. 62), so an
// entry (4 weights) is four 4-bit codes, 16 bits, the grid 8 zmm.  Layout: weight 2m at bits 4m, 2m + 1 at 8 + 4m, so a
// per-word shift by 4m leaves each byte its weight's code in bits 0-3.  A block: 64 grid indices -> 2 x (4 vpermi2w +
// blends); the 8 sign words and scales as the IQ2_XXS rows above.  ggml's bits (own_check).
alignas(64) uint16_t g_code4x[256];
bool g_iq3xxs_v2 = false;
bool build_code4x() {
    static const int lv[8] = {4, 12, 20, 28, 36, 44, 52, 62};
    for (int i = 0; i < 256; ++i) {
        unsigned c = 0;
        for (int wv = 0; wv < 4; ++wv) {
            const int b = (int) ((iq3xxs_grid[i] >> (8 * wv)) & 255u);
            int l = -1;
            for (int j = 0; j < 8; ++j)
                if (lv[j] == b) l = j;
            if (l < 0) return false;
            c |= (unsigned) l << ((wv & 1) ? 8 + 4 * (wv >> 1) : 4 * (wv >> 1));
        }
        g_code4x[i] = (uint16_t) c;
    }
    return true;
}
IQV2_ATTR inline __m512i look4(const __m512i* T, __m512i idx) {   // 256 words of codes by a 16-bit index
    const __m512i b6 = _mm512_set1_epi16(64), b7 = _mm512_set1_epi16(128);
    const __m512i a = _mm512_permutex2var_epi16(T[0], idx, T[1]);
    const __m512i b = _mm512_permutex2var_epi16(T[2], idx, T[3]);
    const __m512i c = _mm512_permutex2var_epi16(T[4], idx, T[5]);
    const __m512i d = _mm512_permutex2var_epi16(T[6], idx, T[7]);
    const __mmask32 m6 = _mm512_test_epi16_mask(idx, b6), m7 = _mm512_test_epi16_mask(idx, b7);
    return _mm512_mask_blend_epi16(m7, _mm512_mask_blend_epi16(m6, a, b), _mm512_mask_blend_epi16(m6, c, d));
}
int g_iq3xxs_sm = 0;
template <int NT, int SM = 0>
IQV2_ATTR void rows_iq3xxs_v2(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0,
                              int r1) {
    __m512i T[8];
    for (int k = 0; k < 8; ++k) T[k] = _mm512_load_si512((const void*) (g_code4x + 32 * k));
    const __m512i zero = _mm512_setzero_si512();
    const __m512i mag = _mm512_broadcast_i32x4(_mm_setr_epi8(4, 12, 20, 28, 36, 44, 52, 62, 0, 0, 0, 0, 0, 0, 0, 0));
    const __m512i k7 = _mm512_set1_epi8(7);
    const __m512i wsh = _mm512_set1_epi32(0x00040000);   // word 0 of a dword: 0, word 1: 4
    __m512i rep[2], spx[4];   // step j: dword k (both words) <- code 16 (j & 1) + k of codes[j >> 1]
    for (int h = 0; h < 2; ++h) {
        alignas(64) uint16_t p[32];
        for (int k = 0; k < 16; ++k) p[2 * k] = p[2 * k + 1] = (uint16_t) (16 * h + k);
        rep[h] = _mm512_load_si512((const void*) p);
    }
    for (int j = 0; j < 4; ++j) {
        alignas(64) uint16_t s[32];
        for (int k = 0; k < 32; ++k) s[k] = (uint16_t) (4 * j + (k < 16 ? 0 : 2));
        spx[j] = _mm512_load_si512((const void*) s);
    }
    __m512i sdx[4];   // (SM 1: step j's dwords 0-7 <- 2 j, 8-15 <- 2 j + 1)
    for (int j = 0; j < 4; ++j) {
        alignas(64) int32_t p[16];
        for (int k = 0; k < 16; ++k) p[k] = 2 * j + (k < 8 ? 0 : 1);
        sdx[j] = _mm512_load_si512((const void*) p);
    }
    const __m512i sgA = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    const __m512i sgB = _mm512_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);
    const __m512i sh7 = _mm512_set4_epi32(21, 14, 7, 0);
    const __m512i k127 = _mm512_set1_epi32(127), k15 = _mm512_set1_epi32(15), one32 = _mm512_set1_epi32(1);
    const __m512i oddn = _mm512_broadcast_i32x4(_mm_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0));
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t) i * sizeof(block_iq3_xxs);
            _mm_prefetch((const char*) blk + 2048, _MM_HINT_T0);
            _mm_prefetch((const char*) blk + 2048 + 64, _MM_HINT_T0);
            __m512i codes[2];
            codes[0] = look4(T, _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*) (blk + 2))));
            codes[1] = look4(T, _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*) (blk + 34))));
            const __m512i sw = _mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*) (blk + 2 + QK_K / 4)));
            __m512i sa = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi32(sgA, sw), sh7), k127);
            __m512i sb = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi32(sgB, sw), sh7), k127);
            sa = _mm512_or_si512(sa, _mm512_shuffle_epi8(oddn, _mm512_and_si512(_mm512_xor_si512(sa, _mm512_srli_epi32(sa, 4)), k15)));
            sb = _mm512_or_si512(sb, _mm512_shuffle_epi8(oddn, _mm512_and_si512(_mm512_xor_si512(sb, _mm512_srli_epi32(sb, 4)), k15)));
            const __m128i xa = _mm512_cvtepi32_epi8(sa), xb = _mm512_cvtepi32_epi8(sb);
            uint64_t smv[4];
            smv[0] = (uint64_t) _mm_cvtsi128_si64(xa);
            smv[1] = (uint64_t) _mm_extract_epi64(xa, 1);
            smv[2] = (uint64_t) _mm_cvtsi128_si64(xb);
            smv[3] = (uint64_t) _mm_extract_epi64(xb, 1);
            const __m512i scl = _mm512_or_si512(_mm512_srli_epi32(sw, 27), one32);   // (word 2 c: chunk c's 2 s + 1)
            const __m512i scl2 = _mm512_or_si512(scl, _mm512_slli_epi32(scl, 16));
            __m512i acc[NT];
            for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_si512();
            for (int j = 0; j < 4; ++j) {
                const __m512i cw = _mm512_srlv_epi16(_mm512_permutexvar_epi16(rep[j & 1], codes[j >> 1]), wsh);
                const __m512i g = _mm512_shuffle_epi8(mag, _mm512_and_si512(cw, k7));
                const __m512i sc = SM == 1 ? _mm512_permutexvar_epi32(sdx[j], scl2) : _mm512_permutexvar_epi16(spx[j], scl);
                const __mmask64 m = _cvtu64_mask64(smv[j]);
                for (int t = 0; t < NT; ++t) {
                    const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                    const __m512i ys = _mm512_mask_sub_epi8(yv, m, zero, yv);
                    acc[t] = _mm512_add_epi32(acc[t], _mm512_madd_epi16(_mm512_maddubs_epi16(g, ys), sc));
                }
            }
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            const float dx = h2f(dh);
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(fold(acc[t])), accf[t]);
        }
        for (int t = 0; t < NT; ++t) out[t][r - r0] = 0.25f * hsum_ggml(accf[t]);
    }
}

// ---- IQ3_S rows with the grid in registers: 512 entries of four 4-bit level codes (levels 1, 3, .. 15) in 16
// zmm, a 9-bit index (qs | a qh bit << 8) by 8 vpermi2w + blends; the explicit sign bits are the mask; 2 scales a step
alignas(64) uint16_t g_code4s[512];
bool g_iq3s_v2 = false;
bool build_code4s() {
    for (int i = 0; i < 512; ++i) {
        unsigned c = 0;
        for (int wv = 0; wv < 4; ++wv) {
            const int b = (int) ((iq3s_grid[i] >> (8 * wv)) & 255u);
            if (b < 1 || b > 15 || (b & 1) == 0) return false;
            c |= (unsigned) ((b - 1) / 2) << ((wv & 1) ? 8 + 4 * (wv >> 1) : 4 * (wv >> 1));
        }
        g_code4s[i] = (uint16_t) c;
    }
    return true;
}
IQV2_ATTR inline __m512i look8(const __m512i* T, __m512i idx) {   // 512 words of codes by a 16-bit index
    __m512i r[8];
    for (int j = 0; j < 8; ++j) r[j] = _mm512_permutex2var_epi16(T[2 * j], idx, T[2 * j + 1]);
    const __mmask32 m6 = _mm512_test_epi16_mask(idx, _mm512_set1_epi16(64));
    const __mmask32 m7 = _mm512_test_epi16_mask(idx, _mm512_set1_epi16(128));
    const __mmask32 m8 = _mm512_test_epi16_mask(idx, _mm512_set1_epi16(256));
    const __m512i a = _mm512_mask_blend_epi16(m7, _mm512_mask_blend_epi16(m6, r[0], r[1]), _mm512_mask_blend_epi16(m6, r[2], r[3]));
    const __m512i b = _mm512_mask_blend_epi16(m7, _mm512_mask_blend_epi16(m6, r[4], r[5]), _mm512_mask_blend_epi16(m6, r[6], r[7]));
    return _mm512_mask_blend_epi16(m8, a, b);
}
template <int NT>
IQV2_ATTR void rows_iq3s_v2(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0,
                            int r1) {
    __m512i T[16];
    for (int k = 0; k < 16; ++k) T[k] = _mm512_load_si512((const void*) (g_code4s + 32 * k));
    const __m512i zero = _mm512_setzero_si512(), hi = _mm512_set1_epi16(256);
    const __m512i mag = _mm512_broadcast_i32x4(_mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, 0, 0, 0, 0, 0, 0, 0, 0));
    const __m512i k7 = _mm512_set1_epi8(7);
    const __m512i wsh = _mm512_set1_epi32(0x00040000);
    __m512i rep[2];
    for (int h = 0; h < 2; ++h) {
        alignas(64) uint16_t p[32];
        for (int k = 0; k < 16; ++k) p[2 * k] = p[2 * k + 1] = (uint16_t) (16 * h + k);
        rep[h] = _mm512_load_si512((const void*) p);
    }
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t) i * sizeof(block_iq3_s);
            _mm_prefetch((const char*) blk + 2048, _MM_HINT_T0);
            _mm_prefetch((const char*) blk + 2048 + 64, _MM_HINT_T0);
            const uint8_t* qh = blk + 2 + QK_K / 4;
            __m512i codes[2];
            codes[0] = look8(T, _mm512_or_si512(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*) (blk + 2))),
                                                _mm512_maskz_mov_epi16((__mmask32) u32(qh), hi)));
            codes[1] = look8(T, _mm512_or_si512(_mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*) (blk + 34))),
                                                _mm512_maskz_mov_epi16((__mmask32) u32(qh + 4), hi)));
            __m512i acc[NT];
            for (int t = 0; t < NT; ++t) acc[t] = _mm512_setzero_si512();
            for (int j = 0; j < 4; ++j) {
                const __m512i cw = _mm512_srlv_epi16(_mm512_permutexvar_epi16(rep[j & 1], codes[j >> 1]), wsh);
                const __m512i g = _mm512_shuffle_epi8(mag, _mm512_and_si512(cw, k7));
                uint64_t sm;
                std::memcpy(&sm, blk + 2 + QK_K / 4 + QK_K / 32 + 8 * j, 8);
                const int sc8 = blk[2 + QK_K / 4 + QK_K / 32 + QK_K / 8 + j];
                const int sa = 2 * (sc8 & 0xf) + 1, sb = 2 * (sc8 >> 4) + 1;
                const __m512i sc = scales4(sa, sa, sb, sb);
                const __mmask64 m = _cvtu64_mask64(sm);
                for (int t = 0; t < NT; ++t) {
                    const __m512i yv = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                    const __m512i ys = _mm512_mask_sub_epi8(yv, m, zero, yv);
                    acc[t] = _mm512_add_epi32(acc[t], _mm512_madd_epi16(_mm512_maddubs_epi16(g, ys), sc));
                }
            }
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            const float dx = h2f(dh);
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(fold(acc[t])), accf[t]);
        }
        for (int t = 0; t < NT; ++t) out[t][r - r0] = hsum_ggml(accf[t]);
    }
}

// ---- IQ2_S rows, grid codes by gather
alignas(64) uint32_t g_c2s_lo[1024], g_c2s_hi[1024];
bool g_iq2s_v2 = false;
bool build_code2s() {
    for (int i = 0; i < 1024; ++i) {
        unsigned c = 0;
        for (int wv = 0; wv < 8; ++wv) {
            const unsigned b = (unsigned) ((iq2s_grid[i] >> (8 * wv)) & 255u);
            const unsigned l = b == 8 ? 0u : b == 25 ? 1u : b == 43 ? 2u : 3u;
            if (l == 3u) return false;
            c |= l << ((wv & 1) ? 8 + (wv & ~1) : wv);   // (as g_code2x: weight 2m at 2m, 2m + 1 at 8 + 2m)
        }
        g_c2s_lo[i] = c;
        g_c2s_hi[i] = c << 16;
    }
    return true;
}
template <int NT>
IQV2_ATTR void rows_iq2s_v2(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0,
                            int r1) {
    const __m512i zero = _mm512_setzero_si512();
    const __m512i mag = _mm512_broadcast_i32x4(_mm_setr_epi8(8, 25, 43, 0, 8, 25, 43, 0, 8, 25, 43, 0, 8, 25, 43, 0));
    const __m512i k3 = _mm512_set1_epi8(3);
    const __m512i wsh = _mm512_set4_epi32(0x00060004, 0x00020000, 0x00060004, 0x00020000);
    __m512i rep[4], sdx[4];   // step j: word 4 k + m <- code 8 j + k; dword q <- scale 4 j + q / 4
    for (int j = 0; j < 4; ++j) {
        alignas(64) uint16_t p[32];
        alignas(64) int32_t d[16];
        for (int k = 0; k < 8; ++k)
            for (int m = 0; m < 4; ++m) p[4 * k + m] = (uint16_t) (8 * j + k);
        for (int q = 0; q < 16; ++q) d[q] = 4 * j + q / 4;
        rep[j] = _mm512_load_si512((const void*) p);
        sdx[j] = _mm512_load_si512((const void*) d);
    }
    const __m512i kff = _mm512_set1_epi32(255), k3d = _mm512_set1_epi32(3), kcd = _mm512_set1_epi32(12);
    const __m512i one32 = _mm512_set1_epi32(1);
    const __m512i qsel = _mm512_setr_epi32(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    const __m512i qsh = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28);
    const __m128i k0f = _mm_set1_epi8(15);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t) r * rb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t) i * sizeof(block_iq2_s);
            _mm_prefetch((const char*) blk + 2048, _MM_HINT_T0);
            _mm_prefetch((const char*) blk + 2048 + 64, _MM_HINT_T0);
            // entry e's index: qs[e] | qh bits 2 e .. 2 e + 1 (of the 8 qh bytes as one word); dword k: entries 2 k, 2 k + 1
            const __m512i qd = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*) (blk + 2)));
            uint64_t qh;
            std::memcpy(&qh, blk + 2 + QK_K / 4, 8);
            const __m512i t = _mm512_srlv_epi32(_mm512_permutexvar_epi32(qsel, _mm512_castsi128_si512(_mm_cvtsi64_si128((long long) qh))), qsh);
            const __m512i ie = _mm512_or_si512(_mm512_and_si512(qd, kff), _mm512_slli_epi32(_mm512_and_si512(t, k3d), 8));
            const __m512i io = _mm512_or_si512(_mm512_srli_epi32(qd, 8), _mm512_slli_epi32(_mm512_and_si512(t, kcd), 6));
            const __m512i codes = _mm512_or_si512(_mm512_i32gather_epi32(ie, (const void*) g_c2s_lo, 4),
                                                  _mm512_i32gather_epi32(io, (const void*) g_c2s_hi, 4));
            // scales: byte c's low nibble the first 16 values of chunk c, its high one the second 16
            uint64_t s8;
            std::memcpy(&s8, blk + 2 + QK_K / 4 + QK_K / 32, 8);
            const __m128i sx = _mm_cvtsi64_si128((long long) s8);
            const __m512i sd = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(_mm_and_si128(sx, k0f), _mm_and_si128(_mm_srli_epi16(sx, 4), k0f)));
            const __m512i s1 = _mm512_or_si512(_mm512_slli_epi32(sd, 1), one32);
            const __m512i scl2 = _mm512_or_si512(s1, _mm512_slli_epi32(s1, 16));
            const uint8_t* sg = blk + 2 + QK_K / 8;
            __m512i acc[NT];
            for (int t2 = 0; t2 < NT; ++t2) acc[t2] = _mm512_setzero_si512();
            for (int j = 0; j < 4; ++j) {
                const __m512i cw = _mm512_srlv_epi16(_mm512_permutexvar_epi16(rep[j], codes), wsh);
                const __m512i g = _mm512_shuffle_epi8(mag, _mm512_and_si512(cw, k3));
                const __m512i sc = _mm512_permutexvar_epi32(sdx[j], scl2);
                const __mmask64 m = _load_mask64((__mmask64*) (const_cast<uint8_t*>(sg) + 8 * j));
                for (int t2 = 0; t2 < NT; ++t2) {
                    const __m512i yv = _mm512_loadu_si512((const void*) (y[t2][i].qs + 64 * j));
                    const __m512i ys = _mm512_mask_sub_epi8(yv, m, zero, yv);
                    acc[t2] = _mm512_add_epi32(acc[t2], _mm512_madd_epi16(_mm512_maddubs_epi16(g, ys), sc));
                }
            }
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            const float dx = h2f(dh);
            for (int t2 = 0; t2 < NT; ++t2)
                accf[t2] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t2][i].d), _mm256_cvtepi32_ps(fold(acc[t2])), accf[t2]);
        }
        for (int t2 = 0; t2 < NT; ++t2) out[t2][r - r0] = 0.125f * hsum_ggml(accf[t2]);
    }
}

template <int TY, int NT>
void x512_pass(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0, int r1) {
    if constexpr (TY == 29) {
        iqx::rows_iq1m<NT>(w, rb, nb, y, out, r0, r1);
    } else if (TY == 16 && g_iq2xxs_v2) {
        if (g_iq2xxs_sm == 2) rows_iq2xxs_v2<NT, 2>(w, rb, nb, y, out, r0, r1);
        else rows_iq2xxs_v2<NT>(w, rb, nb, y, out, r0, r1);
    } else if (TY == 18 && g_iq3xxs_v2) {
        if (g_iq3xxs_sm == 1) rows_iq3xxs_v2<NT, 1>(w, rb, nb, y, out, r0, r1);
        else rows_iq3xxs_v2<NT>(w, rb, nb, y, out, r0, r1);
    } else if (TY == 22 && g_iq2s_v2) {
        rows_iq2s_v2<NT>(w, rb, nb, y, out, r0, r1);
    } else if constexpr (TY == 21) {
        rows_iq3s_v2<NT>(w, rb, nb, y, out, r0, r1);
    } else {
        if (isa().pop512) iqx_pop::rows<TY, NT>(w, rb, nb, y, out, r0, r1);
        else iqx::rows<TY, NT>(w, rb, nb, y, out, r0, r1);
    }
}
// out[t][r - r0] for the rows of TY 17 (IQ2_XS), 18 (IQ3_XXS) or 29 (IQ1_M), 4 tokens a pass (as iq_rows_n)
template <int TY>
void x512_rows(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const block_q8_K* y[4];
        float* o[4];
        const int c = nt - t0 < 4 ? nt - t0 : 4;
        for (int t = 0; t < c; ++t) {
            y[t] = (const block_q8_K*) act[t0 + t];
            o[t] = out[t0 + t];
        }
        switch (c) {
            case 1: x512_pass<TY, 1>(w, rb, nb, y, o, r0, r1); break;
            case 2: x512_pass<TY, 2>(w, rb, nb, y, o, r0, r1); break;
            case 3: x512_pass<TY, 3>(w, rb, nb, y, o, r0, r1); break;
            default: x512_pass<TY, 4>(w, rb, nb, y, o, r0, r1); break;
        }
    }
}

// the calls of `type` these rows take: from how many tokens (0: none).  DS4_IQ512=1: every call of IQ2_XS, IQ3_XXS and
// IQ1_M wherever the CPU runs them; =0: none.  Unset, by the CPU (the rows give ggml-cpu's bits everywhere, so the choice
// only changes the speed): IQ2_XS from one token and IQ1_M from one token, but from two on AMD Zen 4 (family 19h: a
// cautious start there - not measured on an AMD CPU).
// A Xeon Gold 6152 (Skylake-SP), one thread, GB/s of weights against the rows the lane took before (ds4_iq512_rows_test
// --bench): IQ2_XS 1 / 2 / 4 tokens 2.32 / 2.05 / 1.37 -> 3.62 / 3.02 / 2.09, IQ1_M 1.12 / 0.95 / 0.64 -> 2.05 / 1.63 /
// 1.08.  IQ3_XXS keeps the rows above: the VBMI ones where the CPU has VBMI, and on that Xeon the AVX2 ones were faster
// (3.00 / 2.66 / 2.00 against 2.52 / 2.36 / 2.03).  The CPUs that run pdep in microcode never take the IQ1_M rows.
int x512_from(int type) {
    struct From {
        int k[3];   // (IQ2_XS, IQ3_XXS, IQ1_M)
    };
    static const From from = [] {
        const char* v = std::getenv("DS4_IQ512");
        const int mode = v == nullptr || v[0] == '\0' ? -1 : std::atoi(v) != 0 ? 1 : 0;   // (-1 unset)
        const CpuFam f = cpu_fam();
        From m{};
        if (!isa().x512 || mode == 0) return m;
        m.k[0] = 1;
        m.k[1] = mode == 1 ? 1 : 0;
        m.k[2] = pdep_slow_cpu() ? 0 : mode == 1 ? 1 : f.amd && f.fam == 0x19u ? 2 : 1;
        return m;
    }();
    static const int k16 = [] {
        const char* v = std::getenv("DS4_X512_IQ2XXS");
        const int m = v == nullptr ? 0 : std::atoi(v);
        if (m == 2 && isa().x512) g_iq2xxs_v2 = g_code2x_ok = build_code2x();
        if (m == 7 && isa().x512 && (g_code2x_ok = build_code2x())) {
            g_iq2xxs_v2 = true;
            g_iq2xxs_sm = 2;
        }
        return isa().x512 && m != 0 && (m == 1 || g_code2x_ok) ? 1 : 0;
    }();
    if (type == GGML_TYPE_IQ2_XXS) return k16;
    static const int k18 = [] {
        const char* v = std::getenv("DS4_X512_IQ3XXS");
        const int m = v == nullptr ? 0 : std::atoi(v);
        if ((m != 2 && m != 3) || !isa().x512) return -1;
        g_iq3xxs_sm = m - 2;
        g_iq3xxs_v2 = build_code4x();
        return g_iq3xxs_v2 ? 1 : -1;
    }();
    if (type == GGML_TYPE_IQ3_XXS && k18 > 0) return k18;
    static const int k21 = [] {
        const char* v = std::getenv("DS4_X512_IQ3S");
        if (v == nullptr || std::atoi(v) != 2 || !isa().x512) return 0;
        g_iq3s_v2 = build_code4s();
        return g_iq3s_v2 ? 1 : 0;
    }();
    static const int k22 = [] {
        const char* v = std::getenv("DS4_X512_IQ2S");
        const int m = v != nullptr && isa().x512 ? std::max(0, std::atoi(v)) : 0;
        if (m == 3) return (g_iq2s_v2 = build_code2s()) ? 1 : 0;   // (the gather rows)
        return m;
    }();
    if (type == GGML_TYPE_IQ3_S) return k21;
    if (type == GGML_TYPE_IQ2_S) return k22;
    return type == GGML_TYPE_IQ2_XS ? from.k[0] : type == GGML_TYPE_IQ3_XXS ? from.k[1] : type == GGML_TYPE_IQ1_M ? from.k[2] : 0;
}
// a type of these rows (IQ3_XXS when own() took them)
bool x512_type(int type) {
    return type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ1_M || (type == GGML_TYPE_IQ3_XXS && g_x512_18) ||
           (type == GGML_TYPE_IQ2_XXS && g_x512_16) || (type == GGML_TYPE_IQ3_S && g_x512_21) ||
           (type == GGML_TYPE_IQ2_S && g_x512_22);
}

template <int TY>
void iq_rows_n(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    static const bool w512 = [] {
        const char* v = std::getenv("DS4_IQ_AVX2");   // (=1: the AVX2 rows on an AVX-512 CPU, to compare)
        return (TY == 18 || TY == 21) && g_codes_ok && isa().w512 && !(v != nullptr && std::atoi(v) != 0);
    }();
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const block_q8_K* y[4];
        float* o[4];
        const int c = nt - t0 < 4 ? nt - t0 : 4;
        for (int t = 0; t < c; ++t) {
            y[t] = (const block_q8_K*) act[t0 + t];
            o[t] = out[t0 + t];
        }
        if constexpr (TY == 18 || TY == 21) {
            if (w512) {
                switch (c) {
                    case 1: iq3_rows_512<TY, 1>(w, rb, nb, y, o, r0, r1); break;
                    case 2: iq3_rows_512<TY, 2>(w, rb, nb, y, o, r0, r1); break;
                    case 3: iq3_rows_512<TY, 3>(w, rb, nb, y, o, r0, r1); break;
                    default: iq3_rows_512<TY, 4>(w, rb, nb, y, o, r0, r1); break;
                }
                continue;
            }
        }
        if (!isa().avx2) {   // (AVX without AVX2: own() takes these rows only on such a CPU)
            switch (c) {
                case 1: iq_rows_avx1<TY, 1>(w, rb, nb, y, o, r0, r1); break;
                case 2: iq_rows_avx1<TY, 2>(w, rb, nb, y, o, r0, r1); break;
                case 3: iq_rows_avx1<TY, 3>(w, rb, nb, y, o, r0, r1); break;
                default: iq_rows_avx1<TY, 4>(w, rb, nb, y, o, r0, r1); break;
            }
            continue;
        }
        switch (c) {
            case 1: iq_rows_avx2<TY, 1>(w, rb, nb, y, o, r0, r1); break;
            case 2: iq_rows_avx2<TY, 2>(w, rb, nb, y, o, r0, r1); break;
            case 3: iq_rows_avx2<TY, 3>(w, rb, nb, y, o, r0, r1); break;
            default: iq_rows_avx2<TY, 4>(w, rb, nb, y, o, r0, r1); break;
        }
    }
}

void iq1s_rows_n(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt; t0 += 4) {   // (4 tokens a pass, as iq_rows_n: their accumulators stay in registers)
        const block_q8_K* y[4];
        float* o[4];
        const int c = nt - t0 < 4 ? nt - t0 : 4;
        for (int t = 0; t < c; ++t) {
            y[t] = (const block_q8_K*) act[t0 + t];
            o[t] = out[t0 + t];
        }
        switch (c) {
            case 1: iq1s_rows_avx2<1>(w, rb, nb, y, o, r0, r1); break;
            case 2: iq1s_rows_avx2<2>(w, rb, nb, y, o, r0, r1); break;
            case 3: iq1s_rows_avx2<3>(w, rb, nb, y, o, r0, r1); break;
            default: iq1s_rows_avx2<4>(w, rb, nb, y, o, r0, r1); break;
        }
    }
}
#endif  // IQ_X86

// out[t][r - r0] for the rows of `type` (an own type only)
void own_rows(int type, const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0,
              int r1) {
#if defined(IQ_X86)
    if (type == GGML_TYPE_IQ2_XXS) {
        if (g_x512_16) return x512_rows<16>(w, rb, n, act, nt, out, r0, r1);
        if (g_iq2v > 0) return kc::iq2v::rows(g_iq2v, w, rb, n, act, nt, out, r0, r1);
        return iq_rows_n<16>(w, rb, n, act, nt, out, r0, r1);
    }
    if (type == GGML_TYPE_IQ2_S) {
        if (g_x512_22) return x512_rows<22>(w, rb, n, act, nt, out, r0, r1);
        if (g_iq2sv > 0) return kc::iq2v::rows(10 + g_iq2sv, w, rb, n, act, nt, out, r0, r1);
        return iq_rows_n<22>(w, rb, n, act, nt, out, r0, r1);
    }
    if (type == GGML_TYPE_IQ3_XXS) {
        if (g_iq3v > 0 && (nt == 1 || g_iq3v_multi)) return kc::iq3v::rows_iq3xxs(g_iq3v, w, rb, n, act, nt, out, r0, r1);
        if (g_x512_18) return x512_rows<18>(w, rb, n, act, nt, out, r0, r1);
        return iq_rows_n<18>(w, rb, n, act, nt, out, r0, r1);
    }
    if (type == GGML_TYPE_IQ3_S) {
        if (g_x512_21) return x512_rows<21>(w, rb, n, act, nt, out, r0, r1);
        return iq_rows_n<21>(w, rb, n, act, nt, out, r0, r1);
    }
    if (type == GGML_TYPE_IQ4_XS) return kc::iq3v::rows_iq4xs(g_iq4v, w, rb, n, act, nt, out, r0, r1);
    if (type == GGML_TYPE_IQ1_S) return iq1s_rows_n(w, rb, n, act, nt, out, r0, r1);
    if (type == GGML_TYPE_IQ2_XS) return x512_rows<17>(w, rb, n, act, nt, out, r0, r1);
    if (type == GGML_TYPE_IQ1_M) return x512_rows<29>(w, rb, n, act, nt, out, r0, r1);
#endif
    (void) type, (void) w, (void) rb, (void) n, (void) act, (void) nt, (void) out, (void) r0, (void) r1;
}

// a block's F16 scale: the first field, or (IQ1_M) the top nibbles of its four scale words
void put_scale(ggml_type t, uint8_t* blk, ggml_fp16_t d) {
    if (t != GGML_TYPE_IQ1_M) {
        std::memcpy(blk, &d, sizeof d);
        return;
    }
    for (int j = 0; j < 4; ++j) {
        uint16_t sw;
        std::memcpy(&sw, blk + QK_K / 8 + QK_K / 16 + 2 * j, 2);
        sw = (uint16_t) ((sw & 0x0fffu) | (((unsigned) d >> (4 * j)) & 15u) << 12);
        std::memcpy(blk + QK_K / 8 + QK_K / 16 + 2 * j, &sw, 2);
    }
}

// our rows against ggml-cpu's dot, bit for bit: random blocks of the type (its F16 scale a small normal value), Q8_K
// activations from ggml's quantizer, 1, 2, 3, 5 and 9 tokens, 13 rows of 8 blocks
bool own_check(int type) {
    ggml_cpu_init();
    const ggml_type t = (ggml_type) type;
    const int n = 2048, rows = 13;
    const size_t rb = ggml_row_size(t, n), bb = ggml_type_size(t), ab = ggml_row_size(GGML_TYPE_Q8_K, n);
    uint64_t st = 0x9E3779B97F4A7C15ull;
    auto next = [&st] {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        return st;
    };
    std::vector<uint8_t> w(rb * rows);
    for (auto& b : w) b = (uint8_t) next();
    for (size_t o = 0; o < w.size(); o += bb) {
        const ggml_fp16_t d = ggml_fp32_to_fp16(0.002f + 0.001f * (float) (next() % 16));
        put_scale(t, &w[o], d);
    }
    const auto* q8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    const auto dot = ggml_get_type_traits_cpu(t)->vec_dot;
    for (int nt : {1, 2, 3, 5, 9}) {
        std::vector<uint8_t> a(ab * (size_t) nt);
        std::vector<float> x((size_t) n), got((size_t) nt * rows), ref((size_t) nt * rows);
        std::vector<const void*> ap((size_t) nt);
        std::vector<float*> op((size_t) nt);
        for (int k = 0; k < nt; ++k) {
            for (auto& v : x) v = ((float) (next() % 2001) - 1000.0f) * 1e-3f;
            q8->from_float(x.data(), a.data() + ab * (size_t) k, n);
            ap[(size_t) k] = a.data() + ab * (size_t) k;
            op[(size_t) k] = got.data() + (size_t) k * rows;
        }
        own_rows(type, w.data(), rb, n, ap.data(), nt, op.data(), 0, rows);
        for (int k = 0; k < nt; ++k)
            for (int r = 0; r < rows; ++r) dot(n, &ref[(size_t) k * rows + r], 0, w.data() + (size_t) r * rb, 0, ap[(size_t) k], 0, 1);
        if (std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) != 0) return false;
    }
    return true;
}

#if defined(IQ_X86)
// the 4-bit rows against ggml-cpu's IQ2_XXS dot, bit for bit: random blocks (a small normal F16 scale), Q8_K
// activations from ggml's quantizer, 1, 2, 3, 5 and 9 tokens, 13 rows of 8 blocks - re-coded, then dotted
bool q4x_check() {
    ggml_cpu_init();
    const ggml_type t = GGML_TYPE_IQ2_XXS;
    const int n = 2048, rows = 13;
    const size_t rb = ggml_row_size(t, n), bb = ggml_type_size(t), ab = ggml_row_size(GGML_TYPE_Q8_K, n);
    const size_t qb = q4x_row_bytes(n);
    uint64_t st = 0x9E3779B97F4A7C15ull;
    auto next = [&st] {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        return st;
    };
    std::vector<uint8_t> w(rb * rows), q((size_t) qb * rows);
    for (auto& b : w) b = (uint8_t) next();
    for (size_t o = 0; o < w.size(); o += bb) put_scale(t, &w[o], ggml_fp32_to_fp16(0.002f + 0.001f * (float) (next() % 16)));
    for (int r = 0; r < rows; ++r) q4x_convert_row(w.data() + (size_t) r * rb, n, q.data() + (size_t) r * qb);
    const auto* q8 = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    const auto dot = ggml_get_type_traits_cpu(t)->vec_dot;
    for (int nt : {1, 2, 3, 5, 9}) {
        std::vector<uint8_t> a(ab * (size_t) nt);
        std::vector<float> x((size_t) n), got((size_t) nt * rows), ref((size_t) nt * rows);
        std::vector<const void*> ap((size_t) nt);
        std::vector<float*> op((size_t) nt);
        for (int k = 0; k < nt; ++k) {
            for (auto& v : x) v = ((float) (next() % 2001) - 1000.0f) * 1e-3f;
            q8->from_float(x.data(), a.data() + ab * (size_t) k, n);
            ap[(size_t) k] = a.data() + ab * (size_t) k;
            op[(size_t) k] = got.data() + (size_t) k * rows;
        }
        q4x_rows_n(q.data(), qb, n, ap.data(), nt, op.data(), 0, rows);
        for (int k = 0; k < nt; ++k)
            for (int r = 0; r < rows; ++r) dot(n, &ref[(size_t) k * rows + r], 0, w.data() + (size_t) r * rb, 0, ap[(size_t) k], 0, 1);
        if (std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) != 0) return false;
    }
    return true;
}

// The weights the variants are timed on (own()): rows of the type in a buffer larger than a CPU's
// caches, walked in turn - in the lane each call's experts come from RAM, and a form with a large table (IQ2_XXS's
// one-table forms: 256 KB) loses its edge to the weights' traffic there, which rows that stay in the caches (a small
// set timed over and over) never show: on Sun's Zen 5 a one-table form timed 39 us there against the blend form's 43
// ran a lane call in 5.5-6.2 ms against its 5.15; on streamed rows it times 94-121 us against 76-92
// (the rows' length: the engine's, when it said - iq_cpu_row_hint - else 4096.  A row's own work beside its blocks'
//  weighs more in short rows: on Sun's Zen 5 the AVX2 blend rows and the AVX-512 rows timed alike on rows of 4096 and
//  the lane's calls on rows of 1536 ran 6-11 % apart)
std::atomic<int> g_row_hint{0};
int tv_n() {
    const int h = g_row_hint.load(std::memory_order_relaxed);
    return h > 0 ? h : 4096;
}
struct TvBuf {
    std::vector<uint8_t> w;
    size_t rb = 0, rows = 0, at = 0;
    TvBuf(int type, size_t bytes) {
        const ggml_type t = (ggml_type) type;
        rb = ggml_row_size(t, tv_n());
        rows = std::max<size_t>(64, bytes / rb);
        w.resize(rb * rows);
        uint64_t st = 0x2545F4914F6CDD1Dull;
        for (size_t o = 0; o + 8 <= w.size(); o += 8) {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            std::memcpy(&w[o], &st, 8);
        }
        const size_t bb = ggml_type_size(t);
        const ggml_fp16_t d = ggml_fp32_to_fp16(0.003f);
        for (size_t o = 0; o + bb <= w.size(); o += bb) put_scale(t, &w[o], d);
    }
    const uint8_t* next(size_t n_rows) {   // the next n_rows, the oldest the caches hold the least
        if (at + n_rows > rows) at = 0;
        const uint8_t* p = w.data() + at * rb;
        at += n_rows;
        return p;
    }
};
// the time (us, best of 5 rounds) of 32 rows of 16 blocks of the type against nt tokens: ours with the IQ3 grids as
// broadcasts + blends (variant 1) or by vpgatherdd (2) - IQ2_XXS: its one-table form (2) - or the native lane's rows
// (0: the GLM lane's / ggml-cpu's), on big's rows when given (every call fresh ones), else on one small set
double time_variant(int type, int variant, int nt = 1, TvBuf* big = nullptr) {
    const ggml_type t = (ggml_type) type;
    const int n = big ? tv_n() : 4096, rows = std::max(8, 32 * 4096 / n);   // (the same work a call whatever n)
    const size_t rb = ggml_row_size(t, n), bb = ggml_type_size(t), ab = ggml_row_size(GGML_TYPE_Q8_K, n);
    std::vector<uint8_t> w(big ? 0 : rb * rows), a(ab * (size_t) nt);
    uint32_t s = 12345u;
    for (auto& b : w) b = (uint8_t) ((s = s * 1664525u + 1013904223u) >> 24);
    for (size_t o = 0; o < w.size(); o += bb) {
        const ggml_fp16_t d = ggml_fp32_to_fp16(0.003f);
        put_scale(t, &w[o], d);
    }
    auto rows_w = [&]() -> const uint8_t* { return big ? big->next((size_t) rows) : w.data(); };
    std::vector<float> x((size_t) n), y((size_t) rows * nt);
    std::vector<const void*> ap((size_t) nt);
    std::vector<float*> yp((size_t) nt);
    for (int k = 0; k < nt; ++k) {
        for (auto& v : x) v = (float) ((int) ((s = s * 1664525u + 1013904223u) >> 16) - 32768) / 32768.0f;
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x.data(), a.data() + ab * (size_t) k, n);
        ap[(size_t) k] = a.data() + ab * (size_t) k;
        yp[(size_t) k] = y.data() + (size_t) rows * k;
    }
    kc::NativeFmt nf;   // (the native rows timed as a gate / up pair of the same rows: 2 x rows dots, as ours below)
    std::string err;
    if (variant == 0 && !kc::native_fmt(type, type, n, QK_K, nf, err)) return 1e30;
    bool* gflag = type == GGML_TYPE_IQ3_XXS ? &g_gather18 : type == GGML_TYPE_IQ3_S ? &g_gather21 :
                  type == GGML_TYPE_IQ2_XXS ? &g_ct16 : nullptr;
    const bool keep = gflag != nullptr && *gflag;
    if (gflag != nullptr) *gflag = variant == 2;
    int* gv = type == GGML_TYPE_IQ2_XXS ? &g_iq2v : type == GGML_TYPE_IQ2_S ? &g_iq2sv :
              type == GGML_TYPE_IQ3_XXS ? &g_iq3v : type == GGML_TYPE_IQ4_XS ? &g_iq4v : nullptr;
    const int keep_v = gv != nullptr ? *gv : 0;   // (IQ2_XXS / IQ2_S / IQ3_XXS / IQ4_XS: variant 2 + v = the second-
    if (gv != nullptr) *gv = variant >= 3 ? variant - 2 : 0;   //  generation form v, for every call while timed)
    bool* gm = type == GGML_TYPE_IQ3_XXS ? &g_iq3v_multi : type == GGML_TYPE_IQ4_XS ? &g_iq4v_multi : nullptr;
    const bool keep_m = gm != nullptr && *gm;
    if (gm != nullptr) *gm = true;
    double best = 1e30;
    for (int round = 0; round < 6; ++round) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int rep = 0; rep < 4; ++rep) {
            const uint8_t* w1 = rows_w();
            const uint8_t* w2 = rows_w();
            if (variant == 0) {
                kc::native_gu_rows_split(nf, w1, w2, ap.data(), nt, yp.data(), 0, rows,
                                         std::numeric_limits<float>::infinity());
            } else {
                own_rows(type, w1, rb, n, ap.data(), nt, yp.data(), 0, rows);
                own_rows(type, w2, rb, n, ap.data(), nt, yp.data(), 0, rows);
            }
        }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        if (round > 0) best = std::min(best, us);
    }
    if (gflag != nullptr) *gflag = keep;
    if (gv != nullptr) *gv = keep_v;
    if (gm != nullptr) *gm = keep_m;
    return best;
}
#endif  // IQ_X86

#if defined(IQ_X86)
// the 4-bit rows' forms (iq_cpu_q4x_ok, once its rows above passed q4x_check): each second-generation form this CPU
// runs checked the same way, then all timed on 64 MB of streamed rows (as the lane's come from RAM) at 1 and 4 tokens
// in turns, the fastest over both kept (they give the same bits: the choice is time only).  DS4_Q4XV=0: the rows above
void q4x_pick() {
    const char* e = std::getenv("DS4_Q4XV");
    if (e != nullptr && std::atoi(e) == 0) return;
    bool vok[4] = {true, isa().avx2, isa().avx2 && isa().vnni256 && kc::iq3v::vnni_form(), isa().z512};
    for (int v = 1; v <= 3; ++v)
        if (vok[v]) {
            g_q4xv = v;
            vok[v] = q4x_check();
            g_q4xv = 0;
        }
    const int n = tv_n() % QK_K == 0 ? tv_n() : 4096, rows = std::max(8, 32 * 4096 / n);
    const size_t qb = q4x_row_bytes(n), ib = ggml_row_size(GGML_TYPE_IQ2_XXS, n), ab = ggml_row_size(GGML_TYPE_Q8_K, n);
    const size_t nr = std::max<size_t>(64, ((size_t) 64 << 20) / qb);
    std::vector<uint8_t> src(ib), q(qb * nr), a(ab * 4);
    uint64_t st = 0x2545F4914F6CDD1Dull;
    auto next = [&st] {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        return st;
    };
    for (size_t r = 0; r < nr; ++r) {   // (random IQ2_XXS rows, re-coded)
        for (auto& b : src) b = (uint8_t) next();
        for (size_t o = 0; o < ib; o += sizeof(block_iq2_xxs)) put_scale(GGML_TYPE_IQ2_XXS, &src[o], ggml_fp32_to_fp16(0.003f));
        q4x_convert_row(src.data(), n, q.data() + r * qb);
    }
    std::vector<float> x((size_t) n), y((size_t) rows * 4);
    std::vector<const void*> ap(4);
    std::vector<float*> yp(4);
    for (int k = 0; k < 4; ++k) {
        for (auto& v : x) v = (float) ((int) (next() >> 48) - 32768) / 32768.0f;
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x.data(), a.data() + ab * (size_t) k, n);
        ap[(size_t) k] = a.data() + ab * (size_t) k;
        yp[(size_t) k] = y.data() + (size_t) rows * k;
    }
    size_t at = 0;
    auto time_v = [&](int v, int nt) {   // (us, the best of 5 rounds of 8 calls, every call fresh rows)
        g_q4xv = v;
        double best = 1e30;
        for (int round = 0; round < 6; ++round) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int rep = 0; rep < 8; ++rep) {
                if (at + (size_t) rows > nr) at = 0;
                q4x_rows_n(q.data() + at * qb, qb, n, ap.data(), nt, yp.data(), 0, rows);
                at += (size_t) rows;
            }
            const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
            if (round > 0) best = std::min(best, us);
        }
        g_q4xv = 0;
        return best;
    };
    double t1[4] = {1e30, 1e30, 1e30, 1e30}, t4[4] = {1e30, 1e30, 1e30, 1e30};
    for (int it = 0; it < 4; ++it)
        for (int v = 0; v <= 3; ++v)
            if (vok[v]) {
                t1[v] = std::min(t1[v], time_v(v, 1));
                t4[v] = std::min(t4[v], time_v(v, 4));
            }
    int best = 0;
    std::string rep;
    for (int v = 0; v <= 3; ++v) {
        if (vok[v] && t1[v] + t4[v] < t1[best] + t4[best]) best = v;
        rep += " v" + std::to_string(v) + " " + (vok[v] ? std::to_string((int) t1[v]) + "/" + std::to_string((int) t4[v]) : std::string("-"));
    }
    g_q4xv = best;
    if (std::getenv("DS4_IQ_VERBOSE") != nullptr)
        std::fprintf(stderr, "ds4: CPU lane 4-bit IQ2_XXS rows (us at 1 / 4 tokens):%s -> v%d\n", rep.c_str(), best);
}

// IQ4_XS (own()): the second-generation forms this CPU runs, each checked against ggml-cpu's dot, timed against the
// native lane's rows and taken when clearly faster (10 %, as the other types) - a call of several tokens too where
// faster at 4 tokens, else the native lane's multi-token rows.  DS4_IQ4V=0: never (the native lane's rows, as
// before); no_timing (DS4_IQ_OWN=1): the widest form that gives ggml-cpu's bits
bool own_iq4(int type, bool no_timing) {
    const char* e = std::getenv("DS4_IQ4V");
    if (e != nullptr && std::atoi(e) == 0) return false;
    bool vok[4] = {false, isa().avx2, isa().avx2 && isa().vnni256 && kc::iq3v::vnni_form(), isa().z512};
    for (int v = 1; v <= 3; ++v)
        if (vok[v]) {
            g_iq4v = v;
            g_iq4v_multi = true;
            vok[v] = own_check(type);
            g_iq4v = 0;
            g_iq4v_multi = false;
        }
    if (no_timing) {
        for (int v = 3; v >= 1; --v)
            if (vok[v]) {
                g_iq4v = v;
                g_iq4v_multi = true;
                return true;
            }
        return false;
    }
    TvBuf big(type, (size_t) 64 << 20);   // (the weights streamed from RAM, as the lane's are)
    double tn = 1e30, tvs[4] = {1e30, 1e30, 1e30, 1e30};
    for (int it = 0; it < 5; ++it) {
        tn = std::min(tn, time_variant(type, 0, 1, &big));
        for (int v = 1; v <= 3; ++v)
            if (vok[v]) tvs[v] = std::min(tvs[v], time_variant(type, 2 + v, 1, &big));
    }
    int best = 0;
    double tv = 1e30;
    std::string vrep;
    for (int v = 1; v <= 3; ++v) {
        if (vok[v] && tvs[v] < tv) tv = tvs[v], best = v;
        vrep += " v" + std::to_string(v) + " " + (vok[v] ? std::to_string((int) tvs[v]) : std::string("-"));
    }
    const bool take = best > 0 && tv < 0.9 * tn;
    if (take) {
        g_iq4v = best;
        double tn4 = 1e30, tv4 = 1e30;
        for (int it = 0; it < 3; ++it) {
            tn4 = std::min(tn4, time_variant(type, 0, 4, &big));
            tv4 = std::min(tv4, time_variant(type, 2 + best, 4, &big));
        }
        g_iq4v_multi = tv4 < 0.9 * tn4;
        vrep += " | 4 tokens: native " + std::to_string((int) tn4) + " us, v" + std::to_string(best) + " " +
                std::to_string((int) tv4) + " us";
    }
    if (std::getenv("DS4_IQ_VERBOSE") != nullptr)
        std::fprintf(stderr, "ds4: CPU lane %s rows (1 token): native %.0f us,%s -> %s\n", ggml_type_name((ggml_type) type),
                     tn, vrep.c_str(), take ? (std::string("ours (v") + std::to_string(best) + ")").c_str() : "native");
    return take;
}
#endif

#if defined(IQ_X86)
// (AVX without AVX2) own() for IQ3_XXS (k 0), IQ3_S (1), IQ2_XXS (2), IQ2_S (3): iq_rows_avx1, checked against
// ggml-cpu's dot (IQ2_XXS in both forms), then timed against the native lane's rows - ggml-cpu's dot, one token at a
// time, on such a CPU - at 1, 2 and 4 tokens a call; ours from the first count where they are clearly faster (10 %),
// as the AVX-512 rows' x512_from.  A row's decode is the same work at one token, so the gain is in the calls of
// several (a prompt's CPU share, parallel conversations, a verify window).  DS4_IQ_OWN=1: ours from one token, untimed.
int g_avx1_from[4] = {1 << 30, 1 << 30, 1 << 30, 1 << 30};
bool own_avx1(int type, int k, int mode) {
    static std::once_flag once[4];
    static bool ok[4];
    if (mode == 0) return false;
    std::call_once(once[k], [&] {
        const char* name = ggml_type_name((ggml_type) type);
        const bool good = own_check(type);
        bool good_ct = false;   // (IQ2_XXS: the signed grid from one table, as the AVX2 rows' second form)
        if (k == 2) {
            g_ct16 = true;
            good_ct = own_check(type);
            g_ct16 = false;
        }
        if (!good && !good_ct) {
            std::fprintf(stderr, "ds4: CPU lane %s rows: ggml-cpu's (ours on AVX differ from its dot in this build)\n",
                         name);
            return;
        }
        if (mode == 1) {
            if (k == 2) g_ct16 = !good;
            g_avx1_from[k] = 1;
            ok[k] = true;
            return;
        }
        std::string times;
        for (int nt : {1, 2, 4}) {
            double tn = 1e30, tb = 1e30, tc = 1e30;
            for (int it = 0; it < 5; ++it) {   // (in turns, the best of each, as own() does)
                tn = std::min(tn, time_variant(type, 0, nt));
                if (good) tb = std::min(tb, time_variant(type, 1, nt));
                if (good_ct) tc = std::min(tc, time_variant(type, 2, nt));
            }
            char b[96];
            std::snprintf(b, sizeof b, "%s%d: %.0f / %.0f us", times.empty() ? "" : ", ", nt, tn, std::min(tb, tc));
            times += b;
            if (std::min(tb, tc) < 0.9 * tn) {
                g_avx1_from[k] = nt;
                if (k == 2) g_ct16 = tc < tb;
                ok[k] = true;
                break;
            }
        }
        if (ok[k])
            std::fprintf(stderr, "ds4: CPU lane %s rows: ours (AVX) from %d token%s a call%s (native / ours by tokens: %s)\n",
                         name, g_avx1_from[k], g_avx1_from[k] > 1 ? "s" : "", k == 2 && g_ct16 ? ", one table" : "",
                         times.c_str());
        else
            std::fprintf(stderr, "ds4: CPU lane %s rows: ggml-cpu's (ours on AVX no faster: %s)\n", name, times.c_str());
    });
    return ok[k];
}
#endif  // IQ_X86

// our rows for this type, here: IQ3_XXS / IQ3_S on AVX2 or AVX-512 VBMI, IQ2_XXS / IQ2_S / IQ1_S on AVX2 - checked once
// against ggml-cpu's dot (each variant), then the fastest of ours and the native lane's measured on this CPU (they
// give the same bits, so the choice changes no answer).  DS4_IQ_OWN=0: the native lane's rows; =1: ours without
// measuring (DS4_IQ_GATHER=1: the IQ3 grids by vpgatherdd); DS4_IQ_AVX2=1: our AVX2 rows on an AVX-512 CPU too.
// IQ2_XS / IQ1_M (and IQ3_XXS with DS4_IQ512=1) on the AVX-512 rows without VBMI where x512_from says so, checked the
// same way and not timed.  IQ2_XXS / IQ2_S / IQ3_XXS: also the second-generation forms (iq2v_rows.hpp, iq3v_rows.hpp)
// in the same timing; IQ4_XS: those forms only (own_iq4), against the native lane's rows.  On AVX without AVX2:
// own_avx1.
bool own(int type) {
#if defined(IQ_X86)
    int k;
    switch (type) {
        case GGML_TYPE_IQ3_XXS: k = 0; break;
        case GGML_TYPE_IQ3_S: k = 1; break;
        case GGML_TYPE_IQ2_XXS: k = 2; break;
        case GGML_TYPE_IQ2_S: k = 3; break;
        case GGML_TYPE_IQ1_S: k = 4; break;
        case GGML_TYPE_IQ2_XS: k = 5; break;
        case GGML_TYPE_IQ1_M: k = 6; break;
        case GGML_TYPE_IQ4_XS: k = 7; break;   // (the second-generation rows only: iq3v_rows.hpp)
        default: return false;
    }
    static int mode = -1;   // DS4_IQ_OWN: -1 measured, 0 never, 1 always
    static bool force_avx2 = false, force_gather = false;
    static const bool allowed = [] {
        const char* v = std::getenv("DS4_IQ_OWN");
        mode = v == nullptr ? -1 : std::atoi(v) != 0 ? 1 : 0;
        const char* a2 = std::getenv("DS4_IQ_AVX2");
        force_avx2 = a2 != nullptr && std::atoi(a2) != 0;
        const char* gt = std::getenv("DS4_IQ_GATHER");
        force_gather = gt != nullptr && std::atoi(gt) != 0;
        g_codes_ok = build_codes3();   // (the 512-bit rows' tables; without them those rows are not used)
        build_ks64();
        build_ct2x();
        build_avx1_tabs();
        return mode != 0 && (isa().avx2 || isa().avx1);
    }();
    if (!isa().avx2) return isa().avx1 && k <= 3 && own_avx1(type, k, mode);   // (AVX without AVX2: the four IQ2 / IQ3)
    // (IQ2 on an AVX-512 CPU: timed against the GLM lane's AVX-512 rows like any native rows - on Sun's Zen 5 the
    //  blend form ran a lane call of IQ2_XXS 11 % faster at one thread, 6 % at 16; DS4_IQ_AVX2=0: the AVX-512 rows
    //  without timing, as before.  IQ1_S has no such rows)
    const char* a2v = std::getenv("DS4_IQ_AVX2");
    const bool avx2_off = a2v != nullptr && std::atoi(a2v) == 0;
    if (!allowed || ((k == 2 || k == 3) && isa().w512 && avx2_off && !force_avx2) || (k == 4 && !isa().f16c) ||
        ((k == 5 || k == 6) && x512_from(type) == 0))
        return false;
    static std::once_flag once[8];
    static bool ok[8];
    std::call_once(once[k], [&] {
        if (k == 7) {   // (IQ4_XS: the second-generation forms against the native lane's rows, nothing before them)
            ok[k] = own_iq4(type, mode == 1);
            return;
        }
        if (x512_from(type) > 0) {   // (the AVX-512 rows without VBMI: chosen by the CPU, x512_from)
            bool good = false;
            if (k == 6) {   // (IQ1_M: the last step's form that gives ggml-cpu's bits, gcc's FMA first)
                for (bool fused : {true, false}) {
                    g_iq1m_fma = fused;
                    if ((good = own_check(type))) break;
                }
            } else {
                if (k == 0) g_x512_18 = true;
                if (k == 2) g_x512_16 = true;
                if (k == 1) g_x512_21 = true;
                if (k == 3) g_x512_22 = true;
                good = own_check(type);
            }
            const int from = x512_from(type);
            if (good)
                std::fprintf(stderr, "ds4: CPU lane %s rows: AVX-512%s%s\n", ggml_type_name((ggml_type) type),
                             k != 6 && isa().pop512 ? " (VPOPCNTDQ)" : "", from > 1 ? ", from 2 tokens a call" : "");
            else
                std::fprintf(stderr, "ds4: CPU lane %s rows: not the AVX-512 ones (they differ from ggml-cpu's dot in this "
                                     "build)\n", ggml_type_name((ggml_type) type));
            if (good || k > 3) {
                ok[k] = good;
                return;
            }
            g_x512_18 = false;   // (IQ3_XXS: the rows above, chosen as before)
            g_x512_16 = false;
            g_x512_21 = false;
            g_x512_22 = false;
        }
        const bool no_pdep = k == 4 && iq1_no_pdep();
        bool* gflag = k == 0 ? &g_gather18 : k == 1 ? &g_gather21 : k == 2 ? &g_ct16 : nullptr;   // (the second form)
        bool good = false;
        if (k == 4) {   // (IQ1_S: the float steps' form that gives ggml-cpu's bits, gcc's FMAs first)
            for (int m : {3, 0, 1, 2}) {
                g_iq1_fma = m;
                if ((good = own_check(type))) break;
            }
        } else {
            good = own_check(type);   // (the blend form; the 512-bit rows where they serve)
        }
        bool good_g = false;
        if (gflag != nullptr) {
            *gflag = true;
            good_g = own_check(type);
            *gflag = false;
        }
        if (mode == 1) {
            if (gflag != nullptr) *gflag = force_gather && good_g;
            ok[k] = good || (force_gather && good_g);
            return;
        }
        if (no_pdep) {   // (IQ1_S without pdep: ours whenever they give ggml-cpu's bits - nothing to time against a
            ok[k] = good;   // dot that runs pdep in microcode here, or that the test asked to leave out)
            std::fprintf(stderr, "ds4: CPU lane IQ1_S rows: %s\n",
                         !good ? "ggml-cpu's (ours differ from its dot in this build)"
                         : pdep_slow_cpu() ? "ours without pdep (this CPU runs pdep in microcode)"
                                           : "ours without pdep (DS4_IQ1_PDEP=0)");
            return;
        }
        // the variants timed in turns, the best of each kept (other work on the machine - the load's read-ahead, the
        // prompt - then hits them alike), and ours taken only when clearly faster (10 %): the choice changes no answer,
        // a wrong one costs time (Uranus' Golden Cove: one-shot timings 30-80 % apart run to run, the choice flipping)
        // (IQ1_S timed on 4 tokens, where the two differ most: ours are ~2.3x ggml-cpu's there, ~1.25x on one)
        const int nt = k == 4 ? 4 : 1;
        double tn = 1e30, tb = 1e30, tg = 1e30;
        TvBuf big(type, (size_t) 64 << 20);   // (the weights streamed from RAM, as the lane's are)
        for (int it = 0; it < 5; ++it) {
            tn = std::min(tn, time_variant(type, 0, nt, &big));
            if (good) tb = std::min(tb, time_variant(type, 1, nt, &big));
            if (good_g) tg = std::min(tg, time_variant(type, 2, nt, &big));
        }
        if (gflag != nullptr) *gflag = tg < tb;
        double tv = 1e30;
        std::string vrep;
        if (k == 2 || k == 3) {   // (IQ2_XXS / IQ2_S: the second-generation forms this CPU runs, each checked
                                  //  against ggml-cpu's dot)
            int& gv = k == 2 ? g_iq2v : g_iq2sv;
            bool& gmulti = k == 2 ? g_iq2v_multi : g_iq2sv_multi;
            static const bool v_on = [] {   // (DS4_IQ2V=0: never these forms - the lane's rows as before)
                const char* e = std::getenv("DS4_IQ2V");
                return e == nullptr || std::atoi(e) != 0;
            }();
            bool vok[4] = {false, v_on && isa().avx2, v_on && isa().avx2 && isa().vnni256 && kc::iq2v::vnni_form(),
                           v_on && isa().z512};
            for (int v = 1; v <= 3; ++v)
                if (vok[v]) {
                    gv = v;
                    vok[v] = own_check(type);
                    gv = 0;
                }
            double tvs[4] = {1e30, 1e30, 1e30, 1e30};
            for (int it = 0; it < 5; ++it)
                for (int v = 1; v <= 3; ++v)
                    if (vok[v]) tvs[v] = std::min(tvs[v], time_variant(type, 2 + v, nt, &big));
            int best = 0;
            for (int v = 1; v <= 3; ++v) {
                if (vok[v] && tvs[v] < tv) tv = tvs[v], best = v;
                vrep += " v" + std::to_string(v) + " " + (vok[v] ? std::to_string((int) tvs[v]) : std::string("-"));
            }
            if (best > 0 && tv < std::min(tb, tg)) {
                gv = best;
                if (gflag != nullptr) *gflag = false;
            }
            // (an AVX-512 CPU's calls of several tokens: the native lane's AVX-512 rows unless the form is faster at 4)
            if (gv > 0 && isa().w512) {
                double tn4 = 1e30, tv4 = 1e30;
                for (int it = 0; it < 3; ++it) {
                    tn4 = std::min(tn4, time_variant(type, 0, 4, &big));
                    tv4 = std::min(tv4, time_variant(type, 2 + gv, 4, &big));
                }
                gmulti = tv4 < 0.9 * tn4;
                vrep += " | 4 tokens: native " + std::to_string((int) tn4) + " us, v" + std::to_string(gv) + " " +
                        std::to_string((int) tv4) + " us";
            }
        }
        else if (k == 0) {   // (IQ3_XXS: the second-generation forms, as IQ2's; the calls of several tokens keep the
                             //  rows above unless the form is faster at 4)
            static const bool v_on = [] {   // (DS4_IQ3V=0: never these forms - the rows as before)
                const char* e = std::getenv("DS4_IQ3V");
                return e == nullptr || std::atoi(e) != 0;
            }();
            const bool vn = isa().vnni256 && kc::iq3v::vnni_form();
            bool vok[6] = {false, v_on && isa().avx2, v_on && isa().avx2 && vn, v_on && isa().avx2,
                           v_on && isa().avx2 && vn, v_on && isa().z512};
            for (int v = 1; v <= 5; ++v)
                if (vok[v]) {
                    g_iq3v = v;
                    g_iq3v_multi = true;
                    vok[v] = own_check(type);
                    g_iq3v = 0;
                    g_iq3v_multi = false;
                }
            double tvs[6] = {1e30, 1e30, 1e30, 1e30, 1e30, 1e30};
            for (int it = 0; it < 5; ++it)
                for (int v = 1; v <= 5; ++v)
                    if (vok[v]) tvs[v] = std::min(tvs[v], time_variant(type, 2 + v, nt, &big));
            int best = 0;
            for (int v = 1; v <= 5; ++v) {
                if (vok[v] && tvs[v] < tv) tv = tvs[v], best = v;
                vrep += " v" + std::to_string(v) + " " + (vok[v] ? std::to_string((int) tvs[v]) : std::string("-"));
            }
            if (best > 0 && tv < std::min(tb, tg)) {
                g_iq3v = best;
                const bool g2 = gflag != nullptr && *gflag;   // (the rows above as chosen: the blend or gather form)
                if (g2 ? good_g : good) {
                    double to4 = 1e30, tv4 = 1e30;
                    for (int it = 0; it < 3; ++it) {
                        to4 = std::min(to4, time_variant(type, g2 ? 2 : 1, 4, &big));
                        tv4 = std::min(tv4, time_variant(type, 2 + best, 4, &big));
                    }
                    g_iq3v_multi = tv4 < to4;
                    vrep += " | 4 tokens: before " + std::to_string((int) to4) + " us, v" + std::to_string(best) + " " +
                            std::to_string((int) tv4) + " us";
                } else {
                    g_iq3v_multi = true;   // (the rows above differ from ggml-cpu's dot here: the form for every call)
                }
            }
        }
        ok[k] = std::min(std::min(tb, tg), tv) < 0.9 * tn;
        if (std::getenv("DS4_IQ_VERBOSE") != nullptr)
            std::fprintf(stderr, "ds4: CPU lane %s rows (%d token%s): native %.0f us, ours %.0f us%s -> %s\n",
                         ggml_type_name((ggml_type) type), nt, nt > 1 ? "s" : "", tn, tb, ((gflag != nullptr ? std::string(" (second form: gather / one table ") + std::to_string((int) tg) + " us)" : std::string()) + vrep).c_str(),
                         ok[k] ? ((k == 2 ? g_iq2v : k == 3 ? g_iq2sv : k == 0 ? g_iq3v : 0) > 0 ? (std::string("ours (v") + std::to_string(k == 2 ? g_iq2v : k == 3 ? g_iq2sv : g_iq3v) + ")").c_str() : gflag != nullptr && *gflag ? "ours (second form)" : "ours") : "native");
    });
    return ok[k];
#else
    (void) type;
    return false;
#endif
}
// iq_cpu_iq1s_rows: whether IQ1_S may take its own rows at all (the engine's one-GPU decode path)
std::atomic<bool> g_iq1_on{true};
// own(type) for a call of nt tokens: IQ1_S's rows for one token too (a decode step's: the vector decode above is ~20 %
// faster than ggml-cpu's dot there) while g_iq1_on - and without pdep (iq1_no_pdep) for every call, ggml-cpu's dot
// taking pdep's microcode on such a CPU
bool own_nt(int type, int nt) {
    (void) nt;
    if (type == GGML_TYPE_IQ1_S && !iq1_no_pdep() && !g_iq1_on.load(std::memory_order_relaxed)) return false;
#if defined(IQ_X86)
    if (!own(type)) return false;
    if (!isa().avx2) return nt >= g_avx1_from[type == GGML_TYPE_IQ3_XXS ? 0 : type == GGML_TYPE_IQ3_S ? 1 :
                                               type == GGML_TYPE_IQ2_XXS ? 2 : 3];   // (own_avx1's threshold)
    if (type == GGML_TYPE_IQ4_XS && nt > 1 && !g_iq4v_multi) return false;   // (the native lane's multi-token rows)
    // (IQ2 on an AVX-512 CPU: ours for a decode's one token, where own() timed them; the AVX-512 multi-token rows
    //  keep the calls of several tokens)
    if ((type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_S) && isa().w512 && nt > 1 &&
        !(type == GGML_TYPE_IQ2_XXS ? g_iq2v > 0 && g_iq2v_multi : g_iq2sv > 0 && g_iq2sv_multi))
        return false;
    return !x512_type(type) || nt >= x512_from(type);   // (IQ1_M on Zen 4: from 2 tokens)
#else
    return own(type);
#endif
}
}  // namespace

bool iq_cpu_fmt(int tg, int td, int n_embd, int n_ff, IqCpu& f, std::string& err) {
    kc::NativeFmt n;
    if (!kc::native_fmt(tg, td, n_embd, n_ff, n, err)) return false;
    f.tg = tg;
    f.td = td;
    f.n_embd = n_embd;
    f.n_ff = n_ff;
    f.gu_act = n.gu_act;
    f.d_act = n.d_act;
    f.gu_row = n.gu_row;
    f.d_row = n.d_row;
    f.act_bytes = n.act_bytes;
    f.h_bytes = n.h_bytes;
    return true;
}

void iq_cpu_prepare_rows(int type) {
    // Keep all original checks and fallback decisions; only their first-use time moves to load.
    detail::prepare_cpu_rows(type, GGML_TYPE_IQ1_S, own_nt, kc::native_rows1_exact, kc::native_multi_rows_exact);
}

#if defined(IQ_X86)
// ---- Q8_K by AVX2: quantize_row_q8_K_ref's steps on 8 lanes - the first value of the largest magnitude (its sign
// kept), iscale = -127 / it, nearest_int(iscale x) by the same 12582912 trick, MIN(127, v), bsums over 16, d = 1 / iscale;
// an all-zero block d = 0 and qs zeroed (bsums left as they were, as the reference leaves them).  F: the multiply and
// the trick's add fused (as a build that contracts the reference's would be) - the one that gives the reference's bytes
// is chosen by q8k_fast_on.  On x86 ggml-cpu's quantize_row_q8_K is that scalar reference.
template <bool F>   // (no FMA in its target, and no contraction: gcc would fuse the multiply and the add into one
// rounding, and a value that rounds to x.5 then goes the other way from the reference's two roundings)
__attribute__((target("avx2"), optimize("fp-contract=off"))) void q8k_avx2(const float* x, block_q8_K* y, int k) {
    const __m256 sgn = _mm256_set1_ps(-0.0f), magic = _mm256_set1_ps(12582912.f);
    const __m256i m23 = _mm256_set1_epi32(0x007fffff), off = _mm256_set1_epi32(0x00400000), c127 = _mm256_set1_epi32(127);
    const __m256i fix = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int i = 0; i < k / QK_K; ++i, x += QK_K) {
        __m256 am = _mm256_setzero_ps();
        for (int j = 0; j < QK_K; j += 8) am = _mm256_max_ps(_mm256_andnot_ps(sgn, _mm256_loadu_ps(x + j)), am);
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(am), _mm256_extractf128_ps(am, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_movehdup_ps(h));
        const float amax = _mm_cvtss_f32(h);
        if (!(amax > 0.0f)) {
            y[i].d = 0;
            std::memset(y[i].qs, 0, QK_K);
            continue;
        }
        const __m256 vam = _mm256_set1_ps(amax);
        int jm = 0;
        for (int j = 0; j < QK_K; j += 8) {
            const int mm = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_andnot_ps(sgn, _mm256_loadu_ps(x + j)), vam, _CMP_EQ_OQ));
            if (mm != 0) {
                jm = j + __builtin_ctz((unsigned) mm);
                break;
            }
        }
        const float iscale = -127.f / x[jm];
        const __m256 vs = _mm256_set1_ps(iscale);
        for (int j = 0; j < QK_K; j += 32) {
            __m256i q[4];
            for (int u = 0; u < 4; ++u) {
                const __m256 xv = _mm256_loadu_ps(x + j + 8 * u);
                const __m256 v = _mm256_add_ps(_mm256_mul_ps(vs, xv), magic);   // (F: kept for the check's two forms; both plain)
                q[u] = _mm256_min_epi32(_mm256_sub_epi32(_mm256_and_si256(_mm256_castps_si256(v), m23), off), c127);
            }
            for (int g2 = 0; g2 < 2; ++g2) {
                const __m256i s = _mm256_add_epi32(q[2 * g2], q[2 * g2 + 1]);
                __m128i t = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
                t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0x4e));
                t = _mm_add_epi32(t, _mm_shuffle_epi32(t, 0xb1));
                y[i].bsums[j / 16 + g2] = (int16_t) _mm_cvtsi128_si32(t);
            }
            const __m256i b = _mm256_packs_epi16(_mm256_packs_epi32(q[0], q[1]), _mm256_packs_epi32(q[2], q[3]));
            _mm256_storeu_si256((__m256i*) (y[i].qs + j), _mm256_permutevar8x32_epi32(b, fix));
        }
        y[i].d = 1 / iscale;
    }
}
// DS4_Q8K_FAST=1: the AVX2 Q8_K, if one form gives the reference's bytes on a test set (ties, zeros, outliers, both signs)
int q8k_fast_on() {
    static const int mode = [] {
        const char* v = std::getenv("DS4_Q8K_FAST");
        if (v == nullptr || std::atoi(v) == 0 || !isa().avx2) return 0;
        std::mt19937 rng(7);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        const int K = 2304 + 2816;   // (both test rows end on whole blocks)
        std::vector<float> xs((size_t) K);
        std::vector<uint8_t> ref((size_t) K / QK_K * sizeof(block_q8_K)), got(ref.size());
        kc::NativeFmt n;
        n.gu_act = GGML_TYPE_Q8_K;
        n.n_embd = K;
        for (int form = 1; form <= 2; ++form) {
            bool same = true;
            for (int it = 0; it < 400 && same; ++it) {
                const float sc = std::ldexp(1.0f, (int) (rng() % 40) - 20);
                for (int j = 0; j < K; ++j) {
                    float a = nd(rng) * sc;
                    const unsigned c = rng() % 64;
                    if (c == 0) a *= 50.0f;                    // outliers
                    if (c == 1) a = 0.0f;
                    if (c == 2 && j > 0) a = -xs[(size_t) j - 1];   // ties of magnitude, other sign
                    if (it % 7 == 0 && (j / QK_K) % 3 == 1) a = 0.0f;   // whole zero blocks
                    if (it % 5 == 0) a = (float) ((int) (a * 4)) / 4.0f;   // round values (ties of nearest_int)
                    xs[(size_t) j] = a;
                }
                std::memset(ref.data(), 0x5a, ref.size());
                std::memset(got.data(), 0x5a, got.size());
                kc::native_quant_act(n, xs.data(), ref.data());
                if (form == 1) q8k_avx2<false>(xs.data(), (block_q8_K*) got.data(), K);
                else q8k_avx2<true>(xs.data(), (block_q8_K*) got.data(), K);
                same = std::memcmp(ref.data(), got.data(), ref.size()) == 0;
            }
            if (same) {
                std::fprintf(stderr, "ds4: CPU lane Q8_K activations: AVX2%s (DS4_Q8K_FAST)\n", form == 2 ? " (fused)" : "");
                return form;
            }
        }
        std::fprintf(stderr, "ds4: CPU lane Q8_K activations: ggml's (the AVX2 form differs from its bytes)\n");
        return 0;
    }();
    return mode;
}
#endif

void iq_cpu_quant(int act, const float* x, int k, void* dst) {
#if defined(IQ_X86)
    if (act == GGML_TYPE_Q8_K && k % QK_K == 0) {
        if (const int m = q8k_fast_on()) {
            if (m == 1) q8k_avx2<false>(x, (block_q8_K*) dst, k);
            else q8k_avx2<true>(x, (block_q8_K*) dst, k);
            return;
        }
    }
#endif
    kc::NativeFmt n;
    n.gu_act = act;
    n.n_embd = k;
    kc::native_quant_act(n, x, dst);
}

#ifdef MAYA_LING_SWIGLU   // (maya-ling only: a negative limit = the post-SiLU clamp; no other engine builds this)
// native_gu_rows_split has no post-SiLU clamp (and the shared kernel file stays as every other engine has it), so the
// gate rows and the up rows are taken as plain dot products - native_down_rows_split on a copy of the format whose
// "down" type, row bytes and length are the gate/up ones: the same exact rows (or ggml-cpu's dot) the split gate/up
// reads - and the clamped epilogue runs here on the same values.
static void gu_rows_post_clamp(const kc::NativeFmt& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt,
                        float* const* ff, int r0, int r1, float limit) {
    if (r1 <= r0) return;
    kc::NativeFmt d = f;
    d.d_type = f.gu_type;
    d.d_row = f.gu_row;
    d.n_ff = f.n_embd;
    const int nr = r1 - r0;
    thread_local std::vector<float> buf;
    thread_local std::vector<float*> go, uo;
    buf.resize((size_t) 2 * nt * nr);
    go.resize((size_t) nt);
    uo.resize((size_t) nt);
    for (int t = 0; t < nt; ++t) {
        go[(size_t) t] = buf.data() + (size_t) t * nr;
        uo[(size_t) t] = buf.data() + (size_t) (nt + t) * nr;
    }
    kc::native_down_rows_split(d, gate + (size_t) r0 * f.gu_row, act, nt, go.data(), 0, nr);
    kc::native_down_rows_split(d, up + (size_t) r0 * f.gu_row, act, nt, uo.data(), 0, nr);
    const float L = -limit;
    for (int t = 0; t < nt; ++t)
        for (int r = 0; r < nr; ++r) {
            const float g = go[(size_t) t][r], u = uo[(size_t) t][r];
            ff[t][r0 + r] = std::fmin(g / (1.f + std::exp(-g)), L) * std::fmin(std::fmax(u, -L), L);
        }
}
#endif

void iq_cpu_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt,
                    float* const* ff, int r0, int r1, float limit) {
    if (r1 > r0 && own_nt(f.tg, nt)) {   // (native_gu_rows_split's epilogue, on the same values)
        const int nr = r1 - r0;
        thread_local std::vector<float> buf;
        thread_local std::vector<float*> go, uo;
        buf.resize((size_t) 2 * nt * nr);
        go.resize((size_t) nt);
        uo.resize((size_t) nt);
        for (int t = 0; t < nt; ++t) {
            go[(size_t) t] = buf.data() + (size_t) t * nr;
            uo[(size_t) t] = buf.data() + (size_t) (nt + t) * nr;
        }
        own_rows(f.tg, gate, f.gu_row, f.n_embd, act, nt, go.data(), r0, r1);
        own_rows(f.tg, up, f.gu_row, f.n_embd, act, nt, uo.data(), r0, r1);
        for (int t = 0; t < nt; ++t)
            for (int r = 0; r < nr; ++r) {
                float g = go[(size_t) t][r], u = uo[(size_t) t][r];
#ifdef MAYA_LING_SWIGLU   // (maya-ling only: the post-SiLU clamp)
                if (limit < 0.0f) {
                    const float L = -limit;
                    ff[t][r0 + r] = std::fmin(g / (1.f + std::exp(-g)), L) * std::fmin(std::fmax(u, -L), L);
                    continue;
                }
#endif
                if (limit > 0.0f) {
                    g = std::fmin(g, limit);
                    u = std::fmin(std::fmax(u, -limit), limit);
                }
                ff[t][r0 + r] = (g / (1.f + std::exp(-g))) * u;
            }
        return;
    }
#ifdef MAYA_LING_SWIGLU   // (maya-ling only)
    if (limit < 0.0f) {
        gu_rows_post_clamp(native(f), gate, up, act, nt, ff, r0, r1, limit);
        return;
    }
#endif
    kc::native_gu_rows_split(native(f), gate, up, act, nt, ff, r0, r1,
                             limit > 0.0f ? limit : std::numeric_limits<float>::infinity());
}

void iq_cpu_down(const IqCpu& f, const uint8_t* down, const void* const* hq, int nt, float* const* out, int r0, int r1) {
    if (r1 > r0 && own_nt(f.td, nt)) {
        thread_local std::vector<float*> o;
        o.resize((size_t) nt);
        for (int t = 0; t < nt; ++t) o[(size_t) t] = out[t] + r0;
        own_rows(f.td, down, f.d_row, f.n_ff, hq, nt, o.data(), r0, r1);
        return;
    }
    kc::native_down_rows_split(native(f), down, hq, nt, out, r0, r1);
}

void iq_cpu_row_hint(int n) {
#if defined(IQ_X86)
    int z = 0;
    if (n > 0 && n % QK_K == 0) g_row_hint.compare_exchange_strong(z, n);
#else
    (void) n;
#endif
}

bool iq_cpu_q4x_ok(int type) {
#if defined(IQ_X86)
    if (type != GGML_TYPE_IQ2_XXS) return false;
    static const bool ok = [] {
        const char* v = std::getenv("DS4_IQ_Q4X");   // (=0: never)
        if ((v != nullptr && std::atoi(v) == 0) || !isa().avx2) return false;
        const bool good = q4x_grid_ok() && q4x_check();
        if (!good) std::fprintf(stderr, "ds4: CPU lane: the 4-bit IQ2_XXS rows differ from ggml-cpu's dot in this build - not used\n");
        if (good) q4x_pick();
        return good;
    }();
    return ok;
#else
    (void) type;
    return false;
#endif
}

size_t iq_cpu_q4x_row_bytes(int n) {
#if defined(IQ_X86)
    return q4x_row_bytes(n);
#else
    (void) n;
    return 0;
#endif
}

void iq_cpu_q4x_convert(const uint8_t* src, size_t src_row, int rows, int n, uint8_t* dst) {
#if defined(IQ_X86)
    const size_t rb = q4x_row_bytes(n);
    for (int r = 0; r < rows; ++r) q4x_convert_row(src + (size_t) r * src_row, n, dst + (size_t) r * rb);
#else
    (void) src, (void) src_row, (void) rows, (void) n, (void) dst;
#endif
}

void iq_cpu_q4x_gate_up(const IqCpu& f, const uint8_t* gate, const uint8_t* up, const void* const* act, int nt,
                        float* const* ff, int r0, int r1, float limit) {
#if defined(IQ_X86)
    if (r1 <= r0) return;
    const int nr = r1 - r0;
    const size_t rb = q4x_row_bytes(f.n_embd);
    thread_local std::vector<float> buf;
    thread_local std::vector<float*> go, uo;
    buf.resize((size_t) 2 * nt * nr);
    go.resize((size_t) nt);
    uo.resize((size_t) nt);
    for (int t = 0; t < nt; ++t) {
        go[(size_t) t] = buf.data() + (size_t) t * nr;
        uo[(size_t) t] = buf.data() + (size_t) (nt + t) * nr;
    }
    q4x_rows_n(gate, rb, f.n_embd, act, nt, go.data(), r0, r1);
    q4x_rows_n(up, rb, f.n_embd, act, nt, uo.data(), r0, r1);
    for (int t = 0; t < nt; ++t)   // (iq_cpu_gate_up's epilogue, on the same values)
        for (int r = 0; r < nr; ++r) {
            float g = go[(size_t) t][r], u = uo[(size_t) t][r];
#ifdef MAYA_LING_SWIGLU   // (maya-ling only: the post-SiLU clamp)
            if (limit < 0.0f) {
                const float L = -limit;
                ff[t][r0 + r] = std::fmin(g / (1.f + std::exp(-g)), L) * std::fmin(std::fmax(u, -L), L);
                continue;
            }
#endif
            if (limit > 0.0f) {
                g = std::fmin(g, limit);
                u = std::fmin(std::fmax(u, -limit), limit);
            }
            ff[t][r0 + r] = (g / (1.f + std::exp(-g))) * u;
        }
#else
    (void) f, (void) gate, (void) up, (void) act, (void) nt, (void) ff, (void) r0, (void) r1, (void) limit;
#endif
}

void iq_cpu_q4x_down(const IqCpu& f, const uint8_t* down, const void* const* hq, int nt, float* const* out, int r0,
                     int r1) {
#if defined(IQ_X86)
    if (r1 <= r0) return;
    thread_local std::vector<float*> o;
    o.resize((size_t) nt);
    for (int t = 0; t < nt; ++t) o[(size_t) t] = out[t] + r0;
    q4x_rows_n(down, q4x_row_bytes(f.n_ff), f.n_ff, hq, nt, o.data(), r0, r1);
#else
    (void) f, (void) down, (void) hq, (void) nt, (void) out, (void) r0, (void) r1;
#endif
}

int iq_cpu_act_type(int type) {
    kc::NativeFmt n;
    std::string err;
    return kc::native_fmt(type, type, 256, 256, n, err) ? n.gu_act : -1;
}

void iq_cpu_rows(int type, const uint8_t* w, size_t rb, int k, const void* const* act, int nt, float* const* out, int r0,
                 int r1) {
    IqCpu f;   // (a "down" of k inputs: its rows are what iq_cpu_down reads)
    f.td = type;
    f.n_ff = k;
    f.d_row = rb;
    iq_cpu_down(f, w, act, nt, out, r0, r1);
}

bool iq_cpu_own_rows(int type) { return own(type); }
void iq_cpu_iq1s_rows(bool on) { g_iq1_on.store(on, std::memory_order_relaxed); }

bool dense_requant(const uint8_t* q8, int n, int k, int type, std::vector<uint8_t>& out, std::string& err) {
    const ggml_type t = (ggml_type) type;
    if (type < 0 || type >= GGML_TYPE_COUNT || ggml_blck_size(t) <= 0 || k % ggml_blck_size(t) != 0) {
        err = "a row of " + std::to_string(k) + " values does not split in the type's blocks";
        return false;
    }
    const size_t rb = ggml_row_size(t, k), qb = (size_t) k / 32 * 34;
    ggml_quantize_init(t);
    out.assign((size_t) n * rb, 0);
    const int nth = (int) std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::atomic<int> next{0};
    constexpr int kChunk = 32;
    std::vector<std::thread> th;
    for (int w = 0; w < nth; ++w)
        th.emplace_back([&] {
            std::vector<float> f((size_t) kChunk * k);
            for (int r0; (r0 = next.fetch_add(kChunk)) < n;) {
                const int nr = std::min(kChunk, n - r0);
                for (int r = 0; r < nr; ++r) {
                    const uint8_t* row = q8 + (size_t) (r0 + r) * qb;
                    for (int b = 0; b < k / 32; ++b) {
                        const uint8_t* p = row + (size_t) b * 34;
                        const float d = ggml_fp16_to_fp32((ggml_fp16_t) (p[0] | p[1] << 8));
                        for (int j = 0; j < 32; ++j) f[(size_t) r * k + (size_t) b * 32 + j] = d * (float) (int8_t) p[2 + j];
                    }
                }
                ggml_quantize_chunk(t, f.data(), out.data() + (size_t) r0 * rb, 0, nr, k, nullptr);
            }
        });
    for (auto& x : th) x.join();
    return true;
}
#else
bool iq_cpu_fmt(int, int, int, int, IqCpu&, std::string& err) {
    err = "this build has no ggml-cpu (MAYA_NATIVE_EXPERTS=OFF): the low-bit experts' CPU lane is not in it";
    return false;
}
void iq_cpu_prepare_rows(int) {}
void iq_cpu_quant(int, const float*, int, void*) {}
void iq_cpu_gate_up(const IqCpu&, const uint8_t*, const uint8_t*, const void* const*, int, float* const*, int, int,
                    float) {}
void iq_cpu_down(const IqCpu&, const uint8_t*, const void* const*, int, float* const*, int, int) {}
int iq_cpu_act_type(int) { return -1; }
void iq_cpu_row_hint(int) {}
bool iq_cpu_q4x_ok(int) { return false; }
size_t iq_cpu_q4x_row_bytes(int) { return 0; }
void iq_cpu_q4x_convert(const uint8_t*, size_t, int, int, uint8_t*) {}
void iq_cpu_q4x_gate_up(const IqCpu&, const uint8_t*, const uint8_t*, const void* const*, int, float* const*, int, int,
                        float) {}
void iq_cpu_q4x_down(const IqCpu&, const uint8_t*, const void* const*, int, float* const*, int, int) {}
void iq_cpu_rows(int, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}
bool iq_cpu_own_rows(int) { return false; }
void iq_cpu_iq1s_rows(bool) {}
bool dense_requant(const uint8_t*, int, int, int, std::vector<uint8_t>&, std::string& err) {
    err = "this build has no ggml (MAYA_NATIVE_EXPERTS=OFF)";
    return false;
}
#endif

}  // namespace maya::ds4::gguf
