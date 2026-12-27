// src/kernels/cpu/iq1v_rows.cpp - AVX-512 VNNI fused gate/up and down rows for IQ1_S, IQ1_M, and IQ2_XXS.
// Every kernel matches ggml-cpu's vec_dot bit for bit (verified by ds4_iq1_rows_test, ds4_iq512_rows_test,
// ds4_iq_avx1_rows_test, and own_check).  Compiled as a dedicated TU under /arch:AVX512;/fp:strict on MSVC (like
// iq2v_rows_z.cpp) so ds4_iq_cpu.cpp stays baseline x86-64; GCC/Clang use per-function target attributes with
// -ffp-contract=off.
#include "maya/kernels/cpu/iq1v_rows.hpp"

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(MAYA_NO_AVX512VNNI)
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#if defined(__GNUC__) || defined(__clang__)
#define IQ1V_TARGET(s) __attribute__((target(s)))
#define IQ1V_FI __attribute__((always_inline)) inline
#define IQ1V_NOINLINE __attribute__((noinline))
#else
#define IQ1V_TARGET(s)
#define IQ1V_FI __forceinline
#define IQ1V_NOINLINE __declspec(noinline)
#endif
#define IQ1V_VNNI IQ1V_TARGET("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,bmi2,avx2,fma,f16c")
#define IQ1V_Z512 IQ1V_TARGET("avx512f,avx512bw,avx512vl,avx512dq,avx512vbmi,avx512bitalg,avx512vnni,bmi2,avx2,fma,f16c")

namespace maya::kernels::cpu::iq1v {
namespace {

IQ1V_VNNI IQ1V_FI float h2f(uint16_t h) {   // F16 -> F32, hardware F16C (IEEE-754 exact, matches ggml_fp16_to_fp32)
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
}

IQ1V_FI float mul_exact(float a, float b) {
    // Compiled with /fp:strict (MSVC) or -ffp-contract=off (GCC/Clang): no FMA contraction, zero stack spill.
    return a * b;
}

IQ1V_VNNI IQ1V_FI float hsum_ggml(__m256 x) {   // ggml's hsum_float_8, exact addition order
    __m128 r = _mm256_extractf128_ps(x, 1);
    r = _mm_add_ps(r, _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

IQ1V_VNNI IQ1V_FI int32_t hsum_i32_8(__m256i v) {
    __m128i r = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0x4E));
    r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0xB1));
    return _mm_cvtsi128_si32(r);
}

IQ1V_VNNI IQ1V_FI __m256i tab4_u64(const uint64_t* t, size_t a, size_t b, size_t c, size_t d) {
    const __m256i va = _mm256_castpd_si256(_mm256_broadcast_sd((const double*) (t + a)));
    const __m256i vb = _mm256_castpd_si256(_mm256_broadcast_sd((const double*) (t + b)));
    const __m256i vc = _mm256_castpd_si256(_mm256_broadcast_sd((const double*) (t + c)));
    const __m256i vd = _mm256_castpd_si256(_mm256_broadcast_sd((const double*) (t + d)));
    return _mm256_blend_epi32(_mm256_blend_epi32(va, vb, 0x0C), _mm256_blend_epi32(vc, vd, 0xC0), 0xF0);
}

constexpr int kGuTile = 64;

// Balanced token chunking (max 6 per pass): avoids lopsided 6+1 / 6+2 tails
// (7 -> 4+3, 8 -> 4+4, 9 -> 5+4, 10 -> 6+4, 11 -> 6+5, 12 -> 6+6).
inline int next_nt_chunk(int rem) {
    if (rem >= 10 || rem == 6) return 6;
    if (rem == 9 || rem == 5) return 5;
    if (rem >= 7 || rem == 4) return 4;
    return rem;
}

// Baseline-ISA SwiGLU epilogue run outside the noinline AVX-512 row loops so
// expf / fminf / fmaxf calls never clobber caller-saved ZMM registers under
// the System V x86-64 ABI (or Windows x64 ZMM16..31).
template <int NT>
inline void swiglu_epilogue(const float (&gbuf)[NT][kGuTile], const float (&ubuf)[NT][kGuTile],
                            float* const* ff, int rb0, int nr, float limit) {
    if (limit > 0.0f) {
        for (int t = 0; t < NT; ++t) {
            float* dst = ff[t] + rb0;
            for (int rr = 0; rr < nr; ++rr) {
                const float g = std::fmin(gbuf[t][rr], limit);
                const float u = std::fmin(std::fmax(ubuf[t][rr], -limit), limit);
                dst[rr] = (g / (1.0f + std::exp(-g))) * u;
            }
        }
    } else {
        for (int t = 0; t < NT; ++t) {
            float* dst = ff[t] + rb0;
            for (int rr = 0; rr < nr; ++rr) {
                const float g = gbuf[t][rr];
                dst[rr] = (g / (1.0f + std::exp(-g))) * ubuf[t][rr];
            }
        }
    }
}

// ============================================================================
// IQ1_S: AVX-512 VNNI bit-exact fused gate/up and 2-row down
// ============================================================================

template <int NT, int J>
IQ1V_VNNI IQ1V_FI void iq1s_step(const uint8_t* qs, const uint8_t* qh_bytes, __m512i ls8, __m512i zero,
                                 const __m512i* yvs, __m512i* acc) {
    uint32_t q0, q1, h01;
    std::memcpy(&q0, qs + 8 * J, 4);
    std::memcpy(&q1, qs + 8 * J + 4, 4);
    std::memcpy(&h01, qh_bytes + 4 * J, 4);
    const uint64_t p0 = _pdep_u64(q0, 0x00ff00ff00ff00ffull) | _pdep_u64(h01 & 0xffffu, 0x0700070007000700ull);
    const uint64_t p1 = _pdep_u64(q1, 0x00ff00ff00ff00ffull) | _pdep_u64(h01 >> 16,      0x0700070007000700ull);
    const __m256i lo = tab4_u64(iq1s_grid, p0 & 0x7ff, (p0 >> 16) & 0x7ff, (p0 >> 32) & 0x7ff, (p0 >> 48) & 0x7ff);
    const __m256i hi = tab4_u64(iq1s_grid, p1 & 0x7ff, (p1 >> 16) & 0x7ff, (p1 >> 32) & 0x7ff, (p1 >> 48) & 0x7ff);
    const __m512i g = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    const __mmask64 nz = _mm512_test_epi8_mask(g, g);
    const __mmask64 gn = _mm512_movepi8_mask(g);
    const __m512i ag_ls = _mm512_maskz_mov_epi8(nz, ls8);
    for (int t = 0; t < NT; ++t) {
        const __m512i ys = _mm512_mask_sub_epi8(yvs[t], gn, zero, yvs[t]);
        acc[t] = _mm512_dpbusd_epi32(acc[t], ag_ls, ys);
    }
}

template <int NT, bool FA>
IQ1V_VNNI IQ1V_NOINLINE void iq1s_fused_gu_tile(const uint8_t* gate, const uint8_t* up, size_t rb, int nb,
                                                const block_q8_K* const* y, float* const* gout, float* const* uout,
                                                int nr, bool ff_fma) {
    const __m512i zero = _mm512_setzero_si512();
    const __m128i c_mask7 = _mm_set1_epi16(7), c_one16 = _mm_set1_epi16(1);
    const __m512i c_s0 = _mm512_set_epi64(0x0202020202020202ll,0x0202020202020202ll,0x0202020202020202ll,0x0202020202020202ll,
                                          0x0000000000000000ll,0x0000000000000000ll,0x0000000000000000ll,0x0000000000000000ll);
    const __m512i c_s1 = _mm512_set_epi64(0x0606060606060606ll,0x0606060606060606ll,0x0606060606060606ll,0x0606060606060606ll,
                                          0x0404040404040404ll,0x0404040404040404ll,0x0404040404040404ll,0x0404040404040404ll);
    const __m512i c_s2 = _mm512_set_epi64(0x0a0a0a0a0a0a0a0all,0x0a0a0a0a0a0a0a0all,0x0a0a0a0a0a0a0a0all,0x0a0a0a0a0a0a0a0all,
                                          0x0808080808080808ll,0x0808080808080808ll,0x0808080808080808ll,0x0808080808080808ll);
    const __m512i c_s3 = _mm512_set_epi64(0x0e0e0e0e0e0e0e0ell,0x0e0e0e0e0e0e0e0ell,0x0e0e0e0e0e0e0e0ell,0x0e0e0e0e0e0e0e0ell,
                                          0x0c0c0c0c0c0c0c0cll,0x0c0c0c0c0c0c0c0cll,0x0c0c0c0c0c0c0c0cll,0x0c0c0c0c0c0c0c0cll);
    const __m256i c_dup = _mm256_setr_epi16(0,0, 1,1, 2,2, 3,3, 4,4, 5,5, 6,6, 7,7);

    for (int r = 0; r < nr; ++r) {
        const uint8_t* rg = gate + (size_t) r * rb;
        const uint8_t* ru = up + (size_t) r * rb;
        __m256 accfg[NT], accfu[NT];
        float acc1g[NT], acc1u[NT];
        for (int t = 0; t < NT; ++t) {
            accfg[t] = accfu[t] = _mm256_setzero_ps();
            acc1g[t] = acc1u[t] = 0.0f;
        }
        for (int i = 0; i < nb; ++i) {
            const uint8_t* bg = rg + (size_t) i * sizeof(block_iq1_s);
            const uint8_t* bu = ru + (size_t) i * sizeof(block_iq1_s);
            _mm_prefetch((const char*) bg + 512, _MM_HINT_T0);
            _mm_prefetch((const char*) bu + 512, _MM_HINT_T0);
            uint16_t dhg, dhu;
            std::memcpy(&dhg, bg, 2);
            std::memcpy(&dhu, bu, 2);
            const __m128i qhg = _mm_loadu_si128((const __m128i*) (bg + 34));
            const __m128i qhu = _mm_loadu_si128((const __m128i*) (bu + 34));
            const __m128i lsg = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhg, 12), c_mask7), 1), c_one16);
            const __m128i lsu = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qhu, 12), c_mask7), 1), c_one16);
            const __m256i slg = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(lsg, _mm_or_si128(qhg, c_one16))));
            const __m256i slu = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(lsu, _mm_or_si128(qhu, c_one16))));
            const __m512i lsg_b = _mm512_broadcast_i32x4(lsg);
            const __m512i lsu_b = _mm512_broadcast_i32x4(lsu);
            __m512i ag[NT], au[NT];
            for (int t = 0; t < NT; ++t) ag[t] = au[t] = _mm512_setzero_si512();
            {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs));
                iq1s_step<NT, 0>(bg + 2, bg + 34, _mm512_shuffle_epi8(lsg_b, c_s0), zero, yvs, ag);
                iq1s_step<NT, 0>(bu + 2, bu + 34, _mm512_shuffle_epi8(lsu_b, c_s0), zero, yvs, au);
            }
            {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64));
                iq1s_step<NT, 1>(bg + 2, bg + 34, _mm512_shuffle_epi8(lsg_b, c_s1), zero, yvs, ag);
                iq1s_step<NT, 1>(bu + 2, bu + 34, _mm512_shuffle_epi8(lsu_b, c_s1), zero, yvs, au);
            }
            {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 128));
                iq1s_step<NT, 2>(bg + 2, bg + 34, _mm512_shuffle_epi8(lsg_b, c_s2), zero, yvs, ag);
                iq1s_step<NT, 2>(bu + 2, bu + 34, _mm512_shuffle_epi8(lsu_b, c_s2), zero, yvs, au);
            }
            {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 192));
                iq1s_step<NT, 3>(bg + 2, bg + 34, _mm512_shuffle_epi8(lsg_b, c_s3), zero, yvs, ag);
                iq1s_step<NT, 3>(bu + 2, bu + 34, _mm512_shuffle_epi8(lsu_b, c_s3), zero, yvs, au);
            }
            const float dxg = h2f(dhg), dxu = h2f(dhu);
            for (int t = 0; t < NT; ++t) {
                const __m256i bs = _mm256_loadu_si256((const __m256i*) y[t][i].bsums);
                const float dg = y[t][i].d * dxg, du = y[t][i].d * dxu;
                const __m256i sg = _mm256_add_epi32(_mm512_castsi512_si256(ag[t]), _mm512_extracti64x4_epi64(ag[t], 1));
                accfg[t] = _mm256_fmadd_ps(_mm256_set1_ps(dg), _mm256_cvtepi32_ps(sg), accfg[t]);
                const float s1g = (float) hsum_i32_8(_mm256_madd_epi16(bs, slg));
                if constexpr (FA) acc1g[t] = std::fma(dg, s1g, acc1g[t]);
                else acc1g[t] = acc1g[t] + mul_exact(dg, s1g);

                const __m256i su = _mm256_add_epi32(_mm512_castsi512_si256(au[t]), _mm512_extracti64x4_epi64(au[t], 1));
                accfu[t] = _mm256_fmadd_ps(_mm256_set1_ps(du), _mm256_cvtepi32_ps(su), accfu[t]);
                const float s1u = (float) hsum_i32_8(_mm256_madd_epi16(bs, slu));
                if constexpr (FA) acc1u[t] = std::fma(du, s1u, acc1u[t]);
                else acc1u[t] = acc1u[t] + mul_exact(du, s1u);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float hfg = hsum_ggml(accfg[t]), hfu = hsum_ggml(accfu[t]);
            gout[t][r] = ff_fma ? std::fma(IQ1S_DELTA, acc1g[t], hfg) : hfg + mul_exact(IQ1S_DELTA, acc1g[t]);
            uout[t][r] = ff_fma ? std::fma(IQ1S_DELTA, acc1u[t], hfu) : hfu + mul_exact(IQ1S_DELTA, acc1u[t]);
        }
    }
}

template <int NT, bool FA>
IQ1V_VNNI IQ1V_NOINLINE void iq1s_rows_n(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y,
                                         float* const* out, int nr, bool ff_fma) {
    const __m512i zero = _mm512_setzero_si512();
    const __m128i c_mask7 = _mm_set1_epi16(7), c_one16 = _mm_set1_epi16(1);
    const __m512i c_s0 = _mm512_set_epi64(0x0202020202020202ll,0x0202020202020202ll,0x0202020202020202ll,0x0202020202020202ll,
                                          0x0000000000000000ll,0x0000000000000000ll,0x0000000000000000ll,0x0000000000000000ll);
    const __m512i c_s1 = _mm512_set_epi64(0x0606060606060606ll,0x0606060606060606ll,0x0606060606060606ll,0x0606060606060606ll,
                                          0x0404040404040404ll,0x0404040404040404ll,0x0404040404040404ll,0x0404040404040404ll);
    const __m512i c_s2 = _mm512_set_epi64(0x0a0a0a0a0a0a0a0all,0x0a0a0a0a0a0a0a0all,0x0a0a0a0a0a0a0a0all,0x0a0a0a0a0a0a0a0all,
                                          0x0808080808080808ll,0x0808080808080808ll,0x0808080808080808ll,0x0808080808080808ll);
    const __m512i c_s3 = _mm512_set_epi64(0x0e0e0e0e0e0e0e0ell,0x0e0e0e0e0e0e0e0ell,0x0e0e0e0e0e0e0e0ell,0x0e0e0e0e0e0e0e0ell,
                                          0x0c0c0c0c0c0c0c0cll,0x0c0c0c0c0c0c0c0cll,0x0c0c0c0c0c0c0c0cll,0x0c0c0c0c0c0c0c0cll);
    const __m256i c_dup = _mm256_setr_epi16(0,0, 1,1, 2,2, 3,3, 4,4, 5,5, 6,6, 7,7);

    int r = 0;
    if constexpr (NT <= 3) {
        for (; r + 1 < nr; r += 2) {
            const uint8_t* row0 = w + (size_t) r * rb;
            const uint8_t* row1 = row0 + rb;
            __m256 accf0[NT], accf1[NT];
            float acc10[NT], acc11[NT];
            for (int t = 0; t < NT; ++t) {
                accf0[t] = accf1[t] = _mm256_setzero_ps();
                acc10[t] = acc11[t] = 0.0f;
            }
            for (int i = 0; i < nb; ++i) {
                const uint8_t* b0 = row0 + (size_t) i * sizeof(block_iq1_s);
                const uint8_t* b1 = row1 + (size_t) i * sizeof(block_iq1_s);
                _mm_prefetch((const char*) b0 + 512, _MM_HINT_T0);
                _mm_prefetch((const char*) b1 + 512, _MM_HINT_T0);
                uint16_t dh0, dh1;
                std::memcpy(&dh0, b0, 2);
                std::memcpy(&dh1, b1, 2);
                const __m128i qh0 = _mm_loadu_si128((const __m128i*) (b0 + 34));
                const __m128i qh1 = _mm_loadu_si128((const __m128i*) (b1 + 34));
                const __m128i ls0 = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh0, 12), c_mask7), 1), c_one16);
                const __m128i ls1 = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh1, 12), c_mask7), 1), c_one16);
                const __m256i sl0 = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(ls0, _mm_or_si128(qh0, c_one16))));
                const __m256i sl1 = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(ls1, _mm_or_si128(qh1, c_one16))));
                const __m512i ls0_b = _mm512_broadcast_i32x4(ls0);
                const __m512i ls1_b = _mm512_broadcast_i32x4(ls1);
                __m512i a0[NT], a1[NT];
                for (int t = 0; t < NT; ++t) a0[t] = a1[t] = _mm512_setzero_si512();
                {
                    __m512i yvs[NT];
                    for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs));
                    iq1s_step<NT, 0>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(ls0_b, c_s0), zero, yvs, a0);
                    iq1s_step<NT, 0>(b1 + 2, b1 + 34, _mm512_shuffle_epi8(ls1_b, c_s0), zero, yvs, a1);
                }
                {
                    __m512i yvs[NT];
                    for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64));
                    iq1s_step<NT, 1>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(ls0_b, c_s1), zero, yvs, a0);
                    iq1s_step<NT, 1>(b1 + 2, b1 + 34, _mm512_shuffle_epi8(ls1_b, c_s1), zero, yvs, a1);
                }
                {
                    __m512i yvs[NT];
                    for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 128));
                    iq1s_step<NT, 2>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(ls0_b, c_s2), zero, yvs, a0);
                    iq1s_step<NT, 2>(b1 + 2, b1 + 34, _mm512_shuffle_epi8(ls1_b, c_s2), zero, yvs, a1);
                }
                {
                    __m512i yvs[NT];
                    for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 192));
                    iq1s_step<NT, 3>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(ls0_b, c_s3), zero, yvs, a0);
                    iq1s_step<NT, 3>(b1 + 2, b1 + 34, _mm512_shuffle_epi8(ls1_b, c_s3), zero, yvs, a1);
                }
                const float dx0 = h2f(dh0), dx1 = h2f(dh1);
                for (int t = 0; t < NT; ++t) {
                    const __m256i bs = _mm256_loadu_si256((const __m256i*) y[t][i].bsums);
                    const float d0 = y[t][i].d * dx0, d1 = y[t][i].d * dx1;
                    const __m256i s0 = _mm256_add_epi32(_mm512_castsi512_si256(a0[t]), _mm512_extracti64x4_epi64(a0[t], 1));
                    accf0[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(s0), accf0[t]);
                    const float dlt0 = (float) hsum_i32_8(_mm256_madd_epi16(bs, sl0));
                    if constexpr (FA) acc10[t] = std::fma(d0, dlt0, acc10[t]);
                    else acc10[t] = acc10[t] + mul_exact(d0, dlt0);

                    const __m256i s1 = _mm256_add_epi32(_mm512_castsi512_si256(a1[t]), _mm512_extracti64x4_epi64(a1[t], 1));
                    accf1[t] = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(s1), accf1[t]);
                    const float dlt1 = (float) hsum_i32_8(_mm256_madd_epi16(bs, sl1));
                    if constexpr (FA) acc11[t] = std::fma(d1, dlt1, acc11[t]);
                    else acc11[t] = acc11[t] + mul_exact(d1, dlt1);
                }
            }
            for (int t = 0; t < NT; ++t) {
                const float hf0 = hsum_ggml(accf0[t]), hf1 = hsum_ggml(accf1[t]);
                out[t][r] = ff_fma ? std::fma(IQ1S_DELTA, acc10[t], hf0) : hf0 + mul_exact(IQ1S_DELTA, acc10[t]);
                out[t][r + 1] = ff_fma ? std::fma(IQ1S_DELTA, acc11[t], hf1) : hf1 + mul_exact(IQ1S_DELTA, acc11[t]);
            }
        }
    }
    for (; r < nr; ++r) {
        const uint8_t* row0 = w + (size_t) r * rb;
        __m256 accf0[NT];
        float acc10[NT];
        for (int t = 0; t < NT; ++t) {
            accf0[t] = _mm256_setzero_ps();
            acc10[t] = 0.0f;
        }
        for (int i = 0; i < nb; ++i) {
            const uint8_t* b0 = row0 + (size_t) i * sizeof(block_iq1_s);
            _mm_prefetch((const char*) b0 + 512, _MM_HINT_T0);
            uint16_t dh0;
            std::memcpy(&dh0, b0, 2);
            const __m128i qh0 = _mm_loadu_si128((const __m128i*) (b0 + 34));
            const __m128i ls0 = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh0, 12), c_mask7), 1), c_one16);
            const __m256i sl0 = _mm256_permutexvar_epi16(c_dup, _mm256_castsi128_si256(_mm_sign_epi16(ls0, _mm_or_si128(qh0, c_one16))));
            const __m512i ls0_b = _mm512_broadcast_i32x4(ls0);
            __m512i a0[NT];
            for (int t = 0; t < NT; ++t) a0[t] = _mm512_setzero_si512();
            {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs));
                iq1s_step<NT, 0>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(ls0_b, c_s0), zero, yvs, a0);
            }
            {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64));
                iq1s_step<NT, 1>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(ls0_b, c_s1), zero, yvs, a0);
            }
            {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 128));
                iq1s_step<NT, 2>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(ls0_b, c_s2), zero, yvs, a0);
            }
            {
                __m512i yvs[NT];
                for (int t = 0; t < NT; ++t) yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 192));
                iq1s_step<NT, 3>(b0 + 2, b0 + 34, _mm512_shuffle_epi8(ls0_b, c_s3), zero, yvs, a0);
            }
            const float dx0 = h2f(dh0);
            for (int t = 0; t < NT; ++t) {
                const __m256i bs = _mm256_loadu_si256((const __m256i*) y[t][i].bsums);
                const float d0 = y[t][i].d * dx0;
                const __m256i s0 = _mm256_add_epi32(_mm512_castsi512_si256(a0[t]), _mm512_extracti64x4_epi64(a0[t], 1));
                accf0[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(s0), accf0[t]);
                const float dlt0 = (float) hsum_i32_8(_mm256_madd_epi16(bs, sl0));
                if constexpr (FA) acc10[t] = std::fma(d0, dlt0, acc10[t]);
                else acc10[t] = acc10[t] + mul_exact(d0, dlt0);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float hf0 = hsum_ggml(accf0[t]);
            out[t][r] = ff_fma ? std::fma(IQ1S_DELTA, acc10[t], hf0) : hf0 + mul_exact(IQ1S_DELTA, acc10[t]);
        }
    }
}

template <int NT>
void iq1s_gu_n(const uint8_t* gate, const uint8_t* up, size_t rb, int nb, const block_q8_K* const* y,
               float* const* ff, int r0, int r1, float limit, int fma_mode) {
    const bool fa = (fma_mode & 1) != 0, ff_fma = (fma_mode & 2) != 0;
    float gbuf[NT][kGuTile], ubuf[NT][kGuTile];
    float* gp[NT];
    float* up_p[NT];
    for (int t = 0; t < NT; ++t) {
        gp[t] = gbuf[t];
        up_p[t] = ubuf[t];
    }
    for (int rb0 = r0; rb0 < r1; rb0 += kGuTile) {
        const int nr = std::min(kGuTile, r1 - rb0);
        const uint8_t* gptr = gate + (size_t) rb0 * rb;
        const uint8_t* uptr = up + (size_t) rb0 * rb;
        if constexpr (NT <= 3) {
            if (fa) iq1s_fused_gu_tile<NT, true>(gptr, uptr, rb, nb, y, gp, up_p, nr, ff_fma);
            else    iq1s_fused_gu_tile<NT, false>(gptr, uptr, rb, nb, y, gp, up_p, nr, ff_fma);
        } else {
            if (fa) {
                iq1s_rows_n<NT, true>(gptr, rb, nb, y, gp, nr, ff_fma);
                iq1s_rows_n<NT, true>(uptr, rb, nb, y, up_p, nr, ff_fma);
            } else {
                iq1s_rows_n<NT, false>(gptr, rb, nb, y, gp, nr, ff_fma);
                iq1s_rows_n<NT, false>(uptr, rb, nb, y, up_p, nr, ff_fma);
            }
        }
        swiglu_epilogue<NT>(gbuf, ubuf, ff, rb0, nr, limit);
    }
}

template <int NT>
void iq1s_down_n(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0, int r1,
                 int fma_mode) {
    const bool fa = (fma_mode & 1) != 0, ff_fma = (fma_mode & 2) != 0;
    float* o[NT];
    for (int t = 0; t < NT; ++t) o[t] = out[t] + r0;
    if (fa) iq1s_rows_n<NT, true>(w + (size_t) r0 * rb, rb, nb, y, o, r1 - r0, ff_fma);
    else    iq1s_rows_n<NT, false>(w + (size_t) r0 * rb, rb, nb, y, o, r1 - r0, ff_fma);
}

// ============================================================================
// IQ1_M: AVX-512 VNNI bit-exact fused gate/up and 2-row down (shared ypair)
// ============================================================================

template <int NT>
IQ1V_VNNI IQ1V_FI void iq1m_step(const uint8_t* blk, int j, __m512i scw512, __m512i idx_j, __m512i zero,
                                 const __m512i* yvs, const __m512i* ypair, __m512i* acc, __m512i* acd) {
    uint32_t q0, q1, h;
    std::memcpy(&q0, blk + 8 * j, 4);
    std::memcpy(&q1, blk + 8 * j + 4, 4);
    std::memcpy(&h, blk + 32 + 4 * j, 4);
    const uint64_t p1 = _pdep_u64(q0, 0x00ff00ff00ff00ffull) | _pdep_u64(h & 0x7777u, 0x0f000f000f000f00ull);
    const uint64_t p2 = _pdep_u64(q1, 0x00ff00ff00ff00ffull) | _pdep_u64((h >> 16) & 0x7777u, 0x0f000f000f000f00ull);
    const __m256i lo = tab4_u64(iq1s_grid, p1 & 0x7ff, (p1 >> 16) & 0x7ff, (p1 >> 32) & 0x7ff, (p1 >> 48) & 0x7ff);
    const __m256i hi = tab4_u64(iq1s_grid, p2 & 0x7ff, (p2 >> 16) & 0x7ff, (p2 >> 32) & 0x7ff, (p2 >> 48) & 0x7ff);
    const __m512i g = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    const __m512i ag = _mm512_abs_epi8(g);
    const __mmask64 gn = _mm512_movepi8_mask(g);
    const __m512i sc = _mm512_permutexvar_epi16(idx_j, scw512);
    const __mmask32 dn = (__mmask32) (_pdep_u32(_pext_u32(h, 0x88888888u), 0x11111111u) * 15u);
    const __m512i sd = _mm512_mask_sub_epi16(sc, dn, zero, sc);
    for (int t = 0; t < NT; ++t) {
        const __m512i ys = _mm512_mask_sub_epi8(yvs[t], gn, zero, yvs[t]);
        acc[t] = _mm512_dpwssd_epi32(acc[t], _mm512_maddubs_epi16(ag, ys), sc);
        acd[t] = _mm512_dpwssd_epi32(acd[t], ypair[t], sd);
    }
}

template <int NT>
IQ1V_VNNI IQ1V_NOINLINE void iq1m_fused_gu_tile(const uint8_t* gate, const uint8_t* up, size_t rb, int nb,
                                                const block_q8_K* const* y, float* const* gout, float* const* uout,
                                                int nr, bool fma_final) {
    const __m512i zero = _mm512_setzero_si512(), one = _mm512_set1_epi8(1);
    const __m256i c_shifts = _mm256_setr_epi64x(0, 3, 6, 9);
    const __m256i c_mask7 = _mm256_set1_epi16(7);
    const __m256i c_one16 = _mm256_set1_epi16(1);
    const __m512i c_idx0 = _mm512_set_epi16(
        12,12,12,12,12,12,12,12, 8,8,8,8,8,8,8,8, 4,4,4,4,4,4,4,4, 0,0,0,0,0,0,0,0);
    const __m512i c_idx[4] = {
        c_idx0, _mm512_add_epi16(c_idx0, _mm512_set1_epi16(1)),
        _mm512_add_epi16(c_idx0, _mm512_set1_epi16(2)), _mm512_add_epi16(c_idx0, _mm512_set1_epi16(3))
    };

    for (int r = 0; r < nr; ++r) {
        const uint8_t* rg = gate + (size_t) r * rb;
        const uint8_t* ru = up + (size_t) r * rb;
        __m256 accfg[NT], accdg[NT], accfu[NT], accdu[NT];
        for (int t = 0; t < NT; ++t) accfg[t] = accdg[t] = accfu[t] = accdu[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* bg = rg + (size_t) i * sizeof(block_iq1_m);
            const uint8_t* bu = ru + (size_t) i * sizeof(block_iq1_m);
            _mm_prefetch((const char*) bg + 512, _MM_HINT_T0);
            _mm_prefetch((const char*) bu + 512, _MM_HINT_T0);
            uint64_t swg, swu;
            std::memcpy(&swg, bg + 48, 8);
            std::memcpy(&swu, bu + 48, 8);
            const uint16_t dhg = (uint16_t) (((swg >> 12) & 0x000f) | ((swg >> 24) & 0x00f0) | ((swg >> 36) & 0x0f00) | ((swg >> 48) & 0xf000));
            const uint16_t dhu = (uint16_t) (((swu >> 12) & 0x000f) | ((swu >> 24) & 0x00f0) | ((swu >> 36) & 0x0f00) | ((swu >> 48) & 0xf000));
            __m256i scg = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x((long long) swg), c_shifts), c_mask7);
            scg = _mm256_add_epi16(_mm256_add_epi16(scg, scg), c_one16);
            __m256i scu = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x((long long) swu), c_shifts), c_mask7);
            scu = _mm256_add_epi16(_mm256_add_epi16(scu, scu), c_one16);
            const __m512i scg512 = _mm512_castsi256_si512(scg);
            const __m512i scu512 = _mm512_castsi256_si512(scu);

            __m512i ag[NT], adg[NT], au[NT], adu[NT];
            for (int t = 0; t < NT; ++t) ag[t] = adg[t] = au[t] = adu[t] = _mm512_setzero_si512();
            for (int j = 0; j < 4; ++j) {
                __m512i yvs[NT], ypair[NT];
                for (int t = 0; t < NT; ++t) {
                    yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                    ypair[t] = _mm512_maddubs_epi16(one, yvs[t]);
                }
                iq1m_step<NT>(bg, j, scg512, c_idx[j], zero, yvs, ypair, ag, adg);
                iq1m_step<NT>(bu, j, scu512, c_idx[j], zero, yvs, ypair, au, adu);
            }
            const float dxg = h2f(dhg), dxu = h2f(dhu);
            for (int t = 0; t < NT; ++t) {
                const __m256 dg = _mm256_set1_ps(y[t][i].d * dxg);
                const __m256i sg = _mm256_add_epi32(_mm512_castsi512_si256(ag[t]), _mm512_extracti64x4_epi64(ag[t], 1));
                const __m256i sdg = _mm256_add_epi32(_mm512_castsi512_si256(adg[t]), _mm512_extracti64x4_epi64(adg[t], 1));
                accfg[t] = _mm256_fmadd_ps(dg, _mm256_cvtepi32_ps(sg), accfg[t]);
                accdg[t] = _mm256_fmadd_ps(dg, _mm256_cvtepi32_ps(sdg), accdg[t]);

                const __m256 du = _mm256_set1_ps(y[t][i].d * dxu);
                const __m256i su = _mm256_add_epi32(_mm512_castsi512_si256(au[t]), _mm512_extracti64x4_epi64(au[t], 1));
                const __m256i sdu = _mm256_add_epi32(_mm512_castsi512_si256(adu[t]), _mm512_extracti64x4_epi64(adu[t], 1));
                accfu[t] = _mm256_fmadd_ps(du, _mm256_cvtepi32_ps(su), accfu[t]);
                accdu[t] = _mm256_fmadd_ps(du, _mm256_cvtepi32_ps(sdu), accdu[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float hfg = hsum_ggml(accfg[t]), hdg = hsum_ggml(accdg[t]);
            const float hfu = hsum_ggml(accfu[t]), hdu = hsum_ggml(accdu[t]);
            gout[t][r] = fma_final ? std::fma(IQ1M_DELTA, hdg, hfg) : hfg + mul_exact(IQ1M_DELTA, hdg);
            uout[t][r] = fma_final ? std::fma(IQ1M_DELTA, hdu, hfu) : hfu + mul_exact(IQ1M_DELTA, hdu);
        }
    }
}

template <int NT>
IQ1V_VNNI IQ1V_NOINLINE void iq1m_rows_n(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y,
                                         float* const* out, int nr, bool fma_final) {
    const __m512i zero = _mm512_setzero_si512(), one = _mm512_set1_epi8(1);
    const __m256i c_shifts = _mm256_setr_epi64x(0, 3, 6, 9);
    const __m256i c_mask7 = _mm256_set1_epi16(7);
    const __m256i c_one16 = _mm256_set1_epi16(1);
    const __m512i c_idx0 = _mm512_set_epi16(
        12,12,12,12,12,12,12,12, 8,8,8,8,8,8,8,8, 4,4,4,4,4,4,4,4, 0,0,0,0,0,0,0,0);
    const __m512i c_idx[4] = {
        c_idx0, _mm512_add_epi16(c_idx0, _mm512_set1_epi16(1)),
        _mm512_add_epi16(c_idx0, _mm512_set1_epi16(2)), _mm512_add_epi16(c_idx0, _mm512_set1_epi16(3))
    };

    int r = 0;
    if constexpr (NT <= 3) {
        for (; r + 1 < nr; r += 2) {
            const uint8_t* row0 = w + (size_t) r * rb;
            const uint8_t* row1 = row0 + rb;
            __m256 accf0[NT], accd0[NT], accf1[NT], accd1[NT];
            for (int t = 0; t < NT; ++t) accf0[t] = accd0[t] = accf1[t] = accd1[t] = _mm256_setzero_ps();
            for (int i = 0; i < nb; ++i) {
                const uint8_t* b0 = row0 + (size_t) i * sizeof(block_iq1_m);
                const uint8_t* b1 = row1 + (size_t) i * sizeof(block_iq1_m);
                _mm_prefetch((const char*) b0 + 512, _MM_HINT_T0);
                _mm_prefetch((const char*) b1 + 512, _MM_HINT_T0);
                uint64_t sw0, sw1;
                std::memcpy(&sw0, b0 + 48, 8);
                std::memcpy(&sw1, b1 + 48, 8);
                const uint16_t dh0 = (uint16_t) (((sw0 >> 12) & 0x000f) | ((sw0 >> 24) & 0x00f0) | ((sw0 >> 36) & 0x0f00) | ((sw0 >> 48) & 0xf000));
                const uint16_t dh1 = (uint16_t) (((sw1 >> 12) & 0x000f) | ((sw1 >> 24) & 0x00f0) | ((sw1 >> 36) & 0x0f00) | ((sw1 >> 48) & 0xf000));
                __m256i sc0 = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x((long long) sw0), c_shifts), c_mask7);
                sc0 = _mm256_add_epi16(_mm256_add_epi16(sc0, sc0), c_one16);
                __m256i sc1 = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x((long long) sw1), c_shifts), c_mask7);
                sc1 = _mm256_add_epi16(_mm256_add_epi16(sc1, sc1), c_one16);
                const __m512i sc0_512 = _mm512_castsi256_si512(sc0);
                const __m512i sc1_512 = _mm512_castsi256_si512(sc1);

                __m512i a0[NT], ad0[NT], a1[NT], ad1[NT];
                for (int t = 0; t < NT; ++t) a0[t] = ad0[t] = a1[t] = ad1[t] = _mm512_setzero_si512();
                for (int j = 0; j < 4; ++j) {
                    __m512i yvs[NT], ypair[NT];
                    for (int t = 0; t < NT; ++t) {
                        yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                        ypair[t] = _mm512_maddubs_epi16(one, yvs[t]);
                    }
                    iq1m_step<NT>(b0, j, sc0_512, c_idx[j], zero, yvs, ypair, a0, ad0);
                    iq1m_step<NT>(b1, j, sc1_512, c_idx[j], zero, yvs, ypair, a1, ad1);
                }
                const float dx0 = h2f(dh0), dx1 = h2f(dh1);
                for (int t = 0; t < NT; ++t) {
                    const __m256 d0 = _mm256_set1_ps(y[t][i].d * dx0);
                    const __m256i s0 = _mm256_add_epi32(_mm512_castsi512_si256(a0[t]), _mm512_extracti64x4_epi64(a0[t], 1));
                    const __m256i sd0 = _mm256_add_epi32(_mm512_castsi512_si256(ad0[t]), _mm512_extracti64x4_epi64(ad0[t], 1));
                    accf0[t] = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(s0), accf0[t]);
                    accd0[t] = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(sd0), accd0[t]);

                    const __m256 d1 = _mm256_set1_ps(y[t][i].d * dx1);
                    const __m256i s1 = _mm256_add_epi32(_mm512_castsi512_si256(a1[t]), _mm512_extracti64x4_epi64(a1[t], 1));
                    const __m256i sd1 = _mm256_add_epi32(_mm512_castsi512_si256(ad1[t]), _mm512_extracti64x4_epi64(ad1[t], 1));
                    accf1[t] = _mm256_fmadd_ps(d1, _mm256_cvtepi32_ps(s1), accf1[t]);
                    accd1[t] = _mm256_fmadd_ps(d1, _mm256_cvtepi32_ps(sd1), accd1[t]);
                }
            }
            for (int t = 0; t < NT; ++t) {
                const float hf0 = hsum_ggml(accf0[t]), hd0 = hsum_ggml(accd0[t]);
                const float hf1 = hsum_ggml(accf1[t]), hd1 = hsum_ggml(accd1[t]);
                out[t][r] = fma_final ? std::fma(IQ1M_DELTA, hd0, hf0) : hf0 + mul_exact(IQ1M_DELTA, hd0);
                out[t][r + 1] = fma_final ? std::fma(IQ1M_DELTA, hd1, hf1) : hf1 + mul_exact(IQ1M_DELTA, hd1);
            }
        }
    }
    for (; r < nr; ++r) {
        const uint8_t* row0 = w + (size_t) r * rb;
        __m256 accf0[NT], accd0[NT];
        for (int t = 0; t < NT; ++t) accf0[t] = accd0[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* b0 = row0 + (size_t) i * sizeof(block_iq1_m);
            _mm_prefetch((const char*) b0 + 512, _MM_HINT_T0);
            uint64_t sw0;
            std::memcpy(&sw0, b0 + 48, 8);
            const uint16_t dh0 = (uint16_t) (((sw0 >> 12) & 0x000f) | ((sw0 >> 24) & 0x00f0) | ((sw0 >> 36) & 0x0f00) | ((sw0 >> 48) & 0xf000));
            __m256i sc0 = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x((long long) sw0), c_shifts), c_mask7);
            sc0 = _mm256_add_epi16(_mm256_add_epi16(sc0, sc0), c_one16);
            const __m512i sc0_512 = _mm512_castsi256_si512(sc0);

            __m512i a0[NT], ad0[NT];
            for (int t = 0; t < NT; ++t) a0[t] = ad0[t] = _mm512_setzero_si512();
            for (int j = 0; j < 4; ++j) {
                __m512i yvs[NT], ypair[NT];
                for (int t = 0; t < NT; ++t) {
                    yvs[t] = _mm512_loadu_si512((const void*) (y[t][i].qs + 64 * j));
                    ypair[t] = _mm512_maddubs_epi16(one, yvs[t]);
                }
                iq1m_step<NT>(b0, j, sc0_512, c_idx[j], zero, yvs, ypair, a0, ad0);
            }
            const float dx0 = h2f(dh0);
            for (int t = 0; t < NT; ++t) {
                const __m256 d0 = _mm256_set1_ps(y[t][i].d * dx0);
                const __m256i s0 = _mm256_add_epi32(_mm512_castsi512_si256(a0[t]), _mm512_extracti64x4_epi64(a0[t], 1));
                const __m256i sd0 = _mm256_add_epi32(_mm512_castsi512_si256(ad0[t]), _mm512_extracti64x4_epi64(ad0[t], 1));
                accf0[t] = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(s0), accf0[t]);
                accd0[t] = _mm256_fmadd_ps(d0, _mm256_cvtepi32_ps(sd0), accd0[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            const float hf0 = hsum_ggml(accf0[t]), hd0 = hsum_ggml(accd0[t]);
            out[t][r] = fma_final ? std::fma(IQ1M_DELTA, hd0, hf0) : hf0 + mul_exact(IQ1M_DELTA, hd0);
        }
    }
}

template <int NT>
void iq1m_gu_n(const uint8_t* gate, const uint8_t* up, size_t rb, int nb, const block_q8_K* const* y,
               float* const* ff, int r0, int r1, float limit, bool fma_final) {
    float gbuf[NT][kGuTile], ubuf[NT][kGuTile];
    float* gp[NT];
    float* up_p[NT];
    for (int t = 0; t < NT; ++t) {
        gp[t] = gbuf[t];
        up_p[t] = ubuf[t];
    }
    for (int rb0 = r0; rb0 < r1; rb0 += kGuTile) {
        const int nr = std::min(kGuTile, r1 - rb0);
        const uint8_t* gptr = gate + (size_t) rb0 * rb;
        const uint8_t* uptr = up + (size_t) rb0 * rb;
        if constexpr (NT <= 3) {
            iq1m_fused_gu_tile<NT>(gptr, uptr, rb, nb, y, gp, up_p, nr, fma_final);
        } else {
            iq1m_rows_n<NT>(gptr, rb, nb, y, gp, nr, fma_final);
            iq1m_rows_n<NT>(uptr, rb, nb, y, up_p, nr, fma_final);
        }
        swiglu_epilogue<NT>(gbuf, ubuf, ff, rb0, nr, limit);
    }
}

template <int NT>
void iq1m_down_n(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0, int r1,
                 bool fma_final) {
    float* o[NT];
    for (int t = 0; t < NT; ++t) o[t] = out[t] + r0;
    iq1m_rows_n<NT>(w + (size_t) r0 * rb, rb, nb, y, o, r1 - r0, fma_final);
}

// ============================================================================
// IQ2_XXS: AVX-512 VBMI+BITALG+VNNI bit-exact fused gate/up and down
// ============================================================================

struct Iq2Tabs {
    alignas(64) uint8_t bit[64];
    alignas(64) uint8_t sc[4][64];
    alignas(64) uint8_t fld[64];
    alignas(64) uint64_t perm[4][8];
    constexpr Iq2Tabs() : bit(), sc(), fld(), perm() {
        for (int b = 0; b < 64; ++b) {
            bit[b] = (uint8_t) (8 * ((b / 8) % 4) + b % 8);
            fld[b] = (uint8_t) ((b % 8) < 4 ? 32 + 7 * (b % 8) : 0);
        }
        for (int p = 0; p < 4; ++p) {
            for (int b = 0; b < 64; ++b) sc[p][b] = (uint8_t) (8 * (2 * p + b / 32) + (b & 1));
            for (int k = 0; k < 4; ++k) perm[p][k] = (uint64_t) (2 * p);
            for (int k = 4; k < 8; ++k) perm[p][k] = (uint64_t) (2 * p + 1);
        }
    }
};
static constexpr Iq2Tabs kIq2Tabs{};

IQ1V_Z512 IQ1V_FI __m256i tab4_z512(const uint64_t* t, size_t a, size_t b, size_t c, size_t d) {
    const __m256i va = _mm256_castpd_si256(_mm256_broadcast_sd((const double*) (t + a)));
    const __m256i vb = _mm256_castpd_si256(_mm256_broadcast_sd((const double*) (t + b)));
    const __m256i vc = _mm256_castpd_si256(_mm256_broadcast_sd((const double*) (t + c)));
    const __m256i vd = _mm256_castpd_si256(_mm256_broadcast_sd((const double*) (t + d)));
    return _mm256_blend_epi32(_mm256_blend_epi32(va, vb, 0x0C), _mm256_blend_epi32(vc, vd, 0xC0), 0xF0);
}

template <int NT, int P>
IQ1V_Z512 IQ1V_FI void iq2xxs_pair(const uint8_t* qs, __mmask64 neg, __m512i SC, __m512i zero,
                                   const block_q8_K* const* y, int i, __m512i* acc) {
    const uint8_t* q = qs + 16 * P;
    const __m256i lo = tab4_z512(iq2xxs_grid, q[0], q[1], q[2], q[3]);
    const __m256i hi = tab4_z512(iq2xxs_grid, q[8], q[9], q[10], q[11]);
    const __m512i g = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    const __m512i cv = _mm512_maskz_permutexvar_epi8(0x5555555555555555ull, _mm512_load_si512(kIq2Tabs.sc[P]), SC);
    for (int t = 0; t < NT; ++t) {
        const __m512i yv = _mm512_loadu_si512(y[t][i].qs + 64 * P);
        const __m512i d = _mm512_maddubs_epi16(g, _mm512_mask_sub_epi8(yv, neg, zero, yv));
        acc[t] = _mm512_dpwssd_epi32(acc[t], d, cv);
    }
}

IQ1V_Z512 IQ1V_FI void iq2xxs_prep(const uint8_t* qs, __m512i fld, __m512i ks0, __m512i ks1, __m512i one,
                                   __m256i& M, __m512i& SC) {
    const __m512i R = _mm512_loadu_si512(qs);
    const __m512i S = _mm512_permutex2var_epi8(ks0, _mm512_multishift_epi64_epi8(fld, R), ks1);
    M = _mm512_cvtepi64_epi32(S);
    SC = _mm512_or_si512(_mm512_srli_epi64(R, 59), one);
}

template <int NT>
IQ1V_Z512 IQ1V_NOINLINE void iq2xxs_rows_strided(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y,
                                                 float* const* out, int nr) {
    const __m512i fld = _mm512_load_si512(kIq2Tabs.fld);
    const __m512i ks0 = _mm512_loadu_si512(ksigns_iq2xs);
    const __m512i ks1 = _mm512_loadu_si512(ksigns_iq2xs + 64);
    const __m512i one = _mm512_set1_epi64(1), zero = _mm512_setzero_si512();
    constexpr size_t BB = sizeof(block_iq2_xxs);
    for (int rr = 0; rr < nr; ++rr) {
        const uint8_t* row = w + (size_t) rr * rb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
        for (int bi = 0; bi < nb; ++bi) {
            const uint8_t* b = row + (size_t) bi * BB;
            __m256i M;
            __m512i SC;
            iq2xxs_prep(b + 2, fld, ks0, ks1, one, M, SC);
            const __m128i mlo = _mm256_castsi256_si128(M);
            const __m128i mhi = _mm256_extracti128_si256(M, 1);
            uint16_t dh;
            std::memcpy(&dh, b, 2);
            __m512i a[NT];
            for (int t = 0; t < NT; ++t) a[t] = _mm512_setzero_si512();
            iq2xxs_pair<NT, 0>(b + 2, _cvtu64_mask64((uint64_t) _mm_cvtsi128_si64(mlo)), SC, zero, y, bi, a);
            iq2xxs_pair<NT, 1>(b + 2, _cvtu64_mask64((uint64_t) _mm_extract_epi64(mlo, 1)), SC, zero, y, bi, a);
            iq2xxs_pair<NT, 2>(b + 2, _cvtu64_mask64((uint64_t) _mm_cvtsi128_si64(mhi)), SC, zero, y, bi, a);
            iq2xxs_pair<NT, 3>(b + 2, _cvtu64_mask64((uint64_t) _mm_extract_epi64(mhi, 1)), SC, zero, y, bi, a);
            const float dx = h2f(dh);
            for (int t = 0; t < NT; ++t) {
                const __m256i s = _mm256_add_epi32(_mm512_castsi512_si256(a[t]), _mm512_extracti64x4_epi64(a[t], 1));
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][bi].d), _mm256_cvtepi32_ps(s), accf[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            __m128 hr = _mm256_extractf128_ps(accf[t], 1);
            hr = _mm_add_ps(hr, _mm256_castps256_ps128(accf[t]));
            hr = _mm_add_ps(hr, _mm_movehl_ps(hr, hr));
            hr = _mm_add_ss(hr, _mm_movehdup_ps(hr));
            out[t][rr] = 0.125f * _mm_cvtss_f32(hr);
        }
    }
}

template <int NT>
IQ1V_Z512 IQ1V_NOINLINE void iq2xxs_rows_n(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y,
                                           float* const* out, int nr) {
    const long long nbt = (long long) nr * nb;
    if (nbt <= 0) return;
    constexpr size_t BB = sizeof(block_iq2_xxs);
    if (rb != (size_t) nb * BB) {
        iq2xxs_rows_strided<NT>(w, rb, nb, y, out, nr);
        return;
    }
    const __m512i fld = _mm512_load_si512(kIq2Tabs.fld);
    const __m512i ks0 = _mm512_loadu_si512(ksigns_iq2xs);
    const __m512i ks1 = _mm512_loadu_si512(ksigns_iq2xs + 64);
    const __m512i one = _mm512_set1_epi64(1), zero = _mm512_setzero_si512();
    const uint8_t* blk = w;
    __m256 accf[NT];
    for (int t = 0; t < NT; ++t) accf[t] = _mm256_setzero_ps();
    int i = 0, r = 0;
    if constexpr (NT <= 4) {
        // Software-pipeline sign/scale prep 1 block ahead using vpmovqd direct 64-bit masks
        // (eliminates 4x vpermq + 4x vpshufbitqmb Port-5 ops per block with 0 ZMM stack spills).
        __m256i nM;
        __m512i nSC;
        iq2xxs_prep(blk + 2, fld, ks0, ks1, one, nM, nSC);
        for (long long b = 0; b < nbt; ++b, blk += BB) {
            _mm_prefetch((const char*) blk + 512, _MM_HINT_T0);
            const __m128i mlo = _mm256_castsi256_si128(nM);
            const __m128i mhi = _mm256_extracti128_si256(nM, 1);
            const __mmask64 neg0 = _cvtu64_mask64((uint64_t) _mm_cvtsi128_si64(mlo));
            const __mmask64 neg1 = _cvtu64_mask64((uint64_t) _mm_extract_epi64(mlo, 1));
            const __mmask64 neg2 = _cvtu64_mask64((uint64_t) _mm_cvtsi128_si64(mhi));
            const __mmask64 neg3 = _cvtu64_mask64((uint64_t) _mm_extract_epi64(mhi, 1));
            const __m512i SC = nSC;
            const uint8_t* qs = blk + 2;
            iq2xxs_prep(b + 1 < nbt ? qs + BB : qs, fld, ks0, ks1, one, nM, nSC);
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            __m512i a[NT];
            for (int t = 0; t < NT; ++t) a[t] = _mm512_setzero_si512();
            iq2xxs_pair<NT, 0>(qs, neg0, SC, zero, y, i, a);
            iq2xxs_pair<NT, 1>(qs, neg1, SC, zero, y, i, a);
            iq2xxs_pair<NT, 2>(qs, neg2, SC, zero, y, i, a);
            iq2xxs_pair<NT, 3>(qs, neg3, SC, zero, y, i, a);
            const float dx = h2f(dh);
            for (int t = 0; t < NT; ++t) {
                const __m256i s = _mm256_add_epi32(_mm512_castsi512_si256(a[t]), _mm512_extracti64x4_epi64(a[t], 1));
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(s), accf[t]);
            }
            if (++i == nb) {
                for (int t = 0; t < NT; ++t) {
                    __m128 hr = _mm256_extractf128_ps(accf[t], 1);
                    hr = _mm_add_ps(hr, _mm256_castps256_ps128(accf[t]));
                    hr = _mm_add_ps(hr, _mm_movehl_ps(hr, hr));
                    hr = _mm_add_ss(hr, _mm_movehdup_ps(hr));
                    out[t][r] = 0.125f * _mm_cvtss_f32(hr);
                    accf[t] = _mm256_setzero_ps();
                }
                i = 0;
                ++r;
            }
        }
    } else {
        // NT = 5, 6: keep M/SC non-pipelined to save ZMM registers and avoid spills.
        for (long long b = 0; b < nbt; ++b, blk += BB) {
            _mm_prefetch((const char*) blk + 512, _MM_HINT_T0);
            const uint8_t* qs = blk + 2;
            __m256i M;
            __m512i SC;
            iq2xxs_prep(qs, fld, ks0, ks1, one, M, SC);
            const __m128i mlo = _mm256_castsi256_si128(M);
            const __m128i mhi = _mm256_extracti128_si256(M, 1);
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            __m512i a[NT];
            for (int t = 0; t < NT; ++t) a[t] = _mm512_setzero_si512();
            iq2xxs_pair<NT, 0>(qs, _cvtu64_mask64((uint64_t) _mm_cvtsi128_si64(mlo)), SC, zero, y, i, a);
            iq2xxs_pair<NT, 1>(qs, _cvtu64_mask64((uint64_t) _mm_extract_epi64(mlo, 1)), SC, zero, y, i, a);
            iq2xxs_pair<NT, 2>(qs, _cvtu64_mask64((uint64_t) _mm_cvtsi128_si64(mhi)), SC, zero, y, i, a);
            iq2xxs_pair<NT, 3>(qs, _cvtu64_mask64((uint64_t) _mm_extract_epi64(mhi, 1)), SC, zero, y, i, a);
            const float dx = h2f(dh);
            for (int t = 0; t < NT; ++t) {
                const __m256i s = _mm256_add_epi32(_mm512_castsi512_si256(a[t]), _mm512_extracti64x4_epi64(a[t], 1));
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(s), accf[t]);
            }
            if (++i == nb) {
                for (int t = 0; t < NT; ++t) {
                    __m128 hr = _mm256_extractf128_ps(accf[t], 1);
                    hr = _mm_add_ps(hr, _mm256_castps256_ps128(accf[t]));
                    hr = _mm_add_ps(hr, _mm_movehl_ps(hr, hr));
                    hr = _mm_add_ss(hr, _mm_movehdup_ps(hr));
                    out[t][r] = 0.125f * _mm_cvtss_f32(hr);
                    accf[t] = _mm256_setzero_ps();
                }
                i = 0;
                ++r;
            }
        }
    }
}

template <int NT>
void iq2xxs_gu_n(const uint8_t* gate, const uint8_t* up, size_t rb, int nb, const block_q8_K* const* y,
                 float* const* ff, int r0, int r1, float limit) {
    float gbuf[NT][kGuTile], ubuf[NT][kGuTile];
    float* gp[NT];
    float* up_p[NT];
    for (int t = 0; t < NT; ++t) {
        gp[t] = gbuf[t];
        up_p[t] = ubuf[t];
    }
    for (int rb0 = r0; rb0 < r1; rb0 += kGuTile) {
        const int nr = std::min(kGuTile, r1 - rb0);
        const uint8_t* gptr = gate + (size_t) rb0 * rb;
        const uint8_t* uptr = up + (size_t) rb0 * rb;
        iq2xxs_rows_n<NT>(gptr, rb, nb, y, gp, nr);
        iq2xxs_rows_n<NT>(uptr, rb, nb, y, up_p, nr);
        swiglu_epilogue<NT>(gbuf, ubuf, ff, rb0, nr, limit);
    }
}

template <int NT>
void iq2xxs_down_n(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0,
                   int r1) {
    float* o[NT];
    for (int t = 0; t < NT; ++t) o[t] = out[t] + r0;
    iq2xxs_rows_n<NT>(w + (size_t) r0 * rb, rb, nb, y, o, r1 - r0);
}

}  // namespace

bool vnni_ok() { return true; }
bool z512_ok() { return true; }

void iq1s_gate_up(const uint8_t* gate, const uint8_t* up, size_t rb, int n, const void* const* act, int nt,
                  float* const* ff, int r0, int r1, float limit, int fma_mode) {
    const auto* const* y = reinterpret_cast<const block_q8_K* const*>(act);
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt;) {
        const int c = next_nt_chunk(nt - t0);
        switch (c) {
            case 6: iq1s_gu_n<6>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_mode); break;
            case 5: iq1s_gu_n<5>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_mode); break;
            case 4: iq1s_gu_n<4>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_mode); break;
            case 3: iq1s_gu_n<3>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_mode); break;
            case 2: iq1s_gu_n<2>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_mode); break;
            default: iq1s_gu_n<1>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_mode); break;
        }
        t0 += c;
    }
}

void iq1s_down(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1,
               int fma_mode) {
    const auto* const* y = reinterpret_cast<const block_q8_K* const*>(act);
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt;) {
        const int c = next_nt_chunk(nt - t0);
        switch (c) {
            case 6: iq1s_down_n<6>(w, rb, nb, y + t0, out + t0, r0, r1, fma_mode); break;
            case 5: iq1s_down_n<5>(w, rb, nb, y + t0, out + t0, r0, r1, fma_mode); break;
            case 4: iq1s_down_n<4>(w, rb, nb, y + t0, out + t0, r0, r1, fma_mode); break;
            case 3: iq1s_down_n<3>(w, rb, nb, y + t0, out + t0, r0, r1, fma_mode); break;
            case 2: iq1s_down_n<2>(w, rb, nb, y + t0, out + t0, r0, r1, fma_mode); break;
            default: iq1s_down_n<1>(w, rb, nb, y + t0, out + t0, r0, r1, fma_mode); break;
        }
        t0 += c;
    }
}

void iq1m_gate_up(const uint8_t* gate, const uint8_t* up, size_t rb, int n, const void* const* act, int nt,
                  float* const* ff, int r0, int r1, float limit, bool fma_final) {
    const auto* const* y = reinterpret_cast<const block_q8_K* const*>(act);
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt;) {
        const int c = next_nt_chunk(nt - t0);
        switch (c) {
            case 6: iq1m_gu_n<6>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_final); break;
            case 5: iq1m_gu_n<5>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_final); break;
            case 4: iq1m_gu_n<4>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_final); break;
            case 3: iq1m_gu_n<3>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_final); break;
            case 2: iq1m_gu_n<2>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_final); break;
            default: iq1m_gu_n<1>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit, fma_final); break;
        }
        t0 += c;
    }
}

void iq1m_down(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1,
               bool fma_final) {
    const auto* const* y = reinterpret_cast<const block_q8_K* const*>(act);
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt;) {
        const int c = next_nt_chunk(nt - t0);
        switch (c) {
            case 6: iq1m_down_n<6>(w, rb, nb, y + t0, out + t0, r0, r1, fma_final); break;
            case 5: iq1m_down_n<5>(w, rb, nb, y + t0, out + t0, r0, r1, fma_final); break;
            case 4: iq1m_down_n<4>(w, rb, nb, y + t0, out + t0, r0, r1, fma_final); break;
            case 3: iq1m_down_n<3>(w, rb, nb, y + t0, out + t0, r0, r1, fma_final); break;
            case 2: iq1m_down_n<2>(w, rb, nb, y + t0, out + t0, r0, r1, fma_final); break;
            default: iq1m_down_n<1>(w, rb, nb, y + t0, out + t0, r0, r1, fma_final); break;
        }
        t0 += c;
    }
}

void iq2xxs_gate_up(const uint8_t* gate, const uint8_t* up, size_t rb, int n, const void* const* act, int nt,
                    float* const* ff, int r0, int r1, float limit) {
    const auto* const* y = reinterpret_cast<const block_q8_K* const*>(act);
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt;) {
        const int c = next_nt_chunk(nt - t0);
        switch (c) {
            case 6: iq2xxs_gu_n<6>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit); break;
            case 5: iq2xxs_gu_n<5>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit); break;
            case 4: iq2xxs_gu_n<4>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit); break;
            case 3: iq2xxs_gu_n<3>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit); break;
            case 2: iq2xxs_gu_n<2>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit); break;
            default: iq2xxs_gu_n<1>(gate, up, rb, nb, y + t0, ff + t0, r0, r1, limit); break;
        }
        t0 += c;
    }
}

void iq2xxs_down(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0,
                 int r1) {
    const auto* const* y = reinterpret_cast<const block_q8_K* const*>(act);
    const int nb = n / QK_K;
    for (int t0 = 0; t0 < nt;) {
        const int c = next_nt_chunk(nt - t0);
        switch (c) {
            case 6: iq2xxs_down_n<6>(w, rb, nb, y + t0, out + t0, r0, r1); break;
            case 5: iq2xxs_down_n<5>(w, rb, nb, y + t0, out + t0, r0, r1); break;
            case 4: iq2xxs_down_n<4>(w, rb, nb, y + t0, out + t0, r0, r1); break;
            case 3: iq2xxs_down_n<3>(w, rb, nb, y + t0, out + t0, r0, r1); break;
            case 2: iq2xxs_down_n<2>(w, rb, nb, y + t0, out + t0, r0, r1); break;
            default: iq2xxs_down_n<1>(w, rb, nb, y + t0, out + t0, r0, r1); break;
        }
        t0 += c;
    }
}

}  // namespace maya::kernels::cpu::iq1v

#else
namespace maya::kernels::cpu::iq1v {
bool vnni_ok() { return false; }
bool z512_ok() { return false; }
void iq1s_gate_up(const uint8_t*, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int, float, int) {}
void iq1s_down(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int, int) {}
void iq1m_gate_up(const uint8_t*, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int, float, bool) {}
void iq1m_down(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int, bool) {}
void iq2xxs_gate_up(const uint8_t*, const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int, float) {}
void iq2xxs_down(const uint8_t*, size_t, int, const void* const*, int, float* const*, int, int) {}
}  // namespace maya::kernels::cpu::iq1v
#endif
