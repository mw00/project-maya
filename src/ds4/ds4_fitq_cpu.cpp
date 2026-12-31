// src/ds4/ds4_fitq_cpu.cpp - High-speed CPU FITQ 1.0 engine for maya-ds4.
//
// Runtime-dispatched AVX-512 VNNI / AVX-512 BW / AVX2 / scalar 16-row strip kernels for all 7 FITQ trellis codes
// (t2..t6) + plain8, plus zero-copy mmap expert execution for CPU-offloaded DeepSeek-V4.1-Flash routed experts.
#include "ds4_fitq_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__SYCL_DEVICE_ONLY__)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#define DS4_FITQ_X86 1
#else
#define DS4_FITQ_X86 0
#endif

namespace maya::ds4::fitq {

namespace {

// ---------------------------------------------------------------------------
// Runtime CPUID detection (safe on x86_64 GCC/Clang/MSVC)
struct CpuCaps {
    bool avx2       = false;
    bool avx512     = false;  // F + BW + VL + DQ
    bool avx512vnni = false;
};

CpuCaps detect_caps() {
    CpuCaps c{};
#if DS4_FITQ_X86 && defined(_MSC_VER)
    int r[4] = {};
    __cpuidex(r, 7, 0);
    c.avx2       = (r[1] & (1 << 5)) != 0;
    c.avx512     = ((r[1] & (1 << 16)) && (r[1] & (1 << 30)) && (r[1] & (1 << 31)) && (r[1] & (1 << 17)));
    c.avx512vnni = c.avx512 && ((r[2] & (1 << 11)) != 0);
#elif DS4_FITQ_X86 && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    c.avx2       = __builtin_cpu_supports("avx2") != 0;
    c.avx512     = (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                    __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512dq") &&
                    __builtin_cpu_supports("f16c"));
    c.avx512vnni = c.avx512 && (__builtin_cpu_supports("avx512vnni") != 0);
#endif
    return c;
}

const CpuCaps& caps() {
    static const CpuCaps c = detect_caps();
    return c;
}

// ---------------------------------------------------------------------------
// An unknown code id reaching a strip kernel: packs are checked when they are loaded (FitqPackIndex::load), so this is
// a caller's bug; stop rather than decode the streams as some other code.
[[noreturn]] void bad_code(int8_t code, const char* where) {
    std::fprintf(stderr, "maya-ds4: FITQ %s: unknown code id %d\n", where, (int) code);
    std::abort();
}

// Portable scalar reference 16-row strip dot product
void strip_scalar(int8_t code, const uint8_t* strip_data, int64_t K, const int8_t* a_q,
                  const int32_t* xsum, int64_t nt, int32_t* acc_out) {
    (void) xsum;
    std::memset(acc_out, 0, (size_t) nt * 16u * sizeof(int32_t));
    if (code == kPlain8) {
        for (int64_t t = 0; t < nt; ++t) {
            const int8_t* x = a_q + t * K;
            int32_t* o = acc_out + t * 16;
            for (int r = 0; r < 16; ++r) {
                const uint8_t* row = strip_data + (size_t) r * (size_t) K;
                int32_t s = 0;
                for (int64_t c = 0; c < K; ++c) s += (int32_t) row[c] * (int32_t) x[c];
                o[r] = s;
            }
        }
        return;
    }
    const size_t tb = tile_bytes(code);
    const int64_t tiles_k = K / 16;
    uint8_t q[256];
    for (int64_t tc = 0; tc < tiles_k; ++tc) {
        decode_tile_u8(code, reinterpret_cast<const uint32_t*>(strip_data + (size_t) tc * tb), q);
        for (int64_t t = 0; t < nt; ++t) {
            const int8_t* x = a_q + t * K + tc * 16;
            int32_t* o = acc_out + t * 16;
            for (int r = 0; r < 16; ++r) {
                const uint8_t* qr = q + r * 16;
                int32_t s = o[r];
                for (int c = 0; c < 16; ++c) s += (int32_t) qr[c] * (int32_t) x[c];
                o[r] = s;
            }
        }
    }
}

#if DS4_FITQ_X86 && (defined(__GNUC__) || defined(__clang__))

#define FITQ_AVX512_ATTR __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512dq")))
#define FITQ_VNNI_ATTR   __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")))
#define FITQ_AVX2_ATTR   __attribute__((target("avx2,fma")))

// ---------------------------------------------------------------------------
// AVX-512 vectorized FWHT, rot+quantize, 128-row finalize, and clamped SwiGLU
FITQ_AVX512_ATTR static inline __m512 fwht16_reg_avx512(__m512 v, int32_t blk) {
    const __m512 s1 = _mm512_castsi512_ps(_mm512_setr_epi32(
        0, (int) 0x80000000u, 0, (int) 0x80000000u, 0, (int) 0x80000000u, 0, (int) 0x80000000u,
        0, (int) 0x80000000u, 0, (int) 0x80000000u, 0, (int) 0x80000000u, 0, (int) 0x80000000u));
    const __m512 s2 = _mm512_castsi512_ps(_mm512_setr_epi32(
        0, 0, (int) 0x80000000u, (int) 0x80000000u, 0, 0, (int) 0x80000000u, (int) 0x80000000u,
        0, 0, (int) 0x80000000u, (int) 0x80000000u, 0, 0, (int) 0x80000000u, (int) 0x80000000u));
    const __m512 s4 = _mm512_castsi512_ps(_mm512_setr_epi32(
        0, 0, 0, 0, (int) 0x80000000u, (int) 0x80000000u, (int) 0x80000000u, (int) 0x80000000u,
        0, 0, 0, 0, (int) 0x80000000u, (int) 0x80000000u, (int) 0x80000000u, (int) 0x80000000u));
    const __m512 s8 = _mm512_castsi512_ps(_mm512_setr_epi32(
        0, 0, 0, 0, 0, 0, 0, 0,
        (int) 0x80000000u, (int) 0x80000000u, (int) 0x80000000u, (int) 0x80000000u,
        (int) 0x80000000u, (int) 0x80000000u, (int) 0x80000000u, (int) 0x80000000u));
    if (blk >= 2)  v = _mm512_add_ps(_mm512_permute_ps(v, 0xB1), _mm512_xor_ps(v, s1));
    if (blk >= 4)  v = _mm512_add_ps(_mm512_permute_ps(v, 0x4E), _mm512_xor_ps(v, s2));
    if (blk >= 8)  v = _mm512_add_ps(_mm512_shuffle_f32x4(v, v, 0xB1), _mm512_xor_ps(v, s4));
    if (blk >= 16) v = _mm512_add_ps(_mm512_shuffle_f32x4(v, v, 0x4E), _mm512_xor_ps(v, s8));
    return v;
}

FITQ_AVX512_ATTR static inline __m512 apply_signs16_avx512(__m512 v, const uint32_t* signs, int32_t bit_off) {
    const int32_t wi = bit_off >> 5;
    const int32_t bo = bit_off & 31;
    uint32_t bits = signs[wi] >> bo;
    if (bo > 16) bits |= signs[wi + 1] << (32 - bo);
    const __mmask16 m = (uint16_t) (bits & 0xFFFFu);
    return _mm512_mask_xor_ps(v, m, v, _mm512_castsi512_ps(_mm512_set1_epi32((int) 0x80000000u)));
}

FITQ_AVX512_ATTR static void rot_quant_row_avx512(const float* x, int32_t K, int32_t rot_in,
                                                  const uint32_t* in_signs, int32_t in_bit_off,
                                                  float* scratch, int8_t* a_q, float& scale, int32_t& xsum) {
    const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
    __m512 vmax = _mm512_setzero_ps();
    if (rot_in <= 1) {
        for (int32_t i = 0; i < K; i += 16) {
            const __m512 v = _mm512_loadu_ps(x + i);
            _mm512_storeu_ps(scratch + i, v);
            vmax = _mm512_max_ps(vmax, _mm512_and_ps(v, abs_mask));
        }
    } else {
        const float inv_sq = inv_sqrt_pow2(rot_in);
        const __m512 vinv = _mm512_set1_ps(inv_sq);
        const bool do_pass2 = (rot_in >= 32);
        for (int32_t i = 0; i < K; i += 16) {
            __m512 v = _mm512_loadu_ps(x + i);
            if (in_signs != nullptr) v = apply_signs16_avx512(v, in_signs, in_bit_off + i);
            v = fwht16_reg_avx512(v, rot_in);
            if (!do_pass2) {
                v = _mm512_mul_ps(v, vinv);
                vmax = _mm512_max_ps(vmax, _mm512_and_ps(v, abs_mask));
            }
            _mm512_storeu_ps(scratch + i, v);
        }
        if (do_pass2) {
            const int32_t last_h = rot_in >> 1;
            for (int32_t b = 0; b < K; b += rot_in) {
                float* xb = scratch + b;
                for (int32_t h = 16; h < last_h; h <<= 1) {
                    for (int32_t g = 0; g < rot_in; g += (h << 1)) {
                        for (int32_t j = 0; j < h; j += 16) {
                            const __m512 a = _mm512_loadu_ps(xb + g + j);
                            const __m512 c = _mm512_loadu_ps(xb + g + j + h);
                            _mm512_storeu_ps(xb + g + j,     _mm512_add_ps(a, c));
                            _mm512_storeu_ps(xb + g + j + h, _mm512_sub_ps(a, c));
                        }
                    }
                }
                // Final stage h == last_h: fuse inv_sq scaling + amax tracking!
                for (int32_t j = 0; j < last_h; j += 16) {
                    const __m512 a = _mm512_loadu_ps(xb + j);
                    const __m512 c = _mm512_loadu_ps(xb + j + last_h);
                    const __m512 p = _mm512_mul_ps(_mm512_add_ps(a, c), vinv);
                    const __m512 q = _mm512_mul_ps(_mm512_sub_ps(a, c), vinv);
                    _mm512_storeu_ps(xb + j,          p);
                    _mm512_storeu_ps(xb + j + last_h, q);
                    vmax = _mm512_max_ps(vmax, _mm512_max_ps(_mm512_and_ps(p, abs_mask), _mm512_and_ps(q, abs_mask)));
                }
            }
        }
    }
    const float amax = _mm512_reduce_max_ps(vmax);
    scale = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    const __m512 vinv_s = _mm512_set1_ps(amax > 0.0f ? (127.0f / amax) : 0.0f);
    const __m512i vmin = _mm512_set1_epi32(-127);
    const __m512i vmax_i = _mm512_set1_epi32(127);
    __m512i vsum = _mm512_setzero_si512();
    for (int32_t i = 0; i < K; i += 16) {
        const __m512 v = _mm512_mul_ps(_mm512_loadu_ps(scratch + i), vinv_s);
        __m512i qi = _mm512_cvtps_epi32(v);
        qi = _mm512_max_epi32(vmin, _mm512_min_epi32(vmax_i, qi));
        vsum = _mm512_add_epi32(vsum, qi);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(a_q + i), _mm512_cvtepi32_epi8(qi));
    }
    xsum = _mm512_reduce_add_epi32(vsum);
}

FITQ_AVX512_ATTR static void finalize_blk128_avx512(const FitqMatDesc& m, int32_t r0, const int32_t* acc,
                                                    float xs, int32_t xm, float* out128) {
    const bool is_plain = (m.code == kPlain8);
    const float c8   = (is_plain ? 128.0f : ((float) m.centre256 * (1.0f / 256.0f))) - 128.0f;
    const float unit = is_plain ? 1.0f : m.unit;
    const __m512 vus   = _mm512_set1_ps(unit * xs);
    const __m512 vbias = _mm512_set1_ps(c8 * (float) xm);
    const __m512i voff = _mm512_set1_epi32(128 * xm);

    __m512 z[8];
    for (int k = 0; k < 8; ++k) {
        const __m512i da = _mm512_sub_epi32(_mm512_loadu_si512(acc + k * 16), voff);
        const __m512 sr  = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(m.s_row + r0 + k * 16)));
        z[k] = _mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(da), vbias), _mm512_mul_ps(vus, sr));
    }
    if (m.rot_out > 1) {
        const int32_t blk = m.rot_out;
        for (int k = 0; k < 8; ++k) z[k] = fwht16_reg_avx512(z[k], blk);
        if (blk >= 32) {
            for (int k = 0; k < 8; k += 2) {
                const __m512 a = z[k], b = z[k + 1];
                z[k] = _mm512_add_ps(a, b); z[k + 1] = _mm512_sub_ps(a, b);
            }
        }
        if (blk >= 64) {
            for (int g = 0; g < 8; g += 4) {
                for (int j = 0; j < 2; ++j) {
                    const __m512 a = z[g + j], b = z[g + j + 2];
                    z[g + j] = _mm512_add_ps(a, b); z[g + j + 2] = _mm512_sub_ps(a, b);
                }
            }
        }
        if (blk >= 128) {
            for (int j = 0; j < 4; ++j) {
                const __m512 a = z[j], b = z[j + 4];
                z[j] = _mm512_add_ps(a, b); z[j + 4] = _mm512_sub_ps(a, b);
            }
        }
        const __m512 vinv = _mm512_set1_ps(inv_sqrt_pow2(blk));
        for (int k = 0; k < 8; ++k) {
            z[k] = _mm512_mul_ps(z[k], vinv);
            if (m.out_signs != nullptr) z[k] = apply_signs16_avx512(z[k], m.out_signs, m.out_bit_off + r0 + k * 16);
        }
    }
    for (int k = 0; k < 8; ++k) _mm512_storeu_ps(out128 + k * 16, z[k]);
}

FITQ_AVX512_ATTR static void swiglu_clamp_avx512(const float* g, const float* u, float* act, int32_t n, float lim) {
    const __m512 vlim  = _mm512_set1_ps(lim);
    const __m512 vnlim = _mm512_set1_ps(-lim);
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 vone  = _mm512_set1_ps(1.0f);
    const __m512 vhi   = _mm512_set1_ps(88.0f);
    const __m512 vlo   = _mm512_set1_ps(-88.0f);
    const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2hi = _mm512_set1_ps(0.693359375f);
    const __m512 ln2lo = _mm512_set1_ps(-2.12194440e-4f);
    const __m512 c5    = _mm512_set1_ps(1.9875691500e-4f);
    const __m512 c4    = _mm512_set1_ps(1.3981999507e-3f);
    const __m512 c3    = _mm512_set1_ps(8.3334519073e-3f);
    const __m512 c2    = _mm512_set1_ps(4.1665795894e-2f);
    const __m512 c1    = _mm512_set1_ps(1.6666665459e-1f);
    const __m512 c0    = _mm512_set1_ps(5.0000001201e-1f);
    int32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512 gv = _mm512_loadu_ps(g + i);
        __m512 uv = _mm512_loadu_ps(u + i);
        if (lim > 0.0f) {
            gv = _mm512_min_ps(gv, vlim);
            uv = _mm512_max_ps(vnlim, _mm512_min_ps(vlim, uv));
        }
        const __m512 neg_g = _mm512_max_ps(vlo, _mm512_min_ps(vhi, _mm512_sub_ps(vzero, gv)));
        const __m512 kf    = _mm512_roundscale_ps(_mm512_mul_ps(neg_g, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m512 r     = _mm512_fnmadd_ps(kf, ln2lo, _mm512_fnmadd_ps(kf, ln2hi, neg_g));
        __m512 p = _mm512_fmadd_ps(c5, r, c4);
        p = _mm512_fmadd_ps(p, r, c3);
        p = _mm512_fmadd_ps(p, r, c2);
        p = _mm512_fmadd_ps(p, r, c1);
        p = _mm512_fmadd_ps(p, r, c0);
        p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, vone));
        const __m512 ex = _mm512_scalef_ps(p, kf);
        const __m512 res = _mm512_mul_ps(_mm512_div_ps(gv, _mm512_add_ps(vone, ex)), uv);
        _mm512_storeu_ps(act + i, res);
    }
    for (; i < n; ++i) {
        float gv = g[i], uv = u[i];
        if (lim > 0.0f) {
            if (gv > lim) gv = lim;
            if (uv > lim) uv = lim;
            else if (uv < -lim) uv = -lim;
        }
        act[i] = (gv / (1.0f + std::exp(-gv))) * uv;
    }
}

FITQ_AVX512_ATTR static inline __m512i ld512(const void* p) { return _mm512_loadu_si512(p); }
FITQ_AVX512_ATTR static inline __m256i ld256(const void* p) { return _mm256_loadu_si256(static_cast<const __m256i*>(p)); }
FITQ_AVX512_ATTR static inline __m128i ld128(const void* p) { return _mm_loadu_si128(static_cast<const __m128i*>(p)); }

FITQ_AVX512_ATTR static inline void load_plain_512(const uint8_t* strip_data, int64_t K, int64_t tc, __m512i q4[4]) {
    for (int g = 0; g < 4; ++g) {
        const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(strip_data + (size_t) (4 * g + 0) * (size_t) K + (size_t) tc * 16));
        const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(strip_data + (size_t) (4 * g + 1) * (size_t) K + (size_t) tc * 16));
        const __m128i r2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(strip_data + (size_t) (4 * g + 2) * (size_t) K + (size_t) tc * 16));
        const __m128i r3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(strip_data + (size_t) (4 * g + 3) * (size_t) K + (size_t) tc * 16));
        const __m256i lo = _mm256_inserti128_si256(_mm256_castsi128_si256(r0), r1, 1);
        const __m256i hi = _mm256_inserti128_si256(_mm256_castsi128_si256(r2), r3, 1);
        q4[g]            = _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
    }
}

FITQ_AVX2_ATTR static inline __m256i acc_pair_avx2(__m256i acc, __m256i u, __m256i a, bool smallq, __m256i v80, __m256i ones16) {
    if (smallq) {
        return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(u, a), ones16));
    }
    const __m256i vs  = _mm256_xor_si256(u, v80);
    const __m256i vu  = _mm256_abs_epi8(vs);
    const __m256i vas = _mm256_sign_epi8(a, vs);
    return _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(vu, vas), ones16));
}

// ---------------------------------------------------------------------------
// AVX-512 pure-SIMD 16x16 tile decoder (all 7 FITQ codes)
FITQ_AVX512_ATTR static inline __m512i syav_finish_512(__m512i vx, __m512i vK, __m512i vM) {
    const __m512i prod = _mm512_mullo_epi32(vx, vK);
    const __m512i mask = _mm512_and_si512(prod, vM);
    return _mm512_add_epi32(prod, _mm512_add_epi32(mask, _mm512_slli_epi32(mask, 4)));
}

FITQ_AVX512_ATTR static inline __m512i k8_window_512(__m512i W, int grp) {
    static const int32_t kIdx[4][16] = {
        {15, 0, 0, 0, 0, 1, 0, 0, 1, 2, 0, 0, 2, 3, 0, 0},
        {3, 4, 0, 0, 4, 5, 0, 0, 5, 6, 0, 0, 6, 7, 0, 0},
        {7, 8, 0, 0, 8, 9, 0, 0, 9, 10, 0, 0, 10, 11, 0, 0},
        {11, 12, 0, 0, 12, 13, 0, 0, 13, 14, 0, 0, 14, 15, 0, 0},
    };
    const __m512i perm = _mm512_loadu_si512(kIdx[grp]);
    const __m512i shuf = _mm512_broadcast_i32x4(_mm_setr_epi8(7, 0, 1, 2, 6, 7, 0, 1, 5, 6, 7, 0, 4, 5, 6, 7));
    return _mm512_shuffle_epi8(_mm512_permutexvar_epi32(perm, W), shuf);
}

FITQ_AVX512_ATTR static inline __m512i fine2_512(const uint8_t* wf, int grp) {
    const __m512i quad = _mm512_broadcast_i32x4(ld128(wf + 16 * grp));
    const __m512i pick = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
    const __m512i sh   = _mm512_broadcast_i32x4(_mm_setr_epi32(0, 2, 4, 6));
    return _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi32(pick, quad), sh), _mm512_set1_epi32(0x03030303));
}

FITQ_AVX512_ATTR static inline __m512i fine3_512(const uint8_t* wf, int grp) {
    static const int32_t kAIdx[16] = {0, 0, 1, 1, 2, 2, 0, 1, 3, 3, 4, 4, 5, 5, 3, 4};
    static const int32_t kASh[16]  = {0, 3, 0, 3, 0, 3, 6, 7, 0, 3, 0, 3, 0, 3, 6, 7};
    static const int32_t kAMsk[16] = {0x07070707, 0x07070707, 0x07070707, 0x07070707,
                                      0x07070707, 0x07070707, 0x03030303, 0x01010101,
                                      0x07070707, 0x07070707, 0x07070707, 0x07070707,
                                      0x07070707, 0x07070707, 0x03030303, 0x01010101};
    static const int32_t kBIdx[16] = {0, 0, 0, 0, 0, 0, 1, 2, 0, 0, 0, 0, 0, 0, 4, 5};
    static const int32_t kBSh[16]  = {0, 0, 0, 0, 0, 0, 4, 5, 0, 0, 0, 0, 0, 0, 4, 5};
    static const int32_t kBMsk[16] = {0, 0, 0, 0, 0, 0, 0x04040404, 0x06060606,
                                      0, 0, 0, 0, 0, 0, 0x04040404, 0x06060606};
    __m512i src = _mm512_broadcast_i64x4(ld256(wf + (grp < 3 ? 24 * grp : 64)));
    if (grp == 3) {
        const __m512i tail = _mm512_setr_epi32(2, 3, 4, 5, 6, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        src = _mm512_permutexvar_epi32(tail, src);
    }
    const __m512i pA = _mm512_and_si512(
        _mm512_srlv_epi32(_mm512_permutexvar_epi32(_mm512_loadu_si512(kAIdx), src), _mm512_loadu_si512(kASh)),
        _mm512_loadu_si512(kAMsk));
    const __m512i pB = _mm512_and_si512(
        _mm512_srlv_epi32(_mm512_permutexvar_epi32(_mm512_loadu_si512(kBIdx), src), _mm512_loadu_si512(kBSh)),
        _mm512_loadu_si512(kBMsk));
    return _mm512_or_si512(pA, pB);
}

template <int8_t Code>
FITQ_AVX512_ATTR static inline void decode_tile_avx512(const uint8_t* tile_ptr, __m512i q4[4]) {
    if constexpr (Code == 0) {
        const __m512i vK = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kSyAvK)));
        const __m512i vM = _mm512_set1_epi32((int) kSyAvM);
        const __m512i W  = ld512(tile_ptr);
        for (int grp = 0; grp < 4; ++grp) q4[grp] = syav_finish_512(k8_window_512(W, grp), vK, vM);
    } else if constexpr (Code == 1) {
        static const int32_t kShL[16] = {10, 20, 30, 8, 18, 28, 6, 16, 26, 4, 14, 24, 2, 12, 22, 0};
        static const int32_t kShR[16] = {22, 12, 2, 24, 14, 4, 26, 16, 6, 28, 18, 8, 30, 20, 10, 32};
        static const int32_t kHi[4][16] = {
            {19, 19, 19, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4},
            {4, 4, 4, 5, 5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9},
            {9, 9, 9, 10, 10, 10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14},
            {14, 14, 14, 15, 15, 15, 16, 16, 16, 17, 17, 17, 18, 18, 18, 19},
        };
        static const int32_t kLo[4][16] = {
            {0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4},
            {5, 5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 9},
            {10, 10, 10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 14},
            {15, 15, 15, 16, 16, 16, 17, 17, 17, 18, 18, 18, 19, 19, 19, 19},
        };
        const __m512i vK  = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kSyAvK)));
        const __m512i vM  = _mm512_set1_epi32((int) kSyAvM);
        const __m512i shl = _mm512_loadu_si512(kShL), shr = _mm512_loadu_si512(kShR);
        const __m512i W0  = ld512(tile_ptr);
        const __m512i W1  = _mm512_broadcast_i32x4(ld128(tile_ptr + 64));
        for (int grp = 0; grp < 4; ++grp) {
            const __m512i hi_w = _mm512_permutex2var_epi32(W0, _mm512_loadu_si512(kHi[grp]), W1);
            const __m512i lo_w = _mm512_permutex2var_epi32(W0, _mm512_loadu_si512(kLo[grp]), W1);
            q4[grp] = syav_finish_512(_mm512_or_si512(_mm512_sllv_epi32(hi_w, shl), _mm512_srlv_epi32(lo_w, shr)), vK, vM);
        }
    } else if constexpr (Code == 2) {
        // t3: SyAv kS=12, L=32, W=24 (96 bytes) — DeepSeek-V4.1-Flash routed experts!
        // Every 8 states span 4 consecutive u32 words (16B): odd states are byte-aligned (vpshufb),
        // even states are +4-bit nibble-shifted ((A << 4) | (B >> 4)). Zero permutex2var, zero sllv/srlv!
        const __m512i vK = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kSyAvK)));
        const __m512i vM = _mm512_set1_epi32((int) kSyAvM);
        const __m256i shuf_A256 = _mm256_setr_epi8(
            7, 0, 1, 2,   5, 6, 7, 0,   4, 5, 6, 7,   10, 11, 4, 5,
            9, 10, 11, 4, 15, 8, 9, 10, 14, 15, 8, 9, 12, 13, 14, 15);
        const __m256i shuf_B256 = _mm256_setr_epi8(
            6, -1, -1, -1,  -1, -1, -1, -1,  11, -1, -1, -1,  -1, -1, -1, -1,
            8, -1, -1, -1,  -1, -1, -1, -1,  13, -1, -1, -1,  -1, -1, -1, -1);
        const __m512i shuf_A = _mm512_broadcast_i64x4(shuf_A256);
        const __m512i shuf_B = _mm512_broadcast_i64x4(shuf_B256);
        const __m128i b00 = ld128(tile_ptr + 0);
        const __m128i b80 = ld128(tile_ptr + 80);
        const __m128i wlo[4] = {_mm_alignr_epi8(b00, b80, 12), ld128(tile_ptr + 20), ld128(tile_ptr + 44), ld128(tile_ptr + 68)};
        const __m128i whi[4] = {ld128(tile_ptr + 8), ld128(tile_ptr + 32), ld128(tile_ptr + 56), b80};
        for (int grp = 0; grp < 4; ++grp) {
            const __m512i lane = _mm512_inserti64x4(
                _mm512_castsi256_si512(_mm256_broadcastsi128_si256(wlo[grp])),
                _mm256_broadcastsi128_si256(whi[grp]), 1);
            const __m512i A  = _mm512_shuffle_epi8(lane, shuf_A);
            const __m512i B  = _mm512_shuffle_epi8(lane, shuf_B);
            const __m512i vx = _mm512_mask_or_epi32(
                A, (__mmask16) 0x5555u, _mm512_slli_epi32(A, 4), _mm512_srli_epi32(B, 4));
            q4[grp] = syav_finish_512(vx, vK, vM);
        }
    } else if constexpr (Code == 3) {
        static const int32_t kShL[16] = {14, 20, 26, 0, 6, 12, 18, 24, 30, 4, 10, 16, 22, 28, 2, 8};
        static const int32_t kShR[16] = {18, 12, 6, 32, 26, 20, 14, 8, 2, 28, 22, 16, 10, 4, 30, 24};
        static const int32_t kHi[4][16] = {
            {11, 11, 11, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2},
            {2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 5, 5},
            {5, 5, 5, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 8, 8},
            {8, 8, 8, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 11, 11},
        };
        static const int32_t kLo[4][16] = {
            {0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2},
            {3, 3, 3, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5},
            {6, 6, 6, 7, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8},
            {9, 9, 9, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11},
        };
        const __m512i vK0 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitK0)));
        const __m512i v0F = _mm512_set1_epi32(0x0F0F0F0F);
        const __m512i shl = _mm512_loadu_si512(kShL), shr = _mm512_loadu_si512(kShR);
        const __m512i W   = ld512(tile_ptr);
        for (int grp = 0; grp < 4; ++grp) {
            const __m512i hi_w = _mm512_permutexvar_epi32(_mm512_loadu_si512(kHi[grp]), W);
            const __m512i lo_w = _mm512_permutexvar_epi32(_mm512_loadu_si512(kLo[grp]), W);
            const __m512i vx   = _mm512_srli_epi32(_mm512_or_si512(_mm512_sllv_epi32(hi_w, shl), _mm512_srlv_epi32(lo_w, shr)), 8);
            const __m512i mul  = _mm512_mullo_epi32(vx, vK0);
            const __m512i cv   = _mm512_add_epi32(_mm512_and_si512(mul, v0F), _mm512_and_si512(_mm512_srli_epi32(mul, 4), v0F));
            q4[grp] = _mm512_add_epi32(cv, _mm512_slli_epi32(fine2_512(tile_ptr + 48, grp), 2));
        }
    } else {
        const __m512i vK0 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitK0)));
        const __m512i vK1 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kSplitK1)));
        const __m512i v0F = _mm512_set1_epi32(0x0F0F0F0F);
        const __m512i W   = ld512(tile_ptr);
        const uint8_t* wf = tile_ptr + 64;
        for (int grp = 0; grp < 4; ++grp) {
            const __m512i vx = k8_window_512(W, grp);
            const __m512i p0 = _mm512_mullo_epi32(vx, vK0);
            const __m512i p1 = _mm512_mullo_epi32(vx, vK1);
            const __m512i cv = _mm512_add_epi32(
                _mm512_and_si512(p1, v0F),
                _mm512_add_epi32(_mm512_and_si512(p0, v0F), _mm512_and_si512(_mm512_srli_epi32(p0, 4), v0F)));
            if constexpr (Code == 4) {
                q4[grp] = _mm512_add_epi32(cv, _mm512_slli_epi32(fine2_512(wf, grp), 2));
            } else if constexpr (Code == 5) {
                const __m512i vf = fine3_512(wf, grp);
                q4[grp] = _mm512_add_epi32(_mm512_slli_epi32(cv, 2), _mm512_sub_epi32(_mm512_slli_epi32(vf, 3), vf));
            } else {
                const __m512i pick = _mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7);
                const __m512i sh   = _mm512_broadcast_i32x4(_mm_setr_epi32(0, 4, 0, 4));
                const __m512i raw  = _mm512_broadcast_i64x4(ld256(wf + 32 * grp));
                const __m512i vf   = _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi32(pick, raw), sh), v0F);
                q4[grp] = _mm512_add_epi32(_mm512_slli_epi32(cv, 2), _mm512_add_epi32(_mm512_slli_epi32(vf, 1), vf));
            }
        }
    }
}

FITQ_AVX512_ATTR static inline void store_quad_512(__m512i acc, int32_t bias, int32_t* out) {
    const __m128i b = _mm_set1_epi32(bias);
    const __m128i l0 = _mm512_castsi512_si128(acc);
    const __m128i l1 = _mm512_extracti32x4_epi32(acc, 1);
    const __m128i l2 = _mm512_extracti32x4_epi32(acc, 2);
    const __m128i l3 = _mm512_extracti32x4_epi32(acc, 3);
    const __m128i s01 = _mm_hadd_epi32(l0, l1);
    const __m128i s23 = _mm_hadd_epi32(l2, l3);
    const __m128i tot = _mm_add_epi32(_mm_hadd_epi32(s01, s23), b);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out), tot);
}

template <bool SmallQ>
FITQ_AVX512_ATTR static inline __m512i acc_quad_512(__m512i acc, __m512i u, __m512i a, __m512i a_neg,
                                                    __m512i v80, __m512i ones16) {
    if constexpr (SmallQ) {
        (void) a_neg;
        (void) v80;
        const __m512i p16 = _mm512_maddubs_epi16(u, a);
        return _mm512_add_epi32(acc, _mm512_madd_epi16(p16, ones16));
    } else {
        // Exact u8 * s8 without VNNI (for u in 0..255, a in -127..127):
        // (u - 128) is signed s8 -> |u - 128| * sign(u - 128) * a, then add 128 * xsum at the end.
        // pos = (u >= 128) runs in parallel with xor(u, 0x80); blend(a_neg, pos, a) avoids 4x sub_epi8!
        const __mmask64 pos = _mm512_movepi8_mask(u);
        const __m512i   vu  = _mm512_abs_epi8(_mm512_xor_si512(u, v80));
        const __m512i   vas = _mm512_mask_mov_epi8(a_neg, pos, a);
        const __m512i   p16 = _mm512_maddubs_epi16(vu, vas);
        return _mm512_add_epi32(acc, _mm512_madd_epi16(p16, ones16));
    }
}

template <int8_t Code, int TN>
FITQ_AVX512_ATTR static inline void strip_avx512_fixed(const uint8_t* strip_data, int64_t K, const int8_t* a_q,
                                                       const int32_t* xsum, int32_t* acc_out) {
    constexpr int    kW[7]    = {16, 20, 24, 28, 32, 40, 48};
    constexpr bool   SmallQ   = (Code == 3 || Code == 4);
    constexpr bool   add_bias = !SmallQ;
    constexpr size_t tstride  = (Code >= 0) ? (size_t) kW[Code >= 0 ? Code : 0] * 4u : 0u;
    const int64_t    tiles_k  = K / 16;
    const __m512i    v80      = _mm512_set1_epi8((char) 0x80u);
    const __m512i    ones16   = _mm512_set1_epi16(1);
    const __m512i    zero     = _mm512_setzero_si512();

    __m512i acc[TN][4];
    for (int t = 0; t < TN; ++t)
        for (int g = 0; g < 4; ++g) acc[t][g] = _mm512_setzero_si512();

    if constexpr (Code == 2) {
        // Dedicated low-register-pressure fused decode + dot-product path for t3 (all 40 MoE layers):
        // Hoists decode constants outside the K loop, prefetches both cache lines of the 96B tile,
        // and fuses grp-by-grp decode into the dot product to eliminate ZMM spilling at TN=2..4.
        const __m512i vK = _mm512_broadcast_i32x4(
            _mm_setr_epi32((int) kSyAvK[0], (int) kSyAvK[1], (int) kSyAvK[2], (int) kSyAvK[3]));
        const __m512i vM = _mm512_set1_epi32((int) kSyAvM);
        const __m256i shuf_A256 = _mm256_setr_epi8(
            7, 0, 1, 2,   5, 6, 7, 0,   4, 5, 6, 7,   10, 11, 4, 5,
            9, 10, 11, 4, 15, 8, 9, 10, 14, 15, 8, 9, 12, 13, 14, 15);
        const __m256i shuf_B256 = _mm256_setr_epi8(
            6, -1, -1, -1,  -1, -1, -1, -1,  11, -1, -1, -1,  -1, -1, -1, -1,
            8, -1, -1, -1,  -1, -1, -1, -1,  13, -1, -1, -1,  -1, -1, -1, -1);
        const __m512i shuf_A = _mm512_broadcast_i64x4(shuf_A256);
        const __m512i shuf_B = _mm512_broadcast_i64x4(shuf_B256);
        auto ld128 = [](const uint8_t* p) -> __m128i { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)); };
        for (int64_t tc = 0; tc < tiles_k; ++tc) {
            if (tc + 6 < tiles_k) {
                const char* pf = reinterpret_cast<const char*>(strip_data + (size_t) (tc + 6) * 96u);
                _mm_prefetch(pf, _MM_HINT_T0);
                _mm_prefetch(pf + 64, _MM_HINT_T0);
            }
            const uint8_t* tile_ptr = strip_data + (size_t) tc * 96u;
            const __m128i b00 = ld128(tile_ptr + 0);
            const __m128i b80 = ld128(tile_ptr + 80);
            const __m128i wlo[4] = {_mm_alignr_epi8(b00, b80, 12), ld128(tile_ptr + 20), ld128(tile_ptr + 44), ld128(tile_ptr + 68)};
            const __m128i whi[4] = {ld128(tile_ptr + 8), ld128(tile_ptr + 32), ld128(tile_ptr + 56), b80};
            __m512i va[TN], va_neg[TN];
            for (int t = 0; t < TN; ++t) {
                va[t] = _mm512_broadcast_i32x4(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(a_q + (int64_t) t * K + tc * 16)));
                va_neg[t] = _mm512_sub_epi8(zero, va[t]);
            }
            for (int grp = 0; grp < 4; ++grp) {
                const __m512i lane = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_broadcastsi128_si256(wlo[grp])),
                    _mm256_broadcastsi128_si256(whi[grp]), 1);
                const __m512i A  = _mm512_shuffle_epi8(lane, shuf_A);
                const __m512i B  = _mm512_shuffle_epi8(lane, shuf_B);
                const __m512i vx = _mm512_mask_or_epi32(
                    A, (__mmask16) 0x5555u, _mm512_slli_epi32(A, 4), _mm512_srli_epi32(B, 4));
                const __m512i p  = _mm512_mullo_epi32(vx, vK);
                const __m512i y  = _mm512_and_si512(p, vM);
                const __m512i q  = _mm512_add_epi32(p, _mm512_add_epi32(y, _mm512_slli_epi32(y, 4)));
                const __mmask64 pos = _mm512_movepi8_mask(q);
                const __m512i vu = _mm512_abs_epi8(_mm512_xor_si512(q, v80));
                for (int t = 0; t < TN; ++t) {
                    const __m512i p16 = _mm512_maddubs_epi16(vu, _mm512_mask_mov_epi8(va_neg[t], pos, va[t]));
                    acc[t][grp] = _mm512_add_epi32(acc[t][grp], _mm512_madd_epi16(p16, ones16));
                }
            }
        }
    } else {
    for (int64_t tc = 0; tc < tiles_k; ++tc) {
        if constexpr (Code >= 0) {
            if (tc + 4 < tiles_k)
                _mm_prefetch(reinterpret_cast<const char*>(strip_data + (size_t) (tc + 4) * tstride), _MM_HINT_T0);
        }
        __m512i q4[4];
        if constexpr (Code < 0) load_plain_512(strip_data, K, tc, q4);
        else decode_tile_avx512<Code>(strip_data + (size_t) tc * tstride, q4);
        if constexpr (SmallQ) {
            for (int t = 0; t < TN; ++t) {
                const __m512i va = _mm512_broadcast_i32x4(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(a_q + (int64_t) t * K + tc * 16)));
                acc[t][0] = _mm512_add_epi32(acc[t][0], _mm512_madd_epi16(_mm512_maddubs_epi16(q4[0], va), ones16));
                acc[t][1] = _mm512_add_epi32(acc[t][1], _mm512_madd_epi16(_mm512_maddubs_epi16(q4[1], va), ones16));
                acc[t][2] = _mm512_add_epi32(acc[t][2], _mm512_madd_epi16(_mm512_maddubs_epi16(q4[2], va), ones16));
                acc[t][3] = _mm512_add_epi32(acc[t][3], _mm512_madd_epi16(_mm512_maddubs_epi16(q4[3], va), ones16));
            }
        } else {
            // Compute sign mask & |u - 128| ONCE per decoded weight tile, reused across all TN tokens!
            const __mmask64 pos0 = _mm512_movepi8_mask(q4[0]);
            const __mmask64 pos1 = _mm512_movepi8_mask(q4[1]);
            const __mmask64 pos2 = _mm512_movepi8_mask(q4[2]);
            const __mmask64 pos3 = _mm512_movepi8_mask(q4[3]);
            const __m512i vu0 = _mm512_abs_epi8(_mm512_xor_si512(q4[0], v80));
            const __m512i vu1 = _mm512_abs_epi8(_mm512_xor_si512(q4[1], v80));
            const __m512i vu2 = _mm512_abs_epi8(_mm512_xor_si512(q4[2], v80));
            const __m512i vu3 = _mm512_abs_epi8(_mm512_xor_si512(q4[3], v80));
            for (int t = 0; t < TN; ++t) {
                const __m512i va = _mm512_broadcast_i32x4(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(a_q + (int64_t) t * K + tc * 16)));
                const __m512i va_neg = _mm512_sub_epi8(zero, va);
                acc[t][0] = _mm512_add_epi32(acc[t][0], _mm512_madd_epi16(_mm512_maddubs_epi16(vu0, _mm512_mask_mov_epi8(va_neg, pos0, va)), ones16));
                acc[t][1] = _mm512_add_epi32(acc[t][1], _mm512_madd_epi16(_mm512_maddubs_epi16(vu1, _mm512_mask_mov_epi8(va_neg, pos1, va)), ones16));
                acc[t][2] = _mm512_add_epi32(acc[t][2], _mm512_madd_epi16(_mm512_maddubs_epi16(vu2, _mm512_mask_mov_epi8(va_neg, pos2, va)), ones16));
                acc[t][3] = _mm512_add_epi32(acc[t][3], _mm512_madd_epi16(_mm512_maddubs_epi16(vu3, _mm512_mask_mov_epi8(va_neg, pos3, va)), ones16));
            }
        }
    }
    }
    for (int t = 0; t < TN; ++t) {
        const int32_t bt = add_bias ? 128 * xsum[t] : 0;
        store_quad_512(acc[t][0], bt, acc_out + t * 16 + 0);
        store_quad_512(acc[t][1], bt, acc_out + t * 16 + 4);
        store_quad_512(acc[t][2], bt, acc_out + t * 16 + 8);
        store_quad_512(acc[t][3], bt, acc_out + t * 16 + 12);
    }
}

template <int8_t Code>
FITQ_AVX512_ATTR static void strip_avx512_code(const uint8_t* strip_data, int64_t K, const int8_t* a_q,
                                               const int32_t* xsum, int64_t nt, int32_t* acc_out) {
    // Process in register-resident chunks of up to 4 tokens (hoisted |u-128| & sign masks per tile!)
    int64_t t0 = 0;
    while (t0 < nt) {
        const int64_t rem = nt - t0;
        if (rem >= 4) {
            strip_avx512_fixed<Code, 4>(strip_data, K, a_q + t0 * K, xsum + t0, acc_out + t0 * 16);
            t0 += 4;
        } else if (rem == 3) {
            strip_avx512_fixed<Code, 3>(strip_data, K, a_q + t0 * K, xsum + t0, acc_out + t0 * 16);
            t0 += 3;
        } else if (rem == 2) {
            strip_avx512_fixed<Code, 2>(strip_data, K, a_q + t0 * K, xsum + t0, acc_out + t0 * 16);
            t0 += 2;
        } else {
            strip_avx512_fixed<Code, 1>(strip_data, K, a_q + t0 * K, xsum + t0, acc_out + t0 * 16);
            t0 += 1;
        }
    }
}

FITQ_AVX512_ATTR static void strip_avx512(int8_t code, const uint8_t* strip_data, int64_t K, const int8_t* a_q,
                                          const int32_t* xsum, int64_t nt, int32_t* acc_out) {
    using Fn = void (*)(const uint8_t*, int64_t, const int8_t*, const int32_t*, int64_t, int32_t*);
    static constexpr Fn kDispatch[kNCodes + 1] = {
        &strip_avx512_code<-1>, &strip_avx512_code<0>, &strip_avx512_code<1>, &strip_avx512_code<2>,
        &strip_avx512_code<3>,  &strip_avx512_code<4>, &strip_avx512_code<5>, &strip_avx512_code<6>,
    };
    if (code < -1 || code >= kNCodes) bad_code(code, "strip_avx512");
    kDispatch[(int) code + 1](strip_data, K, a_q, xsum, nt, acc_out);
}

// AVX-512 VNNI path (single vpdpbusd per quad!)
template <int8_t Code>
FITQ_VNNI_ATTR static void strip_avx512vnni_code(const uint8_t* strip_data, int64_t K, const int8_t* a_q,
                                                 const int32_t* xsum, int64_t nt, int32_t* acc_out) {
    (void) xsum;
    constexpr int    kW[7]   = {16, 20, 24, 28, 32, 40, 48};
    constexpr size_t tstride = (Code >= 0) ? (size_t) kW[Code >= 0 ? Code : 0] * 4u : 0u;
    const int64_t    tiles_k = K / 16;

    constexpr int64_t TB = 8;
    for (int64_t t0 = 0; t0 < nt; t0 += TB) {
        const int64_t tn = (nt - t0) < TB ? (nt - t0) : TB;
        __m512i acc[TB][4];
        for (int64_t t = 0; t < tn; ++t)
            for (int g = 0; g < 4; ++g) acc[t][g] = _mm512_setzero_si512();
        for (int64_t tc = 0; tc < tiles_k; ++tc) {
            __m512i q4[4];
            if constexpr (Code < 0) load_plain_512(strip_data, K, tc, q4);
            else decode_tile_avx512<Code>(strip_data + (size_t) tc * tstride, q4);
            for (int64_t t = 0; t < tn; ++t) {
                const __m512i va = _mm512_broadcast_i32x4(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(a_q + (t0 + t) * K + tc * 16)));
                for (int g = 0; g < 4; ++g) acc[t][g] = _mm512_dpbusd_epi32(acc[t][g], q4[g], va);
            }
        }
        for (int64_t t = 0; t < tn; ++t)
            for (int g = 0; g < 4; ++g) store_quad_512(acc[t][g], 0, acc_out + (t0 + t) * 16 + 4 * g);
    }
}

FITQ_VNNI_ATTR static void strip_avx512vnni(int8_t code, const uint8_t* strip_data, int64_t K, const int8_t* a_q,
                                            const int32_t* xsum, int64_t nt, int32_t* acc_out) {
    using Fn = void (*)(const uint8_t*, int64_t, const int8_t*, const int32_t*, int64_t, int32_t*);
    static constexpr Fn kDispatch[kNCodes + 1] = {
        &strip_avx512vnni_code<-1>, &strip_avx512vnni_code<0>, &strip_avx512vnni_code<1>, &strip_avx512vnni_code<2>,
        &strip_avx512vnni_code<3>,  &strip_avx512vnni_code<4>, &strip_avx512vnni_code<5>, &strip_avx512vnni_code<6>,
    };
    if (code < -1 || code >= kNCodes) bad_code(code, "strip_avx512vnni");
    kDispatch[(int) code + 1](strip_data, K, a_q, xsum, nt, acc_out);
}

// Eight consecutive states produce two rows. Compute the word indices and
// per-lane shifts at compile time, including the wrap at the first state.
template <int8_t Code>
struct TrellisAVX2 {
    static constexpr bool split = Code == kT3p5 || Code == kT4;
    static constexpr int step = split ? kCodes[Code].kS_c : kCodes[Code].kS;
    static constexpr int words = 64 * step / 32;

    struct Window {
        int start, hi[8]{}, lo[8]{}, left[8]{}, right[8]{};

        constexpr Window(int g) : start(g ? std::min(words - 8, g * step / 4 - 1) : -4) {
            for (int i = 0; i < 8; ++i) {
                const int last = (8 * g + i + 1) * step - 1;
                lo[i] = last / 32 - start;
                hi[i] = lo[i] - 1;
                left[i] = (last & 31) + 1;
                right[i] = 32 - left[i];
            }
        }
    };
    static constexpr Window windows[8] = {0, 1, 2, 3, 4, 5, 6, 7};

    FITQ_AVX2_ATTR static inline __m256i load(const void* p) {
        return _mm256_loadu_si256(static_cast<const __m256i*>(p));
    }

    FITQ_AVX2_ATTR static inline __m256i broadcast(const void* p) {
        return _mm256_broadcastsi128_si256(_mm_loadu_si128(static_cast<const __m128i*>(p)));
    }

    FITQ_AVX2_ATTR static inline __m256i decode(const uint32_t* w, int g) {
        const Window& win = windows[g];
        // Form the wrapping window from the tail and head of this stream.
        // All other loads are clamped to end at or before the last word.
        const __m256i v = g ? load(w + win.start)
                            : _mm256_inserti128_si256(broadcast(w + words - 4),
                                  _mm_loadu_si128(reinterpret_cast<const __m128i*>(w)), 1);
        const __m256i hi = _mm256_permutevar8x32_epi32(v, load(win.hi));
        const __m256i lo = _mm256_permutevar8x32_epi32(v, load(win.lo));
        __m256i x = _mm256_or_si256(_mm256_sllv_epi32(hi, load(win.left)), _mm256_srlv_epi32(lo, load(win.right)));
        if constexpr (!split) {
            const __m256i prod = _mm256_mullo_epi32(x, broadcast(kSyAvK));
            const __m256i mask = _mm256_and_si256(prod, _mm256_set1_epi32((int) kSyAvM));
            return _mm256_add_epi32(prod, _mm256_add_epi32(mask, _mm256_slli_epi32(mask, 4)));
        } else {
            if constexpr (Code == kT3p5) x = _mm256_and_si256(x, _mm256_set1_epi32(0x00FFFFFF));
            const __m256i mask = _mm256_set1_epi32(0x0F0F0F0F);
            const __m256i prod = _mm256_mullo_epi32(x, broadcast(kSplitK0));
            __m256i coarse = _mm256_add_epi32(_mm256_and_si256(prod, mask),
                                              _mm256_and_si256(_mm256_srli_epi32(prod, 4), mask));
            if constexpr (Code == kT4) {
                coarse = _mm256_add_epi32(coarse, _mm256_and_si256(_mm256_mullo_epi32(x, broadcast(kSplitK1)), mask));
            }
            const uint32_t* f = w + words + 2 * g;
            __m256i fine = _mm256_setr_epi32(f[0], f[0], f[0], f[0], f[1], f[1], f[1], f[1]);
            fine = _mm256_srlv_epi32(fine, _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6));
            fine = _mm256_and_si256(fine, _mm256_set1_epi32(0x03030303));
            return _mm256_add_epi32(coarse, _mm256_slli_epi32(fine, 2));
        }
    }

    template <bool Single>
    FITQ_AVX2_ATTR static void dot(const uint8_t* data, int64_t K, const int8_t* a_q,
                                   const int32_t* xsum, int nt, int32_t* out) {
        const int n = Single ? 1 : nt;
        __m256i acc[Single ? 1 : 16][8];
        const __m256i v80 = _mm256_set1_epi8((char) 0x80u);
        const __m256i ones16 = _mm256_set1_epi16(1);
        for (int t = 0; t < n; ++t)
            for (auto& lane : acc[t]) lane = _mm256_setzero_si256();

        for (int64_t k = 0; k < K; k += 16, data += 4 * kCodes[Code].W) {
            __m256i q[8];
            for (int g = 0; g < 8; ++g) q[g] = decode(reinterpret_cast<const uint32_t*>(data), g);
            for (int t = 0; t < n; ++t) {
                const __m256i a = broadcast(a_q + t * K + k);
                for (int g = 0; g < 8; ++g) acc[t][g] = acc_pair_avx2(acc[t][g], q[g], a, split, v80, ones16);
            }
        }
        for (int t = 0; t < n; ++t) {
            const int32_t bias = split ? 0 : 128 * xsum[t];
            for (int g = 0; g < 8; ++g) {
                __m256i s = acc[t][g];
                s = _mm256_add_epi32(s, _mm256_shuffle_epi32(s, 0x4E));
                s = _mm256_add_epi32(s, _mm256_shuffle_epi32(s, 0xB1));
                out[16 * t + 2 * g]     = _mm256_extract_epi32(s, 0) + bias;
                out[16 * t + 2 * g + 1] = _mm256_extract_epi32(s, 4) + bias;
            }
        }
    }

    FITQ_AVX2_ATTR static void run(const uint8_t* data, int64_t K, const int8_t* a_q,
                                   const int32_t* xsum, int nt, int32_t* out) {
        if (nt == 1) dot<true>(data, K, a_q, xsum, nt, out);
        else dot<false>(data, K, a_q, xsum, nt, out);
    }
};

// AVX2 strip dot. Keep scalar tile decoding for the remaining codes and larger batches.
FITQ_AVX2_ATTR static void strip_avx2(int8_t code, const uint8_t* strip_data, int64_t K, const int8_t* a_q,
                                      const int32_t* xsum, int64_t nt, int32_t* acc_out) {
    if (nt >= 1 && nt <= 16 && K > 0 && K % 16 == 0) {
        switch (code) {
            case kT2p5: return TrellisAVX2<kT2p5>::run(strip_data, K, a_q, xsum, (int) nt, acc_out);
            case kT3:   return TrellisAVX2<kT3>::run(strip_data, K, a_q, xsum, (int) nt, acc_out);
            case kT3p5: return TrellisAVX2<kT3p5>::run(strip_data, K, a_q, xsum, (int) nt, acc_out);
            case kT4:   return TrellisAVX2<kT4>::run(strip_data, K, a_q, xsum, (int) nt, acc_out);
        }
    }

    const int64_t tiles_k = K / 16;
    const size_t  tb      = code >= 0 ? tile_bytes(code) : 0u;
    const __m256i v80     = _mm256_set1_epi8((char) 0x80u);
    const __m256i ones16  = _mm256_set1_epi16(1);
    const bool    smallq  = (code == 3 || code == 4);

    alignas(32) uint8_t q[256];
    for (int64_t t = 0; t < nt; ++t) {
        __m256i acc[8];
        for (int g = 0; g < 8; ++g) acc[g] = _mm256_setzero_si256();
        for (int64_t tc = 0; tc < tiles_k; ++tc) {
            const __m128i a128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a_q + t * K + tc * 16));
            const __m256i va   = _mm256_broadcastsi128_si256(a128);
            if (code == kPlain8) {
                for (int g = 0; g < 8; ++g) {
                    const __m128i r0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(strip_data + (size_t) (2 * g + 0) * (size_t) K + (size_t) tc * 16));
                    const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(strip_data + (size_t) (2 * g + 1) * (size_t) K + (size_t) tc * 16));
                    acc[g] = acc_pair_avx2(acc[g], _mm256_inserti128_si256(_mm256_castsi128_si256(r0), r1, 1), va, smallq, v80, ones16);
                }
            } else {
                decode_tile_u8(code, reinterpret_cast<const uint32_t*>(strip_data + (size_t) tc * tb), q);
                for (int g = 0; g < 8; ++g) {
                    acc[g] = acc_pair_avx2(acc[g], _mm256_load_si256(reinterpret_cast<const __m256i*>(q + g * 32)), va, smallq, v80, ones16);
                }
            }
        }
        const int32_t bt = smallq ? 0 : 128 * xsum[t];
        int32_t* o = acc_out + t * 16;
        for (int g = 0; g < 8; ++g) {
            __m256i s = _mm256_add_epi32(acc[g], _mm256_shuffle_epi32(acc[g], 0x4E));
            s         = _mm256_add_epi32(s, _mm256_shuffle_epi32(s, 0xB1));
            alignas(32) int32_t tmp[8];
            _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), s);
            o[2 * g + 0] = tmp[0] + bt;
            o[2 * g + 1] = tmp[4] + bt;
        }
    }
}

#endif  // DS4_FITQ_X86

inline int32_t clamp_i8(float v) {
    int32_t q = (int32_t) std::rint(v);
    if (q < -127) q = -127;
    else if (q > 127) q = 127;
    return q;
}

inline void finalize_rows(const FitqMatDesc& m, const int32_t* acc, const float* scale, const int32_t* xsum,
                          int32_t nt, float* y, int64_t ldy) {
    const int32_t N        = m.n;
    const bool    is_plain = (m.code == kPlain8);
    const float   centre_s8 = (is_plain ? 128.0f : ((float) m.centre256 * (1.0f / 256.0f))) - 128.0f;
    const float   unit      = is_plain ? 1.0f : m.unit;
    const float   inv_sqrt  = m.rot_out > 1 ? inv_sqrt_pow2(m.rot_out) : 1.0f;
    const int32_t n_strips  = N / 16;

    for (int32_t t = 0; t < nt; ++t) {
        float* const yr   = y + (int64_t) t * ldy;
        const float   us   = unit * scale[t];
        const float   bias = centre_s8 * (float) xsum[t];
        const int32_t off  = 128 * xsum[t];
        for (int32_t s = 0; s < n_strips; ++s) {
            const int32_t* a = acc + ((size_t) s * (size_t) nt + (size_t) t) * 16u;
            const int32_t r0 = s * 16;
            for (int rr = 0; rr < 16; ++rr) {
                const float sr = fp16_to_f32(m.s_row[r0 + rr]);
                yr[r0 + rr] = ((float) (a[rr] - off) - bias) * (us * sr);
            }
        }
        if (m.rot_out > 1) {
            fwht_f32(yr, N, m.rot_out);
            if (m.out_signs != nullptr) {
                apply_signs_f32(yr, N, m.out_signs, m.out_bit_off);
            }
            (void) inv_sqrt;  // already applied inside fwht_f32
        }
    }
}

inline void compute_mat_strips(const FitqMatDesc& m, const int8_t* a_q, const int32_t* xsum, int32_t nt,
                               int32_t* acc) {
    const int32_t n_strips = m.n / 16;
    const size_t  sstride  = strip_bytes(m.code, m.k);
    for (int32_t s = 0; s < n_strips; ++s) {
        const uint8_t* sp = (m.streams_hi != nullptr && s >= m.split_strip)
                                ? (m.streams_hi + (size_t) (s - m.split_strip) * sstride)
                                : (m.streams + (size_t) s * sstride);
        cpu_strip_dot(m.code, sp, m.k, a_q, xsum, nt,
                      acc + (size_t) s * (size_t) nt * 16u);
    }
}

inline FitqMatDesc blob_role_desc(const FitqExpertLayout& lay, const uint8_t* blob, int r, int32_t N, int32_t K) {
    FitqMatDesc d{};
    d.streams   = blob + lay.off_streams[r];
    d.s_row     = reinterpret_cast<const uint16_t*>(blob + lay.off_s_row[r]);
    d.out_signs = (lay.off_out_signs[r] != ~size_t{0})
                      ? reinterpret_cast<const uint32_t*>(blob + lay.off_out_signs[r]) : nullptr;
    d.in_signs  = (lay.off_in_signs[r] != ~size_t{0})
                      ? reinterpret_cast<const uint32_t*>(blob + lay.off_in_signs[r])
                      : lay.shared_in_signs[r];
    d.n         = N;
    d.k         = K;
    d.rot_in    = lay.rot_in[r];
    d.rot_out   = lay.rot_out[r];
    d.code      = lay.code[r];
    d.unit      = lay.unit[r];
    d.centre256 = lay.centre256[r];
    return d;
}

}  // namespace

const char* cpu_tier_name() {
    switch (cpu_tier()) {
        case 3: return "avx512+vnni";
        case 2: return "avx512";
        case 1: return "avx2";
        default: return "scalar";
    }
}

int cpu_tier() {
#if DS4_FITQ_X86 && (defined(__GNUC__) || defined(__clang__))
    if (caps().avx512vnni) return 3;
    if (caps().avx512) return 2;
    if (caps().avx2) return 1;
#endif
    return 0;
}

void cpu_rot_quant_row(const float* x, int32_t K, int32_t rot_in, const uint32_t* in_signs, int32_t in_bit_off,
                       float* scratch, int8_t* a_q, float& scale, int32_t& xsum) {
#if DS4_FITQ_X86 && (defined(__GNUC__) || defined(__clang__))
    if (cpu_tier() >= 2 && (K & 15) == 0 && (rot_in <= 1 || (K % rot_in) == 0)) {
        rot_quant_row_avx512(x, K, rot_in, in_signs, in_bit_off, scratch, a_q, scale, xsum);
        return;
    }
#endif
    std::memcpy(scratch, x, (size_t) K * sizeof(float));
    if (rot_in > 1) {
        if (in_signs != nullptr) apply_signs_f32(scratch, K, in_signs, in_bit_off);
        fwht_f32(scratch, K, rot_in);
    }
    float peak = 0.0f;
    for (int32_t i = 0; i < K; ++i) peak = std::max(peak, std::fabs(scratch[i]));
    if (peak <= 0.0f) {
        scale = 0.0f;
        xsum = 0;
        std::memset(a_q, 0, (size_t) K);
        return;
    }
    scale = peak * (1.0f / 127.0f);
    const float recip = 127.0f / peak;
    int32_t acc = 0;
    for (int32_t i = 0; i < K; ++i) {
        const int8_t q = static_cast<int8_t>(clamp_i8(scratch[i] * recip));
        a_q[i] = q;
        acc += q;
    }
    xsum = acc;
}

void cpu_finalize_blk128(const FitqMatDesc& m, int32_t r0, const int32_t* acc, float xs, int32_t xm, float* out128) {
#if DS4_FITQ_X86 && (defined(__GNUC__) || defined(__clang__))
    if (cpu_tier() >= 2 && m.rot_out <= 128) {
        finalize_blk128_avx512(m, r0, acc, xs, xm, out128);
        return;
    }
#endif
    const bool is_plain = (m.code == kPlain8);
    const float c8   = (is_plain ? 128.0f : ((float) m.centre256 * (1.0f / 256.0f))) - 128.0f;
    const float unit = is_plain ? 1.0f : m.unit;
    const float us   = unit * xs;
    const float bias = c8 * (float) xm;
    const int32_t off = 128 * xm;
    for (int r = 0; r < 128; ++r) {
        const float sr = fp16_to_f32(m.s_row[r0 + r]);
        out128[r] = ((float) (acc[r] - off) - bias) * (us * sr);
    }
    if (m.rot_out > 1) {
        fwht_f32(out128, 128, m.rot_out);
        if (m.out_signs != nullptr) apply_signs_f32(out128, 128, m.out_signs, m.out_bit_off + r0);
    }
}

void cpu_swiglu_clamp(const float* g, const float* u, float* act, int32_t n, float lim) {
#if DS4_FITQ_X86 && (defined(__GNUC__) || defined(__clang__))
    if (cpu_tier() >= 2) {
        swiglu_clamp_avx512(g, u, act, n, lim);
        return;
    }
#endif
    for (int32_t i = 0; i < n; ++i) {
        float gv = g[i], uv = u[i];
        if (lim > 0.0f) {
            if (gv > lim) gv = lim;
            if (uv > lim) uv = lim;
            else if (uv < -lim) uv = -lim;
        }
        act[i] = (gv / (1.0f + std::exp(-gv))) * uv;
    }
}

void cpu_strip_dot(int8_t code, const uint8_t* strip_data, int64_t K, const int8_t* a_q,
                   const int32_t* xsum, int64_t nt, int32_t* acc_out) {
#if DS4_FITQ_X86 && (defined(__GNUC__) || defined(__clang__))
    if (!code_known(code)) bad_code(code, "cpu_strip_dot");
    const int tier = cpu_tier();
    if (tier == 3) { strip_avx512vnni(code, strip_data, K, a_q, xsum, nt, acc_out); return; }
    if (tier == 2) { strip_avx512(code, strip_data, K, a_q, xsum, nt, acc_out); return; }
    if (tier == 1) { strip_avx2(code, strip_data, K, a_q, xsum, nt, acc_out); return; }
#endif
    strip_scalar(code, strip_data, K, a_q, xsum, nt, acc_out);
}

void cpu_mat_a8(const FitqMatDesc& m, const float* x, int64_t ldx, int32_t nt, float* y, int64_t ldy,
                const int8_t* pre_aq, const float* pre_scale, const int32_t* pre_xsum) {
    if (nt <= 0) return;
    std::vector<int8_t>  aq_buf;
    std::vector<float>   sc_buf, rot_buf;
    std::vector<int32_t> xm_buf;
    const int8_t*  aq = pre_aq;
    const float*   sc = pre_scale;
    const int32_t* xm = pre_xsum;
    if (aq == nullptr) {
        aq_buf.resize((size_t) nt * (size_t) m.k);
        sc_buf.resize((size_t) nt);
        xm_buf.resize((size_t) nt);
        rot_buf.resize((size_t) m.k);
        for (int32_t t = 0; t < nt; ++t) {
            cpu_rot_quant_row(x + (int64_t) t * ldx, m.k, m.rot_in, m.in_signs, m.in_bit_off,
                              rot_buf.data(), aq_buf.data() + (size_t) t * (size_t) m.k, sc_buf[t], xm_buf[t]);
        }
        aq = aq_buf.data();
        sc = sc_buf.data();
        xm = xm_buf.data();
    }
    std::vector<int32_t> acc((size_t) (m.n / 16) * (size_t) nt * 16u);
    compute_mat_strips(m, aq, xm, nt, acc.data());
    finalize_rows(m, acc.data(), sc, xm, nt, y, ldy);
}

void cpu_expert_mats(const FitqMatDesc& mg, const FitqMatDesc& mu, const FitqMatDesc& md, float limit,
                     const float* const* x_rows, int32_t nt, float* const* y_rows, CpuExpertScratch& scr,
                     const int8_t* pre_aq, const float* pre_scale, const int32_t* pre_xsum) {
    if (nt <= 0) return;
    const int32_t D  = mg.k;
    const int32_t FF = mg.n;
    const int32_t max_k = std::max(D, FF);
    if ((int32_t) scr.rot_buf.size() < max_k) scr.rot_buf.resize((size_t) max_k);

    const int8_t*  xq = pre_aq;
    const float*   xs = pre_scale;
    const int32_t* xm = pre_xsum;
    if (xq == nullptr) {
        scr.xq.resize((size_t) nt * (size_t) D);
        scr.xs.resize((size_t) nt);
        scr.xm.resize((size_t) nt);
        for (int32_t t = 0; t < nt; ++t) {
            cpu_rot_quant_row(x_rows[t], D, mg.rot_in, mg.in_signs, mg.in_bit_off,
                              scr.rot_buf.data(), scr.xq.data() + (size_t) t * (size_t) D, scr.xs[t], scr.xm[t]);
        }
        xq = scr.xq.data();
        xs = scr.xs.data();
        xm = scr.xm.data();
    }

    const size_t n_gu = (size_t) (FF / 16) * (size_t) nt * 16u;
    scr.acc_g.resize(n_gu);
    scr.acc_u.resize(n_gu);
    scr.yg.resize((size_t) nt * (size_t) FF);
    scr.yu.resize((size_t) nt * (size_t) FF);
    scr.act.resize((size_t) nt * (size_t) FF);

    compute_mat_strips(mg, xq, xm, nt, scr.acc_g.data());
    finalize_rows(mg, scr.acc_g.data(), xs, xm, nt, scr.yg.data(), FF);

    // If up uses different in_signs than gate (unusual), rotate again; in DeepSeek-V4.1 gate & up share in_signs!
    if (mu.in_signs != mg.in_signs || mu.rot_in != mg.rot_in || mu.in_bit_off != mg.in_bit_off) {
        scr.xq.resize((size_t) nt * (size_t) D);
        scr.xs.resize((size_t) nt);
        scr.xm.resize((size_t) nt);
        for (int32_t t = 0; t < nt; ++t) {
            cpu_rot_quant_row(x_rows[t], D, mu.rot_in, mu.in_signs, mu.in_bit_off,
                              scr.rot_buf.data(), scr.xq.data() + (size_t) t * (size_t) D, scr.xs[t], scr.xm[t]);
        }
        compute_mat_strips(mu, scr.xq.data(), scr.xm.data(), nt, scr.acc_u.data());
        finalize_rows(mu, scr.acc_u.data(), scr.xs.data(), scr.xm.data(), nt, scr.yu.data(), FF);
    } else {
        compute_mat_strips(mu, xq, xm, nt, scr.acc_u.data());
        finalize_rows(mu, scr.acc_u.data(), xs, xm, nt, scr.yu.data(), FF);
    }

    // Clamped SwiGLU: silu(gate) * up (DeepSeek-V4.1: gate <= lim, up in [-lim, lim] when lim > 0)
    scr.hq.resize((size_t) nt * (size_t) FF);
    scr.hs.resize((size_t) nt);
    scr.hm.resize((size_t) nt);
    for (int32_t t = 0; t < nt; ++t) {
        const float* g = scr.yg.data() + (size_t) t * (size_t) FF;
        const float* u = scr.yu.data() + (size_t) t * (size_t) FF;
        float* a = scr.act.data() + (size_t) t * (size_t) FF;
        cpu_swiglu_clamp(g, u, a, FF, limit);
        cpu_rot_quant_row(a, FF, md.rot_in, md.in_signs, md.in_bit_off,
                          scr.rot_buf.data(), scr.hq.data() + (size_t) t * (size_t) FF, scr.hs[t], scr.hm[t]);
    }

    const size_t n_d = (size_t) (md.n / 16) * (size_t) nt * 16u;
    scr.acc_d.resize(n_d);
    compute_mat_strips(md, scr.hq.data(), scr.hm.data(), nt, scr.acc_d.data());

    // Finalize directly into caller's y_rows[t]
    scr.yd.resize((size_t) nt * (size_t) md.n);
    finalize_rows(md, scr.acc_d.data(), scr.hs.data(), scr.hm.data(), nt, scr.yd.data(), md.n);
    for (int32_t t = 0; t < nt; ++t) {
        std::memcpy(y_rows[t], scr.yd.data() + (size_t) t * (size_t) md.n, (size_t) md.n * sizeof(float));
    }
}

void cpu_expert_blob(const FitqExpertLayout& lay, const uint8_t* blob, int32_t D, int32_t FF, float limit,
                     const float* const* x_rows, int32_t nt, float* const* y_rows, CpuExpertScratch& scr,
                     const int8_t* pre_aq, const float* pre_scale, const int32_t* pre_xsum) {
    const FitqMatDesc mg = blob_role_desc(lay, blob, 0, FF, D);
    const FitqMatDesc mu = blob_role_desc(lay, blob, 1, FF, D);
    const FitqMatDesc md = blob_role_desc(lay, blob, 2, D, FF);
    cpu_expert_mats(mg, mu, md, limit, x_rows, nt, y_rows, scr, pre_aq, pre_scale, pre_xsum);
}

void cpu_mat_canon_f32(const FitqMatDesc& m, const float* x, int64_t ldx, int32_t nt, float* y, int64_t ldy) {
    if (nt <= 0) return;
    const int32_t N = m.n, K = m.k;
    const bool is_plain = (m.code == kPlain8);
    const float centre = is_plain ? 128.0f : ((float) m.centre256 * (1.0f / 256.0f));
    const float unit   = is_plain ? 1.0f : m.unit;
    const size_t tb    = is_plain ? 0u : tile_bytes(m.code);
    const size_t sstr  = strip_bytes(m.code, K);
    const int32_t tiles_k = K / 16;

    std::vector<float> xr((size_t) nt * (size_t) K);
    for (int32_t t = 0; t < nt; ++t) {
        float* dst = xr.data() + (size_t) t * (size_t) K;
        std::memcpy(dst, x + (int64_t) t * ldx, (size_t) K * sizeof(float));
        if (m.rot_in > 1) {
            if (m.in_signs) apply_signs_f32(dst, K, m.in_signs, m.in_bit_off);
            fwht_f32(dst, K, m.rot_in);
        }
    }

    uint8_t q[256];
    for (int32_t s = 0; s < N / 16; ++s) {
        const uint8_t* sp = m.streams + (size_t) s * sstr;
        for (int32_t t = 0; t < nt; ++t) {
            const float* xv = xr.data() + (size_t) t * (size_t) K;
            float* yr = y + (int64_t) t * ldy + (int64_t) s * 16;
            for (int rr = 0; rr < 16; ++rr) yr[rr] = 0.0f;
            if (is_plain) {
                for (int rr = 0; rr < 16; ++rr) {
                    const uint8_t* row = sp + (size_t) rr * (size_t) K;
                    double acc = 0.0;
                    for (int32_t c = 0; c < K; ++c) acc += (double) ((float) row[c] - 128.0f) * (double) xv[c];
                    yr[rr] = (float) acc * fp16_to_f32(m.s_row[s * 16 + rr]);
                }
            } else {
                double acc[16] = {};
                for (int32_t tc = 0; tc < tiles_k; ++tc) {
                    decode_tile_u8(m.code, reinterpret_cast<const uint32_t*>(sp + (size_t) tc * tb), q);
                    for (int rr = 0; rr < 16; ++rr) {
                        const uint8_t* qr = q + rr * 16;
                        for (int cc = 0; cc < 16; ++cc) {
                            acc[rr] += (double) (((float) qr[cc] - centre) * unit) * (double) xv[tc * 16 + cc];
                        }
                    }
                }
                for (int rr = 0; rr < 16; ++rr) yr[rr] = (float) acc[rr] * fp16_to_f32(m.s_row[s * 16 + rr]);
            }
        }
    }
    if (m.rot_out > 1) {
        for (int32_t t = 0; t < nt; ++t) {
            float* yr = y + (int64_t) t * ldy;
            fwht_f32(yr, N, m.rot_out);
            if (m.out_signs) apply_signs_f32(yr, N, m.out_signs, m.out_bit_off);
        }
    }
}

}  // namespace maya::ds4::fitq
