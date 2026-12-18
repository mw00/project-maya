// Project Maya - qwen4moe
//
// q4_dev_tiers.cpp - the memory side of the GPU backend: the device budget, the KV pages' place, the routed experts'
// hot order and their RAM and drive tiers (see q4_dev_tiers.h).

#include "q4_dev_tiers.h"
#include "q4_dev_step.h"

#include "cpu/q4_cpu.h"
#include "q4_threads.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <thread>
#if defined(__linux__)
#    include <sys/mman.h>
#endif
#if defined(_WIN32)
#    include <malloc.h>
#endif

#if defined(__linux__)
#    include <sys/syscall.h>
#    include <unistd.h>
#endif
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#    include <immintrin.h>
#endif

namespace {

using q4::error;

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
static bool bf16_avx2_fma_ok() {
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return ok;
}

__attribute__((target("avx2,fma"))) static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo        = _mm_add_ps(lo, hi);
    __m128 sh = _mm_movehdup_ps(lo);
    lo        = _mm_add_ps(lo, sh);
    sh        = _mm_movehl_ps(sh, lo);
    lo        = _mm_add_ss(lo, sh);
    return _mm_cvtss_f32(lo);
}

__attribute__((target("avx2,fma"))) static inline __m256 load_bf16x8(const uint8_t * p) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *) p)), 16));
}

// 4 rows x 1 token AVX2+FMA BF16 GEMV: loads x once per 4 weight rows, 4 independent FMA accumulators
__attribute__((target("avx2,fma"))) static void bf16_gemv_4x1_avx2(const uint8_t * w, size_t rb, int64_t nr,
                                                                   const float * x, int64_t n, float * y) {
    int64_t r = 0;
    for (; r + 4 <= nr; r += 4) {
        const uint8_t * w0 = w + (size_t) (r + 0) * rb;
        const uint8_t * w1 = w + (size_t) (r + 1) * rb;
        const uint8_t * w2 = w + (size_t) (r + 2) * rb;
        const uint8_t * w3 = w + (size_t) (r + 3) * rb;
        __m256          c0 = _mm256_setzero_ps(), c1 = c0, c2 = c0, c3 = c0;
        int64_t         i  = 0;
        for (; i + 8 <= n; i += 8) {
            if ((i & 31) == 0 && i + 64 < n) {
                _mm_prefetch(reinterpret_cast<const char *>(w0 + 2 * i + 128), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(w1 + 2 * i + 128), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(w2 + 2 * i + 128), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(w3 + 2 * i + 128), _MM_HINT_T0);
            }
            const __m256 vx = _mm256_loadu_ps(x + i);
            c0              = _mm256_fmadd_ps(load_bf16x8(w0 + 2 * i), vx, c0);
            c1              = _mm256_fmadd_ps(load_bf16x8(w1 + 2 * i), vx, c1);
            c2              = _mm256_fmadd_ps(load_bf16x8(w2 + 2 * i), vx, c2);
            c3              = _mm256_fmadd_ps(load_bf16x8(w3 + 2 * i), vx, c3);
        }
        float s0 = hsum256_ps(c0), s1 = hsum256_ps(c1), s2 = hsum256_ps(c2), s3 = hsum256_ps(c3);
        for (; i < n; ++i) {
            auto bf = [](const uint8_t * p) {
                uint16_t u;
                std::memcpy(&u, p, 2);
                uint32_t v = (uint32_t) u << 16;
                float    f;
                std::memcpy(&f, &v, 4);
                return f;
            };
            const float xv = x[i];
            s0 += bf(w0 + 2 * i) * xv;
            s1 += bf(w1 + 2 * i) * xv;
            s2 += bf(w2 + 2 * i) * xv;
            s3 += bf(w3 + 2 * i) * xv;
        }
        y[r + 0] = s0;
        y[r + 1] = s1;
        y[r + 2] = s2;
        y[r + 3] = s3;
    }
    for (; r < nr; ++r) {
        const uint8_t * wr = w + (size_t) r * rb;
        __m256          c0 = _mm256_setzero_ps(), c1 = c0;
        int64_t         i  = 0;
        for (; i + 16 <= n; i += 16) {
            c0 = _mm256_fmadd_ps(load_bf16x8(wr + 2 * i), _mm256_loadu_ps(x + i), c0);
            c1 = _mm256_fmadd_ps(load_bf16x8(wr + 2 * (i + 8)), _mm256_loadu_ps(x + i + 8), c1);
        }
        float s = hsum256_ps(_mm256_add_ps(c0, c1));
        for (; i + 8 <= n; i += 8) {
            s += hsum256_ps(_mm256_mul_ps(load_bf16x8(wr + 2 * i), _mm256_loadu_ps(x + i)));
        }
        for (; i < n; ++i) {
            uint16_t u;
            std::memcpy(&u, wr + 2 * i, 2);
            uint32_t v = (uint32_t) u << 16;
            float    f;
            std::memcpy(&f, &v, 4);
            s += f * x[i];
        }
        y[r] = s;
    }
}

// Fused 4 gate + 4 up rows x 1 token AVX2+FMA BF16 GEMV + SiLU: loads x once for 8 rows, 8 independent FMA chains
__attribute__((target("avx2,fma"))) static void bf16_gate_up_silu_4x1_avx2(const uint8_t * wg, size_t rbg,
                                                                           const uint8_t * wu, size_t rbu, int64_t nr,
                                                                           const float * x, int64_t n, float * y) {
    int64_t r = 0;
    for (; r + 4 <= nr; r += 4) {
        const uint8_t * g0 = wg + (size_t) (r + 0) * rbg;
        const uint8_t * g1 = wg + (size_t) (r + 1) * rbg;
        const uint8_t * g2 = wg + (size_t) (r + 2) * rbg;
        const uint8_t * g3 = wg + (size_t) (r + 3) * rbg;
        const uint8_t * u0 = wu + (size_t) (r + 0) * rbu;
        const uint8_t * u1 = wu + (size_t) (r + 1) * rbu;
        const uint8_t * u2 = wu + (size_t) (r + 2) * rbu;
        const uint8_t * u3 = wu + (size_t) (r + 3) * rbu;
        __m256          cg0 = _mm256_setzero_ps(), cg1 = cg0, cg2 = cg0, cg3 = cg0;
        __m256          cu0 = cg0, cu1 = cg0, cu2 = cg0, cu3 = cg0;
        int64_t         i = 0;
        for (; i + 8 <= n; i += 8) {
            if ((i & 31) == 0 && i + 64 < n) {
                _mm_prefetch(reinterpret_cast<const char *>(g0 + 2 * i + 128), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(g1 + 2 * i + 128), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(g2 + 2 * i + 128), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(g3 + 2 * i + 128), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(u0 + 2 * i + 128), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(u1 + 2 * i + 128), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(u2 + 2 * i + 128), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(u3 + 2 * i + 128), _MM_HINT_T0);
            }
            const __m256 vx = _mm256_loadu_ps(x + i);
            cg0             = _mm256_fmadd_ps(load_bf16x8(g0 + 2 * i), vx, cg0);
            cg1             = _mm256_fmadd_ps(load_bf16x8(g1 + 2 * i), vx, cg1);
            cg2             = _mm256_fmadd_ps(load_bf16x8(g2 + 2 * i), vx, cg2);
            cg3             = _mm256_fmadd_ps(load_bf16x8(g3 + 2 * i), vx, cg3);
            cu0             = _mm256_fmadd_ps(load_bf16x8(u0 + 2 * i), vx, cu0);
            cu1             = _mm256_fmadd_ps(load_bf16x8(u1 + 2 * i), vx, cu1);
            cu2             = _mm256_fmadd_ps(load_bf16x8(u2 + 2 * i), vx, cu2);
            cu3             = _mm256_fmadd_ps(load_bf16x8(u3 + 2 * i), vx, cu3);
        }
        float sg[4] = {hsum256_ps(cg0), hsum256_ps(cg1), hsum256_ps(cg2), hsum256_ps(cg3)};
        float su[4] = {hsum256_ps(cu0), hsum256_ps(cu1), hsum256_ps(cu2), hsum256_ps(cu3)};
        for (; i < n; ++i) {
            auto bf = [](const uint8_t * p) {
                uint16_t u;
                std::memcpy(&u, p, 2);
                uint32_t v = (uint32_t) u << 16;
                float    f;
                std::memcpy(&f, &v, 4);
                return f;
            };
            const float xv = x[i];
            sg[0] += bf(g0 + 2 * i) * xv; sg[1] += bf(g1 + 2 * i) * xv;
            sg[2] += bf(g2 + 2 * i) * xv; sg[3] += bf(g3 + 2 * i) * xv;
            su[0] += bf(u0 + 2 * i) * xv; su[1] += bf(u1 + 2 * i) * xv;
            su[2] += bf(u2 + 2 * i) * xv; su[3] += bf(u3 + 2 * i) * xv;
        }
        for (int k = 0; k < 4; ++k) {
            y[r + k] = (sg[k] / (1.0f + std::exp(-sg[k]))) * su[k];
        }
    }
    if (r < nr) {
        float gtmp[4], utmp[4];
        const int64_t rem = nr - r;
        bf16_gemv_4x1_avx2(wg + (size_t) r * rbg, rbg, rem, x, n, gtmp);
        bf16_gemv_4x1_avx2(wu + (size_t) r * rbu, rbu, rem, x, n, utmp);
        for (int64_t k = 0; k < rem; ++k) {
            y[r + k] = (gtmp[k] / (1.0f + std::exp(-gtmp[k]))) * utmp[k];
        }
    }
}

// 8 rows x 1 token AVX2+FMA BF16 GEMV: loads x once per 8 weight rows, 8 independent FMA accumulators
__attribute__((target("avx2,fma"))) static void bf16_gemv_8x1_avx2(const uint8_t * w, size_t rb, int64_t nr,
                                                                   const float * x, int64_t n, float * y) {
    int64_t r = 0;
    for (; r + 8 <= nr; r += 8) {
        const uint8_t * w0 = w + (size_t) (r + 0) * rb;
        const uint8_t * w1 = w + (size_t) (r + 1) * rb;
        const uint8_t * w2 = w + (size_t) (r + 2) * rb;
        const uint8_t * w3 = w + (size_t) (r + 3) * rb;
        const uint8_t * w4 = w + (size_t) (r + 4) * rb;
        const uint8_t * w5 = w + (size_t) (r + 5) * rb;
        const uint8_t * w6 = w + (size_t) (r + 6) * rb;
        const uint8_t * w7 = w + (size_t) (r + 7) * rb;
        __m256          c0 = _mm256_setzero_ps(), c1 = c0, c2 = c0, c3 = c0;
        __m256          c4 = c0, c5 = c0, c6 = c0, c7 = c0;
        int64_t         i = 0;
        for (; i + 8 <= n; i += 8) {
            if ((i & 31) == 0 && i + 64 < n) {
                _mm_prefetch(reinterpret_cast<const char *>(w0 + 2 * i + 128), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(w1 + 2 * i + 128), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(w2 + 2 * i + 128), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(w3 + 2 * i + 128), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(w4 + 2 * i + 128), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(w5 + 2 * i + 128), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(w6 + 2 * i + 128), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char *>(w7 + 2 * i + 128), _MM_HINT_T0);
            }
            const __m256 vx = _mm256_loadu_ps(x + i);
            c0              = _mm256_fmadd_ps(load_bf16x8(w0 + 2 * i), vx, c0);
            c1              = _mm256_fmadd_ps(load_bf16x8(w1 + 2 * i), vx, c1);
            c2              = _mm256_fmadd_ps(load_bf16x8(w2 + 2 * i), vx, c2);
            c3              = _mm256_fmadd_ps(load_bf16x8(w3 + 2 * i), vx, c3);
            c4              = _mm256_fmadd_ps(load_bf16x8(w4 + 2 * i), vx, c4);
            c5              = _mm256_fmadd_ps(load_bf16x8(w5 + 2 * i), vx, c5);
            c6              = _mm256_fmadd_ps(load_bf16x8(w6 + 2 * i), vx, c6);
            c7              = _mm256_fmadd_ps(load_bf16x8(w7 + 2 * i), vx, c7);
        }
        float s[8] = {hsum256_ps(c0), hsum256_ps(c1), hsum256_ps(c2), hsum256_ps(c3),
                      hsum256_ps(c4), hsum256_ps(c5), hsum256_ps(c6), hsum256_ps(c7)};
        for (; i < n; ++i) {
            auto bf = [](const uint8_t * p) {
                uint16_t u;
                std::memcpy(&u, p, 2);
                uint32_t v = (uint32_t) u << 16;
                float    f;
                std::memcpy(&f, &v, 4);
                return f;
            };
            const float xv = x[i];
            s[0] += bf(w0 + 2 * i) * xv; s[1] += bf(w1 + 2 * i) * xv;
            s[2] += bf(w2 + 2 * i) * xv; s[3] += bf(w3 + 2 * i) * xv;
            s[4] += bf(w4 + 2 * i) * xv; s[5] += bf(w5 + 2 * i) * xv;
            s[6] += bf(w6 + 2 * i) * xv; s[7] += bf(w7 + 2 * i) * xv;
        }
        for (int k = 0; k < 8; ++k) {
            y[r + k] = s[k];
        }
    }
    if (r < nr) {
        bf16_gemv_4x1_avx2(w + (size_t) r * rb, rb, nr - r, x, n, y + r);
    }
}

// 4 rows x up to 4 tokens AVX2+FMA BF16 GEMM (handles m = 2, 3, 4+ directly without falling back to 1-tok dot!)
__attribute__((target("avx2,fma"))) static void bf16_gemm_avx2(const uint8_t * w, size_t rb, int64_t nr,
                                                               const q4::cpu::act_row * a, int64_t nt, int64_t n,
                                                               float * y, int64_t ys) {
    int64_t t = 0;
    for (; t + 4 <= nt; t += 4) {
        const float * x0 = a[t + 0].x;
        const float * x1 = a[t + 1].x;
        const float * x2 = a[t + 2].x;
        const float * x3 = a[t + 3].x;
        int64_t       r  = 0;
        for (; r + 2 <= nr; r += 2) {
            const uint8_t * w0  = w + (size_t) (r + 0) * rb;
            const uint8_t * w1  = w + (size_t) (r + 1) * rb;
            __m256          a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00, a03 = a00;
            __m256          a10 = a00, a11 = a00, a12 = a00, a13 = a00;
            int64_t         i   = 0;
            for (; i + 8 <= n; i += 8) {
                const __m256 vw0 = load_bf16x8(w0 + 2 * i);
                const __m256 vw1 = load_bf16x8(w1 + 2 * i);
                const __m256 vx0 = _mm256_loadu_ps(x0 + i);
                const __m256 vx1 = _mm256_loadu_ps(x1 + i);
                const __m256 vx2 = _mm256_loadu_ps(x2 + i);
                const __m256 vx3 = _mm256_loadu_ps(x3 + i);
                a00              = _mm256_fmadd_ps(vw0, vx0, a00);
                a01              = _mm256_fmadd_ps(vw0, vx1, a01);
                a02              = _mm256_fmadd_ps(vw0, vx2, a02);
                a03              = _mm256_fmadd_ps(vw0, vx3, a03);
                a10              = _mm256_fmadd_ps(vw1, vx0, a10);
                a11              = _mm256_fmadd_ps(vw1, vx1, a11);
                a12              = _mm256_fmadd_ps(vw1, vx2, a12);
                a13              = _mm256_fmadd_ps(vw1, vx3, a13);
            }
            y[(t + 0) * ys + r + 0] = hsum256_ps(a00);
            y[(t + 1) * ys + r + 0] = hsum256_ps(a01);
            y[(t + 2) * ys + r + 0] = hsum256_ps(a02);
            y[(t + 3) * ys + r + 0] = hsum256_ps(a03);
            y[(t + 0) * ys + r + 1] = hsum256_ps(a10);
            y[(t + 1) * ys + r + 1] = hsum256_ps(a11);
            y[(t + 2) * ys + r + 1] = hsum256_ps(a12);
            y[(t + 3) * ys + r + 1] = hsum256_ps(a13);
        }
        for (; r < nr; ++r) {
            const uint8_t * w0  = w + (size_t) r * rb;
            __m256          a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00, a03 = a00;
            for (int64_t i = 0; i + 8 <= n; i += 8) {
                const __m256 vw0 = load_bf16x8(w0 + 2 * i);
                a00              = _mm256_fmadd_ps(vw0, _mm256_loadu_ps(x0 + i), a00);
                a01              = _mm256_fmadd_ps(vw0, _mm256_loadu_ps(x1 + i), a01);
                a02              = _mm256_fmadd_ps(vw0, _mm256_loadu_ps(x2 + i), a02);
                a03              = _mm256_fmadd_ps(vw0, _mm256_loadu_ps(x3 + i), a03);
            }
            y[(t + 0) * ys + r] = hsum256_ps(a00);
            y[(t + 1) * ys + r] = hsum256_ps(a01);
            y[(t + 2) * ys + r] = hsum256_ps(a02);
            y[(t + 3) * ys + r] = hsum256_ps(a03);
        }
    }
    const int64_t rem = nt - t;
    if (rem == 3) {
        const float * x0 = a[t + 0].x;
        const float * x1 = a[t + 1].x;
        const float * x2 = a[t + 2].x;
        int64_t       r  = 0;
        for (; r + 2 <= nr; r += 2) {
            const uint8_t * w0  = w + (size_t) (r + 0) * rb;
            const uint8_t * w1  = w + (size_t) (r + 1) * rb;
            __m256          a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00;
            __m256          a10 = a00, a11 = a00, a12 = a00;
            for (int64_t i = 0; i + 8 <= n; i += 8) {
                const __m256 vw0 = load_bf16x8(w0 + 2 * i);
                const __m256 vw1 = load_bf16x8(w1 + 2 * i);
                const __m256 vx0 = _mm256_loadu_ps(x0 + i);
                const __m256 vx1 = _mm256_loadu_ps(x1 + i);
                const __m256 vx2 = _mm256_loadu_ps(x2 + i);
                a00              = _mm256_fmadd_ps(vw0, vx0, a00);
                a01              = _mm256_fmadd_ps(vw0, vx1, a01);
                a02              = _mm256_fmadd_ps(vw0, vx2, a02);
                a10              = _mm256_fmadd_ps(vw1, vx0, a10);
                a11              = _mm256_fmadd_ps(vw1, vx1, a11);
                a12              = _mm256_fmadd_ps(vw1, vx2, a12);
            }
            y[(t + 0) * ys + r + 0] = hsum256_ps(a00);
            y[(t + 1) * ys + r + 0] = hsum256_ps(a01);
            y[(t + 2) * ys + r + 0] = hsum256_ps(a02);
            y[(t + 0) * ys + r + 1] = hsum256_ps(a10);
            y[(t + 1) * ys + r + 1] = hsum256_ps(a11);
            y[(t + 2) * ys + r + 1] = hsum256_ps(a12);
        }
        for (; r < nr; ++r) {
            const uint8_t * w0  = w + (size_t) r * rb;
            __m256          a00 = _mm256_setzero_ps(), a01 = a00, a02 = a00;
            for (int64_t i = 0; i + 8 <= n; i += 8) {
                const __m256 vw0 = load_bf16x8(w0 + 2 * i);
                a00              = _mm256_fmadd_ps(vw0, _mm256_loadu_ps(x0 + i), a00);
                a01              = _mm256_fmadd_ps(vw0, _mm256_loadu_ps(x1 + i), a01);
                a02              = _mm256_fmadd_ps(vw0, _mm256_loadu_ps(x2 + i), a02);
            }
            y[(t + 0) * ys + r] = hsum256_ps(a00);
            y[(t + 1) * ys + r] = hsum256_ps(a01);
            y[(t + 2) * ys + r] = hsum256_ps(a02);
        }
    } else if (rem == 2) {
        const float * x0 = a[t + 0].x;
        const float * x1 = a[t + 1].x;
        int64_t       r  = 0;
        for (; r + 4 <= nr; r += 4) {
            const uint8_t * w0  = w + (size_t) (r + 0) * rb;
            const uint8_t * w1  = w + (size_t) (r + 1) * rb;
            const uint8_t * w2  = w + (size_t) (r + 2) * rb;
            const uint8_t * w3  = w + (size_t) (r + 3) * rb;
            __m256          a00 = _mm256_setzero_ps(), a01 = a00;
            __m256          a10 = a00, a11 = a00;
            __m256          a20 = a00, a21 = a00;
            __m256          a30 = a00, a31 = a00;
            for (int64_t i = 0; i + 8 <= n; i += 8) {
                const __m256 vx0 = _mm256_loadu_ps(x0 + i);
                const __m256 vx1 = _mm256_loadu_ps(x1 + i);
                const __m256 vw0 = load_bf16x8(w0 + 2 * i);
                const __m256 vw1 = load_bf16x8(w1 + 2 * i);
                const __m256 vw2 = load_bf16x8(w2 + 2 * i);
                const __m256 vw3 = load_bf16x8(w3 + 2 * i);
                a00              = _mm256_fmadd_ps(vw0, vx0, a00);
                a01              = _mm256_fmadd_ps(vw0, vx1, a01);
                a10              = _mm256_fmadd_ps(vw1, vx0, a10);
                a11              = _mm256_fmadd_ps(vw1, vx1, a11);
                a20              = _mm256_fmadd_ps(vw2, vx0, a20);
                a21              = _mm256_fmadd_ps(vw2, vx1, a21);
                a30              = _mm256_fmadd_ps(vw3, vx0, a30);
                a31              = _mm256_fmadd_ps(vw3, vx1, a31);
            }
            y[(t + 0) * ys + r + 0] = hsum256_ps(a00);
            y[(t + 1) * ys + r + 0] = hsum256_ps(a01);
            y[(t + 0) * ys + r + 1] = hsum256_ps(a10);
            y[(t + 1) * ys + r + 1] = hsum256_ps(a11);
            y[(t + 0) * ys + r + 2] = hsum256_ps(a20);
            y[(t + 1) * ys + r + 2] = hsum256_ps(a21);
            y[(t + 0) * ys + r + 3] = hsum256_ps(a30);
            y[(t + 1) * ys + r + 3] = hsum256_ps(a31);
        }
        for (; r < nr; ++r) {
            const uint8_t * w0  = w + (size_t) r * rb;
            __m256          a00 = _mm256_setzero_ps(), a01 = a00;
            for (int64_t i = 0; i + 8 <= n; i += 8) {
                const __m256 vw0 = load_bf16x8(w0 + 2 * i);
                a00              = _mm256_fmadd_ps(vw0, _mm256_loadu_ps(x0 + i), a00);
                a01              = _mm256_fmadd_ps(vw0, _mm256_loadu_ps(x1 + i), a01);
            }
            y[(t + 0) * ys + r] = hsum256_ps(a00);
            y[(t + 1) * ys + r] = hsum256_ps(a01);
        }
    } else if (rem == 1) {
        bf16_gemv_4x1_avx2(w, rb, nr, a[t].x, n, y + t * ys);
    }
}
#endif

constexpr uint64_t k_al    = 256;           // the plan's alignment (q4_dev_weights.cpp)
constexpr uint64_t k_chunk = 1ull << 30;    // pinned chunks of the RAM tier and the ring, at most
constexpr uint64_t k_gib   = 1ull << 30;

// On WSL2 (mi.wsl == 2), /dev/dxg caps page-locked GPU host memory at ~896 MiB (q4::os::wsl_pin_cap), even when the VM
// has tens of GiB of normal RAM. Plain unpinned RAM budget mirrors q4::os::pin_budget_for without the wsl_pin_cap clamp.
uint64_t wsl2_host_ram_budget(const q4::os::memory_info & mi) {
    if (mi.ram_total == 0) {
        return 0;
    }
    const uint64_t total    = mi.cgroup_limit > 0 ? std::min(mi.ram_total, mi.cgroup_limit) : mi.ram_total;
    const uint64_t headroom = std::max<uint64_t>(4 * k_gib, total / 8);
    const uint64_t avail    = q4::os::usable_ram(mi);
    uint64_t       v        = avail > headroom ? avail - headroom : 0;
    if (mi.commit.known && mi.commit.enforced) {
        const uint64_t room = mi.commit.available > q4::os::default_commit_headroom
                                  ? mi.commit.available - q4::os::default_commit_headroom
                                  : 0;
        if (room < v) {
            v = room;
        }
    }
    return v - v % (1ull << 20);
}

uint64_t rup(uint64_t n, uint64_t a) {
    return (n + a - 1) / a * a;
}

uint64_t sub0(uint64_t a, uint64_t b) {
    return a > b ? a - b : 0;
}

std::string mib(uint64_t b) {
    return std::to_string((b + (1u << 19)) >> 20) + " MiB";
}

int env_int(const char * name, int lo, int hi, int def) {
    const char * v = std::getenv(name);
    if (v == nullptr || *v == 0) {
        return def;
    }
    char *     end = nullptr;
    const long x   = std::strtol(v, &end, 10);
    if (end == v || *end != 0 || x < lo || x > hi) {
        throw error(std::string(name) + "=" + v + ": a whole number from " + std::to_string(lo) + " to " +
                    std::to_string(hi) + " is expected");
    }
    return (int) x;
}

// copies (dst, src, n) with up to `threads` threads
struct copy_job {
    uint8_t *       dst;
    const uint8_t * src;
    uint64_t        n;
};

void drop_src_cache(const uint8_t * src, uint64_t n) {
#if defined(__linux__)
    // Release clean file-backed mmap pages of experts copied into pinned RAM so Linux does not hold two copies
    // of 10+ GiB of weights simultaneously and push host services into swap.
    const uintptr_t p0 = ((uintptr_t) src + 4095u) & ~(uintptr_t) 4095u;
    const uintptr_t p1 = ((uintptr_t) src + (uintptr_t) n) & ~(uintptr_t) 4095u;
    if (p1 > p0) {
        (void) ::madvise(reinterpret_cast<void *>(p0), (size_t) (p1 - p0), MADV_DONTNEED);
#    ifdef MADV_PAGEOUT
        (void) ::madvise(reinterpret_cast<void *>(p0), (size_t) (p1 - p0), MADV_PAGEOUT);
#    endif
    }
#else
    (void) src;
    (void) n;
#endif
}

void run_copies(const std::vector<copy_job> & jobs, int threads, bool drop_mmap) {
    uint64_t total = 0;
    for (const copy_job & j : jobs) {
        total += j.n;
    }
    const int nt = (int) std::min<uint64_t>((uint64_t) std::max(threads, 1), std::max<uint64_t>(total >> 23, 1));
    if (nt <= 1 || jobs.size() < 2) {
        for (const copy_job & j : jobs) {
            std::memcpy(j.dst, j.src, (size_t) j.n);
            if (drop_mmap) {
                drop_src_cache(j.src, j.n);
            }
        }
        return;
    }
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t) {
        th.emplace_back([&jobs, t, nt, drop_mmap]() {
            for (size_t i = (size_t) t; i < jobs.size(); i += (size_t) nt) {
                std::memcpy(jobs[i].dst, jobs[i].src, (size_t) jobs[i].n);
                if (drop_mmap) {
                    drop_src_cache(jobs[i].src, jobs[i].n);
                }
            }
        });
    }
    for (std::thread & x : th) {
        x.join();
    }
}

// pinned bytes of the drive tier's ring for plan q (one device), were every expert it leaves outside VRAM read from
// the drive: as many slots as the most such experts of a layer (at most t_cap * k; t_cap 0: no bound), each one expert
// of every expert tensor of the layer (q4_expert_tiers' slot)
uint64_t ring_bound(const q4::hparams & hp, const q4w_plan & q, int64_t t_cap) {
    int64_t k_max = 1;
    for (uint32_t k : hp.n_expert_used) {
        k_max = std::max<int64_t>(k_max, k);
    }
    std::vector<uint64_t> lb(q.n_planned, 0);
    for (const q4w_tensor & t : q.tensors) {
        if (t.experts && t.kind == q4w_kind::raw && t.layer >= 0 && (uint32_t) t.layer < q.n_planned) {
            lb[(size_t) t.layer] += rup(t.max_expert_bytes(), k_al);
        }
    }
    int64_t  n_max = 0;
    uint64_t b_max = 0;
    for (uint32_t il = 0; il < q.n_planned && il < q.host.layers.size(); ++il) {
        int64_t n = 0;
        for (q4w_tier t : q.host.layers[il].expert_tier) {
            n += t != q4w_tier::vram ? 1 : 0;
        }
        if (n > 0) {
            n_max = std::max(n_max, n);
            b_max = std::max(b_max, lb[il]);
        }
    }
    if (t_cap > 0) {
        n_max = std::min(n_max, t_cap * k_max);
    }
    return (uint64_t) n_max * b_max;
}

}  // namespace

q4_mem_knobs q4_mem_knobs_env() {
    q4_mem_knobs k;
    if (const char * v = std::getenv("MAYA_Q4_GPU_VRAM_MIB"); v != nullptr && *v != 0) {
        std::string sv(v);
        size_t      at = 0;
        while (at <= sv.size()) {
            const size_t      comma = sv.find(',', at);
            const std::string one   = sv.substr(at, comma == std::string::npos ? std::string::npos : comma - at);
            char *            end   = nullptr;
            const long        x     = std::strtol(one.c_str(), &end, 10);
            if (one.empty() || end != one.c_str() + one.size() || x < 1 || x > (1 << 30)) {
                throw error(std::string("MAYA_Q4_GPU_VRAM_MIB=") + v +
                            ": a whole number (or comma-separated list) from 1 to " + std::to_string(1 << 30) +
                            " is expected");
            }
            k.vram_caps.push_back((uint64_t) x << 20);
            if (comma == std::string::npos) {
                break;
            }
            at = comma + 1;
        }
        if (k.vram_caps.size() == 1) {
            k.vram_cap = k.vram_caps[0];
            k.vram_caps.clear();
        } else if (!k.vram_caps.empty()) {
            k.vram_cap = k.vram_caps[0];
        }
    }
    k.experts_vram_pct = env_int("MAYA_Q4_GPU_EXPERTS_VRAM", 0, 100, -1);
    k.experts_ram_pct  = env_int("MAYA_Q4_GPU_EXPERTS_RAM", 0, 100, -1);
    k.kv_ram           = env_int("MAYA_Q4_GPU_KV_RAM", 0, 1, -1);
    k.kv_vram_ctx      = env_int("MAYA_Q4_GPU_KV_VRAM_CTX", 0, 1048576, -1);
    k.mtp_vram         = env_int("MAYA_Q4_GPU_MTP_VRAM", 0, 1, -1);
    k.drop_mmap        = env_int("MAYA_Q4_GPU_DROP_MMAP", 0, 1, -1);
    k.expert_tables    = env_int("MAYA_Q4_GPU_EXPERT_TABLES", 0, 1, 0) == 1;
    k.prefill_lend_pct = env_int("MAYA_PREFILL_LEND_PCT", 0, 100, 100);
    k.cpu_ram_experts  = env_int("MAYA_Q4_CPU_RAM_EXPERTS", 0, 1, -1);
    if (const char * p = std::getenv("MAYA_Q4_EXPERT_PROFILE")) {
        k.profile = p;
    }
    if (const char * p = std::getenv("MAYA_Q4_EXPERT_PROFILE_OUT")) {
        k.profile_out = p;
    }
    return k;
}

uint64_t q4_dev_usable(const q4_dev_info & di, uint64_t vram_reserve, const q4::os::memory_info & mi,
                       uint64_t vram_cap) {
    uint64_t u = 0;
    if (di.integrated) {  // the device's memory is the host's: leave the system max(8 GiB, 8 % of RAM), and the
                          // reserve the user asked for
        const uint64_t keep = std::max<uint64_t>(8 * k_gib, mi.ram_total / 100 * 8);
        u = std::min<uint64_t>(sub0(di.mem_free, vram_reserve), sub0(q4::os::usable_ram(mi), keep));
    } else {
        u = sub0(di.mem_free, vram_reserve);
    }
    return vram_cap > 0 ? std::min(u, vram_cap) : u;
}

uint64_t q4_estimate_model_vram(const q4::model & m, int64_t n_ctx, int32_t n_seq_max, const std::string & kv_type,
                                bool mtp) {
    const q4::hparams & hp = m.hp();
    q4w_options         wo;
    wo.mtp              = mtp;
    wo.embd             = 0;
    wo.ram_experts      = UINT64_MAX;
    const q4w_plan p    = q4w_make_plan(m, wo);
    uint64_t       w_b  = 0;
    for (uint64_t x : p.dev_bytes) {
        w_b += x;
    }
    uint32_t kvt = q4::T_F16;
    if (kv_type == "q8") {
        kvt = q4::T_Q8_0;
    } else if (kv_type == "f32") {
        kvt = q4::T_F32;
    }
    const q4_kv_layout kl = q4_plan_kv(hp, 0, (int32_t) hp.n_layer, mtp, kvt);
    const int64_t      pc = kl.page_cells > 0 ? kl.page_cells : 256;
    const int64_t      pg = (std::max<int64_t>(n_ctx, 1) + pc - 1) / pc;
    const uint64_t     kv = kl.page_bytes * (uint64_t) std::max<int32_t>(n_seq_max, 1) * (uint64_t) pg;
    // Per-model state, QSA indexer keys, verify window, and Tc=2048 prefill scratch margin (~3.5 GiB + kraw).
    uint64_t n_qsa = 0;
    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        if (!hp.is_recr[il] && hp.is_qsa(il)) {
            ++n_qsa;
        }
    }
    const uint64_t kraw_b =
        n_qsa * (uint64_t) std::max<int64_t>(n_ctx, 0) * (uint64_t) hp.indexer_head_size * 2ull *
        (uint64_t) std::max<int32_t>(n_seq_max, 1);
    const uint64_t margin = (3584ull << 20) + kraw_b;
    return w_b + kv + margin;
}

std::vector<int> q4_auto_select_devices(const std::vector<q4_dev_info> & probed, uint64_t need_bytes,
                                        uint64_t vram_reserve) {
    if (probed.size() <= 1) {
        return {0};
    }
    uint64_t max_disc = 0;
    for (const q4_dev_info & d : probed) {
        if (!d.integrated && d.mem_total > max_disc) {
            max_disc = d.mem_total;
        }
    }
    auto dev_mem = [&](const q4_dev_info & d) -> uint64_t {
        const uint64_t base = d.mem_free > 0 ? d.mem_free : d.mem_total;
        return sub0(base, vram_reserve);
    };
    const uint64_t min_peer = std::max<uint64_t>(4ull << 30, max_disc / 4);
    std::vector<int> cands;
    for (size_t i = 0; i < probed.size(); ++i) {
        const q4_dev_info & d = probed[i];
        const int           id = d.index >= 0 ? d.index : (int) i;
        if (max_disc >= (4ull << 30)) {
            if (d.integrated) {
                continue;
            }
            if (d.mem_total < min_peer) {
                continue;
            }
        }
        if (d.backend == "cuda" && d.cc > 0 && d.cc < 60) {
            continue;
        }
        cands.push_back(id);
    }
    if (cands.empty()) {
        return {0};
    }
    auto find_dev = [&](int id) -> const q4_dev_info * {
        for (size_t i = 0; i < probed.size(); ++i) {
            const int pid = probed[i].index >= 0 ? probed[i].index : (int) i;
            if (pid == id) {
                return &probed[i];
            }
        }
        return nullptr;
    };
    // Keep single-GPU unchanged whenever the primary candidate holds the full model + KV.
    if (const q4_dev_info * d0 = find_dev(cands[0]); d0 != nullptr && dev_mem(*d0) >= need_bytes) {
        return {cands[0]};
    }
    // Otherwise take the smallest prefix of compatible cards whose combined usable VRAM fits (allowing ~1 GiB
    // extra per additional card for per-device state/scratch/hop buffers), up to all compatible cards.
    std::vector<int> picked;
    uint64_t         cap = 0;
    for (int id : cands) {
        const q4_dev_info * d = find_dev(id);
        if (d == nullptr) {
            continue;
        }
        picked.push_back(id);
        const uint64_t m = dev_mem(*d);
        cap += (picked.size() == 1) ? m : sub0(m, 1ull << 30);
        if (cap >= need_bytes) {
            break;
        }
    }
    return picked.empty() ? std::vector<int>{0} : picked;
}

std::vector<uint32_t> q4_expert_hot_order(const std::string & path, uint32_t n_planned, uint32_t n_expert) {
    std::vector<uint32_t> order;
    if (path.empty() || n_expert == 0) {
        return order;
    }
    std::ifstream f(std::filesystem::u8path(path));
    std::string   magic;
    uint64_t      nl = 0, ne = 0;
    if (!f || !(f >> magic >> nl >> ne) || magic != "q4-expert-profile") {
        throw error("expert profile " + path + ": not a q4-expert-profile file");
    }
    // The file may hold more layers than this start plans (the MTP block's, written by a start that drafted) or
    // fewer (written without it): the planned ones are read, a layer the file does not have counts 0.
    if (ne != n_expert) {
        throw error("expert profile " + path + ": layers of " + std::to_string(ne) + " experts, the model has " +
                    std::to_string(n_expert));
    }
    std::vector<uint64_t> cnt((size_t) n_planned * n_expert, 0);
    uint64_t              il = 0, e = 0, c = 0;
    while (f >> il >> e >> c) {
        if (il >= nl || e >= n_expert) {
            throw error("expert profile " + path + ": layer " + std::to_string(il) + " expert " + std::to_string(e) +
                        " is out of range");
        }
        if (il < n_planned) {
            cnt[(size_t) (il * n_expert + e)] = c;
        }
    }
    if (!f.eof()) {
        throw error("expert profile " + path + ": a line is not <layer> <expert> <count>");
    }
    // index order (expert-major), then a stable sort by count
    for (uint32_t x = 0; x < n_expert; ++x) {
        for (uint32_t l = 0; l < n_planned; ++l) {
            order.push_back(l * n_expert + x);
        }
    }
    std::stable_sort(order.begin(), order.end(), [&cnt](uint32_t a, uint32_t b) { return cnt[a] > cnt[b]; });
    return order;
}

void q4_expert_profile_write(const std::string & path, uint32_t n_planned, uint32_t n_expert,
                             const std::vector<uint64_t> & counts, const std::vector<q4_profile_row> & more,
                             uint32_t n_layers) {
    namespace fs = std::filesystem;
    for (const q4_profile_row & r : more) {
        n_layers = std::max(n_layers, r.layer + 1);
    }
    std::ostringstream o;
    o << "q4-expert-profile " << std::max(n_planned, n_layers) << ' ' << n_expert << '\n';
    for (uint32_t il = 0; il < n_planned; ++il) {
        for (uint32_t e = 0; e < n_expert; ++e) {
            const size_t x = (size_t) il * n_expert + e;
            if (x < counts.size() && counts[x] > 0) {
                o << il << ' ' << e << ' ' << counts[x] << '\n';
            }
        }
    }
    for (const q4_profile_row & r : more) {
        if (r.layer >= n_planned && r.expert < n_expert && r.count > 0) {
            o << r.layer << ' ' << r.expert << ' ' << r.count << '\n';
        }
    }
    // Beside the file first, then in its place: a process stopped while it writes leaves the old profile whole.
    const fs::path dst = fs::u8path(path), tmp = fs::u8path(path + ".new");
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        f << o.str();
        f.flush();
        if (!f) {
            throw error("expert profile " + path + ": cannot write it");
        }
    }
    std::error_code ec;
    fs::rename(tmp, dst, ec);
    if (ec) {  // (a file system that does not rename over a file: written in place)
        std::error_code ec2;
        fs::remove(tmp, ec2);
        std::ofstream f(dst, std::ios::binary | std::ios::trunc);
        f << o.str();
        f.flush();
        if (!f) {
            throw error("expert profile " + path + ": cannot write it (" + ec.message() + ")");
        }
    }
}

q4_mem_split q4_mem_plan(const q4::model & m, q4w_options wo, const q4_dev_info & di, uint64_t vram_reserve,
                         uint64_t ram_experts_opt, const q4_mem_need & need, const q4_mem_knobs & k, q4w_plan & plan) {
    q4_mem_split              s;
    const q4::os::memory_info mi = q4::os::query_memory();
    s.usable                     = q4_dev_usable(di, vram_reserve, mi, k.vram_cap);
    s.pin_budget                 = q4::os::pin_budget_for(mi).bytes;
    // an integrated GPU's device memory is the host's: what the device side takes is not left to pin
    const auto pin_left = [&](uint64_t dev_takes) {
        return di.integrated ? sub0(s.pin_budget, dev_takes) : s.pin_budget;
    };

    // pass 1: every expert in VRAM; what the weights take besides the routed experts, and the experts as slots
    const bool is_pascal    = (di.backend == "cuda" && di.cc >= 60 && di.cc < 70);
    const bool is_wsl2_sycl = (mi.wsl == 2 && di.backend == "sycl");
    wo.pin_mtp_vram         = (k.mtp_vram >= 0) ? (k.mtp_vram == 1) : is_pascal;
    wo.drop_mmap            = (k.drop_mmap >= 0) ? (k.drop_mmap == 1) : (is_pascal || is_wsl2_sycl);
    wo.budget.clear();
    wo.ram_experts = UINT64_MAX;
    wo.hot.clear();
    wo.expert_tables = wo.expert_tables || k.expert_tables;
    q4w_plan p1    = q4w_make_plan(m, wo);
    uint64_t total = 0, whole = 0, slots = 0, exact = 0, tabs = 0;
    for (uint64_t x : p1.dev_bytes) {
        total += x;
    }
    for (const q4w_tensor & t : p1.tensors) {
        if (t.experts && t.kind == q4w_kind::raw) {
            const uint64_t ne = (uint64_t) t.t->ne[2];
            uint64_t       t_slots = 0, t_exact = 0;
            for (size_t x = 0; x < (size_t) ne; ++x) {
                const uint64_t sb = t.expert_size(x);
                t_exact += sb;
                t_slots += rup(sb, k_al);
            }
            whole += t.slots ? t_slots + rup(8 * ne, k_al) : rup(t.bytes, k_al);
            slots += t_slots;
            exact += t_exact;
            tabs += rup(8 * ne, k_al) + k_al;
        }
    }
    const uint64_t w_fixed = sub0(total, whole) + tabs;  // (`whole`: the expert tensors' part of `total`)
    const uint64_t w_all   = total;

    // the KV pages: MAYA_Q4_GPU_KV_VRAM_CTX=<N> keeps N positions' pages in VRAM and streams the rest from pinned RAM;
    // otherwise all pages in VRAM below 64K, or in RAM from 64K up when VRAM is short / MAYA_Q4_GPU_KV_RAM=1.
    const uint64_t room_kv = sub0(s.usable, need.fixed + need.kv);
    const uint32_t k_used  = m.hp().n_expert_used.empty() ? 1u : (uint32_t) m.hp().n_expert_used[0];
    uint64_t       kv_vram_bytes = need.kv;
    uint64_t       kv_ram_bytes  = 0;
    if (di.backend == "cuda" && di.cc >= 60 && di.cc < 70 && k.kv_vram_ctx >= 0 && need.kv > 0 &&
        need.kv_total_pages > 0 && need.kv_page_bytes > 0) {
        const int32_t want_pg = k.kv_vram_ctx == 0
                                    ? 0
                                    : (int32_t) std::min<int64_t>(
                                          need.kv_total_pages,
                                          ((int64_t) k.kv_vram_ctx + need.kv_page_cells - 1) / need.kv_page_cells);
        s.kv_vram_pages = want_pg;
        s.kv_ram_pages  = need.kv_total_pages - want_pg;
        s.kv_ram        = (s.kv_vram_pages == 0 && s.kv_ram_pages > 0);
        kv_vram_bytes   = (uint64_t) s.kv_vram_pages * need.kv_page_bytes;
        kv_ram_bytes    = (uint64_t) s.kv_ram_pages * need.kv_page_bytes;
        s.kraw_ram      = (s.kv_ram_pages > 0 && need.kraw > 0);
    } else {
        if (k.kv_ram >= 0) {
            s.kv_ram = k.kv_ram == 1 && need.kv > 0;
        } else {
            s.kv_ram = need.n_ctx >= 65536 && need.kv > 0 && room_kv < w_all &&
                       need.kv <= pin_left(need.fixed + std::min(sub0(s.usable, need.fixed), w_all)) / 2 &&
                       q4_kv_to_ram(need.kv, w_all - room_kv, s.usable < need.fixed + need.kv + w_fixed, need.n_seq,
                                    k_used, m.hp().n_expert, need.t_cap, need.chunk_reads);
        }
        s.kv_vram_pages = s.kv_ram ? 0 : need.kv_total_pages;
        s.kv_ram_pages  = s.kv_ram ? need.kv_total_pages : 0;
        kv_vram_bytes   = s.kv_ram ? 0 : need.kv;
        kv_ram_bytes    = s.kv_ram ? need.kv : 0;
        s.kraw_ram      = false;
    }
    const uint64_t pin_kv_bytes = kv_ram_bytes + (s.kraw_ram ? need.kraw : 0);
    const uint64_t dev_other    = sub0(need.fixed, s.kraw_ram ? need.kraw : 0) + kv_vram_bytes;
    if (s.usable < dev_other + w_fixed) {
        if (!di.integrated) {
            throw error("GPU backend: the device has " + mib(s.usable) + " for this backend; the state, scratch" +
                        std::string(kv_vram_bytes == 0 ? "" : " and KV pages") + " need " + mib(dev_other) +
                        " and the weights besides the routed experts " + mib(w_fixed) +
                        " (a shorter context, fewer parallel sequences or the q8 KV cache need less)");
        }
        // an APU's memory is the host's: below the system's share the run still takes what it needs
        s.notes.push_back("integrated GPU: the memory budget (" + mib(s.usable) +
                          ") is below what the backend needs (" +
                          mib(dev_other + w_fixed) + "); taking it from the system's share");
        s.usable = dev_other + w_fixed;
    }
    uint64_t budget = s.usable - dev_other;
    if (k.experts_vram_pct >= 0) {
        budget = std::min<uint64_t>(budget, w_fixed + slots / 100 * (uint64_t) k.experts_vram_pct +
                                                (slots % 100) * (uint64_t) k.experts_vram_pct / 100);
    }
    s.pin_budget = pin_left(dev_other + std::min(budget, w_all));
    s.notes.push_back(std::string("device memory for the backend: ") + mib(s.usable) +
                      (di.integrated ? " (integrated: min(GPU free - reserve, MemAvailable - max(8 GiB, 8 % of RAM)))"
                                     : " (free less the reserve)") +
                      (k.vram_cap > 0 ? ", capped by MAYA_Q4_GPU_VRAM_MIB" : ""));
    if (s.kv_vram_pages > 0 && s.kv_ram_pages > 0) {
        s.notes.push_back("KV pages hybrid: " + std::to_string(s.kv_vram_pages) + " in VRAM (" + mib(kv_vram_bytes) +
                          ", " + std::to_string((int64_t) s.kv_vram_pages * need.kv_page_cells) + " positions) + " +
                          std::to_string(s.kv_ram_pages) + " in RAM (" + mib(kv_ram_bytes) +
                          ", pinned, streamed by GPU)" +
                          (s.kraw_ram ? "; QSA raw keys in RAM (" + mib(need.kraw) + ")" : ""));
    } else if (s.kv_ram) {
        s.notes.push_back("KV pages in RAM: " + mib(need.kv) + " (pinned, read in place by the GPU)");
    }
    if (budget >= w_all && k.experts_vram_pct < 0) {  // every expert in VRAM
        s.budget      = UINT64_MAX;
        s.ram_experts = 0;
        plan          = std::move(p1);
        return s;
    }

    // pass 2: the experts in hot order within the budget; the RAM tier within the pin budget, less the drive tier's
    // ring when experts are left to the drive (q4_expert_tiers pins the ring before the RAM tier can be short of it)
    wo.hot = q4_expert_hot_order(k.profile, p1.n_planned, m.hp().n_expert);
    // Prioritize compact MTP layer experts (e.g. Q4_K_M MTP overlay <= 512 MiB) in VRAM so drafting runs 100% on GPU!
    if (p1.n_planned > m.hp().n_layer && wo.hot.size() == (size_t) p1.n_planned * m.hp().n_expert) {
        const uint32_t mtp_il = m.hp().n_layer;
        uint64_t       mtp_eb = 0;
        for (const q4w_tensor & t : p1.tensors) {
            if (t.experts && t.slots && t.layer == (int) mtp_il) {
                mtp_eb += t.bytes;
            }
        }
        if (mtp_eb > 0 && mtp_eb <= (512ULL << 20)) {
            const uint32_t        ne = m.hp().n_expert;
            std::vector<uint32_t> reordered;
            reordered.reserve(wo.hot.size());
            for (uint32_t e = 0; e < ne; ++e) {
                reordered.push_back(mtp_il * ne + e);
            }
            for (uint32_t x : wo.hot) {
                if (x / ne != mtp_il) {
                    reordered.push_back(x);
                }
            }
            wo.hot = std::move(reordered);
        }
    }
    p1     = q4w_plan();
    s.hot  = wo.hot;
    wo.budget.assign(1, budget);
    wo.ram_experts = UINT64_MAX;
    q4w_plan q     = q4w_make_plan(m, wo);  // every expert outside VRAM in RAM
    uint64_t o     = q.ram_bytes + q.file_bytes;
    const char * unp_env         = std::getenv("MAYA_Q4_WSL2_UNPIN");
    const bool   force_unpin     = (unp_env != nullptr && std::atoi(unp_env) != 0);
    const bool   wsl2_unpin_plan = (mi.wsl == 2 && (di.backend != "sycl" || force_unpin));
    if (wsl2_unpin_plan && o > 0) {
        // Reserve room in VRAM for the WSL2 device staging ring when the backend cannot pin host RAM beyond
        // wsl_pin_cap; SYCL Level Zero pins full host USM on WSL2 and reads it zero-copy at PCIe speed.
        const uint64_t rb = ring_bound(m.hp(), q, need.t_cap);
        const uint64_t rb_pad = rb + (24ull << 20);
        if (rb > 0 && budget > w_fixed + rb_pad + (64ull << 20)) {
            budget -= rb_pad;
            wo.budget.assign(1, budget);
            q = q4w_make_plan(m, wo);
            o = q.ram_bytes + q.file_bytes;
        }
    }
    uint64_t want = o;  // the RAM tier the options and knobs allow
    if (ram_experts_opt > 0) {
        want = std::min(want, ram_experts_opt);
    }
    if (k.experts_ram_pct >= 0) {
        want = std::min(want, o / 100 * (uint64_t) k.experts_ram_pct + (o % 100) * k.experts_ram_pct / 100);
    }
    uint64_t ram;
    if (mi.wsl == 2) {
        ram = sub0(wsl2_host_ram_budget(mi), pin_kv_bytes);
        ram = sub0(ram, ram / 16);
        if (std::min(ram, want) < o) {
            s.ring = ring_bound(m.hp(), q, need.t_cap);
            if (!wsl2_unpin_plan) {
                ram = sub0(ram, s.ring);
            }
        }
    } else {
        ram = sub0(s.pin_budget, pin_kv_bytes);
        ram = sub0(ram, ram / 16);  // the rest of the process's pinned memory
        if (std::min(ram, want) < o) {
            s.ring = ring_bound(m.hp(), q, need.t_cap);
            ram    = sub0(ram, s.ring);
        }
    }
    ram            = std::min(ram, want);
    wo.ram_experts = ram;
    plan           = q4w_make_plan(m, wo);
    s.budget       = budget;
    s.ram_experts  = ram;
    (void) exact;
    return s;
}

q4_mem_split_multi q4_mem_plan_multi(const q4::model & m, q4w_options wo, const std::vector<q4_dev_info> & dis,
                                     uint64_t vram_reserve, uint64_t ram_experts_opt,
                                     const std::vector<q4_mem_need> & needs, const q4_mem_knobs & k, q4w_plan & plan) {
    const int n_dev = (int) dis.size();
    if (n_dev < 1 || (int) needs.size() != n_dev) {
        throw error("q4_mem_plan_multi: device and memory-need counts do not match");
    }
    q4_mem_split_multi        s;
    const q4::os::memory_info mi = q4::os::query_memory();
    s.usable.resize((size_t) n_dev, 0);
    s.budget.assign((size_t) n_dev, UINT64_MAX);
    s.kv_ram.assign((size_t) n_dev, false);
    s.kv_vram_pages.assign((size_t) n_dev, 0);
    s.kv_ram_pages.assign((size_t) n_dev, 0);
    s.kraw_ram.assign((size_t) n_dev, false);
    s.pin_budget = q4::os::pin_budget_for(mi).bytes;
    bool any_integrated = false;
    for (int d = 0; d < n_dev; ++d) {
        s.usable[(size_t) d] = q4_dev_usable(dis[(size_t) d], vram_reserve, mi, k.cap_for(d));
        any_integrated       = any_integrated || dis[(size_t) d].integrated;
    }

    // Pass 1: every expert in VRAM on its assigned device; measure per-device fixed and expert weight bytes.
    wo.budget.clear();
    wo.ram_experts   = UINT64_MAX;
    wo.hot.clear();
    wo.expert_tables = wo.expert_tables || k.expert_tables;
    q4w_plan p1      = q4w_make_plan(m, wo);
    std::vector<uint64_t> w_total((size_t) n_dev, 0), w_whole((size_t) n_dev, 0), w_slots((size_t) n_dev, 0),
        w_tabs((size_t) n_dev, 0), w_fixed((size_t) n_dev, 0);
    for (int d = 0; d < n_dev; ++d) {
        w_total[(size_t) d] = (size_t) d < p1.dev_bytes.size() ? p1.dev_bytes[(size_t) d] : 0;
    }
    for (const q4w_tensor & t : p1.tensors) {
        if (t.experts && t.kind == q4w_kind::raw && t.dev >= 0 && t.dev < n_dev) {
            const uint64_t ne = (uint64_t) t.t->ne[2];
            uint64_t       t_slots = 0;
            for (size_t x = 0; x < (size_t) ne; ++x) {
                t_slots += rup(t.expert_size(x), k_al);
            }
            w_whole[(size_t) t.dev] += t.slots ? t_slots + rup(8 * ne, k_al) : rup(t.bytes, k_al);
            w_slots[(size_t) t.dev] += t_slots;
            w_tabs[(size_t) t.dev] += rup(8 * ne, k_al) + k_al;
        }
    }
    for (int d = 0; d < n_dev; ++d) {
        w_fixed[(size_t) d] = sub0(w_total[(size_t) d], w_whole[(size_t) d]) + w_tabs[(size_t) d];
    }

    uint64_t pin_kv_used = 0;
    uint64_t integrated_takes = 0;
    bool     all_fit = (k.experts_vram_pct < 0);
    std::vector<uint64_t> budgets((size_t) n_dev, 0);
    for (int d = 0; d < n_dev; ++d) {
        const q4_dev_info & di      = dis[(size_t) d];
        const q4_mem_need & nd      = needs[(size_t) d];
        const uint64_t      room_kv = sub0(s.usable[(size_t) d], nd.fixed + nd.kv);
        if (k.kv_ram >= 0) {
            s.kv_ram[(size_t) d] = k.kv_ram == 1 && nd.kv > 0;
        } else {
            const uint64_t dev_est = nd.fixed + std::min(sub0(s.usable[(size_t) d], nd.fixed), w_total[(size_t) d]);
            const uint64_t pleft   = di.integrated ? sub0(s.pin_budget, integrated_takes + dev_est)
                                                   : sub0(s.pin_budget, pin_kv_used);
            const uint32_t k_used = m.hp().n_expert_used.empty() ? 1u : (uint32_t) m.hp().n_expert_used[0];
            s.kv_ram[(size_t) d]  = nd.n_ctx >= 65536 && nd.kv > 0 && room_kv < w_total[(size_t) d] &&
                                    nd.kv <= pleft / 2 &&
                                    q4_kv_to_ram(nd.kv, w_total[(size_t) d] - room_kv,
                                                 s.usable[(size_t) d] < nd.fixed + nd.kv + w_fixed[(size_t) d], nd.n_seq,
                                                 k_used, m.hp().n_expert, nd.t_cap, nd.chunk_reads);
        }
        if (s.kv_ram[(size_t) d]) {
            pin_kv_used += nd.kv;
            s.kv_vram_pages[(size_t) d] = 0;
            s.kv_ram_pages[(size_t) d]  = nd.kv_total_pages;
        } else {
            s.kv_vram_pages[(size_t) d] = nd.kv_total_pages;
            s.kv_ram_pages[(size_t) d]  = 0;
        }
        const uint64_t dev_other = nd.fixed + (s.kv_ram[(size_t) d] ? 0 : nd.kv);
        if (s.usable[(size_t) d] < dev_other + w_fixed[(size_t) d]) {
            if (!di.integrated) {
                throw error("GPU backend: device " + std::to_string(d) + " (" + di.name + ") has " +
                            mib(s.usable[(size_t) d]) + " for this backend; the state, scratch" +
                            std::string(s.kv_ram[(size_t) d] ? "" : " and KV pages") + " need " + mib(dev_other) +
                            " and the weights besides the routed experts " + mib(w_fixed[(size_t) d]) +
                            " (a shorter context, fewer parallel sequences or the q8 KV cache need less)");
            }
            s.notes.push_back("integrated GPU " + std::to_string(d) + ": the memory budget (" +
                              mib(s.usable[(size_t) d]) + ") is below what the backend needs (" +
                              mib(dev_other + w_fixed[(size_t) d]) + "); taking it from the system's share");
            s.usable[(size_t) d] = dev_other + w_fixed[(size_t) d];
        }
        uint64_t b = s.usable[(size_t) d] - dev_other;
        if (k.experts_vram_pct >= 0) {
            b = std::min<uint64_t>(b, w_fixed[(size_t) d] +
                                          w_slots[(size_t) d] / 100 * (uint64_t) k.experts_vram_pct +
                                          (w_slots[(size_t) d] % 100) * (uint64_t) k.experts_vram_pct / 100);
        }
        budgets[(size_t) d] = b;
        if (di.integrated) {
            integrated_takes += dev_other + std::min(b, w_total[(size_t) d]);
        }
        if (b < w_total[(size_t) d]) {
            all_fit = false;
        }
        s.notes.push_back("device " + std::to_string(d) + " memory for the backend: " + mib(s.usable[(size_t) d]) +
                          (di.integrated ? " (integrated)" : " (free less the reserve)") +
                          (k.cap_for(d) > 0 ? ", capped by MAYA_Q4_GPU_VRAM_MIB" : ""));
        if (s.kv_ram[(size_t) d]) {
            s.notes.push_back("device " + std::to_string(d) + " KV pages in RAM: " + mib(nd.kv) +
                              " (pinned, read in place by the GPU)");
        }
    }
    if (any_integrated) {
        s.pin_budget = sub0(s.pin_budget, integrated_takes);
    }
    if (all_fit) {
        s.budget.assign((size_t) n_dev, UINT64_MAX);
        s.ram_experts = 0;
        plan          = std::move(p1);
        return s;
    }

    // Pass 2: experts in hot order within per-device VRAM budgets; overflow to global RAM tier then file.
    // Without a routing profile, fill each device layer-by-layer so full VRAM layers stay contiguous (no slot table)
    // and keep grouped TC GEMM prefill and contiguous MoE decode kernels active on every resident layer.
    wo.hot = q4_expert_hot_order(k.profile, p1.n_planned, m.hp().n_expert);
    if (wo.hot.empty()) {
        const uint32_t ne = m.hp().n_expert;
        wo.hot.reserve((size_t) p1.n_planned * ne);
        for (uint32_t il = 0; il < p1.n_planned; ++il) {
            for (uint32_t e = 0; e < ne; ++e) {
                wo.hot.push_back(il * ne + e);
            }
        }
    }
    p1     = q4w_plan();
    s.hot  = wo.hot;
    wo.budget      = budgets;
    wo.ram_experts = UINT64_MAX;
    const q4w_plan q = q4w_make_plan(m, wo);
    const uint64_t o = q.ram_bytes + q.file_bytes;
    uint64_t       want = o;
    if (ram_experts_opt > 0) {
        want = std::min(want, ram_experts_opt);
    }
    if (k.experts_ram_pct >= 0) {
        want = std::min(want, o / 100 * (uint64_t) k.experts_ram_pct + (o % 100) * k.experts_ram_pct / 100);
    }
    uint64_t ram;
    if (mi.wsl == 2) {
        ram = sub0(wsl2_host_ram_budget(mi), pin_kv_used);
        ram = sub0(ram, ram / 16);
    } else {
        ram = sub0(s.pin_budget, pin_kv_used);
        ram = sub0(ram, ram / 16);
        if (std::min(ram, want) < o) {
            int64_t t_cap = 0;
            for (const q4_mem_need & nd : needs) {
                t_cap = std::max(t_cap, nd.t_cap);
            }
            s.ring = ring_bound(m.hp(), q, t_cap);
            ram    = sub0(ram, s.ring);
        }
    }
    ram            = std::min(ram, want);
    wo.ram_experts = ram;
    plan           = q4w_make_plan(m, wo);
    s.budget       = budgets;
    s.ram_experts  = ram;
    return s;
}

// ---------------------------------------------------------------------------------------------------------------

q4_expert_tiers::q4_expert_tiers(q4_dev_ops & ops, q4w_plan & plan, int32_t T_cap, const std::vector<uint32_t> & hot,
                                 int n_threads, uint64_t pin_cap, int dev, bool cpu_ram_lane) :
    ops_(ops), plan_(plan), dev_(dev), cpu_ram_lane_(cpu_ram_lane), pin_cap_(pin_cap) {
    try {
        build(T_cap, hot, n_threads);
    } catch (...) {
        release_all();  // no destructor runs for a constructor that throws
        throw;
    }
}

void q4_expert_tiers::build(int32_t T_cap, const std::vector<uint32_t> & hot, int n_threads) {
    q4w_plan &          plan = plan_;
    const q4::hparams & hp   = plan.m->hp();
    n_expert_              = hp.n_expert;
    n_planned_             = plan.n_planned;
    threads_               = n_threads > 0 ? n_threads
                                           : (int) std::min(16u, std::max(1u, std::thread::hardware_concurrency()));
    const size_t n_all     = (size_t) n_planned_ * n_expert_;
    counts_.assign(n_all, 0);
    tier_.assign(n_all, q4w_tier::vram);
    where_.assign(n_all, -1);
    for (uint32_t il = 0; il < n_planned_; ++il) {
        const q4w_layer & L = plan.host.layers[il];
        for (size_t e = 0; e < L.expert_tier.size() && e < n_expert_; ++e) {
            tier_[il * n_expert_ + e] = L.expert_tier[e];
        }
    }
    layer_tabs_.assign(n_planned_, {});
    layer_bytes_.assign(n_planned_, 0);
    for (const q4w_tensor & t : plan.tensors) {
        if (!t.experts || !t.slots || t.kind != q4w_kind::raw || t.dev < 0 || t.layer < 0 || t.dtable == nullptr) {
            continue;
        }
        table tb;
        tb.t      = &t;
        tb.dev    = t.dev;
        tb.layer  = t.layer;
        tb.eb     = t.max_expert_bytes();
        tb.off    = layer_bytes_[(size_t) t.layer];
        tb.dtable = t.dtable;
        tb.lane_dtable = t.lane_dtable;
        tb.addr.assign(n_expert_, nullptr);
        tb.host_addr.assign(n_expert_, nullptr);
        for (size_t x = 0; x < t.expert_ptrs.size() && x < n_expert_; ++x) {
            tb.addr[x] = t.expert_ptrs[x];
        }
        layer_bytes_[(size_t) t.layer] += rup(t.max_expert_bytes(), k_al);
        by_table_[t.dtable] = tabs_.size();
        layer_tabs_[(size_t) t.layer].push_back(tabs_.size());
        tabs_.push_back(std::move(tb));
    }

    // the RAM tier: the plan's RAM experts in hot order, packed into pinned mapped chunks; past what can be pinned,
    // the drive tier
    std::vector<uint32_t> order;
    {
        std::vector<uint8_t> seen(n_all, 0);
        for (uint32_t x : hot) {
            if (x < n_all && !seen[x]) {
                seen[x] = 1;
                order.push_back(x);
            }
        }
        for (uint32_t e = 0; e < n_expert_; ++e) {
            for (uint32_t il = 0; il < n_planned_; ++il) {
                if (!seen[(size_t) il * n_expert_ + e]) {
                    order.push_back(il * n_expert_ + e);
                }
            }
        }
    }
    struct placed_t {
        uint32_t x;      // il * n_expert + e
        size_t   chunk;  // its chunk
        uint64_t off;    // its offset there
    };
    auto ex_ram_bytes = [&](uint32_t il, uint32_t e) -> uint64_t {
        uint64_t sum = 0;
        for (size_t ti : layer_tabs_[il]) {
            sum += rup(tabs_[ti].t->expert_size(e), k_al);
        }
        return sum;
    };
    const bool   is_wsl2     = (q4::os::query_memory().wsl == 2);
    const bool   sycl_be     = (plan.n_dev > 0 && ops_.info(0).backend == "sycl");
    const char * unp_env     = std::getenv("MAYA_Q4_WSL2_UNPIN");
    const bool   force_unpin = (unp_env != nullptr && std::atoi(unp_env) != 0);
    // SYCL Level Zero on WSL2 supports full multi-GiB pinned host USM (aligned_alloc_host) with zero-copy GPU reads
    // and full cached CPU bandwidth, so it stays on the standard pinned RAM tier unless MAYA_Q4_WSL2_UNPIN=1 is set.
    const bool   wsl2_unpin  = (is_wsl2 && pin_cap_ == UINT64_MAX && (!sycl_be || force_unpin));
    use_swap_pin_            = (is_wsl2 && sycl_be && plan_.drop_mmap);
    if (wsl2_unpin) {
        unpinned_.assign(n_all, 0);
    }
    std::vector<placed_t>                       placed;
    std::vector<std::pair<uint8_t *, uint64_t>> chunks;  // the RAM tier's chunks, in hot order
    uint64_t                                    used = 0, cap = 0, left = 0;
    bool                                        pin_ok = true;
    const uint64_t chunk_lim = is_wsl2 ? (256ull << 20) : k_chunk;
    for (uint32_t x : order) {
        left += tier_[x] == q4w_tier::ram ? ex_ram_bytes(x / n_expert_, x % n_expert_) : 0;
    }
    for (uint32_t x : order) {
        if (tier_[x] != q4w_tier::ram) {
            continue;
        }
        const uint64_t eb = ex_ram_bytes(x / n_expert_, x % n_expert_);
        if (pin_ok && used + eb > cap) {
            const uint64_t want = std::max<uint64_t>(eb, std::min(chunk_lim, left));
            try {
                uint8_t * ptr = static_cast<uint8_t *>(wsl2_unpin ? alloc_host_plain(want) : pin(want));
                chunks.emplace_back(ptr, want);
                used = 0;
                cap  = want;
            } catch (const std::exception &) {
                pin_ok = false;  // the rest: the drive tier
            }
        }
        left -= eb;
        if (!pin_ok) {
            tier_[x] = q4w_tier::file;
            continue;
        }
        if (wsl2_unpin) {
            unpinned_[x] = 1;
            ++n_unpinned_;
        }
        placed.push_back({x, chunks.size() - 1, used});
        used += eb;
    }

    // the staging ring: enough slots for every drive or WSL2-unpinned expert one layer of a step can pick.
    // On WSL2 (single device), prefer a contiguous device VRAM ring + <=64 MiB pinned DMA buffer so GPU-read
    // steps (prompts, exact mode) run at full GDDR6 bandwidth instead of slow zero-copy /dev/dxg host reads.
    int64_t k_max = 1;
    for (uint32_t k : hp.n_expert_used) {
        k_max = std::max<int64_t>(k_max, k);
    }
    for (;;) {
        int64_t  file_max = 0;
        uint64_t sb       = 0;
        for (uint32_t il = 0; il < n_planned_; ++il) {
            int64_t nf = 0;
            for (uint32_t e = 0; e < n_expert_; ++e) {
                const size_t x = (size_t) il * n_expert_ + e;
                nf += (tier_[x] == q4w_tier::file || (!unpinned_.empty() && unpinned_[x] != 0)) ? 1 : 0;
            }
            if (nf > 0) {
                file_max = std::max(file_max, nf);
                sb       = std::max(sb, layer_bytes_[il]);
            }
        }
        if (file_max == 0) {
            break;
        }
        const int32_t n_slots = (int32_t) std::max<int64_t>(1, std::min<int64_t>(file_max, (int64_t) T_cap * k_max));
        if (wsl2_unpin && plan.n_dev == 1) {
            try {
                // Cross-layer swaps can move WSL2 unpinned experts into any layer up to n_expert_; size the VRAM
                // staging ring to cover that when free VRAM allows, falling back to initial file_max if VRAM is tight.
                const int64_t  want_max   = (int64_t) std::min<uint64_t>(n_expert_, n_unpinned_ + (uint64_t) file_max);
                const int32_t  vram_slots = (int32_t) std::max<int64_t>(1, std::min<int64_t>(want_max, (int64_t) T_cap * k_max));
                const q4_dev_info di      = ops_.info(0);
                int32_t        use_slots  = vram_slots;
                uint64_t       need_bytes = sb * (uint64_t) use_slots;
                if (di.mem_free <= need_bytes + (32ull << 20) && use_slots > n_slots) {
                    use_slots  = n_slots;
                    need_bytes = sb * (uint64_t) use_slots;
                }
                if (di.mem_free > need_bytes + (32ull << 20)) {
                    vram_ring_       = static_cast<uint8_t *>(ops_.alloc(0, (size_t) need_bytes, q4_mem::device));
                    vram_ring_bytes_ = need_bytes;
                    ring_in_vram_    = true;
                    ring_dev_        = 0;
                    const uint64_t want_dma = std::max<uint64_t>(sb, std::min<uint64_t>(256ull << 20, need_bytes));
                    dma_buf_         = static_cast<uint8_t *>(pin(want_dma));
                    dma_bytes_       = want_dma;
                    ring_slots_      = use_slots;
                    slot_bytes_      = sb;
                    ring_bytes_      = need_bytes;
                    slot_.reserve((size_t) use_slots);
                    for (int32_t i = 0; i < use_slots; ++i) {
                        slot_.push_back(vram_ring_ + (uint64_t) i * sb);
                    }
                    slot_owner_.assign((size_t) ring_slots_, -1);
                    slot_used_.assign((size_t) ring_slots_, 0);
                    break;
                }
            } catch (const std::exception &) {
                if (vram_ring_ != nullptr) {
                    try {
                        ops_.release(0, vram_ring_, q4_mem::device);
                    } catch (...) {
                    }
                    vram_ring_       = nullptr;
                    vram_ring_bytes_ = 0;
                    ring_in_vram_    = false;
                }
                if (dma_buf_ != nullptr) {
                    unpin(dma_buf_);
                    dma_buf_   = nullptr;
                    dma_bytes_ = 0;
                }
            }
        }
        const int32_t per = (int32_t) std::max<int64_t>(1, (int64_t) (k_chunk / sb));
        std::vector<std::pair<uint8_t *, int32_t>> got;  // the ring's chunks and their slots
        try {
            for (int32_t s0 = 0; s0 < n_slots; s0 += per) {
                const int32_t n = std::min(per, n_slots - s0);
                got.emplace_back(static_cast<uint8_t *>(pin(sb * (uint64_t) n)), n);
            }
        } catch (const std::exception & ex) {
            for (const auto & g : got) {
                unpin(g.first);
            }
            if (wsl2_unpin || chunks.empty()) {
                throw error("GPU backend: the drive tier's ring (" + std::to_string(n_slots) + " slots, " +
                            mib(sb * (uint64_t) n_slots) + ") cannot be pinned: " + ex.what());
            }
            while (!placed.empty() && placed.back().chunk == chunks.size() - 1) {
                tier_[placed.back().x] = q4w_tier::file;
                placed.pop_back();
            }
            unpin(chunks.back().first);
            chunks.pop_back();
            continue;
        }
        ring_slots_ = n_slots;
        slot_bytes_ = sb;
        for (const auto & g : got) {
            ring_bytes_ += sb * (uint64_t) g.second;
            for (int32_t i = 0; i < g.second; ++i) {
                slot_.push_back(g.first + (uint64_t) i * sb);
            }
        }
        slot_owner_.assign((size_t) ring_slots_, -1);
        slot_used_.assign((size_t) ring_slots_, 0);
        break;
    }

    // the RAM tier's copies from the mapped file, and its table entries
    for (table & tb : tabs_) {
        tb.host_addr.assign(n_expert_, nullptr);
    }
    std::vector<copy_job> jobs;
    for (const placed_t & p : placed) {
        const uint32_t il = p.x / n_expert_, e = p.x % n_expert_;
        uint8_t *      at      = chunks[p.chunk].first + p.off;
        uint64_t       sub_off = 0;
        for (size_t ti : layer_tabs_[il]) {
            table &        tb = tabs_[ti];
            const uint64_t sb = tb.t->expert_size(e);
            jobs.push_back({at + sub_off, tb.t->expert_host_src(e), sb});
            tb.host_addr[e] = at + sub_off;
            tb.addr[e]      = (wsl2_unpin || cpu_ram_lane_) ? nullptr : (at + sub_off);
            sub_off += rup(sb, k_al);
        }
    }
    for (const auto & c : chunks) {
        ram_bytes_ += c.second;
    }
    run_copies(jobs, threads_, plan_.drop_mmap);
    for (uint32_t il = 0; il < n_planned_; ++il) {  // (a stage's plan holds only its layers)
        const q4w_layer & L = plan.host.layers[il];
        if (L.expert_tier.size() != (size_t) n_expert_) {
            continue;
        }
        for (size_t e = 0; e < n_expert_; ++e) {
            ++n_[(int) tier_[il * n_expert_ + e]];
        }
    }
    // the plan says what the tiers hold now
    for (uint32_t il = 0; il < n_planned_; ++il) {
        for (q4w_views * v : {&plan.host, &plan.dev}) {
            if (il < v->layers.size()) {
                q4w_layer & L = v->layers[il];
                for (size_t e = 0; e < L.expert_tier.size() && e < n_expert_; ++e) {
                    L.expert_tier[e] = tier_[il * n_expert_ + e];
                }
            }
        }
    }
    for (table & tb : tabs_) {
        try {
            tb.dtable_pin = static_cast<const uint8_t **>(pin(16u * tb.addr.size() * sizeof(const uint8_t *)));
        } catch (...) {
            tb.dtable_pin = nullptr;
        }
        write_table(q4_launch{tb.dev, q4_queue_compute}, tb);
    }
    for (int d = 0; d < plan.n_dev; ++d) {
        ops_.sync(q4_launch{d, q4_queue_compute});
    }

    // Dynamic LRU hot-expert VRAM cache: active when CPU RAM lane is on and we have both VRAM and RAM experts.
    const char * lru_env = std::getenv("MAYA_Q4_EXPERT_LRU");
    lru_on_ = cpu_ram_lane_ && n_[0] > 0 && n_[1] > 0 && (lru_env == nullptr || std::atoi(lru_env) != 0);
    if (lru_on_) {
        lru_ts_.assign((size_t) n_planned_ * n_expert_, 0);
        lru_hits_.assign((size_t) n_planned_ * n_expert_, 0);
        lru_is_lent_.assign((size_t) n_planned_ * n_expert_, 0);
        lru_vram_.assign(n_planned_, {});
        lru_ev_done_.assign(n_planned_, -1);
        pf_counts_.assign((size_t) n_planned_ * n_expert_, 0);
        try {
            pf_cnt_pin_ = static_cast<int32_t *>(pin((uint64_t) n_planned_ * n_expert_ * sizeof(int32_t)));
            std::memset(pf_cnt_pin_, 0, (size_t) n_planned_ * n_expert_ * sizeof(int32_t));
        } catch (...) {
            pf_cnt_pin_ = nullptr;
        }
        uint64_t max_lb = 0;
        for (uint32_t il = 0; il < n_planned_; ++il) {
            if (layer_tabs_[il].empty()) {
                continue;
            }
            max_lb = std::max(max_lb, layer_bytes_[il]);
            const table & t0 = tabs_[layer_tabs_[il][0]];
            for (uint32_t e = 0; e < n_expert_; ++e) {
                if (t0.addr[e] != nullptr) {
                    lru_vram_[il].push_back(e);
                }
            }
        }
        if (max_lb == 0) {
            lru_on_ = false;
        }
    }
}

bool q4_expert_tiers::profile_save(std::string * why) const {
    if (profile_out.empty()) {
        return true;
    }
    try {
        q4_expert_profile_write(profile_out, n_planned_, n_expert_, counts_, carried_, profile_layers);
    } catch (const std::exception & e) {
        if (why != nullptr) {
            *why = e.what();
        }
        return false;
    }
    return true;
}

q4_expert_tiers::~q4_expert_tiers() {
    try {
        profile_save(nullptr);
    } catch (...) {
    }
    release_all();
}

void q4_expert_tiers::note_picks(int il, const int32_t * sel, int64_t n) {
    if (il < 0 || (uint32_t) il >= n_planned_) {
        return;
    }
    if (heat_.empty()) {
        heat_.assign(tier_.size(), 0.0f);
    }
    const size_t x0 = (size_t) il * n_expert_;
    for (int64_t s = 0; s < n; ++s) {
        if (sel[s] < 0 || (uint32_t) sel[s] >= n_expert_) {
            continue;
        }
        const size_t x = x0 + (size_t) sel[s];
        ++counts_[x];
        heat_[x] += 1.0f;
        ++picks_[tier_[x] == q4w_tier::vram ? 0 : 1];
        if (!moved_.empty() && moved_[x] != 0) {
            gain_ += (moved_[x] & 1) ? 1 : -1;
        }
    }
}

void q4_expert_tiers::note_counts(int il, const int32_t * per_expert, int64_t n_expert) {
    if (il < 0 || (uint32_t) il >= n_planned_) {
        return;
    }
    if (heat_.empty()) {
        heat_.assign(tier_.size(), 0.0f);
    }
    const size_t x0 = (size_t) il * n_expert_;
    for (int64_t e = 0; e < n_expert && (uint64_t) e < n_expert_; ++e) {
        if (per_expert[e] <= 0) {
            continue;
        }
        const size_t x = x0 + (size_t) e;
        counts_[x] += (uint64_t) per_expert[e];
        heat_[x] += (float) per_expert[e];
        picks_[tier_[x] == q4w_tier::vram ? 0 : 1] += (uint64_t) per_expert[e];
        if (!moved_.empty() && moved_[x] != 0) {
            gain_ += (moved_[x] & 1) ? per_expert[e] : -per_expert[e];
        }
    }
}

void q4_expert_tiers::judge() {
    if (moved_.empty()) {
        return;
    }
    const uint64_t n = moves_[0] + moves_[1];
    if (n > 0) {
        const double cost = swaps_ > 0 && upload_s_ > 0.0 ? std::max(1.0, swap_s_ / upload_s_) : 2.0;
        const double per  = (double) gain_ / (double) n;  // picks won a swap, over about a period and a half
        if (per < cost) {
            lead_mult_ = std::min(lead_mult_ * 2.0, 1024.0);
        } else if (per > 4.0 * cost) {
            lead_mult_ = std::max(1.0, lead_mult_ * 0.5);
        }
    }
    for (uint8_t & m : moved_) {
        m = m == 1 ? 3 : (m == 2 ? 4 : 0);
    }
    gain_     = 0;
    moves_[1] = moves_[0];
    moves_[0] = 0;
}

void q4_expert_tiers::cool() {
    for (float & h : heat_) {
        h *= 0.5f;
    }
}

void q4_expert_tiers::seed_counts(const std::string & path) {
    std::ifstream f(std::filesystem::u8path(path), std::ios::binary);
    std::string   tag;
    uint64_t      np = 0, ne = 0;
    if (!f || !(f >> tag >> np >> ne) || tag != "q4-expert-profile" || ne != n_expert_) {
        return;
    }
    carried_.clear();
    profile_layers = std::max<uint32_t>(profile_layers, (uint32_t) std::min<uint64_t>(np, UINT32_MAX));
    uint64_t il = 0, e = 0, c = 0;
    while (f >> il >> e >> c) {
        if (il < n_planned_ && e < n_expert_) {
            counts_[(size_t) il * n_expert_ + (size_t) e] += c / 2;
        } else if (il < np && e < n_expert_) {
            // a layer this start does not plan (the MTP block's, with drafting off): kept as it is for the next write
            carried_.push_back(q4_profile_row{(uint32_t) il, (uint32_t) e, c});
        }
    }
}

uint64_t q4_expert_tiers::footprint(uint32_t x) const {
    const uint32_t il = x / n_expert_, e = x % n_expert_;
    uint64_t       n  = 0;
    for (size_t ti : layer_tabs_[il]) {
        n += rup(tabs_[ti].t->expert_size(e), k_al);
    }
    return n;
}

uint64_t q4_expert_tiers::expert_footprint_max(int dev) const {
    uint64_t most = 0;
    for (uint32_t il = 0; il < n_planned_; ++il) {
        if (layer_tabs_[il].empty() || tabs_[layer_tabs_[il][0]].dev != dev) {
            continue;
        }
        uint64_t n = 0;
        for (size_t ti : layer_tabs_[il]) {
            n += rup(tabs_[ti].t->max_expert_bytes(), k_al);
        }
        most = std::max(most, n);
    }
    return most;
}

uint64_t q4_expert_tiers::spare_live_bytes() const {
    uint64_t n = 0;
    for (const spare_block & b : spare_) {
        n += b.live ? b.bytes : 0;
    }
    return n;
}

int q4_expert_tiers::spare_add(int dev, uint8_t * ptr, uint64_t bytes, int group) {
    spare_block b;
    b.dev   = dev;
    b.group = group;
    b.ptr   = ptr;
    b.bytes = bytes;
    spare_.push_back(std::move(b));
    return (int) spare_.size() - 1;
}

void q4_expert_tiers::spare_in(int id) {
    if (id >= 0 && (size_t) id < spare_.size()) {
        spare_[(size_t) id].live = true;
        spare_full_for_.clear();
    }
}

void q4_expert_tiers::spare_in_group(int dev, int group) {
    for (spare_block & b : spare_) {
        if (b.dev == dev && b.group == group) {
            b.live = true;
        }
    }
    spare_full_for_.clear();
}

void q4_expert_tiers::write_dirty(const q4_launch & l, const std::vector<uint8_t> & dirty) {
    for (uint32_t il = 0; il < n_planned_ && il < dirty.size(); ++il) {
        if (dirty[il]) {
            for (size_t ti : layer_tabs_[il]) {
                write_table(q4_launch{tabs_[ti].dev, l.queue}, tabs_[ti]);
            }
        }
    }
}

void q4_expert_tiers::unstage_block(spare_block & b, std::vector<uint8_t> & dirty) {
    for (uint32_t x : b.held) {
        const uint32_t il = x / n_expert_, e = x % n_expert_;
        const auto     it = home_.find(x);
        if (it == home_.end()) {
            continue;
        }
        size_t k = 0;
        const bool is_unp = !unpinned_.empty() && unpinned_[x] != 0;
        for (size_t ti : layer_tabs_[il]) {
            tabs_[ti].addr[e] = is_unp ? nullptr : it->second[k];
            ++k;
        }
        home_.erase(it);
        tier_[x]      = q4w_tier::ram;
        staged_in_[x] = -1;
        for (q4w_views * v : {&plan_.host, &plan_.dev}) {
            if (il < v->layers.size() && e < v->layers[il].expert_tier.size()) {
                v->layers[il].expert_tier[e] = q4w_tier::ram;
            }
        }
        staged_bytes_ -= std::min(staged_bytes_, footprint(x));
        --n_staged_;
        dirty[il] = 1;
    }
    b.held.clear();
    b.used = 0;
    spare_full_for_.clear();
}

void q4_expert_tiers::spare_out(const q4_launch & l, int id) {
    if (id < 0 || (size_t) id >= spare_.size()) {
        return;
    }
    spare_block &        b = spare_[(size_t) id];
    std::vector<uint8_t> dirty(n_planned_, 0);
    unstage_block(b, dirty);
    b.live = false;
    write_dirty(l, dirty);
}

void q4_expert_tiers::spare_out_group(const q4_launch & l, int dev, int group) {
    std::vector<uint8_t> dirty(n_planned_, 0);
    for (spare_block & b : spare_) {
        if (b.dev == dev && b.group == group) {
            unstage_block(b, dirty);
            b.live = false;
        }
    }
    write_dirty(l, dirty);
}

void q4_expert_tiers::spare_out_ids(const q4_launch & l, const std::vector<int> & ids) {
    std::vector<uint8_t> dirty(n_planned_, 0);
    for (int id : ids) {
        if (id >= 0 && (size_t) id < spare_.size()) {
            unstage_block(spare_[(size_t) id], dirty);
            spare_[(size_t) id].live = false;
        }
    }
    write_dirty(l, dirty);
}

uint64_t q4_expert_tiers::spare_check(const q4_launch & l, int dev) {
    uint64_t             bad = 0;
    std::vector<uint8_t> got;
    for (const spare_block & b : spare_) {
        if (b.dev != dev) {
            continue;
        }
        for (uint32_t x : b.held) {
            const uint32_t il = x / n_expert_, e = x % n_expert_;
            const auto     it = home_.find(x);
            if (it == home_.end()) {
                ++bad;
                continue;
            }
            size_t k = 0;
            bool   same = true;
            for (size_t ti : layer_tabs_[il]) {
                const uint64_t sb = tabs_[ti].t->expert_size(e);
                got.resize((size_t) sb);
                ops_.copy(q4_launch{dev, l.queue}, got.data(), tabs_[ti].addr[e], (size_t) sb);
                same = same && std::memcmp(got.data(), it->second[k++], (size_t) sb) == 0;
            }
            bad += same ? 0 : 1;
        }
    }
    return bad;
}

// A RAM-held expert into the first block of its device with room: one copy a tensor from the pinned RAM slot, which
// stays as it is (the expert's home). The caller writes the tables of the layers marked dirty.
bool q4_expert_tiers::stage_one(const q4_launch & l, uint32_t x, std::vector<uint8_t> & dirty) {
    const uint32_t il = x / n_expert_, e = x % n_expert_;
    if (tier_[x] != q4w_tier::ram || layer_tabs_[il].empty()) {
        return false;
    }
    const int      dev  = tabs_[layer_tabs_[il][0]].dev;
    const uint64_t need = footprint(x);
    // (a scan that found no room for this many bytes is not repeated until a block gains room: a full set of blocks
    // is asked for room by every pick of every step)
    if (dev >= 0 && (size_t) dev < spare_full_for_.size() && need >= spare_full_for_[(size_t) dev]) {
        return false;
    }
    for (spare_block & b : spare_) {
        if (!b.live || b.dev != dev || b.used + need > b.bytes) {
            continue;
        }
        for (size_t ti : layer_tabs_[il]) {
            if (host_ptr(tabs_[ti], e) == nullptr || tabs_[ti].dev != dev) {
                return false;
            }
        }
        evict_ring(x);
        if (staged_in_.empty()) {
            staged_in_.assign(tier_.size(), -1);
        }
        std::vector<const uint8_t *> home;
        for (size_t ti : layer_tabs_[il]) {
            table &               tb  = tabs_[ti];
            const uint64_t        sb  = tb.t->expert_size(e);
            const uint8_t * const src = host_ptr(tb, e);
            ops_.copy(q4_launch{dev, l.queue}, b.ptr + b.used, src, (size_t) sb);
            home.push_back(src);
            tb.addr[e] = b.ptr + b.used;
            b.used += rup(sb, k_al);
        }
        home_[x]      = std::move(home);
        tier_[x]      = q4w_tier::vram;
        staged_in_[x] = (int32_t) (&b - spare_.data());
        b.held.push_back(x);
        for (q4w_views * v : {&plan_.host, &plan_.dev}) {
            if (il < v->layers.size() && e < v->layers[il].expert_tier.size()) {
                v->layers[il].expert_tier[e] = q4w_tier::vram;
            }
        }
        ++n_staged_;
        ++n_stagings_;
        staged_bytes_ += need;
        dirty[il] = 1;
        return true;
    }
    if (dev >= 0) {
        if ((size_t) dev >= spare_full_for_.size()) {
            spare_full_for_.resize((size_t) dev + 1, UINT64_MAX);
        }
        spare_full_for_[(size_t) dev] = std::min(spare_full_for_[(size_t) dev], need);
    }
    return false;
}

// No free room: the block whose staged experts are used least gives way to expert x when x is used more than all of
// them together by more than a copy has to promise (lead_mult_, as for free room). Giving way costs nothing (their RAM
// copies never moved), so the staged set follows the use like the experts with a slot of their own do. `cold` is the
// caller's list of the device's blocks by use, coldest first, built here on the first call.
bool q4_expert_tiers::stage_over(const q4_launch & l, uint32_t x, std::vector<uint8_t> & dirty,
                                 std::vector<std::pair<float, uint32_t>> & cold, bool & cold_made) {
    const uint32_t il = x / n_expert_;
    if (tier_[x] != q4w_tier::ram || layer_tabs_[il].empty()) {
        return false;
    }
    const int      dev  = tabs_[layer_tabs_[il][0]].dev;
    const uint64_t need = footprint(x);
    if (!cold_made) {
        cold_made = true;
        for (size_t i = 0; i < spare_.size(); ++i) {
            const spare_block & b = spare_[i];
            if (b.live && b.dev == dev && !b.held.empty()) {
                float h = 0.0f;
                for (uint32_t y : b.held) {
                    h += heat_[y];
                }
                cold.emplace_back(h, (uint32_t) i);
            }
        }
        std::sort(cold.begin(), cold.end());
    }
    for (size_t k = 0; k < cold.size(); ++k) {
        spare_block & b = spare_[cold[k].second];
        if ((double) heat_[x] - lead_mult_ <= (double) cold[k].first) {
            return false;  // (the list is in order: no later block is colder)
        }
        if (b.bytes < need || b.held.empty()) {
            continue;
        }
        unstage_block(b, dirty);
        cold.erase(cold.begin() + (std::ptrdiff_t) k);
        return stage_one(l, x, dirty);
    }
    return false;
}

int q4_expert_tiers::spare_fill(const q4_launch & l, int dev, double budget_s) {
    using clk = std::chrono::steady_clock;
    if (heat_.empty()) {
        return 0;
    }
    uint64_t room = 0;
    for (const spare_block & b : spare_) {
        room += b.live && b.dev == dev ? b.bytes - b.used : 0;
    }
    if (room == 0) {
        return 0;
    }
    std::vector<std::pair<float, uint32_t>> want;  // (-use, expert): the most used first
    for (uint32_t il = 0; il < n_planned_; ++il) {
        if (layer_tabs_[il].empty() || tabs_[layer_tabs_[il][0]].dev != dev) {
            continue;
        }
        for (uint32_t e = 0; e < n_expert_; ++e) {
            const uint32_t x = il * n_expert_ + e;
            if (tier_[x] == q4w_tier::ram && heat_[x] > 0.0f) {
                want.emplace_back(-heat_[x], x);
            }
        }
    }
    std::sort(want.begin(), want.end());
    std::vector<uint8_t> dirty(n_planned_, 0);
    const auto           t0   = clk::now();
    int                  done = 0, missed = 0;
    for (const auto & w : want) {
        if (stage_one(l, w.second, dirty)) {
            ++done;
            missed = 0;
        } else if (++missed > 8) {
            break;  // (no block has room for the last few: full)
        }
        if ((done & 15) == 0 && std::chrono::duration<double>(clk::now() - t0).count() >= budget_s) {
            break;
        }
    }
    write_dirty(l, dirty);
    return done;
}

bool q4_expert_tiers::same_sizes(int ia, uint32_t a, int ib, uint32_t b) const {
    const std::vector<size_t> & ta = layer_tabs_[(size_t) ia];
    const std::vector<size_t> & tb = layer_tabs_[(size_t) ib];
    if (ta.size() != tb.size()) {
        return false;
    }
    for (size_t k = 0; k < ta.size(); ++k) {
        if (tabs_[ta[k]].dev != tabs_[tb[k]].dev || tabs_[ta[k]].t->expert_size(a) != tabs_[tb[k]].t->expert_size(b)) {
            return false;
        }
    }
    return true;
}

bool q4_expert_tiers::swap_pair(const q4_launch & l, int ia, uint32_t a, int ib, uint32_t b) {
    using clk = std::chrono::steady_clock;
    const size_t xa = (size_t) ia * n_expert_ + a, xb = (size_t) ib * n_expert_ + b;
    const std::vector<size_t> & ta = layer_tabs_[(size_t) ia];
    const std::vector<size_t> & tb = layer_tabs_[(size_t) ib];
    if (!same_sizes(ia, a, ib, b)) {
        return false;
    }
    for (size_t k = 0; k < ta.size(); ++k) {
        if (host_ptr(tabs_[ta[k]], a) == nullptr || tabs_[tb[k]].addr[b] == nullptr || tabs_[ta[k]].dev != l.dev) {
            return false;
        }
    }
    const bool a_unp = !unpinned_.empty() && unpinned_[xa] != 0;
    if (a_unp && ib != ia && ring_slots_ > 0) {
        const size_t y0 = (size_t) ib * n_expert_;
        int32_t      nr = 0;
        for (uint32_t e = 0; e < n_expert_; ++e) {
            if (tier_[y0 + e] == q4w_tier::file || unpinned_[y0 + e] != 0) {
                ++nr;
            }
        }
        if (nr >= ring_slots_) {
            return false;  // moving an unpinned expert into layer ib would exceed its staging ring capacity
        }
    }
    if (a_unp) {
        evict_ring(xa);
    }
    const auto t0     = clk::now();
    double     upload = 0.0;
    bool       batched_pin = plan_.drop_mmap && use_swap_pin_ && !ta.empty();
    size_t     total_pin   = 0;
    if (batched_pin) {
        for (size_t k = 0; k < ta.size(); ++k) {
            if (!tabs_[tb[k]].t->is_fitq()) {
                batched_pin = false;
                break;
            }
            total_pin += (size_t) rup(tabs_[ta[k]].t->expert_size(a), 256);
        }
    }
    if (batched_pin) {
        if (swap_pin_bytes_ < total_pin) {
            if (swap_pin_ != nullptr) {
                ops_.release(0, swap_pin_, q4_mem::host_pinned);
                swap_pin_       = nullptr;
                swap_pin_bytes_ = 0;
            }
            const size_t want = std::max<size_t>(total_pin, 4u << 20);
            try {
                swap_pin_       = static_cast<uint8_t *>(ops_.alloc(0, want, q4_mem::host_pinned));
                swap_pin_bytes_ = want;
            } catch (...) {
                use_swap_pin_ = false;
                batched_pin   = false;
            }
        }
        if (batched_pin && swap_pin_ != nullptr) {
            const auto u0  = clk::now();
            size_t     off = 0;
            for (size_t k = 0; k < ta.size(); ++k) {
                table &         A    = tabs_[ta[k]];
                table &         B    = tabs_[tb[k]];
                const uint64_t  sb   = A.t->expert_size(a);
                uint8_t * const ram  = const_cast<uint8_t *>(host_ptr(A, a));
                uint8_t * const vram = const_cast<uint8_t *>(B.addr[b]);
                ops_.copy(l, swap_pin_ + off, vram, (size_t) sb);  // D2H b's exact bytes out of VRAM
                ops_.copy(l, vram, ram, (size_t) sb);              // H2D a's bytes into VRAM
                off += (size_t) rup(sb, 256);
            }
            ops_.sync(l);
            // This batched sync moves two experts over the bus (D2H b + H2D a); upload_s_ tracks the one-expert bus
            // time used by rebalance()/judge() as the denominator of swap_s_ / upload_s_.
            upload += 0.5 * std::chrono::duration<double>(clk::now() - u0).count();
            off = 0;
            for (size_t k = 0; k < ta.size(); ++k) {
                table &         A    = tabs_[ta[k]];
                table &         B    = tabs_[tb[k]];
                const uint64_t  sb   = A.t->expert_size(a);
                uint8_t * const ram  = const_cast<uint8_t *>(host_ptr(A, a));
                uint8_t * const vram = const_cast<uint8_t *>(B.addr[b]);
                std::memcpy(ram, swap_pin_ + off, (size_t) sb);
                off += (size_t) rup(sb, 256);
                A.addr[a] = vram;
                if (a_unp) {
                    A.host_addr[a] = nullptr;
                    B.addr[b]      = nullptr;
                    B.host_addr[b] = ram;
                } else {
                    B.addr[b] = ram;
                }
            }
        } else {
            batched_pin = false;
        }
    }
    if (!batched_pin) {
    for (size_t k = 0; k < ta.size(); ++k) {
        table &         A    = tabs_[ta[k]];
        table &         B    = tabs_[tb[k]];
        const uint64_t  sb   = A.t->expert_size(a);
        uint8_t * const ram  = const_cast<uint8_t *>(host_ptr(A, a));
        uint8_t * const vram = const_cast<uint8_t *>(B.addr[b]);
        if (plan_.drop_mmap && B.t->is_fitq()) {
            // drop_mmap evicted clean mmap pages of VRAM experts, so read b directly from VRAM instead of
            // page-faulting it back from disk through expert_host_src(b).
            if (swap_tmp_.size() < (size_t) sb) {
                swap_tmp_.resize((size_t) sb);
            }
            const auto u0 = clk::now();
            ops_.copy(l, swap_tmp_.data(), vram, (size_t) sb);  // D2H b's exact bytes out of VRAM
            ops_.copy(l, vram, ram, (size_t) sb);               // H2D a's bytes into VRAM
            ops_.sync(l);
            upload += std::chrono::duration<double>(clk::now() - u0).count();
            std::memcpy(ram, swap_tmp_.data(), (size_t) sb);
        } else {
            const auto u0 = clk::now();
            ops_.copy(l, vram, ram, (size_t) sb);  // a's bytes over the bus, from its RAM slot
            ops_.sync(l);                          // (the slot is rewritten next)
            upload += std::chrono::duration<double>(clk::now() - u0).count();
            std::memcpy(ram, B.t->expert_host_src(b), (size_t) sb);  // b's bytes, as the mapped file has them
        }
        A.addr[a] = vram;
        if (a_unp) {
            A.host_addr[a] = nullptr;
            B.addr[b]      = nullptr;
            B.host_addr[b] = ram;
        } else {
            B.addr[b] = ram;
        }
    }
    }
    tier_[xa] = q4w_tier::vram;
    tier_[xb] = q4w_tier::ram;
    if (a_unp) {
        unpinned_[xa] = 0;
        unpinned_[xb] = 1;
    }
    for (q4w_views * v : {&plan_.host, &plan_.dev}) {
        if ((size_t) ia < v->layers.size() && a < v->layers[(size_t) ia].expert_tier.size()) {
            v->layers[(size_t) ia].expert_tier[a] = q4w_tier::vram;
        }
        if ((size_t) ib < v->layers.size() && b < v->layers[(size_t) ib].expert_tier.size()) {
            v->layers[(size_t) ib].expert_tier[b] = q4w_tier::ram;
        }
    }
    if (moved_.empty()) {
        moved_.assign(tier_.size(), 0);
    }
    moved_[xa] = 1;
    moved_[xb] = 2;
    ++moves_[0];
    ++swaps_;
    upload_s_ += upload;
    swap_s_ += std::chrono::duration<double>(clk::now() - t0).count();
    return true;
}

int q4_expert_tiers::rebalance(const q4_launch & l, int il, const int32_t * sel, int64_t n, double budget_s) {
    using clk = std::chrono::steady_clock;
    if (il < 0 || (uint32_t) il >= n_planned_ || heat_.empty() || layer_tabs_[(size_t) il].empty() || budget_s <= 0.0) {
        return 0;
    }
    // what a swap costs in picks: its measured time over the time the bus takes for one expert (the bus part of a
    // swap is exactly one expert's bytes). Before the first swap: 2, a swap being one upload and one copy in RAM.
    // times the factor judge() has learned: how much more than its plain cost a swap has had to promise to pay
    const double ratio = (swaps_ > 0 && upload_s_ > 0.0 ? std::max(1.0, swap_s_ / upload_s_) : 2.0) * lead_mult_;
    const size_t x0    = (size_t) il * n_expert_;
    const auto   t0    = clk::now();
    int          done  = 0;
    std::vector<uint8_t>  dirty(n_planned_, 0);
    std::vector<uint32_t> hopeless;  // experts of this call whose sizes have no partner cold enough anywhere
    std::vector<std::pair<float, uint32_t>> cold;  // (stage_over's list)
    bool                                    cold_made = false;
    for (int64_t s = 0; s < n; ++s) {
        if (sel[s] < 0 || (uint32_t) sel[s] >= n_expert_ || tier_[x0 + (size_t) sel[s]] != q4w_tier::ram) {
            continue;
        }
        const uint32_t a    = (uint32_t) sel[s];
        // spare room first: a copy there costs one expert over the bus and moves nobody out; with the room full,
        // in place of the staged experts that are used least
        if (!spare_.empty() && (double) heat_[x0 + a] > lead_mult_ &&
            (stage_one(l, (uint32_t) (x0 + a), dirty) || stage_over(l, (uint32_t) (x0 + a), dirty, cold, cold_made))) {
            ++done;
            continue;
        }
        const double   need = (double) heat_[x0 + a] - ratio;  // a partner must be colder than this
        if (need <= 0.0) {
            continue;
        }
        bool skip = false;
        for (uint32_t h : hopeless) {
            skip = skip || same_sizes(il, a, il, h);
        }
        if (skip) {
            continue;
        }
        // the coldest VRAM-held expert of the same sizes: this layer first, then the other layers of the device.
        // Never evict pinned MTP layer experts (il >= plan_.n_layer) when plan_.pin_mtp_vram is active.
        const bool pin_mtp = plan_.pin_mtp_vram && (plan_.n_planned > plan_.n_layer);
        int        best_l  = -1;
        int64_t    best_e  = -1;
        float      best_h  = 0.0f;
        const bool a_unp = !unpinned_.empty() && unpinned_[x0 + a] != 0;
        for (uint32_t off = 0; off < n_planned_; ++off) {
            const int ib = (int) (((uint32_t) il + off) % n_planned_);
            if (layer_tabs_[(size_t) ib].empty() || (pin_mtp && (uint32_t) ib >= plan_.n_layer)) {
                continue;
            }
            const size_t y0 = (size_t) ib * n_expert_;
            if (a_unp && ib != il && ring_slots_ > 0) {
                int32_t nr = 0;
                for (uint32_t e = 0; e < n_expert_; ++e) {
                    if (tier_[y0 + e] == q4w_tier::file || unpinned_[y0 + e] != 0) {
                        ++nr;
                    }
                }
                if (nr >= ring_slots_) {
                    continue;  // keep layer ib within staging ring capacity on WSL2 unpinned tier
                }
            }
            for (uint32_t b = 0; b < n_expert_; ++b) {
                if (tier_[y0 + b] != q4w_tier::vram || (best_e >= 0 && heat_[y0 + b] >= best_h) ||
                    (!staged_in_.empty() && staged_in_[y0 + b] >= 0) ||  // (a staged copy has no slot of its own)
                    !same_sizes(il, a, ib, b)) {
                    continue;
                }
                best_l = ib;
                best_e = b;
                best_h = heat_[y0 + b];
            }
            if (best_e >= 0 && (double) best_h < need) {
                break;  // cold enough: nearer layers are preferred to the coldest of all
            }
        }
        if (best_e < 0 || (double) best_h >= need) {
            hopeless.push_back(a);
            continue;
        }
        if (swap_pair(l, il, a, best_l, (uint32_t) best_e)) {
            ++done;
            dirty[(size_t) il]     = 1;
            dirty[(size_t) best_l] = 1;
        }
        if (std::chrono::duration<double>(clk::now() - t0).count() >= budget_s) {
            break;
        }
    }
    for (uint32_t d = 0; d < n_planned_; ++d) {
        if (dirty[d]) {
            for (size_t ti : layer_tabs_[d]) {
                write_table(l, tabs_[ti]);
            }
        }
    }
    return done;
}

const void * q4_expert_tiers::lane_table(const void * t) const {
    const auto it = by_table_.find(t);
    return it == by_table_.end() ? nullptr : tabs_[it->second].lane_dtable;
}

q4w_tier q4_expert_tiers::tier(int il, int64_t e) const {
    if (il < 0 || (uint32_t) il >= n_planned_ || e < 0 || (uint64_t) e >= n_expert_) {
        throw error("q4_expert_tiers: no expert " + std::to_string(e) + " in layer " + std::to_string(il));
    }
    return tier_[(size_t) il * n_expert_ + (size_t) e];
}

void q4_expert_tiers::evict_ring(size_t x) {
    if (x < where_.size() && where_[x] >= 0) {
        const int32_t w = where_[x];
        if ((size_t) w < slot_owner_.size() && slot_owner_[(size_t) w] == (int64_t) x) {
            slot_owner_[(size_t) w] = -1;
            slot_used_[(size_t) w]  = 0;
        }
        where_[x] = -1;
    }
}

void * q4_expert_tiers::alloc_host_plain(uint64_t bytes) {
    const size_t n = (size_t) std::max<uint64_t>(bytes, k_al);
    void *       p = nullptr;
#if defined(_WIN32)
    p = _aligned_malloc(n, (size_t) k_al);
#else
    if (::posix_memalign(&p, (size_t) k_al, n) != 0) {
        p = nullptr;
    }
#endif
    if (p == nullptr) {
        throw error("q4_expert_tiers: out of host memory for " + mib(bytes));
    }
    host_mem_.emplace_back(p, (uint64_t) n);
    return p;
}

int q4_expert_tiers::ram_numa_node() const {
#if defined(__linux__) && defined(__NR_get_mempolicy)
    if (!mapped_.empty() && mapped_[0].first != nullptr) {
        int node = -1;
        // MPOL_F_NODE (1) | MPOL_F_ADDR (2) = 3
        if (syscall(__NR_get_mempolicy, &node, nullptr, 0UL, mapped_[0].first, 3UL) == 0 && node >= 0) {
            return node;
        }
    }
#endif
    return -1;
}

void q4_expert_tiers::release_all() noexcept {
    for (int s = 0; s < 2; ++s) {
        if (pf_pre_ev_[s] >= 0) {
            try { ops_.event_free(pf_pre_ev_[s]); } catch (...) {}
            pf_pre_ev_[s] = -1;
        }
    }
    if (pf_last_comp_ev_ >= 0) {
        try { ops_.event_free(pf_last_comp_ev_); } catch (...) {}
        pf_last_comp_ev_ = -1;
    }
    if (vram_ring_ != nullptr) {
        try {
            ops_.release(ring_dev_, vram_ring_, q4_mem::device);
        } catch (...) {
        }
        vram_ring_       = nullptr;
        vram_ring_bytes_ = 0;
        ring_in_vram_    = false;
    }
    if (swap_pin_ != nullptr) {
        try {
            ops_.release(0, swap_pin_, q4_mem::host_pinned);
        } catch (...) {
        }
        swap_pin_       = nullptr;
        swap_pin_bytes_ = 0;
    }
    dma_buf_   = nullptr;
    dma_bytes_ = 0;
    for (auto it = mapped_.rbegin(); it != mapped_.rend(); ++it) {
        try {
            ops_.release(dev_, it->first, q4_mem::host_mapped);
        } catch (...) {
        }
    }
    mapped_.clear();
    pinned_ = 0;
    for (auto it = host_mem_.rbegin(); it != host_mem_.rend(); ++it) {
#if defined(_WIN32)
        _aligned_free(it->first);
#else
        std::free(it->first);
#endif
    }
    host_mem_.clear();
}

void * q4_expert_tiers::pin(uint64_t bytes) {
    const uint64_t n = std::max<uint64_t>(bytes, 16);
    if (pin_cap_ != UINT64_MAX && pinned_ + n > pin_cap_) {
        throw error("q4_expert_tiers: " + mib(n) + " more would pass the pin cap of " + mib(pin_cap_));
    }
    void * p = ops_.alloc(dev_, (size_t) n, q4_mem::host_mapped);
    mapped_.emplace_back(p, n);
    pinned_ += n;
    return p;
}

void q4_expert_tiers::unpin(void * p) {
    for (auto it = mapped_.begin(); it != mapped_.end(); ++it) {
        if (it->first == p) {
            pinned_ -= it->second;
            mapped_.erase(it);
            ops_.release(dev_, p, q4_mem::host_mapped);
            return;
        }
    }
}

void * q4_expert_tiers::map_alloc(uint64_t bytes) {
    void * p = pin(bytes);
    map_bytes_ += bytes;
    return p;
}

void q4_expert_tiers::write_table(const q4_launch & l, table & t) {
    const size_t bytes = t.addr.size() * sizeof(const uint8_t *);
    if (t.dtable_pin != nullptr) {
        const uint8_t ** dst = t.dtable_pin + (size_t) (t.dtable_slot & 15u) * t.addr.size();
        t.dtable_slot        = (t.dtable_slot + 1u) & 15u;
        std::memcpy(dst, t.addr.data(), bytes);
        ops_.copy(l, t.dtable, dst, bytes);
    } else {
        ops_.copy(l, t.dtable, t.addr.data(), bytes);
    }
    if (t.lane_dtable != nullptr) {
        std::vector<const uint8_t *> a = t.addr;
        const size_t                 x0 = (size_t) t.layer * n_expert_;
        for (size_t e = 0; e < a.size(); ++e) {
            if (tier_[x0 + e] == q4w_tier::ram) {
                a[e] = nullptr;
            }
        }
        ops_.copy(l, t.lane_dtable, a.data(), bytes);
    }
}

void q4_expert_tiers::prepare(const q4_launch & l, int il, const int32_t * sel, int64_t n, bool count_picks) {
    if (il < 0 || (uint32_t) il >= n_planned_) {
        throw error("q4_expert_tiers: layer " + std::to_string(il) + " is not planned");
    }
    ++calls_;
    const size_t x0 = (size_t) il * n_expert_;
    for (int64_t s = 0; s < n; ++s) {
        if (sel[s] < 0 || (uint32_t) sel[s] >= n_expert_) {
            throw error("q4_expert_tiers: expert " + std::to_string(sel[s]) + " is out of range");
        }
        if (count_picks) {
            ++counts_[x0 + (size_t) sel[s]];
        }
    }
    if (ring_slots_ == 0 || layer_tabs_[(size_t) il].empty()) {
        return;
    }
    // the drive or WSL2-unpinned experts asked for, once each: hits keep their slot; misses take a free slot or the
    // least recently used one of an earlier call
    std::vector<int32_t> miss;
    int32_t              n_hits_call = 0;
    for (int64_t s = 0; s < n; ++s) {
        const size_t x         = x0 + (size_t) sel[s];
        const bool   is_file   = (tier_[x] == q4w_tier::file);
        const bool   is_unp    = (tier_[x] == q4w_tier::ram) && !unpinned_.empty() && unpinned_[x] != 0;
        if (!is_file && !is_unp) {
            continue;
        }
        const int32_t w = where_[x];
        if (w >= 0 && slot_used_[(size_t) w] == calls_) {
            continue;  // asked for twice in this call
        }
        if (is_file) {
            ++lookups_;
        }
        if (w >= 0) {
            if (is_file) {
                ++hits_;
            }
            ++n_hits_call;
            slot_used_[(size_t) w] = calls_;
        } else if (std::find(miss.begin(), miss.end(), sel[s]) == miss.end()) {
            miss.push_back(sel[s]);
        } else if (is_file) {
            --lookups_;
        }
    }
    if (miss.empty()) {
        return;
    }
    ops_.sync(l);  // the work queued before may still read the slots about to be reused
    std::vector<uint8_t> synced((size_t) std::max(1, plan_.n_dev), 0);
    if (l.dev >= 0 && (size_t) l.dev < synced.size()) {
        synced[(size_t) l.dev] = 1;
    }
    std::vector<uint8_t> dirty(tabs_.size(), 0);
    auto evict_slot = [&](int32_t k) {
        const int64_t old = slot_owner_[(size_t) k];
        if (old < 0) {
            return;
        }
        const uint32_t oil = (uint32_t) (old / n_expert_), oe = (uint32_t) (old % n_expert_);
        const int      odev = oil < plan_.layer_dev.size() ? plan_.layer_dev[oil] : 0;
        if (odev >= 0 && (size_t) odev < synced.size() && !synced[(size_t) odev]) {
            ops_.sync(q4_launch{odev, q4_queue_compute});
            synced[(size_t) odev] = 1;
        }
        for (size_t ti : layer_tabs_[oil]) {
            tabs_[ti].addr[oe] = nullptr;
            dirty[ti]          = 1;
        }
        where_[(size_t) old]    = -1;
        slot_owner_[(size_t) k] = -1;
    };
    auto src_for = [&](const table & tb, size_t e) -> const uint8_t * {
        const uint8_t * p = host_ptr(tb, e);
        return p != nullptr ? p : tb.t->expert_host_src(e);
    };

    if (ring_in_vram_) {
        if (n_hits_call > 0 && n_hits_call <= 16 && miss.size() >= 16) {
            std::vector<int32_t> all_u;
            all_u.reserve(miss.size() + (size_t) n_hits_call);
            for (int64_t s = 0; s < n; ++s) {
                const size_t x = x0 + (size_t) sel[s];
                if ((tier_[x] == q4w_tier::file || (tier_[x] == q4w_tier::ram && !unpinned_.empty() && unpinned_[x] != 0)) &&
                    std::find(all_u.begin(), all_u.end(), sel[s]) == all_u.end()) {
                    all_u.push_back(sel[s]);
                }
            }
            if ((int32_t) all_u.size() <= ring_slots_) {
                for (int32_t e : all_u) {
                    evict_ring(x0 + (size_t) e);
                }
                miss        = std::move(all_u);
                n_hits_call = 0;
            }
        }
        const int32_t n_miss = (int32_t) miss.size();
        if (n_miss > ring_slots_) {
            throw error("q4_expert_tiers: the staging ring has no free slot (" + std::to_string(ring_slots_) + " slots)");
        }
        if (n_miss >= 16 && n_hits_call == 0) {
            // Contiguous prompt-layer blast: place miss[0..n_miss-1] in slots [0..n_miss-1] and DMA in <=64 MiB batches
            for (int32_t i = 0; i < n_miss; ++i) {
                evict_slot(i);
                const int32_t e    = miss[(size_t) i];
                uint8_t *     slot = slot_[(size_t) i];
                for (size_t ti : layer_tabs_[(size_t) il]) {
                    tabs_[ti].addr[(size_t) e] = slot + tabs_[ti].off;
                    dirty[ti]                  = 1;
                }
                slot_owner_[(size_t) i] = (int64_t) (x0 + (size_t) e);
                slot_used_[(size_t) i]  = calls_;
                where_[x0 + (size_t) e] = i;
            }
            const int32_t batch_slots = std::max<int32_t>(1, (int32_t) (dma_bytes_ / slot_bytes_));
            std::vector<copy_job> jobs;
            for (int32_t b0 = 0; b0 < n_miss; b0 += batch_slots) {
                const int32_t b1 = std::min(n_miss, b0 + batch_slots);
                jobs.clear();
                for (int32_t i = b0; i < b1; ++i) {
                    const int32_t e   = miss[(size_t) i];
                    uint8_t *     dst = dma_buf_ + (uint64_t) (i - b0) * slot_bytes_;
                    for (size_t ti : layer_tabs_[(size_t) il]) {
                        const table & tb = tabs_[ti];
                        jobs.push_back({dst + tb.off, src_for(tb, (size_t) e), tb.t->expert_size((size_t) e)});
                    }
                }
                run_copies(jobs, threads_, false);
                ops_.copy(l, vram_ring_ + (uint64_t) b0 * slot_bytes_, dma_buf_,
                          (size_t) ((uint64_t) (b1 - b0) * slot_bytes_));
                if (b1 < n_miss) {
                    ops_.sync(l);
                }
            }
        } else {
            // Small-miss LRU staging into VRAM ring via pinned dma_buf_
            const int32_t batch_slots = std::max<int32_t>(1, (int32_t) (dma_bytes_ / slot_bytes_));
            std::vector<int32_t> picked((size_t) n_miss, -1);
            for (int32_t i = 0; i < n_miss; ++i) {
                const int32_t e    = miss[(size_t) i];
                int32_t       best = -1;
                uint64_t      when = UINT64_MAX;
                for (int32_t k = 0; k < ring_slots_; ++k) {
                    if (slot_owner_[(size_t) k] < 0) {
                        best = k;
                        break;
                    }
                    if (slot_used_[(size_t) k] < calls_ && slot_used_[(size_t) k] < when) {
                        best = k;
                        when = slot_used_[(size_t) k];
                    }
                }
                if (best < 0) {
                    throw error("q4_expert_tiers: the staging ring has no free slot (" + std::to_string(ring_slots_) +
                                " slots)");
                }
                evict_slot(best);
                picked[(size_t) i] = best;
                uint8_t * slot     = slot_[(size_t) best];
                for (size_t ti : layer_tabs_[(size_t) il]) {
                    tabs_[ti].addr[(size_t) e] = slot + tabs_[ti].off;
                    dirty[ti]                  = 1;
                }
                slot_owner_[(size_t) best] = (int64_t) (x0 + (size_t) e);
                slot_used_[(size_t) best]  = calls_;
                where_[x0 + (size_t) e]    = best;
            }
            const size_t copy_bytes = (size_t) std::min<uint64_t>(slot_bytes_, layer_bytes_[(size_t) il]);
            std::vector<copy_job> jobs;
            for (int32_t b0 = 0; b0 < n_miss; b0 += batch_slots) {
                const int32_t b1 = std::min(n_miss, b0 + batch_slots);
                if (b1 - b0 >= 8) {
                    jobs.clear();
                    for (int32_t i = b0; i < b1; ++i) {
                        const int32_t e   = miss[(size_t) i];
                        uint8_t *     dst = dma_buf_ + (uint64_t) (i - b0) * slot_bytes_;
                        for (size_t ti : layer_tabs_[(size_t) il]) {
                            const table & tb = tabs_[ti];
                            jobs.push_back({dst + tb.off, src_for(tb, (size_t) e), tb.t->expert_size((size_t) e)});
                        }
                    }
                    run_copies(jobs, threads_, false);
                    for (int32_t i = b0; i < b1; ++i) {
                        uint8_t * dst = dma_buf_ + (uint64_t) (i - b0) * slot_bytes_;
                        ops_.copy(l, slot_[(size_t) picked[(size_t) i]], dst, copy_bytes);
                    }
                } else {
                    for (int32_t i = b0; i < b1; ++i) {
                        const int32_t e   = miss[(size_t) i];
                        uint8_t *     dst = dma_buf_ + (uint64_t) (i - b0) * slot_bytes_;
                        for (size_t ti : layer_tabs_[(size_t) il]) {
                            const table & tb = tabs_[ti];
                            std::memcpy(dst + tb.off, src_for(tb, (size_t) e), (size_t) tb.t->expert_size((size_t) e));
                        }
                        ops_.copy(l, slot_[(size_t) picked[(size_t) i]], dst, copy_bytes);
                    }
                }
                if (b1 < n_miss) {
                    ops_.sync(l);
                }
            }
        }
    } else {
        std::vector<copy_job> jobs;
        for (int32_t e : miss) {
            int32_t  best = -1;
            uint64_t when = UINT64_MAX;
            for (int32_t k = 0; k < ring_slots_; ++k) {
                if (slot_owner_[(size_t) k] < 0) {
                    best = k;
                    break;
                }
                if (slot_used_[(size_t) k] < calls_ && slot_used_[(size_t) k] < when) {
                    best = k;
                    when = slot_used_[(size_t) k];
                }
            }
            if (best < 0) {
                throw error("q4_expert_tiers: the drive ring has no free slot (" + std::to_string(ring_slots_) +
                            " slots)");
            }
            evict_slot(best);
            uint8_t * slot = slot_[(size_t) best];
            for (size_t ti : layer_tabs_[(size_t) il]) {
                table &        tb = tabs_[ti];
                const uint64_t sb = tb.t->expert_size((size_t) e);
                jobs.push_back({slot + tb.off, src_for(tb, (size_t) e), sb});
                tb.addr[(size_t) e] = slot + tb.off;
                dirty[ti]           = 1;
            }
            slot_owner_[(size_t) best] = (int64_t) (x0 + (size_t) e);
            slot_used_[(size_t) best]  = calls_;
            where_[x0 + (size_t) e]    = best;
        }
        run_copies(jobs, threads_, plan_.drop_mmap);
    }
    for (size_t ti = 0; ti < tabs_.size(); ++ti) {
        if (dirty[ti]) {
            write_table(q4_launch{tabs_[ti].dev, q4_queue_compute}, tabs_[ti]);
        }
    }
}

const uint8_t * q4_expert_tiers::expert(const void * t, int64_t e) const {
    const auto it = by_table_.find(t);
    if (it == by_table_.end() || e < 0 || (uint64_t) e >= n_expert_) {
        throw error("q4_expert_tiers: not an expert table of these tiers, or expert " + std::to_string(e));
    }
    const uint8_t * p = host_ptr(tabs_[it->second], (size_t) e);
    if (p == nullptr) {
        throw error("q4_expert_tiers: expert " + std::to_string(e) + " of layer " +
                    std::to_string(tabs_[it->second].layer) + " has no device address (not prepared)");
    }
    return p;
}

uint32_t q4_expert_tiers::init_lend_pool(const q4_launch & l, uint8_t * slab, uint64_t slab_bytes,
                                         const std::vector<uint32_t> & hot) {
    lend_slab_  = slab;
    lend_bytes_ = 0;
    lent_       = false;
    lend_entries_.clear();
    lend_dirty_tabs_.clear();
    if (slab == nullptr || slab_bytes == 0 || n_[1] == 0) {
        return 0;
    }
    const size_t n_all = (size_t) n_planned_ * n_expert_;
    std::vector<uint32_t> order;
    if (hot.size() == n_all) {
        order = hot;
    } else {
        order.reserve(n_all);
        for (uint32_t e = 0; e < n_expert_; ++e) {
            for (uint32_t il = 0; il < n_planned_; ++il) {
                order.push_back(il * n_expert_ + e);
            }
        }
    }
    std::vector<uint8_t> dirty(tabs_.size(), 0);
    uint64_t             at = 0;
    for (uint32_t x : order) {
        if (x >= n_all || tier_[x] != q4w_tier::ram) {
            continue;
        }
        const uint32_t il = x / n_expert_;
        const uint32_t e  = x % n_expert_;
        const uint64_t lb = layer_bytes_[il];
        if (lb == 0 || layer_tabs_[il].empty()) {
            continue;
        }
        if (at + lb > slab_bytes) {
            continue;
        }
        lend_entry ent;
        ent.il       = il;
        ent.e        = e;
        ent.vram_off = at;
        ent.ram_ptrs.reserve(layer_tabs_[il].size());
        bool ok = true;
        for (size_t ti : layer_tabs_[il]) {
            const uint8_t * rp = tabs_[ti].host_addr[e] != nullptr ? tabs_[ti].host_addr[e] : tabs_[ti].addr[e];
            if (rp == nullptr) {
                ok = false;
                break;
            }
            ent.ram_ptrs.push_back(rp);
        }
        if (!ok) {
            continue;
        }
        for (size_t k = 0; k < layer_tabs_[il].size(); ++k) {
            const size_t ti = layer_tabs_[il][k];
            table &      tb = tabs_[ti];
            uint8_t *    vp = slab + at + tb.off;
            ops_.copy(l, vp, ent.ram_ptrs[k], (size_t) tb.eb);
            tb.addr[e] = vp;
            dirty[ti]  = 1;
        }
        tier_[x] = q4w_tier::vram;
        for (q4w_views * v : {&plan_.host, &plan_.dev}) {
            if (il < v->layers.size() && e < v->layers[il].expert_tier.size()) {
                v->layers[il].expert_tier[e] = q4w_tier::vram;
            }
        }
        --n_[1];
        ++n_[0];
        at += lb;
        if (!lru_is_lent_.empty()) {
            lru_is_lent_[(size_t) ent.il * n_expert_ + ent.e] = 1;
        }
        lend_entries_.push_back(std::move(ent));
    }
    if (lend_entries_.empty()) {
        return 0;
    }
    lend_bytes_ = at;
    for (size_t ti = 0; ti < tabs_.size(); ++ti) {
        if (dirty[ti]) {
            lend_dirty_tabs_.push_back(ti);
            write_table(l, tabs_[ti]);
        }
    }
    ops_.sync(l);
    return (uint32_t) lend_entries_.size();
}

void q4_expert_tiers::lend(const q4_launch & l) {
    if (lend_entries_.empty() || lent_) {
        return;
    }
    for (const lend_entry & ent : lend_entries_) {
        const auto & ltabs = layer_tabs_[ent.il];
        for (size_t k = 0; k < ltabs.size(); ++k) {
            tabs_[ltabs[k]].addr[ent.e] = (cpu_ram_lane_ && !gpu_pf_ram_) ? nullptr : ent.ram_ptrs[k];
        }
    }
    for (size_t ti : lend_dirty_tabs_) {
        write_table(l, tabs_[ti]);
    }
    lent_ = true;
}

void q4_expert_tiers::reclaim(const q4_launch & l) {
    for (int s = 0; s < 2; ++s) {
        if (pf_pre_ev_[s] >= 0) {
            ops_.event_free(pf_pre_ev_[s]);
            pf_pre_ev_[s] = -1;
        }
    }
    pf_pre_il_ = -1;
    if (pf_last_comp_ev_ >= 0) {
        ops_.event_free(pf_last_comp_ev_);
        pf_last_comp_ev_ = -1;
    }
    if (lend_entries_.empty() || !lent_) {
        return;
    }
    bool have_pf = false;
    if (lru_on_ && pf_counts_dirty_ && pf_cnt_pin_ != nullptr) {
        ops_.sync(l);
        for (size_t i = 0; i < pf_counts_.size(); ++i) {
            pf_counts_[i] += (uint64_t) std::max<int32_t>(0, pf_cnt_pin_[i]);
            pf_cnt_pin_[i] = 0;
        }
        pf_counts_dirty_ = false;
        have_pf          = true;
        // Reassign lend_entries_ per layer to the hottest RAM experts from prefill counts BEFORE copying into lend_slab_!
        std::vector<std::vector<size_t>> by_il(n_planned_);
        for (size_t idx = 0; idx < lend_entries_.size(); ++idx) {
            if (lend_entries_[idx].il < n_planned_) {
                by_il[lend_entries_[idx].il].push_back(idx);
            }
        }
        for (uint32_t il = 0; il < n_planned_; ++il) {
            const auto & lidxs = by_il[il];
            const auto & ltabs = layer_tabs_[il];
            if (lidxs.empty() || ltabs.empty()) {
                continue;
            }
            const table & t0 = tabs_[ltabs[0]];
            std::vector<std::pair<uint64_t, uint32_t>> cands;
            cands.reserve(n_expert_);
            for (uint32_t e = 0; e < n_expert_; ++e) {
                if (t0.addr[e] == nullptr && t0.host_addr[e] != nullptr) {
                    cands.emplace_back(pf_counts_[(size_t) il * n_expert_ + e], e);
                }
            }
            if (cands.size() < lidxs.size()) {
                continue;
            }
            std::sort(cands.begin(), cands.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
            for (size_t idx : lidxs) {
                lru_is_lent_[(size_t) il * n_expert_ + lend_entries_[idx].e] = 0;
            }
            for (size_t s = 0; s < lidxs.size(); ++s) {
                lend_entry &   ent   = lend_entries_[lidxs[s]];
                const uint32_t new_e = cands[s].second;
                ent.e                = new_e;
                ent.ram_ptrs.resize(ltabs.size());
                for (size_t k = 0; k < ltabs.size(); ++k) {
                    ent.ram_ptrs[k] = tabs_[ltabs[k]].host_addr[new_e];
                }
                lru_is_lent_[(size_t) il * n_expert_ + new_e] = 1;
            }
        }
    }
    for (const lend_entry & ent : lend_entries_) {
        const auto & ltabs = layer_tabs_[ent.il];
        for (size_t k = 0; k < ltabs.size(); ++k) {
            table &   tb = tabs_[ltabs[k]];
            uint8_t * vp = lend_slab_ + ent.vram_off + tb.off;
            ops_.copy(l, vp, ent.ram_ptrs[k], (size_t) tb.eb);
            tb.addr[ent.e] = vp;
        }
    }
    for (size_t ti : lend_dirty_tabs_) {
        write_table(l, tabs_[ti]);
    }
    lent_ = false;
    // Warm non-lent VRAM slots with the remaining hottest experts seen during prefill so decode starts at high hit rate!
    if (have_pf) {
        const q4_launch l_copy{dev_, q4_queue_copy};
        for (uint32_t il = 0; il < n_planned_; ++il) {
            const auto & ltabs = layer_tabs_[il];
            auto &       vlist = lru_vram_[il];
            if (ltabs.empty() || vlist.empty()) {
                continue;
            }
            table & t0 = tabs_[ltabs[0]];
            std::vector<std::pair<uint64_t, uint32_t>> hot_ram;
            std::vector<std::pair<uint64_t, size_t>>   cold_vram;
            for (uint32_t e = 0; e < n_expert_; ++e) {
                const size_t x = (size_t) il * n_expert_ + e;
                if (t0.addr[e] == nullptr && t0.host_addr[e] != nullptr && !lru_is_lent_[x] && pf_counts_[x] > 0) {
                    hot_ram.emplace_back(pf_counts_[x], e);
                }
            }
            for (size_t idx = 0; idx < vlist.size(); ++idx) {
                const uint32_t ve = vlist[idx];
                const size_t   vx = (size_t) il * n_expert_ + ve;
                if (!lru_is_lent_[vx]) {
                    cold_vram.emplace_back(pf_counts_[vx], idx);
                }
            }
            if (hot_ram.empty() || cold_vram.empty()) {
                continue;
            }
            std::sort(hot_ram.begin(), hot_ram.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
            std::sort(cold_vram.begin(), cold_vram.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
            const size_t n_swap = std::min<size_t>(std::min(hot_ram.size(), cold_vram.size()), 64);
            size_t       did    = 0;
            for (size_t s = 0; s < n_swap; ++s) {
                if (hot_ram[s].first <= cold_vram[s].first) {
                    break;
                }
                const uint32_t miss_e     = hot_ram[s].second;
                const size_t   victim_idx = cold_vram[s].second;
                const uint32_t evict_e    = vlist[victim_idx];
                for (size_t ti : ltabs) {
                    table &         tb       = tabs_[ti];
                    uint8_t *       vram_ptr = const_cast<uint8_t *>(tb.addr[evict_e]);
                    const uint8_t * miss_ram = tb.host_addr[miss_e];
                    ops_.copy(l_copy, vram_ptr, miss_ram, (size_t) tb.eb);
                    tb.addr[miss_e]  = vram_ptr;
                    tb.addr[evict_e] = nullptr;
                    if (tb.host_addr[evict_e] == nullptr) {
                        tb.host_addr[evict_e] = tb.t->t->data + (uint64_t) evict_e * tb.eb;
                    }
                }
                vlist[victim_idx]                          = miss_e;
                lru_ts_[(size_t) il * n_expert_ + miss_e]  = ++lru_clock_;
                ++did;
            }
            if (did > 0) {
                for (size_t ti : ltabs) {
                    write_table(l_copy, tabs_[ti]);
                }
                if (lru_ev_done_[il] >= 0) {
                    ops_.event_free(lru_ev_done_[il]);
                }
                lru_ev_done_[il] = ops_.event_record(l_copy);
            }
        }
        std::fill(pf_counts_.begin(), pf_counts_.end(), 0);
    }
}

void q4_expert_tiers::record_pf_counts(const q4_launch & l, int il, const int32_t * dev_counts) {
    if (!lru_on_ || pf_cnt_pin_ == nullptr || dev_counts == nullptr || il < 0 || (uint32_t) il >= n_planned_) {
        return;
    }
    int32_t * dst = pf_cnt_pin_ + (size_t) il * n_expert_;
    // Fold previous chunk's counts (already finished on GPU before this chunk started) before overwriting
    if (pf_counts_dirty_) {
        for (uint32_t e = 0; e < n_expert_; ++e) {
            pf_counts_[(size_t) il * n_expert_ + e] += (uint64_t) std::max<int32_t>(0, dst[e]);
        }
    }
    ops_.copy(l, dst, dev_counts, (size_t) n_expert_ * sizeof(int32_t));
    pf_counts_dirty_ = true;
}

void q4_expert_tiers::set_gpu_pf_ram(const q4_launch & l, bool on) {
    if (!cpu_ram_lane_ || gpu_pf_ram_ == on) {
        return;
    }
    gpu_pf_ram_ = on;
    for (table & tb : tabs_) {
        bool dirty = false;
        for (uint32_t e = 0; e < n_expert_; ++e) {
            if (on) {
                if (tb.addr[e] == nullptr && tb.host_addr[e] != nullptr) {
                    tb.addr[e] = tb.host_addr[e];
                    dirty      = true;
                }
            } else {
                if (tb.host_addr[e] != nullptr && tb.addr[e] == tb.host_addr[e]) {
                    tb.addr[e] = nullptr;
                    dirty      = true;
                }
            }
        }
        if (dirty) {
            write_table(l, tb);
        }
    }
}

void q4_expert_tiers::lru_wait(const q4_launch & l, int il) {
    if (!lru_on_ || il < 0 || (uint32_t) il >= lru_ev_done_.size()) {
        return;
    }
    const int ev = lru_ev_done_[(size_t) il];
    if (ev >= 0) {
        ops_.event_wait(l, ev);
        ops_.event_free(ev);
        lru_ev_done_[(size_t) il] = -1;
    }
}

void q4_expert_tiers::lru_update(const q4_launch & l, int il, const int32_t * sel, int64_t T, int64_t k0,
                                 int64_t k_il) {
    if (!lru_on_ || lent_ || gpu_pf_ram_ || T <= 0 || T > 8 || il < 0 || (uint32_t) il >= n_planned_) {
        return;
    }
    const auto & ltabs = layer_tabs_[(size_t) il];
    auto &       vlist = lru_vram_[(size_t) il];
    if (ltabs.empty() || vlist.empty()) {
        return;
    }
    table & t0 = tabs_[ltabs[0]];
    ++lru_clock_;
    int32_t promotes[2] = {-1, -1};
    int     n_prom      = 0;
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t j = 0; j < k_il; ++j) {
            const int32_t e = sel[t * k0 + j];
            if (e < 0 || (uint32_t) e >= n_expert_) {
                continue;
            }
            const size_t x = (size_t) il * n_expert_ + (size_t) e;
            if (t0.addr[(size_t) e] != nullptr) {
                lru_ts_[x] = lru_clock_;
            } else if (t0.host_addr[(size_t) e] != nullptr && !lru_is_lent_[x]) {
                ++lru_hits_[x];
                if (lru_hits_[x] >= 2 && n_prom < 1) {
                    promotes[n_prom++] = e;
                }
            }
        }
    }
    if (n_prom == 0) {
        return;
    }
    const q4_launch l_copy{dev_, q4_queue_copy};
    bool            started = false;
    for (int pi = 0; pi < n_prom; ++pi) {
        size_t   victim_idx = vlist.size();
        uint64_t min_ts     = UINT64_MAX;
        for (size_t idx = 0; idx < vlist.size(); ++idx) {
            const uint32_t ve = vlist[idx];
            const size_t   vx = (size_t) il * n_expert_ + ve;
            if (lru_is_lent_[vx] || lru_ts_[vx] == lru_clock_) {
                continue;
            }
            if (lru_ts_[vx] < min_ts) {
                min_ts     = lru_ts_[vx];
                victim_idx = idx;
            }
        }
        if (victim_idx >= vlist.size()) {
            break;
        }
        if (!started) {
            const int ev_go = ops_.event_record(l);
            ops_.event_wait(l_copy, ev_go);
            ops_.event_free(ev_go);
            started = true;
        }
        const uint32_t evict_e = vlist[victim_idx];
        const uint32_t miss_e  = (uint32_t) promotes[pi];
        for (size_t ti : ltabs) {
            table &         tb       = tabs_[ti];
            uint8_t *       vram_ptr = const_cast<uint8_t *>(tb.addr[evict_e]);
            const uint8_t * miss_ram = tb.host_addr[miss_e];
            ops_.copy(l_copy, vram_ptr, miss_ram, (size_t) tb.eb);
            tb.addr[miss_e]  = vram_ptr;
            tb.addr[evict_e] = nullptr;
            if (tb.host_addr[evict_e] == nullptr) {
                tb.host_addr[evict_e] = tb.t->t->data + (uint64_t) evict_e * tb.eb;
            }
        }
        vlist[victim_idx]                            = miss_e;
        lru_ts_[(size_t) il * n_expert_ + miss_e]    = lru_clock_;
        lru_hits_[(size_t) il * n_expert_ + miss_e]  = 0;
        lru_hits_[(size_t) il * n_expert_ + evict_e] = 0;
    }
    if (started) {
        for (size_t ti : ltabs) {
            write_table(l_copy, tabs_[ti]);
        }
        if (lru_ev_done_[(size_t) il] >= 0) {
            ops_.event_free(lru_ev_done_[(size_t) il]);
        }
        lru_ev_done_[(size_t) il] = ops_.event_record(l_copy);
    }
}

void q4_expert_tiers::prefetch_ram_experts_pf(const q4_launch & l, int il, const q4w_layer & L, uint8_t * stage_vram,
                                              uint64_t stage_bytes) {
    if (!has_cpu_ram() || stage_vram == nullptr || stage_bytes == 0 || il < 0 || (uint32_t) il >= n_planned_) {
        return;
    }
    // Discard any unconsumed prefetch events
    for (int s = 0; s < 2; ++s) {
        if (pf_pre_ev_[s] >= 0) {
            ops_.event_free(pf_pre_ev_[s]);
            pf_pre_ev_[s] = -1;
        }
    }
    pf_pre_il_ = -1;
    std::vector<size_t> sel_tabs;
    auto add_tab = [&](const void * dtab) {
        if (dtab == nullptr) {
            return;
        }
        auto it = by_table_.find(dtab);
        if (it != by_table_.end()) {
            sel_tabs.push_back(it->second);
        }
    };
    if (L.gate_up_exps.experts != nullptr) {
        add_tab(L.gate_up_exps.experts);
    } else {
        add_tab(L.gate_exps.experts);
        add_tab(L.up_exps.experts);
    }
    if (sel_tabs.empty()) {
        return;
    }
    const table & t0 = tabs_[sel_tabs[0]];
    std::vector<uint32_t> ram_e;
    ram_e.reserve(n_expert_);
    for (uint32_t e = 0; e < n_expert_; ++e) {
        if (t0.addr[e] == nullptr && t0.host_addr[e] != nullptr) {
            ram_e.push_back(e);
        }
    }
    if (ram_e.empty()) {
        return;
    }
    uint64_t eb_pass = 0;
    for (size_t ti : sel_tabs) {
        eb_pass += rup(tabs_[ti].eb, k_al);
    }
    if (eb_pass == 0 || stage_bytes < eb_pass) {
        return;
    }
    const bool      dbl        = stage_bytes >= 2 * eb_pass && ram_e.size() > 1;
    const uint64_t  half_bytes = dbl ? ((stage_bytes / 2u) & ~(k_al - 1u)) : stage_bytes;
    const size_t    B          = std::max<size_t>(1, (size_t) (half_bytes / eb_pass));
    uint8_t * const bufs[2]    = {stage_vram, dbl ? (stage_vram + half_bytes) : stage_vram};
    const q4_launch l_copy{dev_, q4_queue_copy};

    // Wait only for the previous layer's MoE compute (not for this layer's Attention/GDN!) so DMA overlaps Attention/GDN.
    if (pf_last_comp_ev_ >= 0) {
        ops_.event_wait(l_copy, pf_last_comp_ev_);
        ops_.event_free(pf_last_comp_ev_);
        pf_last_comp_ev_ = -1;
    } else {
        const int ev = ops_.event_record(l);
        ops_.event_wait(l_copy, ev);
        ops_.event_free(ev);
    }
    const size_t n_pre = dbl && ram_e.size() > B ? 2u : 1u;
    for (size_t bi = 0; bi < n_pre; ++bi) {
        const size_t i0  = bi * B;
        const size_t i1  = std::min(ram_e.size(), i0 + B);
        uint64_t     off = 0;
        for (size_t i = i0; i < i1; ++i) {
            const uint32_t e = ram_e[i];
            for (size_t ti : sel_tabs) {
                table &   tb  = tabs_[ti];
                uint8_t * dst = bufs[bi] + off;
                ops_.copy(l_copy, dst, tb.host_addr[e], (size_t) tb.eb);
                off += rup(tb.eb, k_al);
            }
        }
        pf_pre_ev_[bi] = ops_.event_record(l_copy);
    }
    pf_pre_il_ = il;
}

void q4_expert_tiers::stage_ram_experts_pf(const q4_launch & l, int il, const q4w_layer & L, uint8_t * stage_vram,
                                           uint64_t stage_bytes, bool down_pass, const std::function<void()> & fn) {
    if (!has_cpu_ram() || stage_vram == nullptr || stage_bytes == 0 || il < 0 || (uint32_t) il >= n_planned_) {
        return;
    }
    lru_wait(l, il);
    std::vector<size_t> sel_tabs;
    auto add_tab = [&](const void * dtab) {
        if (dtab == nullptr) {
            return;
        }
        auto it = by_table_.find(dtab);
        if (it != by_table_.end()) {
            sel_tabs.push_back(it->second);
        }
    };
    if (down_pass) {
        add_tab(L.down_exps.experts);
    } else if (L.gate_up_exps.experts != nullptr) {
        add_tab(L.gate_up_exps.experts);
    } else {
        add_tab(L.gate_exps.experts);
        add_tab(L.up_exps.experts);
    }
    if (sel_tabs.empty()) {
        return;
    }
    const table & t0 = tabs_[sel_tabs[0]];
    std::vector<uint32_t> ram_e;
    ram_e.reserve(n_expert_);
    for (uint32_t e = 0; e < n_expert_; ++e) {
        if (t0.addr[e] == nullptr && t0.host_addr[e] != nullptr) {
            ram_e.push_back(e);
        }
    }
    if (ram_e.empty()) {
        return;
    }
    uint64_t eb_pass = 0;
    for (size_t ti : sel_tabs) {
        eb_pass += rup(tabs_[ti].eb, k_al);
    }
    if (eb_pass == 0 || stage_bytes < eb_pass) {
        return;
    }
    // Double-buffer across q4_queue_copy (DMA) and q4_queue_compute (Tensor Cores) when >= 2 experts fit!
    const bool      dbl       = stage_bytes >= 2 * eb_pass && ram_e.size() > 1;
    const uint64_t  half_bytes = dbl ? ((stage_bytes / 2u) & ~(k_al - 1u)) : stage_bytes;
    const size_t    B          = std::max<size_t>(1, (size_t) (half_bytes / eb_pass));
    uint8_t * const bufs[2]    = {stage_vram, dbl ? (stage_vram + half_bytes) : stage_vram};
    const q4_launch l_copy{dev_, q4_queue_copy};

    std::vector<std::vector<const uint8_t *>> saved(sel_tabs.size());
    for (size_t k = 0; k < sel_tabs.size(); ++k) {
        saved[k] = tabs_[sel_tabs[k]].addr;
    }
    std::vector<std::pair<size_t, size_t>> batches;
    for (size_t i0 = 0; i0 < ram_e.size(); i0 += B) {
        batches.emplace_back(i0, std::min(ram_e.size(), i0 + B));
    }
    auto enqueue_dma = [&](size_t bi, int slot) {
        uint64_t off = 0;
        for (size_t i = batches[bi].first; i < batches[bi].second; ++i) {
            const uint32_t e = ram_e[i];
            for (size_t ti : sel_tabs) {
                table &   tb  = tabs_[ti];
                uint8_t * dst = bufs[slot] + off;
                ops_.copy(l_copy, dst, tb.host_addr[e], (size_t) tb.eb);
                off += rup(tb.eb, k_al);
            }
        }
    };
    auto set_batch_addrs = [&](size_t bi, int slot) {
        for (size_t ti : sel_tabs) {
            std::fill(tabs_[ti].addr.begin(), tabs_[ti].addr.end(), nullptr);
        }
        uint64_t off = 0;
        for (size_t i = batches[bi].first; i < batches[bi].second; ++i) {
            const uint32_t e = ram_e[i];
            for (size_t ti : sel_tabs) {
                table & tb = tabs_[ti];
                tb.addr[e] = bufs[slot] + off;
                off += rup(tb.eb, k_al);
            }
        }
        for (size_t ti : sel_tabs) {
            write_table(l, tabs_[ti]);
        }
    };

    int ev_dma[2]  = {-1, -1};
    int ev_comp[2] = {-1, -1};
    bool pre_hit[2] = {false, false};
    if (!down_pass && pf_pre_il_ == il) {
        for (int s = 0; s < 2; ++s) {
            if (pf_pre_ev_[s] >= 0) {
                ev_dma[s]     = pf_pre_ev_[s];
                pf_pre_ev_[s] = -1;
                pre_hit[s]    = true;
            }
        }
        pf_pre_il_ = -1;
    }
    if (!pre_hit[0]) {
        // Ensure q4_queue_copy waits for any prior compute work using stage_vram before batch 0 DMA
        const int ev_start = ops_.event_record(l);
        ops_.event_wait(l_copy, ev_start);
        ops_.event_free(ev_start);
        enqueue_dma(0, 0);
        ev_dma[0] = ops_.event_record(l_copy);
    }

    for (size_t bi = 0; bi < batches.size(); ++bi) {
        const int cur  = dbl ? (int) (bi & 1u) : 0;
        const int next = dbl ? (1 - cur) : 0;
        // Start DMA of batch bi+1 on q4_queue_copy BEFORE compute of batch bi starts on q4_queue_compute!
        // (Skip if batch 1 was already prefetched during Attention/GDN.)
        if (dbl && bi + 1 < batches.size() && !(bi == 0 && pre_hit[1])) {
            if (ev_comp[next] >= 0) {
                ops_.event_wait(l_copy, ev_comp[next]);
                ops_.event_free(ev_comp[next]);
                ev_comp[next] = -1;
            }
            enqueue_dma(bi + 1, next);
            ev_dma[next] = ops_.event_record(l_copy);
        }
        // Compute waits for batch bi's DMA to finish, then runs Tensor Cores while batch bi+1 DMAs!
        ops_.event_wait(l, ev_dma[cur]);
        ops_.event_free(ev_dma[cur]);
        ev_dma[cur] = -1;
        set_batch_addrs(bi, cur);
        fn();
        if (dbl && bi + 2 < batches.size()) {
            ev_comp[cur] = ops_.event_record(l);
        } else if (!dbl && bi + 1 < batches.size()) {
            const int ev_c = ops_.event_record(l);
            ops_.event_wait(l_copy, ev_c);
            ops_.event_free(ev_c);
            enqueue_dma(bi + 1, 0);
            ev_dma[0] = ops_.event_record(l_copy);
        }
    }
    for (int s = 0; s < 2; ++s) {
        if (ev_dma[s] >= 0) ops_.event_free(ev_dma[s]);
        if (ev_comp[s] >= 0) ops_.event_free(ev_comp[s]);
    }
    if (down_pass) {
        if (pf_last_comp_ev_ >= 0) {
            ops_.event_free(pf_last_comp_ev_);
        }
        pf_last_comp_ev_ = ops_.event_record(l);
    }
    for (size_t k = 0; k < sel_tabs.size(); ++k) {
        tabs_[sel_tabs[k]].addr = std::move(saved[k]);
        write_table(l, tabs_[sel_tabs[k]]);
    }
}

bool q4_expert_tiers::compute_cpu_ram(int il, const q4w_layer & L, const int32_t * sel, int64_t T, int64_t k0,
                                      int64_t k_il, const float * cur_h, int64_t E, int64_t nff, float * lane_h,
                                      q4::thread_pool * pool) const {
    if (!has_cpu_ram() || L.down_exps.experts == nullptr || T <= 0 || k_il <= 0) {
        return false;
    }
    const auto it_dn = by_table_.find(L.down_exps.experts);
    if (it_dn == by_table_.end()) {
        return false;
    }
    const table & dn_tab = tabs_[it_dn->second];
    const bool    merged = L.gate_up_exps.experts != nullptr;
    const table * gu_tab = nullptr;
    const table * gt_tab = nullptr;
    const table * up_tab = nullptr;
    if (merged) {
        const auto it = by_table_.find(L.gate_up_exps.experts);
        if (it == by_table_.end()) {
            return false;
        }
        gu_tab = &tabs_[it->second];
    } else {
        const auto itg = by_table_.find(L.gate_exps.experts);
        const auto itu = by_table_.find(L.up_exps.experts);
        if (itg == by_table_.end() || itu == by_table_.end()) {
            return false;
        }
        gt_tab = &tabs_[itg->second];
        up_tab = &tabs_[itu->second];
    }

    // Group active CPU-lane slots by expert id
    struct grp {
        int32_t              e = 0;
        std::vector<int32_t> slots;  // slot = t * k0 + j
        std::vector<int32_t> toks;   // t
        int64_t              s0 = 0; // first packed slot in act_buf
    };
    std::vector<int32_t> exp_to_grp(n_expert_, -1);
    std::vector<grp>     grps;
    int64_t              total_slots = 0;

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    // Ultra-fast zero-allocation path for T == 1 BF16 decode (no act_rows, no std::vector heap allocs per layer!)
    if (T == 1 && k_il <= 16 && bf16_avx2_fma_ok() && L.down_exps.type == q4::T_BF16 &&
        (merged ? L.gate_up_exps.type == q4::T_BF16
                : (L.gate_exps.type == q4::T_BF16 && L.up_exps.type == q4::T_BF16))) {
        int32_t ram_e[16], ram_slot[16];
        int     n_ram = 0;
        for (int64_t j = 0; j < k_il; ++j) {
            const int32_t e = sel[j];
            if (e < 0 || (uint32_t) e >= n_expert_) {
                continue;
            }
            if (dn_tab.addr[(size_t) e] != nullptr || dn_tab.host_addr[(size_t) e] == nullptr) {
                continue;
            }
            ram_e[n_ram]    = e;
            ram_slot[n_ram] = (int32_t) j;
            ++n_ram;
        }
        if (n_ram == 0) {
            return false;
        }
        const size_t act_need = (size_t) (n_ram * nff);
        if (cpu_act_buf_.size() < act_need) {
            cpu_act_buf_.resize(act_need);
        }
        float * const  act_data = cpu_act_buf_.data();
        const uint64_t gt_rb    = merged ? L.gate_up_exps.row_bytes : L.gate_exps.row_bytes;
        const uint64_t up_rb    = merged ? L.gate_up_exps.row_bytes : L.up_exps.row_bytes;
        const uint64_t dn_rb    = L.down_exps.row_bytes;
        auto run_for1 = [&](int64_t n_tasks, const std::function<void(int64_t, int64_t)> & fn) {
            if (pool != nullptr && pool->size() > 1 && n_tasks > 1) {
                pool->parallel_for(n_tasks, fn, 1);
            } else {
                fn(0, n_tasks);
            }
        };
        constexpr int64_t k_ff_tile  = 8;
        const int64_t     n_ff_tiles = (nff + k_ff_tile - 1) / k_ff_tile;
        run_for1((int64_t) n_ram * n_ff_tiles, [&](int64_t b0, int64_t b1) {
            for (int64_t idx = b0; idx < b1; ++idx) {
                const int       gi     = (int) (idx / n_ff_tiles);
                const int32_t   e      = ram_e[gi];
                const int64_t   r0     = (idx % n_ff_tiles) * k_ff_tile;
                const int64_t   nr     = std::min(k_ff_tile, nff - r0);
                const uint8_t * g_base = merged ? gu_tab->host_addr[(size_t) e] : gt_tab->host_addr[(size_t) e];
                const uint8_t * u_base = merged ? (gu_tab->host_addr[(size_t) e] + (uint64_t) nff * gt_rb)
                                                : up_tab->host_addr[(size_t) e];
                bf16_gate_up_silu_4x1_avx2(g_base + (uint64_t) r0 * gt_rb, (size_t) gt_rb,
                                           u_base + (uint64_t) r0 * up_rb, (size_t) up_rb, nr, cur_h, E,
                                           act_data + (int64_t) gi * nff + r0);
            }
        });
        constexpr int64_t k_e_tile  = 16;
        const int64_t     n_e_tiles = (E + k_e_tile - 1) / k_e_tile;
        run_for1((int64_t) n_ram * n_e_tiles, [&](int64_t b0, int64_t b1) {
            for (int64_t idx = b0; idx < b1; ++idx) {
                const int       gi     = (int) (idx / n_e_tiles);
                const int32_t   e      = ram_e[gi];
                const int64_t   r0     = (idx % n_e_tiles) * k_e_tile;
                const int64_t   nr     = std::min(k_e_tile, E - r0);
                const uint8_t * d_base = dn_tab.host_addr[(size_t) e];
                bf16_gemv_8x1_avx2(d_base + (uint64_t) r0 * dn_rb, (size_t) dn_rb, nr,
                                   act_data + (int64_t) gi * nff, nff, lane_h + (int64_t) ram_slot[gi] * E + r0);
            }
        });
        return true;
    }
#endif

    for (int64_t t = 0; t < T; ++t) {
        for (int64_t j = 0; j < k_il; ++j) {
            const int32_t e = sel[t * k0 + j];
            if (e < 0 || (uint32_t) e >= n_expert_) {
                continue;
            }
            if (dn_tab.addr[(size_t) e] != nullptr || dn_tab.host_addr[(size_t) e] == nullptr) {
                continue;  // resident in VRAM or not in RAM tier
            }
            int32_t gi = exp_to_grp[(size_t) e];
            if (gi < 0) {
                gi                     = (int32_t) grps.size();
                exp_to_grp[(size_t) e] = gi;
                grps.push_back(grp{e, {}, {}, 0});
            }
            grps[(size_t) gi].slots.push_back((int32_t) (t * k0 + j));
            grps[(size_t) gi].toks.push_back((int32_t) t);
            ++total_slots;
        }
    }
    if (total_slots == 0) {
        return false;
    }
    int64_t packed = 0;
    for (grp & g : grps) {
        g.s0 = packed;
        packed += (int64_t) g.slots.size();
    }

    const q4::cpu::lane & ln     = q4::cpu::default_lane();
    const uint32_t        gt_ty  = merged ? L.gate_up_exps.type : L.gate_exps.type;
    const uint32_t        up_ty  = merged ? L.gate_up_exps.type : L.up_exps.type;
    const uint32_t        dn_ty  = L.down_exps.type;
    const uint64_t        gt_rb  = merged ? L.gate_up_exps.row_bytes : L.gate_exps.row_bytes;
    const uint64_t        up_rb  = merged ? L.gate_up_exps.row_bytes : L.up_exps.row_bytes;
    const uint64_t        dn_rb  = L.down_exps.row_bytes;

    const q4::cpu::act_format fmt_gt = q4::cpu::act_format_of(gt_ty);
    const q4::cpu::act_format fmt_up = q4::cpu::act_format_of(up_ty);
    const q4::cpu::act_format fmt_dn = q4::cpu::act_format_of(dn_ty);

    q4::cpu::act_rows x_gt, x_up;
    x_gt.set(ln, fmt_gt, cur_h, E, T, E, pool);
    const q4::cpu::act_rows * x_up_p = &x_gt;
    if (fmt_up != fmt_gt) {
        x_up.set(ln, fmt_up, cur_h, E, T, E, pool);
        x_up_p = &x_up;
    }

    auto run_for = [&](int64_t n_tasks, const std::function<void(int64_t, int64_t)> & fn) {
        if (pool != nullptr && pool->size() > 1 && n_tasks > 1) {
            pool->parallel_for(n_tasks, fn, 1);
        } else {
            fn(0, n_tasks);
        }
    };

    const q4::cpu::gemm_fn gemm_gt = gt_ty < q4::cpu::wt::COUNT ? ln.k.type[gt_ty].gemm : nullptr;
    const q4::cpu::gemm_fn gemm_up = up_ty < q4::cpu::wt::COUNT ? ln.k.type[up_ty].gemm : nullptr;
    const q4::cpu::gemm_fn gemm_dn = dn_ty < q4::cpu::wt::COUNT ? ln.k.type[dn_ty].gemm : nullptr;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const bool bf16_fast = bf16_avx2_fma_ok();
#else
    const bool bf16_fast = false;
#endif

    // Pass 1: Gate + Up + SwiGLU -> act_buf[total_slots * nff] (reusable buffer, zero per-layer alloc)
    const size_t act_need = (size_t) (total_slots * nff);
    if (cpu_act_buf_.size() < act_need) {
        cpu_act_buf_.resize(act_need);
    }
    float * const act_data = cpu_act_buf_.data();
    constexpr int64_t  k_ff_tile  = 16;
    const int64_t      n_ff_tiles = (nff + k_ff_tile - 1) / k_ff_tile;
    const int64_t      n_p1       = (int64_t) grps.size() * n_ff_tiles;
    run_for(n_p1, [&](int64_t b0, int64_t b1) {
        std::vector<q4::cpu::act_row> sub_gt, sub_up;
        std::vector<float>            yg, yu;
        for (int64_t idx = b0; idx < b1; ++idx) {
            const grp &     g      = grps[(size_t) (idx / n_ff_tiles)];
            const int64_t   r0     = (idx % n_ff_tiles) * k_ff_tile;
            const int64_t   nr     = std::min(k_ff_tile, nff - r0);
            const int64_t   m      = (int64_t) g.slots.size();
            const uint8_t * g_base = merged ? gu_tab->host_addr[(size_t) g.e] : gt_tab->host_addr[(size_t) g.e];
            const uint8_t * u_base = merged ? (gu_tab->host_addr[(size_t) g.e] + (uint64_t) nff * gt_rb)
                                            : up_tab->host_addr[(size_t) g.e];
            if (m == 1) {
                const q4::cpu::act_row & ag  = x_gt.row(g.toks[0]);
                const q4::cpu::act_row & au  = x_up_p->row(g.toks[0]);
                float *                  dst = act_data + g.s0 * nff + r0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                if (bf16_fast && gt_ty == q4::T_BF16 && up_ty == q4::T_BF16) {
                    float gtmp[k_ff_tile], utmp[k_ff_tile];
                    bf16_gemv_4x1_avx2(g_base + (uint64_t) r0 * gt_rb, (size_t) gt_rb, nr, ag.x, E, gtmp);
                    bf16_gemv_4x1_avx2(u_base + (uint64_t) r0 * up_rb, (size_t) up_rb, nr, au.x, E, utmp);
                    for (int64_t r = 0; r < nr; ++r) {
                        const float gv = gtmp[r];
                        dst[r]         = (gv / (1.0f + std::exp(-gv))) * utmp[r];
                    }
                    continue;
                }
#endif
                for (int64_t r = 0; r < nr; ++r) {
                    const float gv = q4::cpu::vec_dot(ln, gt_ty, g_base + (uint64_t) (r0 + r) * gt_rb, ag, E);
                    const float uv = q4::cpu::vec_dot(ln, up_ty, u_base + (uint64_t) (r0 + r) * up_rb, au, E);
                    dst[r]         = (gv / (1.0f + std::exp(-gv))) * uv;
                }
            } else {
                sub_gt.resize((size_t) m);
                sub_up.resize((size_t) m);
                for (int64_t k = 0; k < m; ++k) {
                    sub_gt[(size_t) k] = x_gt.row(g.toks[(size_t) k]);
                    sub_up[(size_t) k] = x_up_p->row(g.toks[(size_t) k]);
                }
                yg.resize((size_t) (m * nr));
                yu.resize((size_t) (m * nr));
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                if (bf16_fast && gt_ty == q4::T_BF16) {
                    bf16_gemm_avx2(g_base + (uint64_t) r0 * gt_rb, (size_t) gt_rb, nr, sub_gt.data(), m, E, yg.data(), nr);
                } else
#endif
                if (gemm_gt != nullptr) {
                    gemm_gt(g_base + (uint64_t) r0 * gt_rb, (size_t) gt_rb, nr, sub_gt.data(), m, E, yg.data(), nr);
                } else {
                    for (int64_t r = 0; r < nr; ++r) {
                        for (int64_t k = 0; k < m; ++k) {
                            yg[(size_t) (k * nr + r)] =
                                q4::cpu::vec_dot(ln, gt_ty, g_base + (uint64_t) (r0 + r) * gt_rb, sub_gt[(size_t) k], E);
                        }
                    }
                }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                if (bf16_fast && up_ty == q4::T_BF16) {
                    bf16_gemm_avx2(u_base + (uint64_t) r0 * up_rb, (size_t) up_rb, nr, sub_up.data(), m, E, yu.data(), nr);
                } else
#endif
                if (gemm_up != nullptr) {
                    gemm_up(u_base + (uint64_t) r0 * up_rb, (size_t) up_rb, nr, sub_up.data(), m, E, yu.data(), nr);
                } else {
                    for (int64_t r = 0; r < nr; ++r) {
                        for (int64_t k = 0; k < m; ++k) {
                            yu[(size_t) (k * nr + r)] =
                                q4::cpu::vec_dot(ln, up_ty, u_base + (uint64_t) (r0 + r) * up_rb, sub_up[(size_t) k], E);
                        }
                    }
                }
                for (int64_t k = 0; k < m; ++k) {
                    float * dst = act_data + (g.s0 + k) * nff + r0;
                    for (int64_t r = 0; r < nr; ++r) {
                        const float gv = yg[(size_t) (k * nr + r)];
                        dst[r]         = (gv / (1.0f + std::exp(-gv))) * yu[(size_t) (k * nr + r)];
                    }
                }
            }
        }
    });

    // Pass 2: Down -> lane_h[slot * E + r]
    q4::cpu::act_rows a_dn;
    a_dn.set(ln, fmt_dn, act_data, nff, total_slots, nff, pool);
    constexpr int64_t k_e_tile  = 32;
    const int64_t     n_e_tiles = (E + k_e_tile - 1) / k_e_tile;
    const int64_t     n_p2      = (int64_t) grps.size() * n_e_tiles;
    run_for(n_p2, [&](int64_t b0, int64_t b1) {
        std::vector<float> yd;
        for (int64_t idx = b0; idx < b1; ++idx) {
            const grp &     g      = grps[(size_t) (idx / n_e_tiles)];
            const int64_t   r0     = (idx % n_e_tiles) * k_e_tile;
            const int64_t   nr     = std::min(k_e_tile, E - r0);
            const int64_t   m      = (int64_t) g.slots.size();
            const uint8_t * d_base = dn_tab.host_addr[(size_t) g.e];
            if (m == 1) {
                const q4::cpu::act_row & ad  = a_dn.row(g.s0);
                float *                  dst = lane_h + (int64_t) g.slots[0] * E + r0;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                if (bf16_fast && dn_ty == q4::T_BF16) {
                    bf16_gemv_4x1_avx2(d_base + (uint64_t) r0 * dn_rb, (size_t) dn_rb, nr, ad.x, nff, dst);
                    continue;
                }
#endif
                for (int64_t r = 0; r < nr; ++r) {
                    dst[r] = q4::cpu::vec_dot(ln, dn_ty, d_base + (uint64_t) (r0 + r) * dn_rb, ad, nff);
                }
            } else {
                yd.resize((size_t) (m * nr));
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
                if (bf16_fast && dn_ty == q4::T_BF16) {
                    bf16_gemm_avx2(d_base + (uint64_t) r0 * dn_rb, (size_t) dn_rb, nr, a_dn.rows() + g.s0, m, nff,
                                   yd.data(), nr);
                } else
#endif
                if (gemm_dn != nullptr) {
                    gemm_dn(d_base + (uint64_t) r0 * dn_rb, (size_t) dn_rb, nr, a_dn.rows() + g.s0, m, nff, yd.data(),
                            nr);
                } else {
                    for (int64_t r = 0; r < nr; ++r) {
                        for (int64_t k = 0; k < m; ++k) {
                            yd[(size_t) (k * nr + r)] =
                                q4::cpu::vec_dot(ln, dn_ty, d_base + (uint64_t) (r0 + r) * dn_rb, a_dn.row(g.s0 + k), nff);
                        }
                    }
                }
                for (int64_t k = 0; k < m; ++k) {
                    std::memcpy(lane_h + (int64_t) g.slots[(size_t) k] * E + r0, yd.data() + k * nr,
                                (size_t) nr * sizeof(float));
                }
            }
        }
    });
    (void) il;
    return true;
}
