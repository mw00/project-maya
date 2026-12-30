// src/mm3/mm3_host.cpp - maya-mm3's x86 host helpers (mm3_host.hpp), moved here from mm3_tp.cu as they were.
#include "mm3_host.hpp"

#include "maya/platform/cpu_relax.hpp"   // (the spin hint, per architecture: _mm_pause on x86, yield on aarch64)

#include <cmath>
#include <cstddef>

#if defined(__x86_64__) || defined(_M_X64)
// (an arm64 host - Windows on arm64 builds this with clang-cl, whose <immintrin.h> refuses ARM - takes the scalar
//  forms below instead; nothing else in maya-mm3 reaches for an x86 header)
#include <immintrin.h>
#endif

namespace mm3::host {

#if defined(__x86_64__) || defined(_M_X64)

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
float dot(const float* a, const float* b, int n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    alignas(32) float l[8];
    _mm256_store_ps(l, _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    float s = ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2,fma")))
#endif
void rms_rows(const float* x, const float* w, int rows, int D, float eps, float* y) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t) r * D;
        const float k = 1.0f / std::sqrt(dot(xr, xr, D) / (float) D + eps);
        const __m256 kk = _mm256_set1_ps(k);
        float* yr = y + (size_t) r * D;
        for (int i = 0; i < D; i += 8)
            _mm256_storeu_ps(yr + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(xr + i), kk), _mm256_loadu_ps(w + i)));
    }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avx2")))
#endif
void sum_into(float* h, const float* const* p, int np, const float* extra, size_t n) {
    for (size_t i = 0; i < n; i += 8) {
        __m256 s = _mm256_loadu_ps(p[0] + i);
        for (int j = 1; j < np; ++j) s = _mm256_add_ps(s, _mm256_loadu_ps(p[j] + i));
        if (extra) s = _mm256_add_ps(s, _mm256_loadu_ps(extra + i));
        _mm256_storeu_ps(h + i, _mm256_add_ps(_mm256_loadu_ps(h + i), s));
    }
}

#else

// The same three helpers with no vector ISA, for the hosts maya-mm3 could not build on at all until now.
//
// These are not new helpers with new numbers: mm3_host.hpp fixes each one's order (dot's "4 accumulators of 8 lanes,
// then the lanes, then the tail") because rms_rows reads dot's sum of squares back against the GPU's, so the scalar
// form keeps the AVX2 form's 32 independent accumulators, its (s0+s1)+(s2+s3) lane fold, its lane tree and its tail,
// one element at a time.  std::fmaf for the accumulators because _mm256_fmadd_ps is one rounding where a*b+c is two
// - on aarch64 it is the hardware FMA the vector form was using - and a plain += in the tail, which is what the
// tail above says.  Nothing here is a fast path; it is the same arithmetic, wherever the CPU is not x86.

float dot(const float* a, const float* b, int n) {
    float acc[4][8] = {};
    int i = 0;
    for (; i + 32 <= n; i += 32)
        for (int k = 0; k < 4; ++k)
            for (int j = 0; j < 8; ++j) acc[k][j] = std::fmaf(a[i + 8 * k + j], b[i + 8 * k + j], acc[k][j]);
    float l[8];
    for (int j = 0; j < 8; ++j) l[j] = (acc[0][j] + acc[1][j]) + (acc[2][j] + acc[3][j]);
    float s = ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

void rms_rows(const float* x, const float* w, int rows, int D, float eps, float* y) {
    for (int r = 0; r < rows; ++r) {
        const float* xr = x + (size_t) r * D;
        const float k = 1.0f / std::sqrt(dot(xr, xr, D) / (float) D + eps);
        float* yr = y + (size_t) r * D;
        for (int i = 0; i < D; ++i) yr[i] = (xr[i] * k) * w[i];
    }
}

void sum_into(float* h, const float* const* p, int np, const float* extra, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float s = p[0][i];
        for (int j = 1; j < np; ++j) s += p[j][i];
        if (extra) s += extra[i];
        h[i] += s;
    }
}

#endif

void pause() { maya_cpu_pause(); }

}  // namespace mm3::host
