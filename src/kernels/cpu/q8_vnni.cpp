// src/kernels/cpu/q8_vnni.cpp - bit-exact AVX-512VL+VNNI Q8_0 x Q8_0 multi-token & 4-row kernels.
// Compiled with -mavx512f -mavx512bw -mavx512vl -mavx512vnni -mf16c -mfma (MSVC: /arch:AVX512); gated by q8_vnni_ok().
#include "maya/kernels/cpu/q8_vnni.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cstdint>

namespace maya::kernels::cpu {

bool q8_vnni_ok() noexcept {
#if defined(__x86_64__) && !defined(_WIN32)
    static const bool ok = __builtin_cpu_supports("avx512f") &&
                           __builtin_cpu_supports("avx512bw") &&
                           __builtin_cpu_supports("avx512vl") &&
                           __builtin_cpu_supports("avx512vnni") &&
                           __builtin_cpu_supports("f16c") &&
                           __builtin_cpu_supports("fma");
    return ok;
#else
    return false;
#endif
}

namespace {

struct block_q8_0 {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be 34 bytes");

inline float h2f(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h)));
}

inline float hsum256(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

template <int NT>
void q8_rows_t(const uint8_t* w, size_t rb, int nb, const block_q8_0* const* act, float* const* out, int r0, int r1) {
    for (int r = r0; r < r1; ++r) {
        const block_q8_0* __restrict wr = reinterpret_cast<const block_q8_0*>(w + (size_t) r * rb);
        __m256 acc[NT];
        for (int t = 0; t < NT; ++t) acc[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const __m256i qw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr[i].qs));
            const __m256i aw = _mm256_sign_epi8(qw, qw);
            const float dw = h2f(wr[i].d);
            for (int t = 0; t < NT; ++t) {
                const block_q8_0& y = act[t][i];
                const __m256i qy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y.qs));
                const __m256i sy = _mm256_sign_epi8(qy, qw);
                const __m256i q = _mm256_dpbusd_epi32(_mm256_setzero_si256(), aw, sy);
                const float d = dw * h2f(y.d);
                acc[t] = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(q), acc[t]);
            }
        }
        for (int t = 0; t < NT; ++t) out[t][r] = hsum256(acc[t]);
    }
}

}  // namespace

void q8_vnni_rows(int type, const uint8_t* w, size_t rb, int n, const void* const* act, int nt,
                  float* const* out, int r0, int r1) {
    (void) type;
    const int nb = n / 32;
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int c = std::min(4, nt - t0);
        const block_q8_0* ap[4];
        float* op[4];
        for (int k = 0; k < c; ++k) {
            ap[k] = reinterpret_cast<const block_q8_0*>(act[t0 + k]);
            op[k] = out[t0 + k];
        }
        if (c == 4) q8_rows_t<4>(w, rb, nb, ap, op, r0, r1);
        else if (c == 3) q8_rows_t<3>(w, rb, nb, ap, op, r0, r1);
        else if (c == 2) q8_rows_t<2>(w, rb, nb, ap, op, r0, r1);
        else q8_rows_t<1>(w, rb, nb, ap, op, r0, r1);
    }
}

void q8_vnni_rows1(int type, const uint8_t* w, size_t rb, int n, const void* const* act, int nt,
                   float* const* out, int r0, int r1) {
    (void) type;
    if (nt != 1) {
        q8_vnni_rows(type, w, rb, n, act, nt, out, r0, r1);
        return;
    }
    const int nb = n / 32;
    const block_q8_0* __restrict y = reinterpret_cast<const block_q8_0*>(act[0]);
    float* __restrict o = out[0];
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const block_q8_0* __restrict w0 = reinterpret_cast<const block_q8_0*>(w + (size_t) (r + 0) * rb);
        const block_q8_0* __restrict w1 = reinterpret_cast<const block_q8_0*>(w + (size_t) (r + 1) * rb);
        const block_q8_0* __restrict w2 = reinterpret_cast<const block_q8_0*>(w + (size_t) (r + 2) * rb);
        const block_q8_0* __restrict w3 = reinterpret_cast<const block_q8_0*>(w + (size_t) (r + 3) * rb);
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m256 acc3 = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const __m256i qy = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y[i].qs));
            const float dy = h2f(y[i].d);

            const __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0[i].qs));
            const __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1[i].qs));
            const __m256i q2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2[i].qs));
            const __m256i q3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3[i].qs));

            const __m256i p0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_sign_epi8(q0, q0), _mm256_sign_epi8(qy, q0));
            const __m256i p1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_sign_epi8(q1, q1), _mm256_sign_epi8(qy, q1));
            const __m256i p2 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_sign_epi8(q2, q2), _mm256_sign_epi8(qy, q2));
            const __m256i p3 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), _mm256_sign_epi8(q3, q3), _mm256_sign_epi8(qy, q3));

            const float d0 = h2f(w0[i].d) * dy;
            const float d1 = h2f(w1[i].d) * dy;
            const float d2 = h2f(w2[i].d) * dy;
            const float d3 = h2f(w3[i].d) * dy;

            acc0 = _mm256_fmadd_ps(_mm256_broadcast_ss(&d0), _mm256_cvtepi32_ps(p0), acc0);
            acc1 = _mm256_fmadd_ps(_mm256_broadcast_ss(&d1), _mm256_cvtepi32_ps(p1), acc1);
            acc2 = _mm256_fmadd_ps(_mm256_broadcast_ss(&d2), _mm256_cvtepi32_ps(p2), acc2);
            acc3 = _mm256_fmadd_ps(_mm256_broadcast_ss(&d3), _mm256_cvtepi32_ps(p3), acc3);
        }
        o[r + 0] = hsum256(acc0);
        o[r + 1] = hsum256(acc1);
        o[r + 2] = hsum256(acc2);
        o[r + 3] = hsum256(acc3);
    }
    if (r < r1) {
        const block_q8_0* ap[1] = {y};
        float* op[1] = {o};
        q8_rows_t<1>(w, rb, nb, ap, op, r, r1);
    }
}

}  // namespace maya::kernels::cpu
