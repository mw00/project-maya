// src/ds4/ds4_host_ar.cpp - the host's part of a chunk's all-reduce (allreduce_host): the members' FP16 partials summed
// on the CPU, ar_rs16_kernel's arithmetic bit for bit - each partial converted to F32 (exact), added in member order
// (IEEE adds, round to nearest), the sum clamped to FP16's range (fmaxf then fminf: a NaN goes where the device's
// goes) and rounded to FP16, nearest even.
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#define HAR_X86 1
#endif

namespace maya::ds4 {

namespace {

float h2f(uint16_t h) {   // (exact; FP16 subnormals are F32 normals)
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            int k = -1;
            uint32_t mm = m;
            while ((mm & 0x400u) == 0) {
                mm <<= 1;
                ++k;
            }
            u = s | ((uint32_t) (127 - 15 - k) << 23) | ((mm & 0x3ffu) << 13);
        }
    } else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 127 - 15) << 23) | (m << 13);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t f2h(float f) {   // round to nearest even (the value already within FP16's range)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const int e = (int) ((u >> 23) & 0xffu) - 127 + 15;
    uint32_t m = u & 0x7fffffu;
    if (((u >> 23) & 0xffu) == 0xffu) return (uint16_t) (s | 0x7c00u | (m ? 0x200u : 0u));
    if (e >= 31) return (uint16_t) (s | 0x7c00u);
    if (e <= 0) {   // subnormal (or zero)
        if (e < -10) return (uint16_t) s;
        m |= 0x800000u;
        const int sh = 14 - e;
        uint32_t r = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1u), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1u))) ++r;
        return (uint16_t) (s | r);
    }
    uint32_t r = ((uint32_t) e << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
    return (uint16_t) (s | r);
}

}  // namespace

#if defined(HAR_X86) && (defined(__GNUC__) || defined(__clang__))
namespace {
__attribute__((target("avx512f,f16c")))
void ar_host_sum_avx512(const uint16_t* const* rows, int nm, uint16_t* out, size_t i0, size_t i1) {
    size_t i = i0;
    const __m512 hi = _mm512_set1_ps(65504.0f), lo = _mm512_set1_ps(-65504.0f);
    // Align out + i to 32 bytes for non-temporal 256-bit stores (_mm256_stream_si256).
    while (i + 8 <= i1 && (((uintptr_t) (out + i)) & 31u) != 0u) {
        const __m256 hi2 = _mm256_set1_ps(65504.0f), lo2 = _mm256_set1_ps(-65504.0f);
        __m256 v = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (rows[0] + i)));
        for (int m = 1; m < nm; ++m) v = _mm256_add_ps(v, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (rows[m] + i))));
        v = _mm256_min_ps(_mm256_max_ps(v, lo2), hi2);
        _mm_storeu_si128((__m128i*) (out + i), _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
        i += 8;
    }
    const bool aligned32 = (((uintptr_t) (out + i)) & 31u) == 0u;
    if (nm == 4 && aligned32) {
        const uint16_t *r0 = rows[0], *r1 = rows[1], *r2 = rows[2], *r3 = rows[3];
        for (; i + 16 <= i1; i += 16) {
            __m512 v = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (r0 + i)));
            v = _mm512_add_ps(v, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (r1 + i))));
            v = _mm512_add_ps(v, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (r2 + i))));
            v = _mm512_add_ps(v, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (r3 + i))));
            v = _mm512_min_ps(_mm512_max_ps(v, lo), hi);
            _mm256_stream_si256((__m256i*) (out + i), _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
        _mm_sfence();
    } else if (aligned32) {
        for (; i + 16 <= i1; i += 16) {
            __m512 v = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (rows[0] + i)));
            for (int m = 1; m < nm; ++m)
                v = _mm512_add_ps(v, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (rows[m] + i))));
            v = _mm512_min_ps(_mm512_max_ps(v, lo), hi);
            _mm256_stream_si256((__m256i*) (out + i), _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
        _mm_sfence();
    }
    const __m256 hi2 = _mm256_set1_ps(65504.0f), lo2 = _mm256_set1_ps(-65504.0f);
    for (; i + 8 <= i1; i += 8) {
        __m256 v = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (rows[0] + i)));
        for (int m = 1; m < nm; ++m) v = _mm256_add_ps(v, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (rows[m] + i))));
        v = _mm256_min_ps(_mm256_max_ps(v, lo2), hi2);
        _mm_storeu_si128((__m128i*) (out + i), _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
    }
    for (; i < i1; ++i) {
        float v = h2f(rows[0][i]);
        for (int m = 1; m < nm; ++m) v = v + h2f(rows[m][i]);
        v = v != v ? -65504.0f : v < -65504.0f ? -65504.0f : v > 65504.0f ? 65504.0f : v;
        out[i] = f2h(v);
    }
}
__attribute__((target("avx2,f16c")))
void ar_host_sum_avx2(const uint16_t* const* rows, int nm, uint16_t* out, size_t i0, size_t i1) {
    size_t i = i0;
    const __m256 hi = _mm256_set1_ps(65504.0f), lo = _mm256_set1_ps(-65504.0f);
    for (; i + 8 <= i1; i += 8) {
        __m256 v = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (rows[0] + i)));
        for (int m = 1; m < nm; ++m) v = _mm256_add_ps(v, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (rows[m] + i))));
        v = _mm256_min_ps(_mm256_max_ps(v, lo), hi);   // (fmaxf(v, -m): a NaN gives -m; then fminf)
        _mm_storeu_si128((__m128i*) (out + i), _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
    }
    for (; i < i1; ++i) {
        float v = h2f(rows[0][i]);
        for (int m = 1; m < nm; ++m) v = v + h2f(rows[m][i]);
        v = v != v ? -65504.0f : v < -65504.0f ? -65504.0f : v > 65504.0f ? 65504.0f : v;
        out[i] = f2h(v);
    }
}
}  // namespace
#endif

// (MSVC itself only: clang-cl and ROCm's clang on Windows define _MSC_VER too, and take the __clang__ path above)
#if defined(HAR_X86) && defined(_MSC_VER) && !defined(__clang__)
namespace {
bool msvc_has_avx2_f16c() {
    static const bool ok = [] {
        int r0[4] = {}, r1[4] = {}, r7[4] = {};
        __cpuid(r0, 0);
        if (r0[0] < 7) return false;
        __cpuid(r1, 1);
        const bool osxsave = (r1[2] & (1 << 27)) != 0;
        const bool avx = (r1[2] & (1 << 28)) != 0;
        const bool f16c = (r1[2] & (1 << 29)) != 0;
        if (!osxsave || !avx || !f16c) return false;
        const unsigned long long xcr0 = _xgetbv(0);
        if ((xcr0 & 0x6ull) != 0x6ull) return false;
        __cpuidex(r7, 7, 0);
        return (r7[1] & (1 << 5)) != 0;   // AVX2
    }();
    return ok;
}
__declspec(noinline)
size_t ar_host_sum_msvc_avx2(const uint16_t* const* rows, int nm, uint16_t* out, size_t i0, size_t i1) {
    size_t i = i0;
    const __m256 hi = _mm256_set1_ps(65504.0f), lo = _mm256_set1_ps(-65504.0f);
    for (; i + 8 <= i1; i += 8) {
        __m256 v = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (rows[0] + i)));
        for (int m = 1; m < nm; ++m) v = _mm256_add_ps(v, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (rows[m] + i))));
        v = _mm256_min_ps(_mm256_max_ps(v, lo), hi);
        _mm_storeu_si128((__m128i*) (out + i), _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
    }
    return i;
}
}  // namespace
#endif

void ar_host_sum(const uint16_t* const* rows, int nm, uint16_t* out, size_t i0, size_t i1) {
#if defined(HAR_X86) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx512 = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("f16c");
    if (has_avx512) {
        ar_host_sum_avx512(rows, nm, out, i0, i1);
        return;
    }
    static const bool has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
    if (has_avx2) {
        ar_host_sum_avx2(rows, nm, out, i0, i1);
        return;
    }
#endif
    size_t i = i0;
#if defined(HAR_X86) && defined(_MSC_VER) && !defined(__clang__)
    if (msvc_has_avx2_f16c()) i = ar_host_sum_msvc_avx2(rows, nm, out, i0, i1);
#endif
    for (; i < i1; ++i) {
        float v = h2f(rows[0][i]);
        for (int m = 1; m < nm; ++m) v = v + h2f(rows[m][i]);
        v = v != v ? -65504.0f : v < -65504.0f ? -65504.0f : v > 65504.0f ? 65504.0f : v;
        out[i] = f2h(v);
    }
}

#if defined(HAR_X86) && (defined(__GNUC__) || defined(__clang__))
namespace {
__attribute__((target("avx512f,f16c")))
void ar_host_sum_add_seg_avx512(const uint16_t* const* rows, int nm, const float* extra, uint16_t* out,
                                size_t i0, size_t i1) {
    size_t i = i0;
    const __m512 hi = _mm512_set1_ps(65504.0f), lo = _mm512_set1_ps(-65504.0f);
    while (i + 8 <= i1 && (((uintptr_t) (out + i)) & 31u) != 0u) {
        const __m256 hi2 = _mm256_set1_ps(65504.0f), lo2 = _mm256_set1_ps(-65504.0f);
        __m256 v = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (rows[0] + i)));
        for (int m = 1; m < nm; ++m) v = _mm256_add_ps(v, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (rows[m] + i))));
        v = _mm256_add_ps(v, _mm256_loadu_ps(extra + (i - i0)));
        v = _mm256_min_ps(_mm256_max_ps(v, lo2), hi2);
        _mm_storeu_si128((__m128i*) (out + i), _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
        i += 8;
    }
    const bool aligned32 = (((uintptr_t) (out + i)) & 31u) == 0u;
    if (nm == 4 && aligned32) {
        const uint16_t *r0 = rows[0], *r1 = rows[1], *r2 = rows[2], *r3 = rows[3];
        for (; i + 16 <= i1; i += 16) {
            __m512 v = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (r0 + i)));
            v = _mm512_add_ps(v, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (r1 + i))));
            v = _mm512_add_ps(v, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (r2 + i))));
            v = _mm512_add_ps(v, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (r3 + i))));
            v = _mm512_add_ps(v, _mm512_loadu_ps(extra + (i - i0)));
            v = _mm512_min_ps(_mm512_max_ps(v, lo), hi);
            _mm256_stream_si256((__m256i*) (out + i), _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
        _mm_sfence();
    } else if (aligned32) {
        for (; i + 16 <= i1; i += 16) {
            __m512 v = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (rows[0] + i)));
            for (int m = 1; m < nm; ++m)
                v = _mm512_add_ps(v, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (rows[m] + i))));
            v = _mm512_add_ps(v, _mm512_loadu_ps(extra + (i - i0)));
            v = _mm512_min_ps(_mm512_max_ps(v, lo), hi);
            _mm256_stream_si256((__m256i*) (out + i), _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
        _mm_sfence();
    }
    const __m256 hi2 = _mm256_set1_ps(65504.0f), lo2 = _mm256_set1_ps(-65504.0f);
    for (; i + 8 <= i1; i += 8) {
        __m256 v = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (rows[0] + i)));
        for (int m = 1; m < nm; ++m) v = _mm256_add_ps(v, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (rows[m] + i))));
        v = _mm256_add_ps(v, _mm256_loadu_ps(extra + (i - i0)));
        v = _mm256_min_ps(_mm256_max_ps(v, lo2), hi2);
        _mm_storeu_si128((__m128i*) (out + i), _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
    }
    for (; i < i1; ++i) {
        float v = h2f(rows[0][i]);
        for (int m = 1; m < nm; ++m) v = v + h2f(rows[m][i]);
        v = v + extra[i - i0];
        v = v != v ? -65504.0f : v < -65504.0f ? -65504.0f : v > 65504.0f ? 65504.0f : v;
        out[i] = f2h(v);
    }
}
__attribute__((target("avx2,f16c")))
void ar_host_sum_add_seg_avx2(const uint16_t* const* rows, int nm, const float* extra, uint16_t* out,
                              size_t i0, size_t i1) {
    size_t i = i0;
    const __m256 hi = _mm256_set1_ps(65504.0f), lo = _mm256_set1_ps(-65504.0f);
    for (; i + 8 <= i1; i += 8) {
        __m256 v = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (rows[0] + i)));
        for (int m = 1; m < nm; ++m) v = _mm256_add_ps(v, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (rows[m] + i))));
        v = _mm256_add_ps(v, _mm256_loadu_ps(extra + (i - i0)));
        v = _mm256_min_ps(_mm256_max_ps(v, lo), hi);
        _mm_storeu_si128((__m128i*) (out + i), _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
    }
    for (; i < i1; ++i) {
        float v = h2f(rows[0][i]);
        for (int m = 1; m < nm; ++m) v = v + h2f(rows[m][i]);
        v = v + extra[i - i0];
        v = v != v ? -65504.0f : v < -65504.0f ? -65504.0f : v > 65504.0f ? 65504.0f : v;
        out[i] = f2h(v);
    }
}
__attribute__((target("avx512f,f16c")))
void host_f16_to_f32_avx512(const uint16_t* src, float* dst, int n) {
    int i = 0;
    for (; i + 16 <= n; i += 16)
        _mm512_storeu_ps(dst + i, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*) (src + i))));
    for (; i < n; ++i) dst[i] = h2f(src[i]);
}
__attribute__((target("avx2,f16c")))
void host_f16_to_f32_avx2(const uint16_t* src, float* dst, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*) (src + i))));
    for (; i < n; ++i) dst[i] = h2f(src[i]);
}
__attribute__((target("avx512f")))
void host_f32_wacc_avx512(float* dst, const float* src, float w, int n, bool zero_first) {
    int i = 0;
    const __m512 vw = _mm512_set1_ps(w);
    if (zero_first) {
        for (; i + 16 <= n; i += 16) _mm512_storeu_ps(dst + i, _mm512_mul_ps(vw, _mm512_loadu_ps(src + i)));
        for (; i < n; ++i) dst[i] = w * src[i];
    } else {
        for (; i + 16 <= n; i += 16)
            _mm512_storeu_ps(dst + i, _mm512_fmadd_ps(vw, _mm512_loadu_ps(src + i), _mm512_loadu_ps(dst + i)));
        for (; i < n; ++i) dst[i] += w * src[i];
    }
}
__attribute__((target("avx2,fma")))
void host_f32_wacc_avx2(float* dst, const float* src, float w, int n, bool zero_first) {
    int i = 0;
    const __m256 vw = _mm256_set1_ps(w);
    if (zero_first) {
        for (; i + 8 <= n; i += 8) _mm256_storeu_ps(dst + i, _mm256_mul_ps(vw, _mm256_loadu_ps(src + i)));
        for (; i < n; ++i) dst[i] = w * src[i];
    } else {
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(vw, _mm256_loadu_ps(src + i), _mm256_loadu_ps(dst + i)));
        for (; i < n; ++i) dst[i] += w * src[i];
    }
}
}  // namespace
#endif

void ar_host_sum_add(const uint16_t* const* rows, int nm, uint16_t* out, size_t i0, size_t i1,
                     const float* acc, const int* row_map, int dim) {
    if (acc == nullptr || row_map == nullptr || dim <= 0) {
        ar_host_sum(rows, nm, out, i0, i1);
        return;
    }
#if defined(HAR_X86) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx512 = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("f16c");
    static const bool has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
#endif
    const size_t D = (size_t) dim;
    size_t pos = i0;
    while (pos < i1) {
        size_t t = pos / D;
        if (row_map[t] < 0) {
            const size_t u0 = pos;
            while (pos < i1 && row_map[pos / D] < 0) {
                const size_t next_row = (pos / D + 1) * D;
                pos = next_row < i1 ? next_row : i1;
            }
            ar_host_sum(rows, nm, out, u0, pos);
        } else {
            const size_t col = pos - t * D;
            const size_t next_row = (t + 1) * D;
            const size_t s1 = next_row < i1 ? next_row : i1;
            const float* extra = acc + (size_t) row_map[t] * D + col;
#if defined(HAR_X86) && (defined(__GNUC__) || defined(__clang__))
            if (has_avx512) {
                ar_host_sum_add_seg_avx512(rows, nm, extra, out, pos, s1);
                pos = s1;
                continue;
            }
            if (has_avx2) {
                ar_host_sum_add_seg_avx2(rows, nm, extra, out, pos, s1);
                pos = s1;
                continue;
            }
#endif
            for (size_t i = pos; i < s1; ++i) {
                float v = h2f(rows[0][i]);
                for (int m = 1; m < nm; ++m) v = v + h2f(rows[m][i]);
                v = v + extra[i - pos];
                v = v != v ? -65504.0f : v < -65504.0f ? -65504.0f : v > 65504.0f ? 65504.0f : v;
                out[i] = f2h(v);
            }
            pos = s1;
        }
    }
}

void host_f16_to_f32(const uint16_t* src, float* dst, int n) {
#if defined(HAR_X86) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx512 = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("f16c");
    if (has_avx512) { host_f16_to_f32_avx512(src, dst, n); return; }
    static const bool has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c");
    if (has_avx2) { host_f16_to_f32_avx2(src, dst, n); return; }
#endif
    for (int i = 0; i < n; ++i) dst[i] = h2f(src[i]);
}

void host_f32_weighted_acc(float* dst, const float* src, float w, int n, bool zero_first) {
#if defined(HAR_X86) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx512 = __builtin_cpu_supports("avx512f");
    if (has_avx512) { host_f32_wacc_avx512(dst, src, w, n, zero_first); return; }
    static const bool has_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    if (has_avx2) { host_f32_wacc_avx2(dst, src, w, n, zero_first); return; }
#endif
    if (zero_first) {
        for (int i = 0; i < n; ++i) dst[i] = w * src[i];
    } else {
        for (int i = 0; i < n; ++i) dst[i] += w * src[i];
    }
}

}  // namespace maya::ds4
