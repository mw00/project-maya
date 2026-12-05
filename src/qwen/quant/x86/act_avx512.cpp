// src/quant/x86/act_avx512.cpp - AVX-512 activation quantisers of the Avx2 contract.
//
// Q8_0, Q8_1 and Q8_K from floats, byte for byte what the AVX2 / reference quantisers write (FORMAT-SPEC part II section 19, row "Avx / Avx2", and
// section 6 for Q8_K):
//   Q8_0   d = amax / 127 (float32), id = 127 / amax (0 when amax = 0), q = round-half-even(x * id), stored d = half(d);
//   Q8_1   the same q and d, plus s = half(d * sum q) with d the float32 value before the half rounding;
//   Q8_K   mx = the first element of largest magnitude (sign kept), iscale = -127 / mx, q = min(127, nearest_int(iscale * x)) with the product rounded
//          to float32 BEFORE the rounding to an integer (never a fused multiply-add into the rounding step), bsums = sums of 16, d = 1 / iscale;
//          an all-zero block gives d = 0 and zero quants.
// Compiled with AVX-512 F / BW / VL (+ DQ, VNNI where the flags give them); the dispatcher calls these only behind Isa::Avx512.
#if defined(_MSC_VER) && defined(__AVX512VL__) && !defined(__AVX512VNNI__)
#define __AVX512VNNI__ 1   // an existing MSVC workaround: the intrinsics header wants the macro with /arch:AVX512
#endif

#include "tier_common.hpp"

#include "../registry.hpp"
#include "maya/qwen/quant/act.hpp"

#if !defined(_MSC_VER) && !(defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__))
#error "act_avx512.cpp needs AVX-512 F, BW and VL"
#endif

// keeps a float vector value as it is, so that a following add cannot be fused with the multiply that produced it
#if defined(__GNUC__) || defined(__clang__)
#define A5_NOFUSE(v) __asm__("" : "+v"(v))
#else
#define A5_NOFUSE(v) (void)(v)
#endif

namespace maya::qwen::quant {
namespace avx512 {

namespace {

#if defined(_MSC_VER)
inline int ctz32(unsigned v) { unsigned long i; _BitScanForward(&i, v); return (int)i; }
#else
inline int ctz32(unsigned v) { return __builtin_ctz(v); }
#endif

inline __m512 abs512(__m512 v) { return _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), _mm512_set1_epi32(0x7fffffff))); }

// 32 floats -> 32 int8 (signed saturation, like the packs of the AVX2 code), amax, and the integer sum of the quants
struct Q8Block {
    float amax;
    float d;
    int sum;
    __m256i q;
};

inline Q8Block quantize32(const float* x) {
    const __m512 a = _mm512_loadu_ps(x);
    const __m512 b = _mm512_loadu_ps(x + 16);
    Q8Block r;
    r.amax = _mm512_reduce_max_ps(_mm512_max_ps(abs512(a), abs512(b)));
    r.d = r.amax / 127.0f;
    const float id = r.amax != 0.0f ? 127.0f / r.amax : 0.0f;
    const __m512 vid = _mm512_set1_ps(id);
    const __m512i qa = _mm512_cvtps_epi32(_mm512_mul_ps(a, vid));   // current rounding mode: to nearest, ties to even
    const __m512i qb = _mm512_cvtps_epi32(_mm512_mul_ps(b, vid));
    r.q = _mm256_set_m128i(_mm512_cvtsepi32_epi8(qb), _mm512_cvtsepi32_epi8(qa));
    r.sum = _mm512_reduce_add_epi32(_mm512_add_epi32(qa, qb));
    return r;
}

}  // namespace

void quantize_q8_0_avx512(const float* MAYA_QWEN_RESTRICT x, void* MAYA_QWEN_RESTRICT vy, int64_t k) {
    uint8_t* y = (uint8_t*)vy;
    const int64_t nb = k / 32;
    for (int64_t i = 0; i < nb; ++i) {
        const Q8Block r = quantize32(x + 32 * i);
        const uint16_t dh = f2h(r.d);
        std::memcpy(y + 34 * i, &dh, 2);
        _mm256_storeu_si256((__m256i*)(y + 34 * i + 2), r.q);
    }
}

void quantize_q8_1_avx512(const float* MAYA_QWEN_RESTRICT x, void* MAYA_QWEN_RESTRICT vy, int64_t k) {
    uint8_t* y = (uint8_t*)vy;
    const int64_t nb = k / 32;
    for (int64_t i = 0; i < nb; ++i) {
        const Q8Block r = quantize32(x + 32 * i);
        const uint16_t dh = f2h(r.d);
        const uint16_t sh = f2h(r.d * (float)r.sum);
        std::memcpy(y + 36 * i, &dh, 2);
        std::memcpy(y + 36 * i + 2, &sh, 2);
        _mm256_storeu_si256((__m256i*)(y + 36 * i + 4), r.q);
    }
}

void quantize_q8_K_avx512(const float* MAYA_QWEN_RESTRICT x, void* MAYA_QWEN_RESTRICT vy, int64_t k) {
    uint8_t* y = (uint8_t*)vy;
    const int64_t nb = k / 256;
    const __m512i low_mask = _mm512_set1_epi32(0x007fffff);
    const __m512i bias = _mm512_set1_epi32(0x00400000);
    const __m512 magic = _mm512_set1_ps(12582912.0f);   // 2^23 + 2^22: adding it rounds to an integer, ties to even
    const __m512i cap = _mm512_set1_epi32(127);
    for (int64_t i = 0; i < nb; ++i) {
        const float* xb = x + 256 * i;
        uint8_t* yb = y + 292 * i;
        __m512 v[16];
        __m512 vmax = _mm512_setzero_ps();
        for (int j = 0; j < 16; ++j) {
            v[j] = _mm512_loadu_ps(xb + 16 * j);
            vmax = _mm512_max_ps(vmax, abs512(v[j]));
        }
        const float amax = _mm512_reduce_max_ps(vmax);
        if (amax == 0.0f) {
            const float zero = 0.0f;
            std::memcpy(yb, &zero, 4);
            std::memset(yb + 4, 0, 256 + 32);
            continue;
        }
        // the first element of largest magnitude, with its sign
        float mx = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const __mmask16 m = _mm512_cmp_ps_mask(abs512(v[j]), _mm512_set1_ps(amax), _CMP_EQ_OQ);
            if (m) {
                mx = xb[16 * j + ctz32((unsigned)m)];
                break;
            }
        }
        const float iscale = -127.0f / mx;
        const __m512 viscale = _mm512_set1_ps(iscale);
        for (int j = 0; j < 16; ++j) {
            __m512 p = _mm512_mul_ps(viscale, v[j]);     // rounded to float32 first ...
            A5_NOFUSE(p);
            const __m512 t = _mm512_add_ps(p, magic);    // ... then to an integer: the low mantissa bits of the sum
            __m512i q = _mm512_sub_epi32(_mm512_and_si512(_mm512_castps_si512(t), low_mask), bias);
            q = _mm512_min_epi32(q, cap);
            const __m128i q8 = _mm512_cvtepi32_epi8(q);   // truncation, like the cast of the scalar code
            _mm_storeu_si128((__m128i*)(yb + 4 + 16 * j), q8);
            const int16_t bs = (int16_t)_mm512_reduce_add_epi32(_mm512_cvtepi8_epi32(q8));   // the sum of the stored quants
            std::memcpy(yb + 260 + 2 * j, &bs, 2);
        }
        const float d = 1.0f / iscale;
        std::memcpy(yb, &d, 4);
    }
}

}  // namespace avx512

namespace {
const ActKernel kTable[] = {
    {avx512::quantize_q8_0_avx512, Type::Q8_0, Arith::Avx2, Isa::Avx512, "avx512_q8_0"},
    {avx512::quantize_q8_1_avx512, Type::Q8_1, Arith::Avx2, Isa::Avx512, "avx512_q8_1"},
    {avx512::quantize_q8_K_avx512, Type::Q8_K, Arith::Avx2, Isa::Avx512, "avx512_q8_K"},
};
}  // namespace

ActTable avx512_act_table() noexcept { return {kTable, (int)(sizeof kTable / sizeof kTable[0])}; }

}  // namespace strata::quant
