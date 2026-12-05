// src/quant/arm/arm_act.inc - the Neon contract's activation quantizers: Q8_0, Q8_1 (float rows -> blocks of 32) and Q8_K (blocks of 256).
//
// Included into namespace strata::quant::neon by arm/act_neon.cpp (which includes arm_helpers.inc first and registers the three functions below);
// every helper here is named an_* so nothing can collide with that file.  Written from phaseA-tests/hy4gguf/FORMAT-SPEC.md Part II section 19
// (row Neon) and section 6; block layouts are written as byte offsets (Q8_0: d half @0, qs[32] @2; Q8_1: d half @0, s half @2, qs[32] @4;
// Q8_K: d float @0, qs[256] @4, bsums[16] int16 @260).
//
//   Q8_0   amax = max |x|, d = amax / 127, id = 1 / d (0 when d is 0), q = half-even(x * id), d stored as half(d)
//   Q8_1   the same q and d, plus s = half(d * sum q) with d the float32 value before the half rounding
//   Q8_K   mx = the first element of largest magnitude (sign kept), iscale = -127 / mx, q = min(127, nearest_int(iscale * x)) half-even,
//          bsums[t] = sum of q over 16, d = 1 / iscale; an all-zero block gives zeros and d = 0.
//          The product iscale * x is rounded to float32 before the rounding to an integer (Clang, Apple Clang); a GCC build fuses it into the
//          rounding step (what its contraction does to the reference), kept here as a separate code path so the bits stay those of each build.
//
// Without __ARM_NEON the same three functions are plain scalar code with the same results.

#include <cstring>

#if defined(__ARM_NEON)

static inline float an_h2f(uint16_t h) {
    __fp16 t;
    std::memcpy(&t, &h, sizeof t);
    return (float) t;
}
static inline uint16_t an_f2h(float f) {
    const __fp16 t = (__fp16) f;
    uint16_t r;
    std::memcpy(&r, &t, sizeof r);
    return r;
}

// the 32 floats of one Q8_0 / Q8_1 block as 8 quads; returns amax
static inline float an_amax32(const float* x, float32x4_t* v) {
    float32x4_t m = vdupq_n_f32(0.0f);
    for (int i = 0; i < 8; ++i) {
        v[i] = vld1q_f32(x + 4 * i);
        m = vmaxq_f32(m, vabsq_f32(v[i]));
    }
    return vmaxvq_f32(m);
}

// quantize 32 floats with the scale factor id into q (int8), returns the sum of the codes
static inline int an_quant32(const float32x4_t* v, float id, int8_t* q) {
    int32x4_t acc = vdupq_n_s32(0);
    for (int i = 0; i < 4; ++i) {
        const int32x4_t a = vcvtnq_s32_f32(vmulq_n_f32(v[2 * i], id));
        const int32x4_t b = vcvtnq_s32_f32(vmulq_n_f32(v[2 * i + 1], id));
        acc = vaddq_s32(acc, vaddq_s32(a, b));
        const int16x8_t h = vcombine_s16(vmovn_s32(a), vmovn_s32(b));
        vst1_s8(q + 8 * i, vmovn_s16(h));
    }
    return vaddvq_s32(acc);
}

void quantize_q8_0(const float* MAYA_QWEN_RESTRICT x, void* MAYA_QWEN_RESTRICT vy, int64_t k) {
    uint8_t* y = (uint8_t*) vy;
    const int64_t nb = k / 32;
    for (int64_t b = 0; b < nb; ++b) {
        float32x4_t v[8];
        const float amax = an_amax32(x + 32 * b, v);
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t dh = an_f2h(d);
        std::memcpy(y + 34 * b, &dh, 2);
        (void) an_quant32(v, id, (int8_t*) (y + 34 * b + 2));
    }
}

void quantize_q8_1(const float* MAYA_QWEN_RESTRICT x, void* MAYA_QWEN_RESTRICT vy, int64_t k) {
    uint8_t* y = (uint8_t*) vy;
    const int64_t nb = k / 32;
    for (int64_t b = 0; b < nb; ++b) {
        float32x4_t v[8];
        const float amax = an_amax32(x + 32 * b, v);
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const int sum = an_quant32(v, id, (int8_t*) (y + 36 * b + 4));
        const uint16_t dh = an_f2h(d);
        const uint16_t sh = an_f2h(d * (float) sum);
        std::memcpy(y + 36 * b, &dh, 2);
        std::memcpy(y + 36 * b + 2, &sh, 2);
    }
}

// nearest_int of the product iscale * x as an integer quad, clamped above at 127: the magic-number rounding (add 1.5 * 2^23, then the low 23 bits
// of the float pattern minus 2^22), which equals round-half-even for |product| < 2^22 and gives the same wrapped values as the scalar reference
// for the huge or non-finite products a subnormal block maximum produces (iscale = -inf).
static inline int32x4_t an_q8k_code(float32x4_t xv, float iscale) {
    const float32x4_t magic = vdupq_n_f32(12582912.0f);
#if defined(__clang__)
    const float32x4_t p = vmulq_n_f32(xv, iscale);   // the product is rounded to float32 first (a separate statement: no contraction)
    const float32x4_t t = vaddq_f32(p, magic);
#else
    const float32x4_t t = vfmaq_n_f32(magic, xv, iscale);   // fused: one rounding of iscale * x + 2^23 + 2^22 (what GCC's contraction gives the reference)
#endif
    const int32x4_t q = vsubq_s32(vandq_s32(vreinterpretq_s32_f32(t), vdupq_n_s32(0x007fffff)), vdupq_n_s32(0x00400000));
    return vminq_s32(q, vdupq_n_s32(127));
}

void quantize_q8_K(const float* MAYA_QWEN_RESTRICT x, void* MAYA_QWEN_RESTRICT vy, int64_t k) {
    uint8_t* y = (uint8_t*) vy;
    const int64_t nb = k / 256;
    for (int64_t b = 0; b < nb; ++b) {
        const float* xb = x + 256 * b;
        uint8_t* yb = y + 292 * b;
        int8_t* qs = (int8_t*) (yb + 4);
        int16_t bs[16];
        float32x4_t m = vdupq_n_f32(0.0f);
        for (int i = 0; i < 64; ++i) m = vmaxq_f32(m, vabsq_f32(vld1q_f32(xb + 4 * i)));
        const float amax = vmaxvq_f32(m);
        if (amax == 0.0f) {   // an all-zero block: d = 0 and zero codes; bsums is left as it is (the reference does not write it; callers hand in zeroed blocks)
            const float zero = 0.0f;
            std::memcpy(yb, &zero, 4);
            std::memset(yb + 4, 0, 256);
            continue;
        }
        // the first element of largest magnitude keeps its sign
        float mx = 0.0f;
        const float32x4_t am = vdupq_n_f32(amax);
        for (int i = 0; i < 64; ++i) {
            const uint32x4_t eq = vceqq_f32(vabsq_f32(vld1q_f32(xb + 4 * i)), am);
            if (vmaxvq_u32(eq) != 0) {
                for (int l = 0; l < 4; ++l)
                    if (std::fabs(xb[4 * i + l]) == amax) { mx = xb[4 * i + l]; break; }
                break;
            }
        }
        const float iscale = -127.0f / mx;
        for (int t = 0; t < 16; ++t) {
            int32x4_t acc = vdupq_n_s32(0);
            int16x8_t h[2];
            for (int j = 0; j < 2; ++j) {
                const int32x4_t a = an_q8k_code(vld1q_f32(xb + 16 * t + 8 * j), iscale);
                const int32x4_t c = an_q8k_code(vld1q_f32(xb + 16 * t + 8 * j + 4), iscale);
                acc = vaddq_s32(acc, vaddq_s32(a, c));
                h[j] = vcombine_s16(vmovn_s32(a), vmovn_s32(c));
            }
            vst1q_s8(qs + 16 * t, vcombine_s8(vmovn_s16(h[0]), vmovn_s16(h[1])));
            bs[t] = (int16_t) vaddvq_s32(acc);
        }
        const float d = 1.0f / iscale;
        std::memcpy(yb, &d, 4);
        std::memcpy(yb + 260, bs, 32);
    }
}

#else   // portable scalar versions (same results)

static inline float an_h2f(uint16_t h) { return fp16_to_fp32(h); }
static inline uint16_t an_f2h(float f) { return fp32_to_fp16(f); }

static inline int an_rne(float v) { return (int) std::nearbyintf(v); }

void quantize_q8_0(const float* MAYA_QWEN_RESTRICT x, void* MAYA_QWEN_RESTRICT vy, int64_t k) {
    uint8_t* y = (uint8_t*) vy;
    for (int64_t b = 0; b < k / 32; ++b) {
        const float* xb = x + 32 * b;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(xb[i]));
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        const uint16_t dh = an_f2h(d);
        std::memcpy(y + 34 * b, &dh, 2);
        for (int i = 0; i < 32; ++i) y[34 * b + 2 + i] = (uint8_t) (int8_t) an_rne(xb[i] * id);
    }
}

void quantize_q8_1(const float* MAYA_QWEN_RESTRICT x, void* MAYA_QWEN_RESTRICT vy, int64_t k) {
    uint8_t* y = (uint8_t*) vy;
    for (int64_t b = 0; b < k / 32; ++b) {
        const float* xb = x + 32 * b;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(xb[i]));
        const float d = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        int sum = 0;
        for (int i = 0; i < 32; ++i) {
            const int q = an_rne(xb[i] * id);
            y[36 * b + 4 + i] = (uint8_t) (int8_t) q;
            sum += q;
        }
        const uint16_t dh = an_f2h(d), sh = an_f2h(d * (float) sum);
        std::memcpy(y + 36 * b, &dh, 2);
        std::memcpy(y + 36 * b + 2, &sh, 2);
    }
}

void quantize_q8_K(const float* MAYA_QWEN_RESTRICT x, void* MAYA_QWEN_RESTRICT vy, int64_t k) {
    uint8_t* y = (uint8_t*) vy;
    for (int64_t b = 0; b < k / 256; ++b) {
        const float* xb = x + 256 * b;
        uint8_t* yb = y + 292 * b;
        float amax = 0.0f, mx = 0.0f;
        for (int i = 0; i < 256; ++i)
            if (std::fabs(xb[i]) > amax) { amax = std::fabs(xb[i]); mx = xb[i]; }
        if (amax == 0.0f) {
            std::memset(yb, 0, 260);
            continue;
        }
        const float iscale = -127.0f / mx;
        int16_t bs[16] = {0};
        for (int i = 0; i < 256; ++i) {
            volatile float p = iscale * xb[i];   // rounded to float32 before the integer rounding
            int q = an_rne(p);
            if (q > 127) q = 127;
            yb[4 + i] = (uint8_t) (int8_t) q;
            bs[i / 16] = (int16_t) (bs[i / 16] + q);
        }
        const float d = 1.0f / iscale;
        std::memcpy(yb, &d, 4);
        std::memcpy(yb + 260, bs, 32);
    }
}

#endif
