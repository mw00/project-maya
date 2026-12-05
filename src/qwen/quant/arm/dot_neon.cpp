// src/quant/arm/dot_neon.cpp - the NEON tier's dot-kernel table and Strata's optimised kernels for Q8_0, Q4_K, Q5_K and IQ4_XS.
//
// Compiled with -march=armv8.2-a+dotprod+fp16+i8mm (no SVE), GCC or Apple Clang (cmake/backends/quant.cmake).  The namespace neon holds the
// reference kernels dot_<N> (arm_dots.inc, with arm_helpers.inc and arm_tables.inc: included here, not part of this file) which are the bit oracles
// of the four optimised kernels below.  The optimised kernels give the oracle's bits exactly: the integer sums are exact, and the float steps are
// the oracle's, found by probing it (tests/clean_p2/neon_probe_*.cpp, neon_model_*.cpp):
//
//   Q8_0 x Q8_0   blocks are taken in pairs, the even block into accumulator A0 and the odd block into A1, each a float32x4 over the four int32
//                 lanes of the block (lane l: elements 4l..4l+3 and 16+4l..16+4l+3): A_k[l] = fma(d, float(I_l), A_k[l]) with d = dw * da;
//                 result = (A0[0]+A0[1])+(A0[2]+A0[3]) + the same for A1; a last odd block is one scalar step s = fma(d, float(whole block sum), s).
//   Q4_K x Q8_K   one scalar chain over the blocks: s = fma(-dmin_b, float(summin), s); then s = fma(d_b, float(sumi), s), with d_b = yd * dx,
//                 dmin_b = yd * dxmin, sumi = sum sc_j I_j and summin = sum m_j (bsums[2j] + bsums[2j+1]) in exact int32.
//   Q5_K x Q8_K   per block q = fma(d_b, float(sumi), -(dmin_b * float(summin))), then s = s + q along one chain.
//   IQ4_XS x Q8_K one scalar chain: s = fma(d_b, float(sumi), s), sumi = sum (ls_ib - 32) * sum kvalues[nibble] qa.
//
// Layouts (FORMAT-SPEC): Q8_0 34 bytes (d half, qs[32]); Q8_K 292 bytes (d float, qs[256], bsums[16] int16 at 260); Q4_K 144 (d, dmin, scales[12], qs[128]);
// Q5_K 176 (d, dmin, scales[12], qh[32], qs[128]); IQ4_XS 136 (d, scales_h u16, scales_l[4], qs[128]).
#include "tier_common.hpp"

#include "../generic.hpp"
#include "../registry.hpp"
#include "maya/qwen/quant/dot.hpp"

namespace maya::qwen::quant {
namespace neon {

#include "arm_helpers.inc"
#include "arm_tables.inc"
#include "arm_dots.inc"

#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)

namespace {

inline uint16_t dn_u16(const uint8_t* p) {
    uint16_t t;
    std::memcpy(&t, p, sizeof t);
    return t;
}
inline float dn_h2f(const uint8_t* p) {
    __fp16 t;
    std::memcpy(&t, p, sizeof t);
    return (float) t;
}
inline float dn_f32(const uint8_t* p) {
    float f;
    std::memcpy(&f, p, sizeof f);
    return f;
}
// (x0 + x1) + (x2 + x3)
inline float dn_hsum(float32x4_t x) {
    const float32x2_t p = vpadd_f32(vget_low_f32(x), vget_high_f32(x));
    return vget_lane_f32(p, 0) + vget_lane_f32(p, 1);
}
// exact int32 dot of 32 signed bytes: one int32x4 whose lane l sums the products of bytes 4l..4l+3 of both halves
inline int32x4_t dn_dot32(const int8_t* w, const int8_t* a) {
    const int8x16x2_t wv = vld1q_s8_x2(w), av = vld1q_s8_x2(a);
    return vdotq_s32(vdotq_s32(vdupq_n_s32(0), wv.val[0], av.val[0]), wv.val[1], av.val[1]);
}
// the same for two 16-byte halves already loaded
inline int32x4_t dn_dot32v(int8x16_t w0, int8x16_t w1, const int8_t* a) {
    return vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(a)), w1, vld1q_s8(a + 16));
}

const int8_t dn_kvalues[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// the eight 6-bit scales and minimums of a Q4_K / Q5_K block (scales[12] at s; 12 bytes are read):
//   scl = int32 sc[0..3], sch = int32 sc[4..7], mn = int16 m[0..7].  The bit shuffling is done on 32-bit integers (scalar pipes), the widening
//   is three table lookups.
const uint8_t dn_idx_scl[16] = {0, 255, 255, 255, 1, 255, 255, 255, 2, 255, 255, 255, 3, 255, 255, 255};
const uint8_t dn_idx_sch[16] = {8, 255, 255, 255, 9, 255, 255, 255, 10, 255, 255, 255, 11, 255, 255, 255};
const uint8_t dn_idx_mn[16] = {4, 255, 5, 255, 6, 255, 7, 255, 12, 255, 13, 255, 14, 255, 15, 255};

inline void dn_scales_k(const uint8_t* s, int32x4_t& scl, int32x4_t& sch, int16x8_t& mn) {
    uint32_t u0, u1, u2;
    std::memcpy(&u0, s, 4);
    std::memcpy(&u1, s + 4, 4);
    std::memcpy(&u2, s + 8, 4);
    const uint32_t k6 = 0x3f3f3f3fu, k4 = 0x0f0f0f0fu, k2 = 0x03030303u;
    const uint32_t sc_lo = u0 & k6, mn_lo = u1 & k6;
    const uint32_t sc_hi = (u2 & k4) | (((u0 >> 6) & k2) << 4);
    const uint32_t mn_hi = ((u2 >> 4) & k4) | (((u1 >> 6) & k2) << 4);
    // bytes [sc0..3 | m0..3 | sc4..7 | m4..7]
    const uint8x16_t v = vreinterpretq_u8_u64(vcombine_u64(vcreate_u64((uint64_t) sc_lo | ((uint64_t) mn_lo << 32)), vcreate_u64((uint64_t) sc_hi | ((uint64_t) mn_hi << 32))));
    scl = vreinterpretq_s32_u8(vqtbl1q_u8(v, vld1q_u8(dn_idx_scl)));
    sch = vreinterpretq_s32_u8(vqtbl1q_u8(v, vld1q_u8(dn_idx_sch)));
    mn = vreinterpretq_s16_u8(vqtbl1q_u8(v, vld1q_u8(dn_idx_mn)));
}

// sum_j m_j * (bsums[2j] + bsums[2j+1]), exact, as four int32 partial sums
inline int32x4_t dn_summin(int16x8_t mn, const uint8_t* ybsums) {
    const int16x8_t lo = vreinterpretq_s16_u8(vld1q_u8(ybsums));
    const int16x8_t hi = vreinterpretq_s16_u8(vld1q_u8(ybsums + 16));
    const int16x8_t pair = vpaddq_s16(lo, hi);   // 8 sums of two bsums (|value| <= 4064)
    return vmlal_s16(vmull_s16(vget_low_s16(pair), vget_low_s16(mn)), vget_high_s16(pair), vget_high_s16(mn));
}
// (sum of a, sum of b) of two int32x4 as a float pair
inline float32x2_t dn_sums2f(int32x4_t a, int32x4_t b) {
    const int32x4_t r = vpaddq_s32(a, b);
    return vcvt_f32_s32(vpadd_s32(vget_low_s32(r), vget_high_s32(r)));
}

}  // namespace

// one pair of blocks (even block at index ib, odd block at ib + 1): the four half scales are loaded as lanes of one vector and converted together,
// d = (dw0 * da0, dw1 * da1), then each block's four int32 lane sums are fused into its accumulator
#define DN_Q80_PAIR(IB)                                                                                  \
    {                                                                                                    \
        const uint8_t* w0 = w + 34 * (IB);                                                               \
        const uint8_t* a0 = a + 34 * (IB);                                                               \
        const uint8_t* w1 = w0 + 34;                                                                     \
        const uint8_t* a1 = a0 + 34;                                                                     \
        uint16x4_t hs = vld1_lane_u16((const uint16_t*) w0, vdup_n_u16(0), 0);                           \
        hs = vld1_lane_u16((const uint16_t*) w1, hs, 1);                                                 \
        hs = vld1_lane_u16((const uint16_t*) a0, hs, 2);                                                 \
        hs = vld1_lane_u16((const uint16_t*) a1, hs, 3);                                                 \
        const float32x4_t f = vcvt_f32_f16(vreinterpret_f16_u16(hs));                                    \
        const float32x2_t d = vmul_f32(vget_low_f32(f), vget_high_f32(f));                               \
        const int32x4_t p0 = dn_dot32((const int8_t*) (w0 + 2), (const int8_t*) (a0 + 2));               \
        const int32x4_t p1 = dn_dot32((const int8_t*) (w1 + 2), (const int8_t*) (a1 + 2));               \
        acc0 = vfmaq_lane_f32(acc0, vcvtq_f32_s32(p0), d, 0);                                            \
        acc1 = vfmaq_lane_f32(acc1, vcvtq_f32_s32(p1), d, 1);                                            \
    }

void dot_q8_0_q8_0_opt(int n, float* MAYA_QWEN_RESTRICT s, const void* MAYA_QWEN_RESTRICT vx, const void* MAYA_QWEN_RESTRICT vy) {
    const uint8_t* w = (const uint8_t*) vx;
    const uint8_t* a = (const uint8_t*) vy;
    const int nb = n / 32;
    float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
    int ib = 0;
    for (; ib + 7 < nb; ib += 8) {   // four pairs per turn (the accumulators still see the blocks in order)
        DN_Q80_PAIR(ib)
        DN_Q80_PAIR(ib + 2)
        DN_Q80_PAIR(ib + 4)
        DN_Q80_PAIR(ib + 6)
    }
    for (; ib + 3 < nb; ib += 4) {
        DN_Q80_PAIR(ib)
        DN_Q80_PAIR(ib + 2)
    }
    for (; ib + 1 < nb; ib += 2) DN_Q80_PAIR(ib)
    float sum = dn_hsum(acc0) + dn_hsum(acc1);
    for (; ib < nb; ++ib) {
        const uint8_t* w0 = w + 34 * ib;
        const uint8_t* a0 = a + 34 * ib;
        const int32_t i = vaddvq_s32(dn_dot32((const int8_t*) (w0 + 2), (const int8_t*) (a0 + 2)));
        sum = std::fmaf(dn_h2f(w0) * dn_h2f(a0), (float) i, sum);
    }
    *s = sum;
}

// weights of one 64-element group g of a Q4_K block: low nibbles are sub-block 2g, high nibbles 2g+1
#define DN_Q4K_GROUP(G, SCV, LA, LB)                                                                                                    \
    {                                                                                                                                   \
        const uint8x16_t b0 = vld1q_u8(qs + 32 * (G)), b1 = vld1q_u8(qs + 32 * (G) + 16);                                              \
        const int8_t* qg = qa + 64 * (G);                                                                                               \
        const int32x4_t d_lo = dn_dot32v(vreinterpretq_s8_u8(vandq_u8(b0, m4)), vreinterpretq_s8_u8(vandq_u8(b1, m4)), qg);            \
        const int32x4_t d_hi = dn_dot32v(vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)), vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)), qg + 32);     \
        isum = vmlaq_laneq_s32(isum, d_lo, SCV, LA);                                                                                    \
        isum = vmlaq_laneq_s32(isum, d_hi, SCV, LB);                                                                                    \
    }

void dot_q4_K_q8_K_opt(int n, float* MAYA_QWEN_RESTRICT s, const void* MAYA_QWEN_RESTRICT vx, const void* MAYA_QWEN_RESTRICT vy) {
    const uint8_t* w = (const uint8_t*) vx;
    const uint8_t* y = (const uint8_t*) vy;
    const int nb = n / 256;
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    float sum = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t* wb = w + 144 * ib;
        const uint8_t* yb = y + 292 * ib;
        int32x4_t scl, sch;
        int16x8_t mn;
        dn_scales_k(wb + 4, scl, sch, mn);
        const int8_t* qa = (const int8_t*) (yb + 4);
        const uint8_t* qs = wb + 16;
        int32x4_t isum = vdupq_n_s32(0);
        DN_Q4K_GROUP(0, scl, 0, 1)
        DN_Q4K_GROUP(1, scl, 2, 3)
        DN_Q4K_GROUP(2, sch, 0, 1)
        DN_Q4K_GROUP(3, sch, 2, 3)
        const float32x2_t fs = dn_sums2f(isum, dn_summin(mn, yb + 260));   // (sumi, summin) as floats
        const float yd = dn_f32(yb);
        const float d = yd * dn_h2f(wb);
        const float dm = yd * dn_h2f(wb + 2);
        sum = std::fmaf(-dm, vget_lane_f32(fs, 1), sum);
        sum = std::fmaf(d, vget_lane_f32(fs, 0), sum);
    }
    *s = sum;
}

// the fifth bit of sub-block J moved to bit 4 of each byte of qh, merged into the nibbles with a bit select
#define DN_Q5K_GROUP(G, SCV, LA, LB)                                                                                                    \
    {                                                                                                                                   \
        const uint8x16_t b0 = vld1q_u8(qs + 32 * (G)), b1 = vld1q_u8(qs + 32 * (G) + 16);                                              \
        const int8x16_t sa = vdupq_n_s8((int8_t) (4 - 2 * (G))), sb = vdupq_n_s8((int8_t) (3 - 2 * (G)));                              \
        const int8x16_t lo0 = vreinterpretq_s8_u8(vbslq_u8(m10, vshlq_u8(qh0, sa), vandq_u8(b0, m4)));                                  \
        const int8x16_t lo1 = vreinterpretq_s8_u8(vbslq_u8(m10, vshlq_u8(qh1, sa), vandq_u8(b1, m4)));                                  \
        const int8x16_t hi0 = vreinterpretq_s8_u8(vbslq_u8(m10, vshlq_u8(qh0, sb), vshrq_n_u8(b0, 4)));                                 \
        const int8x16_t hi1 = vreinterpretq_s8_u8(vbslq_u8(m10, vshlq_u8(qh1, sb), vshrq_n_u8(b1, 4)));                                 \
        const int8_t* qg = qa + 64 * (G);                                                                                               \
        const int32x4_t d_lo = dn_dot32v(lo0, lo1, qg);                                                                                 \
        const int32x4_t d_hi = dn_dot32v(hi0, hi1, qg + 32);                                                                            \
        isum = vmlaq_laneq_s32(isum, d_lo, SCV, LA);                                                                                    \
        isum = vmlaq_laneq_s32(isum, d_hi, SCV, LB);                                                                                    \
    }

void dot_q5_K_q8_K_opt(int n, float* MAYA_QWEN_RESTRICT s, const void* MAYA_QWEN_RESTRICT vx, const void* MAYA_QWEN_RESTRICT vy) {
    const uint8_t* w = (const uint8_t*) vx;
    const uint8_t* y = (const uint8_t*) vy;
    const int nb = n / 256;
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    const uint8x16_t m10 = vdupq_n_u8(0x10);
    float sum = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t* wb = w + 176 * ib;
        const uint8_t* yb = y + 292 * ib;
        int32x4_t scl, sch;
        int16x8_t mn;
        dn_scales_k(wb + 4, scl, sch, mn);
        const int8_t* qa = (const int8_t*) (yb + 4);
        const uint8x16_t qh0 = vld1q_u8(wb + 16), qh1 = vld1q_u8(wb + 32);
        const uint8_t* qs = wb + 48;
        int32x4_t isum = vdupq_n_s32(0);
        DN_Q5K_GROUP(0, scl, 0, 1)
        DN_Q5K_GROUP(1, scl, 2, 3)
        DN_Q5K_GROUP(2, sch, 0, 1)
        DN_Q5K_GROUP(3, sch, 2, 3)
        const float32x2_t fs = dn_sums2f(isum, dn_summin(mn, yb + 260));   // (sumi, summin) as floats
        const float yd = dn_f32(yb);
        const float d = yd * dn_h2f(wb);
        const float dm = yd * dn_h2f(wb + 2);
        const float pm = dm * vget_lane_f32(fs, 1);   // rounded first
        sum = sum + std::fmaf(d, vget_lane_f32(fs, 0), -pm);
    }
    *s = sum;
}

void dot_iq4_xs_q8_K_opt(int n, float* MAYA_QWEN_RESTRICT s, const void* MAYA_QWEN_RESTRICT vx, const void* MAYA_QWEN_RESTRICT vy) {
    const uint8_t* w = (const uint8_t*) vx;
    const uint8_t* y = (const uint8_t*) vy;
    const int nb = n / 256;
    const uint8x16_t m4 = vdupq_n_u8(0x0f);
    const int8x16_t kv = vld1q_s8(dn_kvalues);
    float sum = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t* wb = w + 136 * ib;
        const uint8_t* yb = y + 292 * ib;
        const uint16_t sh = (uint16_t) (wb[2] | (wb[3] << 8));
        const uint8_t* sl = wb + 4;
        const uint8_t* qs = wb + 8;
        const int8_t* qa = (const int8_t*) (yb + 4);
        int32x4_t isum = vdupq_n_s32(0);
        for (int g = 0; g < 8; ++g) {
            const int ls = ((sl[g >> 1] >> (4 * (g & 1))) & 15) | (((sh >> (2 * g)) & 3) << 4);
            const uint8x16_t q = vld1q_u8(qs + 16 * g);
            const int8x16_t lo = vqtbl1q_s8(kv, vandq_u8(q, m4));
            const int8x16_t hi = vqtbl1q_s8(kv, vshrq_n_u8(q, 4));
            isum = vmlaq_n_s32(isum, dn_dot32v(lo, hi, qa + 32 * g), ls - 32);
        }
        const int32_t sumi = vaddvq_s32(isum);
        const float d = dn_f32(yb) * dn_h2f(wb);
        sum = std::fmaf(d, (float) sumi, sum);
    }
    *s = sum;
}

#endif  // __ARM_NEON && __ARM_FEATURE_DOTPROD

}  // namespace neon

namespace {

#define ENTRY(W, A, N) {neon::dot_##N, Type::W, Type::A, Arith::Neon, Isa::Neon, "neon_" #N}
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
#define ENTRY_OPT(W, A, N) {neon::dot_##N##_opt, Type::W, Type::A, Arith::Neon, Isa::Neon, "neon_" #N}
#else
#define ENTRY_OPT(W, A, N) ENTRY(W, A, N)
#endif

const DotKernel kTable[] = {
    ENTRY(Q2_0, Q8_0, q2_0_q8_0),
    ENTRY(Q4_0, Q8_0, q4_0_q8_0),
    ENTRY(Q4_1, Q8_1, q4_1_q8_1),
    ENTRY(Q5_0, Q8_0, q5_0_q8_0),
    ENTRY(Q5_1, Q8_1, q5_1_q8_1),
    ENTRY(Q8_0, Q8_0, q8_0_q8_0),   // the oracle: the optimised kernel measured 2 to 4 % slower than it on an M4
    ENTRY(IQ4_NL, Q8_0, iq4_nl_q8_0),
    ENTRY(MXFP4, Q8_0, mxfp4_q8_0),
    ENTRY(NVFP4, Q8_0, nvfp4_q8_0),
    ENTRY(Q2_K, Q8_K, q2_K_q8_K),
    ENTRY(Q3_K, Q8_K, q3_K_q8_K),
    ENTRY_OPT(Q4_K, Q8_K, q4_K_q8_K),
    ENTRY_OPT(Q5_K, Q8_K, q5_K_q8_K),
    ENTRY(Q6_K, Q8_K, q6_K_q8_K),
    ENTRY(IQ1_S, Q8_K, iq1_s_q8_K),
    ENTRY(IQ1_M, Q8_K, iq1_m_q8_K),
    ENTRY(IQ2_XXS, Q8_K, iq2_xxs_q8_K),
    ENTRY(IQ2_XS, Q8_K, iq2_xs_q8_K),
    ENTRY(IQ2_S, Q8_K, iq2_s_q8_K),
    ENTRY(IQ3_XXS, Q8_K, iq3_xxs_q8_K),
    ENTRY(IQ3_S, Q8_K, iq3_s_q8_K),
    ENTRY_OPT(IQ4_XS, Q8_K, iq4_xs_q8_K),
};

#undef ENTRY
#undef ENTRY_OPT

}  // namespace

DotTable neon_dot_table() noexcept { return {kTable, (int) (sizeof kTable / sizeof kTable[0])}; }

}  // namespace strata::quant
