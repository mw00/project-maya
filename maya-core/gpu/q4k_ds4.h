// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4k_ds4.h - portable CUDA / HIP / CPU-emu device kernels for DeepSeek-V4.1-Flash (models/ds4).
// Zero raw sqrtf (uses portable q4_sqrtf throughout), explicit NaN and bounds guards.
#pragma once

#include "../q4_exact.h"
#include "q4_gpu.h"
#include "q4a_ds4.h"
#include "q4k_gemvf.h"
#include "q4k_moe.h"
#include "q4k_w12.h"

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
#    include <mma.h>
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
#    include "q4k_mma_amd.h"
#endif

#include <cmath>
#include <cstdint>
#include <cstring>

constexpr int q4k_ds4_nt = 256;

// -----------------------------------------------------------------------------
// Portable math & exact quant-rounding helpers
// -----------------------------------------------------------------------------

Q4_DEV float q4ds4_cosf(float x) {
#if defined(Q4_GPU_METAL)
    return metal::precise::cos(x);
#elif defined(Q4_GPU_SYCL)
    return sycl::cos(x);
#else
    return cosf(x);
#endif
}

Q4_DEV float q4ds4_sinf(float x) {
#if defined(Q4_GPU_METAL)
    return metal::precise::sin(x);
#elif defined(Q4_GPU_SYCL)
    return sycl::sin(x);
#else
    return sinf(x);
#endif
}

Q4_DEV bool q4ds4_is_finite(float x) {
    return (q4_as_u32(x) & 0x7f800000u) != 0x7f800000u;
}

Q4_DEV float q4ds4_pow2_ceil(float x) {
    const uint32_t b = q4_as_u32(x);
    const int32_t  e = (int32_t) ((b >> 23) & 0xffu) - 127 + ((b & 0x7fffffu) != 0u ? 1 : 0);
    const int32_t  ec = (e < -126) ? -126 : ((e > 127) ? 127 : e);
    return q4_as_f32((uint32_t) (ec + 127) << 23);
}

// IEEE E4M3FN nearest-even round (values clamped to [-448, 448]).
Q4_DEV float q4ds4_e4m3_round(float v) {
    const uint32_t b   = q4_as_u32(v);
    const uint32_t sg  = b & 0x80000000u;
    float          a   = q4_as_f32(b & 0x7fffffffu);
    if (!q4ds4_is_finite(a)) return 0.0f;
    if (a > 448.0f) a = 448.0f;
    if (a < 0.0009765625f) return q4_as_f32(sg);  // < 2^-10 -> 0
    if (a < 0.015625f) {
        // Subnormal E4M3: multiples of 2^-9, nearest-even.
        const float    scaled = a * 512.0f;
        const uint32_t fl     = (uint32_t) scaled;
        const float    frac   = scaled - (float) fl;
        const uint32_t q      = (frac > 0.5f || (frac == 0.5f && (fl & 1u) != 0u)) ? (fl + 1u) : fl;
        const float    res    = (float) q * 0.001953125f;
        return q4_as_f32(q4_as_u32(res) | sg);
    }
    // Normal E4M3: round 23-bit significand to 3 mantissa bits (nearest-even at bit 20).
    uint32_t ab = q4_as_u32(a);
    const uint32_t lsb = (ab >> 20) & 1u;
    ab += 0x0007ffffu + lsb;
    ab &= 0xfff00000u;
    float res = q4_as_f32(ab);
    if (res > 448.0f) res = 448.0f;
    return q4_as_f32(q4_as_u32(res) | sg);
}

// IEEE E2M1 nearest-even round (magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6).
Q4_DEV float q4ds4_e2m1_round(float v) {
    const uint32_t sg = q4_as_u32(v) & 0x80000000u;
    const float    a  = q4_fabsf(v);
    float          r  = 0.0f;
    if (a <= 0.25f) r = 0.0f;
    else if (a < 0.75f) r = 0.5f;
    else if (a <= 1.25f) r = 1.0f;
    else if (a < 1.75f) r = 1.5f;
    else if (a <= 2.5f) r = 2.0f;
    else if (a < 3.5f) r = 3.0f;
    else if (a <= 5.0f) r = 4.0f;
    else r = 6.0f;
    return q4_as_f32(q4_as_u32(r) | sg);
}

Q4_DEV float q4ds4_bf16_round(float v) {
    const uint32_t u = q4_as_u32(v);
    if ((u & 0x7f800000u) == 0x7f800000u) return v;
    const uint32_t lsb = (u >> 16) & 1u;
    return q4_as_f32((u + 0x7fffu + lsb) & 0xffff0000u);
}

Q4_DEV uint8_t q4ds4_f32_to_e4m3_byte(float value) {
    const uint32_t bits = q4_as_u32(value);
    const uint32_t sign = (bits >> 31) ? 0x80u : 0x00u;
    const uint32_t mag  = bits & 0x7fffffffu;
    if (mag >= 0x7f800000u) return (uint8_t) (sign | 0x7eu);
    if (mag == 0u) return (uint8_t) sign;
    const float a = q4_as_f32(mag);
    if (a >= 448.0f) return (uint8_t) (sign | 0x7eu);
    if (a < 0.015625f) {
        const float scaled = a * 512.0f;
        const float fl     = floorf(scaled);
        const float df     = scaled - fl;
        uint32_t    q      = (uint32_t) fl;
        if (df > 0.5f || (df == 0.5f && (q & 1u) != 0u)) ++q;
        if (q >= 8u) return (uint8_t) (sign | 0x08u);
        return (uint8_t) (sign | q);
    }
    const uint32_t r = mag + 0x0007ffffu + ((mag >> 20) & 1u);
    const int32_t  e = (int32_t) ((r >> 23) & 0xffu) - 120;
    const uint32_t m = (r >> 20) & 0x07u;
    if (e >= 15 && m >= 7u) return (uint8_t) (sign | 0x7eu);
    if (e <= 0) return (uint8_t) sign;
    return (uint8_t) (sign | ((uint32_t) e << 3) | m);
}

Q4_DEV uint8_t q4ds4_f32_to_e2m1_nib(float value) {
    const uint32_t bits = q4_as_u32(value);
    const uint8_t  sign = (bits >> 31) ? 0x08u : 0x00u;
    const float    a    = q4_fabsf(value);
    uint8_t        code = 0u;
    if (a <= 0.25f) code = 0u;
    else if (a < 0.75f) code = 1u;
    else if (a <= 1.25f) code = 2u;
    else if (a < 1.75f) code = 3u;
    else if (a <= 2.5f) code = 4u;
    else if (a < 3.5f) code = 5u;
    else if (a <= 5.0f) code = 6u;
    else code = 7u;
    return (uint8_t) (sign | code);
}

Q4_DEV void q4ds4_encode_nvfp4_block(const float * src16, uint8_t * dst9) {
    float amax = 0.0f;
    for (int i = 0; i < 16; ++i) {
        const float av = q4_fabsf(src16[i]);
        if (av > amax) amax = av;
    }
    uint8_t sbyte = q4ds4_f32_to_e4m3_byte(amax / 6.0f);
    if (amax > 0.0f && (sbyte & 0x7fu) == 0u) sbyte = 0x01u;
    const float d     = q4w_e4m3_to_f32(sbyte);
    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    dst9[0]           = sbyte;
    for (int j = 0; j < 8; ++j) {
        const uint8_t lo = q4ds4_f32_to_e2m1_nib(src16[2 * j] * inv_d);
        const uint8_t hi = q4ds4_f32_to_e2m1_nib(src16[2 * j + 1] * inv_d);
        dst9[1 + j]      = (uint8_t) ((lo & 0x0fu) | ((hi & 0x0fu) << 4));
    }
}

Q4_DEV void q4ds4_encode_mxfp8_block(const float * src32, uint8_t * dst33) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float av = q4_fabsf(src32[i]);
        if (av > amax) amax = av;
    }
    uint8_t e8 = 1u;
    if (amax > 0.0f) {
        const float    s = amax / 448.0f;
        const uint32_t u = q4_as_u32(s);
        int32_t        e = (int32_t) ((u >> 23) & 0xffu);
        if ((u & 0x7fffffu) != 0u) ++e;
        if (e < 1) e = 1;
        if (e > 254) e = 254;
        e8 = (uint8_t) e;
    }
    const float d     = q4w_ue8m0_to_f32(e8);
    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    dst33[0]          = e8;
    for (int i = 0; i < 32; ++i) {
        dst33[1 + i] = q4ds4_f32_to_e4m3_byte(src32[i] * inv_d);
    }
}

Q4_HD size_t q4ds4_mla_fp4_row_bytes(int32_t D, int32_t rd) {
    const int32_t lat = (rd > 0 && rd < D) ? (D - rd) : D;
    const int32_t rpd = (rd > 0 && rd < D) ? rd : 0;
    return (size_t) (lat >> 4) * 9u + (size_t) rpd * 2u;
}

Q4_DEV float q4ds4_sum8(const q4_item & it, float v) {
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
    v += q4_shfl_xor(it, v, 4);
    v += q4_shfl_xor(it, v, 2);
    v += q4_shfl_xor(it, v, 1);
#else
    (void) it;
#endif
    return v;
}

Q4_DEV uint32_t q4ds4_f32_to_ord(float f) {
    if (f == 0.0f) f = 0.0f;
    const uint32_t u = q4_as_u32(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

Q4_DEV void q4ds4_ld4h_f32(const uint16_t * p, float & v0, float & v1, float & v2, float & v3) {
    uint32_t w0, w1;
    memcpy(&w0, p, 4);
    memcpy(&w1, p + 2, 4);
    v0 = q4_f16_to_f32((uint16_t) (w0 & 0xffffu));
    v1 = q4_f16_to_f32((uint16_t) (w0 >> 16));
    v2 = q4_f16_to_f32((uint16_t) (w1 & 0xffffu));
    v3 = q4_f16_to_f32((uint16_t) (w1 >> 16));
}

Q4_DEV void q4ds4_ld4f(const float * p, float & v0, float & v1, float & v2, float & v3) {
#if defined(Q4_GPU_HIP) && defined(__HIP_DEVICE_COMPILE__)
    if ((((uintptr_t) p) & 15u) == 0u) {
        typedef float v4f_t __attribute__((ext_vector_type(4)));
        const v4f_t v = *reinterpret_cast<const v4f_t __attribute__((address_space(1))) *>(reinterpret_cast<uintptr_t>(p));
        v0 = v[0]; v1 = v[1]; v2 = v[2]; v3 = v[3];
        return;
    }
#elif defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__)
    if ((((uintptr_t) p) & 15u) == 0u) {
        const float4 v = *reinterpret_cast<const float4 *>(p);
        v0 = v.x; v1 = v.y; v2 = v.z; v3 = v.w;
        return;
    }
#endif
    v0 = p[0]; v1 = p[1]; v2 = p[2]; v3 = p[3];
}

// #2008: 256-bit (8x float) aligned global load on sm_120+, 2x 128-bit fallback elsewhere (HIP/SYCL-safe).
Q4_DEV void q4ds4_ld8f(const float * p, float (&v)[8]) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_HIP) && !defined(Q4_GPU_SYCL) && !defined(Q4_GPU_EMU) && \
    defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if ((((uintptr_t) p) & 31u) == 0u) {
        asm volatile("ld.global.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
                     : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]),
                       "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7])
                     : "l"(p));
        return;
    }
#endif
    q4ds4_ld4f(p,     v[0], v[1], v[2], v[3]);
    q4ds4_ld4f(p + 4, v[4], v[5], v[6], v[7]);
}

// #2008: 256-bit (8x u32) aligned global load on sm_120+, 2x 128-bit fallback elsewhere (HIP/SYCL-safe).
Q4_DEV void q4ds4_ld8u32(const void * p, uint32_t (&v)[8]) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_HIP) && !defined(Q4_GPU_SYCL) && !defined(Q4_GPU_EMU) && \
    defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if ((((uintptr_t) p) & 31u) == 0u) {
        asm volatile("ld.global.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
                     : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]),
                       "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7])
                     : "l"(p));
        return;
    }
#endif
    memcpy(v, p, 32);
}

// #2008: sm_120a / sm_121a hardware MXFP4 block-scaled MMA hook (guarded for non-a sm_120 & HIP/SYCL safety).
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_HIP) && !defined(Q4_GPU_SYCL) && !defined(Q4_GPU_EMU) && \
    !defined(__HIP_PLATFORM_AMD__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
Q4_DEV void q4ds4_mma_mxfp4_m16n8k64(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                     uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
#endif

Q4_DEV void q4ds4_pow2_scale(float amax, int target_exp, float & fwd, float & inv) {
    if (!(amax > 0.0f) || (q4_as_u32(amax) & 0x7f800000u) == 0x7f800000u) {
        fwd = 1.0f;
        inv = 1.0f;
        return;
    }
    const int raw_e = (int) ((q4_as_u32(amax) >> 23) & 0xffu) - 127;
    int       sh    = target_exp - raw_e;
    if (sh > 60) sh = 60;
    if (sh < -60) sh = -60;
    fwd = q4_as_f32((uint32_t) (sh + 127) << 23);
    inv = q4_as_f32((uint32_t) (-sh + 127) << 23);
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_HIP) && !defined(Q4_GPU_SYCL) && !defined(Q4_GPU_EMU)
Q4_DEV uint16_t q4ds4_f32_to_bf16_rn(float v) {
    const uint32_t u = q4_as_u32(v);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        return (uint16_t) ((u & 0x007fffffu) ? 0x7fc0u : (u >> 16));
    }
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

Q4_DEV float q4ds4_bf16_to_f32(uint16_t b) {
    return q4_as_f32((uint32_t) b << 16);
}

Q4_DEV void q4ds4_split_bf16x2(float x, float y, uint32_t & hi, uint32_t & lo) {
    const uint16_t h0 = q4ds4_f32_to_bf16_rn(x);
    const uint16_t h1 = q4ds4_f32_to_bf16_rn(y);
    hi                = (uint32_t) h0 | ((uint32_t) h1 << 16);
    lo                = (uint32_t) q4ds4_f32_to_bf16_rn(x - q4ds4_bf16_to_f32(h0)) |
                        ((uint32_t) q4ds4_f32_to_bf16_rn(y - q4ds4_bf16_to_f32(h1)) << 16);
}

Q4_DEV void q4ds4_s80_ldsm_x4(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
#else
    (void) p; r0 = r1 = r2 = r3 = 0u;
#endif
}

Q4_DEV void q4ds4_s80_ldsm_x4_t(uint32_t & r0, uint32_t & r1, uint32_t & r2, uint32_t & r3, const void * p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned a = (unsigned) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
#else
    (void) p; r0 = r1 = r2 = r3 = 0u;
#endif
}

Q4_DEV void q4ds4_s80_mma_bf16(float * d, const uint32_t * a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) d; (void) a; (void) b0; (void) b1;
#endif
}

Q4_DEV void q4ds4_s80_mma_s8(int & d0, int & d1, int & d2, int & d3, uint32_t a0, uint32_t a1, uint32_t a2,
                             uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) d0; (void) d1; (void) d2; (void) d3; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

Q4_DEV void q4ds4_v70_mma884_rr(float d[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 800
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    (void) d; (void) a0; (void) a1; (void) b0; (void) b1;
#endif
}
#endif

// -----------------------------------------------------------------------------
// 1. mHC stream init + initial lagged pre = [1, 0, ..., 0]
// -----------------------------------------------------------------------------

template <int NT>
Q4_DEV void q4k_ds4_hc_init_body(const q4_item & it, const q4a_ds4 a) {
    if (a.T <= 0 || a.HC <= 0 || a.HC > 8 || a.E <= 0) return;
    const size_t total = (size_t) a.T * (size_t) a.HC * (size_t) a.E;
    const size_t idx   = (size_t) it.bx() * (size_t) NT + (size_t) it.tid();
    if (idx < total) {
        const size_t e = idx % (size_t) a.E;
        const size_t t = idx / ((size_t) a.HC * (size_t) a.E);
        a.out[idx]     = a.x[t * (size_t) a.E + e];
    }
    if (a.out2 != nullptr && idx < (size_t) a.T * (size_t) a.HC) {
        const size_t s = idx % (size_t) a.HC;
        a.out2[idx]    = (s == 0u) ? 1.0f : 0.0f;
    }
}

// -----------------------------------------------------------------------------
// 2. Engram per-stream gated residual injection
// -----------------------------------------------------------------------------

Q4_HD size_t q4a_ds4_red_lds(int32_t nt) {
    return q4a_lds_step(0u, (size_t) Q4_RED_FLOATS(nt) * sizeof(float));
}

template <int NT>
Q4_DEV void q4k_ds4_engram_gate_body(const q4_item & it, unsigned char * lds, const q4a_ds4 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ds4_engram_gate_body: NT multiple of 64");
    const int32_t k = it.bx();
    const int32_t t = it.by();
    if (k >= a.HC || t >= a.T || a.E <= 0 || a.HC <= 0 || a.HC > 8) return;
    float * const red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));

    float * const       hk  = a.out + ((size_t) t * (size_t) a.HC + (size_t) k) * (size_t) a.E;
    const float * const kvt = a.x + (size_t) t * (size_t) (a.HC + 1) * (size_t) a.E;
    const float * const key = kvt + (size_t) k * (size_t) a.E;
    const float * const val = kvt + (size_t) a.HC * (size_t) a.E;
    const float * const wk  = a.w + (size_t) k * (size_t) a.E;

    float sh = 0.0f, sk = 0.0f, sd = 0.0f;
    for (int32_t e = it.tid(); e < a.E; e += NT) {
        const float hv = hk[e];
        const float kv = key[e];
        sh = q4_fma(hv, hv, sh);
        sk = q4_fma(kv, kv, sk);
        sd = q4_fma(hv * wk[e], kv, sd);
    }
    const float sh_tot = q4_block_sum16<NT>(it, sh, red);
    q4_sync(it);
    const float sk_tot = q4_block_sum16<NT>(it, sk, red);
    q4_sync(it);
    const float sd_tot = q4_block_sum16<NT>(it, sd, red);
    q4_sync(it);

    const float inv_h = 1.0f / q4_sqrtf(sh_tot / (float) a.E + a.eps);
    const float inv_k = 1.0f / q4_sqrtf(sk_tot / (float) a.E + a.eps);
    const float dot   = sd_tot * (inv_h * inv_k) / q4_sqrtf((float) a.E);
    const float adot  = q4_fabsf(dot);
    const float mag   = q4_sqrtf(adot > 1e-6f ? adot : 1e-6f);
    const float sq    = (dot < 0.0f) ? -mag : mag;
    const float gate  = q4ds4_is_finite(sq) ? q4x_sigmoid(sq) : 0.0f;

    for (int32_t e = it.tid(); e < a.E; e += NT) {
        hk[e] = q4_fma(gate, val[e], hk[e]);
    }
}

// -----------------------------------------------------------------------------
// 3. mHC mix + Sinkhorn split (one CTA per token)
// -----------------------------------------------------------------------------

Q4_HD size_t q4a_ds4_hc_mix_lds(int32_t nt) {
    size_t b = 0;
    b = q4a_lds_step(b, 80u * sizeof(float));  // mx[HC*HC + 2*HC], HC <= 8 -> <= 80
    b = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * sizeof(float));
    return b;
}

template <int NT>
Q4_DEV void q4k_ds4_hc_mix_split_body(const q4_item & it, unsigned char * lds, const q4a_ds4 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ds4_hc_mix_split_body: NT multiple of 64");
    const int32_t t = it.bx();
    if (t >= a.T || a.HC <= 0 || a.HC > 8 || a.E <= 0) return;

    float * const mx  = q4_lds_take<float>(lds, 80u);
    float * const red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));

    const int32_t       hcdim = a.HC * a.E;
    const int32_t       nmix  = a.HC * a.HC + 2 * a.HC;
    const float * const ht    = a.x + (size_t) t * (size_t) hcdim;

    float ss = 0.0f;
    if ((hcdim & 3) == 0) {
        const int32_t h4 = hcdim >> 2;
        for (int32_t i = it.tid(); i < h4; i += NT) {
            float v0, v1, v2, v3;
            q4ds4_ld4f(ht + (size_t) (i << 2), v0, v1, v2, v3);
            ss = q4_fma(v0, v0, q4_fma(v1, v1, q4_fma(v2, v2, q4_fma(v3, v3, ss))));
        }
    } else {
        for (int32_t i = it.tid(); i < hcdim; i += NT) {
            const float v = ht[i];
            ss = q4_fma(v, v, ss);
        }
    }
    const float inv_h = 1.0f / q4_sqrtf(q4_block_sum16<NT>(it, ss, red) / (float) hcdim + a.eps);
    q4_sync(it);

    if (a.mode == 1) {
        // Fast path: a.w holds precomputed [T][nmix] raw dot products (computed across all CUs via gpu_mm_tensor).
        if (it.tid() < nmix) {
            mx[it.tid()] = a.w[(size_t) t * (size_t) nmix + (size_t) it.tid()] * inv_h;
        }
        q4_sync(it);
    } else {
        for (int32_t m = 0; m < nmix; ++m) {
            const float * const fm  = a.w + (size_t) m * (size_t) hcdim;
            float               acc = 0.0f;
            for (int32_t i = it.tid(); i < hcdim; i += NT) {
                acc = q4_fma(ht[i], fm[i], acc);
            }
            const float dot = q4_block_sum16<NT>(it, acc, red);
            q4_sync(it);
            if (it.tid() == 0) {
                mx[m] = dot * inv_h;
            }
        }
        q4_sync(it);
    }

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU) && defined(__HIP_DEVICE_COMPILE__)
    if (a.HC == 4) {
        if (it.tid() < 32) {
            const int32_t tid    = it.tid();
            const float   s0     = a.w2[0];
            const float   s1     = a.w2[1];
            const float   s2     = a.w2[2];
            const float   hc_eps = a.hc_eps;
            float * const pre    = a.out + (size_t) t * 4u;
            float * const post   = a.out2 + (size_t) t * 4u;
            float * const comb   = a.out3 + (size_t) t * 16u;
            if (tid < 4) {
                const float vp = q4_fma(mx[tid], s0, a.w3[tid]);
                const float vo = q4_fma(mx[4 + tid], s1, a.w3[4 + tid]);
                pre[tid]       = (q4ds4_is_finite(vp) ? q4x_sigmoid(vp) : 0.0f) + hc_eps;
                post[tid]      = 2.0f * (q4ds4_is_finite(vo) ? q4x_sigmoid(vo) : 0.0f);
            }
            float cv = 0.0f;
            if (tid < 16) {
                float v = q4_fma(mx[8 + tid], s2, a.w3[8 + tid]);
                cv = q4ds4_is_finite(v) ? v : -1e38f;
            }
            // Row max across 4 cols (xor 1, 2)
            float rm = cv;
            float r1 = q4_shfl_xor(it, rm, 1); rm = (r1 > rm) ? r1 : rm;
            float r2 = q4_shfl_xor(it, rm, 2); rm = (r2 > rm) ? r2 : rm;
            constexpr float kLog2E = 1.44269504088896340736f;
            cv = (tid < 16) ? exp2f((cv - rm) * kLog2E) : 0.0f;
            float rs = cv;
            rs += q4_shfl_xor(it, rs, 1);
            rs += q4_shfl_xor(it, rs, 2);
            cv = ((rs > 0.0f) ? (cv / rs) : 0.0f) + hc_eps;
            // First column norm (xor 4, 8)
            float cs = cv;
            cs += q4_shfl_xor(it, cs, 4);
            cs += q4_shfl_xor(it, cs, 8);
            cv /= (cs + hc_eps);
            const int32_t n_it = (a.iters > 0 && a.iters <= 64) ? a.iters : 20;
            for (int32_t it_s = 1; it_s < n_it; ++it_s) {
                float rsum = cv;
                rsum += q4_shfl_xor(it, rsum, 1);
                rsum += q4_shfl_xor(it, rsum, 2);
                cv /= (rsum + hc_eps);
                float csum = cv;
                csum += q4_shfl_xor(it, csum, 4);
                csum += q4_shfl_xor(it, csum, 8);
                cv /= (csum + hc_eps);
            }
            if (tid < 16) {
                comb[tid] = cv;
            }
        }
        return;
    }
#endif
    if (it.tid() == 0) {
        const int32_t HC     = a.HC;
        const float   s0     = a.w2[0];
        const float   s1     = a.w2[1];
        const float   s2     = a.w2[2];
        const float   hc_eps = a.hc_eps;
        float * const pre    = a.out + (size_t) t * (size_t) HC;
        float * const post   = a.out2 + (size_t) t * (size_t) HC;
        float * const comb   = a.out3 + (size_t) t * (size_t) (HC * HC);

        for (int32_t k = 0; k < HC; ++k) {
            const float vp = q4_fma(mx[k], s0, a.w3[k]);
            const float vo = q4_fma(mx[HC + k], s1, a.w3[HC + k]);
            pre[k]         = (q4ds4_is_finite(vp) ? q4x_sigmoid(vp) : 0.0f) + hc_eps;
            post[k]        = 2.0f * (q4ds4_is_finite(vo) ? q4x_sigmoid(vo) : 0.0f);
        }

        // Reuse mx[0..HC*HC-1] in LDS as Sinkhorn matrix (eliminates local float c[64] / scr=272 spill!).
        // Safe because 2*HC + i > i for all i >= 0, so reading mx[2*HC + i] before writing mx[i] never aliases.
        float * const c = mx;
        for (int32_t j = 0; j < HC; ++j) {
            float m = -1e38f;
            for (int32_t k = 0; k < HC; ++k) {
                float v = q4_fma(mx[2 * HC + j * HC + k], s2, a.w3[2 * HC + j * HC + k]);
                if (!q4ds4_is_finite(v)) v = -1e38f;
                c[j * HC + k] = v;
                if (v > m) m = v;
            }
            float rs = 0.0f;
            for (int32_t k = 0; k < HC; ++k) {
                c[j * HC + k] = q4x_expf(c[j * HC + k] - m);
                rs += c[j * HC + k];
            }
            const float inv_rs = (rs > 0.0f) ? (1.0f / rs) : 0.0f;
            for (int32_t k = 0; k < HC; ++k) {
                c[j * HC + k] = c[j * HC + k] * inv_rs + hc_eps;
            }
        }
        // First column norm, then (iters - 1) row+col Sinkhorn iterations.
        for (int32_t k = 0; k < HC; ++k) {
            float cs = 0.0f;
            for (int32_t j = 0; j < HC; ++j) cs += c[j * HC + k];
            const float inv_cs = 1.0f / (cs + hc_eps);
            for (int32_t j = 0; j < HC; ++j) c[j * HC + k] *= inv_cs;
        }
        const int32_t n_it = (a.iters > 0 && a.iters <= 64) ? a.iters : 20;
        for (int32_t it_s = 1; it_s < n_it; ++it_s) {
            for (int32_t j = 0; j < HC; ++j) {
                float rs = 0.0f;
                for (int32_t k = 0; k < HC; ++k) rs += c[j * HC + k];
                const float inv_rs = 1.0f / (rs + hc_eps);
                for (int32_t k = 0; k < HC; ++k) c[j * HC + k] *= inv_rs;
            }
            for (int32_t k = 0; k < HC; ++k) {
                float cs = 0.0f;
                for (int32_t j = 0; j < HC; ++j) cs += c[j * HC + k];
                const float inv_cs = 1.0f / (cs + hc_eps);
                for (int32_t j = 0; j < HC; ++j) c[j * HC + k] *= inv_cs;
            }
        }
        for (int32_t i = 0; i < HC * HC; ++i) {
            comb[i] = c[i];
        }
    }
}

// -----------------------------------------------------------------------------
// 4. mHC lagged pre-mix + RMSNorm
// -----------------------------------------------------------------------------

template <int NT>
Q4_DEV void q4k_ds4_hc_pre_norm_body(const q4_item & it, unsigned char * lds, const q4a_ds4 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ds4_hc_pre_norm_body: NT multiple of 64");
    const int32_t t = it.bx();
    if (t >= a.T || a.HC <= 0 || a.HC > 8 || a.E <= 0) return;
    float * const       red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const float * const ht  = a.x + (size_t) t * (size_t) a.HC * (size_t) a.E;
    const float * const pt  = a.x2 + (size_t) t * (size_t) a.HC;
    float * const       dst = a.out + (size_t) t * (size_t) a.E;

    float pv[8];
    for (int32_t s = 0; s < a.HC; ++s) pv[s] = pt[s];

    // #2008: 8-float (256-bit on sm_120+) vectorized HC pre-norm fast path
    if ((a.E & 7) == 0 && (a.E >> 3) <= 3 * NT) {
        const int32_t e8  = a.E >> 3;
        const int32_t tid = it.tid();
        float r[3][8];
        float ss = 0.0f;
        Q4_UNROLL
        for (int k = 0; k < 3; ++k) {
            const int32_t idx8 = tid + k * NT;
            Q4_UNROLL
            for (int m = 0; m < 8; ++m) r[k][m] = 0.0f;
            if (idx8 < e8) {
                const int32_t d0 = idx8 << 3;
                for (int32_t s = 0; s < a.HC; ++s) {
                    float xv[8];
                    q4ds4_ld8f(ht + (size_t) s * (size_t) a.E + (size_t) d0, xv);
                    const float c = pv[s];
                    Q4_UNROLL
                    for (int m = 0; m < 8; ++m) r[k][m] = q4_fma(c, xv[m], r[k][m]);
                }
                Q4_UNROLL
                for (int m = 0; m < 8; ++m) ss = q4_fma(r[k][m], r[k][m], ss);
            }
        }
        const float inv = 1.0f / q4_sqrtf(q4_block_sum16<NT>(it, ss, red) / (float) a.E + a.eps);
        Q4_UNROLL
        for (int k = 0; k < 3; ++k) {
            const int32_t idx8 = tid + k * NT;
            if (idx8 < e8) {
                const int32_t d0 = idx8 << 3;
                if (a.w != nullptr) {
                    float wv[8];
                    q4ds4_ld8f(a.w + d0, wv);
                    Q4_UNROLL
                    for (int m = 0; m < 8; ++m) dst[d0 + m] = r[k][m] * inv * wv[m];
                } else {
                    Q4_UNROLL
                    for (int m = 0; m < 8; ++m) dst[d0 + m] = r[k][m] * inv;
                }
            }
        }
        return;
    }

    if ((a.E & 3) == 0 && (a.E >> 2) <= 5 * NT) {
        const int32_t e4  = a.E >> 2;
        const int32_t tid = it.tid();
        float r[5][4];
        float ss = 0.0f;
        Q4_UNROLL
        for (int k = 0; k < 5; ++k) {
            const int32_t idx4 = tid + k * NT;
            r[k][0] = r[k][1] = r[k][2] = r[k][3] = 0.0f;
            if (idx4 < e4) {
                const int32_t d0 = idx4 << 2;
                for (int32_t s = 0; s < a.HC; ++s) {
                    float x0, x1, x2, x3;
                    q4ds4_ld4f(ht + (size_t) s * (size_t) a.E + (size_t) d0, x0, x1, x2, x3);
                    const float c = pv[s];
                    r[k][0] = q4_fma(c, x0, r[k][0]); r[k][1] = q4_fma(c, x1, r[k][1]);
                    r[k][2] = q4_fma(c, x2, r[k][2]); r[k][3] = q4_fma(c, x3, r[k][3]);
                }
                ss = q4_fma(r[k][0], r[k][0], q4_fma(r[k][1], r[k][1],
                     q4_fma(r[k][2], r[k][2], q4_fma(r[k][3], r[k][3], ss))));
            }
        }
        const float inv = 1.0f / q4_sqrtf(q4_block_sum16<NT>(it, ss, red) / (float) a.E + a.eps);
        Q4_UNROLL
        for (int k = 0; k < 5; ++k) {
            const int32_t idx4 = tid + k * NT;
            if (idx4 < e4) {
                const int32_t d0 = idx4 << 2;
                if (a.w != nullptr) {
                    float w0, w1, w2, w3;
                    q4ds4_ld4f(a.w + d0, w0, w1, w2, w3);
                    dst[d0 + 0] = r[k][0] * inv * w0; dst[d0 + 1] = r[k][1] * inv * w1;
                    dst[d0 + 2] = r[k][2] * inv * w2; dst[d0 + 3] = r[k][3] * inv * w3;
                } else {
                    dst[d0 + 0] = r[k][0] * inv; dst[d0 + 1] = r[k][1] * inv;
                    dst[d0 + 2] = r[k][2] * inv; dst[d0 + 3] = r[k][3] * inv;
                }
            }
        }
        return;
    }

    float ss = 0.0f;
    for (int32_t e = it.tid(); e < a.E; e += NT) {
        float acc = 0.0f;
        for (int32_t s = 0; s < a.HC; ++s) {
            acc = q4_fma(pv[s], ht[(size_t) s * (size_t) a.E + (size_t) e], acc);
        }
        dst[e] = acc;
        ss     = q4_fma(acc, acc, ss);
    }
    const float inv = 1.0f / q4_sqrtf(q4_block_sum16<NT>(it, ss, red) / (float) a.E + a.eps);
    q4_sync(it);

    for (int32_t e = it.tid(); e < a.E; e += NT) {
        const float v = dst[e] * inv;
        dst[e]        = (a.w != nullptr) ? (v * a.w[e]) : v;
    }
}

// -----------------------------------------------------------------------------
// 5. mHC post-combine: h_out[k] = post[k] * y + sum_j comb[j, k] * h_in[j]
// -----------------------------------------------------------------------------

template <int NT>
Q4_DEV void q4k_ds4_hc_post_body(const q4_item & it, const q4a_ds4 a) {
    const int32_t t = it.by();
    if (t >= a.T || a.HC <= 0 || a.HC > 8 || a.E <= 0) return;
    const int32_t i = it.bx() * NT + it.tid();
    if (i >= a.HC * a.E) return;
    const int32_t k = i / a.E;
    const int32_t e = i - k * a.E;

    const float * const yt   = a.x + (size_t) t * (size_t) a.E;
    const float * const res  = a.x2 + (size_t) t * (size_t) a.HC * (size_t) a.E;
    const float * const post = a.w + (size_t) t * (size_t) a.HC;
    const float * const comb = a.w2 + (size_t) t * (size_t) (a.HC * a.HC);
    float               acc  = post[k] * yt[e];
    for (int32_t j = 0; j < a.HC; ++j) {
        acc = q4_fma(comb[j * a.HC + k], res[(size_t) j * (size_t) a.E + (size_t) e], acc);
    }
    a.out[(size_t) t * (size_t) a.HC * (size_t) a.E + (size_t) i] = acc;
}

// -----------------------------------------------------------------------------
// 6. Vector finish: RMSNorm -> tail interleaved RoPE (fwd/inv) -> FP8/FP4 -> BF16
// -----------------------------------------------------------------------------

Q4_HD size_t q4ds4_idx_i8_stride(int32_t dim) {
    return (dim > 0) ? (((size_t) dim + 2u + 3u) & ~(size_t) 3u) : 0u;
}

Q4_HD size_t q4a_ds4_finish_lds(int32_t nt, int32_t len) {
    size_t b = 0;
    b = q4a_lds_step(b, (size_t) len * sizeof(float));
    b = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * sizeof(float));
    return b;
}

template <int NT>
Q4_DEV void q4k_ds4_finish_vec_body(const q4_item & it, unsigned char * lds, const q4a_ds4 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ds4_finish_vec_body: NT multiple of 64");
    const int32_t v = it.bx();
    if (v >= a.n_vec || a.D <= 0) return;

    int32_t dst_row = v;
    int32_t pos_override = -1;
    if (a.comp_write != 0 && a.d_pos != nullptr) {
        const int32_t p_cur = a.d_pos[0];
        if (a.ratio <= 0 || p_cur < 0 || ((p_cur + 1) % a.ratio) != 0) return;
        const int32_t g = p_cur / a.ratio;
        if (g < 0 || g >= a.kv_cap) return;
        dst_row      = g;
        pos_override = g * a.ratio;
    }

    float * const       buf = q4_lds_take<float>(lds, (size_t) a.D);
    float * const       red = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const float * const src = a.x + (size_t) v * (size_t) a.D;
    float * const       dst = a.out + (size_t) dst_row * (size_t) a.D;

    float ss = 0.0f;
    for (int32_t e = it.tid(); e < a.D; e += NT) {
        const float val = src[e];
        buf[e]          = val;
        ss              = q4_fma(val, val, ss);
    }
    q4_sync(it);

    if (a.w != nullptr) {
        const float inv = 1.0f / q4_sqrtf(q4_block_sum16<NT>(it, ss, red) / (float) a.D + a.eps);
        q4_sync(it);
        for (int32_t e = it.tid(); e < a.D; e += NT) {
            buf[e] = buf[e] * inv * a.w[e];
        }
        q4_sync(it);
    }

    if (a.rd > 0 && a.w2 != nullptr) {
        const int32_t r0    = a.D - a.rd;
        const int32_t pairs = a.rd >> 1;
        const int32_t vpp   = (a.vpp > 0) ? a.vpp : 1;
        const int32_t pos0  = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
        const int32_t pos   = (pos_override >= 0) ? pos_override : (pos0 + (v / vpp) * a.pos_step);
        for (int32_t i = it.tid(); i < pairs; i += NT) {
            const float ang = (float) pos * a.w2[i];
            const float c   = q4ds4_cosf(ang);
            const float sn  = (a.inverse != 0) ? -q4ds4_sinf(ang) : q4ds4_sinf(ang);
            const float va  = buf[r0 + 2 * i];
            const float vb  = buf[r0 + 2 * i + 1];
            buf[r0 + 2 * i]     = q4_fma(-vb, sn, va * c);
            buf[r0 + 2 * i + 1] = q4_fma(va, sn, vb * c);
        }
        q4_sync(it);
    }

    if (a.mode != 0) {
        // mode 1: FP8 E4M3 group 32 pow2_ceil
        // mode 2: NVFP4 E2M1 group 16 E4M3 scale
        // mode 3: MXFP4-style E2M1 group 32 pow2_ceil UE8M0
        const int32_t g      = (a.mode == 2) ? 16 : 32;
        const int32_t ng_blk = a.D / g;
        for (int32_t bi = it.tid(); bi < ng_blk; bi += NT) {
            float * const blk = buf + (size_t) bi * (size_t) g;
            float         am  = 0.0f;
            for (int32_t j = 0; j < g; ++j) {
                const float fv = q4_fabsf(blk[j]);
                if (fv > am) am = fv;
            }
            if (a.mode == 1) {
                const float amc = (am > 1e-4f) ? am : 1e-4f;
                const float sc  = q4ds4_pow2_ceil(amc * (1.0f / 448.0f));
                for (int32_t j = 0; j < g; ++j) {
                    float qv = blk[j] / sc;
                    if (qv > 448.0f) qv = 448.0f;
                    if (qv < -448.0f) qv = -448.0f;
                    blk[j] = q4ds4_e4m3_round(qv) * sc;
                }
            } else if (a.mode == 2) {
                const float floor_a = 6.0f * 0.001953125f;
                const float amc     = (am > floor_a) ? am : floor_a;
                const float sc      = q4ds4_e4m3_round(amc / 6.0f);
                for (int32_t j = 0; j < g; ++j) {
                    float qv = (sc > 0.0f) ? (blk[j] / sc) : 0.0f;
                    if (qv > 6.0f) qv = 6.0f;
                    if (qv < -6.0f) qv = -6.0f;
                    blk[j] = q4ds4_e2m1_round(qv) * sc;
                }
            } else {
                const float floor_a = 6.0f * 1.1754943508222875e-38f;
                const float amc     = (am > floor_a) ? am : floor_a;
                const float sc      = q4ds4_pow2_ceil(amc * (1.0f / 6.0f));
                for (int32_t j = 0; j < g; ++j) {
                    float qv = blk[j] / sc;
                    if (qv > 6.0f) qv = 6.0f;
                    if (qv < -6.0f) qv = -6.0f;
                    blk[j] = q4ds4_e2m1_round(qv) * sc;
                }
            }
        }
        q4_sync(it);
    }

    if (a.kv_fmt == 3) {
        float local_amax = 0.0f;
        for (int32_t e = it.tid(); e < a.D; e += NT) {
            const float raw = (a.to_bf16 != 0) ? q4ds4_bf16_round(buf[e]) : buf[e];
            const float val = q4ds4_is_finite(raw) ? raw : 0.0f;
            buf[e]          = val;
            const float av  = q4_fabsf(val);
            if (av > local_amax) local_amax = av;
        }
        const float amax = q4_block_max<NT>(it, local_amax, red);
        q4_sync(it);
        const uint16_t sf16   = q4_f32_to_f16(amax * (1.0f / 127.0f));
        const float    s      = q4_f16_to_f32(sf16);
        const float    inv_s  = (s > 0.0f && q4ds4_is_finite(s)) ? (1.0f / s) : 0.0f;
        const size_t   stride = q4ds4_idx_i8_stride(a.D);
        uint8_t * const dst_u8 = reinterpret_cast<uint8_t *>(a.out) + (size_t) dst_row * stride;
        for (int32_t e = it.tid(); e < a.D; e += NT) {
            float qf = (inv_s > 0.0f) ? q4x_roundf(buf[e] * inv_s) : 0.0f;
            if (qf > 127.0f) qf = 127.0f;
            if (qf < -127.0f) qf = -127.0f;
            dst_u8[e] = (uint8_t) (int8_t) (int32_t) qf;
        }
        if (it.tid() == 0) {
            dst_u8[a.D]     = (uint8_t) (sf16 & 0xffu);
            dst_u8[a.D + 1] = (uint8_t) ((sf16 >> 8) & 0xffu);
            for (size_t p_pad = (size_t) a.D + 2u; p_pad < stride; ++p_pad) {
                dst_u8[p_pad] = 0u;
            }
        }
    } else if (a.kv_fmt == 4) {
        // MAYA_KV_MLA_FP4: NVFP4 compressed latent [0 .. D - rd) + FP16 k_pe [D - rd .. D).
        const int32_t lat    = (a.rd > 0 && a.rd < a.D) ? (a.D - a.rd) : a.D;
        const int32_t rpd    = (a.rd > 0 && a.rd < a.D) ? a.rd : 0;
        const size_t  rbytes = q4ds4_mla_fp4_row_bytes(a.D, a.rd);
        uint8_t * const dst_u8 = reinterpret_cast<uint8_t *>(a.out) + (size_t) dst_row * rbytes;
        if (a.to_bf16 != 0) {
            for (int32_t e = it.tid(); e < a.D; e += NT) {
                buf[e] = q4ds4_bf16_round(buf[e]);
            }
            q4_sync(it);
        }
        const int32_t nb = lat >> 4;
        for (int32_t bi = it.tid(); bi < nb; bi += NT) {
            q4ds4_encode_nvfp4_block(buf + (size_t) bi * 16u, dst_u8 + (size_t) bi * 9u);
        }
        uint8_t * const kpe_u8 = dst_u8 + (size_t) nb * 9u;
        for (int32_t i = it.tid(); i < rpd; i += NT) {
            const uint16_t h    = q4_f32_to_f16(buf[lat + i]);
            kpe_u8[2 * i]       = (uint8_t) (h & 0xffu);
            kpe_u8[2 * i + 1]   = (uint8_t) ((h >> 8) & 0xffu);
        }
    } else if (a.kv_fmt == 2) {
        // MAYA_KV_FP8 (MXFP8: 33B per 32 vals).
        const int32_t nb     = a.D >> 5;
        const size_t  rbytes = (size_t) nb * 33u;
        uint8_t * const dst_u8 = reinterpret_cast<uint8_t *>(a.out) + (size_t) dst_row * rbytes;
        if (a.to_bf16 != 0) {
            for (int32_t e = it.tid(); e < a.D; e += NT) {
                buf[e] = q4ds4_bf16_round(buf[e]);
            }
            q4_sync(it);
        }
        for (int32_t bi = it.tid(); bi < nb; bi += NT) {
            q4ds4_encode_mxfp8_block(buf + (size_t) bi * 32u, dst_u8 + (size_t) bi * 33u);
        }
    } else if (a.kv_fmt == 1) {
        uint16_t * const dst16 = reinterpret_cast<uint16_t *>(a.out) + (size_t) dst_row * (size_t) a.D;
        for (int32_t e = it.tid(); e < a.D; e += NT) {
            const float val = (a.to_bf16 != 0) ? q4ds4_bf16_round(buf[e]) : buf[e];
            dst16[e]        = q4_f32_to_f16(val);
        }
    } else {
        for (int32_t e = it.tid(); e < a.D; e += NT) {
            dst[e] = (a.to_bf16 != 0) ? q4ds4_bf16_round(buf[e]) : buf[e];
        }
    }
}

// -----------------------------------------------------------------------------
// 7. Sliding-window ring sync (mode 0: ring -> ext[0..win-1], mode 1: ext[win..win+T-1] -> ring)
// -----------------------------------------------------------------------------

template <int NT>
Q4_DEV void q4k_ds4_win_ring_sync_body(const q4_item & it, const q4a_ds4 a) {
    if (a.win <= 0 || a.D <= 0) return;
    const int32_t pos0 = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t e    = it.bx() * NT + it.tid();
    if (e >= a.D) return;
    if (a.mode == 0) {
        for (int32_t k = it.by(); k < a.win; k += it.nby()) {
            const int32_t p = pos0 - a.win + k;
            a.out[(size_t) k * (size_t) a.D + (size_t) e] =
                (p >= 0) ? a.state[(size_t) (p % a.win) * (size_t) a.D + (size_t) e] : 0.0f;
        }
    } else {
        const int32_t t0   = (a.T > a.win) ? (a.T - a.win) : 0;
        const int32_t rows = (a.T < a.win) ? a.T : a.win;
        for (int32_t r = it.by(); r < rows; r += it.nby()) {
            const int32_t t    = t0 + r;
            const int32_t slot = (pos0 + t) % a.win;
            a.state[(size_t) slot * (size_t) a.D + (size_t) e] =
                a.x[(size_t) (a.win + t) * (size_t) a.D + (size_t) e];
        }
    }
}

// -----------------------------------------------------------------------------
// 8. KV Compressor (ratio >= 1: softmax pool over ratio slots + RMSNorm)
// -----------------------------------------------------------------------------

template <int NT>
Q4_DEV void q4k_ds4_compress_body(const q4_item & it, unsigned char * lds, const q4a_ds4 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ds4_compress_body: NT multiple of 64");
    if (it.bx() != 0 || a.ratio <= 0 || a.ratio > 8 || a.D <= 0 || a.T <= 0) return;
    float * const red  = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    const int32_t pos0 = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;

    int32_t g = 0;
    for (int32_t t = 0; t < a.T; ++t) {
        if (a.ratio == 1) {
            const float * const src = a.x + (size_t) t * (size_t) a.D;
            float * const       dst = a.out + (size_t) g * (size_t) a.D;
            float               ss  = 0.0f;
            for (int32_t e = it.tid(); e < a.D; e += NT) {
                const float v = src[e];
                ss            = q4_fma(v, v, ss);
            }
            const float inv = 1.0f / q4_sqrtf(q4_block_sum16<NT>(it, ss, red) / (float) a.D + a.eps);
            q4_sync(it);
            for (int32_t e = it.tid(); e < a.D; e += NT) {
                dst[e] = src[e] * inv * a.w[e];
            }
            ++g;
            q4_sync(it);
            continue;
        }
        const int32_t slot = (pos0 + t) % a.ratio;
        const bool    pool = ((pos0 + t + 1) % a.ratio) == 0;
        for (int32_t e = it.tid(); e < a.D; e += NT) {
            a.state[(size_t) slot * (size_t) a.D + (size_t) e]  = a.x[(size_t) t * (size_t) a.D + (size_t) e];
            a.state2[(size_t) slot * (size_t) a.D + (size_t) e] = a.x2[(size_t) t * (size_t) a.D + (size_t) e];
        }
        q4_sync(it);
        if (!pool) continue;

        float * const dst = a.out + (size_t) g * (size_t) a.D;
        float         ss  = 0.0f;
        for (int32_t e = it.tid(); e < a.D; e += NT) {
            float m = -1e38f;
            for (int32_t s = 0; s < a.ratio; ++s) {
                const float sv = a.state2[(size_t) s * (size_t) a.D + (size_t) e];
                if (q4ds4_is_finite(sv) && sv > m) m = sv;
            }
            float den = 0.0f;
            for (int32_t s = 0; s < a.ratio; ++s) {
                const float sv = a.state2[(size_t) s * (size_t) a.D + (size_t) e];
                den += q4ds4_is_finite(sv) ? q4x_expf(sv - m) : 0.0f;
            }
            float acc = 0.0f;
            if (den > 0.0f) {
                for (int32_t s = 0; s < a.ratio; ++s) {
                    const float sv = a.state2[(size_t) s * (size_t) a.D + (size_t) e];
                    const float w  = q4ds4_is_finite(sv) ? (q4x_expf(sv - m) / den) : 0.0f;
                    acc = q4_fma(a.state[(size_t) s * (size_t) a.D + (size_t) e], w, acc);
                }
            }
            dst[e] = acc;
            ss     = q4_fma(acc, acc, ss);
        }
        const float inv = 1.0f / q4_sqrtf(q4_block_sum16<NT>(it, ss, red) / (float) a.D + a.eps);
        q4_sync(it);
        for (int32_t e = it.tid(); e < a.D; e += NT) {
            dst[e] = dst[e] * inv * a.w[e];
        }
        ++g;
        q4_sync(it);
    }
}

// -----------------------------------------------------------------------------
// 9. Indexer scoring: score[t, i] = sum_{h=0..IH-1} max(0, dot(iq[t, h], ik[p])) * iw[t, h]
// -----------------------------------------------------------------------------

template <int NT>
Q4_DEV void q4k_ds4_index_score_body(const q4_item & it, const q4a_ds4 a) {
    const int32_t t = it.by();
    const int32_t i = it.bx() * NT + it.tid();
    if (t >= a.T || i >= a.n_keys || a.IH <= 0 || a.ID <= 0 || a.ratio <= 0) return;

    float * const out_t = a.scores + (size_t) t * (size_t) a.score_stride;
    const int32_t pos0  = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t lim_n = (pos0 + t + 1) / a.ratio;
    int32_t       p     = i;
    if ((a.mode & 1) != 0 && a.sel_in != nullptr) {
        const int32_t n_blk_avail = (lim_n + a.cand_blk - 1) / a.cand_blk;
        const int32_t lk          = (a.cand_topk < n_blk_avail) ? a.cand_topk : n_blk_avail;
        if (i >= lk * a.cand_blk) {
            out_t[i] = q4_neg_inf();
            return;
        }
        const int32_t blk_id = a.sel_in[(size_t) t * (size_t) a.cand_stride + (size_t) (i / a.cand_blk)];
        if (blk_id < 0) {
            out_t[i] = q4_neg_inf();
            return;
        }
        p = blk_id * a.cand_blk + (i % a.cand_blk);
    }
    if (p < 0 || p >= lim_n || p >= a.kv_cap) {
        out_t[i] = q4_neg_inf();
        return;
    }

    const float * const iq_t = a.x + (size_t) t * (size_t) a.IH * (size_t) a.ID;
    const float * const iw_t = a.x2 + (size_t) t * (size_t) a.IH;

    if (a.kv_fmt == 3) {
        const size_t stride = q4ds4_idx_i8_stride(a.ID);
        const uint8_t * const row = reinterpret_cast<const uint8_t *>(a.x3) + (size_t) p * stride;
        const uint16_t sf16 = (uint16_t) row[a.ID] | ((uint16_t) row[a.ID + 1] << 8);
        const float ks      = q4_f16_to_f32(sf16);
        float total         = 0.0f;
        int32_t h           = 0;
        for (; h + 3 < a.IH; h += 4) {
            const float * const q0 = iq_t + (size_t) (h + 0) * (size_t) a.ID;
            const float * const q1 = iq_t + (size_t) (h + 1) * (size_t) a.ID;
            const float * const q2 = iq_t + (size_t) (h + 2) * (size_t) a.ID;
            const float * const q3 = iq_t + (size_t) (h + 3) * (size_t) a.ID;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int32_t d = 0; d < a.ID; ++d) {
                const float kv = (float) (int8_t) row[d];
                d0 = q4_fma(q0[d], kv, d0);
                d1 = q4_fma(q1[d], kv, d1);
                d2 = q4_fma(q2[d], kv, d2);
                d3 = q4_fma(q3[d], kv, d3);
            }
            d0 *= ks;
            d1 *= ks;
            d2 *= ks;
            d3 *= ks;
            if (d0 > 0.0f) total = q4_fma(d0, iw_t[h + 0], total);
            if (d1 > 0.0f) total = q4_fma(d1, iw_t[h + 1], total);
            if (d2 > 0.0f) total = q4_fma(d2, iw_t[h + 2], total);
            if (d3 > 0.0f) total = q4_fma(d3, iw_t[h + 3], total);
        }
        for (; h < a.IH; ++h) {
            const float * const qh  = iq_t + (size_t) h * (size_t) a.ID;
            float               acc = 0.0f;
            for (int32_t d = 0; d < a.ID; ++d) {
                acc = q4_fma(qh[d], (float) (int8_t) row[d], acc);
            }
            const float dot = acc * ks;
            if (dot > 0.0f) total = q4_fma(dot, iw_t[h], total);
        }
        out_t[i] = q4ds4_is_finite(total) ? total : q4_neg_inf();
        return;
    }

    const float * const ik_p = a.x3 + (size_t) p * (size_t) a.ID;

    float total = 0.0f;
    if ((a.ID & 7) == 0) {
        const int32_t id8 = a.ID >> 3;
        int32_t h = 0;
        for (; h + 3 < a.IH; h += 4) {
            const float * const q0 = iq_t + (size_t) (h + 0) * (size_t) a.ID;
            const float * const q1 = iq_t + (size_t) (h + 1) * (size_t) a.ID;
            const float * const q2 = iq_t + (size_t) (h + 2) * (size_t) a.ID;
            const float * const q3 = iq_t + (size_t) (h + 3) * (size_t) a.ID;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int32_t k8 = 0; k8 < id8; ++k8) {
                const int32_t d = k8 << 3;
                float pv8[8], av8[8];
                q4ds4_ld8f(ik_p + d, pv8);
                q4ds4_ld8f(q0 + d, av8);
                Q4_UNROLL
                for (int m = 0; m < 8; ++m) d0 = q4_fma(av8[m], pv8[m], d0);
                q4ds4_ld8f(q1 + d, av8);
                Q4_UNROLL
                for (int m = 0; m < 8; ++m) d1 = q4_fma(av8[m], pv8[m], d1);
                q4ds4_ld8f(q2 + d, av8);
                Q4_UNROLL
                for (int m = 0; m < 8; ++m) d2 = q4_fma(av8[m], pv8[m], d2);
                q4ds4_ld8f(q3 + d, av8);
                Q4_UNROLL
                for (int m = 0; m < 8; ++m) d3 = q4_fma(av8[m], pv8[m], d3);
            }
            if (d0 > 0.0f) total = q4_fma(d0, iw_t[h + 0], total);
            if (d1 > 0.0f) total = q4_fma(d1, iw_t[h + 1], total);
            if (d2 > 0.0f) total = q4_fma(d2, iw_t[h + 2], total);
            if (d3 > 0.0f) total = q4_fma(d3, iw_t[h + 3], total);
        }
        for (; h < a.IH; ++h) {
            const float * const qh  = iq_t + (size_t) h * (size_t) a.ID;
            float               dot = 0.0f;
            for (int32_t k8 = 0; k8 < id8; ++k8) {
                const int32_t d = k8 << 3;
                float pv8[8], av8[8];
                q4ds4_ld8f(ik_p + d, pv8);
                q4ds4_ld8f(qh + d, av8);
                Q4_UNROLL
                for (int m = 0; m < 8; ++m) dot = q4_fma(av8[m], pv8[m], dot);
            }
            if (dot > 0.0f) total = q4_fma(dot, iw_t[h], total);
        }
    } else if ((a.ID & 3) == 0) {
        const int32_t id4 = a.ID >> 2;
        int32_t h = 0;
        for (; h + 3 < a.IH; h += 4) {
            const float * const q0 = iq_t + (size_t) (h + 0) * (size_t) a.ID;
            const float * const q1 = iq_t + (size_t) (h + 1) * (size_t) a.ID;
            const float * const q2 = iq_t + (size_t) (h + 2) * (size_t) a.ID;
            const float * const q3 = iq_t + (size_t) (h + 3) * (size_t) a.ID;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int32_t k4 = 0; k4 < id4; ++k4) {
                const int32_t d = k4 << 2;
                float p0, p1, p2, p3, a0, a1, a2, a3;
                q4ds4_ld4f(ik_p + d, p0, p1, p2, p3);
                q4ds4_ld4f(q0 + d, a0, a1, a2, a3);
                d0 = q4_fma(a0, p0, q4_fma(a1, p1, q4_fma(a2, p2, q4_fma(a3, p3, d0))));
                q4ds4_ld4f(q1 + d, a0, a1, a2, a3);
                d1 = q4_fma(a0, p0, q4_fma(a1, p1, q4_fma(a2, p2, q4_fma(a3, p3, d1))));
                q4ds4_ld4f(q2 + d, a0, a1, a2, a3);
                d2 = q4_fma(a0, p0, q4_fma(a1, p1, q4_fma(a2, p2, q4_fma(a3, p3, d2))));
                q4ds4_ld4f(q3 + d, a0, a1, a2, a3);
                d3 = q4_fma(a0, p0, q4_fma(a1, p1, q4_fma(a2, p2, q4_fma(a3, p3, d3))));
            }
            if (d0 > 0.0f) total = q4_fma(d0, iw_t[h + 0], total);
            if (d1 > 0.0f) total = q4_fma(d1, iw_t[h + 1], total);
            if (d2 > 0.0f) total = q4_fma(d2, iw_t[h + 2], total);
            if (d3 > 0.0f) total = q4_fma(d3, iw_t[h + 3], total);
        }
        for (; h < a.IH; ++h) {
            const float * const qh  = iq_t + (size_t) h * (size_t) a.ID;
            float               dot = 0.0f;
            for (int32_t k4 = 0; k4 < id4; ++k4) {
                const int32_t d = k4 << 2;
                float p0, p1, p2, p3, a0, a1, a2, a3;
                q4ds4_ld4f(ik_p + d, p0, p1, p2, p3);
                q4ds4_ld4f(qh + d, a0, a1, a2, a3);
                dot = q4_fma(a0, p0, q4_fma(a1, p1, q4_fma(a2, p2, q4_fma(a3, p3, dot))));
            }
            if (dot > 0.0f) total = q4_fma(dot, iw_t[h], total);
        }
    } else {
        for (int32_t h = 0; h < a.IH; ++h) {
            const float * const qh  = iq_t + (size_t) h * (size_t) a.ID;
            float               dot = 0.0f;
            for (int32_t d = 0; d < a.ID; ++d) {
                dot = q4_fma(qh[d], ik_p[d], dot);
            }
            if (dot > 0.0f) {
                total = q4_fma(dot, iw_t[h], total);
            }
        }
    }
    out_t[i] = q4ds4_is_finite(total) ? total : q4_neg_inf();
}

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
// Fast SMEM-cached exact-FP32 indexer scoring (kv_fmt == 0 FP32 or kv_fmt == 3 int8+FP16).
// Stages iq_t[IH][ID] (<= 16 KiB) and iw_t[IH] once per CTA in static SMEM; uses 32-bit coalesced int8 loads.
template <int NT>
Q4_DEV void q4k_ds4_index_score_fast_body(const q4_item & it, const q4a_ds4 a) {
    static_assert(NT == 256, "q4k_ds4_index_score_fast_body: NT is 256");
    const int32_t t = it.by();
    if (t >= a.T || a.IH <= 0 || a.IH > 64 || a.ID <= 0 || (a.ID & 3) != 0 || a.IH * a.ID > 4096 || a.ratio <= 0) {
        return;
    }

    __shared__ float sm_q[4096];
    __shared__ float sm_w[64];
    __shared__ float sm_qs[64];

    const float * const iq_t  = a.x + (size_t) t * (size_t) a.IH * (size_t) a.ID;
    const float * const iw_t  = a.x2 + (size_t) t * (size_t) a.IH;
    const int32_t       ih_id = a.IH * a.ID;
    const bool          use_dp4a = (a.kv_fmt == 3) && ((a.mode & 2) != 0);
    if (use_dp4a) {
        // Quantize iq_t[h, 0..ID-1] to symmetric int8 packed in sm_q as int32_t[IH * (ID/4)] + sm_qs[h].
        int32_t * const sm_qi = reinterpret_cast<int32_t *>(sm_q);
        const int32_t   id4   = a.ID >> 2;
        for (int32_t h = it.tid(); h < a.IH; h += NT) {
            const float * const qh = iq_t + (size_t) h * (size_t) a.ID;
            float amax = 0.0f;
            for (int32_t d = 0; d < a.ID; ++d) {
                const float av = q4_fabsf(qh[d]);
                if (av > amax) amax = av;
            }
            const float qs  = amax * (1.0f / 127.0f);
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            sm_qs[h]        = qs;
            sm_w[h]         = iw_t[h];
            int32_t * const dst_q = sm_qi + (size_t) h * (size_t) id4;
            for (int32_t k4 = 0; k4 < id4; ++k4) {
                const int32_t d = k4 << 2;
                uint32_t      w = 0u;
                Q4_UNROLL
                for (int m = 0; m < 4; ++m) {
                    int q = (int) q4_rintf(qh[d + m] * inv);
                    if (q > 127) q = 127;
                    else if (q < -127) q = -127;
                    w |= ((uint32_t) (q & 0xff)) << (8 * m);
                }
                dst_q[k4] = (int32_t) w;
            }
        }
    } else {
        for (int32_t k = it.tid(); k < ih_id; k += NT) {
            sm_q[k] = iq_t[k];
        }
        if (it.tid() < a.IH) {
            sm_w[it.tid()] = iw_t[it.tid()];
        }
    }
    q4_sync(it);

    const int32_t i = it.bx() * NT + it.tid();
    if (i >= a.n_keys) return;

    float * const out_t = a.scores + (size_t) t * (size_t) a.score_stride;
    const int32_t pos0  = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t lim_n = (pos0 + t + 1) / a.ratio;
    int32_t       p     = i;
    if ((a.mode & 1) != 0 && a.sel_in != nullptr) {
        const int32_t n_blk_avail = (lim_n + a.cand_blk - 1) / a.cand_blk;
        const int32_t lk          = (a.cand_topk < n_blk_avail) ? a.cand_topk : n_blk_avail;
        if (i >= lk * a.cand_blk) {
            out_t[i] = q4_neg_inf();
            return;
        }
        const int32_t blk_id = a.sel_in[(size_t) t * (size_t) a.cand_stride + (size_t) (i / a.cand_blk)];
        if (blk_id < 0) {
            out_t[i] = q4_neg_inf();
            return;
        }
        p = blk_id * a.cand_blk + (i % a.cand_blk);
    }
    if (p < 0 || p >= lim_n || p >= a.kv_cap) {
        out_t[i] = q4_neg_inf();
        return;
    }

    const int32_t id4   = a.ID >> 2;
    float         total = 0.0f;

    if (a.kv_fmt == 3) {
        const size_t           stride  = q4ds4_idx_i8_stride(a.ID);
        const uint8_t * const  row     = reinterpret_cast<const uint8_t *>(a.x3) + (size_t) p * stride;
        const uint32_t * const row_u32 = reinterpret_cast<const uint32_t *>(row);
        const uint16_t         sf16    = (uint16_t) row[a.ID] | ((uint16_t) row[a.ID + 1] << 8);
        const float            ks      = q4_f16_to_f32(sf16);
        if (use_dp4a) {
            const int32_t * const sm_qi = reinterpret_cast<const int32_t *>(sm_q);
            int32_t               h     = 0;
            for (; h + 3 < a.IH; h += 4) {
                const int32_t * const q0 = sm_qi + (size_t) (h + 0) * (size_t) id4;
                const int32_t * const q1 = sm_qi + (size_t) (h + 1) * (size_t) id4;
                const int32_t * const q2 = sm_qi + (size_t) (h + 2) * (size_t) id4;
                const int32_t * const q3 = sm_qi + (size_t) (h + 3) * (size_t) id4;
                int32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                for (int32_t k4 = 0; k4 < id4; ++k4) {
                    const int32_t kw = (int32_t) row_u32[k4];
                    a0 = q4_dp4a(q0[k4], kw, a0);
                    a1 = q4_dp4a(q1[k4], kw, a1);
                    a2 = q4_dp4a(q2[k4], kw, a2);
                    a3 = q4_dp4a(q3[k4], kw, a3);
                }
                const float d0 = (float) a0 * (sm_qs[h + 0] * ks);
                const float d1 = (float) a1 * (sm_qs[h + 1] * ks);
                const float d2 = (float) a2 * (sm_qs[h + 2] * ks);
                const float d3 = (float) a3 * (sm_qs[h + 3] * ks);
                if (d0 > 0.0f) total = q4_fma(d0, sm_w[h + 0], total);
                if (d1 > 0.0f) total = q4_fma(d1, sm_w[h + 1], total);
                if (d2 > 0.0f) total = q4_fma(d2, sm_w[h + 2], total);
                if (d3 > 0.0f) total = q4_fma(d3, sm_w[h + 3], total);
            }
            for (; h < a.IH; ++h) {
                const int32_t * const qh  = sm_qi + (size_t) h * (size_t) id4;
                int32_t               acc = 0;
                for (int32_t k4 = 0; k4 < id4; ++k4) {
                    acc = q4_dp4a(qh[k4], (int32_t) row_u32[k4], acc);
                }
                const float dot = (float) acc * (sm_qs[h] * ks);
                if (dot > 0.0f) total = q4_fma(dot, sm_w[h], total);
            }
        } else {
            int32_t h = 0;
            for (; h + 3 < a.IH; h += 4) {
                const float * const q0 = sm_q + (size_t) (h + 0) * (size_t) a.ID;
                const float * const q1 = sm_q + (size_t) (h + 1) * (size_t) a.ID;
                const float * const q2 = sm_q + (size_t) (h + 2) * (size_t) a.ID;
                const float * const q3 = sm_q + (size_t) (h + 3) * (size_t) a.ID;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                for (int32_t k4 = 0; k4 < id4; ++k4) {
                    const int32_t  d = k4 << 2;
                    const uint32_t w = row_u32[k4];
                    const float kv0 = (float) (int8_t) (w & 0xffu);
                    const float kv1 = (float) (int8_t) ((w >> 8) & 0xffu);
                    const float kv2 = (float) (int8_t) ((w >> 16) & 0xffu);
                    const float kv3 = (float) (int8_t) (w >> 24);
                    d0 = q4_fma(q0[d + 0], kv0, q4_fma(q0[d + 1], kv1, q4_fma(q0[d + 2], kv2, q4_fma(q0[d + 3], kv3, d0))));
                    d1 = q4_fma(q1[d + 0], kv0, q4_fma(q1[d + 1], kv1, q4_fma(q1[d + 2], kv2, q4_fma(q1[d + 3], kv3, d1))));
                    d2 = q4_fma(q2[d + 0], kv0, q4_fma(q2[d + 1], kv1, q4_fma(q2[d + 2], kv2, q4_fma(q2[d + 3], kv3, d2))));
                    d3 = q4_fma(q3[d + 0], kv0, q4_fma(q3[d + 1], kv1, q4_fma(q3[d + 2], kv2, q4_fma(q3[d + 3], kv3, d3))));
                }
                d0 *= ks; d1 *= ks; d2 *= ks; d3 *= ks;
                if (d0 > 0.0f) total = q4_fma(d0, sm_w[h + 0], total);
                if (d1 > 0.0f) total = q4_fma(d1, sm_w[h + 1], total);
                if (d2 > 0.0f) total = q4_fma(d2, sm_w[h + 2], total);
                if (d3 > 0.0f) total = q4_fma(d3, sm_w[h + 3], total);
            }
            for (; h < a.IH; ++h) {
                const float * const qh  = sm_q + (size_t) h * (size_t) a.ID;
                float               acc = 0.0f;
                for (int32_t k4 = 0; k4 < id4; ++k4) {
                    const int32_t  d = k4 << 2;
                    const uint32_t w = row_u32[k4];
                    acc = q4_fma(qh[d + 0], (float) (int8_t) (w & 0xffu),
                          q4_fma(qh[d + 1], (float) (int8_t) ((w >> 8) & 0xffu),
                          q4_fma(qh[d + 2], (float) (int8_t) ((w >> 16) & 0xffu),
                          q4_fma(qh[d + 3], (float) (int8_t) (w >> 24), acc))));
                }
                const float dot = acc * ks;
                if (dot > 0.0f) total = q4_fma(dot, sm_w[h], total);
            }
        }
    } else {
        const float * const ik_p = a.x3 + (size_t) p * (size_t) a.ID;
        int32_t             h    = 0;
        for (; h + 3 < a.IH; h += 4) {
            const float * const q0 = sm_q + (size_t) (h + 0) * (size_t) a.ID;
            const float * const q1 = sm_q + (size_t) (h + 1) * (size_t) a.ID;
            const float * const q2 = sm_q + (size_t) (h + 2) * (size_t) a.ID;
            const float * const q3 = sm_q + (size_t) (h + 3) * (size_t) a.ID;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            for (int32_t k4 = 0; k4 < id4; ++k4) {
                const int32_t d = k4 << 2;
                float         p0, p1, p2, p3;
                q4ds4_ld4f(ik_p + d, p0, p1, p2, p3);
                d0 = q4_fma(q0[d + 0], p0, q4_fma(q0[d + 1], p1, q4_fma(q0[d + 2], p2, q4_fma(q0[d + 3], p3, d0))));
                d1 = q4_fma(q1[d + 0], p0, q4_fma(q1[d + 1], p1, q4_fma(q1[d + 2], p2, q4_fma(q1[d + 3], p3, d1))));
                d2 = q4_fma(q2[d + 0], p0, q4_fma(q2[d + 1], p1, q4_fma(q2[d + 2], p2, q4_fma(q2[d + 3], p3, d2))));
                d3 = q4_fma(q3[d + 0], p0, q4_fma(q3[d + 1], p1, q4_fma(q3[d + 2], p2, q4_fma(q3[d + 3], p3, d3))));
            }
            if (d0 > 0.0f) total = q4_fma(d0, sm_w[h + 0], total);
            if (d1 > 0.0f) total = q4_fma(d1, sm_w[h + 1], total);
            if (d2 > 0.0f) total = q4_fma(d2, sm_w[h + 2], total);
            if (d3 > 0.0f) total = q4_fma(d3, sm_w[h + 3], total);
        }
        for (; h < a.IH; ++h) {
            const float * const qh  = sm_q + (size_t) h * (size_t) a.ID;
            float               dot = 0.0f;
            for (int32_t k4 = 0; k4 < id4; ++k4) {
                const int32_t d = k4 << 2;
                float         p0, p1, p2, p3;
                q4ds4_ld4f(ik_p + d, p0, p1, p2, p3);
                dot = q4_fma(qh[d + 0], p0, q4_fma(qh[d + 1], p1, q4_fma(qh[d + 2], p2, q4_fma(qh[d + 3], p3, dot))));
            }
            if (dot > 0.0f) total = q4_fma(dot, sm_w[h], total);
        }
    }
    out_t[i] = q4ds4_is_finite(total) ? total : q4_neg_inf();
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
// sm_80+ mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 DS4 indexer scorer (T >= 16, kv_fmt == 3, IH == 32, ID == 128).
// Grid: (ceil(n_keys / 128), ceil(T / 4)), Block: 256 (8 warps; each warp scores 16 keys x 4 tokens x 32 heads).
// SMEM: Qs[128*144] + Ks[128*144] + qs_sc[128] + ks_sc[128] + ws[128] = 38,400 B <= 48 KiB default.
Q4_HD constexpr size_t q4a_ds4_index_score_mma_s8_lds() {
    return 128u * 144u + 128u * 144u + 3u * 128u * sizeof(float);
}

template <int NT>
Q4_DEV void q4k_ds4_index_score_mma_s8_body(const q4_item & it, unsigned char * lds, const q4a_ds4 a) {
    static_assert(NT == 256, "q4k_ds4_index_score_mma_s8_body: NT is 256");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (a.IH != 32 || a.ID != 128 || a.kv_fmt != 3 || (a.mode & 1) != 0 || a.T <= 0 || a.n_keys <= 0) return;
    constexpr int LD = 144;
    const int32_t i0 = it.bx() * 128;
    const int32_t t0 = it.by() * 4;
    if (i0 >= a.n_keys || t0 >= a.T) return;

    unsigned char * p_lds = lds;
    int8_t * const  Qs    = reinterpret_cast<int8_t *>(p_lds); p_lds += 128u * LD;
    int8_t * const  Ks    = reinterpret_cast<int8_t *>(p_lds); p_lds += 128u * LD;
    float * const   qs_sc = reinterpret_cast<float *>(p_lds);  p_lds += 128u * sizeof(float);
    float * const   ks_sc = reinterpret_cast<float *>(p_lds);  p_lds += 128u * sizeof(float);
    float * const   ws    = reinterpret_cast<float *>(p_lds);

    const int     tid   = it.tid();
    const int     warp  = tid >> 5;
    const int     lane  = tid & 31;
    const int32_t pos0  = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t max_t = q4_min(a.T - 1, t0 + 3);
    const int32_t max_k = q4_min(a.kv_cap, (pos0 + max_t + 1) / a.ratio);

    // 1. Quantize 4 tokens x 32 heads = 128 Q rows to symmetric int8 (2 threads/row, 64 elems/thread).
    {
        const int r  = tid >> 1;
        const int hf = tid & 1;
        const int tq = r >> 5;
        const int h  = r & 31;
        const int t  = t0 + tq;
        float     qv[64];
        float     am = 0.0f;
        if (t < a.T) {
            const float * const src = a.x + ((size_t) t * 32u + (size_t) h) * 128u + (size_t) (hf * 64);
            for (int e = 0; e < 64; ++e) {
                const float raw = src[e];
                const float val = q4ds4_is_finite(raw) ? raw : 0.0f;
                qv[e]           = val;
                const float av  = q4_fabsf(val);
                if (av > am) am = av;
            }
        } else {
            for (int e = 0; e < 64; ++e) qv[e] = 0.0f;
        }
        const float amo = __shfl_xor_sync(0xffffffffu, am, 1);
        if (amo > am) am = amo;
        const float sc    = am * (1.0f / 127.0f);
        const float inv_s = (sc > 0.0f && q4ds4_is_finite(sc)) ? (1.0f / sc) : 0.0f;
        int8_t *    dq    = Qs + (size_t) r * LD + (size_t) (hf * 64);
        for (int e = 0; e < 64; e += 4) {
            uint32_t pk = 0u;
            Q4_UNROLL
            for (int b = 0; b < 4; ++b) {
                float qf = (inv_s > 0.0f) ? q4x_roundf(qv[e + b] * inv_s) : 0.0f;
                if (qf > 127.0f) qf = 127.0f;
                if (qf < -127.0f) qf = -127.0f;
                pk |= ((uint32_t) (uint8_t) (int8_t) (int32_t) qf) << (8 * b);
            }
            *reinterpret_cast<uint32_t *>(dq + e) = pk;
        }
        if (hf == 0) {
            qs_sc[r] = sc;
            ws[r]    = (t < a.T) ? a.x2[(size_t) t * 32u + (size_t) h] : 0.0f;
        }
    }

    // 2. Stage 128 pre-quantized int8 key rows + FP16 scales into Ks (2 threads/key, 64 bytes/thread).
    {
        const int    r      = tid >> 1;
        const int    hf     = tid & 1;
        const int    p      = i0 + r;
        const size_t stride = q4ds4_idx_i8_stride(128);
        uint4 *      dk4    = reinterpret_cast<uint4 *>(Ks + (size_t) r * LD + (size_t) (hf * 64));
        if (p < a.n_keys && p < max_k) {
            const uint8_t * const row = reinterpret_cast<const uint8_t *>(a.x3) + (size_t) p * stride;
            const uint4 * const   sr4 = reinterpret_cast<const uint4 *>(row + (size_t) (hf * 64));
            dk4[0] = sr4[0]; dk4[1] = sr4[1]; dk4[2] = sr4[2]; dk4[3] = sr4[3];
            if (hf == 0) {
                const uint16_t sf16 = (uint16_t) row[128] | ((uint16_t) row[129] << 8);
                ks_sc[r]            = q4_f16_to_f32(sf16);
            }
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            dk4[0] = z; dk4[1] = z; dk4[2] = z; dk4[3] = z;
            if (hf == 0) ks_sc[r] = 0.0f;
        }
    }
    __syncthreads();

    // 3. INT8 Tensor Core m16n8k32: Matrix A = 16 keys (ra, ra+8), Matrix B = 8 heads of Q per tile.
    const int   g    = lane >> 2;
    const int   tg   = lane & 3;
    const int   ra   = warp * 16 + g;
    const float ksa  = ks_sc[ra];
    const float ksb  = ks_sc[ra + 8];
    const int   ka_i = i0 + ra;
    const int   kb_i = i0 + ra + 8;

    Q4_UNROLL
    for (int tq = 0; tq < 4; ++tq) {
        const int t = t0 + tq;
        if (t >= a.T) break;
        float sum_a = 0.0f;
        float sum_b = 0.0f;
        Q4_UNROLL
        for (int nt = 0; nt < 4; ++nt) {
            const int q_base = tq * 32 + nt * 8;
            const int col    = q_base + tg * 2;
            int       c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            Q4_UNROLL
            for (int b = 0; b < 4; ++b) {
                const int8_t * const kr0 = Ks + (size_t) ra * LD + b * 32 + tg * 4;
                const uint32_t       a0  = *reinterpret_cast<const uint32_t *>(kr0);
                const uint32_t       a1  = *reinterpret_cast<const uint32_t *>(kr0 + 8 * LD);
                const uint32_t       a2  = *reinterpret_cast<const uint32_t *>(kr0 + 16);
                const uint32_t       a3  = *reinterpret_cast<const uint32_t *>(kr0 + 8 * LD + 16);
                const int8_t * const qr  = Qs + (size_t) (q_base + g) * LD + b * 32 + tg * 4;
                const uint32_t       b0  = *reinterpret_cast<const uint32_t *>(qr);
                const uint32_t       b1  = *reinterpret_cast<const uint32_t *>(qr + 16);
                q4ds4_s80_mma_s8(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            const float d0 = (float) c0 * (qs_sc[col] * ksa);
            const float d1 = (float) c1 * (qs_sc[col + 1] * ksa);
            const float d2 = (float) c2 * (qs_sc[col] * ksb);
            const float d3 = (float) c3 * (qs_sc[col + 1] * ksb);
            if (d0 > 0.0f) sum_a = q4_fma(d0, ws[col], sum_a);
            if (d1 > 0.0f) sum_a = q4_fma(d1, ws[col + 1], sum_a);
            if (d2 > 0.0f) sum_b = q4_fma(d2, ws[col], sum_b);
            if (d3 > 0.0f) sum_b = q4_fma(d3, ws[col + 1], sum_b);
        }
        sum_a += __shfl_xor_sync(0xffffffffu, sum_a, 1);
        sum_a += __shfl_xor_sync(0xffffffffu, sum_a, 2);
        sum_b += __shfl_xor_sync(0xffffffffu, sum_b, 1);
        sum_b += __shfl_xor_sync(0xffffffffu, sum_b, 2);
        if (tg == 0) {
            const int32_t lim_n = (pos0 + t + 1) / a.ratio;
            float * const out_t = a.scores + (size_t) t * (size_t) a.score_stride;
            if (ka_i < a.n_keys) {
                out_t[ka_i] = (ka_i < lim_n && ka_i < a.kv_cap && q4ds4_is_finite(sum_a)) ? sum_a : q4_neg_inf();
            }
            if (kb_i < a.n_keys) {
                out_t[kb_i] = (kb_i < lim_n && kb_i < a.kv_cap && q4ds4_is_finite(sum_b)) ? sum_b : q4_neg_inf();
            }
        }
    }
#else
    (void) it; (void) lds; (void) a;
#endif
}
#endif
#endif

// -----------------------------------------------------------------------------
// 10. Candidate block max + top-K block selection (one CTA per token)
// -----------------------------------------------------------------------------

Q4_HD size_t q4a_ds4_topk_lds(int32_t nt) {
    size_t b = 0;
    b = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * sizeof(float));
    b = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * sizeof(int32_t));
    return b;
}

template <int NT>
Q4_DEV void q4k_ds4_cand_blocks_body(const q4_item & it, unsigned char * lds, const q4a_ds4 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ds4_cand_blocks_body: NT multiple of 64");
    const int32_t t = it.bx();
    if (t >= a.T || a.ratio <= 0 || a.cand_blk <= 0 || a.cand_topk <= 0) return;

    float * const   redf = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    int32_t * const redi = q4_lds_take<int32_t>(lds, Q4_RED_FLOATS(NT));

    const int32_t       pos0   = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t       lim_n  = (pos0 + t + 1) / a.ratio;
    const int32_t       n_blks = (lim_n + a.cand_blk - 1) / a.cand_blk;
    const int32_t       take   = (a.cand_topk < n_blks) ? a.cand_topk : n_blks;
    const float * const sc_t   = a.x + (size_t) t * (size_t) a.score_stride;
    float * const       bm_t   = a.out + (size_t) t * (size_t) a.score_stride;
    int32_t * const     dst_t  = a.sel_out + (size_t) t * (size_t) a.cand_stride;

    for (int32_t b = it.tid(); b < n_blks; b += NT) {
        const int32_t p0  = b * a.cand_blk;
        const int32_t p1  = ((p0 + a.cand_blk) < lim_n) ? (p0 + a.cand_blk) : lim_n;
        float         bmx = -1e38f;
        for (int32_t p = p0; p < p1; ++p) {
            const float v = sc_t[p];
            if (q4ds4_is_finite(v) && v > bmx) bmx = v;
        }
        bm_t[b] = bmx;
    }
    q4_sync(it);

    for (int32_t r = 0; r < take; ++r) {
        q4m_pick best;
        best.v = -3.0e38f;
        best.i = -1;
        for (int32_t b = it.tid(); b < n_blks; b += NT) {
            const float v = bm_t[b];
            if (v > best.v || (v == best.v && (best.i < 0 || b < best.i))) {
                best.v = v;
                best.i = b;
            }
        }
        best = q4m_pick_block<NT>(it, best, redf, redi);
        q4_sync(it);
        if (it.tid() == 0) {
            const int32_t pick = (best.i >= 0 && best.i < n_blks) ? best.i : 0;
            dst_t[r]           = pick;
            bm_t[pick]         = -3.4e38f;
        }
        q4_sync(it);
    }
}

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
// Exact O(N) 3-pass radix candidate-block top-K (cand_topk <= 2048) + deterministic ascending-block tie-break
// + 2048-wide SMEM bitonic sort. Bit-identical to q4k_ds4_cand_blocks_body at 468K context (~100x faster!).
template <int NT>
Q4_DEV void q4k_ds4_cand_blocks_fast_body(const q4_item & it, const q4a_ds4 a) {
    static_assert(NT == 256, "q4k_ds4_cand_blocks_fast_body: NT is 256");
    const int32_t t = it.bx();
    if (t >= a.T || a.ratio <= 0 || a.cand_blk <= 0 || a.cand_topk <= 0 || a.cand_topk > 2048) return;

    const int32_t       tid    = it.tid();
    const int32_t       pos0   = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t       lim_n  = (pos0 + t + 1) / a.ratio;
    const int32_t       n_blks = (lim_n + a.cand_blk - 1) / a.cand_blk;
    const int32_t       take   = (a.cand_topk < n_blks) ? a.cand_topk : n_blks;
    if (n_blks <= 0 || take <= 0) return;

    const float * const sc_t  = a.x + (size_t) t * (size_t) a.score_stride;
    float * const       bm_t  = a.out + (size_t) t * (size_t) a.score_stride;
    int32_t * const     dst_t = a.sel_out + (size_t) t * (size_t) a.cand_stride;

    __shared__ uint32_t sm_hist[2048];
    __shared__ uint32_t sm_k[2048];
    __shared__ int32_t  sm_i[2048];
    __shared__ uint32_t sm_grp[16];
    __shared__ uint32_t sm_meta[8];

    // Compute per-block maxes into bm_t[0..n_blks-1] (matching q4k_ds4_cand_blocks_body exactly).
    for (int32_t b = tid; b < n_blks; b += NT) {
        const int32_t p0  = b * a.cand_blk;
        const int32_t p1  = ((p0 + a.cand_blk) < lim_n) ? (p0 + a.cand_blk) : lim_n;
        float         bmx = -1e38f;
        for (int32_t p = p0; p < p1; ++p) {
            const float v = sc_t[p];
            if (q4ds4_is_finite(v) && v > bmx) bmx = v;
        }
        bm_t[b] = bmx;
    }
    q4_sync(it);

    if (n_blks <= 2048) {
        for (int32_t p = tid; p < 2048; p += NT) {
            if (p < n_blks) {
                sm_k[p] = q4ds4_f32_to_ord(bm_t[p]);
                sm_i[p] = p;
            } else {
                sm_k[p] = 0u;
                sm_i[p] = 0x7fffffff;
            }
        }
        q4_sync(it);
    } else {
        if (tid == 0) {
            sm_meta[1] = 0u;
            sm_meta[2] = 0u;
            sm_meta[3] = 0u;
            sm_meta[5] = 0u;
        }
        // Pass 1: top 11 bits (bits 21..31), 2048 bins.
        for (int32_t b = tid; b < 2048; b += NT) sm_hist[b] = 0u;
        q4_sync(it);
        for (int32_t b = tid; b < n_blks; b += NT) {
            const uint32_t k = q4ds4_f32_to_ord(bm_t[b]);
            atomicAdd(&sm_hist[k >> 21], 1u);
        }
        q4_sync(it);

        const uint32_t target = (uint32_t) take;
        if (tid == 0) {
            uint32_t acc = 0u;
            uint32_t bin = 0u;
            for (int32_t b = 2047; b >= 0; --b) {
                const uint32_t c = sm_hist[b];
                if (acc + c >= target) {
                    bin = (uint32_t) b;
                    break;
                }
                acc += c;
            }
            sm_meta[1] = bin << 21;
            sm_meta[2] = target - acc;
        }
        q4_sync(it);

        // Pass 2: middle 11 bits (bits 10..20), 2048 bins.
        const uint32_t pref1 = sm_meta[1];
        for (int32_t b = tid; b < 2048; b += NT) sm_hist[b] = 0u;
        q4_sync(it);
        for (int32_t b = tid; b < n_blks; b += NT) {
            const uint32_t k = q4ds4_f32_to_ord(bm_t[b]);
            if ((k & 0xffe00000u) == pref1) {
                atomicAdd(&sm_hist[(k >> 10) & 0x7ffu], 1u);
            }
        }
        q4_sync(it);

        if (tid == 0) {
            const uint32_t rem1 = sm_meta[2];
            uint32_t       acc  = 0u;
            uint32_t       bin  = 0u;
            for (int32_t b = 2047; b >= 0; --b) {
                const uint32_t c = sm_hist[b];
                if (acc + c >= rem1) {
                    bin = (uint32_t) b;
                    break;
                }
                acc += c;
            }
            sm_meta[1] = pref1 | (bin << 10);
            sm_meta[2] = rem1 - acc;
        }
        q4_sync(it);

        // Pass 3: low 10 bits (bits 0..9), 1024 bins.
        const uint32_t pref2 = sm_meta[1];
        for (int32_t b = tid; b < 1024; b += NT) sm_hist[b] = 0u;
        q4_sync(it);
        for (int32_t b = tid; b < n_blks; b += NT) {
            const uint32_t k = q4ds4_f32_to_ord(bm_t[b]);
            if ((k & 0xfffffc00u) == pref2) {
                atomicAdd(&sm_hist[k & 0x3ffu], 1u);
            }
        }
        q4_sync(it);

        if (tid == 0) {
            const uint32_t rem2 = sm_meta[2];
            uint32_t       acc  = 0u;
            uint32_t       bin  = 0u;
            for (int32_t b = 1023; b >= 0; --b) {
                const uint32_t c = sm_hist[b];
                if (acc + c >= rem2) {
                    bin = (uint32_t) b;
                    break;
                }
                acc += c;
            }
            sm_meta[1] = pref2 | bin;
        }
        q4_sync(it);

        const uint32_t kth = sm_meta[1];

        // Pass 4a: collect all strictly greater blocks (count < target <= 2048).
        for (int32_t p = tid; p < 2048; p += NT) {
            sm_k[p] = 0u;
            sm_i[p] = 0x7fffffff;
        }
        q4_sync(it);
        for (int32_t b = tid; b < n_blks; b += NT) {
            const uint32_t k = q4ds4_f32_to_ord(bm_t[b]);
            if (k > kth) {
                const uint32_t pos = atomicAdd(&sm_meta[3], 1u);
                if (pos < 2048u) {
                    sm_k[pos] = k;
                    sm_i[pos] = b;
                }
            }
        }
        q4_sync(it);

        // Pass 4b: collect exact need_eq = target - n_gt smallest block IDs with key == kth.
        const uint32_t n_gt    = sm_meta[3];
        const uint32_t need_eq = (target > n_gt) ? (target - n_gt) : 0u;
        uint32_t       eq_done = 0u;
        for (int32_t base = 0; base < n_blks && eq_done < need_eq; base += NT) {
            const int32_t idx   = base + tid;
            const bool    is_eq = (idx < n_blks) && (q4ds4_f32_to_ord(bm_t[idx]) == kth);
            sm_hist[tid]        = is_eq ? 1u : 0u;
            q4_sync(it);
            if (tid < 16) {
                uint32_t s = 0u;
                Q4_UNROLL
                for (int m = 0; m < 16; ++m) {
                    s += sm_hist[tid * 16 + m];
                    sm_hist[tid * 16 + m] = s;
                }
                sm_grp[tid] = s;
            }
            q4_sync(it);
            if (tid == 0) {
                uint32_t s = 0u;
                Q4_UNROLL
                for (int g = 0; g < 16; ++g) {
                    const uint32_t c = sm_grp[g];
                    sm_grp[g]        = s;
                    s += c;
                }
                sm_meta[5] = s;
            }
            q4_sync(it);
            const uint32_t chunk_tot = sm_meta[5];
            if (chunk_tot > 0u && is_eq) {
                const uint32_t pos = eq_done + sm_grp[tid >> 4] + sm_hist[tid] - 1u;
                if (pos < need_eq && (n_gt + pos) < 2048u) {
                    sm_k[n_gt + pos] = kth;
                    sm_i[n_gt + pos] = idx;
                }
            }
            eq_done += chunk_tot;
            q4_sync(it);
        }
    }

    // 2048-element bitonic sort in SMEM: descending key, ascending block_id on tie (4 disjoint pairs/thread/step).
    for (int32_t k = 2; k <= 2048; k <<= 1) {
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
            Q4_UNROLL
            for (int32_t s = 0; s < 4; ++s) {
                const int32_t  p_idx = tid + s * NT;
                const int32_t  pos   = 2 * p_idx - (p_idx & (j - 1));
                const int32_t  ixj   = pos ^ j;
                const bool     desc  = ((pos & k) == 0);
                const uint32_t ka    = sm_k[pos];
                const uint32_t kb    = sm_k[ixj];
                const int32_t  ia    = sm_i[pos];
                const int32_t  ib    = sm_i[ixj];
                const bool     ab    = (ka > kb) || (ka == kb && ia < ib);
                if (desc ? !ab : ab) {
                    sm_k[pos] = kb;
                    sm_k[ixj] = ka;
                    sm_i[pos] = ib;
                    sm_i[ixj] = ia;
                }
            }
            q4_sync(it);
        }
    }

    for (int32_t r = tid; r < take; r += NT) {
        const int32_t pick = sm_i[r];
        dst_t[r]           = (pick >= 0 && pick < n_blks) ? pick : 0;
    }
}
#endif

// -----------------------------------------------------------------------------
// 11. Deterministic top-K key selection (in-place marks picked in scratch scores)
// -----------------------------------------------------------------------------

template <int NT>
Q4_DEV void q4k_ds4_index_topk_body(const q4_item & it, unsigned char * lds, const q4a_ds4 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ds4_index_topk_body: NT multiple of 64");
    const int32_t t = it.bx();
    if (t >= a.T || a.ratio <= 0 || a.top_k <= 0) return;

    float * const   redf = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    int32_t * const redi = q4_lds_take<int32_t>(lds, Q4_RED_FLOATS(NT));

    const int32_t   pos0  = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t   lim_n = (pos0 + t + 1) / a.ratio;
    const int32_t   take  = (a.top_k < lim_n) ? a.top_k : lim_n;
    float * const   sc_t  = a.scores + (size_t) t * (size_t) a.score_stride;
    int32_t * const dst_t = a.sel_out + (size_t) t * (size_t) a.topk_stride;

    int32_t n_items = lim_n;
    if (a.mode != 0 && a.sel_in != nullptr) {
        const int32_t n_blk_avail = (lim_n + a.cand_blk - 1) / a.cand_blk;
        const int32_t lk          = (a.cand_topk < n_blk_avail) ? a.cand_topk : n_blk_avail;
        n_items                   = lk * a.cand_blk;
    }

    // Sanitize valid-slot NaN to -1e38f; mark out-of-range / -inf slots unpickable (-3.4e38f).
    for (int32_t i = it.tid(); i < n_items; i += NT) {
        int32_t key = i;
        if (a.mode != 0 && a.sel_in != nullptr) {
            const int32_t blk_id = a.sel_in[(size_t) t * (size_t) a.cand_stride + (size_t) (i / a.cand_blk)];
            key                  = (blk_id >= 0) ? (blk_id * a.cand_blk + (i % a.cand_blk)) : -1;
        }
        if (key < 0 || key >= lim_n) {
            sc_t[i] = -3.4e38f;
        } else {
            const float v = sc_t[i];
            if (!q4ds4_is_finite(v) || v < -1e38f) {
                sc_t[i] = -1e38f;
            }
        }
    }
    for (int32_t r = it.tid(); r < a.top_k; r += NT) {
        dst_t[r] = -1;
    }
    q4_sync(it);

    for (int32_t r = 0; r < take; ++r) {
        q4m_pick best;
        best.v = -3.0e38f;
        best.i = -1;
        for (int32_t i = it.tid(); i < n_items; i += NT) {
            const float v = sc_t[i];
            if (v > best.v || (v == best.v && (best.i < 0 || i < best.i))) {
                best.v = v;
                best.i = i;
            }
        }
        best = q4m_pick_block<NT>(it, best, redf, redi);
        q4_sync(it);
        if (it.tid() == 0) {
            if (best.i >= 0 && best.i < n_items && best.v > -3.0e38f) {
                const int32_t pick = best.i;
                sc_t[pick]         = -3.4e38f;
                int32_t key        = pick;
                if (a.mode != 0 && a.sel_in != nullptr) {
                    const int32_t blk_id = a.sel_in[(size_t) t * (size_t) a.cand_stride + (size_t) (pick / a.cand_blk)];
                    key                  = (blk_id >= 0) ? (blk_id * a.cand_blk + (pick % a.cand_blk)) : -1;
                }
                dst_t[r] = (key >= 0 && key < lim_n) ? key : -1;
            } else {
                dst_t[r] = -1;
            }
        }
        q4_sync(it);
    }
}

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
// Exact O(N) 3-pass radix top-K + deterministic ascending-i tie-break + 512-wide SMEM bitonic sort.
// Bit-identical to q4k_ds4_index_topk_body for all top_k <= 512 (including NaNs, -inf, ties, and mode != 0).
template <int NT>
Q4_DEV void q4k_ds4_index_topk_fast_body(const q4_item & it, const q4a_ds4 a) {
    static_assert(NT == 256, "q4k_ds4_index_topk_fast_body: NT is 256");
    const int32_t t = it.bx();
    if (t >= a.T || a.ratio <= 0 || a.top_k <= 0 || a.top_k > 512) return;

    const int32_t   tid   = it.tid();
    const int32_t   pos0  = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t   lim_n = (pos0 + t + 1) / a.ratio;
    const int32_t   take  = (a.top_k < lim_n) ? a.top_k : lim_n;
    const float *   sc_t  = a.scores + (size_t) t * (size_t) a.score_stride;
    int32_t * const dst_t = a.sel_out + (size_t) t * (size_t) a.topk_stride;
    const int32_t * cand  = (a.mode != 0 && a.sel_in != nullptr)
                                ? (a.sel_in + (size_t) t * (size_t) a.cand_stride)
                                : nullptr;

    int32_t n_items = lim_n;
    if (cand != nullptr) {
        const int32_t n_blk_avail = (lim_n + a.cand_blk - 1) / a.cand_blk;
        const int32_t lk          = (a.cand_topk < n_blk_avail) ? a.cand_topk : n_blk_avail;
        n_items                   = lk * a.cand_blk;
    }

    for (int32_t r = tid; r < a.top_k; r += NT) {
        dst_t[r] = -1;
    }
    if (take <= 0 || n_items <= 0) return;

    auto read_item = [&](int32_t i, uint32_t & key_out) -> bool {
        int32_t key_idx = i;
        if (cand != nullptr) {
            const int32_t blk_id = cand[i / a.cand_blk];
            key_idx              = (blk_id >= 0) ? (blk_id * a.cand_blk + (i % a.cand_blk)) : -1;
        }
        if (key_idx < 0 || key_idx >= lim_n) {
            key_out = 0u;
            return false;
        }
        float v = sc_t[i];
        if (!q4ds4_is_finite(v) || v < -1e38f) {
            v = -1e38f;
        }
        key_out = q4ds4_f32_to_ord(v);
        return true;
    };

    __shared__ uint32_t sm_hist[2048];
    __shared__ uint32_t sm_k[512];
    __shared__ int32_t  sm_i[512];
    __shared__ uint32_t sm_grp[16];
    __shared__ uint32_t sm_meta[8];  // 0:n_valid, 1:prefix, 2:rem, 3:n_gt, 4:eq_taken, 5:chunk_tot

    int32_t n_sel = 0;

    if (n_items <= 512) {
        for (int32_t p = tid; p < 512; p += NT) {
            uint32_t k = 0u;
            if (p < n_items && read_item(p, k)) {
                sm_k[p] = k;
                sm_i[p] = p;
            } else {
                sm_k[p] = 0u;
                sm_i[p] = 0x7fffffff;
            }
        }
        q4_sync(it);
        n_sel = (n_items < take) ? n_items : take;
    } else {
        if (tid == 0) {
            sm_meta[0] = 0u;
            sm_meta[1] = 0u;
            sm_meta[2] = 0u;
            sm_meta[3] = 0u;
            sm_meta[4] = 0u;
        }
        // Pass 1: top 11 bits (bits 21..31), 2048 bins; also count total valid items.
        for (int32_t b = tid; b < 2048; b += NT) sm_hist[b] = 0u;
        q4_sync(it);
        uint32_t local_valid = 0u;
        for (int32_t i = tid; i < n_items; i += NT) {
            uint32_t k = 0u;
            if (read_item(i, k)) {
                atomicAdd(&sm_hist[k >> 21], 1u);
                ++local_valid;
            }
        }
        if (local_valid > 0u) atomicAdd(&sm_meta[0], local_valid);
        q4_sync(it);

        const uint32_t n_valid = sm_meta[0];
        if (n_valid == 0u) return;
        const uint32_t target = ((uint32_t) take < n_valid) ? (uint32_t) take : n_valid;
        n_sel                 = (int32_t) target;

        if (tid == 0) {
            uint32_t acc = 0u;
            uint32_t bin = 0u;
            for (int32_t b = 2047; b >= 0; --b) {
                const uint32_t c = sm_hist[b];
                if (acc + c >= target) {
                    bin = (uint32_t) b;
                    break;
                }
                acc += c;
            }
            sm_meta[1] = bin << 21;
            sm_meta[2] = target - acc;
        }
        q4_sync(it);

        // Pass 2: middle 11 bits (bits 10..20), 2048 bins.
        const uint32_t pref1 = sm_meta[1];
        for (int32_t b = tid; b < 2048; b += NT) sm_hist[b] = 0u;
        q4_sync(it);
        for (int32_t i = tid; i < n_items; i += NT) {
            uint32_t k = 0u;
            if (read_item(i, k) && ((k & 0xffe00000u) == pref1)) {
                atomicAdd(&sm_hist[(k >> 10) & 0x7ffu], 1u);
            }
        }
        q4_sync(it);

        if (tid == 0) {
            const uint32_t rem1 = sm_meta[2];
            uint32_t       acc  = 0u;
            uint32_t       bin  = 0u;
            for (int32_t b = 2047; b >= 0; --b) {
                const uint32_t c = sm_hist[b];
                if (acc + c >= rem1) {
                    bin = (uint32_t) b;
                    break;
                }
                acc += c;
            }
            sm_meta[1] = pref1 | (bin << 10);
            sm_meta[2] = rem1 - acc;
        }
        q4_sync(it);

        // Pass 3: low 10 bits (bits 0..9), 1024 bins.
        const uint32_t pref2 = sm_meta[1];
        for (int32_t b = tid; b < 1024; b += NT) sm_hist[b] = 0u;
        q4_sync(it);
        for (int32_t i = tid; i < n_items; i += NT) {
            uint32_t k = 0u;
            if (read_item(i, k) && ((k & 0xfffffc00u) == pref2)) {
                atomicAdd(&sm_hist[k & 0x3ffu], 1u);
            }
        }
        q4_sync(it);

        if (tid == 0) {
            const uint32_t rem2 = sm_meta[2];
            uint32_t       acc  = 0u;
            uint32_t       bin  = 0u;
            for (int32_t b = 1023; b >= 0; --b) {
                const uint32_t c = sm_hist[b];
                if (acc + c >= rem2) {
                    bin = (uint32_t) b;
                    break;
                }
                acc += c;
            }
            sm_meta[1] = pref2 | bin;
        }
        q4_sync(it);

        const uint32_t kth = sm_meta[1];

        // Pass 4a: collect all strictly greater items (count guaranteed < target <= 512).
        for (int32_t p = tid; p < 512; p += NT) {
            sm_k[p] = 0u;
            sm_i[p] = 0x7fffffff;
        }
        q4_sync(it);
        for (int32_t i = tid; i < n_items; i += NT) {
            uint32_t k = 0u;
            if (read_item(i, k) && k > kth) {
                const uint32_t pos = atomicAdd(&sm_meta[3], 1u);
                if (pos < 512u) {
                    sm_k[pos] = k;
                    sm_i[pos] = i;
                }
            }
        }
        q4_sync(it);

        // Pass 4b: collect exact need_eq = target - n_gt smallest indices with key == kth.
        const uint32_t n_gt    = sm_meta[3];
        const uint32_t need_eq = (target > n_gt) ? (target - n_gt) : 0u;
        uint32_t       eq_done = 0u;
        for (int32_t base = 0; base < n_items && eq_done < need_eq; base += NT) {
            const int32_t idx   = base + tid;
            uint32_t      k     = 0u;
            const bool    is_eq = (idx < n_items) && read_item(idx, k) && (k == kth);
            sm_hist[tid]        = is_eq ? 1u : 0u;
            q4_sync(it);
            if (tid < 16) {
                uint32_t s = 0u;
                Q4_UNROLL
                for (int m = 0; m < 16; ++m) {
                    s += sm_hist[tid * 16 + m];
                    sm_hist[tid * 16 + m] = s;
                }
                sm_grp[tid] = s;
            }
            q4_sync(it);
            if (tid == 0) {
                uint32_t s = 0u;
                Q4_UNROLL
                for (int g = 0; g < 16; ++g) {
                    const uint32_t c = sm_grp[g];
                    sm_grp[g]        = s;
                    s += c;
                }
                sm_meta[5] = s;
            }
            q4_sync(it);
            const uint32_t chunk_tot = sm_meta[5];
            if (chunk_tot > 0u && is_eq) {
                const uint32_t pos = eq_done + sm_grp[tid >> 4] + sm_hist[tid] - 1u;
                if (pos < need_eq && (n_gt + pos) < 512u) {
                    sm_k[n_gt + pos] = kth;
                    sm_i[n_gt + pos] = idx;
                }
            }
            eq_done += chunk_tot;
            q4_sync(it);
        }
    }

    // 512-element bitonic sort in SMEM: descending key, ascending idx on tie (256 disjoint pairs per step).
    for (int32_t k = 2; k <= 512; k <<= 1) {
        for (int32_t j = k >> 1; j > 0; j >>= 1) {
            const int32_t  pos  = 2 * tid - (tid & (j - 1));
            const int32_t  ixj  = pos ^ j;
            const bool     desc = ((pos & k) == 0);
            const uint32_t ka   = sm_k[pos];
            const uint32_t kb   = sm_k[ixj];
            const int32_t  ia   = sm_i[pos];
            const int32_t  ib   = sm_i[ixj];
            const bool     ab   = (ka > kb) || (ka == kb && ia < ib);
            if (desc ? !ab : ab) {
                sm_k[pos] = kb;
                sm_k[ixj] = ka;
                sm_i[pos] = ib;
                sm_i[ixj] = ia;
            }
            q4_sync(it);
        }
    }

    for (int32_t r = tid; r < n_sel; r += NT) {
        const int32_t pick = sm_i[r];
        if (pick >= 0 && pick < n_items) {
            int32_t key = pick;
            if (cand != nullptr) {
                const int32_t blk_id = cand[pick / a.cand_blk];
                key                  = (blk_id >= 0) ? (blk_id * a.cand_blk + (pick % a.cand_blk)) : -1;
            }
            dst_t[r] = (key >= 0 && key < lim_n) ? key : -1;
        } else {
            dst_t[r] = -1;
        }
    }
}
#endif

// -----------------------------------------------------------------------------
// 12. Combined sliding-window + sparse-compressed MLA attention + sinks
// -----------------------------------------------------------------------------

Q4_HD size_t q4a_ds4_attn_lds(int32_t nt, int32_t D) {
    size_t b = 0;
    b = q4a_lds_step(b, (size_t) D * sizeof(float));  // q_buf
    b = q4a_lds_step(b, (size_t) D * sizeof(float));  // acc
    b = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * sizeof(float));
    return b;
}

template <int NT>
Q4_DEV void q4k_ds4_sparse_attn_body(const q4_item & it, unsigned char * lds, const q4a_ds4 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ds4_sparse_attn_body: NT multiple of 64");
    const int32_t h = it.bx();
    const int32_t t = it.by();
    if (h >= a.H || t >= a.T || a.D <= 0) return;

    float * const q_buf = q4_lds_take<float>(lds, (size_t) a.D);
    float * const acc   = q4_lds_take<float>(lds, (size_t) a.D);
    float * const red   = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));

    const float * const q_src = a.x + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) a.D;

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
    // Fast 8-warp split-KV sparse+window MLA attention (FP32, FP16, Q8, and MLA_FP4 ckv; D in {128..576}):
    // zero barriers inside KV loop, coalesced loads, 4 KiB static LDS 8-warp merge.
    if (NT == 256 && a.D >= 128 && a.D <= 640 && (a.D & 63) == 0 &&
        (a.kv_fmt == 0 || a.kv_fmt == 1 || a.kv_fmt == 3 || a.kv_fmt == 4)) {
        const int tid  = it.tid();
        const int w    = tid >> 5;
        const int lane = tid & 31;
        const int nd4  = (a.D + 127) >> 7;

        float qr[20];
        Q4_UNROLL
        for (int c = 0; c < 5; ++c) {
            const int d0 = c * 128 + lane * 4;
            if (c < nd4 && d0 + 3 < a.D) {
                q4ds4_ld4f(q_src + (size_t) d0, qr[c * 4 + 0], qr[c * 4 + 1], qr[c * 4 + 2], qr[c * 4 + 3]);
            } else {
                qr[c * 4 + 0] = 0.0f; qr[c * 4 + 1] = 0.0f; qr[c * 4 + 2] = 0.0f; qr[c * 4 + 3] = 0.0f;
            }
        }

        const float   scale = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) a.D));
        const int32_t pos0  = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
        const int32_t first = ((a.win - pos0) > (t + 1)) ? (a.win - pos0) : (t + 1);
        const int32_t n_win = a.win + t - first + 1;
        const int32_t clen  = (a.ratio > 0) ? ((pos0 + t + 1) / a.ratio) : 0;
        const int32_t n_sel = (a.ratio > 0 && a.x3 != nullptr && a.sel_in != nullptr)
                                  ? ((a.top_k < clen) ? a.top_k : clen)
                                  : 0;
        const int32_t total = n_win + n_sel;
        const uint16_t * const ckv16 = (a.kv_fmt == 1 && a.x3 != nullptr)
                                           ? reinterpret_cast<const uint16_t *>(a.x3)
                                           : nullptr;
        const uint8_t * const  ckv8  = (a.kv_fmt == 3 && a.x3 != nullptr)
                                           ? reinterpret_cast<const uint8_t *>(a.x3)
                                           : nullptr;
        const uint8_t * const  ckv4  = (a.kv_fmt == 4 && a.x3 != nullptr)
                                           ? reinterpret_cast<const uint8_t *>(a.x3)
                                           : nullptr;
        const int32_t mla_lat     = (a.rd > 0 && a.rd < a.D) ? (a.D - a.rd) : a.D;
        const size_t  q8_rb       = (ckv8 != nullptr) ? q4ds4_idx_i8_stride(a.D) : 0u;
        const size_t  fp4_rb      = (ckv4 != nullptr) ? q4ds4_mla_fp4_row_bytes(a.D, a.rd) : 0u;
        const size_t  mla_kpe_off = (size_t) (mla_lat >> 4) * 9u;

        float mw = (w == 0 && a.w != nullptr) ? a.w[h] : q4_neg_inf();
        float lw = (w == 0 && a.w != nullptr) ? 1.0f : 0.0f;
        float ar[20];
        Q4_UNROLL
        for (int i = 0; i < 20; ++i) {
            ar[i] = 0.0f;
        }

        for (int32_t j = w; j < total; j += 8) {
            const float *    row   = nullptr;
            const uint16_t * row16 = nullptr;
            const uint8_t *  row8  = nullptr;
            const uint8_t *  row4  = nullptr;
            float            rsc8  = 0.0f;
            if (j < n_win) {
                row = a.x2 + (size_t) (first + j) * (size_t) a.D;
            } else {
                const int32_t sel_slot = j - n_win;
                if (sel_slot < 0 || a.topk_stride <= 0 || sel_slot >= a.topk_stride) continue;
                const int32_t idx = a.sel_in[(size_t) t * (size_t) a.topk_stride + (size_t) sel_slot];
                // Packed reload layout stores row sel_slot of token t at physical row
                // (int64_t)t * topk_stride + sel_slot within [0, kv_cap).
                const int64_t row_i64 = (a.sel_packed != 0)
                                            ? ((int64_t) t * (int64_t) a.topk_stride + (int64_t) sel_slot)
                                            : (int64_t) idx;
                if (idx < 0 || idx >= clen || row_i64 < 0 || row_i64 >= (int64_t) a.kv_cap) continue;
                const size_t row_i = (size_t) row_i64;
                if (ckv16 != nullptr) {
                    row16 = ckv16 + (size_t) row_i * (size_t) a.D;
                } else if (ckv8 != nullptr) {
                    row8 = ckv8 + (size_t) row_i * q8_rb;
                    const uint16_t sf16 = (uint16_t) row8[a.D] | ((uint16_t) row8[a.D + 1] << 8);
                    rsc8 = q4_f16_to_f32(sf16);
                } else if (ckv4 != nullptr) {
                    row4 = ckv4 + (size_t) row_i * fp4_rb;
                } else {
                    row = a.x3 + (size_t) row_i * (size_t) a.D;
                }
            }
            float kv[20];
            float part = 0.0f;
            if (row16 != nullptr) {
                Q4_UNROLL
                for (int c = 0; c < 5; ++c) {
                    const int d0 = c * 128 + lane * 4;
                    float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
                    if (c < nd4 && d0 + 3 < a.D) q4ds4_ld4h_f32(row16 + (size_t) d0, k0, k1, k2, k3);
                    kv[c * 4 + 0] = k0; kv[c * 4 + 1] = k1; kv[c * 4 + 2] = k2; kv[c * 4 + 3] = k3;
                    part = q4_fma(qr[c * 4 + 0], k0,
                           q4_fma(qr[c * 4 + 1], k1,
                           q4_fma(qr[c * 4 + 2], k2,
                           q4_fma(qr[c * 4 + 3], k3, part))));
                }
            } else if (row8 != nullptr) {
                Q4_UNROLL
                for (int c = 0; c < 5; ++c) {
                    const int d0 = c * 128 + lane * 4;
                    float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
                    if (c < nd4 && d0 + 3 < a.D) {
                        const uint32_t packed = *reinterpret_cast<const uint32_t *>(row8 + (size_t) d0);
                        k0 = (float) (int) (int8_t) (packed & 0xffu) * rsc8;
                        k1 = (float) (int) (int8_t) ((packed >> 8) & 0xffu) * rsc8;
                        k2 = (float) (int) (int8_t) ((packed >> 16) & 0xffu) * rsc8;
                        k3 = (float) (int) (int8_t) (packed >> 24) * rsc8;
                    }
                    kv[c * 4 + 0] = k0; kv[c * 4 + 1] = k1; kv[c * 4 + 2] = k2; kv[c * 4 + 3] = k3;
                    part = q4_fma(qr[c * 4 + 0], k0,
                           q4_fma(qr[c * 4 + 1], k1,
                           q4_fma(qr[c * 4 + 2], k2,
                           q4_fma(qr[c * 4 + 3], k3, part))));
                }
            } else if (row4 != nullptr) {
                Q4_UNROLL
                for (int c = 0; c < 5; ++c) {
                    const int d0 = c * 128 + lane * 4;
                    float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
                    if (c < nd4 && d0 + 3 < mla_lat) {
                        const uint8_t * const b   = row4 + (size_t) (d0 >> 4) * 9u;
                        const float           sc4 = q4w_e4m3_to_f32(b[0]);
                        const uint32_t        sub = (uint32_t) (d0 & 15);
                        const uint8_t         by0 = b[1u + (sub >> 1)];
                        const uint8_t         by1 = b[2u + (sub >> 1)];
                        k0 = q4w_fp4_to_f32((uint8_t) (by0 & 0x0fu)) * sc4;
                        k1 = q4w_fp4_to_f32((uint8_t) (by0 >> 4)) * sc4;
                        k2 = q4w_fp4_to_f32((uint8_t) (by1 & 0x0fu)) * sc4;
                        k3 = q4w_fp4_to_f32((uint8_t) (by1 >> 4)) * sc4;
                    } else if (c < nd4 && d0 + 3 < a.D) {
                        const uint8_t * const kp = row4 + mla_kpe_off + (size_t) (d0 - mla_lat) * 2u;
                        const uint16_t h0 = (uint16_t) kp[0] | ((uint16_t) kp[1] << 8);
                        const uint16_t h1 = (uint16_t) kp[2] | ((uint16_t) kp[3] << 8);
                        const uint16_t h2 = (uint16_t) kp[4] | ((uint16_t) kp[5] << 8);
                        const uint16_t h3 = (uint16_t) kp[6] | ((uint16_t) kp[7] << 8);
                        k0 = q4_f16_to_f32(h0);
                        k1 = q4_f16_to_f32(h1);
                        k2 = q4_f16_to_f32(h2);
                        k3 = q4_f16_to_f32(h3);
                    }
                    kv[c * 4 + 0] = k0; kv[c * 4 + 1] = k1; kv[c * 4 + 2] = k2; kv[c * 4 + 3] = k3;
                    part = q4_fma(qr[c * 4 + 0], k0,
                           q4_fma(qr[c * 4 + 1], k1,
                           q4_fma(qr[c * 4 + 2], k2,
                           q4_fma(qr[c * 4 + 3], k3, part))));
                }
            } else {
                Q4_UNROLL
                for (int c = 0; c < 5; ++c) {
                    const int d0 = c * 128 + lane * 4;
                    float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
                    if (c < nd4 && d0 + 3 < a.D) q4ds4_ld4f(row + (size_t) d0, k0, k1, k2, k3);
                    kv[c * 4 + 0] = k0; kv[c * 4 + 1] = k1; kv[c * 4 + 2] = k2; kv[c * 4 + 3] = k3;
                    part = q4_fma(qr[c * 4 + 0], k0,
                           q4_fma(qr[c * 4 + 1], k1,
                           q4_fma(qr[c * 4 + 2], k2,
                           q4_fma(qr[c * 4 + 3], k3, part))));
                }
            }
            float dot = q4_sum16(it, part);
            dot       = dot + q4_shfl_xor(it, dot, 16);
            const float sc = dot * scale;
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            constexpr float kLog2E = 1.44269504088896340736f;
            if (sc > mw) {
                const float alpha = (lw > 0.0f) ? exp2f((mw - sc) * kLog2E) : 0.0f;
                lw = lw * alpha + 1.0f;
                mw = sc;
                Q4_UNROLL
                for (int i = 0; i < 20; ++i) ar[i] = q4_fma(ar[i], alpha, kv[i]);
            } else {
                const float pj = exp2f((sc - mw) * kLog2E);
                lw += pj;
                Q4_UNROLL
                for (int i = 0; i < 20; ++i) ar[i] = q4_fma(pj, kv[i], ar[i]);
            }
#else
            const float m_new = (sc > mw) ? sc : mw;
            const float alpha = (lw > 0.0f) ? q4x_expf(mw - m_new) : 0.0f;
            const float pj    = q4x_expf(sc - m_new);
            lw                = lw * alpha + pj;
            mw                = m_new;
            Q4_UNROLL
            for (int i = 0; i < 20; ++i) ar[i] = q4_fma(pj, kv[i], ar[i] * alpha);
#endif
        }

        __shared__ float sm_m[8];
        __shared__ float sm_l[8];
        __shared__ float sm_acc[8 * 128];
        if (lane == 0) {
            sm_m[w] = mw;
            sm_l[w] = lw;
        }
        q4_sync(it);

        float mg = q4_neg_inf();
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) {
            if (sm_l[k] > 0.0f && sm_m[k] > mg) mg = sm_m[k];
        }
        float lg = 0.0f;
        float ws[8];
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) {
            if (sm_l[k] > 0.0f) {
                const float sc = q4x_expf(sm_m[k] - mg);
                ws[k]          = sc;
                lg += sm_l[k] * sc;
            } else {
                ws[k] = 0.0f;
            }
        }
        const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        const float my_sc = ws[w];

        float * const dst = a.out + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) a.D;
        Q4_UNROLL
        for (int c = 0; c < 5; ++c) {
            if (c < nd4) {
                sm_acc[w * 128 + lane * 4 + 0] = ar[c * 4 + 0] * my_sc;
                sm_acc[w * 128 + lane * 4 + 1] = ar[c * 4 + 1] * my_sc;
                sm_acc[w * 128 + lane * 4 + 2] = ar[c * 4 + 2] * my_sc;
                sm_acc[w * 128 + lane * 4 + 3] = ar[c * 4 + 3] * my_sc;
                q4_sync(it);
                if (tid < 128 && (c * 128 + tid) < a.D) {
                    const float sum = sm_acc[0 * 128 + tid] + sm_acc[1 * 128 + tid] +
                                      sm_acc[2 * 128 + tid] + sm_acc[3 * 128 + tid] +
                                      sm_acc[4 * 128 + tid] + sm_acc[5 * 128 + tid] +
                                      sm_acc[6 * 128 + tid] + sm_acc[7 * 128 + tid];
                    dst[c * 128 + tid] = sum * inv_l;
                }
                if (c + 1 < nd4) q4_sync(it);
            }
        }
        return;
    }
#endif

    for (int32_t d = it.tid(); d < a.D; d += NT) {
        q_buf[d] = q_src[d];
        acc[d]   = 0.0f;
    }
    q4_sync(it);

    const float   scale = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) a.D));
    const int32_t pos0  = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t first = ((a.win - pos0) > (t + 1)) ? (a.win - pos0) : (t + 1);
    const int32_t n_win = a.win + t - first + 1;
    const int32_t clen  = (a.ratio > 0) ? ((pos0 + t + 1) / a.ratio) : 0;
    const int32_t n_sel = (a.ratio > 0 && a.x3 != nullptr && a.sel_in != nullptr)
                              ? ((a.top_k < clen) ? a.top_k : clen)
                              : 0;
    const int32_t total = n_win + n_sel;

    const uint16_t * const ckv16 = (a.kv_fmt == 1 && a.x3 != nullptr)
                                       ? reinterpret_cast<const uint16_t *>(a.x3)
                                       : nullptr;
    const uint8_t * const  ckv_u8 = ((a.kv_fmt == 2 || a.kv_fmt == 3 || a.kv_fmt == 4) && a.x3 != nullptr)
                                       ? reinterpret_cast<const uint8_t *>(a.x3)
                                       : nullptr;
    const int32_t mla_lat = (a.rd > 0 && a.rd < a.D) ? (a.D - a.rd) : a.D;
    const size_t  ckv_rb  = (a.kv_fmt == 4) ? q4ds4_mla_fp4_row_bytes(a.D, a.rd)
                                            : ((a.kv_fmt == 3) ? q4ds4_idx_i8_stride(a.D)
                                                               : ((a.kv_fmt == 2) ? (size_t) (a.D >> 5) * 33u : 0u));
    const size_t  mla_kpe_off = (size_t) (mla_lat >> 4) * 9u;

    auto decode_ckv_u8 = [&](const uint8_t * row_u8, int32_t d) -> float {
        if (a.kv_fmt == 3) {
            const uint16_t sf16 = (uint16_t) row_u8[a.D] | ((uint16_t) row_u8[a.D + 1] << 8);
            return (float) (int) (int8_t) row_u8[d] * q4_f16_to_f32(sf16);
        }
        if (a.kv_fmt == 4) {
            if (d < mla_lat) {
                const uint8_t * const b   = row_u8 + (size_t) (d >> 4) * 9u;
                const uint32_t        sub = (uint32_t) (d & 15);
                const uint8_t         by  = b[1u + (sub >> 1)];
                const uint8_t         nib = (sub & 1u) ? (uint8_t) (by >> 4) : (uint8_t) (by & 0x0fu);
                return q4w_fp4_to_f32(nib) * q4w_e4m3_to_f32(b[0]);
            }
            const int32_t ri = d - mla_lat;
            const uint8_t * const kp = row_u8 + mla_kpe_off + (size_t) ri * 2u;
            const uint16_t h = (uint16_t) kp[0] | ((uint16_t) kp[1] << 8);
            return q4_f16_to_f32(h);
        }
        const uint8_t * const b = row_u8 + (size_t) (d >> 5) * 33u;
        return q4w_e4m3_to_f32(b[1u + (d & 31)]) * q4w_ue8m0_to_f32(b[0]);
    };

    float m_run = q4_neg_inf();
    float l_run = 0.0f;

    for (int32_t j = 0; j < total; ++j) {
        const float * row        = nullptr;
        const uint16_t * row16   = nullptr;
        const uint8_t * row_u8   = nullptr;
        if (j < n_win) {
            row = a.x2 + (size_t) (first + j) * (size_t) a.D;
        } else {
            const int32_t sel_slot = j - n_win;
            if (sel_slot < 0 || a.topk_stride <= 0 || sel_slot >= a.topk_stride) continue;
            const int32_t idx = a.sel_in[(size_t) t * (size_t) a.topk_stride + (size_t) sel_slot];
            // Packed reload layout stores row sel_slot of token t at physical row
            // (int64_t)t * topk_stride + sel_slot within [0, kv_cap).
            const int64_t row_i64 = (a.sel_packed != 0)
                                        ? ((int64_t) t * (int64_t) a.topk_stride + (int64_t) sel_slot)
                                        : (int64_t) idx;
            if (idx < 0 || idx >= clen || row_i64 < 0 || row_i64 >= (int64_t) a.kv_cap) continue;
            const size_t row_i = (size_t) row_i64;
            if (ckv16 != nullptr) {
                row16 = ckv16 + (size_t) row_i * (size_t) a.D;
            } else if (ckv_u8 != nullptr) {
                row_u8 = ckv_u8 + (size_t) row_i * ckv_rb;
            } else {
                row = a.x3 + (size_t) row_i * (size_t) a.D;
            }
        }
        float part = 0.0f;
        if (row16 != nullptr) {
            for (int32_t d = it.tid(); d < a.D; d += NT) {
                part = q4_fma(q_buf[d], q4_f16_to_f32(row16[d]), part);
            }
        } else if (row_u8 != nullptr) {
            for (int32_t d = it.tid(); d < a.D; d += NT) {
                part = q4_fma(q_buf[d], decode_ckv_u8(row_u8, d), part);
            }
        } else {
            for (int32_t d = it.tid(); d < a.D; d += NT) {
                part = q4_fma(q_buf[d], row[d], part);
            }
        }
        const float sc = q4_block_sum16<NT>(it, part, red) * scale;
        q4_sync(it);

        const float m_new = (sc > m_run) ? sc : m_run;
        const float alpha = (l_run > 0.0f) ? q4x_expf(m_run - m_new) : 0.0f;
        const float pj    = q4x_expf(sc - m_new);
        l_run             = l_run * alpha + pj;
        m_run             = m_new;

        if (row16 != nullptr) {
            for (int32_t d = it.tid(); d < a.D; d += NT) {
                acc[d] = q4_fma(pj, q4_f16_to_f32(row16[d]), acc[d] * alpha);
            }
        } else if (row_u8 != nullptr) {
            for (int32_t d = it.tid(); d < a.D; d += NT) {
                acc[d] = q4_fma(pj, decode_ckv_u8(row_u8, d), acc[d] * alpha);
            }
        } else {
            for (int32_t d = it.tid(); d < a.D; d += NT) {
                acc[d] = q4_fma(pj, row[d], acc[d] * alpha);
            }
        }
        q4_sync(it);
    }

    if (a.w != nullptr) {
        const float sv    = a.w[h];
        const float m_new = (sv > m_run) ? sv : m_run;
        const float alpha = (l_run > 0.0f) ? q4x_expf(m_run - m_new) : 0.0f;
        const float ps    = q4x_expf(sv - m_new);
        l_run             = l_run * alpha + ps;
        m_run             = m_new;
        for (int32_t d = it.tid(); d < a.D; d += NT) {
            acc[d] *= alpha;
        }
        q4_sync(it);
    }

    const float   inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    float * const dst   = a.out + ((size_t) t * (size_t) a.H + (size_t) h) * (size_t) a.D;
    for (int32_t d = it.tid(); d < a.D; d += NT) {
        dst[d] = acc[d] * inv_l;
    }
}

// -----------------------------------------------------------------------------
// 12b. H42c3 Tensor-Core Batched Sparse+Window MLA Prompt Attention (16 heads x 16 keys)
//      Shares every KV row load across 16 heads (16x less KV bandwidth) and runs
//      WMMA 16x16x16 FP16->FP32 Tensor Cores for both Q*K^T and P*V (0B spills).
// -----------------------------------------------------------------------------

template <int D_FIXED>
Q4_HD size_t q4a_ds4_attn_tc_lds() {
    constexpr size_t stride_all = (size_t) D_FIXED + 8u;
    size_t b = 0;
    // Both CUDA (sm_80+ dual-BF16 register Q and sm_70 WMMA register Q) and HIP cache Q in registers -> no s_q SMEM!
    b = (b + 31u) & ~(size_t) 31u; b += 16u * stride_all * sizeof(uint16_t);     // s_kv (BF16 on sm_80+, FP16 on sm_70/HIP)
    b = (b + 31u) & ~(size_t) 31u; b += 8u * 256u * sizeof(float);               // s_s
    b = (b + 31u) & ~(size_t) 31u; b += 256u * sizeof(float);                    // s_p_f32 (sm_80+) or s_p[16*24] FP16 (sm_70/HIP)
    b = (b + 31u) & ~(size_t) 31u; b += 20u * sizeof(int32_t);                   // s_kidx[16] + s_any
    b = (b + 31u) & ~(size_t) 31u; b += 4u * 16u * sizeof(float);                // s_m, s_l, s_alpha, s_qs
    return b + 32u;
}

template <int D_FIXED>
Q4_HD size_t q4a_ds4_attn_tc_g4_lds() {
    constexpr size_t stride_all = (size_t) D_FIXED + 8u;
    size_t b = 0;
    b = (b + 31u) & ~(size_t) 31u; b += 16u * stride_all * sizeof(uint16_t);     // shared s_kv across G=4 head groups (PAD=8)
    b = (b + 31u) & ~(size_t) 31u; b += 16u * 256u * sizeof(float);              // s_s (4 groups x 4 waves x 256)
    b = (b + 31u) & ~(size_t) 31u; b += 64u * 24u * sizeof(uint16_t);            // s_p (64 heads x 24 halfs)
    b = (b + 31u) & ~(size_t) 31u; b += 20u * sizeof(int32_t);                   // s_kidx[16] + s_any
    b = (b + 31u) & ~(size_t) 31u; b += 4u * 64u * sizeof(float);                // s_m, s_l, s_alpha, s_qs (64 heads)
    return b + 32u;
}

template <class T>
Q4_DEV T * q4ds4_lds_take32(unsigned char *& p, size_t n) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    T * r = reinterpret_cast<T *>(p);
    p += (n * sizeof(T) + 31u) & ~(size_t) 31u;
    return r;
#else
    uintptr_t a = (uintptr_t) p;
    a           = (a + 31u) & ~(uintptr_t) 31u;
    T * r       = reinterpret_cast<T *>(a);
    p           = reinterpret_cast<unsigned char *>(a) + ((n * sizeof(T) + 31u) & ~(size_t) 31u);
    return r;
#endif
}

template <int NT, int D_FIXED>
Q4_DEV void q4k_ds4_sparse_attn_tc_body(const q4_item & it, unsigned char * lds, const q4a_ds4 a) {
    static_assert(NT == 256, "q4k_ds4_sparse_attn_tc_body: NT must be 256");
    static_assert(D_FIXED == 128 || D_FIXED == 256 || D_FIXED == 512 || D_FIXED == 576,
                  "q4k_ds4_sparse_attn_tc_body: D_FIXED must be 128, 256, 512, or 576");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // Ampere+ sm_80+ native mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 + ldmatrix.x4 / x4.trans
    // Dual-BF16 split on Q and P (~16-bit mantissa accuracy), register-resident acc (ZERO SMEM o_frag bounce!).
    constexpr int TOT_DTILES   = D_FIXED / 16;
    constexpr int BASE_DTILES  = TOT_DTILES / 8;
    constexpr int REM_WARPS    = TOT_DTILES % 8;
    constexpr int MAX_W_DTILES = BASE_DTILES + (REM_WARPS > 0 ? 1 : 0);
    constexpr int STRIDE_ALL   = D_FIXED + 8;

    const int32_t h0 = it.bx() * 16;
    const int32_t t  = it.by();
    if (h0 >= a.H || t >= a.T) return;

    unsigned char * p_lds = lds;
    uint16_t * s_kv    = q4ds4_lds_take32<uint16_t>(p_lds, (size_t) 16 * STRIDE_ALL);
    float *    s_s     = q4ds4_lds_take32<float>(p_lds, (size_t) 8 * 256);
    float *    s_p     = q4ds4_lds_take32<float>(p_lds, 256u);
    int32_t *  s_kidx  = q4ds4_lds_take32<int32_t>(p_lds, 20u);
    int32_t *  s_any   = s_kidx + 16;
    float *    s_ml    = q4ds4_lds_take32<float>(p_lds, 64u);
    float *    s_m     = s_ml;
    float *    s_l     = s_ml + 16;
    float *    s_alpha = s_ml + 32;

    const int tid      = it.tid();
    const int w        = tid >> 5;
    const int lane     = tid & 31;
    const int g        = lane >> 2;
    const int c2       = (lane & 3) * 2;
    const int w_dtiles = BASE_DTILES + ((w < REM_WARPS) ? 1 : 0);
    const int w_tile0  = w * BASE_DTILES + ((w < REM_WARPS) ? w : REM_WARPS);
    const int d_base   = w_tile0 * 16;
    const int d_len    = w_dtiles * 16;

    if (tid < 16) {
        s_m[tid]     = q4_neg_inf();
        s_l[tid]     = 0.0f;
        s_alpha[tid] = 0.0f;
    }

    // 1. Register-cache Q[16 x d_len] as dual-BF16 (hi + lo residual -> ~16-bit precision, zero s_q SMEM).
    uint32_t qa[MAX_W_DTILES][4];
    uint32_t qb[MAX_W_DTILES][4];
    {
        const int           gh0 = h0 + g;
        const int           gh1 = h0 + g + 8;
        const float * const q0  = (gh0 < a.H) ? (a.x + ((size_t) t * (size_t) a.H + (size_t) gh0) * (size_t) D_FIXED + (size_t) d_base) : nullptr;
        const float * const q1  = (gh1 < a.H) ? (a.x + ((size_t) t * (size_t) a.H + (size_t) gh1) * (size_t) D_FIXED + (size_t) d_base) : nullptr;
        for (int q = 0; q < w_dtiles; ++q) {
            const int d0 = q * 16 + c2;
            const int d8 = d0 + 8;
            q4ds4_split_bf16x2(q0 ? q0[d0] : 0.0f, q0 ? q0[d0 + 1] : 0.0f, qa[q][0], qb[q][0]);
            q4ds4_split_bf16x2(q1 ? q1[d0] : 0.0f, q1 ? q1[d0 + 1] : 0.0f, qa[q][1], qb[q][1]);
            q4ds4_split_bf16x2(q0 ? q0[d8] : 0.0f, q0 ? q0[d8 + 1] : 0.0f, qa[q][2], qb[q][2]);
            q4ds4_split_bf16x2(q1 ? q1[d8] : 0.0f, q1 ? q1[d8 + 1] : 0.0f, qa[q][3], qb[q][3]);
        }
    }

    float acc[MAX_W_DTILES * 2][4];
    Q4_UNROLL
    for (int nt = 0; nt < MAX_W_DTILES * 2; ++nt) {
        acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
    }

    const float   scale = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) D_FIXED));
    const int32_t pos0  = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t first = ((a.win - pos0) > (t + 1)) ? (a.win - pos0) : (t + 1);
    const int32_t n_win = a.win + t - first + 1;
    const int32_t clen  = (a.ratio > 0) ? ((pos0 + t + 1) / a.ratio) : 0;
    const int32_t n_sel = (a.ratio > 0 && a.x3 != nullptr && a.sel_in != nullptr)
                              ? ((a.top_k < clen) ? a.top_k : clen)
                              : 0;
    const int32_t total = n_win + n_sel;

    const uint16_t * const ckv16       = (a.kv_fmt == 1 && a.x3 != nullptr) ? reinterpret_cast<const uint16_t *>(a.x3) : nullptr;
    const uint8_t * const  ckv8        = (a.kv_fmt == 3 && a.x3 != nullptr) ? reinterpret_cast<const uint8_t *>(a.x3) : nullptr;
    const uint8_t * const  ckv4        = (a.kv_fmt == 4 && a.x3 != nullptr) ? reinterpret_cast<const uint8_t *>(a.x3) : nullptr;
    const int32_t          mla_lat     = (a.rd > 0 && a.rd < D_FIXED) ? (D_FIXED - a.rd) : D_FIXED;
    const size_t           q8_rb       = (ckv8 != nullptr) ? q4ds4_idx_i8_stride(D_FIXED) : 0u;
    const size_t           fp4_rb      = (ckv4 != nullptr) ? q4ds4_mla_fp4_row_bytes(D_FIXED, a.rd) : 0u;
    const size_t           mla_kpe_off = (size_t) (mla_lat >> 4) * 9u;

    const uint16_t * const kb = s_kv + ((lane & 7) + ((lane >> 4) << 3)) * STRIDE_ALL + d_base + ((lane >> 3) & 1) * 8;
    const uint16_t * const vb = s_kv + (lane & 15) * STRIDE_ALL + d_base + (lane >> 4) * 8;

    q4_sync(it);

    for (int32_t j0 = 0; j0 < total; j0 += 16) {
        if (tid < 32) {
            int32_t ridx = -1;
            if (tid < 16) {
                const int32_t j = j0 + tid;
                if (j < n_win) {
                    ridx = first + j;
                } else if (j < total) {
                    const int32_t sel_slot = j - n_win;
                    if (sel_slot >= 0 && a.topk_stride > 0 && sel_slot < a.topk_stride) {
                        const int32_t idx     = a.sel_in[(size_t) t * (size_t) a.topk_stride + (size_t) sel_slot];
                        const int64_t row_i64 = (a.sel_packed != 0)
                                                    ? ((int64_t) t * (int64_t) a.topk_stride + (int64_t) sel_slot)
                                                    : (int64_t) idx;
                        if (idx >= 0 && idx < clen && row_i64 >= 0 && row_i64 < (int64_t) a.kv_cap) {
                            ridx = (int32_t) row_i64;
                        }
                    }
                }
                s_kidx[tid] = ridx;
            }
            const int any = (int) q4_sum16(it, (tid < 16 && ridx >= 0) ? 1.0f : 0.0f);
            if (tid == 0) s_any[0] = any;
        }
        q4_sync(it);
        if (s_any[0] == 0) {
            q4_sync(it);
            continue;
        }

        // 2. Stage 16 shared KV rows into s_kv as BF16.
        for (int i = lane; i < 16 * d_len; i += 32) {
            const int     rk   = i / d_len;
            const int     dc   = i % d_len;
            const int     dg   = d_base + dc;
            const int32_t ridx = s_kidx[rk];
            float         fv   = 0.0f;
            if (ridx >= 0) {
                const int32_t j = j0 + rk;
                if (j < n_win) {
                    fv = a.x2[(size_t) ridx * (size_t) D_FIXED + (size_t) dg];
                } else if (ckv16 != nullptr) {
                    fv = q4_f16_to_f32(ckv16[(size_t) ridx * (size_t) D_FIXED + (size_t) dg]);
                } else if (ckv8 != nullptr) {
                    const uint8_t * const row8 = ckv8 + (size_t) ridx * q8_rb;
                    const uint16_t        sf16 = (uint16_t) row8[D_FIXED] | ((uint16_t) row8[D_FIXED + 1] << 8);
                    fv                         = (float) (int) (int8_t) row8[dg] * q4_f16_to_f32(sf16);
                } else if (ckv4 != nullptr) {
                    const uint8_t * const row4 = ckv4 + (size_t) ridx * fp4_rb;
                    if (dg < mla_lat) {
                        const uint8_t * const b   = row4 + (size_t) (dg >> 4) * 9u;
                        const uint32_t        sub = (uint32_t) (dg & 15);
                        const uint8_t         by  = b[1u + (sub >> 1)];
                        const uint8_t         nib = (sub & 1u) ? (uint8_t) (by >> 4) : (uint8_t) (by & 0x0fu);
                        fv                        = q4w_fp4_to_f32(nib) * q4w_e4m3_to_f32(b[0]);
                    } else {
                        const uint8_t * const kp = row4 + mla_kpe_off + (size_t) (dg - mla_lat) * 2u;
                        fv                       = q4_f16_to_f32((uint16_t) kp[0] | ((uint16_t) kp[1] << 8));
                    }
                } else {
                    fv = a.x3[(size_t) ridx * (size_t) D_FIXED + (size_t) dg];
                }
            }
            s_kv[(size_t) rk * (size_t) STRIDE_ALL + (size_t) dg] = q4ds4_f32_to_bf16_rn(q4ds4_is_finite(fv) ? fv : 0.0f);
        }
        __syncwarp();

        // 3. Q * K^T via m16n8k16 BF16 dual-split + ldmatrix.x4.
        float s[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        for (int q = 0; q < w_dtiles; ++q) {
            uint32_t b0, b1, b2, b3;
            q4ds4_s80_ldsm_x4(b0, b1, b2, b3, kb + q * 16);
            q4ds4_s80_mma_bf16(s[0], qa[q], b0, b1);
            q4ds4_s80_mma_bf16(s[0], qb[q], b0, b1);
            q4ds4_s80_mma_bf16(s[1], qa[q], b2, b3);
            q4ds4_s80_mma_bf16(s[1], qb[q], b2, b3);
        }
        float * const ws_dst = s_s + (size_t) w * 256u;
        Q4_UNROLL
        for (int nt = 0; nt < 2; ++nt) {
            const int r0               = nt * 8 + c2;
            ws_dst[g * 16 + r0]        = s[nt][0];
            ws_dst[g * 16 + r0 + 1]    = s[nt][1];
            ws_dst[(g + 8) * 16 + r0]  = s[nt][2];
            ws_dst[(g + 8) * 16 + r0 + 1] = s[nt][3];
        }
        q4_sync(it);

        // 4. Online FP32 softmax with explicit valid-key tracking (no -1e30f sentinel suppression).
        {
            const int   rh  = tid >> 4;
            const int   rk  = tid & 15;
            const float dot = s_s[0 * 256 + tid] + s_s[1 * 256 + tid] +
                              s_s[2 * 256 + tid] + s_s[3 * 256 + tid] +
                              s_s[4 * 256 + tid] + s_s[5 * 256 + tid] +
                              s_s[6 * 256 + tid] + s_s[7 * 256 + tid];
            const float sc_raw  = dot * scale;
            const bool  valid_k = (s_kidx[rk] >= 0) && (h0 + rh < a.H) && q4ds4_is_finite(sc_raw);
            const float sc      = valid_k ? sc_raw : q4_neg_inf();

            float blk_max = sc;
            Q4_UNROLL
            for (int o = 8; o > 0; o >>= 1) blk_max = q4_max(blk_max, __shfl_xor_sync(0xffffffffu, blk_max, o));
            int blk_vcnt = valid_k ? 1 : 0;
            Q4_UNROLL
            for (int o = 8; o > 0; o >>= 1) blk_vcnt += __shfl_xor_sync(0xffffffffu, blk_vcnt, o);
            const bool  blk_has_valid = (blk_vcnt > 0);
            const float m_old         = s_m[rh];
            const bool  prev_valid    = (s_l[rh] > 0.0f);
            const float m_new = blk_has_valid ? (prev_valid ? q4_max(m_old, blk_max) : blk_max) : m_old;
            const float p_val = (valid_k && blk_has_valid) ? q4x_expf(sc - m_new) : 0.0f;
            float       blk_l = p_val;
            Q4_UNROLL
            for (int o = 8; o > 0; o >>= 1) blk_l += __shfl_xor_sync(0xffffffffu, blk_l, o);
            s_p[tid] = p_val;
            __syncwarp();
            if (rk == 0) {
                const float alpha = blk_has_valid ? (prev_valid ? q4x_expf(m_old - m_new) : 0.0f)
                                                  : (prev_valid ? 1.0f : 0.0f);
                s_alpha[rh] = alpha;
                s_l[rh]     = s_l[rh] * alpha + blk_l;
                s_m[rh]     = m_new;
            }
        }
        q4_sync(it);

        // 5. P * V via m16n8k16 BF16 dual-split + ldmatrix.x4.trans directly into register acc (ZERO SMEM bounce!).
        uint32_t pa[4], pb[4];
        q4ds4_split_bf16x2(s_p[g * 16 + c2], s_p[g * 16 + c2 + 1], pa[0], pb[0]);
        q4ds4_split_bf16x2(s_p[(g + 8) * 16 + c2], s_p[(g + 8) * 16 + c2 + 1], pa[1], pb[1]);
        q4ds4_split_bf16x2(s_p[g * 16 + c2 + 8], s_p[g * 16 + c2 + 9], pa[2], pb[2]);
        q4ds4_split_bf16x2(s_p[(g + 8) * 16 + c2 + 8], s_p[(g + 8) * 16 + c2 + 9], pa[3], pb[3]);
        const float ts0 = s_alpha[g], ts1 = s_alpha[g + 8];
        for (int q = 0; q < w_dtiles; ++q) {
            uint32_t b0, b1, b2, b3;
            q4ds4_s80_ldsm_x4_t(b0, b1, b2, b3, vb + q * 16);
            float * const a0 = acc[2 * q];
            float * const a1 = acc[2 * q + 1];
            a0[0] *= ts0; a0[1] *= ts0; a0[2] *= ts1; a0[3] *= ts1;
            a1[0] *= ts0; a1[1] *= ts0; a1[2] *= ts1; a1[3] *= ts1;
            q4ds4_s80_mma_bf16(a0, pa, b0, b1);
            q4ds4_s80_mma_bf16(a0, pb, b0, b1);
            q4ds4_s80_mma_bf16(a1, pa, b2, b3);
            q4ds4_s80_mma_bf16(a1, pb, b2, b3);
        }
        q4_sync(it);
    }

    // 6. Optional attention sink contribution folded into final scale.
    if (tid < 16) {
        if (a.w != nullptr && h0 + tid < a.H) {
            const float sv    = a.w[h0 + tid];
            const float m_old = s_m[tid];
            const bool  prev  = (s_l[tid] > 0.0f);
            const float m_new = prev ? q4_max(sv, m_old) : sv;
            const float alpha = prev ? q4x_expf(m_old - m_new) : 0.0f;
            const float ps    = q4x_expf(sv - m_new);
            s_alpha[tid]      = alpha;
            s_l[tid]          = s_l[tid] * alpha + ps;
        } else {
            s_alpha[tid] = 1.0f;
        }
    }
    q4_sync(it);

    const int32_t gh0 = h0 + g;
    const int32_t gh1 = h0 + g + 8;
    if (gh0 < a.H) {
        const float   inv0 = (s_l[g] > 0.0f) ? (s_alpha[g] / s_l[g]) : 0.0f;
        float * const dst0 = a.out + ((size_t) t * (size_t) a.H + (size_t) gh0) * (size_t) D_FIXED + (size_t) d_base;
        for (int q = 0; q < w_dtiles; ++q) {
            dst0[q * 16 + c2 + 0] = acc[2 * q][0] * inv0;
            dst0[q * 16 + c2 + 1] = acc[2 * q][1] * inv0;
            dst0[q * 16 + 8 + c2 + 0] = acc[2 * q + 1][0] * inv0;
            dst0[q * 16 + 8 + c2 + 1] = acc[2 * q + 1][1] * inv0;
        }
    }
    if (gh1 < a.H) {
        const float   inv1 = (s_l[g + 8] > 0.0f) ? (s_alpha[g + 8] / s_l[g + 8]) : 0.0f;
        float * const dst1 = a.out + ((size_t) t * (size_t) a.H + (size_t) gh1) * (size_t) D_FIXED + (size_t) d_base;
        for (int q = 0; q < w_dtiles; ++q) {
            dst1[q * 16 + c2 + 0] = acc[2 * q][2] * inv1;
            dst1[q * 16 + c2 + 1] = acc[2 * q][3] * inv1;
            dst1[q * 16 + 8 + c2 + 0] = acc[2 * q + 1][2] * inv1;
            dst1[q * 16 + 8 + c2 + 1] = acc[2 * q + 1][3] * inv1;
        }
    }
#elif defined(Q4_GPU_CUDA) && !defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    // Volta sm_70 one-pass m8n8k4 P*V (ZERO SMEM o_frag bounce, register-cached Q fragments, power-of-2 Q scale).
    namespace wm = nvcuda::wmma;
    constexpr int TOT_DTILES   = D_FIXED / 16;
    constexpr int BASE_DTILES  = TOT_DTILES / 8;
    constexpr int REM_WARPS    = TOT_DTILES % 8;
    constexpr int MAX_W_DTILES = BASE_DTILES + (REM_WARPS > 0 ? 1 : 0);
    constexpr int STRIDE_ALL   = D_FIXED + 8;

    const int32_t h0 = it.bx() * 16;
    const int32_t t  = it.by();
    if (h0 >= a.H || t >= a.T) return;

    unsigned char * p_lds = lds;
    uint16_t * s_kv    = q4ds4_lds_take32<uint16_t>(p_lds, (size_t) 16 * STRIDE_ALL);
    float *    s_s     = q4ds4_lds_take32<float>(p_lds, (size_t) 8 * 256);
    uint16_t * s_p     = q4ds4_lds_take32<uint16_t>(p_lds, 256u * 2u);  // >= 16 * 24 uint16_t
    int32_t *  s_kidx  = q4ds4_lds_take32<int32_t>(p_lds, 20u);
    int32_t *  s_any   = s_kidx + 16;
    float *    s_ml    = q4ds4_lds_take32<float>(p_lds, 64u);
    float *    s_m     = s_ml;
    float *    s_l     = s_ml + 16;
    float *    s_alpha = s_ml + 32;
    float *    s_qs    = s_ml + 48;

    const int tid      = it.tid();
    const int w        = tid >> 5;
    const int lane     = tid & 31;
    const int w_dtiles = BASE_DTILES + ((w < REM_WARPS) ? 1 : 0);
    const int w_tile0  = w * BASE_DTILES + ((w < REM_WARPS) ? w : REM_WARPS);
    const int d_base   = w_tile0 * 16;
    const int d_len    = w_dtiles * 16;

    auto clamp_f16 = [](float v) -> uint16_t {
        if (!q4ds4_is_finite(v)) return 0u;
        if (v > 65504.0f) v = 65504.0f;
        if (v < -65504.0f) v = -65504.0f;
        return q4_f32_to_f16(v);
    };

    // 1. Per-head power-of-2 Q scaling (2 heads/warp -> zero FP16 overflow/underflow).
    Q4_UNROLL
    for (int hh = 0; hh < 2; ++hh) {
        const int rh = w * 2 + hh;
        const int gh = h0 + rh;
        float     am = 0.0f;
        if (gh < a.H) {
            const float * const qr = a.x + ((size_t) t * (size_t) a.H + (size_t) gh) * (size_t) D_FIXED;
            for (int c = lane; c < D_FIXED; c += 32) {
                const float av = q4_fabsf(qr[c]);
                if (av > am) am = av;
            }
        }
        Q4_UNROLL
        for (int o = 16; o > 0; o >>= 1) am = q4_max(am, __shfl_xor_sync(0xffffffffu, am, o));
        if (lane == 0) {
            float fwd = 1.0f, inv = 1.0f;
            q4ds4_pow2_scale(am, 12, fwd, inv);
            s_alpha[rh] = fwd;
            s_qs[rh]    = inv;
            s_m[rh]     = q4_neg_inf();
            s_l[rh]     = 0.0f;
        }
    }
    q4_sync(it);

    // 2. Stage Q[16 x d_len] temporarily into s_kv, load into register WMMA fragments, then reuse s_kv for KV tiles!
    for (int i = lane; i < 16 * d_len; i += 32) {
        const int   rh   = i / d_len;
        const int   dc   = i % d_len;
        const int   gh   = h0 + rh;
        const float qfwd = s_alpha[rh];
        const float v    = (gh < a.H)
                               ? (a.x[((size_t) t * (size_t) a.H + (size_t) gh) * (size_t) D_FIXED + (size_t) (d_base + dc)] * qfwd)
                               : 0.0f;
        s_kv[(size_t) rh * (size_t) STRIDE_ALL + (size_t) (d_base + dc)] = clamp_f16(v);
    }
    __syncwarp();
    wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> q_frag[MAX_W_DTILES];
    for (int q = 0; q < w_dtiles; ++q) {
        wm::load_matrix_sync(q_frag[q], reinterpret_cast<const __half *>(s_kv + d_base + q * 16), STRIDE_ALL);
    }
    q4_sync(it);
    if (tid < 16) s_alpha[tid] = 0.0f;

    float o_reg[MAX_W_DTILES][8];
    Q4_UNROLL
    for (int q = 0; q < MAX_W_DTILES; ++q) {
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) o_reg[q][k] = 0.0f;
    }

    const float   scale = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) D_FIXED));
    const int32_t pos0  = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t first = ((a.win - pos0) > (t + 1)) ? (a.win - pos0) : (t + 1);
    const int32_t n_win = a.win + t - first + 1;
    const int32_t clen  = (a.ratio > 0) ? ((pos0 + t + 1) / a.ratio) : 0;
    const int32_t n_sel = (a.ratio > 0 && a.x3 != nullptr && a.sel_in != nullptr)
                              ? ((a.top_k < clen) ? a.top_k : clen)
                              : 0;
    const int32_t total = n_win + n_sel;

    const uint16_t * const ckv16       = (a.kv_fmt == 1 && a.x3 != nullptr) ? reinterpret_cast<const uint16_t *>(a.x3) : nullptr;
    const uint8_t * const  ckv8        = (a.kv_fmt == 3 && a.x3 != nullptr) ? reinterpret_cast<const uint8_t *>(a.x3) : nullptr;
    const uint8_t * const  ckv4        = (a.kv_fmt == 4 && a.x3 != nullptr) ? reinterpret_cast<const uint8_t *>(a.x3) : nullptr;
    const int32_t          mla_lat     = (a.rd > 0 && a.rd < D_FIXED) ? (D_FIXED - a.rd) : D_FIXED;
    const size_t           q8_rb       = (ckv8 != nullptr) ? q4ds4_idx_i8_stride(D_FIXED) : 0u;
    const size_t           fp4_rb      = (ckv4 != nullptr) ? q4ds4_mla_fp4_row_bytes(D_FIXED, a.rd) : 0u;
    const size_t           mla_kpe_off = (size_t) (mla_lat >> 4) * 9u;

    const int a_row = (lane & 3) + ((lane & 16) ? 4 : 0) + ((lane & 4) ? 8 : 0);
    const int b_k   = lane & 3;
    const int b_col = ((lane & 16) ? 4 : 0) + ((lane & 8) ? 8 : 0);
    const int d_r   = (lane & 1) + ((lane & 16) ? 4 : 0) + ((lane & 4) ? 8 : 0);
    const int d_c   = ((lane & 2) ? 2 : 0) + ((lane & 8) ? 8 : 0);

    q4_sync(it);

    for (int32_t j0 = 0; j0 < total; j0 += 16) {
        if (tid < 32) {
            int32_t ridx = -1;
            if (tid < 16) {
                const int32_t j = j0 + tid;
                if (j < n_win) {
                    ridx = first + j;
                } else if (j < total) {
                    const int32_t sel_slot = j - n_win;
                    if (sel_slot >= 0 && a.topk_stride > 0 && sel_slot < a.topk_stride) {
                        const int32_t idx     = a.sel_in[(size_t) t * (size_t) a.topk_stride + (size_t) sel_slot];
                        const int64_t row_i64 = (a.sel_packed != 0)
                                                    ? ((int64_t) t * (int64_t) a.topk_stride + (int64_t) sel_slot)
                                                    : (int64_t) idx;
                        if (idx >= 0 && idx < clen && row_i64 >= 0 && row_i64 < (int64_t) a.kv_cap) {
                            ridx = (int32_t) row_i64;
                        }
                    }
                }
                s_kidx[tid] = ridx;
            }
            const int any = (int) q4_sum16(it, (tid < 16 && ridx >= 0) ? 1.0f : 0.0f);
            if (tid == 0) s_any[0] = any;
        }
        q4_sync(it);
        if (s_any[0] == 0) {
            q4_sync(it);
            continue;
        }

        for (int i = lane; i < 16 * d_len; i += 32) {
            const int     rk   = i / d_len;
            const int     dc   = i % d_len;
            const int     dg   = d_base + dc;
            const int32_t ridx = s_kidx[rk];
            uint16_t      hv   = 0u;
            if (ridx >= 0) {
                const int32_t j = j0 + rk;
                if (j < n_win) {
                    hv = clamp_f16(a.x2[(size_t) ridx * (size_t) D_FIXED + (size_t) dg]);
                } else if (ckv16 != nullptr) {
                    const uint16_t raw = ckv16[(size_t) ridx * (size_t) D_FIXED + (size_t) dg];
                    const uint16_t ab  = raw & 0x7fffu;
                    hv                 = (ab >= 0x7c00u) ? ((ab == 0x7c00u) ? (uint16_t) ((raw & 0x8000u) | 0x7bffu) : 0u) : raw;
                } else if (ckv8 != nullptr) {
                    const uint8_t * const row8 = ckv8 + (size_t) ridx * q8_rb;
                    const uint16_t        sf16 = (uint16_t) row8[D_FIXED] | ((uint16_t) row8[D_FIXED + 1] << 8);
                    hv                         = clamp_f16((float) (int) (int8_t) row8[dg] * q4_f16_to_f32(sf16));
                } else if (ckv4 != nullptr) {
                    const uint8_t * const row4 = ckv4 + (size_t) ridx * fp4_rb;
                    if (dg < mla_lat) {
                        const uint8_t * const b   = row4 + (size_t) (dg >> 4) * 9u;
                        const uint32_t        sub = (uint32_t) (dg & 15);
                        const uint8_t         by  = b[1u + (sub >> 1)];
                        const uint8_t         nib = (sub & 1u) ? (uint8_t) (by >> 4) : (uint8_t) (by & 0x0fu);
                        hv                        = clamp_f16(q4w_fp4_to_f32(nib) * q4w_e4m3_to_f32(b[0]));
                    } else {
                        const uint8_t * const kp = row4 + mla_kpe_off + (size_t) (dg - mla_lat) * 2u;
                        hv                       = (uint16_t) kp[0] | ((uint16_t) kp[1] << 8);
                    }
                } else {
                    hv = clamp_f16(a.x3[(size_t) ridx * (size_t) D_FIXED + (size_t) dg]);
                }
            }
            s_kv[(size_t) rk * (size_t) STRIDE_ALL + (size_t) dg] = hv;
        }
        __syncwarp();

        wm::fragment<wm::accumulator, 16, 16, 16, float> s_frag;
        wm::fill_fragment(s_frag, 0.0f);
        for (int q = 0; q < w_dtiles; ++q) {
            wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> k_frag;
            wm::load_matrix_sync(k_frag, reinterpret_cast<const __half *>(s_kv + d_base + q * 16), STRIDE_ALL);
            wm::mma_sync(s_frag, q_frag[q], k_frag, s_frag);
        }
        wm::store_matrix_sync(s_s + (size_t) w * 256u, s_frag, 16, wm::mem_row_major);
        q4_sync(it);

        {
            const int   rh  = tid >> 4;
            const int   rk  = tid & 15;
            const float dot = s_s[0 * 256 + tid] + s_s[1 * 256 + tid] +
                              s_s[2 * 256 + tid] + s_s[3 * 256 + tid] +
                              s_s[4 * 256 + tid] + s_s[5 * 256 + tid] +
                              s_s[6 * 256 + tid] + s_s[7 * 256 + tid];
            const float sc_raw  = dot * (scale * s_qs[rh]);
            const bool  valid_k = (s_kidx[rk] >= 0) && (h0 + rh < a.H) && q4ds4_is_finite(sc_raw);
            const float sc      = valid_k ? sc_raw : q4_neg_inf();

            float blk_max = sc;
            Q4_UNROLL
            for (int o = 8; o > 0; o >>= 1) blk_max = q4_max(blk_max, __shfl_xor_sync(0xffffffffu, blk_max, o));
            int blk_vcnt = valid_k ? 1 : 0;
            Q4_UNROLL
            for (int o = 8; o > 0; o >>= 1) blk_vcnt += __shfl_xor_sync(0xffffffffu, blk_vcnt, o);
            const bool  blk_has_valid = (blk_vcnt > 0);
            const float m_old         = s_m[rh];
            const bool  prev_valid    = (s_l[rh] > 0.0f);
            const float m_new         = blk_has_valid ? (prev_valid ? q4_max(m_old, blk_max) : blk_max) : m_old;
            const float p_val         = (valid_k && blk_has_valid) ? q4x_expf(sc - m_new) : 0.0f;
            const float blk_l         = q4_sum16(it, p_val);
            s_p[rh * 24 + rk]         = q4_f32_to_f16(p_val);
            __syncwarp(0xffffffffu);
            if (rk == 0) {
                const float alpha = blk_has_valid ? (prev_valid ? q4x_expf(m_old - m_new) : 0.0f)
                                                  : (prev_valid ? 1.0f : 0.0f);
                s_alpha[rh] = alpha;
                s_l[rh]     = s_l[rh] * alpha + blk_l;
                s_m[rh]     = m_new;
            }
        }
        q4_sync(it);

        // One-pass P * V via mma.sync.aligned.m8n8k4.row.row keeping o_reg in registers (ZERO SMEM o_frag bounce!).
        const float         alpha0 = s_alpha[d_r];
        const float         alpha2 = s_alpha[d_r + 2];
        const uint2 * const pp     = reinterpret_cast<const uint2 *>(s_p + a_row * 24);
        const uint2         p0 = pp[0], p1 = pp[1], p2 = pp[2], p3 = pp[3];
        for (int q = 0; q < w_dtiles; ++q) {
            o_reg[q][0] *= alpha0; o_reg[q][1] *= alpha0; o_reg[q][4] *= alpha0; o_reg[q][5] *= alpha0;
            o_reg[q][2] *= alpha2; o_reg[q][3] *= alpha2; o_reg[q][6] *= alpha2; o_reg[q][7] *= alpha2;
            const uint16_t * const vb = s_kv + d_base + q * 16 + b_col;
            const uint2 v0 = *reinterpret_cast<const uint2 *>(vb + (size_t) (0 + b_k) * (size_t) STRIDE_ALL);
            const uint2 v1 = *reinterpret_cast<const uint2 *>(vb + (size_t) (4 + b_k) * (size_t) STRIDE_ALL);
            const uint2 v2 = *reinterpret_cast<const uint2 *>(vb + (size_t) (8 + b_k) * (size_t) STRIDE_ALL);
            const uint2 v3 = *reinterpret_cast<const uint2 *>(vb + (size_t) (12 + b_k) * (size_t) STRIDE_ALL);
            q4ds4_v70_mma884_rr(o_reg[q], p0.x, p0.y, v0.x, v0.y);
            q4ds4_v70_mma884_rr(o_reg[q], p1.x, p1.y, v1.x, v1.y);
            q4ds4_v70_mma884_rr(o_reg[q], p2.x, p2.y, v2.x, v2.y);
            q4ds4_v70_mma884_rr(o_reg[q], p3.x, p3.y, v3.x, v3.y);
        }
        q4_sync(it);
    }

    if (tid < 16) {
        if (a.w != nullptr && h0 + tid < a.H) {
            const float sv    = a.w[h0 + tid];
            const float m_old = s_m[tid];
            const bool  prev  = (s_l[tid] > 0.0f);
            const float m_new = prev ? q4_max(sv, m_old) : sv;
            const float alpha = prev ? q4x_expf(m_old - m_new) : 0.0f;
            const float ps    = q4x_expf(sv - m_new);
            s_alpha[tid]      = alpha;
            s_l[tid]          = s_l[tid] * alpha + ps;
        } else {
            s_alpha[tid] = 1.0f;
        }
    }
    q4_sync(it);

    const int32_t gh0 = h0 + d_r;
    const int32_t gh2 = h0 + d_r + 2;
    if (gh0 < a.H) {
        const float   inv0 = (s_l[d_r] > 0.0f) ? (s_alpha[d_r] / s_l[d_r]) : 0.0f;
        float * const dst0 = a.out + ((size_t) t * (size_t) a.H + (size_t) gh0) * (size_t) D_FIXED + (size_t) d_base;
        for (int q = 0; q < w_dtiles; ++q) {
            const int c = q * 16 + d_c;
            dst0[c + 0] = o_reg[q][0] * inv0; dst0[c + 1] = o_reg[q][1] * inv0;
            dst0[c + 4] = o_reg[q][4] * inv0; dst0[c + 5] = o_reg[q][5] * inv0;
        }
    }
    if (gh2 < a.H) {
        const float   inv2 = (s_l[d_r + 2] > 0.0f) ? (s_alpha[d_r + 2] / s_l[d_r + 2]) : 0.0f;
        float * const dst2 = a.out + ((size_t) t * (size_t) a.H + (size_t) gh2) * (size_t) D_FIXED + (size_t) d_base;
        for (int q = 0; q < w_dtiles; ++q) {
            const int c = q * 16 + d_c;
            dst2[c + 0] = o_reg[q][2] * inv2; dst2[c + 1] = o_reg[q][3] * inv2;
            dst2[c + 4] = o_reg[q][6] * inv2; dst2[c + 5] = o_reg[q][7] * inv2;
        }
    }
#elif defined(Q4_MMA_AMD_WMMA)
    constexpr int TOT_DTILES   = D_FIXED / 16;
    constexpr int BASE_DTILES  = TOT_DTILES / 8;
    constexpr int REM_WARPS    = TOT_DTILES % 8;
    constexpr int MAX_W_DTILES = BASE_DTILES + (REM_WARPS > 0 ? 1 : 0);
    constexpr int STRIDE_ALL   = D_FIXED + 8;

    const int32_t h0 = it.bx() * 16;
    const int32_t t  = it.by();
    if (h0 >= a.H || t >= a.T) return;

    unsigned char * p_lds = lds;
    uint16_t * s_kv    = q4ds4_lds_take32<uint16_t>(p_lds, (size_t) 16 * STRIDE_ALL);
    float *    s_s     = q4ds4_lds_take32<float>(p_lds, (size_t) 8 * 256);
    uint16_t * s_p     = q4ds4_lds_take32<uint16_t>(p_lds, 256u * 2u);
    int32_t *  s_kidx  = q4ds4_lds_take32<int32_t>(p_lds, 20u);
    int32_t *  s_any   = s_kidx + 16;
    float *    s_ml    = q4ds4_lds_take32<float>(p_lds, 64u);
    float *    s_m     = s_ml;
    float *    s_l     = s_ml + 16;
    float *    s_alpha = s_ml + 32;
    float *    s_qs    = s_ml + 48;

    const int tid      = it.tid();
    const int w        = tid >> 5;
    const int lane     = tid & 31;
    const int row      = lane & 15;
    const int hi       = lane >> 4;
    const int w_dtiles = BASE_DTILES + ((w < REM_WARPS) ? 1 : 0);
    const int w_tile0  = w * BASE_DTILES + ((w < REM_WARPS) ? w : REM_WARPS);
    const int d_base   = w_tile0 * 16;
    const int d_len    = w_dtiles * 16;

    auto clamp_f16 = [](float v) -> uint16_t {
        if (!q4ds4_is_finite(v)) return 0u;
        if (v > 65504.0f) v = 65504.0f;
        if (v < -65504.0f) v = -65504.0f;
        return q4_f32_to_f16(v);
    };

    // Per-head power-of-2 Q scaling (2 heads/wave, 16-lane sweep over D_FIXED).
    {
        const int hh = w * 2 + hi;
        const int gh = h0 + hh;
        float     am = 0.0f;
        if (gh < a.H) {
            const float * const qr = a.x + ((size_t) t * (size_t) a.H + (size_t) gh) * (size_t) D_FIXED;
            for (int c = row; c < D_FIXED; c += 16) {
                const float av = q4_fabsf(qr[c]);
                if (av > am) am = av;
            }
        }
        am = q4_max16(it, am);
        if (row == 0) {
            float fwd = 1.0f, inv = 1.0f;
            q4ds4_pow2_scale(am, 12, fwd, inv);
            s_alpha[hh] = fwd;
            s_qs[hh]    = inv;
            s_m[hh]     = q4_neg_inf();
            s_l[hh]     = 0.0f;
        }
    }
    q4_sync(it);

#if Q4_MMA_AMD_WMMA == 12
    q4_wmma_h8 q_frag[MAX_W_DTILES];
#else
    q4_wmma_h16 q_frag[MAX_W_DTILES];
#endif
    {
        const int   gh   = h0 + row;
        const float qfwd = s_alpha[row];
        const float * const q_row =
            (gh < a.H) ? (a.x + ((size_t) t * (size_t) a.H + (size_t) gh) * (size_t) D_FIXED + (size_t) d_base)
                       : nullptr;
        for (int q = 0; q < w_dtiles; ++q) {
#if Q4_MMA_AMD_WMMA == 12
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                q_frag[q][k] = q4k_mma_amd_h(q_row != nullptr ? clamp_f16(q_row[q * 16 + hi * 8 + k] * qfwd) : 0u);
            }
#else
            Q4_UNROLL
            for (int k = 0; k < 16; ++k) {
                q_frag[q][k] = q4k_mma_amd_h(q_row != nullptr ? clamp_f16(q_row[q * 16 + k] * qfwd) : 0u);
            }
#endif
        }
    }
    q4_sync(it);
    if (tid < 16) s_alpha[tid] = 0.0f;

    q4_wmma_f8 o_acc[MAX_W_DTILES];
    Q4_UNROLL
    for (int q = 0; q < MAX_W_DTILES; ++q) o_acc[q] = q4_wmma_f8{};

    const float   scale = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) D_FIXED));
    const int32_t pos0  = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t first = ((a.win - pos0) > (t + 1)) ? (a.win - pos0) : (t + 1);
    const int32_t n_win = a.win + t - first + 1;
    const int32_t clen  = (a.ratio > 0) ? ((pos0 + t + 1) / a.ratio) : 0;
    const int32_t n_sel = (a.ratio > 0 && a.x3 != nullptr && a.sel_in != nullptr)
                              ? ((a.top_k < clen) ? a.top_k : clen)
                              : 0;
    const int32_t total = n_win + n_sel;

    const uint16_t * const ckv16       = (a.kv_fmt == 1 && a.x3 != nullptr) ? reinterpret_cast<const uint16_t *>(a.x3) : nullptr;
    const uint8_t * const  ckv8        = (a.kv_fmt == 3 && a.x3 != nullptr) ? reinterpret_cast<const uint8_t *>(a.x3) : nullptr;
    const uint8_t * const  ckv4        = (a.kv_fmt == 4 && a.x3 != nullptr) ? reinterpret_cast<const uint8_t *>(a.x3) : nullptr;
    const int32_t          mla_lat     = (a.rd > 0 && a.rd < D_FIXED) ? (D_FIXED - a.rd) : D_FIXED;
    const size_t           q8_rb       = (ckv8 != nullptr) ? q4ds4_idx_i8_stride(D_FIXED) : 0u;
    const size_t           fp4_rb      = (ckv4 != nullptr) ? q4ds4_mla_fp4_row_bytes(D_FIXED, a.rd) : 0u;
    const size_t           mla_kpe_off = (size_t) (mla_lat >> 4) * 9u;

    constexpr float kLog2E = 1.44269504088896340736f;
    auto mma_row = [](int i, int h_half) -> int {
#if Q4_MMA_AMD_WMMA == 12
        return h_half * 8 + i;
#else
        return 2 * i + h_half;
#endif
    };
    auto ld_frag_row = [](const uint16_t * ptr, int r, int stride, int k0, int h_half) {
#if Q4_MMA_AMD_WMMA == 12
        q4_wmma_h8 f;
        const uint16_t * p = ptr + (size_t) r * (size_t) stride + k0 + h_half * 8;
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) f[k] = q4k_mma_amd_h(p[k]);
        return f;
#else
        (void) h_half;
        q4_wmma_h16 f;
        const uint16_t * p = ptr + (size_t) r * (size_t) stride + k0;
        Q4_UNROLL
        for (int k = 0; k < 16; ++k) f[k] = q4k_mma_amd_h(p[k]);
        return f;
#endif
    };
    auto ld_frag_col = [](const uint16_t * ptr, int col, int stride, int h_half) {
#if Q4_MMA_AMD_WMMA == 12
        q4_wmma_h8 f;
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) f[k] = q4k_mma_amd_h(ptr[(size_t) (h_half * 8 + k) * (size_t) stride + col]);
        return f;
#else
        (void) h_half;
        q4_wmma_h16 f;
        Q4_UNROLL
        for (int k = 0; k < 16; ++k) f[k] = q4k_mma_amd_h(ptr[(size_t) k * (size_t) stride + col]);
        return f;
#endif
    };
    auto do_wmma = [](auto af, auto bf, q4_wmma_f8 acc) -> q4_wmma_f8 {
#if Q4_MMA_AMD_WMMA == 12
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, acc);
#else
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc);
#endif
    };

    q4_sync(it);

    for (int32_t j0 = 0; j0 < total; j0 += 16) {
        if (tid < 16) {
            const int32_t j    = j0 + tid;
            int32_t       ridx = -1;
            if (j < n_win) {
                ridx = first + j;
            } else if (j < total) {
                const int32_t sel_slot = j - n_win;
                if (sel_slot >= 0 && a.topk_stride > 0 && sel_slot < a.topk_stride) {
                    const int32_t idx     = a.sel_in[(size_t) t * (size_t) a.topk_stride + (size_t) sel_slot];
                    const int64_t row_i64 = (a.sel_packed != 0)
                                                ? ((int64_t) t * (int64_t) a.topk_stride + (int64_t) sel_slot)
                                                : (int64_t) idx;
                    if (idx >= 0 && idx < clen && row_i64 >= 0 && row_i64 < (int64_t) a.kv_cap) {
                        ridx = (int32_t) row_i64;
                    }
                }
            }
            s_kidx[tid]   = ridx;
            const int any = (int) q4_sum16(it, ridx >= 0 ? 1.0f : 0.0f);
            if (tid == 0) s_any[0] = any;
        }
        q4_sync(it);
        if (s_any[0] == 0) {
            q4_sync(it);
            continue;
        }

        for (int i = lane; i < 16 * d_len; i += 32) {
            const int     rk   = i / d_len;
            const int     dc   = i % d_len;
            const int     dg   = d_base + dc;
            const int32_t ridx = s_kidx[rk];
            uint16_t      hv   = 0u;
            if (ridx >= 0) {
                const int32_t j = j0 + rk;
                if (j < n_win) {
                    hv = clamp_f16(a.x2[(size_t) ridx * (size_t) D_FIXED + (size_t) dg]);
                } else if (ckv16 != nullptr) {
                    const uint16_t raw = ckv16[(size_t) ridx * (size_t) D_FIXED + (size_t) dg];
                    const uint16_t ab  = raw & 0x7fffu;
                    hv                 = (ab >= 0x7c00u) ? ((ab == 0x7c00u) ? (uint16_t) ((raw & 0x8000u) | 0x7bffu) : 0u) : raw;
                } else if (ckv8 != nullptr) {
                    const uint8_t * const row8 = ckv8 + (size_t) ridx * q8_rb;
                    const uint16_t        sf16 = (uint16_t) row8[D_FIXED] | ((uint16_t) row8[D_FIXED + 1] << 8);
                    hv                         = clamp_f16((float) (int) (int8_t) row8[dg] * q4_f16_to_f32(sf16));
                } else if (ckv4 != nullptr) {
                    const uint8_t * const row4 = ckv4 + (size_t) ridx * fp4_rb;
                    if (dg < mla_lat) {
                        const uint8_t * const b   = row4 + (size_t) (dg >> 4) * 9u;
                        const uint32_t        sub = (uint32_t) (dg & 15);
                        const uint8_t         by  = b[1u + (sub >> 1)];
                        const uint8_t         nib = (sub & 1u) ? (uint8_t) (by >> 4) : (uint8_t) (by & 0x0fu);
                        hv                        = clamp_f16(q4w_fp4_to_f32(nib) * q4w_e4m3_to_f32(b[0]));
                    } else {
                        const uint8_t * const kp = row4 + mla_kpe_off + (size_t) (dg - mla_lat) * 2u;
                        hv                       = (uint16_t) kp[0] | ((uint16_t) kp[1] << 8);
                    }
                } else {
                    hv = clamp_f16(a.x3[(size_t) ridx * (size_t) D_FIXED + (size_t) dg]);
                }
            }
            s_kv[(size_t) rk * (size_t) STRIDE_ALL + (size_t) dg] = hv;
        }
        q4_sync(it);

        q4_wmma_f8 s_acc{};
        for (int q = 0; q < w_dtiles; ++q) {
            const auto kf = ld_frag_row(s_kv, row, STRIDE_ALL, d_base + q * 16, hi);
            s_acc = do_wmma(q_frag[q], kf, s_acc);
        }
        float * ws_dst = s_s + (size_t) w * 256u;
        Q4_UNROLL
        for (int i = 0; i < 8; ++i) {
            ws_dst[(size_t) mma_row(i, hi) * 16u + (size_t) row] = s_acc[i];
        }
        q4_sync(it);

        {
            const int   rh  = tid >> 4;
            const int   rk  = tid & 15;
            const float dot = s_s[0 * 256 + tid] + s_s[1 * 256 + tid] +
                              s_s[2 * 256 + tid] + s_s[3 * 256 + tid] +
                              s_s[4 * 256 + tid] + s_s[5 * 256 + tid] +
                              s_s[6 * 256 + tid] + s_s[7 * 256 + tid];
            const float sc_raw  = dot * (scale * s_qs[rh]);
            const bool  valid_k = (s_kidx[rk] >= 0) && (h0 + rh < a.H) && q4ds4_is_finite(sc_raw);
            const float sc      = valid_k ? sc_raw : q4_neg_inf();

            float blk_max = sc;
            float o1 = q4_shfl_xor(it, blk_max, 1); blk_max = (o1 > blk_max) ? o1 : blk_max;
            float o2 = q4_shfl_xor(it, blk_max, 2); blk_max = (o2 > blk_max) ? o2 : blk_max;
            float o4 = q4_shfl_xor(it, blk_max, 4); blk_max = (o4 > blk_max) ? o4 : blk_max;
            float o8 = q4_shfl_xor(it, blk_max, 8); blk_max = (o8 > blk_max) ? o8 : blk_max;

            int blk_vcnt = valid_k ? 1 : 0;
            blk_vcnt += q4_shfl_xor(it, blk_vcnt, 1);
            blk_vcnt += q4_shfl_xor(it, blk_vcnt, 2);
            blk_vcnt += q4_shfl_xor(it, blk_vcnt, 4);
            blk_vcnt += q4_shfl_xor(it, blk_vcnt, 8);
            const bool  blk_has_valid = (blk_vcnt > 0);
            const float m_old_leader  = (rk == 0) ? s_m[rh] : 0.0f;
            const int   prev_v_leader = (rk == 0) ? (s_l[rh] > 0.0f ? 1 : 0) : 0;
            const float m_old         = q4_shfl(it, m_old_leader, lane & ~15);
            const bool  prev_valid    = (q4_shfl(it, prev_v_leader, lane & ~15) != 0);
            const float m_new = blk_has_valid ? (prev_valid ? ((blk_max > m_old) ? blk_max : m_old) : blk_max) : m_old;
            const float p_val = (valid_k && blk_has_valid) ? exp2f((sc - m_new) * kLog2E) : 0.0f;
            const float blk_l = q4_sum16(it, p_val);
            s_p[rh * 24 + rk] = q4_f32_to_f16(p_val);
            q4_warp_sync(it);
            if (rk == 0) {
                const float alpha = blk_has_valid ? (prev_valid ? exp2f((m_old - m_new) * kLog2E) : 0.0f)
                                                  : (prev_valid ? 1.0f : 0.0f);
                s_alpha[rh] = alpha;
                s_l[rh]     = s_l[rh] * alpha + blk_l;
                s_m[rh]     = m_new;
            }
        }
        q4_sync(it);

        const auto pf = ld_frag_row(s_p, row, 24, 0, hi);
        float a_loc[8];
        Q4_UNROLL
        for (int i = 0; i < 8; ++i) a_loc[i] = s_alpha[mma_row(i, hi)];
        for (int q = 0; q < w_dtiles; ++q) {
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) o_acc[q][i] *= a_loc[i];
            const auto vf = ld_frag_col(s_kv, d_base + q * 16 + row, STRIDE_ALL, hi);
            o_acc[q] = do_wmma(pf, vf, o_acc[q]);
        }
        q4_sync(it);
    }
    if (tid < 16) {
        if (a.w != nullptr && h0 + tid < a.H) {
            const float sv    = a.w[h0 + tid];
            const float m_old = s_m[tid];
            const bool  prev  = (s_l[tid] > 0.0f);
            const float m_new = prev ? ((sv > m_old) ? sv : m_old) : sv;
            const float alpha = prev ? exp2f((m_old - m_new) * kLog2E) : 0.0f;
            const float ps    = exp2f((sv - m_new) * kLog2E);
            s_alpha[tid]      = alpha;
            s_l[tid]          = s_l[tid] * alpha + ps;
        } else {
            s_alpha[tid] = 1.0f;
        }
    }
    q4_sync(it);

    Q4_UNROLL
    for (int i = 0; i < 8; ++i) {
        const int rh = mma_row(i, hi);
        const int gh = h0 + rh;
        if (gh < a.H) {
            const float inv_l = (s_l[rh] > 0.0f) ? (s_alpha[rh] / s_l[rh]) : 0.0f;
            float * const dst = a.out + ((size_t) t * (size_t) a.H + (size_t) gh) * (size_t) D_FIXED + (size_t) d_base;
            for (int q = 0; q < w_dtiles; ++q) {
                dst[q * 16 + row] = o_acc[q][i] * inv_l;
            }
        }
    }
#else
    (void) it;
    (void) lds;
    (void) a;
#endif
}

// RDNA3/4 G=4, PAD=8 prompt-chunk WMMA sparse+window attention (64 heads/CTA sharing 1 s_kv tile -> 64x KV reuse!).
template <int NT, int D_FIXED>
Q4_DEV void q4k_ds4_sparse_attn_tc_g4_body(const q4_item & it, unsigned char * lds, const q4a_ds4 a) {
    static_assert(NT == 512, "q4k_ds4_sparse_attn_tc_g4_body: NT must be 512 (G=4 x 4 waves)");
    static_assert(D_FIXED == 128 || D_FIXED == 256 || D_FIXED == 512 || D_FIXED == 576,
                  "q4k_ds4_sparse_attn_tc_g4_body: D_FIXED must be 128, 256, 512, or 576");
#if defined(Q4_MMA_AMD_WMMA)
    constexpr int W_DTILES   = (D_FIXED / 16) / 4;  // 2, 4, 8, or 9 tiles/wave (exact division!)
    constexpr int STRIDE_ALL = D_FIXED + 8;         // PAD = 8 halfs (bank-conflict-free)

    const int32_t h0 = it.bx() * 64;
    const int32_t t  = it.by();
    if (h0 >= a.H || t >= a.T) return;

    unsigned char * p_lds = lds;
    uint16_t * s_kv    = q4ds4_lds_take32<uint16_t>(p_lds, (size_t) 16 * STRIDE_ALL);
    float *    s_s     = q4ds4_lds_take32<float>(p_lds, (size_t) 16 * 256);
    uint16_t * s_p     = q4ds4_lds_take32<uint16_t>(p_lds, (size_t) 64 * 24);
    int32_t *  s_kidx  = q4ds4_lds_take32<int32_t>(p_lds, 20u);
    int32_t *  s_any   = s_kidx + 16;
    float *    s_ml    = q4ds4_lds_take32<float>(p_lds, 256u);
    float *    s_m     = s_ml;
    float *    s_l     = s_ml + 64;
    float *    s_alpha = s_ml + 128;
    float *    s_qs    = s_ml + 192;

    const int tid    = it.tid();
    const int w      = tid >> 5;   // 0..15
    const int grp    = w >> 2;     // 0..3 (head group of 16 heads)
    const int gw     = w & 3;      // 0..3 (channel wave within head group)
    const int lane   = tid & 31;
    const int row    = lane & 15;
    const int hi     = lane >> 4;
    const int d_base = gw * W_DTILES * 16;

    auto clamp_f16 = [](float v) -> uint16_t {
        if (!q4ds4_is_finite(v)) return 0u;
        if (v > 65504.0f) v = 65504.0f;
        if (v < -65504.0f) v = -65504.0f;
        return q4_f32_to_f16(v);
    };

    // 1. Per-head power-of-2 Q scaling across 64 heads (4 heads/wave, 2 passes x 2 half-waves).
    Q4_UNROLL
    for (int p = 0; p < 2; ++p) {
        const int hh = w * 4 + p * 2 + hi;
        const int gh = h0 + hh;
        float     am = 0.0f;
        if (gh < a.H) {
            const float * const qr = a.x + ((size_t) t * (size_t) a.H + (size_t) gh) * (size_t) D_FIXED;
            for (int c = row; c < D_FIXED; c += 16) {
                const float av = q4_fabsf(qr[c]);
                if (av > am) am = av;
            }
        }
        am = q4_max16(it, am);
        if (row == 0) {
            float fwd = 1.0f, inv = 1.0f;
            q4ds4_pow2_scale(am, 12, fwd, inv);
            s_alpha[hh] = fwd;
            s_qs[hh]    = inv;
            s_m[hh]     = q4_neg_inf();
            s_l[hh]     = 0.0f;
        }
    }
    q4_sync(it);

#if Q4_MMA_AMD_WMMA == 12
    q4_wmma_h8 q_frag[W_DTILES];
#else
    q4_wmma_h16 q_frag[W_DTILES];
#endif
    {
        const int   hr   = grp * 16 + row;
        const int   gh   = h0 + hr;
        const float qfwd = s_alpha[hr];
        const float * const q_row =
            (gh < a.H) ? (a.x + ((size_t) t * (size_t) a.H + (size_t) gh) * (size_t) D_FIXED + (size_t) d_base)
                       : nullptr;
        Q4_UNROLL
        for (int q = 0; q < W_DTILES; ++q) {
#if Q4_MMA_AMD_WMMA == 12
            Q4_UNROLL
            for (int k = 0; k < 8; ++k) {
                q_frag[q][k] = q4k_mma_amd_h(q_row != nullptr ? clamp_f16(q_row[q * 16 + hi * 8 + k] * qfwd) : 0u);
            }
#else
            Q4_UNROLL
            for (int k = 0; k < 16; ++k) {
                q_frag[q][k] = q4k_mma_amd_h(q_row != nullptr ? clamp_f16(q_row[q * 16 + k] * qfwd) : 0u);
            }
#endif
        }
    }
    q4_sync(it);
    if (tid < 64) s_alpha[tid] = 0.0f;

    q4_wmma_f8 o_acc[W_DTILES];
    Q4_UNROLL
    for (int q = 0; q < W_DTILES; ++q) o_acc[q] = q4_wmma_f8{};

    const float   scale = (a.attn_scale > 0.0f) ? a.attn_scale : (1.0f / q4_sqrtf((float) D_FIXED));
    const int32_t pos0  = (a.d_pos != nullptr) ? a.d_pos[0] : a.pos0;
    const int32_t first = ((a.win - pos0) > (t + 1)) ? (a.win - pos0) : (t + 1);
    const int32_t n_win = a.win + t - first + 1;
    const int32_t clen  = (a.ratio > 0) ? ((pos0 + t + 1) / a.ratio) : 0;
    const int32_t n_sel = (a.ratio > 0 && a.x3 != nullptr && a.sel_in != nullptr)
                              ? ((a.top_k < clen) ? a.top_k : clen)
                              : 0;
    const int32_t total = n_win + n_sel;

    const uint16_t * const ckv16       = (a.kv_fmt == 1 && a.x3 != nullptr) ? reinterpret_cast<const uint16_t *>(a.x3) : nullptr;
    const uint8_t * const  ckv8        = (a.kv_fmt == 3 && a.x3 != nullptr) ? reinterpret_cast<const uint8_t *>(a.x3) : nullptr;
    const uint8_t * const  ckv4        = (a.kv_fmt == 4 && a.x3 != nullptr) ? reinterpret_cast<const uint8_t *>(a.x3) : nullptr;
    const int32_t          mla_lat     = (a.rd > 0 && a.rd < D_FIXED) ? (D_FIXED - a.rd) : D_FIXED;
    const size_t           q8_rb       = (ckv8 != nullptr) ? q4ds4_idx_i8_stride(D_FIXED) : 0u;
    const size_t           fp4_rb      = (ckv4 != nullptr) ? q4ds4_mla_fp4_row_bytes(D_FIXED, a.rd) : 0u;
    const size_t           mla_kpe_off = (size_t) (mla_lat >> 4) * 9u;

    constexpr float kLog2E = 1.44269504088896340736f;
    auto mma_row = [](int i, int h_half) -> int {
#if Q4_MMA_AMD_WMMA == 12
        return h_half * 8 + i;
#else
        return 2 * i + h_half;
#endif
    };
    auto ld_frag_row = [](const uint16_t * ptr, int r, int stride, int k0, int h_half) {
#if Q4_MMA_AMD_WMMA == 12
        q4_wmma_h8 f;
        const uint16_t * p = ptr + (size_t) r * (size_t) stride + k0 + h_half * 8;
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) f[k] = q4k_mma_amd_h(p[k]);
        return f;
#else
        (void) h_half;
        q4_wmma_h16 f;
        const uint16_t * p = ptr + (size_t) r * (size_t) stride + k0;
        Q4_UNROLL
        for (int k = 0; k < 16; ++k) f[k] = q4k_mma_amd_h(p[k]);
        return f;
#endif
    };
    auto ld_frag_col = [](const uint16_t * ptr, int col, int stride, int h_half) {
#if Q4_MMA_AMD_WMMA == 12
        q4_wmma_h8 f;
        Q4_UNROLL
        for (int k = 0; k < 8; ++k) f[k] = q4k_mma_amd_h(ptr[(size_t) (h_half * 8 + k) * (size_t) stride + col]);
        return f;
#else
        (void) h_half;
        q4_wmma_h16 f;
        Q4_UNROLL
        for (int k = 0; k < 16; ++k) f[k] = q4k_mma_amd_h(ptr[(size_t) k * (size_t) stride + col]);
        return f;
#endif
    };
    auto do_wmma = [](auto af, auto bf, q4_wmma_f8 acc) -> q4_wmma_f8 {
#if Q4_MMA_AMD_WMMA == 12
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, acc);
#else
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc);
#endif
    };

    q4_sync(it);

    for (int32_t j0 = 0; j0 < total; j0 += 16) {
        if (tid < 16) {
            const int32_t j    = j0 + tid;
            int32_t       ridx = -1;
            if (j < n_win) {
                ridx = first + j;
            } else if (j < total) {
                const int32_t sel_slot = j - n_win;
                if (sel_slot >= 0 && a.topk_stride > 0 && sel_slot < a.topk_stride) {
                    const int32_t idx     = a.sel_in[(size_t) t * (size_t) a.topk_stride + (size_t) sel_slot];
                    const int64_t row_i64 = (a.sel_packed != 0)
                                                ? ((int64_t) t * (int64_t) a.topk_stride + (int64_t) sel_slot)
                                                : (int64_t) idx;
                    if (idx >= 0 && idx < clen && row_i64 >= 0 && row_i64 < (int64_t) a.kv_cap) {
                        ridx = (int32_t) row_i64;
                    }
                }
            }
            s_kidx[tid]   = ridx;
            const int any = (int) q4_sum16(it, ridx >= 0 ? 1.0f : 0.0f);
            if (tid == 0) s_any[0] = any;
        }
        q4_sync(it);
        if (s_any[0] == 0) {
            q4_sync(it);
            continue;
        }

        // All 512 threads cooperatively stage 16 shared KV rows into s_kv (PAD=8).
        for (int i = tid; i < 16 * D_FIXED; i += NT) {
            const int     rk   = i / D_FIXED;
            const int     dg   = i % D_FIXED;
            const int32_t ridx = s_kidx[rk];
            uint16_t      hv   = 0u;
            if (ridx >= 0) {
                const int32_t j = j0 + rk;
                if (j < n_win) {
                    hv = clamp_f16(a.x2[(size_t) ridx * (size_t) D_FIXED + (size_t) dg]);
                } else if (ckv16 != nullptr) {
                    const uint16_t raw = ckv16[(size_t) ridx * (size_t) D_FIXED + (size_t) dg];
                    const uint16_t ab  = raw & 0x7fffu;
                    hv                 = (ab >= 0x7c00u) ? ((ab == 0x7c00u) ? (uint16_t) ((raw & 0x8000u) | 0x7bffu) : 0u) : raw;
                } else if (ckv8 != nullptr) {
                    const uint8_t * const row8 = ckv8 + (size_t) ridx * q8_rb;
                    const uint16_t        sf16 = (uint16_t) row8[D_FIXED] | ((uint16_t) row8[D_FIXED + 1] << 8);
                    hv                         = clamp_f16((float) (int) (int8_t) row8[dg] * q4_f16_to_f32(sf16));
                } else if (ckv4 != nullptr) {
                    const uint8_t * const row4 = ckv4 + (size_t) ridx * fp4_rb;
                    if (dg < mla_lat) {
                        const uint8_t * const b   = row4 + (size_t) (dg >> 4) * 9u;
                        const uint32_t        sub = (uint32_t) (dg & 15);
                        const uint8_t         by  = b[1u + (sub >> 1)];
                        const uint8_t         nib = (sub & 1u) ? (uint8_t) (by >> 4) : (uint8_t) (by & 0x0fu);
                        hv                        = clamp_f16(q4w_fp4_to_f32(nib) * q4w_e4m3_to_f32(b[0]));
                    } else {
                        const uint8_t * const kp = row4 + mla_kpe_off + (size_t) (dg - mla_lat) * 2u;
                        hv                       = (uint16_t) kp[0] | ((uint16_t) kp[1] << 8);
                    }
                } else {
                    hv = clamp_f16(a.x3[(size_t) ridx * (size_t) D_FIXED + (size_t) dg]);
                }
            }
            s_kv[(size_t) rk * (size_t) STRIDE_ALL + (size_t) dg] = hv;
        }
        q4_sync(it);

        q4_wmma_f8 s_acc{};
        Q4_UNROLL
        for (int q = 0; q < W_DTILES; ++q) {
            const auto kf = ld_frag_row(s_kv, row, STRIDE_ALL, d_base + q * 16, hi);
            s_acc = do_wmma(q_frag[q], kf, s_acc);
        }
        float * ws_dst = s_s + (size_t) (grp * 4 + gw) * 256u;
        Q4_UNROLL
        for (int i = 0; i < 8; ++i) {
            ws_dst[(size_t) mma_row(i, hi) * 16u + (size_t) row] = s_acc[i];
        }
        q4_sync(it);

        // Online softmax across 64 heads x 16 keys (512 threads -> 2 heads per 16-lane group).
        Q4_UNROLL
        for (int p = 0; p < 2; ++p) {
            const int   rh    = (tid >> 4) + p * 32;
            const int   rk    = tid & 15;
            const int   g_id  = rh >> 4;
            const int   r_loc = (rh & 15) * 16 + rk;
            const float * sg  = s_s + (size_t) (g_id * 4) * 256u;
            const float dot   = sg[0 * 256 + r_loc] + sg[1 * 256 + r_loc] + sg[2 * 256 + r_loc] + sg[3 * 256 + r_loc];
            const float sc_raw  = dot * (scale * s_qs[rh]);
            const bool  valid_k = (s_kidx[rk] >= 0) && (h0 + rh < a.H) && q4ds4_is_finite(sc_raw);
            const float sc      = valid_k ? sc_raw : q4_neg_inf();

            float blk_max = sc;
            float o1 = q4_shfl_xor(it, blk_max, 1); blk_max = (o1 > blk_max) ? o1 : blk_max;
            float o2 = q4_shfl_xor(it, blk_max, 2); blk_max = (o2 > blk_max) ? o2 : blk_max;
            float o4 = q4_shfl_xor(it, blk_max, 4); blk_max = (o4 > blk_max) ? o4 : blk_max;
            float o8 = q4_shfl_xor(it, blk_max, 8); blk_max = (o8 > blk_max) ? o8 : blk_max;

            int blk_vcnt = valid_k ? 1 : 0;
            blk_vcnt += q4_shfl_xor(it, blk_vcnt, 1);
            blk_vcnt += q4_shfl_xor(it, blk_vcnt, 2);
            blk_vcnt += q4_shfl_xor(it, blk_vcnt, 4);
            blk_vcnt += q4_shfl_xor(it, blk_vcnt, 8);
            const bool  blk_has_valid = (blk_vcnt > 0);
            const float m_old_leader  = (rk == 0) ? s_m[rh] : 0.0f;
            const int   prev_v_leader = (rk == 0) ? (s_l[rh] > 0.0f ? 1 : 0) : 0;
            const float m_old         = q4_shfl(it, m_old_leader, lane & ~15);
            const bool  prev_valid    = (q4_shfl(it, prev_v_leader, lane & ~15) != 0);
            const float m_new = blk_has_valid ? (prev_valid ? ((blk_max > m_old) ? blk_max : m_old) : blk_max) : m_old;
            const float p_val = (valid_k && blk_has_valid) ? exp2f((sc - m_new) * kLog2E) : 0.0f;
            const float blk_l = q4_sum16(it, p_val);
            s_p[rh * 24 + rk] = q4_f32_to_f16(p_val);
            q4_warp_sync(it);
            if (rk == 0) {
                const float alpha = blk_has_valid ? (prev_valid ? exp2f((m_old - m_new) * kLog2E) : 0.0f)
                                                  : (prev_valid ? 1.0f : 0.0f);
                s_alpha[rh] = alpha;
                s_l[rh]     = s_l[rh] * alpha + blk_l;
                s_m[rh]     = m_new;
            }
        }
        q4_sync(it);

        const auto pf = ld_frag_row(s_p + (size_t) (grp * 16) * 24u, row, 24, 0, hi);
        float a_loc[8];
        Q4_UNROLL
        for (int i = 0; i < 8; ++i) a_loc[i] = s_alpha[grp * 16 + mma_row(i, hi)];
        Q4_UNROLL
        for (int q = 0; q < W_DTILES; ++q) {
            Q4_UNROLL
            for (int i = 0; i < 8; ++i) o_acc[q][i] *= a_loc[i];
            const auto vf = ld_frag_col(s_kv, d_base + q * 16 + row, STRIDE_ALL, hi);
            o_acc[q] = do_wmma(pf, vf, o_acc[q]);
        }
        q4_sync(it);
    }

    if (tid < 64) {
        if (a.w != nullptr && h0 + tid < a.H) {
            const float sv    = a.w[h0 + tid];
            const float m_old = s_m[tid];
            const bool  prev  = (s_l[tid] > 0.0f);
            const float m_new = prev ? ((sv > m_old) ? sv : m_old) : sv;
            const float alpha = prev ? exp2f((m_old - m_new) * kLog2E) : 0.0f;
            const float ps    = exp2f((sv - m_new) * kLog2E);
            s_alpha[tid]      = alpha;
            s_l[tid]          = s_l[tid] * alpha + ps;
        } else {
            s_alpha[tid] = 1.0f;
        }
    }
    q4_sync(it);

    Q4_UNROLL
    for (int i = 0; i < 8; ++i) {
        const int rh = grp * 16 + mma_row(i, hi);
        const int gh = h0 + rh;
        if (gh < a.H) {
            const float   inv_l = (s_l[rh] > 0.0f) ? (s_alpha[rh] / s_l[rh]) : 0.0f;
            float * const dst   = a.out + ((size_t) t * (size_t) a.H + (size_t) gh) * (size_t) D_FIXED + (size_t) d_base;
            Q4_UNROLL
            for (int q = 0; q < W_DTILES; ++q) {
                dst[q * 16 + row] = o_acc[q][i] * inv_l;
            }
        }
    }
#else
    (void) it; (void) lds; (void) a;
#endif
}

// -----------------------------------------------------------------------------
// 13. DS4 MoE router: softplus -> sqrt -> +bias -> top-K -> renorm * route_scale
// -----------------------------------------------------------------------------

Q4_HD size_t q4a_ds4_route_lds(int32_t nt, int32_t n_expert) {
    size_t b = 0;
    b = q4a_lds_step(b, (size_t) n_expert * sizeof(float));  // sc
    b = q4a_lds_step(b, (size_t) n_expert * sizeof(float));  // bs
    b = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * sizeof(float));
    b = q4a_lds_step(b, (size_t) Q4_RED_FLOATS(nt) * sizeof(int32_t));
    return b;
}

template <int NT>
Q4_DEV void q4k_ds4_moe_route_body(const q4_item & it, unsigned char * lds, const q4a_ds4 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ds4_moe_route_body: NT multiple of 64");
    const int32_t t = it.bx();
    if (t >= a.T || a.n_expert <= 0 || a.top_k <= 0 || a.top_k > 64) return;

    const int32_t   NE   = a.n_expert;
    const int32_t   K    = (a.top_k < NE) ? a.top_k : NE;
    float * const   sc   = q4_lds_take<float>(lds, (size_t) NE);
    float * const   bs   = q4_lds_take<float>(lds, (size_t) NE);
    float * const   redf = q4_lds_take<float>(lds, Q4_RED_FLOATS(NT));
    int32_t * const redi = q4_lds_take<int32_t>(lds, Q4_RED_FLOATS(NT));

    const float * const lg = a.x + (size_t) t * (size_t) NE;
    for (int32_t i = it.tid(); i < NE; i += NT) {
        const float l = lg[i];
        if (!q4ds4_is_finite(l)) {
            sc[i] = 0.0f;
            bs[i] = -3.4e38f;
        } else {
            const float sp = (l > 20.0f) ? l : q4x_log1pf(q4x_expf(l));
            const float sv = q4_sqrtf(sp > 0.0f ? sp : 0.0f);
            sc[i]          = sv;
            const float bv = (a.x2 != nullptr) ? a.x2[i] : 0.0f;
            const float b  = sv + (q4ds4_is_finite(bv) ? bv : 0.0f);
            bs[i]          = q4ds4_is_finite(b) ? b : -3.4e38f;
        }
    }
    q4_sync(it);

    int32_t * const idx_t = a.sel_out + (size_t) t * (size_t) a.top_k;
    float * const   wt_t  = a.scores + (size_t) t * (size_t) a.top_k;

    for (int32_t r = 0; r < K; ++r) {
        q4m_pick best;
        best.v = -3.0e38f;
        best.i = -1;
        for (int32_t i = it.tid(); i < NE; i += NT) {
            const float v = bs[i];
            if (v > best.v || (v == best.v && (best.i < 0 || i < best.i))) {
                best.v = v;
                best.i = i;
            }
        }
        best = q4m_pick_block<NT>(it, best, redf, redi);
        q4_sync(it);
        if (it.tid() == 0) {
            if (best.i >= 0 && best.i < NE && best.v > -3.0e38f) {
                idx_t[r]   = best.i;
                wt_t[r]    = sc[best.i];
                bs[best.i] = -3.4e38f;
            } else {
                idx_t[r] = 0;
                wt_t[r]  = -1.0f;  // marker for non-finite fallback (weight = 0)
            }
        }
        q4_sync(it);
    }

    if (it.tid() == 0) {
        float sum = 0.0f;
        for (int32_t r = 0; r < K; ++r) {
            if (wt_t[r] >= 0.0f) sum += wt_t[r];
        }
        const float inv = 1.0f / (sum + 1e-20f);
        for (int32_t r = 0; r < K; ++r) {
            wt_t[r] = (wt_t[r] >= 0.0f) ? (wt_t[r] * inv * a.route_scale) : 0.0f;
        }
        for (int32_t r = K; r < a.top_k; ++r) {
            idx_t[r] = 0;
            wt_t[r]  = 0.0f;
        }
    }
}

// -----------------------------------------------------------------------------
// 14. Clamped SwiGLU: g = min(g, lim), u = clamp(u, -lim, lim), out = silu(g) * u
// -----------------------------------------------------------------------------

template <int NT>
Q4_DEV void q4k_ds4_swiglu_clamp_body(const q4_item & it, const q4a_ds4 a) {
    const size_t total = (size_t) a.T * (size_t) a.E;
    const size_t idx   = (size_t) it.bx() * (size_t) NT + (size_t) it.tid();
    if (idx >= total) return;
    float gv = a.x[idx];
    float uv = a.x2[idx];
    if (a.swiglu_lim > 0.0f) {
        if (gv > a.swiglu_lim) gv = a.swiglu_lim;
        if (uv > a.swiglu_lim) uv = a.swiglu_lim;
        if (uv < -a.swiglu_lim) uv = -a.swiglu_lim;
    }
    a.out[idx] = gv * q4x_sigmoid(gv) * uv;
}

// -----------------------------------------------------------------------------
// 15. Weighted accumulation add: dst[t, e] += scale_or_wt * src[t, e]
// -----------------------------------------------------------------------------

template <int NT>
Q4_DEV void q4k_ds4_accum_add_body(const q4_item & it, const q4a_ds4 a) {
    const int32_t t = it.by();
    if (t >= a.T) return;
    const int32_t e = it.bx() * NT + it.tid();
    if (e >= a.E) return;
    const float sc = (a.mode == 1) ? a.scores[(size_t) t * (size_t) a.top_k + (size_t) a.slot] : a.route_scale;
    const size_t off = (size_t) t * (size_t) a.E + (size_t) e;
    a.out[off]       = q4_fma(sc, a.x[off], a.out[off]);
}

// -----------------------------------------------------------------------------
// 16. Batched MoE gate/up + clamped SwiGLU & single-proj expert GEMV
// -----------------------------------------------------------------------------

template <uint32_t TYPE>
Q4_DEV float q4k_ds4_row_dot16(int lane, const uint8_t * row, int n_in, int n_eff, const float * x) {
    switch (q4_seg_len(n_in)) {
        case 1: return q4m_row_chain<TYPE, 1>(lane, row, n_eff, x);
        case 2: return q4m_row_chain<TYPE, 2>(lane, row, n_eff, x);
        case 4: return q4m_row_chain<TYPE, 4>(lane, row, n_eff, x);
        case 8: return q4m_row_chain<TYPE, 8>(lane, row, n_eff, x);
        case 16: return q4m_row_chain<TYPE, 16>(lane, row, n_eff, x);
        default: return q4m_row_chain<TYPE, 32>(lane, row, n_eff, x);
    }
}

template <int NT>
Q4_DEV void q4k_ds4_quant_lds_q8p2(const q4_item & it, const float * x, int n_in, int * q_lds, float * d_lds,
                                   float * s_lds) {
    const int nb = n_in >> 5;
#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
    const int u0 = it.tid() >> 3;
    const int l8 = it.tid() & 7;
    constexpr int USTEP = NT >> 3;
    for (int b0 = 0; b0 < nb; b0 += USTEP) {
        const int  u      = b0 + u0;
        const bool active = (u < nb);
        float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        if (active) {
            q4ds4_ld4f(x + (size_t) (u * 32 + l8 * 4), x0, x1, x2, x3);
        }
        float amax = q4_max(q4_max(q4_fabsf(x0), q4_fabsf(x1)), q4_max(q4_fabsf(x2), q4_fabsf(x3)));
        amax = q4_max(amax, q4_shfl_xor(it, amax, 4));
        amax = q4_max(amax, q4_shfl_xor(it, amax, 2));
        amax = q4_max(amax, q4_shfl_xor(it, amax, 1));
        const float d   = amax / 32258.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const float xv[4] = {x0, x1, x2, x3};
        uint32_t wh = 0u, wl = 0u;
        int sum_p = 0;
        Q4_UNROLL
        for (int k = 0; k < 4; ++k) {
            const float e  = xv[k] * inv;
            int         hi = (int) q4_rintf(e);
            if (hi > 127) hi = 127; else if (hi < -127) hi = -127;
            int         lo = (int) q4_rintf((e - (float) hi) * 254.0f);
            if (lo > 127) lo = 127; else if (lo < -127) lo = -127;
            sum_p += 254 * hi + lo;
            wh |= ((uint32_t) (hi & 0xff)) << (8 * k);
            wl |= ((uint32_t) (lo & 0xff)) << (8 * k);
        }
        sum_p += q4_shfl_xor(it, sum_p, 4);
        sum_p += q4_shfl_xor(it, sum_p, 2);
        sum_p += q4_shfl_xor(it, sum_p, 1);
        if (active) {
            q_lds[16 * u + l8]     = (int) wh;
            q_lds[16 * u + 8 + l8] = (int) wl;
            if (l8 == 0) {
                d_lds[u] = d;
                s_lds[u] = (float) sum_p;
            }
        }
    }
    q4_sync(it);
#else
    for (int u = it.tid(); u < nb; u += NT) {
        const float * const xb = x + (size_t) u * 32u;
        float amax = 0.0f;
        Q4_UNROLL
        for (int i = 0; i < 32; ++i) {
            const float av = q4_fabsf(xb[i]);
            if (av > amax) amax = av;
        }
        const float d   = amax / 32258.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int sum_q = 0;
        Q4_UNROLL
        for (int m = 0; m < 8; ++m) {
            uint32_t wh = 0u, wl = 0u;
            Q4_UNROLL
            for (int k = 0; k < 4; ++k) {
                const float e  = xb[4 * m + k] * inv;
                int         hi = (int) q4_rintf(e);
                if (hi > 127) hi = 127; else if (hi < -127) hi = -127;
                int         lo = (int) q4_rintf((e - (float) hi) * 254.0f);
                if (lo > 127) lo = 127; else if (lo < -127) lo = -127;
                sum_q += 254 * hi + lo;
                wh |= ((uint32_t) (hi & 0xff)) << (8 * k);
                wl |= ((uint32_t) (lo & 0xff)) << (8 * k);
            }
            q_lds[16 * u + m]     = (int) wh;
            q_lds[16 * u + 8 + m] = (int) wl;
        }
        d_lds[u] = d;
        s_lds[u] = (float) sum_q;
    }
    q4_sync(it);
#endif
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_ds4_moe_gu_clamp_body(const q4_item & it, unsigned char * lds, const q4a_ds4 a) {
    static_assert(NT == 256, "q4k_ds4_moe_gu_clamp_body: NT is 256");
    const int j = it.by();
    const int t = it.bz();
    if (j >= a.top_k || t >= a.T) return;
    const int e = a.sel_in[(size_t) t * (size_t) a.top_k + (size_t) j];
    const bool fused = (a.w_u.data == nullptr && a.w_u.experts == nullptr);
    const uint8_t * const bg = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_g, e) : nullptr;
    const uint8_t * const bu = fused ? bg : ((e >= 0 && e < a.n_expert) ? q4d_expert(a.w_u, e) : nullptr);
    if (bg == nullptr || bu == nullptr) return;

    const int n_in  = a.w_g.n_in;
    const int n_out = fused ? (a.w_g.n_out >> 1) : a.w_g.n_out;
    const uint64_t rb_g = a.w_g.row_bytes;
    const uint64_t rb_u = fused ? a.w_g.row_bytes : a.w_u.row_bytes;
    const float sc_g = a.w_g.scale;
    const float sc_u = fused ? a.w_g.scale : a.w_u.scale;
    const float * x_src = a.x + (size_t) t * (size_t) n_in;

    const int r    = it.bx() * 16 + q4_group16(it);
    const int lane = q4_lane16(it);
    const bool on  = (r < n_out);
    const uint8_t * const rg = on ? (bg + (uint64_t) r * rb_g) : bg;
    const uint8_t * const ru = on ? (bu + (uint64_t) (fused ? (r + n_out) : r) * rb_u) : bu;

    float ag = 0.0f;
    float au = 0.0f;
    if constexpr (q4fq<TYPE>::ok) {
        if (a.mode == 1 && (n_in & 31) == 0 && n_in <= 8192) {
            using D = q4d<TYPE>;
            using Q = q4fq<TYPE>;
            const int nb        = n_in >> 5;
            int * const q_lds   = q4_lds_take<int>(lds, (size_t) nb * 16u);
            float * const d_lds = q4_lds_take<float>(lds, (size_t) nb);
            float * const s_lds = q4_lds_take<float>(lds, (size_t) nb);
            q4k_ds4_quant_lds_q8p2<NT>(it, x_src, n_in, q_lds, d_lds, s_lds);
            if (on) {
                for (int u = lane; u < nb; u += 16) {
                    const int e0 = u << 5;
                    const uint64_t boff = (uint64_t) (e0 / D::QK) * (uint64_t) D::BYTES;
                    const int i0 = e0 % D::QK;
                    const int * const qu = q_lds + 16 * u;
                    const float su = Q::OFF ? s_lds[u] : 0.0f;
                    const float du = d_lds[u];
                    int   cg[8];
                    float scg[Q::NS];
                    float offg = 0.0f;
                    Q::run(rg + boff, i0, cg, scg, offg);
                    ag = q4_fma(du, q4f_unit_dot<Q, 2>(cg, scg, offg, qu, su), ag);
                    int   cu[8];
                    float scu[Q::NS];
                    float offu = 0.0f;
                    Q::run(ru + boff, i0, cu, scu, offu);
                    au = q4_fma(du, q4f_unit_dot<Q, 2>(cu, scu, offu, qu, su), au);
                }
            }
            float gv = q4_sum16(it, ag) * sc_g;
            float uv = q4_sum16(it, au) * sc_u;
            if (on && lane == 0) {
                if (a.swiglu_lim > 0.0f) {
                    if (gv > a.swiglu_lim) gv = a.swiglu_lim;
                    if (uv > a.swiglu_lim) uv = a.swiglu_lim;
                    if (uv < -a.swiglu_lim) uv = -a.swiglu_lim;
                }
                a.out[((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r] =
                    gv * q4x_sigmoid(gv) * uv;
            }
            return;
        }
    }

    if (n_in <= 8192) {
        float * const x_lds = q4_lds_take<float>(lds, (size_t) n_in);
        for (int i = it.tid(); i < n_in; i += NT) {
            x_lds[i] = x_src[i];
        }
        q4_sync(it);
        x_src = x_lds;
    }

    ag = q4k_ds4_row_dot16<TYPE>(lane, rg, n_in, on ? n_in : 0, x_src);
    au = q4k_ds4_row_dot16<TYPE>(lane, ru, n_in, on ? n_in : 0, x_src);
    float gv = q4_sum16(it, ag) * sc_g;
    float uv = q4_sum16(it, au) * sc_u;
    if (on && lane == 0) {
        if (a.swiglu_lim > 0.0f) {
            if (gv > a.swiglu_lim) gv = a.swiglu_lim;
            if (uv > a.swiglu_lim) uv = a.swiglu_lim;
            if (uv < -a.swiglu_lim) uv = -a.swiglu_lim;
        }
        a.out[((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r] =
            gv * q4x_sigmoid(gv) * uv;
    }
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_ds4_moe_proj_body(const q4_item & it, unsigned char * lds, const q4a_ds4 a) {
    static_assert(NT == 256, "q4k_ds4_moe_proj_body: NT is 256");
    const int j = it.by();
    const int t = it.bz();
    if (j >= a.top_k || t >= a.T) return;
    const bool grouped_in = (a.mode == 2);
    const int  e          = grouped_in ? j : a.sel_in[(size_t) t * (size_t) a.top_k + (size_t) j];
    const uint8_t * const bg =
        (e >= 0 && e < a.n_expert)
            ? (grouped_in ? (a.w_g.data + (uint64_t) e * a.w_g.expert_stride) : q4d_expert(a.w_g, e))
            : nullptr;
    if (bg == nullptr) return;

    const int n_in  = a.w_g.n_in;
    const int n_out = a.w_g.n_out;
    const float * x_src =
        grouped_in ? (a.x + ((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_in)
                   : (a.x + (size_t) t * (size_t) n_in);

    const int r    = it.bx() * 16 + q4_group16(it);
    const int lane = q4_lane16(it);
    const bool on  = (r < n_out);
    const uint8_t * const rg = on ? (bg + (uint64_t) r * a.w_g.row_bytes) : bg;

    if constexpr (q4fq<TYPE>::ok) {
        if ((a.mode == 1 || a.mode == 2) && (n_in & 31) == 0 && n_in <= 8192) {
            using D = q4d<TYPE>;
            using Q = q4fq<TYPE>;
            const int nb        = n_in >> 5;
            int * const q_lds   = q4_lds_take<int>(lds, (size_t) nb * 16u);
            float * const d_lds = q4_lds_take<float>(lds, (size_t) nb);
            float * const s_lds = q4_lds_take<float>(lds, (size_t) nb);
            q4k_ds4_quant_lds_q8p2<NT>(it, x_src, n_in, q_lds, d_lds, s_lds);
            float acc = 0.0f;
            if (on) {
                for (int u = lane; u < nb; u += 16) {
                    const int e0 = u << 5;
                    const uint64_t boff = (uint64_t) (e0 / D::QK) * (uint64_t) D::BYTES;
                    const int i0 = e0 % D::QK;
                    int   cg[8];
                    float scg[Q::NS];
                    float offg = 0.0f;
                    Q::run(rg + boff, i0, cg, scg, offg);
                    acc = q4_fma(d_lds[u], q4f_unit_dot<Q, 2>(cg, scg, offg, q_lds + 16 * u, Q::OFF ? s_lds[u] : 0.0f),
                                 acc);
                }
            }
            const float v = q4_sum16(it, acc) * a.w_g.scale;
            if (on && lane == 0) {
                a.out[((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r] = v;
            }
            return;
        }
    }

    if (n_in <= 8192) {
        float * const x_lds = q4_lds_take<float>(lds, (size_t) n_in);
        for (int i = it.tid(); i < n_in; i += NT) {
            x_lds[i] = x_src[i];
        }
        q4_sync(it);
        x_src = x_lds;
    }

    const float acc = q4k_ds4_row_dot16<TYPE>(lane, rg, n_in, on ? n_in : 0, x_src);
    const float v   = q4_sum16(it, acc) * a.w_g.scale;
    if (on && lane == 0) {
        a.out[((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r] = v;
    }
}

template <int NT, uint32_t TYPE>
Q4_DEV void q4k_ds4_moe_down_body(const q4_item & it, unsigned char * lds, const q4a_ds4 a) {
    static_assert(NT == 256, "q4k_ds4_moe_down_body: NT is 256");
    const int t = it.by();
    if (t >= a.T) return;
    const int n_in  = a.w_g.n_in;
    const int n_out = a.w_g.n_out;
    const int r     = it.bx() * 16 + q4_group16(it);
    const int lane  = q4_lane16(it);
    const bool on   = (r < n_out);

    float * const x_lds = (n_in <= 8192) ? q4_lds_take<float>(lds, (size_t) n_in) : nullptr;
    float acc           = (on && lane == 0 && a.x2 != nullptr) ? a.x2[(size_t) t * (size_t) n_out + (size_t) r] : 0.0f;

    for (int j = 0; j < a.top_k; ++j) {
        const int e = a.sel_in[(size_t) t * (size_t) a.top_k + (size_t) j];
        const uint8_t * const bg = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_g, e) : nullptr;
        const float * x_src      = a.x + ((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_in;
        if (x_lds != nullptr && bg != nullptr) {
            if (j > 0) q4_sync(it);
            for (int i = it.tid(); i < n_in; i += NT) {
                x_lds[i] = x_src[i];
            }
            q4_sync(it);
            x_src = x_lds;
        }
        const uint8_t * const row = (on && bg != nullptr) ? (bg + (uint64_t) r * a.w_g.row_bytes) : bg;
        const int n_eff           = (on && bg != nullptr) ? n_in : 0;
        const float d             = q4_sum16(it, q4k_ds4_row_dot16<TYPE>(lane, row, n_in, n_eff, x_src)) * a.w_g.scale;
        if (on && lane == 0 && bg != nullptr) {
            const float wt = a.scores[(size_t) t * (size_t) a.top_k + (size_t) j];
            acc            = q4_fma(wt, d, acc);
        }
    }
    if (on && lane == 0) {
        a.out[(size_t) t * (size_t) n_out + (size_t) r] = acc;
    }
}

#if (defined(Q4_GPU_HIP) || defined(Q4_GPU_CUDA)) && !defined(Q4_GPU_EMU)
// Single-pass P=1 Q8_1 cooperative SMEM quantizer (8 threads / 32-element block, static SMEM up to n_in=8192).
template <int NT, bool NEED_SUM = true>
Q4_DEV void q4k_ds4_quant_lds_q8p1(const q4_item & it, const float * x, int n_in, int * q_lds, float * d_lds,
                                   float * s_lds) {
    const int     nb    = n_in >> 5;
    const int     u0    = it.tid() >> 3;
    const int     l8    = it.tid() & 7;
    constexpr int USTEP = NT >> 3;
    for (int b0 = 0; b0 < nb; b0 += USTEP) {
        const int  u      = b0 + u0;
        const bool active = (u < nb);
        float    x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        uint32_t bad = 0u;
        if (active) {
            q4ds4_ld4f(x + (size_t) (u * 32 + l8 * 4), x0, x1, x2, x3);
            x0 = q4_q8_finite_or_zero(x0, bad);
            x1 = q4_q8_finite_or_zero(x1, bad);
            x2 = q4_q8_finite_or_zero(x2, bad);
            x3 = q4_q8_finite_or_zero(x3, bad);
        }
        float amax = q4_max(q4_max(q4_fabsf(x0), q4_fabsf(x1)), q4_max(q4_fabsf(x2), q4_fabsf(x3)));
        amax       = q4_max(amax, q4_shfl_xor(it, amax, 4));
        amax       = q4_max(amax, q4_shfl_xor(it, amax, 2));
        amax       = q4_max(amax, q4_shfl_xor(it, amax, 1));
        bad       |= (uint32_t) q4_shfl_xor(it, (int) bad, 4);
        bad       |= (uint32_t) q4_shfl_xor(it, (int) bad, 2);
        bad       |= (uint32_t) q4_shfl_xor(it, (int) bad, 1);
        float d = 0.0f, inv = 0.0f;
        q4_q8_block_scale(amax, bad, d, inv);
        const float xv[4] = {x0, x1, x2, x3};
        uint32_t    wh    = 0u;
        int         sum_q = 0;
        Q4_UNROLL
        for (int k = 0; k < 4; ++k) {
            const int q = q4_q8_quant_val(xv[k], amax, d, inv);
            sum_q += q;
            wh |= ((uint32_t) (q & 0xff)) << (8 * k);
        }
        if constexpr (NEED_SUM) {
            sum_q += q4_shfl_xor(it, sum_q, 4);
            sum_q += q4_shfl_xor(it, sum_q, 2);
            sum_q += q4_shfl_xor(it, sum_q, 1);
        }
        if (active) {
            q_lds[8 * u + l8] = (int) wh;
            if (l8 == 0) {
                d_lds[u] = d;
                if constexpr (NEED_SUM) {
                    s_lds[u] = (float) sum_q;
                }
            }
        }
    }
    q4_sync(it);
}

Q4_DEV float q4k_ds4_q4_0_dot_p1(const uint8_t * blk, const int * qu, float su) {
    uint16_t h;
    uint32_t raw[4];
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(__CUDA_ARCH__)
    const uintptr_t addr = reinterpret_cast<uintptr_t>(blk);
    if ((addr & 3u) == 0u) {
        const uint32_t * p  = reinterpret_cast<const uint32_t *>(blk);
        const uint32_t   u0 = __ldg(p + 0);
        const uint32_t   u1 = __ldg(p + 1);
        const uint32_t   u2 = __ldg(p + 2);
        const uint32_t   u3 = __ldg(p + 3);
        const uint16_t   hi = __ldg(reinterpret_cast<const uint16_t *>(blk + 16));
        h      = (uint16_t) (u0 & 0xffffu);
        raw[0] = (u0 >> 16) | (u1 << 16);
        raw[1] = (u1 >> 16) | (u2 << 16);
        raw[2] = (u2 >> 16) | (u3 << 16);
        raw[3] = (u3 >> 16) | ((uint32_t) hi << 16);
    } else if ((addr & 1u) == 0u) {
        h                   = __ldg(reinterpret_cast<const uint16_t *>(blk));
        const uint32_t * p  = reinterpret_cast<const uint32_t *>(blk + 2);
        raw[0] = __ldg(p + 0);
        raw[1] = __ldg(p + 1);
        raw[2] = __ldg(p + 2);
        raw[3] = __ldg(p + 3);
    } else {
        memcpy(&h, blk, 2);
        memcpy(raw, blk + 2, 16);
    }
#else
    memcpy(&h, blk, 2);
    memcpy(raw, blk + 2, 16);
#endif
    int acc = 0;
    Q4_UNROLL
    for (int m = 0; m < 4; ++m) {
        acc = q4_dp4a((int) (raw[m] & 0x0f0f0f0fu), qu[m], acc);
        acc = q4_dp4a((int) ((raw[m] >> 4) & 0x0f0f0f0fu), qu[m + 4], acc);
    }
    return q4_f16_to_f32(h) * ((float) acc - 8.0f * su);
}

Q4_DEV uint32_t q4k_ds4_mxfp4_lut4(uint32_t w, int sh) {
#if defined(Q4_GPU_CUDA) && defined(__CUDA_ARCH__)
    const uint32_t t  = (w >> sh) & 0x0f0f0f0fu;
    const uint32_t s  = (t | (t >> 4)) & 0x00ff00ffu;
    const uint32_t sl = (s | (s >> 8)) & 0xffffu;
    // mq::fp4.twiceE2M1: {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12}
    const uint32_t k0 = 0x03020100u, k1 = 0x0c080604u;
    const uint32_t k2 = 0xfdfeff00u, k3 = 0xf4f8fafcu;
    const uint32_t lo = q4f_perm(k0, k1, sl & 0x7777u);
    const uint32_t hi = q4f_perm(k2, k3, sl & 0x7777u);
    const uint32_t m  = ((t & 0x08080808u) >> 3) * 0xffu;
    return (lo & ~m) | (hi & m);
#else
    uint32_t r = 0u;
    Q4_UNROLL
    for (int j = 0; j < 4; ++j) {
        const uint32_t nib = (w >> (8 * j + sh)) & 15u;
        r |= (uint32_t) (uint8_t) mq::fp4.twiceE2M1[nib] << (8 * j);
    }
    return r;
#endif
}

Q4_DEV float q4k_ds4_mxfp4_dot_p1(const uint8_t * blk, const int * qu) {
    const float d = q4d_e8m0_half(blk[0]);
    uint32_t raw[4];
    memcpy(raw, blk + 1, 16);
    int acc = 0;
    Q4_UNROLL
    for (int m = 0; m < 4; ++m) {
        acc = q4_dp4a((int) q4k_ds4_mxfp4_lut4(raw[m], 0), qu[m], acc);
        acc = q4_dp4a((int) q4k_ds4_mxfp4_lut4(raw[m], 4), qu[m + 4], acc);
    }
    return d * (float) acc;
}

Q4_DEV float q4k_ds4_q3_k_dot_p1(const uint8_t * blk, int i0, const int * qu) {
    const uint8_t * const sc_b = blk + 96;
    const float           d    = q4f_h16(blk + 108);
    const int             si0  = i0 >> 4;
    const int             si1  = si0 + 1;
    auto                  sc_at = [&](int si) -> float {
        const int lo = si < 8 ? (int) (sc_b[si] & 15u) : (int) (sc_b[si - 8] >> 4);
        const int up = (int) ((sc_b[8 + (si & 3)] >> (2 * (si >> 2))) & 3u);
        return d * (float) ((lo | (up << 4)) - 32);
    };
    const float           sc0 = sc_at(si0);
    const float           sc1 = sc_at(si1);
    const int             h   = i0 >> 7;
    const int             k   = (i0 >> 5) & 3;
    const int             sh2 = 2 * k;
    const int             shh = 4 * h + k;
    const uint8_t * const q2p = blk + 32 + 32 * h;
    const uint8_t * const hbp = blk;
    int i0_sum = 0;
    int i1_sum = 0;
    Q4_UNROLL
    for (int m = 0; m < 8; ++m) {
        const uint32_t q2w = q4q_ld32h(q2p + 4 * m);
        const uint32_t hbw = q4q_ld32h(hbp + 4 * m);
        const uint32_t q2  = (q2w >> sh2) & 0x03030303u;
        const uint32_t hb  = (hbw >> shh) & 0x01010101u;
        const int      w4  = (int) (q2 | ((hb ^ 0x01010101u) * 0xfcu));
        if (m < 4) {
            i0_sum = q4_dp4a(w4, qu[m], i0_sum);
        } else {
            i1_sum = q4_dp4a(w4, qu[m], i1_sum);
        }
    }
    return sc0 * (float) i0_sum + sc1 * (float) i1_sum;
}

template <uint32_t TYPE>
Q4_DEV float q4k_ds4_blk_dot_p1(const uint8_t * row, int u, const int * qu, float su) {
    if constexpr (TYPE == q4::T_Q4_0) {
        return q4k_ds4_q4_0_dot_p1(row + (uint64_t) u * 18u, qu, su);
    } else if constexpr (TYPE == q4::T_MXFP4) {
        return q4k_ds4_mxfp4_dot_p1(row + (uint64_t) u * 17u, qu);
    } else if constexpr (TYPE == q4::T_Q3_K) {
        const int      e0   = u << 5;
        const uint64_t boff = (uint64_t) (e0 >> 8) * 110u;
        return q4k_ds4_q3_k_dot_p1(row + boff, e0 & 255, qu);
    } else {
        using D             = q4d<TYPE>;
        using Q             = q4fq<TYPE>;
        const int      e0   = u << 5;
        const uint64_t boff = (uint64_t) (e0 / D::QK) * (uint64_t) D::BYTES;
        const int      i0   = e0 % D::QK;
        int            c[8];
        float          sc[Q::NS];
        float          off = 0.0f;
        Q::run(row + boff, i0, c, sc, off);
        return q4f_unit_dot<Q, 1>(c, sc, off, qu, Q::OFF ? su : 0.0f);
    }
}

// Short-K lane-per-row helpers: Q6_K 8-lane/row phase sum (a0..a3 -> (a0+a2)+(a1+a3)), Q8_0 16-lane/row (a0+a1),
// Q4_0 R-row/warp (LPR=32/R), and sm_80+ m16n8k32 multi-column Q4_K GEMV (4 <= T <= 8).
Q4_DEV float q4k_ds4_q8_0_dot_p1(const uint8_t * blk, const int * qu) {
    const float d = q4_f16_to_f32((uint16_t) q4q_ld16(blk));
    int         acc = 0;
    Q4_UNROLL
    for (int m = 0; m < 8; ++m) {
        acc = q4_dp4a((int) q4q_ld32h(blk + 2 + 4 * m), qu[m], acc);
    }
    return d * (float) acc;
}

template <int LPR>
Q4_DEV float q4ds4_sum_lpr(const q4_item & it, float v) {
    if constexpr (LPR >= 16) v += q4_shfl_xor(it, v, 8);
    if constexpr (LPR >= 8)  v += q4_shfl_xor(it, v, 4);
    if constexpr (LPR >= 4)  v += q4_shfl_xor(it, v, 2);
    if constexpr (LPR >= 2)  v += q4_shfl_xor(it, v, 1);
    return v;
}

Q4_DEV float q4k_ds4_q6k_lpr8_acc(const uint8_t * row, int nb, int lane8,
                                  const int * q_lds, const float * d_lds) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int u0 = lane8; u0 < nb; u0 += 32) {
        a0 = q4_fma(d_lds[u0], q4k_ds4_blk_dot_p1<q4::T_Q6_K>(row, u0, q_lds + 8 * u0, 0.0f), a0);
        if (u0 + 8 < nb) {
            a1 = q4_fma(d_lds[u0 + 8], q4k_ds4_blk_dot_p1<q4::T_Q6_K>(row, u0 + 8, q_lds + 8 * (u0 + 8), 0.0f), a1);
        }
        if (u0 + 16 < nb) {
            a2 = q4_fma(d_lds[u0 + 16], q4k_ds4_blk_dot_p1<q4::T_Q6_K>(row, u0 + 16, q_lds + 8 * (u0 + 16), 0.0f), a2);
        }
        if (u0 + 24 < nb) {
            a3 = q4_fma(d_lds[u0 + 24], q4k_ds4_blk_dot_p1<q4::T_Q6_K>(row, u0 + 24, q_lds + 8 * (u0 + 24), 0.0f), a3);
        }
    }
    return (a0 + a2) + (a1 + a3);
}

// 16-lane/row Q8_0 GEMV (2 rows/warp, a0/a1 phase sum -> q4_sum16(a0+a1), active when (nb & 31) == 16).
template <int NT>
Q4_DEV void q4k_ds4_moe_proj_q8_lpr16_body(const q4_item & it, const q4a_ds4 a) {
    static_assert(NT == 256, "q4k_ds4_moe_proj_q8_lpr16_body: NT is 256");
    const int j = it.by();
    const int t = it.bz();
    if (j >= a.top_k || t >= a.T) return;
    const bool            grouped_in = (a.mode == 2);
    const int             e          = grouped_in ? j : a.sel_in[(size_t) t * (size_t) a.top_k + (size_t) j];
    const uint8_t * const bg =
        (e >= 0 && e < a.n_expert)
            ? (grouped_in ? (a.w_g.data + (uint64_t) e * a.w_g.expert_stride) : q4d_expert(a.w_g, e))
            : nullptr;
    if (bg == nullptr) return;

    const int     n_in  = a.w_g.n_in;
    const int     n_out = a.w_g.n_out;
    const int     nb    = n_in >> 5;
    const float * x_src =
        grouped_in ? (a.x + ((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_in)
                   : (a.x + (size_t) t * (size_t) n_in);

    __shared__ int   q_lds[8 * 256];
    __shared__ float d_lds[256];
    __shared__ float s_lds[256];
    q4k_ds4_quant_lds_q8p1<NT>(it, x_src, n_in, q_lds, d_lds, s_lds);

    const int             r    = it.bx() * 16 + (it.tid() >> 4);
    const int             lane = it.tid() & 15;
    const bool            on   = (r < n_out);
    const uint8_t * const rg   = on ? (bg + (uint64_t) r * a.w_g.row_bytes) : bg;

    float a0 = 0.0f, a1 = 0.0f;
    if (on) {
        for (int u = lane; u < nb; u += 32) {
            a0 = q4_fma(d_lds[u], q4k_ds4_q8_0_dot_p1(rg + (uint64_t) u * 34u, q_lds + 8 * u), a0);
            if (u + 16 < nb) {
                a1 = q4_fma(d_lds[u + 16], q4k_ds4_q8_0_dot_p1(rg + (uint64_t) (u + 16) * 34u, q_lds + 8 * (u + 16)), a1);
            }
        }
    }
    const float v = q4_sum16(it, a0 + a1) * a.w_g.scale;
    if (on && lane == 0) {
        a.out[((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r] = v;
    }
}

// Short-K Q4_0 R-row/warp (LPR = 32 / R) DS4 MoE proj (e.g., R=8, LPR=4 for K=128 -> 100% warp utilization).
template <int NT, int R>
Q4_DEV void q4k_ds4_moe_proj_q40_lpr_body(const q4_item & it, const q4a_ds4 a) {
    static_assert(NT == 256 && (R == 2 || R == 4 || R == 8), "q4k_ds4_moe_proj_q40_lpr_body: invalid R");
    constexpr int LPR      = 32 / R;
    constexpr int CTA_ROWS = (NT / 32) * R;
    const int     j        = it.by();
    const int     t        = it.bz();
    if (j >= a.top_k || t >= a.T) return;
    const bool            grouped_in = (a.mode == 2);
    const int             e          = grouped_in ? j : a.sel_in[(size_t) t * (size_t) a.top_k + (size_t) j];
    const uint8_t * const bg =
        (e >= 0 && e < a.n_expert)
            ? (grouped_in ? (a.w_g.data + (uint64_t) e * a.w_g.expert_stride) : q4d_expert(a.w_g, e))
            : nullptr;
    if (bg == nullptr) return;

    const int     n_in  = a.w_g.n_in;
    const int     n_out = a.w_g.n_out;
    const int     nb    = n_in >> 5;
    const float * x_src =
        grouped_in ? (a.x + ((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_in)
                   : (a.x + (size_t) t * (size_t) n_in);

    __shared__ int   q_lds[8 * 64];
    __shared__ float d_lds[64];
    __shared__ float s_lds[64];
    q4k_ds4_quant_lds_q8p1<NT>(it, x_src, n_in, q_lds, d_lds, s_lds);

    const int             lane32 = it.tid() & 31;
    const int             lane   = lane32 & (LPR - 1);
    const int             r      = it.bx() * CTA_ROWS + (it.tid() >> 5) * R + (lane32 / LPR);
    const bool            on     = (r < n_out);
    const uint8_t * const rg     = on ? (bg + (uint64_t) r * a.w_g.row_bytes) : bg;

    float acc = 0.0f;
    if (on) {
        for (int u = lane; u < nb; u += LPR) {
            acc = q4_fma(d_lds[u], q4k_ds4_q4_0_dot_p1(rg + (uint64_t) u * 18u, q_lds + 8 * u, s_lds[u]), acc);
        }
    }
    const float v = q4ds4_sum_lpr<LPR>(it, acc) * a.w_g.scale;
    if (on && lane == 0) {
        a.out[((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r] = v;
    }
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
Q4_DEV void q4ds4_q4k_scale_u32(uint32_t s0, uint32_t s1, uint32_t s2, int j, int & sc, int & m) {
    if (j < 4) {
        sc = (int) ((s0 >> (8 * j)) & 63u);
        m  = (int) ((s1 >> (8 * j)) & 63u);
    } else {
        const int      k  = j - 4;
        const uint32_t b8 = (s2 >> (8 * k)) & 0xffu;
        const uint32_t b0 = (s0 >> (8 * k)) & 0xffu;
        const uint32_t b4 = (s1 >> (8 * k)) & 0xffu;
        sc                = (int) ((b8 & 15u) | ((b0 >> 6) << 4));
        m                 = (int) ((b8 >> 4) | ((b4 >> 6) << 4));
    }
}

Q4_DEV void q4ds4_quad_transpose_u4(const uint4 & v, int t, uint32_t & r0_lo, uint32_t & r0_hi,
                                    uint32_t & r1_lo, uint32_t & r1_hi) {
    uint32_t       a  = v.x, b = v.y, c = v.z, d = v.w;
    const int      p1 = t & 1;
    const uint32_t s1 = __shfl_xor_sync(0xffffffffu, p1 ? a : b, 1);
    const uint32_t s2 = __shfl_xor_sync(0xffffffffu, p1 ? c : d, 1);
    if (p1) { a = s1; c = s2; } else { b = s1; d = s2; }
    const int      p2 = t >> 1;
    const uint32_t s3 = __shfl_xor_sync(0xffffffffu, p2 ? a : c, 2);
    const uint32_t s4 = __shfl_xor_sync(0xffffffffu, p2 ? b : d, 2);
    if (p2) { a = s3; b = s4; } else { c = s3; d = s4; }
    r0_lo = a; r0_hi = b; r1_lo = c; r1_hi = d;
}

Q4_HD size_t q4a_ds4_moe_proj_q4k_mma_lds(int32_t n_in, int32_t wk) {
    const size_t nsb32 = (size_t) (n_in >> 5);
    return (size_t) (8 * nsb32 * 32) + (size_t) (16 * nsb32 + (size_t) wk * 128u) * sizeof(float);
}

// sm_80+ m16n8k32 multi-column Q4_K GEMV (4 <= T <= 8, n_in <= 4096, (n_in & 255) == 0) for grouped/single-expert proj.
template <int WK>
Q4_DEV void q4k_ds4_moe_proj_q4k_mma_body(const q4_item & it, unsigned char * lds, const q4a_ds4 a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NT    = WK * 32;
    const int     j     = it.by();
    const int     r0b   = it.bx() * 16;
    const int     n_in  = a.w_g.n_in;
    const int     n_out = a.w_g.n_out;
    if (j >= a.top_k || r0b >= n_out || a.T < 1 || a.T > 8 || (n_in & 255) != 0) return;

    const bool            grouped_in = (a.mode == 2);
    const uint8_t * const bg         = grouped_in
                                           ? (a.w_g.data + (uint64_t) j * a.w_g.expert_stride)
                                           : ((a.n_expert == 1) ? q4d_expert(a.w_g, 0) : nullptr);
    if (bg == nullptr) return;

    const int      nsb256 = n_in >> 8;
    const int      nsb32  = n_in >> 5;
    int8_t * const sxq    = reinterpret_cast<int8_t *>(lds);
    float * const  sxd    = reinterpret_cast<float *>(lds + (size_t) 8 * (size_t) nsb32 * 32u);
    float * const  sxsm   = sxd + 8 * nsb32;
    float * const  red    = sxsm + 8 * nsb32;
    const int      tid    = it.tid();
    const int      warp   = tid >> 5;
    const int      lane   = tid & 31;

    const int total_blks = 8 * nsb32;
    for (int idx = tid >> 3; idx < total_blks; idx += (NT >> 3)) {
        const int c   = idx / nsb32;
        const int kb  = idx - c * nsb32;
        const int l8  = tid & 7;
        float     x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        uint32_t  bad = 0u;
        if (c < a.T) {
            const float * xp = grouped_in
                                   ? (a.x + ((size_t) c * (size_t) a.top_k + (size_t) j) * (size_t) n_in + (size_t) (kb * 32 + l8 * 4))
                                   : (a.x + (size_t) c * (size_t) n_in + (size_t) (kb * 32 + l8 * 4));
            q4ds4_ld4f(xp, x0, x1, x2, x3);
            x0 = q4_q8_finite_or_zero(x0, bad);
            x1 = q4_q8_finite_or_zero(x1, bad);
            x2 = q4_q8_finite_or_zero(x2, bad);
            x3 = q4_q8_finite_or_zero(x3, bad);
        }
        float amax = q4_max(q4_max(q4_fabsf(x0), q4_fabsf(x1)), q4_max(q4_fabsf(x2), q4_fabsf(x3)));
        amax = q4_max(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = q4_max(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = q4_max(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        bad |= (uint32_t) __shfl_xor_sync(0xffffffffu, (int) bad, 4);
        bad |= (uint32_t) __shfl_xor_sync(0xffffffffu, (int) bad, 2);
        bad |= (uint32_t) __shfl_xor_sync(0xffffffffu, (int) bad, 1);
        float d = 0.0f, inv = 0.0f;
        if (c < a.T) q4_q8_block_scale(amax, bad, d, inv);
        const float xv[4] = {x0, x1, x2, x3};
        uint32_t    wh    = 0u;
        int         sq    = 0;
        Q4_UNROLL
        for (int k = 0; k < 4; ++k) {
            const int q = (c < a.T) ? q4_q8_quant_val(xv[k], amax, d, inv) : 0;
            sq += q;
            wh |= ((uint32_t) (q & 0xff)) << (8 * k);
        }
        sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        sq += __shfl_xor_sync(0xffffffffu, sq, 2);
        sq += __shfl_xor_sync(0xffffffffu, sq, 1);
        *reinterpret_cast<uint32_t *>(sxq + (size_t) idx * 32u + (size_t) (l8 * 4)) = wh;
        if (l8 == 0) {
            sxd[idx]  = d;
            sxsm[idx] = -d * (float) sq;
        }
    }
    __syncthreads();

    const int             g     = lane >> 2;
    const int             t     = lane & 3;
    const int             qbase = lane & ~3;
    const uint8_t * const w0    = bg + (uint64_t) q4_min(r0b + g, n_out - 1) * a.w_g.row_bytes;
    const uint8_t * const w1    = bg + (uint64_t) q4_min(r0b + g + 8, n_out - 1) * a.w_g.row_bytes;
    const int             c0    = 2 * t;
    const int             c1    = 2 * t + 1;
    const bool            vx    = (g < a.T);
    const int8_t * const  xcol  = sxq + (size_t) (vx ? g : 0) * (size_t) n_in;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
    for (int sb = warp; sb < nsb256; sb += WK) {
        const uint8_t * const b0 = w0 + (size_t) sb * 144u;
        const uint8_t * const b1 = w1 + (size_t) sb * 144u;
        uint4                 hdr;
        memcpy(&hdr, (t & 1) ? b1 : b0, 16);
        const uint32_t dm0   = __shfl_sync(0xffffffffu, hdr.x, qbase);
        const uint32_t sc0_0 = __shfl_sync(0xffffffffu, hdr.y, qbase);
        const uint32_t sc0_1 = __shfl_sync(0xffffffffu, hdr.z, qbase);
        const uint32_t sc0_2 = __shfl_sync(0xffffffffu, hdr.w, qbase);
        const uint32_t dm1   = __shfl_sync(0xffffffffu, hdr.x, qbase + 1);
        const uint32_t sc1_0 = __shfl_sync(0xffffffffu, hdr.y, qbase + 1);
        const uint32_t sc1_1 = __shfl_sync(0xffffffffu, hdr.z, qbase + 1);
        const uint32_t sc1_2 = __shfl_sync(0xffffffffu, hdr.w, qbase + 1);
        const float    d_0   = q4_f16_to_f32((uint16_t) (dm0 & 0xffffu));
        const float    mn_0  = q4_f16_to_f32((uint16_t) (dm0 >> 16));
        const float    d_1   = q4_f16_to_f32((uint16_t) (dm1 & 0xffffu));
        const float    mn_1  = q4_f16_to_f32((uint16_t) (dm1 >> 16));
        Q4_UNROLL
        for (int pair = 0; pair < 4; ++pair) {
            const int             ib0  = pair * 2, ib1 = ib0 + 1;
            const int             kb0  = sb * 8 + ib0, kb1 = kb0 + 1;
            const uint8_t * const qsrc = ((t >> 1) ? b1 : b0) + 16 + 32 * pair + 16 * (t & 1);
            uint4                 qv;
            memcpy(&qv, qsrc, 16);
            uint32_t r0_lo, r0_hi, r1_lo, r1_hi;
            q4ds4_quad_transpose_u4(qv, t, r0_lo, r0_hi, r1_lo, r1_hi);

            const uint32_t xb0 = vx ? *reinterpret_cast<const uint32_t *>(xcol + (size_t) kb0 * 32u + 4 * t) : 0u;
            const uint32_t xb1 = vx ? *reinterpret_cast<const uint32_t *>(xcol + (size_t) kb0 * 32u + 16 + 4 * t) : 0u;
            int            id0 = 0, id1 = 0, id2 = 0, id3 = 0;
            q4ds4_s80_mma_s8(id0, id1, id2, id3, r0_lo & 0x0f0f0f0fu, r1_lo & 0x0f0f0f0fu,
                             r0_hi & 0x0f0f0f0fu, r1_hi & 0x0f0f0f0fu, xb0, xb1);
            int s0, m0, s1, m1;
            q4ds4_q4k_scale_u32(sc0_0, sc0_1, sc0_2, ib0, s0, m0);
            q4ds4_q4k_scale_u32(sc1_0, sc1_1, sc1_2, ib0, s1, m1);
            const float xdc0 = sxd[c0 * nsb32 + kb0], xdc1 = sxd[c1 * nsb32 + kb0];
            const float xsc0 = sxsm[c0 * nsb32 + kb0], xsc1 = sxsm[c1 * nsb32 + kb0];
            f0 = q4_fma(xdc0 * (d_0 * (float) s0), (float) id0, q4_fma(xsc0, mn_0 * (float) m0, f0));
            f1 = q4_fma(xdc1 * (d_0 * (float) s0), (float) id1, q4_fma(xsc1, mn_0 * (float) m0, f1));
            f2 = q4_fma(xdc0 * (d_1 * (float) s1), (float) id2, q4_fma(xsc0, mn_1 * (float) m1, f2));
            f3 = q4_fma(xdc1 * (d_1 * (float) s1), (float) id3, q4_fma(xsc1, mn_1 * (float) m1, f3));

            const uint32_t xhb0 = vx ? *reinterpret_cast<const uint32_t *>(xcol + (size_t) kb1 * 32u + 4 * t) : 0u;
            const uint32_t xhb1 = vx ? *reinterpret_cast<const uint32_t *>(xcol + (size_t) kb1 * 32u + 16 + 4 * t) : 0u;
            id0 = id1 = id2 = id3 = 0;
            q4ds4_s80_mma_s8(id0, id1, id2, id3, (r0_lo >> 4) & 0x0f0f0f0fu, (r1_lo >> 4) & 0x0f0f0f0fu,
                             (r0_hi >> 4) & 0x0f0f0f0fu, (r1_hi >> 4) & 0x0f0f0f0fu, xhb0, xhb1);
            q4ds4_q4k_scale_u32(sc0_0, sc0_1, sc0_2, ib1, s0, m0);
            q4ds4_q4k_scale_u32(sc1_0, sc1_1, sc1_2, ib1, s1, m1);
            const float xdc0h = sxd[c0 * nsb32 + kb1], xdc1h = sxd[c1 * nsb32 + kb1];
            const float xsc0h = sxsm[c0 * nsb32 + kb1], xsc1h = sxsm[c1 * nsb32 + kb1];
            f0 = q4_fma(xdc0h * (d_0 * (float) s0), (float) id0, q4_fma(xsc0h, mn_0 * (float) m0, f0));
            f1 = q4_fma(xdc1h * (d_0 * (float) s0), (float) id1, q4_fma(xsc1h, mn_0 * (float) m0, f1));
            f2 = q4_fma(xdc0h * (d_1 * (float) s1), (float) id2, q4_fma(xsc0h, mn_1 * (float) m1, f2));
            f3 = q4_fma(xdc1h * (d_1 * (float) s1), (float) id3, q4_fma(xsc1h, mn_1 * (float) m1, f3));
        }
    }

    float * const my_red     = red + warp * 128;
    my_red[g * 8 + c0]       = f0;
    my_red[g * 8 + c1]       = f1;
    my_red[(g + 8) * 8 + c0] = f2;
    my_red[(g + 8) * 8 + c1] = f3;
    __syncthreads();
    if (warp == 0) {
        float s0 = f0, s1 = f1, s2 = f2, s3 = f3;
        Q4_UNROLL
        for (int q = 1; q < WK; ++q) {
            const float * o = red + q * 128;
            s0 += o[g * 8 + c0];
            s1 += o[g * 8 + c1];
            s2 += o[(g + 8) * 8 + c0];
            s3 += o[(g + 8) * 8 + c1];
        }
        const int r0 = r0b + g, r1 = r0b + g + 8;
        if (r0 < n_out) {
            if (c0 < a.T) a.out[((size_t) c0 * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r0] = s0 * a.w_g.scale;
            if (c1 < a.T) a.out[((size_t) c1 * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r0] = s1 * a.w_g.scale;
        }
        if (r1 < n_out) {
            if (c0 < a.T) a.out[((size_t) c0 * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r1] = s2 * a.w_g.scale;
            if (c1 < a.T) a.out[((size_t) c1 * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r1] = s3 * a.w_g.scale;
        }
    }
#else
    (void) it; (void) lds; (void) a;
#endif
}
#endif

// Fast 32-row/CTA, 8-lane/row, P=1 Q8_1 static-SMEM MoE gate+up+clamped-SwiGLU (zero dynamic LDS).
// MAX_NB = 160 (n_in <= 5120) or 256 (n_in <= 8192) keeps static LDS compact for higher wave occupancy.
template <int NT, uint32_t TYPE, int MAX_NB = 256>
Q4_DEV void q4k_ds4_moe_gu_clamp_fast_body(const q4_item & it, const q4a_ds4 a) {
    static_assert(NT == 256, "q4k_ds4_moe_gu_clamp_fast_body: NT is 256");
    static_assert(MAX_NB == 160 || MAX_NB == 256, "q4k_ds4_moe_gu_clamp_fast_body: MAX_NB is 160 or 256");
    const int j = it.by();
    const int t = it.bz();
    if (j >= a.top_k || t >= a.T) return;
    const int             e     = a.sel_in[(size_t) t * (size_t) a.top_k + (size_t) j];
    const bool            fused = (a.w_u.data == nullptr && a.w_u.experts == nullptr);
    const uint8_t * const bg    = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_g, e) : nullptr;
    const uint8_t * const bu    = fused ? bg : ((e >= 0 && e < a.n_expert) ? q4d_expert(a.w_u, e) : nullptr);
    if (bg == nullptr || bu == nullptr) return;

    const int      n_in  = a.w_g.n_in;
    const int      n_out = fused ? (a.w_g.n_out >> 1) : a.w_g.n_out;
    const int      nb    = n_in >> 5;
    const uint64_t rb_g  = a.w_g.row_bytes;
    const uint64_t rb_u  = fused ? a.w_g.row_bytes : a.w_u.row_bytes;
    const float    sc_g  = a.w_g.scale;
    const float    sc_u  = fused ? a.w_g.scale : a.w_u.scale;
    const float *  x_src = a.x + (size_t) t * (size_t) n_in;

    constexpr bool kNeedSum =
        (TYPE == q4::T_Q4_0) || (TYPE == q4::T_Q4_K) || (TYPE == q4::T_Q5_K) ||
        (TYPE == q4::T_Q4_1) || (TYPE == q4::T_Q5_1);
    __shared__ int   q_lds[8 * MAX_NB];
    __shared__ float d_lds[MAX_NB];
    __shared__ float s_lds[kNeedSum ? MAX_NB : 1];
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU) && defined(__HIP_DEVICE_COMPILE__)
    __shared__ uint32_t s_tp[TYPE == q4::T_IQ1_S ? 2048 : 1];
    __shared__ uint64_t s_g256[TYPE == q4::T_IQ2_XXS ? 256 : 1];
    __shared__ uint32_t s_g3[TYPE == q4::T_IQ3_XXS ? 256 : 1];
    if constexpr (TYPE == q4::T_IQ1_S) {
        for (int i = it.tid(); i < 2048; i += NT) {
            s_tp[i] = mq::packed.ternaryPairs[i];
        }
    } else if constexpr (TYPE == q4::T_IQ2_XXS) {
        s_g256[it.tid()] = mq::grids.twoRows256[it.tid()];
    } else if constexpr (TYPE == q4::T_IQ3_XXS) {
        s_g3[it.tid()] = mq::grids.threeRows256[it.tid()];
    }
#endif
    q4k_ds4_quant_lds_q8p1<NT, kNeedSum>(it, x_src, n_in, q_lds, d_lds, s_lds);

    const int             r    = it.bx() * 32 + (it.tid() >> 3);
    const int             lane = it.tid() & 7;
    const bool            on   = (r < n_out);
    const uint8_t * const rg   = on ? (bg + (uint64_t) r * rb_g) : bg;
    const uint8_t * const ru   = on ? (bu + (uint64_t) (fused ? (r + n_out) : r) * rb_u) : bu;

    float ag = 0.0f;
    float au = 0.0f;
    if (on) {
        if constexpr (TYPE == q4::T_Q6_K) {
            ag = q4k_ds4_q6k_lpr8_acc(rg, nb, lane, q_lds, d_lds);
            au = q4k_ds4_q6k_lpr8_acc(ru, nb, lane, q_lds, d_lds);
        } else {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU) && defined(__HIP_DEVICE_COMPILE__)
            if constexpr (TYPE == q4::T_IQ1_S) {
                for (int u = lane; u < nb; u += 8) {
                    const float du = d_lds[u];
                    if (du == 0.0f) continue;
                    const uint64_t sb_off = (uint64_t) (u >> 3) * 50u;
                    const int      ib     = u & 7;
                    const uint8_t * const bg_b = rg + sb_off;
                    const uint8_t * const bu_b = ru + sb_off;
                    const uint32_t hg    = q4q_ld16(bg_b + 34 + 2 * ib);
                    const uint32_t idxg  = q4f_ld32_u16_fast(bg_b + 2 + 4 * ib);
                    const uint32_t hu    = q4q_ld16(bu_b + 34 + 2 * ib);
                    const uint32_t idxu  = q4f_ld32_u16_fast(bu_b + 2 + 4 * ib);
                    const float    scg   = q4f_h16(bg_b) * (float) (int) (2u * ((hg >> 12) & 7u) + 1u) * 0.125f;
                    const float    scu   = q4f_h16(bu_b) * (float) (int) (2u * ((hu >> 12) & 7u) + 1u) * 0.125f;
                    const bool     negg  = (hg & 0x8000u) != 0u;
                    const bool     negu  = (hu & 0x8000u) != 0u;
                    const q4f_w4   q0    = q4f_ld16(q_lds + 8 * u);
                    const q4f_w4   q1    = q4f_ld16(q_lds + 8 * u + 4);
                    const int      qv[8] = {(int) q0.v[0], (int) q0.v[1], (int) q0.v[2], (int) q0.v[3],
                                            (int) q1.v[0], (int) q1.v[1], (int) q1.v[2], (int) q1.v[3]};
                    int ig = 0, iu = 0;
                    Q4_UNROLL
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t gg = s_tp[((idxg >> (8 * l)) & 0xffu) | (((hg >> (3 * l)) & 7u) << 8)];
                        ig = q4_dp4a((int) q4f_iq1_codes((gg << 3) & 0x78787878u, negg), qv[2 * l], ig);
                        ig = q4_dp4a((int) q4f_iq1_codes((gg >> 1) & 0x78787878u, negg), qv[2 * l + 1], ig);
                        const uint32_t gu = s_tp[((idxu >> (8 * l)) & 0xffu) | (((hu >> (3 * l)) & 7u) << 8)];
                        iu = q4_dp4a((int) q4f_iq1_codes((gu << 3) & 0x78787878u, negu), qv[2 * l], iu);
                        iu = q4_dp4a((int) q4f_iq1_codes((gu >> 1) & 0x78787878u, negu), qv[2 * l + 1], iu);
                    }
                    ag = q4_fma(du * scg, (float) ig, ag);
                    au = q4_fma(du * scu, (float) iu, au);
                }
            } else if constexpr (TYPE == q4::T_IQ2_XXS) {
                for (int u = lane; u < nb; u += 8) {
                    const float du = d_lds[u];
                    if (du == 0.0f) continue;
                    const uint64_t sb_off = (uint64_t) (u >> 3) * 66u;
                    const uint64_t g_off  = sb_off + 2u + (uint64_t) (u & 7) * 8u;
                    const uint32_t idxg   = q4f_ld32_u16_fast(rg + g_off);
                    const uint32_t auxg   = q4f_ld32_u16_fast(rg + g_off + 4u);
                    const uint32_t idxu   = q4f_ld32_u16_fast(ru + g_off);
                    const uint32_t auxu   = q4f_ld32_u16_fast(ru + g_off + 4u);
                    const float    scg    = q4f_h16(rg + sb_off) * (0.5f + (float) (auxg >> 28)) * 0.25f;
                    const float    scu    = q4f_h16(ru + sb_off) * (0.5f + (float) (auxu >> 28)) * 0.25f;
                    const q4f_w4   q0     = q4f_ld16(q_lds + 8 * u);
                    const q4f_w4   q1     = q4f_ld16(q_lds + 8 * u + 4);
                    const int      qv[8]  = {(int) q0.v[0], (int) q0.v[1], (int) q0.v[2], (int) q0.v[3],
                                             (int) q1.v[0], (int) q1.v[1], (int) q1.v[2], (int) q1.v[3]};
                    int ig = 0, iu = 0;
                    Q4_UNROLL
                    for (int l = 0; l < 4; ++l) {
                        const uint64_t gg  = s_g256[(idxg >> (8 * l)) & 0xffu];
                        const uint32_t s7g = (auxg >> (7 * l)) & 127u;
                        const uint32_t sgg = s7g | (((uint32_t) __builtin_popcount(s7g) & 1u) << 7);
                        ig = q4_dp4a((int) q4f_signed4((uint32_t) gg, sgg), qv[2 * l], ig);
                        ig = q4_dp4a((int) q4f_signed4((uint32_t) (gg >> 32), sgg >> 4), qv[2 * l + 1], ig);
                        const uint64_t gu  = s_g256[(idxu >> (8 * l)) & 0xffu];
                        const uint32_t s7u = (auxu >> (7 * l)) & 127u;
                        const uint32_t sgu = s7u | (((uint32_t) __builtin_popcount(s7u) & 1u) << 7);
                        iu = q4_dp4a((int) q4f_signed4((uint32_t) gu, sgu), qv[2 * l], iu);
                        iu = q4_dp4a((int) q4f_signed4((uint32_t) (gu >> 32), sgu >> 4), qv[2 * l + 1], iu);
                    }
                    ag = q4_fma(du * scg, (float) ig, ag);
                    au = q4_fma(du * scu, (float) iu, au);
                }
            } else if constexpr (TYPE == q4::T_IQ3_XXS) {
                for (int u = lane; u < nb; u += 8) {
                    const float du = d_lds[u];
                    if (du == 0.0f) continue;
                    const uint64_t sb_off = (uint64_t) (u >> 3) * 98u;
                    const int      ib     = u & 7;
                    const float    dg     = q4_f16_to_f32(q4f_gld16_u16(rg + sb_off));
                    const uint64_t qg64   = q4f_gld64_u16(rg + sb_off + 2u + 8u * (uint64_t) ib);
                    const uint32_t auxg   = q4f_ld32_u16_fast(rg + sb_off + 66u + 4u * (uint64_t) ib);
                    const float    du_w   = q4_f16_to_f32(q4f_gld16_u16(ru + sb_off));
                    const uint64_t qu64   = q4f_gld64_u16(ru + sb_off + 2u + 8u * (uint64_t) ib);
                    const uint32_t auxu   = q4f_ld32_u16_fast(ru + sb_off + 66u + 4u * (uint64_t) ib);
                    const float    scg    = dg * (0.5f + (float) (auxg >> 28)) * 0.5f;
                    const float    scu    = du_w * (0.5f + (float) (auxu >> 28)) * 0.5f;
                    const q4f_w4   q0     = q4f_ld16(q_lds + 8 * u);
                    const q4f_w4   q1     = q4f_ld16(q_lds + 8 * u + 4);
                    const int      qv[8]  = {(int) q0.v[0], (int) q0.v[1], (int) q0.v[2], (int) q0.v[3],
                                             (int) q1.v[0], (int) q1.v[1], (int) q1.v[2], (int) q1.v[3]};
                    const uint32_t qg0 = (uint32_t) qg64, qg1 = (uint32_t) (qg64 >> 32);
                    const uint32_t qu0 = (uint32_t) qu64, qu1 = (uint32_t) (qu64 >> 32);
                    int ig = 0, iu = 0;
                    Q4_UNROLL
                    for (int l = 0; l < 4; ++l) {
                        const uint32_t s7g = (auxg >> (7 * l)) & 127u;
                        const uint32_t sgg = s7g | (((uint32_t) __builtin_popcount(s7g) & 1u) << 7);
                        const uint32_t qgw = (l < 2) ? qg0 : qg1;
                        const int      sh  = 16 * (l & 1);
                        ig = q4_dp4a((int) q4f_signed4(s_g3[(qgw >> sh) & 0xffu], sgg), qv[2 * l], ig);
                        ig = q4_dp4a((int) q4f_signed4(s_g3[(qgw >> (sh + 8)) & 0xffu], sgg >> 4), qv[2 * l + 1], ig);
                        const uint32_t s7u = (auxu >> (7 * l)) & 127u;
                        const uint32_t sgu = s7u | (((uint32_t) __builtin_popcount(s7u) & 1u) << 7);
                        const uint32_t quw = (l < 2) ? qu0 : qu1;
                        iu = q4_dp4a((int) q4f_signed4(s_g3[(quw >> sh) & 0xffu], sgu), qv[2 * l], iu);
                        iu = q4_dp4a((int) q4f_signed4(s_g3[(quw >> (sh + 8)) & 0xffu], sgu >> 4), qv[2 * l + 1], iu);
                    }
                    ag = q4_fma(du * scg, (float) ig, ag);
                    au = q4_fma(du * scu, (float) iu, au);
                }
            } else {
                for (int u = lane; u < nb; u += 8) {
                    const int * const qu = q_lds + 8 * u;
                    const float       du = d_lds[u];
                    const float       su = kNeedSum ? s_lds[u] : 0.0f;
                    ag                   = q4_fma(du, q4k_ds4_blk_dot_p1<TYPE>(rg, u, qu, su), ag);
                    au                   = q4_fma(du, q4k_ds4_blk_dot_p1<TYPE>(ru, u, qu, su), au);
                }
            }
#else
            for (int u = lane; u < nb; u += 8) {
                const int * const qu = q_lds + 8 * u;
                const float       du = d_lds[u];
                const float       su = kNeedSum ? s_lds[u] : 0.0f;
                ag                   = q4_fma(du, q4k_ds4_blk_dot_p1<TYPE>(rg, u, qu, su), ag);
                au                   = q4_fma(du, q4k_ds4_blk_dot_p1<TYPE>(ru, u, qu, su), au);
            }
#endif
        }
    }
    float gv = q4ds4_sum8(it, ag) * sc_g;
    float uv = q4ds4_sum8(it, au) * sc_u;
    if (on && lane == 0) {
        if (a.swiglu_lim > 0.0f) {
            if (gv > a.swiglu_lim) gv = a.swiglu_lim;
            if (uv > a.swiglu_lim) uv = a.swiglu_lim;
            if (uv < -a.swiglu_lim) uv = -a.swiglu_lim;
        }
        a.out[((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r] =
            gv * q4x_sigmoid(gv) * uv;
    }
}

// Fast 32-row/CTA, 8-lane/row, P=1 Q8_1 static-SMEM grouped/MoE projection (zero dynamic LDS).
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_ds4_moe_proj_fast_body(const q4_item & it, const q4a_ds4 a) {
    static_assert(NT == 256, "q4k_ds4_moe_proj_fast_body: NT is 256");
    const int j = it.by();
    const int t = it.bz();
    if (j >= a.top_k || t >= a.T) return;
    const bool            grouped_in = (a.mode == 2);
    const int             e          = grouped_in ? j : a.sel_in[(size_t) t * (size_t) a.top_k + (size_t) j];
    const uint8_t * const bg =
        (e >= 0 && e < a.n_expert)
            ? (grouped_in ? (a.w_g.data + (uint64_t) e * a.w_g.expert_stride) : q4d_expert(a.w_g, e))
            : nullptr;
    if (bg == nullptr) return;

    const int     n_in  = a.w_g.n_in;
    const int     n_out = a.w_g.n_out;
    const int     nb    = n_in >> 5;
    const float * x_src =
        grouped_in ? (a.x + ((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_in)
                   : (a.x + (size_t) t * (size_t) n_in);

    __shared__ int   q_lds[8 * 256];
    __shared__ float d_lds[256];
    __shared__ float s_lds[256];
    q4k_ds4_quant_lds_q8p1<NT>(it, x_src, n_in, q_lds, d_lds, s_lds);

    const int             r    = it.bx() * 32 + (it.tid() >> 3);
    const int             lane = it.tid() & 7;
    const bool            on   = (r < n_out);
    const uint8_t * const rg   = on ? (bg + (uint64_t) r * a.w_g.row_bytes) : bg;

    float acc = 0.0f;
    if (on) {
        if constexpr (TYPE == q4::T_Q6_K) {
            acc = q4k_ds4_q6k_lpr8_acc(rg, nb, lane, q_lds, d_lds);
        } else {
            for (int u = lane; u < nb; u += 8) {
                acc = q4_fma(d_lds[u], q4k_ds4_blk_dot_p1<TYPE>(rg, u, q_lds + 8 * u, s_lds[u]), acc);
            }
        }
    }
    const float v = q4ds4_sum8(it, acc) * a.w_g.scale;
    if (on && lane == 0) {
        a.out[((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_out + (size_t) r] = v;
    }
}

// Fast 32-row/CTA, 8-lane/row, P=1 Q8_1 static-SMEM MoE down-projection + weighted sum (mode == 1).
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_ds4_moe_down_fast_body(const q4_item & it, const q4a_ds4 a) {
    static_assert(NT == 256, "q4k_ds4_moe_down_fast_body: NT is 256");
    const int t = it.by();
    if (t >= a.T) return;
    const int  n_in  = a.w_g.n_in;
    const int  n_out = a.w_g.n_out;
    const int  nb    = n_in >> 5;
    const int  r     = it.bx() * 32 + (it.tid() >> 3);
    const int  lane  = it.tid() & 7;
    const bool on    = (r < n_out);

    __shared__ int   q_lds[8 * 256];
    __shared__ float d_lds[256];
    __shared__ float s_lds[256];

    float acc = (on && lane == 0 && a.x2 != nullptr) ? a.x2[(size_t) t * (size_t) n_out + (size_t) r] : 0.0f;

    for (int j = 0; j < a.top_k; ++j) {
        const int             e  = a.sel_in[(size_t) t * (size_t) a.top_k + (size_t) j];
        const uint8_t * const bg = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_g, e) : nullptr;
        if (bg == nullptr) continue;
        const float * x_src = a.x + ((size_t) t * (size_t) a.top_k + (size_t) j) * (size_t) n_in;
        if (j > 0) q4_sync(it);
        q4k_ds4_quant_lds_q8p1<NT>(it, x_src, n_in, q_lds, d_lds, s_lds);

        float dot = 0.0f;
        if (on) {
            const uint8_t * const row = bg + (uint64_t) r * a.w_g.row_bytes;
            if constexpr (TYPE == q4::T_Q6_K) {
                dot = q4k_ds4_q6k_lpr8_acc(row, nb, lane, q_lds, d_lds);
            } else {
                for (int u = lane; u < nb; u += 8) {
                    dot = q4_fma(d_lds[u], q4k_ds4_blk_dot_p1<TYPE>(row, u, q_lds + 8 * u, s_lds[u]), dot);
                }
            }
        }
        const float d = q4ds4_sum8(it, dot) * a.w_g.scale;
        if (on && lane == 0) {
            const float wt = a.scores[(size_t) t * (size_t) a.top_k + (size_t) j];
            acc            = q4_fma(wt, d, acc);
        }
    }
    if (on && lane == 0) {
        a.out[(size_t) t * (size_t) n_out + (size_t) r] = acc;
    }
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
Q4_HD uint64_t q4k_ds4_down_par_qrow_floats(int32_t n_in) {
    const uint64_t nb = (uint64_t) (n_in >> 5);
    return (10ull * nb + 3ull) & ~3ull;
}

template <int NT>
Q4_DEV void q4k_ds4_quant_q8p1_rows_body(const q4_item & it, const float * x_base, int32_t n_in, int32_t n_slots,
                                         float * q_buf, uint64_t q_row_f) {
    static_assert(NT == 256, "q4k_ds4_quant_q8p1_rows_body: NT is 256");
    const int sl = it.bx();
    if (sl >= n_slots) return;
    const int     nb    = n_in >> 5;
    const int     u0    = it.tid() >> 3;
    const int     l8    = it.tid() & 7;
    constexpr int USTEP = NT >> 3;
    float * const row_f = q_buf + (size_t) sl * (size_t) q_row_f;
    int * const   q_dst = reinterpret_cast<int *>(row_f);
    float * const d_dst = row_f + (size_t) (8 * nb);
    float * const s_dst = row_f + (size_t) (9 * nb);
    const float * x     = x_base + (size_t) sl * (size_t) n_in;
    for (int b0 = 0; b0 < nb; b0 += USTEP) {
        const int  u      = b0 + u0;
        const bool active = (u < nb);
        float    x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
        uint32_t bad = 0u;
        if (active) {
            q4ds4_ld4f(x + (size_t) (u * 32 + l8 * 4), x0, x1, x2, x3);
            x0 = q4_q8_finite_or_zero(x0, bad);
            x1 = q4_q8_finite_or_zero(x1, bad);
            x2 = q4_q8_finite_or_zero(x2, bad);
            x3 = q4_q8_finite_or_zero(x3, bad);
        }
        float amax = q4_max(q4_max(q4_fabsf(x0), q4_fabsf(x1)), q4_max(q4_fabsf(x2), q4_fabsf(x3)));
        amax       = q4_max(amax, q4_shfl_xor(it, amax, 4));
        amax       = q4_max(amax, q4_shfl_xor(it, amax, 2));
        amax       = q4_max(amax, q4_shfl_xor(it, amax, 1));
        bad       |= (uint32_t) q4_shfl_xor(it, (int) bad, 4);
        bad       |= (uint32_t) q4_shfl_xor(it, (int) bad, 2);
        bad       |= (uint32_t) q4_shfl_xor(it, (int) bad, 1);
        float d = 0.0f, inv = 0.0f;
        q4_q8_block_scale(amax, bad, d, inv);
        const float xv[4] = {x0, x1, x2, x3};
        uint32_t    wh    = 0u;
        int         sum_q = 0;
        Q4_UNROLL
        for (int k = 0; k < 4; ++k) {
            const int q = q4_q8_quant_val(xv[k], amax, d, inv);
            sum_q += q;
            wh |= ((uint32_t) (q & 0xff)) << (8 * k);
        }
        sum_q += q4_shfl_xor(it, sum_q, 4);
        sum_q += q4_shfl_xor(it, sum_q, 2);
        sum_q += q4_shfl_xor(it, sum_q, 1);
        if (active) {
            q_dst[8 * u + l8] = (int) wh;
            if (l8 == 0) {
                d_dst[u] = d;
                s_dst[u] = (float) sum_q;
            }
        }
    }
}

// Grid-parallel (row_tile, expert_slot, token) DS4 moe_down partial GEMV (16 rows/CTA, 16 lanes/row, zero SMEM).
template <int NT, uint32_t TYPE>
Q4_DEV void q4k_ds4_moe_down_part_body(const q4_item & it, const q4a_ds4 a, int32_t t0, int32_t tc,
                                       const float * q_buf, uint64_t q_row_f, float * p_buf) {
    static_assert(NT == 256, "q4k_ds4_moe_down_part_body: NT is 256");
    const int n_in  = a.w_g.n_in;
    const int n_out = a.w_g.n_out;
    const int nb    = n_in >> 5;
    const int j     = it.by();
    const int t_loc = it.bz();
    const int r0    = it.bx() * 16;
    if (j >= a.top_k || t_loc >= tc || r0 >= n_out) return;
    const int             r        = r0 + (it.tid() >> 4);
    const int             l16      = it.tid() & 15;
    const bool            on       = (r < n_out);
    const int             t        = t0 + t_loc;
    const size_t          slot_loc = (size_t) t_loc * (size_t) a.top_k + (size_t) j;
    const size_t          slot     = (size_t) t * (size_t) a.top_k + (size_t) j;
    const int             e        = a.sel_in[slot];
    const uint8_t * const bg       = (e >= 0 && e < a.n_expert) ? q4d_expert(a.w_g, e) : nullptr;
    if (bg == nullptr) {
        if (on && l16 == 0) {
            p_buf[slot_loc * (size_t) n_out + (size_t) r] = 0.0f;
        }
        return;
    }
    const float * const   row_f = q_buf + slot_loc * (size_t) q_row_f;
    const int * const     q_row = reinterpret_cast<const int *>(row_f);
    const float * const   d_row = row_f + (size_t) (8 * nb);
    const float * const   s_row = row_f + (size_t) (9 * nb);
    float dot = 0.0f;
    if (on) {
        const uint8_t * const row = bg + (uint64_t) r * a.w_g.row_bytes;
        for (int u = l16; u < nb; u += 16) {
            dot = q4_fma(d_row[u], q4k_ds4_blk_dot_p1<TYPE>(row, u, q_row + 8 * u, s_row[u]), dot);
        }
    }
    const float d = q4_sum16(it, dot) * a.w_g.scale;
    if (on && l16 == 0) {
        p_buf[slot_loc * (size_t) n_out + (size_t) r] = d;
    }
}

template <int NT>
Q4_DEV void q4k_ds4_moe_down_reduce_body(const q4_item & it, const q4a_ds4 a, int32_t t0, int32_t tc,
                                         const float * p_buf) {
    static_assert(NT == 256, "q4k_ds4_moe_down_reduce_body: NT is 256");
    const int r     = it.bx() * NT + it.tid();
    const int t_loc = it.by();
    const int n_out = a.w_g.n_out;
    if (r >= n_out || t_loc >= tc) return;
    const int t   = t0 + t_loc;
    float     acc = (a.x2 != nullptr) ? a.x2[(size_t) t * (size_t) n_out + (size_t) r] : 0.0f;
    for (int j = 0; j < a.top_k; ++j) {
        const size_t slot_loc = (size_t) t_loc * (size_t) a.top_k + (size_t) j;
        const size_t slot     = (size_t) t * (size_t) a.top_k + (size_t) j;
        acc = q4_fma(a.scores[slot], p_buf[slot_loc * (size_t) n_out + (size_t) r], acc);
    }
    a.out[(size_t) t * (size_t) n_out + (size_t) r] = acc;
}
#endif
#endif

// 19. GPU Engram row decode / valid masking (bit-exact with ds4_decode_mxfp8_row_gpu_host):
//     mode == 1: decode raw MXFP8 bytes (a.raw_u8 [T rows][E/32 * 33]) -> a.out [T][E], zeroing rows where a.x[r] == 0.
//     mode == 0: mask already-decoded FP32 rows a.out [T][E] in place where a.x[r] == 0.
template <int NT>
Q4_DEV void q4k_ds4_engram_decode_body(const q4_item & it, unsigned char * lds, const q4a_ds4 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ds4_engram_decode_body: NT multiple of 64");
    (void) lds;
    const int32_t d = it.bx() * NT + it.tid();
    const int32_t r = it.by();
    if (r >= a.T || d >= a.E) return;
    const bool valid = (a.x == nullptr) || (a.x[r] != 0.0f);
    float * const dst = a.out + (size_t) r * (size_t) a.E;
    if (!valid) {
        dst[d] = 0.0f;
        return;
    }
    if (a.mode == 0) {
        return;
    }
    const uint64_t rb    = (uint64_t) (a.E >> 5) * 33ull;
    const uint8_t * blk  = a.raw_u8 + (uint64_t) r * rb + (uint64_t) (d >> 5) * 33ull;
    const uint8_t   sb   = blk[0];
    float           sc   = 0.0f;
    if (sb == 0xffu) {
        sc = 0.0f;
    } else if (sb == 0u) {
        sc = q4x_f32(0x00400000u);  // 2^-127
    } else {
        sc = q4x_f32((uint32_t) sb << 23);
    }
    const uint8_t b    = blk[1 + (d & 31)];
    const float   sign = (b & 0x80u) ? -1.0f : 1.0f;
    const int     exp  = (int) ((b >> 3) & 0x0fu);
    const int     mant = (int) (b & 0x07u);
    float         v    = 0.0f;
    if (exp == 0) {
        v = (float) mant * 0.001953125f;
    } else if (exp == 15 && mant == 7) {
        v = 0.0f;
    } else {
        v = (1.0f + (float) mant * 0.125f) * q4x_f32((uint32_t) (exp + 120) << 23);
    }
    dst[d] = sign * v * sc;
}

// 20. Batched MoE row gather: out[m, 0..E) = x[sel_in[m], 0..E) for m in [0..T).
template <int NT>
Q4_DEV void q4k_ds4_gather_rows_body(const q4_item & it, const q4a_ds4 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ds4_gather_rows_body: NT multiple of 64");
    const int32_t m = it.by();
    const int32_t d = it.bx() * NT + it.tid();
    if (m >= a.T || d >= a.E) return;
    const int32_t src_row = a.sel_in[m];
    a.out[(size_t) m * (size_t) a.E + (size_t) d] = a.x[(size_t) src_row * (size_t) a.E + (size_t) d];
}

// 21. Batched MoE weighted scatter-add (distinct sel_in[0..T-1] within one expert):
//     out[sel_in[m], 0..E) += w[m] * x[m, 0..E) for m in [0..T).
template <int NT>
Q4_DEV void q4k_ds4_scatter_add_rows_body(const q4_item & it, const q4a_ds4 a) {
    static_assert(NT % 64 == 0 && NT <= Q4_NT_MAX, "q4k_ds4_scatter_add_rows_body: NT multiple of 64");
    const int32_t m = it.by();
    const int32_t d = it.bx() * NT + it.tid();
    if (m >= a.T || d >= a.E) return;
    const int32_t dst_row = a.sel_in[m];
    const float   wt      = (a.w != nullptr) ? a.w[m] : 1.0f;
    a.out[(size_t) dst_row * (size_t) a.E + (size_t) d] +=
        wt * a.x[(size_t) m * (size_t) a.E + (size_t) d];
}

#if !defined(__METAL_VERSION__) && !defined(Q4_GPU_SYCL)
struct q4g_ds4_dispatch_counts {
    uint64_t sparse_attn_tc        = 0u;
    uint64_t sparse_attn_scalar    = 0u;
    uint64_t index_score_fast_dp4a = 0u;
    uint64_t index_score_fast_f32  = 0u;
    uint64_t index_score_generic   = 0u;
    uint64_t cand_blocks_radix     = 0u;
    uint64_t cand_blocks_generic   = 0u;
};
q4g_ds4_dispatch_counts q4g_ds4_get_dispatch_counts();
void q4g_ds4_ext(q4g_stream_t s, const q4a_ds4 & a, float * scratch = nullptr, uint64_t scratch_floats = 0);
void q4g_ds4_check();
#endif
