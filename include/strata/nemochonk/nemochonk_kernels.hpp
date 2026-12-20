#pragma once
// =============================================================================
// engine/include/strata/nemochonk/nemochonk_kernels.hpp
//
// Strata NemoChonk Kernel Interfaces, Hardware Architecture Traits
// (NVIDIA sm_60..sm_121 & AMD HIP gfx906..gfx1201), Codec/Tier Hooks,
// GDP P=3 (Chunk-64 WY & Lazy Commit), NoPE 16:1 Sparse-MQA + DSA Indexer,
// WideResidual, DenseFFN, and Latent-768 ShortcutMoE Kernel Declarations.
//
// Self-contained: depends ONLY on `nemochonk_abi.hpp` + `nemochonk_sim_cuda.hpp`
// so every `.cu` translation unit compiles standalone and links cleanly.
// =============================================================================

#include "nemochonk_abi.hpp"
#include "nemochonk_sim_cuda.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(NEMOCHONK_SIM_GPU)
#include <cuda_fp16.h>
#endif

namespace strata::nemochonk {

// -----------------------------------------------------------------------------
// 1. Hardware Architecture-Guarded Device Traits & Intrinsics
// -----------------------------------------------------------------------------
namespace arch {

enum class BackendKind : uint8_t {
    SimCpu = 0,
    Cuda   = 1,
    Hip    = 2,
};

struct DeviceTraits {
    BackendKind backend               = BackendKind::SimCpu;
    uint32_t    warp_size             = 32u;
    uint32_t    compact_tile_m        = 64u;
    uint32_t    compact_tile_n        = 64u;
    uint32_t    compact_tile_k        = 64u;
    uint64_t    mall_bypass_threshold = 0ull; // RDNA3 32 MiB / RDNA4 64 MiB
    bool        has_pdl               = false;
    bool        has_dp4a              = false;
    bool        has_mxf8f6f4          = false;
    bool        has_fp8_wmma          = false;
    bool        has_iu8_wmma          = false;
    bool        has_nontemporal_load  = false;
};

constexpr DeviceTraits traits_for_target(TargetArchFamily f) noexcept {
    switch (f) {
        case TargetArchFamily::CudaPascalSm60_61:
            return DeviceTraits{BackendKind::Cuda, 32u, 32u, 32u, 32u, 0ull, false, true, false, false, false, false};
        case TargetArchFamily::CudaVoltaSm70:
            return DeviceTraits{BackendKind::Cuda, 32u, 64u, 64u, 16u, 0ull, false, true, false, false, false, false};
        case TargetArchFamily::CudaTuringSm75:
            return DeviceTraits{BackendKind::Cuda, 32u, 64u, 64u, 32u, 0ull, false, true, false, false, false, false};
        case TargetArchFamily::CudaAmpereSm80_86:
            return DeviceTraits{BackendKind::Cuda, 32u, 64u, 64u, 32u, 0ull, false, true, false, false, false, false};
        case TargetArchFamily::CudaAdaSm89:
            return DeviceTraits{BackendKind::Cuda, 32u, 64u, 64u, 32u, 0ull, false, true, false, true, false, false};
        case TargetArchFamily::CudaHopperSm90a:
            return DeviceTraits{BackendKind::Cuda, 32u, 64u, 64u, 64u, 0ull, true, true, false, true, false, false};
        case TargetArchFamily::CudaBlackwellSm100_120:
            return DeviceTraits{BackendKind::Cuda, 32u, 64u, 64u, 64u, 0ull, true, true, true, true, false, false};
        case TargetArchFamily::CudaDgxSparkSm121:
            // sm_121 64-SM compact bulk-copy tile sizing (optimal occupancy across 64 SMs on GB10 UMA)
            return DeviceTraits{BackendKind::Cuda, 32u, 32u, 64u, 64u, 0ull, true, true, true, true, false, false};
        case TargetArchFamily::HipCdnaGfx906:
            return DeviceTraits{BackendKind::Hip, 64u, 64u, 64u, 32u, 0ull, false, true, false, false, false, false};
        case TargetArchFamily::HipCdnaGfx90a_942:
            return DeviceTraits{BackendKind::Hip, 64u, 64u, 64u, 32u, 0ull, false, true, false, true, false, false};
        case TargetArchFamily::HipCdna4Gfx950:
            return DeviceTraits{BackendKind::Hip, 64u, 64u, 64u, 128u, 0ull, false, true, true, true, false, false};
        case TargetArchFamily::HipRdna2Gfx1030:
            return DeviceTraits{BackendKind::Hip, 32u, 32u, 32u, 32u, 0ull, false, true, false, false, false, false};
        case TargetArchFamily::HipRdna3Gfx1100:
        case TargetArchFamily::HipStrixHaloGfx1151:
            return DeviceTraits{BackendKind::Hip, 32u, 64u, 32u, 32u, 32ull * 1024ull * 1024ull, false, true, false, false, true, true};
        case TargetArchFamily::HipRdna4Gfx1201:
            return DeviceTraits{BackendKind::Hip, 32u, 64u, 64u, 32u, 64ull * 1024ull * 1024ull, false, true, false, true, true, true};
        default:
            return DeviceTraits{BackendKind::SimCpu, 32u, 64u, 64u, 32u, 0ull, false, false, false, false, false, false};
    }
}

STRATA_NC_HD constexpr DeviceTraits compiled_device_traits() noexcept {
#if defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(NEMOCHONK_SIM_GPU)
#if __CUDA_ARCH__ >= 1210
    return traits_for_target(TargetArchFamily::CudaDgxSparkSm121);
#elif __CUDA_ARCH__ >= 1000
    return traits_for_target(TargetArchFamily::CudaBlackwellSm100_120);
#elif __CUDA_ARCH__ >= 900
    return traits_for_target(TargetArchFamily::CudaHopperSm90a);
#elif __CUDA_ARCH__ >= 890
    return traits_for_target(TargetArchFamily::CudaAdaSm89);
#elif __CUDA_ARCH__ >= 800
    return traits_for_target(TargetArchFamily::CudaAmpereSm80_86);
#elif __CUDA_ARCH__ >= 750
    return traits_for_target(TargetArchFamily::CudaTuringSm75);
#elif __CUDA_ARCH__ >= 700
    return traits_for_target(TargetArchFamily::CudaVoltaSm70);
#else
    return traits_for_target(TargetArchFamily::CudaPascalSm60_61);
#endif
#elif defined(__HIP_DEVICE_COMPILE__) && !defined(NEMOCHONK_SIM_GPU)
#if defined(__gfx1201__) || defined(__GFX12__)
    return traits_for_target(TargetArchFamily::HipRdna4Gfx1201);
#elif defined(__gfx1151__)
    return traits_for_target(TargetArchFamily::HipStrixHaloGfx1151);
#elif defined(__gfx1100__) || defined(__GFX11__)
    return traits_for_target(TargetArchFamily::HipRdna3Gfx1100);
#elif defined(__gfx1030__) || defined(__GFX10__)
    return traits_for_target(TargetArchFamily::HipRdna2Gfx1030);
#elif defined(__gfx950__)
    return traits_for_target(TargetArchFamily::HipCdna4Gfx950);
#elif defined(__gfx942__) || defined(__gfx90a__)
    return traits_for_target(TargetArchFamily::HipCdnaGfx90a_942);
#else
    return traits_for_target(TargetArchFamily::HipCdnaGfx906);
#endif
#else
    return traits_for_target(TargetArchFamily::HostSimGpu);
#endif
}

// Blackwell `sm_120/121` 0x4B400000 S32->F32 bias conversion (`0.0 ULP` for |x| <= 4,194,303)
STRATA_NC_HD float s32_to_f32_bias_0x4b400000(int32_t x) noexcept {
    if (x >= -4194304 && x <= 4194303) {
        const uint32_t biased = 0x4B400000u + static_cast<uint32_t>(x);
#if defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(NEMOCHONK_SIM_GPU)
        return __uint_as_float(biased) - 12582912.0f;
#else
        return std::bit_cast<float>(biased) - 12582912.0f;
#endif
    }
    return static_cast<float>(x);
}

// Blackwell `sm_120/121` W4A8 (`mxf8f6f4`) block-scale MMA descriptor
struct Mxf4BlockScaleDesc {
    uint32_t scale_a_ue8m0_packed = 0x7F7F7F7Fu;
    uint32_t scale_b_ue8m0_packed = 0x7F7F7F7Fu;
    uint16_t byte_id_a            = 0u;
    uint16_t thread_id_a          = 0u;
    uint16_t byte_id_b            = 0u;
    uint16_t thread_id_b          = 0u;
};

STRATA_NC_HD constexpr Mxf4BlockScaleDesc make_mxf4_scale_desc(
    uint8_t sa0, uint8_t sa1, uint8_t sb0, uint8_t sb1,
    uint16_t bid_a = 0u, uint16_t tid_a = 0u, uint16_t bid_b = 0u, uint16_t tid_b = 0u
) noexcept {
    Mxf4BlockScaleDesc d{};
    d.scale_a_ue8m0_packed = static_cast<uint32_t>(sa0) | (static_cast<uint32_t>(sa1) << 8) | 0x7F7F0000u;
    d.scale_b_ue8m0_packed = static_cast<uint32_t>(sb0) | (static_cast<uint32_t>(sb1) << 8) | 0x7F7F0000u;
    d.byte_id_a = bid_a;
    d.thread_id_a = tid_a;
    d.byte_id_b = bid_b;
    d.thread_id_b = tid_b;
    return d;
}

#if defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__) && !defined(NEMOCHONK_SIM_GPU)
__device__ __forceinline__ void mma_mxf8f6f4_m16n8k64_e4m3_e2m1(
    float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const float (&c)[4],
    const Mxf4BlockScaleDesc& desc
) noexcept {
#if __CUDA_ARCH__ >= 1200 && defined(NEMOCHONK_ENABLE_PTX_MXF4)
#error "NEMOCHONK_ENABLE_PTX_MXF4: this asm is WRONG and has never been compiled or run. Dense kind::mxf8f6f4 is m16n8k32 (PTX ISA), not m16n8k64 (k64 belongs to kind::mxf4 / mxf4nvf4), and e2m1 operands of mxf8f6f4 sit in 8-bit containers (4 padded bits), not packed two per byte. The working, unit-tested form is nc_mma_mxfp8_m16n8k32 in nc_kernels.cu (e4m3 x e4m3, e2m1 weights converted to e4m3 through a LUT). Rewrite this helper and its callers in nemochonk_tier1_accel.cu against that before enabling the macro (sp-trunk 12-19 review item 3)."
    const uint32_t bid_a = desc.byte_id_a, tid_a = desc.thread_id_a;
    const uint32_t bid_b = desc.byte_id_b, tid_b = desc.thread_id_b;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k64.row.col.f32.e4m3.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13}, %14, {%15,%16}, %17, {%18,%19};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "r"(desc.scale_a_ue8m0_packed), "r"(bid_a), "r"(tid_a),
          "r"(desc.scale_b_ue8m0_packed), "r"(bid_b), "r"(tid_b)
    );
#else
    (void)a; (void)b; (void)desc;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}

__device__ __forceinline__ void mma_s8_m16n8k32(
    int32_t (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const int32_t (&c)[4]
) noexcept {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3])
    );
#else
    (void)a; (void)b;
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
#endif
}
#endif // __CUDA_ARCH__

// Exact 2xE2M1 LUT (`{0, +-1, +-2, +-3, +-4, +-6, +-8, +-12}`) unpack via Ada `3x prmt.b32`
// (`__byte_perm`) or AMD `__builtin_amdgcn_perm`, with bit-exact host C++20 equivalent.
STRATA_NC_HD uint32_t unpack_4xe2m1_to_s8x4_prmt3(uint16_t nibbles_4) noexcept {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890) && !defined(__HIP_DEVICE_COMPILE__) && !defined(NEMOCHONK_SIM_GPU)
    const uint32_t sel_mag = static_cast<uint32_t>(nibbles_4) & 0x7777u;
    const uint32_t sel_sgn = (static_cast<uint32_t>(nibbles_4) >> 1) & 0x4444u;
    const uint32_t pos = __byte_perm(0x03020100u, 0x0C080604u, sel_mag);
    const uint32_t neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, sel_mag);
    const uint32_t msk = __byte_perm(0x00000000u, 0xFFFFFFFFu, sel_sgn);
    return (pos & ~msk) | (neg & msk);
#elif defined(__HIP_DEVICE_COMPILE__) && !defined(NEMOCHONK_SIM_GPU) && (defined(__GFX11__) || defined(__GFX12__))
    // AMD RDNA3/4 single-perm nibble-to-byte expansion + LUT lookup
    static constexpr int8_t k2xE2M1[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    const uint32_t n0 = nibbles_4 & 0xFu;
    const uint32_t n1 = (nibbles_4 >> 4) & 0xFu;
    const uint32_t n2 = (nibbles_4 >> 8) & 0xFu;
    const uint32_t n3 = (nibbles_4 >> 12) & 0xFu;
    const uint32_t p0 = static_cast<uint8_t>(k2xE2M1[n0]) | (static_cast<uint32_t>(static_cast<uint8_t>(k2xE2M1[n1])) << 8);
    const uint32_t p1 = static_cast<uint8_t>(k2xE2M1[n2]) | (static_cast<uint32_t>(static_cast<uint8_t>(k2xE2M1[n3])) << 8);
    return __builtin_amdgcn_perm(p1, p0, 0x05040100u);
#else
    static constexpr int8_t k2xE2M1[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    uint32_t out = 0u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint8_t b = static_cast<uint8_t>(k2xE2M1[(nibbles_4 >> (4u * i)) & 0x0Fu]);
        out |= static_cast<uint32_t>(b) << (8u * i);
    }
    return out;
#endif
}

// Ampere `sm_80/86` FP16 E2M1 unpack with `65504.0f` FP16 scale overflow guard.
// Factors out any exponent overflow into `overflow_post_scale` so FP16 operands never saturate to Inf.
STRATA_NC_HD void unpack_e2m1_with_fp16_guard(
    uint8_t nib_pair,
    uint8_t ue8m0,
    float& out_w0_f16_safe,
    float& out_w1_f16_safe,
    float& overflow_post_scale
) noexcept {
    static constexpr float kE2m1[16] = {
        +0.0f, +0.5f, +1.0f, +1.5f, +2.0f, +3.0f, +4.0f, +6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    const float w0 = kE2m1[nib_pair & 0x0Fu];
    const float w1 = kE2m1[(nib_pair >> 4) & 0x0Fu];
    const float raw_sc = (ue8m0 == 255u) ? 0.0f : std::ldexp(1.0f, static_cast<int>(ue8m0) - 127);
    constexpr float kMaxF16SafeScale = 65504.0f / 6.0f; // 10917.33f prevents 6.0 * scale > 65504.0f
    if (raw_sc > kMaxF16SafeScale) {
        const float ratio = raw_sc / 4096.0f;
        out_w0_f16_safe = w0 * 4096.0f;
        out_w1_f16_safe = w1 * 4096.0f;
        overflow_post_scale = ratio;
    } else {
        out_w0_f16_safe = w0 * raw_sc;
        out_w1_f16_safe = w1 * raw_sc;
        overflow_post_scale = 1.0f;
    }
}

// AMD RDNA3/4 MALL-bypass nontemporal load helper
template <typename T>
STRATA_NC_HD T nt_load(const T* ptr) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(NEMOCHONK_SIM_GPU) && (defined(__GFX11__) || defined(__GFX12__))
    return __builtin_nontemporal_load(ptr);
#else
    return *ptr;
#endif
}

#if defined(__HIP_DEVICE_COMPILE__) && !defined(NEMOCHONK_SIM_GPU)
#if defined(__GFX12__)
typedef _Float16 hip_f16x8_t __attribute__((ext_vector_type(8)));
typedef uint32_t hip_fp8x8_t __attribute__((ext_vector_type(2)));
typedef int32_t  hip_i32x8_t __attribute__((ext_vector_type(8)));
typedef int32_t  hip_u32x2_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ hip_i32x8_t wmma_i32_16x16x16_iu8_gfx12(
    const hip_u32x2_t& a, const hip_u32x2_t& b, const hip_i32x8_t& c
) noexcept {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
#elif defined(__GFX11__)
typedef int32_t hip_i32x8_t __attribute__((ext_vector_type(8)));
typedef int32_t hip_u32x4_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ hip_i32x8_t wmma_i32_16x16x16_iu8_w32(
    const hip_u32x4_t& a, const hip_u32x4_t& b, const hip_i32x8_t& c
) noexcept {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
}
#endif
#endif // __HIP_DEVICE_COMPILE__

} // namespace arch

// -----------------------------------------------------------------------------
// 2. Scalar Format Conversions & Built-In Portable Codec Primitives
// -----------------------------------------------------------------------------
#ifndef STRATA_NC_SCALAR_CONVERSIONS_DEFINED
#define STRATA_NC_SCALAR_CONVERSIONS_DEFINED 1
STRATA_NC_HD float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127u - 15u + 1u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(bits);
}

STRATA_NC_HD uint16_t fp32_to_fp16(float f) noexcept {
    const uint32_t b = std::bit_cast<uint32_t>(f);
    const uint16_t sign = static_cast<uint16_t>((b >> 16) & 0x8000u);
    const int32_t  exp  = static_cast<int32_t>((b >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = b & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t half_bit = 1u << (shift - 1u);
        const uint32_t sticky = (mant & (half_bit - 1u)) | ((mant >> shift) & 1u);
        uint32_t m16 = mant >> shift;
        if ((mant & half_bit) && sticky) ++m16;
        return static_cast<uint16_t>(sign | m16);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    const uint32_t round_bit = 0x00001000u;
    const uint32_t sticky = (mant & 0x00000FFFu) | ((mant >> 13) & 1u);
    uint32_t m16 = mant >> 13;
    int32_t e16 = exp;
    if ((mant & round_bit) && sticky) {
        ++m16;
        if (m16 == 0x0400u) {
            m16 = 0u;
            ++e16;
            if (e16 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint16_t>(e16) << 10) | static_cast<uint16_t>(m16));
}

STRATA_NC_HD float bf16_to_fp32(uint16_t b) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(b) << 16);
}

STRATA_NC_HD uint16_t fp32_to_bf16(float f) noexcept {
    if (!std::isfinite(f)) {
        const uint32_t bits = std::bit_cast<uint32_t>(f);
        return static_cast<uint16_t>((bits >> 16) | ((bits & 0xFFFFu) ? 1u : 0u));
    }
    uint32_t bits = std::bit_cast<uint32_t>(f);
    const uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

STRATA_NC_HD float ue8m0_to_scale(uint8_t e) noexcept {
    if (e == 255u) return std::numeric_limits<float>::quiet_NaN();
    return std::ldexp(1.0f, static_cast<int>(e) - 127);
}

alignas(16) inline constexpr float kMxfp4E2m1Lut[16] = {
    +0.0f, +0.5f, +1.0f, +1.5f, +2.0f, +3.0f, +4.0f, +6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};
#endif // STRATA_NC_SCALAR_CONVERSIONS_DEFINED

// IEEE-style FP8 E4M3FN (bias=7, max=448.0f, finite clamp prevents NaN on outliers)
STRATA_NC_HD uint8_t fp32_to_fp8_e4m3(float x) noexcept {
    if (!std::isfinite(x)) return 0u;
    const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = std::fabs(x);
    if (ax > 448.0f) ax = 448.0f;
    if (ax < 1.953125e-3f) { // < 2^-9 -> subnormal 0..7 * 2^-9
        const int m = static_cast<int>(std::lround(ax * 512.0f));
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(std::clamp(m, 0, 7)));
    }
    int exp_unbiased = 0;
    const float mant_norm = std::frexp(ax, &exp_unbiased); // ax = mant_norm * 2^exp_unbiased, mant_norm in [0.5, 1)
    int e = (exp_unbiased - 1) + 7;
    if (e <= 0) {
        const int m = static_cast<int>(std::lround(ax * 512.0f));
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(std::clamp(m, 0, 7)));
    }
    int m = static_cast<int>(std::lround((mant_norm * 2.0f - 1.0f) * 8.0f));
    if (m >= 8) {
        m = 0;
        ++e;
    }
    if (e >= 15) {
        e = 15;
        m = std::min(m, 6); // 0x7E = 448.0f (0x7F reserved for NaN in E4M3FN)
    }
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(e) << 3) | static_cast<uint8_t>(m & 7));
}

STRATA_NC_HD float fp8_e4m3_to_fp32(uint8_t v) noexcept {
    const float s = (v & 0x80u) ? -1.0f : 1.0f;
    const uint32_t e = (v >> 3) & 0x0Fu;
    const uint32_t m = v & 0x07u;
    if (e == 15u && m == 7u) return 0.0f;
    if (e == 0u) return s * (static_cast<float>(m) * (1.0f / 512.0f));
    return s * std::ldexp(1.0f + static_cast<float>(m) * 0.125f, static_cast<int>(e) - 7);
}



inline const std::array<uint8_t, 2048>& builtin_fallback_e8p_table() noexcept {
    static const std::array<uint8_t, 2048> tbl = []() {
        std::array<uint8_t, 2048> t{};
        for (uint32_t idx = 0u; idx < 256u; ++idx) {
            for (uint32_t k = 0u; k < 8u; ++k) {
                t[idx * 8u + k] = static_cast<uint8_t>((idx >> (k & 3u)) & 0x03u);
            }
        }
        return t;
    }();
    return tbl;
}

STRATA_NC_HD uint16_t read_u16_unaligned(const uint8_t* p) noexcept {
    uint16_t v = 0u;
    std::memcpy(&v, p, sizeof(uint16_t));
    return v;
}

STRATA_NC_HD uint32_t read_u32_unaligned(const uint8_t* p) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(uint32_t));
    return v;
}

// -----------------------------------------------------------------------------
// 3. Pluggable Codec & Tier Dispatch Hooks (`CodecOps`, `TierDispatchHook`)
// -----------------------------------------------------------------------------
struct CodecOps {
    void (*dequantize_row_fn)(
        void* ctx, uint8_t code_id, const uint8_t* raw, size_t n_elems, float* out_f32, const uint8_t* e8p_table
    ) = nullptr;
    float (*dot_row_fn)(
        void* ctx, uint8_t code_id, const uint8_t* raw, const float* x_f32, size_t n_elems, const uint8_t* e8p_table
    ) = nullptr;
    void* ctx = nullptr;
};

struct TierDispatchHook {
    const uint8_t* const* (*prepare_experts_fn)(
        void* ctx,
        uint32_t moe_slot,
        uint32_t num_tokens,
        const int32_t* expert_ids,
        uint32_t top_k,
        gpu::Stream* stream
    ) = nullptr;
    void (*dispatch_host_experts_fn)(
        void* ctx,
        uint32_t moe_slot,
        uint32_t num_tasks,
        const int32_t* token_indices,
        const int32_t* expert_ids,
        const float* route_weights,
        const float* z_in,
        float* host_partial_out,
        uint32_t latent_dim,
        uint32_t expert_hidden_dim,
        JoinWord* join_word,
        uint64_t target_epoch
    ) = nullptr;
    void* ctx = nullptr;
};

struct QuantizedMatrix {
    uint32_t             rows    = 0u;
    uint32_t             cols    = 0u;
    uint8_t              code_id = CODEC_NONE;
    bool                 fwht128 = false;
    const uint8_t*       ext_ptr = nullptr;
    std::vector<uint8_t> storage;

    const uint8_t* data() const noexcept {
        return ext_ptr ? ext_ptr : (storage.empty() ? nullptr : storage.data());
    }
    bool empty() const noexcept { return data() == nullptr || rows == 0u || cols == 0u; }

    static QuantizedMatrix from_f32(uint32_t r, uint32_t c, const float* src) {
        QuantizedMatrix m;
        m.rows = r; m.cols = c; m.code_id = CODEC_F32;
        m.storage.resize(static_cast<size_t>(r) * c * sizeof(float));
        if (src != nullptr && !m.storage.empty()) {
            std::memcpy(m.storage.data(), src, m.storage.size());
        }
        return m;
    }

    static QuantizedMatrix from_f32_as_bf16(uint32_t r, uint32_t c, const float* src) {
        QuantizedMatrix m;
        m.rows = r; m.cols = c; m.code_id = CODEC_BF16;
        const size_t n = static_cast<size_t>(r) * c;
        m.storage.resize(n * sizeof(uint16_t));
        uint16_t* dst = reinterpret_cast<uint16_t*>(m.storage.data());
        for (size_t i = 0u; i < n; ++i) {
            dst[i] = fp32_to_bf16(src[i]);
        }
        return m;
    }

    static QuantizedMatrix from_external(uint32_t r, uint32_t c, uint8_t code, const uint8_t* ptr, bool use_fwht128 = false) {
        QuantizedMatrix m;
        m.rows = r; m.cols = c; m.code_id = code; m.fwht128 = use_fwht128; m.ext_ptr = ptr;
        return m;
    }
};

// Built-in self-contained codec row dequantizer (`S2_E8P..S8_K`, `MXFP4`, `BF16`, `F32`)
inline void builtin_dequantize_matrix_row(
    const QuantizedMatrix& mat,
    uint32_t row,
    float* out_f32,
    const uint8_t* e8p_table = nullptr
) noexcept {
    const uint8_t* base = mat.data();
    const uint32_t K = mat.cols;
    if (base == nullptr || row >= mat.rows || K == 0u) {
        if (out_f32 != nullptr) std::fill_n(out_f32, K, 0.0f);
        return;
    }
    const uint8_t* e8p = e8p_table ? e8p_table : builtin_fallback_e8p_table().data();

    if (mat.code_id == CODEC_F32) {
        std::memcpy(out_f32, base + static_cast<size_t>(row) * K * sizeof(float), K * sizeof(float));
        return;
    }
    if (mat.code_id == CODEC_BF16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(base + static_cast<size_t>(row) * K * sizeof(uint16_t));
        for (uint32_t j = 0u; j < K; ++j) out_f32[j] = bf16_to_fp32(src[j]);
        return;
    }
    if (mat.code_id == CODEC_MXFP4) {
        const uint32_t k_half = K / 2u;
        const uint32_t k_blk  = K / 32u;
        const uint8_t* w_row = base + static_cast<size_t>(row) * k_half;
        const uint8_t* s_row = base + static_cast<size_t>(mat.rows) * k_half + static_cast<size_t>(row) * k_blk;
        for (uint32_t b = 0u; b < k_blk; ++b) {
            const float sc = ue8m0_to_scale(s_row[b]);
            const uint8_t* wb = w_row + b * 16u;
            float* ob = out_f32 + b * 32u;
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint8_t bv = wb[j];
                ob[2u * j + 0u] = kMxfp4E2m1Lut[bv & 0x0Fu] * sc;
                ob[2u * j + 1u] = kMxfp4E2m1Lut[(bv >> 4) & 0x0Fu] * sc;
            }
        }
        return;
    }

    // Superblock codecs (256 weights/superblock, BS = 70..262)
    const uint32_t bs   = codec_bytes_per_256(mat.code_id);
    const uint32_t n_sb = K / kSuperblockWeights;
    const uint8_t* row_ptr = base + static_cast<size_t>(row) * n_sb * bs;
    for (uint32_t sb = 0u; sb < n_sb; ++sb) {
        const uint8_t* bp = row_ptr + static_cast<size_t>(sb) * bs;
        const float D = fp16_to_fp32(read_u16_unaligned(bp));
        float eff[4]{};
        for (uint32_t g = 0u; g < 4u; ++g) {
            eff[g] = D * (static_cast<float>(bp[2u + g]) / 255.0f);
        }
        float* dst = out_f32 + sb * 256u;
        const uint8_t* pl = bp + 6u;

        switch (mat.code_id) {
            case CODEC_S8_K: {
                const int8_t* q = reinterpret_cast<const int8_t*>(pl);
                for (uint32_t t = 0u; t < 256u; ++t) dst[t] = eff[t >> 6] * static_cast<float>(q[t]);
                break;
            }
            case CODEC_S6_K: {
                for (uint32_t t = 0u; t < 256u; ++t) {
                    const uint32_t q = ((pl[t >> 1] >> (4u * (t & 1u))) & 0x0Fu) |
                                       (((pl[128u + (t >> 2)] >> (2u * (t & 3u))) & 0x03u) << 4);
                    dst[t] = eff[t >> 6] * (static_cast<float>(q) - 31.5f);
                }
                break;
            }
            case CODEC_S5_K: {
                for (uint32_t t = 0u; t < 256u; ++t) {
                    const uint32_t q = ((pl[t >> 1] >> (4u * (t & 1u))) & 0x0Fu) |
                                       (((pl[128u + (t >> 3)] >> (t & 7u)) & 0x01u) << 4);
                    dst[t] = eff[t >> 6] * (static_cast<float>(q) - 15.5f);
                }
                break;
            }
            case CODEC_S4_K: {
                for (uint32_t t = 0u; t < 256u; ++t) {
                    const uint32_t q = (pl[t >> 1] >> (4u * (t & 1u))) & 0x0Fu;
                    dst[t] = eff[t >> 6] * (static_cast<float>(q) - 7.5f);
                }
                break;
            }
            case CODEC_S3_K: {
                for (uint32_t t = 0u; t < 256u; ++t) {
                    const uint32_t q = ((pl[t >> 2] >> (2u * (t & 3u))) & 0x03u) |
                                       (((pl[64u + (t >> 3)] >> (t & 7u)) & 0x01u) << 2);
                    dst[t] = eff[t >> 6] * (static_cast<float>(q) - 3.5f);
                }
                break;
            }
            case CODEC_S2_K: {
                for (uint32_t t = 0u; t < 256u; ++t) {
                    const uint32_t q = (pl[t >> 2] >> (2u * (t & 3u))) & 0x03u;
                    dst[t] = eff[t >> 6] * (static_cast<float>(q) - 1.5f);
                }
                break;
            }
            case CODEC_S2_E8P: {
                for (uint32_t b = 0u; b < 32u; ++b) {
                    const uint8_t idx8 = pl[2u * b + 0u];
                    const uint8_t sgn8 = pl[2u * b + 1u];
                    const float sc = eff[b >> 3];
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        const uint8_t mag = e8p[static_cast<size_t>(idx8) * 8u + k];
                        dst[8u * b + k] = (mag == 0u) ? 0.0f
                            : sc * ((sgn8 & (1u << k)) ? -static_cast<float>(mag) : static_cast<float>(mag));
                    }
                }
                break;
            }
            default: {
                std::fill_n(dst, 256u, 0.0f);
                break;
            }
        }
    }
}

// Bitwise-deterministic row dot product (`x[0..K-1]` accumulated in fixed `k = 0..K-1` order)
inline float quantized_dot_row(
    const QuantizedMatrix& mat,
    uint32_t row,
    const float* x_f32,
    const uint8_t* e8p_table = nullptr,
    const CodecOps* codec_ops = nullptr
) noexcept {
    if (mat.empty() || row >= mat.rows) return 0.0f;
    const uint32_t K = mat.cols;
    if (codec_ops != nullptr && codec_ops->dot_row_fn != nullptr && mat.code_id != CODEC_MXFP4) {
        const uint32_t stride = (mat.code_id == CODEC_F32) ? K * 4u
                              : (mat.code_id == CODEC_BF16) ? K * 2u
                              : (K / kSuperblockWeights) * codec_bytes_per_256(mat.code_id);
        return codec_ops->dot_row_fn(codec_ops->ctx, mat.code_id, mat.data() + static_cast<size_t>(row) * stride, x_f32, K, e8p_table);
    }

    const uint8_t* base = mat.data();
    if (mat.code_id == CODEC_F32) {
        const float* w = reinterpret_cast<const float*>(base) + static_cast<size_t>(row) * K;
        float acc = 0.0f;
        for (uint32_t k = 0u; k < K; ++k) acc += w[k] * x_f32[k];
        return acc;
    }
    if (mat.code_id == CODEC_BF16) {
        const uint16_t* w = reinterpret_cast<const uint16_t*>(base) + static_cast<size_t>(row) * K;
        float acc = 0.0f;
        for (uint32_t k = 0u; k < K; ++k) acc += bf16_to_fp32(w[k]) * x_f32[k];
        return acc;
    }
    if (mat.code_id == CODEC_MXFP4) {
        const uint32_t k_half = K / 2u;
        const uint32_t k_blk  = K / 32u;
        const uint8_t* w_row = base + static_cast<size_t>(row) * k_half;
        const uint8_t* s_row = base + static_cast<size_t>(mat.rows) * k_half + static_cast<size_t>(row) * k_blk;
        float acc = 0.0f;
        for (uint32_t b = 0u; b < k_blk; ++b) {
            const float sc = ue8m0_to_scale(s_row[b]);
            const uint8_t* wb = w_row + b * 16u;
            const float* xb = x_f32 + b * 32u;
            float blk_sum = 0.0f;
            for (uint32_t j = 0u; j < 16u; ++j) {
                const uint8_t bv = wb[j];
                blk_sum += kMxfp4E2m1Lut[bv & 0x0Fu] * xb[2u * j + 0u]
                         + kMxfp4E2m1Lut[(bv >> 4) & 0x0Fu] * xb[2u * j + 1u];
            }
            acc += sc * blk_sum;
        }
        return acc;
    }

    // Superblock row dot
    std::array<float, 256> w_buf{};
    const uint32_t bs = codec_bytes_per_256(mat.code_id);
    const uint32_t n_sb = K / kSuperblockWeights;
    const uint8_t* row_ptr = base + static_cast<size_t>(row) * n_sb * bs;
    const uint8_t* e8p = e8p_table ? e8p_table : builtin_fallback_e8p_table().data();
    float acc = 0.0f;
    for (uint32_t sb = 0u; sb < n_sb; ++sb) {
        QuantizedMatrix single_sb = QuantizedMatrix::from_external(1u, 256u, mat.code_id, row_ptr + static_cast<size_t>(sb) * bs);
        builtin_dequantize_matrix_row(single_sb, 0u, w_buf.data(), e8p);
        const float* xs = x_f32 + sb * 256u;
        for (uint32_t k = 0u; k < 256u; ++k) acc += w_buf[k] * xs[k];
    }
    return acc;
}

// Per-row independent deterministic matmul: `out[m, n] = dot(W[n, :], X[m, :])`
// Guarantees C1 vs C8 bitwise identity because row `m` never interacts with row `m' != m`.
inline void quantized_matmul(
    const QuantizedMatrix& W, // [N, K]
    const float* X,           // [M, K]
    float*       Y,           // [M, N]
    uint32_t     M,
    const uint8_t* e8p_table = nullptr,
    const CodecOps* codec_ops = nullptr
) noexcept {
    if (M == 0u || W.rows == 0u) return;
    const uint32_t N = W.rows;
    const uint32_t K = W.cols;
    for (uint32_t m = 0u; m < M; ++m) {
        const float* xm = X + static_cast<size_t>(m) * K;
        float* ym = Y + static_cast<size_t>(m) * N;
        for (uint32_t n = 0u; n < N; ++n) {
            ym[n] = quantized_dot_row(W, n, xm, e8p_table, codec_ops);
        }
    }
}

// -----------------------------------------------------------------------------
// 4. Activations, FWHT-128 & Normalization Primitives
// -----------------------------------------------------------------------------
STRATA_NC_HD float sigmoid_f32(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

STRATA_NC_HD float silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

STRATA_NC_HD float softplus_f32(float x) noexcept {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

STRATA_NC_HD float clamped_relu2(float x, float clamp_scale = 16.0f) noexcept {
    const float c = clamp_scale * std::tanh(x / clamp_scale);
    const float r = (c > 0.0f) ? c : 0.0f;
    return r * r;
}

inline void fwht128_blocks_inplace(float* x, uint32_t n_elems) noexcept {
    if (n_elems < 128u || (n_elems % 128u) != 0u) return;
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    for (uint32_t off = 0u; off < n_elems; off += 128u) {
        float* blk = x + off;
        for (uint32_t step = 1u; step < 128u; step <<= 1u) {
            for (uint32_t i = 0u; i < 128u; i += 2u * step) {
                for (uint32_t j = 0u; j < step; ++j) {
                    const float u = blk[i + j];
                    const float v = blk[i + j + step];
                    blk[i + j]        = u + v;
                    blk[i + j + step] = u - v;
                }
            }
        }
        for (uint32_t i = 0u; i < 128u; ++i) {
            blk[i] *= kInvSqrt128;
        }
    }
}

inline void rmsnorm_row(const float* x, const float* w, float* out, uint32_t dim, float eps = 1e-5f) noexcept {
    float mean_sq = 0.0f;
    for (uint32_t i = 0u; i < dim; ++i) {
        mean_sq += x[i] * x[i];
    }
    mean_sq /= static_cast<float>(dim);
    const float inv = 1.0f / std::sqrt(mean_sq + eps);
    if (w != nullptr) {
        for (uint32_t i = 0u; i < dim; ++i) out[i] = x[i] * inv * w[i];
    } else {
        for (uint32_t i = 0u; i < dim; ++i) out[i] = x[i] * inv;
    }
}

inline void layernorm_row(
    const float* x, const float* w, const float* b, float* out, uint32_t dim, float eps = 1e-6f
) noexcept {
    float mean = 0.0f;
    for (uint32_t i = 0u; i < dim; ++i) mean += x[i];
    mean /= static_cast<float>(dim);
    float var = 0.0f;
    for (uint32_t i = 0u; i < dim; ++i) {
        const float d = x[i] - mean;
        var += d * d;
    }
    var /= static_cast<float>(dim);
    const float inv = 1.0f / std::sqrt(var + eps);
    for (uint32_t i = 0u; i < dim; ++i) {
        float y = (x[i] - mean) * inv;
        if (w != nullptr) y *= w[i];
        if (b != nullptr) y += b[i];
        out[i] = y;
    }
}

// -----------------------------------------------------------------------------
// 5. GDP P=3 Kernel Structs & Exports (`nemochonk_gdp.cu`)
// -----------------------------------------------------------------------------
struct GdpLayerParams {
    QuantizedMatrix    w_in;      // [gdp_fused_in_dim, dim]
    QuantizedMatrix    w_conv;    // [gdp_conv_channels, 4]
    std::vector<float> A_log;     // [gdp_heads]
    std::vector<float> dt_bias;   // [gdp_heads]
    std::vector<float> o_norm;    // [gdp_heads * gdp_dv]
    QuantizedMatrix    wo;        // [dim, gdp_heads * gdp_dv]
};

struct GdpLayerState {
    uint32_t           num_heads     = 0u;
    uint32_t           dk            = 0u;
    uint32_t           dv            = 0u;
    uint32_t           conv_channels = 0u;
    std::vector<float> s_state;      // [H, Dv, Dk]
    std::vector<float> conv_state;   // [conv_channels, 3]
    std::vector<float> s_pending;    // Staging buffer for `gdp_commit_lazy`
    std::vector<float> conv_pending; // Staging buffer for `gdp_commit_lazy`

    void init(uint32_t H, uint32_t key_dim, uint32_t val_dim, uint32_t conv_ch) {
        num_heads     = H;
        dk            = key_dim;
        dv            = val_dim;
        conv_channels = conv_ch;
        s_state.assign(static_cast<size_t>(H) * val_dim * key_dim, 0.0f);
        conv_state.assign(static_cast<size_t>(conv_ch) * 3u, 0.0f);
        s_pending.assign(s_state.size(), 0.0f);
        conv_pending.assign(conv_state.size(), 0.0f);
    }

    void reset() noexcept {
        std::fill(s_state.begin(), s_state.end(), 0.0f);
        std::fill(conv_state.begin(), conv_state.end(), 0.0f);
        std::fill(s_pending.begin(), s_pending.end(), 0.0f);
        std::fill(conv_pending.begin(), conv_pending.end(), 0.0f);
    }
};

struct GdpSlotState {
    std::vector<GdpLayerState> layers;

    void init(const ModelConfig& cfg) {
        layers.resize(cfg.n_gdp_layers);
        for (auto& l : layers) {
            l.init(cfg.gdp_heads, cfg.gdp_dk, cfg.gdp_dv, cfg.gdp_conv_channels());
        }
    }
    void reset() noexcept {
        for (auto& l : layers) l.reset();
    }
};

struct GdpLazyCommitToken {
    gpu::Event done_event;
    bool       pending = false;
};

struct GdpWorkspace {
    std::vector<float> proj;       // [M, gdp_fused_in_dim]
    std::vector<float> q_norm;     // [M, H * Dk]
    std::vector<float> k_norm;     // [M, H * P * Dk]
    std::vector<float> v_conv;     // [M, H * P * Dv]
    std::vector<float> beta;       // [M, H * P]
    std::vector<float> decay;      // [M, H]
    std::vector<float> o_heads;    // [M, H * Dv]
    std::vector<float> u_gated;    // [M, H * Dv]

    void ensure(uint32_t max_rows, const ModelConfig& cfg) {
        const size_t mr = max_rows;
        const size_t q_d = cfg.gdp_q_dim();
        const size_t k_d = cfg.gdp_k_dim();
        const size_t v_d = cfg.gdp_v_dim();
        const size_t g_d = cfg.gdp_gate_dim();
        if (proj.size() < mr * cfg.gdp_fused_in_dim()) proj.resize(mr * cfg.gdp_fused_in_dim(), 0.0f);
        if (q_norm.size() < mr * q_d) q_norm.resize(mr * q_d, 0.0f);
        if (k_norm.size() < mr * k_d) k_norm.resize(mr * k_d, 0.0f);
        if (v_conv.size() < mr * v_d) v_conv.resize(mr * v_d, 0.0f);
        if (beta.size() < mr * cfg.gdp_heads * cfg.gdp_householder_p) {
            beta.resize(mr * cfg.gdp_heads * cfg.gdp_householder_p, 0.0f);
        }
        if (decay.size() < mr * cfg.gdp_heads) decay.resize(mr * cfg.gdp_heads, 1.0f);
        if (o_heads.size() < mr * g_d) o_heads.resize(mr * g_d, 0.0f);
        if (u_gated.size() < mr * g_d) u_gated.resize(mr * g_d, 0.0f);
    }
};

void gdp_fused_in_proj(
    gpu::Stream&          stream,
    const ModelConfig&    cfg,
    const GdpLayerParams& params,
    const float*          x_mix,         // [M, dim]
    float*                proj_out,      // [M, gdp_fused_in_dim]
    uint32_t              M,
    const uint8_t*        active_mask = nullptr,
    const uint8_t*        e8p_table   = nullptr,
    const CodecOps*       codec_ops   = nullptr
);

void gdp_conv1d_silu_l2_prep(
    gpu::Stream&          stream,
    const ModelConfig&    cfg,
    const GdpLayerParams& params,
    const float*          proj_in,       // [M, gdp_fused_in_dim]
    const float*          conv_state_in, // [conv_channels, 3] (nullable if conv_states_per_slot given)
    float*                q_norm_out,    // [M, H * Dk]
    float*                k_norm_out,    // [M, H * P * Dk]
    float*                v_conv_out,    // [M, H * P * Dv]
    float*                beta_out,      // [M, H * P]
    float*                decay_out,     // [M, H]
    float*                conv_pending,  // [conv_channels, 3] (single-slot sequential/decode)
    uint32_t              M,
    const int8_t*         conv4_taps_flat = nullptr, // Optional [M, 4] tree taps
    const uint8_t*        active_mask     = nullptr
);

void gdp_p3_forward(
    gpu::Stream& stream,
    const float* q_seq,     // [T, H, Dk]
    const float* k_seq,     // [T, H, P, Dk]
    const float* v_seq,     // [T, H, P, Dv]
    const float* beta_seq,  // [T, H, P]
    const float* decay_seq, // [T, H]
    const float* s_init,    // [H, Dv, Dk]
    float*       out_seq,   // [T, H, Dv]
    float*       s_final,   // [H, Dv, Dk]
    uint32_t     T,
    uint32_t     H,
    uint32_t     Dk,
    uint32_t     Dv,
    uint32_t     P = 3u
);

void gdp_p3_chunk64_wy_forward(
    gpu::Stream& stream,
    const float* q_seq,     // [T, H, Dk]
    const float* k_seq,     // [T, H, P, Dk]
    const float* v_seq,     // [T, H, P, Dv]
    const float* beta_seq,  // [T, H, P]
    const float* decay_seq, // [T, H]
    const float* s_init,    // [H, Dv, Dk]
    float*       out_seq,   // [T, H, Dv]
    float*       s_final,   // [H, Dv, Dk]
    uint32_t     T,
    uint32_t     H,
    uint32_t     Dk,
    uint32_t     Dv,
    uint32_t     P = 3u
);

void gdp_mamba2_gated_rmsnorm_wo(
    gpu::Stream&          stream,
    const ModelConfig&    cfg,
    const GdpLayerParams& params,
    const float*          o_heads,    // [M, H * Dv]
    const float*          proj_in,    // [M, gdp_fused_in_dim] (reads z_gate slice)
    float*                u_gated_scratch, // [M, H * Dv]
    float*                out_dim,    // [M, dim]
    uint32_t              M,
    const uint8_t*        active_mask = nullptr,
    const uint8_t*        e8p_table   = nullptr,
    const CodecOps*       codec_ops   = nullptr
);

void gdp_commit_lazy(
    gpu::Stream&        compute_stream,
    gpu::Stream&        aux_commit_stream,
    GdpLayerState&      state,
    GdpLazyCommitToken& token
);

void gdp_sublayer_forward(
    gpu::Stream&          compute_stream,
    gpu::Stream*          aux_commit_stream,
    const ModelConfig&    cfg,
    const GdpLayerParams& params,
    GdpLayerState* const* slot_states, // If multi-slot batch: per-row slot ptr; if single-slot: &slot_states[0]
    const int32_t*        row_slots,   // [M] slot index (`< 0` = pad row) or nullptr for single-slot
    uint32_t              layer_idx,
    const float*          x_mix,       // [M, dim]
    float*                u_mix,       // [M, dim]
    GdpWorkspace&         ws,
    uint32_t              M,
    bool                  single_slot_contiguous = true,
    const uint8_t*        active_mask = nullptr,
    const int8_t*         conv4_taps_flat = nullptr,
    GdpLazyCommitToken*   lazy_token = nullptr,
    const uint8_t*        e8p_table = nullptr,
    const CodecOps*       codec_ops = nullptr
);

// Graph warmup pad-row zeroing + non-finite state sanitizing
uint64_t sanitize_gdp_warmup_state(
    GdpSlotState& slot_state,
    float*        workspace_buf = nullptr,
    size_t        workspace_len = 0u,
    bool          zero_state    = false
) noexcept;

void zero_pad_rows(
    gpu::Stream&   stream,
    float*         buf,
    uint32_t       active_rows,
    uint32_t       total_rows,
    uint32_t       row_stride
);

// -----------------------------------------------------------------------------
// 6. NoPE 16:1 Sparse-MQA + DSA Indexer Structs & Exports (`nemochonk_dsa_mqa.cu`)
// -----------------------------------------------------------------------------
inline constexpr uint32_t kDsaKvPageTokens    = 16u;  // Matches 16-token FP8 IK envelope block
inline constexpr uint32_t kDsaSplitDThreshold = 32768u;

struct DsaLayerParams {
    QuantizedMatrix    wq;            // [dsa_q_heads * dsa_head_dim, dim]
    QuantizedMatrix    wk;            // [dsa_head_dim, dim]
    QuantizedMatrix    wv;            // [dsa_head_dim, dim]
    QuantizedMatrix    wo;            // [dim, dsa_q_heads * dsa_head_dim]

    // Lightning Indexer weights (BF16 / F32)
    QuantizedMatrix    idx_wq_b;      // [dsa_idx_heads * dsa_idx_dim, dim]
    QuantizedMatrix    idx_wk;        // [dsa_idx_dim, dim]
    QuantizedMatrix    idx_w_proj;    // [dsa_idx_heads, dim]
    std::vector<float> idx_q_norm_w;  // [dim] (optional)
    std::vector<float> idx_q_norm_b;  // [dim] (optional)
    std::vector<float> idx_k_norm_w;  // [dsa_idx_dim] (optional)
    std::vector<float> idx_k_norm_b;  // [dsa_idx_dim] (optional)
    std::vector<float> attn_sinks;    // [dsa_q_heads] (optional sink logits)
};

struct DsaKvPage {
    bool                 in_host_ring = false;
    uint32_t             used_tokens  = 0u;
    std::vector<uint8_t> k_fp8;      // [16, head_dim]
    std::vector<uint8_t> v_fp8;      // [16, head_dim]
    std::vector<int8_t>  k_i8;       // [16, head_dim] (K8V4_Paged)
    std::vector<uint8_t> v_i4;       // [16, head_dim / 2] (K8V4_Paged)
    std::vector<uint16_t> k_scales_f16; // [16, head_dim / 32]
    std::vector<uint16_t> v_scales_f16; // [16, head_dim / 32]
    std::vector<uint16_t> k_bf16;    // [16, head_dim] (BF16_Exact)
    std::vector<uint16_t> v_bf16;    // [16, head_dim] (BF16_Exact)
    std::vector<uint8_t> ik_fp8;     // [16, idx_dim]
    std::vector<uint8_t> ik_env_min; // [idx_dim] FP8 bounding envelope min across 16 tokens
    std::vector<uint8_t> ik_env_max; // [idx_dim] FP8 bounding envelope max across 16 tokens
};

struct DsaKvCache {
    KvCacheFormat          format             = KvCacheFormat::FP8_E4M3;
    uint32_t               head_dim           = 256u;
    uint32_t               idx_dim            = 128u;
    uint32_t               len                = 0u;
    uint32_t               vram_page_budget   = 0u; // 0 = unlimited; >0 moves cold pages to host ring
    std::vector<DsaKvPage> pages;

    void init(KvCacheFormat fmt, uint32_t hd, uint32_t idxd, uint32_t page_budget = 0u) {
        format = fmt;
        head_dim = hd;
        idx_dim = idxd;
        vram_page_budget = page_budget;
        len = 0u;
        pages.clear();
    }
    void reset() noexcept {
        len = 0u;
        pages.clear();
    }
    void truncate(uint32_t new_len) noexcept {
        if (new_len >= len) return;
        len = new_len;
        const uint32_t need_pages = (new_len + kDsaKvPageTokens - 1u) / kDsaKvPageTokens;
        if (need_pages < pages.size()) pages.resize(need_pages);
        if (!pages.empty() && new_len > 0u) {
            const uint32_t rem = new_len % kDsaKvPageTokens;
            pages.back().used_tokens = (rem == 0u) ? kDsaKvPageTokens : rem;
        }
    }
};

struct DsaSlotState {
    std::vector<DsaKvCache> layers;

    void init(const ModelConfig& cfg, KvCacheFormat fmt, uint32_t vram_page_budget = 0u) {
        layers.resize(cfg.n_dsa_layers);
        for (auto& c : layers) {
            c.init(fmt, cfg.dsa_head_dim, cfg.dsa_idx_dim, vram_page_budget);
        }
    }
    void reset() noexcept {
        for (auto& c : layers) c.reset();
    }
};

struct DsaWorkspace {
    std::vector<float>    q;            // [M, dsa_q_heads * dsa_head_dim]
    std::vector<float>    k_new;        // [M, dsa_head_dim]
    std::vector<float>    v_new;        // [M, dsa_head_dim]
    std::vector<float>    ik_new;       // [M, dsa_idx_dim]
    std::vector<float>    q_idx;        // [M, dsa_idx_heads * dsa_idx_dim]
    std::vector<float>    w_idx;        // [M, dsa_idx_heads]
    std::vector<float>    attn_out;     // [M, dsa_q_heads * dsa_head_dim]
    std::vector<int32_t>  topk_indices; // [M, dsa_topk]
    std::vector<uint32_t> topk_counts;  // [M]
    std::vector<uint32_t> row_kv_lens;  // [M]
    std::vector<uint32_t> tree_prefix;  // [M]

    void ensure(uint32_t max_rows, const ModelConfig& cfg) {
        const size_t mr = max_rows;
        const size_t qd = static_cast<size_t>(cfg.dsa_q_heads) * cfg.dsa_head_dim;
        const size_t id = static_cast<size_t>(cfg.dsa_idx_heads) * cfg.dsa_idx_dim;
        if (q.size() < mr * qd) q.resize(mr * qd, 0.0f);
        if (k_new.size() < mr * cfg.dsa_head_dim) k_new.resize(mr * cfg.dsa_head_dim, 0.0f);
        if (v_new.size() < mr * cfg.dsa_head_dim) v_new.resize(mr * cfg.dsa_head_dim, 0.0f);
        if (ik_new.size() < mr * cfg.dsa_idx_dim) ik_new.resize(mr * cfg.dsa_idx_dim, 0.0f);
        if (q_idx.size() < mr * id) q_idx.resize(mr * id, 0.0f);
        if (w_idx.size() < mr * cfg.dsa_idx_heads) w_idx.resize(mr * cfg.dsa_idx_heads, 0.0f);
        if (attn_out.size() < mr * qd) attn_out.resize(mr * qd, 0.0f);
        if (topk_indices.size() < mr * cfg.dsa_topk) topk_indices.resize(mr * cfg.dsa_topk, -1);
        if (topk_counts.size() < mr) topk_counts.resize(mr, 0u);
        if (row_kv_lens.size() < mr) row_kv_lens.resize(mr, 0u);
        if (tree_prefix.size() < mr) tree_prefix.resize(mr, 0u);
    }
};

void dsa_append_kv_token(
    DsaKvCache&  cache,
    const float* k_f32,  // [head_dim]
    const float* v_f32,  // [head_dim]
    const float* ik_f32  // [idx_dim]
) noexcept;

void dsa_lightning_select_topk(
    gpu::Stream&          stream,
    const ModelConfig&    cfg,
    const DsaLayerParams& params,
    const float*          x_mix,         // [M, dim]
    DsaKvCache* const*    row_caches,    // [M] KV cache ptr per row (nullable for pad rows)
    const uint32_t*       row_kv_lens,   // [M] visible KV length for each row
    int32_t*              out_indices,   // [M, dsa_topk] sorted ascending
    uint32_t*             out_counts,    // [M]
    DsaWorkspace&         ws,
    uint32_t              M,
    const uint8_t*        active_mask     = nullptr,
    const uint8_t*        causal_mask_8x8 = nullptr, // Optional [8, 8] tree causal mask
    const uint32_t*       tree_node_ids   = nullptr, // Optional [M] node index in 0..7
    const uint32_t*       tree_prefix_len = nullptr, // Optional [M] pre-tree KV length
    const uint8_t*        e8p_table       = nullptr,
    const CodecOps*       codec_ops       = nullptr
);

void mqa_latent512_chunk64_attend(
    gpu::Stream&          stream,
    const ModelConfig&    cfg,
    const DsaLayerParams& params,
    const float*          q_all,         // [M, dsa_q_heads, dsa_head_dim]
    DsaKvCache* const*    row_caches,    // [M]
    const uint32_t*       row_kv_lens,   // [M]
    const int32_t*        topk_indices,  // [M, dsa_topk] (ignored when bypass_topk is true for row)
    const uint32_t*       topk_counts,   // [M]
    float*                attn_out,      // [M, dsa_q_heads * dsa_head_dim]
    uint32_t              M,
    const uint8_t*        active_mask     = nullptr,
    const uint8_t*        causal_mask_8x8 = nullptr,
    const uint32_t*       tree_node_ids   = nullptr,
    const uint32_t*       tree_prefix_len = nullptr
);

void dsa_sublayer_forward(
    gpu::Stream&          stream,
    const ModelConfig&    cfg,
    const DsaLayerParams& params,
    DsaKvCache* const*    row_caches,    // [M] per-row slot KV cache (or single slot repeated)
    const int32_t*        row_slots,     // [M] slot ID (`< 0` = pad row), nullable for single-slot
    uint32_t              layer_idx,
    const float*          x_mix,         // [M, dim]
    float*                u_mix,         // [M, dim]
    DsaWorkspace&         ws,
    uint32_t              M,
    bool                  single_slot_contiguous = true,
    const uint8_t*        active_mask     = nullptr,
    const uint8_t*        causal_mask_8x8 = nullptr,
    const uint32_t*       tree_node_ids   = nullptr,
    const uint8_t*        e8p_table       = nullptr,
    const CodecOps*       codec_ops       = nullptr
);

// -----------------------------------------------------------------------------
// 7. WideResidual, DenseFFN & Latent-768 ShortcutMoE (`nemochonk_moe_tc.cu`)
// -----------------------------------------------------------------------------
struct DenseLayerParams {
    QuantizedMatrix w1; // [dense_hidden_dim, dim]
    QuantizedMatrix w2; // [dim, dense_hidden_dim]
};

struct MoeLayerParams {
    std::array<float, 3>                sc_alpha{1.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f};
    std::vector<float>                  sc_pre_norm;   // [dim]
    QuantizedMatrix                     gate;          // [n_experts, dim]
    std::vector<float>                  router_biases; // [n_experts]
    QuantizedMatrix                     down_proj;     // [latent_dim, dim]
    QuantizedMatrix                     up_proj;       // [dim, latent_dim]
    QuantizedMatrix                     shared_w1;     // [shared_hidden_dim, dim]
    QuantizedMatrix                     shared_w2;     // [dim, shared_hidden_dim]
    std::vector<StrataExpertEntryV11>   expert_entries;// [n_experts]
    std::vector<QuantizedMatrix>        expert_w1;     // [n_experts] ([expert_hidden, latent_dim])
    std::vector<QuantizedMatrix>        expert_w2;     // [n_experts] ([latent_dim, expert_hidden])
};

struct MoeWorkspace {
    std::vector<float>   logits;          // [M, n_experts]
    std::vector<int32_t> topk_ids;        // [M, experts_top_k]
    std::vector<float>   topk_weights;    // [M, experts_top_k]
    std::vector<float>   z_in;            // [M, latent_dim]
    std::vector<float>   pair_hidden;     // [M * experts_top_k, expert_hidden_dim]
    std::vector<float>   pair_out;        // [M * experts_top_k, latent_dim]
    std::vector<float>   z_routed;        // [M, latent_dim]
    std::vector<float>   z_norm;          // [M, latent_dim]
    std::vector<float>   u_routed;        // [M, dim]
    std::vector<float>   sh_hidden;       // [M, shared_hidden_dim]
    std::vector<float>   u_shared;        // [M, dim]
    std::vector<float>   host_partial;    // [M, latent_dim]
    std::vector<float>   dense_hidden;    // [M, dense_hidden_dim]

    void ensure(uint32_t max_rows, const ModelConfig& cfg) {
        const size_t mr = max_rows;
        const size_t mp = mr * cfg.experts_top_k;
        if (logits.size() < mr * cfg.n_experts) logits.resize(mr * cfg.n_experts, 0.0f);
        if (topk_ids.size() < mp) topk_ids.resize(mp, 0);
        if (topk_weights.size() < mp) topk_weights.resize(mp, 0.0f);
        if (z_in.size() < mr * cfg.latent_dim) z_in.resize(mr * cfg.latent_dim, 0.0f);
        if (pair_hidden.size() < mp * cfg.expert_hidden_dim) pair_hidden.resize(mp * cfg.expert_hidden_dim, 0.0f);
        if (pair_out.size() < mp * cfg.latent_dim) pair_out.resize(mp * cfg.latent_dim, 0.0f);
        if (z_routed.size() < mr * cfg.latent_dim) z_routed.resize(mr * cfg.latent_dim, 0.0f);
        if (z_norm.size() < mr * cfg.latent_dim) z_norm.resize(mr * cfg.latent_dim, 0.0f);
        if (u_routed.size() < mr * cfg.dim) u_routed.resize(mr * cfg.dim, 0.0f);
        if (sh_hidden.size() < mr * cfg.shared_hidden_dim) sh_hidden.resize(mr * cfg.shared_hidden_dim, 0.0f);
        if (u_shared.size() < mr * cfg.dim) u_shared.resize(mr * cfg.dim, 0.0f);
        if (host_partial.size() < mr * cfg.latent_dim) host_partial.resize(mr * cfg.latent_dim, 0.0f);
        if (dense_hidden.size() < mr * cfg.dense_hidden_dim) dense_hidden.resize(mr * cfg.dense_hidden_dim, 0.0f);
    }
};

void wide_read_rmsnorm(
    gpu::Stream&  stream,
    const float*  streams,     // [M, 3, dim]
    const float   alpha[3],
    const float*  norm_w,      // [dim]
    float*        x_out,       // [M, dim]
    uint32_t      M,
    uint32_t      dim,
    float         eps         = 1e-5f,
    const uint8_t* active_mask = nullptr
);

void wide_write(
    gpu::Stream&  stream,
    const float*  streams_in,  // [M, 3, dim]
    const float*  update,      // [M, dim]
    const float   w[3],
    const float   gamma[3],
    float*        streams_out, // [M, 3, dim]
    uint32_t      M,
    uint32_t      dim,
    const uint8_t* active_mask = nullptr
);

void dense_clamped_relu2_ffn(
    gpu::Stream&            stream,
    const ModelConfig&      cfg,
    const DenseLayerParams& params,
    const float*            x_ffn,       // [M, dim]
    float*                  u_ffn,       // [M, dim]
    MoeWorkspace&           ws,
    uint32_t                M,
    const uint8_t*          active_mask = nullptr,
    const uint8_t*          e8p_table   = nullptr,
    const CodecOps*         codec_ops   = nullptr
);

void moe_route_sigmoid_topk(
    gpu::Stream&          stream,
    const ModelConfig&    cfg,
    const MoeLayerParams& params,
    const float*          x_sc,        // [M, dim]
    int32_t*              topk_ids,    // [M, experts_top_k]
    float*                topk_w,      // [M, experts_top_k]
    float*                logits_buf,  // [M, n_experts]
    uint32_t              M,
    const uint8_t*        active_mask = nullptr,
    const uint8_t*        e8p_table   = nullptr,
    const CodecOps*       codec_ops   = nullptr
);

void shortcut_moe_forward(
    gpu::Stream&            stream,
    const ModelConfig&      cfg,
    const MoeLayerParams&   params,
    uint32_t                moe_slot,
    const float*            x_sc,        // [M, dim] from PRE-mixer `streams_pre`
    const float*            x_shared,    // [M, dim] from POST-mixer `streams_mid`
    float*                  u_ffn,       // [M, dim] = u_routed + u_shared
    MoeWorkspace&           ws,
    uint32_t                M,
    JoinWord*               join_word    = nullptr,
    uint64_t*               epoch_counter = nullptr,
    const uint8_t*          active_mask  = nullptr,
    const uint8_t*          e8p_table    = nullptr,
    const CodecOps*         codec_ops    = nullptr,
    const TierDispatchHook* tier_hook    = nullptr
);

} // namespace strata::nemochonk
