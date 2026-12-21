// src/ds4/ds4_bf16_ar.hpp - Portable FP32<->BF16 RNE conversion and TP all-reduce wire selection.
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define DS4_BF16_AR_HD __host__ __device__ __forceinline__
#else
#define DS4_BF16_AR_HD inline
#endif

namespace maya::ds4 {

constexpr int kArPrefillMinElems = 163840;   // T >= 32 at dim=5120

enum class ArWire : int { kF32 = 0, kF16 = 1, kBf16 = 2 };

DS4_BF16_AR_HD uint16_t f32_to_bf16_rn(float v) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    uint32_t u = __float_as_uint(v);
#else
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
#endif
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);   // quiet NaN
    u += 0x7fffu + ((u >> 16) & 1u);   // round-to-nearest-even
    return static_cast<uint16_t>(u >> 16);
}

DS4_BF16_AR_HD float bf16_to_f32(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(u);
#else
    float v = 0.0f;
    std::memcpy(&v, &u, sizeof(v));
    return v;
#endif
}

DS4_BF16_AR_HD ArWire select_ar_wire(int n, bool bf16_prefill, bool bf16_decode, bool f16, bool f16_prefill) {
    if ((bf16_prefill && n >= kArPrefillMinElems) || (bf16_decode && n < kArPrefillMinElems)) return ArWire::kBf16;
    if (f16 || (f16_prefill && n >= kArPrefillMinElems)) return ArWire::kF16;
    return ArWire::kF32;
}

}   // namespace maya::ds4
