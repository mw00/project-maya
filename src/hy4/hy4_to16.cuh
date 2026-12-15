// src/hy4/hy4_to16.cuh - the vision tower's matrices in the file's other types made BF16 (or FP16): on the host, and on
// the GPU (hy4_vision.cu, its test: tests/hy4_vision_test.cu)
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace hy4 {
namespace {

// A layer's matrices in the file's other types (a quantized mmproj: Q8_0 blocks - an F16 scale and 32 int8 -, F16 where
// a row is no multiple of 32) are made BF16 (or FP16 when fp16=true) as a stage is gathered for its copy.
enum : int { kRaw = 0, kF16 = 1, kQ8 = 2, kBf16 = 3 };

// an F32's bits -> BF16: to nearest, ties to even. A NaN becomes 0x7fc0: rounded like a number, one with a large payload
// would carry over into a zero.
__host__ __device__ inline uint16_t bf16_of_bits(uint32_t u) {
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline float half_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {   // (subnormal)
            int sh = 0;
            uint32_t mm = m;
            while (!(mm & 0x400u)) {
                mm <<= 1;
                ++sh;
            }
            u = s | ((uint32_t) (113 - sh) << 23) | ((mm & 0x3ffu) << 13);
        }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return bf16_of_bits(u);
}

inline uint16_t f32_f16(float f) {
    if (std::isnan(f)) return 0x7e00u;
    if (f > 65504.0f) f = 65504.0f;
    else if (f < -65504.0f) f = -65504.0f;
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t abs_u = u & 0x7fffffffu;
    if (abs_u >= 0x477fe000u) return (uint16_t) (sign | 0x7bffu);
    if (abs_u < 0x38800000u) {
        if (abs_u < 0x33000000u) return (uint16_t) sign;
        const int exp = (int) (abs_u >> 23) - 127;
        const uint32_t mant = (abs_u & 0x7fffffu) | 0x800000u;
        const int shift = 1 - exp + 13;
        const uint32_t round_bit = 1u << (shift - 1);
        const uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t sub = mant >> shift;
        if (rem > round_bit || (rem == round_bit && (sub & 1u))) ++sub;
        return (uint16_t) (sign | sub);
    }
    const uint32_t exp16 = ((abs_u >> 23) - 112u) << 10;
    const uint32_t mant = abs_u & 0x7fffffu;
    uint32_t res = sign | exp16 | (mant >> 13);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) ++res;
    return (uint16_t) res;
}

// n values of src (kF16: n F16; kQ8: n / 32 blocks of 34 bytes) -> BF16 (fp16=false) or FP16 (fp16=true)
void to_16_host(const uint8_t* src, int kind, size_t n, uint8_t* dst8, bool fp16) {
    uint16_t* dst = (uint16_t*) dst8;
    if (kind == kF16) {
        if (fp16) {
            std::memcpy(dst8, src, n * 2);
            return;
        }
        for (size_t i = 0; i < n; ++i) {
            uint16_t h;
            std::memcpy(&h, src + 2 * i, 2);
            dst[i] = f32_bf16(half_f32(h));
        }
        return;
    }
    for (size_t b = 0; b < n / 32; ++b) {
        const uint8_t* blk = src + b * 34;
        uint16_t h;
        std::memcpy(&h, blk, 2);
        const float d = half_f32(h);
        const int8_t* q = (const int8_t*) (blk + 2);
        uint16_t* o = dst + b * 32;
        if (fp16) {
            for (int j = 0; j < 32; ++j) o[j] = f32_f16(d * (float) q[j]);
        } else {
            for (int j = 0; j < 32; ++j) o[j] = f32_bf16(d * (float) q[j]);
        }
    }
}

// the bytes n values take in the file (kQ8: n a multiple of 32)
inline size_t file_bytes(int kind, size_t n) { return kind == kQ8 ? n / 32 * 34 : n * 2; }

// to_16_host's BF16 on the GPU, the same bits: n values of src (kF16 or kQ8) -> dst
__global__ void to_bf16_file_kernel(const uint8_t* src, int kind, size_t n, uint16_t* dst) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const uint8_t* blk = src + i / 32 * 34;
        const uint16_t* h = (const uint16_t*) (kind == kQ8 ? blk : src + i * 2);
        float f = __half2float(__ushort_as_half(*h));
        if (kind == kQ8) f *= (float) ((const int8_t*) (blk + 2))[i % 32];
        dst[i] = bf16_of_bits(__float_as_uint(f));
    }
}

}  // namespace
}  // namespace hy4
