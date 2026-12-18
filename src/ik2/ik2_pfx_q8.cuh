#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cfloat>
#include <cstddef>
#include <cstdint>

namespace ik2::pfx_q8 {

constexpr int kBlock = 256;
constexpr int kGroup = 64;
constexpr int kFiniteMax = 126;
constexpr int kNaN = -128;
constexpr int kInf = 127;

__host__ __device__ inline size_t groups(size_t count) {
    return (count + kGroup - 1) / kGroup;
}

inline size_t bytes(size_t count) {
    return groups(count) * sizeof(float) + count * sizeof(int8_t);
}

inline unsigned grid(size_t count) {
    return (unsigned) ((groups(count) + kBlock / 32 - 1) / (kBlock / 32));
}

__device__ inline int8_t encode(float value, float peak) {
    if (isnan(value)) return kNaN;
    if (isinf(value)) return value > 0.0f ? kInf : -kInf;
    if (peak == 0.0f) return 0;
    return (int8_t) __float2int_rn(__fmul_rn(__fdiv_rn(value, peak), (float) kFiniteMax));
}

__device__ inline float decode(int8_t code, float peak) {
    if (code == kNaN) return CUDART_NAN_F;
    if (code == kInf) return CUDART_INF_F;
    if (code == -kInf) return -CUDART_INF_F;
    return __fmul_rn(__fmul_rn((float) code, 1.0f / kFiniteMax), peak);
}

__device__ inline float as_float(float value) { return value; }
__device__ inline float as_float(__half value) { return __half2float(value); }

// One warp per group. Sending the FP32 peak allows very small or large values and reserves
// out-of-band codes for nonfinite inputs. The planar layout keeps the bytes and peaks coalesced.
template<class Input>
__global__ void pack(const Input* __restrict__ input, void* __restrict__ buffer, size_t count) {
    const size_t warp = (size_t) blockIdx.x * (kBlock / 32) + threadIdx.x / 32;
    const size_t blocks = groups(count);
    if (warp >= blocks) return;

    auto* peaks = static_cast<float*>(buffer);
    auto* codes = reinterpret_cast<int8_t*>(peaks + blocks);
    const unsigned lane = threadIdx.x % 32;
    const size_t i = warp * kGroup + lane;
    const size_t j = i + 32;
    const float x = i < count ? as_float(input[i]) : 0.0f;
    const float y = j < count ? as_float(input[j]) : 0.0f;
    const float ax = fabsf(x), ay = fabsf(y);
    float peak = fmaxf(ax <= FLT_MAX ? ax : 0.0f, ay <= FLT_MAX ? ay : 0.0f);
    for (int shift = 16; shift > 0; shift >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, shift));

    if (lane == 0) peaks[warp] = peak;
    if (i < count) codes[i] = encode(x, peak);
    if (j < count) codes[j] = encode(y, peak);
}

// Decode directly into GPU 0's FP32 sum without materializing a receive slab of floats.
__global__ void add(const void* __restrict__ buffer, float* __restrict__ output, size_t count) {
    const size_t warp = (size_t) blockIdx.x * (kBlock / 32) + threadIdx.x / 32;
    const size_t blocks = groups(count);
    if (warp >= blocks) return;

    const auto* peaks = static_cast<const float*>(buffer);
    const auto* codes = reinterpret_cast<const int8_t*>(peaks + blocks);
    const float peak = peaks[warp];
    const size_t i = warp * kGroup + threadIdx.x % 32;
    const size_t j = i + 32;
    if (i < count) output[i] = __fadd_rn(output[i], decode(codes[i], peak));
    if (j < count) output[j] = __fadd_rn(output[j], decode(codes[j], peak));
}

__global__ void unpack_half(const void* __restrict__ buffer, __half* __restrict__ output, size_t count) {
    const size_t warp = (size_t) blockIdx.x * (kBlock / 32) + threadIdx.x / 32;
    const size_t blocks = groups(count);
    if (warp >= blocks) return;

    const auto* peaks = static_cast<const float*>(buffer);
    const auto* codes = reinterpret_cast<const int8_t*>(peaks + blocks);
    const float peak = peaks[warp];
    const size_t i = warp * kGroup + threadIdx.x % 32;
    const size_t j = i + 32;
    if (i < count) output[i] = __float2half_rn(decode(codes[i], peak));
    if (j < count) output[j] = __float2half_rn(decode(codes[j], peak));
}

}  // namespace ik2::pfx_q8
