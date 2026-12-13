#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstddef>

namespace ik2::pfx_half {

constexpr int kBlock = 256;

inline size_t bytes(int rows, int width) {
    return (size_t) rows * (sizeof(float) + (size_t) width * sizeof(__half));
}

// One FP32 scale per token followed by the contiguous FP16 rows. Only rows that could overflow FP16
// are scaled. The subtotal stays FP32 on the producing GPU until it is ready to transfer.
__global__ void pack(const float* __restrict__ subtotal, void* __restrict__ buffer, int rows, int width) {
    auto* scales = static_cast<float*>(buffer);
    auto* packed = reinterpret_cast<__half*>(scales + rows);
    const int row = blockIdx.x, thread = threadIdx.x;
    const size_t offset = (size_t) row * width;
    const float* input = subtotal + offset;
    float peak = 0.0f;
    for (int i = thread; i < width; i += kBlock) {
        const float x = fabsf(input[i]);
        if (x <= FLT_MAX) peak = fmaxf(peak, x);
    }
    for (int shift = 16; shift > 0; shift >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, shift));
    __shared__ float warp_peaks[kBlock / 32];
    if ((thread & 31) == 0) warp_peaks[thread / 32] = peak;
    __syncthreads();
    if (thread < 32) {
        peak = thread < kBlock / 32 ? warp_peaks[thread] : 0.0f;
        for (int shift = 16; shift > 0; shift >>= 1)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, shift));
        if (thread == 0) {
            warp_peaks[0] = peak <= 65504.0f ? 1.0f : peak * 0x1p-15f;
            scales[row] = warp_peaks[0];
        }
    }
    __syncthreads();
    const float inv = 1.0f / warp_peaks[0];
    for (int i = thread; i < width; i += kBlock)
        packed[offset + i] = __float2half_rn(__fmul_rn(input[i], inv));
}

__global__ void unpack(const void* __restrict__ buffer, float* __restrict__ output, int rows, int width) {
    const auto* scales = static_cast<const float*>(buffer);
    const auto* packed = reinterpret_cast<const __half*>(scales + rows);
    const int row = blockIdx.x;
    const float scale = scales[row];
    const size_t begin = (size_t) row * width;
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        output[begin + i] = __fmul_rn(__half2float(packed[begin + i]), scale);
}

// Single-pass decode and add. There is no expanded FP32 receive buffer.
__global__ void add(const void* __restrict__ buffer, float* __restrict__ output, int rows, int width) {
    const auto* scales = static_cast<const float*>(buffer);
    const auto* packed = reinterpret_cast<const __half*>(scales + rows);
    const int row = blockIdx.x;
    const size_t offset = (size_t) row * width;
    const float scale = scales[row];
    for (int i = threadIdx.x; i < width; i += kBlock) {
        const size_t index = offset + i;
        output[index] = __fadd_rn(output[index], __fmul_rn(__half2float(packed[index]), scale));
    }
}

}  // namespace ik2::pfx_half
