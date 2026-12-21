// src/hy4/hy4_softmax.cuh - the vision tower's softmax over a row of attention scores (hy4_vision.cu, its test:
// tests/hy4_vision_test.cu)
#pragma once
#include <cmath>

#include <cuda_runtime.h>

namespace hy4 {
namespace {

// a row's values held in shared memory: 32 KB of them, every picture up to 8,192 patches (1920 x 1088 has 8,160). With
// 40 KB larger pictures were 1 to 2% slower on an RTX 3090.
constexpr int kSoftmaxHeld = 8192;

// the block's sum of v: a tree over each warp, then the warps in order (red: 32 values of shared memory)
__device__ float block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    __syncthreads();
    if (lane == 0) red[w] = v;
    __syncthreads();
    float s = 0.0f;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) s += red[i];
    return s;
}

// one block a row of n: softmax in place, the row in the card's memory (three reads, two writes). Used on AMD and Intel,
// where softmax_kernel has not been measured.
__global__ void softmax_plain_kernel(float* s, int n) {
    __shared__ float red[32];
    __shared__ float mw[32];
    float* r = s + (size_t) blockIdx.x * n;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, r[i]);
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) mw[w] = m;
    __syncthreads();
    m = -INFINITY;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) m = fmaxf(m, mw[i]);
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float e = expf(r[i] - m);
        r[i] = e;
        sum += e;
    }
    const float inv = 1.0f / block_sum(sum, red);
    for (int i = threadIdx.x; i < n; i += blockDim.x) r[i] *= inv;
}

// ... the same bits with the row's first `held` values (<= n) kept in shared memory meanwhile (held * 4 bytes of it), so the
// card's memory is read once and written once for them. What is past them is read three times and its exp taken twice, but
// written once. The order of the sums does not depend on `held`, so neither do the bits.
__global__ void softmax_kernel(float* s, int n, int held) {
    extern __shared__ float row[];
    __shared__ float red[32];
    __shared__ float mw[32];
    float* r = s + (size_t) blockIdx.x * n;
    float m = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = r[i];
        if (i < held) row[i] = v;
        m = fmaxf(m, v);
    }
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    if (lane == 0) mw[w] = m;
    __syncthreads();
    m = -INFINITY;
    for (int i = 0; i < (int) (blockDim.x >> 5); ++i) m = fmaxf(m, mw[i]);
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float e = expf((i < held ? row[i] : r[i]) - m);
        if (i < held) row[i] = e;
        sum += e;
    }
    const float inv = 1.0f / block_sum(sum, red);
    for (int i = threadIdx.x; i < n; i += blockDim.x) r[i] = (i < held ? row[i] : expf(r[i] - m)) * inv;
}

}  // namespace
}  // namespace hy4
