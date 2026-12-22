#pragma once
// src/glimmer/glimmer_kv_rows.hpp - where a position's K/V row is in the caches.
#include <cuda_runtime.h>

namespace strata::glimmer::kernels {

// Sliding-window K/V caches are rings of (window + kSwaRingSlack) rows, not of the window itself: a pass of T
// rows (a prompt chunk, a draft or verify block) writes its T keys before attending, and in a ring of exactly the
// window those writes replaced the oldest keys that the pass's own first rows still need. T <= kSwaRingSlack.
constexpr int kSwaRingSlack = 8192;
__host__ __device__ __forceinline__ int swa_ring(int sw_win) { return sw_win + kSwaRingSlack; }
__host__ __device__ __forceinline__ int swa_slot(int t, int sw_win) { return sw_win > 0 ? t % swa_ring(sw_win) : t; }

// ---- Q8 KV cache (--kv q8): int8 values with one fp16 scale per 32 elements.
// Cell layout: q[n_kv * head_dim] followed by half scales[n_kv * head_dim / 32].
// 272 bytes/token at n_kv=2, head_dim=128 (vs 512 bytes for FP16).
__host__ __device__ __forceinline__ int kv8_stride(int n_kv, int head_dim) {
    return n_kv * head_dim + (n_kv * head_dim / 32) * 2;
}

}  // namespace strata::glimmer::kernels
