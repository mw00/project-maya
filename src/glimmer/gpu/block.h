/* SPDX-License-Identifier: MIT */
// a block's shared reductions and activations, one definition for every kernel file (ops.hip, q4x.hip)
#pragma once
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

#include "port.h"

// the sum of each thread's v over a block of NT threads, by a fixed tree (every thread gets it);
// wave-0 __shfl_down preserves the exact left-to-right binary tree order (0-ULP) with 0 LDS/barriers for NT <= 32
// and folds s=64/32 directly into wave-0 registers for NT >= 64
template <int NT>
__device__ inline float block_sum(float v, float* lds) {
  static_assert(NT > 0 && (NT & (NT - 1)) == 0, "NT must be a power of two");
  if constexpr (NT <= 32) {
    float u = v;
#pragma unroll
    for (int s = NT / 2; s > 0; s >>= 1) u += gl_shfl_down(u, s, 32);
    return gl_shfl(u, 0, 32);
  } else {
    lds[threadIdx.x] = v;
    __syncthreads();
    for (int s = NT / 2; s > 128; s >>= 1) {
      if (threadIdx.x < (uint32_t) s) lds[threadIdx.x] += lds[threadIdx.x + s];
      __syncthreads();
    }
    if (threadIdx.x < 32) {
      float u;
      if constexpr (NT >= 256)
        u = ((lds[threadIdx.x] + lds[threadIdx.x + 128]) + (lds[threadIdx.x + 64] + lds[threadIdx.x + 192])) +
            ((lds[threadIdx.x + 32] + lds[threadIdx.x + 160]) + (lds[threadIdx.x + 96] + lds[threadIdx.x + 224]));
      else if constexpr (NT >= 128)
        u = (lds[threadIdx.x] + lds[threadIdx.x + 64]) + (lds[threadIdx.x + 32] + lds[threadIdx.x + 96]);
      else
        u = lds[threadIdx.x] + lds[threadIdx.x + 32];
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) u += gl_shfl_down(u, s, 32);
      if (threadIdx.x == 0) lds[0] = u;
    }
    __syncthreads();
    const float r = lds[0];
    __syncthreads();
    return r;
  }
}

// the greatest of each thread's v over a block of NT threads, by the same tree
template <int NT>
__device__ inline float block_max(float v, float* lds) {
  static_assert(NT > 0 && (NT & (NT - 1)) == 0, "NT must be a power of two");
  if constexpr (NT <= 32) {
    float u = v;
#pragma unroll
    for (int s = NT / 2; s > 0; s >>= 1) u = fmaxf(u, gl_shfl_down(u, s, 32));
    return gl_shfl(u, 0, 32);
  } else {
    lds[threadIdx.x] = v;
    __syncthreads();
    for (int s = NT / 2; s > 128; s >>= 1) {
      if (threadIdx.x < (uint32_t) s) lds[threadIdx.x] = fmaxf(lds[threadIdx.x], lds[threadIdx.x + s]);
      __syncthreads();
    }
    if (threadIdx.x < 32) {
      float u;
      if constexpr (NT >= 256)
        u = fmaxf(fmaxf(fmaxf(lds[threadIdx.x], lds[threadIdx.x + 128]),
                        fmaxf(lds[threadIdx.x + 64], lds[threadIdx.x + 192])),
                  fmaxf(fmaxf(lds[threadIdx.x + 32], lds[threadIdx.x + 160]),
                        fmaxf(lds[threadIdx.x + 96], lds[threadIdx.x + 224])));
      else if constexpr (NT >= 128)
        u = fmaxf(fmaxf(lds[threadIdx.x], lds[threadIdx.x + 64]), fmaxf(lds[threadIdx.x + 32], lds[threadIdx.x + 96]));
      else
        u = fmaxf(lds[threadIdx.x], lds[threadIdx.x + 32]);
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) u = fmaxf(u, gl_shfl_down(u, s, 32));
      if (threadIdx.x == 0) lds[0] = u;
    }
    __syncthreads();
    const float r = lds[0];
    __syncthreads();
    return r;
  }
}

// the greatest of each thread's (v, i) over a block of NT threads - the lowest i among equal v - by the same tree
// (every thread gets it: its value into *v, its index returned)
template <int NT>
__device__ inline int block_argmax(float* v, int i, float* lds, int* ldi) {
  static_assert(NT > 0 && (NT & (NT - 1)) == 0, "NT must be a power of two");
  auto pick = [](float& a, int& ia, float b, int ib) {
    if (b > a || (b == a && ib < ia)) a = b, ia = ib;
  };
  if constexpr (NT <= 32) {
    float u = *v;
    int idx = i;
#pragma unroll
    for (int s = NT / 2; s > 0; s >>= 1) {
      const float o = gl_shfl_down(u, s, 32);
      const int oi = gl_shfl_down(idx, s, 32);
      pick(u, idx, o, oi);
    }
    *v = gl_shfl(u, 0, 32);
    return gl_shfl(idx, 0, 32);
  } else {
    lds[threadIdx.x] = *v, ldi[threadIdx.x] = i;
    __syncthreads();
    for (int s = NT / 2; s > 128; s >>= 1) {
      if (threadIdx.x < (uint32_t) s) {
        float a = lds[threadIdx.x];
        int ia = ldi[threadIdx.x];
        pick(a, ia, lds[threadIdx.x + s], ldi[threadIdx.x + s]);
        lds[threadIdx.x] = a, ldi[threadIdx.x] = ia;
      }
      __syncthreads();
    }
    if (threadIdx.x < 32) {
      float u = lds[threadIdx.x];
      int idx = ldi[threadIdx.x];
      if constexpr (NT >= 256) {
        pick(u, idx, lds[threadIdx.x + 128], ldi[threadIdx.x + 128]);
        float u1 = lds[threadIdx.x + 64];
        int idx1 = ldi[threadIdx.x + 64];
        pick(u1, idx1, lds[threadIdx.x + 192], ldi[threadIdx.x + 192]);
        pick(u, idx, u1, idx1);
        float u2 = lds[threadIdx.x + 32];
        int idx2 = ldi[threadIdx.x + 32];
        pick(u2, idx2, lds[threadIdx.x + 160], ldi[threadIdx.x + 160]);
        float u3 = lds[threadIdx.x + 96];
        int idx3 = ldi[threadIdx.x + 96];
        pick(u3, idx3, lds[threadIdx.x + 224], ldi[threadIdx.x + 224]);
        pick(u2, idx2, u3, idx3);
        pick(u, idx, u2, idx2);
      } else if constexpr (NT >= 128) {
        pick(u, idx, lds[threadIdx.x + 64], ldi[threadIdx.x + 64]);
        float u2 = lds[threadIdx.x + 32];
        int idx2 = ldi[threadIdx.x + 32];
        pick(u2, idx2, lds[threadIdx.x + 96], ldi[threadIdx.x + 96]);
        pick(u, idx, u2, idx2);
      } else {
        pick(u, idx, lds[threadIdx.x + 32], ldi[threadIdx.x + 32]);
      }
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) {
        const float o = gl_shfl_down(u, s, 32);
        const int oi = gl_shfl_down(idx, s, 32);
        pick(u, idx, o, oi);
      }
      if (threadIdx.x == 0) lds[0] = u, ldi[0] = idx;
    }
    __syncthreads();
    *v = lds[0];
    const int r = ldi[0];
    __syncthreads();
    return r;
  }
}

// one pick of a wave's top k (both families' routers): the wave's lanes hold a token's n keys in registers, lane l its
// R keys of ids l, l + 32, ... (v[r]: id l + 32 r); `taken` the lane's ids picked before (bit r). the greatest key
// not yet taken, the lowest id among equals - a scan in id order's pick - by shuffles, no barrier; its id returned,
// its key in *key, in every lane. a lane with none left offers kPickNone, which any id beats; the keys through
// pick_key (a NaN the least: it compares false both ways, and lanes that disagree on a pick each take their own id) -
// so the k picks are k ids below n, whatever the keys
constexpr int kPickNone = INT32_MAX;
__device__ inline float pick_key(float x) { return x == x ? x : -INFINITY; }
template <int R>
__device__ __attribute__((always_inline)) inline int wave_pick(const float* v, uint32_t n, uint32_t* taken,
                                                               float* key) {
  const uint32_t lane = threadIdx.x % 32;
  float bv = -INFINITY;
  int bi = kPickNone;
#pragma unroll
  for (int r = 0; r < R; r++) { /* ascending ids: a strict > keeps the lowest among equals */
    const uint32_t e = lane + 32u * (uint32_t) r;
    if (e < n && !(*taken >> r & 1) && (bi == kPickNone || v[r] > bv)) bv = v[r], bi = (int) e;
  }
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = gl_shfl_xor(bv, o, 32);
    const int oi = gl_shfl_xor(bi, o, 32);
    if (oi != kPickNone && (bi == kPickNone || ov > bv || (ov == bv && oi < bi))) bv = ov, bi = oi;
  }
  if (bi != kPickNone && (uint32_t) bi % 32 == lane) *taken |= 1u << ((uint32_t) bi / 32);
  *key = bv;
  return bi;
}

__device__ inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ inline float silu(float x) { return x / (1.0f + expf(-x)); }
// NaN-preserving SwiGLU with symmetric u-clamp and upper g-clamp (matches scalar swiglu_kernel & lane_swiglu 0-ULP)
__device__ inline float swiglu_clamped(float g, float u, float lim) {
  const float gv = g > lim ? lim : g;
  const float u1 = u < -lim ? -lim : u;
  const float uv = u1 > lim ? lim : u1;
  return silu(gv) * uv;
}
// ggml's Q8_0 block (quantize_row_q8_0): N values v[0], v[stride], ...: amax, d = amax / 127, q = round(x * (1 / d))
// (half away from zero) into q[0 .. N); d returned for the caller to store as f16 where its record keeps it
template <int N> __device__ inline float q8_0_block(const float* v, uint64_t stride, uint8_t* q) {
  bool any_nan = false;
  float amax = 0.0f;
  for (int j = 0; j < N; j++) {
    const float x = v[j * stride];
    if (isnan(x)) any_nan = true;
    amax = fmaxf(amax, fabsf(x));
  }
  if (any_nan) {
    for (int j = 0; j < N; j++) q[j] = 0u;
    return NAN;
  }
  const float d_raw = amax / 127.0f;
  const float d = isfinite(amax) ? fminf(d_raw, 65504.0f) : d_raw;
  const float inv = (d != 0.0f && isfinite(d)) ? 1.0f / d : 0.0f;
  const float id = isfinite(inv) ? inv : 0.0f;
  for (int j = 0; j < N; j++) {
    const float x = v[j * stride];
    const float qv = isfinite(x) ? fminf(fmaxf(x * id, -127.0f), 127.0f) : (x > 0.0f ? 127.0f : -127.0f);
    q[j] = (uint8_t) (int8_t) roundf(qv);
  }
  float dk = d;
  gl_keep(dk);
  return dk;
}
// wave-parallel Q8_0 block store (32 lanes, one lane per value): NaN/Inf-safe, IEEE double-rounded f16 scale via gl_keep
__device__ inline void q8_0_wave_store(float v, uint8_t* blk, uint32_t lane) {
  const bool any_nan = gl_ballot(isnan(v)) != 0u;
  float amax = fmaxf(0.0f, fabsf(v));
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, gl_shfl_xor(amax, o, 32));
  if (any_nan) {
    blk[2 + lane] = 0u;
    if (lane == 0) *(gl_f16*) blk = (gl_f16) NAN;
    return;
  }
  const float d_raw = amax / 127.0f;
  const float d = isfinite(amax) ? fminf(d_raw, 65504.0f) : d_raw;
  const float inv = (d != 0.0f && isfinite(d)) ? 1.0f / d : 0.0f;
  const float id = isfinite(inv) ? inv : 0.0f;
  const float q = isfinite(v) ? fminf(fmaxf(v * id, -127.0f), 127.0f) : (v > 0.0f ? 127.0f : -127.0f);
  blk[2 + lane] = (uint8_t) (int8_t) roundf(q);
  float dk = d;
  gl_keep(dk);
  if (lane == 0) *(gl_f16*) blk = (gl_f16) dk;
}
// F.softplus (and ggml's): above the threshold, x
constexpr float kSoftplusLinear = 20.0f;
__device__ inline float softplus(float x) { return x > kSoftplusLinear ? x : log1pf(expf(x)); }
