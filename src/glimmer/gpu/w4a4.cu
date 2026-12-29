/* SPDX-License-Identifier: MIT */
// Whole-engine opt-in W4A4 (W4H32: RHT32 + gs=32 symmetric signed i4, native iu4 WMMA + packed dot4 decode).
// Implements glimmer/gpu/w4a4.h dense repack, fused norm/SwiGLU quant, 0-ULP M=1..4096 GEMM/GEMV, and fused gate+up.
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

#include <cmath>
#include <cstdint>

#include "block.h"
#include "launch.h"
#include "port.h"
#include "quant.h"
#include "w4a4_common.h"
#include "x16.h"

extern "C" {
#include "ops.h"
#include "w4a4.h"
#include "qtype.h"
}

namespace {

using launches::ok;
using launches::st;
using namespace w4a4;

// --- Universal GPU load-time repack: any QTYPE_DECODE -> RHT32 -> W4H32 (288 B / 16x32 sub-tile) ---

template <quant::Type T>
__global__ __launch_bounds__(256) void repack_w4h32_kernel(const uint8_t* __restrict__ src, uint32_t cols, uint32_t ng,
                                                           uint8_t* __restrict__ dst) {
  __shared__ float lds[8][32];
  const uint32_t r_tile = blockIdx.x, g = blockIdx.y;
  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t col_base = g * kGroup;
  uint8_t* sub = dst + ((uint64_t) r_tile * ng + g) * kSubTileBytes;

#pragma unroll
  for (uint32_t pass = 0u; pass < 2u; pass++) {
    const uint32_t r = pass * 8u + wave;
    const uint64_t row = (uint64_t) r_tile * kTile + r;
    if (lane < 4u) {
      const uint64_t elem = row * (uint64_t) cols + col_base + lane * 8u;
      const uint64_t blk_idx = elem / (uint64_t) quant::Block<T>::values;
      const int chunk = (int) ((elem % (uint64_t) quant::Block<T>::values) / quant::kChunk);
      float tmp[8];
      quant::decode<T>(src + blk_idx * quant::Block<T>::bytes, chunk, tmp);
#pragma unroll
      for (int j = 0; j < 8; j++) lds[wave][lane * 8u + (uint32_t) j] = tmp[j];
    }
    gl_wave_barrier();
    float v = rht32(lds[wave][lane], lane, col_base);
    float d_f = 0.0f;
    quant_pack_wave_i4(v, lane, true, (uint32_t*) (sub + r * 16u), d_f);
    if (lane == 0u) {
      const uint32_t hf = r & 1u, j = r >> 1;
      *(gl_f16*) (sub + 256u + (hf * 8u + j) * 2u) = (gl_f16) d_f;
    }
  }
}

template <quant::Type T>
bool launch_repack(const void* src, uint32_t rows, uint32_t cols, void* dst, void* stream) {
  if ((cols % (uint32_t) quant::Block<T>::values) != 0u) return false;
  const uint32_t r_tiles = rows / kTile, ng = cols / kGroup;
  repack_w4h32_kernel<T><<<dim3(r_tiles, ng), dim3(256), 0, st(stream)>>>((const uint8_t*) src, cols, ng,
                                                                          (uint8_t*) dst);
  return ok();
}

// --- Activation quantization (RHT32 + gs=32 symmetric signed i4, zero LDS, zero barriers!) ---

__global__ __launch_bounds__(256) void quant_x_kernel(const float* __restrict__ x, uint32_t xs, uint32_t ng,
                                                      uint8_t* __restrict__ aq, float* __restrict__ asx) {
  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t g = blockIdx.x * 8u + wave, t = blockIdx.y;
  if (g >= ng) return;
  const uint32_t cols_b = ng * 16u;
  const float v = rht32(x[(uint64_t) t * xs + g * kGroup + lane], lane, g * kGroup);
  float sx = 0.0f;
  quant_pack_wave_i4(v, lane, false, (uint32_t*) (aq + (uint64_t) t * cols_b + g * 16u), sx);
  if (lane == 0u) asx[(uint64_t) t * ng + g] = sx;
}

constexpr uint32_t kMaxRegs = 28u;
static_assert(kMaxRegs * 256u == OPS_RMS_ADD_MAX_DIM, "w4a4_rms max width matches OPS_RMS_ADD_MAX_DIM");

#if !defined(__CUDACC__)
__device__ inline void quant_regs_to_act(const float* vals, uint32_t ng, uint32_t n_iter, uint32_t tid, uint32_t row,
                                         uint8_t* aq, float* asx) {
  const uint32_t wave = tid >> 5, lane = tid & 31u;
  const uint32_t cols_b = ng * 16u;
  uint8_t* qr = aq + (uint64_t) row * cols_b;
  float* sr = asx + (uint64_t) row * ng;
  for (uint32_t it = 0u; it < n_iter; it++) {
    const uint32_t g = it * 8u + wave;
    if (g < ng) {
      const float v = rht32(vals[it], lane, g * kGroup);
      float sx = 0.0f;
      quant_pack_wave_i4(v, lane, false, (uint32_t*) (qr + g * 16u), sx);
      if (lane == 0u) sr[g] = sx;
    }
  }
}
#endif

#if defined(__CUDACC__)
// CUDA 1024-thread parallel-load (4x256, zero-spill, 0-ULP bit-exact to 256-thread block_sum) W4A4 RMSNorm + RHT32 quant.
__global__ __launch_bounds__(1024, 1) void rms_quant_kernel(const float* __restrict__ x, uint32_t xs,
                                                            const float* __restrict__ w, float eps, uint32_t ng,
                                                            float* __restrict__ y, uint32_t ys, uint8_t* __restrict__ aq,
                                                            float* __restrict__ asx) {
  constexpr uint32_t kPerT = (kMaxRegs + 3u) / 4u;
  __shared__ float sh_sq[kMaxRegs][256];
  __shared__ float lds[256];
  __shared__ float sh_r;
  const uint32_t row = blockIdx.x, tid = threadIdx.x, cols = ng * kGroup, n_iter = (ng + 7u) >> 3;
  const uint32_t sub_g = tid >> 8, lt = tid & 255u, wave = lt >> 5, lane = lt & 31u;
  const float* xr = x + (uint64_t) row * xs;
  float v_r[kPerT], w_r[kPerT];
#pragma unroll
  for (uint32_t k = 0u; k < kPerT; k++) {
    const uint32_t it = sub_g + k * 4u;
    if (it < n_iter) {
      const uint32_t g = it * 8u + wave;
      const float f = (g < ng) ? xr[g * kGroup + lane] : 0.0f;
      v_r[k] = f;
      w_r[k] = (w && g < ng) ? w[g * kGroup + lane] : 1.0f;
      sh_sq[it][lt] = f * f;
    }
  }
  __syncthreads();
  if (tid < 256u) {
    float ss = 0.0f;
    for (uint32_t it = 0u; it < n_iter; it++) ss += sh_sq[it][tid];
    lds[tid] = ss;
  }
  __syncthreads();
  if (tid < 32u) {
    float u = ((lds[tid] + lds[tid + 128u]) + (lds[tid + 64u] + lds[tid + 192u])) +
              ((lds[tid + 32u] + lds[tid + 160u]) + (lds[tid + 96u] + lds[tid + 224u]));
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) u += gl_shfl_down(u, s, 32);
    if (tid == 0u) sh_r = 1.0f / sqrtf(u / (float) cols + eps);
  }
  __syncthreads();
  const float r = sh_r;
  float* yr = y ? y + (uint64_t) row * ys : nullptr;
  const uint32_t cols_b = ng * 16u;
  uint8_t* qr = aq ? aq + (uint64_t) row * cols_b : nullptr;
  float* sr = asx ? asx + (uint64_t) row * ng : nullptr;
#pragma unroll
  for (uint32_t k = 0u; k < kPerT; k++) {
    const uint32_t it = sub_g + k * 4u;
    if (it < n_iter) {
      const uint32_t g = it * 8u + wave;
      if (g < ng) {
        const uint32_t c = g * kGroup + lane;
        const float o = w ? (v_r[k] * r) * w_r[k] : (v_r[k] * r);
        if (yr) yr[c] = o;
        if (qr) {
          const float vr = rht32(o, lane, g * kGroup);
          float sx = 0.0f;
          quant_pack_wave_i4(vr, lane, false, (uint32_t*) (qr + g * 16u), sx);
          if (lane == 0u) sr[g] = sx;
        }
      }
    }
  }
}

__global__ __launch_bounds__(1024, 1) void post_add_pre_kernel(float* __restrict__ h, float* __restrict__ y,
                                                               const float* __restrict__ w_post, float post_eps,
                                                               const float* __restrict__ w_next, float pre_eps,
                                                               uint32_t rows, uint32_t ng, float* __restrict__ xn,
                                                               uint8_t* __restrict__ aq, float* __restrict__ asx,
                                                               gl_f16* __restrict__ x16,
                                                               int32_t* __restrict__ overflow,
                                                               float* __restrict__ tap_dst, uint32_t tap_stride) {
  constexpr uint32_t kPerT = (kMaxRegs + 3u) / 4u;
  const uint32_t row = blockIdx.x, tid = threadIdx.x, cols = ng * kGroup, n_iter = (ng + 7u) >> 3;
  const uint32_t sub_g = tid >> 8, lt = tid & 255u, wave = lt >> 5, lane = lt & 31u;
  if (row >= rows) {
    if (x16) {
      for (uint32_t it = sub_g; it < n_iter; it += 4u) {
        const uint32_t g = it * 8u + wave;
        if (g < ng) mm::x16_put(x16, row, g * kGroup + lane, cols, 0.0f, overflow);
      }
    }
    return;
  }
  __shared__ float sh_sq[kMaxRegs][256];
  __shared__ float lds[256];
  __shared__ float sh_r[2];
  float* hr = h + (uint64_t) row * cols;
  float* yr = y + (uint64_t) row * cols;
  float* tr = tap_dst ? tap_dst + (uint64_t) row * tap_stride : nullptr;
  float y_r[kPerT], wp_r[kPerT], h_r[kPerT], wn_r[kPerT];
#pragma unroll
  for (uint32_t k = 0u; k < kPerT; k++) {
    const uint32_t it = sub_g + k * 4u;
    if (it < n_iter) {
      const uint32_t g = it * 8u + wave;
      if (g < ng) {
        const uint32_t c = g * kGroup + lane;
        const float f = yr[c];
        y_r[k] = f;
        wp_r[k] = w_post ? w_post[c] : 1.0f;
        h_r[k] = hr[c];
        wn_r[k] = w_next ? w_next[c] : 0.0f;
        sh_sq[it][lt] = f * f;
      } else {
        sh_sq[it][lt] = 0.0f;
      }
    }
  }
  if (w_post) {
    __syncthreads();
    if (tid < 256u) {
      float ss1 = 0.0f;
      for (uint32_t it = 0u; it < n_iter; it++) ss1 += sh_sq[it][tid];
      lds[tid] = ss1;
    }
    __syncthreads();
    if (tid < 32u) {
      float u = ((lds[tid] + lds[tid + 128u]) + (lds[tid + 64u] + lds[tid + 192u])) +
                ((lds[tid + 32u] + lds[tid + 160u]) + (lds[tid + 96u] + lds[tid + 224u]));
#pragma unroll
      for (int s = 16; s > 0; s >>= 1) u += gl_shfl_down(u, s, 32);
      if (tid == 0u) sh_r[0] = 1.0f / sqrtf(u / (float) cols + post_eps);
    }
    __syncthreads();
    const float r1 = sh_r[0];
#pragma unroll
    for (uint32_t k = 0u; k < kPerT; k++) {
      const uint32_t it = sub_g + k * 4u;
      if (it < n_iter) {
        const uint32_t g = it * 8u + wave;
        if (g < ng) {
          const uint32_t c = g * kGroup + lane;
          const float yp = (y_r[k] * r1) * wp_r[k];
          const float nv = h_r[k] + yp;
          h_r[k] = nv;
          hr[c] = nv;
          if (tr) tr[c] = nv;
          sh_sq[it][lt] = nv * nv;
        } else {
          sh_sq[it][lt] = 0.0f;
        }
      }
    }
  } else {
#pragma unroll
    for (uint32_t k = 0u; k < kPerT; k++) {
      const uint32_t it = sub_g + k * 4u;
      if (it < n_iter) {
        const uint32_t g = it * 8u + wave;
        if (g < ng) {
          const uint32_t c = g * kGroup + lane;
          const float nv = h_r[k] + y_r[k];
          h_r[k] = nv;
          hr[c] = nv;
          if (tr) tr[c] = nv;
          sh_sq[it][lt] = nv * nv;
        } else {
          sh_sq[it][lt] = 0.0f;
        }
      }
    }
  }
  if (!w_next) return;
  __syncthreads();
  if (tid < 256u) {
    float ss2 = 0.0f;
    for (uint32_t it = 0u; it < n_iter; it++) ss2 += sh_sq[it][tid];
    lds[tid] = ss2;
  }
  __syncthreads();
  if (tid < 32u) {
    float u = ((lds[tid] + lds[tid + 128u]) + (lds[tid + 64u] + lds[tid + 192u])) +
              ((lds[tid + 32u] + lds[tid + 160u]) + (lds[tid + 96u] + lds[tid + 224u]));
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) u += gl_shfl_down(u, s, 32);
    if (tid == 0u) sh_r[1] = 1.0f / sqrtf(u / (float) cols + pre_eps);
  }
  __syncthreads();
  const float r2 = sh_r[1];
  float* xnr = xn ? xn + (uint64_t) row * cols : nullptr;
  const uint32_t cols_b = ng * 16u;
  uint8_t* qr = aq ? aq + (uint64_t) row * cols_b : nullptr;
  float* sr = asx ? asx + (uint64_t) row * ng : nullptr;
#pragma unroll
  for (uint32_t k = 0u; k < kPerT; k++) {
    const uint32_t it = sub_g + k * 4u;
    if (it < n_iter) {
      const uint32_t g = it * 8u + wave;
      if (g < ng) {
        const uint32_t c = g * kGroup + lane;
        const float ov = (h_r[k] * r2) * wn_r[k];
        if (xnr) xnr[c] = ov;
        if (x16) mm::x16_put(x16, row, c, cols, ov, overflow);
        if (qr) {
          const float vr = rht32(ov, lane, g * kGroup);
          float sx = 0.0f;
          quant_pack_wave_i4(vr, lane, false, (uint32_t*) (qr + g * 16u), sx);
          if (lane == 0u) sr[g] = sx;
        }
      }
    }
  }
}
#else
__global__ __launch_bounds__(256) void rms_quant_kernel(const float* __restrict__ x, uint32_t xs,
                                                        const float* __restrict__ w, float eps, uint32_t ng,
                                                        float* __restrict__ y, uint32_t ys, uint8_t* __restrict__ aq,
                                                        float* __restrict__ asx) {
  __shared__ float lds[256];
  const uint32_t row = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t cols = ng * kGroup, n_iter = (ng + 7u) >> 3;
  const float* xr = x + (uint64_t) row * xs;
  float v[kMaxRegs];
  float ss = 0.0f;
  for (uint32_t it = 0u; it < n_iter; it++) {
    const uint32_t g = it * 8u + wave;
    const float f = (g < ng) ? xr[g * kGroup + lane] : 0.0f;
    v[it] = f;
    ss += f * f;
  }
  const float r = 1.0f / sqrtf(block_sum<256>(ss, lds) / (float) cols + eps);
  float* yr = y ? y + (uint64_t) row * ys : nullptr;
  for (uint32_t it = 0u; it < n_iter; it++) {
    const uint32_t g = it * 8u + wave;
    if (g < ng) {
      const uint32_t c = g * kGroup + lane;
      const float o = w ? (v[it] * r) * w[c] : (v[it] * r);
      v[it] = o;
      if (yr) yr[c] = o;
    }
  }
  if (aq) quant_regs_to_act(v, ng, n_iter, tid, row, aq, asx);
}

__global__ __launch_bounds__(256) void post_add_pre_kernel(float* __restrict__ h, float* __restrict__ y,
                                                           const float* __restrict__ w_post, float post_eps,
                                                           const float* __restrict__ w_next, float pre_eps,
                                                           uint32_t rows, uint32_t ng, float* __restrict__ xn,
                                                           uint8_t* __restrict__ aq, float* __restrict__ asx,
                                                           gl_f16* __restrict__ x16, int32_t* __restrict__ overflow,
                                                           float* __restrict__ tap_dst, uint32_t tap_stride) {
  const uint32_t row = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t cols = ng * kGroup, n_iter = (ng + 7u) >> 3;
  if (row >= rows) {
    if (x16) {
      for (uint32_t it = 0u; it < n_iter; it++) {
        const uint32_t g = it * 8u + wave;
        if (g < ng) mm::x16_put(x16, row, g * kGroup + lane, cols, 0.0f, overflow);
      }
    }
    return;
  }
  __shared__ float lds[256];
  float* hr = h + (uint64_t) row * cols;
  float* yr = y + (uint64_t) row * cols;
  float* tr = tap_dst ? tap_dst + (uint64_t) row * tap_stride : nullptr;
  float yv[kMaxRegs];
  float ss2 = 0.0f;
  if (w_post) {
    float ss1 = 0.0f;
    for (uint32_t it = 0u; it < n_iter; it++) {
      const uint32_t g = it * 8u + wave;
      const float f = (g < ng) ? yr[g * kGroup + lane] : 0.0f;
      yv[it] = f;
      ss1 += f * f;
    }
    const float r1 = 1.0f / sqrtf(block_sum<256>(ss1, lds) / (float) cols + post_eps);
    for (uint32_t it = 0u; it < n_iter; it++) {
      const uint32_t g = it * 8u + wave;
      if (g < ng) {
        const uint32_t c = g * kGroup + lane;
        const float yp = (yv[it] * r1) * w_post[c];
        const float nv = hr[c] + yp;
        yv[it] = nv;
        hr[c] = nv;
        if (tr) tr[c] = nv;
        ss2 += nv * nv;
      }
    }
  } else {
    for (uint32_t it = 0u; it < n_iter; it++) {
      const uint32_t g = it * 8u + wave;
      if (g < ng) {
        const uint32_t c = g * kGroup + lane;
        const float nv = hr[c] + yr[c];
        yv[it] = nv;
        hr[c] = nv;
        if (tr) tr[c] = nv;
        ss2 += nv * nv;
      }
    }
  }
  if (!w_next) return;
  const float r2 = 1.0f / sqrtf(block_sum<256>(ss2, lds) / (float) cols + pre_eps);
  float* xnr = xn ? xn + (uint64_t) row * cols : nullptr;
  for (uint32_t it = 0u; it < n_iter; it++) {
    const uint32_t g = it * 8u + wave;
    if (g < ng) {
      const uint32_t c = g * kGroup + lane;
      const float ov = (yv[it] * r2) * w_next[c];
      yv[it] = ov;
      if (xnr) xnr[c] = ov;
      if (x16) mm::x16_put(x16, row, c, cols, ov, overflow);
    }
  }
  if (aq) quant_regs_to_act(yv, ng, n_iter, tid, row, aq, asx);
}
#endif

__global__ __launch_bounds__(256) void swiglu_quant_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                                           uint32_t ng, float* __restrict__ out,
                                                           uint8_t* __restrict__ aq, float* __restrict__ asx) {
  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t g = blockIdx.x * 8u + wave, t = blockIdx.y;
  if (g >= ng) return;
  const uint32_t cols = ng * kGroup, cols_b = ng * 16u;
  const uint64_t idx = (uint64_t) t * cols + g * kGroup + lane;
  const float v = silu_f(gate[idx]) * up[idx];
  if (out) out[idx] = v;
  if (aq) {
    const float vr = rht32(v, lane, g * kGroup);
    float sx = 0.0f;
    quant_pack_wave_i4(vr, lane, false, (uint32_t*) (aq + (uint64_t) t * cols_b + g * 16u), sx);
    if (lane == 0u) asx[(uint64_t) t * ng + g] = sx;
  }
}

// --- Multi-output descriptor ---

struct MultiSpec {
  const uint8_t* w[W4A4_JOINT_MAX];
  float* y[W4A4_JOINT_MAX];
  uint32_t ys[W4A4_JOINT_MAX];
  uint32_t tile_end[W4A4_JOINT_MAX];
  uint32_t tile_base[W4A4_JOINT_MAX];
  uint32_t n_out;
};

__device__ inline int find_slice(const MultiSpec& ms, uint32_t global_tile, uint32_t& local_tile) {
  for (uint32_t i = 0u; i < ms.n_out; i++) {
    if (global_tile < ms.tile_end[i]) {
      local_tile = global_tile - ms.tile_base[i];
      return (int) i;
    }
  }
  local_tile = 0u;
  return -1;
}

// --- M = 1 decode kernel: 4 waves x 1 tile (8 groups in flight via coalesced uint4 loads, exact ascending g) ---

__global__ __launch_bounds__(128) void w4a4_decode1_kernel(MultiSpec ms, uint32_t ng, const uint8_t* __restrict__ aq,
                                                           const float* __restrict__ asx) {
  __shared__ float s_dw[8][16];
  __shared__ float s_p[8][16];
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t r = lane & 15u, hf = lane >> 4;
  const uint32_t slot = wave * 2u + hf;
  const uint32_t gtile = blockIdx.x;
  uint32_t ltile = 0u;
  const int si = find_slice(ms, gtile, ltile);
  if (si < 0) return;

  const uint8_t* w = ms.w[si] + (uint64_t) ltile * ng * kSubTileBytes;
  const uint32_t sc_off = 256u + ((r & 1u) * 8u + (r >> 1)) * 2u;
  float acc = 0.0f;

  for (uint32_t g0 = 0u; g0 < ng; g0 += 8u) {
    const uint32_t g = g0 + slot;
    if (g < ng) {
      const uint8_t* sub = w + (uint64_t) g * kSubTileBytes;
      const uint4 ww = *(const uint4*) (sub + r * 16u);
      const uint4 xx = *(const uint4*) (aq + g * 16u);
      const int32_t tot = dot16_i4(make_uint2(ww.x, ww.y), make_uint2(xx.x, xx.y)) +
                          dot16_i4(make_uint2(ww.z, ww.w), make_uint2(xx.z, xx.w));
      s_dw[slot][r] = (float) (*(const gl_f16*) (sub + sc_off));
      s_p[slot][r] = __fmul_rn((float) tot, asx[g]);
    }
    __syncthreads();
    if (slot == 0u) {
      const uint32_t lim = (ng - g0 < 8u) ? (ng - g0) : 8u;
      if (lim == 8u) {
#pragma unroll
        for (uint32_t s = 0u; s < 8u; s++) acc = fmaf(s_dw[s][r], s_p[s][r], acc);
      } else {
        for (uint32_t s = 0u; s < lim; s++) acc = fmaf(s_dw[s][r], s_p[s][r], acc);
      }
    }
    __syncthreads();
  }
  if (slot == 0u) ms.y[si][ltile * kTile + r] = acc;
}

#if !defined(__CUDACC__)
// --- M = 2..16 verify / multi-stream kernel: CH=4 burst-pipelined zero-LDS native v_wmma_i32_16x16x16_iu4_w32 ---

__global__ __launch_bounds__(128) void w4a4_wmma_small_kernel(MultiSpec ms, uint32_t ng, uint32_t n_tok,
                                                              const uint8_t* __restrict__ aq,
                                                              const float* __restrict__ asx) {
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t hf = lane >> 4, lr = lane & 15u;
  const uint32_t gtile = blockIdx.x * 4u + wave;
  uint32_t ltile = 0u;
  const int si = find_slice(ms, gtile, ltile);
  if (si < 0) return;

  const uint32_t cols_b = ng * 16u;
  const uint8_t* wp = ms.w[si] + (uint64_t) ltile * ng * kSubTileBytes;
  const bool tok_ok = lr < n_tok;
  const uint8_t* aqp = tok_ok ? (aq + (uint64_t) lr * cols_b) : nullptr;
  const float* sxp = tok_ok ? (asx + (uint64_t) lr * ng) : nullptr;
  gl_f8 acc = {};

  uint32_t g = 0u;
  for (; g + 4u <= ng; g += 4u) {
    const uint8_t* sub0 = wp + (uint64_t) g * kSubTileBytes;
    uint4 ww[4], dw[4], xv[4];
    float sx[4];
#pragma unroll
    for (uint32_t ch = 0u; ch < 4u; ch++) {
      ww[ch] = *(const uint4*) (sub0 + ch * kSubTileBytes + lr * 16u);
      dw[ch] = *(const uint4*) (sub0 + ch * kSubTileBytes + 256u + hf * 16u);
    }
    if (tok_ok) {
#pragma unroll
      for (uint32_t ch = 0u; ch < 4u; ch++) {
        xv[ch] = *(const uint4*) (aqp + (g + ch) * 16u);
        sx[ch] = sxp[g + ch];
      }
    } else {
#pragma unroll
      for (uint32_t ch = 0u; ch < 4u; ch++) {
        xv[ch] = make_uint4(0u, 0u, 0u, 0u);
        sx[ch] = 0.0f;
      }
    }
#pragma unroll
    for (uint32_t ch = 0u; ch < 4u; ch++) {
      gl_i8 id = {};
      id = gl_wmma_i4(gl_i2{(int) ww[ch].x, (int) ww[ch].y}, gl_i2{(int) xv[ch].x, (int) xv[ch].y}, id);
      id = gl_wmma_i4(gl_i2{(int) ww[ch].z, (int) ww[ch].w}, gl_i2{(int) xv[ch].z, (int) xv[ch].w}, id);
      float dv[8];
      unpack_scales8(dw[ch], dv);
#pragma unroll
      for (int j = 0; j < 8; j++) acc[j] = sub_accum(acc[j], dv[j], sx[ch], id[j]);
    }
  }
  for (; g < ng; g++) {
    const uint8_t* sub = wp + (uint64_t) g * kSubTileBytes;
    const uint4 ww = *(const uint4*) (sub + lr * 16u);
    const uint4 dw = *(const uint4*) (sub + 256u + hf * 16u);
    const uint4 xv = tok_ok ? *(const uint4*) (aqp + g * 16u) : make_uint4(0u, 0u, 0u, 0u);
    const float sx = tok_ok ? sxp[g] : 0.0f;
    gl_i8 id = {};
    id = gl_wmma_i4(gl_i2{(int) ww.x, (int) ww.y}, gl_i2{(int) xv.x, (int) xv.y}, id);
    id = gl_wmma_i4(gl_i2{(int) ww.z, (int) ww.w}, gl_i2{(int) xv.z, (int) xv.w}, id);
    float dv[8];
    unpack_scales8(dw, dv);
#pragma unroll
    for (int j = 0; j < 8; j++) acc[j] = sub_accum(acc[j], dv[j], sx, id[j]);
  }
  if (tok_ok) {
    float* yt = ms.y[si] + (uint64_t) lr * ms.ys[si] + ltile * kTile;
#pragma unroll
    for (int j = 0; j < 8; j++) yt[2 * j + hf] = acc[j];
  }
}
#endif

// --- M > 16 prefill kernel: double-buffered B-in-LDS iu4 WMMA + clean non-CH-aligned tail ---

template <int RN, int CH, int SWIZ>
__global__ __launch_bounds__(256) void w4a4_wmma_blds_kernel(MultiSpec ms, uint32_t ng, uint32_t n_tok,
                                                             const uint8_t* __restrict__ aq,
                                                             const float* __restrict__ asx) {
  static_assert(RN % 2 == 0, "RN even for paired v_dual_* scaling");
  constexpr int BN = RN * 16;
  constexpr uint32_t kNVec = (uint32_t) (BN * CH + 255u) / 256u;
  constexpr uint32_t kNSx = (uint32_t) (BN * CH + 255u) / 256u;

  __shared__ union {
    struct {
      uint4 sB[2][CH][BN + 1];
      float sSx[2][CH][BN + 1];
    } k;
    float out[16][128];
  } sh;

  uint32_t bx = blockIdx.x, by = blockIdx.y;
  swizzle_cta<SWIZ>(bx, by);

  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t hf = lane >> 4, lr = lane & 15u;
  const uint32_t gtile = bx * 8u + wave;
  const uint32_t tok_cta = by * (uint32_t) BN;
  const uint32_t cols_b = ng * 16u;
  const bool full_n = tok_cta + (uint32_t) BN <= n_tok;

  uint32_t ltile = 0u;
  const int si = find_slice(ms, gtile, ltile);
  const uint8_t* wp = si >= 0 ? ms.w[si] + (uint64_t) ltile * ng * kSubTileBytes : nullptr;

  gl_f8 acc[RN] = {};
  const uint32_t n_stages = ng / (uint32_t) CH;

  if (n_stages > 0u) {
#pragma unroll
    for (uint32_t k = 0u; k < kNVec; k++) {
      const uint32_t idx = tid + k * 256u;
      if (idx < (uint32_t) (BN * CH)) {
        const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH, gt = tok_cta + t_cta;
        sh.k.sB[0][ch][t_cta] =
            (full_n || gt < n_tok) ? *(const uint4*) (aq + (uint64_t) gt * cols_b + ch * 16u) : make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (uint32_t k = 0u; k < kNSx; k++) {
      const uint32_t idx = tid + k * 256u;
      if (idx < (uint32_t) (BN * CH)) {
        const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH, gt = tok_cta + t_cta;
        sh.k.sSx[0][ch][t_cta] = (full_n || gt < n_tok) ? asx[(uint64_t) gt * ng + ch] : 0.0f;
      }
    }
    __syncthreads();

    for (uint32_t st_i = 0u; st_i < n_stages; st_i++) {
      const int cur = (int) (st_i & 1u);
      const uint32_t g0 = st_i * (uint32_t) CH;

      uint4 ww_all[CH];
      uint4 dw_all[CH];
      if (wp) {
        const uint8_t* sub0 = wp + (uint64_t) g0 * kSubTileBytes;
#pragma unroll
        for (uint32_t ch = 0u; ch < (uint32_t) CH; ch++) {
          ww_all[ch] = *(const uint4*) (sub0 + ch * kSubTileBytes + lr * 16u);
          dw_all[ch] = *(const uint4*) (sub0 + ch * kSubTileBytes + 256u + hf * 16u);
        }
      }

      uint4 p_xv[kNVec];
      float p_sx[kNSx];
      if (st_i + 1u < n_stages) {
        const uint32_t ng0 = (st_i + 1u) * (uint32_t) CH;
#pragma unroll
        for (uint32_t k = 0u; k < kNVec; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) {
            const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH, gt = tok_cta + t_cta;
            p_xv[k] = (full_n || gt < n_tok) ? *(const uint4*) (aq + (uint64_t) gt * cols_b + (ng0 + ch) * 16u)
                                             : make_uint4(0u, 0u, 0u, 0u);
          }
        }
#pragma unroll
        for (uint32_t k = 0u; k < kNSx; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) {
            const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH, gt = tok_cta + t_cta;
            p_sx[k] = (full_n || gt < n_tok) ? asx[(uint64_t) gt * ng + ng0 + ch] : 0.0f;
          }
        }
      }

      if (wp) {
#pragma unroll
        for (uint32_t ch = 0u; ch < (uint32_t) CH; ch++) {
          const uint4 ww = ww_all[ch];
          const gl_i2 af0 = {(int) ww.x, (int) ww.y}, af1 = {(int) ww.z, (int) ww.w};
          float dv[8];
          unpack_scales8(dw_all[ch], dv);
#pragma unroll
          for (int rn = 0; rn < RN; rn += 2) {
            const uint32_t tc0 = (uint32_t) rn * kTile + lr, tc1 = (uint32_t) (rn + 1) * kTile + lr;
            const uint4 b0 = sh.k.sB[cur][ch][tc0], b1 = sh.k.sB[cur][ch][tc1];
            const float s0 = sh.k.sSx[cur][ch][tc0], s1 = sh.k.sSx[cur][ch][tc1];
            gl_i8 id0 = {}, id1 = {};
            id0 = gl_wmma_i4(af0, gl_i2{(int) b0.x, (int) b0.y}, id0);
            id1 = gl_wmma_i4(af0, gl_i2{(int) b1.x, (int) b1.y}, id1);
            id0 = gl_wmma_i4(af1, gl_i2{(int) b0.z, (int) b0.w}, id0);
            id1 = gl_wmma_i4(af1, gl_i2{(int) b1.z, (int) b1.w}, id1);
            float f0[8], f1[8], p0[8], p1[8];
#pragma unroll
            for (int j = 0; j < 8; j++) f0[j] = (float) id0[j], f1[j] = (float) id1[j];
#pragma unroll
            for (int j = 0; j < 8; j++) p0[j] = __fmul_rn(f0[j], s0), p1[j] = __fmul_rn(f1[j], s1);
#pragma unroll
            for (int j = 0; j < 8; j++) {
              acc[rn][j] = fmaf(dv[j], p0[j], acc[rn][j]);
              acc[rn + 1][j] = fmaf(dv[j], p1[j], acc[rn + 1][j]);
            }
          }
        }
      }

      if (st_i + 1u < n_stages) {
        const int nxt = cur ^ 1;
#pragma unroll
        for (uint32_t k = 0u; k < kNVec; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) sh.k.sB[nxt][idx % (uint32_t) CH][idx / (uint32_t) CH] = p_xv[k];
        }
#pragma unroll
        for (uint32_t k = 0u; k < kNSx; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) sh.k.sSx[nxt][idx % (uint32_t) CH][idx / (uint32_t) CH] = p_sx[k];
        }
        __syncthreads();
      }
    }
  }

  // Exact tail loop for non-(CH*32)-aligned cols (0-ULP identical to w4a4_decode1_kernel!)
  if (wp) {
    for (uint32_t g = n_stages * (uint32_t) CH; g < ng; g++) {
      const uint8_t* sub = wp + (uint64_t) g * kSubTileBytes;
      const uint4 ww = *(const uint4*) (sub + lr * 16u);
      const gl_i2 af0 = {(int) ww.x, (int) ww.y}, af1 = {(int) ww.z, (int) ww.w};
      float dv[8];
      unpack_scales8(*(const uint4*) (sub + 256u + hf * 16u), dv);
#pragma unroll
      for (int rn = 0; rn < RN; rn++) {
        const uint32_t gt = tok_cta + (uint32_t) rn * kTile + lr;
        const bool ok_t = full_n || gt < n_tok;
        const uint4 bv = ok_t ? *(const uint4*) (aq + (uint64_t) gt * cols_b + g * 16u) : make_uint4(0u, 0u, 0u, 0u);
        const float sx = ok_t ? asx[(uint64_t) gt * ng + g] : 0.0f;
        gl_i8 id = {};
        id = gl_wmma_i4(af0, gl_i2{(int) bv.x, (int) bv.y}, id);
        id = gl_wmma_i4(af1, gl_i2{(int) bv.z, (int) bv.w}, id);
        if (ok_t) {
#pragma unroll
          for (int j = 0; j < 8; j++) acc[rn][j] = sub_accum(acc[rn][j], dv[j], sx, id[j]);
        }
      }
    }
  }

  uint32_t ltile0 = 0u;
  const int si0 = find_slice(ms, bx * 8u, ltile0);
  const bool single_slice =
      (si0 >= 0) && (bx * 8u >= ms.tile_base[si0]) &&
      (bx * 8u + 8u <= ms.tile_end[si0] || (uint32_t) (si0 + 1) == ms.n_out);
  const bool coal_ok = single_slice && ((uintptr_t) ms.y[si0] % 16u == 0u) && ((ms.ys[si0] & 3u) == 0u);

  if (coal_ok) {
    float* y = ms.y[si0];
    const uint32_t ys = ms.ys[si0], cta_r0 = ltile0 * kTile;
    const uint32_t cta_tiles = (ms.tile_end[si0] - bx * 8u) < 8u ? (ms.tile_end[si0] - bx * 8u) : 8u;
    const uint32_t vec4_rows = (cta_tiles * kTile) >> 2;
    __syncthreads();
#pragma unroll 1
    for (int rn = 0; rn < RN; rn++) {
      if (si == si0) {
#pragma unroll
        for (int j = 0; j < 8; j++) sh.out[lr][wave * 16u + (uint32_t) (2 * j) + hf] = acc[rn][j];
      }
      __syncthreads();
#pragma unroll
      for (uint32_t k = 0u; k < 2u; k++) {
        const uint32_t idx = tid + k * 256u;
        const uint32_t lt = idx >> 5, col4 = idx & 31u;
        const uint32_t gt = tok_cta + (uint32_t) rn * kTile + lt;
        if ((full_n || gt < n_tok) && col4 < vec4_rows)
          *(float4*) (y + (uint64_t) gt * ys + cta_r0 + col4 * 4u) = *(const float4*) &sh.out[lt][col4 * 4u];
      }
      __syncthreads();
    }
  } else if (si >= 0) {
    float* y = ms.y[si];
    const uint32_t ys = ms.ys[si], r0 = ltile * kTile;
#pragma unroll
    for (int rn = 0; rn < RN; rn++) {
      const uint32_t gt = tok_cta + (uint32_t) rn * kTile + lr;
      if (!full_n && gt >= n_tok) continue;
      float* yt = y + (uint64_t) gt * ys + r0;
#pragma unroll
      for (int j = 0; j < 8; j++) yt[2 * j + hf] = acc[rn][j];
    }
  }
}

// --- Fused gate + up + SwiGLU directly into W4a4Act (zero F32 ga/up traffic, zero scratch!) ---
// 1 CTA = 128 output rows = 4 complete 32-element RHT32 output groups!

#if !defined(__CUDACC__)
__global__ __launch_bounds__(256) void w4a4_gate_up_swiglu_decode1(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, uint32_t in_ng, uint32_t out_ng,
    const uint8_t* __restrict__ iaq, const float* __restrict__ iasx, uint8_t* __restrict__ oaq,
    float* __restrict__ oasx) {
  __shared__ float sw_lds[128];
  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t r = lane & 15u, hf = lane >> 4;
  const uint32_t gtile = blockIdx.x * 8u + wave;
  const uint32_t n_tiles = out_ng * 2u;

  if (gtile < n_tiles) {
    const uint8_t* wgp = wg + (uint64_t) gtile * in_ng * kSubTileBytes;
    const uint8_t* wup = wu + (uint64_t) gtile * in_ng * kSubTileBytes;
    const uint32_t sc_off = 256u + ((r & 1u) * 8u + (r >> 1)) * 2u;
    float ag = 0.0f, au = 0.0f;
    uint32_t g0 = 0u;
    for (; g0 + 8u <= in_ng; g0 += 8u) {
      uint4 wgv[4], wuv[4], xx[4];
      float dg[4], du[4], sx[4];
#pragma unroll
      for (uint32_t p = 0u; p < 4u; p++) {
        const uint32_t g = g0 + p * 2u + hf;
        const uint8_t* sg = wgp + (uint64_t) g * kSubTileBytes;
        const uint8_t* su = wup + (uint64_t) g * kSubTileBytes;
        wgv[p] = *(const uint4*) (sg + r * 16u);
        wuv[p] = *(const uint4*) (su + r * 16u);
        dg[p] = (float) (*(const gl_f16*) (sg + sc_off));
        du[p] = (float) (*(const gl_f16*) (su + sc_off));
        xx[p] = *(const uint4*) (iaq + g * 16u);
        sx[p] = iasx[g];
      }
#pragma unroll
      for (uint32_t p = 0u; p < 4u; p++) {
        const int32_t tg = dot16_i4(make_uint2(wgv[p].x, wgv[p].y), make_uint2(xx[p].x, xx[p].y)) +
                           dot16_i4(make_uint2(wgv[p].z, wgv[p].w), make_uint2(xx[p].z, xx[p].w));
        const int32_t tu = dot16_i4(make_uint2(wuv[p].x, wuv[p].y), make_uint2(xx[p].x, xx[p].y)) +
                           dot16_i4(make_uint2(wuv[p].z, wuv[p].w), make_uint2(xx[p].z, xx[p].w));
        const float pg = __fmul_rn((float) tg, sx[p]);
        const float pu = __fmul_rn((float) tu, sx[p]);
        const float dg1 = gl_shfl_xor_f(dg[p], 16), du1 = gl_shfl_xor_f(du[p], 16);
        const float pg1 = gl_shfl_xor_f(pg, 16), pu1 = gl_shfl_xor_f(pu, 16);
        if (hf == 0u) {
          ag = fmaf(dg[p], pg, ag);
          au = fmaf(du[p], pu, au);
          ag = fmaf(dg1, pg1, ag);
          au = fmaf(du1, pu1, au);
        }
      }
    }
    for (; g0 < in_ng; g0 += 2u) {
      const uint32_t g = g0 + hf;
      float dg = 0.0f, du = 0.0f, pg = 0.0f, pu = 0.0f;
      if (g < in_ng) {
        const uint8_t* sg = wgp + (uint64_t) g * kSubTileBytes;
        const uint8_t* su = wup + (uint64_t) g * kSubTileBytes;
        const uint4 wgv = *(const uint4*) (sg + r * 16u);
        const uint4 wuv = *(const uint4*) (su + r * 16u);
        const uint4 xx = *(const uint4*) (iaq + g * 16u);
        const int32_t tg = dot16_i4(make_uint2(wgv.x, wgv.y), make_uint2(xx.x, xx.y)) +
                           dot16_i4(make_uint2(wgv.z, wgv.w), make_uint2(xx.z, xx.w));
        const int32_t tu = dot16_i4(make_uint2(wuv.x, wuv.y), make_uint2(xx.x, xx.y)) +
                           dot16_i4(make_uint2(wuv.z, wuv.w), make_uint2(xx.z, xx.w));
        const float sx = iasx[g];
        dg = (float) (*(const gl_f16*) (sg + sc_off));
        du = (float) (*(const gl_f16*) (su + sc_off));
        pg = __fmul_rn((float) tg, sx);
        pu = __fmul_rn((float) tu, sx);
      }
      const float dg1 = gl_shfl_xor_f(dg, 16), du1 = gl_shfl_xor_f(du, 16);
      const float pg1 = gl_shfl_xor_f(pg, 16), pu1 = gl_shfl_xor_f(pu, 16);
      if (hf == 0u) {
        ag = fmaf(dg, pg, ag);
        au = fmaf(du, pu, au);
        if (g0 + 1u < in_ng) {
          ag = fmaf(dg1, pg1, ag);
          au = fmaf(du1, pu1, au);
        }
      }
    }
    if (hf == 0u) sw_lds[wave * 16u + r] = silu_f(ag) * au;
  }
  __syncthreads();

  if (wave < 4u) {
    const uint32_t og = blockIdx.x * 4u + wave;
    if (og < out_ng) {
      const float v = rht32(sw_lds[wave * 32u + lane], lane, og * kGroup);
      float sx = 0.0f;
      quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + og * 16u), sx);
      if (lane == 0u) oasx[og] = sx;
    }
  }
}
#endif

// M = 2..16 fused gate + up + SwiGLU: zero-LDS-in-K-loop burst-pipelined iu4 WMMA (0 barriers in K-loop).
template <uint32_t CH>
__global__ __launch_bounds__(256) void w4a4_gate_up_swiglu_small(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, uint32_t in_ng, uint32_t out_ng, uint32_t n_tok,
    const uint8_t* __restrict__ iaq, const float* __restrict__ iasx, uint8_t* __restrict__ oaq,
    float* __restrict__ oasx) {
  __shared__ float sw_lds[16][128];
  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t hf = lane >> 4, lr = lane & 15u;
  const uint32_t gtile = blockIdx.x * 8u + wave;
  const uint32_t n_tiles = out_ng * 2u;
  const uint32_t in_cols_b = in_ng * 16u, out_cols_b = out_ng * 16u;
  const bool tok_ok = lr < n_tok;

  if (gtile < n_tiles) {
    const uint8_t* wgp = wg + (uint64_t) gtile * in_ng * kSubTileBytes;
    const uint8_t* wup = wu + (uint64_t) gtile * in_ng * kSubTileBytes;
    const uint8_t* aqp = tok_ok ? (iaq + (uint64_t) lr * in_cols_b) : nullptr;
    const float* sxp = tok_ok ? (iasx + (uint64_t) lr * in_ng) : nullptr;
    gl_f8 ag = {}, au = {};
    uint32_t g = 0u;
    for (; g + CH <= in_ng; g += CH) {
      const uint8_t* sg0 = wgp + (uint64_t) g * kSubTileBytes;
      const uint8_t* su0 = wup + (uint64_t) g * kSubTileBytes;
      uint4 wgv[CH], wuv[CH], dwg[CH], dwu[CH], xv[CH];
      float sx[CH];
#pragma unroll
      for (uint32_t ch = 0u; ch < CH; ch++) {
        wgv[ch] = *(const uint4*) (sg0 + ch * kSubTileBytes + lr * 16u);
        dwg[ch] = *(const uint4*) (sg0 + ch * kSubTileBytes + 256u + hf * 16u);
        wuv[ch] = *(const uint4*) (su0 + ch * kSubTileBytes + lr * 16u);
        dwu[ch] = *(const uint4*) (su0 + ch * kSubTileBytes + 256u + hf * 16u);
      }
      if (tok_ok) {
#pragma unroll
        for (uint32_t ch = 0u; ch < CH; ch++) {
          xv[ch] = *(const uint4*) (aqp + (g + ch) * 16u);
          sx[ch] = sxp[g + ch];
        }
      } else {
#pragma unroll
        for (uint32_t ch = 0u; ch < CH; ch++) {
          xv[ch] = make_uint4(0u, 0u, 0u, 0u);
          sx[ch] = 0.0f;
        }
      }
#pragma unroll
      for (uint32_t ch = 0u; ch < CH; ch++) {
        const gl_i2 bf0 = {(int) xv[ch].x, (int) xv[ch].y}, bf1 = {(int) xv[ch].z, (int) xv[ch].w};
        gl_i8 ig = {}, iu = {};
        ig = gl_wmma_i4(gl_i2{(int) wgv[ch].x, (int) wgv[ch].y}, bf0, ig);
        iu = gl_wmma_i4(gl_i2{(int) wuv[ch].x, (int) wuv[ch].y}, bf0, iu);
        ig = gl_wmma_i4(gl_i2{(int) wgv[ch].z, (int) wgv[ch].w}, bf1, ig);
        iu = gl_wmma_i4(gl_i2{(int) wuv[ch].z, (int) wuv[ch].w}, bf1, iu);
        float dg[8], du[8];
        unpack_scales8(dwg[ch], dg);
        unpack_scales8(dwu[ch], du);
#pragma unroll
        for (int j = 0; j < 8; j++) {
          ag[j] = sub_accum(ag[j], dg[j], sx[ch], ig[j]);
          au[j] = sub_accum(au[j], du[j], sx[ch], iu[j]);
        }
      }
    }
    for (; g < in_ng; g++) {
      const uint8_t* sg = wgp + (uint64_t) g * kSubTileBytes;
      const uint8_t* su = wup + (uint64_t) g * kSubTileBytes;
      const uint4 wgv = *(const uint4*) (sg + lr * 16u);
      const uint4 dwg = *(const uint4*) (sg + 256u + hf * 16u);
      const uint4 wuv = *(const uint4*) (su + lr * 16u);
      const uint4 dwu = *(const uint4*) (su + 256u + hf * 16u);
      const uint4 xv = tok_ok ? *(const uint4*) (aqp + g * 16u) : make_uint4(0u, 0u, 0u, 0u);
      const float sx = tok_ok ? sxp[g] : 0.0f;
      const gl_i2 bf0 = {(int) xv.x, (int) xv.y}, bf1 = {(int) xv.z, (int) xv.w};
      gl_i8 ig = {}, iu = {};
      ig = gl_wmma_i4(gl_i2{(int) wgv.x, (int) wgv.y}, bf0, ig);
      iu = gl_wmma_i4(gl_i2{(int) wuv.x, (int) wuv.y}, bf0, iu);
      ig = gl_wmma_i4(gl_i2{(int) wgv.z, (int) wgv.w}, bf1, ig);
      iu = gl_wmma_i4(gl_i2{(int) wuv.z, (int) wuv.w}, bf1, iu);
      float dg[8], du[8];
      unpack_scales8(dwg, dg);
      unpack_scales8(dwu, du);
#pragma unroll
      for (int j = 0; j < 8; j++) {
        ag[j] = sub_accum(ag[j], dg[j], sx, ig[j]);
        au[j] = sub_accum(au[j], du[j], sx, iu[j]);
      }
    }
    if (tok_ok) {
#pragma unroll
      for (int j = 0; j < 8; j++) sw_lds[lr][wave * 16u + (uint32_t) (2 * j) + hf] = silu_f(ag[j]) * au[j];
    }
  }
  __syncthreads();

  const uint32_t og_loc = wave & 3u, t_half = wave >> 2;
  const uint32_t og = blockIdx.x * 4u + og_loc;
  if (og < out_ng) {
    const uint32_t col_base = og * kGroup;
    for (uint32_t lt = t_half * 8u; lt < (t_half + 1u) * 8u && lt < n_tok; lt++) {
      const float v = rht32(sw_lds[lt][og_loc * 32u + lane], lane, col_base);
      float sx = 0.0f;
      quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + (uint64_t) lt * out_cols_b + og * 16u), sx);
      if (lane == 0u) oasx[(uint64_t) lt * out_ng + og] = sx;
    }
  }
}

template <int RN, int CH, int SWIZ>
__global__ __launch_bounds__(256) void w4a4_gate_up_swiglu_wmma(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, uint32_t in_ng, uint32_t out_ng, uint32_t n_tok,
    const uint8_t* __restrict__ iaq, const float* __restrict__ iasx, uint8_t* __restrict__ oaq,
    float* __restrict__ oasx) {
  constexpr int BN = RN * 16;
  constexpr uint32_t kNVec = (uint32_t) (BN * CH + 255u) / 256u;
  constexpr uint32_t kNSx = (uint32_t) (BN * CH + 255u) / 256u;

  __shared__ union {
    struct {
      uint4 sB[2][CH][BN + 1];
      float sSx[2][CH][BN + 1];
    } k;
    float out[16][128];
  } sh;

  uint32_t bx = blockIdx.x, by = blockIdx.y;
  swizzle_cta<SWIZ>(bx, by);

  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t hf = lane >> 4, lr = lane & 15u;
  const uint32_t gtile = bx * 8u + wave;
  const uint32_t n_tiles = out_ng * 2u;
  const uint32_t tok_cta = by * (uint32_t) BN;
  const uint32_t in_cols_b = in_ng * 16u, out_cols_b = out_ng * 16u;
  const bool full_n = tok_cta + (uint32_t) BN <= n_tok;
  const uint8_t* wgp = (gtile < n_tiles) ? (wg + (uint64_t) gtile * in_ng * kSubTileBytes) : nullptr;
  const uint8_t* wup = (gtile < n_tiles) ? (wu + (uint64_t) gtile * in_ng * kSubTileBytes) : nullptr;

  gl_f8 ag[RN] = {}, au[RN] = {};
  const uint32_t n_stages = in_ng / (uint32_t) CH;

  if (n_stages > 0u) {
#pragma unroll
    for (uint32_t k = 0u; k < kNVec; k++) {
      const uint32_t idx = tid + k * 256u;
      if (idx < (uint32_t) (BN * CH)) {
        const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH, gt = tok_cta + t_cta;
        sh.k.sB[0][ch][t_cta] = (full_n || gt < n_tok) ? *(const uint4*) (iaq + (uint64_t) gt * in_cols_b + ch * 16u)
                                                       : make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (uint32_t k = 0u; k < kNSx; k++) {
      const uint32_t idx = tid + k * 256u;
      if (idx < (uint32_t) (BN * CH)) {
        const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH, gt = tok_cta + t_cta;
        sh.k.sSx[0][ch][t_cta] = (full_n || gt < n_tok) ? iasx[(uint64_t) gt * in_ng + ch] : 0.0f;
      }
    }
    __syncthreads();

    for (uint32_t st_i = 0u; st_i < n_stages; st_i++) {
      const int cur = (int) (st_i & 1u);
      const uint32_t g0 = st_i * (uint32_t) CH;

      // Ping-pong gate <-> up prefetch: overlap wu[ch] loads with ag[ch] WMMA, and wg[ch+1] loads with au[ch] WMMA!
      uint4 wg4 = make_uint4(0u, 0u, 0u, 0u), dwg4 = make_uint4(0u, 0u, 0u, 0u);
      const uint8_t* sg0 = wgp ? (wgp + (uint64_t) g0 * kSubTileBytes) : nullptr;
      const uint8_t* su0 = wup ? (wup + (uint64_t) g0 * kSubTileBytes) : nullptr;
      if (sg0) {
        wg4 = *(const uint4*) (sg0 + lr * 16u);
        dwg4 = *(const uint4*) (sg0 + 256u + hf * 16u);
      }

      uint4 p_xv[kNVec];
      float p_sx[kNSx];
      if (st_i + 1u < n_stages) {
        const uint32_t ng0 = (st_i + 1u) * (uint32_t) CH;
#pragma unroll
        for (uint32_t k = 0u; k < kNVec; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) {
            const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH, gt = tok_cta + t_cta;
            p_xv[k] = (full_n || gt < n_tok) ? *(const uint4*) (iaq + (uint64_t) gt * in_cols_b + (ng0 + ch) * 16u)
                                             : make_uint4(0u, 0u, 0u, 0u);
          }
        }
#pragma unroll
        for (uint32_t k = 0u; k < kNSx; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) {
            const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH, gt = tok_cta + t_cta;
            p_sx[k] = (full_n || gt < n_tok) ? iasx[(uint64_t) gt * in_ng + ng0 + ch] : 0.0f;
          }
        }
      }

      if (sg0) {
#pragma unroll 1
        for (uint32_t ch = 0u; ch < (uint32_t) CH; ch++) {
          const uint4 wu4 = *(const uint4*) (su0 + ch * kSubTileBytes + lr * 16u);
          const uint4 dwu4 = *(const uint4*) (su0 + ch * kSubTileBytes + 256u + hf * 16u);
          float dv[8];
          unpack_scales8(dwg4, dv);
          const gl_i2 ag0 = {(int) wg4.x, (int) wg4.y}, ag1 = {(int) wg4.z, (int) wg4.w};
          if constexpr (RN % 2 == 0) {
#pragma unroll
            for (int rn = 0; rn < RN; rn += 2) {
              const uint32_t tc0 = (uint32_t) rn * kTile + lr, tc1 = (uint32_t) (rn + 1) * kTile + lr;
              const uint4 b0 = sh.k.sB[cur][ch][tc0], b1 = sh.k.sB[cur][ch][tc1];
              const float s0 = sh.k.sSx[cur][ch][tc0], s1 = sh.k.sSx[cur][ch][tc1];
              gl_i8 id0 = {}, id1 = {};
              id0 = gl_wmma_i4(ag0, gl_i2{(int) b0.x, (int) b0.y}, id0);
              id1 = gl_wmma_i4(ag0, gl_i2{(int) b1.x, (int) b1.y}, id1);
              id0 = gl_wmma_i4(ag1, gl_i2{(int) b0.z, (int) b0.w}, id0);
              id1 = gl_wmma_i4(ag1, gl_i2{(int) b1.z, (int) b1.w}, id1);
              float f0[8], f1[8], p0[8], p1[8];
#pragma unroll
              for (int j = 0; j < 8; j++) f0[j] = (float) id0[j], f1[j] = (float) id1[j];
#pragma unroll
              for (int j = 0; j < 8; j++) p0[j] = __fmul_rn(f0[j], s0), p1[j] = __fmul_rn(f1[j], s1);
#pragma unroll
              for (int j = 0; j < 8; j++) {
                ag[rn][j] = fmaf(dv[j], p0[j], ag[rn][j]);
                ag[rn + 1][j] = fmaf(dv[j], p1[j], ag[rn + 1][j]);
              }
            }
          } else {
            const uint4 bv = sh.k.sB[cur][ch][lr];
            const float sx = sh.k.sSx[cur][ch][lr];
            gl_i8 id = {};
            id = gl_wmma_i4(ag0, gl_i2{(int) bv.x, (int) bv.y}, id);
            id = gl_wmma_i4(ag1, gl_i2{(int) bv.z, (int) bv.w}, id);
#pragma unroll
            for (int j = 0; j < 8; j++) ag[0][j] = sub_accum(ag[0][j], dv[j], sx, id[j]);
          }
          if (ch + 1u < (uint32_t) CH) {
            wg4 = *(const uint4*) (sg0 + (ch + 1u) * kSubTileBytes + lr * 16u);
            dwg4 = *(const uint4*) (sg0 + (ch + 1u) * kSubTileBytes + 256u + hf * 16u);
          }
          unpack_scales8(dwu4, dv);
          const gl_i2 au0 = {(int) wu4.x, (int) wu4.y}, au1 = {(int) wu4.z, (int) wu4.w};
          if constexpr (RN % 2 == 0) {
#pragma unroll
            for (int rn = 0; rn < RN; rn += 2) {
              const uint32_t tc0 = (uint32_t) rn * kTile + lr, tc1 = (uint32_t) (rn + 1) * kTile + lr;
              const uint4 b0 = sh.k.sB[cur][ch][tc0], b1 = sh.k.sB[cur][ch][tc1];
              const float s0 = sh.k.sSx[cur][ch][tc0], s1 = sh.k.sSx[cur][ch][tc1];
              gl_i8 id0 = {}, id1 = {};
              id0 = gl_wmma_i4(au0, gl_i2{(int) b0.x, (int) b0.y}, id0);
              id1 = gl_wmma_i4(au0, gl_i2{(int) b1.x, (int) b1.y}, id1);
              id0 = gl_wmma_i4(au1, gl_i2{(int) b0.z, (int) b0.w}, id0);
              id1 = gl_wmma_i4(au1, gl_i2{(int) b1.z, (int) b1.w}, id1);
              float f0[8], f1[8], p0[8], p1[8];
#pragma unroll
              for (int j = 0; j < 8; j++) f0[j] = (float) id0[j], f1[j] = (float) id1[j];
#pragma unroll
              for (int j = 0; j < 8; j++) p0[j] = __fmul_rn(f0[j], s0), p1[j] = __fmul_rn(f1[j], s1);
#pragma unroll
              for (int j = 0; j < 8; j++) {
                au[rn][j] = fmaf(dv[j], p0[j], au[rn][j]);
                au[rn + 1][j] = fmaf(dv[j], p1[j], au[rn + 1][j]);
              }
            }
          } else {
            const uint4 bv = sh.k.sB[cur][ch][lr];
            const float sx = sh.k.sSx[cur][ch][lr];
            gl_i8 id = {};
            id = gl_wmma_i4(au0, gl_i2{(int) bv.x, (int) bv.y}, id);
            id = gl_wmma_i4(au1, gl_i2{(int) bv.z, (int) bv.w}, id);
#pragma unroll
            for (int j = 0; j < 8; j++) au[0][j] = sub_accum(au[0][j], dv[j], sx, id[j]);
          }
        }
      }

      if (st_i + 1u < n_stages) {
        const int nxt = cur ^ 1;
#pragma unroll
        for (uint32_t k = 0u; k < kNVec; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) sh.k.sB[nxt][idx % (uint32_t) CH][idx / (uint32_t) CH] = p_xv[k];
        }
#pragma unroll
        for (uint32_t k = 0u; k < kNSx; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) sh.k.sSx[nxt][idx % (uint32_t) CH][idx / (uint32_t) CH] = p_sx[k];
        }
        __syncthreads();
      }
    }
  }

  // Exact tail for non-(CH*32)-aligned cols
  if (wgp) {
    for (uint32_t g = n_stages * (uint32_t) CH; g < in_ng; g++) {
      const uint8_t* sg = wgp + (uint64_t) g * kSubTileBytes;
      const uint8_t* su = wup + (uint64_t) g * kSubTileBytes;
      const uint4 wg4 = *(const uint4*) (sg + lr * 16u);
      const uint4 wu4 = *(const uint4*) (su + lr * 16u);
      float dg[8], du[8];
      unpack_scales8(*(const uint4*) (sg + 256u + hf * 16u), dg);
      unpack_scales8(*(const uint4*) (su + 256u + hf * 16u), du);
      const gl_i2 ag0 = {(int) wg4.x, (int) wg4.y}, ag1 = {(int) wg4.z, (int) wg4.w};
      const gl_i2 au0 = {(int) wu4.x, (int) wu4.y}, au1 = {(int) wu4.z, (int) wu4.w};
#pragma unroll
      for (int rn = 0; rn < RN; rn++) {
        const uint32_t gt = tok_cta + (uint32_t) rn * kTile + lr;
        const bool ok_t = full_n || gt < n_tok;
        const uint4 bv = ok_t ? *(const uint4*) (iaq + (uint64_t) gt * in_cols_b + g * 16u) : make_uint4(0u, 0u, 0u, 0u);
        const float sx = ok_t ? iasx[(uint64_t) gt * in_ng + g] : 0.0f;
        const gl_i2 bf0 = {(int) bv.x, (int) bv.y}, bf1 = {(int) bv.z, (int) bv.w};
        gl_i8 ig = {}, iu = {};
        ig = gl_wmma_i4(ag0, bf0, ig);
        iu = gl_wmma_i4(au0, bf0, iu);
        ig = gl_wmma_i4(ag1, bf1, ig);
        iu = gl_wmma_i4(au1, bf1, iu);
        if (ok_t) {
#pragma unroll
          for (int j = 0; j < 8; j++) {
            ag[rn][j] = sub_accum(ag[rn][j], dg[j], sx, ig[j]);
            au[rn][j] = sub_accum(au[rn][j], du[j], sx, iu[j]);
          }
        }
      }
    }
  }

  // Write silu(ag) * au into sh.out[16][128], then RHT32 + pack 4 output groups of 32 directly into out_act!
  __syncthreads();
#pragma unroll 1
  for (int rn = 0; rn < RN; rn++) {
    if (wgp) {
#pragma unroll
      for (int j = 0; j < 8; j++) sh.out[lr][wave * 16u + (uint32_t) (2 * j) + hf] = silu_f(ag[rn][j]) * au[rn][j];
    }
    __syncthreads();
#pragma unroll
    for (uint32_t tp = 0u; tp < 2u; tp++) {
      const uint32_t lt = tp * 8u + wave;
      const uint32_t gt = tok_cta + (uint32_t) rn * kTile + lt;
      if (full_n || gt < n_tok) {
#pragma unroll
        for (uint32_t gi = 0u; gi < 4u; gi++) {
          const uint32_t og = bx * 4u + gi;
          if (og < out_ng) {
            const float v = rht32(sh.out[lt][gi * 32u + lane], lane, og * kGroup);
            float sx = 0.0f;
            quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + (uint64_t) gt * out_cols_b + og * 16u), sx);
            if (lane == 0u) oasx[(uint64_t) gt * out_ng + og] = sx;
          }
        }
      }
    }
    __syncthreads();
  }
}

#if defined(__CUDACC__)
// --- Native Blackwell/Ampere Tensor Core W4A4 kernels (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32, 0-ULP) ---

// K-split M = 1 decode kernel (1 tile/CTA, 8 waves = 16 groups/iter, 1-barrier ping-pong + prefetch, 0-ULP).
__global__ __launch_bounds__(256) void w4a4_decode1_cuda_ks16(MultiSpec ms, uint32_t ng,
                                                              const uint8_t* __restrict__ aq,
                                                              const float* __restrict__ asx) {
  __shared__ float s_dw[2][16][16], s_p[2][16][16];
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t r = lane & 15u, hf = lane >> 4;
  const uint32_t slot = wave * 2u + hf;
  const uint32_t gtile = blockIdx.x;
  uint32_t ltile = 0u;
  const int si = find_slice(ms, gtile, ltile);
  if (si < 0) return;

  const uint8_t* w = ms.w[si] + (uint64_t) ltile * ng * kSubTileBytes;
  const uint32_t sc_off = 256u + ((r & 1u) * 8u + (r >> 1)) * 2u;
  float acc = 0.0f;

  uint4 ww = make_uint4(0u, 0u, 0u, 0u), xx = make_uint4(0u, 0u, 0u, 0u);
  float dw = 0.0f, sx = 0.0f;
  if (slot < ng) {
    const uint8_t* sub = w + (uint64_t) slot * kSubTileBytes;
    ww = *(const uint4*) (sub + r * 16u);
    dw = (float) (*(const gl_f16*) (sub + sc_off));
    xx = *(const uint4*) (aq + slot * 16u);
    sx = asx[slot];
  }
  int buf = 0;
  for (uint32_t g0 = 0u; g0 < ng; g0 += 16u) {
    const uint32_t g = g0 + slot, gn = g + 16u;
    uint4 nww = make_uint4(0u, 0u, 0u, 0u), nxx = make_uint4(0u, 0u, 0u, 0u);
    float ndw = 0.0f, nsx = 0.0f;
    if (gn < ng) {
      const uint8_t* sub = w + (uint64_t) gn * kSubTileBytes;
      nww = *(const uint4*) (sub + r * 16u);
      ndw = (float) (*(const gl_f16*) (sub + sc_off));
      nxx = *(const uint4*) (aq + gn * 16u);
      nsx = asx[gn];
    }
    if (g < ng) {
      const int32_t tot = dot16_i4(make_uint2(ww.x, ww.y), make_uint2(xx.x, xx.y)) +
                          dot16_i4(make_uint2(ww.z, ww.w), make_uint2(xx.z, xx.w));
      s_dw[buf][slot][r] = dw;
      s_p[buf][slot][r] = __fmul_rn((float) tot, sx);
    }
    __syncthreads();
    if (slot == 0u) {
      const uint32_t lim = (ng - g0 < 16u) ? (ng - g0) : 16u;
      if (lim == 16u) {
#pragma unroll
        for (uint32_t s = 0u; s < 16u; s++) acc = fmaf(s_dw[buf][s][r], s_p[buf][s][r], acc);
      } else {
        for (uint32_t s = 0u; s < lim; s++) acc = fmaf(s_dw[buf][s][r], s_p[buf][s][r], acc);
      }
    }
    ww = nww;
    xx = nxx;
    dw = ndw;
    sx = nsx;
    buf ^= 1;
  }
  if (slot == 0u) ms.y[si][ltile * kTile + r] = acc;
}

// K-split M = 2 verify kernel (1 tile/CTA, 16 groups/iter via dot16_i4, 1-barrier ping-pong + prefetch, 0-ULP).
__global__ __launch_bounds__(256) void w4a4_mat_dot2_cuda_ks16(MultiSpec ms, uint32_t ng,
                                                               const uint8_t* __restrict__ aq,
                                                               const float* __restrict__ asx) {
  __shared__ float s_dw[2][16][16], s_p[2][16][2][16];
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t r = lane & 15u, hf = lane >> 4;
  const uint32_t slot = wave * 2u + hf;
  const uint32_t gtile = blockIdx.x;
  uint32_t ltile = 0u;
  const int si = find_slice(ms, gtile, ltile);
  if (si < 0) return;

  const uint32_t cols_b = ng * 16u;
  const uint8_t* w = ms.w[si] + (uint64_t) ltile * ng * kSubTileBytes;
  const uint8_t* aq1 = aq + cols_b;
  const float* sx1p = asx + ng;
  const uint32_t sc_off = 256u + ((r & 1u) * 8u + (r >> 1)) * 2u;
  float acc0 = 0.0f, acc1 = 0.0f;

  uint4 ww = make_uint4(0u, 0u, 0u, 0u), x0 = make_uint4(0u, 0u, 0u, 0u), x1 = make_uint4(0u, 0u, 0u, 0u);
  float dw = 0.0f, s0 = 0.0f, s1 = 0.0f;
  if (slot < ng) {
    const uint8_t* sub = w + (uint64_t) slot * kSubTileBytes;
    ww = *(const uint4*) (sub + r * 16u);
    dw = (float) (*(const gl_f16*) (sub + sc_off));
    x0 = *(const uint4*) (aq + slot * 16u);
    x1 = *(const uint4*) (aq1 + slot * 16u);
    s0 = asx[slot];
    s1 = sx1p[slot];
  }
  int buf = 0;
  for (uint32_t g0 = 0u; g0 < ng; g0 += 16u) {
    const uint32_t g = g0 + slot, gn = g + 16u;
    uint4 nww = make_uint4(0u, 0u, 0u, 0u), nx0 = make_uint4(0u, 0u, 0u, 0u), nx1 = make_uint4(0u, 0u, 0u, 0u);
    float ndw = 0.0f, ns0 = 0.0f, ns1 = 0.0f;
    if (gn < ng) {
      const uint8_t* sub = w + (uint64_t) gn * kSubTileBytes;
      nww = *(const uint4*) (sub + r * 16u);
      ndw = (float) (*(const gl_f16*) (sub + sc_off));
      nx0 = *(const uint4*) (aq + gn * 16u);
      nx1 = *(const uint4*) (aq1 + gn * 16u);
      ns0 = asx[gn];
      ns1 = sx1p[gn];
    }
    if (g < ng) {
      const int32_t t0 = dot16_i4(make_uint2(ww.x, ww.y), make_uint2(x0.x, x0.y)) +
                         dot16_i4(make_uint2(ww.z, ww.w), make_uint2(x0.z, x0.w));
      const int32_t t1 = dot16_i4(make_uint2(ww.x, ww.y), make_uint2(x1.x, x1.y)) +
                         dot16_i4(make_uint2(ww.z, ww.w), make_uint2(x1.z, x1.w));
      s_dw[buf][slot][r] = dw;
      s_p[buf][slot][0][r] = __fmul_rn((float) t0, s0);
      s_p[buf][slot][1][r] = __fmul_rn((float) t1, s1);
    }
    __syncthreads();
    if (slot == 0u) {
      const uint32_t lim = (ng - g0 < 16u) ? (ng - g0) : 16u;
      if (lim == 16u) {
#pragma unroll
        for (uint32_t s = 0u; s < 16u; s++) {
          const float dv = s_dw[buf][s][r];
          acc0 = fmaf(dv, s_p[buf][s][0][r], acc0);
          acc1 = fmaf(dv, s_p[buf][s][1][r], acc1);
        }
      } else {
        for (uint32_t s = 0u; s < lim; s++) {
          const float dv = s_dw[buf][s][r];
          acc0 = fmaf(dv, s_p[buf][s][0][r], acc0);
          acc1 = fmaf(dv, s_p[buf][s][1][r], acc1);
        }
      }
    }
    ww = nww;
    x0 = nx0;
    x1 = nx1;
    dw = ndw;
    s0 = ns0;
    s1 = ns1;
    buf ^= 1;
  }
  if (slot == 0u) {
    float* y = ms.y[si];
    const uint32_t ys = ms.ys[si], r0 = ltile * kTile + r;
    y[r0] = acc0;
    y[(uint64_t) ys + r0] = acc1;
  }
}

// 1 CTA = 32 output rows (1 output group, 4x more CTAs to saturate 170 SMs; 1-barrier ping-pong + prefetch, 0-ULP).
__global__ __launch_bounds__(256) void w4a4_gate_up_swiglu_decode1_cuda(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, uint32_t in_ng, const uint8_t* __restrict__ iaq,
    const float* __restrict__ iasx, uint8_t* __restrict__ oaq, float* __restrict__ oasx) {
  __shared__ float s_dg[2][2][8][16], s_pg[2][2][8][16], s_du[2][2][8][16], s_pu[2][2][8][16];
  __shared__ float sw_lds[32];
  const uint32_t og = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t t_i = wave >> 2, kw = wave & 3u;
  const uint32_t r = lane & 15u, hf = lane >> 4;
  const uint32_t slot = kw * 2u + hf;
  const uint32_t gtile = og * 2u + t_i;
  const uint8_t* wgp = wg + (uint64_t) gtile * in_ng * kSubTileBytes;
  const uint8_t* wup = wu + (uint64_t) gtile * in_ng * kSubTileBytes;
  const uint32_t sc_off = 256u + ((r & 1u) * 8u + (r >> 1)) * 2u;
  float ag = 0.0f, au = 0.0f;

  uint4 wgv = make_uint4(0u, 0u, 0u, 0u), wuv = make_uint4(0u, 0u, 0u, 0u), xx = make_uint4(0u, 0u, 0u, 0u);
  float dg = 0.0f, du = 0.0f, sx = 0.0f;
  if (slot < in_ng) {
    const uint8_t* sg = wgp + (uint64_t) slot * kSubTileBytes;
    const uint8_t* su = wup + (uint64_t) slot * kSubTileBytes;
    wgv = *(const uint4*) (sg + r * 16u);
    wuv = *(const uint4*) (su + r * 16u);
    dg = (float) (*(const gl_f16*) (sg + sc_off));
    du = (float) (*(const gl_f16*) (su + sc_off));
    xx = *(const uint4*) (iaq + slot * 16u);
    sx = iasx[slot];
  }
  int buf = 0;
  for (uint32_t g0 = 0u; g0 < in_ng; g0 += 8u) {
    const uint32_t g = g0 + slot, gn = g + 8u;
    uint4 nwg = make_uint4(0u, 0u, 0u, 0u), nwu = make_uint4(0u, 0u, 0u, 0u), nxx = make_uint4(0u, 0u, 0u, 0u);
    float ndg = 0.0f, ndu = 0.0f, nsx = 0.0f;
    if (gn < in_ng) {
      const uint8_t* sg = wgp + (uint64_t) gn * kSubTileBytes;
      const uint8_t* su = wup + (uint64_t) gn * kSubTileBytes;
      nwg = *(const uint4*) (sg + r * 16u);
      nwu = *(const uint4*) (su + r * 16u);
      ndg = (float) (*(const gl_f16*) (sg + sc_off));
      ndu = (float) (*(const gl_f16*) (su + sc_off));
      nxx = *(const uint4*) (iaq + gn * 16u);
      nsx = iasx[gn];
    }
    if (g < in_ng) {
      const int32_t tg = dot16_i4(make_uint2(wgv.x, wgv.y), make_uint2(xx.x, xx.y)) +
                         dot16_i4(make_uint2(wgv.z, wgv.w), make_uint2(xx.z, xx.w));
      const int32_t tu = dot16_i4(make_uint2(wuv.x, wuv.y), make_uint2(xx.x, xx.y)) +
                         dot16_i4(make_uint2(wuv.z, wuv.w), make_uint2(xx.z, xx.w));
      s_dg[buf][t_i][slot][r] = dg;
      s_du[buf][t_i][slot][r] = du;
      s_pg[buf][t_i][slot][r] = __fmul_rn((float) tg, sx);
      s_pu[buf][t_i][slot][r] = __fmul_rn((float) tu, sx);
    }
    __syncthreads();
    if (slot == 0u) {
      const uint32_t lim = (in_ng - g0 < 8u) ? (in_ng - g0) : 8u;
      if (lim == 8u) {
#pragma unroll
        for (uint32_t s = 0u; s < 8u; s++) {
          ag = fmaf(s_dg[buf][t_i][s][r], s_pg[buf][t_i][s][r], ag);
          au = fmaf(s_du[buf][t_i][s][r], s_pu[buf][t_i][s][r], au);
        }
      } else {
        for (uint32_t s = 0u; s < lim; s++) {
          ag = fmaf(s_dg[buf][t_i][s][r], s_pg[buf][t_i][s][r], ag);
          au = fmaf(s_du[buf][t_i][s][r], s_pu[buf][t_i][s][r], au);
        }
      }
    }
    wgv = nwg;
    wuv = nwu;
    xx = nxx;
    dg = ndg;
    du = ndu;
    sx = nsx;
    buf ^= 1;
  }
  if (slot == 0u) sw_lds[t_i * 16u + r] = silu_f(ag) * au;
  __syncthreads();
  if (wave == 0u) {
    const float v = rht32(sw_lds[lane], lane, og * kGroup);
    float sx_o = 0.0f;
    quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + og * 16u), sx_o);
    if (lane == 0u) oasx[og] = sx_o;
  }
}

// K-split M = 2..16 native IMMA.16832.S8.S8 verify kernel (1 tile/CTA, KS warps, 1-barrier ping-pong + prefetch, 0-ULP).
template <int KS, bool N8>
__global__ __launch_bounds__(KS * 32) void w4a4_wmma_cuda_m16_ks(MultiSpec ms, uint32_t ng, uint32_t n_tok,
                                                                 const uint8_t* __restrict__ aq,
                                                                 const float* __restrict__ asx) {
  static_assert(KS == 4 || KS == 8, "KS must be 4 or 8");
  constexpr int kE = N8 ? 4 : 8;
  __shared__ float sh_p[2][KS][kE][32];
  __shared__ float sh_d[2][KS][16];
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t g_row = lane >> 2, q_col = lane & 3u;
  const uint32_t gtile = blockIdx.x;
  uint32_t ltile = 0u;
  const int si = find_slice(ms, gtile, ltile);
  if (si < 0) return;

  const uint32_t cols_b = ng * 16u;
  const uint8_t* wp = ms.w[si] + (uint64_t) ltile * ng * kSubTileBytes;
  const uint32_t sc_off0 = ((g_row & 1u) * 8u + (g_row >> 1)) * 2u;
  const uint32_t t_lo = g_row, t_hi = 8u + g_row;
  const bool ok_lo = t_lo < n_tok, ok_hi = !N8 && (t_hi < n_tok);
  const uint32_t dt0 = 2u * q_col, dt1 = dt0 + 1u, dt2 = 8u + dt0, dt3 = dt2 + 1u;
  const bool ok0 = dt0 < n_tok, ok1 = dt1 < n_tok, ok2 = !N8 && (dt2 < n_tok), ok3 = !N8 && (dt3 < n_tok);

  auto load_raw = [&](uint32_t g, uint32_t& w_lo, uint32_t& w_hi, uint32_t& x_lo, uint32_t& x_hi, float& sx0,
                      float& sx1, float& sx2, float& sx3, float& d0, float& d1) __attribute__((always_inline)) {
    const uint8_t* sub = wp + (uint64_t) g * kSubTileBytes;
    w_lo = *(const uint32_t*) (sub + g_row * 16u + q_col * 4u);
    w_hi = *(const uint32_t*) (sub + (g_row + 8u) * 16u + q_col * 4u);
    x_lo = ok_lo ? *(const uint32_t*) (aq + (uint64_t) t_lo * cols_b + g * 16u + q_col * 4u) : 0u;
    sx0 = ok0 ? asx[(uint64_t) dt0 * ng + g] : 0.0f;
    sx1 = ok1 ? asx[(uint64_t) dt1 * ng + g] : 0.0f;
    if constexpr (!N8) {
      x_hi = ok_hi ? *(const uint32_t*) (aq + (uint64_t) t_hi * cols_b + g * 16u + q_col * 4u) : 0u;
      sx2 = ok2 ? asx[(uint64_t) dt2 * ng + g] : 0.0f;
      sx3 = ok3 ? asx[(uint64_t) dt3 * ng + g] : 0.0f;
    }
    if (q_col == 0u) {
      d0 = (float) (*(const gl_f16*) (sub + 256u + sc_off0));
      d1 = (float) (*(const gl_f16*) (sub + 256u + sc_off0 + 8u));
    }
  };

  float acc[kE] = {};
  uint32_t w_lo = 0u, w_hi = 0u, x_lo = 0u, x_hi = 0u;
  float sx0 = 0.0f, sx1 = 0.0f, sx2 = 0.0f, sx3 = 0.0f, d0 = 0.0f, d1 = 0.0f;
  if (wave < ng) load_raw(wave, w_lo, w_hi, x_lo, x_hi, sx0, sx1, sx2, sx3, d0, d1);

  int buf = 0;
  for (uint32_t g0 = 0u; g0 < ng; g0 += (uint32_t) KS) {
    const uint32_t g = g0 + wave, gn = g + (uint32_t) KS;
    uint32_t nw_lo = 0u, nw_hi = 0u, nx_lo = 0u, nx_hi = 0u;
    float nsx0 = 0.0f, nsx1 = 0.0f, nsx2 = 0.0f, nsx3 = 0.0f, nd0 = 0.0f, nd1 = 0.0f;
    if (gn < ng) load_raw(gn, nw_lo, nw_hi, nx_lo, nx_hi, nsx0, nsx1, nsx2, nsx3, nd0, nd1);

    if (g < ng) {
      const W4A32 af = {{i4_sext4(w_lo & 0x0F0F0F0Fu), i4_sext4(w_hi & 0x0F0F0F0Fu),
                         i4_sext4((w_lo >> 4) & 0x0F0F0F0Fu), i4_sext4((w_hi >> 4) & 0x0F0F0F0Fu)}};
      if constexpr (N8) {
        const gl_i4 id = w4a4_mma_s8_k32_n8(af, w4a4_unpack_b32_n8(x_lo));
        sh_p[buf][wave][0][lane] = __fmul_rn((float) id[0], sx0);
        sh_p[buf][wave][1][lane] = __fmul_rn((float) id[1], sx1);
        sh_p[buf][wave][2][lane] = __fmul_rn((float) id[2], sx0);
        sh_p[buf][wave][3][lane] = __fmul_rn((float) id[3], sx1);
      } else {
        const gl_i8 id = w4a4_mma_s8_k32(af, w4a4_unpack_b32(x_lo, x_hi));
        sh_p[buf][wave][0][lane] = __fmul_rn((float) id[0], sx0);
        sh_p[buf][wave][1][lane] = __fmul_rn((float) id[1], sx1);
        sh_p[buf][wave][2][lane] = __fmul_rn((float) id[2], sx0);
        sh_p[buf][wave][3][lane] = __fmul_rn((float) id[3], sx1);
        sh_p[buf][wave][4][lane] = __fmul_rn((float) id[4], sx2);
        sh_p[buf][wave][5][lane] = __fmul_rn((float) id[5], sx3);
        sh_p[buf][wave][6][lane] = __fmul_rn((float) id[6], sx2);
        sh_p[buf][wave][7][lane] = __fmul_rn((float) id[7], sx3);
      }
      if (q_col == 0u) {
        sh_d[buf][wave][g_row] = d0;
        sh_d[buf][wave][g_row + 8u] = d1;
      }
    }
    __syncthreads();
    if (wave == 0u) {
      const uint32_t lim = (ng - g0 < (uint32_t) KS) ? (ng - g0) : (uint32_t) KS;
      auto fold_one = [&](uint32_t w_i) __attribute__((always_inline)) {
        const float dd0 = sh_d[buf][w_i][g_row], dd1 = sh_d[buf][w_i][g_row + 8u];
        acc[0] = fmaf(dd0, sh_p[buf][w_i][0][lane], acc[0]);
        acc[1] = fmaf(dd0, sh_p[buf][w_i][1][lane], acc[1]);
        acc[2] = fmaf(dd1, sh_p[buf][w_i][2][lane], acc[2]);
        acc[3] = fmaf(dd1, sh_p[buf][w_i][3][lane], acc[3]);
        if constexpr (!N8) {
          acc[4] = fmaf(dd0, sh_p[buf][w_i][4][lane], acc[4]);
          acc[5] = fmaf(dd0, sh_p[buf][w_i][5][lane], acc[5]);
          acc[6] = fmaf(dd1, sh_p[buf][w_i][6][lane], acc[6]);
          acc[7] = fmaf(dd1, sh_p[buf][w_i][7][lane], acc[7]);
        }
      };
      if (lim == (uint32_t) KS) {
#pragma unroll
        for (uint32_t w_i = 0u; w_i < (uint32_t) KS; w_i++) fold_one(w_i);
      } else {
        for (uint32_t w_i = 0u; w_i < lim; w_i++) fold_one(w_i);
      }
    }
    w_lo = nw_lo;
    w_hi = nw_hi;
    x_lo = nx_lo;
    x_hi = nx_hi;
    sx0 = nsx0;
    sx1 = nsx1;
    sx2 = nsx2;
    sx3 = nsx3;
    d0 = nd0;
    d1 = nd1;
    buf ^= 1;
  }
  if (wave == 0u) {
    float* y = ms.y[si];
    const uint32_t ys = ms.ys[si], r0 = ltile * kTile;
    if (ok0) y[(uint64_t) dt0 * ys + r0 + g_row] = acc[0], y[(uint64_t) dt0 * ys + r0 + g_row + 8u] = acc[2];
    if (ok1) y[(uint64_t) dt1 * ys + r0 + g_row] = acc[1], y[(uint64_t) dt1 * ys + r0 + g_row + 8u] = acc[3];
    if constexpr (!N8) {
      if (ok2) y[(uint64_t) dt2 * ys + r0 + g_row] = acc[4], y[(uint64_t) dt2 * ys + r0 + g_row + 8u] = acc[6];
      if (ok3) y[(uint64_t) dt3 * ys + r0 + g_row] = acc[5], y[(uint64_t) dt3 * ys + r0 + g_row + 8u] = acc[7];
    }
  }
}

// Large-grid M = 2..16 native IMMA.16832.S8.S8 kernel (2 warps/CTA, zero LDS, zero barriers, for lm_head).
template <bool N8>
__global__ __launch_bounds__(64) void w4a4_wmma_cuda_m16(MultiSpec ms, uint32_t ng, uint32_t n_tok,
                                                         const uint8_t* __restrict__ aq,
                                                         const float* __restrict__ asx) {
  constexpr int kE = N8 ? 4 : 8;
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t g_row = lane >> 2, q_col = lane & 3u;
  const uint32_t gtile = blockIdx.x * 2u + wave;
  uint32_t ltile = 0u;
  const int si = find_slice(ms, gtile, ltile);
  if (si < 0) return;

  const uint32_t cols_b = ng * 16u;
  const uint8_t* wp = ms.w[si] + (uint64_t) ltile * ng * kSubTileBytes;
  const uint32_t sc_off0 = ((g_row & 1u) * 8u + (g_row >> 1)) * 2u;
  const uint32_t t_lo = g_row, t_hi = 8u + g_row;
  const bool ok_lo = t_lo < n_tok, ok_hi = !N8 && (t_hi < n_tok);
  const uint32_t dt0 = 2u * q_col, dt1 = dt0 + 1u, dt2 = 8u + dt0, dt3 = dt2 + 1u;
  const bool ok0 = dt0 < n_tok, ok1 = dt1 < n_tok, ok2 = !N8 && (dt2 < n_tok), ok3 = !N8 && (dt3 < n_tok);

  float acc[kE] = {};
  auto step_g = [&](const uint8_t* sub, uint32_t g) __attribute__((always_inline)) {
    const W4A32 af = w4a4_load_a32(sub, g_row, q_col);
    const float d0 = (float) (*(const gl_f16*) (sub + 256u + sc_off0));
    const float d1 = (float) (*(const gl_f16*) (sub + 256u + sc_off0 + 8u));
    const uint32_t x_lo = ok_lo ? *(const uint32_t*) (aq + (uint64_t) t_lo * cols_b + g * 16u + q_col * 4u) : 0u;
    const float sx0 = ok0 ? asx[(uint64_t) dt0 * ng + g] : 0.0f;
    const float sx1 = ok1 ? asx[(uint64_t) dt1 * ng + g] : 0.0f;
    if constexpr (N8) {
      const gl_i4 id = w4a4_mma_s8_k32_n8(af, w4a4_unpack_b32_n8(x_lo));
      acc[0] = sub_accum(acc[0], d0, sx0, id[0]);
      acc[1] = sub_accum(acc[1], d0, sx1, id[1]);
      acc[2] = sub_accum(acc[2], d1, sx0, id[2]);
      acc[3] = sub_accum(acc[3], d1, sx1, id[3]);
    } else {
      const uint32_t x_hi = ok_hi ? *(const uint32_t*) (aq + (uint64_t) t_hi * cols_b + g * 16u + q_col * 4u) : 0u;
      const gl_i8 id = w4a4_mma_s8_k32(af, w4a4_unpack_b32(x_lo, x_hi));
      const float sx2 = ok2 ? asx[(uint64_t) dt2 * ng + g] : 0.0f;
      const float sx3 = ok3 ? asx[(uint64_t) dt3 * ng + g] : 0.0f;
      acc[0] = sub_accum(acc[0], d0, sx0, id[0]);
      acc[1] = sub_accum(acc[1], d0, sx1, id[1]);
      acc[2] = sub_accum(acc[2], d1, sx0, id[2]);
      acc[3] = sub_accum(acc[3], d1, sx1, id[3]);
      acc[4] = sub_accum(acc[4], d0, sx2, id[4]);
      acc[5] = sub_accum(acc[5], d0, sx3, id[5]);
      acc[6] = sub_accum(acc[6], d1, sx2, id[6]);
      acc[7] = sub_accum(acc[7], d1, sx3, id[7]);
    }
  };
  uint32_t g = 0u;
  for (; g + 2u <= ng; g += 2u) {
    const uint8_t* sub0 = wp + (uint64_t) g * kSubTileBytes;
    step_g(sub0, g);
    step_g(sub0 + kSubTileBytes, g + 1u);
  }
  if (g < ng) step_g(wp + (uint64_t) g * kSubTileBytes, g);

  float* y = ms.y[si];
  const uint32_t ys = ms.ys[si], r0 = ltile * kTile;
  if (ok0) y[(uint64_t) dt0 * ys + r0 + g_row] = acc[0], y[(uint64_t) dt0 * ys + r0 + g_row + 8u] = acc[2];
  if (ok1) y[(uint64_t) dt1 * ys + r0 + g_row] = acc[1], y[(uint64_t) dt1 * ys + r0 + g_row + 8u] = acc[3];
  if constexpr (!N8) {
    if (ok2) y[(uint64_t) dt2 * ys + r0 + g_row] = acc[4], y[(uint64_t) dt2 * ys + r0 + g_row + 8u] = acc[6];
    if (ok3) y[(uint64_t) dt3 * ys + r0 + g_row] = acc[5], y[(uint64_t) dt3 * ys + r0 + g_row + 8u] = acc[7];
  }
}

// Small-grid M = 2..16 fused gate+up+SwiGLU (e.g., shared expert ff=512 -> out_ng=16):
// 1 CTA = 32 output rows, 512 threads = 2 tiles x 8 K-split warps sharing x/asx across gate+up, exact ascending g fold.
template <bool N8>
__global__ __launch_bounds__(512) void w4a4_gate_up_swiglu_small_cuda_ks8(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, uint32_t in_ng, uint32_t out_ng, uint32_t n_tok,
    const uint8_t* __restrict__ iaq, const float* __restrict__ iasx, uint8_t* __restrict__ oaq,
    float* __restrict__ oasx) {
  constexpr int kE = N8 ? 4 : 8;
  __shared__ union {
    struct {
      float pg[2][8][kE][32];
      float pu[2][8][kE][32];
      float dg[2][8][16];
      float du[2][8][16];
    } k;
    float sw[N8 ? 8 : 16][32];
  } sh;

  const uint32_t og = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t sub_t = wave >> 3, kw = wave & 7u;
  const uint32_t g_row = lane >> 2, q_col = lane & 3u;
  const uint32_t gtile = og * 2u + sub_t;
  const uint32_t in_cols_b = in_ng * 16u, out_cols_b = out_ng * 16u;
  const uint8_t* wgp = wg + (uint64_t) gtile * in_ng * kSubTileBytes;
  const uint8_t* wup = wu + (uint64_t) gtile * in_ng * kSubTileBytes;
  const uint32_t sc_off0 = ((g_row & 1u) * 8u + (g_row >> 1)) * 2u;
  const uint32_t t_lo = g_row, t_hi = 8u + g_row;
  const bool ok_lo = t_lo < n_tok, ok_hi = !N8 && (t_hi < n_tok);
  const uint32_t dt0 = 2u * q_col, dt1 = dt0 + 1u, dt2 = 8u + dt0, dt3 = dt2 + 1u;
  const bool ok0 = dt0 < n_tok, ok1 = dt1 < n_tok, ok2 = !N8 && (dt2 < n_tok), ok3 = !N8 && (dt3 < n_tok);

  float ag[kE] = {}, au[kE] = {};
  for (uint32_t g0 = 0u; g0 < in_ng; g0 += 8u) {
    const uint32_t g = g0 + kw;
    if (g < in_ng) {
      const uint8_t* sg = wgp + (uint64_t) g * kSubTileBytes;
      const uint8_t* su = wup + (uint64_t) g * kSubTileBytes;
      const W4A32 afg = w4a4_load_a32(sg, g_row, q_col);
      const W4A32 afu = w4a4_load_a32(su, g_row, q_col);
      const uint32_t x_lo = ok_lo ? *(const uint32_t*) (iaq + (uint64_t) t_lo * in_cols_b + g * 16u + q_col * 4u) : 0u;
      const float sx0 = ok0 ? iasx[(uint64_t) dt0 * in_ng + g] : 0.0f;
      const float sx1 = ok1 ? iasx[(uint64_t) dt1 * in_ng + g] : 0.0f;
      if constexpr (N8) {
        const W4B32_N8 bf = w4a4_unpack_b32_n8(x_lo);
        const gl_i4 ig = w4a4_mma_s8_k32_n8(afg, bf);
        const gl_i4 iu = w4a4_mma_s8_k32_n8(afu, bf);
        sh.k.pg[sub_t][kw][0][lane] = __fmul_rn((float) ig[0], sx0);
        sh.k.pg[sub_t][kw][1][lane] = __fmul_rn((float) ig[1], sx1);
        sh.k.pg[sub_t][kw][2][lane] = __fmul_rn((float) ig[2], sx0);
        sh.k.pg[sub_t][kw][3][lane] = __fmul_rn((float) ig[3], sx1);
        sh.k.pu[sub_t][kw][0][lane] = __fmul_rn((float) iu[0], sx0);
        sh.k.pu[sub_t][kw][1][lane] = __fmul_rn((float) iu[1], sx1);
        sh.k.pu[sub_t][kw][2][lane] = __fmul_rn((float) iu[2], sx0);
        sh.k.pu[sub_t][kw][3][lane] = __fmul_rn((float) iu[3], sx1);
      } else {
        const uint32_t x_hi = ok_hi ? *(const uint32_t*) (iaq + (uint64_t) t_hi * in_cols_b + g * 16u + q_col * 4u) : 0u;
        const W4B32 bf = w4a4_unpack_b32(x_lo, x_hi);
        const gl_i8 ig = w4a4_mma_s8_k32(afg, bf);
        const gl_i8 iu = w4a4_mma_s8_k32(afu, bf);
        const float sx2 = ok2 ? iasx[(uint64_t) dt2 * in_ng + g] : 0.0f;
        const float sx3 = ok3 ? iasx[(uint64_t) dt3 * in_ng + g] : 0.0f;
        sh.k.pg[sub_t][kw][0][lane] = __fmul_rn((float) ig[0], sx0);
        sh.k.pg[sub_t][kw][1][lane] = __fmul_rn((float) ig[1], sx1);
        sh.k.pg[sub_t][kw][2][lane] = __fmul_rn((float) ig[2], sx0);
        sh.k.pg[sub_t][kw][3][lane] = __fmul_rn((float) ig[3], sx1);
        sh.k.pg[sub_t][kw][4][lane] = __fmul_rn((float) ig[4], sx2);
        sh.k.pg[sub_t][kw][5][lane] = __fmul_rn((float) ig[5], sx3);
        sh.k.pg[sub_t][kw][6][lane] = __fmul_rn((float) ig[6], sx2);
        sh.k.pg[sub_t][kw][7][lane] = __fmul_rn((float) ig[7], sx3);
        sh.k.pu[sub_t][kw][0][lane] = __fmul_rn((float) iu[0], sx0);
        sh.k.pu[sub_t][kw][1][lane] = __fmul_rn((float) iu[1], sx1);
        sh.k.pu[sub_t][kw][2][lane] = __fmul_rn((float) iu[2], sx0);
        sh.k.pu[sub_t][kw][3][lane] = __fmul_rn((float) iu[3], sx1);
        sh.k.pu[sub_t][kw][4][lane] = __fmul_rn((float) iu[4], sx2);
        sh.k.pu[sub_t][kw][5][lane] = __fmul_rn((float) iu[5], sx3);
        sh.k.pu[sub_t][kw][6][lane] = __fmul_rn((float) iu[6], sx2);
        sh.k.pu[sub_t][kw][7][lane] = __fmul_rn((float) iu[7], sx3);
      }
      if (q_col == 0u) {
        sh.k.dg[sub_t][kw][g_row] = (float) (*(const gl_f16*) (sg + 256u + sc_off0));
        sh.k.dg[sub_t][kw][g_row + 8u] = (float) (*(const gl_f16*) (sg + 256u + sc_off0 + 8u));
        sh.k.du[sub_t][kw][g_row] = (float) (*(const gl_f16*) (su + 256u + sc_off0));
        sh.k.du[sub_t][kw][g_row + 8u] = (float) (*(const gl_f16*) (su + 256u + sc_off0 + 8u));
      }
    }
    __syncthreads();
    if (kw == 0u) {
      const uint32_t lim = (in_ng - g0 < 8u) ? (in_ng - g0) : 8u;
      auto fold_one = [&](uint32_t s) __attribute__((always_inline)) {
        const float dg0 = sh.k.dg[sub_t][s][g_row], dg1 = sh.k.dg[sub_t][s][g_row + 8u];
        const float du0 = sh.k.du[sub_t][s][g_row], du1 = sh.k.du[sub_t][s][g_row + 8u];
        ag[0] = fmaf(dg0, sh.k.pg[sub_t][s][0][lane], ag[0]);
        ag[1] = fmaf(dg0, sh.k.pg[sub_t][s][1][lane], ag[1]);
        ag[2] = fmaf(dg1, sh.k.pg[sub_t][s][2][lane], ag[2]);
        ag[3] = fmaf(dg1, sh.k.pg[sub_t][s][3][lane], ag[3]);
        au[0] = fmaf(du0, sh.k.pu[sub_t][s][0][lane], au[0]);
        au[1] = fmaf(du0, sh.k.pu[sub_t][s][1][lane], au[1]);
        au[2] = fmaf(du1, sh.k.pu[sub_t][s][2][lane], au[2]);
        au[3] = fmaf(du1, sh.k.pu[sub_t][s][3][lane], au[3]);
        if constexpr (!N8) {
          ag[4] = fmaf(dg0, sh.k.pg[sub_t][s][4][lane], ag[4]);
          ag[5] = fmaf(dg0, sh.k.pg[sub_t][s][5][lane], ag[5]);
          ag[6] = fmaf(dg1, sh.k.pg[sub_t][s][6][lane], ag[6]);
          ag[7] = fmaf(dg1, sh.k.pg[sub_t][s][7][lane], ag[7]);
          au[4] = fmaf(du0, sh.k.pu[sub_t][s][4][lane], au[4]);
          au[5] = fmaf(du0, sh.k.pu[sub_t][s][5][lane], au[5]);
          au[6] = fmaf(du1, sh.k.pu[sub_t][s][6][lane], au[6]);
          au[7] = fmaf(du1, sh.k.pu[sub_t][s][7][lane], au[7]);
        }
      };
      if (lim == 8u) {
#pragma unroll
        for (uint32_t s = 0u; s < 8u; s++) fold_one(s);
      } else {
        for (uint32_t s = 0u; s < lim; s++) fold_one(s);
      }
    }
    __syncthreads();
  }
  if (kw == 0u) {
    const uint32_t r0 = sub_t * 16u + g_row;
    if (ok0) sh.sw[dt0][r0] = silu_f(ag[0]) * au[0], sh.sw[dt0][r0 + 8u] = silu_f(ag[2]) * au[2];
    if (ok1) sh.sw[dt1][r0] = silu_f(ag[1]) * au[1], sh.sw[dt1][r0 + 8u] = silu_f(ag[3]) * au[3];
    if constexpr (!N8) {
      if (ok2) sh.sw[dt2][r0] = silu_f(ag[4]) * au[4], sh.sw[dt2][r0 + 8u] = silu_f(ag[6]) * au[6];
      if (ok3) sh.sw[dt3][r0] = silu_f(ag[5]) * au[5], sh.sw[dt3][r0 + 8u] = silu_f(ag[7]) * au[7];
    }
  }
  __syncthreads();
  if (wave < n_tok) {
    const float v = rht32(sh.sw[wave][lane], lane, og * kGroup);
    float sx = 0.0f;
    quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + (uint64_t) wave * out_cols_b + og * 16u), sx);
    if (lane == 0u) oasx[(uint64_t) wave * out_ng + og] = sx;
  }
}

// Large-grid M = 2..16 fused gate+up+SwiGLU: 1 CTA of 128 threads (4 warps: 2 gate + 2 up) per 32 output rows,
// zero K-loop barriers, 1-2 KB SMEM, native IMMA.16832.S8.S8.
template <bool N8>
__global__ __launch_bounds__(128) void w4a4_gate_up_swiglu_small_cuda(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, uint32_t in_ng, uint32_t out_ng, uint32_t n_tok,
    const uint8_t* __restrict__ iaq, const float* __restrict__ iasx, uint8_t* __restrict__ oaq,
    float* __restrict__ oasx) {
  constexpr int kE = N8 ? 4 : 8;
  __shared__ float sh_buf[N8 ? 8 : 16][32];
  const uint32_t og = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t g_row = lane >> 2, q_col = lane & 3u;
  const uint32_t is_up = wave >> 1, sub_t = wave & 1u;
  const uint32_t gtile = og * 2u + sub_t;
  const uint32_t in_cols_b = in_ng * 16u, out_cols_b = out_ng * 16u;
  const uint8_t* wp = (is_up ? wu : wg) + (uint64_t) gtile * in_ng * kSubTileBytes;
  const uint32_t sc_off0 = ((g_row & 1u) * 8u + (g_row >> 1)) * 2u;
  const uint32_t t_lo = g_row, t_hi = 8u + g_row;
  const bool ok_lo = t_lo < n_tok, ok_hi = !N8 && (t_hi < n_tok);
  const uint32_t dt0 = 2u * q_col, dt1 = dt0 + 1u, dt2 = 8u + dt0, dt3 = dt2 + 1u;
  const bool ok0 = dt0 < n_tok, ok1 = dt1 < n_tok, ok2 = !N8 && (dt2 < n_tok), ok3 = !N8 && (dt3 < n_tok);

  float acc[kE] = {};
  auto step_g = [&](const uint8_t* sub, uint32_t g) __attribute__((always_inline)) {
    const W4A32 af = w4a4_load_a32(sub, g_row, q_col);
    const float d0 = (float) (*(const gl_f16*) (sub + 256u + sc_off0));
    const float d1 = (float) (*(const gl_f16*) (sub + 256u + sc_off0 + 8u));
    const uint32_t x_lo = ok_lo ? *(const uint32_t*) (iaq + (uint64_t) t_lo * in_cols_b + g * 16u + q_col * 4u) : 0u;
    const float sx0 = ok0 ? iasx[(uint64_t) dt0 * in_ng + g] : 0.0f;
    const float sx1 = ok1 ? iasx[(uint64_t) dt1 * in_ng + g] : 0.0f;
    if constexpr (N8) {
      const gl_i4 id = w4a4_mma_s8_k32_n8(af, w4a4_unpack_b32_n8(x_lo));
      acc[0] = sub_accum(acc[0], d0, sx0, id[0]);
      acc[1] = sub_accum(acc[1], d0, sx1, id[1]);
      acc[2] = sub_accum(acc[2], d1, sx0, id[2]);
      acc[3] = sub_accum(acc[3], d1, sx1, id[3]);
    } else {
      const uint32_t x_hi = ok_hi ? *(const uint32_t*) (iaq + (uint64_t) t_hi * in_cols_b + g * 16u + q_col * 4u) : 0u;
      const gl_i8 id = w4a4_mma_s8_k32(af, w4a4_unpack_b32(x_lo, x_hi));
      const float sx2 = ok2 ? iasx[(uint64_t) dt2 * in_ng + g] : 0.0f;
      const float sx3 = ok3 ? iasx[(uint64_t) dt3 * in_ng + g] : 0.0f;
      acc[0] = sub_accum(acc[0], d0, sx0, id[0]);
      acc[1] = sub_accum(acc[1], d0, sx1, id[1]);
      acc[2] = sub_accum(acc[2], d1, sx0, id[2]);
      acc[3] = sub_accum(acc[3], d1, sx1, id[3]);
      acc[4] = sub_accum(acc[4], d0, sx2, id[4]);
      acc[5] = sub_accum(acc[5], d0, sx3, id[5]);
      acc[6] = sub_accum(acc[6], d1, sx2, id[6]);
      acc[7] = sub_accum(acc[7], d1, sx3, id[7]);
    }
  };
  uint32_t g = 0u;
  for (; g + 2u <= in_ng; g += 2u) {
    const uint8_t* sub0 = wp + (uint64_t) g * kSubTileBytes;
    step_g(sub0, g);
    step_g(sub0 + kSubTileBytes, g + 1u);
  }
  if (g < in_ng) step_g(wp + (uint64_t) g * kSubTileBytes, g);

  const uint32_t r0 = sub_t * 16u + g_row;
  if (is_up) {
    if (ok0) sh_buf[dt0][r0] = acc[0], sh_buf[dt0][r0 + 8u] = acc[2];
    if (ok1) sh_buf[dt1][r0] = acc[1], sh_buf[dt1][r0 + 8u] = acc[3];
    if constexpr (!N8) {
      if (ok2) sh_buf[dt2][r0] = acc[4], sh_buf[dt2][r0 + 8u] = acc[6];
      if (ok3) sh_buf[dt3][r0] = acc[5], sh_buf[dt3][r0 + 8u] = acc[7];
    }
  }
  __syncthreads();
  if (!is_up) {
    if (ok0) sh_buf[dt0][r0] = silu_f(acc[0]) * sh_buf[dt0][r0], sh_buf[dt0][r0 + 8u] = silu_f(acc[2]) * sh_buf[dt0][r0 + 8u];
    if (ok1) sh_buf[dt1][r0] = silu_f(acc[1]) * sh_buf[dt1][r0], sh_buf[dt1][r0 + 8u] = silu_f(acc[3]) * sh_buf[dt1][r0 + 8u];
    if constexpr (!N8) {
      if (ok2) sh_buf[dt2][r0] = silu_f(acc[4]) * sh_buf[dt2][r0], sh_buf[dt2][r0 + 8u] = silu_f(acc[6]) * sh_buf[dt2][r0 + 8u];
      if (ok3) sh_buf[dt3][r0] = silu_f(acc[5]) * sh_buf[dt3][r0], sh_buf[dt3][r0 + 8u] = silu_f(acc[7]) * sh_buf[dt3][r0 + 8u];
    }
  }
  __syncthreads();
  const uint32_t col_base = og * kGroup;
  for (uint32_t lt = wave; lt < n_tok; lt += 4u) {
    const float v = rht32(sh_buf[lt][lane], lane, col_base);
    float sx = 0.0f;
    quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + (uint64_t) lt * out_cols_b + og * 16u), sx);
    if (lane == 0u) oasx[(uint64_t) lt * out_ng + og] = sx;
  }
}

// Double-buffered B-in-LDS native IMMA.16832.S8.S8 prefill kernel (0-ULP bit-exact, STACK:0).
template <int RN, int CH, int SWIZ>
__global__ __launch_bounds__(256) void w4a4_wmma_blds_cuda(MultiSpec ms, uint32_t ng, uint32_t n_tok,
                                                           const uint8_t* __restrict__ aq,
                                                           const float* __restrict__ asx) {
  constexpr int BN = RN * 16;
  constexpr uint32_t kNVec = (uint32_t) (BN * CH + 255u) / 256u;
  constexpr uint32_t kNSx = (uint32_t) (BN * CH + 255u) / 256u;

  __shared__ union {
    struct {
      uint4 sB[2][CH][BN + 1];
      float sSx[2][CH][BN + 2];
    } k;
    float out[16][128];
  } sh;

  uint32_t bx = blockIdx.x, by = blockIdx.y;
  swizzle_cta<SWIZ>(bx, by);

  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t g_row = lane >> 2, q_col = lane & 3u;
  const uint32_t gtile = bx * 8u + wave;
  const uint32_t tok_cta = by * (uint32_t) BN;
  const uint32_t cols_b = ng * 16u;
  const bool full_n = tok_cta + (uint32_t) BN <= n_tok;

  uint32_t ltile = 0u;
  const int si = find_slice(ms, gtile, ltile);
  const uint8_t* wp = si >= 0 ? ms.w[si] + (uint64_t) ltile * ng * kSubTileBytes : nullptr;
  const uint32_t sc_off0 = ((g_row & 1u) * 8u + (g_row >> 1)) * 2u;

  gl_f8 acc[RN] = {};
  const uint32_t n_stages = ng / (uint32_t) CH;

  if (n_stages > 0u) {
#pragma unroll
    for (uint32_t k = 0u; k < kNVec; k++) {
      const uint32_t idx = tid + k * 256u;
      if (idx < (uint32_t) (BN * CH)) {
        const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH, gt = tok_cta + t_cta;
        sh.k.sB[0][ch][t_cta] =
            (full_n || gt < n_tok) ? *(const uint4*) (aq + (uint64_t) gt * cols_b + ch * 16u) : make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (uint32_t k = 0u; k < kNSx; k++) {
      const uint32_t idx = tid + k * 256u;
      if (idx < (uint32_t) (BN * CH)) {
        const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH, gt = tok_cta + t_cta;
        sh.k.sSx[0][ch][t_cta] = (full_n || gt < n_tok) ? asx[(uint64_t) gt * ng + ch] : 0.0f;
      }
    }
    __syncthreads();

    for (uint32_t st_i = 0u; st_i < n_stages; st_i++) {
      const int cur = (int) (st_i & 1u);
      const uint32_t g0 = st_i * (uint32_t) CH;

      W4A32 af_all[CH];
      float d0_all[CH], d1_all[CH];
      if (wp) {
        const uint8_t* sub0 = wp + (uint64_t) g0 * kSubTileBytes;
#pragma unroll
        for (uint32_t ch = 0u; ch < (uint32_t) CH; ch++) {
          const uint8_t* sub = sub0 + ch * kSubTileBytes;
          af_all[ch] = w4a4_load_a32(sub, g_row, q_col);
          d0_all[ch] = (float) (*(const gl_f16*) (sub + 256u + sc_off0));
          d1_all[ch] = (float) (*(const gl_f16*) (sub + 256u + sc_off0 + 8u));
        }
      }

      uint4 p_xv[kNVec];
      float p_sx[kNSx];
      if (st_i + 1u < n_stages) {
        const uint32_t ng0 = (st_i + 1u) * (uint32_t) CH;
#pragma unroll
        for (uint32_t k = 0u; k < kNVec; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) {
            const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH, gt = tok_cta + t_cta;
            p_xv[k] = (full_n || gt < n_tok) ? *(const uint4*) (aq + (uint64_t) gt * cols_b + (ng0 + ch) * 16u)
                                             : make_uint4(0u, 0u, 0u, 0u);
          }
        }
#pragma unroll
        for (uint32_t k = 0u; k < kNSx; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) {
            const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH, gt = tok_cta + t_cta;
            p_sx[k] = (full_n || gt < n_tok) ? asx[(uint64_t) gt * ng + ng0 + ch] : 0.0f;
          }
        }
      }

      if (wp) {
#pragma unroll
        for (uint32_t ch = 0u; ch < (uint32_t) CH; ch++) {
          const W4A32 af = af_all[ch];
          const float d0 = d0_all[ch], d1 = d1_all[ch];
#pragma unroll
          for (int rn = 0; rn < RN; rn++) {
            const uint32_t tb0 = (uint32_t) rn * kTile;
            const uint32_t x_lo = ((const uint32_t*) &sh.k.sB[cur][ch][tb0 + g_row])[q_col];
            const uint32_t x_hi = ((const uint32_t*) &sh.k.sB[cur][ch][tb0 + 8u + g_row])[q_col];
            const gl_i8 id = w4a4_mma_s8_k32(af, w4a4_unpack_b32(x_lo, x_hi));
            const float2 sx01 = *(const float2*) &sh.k.sSx[cur][ch][tb0 + 2u * q_col];
            const float2 sx23 = *(const float2*) &sh.k.sSx[cur][ch][tb0 + 8u + 2u * q_col];
            acc[rn][0] = sub_accum(acc[rn][0], d0, sx01.x, id[0]);
            acc[rn][1] = sub_accum(acc[rn][1], d0, sx01.y, id[1]);
            acc[rn][2] = sub_accum(acc[rn][2], d1, sx01.x, id[2]);
            acc[rn][3] = sub_accum(acc[rn][3], d1, sx01.y, id[3]);
            acc[rn][4] = sub_accum(acc[rn][4], d0, sx23.x, id[4]);
            acc[rn][5] = sub_accum(acc[rn][5], d0, sx23.y, id[5]);
            acc[rn][6] = sub_accum(acc[rn][6], d1, sx23.x, id[6]);
            acc[rn][7] = sub_accum(acc[rn][7], d1, sx23.y, id[7]);
          }
        }
      }

      if (st_i + 1u < n_stages) {
        const int nxt = cur ^ 1;
#pragma unroll
        for (uint32_t k = 0u; k < kNVec; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) sh.k.sB[nxt][idx % (uint32_t) CH][idx / (uint32_t) CH] = p_xv[k];
        }
#pragma unroll
        for (uint32_t k = 0u; k < kNSx; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) sh.k.sSx[nxt][idx % (uint32_t) CH][idx / (uint32_t) CH] = p_sx[k];
        }
        __syncthreads();
      }
    }
  }

  // Exact tail for non-(CH*32)-aligned cols (0-ULP identical to w4a4_decode1_kernel!)
  if (wp) {
    for (uint32_t g = n_stages * (uint32_t) CH; g < ng; g++) {
      const uint8_t* sub = wp + (uint64_t) g * kSubTileBytes;
      const W4A32 af = w4a4_load_a32(sub, g_row, q_col);
      const float d0 = (float) (*(const gl_f16*) (sub + 256u + sc_off0));
      const float d1 = (float) (*(const gl_f16*) (sub + 256u + sc_off0 + 8u));
#pragma unroll
      for (int rn = 0; rn < RN; rn++) {
        const uint32_t tb0 = tok_cta + (uint32_t) rn * kTile;
        const uint32_t t_lo = tb0 + g_row, t_hi = tb0 + 8u + g_row;
        const uint32_t x_lo =
            (full_n || t_lo < n_tok) ? *(const uint32_t*) (aq + (uint64_t) t_lo * cols_b + g * 16u + q_col * 4u) : 0u;
        const uint32_t x_hi =
            (full_n || t_hi < n_tok) ? *(const uint32_t*) (aq + (uint64_t) t_hi * cols_b + g * 16u + q_col * 4u) : 0u;
        const gl_i8 id = w4a4_mma_s8_k32(af, w4a4_unpack_b32(x_lo, x_hi));
        const uint32_t dt0 = tb0 + 2u * q_col, dt1 = dt0 + 1u, dt2 = tb0 + 8u + 2u * q_col, dt3 = dt2 + 1u;
        const float sx0 = (full_n || dt0 < n_tok) ? asx[(uint64_t) dt0 * ng + g] : 0.0f;
        const float sx1 = (full_n || dt1 < n_tok) ? asx[(uint64_t) dt1 * ng + g] : 0.0f;
        const float sx2 = (full_n || dt2 < n_tok) ? asx[(uint64_t) dt2 * ng + g] : 0.0f;
        const float sx3 = (full_n || dt3 < n_tok) ? asx[(uint64_t) dt3 * ng + g] : 0.0f;
        acc[rn][0] = sub_accum(acc[rn][0], d0, sx0, id[0]);
        acc[rn][1] = sub_accum(acc[rn][1], d0, sx1, id[1]);
        acc[rn][2] = sub_accum(acc[rn][2], d1, sx0, id[2]);
        acc[rn][3] = sub_accum(acc[rn][3], d1, sx1, id[3]);
        acc[rn][4] = sub_accum(acc[rn][4], d0, sx2, id[4]);
        acc[rn][5] = sub_accum(acc[rn][5], d0, sx3, id[5]);
        acc[rn][6] = sub_accum(acc[rn][6], d1, sx2, id[6]);
        acc[rn][7] = sub_accum(acc[rn][7], d1, sx3, id[7]);
      }
    }
  }

  uint32_t ltile0 = 0u;
  const int si0 = find_slice(ms, bx * 8u, ltile0);
  const bool single_slice =
      (si0 >= 0) && (bx * 8u >= ms.tile_base[si0]) &&
      (bx * 8u + 8u <= ms.tile_end[si0] || (uint32_t) (si0 + 1) == ms.n_out);
  const bool coal_ok = single_slice && ((uintptr_t) ms.y[si0] % 16u == 0u) && ((ms.ys[si0] & 3u) == 0u);

  if (coal_ok) {
    float* y = ms.y[si0];
    const uint32_t ys = ms.ys[si0], cta_r0 = ltile0 * kTile;
    const uint32_t cta_tiles = (ms.tile_end[si0] - bx * 8u) < 8u ? (ms.tile_end[si0] - bx * 8u) : 8u;
    const uint32_t vec4_rows = (cta_tiles * kTile) >> 2;
    __syncthreads();
#pragma unroll
    for (int rn = 0; rn < RN; rn++) {
      if (si == si0) {
        const uint32_t wr0 = wave * 16u + g_row;
        sh.out[2u * q_col][wr0] = acc[rn][0];
        sh.out[2u * q_col + 1u][wr0] = acc[rn][1];
        sh.out[2u * q_col][wr0 + 8u] = acc[rn][2];
        sh.out[2u * q_col + 1u][wr0 + 8u] = acc[rn][3];
        sh.out[8u + 2u * q_col][wr0] = acc[rn][4];
        sh.out[8u + 2u * q_col + 1u][wr0] = acc[rn][5];
        sh.out[8u + 2u * q_col][wr0 + 8u] = acc[rn][6];
        sh.out[8u + 2u * q_col + 1u][wr0 + 8u] = acc[rn][7];
      }
      __syncthreads();
#pragma unroll
      for (uint32_t k = 0u; k < 2u; k++) {
        const uint32_t idx = tid + k * 256u;
        const uint32_t lt = idx >> 5, col4 = idx & 31u;
        const uint32_t gt = tok_cta + (uint32_t) rn * kTile + lt;
        if ((full_n || gt < n_tok) && col4 < vec4_rows)
          *(float4*) (y + (uint64_t) gt * ys + cta_r0 + col4 * 4u) = *(const float4*) &sh.out[lt][col4 * 4u];
      }
      __syncthreads();
    }
  } else if (si >= 0) {
    float* y = ms.y[si];
    const uint32_t ys = ms.ys[si], r0 = ltile * kTile;
#pragma unroll
    for (int rn = 0; rn < RN; rn++) {
      const uint32_t tb0 = tok_cta + (uint32_t) rn * kTile;
      const uint32_t dt0 = tb0 + 2u * q_col, dt1 = dt0 + 1u, dt2 = tb0 + 8u + 2u * q_col, dt3 = dt2 + 1u;
      if (full_n || dt0 < n_tok)
        y[(uint64_t) dt0 * ys + r0 + g_row] = acc[rn][0], y[(uint64_t) dt0 * ys + r0 + g_row + 8u] = acc[rn][2];
      if (full_n || dt1 < n_tok)
        y[(uint64_t) dt1 * ys + r0 + g_row] = acc[rn][1], y[(uint64_t) dt1 * ys + r0 + g_row + 8u] = acc[rn][3];
      if (full_n || dt2 < n_tok)
        y[(uint64_t) dt2 * ys + r0 + g_row] = acc[rn][4], y[(uint64_t) dt2 * ys + r0 + g_row + 8u] = acc[rn][6];
      if (full_n || dt3 < n_tok)
        y[(uint64_t) dt3 * ys + r0 + g_row] = acc[rn][5], y[(uint64_t) dt3 * ys + r0 + g_row + 8u] = acc[rn][7];
    }
  }
}

// 1-pass Split-Wave Gate+Up+SwiGLU prefill (waves 0..3 gate, waves 4..7 up -> 64 output rows = 2 RHT32 groups/CTA,
// double-buffered sB + float2 sSx, STACK:0, native IMMA.16832.S8.S8, 0-ULP bit-exact).
template <int RN, int CH, int SWIZ>
__global__ __launch_bounds__(256) void w4a4_gate_up_swiglu_wmma_cuda(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, uint32_t in_ng, uint32_t out_ng, uint32_t n_tok,
    const uint8_t* __restrict__ iaq, const float* __restrict__ iasx, uint8_t* __restrict__ oaq,
    float* __restrict__ oasx) {
  constexpr int BN = RN * 16;
  constexpr uint32_t kNVec = (uint32_t) (BN * CH + 255u) / 256u;
  constexpr uint32_t kNSx = (uint32_t) (BN * CH + 255u) / 256u;

  __shared__ union {
    struct {
      uint4 sB[2][CH][BN + 1];
      float sSx[2][CH][BN + 2];
    } k;
    struct {
      float up[16][64];
      float sw[16][64];
    } e;
  } sh;

  uint32_t bx = blockIdx.x, by = blockIdx.y;
  swizzle_cta<SWIZ>(bx, by);

  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t g_row = lane >> 2, q_col = lane & 3u;
  const uint32_t is_up = wave >> 2, local_w = wave & 3u;
  const uint32_t gtile = bx * 4u + local_w;
  const uint32_t n_tiles = out_ng * 2u;
  const uint32_t tok_cta = by * (uint32_t) BN;
  const uint32_t in_cols_b = in_ng * 16u, out_cols_b = out_ng * 16u;
  const bool full_n = tok_cta + (uint32_t) BN <= n_tok;
  const uint8_t* wp = (gtile < n_tiles) ? ((is_up ? wu : wg) + (uint64_t) gtile * in_ng * kSubTileBytes) : nullptr;
  const uint32_t sc_off0 = ((g_row & 1u) * 8u + (g_row >> 1)) * 2u;

  gl_f8 acc[RN] = {};
  const uint32_t n_stages = in_ng / (uint32_t) CH;

  if (n_stages > 0u) {
#pragma unroll
    for (uint32_t k = 0u; k < kNVec; k++) {
      const uint32_t idx = tid + k * 256u;
      if (idx < (uint32_t) (BN * CH)) {
        const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH, gt = tok_cta + t_cta;
        sh.k.sB[0][ch][t_cta] = (full_n || gt < n_tok) ? *(const uint4*) (iaq + (uint64_t) gt * in_cols_b + ch * 16u)
                                                       : make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (uint32_t k = 0u; k < kNSx; k++) {
      const uint32_t idx = tid + k * 256u;
      if (idx < (uint32_t) (BN * CH)) {
        const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH, gt = tok_cta + t_cta;
        sh.k.sSx[0][ch][t_cta] = (full_n || gt < n_tok) ? iasx[(uint64_t) gt * in_ng + ch] : 0.0f;
      }
    }
    __syncthreads();

    for (uint32_t st_i = 0u; st_i < n_stages; st_i++) {
      const int cur = (int) (st_i & 1u);
      const uint32_t g0 = st_i * (uint32_t) CH;

      W4A32 af_all[CH];
      float d0_all[CH], d1_all[CH];
      if (wp) {
        const uint8_t* sub0 = wp + (uint64_t) g0 * kSubTileBytes;
#pragma unroll
        for (uint32_t ch = 0u; ch < (uint32_t) CH; ch++) {
          const uint8_t* sub = sub0 + ch * kSubTileBytes;
          af_all[ch] = w4a4_load_a32(sub, g_row, q_col);
          d0_all[ch] = (float) (*(const gl_f16*) (sub + 256u + sc_off0));
          d1_all[ch] = (float) (*(const gl_f16*) (sub + 256u + sc_off0 + 8u));
        }
      }

      uint4 p_xv[kNVec];
      float p_sx[kNSx];
      if (st_i + 1u < n_stages) {
        const uint32_t ng0 = (st_i + 1u) * (uint32_t) CH;
#pragma unroll
        for (uint32_t k = 0u; k < kNVec; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) {
            const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH, gt = tok_cta + t_cta;
            p_xv[k] = (full_n || gt < n_tok) ? *(const uint4*) (iaq + (uint64_t) gt * in_cols_b + (ng0 + ch) * 16u)
                                             : make_uint4(0u, 0u, 0u, 0u);
          }
        }
#pragma unroll
        for (uint32_t k = 0u; k < kNSx; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) {
            const uint32_t t_cta = idx / (uint32_t) CH, ch = idx % (uint32_t) CH, gt = tok_cta + t_cta;
            p_sx[k] = (full_n || gt < n_tok) ? iasx[(uint64_t) gt * in_ng + ng0 + ch] : 0.0f;
          }
        }
      }

      if (wp) {
#pragma unroll
        for (uint32_t ch = 0u; ch < (uint32_t) CH; ch++) {
          const W4A32 af = af_all[ch];
          const float d0 = d0_all[ch], d1 = d1_all[ch];
#pragma unroll
          for (int rn = 0; rn < RN; rn++) {
            const uint32_t tb0 = (uint32_t) rn * kTile;
            const uint32_t x_lo = ((const uint32_t*) &sh.k.sB[cur][ch][tb0 + g_row])[q_col];
            const uint32_t x_hi = ((const uint32_t*) &sh.k.sB[cur][ch][tb0 + 8u + g_row])[q_col];
            const gl_i8 id = w4a4_mma_s8_k32(af, w4a4_unpack_b32(x_lo, x_hi));
            const float2 sx01 = *(const float2*) &sh.k.sSx[cur][ch][tb0 + 2u * q_col];
            const float2 sx23 = *(const float2*) &sh.k.sSx[cur][ch][tb0 + 8u + 2u * q_col];
            acc[rn][0] = sub_accum(acc[rn][0], d0, sx01.x, id[0]);
            acc[rn][1] = sub_accum(acc[rn][1], d0, sx01.y, id[1]);
            acc[rn][2] = sub_accum(acc[rn][2], d1, sx01.x, id[2]);
            acc[rn][3] = sub_accum(acc[rn][3], d1, sx01.y, id[3]);
            acc[rn][4] = sub_accum(acc[rn][4], d0, sx23.x, id[4]);
            acc[rn][5] = sub_accum(acc[rn][5], d0, sx23.y, id[5]);
            acc[rn][6] = sub_accum(acc[rn][6], d1, sx23.x, id[6]);
            acc[rn][7] = sub_accum(acc[rn][7], d1, sx23.y, id[7]);
          }
        }
      }

      if (st_i + 1u < n_stages) {
        const int nxt = cur ^ 1;
#pragma unroll
        for (uint32_t k = 0u; k < kNVec; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) sh.k.sB[nxt][idx % (uint32_t) CH][idx / (uint32_t) CH] = p_xv[k];
        }
#pragma unroll
        for (uint32_t k = 0u; k < kNSx; k++) {
          const uint32_t idx = tid + k * 256u;
          if (idx < (uint32_t) (BN * CH)) sh.k.sSx[nxt][idx % (uint32_t) CH][idx / (uint32_t) CH] = p_sx[k];
        }
        __syncthreads();
      }
    }
  }

  // Exact tail for non-(CH*32)-aligned cols
  if (wp) {
    for (uint32_t g = n_stages * (uint32_t) CH; g < in_ng; g++) {
      const uint8_t* sub = wp + (uint64_t) g * kSubTileBytes;
      const W4A32 af = w4a4_load_a32(sub, g_row, q_col);
      const float d0 = (float) (*(const gl_f16*) (sub + 256u + sc_off0));
      const float d1 = (float) (*(const gl_f16*) (sub + 256u + sc_off0 + 8u));
#pragma unroll
      for (int rn = 0; rn < RN; rn++) {
        const uint32_t tb0 = tok_cta + (uint32_t) rn * kTile;
        const uint32_t t_lo = tb0 + g_row, t_hi = tb0 + 8u + g_row;
        const uint32_t x_lo =
            (full_n || t_lo < n_tok) ? *(const uint32_t*) (iaq + (uint64_t) t_lo * in_cols_b + g * 16u + q_col * 4u) : 0u;
        const uint32_t x_hi =
            (full_n || t_hi < n_tok) ? *(const uint32_t*) (iaq + (uint64_t) t_hi * in_cols_b + g * 16u + q_col * 4u) : 0u;
        const gl_i8 id = w4a4_mma_s8_k32(af, w4a4_unpack_b32(x_lo, x_hi));
        const uint32_t dt0 = tb0 + 2u * q_col, dt1 = dt0 + 1u, dt2 = tb0 + 8u + 2u * q_col, dt3 = dt2 + 1u;
        const float sx0 = (full_n || dt0 < n_tok) ? iasx[(uint64_t) dt0 * in_ng + g] : 0.0f;
        const float sx1 = (full_n || dt1 < n_tok) ? iasx[(uint64_t) dt1 * in_ng + g] : 0.0f;
        const float sx2 = (full_n || dt2 < n_tok) ? iasx[(uint64_t) dt2 * in_ng + g] : 0.0f;
        const float sx3 = (full_n || dt3 < n_tok) ? iasx[(uint64_t) dt3 * in_ng + g] : 0.0f;
        acc[rn][0] = sub_accum(acc[rn][0], d0, sx0, id[0]);
        acc[rn][1] = sub_accum(acc[rn][1], d0, sx1, id[1]);
        acc[rn][2] = sub_accum(acc[rn][2], d1, sx0, id[2]);
        acc[rn][3] = sub_accum(acc[rn][3], d1, sx1, id[3]);
        acc[rn][4] = sub_accum(acc[rn][4], d0, sx2, id[4]);
        acc[rn][5] = sub_accum(acc[rn][5], d0, sx3, id[5]);
        acc[rn][6] = sub_accum(acc[rn][6], d1, sx2, id[6]);
        acc[rn][7] = sub_accum(acc[rn][7], d1, sx3, id[7]);
      }
    }
  }

  __syncthreads();
#pragma unroll
  for (int rn = 0; rn < RN; rn++) {
    const uint32_t wr0 = local_w * 16u + g_row;
    if (is_up && wp) {
      sh.e.up[2u * q_col][wr0] = acc[rn][0];
      sh.e.up[2u * q_col + 1u][wr0] = acc[rn][1];
      sh.e.up[2u * q_col][wr0 + 8u] = acc[rn][2];
      sh.e.up[2u * q_col + 1u][wr0 + 8u] = acc[rn][3];
      sh.e.up[8u + 2u * q_col][wr0] = acc[rn][4];
      sh.e.up[8u + 2u * q_col + 1u][wr0] = acc[rn][5];
      sh.e.up[8u + 2u * q_col][wr0 + 8u] = acc[rn][6];
      sh.e.up[8u + 2u * q_col + 1u][wr0 + 8u] = acc[rn][7];
    }
    __syncthreads();
    if (!is_up && wp) {
      sh.e.sw[2u * q_col][wr0] = silu_f(acc[rn][0]) * sh.e.up[2u * q_col][wr0];
      sh.e.sw[2u * q_col + 1u][wr0] = silu_f(acc[rn][1]) * sh.e.up[2u * q_col + 1u][wr0];
      sh.e.sw[2u * q_col][wr0 + 8u] = silu_f(acc[rn][2]) * sh.e.up[2u * q_col][wr0 + 8u];
      sh.e.sw[2u * q_col + 1u][wr0 + 8u] = silu_f(acc[rn][3]) * sh.e.up[2u * q_col + 1u][wr0 + 8u];
      sh.e.sw[8u + 2u * q_col][wr0] = silu_f(acc[rn][4]) * sh.e.up[8u + 2u * q_col][wr0];
      sh.e.sw[8u + 2u * q_col + 1u][wr0] = silu_f(acc[rn][5]) * sh.e.up[8u + 2u * q_col + 1u][wr0];
      sh.e.sw[8u + 2u * q_col][wr0 + 8u] = silu_f(acc[rn][6]) * sh.e.up[8u + 2u * q_col][wr0 + 8u];
      sh.e.sw[8u + 2u * q_col + 1u][wr0 + 8u] = silu_f(acc[rn][7]) * sh.e.up[8u + 2u * q_col + 1u][wr0 + 8u];
    }
    __syncthreads();
#pragma unroll
    for (uint32_t tp = 0u; tp < 2u; tp++) {
      const uint32_t lt = tp * 8u + wave;
      const uint32_t gt = tok_cta + (uint32_t) rn * kTile + lt;
      if (full_n || gt < n_tok) {
#pragma unroll
        for (uint32_t gi = 0u; gi < 2u; gi++) {
          const uint32_t og = bx * 2u + gi;
          if (og < out_ng) {
            const float v = rht32(sh.e.sw[lt][gi * 32u + lane], lane, og * kGroup);
            float sx = 0.0f;
            quant_pack_wave_i4(v, lane, false, (uint32_t*) (oaq + (uint64_t) gt * out_cols_b + og * 16u), sx);
            if (lane == 0u) oasx[(uint64_t) gt * out_ng + og] = sx;
          }
        }
      }
    }
    __syncthreads();
  }
}
#endif  // defined(__CUDACC__)

}  // namespace

extern "C" {

bool w4a4_takes(uint32_t src_type, uint32_t rows, uint32_t cols) {
  if (!rows || !cols || (rows % kTile) != 0u || (cols % kGroup) != 0u) return false;
  const QTypeInfo* qi = qtype_info(src_type);
  return qi && (qi->paths & QTYPE_DECODE) != 0u && (cols % qi->values) == 0u;
}

bool w4a4_repack(uint32_t src_type, const void* src, uint32_t rows, uint32_t cols, void* dst, void* stream) {
  if (!src || !dst || src == dst || !a16(dst) || !w4a4_takes(src_type, rows, cols)) return false;
  switch (src_type) {
    case QTYPE_BF16:    return launch_repack<quant::kBF16>(src, rows, cols, dst, stream);
    case QTYPE_Q8_0:    return launch_repack<quant::kQ8_0>(src, rows, cols, dst, stream);
    case QTYPE_Q4_0:    return launch_repack<quant::kQ4_0>(src, rows, cols, dst, stream);
    case QTYPE_Q4_1:    return launch_repack<quant::kQ4_1>(src, rows, cols, dst, stream);
    case QTYPE_Q5_1:    return launch_repack<quant::kQ5_1>(src, rows, cols, dst, stream);
    case QTYPE_Q4_K:    return launch_repack<quant::kQ4_K>(src, rows, cols, dst, stream);
    case QTYPE_Q5_K:    return launch_repack<quant::kQ5_K>(src, rows, cols, dst, stream);
    case QTYPE_Q6_K:    return launch_repack<quant::kQ6_K>(src, rows, cols, dst, stream);
    case QTYPE_Q2_K:    return launch_repack<quant::kQ2_K>(src, rows, cols, dst, stream);
    case QTYPE_Q3_K:    return launch_repack<quant::kQ3_K>(src, rows, cols, dst, stream);
    case QTYPE_Q2_0:    return launch_repack<quant::kQ2_0>(src, rows, cols, dst, stream);
    case QTYPE_MXFP4:   return launch_repack<quant::kMXFP4>(src, rows, cols, dst, stream);
    case QTYPE_NVFP4:   return launch_repack<quant::kNVFP4>(src, rows, cols, dst, stream);
    case QTYPE_MXFP8:   return launch_repack<quant::kMXFP8>(src, rows, cols, dst, stream);
    case QTYPE_FP8_128: return launch_repack<quant::kFP8_128>(src, rows, cols, dst, stream);
    case QTYPE_Q4_128:  return launch_repack<quant::kQ4_128>(src, rows, cols, dst, stream);
    case QTYPE_F8_E4M3: return launch_repack<quant::kF8_E4M3>(src, rows, cols, dst, stream);
    case QTYPE_IQ4_NL:  return launch_repack<quant::kIQ4_NL>(src, rows, cols, dst, stream);
    case QTYPE_IQ4_XS:  return launch_repack<quant::kIQ4_XS>(src, rows, cols, dst, stream);
    case QTYPE_IQ3_S:   return launch_repack<quant::kIQ3_S>(src, rows, cols, dst, stream);
    case QTYPE_IQ3_XXS: return launch_repack<quant::kIQ3_XXS>(src, rows, cols, dst, stream);
    case QTYPE_IQ2_S:   return launch_repack<quant::kIQ2_S>(src, rows, cols, dst, stream);
    case QTYPE_IQ2_XS:  return launch_repack<quant::kIQ2_XS>(src, rows, cols, dst, stream);
    case QTYPE_IQ2_XXS: return launch_repack<quant::kIQ2_XXS>(src, rows, cols, dst, stream);
    case QTYPE_IQ1_S:   return launch_repack<quant::kIQ1_S>(src, rows, cols, dst, stream);
    case QTYPE_IQ1_M:   return launch_repack<quant::kIQ1_M>(src, rows, cols, dst, stream);
    default:            return false;
  }
}

bool w4a4_quant_x(const float* x, uint32_t xs, uint32_t n, uint32_t cols, const W4a4Act* act, void* stream) {
  if (!x || !act || !act->q || !act->sx || !a16(act->q) || !n || n > act->cap_rows || n > launches::kMaxGridY ||
      !cols || cols != act->cols || (cols % kGroup) || xs < cols)
    return false;
  const uint32_t ng = cols / kGroup;
  quant_x_kernel<<<dim3((ng + 7u) / 8u, n), dim3(256), 0, st(stream)>>>(x, xs, ng, act->q, act->sx);
  return ok();
}

bool w4a4_rms_quant(const float* x, uint32_t xs, const float* w, float eps, uint32_t n, uint32_t cols, float* y,
                    uint32_t ys, const W4a4Act* act, void* stream) {
  if (!x || !n || !cols || (cols % kGroup) || cols > OPS_RMS_ADD_MAX_DIM || xs < cols || !launches::eps_ok(eps))
    return false;
  if (y && ys < cols) return false;
  if (act && (!act->q || !act->sx || !a16(act->q) || n > act->cap_rows || cols != act->cols)) return false;
#if defined(__CUDACC__)
  constexpr uint32_t kRmsT = 1024u;
#else
  constexpr uint32_t kRmsT = 256u;
#endif
  rms_quant_kernel<<<dim3(n), dim3(kRmsT), 0, st(stream)>>>(x, xs, w, eps, cols / kGroup, y, ys, act ? act->q : nullptr,
                                                            act ? act->sx : nullptr);
  return ok();
}

bool w4a4_post_add_pre(float* h, float* y, const float* w_post, float post_eps, const float* w_next, float pre_eps,
                       uint32_t n, uint32_t cols, float* xn, const W4a4Act* act, void* x16, int32_t* overflow,
                       float* tap_dst, uint32_t tap_stride, void* stream) {
  if (!h || !y || !n || !cols || (cols % kGroup) || cols > OPS_RMS_ADD_MAX_DIM || !launches::eps_ok(post_eps) ||
      !launches::eps_ok(pre_eps))
    return false;
  if (act && (!act->q || !act->sx || !a16(act->q) || n > act->cap_rows || cols != act->cols)) return false;
  if (x16 && !overflow) return false;
  if (!w_next && (xn || act || x16)) return false; /* (the next norm's outputs without the next norm: refused, never a
                                                      silent stale act) */
  if (tap_dst && tap_stride < cols) return false;
  const uint32_t n_blk = (w_next && x16) ? ((n + 15u) & ~15u) : n;
#if defined(__CUDACC__)
  constexpr uint32_t kPostT = 1024u;
#else
  constexpr uint32_t kPostT = 256u;
#endif
  post_add_pre_kernel<<<dim3(n_blk), dim3(kPostT), 0, st(stream)>>>(
      h, y, w_post, post_eps, w_next, pre_eps, n, cols / kGroup, xn, (w_next && act) ? act->q : nullptr,
      (w_next && act) ? act->sx : nullptr, (w_next && x16) ? (gl_f16*) x16 : nullptr, overflow, tap_dst, tap_stride);
  return ok();
}

bool w4a4_swiglu_quant(const float* gate, const float* up, uint32_t n, uint32_t cols, float* out, const W4a4Act* act,
                       void* stream) {
  if (!gate || !up || !n || n > launches::kMaxGridY || !cols || (cols % kGroup)) return false;
  if (act && (!act->q || !act->sx || !a16(act->q) || n > act->cap_rows || cols != act->cols)) return false;
  const uint32_t ng = cols / kGroup;
  swiglu_quant_kernel<<<dim3((ng + 7u) / 8u, n), dim3(256), 0, st(stream)>>>(
      gate, up, ng, out, act ? act->q : nullptr, act ? act->sx : nullptr);
  return ok();
}

bool w4a4_mat_multi(const W4a4Out* outs, uint32_t n_out, uint32_t cols, const W4a4Act* act, uint32_t n, void* stream) {
  if (!outs || !n_out || n_out > W4A4_JOINT_MAX || !act || !act->q || !act->sx || !a16(act->q) || !n ||
      n > act->cap_rows || !cols || cols != act->cols || (cols % kGroup))
    return false;
  MultiSpec ms = {};
  ms.n_out = n_out;
  uint32_t total_tiles = 0u;
  for (uint32_t i = 0u; i < n_out; i++) {
    if (!outs[i].w || !a16(outs[i].w) || !outs[i].y || !outs[i].rows || (outs[i].rows % kTile) ||
        outs[i].ys < outs[i].rows)
      return false;
    ms.w[i] = (const uint8_t*) outs[i].w;
    ms.y[i] = outs[i].y;
    ms.ys[i] = outs[i].ys;
    ms.tile_base[i] = total_tiles;
    total_tiles += outs[i].rows / kTile;
    ms.tile_end[i] = total_tiles;
  }
  const uint32_t ng = cols / kGroup;
#if defined(__CUDACC__)
  if (n == 1u) {
    if (total_tiles <= 2048u && ng >= 32u) {
      w4a4_decode1_cuda_ks16<<<dim3(total_tiles), dim3(256), 0, st(stream)>>>(ms, ng, act->q, act->sx);
      return ok();
    }
    w4a4_decode1_kernel<<<dim3(total_tiles), dim3(128), 0, st(stream)>>>(ms, ng, act->q, act->sx);
    return ok();
  }
  if (n == 2u && total_tiles <= 2048u && ng >= 16u) {
    w4a4_mat_dot2_cuda_ks16<<<dim3(total_tiles), dim3(256), 0, st(stream)>>>(ms, ng, act->q, act->sx);
    return ok();
  }
  if (n <= 8u) {
    if (total_tiles <= 2048u && ng >= 16u) {
      w4a4_wmma_cuda_m16_ks<8, true><<<dim3(total_tiles), dim3(256), 0, st(stream)>>>(ms, ng, n, act->q, act->sx);
      return ok();
    }
    if (total_tiles <= 2048u && ng >= 4u) {
      w4a4_wmma_cuda_m16_ks<4, true><<<dim3(total_tiles), dim3(128), 0, st(stream)>>>(ms, ng, n, act->q, act->sx);
      return ok();
    }
    w4a4_wmma_cuda_m16<true><<<dim3((total_tiles + 1u) / 2u), dim3(64), 0, st(stream)>>>(ms, ng, n, act->q, act->sx);
    return ok();
  }
  if (n <= 16u) {
    if (total_tiles <= 2048u && ng >= 4u) {
      w4a4_wmma_cuda_m16_ks<4, false><<<dim3(total_tiles), dim3(128), 0, st(stream)>>>(ms, ng, n, act->q, act->sx);
      return ok();
    }
    w4a4_wmma_cuda_m16<false><<<dim3((total_tiles + 1u) / 2u), dim3(64), 0, st(stream)>>>(ms, ng, n, act->q, act->sx);
    return ok();
  }
  if (n <= 32u) {
    w4a4_wmma_blds_cuda<2, 4, 8><<<dim3((total_tiles + 7u) / 8u, (n + 31u) / 32u), dim3(256), 0, st(stream)>>>(
        ms, ng, n, act->q, act->sx);
    return ok();
  }
  const uint32_t gy = (n + 63u) / 64u;
  if (gy > launches::kMaxGridY) return false;
  w4a4_wmma_blds_cuda<4, 4, 16><<<dim3((total_tiles + 7u) / 8u, gy), dim3(256), 0, st(stream)>>>(
      ms, ng, n, act->q, act->sx);
  return ok();
#else
  if (n == 1u) {
    w4a4_decode1_kernel<<<dim3(total_tiles), dim3(128), 0, st(stream)>>>(ms, ng, act->q, act->sx);
    return ok();
  }
  if (n <= 16u) {
    w4a4_wmma_small_kernel<<<dim3((total_tiles + 3u) / 4u), dim3(128), 0, st(stream)>>>(ms, ng, n, act->q, act->sx);
    return ok();
  }
  if (n <= 32u) {
    w4a4_wmma_blds_kernel<2, 4, 4><<<dim3((total_tiles + 7u) / 8u, (n + 31u) / 32u), dim3(256), 0, st(stream)>>>(
        ms, ng, n, act->q, act->sx);
    return ok();
  }
  const uint32_t gy = (n + 63u) / 64u;
  if (gy > launches::kMaxGridY) return false;
  w4a4_wmma_blds_kernel<4, 8, 8><<<dim3((total_tiles + 7u) / 8u, gy), dim3(256), 0, st(stream)>>>(
      ms, ng, n, act->q, act->sx);
  return ok();
#endif
}

bool w4a4_mat(const void* w, uint32_t rows, uint32_t cols, const W4a4Act* act, uint32_t n, float* y, uint32_t ys,
              void* stream) {
  const W4a4Out out = {w, rows, y, ys};
  return w4a4_mat_multi(&out, 1u, cols, act, n, stream);
}

bool w4a4_gate_up_swiglu(const void* wg, const void* wu, uint32_t rows, uint32_t cols, const W4a4Act* in_act,
                         uint32_t n, const W4a4Act* out_act, void* stream) {
  if (!wg || !wu || !in_act || !in_act->q || !in_act->sx || !out_act || !out_act->q || !out_act->sx || !n ||
      n > in_act->cap_rows || n > out_act->cap_rows || !rows || (rows % kGroup) || rows != out_act->cols || !cols ||
      (cols % kGroup) || cols != in_act->cols || !a16(wg) || !a16(wu) || !a16(in_act->q) || !a16(out_act->q) ||
      !apart(in_act->q, w4a4_act_q_bytes(n, cols), out_act->q, w4a4_act_q_bytes(n, rows)) ||
      !apart(in_act->sx, w4a4_act_sx_bytes(n, cols), out_act->sx, w4a4_act_sx_bytes(n, rows)))
    return false;
  const uint32_t in_ng = cols / kGroup, out_ng = rows / kGroup;
#if defined(__CUDACC__)
  if (n == 1u) {
    w4a4_gate_up_swiglu_decode1_cuda<<<dim3(out_ng), dim3(256), 0, st(stream)>>>(
        (const uint8_t*) wg, (const uint8_t*) wu, in_ng, in_act->q, in_act->sx, out_act->q, out_act->sx);
    return ok();
  }
  if (n <= 8u) {
    if (out_ng <= 512u && in_ng >= 8u) {
      w4a4_gate_up_swiglu_small_cuda_ks8<true><<<dim3(out_ng), dim3(512), 0, st(stream)>>>(
          (const uint8_t*) wg, (const uint8_t*) wu, in_ng, out_ng, n, in_act->q, in_act->sx, out_act->q, out_act->sx);
      return ok();
    }
    w4a4_gate_up_swiglu_small_cuda<true><<<dim3(out_ng), dim3(128), 0, st(stream)>>>(
        (const uint8_t*) wg, (const uint8_t*) wu, in_ng, out_ng, n, in_act->q, in_act->sx, out_act->q, out_act->sx);
    return ok();
  }
  if (n <= 16u) {
    if (out_ng <= 512u && in_ng >= 8u) {
      w4a4_gate_up_swiglu_small_cuda_ks8<false><<<dim3(out_ng), dim3(512), 0, st(stream)>>>(
          (const uint8_t*) wg, (const uint8_t*) wu, in_ng, out_ng, n, in_act->q, in_act->sx, out_act->q, out_act->sx);
      return ok();
    }
    w4a4_gate_up_swiglu_small_cuda<false><<<dim3(out_ng), dim3(128), 0, st(stream)>>>(
        (const uint8_t*) wg, (const uint8_t*) wu, in_ng, out_ng, n, in_act->q, in_act->sx, out_act->q, out_act->sx);
    return ok();
  }
  const uint32_t gx2 = (out_ng + 1u) / 2u;
  if (n <= 32u) {
    w4a4_gate_up_swiglu_wmma_cuda<2, 4, 8><<<dim3(gx2, (n + 31u) / 32u), dim3(256), 0, st(stream)>>>(
        (const uint8_t*) wg, (const uint8_t*) wu, in_ng, out_ng, n, in_act->q, in_act->sx, out_act->q, out_act->sx);
    return ok();
  }
  const uint32_t gy = (n + 63u) / 64u;
  if (gy > launches::kMaxGridY) return false;
  w4a4_gate_up_swiglu_wmma_cuda<4, 4, 16><<<dim3(gx2, gy), dim3(256), 0, st(stream)>>>(
      (const uint8_t*) wg, (const uint8_t*) wu, in_ng, out_ng, n, in_act->q, in_act->sx, out_act->q, out_act->sx);
  return ok();
#else
  const uint32_t gx = (out_ng + 3u) / 4u;
  if (n == 1u) {
    w4a4_gate_up_swiglu_decode1<<<dim3(gx), dim3(256), 0, st(stream)>>>(
        (const uint8_t*) wg, (const uint8_t*) wu, in_ng, out_ng, in_act->q, in_act->sx, out_act->q, out_act->sx);
    return ok();
  }
  if (n <= 16u) {
    w4a4_gate_up_swiglu_small<2u><<<dim3(gx), dim3(256), 0, st(stream)>>>(
        (const uint8_t*) wg, (const uint8_t*) wu, in_ng, out_ng, n, in_act->q, in_act->sx, out_act->q, out_act->sx);
    return ok();
  }
  if (n <= 32u) {
    w4a4_gate_up_swiglu_wmma<2, 4, 4><<<dim3(gx, (n + 31u) / 32u), dim3(256), 0, st(stream)>>>(
        (const uint8_t*) wg, (const uint8_t*) wu, in_ng, out_ng, n, in_act->q, in_act->sx, out_act->q, out_act->sx);
    return ok();
  }
  const uint32_t gy = (n + 63u) / 64u;
  if (gy > launches::kMaxGridY) return false;
  w4a4_gate_up_swiglu_wmma<4, 8, 8><<<dim3(gx, gy), dim3(256), 0, st(stream)>>>(
      (const uint8_t*) wg, (const uint8_t*) wu, in_ng, out_ng, n, in_act->q, in_act->sx, out_act->q, out_act->sx);
  return ok();
#endif
}

}  // extern "C"
