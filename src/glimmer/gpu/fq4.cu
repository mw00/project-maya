/* SPDX-License-Identifier: MIT */
// Uniform gs=256 fractional INT4 (FQ4) repack, native W4A8 (v_wmma_i32_16x16x16_iu8 + sudot4), and Muse-Glimmer
// QK-norm/RoPE/KV/softcap kernels (glimmer/gpu/fq4.h).
#if defined(__clang__)
#pragma clang fp contract(off)
#endif

#include <climits>
#include <cmath>
#include <cstdint>
#if defined(__CUDACC__)
#include <mutex>
#endif
#include <type_traits>

#include "block.h"
#include "fq4_layout.h"
#include "launch.h"
#include "port.h"
#include "quant.h"
#include "x16.h"

extern "C" {
#include "attn_core.h"
#include "fq4.h"
#include "ops.h"
#include "q4x_ops.h"
}

namespace {

using launches::grid;
using launches::kThreads;
using launches::ok;
using launches::st;

constexpr uint32_t kTile = FQ4_TILE_ROWS;
constexpr uint32_t kGroup = FQ4_GROUP;
constexpr uint32_t kTileBytes = FQ4_TILE_BYTES;
constexpr uint32_t kHead = Q4X_QK_HEAD_NARROW;
constexpr uint32_t kHalf = kHead / 2;

static_assert(kTile == 16 && kGroup == 256 && kTileBytes == 2176u, "FQ4 tile geometry");

// --- Q4_K uniform-subblock check & K-slice-major FQ4 repack ---

__device__ inline void q4k_unpack_sm(const uint8_t* sc, int g, int& s, int& m) {
  if (g < 4) {
    s = sc[g] & 63;
    m = sc[g + 4] & 63;
  } else {
    s = (sc[g + 4] & 15) | ((sc[g - 4] >> 2) & 0x30);
    m = (sc[g + 4] >> 4) | ((sc[g] >> 2) & 0x30);
  }
}

__device__ inline void q4k_scale(const uint8_t* blk, float& d, float& dm) {
  const uint32_t dd = *(const uint32_t*) blk;
  int s0, m0;
  q4k_unpack_sm(blk + 4, 0, s0, m0);
  d = quant::mul(quant::f16(dd & 0xFFFFu), (float) s0);
  dm = quant::mul(quant::f16(dd >> 16), (float) m0);
}

__device__ inline uint32_t wave_max32_u32(uint32_t v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const uint32_t u = gl_shfl_xor_u32(v, o);
    v = u > v ? u : v;
  }
  return v;
}

// a wave reduces its blocks first and writes only what it changes: out is host memory, uncached
__global__ __launch_bounds__(kThreads) void scan_q4k_kernel(const uint8_t* __restrict__ src, uint64_t nblk,
                                                            Fq4Scan* __restrict__ out) {
  const uint64_t b = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  uint32_t mixed = 0u, wide = 0u, e_max = 0u, e_min_inv = 0u;
  if (b < nblk) {
    const uint8_t* blk = src + b * QTYPE_Q4_K_BYTES;
    int s0, m0;
    q4k_unpack_sm(blk + 4, 0, s0, m0);
#pragma unroll
    for (int g = 1; g < 8; g++) {
      int sg, mg;
      q4k_unpack_sm(blk + 4, g, sg, mg);
      mixed |= (uint32_t) (sg != s0 || mg != m0);
    }
    float d, dm;
    q4k_scale(blk, d, dm);
    wide = !fq4::packs(d, dm);
    e_max = __float_as_uint(d) >> fq4::kMant, e_min_inv = ~e_max;
  }
  mixed = wave_max32_u32(mixed), wide = wave_max32_u32(wide);
  e_max = wave_max32_u32(e_max), e_min_inv = wave_max32_u32(e_min_inv);
  if (threadIdx.x % 32u) return;
  if (mixed) atomicAnd(&out->uniform, 0);
  if (wide) atomicAnd(&out->packs, 0);
  if (e_max > *(volatile uint32_t*) &out->e_max) atomicMax(&out->e_max, e_max);
  if (e_min_inv && ~e_min_inv < *(volatile uint32_t*) &out->e_min) atomicMin(&out->e_min, ~e_min_inv);
}

// 1 block (16 lanes x 16 threads = 256 threads) per (row_tile, col_block):
// lane_r = tid & 15 (row in 0..15), ks = tid >> 4 (K-slice 0..15, cols ks*16 .. ks*16+15).
// Packs row r's 16 nibbles into uint2(w0, w1):
//   w0 low nibbles = q[0..3], w0 high nibbles = q[4..7],
//   w1 low nibbles = q[8..11], w1 high nibbles = q[12..15].
template <bool PACKED>
__global__ __launch_bounds__(256) void repack_q4k_kernel(const uint8_t* __restrict__ src, uint32_t nb,
                                                         uint8_t* __restrict__ dst, uint32_t base) {
  using L = fq4::Layout<PACKED>;
  const uint32_t r_tile = blockIdx.x, b = blockIdx.y;
  const uint32_t r = threadIdx.x & 15u, ks = threadIdx.x >> 4;
  const uint64_t row = (uint64_t) r_tile * kTile + r;
  const uint8_t* sb = src + (row * nb + b) * QTYPE_Q4_K_BYTES;
  uint8_t* tb = dst + r_tile * L::row_bytes(nb) + L::block(b);

  // Extract 16 nibbles for cols [ks*16, ks*16 + 15] from Q4_K block layout
  const uint32_t g = ks >> 1;      // sub-block 0..7 (each 32 vals)
  const uint32_t sub = ks & 1u;    // 0: vals 0..15, 1: vals 16..31
  const uint8_t* qs = sb + 16 + (g >> 1) * 32 + sub * 16;
  const uint32_t shift = (g & 1u) * 4u;
  uint8_t q[16];
#pragma unroll
  for (int i = 0; i < 16; i++) q[i] = (qs[i] >> shift) & 0x0Fu;

  uint32_t w0 = 0, w1 = 0;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    w0 |= (uint32_t) (q[i] | (q[4 + i] << 4)) << (8 * i);
    w1 |= (uint32_t) (q[8 + i] | (q[12 + i] << 4)) << (8 * i);
  }
  *(uint2*) (tb + g * 256u + r * 16u + sub * 8u) = make_uint2(w0, w1);

  if (ks == 0u) {
    float d, dm;
    q4k_scale(sb, d, dm);
    const uint32_t hf = r & 1u, j = r >> 1;
    uint8_t* s = tb + L::scales(b) + (hf * 8u + j) * 4u;
    if constexpr (PACKED)
      *(uint32_t*) s = fq4::pack(d, dm, base);
    else
      *(float*) s = d, *(float*) (s + fq4::kDmOff) = dm;
  }
}

// --- Activation quantization (per-32-element wave symmetric int8 + quantized per-256 F32 group sum) ---
// Computing each 32-element sub-block sum from quantized activations sx * sum(qi) cancels the -dm_w * sum(e)
// common-mode quantization error against d_w * sum(q_w * x_hat) (8.6x-15.2x MSE reduction on Muse Q4_K weights)
// and makes the 32-element sum exact & associative across HIP, CUDA, and all fused SwiGLU layouts.

constexpr uint32_t kActGroup = FQ4_ACT_GROUP;  // 32 (8 sub-groups per 256-col block)
constexpr uint32_t kSubPerBlk = kGroup / kActGroup;  // 8

__device__ inline float wave_max32(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, gl_shfl_xor(v, o, 32));
  return v;
}

__device__ inline int wave_sum32_i32(int v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += (int) gl_shfl_xor_u32((uint32_t) v, o);
  return v;
}

__device__ inline void quant_wave_i8(float v, float& sx_out, int8_t& q_out) {
  if (gl_ballot(isnan(v)) != 0u) {
    sx_out = __builtin_nanf("");
    q_out = 0;
    return;
  }
  const float amax = wave_max32(fabsf(v));
  float sx = amax > 0.0f ? amax / 127.0f : 0.0f;
  const float inv_raw = amax > 0.0f ? 127.0f / amax : 0.0f;
  const bool sub_ovf = !isfinite(inv_raw);
  if (sub_ovf) sx = 0.0f;
  const float inv = sub_ovf ? 0.0f : inv_raw;
  int qi = inv > 0.0f ? (isfinite(v) ? (int) rintf(v * inv) : (v > 0.0f ? 127 : -127)) : 0;
  if (qi > 127) qi = 127;
  if (qi < -127) qi = -127;
  sx_out = sx;
  q_out = (int8_t) qi;
}

__device__ inline void quant_group256_gs32(float v, uint32_t tid, float* lds_sum, int8_t* q_out, float* sx_out8,
                                           float* xsum_out) {
  const uint32_t wave = tid >> 5, lane = tid & 31u;
  float sx;
  int8_t qi;
  quant_wave_i8(v, sx, qi);
  q_out[tid] = qi;
  const float wsum = sx * (float) wave_sum32_i32((int) qi);
  if (lane == 0u) {
    sx_out8[wave] = sx;
    lds_sum[wave] = wsum;
  }
  __syncthreads();
  if (tid == 0u) {
    float s = lds_sum[0];
#pragma unroll
    for (uint32_t w = 1u; w < kSubPerBlk; w++) s = __fadd_rn(s, lds_sum[w]);
    *xsum_out = s;
  }
}

__global__ __launch_bounds__(256) void quant_x_kernel(const float* __restrict__ x, uint32_t xs, uint32_t nb,
                                                      int8_t* __restrict__ q, float* __restrict__ sx,
                                                      float* __restrict__ xsum) {
  __shared__ float lds_sum[kSubPerBlk];
  const uint32_t b = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
  const uint32_t cols = nb * kGroup, ns = nb * kSubPerBlk;
  const float v = x[(uint64_t) t * xs + (uint64_t) b * kGroup + tid];
  quant_group256_gs32(v, tid, lds_sum, q + (uint64_t) t * cols + (uint64_t) b * kGroup,
                      sx + (uint64_t) t * ns + (uint64_t) b * kSubPerBlk, xsum + (uint64_t) t * nb + b);
}

// Fused RMSNorm (optional w) -> optional F32 y + optional Fq4Act (1 block of 256 threads per row, cols <= 7168).
// Uses bank-conflict-free sh_v[kMaxRegs][256] (28 KB LDS) so every nb <= 28 runs with STACK:0 (zero local spills).
constexpr uint32_t kMaxRegs = 28;
static_assert(kMaxRegs * 256u == OPS_RMS_ADD_MAX_DIM, "fq4_rms max width matches OPS_RMS_ADD_MAX_DIM");
static_assert(kMaxRegs * kSubPerBlk <= 256u, "lds_sum holds all sub-group wave sums in one barrier");

__device__ inline void quant_val_to_act(float v, uint32_t b, uint32_t tid, uint32_t wave, uint32_t lane, int8_t* qr,
                                        float* sr, float* lds_sum) {
  float sx;
  int8_t qi;
  quant_wave_i8(v, sx, qi);
  qr[(uint64_t) b * kGroup + tid] = qi;
  const float wsum = sx * (float) wave_sum32_i32((int) qi);
  if (lane == 0u) {
    sr[(uint64_t) b * kSubPerBlk + wave] = sx;
    lds_sum[b * kSubPerBlk + wave] = wsum;
  }
}

__device__ inline void finish_xsum(uint32_t nb, uint32_t tid, float* xr, const float* lds_sum) {
  __syncthreads();
  if (tid < nb) {
    float s = lds_sum[tid * kSubPerBlk];
#pragma unroll
    for (uint32_t w = 1u; w < kSubPerBlk; w++) s = __fadd_rn(s, lds_sum[tid * kSubPerBlk + w]);
    xr[tid] = s;
  }
}

// 1024-thread (4x256 parallel-load, zero-spill, 0-ULP bit-exact to 256-thread block_sum) RMSNorm + quant.
// Issues all nb<=28 global loads across 32 waves in one burst instead of serializing 26 DRAM latencies in 1 CTA.
__global__ __launch_bounds__(1024, 1) void rms_quant_kernel(const float* __restrict__ x, uint32_t xs,
                                                            const float* __restrict__ w, float eps, uint32_t nb,
                                                            float* __restrict__ y, uint32_t ys, int8_t* __restrict__ aq,
                                                            float* __restrict__ asx, float* __restrict__ axsum) {
  constexpr uint32_t kPerT = (kMaxRegs + 3u) / 4u;
  __shared__ float sh_sq[kMaxRegs][256];
  __shared__ float lds[256];
  __shared__ float sh_r;
  const uint32_t row = blockIdx.x, tid = threadIdx.x, cols = nb * kGroup;
  const uint32_t sub_g = tid >> 8, lt = tid & 255u;
  const float* xr = x + (uint64_t) row * xs;
  float v_r[kPerT], w_r[kPerT];
#pragma unroll
  for (uint32_t k = 0; k < kPerT; k++) {
    const uint32_t b = sub_g + k * 4u;
    if (b < nb) {
      const uint32_t c = b * kGroup + lt;
      const float f = xr[c];
      v_r[k] = f;
      w_r[k] = w ? w[c] : 1.0f;
      sh_sq[b][lt] = f * f;
    }
  }
  __syncthreads();
  if (tid < 256u) {
    float ss = 0.0f;
    for (uint32_t b = 0; b < nb; b++) ss += sh_sq[b][tid];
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
  const uint32_t wave = lt >> 5, lane = lt & 31u;
  const uint32_t ns = nb * kSubPerBlk;
  int8_t* qr = aq ? aq + (uint64_t) row * cols : nullptr;
  float* sr = asx ? asx + (uint64_t) row * ns : nullptr;
#pragma unroll
  for (uint32_t k = 0; k < kPerT; k++) {
    const uint32_t b = sub_g + k * 4u;
    if (b < nb) {
      const uint32_t c = b * kGroup + lt;
      const float o = w ? (v_r[k] * r) * w_r[k] : (v_r[k] * r);
      if (yr) yr[c] = o;
      if (qr) quant_val_to_act(o, b, lt, wave, lane, qr, sr, lds);
    }
  }
  if (qr) finish_xsum(nb, tid, axsum + (uint64_t) row * nb, lds);
}

// 1024-thread (4x256 parallel-load, zero-spill, 0-ULP bit-exact to 256-thread block_sum) post_add_pre_kernel.
__global__ __launch_bounds__(1024, 1) void post_add_pre_kernel(float* __restrict__ h, float* __restrict__ y,
                                                               const float* __restrict__ w_post, float post_eps,
                                                               const float* __restrict__ w_next, float pre_eps,
                                                               uint32_t rows, uint32_t nb, float* __restrict__ xn,
                                                               int8_t* __restrict__ aq, float* __restrict__ asx,
                                                               float* __restrict__ axsum, gl_f16* __restrict__ x16,
                                                               int32_t* __restrict__ overflow,
                                                               float* __restrict__ tap_dst, uint32_t tap_stride) {
  constexpr uint32_t kPerT = (kMaxRegs + 3u) / 4u;
  const uint32_t row = blockIdx.x, tid = threadIdx.x, cols = nb * kGroup;
  const uint32_t sub_g = tid >> 8, lt = tid & 255u;
  if (row >= rows) {
    if (x16) {
      for (uint32_t b = sub_g; b < nb; b += 4u) mm::x16_put(x16, row, b * kGroup + lt, cols, 0.0f, overflow);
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
  for (uint32_t k = 0; k < kPerT; k++) {
    const uint32_t b = sub_g + k * 4u;
    if (b < nb) {
      const uint32_t c = b * kGroup + lt;
      const float f = yr[c];
      y_r[k] = f;
      wp_r[k] = w_post[c];
      h_r[k] = hr[c];
      wn_r[k] = w_next ? w_next[c] : 0.0f;
      sh_sq[b][lt] = f * f;
    }
  }
  __syncthreads();
  if (tid < 256u) {
    float ss1 = 0.0f;
    for (uint32_t b = 0; b < nb; b++) ss1 += sh_sq[b][tid];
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
  for (uint32_t k = 0; k < kPerT; k++) {
    const uint32_t b = sub_g + k * 4u;
    if (b < nb) {
      const uint32_t c = b * kGroup + lt;
      const float yp = (y_r[k] * r1) * wp_r[k];
      const float nv = h_r[k] + yp;
      h_r[k] = nv;
      hr[c] = nv;
      if (tr) tr[c] = nv;
      sh_sq[b][lt] = nv * nv;
    }
  }
  if (!w_next) return;
  __syncthreads();
  if (tid < 256u) {
    float ss2 = 0.0f;
    for (uint32_t b = 0; b < nb; b++) ss2 += sh_sq[b][tid];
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
  const uint32_t wave = lt >> 5, lane = lt & 31u;
  const uint32_t ns = nb * kSubPerBlk;
  int8_t* qr = aq ? aq + (uint64_t) row * cols : nullptr;
  float* sr = asx ? asx + (uint64_t) row * ns : nullptr;
#pragma unroll
  for (uint32_t k = 0; k < kPerT; k++) {
    const uint32_t b = sub_g + k * 4u;
    if (b < nb) {
      const uint32_t c = b * kGroup + lt;
      const float ov = (h_r[k] * r2) * wn_r[k];
      if (xnr) xnr[c] = ov;
      if (x16) mm::x16_put(x16, row, c, cols, ov, overflow);
      if (qr) quant_val_to_act(ov, b, lt, wave, lane, qr, sr, lds);
    }
  }
  if (qr) finish_xsum(nb, tid, axsum + (uint64_t) row * nb, lds);
}

__device__ inline float silu_f(float x) { return x / (1.0f + expf(-x)); }

__global__ __launch_bounds__(256) void swiglu_quant_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                                           uint32_t nb, float* __restrict__ out,
                                                           int8_t* __restrict__ aq, float* __restrict__ asx,
                                                           float* __restrict__ axsum) {
  __shared__ float lds_sum[kSubPerBlk];
  const uint32_t b = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
  const uint32_t cols = nb * kGroup, ns = nb * kSubPerBlk;
  const uint64_t idx = (uint64_t) t * cols + (uint64_t) b * kGroup + tid;
  const float v = silu_f(gate[idx]) * up[idx];
  if (out) out[idx] = v;
  if (aq)
    quant_group256_gs32(v, tid, lds_sum, aq + (uint64_t) t * cols + (uint64_t) b * kGroup,
                        asx + (uint64_t) t * ns + (uint64_t) b * kSubPerBlk, axsum + (uint64_t) t * nb + b);
}

// --- Shared exact FP32 gs=32 update (0-ULP identical across sudot4 and v_wmma_i32_16x16x16_iu8, 1 FMA/sub-block) ---

__device__ inline float fq4_sub_accum(float sb, float sx, int32_t idot) { return fmaf(sx, (float) idot, sb); }

__device__ inline float fq4_blk_finish(float acc, float d_w, float sb, float dm_w, float xsum) {
  return fmaf(-dm_w, xsum, fmaf(d_w, sb, acc));
}

struct MultiSpec {
  const uint8_t* w[FQ4_JOINT_MAX];
  float* y[FQ4_JOINT_MAX];
  uint32_t ys[FQ4_JOINT_MAX];
  uint32_t tile_end[FQ4_JOINT_MAX];
  uint32_t tile_base[FQ4_JOINT_MAX];
  uint32_t base[FQ4_JOINT_MAX];  // Fq4Mat's
  uint32_t n_out;
};

__device__ inline int find_slice(const MultiSpec& ms, uint32_t global_tile, uint32_t& local_tile) {
  for (uint32_t i = 0; i < ms.n_out; i++) {
    if (global_tile < ms.tile_end[i]) {
      local_tile = global_tile - ms.tile_base[i];
      return (int) i;
    }
  }
  local_tile = 0;
  return -1;
}

// --- decode, verify & prefill kernels: native v_wmma_i32_16x16x16_iu8 ---
// M = 1..16: 4-wave double-buffered B-in-LDS + VMEM-FIFO 4-subblock weight burst (5.0 KB LDS, 0 spills, +32% on down/out).
// M > 16: 8-wave double-buffered B-in-LDS (RN=2 or RN=4, <= 19 KB union LDS, L2-swizzled, <= 192 VGPRs).
// All paths use identical fq4_sub_accum / fq4_blk_finish order -> 0-ULP bit-exact with each other.
template <bool PACKED, uint32_t NW, int GSTEP>
__global__ __launch_bounds__(NW * 32) void fq4_wmma_blds_m16_kernel(MultiSpec ms, uint32_t nb, uint32_t n_tok,
                                                                    const int8_t* __restrict__ aq,
                                                                    const float* __restrict__ asx,
                                                                    const float* __restrict__ axsum) {
  constexpr uint32_t kT = NW * 32u;
  constexpr int KS = GSTEP * 2;
  constexpr uint32_t kStagesPerBlk = kSubPerBlk / (uint32_t) GSTEP;
  constexpr uint32_t kNVec = (uint32_t) (16 * KS + kT - 1u) / kT;
  constexpr uint32_t kNSx = (uint32_t) (16 * GSTEP + kT - 1u) / kT;
  __shared__ int4 sB[2][KS][17];
  __shared__ float sSx[2][GSTEP][17];
  __shared__ float sXs[2][17];

  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t hf = lane >> 4, lr = lane & 15u;
  const uint32_t gtile = blockIdx.x * NW + wave;
  const uint32_t cols = nb * kGroup, ns = nb * kSubPerBlk;
  uint32_t ltile = 0;
  const int si = find_slice(ms, gtile, ltile);
  using L = fq4::Layout<PACKED>;
  const uint8_t* wp = si >= 0 ? ms.w[si] + ltile * L::row_bytes(nb) : nullptr;
  const uint32_t base = si >= 0 ? ms.base[si] : 0u;
  const uint32_t n_stages = nb * kStagesPerBlk;

#pragma unroll
  for (uint32_t k = 0; k < kNVec; k++) {
    const uint32_t idx = tid + k * kT;
    if (idx < (uint32_t) (16 * KS)) {
      const uint32_t t = idx / (uint32_t) KS, kk = idx % (uint32_t) KS;
      sB[0][kk][t] = t < n_tok ? *(const int4*) (aq + (uint64_t) t * cols + kk * 16u) : make_int4(0, 0, 0, 0);
    }
  }
#pragma unroll
  for (uint32_t k = 0; k < kNSx; k++) {
    const uint32_t idx = tid + k * kT;
    if (idx < (uint32_t) (16 * GSTEP)) {
      const uint32_t t = idx / (uint32_t) GSTEP, gi = idx % (uint32_t) GSTEP;
      sSx[0][gi][t] = t < n_tok ? asx[(uint64_t) t * ns + gi] : 0.0f;
    }
  }
  if constexpr (GSTEP == (int) kSubPerBlk) {
    if (tid < 16u) sXs[0][tid] = tid < n_tok ? axsum[(uint64_t) tid * nb] : 0.0f;
  }
  __syncthreads();

  gl_f8 acc = {}, sb = {};
  for (uint32_t st = 0; st < n_stages; st++) {
    const int cur = (int) (st & 1u);
    const uint32_t b = st / kStagesPerBlk;
    const uint32_t g0 = (st % kStagesPerBlk) * (uint32_t) GSTEP;
    const uint64_t blk_off = L::block(b);
    const bool is_blk_end = (g0 + (uint32_t) GSTEP == kSubPerBlk);

    uint4 ww_all[GSTEP];
    fq4::Scales8 sc = {};
    if (wp) {
      const uint8_t* wbase = wp + blk_off + g0 * 256u + lr * 16u;
#pragma unroll
      for (uint32_t gi = 0; gi < (uint32_t) GSTEP; gi++) ww_all[gi] = *(const uint4*) (wbase + gi * 256u);
      if (is_blk_end) {
        sc = fq4::load8<PACKED>(wp + blk_off, b, hf);
      }
    }

    int4 p_xv[kNVec];
    float p_sx[kNSx];
    float p_xs = 0.0f;
    if (st + 1u < n_stages) {
      const uint32_t nb_ = (st + 1u) / kStagesPerBlk;
      const uint32_t ng0 = ((st + 1u) % kStagesPerBlk) * (uint32_t) GSTEP;
      const uint32_t ncol0 = nb_ * kGroup + ng0 * 32u;
#pragma unroll
      for (uint32_t k = 0; k < kNVec; k++) {
        const uint32_t idx = tid + k * kT;
        if (idx < (uint32_t) (16 * KS)) {
          const uint32_t t = idx / (uint32_t) KS, kk = idx % (uint32_t) KS;
          p_xv[k] = t < n_tok ? *(const int4*) (aq + (uint64_t) t * cols + ncol0 + kk * 16u) : make_int4(0, 0, 0, 0);
        }
      }
#pragma unroll
      for (uint32_t k = 0; k < kNSx; k++) {
        const uint32_t idx = tid + k * kT;
        if (idx < (uint32_t) (16 * GSTEP)) {
          const uint32_t t = idx / (uint32_t) GSTEP, gi = idx % (uint32_t) GSTEP;
          p_sx[k] = t < n_tok ? asx[(uint64_t) t * ns + nb_ * kSubPerBlk + ng0 + gi] : 0.0f;
        }
      }
      if (ng0 + (uint32_t) GSTEP == kSubPerBlk && tid < 16u)
        p_xs = tid < n_tok ? axsum[(uint64_t) tid * nb + nb_] : 0.0f;
    }

    if (wp) {
#pragma unroll
      for (uint32_t gi = 0; gi < (uint32_t) GSTEP; gi++) {
        const uint4 ww = ww_all[gi];
        const gl_i4 af0 = {(int) (ww.x & 0x0F0F0F0Fu), (int) ((ww.x >> 4) & 0x0F0F0F0Fu),
                              (int) (ww.y & 0x0F0F0F0Fu), (int) ((ww.y >> 4) & 0x0F0F0F0Fu)};
        const gl_i4 af1 = {(int) (ww.z & 0x0F0F0F0Fu), (int) ((ww.z >> 4) & 0x0F0F0F0Fu),
                              (int) (ww.w & 0x0F0F0F0Fu), (int) ((ww.w >> 4) & 0x0F0F0F0Fu)};
        const int4 b0 = sB[cur][gi * 2u][lr], b1 = sB[cur][gi * 2u + 1u][lr];
        const float sx = sSx[cur][gi][lr];
        gl_i8 id = gl_dot_start();
        id = gl_wmma_iu8(af0, gl_i4{b0.x, b0.y, b0.z, b0.w}, id);
        id = gl_wmma_iu8(af1, gl_i4{b1.x, b1.y, b1.z, b1.w}, id);
#pragma unroll
        for (int j = 0; j < 8; j++) sb[j] = fmaf(sx, gl_dot_f32(id[j]), sb[j]);
      }
      if (is_blk_end) {
        float dv[8], dmv[8];
        fq4::finish8<PACKED>(sc, base, dv, dmv);
        const float xs = sXs[cur][lr];
#pragma unroll
        for (int j = 0; j < 8; j++) {
          acc[j] = fq4_blk_finish(acc[j], dv[j], sb[j], dmv[j], xs);
          sb[j] = 0.0f;
        }
      }
    }

    if (st + 1u < n_stages) {
      const int nxt = cur ^ 1;
      const uint32_t ng0 = ((st + 1u) % kStagesPerBlk) * (uint32_t) GSTEP;
#pragma unroll
      for (uint32_t k = 0; k < kNVec; k++) {
        const uint32_t idx = tid + k * kT;
        if (idx < (uint32_t) (16 * KS)) sB[nxt][idx % (uint32_t) KS][idx / (uint32_t) KS] = p_xv[k];
      }
#pragma unroll
      for (uint32_t k = 0; k < kNSx; k++) {
        const uint32_t idx = tid + k * kT;
        if (idx < (uint32_t) (16 * GSTEP)) sSx[nxt][idx % (uint32_t) GSTEP][idx / (uint32_t) GSTEP] = p_sx[k];
      }
      if (ng0 + (uint32_t) GSTEP == kSubPerBlk && tid < 16u) sXs[nxt][tid] = p_xs;
      __syncthreads();
    }
  }
  if (si >= 0 && lr < n_tok) {
    float* yt = ms.y[si] + (uint64_t) lr * ms.ys[si] + ltile * kTile;
#pragma unroll
    for (int j = 0; j < 8; j++) yt[2 * j + hf] = acc[j];
  }
}

template <int SWIZ>
__device__ inline void swizzle_cta(uint32_t& bx, uint32_t& by) {
  if constexpr (SWIZ > 1) {
    const uint32_t gx = gridDim.x, gy = gridDim.y;
    const uint32_t lin = by * gx + bx;
    const uint32_t n_grp = lin / (gx * (uint32_t) SWIZ);
    const uint32_t y0 = n_grp * (uint32_t) SWIZ;
    const uint32_t cur_sz = (gy - y0) < (uint32_t) SWIZ ? (gy - y0) : (uint32_t) SWIZ;
    const uint32_t in_g = lin - y0 * gx;
    bx = in_g / cur_sz;
    by = y0 + (in_g % cur_sz);
  }
}

// Double-buffered VMEM-FIFO-pipelined B-in-LDS WMMA (0-ULP bit-exact, 0 spills, <= 19 KB union LDS):
// bursts GSTEP weight uint4s ahead of next-stage aq prefetch in the VMEM FIFO, pairs rn/rn+1 FMAs for
// v_dual_fmac_f32, and coalesces float4 Y writes through union LDS when a CTA lies within one output slice.
template <bool PACKED, int RN, int GSTEP, int SWIZ>
__global__ __launch_bounds__(256) void fq4_wmma_blds_kernel(MultiSpec ms, uint32_t nb, uint32_t n_tok,
                                                            const int8_t* __restrict__ aq,
                                                            const float* __restrict__ asx,
                                                            const float* __restrict__ axsum) {
  static_assert(RN % 2 == 0, "RN must be even for paired dual-FMA WMMA");
  constexpr int BM = 128;
  constexpr int BN = RN * 16;
  constexpr int KS = GSTEP * 2;
  constexpr uint32_t kStagesPerBlk = kSubPerBlk / (uint32_t) GSTEP;
  constexpr uint32_t kNVec = (uint32_t) (BN * KS) / 256u;
  constexpr uint32_t kNSx = (uint32_t) (BN * GSTEP + 255u) / 256u;
  static_assert((BN * KS) % 256 == 0 && BN <= 256, "BN * KS divisible by 256 and BN <= 256");
  __shared__ union {
    struct {
      int4 sB[2][KS][BN + 1];
      float sSx[2][GSTEP][BN + 1];
      float sXs[2][BN + 1];
    } k;
    float out[16][BM];  // 8 KB: 16 tokens x 128 rows for coalesced float4 global stores
  } sh;

  uint32_t bx = blockIdx.x, by = blockIdx.y;
  swizzle_cta<SWIZ>(bx, by);

  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t hf = lane >> 4, lr = lane & 15u;
  const uint32_t gtile = bx * 8u + wave;
  const uint32_t tok_cta = by * (uint32_t) BN;
  const uint32_t cols = nb * kGroup, ns = nb * kSubPerBlk;
  const bool full_n = tok_cta + (uint32_t) BN <= n_tok;

  using L = fq4::Layout<PACKED>;
  const uint8_t* wp = nullptr;
  uint32_t base = 0u;
  {
    uint32_t ltile_k = 0;
    const int si_k = find_slice(ms, gtile, ltile_k);
    if (si_k >= 0) wp = ms.w[si_k] + ltile_k * L::row_bytes(nb), base = ms.base[si_k];
  }

  const uint32_t n_stages = nb * kStagesPerBlk;
#pragma unroll
  for (uint32_t k = 0; k < kNVec; k++) {
    const uint32_t idx = tid + k * 256u;
    const uint32_t t_cta = idx / (uint32_t) KS, kk = idx % (uint32_t) KS, gt = tok_cta + t_cta;
    sh.k.sB[0][kk][t_cta] =
        (full_n || gt < n_tok) ? *(const int4*) (aq + (uint64_t) gt * cols + kk * 16u) : make_int4(0, 0, 0, 0);
  }
#pragma unroll
  for (uint32_t k = 0; k < kNSx; k++) {
    const uint32_t idx = tid + k * 256u;
    if (idx < (uint32_t) (BN * GSTEP)) {
      const uint32_t t_cta = idx / (uint32_t) GSTEP, gi = idx % (uint32_t) GSTEP, gt = tok_cta + t_cta;
      sh.k.sSx[0][gi][t_cta] = (full_n || gt < n_tok) ? asx[(uint64_t) gt * ns + gi] : 0.0f;
    }
  }
  if constexpr (GSTEP == (int) kSubPerBlk) {
    if (tid < (uint32_t) BN) {
      const uint32_t gt = tok_cta + tid;
      sh.k.sXs[0][tid] = (full_n || gt < n_tok) ? axsum[(uint64_t) gt * nb] : 0.0f;
    }
  }
  __syncthreads();

  gl_f8 acc[RN] = {}, sb[RN] = {};
  for (uint32_t st = 0; st < n_stages; st++) {
    const int cur = (int) (st & 1u);
    const uint32_t b = st / kStagesPerBlk;
    const uint32_t g0 = (st % kStagesPerBlk) * (uint32_t) GSTEP;
    const uint64_t blk_off = L::block(b);
    const bool is_blk_end = (g0 + (uint32_t) GSTEP == kSubPerBlk);

    // 1. Issue THIS stage's weights FIRST (ahead in VMEM FIFO!)
    uint4 ww_all[GSTEP];
    fq4::Scales8 sc = {};
    if (wp) {
      const uint8_t* wbase = wp + blk_off + g0 * 256u + lr * 16u;
#pragma unroll
      for (uint32_t gi = 0; gi < (uint32_t) GSTEP; gi++) ww_all[gi] = *(const uint4*) (wbase + gi * 256u);
      if constexpr (RN > 2) {
        if (is_blk_end) {
          sc = fq4::load8<PACKED>(wp + blk_off, b, hf);
        }
      }
    }

    // 2. THEN issue NEXT stage's aq/asx/axsum prefetch (behind ww_all in FIFO -> overlaps with WMMAs!)
    int4 p_xv[kNVec];
    float p_sx[kNSx];
    float p_xs = 0.0f;
    if (st + 1u < n_stages) {
      const uint32_t nb_ = (st + 1u) / kStagesPerBlk;
      const uint32_t ng0 = ((st + 1u) % kStagesPerBlk) * (uint32_t) GSTEP;
      const uint32_t ncol0 = nb_ * kGroup + ng0 * 32u;
#pragma unroll
      for (uint32_t k = 0; k < kNVec; k++) {
        const uint32_t idx = tid + k * 256u;
        const uint32_t t_cta = idx / (uint32_t) KS, kk = idx % (uint32_t) KS, gt = tok_cta + t_cta;
        p_xv[k] = (full_n || gt < n_tok) ? *(const int4*) (aq + (uint64_t) gt * cols + ncol0 + kk * 16u)
                                         : make_int4(0, 0, 0, 0);
      }
#pragma unroll
      for (uint32_t k = 0; k < kNSx; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * GSTEP)) {
          const uint32_t t_cta = idx / (uint32_t) GSTEP, gi = idx % (uint32_t) GSTEP, gt = tok_cta + t_cta;
          p_sx[k] = (full_n || gt < n_tok) ? asx[(uint64_t) gt * ns + nb_ * kSubPerBlk + ng0 + gi] : 0.0f;
        }
      }
      if (ng0 + (uint32_t) GSTEP == kSubPerBlk && tid < (uint32_t) BN) {
        const uint32_t gt = tok_cta + tid;
        p_xs = (full_n || gt < n_tok) ? axsum[(uint64_t) gt * nb + nb_] : 0.0f;
      }
    }

    if (wp) {
#pragma unroll
      for (uint32_t gi = 0; gi < (uint32_t) GSTEP; gi++) {
        const uint4 ww = ww_all[gi];
        const gl_i4 af0 = {(int) (ww.x & 0x0F0F0F0Fu), (int) ((ww.x >> 4) & 0x0F0F0F0Fu),
                              (int) (ww.y & 0x0F0F0F0Fu), (int) ((ww.y >> 4) & 0x0F0F0F0Fu)};
        const gl_i4 af1 = {(int) (ww.z & 0x0F0F0F0Fu), (int) ((ww.z >> 4) & 0x0F0F0F0Fu),
                              (int) (ww.w & 0x0F0F0F0Fu), (int) ((ww.w >> 4) & 0x0F0F0F0Fu)};
#pragma unroll
        for (int rn = 0; rn < RN; rn += 2) {
          const uint32_t tc0 = (uint32_t) rn * kTile + lr;
          const uint32_t tc1 = (uint32_t) (rn + 1) * kTile + lr;
          const int4 b00 = sh.k.sB[cur][gi * 2u][tc0], b01 = sh.k.sB[cur][gi * 2u + 1u][tc0];
          const int4 b10 = sh.k.sB[cur][gi * 2u][tc1], b11 = sh.k.sB[cur][gi * 2u + 1u][tc1];
          const gl_i4 bf00 = {b00.x, b00.y, b00.z, b00.w}, bf01 = {b01.x, b01.y, b01.z, b01.w};
          const gl_i4 bf10 = {b10.x, b10.y, b10.z, b10.w}, bf11 = {b11.x, b11.y, b11.z, b11.w};
          const float sx0 = sh.k.sSx[cur][gi][tc0], sx1 = sh.k.sSx[cur][gi][tc1];
          gl_i8 id0 = gl_dot_start(), id1 = gl_dot_start();
          id0 = gl_wmma_iu8(af0, bf00, id0);
          id1 = gl_wmma_iu8(af0, bf10, id1);
          id0 = gl_wmma_iu8(af1, bf01, id0);
          id1 = gl_wmma_iu8(af1, bf11, id1);
          float f0[8], f1[8];
#pragma unroll
          for (int j = 0; j < 8; j++) {
            f0[j] = gl_dot_f32(id0[j]);
            f1[j] = gl_dot_f32(id1[j]);
          }
#pragma unroll
          for (int j = 0; j < 8; j++) {
            sb[rn][j] = fmaf(sx0, f0[j], sb[rn][j]);
            sb[rn + 1][j] = fmaf(sx1, f1[j], sb[rn + 1][j]);
          }
        }
      }

      if (is_blk_end) {
        if constexpr (RN == 2) {
          sc = fq4::load8<PACKED>(wp + blk_off, b, hf);
        }
        float dv[8], dmv[8];
        fq4::finish8<PACKED>(sc, base, dv, dmv);
        float xsum_v[RN];
#pragma unroll
        for (int rn = 0; rn < RN; rn++) xsum_v[rn] = sh.k.sXs[cur][(uint32_t) rn * kTile + lr];
#pragma unroll
        for (int j = 0; j < 8; j++) {
#pragma unroll
          for (int rn = 0; rn < RN; rn++) {
            acc[rn][j] = fq4_blk_finish(acc[rn][j], dv[j], sb[rn][j], dmv[j], xsum_v[rn]);
            sb[rn][j] = 0.0f;
          }
        }
      }
    }

    if (st + 1u < n_stages) {
      const int nxt = cur ^ 1;
      const uint32_t ng0 = ((st + 1u) % kStagesPerBlk) * (uint32_t) GSTEP;
#pragma unroll
      for (uint32_t k = 0; k < kNVec; k++) {
        const uint32_t idx = tid + k * 256u;
        sh.k.sB[nxt][idx % (uint32_t) KS][idx / (uint32_t) KS] = p_xv[k];
      }
#pragma unroll
      for (uint32_t k = 0; k < kNSx; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * GSTEP)) sh.k.sSx[nxt][idx % (uint32_t) GSTEP][idx / (uint32_t) GSTEP] = p_sx[k];
      }
      if (ng0 + (uint32_t) GSTEP == kSubPerBlk && tid < (uint32_t) BN) sh.k.sXs[nxt][tid] = p_xs;
      __syncthreads();
    }
  }

  uint32_t ltile = 0;
  const int si = find_slice(ms, gtile, ltile);
  uint32_t ltile0 = 0;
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
        for (int j = 0; j < 8; j++) sh.out[lr][wave * kTile + (uint32_t) (2 * j) + hf] = acc[rn][j];
      }
      __syncthreads();
#pragma unroll
      for (uint32_t k = 0; k < 2u; k++) {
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

// --- Fused gate + up + SwiGLU directly into Fq4Act (0-ULP with fq4_mat(wg) + fq4_mat(wu) + fq4_swiglu_quant) ---

template <bool PACKED, uint32_t NT>
__global__ __launch_bounds__(256) void fq4_gate_up_swiglu_sudot4(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, uint32_t bg, uint32_t bu, uint32_t in_nb,
    uint32_t out_nb,
    const int8_t* __restrict__ iaq, const float* __restrict__ iasx, const float* __restrict__ iaxsum,
    int8_t* __restrict__ oaq, float* __restrict__ oasx, float* __restrict__ oaxsum) {
  __shared__ float sw_lds[NT][256];
  __shared__ float lds_sum[kSubPerBlk];
  const uint32_t ob = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t r = lane & 15u, hf = lane >> 4;
  const uint32_t in_cols = in_nb * kGroup, in_ns = in_nb * kSubPerBlk;
  const uint32_t out_cols = out_nb * kGroup, out_ns = out_nb * kSubPerBlk;

  using L = fq4::Layout<PACKED>;
  for (uint32_t sub = 0; sub < 2u; sub++) {
    const uint32_t tile_in_grp = wave * 2u + sub;
    const uint32_t gtile = ob * 16u + tile_in_grp;
    const uint8_t* wgp = wg + gtile * L::row_bytes(in_nb);
    const uint8_t* wup = wu + gtile * L::row_bytes(in_nb);
    float ag[NT] = {}, au[NT] = {};
    for (uint32_t b = 0; b < in_nb; b++) {
      const uint64_t blk_off = L::block(b);
      float sbg[NT] = {}, sbu[NT] = {};
#pragma unroll
      for (uint32_t g = 0; g < kSubPerBlk; g++) {
        const uint32_t ks = g * 2u + hf;
        const uint2 wg2 = *(const uint2*) (wgp + blk_off + g * 256u + r * 16u + hf * 8u);
        const uint2 wu2 = *(const uint2*) (wup + blk_off + g * 256u + r * 16u + hf * 8u);
        const int g0 = (int) (wg2.x & 0x0F0F0F0Fu), g1 = (int) ((wg2.x >> 4) & 0x0F0F0F0Fu);
        const int g2 = (int) (wg2.y & 0x0F0F0F0Fu), g3 = (int) ((wg2.y >> 4) & 0x0F0F0F0Fu);
        const int u0 = (int) (wu2.x & 0x0F0F0F0Fu), u1 = (int) ((wu2.x >> 4) & 0x0F0F0F0Fu);
        const int u2 = (int) (wu2.y & 0x0F0F0F0Fu), u3 = (int) ((wu2.y >> 4) & 0x0F0F0F0Fu);
        const uint32_t col_off = b * kGroup + ks * 16u;
#pragma unroll
        for (uint32_t t = 0; t < NT; t++) {
          const int4 xv = *(const int4*) (iaq + (uint64_t) t * in_cols + col_off);
          int dg = 0, du = 0;
          dg = gl_sudot4(g0, xv.x, dg), dg = gl_sudot4(g1, xv.y, dg);
          dg = gl_sudot4(g2, xv.z, dg), dg = gl_sudot4(g3, xv.w, dg);
          du = gl_sudot4(u0, xv.x, du), du = gl_sudot4(u1, xv.y, du);
          du = gl_sudot4(u2, xv.z, du), du = gl_sudot4(u3, xv.w, du);
          const int32_t tg = dg + gl_shfl_xor(dg, 16, 32);
          const int32_t tu = du + gl_shfl_xor(du, 16, 32);
          if (hf == 0u) {
            const float sx = iasx[(uint64_t) t * in_ns + b * kSubPerBlk + g];
            sbg[t] = fq4_sub_accum(sbg[t], sx, tg);
            sbu[t] = fq4_sub_accum(sbu[t], sx, tu);
          }
        }
      }
      if (hf == 0u) {
        const fq4::Scale sg = fq4::finish1<PACKED>(fq4::load1<PACKED>(wgp + blk_off, b, r), bg);
        const fq4::Scale su = fq4::finish1<PACKED>(fq4::load1<PACKED>(wup + blk_off, b, r), bu);
#pragma unroll
        for (uint32_t t = 0; t < NT; t++) {
          const float xsum = iaxsum[(uint64_t) t * in_nb + b];
          ag[t] = fq4_blk_finish(ag[t], sg.d, sbg[t], sg.dm, xsum);
          au[t] = fq4_blk_finish(au[t], su.d, sbu[t], su.dm, xsum);
        }
      }
    }
    if (hf == 0u) {
      const uint32_t row = tile_in_grp * kTile + r;
#pragma unroll
      for (uint32_t t = 0; t < NT; t++) sw_lds[t][row] = silu_f(ag[t]) * au[t];
    }
  }
  __syncthreads();
  for (uint32_t t = 0; t < NT; t++) {
    quant_group256_gs32(sw_lds[t][tid], tid, lds_sum, oaq + (uint64_t) t * out_cols + (uint64_t) ob * kGroup,
                        oasx + (uint64_t) t * out_ns + (uint64_t) ob * kSubPerBlk, oaxsum + (uint64_t) t * out_nb + ob);
    __syncthreads();
  }
}

// Fused gate+up+SwiGLU WMMA with full-block B-in-LDS (8g, 1 barrier/block, <=10 KB LDS) and register-local exact gs=32
// quantization (eliminates 32 KB sw_lds, ~2x faster prefill & ~1.6x faster S=4/8 verify, 0-ULP bit-exact).
template <bool PACKED, int RN, int SWIZ>
__global__ __launch_bounds__(256) void fq4_gate_up_swiglu_wmma(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, uint32_t bg, uint32_t bu, uint32_t in_nb,
    uint32_t out_nb, uint32_t n_tok,
    const int8_t* __restrict__ iaq, const float* __restrict__ iasx, const float* __restrict__ iaxsum,
    int8_t* __restrict__ oaq, float* __restrict__ oasx, float* __restrict__ oaxsum) {
  constexpr int BN = RN * 16;
  __shared__ int4 sB[16][BN];
  __shared__ float sSx[kSubPerBlk][BN];
  __shared__ float sSum[BN][kSubPerBlk];

  uint32_t bx = blockIdx.x, by = blockIdx.y;
  swizzle_cta<SWIZ>(bx, by);

  const uint32_t ob = bx, c0 = by * (uint32_t) BN;
  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t hf = lane >> 4, lr = lane & 15u;
  const uint32_t in_cols = in_nb * kGroup, in_ns = in_nb * kSubPerBlk;
  const uint32_t out_cols = out_nb * kGroup, out_ns = out_nb * kSubPerBlk;

  uint32_t tok_id[RN];
  bool tok_ok[RN];
#pragma unroll
  for (int rn = 0; rn < RN; rn++) {
    tok_id[rn] = c0 + (uint32_t) rn * kTile + lr;
    tok_ok[rn] = tok_id[rn] < n_tok;
  }

  using L = fq4::Layout<PACKED>;
  float sw0[RN][8], sw1[RN][8];
  for (uint32_t sub = 0; sub < 2u; sub++) {
    const uint32_t gtile = ob * 16u + wave * 2u + sub;
    const uint8_t* wgp = wg + gtile * L::row_bytes(in_nb);
    const uint8_t* wup = wu + gtile * L::row_bytes(in_nb);
    gl_f8 ag[RN] = {}, au[RN] = {};
    for (uint32_t b = 0; b < in_nb; b++) {
      const uint64_t blk_off = L::block(b);
      const uint32_t col0 = b * kGroup;
      for (uint32_t idx = tid; idx < (uint32_t) (BN * 16); idx += 256u) {
        const uint32_t t_cta = idx >> 4, kk = idx & 15u;
        const uint32_t gt = c0 + t_cta;
        sB[kk][t_cta] =
            gt < n_tok ? *(const int4*) (iaq + (uint64_t) gt * in_cols + col0 + kk * 16u) : make_int4(0, 0, 0, 0);
      }
      for (uint32_t idx = tid; idx < (uint32_t) (BN * kSubPerBlk); idx += 256u) {
        const uint32_t t_cta = idx >> 3, gi = idx & 7u;
        const uint32_t gt = c0 + t_cta;
        sSx[gi][t_cta] = gt < n_tok ? iasx[(uint64_t) gt * in_ns + b * kSubPerBlk + gi] : 0.0f;
      }
      __syncthreads();

      gl_f8 sbg[RN] = {}, sbu[RN] = {};
#pragma unroll 1
      for (uint32_t g = 0; g < kSubPerBlk; g++) {
        const uint4 wgw = *(const uint4*) (wgp + blk_off + g * 256u + lr * 16u);
        const uint4 wuw = *(const uint4*) (wup + blk_off + g * 256u + lr * 16u);
        const gl_i4 afg0 = {(int) (wgw.x & 0x0F0F0F0Fu), (int) ((wgw.x >> 4) & 0x0F0F0F0Fu),
                               (int) (wgw.y & 0x0F0F0F0Fu), (int) ((wgw.y >> 4) & 0x0F0F0F0Fu)};
        const gl_i4 afg1 = {(int) (wgw.z & 0x0F0F0F0Fu), (int) ((wgw.z >> 4) & 0x0F0F0F0Fu),
                               (int) (wgw.w & 0x0F0F0F0Fu), (int) ((wgw.w >> 4) & 0x0F0F0F0Fu)};
        const gl_i4 afu0 = {(int) (wuw.x & 0x0F0F0F0Fu), (int) ((wuw.x >> 4) & 0x0F0F0F0Fu),
                               (int) (wuw.y & 0x0F0F0F0Fu), (int) ((wuw.y >> 4) & 0x0F0F0F0Fu)};
        const gl_i4 afu1 = {(int) (wuw.z & 0x0F0F0F0Fu), (int) ((wuw.z >> 4) & 0x0F0F0F0Fu),
                               (int) (wuw.w & 0x0F0F0F0Fu), (int) ((wuw.w >> 4) & 0x0F0F0F0Fu)};
#pragma unroll
        for (int rn = 0; rn < RN; rn++) {
          const uint32_t tc = (uint32_t) rn * kTile + lr;
          const int4 b0 = sB[g * 2u][tc], b1 = sB[g * 2u + 1u][tc];
          const gl_i4 bf0 = {b0.x, b0.y, b0.z, b0.w}, bf1 = {b1.x, b1.y, b1.z, b1.w};
          const float sx = sSx[g][tc];
          gl_i8 ig = gl_dot_start(), iu = gl_dot_start();
          ig = gl_wmma_iu8(afg0, bf0, ig);
          ig = gl_wmma_iu8(afg1, bf1, ig);
          iu = gl_wmma_iu8(afu0, bf0, iu);
          iu = gl_wmma_iu8(afu1, bf1, iu);
#pragma unroll
          for (int j = 0; j < 8; j++) {
            sbg[rn][j] = fmaf(sx, gl_dot_f32(ig[j]), sbg[rn][j]);
            sbu[rn][j] = fmaf(sx, gl_dot_f32(iu[j]), sbu[rn][j]);
          }
        }
      }
      __syncthreads();
      float dgv[8], dmgv[8], duv[8], dmuv[8];
      fq4::finish8<PACKED>(fq4::load8<PACKED>(wgp + blk_off, b, hf), bg, dgv, dmgv);
      fq4::finish8<PACKED>(fq4::load8<PACKED>(wup + blk_off, b, hf), bu, duv, dmuv);
      float xsum_v[RN];
#pragma unroll
      for (int rn = 0; rn < RN; rn++) xsum_v[rn] = tok_ok[rn] ? iaxsum[(uint64_t) tok_id[rn] * in_nb + b] : 0.0f;
#pragma unroll
      for (int j = 0; j < 8; j++) {
#pragma unroll
        for (int rn = 0; rn < RN; rn++) {
          ag[rn][j] = fq4_blk_finish(ag[rn][j], dgv[j], sbg[rn][j], dmgv[j], xsum_v[rn]);
          au[rn][j] = fq4_blk_finish(au[rn][j], duv[j], sbu[rn][j], dmuv[j], xsum_v[rn]);
        }
      }
    }
#pragma unroll
    for (int rn = 0; rn < RN; rn++) {
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const float v = tok_ok[rn] ? silu_f(ag[rn][j]) * au[rn][j] : 0.0f;
        if (sub == 0u)
          sw0[rn][j] = v;
        else
          sw1[rn][j] = v;
      }
    }
  }

#pragma unroll
  for (int rn = 0; rn < RN; rn++) {
    float am = 0.0f;
    uint32_t nan_f = 0u;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      nan_f |= (uint32_t) (isnan(sw0[rn][j]) || isnan(sw1[rn][j]));
      am = fmaxf(am, fabsf(sw0[rn][j]));
      am = fmaxf(am, fabsf(sw1[rn][j]));
    }
    const bool has_nan = (nan_f | gl_shfl_xor_u32(nan_f, 16)) != 0u;
    am = fmaxf(am, gl_other_half(am));
    float sx = am > 0.0f ? am / 127.0f : 0.0f;
    const float inv_raw = am > 0.0f ? 127.0f / am : 0.0f;
    const bool sub_ovf = !isfinite(inv_raw);
    if (sub_ovf) sx = 0.0f;
    const float inv = (has_nan || sub_ovf) ? 0.0f : inv_raw;
    if (has_nan) sx = __builtin_nanf("");
    int8_t* qdst = tok_ok[rn] ? (oaq + (uint64_t) tok_id[rn] * out_cols + (uint64_t) ob * kGroup + wave * 32u) : nullptr;
    int qsum_half = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      int q0 = inv > 0.0f ? (isfinite(sw0[rn][j]) ? (int) rintf(sw0[rn][j] * inv) : (sw0[rn][j] > 0.0f ? 127 : -127)) : 0;
      if (q0 > 127) q0 = 127;
      if (q0 < -127) q0 = -127;
      int q1 = inv > 0.0f ? (isfinite(sw1[rn][j]) ? (int) rintf(sw1[rn][j] * inv) : (sw1[rn][j] > 0.0f ? 127 : -127)) : 0;
      if (q1 > 127) q1 = 127;
      if (q1 < -127) q1 = -127;
      qsum_half += q0 + q1;
      if (qdst) {
        qdst[2 * j + hf] = (int8_t) q0;
        qdst[16 + 2 * j + hf] = (int8_t) q1;
      }
    }
    const int qsum = qsum_half + (int) gl_shfl_xor_u32((uint32_t) qsum_half, 16);
    const float wsum = sx * (float) qsum;
    if (tok_ok[rn] && hf == 0u) {
      oasx[(uint64_t) tok_id[rn] * out_ns + (uint64_t) ob * kSubPerBlk + wave] = sx;
      sSum[(uint32_t) rn * kTile + lr][wave] = wsum;
    }
  }
  __syncthreads();
  const uint32_t nt_all = n_tok - c0 < (uint32_t) BN ? (n_tok - c0) : (uint32_t) BN;
  if (tid < nt_all) {
    float s = sSum[tid][0];
#pragma unroll
    for (uint32_t w = 1u; w < kSubPerBlk; w++) s = __fadd_rn(s, sSum[tid][w]);
    oaxsum[(uint64_t) (c0 + tid) * out_nb + ob] = s;
  }
}

// 1-pass Split-Wave Gate+Up+SwiGLU (waves 0..3 gate, waves 4..7 up, 64 output rows/CTA, double-buffered FIFO sB,
// <= 19 KB union LDS, 0 spills, coalesced uint4 epilogue, 0-ULP bit-exact): writes per-32-row wsum to oaxsum_part,
// reduced in exact order 0..7 by sum8_xsum_kernel into oaxsum.
template <bool PACKED, int RN, int GSTEP, int SWIZ>
__global__ __launch_bounds__(256) void fq4_gate_up_swiglu_split(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, uint32_t bg, uint32_t bu, uint32_t in_nb,
    uint32_t out_nb, uint32_t n_tok,
    const int8_t* __restrict__ iaq, const float* __restrict__ iasx, const float* __restrict__ iaxsum,
    int8_t* __restrict__ oaq, float* __restrict__ oasx, float* __restrict__ oaxsum_part) {
  static_assert(RN == 1 || RN % 2 == 0, "one tile of tokens, or pairs for dual-FMA WMMA");
  constexpr int BN = RN * 16;
  constexpr int KS = GSTEP * 2;
  constexpr uint32_t kStagesPerBlk = kSubPerBlk / (uint32_t) GSTEP;
  constexpr uint32_t kNVec = (uint32_t) (BN * KS + 255) / 256u;
  constexpr uint32_t kNSx = (uint32_t) (BN * GSTEP + 255) / 256u;
  static_assert(BN <= 256, "BN <= 256");
  __shared__ union {
    struct {
      int4 sB[2][KS][BN + 1];
      float sSx[2][GSTEP][BN + 1];
      float sXs[2][BN + 1];
    } k;
    struct {
      float up[4][32][8];
      float sw_odd[2][32][8];
    } e;
  } sh;

  uint32_t bx = blockIdx.x, by = blockIdx.y;
  swizzle_cta<SWIZ>(bx, by);
  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t hf = lane >> 4, lr = lane & 15u;
  const uint32_t is_up = wave >> 2, local_w = wave & 3u;
  const uint32_t gtile = bx * 4u + local_w;
  const uint32_t tok_cta = by * (uint32_t) BN;
  const uint32_t in_cols = in_nb * kGroup, in_ns = in_nb * kSubPerBlk;
  const uint32_t out_cols = out_nb * kGroup, out_ns = out_nb * kSubPerBlk;
  const bool full_n = tok_cta + (uint32_t) BN <= n_tok;
  using L = fq4::Layout<PACKED>;
  const uint8_t* wp = (is_up ? wu : wg) + gtile * L::row_bytes(in_nb);
  const uint32_t base = is_up ? bu : bg;

  const uint32_t n_stages = in_nb * kStagesPerBlk;
#pragma unroll
  for (uint32_t k = 0; k < kNVec; k++) {
    const uint32_t idx = tid + k * 256u;
    if (idx >= (uint32_t) (BN * KS)) break;
    const uint32_t t_cta = idx / (uint32_t) KS, kk = idx % (uint32_t) KS, gt = tok_cta + t_cta;
    sh.k.sB[0][kk][t_cta] =
        (full_n || gt < n_tok) ? *(const int4*) (iaq + (uint64_t) gt * in_cols + kk * 16u) : make_int4(0, 0, 0, 0);
  }
#pragma unroll
  for (uint32_t k = 0; k < kNSx; k++) {
    const uint32_t idx = tid + k * 256u;
    if (idx < (uint32_t) (BN * GSTEP)) {
      const uint32_t t_cta = idx / (uint32_t) GSTEP, gi = idx % (uint32_t) GSTEP, gt = tok_cta + t_cta;
      sh.k.sSx[0][gi][t_cta] = (full_n || gt < n_tok) ? iasx[(uint64_t) gt * in_ns + gi] : 0.0f;
    }
  }
  if constexpr (GSTEP == (int) kSubPerBlk) {
    if (tid < (uint32_t) BN) {
      const uint32_t gt = tok_cta + tid;
      sh.k.sXs[0][tid] = (full_n || gt < n_tok) ? iaxsum[(uint64_t) gt * in_nb] : 0.0f;
    }
  }
  __syncthreads();

  gl_f8 acc[RN] = {}, sb[RN] = {};
  for (uint32_t st = 0; st < n_stages; st++) {
    const int cur = (int) (st & 1u);
    const uint32_t b = st / kStagesPerBlk;
    const uint32_t g0 = (st % kStagesPerBlk) * (uint32_t) GSTEP;
    const uint64_t blk_off = L::block(b);
    const bool is_blk_end = (g0 + (uint32_t) GSTEP == kSubPerBlk);

    uint4 ww_all[GSTEP];
    fq4::Scales8 sc = {};
    const uint8_t* wbase = wp + blk_off + g0 * 256u + lr * 16u;
#pragma unroll
    for (uint32_t gi = 0; gi < (uint32_t) GSTEP; gi++) ww_all[gi] = *(const uint4*) (wbase + gi * 256u);
    if constexpr (RN != 2) {
      if (is_blk_end) {
        sc = fq4::load8<PACKED>(wp + blk_off, b, hf);
      }
    }

    int4 p_xv[kNVec];
    float p_sx[kNSx];
    float p_xs = 0.0f;
    if (st + 1u < n_stages) {
      const uint32_t nb_ = (st + 1u) / kStagesPerBlk;
      const uint32_t ng0 = ((st + 1u) % kStagesPerBlk) * (uint32_t) GSTEP;
      const uint32_t ncol0 = nb_ * kGroup + ng0 * 32u;
#pragma unroll
      for (uint32_t k = 0; k < kNVec; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx >= (uint32_t) (BN * KS)) break;
        const uint32_t t_cta = idx / (uint32_t) KS, kk = idx % (uint32_t) KS, gt = tok_cta + t_cta;
        p_xv[k] = (full_n || gt < n_tok) ? *(const int4*) (iaq + (uint64_t) gt * in_cols + ncol0 + kk * 16u)
                                         : make_int4(0, 0, 0, 0);
      }
#pragma unroll
      for (uint32_t k = 0; k < kNSx; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * GSTEP)) {
          const uint32_t t_cta = idx / (uint32_t) GSTEP, gi = idx % (uint32_t) GSTEP, gt = tok_cta + t_cta;
          p_sx[k] = (full_n || gt < n_tok) ? iasx[(uint64_t) gt * in_ns + nb_ * kSubPerBlk + ng0 + gi] : 0.0f;
        }
      }
      if (ng0 + (uint32_t) GSTEP == kSubPerBlk && tid < (uint32_t) BN) {
        const uint32_t gt = tok_cta + tid;
        p_xs = (full_n || gt < n_tok) ? iaxsum[(uint64_t) gt * in_nb + nb_] : 0.0f;
      }
    }

#pragma unroll
    for (uint32_t gi = 0; gi < (uint32_t) GSTEP; gi++) {
      const uint4 ww = ww_all[gi];
      const gl_i4 af0 = {(int) (ww.x & 0x0F0F0F0Fu), (int) ((ww.x >> 4) & 0x0F0F0F0Fu),
                            (int) (ww.y & 0x0F0F0F0Fu), (int) ((ww.y >> 4) & 0x0F0F0F0Fu)};
      const gl_i4 af1 = {(int) (ww.z & 0x0F0F0F0Fu), (int) ((ww.z >> 4) & 0x0F0F0F0Fu),
                            (int) (ww.w & 0x0F0F0F0Fu), (int) ((ww.w >> 4) & 0x0F0F0F0Fu)};
      if constexpr (RN == 1) {
        const int4 b0 = sh.k.sB[cur][gi * 2u][lr], b1 = sh.k.sB[cur][gi * 2u + 1u][lr];
        const float sx = sh.k.sSx[cur][gi][lr];
        gl_i8 id = gl_dot_start();
        id = gl_wmma_iu8(af0, gl_i4{b0.x, b0.y, b0.z, b0.w}, id);
        id = gl_wmma_iu8(af1, gl_i4{b1.x, b1.y, b1.z, b1.w}, id);
#pragma unroll
        for (int j = 0; j < 8; j++) sb[0][j] = fmaf(sx, gl_dot_f32(id[j]), sb[0][j]);
        continue;
      }
#pragma unroll
      for (int rn = 0; rn + 1 < RN; rn += 2) {
        const uint32_t tc0 = (uint32_t) rn * kTile + lr;
        const uint32_t tc1 = (uint32_t) (rn + 1) * kTile + lr;
        const int4 b00 = sh.k.sB[cur][gi * 2u][tc0], b01 = sh.k.sB[cur][gi * 2u + 1u][tc0];
        const int4 b10 = sh.k.sB[cur][gi * 2u][tc1], b11 = sh.k.sB[cur][gi * 2u + 1u][tc1];
        const gl_i4 bf00 = {b00.x, b00.y, b00.z, b00.w}, bf01 = {b01.x, b01.y, b01.z, b01.w};
        const gl_i4 bf10 = {b10.x, b10.y, b10.z, b10.w}, bf11 = {b11.x, b11.y, b11.z, b11.w};
        const float sx0 = sh.k.sSx[cur][gi][tc0], sx1 = sh.k.sSx[cur][gi][tc1];
        gl_i8 id0 = gl_dot_start(), id1 = gl_dot_start();
        id0 = gl_wmma_iu8(af0, bf00, id0);
        id1 = gl_wmma_iu8(af0, bf10, id1);
        id0 = gl_wmma_iu8(af1, bf01, id0);
        id1 = gl_wmma_iu8(af1, bf11, id1);
        float f0[8], f1[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
          f0[j] = gl_dot_f32(id0[j]);
          f1[j] = gl_dot_f32(id1[j]);
        }
#pragma unroll
        for (int j = 0; j < 8; j++) {
          sb[rn][j] = fmaf(sx0, f0[j], sb[rn][j]);
          sb[rn + 1][j] = fmaf(sx1, f1[j], sb[rn + 1][j]);
        }
      }
    }

    if (is_blk_end) {
      if constexpr (RN == 2) {
        sc = fq4::load8<PACKED>(wp + blk_off, b, hf);
      }
      float dv[8], dmv[8];
      fq4::finish8<PACKED>(sc, base, dv, dmv);
      float xsum_v[RN];
#pragma unroll
      for (int rn = 0; rn < RN; rn++) xsum_v[rn] = sh.k.sXs[cur][(uint32_t) rn * kTile + lr];
#pragma unroll
      for (int j = 0; j < 8; j++) {
#pragma unroll
        for (int rn = 0; rn < RN; rn++) {
          acc[rn][j] = fq4_blk_finish(acc[rn][j], dv[j], sb[rn][j], dmv[j], xsum_v[rn]);
          sb[rn][j] = 0.0f;
        }
      }
    }

    if (st + 1u < n_stages) {
      const int nxt = cur ^ 1;
      const uint32_t ng0 = ((st + 1u) % kStagesPerBlk) * (uint32_t) GSTEP;
#pragma unroll
      for (uint32_t k = 0; k < kNVec; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx >= (uint32_t) (BN * KS)) break;
        sh.k.sB[nxt][idx % (uint32_t) KS][idx / (uint32_t) KS] = p_xv[k];
      }
#pragma unroll
      for (uint32_t k = 0; k < kNSx; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * GSTEP)) sh.k.sSx[nxt][idx % (uint32_t) GSTEP][idx / (uint32_t) GSTEP] = p_sx[k];
      }
      if (ng0 + (uint32_t) GSTEP == kSubPerBlk && tid < (uint32_t) BN) sh.k.sXs[nxt][tid] = p_xs;
      __syncthreads();
    }
  }

  __syncthreads();
#pragma unroll 1
  for (int rn = 0; rn < RN; rn++) {
    const uint32_t gt = tok_cta + (uint32_t) rn * kTile + lr;
    if (is_up) {
#pragma unroll
      for (int j = 0; j < 8; j++) sh.e.up[local_w][lane][j] = acc[rn][j];
    }
    __syncthreads();
    float sw[8];
    if (!is_up) {
#pragma unroll
      for (int j = 0; j < 8; j++) sw[j] = silu_f(acc[rn][j]) * sh.e.up[local_w][lane][j];
      if (local_w & 1u) {
#pragma unroll
        for (int j = 0; j < 8; j++) sh.e.sw_odd[local_w >> 1][lane][j] = sw[j];
      }
    }
    __syncthreads();
    if (!is_up && !(local_w & 1u)) {
      const uint32_t pair = local_w >> 1;
      float sw1[8];
      float am = 0.0f;
      uint32_t nan_f = 0u;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        sw1[j] = sh.e.sw_odd[pair][lane][j];
        nan_f |= (uint32_t) (isnan(sw[j]) || isnan(sw1[j]));
        am = fmaxf(am, fabsf(sw[j]));
        am = fmaxf(am, fabsf(sw1[j]));
      }
      const bool has_nan = (nan_f | gl_shfl_xor_u32(nan_f, 16)) != 0u;
      am = fmaxf(am, gl_other_half(am));
      float sx = am > 0.0f ? am / 127.0f : 0.0f;
      const float inv_raw = am > 0.0f ? 127.0f / am : 0.0f;
      const bool sub_ovf = !isfinite(inv_raw);
      if (sub_ovf) sx = 0.0f;
      const float inv = (has_nan || sub_ovf) ? 0.0f : inv_raw;
      if (has_nan) sx = __builtin_nanf("");
      const uint32_t sub_idx = bx * 2u + pair;
      const bool row_ok = full_n || gt < n_tok;
      int8_t* qdst = row_ok ? (oaq + (uint64_t) gt * out_cols + (uint64_t) sub_idx * 32u) : nullptr;
      int qsum_half = 0;
      uint32_t p0_lo = 0u, p0_hi = 0u, p1_lo = 0u, p1_hi = 0u;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        int q0 = inv > 0.0f ? (isfinite(sw[j]) ? (int) rintf(sw[j] * inv) : (sw[j] > 0.0f ? 127 : -127)) : 0;
        if (q0 > 127) q0 = 127;
        if (q0 < -127) q0 = -127;
        int q1 = inv > 0.0f ? (isfinite(sw1[j]) ? (int) rintf(sw1[j] * inv) : (sw1[j] > 0.0f ? 127 : -127)) : 0;
        if (q1 > 127) q1 = 127;
        if (q1 < -127) q1 = -127;
        qsum_half += q0 + q1;
        const uint32_t b0 = (uint32_t) (uint8_t) (int8_t) q0, b1 = (uint32_t) (uint8_t) (int8_t) q1;
        if (j < 4) {
          p0_lo |= b0 << (j * 8);
          p1_lo |= b1 << (j * 8);
        } else {
          p0_hi |= b0 << ((j - 4) * 8);
          p1_hi |= b1 << ((j - 4) * 8);
        }
      }
      const uint32_t peer_lo = gl_shfl_xor_u32(hf ? p0_lo : p1_lo, 16);
      const uint32_t peer_hi = gl_shfl_xor_u32(hf ? p0_hi : p1_hi, 16);
      if (qdst) {
        const uint32_t ev_lo = hf ? peer_lo : p0_lo, od_lo = hf ? p1_lo : peer_lo;
        const uint32_t ev_hi = hf ? peer_hi : p0_hi, od_hi = hf ? p1_hi : peer_hi;
        *(uint4*) (qdst + hf * 16u) =
            make_uint4(gl_perm(od_lo, ev_lo, 0x05010400u), gl_perm(od_lo, ev_lo, 0x07030602u),
                       gl_perm(od_hi, ev_hi, 0x05010400u), gl_perm(od_hi, ev_hi, 0x07030602u));
      }
      const int qsum = qsum_half + (int) gl_shfl_xor_u32((uint32_t) qsum_half, 16);
      const float wsum = sx * (float) qsum;
      if (row_ok && hf == 0u) {
        oasx[(uint64_t) gt * out_ns + sub_idx] = sx;
        oaxsum_part[(uint64_t) gt * out_ns + sub_idx] = wsum;
      }
    }
    __syncthreads();
  }
}

__global__ __launch_bounds__(256) void sum8_xsum_kernel(const float* __restrict__ part, uint64_t tot,
                                                        float* __restrict__ out) {
  const uint64_t idx = (uint64_t) blockIdx.x * 256u + threadIdx.x;
  if (idx >= tot) return;
  const float* p = part + idx * 8u;
  float s = p[0];
#pragma unroll
  for (int i = 1; i < 8; i++) s = __fadd_rn(s, p[i]);
  out[idx] = s;
}

// --- Muse-Glimmer QK-RMSNorm + normal RoPE (adjacent pairs) + Hybrid KV store (F16 / Q8_0 / Q4_1) ---

struct MgInvFreq {
  float f[kHalf];
};

static inline MgInvFreq mg_inv_freq(float base) {
  thread_local uint32_t cached_bits = 0;
  thread_local bool has_cache = false;
  thread_local MgInvFreq cached{};
  uint32_t bits = 0;
  __builtin_memcpy(&bits, &base, sizeof bits);
  if (!has_cache || cached_bits != bits) {
    for (uint32_t i = 0; i < kHalf; i++) cached.f[i] = (float) (1.0 / std::pow((double) base, 2.0 * i / (double) kHead));
    cached_bits = bits;
    has_cache = true;
  }
  return cached;
}

constexpr uint32_t kKvRunsMax = 16;
struct MgKvRunBatch {
  MgKvRun r[kKvRunsMax];
};

__device__ inline float head_rms_inv64(float x0, float x1, float eps, float* lds) {
  const uint32_t d = threadIdx.x;
  float ss = x0 * x0 + x1 * x1;
  if (d >= 32u) lds[d - 32u] = ss;
  __syncthreads();
  if (d < 32u) {
    ss += lds[d];
    ss += gl_shfl_down(ss, 16, 32);
    ss += gl_shfl_down(ss, 8, 32);
    ss += gl_shfl_down(ss, 4, 32);
    ss += gl_shfl_down(ss, 2, 32);
    ss += gl_shfl_down(ss, 1, 32);
    if (d == 0u) lds[0] = 1.0f / sqrtf(ss / (float) kHead + eps);
  }
  __syncthreads();
  const float r = lds[0];
  __syncthreads();
  return r;
}

__device__ inline uint64_t kv_dst_row(int32_t pos, bool is_swa, uint32_t ring_slots, const int32_t* pages,
                                      uint32_t page_shift) {
  const uint32_t p = (uint32_t) pos;
  if (is_swa) return (uint64_t) (p % ring_slots);
  if (!pages) return (uint64_t) p;
  const uint32_t pg = p >> page_shift;
  const uint32_t off = p & ((1u << page_shift) - 1u);
  return ((uint64_t) (uint32_t) pages[pg] << page_shift) + off;
}

// Shared 32-lane wave quantizer for one 32-element KV block (Q8_0 or Q4_1): NaN-propagating, subnormal/overflow safe.
__device__ inline void store_kv_blk_wave(float v, void* cache, uint64_t dst_row, uint32_t kv_heads, uint32_t kvh,
                                         uint32_t kv_fmt, uint32_t blk, uint32_t lane) {
  const bool any_nan = gl_ballot(isnan(v)) != 0u;
  if (kv_fmt == ATTN_ROWS_Q8_0) {
    uint8_t* bp = (uint8_t*) cache + ((dst_row * kv_heads + kvh) * 4u + blk) * QTYPE_Q8_0_BYTES;
    if (any_nan) {
      if (lane == 0u) *(gl_f16*) bp = (gl_f16) NAN;
      bp[2u + lane] = 0u;
      return;
    }
    float am = fabsf(v);
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, gl_shfl_xor(am, o, 32));
    float sc = am / 127.0f;
    const float inv_raw = sc > 0.0f ? 1.0f / sc : 0.0f;
    const bool sub_ovf = !isfinite(inv_raw);
    if (sub_ovf) sc = 0.0f;
    const float inv = sub_ovf ? 0.0f : inv_raw;
    int qi = inv > 0.0f ? (isfinite(v) ? (int) rintf(v * inv) : (v > 0.0f ? 127 : -127)) : 0;
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    gl_keep(sc);
    if (lane == 0u) *(gl_f16*) bp = (gl_f16) sc;
    bp[2u + lane] = (uint8_t) (int8_t) qi;
  } else if (kv_fmt == ATTN_ROWS_Q4_1) {
    uint8_t* bp = (uint8_t*) cache + ((dst_row * kv_heads + kvh) * 4u + blk) * QTYPE_Q4_1_BYTES;
    if (any_nan) {
      if (lane == 0u) {
        *(gl_f16*) (bp + 0u) = (gl_f16) NAN;
        *(gl_f16*) (bp + 2u) = (gl_f16) NAN;
      }
      if (lane < 16u) bp[4u + lane] = 0u;
      return;
    }
    float mn = v, mx = v;
    for (int o = 16; o > 0; o >>= 1) {
      mn = fminf(mn, gl_shfl_xor(mn, o, 32));
      mx = fmaxf(mx, gl_shfl_xor(mx, o, 32));
    }
    float sc = (mx - mn) / 15.0f;
    const float inv_raw = sc > 0.0f ? 1.0f / sc : 0.0f;
    const bool sub_ovf = !isfinite(inv_raw);
    if (sub_ovf) sc = 0.0f;
    const float inv = sub_ovf ? 0.0f : inv_raw;
    int qi = 0;
    if (inv > 0.0f && isfinite(sc)) {
      const float qv = (v - mn) * inv + 0.5f;
      qi = isfinite(qv) ? (int) floorf(qv) : (v >= mx ? 15 : 0);
      if (qi < 0) qi = 0;
      if (qi > 15) qi = 15;
    } else if (!isfinite(sc)) {
      qi = v > 0.0f ? 15 : 0;
    }
    const int hi = gl_shfl_down(qi, 16, 32);
    gl_keep(sc);
    gl_keep(mn);
    if (lane == 0u) {
      *(gl_f16*) (bp + 0u) = (gl_f16) sc;
      *(gl_f16*) (bp + 2u) = (gl_f16) mn;
    }
    if (lane < 16u) bp[4u + lane] = (uint8_t) ((qi & 0x0F) | ((hi & 0x0F) << 4));
  }
}

// Store 128 floats into KV row: TwoWaves=true for 64-thread CTA (2 waves x 2 blocks), false for 32-lane single wave.
template <bool TwoWaves>
__device__ inline void store_kv_head_impl(const float* src128, void* cache, uint64_t dst_row, uint32_t kv_heads,
                                          uint32_t kvh, uint32_t kv_fmt, uint32_t tid) {
  if (kv_fmt == ATTN_ROWS_F16) {
    gl_f16* out = (gl_f16*) cache + (dst_row * kv_heads + kvh) * kHead;
    if constexpr (TwoWaves) {
      out[2 * tid] = (gl_f16) src128[2 * tid];
      out[2 * tid + 1] = (gl_f16) src128[2 * tid + 1];
    } else {
#pragma unroll
      for (uint32_t blk = 0; blk < 4u; blk++) out[blk * 32u + tid] = (gl_f16) src128[blk * 32u + tid];
    }
    return;
  }
  const uint32_t lane = tid & 31u;
  if constexpr (TwoWaves) {
    const uint32_t wave = tid >> 5;
    for (uint32_t sub = 0; sub < 2u; sub++) {
      const uint32_t blk = wave * 2u + sub;
      store_kv_blk_wave(src128[blk * 32u + lane], cache, dst_row, kv_heads, kvh, kv_fmt, blk, lane);
    }
  } else {
    for (uint32_t blk = 0; blk < 4u; blk++)
      store_kv_blk_wave(src128[blk * 32u + lane], cache, dst_row, kv_heads, kvh, kv_fmt, blk, lane);
  }
}

__device__ inline void store_kv_head(const float* src128, void* cache, uint64_t dst_row, uint32_t kv_heads,
                                     uint32_t kvh, uint32_t kv_fmt, uint32_t d) {
  store_kv_head_impl<true>(src128, cache, dst_row, kv_heads, kvh, kv_fmt, d);
}

__device__ __attribute__((always_inline)) inline void mg_qk_rope_kv_body(
    const MgKvRun& rn, uint32_t heads, uint32_t kv_heads, const float* __restrict__ wq, const float* __restrict__ wk,
    float eps, bool is_swa, const MgInvFreq& freq, uint32_t kv_fmt, uint32_t ring_slots, uint32_t page_shift) {
  __shared__ float lds[32], buf[kHead];
  const uint32_t t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  if (t >= rn.n_tok) return;
  const int32_t pos = rn.pos0 + (int32_t) t;
  const float a = is_swa ? (float) pos * freq.f[d] : 0.0f;
  const float cs = is_swa ? cosf(a) : 1.0f, sn = is_swa ? sinf(a) : 0.0f;

  if (h < heads) {
    // Q head: RMSNorm(wq) + optional normal adjacent-pair RoPE (2d, 2d+1)
    float* qh = rn.q + ((uint64_t) t * heads + h) * kHead;
    const float x0 = qh[2 * d], x1 = qh[2 * d + 1];
    const float r = head_rms_inv64(x0, x1, eps, lds);
    const float n0 = (x0 * r) * wq[2 * d], n1 = (x1 * r) * wq[2 * d + 1];
    if (is_swa) {
      qh[2 * d] = n0 * cs - n1 * sn;
      qh[2 * d + 1] = n0 * sn + n1 * cs;
    } else {
      qh[2 * d] = n0;
      qh[2 * d + 1] = n1;
    }
  } else {
    const uint32_t kvh = h - heads;
    const uint64_t dst = kv_dst_row(pos, is_swa, ring_slots, rn.pages, page_shift);
    // K head: RMSNorm(wk) + optional normal RoPE -> KV store
    const float* kh = rn.k + ((uint64_t) t * kv_heads + kvh) * kHead;
    const float x0 = kh[2 * d], x1 = kh[2 * d + 1];
    const float r = head_rms_inv64(x0, x1, eps, lds);
    const float n0 = (x0 * r) * wk[2 * d], n1 = (x1 * r) * wk[2 * d + 1];
    buf[2 * d] = is_swa ? (n0 * cs - n1 * sn) : n0;
    buf[2 * d + 1] = is_swa ? (n0 * sn + n1 * cs) : n1;
    __syncthreads();
    store_kv_head(buf, rn.k_cache, dst, kv_heads, kvh, kv_fmt, d);
    __syncthreads();
    // V head: raw -> KV store
    const float* vh = rn.v + ((uint64_t) t * kv_heads + kvh) * kHead;
    buf[2 * d] = vh[2 * d];
    buf[2 * d + 1] = vh[2 * d + 1];
    __syncthreads();
    store_kv_head(buf, rn.v_cache, dst, kv_heads, kvh, kv_fmt, d);
  }
}

__global__ __launch_bounds__(kHalf) void mg_qk_rope_kv_kernel(MgKvRunBatch batch, uint32_t heads, uint32_t kv_heads,
                                                              const float* __restrict__ wq,
                                                              const float* __restrict__ wk, float eps, bool is_swa,
                                                              MgInvFreq freq, uint32_t kv_fmt, uint32_t ring_slots,
                                                              uint32_t page_shift) {
  mg_qk_rope_kv_body(batch.r[blockIdx.z], heads, kv_heads, wq, wk, eps, is_swa, freq, kv_fmt, ring_slots, page_shift);
}

__global__ __launch_bounds__(kHalf) void mg_qk_rope_kv_ctrl_kernel(MgKvCtrl ctrl, uint32_t heads, uint32_t kv_heads,
                                                                   const float* __restrict__ wq,
                                                                   const float* __restrict__ wk, float eps, bool is_swa,
                                                                   MgInvFreq freq, uint32_t kv_fmt, uint32_t ring_slots,
                                                                   uint32_t page_shift) {
  const uint32_t r = blockIdx.z;
  const uint32_t off = ctrl.off[r];
  MgKvRun rn;
  rn.q = ctrl.q + (uint64_t) off * heads * kHead;
  rn.k = ctrl.k + (uint64_t) off * kv_heads * kHead;
  rn.v = ctrl.v + (uint64_t) off * kv_heads * kHead;
  rn.k_cache = is_swa ? (void*) (ctrl.swa_k_slab[r] + (uint64_t) ctrl.layer_idx * ctrl.swa_layer_bytes[r])
                      : ctrl.global_kc;
  rn.v_cache = is_swa ? (void*) (ctrl.swa_v_slab[r] + (uint64_t) ctrl.layer_idx * ctrl.swa_layer_bytes[r])
                      : ctrl.global_vc;
  rn.pages = is_swa ? nullptr : ctrl.pages[r];
  rn.n_tok = ctrl.len[r];
  rn.pos0 = ctrl.pos0[r];
  mg_qk_rope_kv_body(rn, heads, kv_heads, wq, wk, eps, is_swa, freq, kv_fmt, ring_slots, page_shift);
}

// Single-wave (32-lane, zero-barrier) KV store helper, 0-ULP identical to store_kv_head.
__device__ inline void store_kv_head_wave(const float* src128, void* cache, uint64_t dst_row, uint32_t kv_heads,
                                          uint32_t kvh, uint32_t kv_fmt, uint32_t lane) {
  store_kv_head_impl<false>(src128, cache, dst_row, kv_heads, kvh, kv_fmt, lane);
}

// Token-centric QK-RMSNorm + RoPE + KV store (1 CTA of 256 threads / 8 waves per token): computes cosf/sinf ONCE
// per token in LDS instead of (heads + kv_heads)x, uses 0-barrier wave RMS (0-ULP identical to head_rms_inv64).
__device__ __attribute__((always_inline)) inline void mg_qk_rope_kv_fast_body(
    const MgKvRun& rn, uint32_t heads, uint32_t kv_heads, const float* __restrict__ wq, const float* __restrict__ wk,
    float eps, bool is_swa, const MgInvFreq& freq, uint32_t kv_fmt, uint32_t ring_slots, uint32_t page_shift) {
  __shared__ float scs[kHalf], ssn[kHalf], swq[kHead], swk[kHead], kbuf[8][kHead];
  const uint32_t t = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  if (t >= rn.n_tok) return;
  const int32_t pos = rn.pos0 + (int32_t) t;
  if (tid < kHalf) {
    const float a = is_swa ? (float) pos * freq.f[tid] : 0.0f;
    scs[tid] = is_swa ? cosf(a) : 1.0f;
    ssn[tid] = is_swa ? sinf(a) : 0.0f;
  }
  if (tid < kHead) {
    swq[tid] = wq[tid];
    swk[tid] = wk[tid];
  }
  __syncthreads();

  const uint32_t d0 = lane, d1 = lane + 32u;
  const float cs0 = scs[d0], sn0 = ssn[d0], cs1 = scs[d1], sn1 = ssn[d1];
  const float wq0a = swq[2u * d0], wq0b = swq[2u * d0 + 1u];
  const float wq1a = swq[2u * d1], wq1b = swq[2u * d1 + 1u];

  for (uint32_t h = wave; h < heads; h += 8u) {
    float* qh = rn.q + ((uint64_t) t * heads + h) * kHead;
    const float x0 = qh[2u * d0], x1 = qh[2u * d0 + 1u];
    const float x2 = qh[2u * d1], x3 = qh[2u * d1 + 1u];
    float ss = (x0 * x0 + x1 * x1) + (x2 * x2 + x3 * x3);
    ss += gl_shfl_down(ss, 16, 32);
    ss += gl_shfl_down(ss, 8, 32);
    ss += gl_shfl_down(ss, 4, 32);
    ss += gl_shfl_down(ss, 2, 32);
    ss += gl_shfl_down(ss, 1, 32);
    const float r = gl_shfl(1.0f / sqrtf(ss / (float) kHead + eps), 0, 32);
    const float n0 = (x0 * r) * wq0a, n1 = (x1 * r) * wq0b;
    const float n2 = (x2 * r) * wq1a, n3 = (x3 * r) * wq1b;
    if (is_swa) {
      qh[2u * d0] = n0 * cs0 - n1 * sn0;
      qh[2u * d0 + 1u] = n0 * sn0 + n1 * cs0;
      qh[2u * d1] = n2 * cs1 - n3 * sn1;
      qh[2u * d1 + 1u] = n2 * sn1 + n3 * cs1;
    } else {
      qh[2u * d0] = n0;
      qh[2u * d0 + 1u] = n1;
      qh[2u * d1] = n2;
      qh[2u * d1 + 1u] = n3;
    }
  }

  const uint64_t dst = kv_dst_row(pos, is_swa, ring_slots, rn.pages, page_shift);
  const float wk0a = swk[2u * d0], wk0b = swk[2u * d0 + 1u];
  const float wk1a = swk[2u * d1], wk1b = swk[2u * d1 + 1u];
  for (uint32_t kvh = wave; kvh < kv_heads; kvh += 8u) {
    const float* kh = rn.k + ((uint64_t) t * kv_heads + kvh) * kHead;
    const float x0 = kh[2u * d0], x1 = kh[2u * d0 + 1u];
    const float x2 = kh[2u * d1], x3 = kh[2u * d1 + 1u];
    float ss = (x0 * x0 + x1 * x1) + (x2 * x2 + x3 * x3);
    ss += gl_shfl_down(ss, 16, 32);
    ss += gl_shfl_down(ss, 8, 32);
    ss += gl_shfl_down(ss, 4, 32);
    ss += gl_shfl_down(ss, 2, 32);
    ss += gl_shfl_down(ss, 1, 32);
    const float r = gl_shfl(1.0f / sqrtf(ss / (float) kHead + eps), 0, 32);
    const float n0 = (x0 * r) * wk0a, n1 = (x1 * r) * wk0b;
    const float n2 = (x2 * r) * wk1a, n3 = (x3 * r) * wk1b;
    float* kb = kbuf[wave];
    kb[2u * d0] = is_swa ? (n0 * cs0 - n1 * sn0) : n0;
    kb[2u * d0 + 1u] = is_swa ? (n0 * sn0 + n1 * cs0) : n1;
    kb[2u * d1] = is_swa ? (n2 * cs1 - n3 * sn1) : n2;
    kb[2u * d1 + 1u] = is_swa ? (n2 * sn1 + n3 * cs1) : n3;
    gl_wave_fence();
    store_kv_head_wave(kb, rn.k_cache, dst, kv_heads, kvh, kv_fmt, lane);
    gl_wave_fence();
    const float* vh = rn.v + ((uint64_t) t * kv_heads + kvh) * kHead;
    store_kv_head_wave(vh, rn.v_cache, dst, kv_heads, kvh, kv_fmt, lane);
  }
}

__global__ __launch_bounds__(256) void mg_qk_rope_kv_fast_kernel(MgKvRunBatch batch, uint32_t heads, uint32_t kv_heads,
                                                                 const float* __restrict__ wq,
                                                                 const float* __restrict__ wk, float eps, bool is_swa,
                                                                 MgInvFreq freq, uint32_t kv_fmt, uint32_t ring_slots,
                                                                 uint32_t page_shift) {
  mg_qk_rope_kv_fast_body(batch.r[blockIdx.y], heads, kv_heads, wq, wk, eps, is_swa, freq, kv_fmt, ring_slots,
                          page_shift);
}

__global__ __launch_bounds__(256) void mg_qk_rope_kv_fast_ctrl_kernel(MgKvCtrl ctrl, uint32_t heads, uint32_t kv_heads,
                                                                      const float* __restrict__ wq,
                                                                      const float* __restrict__ wk, float eps,
                                                                      bool is_swa, MgInvFreq freq, uint32_t kv_fmt,
                                                                      uint32_t ring_slots, uint32_t page_shift) {
  const uint32_t r = blockIdx.y;
  const uint32_t off = ctrl.off[r];
  MgKvRun rn;
  rn.q = ctrl.q + (uint64_t) off * heads * kHead;
  rn.k = ctrl.k + (uint64_t) off * kv_heads * kHead;
  rn.v = ctrl.v + (uint64_t) off * kv_heads * kHead;
  rn.k_cache = is_swa ? (void*) (ctrl.swa_k_slab[r] + (uint64_t) ctrl.layer_idx * ctrl.swa_layer_bytes[r])
                      : ctrl.global_kc;
  rn.v_cache = is_swa ? (void*) (ctrl.swa_v_slab[r] + (uint64_t) ctrl.layer_idx * ctrl.swa_layer_bytes[r])
                      : ctrl.global_vc;
  rn.pages = is_swa ? nullptr : ctrl.pages[r];
  rn.n_tok = ctrl.len[r];
  rn.pos0 = ctrl.pos0[r];
  mg_qk_rope_kv_fast_body(rn, heads, kv_heads, wq, wk, eps, is_swa, freq, kv_fmt, ring_slots, page_shift);
}

__global__ __launch_bounds__(kThreads) void scale_softcap_kernel(float* __restrict__ x, uint64_t n, float scale,
                                                                 float cap) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= n) return;
  const float v = x[i] * scale;
  x[i] = cap > 0.0f ? cap * tanhf(v / cap) : v;
}

#if defined(__CUDACC__)
// --- Native Blackwell/Ampere Tensor Core W4A8 primitives (mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32) ---

struct Fq4A32 {
  uint32_t r[4];
};
struct Fq4B32 {
  int32_t r[4];
};

// Load 16 rows x 32 cols of u4 weight nibbles (from FQ4 sub-block g, 256 B) directly into m16n8k32 A-fragment layout.
__device__ inline Fq4A32 fq4_load_a32(const uint8_t* wbase_g, uint32_t g_row, uint32_t q_col) {
  const uint32_t w_off = (q_col >> 1) * 4u;
  const uint32_t w_sh = (q_col & 1u) * 4u;
  const uint8_t* p0 = wbase_g + g_row * 16u + w_off;
  const uint8_t* p1 = wbase_g + (g_row + 8u) * 16u + w_off;
  const uint32_t lo0 = *(const uint32_t*) p0;
  const uint32_t hi0 = *(const uint32_t*) (p0 + 8u);
  const uint32_t lo1 = *(const uint32_t*) p1;
  const uint32_t hi1 = *(const uint32_t*) (p1 + 8u);
  return {{(lo0 >> w_sh) & 0x0F0F0F0Fu, (lo1 >> w_sh) & 0x0F0F0F0Fu, (hi0 >> w_sh) & 0x0F0F0F0Fu,
           (hi1 >> w_sh) & 0x0F0F0F0Fu}};
}

// Two m16n8k32 instructions (n = 0..7 and n = 8..15): exact int32 dot product over 32 elements (0-ULP bit-exact).
// Uses RZ zero C-operand ("r"(0)) so ptxas emits zero CS2R setup instructions before IMMA.
__device__ inline gl_i8 fq4_mma_u8s8_k32(Fq4A32 a, Fq4B32 b) {
  int d[8];
  const int z = 0;
  asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]), "r"(b.r[0]), "r"(b.r[1]), "r"(z));
  asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
      : "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7])
      : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]), "r"(b.r[2]), "r"(b.r[3]), "r"(z));
  return gl_i8{d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]};
}

// Exact integer reduction across lanes with fixed q = lane & 3 and g = lane >> 2 in 0..7: rows {g, g+8, 16+g, 24+g}.
__device__ inline int sum32_g_i32_cuda(int q0, int q1, int q2, int q3) {
  int s = (q0 + q1) + (q2 + q3);
  s += __shfl_xor_sync(0xFFFFFFFFu, s, 16);
  s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
  s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
  return s;
}

__device__ inline bool any_nan32_g_cuda(float a, float b, float c, float d) {
  uint32_t m = (uint32_t) (isnan(a) || isnan(b) || isnan(c) || isnan(d));
  m |= __shfl_xor_sync(0xFFFFFFFFu, m, 16);
  m |= __shfl_xor_sync(0xFFFFFFFFu, m, 8);
  m |= __shfl_xor_sync(0xFFFFFFFFu, m, 4);
  return m != 0u;
}

__device__ inline float max32_g_cuda(float a, float b, float c, float d) {
  float m = fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d)));
  m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 16));
  m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 8));
  m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 4));
  return m;
}

__device__ inline float fq4_dp4a_sub_m1(uint2 ww, const int8_t* aq, const float* asx, uint32_t b, uint32_t g,
                                        uint32_t sub, float sb) {
  const uint32_t ks = g * 2u + sub;
  const int4 xv = *(const int4*) (aq + b * kGroup + ks * 16u);
  int d = 0;
  d = __dp4a((int) (ww.x & 0x0F0F0F0Fu), xv.x, d);
  d = __dp4a((int) ((ww.x >> 4) & 0x0F0F0F0Fu), xv.y, d);
  d = __dp4a((int) (ww.y & 0x0F0F0F0Fu), xv.z, d);
  d = __dp4a((int) ((ww.y >> 4) & 0x0F0F0F0Fu), xv.w, d);
  const int32_t tot = d + __shfl_xor_sync(0xFFFFFFFFu, d, 1);
  return sub == 0u ? fq4_sub_accum(sb, asx[b * kSubPerBlk + g], tot) : sb;
}

// K-split M = 1 decode kernel (1 tile/CTA, KSPLIT warps compute KSPLIT consecutive 256-col blocks in parallel,
// 4-subblock prefetch + double-buffered LDS eliminates the 2nd barrier per step and overlaps warp 0's exact
// ascending-b fold with warps 1..KSPLIT-1's next-block GDDR7 loads -> 0-ULP bit-exact, STACK:0).
template <uint32_t KSPLIT>
__global__ __launch_bounds__(KSPLIT * 32, 1024 / (KSPLIT * 32)) void fq4_sudot4_cuda_m1_ks(
    MultiSpec ms, uint32_t nb, const int8_t* __restrict__ aq, const float* __restrict__ asx,
    const float* __restrict__ axsum) {
  __shared__ float sh_sb[2][KSPLIT][16], sh_d[2][KSPLIT][16], sh_dm[2][KSPLIT][16];
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t r = lane >> 1, sub = lane & 1u;
  const uint32_t gtile = blockIdx.x;
  uint32_t ltile = 0;
  const int si = find_slice(ms, gtile, ltile);
  if (si < 0) return;

  const uint8_t* w = ms.w[si] + (uint64_t) ltile * nb * kTileBytes;
  const uint32_t sd_off = ((r & 1u) * 8u + (r >> 1)) * 4u;
  float acc = 0.0f;
  uint32_t buf = 0u;

  for (uint32_t b0 = 0; b0 < nb; b0 += KSPLIT) {
    const uint32_t b = b0 + wave;
    if (b < nb) {
      const uint8_t* tb = w + (uint64_t) b * kTileBytes;
      const uint8_t* rp = tb + r * 16u + sub * 8u;
      const uint2 w0 = *(const uint2*) (rp + 0u * 256u);
      const uint2 w1 = *(const uint2*) (rp + 1u * 256u);
      const uint2 w2 = *(const uint2*) (rp + 2u * 256u);
      const uint2 w3 = *(const uint2*) (rp + 3u * 256u);
      float sb = 0.0f;
      sb = fq4_dp4a_sub_m1(w0, aq, asx, b, 0u, sub, sb);
      sb = fq4_dp4a_sub_m1(w1, aq, asx, b, 1u, sub, sb);
      sb = fq4_dp4a_sub_m1(w2, aq, asx, b, 2u, sub, sb);
      sb = fq4_dp4a_sub_m1(w3, aq, asx, b, 3u, sub, sb);
      const uint2 w4 = *(const uint2*) (rp + 4u * 256u);
      const uint2 w5 = *(const uint2*) (rp + 5u * 256u);
      const uint2 w6 = *(const uint2*) (rp + 6u * 256u);
      const uint2 w7 = *(const uint2*) (rp + 7u * 256u);
      sb = fq4_dp4a_sub_m1(w4, aq, asx, b, 4u, sub, sb);
      sb = fq4_dp4a_sub_m1(w5, aq, asx, b, 5u, sub, sb);
      sb = fq4_dp4a_sub_m1(w6, aq, asx, b, 6u, sub, sb);
      sb = fq4_dp4a_sub_m1(w7, aq, asx, b, 7u, sub, sb);
      if (sub == 0u) {
        sh_sb[buf][wave][r] = sb;
        sh_d[buf][wave][r] = *(const float*) (tb + 2048u + sd_off);
        sh_dm[buf][wave][r] = *(const float*) (tb + 2112u + sd_off);
      }
    }
    __syncthreads();
    if (wave == 0u && sub == 0u) {
#pragma unroll
      for (uint32_t w_i = 0u; w_i < KSPLIT; w_i++) {
        if (b0 + w_i < nb)
          acc = fq4_blk_finish(acc, sh_d[buf][w_i][r], sh_sb[buf][w_i][r], sh_dm[buf][w_i][r], axsum[b0 + w_i]);
      }
    }
    buf ^= 1u;
  }
  if (wave == 0u && sub == 0u) ms.y[si][ltile * kTile + r] = acc;
}

// K-split M = 2..16 native m16n8k32 verify kernel (1 tile/CTA, KSPLIT warps compute KSPLIT blocks in parallel;
// all KSPLIT warps fold independent outputs in parallel: KSPLIT=8 -> 1 output/warp (3 CTAs/SM, 10 KB LDS, STACK:0),
// KSPLIT=4 -> 2 outputs/warp (5 CTAs/SM, 5.6 KB LDS, STACK:0) -> 0-ULP bit-exact).
template <uint32_t KSPLIT, uint32_t MINB>
__global__ __launch_bounds__(KSPLIT * 32, MINB) void fq4_wmma_cuda_m16_ks(
    MultiSpec ms, uint32_t nb, uint32_t n_tok, const int8_t* __restrict__ aq, const float* __restrict__ asx,
    const float* __restrict__ axsum) {
  static_assert(KSPLIT == 4u || KSPLIT == 8u, "KSPLIT must be 4 or 8");
  __shared__ float sh_sb[KSPLIT][8][32];
  __shared__ float sh_d[KSPLIT][16], sh_dm[KSPLIT][16];
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t g_row = lane >> 2, q_col = lane & 3u;
  const uint32_t gtile = blockIdx.x;
  uint32_t ltile = 0;
  const int si = find_slice(ms, gtile, ltile);
  if (si < 0) return;

  const uint32_t cols = nb * kGroup, ns = nb * kSubPerBlk;
  const uint8_t* wp = ms.w[si] + (uint64_t) ltile * nb * kTileBytes;
  const uint32_t sd_off0 = ((g_row & 1u) * 8u + (g_row >> 1)) * 4u;
  const uint32_t t_lo = g_row, t_hi = 8u + g_row;
  const bool ok_lo = t_lo < n_tok, ok_hi = t_hi < n_tok;
  const uint32_t dt0 = 2u * q_col, dt1 = dt0 + 1u, dt2 = 8u + dt0, dt3 = 8u + dt1;
  const bool ok0 = dt0 < n_tok, ok1 = dt1 < n_tok, ok2 = dt2 < n_tok, ok3 = dt3 < n_tok;

  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint32_t b0 = 0; b0 < nb; b0 += KSPLIT) {
    const uint32_t b = b0 + wave;
    if (b < nb) {
      const uint64_t blk_off = (uint64_t) b * kTileBytes;
      gl_f8 sb = {};
#pragma unroll 1
      for (uint32_t g = 0; g < kSubPerBlk; g += 2u) {
        const Fq4A32 af0 = fq4_load_a32(wp + blk_off + g * 256u, g_row, q_col);
        const Fq4A32 af1 = fq4_load_a32(wp + blk_off + (g + 1u) * 256u, g_row, q_col);
        const uint32_t col0 = b * kGroup + g * 32u + 4u * q_col, col1 = col0 + 32u;
        Fq4B32 bf0, bf1;
        bf0.r[0] = ok_lo ? *(const int32_t*) (aq + (uint64_t) t_lo * cols + col0) : 0;
        bf0.r[1] = ok_lo ? *(const int32_t*) (aq + (uint64_t) t_lo * cols + col0 + 16u) : 0;
        bf1.r[0] = ok_lo ? *(const int32_t*) (aq + (uint64_t) t_lo * cols + col1) : 0;
        bf1.r[1] = ok_lo ? *(const int32_t*) (aq + (uint64_t) t_lo * cols + col1 + 16u) : 0;
        bf0.r[2] = ok_hi ? *(const int32_t*) (aq + (uint64_t) t_hi * cols + col0) : 0;
        bf0.r[3] = ok_hi ? *(const int32_t*) (aq + (uint64_t) t_hi * cols + col0 + 16u) : 0;
        bf1.r[2] = ok_hi ? *(const int32_t*) (aq + (uint64_t) t_hi * cols + col1) : 0;
        bf1.r[3] = ok_hi ? *(const int32_t*) (aq + (uint64_t) t_hi * cols + col1 + 16u) : 0;
        const gl_i8 id0 = fq4_mma_u8s8_k32(af0, bf0);
        const float2 sx0_p = ok0 ? *(const float2*) (asx + (uint64_t) dt0 * ns + b * kSubPerBlk + g) : make_float2(0.0f, 0.0f);
        const float2 sx1_p = ok1 ? *(const float2*) (asx + (uint64_t) dt1 * ns + b * kSubPerBlk + g) : make_float2(0.0f, 0.0f);
        const float2 sx2_p = ok2 ? *(const float2*) (asx + (uint64_t) dt2 * ns + b * kSubPerBlk + g) : make_float2(0.0f, 0.0f);
        const float2 sx3_p = ok3 ? *(const float2*) (asx + (uint64_t) dt3 * ns + b * kSubPerBlk + g) : make_float2(0.0f, 0.0f);
        sb[0] = fq4_sub_accum(sb[0], sx0_p.x, id0[0]);
        sb[1] = fq4_sub_accum(sb[1], sx1_p.x, id0[1]);
        sb[2] = fq4_sub_accum(sb[2], sx0_p.x, id0[2]);
        sb[3] = fq4_sub_accum(sb[3], sx1_p.x, id0[3]);
        sb[4] = fq4_sub_accum(sb[4], sx2_p.x, id0[4]);
        sb[5] = fq4_sub_accum(sb[5], sx3_p.x, id0[5]);
        sb[6] = fq4_sub_accum(sb[6], sx2_p.x, id0[6]);
        sb[7] = fq4_sub_accum(sb[7], sx3_p.x, id0[7]);
        const gl_i8 id1 = fq4_mma_u8s8_k32(af1, bf1);
        sb[0] = fq4_sub_accum(sb[0], sx0_p.y, id1[0]);
        sb[1] = fq4_sub_accum(sb[1], sx1_p.y, id1[1]);
        sb[2] = fq4_sub_accum(sb[2], sx0_p.y, id1[2]);
        sb[3] = fq4_sub_accum(sb[3], sx1_p.y, id1[3]);
        sb[4] = fq4_sub_accum(sb[4], sx2_p.y, id1[4]);
        sb[5] = fq4_sub_accum(sb[5], sx3_p.y, id1[5]);
        sb[6] = fq4_sub_accum(sb[6], sx2_p.y, id1[6]);
        sb[7] = fq4_sub_accum(sb[7], sx3_p.y, id1[7]);
      }
#pragma unroll
      for (int j = 0; j < 8; j++) sh_sb[wave][j][lane] = sb[j];
      if (q_col == 0u) {
        sh_d[wave][g_row] = *(const float*) (wp + blk_off + 2048u + sd_off0);
        sh_d[wave][g_row + 8u] = *(const float*) (wp + blk_off + 2048u + sd_off0 + 16u);
        sh_dm[wave][g_row] = *(const float*) (wp + blk_off + 2112u + sd_off0);
        sh_dm[wave][g_row + 8u] = *(const float*) (wp + blk_off + 2112u + sd_off0 + 16u);
      }
    }
    __syncthreads();
    if constexpr (KSPLIT == 8u) {
      const uint32_t row_w = g_row + ((wave & 2u) ? 8u : 0u);
      const uint32_t dtw = ((wave & 4u) ? 8u : 0u) + 2u * q_col + (wave & 1u);
      if (dtw < n_tok) {
#pragma unroll
        for (uint32_t w_i = 0u; w_i < 8u; w_i++) {
          const uint32_t bw = b0 + w_i;
          if (bw >= nb) break;
          acc0 = fq4_blk_finish(acc0, sh_d[w_i][row_w], sh_sb[w_i][wave][lane], sh_dm[w_i][row_w],
                                axsum[(uint64_t) dtw * nb + bw]);
        }
      }
    } else {
      const uint32_t row_w = g_row + ((wave & 1u) ? 8u : 0u);
      const uint32_t dta = (wave & 2u) ? dt2 : dt0;
      const uint32_t dtb = dta + 1u;
      const uint32_t j0 = wave * 2u;
#pragma unroll
      for (uint32_t w_i = 0u; w_i < 4u; w_i++) {
        const uint32_t bw = b0 + w_i;
        if (bw >= nb) break;
        const float dv = sh_d[w_i][row_w], dmv = sh_dm[w_i][row_w];
        if (dta < n_tok) acc0 = fq4_blk_finish(acc0, dv, sh_sb[w_i][j0][lane], dmv, axsum[(uint64_t) dta * nb + bw]);
        if (dtb < n_tok)
          acc1 = fq4_blk_finish(acc1, dv, sh_sb[w_i][j0 + 1u][lane], dmv, axsum[(uint64_t) dtb * nb + bw]);
      }
    }
    __syncthreads();
  }
  float* y = ms.y[si];
  const uint32_t ys = ms.ys[si], r0 = ltile * kTile;
  if constexpr (KSPLIT == 8u) {
    const uint32_t row_w = g_row + ((wave & 2u) ? 8u : 0u);
    const uint32_t dtw = ((wave & 4u) ? 8u : 0u) + 2u * q_col + (wave & 1u);
    if (dtw < n_tok) y[(uint64_t) dtw * ys + r0 + row_w] = acc0;
  } else {
    const uint32_t row_w = g_row + ((wave & 1u) ? 8u : 0u);
    const uint32_t dta = (wave & 2u) ? dt2 : dt0;
    if (dta < n_tok) y[(uint64_t) dta * ys + r0 + row_w] = acc0;
    if (dta + 1u < n_tok) y[(uint64_t) (dta + 1u) * ys + r0 + row_w] = acc1;
  }
}

// Coalesced M = 1 decode kernel (2 warps/CTA -> 2x more blocks to saturate 170 SMs; lane = r*2 + sub reads 256 B
// contiguously per sub-block with 100% cache-line utilization, 0-ULP bit-exact).
__global__ __launch_bounds__(64) void fq4_sudot4_cuda_m1(MultiSpec ms, uint32_t nb, const int8_t* __restrict__ aq,
                                                         const float* __restrict__ asx,
                                                         const float* __restrict__ axsum) {
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t r = lane >> 1, sub = lane & 1u;
  const uint32_t gtile = blockIdx.x * 2u + wave;
  uint32_t ltile = 0;
  const int si = find_slice(ms, gtile, ltile);
  if (si < 0) return;

  const uint8_t* w = ms.w[si] + (uint64_t) ltile * nb * kTileBytes;
  const uint32_t sd_off = ((r & 1u) * 8u + (r >> 1)) * 4u;
  float acc = 0.0f;

  for (uint32_t b = 0; b < nb; b++) {
    const uint8_t* tb = w + (uint64_t) b * kTileBytes;
    float sb = 0.0f;
#pragma unroll
    for (uint32_t g = 0; g < kSubPerBlk; g++) {
      const uint32_t ks = g * 2u + sub;
      const uint2 ww = *(const uint2*) (tb + g * 256u + r * 16u + sub * 8u);
      const int a0 = (int) (ww.x & 0x0F0F0F0Fu);
      const int a1 = (int) ((ww.x >> 4) & 0x0F0F0F0Fu);
      const int a2 = (int) (ww.y & 0x0F0F0F0Fu);
      const int a3 = (int) ((ww.y >> 4) & 0x0F0F0F0Fu);
      const int4 xv = *(const int4*) (aq + b * kGroup + ks * 16u);
      int d = 0;
      d = __dp4a(a0, xv.x, d);
      d = __dp4a(a1, xv.y, d);
      d = __dp4a(a2, xv.z, d);
      d = __dp4a(a3, xv.w, d);
      const int32_t tot = d + __shfl_xor_sync(0xFFFFFFFFu, d, 1);
      if (sub == 0u) sb = fq4_sub_accum(sb, asx[b * kSubPerBlk + g], tot);
    }
    if (sub == 0u) {
      const float d_w = *(const float*) (tb + 2048u + sd_off);
      const float dm_w = *(const float*) (tb + 2112u + sd_off);
      acc = fq4_blk_finish(acc, d_w, sb, dm_w, axsum[b]);
    }
  }
  if (sub == 0u) ms.y[si][ltile * kTile + r] = acc;
}

// Coalesced K-split-4 M = 1 split-block gate+up+SwiGLU (1 CTA of 256 threads / 8 warps per 32 output rows:
// warps 0..3 compute 4 consecutive blocks for tile 0, warps 4..7 for tile 1; double-buffered LDS removes the
// 2nd barrier per iteration and overlaps kw=1..3 next-block GDDR7 loads with kw=0 exact ascending-b fold).
__global__ __launch_bounds__(256) void fq4_gate_up_swiglu_sudot4_split_cuda(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, uint32_t in_nb, const int8_t* __restrict__ iaq,
    const float* __restrict__ iasx, const float* __restrict__ iaxsum, int8_t* __restrict__ oaq,
    float* __restrict__ oasx, float* __restrict__ oaxsum_part) {
  __shared__ float sh_sbg[2][2][4][16], sh_sbu[2][2][4][16];
  __shared__ float sh_dg[2][2][4][16], sh_dmg[2][2][4][16], sh_du[2][2][4][16], sh_dmu[2][2][4][16];
  __shared__ float sw_lds[32];
  const uint32_t sub_idx = blockIdx.x, tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t t_i = wave >> 2, kw = wave & 3u;
  const uint32_t r = lane >> 1, sub = lane & 1u;
  const uint32_t gtile = sub_idx * 2u + t_i;
  const uint8_t* wgp = wg + (uint64_t) gtile * in_nb * kTileBytes;
  const uint8_t* wup = wu + (uint64_t) gtile * in_nb * kTileBytes;
  const uint32_t sd_off = ((r & 1u) * 8u + (r >> 1)) * 4u;
  float ag = 0.0f, au = 0.0f;
  uint32_t buf = 0u;

  for (uint32_t b0 = 0; b0 < in_nb; b0 += 4u) {
    const uint32_t b = b0 + kw;
    if (b < in_nb) {
      const uint64_t blk_off = (uint64_t) b * kTileBytes;
      const uint8_t* gp = wgp + blk_off + r * 16u + sub * 8u;
      const uint8_t* up = wup + blk_off + r * 16u + sub * 8u;
      float sbg = 0.0f, sbu = 0.0f;
#pragma unroll
      for (uint32_t g0 = 0; g0 < kSubPerBlk; g0 += 2u) {
        const uint2 wg0 = *(const uint2*) (gp + g0 * 256u);
        const uint2 wu0 = *(const uint2*) (up + g0 * 256u);
        const uint2 wg1 = *(const uint2*) (gp + (g0 + 1u) * 256u);
        const uint2 wu1 = *(const uint2*) (up + (g0 + 1u) * 256u);
        const int4 xv0 = *(const int4*) (iaq + b * kGroup + (g0 * 2u + sub) * 16u);
        const int4 xv1 = *(const int4*) (iaq + b * kGroup + ((g0 + 1u) * 2u + sub) * 16u);
        int dg0 = 0, du0 = 0, dg1 = 0, du1 = 0;
        dg0 = __dp4a((int) (wg0.x & 0x0F0F0F0Fu), xv0.x, dg0);
        dg0 = __dp4a((int) ((wg0.x >> 4) & 0x0F0F0F0Fu), xv0.y, dg0);
        dg0 = __dp4a((int) (wg0.y & 0x0F0F0F0Fu), xv0.z, dg0);
        dg0 = __dp4a((int) ((wg0.y >> 4) & 0x0F0F0F0Fu), xv0.w, dg0);
        du0 = __dp4a((int) (wu0.x & 0x0F0F0F0Fu), xv0.x, du0);
        du0 = __dp4a((int) ((wu0.x >> 4) & 0x0F0F0F0Fu), xv0.y, du0);
        du0 = __dp4a((int) (wu0.y & 0x0F0F0F0Fu), xv0.z, du0);
        du0 = __dp4a((int) ((wu0.y >> 4) & 0x0F0F0F0Fu), xv0.w, du0);
        dg1 = __dp4a((int) (wg1.x & 0x0F0F0F0Fu), xv1.x, dg1);
        dg1 = __dp4a((int) ((wg1.x >> 4) & 0x0F0F0F0Fu), xv1.y, dg1);
        dg1 = __dp4a((int) (wg1.y & 0x0F0F0F0Fu), xv1.z, dg1);
        dg1 = __dp4a((int) ((wg1.y >> 4) & 0x0F0F0F0Fu), xv1.w, dg1);
        du1 = __dp4a((int) (wu1.x & 0x0F0F0F0Fu), xv1.x, du1);
        du1 = __dp4a((int) ((wu1.x >> 4) & 0x0F0F0F0Fu), xv1.y, du1);
        du1 = __dp4a((int) (wu1.y & 0x0F0F0F0Fu), xv1.z, du1);
        du1 = __dp4a((int) ((wu1.y >> 4) & 0x0F0F0F0Fu), xv1.w, du1);
        const int32_t tg0 = dg0 + __shfl_xor_sync(0xFFFFFFFFu, dg0, 1);
        const int32_t tu0 = du0 + __shfl_xor_sync(0xFFFFFFFFu, du0, 1);
        const int32_t tg1 = dg1 + __shfl_xor_sync(0xFFFFFFFFu, dg1, 1);
        const int32_t tu1 = du1 + __shfl_xor_sync(0xFFFFFFFFu, du1, 1);
        if (sub == 0u) {
          const float2 sxp = *(const float2*) (iasx + b * kSubPerBlk + g0);
          sbg = fq4_sub_accum(sbg, sxp.x, tg0);
          sbu = fq4_sub_accum(sbu, sxp.x, tu0);
          sbg = fq4_sub_accum(sbg, sxp.y, tg1);
          sbu = fq4_sub_accum(sbu, sxp.y, tu1);
        }
      }
      if (sub == 0u) {
        sh_sbg[buf][t_i][kw][r] = sbg;
        sh_sbu[buf][t_i][kw][r] = sbu;
        sh_dg[buf][t_i][kw][r] = *(const float*) (wgp + blk_off + 2048u + sd_off);
        sh_dmg[buf][t_i][kw][r] = *(const float*) (wgp + blk_off + 2112u + sd_off);
        sh_du[buf][t_i][kw][r] = *(const float*) (wup + blk_off + 2048u + sd_off);
        sh_dmu[buf][t_i][kw][r] = *(const float*) (wup + blk_off + 2112u + sd_off);
      }
    }
    __syncthreads();
    if (kw == 0u && sub == 0u) {
#pragma unroll
      for (uint32_t w_i = 0u; w_i < 4u; w_i++) {
        if (b0 + w_i < in_nb) {
          const float xsum = iaxsum[b0 + w_i];
          ag = fq4_blk_finish(ag, sh_dg[buf][t_i][w_i][r], sh_sbg[buf][t_i][w_i][r], sh_dmg[buf][t_i][w_i][r], xsum);
          au = fq4_blk_finish(au, sh_du[buf][t_i][w_i][r], sh_sbu[buf][t_i][w_i][r], sh_dmu[buf][t_i][w_i][r], xsum);
        }
      }
    }
    buf ^= 1u;
  }
  if (kw == 0u && sub == 0u) sw_lds[t_i * 16u + r] = silu_f(ag) * au;
  __syncthreads();
  if (wave == 0u) {
    const float v = sw_lds[lane];
    float sx;
    int8_t qi;
    quant_wave_i8(v, sx, qi);
    oaq[(uint64_t) sub_idx * 32u + lane] = qi;
    const float wsum = sx * (float) wave_sum32_i32((int) qi);
    if (lane == 0u) {
      oasx[sub_idx] = sx;
      oaxsum_part[sub_idx] = wsum;
    }
  }
}

// Unpack 16x32 m16n8k32 A-fragment from one coalesced 64-bit load per lane across a warp (zero redundant loads,
// 2 regs/sub-block in flight -> lets all 8 sub-blocks of a 256-col block burst from GDDR7 simultaneously).
__device__ inline Fq4A32 fq4_unpack_a32_vec64(uint2 ww, uint32_t lane, uint32_t q_col) {
  const uint32_t base = lane & ~3u, w_sh = (q_col & 1u) * 4u;
  const bool hi_q = (q_col >= 2u);
  const uint32_t a0x = __shfl_sync(0xFFFFFFFFu, ww.x, base + 0u), a0y = __shfl_sync(0xFFFFFFFFu, ww.y, base + 0u);
  const uint32_t a1x = __shfl_sync(0xFFFFFFFFu, ww.x, base + 1u), a1y = __shfl_sync(0xFFFFFFFFu, ww.y, base + 1u);
  const uint32_t a2x = __shfl_sync(0xFFFFFFFFu, ww.x, base + 2u), a2y = __shfl_sync(0xFFFFFFFFu, ww.y, base + 2u);
  const uint32_t a3x = __shfl_sync(0xFFFFFFFFu, ww.x, base + 3u), a3y = __shfl_sync(0xFFFFFFFFu, ww.y, base + 3u);
  return {{((hi_q ? a0y : a0x) >> w_sh) & 0x0F0F0F0Fu, ((hi_q ? a2y : a2x) >> w_sh) & 0x0F0F0F0Fu,
           ((hi_q ? a1y : a1x) >> w_sh) & 0x0F0F0F0Fu, ((hi_q ? a3y : a3x) >> w_sh) & 0x0F0F0F0Fu}};
}

// M = 2..16 native m16n8k32 Tensor Core verify kernel for large-row matrices (e.g. lm_head): 4 warps/CTA,
// 8x coalesced 64-bit sub-block burst per block (2,048 B/warp in flight), zero LDS, zero barriers, 0-ULP exact.
__global__ __launch_bounds__(128) void fq4_wmma_cuda_m16(MultiSpec ms, uint32_t nb, uint32_t n_tok,
                                                         const int8_t* __restrict__ aq, const float* __restrict__ asx,
                                                         const float* __restrict__ axsum) {
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  const uint32_t g_row = lane >> 2, q_col = lane & 3u;
  const uint32_t gtile = blockIdx.x * 4u + wave;
  uint32_t ltile = 0;
  const int si = find_slice(ms, gtile, ltile);
  if (si < 0) return;

  const uint32_t cols = nb * kGroup, ns = nb * kSubPerBlk;
  const uint8_t* wp = ms.w[si] + (uint64_t) ltile * nb * kTileBytes;
  const uint32_t sd_off0 = ((g_row & 1u) * 8u + (g_row >> 1)) * 4u;
  const uint32_t w_lane_off = (g_row + ((q_col >> 1) * 8u)) * 16u + (q_col & 1u) * 8u;
  const uint32_t t_lo = g_row, t_hi = 8u + g_row;
  const bool ok_lo = t_lo < n_tok, ok_hi = t_hi < n_tok;
  const uint32_t dt0 = 2u * q_col, dt1 = dt0 + 1u, dt2 = 8u + dt0, dt3 = 8u + dt1;
  const bool ok0 = dt0 < n_tok, ok1 = dt1 < n_tok, ok2 = dt2 < n_tok, ok3 = dt3 < n_tok;

  gl_f8 acc = {};
  for (uint32_t b = 0; b < nb; b++) {
    const uint64_t blk_off = (uint64_t) b * kTileBytes;
    const uint8_t* wlp = wp + blk_off + w_lane_off;
    uint2 ww[kSubPerBlk];
#pragma unroll
    for (uint32_t g = 0; g < kSubPerBlk; g++) ww[g] = *(const uint2*) (wlp + g * 256u);
    gl_f8 sb = {};
#pragma unroll
    for (uint32_t g = 0; g < kSubPerBlk; g++) {
      const uint32_t col = b * kGroup + g * 32u + 4u * q_col;
      Fq4B32 bf;
      bf.r[0] = ok_lo ? *(const int32_t*) (aq + (uint64_t) t_lo * cols + col) : 0;
      bf.r[1] = ok_lo ? *(const int32_t*) (aq + (uint64_t) t_lo * cols + col + 16u) : 0;
      bf.r[2] = ok_hi ? *(const int32_t*) (aq + (uint64_t) t_hi * cols + col) : 0;
      bf.r[3] = ok_hi ? *(const int32_t*) (aq + (uint64_t) t_hi * cols + col + 16u) : 0;
      const gl_i8 id = fq4_mma_u8s8_k32(fq4_unpack_a32_vec64(ww[g], lane, q_col), bf);
      const uint32_t so = b * kSubPerBlk + g;
      const float sx0 = ok0 ? asx[(uint64_t) dt0 * ns + so] : 0.0f;
      const float sx1 = ok1 ? asx[(uint64_t) dt1 * ns + so] : 0.0f;
      const float sx2 = ok2 ? asx[(uint64_t) dt2 * ns + so] : 0.0f;
      const float sx3 = ok3 ? asx[(uint64_t) dt3 * ns + so] : 0.0f;
      sb[0] = fq4_sub_accum(sb[0], sx0, id[0]);
      sb[1] = fq4_sub_accum(sb[1], sx1, id[1]);
      sb[2] = fq4_sub_accum(sb[2], sx0, id[2]);
      sb[3] = fq4_sub_accum(sb[3], sx1, id[3]);
      sb[4] = fq4_sub_accum(sb[4], sx2, id[4]);
      sb[5] = fq4_sub_accum(sb[5], sx3, id[5]);
      sb[6] = fq4_sub_accum(sb[6], sx2, id[6]);
      sb[7] = fq4_sub_accum(sb[7], sx3, id[7]);
    }
    const float d0 = *(const float*) (wp + blk_off + 2048u + sd_off0);
    const float d1 = *(const float*) (wp + blk_off + 2048u + sd_off0 + 16u);
    const float dm0 = *(const float*) (wp + blk_off + 2112u + sd_off0);
    const float dm1 = *(const float*) (wp + blk_off + 2112u + sd_off0 + 16u);
    const float xs0 = ok0 ? axsum[(uint64_t) dt0 * nb + b] : 0.0f;
    const float xs1 = ok1 ? axsum[(uint64_t) dt1 * nb + b] : 0.0f;
    const float xs2 = ok2 ? axsum[(uint64_t) dt2 * nb + b] : 0.0f;
    const float xs3 = ok3 ? axsum[(uint64_t) dt3 * nb + b] : 0.0f;
    acc[0] = fq4_blk_finish(acc[0], d0, sb[0], dm0, xs0);
    acc[1] = fq4_blk_finish(acc[1], d0, sb[1], dm0, xs1);
    acc[2] = fq4_blk_finish(acc[2], d1, sb[2], dm1, xs0);
    acc[3] = fq4_blk_finish(acc[3], d1, sb[3], dm1, xs1);
    acc[4] = fq4_blk_finish(acc[4], d0, sb[4], dm0, xs2);
    acc[5] = fq4_blk_finish(acc[5], d0, sb[5], dm0, xs3);
    acc[6] = fq4_blk_finish(acc[6], d1, sb[6], dm1, xs2);
    acc[7] = fq4_blk_finish(acc[7], d1, sb[7], dm1, xs3);
  }
  float* y = ms.y[si];
  const uint32_t ys = ms.ys[si], r0 = ltile * kTile;
  if (ok0) y[(uint64_t) dt0 * ys + r0 + g_row] = acc[0], y[(uint64_t) dt0 * ys + r0 + g_row + 8u] = acc[2];
  if (ok1) y[(uint64_t) dt1 * ys + r0 + g_row] = acc[1], y[(uint64_t) dt1 * ys + r0 + g_row + 8u] = acc[3];
  if (ok2) y[(uint64_t) dt2 * ys + r0 + g_row] = acc[4], y[(uint64_t) dt2 * ys + r0 + g_row + 8u] = acc[6];
  if (ok3) y[(uint64_t) dt3 * ys + r0 + g_row] = acc[5], y[(uint64_t) dt3 * ys + r0 + g_row + 8u] = acc[7];
}

// Load 16 tokens x 32 int8s from sB[cur][gi*2 .. gi*2+1][tb0 .. tb0+15] into m16n8k32 B-fragment via 1 ldmatrix.x4.
__device__ inline Fq4B32 fq4_load_b32_lds(const int4* sB_lo, const int4* sB_hi, uint32_t lane) {
  const int4* ptr = ((lane >> 3) & 1u) ? sB_hi : sB_lo;
  const uint32_t saddr = (uint32_t) __cvta_generic_to_shared(ptr + ((lane >> 4) << 3) + (lane & 7u));
  Fq4B32 b;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(b.r[0]), "=r"(b.r[1]), "=r"(b.r[2]), "=r"(b.r[3])
               : "r"(saddr)
               : "memory");
  return b;
}

// Double-buffered B-in-LDS native m16n8k32 Tensor Core prefill kernel (0-spill, 0-ULP bit-exact).
template <int RN, int GSTEP, int SWIZ>
__global__ __launch_bounds__(256) void fq4_wmma_blds_cuda(MultiSpec ms, uint32_t nb, uint32_t n_tok,
                                                          const int8_t* __restrict__ aq, const float* __restrict__ asx,
                                                          const float* __restrict__ axsum) {
  constexpr int BN = RN * 16;
  constexpr int KS = GSTEP * 2;
  constexpr uint32_t kStagesPerBlk = kSubPerBlk / (uint32_t) GSTEP;
  constexpr uint32_t kNVec = (uint32_t) (BN * KS + 255u) / 256u;
  constexpr uint32_t kNSx = (uint32_t) (BN * GSTEP + 255u) / 256u;
  __shared__ union {
    struct {
      int4 sB[2][KS][BN + 1];
      float sSx[2][GSTEP][BN + 2];
      float sXs[2][BN + 2];
    } k;
    float out[16][128];
  } sh;

  uint32_t bx = blockIdx.x, by = blockIdx.y;
  swizzle_cta<SWIZ>(bx, by);

  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t g_row = lane >> 2, q_col = lane & 3u;
  const uint32_t gtile = bx * 8u + wave;
  const uint32_t tok_cta = by * (uint32_t) BN;
  const uint32_t cols = nb * kGroup, ns = nb * kSubPerBlk;
  const bool full_n = tok_cta + (uint32_t) BN <= n_tok;

  const uint8_t* wp = nullptr;
  {
    uint32_t ltile_k = 0;
    const int si_k = find_slice(ms, gtile, ltile_k);
    if (si_k >= 0) wp = ms.w[si_k] + (uint64_t) ltile_k * nb * kTileBytes;
  }
  const uint32_t sd_off0 = ((g_row & 1u) * 8u + (g_row >> 1)) * 4u;

  const uint32_t n_stages = nb * kStagesPerBlk;
#pragma unroll
  for (uint32_t k = 0; k < kNVec; k++) {
    const uint32_t idx = tid + k * 256u;
    if (idx < (uint32_t) (BN * KS)) {
      const uint32_t t_cta = idx / (uint32_t) KS, kk = idx % (uint32_t) KS, gt = tok_cta + t_cta;
      sh.k.sB[0][kk][t_cta] =
          (full_n || gt < n_tok) ? *(const int4*) (aq + (uint64_t) gt * cols + kk * 16u) : make_int4(0, 0, 0, 0);
    }
  }
#pragma unroll
  for (uint32_t k = 0; k < kNSx; k++) {
    const uint32_t idx = tid + k * 256u;
    if (idx < (uint32_t) (BN * GSTEP)) {
      const uint32_t t_cta = idx / (uint32_t) GSTEP, gi = idx % (uint32_t) GSTEP, gt = tok_cta + t_cta;
      sh.k.sSx[0][gi][t_cta] = (full_n || gt < n_tok) ? asx[(uint64_t) gt * ns + gi] : 0.0f;
    }
  }
  if constexpr (GSTEP == (int) kSubPerBlk) {
    if (tid < (uint32_t) BN) {
      const uint32_t gt = tok_cta + tid;
      sh.k.sXs[0][tid] = (full_n || gt < n_tok) ? axsum[(uint64_t) gt * nb] : 0.0f;
    }
  }
  __syncthreads();

  gl_f8 acc[RN] = {}, sb[RN] = {};
  for (uint32_t st = 0; st < n_stages; st++) {
    const int cur = (int) (st & 1u);
    const uint32_t b = st / kStagesPerBlk;
    const uint32_t g0 = (st % kStagesPerBlk) * (uint32_t) GSTEP;
    const uint64_t blk_off = (uint64_t) b * kTileBytes;
    const bool is_blk_end = (g0 + (uint32_t) GSTEP == kSubPerBlk);

    Fq4A32 af_all[GSTEP];
    float d0 = 0.0f, d1 = 0.0f, dm0 = 0.0f, dm1 = 0.0f;
    if (wp) {
      const uint8_t* wbase = wp + blk_off + g0 * 256u;
#pragma unroll
      for (uint32_t gi = 0; gi < (uint32_t) GSTEP; gi++) af_all[gi] = fq4_load_a32(wbase + gi * 256u, g_row, q_col);
      if (is_blk_end) {
        d0 = *(const float*) (wp + blk_off + 2048u + sd_off0);
        d1 = *(const float*) (wp + blk_off + 2048u + sd_off0 + 16u);
        dm0 = *(const float*) (wp + blk_off + 2112u + sd_off0);
        dm1 = *(const float*) (wp + blk_off + 2112u + sd_off0 + 16u);
      }
    }

    int4 p_xv[kNVec];
    float p_sx[kNSx];
    float p_xs = 0.0f;
    if (st + 1u < n_stages) {
      const uint32_t nb_ = (st + 1u) / kStagesPerBlk;
      const uint32_t ng0 = ((st + 1u) % kStagesPerBlk) * (uint32_t) GSTEP;
      const uint32_t ncol0 = nb_ * kGroup + ng0 * 32u;
#pragma unroll
      for (uint32_t k = 0; k < kNVec; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * KS)) {
          const uint32_t t_cta = idx / (uint32_t) KS, kk = idx % (uint32_t) KS, gt = tok_cta + t_cta;
          p_xv[k] = (full_n || gt < n_tok) ? *(const int4*) (aq + (uint64_t) gt * cols + ncol0 + kk * 16u)
                                           : make_int4(0, 0, 0, 0);
        }
      }
#pragma unroll
      for (uint32_t k = 0; k < kNSx; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * GSTEP)) {
          const uint32_t t_cta = idx / (uint32_t) GSTEP, gi = idx % (uint32_t) GSTEP, gt = tok_cta + t_cta;
          p_sx[k] = (full_n || gt < n_tok) ? asx[(uint64_t) gt * ns + nb_ * kSubPerBlk + ng0 + gi] : 0.0f;
        }
      }
      if (ng0 + (uint32_t) GSTEP == kSubPerBlk && tid < (uint32_t) BN) {
        const uint32_t gt = tok_cta + tid;
        p_xs = (full_n || gt < n_tok) ? axsum[(uint64_t) gt * nb + nb_] : 0.0f;
      }
    }

    if (wp) {
#pragma unroll
      for (uint32_t gi = 0; gi < (uint32_t) GSTEP; gi++) {
        const Fq4A32 af = af_all[gi];
#pragma unroll
        for (int rn = 0; rn < RN; rn++) {
          const uint32_t tb0 = (uint32_t) rn * kTile;
          const Fq4B32 bf = fq4_load_b32_lds(&sh.k.sB[cur][gi * 2u][tb0], &sh.k.sB[cur][gi * 2u + 1u][tb0], lane);
          const gl_i8 id = fq4_mma_u8s8_k32(af, bf);
          const float2 sx01 = *(const float2*) &sh.k.sSx[cur][gi][tb0 + 2u * q_col];
          const float2 sx23 = *(const float2*) &sh.k.sSx[cur][gi][tb0 + 8u + 2u * q_col];
          sb[rn][0] = fmaf(sx01.x, (float) id[0], sb[rn][0]);
          sb[rn][1] = fmaf(sx01.y, (float) id[1], sb[rn][1]);
          sb[rn][2] = fmaf(sx01.x, (float) id[2], sb[rn][2]);
          sb[rn][3] = fmaf(sx01.y, (float) id[3], sb[rn][3]);
          sb[rn][4] = fmaf(sx23.x, (float) id[4], sb[rn][4]);
          sb[rn][5] = fmaf(sx23.y, (float) id[5], sb[rn][5]);
          sb[rn][6] = fmaf(sx23.x, (float) id[6], sb[rn][6]);
          sb[rn][7] = fmaf(sx23.y, (float) id[7], sb[rn][7]);
        }
      }
      if (is_blk_end) {
#pragma unroll
        for (int rn = 0; rn < RN; rn++) {
          const uint32_t tb0 = (uint32_t) rn * kTile;
          const float2 xs01 = *(const float2*) &sh.k.sXs[cur][tb0 + 2u * q_col];
          const float2 xs23 = *(const float2*) &sh.k.sXs[cur][tb0 + 8u + 2u * q_col];
          acc[rn][0] = fq4_blk_finish(acc[rn][0], d0, sb[rn][0], dm0, xs01.x), sb[rn][0] = 0.0f;
          acc[rn][1] = fq4_blk_finish(acc[rn][1], d0, sb[rn][1], dm0, xs01.y), sb[rn][1] = 0.0f;
          acc[rn][2] = fq4_blk_finish(acc[rn][2], d1, sb[rn][2], dm1, xs01.x), sb[rn][2] = 0.0f;
          acc[rn][3] = fq4_blk_finish(acc[rn][3], d1, sb[rn][3], dm1, xs01.y), sb[rn][3] = 0.0f;
          acc[rn][4] = fq4_blk_finish(acc[rn][4], d0, sb[rn][4], dm0, xs23.x), sb[rn][4] = 0.0f;
          acc[rn][5] = fq4_blk_finish(acc[rn][5], d0, sb[rn][5], dm0, xs23.y), sb[rn][5] = 0.0f;
          acc[rn][6] = fq4_blk_finish(acc[rn][6], d1, sb[rn][6], dm1, xs23.x), sb[rn][6] = 0.0f;
          acc[rn][7] = fq4_blk_finish(acc[rn][7], d1, sb[rn][7], dm1, xs23.y), sb[rn][7] = 0.0f;
        }
      }
    }

    if (st + 1u < n_stages) {
      const int nxt = cur ^ 1;
      const uint32_t ng0 = ((st + 1u) % kStagesPerBlk) * (uint32_t) GSTEP;
#pragma unroll
      for (uint32_t k = 0; k < kNVec; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * KS)) sh.k.sB[nxt][idx % (uint32_t) KS][idx / (uint32_t) KS] = p_xv[k];
      }
#pragma unroll
      for (uint32_t k = 0; k < kNSx; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * GSTEP)) sh.k.sSx[nxt][idx % (uint32_t) GSTEP][idx / (uint32_t) GSTEP] = p_sx[k];
      }
      if (ng0 + (uint32_t) GSTEP == kSubPerBlk && tid < (uint32_t) BN) sh.k.sXs[nxt][tid] = p_xs;
      __syncthreads();
    }
  }

  uint32_t ltile = 0;
  const int si = find_slice(ms, gtile, ltile);
  uint32_t ltile0 = 0;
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
      for (uint32_t k = 0; k < 2u; k++) {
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
      const uint32_t dt[4] = {tok_cta + (uint32_t) rn * kTile + 2u * q_col,
                              tok_cta + (uint32_t) rn * kTile + 2u * q_col + 1u,
                              tok_cta + (uint32_t) rn * kTile + 8u + 2u * q_col,
                              tok_cta + (uint32_t) rn * kTile + 8u + 2u * q_col + 1u};
      if (full_n || dt[0] < n_tok)
        y[(uint64_t) dt[0] * ys + r0 + g_row] = acc[rn][0], y[(uint64_t) dt[0] * ys + r0 + g_row + 8u] = acc[rn][2];
      if (full_n || dt[1] < n_tok)
        y[(uint64_t) dt[1] * ys + r0 + g_row] = acc[rn][1], y[(uint64_t) dt[1] * ys + r0 + g_row + 8u] = acc[rn][3];
      if (full_n || dt[2] < n_tok)
        y[(uint64_t) dt[2] * ys + r0 + g_row] = acc[rn][4], y[(uint64_t) dt[2] * ys + r0 + g_row + 8u] = acc[rn][6];
      if (full_n || dt[3] < n_tok)
        y[(uint64_t) dt[3] * ys + r0 + g_row] = acc[rn][5], y[(uint64_t) dt[3] * ys + r0 + g_row + 8u] = acc[rn][7];
    }
  }
}

// 1-pass Split-Wave Gate+Up+SwiGLU with native m16n8k32 Tensor Cores (0-spill, RN=1 verify, RN=2/4 prefill).
template <int RN, int GSTEP, int SWIZ>
__global__ __launch_bounds__(256) void fq4_gate_up_swiglu_split_cuda(
    const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu, uint32_t in_nb, uint32_t out_nb, uint32_t n_tok,
    const int8_t* __restrict__ iaq, const float* __restrict__ iasx, const float* __restrict__ iaxsum,
    int8_t* __restrict__ oaq, float* __restrict__ oasx, float* __restrict__ oaxsum_part) {
  constexpr int BN = RN * 16;
  constexpr int KS = GSTEP * 2;
  constexpr uint32_t kStagesPerBlk = kSubPerBlk / (uint32_t) GSTEP;
  constexpr uint32_t kNVec = (uint32_t) (BN * KS + 255u) / 256u;
  constexpr uint32_t kNSx = (uint32_t) (BN * GSTEP + 255u) / 256u;
  __shared__ union {
    struct {
      int4 sB[2][KS][BN + 1];
      float sSx[2][GSTEP][BN + 2];
      float sXs[2][BN + 2];
    } k;
    struct {
      float up[4][32][8];
      float sw_odd[2][32][8];
    } e;
  } sh;

  uint32_t bx = blockIdx.x, by = blockIdx.y;
  swizzle_cta<SWIZ>(bx, by);
  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u;
  const uint32_t g_row = lane >> 2, q_col = lane & 3u;
  const uint32_t is_up = wave >> 2, local_w = wave & 3u;
  const uint32_t gtile = bx * 4u + local_w;
  const uint32_t tok_cta = by * (uint32_t) BN;
  const uint32_t in_cols = in_nb * kGroup, in_ns = in_nb * kSubPerBlk;
  const uint32_t out_cols = out_nb * kGroup, out_ns = out_nb * kSubPerBlk;
  const bool full_n = tok_cta + (uint32_t) BN <= n_tok;
  const uint8_t* wp = (is_up ? wu : wg) + (uint64_t) gtile * in_nb * kTileBytes;
  const uint32_t sd_off0 = ((g_row & 1u) * 8u + (g_row >> 1)) * 4u;

  const uint32_t n_stages = in_nb * kStagesPerBlk;
#pragma unroll
  for (uint32_t k = 0; k < kNVec; k++) {
    const uint32_t idx = tid + k * 256u;
    if (idx < (uint32_t) (BN * KS)) {
      const uint32_t t_cta = idx / (uint32_t) KS, kk = idx % (uint32_t) KS, gt = tok_cta + t_cta;
      sh.k.sB[0][kk][t_cta] =
          (full_n || gt < n_tok) ? *(const int4*) (iaq + (uint64_t) gt * in_cols + kk * 16u) : make_int4(0, 0, 0, 0);
    }
  }
#pragma unroll
  for (uint32_t k = 0; k < kNSx; k++) {
    const uint32_t idx = tid + k * 256u;
    if (idx < (uint32_t) (BN * GSTEP)) {
      const uint32_t t_cta = idx / (uint32_t) GSTEP, gi = idx % (uint32_t) GSTEP, gt = tok_cta + t_cta;
      sh.k.sSx[0][gi][t_cta] = (full_n || gt < n_tok) ? iasx[(uint64_t) gt * in_ns + gi] : 0.0f;
    }
  }
  if constexpr (GSTEP == (int) kSubPerBlk) {
    if (tid < (uint32_t) BN) {
      const uint32_t gt = tok_cta + tid;
      sh.k.sXs[0][tid] = (full_n || gt < n_tok) ? iaxsum[(uint64_t) gt * in_nb] : 0.0f;
    }
  }
  __syncthreads();

  gl_f8 acc[RN] = {}, sb[RN] = {};
  for (uint32_t st = 0; st < n_stages; st++) {
    const int cur = (int) (st & 1u);
    const uint32_t b = st / kStagesPerBlk;
    const uint32_t g0 = (st % kStagesPerBlk) * (uint32_t) GSTEP;
    const uint64_t blk_off = (uint64_t) b * kTileBytes;
    const bool is_blk_end = (g0 + (uint32_t) GSTEP == kSubPerBlk);

    Fq4A32 af_all[GSTEP];
    float d0 = 0.0f, d1 = 0.0f, dm0 = 0.0f, dm1 = 0.0f;
    const uint8_t* wbase = wp + blk_off + g0 * 256u;
#pragma unroll
    for (uint32_t gi = 0; gi < (uint32_t) GSTEP; gi++) af_all[gi] = fq4_load_a32(wbase + gi * 256u, g_row, q_col);
    if (is_blk_end) {
      d0 = *(const float*) (wp + blk_off + 2048u + sd_off0);
      d1 = *(const float*) (wp + blk_off + 2048u + sd_off0 + 16u);
      dm0 = *(const float*) (wp + blk_off + 2112u + sd_off0);
      dm1 = *(const float*) (wp + blk_off + 2112u + sd_off0 + 16u);
    }

    int4 p_xv[kNVec];
    float p_sx[kNSx];
    float p_xs = 0.0f;
    if (st + 1u < n_stages) {
      const uint32_t nb_ = (st + 1u) / kStagesPerBlk;
      const uint32_t ng0 = ((st + 1u) % kStagesPerBlk) * (uint32_t) GSTEP;
      const uint32_t ncol0 = nb_ * kGroup + ng0 * 32u;
#pragma unroll
      for (uint32_t k = 0; k < kNVec; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * KS)) {
          const uint32_t t_cta = idx / (uint32_t) KS, kk = idx % (uint32_t) KS, gt = tok_cta + t_cta;
          p_xv[k] = (full_n || gt < n_tok) ? *(const int4*) (iaq + (uint64_t) gt * in_cols + ncol0 + kk * 16u)
                                           : make_int4(0, 0, 0, 0);
        }
      }
#pragma unroll
      for (uint32_t k = 0; k < kNSx; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * GSTEP)) {
          const uint32_t t_cta = idx / (uint32_t) GSTEP, gi = idx % (uint32_t) GSTEP, gt = tok_cta + t_cta;
          p_sx[k] = (full_n || gt < n_tok) ? iasx[(uint64_t) gt * in_ns + nb_ * kSubPerBlk + ng0 + gi] : 0.0f;
        }
      }
      if (ng0 + (uint32_t) GSTEP == kSubPerBlk && tid < (uint32_t) BN) {
        const uint32_t gt = tok_cta + tid;
        p_xs = (full_n || gt < n_tok) ? iaxsum[(uint64_t) gt * in_nb + nb_] : 0.0f;
      }
    }

#pragma unroll
    for (uint32_t gi = 0; gi < (uint32_t) GSTEP; gi++) {
      const Fq4A32 af = af_all[gi];
#pragma unroll
      for (int rn = 0; rn < RN; rn++) {
        const uint32_t tb0 = (uint32_t) rn * kTile;
        const Fq4B32 bf = fq4_load_b32_lds(&sh.k.sB[cur][gi * 2u][tb0], &sh.k.sB[cur][gi * 2u + 1u][tb0], lane);
        const gl_i8 id = fq4_mma_u8s8_k32(af, bf);
        const float2 sx01 = *(const float2*) &sh.k.sSx[cur][gi][tb0 + 2u * q_col];
        const float2 sx23 = *(const float2*) &sh.k.sSx[cur][gi][tb0 + 8u + 2u * q_col];
        sb[rn][0] = fmaf(sx01.x, (float) id[0], sb[rn][0]);
        sb[rn][1] = fmaf(sx01.y, (float) id[1], sb[rn][1]);
        sb[rn][2] = fmaf(sx01.x, (float) id[2], sb[rn][2]);
        sb[rn][3] = fmaf(sx01.y, (float) id[3], sb[rn][3]);
        sb[rn][4] = fmaf(sx23.x, (float) id[4], sb[rn][4]);
        sb[rn][5] = fmaf(sx23.y, (float) id[5], sb[rn][5]);
        sb[rn][6] = fmaf(sx23.x, (float) id[6], sb[rn][6]);
        sb[rn][7] = fmaf(sx23.y, (float) id[7], sb[rn][7]);
      }
    }

    if (is_blk_end) {
#pragma unroll
      for (int rn = 0; rn < RN; rn++) {
        const uint32_t tb0 = (uint32_t) rn * kTile;
        const float2 xs01 = *(const float2*) &sh.k.sXs[cur][tb0 + 2u * q_col];
        const float2 xs23 = *(const float2*) &sh.k.sXs[cur][tb0 + 8u + 2u * q_col];
        acc[rn][0] = fq4_blk_finish(acc[rn][0], d0, sb[rn][0], dm0, xs01.x), sb[rn][0] = 0.0f;
        acc[rn][1] = fq4_blk_finish(acc[rn][1], d0, sb[rn][1], dm0, xs01.y), sb[rn][1] = 0.0f;
        acc[rn][2] = fq4_blk_finish(acc[rn][2], d1, sb[rn][2], dm1, xs01.x), sb[rn][2] = 0.0f;
        acc[rn][3] = fq4_blk_finish(acc[rn][3], d1, sb[rn][3], dm1, xs01.y), sb[rn][3] = 0.0f;
        acc[rn][4] = fq4_blk_finish(acc[rn][4], d0, sb[rn][4], dm0, xs23.x), sb[rn][4] = 0.0f;
        acc[rn][5] = fq4_blk_finish(acc[rn][5], d0, sb[rn][5], dm0, xs23.y), sb[rn][5] = 0.0f;
        acc[rn][6] = fq4_blk_finish(acc[rn][6], d1, sb[rn][6], dm1, xs23.x), sb[rn][6] = 0.0f;
        acc[rn][7] = fq4_blk_finish(acc[rn][7], d1, sb[rn][7], dm1, xs23.y), sb[rn][7] = 0.0f;
      }
    }

    if (st + 1u < n_stages) {
      const int nxt = cur ^ 1;
      const uint32_t ng0 = ((st + 1u) % kStagesPerBlk) * (uint32_t) GSTEP;
#pragma unroll
      for (uint32_t k = 0; k < kNVec; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * KS)) sh.k.sB[nxt][idx % (uint32_t) KS][idx / (uint32_t) KS] = p_xv[k];
      }
#pragma unroll
      for (uint32_t k = 0; k < kNSx; k++) {
        const uint32_t idx = tid + k * 256u;
        if (idx < (uint32_t) (BN * GSTEP)) sh.k.sSx[nxt][idx % (uint32_t) GSTEP][idx / (uint32_t) GSTEP] = p_sx[k];
      }
      if (ng0 + (uint32_t) GSTEP == kSubPerBlk && tid < (uint32_t) BN) sh.k.sXs[nxt][tid] = p_xs;
      __syncthreads();
    }
  }

  __syncthreads();
#pragma unroll
  for (int rn = 0; rn < RN; rn++) {
    if (is_up) {
#pragma unroll
      for (int j = 0; j < 8; j++) sh.e.up[local_w][lane][j] = acc[rn][j];
    }
    __syncthreads();
    float sw[8];
    if (!is_up) {
#pragma unroll
      for (int j = 0; j < 8; j++) sw[j] = silu_f(acc[rn][j]) * sh.e.up[local_w][lane][j];
      if (local_w & 1u) {
#pragma unroll
        for (int j = 0; j < 8; j++) sh.e.sw_odd[local_w >> 1][lane][j] = sw[j];
      }
    }
    __syncthreads();
    if (!is_up && !(local_w & 1u)) {
      const uint32_t pair = local_w >> 1;
      const uint32_t sub_idx = bx * 2u + pair;
      float sw1[8];
#pragma unroll
      for (int j = 0; j < 8; j++) sw1[j] = sh.e.sw_odd[pair][lane][j];
      const uint32_t dt[4] = {tok_cta + (uint32_t) rn * kTile + 2u * q_col,
                              tok_cta + (uint32_t) rn * kTile + 2u * q_col + 1u,
                              tok_cta + (uint32_t) rn * kTile + 8u + 2u * q_col,
                              tok_cta + (uint32_t) rn * kTile + 8u + 2u * q_col + 1u};
      const int ia[4] = {0, 1, 4, 5}, ib[4] = {2, 3, 6, 7};
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const float r0 = sw[ia[e]], r1 = sw[ib[e]], r2 = sw1[ia[e]], r3 = sw1[ib[e]];
        const bool has_nan = any_nan32_g_cuda(r0, r1, r2, r3);
        const float am = max32_g_cuda(r0, r1, r2, r3);
        float sx = am > 0.0f ? am / 127.0f : 0.0f;
        const float inv_raw = am > 0.0f ? 127.0f / am : 0.0f;
        const bool sub_ovf = !isfinite(inv_raw);
        if (sub_ovf) sx = 0.0f;
        const float inv = (has_nan || sub_ovf) ? 0.0f : inv_raw;
        if (has_nan) sx = __builtin_nanf("");
        auto qclip = [&](float v) -> int8_t {
          int qi = inv > 0.0f ? (isfinite(v) ? (int) rintf(v * inv) : (v > 0.0f ? 127 : -127)) : 0;
          if (qi > 127) qi = 127;
          if (qi < -127) qi = -127;
          return (int8_t) qi;
        };
        const int8_t q0 = qclip(r0), q1 = qclip(r1), q2 = qclip(r2), q3 = qclip(r3);
        const float wsum = sx * (float) sum32_g_i32_cuda((int) q0, (int) q1, (int) q2, (int) q3);
        if (full_n || dt[e] < n_tok) {
          int8_t* qdst = oaq + (uint64_t) dt[e] * out_cols + (uint64_t) sub_idx * 32u;
          qdst[g_row] = q0;
          qdst[8u + g_row] = q1;
          qdst[16u + g_row] = q2;
          qdst[24u + g_row] = q3;
          if (g_row == 0u) {
            oasx[(uint64_t) dt[e] * out_ns + sub_idx] = sx;
            oaxsum_part[(uint64_t) dt[e] * out_ns + sub_idx] = wsum;
          }
        }
      }
    }
    __syncthreads();
  }
}

#endif  // defined(__CUDACC__)

#if defined(__CUDACC__)
static uint32_t fq4_sm_count() {
  static const uint32_t n = [] {
    int dev = 0, c = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&c, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || c <= 0)
      return 128u;
    return (uint32_t) c;
  }();
  return n;
}
#endif

#if defined(__CUDACC__)
constexpr bool kPacks = false;  // CUDA's own kernels read the wide layout
#else
constexpr bool kPacks = true;
#endif

static bool base_ok(uint32_t base, uint32_t nb) { return !base || (kPacks && base < 255u && nb % 2u == 0u); }

template <class F>
static auto with_layout(uint32_t base, F&& f) {
  if constexpr (kPacks)
    if (base) return f(std::true_type{});
  return f(std::false_type{});
}

template <bool PACKED>
static bool dispatch_fq4(const MultiSpec& ms, uint32_t total_tiles, uint32_t nb, const Fq4Act* act, uint32_t n,
                         cudaStream_t s) {
#if defined(__CUDACC__)
  if (n == 1u) {
    if (total_tiles < 1024u && nb >= 8u) {
      fq4_sudot4_cuda_m1_ks<8u><<<total_tiles, 256, 0, s>>>(ms, nb, act->q, act->sx, act->xsum);
      return ok();
    }
    if (total_tiles <= 1536u && nb >= 4u) {
      fq4_sudot4_cuda_m1_ks<4u><<<total_tiles, 128, 0, s>>>(ms, nb, act->q, act->sx, act->xsum);
      return ok();
    }
    const uint32_t blocks = (total_tiles + 1u) / 2u;
    fq4_sudot4_cuda_m1<<<blocks, 64, 0, s>>>(ms, nb, act->q, act->sx, act->xsum);
    return ok();
  }
  if (n <= 16u) {
    const uint32_t ks8_lim = fq4_sm_count() * 3u;
    if (total_tiles <= ks8_lim && nb >= 8u) {
      fq4_wmma_cuda_m16_ks<8u, 3u><<<total_tiles, 256, 0, s>>>(ms, nb, n, act->q, act->sx, act->xsum);
      return ok();
    }
    if (total_tiles < 1536u && nb >= 4u) {
      fq4_wmma_cuda_m16_ks<4u, 2u><<<total_tiles, 128, 0, s>>>(ms, nb, n, act->q, act->sx, act->xsum);
      return ok();
    }
    const uint32_t blocks = (total_tiles + 3u) / 4u;
    fq4_wmma_cuda_m16<<<blocks, 128, 0, s>>>(ms, nb, n, act->q, act->sx, act->xsum);
    return ok();
  }
  const uint32_t gx8 = (total_tiles + 7u) / 8u;
  const uint32_t nt64 = (n + 63u) / 64u;
  if (n <= 512u && (n <= 32u || gx8 * nt64 < fq4_sm_count() * 2u)) {
    const uint32_t nt_blks = (n + 31u) / 32u;
    if (nt_blks > launches::kMaxGridY) return false;
    const dim3 g(gx8, nt_blks);
    fq4_wmma_blds_cuda<2, 4, 8><<<g, 256, 0, s>>>(ms, nb, n, act->q, act->sx, act->xsum);
    return ok();
  }
  const uint32_t nt128 = (n + 127u) / 128u;
  if (n >= 256u && gx8 * nt128 >= fq4_sm_count()) {
    if (nt128 > launches::kMaxGridY) return false;
#if defined(GLIMMER_HAVE_SM120A)
    {
      Fq4TmaMatArgs ta{};
      ta.n_out = ms.n_out;
      ta.total_tiles = total_tiles;
      for (uint32_t i = 0; i < ms.n_out; i++) {
        ta.w[i] = ms.w[i];
        ta.rows[i] = (ms.tile_end[i] - ms.tile_base[i]) * kTile;
        ta.y[i] = ms.y[i];
        ta.ys[i] = ms.ys[i];
      }
      if (gl_fq4_tma_mat_sm120a(&ta, nb, n, act, s)) return true;
    }
#endif
    if (n > 256u && gx8 * nt128 >= fq4_sm_count() * 2u) {
      fq4_wmma_blds_cuda<8, 2, 16><<<dim3(gx8, nt128), 256, 0, s>>>(ms, nb, n, act->q, act->sx, act->xsum);
      return ok();
    }
  }
  if (nt64 > launches::kMaxGridY) return false;
  const dim3 g(gx8, nt64);
  fq4_wmma_blds_cuda<4, 4, 16><<<g, 256, 0, s>>>(ms, nb, n, act->q, act->sx, act->xsum);
  return ok();
#else
  if (n <= 16u) {
    const uint32_t blocks = (total_tiles + 3u) / 4u;
    fq4_wmma_blds_m16_kernel<PACKED, 4u, 4><<<blocks, 128, 0, s>>>(ms, nb, n, act->q, act->sx, act->xsum);
    return ok();
  }
  if (n <= 32u || (n > 64u && n <= 512u)) {
    const uint32_t nt_blks = (n + 31u) / 32u;
    if (nt_blks > launches::kMaxGridY) return false;
    const dim3 g((total_tiles + 7u) / 8u, nt_blks);
    fq4_wmma_blds_kernel<PACKED, 2, 4, 8><<<g, 256, 0, s>>>(ms, nb, n, act->q, act->sx, act->xsum);
    return ok();
  }
  const uint32_t nt64 = (n + 63u) / 64u;
  if (nt64 > launches::kMaxGridY) return false;
  fq4_wmma_blds_kernel<PACKED, 4, 4, 8><<<dim3((total_tiles + 7u) / 8u, nt64), 256, 0, s>>>(
      ms, nb, n, act->q, act->sx, act->xsum);
  return ok();
#endif
}

}  // namespace

extern "C" bool fq4_scan_q4k(const void* q4k, uint32_t rows, uint32_t cols, Fq4Scan* out, void* stream) {
  if (!q4k || !out || !rows || !cols || cols % kGroup) return false;
  const uint64_t nblk = (uint64_t) rows * (cols / kGroup);
  if (!launches::grid_ok(nblk)) return false;
  scan_q4k_kernel<<<grid(nblk), kThreads, 0, st(stream)>>>((const uint8_t*) q4k, nblk, out);
  return ok();
}

extern "C" uint32_t fq4_pack_base(const Fq4Scan* scan, uint32_t cols) {
  if (!scan || !scan->uniform || !scan->packs || !cols || cols % kGroup || !scan->e_min || scan->e_min > scan->e_max ||
      scan->e_max >= 255u || !base_ok(scan->e_min, cols / kGroup))
    return 0u;
  return scan->e_max - scan->e_min < (1u << fq4::kExpBits) ? scan->e_min : 0u;
}

extern "C" uint64_t fq4_mat_bytes(uint32_t base, uint32_t rows, uint32_t cols) {
  const uint32_t nb = cols / kGroup;
  return (rows / kTile) * (base ? fq4::Layout<true>::row_bytes(nb) : fq4::Layout<false>::row_bytes(nb));
}

extern "C" bool fq4_repack_q4k(const void* q4k, uint32_t rows, uint32_t cols, const Fq4Mat* dst, void* stream) {
  if (!q4k || !dst || !dst->w || q4k == dst->w || !rows || !cols || rows % kTile || cols % kGroup) return false;
  const uint32_t nt = rows / kTile, nb = cols / kGroup;
  if (nb > launches::kMaxGridY || !base_ok(dst->base, nb)) return false;
  with_layout(dst->base, [&](auto packed) {
    repack_q4k_kernel<decltype(packed)::value><<<dim3(nt, nb), 256, 0, st(stream)>>>((const uint8_t*) q4k, nb,
                                                                                    (uint8_t*) dst->w, dst->base);
  });
  return ok();
}

extern "C" bool fq4_quant_x(const float* x, uint32_t xs, uint32_t n, uint32_t cols, const Fq4Act* act, void* stream) {
  if (!x || !act || !act->q || !act->sx || !act->xsum || !n || !cols || cols % kGroup || act->cols != cols ||
      n > act->cap_rows || (n > 1 && xs < cols) || n > launches::kMaxGridY)
    return false;
  const uint32_t nb = cols / kGroup;
  quant_x_kernel<<<dim3(nb, n), 256, 0, st(stream)>>>(x, xs, nb, act->q, act->sx, act->xsum);
  return ok();
}

extern "C" bool fq4_rms_quant(const float* x, uint32_t xs, const float* w, float eps, uint32_t n, uint32_t cols,
                              float* y, uint32_t ys, const Fq4Act* act, void* stream) {
  if (!x || !n || !cols || cols % kGroup || cols > OPS_RMS_ADD_MAX_DIM || !std::isfinite(eps) || eps < 0.0f)
    return false;
  if (n > 1 && (xs < cols || (y && ys < cols))) return false;
  if (act && (!act->q || !act->sx || !act->xsum || act->cols != cols || n > act->cap_rows)) return false;
  if (!y && !act) return false;
  const uint32_t nb = cols / kGroup;
  rms_quant_kernel<<<n, 1024u, 0, st(stream)>>>(x, xs, w, eps, nb, y, ys, act ? act->q : nullptr,
                                                act ? act->sx : nullptr, act ? act->xsum : nullptr);
  return ok();
}

extern "C" bool fq4_post_add_pre(float* h, float* y, const float* w_post, float post_eps, const float* w_next,
                                 float pre_eps, uint32_t n, uint32_t cols, float* xn, const Fq4Act* act, void* x16,
                                 int32_t* overflow, float* tap_dst, uint32_t tap_stride, void* stream) {
  if (!h || !y || !w_post || !n || !cols || cols % kGroup || cols > OPS_RMS_ADD_MAX_DIM || !std::isfinite(post_eps) ||
      post_eps < 0.0f || !std::isfinite(pre_eps) || pre_eps < 0.0f)
    return false;
  if (act && (!w_next || !act->q || !act->sx || !act->xsum || act->cols != cols || n > act->cap_rows)) return false;
  if (x16 && (!w_next || !overflow)) return false;
  if (tap_dst && tap_stride < cols) return false;
  const uint32_t blocks = x16 ? (n + mm::kTile - 1u) / mm::kTile * mm::kTile : n;
  const uint32_t nb = cols / kGroup;
  post_add_pre_kernel<<<blocks, 1024u, 0, st(stream)>>>(
      h, y, w_post, post_eps, w_next, pre_eps, n, nb, xn, act ? act->q : nullptr, act ? act->sx : nullptr,
      act ? act->xsum : nullptr, (gl_f16*) x16, overflow, tap_dst, tap_stride);
  return ok();
}

extern "C" bool fq4_swiglu_quant(const float* gate, const float* up, uint32_t n, uint32_t cols, float* out,
                                 const Fq4Act* act, void* stream) {
  if (!gate || !up || !n || !cols || cols % kGroup || n > launches::kMaxGridY) return false;
  if (act && (!act->q || !act->sx || !act->xsum || act->cols != cols || n > act->cap_rows)) return false;
  if (!out && !act) return false;
  const uint32_t nb = cols / kGroup;
  swiglu_quant_kernel<<<dim3(nb, n), 256, 0, st(stream)>>>(gate, up, nb, out, act ? act->q : nullptr,
                                                           act ? act->sx : nullptr, act ? act->xsum : nullptr);
  return ok();
}

// the slices of one layout in one launch; none of them is nothing to do
template <bool PACKED>
static bool mat_launch(const Fq4Out* outs, uint32_t n_out, uint32_t nb, const Fq4Act* act, uint32_t n, cudaStream_t s) {
  MultiSpec ms{};
  uint32_t total_tiles = 0;
  for (uint32_t i = 0; i < n_out; i++) {
    if ((outs[i].w->base != 0u) != PACKED) continue;
    const uint32_t k = ms.n_out++;
    ms.w[k] = (const uint8_t*) outs[i].w->w;
    ms.base[k] = outs[i].w->base;
    ms.y[k] = outs[i].y;
    ms.ys[k] = outs[i].ys;
    ms.tile_base[k] = total_tiles;
    total_tiles += outs[i].rows / kTile;
    ms.tile_end[k] = total_tiles;
  }
  return !ms.n_out || dispatch_fq4<PACKED>(ms, total_tiles, nb, act, n, s);
}

extern "C" bool fq4_mat_multi(const Fq4Out* outs, uint32_t n_out, uint32_t cols, const Fq4Act* act, uint32_t n,
                              void* stream) {
  if (!outs || !n_out || n_out > FQ4_JOINT_MAX || !act || !act->q || !act->sx || !act->xsum || !n || !cols ||
      cols % kGroup || act->cols != cols || n > act->cap_rows)
    return false;
  const uint32_t nb = cols / kGroup;
  for (uint32_t i = 0; i < n_out; i++)
    if (!outs[i].w || !outs[i].w->w || !base_ok(outs[i].w->base, nb) || !outs[i].y || !outs[i].rows ||
        outs[i].rows % kTile || (n > 1 && outs[i].ys < outs[i].rows))
      return false;
  if constexpr (kPacks)
    if (!mat_launch<true>(outs, n_out, nb, act, n, st(stream))) return false;
  return mat_launch<false>(outs, n_out, nb, act, n, st(stream));
}

extern "C" bool fq4_mat(const Fq4Mat* w, uint32_t rows, uint32_t cols, const Fq4Act* act, uint32_t n, float* y,
                        uint32_t ys, void* stream) {
  const Fq4Out o = {w, rows, y, ys};
  return fq4_mat_multi(&o, 1, cols, act, n, stream);
}

#if !defined(__CUDACC__)
template <bool PACKED>
static bool gate_up_launch(const Fq4Mat* gate, const Fq4Mat* up, uint32_t ob, uint32_t nb, const Fq4Act* in,
                           uint32_t n, const Fq4Act* out, cudaStream_t s) {
  const uint8_t *wg = (const uint8_t*) gate->w, *wu = (const uint8_t*) up->w;
  const uint32_t bg = gate->base, bu = up->base;
  const uint32_t nt32 = (n + 31u) / 32u, nt64 = (n + 63u) / 64u;
  const uint64_t tot = (uint64_t) n * ob;
  const bool narrow = n <= 16u;
  if (nt32 > launches::kMaxGridY || !launches::grid_ok(tot)) return false;
  if (out->part && (PACKED || !narrow)) {
    if (narrow)
      fq4_gate_up_swiglu_split<PACKED, 1, 4, 1><<<dim3(ob * 4u, 1u), 256, 0, s>>>(
          wg, wu, bg, bu, nb, ob, n, in->q, in->sx, in->xsum, out->q, out->sx, out->part);
    else if (n <= 32u || (n > 64u && n <= 512u))
      fq4_gate_up_swiglu_split<PACKED, 2, 4, 16><<<dim3(ob * 4u, nt32), 256, 0, s>>>(
          wg, wu, bg, bu, nb, ob, n, in->q, in->sx, in->xsum, out->q, out->sx, out->part);
    else
      fq4_gate_up_swiglu_split<PACKED, 4, 4, 16><<<dim3(ob * 4u, nt64), 256, 0, s>>>(
          wg, wu, bg, bu, nb, ob, n, in->q, in->sx, in->xsum, out->q, out->sx, out->part);
    if (!ok()) return false;
    sum8_xsum_kernel<<<grid(tot), 256, 0, s>>>(out->part, tot, out->xsum);
  } else if (n == 1u) {
    fq4_gate_up_swiglu_sudot4<PACKED, 1><<<ob, 256, 0, s>>>(wg, wu, bg, bu, nb, ob, in->q, in->sx, in->xsum, out->q,
                                                            out->sx, out->xsum);
  } else if (narrow) {
    fq4_gate_up_swiglu_wmma<PACKED, 1, 1><<<dim3(ob, 1u), 256, 0, s>>>(wg, wu, bg, bu, nb, ob, n, in->q, in->sx,
                                                                      in->xsum, out->q, out->sx, out->xsum);
  } else {
    fq4_gate_up_swiglu_wmma<PACKED, 2, 8><<<dim3(ob, nt32), 256, 0, s>>>(wg, wu, bg, bu, nb, ob, n, in->q, in->sx,
                                                                         in->xsum, out->q, out->sx, out->xsum);
  }
  return ok();
}
#endif

extern "C" bool fq4_gate_up_swiglu(const Fq4Mat* gate, const Fq4Mat* up, uint32_t rows, uint32_t cols,
                                   const Fq4Act* in_act, uint32_t n, const Fq4Act* out_act, void* stream) {
  if (!gate || !up || !in_act || !out_act || !in_act->q || !in_act->sx || !in_act->xsum || !out_act->q ||
      !out_act->sx || !out_act->xsum || !n || !rows || !cols || rows % kGroup || cols % kGroup || in_act->cols != cols ||
      out_act->cols != rows || n > in_act->cap_rows || n > out_act->cap_rows)
    return false;
  if (!gate->w || !up->w || !gate->base != !up->base || !base_ok(gate->base, cols / kGroup) ||
      !base_ok(up->base, cols / kGroup))
    return false;
  const uint32_t ob = rows / kGroup;
#if defined(__CUDACC__)
  const void *wg = gate->w, *wu = up->w;
  if (n == 1u) {
    if (out_act->part) {
      const uint64_t tot = (uint64_t) ob;
      if (!launches::grid_ok(tot)) return false;
      fq4_gate_up_swiglu_sudot4_split_cuda<<<ob * 8u, 256, 0, st(stream)>>>(
          (const uint8_t*) wg, (const uint8_t*) wu, cols / kGroup, in_act->q, in_act->sx, in_act->xsum, out_act->q,
          out_act->sx, out_act->part);
      if (!ok()) return false;
      sum8_xsum_kernel<<<grid(tot), 256, 0, st(stream)>>>(out_act->part, tot, out_act->xsum);
      return ok();
    }
    fq4_gate_up_swiglu_sudot4<false, 1><<<ob, 256, 0, st(stream)>>>(
        (const uint8_t*) wg, (const uint8_t*) wu, 0u, 0u, cols / kGroup, ob, in_act->q, in_act->sx, in_act->xsum,
        out_act->q, out_act->sx, out_act->xsum);
    return ok();
  }
  if (out_act->part) {
    const uint64_t tot = (uint64_t) n * ob;
    if (!launches::grid_ok(tot)) return false;
    if (n <= 16u) {
      fq4_gate_up_swiglu_split_cuda<1, 4, 16><<<dim3(ob * 4u, 1u), 256, 0, st(stream)>>>(
          (const uint8_t*) wg, (const uint8_t*) wu, cols / kGroup, ob, n, in_act->q, in_act->sx, in_act->xsum,
          out_act->q, out_act->sx, out_act->part);
    } else if (n <= 32u) {
      const uint32_t nt_blks = (n + 31u) / 32u;
      if (nt_blks > launches::kMaxGridY) return false;
      fq4_gate_up_swiglu_split_cuda<2, 4, 16><<<dim3(ob * 4u, nt_blks), 256, 0, st(stream)>>>(
          (const uint8_t*) wg, (const uint8_t*) wu, cols / kGroup, ob, n, in_act->q, in_act->sx, in_act->xsum,
          out_act->q, out_act->sx, out_act->part);
    } else {
      bool tma_done = false;
#if defined(GLIMMER_HAVE_SM120A)
      const uint32_t nt128 = (n + 127u) / 128u;
      if (n >= 128u && (ob * 4u) * nt128 >= fq4_sm_count() && nt128 <= launches::kMaxGridY)
        tma_done = gl_fq4_tma_gate_up_sm120a(wg, wu, cols / kGroup, ob, n, in_act, out_act, stream);
#endif
      if (!tma_done) {
        const uint32_t nt_blks = (n + 63u) / 64u;
        if (nt_blks > launches::kMaxGridY) return false;
        fq4_gate_up_swiglu_split_cuda<4, 4, 16><<<dim3(ob * 4u, nt_blks), 256, 0, st(stream)>>>(
            (const uint8_t*) wg, (const uint8_t*) wu, cols / kGroup, ob, n, in_act->q, in_act->sx, in_act->xsum,
            out_act->q, out_act->sx, out_act->part);
      }
    }
    if (!ok()) return false;
    sum8_xsum_kernel<<<grid(tot), 256, 0, st(stream)>>>(out_act->part, tot, out_act->xsum);
    return ok();
  }
  if (n <= 16u) {
    fq4_gate_up_swiglu_wmma<false, 1, 1><<<dim3(ob, 1u), 256, 0, st(stream)>>>(
        (const uint8_t*) wg, (const uint8_t*) wu, 0u, 0u, cols / kGroup, ob, n, in_act->q, in_act->sx,
        in_act->xsum, out_act->q, out_act->sx, out_act->xsum);
    return ok();
  }
  const uint32_t nt_blks = (n + 31u) / 32u;
  if (nt_blks > launches::kMaxGridY) return false;
  fq4_gate_up_swiglu_wmma<false, 2, 8><<<dim3(ob, nt_blks), 256, 0, st(stream)>>>(
      (const uint8_t*) wg, (const uint8_t*) wu, 0u, 0u, cols / kGroup, ob, n, in_act->q, in_act->sx,
      in_act->xsum, out_act->q, out_act->sx, out_act->xsum);
  return ok();
#else
  return with_layout(gate->base, [&](auto packed) {
    return gate_up_launch<decltype(packed)::value>(gate, up, ob, cols / kGroup, in_act, n, out_act, st(stream));
  });
#endif
}

extern "C" bool mg_qk_rope_kv_runs(const MgKvRun* runs, uint32_t n_runs, uint32_t heads, uint32_t kv_heads,
                                   uint32_t head_dim, const float* wq, const float* wk, float eps, bool is_swa,
                                   float rope_base, uint32_t kv_fmt, uint32_t ring_slots, uint32_t page_size,
                                   void* stream) {
  if (!runs || !n_runs || !heads || !kv_heads || head_dim != kHead || !wq || !wk || !std::isfinite(eps) || eps < 0.0f)
    return false;
  if (kv_fmt != ATTN_ROWS_F16 && kv_fmt != ATTN_ROWS_Q8_0 && kv_fmt != ATTN_ROWS_Q4_1) return false;
  if (is_swa && (!ring_slots || !std::isfinite(rope_base) || !(rope_base > 1.0f))) return false;
  uint32_t page_shift = 0;
  if (!is_swa && page_size) {
    if ((page_size & (page_size - 1u)) != 0u) return false;
    while ((1u << page_shift) < page_size) page_shift++;
  }
  const MgInvFreq freq = is_swa ? mg_inv_freq(rope_base) : MgInvFreq{};
  for (uint32_t at = 0; at < n_runs; at += kKvRunsMax) {
    MgKvRunBatch b{};
    const uint32_t cnt = n_runs - at < kKvRunsMax ? n_runs - at : kKvRunsMax;
    uint32_t max_t = 0;
    for (uint32_t i = 0; i < cnt; i++) {
      b.r[i] = runs[at + i];
      if (!b.r[i].q || !b.r[i].k || !b.r[i].v || !b.r[i].k_cache || !b.r[i].v_cache || b.r[i].pos0 < 0) return false;
      if (b.r[i].n_tok > max_t) max_t = b.r[i].n_tok;
    }
    if (!max_t) continue;
    if (max_t * cnt >= 4u) {
      mg_qk_rope_kv_fast_kernel<<<dim3(max_t, cnt), 256, 0, st(stream)>>>(
          b, heads, kv_heads, wq, wk, eps, is_swa, freq, kv_fmt, ring_slots, page_shift);
    } else {
      mg_qk_rope_kv_kernel<<<dim3(max_t, heads + kv_heads, cnt), kHalf, 0, st(stream)>>>(
          b, heads, kv_heads, wq, wk, eps, is_swa, freq, kv_fmt, ring_slots, page_shift);
    }
    if (!ok()) return false;
  }
  return true;
}

extern "C" bool mg_qk_rope_kv_ctrl(const MgKvCtrl* ctrl, uint32_t heads, uint32_t kv_heads, uint32_t head_dim,
                                   const float* wq, const float* wk, float eps, bool is_swa, float rope_base,
                                   uint32_t kv_fmt, uint32_t ring_slots, uint32_t page_size, void* stream) {
  if (!ctrl || !ctrl->n_runs || !ctrl->max_tok || !ctrl->q || !ctrl->k || !ctrl->v || !ctrl->pos0 || !ctrl->off ||
      !ctrl->len || !heads || !kv_heads || head_dim != kHead || !wq || !wk || !std::isfinite(eps) || eps < 0.0f)
    return false;
  if (kv_fmt != ATTN_ROWS_F16 && kv_fmt != ATTN_ROWS_Q8_0 && kv_fmt != ATTN_ROWS_Q4_1) return false;
  if (is_swa) {
    if (!ring_slots || !std::isfinite(rope_base) || !(rope_base > 1.0f) || !ctrl->swa_k_slab || !ctrl->swa_v_slab ||
        !ctrl->swa_layer_bytes)
      return false;
  } else if (!ctrl->global_kc || !ctrl->global_vc || (page_size && !ctrl->pages)) {
    return false;
  }
  uint32_t page_shift = 0;
  if (!is_swa && page_size) {
    if ((page_size & (page_size - 1u)) != 0u) return false;
    while ((1u << page_shift) < page_size) page_shift++;
  }
  const MgInvFreq freq = is_swa ? mg_inv_freq(rope_base) : MgInvFreq{};
  if (ctrl->max_tok >= 8u) {
    mg_qk_rope_kv_fast_ctrl_kernel<<<dim3(ctrl->max_tok, ctrl->n_runs), 256, 0, st(stream)>>>(
        *ctrl, heads, kv_heads, wq, wk, eps, is_swa, freq, kv_fmt, ring_slots, page_shift);
  } else {
    mg_qk_rope_kv_ctrl_kernel<<<dim3(ctrl->max_tok, heads + kv_heads, ctrl->n_runs), kHalf, 0, st(stream)>>>(
        *ctrl, heads, kv_heads, wq, wk, eps, is_swa, freq, kv_fmt, ring_slots, page_shift);
  }
  return ok();
}

extern "C" bool mg_scale_softcap(float* x, uint64_t n, float scale, float cap, void* stream) {
  if (!x || !std::isfinite(scale) || !std::isfinite(cap) || cap < 0.0f) return false;
  if (!n) return true;
  if (!launches::grid_ok(n)) return false;
  scale_softcap_kernel<<<grid(n), kThreads, 0, st(stream)>>>(x, n, scale, cap);
  return ok();
}
