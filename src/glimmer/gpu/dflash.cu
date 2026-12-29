/* SPDX-License-Identifier: MIT */
// DFlash2's drafter's own steps (src/glimmer/gpu/q4x_ops.h's q4x_df_*), F32: its rope, its grouped dynamic
// convolution, its context ring, its windowed attention, its top-k and its candidate selector
#if defined(__clang__)
#pragma clang fp contract(off)
#endif /* each sum in the order its contract writes: the references' bits */
#include <climits>
#include <cmath>

#include "block.h"
#include "launch.h"
#include "quant.h"
#include "round.h"
#include "x16side.h"

extern "C" {
#include "mm.h"
#include "ops.h"
#include "q4x_ops.h"
#include "qtype.h"
}

namespace {

using launches::kThreads;
using launches::grid;
using launches::st;
using launches::ok;

constexpr uint32_t kHalf = Q4X_DF_HEAD / 2;
constexpr uint32_t kRopeHeadsPerBlock = 4;

// host-precomputed inv_freq = (float)(1.0 / pow((double)base, 2.0 * d / 128)): eliminates GPU FP64 pow per launch
struct DfInvFreq {
  float f[kHalf];
};

static inline DfInvFreq df_inv_freq(float base) {
  thread_local uint32_t cached_bits = 0;
  thread_local bool has_cache = false;
  thread_local DfInvFreq cached{};
  uint32_t bits = 0;
  __builtin_memcpy(&bits, &base, sizeof bits);
  if (!has_cache || cached_bits != bits) {
    for (uint32_t d = 0; d < kHalf; d++)
      cached.f[d] = (float) (1.0 / std::pow((double) base, 2.0 * d / Q4X_DF_HEAD));
    cached_bits = bits;
    has_cache = true;
  }
  return cached;
}

// 2D (tokens, head-groups): computes sin/cos once per kRopeHeadsPerBlock heads (4x fewer trig calls)
__global__ __launch_bounds__(kHalf) void rope_kernel(float* __restrict__ x, uint32_t n_tok, uint32_t heads,
                                                     uint32_t stride, const int32_t* __restrict__ pos, int32_t pos0,
                                                     DfInvFreq freq) {
  const uint32_t d = threadIdx.x, h0 = blockIdx.x * kRopeHeadsPerBlock;
  const float inv = freq.f[d];
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    const int32_t p = pos ? pos[t] : pos0 + (int32_t) t;
    const float a = (float) p * inv;
    const float c = cosf(a), s = sinf(a);
    float* row = x + (uint64_t) t * stride;
#pragma unroll
    for (uint32_t j = 0; j < kRopeHeadsPerBlock; j++) {
      const uint32_t h = h0 + j;
      if (h >= heads) break;
      float* v = row + (uint64_t) h * Q4X_DF_HEAD;
      const float x1 = v[d], x2 = v[d + kHalf];
      v[d] = x1 * c - x2 * s, v[d + kHalf] = x2 * c + x1 * s;
    }
  }
}

// 3D (dim, block_tok, lanes): resets causal history independently per lane, zero 64-bit div/mod
__global__ __launch_bounds__(kThreads) void conv_lanes_kernel(const float* __restrict__ x, uint32_t block, uint32_t dim,
                                                              uint32_t group, const float* __restrict__ base,
                                                              const float* __restrict__ dyn, uint32_t dyn_stride,
                                                              float* __restrict__ y) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= dim) return;
  const uint32_t t = blockIdx.y, ln = blockIdx.z;
  const uint32_t groups = dim / group, grp = c / group;
  const uint64_t row0 = (uint64_t) ln * block;
  const uint64_t row = row0 + t;
  const float* drow = dyn + row * dyn_stride;
  float z = 0.0f;
  for (uint32_t off = 0; off < 2; off++) {
    const float v = t >= off ? x[(row - off) * dim + c] : 0.0f;
    z = z + base[(uint64_t) off * dim + c] * v;
    z = z + drow[(uint64_t) off * groups + grp] * v;
  }
  y[row * dim + c] = z;
}

// 2D (dim, ceil16(lanes * block)): fused grouped causal conv + tiled f16 side output (0-ULP vs conv_lanes + mm_x16)
__global__ __launch_bounds__(kThreads) void conv_lanes_x16_kernel(const float* __restrict__ x, uint32_t total,
                                                                  uint32_t block, uint32_t dim, uint32_t group,
                                                                  const float* __restrict__ base,
                                                                  const float* __restrict__ dyn, uint32_t dyn_stride,
                                                                  float* __restrict__ y, Q4xX16 side) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= dim) return;
  const uint32_t row = blockIdx.y;
  if (row >= total) {
    x16_side_rc(side, row, c, 0.0f);
    return;
  }
  const uint32_t t = row % block;
  const uint32_t groups = dim / group, grp = c / group;
  const float* drow = dyn + (uint64_t) row * dyn_stride;
  float z = 0.0f;
  for (uint32_t off = 0; off < 2; off++) {
    const float v = t >= off ? x[(uint64_t) (row - off) * dim + c] : 0.0f;
    z = z + base[(uint64_t) off * dim + c] * v;
    z = z + drow[(uint64_t) off * groups + grp] * v;
  }
  if (y) y[(uint64_t) row * dim + c] = z;
  x16_side_rc(side, row, c, z);
}

// 1-block/row fused grouped causal conv + residual add (h += z) + optional RMS norm (-> xn and/or tiled f16 side x16).
// Matches q4x_df_conv_lanes + ops_rms_add_rms[_x16] bit-for-bit (0-ULP). When SKIP_ANCHOR is true, row t == 0 of each
// lane still updates h in place and is omitted from compacted xn / x16 outputs (out_rows = lanes * (block - 1)).
constexpr uint32_t kConvRmsNarrow = 8;  // dim <= 2048
constexpr uint32_t kConvRmsWide = 28;   // dim <= OPS_RMS_ADD_MAX_DIM (7168)
static_assert(kConvRmsWide * kThreads == OPS_RMS_ADD_MAX_DIM, "conv_add_rms width matches ops_rms_add_rms");

template <bool X16, bool SKIP_ANCHOR, uint32_t REGS>
__global__ __launch_bounds__(kThreads) void conv_add_rms_kernel(const float* __restrict__ x, uint32_t total,
                                                                uint32_t out_rows, uint32_t block, uint32_t dim,
                                                                uint32_t group, const float* __restrict__ base,
                                                                const float* __restrict__ dyn, uint32_t dyn_stride,
                                                                float* __restrict__ h, const float* __restrict__ w_next,
                                                                float eps, float* __restrict__ xn, Q4xX16 side) {
  if constexpr (X16) {
    if (blockIdx.x >= total) {
      const uint32_t pad_row = out_rows + (blockIdx.x - total);
      for (uint32_t i = threadIdx.x; i < dim; i += kThreads) x16_side_rc(side, pad_row, i, 0.0f);
      return;
    }
  }
  __shared__ float lds[kThreads];
  const uint32_t row = blockIdx.x;
  const uint32_t ln = row / block, t = row % block;
  const uint32_t groups = dim / group;
  const float* a0 = x + (uint64_t) row * dim;
  const float* a1 = t > 0u ? x + (uint64_t) (row - 1u) * dim : nullptr;
  const float* drow = dyn + (uint64_t) row * dyn_stride;
  float* hr = h + (uint64_t) row * dim;
  float hv[REGS];
  float ss2 = 0.0f;
#pragma unroll
  for (uint32_t j = 0; j < REGS; j++) {
    const uint32_t c = threadIdx.x + j * kThreads;
    if (c < dim) {
      const float v0 = a0[c];
      const float v1 = a1 ? a1[c] : 0.0f;
      const uint32_t grp = c / group;
      float z = 0.0f;
      z = z + base[c] * v0;
      z = z + drow[grp] * v0;
      z = z + base[(uint64_t) dim + c] * v1;
      z = z + drow[(uint64_t) groups + grp] * v1;
      const float nv = hr[c] + z;
      hv[j] = nv;
      hr[c] = nv;
      ss2 += nv * nv;
    }
  }
  if (!w_next) return;
  if constexpr (SKIP_ANCHOR) {
    if (t == 0u) return;
  }
  const float r = 1.0f / sqrtf(block_sum<kThreads>(ss2, lds) / (float) dim + eps);
  const uint32_t out_row = SKIP_ANCHOR ? (ln * (block - 1u) + (t - 1u)) : row;
  float* xr = xn ? xn + (uint64_t) out_row * dim : nullptr;
  if (w_next) {
#pragma unroll
    for (uint32_t j = 0; j < REGS; j++) {
      const uint32_t c = threadIdx.x + j * kThreads;
      if (c < dim) {
        const float ov = (hv[j] * r) * w_next[c];
        if (xr) xr[c] = ov;
        if constexpr (X16) x16_side_rc(side, out_row, c, ov);
      }
    }
  }
}

// 1024-thread (4x256 parallel-load, zero-spill, 0-ULP bit-exact to 256-thread block_sum) wide conv+add+RMSNorm.
template <bool X16, bool SKIP_ANCHOR>
__global__ __launch_bounds__(1024, 1) void conv_add_rms_wide_kernel(
    const float* __restrict__ x, uint32_t total, uint32_t out_rows, uint32_t block, uint32_t dim, uint32_t group,
    const float* __restrict__ base, const float* __restrict__ dyn, uint32_t dyn_stride, float* __restrict__ h,
    const float* __restrict__ w_next, float eps, float* __restrict__ xn, Q4xX16 side) {
  constexpr uint32_t kPerT = (kConvRmsWide + 3u) / 4u;
  const uint32_t tid = threadIdx.x, sub_g = tid >> 8, lt = tid & 255u;
  if constexpr (X16) {
    if (blockIdx.x >= total) {
      const uint32_t pad_row = out_rows + (blockIdx.x - total);
      for (uint32_t c = tid; c < dim; c += 1024u) x16_side_rc(side, pad_row, c, 0.0f);
      return;
    }
  }
  __shared__ float sh_sq[kConvRmsWide][256];
  __shared__ float lds[256];
  __shared__ float sh_r;
  const uint32_t row = blockIdx.x;
  const uint32_t ln = row / block, t = row % block;
  const uint32_t groups = dim / group;
  const float* a0 = x + (uint64_t) row * dim;
  const float* a1 = t > 0u ? x + (uint64_t) (row - 1u) * dim : nullptr;
  const float* drow = dyn + (uint64_t) row * dyn_stride;
  float* hr = h + (uint64_t) row * dim;
  float hv[kPerT], wn_r[kPerT];
  const uint32_t nb_blk = (dim + kThreads - 1u) / kThreads;
#pragma unroll
  for (uint32_t k = 0; k < kPerT; k++) {
    const uint32_t j = sub_g + k * 4u;
    const uint32_t c = lt + j * kThreads;
    if (c < dim) {
      const float v0 = a0[c];
      const float v1 = a1 ? a1[c] : 0.0f;
      const uint32_t grp = c / group;
      float z = 0.0f;
      z = z + base[c] * v0;
      z = z + drow[grp] * v0;
      z = z + base[(uint64_t) dim + c] * v1;
      z = z + drow[(uint64_t) groups + grp] * v1;
      const float nv = hr[c] + z;
      hv[k] = nv;
      hr[c] = nv;
      wn_r[k] = w_next ? w_next[c] : 0.0f;
      sh_sq[j][lt] = nv * nv;
    }
  }
  if (!w_next) return;
  if constexpr (SKIP_ANCHOR) {
    if (t == 0u) return;
  }
  __syncthreads();
  if (tid < 256u) {
    float ss2 = 0.0f;
    for (uint32_t j = 0; j < nb_blk; j++) {
      if (tid + j * kThreads < dim) ss2 += sh_sq[j][tid];
    }
    lds[tid] = ss2;
  }
  __syncthreads();
  if (tid < 32u) {
    float u = ((lds[tid] + lds[tid + 128u]) + (lds[tid + 64u] + lds[tid + 192u])) +
              ((lds[tid + 32u] + lds[tid + 160u]) + (lds[tid + 96u] + lds[tid + 224u]));
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) u += gl_shfl_down(u, s, 32);
    if (tid == 0u) sh_r = 1.0f / sqrtf(u / (float) dim + eps);
  }
  __syncthreads();
  const float r = sh_r;
  const uint32_t out_row = SKIP_ANCHOR ? (ln * (block - 1u) + (t - 1u)) : row;
  float* xr = xn ? xn + (uint64_t) out_row * dim : nullptr;
#pragma unroll
  for (uint32_t k = 0; k < kPerT; k++) {
    const uint32_t j = sub_g + k * 4u;
    const uint32_t c = lt + j * kThreads;
    if (c < dim) {
      const float ov = (hv[k] * r) * wn_r[k];
      if (xr) xr[c] = ov;
      if constexpr (X16) x16_side_rc(side, out_row, c, ov);
    }
  }
}

__global__ __launch_bounds__(kThreads) void ring_kernel(float* ring, uint32_t ring_rows, const float* x, uint32_t n,
                                                        uint32_t row, int32_t pos0) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) n * row) return;
  const uint64_t t = i / row, d = i % row;
  if (n > ring_rows && t < n - ring_rows) return; /* its slot a newer row's: written once, by the newest */
  ring[(((uint64_t) pos0 + t) % ring_rows) * row + d] = x[i];
}

struct RingRuns {
  Q4xDfRingRun r[Q4X_DF_RING_RUNS];
};

__global__ __launch_bounds__(kThreads) void ring_runs_kernel(RingRuns rr, const float* k, const float* v,
                                                             uint32_t row) {
  const Q4xDfRingRun& rn = rr.r[blockIdx.y];
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) rn.n * row) return;
  const uint64_t t = i / row, d = i % row;
  if (rn.n > rn.ring_rows && t < rn.n - rn.ring_rows) return;
  const uint64_t dst = (((uint64_t) rn.pos0 + t) % rn.ring_rows) * row + d;
  const uint64_t src = ((uint64_t) rn.t0 + t) * row + d;
  rn.rk[dst] = k[src];
  rn.rv[dst] = v[src];
}

__device__ inline float head_rms_inv(float x1, float x2, float eps, float* lds) {
  const uint32_t d = threadIdx.x;
  float ss = x1 * x1 + x2 * x2;  // exact s = 64 step of block_sum<256> on 128 values
  if (d >= 32) lds[d - 32] = ss;
  __syncthreads();
  if (d < 32) {
    ss += lds[d];  // exact s = 32 step
    ss += gl_shfl_down(ss, 16, 32);
    ss += gl_shfl_down(ss, 8, 32);
    ss += gl_shfl_down(ss, 4, 32);
    ss += gl_shfl_down(ss, 2, 32);
    ss += gl_shfl_down(ss, 1, 32);
    if (d == 0) lds[0] = 1.0f / sqrtf(ss / (float) Q4X_DF_HEAD + eps);
  }
  __syncthreads();
  const float r = lds[0];
  __syncthreads();
  return r;
}

constexpr uint32_t kQkHeadsPerBlock = 4;

__global__ __launch_bounds__(kHalf) void qk_rms_rope_kernel(float* q, float* k, uint32_t hq, uint32_t hk,
                                                            uint32_t q_stride, uint32_t k_stride, const float* wq,
                                                            const float* wk, float eps, const int32_t* pos,
                                                            int32_t pos0, DfInvFreq freq) {
  __shared__ float lds[32];
  const uint32_t d = threadIdx.x, t = blockIdx.x, h0 = blockIdx.y * kQkHeadsPerBlock;
  const int32_t p = pos ? pos[t] : pos0 + (int32_t) t;
  const float a = (float) p * freq.f[d];
  const float c = cosf(a), s = sinf(a);
  const uint32_t total = hq + hk;
#pragma unroll
  for (uint32_t j = 0; j < kQkHeadsPerBlock; j++) {
    const uint32_t h = h0 + j;
    if (h >= total) break;
    const bool is_q = h < hq;
    float* v = is_q ? q + (uint64_t) t * q_stride + (uint64_t) h * Q4X_DF_HEAD
                    : k + (uint64_t) t * k_stride + (uint64_t) (h - hq) * Q4X_DF_HEAD;
    const float* w = is_q ? wq : wk;
    const float x1 = v[d], x2 = v[d + kHalf];
    const float r = head_rms_inv(x1, x2, eps, lds);
    const float nx1 = (x1 * r) * w[d], nx2 = (x2 * r) * w[d + kHalf];
    v[d] = nx1 * c - nx2 * s;
    v[d + kHalf] = nx2 * c + nx1 * s;
  }
}

constexpr uint32_t kSeedTokPerBlock = 8;

__global__ __launch_bounds__(kHalf) void k_rms_rope_ring_f16_kernel(RingRuns rr, const float* k, const float* v,
                                                                    uint32_t hk, uint32_t kv_stride, const float* wk,
                                                                    float eps, DfInvFreq freq, int32_t* overflow) {
  __shared__ float lds[32];
  const Q4xDfRingRun& rn = rr.r[blockIdx.y];
  const uint32_t d = threadIdx.x;
  const uint32_t t_base = blockIdx.x * kSeedTokPerBlock;
  if (t_base >= rn.n) return;
  const uint32_t skip = rn.n > rn.ring_rows ? rn.n - rn.ring_rows : 0u;
  if (t_base + kSeedTokPerBlock <= skip) return;
  const float inv = freq.f[d];
  const float wd0 = wk[d], wd1 = wk[d + kHalf];
  gl_f16* rk = (gl_f16*) rn.rk;
  gl_f16* rv = (gl_f16*) rn.rv;
  const uint32_t t_end = t_base + kSeedTokPerBlock < rn.n ? t_base + kSeedTokPerBlock : rn.n;
  const uint32_t t_start = t_base < skip ? skip : t_base;
  bool over = false;  // a value past f16's range (or NaN): the drafter's flag, as mm_x16's
  for (uint32_t t = t_start; t < t_end; t++) {
    const float a = (float) (rn.pos0 + (int32_t) t) * inv;
    const float c = cosf(a), s = sinf(a);
    const uint64_t src_row = ((uint64_t) rn.t0 + t) * kv_stride;
    const uint64_t dst_row = (((uint64_t) rn.pos0 + t) % rn.ring_rows) * kv_stride;
    for (uint32_t h = 0; h < hk; h++) {
      const uint64_t h_off = (uint64_t) h * Q4X_DF_HEAD;
      const float* ks = k + src_row + h_off;
      const float x1 = ks[d], x2 = ks[d + kHalf];
      const float r = head_rms_inv(x1, x2, eps, lds);
      const float nx1 = (x1 * r) * wd0, nx2 = (x2 * r) * wd1;
      float rk0 = nx1 * c - nx2 * s, rk1 = nx2 * c + nx1 * s;
      gl_keep(rk0);
      gl_keep(rk1);
      rk[dst_row + h_off + d] = (gl_f16) rk0;
      rk[dst_row + h_off + d + kHalf] = (gl_f16) rk1;
      const float* vs = v + src_row + h_off;
      const float v0 = vs[d], v1 = vs[d + kHalf];
      over |= !(fabsf(rk0) <= mm::kF16Max && fabsf(rk1) <= mm::kF16Max && fabsf(v0) <= mm::kF16Max &&
                fabsf(v1) <= mm::kF16Max);
      rv[dst_row + h_off + d] = (gl_f16) v0;
      rv[dst_row + h_off + d + kHalf] = (gl_f16) v1;
    }
  }
  if (over) atomicOr(overflow, 1);
}

// fused DSpark Markov head: half-wave (16 lanes, cols <= 128) or full-wave (32 lanes, 128 < cols <= 256) per
// vocabulary row, matching mv::rows_of<T> + ops_add_strided + ops_argmax bit for bit without writing mlog or logits.
constexpr int kMarkovThreads = 256;
constexpr int kMarkovTile = 64;    // 64 rows per coalesced logits tile
#if defined(__CUDACC__)
constexpr int kMarkovSplit = 170;  // 1 block/SM across 170-SM RTX 5090 (<= kMarkovMerge=256)
#else
constexpr int kMarkovSplit = 160;  // 4 blocks/CU on 40-CU gfx1151
#endif
constexpr int kMarkovMerge = 256;  // power of 2 >= kMarkovSplit for block_argmax
constexpr int kMarkovNone = INT32_MAX;

template <quant::Type T, int WAVE_W, int MAX_T, bool FUSE_EMBED>
#if defined(__CUDACC__)
__global__ __launch_bounds__(kMarkovThreads, 2) void markov_part_kernel(
#else
__global__ __launch_bounds__(kMarkovThreads) void markov_part_kernel(
#endif
    const uint8_t* __restrict__ w, const float* __restrict__ x, const uint8_t* __restrict__ w1,
    const int32_t* __restrict__ prev, float* __restrict__ mrow_out, const float* __restrict__ logits,
    uint32_t logits_stride, uint32_t rows, uint32_t cols, uint32_t n_tok, float* __restrict__ pv,
    int* __restrict__ pi, const uint32_t* __restrict__ live_mask) {
  const uint32_t mask = live_mask ? *live_mask : ~0u;
  if (live_mask && !mask) return;
  constexpr int kRowsStep = kMarkovThreads / WAVE_W;
  constexpr int kUnroll = kMarkovTile / kRowsStep;
  __shared__ float xs[MAX_T][Q4X_DF_MARKOV_MAX_COLS];
  __shared__ float lg[MAX_T == 1 ? 1 : MAX_T][MAX_T == 1 ? 1 : kMarkovTile];
  __shared__ float sv[kRowsStep];
  __shared__ int si[kRowsStep];
  const uint32_t tid = threadIdx.x;
  const uint32_t hw = tid / WAVE_W, ll = tid % WAVE_W;
  const uint32_t chunks = cols / quant::kChunk;
  const uint32_t nt = MAX_T == 1 ? 1u : n_tok;
  if constexpr (FUSE_EMBED) {
    using B = quant::Block<T>;
    constexpr int per = B::values / quant::kChunk;
    if (tid < nt * chunks) {
      const uint32_t t = tid / chunks, c = tid % chunks;
      const int32_t id = prev[t];
      float v[quant::kChunk];
      if (id < 0) {
#pragma unroll
        for (int j = 0; j < quant::kChunk; j++) v[j] = 0.0f;
      } else {
        const uint8_t* row = w1 + (uint64_t) (uint32_t) id * (cols / B::values) * B::bytes;
        quant::decode<T>(row + (c / per) * B::bytes, (int) (c % per), v);
#pragma unroll
        for (int j = 0; j < quant::kChunk; j++) v[j] = rnd::bf16_round(v[j]);
      }
#pragma unroll
      for (int j = 0; j < quant::kChunk; j++) {
        xs[t][c * quant::kChunk + j] = v[j];
        if (blockIdx.x == 0 && mrow_out) mrow_out[(uint64_t) t * cols + c * quant::kChunk + j] = v[j];
      }
    }
  } else {
    for (uint32_t i = tid; i < nt * cols; i += kMarkovThreads) xs[i / cols][i % cols] = x[i];
  }
  float x0[quant::kChunk];
  if constexpr (MAX_T == 1) {
    __syncthreads();
    if (ll < chunks) {
#pragma unroll
      for (int j = 0; j < quant::kChunk; j++) x0[j] = xs[0][ll * quant::kChunk + j];
    }
  } else {
    __syncthreads();
  }
  const uint32_t per = (rows + kMarkovSplit - 1) / kMarkovSplit;
  const uint32_t lo = blockIdx.x * per, hi = lo + per < rows ? lo + per : rows;
  float bv[MAX_T];
  int bi[MAX_T];
#pragma unroll
  for (int t = 0; t < MAX_T; t++) bv[t] = -INFINITY, bi[t] = kMarkovNone;
  for (uint32_t r0 = lo; r0 < hi; r0 += kMarkovTile) {
    const uint32_t nr = hi - r0 < kMarkovTile ? hi - r0 : kMarkovTile;
    if constexpr (MAX_T > 1) {
      for (uint32_t i = tid; i < nt * kMarkovTile; i += kMarkovThreads) {
        const uint32_t t = i / kMarkovTile, off = i % kMarkovTile;
        if (off < nr && (!live_mask || (mask & (1u << t))))
          lg[t][off] = logits[(uint64_t) t * logits_stride + r0 + off];
      }
      __syncthreads();
    }
    for (uint32_t u = 0; u < (uint32_t) kUnroll; u++) {
      if (u * kRowsStep >= nr) break;  // uniform across entire block: zero divergent wave shuffle
      const uint32_t off = u * kRowsStep + hw;
      const bool active = off < nr;
      const uint32_t r = r0 + off;
      float vv[quant::kChunk];
      if (active && ll < chunks) {
        const uint8_t* base = quant::row_base<T>(w, r, cols);
        int k;
        const uint8_t* b = quant::chunk_at<T>(base, r, ll, &k);
        quant::decode<T>(b, k, vv);
      }
#if defined(__CUDACC__)
#pragma unroll
      for (uint32_t t = 0; t < (uint32_t) MAX_T; t++) {
        if (t >= nt) break;
#else
      for (uint32_t t = 0; t < nt; t++) {
#endif
        if constexpr (MAX_T > 1) {
          if (live_mask && !(mask & (1u << t))) continue;
        }
        float s = 0.0f;
        if (active && ll < chunks) {
          const float* xp = (MAX_T == 1) ? x0 : (xs[t] + ll * quant::kChunk);
#pragma unroll
          for (int ui = 0; ui < 8; ui++) s = fmaf(vv[ui], xp[ui], s);
        }
        if constexpr (WAVE_W == 32) {
          s += gl_shfl_xor(s, 16, 32);
        } else {
          // exact parity with mv::rows_of's o=16 shuffle against idle lane (ll + 16)'s +0.0f (-0.0f -> +0.0f)
          s = s + 0.0f;
        }
        s += gl_shfl_xor(s, 8, 32);
        s += gl_shfl_xor(s, 4, 32);
        s += gl_shfl_xor(s, 2, 32);
        s += gl_shfl_xor(s, 1, 32);
        if (active && ll == 0) {
          const float base_l = MAX_T == 1 ? logits[r] : lg[t][off];
          const float c = base_l + s;
          if (c != c)
            bv[t] = INFINITY, bi[t] = -1;
          else if (bi[t] != -1 && (bi[t] == kMarkovNone || c > bv[t]))
            bv[t] = c, bi[t] = (int) r;
        }
      }
    }
    if constexpr (MAX_T > 1) __syncthreads();
  }
#if defined(__CUDACC__)
#pragma unroll
  for (uint32_t t = 0; t < (uint32_t) MAX_T; t++) {
    if (t >= nt) break;
#else
  for (uint32_t t = 0; t < nt; t++) {
#endif
    if constexpr (MAX_T > 1) {
      if (live_mask && !(mask & (1u << t))) continue;
    }
    if (ll == 0) sv[hw] = bv[t], si[hw] = bi[t];
    __syncthreads();
    if (tid < 32) {  // full wave 0 active: zero divergent shuffle under CUDA/ROCm
      float v = tid < (uint32_t) kRowsStep ? sv[tid] : -INFINITY;
      int idx = tid < (uint32_t) kRowsStep ? si[tid] : kMarkovNone;
      for (int o = kRowsStep / 2; o > 0; o >>= 1) {
        const float ov = gl_shfl_xor(v, o, 32);
        const int oi = gl_shfl_xor(idx, o, 32);
        if (ov > v || (ov == v && oi < idx)) v = ov, idx = oi;
      }
      if (tid == 0) pv[(uint64_t) t * kMarkovSplit + blockIdx.x] = v, pi[(uint64_t) t * kMarkovSplit + blockIdx.x] = idx;
    }
    if constexpr (MAX_T > 1) __syncthreads();
  }
}

template <bool FiniteOnly = false>
__global__ __launch_bounds__(kMarkovMerge) void markov_merge_kernel(const float* __restrict__ pv,
                                                                    const int* __restrict__ pi,
                                                                    int32_t* __restrict__ out,
                                                                    const uint32_t* __restrict__ live_mask) {
  if (live_mask && !(*live_mask & (1u << blockIdx.x))) {
    if (!threadIdx.x) out[blockIdx.x] = 0;
    return;
  }
  __shared__ float lds[kMarkovMerge];
  __shared__ int ldi[kMarkovMerge];
  const uint32_t tid = threadIdx.x;
  float v = tid < kMarkovSplit ? pv[(uint64_t) blockIdx.x * kMarkovSplit + tid] : -INFINITY;
  const int idx = tid < kMarkovSplit ? pi[(uint64_t) blockIdx.x * kMarkovSplit + tid] : kMarkovNone;
  const int best = block_argmax<kMarkovMerge>(&v, idx, lds, ldi);
  if (!tid) out[blockIdx.x] = (!FiniteOnly || (isfinite(v) && best >= 0 && best < kMarkovNone)) ? best : -1;
}

template <quant::Type T, int WAVE_W, int MAX_T, bool FUSE_EMBED, bool FINITE_ONLY = false>
bool launch_markov_t(const void* w, const float* x, const void* w1, const int32_t* prev, float* mrow_out,
                     const float* logits, uint32_t logits_stride, uint32_t rows, uint32_t cols, uint32_t n_tok,
                     int32_t* out, void* scratch, const uint32_t* live_mask, cudaStream_t s) {
  float* pv = (float*) scratch;
  int* pi = (int*) (pv + (uint64_t) n_tok * kMarkovSplit);
  markov_part_kernel<T, WAVE_W, MAX_T, FUSE_EMBED><<<kMarkovSplit, kMarkovThreads, 0, s>>>(
      (const uint8_t*) w, x, (const uint8_t*) w1, prev, mrow_out, logits, logits_stride, rows, cols, n_tok, pv, pi,
      live_mask);
  if (!ok()) return false;
  markov_merge_kernel<FINITE_ONLY><<<n_tok, kMarkovMerge, 0, s>>>(pv, pi, out, live_mask);
  return ok();
}

template <quant::Type T, int WAVE_W, bool FUSE_EMBED, bool FINITE_ONLY = false>
bool launch_markov_w(const void* w, const float* x, const void* w1, const int32_t* prev, float* mrow_out,
                     const float* logits, uint32_t logits_stride, uint32_t rows, uint32_t cols, uint32_t n_tok,
                     int32_t* out, void* scratch, const uint32_t* live_mask, cudaStream_t s) {
  if (n_tok == 1)
    return launch_markov_t<T, WAVE_W, 1, FUSE_EMBED, FINITE_ONLY>(w, x, w1, prev, mrow_out, logits, logits_stride, rows,
                                                                  cols, n_tok, out, scratch, live_mask, s);
  if (n_tok <= 4)
    return launch_markov_t<T, WAVE_W, 4, FUSE_EMBED, FINITE_ONLY>(w, x, w1, prev, mrow_out, logits, logits_stride, rows,
                                                                  cols, n_tok, out, scratch, live_mask, s);
  return launch_markov_t<T, WAVE_W, Q4X_DF_MARKOV_MAX_TOK, FUSE_EMBED, FINITE_ONLY>(
      w, x, w1, prev, mrow_out, logits, logits_stride, rows, cols, n_tok, out, scratch, live_mask, s);
}

template <quant::Type T, bool FUSE_EMBED, bool FINITE_ONLY = false>
bool launch_markov(const void* w, const float* x, const void* w1, const int32_t* prev, float* mrow_out,
                   const float* logits, uint32_t logits_stride, uint32_t rows, uint32_t cols, uint32_t n_tok,
                   int32_t* out, void* scratch, cudaStream_t s, const uint32_t* live_mask = nullptr) {
  if (cols <= 128)
    return launch_markov_w<T, 16, FUSE_EMBED, FINITE_ONLY>(w, x, w1, prev, mrow_out, logits, logits_stride, rows, cols,
                                                           n_tok, out, scratch, live_mask, s);
  return launch_markov_w<T, 32, FUSE_EMBED, FINITE_ONLY>(w, x, w1, prev, mrow_out, logits, logits_stride, rows, cols,
                                                         n_tok, out, scratch, live_mask, s);
}

// fused DSpark confidence dots (c1 + c2): 1 wave (32 lanes) per row, exact mv::rows_of fmaf + shfl_xor order (0-ULP)
template <quant::Type T>
__global__ __launch_bounds__(32) void conf_dots_kernel(const uint8_t* __restrict__ w1, uint32_t d1,
                                                       const float* __restrict__ x1, uint32_t n1,
                                                       float* __restrict__ c1, const uint8_t* __restrict__ w2,
                                                       uint32_t d2, const float* __restrict__ x2, float* __restrict__ c2) {
  const uint32_t bid = blockIdx.x, lane = threadIdx.x;
  const bool first = bid < n1;
  const uint8_t* w = first ? w1 : w2;
  const uint32_t cols = first ? d1 : d2;
  const uint32_t r = first ? bid : bid - n1;
  const float* x_row = (first ? x1 : x2) + (uint64_t) r * cols;
  float* out = first ? (c1 + r) : (c2 + r);
  const uint32_t chunks = cols / quant::kChunk;
  float s = 0.0f;
  for (uint32_t c0 = lane; c0 < chunks; c0 += 32u) {
    int k;
    const uint8_t* b = quant::chunk_at<T>(w, 0, c0, &k);
    float vv[quant::kChunk];
    quant::decode<T>(b, k, vv);
    const float4* xp = (const float4*) (x_row + (uint64_t) c0 * quant::kChunk);
    const float4 a = xp[0], bv = xp[1];
    s = fmaf(vv[0], a.x, s);
    s = fmaf(vv[1], a.y, s);
    s = fmaf(vv[2], a.z, s);
    s = fmaf(vv[3], a.w, s);
    s = fmaf(vv[4], bv.x, s);
    s = fmaf(vv[5], bv.y, s);
    s = fmaf(vv[6], bv.z, s);
    s = fmaf(vv[7], bv.w, s);
  }
  for (int o = 16; o > 0; o >>= 1) s += gl_shfl_xor(s, o, 32);
  if (lane == 0) *out = s;
}

__device__ inline bool better(float a, int32_t ia, float b, int32_t ib) { return a > b || (a == b && ia < ib); }

// Wave-register exact top-k (1 <= k <= Q4X_DF_TOPK = 16): lanes 0 .. k-1 of each 32-lane wave hold the wave's sorted
// descending (v_top, i_top) in registers (zero local arrays -> zero scratch spills, 1 KB LDS instead of 32 KB).
// (tv, ti) tracks lane (k-1)'s value/index across all 32 lanes (wave-uniform).
__device__ inline void wave_topk_insert_one(float& v_top, int32_t& i_top, float& tv, int32_t& ti, uint32_t lane,
                                            uint32_t k, uint32_t k_mask, float cx, int32_t ci) {
  if (!better(cx, ci, tv, ti)) return;
  const float prev_v = gl_shfl_up(v_top, 1u, 32);
  const int32_t prev_i = gl_shfl_up(i_top, 1u, 32);
  const uint32_t m = ((uint32_t) gl_ballot(better(cx, ci, v_top, i_top))) & k_mask;
  const uint32_t pos = (uint32_t) (__ffs((int) m) - 1);
  if (lane == pos) {
    v_top = cx;
    i_top = ci;
  } else if (lane > pos && lane < k) {
    v_top = prev_v;
    i_top = prev_i;
  }
  tv = gl_shfl(v_top, (int) (k - 1u), 32);
  ti = gl_shfl(i_top, (int) (k - 1u), 32);
}

__device__ inline void wave_topk_offer(float& v_top, int32_t& i_top, float& tv, int32_t& ti, uint32_t lane, uint32_t k,
                                       uint32_t k_mask, float x, int32_t idx) {
  uint32_t mask = (uint32_t) gl_ballot(better(x, idx, tv, ti));
  while (mask) {
    const int src = __ffs((int) mask) - 1;
    mask &= mask - 1u;
    const float cx = gl_shfl(x, src, 32);
    const int32_t ci = gl_shfl(idx, src, 32);
    wave_topk_insert_one(v_top, i_top, tv, ti, lane, k, k_mask, cx, ci);
  }
}

__device__ inline void wave_topk_scan_range(const float* row, uint32_t lo, uint32_t hi, uint32_t k, uint32_t k_mask,
                                            float& v_top, int32_t& i_top, float& tv, int32_t& ti) {
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  v_top = -INFINITY, i_top = INT32_MAX, tv = -INFINITY, ti = INT32_MAX;
  if ((((uintptr_t) row) & 15u) == 0 && (lo & 3u) == 0) {
    const uint32_t hi4 = lo + ((hi - lo) & ~3u);
    for (uint32_t base = lo + wave * 128u; base < hi4; base += kThreads * 4u) {
      const uint32_t i = base + lane * 4u;
      const bool active = i < hi4;
      const float4 f = active ? *reinterpret_cast<const float4*>(row + i)
                              : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
      const float mx = fmaxf(fmaxf(f.x, f.y), fmaxf(f.z, f.w));
      if (gl_any(active && mx >= tv)) {
        wave_topk_offer(v_top, i_top, tv, ti, lane, k, k_mask, f.x, active ? (int32_t) i : INT32_MAX);
        wave_topk_offer(v_top, i_top, tv, ti, lane, k, k_mask, f.y, active ? (int32_t) (i + 1u) : INT32_MAX);
        wave_topk_offer(v_top, i_top, tv, ti, lane, k, k_mask, f.z, active ? (int32_t) (i + 2u) : INT32_MAX);
        wave_topk_offer(v_top, i_top, tv, ti, lane, k, k_mask, f.w, active ? (int32_t) (i + 3u) : INT32_MAX);
      }
    }
    if (hi4 < hi && wave == 0u) {
      const uint32_t i = hi4 + lane;
      const bool active = i < hi;
      wave_topk_offer(v_top, i_top, tv, ti, lane, k, k_mask, active ? row[i] : -INFINITY,
                      active ? (int32_t) i : INT32_MAX);
    }
  } else {
    for (uint32_t base = lo + wave * 32u; base < hi; base += kThreads) {
      const uint32_t i = base + lane;
      const bool active = i < hi;
      const float x = active ? row[i] : -INFINITY;
      if (gl_any(active && x >= tv))
        wave_topk_offer(v_top, i_top, tv, ti, lane, k, k_mask, x, active ? (int32_t) i : INT32_MAX);
    }
  }
}

__device__ inline void wave_topk_block_reduce(float* sv, int32_t* si, uint32_t k, uint32_t k_mask, float v_top,
                                              int32_t i_top, float tv, int32_t ti, float* out_v, int32_t* out_i) {
  constexpr uint32_t kWaves = kThreads / 32u;
  const uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31u;
  if (lane < k) sv[wave * k + lane] = v_top, si[wave * k + lane] = i_top;
  __syncthreads();
  if (wave != 0u) return;
  for (uint32_t w = 1u; w < kWaves; w++) {
    const float xv = lane < k ? sv[w * k + lane] : -INFINITY;
    const int32_t xi = lane < k ? si[w * k + lane] : INT32_MAX;
    wave_topk_offer(v_top, i_top, tv, ti, lane, k, k_mask, xv, xi);
  }
  if (lane < k) out_v[lane] = v_top, out_i[lane] = i_top;
}

// a block a row: float4 coalesced wave-register scan + 1 KB LDS 8-wave merge
__global__ __launch_bounds__(kThreads) void topk_kernel(const float* __restrict__ logits, uint32_t vocab, uint32_t k,
                                                        float* __restrict__ val, int32_t* __restrict__ idx) {
  __shared__ float sv[(kThreads / 32u) * Q4X_DF_TOPK];
  __shared__ int32_t si[(kThreads / 32u) * Q4X_DF_TOPK];
  const float* row = logits + (uint64_t) blockIdx.x * vocab;
  const uint32_t k_mask = (1u << k) - 1u;
  float v_top, tv;
  int32_t i_top, ti;
  wave_topk_scan_range(row, 0, vocab, k, k_mask, v_top, i_top, tv, ti);
  wave_topk_block_reduce(sv, si, k, k_mask, v_top, i_top, tv, ti, val + (uint64_t) blockIdx.x * k,
                         idx + (uint64_t) blockIdx.x * k);
}

// multi-block split topk for small row counts (e.g. 7 draft rows x 16 splits = 112 blocks saturating all 40 CUs)
constexpr uint32_t kTopkSplit = 16;
struct alignas(16) TopkRowScratch {
  float pv[kTopkSplit * Q4X_DF_TOPK];
  int32_t pi[kTopkSplit * Q4X_DF_TOPK];
};

__global__ __launch_bounds__(kThreads) void topk_part_kernel(const float* __restrict__ logits, uint32_t vocab,
                                                             uint32_t k, TopkRowScratch* sc) {
  __shared__ float sv[(kThreads / 32u) * Q4X_DF_TOPK];
  __shared__ int32_t si[(kThreads / 32u) * Q4X_DF_TOPK];
  const uint32_t r = blockIdx.x, b = blockIdx.y;
  const float* row = logits + (uint64_t) r * vocab;
  const uint32_t per = ((vocab + kTopkSplit - 1) / kTopkSplit + 3u) & ~3u;
  const uint32_t lo = (uint64_t) b * per < vocab ? b * per : vocab;
  const uint32_t hi = (uint64_t) lo + per < vocab ? lo + per : vocab;
  const uint32_t k_mask = (1u << k) - 1u;
  float v_top, tv;
  int32_t i_top, ti;
  wave_topk_scan_range(row, lo, hi, k, k_mask, v_top, i_top, tv, ti);
  wave_topk_block_reduce(sv, si, k, k_mask, v_top, i_top, tv, ti, sc[r].pv + (uint64_t) b * k,
                         sc[r].pi + (uint64_t) b * k);
}

__global__ __launch_bounds__(32) void topk_merge_kernel(const TopkRowScratch* sc, uint32_t k, float* __restrict__ val,
                                                        int32_t* __restrict__ idx) {
  const uint32_t r = blockIdx.x, lane = threadIdx.x, k_mask = (1u << k) - 1u;
  float v_top = lane < k ? sc[r].pv[lane] : -INFINITY;
  int32_t i_top = lane < k ? sc[r].pi[lane] : INT32_MAX;
  float tv = gl_shfl(v_top, (int) (k - 1u), 32);
  int32_t ti = gl_shfl(i_top, (int) (k - 1u), 32);
  for (uint32_t b = 1u; b < kTopkSplit; b++) {
    const float xv = lane < k ? sc[r].pv[(uint64_t) b * k + lane] : -INFINITY;
    const int32_t xi = lane < k ? sc[r].pi[(uint64_t) b * k + lane] : INT32_MAX;
    wave_topk_offer(v_top, i_top, tv, ti, lane, k, k_mask, xv, xi);
  }
  if (lane < k) val[(uint64_t) r * k + lane] = v_top, idx[(uint64_t) r * k + lane] = i_top;
}

// 1 wave (32 threads) per lane: cooperatively precomputes ph[r] = q8(pred[prev][r]) * hp[j][r] into LDS in 256-float
// chunks (16x fewer pred/hp reads; exact left-associative (pred * hp) * succ -> 0-ULP), hoists succ Q8_0 block scale,
// and picks the winning candidate across the wave via shuffles (1 launch for all lanes)
constexpr uint32_t kSelStage = 256;  // 8 Q8_0 blocks = 1 Q4_K block = 1 KB LDS
enum : int { kCbQ8 = 0, kCbBf16 = 1, kCbQ4K = 2 };

__device__ __forceinline__ void q4k_sub(const uint4& hdr, uint32_t g, float& d_out, float& ndm_out) {
  const uint32_t dd = hdr.x, s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
  const uint32_t sh = (g & 3u) << 3;
  const int sc = g < 4u ? (int) ((s0 >> sh) & 0x3Fu) : (int) (((s2 >> sh) & 0x0Fu) | (((s0 >> sh) >> 2) & 0x30u));
  const int mn = g < 4u ? (int) ((s1 >> sh) & 0x3Fu) : (int) ((((s2 >> sh) >> 4) & 0x0Fu) | (((s1 >> sh) >> 2) & 0x30u));
  d_out = quant::mul(quant::f16(dd & 0xFFFFu), (float) sc);
  ndm_out = -quant::mul(quant::f16(dd >> 16), (float) mn);
}

// 16-warp (512-thread) coalesced candidate selector: 1 warp per candidate (k <= 16) bursts 512-byte coalesced
// succ[cand] chunks into LDS/SMEM in parallel while threads 0..255 build ph[0..255], then lane 0 of each warp
// accumulates in exact ascending i = 0..rank-1 order (0-ULP bit-exact, ~10x faster on BF16 rank=256).
template <int CB>
__global__ __launch_bounds__(512) void select_lanes_kernel(
    const float* __restrict__ val, const int32_t* __restrict__ idx, uint32_t rows, uint32_t k,
    const float* __restrict__ hp, uint32_t rank, const uint8_t* __restrict__ pred, const uint8_t* __restrict__ succ,
    uint32_t vocab, const int32_t* __restrict__ anchors, int32_t anchor0, float post_softcap,
    int32_t* __restrict__ path) {
  __shared__ float ph[kSelStage];
  alignas(16) __shared__ uint16_t sh_bf16[Q4X_DF_TOPK][CB == kCbBf16 ? kSelStage : 1];
  __shared__ int8_t sh_q8[Q4X_DF_TOPK][CB == kCbQ8 ? kSelStage : 1];
  __shared__ float sh_q8s[Q4X_DF_TOPK][CB == kCbQ8 ? (kSelStage / Q4X_KV_BLOCK) : 1];
  alignas(16) __shared__ uint32_t sh_q4[Q4X_DF_TOPK][CB == kCbQ4K ? (QTYPE_Q4_K_BYTES / 4u) : 1];
  __shared__ float sh_sc[Q4X_DF_TOPK];
  __shared__ int32_t sh_bc[Q4X_DF_TOPK];
  __shared__ int32_t sh_pick;

  const uint32_t ln = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
  const uint64_t rb = CB == kCbBf16 ? (uint64_t) rank * 2u
                      : CB == kCbQ4K ? (uint64_t) (rank / QTYPE_Q4_K_VALUES) * QTYPE_Q4_K_BYTES
                                     : (uint64_t) (rank / Q4X_KV_BLOCK) * Q4X_KV_BLOCK_BYTES;
  const uint64_t row_off = (uint64_t) ln * rows;
  const float* lval = val + row_off * k;
  const int32_t* lidx = idx + row_off * k;
  const float* lhp = hp + row_off * rank;
  int32_t* lpath = path + row_off;
  int32_t prev = anchors ? anchors[ln] : anchor0;

  for (uint32_t j = 0; j < rows; j++) {
    const bool prev_ok = prev >= 0 && (uint32_t) prev < vocab;
    const int32_t cand = warp < k ? lidx[(uint64_t) j * k + warp] : -1;
    const bool cand_ok = prev_ok && warp < k && cand >= 0 && (uint32_t) cand < vocab;
    const uint8_t* p_row = prev_ok ? pred + (uint64_t) (uint32_t) prev * rb : nullptr;
    const uint8_t* s_row = cand_ok ? succ + (uint64_t) (uint32_t) cand * rb : nullptr;
    const float* hp_j = lhp + (uint64_t) j * rank;
    float s = 0.0f;
    if (prev_ok) {
      for (uint32_t r0 = 0; r0 < rank; r0 += kSelStage) {
        const uint32_t chunk = rank - r0 < kSelStage ? rank - r0 : kSelStage;
        const uint32_t nblk = chunk / Q4X_KV_BLOCK;
        if (tid < chunk) {
          if constexpr (CB == kCbBf16) {
            const float pv = __uint_as_float((uint32_t) ((const uint16_t*) p_row)[r0 + tid] << 16);
            ph[tid] = pv * hp_j[r0 + tid];
          } else if constexpr (CB == kCbQ4K) {
            const uint8_t* pb = p_row + (uint64_t) (r0 / QTYPE_Q4_K_VALUES) * QTYPE_Q4_K_BYTES;
            const uint4 hdr = *(const uint4*) pb;
            const uint32_t b = tid >> 5, bi = tid & 31u;
            float d, ndm;
            q4k_sub(hdr, b, d, ndm);
            const int q = (int) ((pb[16u + (b >> 1) * 32u + bi] >> (4u * (b & 1u))) & 0x0Fu);
            ph[tid] = fmaf(d, (float) q, ndm) * hp_j[r0 + tid];
          } else {
            const uint32_t b = tid / Q4X_KV_BLOCK, bi = tid & (Q4X_KV_BLOCK - 1u);
            const uint8_t* pb = p_row + (uint64_t) (r0 / Q4X_KV_BLOCK + b) * Q4X_KV_BLOCK_BYTES;
            const float ps = __half2float(*(const __half*) pb);
            ph[tid] = (ps * (float) (int8_t) pb[2u + bi]) * hp_j[r0 + tid];
          }
        }
        if (cand_ok) {
          if constexpr (CB == kCbBf16) {
            const uint16_t* sp = (const uint16_t*) s_row + r0;
            if (chunk == kSelStage && (((uintptr_t) sp) & 15u) == 0u) {
              ((uint4*) sh_bf16[warp])[lane] = ((const uint4*) sp)[lane];
            } else {
              for (uint32_t off = lane; off < chunk; off += 32u) sh_bf16[warp][off] = sp[off];
            }
          } else if constexpr (CB == kCbQ4K) {
            const uint32_t* sp = (const uint32_t*) (s_row + (uint64_t) (r0 / QTYPE_Q4_K_VALUES) * QTYPE_Q4_K_BYTES);
            for (uint32_t off = lane; off < QTYPE_Q4_K_BYTES / 4u; off += 32u) sh_q4[warp][off] = sp[off];
          } else {
            for (uint32_t b = 0; b < nblk; b++) {
              const uint8_t* sb = s_row + (uint64_t) (r0 / Q4X_KV_BLOCK + b) * Q4X_KV_BLOCK_BYTES;
              if (lane == 0u) sh_q8s[warp][b] = __half2float(*(const __half*) sb);
              sh_q8[warp][b * Q4X_KV_BLOCK + lane] = (int8_t) sb[2u + lane];
            }
          }
        }
        __syncthreads();
        if (cand_ok && lane == 0u) {
          if constexpr (CB == kCbBf16) {
            for (uint32_t i = 0; i < chunk; i++)
              s = s + ph[i] * __uint_as_float((uint32_t) sh_bf16[warp][i] << 16);
          } else if constexpr (CB == kCbQ4K) {
            const uint8_t* sb = (const uint8_t*) sh_q4[warp];
            const uint4 hdr = *(const uint4*) sb;
            for (uint32_t b = 0; b < 8u; b++) {
              float d, ndm;
              q4k_sub(hdr, b, d, ndm);
              const uint8_t* qs = sb + 16u + (b >> 1) * 32u;
              const uint32_t sh4 = 4u * (b & 1u), off = b * 32u;
#pragma unroll 8
              for (uint32_t i = 0; i < 32u; i++)
                s = s + ph[off + i] * fmaf(d, (float) ((qs[i] >> sh4) & 0x0Fu), ndm);
            }
          } else {
            for (uint32_t b = 0; b < nblk; b++) {
              const float ss = sh_q8s[warp][b];
              const uint32_t off = b * Q4X_KV_BLOCK;
#pragma unroll 8
              for (uint32_t i = 0; i < Q4X_KV_BLOCK; i++)
                s = s + ph[off + i] * (ss * (float) sh_q8[warp][off + i]);
            }
          }
        }
        __syncthreads();
      }
    }
    if (lane == 0u && warp < Q4X_DF_TOPK) {
      float sc = -INFINITY;
      int32_t bc = INT32_MAX;
      if (cand_ok) {
        float v = lval[(uint64_t) j * k + warp] + s;
        if (post_softcap > 0.0f) v = post_softcap * tanhf(v / post_softcap);
        if (!isnan(v)) sc = v, bc = (int32_t) warp;
      }
      sh_sc[warp] = sc;
      sh_bc[warp] = bc;
    }
    __syncthreads();
    if (warp == 0u) {
      float sc = lane < k ? sh_sc[lane] : -INFINITY;
      int32_t best_c = lane < k ? sh_bc[lane] : INT32_MAX;
      for (int o = 16; o > 0; o >>= 1) {
        const float os = gl_shfl_xor(sc, o, 32);
        const int32_t oc = gl_shfl_xor(best_c, o, 32);
        if (oc != INT32_MAX && (best_c == INT32_MAX || os > sc || (os == sc && oc < best_c))) sc = os, best_c = oc;
      }
      if (lane == 0u) {
        const int32_t pick = best_c != INT32_MAX ? lidx[(uint64_t) j * k + (uint32_t) best_c] : -1;
        lpath[j] = pick;
        sh_pick = pick;
      }
    }
    __syncthreads();
    prev = sh_pick;
  }
}

template <bool X16, bool SKIP_ANCHOR>
bool launch_conv_add_rms(uint32_t blocks, bool narrow, const float* x, uint32_t total, uint32_t out_rows,
                         uint32_t block, uint32_t dim, uint32_t group, const float* base, const float* dyn,
                         uint32_t dyn_stride, float* h, const float* w_next, float eps, float* xn, Q4xX16 sd,
                         cudaStream_t s) {
  if (narrow)
    conv_add_rms_kernel<X16, SKIP_ANCHOR, kConvRmsNarrow><<<blocks, kThreads, 0, s>>>(
        x, total, out_rows, block, dim, group, base, dyn, dyn_stride, h, w_next, eps, xn, sd);
  else
    conv_add_rms_wide_kernel<X16, SKIP_ANCHOR><<<blocks, 1024, 0, s>>>(
        x, total, out_rows, block, dim, group, base, dyn, dyn_stride, h, w_next, eps, xn, sd);
  return ok();
}

}  // namespace

extern "C" bool q4x_df_rope(float* x, uint32_t n_tok, uint32_t heads, uint32_t stride, const int32_t* pos, float base,
                            void* stream) {
  if (!x || !pos || !n_tok || !heads || stride < (uint64_t) heads * Q4X_DF_HEAD || !std::isfinite(base) ||
      !(base > 0.0f))
    return false;
  const uint32_t gx = (uint32_t) (((uint64_t) heads + kRopeHeadsPerBlock - 1) / kRopeHeadsPerBlock);
  rope_kernel<<<dim3(gx, launches::grid_y(n_tok)), kHalf, 0, st(stream)>>>(x, n_tok, heads, stride, pos, 0,
                                                                           df_inv_freq(base));
  return ok();
}

extern "C" bool q4x_df_rope_from(float* x, uint32_t n_tok, uint32_t heads, uint32_t stride, int32_t pos0, float base,
                                 void* stream) {
  if (!x || !n_tok || !heads || stride < (uint64_t) heads * Q4X_DF_HEAD || pos0 < 0 ||
      (uint64_t) pos0 + n_tok > (uint64_t) INT32_MAX || !std::isfinite(base) || !(base > 0.0f))
    return false;
  const uint32_t gx = (uint32_t) (((uint64_t) heads + kRopeHeadsPerBlock - 1) / kRopeHeadsPerBlock);
  rope_kernel<<<dim3(gx, launches::grid_y(n_tok)), kHalf, 0, st(stream)>>>(x, n_tok, heads, stride, nullptr, pos0,
                                                                           df_inv_freq(base));
  return ok();
}

extern "C" bool q4x_df_conv_lanes(const float* x, uint32_t lanes, uint32_t block, uint32_t dim, uint32_t group,
                                  const float* base, const float* dyn, uint32_t dyn_stride, float* y, void* stream) {
  if (!x || !base || !dyn || !y || !lanes || lanes > launches::kMaxGridY || !block || block > launches::kMaxGridY ||
      !dim || !group || dim % group || dyn_stride < 2ull * (dim / group))
    return false;
  conv_lanes_kernel<<<dim3(grid(dim), block, lanes), kThreads, 0, st(stream)>>>(x, block, dim, group, base, dyn,
                                                                                dyn_stride, y);
  return ok();
}

extern "C" bool q4x_df_conv(const float* x, uint32_t n_tok, uint32_t dim, uint32_t group, const float* base,
                            const float* dyn, uint32_t dyn_stride, float* y, void* stream) {
  return q4x_df_conv_lanes(x, 1, n_tok, dim, group, base, dyn, dyn_stride, y, stream);
}

extern "C" bool q4x_df_conv_lanes_x16(const float* x, uint32_t lanes, uint32_t block, uint32_t dim, uint32_t group,
                                      const float* base, const float* dyn, uint32_t dyn_stride, float* y,
                                      const Q4xX16* side, void* stream) {
  if (!side || !side->x16) return q4x_df_conv_lanes(x, lanes, block, dim, group, base, dyn, dyn_stride, y, stream);
  if (!x || !base || !dyn || !lanes || !block || !dim || !group || dim % group || dyn_stride < 2ull * (dim / group) ||
      !side_ok(side) || side->cols != dim || side->row0 != 0)
    return false;
  const uint64_t total = (uint64_t) lanes * block;
  const uint64_t rows16 = (total + mm::kTile - 1u) / mm::kTile * mm::kTile;
  if (total > MM_MAX_TOKENS || rows16 > launches::kMaxGridY) return false;
  conv_lanes_x16_kernel<<<dim3(grid(dim), (uint32_t) rows16), kThreads, 0, st(stream)>>>(
      x, (uint32_t) total, block, dim, group, base, dyn, dyn_stride, y, *side);
  return ok();
}

extern "C" bool q4x_df_conv_add_rms_x16(const float* x, uint32_t lanes, uint32_t block, uint32_t dim, uint32_t group,
                                        const float* base, const float* dyn, uint32_t dyn_stride, float* h,
                                        const float* w_next, float eps, float* xn, const Q4xX16* side, bool skip_anchor,
                                        void* stream) {
  if (!x || !base || !dyn || !h || !lanes || !block || !dim || dim > OPS_RMS_ADD_MAX_DIM || !group || dim % group ||
      dyn_stride < 2ull * (dim / group) || !std::isfinite(eps) || eps < 0.0f)
    return false;
  if (skip_anchor && (!w_next || block < 2u)) return false;
  const bool use_x16 = side && side->x16 && w_next;
  if (w_next && !xn && !use_x16) return false;
  const uint64_t total = (uint64_t) lanes * block;
  const uint64_t out_rows = skip_anchor ? (uint64_t) lanes * (block - 1u) : total;
  if (use_x16 && (!side_ok(side) || side->cols != dim || side->row0 != 0 || out_rows > MM_MAX_TOKENS)) return false;
  const uint64_t out_rows16 = use_x16 ? (out_rows + mm::kTile - 1u) / mm::kTile * mm::kTile : out_rows;
  const uint64_t blocks = total + (out_rows16 - out_rows);
  if (total > UINT32_MAX || blocks > UINT32_MAX) return false;
  const Q4xX16 sd = use_x16 ? *side : Q4xX16{nullptr, nullptr, 1, 0};
  const bool narrow = dim <= kConvRmsNarrow * kThreads;
  cudaStream_t s = st(stream);
  if (use_x16 && skip_anchor)
    return launch_conv_add_rms<true, true>((uint32_t) blocks, narrow, x, (uint32_t) total, (uint32_t) out_rows, block,
                                           dim, group, base, dyn, dyn_stride, h, w_next, eps, xn, sd, s);
  if (use_x16)
    return launch_conv_add_rms<true, false>((uint32_t) blocks, narrow, x, (uint32_t) total, (uint32_t) out_rows, block,
                                            dim, group, base, dyn, dyn_stride, h, w_next, eps, xn, sd, s);
  if (skip_anchor)
    return launch_conv_add_rms<false, true>((uint32_t) blocks, narrow, x, (uint32_t) total, (uint32_t) out_rows, block,
                                            dim, group, base, dyn, dyn_stride, h, w_next, eps, xn, sd, s);
  return launch_conv_add_rms<false, false>((uint32_t) blocks, narrow, x, (uint32_t) total, (uint32_t) out_rows, block,
                                           dim, group, base, dyn, dyn_stride, h, w_next, eps, xn, sd, s);
}

extern "C" bool q4x_df_ring(float* ring, uint32_t ring_rows, const float* x, uint32_t n, uint32_t row, int32_t pos0,
                            void* stream) {
  if (!ring || !x || !ring_rows || !row || pos0 < 0) return false;
  if (!n) return true;
  const uint64_t work = (uint64_t) n * row;
  if (!launches::grid_ok(work)) return false;
  ring_kernel<<<grid(work), kThreads, 0, st(stream)>>>(ring, ring_rows, x, n, row, pos0);
  return ok();
}

extern "C" bool q4x_df_ring_runs(const Q4xDfRingRun* runs, uint32_t n_runs, const float* k, const float* v,
                                 uint32_t row, void* stream) {
  if (!runs || !k || !v || !n_runs || !row) return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].rk || !runs[i].rv || !runs[i].ring_rows || runs[i].pos0 < 0) return false;
  for (uint32_t at = 0; at < n_runs; at += Q4X_DF_RING_RUNS) {
    RingRuns rr = {};
    uint32_t max_n = 0;
    const uint32_t cnt = n_runs - at < Q4X_DF_RING_RUNS ? n_runs - at : Q4X_DF_RING_RUNS;
    for (uint32_t j = 0; j < cnt; j++) {
      rr.r[j] = runs[at + j];
      if (rr.r[j].n > max_n) max_n = rr.r[j].n;
    }
    if (!max_n) continue;
    const uint64_t work = (uint64_t) max_n * row;
    if (!launches::grid_ok(work)) return false;
    ring_runs_kernel<<<dim3(grid(work), cnt), kThreads, 0, st(stream)>>>(rr, k, v, row);
    if (!ok()) return false;
  }
  return true;
}

static inline bool df_base_ok(float base) {
  if (!std::isfinite(base) || !(base > 1.0f)) return false;
  const float f = (float) (1.0 / std::pow((double) base, 2.0 * (kHalf - 1) / Q4X_DF_HEAD));
  return std::isfinite(f) && f > 0.0f;
}

extern "C" bool q4x_df_qk_rms_rope(float* q, float* k, uint32_t n_tok, uint32_t hq, uint32_t hk, uint32_t q_stride,
                                   uint32_t k_stride, const float* wq, const float* wk, float eps, const int32_t* pos,
                                   int32_t pos0, float base, void* stream) {
  if (!q || !k || !wq || !wk || !n_tok || !hq || !hk || q_stride < (uint64_t) hq * Q4X_DF_HEAD ||
      k_stride < (uint64_t) hk * Q4X_DF_HEAD || !std::isfinite(eps) || eps < 0.0f ||
      (!pos && (pos0 < 0 || (uint64_t) pos0 + n_tok > (uint64_t) INT32_MAX)) || !df_base_ok(base))
    return false;
  const uint64_t groups = ((uint64_t) hq + hk + kQkHeadsPerBlock - 1) / kQkHeadsPerBlock;
  if (groups > launches::kMaxGridY) return false;
  qk_rms_rope_kernel<<<dim3(n_tok, (uint32_t) groups), kHalf, 0, st(stream)>>>(q, k, hq, hk, q_stride, k_stride, wq,
                                                                               wk, eps, pos, pos0, df_inv_freq(base));
  return ok();
}

extern "C" bool q4x_df_k_rms_rope_ring_f16(const Q4xDfRingRun* runs, uint32_t n_runs, const float* k, const float* v,
                                           uint32_t hk, uint32_t kv_stride, const float* wk, float eps, float base,
                                           int32_t* overflow, void* stream) {
  if (!runs || !k || !v || !wk || !overflow || !n_runs || !hk || kv_stride < (uint64_t) hk * Q4X_DF_HEAD || !std::isfinite(eps) ||
      eps < 0.0f || !df_base_ok(base))
    return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].rk || !runs[i].rv || !runs[i].ring_rows || runs[i].pos0 < 0 ||
        (uint64_t) runs[i].pos0 + runs[i].n > (uint64_t) INT32_MAX)
      return false;
  const DfInvFreq freq = df_inv_freq(base);
  for (uint32_t at = 0; at < n_runs; at += Q4X_DF_RING_RUNS) {
    RingRuns rr = {};
    uint32_t max_n = 0;
    const uint32_t cnt = n_runs - at < Q4X_DF_RING_RUNS ? n_runs - at : Q4X_DF_RING_RUNS;
    for (uint32_t j = 0; j < cnt; j++) {
      rr.r[j] = runs[at + j];
      if (rr.r[j].n > max_n) max_n = rr.r[j].n;
    }
    if (!max_n) continue;
    const uint64_t gx = ((uint64_t) max_n + kSeedTokPerBlock - 1) / kSeedTokPerBlock;
    if (gx > 0xffffffffull) return false;
    k_rms_rope_ring_f16_kernel<<<dim3((uint32_t) gx, cnt), kHalf, 0, st(stream)>>>(rr, k, v, hk, kv_stride, wk, eps,
                                                                                   freq, overflow);
    if (!ok()) return false;
  }
  return true;
}

extern "C" uint64_t q4x_df_markov_scratch(uint32_t n_tok) {
  return (uint64_t) n_tok * kMarkovSplit * (sizeof(float) + sizeof(int));
}

extern "C" bool q4x_df_markov_takes(uint32_t type, uint32_t cols, uint32_t n_tok) {
  return (type == QTYPE_Q4_0 || type == QTYPE_Q8_0 || type == QTYPE_BF16) && cols && cols <= Q4X_DF_MARKOV_MAX_COLS &&
         cols % 32 == 0 && n_tok && n_tok <= Q4X_DF_MARKOV_MAX_TOK;
}

extern "C" bool q4x_df_markov_pick(uint32_t type, const void* w, const float* x, const float* logits,
                                   uint32_t logits_stride, uint32_t rows, uint32_t cols, uint32_t n_tok, int32_t* out,
                                   void* scratch, void* stream) {
  if (!q4x_df_markov_takes(type, cols, n_tok) || !w || !x || !logits || !out || !scratch || !rows ||
      rows >= (uint32_t) kMarkovNone || logits_stride < rows)
    return false;
  if (type == QTYPE_Q4_0)
    return launch_markov<quant::kQ4_0, false>(w, x, nullptr, nullptr, nullptr, logits, logits_stride, rows, cols, n_tok,
                                              out, scratch, st(stream));
  if (type == QTYPE_Q8_0)
    return launch_markov<quant::kQ8_0, false>(w, x, nullptr, nullptr, nullptr, logits, logits_stride, rows, cols, n_tok,
                                              out, scratch, st(stream));
  return launch_markov<quant::kBF16, false>(w, x, nullptr, nullptr, nullptr, logits, logits_stride, rows, cols, n_tok,
                                            out, scratch, st(stream));
}

extern "C" bool q4x_df_markov_pick_finite_masked(uint32_t type, const void* w, const float* x, const float* logits,
                                                 uint32_t logits_stride, uint32_t rows, uint32_t cols, uint32_t n_tok,
                                                 int32_t* out, void* scratch, const uint32_t* live_mask, void* stream) {
  if (!q4x_df_markov_takes(type, cols, n_tok) || !w || !x || !logits || !out || !scratch || !rows ||
      rows >= (uint32_t) kMarkovNone || logits_stride < rows)
    return false;
  if (type == QTYPE_Q4_0)
    return launch_markov<quant::kQ4_0, false, true>(w, x, nullptr, nullptr, nullptr, logits, logits_stride, rows, cols,
                                                    n_tok, out, scratch, st(stream), live_mask);
  if (type == QTYPE_Q8_0)
    return launch_markov<quant::kQ8_0, false, true>(w, x, nullptr, nullptr, nullptr, logits, logits_stride, rows, cols,
                                                    n_tok, out, scratch, st(stream), live_mask);
  return launch_markov<quant::kBF16, false, true>(w, x, nullptr, nullptr, nullptr, logits, logits_stride, rows, cols,
                                                  n_tok, out, scratch, st(stream), live_mask);
}

extern "C" bool q4x_df_markov_pick_finite(uint32_t type, const void* w, const float* x, const float* logits,
                                          uint32_t logits_stride, uint32_t rows, uint32_t cols, uint32_t n_tok,
                                          int32_t* out, void* scratch, void* stream) {
  return q4x_df_markov_pick_finite_masked(type, w, x, logits, logits_stride, rows, cols, n_tok, out, scratch, nullptr,
                                          stream);
}

extern "C" bool q4x_df_markov_pick_embed(uint32_t w2_type, const void* w2, uint32_t w1_type, const void* w1,
                                         const int32_t* prev, float* mrow_out, const float* logits,
                                         uint32_t logits_stride, uint32_t rows, uint32_t cols, uint32_t n_tok,
                                         int32_t* out, void* scratch, void* stream) {
  if (w1_type != w2_type || !q4x_df_markov_takes(w2_type, cols, n_tok) || !w2 || !w1 || !prev || !logits || !out ||
      !scratch || !rows || rows >= (uint32_t) kMarkovNone || logits_stride < rows)
    return false;
  if (w2_type == QTYPE_Q4_0)
    return launch_markov<quant::kQ4_0, true>(w2, nullptr, w1, prev, mrow_out, logits, logits_stride, rows, cols, n_tok,
                                             out, scratch, st(stream));
  if (w2_type == QTYPE_Q8_0)
    return launch_markov<quant::kQ8_0, true>(w2, nullptr, w1, prev, mrow_out, logits, logits_stride, rows, cols, n_tok,
                                             out, scratch, st(stream));
  return launch_markov<quant::kBF16, true>(w2, nullptr, w1, prev, mrow_out, logits, logits_stride, rows, cols, n_tok,
                                           out, scratch, st(stream));
}

extern "C" bool q4x_df_conf_dots(uint32_t type, const void* w1, uint32_t d1, const float* x1, uint32_t n1, float* c1,
                                 const void* w2, uint32_t d2, const float* x2, uint32_t n2, float* c2, void* stream) {
  if ((type != QTYPE_BF16 && type != QTYPE_F32) || !w1 || !w2 || !x1 || !x2 || !c1 || !c2 || !d1 || !d2 ||
      d1 % quant::kChunk || d2 % quant::kChunk || !n1 || !n2 || (uint64_t) n1 + n2 > UINT32_MAX ||
      ((uintptr_t) x1 & 15u) || ((uintptr_t) x2 & 15u))
    return false;
  const uint32_t total = n1 + n2;
  if (type == QTYPE_BF16)
    conf_dots_kernel<quant::kBF16><<<total, 32, 0, st(stream)>>>((const uint8_t*) w1, d1, x1, n1, c1,
                                                                 (const uint8_t*) w2, d2, x2, c2);
  else
    conf_dots_kernel<quant::kF32><<<total, 32, 0, st(stream)>>>((const uint8_t*) w1, d1, x1, n1, c1,
                                                                (const uint8_t*) w2, d2, x2, c2);
  return ok();
}

extern "C" uint64_t q4x_df_topk_scratch(uint32_t rows) {
  return (uint64_t) (rows ? rows : 1) * sizeof(TopkRowScratch);
}

extern "C" bool q4x_df_topk(const float* logits, uint32_t rows, uint32_t vocab, uint32_t k, float* val, int32_t* idx,
                            void* stream) {
  if (!logits || !val || !idx || !rows || !k || k > Q4X_DF_TOPK || vocab < k || vocab > (uint32_t) INT32_MAX)
    return false;
  topk_kernel<<<rows, kThreads, 0, st(stream)>>>(logits, vocab, k, val, idx);
  return ok();
}

extern "C" bool q4x_df_topk_fast(const float* logits, uint32_t rows, uint32_t vocab, uint32_t k, float* val,
                                 int32_t* idx, void* scratch, void* stream) {
  if (!logits || !val || !idx || !rows || !k || k > Q4X_DF_TOPK || vocab < k || vocab > (uint32_t) INT32_MAX)
    return false;
  const cudaStream_t ss = st(stream);
  if (!scratch || rows >= 32 || vocab < 4096) {
    topk_kernel<<<rows, kThreads, 0, ss>>>(logits, vocab, k, val, idx);
    return ok();
  }
  auto* sc = (TopkRowScratch*) scratch;
  topk_part_kernel<<<dim3(rows, kTopkSplit), kThreads, 0, ss>>>(logits, vocab, k, sc);
  if (!ok()) return false;
  topk_merge_kernel<<<rows, 32, 0, ss>>>(sc, k, val, idx);
  return ok();
}

extern "C" bool q4x_df_select(const float* val, const int32_t* idx, uint32_t rows, uint32_t k, const float* hp,
                              uint32_t rank, const void* pred, const void* succ, uint32_t vocab, int32_t anchor,
                              float post_softcap, int32_t* path, void* stream) {
  if (!val || !idx || !hp || !pred || !succ || !path || !rows || !k || k > Q4X_DF_TOPK || !rank ||
      rank % Q4X_KV_BLOCK || !vocab || anchor < 0 || (uint32_t) anchor >= vocab || !std::isfinite(post_softcap) ||
      !(post_softcap >= 0.0f))
    return false;
  select_lanes_kernel<kCbQ8><<<1, 512, 0, st(stream)>>>(val, idx, rows, k, hp, rank, (const uint8_t*) pred,
                                                        (const uint8_t*) succ, vocab, nullptr, anchor, post_softcap,
                                                        path);
  return ok();
}

extern "C" bool q4x_df_select_lanes_typed(const float* val, const int32_t* idx, uint32_t lanes, uint32_t rows_per_lane,
                                          uint32_t k, const float* hp, uint32_t rank, uint32_t cb_type,
                                          const void* pred, const void* succ, uint32_t vocab, const int32_t* anchors,
                                          float post_softcap, int32_t* path, void* stream) {
  if (!val || !idx || !hp || !pred || !succ || !anchors || !path || !lanes || !rows_per_lane || !k ||
      k > Q4X_DF_TOPK || !rank || rank % Q4X_KV_BLOCK || !vocab || !std::isfinite(post_softcap) ||
      !(post_softcap >= 0.0f))
    return false;
  if (cb_type == QTYPE_Q8_0)
    select_lanes_kernel<kCbQ8><<<lanes, 512, 0, st(stream)>>>(val, idx, rows_per_lane, k, hp, rank,
                                                              (const uint8_t*) pred, (const uint8_t*) succ, vocab,
                                                              anchors, -1, post_softcap, path);
  else if (cb_type == QTYPE_BF16)
    select_lanes_kernel<kCbBf16><<<lanes, 512, 0, st(stream)>>>(val, idx, rows_per_lane, k, hp, rank,
                                                                (const uint8_t*) pred, (const uint8_t*) succ, vocab,
                                                                anchors, -1, post_softcap, path);
  else if (cb_type == QTYPE_Q4_K && (rank % QTYPE_Q4_K_VALUES) == 0u)
    select_lanes_kernel<kCbQ4K><<<lanes, 512, 0, st(stream)>>>(val, idx, rows_per_lane, k, hp, rank,
                                                               (const uint8_t*) pred, (const uint8_t*) succ, vocab,
                                                               anchors, -1, post_softcap, path);
  else
    return false;
  return ok();
}

extern "C" bool q4x_df_select_lanes(const float* val, const int32_t* idx, uint32_t lanes, uint32_t rows_per_lane,
                                    uint32_t k, const float* hp, uint32_t rank, const void* pred, const void* succ,
                                    uint32_t vocab, const int32_t* anchors, float post_softcap, int32_t* path,
                                    void* stream) {
  return q4x_df_select_lanes_typed(val, idx, lanes, rows_per_lane, k, hp, rank, QTYPE_Q8_0, pred, succ, vocab, anchors,
                                   post_softcap, path, stream);
}
