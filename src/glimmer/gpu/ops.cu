/* SPDX-License-Identifier: MIT */
// ops (src/glimmer/gpu/ops.h): the forward's small steps, each as ref.py computes it, in F32
#include <cmath>
#include "port.h"

#include "block.h"
#include "launch.h"
#include "quant.h"
#include "round.h"
#include "lane.h"
#include "q8_round.h"
#include "x16.h"
#include "x16side.h"
#include "router.h"

extern "C" {
#include "kvfmt.h"
#include "mm.h"
#include "ops.h"
}

namespace {

using launches::kThreads;
using launches::grid;
using launches::st;
using launches::ok;

constexpr int kWave = 32;
constexpr float kEngramDotFloor = 1e-6f; // the gate's |dot| floor before the square root


template <quant::Type T>
__global__ void embed_kernel(const uint8_t* table, uint32_t dim, const int32_t* ids, uint32_t hc, float* h) {
  using B = quant::Block<T>;
  constexpr int per = B::values / quant::kChunk;
  const uint32_t t = blockIdx.x;
  const int32_t id = ids[t];
  if (id < 0) {
    for (uint32_t c = threadIdx.x; c < dim; c += kThreads)
      for (uint32_t k = 0; k < hc; k++) h[((uint64_t) t * hc + k) * dim + c] = 0.0f;
    return;
  }
  const uint8_t* row = table + (uint64_t) (uint32_t) id * (dim / B::values) * B::bytes;
  for (uint32_t c = threadIdx.x; c < dim / quant::kChunk; c += kThreads) {
    float v[quant::kChunk];
    quant::decode<T>(row + (c / per) * B::bytes, (int) (c % per), v);
#if defined(__CUDACC__)
#pragma unroll
#endif
    for (int j = 0; j < quant::kChunk; j++)
      for (uint32_t k = 0; k < hc; k++)
        h[((uint64_t) t * hc + k) * dim + c * quant::kChunk + j] = rnd::bf16_round(v[j]);
  }
}

// x16 (when not NULL): y as mm_x16 would put it, rows past `rows` (a block each) zero to a whole tile
constexpr uint32_t kRmsRun = 8;  // a 6144-wide row's 24 values a thread in 3 runs
// x16 (with it): row t's values at columns c0 .. c0 + n of an xts-wide tile (ops_rms_x16's: c0 0, xts n)
// row `row` of a norm (rms_kernel's block, rms_many_kernel's): its sums and each value's ops in one order
// ctl (when not NULL, x its out, xs n): row's values first the loop control's (ops_rms_x16_ctrl), each written to out
// by the thread that sums it and reads it back - the norm's sums and ops on the values unchanged
__device__ __attribute__((always_inline)) inline void rms_row(const float* x, uint32_t n, uint32_t xs, const float* w,
                                                              float eps, float* y, uint32_t ys, uint32_t rows,
                                                              gl_f16* x16, int32_t* overflow, uint32_t xts,
                                                              uint32_t c0, uint32_t row, float* lds,
                                                              const OpsCtrl* ctl = nullptr) {
  if (row >= rows) {  // a pad row of x16's last tile
    for (uint32_t i = threadIdx.x; i < n; i += kThreads) mm::x16_put(x16, row, c0 + i, xts, 0.0f, overflow);
    return;
  }
  float* yr = y ? y + (uint64_t) row * ys : nullptr;  // (NULL: the f16 alone - a reader of x16 only)
  // a thread's values kRmsRun at a time, their loads in flight together (a block a row: its latency), each sum's
  // adds and each value's ops in rms_kernel's order - y may be x, so a run's loads before its stores
  float ss = 0;
  if (ctl) {
    const uint64_t o = (uint64_t) row * n;
    const float *cx = ctl->x + o, *cm = ctl->m + o, *cg = ctl->gain + o, *cf = ctl->forget + o;
    float* co = ctl->out ? ctl->out + o : nullptr;
    constexpr uint32_t kCtrlRegs = 24;  // caches up to 6144 floats/row in registers (Mini 2304 -> 9, Small 4608 -> 18)
    if (n <= kCtrlRegs * kThreads) {
      float reg[kCtrlRegs];
#pragma unroll
      for (uint32_t j = 0; j < kCtrlRegs; j++) {
        const uint32_t i = threadIdx.x + j * kThreads;
        if (i < n) {
          const float v = (cx[i] - tanhf(cf[i]) * cx[i]) + tanhf(cg[i]) * cm[i];
          if (co) co[i] = v;
          reg[j] = v;
          ss += v * v;
        }
      }
      const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) n + eps);
#pragma unroll
      for (uint32_t j = 0; j < kCtrlRegs; j++) {
        const uint32_t i = threadIdx.x + j * kThreads;
        if (i < n) {
          const float ov = w ? (reg[j] * r) * w[i] : reg[j] * r;
          if (yr) yr[i] = ov;
          if (x16) mm::x16_put(x16, row, c0 + i, xts, ov, overflow);
        }
      }
      return;
    }
#pragma unroll kRmsRun
    for (uint32_t i = threadIdx.x; i < n; i += kThreads) {
      const float v = (cx[i] - tanhf(cf[i]) * cx[i]) + tanhf(cg[i]) * cm[i];  // ink2's loop_ctrl_kernel's
      if (co) co[i] = v;
      ss += v * v;
    }
    const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) n + eps);
    for (uint32_t i = threadIdx.x; i < n; i += kThreads) {
      const float v = co ? co[i] : (cx[i] - tanhf(cf[i]) * cx[i]) + tanhf(cg[i]) * cm[i];
      const float ov = w ? (v * r) * w[i] : v * r;
      if (yr) yr[i] = ov;
      if (x16) mm::x16_put(x16, row, c0 + i, xts, ov, overflow);
    }
    return;
  }
  const float* xr = x + (uint64_t) row * xs;
#pragma unroll kRmsRun
  for (uint32_t i = threadIdx.x; i < n; i += kThreads) ss += xr[i] * xr[i];
  const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) n + eps);
  for (uint32_t i0 = threadIdx.x; i0 < n; i0 += kRmsRun * kThreads) {
    float v[kRmsRun], g[kRmsRun];
    for (uint32_t u = 0; u < kRmsRun; u++) {
      const uint32_t i = i0 + u * kThreads;
      v[u] = i < n ? xr[i] : 0.0f, g[u] = w && i < n ? w[i] : 0.0f;
    }
    for (uint32_t u = 0; u < kRmsRun; u++) {
      const uint32_t i = i0 + u * kThreads;
      if (i >= n) break;
      const float o = w ? (v[u] * r) * g[u] : v[u] * r;
      if (yr) yr[i] = o;
      if (x16) mm::x16_put(x16, row, c0 + i, xts, o, overflow);
    }
  }
}

__global__ void rms_kernel(const float* x, uint32_t n, uint32_t xs, const float* w, float eps, float* y, uint32_t ys,
                           uint32_t rows, gl_f16* x16, int32_t* overflow, uint32_t xts, uint32_t c0) {
  __shared__ float lds[kThreads];
  rms_row(x, n, xs, w, eps, y, ys, rows, x16, overflow, xts, c0, blockIdx.x, lds);
}

// ops_rms_x16_many's parts: blockIdx.y the part, blockIdx.x its row
struct RmsParts {
  const float* x[OPS_RMS_MANY];
  const float* w[OPS_RMS_MANY];
  float* y[OPS_RMS_MANY];
  gl_f16* x16[OPS_RMS_MANY];
  uint32_t xs[OPS_RMS_MANY], ys[OPS_RMS_MANY], xts[OPS_RMS_MANY], c0[OPS_RMS_MANY];
};
__global__ void rms_many_kernel(RmsParts p, uint32_t n, float eps, uint32_t rows, int32_t* overflow) {
  __shared__ float lds[kThreads];
  const uint32_t b = blockIdx.y;
  rms_row(p.x[b], n, p.xs[b], p.w[b], eps, p.y[b], p.ys[b], rows, p.x16[b], overflow, p.xts[b], p.c0[b], blockIdx.x, lds);
}

struct RmsCtrlParts {
  OpsCtrl c[OPS_RMS_MANY];
  const float* w[OPS_RMS_MANY];
  float* y[OPS_RMS_MANY];
  gl_f16* x16[OPS_RMS_MANY];
  uint32_t ys[OPS_RMS_MANY], xts[OPS_RMS_MANY], c0[OPS_RMS_MANY];
};
__global__ void rms_ctrl_many_kernel(RmsCtrlParts p, uint32_t n, float eps, uint32_t rows, int32_t* overflow) {
  __shared__ float lds[kThreads];
  const uint32_t b = blockIdx.y;
  OpsCtrl cb = p.c[0];
#pragma unroll
  for (uint32_t i = 1; i < OPS_RMS_MANY; i++)
    if (i == b) cb = p.c[i];
  rms_row(cb.out, n, n, p.w[b], eps, p.y[b], p.ys[b], rows, p.x16[b], overflow, p.xts[b], p.c0[b], blockIdx.x, lds,
          &cb);
}

struct RmsPtrs {
  const float* x[OPS_RUNS_MAX];
};
__global__ void rms_ptrs_kernel(RmsPtrs p, uint32_t n, const float* w, float eps, float* y, uint32_t ys) {
  __shared__ float lds[kThreads];
  const uint32_t r = blockIdx.x;
  rms_row(p.x[r], n, n, w, eps, y + (uint64_t) r * ys, ys, 1, nullptr, nullptr, n, 0, 0, lds);
}

__global__ void add_strided_kernel(float* y, uint32_t ys, const float* a, uint32_t as, uint32_t n, uint32_t rows) {
  const uint64_t idx = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (idx >= (uint64_t) rows * n) return;
  const uint32_t r = (uint32_t) (idx / n), c = (uint32_t) (idx % n);
  y[(uint64_t) r * ys + c] += a[(uint64_t) r * as + c];
}

__global__ void rope_kernel(float* x, uint32_t heads, uint32_t head_dim, uint32_t rope_dim, uint32_t stride,
                            const float* freqs, const int32_t* pos, bool inverse, uint32_t n_tok) {
  const uint32_t half = rope_dim / 2;
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) n_tok * heads * half) return;
  const uint32_t p = i % half, hd = (i / half) % heads, t = (uint32_t) (i / half / heads);
  float* v = x + (uint64_t) t * stride + (uint64_t) hd * head_dim + (head_dim - rope_dim) + 2 * p;
  const float ang = (float) pos[t] * freqs[p];
  const float c = cosf(ang), s = inverse ? -sinf(ang) : sinf(ang);
  const float a = v[0], b = v[1];
  v[0] = a * c - b * s;
  v[1] = a * s + b * c;
}

// caches cos/sin once in LDS per (token, head-group) for heads > 1 && half <= kThreads (0-ULP identical to rope_kernel)
__global__ __launch_bounds__(kThreads) void rope_cached_kernel(float* x, uint32_t heads, uint32_t head_dim,
                                                               uint32_t rope_dim, uint32_t stride, const float* freqs,
                                                               const int32_t* pos, bool inverse, uint32_t hpb) {
  __shared__ float cs[2 * kThreads];
  const uint32_t t = blockIdx.x, h0 = blockIdx.y * hpb;
  const uint32_t h1 = h0 + hpb < heads ? h0 + hpb : heads;
  const uint32_t half = rope_dim / 2;
  if (threadIdx.x < half) {
    const float ang = (float) pos[t] * freqs[threadIdx.x];
    cs[threadIdx.x] = cosf(ang);
    cs[kThreads + threadIdx.x] = inverse ? -sinf(ang) : sinf(ang);
  }
  __syncthreads();
  float* xt = x + (uint64_t) t * stride + (uint64_t) h0 * head_dim + (head_dim - rope_dim);
  const uint32_t nh = h1 - h0;
  if ((half & (half - 1u)) == 0) {
    const uint32_t p = threadIdx.x & (half - 1u);
    const float c = cs[p], s = cs[kThreads + p];
    const uint32_t h_step = kThreads / half;
    for (uint32_t hd = threadIdx.x / half; hd < nh; hd += h_step) {
      float* v = xt + (uint64_t) hd * head_dim + 2 * p;
      const float a = v[0], b = v[1];
      v[0] = a * c - b * s;
      v[1] = a * s + b * c;
    }
  } else {
    const uint32_t count = nh * half;
    for (uint32_t i = threadIdx.x; i < count; i += kThreads) {
      const uint32_t p = i % half, hd = i / half;
      float* v = xt + (uint64_t) hd * head_dim + 2 * p;
      const float c = cs[p], s = cs[kThreads + p];
      const float a = v[0], b = v[1];
      v[0] = a * c - b * s;
      v[1] = a * s + b * c;
    }
  }
}

// a key's whole tail a block a token (ops_kv_finish): rms_kernel's norm (its threads, its block_sum), rope_kernel's
// rotation of the last rope_dim, round.h's FP8 a wave a block of 32, then the row to kv and to the ring at pos % slots
// - each step the separate kernel's arithmetic in its order, so its bits. q (or NULL): the token's qh heads' queries
// roped too, rope_kernel's arithmetic pair for pair (cos/sin cached once in LDS)
__device__ inline void kv_finish_tok(float* x, uint32_t hd, const float* w, float eps, uint32_t rd, const float* freqs,
                                     int32_t p_tok, uint8_t* ring, uint32_t slots, float* qt, uint32_t qh, float* lds,
                                     float* row, float* cs) {
  float ss = 0;
  for (uint32_t i = threadIdx.x; i < hd; i += kThreads) {
    const float xi = x[i];
    row[i] = xi;
    ss += xi * xi;
  }
  const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) hd + eps);
  for (uint32_t i = threadIdx.x; i < hd; i += kThreads) row[i] = (row[i] * r) * w[i];
  __syncthreads();
  const uint32_t half = rd / 2;
  for (uint32_t p = threadIdx.x; p < half; p += kThreads) {
    float* v = row + (hd - rd) + 2 * p;
    const float ang = (float) p_tok * freqs[p];
    const float c = cosf(ang), sn = sinf(ang);
    if (qt) cs[2 * p] = c, cs[2 * p + 1] = sn;
    const float a = v[0], b = v[1];
    v[0] = a * c - b * sn;
    v[1] = a * sn + b * c;
  }
  __syncthreads();
  const uint32_t lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  uint8_t* out = ring ? ring + (uint64_t) ((uint32_t) p_tok % slots) * kv_row_bytes(KV_FP8, hd) : nullptr;
  for (uint32_t b = wave; b < hd / rnd::kFp8Block; b += kThreads / kWave) {  // the whole wave a block
    const uint32_t i = b * rnd::kFp8Block + lane;
    uint32_t code, scale;
    x[i] = rnd::fp8_block_coded(row[i], code, scale);
    if (out) {
      out[i] = (uint8_t) code;
      if (!lane) out[hd + b] = (uint8_t) scale;
    }
  }
  if (!qt || !half) return;
  if (half <= kThreads && (half & (half - 1u)) == 0) {
    const uint32_t p = threadIdx.x & (half - 1u);
    const float c = cs[2 * p], s = cs[2 * p + 1];
    const uint32_t h_step = kThreads / half;
    for (uint32_t h = threadIdx.x / half; h < qh; h += h_step) {
      float* v = qt + (uint64_t) h * hd + (hd - rd) + 2 * p;
      const float a = v[0], b = v[1];
      v[0] = a * c - b * s;
      v[1] = a * s + b * c;
    }
  } else {
    for (uint32_t i = threadIdx.x; i < qh * half; i += kThreads) {
      const uint32_t p = i % half;
      float* v = qt + (uint64_t) (i / half) * hd + (hd - rd) + 2 * p;
      const float c = cs[2 * p], s = cs[2 * p + 1];
      const float a = v[0], b = v[1];
      v[0] = a * c - b * s;
      v[1] = a * s + b * c;
    }
  }
}

__global__ void kv_finish_kernel(float* kv, uint32_t hd, const float* w, float eps, uint32_t rd, const float* freqs,
                                 const int32_t* pos, uint8_t* ring, uint32_t slots, float* q, uint32_t qh) {
  __shared__ float lds[kThreads];
  __shared__ float row[OPS_MAX_KV_DIM];
  __shared__ float cs[OPS_MAX_KV_DIM];
  const uint32_t t = blockIdx.x;
  kv_finish_tok(kv + (uint64_t) t * hd, hd, w, eps, rd, freqs, pos[t], ring, slots,
                q ? q + (uint64_t) t * qh * hd : nullptr, qh, lds, row, cs);
}

template <uint32_t N>
struct KvFinishBatch {
  OpsKvFinishRun r[N];
};

template <uint32_t N>
__global__ void kv_finish_runs_kernel(KvFinishBatch<N> b, uint32_t hd, const float* w, float eps, uint32_t rd,
                                      const float* freqs, uint32_t slots, uint32_t qh) {
  __shared__ float lds[kThreads];
  __shared__ float row[OPS_MAX_KV_DIM];
  __shared__ float cs[OPS_MAX_KV_DIM];
  const OpsKvFinishRun& run = b.r[blockIdx.y];
  const uint32_t t = blockIdx.x;
  if (t >= run.n_tok) return;
  kv_finish_tok(run.kv + (uint64_t) t * hd, hd, w, eps, rd, freqs, run.pos[t], (uint8_t*) run.ring, slots,
                run.q ? run.q + (uint64_t) t * qh * hd : nullptr, qh, lds, row, cs);
}

// (BF16); dot = sum((h * w) * key) * (rstd(h) * rstd(key)) * scale; h += sigmoid(signed sqrt(dot)) * value
__global__ void engram_gate_kernel(float* h, const float* kv, const float* gw, uint32_t n_tok, uint32_t hc,
                                   uint32_t dim, float eps, float scale) {
  __shared__ float lds[kThreads];
  __shared__ float gate;
  const uint32_t k = blockIdx.x;
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    float* hk = h + ((uint64_t) t * hc + k) * dim;
    const float* key = kv + ((uint64_t) t * (hc + 1) + k) * dim;
    const float* value = kv + ((uint64_t) t * (hc + 1) + hc) * dim;
    float sh = 0, sk = 0, dot = 0;
    for (uint32_t d = threadIdx.x; d < dim; d += kThreads) {
      const float w = gw[(uint64_t) k * dim + d];
      sh += hk[d] * hk[d], sk += key[d] * key[d], dot += (hk[d] * w) * key[d];
    }
    sh = block_sum<kThreads>(sh, lds), sk = block_sum<kThreads>(sk, lds), dot = block_sum<kThreads>(dot, lds);
    if (threadIdx.x == 0) {
      const float rstd = (1.0f / sqrtf(sh / (float) dim + eps)) * (1.0f / sqrtf(sk / (float) dim + eps));
      const float x = dot * rstd * scale;
      const float ax = fabsf(x);
      gate = sigmoid(copysignf(sqrtf(ax < kEngramDotFloor ? kEngramDotFloor : ax), x));
    }
    __syncthreads();
    for (uint32_t d = threadIdx.x; d < dim; d += kThreads) hk[d] = hk[d] + gate * value[d];
  }
}

// a block a token: router.h's (its scores, the k greatest by its first wave, their weights)
template <int Score>
__global__ void router_kernel(const float* logits, const float* bias, uint32_t n_exp, uint32_t k, float scale,
                              int32_t* idx, float* w) {
  __shared__ float sc[OPS_MAX_EXPERTS], keys[OPS_MAX_EXPERTS];
  router::token<Score>(logits, bias, n_exp, k, scale, blockIdx.x, kThreads, sc, keys, idx, w, nullptr);
}

// 8 waves per block = 8 tokens per block, 0 LDS, 0 barriers (exact router::token_wave bits for n_exp <= 256)
template <int Score, int R>
__global__ __launch_bounds__(kThreads) void router_wave_kernel(const float* logits, const float* bias, uint32_t n_exp,
                                                               uint32_t k, float scale, uint32_t n_tok, int32_t* idx,
                                                               float* w) {
  const uint32_t t = blockIdx.x * (kThreads / 32u) + (threadIdx.x >> 5);
  if (t >= n_tok) return;
  router::token_wave<Score, R>(logits, bias, n_exp, k, scale, t, idx, w, nullptr);
}

// x16 (when not NULL): h as mm_x16 would put it, the rows past n_tok zero to a whole tile (2D: zero 64-bit div/mod)
__global__ void swiglu_kernel(const float* g, const float* u, uint32_t n, float lim, const float* scale,
                              uint32_t n_tok, uint32_t rows, float* h, gl_f16* x16, int32_t* overflow) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= n) return;
  for (uint32_t t = blockIdx.y; t < rows; t += gridDim.y) {
    if (t >= n_tok) {
      if (x16) mm::x16_put(x16, t, c, n, 0.0f, overflow);
      continue;
    }
    const uint64_t i = (uint64_t) t * n + c;
    const float v = swiglu_clamped(g[i], u[i], lim), o = scale ? v * scale[t] : v;
    if (h) h[i] = o;
    if (x16) mm::x16_put(x16, t, c, n, o, overflow);
  }
}

// float4 vectorized SwiGLU (64 threads/block -> 32 blocks at n=8192 S=1 for high CU fill, 4x fewer memory ops, 0-ULP)
constexpr uint32_t kSwi4Threads = 64;
__global__ __launch_bounds__(kSwi4Threads) void swiglu4_kernel(const float4* __restrict__ g,
                                                               const float4* __restrict__ u, uint32_t n4, float lim,
                                                               const float* __restrict__ scale, uint32_t n_tok,
                                                               float4* __restrict__ h) {
  const uint32_t c4 = blockIdx.x * kSwi4Threads + threadIdx.x;
  if (c4 >= n4) return;
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    const uint64_t i = (uint64_t) t * n4 + c4;
    const float4 gv = g[i], uv = u[i];
    const float sc = scale ? scale[t] : 1.0f;
    const auto op = [&](float a, float b) -> float {
      const float v = swiglu_clamped(a, b, lim);
      return scale ? v * sc : v;
    };
    h[i] = make_float4(op(gv.x, uv.x), op(gv.y, uv.y), op(gv.z, uv.z), op(gv.w, uv.w));
  }
}

// Fused ops_swiglu + mm_x16_rows (when idx != NULL) or dense ops_swiglu_x16 with h == NULL (idx == NULL):
// 8 adjacent columns per thread in tiled order (coalesced 16-byte stores, float4 loads), bit-exact.
constexpr uint32_t kSwiRun = 8;
__global__ void swiglu_x16_rows_kernel(const float* __restrict__ g, const float* __restrict__ u, uint32_t cols,
                                       float lim, const float* __restrict__ scale, const int32_t* __restrict__ idx,
                                       uint32_t slots, gl_f16* __restrict__ x16, int32_t* overflow) {
  const uint64_t o = ((uint64_t) blockIdx.x * kThreads + threadIdx.x) * kSwiRun;
  const uint64_t tile = (uint64_t) mm::kTile * cols;
  const uint32_t in = (uint32_t) (o % tile), frag = in % mm::kFrag;
  const uint32_t t = (uint32_t) (o / tile) * mm::kTile + frag / mm::kTile;
  const uint32_t pad = (slots + mm::kTile - 1) / mm::kTile * mm::kTile;
  if (t >= (idx ? slots : pad)) return;
  const uint32_t c = in / mm::kFrag * mm::kTile + frag % mm::kTile;
  const int32_t r = idx ? idx[t] : (t < slots ? (int32_t) t : -1);
  gl_f16 h[kSwiRun];
  bool over = false;
  if (r >= 0) {
    const uint64_t base = (uint64_t) r * cols + c;
    const float4* gp = (const float4*) (g + base);
    const float4* up = (const float4*) (u + base);
    const float4 ga = gp[0], gb = gp[1], ua = up[0], ub = up[1];
    const float gv[kSwiRun] = {ga.x, ga.y, ga.z, ga.w, gb.x, gb.y, gb.z, gb.w};
    const float uv[kSwiRun] = {ua.x, ua.y, ua.z, ua.w, ub.x, ub.y, ub.z, ub.w};
    const float sc = scale ? scale[r] : 1.0f;
#pragma unroll
    for (uint32_t j = 0; j < kSwiRun; j++) {
      const float v = swiglu_clamped(gv[j], uv[j], lim);
      float val = scale ? v * sc : v;
      over |= !(fabsf(val) <= mm::kF16Max);
      gl_keep(val);
      h[j] = (gl_f16) val;
    }
  } else {
#pragma unroll
    for (uint32_t j = 0; j < kSwiRun; j++) h[j] = (gl_f16) 0.0f;
  }
  if (over) atomicOr(overflow, 1);
  __builtin_memcpy(x16 + o, h, sizeof h);
}

// the lane's (lane.h): the same activation in operations the CPU repeats bit for bit
__global__ void swiglu_lane_kernel(const float* g, const float* u, uint32_t n, float lim, const float* scale,
                                   uint32_t n_tok, float* h) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) n * n_tok) return;
  h[i] = lane_swiglu(g[i], u[i], lim, scale[i / n]);
}

// dst[i][:] = src[idx[i]][:], rows of len
__global__ void gather_rows_kernel(float* dst, const float* src, const int32_t* idx, uint32_t n, uint32_t len) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i < (uint64_t) n * len) dst[i] = src[(uint64_t) idx[i / len] * len + i % len];
}

// y[t][d] = sum over j < m of src[idx[t * m + j]][d], in j's order from 0 (or ascending row index when Asc: ascending
// expert id for route_tok / q4x_expert_tiles, matching the host's summation order bit for bit; sorted once per block
// in LDS instead of per-thread, 2D launch avoids 64-bit div/mod)
// add (when not NULL): its value added after the sum, as ops_add after it would
template <bool Asc>
__global__ void gather_sum_kernel(float* y, const float* src, const int32_t* idx, uint32_t m, uint32_t n,
                                  uint32_t dim, const float* add) {
  __shared__ int32_t ord[Asc ? OPS_MAX_TOPK : 1];
  const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
  for (uint32_t t = blockIdx.y; t < n; t += gridDim.y) {
    if constexpr (Asc) {
      if (threadIdx.x == 0) {
        for (uint32_t j = 0; j < m; j++) ord[j] = idx[(uint64_t) t * m + j];
        for (uint32_t a = 1; a < m; a++)
          for (uint32_t c = a; c > 0 && ord[c] < ord[c - 1]; c--) {
            const int32_t tmp = ord[c];
            ord[c] = ord[c - 1], ord[c - 1] = tmp;
          }
      }
      __syncthreads();
    }
    if (d < dim) {
      float s = 0.0f;
      if constexpr (Asc) {
        for (uint32_t j = 0; j < m; j++) s += src[(uint64_t) ord[j] * dim + d];
      } else {
        for (uint32_t j = 0; j < m; j++) s += src[(uint64_t) idx[(uint64_t) t * m + j] * dim + d];
      }
      const uint64_t i = (uint64_t) t * dim + d;
      y[i] = add ? s + add[i] : s;
    }
    if constexpr (Asc)
      if (t + gridDim.y < n) __syncthreads();
  }
}

// float4 vectorized gather_sum_kernel: exact per-component summation order (100% bit-exact), 4x fewer load instructions
template <bool Asc, uint32_t FixedM = 0u>
__global__ void gather_sum4_kernel(float4* __restrict__ y, const float4* __restrict__ src, const int32_t* __restrict__ idx,
                                   uint32_t m, uint32_t n, uint32_t dim4, const float4* __restrict__ add) {
  __shared__ int32_t ord[OPS_MAX_TOPK];
  const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
  const bool cache_idx = Asc || FixedM > 0u || m <= OPS_MAX_TOPK;
  for (uint32_t t = blockIdx.y; t < n; t += gridDim.y) {
    if constexpr (Asc) {
      if (threadIdx.x == 0) {
        for (uint32_t j = 0; j < m; j++) ord[j] = idx[(uint64_t) t * m + j];
        for (uint32_t a = 1; a < m; a++)
          for (uint32_t c = a; c > 0 && ord[c] < ord[c - 1]; c--) {
            const int32_t tmp = ord[c];
            ord[c] = ord[c - 1], ord[c - 1] = tmp;
          }
      }
      __syncthreads();
    } else if (cache_idx) {
      const uint32_t mc = FixedM ? FixedM : m;
      if (threadIdx.x < mc) ord[threadIdx.x] = idx[(uint64_t) t * mc + threadIdx.x];
      __syncthreads();
    }
    if (d < dim4) {
      float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if constexpr (FixedM == 16u) {
        float4 v[8];
#pragma unroll
        for (uint32_t j = 0; j < 8u; j++) v[j] = src[(uint64_t) ord[j] * dim4 + d];
#pragma unroll
        for (uint32_t j = 0; j < 8u; j++) s.x += v[j].x, s.y += v[j].y, s.z += v[j].z, s.w += v[j].w;
#pragma unroll
        for (uint32_t j = 0; j < 8u; j++) v[j] = src[(uint64_t) ord[8u + j] * dim4 + d];
#pragma unroll
        for (uint32_t j = 0; j < 8u; j++) s.x += v[j].x, s.y += v[j].y, s.z += v[j].z, s.w += v[j].w;
      } else if (cache_idx) {
        for (uint32_t j = 0; j < m; j++) {
          const float4 v = src[(uint64_t) ord[j] * dim4 + d];
          s.x += v.x, s.y += v.y, s.z += v.z, s.w += v.w;
        }
      } else {
        for (uint32_t j = 0; j < m; j++) {
          const float4 v = src[(uint64_t) idx[(uint64_t) t * m + j] * dim4 + d];
          s.x += v.x, s.y += v.y, s.z += v.z, s.w += v.w;
        }
      }
      const uint64_t i = (uint64_t) t * dim4 + d;
      if (add) {
        const float4 a = add[i];
        s.x += a.x, s.y += a.y, s.z += a.z, s.w += a.w;
      }
      y[i] = s;
    }
    if (cache_idx && t + gridDim.y < n) __syncthreads();
  }
}

__global__ void scale_kernel(float* x, uint64_t n, float s) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i < n) x[i] = x[i] * s;
}

__global__ void softcap_kernel(float* x, uint64_t n, float cap) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i < n) x[i] = cap * tanhf(x[i] / cap);
}

// a copy: a 16-byte word a thread, then the last bytes (fewer than 16) a byte a thread
__global__ void copy_kernel(uint4* dst, const uint4* src, uint64_t words, uint8_t* dst_tail, const uint8_t* src_tail,
                            uint32_t tail) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i < words)
    dst[i] = src[i];
  else if (i - words < tail)
    dst_tail[i - words] = src_tail[i - words];
}

// one thread until *flag (host memory the GPU maps) holds value, or value with its top bit (the poster's failure):
// a system-scope acquire, so what the host wrote before it is seen by the kernels after
__global__ void wait_kernel(const uint32_t* flag, uint32_t value) {
  constexpr uint32_t kFailed = 0x80000000u;
  constexpr int kNap = 2;  // s_sleep's units (64 clocks each) between looks
  for (;;) {
    const uint32_t v = gl_load_acquire_system(flag);
    if ((v & ~kFailed) == value) break;
    gl_sleep(kNap);
  }
}

// rows idx[0 .. n) of src copied to the same rows of dst (len floats a row)
__global__ void copy_rows_kernel(float* dst, const float* src, const int32_t* idx, uint32_t n, uint32_t len) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t) n * len) return;
  const uint64_t at = (uint64_t) idx[i / len] * len + i % len;
  dst[at] = src[at];
}

__global__ void add_kernel(float* y, const float* a, uint64_t n) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i < n) y[i] += a[i];
}

}  // namespace

extern "C" bool ops_embed(uint32_t type, const void* table, uint32_t dim, const int32_t* ids, uint32_t n_tok,
                          uint32_t hc, float* h, void* stream) {
  if (!table || !ids || !h || !dim || !n_tok || !hc) return false;
  const uint8_t* tb = (const uint8_t*) table;
  switch (type) {
    case quant::kQ4_K:
      if (dim % quant::Block<quant::kQ4_K>::values) return false;
      embed_kernel<quant::kQ4_K><<<n_tok, kThreads, 0, st(stream)>>>(tb, dim, ids, hc, h);
      break;
    case quant::kQ5_K:
      if (dim % quant::Block<quant::kQ5_K>::values) return false;
      embed_kernel<quant::kQ5_K><<<n_tok, kThreads, 0, st(stream)>>>(tb, dim, ids, hc, h);
      break;
    case quant::kQ6_K:
      if (dim % quant::Block<quant::kQ6_K>::values) return false;
      embed_kernel<quant::kQ6_K><<<n_tok, kThreads, 0, st(stream)>>>(tb, dim, ids, hc, h);
      break;
    case quant::kQ8_0:
      if (dim % quant::Block<quant::kQ8_0>::values) return false;
      embed_kernel<quant::kQ8_0><<<n_tok, kThreads, 0, st(stream)>>>(tb, dim, ids, hc, h);
      break;
    case quant::kBF16:
      if (dim % quant::Block<quant::kBF16>::values) return false;
      embed_kernel<quant::kBF16><<<n_tok, kThreads, 0, st(stream)>>>(tb, dim, ids, hc, h);
      break;
    default: return false;
  }
  return ok();
}

// ops_rms_add_rms: a row a block - when POST is true, norms y (w_post), adds to h, then norms h (w_next) into xn.
// When POST is false (w_post == NULL: MiniCPM5 / DSpark), drops v[REGS] and the first block_sum (-24 VGPRs -> ~2x
// occupancy), and specializes REGS=8 when dim <= 2048 (8 VGPRs total instead of 48!). 0-ULP identical.
constexpr uint32_t kRmsAddRegs = 28;   // widest row: 7,168 (28 values/thread of 256; covers Muse D=6,656)
constexpr uint32_t kRmsAddNarrow = 8;  // narrow row: <= 2,048 (8 values/thread of 256)
static_assert(kRmsAddRegs * kThreads == OPS_RMS_ADD_MAX_DIM, "ops.h's widest row the kernel's");
template <bool POST, bool X16, bool Q8, uint32_t REGS>
__global__ __launch_bounds__(kThreads) void rms_add_rms_kernel(float* __restrict__ h, float* __restrict__ y,
                                                               const float* __restrict__ w_post,
                                                               const float* __restrict__ w_next, float eps, uint32_t n,
                                                               uint32_t rows, float* __restrict__ xn,
                                                               gl_f16* __restrict__ x16, int32_t* __restrict__ overflow,
                                                               int8_t* __restrict__ xq, float* __restrict__ xqd,
                                                               float* __restrict__ tap_dst, uint32_t tap_stride) {
  if constexpr (X16) {
    if (blockIdx.x >= rows) {
      for (uint32_t i = threadIdx.x; i < n; i += kThreads) mm::x16_put(x16, blockIdx.x, i, n, 0.0f, overflow);
      return;
    }
  }
  __shared__ float lds[kThreads];
  float* yr = y + (uint64_t) blockIdx.x * n;
  float* hr = h + (uint64_t) blockIdx.x * n;
  float* tr = tap_dst ? tap_dst + (uint64_t) blockIdx.x * tap_stride : nullptr;
  constexpr bool kCacheHv = !(gl_cuda && REGS > kRmsAddNarrow);
  float hv[kCacheHv ? REGS : 1];
  float ss2 = 0.0f;
  if constexpr (POST) {
    float v[kCacheHv ? REGS : 1];
    float ss = 0.0f;
    if constexpr (kCacheHv) {
#pragma unroll
      for (uint32_t j = 0; j < REGS; j++) {
        const uint32_t i = threadIdx.x + j * kThreads;
        v[j] = i < n ? yr[i] : 0.0f, hv[j] = i < n ? hr[i] : 0.0f;
        if (i < n) ss += v[j] * v[j];
      }
      const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) n + eps);
#pragma unroll
      for (uint32_t j = 0; j < REGS; j++) {
        const uint32_t i = threadIdx.x + j * kThreads;
        if (i >= n) continue;
        const float o = (v[j] * r) * w_post[i];
        hv[j] += o;
        yr[i] = o;
        hr[i] = hv[j];
        if (tr) tr[i] = hv[j];
        ss2 += hv[j] * hv[j];
      }
    } else {
      for (uint32_t i = threadIdx.x; i < n; i += kThreads) {
        const float vi = yr[i];
        ss += vi * vi;
      }
      const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) n + eps);
      for (uint32_t i = threadIdx.x; i < n; i += kThreads) {
        const float o = (yr[i] * r) * w_post[i];
        const float nv = hr[i] + o;
        yr[i] = o;
        hr[i] = nv;
        if (tr) tr[i] = nv;
        ss2 += nv * nv;
      }
    }
  } else {
    if constexpr (REGS <= kRmsAddNarrow) {
      float yv[REGS];
#pragma unroll
      for (uint32_t j = 0; j < REGS; j++) {
        const uint32_t i = threadIdx.x + j * kThreads;
        hv[j] = i < n ? hr[i] : 0.0f;
        yv[j] = i < n ? yr[i] : 0.0f;
      }
#pragma unroll
      for (uint32_t j = 0; j < REGS; j++) {
        const uint32_t i = threadIdx.x + j * kThreads;
        if (i < n) {
          const float nv = hv[j] + yv[j];
          hv[j] = nv;
          hr[i] = nv;
          if (tr) tr[i] = nv;
          ss2 += nv * nv;
        }
      }
    } else if constexpr (kCacheHv) {
#pragma unroll
      for (uint32_t j = 0; j < REGS; j++) {
        const uint32_t i = threadIdx.x + j * kThreads;
        if (i < n) {
          const float nv = hr[i] + yr[i];
          hv[j] = nv;
          hr[i] = nv;
          if (tr) tr[i] = nv;
          ss2 += nv * nv;
        }
      }
    } else {
      for (uint32_t i = threadIdx.x; i < n; i += kThreads) {
        const float nv = hr[i] + yr[i];
        hr[i] = nv;
        if (tr) tr[i] = nv;
        ss2 += nv * nv;
      }
    }
  }
  if (!w_next) return;
  const float r2 = 1.0f / sqrtf(block_sum<kThreads>(ss2, lds) / (float) n + eps);
  float* xr = xn ? xn + (uint64_t) blockIdx.x * n : nullptr;
  if constexpr (REGS <= kRmsAddNarrow) {
    float wv[REGS];
#pragma unroll
    for (uint32_t j = 0; j < REGS; j++) {
      const uint32_t i = threadIdx.x + j * kThreads;
      wv[j] = i < n ? w_next[i] : 0.0f;
    }
#pragma unroll
    for (uint32_t j = 0; j < REGS; j++) {
      const uint32_t i = threadIdx.x + j * kThreads;
      if (i < n) {
        const float nv = (hv[j] * r2) * wv[j];
        if (xr) xr[i] = nv;
        if constexpr (X16) mm::x16_put(x16, blockIdx.x, i, n, nv, overflow);
        if constexpr (Q8)
          q8r::wave_round(nv, (int) (threadIdx.x & 31u), xq + (uint64_t) blockIdx.x * n + (i & ~31u),
                          xqd + (uint64_t) blockIdx.x * (n / LANE_Q8_VALUES) + (i / LANE_Q8_VALUES));
      }
    }
  } else if constexpr (kCacheHv) {
#pragma unroll
    for (uint32_t j = 0; j < REGS; j++) {
      const uint32_t i = threadIdx.x + j * kThreads;
      if (i < n) {
        const float nv = (hv[j] * r2) * w_next[i];
        if (xr) xr[i] = nv;
        if constexpr (X16) mm::x16_put(x16, blockIdx.x, i, n, nv, overflow);
        if constexpr (Q8)
          q8r::wave_round(nv, (int) (threadIdx.x & 31u), xq + (uint64_t) blockIdx.x * n + (i & ~31u),
                          xqd + (uint64_t) blockIdx.x * (n / LANE_Q8_VALUES) + (i / LANE_Q8_VALUES));
      }
    }
  } else {
    for (uint32_t i = threadIdx.x; i < n; i += kThreads) {
      const float nv = (hr[i] * r2) * w_next[i];
      if (xr) xr[i] = nv;
      if constexpr (X16) mm::x16_put(x16, blockIdx.x, i, n, nv, overflow);
      if constexpr (Q8)
        q8r::wave_round(nv, (int) (threadIdx.x & 31u), xq + (uint64_t) blockIdx.x * n + (i & ~31u),
                        xqd + (uint64_t) blockIdx.x * (n / LANE_Q8_VALUES) + (i / LANE_Q8_VALUES));
    }
  }
}

// Vectorized float4 RMS-add-RMS variant (dim <= 2048, 16-byte aligned, both POST == false and POST == true):
// 4x fewer memory instructions (b128 loads/stores, b64 x16 stores, b32 q8 stores) while using 8 KiB sq_lds
// to sum squares in the exact scalar (tid + j * 256) order -> 0-ULP bit-exact with rms_add_rms_kernel.
template <bool POST, bool X16, bool Q8>
__global__ __launch_bounds__(kThreads) void rms_add_rms4_kernel(float4* __restrict__ h, float4* __restrict__ y,
                                                                const float4* __restrict__ w_post,
                                                                const float4* __restrict__ w_next, float eps,
                                                                uint32_t n, uint32_t rows, float4* __restrict__ xn,
                                                                gl_f16* __restrict__ x16, int32_t* __restrict__ overflow,
                                                                uint32_t* __restrict__ xq, float* __restrict__ xqd,
                                                                float4* __restrict__ tap_dst, uint32_t tap_stride4) {
  constexpr uint32_t kV4 = kRmsAddNarrow / 4u;  // 2 float4s/thread = 2048 floats
  const uint32_t dim4 = n >> 2;
  if constexpr (X16) {
    if (blockIdx.x >= rows) {
      const uint2 z = make_uint2(0u, 0u);
#pragma unroll
      for (uint32_t v = 0; v < kV4; v++) {
        const uint32_t i4 = threadIdx.x + v * kThreads;
        if (i4 < dim4) __builtin_memcpy(x16 + mm::x16_at(blockIdx.x, i4 << 2, n), &z, sizeof z);
      }
      return;
    }
  }
  __shared__ float sq_lds[kRmsAddNarrow * kThreads];
  __shared__ float lds[kThreads];
  float4* hr = h + (uint64_t) blockIdx.x * dim4;
  float4* yr = y + (uint64_t) blockIdx.x * dim4;
  float4* tr = tap_dst ? tap_dst + (uint64_t) blockIdx.x * tap_stride4 : nullptr;
  float4 hv[kV4], yv[kV4];
#pragma unroll
  for (uint32_t v = 0; v < kV4; v++) {
    const uint32_t i4 = threadIdx.x + v * kThreads;
    hv[v] = i4 < dim4 ? hr[i4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    yv[v] = i4 < dim4 ? yr[i4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
  if constexpr (POST) {
    float4 wp[kV4];
#pragma unroll
    for (uint32_t v = 0; v < kV4; v++) {
      const uint32_t i4 = threadIdx.x + v * kThreads;
      wp[v] = i4 < dim4 ? w_post[i4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (i4 < dim4) {
        const uint32_t c0 = i4 << 2;
        sq_lds[c0] = yv[v].x * yv[v].x;
        sq_lds[c0 + 1u] = yv[v].y * yv[v].y;
        sq_lds[c0 + 2u] = yv[v].z * yv[v].z;
        sq_lds[c0 + 3u] = yv[v].w * yv[v].w;
      }
    }
    __syncthreads();
    float ss = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kRmsAddNarrow; j++) {
      const uint32_t i = threadIdx.x + j * kThreads;
      if (i < n) ss += sq_lds[i];
    }
    const float r = 1.0f / sqrtf(block_sum<kThreads>(ss, lds) / (float) n + eps);
#pragma unroll
    for (uint32_t v = 0; v < kV4; v++) {
      const uint32_t i4 = threadIdx.x + v * kThreads;
      if (i4 < dim4) {
        const float4 ov = make_float4((yv[v].x * r) * wp[v].x, (yv[v].y * r) * wp[v].y,
                                      (yv[v].z * r) * wp[v].z, (yv[v].w * r) * wp[v].w);
        const float4 nv = make_float4(hv[v].x + ov.x, hv[v].y + ov.y, hv[v].z + ov.z, hv[v].w + ov.w);
        yr[i4] = ov;
        hv[v] = nv;
        hr[i4] = nv;
        if (tr) tr[i4] = nv;
        if (w_next) {
          const uint32_t c0 = i4 << 2;
          sq_lds[c0] = nv.x * nv.x;
          sq_lds[c0 + 1u] = nv.y * nv.y;
          sq_lds[c0 + 2u] = nv.z * nv.z;
          sq_lds[c0 + 3u] = nv.w * nv.w;
        }
      }
    }
  } else {
#pragma unroll
    for (uint32_t v = 0; v < kV4; v++) {
      const uint32_t i4 = threadIdx.x + v * kThreads;
      if (i4 < dim4) {
        const float4 nv = make_float4(hv[v].x + yv[v].x, hv[v].y + yv[v].y, hv[v].z + yv[v].z, hv[v].w + yv[v].w);
        hv[v] = nv;
        hr[i4] = nv;
        if (tr) tr[i4] = nv;
        if (w_next) {
          const uint32_t c0 = i4 << 2;
          sq_lds[c0] = nv.x * nv.x;
          sq_lds[c0 + 1u] = nv.y * nv.y;
          sq_lds[c0 + 2u] = nv.z * nv.z;
          sq_lds[c0 + 3u] = nv.w * nv.w;
        }
      }
    }
  }
  if (!w_next) return;
  __syncthreads();
  float ss2 = 0.0f;
#pragma unroll
  for (uint32_t j = 0; j < kRmsAddNarrow; j++) {
    const uint32_t i = threadIdx.x + j * kThreads;
    if (i < n) ss2 += sq_lds[i];
  }
  const float r2 = 1.0f / sqrtf(block_sum<kThreads>(ss2, lds) / (float) n + eps);
  float4* xr = xn ? xn + (uint64_t) blockIdx.x * dim4 : nullptr;
  float4 wv[kV4];
#pragma unroll
  for (uint32_t v = 0; v < kV4; v++) {
    const uint32_t i4 = threadIdx.x + v * kThreads;
    wv[v] = i4 < dim4 ? w_next[i4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
#pragma unroll
  for (uint32_t v = 0; v < kV4; v++) {
    const uint32_t i4 = threadIdx.x + v * kThreads;
    const bool act = i4 < dim4;
    const float4 ov = act ? make_float4((hv[v].x * r2) * wv[v].x, (hv[v].y * r2) * wv[v].y,
                                        (hv[v].z * r2) * wv[v].z, (hv[v].w * r2) * wv[v].w)
                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (act) {
      if (xr) xr[i4] = ov;
      if constexpr (X16) mm::x16_put4(x16, blockIdx.x, i4 << 2, n, ov, overflow);
    }
    if constexpr (Q8)
      q8r::vec4_round(ov, act, (int) (threadIdx.x & 31u), act ? xq + (uint64_t) blockIdx.x * dim4 + i4 : nullptr,
                      act ? xqd + (uint64_t) blockIdx.x * (n / LANE_Q8_VALUES) + (i4 >> 3) : nullptr);
  }
}

template <bool X16, bool Q8>
static bool launch_rms_add_rms(float* h, float* y, const float* w_post, const float* w_next, float eps, uint32_t dim,
                               uint32_t rows, uint32_t grid_rows, float* xn, gl_f16* x16, int32_t* overflow,
                               int8_t* xq, float* xqd, float* tap_dst, uint32_t tap_stride, cudaStream_t s) {
  const bool vec4 = dim <= kRmsAddNarrow * kThreads && (dim % 4u == 0) && ((uintptr_t) h % 16u == 0) &&
                    ((uintptr_t) y % 16u == 0) && (!w_post || (uintptr_t) w_post % 16u == 0) &&
                    (!w_next || (uintptr_t) w_next % 16u == 0) && (!xn || (uintptr_t) xn % 16u == 0) &&
                    (!Q8 || (uintptr_t) xq % 4u == 0) &&
                    (!tap_dst || (((uintptr_t) tap_dst % 16u == 0) && (tap_stride % 4u == 0)));
  if (w_post) {
    if (vec4)
      rms_add_rms4_kernel<true, X16, Q8><<<grid_rows, kThreads, 0, s>>>(
          (float4*) h, (float4*) y, (const float4*) w_post, (const float4*) w_next, eps, dim, rows, (float4*) xn, x16,
          overflow, (uint32_t*) xq, xqd, (float4*) tap_dst, tap_stride >> 2);
    else if (dim <= kRmsAddNarrow * kThreads)
      rms_add_rms_kernel<true, X16, Q8, kRmsAddNarrow><<<grid_rows, kThreads, 0, s>>>(
          h, y, w_post, w_next, eps, dim, rows, xn, x16, overflow, xq, xqd, tap_dst, tap_stride);
    else
      rms_add_rms_kernel<true, X16, Q8, kRmsAddRegs><<<grid_rows, kThreads, 0, s>>>(
          h, y, w_post, w_next, eps, dim, rows, xn, x16, overflow, xq, xqd, tap_dst, tap_stride);
  } else {
    if (vec4)
      rms_add_rms4_kernel<false, X16, Q8><<<grid_rows, kThreads, 0, s>>>(
          (float4*) h, (float4*) y, nullptr, (const float4*) w_next, eps, dim, rows, (float4*) xn, x16, overflow,
          (uint32_t*) xq, xqd, (float4*) tap_dst, tap_stride >> 2);
    else if (dim <= kRmsAddNarrow * kThreads)
      rms_add_rms_kernel<false, X16, Q8, kRmsAddNarrow><<<grid_rows, kThreads, 0, s>>>(
          h, y, nullptr, w_next, eps, dim, rows, xn, x16, overflow, xq, xqd, tap_dst, tap_stride);
    else
      rms_add_rms_kernel<false, X16, Q8, kRmsAddRegs><<<grid_rows, kThreads, 0, s>>>(
          h, y, nullptr, w_next, eps, dim, rows, xn, x16, overflow, xq, xqd, tap_dst, tap_stride);
  }
  return ok();
}

extern "C" bool ops_rms_add_rms_tap(float* h, float* y, const float* w_post, const float* w_next, float eps,
                                    uint32_t dim, uint32_t rows, float* xn, float* tap_dst, uint32_t tap_stride,
                                    void* stream) {
  if (!h || !y || (w_next && !xn) || !dim || !rows || dim > kRmsAddRegs * kThreads || !std::isfinite(eps) ||
      eps < 0.0f || (tap_dst && rows > 1 && tap_stride < dim))
    return false;
  return launch_rms_add_rms<false, false>(h, y, w_post, w_next, eps, dim, rows, rows, xn, nullptr, nullptr, nullptr,
                                          nullptr, tap_dst, tap_stride, st(stream));
}

extern "C" bool ops_rms_add_rms(float* h, float* y, const float* w_post, const float* w_next, float eps, uint32_t dim,
                                uint32_t rows, float* xn, void* stream) {
  return ops_rms_add_rms_tap(h, y, w_post, w_next, eps, dim, rows, xn, nullptr, 0, stream);
}

extern "C" bool ops_rms_add_rms_x16_tap(float* h, float* y, const float* w_post, const float* w_next, float eps,
                                        uint32_t dim, uint32_t rows, float* xn, void* x16, int32_t* overflow,
                                        float* tap_dst, uint32_t tap_stride, void* stream) {
  if (!h || !y || !dim || !rows || dim > kRmsAddRegs * kThreads || !std::isfinite(eps) || eps < 0.0f ||
      (tap_dst && rows > 1 && tap_stride < dim))
    return false;
  if (!x16) return ops_rms_add_rms_tap(h, y, w_post, w_next, eps, dim, rows, xn, tap_dst, tap_stride, stream);
  if (!w_next || !overflow || dim % mm::kTile || rows > MM_X16_ROWS_MAX) return false;
  const uint32_t trows = (rows + mm::kTile - 1) / mm::kTile * mm::kTile;
  return launch_rms_add_rms<true, false>(h, y, w_post, w_next, eps, dim, rows, trows, xn, (gl_f16*) x16, overflow,
                                         nullptr, nullptr, tap_dst, tap_stride, st(stream));
}

extern "C" bool ops_rms_add_rms_x16(float* h, float* y, const float* w_post, const float* w_next, float eps,
                                    uint32_t dim, uint32_t rows, float* xn, void* x16, int32_t* overflow,
                                    void* stream) {
  return ops_rms_add_rms_x16_tap(h, y, w_post, w_next, eps, dim, rows, xn, x16, overflow, nullptr, 0, stream);
}

extern "C" bool ops_rms_add_rms_q8(float* h, float* y, const float* w_post, const float* w_next, float eps,
                                   uint32_t dim, uint32_t rows, float* xn, int8_t* xq, float* xqd, void* stream) {
  if (!h || !y || !dim || !rows || dim > kRmsAddRegs * kThreads || (!xq) != (!xqd) || !std::isfinite(eps) ||
      eps < 0.0f)
    return false;
  if (!xq) return ops_rms_add_rms(h, y, w_post, w_next, eps, dim, rows, xn, stream);
  if (!w_next || dim % LANE_Q8_VALUES) return false;
  return launch_rms_add_rms<false, true>(h, y, w_post, w_next, eps, dim, rows, rows, xn, nullptr, nullptr, xq, xqd,
                                         nullptr, 0, st(stream));
}

extern "C" bool ops_rms_add_rms_x16_q8(float* h, float* y, const float* w_post, const float* w_next, float eps,
                                       uint32_t dim, uint32_t rows, float* xn, void* x16, int32_t* overflow, int8_t* xq,
                                       float* xqd, void* stream) {
  if (!h || !y || !dim || !rows || dim > kRmsAddRegs * kThreads || (!xq) != (!xqd) || !std::isfinite(eps) ||
      eps < 0.0f)
    return false;
  if (!x16) return ops_rms_add_rms_q8(h, y, w_post, w_next, eps, dim, rows, xn, xq, xqd, stream);
  if (!xq) return ops_rms_add_rms_x16(h, y, w_post, w_next, eps, dim, rows, xn, x16, overflow, stream);
  if (!w_next || !overflow || dim % LANE_Q8_VALUES || rows > MM_X16_ROWS_MAX) return false;
  const uint32_t trows = (rows + mm::kTile - 1) / mm::kTile * mm::kTile;
  return launch_rms_add_rms<true, true>(h, y, w_post, w_next, eps, dim, rows, trows, xn, (gl_f16*) x16, overflow, xq,
                                        xqd, nullptr, 0, st(stream));
}

extern "C" bool ops_rms(const float* x, uint32_t n, uint32_t xs, const float* w, float eps, uint32_t rows, float* y,
                        uint32_t ys, void* stream) {
  if (!x || !y || !n || !rows || (rows > 1 && (xs < n || ys < n)) || !std::isfinite(eps) || eps < 0.0f) return false;
  rms_kernel<<<rows, kThreads, 0, st(stream)>>>(x, n, xs, w, eps, y, ys, rows, nullptr, nullptr, n, 0);
  return ok();
}

extern "C" bool ops_rms_ptrs(const float* const* xs, uint32_t rows, uint32_t n, const float* w, float eps, float* y,
                             uint32_t ys, void* stream) {
  if (!xs || !rows || !n || !y || ys < n || !std::isfinite(eps) || eps < 0.0f) return false;
  for (uint32_t i = 0; i < rows; i++)
    if (!xs[i]) return false;
  if (rows == 1) return ops_rms(xs[0], n, n, w, eps, 1, y, ys, stream);
  const cudaStream_t ss = st(stream);
  for (uint32_t a = 0; a < rows; a += OPS_RUNS_MAX) {
    const uint32_t c = rows - a < OPS_RUNS_MAX ? rows - a : OPS_RUNS_MAX;
    RmsPtrs p{};
    for (uint32_t i = 0; i < c; i++) p.x[i] = xs[a + i];
    rms_ptrs_kernel<<<c, kThreads, 0, ss>>>(p, n, w, eps, y + (uint64_t) a * ys, ys);
    if (!ok()) return false;
  }
  return true;
}

static uint32_t tiles(uint32_t n) { return (n + mm::kTile - 1) / mm::kTile * mm::kTile; }  // n to a whole x16 tile

extern "C" bool ops_rms_x16(const float* x, uint32_t n, uint32_t xs, const float* w, float eps, uint32_t rows,
                            float* y, uint32_t ys, void* x16, int32_t* overflow, void* stream) {
  if (!x || !n || n % mm::kTile || !rows || rows > MM_X16_ROWS_MAX || !x16 || !overflow || !std::isfinite(eps) ||
      eps < 0.0f || (rows > 1 && (xs < n || (y && ys < n))))
    return false;  // (x16: rows' room the caller's)
  rms_kernel<<<tiles(rows), kThreads, 0, st(stream)>>>(x, n, xs, w, eps, y, ys, rows, (gl_f16*) x16, overflow, n, 0);
  return ok();
}

__global__ void rms_ctrl_kernel(OpsCtrl c, uint32_t n, const float* w, float eps, float* y, uint32_t ys, uint32_t rows,
                                gl_f16* x16, int32_t* overflow) {
  __shared__ float lds[kThreads];
  rms_row(c.out, n, n, w, eps, y, ys, rows, x16, overflow, n, 0, blockIdx.x, lds, &c);
}

extern "C" bool ops_rms_x16_ctrl(const OpsCtrl* c, uint32_t n, const float* w, float eps, uint32_t rows, float* y,
                                 uint32_t ys, void* x16, int32_t* overflow, void* stream) {
  if (!c || !c->x || !c->m || !c->gain || !c->forget || !y || !n || n % mm::kTile || !rows ||
      rows > MM_X16_ROWS_MAX || !std::isfinite(eps) || eps < 0.0f || (rows > 1 && ys < n) || !x16 || !overflow)
    return false;
  rms_ctrl_kernel<<<tiles(rows), kThreads, 0, st(stream)>>>(*c, n, w, eps, y, ys, rows, (gl_f16*) x16, overflow);
  return ok();
}

extern "C" bool ops_rms_x16_at(const float* x, uint32_t n, uint32_t xs, const float* w, float eps, uint32_t rows,
                               float* y, uint32_t ys, void* x16, uint32_t xts, uint32_t c0, int32_t* overflow,
                               void* stream) {
  if (!x || !n || n % mm::kTile || c0 % mm::kTile || xts % mm::kTile || (uint64_t) c0 + n > xts || !rows ||
      rows > MM_X16_ROWS_MAX || !std::isfinite(eps) || eps < 0.0f || (rows > 1 && (xs < n || (y && ys < n))) ||
      !x16 || !overflow)
    return false;
  rms_kernel<<<tiles(rows), kThreads, 0, st(stream)>>>(x, n, xs, w, eps, y, ys, rows, (gl_f16*) x16, overflow, xts,
                                                       c0);
  return ok();
}

extern "C" bool ops_rms_x16_many(const OpsRmsPart* parts, uint32_t count, uint32_t n, float eps, uint32_t rows,
                                 int32_t* overflow, void* stream) {
  if (!parts || !count || count > OPS_RMS_MANY || !n || n % mm::kTile || !rows || rows > MM_X16_ROWS_MAX ||
      !std::isfinite(eps) || eps < 0.0f || !overflow)
    return false;
  RmsParts p = {};
  for (uint32_t i = 0; i < count; i++) {  // (ops_rms_x16_at's refusals, each part)
    const OpsRmsPart& q = parts[i];
    if (!q.x || !q.x16 || q.c0 % mm::kTile || q.xts % mm::kTile || (uint64_t) q.c0 + n > q.xts ||
        (rows > 1 && (q.x_stride < n || (q.y && q.y_stride < n))))
      return false;  // (y NULL: the f16 alone)
    p.x[i] = q.x, p.w[i] = q.w, p.y[i] = q.y, p.x16[i] = (gl_f16*) q.x16;
    p.xs[i] = q.x_stride, p.ys[i] = q.y_stride, p.xts[i] = q.xts, p.c0[i] = q.c0;
  }
  rms_many_kernel<<<dim3(tiles(rows), count), kThreads, 0, st(stream)>>>(p, n, eps, rows, overflow);
  return ok();
}

extern "C" bool ops_rms_x16_ctrl_many(const OpsCtrl* ctrls, const OpsRmsPart* parts, uint32_t count, uint32_t n,
                                      float eps, uint32_t rows, int32_t* overflow, void* stream) {
  if (!ctrls || !parts || !count || count > OPS_RMS_MANY || !n || n % mm::kTile || !rows ||
      rows > MM_X16_ROWS_MAX || !std::isfinite(eps) || eps < 0.0f || !overflow)
    return false;
  RmsCtrlParts p = {};
  for (uint32_t i = 0; i < count; i++) {
    const OpsCtrl& c = ctrls[i];
    const OpsRmsPart& q = parts[i];
    if (!c.x || !c.m || !c.gain || !c.forget || !q.x16 || q.c0 % mm::kTile || q.xts % mm::kTile ||
        (uint64_t) q.c0 + n > q.xts || (rows > 1 && q.y && q.y_stride < n))
      return false;
    p.c[i] = c, p.w[i] = q.w, p.y[i] = q.y, p.x16[i] = (gl_f16*) q.x16;
    p.ys[i] = q.y_stride, p.xts[i] = q.xts, p.c0[i] = q.c0;
  }
  rms_ctrl_many_kernel<<<dim3(tiles(rows), count), kThreads, 0, st(stream)>>>(p, n, eps, rows, overflow);
  return ok();
}

struct DraftCatPrev {
  int32_t id[OPS_DRAFT_CAT_MAX];
};

__global__ __launch_bounds__(kThreads) void draft_cat_kernel(float* __restrict__ cat, const float* __restrict__ xc,
                                                             uint32_t xc_stride, uint32_t d,
                                                             const uint16_t* __restrict__ mk_embed, uint32_t rank,
                                                             DraftCatPrev prev) {
  const uint32_t lane = blockIdx.y;
  const uint32_t col = blockIdx.x * kThreads + threadIdx.x;
  const uint32_t c = d + rank;
  if (col >= c) return;
  float* dst = cat + (uint64_t) lane * c;
  if (col < d) {
    dst[col] = xc[(uint64_t) lane * xc_stride + col];
  } else {
    const uint16_t bf = mk_embed[(uint64_t) (uint32_t) prev.id[lane] * rank + (col - d)];
    dst[col] = __uint_as_float((uint32_t) bf << 16);
  }
}

extern "C" bool ops_kv_finish(float* kv, uint32_t head_dim, const float* w, float eps, uint32_t rope_dim,
                              const float* freqs, const int32_t* pos, void* ring, uint32_t slots, float* q,
                              uint32_t q_heads, uint32_t n_tok, void* stream) {
  if (!kv || !w || !pos || (rope_dim && !freqs) || (ring && !slots) || !n_tok || !head_dim ||
      head_dim > OPS_MAX_KV_DIM || head_dim % rnd::kFp8Block || rope_dim > head_dim || rope_dim % 2 || (q && !q_heads) ||
      !launches::eps_ok(eps))
    return false;
  kv_finish_kernel<<<n_tok, kThreads, 0, st(stream)>>>(kv, head_dim, w, eps, rope_dim, freqs, pos, (uint8_t*) ring,
                                                       slots, q, q_heads);
  return ok();
}

extern "C" bool ops_draft_cat(float* cat, const float* xc, uint32_t xc_stride, uint32_t d, const uint16_t* mk_embed,
                              uint32_t rank, const int32_t* prev, uint32_t lanes, void* stream) {
  if (!cat || !xc || !mk_embed || !prev || !d || !rank || !lanes || lanes > OPS_DRAFT_CAT_MAX || xc_stride < d)
    return false;
  DraftCatPrev p{};
  for (uint32_t i = 0; i < lanes; i++) {
    if (prev[i] < 0) return false;
    p.id[i] = prev[i];
  }
  const uint32_t gx = (d + rank + kThreads - 1) / kThreads;
  draft_cat_kernel<<<dim3(gx, lanes), kThreads, 0, st(stream)>>>(cat, xc, xc_stride, d, mk_embed, rank, p);
  return ok();
}

extern "C" bool ops_kv_finish_runs(const OpsKvFinishRun* runs, uint32_t n_runs, uint32_t head_dim, const float* w,
                                   float eps, uint32_t rope_dim, const float* freqs, uint32_t slots, uint32_t q_heads,
                                   void* stream) {
  if (!runs || !n_runs || !w || (rope_dim && !freqs) || !slots || !head_dim || head_dim > OPS_MAX_KV_DIM ||
      head_dim % rnd::kFp8Block || rope_dim > head_dim || rope_dim % 2 || !launches::eps_ok(eps))
    return false;
  for (uint32_t i = 0; i < n_runs; i++)
    if (!runs[i].kv || !runs[i].pos || !runs[i].ring || !runs[i].n_tok || (runs[i].q && !q_heads)) return false;
  if (n_runs == 1)
    return ops_kv_finish(runs[0].kv, head_dim, w, eps, rope_dim, freqs, runs[0].pos, runs[0].ring, slots, runs[0].q,
                         q_heads, runs[0].n_tok, stream);
  const cudaStream_t ss = st(stream);
  for (uint32_t a = 0; a < n_runs; a += OPS_RUNS_MAX) {
    const uint32_t c = n_runs - a < OPS_RUNS_MAX ? n_runs - a : OPS_RUNS_MAX;
    uint32_t max_tok = 0;
    for (uint32_t i = 0; i < c; i++)
      if (runs[a + i].n_tok > max_tok) max_tok = runs[a + i].n_tok;
    if (c <= 8) {
      KvFinishBatch<8> b{};
      for (uint32_t i = 0; i < c; i++) b.r[i] = runs[a + i];
      kv_finish_runs_kernel<8><<<dim3(max_tok, c), kThreads, 0, ss>>>(b, head_dim, w, eps, rope_dim, freqs, slots,
                                                                      q_heads);
    } else {
      KvFinishBatch<OPS_RUNS_MAX> b{};
      for (uint32_t i = 0; i < c; i++) b.r[i] = runs[a + i];
      kv_finish_runs_kernel<OPS_RUNS_MAX><<<dim3(max_tok, c), kThreads, 0, ss>>>(b, head_dim, w, eps, rope_dim, freqs,
                                                                                 slots, q_heads);
    }
    if (!ok()) return false;
  }
  return true;
}

extern "C" bool ops_rope(float* x, uint32_t heads, uint32_t head_dim, uint32_t rope_dim, uint32_t stride,
                         const float* freqs, const int32_t* pos, bool inverse, uint32_t n_tok, void* stream) {
  if (!x || !freqs || !pos || !heads || !rope_dim || rope_dim % 2 || rope_dim > head_dim || !n_tok ||
      (n_tok > 1 && (uint64_t) stride < (uint64_t) heads * head_dim))
    return false;
  const uint32_t half = rope_dim / 2;
  if (heads > 1 && half <= kThreads) {
    // prefill saturates CUs across tokens (1 block/token = 1x trig); small decode splits heads across blocks for CU fill
    const uint32_t hpb = n_tok >= 32u ? heads : ((kThreads * 2u + half - 1u) / half);
    const uint32_t bpt = (heads + hpb - 1u) / hpb;
    if (bpt <= launches::kMaxGridY) {
      rope_cached_kernel<<<dim3(n_tok, bpt), kThreads, 0, st(stream)>>>(x, heads, head_dim, rope_dim, stride, freqs,
                                                                        pos, inverse, hpb);
      return ok();
    }
  }
  rope_kernel<<<grid((uint64_t) n_tok * heads * half), kThreads, 0, st(stream)>>>(
      x, heads, head_dim, rope_dim, stride, freqs, pos, inverse, n_tok);
  return ok();
}

extern "C" bool ops_engram_gate(float* h, const float* kv, const float* gate, uint32_t hc, uint32_t dim, float eps,
                                uint32_t n_tok, void* stream) {
  if (!h || !kv || !gate || !hc || hc > OPS_MAX_HC || !dim || !n_tok || !launches::eps_ok(eps)) return false;
  engram_gate_kernel<<<dim3(hc, launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(
      h, kv, gate, n_tok, hc, dim, eps, (float) std::pow((double) dim, -0.5));
  return ok();
}

extern "C" bool ops_router_scored(const float* logits, const float* bias, uint32_t n_exp, uint32_t k, float scale,
                                  OpsScore score, uint32_t n_tok, int32_t* idx, float* w, void* stream) {
  if (!logits || !bias || !idx || !w || !n_exp || n_exp > OPS_MAX_EXPERTS || !k || k > OPS_MAX_TOPK || k > n_exp ||
      !std::isfinite(scale) || !n_tok)
    return false;
  constexpr uint32_t kWaves = kThreads / 32u;
  const uint64_t wblocks = ((uint64_t) n_tok + kWaves - 1u) / kWaves;
  if (wblocks > 0xffffffffull) return false;
  if (score == OPS_SCORE_SIGMOID) {
    if (n_exp <= 128u)
      router_wave_kernel<OPS_SCORE_SIGMOID, 4><<<(uint32_t) wblocks, kThreads, 0, st(stream)>>>(
          logits, bias, n_exp, k, scale, n_tok, idx, w);
    else if (n_exp <= 256u)
      router_wave_kernel<OPS_SCORE_SIGMOID, 8><<<(uint32_t) wblocks, kThreads, 0, st(stream)>>>(
          logits, bias, n_exp, k, scale, n_tok, idx, w);
    else if (n_exp <= 512u)
      router_wave_kernel<OPS_SCORE_SIGMOID, 16><<<(uint32_t) wblocks, kThreads, 0, st(stream)>>>(
          logits, bias, n_exp, k, scale, n_tok, idx, w);
    else
      router_kernel<OPS_SCORE_SIGMOID><<<n_tok, kThreads, 0, st(stream)>>>(logits, bias, n_exp, k, scale, idx, w);
  } else if (score == OPS_SCORE_SIGMOID_LOGIT_BIAS) {
    if (n_exp <= 128u)
      router_wave_kernel<OPS_SCORE_SIGMOID_LOGIT_BIAS, 4><<<(uint32_t) wblocks, kThreads, 0, st(stream)>>>(
          logits, bias, n_exp, k, scale, n_tok, idx, w);
    else if (n_exp <= 256u)
      router_wave_kernel<OPS_SCORE_SIGMOID_LOGIT_BIAS, 8><<<(uint32_t) wblocks, kThreads, 0, st(stream)>>>(
          logits, bias, n_exp, k, scale, n_tok, idx, w);
    else if (n_exp <= 512u)
      router_wave_kernel<OPS_SCORE_SIGMOID_LOGIT_BIAS, 16><<<(uint32_t) wblocks, kThreads, 0, st(stream)>>>(
          logits, bias, n_exp, k, scale, n_tok, idx, w);
    else
      router_kernel<OPS_SCORE_SIGMOID_LOGIT_BIAS><<<n_tok, kThreads, 0, st(stream)>>>(logits, bias, n_exp, k, scale,
                                                                                     idx, w);
  } else if (score == OPS_SCORE_SQRT_SOFTPLUS) {
    if (n_exp <= 128u)
      router_wave_kernel<OPS_SCORE_SQRT_SOFTPLUS, 4><<<(uint32_t) wblocks, kThreads, 0, st(stream)>>>(
          logits, bias, n_exp, k, scale, n_tok, idx, w);
    else if (n_exp <= 256u)
      router_wave_kernel<OPS_SCORE_SQRT_SOFTPLUS, 8><<<(uint32_t) wblocks, kThreads, 0, st(stream)>>>(
          logits, bias, n_exp, k, scale, n_tok, idx, w);
    else if (n_exp <= 512u)
      router_wave_kernel<OPS_SCORE_SQRT_SOFTPLUS, 16><<<(uint32_t) wblocks, kThreads, 0, st(stream)>>>(
          logits, bias, n_exp, k, scale, n_tok, idx, w);
    else
      router_kernel<OPS_SCORE_SQRT_SOFTPLUS><<<n_tok, kThreads, 0, st(stream)>>>(logits, bias, n_exp, k, scale, idx, w);
  } else {
    return false;
  }
  return ok();
}

extern "C" bool ops_router(const float* logits, const float* bias, uint32_t n_exp, uint32_t k, float scale,
                           uint32_t n_tok, int32_t* idx, float* w, void* stream) {
  return ops_router_scored(logits, bias, n_exp, k, scale, OPS_SCORE_SQRT_SOFTPLUS, n_tok, idx, w, stream);
}

extern "C" bool ops_swiglu_lane(const float* g, const float* u, uint32_t n, float lim, const float* scale,
                                uint32_t n_tok, float* h, void* stream) {
  if (!g || !u || !h || !n || !n_tok || !scale) return false;
  swiglu_lane_kernel<<<grid((uint64_t) n * n_tok), kThreads, 0, st(stream)>>>(g, u, n, lim, scale, n_tok, h);
  return ok();
}

extern "C" bool ops_swiglu(const float* g, const float* u, uint32_t n, float lim, const float* scale, uint32_t n_tok,
                           float* h, void* stream) {
  if (!g || !u || !h || !n || !n_tok) return false;
  if ((n % 4u == 0) && ((uintptr_t) g % 16u == 0) && ((uintptr_t) u % 16u == 0) && ((uintptr_t) h % 16u == 0)) {
    const uint32_t n4 = n >> 2;
    const uint64_t gx = ((uint64_t) n4 + kSwi4Threads - 1u) / kSwi4Threads;
    if (gx > 0xffffffffull) return false;
    swiglu4_kernel<<<dim3((uint32_t) gx, launches::grid_y(n_tok)), kSwi4Threads, 0, st(stream)>>>(
        (const float4*) g, (const float4*) u, n4, lim, scale, n_tok, (float4*) h);
    return ok();
  }
  const uint64_t gx = ((uint64_t) n + kThreads - 1u) / kThreads;
  if (gx > 0xffffffffull) return false;
  swiglu_kernel<<<dim3((uint32_t) gx, launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(
      g, u, n, lim, scale, n_tok, n_tok, h, nullptr, nullptr);
  return ok();
}

extern "C" bool ops_swiglu_x16(const float* g, const float* u, uint32_t n, float lim, const float* scale,
                               uint32_t n_tok, float* h, void* x16, int32_t* overflow, void* stream) {
  if (!g || !u || !n || n % mm::kTile || !n_tok || n_tok > MM_X16_ROWS_MAX || !x16 || !overflow) return false;
  if (!h && (uintptr_t) g % 16 == 0 && (uintptr_t) u % 16 == 0) {
    const uint64_t runs = (uint64_t) tiles(n_tok) * n / kSwiRun;
    const uint64_t gx = (runs + kThreads - 1u) / kThreads;
    if (gx > 0xffffffffull) return false;
    swiglu_x16_rows_kernel<<<(uint32_t) gx, kThreads, 0, st(stream)>>>(
        g, u, n, lim, scale, nullptr, n_tok, (gl_f16*) x16, overflow);
    return ok();
  }
  const uint32_t rows = tiles(n_tok);
  const uint64_t gx = ((uint64_t) n + kThreads - 1u) / kThreads;
  if (gx > 0xffffffffull) return false;
  swiglu_kernel<<<dim3((uint32_t) gx, launches::grid_y(rows)), kThreads, 0, st(stream)>>>(
      g, u, n, lim, scale, n_tok, rows, h, (gl_f16*) x16, overflow);
  return ok();
}

extern "C" bool ops_swiglu_x16_rows(const float* g, const float* u, uint32_t n, float lim, const float* scale,
                                    const int32_t* idx, uint32_t slots, void* x16, int32_t* overflow, void* stream) {
  if (!g || !u || !idx || !x16 || !overflow || !slots || !n || n % mm::kTile || (uintptr_t) g % 16 ||
      (uintptr_t) u % 16)
    return false;
  const uint64_t pad = ((uint64_t) slots + mm::kTile - 1u) / mm::kTile * mm::kTile;
  if (pad > 0xffffffffull) return false;
  const uint64_t runs = pad * n / kSwiRun;
  if (!launches::grid_ok(runs)) return false;
  swiglu_x16_rows_kernel<<<grid(runs), kThreads, 0, st(stream)>>>(g, u, n, lim, scale, idx, slots, (gl_f16*) x16,
                                                                  overflow);
  return ok();
}

extern "C" bool ops_gather_rows(float* dst, const float* src, const int32_t* idx, uint32_t n, uint32_t len,
                                void* stream) {
  if (!dst || !src || !idx || !n || !len) return false;
  gather_rows_kernel<<<grid((uint64_t) n * len), kThreads, 0, st(stream)>>>(dst, src, idx, n, len);
  return ok();
}

static uint32_t gather_block(uint32_t w) {
  if (w >= kThreads) return kThreads;
  return (w + (uint32_t) kWave - 1u) & ~((uint32_t) kWave - 1u);
}

// Fused ops_gather_sum + mm_x16 (y may be NULL to skip F32 DRAM write): exact float4 summation order -> tiled f16.
// Specialized M == 8 (Hy4.1-flash K = 8 MoE): caches 8 indices in LDS and issues all 8 scattered float4 loads in
// flight simultaneously before summing in exact ascending j = 0..7 order (8x MLP, 0-ULP bit-exact).
template <uint32_t FixedM = 0>
__global__ void gather_sum4_x16_kernel(float4* __restrict__ y, const float4* __restrict__ src,
                                       const int32_t* __restrict__ idx, uint32_t m, uint32_t n, uint32_t rows,
                                       uint32_t dim, gl_f16* __restrict__ x16, int32_t* overflow) {
  __shared__ int32_t s_idx[FixedM ? FixedM : 1];
  const uint32_t dim4 = dim >> 2;
  const uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t c0 = d4 << 2;
  for (uint32_t t = blockIdx.y; t < rows; t += gridDim.y) {
    if constexpr (FixedM > 0) {
      if (t < n && threadIdx.x < FixedM) s_idx[threadIdx.x] = idx[(uint64_t) t * FixedM + threadIdx.x];
      __syncthreads();
    }
    if (d4 < dim4) {
      if (t >= n) {
        *(uint2*) (x16 + mm::x16_at(t, c0, dim)) = make_uint2(0u, 0u);
      } else {
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if constexpr (FixedM > 0) {
          float4 v[FixedM];
#pragma unroll
          for (uint32_t j = 0; j < FixedM; j++) v[j] = src[(uint64_t) s_idx[j] * dim4 + d4];
#pragma unroll
          for (uint32_t j = 0; j < FixedM; j++) s.x += v[j].x, s.y += v[j].y, s.z += v[j].z, s.w += v[j].w;
        } else {
          for (uint32_t j = 0; j < m; j++) {
            const float4 v = src[(uint64_t) idx[(uint64_t) t * m + j] * dim4 + d4];
            s.x += v.x, s.y += v.y, s.z += v.z, s.w += v.w;
          }
        }
        if (y) y[(uint64_t) t * dim4 + d4] = s;
        const float vals[4] = {s.x, s.y, s.z, s.w};
        bool over = false;
        __attribute__((aligned(8))) gl_f16 h[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
          float val = vals[j];
          over |= !(fabsf(val) <= mm::kF16Max);
          gl_keep(val);
          h[j] = (gl_f16) val;
        }
        if (over) atomicOr(overflow, 1);
        *(uint2*) (x16 + mm::x16_at(t, c0, dim)) = *(const uint2*) h;
      }
    }
    if constexpr (FixedM > 0)
      if (t + gridDim.y < rows) __syncthreads();
  }
}

extern "C" bool ops_gather_sum(float* y, const float* src, const int32_t* idx, uint32_t m, uint32_t n, uint32_t dim,
                               void* stream) {
  if (!y || !src || !idx || !m || !n || !dim) return false;
  if (dim % 4 == 0 && (uintptr_t) y % 16 == 0 && (uintptr_t) src % 16 == 0) {
    const uint32_t d4 = dim / 4;
    const uint32_t bs = (!gl_cuda && n <= 16u && d4 >= 64u)
                            ? 64u
                            : ((d4 >= 128u && (d4 % 128u == 0u) && (d4 % 256u != 0u)) ? 128u : gather_block(d4));
    if (m == 16u)
      gather_sum4_kernel<false, 16u><<<dim3((d4 + bs - 1u) / bs, launches::grid_y(n)), bs, 0, st(stream)>>>(
          (float4*) y, (const float4*) src, idx, m, n, d4, nullptr);
    else
      gather_sum4_kernel<false><<<dim3((d4 + bs - 1u) / bs, launches::grid_y(n)), bs, 0, st(stream)>>>(
          (float4*) y, (const float4*) src, idx, m, n, d4, nullptr);
  } else {
    const uint32_t bs = gather_block(dim);
    gather_sum_kernel<false><<<dim3((dim + bs - 1u) / bs, launches::grid_y(n)), bs, 0, st(stream)>>>(
        y, src, idx, m, n, dim, nullptr);
  }
  return ok();
}

extern "C" bool ops_gather_sum_x16(float* y, const float* src, const int32_t* idx, uint32_t m, uint32_t n, uint32_t dim,
                                   void* x16, int32_t* overflow, void* stream) {
  if (!src || !idx || !m || !n || n > MM_X16_ROWS_MAX || !dim || dim % mm::kTile || !x16 || !overflow ||
      (uintptr_t) src % 16 || (uintptr_t) x16 % 8 || (y && (uintptr_t) y % 16))
    return false;
  const uint32_t d4 = dim >> 2, rows = tiles(n);
  const uint32_t bs = (d4 >= 128u && (d4 % 128u == 0u) && (d4 % 256u != 0u)) ? 128u : gather_block(d4);
  if (m == 8u)
    gather_sum4_x16_kernel<8u><<<dim3((d4 + bs - 1u) / bs, launches::grid_y(rows)), bs, 0, st(stream)>>>(
        (float4*) y, (const float4*) src, idx, m, n, rows, dim, (gl_f16*) x16, overflow);
  else
    gather_sum4_x16_kernel<0u><<<dim3((d4 + bs - 1u) / bs, launches::grid_y(rows)), bs, 0, st(stream)>>>(
        (float4*) y, (const float4*) src, idx, m, n, rows, dim, (gl_f16*) x16, overflow);
  return ok();
}

extern "C" bool ops_gather_sum_add(float* y, const float* src, const int32_t* idx, uint32_t m, uint32_t n,
                                   uint32_t dim, const float* add, void* stream) {
  if (!y || !src || !idx || !m || !n || !dim || !add) return false;
  if (dim % 4 == 0 && (uintptr_t) y % 16 == 0 && (uintptr_t) src % 16 == 0 && (uintptr_t) add % 16 == 0) {
    const uint32_t d4 = dim / 4, bs = gather_block(d4);
    gather_sum4_kernel<false><<<dim3((d4 + bs - 1u) / bs, launches::grid_y(n)), bs, 0, st(stream)>>>(
        (float4*) y, (const float4*) src, idx, m, n, d4, (const float4*) add);
  } else {
    const uint32_t bs = gather_block(dim);
    gather_sum_kernel<false><<<dim3((dim + bs - 1u) / bs, launches::grid_y(n)), bs, 0, st(stream)>>>(
        y, src, idx, m, n, dim, add);
  }
  return ok();
}

extern "C" bool ops_gather_sum_add_asc(float* y, const float* src, const int32_t* idx, uint32_t m, uint32_t n,
                                       uint32_t dim, const float* add, void* stream) {
  if (!y || !src || !idx || !m || m > OPS_MAX_TOPK || !n || !dim || !add) return false;
  if (dim % 4 == 0 && (uintptr_t) y % 16 == 0 && (uintptr_t) src % 16 == 0 && (uintptr_t) add % 16 == 0) {
    const uint32_t d4 = dim / 4, bs = gather_block(d4);
    gather_sum4_kernel<true><<<dim3((d4 + bs - 1u) / bs, launches::grid_y(n)), bs, 0, st(stream)>>>(
        (float4*) y, (const float4*) src, idx, m, n, d4, (const float4*) add);
  } else {
    const uint32_t bs = gather_block(dim);
    gather_sum_kernel<true><<<dim3((dim + bs - 1u) / bs, launches::grid_y(n)), bs, 0, st(stream)>>>(
        y, src, idx, m, n, dim, add);
  }
  return ok();
}

// Fused ops_gather_sum_add + residual add into h + optional strided tap copy + optional next RMSNorm (+ x16):
// 1 block (256 threads) per token; idx[t*m + 0..m-1] cached once in LDS; exact element summation and RMS reduction
// order as ops_gather_sum_add + ops_rms_add_rms[_x16] + cudaMemcpy2DAsync (0-ULP bit-exact).
template <bool X16, bool HAS_NEXT, bool HAS_TAP, uint32_t REGS>
__global__ __launch_bounds__(kThreads) void gather_sum_add_rms_kernel(
    float* __restrict__ h, const float* __restrict__ src, const int32_t* __restrict__ idx, uint32_t m, uint32_t n,
    uint32_t dim, const float* __restrict__ add, const float* __restrict__ w_next, float eps, float* __restrict__ xn,
    gl_f16* __restrict__ x16, int32_t* __restrict__ overflow, float* __restrict__ tap_dst, uint32_t tap_stride) {
  const uint32_t t = blockIdx.x;
  if constexpr (X16) {
    if (t >= n) {
      for (uint32_t i = threadIdx.x; i < dim; i += kThreads) mm::x16_put(x16, t, i, dim, 0.0f, overflow);
      return;
    }
  }
  __shared__ int32_t sidx[OPS_MAX_TOPK];
  __shared__ float lds[kThreads];
  if (threadIdx.x < m) sidx[threadIdx.x] = idx[(uint64_t) t * m + threadIdx.x];
  __syncthreads();
  float* hr = h + (uint64_t) t * dim;
  const float* ar = add + (uint64_t) t * dim;
  float* tr = HAS_TAP ? tap_dst + (uint64_t) t * tap_stride : nullptr;
  float sum[REGS];
#pragma unroll
  for (uint32_t j = 0; j < REGS; j++) sum[j] = 0.0f;
  // Invert e-outer / j-inner so every expert row is streamed contiguously with high MLP and zero L1 thrash,
  // while preserving exact 0-ULP per-element summation order across e = 0 .. m - 1.
  if constexpr (REGS <= kRmsAddNarrow) {
    uint32_t e = 0;
    for (; e + 1u < m; e += 2u) {
      const float* sr0 = src + (uint64_t) sidx[e] * dim;
      const float* sr1 = src + (uint64_t) sidx[e + 1u] * dim;
      float v0[REGS], v1[REGS];
#pragma unroll
      for (uint32_t j = 0; j < REGS; j++) {
        const uint32_t i = threadIdx.x + j * kThreads;
        v0[j] = i < dim ? sr0[i] : 0.0f;
        v1[j] = i < dim ? sr1[i] : 0.0f;
      }
#pragma unroll
      for (uint32_t j = 0; j < REGS; j++) sum[j] = (sum[j] + v0[j]) + v1[j];
    }
    if (e < m) {
      const float* sr0 = src + (uint64_t) sidx[e] * dim;
      float v0[REGS];
#pragma unroll
      for (uint32_t j = 0; j < REGS; j++) {
        const uint32_t i = threadIdx.x + j * kThreads;
        v0[j] = i < dim ? sr0[i] : 0.0f;
      }
#pragma unroll
      for (uint32_t j = 0; j < REGS; j++) sum[j] += v0[j];
    }
  } else {
    constexpr uint32_t kFull = (REGS / kRmsRun) * kRmsRun;
    constexpr uint32_t kTail = REGS - kFull;
    for (uint32_t e = 0; e < m; e++) {
      const float* sr = src + (uint64_t) sidx[e] * dim;
#pragma unroll
      for (uint32_t j0 = 0; j0 < kFull; j0 += kRmsRun) {
        float v[kRmsRun];
#pragma unroll
        for (uint32_t u = 0; u < kRmsRun; u++) {
          const uint32_t i = threadIdx.x + (j0 + u) * kThreads;
          v[u] = i < dim ? sr[i] : 0.0f;
        }
#pragma unroll
        for (uint32_t u = 0; u < kRmsRun; u++) sum[j0 + u] += v[u];
      }
      if constexpr (kTail > 0) {
        float v[kTail];
#pragma unroll
        for (uint32_t u = 0; u < kTail; u++) {
          const uint32_t i = threadIdx.x + (kFull + u) * kThreads;
          v[u] = i < dim ? sr[i] : 0.0f;
        }
#pragma unroll
        for (uint32_t u = 0; u < kTail; u++) sum[kFull + u] += v[u];
      }
    }
  }
  float ss2 = 0.0f;
  if constexpr (REGS <= kRmsAddNarrow) {
    float av[REGS], hv[REGS];
#pragma unroll
    for (uint32_t j = 0; j < REGS; j++) {
      const uint32_t i = threadIdx.x + j * kThreads;
      av[j] = i < dim ? ar[i] : 0.0f;
      hv[j] = i < dim ? hr[i] : 0.0f;
    }
#pragma unroll
    for (uint32_t j = 0; j < REGS; j++) {
      const uint32_t i = threadIdx.x + j * kThreads;
      if (i < dim) {
        const float nv = hv[j] + (sum[j] + av[j]);
        sum[j] = nv;
        hr[i] = nv;
        if constexpr (HAS_TAP) tr[i] = nv;
        if constexpr (HAS_NEXT) ss2 += nv * nv;
      }
    }
  } else {
#pragma unroll
    for (uint32_t j = 0; j < REGS; j++) {
      const uint32_t i = threadIdx.x + j * kThreads;
      if (i < dim) {
        const float nv = hr[i] + (sum[j] + ar[i]);
        sum[j] = nv;
        hr[i] = nv;
        if constexpr (HAS_TAP) tr[i] = nv;
        if constexpr (HAS_NEXT) ss2 += nv * nv;
      }
    }
  }
  if constexpr (HAS_NEXT) {
    const float r2 = 1.0f / sqrtf(block_sum<kThreads>(ss2, lds) / (float) dim + eps);
    float* xr = xn ? xn + (uint64_t) t * dim : nullptr;
    if constexpr (REGS <= kRmsAddNarrow) {
      float wv[REGS];
#pragma unroll
      for (uint32_t j = 0; j < REGS; j++) {
        const uint32_t i = threadIdx.x + j * kThreads;
        wv[j] = i < dim ? w_next[i] : 0.0f;
      }
#pragma unroll
      for (uint32_t j = 0; j < REGS; j++) {
        const uint32_t i = threadIdx.x + j * kThreads;
        if (i < dim) {
          const float nv = (sum[j] * r2) * wv[j];
          if (xr) xr[i] = nv;
          if constexpr (X16) mm::x16_put(x16, t, i, dim, nv, overflow);
        }
      }
    } else {
#pragma unroll
      for (uint32_t j = 0; j < REGS; j++) {
        const uint32_t i = threadIdx.x + j * kThreads;
        if (i < dim) {
          const float nv = (sum[j] * r2) * w_next[i];
          if (xr) xr[i] = nv;
          if constexpr (X16) mm::x16_put(x16, t, i, dim, nv, overflow);
        }
      }
    }
  }
}

// Vectorized float4 gather_sum_add_rms_kernel for dim <= 2048 & 16-byte aligned rows:
// 4x fewer global loads/stores (b128 for src/add/h/tap/w_next/xn, b64 for x16) + 2-row expert prefetch,
// using 8 KiB sq_lds to reproduce exact scalar (tid + j * 256) RMS reduction order (0-ULP bit-exact).
template <bool X16, bool HAS_NEXT, bool HAS_TAP>
__global__ __launch_bounds__(kThreads) void gather_sum_add_rms4_kernel(
    float4* __restrict__ h, const float4* __restrict__ src, const int32_t* __restrict__ idx, uint32_t m, uint32_t n,
    uint32_t dim, const float4* __restrict__ add, const float4* __restrict__ w_next, float eps, float4* __restrict__ xn,
    gl_f16* __restrict__ x16, int32_t* __restrict__ overflow, float4* __restrict__ tap_dst, uint32_t tap_stride4) {
  constexpr uint32_t kV4 = kRmsAddNarrow / 4u;  // 2 float4s/thread = 2048 floats
  const uint32_t t = blockIdx.x, dim4 = dim >> 2;
  if constexpr (X16) {
    if (t >= n) {
      const uint2 z = make_uint2(0u, 0u);
#pragma unroll
      for (uint32_t v = 0; v < kV4; v++) {
        const uint32_t i4 = threadIdx.x + v * kThreads;
        if (i4 < dim4) __builtin_memcpy(x16 + mm::x16_at(t, i4 << 2, dim), &z, sizeof z);
      }
      return;
    }
  }
  __shared__ int32_t sidx[OPS_MAX_TOPK];
  __shared__ float sq_lds[HAS_NEXT ? (kRmsAddNarrow * kThreads) : 1];
  __shared__ float lds[HAS_NEXT ? kThreads : 1];
  if (threadIdx.x < m) sidx[threadIdx.x] = idx[(uint64_t) t * m + threadIdx.x];
  __syncthreads();
  float4 sum[kV4];
#pragma unroll
  for (uint32_t v = 0; v < kV4; v++) sum[v] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  uint32_t e = 0;
  for (; e + 1u < m; e += 2u) {
    const float4* sr0 = src + (uint64_t) sidx[e] * dim4;
    const float4* sr1 = src + (uint64_t) sidx[e + 1u] * dim4;
    float4 a0[kV4], a1[kV4];
#pragma unroll
    for (uint32_t v = 0; v < kV4; v++) {
      const uint32_t i4 = threadIdx.x + v * kThreads;
      a0[v] = i4 < dim4 ? sr0[i4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      a1[v] = i4 < dim4 ? sr1[i4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
#pragma unroll
    for (uint32_t v = 0; v < kV4; v++) {
      sum[v].x = (sum[v].x + a0[v].x) + a1[v].x;
      sum[v].y = (sum[v].y + a0[v].y) + a1[v].y;
      sum[v].z = (sum[v].z + a0[v].z) + a1[v].z;
      sum[v].w = (sum[v].w + a0[v].w) + a1[v].w;
    }
  }
  if (e < m) {
    const float4* sr0 = src + (uint64_t) sidx[e] * dim4;
    float4 a0[kV4];
#pragma unroll
    for (uint32_t v = 0; v < kV4; v++) {
      const uint32_t i4 = threadIdx.x + v * kThreads;
      a0[v] = i4 < dim4 ? sr0[i4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
#pragma unroll
    for (uint32_t v = 0; v < kV4; v++) {
      sum[v].x += a0[v].x;
      sum[v].y += a0[v].y;
      sum[v].z += a0[v].z;
      sum[v].w += a0[v].w;
    }
  }
  float4* hr = h + (uint64_t) t * dim4;
  const float4* ar = add + (uint64_t) t * dim4;
  float4* tr = HAS_TAP ? tap_dst + (uint64_t) t * tap_stride4 : nullptr;
  float4 av[kV4], hv[kV4];
#pragma unroll
  for (uint32_t v = 0; v < kV4; v++) {
    const uint32_t i4 = threadIdx.x + v * kThreads;
    av[v] = i4 < dim4 ? ar[i4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    hv[v] = i4 < dim4 ? hr[i4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
#pragma unroll
  for (uint32_t v = 0; v < kV4; v++) {
    const uint32_t i4 = threadIdx.x + v * kThreads;
    if (i4 < dim4) {
      const float4 nv = make_float4(hv[v].x + (sum[v].x + av[v].x), hv[v].y + (sum[v].y + av[v].y),
                                    hv[v].z + (sum[v].z + av[v].z), hv[v].w + (sum[v].w + av[v].w));
      hv[v] = nv;
      hr[i4] = nv;
      if constexpr (HAS_TAP) tr[i4] = nv;
      if constexpr (HAS_NEXT) {
        const uint32_t c0 = i4 << 2;
        sq_lds[c0] = nv.x * nv.x;
        sq_lds[c0 + 1u] = nv.y * nv.y;
        sq_lds[c0 + 2u] = nv.z * nv.z;
        sq_lds[c0 + 3u] = nv.w * nv.w;
      }
    }
  }
  if constexpr (HAS_NEXT) {
    __syncthreads();
    float ss2 = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kRmsAddNarrow; j++) {
      const uint32_t i = threadIdx.x + j * kThreads;
      if (i < dim) ss2 += sq_lds[i];
    }
    const float r2 = 1.0f / sqrtf(block_sum<kThreads>(ss2, lds) / (float) dim + eps);
    float4* xr = xn ? xn + (uint64_t) t * dim4 : nullptr;
    float4 wv[kV4];
#pragma unroll
    for (uint32_t v = 0; v < kV4; v++) {
      const uint32_t i4 = threadIdx.x + v * kThreads;
      wv[v] = i4 < dim4 ? w_next[i4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
#pragma unroll
    for (uint32_t v = 0; v < kV4; v++) {
      const uint32_t i4 = threadIdx.x + v * kThreads;
      if (i4 < dim4) {
        const float4 ov = make_float4((hv[v].x * r2) * wv[v].x, (hv[v].y * r2) * wv[v].y,
                                      (hv[v].z * r2) * wv[v].z, (hv[v].w * r2) * wv[v].w);
        if (xr) xr[i4] = ov;
        if constexpr (X16) mm::x16_put4(x16, t, i4 << 2, dim, ov, overflow);
      }
    }
  }
}

template <bool X16, bool HAS_NEXT, bool HAS_TAP>
static bool launch_gather_sum_add_rms(float* h, const float* src, const int32_t* idx, uint32_t m, uint32_t n,
                                      uint32_t grid_rows, uint32_t dim, const float* add, const float* w_next,
                                      float eps, float* xn, gl_f16* x16, int32_t* overflow, float* tap_dst,
                                      uint32_t tap_stride, cudaStream_t s) {
  const bool vec4 = dim <= kRmsAddNarrow * kThreads && (dim % 4u == 0) && ((uintptr_t) h % 16u == 0) &&
                    ((uintptr_t) src % 16u == 0) && ((uintptr_t) add % 16u == 0) &&
                    (!w_next || (uintptr_t) w_next % 16u == 0) && (!xn || (uintptr_t) xn % 16u == 0) &&
                    (!HAS_TAP || ((uintptr_t) tap_dst % 16u == 0 && (tap_stride % 4u == 0)));
  if (vec4)
    gather_sum_add_rms4_kernel<X16, HAS_NEXT, HAS_TAP><<<grid_rows, kThreads, 0, s>>>(
        (float4*) h, (const float4*) src, idx, m, n, dim, (const float4*) add, (const float4*) w_next, eps,
        (float4*) xn, x16, overflow, (float4*) tap_dst, tap_stride >> 2);
  else if (dim <= kRmsAddNarrow * kThreads)
    gather_sum_add_rms_kernel<X16, HAS_NEXT, HAS_TAP, kRmsAddNarrow><<<grid_rows, kThreads, 0, s>>>(
        h, src, idx, m, n, dim, add, w_next, eps, xn, x16, overflow, tap_dst, tap_stride);
  else
    gather_sum_add_rms_kernel<X16, HAS_NEXT, HAS_TAP, kRmsAddRegs><<<grid_rows, kThreads, 0, s>>>(
        h, src, idx, m, n, dim, add, w_next, eps, xn, x16, overflow, tap_dst, tap_stride);
  return ok();
}

extern "C" bool ops_gather_sum_add_rms_x16(float* h, const float* src, const int32_t* idx, uint32_t m, uint32_t n,
                                           uint32_t dim, const float* add, const float* w_next, float eps, float* xn,
                                           void* x16, int32_t* overflow, float* tap_dst, uint32_t tap_stride,
                                           void* stream) {
  if (!h || !src || !idx || !add || !m || m > OPS_MAX_TOPK || !n || !dim || dim > kRmsAddRegs * kThreads ||
      (w_next && (!std::isfinite(eps) || eps < 0.0f || (!xn && !x16))) ||
      (x16 && (!w_next || !overflow || dim % mm::kTile || n > MM_X16_ROWS_MAX)) ||
      (tap_dst && tap_stride < dim))
    return false;
  const cudaStream_t s = st(stream);
  const uint32_t grid_rows = x16 ? tiles(n) : n;
  if (w_next) {
    if (x16) {
      return tap_dst ? launch_gather_sum_add_rms<true, true, true>(h, src, idx, m, n, grid_rows, dim, add, w_next, eps,
                                                                   xn, (gl_f16*) x16, overflow, tap_dst, tap_stride, s)
                     : launch_gather_sum_add_rms<true, true, false>(h, src, idx, m, n, grid_rows, dim, add, w_next, eps,
                                                                    xn, (gl_f16*) x16, overflow, nullptr, 0, s);
    }
    return tap_dst ? launch_gather_sum_add_rms<false, true, true>(h, src, idx, m, n, grid_rows, dim, add, w_next, eps,
                                                                  xn, nullptr, nullptr, tap_dst, tap_stride, s)
                   : launch_gather_sum_add_rms<false, true, false>(h, src, idx, m, n, grid_rows, dim, add, w_next, eps,
                                                                   xn, nullptr, nullptr, nullptr, 0, s);
  }
  return tap_dst ? launch_gather_sum_add_rms<false, false, true>(h, src, idx, m, n, grid_rows, dim, add, nullptr, 0.0f,
                                                                 nullptr, nullptr, nullptr, tap_dst, tap_stride, s)
                 : launch_gather_sum_add_rms<false, false, false>(h, src, idx, m, n, grid_rows, dim, add, nullptr, 0.0f,
                                                                  nullptr, nullptr, nullptr, nullptr, 0, s);
}

extern "C" bool ops_scale(float* x, uint64_t n, float s, void* stream) {
  if (!x || !n) return false;
  scale_kernel<<<grid(n), kThreads, 0, st(stream)>>>(x, n, s);
  return ok();
}

extern "C" bool ops_softcap(float* x, uint64_t n, float cap, void* stream) {
  if (!x || !launches::grid_ok(n) || !std::isfinite(cap) || !(cap > 0.0f)) return false;
  softcap_kernel<<<grid(n), kThreads, 0, st(stream)>>>(x, n, cap);
  return ok();
}

extern "C" bool ops_add(float* y, const float* a, uint64_t n, void* stream) {
  if (!y || !a || !n) return false;
  add_kernel<<<grid(n), kThreads, 0, st(stream)>>>(y, a, n);
  return ok();
}

extern "C" bool ops_add_strided(float* y, uint32_t ys, const float* a, uint32_t as, uint32_t n, uint32_t rows,
                                void* stream) {
  if (!y || !a || !n || !rows || ys < n || as < n) return false;
  if (rows == 1) return ops_add(y, a, n, stream);
  add_strided_kernel<<<grid((uint64_t) rows * n), kThreads, 0, st(stream)>>>(y, ys, a, as, n, rows);
  return ok();
}

extern "C" bool ops_copy(void* dst, const void* src, uint64_t bytes, void* stream) {
  constexpr uint64_t kWord = sizeof(uint4);
  if (!dst || !src || !bytes || (uintptr_t) dst % kWord || (uintptr_t) src % kWord) return false;
  const uint64_t words = bytes / kWord;
  const uint32_t tail = (uint32_t) (bytes % kWord);
  copy_kernel<<<grid(words + tail), kThreads, 0, st(stream)>>>((uint4*) dst, (const uint4*) src, words,
                                                                (uint8_t*) dst + words * kWord,
                                                                (const uint8_t*) src + words * kWord, tail);
  return ok();
}

extern "C" bool ops_wait(const uint32_t* flag, uint32_t value, void* stream) {
  if (!flag) return false;
  wait_kernel<<<1, 1, 0, st(stream)>>>(flag, value);
  return ok();
}

extern "C" bool ops_copy_rows(float* dst, const float* src, const int32_t* idx, uint32_t n, uint32_t len,
                              void* stream) {
  if (!dst || !src || !idx || !n || !len) return false;
  copy_rows_kernel<<<grid((uint64_t) n * len), kThreads, 0, st(stream)>>>(dst, src, idx, n, len);
  return ok();
}

namespace {
// One block per row, 2-pass stride-256 loop: 0 stack arrays (LOCAL:0 on HIP & CUDA), arbitrary cols & stride,
// row-independent bit-exact (n=1 == n=N), exact rank-K orthogonal projection in one launch.
template <uint32_t K>
__global__ __launch_bounds__(kThreads) void project_kernel(float* __restrict__ y, const float* __restrict__ u,
                                                           float s, uint32_t cols, uint32_t stride) {
  __shared__ float lds[kThreads];
  __shared__ float coeff[K];
  const uint32_t tid = threadIdx.x;
  float* yr = y + (uint64_t) blockIdx.x * stride;
  float dots[K];
#pragma unroll
  for (uint32_t k = 0; k < K; k++) dots[k] = 0.0f;
  for (uint32_t c = tid; c < cols; c += kThreads) {
    const float yv = yr[c];
#pragma unroll
    for (uint32_t k = 0; k < K; k++) dots[k] = fmaf(yv, u[(uint64_t) k * cols + c], dots[k]);
  }
#pragma unroll
  for (uint32_t k = 0; k < K; k++) {
    const float d = block_sum<kThreads>(dots[k], lds);
    if (tid == 0) coeff[k] = s * d;
  }
  __syncthreads();
  for (uint32_t c = tid; c < cols; c += kThreads) {
    float yv = yr[c];
#pragma unroll
    for (uint32_t k = 0; k < K; k++) yv = fmaf(-coeff[k], u[(uint64_t) k * cols + c], yv);
    yr[c] = yv;
  }
}
}  // namespace

extern "C" bool ops_project(float* y, const float* u, float strength, uint32_t n, uint32_t cols, uint32_t stride,
                            uint32_t rank, void* stream) {
  if (!y || !u || !std::isfinite(strength) || !cols || cols > 0x7fffffffu || stride < cols || !rank ||
      rank > OPS_PROJECT_MAX_RANK)
    return false;
  if (!n || strength == 0.0f) return true;
  if (n > 0x7fffffffu) return false;
  switch (rank) {
    case 1: project_kernel<1><<<n, kThreads, 0, st(stream)>>>(y, u, strength, cols, stride); break;
    case 2: project_kernel<2><<<n, kThreads, 0, st(stream)>>>(y, u, strength, cols, stride); break;
    case 3: project_kernel<3><<<n, kThreads, 0, st(stream)>>>(y, u, strength, cols, stride); break;
    case 4: project_kernel<4><<<n, kThreads, 0, st(stream)>>>(y, u, strength, cols, stride); break;
    case 5: project_kernel<5><<<n, kThreads, 0, st(stream)>>>(y, u, strength, cols, stride); break;
    case 6: project_kernel<6><<<n, kThreads, 0, st(stream)>>>(y, u, strength, cols, stride); break;
    case 7: project_kernel<7><<<n, kThreads, 0, st(stream)>>>(y, u, strength, cols, stride); break;
    case 8: project_kernel<8><<<n, kThreads, 0, st(stream)>>>(y, u, strength, cols, stride); break;
    default: return false;
  }
  return ok();
}

/* SPDX-License-Identifier: MIT */

namespace gl_q4x_sw {
__global__ __launch_bounds__(kThreads) void swiglu_kernel(const float* g, const float* u, uint64_t n, uint64_t total,
                                                          float* y, Q4xX16 side) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x;
  if (i < n) {
    const float v = silu(g[i]) * u[i];
    if (y) y[i] = v;
    x16_side(side, i, v);
  } else if (i < total) {
    x16_side(side, i, 0.0f);
  }
}

__global__ __launch_bounds__(kThreads) void swiglu_2d_vec_kernel(const float* __restrict__ g,
                                                                 const float* __restrict__ u, uint32_t rows,
                                                                 uint32_t rows_pad, uint32_t cols,
                                                                 float* __restrict__ y, Q4xX16 side) {
  const uint32_t c = (blockIdx.x * kThreads + threadIdx.x) * 4u;
  if (c >= cols) return;
  gl_f16* x16 = (gl_f16*) side.x16;
  for (uint32_t r = blockIdx.y; r < rows_pad; r += gridDim.y) {
    if (r < rows) {
      const uint64_t i = (uint64_t) r * cols + c;
      const float4 gv = *(const float4*) (g + i);
      const float4 uv = *(const float4*) (u + i);
      const float4 v = {silu(gv.x) * uv.x, silu(gv.y) * uv.y, silu(gv.z) * uv.z, silu(gv.w) * uv.w};
      if (y) *(float4*) (y + i) = v;
      mm::x16_put4(x16, side.row0 + r, c, side.cols, v, side.overflow);
    } else {
      *(uint2*) (x16 + mm::x16_at(side.row0 + r, c, side.cols)) = uint2{0u, 0u};
    }
  }
}

__global__ __launch_bounds__(kThreads) void swiglu_2d_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                                             uint32_t rows, uint32_t rows_pad, uint32_t cols,
                                                             float* __restrict__ y, Q4xX16 side) {
  const uint32_t c = blockIdx.x * kThreads + threadIdx.x;
  if (c >= cols) return;
  for (uint32_t r = blockIdx.y; r < rows_pad; r += gridDim.y) {
    if (r < rows) {
      const uint64_t i = (uint64_t) r * cols + c;
      const float v = silu(g[i]) * u[i];
      if (y) y[i] = v;
      x16_side_rc(side, r, c, v);
    } else {
      x16_side_rc(side, r, c, 0.0f);
    }
  }
}
}
extern "C" bool q4x_swiglu(const float* g, const float* u, uint64_t n, float* y, const Q4xX16* side, void* stream) {
  if (!g || !u || !n || !side_ok(side) || (!y && (!side || !side->x16))) return false;
  if (side && side->x16 && !side->row0 && side->cols && !(n % side->cols)) {
    const uint64_t rows64 = n / side->cols;
    const uint64_t pad64 = (rows64 + mm::kTile - 1) / mm::kTile * mm::kTile;
    if (pad64 <= UINT32_MAX && launches::grid_ok(side->cols)) {
      if (side->cols % 4u == 0 && (((uintptr_t) g | (uintptr_t) u | (uintptr_t) y) & 15u) == 0 &&
          ((uintptr_t) side->x16 & 7u) == 0) {
        const dim3 gr(grid(side->cols / 4u), launches::grid_y((uint32_t) pad64));
        gl_q4x_sw::swiglu_2d_vec_kernel<<<gr, kThreads, 0, st(stream)>>>(g, u, (uint32_t) rows64, (uint32_t) pad64,
                                                                         side->cols, y, *side);
        return ok();
      }
      const dim3 gr(grid(side->cols), launches::grid_y((uint32_t) pad64));
      gl_q4x_sw::swiglu_2d_kernel<<<gr, kThreads, 0, st(stream)>>>(g, u, (uint32_t) rows64, (uint32_t) pad64,
                                                                   side->cols, y, *side);
      return ok();
    }
  }
  if (!launches::grid_ok(n)) return false;
  gl_q4x_sw::swiglu_kernel<<<grid(n), kThreads, 0, st(stream)>>>(g, u, n, n, y, side_of(side));
  return ok();
}
