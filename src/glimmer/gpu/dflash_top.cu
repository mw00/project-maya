/* SPDX-License-Identifier: MIT */
// Qwen3.8-Flash-Next's MTP head's own ops (src/glimmer/gpu/q4x_ops.h): a draft's greatest token and its
// probability, the eh_proj input's join, F32
#include <climits>

#include "block.h"
#include "launch.h"
#include "top.h"
#include "x16side.h"

extern "C" {
#include "q4x_ops.h"
}

namespace {

using launches::st;
using launches::ok;

constexpr int kTopThreads = 1024;  // one block a row: 248,320 logits, ~243 a thread
constexpr int kTopSplit = 32;      // 32 blocks x 32 threads = 1024 threads (exact top_kernel sum order across CUs)
constexpr int kTopWave = 32;
using launches::kThreads;

struct alignas(16) TopRowScratch {
  float pv[kTopSplit];
  int32_t pi[kTopSplit];
  float bv;
  int32_t bi;
  float tsum[kTopThreads];
};


__global__ __launch_bounds__(kTopThreads) void top_kernel(const float* logits, uint32_t n, uint32_t stride,
                                                          int32_t* id, float* p) {
  __shared__ float lds[kTopThreads];
  __shared__ int ldi[kTopThreads];
  float pr = 0.0f;
  const int best = top::row<kTopThreads>(logits + (uint64_t) blockIdx.x * stride, n, p != nullptr, &pr, lds, ldi);
  if (threadIdx.x) return;
  if (id) id[blockIdx.x] = best;
  if (p) p[blockIdx.x] = pr;
}

__global__ __launch_bounds__(kThreads) void top_max_part_kernel(const float* __restrict__ logits, uint32_t n,
                                                                uint32_t stride, TopRowScratch* sc) {
  __shared__ float lds[kThreads];
  __shared__ int ldi[kThreads];
  const uint32_t r = blockIdx.x, b = blockIdx.y;
  const float* l = logits + (uint64_t) r * stride;
  const uint32_t per = ((n + kTopSplit - 1) / kTopSplit + 3u) & ~3u;
  const uint32_t lo = (uint64_t) b * per < n ? b * per : n;
  const uint32_t hi = (uint64_t) lo + per < n ? lo + per : n;
  float bv = -INFINITY;
  int bi = INT_MAX;
  if ((((uintptr_t) l) & 15u) == 0) {
    const uint32_t hi4 = lo + ((hi - lo) & ~3u);
    for (uint32_t i = lo + threadIdx.x * 4u; i < hi4; i += kThreads * 4u) {
      const float4 v = *reinterpret_cast<const float4*>(l + i);
      if (v.x > bv) bv = v.x, bi = (int) i;
      if (v.y > bv) bv = v.y, bi = (int) (i + 1u);
      if (v.z > bv) bv = v.z, bi = (int) (i + 2u);
      if (v.w > bv) bv = v.w, bi = (int) (i + 3u);
    }
    if (hi4 + threadIdx.x < hi) {
      const uint32_t i = hi4 + threadIdx.x;
      if (l[i] > bv) bv = l[i], bi = (int) i;
    }
  } else {
    for (uint32_t i = lo + threadIdx.x; i < hi; i += kThreads)
      if (l[i] > bv) bv = l[i], bi = (int) i;
  }
  const int best = block_argmax<kThreads>(&bv, bi, lds, ldi);
  if (!threadIdx.x) sc[r].pv[b] = bv, sc[r].pi[b] = best;
}

__global__ __launch_bounds__(kTopSplit) void top_max_merge_kernel(TopRowScratch* sc, int32_t* id, bool write_id) {
  __shared__ float lds[kTopSplit];
  __shared__ int ldi[kTopSplit];
  const uint32_t r = blockIdx.x;
  float bv = sc[r].pv[threadIdx.x];
  const int best = block_argmax<kTopSplit>(&bv, sc[r].pi[threadIdx.x], lds, ldi);
  if (!threadIdx.x) {
    const int out_id = best == INT_MAX ? -1 : best;
    sc[r].bv = bv, sc[r].bi = out_id;
    if (write_id && id) id[r] = out_id;
  }
}

__global__ __launch_bounds__(kTopWave) void top_sum_part_kernel(const float* __restrict__ logits, uint32_t n,
                                                                uint32_t stride, TopRowScratch* sc) {
  const uint32_t r = blockIdx.x, g = blockIdx.y * kTopWave + threadIdx.x;
  const float* l = logits + (uint64_t) r * stride;
  const float bv = sc[r].bv;
  float sum = 0.0f;
  uint32_t i = g;
  for (; i + 3u * kTopThreads < n; i += 4u * kTopThreads) {
    const float a0 = l[i];
    const float a1 = l[i + kTopThreads];
    const float a2 = l[i + 2u * kTopThreads];
    const float a3 = l[i + 3u * kTopThreads];
    sum += a0 == -INFINITY ? 0.0f : expf(a0 - bv);
    sum += a1 == -INFINITY ? 0.0f : expf(a1 - bv);
    sum += a2 == -INFINITY ? 0.0f : expf(a2 - bv);
    sum += a3 == -INFINITY ? 0.0f : expf(a3 - bv);
  }
  for (; i < n; i += kTopThreads) {
    const float li = l[i];
    sum += li == -INFINITY ? 0.0f : expf(li - bv);
  }
  sc[r].tsum[g] = sum;
}

__global__ __launch_bounds__(kTopThreads / 2) void top_sum_merge_kernel(const TopRowScratch* sc, int32_t* id, float* p) {
  __shared__ float lds[kTopThreads / 2];
  const uint32_t r = blockIdx.x, t = threadIdx.x;
  const float s = sc[r].tsum[t] + sc[r].tsum[t + kTopThreads / 2];
  const float sum = block_sum<kTopThreads / 2>(s, lds);
  if (!t) {
    if (id) id[r] = sc[r].bi;
    p[r] = sum == 0.0f ? 0.0f : 1.0f / sum;
  }
}

// softmax probability 1 / sum exp(logits[i] - max) reusing precomputed max_vals[r * max_stride] (from q4x_df_topk's
// val[0]), skipping the entire max scan over the vocabulary while preserving exact 1024-thread tree sum order (0-ULP).
// When Softcap is true (softcap > 0), applies cap * tanhf(x / cap) to both logits[i] and max_vals on the fly, avoiding
// an extra full-vocab ops_softcap pass.
template <bool Softcap>
__device__ inline float top_sum_stripe(const float* __restrict__ l, uint32_t n, uint32_t start, float max_val,
                                       float softcap) {
  const float bv = Softcap ? (softcap * tanhf(max_val / softcap)) : max_val;
  float sum = 0.0f;
  uint32_t i = start;
  for (; i + 3u * kTopThreads < n; i += 4u * kTopThreads) {
    float a0 = l[i], a1 = l[i + kTopThreads], a2 = l[i + 2u * kTopThreads], a3 = l[i + 3u * kTopThreads];
    if constexpr (Softcap) {
      a0 = softcap * tanhf(a0 / softcap);
      a1 = softcap * tanhf(a1 / softcap);
      a2 = softcap * tanhf(a2 / softcap);
      a3 = softcap * tanhf(a3 / softcap);
    }
    sum += a0 == -INFINITY ? 0.0f : expf(a0 - bv);
    sum += a1 == -INFINITY ? 0.0f : expf(a1 - bv);
    sum += a2 == -INFINITY ? 0.0f : expf(a2 - bv);
    sum += a3 == -INFINITY ? 0.0f : expf(a3 - bv);
  }
  for (; i < n; i += kTopThreads) {
    float a = l[i];
    if constexpr (Softcap) a = softcap * tanhf(a / softcap);
    sum += a == -INFINITY ? 0.0f : expf(a - bv);
  }
  return sum;
}

template <bool Softcap>
__global__ __launch_bounds__(kTopThreads) void top_sum_given_max_kernel(const float* __restrict__ logits, uint32_t n,
                                                                        uint32_t stride,
                                                                        const float* __restrict__ max_vals,
                                                                        uint32_t max_stride, float softcap, float* p) {
  __shared__ float lds[kTopThreads];
  const uint32_t r = blockIdx.x;
  const float sum = block_sum<kTopThreads>(
      top_sum_stripe<Softcap>(logits + (uint64_t) r * stride, n, threadIdx.x, max_vals[(uint64_t) r * max_stride], softcap),
      lds);
  if (!threadIdx.x) p[r] = sum == 0.0f ? 0.0f : 1.0f / sum;
}

template <bool Softcap>
__global__ __launch_bounds__(kTopWave) void top_sum_part_given_max_kernel(const float* __restrict__ logits, uint32_t n,
                                                                          uint32_t stride,
                                                                          const float* __restrict__ max_vals,
                                                                          uint32_t max_stride, float softcap,
                                                                          TopRowScratch* sc) {
  const uint32_t r = blockIdx.x, g = blockIdx.y * kTopWave + threadIdx.x;
  sc[r].tsum[g] =
      top_sum_stripe<Softcap>(logits + (uint64_t) r * stride, n, g, max_vals[(uint64_t) r * max_stride], softcap);
}

__global__ __launch_bounds__(kThreads) void join_kernel(const float* e, const float* h, uint32_t n_tok, uint32_t hc,
                                                        uint32_t dim, float* out) {
  const uint64_t i = (uint64_t) blockIdx.x * kThreads + threadIdx.x, row = 2ull * dim;
  if (i >= (uint64_t) n_tok * hc * row) return;
  const uint64_t ts = i / row, d = i % row, t = ts / hc;  // ts: the token's stream
  out[i] = d < dim ? e[t * dim + d] : h[ts * dim + (d - dim)];
}

// fused MTP head_in: rms_norm(emb, enorm) + rms_norm(hin[h_idx[t]], hnorm) + concat [e ; h] into join and/or side x16;
// exact same thread-strided sum-of-squares and block_sum<256> order as q4x_hc_norm + q4x_join + mm_x16 (0-ULP)
constexpr uint32_t kHeadCache = 10;

__global__ __launch_bounds__(kThreads) void mtp_head_in_kernel(
    const float* __restrict__ emb, const float* __restrict__ enorm, const float* __restrict__ hin,
    const float* __restrict__ hnorm, const int32_t* __restrict__ h_idx, uint32_t n_tok, uint32_t hc, uint32_t dim,
    float eps, float* __restrict__ join, Q4xX16 side) {
  __shared__ float lds[kThreads];
  const uint32_t s = blockIdx.x;
  const float* hs = hnorm + (uint64_t) s * dim;
  for (uint32_t t = blockIdx.y; t < n_tok; t += gridDim.y) {
    const int32_t hi = h_idx ? h_idx[t] : (int32_t) t;
    if (hi < 0) continue;
    const float* e = emb + (uint64_t) t * dim;
    const float* h = hin + ((uint64_t) (uint32_t) hi * hc + s) * dim;
    const uint32_t row = t * hc + s;
    float* out = join ? join + (uint64_t) row * (2ull * dim) : nullptr;
    float sse = 0.0f, ssh = 0.0f;
    if (dim <= kHeadCache * kThreads) {
      float ev[kHeadCache], hv[kHeadCache];
#pragma unroll
      for (uint32_t i = 0; i < kHeadCache; i++) {
        const uint32_t d = threadIdx.x + i * kThreads;
        if (d < dim) {
          const float ue = e[d], uh = h[d];
          ev[i] = ue, hv[i] = uh;
          sse += ue * ue;
          ssh += uh * uh;
        }
      }
      const float re = 1.0f / sqrtf(block_sum<kThreads>(sse, lds) / (float) dim + eps);
      const float rh = 1.0f / sqrtf(block_sum<kThreads>(ssh, lds) / (float) dim + eps);
#pragma unroll
      for (uint32_t i = 0; i < kHeadCache; i++) {
        const uint32_t d = threadIdx.x + i * kThreads;
        if (d < dim) {
          const float ve = ev[i] * re * enorm[d];
          const float vh = hv[i] * rh * hs[d];
          if (out) out[d] = ve, out[dim + d] = vh;
          if (side.x16) {
            x16_side_rc(side, row, d, ve);
            x16_side_rc(side, row, dim + d, vh);
          }
        }
      }
      continue;
    }
    for (uint32_t d = threadIdx.x; d < dim; d += kThreads) {
      const float ue = e[d], uh = h[d];
      sse += ue * ue;
      ssh += uh * uh;
    }
    const float re = 1.0f / sqrtf(block_sum<kThreads>(sse, lds) / (float) dim + eps);
    const float rh = 1.0f / sqrtf(block_sum<kThreads>(ssh, lds) / (float) dim + eps);
    for (uint32_t d = threadIdx.x; d < dim; d += kThreads) {
      const float ve = e[d] * re * enorm[d];
      const float vh = h[d] * rh * hs[d];
      if (out) out[d] = ve, out[dim + d] = vh;
      if (side.x16) {
        x16_side_rc(side, row, d, ve);
        x16_side_rc(side, row, dim + d, vh);
      }
    }
  }
}

}  // namespace

extern "C" bool q4x_top(const float* logits, uint32_t n, uint32_t rows, uint32_t stride, int32_t* id, float* p,
                        void* stream) {
  if (!logits || !n || n > (uint32_t) INT_MAX || !rows || (rows > 1 && stride < n) || !id) return false;
  top_kernel<<<rows, kTopThreads, 0, st(stream)>>>(logits, n, stride, id, p);
  return ok();
}

extern "C" uint64_t q4x_top_scratch(uint32_t rows) { return (uint64_t) (rows ? rows : 1) * sizeof(TopRowScratch); }

extern "C" bool q4x_top_fast(const float* logits, uint32_t n, uint32_t rows, uint32_t stride, int32_t* id, float* p,
                             void* scratch, void* stream) {
  if (!logits || !n || n > (uint32_t) INT_MAX || !rows || (rows > 1 && stride < n) || (!id && !p)) return false;
  const cudaStream_t ss = st(stream);
  if (!scratch || rows >= 32 || n < 4096) {
    top_kernel<<<rows, kTopThreads, 0, ss>>>(logits, n, stride, id, p);
    return ok();
  }
  auto* sc = (TopRowScratch*) scratch;
  top_max_part_kernel<<<dim3(rows, kTopSplit), kThreads, 0, ss>>>(logits, n, stride, sc);
  if (!ok()) return false;
  top_max_merge_kernel<<<rows, kTopSplit, 0, ss>>>(sc, id, id && !p);
  if (!ok()) return false;
  if (!p) return true;
  top_sum_part_kernel<<<dim3(rows, kTopSplit), kTopWave, 0, ss>>>(logits, n, stride, sc);
  if (!ok()) return false;
  top_sum_merge_kernel<<<rows, kTopThreads / 2, 0, ss>>>(sc, id, p);
  return ok();
}

extern "C" bool q4x_top_sum_given_max(const float* logits, uint32_t n, uint32_t rows, uint32_t stride,
                                      const float* max_vals, uint32_t max_stride, float softcap, float* p,
                                      void* scratch, void* stream) {
  if (!logits || !max_vals || !p || !n || n > (uint32_t) INT_MAX || !rows || (rows > 1 && stride < n) ||
      (rows > 1 && !max_stride) || !std::isfinite(softcap) || !(softcap >= 0.0f))
    return false;
  const cudaStream_t ss = st(stream);
  if (!scratch || rows >= 32 || n < 4096) {
    if (softcap > 0.0f)
      top_sum_given_max_kernel<true><<<rows, kTopThreads, 0, ss>>>(logits, n, stride, max_vals, max_stride, softcap, p);
    else
      top_sum_given_max_kernel<false><<<rows, kTopThreads, 0, ss>>>(logits, n, stride, max_vals, max_stride, 0.0f, p);
    return ok();
  }
  auto* sc = (TopRowScratch*) scratch;
  if (softcap > 0.0f)
    top_sum_part_given_max_kernel<true><<<dim3(rows, kTopSplit), kTopWave, 0, ss>>>(logits, n, stride, max_vals,
                                                                                    max_stride, softcap, sc);
  else
    top_sum_part_given_max_kernel<false><<<dim3(rows, kTopSplit), kTopWave, 0, ss>>>(logits, n, stride, max_vals,
                                                                                     max_stride, 0.0f, sc);
  if (!ok()) return false;
  top_sum_merge_kernel<<<rows, kTopThreads / 2, 0, ss>>>(sc, nullptr, p);
  return ok();
}

extern "C" bool q4x_join(const float* e, const float* h, uint32_t n_tok, uint32_t hc, uint32_t dim, float* out,
                         void* stream) {
  if (!e || !h || !out || !n_tok || !hc || !dim) return false;
  const uint64_t n = (uint64_t) n_tok * hc * 2 * dim;
  if (!launches::grid_ok(n)) return false;
  join_kernel<<<launches::grid(n), kThreads, 0, st(stream)>>>(e, h, n_tok, hc, dim, out);
  return ok();
}

extern "C" bool q4x_mtp_head_in(const float* emb, const float* enorm, const float* hin, const float* hnorm,
                                const int32_t* h_idx, uint32_t n_tok, uint32_t hc, uint32_t dim, float eps,
                                float* join, const Q4xX16* side, void* stream) {
  if (!emb || !enorm || !hin || !hnorm || !n_tok || !hc || hc > 8 || !dim || !launches::eps_ok(eps) ||
      (!join && (!side || !side->x16)) || !side_ok(side))
    return false;
  const uint64_t rows = (uint64_t) n_tok * hc;
  if (rows > UINT32_MAX) return false;
  if (side && side->x16 && ((uint64_t) dim * 2 != side->cols || rows > UINT32_MAX - side->row0)) return false;
  mtp_head_in_kernel<<<dim3(hc, launches::grid_y(n_tok)), kThreads, 0, st(stream)>>>(
      emb, enorm, hin, hnorm, h_idx, n_tok, hc, dim, eps, join, side_of(side));
  return ok();
}
