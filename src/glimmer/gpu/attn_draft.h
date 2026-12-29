/* SPDX-License-Identifier: MIT */
// DFlash-2 draft attention (ATTN_BLOCK_DRAFT): F32 context ring + own block K/V.
#pragma once
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstdint>

#include "block.h"
#include "launch.h"

extern "C" {
#include "q4x_ops.h"
}

namespace attn_df {

using launches::kThreads;
using launches::ok;
using launches::st;

// a block a (query, head): plain fallback for extreme ring sizes past tiled LDS budget (no __launch_bounds__ so
// compiler unrolls d=0..127 with full MLP). causal: query qi's own keys the block's places 0 .. qi alone (Qwen4's
// DFlash2), the context the same; else every place's (the keys past it are not read)
__device__ inline void attn_plain_body(const float* q, uint32_t n_q, int32_t pos0, const float* kb, const float* vb,
                                       const float* kr, const float* vr, uint32_t ring_rows, int32_t ctx_from,
                                       uint32_t heads, uint32_t kv_heads, uint32_t window, float scale, bool causal,
                                       float* out, float* lds) {
  __shared__ float qv[Q4X_DF_HEAD], red[kThreads];
  const uint32_t qi = blockIdx.x, h = blockIdx.y, g = h / (heads / kv_heads), row = kv_heads * Q4X_DF_HEAD;
  const int32_t qp = pos0 + (int32_t) qi;
  const int32_t lo = ctx_from > qp - (int32_t) window + 1 ? ctx_from : qp - (int32_t) window + 1;
  const uint32_t nctx = pos0 > lo ? (uint32_t) (pos0 - lo) : 0, nk = nctx + (causal ? qi + 1 : n_q);
  const float* qh = q + ((uint64_t) qi * heads + h) * Q4X_DF_HEAD;
  for (uint32_t d = threadIdx.x; d < Q4X_DF_HEAD; d += kThreads) qv[d] = qh[d];
  __syncthreads();
  float mx = -INFINITY;
  for (uint32_t j = threadIdx.x; j < nk; j += kThreads) {
    const float* k = j < nctx ? kr + (uint64_t) ((uint64_t) (lo + (int32_t) j) % ring_rows) * row + g * Q4X_DF_HEAD
                              : kb + (uint64_t) (j - nctx) * row + g * Q4X_DF_HEAD;
    float s = 0.0f;
    for (uint32_t d = 0; d < Q4X_DF_HEAD; d++) s = s + qv[d] * k[d];
    lds[j] = s * scale;
    mx = fmaxf(mx, lds[j]);
  }
  mx = block_max<kThreads>(mx, red);
  float sum = 0.0f;
  for (uint32_t j = threadIdx.x; j < nk; j += kThreads) {
    lds[j] = expf(lds[j] - mx);
    sum = sum + lds[j];
  }
  sum = block_sum<kThreads>(sum, red);
  for (uint32_t d = threadIdx.x; d < Q4X_DF_HEAD; d += kThreads) {
    float o = 0.0f;
    for (uint32_t j = 0; j < nk; j++) {
      const float* v = j < nctx ? vr + (uint64_t) ((uint64_t) (lo + (int32_t) j) % ring_rows) * row + g * Q4X_DF_HEAD
                                : vb + (uint64_t) (j - nctx) * row + g * Q4X_DF_HEAD;
      o = o + lds[j] / sum * v[d];
    }
    out[((uint64_t) qi * heads + h) * Q4X_DF_HEAD + d] = o;
  }
}

// Coalesced GQA-grouped tiled draft attention: GB query heads of the same KV head share one coalesced float4 LDS tile
// of kTile=32 K/V rows (4x fewer DRAM reads for GQA-4, 100% coalesced K loads, zero LDS bank conflicts via stride 129),
// preserving exact sequential d=0..127 dot, block_sum<256> softmax, lds[j]/sum division, and j=0..nk-1 V sum (0-ULP).
constexpr uint32_t kDfTile = 32;
constexpr uint32_t kDfStride = Q4X_DF_HEAD + 1;  // 129: gcd(129, 32) == 1 -> zero bank conflicts across keys & dims
constexpr size_t kPlainStaticLds = (Q4X_DF_HEAD + kThreads) * sizeof(float);  // attn_plain_body's qv + red
constexpr size_t kPlainMaxLds = 65536u;  // 64 KiB workgroup LDS cap for plain DFlash scores fallback

template <uint32_t GB>
__device__ inline void attn_tiled_body(const float* __restrict__ q, uint32_t n_q, int32_t pos0,
                                       const float* __restrict__ kb, const float* __restrict__ vb,
                                       const float* __restrict__ kr, const float* __restrict__ vr, uint32_t ring_rows,
                                       int32_t ctx_from, uint32_t heads, uint32_t kv_heads, uint32_t window,
                                       float scale, bool causal, uint32_t score_stride, float* __restrict__ out,
                                       float* lds) {
  __shared__ float qv[GB][Q4X_DF_HEAD];
  __shared__ float tile[kDfTile * kDfStride];
  __shared__ float red[kThreads];
  const uint32_t tid = threadIdx.x, qi = blockIdx.x, h0 = blockIdx.y * GB;
  const uint32_t g = h0 / (heads / kv_heads), row = kv_heads * Q4X_DF_HEAD;
  const int32_t qp = pos0 + (int32_t) qi;
  const int32_t lo = ctx_from > qp - (int32_t) window + 1 ? ctx_from : qp - (int32_t) window + 1;
  const uint32_t nctx = pos0 > lo ? (uint32_t) (pos0 - lo) : 0, nk = nctx + (causal ? qi + 1 : n_q);
  for (uint32_t i = tid; i < GB * Q4X_DF_HEAD; i += kThreads) {
    const uint32_t hl = i / Q4X_DF_HEAD, d = i % Q4X_DF_HEAD;
    qv[hl][d] = q[((uint64_t) qi * heads + (h0 + hl)) * Q4X_DF_HEAD + d];
  }
  __syncthreads();
  const uint32_t lk0 = tid >> 5, d4 = (tid & 31u) * 4u;
  const bool k_vec4 = (((uintptr_t) kr | (uintptr_t) kb) & 15u) == 0;
  const bool v_vec4 = (((uintptr_t) vr | (uintptr_t) vb) & 15u) == 0;
  auto stage_tile = [&](const float* ring, const float* blk, uint32_t j0, uint32_t cnt, bool vec4) {
    for (uint32_t lk = lk0; lk < cnt; lk += 8u) {
      const uint32_t j = j0 + lk;
      const float* src = j < nctx ? ring + (uint64_t) ((uint64_t) (lo + (int32_t) j) % ring_rows) * row + g * Q4X_DF_HEAD
                                  : blk + (uint64_t) (j - nctx) * row + g * Q4X_DF_HEAD;
      float* dst = tile + lk * kDfStride + d4;
      if (vec4) {
        const float4 f = *reinterpret_cast<const float4*>(src + d4);
        dst[0] = f.x, dst[1] = f.y, dst[2] = f.z, dst[3] = f.w;
      } else {
        dst[0] = src[d4], dst[1] = src[d4 + 1], dst[2] = src[d4 + 2], dst[3] = src[d4 + 3];
      }
    }
    __syncthreads();
  };
  // Pass 1: coalesced K-tile scores for all GB heads
  for (uint32_t j0 = 0; j0 < nk; j0 += kDfTile) {
    const uint32_t cnt = nk - j0 < kDfTile ? nk - j0 : kDfTile;
    stage_tile(kr, kb, j0, cnt, k_vec4);
    if (tid < GB * kDfTile) {
      const uint32_t hl = tid / kDfTile, lk = tid % kDfTile;
      if (lk < cnt) {
        const float* kp = tile + lk * kDfStride;
        const float* qp_l = qv[hl];
        float s = 0.0f;
#pragma unroll 8
        for (uint32_t d = 0; d < Q4X_DF_HEAD; d++) s = s + qp_l[d] * kp[d];
        lds[(size_t) hl * score_stride + (j0 + lk)] = s * scale;
      }
    }
    __syncthreads();
  }
  // Pass 2: exact 256-thread max + block_sum<256> + normalized weights per head
#pragma unroll
  for (uint32_t hl = 0; hl < GB; hl++) {
    float* sc = lds + (size_t) hl * score_stride;
    float mx = -INFINITY;
    for (uint32_t j = tid; j < nk; j += kThreads) mx = fmaxf(mx, sc[j]);
    mx = block_max<kThreads>(mx, red);
    float sum = 0.0f;
    for (uint32_t j = tid; j < nk; j += kThreads) {
      const float w = expf(sc[j] - mx);
      sc[j] = w;
      sum = sum + w;
    }
    sum = block_sum<kThreads>(sum, red);
    for (uint32_t j = tid; j < nk; j += kThreads) sc[j] = sc[j] / sum;
  }
  __syncthreads();
  // Pass 3: coalesced V-tile weighted sums in exact j = 0 .. nk - 1 order
  const uint32_t d = tid & 127u;
  float o0 = 0.0f, o1 = 0.0f;
  const uint32_t hg = GB == 4 ? (tid >> 7) * 2u : (GB == 2 ? (tid >> 7) : 0u);
  for (uint32_t j0 = 0; j0 < nk; j0 += kDfTile) {
    const uint32_t cnt = nk - j0 < kDfTile ? nk - j0 : kDfTile;
    stage_tile(vr, vb, j0, cnt, v_vec4);
    if constexpr (GB == 4) {
      const float* sc0 = lds + (size_t) hg * score_stride + j0;
      const float* sc1 = lds + (size_t) (hg + 1u) * score_stride + j0;
      for (uint32_t lk = 0; lk < cnt; lk++) {
        const float vd = tile[lk * kDfStride + d];
        o0 = o0 + sc0[lk] * vd;
        o1 = o1 + sc1[lk] * vd;
      }
    } else if constexpr (GB == 2) {
      const float* sc0 = lds + (size_t) hg * score_stride + j0;
      for (uint32_t lk = 0; lk < cnt; lk++) o0 = o0 + sc0[lk] * tile[lk * kDfStride + d];
    } else {
      if (tid < Q4X_DF_HEAD) {
        const float* sc0 = lds + j0;
        for (uint32_t lk = 0; lk < cnt; lk++) o0 = o0 + sc0[lk] * tile[lk * kDfStride + d];
      }
    }
    __syncthreads();
  }
  if constexpr (GB == 4) {
    out[((uint64_t) qi * heads + (h0 + hg)) * Q4X_DF_HEAD + d] = o0;
    out[((uint64_t) qi * heads + (h0 + hg + 1u)) * Q4X_DF_HEAD + d] = o1;
  } else if constexpr (GB == 2) {
    out[((uint64_t) qi * heads + (h0 + hg)) * Q4X_DF_HEAD + d] = o0;
  } else {
    if (tid < Q4X_DF_HEAD) out[((uint64_t) qi * heads + h0) * Q4X_DF_HEAD + d] = o0;
  }
}

__global__ void attn_plain_kernel(const float* q, uint32_t n_q, int32_t pos0, const float* kb, const float* vb,
                                  const float* kr, const float* vr, uint32_t ring_rows, int32_t ctx_from,
                                  uint32_t heads, uint32_t kv_heads, uint32_t window, float scale, bool causal,
                                  float* out) {
  extern __shared__ float lds[];
  attn_plain_body(q, n_q, pos0, kb, vb, kr, vr, ring_rows, ctx_from, heads, kv_heads, window, scale, causal, out, lds);
}

template <uint32_t GB>
__global__ __launch_bounds__(kThreads) void attn_tiled_kernel(const float* q, uint32_t n_q, int32_t pos0,
                                                              const float* kb, const float* vb, const float* kr,
                                                              const float* vr, uint32_t ring_rows, int32_t ctx_from,
                                                              uint32_t heads, uint32_t kv_heads, uint32_t window,
                                                              float scale, bool causal, uint32_t score_stride,
                                                              float* out) {
  extern __shared__ float lds[];
  attn_tiled_body<GB>(q, n_q, pos0, kb, vb, kr, vr, ring_rows, ctx_from, heads, kv_heads, window, scale, causal,
                      score_stride, out, lds);
}

constexpr uint32_t kManyMax = 16;

struct DfItem {
  const float *q, *kb, *vb, *kr, *vr;
  float* out;
  uint32_t n_q;
  int32_t pos0, ctx_from;
};

template <uint32_t N>
struct DfBatch {
  DfItem it[N];
};

template <uint32_t N>
__global__ void attn_plain_many_kernel(DfBatch<N> b, uint32_t ring_rows, uint32_t heads, uint32_t kv_heads,
                                       uint32_t window, float scale, bool causal) {
  extern __shared__ float lds[];
  const DfItem& it = b.it[blockIdx.z];
  if (blockIdx.x >= it.n_q) return;
  attn_plain_body(it.q, it.n_q, it.pos0, it.kb, it.vb, it.kr, it.vr, ring_rows, it.ctx_from, heads, kv_heads, window,
                  scale, causal, it.out, lds);
}

template <uint32_t N, uint32_t GB>
__global__ __launch_bounds__(kThreads) void attn_tiled_many_kernel(DfBatch<N> b, uint32_t ring_rows, uint32_t heads,
                                                                   uint32_t kv_heads, uint32_t window, float scale,
                                                                   bool causal, uint32_t score_stride) {
  extern __shared__ float lds[];
  const DfItem& it = b.it[blockIdx.z];
  if (blockIdx.x >= it.n_q) return;
  attn_tiled_body<GB>(it.q, it.n_q, it.pos0, it.kb, it.vb, it.kr, it.vr, ring_rows, it.ctx_from, heads, kv_heads, window,
                      scale, causal, score_stride, it.out, lds);
}

inline size_t tiled_static_lds(uint32_t gb) {
  return ((size_t) gb * Q4X_DF_HEAD + (size_t) kDfTile * kDfStride + kThreads) * sizeof(float);
}

inline uint32_t pick_gb(uint32_t heads, uint32_t kv_heads, uint32_t score_stride) {
#if defined(__CUDACC__)
  constexpr size_t kMaxLds = 49152u;
#else
  constexpr size_t kMaxLds = 65536u;
#endif
  const uint32_t G = heads / kv_heads;
  if (G % 4u == 0 && tiled_static_lds(4u) + 4ull * score_stride * sizeof(float) <= kMaxLds) return 4u;
  if (G % 2u == 0 && tiled_static_lds(2u) + 2ull * score_stride * sizeof(float) <= kMaxLds) return 2u;
  if (tiled_static_lds(1u) + (size_t) score_stride * sizeof(float) <= kMaxLds) return 1u;
  return 0u;
}

template <class Fn>
inline bool allow_dyn_lds(Fn fn, size_t bytes, size_t static_bytes = 0) {
#if defined(__CUDACC__)
  if (bytes + static_bytes > 49152u)
    return cudaFuncSetAttribute((const void*) fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes) ==
           cudaSuccess;
#else
  (void) fn, (void) bytes, (void) static_bytes;
#endif
  return true;
}

inline bool run(const float* q, uint32_t n_q, int32_t pos0, const float* kb, const float* vb, const float* kr,
                const float* vr, uint32_t ring_rows, int32_t ctx_from, uint32_t heads, uint32_t kv_heads,
                uint32_t window, float scale, float* out, void* stream, bool causal = false) {
  if (!q || !kb || !vb || !kr || !vr || !out || !n_q || !heads || !kv_heads || heads % kv_heads || !window ||
      window < n_q || !std::isfinite(scale) || !(scale > 0.0f) || ctx_from < 0 || ctx_from > pos0 ||
      ctx_from < pos0 - (int32_t) ring_rows)
    return false;
  const uint32_t stride = ring_rows + n_q;
  const uint32_t gb = pick_gb(heads, kv_heads, stride);
  const cudaStream_t ss = st(stream);
  if (gb == 4u)
    attn_tiled_kernel<4u><<<dim3(n_q, heads / 4u), kThreads, 4ull * stride * sizeof(float), ss>>>(
        q, n_q, pos0, kb, vb, kr, vr, ring_rows, ctx_from, heads, kv_heads, window, scale, causal, stride, out);
  else if (gb == 2u)
    attn_tiled_kernel<2u><<<dim3(n_q, heads / 2u), kThreads, 2ull * stride * sizeof(float), ss>>>(
        q, n_q, pos0, kb, vb, kr, vr, ring_rows, ctx_from, heads, kv_heads, window, scale, causal, stride, out);
  else if (gb == 1u)
    attn_tiled_kernel<1u><<<dim3(n_q, heads), kThreads, (size_t) stride * sizeof(float), ss>>>(
        q, n_q, pos0, kb, vb, kr, vr, ring_rows, ctx_from, heads, kv_heads, window, scale, causal, stride, out);
  else {
    const size_t dyn = (size_t) stride * sizeof(float);
    if (!allow_dyn_lds(attn_plain_kernel, dyn, kPlainStaticLds)) return false;
    attn_plain_kernel<<<dim3(n_q, heads), kThreads, dyn, ss>>>(
        q, n_q, pos0, kb, vb, kr, vr, ring_rows, ctx_from, heads, kv_heads, window, scale, causal, out);
  }
  return ok();
}

inline bool run_many(const AttnCoreDesc& d, const AttnStep* steps, uint32_t n_steps, cudaStream_t ss) {
  if (!d.heads || !d.kv_heads || d.heads % d.kv_heads || !d.window || !std::isfinite(d.scaling) || !(d.scaling > 0.0f))
    return false;
  for (uint32_t i = 0; i < n_steps; i++) {
    const AttnStep& s = steps[i];
    const int32_t pos0 = (int32_t) s.pos0, ctx_from = (int32_t) s.keys.key0;
    if (!s.q || !s.keys.own_k || !s.keys.own_v || !s.keys.k || !s.keys.v || !s.out || !s.n_tok || d.window < s.n_tok ||
        ctx_from < 0 || ctx_from > pos0 || ctx_from < pos0 - (int32_t) d.slots)
      return false;
  }
  for (uint32_t a = 0; a < n_steps; a += kManyMax) {
    const uint32_t m = n_steps - a < kManyMax ? n_steps - a : kManyMax;
    if (m == 1) {
      const AttnStep& s = steps[a];
      if (!run(s.q, s.n_tok, (int32_t) s.pos0, s.keys.own_k, s.keys.own_v, (const float*) s.keys.k,
               (const float*) s.keys.v, d.slots, (int32_t) s.keys.key0, d.heads, d.kv_heads, d.window, d.scaling,
               s.out, ss, d.causal))
        return false;
      continue;
    }
    DfBatch<kManyMax> b{};
    uint32_t max_nq = 0;
    for (uint32_t i = 0; i < m; i++) {
      const AttnStep& s = steps[a + i];
      b.it[i] = {s.q, s.keys.own_k, s.keys.own_v, (const float*) s.keys.k, (const float*) s.keys.v, s.out, s.n_tok,
                 (int32_t) s.pos0, (int32_t) s.keys.key0};
      if (s.n_tok > max_nq) max_nq = s.n_tok;
    }
    const uint32_t stride = d.slots + max_nq;
    const uint32_t gb = pick_gb(d.heads, d.kv_heads, stride);
    if (gb == 4u)
      attn_tiled_many_kernel<kManyMax, 4u><<<dim3(max_nq, d.heads / 4u, m), kThreads, 4ull * stride * sizeof(float),
                                             ss>>>(b, d.slots, d.heads, d.kv_heads, d.window, d.scaling, d.causal,
                                                   stride);
    else if (gb == 2u)
      attn_tiled_many_kernel<kManyMax, 2u><<<dim3(max_nq, d.heads / 2u, m), kThreads, 2ull * stride * sizeof(float),
                                             ss>>>(b, d.slots, d.heads, d.kv_heads, d.window, d.scaling, d.causal,
                                                   stride);
    else if (gb == 1u)
      attn_tiled_many_kernel<kManyMax, 1u><<<dim3(max_nq, d.heads, m), kThreads, (size_t) stride * sizeof(float), ss>>>(
          b, d.slots, d.heads, d.kv_heads, d.window, d.scaling, d.causal, stride);
    else {
      const size_t dyn = (size_t) stride * sizeof(float);
      if (!allow_dyn_lds(attn_plain_many_kernel<kManyMax>, dyn, kPlainStaticLds)) return false;
      attn_plain_many_kernel<kManyMax><<<dim3(max_nq, d.heads, m), kThreads, dyn, ss>>>(
          b, d.slots, d.heads, d.kv_heads, d.window, d.scaling, d.causal);
    }
    if (!ok()) return false;
  }
  return true;
}

}  // namespace attn_df
