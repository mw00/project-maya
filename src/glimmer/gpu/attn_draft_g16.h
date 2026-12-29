/* SPDX-License-Identifier: MIT */
// Ring draft attention for GQA G <= 16, HD == 128 (ATTN_BLOCK_DRAFT, F16 or F32 ring, optional causal block mask):
// transposed WMMA (S^T = K Q^T, O^T = V^T P^T), 8-wave workgroup owns up to 8 block queries x G heads sharing one
// coalesced KV read per fixed kChunk keys, split-K merged with coalesced [tok][kvh][chunk][dim][hrow] partials.
// Single-lane run() and multi-lane run_many() execute the exact same chunks and merge order (0-ULP exact).
#pragma once
#include <type_traits>

#include "attn_g16_common.h"
#include "block.h"
#include "launch.h"
#include "port.h"
#include "x16side.h"

extern "C" {
#include "attn_core.h"
#include "q4x_ops.h"
}

namespace attn_df16 {

using launches::ok;
using launches::st;

using attn_g16::f8;
using attn_g16::kCols;
using attn_g16::kHead;
using attn_g16::kKeyLds;
using attn_g16::kRowLds;
using attn_g16::kStep;
using attn_g16::kTile;
using attn_g16::Alpha;
using attn_g16::load_qg;
using attn_g16::merge_wave_g;
using attn_g16::pv_accum16;
using attn_g16::softmax_pack16;
using attn_g16::SoftmaxState;
using attn_g16::store_partial_g;

static_assert(kHead == Q4X_DF_HEAD, "DF16 HD=128 geometry");
#ifndef DF16_CHUNK
#define DF16_CHUNK 256
#endif
constexpr uint32_t kChunk = DF16_CHUNK;
static_assert(kChunk >= 128 && (kChunk % kStep) == 0, "kChunk multiple of 16, at least 128");
constexpr uint32_t kGrpMax = 8;        // waves/block: covers DSpark B = 7 in one workgroup
constexpr uint32_t kGrpBatch = 16;     // lane groups per launch
constexpr uint32_t kMergeBatch = 64;   // merged query tokens per launch

inline uint64_t scratch_bytes(uint32_t max_tokens, uint32_t heads, uint32_t max_keys) {
  const uint64_t nc = (max_keys + kChunk - 1) / kChunk;
  return nc * max_tokens * (uint64_t) heads * (kHead + 2) * sizeof(float);
}

struct DfGrp {
  const float *q, *kb, *vb;
  const void *kr, *vr;
  float* out;
  void* x16;
  int32_t* overflow;
  int32_t pos0, lo0, ctx_from;
  uint32_t q0, nq, nctx, nk, nc, chunk_base, x16_row0;
};
template <uint32_t N>
struct DfGrpBatch {
  DfGrp g[N];
};

__device__ inline uint32_t pack_f16_pair(float a, float b) {
  gl_f16 h[2] = {(gl_f16) a, (gl_f16) b};
  uint32_t w;
  __builtin_memcpy(&w, h, sizeof w);
  return w;
}

template <uint32_t N, bool F16, bool Causal>
__global__ __launch_bounds__(256) void fa_df16_part_kernel(DfGrpBatch<N> b, uint32_t heads, uint32_t kv_heads,
                                                           uint32_t ring_rows, uint32_t window, float scale, float* ml,
                                                           float* po) {
  const DfGrp& gr = b.g[blockIdx.z];
  const uint32_t kvh = blockIdx.x, chunk = blockIdx.y;
  if (chunk >= gr.nc) return;
  const uint32_t g_heads = heads / kv_heads;
  const uint32_t wave = (uint32_t) gl_readfirstlane((int) (threadIdx.x >> 5));
  const uint32_t lane = threadIdx.x & 31u, hf = lane >> 4, hrow = lane & 15u;
  const uint32_t j0 = chunk * kChunk, j1 = j0 + kChunk < gr.nk ? j0 + kChunk : gr.nk;
  const uint64_t row = (uint64_t) kv_heads * kHead, kvh_off = (uint64_t) kvh * kHead;
  scale *= 1.4426950408889634f;  // log2(e)

  alignas(32) __shared__ gl_f16 ks[kTile * kRowLds], vt[kHead * kKeyLds];
  gl_fb qa[kCols];
  uint32_t first_vis = 0u;
  if (wave < gr.nq) {
    load_qg(gr.q + (uint64_t) wave * heads * kHead, kvh, g_heads, hrow, qa);
    const int32_t qp = gr.pos0 + (int32_t) wave;
    const int32_t lo_q = gr.ctx_from > qp - (int32_t) window + 1 ? gr.ctx_from : qp - (int32_t) window + 1;
    first_vis = lo_q > gr.lo0 ? (uint32_t) (lo_q - gr.lo0) : 0u;
  }

  // K: coalesced along dim (kr = tid >> 4, kd = (tid & 15) * 8 -> 16-byte uint4 ks writes).
  // V: transposed across keys (vr = tid & 15, vd = (tid >> 4) * 8 -> 100% 32-bank conflict-free paired ds_write_b32
  // into vt; all 8 waves read the full 128 dims of keys 0..15 in L1).
  const uint32_t tid = threadIdx.x;
  const uint32_t kr = tid >> 4, kd = (tid & 15u) * 8u;
  const uint32_t vr = tid & 15u, vd = (tid >> 4) * 8u;
  const float *kb_h = gr.kb + kvh_off + kd, *vb_h = gr.vb + kvh_off + vd;
  uint32_t rpos = j0 < gr.nctx ? (uint32_t) (((uint64_t) (uint32_t) (gr.lo0 + (int32_t) j0)) % ring_rows) : 0u;

  struct RawU4 {
    uint4 kw, vw;
  };
  auto fetch = [&](RawU4& r, uint32_t kb, uint32_t rp0) {
    const uint32_t jk = kb + kr;
    if (jk >= j1) {
      r.kw = make_uint4(0u, 0u, 0u, 0u);
    } else if (jk < gr.nctx) {
      uint32_t rp = rp0 + kr;
      if (rp >= ring_rows) rp -= ring_rows;
      const uint64_t off = (uint64_t) rp * row;
      if constexpr (F16) {
        r.kw = *(const uint4*) ((const gl_f16*) gr.kr + kvh_off + kd + off);
      } else {
        const float* kr32 = (const float*) gr.kr + kvh_off + kd + off;
        const float4 k0 = *(const float4*) kr32, k1 = *(const float4*) (kr32 + 4);
        r.kw = make_uint4(pack_f16_pair(k0.x, k0.y), pack_f16_pair(k0.z, k0.w), pack_f16_pair(k1.x, k1.y),
                          pack_f16_pair(k1.z, k1.w));
      }
    } else {
      const uint64_t off = (uint64_t) (jk - gr.nctx) * row;
      const float4 k0 = *(const float4*) (kb_h + off), k1 = *(const float4*) (kb_h + off + 4);
      r.kw = make_uint4(pack_f16_pair(k0.x, k0.y), pack_f16_pair(k0.z, k0.w), pack_f16_pair(k1.x, k1.y),
                        pack_f16_pair(k1.z, k1.w));
    }
    const uint32_t jv = kb + vr;
    if (jv >= j1) {
      r.vw = make_uint4(0u, 0u, 0u, 0u);
    } else if (jv < gr.nctx) {
      uint32_t rp = rp0 + vr;
      if (rp >= ring_rows) rp -= ring_rows;
      const uint64_t off = (uint64_t) rp * row;
      if constexpr (F16) {
        r.vw = *(const uint4*) ((const gl_f16*) gr.vr + kvh_off + vd + off);
      } else {
        const float* vr32 = (const float*) gr.vr + kvh_off + vd + off;
        const float4 v0 = *(const float4*) vr32, v1 = *(const float4*) (vr32 + 4);
        r.vw = make_uint4(pack_f16_pair(v0.x, v0.y), pack_f16_pair(v0.z, v0.w), pack_f16_pair(v1.x, v1.y),
                          pack_f16_pair(v1.z, v1.w));
      }
    } else {
      const uint64_t off = (uint64_t) (jv - gr.nctx) * row;
      const float4 v0 = *(const float4*) (vb_h + off), v1 = *(const float4*) (vb_h + off + 4);
      r.vw = make_uint4(pack_f16_pair(v0.x, v0.y), pack_f16_pair(v0.z, v0.w), pack_f16_pair(v1.x, v1.y),
                        pack_f16_pair(v1.z, v1.w));
    }
  };

  SoftmaxState sm{};
  f8 o[kCols] = {};
  RawU4 raw;
  fetch(raw, j0, rpos);
  uint32_t* vtu32 = (uint32_t*) vt;
  constexpr uint32_t kStride32 = kKeyLds / 2u;
  const uint32_t vr_pair = vr >> 1;
  const bool vr_odd = (vr & 1u) != 0u;
  const uint32_t hf_xor = hf << 1;
  for (uint32_t kb = j0; kb < j1; kb += kStep) {
    __syncthreads();
    *(uint4*) (ks + kr * kRowLds + kd) = raw.kw;
    {
      const uint32_t v0w = raw.vw.x, v1w = raw.vw.y, v2w = raw.vw.z, v3w = raw.vw.w;
      const uint32_t s0 = vr_odd ? v0w : v2w, s1 = vr_odd ? v1w : v3w;
      const uint32_t p0 = gl_xor1_u32(s0), p1 = gl_xor1_u32(s1);
      const uint32_t e0 = vr_odd ? p0 : v0w, o0 = vr_odd ? v2w : p0;
      const uint32_t e1 = vr_odd ? p1 : v1w, o1 = vr_odd ? v3w : p1;
      uint32_t q0 = (e0 & 0xffffu) | (o0 << 16);
      uint32_t q1 = (e0 >> 16) | (o0 & 0xffff0000u);
      uint32_t q2 = (e1 & 0xffffu) | (o1 << 16);
      uint32_t q3 = (e1 >> 16) | (o1 & 0xffff0000u);
      if (hf) {
        uint32_t t = q0; q0 = q2; q2 = t;
        t = q1; q1 = q3; q3 = t;
      }
      const uint32_t db = vd + (vr_odd ? 4u : 0u);
      vtu32[(db + (0u ^ hf_xor)) * kStride32 + vr_pair] = q0;
      vtu32[(db + (1u ^ hf_xor)) * kStride32 + vr_pair] = q1;
      vtu32[(db + (2u ^ hf_xor)) * kStride32 + vr_pair] = q2;
      vtu32[(db + (3u ^ hf_xor)) * kStride32 + vr_pair] = q3;
    }
    __syncthreads();
    if (kb + kStep < j1) {
      rpos += kStep;
      if (rpos >= ring_rows) rpos -= ring_rows;
      fetch(raw, kb + kStep, rpos);
    }
    if (wave < gr.nq) {
      const uint32_t vis_end = Causal ? (gr.nctx + gr.q0 + wave + 1u) : gr.nk;
      const uint32_t lim = j1 < vis_end ? j1 : vis_end;
      const uint32_t lo_m = kb == 0u ? first_vis : 0u;
      const uint32_t hi_m = lim > kb ? (lim - kb < kStep ? lim - kb : kStep) : 0u;
      if (hi_m > lo_m) {
        f8 s0 = {};
#pragma unroll
        for (int g = 0; g < kCols; g++) s0 = gl_mma(gl_load_a_lds(ks + g * kTile, kRowLds), qa[g], s0);
        Alpha alpha;
        const gl_fb pb = softmax_pack16(s0, lo_m, hi_m, hf, scale, sm, alpha);
        pv_accum16(vt, pb, alpha, o);
      }
    }
  }
  if (wave >= gr.nq) return;
  // Single-chunk fast path: write final normalized output directly (0-ULP identical to merge_wave16(nc==1))
  if (gr.nc == 1u) {
    float* out_t = gr.out ? gr.out + (uint64_t) wave * heads * kHead : nullptr;
    const Q4xX16 side = {gr.x16, gr.overflow, heads * kHead, gr.x16_row0 + wave};
#if !defined(__CUDACC__)
    const float lo = gl_other_half(sm.l);
    if (hrow < g_heads) {
      const float lv = hf ? lo : sm.l;
      const uint32_t oh = kvh * g_heads + hrow;
#pragma unroll
      for (int c = 0; c < kCols; c++) {
        const uint32_t dbase = (uint32_t) c * kTile + hf;
#pragma unroll
        for (int j = 0; j < 8; j++) {
          const uint32_t dim = dbase + (uint32_t) j * 2u;
          const uint32_t hi = oh * kHead + dim;
          const float val = lv > 0.0f ? o[c][j] / lv : 0.0f;
          if (out_t) out_t[hi] = val;
          if (gr.x16) x16_side_rc(side, 0u, hi, val);
        }
      }
    }
#else
    const uint32_t q = lane & 3u;
    const uint32_t hs[4] = {2u * q, 2u * q + 1u, 8u + 2u * q, 8u + 2u * q + 1u};
#pragma unroll
    for (int c = 0; c < kCols; c++) {
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int e = attn_g16::head_slot(j);
        if (hs[e] >= g_heads) continue;
        const uint32_t oh = kvh * g_heads + hs[e];
        const uint32_t dim = (uint32_t) c * kTile + (uint32_t) gl_acc_row(j);
        const uint32_t hi = oh * kHead + dim;
        const float lv = sm.l[e];
        const float val = lv > 0.0f ? o[c][j] / lv : 0.0f;
        if (out_t) out_t[hi] = val;
        if (gr.x16) x16_side_rc(side, 0u, hi, val);
      }
    }
#endif
    return;
  }
  store_partial_g(ml, po, kv_heads, g_heads, kvh, hrow, hf, gr.chunk_base + wave * gr.nc, gr.nc, chunk, sm, o);
}

struct DfMergeItem {
  float* out;
  void* x16;
  int32_t* overflow;
  uint32_t chunk_base, nc, x16_row, pad;
};
template <uint32_t N>
struct DfMergeBatch {
  DfMergeItem t[N];
};

// Zero-LDS, zero-barrier wave32 split-K merge packing dims_per_blk = 16 / g_heads (for power-of-two g_heads) into one
// coalesced 16-lane half-wave (100% lane utilization for G=1,2,4,8,16); nc == 0 denotes x16 pad row.
template <uint32_t N>
__global__ __launch_bounds__(32) void fa_df16_merge_kernel(DfMergeBatch<N> b, const float* ml, const float* po,
                                                           uint32_t heads, uint32_t kv_heads, uint32_t dims_per_blk) {
  const uint32_t g_heads = heads / kv_heads;
  const uint32_t blk_per_kvh = kHead / dims_per_blk;
  const uint32_t kvh = blockIdx.x / blk_per_kvh;
  const uint32_t d0 = (blockIdx.x % blk_per_kvh) * dims_per_blk;
  const uint32_t ti = blockIdx.y;
  const uint32_t lane = threadIdx.x, hf = lane >> 4, lid = lane & 15u;
  const uint32_t sub = lid / g_heads, hrow = lid % g_heads;
  const bool lane_ok = sub < dims_per_blk;
  const uint32_t dim = d0 + (lane_ok ? sub : 0u);
  const uint32_t hr = lane_ok ? hrow : 0u;
  const DfMergeItem& it = b.t[ti];
  const uint32_t oh = kvh * g_heads + hr;
  const uint32_t hi = oh * kHead + dim;
  if (it.nc == 0u) {
    if (!hf && lane_ok && it.x16) {
      const Q4xX16 side = {it.x16, it.overflow, heads * kHead, it.x16_row};
      x16_side_rc(side, 0u, hi, 0.0f);
    }
    return;
  }
  const float val = merge_wave_g(ml, po, kv_heads, g_heads, kvh, dim, it.chunk_base, it.nc, hr, hf);
  if (!hf && lane_ok) {
    if (it.out) it.out[hi] = val;
    if (it.x16) {
      const Q4xX16 side = {it.x16, it.overflow, heads * kHead, it.x16_row};
      x16_side_rc(side, 0u, hi, val);
    }
  }
}

template <uint32_t N, bool F16, bool Causal>
inline bool launch_parts(const DfGrp* items, uint32_t n, uint32_t max_nc, uint32_t heads, uint32_t kv_heads,
                         uint32_t ring_rows, uint32_t window, float scale, float* ml, float* po, cudaStream_t stream) {
  DfGrpBatch<N> b{};
  for (uint32_t i = 0; i < n; i++) b.g[i] = items[i];
  fa_df16_part_kernel<N, F16, Causal><<<dim3(kv_heads, max_nc, n), 256, 0, stream>>>(b, heads, kv_heads, ring_rows,
                                                                                      window, scale, ml, po);
  return ok();
}

template <uint32_t N>
inline bool launch_merges(const DfMergeItem* items, uint32_t n, const float* ml, const float* po, uint32_t heads,
                          uint32_t kv_heads, cudaStream_t stream) {
  DfMergeBatch<N> b{};
  for (uint32_t i = 0; i < n; i++) b.t[i] = items[i];
  const uint32_t g = heads / kv_heads;
  const uint32_t dp = (g && !(kTile % g)) ? (kTile / g) : 1u;
  fa_df16_merge_kernel<N><<<dim3(kv_heads * (kHead / dp), n), 32, 0, stream>>>(b, ml, po, heads, kv_heads, dp);
  return ok();
}

inline bool run_many(const AttnCoreDesc& d, const AttnStep* steps, uint32_t n_steps, float* scratch,
                     uint64_t scratch_avail, cudaStream_t stream) {
  if (!scratch || d.dk != kHead || !d.kv_heads || d.heads % d.kv_heads || d.heads / d.kv_heads < 1u ||
      d.heads / d.kv_heads > kTile || !d.slots || !d.window)
    return false;
  const bool f16 = d.k_rows == ATTN_ROWS_F16;
  const uint64_t qs = (uint64_t) d.heads * kHead;
  const uint64_t p_heads = (uint64_t) d.heads;
  const uint64_t cap_chunks = (scratch_avail / sizeof(float)) / (p_heads * (kHead + 2));
  const float scale = d.scaling;
  for (uint32_t s = 0; s < n_steps; s++) {
    const AttnStep& stp = steps[s];
    if (stp.pos0 > (uint32_t) INT32_MAX || (uint64_t) stp.pos0 + stp.n_tok > (uint64_t) INT32_MAX ||
        stp.keys.key0 > (uint32_t) INT32_MAX)
      return false;
    const int32_t pos0 = (int32_t) stp.pos0, ctx_from = (int32_t) stp.keys.key0;
    if (ctx_from < 0 || ctx_from > pos0 || (uint64_t) (pos0 - ctx_from) > (uint64_t) d.slots || stp.n_tok > d.window)
      return false;
    for (uint32_t q0 = 0; q0 < stp.n_tok; q0 += kGrpMax) {
      const uint32_t nq = stp.n_tok - q0 < kGrpMax ? stp.n_tok - q0 : kGrpMax;
      const int32_t qp0 = pos0 + (int32_t) q0;
      const int32_t lo0 = ctx_from > qp0 - (int32_t) d.window + 1 ? ctx_from : qp0 - (int32_t) d.window + 1;
      const uint32_t nctx = pos0 > lo0 ? (uint32_t) (pos0 - lo0) : 0u;
      const uint32_t nk = nctx + (d.causal ? q0 + nq : stp.n_tok);
      const uint32_t nc = (uint32_t) (((uint64_t) nk + kChunk - 1u) / kChunk);
      if (nc > launches::kMaxGridY) return false;
      if (nc > 1u && (uint64_t) nq * nc > cap_chunks) return false;
    }
  }

  DfGrp grps[kGrpBatch];
  DfMergeItem merges[kMergeBatch];
  uint32_t n_grp = 0, n_mrg = 0, max_nc = 0;
  uint64_t used_chunks = 0;

  auto flush = [&]() -> bool {
    if (!n_grp && !n_mrg) return true;
    float* ml = scratch;
    float* po = scratch + used_chunks * p_heads * 2;
    bool rp = true;
    if (n_grp) {
      auto go = [&](auto f16_tag, auto causal_tag) {
        constexpr bool kF16 = decltype(f16_tag)::value;
        constexpr bool kCausal = decltype(causal_tag)::value;
        return n_grp <= 8 ? launch_parts<8, kF16, kCausal>(grps, n_grp, max_nc, d.heads, d.kv_heads, d.slots, d.window,
                                                           scale, ml, po, stream)
                          : launch_parts<kGrpBatch, kF16, kCausal>(grps, n_grp, max_nc, d.heads, d.kv_heads, d.slots,
                                                                   d.window, scale, ml, po, stream);
      };
      if (f16 && d.causal)
        rp = go(std::true_type{}, std::true_type{});
      else if (f16)
        rp = go(std::true_type{}, std::false_type{});
      else if (d.causal)
        rp = go(std::false_type{}, std::true_type{});
      else
        rp = go(std::false_type{}, std::false_type{});
    }
    if (!rp) return false;
    bool rm = true;
    if (n_mrg)
      rm = n_mrg <= 8 ? launch_merges<8>(merges, n_mrg, ml, po, d.heads, d.kv_heads, stream)
                      : launch_merges<kMergeBatch>(merges, n_mrg, ml, po, d.heads, d.kv_heads, stream);
    n_grp = n_mrg = max_nc = 0;
    used_chunks = 0;
    return rm;
  };

  void* pad_x16 = nullptr;
  int32_t* pad_ovf = nullptr;
  uint32_t max_x16_end = 0;
  for (uint32_t s = 0; s < n_steps; s++) {
    const AttnStep& stp = steps[s];
    const AttnKeys& k = stp.keys;
    const int32_t pos0 = (int32_t) stp.pos0, ctx_from = (int32_t) k.key0;
    if (stp.x16) {
      if (pad_x16 && (pad_x16 != stp.x16 || pad_ovf != stp.overflow)) return false;
      pad_x16 = stp.x16, pad_ovf = stp.overflow;
      if ((uint64_t) stp.x16_row0 + stp.n_tok > (uint64_t) UINT32_MAX - kTile) return false;
      if (stp.x16_row0 + stp.n_tok > max_x16_end) max_x16_end = stp.x16_row0 + stp.n_tok;
    }
    for (uint32_t q0 = 0; q0 < stp.n_tok; q0 += kGrpMax) {
      const uint32_t nq = stp.n_tok - q0 < kGrpMax ? stp.n_tok - q0 : kGrpMax;
      const int32_t qp0 = pos0 + (int32_t) q0;
      const int32_t lo0 = ctx_from > qp0 - (int32_t) d.window + 1 ? ctx_from : qp0 - (int32_t) d.window + 1;
      const uint32_t nctx = pos0 > lo0 ? (uint32_t) (pos0 - lo0) : 0u;
      const uint32_t nk = nctx + (d.causal ? q0 + nq : stp.n_tok);
      const uint32_t nc = (uint32_t) (((uint64_t) nk + kChunk - 1u) / kChunk);
      const bool fused1 = nc == 1u;
      const uint64_t need = fused1 ? 0ull : (uint64_t) nq * nc;
      if ((n_grp || n_mrg) &&
          (used_chunks + need > cap_chunks || n_grp == kGrpBatch || (!fused1 && n_mrg + nq > kMergeBatch))) {
        if (!flush()) return false;
      }
      const uint32_t cb0 = (uint32_t) used_chunks;
      used_chunks += need;
      grps[n_grp++] = {stp.q + (uint64_t) q0 * qs,
                       k.own_k,
                       k.own_v,
                       k.k,
                       k.v,
                       fused1 && stp.out ? stp.out + (uint64_t) q0 * qs : nullptr,
                       fused1 ? stp.x16 : nullptr,
                       fused1 ? stp.overflow : nullptr,
                       qp0,
                       lo0,
                       ctx_from,
                       q0,
                       nq,
                       nctx,
                       nk,
                       nc,
                       cb0,
                       stp.x16 ? stp.x16_row0 + q0 : 0u};
      if (nc > max_nc) max_nc = nc;
      if (!fused1) {
        for (uint32_t j = 0; j < nq; j++)
          merges[n_mrg++] = {stp.out ? stp.out + (uint64_t) (q0 + j) * qs : nullptr, stp.x16, stp.overflow,
                             cb0 + j * nc, nc, stp.x16 ? stp.x16_row0 + q0 + j : 0u, 0u};
      }
    }
  }
  if (pad_x16 && (max_x16_end % kTile)) {
    const uint32_t pad_end = (max_x16_end + kTile - 1) / kTile * kTile;
    for (uint32_t r = max_x16_end; r < pad_end; r++) {
      if (n_mrg == kMergeBatch) {
        if (!flush()) return false;
      }
      merges[n_mrg++] = {nullptr, pad_x16, pad_ovf, 0u, 0u, r, 0u};
    }
  }
  return flush();
}

}  // namespace attn_df16
