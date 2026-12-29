/* SPDX-License-Identifier: MIT */
// MiniCPM5's decode & verify attention (HD == 128, G == 16, Q8_0 paged/flat KV, dense causal):
// transposed WMMA (S^T = K Q^T, O^T = V^T P^T), fixed absolute chunks [c * kDecChunk, (c + 1) * kDecChunk) so
// drafted verify (nt = 2..8 sharing one KV read on whole chunks via W = 8 waves) and multi-stream batching
// (S = 1..64 in one launch) produce bit-for-bit identical outputs to plain 1-token decode (W = 1 wave, zero barriers).
#pragma once
#include "attn_g16_common.h"
#include "block.h"
#include "launch.h"
#include "port.h"
#include "x16side.h"

extern "C" {
#include "attn_core.h"
#include "q4x_ops.h"
}

namespace attn_dec16 {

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
using attn_g16::any_rescale;
using attn_g16::load_q16;
using attn_g16::pv_accum16;
using attn_g16::scale_acc;
using attn_g16::SoftmaxState;
using attn_g16::store_partial16;

static_assert(kHead == Q4X_QK_HEAD_NARROW && kTile == Q4X_GQA_MAX, "GQA-16 HD=128 geometry");
constexpr int kLoad = 8;                     // 8 int8s/item for W = 8 loader
// 2-tier fixed absolute chunk schedule (position-only, independent of pos / nt / S for 0-ULP invariance):
// [0, 4096) in 128-key chunks (fills all 40 CUs at 1K-4K); [4096, inf) in 512-key chunks (1 chunk == 1 KV page, 4x less partial traffic)
constexpr uint32_t kSmallChunk = 128;
constexpr uint32_t kBigChunk = 512;
constexpr uint32_t kSmallCnt = 32;
constexpr uint32_t kSmallEnd = kSmallCnt * kSmallChunk;  // 4096
constexpr uint32_t kGrpMax = 8;            // up to 8 verify tokens share one KV read per whole chunk
constexpr uint32_t kOneBatch = 64;         // single-token items per launch (hoisted kc/vc/x16/ovf -> 56 B/item)
constexpr uint32_t kGrpBatch = 16;         // multi-token groups per launch
constexpr uint32_t kMergeBatch = 64;       // merged tokens per launch

__host__ __device__ inline uint32_t chunk_start(uint32_t c) {
  return c < kSmallCnt ? c * kSmallChunk : kSmallEnd + (c - kSmallCnt) * kBigChunk;
}
__host__ __device__ inline uint32_t chunk_len(uint32_t c) { return c < kSmallCnt ? kSmallChunk : kBigChunk; }
inline uint32_t chunks_for_pos(uint32_t pos) {
  return pos < kSmallEnd ? (pos / kSmallChunk + 1u) : (kSmallCnt + (pos - kSmallEnd) / kBigChunk + 1u);
}
inline uint32_t whole_for_len(uint32_t len) {
  return len <= kSmallEnd ? (len / kSmallChunk) : (kSmallCnt + (len - kSmallEnd) / kBigChunk);
}
inline uint64_t scratch_bytes(uint32_t max_tokens, uint32_t heads, uint32_t max_keys) {
  const uint64_t max_nc = max_keys ? (uint64_t) chunks_for_pos(max_keys - 1u) : 1ull;
  const uint64_t toks = max_tokens < 64u ? 64u : max_tokens;
  const uint64_t use = max_nc * (toks < 64u ? toks : 64u);
  return use * (uint64_t) heads * (kHead + 2u) * sizeof(float);
}

__device__ inline gl_fb softmax_pack16(f8 s0, uint32_t rem, uint32_t hf, float scale, SoftmaxState& sm,
                                          Alpha& alpha) {
  return attn_g16::softmax_pack16(s0, 0u, rem, hf, scale, sm, alpha);
}

__device__ inline uint64_t phys_row16(uint32_t kb, const int32_t* pages, uint32_t page_shift) {
  if (!pages) return kb;
  const uint32_t pg = (uint32_t) gl_readfirstlane((int) (kb >> page_shift));
  const uint32_t pp = (uint32_t) gl_readfirstlane(pages[pg]);
  return ((uint64_t) pp << page_shift) + (kb & ((1u << page_shift) - 1u));
}

// --- 1-wave/2-wave single-token kernel (plain decode & tail chunks of drafted verify): zero merge when nc == 1 ---
// Shared kc, vc, x16, overflow hoisted into kernel arguments so 64 items fit in 3,584 B < 4 KB kernarg buffer.
struct DecOne {
  const float* q;
  const int32_t* pages;
  const float* gate;
  float* out;
  uint32_t pos, c0, n_ch, chunk_base, nc, x16_row;
};
template <uint32_t N>
struct DecOneBatch {
  DecOne t[N];
};

// --- 2-wave K/V split single-token kernel (plain decode & tail chunks of drafted verify):
// Wave 0 holds qa[0..7] + o[0..3], loads+dequants K (cross-half packed-f16, 4 blocks pipelined) -> 8 QK WMMAs -> softmax
// Wave 1 holds o[4..7] (zero qa pressure), software-pipelines V loads + conflict-free 32-bit vt LDS transpose
// Both waves execute 4 PV WMMAs in parallel -> 0-ULP identical to 1-wave baseline.
// When nc == 1 && out != NULL, fuses o / l * sigmoid(gate) + x16 directly (skips ml/po DRAM round-trip & merge launch).
template <uint32_t N>
__global__ __launch_bounds__(64) void fa_dec16_one_kernel(DecOneBatch<N> b, const uint8_t* kc, const uint8_t* vc,
                                                          void* x16, int32_t* overflow, uint32_t heads,
                                                          uint32_t kv_heads, uint32_t page_shift, uint32_t gate_span,
                                                          float scale, float* ml, float* po) {
  const DecOne& it = b.t[blockIdx.z];
  if (blockIdx.y >= it.n_ch) return;
  const uint32_t chunk = it.c0 + blockIdx.y, kvh = blockIdx.x;
  const uint32_t k0 = chunk_start(chunk), clen = chunk_len(chunk), len = it.pos + 1;
  if (k0 >= len) return;
  const uint32_t k1 = k0 + clen < len ? k0 + clen : len;
  const uint32_t wave = (uint32_t) gl_readfirstlane((int) (threadIdx.x >> 5));
  const uint32_t lane = threadIdx.x & 31u, hf = lane >> 4, hrow = lane & 15u;
  const uint64_t row = (uint64_t) kv_heads * kHead / Q4X_KV_BLOCK * Q4X_KV_BLOCK_BYTES;
  const uint64_t kvh_off = (uint64_t) kvh * (kHead / Q4X_KV_BLOCK) * Q4X_KV_BLOCK_BYTES;
  const uint8_t *kc_h = kc + kvh_off, *vc_h = vc + kvh_off;
  scale *= 1.4426950408889634f;  // log2(e)

  alignas(32) __shared__ gl_f16 vt[kHead * kKeyLds];
#if defined(__CUDACC__)
  alignas(32) __shared__ gl_f16 ks_lds[kTile * kRowLds];
  alignas(32) __shared__ uint32_t pb_s[32 * 4];
#else
  alignas(32) __shared__ uint32_t pb_s[kTile * 8];
#endif
  __shared__ float alpha_s[kTile];
  __shared__ uint32_t rescale_s;

  gl_fb qa[kCols];
  if (wave == 0) load_q16(it.q, kvh, hrow, qa);

  // V loader mapping on wave 1: 32 lanes load 64 Q8_0 blocks (2 blocks/lane: 4 consecutive lanes read 136B of one key)
  const uint32_t vb = lane & 3u, vr0 = lane >> 2, vr1 = vr0 + 8u, vd0 = vb * Q4X_KV_BLOCK;
  const uint32_t voff0 = vr0 * (uint32_t) row + vb * Q4X_KV_BLOCK_BYTES;
  const uint32_t voff1 = vr1 * (uint32_t) row + vb * Q4X_KV_BLOCK_BYTES;
#if !defined(__CUDACC__)
  const uint32_t kroff = hrow * (uint32_t) row;
  const uint32_t k_qoff = 2u + hf * 16u;
#endif

  SoftmaxState sm{};
  f8 o[4] = {};
  const bool one_page = !it.pages || (1u << page_shift) >= clen;
  const uint64_t p0_off = one_page ? phys_row16(k0, it.pages, page_shift) * row : 0ull;
  auto off_of = [&](uint32_t kb) -> uint64_t {
    return one_page ? p0_off + (uint64_t) (kb - k0) * row : phys_row16(kb, it.pages, page_shift) * row;
  };

  uint16_t pvs0 = 0, pvs1 = 0;
  uint32_t pvq0[8] = {}, pvq1[8] = {};
  auto fetch_v = [&](uint32_t kb) {
    const uint32_t rem = k1 - kb;
    const uint8_t* bv = vc_h + off_of(kb);
    if (rem >= kStep || vr0 < rem) {
      pvs0 = *(const uint16_t*) (bv + voff0);
      __builtin_memcpy(pvq0, bv + voff0 + 2, 32);
    } else {
      pvs0 = 0;
#pragma unroll
      for (int w = 0; w < 8; w++) pvq0[w] = 0;
    }
    if (rem >= kStep || vr1 < rem) {
      pvs1 = *(const uint16_t*) (bv + voff1);
      __builtin_memcpy(pvq1, bv + voff1 + 2, 32);
    } else {
      pvs1 = 0;
#pragma unroll
      for (int w = 0; w < 8; w++) pvq1[w] = 0;
    }
  };
  if (wave == 1) fetch_v(k0);

  for (uint32_t kb = k0; kb < k1; kb += kStep) {
    const uint32_t rem = k1 - kb;
    gl_fb pb;
    Alpha alpha{};
    bool rescale = false;

    if (wave == 0) {
      const uint8_t* bk = kc_h + off_of(kb);
      f8 s0 = {};
#if !defined(__CUDACC__)
      const bool k_ok = rem >= kStep || hrow < rem;
      uint16_t ks[4] = {};
      uint32_t kq[4][4] = {};
      if (k_ok) {
#pragma unroll
        for (int blk = 0; blk < kHead / Q4X_KV_BLOCK; blk++) {
          const uint8_t* p = bk + kroff + blk * Q4X_KV_BLOCK_BYTES;
          ks[blk] = *(const uint16_t*) p;
          __builtin_memcpy(kq[blk], p + k_qoff, 16);
        }
      }
#pragma unroll
      for (int blk = 0; blk < kHead / Q4X_KV_BLOCK; blk++) {
        attn_g16::u32x8 mine = {};
        if (k_ok) {
          const uint32_t d2 = gl_f16_splat(ks[blk]);
#pragma unroll
          for (int w = 0; w < 4; w++) {
            uint32_t lo, hi;
            gl_q8_dequant4_u32(kq[blk][w], d2, lo, hi);
            mine[2 * w] = lo, mine[2 * w + 1] = hi;
          }
        }
        attn_g16::u32x8 oth;
#pragma unroll
        for (int w = 0; w < 8; w++) oth[w] = gl_other_half_u(mine[w]);
        const gl_fa ka0 = gl_bit_cast<gl_fa>(hf ? oth : mine);
        const gl_fa ka1 = gl_bit_cast<gl_fa>(hf ? mine : oth);
        s0 = gl_mma(ka0, qa[2 * blk], s0);
        s0 = gl_mma(ka1, qa[2 * blk + 1], s0);
      }
      pb = softmax_pack16(s0, rem, hf, scale, sm, alpha);
      rescale = any_rescale(alpha);
      if (!hf) {
        *(attn_g16::u32x8*) (pb_s + hrow * 8) = gl_bit_cast<attn_g16::u32x8>(pb);
        alpha_s[hrow] = alpha.v;
        if (hrow == 0) rescale_s = rescale ? 1u : 0u;
      }
#else
      auto load_k_row = [&](uint32_t kr, uint32_t koff) {
        uint4* dst = (uint4*) (ks_lds + kr * kRowLds + vd0);
        if (rem >= kStep || kr < rem) {
          const uint8_t* p = bk + koff;
          const uint32_t d2 = gl_f16_splat(*(const uint16_t*) p);
          uint32_t kq[8];
          __builtin_memcpy(kq, p + 2, 32);
#pragma unroll
          for (int w = 0; w < 4; w++) {
            uint32_t a0, a1, a2, a3;
            gl_q8_dequant4_u32(kq[2 * w], d2, a0, a1);
            gl_q8_dequant4_u32(kq[2 * w + 1], d2, a2, a3);
            dst[w] = make_uint4(a0, a1, a2, a3);
          }
        } else {
          const uint4 z = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
          for (int w = 0; w < 4; w++) dst[w] = z;
        }
      };
      load_k_row(vr0, voff0);
      load_k_row(vr1, voff1);
      gl_wave_fence();
#pragma unroll
      for (int g = 0; g < kCols; g++) s0 = gl_mma(gl_load_a_lds(ks_lds + g * kTile, kRowLds), qa[g], s0);
      pb = softmax_pack16(s0, rem, hf, scale, sm, alpha);
      rescale = any_rescale(alpha);
      *(uint4*) (pb_s + lane * 4u) = make_uint4(pb.r[0], pb.r[1], pb.r[2], pb.r[3]);
      if ((lane >> 2) == 0u) {
        const uint32_t q = lane & 3u;
        alpha_s[2u * q] = alpha.v[0];
        alpha_s[2u * q + 1u] = alpha.v[1];
        alpha_s[8u + 2u * q] = alpha.v[2];
        alpha_s[8u + 2u * q + 1u] = alpha.v[3];
        if (lane == 0u) rescale_s = rescale ? 1u : 0u;
      }
#endif
    } else {
      const uint32_t d0 = gl_f16_splat(pvs0), d1 = gl_f16_splat(pvs1);
      uint32_t* vtu32 = (uint32_t*) vt;
      constexpr uint32_t kStride32 = kKeyLds / 2u;  // 12 uint32s/dim (pairs of keys)
      const uint32_t vr_pair = vr0 >> 1;
      const bool odd = (vr0 & 1u) != 0u;
      auto store8_conflict_free = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t d0_off,
                                      uint32_t vp) {
        const uint32_t s0 = odd ? a0 : a2, s1 = odd ? a1 : a3;
        const uint32_t p0 = gl_shfl_xor(s0, 4, 32), p1 = gl_shfl_xor(s1, 4, 32);
        const uint32_t e0 = odd ? p0 : a0, o0 = odd ? a2 : p0;
        const uint32_t e1 = odd ? p1 : a1, o1 = odd ? a3 : p1;
        uint32_t q0 = (e0 & 0xffffu) | (o0 << 16);
        uint32_t q1 = (e0 >> 16) | (o0 & 0xffff0000u);
        uint32_t q2 = (e1 & 0xffffu) | (o1 << 16);
        uint32_t q3 = (e1 >> 16) | (o1 & 0xffff0000u);
        if (vb & 1u) {
          uint32_t t = q0; q0 = q1; q1 = t;
          t = q2; q2 = q3; q3 = t;
        }
        if (vb & 2u) {
          uint32_t t = q0; q0 = q2; q2 = t;
          t = q1; q1 = q3; q3 = t;
        }
        const uint32_t db = d0_off + (odd ? 4u : 0u);
        vtu32[(db + (0u ^ vb)) * kStride32 + vp] = q0;
        vtu32[(db + (1u ^ vb)) * kStride32 + vp] = q1;
        vtu32[(db + (2u ^ vb)) * kStride32 + vp] = q2;
        vtu32[(db + (3u ^ vb)) * kStride32 + vp] = q3;
      };
#pragma unroll
      for (int w = 0; w < 8; w += 2) {
        uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
        gl_q8_dequant4_u32(pvq0[w], d0, a0, a1);
        gl_q8_dequant4_u32(pvq0[w + 1], d0, a2, a3);
        store8_conflict_free(a0, a1, a2, a3, vd0 + (uint32_t) w * 4u, vr_pair);
        gl_q8_dequant4_u32(pvq1[w], d1, b0, b1);
        gl_q8_dequant4_u32(pvq1[w + 1], d1, b2, b3);
        store8_conflict_free(b0, b1, b2, b3, vd0 + (uint32_t) w * 4u, vr_pair + 4u);
      }
      if (kb + kStep < k1) fetch_v(kb + kStep);
    }
    __syncthreads();
    if (wave == 1) {
#if !defined(__CUDACC__)
      pb = gl_bit_cast<gl_fb>(*(const attn_g16::u32x8*) (pb_s + hrow * 8));
      alpha.v = alpha_s[hrow];
#else
      const uint4 pw = *(const uint4*) (pb_s + lane * 4u);
      pb = {{pw.x, pw.y, pw.z, pw.w}};
      const uint32_t q = lane & 3u;
      alpha.v[0] = alpha_s[2u * q];
      alpha.v[1] = alpha_s[2u * q + 1u];
      alpha.v[2] = alpha_s[8u + 2u * q];
      alpha.v[3] = alpha_s[8u + 2u * q + 1u];
#endif
      rescale = rescale_s != 0u;
    }
    const uint32_t c0 = wave * 4u;
#pragma unroll
    for (int c = 0; c < 4; c++) {
      f8 x = o[c];
      if (rescale) x = scale_acc(x, alpha);
      o[c] = gl_mma(gl_load_a_lds(vt + (c0 + c) * kTile * kKeyLds, kKeyLds), pb, x);
    }
    __syncthreads();
  }
  if (it.nc == 1u && it.gate) {
#if !defined(__CUDACC__)
    if (wave == 0 && !hf) alpha_s[hrow] = sm.l;
    __syncthreads();
    const float lv = alpha_s[hrow];
    const uint32_t oh = kvh * kTile + hrow;
    const Q4xX16 side = {x16, overflow, heads * kHead, it.x16_row};
    const float g_head = gate_span != 1u ? sigmoid(it.gate[oh]) : 0.0f;
#pragma unroll
    for (int c = 0; c < 4; c++) {
      const uint32_t dbase = (wave * 4u + (uint32_t) c) * kTile + hf;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const uint32_t dim = dbase + (uint32_t) j * 2u;
        const uint32_t hi = oh * kHead + dim;
        const float val = o[c][j] / lv;
        const float out_v = val * (gate_span == 1u ? sigmoid(it.gate[hi]) : g_head);
        if (it.out) it.out[hi] = out_v;
        if (x16) x16_side_rc(side, 0u, hi, out_v);
      }
    }
#else
    const uint32_t q = lane & 3u;
    const uint32_t hs[4] = {2u * q, 2u * q + 1u, 8u + 2u * q, 8u + 2u * q + 1u};
    if (wave == 0 && (lane >> 2) == 0u) {
#pragma unroll
      for (int e = 0; e < 4; e++) alpha_s[hs[e]] = sm.l[e];
    }
    __syncthreads();
    float lv[4], gh[4];
#pragma unroll
    for (int e = 0; e < 4; e++) {
      lv[e] = alpha_s[hs[e]];
      gh[e] = gate_span != 1u ? sigmoid(it.gate[kvh * kTile + hs[e]]) : 0.0f;
    }
    const Q4xX16 side = {x16, overflow, heads * kHead, it.x16_row};
#pragma unroll
    for (int c = 0; c < 4; c++) {
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int e = attn_g16::head_slot(j);
        const uint32_t oh = kvh * kTile + hs[e];
        const uint32_t dim = (wave * 4u + (uint32_t) c) * kTile + (uint32_t) gl_acc_row(j);
        const uint32_t hi = oh * kHead + dim;
        const float val = o[c][j] / lv[e];
        const float out_v = val * (gate_span == 1u ? sigmoid(it.gate[hi]) : gh[e]);
        if (it.out) it.out[hi] = out_v;
        if (x16) x16_side_rc(side, 0u, hi, out_v);
      }
    }
#endif
    return;
  }
  const uint32_t cb = (uint32_t) gl_readfirstlane((int) it.chunk_base);
  const uint32_t nch = (uint32_t) gl_readfirstlane((int) it.nc);
  const uint64_t cslot = (uint64_t) cb * kv_heads + (uint64_t) kvh * nch + chunk;
#if !defined(__CUDACC__)
  if (wave == 0 && !hf) ((float2*) ml)[cslot * kTile + hrow] = make_float2(sm.m, sm.l);
  float* base = po + cslot * (kHead * kTile) + wave * 4u * kTile * kTile;
  const uint32_t voff = hf * kTile + hrow;
#pragma unroll
  for (int c = 0; c < 4; c++) {
    float* bc = base + c * kTile * kTile;
#pragma unroll
    for (int j = 0; j < 8; j++) bc[voff + j * (2 * kTile)] = o[c][j];
  }
#else
  const uint32_t g = lane >> 2, q = lane & 3u;
  const uint32_t hs[4] = {2u * q, 2u * q + 1u, 8u + 2u * q, 8u + 2u * q + 1u};
  if (wave == 0 && g == 0u) {
    float2* mlp = (float2*) ml + cslot * kTile;
#pragma unroll
    for (int e = 0; e < 4; e++) mlp[hs[e]] = make_float2(sm.m[e], sm.l[e]);
  }
  float* base = po + cslot * (kHead * kTile);
#pragma unroll
  for (int c = 0; c < 4; c++) {
    const uint32_t d0 = (wave * 4u + (uint32_t) c) * kTile + g;
    const uint32_t d1 = d0 + 8u;
    base[d0 * kTile + hs[0]] = o[c][0], base[d1 * kTile + hs[0]] = o[c][2];
    base[d0 * kTile + hs[1]] = o[c][1], base[d1 * kTile + hs[1]] = o[c][3];
    base[d0 * kTile + hs[2]] = o[c][4], base[d1 * kTile + hs[2]] = o[c][6];
    base[d0 * kTile + hs[3]] = o[c][5], base[d1 * kTile + hs[3]] = o[c][7];
  }
#endif
}

// --- 8-wave multi-token group kernel (whole chunks of drafted verify: 1 KV read shared across nt = 2..8 tokens) ---
struct DecGrp {
  const float* q;
  const uint8_t *kc, *vc;
  const int32_t* pages;
  uint32_t nt, whole;
  uint32_t chunk_base[kGrpMax], nc[kGrpMax];
};
template <uint32_t N>
struct DecGrpBatch {
  DecGrp g[N];
};

template <uint32_t N>
__global__ __launch_bounds__(256) void fa_dec16_grp_kernel(DecGrpBatch<N> b, uint32_t heads, uint32_t kv_heads,
                                                           uint32_t page_shift, float scale, float* ml, float* po) {
  const DecGrp& gr = b.g[blockIdx.z];
  const uint32_t chunk = blockIdx.y, kvh = blockIdx.x;
  if (chunk >= gr.whole) return;
  const uint32_t wave = (uint32_t) gl_readfirstlane((int) (threadIdx.x >> 5));
  const uint32_t lane = threadIdx.x & 31u, hf = lane >> 4, hrow = lane & 15u;
  const uint32_t k0 = chunk_start(chunk), clen = chunk_len(chunk), k1 = k0 + clen;
  const uint64_t row = (uint64_t) kv_heads * kHead / Q4X_KV_BLOCK * Q4X_KV_BLOCK_BYTES;
  const uint64_t kvh_off = (uint64_t) kvh * (kHead / Q4X_KV_BLOCK) * Q4X_KV_BLOCK_BYTES;
  const uint8_t *kc_h = gr.kc + kvh_off, *vc_h = gr.vc + kvh_off;
  scale *= 1.4426950408889634f;  // log2(e)

  alignas(32) __shared__ gl_f16 ks[kTile * kRowLds], vt[kHead * kKeyLds];
  gl_fb qa[kCols];
  if (wave < gr.nt) load_q16(gr.q + (uint64_t) wave * heads * kHead, kvh, hrow, qa);

  // 256 threads load 16 keys x 128 dims = 1 item (8 values) of K and 1 item of V per thread
  const uint32_t tid = threadIdx.x;
  const uint32_t kr = tid >> 4, kd = (tid & 15u) * kLoad;
  const uint32_t vr = tid & 15u, vd = (tid >> 4) * kLoad;
  const uint32_t k_boff = kr * (uint32_t) row + (kd >> 5) * Q4X_KV_BLOCK_BYTES;
  const uint32_t v_boff = vr * (uint32_t) row + (vd >> 5) * Q4X_KV_BLOCK_BYTES;
  const uint32_t k_qoff = k_boff + 2u + (kd & 31u), v_qoff = v_boff + 2u + (vd & 31u);

  struct Raw1 {
    uint32_t kq0, kq1, vq0, vq1;
    uint16_t ksc, vsc;
  };
  const bool one_page = !gr.pages || (1u << page_shift) >= clen;
  const uint64_t p0_off = one_page ? phys_row16(k0, gr.pages, page_shift) * row : 0ull;
  auto fetch = [&](Raw1& r, uint32_t kb) {
    const uint64_t off = one_page ? p0_off + (uint64_t) (kb - k0) * row : phys_row16(kb, gr.pages, page_shift) * row;
    const uint8_t *bk = kc_h + off, *bv = vc_h + off;
    r.ksc = *(const uint16_t*) (bk + k_boff);
    uint64_t kq, vq;
    __builtin_memcpy(&kq, bk + k_qoff, kLoad);
    r.kq0 = (uint32_t) kq, r.kq1 = (uint32_t) (kq >> 32);
    r.vsc = *(const uint16_t*) (bv + v_boff);
    __builtin_memcpy(&vq, bv + v_qoff, kLoad);
    r.vq0 = (uint32_t) vq, r.vq1 = (uint32_t) (vq >> 32);
  };

  SoftmaxState sm{};
  f8 o[kCols] = {};
  Raw1 raw;
  fetch(raw, k0);
  uint32_t* vtu32 = (uint32_t*) vt;
  constexpr uint32_t kStride32 = kKeyLds / 2u;
  const uint32_t vr_pair = vr >> 1;
  const bool vr_odd = (vr & 1u) != 0u;
  const uint32_t hf_xor = hf << 1;  // hf=1 shifts dim by ^2 -> all 32 lanes hit 32 distinct LDS banks
  for (uint32_t kb = k0; kb < k1; kb += kStep) {
    __syncthreads();
    {
      const uint32_t dk = gl_f16_splat(raw.ksc), dv = gl_f16_splat(raw.vsc);
      uint32_t k0w, k1w, k2w, k3w, v0w, v1w, v2w, v3w;
      gl_q8_dequant4_u32(raw.kq0, dk, k0w, k1w);
      gl_q8_dequant4_u32(raw.kq1, dk, k2w, k3w);
      *(uint4*) (ks + kr * kRowLds + kd) = make_uint4(k0w, k1w, k2w, k3w);
      gl_q8_dequant4_u32(raw.vq0, dv, v0w, v1w);
      gl_q8_dequant4_u32(raw.vq1, dv, v2w, v3w);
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
    if (kb + kStep < k1) fetch(raw, kb + kStep);
    if (wave < gr.nt) {
      f8 s0 = {};
#pragma unroll
      for (int g = 0; g < kCols; g++) s0 = gl_mma(gl_load_a_lds(ks + g * kTile, kRowLds), qa[g], s0);
      Alpha alpha;
      const gl_fb pb = softmax_pack16(s0, kStep, hf, scale, sm, alpha);
      pv_accum16(vt, pb, alpha, o);
    }
  }
  if (wave < gr.nt)
    store_partial16(ml, po, kv_heads, kvh, hrow, hf, gr.chunk_base[wave], gr.nc[wave], chunk, sm, o);
}

// --- coalesced [tok][kvh][chunk][dim][hrow] merge: 256 threads own 16 dims x 16 heads ---
struct DecMergeItem {
  const float* gate;
  float* out;
  void* x16;
  int32_t* overflow;
  uint32_t chunk_base, nc, x16_row, pad;
};
template <uint32_t N>
struct DecMergeBatch {
  DecMergeItem t[N];
};

// --- coalesced [tok][kvh][chunk][dim][hrow] split-K merge: 1 wave owns 1 dim x 16 heads (256 blocks at S=1 -> full GPU!)
// hf=0 and hf=1 load/exp2f even & odd chunks in parallel (8 chunks/iter pipelined) and accumulate in exact c = 0..nc-1 order
template <uint32_t N>
__global__ __launch_bounds__(32) void fa_dec16_merge_kernel(DecMergeBatch<N> b, const float* ml, const float* po,
                                                            uint32_t heads, uint32_t kv_heads, uint32_t gate_span) {
  const uint32_t kvh = blockIdx.x >> 7, dim = blockIdx.x & 127u, ti = blockIdx.y;
  const uint32_t lane = threadIdx.x, hf = lane >> 4, hrow = lane & 15u;
  const DecMergeItem& it = b.t[ti];
  const float val = attn_g16::merge_wave16(ml, po, kv_heads, kvh, dim, it.chunk_base, it.nc, hrow, hf);
  if (!hf) {
    const uint32_t oh = kvh * kTile + hrow;
    const uint32_t hi = oh * kHead + dim;
    const float out_v = val * sigmoid(it.gate[gate_span == 1u ? hi : oh]);
    if (it.out) it.out[hi] = out_v;
    if (it.x16) {
      const Q4xX16 side = {it.x16, it.overflow, heads * kHead, it.x16_row};
      x16_side_rc(side, 0u, hi, out_v);
    }
  }
}

template <uint32_t N>
inline bool launch_ones(const DecOne* items, uint32_t n, const uint8_t* kc, const uint8_t* vc, void* x16,
                        int32_t* overflow, uint32_t max_ch, uint32_t heads, uint32_t kv_heads, uint32_t psh,
                        uint32_t gate_span, float scale, float* ml, float* po, cudaStream_t stream) {
  DecOneBatch<N> b{};
  for (uint32_t i = 0; i < n; i++) b.t[i] = items[i];
  fa_dec16_one_kernel<N><<<dim3(kv_heads, max_ch, n), 64, 0, stream>>>(b, kc, vc, x16, overflow, heads, kv_heads, psh,
                                                                       gate_span, scale, ml, po);
  return ok();
}

template <uint32_t N>
inline bool launch_grps(const DecGrp* items, uint32_t n, uint32_t max_w, uint32_t heads, uint32_t kv_heads,
                        uint32_t psh, float scale, float* ml, float* po, cudaStream_t stream) {
  DecGrpBatch<N> b{};
  for (uint32_t i = 0; i < n; i++) b.g[i] = items[i];
  fa_dec16_grp_kernel<N><<<dim3(kv_heads, max_w, n), 256, 0, stream>>>(b, heads, kv_heads, psh, scale, ml, po);
  return ok();
}

template <uint32_t N>
inline bool launch_merges(const DecMergeItem* items, uint32_t n, const float* ml, const float* po, uint32_t heads,
                          uint32_t kv_heads, uint32_t gate_span, cudaStream_t stream) {
  DecMergeBatch<N> b{};
  for (uint32_t i = 0; i < n; i++) b.t[i] = items[i];
  fa_dec16_merge_kernel<N><<<dim3(kv_heads * kHead, n), 32, 0, stream>>>(b, ml, po, heads, kv_heads, gate_span);
  return ok();
}

inline bool run_many(const AttnCoreDesc& d, const AttnStep* steps, uint32_t n_steps, float* scratch,
                     uint64_t scratch_bytes, cudaStream_t stream) {
  if (!scratch || d.dk != kHead || !d.kv_heads || d.heads % d.kv_heads || d.heads / d.kv_heads != kTile || d.slots)
    return false;
  const uint32_t span = d.gate == ATTN_GATE_HEAD ? d.dv : 1;
  const uint32_t psh = d.page_size ? (uint32_t) __builtin_ctz(d.page_size) : 0u;
  const uint64_t qs = (uint64_t) d.heads * kHead, os = qs, gs = qs / span;
  const uint64_t cap_chunks = (scratch_bytes / sizeof(float)) / ((uint64_t) d.heads * (kHead + 2));
  const float scale = d.scaling;
  for (uint32_t s = 0; s < n_steps; s++) {
    if ((uint64_t) steps[s].pos0 + steps[s].n_tok > (uint64_t) INT32_MAX) return false;
    for (uint32_t t = 0; t < steps[s].n_tok; t++) {
      const uint32_t nc = chunks_for_pos(steps[s].pos0 + t);
      if (nc > cap_chunks || nc > launches::kMaxGridY) return false;
    }
  }

  DecOne ones[kOneBatch];
  DecGrp grps[kGrpBatch];
  DecMergeItem merges[kMergeBatch];
  uint32_t n_one = 0, n_grp = 0, n_mrg = 0, max_one_ch = 0, max_whole = 0;
  uint64_t used_chunks = 0;
  const uint8_t *one_kc = nullptr, *one_vc = nullptr;
  void* one_x16 = nullptr;
  int32_t* one_ovf = nullptr;

  auto flush = [&]() -> bool {
    if (!n_one && !n_grp && !n_mrg) return true;
    float* ml = scratch;
    float* po = scratch + used_chunks * d.heads * 2;
    if (n_grp) {
      const bool r = n_grp <= 8
                         ? launch_grps<8>(grps, n_grp, max_whole, d.heads, d.kv_heads, psh, scale, ml, po, stream)
                         : launch_grps<kGrpBatch>(grps, n_grp, max_whole, d.heads, d.kv_heads, psh, scale, ml, po, stream);
      if (!r) return false;
    }
    if (n_one) {
      const bool r =
          n_one <= 8 ? launch_ones<8>(ones, n_one, one_kc, one_vc, one_x16, one_ovf, max_one_ch, d.heads, d.kv_heads,
                                      psh, span, scale, ml, po, stream)
          : n_one <= 32
              ? launch_ones<32>(ones, n_one, one_kc, one_vc, one_x16, one_ovf, max_one_ch, d.heads, d.kv_heads, psh,
                                span, scale, ml, po, stream)
              : launch_ones<kOneBatch>(ones, n_one, one_kc, one_vc, one_x16, one_ovf, max_one_ch, d.heads, d.kv_heads,
                                       psh, span, scale, ml, po, stream);
      if (!r) return false;
    }
    bool rm = true;
    if (n_mrg)
      rm = n_mrg <= 8 ? launch_merges<8>(merges, n_mrg, ml, po, d.heads, d.kv_heads, span, stream)
                      : launch_merges<kMergeBatch>(merges, n_mrg, ml, po, d.heads, d.kv_heads, span, stream);
    n_one = n_grp = n_mrg = max_one_ch = max_whole = 0;
    used_chunks = 0;
    one_kc = nullptr, one_vc = nullptr, one_x16 = nullptr, one_ovf = nullptr;
    return rm;
  };

  for (uint32_t s = 0; s < n_steps; s++) {
    const AttnStep& stp = steps[s];
    const AttnKeys& k = stp.keys;
    for (uint32_t t0 = 0; t0 < stp.n_tok; t0 += kGrpMax) {
      const uint32_t nt = stp.n_tok - t0 < kGrpMax ? stp.n_tok - t0 : kGrpMax;
      const uint32_t pos0 = stp.pos0 + t0;
      const uint32_t whole = nt >= 2 ? whole_for_len(pos0 + 1) : 0u;
      uint64_t need_chunks = 0;
      uint32_t need_ones = 0, need_mrgs = 0;
      for (uint32_t j = 0; j < nt; j++) {
        const uint32_t nc = chunks_for_pos(pos0 + j);
        const bool fused1 = nc == 1u && whole == 0u;
        if (!fused1) need_chunks += nc, need_mrgs++;
        if (nc > whole) need_ones++;
      }
      if (need_chunks > cap_chunks) {
        // single token exceeds scratch only if cap_chunks < nc; split nt down to 1 if group exceeds scratch
        if (nt > 1) {
          for (uint32_t j = 0; j < nt; j++) {
            const uint32_t pos = pos0 + j, nc = chunks_for_pos(pos);
            const bool fused1 = nc == 1u;
            if (!fused1 && nc > cap_chunks) return false;
            if ((n_one || n_mrg) &&
                ((!fused1 && used_chunks + nc > cap_chunks) || n_one == kOneBatch ||
                 (!fused1 && n_mrg == kMergeBatch) ||
                 (n_one && (one_kc != (const uint8_t*) k.k || one_vc != (const uint8_t*) k.v ||
                            (fused1 && (one_x16 != stp.x16 || one_ovf != stp.overflow))))))
              if (!flush()) return false;
            if (!n_one) {
              one_kc = (const uint8_t*) k.k, one_vc = (const uint8_t*) k.v;
              one_x16 = stp.x16, one_ovf = stp.overflow;
            }
            const uint32_t cb = (uint32_t) used_chunks;
            if (!fused1) used_chunks += nc;
            ones[n_one++] = {stp.q + (uint64_t) (t0 + j) * qs,
                             k.block_table,
                             fused1 ? stp.gate + (uint64_t) (t0 + j) * gs : nullptr,
                             fused1 && stp.out ? stp.out + (uint64_t) (t0 + j) * os : nullptr,
                             pos,
                             0u,
                             nc,
                             cb,
                             nc,
                             stp.x16_row0 + t0 + j};
            if (nc > max_one_ch) max_one_ch = nc;
            if (!fused1)
              merges[n_mrg++] = {stp.gate + (uint64_t) (t0 + j) * gs,
                                 stp.out ? stp.out + (uint64_t) (t0 + j) * os : nullptr, stp.x16, stp.overflow, cb, nc,
                                 stp.x16_row0 + t0 + j, 0u};
          }
          continue;
        }
        return false;
      }
      if ((n_one || n_grp || n_mrg) &&
          (used_chunks + need_chunks > cap_chunks || (whole && n_grp == kGrpBatch) ||
           n_one + need_ones > kOneBatch || n_mrg + need_mrgs > kMergeBatch ||
           (need_ones && n_one &&
            (one_kc != (const uint8_t*) k.k || one_vc != (const uint8_t*) k.v ||
             one_x16 != stp.x16 || one_ovf != stp.overflow)))) {
        if (!flush()) return false;
      }
      if (need_ones && !n_one) {
        one_kc = (const uint8_t*) k.k, one_vc = (const uint8_t*) k.v;
        one_x16 = stp.x16, one_ovf = stp.overflow;
      }
      DecGrp gr{};
      if (whole) {
        gr.q = stp.q + t0 * qs;
        gr.kc = (const uint8_t*) k.k;
        gr.vc = (const uint8_t*) k.v;
        gr.pages = k.block_table;
        gr.nt = nt;
        gr.whole = whole;
      }
      for (uint32_t j = 0; j < nt; j++) {
        const uint32_t pos = pos0 + j, nc = chunks_for_pos(pos);
        const bool fused1 = nc == 1u && whole == 0u;
        const uint32_t cb = (uint32_t) used_chunks;
        if (!fused1) used_chunks += nc;
        if (whole) gr.chunk_base[j] = cb, gr.nc[j] = nc;
        if (nc > whole) {
          const uint32_t tail = nc - whole;
          ones[n_one++] = {stp.q + (uint64_t) (t0 + j) * qs,
                           k.block_table,
                           fused1 ? stp.gate + (uint64_t) (t0 + j) * gs : nullptr,
                           fused1 && stp.out ? stp.out + (uint64_t) (t0 + j) * os : nullptr,
                           pos,
                           whole,
                           tail,
                           cb,
                           nc,
                           stp.x16_row0 + t0 + j};
          if (tail > max_one_ch) max_one_ch = tail;
        }
        if (!fused1)
          merges[n_mrg++] = {stp.gate + (uint64_t) (t0 + j) * gs,
                             stp.out ? stp.out + (uint64_t) (t0 + j) * os : nullptr, stp.x16, stp.overflow, cb, nc,
                             stp.x16_row0 + t0 + j, 0u};
      }
      if (whole) {
        grps[n_grp++] = gr;
        if (whole > max_whole) max_whole = whole;
      }
    }
  }
  return flush();
}

}  // namespace attn_dec16
