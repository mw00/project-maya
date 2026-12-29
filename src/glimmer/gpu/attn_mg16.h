/* SPDX-License-Identifier: MIT */
// Muse-Glimmer-1.5 hybrid attention (G == 16, HD == 128, ATTN_GATE_VALUE, F16 / Q4_1, SWA ring or paged global):
// multi-tier fixed absolute chunk boundaries (128 keys for SWA and Global [0, 4K), 1024 for [4K, 32K), 4096 for [32K, 128K),
// 8192 for [128K, inf)) with an M=1 kernel (fa_mg16_one_kernel: 2 waves on CUDA, attn_core_mg16_one.h's pipeline on AMD)
// and a double-buffered 8/16-wave batched shared-KV kernel (fa_mg16_kernel), merged via attn_g16::merge_wave16.
// Strict 0-ULP identical across M = 1 decode, M = 16 DFlash-2 verify, M = 512 prefill, and S = 1..64 concurrent batches.
#pragma once
#include <cstdint>

#include "attn_g16_common.h"
#include "block.h"
#include "launch.h"
#include "port.h"
#include "quant.h"
#include "x16side.h"

extern "C" {
#include "attn_core.h"
#include "q4x_ops.h"
}

namespace attn_mg16 {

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
using attn_g16::merge_wave16;
using attn_g16::pv_accum16;
using attn_g16::scale_acc;
using attn_g16::softmax_pack16;
using attn_g16::SoftmaxState;
using attn_g16::store_partial16;

// Position-only powers-of-2 fixed absolute chunk schedule (every tier boundary aligns to KV_PAGE_TOKENS = 512):
//   SWA          :  128 keys/chunk (window = 2048 -> 16 chunks)
//   [0, 4K)      :  128 keys/chunk ( 32 chunks -> saturates 40 CUs at short context)
//   [4K, 32K)    : 1024 keys/chunk ( 28 chunks ->  60 @ 32K)
//   [32K, 128K)  : 4096 keys/chunk ( 24 chunks ->  84 @ 128K)
//   [128K, inf)  : 8192 keys/chunk (111 @ 340K -> 29 MB M=16 partials fit in 32 MB MALL; 196 @ 1M -> -1.9 GiB scratch)
constexpr uint32_t kSmallChunk = 128;
constexpr uint32_t kMidChunk = 1024;
constexpr uint32_t kLargeChunk = 4096;
constexpr uint32_t kHugeChunk = 8192;
constexpr uint32_t kCnt0 = 32;
constexpr uint32_t kEnd0 = kCnt0 * kSmallChunk;             // 4,096
constexpr uint32_t kCnt1 = 28;
constexpr uint32_t kEnd1 = kEnd0 + kCnt1 * kMidChunk;       // 32,768
constexpr uint32_t kCnt2 = 24;
constexpr uint32_t kEnd2 = kEnd1 + kCnt2 * kLargeChunk;     // 131,072
constexpr uint32_t kOff1 = kCnt0;                           // 32
constexpr uint32_t kOff2 = kOff1 + kCnt1;                   // 60
constexpr uint32_t kOff3 = kOff2 + kCnt2;                   // 84

constexpr uint32_t kGrpMax = 16;
constexpr uint32_t kOneBatch = 32;
constexpr uint32_t kGrpBatch = 32;
constexpr uint32_t kMergeBatch = 128;

enum class Fmt : uint32_t { F16 = 0, Q4_1 = 1 };

__host__ __device__ inline uint32_t chunk_start(uint32_t c, bool swa) {
  if (swa || c < kOff1) return c * kSmallChunk;
  if (c < kOff2) return kEnd0 + (c - kOff1) * kMidChunk;
  if (c < kOff3) return kEnd1 + (c - kOff2) * kLargeChunk;
  return kEnd2 + (c - kOff3) * kHugeChunk;
}
__host__ __device__ inline uint32_t chunk_len(uint32_t c, bool swa) {
  if (swa || c < kOff1) return kSmallChunk;
  if (c < kOff2) return kMidChunk;
  if (c < kOff3) return kLargeChunk;
  return kHugeChunk;
}
__host__ __device__ inline uint32_t chunk_of_pos(uint32_t pos, bool swa) {
  if (swa || pos < kEnd0) return pos / kSmallChunk;
  if (pos < kEnd1) return kOff1 + (pos - kEnd0) / kMidChunk;
  if (pos < kEnd2) return kOff2 + (pos - kEnd1) / kLargeChunk;
  return kOff3 + (pos - kEnd2) / kHugeChunk;
}

inline uint64_t scratch_bytes(uint32_t max_tokens, uint32_t heads, uint32_t max_keys, uint32_t window) {
  const bool swa = window != 0;
  const uint64_t max_nc = swa ? ((uint64_t) window / kSmallChunk + 2ull) : ((uint64_t) chunk_of_pos(max_keys, false) + 2ull);
  const uint64_t toks = max_tokens < 64u ? 64u : max_tokens;
  const uint64_t slots = max_nc * (toks < 64u ? toks : 64u);
  const uint64_t min_slots = max_nc * kGrpMax;
  uint64_t use = slots > min_slots ? slots : min_slots;
#if defined(__CUDACC__)
  // On CUDA (96 MB L2), allow up to 4608 chunk-slots (~76.7 MB for H=32) when max_tokens >= 64 so SWA-2048 prefill
  // flushes B=256 tokens/batch inside L2 with 4x fewer launches and full 170-SM occupancy.
  if (max_tokens >= 64u) {
    const uint64_t prefill_toks = max_tokens < 256u ? (uint64_t) max_tokens : 256ull;
    const uint64_t prefill_slots = max_nc * prefill_toks;
    const uint64_t capped = prefill_slots < 4608ull ? prefill_slots : 4608ull;
    if (use < capped) use = capped;
  }
#endif
  return use * (uint64_t) heads * (kHead + 2) * sizeof(float);
}

__device__ inline uint64_t row_bytes_of(uint32_t kv_heads, Fmt fmt) {
  if (fmt == Fmt::F16) return (uint64_t) kv_heads * kHead * sizeof(gl_f16);
  return (uint64_t) kv_heads * (kHead / QTYPE_Q4_1_VALUES) * QTYPE_Q4_1_BYTES;
}

__device__ inline uint64_t kvh_off_of(uint32_t kvh, Fmt fmt) {
  if (fmt == Fmt::F16) return (uint64_t) kvh * kHead * sizeof(gl_f16);
  return (uint64_t) kvh * (kHead / QTYPE_Q4_1_VALUES) * QTYPE_Q4_1_BYTES;
}

__device__ inline uint64_t phys_row(uint32_t key_pos, uint32_t ring_slots, const int32_t* pages, uint32_t page_shift) {
  if (ring_slots) return (uint64_t) (key_pos % ring_slots);
  if (!pages) return (uint64_t) key_pos;
  const uint32_t pg = (uint32_t) gl_readfirstlane((int) (key_pos >> page_shift));
  const uint32_t pp = (uint32_t) gl_readfirstlane(pages[pg]);
  return ((uint64_t) pp << page_shift) + (key_pos & ((1u << page_shift) - 1u));
}

// Conflict-free LDS transpose for wave mapping vr = lt & 15, vd = (lt >> 4) * 8 (even/odd keys in adjacent lanes)
__device__ inline void store_vt8_conflict_free(uint32_t* vtu32, uint4 vw, uint32_t vd, uint32_t vr, uint32_t hf) {
  constexpr uint32_t kStride32 = kKeyLds / 2u;
  const uint32_t vr_pair = vr >> 1;
  const bool vr_odd = (vr & 1u) != 0u;
  const uint32_t hf_xor = hf << 1;
  const uint32_t s0 = vr_odd ? vw.x : vw.z, s1 = vr_odd ? vw.y : vw.w;
  const uint32_t p0 = gl_xor1_u32(s0), p1 = gl_xor1_u32(s1);
  const uint32_t e0 = vr_odd ? p0 : vw.x, o0 = vr_odd ? vw.z : p0;
  const uint32_t e1 = vr_odd ? p1 : vw.y, o1 = vr_odd ? vw.w : p1;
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

// Conflict-free LDS transpose for coalesced 4-lanes/key wave mapping (vb = lane & 3, vr = base + (lane >> 2)):
// lane ^ 4 pairs even/odd keys at identical vb and dim, and vb-XOR spreads all 32 lanes across 32 distinct LDS banks.
__device__ inline void store_vt8_conflict_free_vb(uint32_t* vtu32, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                  uint32_t d0_off, uint32_t vr_pair, bool odd, uint32_t vb) {
  constexpr uint32_t kStride32 = kKeyLds / 2u;
  const uint32_t s0 = odd ? a0 : a2, s1 = odd ? a1 : a3;
  const uint32_t p0 = gl_shfl_xor_u32(s0, 4), p1 = gl_shfl_xor_u32(s1, 4);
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
  vtu32[(db + (0u ^ vb)) * kStride32 + vr_pair] = q0;
  vtu32[(db + (1u ^ vb)) * kStride32 + vr_pair] = q1;
  vtu32[(db + (2u ^ vb)) * kStride32 + vr_pair] = q2;
  vtu32[(db + (3u ^ vb)) * kStride32 + vr_pair] = q3;
}

__device__ inline void pv_accum16_masked(const gl_f16* vt, gl_fb pb, const Alpha& alpha, uint32_t lo_m,
                                         uint32_t hi_m, f8 o[kCols]) {
  const uint32_t lo_s = (uint32_t) gl_readfirstlane((int) lo_m);
  const uint32_t hi_s = (uint32_t) gl_readfirstlane((int) hi_m);
  const bool partial = (lo_s != 0u || hi_s < kStep);
  const uint32_t km = ((1u << hi_s) - 1u) & ~((1u << lo_s) - 1u);
  const bool rescale = any_rescale(alpha);
#if defined(__CUDACC__)
  const uint32_t q = threadIdx.x & 3u;
  const uint32_t m_lo =
      (((km >> (2u * q)) & 1u) ? 0x0000FFFFu : 0u) | (((km >> (2u * q + 1u)) & 1u) ? 0xFFFF0000u : 0u);
  const uint32_t m_hi =
      (((km >> (2u * q + 8u)) & 1u) ? 0x0000FFFFu : 0u) | (((km >> (2u * q + 9u)) & 1u) ? 0xFFFF0000u : 0u);
#endif
#pragma unroll
  for (int c = 0; c < kCols; c++) {
    f8 x = o[c];
    if (rescale) x = scale_acc(x, alpha);
    gl_fa va = gl_load_a_lds(vt + c * kTile * kKeyLds, kKeyLds);
    if (partial) {
#if !defined(__CUDACC__)
      attn_g16::u32x8 aw = gl_bit_cast<attn_g16::u32x8>(va);
#pragma unroll
      for (int w = 0; w < 8; w++) {
        const uint32_t m0 = ((km >> (2 * w)) & 1u) ? 0x0000FFFFu : 0u;
        const uint32_t m1 = ((km >> (2 * w + 1)) & 1u) ? 0xFFFF0000u : 0u;
        aw[w] &= (m0 | m1);
      }
      va = gl_bit_cast<gl_fa>(aw);
#else
      va.r[0] &= m_lo;
      va.r[1] &= m_lo;
      va.r[2] &= m_hi;
      va.r[3] &= m_hi;
#endif
    }
    o[c] = gl_mma(va, pb, x);
  }
}

// --- 2-wave K/V-split single-token kernel (M = 1 plain decode & S x 1 batches; F16 / Q4_1; SWA & Global) ---
struct MgOne {
  const float* q;
  const uint8_t *kc, *vc;
  const int32_t* pages;
  const float* gate;
  float* out;
  void* x16;
  int32_t* overflow;
  uint32_t pos, c_first, n_ch, chunk_base, nc, x16_row;
};

template <uint32_t N>
struct MgOneBatch {
  MgOne t[N];
};

#if defined(__CUDACC__)
constexpr uint32_t kOneThreads = 64u;

template <Fmt FMT, bool SWA>
__device__ __attribute__((always_inline)) inline void fa_mg16_one_body(
    const MgOne& it, uint32_t heads, uint32_t kv_heads, uint32_t window, uint32_t ring_slots, uint32_t page_shift,
    uint32_t gate_span, float scale, float* ml, float* po) {
  if (blockIdx.y >= it.n_ch) return;
  const uint32_t chunk = it.c_first + (it.n_ch - 1u - blockIdx.y), kvh = blockIdx.x;
  const uint32_t k0 = chunk_start(chunk, SWA), clen = chunk_len(chunk, SWA), k_end = k0 + clen;
  const uint32_t lo = (SWA && it.pos + 1u > window) ? (it.pos + 1u - window) : 0u;
  const uint32_t k_lo = lo > k0 ? lo : k0;
  const uint32_t k_hi = (it.pos + 1u) < k_end ? (it.pos + 1u) : k_end;
  if (k_lo >= k_hi) return;
  const uint32_t kb_start = k0 + ((k_lo - k0) & ~(kStep - 1u));

  const uint32_t wave = (uint32_t) gl_readfirstlane((int) (threadIdx.x >> 5));
  const uint32_t lane = threadIdx.x & 31u, hf = lane >> 4, hrow = lane & 15u;
  const uint64_t row = row_bytes_of(kv_heads, FMT);
  const uint64_t kvh_off = kvh_off_of(kvh, FMT);
  const uint8_t *kc_h = it.kc + kvh_off, *vc_h = it.vc + kvh_off;
  scale *= 1.4426950408889634f;  // log2(e)

  alignas(32) __shared__ gl_f16 vt[kHead * kKeyLds];
  alignas(32) __shared__ gl_f16 ks[kTile * kRowLds];
  alignas(32) __shared__ uint32_t pb_s[32][4];
  __shared__ float alpha_s[kTile];
  __shared__ uint32_t rescale_s;

  gl_fb qa[kCols];
  if (wave == 0u) load_q16(it.q, kvh, hrow, qa);

  const uint32_t vb = lane & 3u, vr0 = lane >> 2, vr1 = vr0 + 8u, vd0 = vb * 32u;
  const uint32_t vr_pair = vr0 >> 1;
  const bool vr_odd = (vr0 & 1u) != 0u;
  const uint32_t page_mask = it.pages ? ((1u << page_shift) - 1u) : 0u;
  const uint64_t step_bytes = (uint64_t) kStep * row;

  auto global_off = [&](uint32_t kb) -> uint64_t { return phys_row(kb, 0u, it.pages, page_shift) * row; };

  uint32_t pvm0 = 0, pvm1 = 0;
  uint32_t pvq0[4] = {}, pvq1[4] = {};
  uint4 pvf0[4] = {}, pvf1[4] = {};

  auto fetch_v = [&](uint32_t kb, uint64_t g_off) {
    const uint32_t pk0 = kb + vr0, pk1 = kb + vr1;
    const bool ok0 = pk0 >= k_lo && pk0 < k_hi;
    const bool ok1 = pk1 >= k_lo && pk1 < k_hi;
    const uint64_t r0 = ok0 ? (SWA ? phys_row(pk0, ring_slots, nullptr, 0u) * row : g_off + (uint64_t) vr0 * row) : 0ull;
    const uint64_t r1 = ok1 ? (SWA ? phys_row(pk1, ring_slots, nullptr, 0u) * row : g_off + (uint64_t) vr1 * row) : 0ull;
    if constexpr (FMT == Fmt::Q4_1) {
      const uint32_t boff = vb * QTYPE_Q4_1_BYTES;
      if (ok0) {
        const uint8_t* p = vc_h + r0 + boff;
        pvm0 = *(const uint32_t*) p;
        pvq0[0] = *(const uint32_t*) (p + 4u);
        pvq0[1] = *(const uint32_t*) (p + 8u);
        pvq0[2] = *(const uint32_t*) (p + 12u);
        pvq0[3] = *(const uint32_t*) (p + 16u);
      } else {
        pvm0 = 0;
        pvq0[0] = pvq0[1] = pvq0[2] = pvq0[3] = 0;
      }
      if (ok1) {
        const uint8_t* p = vc_h + r1 + boff;
        pvm1 = *(const uint32_t*) p;
        pvq1[0] = *(const uint32_t*) (p + 4u);
        pvq1[1] = *(const uint32_t*) (p + 8u);
        pvq1[2] = *(const uint32_t*) (p + 12u);
        pvq1[3] = *(const uint32_t*) (p + 16u);
      } else {
        pvm1 = 0;
        pvq1[0] = pvq1[1] = pvq1[2] = pvq1[3] = 0;
      }
    } else {
      const uint32_t boff = vd0 * 2u;
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
      if (ok0) {
        const uint4* p = (const uint4*) (vc_h + r0 + boff);
        pvf0[0] = p[0], pvf0[1] = p[1], pvf0[2] = p[2], pvf0[3] = p[3];
      } else {
        pvf0[0] = pvf0[1] = pvf0[2] = pvf0[3] = z4;
      }
      if (ok1) {
        const uint4* p = (const uint4*) (vc_h + r1 + boff);
        pvf1[0] = p[0], pvf1[1] = p[1], pvf1[2] = p[2], pvf1[3] = p[3];
      } else {
        pvf1[0] = pvf1[1] = pvf1[2] = pvf1[3] = z4;
      }
    }
  };

  SoftmaxState sm{};
  f8 o[4] = {};
  uint64_t cur_off = SWA ? 0ull : global_off(kb_start);
  if (wave == 1u) fetch_v(kb_start, cur_off);

  for (uint32_t kb = kb_start; kb < k_hi; kb += kStep) {
    const uint32_t kb_next = kb + kStep;
    const uint64_t next_off =
        SWA ? 0ull
            : (kb_next < k_hi ? ((it.pages && (kb_next & page_mask) == 0u) ? global_off(kb_next) : cur_off + step_bytes)
                              : 0ull);
    gl_fb pb;
    Alpha alpha{};
    bool rescale = false;

    if (wave == 0u) {
      const uint32_t pk0 = kb + vr0, pk1 = kb + vr1;
      const bool ok0 = pk0 >= k_lo && pk0 < k_hi;
      const bool ok1 = pk1 >= k_lo && pk1 < k_hi;
      const uint64_t r0 =
          ok0 ? (SWA ? phys_row(pk0, ring_slots, nullptr, 0u) * row : cur_off + (uint64_t) vr0 * row) : 0ull;
      const uint64_t r1 =
          ok1 ? (SWA ? phys_row(pk1, ring_slots, nullptr, 0u) * row : cur_off + (uint64_t) vr1 * row) : 0ull;
      const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
      if constexpr (FMT == Fmt::Q4_1) {
        const uint32_t boff = vb * QTYPE_Q4_1_BYTES;
        auto load_k_q41 = [&](bool ok_row, uint64_t roff, uint32_t vr) {
          uint4* dst = (uint4*) (ks + vr * kRowLds + vd0);
          if (!ok_row) {
            dst[0] = z4, dst[1] = z4, dst[2] = z4, dst[3] = z4;
            return;
          }
          const uint8_t* p = kc_h + roff + boff;
          const uint32_t dm = *(const uint32_t*) p;
          const uint32_t q0 = *(const uint32_t*) (p + 4u);
          const uint32_t q1 = *(const uint32_t*) (p + 8u);
          const uint32_t q2 = *(const uint32_t*) (p + 12u);
          const uint32_t q3 = *(const uint32_t*) (p + 16u);
          const uint32_t d2 = gl_f16_splat((uint16_t) (dm & 0xFFFFu));
          const uint32_t m2 = gl_f16_splat((uint16_t) (dm >> 16));
          uint32_t a0, a1, a2, a3;
          gl_q4_1_dequant4_u32(q0 & 0x0F0F0F0Fu, d2, m2, a0, a1);
          gl_q4_1_dequant4_u32(q1 & 0x0F0F0F0Fu, d2, m2, a2, a3);
          dst[0] = make_uint4(a0, a1, a2, a3);
          gl_q4_1_dequant4_u32(q2 & 0x0F0F0F0Fu, d2, m2, a0, a1);
          gl_q4_1_dequant4_u32(q3 & 0x0F0F0F0Fu, d2, m2, a2, a3);
          dst[1] = make_uint4(a0, a1, a2, a3);
          gl_q4_1_dequant4_u32((q0 >> 4) & 0x0F0F0F0Fu, d2, m2, a0, a1);
          gl_q4_1_dequant4_u32((q1 >> 4) & 0x0F0F0F0Fu, d2, m2, a2, a3);
          dst[2] = make_uint4(a0, a1, a2, a3);
          gl_q4_1_dequant4_u32((q2 >> 4) & 0x0F0F0F0Fu, d2, m2, a0, a1);
          gl_q4_1_dequant4_u32((q3 >> 4) & 0x0F0F0F0Fu, d2, m2, a2, a3);
          dst[3] = make_uint4(a0, a1, a2, a3);
        };
        load_k_q41(ok0, r0, vr0);
        load_k_q41(ok1, r1, vr1);
      } else {
        const uint32_t boff = vd0 * 2u;
        uint4* d0 = (uint4*) (ks + vr0 * kRowLds + vd0);
        uint4* d1 = (uint4*) (ks + vr1 * kRowLds + vd0);
        if (ok0) {
          const uint4* p = (const uint4*) (kc_h + r0 + boff);
          d0[0] = p[0], d0[1] = p[1], d0[2] = p[2], d0[3] = p[3];
        } else {
          d0[0] = z4, d0[1] = z4, d0[2] = z4, d0[3] = z4;
        }
        if (ok1) {
          const uint4* p = (const uint4*) (kc_h + r1 + boff);
          d1[0] = p[0], d1[1] = p[1], d1[2] = p[2], d1[3] = p[3];
        } else {
          d1[0] = z4, d1[1] = z4, d1[2] = z4, d1[3] = z4;
        }
      }
      __syncwarp();
      f8 s0 = {};
#pragma unroll
      for (int g = 0; g < kCols; g++) s0 = gl_mma(gl_load_a_lds(ks + g * kTile, kRowLds), qa[g], s0);
      const uint32_t lo_m = k_lo > kb ? k_lo - kb : 0u;
      const uint32_t hi_m = k_hi - kb < kStep ? k_hi - kb : kStep;
      pb = softmax_pack16(s0, lo_m, hi_m, hf, scale, sm, alpha);
      rescale = any_rescale(alpha);
      pb_s[lane][0] = pb.r[0], pb_s[lane][1] = pb.r[1], pb_s[lane][2] = pb.r[2], pb_s[lane][3] = pb.r[3];
      const uint32_t g = lane >> 2, q = lane & 3u;
      if (g == 0u) {
        alpha_s[2u * q] = alpha.v[0];
        alpha_s[2u * q + 1u] = alpha.v[1];
        alpha_s[8u + 2u * q] = alpha.v[2];
        alpha_s[8u + 2u * q + 1u] = alpha.v[3];
        if (q == 0u) rescale_s = rescale ? 1u : 0u;
      }
    } else {
      uint32_t* vtu32 = (uint32_t*) vt;
      if constexpr (FMT == Fmt::Q4_1) {
        const uint32_t d0 = gl_f16_splat((uint16_t) (pvm0 & 0xFFFFu));
        const uint32_t m0 = gl_f16_splat((uint16_t) (pvm0 >> 16));
        const uint32_t d1 = gl_f16_splat((uint16_t) (pvm1 & 0xFFFFu));
        const uint32_t m1 = gl_f16_splat((uint16_t) (pvm1 >> 16));
#pragma unroll
        for (int w = 0; w < 4; w += 2) {
          uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
          gl_q4_1_dequant4_u32(pvq0[w] & 0x0F0F0F0Fu, d0, m0, a0, a1);
          gl_q4_1_dequant4_u32(pvq0[w + 1] & 0x0F0F0F0Fu, d0, m0, a2, a3);
          store_vt8_conflict_free_vb(vtu32, a0, a1, a2, a3, vd0 + (uint32_t) w * 4u, vr_pair, vr_odd, vb);
          gl_q4_1_dequant4_u32(pvq1[w] & 0x0F0F0F0Fu, d1, m1, b0, b1);
          gl_q4_1_dequant4_u32(pvq1[w + 1] & 0x0F0F0F0Fu, d1, m1, b2, b3);
          store_vt8_conflict_free_vb(vtu32, b0, b1, b2, b3, vd0 + (uint32_t) w * 4u, vr_pair + 4u, vr_odd, vb);
        }
#pragma unroll
        for (int w = 0; w < 4; w += 2) {
          uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
          gl_q4_1_dequant4_u32((pvq0[w] >> 4) & 0x0F0F0F0Fu, d0, m0, a0, a1);
          gl_q4_1_dequant4_u32((pvq0[w + 1] >> 4) & 0x0F0F0F0Fu, d0, m0, a2, a3);
          store_vt8_conflict_free_vb(vtu32, a0, a1, a2, a3, vd0 + 16u + (uint32_t) w * 4u, vr_pair, vr_odd, vb);
          gl_q4_1_dequant4_u32((pvq1[w] >> 4) & 0x0F0F0F0Fu, d1, m1, b0, b1);
          gl_q4_1_dequant4_u32((pvq1[w + 1] >> 4) & 0x0F0F0F0Fu, d1, m1, b2, b3);
          store_vt8_conflict_free_vb(vtu32, b0, b1, b2, b3, vd0 + 16u + (uint32_t) w * 4u, vr_pair + 4u, vr_odd, vb);
        }
      } else {
#pragma unroll
        for (int w = 0; w < 4; w++) {
          store_vt8_conflict_free_vb(vtu32, pvf0[w].x, pvf0[w].y, pvf0[w].z, pvf0[w].w, vd0 + (uint32_t) w * 8u,
                                     vr_pair, vr_odd, vb);
          store_vt8_conflict_free_vb(vtu32, pvf1[w].x, pvf1[w].y, pvf1[w].z, pvf1[w].w, vd0 + (uint32_t) w * 8u,
                                     vr_pair + 4u, vr_odd, vb);
        }
      }
      if (kb_next < k_hi) fetch_v(kb_next, next_off);
    }
    __syncthreads();
    if (wave == 1u) {
      pb.r[0] = pb_s[lane][0], pb.r[1] = pb_s[lane][1], pb.r[2] = pb_s[lane][2], pb.r[3] = pb_s[lane][3];
      const uint32_t q = lane & 3u;
      alpha.v[0] = alpha_s[2u * q];
      alpha.v[1] = alpha_s[2u * q + 1u];
      alpha.v[2] = alpha_s[8u + 2u * q];
      alpha.v[3] = alpha_s[8u + 2u * q + 1u];
      rescale = rescale_s != 0u;
    }
    const uint32_t c0 = wave * 4u;
#pragma unroll
    for (int c = 0; c < 4; c++) {
      f8 x = o[c];
      if (rescale) x = scale_acc(x, alpha);
      o[c] = gl_mma(gl_load_a_lds(vt + (c0 + c) * kTile * kKeyLds, kKeyLds), pb, x);
    }
    cur_off = next_off;
    __syncthreads();
  }

  if (it.nc == 1u) {
    const Q4xX16 side = {it.x16, it.overflow, heads * kHead, it.x16_row};
    const uint32_t g = lane >> 2, q = lane & 3u;
    const uint32_t hs[4] = {2u * q, 2u * q + 1u, 8u + 2u * q, 8u + 2u * q + 1u};
    if (wave == 0u && g == 0u) {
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
#pragma unroll
    for (int c = 0; c < 4; c++) {
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int e = attn_g16::head_slot(j);
        const uint32_t oh = kvh * kTile + hs[e];
        const uint32_t dim = (wave * 4u + (uint32_t) c) * kTile + (uint32_t) gl_acc_row(j);
        const uint32_t hi = oh * kHead + dim;
        const float val = lv[e] > 0.0f ? o[c][j] / lv[e] : 0.0f;
        const float out_v = val * (gate_span == 1u ? sigmoid(it.gate[hi]) : gh[e]);
        if (it.out) it.out[hi] = out_v;
        if (it.x16) x16_side_rc(side, 0u, hi, out_v);
      }
    }
    return;
  }
  const uint32_t cb = (uint32_t) gl_readfirstlane((int) it.chunk_base);
  const uint32_t nch = (uint32_t) gl_readfirstlane((int) it.nc);
  const uint64_t cslot = (uint64_t) cb * kv_heads + (uint64_t) kvh * nch + (chunk - it.c_first);
  const uint32_t g = lane >> 2, q = lane & 3u;
  const uint32_t hs[4] = {2u * q, 2u * q + 1u, 8u + 2u * q, 8u + 2u * q + 1u};
  if (wave == 0u && g == 0u) {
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
}
#else
}  // namespace attn_mg16
#include "attn_mg16_one.h"
namespace attn_mg16 {
#endif

template <uint32_t N, Fmt FMT, bool SWA>
__global__ __launch_bounds__(kOneThreads) void fa_mg16_one_kernel(MgOneBatch<N> b, uint32_t heads, uint32_t kv_heads,
                                                         uint32_t window, uint32_t ring_slots, uint32_t page_shift,
                                                         uint32_t gate_span, float scale, float* ml, float* po) {
  fa_mg16_one_body<FMT, SWA>(b.t[blockIdx.z], heads, kv_heads, window, ring_slots, page_shift, gate_span, scale, ml,
                             po);
}

template <Fmt FMT, bool SWA>
__global__ __launch_bounds__(kOneThreads) void fa_mg16_one_ctrl_kernel(AttnMg16Ctrl ctrl, uint32_t heads, uint32_t kv_heads,
                                                              uint32_t window, uint32_t ring_slots, uint32_t page_shift,
                                                              uint32_t gate_span, float scale, float* ml, float* po) {
  const uint32_t r = blockIdx.z;
  const uint32_t off = ctrl.off[r];
  const uint32_t pos = (uint32_t) ctrl.pos0[r];
  const uint32_t lo = (SWA && pos + 1u > window) ? (pos + 1u - window) : 0u;
  const uint32_t c0 = chunk_of_pos(lo, SWA), c1 = chunk_of_pos(pos, SWA), nc = c1 - c0 + 1u;
  const uint64_t qs = (uint64_t) heads * kHead;
  MgOne it{};
  it.q = ctrl.q + (uint64_t) off * qs;
  it.kc = SWA ? (ctrl.swa_k_slab[r] + (uint64_t) ctrl.layer_idx * ctrl.swa_layer_bytes[r])
              : (const uint8_t*) ctrl.global_kc;
  it.vc = SWA ? (ctrl.swa_v_slab[r] + (uint64_t) ctrl.layer_idx * ctrl.swa_layer_bytes[r])
              : (const uint8_t*) ctrl.global_vc;
  it.pages = SWA ? nullptr : ctrl.pages[r];
  it.gate = ctrl.gate + (uint64_t) off * (qs / gate_span);
  it.out = ctrl.out ? ctrl.out + (uint64_t) off * qs : nullptr;
  it.x16 = ctrl.x16, it.overflow = ctrl.overflow;
  it.pos = pos, it.c_first = c0, it.n_ch = nc, it.chunk_base = off * ctrl.max_ch, it.nc = nc, it.x16_row = off;
  fa_mg16_one_body<FMT, SWA>(it, heads, kv_heads, window, ring_slots, page_shift, gate_span, scale, ml, po);
}

// Unified double-buffered NW-wave (NW = 8 for nt <= 8, NW = 16 for nt = 9..16) workgroup kernel:
// 1 __syncthreads() per 16 keys (ks[2], vt[2] double-buffered: 20.5 KB LDS), DRAM prefetch overlapped with WMMA compute,
// coalesced 4-lanes/key Q4_1 K/V loader, page-hoisted global offsets, and separate unmasked all-whole fast loop.
struct MgTask {
  const float* q;
  const uint8_t *kc, *vc;
  const int32_t* pages;
  const float* gate;
  float* out;
  void* x16;
  int32_t* overflow;
  uint32_t nt, pos0, c_first, n_ch, x16_row, pad;
  uint32_t chunk_base[kGrpMax];
};

template <uint32_t N>
struct MgTaskBatch {
  MgTask g[N];
};

template <uint32_t NW, Fmt FMT, bool SWA>
__device__ __attribute__((always_inline)) inline void fa_mg16_grp_body(
    const MgTask& gr, uint32_t my_chunk_base, uint32_t heads, uint32_t kv_heads, uint32_t window, uint32_t ring_slots,
    uint32_t page_shift, uint32_t gate_span, float scale, float* ml, float* po) {
  if (blockIdx.y >= gr.n_ch) return;
  // Longest-chunk-first (LPT) scheduling: large 4K/8K chunks run first and 128-key chunks fill tail waves.
  const uint32_t chunk = gr.c_first + (gr.n_ch - 1u - blockIdx.y), kvh = blockIdx.x;
  const uint32_t wave = (uint32_t) gl_readfirstlane((int) (threadIdx.x >> 5));
  const uint32_t lane = threadIdx.x & 31u, hf = lane >> 4, hrow = lane & 15u;
  const uint32_t tid = threadIdx.x;

  const uint32_t k0 = chunk_start(chunk, SWA), clen = chunk_len(chunk, SWA), k_end = k0 + clen;
  const uint32_t lo0 = (SWA && gr.pos0 + 1u > window) ? (gr.pos0 + 1u - window) : 0u;
  const uint32_t p_last = gr.pos0 + gr.nt - 1u;
  const uint32_t lo_last = (SWA && p_last + 1u > window) ? (p_last + 1u - window) : 0u;
  const uint32_t k_lo_blk = lo0 > k0 ? lo0 : k0;
  const uint32_t k_hi_blk = (p_last + 1u) < k_end ? (p_last + 1u) : k_end;
  if (k_lo_blk >= k_hi_blk) return;
  const uint32_t kb_start = k0 + ((k_lo_blk - k0) & ~(kStep - 1u));
  const bool all_whole = (lo_last <= k0) && (gr.pos0 + 1u >= k_end);

  const uint64_t row = row_bytes_of(kv_heads, FMT);
  const uint64_t kvh_off = kvh_off_of(kvh, FMT);
  const uint8_t *kc_h = gr.kc + kvh_off, *vc_h = gr.vc + kvh_off;
  scale *= 1.4426950408889634f;  // log2(e)

  alignas(32) __shared__ gl_f16 ks[2][kTile * kRowLds], vt[2][kHead * kKeyLds];
  gl_fb qa[kCols];
  const uint32_t p = gr.pos0 + wave;
  const uint32_t lo = (SWA && p + 1u > window) ? (p + 1u - window) : 0u;
  const uint32_t c0 = chunk_of_pos(lo, SWA), c1 = chunk_of_pos(p, SWA), nc = c1 - c0 + 1u;
  const bool active = (wave < gr.nt) && (chunk >= c0) && (chunk <= c1);
  const uint32_t t_lo = lo > k0 ? lo : k0;
  const uint32_t t_hi = (p + 1u) < k_end ? (p + 1u) : k_end;
  if (active) load_q16(gr.q + (uint64_t) wave * heads * kHead, kvh, hrow, qa);

  const uint32_t page_mask = gr.pages ? ((1u << page_shift) - 1u) : 0u;
  const uint64_t step_bytes = (uint64_t) kStep * row;
  auto global_off = [&](uint32_t kb) -> uint64_t { return phys_row(kb, 0u, gr.pages, page_shift) * row; };

  SoftmaxState sm{};
  f8 o[kCols] = {};
  uint64_t cur_off = SWA ? 0ull : global_off(kb_start);

  if constexpr (FMT == Fmt::Q4_1) {
    constexpr uint32_t kHalfW = NW / 2u;
    const bool is_k = (wave < kHalfW);
    const uint32_t w = is_k ? wave : (wave - kHalfW);
    const uint32_t vb = lane & 3u;
    const uint32_t r_idx = (w & 1u) * 8u + (lane >> 2);
    const uint32_t r_pair = r_idx >> 1;
    const bool r_odd = (r_idx & 1u) != 0u;
    const uint32_t sub = w >> 1;
    const uint32_t q_off = 4u + (sub & 1u) * 8u;
    const uint32_t boff = vb * QTYPE_Q4_1_BYTES;
    const uint8_t* src_h = is_k ? kc_h : vc_h;
    const uint64_t r_row_off = (uint64_t) r_idx * row + boff;
    auto ring_step = [&](uint32_t r) -> uint32_t {
      r += kStep;
      return r >= ring_slots ? (r - ring_slots) : r;
    };

    struct RawQ41 { uint32_t dm, q0, q1; };
    auto fetch_q41 = [&](uint32_t kb, uint64_t g_off, uint32_t r_ring, bool whole) -> RawQ41 {
      const uint32_t pk = kb + r_idx;
      if (whole || (pk >= k_lo_blk && pk < k_hi_blk)) {
        const uint8_t* ptr = src_h + (SWA ? ((uint64_t) r_ring * row + boff) : (g_off + r_row_off));
        return {*(const uint32_t*) ptr, *(const uint32_t*) (ptr + q_off), *(const uint32_t*) (ptr + q_off + 4u)};
      }
      return {0u, 0u, 0u};
    };
    auto store_q41 = [&](const RawQ41& raw, uint32_t buf) {
      const uint32_t d2 = gl_f16_splat((uint16_t) (raw.dm & 0xFFFFu));
      const uint32_t m2 = gl_f16_splat((uint16_t) (raw.dm >> 16));
      uint32_t* vtu32 = (uint32_t*) vt[buf];
      if constexpr (NW == 8u) {
        uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
        gl_q4_1_dequant4_u32(raw.q0 & 0x0F0F0F0Fu, d2, m2, a0, a1);
        gl_q4_1_dequant4_u32(raw.q1 & 0x0F0F0F0Fu, d2, m2, a2, a3);
        gl_q4_1_dequant4_u32((raw.q0 >> 4) & 0x0F0F0F0Fu, d2, m2, b0, b1);
        gl_q4_1_dequant4_u32((raw.q1 >> 4) & 0x0F0F0F0Fu, d2, m2, b2, b3);
        const uint32_t d_lo = vb * 32u + sub * 8u;
        const uint32_t d_hi = d_lo + 16u;
        if (is_k) {
          *(uint4*) (ks[buf] + r_idx * kRowLds + d_lo) = make_uint4(a0, a1, a2, a3);
          *(uint4*) (ks[buf] + r_idx * kRowLds + d_hi) = make_uint4(b0, b1, b2, b3);
        } else {
          store_vt8_conflict_free_vb(vtu32, a0, a1, a2, a3, d_lo, r_pair, r_odd, vb);
          store_vt8_conflict_free_vb(vtu32, b0, b1, b2, b3, d_hi, r_pair, r_odd, vb);
        }
      } else {
        const uint32_t n0 = (sub >= 2u ? (raw.q0 >> 4) : raw.q0) & 0x0F0F0F0Fu;
        const uint32_t n1 = (sub >= 2u ? (raw.q1 >> 4) : raw.q1) & 0x0F0F0F0Fu;
        uint32_t a0, a1, a2, a3;
        gl_q4_1_dequant4_u32(n0, d2, m2, a0, a1);
        gl_q4_1_dequant4_u32(n1, d2, m2, a2, a3);
        const uint32_t d_off = vb * 32u + sub * 8u;
        if (is_k)
          *(uint4*) (ks[buf] + r_idx * kRowLds + d_off) = make_uint4(a0, a1, a2, a3);
        else
          store_vt8_conflict_free_vb(vtu32, a0, a1, a2, a3, d_off, r_pair, r_odd, vb);
      }
    };

    if (all_whole) {
      uint32_t r_ring = SWA ? ((k0 + r_idx) % ring_slots) : 0u;
      RawQ41 raw = fetch_q41(k0, cur_off, r_ring, true);
      store_q41(raw, 0u);
      __syncthreads();
      uint32_t buf = 0u;
      for (uint32_t kb = k0; kb < k_end; kb += kStep) {
        const uint32_t kb_next = kb + kStep;
        const uint64_t next_off =
            SWA ? 0ull
                : (kb_next < k_end ? ((gr.pages && (kb_next & page_mask) == 0u) ? global_off(kb_next)
                                                                                 : cur_off + step_bytes)
                                   : 0ull);
        if (kb_next < k_end) {
          if constexpr (SWA) r_ring = ring_step(r_ring);
          raw = fetch_q41(kb_next, next_off, r_ring, true);
        }
        if (wave < gr.nt) {
          f8 s0 = {};
#pragma unroll
          for (int g = 0; g < kCols; g++) s0 = gl_mma(gl_load_a_lds(ks[buf] + g * kTile, kRowLds), qa[g], s0);
          Alpha alpha;
          const gl_fb pb = softmax_pack16(s0, 0u, kStep, hf, scale, sm, alpha);
          pv_accum16(vt[buf], pb, alpha, o);
        }
        if (kb_next < k_end) {
          store_q41(raw, buf ^ 1u);
          __syncthreads();
        }
        buf ^= 1u;
        cur_off = next_off;
      }
    } else {
      uint32_t r_ring = SWA ? ((kb_start + r_idx) % ring_slots) : 0u;
      RawQ41 raw = fetch_q41(kb_start, cur_off, r_ring, false);
      store_q41(raw, 0u);
      __syncthreads();
      uint32_t buf = 0u;
      for (uint32_t kb = kb_start; kb < k_hi_blk; kb += kStep) {
        const uint32_t kb_next = kb + kStep;
        const uint64_t next_off =
            SWA ? 0ull
                : (kb_next < k_hi_blk ? ((gr.pages && (kb_next & page_mask) == 0u) ? global_off(kb_next)
                                                                                    : cur_off + step_bytes)
                                      : 0ull);
        if (kb_next < k_hi_blk) {
          if constexpr (SWA) r_ring = ring_step(r_ring);
          raw = fetch_q41(kb_next, next_off, r_ring, false);
        }
        if (active) {
          const uint32_t lo_m = t_lo > kb ? (t_lo - kb < kStep ? t_lo - kb : kStep) : 0u;
          const uint32_t hi_m = t_hi > kb ? (t_hi - kb < kStep ? t_hi - kb : kStep) : 0u;
          if (hi_m > lo_m) {
            f8 s0 = {};
#pragma unroll
            for (int g = 0; g < kCols; g++) s0 = gl_mma(gl_load_a_lds(ks[buf] + g * kTile, kRowLds), qa[g], s0);
            Alpha alpha;
            const gl_fb pb = softmax_pack16(s0, lo_m, hi_m, hf, scale, sm, alpha);
            pv_accum16_masked(vt[buf], pb, alpha, lo_m, hi_m, o);
          }
        }
        if (kb_next < k_hi_blk) {
          store_q41(raw, buf ^ 1u);
          __syncthreads();
        }
        buf ^= 1u;
        cur_off = next_off;
      }
    }
  } else {
    // Fmt::F16 double-buffered loader with incremental SWA ring wrap (caller ensures !SWA || ring_slots >= kStep)
    const uint32_t kr = tid >> 4, kd = (tid & 15u) * 8u;
    const uint32_t lt = (NW == 16u) ? (tid - 256u) : tid;
    const uint32_t vr = lt & 15u, vd = (lt >> 4) * 8u;
    auto ring_step = [&](uint32_t r) -> uint32_t {
      r += kStep;
      return r >= ring_slots ? (r - ring_slots) : r;
    };

    if constexpr (NW == 16u) {
      const bool is_k = (wave < 8u);
      const uint32_t my_r = is_k ? kr : vr;
      const uint32_t my_d2 = (is_k ? kd : vd) * 2u;
      const uint8_t* src_h = is_k ? kc_h : vc_h;
      const uint64_t my_row_off = SWA ? 0ull : ((uint64_t) my_r * row + my_d2);
      auto fetch_half = [&](uint32_t kb, uint64_t g_off, uint32_t r_ring, bool whole) -> uint4 {
        const uint32_t pkv = kb + my_r;
        if (whole || (pkv >= k_lo_blk && pkv < k_hi_blk)) {
          if constexpr (SWA) {
            return *(const uint4*) (src_h + (uint64_t) r_ring * row + my_d2);
          } else {
            return *(const uint4*) (src_h + g_off + my_row_off);
          }
        }
        return make_uint4(0u, 0u, 0u, 0u);
      };
      auto store_half = [&](uint4 kv_w, uint32_t buf) {
        if (is_k)
          *(uint4*) (ks[buf] + (tid >> 4) * kRowLds + (tid & 15u) * 8u) = kv_w;
        else
          store_vt8_conflict_free((uint32_t*) vt[buf], kv_w, ((tid - 256u) >> 4) * 8u, (tid - 256u) & 15u, hf);
      };
      if (all_whole) {
        uint32_t r_ring = SWA ? ((k0 + my_r) % ring_slots) : 0u;
        uint4 kv_w = fetch_half(k0, cur_off, r_ring, true);
        store_half(kv_w, 0u);
        __syncthreads();
        uint32_t buf = 0u;
        for (uint32_t kb = k0; kb < k_end; kb += kStep) {
          const uint32_t kb_next = kb + kStep;
          const uint64_t next_off =
              SWA ? 0ull
                  : (kb_next < k_end ? ((gr.pages && (kb_next & page_mask) == 0u) ? global_off(kb_next)
                                                                                   : cur_off + step_bytes)
                                     : 0ull);
          if (kb_next < k_end) {
            if constexpr (SWA) r_ring = ring_step(r_ring);
            kv_w = fetch_half(kb_next, next_off, r_ring, true);
          }
          if (wave < gr.nt) {
            f8 s0 = {};
#pragma unroll
            for (int g = 0; g < kCols; g++) s0 = gl_mma(gl_load_a_lds(ks[buf] + g * kTile, kRowLds), qa[g], s0);
            Alpha alpha;
            const gl_fb pb = softmax_pack16(s0, 0u, kStep, hf, scale, sm, alpha);
            pv_accum16(vt[buf], pb, alpha, o);
          }
          if (kb_next < k_end) {
            store_half(kv_w, buf ^ 1u);
            __syncthreads();
          }
          buf ^= 1u;
          cur_off = next_off;
        }
      } else {
        uint32_t r_ring = SWA ? ((kb_start + my_r) % ring_slots) : 0u;
        uint4 kv_w = fetch_half(kb_start, cur_off, r_ring, false);
        store_half(kv_w, 0u);
        __syncthreads();
        uint32_t buf = 0u;
        for (uint32_t kb = kb_start; kb < k_hi_blk; kb += kStep) {
          const uint32_t kb_next = kb + kStep;
          const uint64_t next_off =
              SWA ? 0ull
                  : (kb_next < k_hi_blk ? ((gr.pages && (kb_next & page_mask) == 0u) ? global_off(kb_next)
                                                                                      : cur_off + step_bytes)
                                        : 0ull);
          if (kb_next < k_hi_blk) {
            if constexpr (SWA) r_ring = ring_step(r_ring);
            kv_w = fetch_half(kb_next, next_off, r_ring, false);
          }
          if (active) {
            const uint32_t lo_m = t_lo > kb ? (t_lo - kb < kStep ? t_lo - kb : kStep) : 0u;
            const uint32_t hi_m = t_hi > kb ? (t_hi - kb < kStep ? t_hi - kb : kStep) : 0u;
            if (hi_m > lo_m) {
              f8 s0 = {};
#pragma unroll
              for (int g = 0; g < kCols; g++) s0 = gl_mma(gl_load_a_lds(ks[buf] + g * kTile, kRowLds), qa[g], s0);
              Alpha alpha;
              const gl_fb pb = softmax_pack16(s0, lo_m, hi_m, hf, scale, sm, alpha);
              pv_accum16_masked(vt[buf], pb, alpha, lo_m, hi_m, o);
            }
          }
          if (kb_next < k_hi_blk) {
            store_half(kv_w, buf ^ 1u);
            __syncthreads();
          }
          buf ^= 1u;
          cur_off = next_off;
        }
      }
    } else {
      struct KvPair { uint4 kw, vw; };
      const uint64_t k_row_off = SWA ? 0ull : ((uint64_t) kr * row + kd * 2u);
      const uint64_t v_row_off = SWA ? 0ull : ((uint64_t) vr * row + vd * 2u);
      auto fetch_kv = [&](uint32_t kb, uint64_t g_off, uint32_t rk, uint32_t rv, bool whole) -> KvPair {
        uint4 kw = make_uint4(0u, 0u, 0u, 0u), vw = make_uint4(0u, 0u, 0u, 0u);
        const uint32_t pk = kb + kr;
        if (whole || (pk >= k_lo_blk && pk < k_hi_blk))
          kw = *(const uint4*) (kc_h + (SWA ? ((uint64_t) rk * row + kd * 2u) : (g_off + k_row_off)));
        const uint32_t pv = kb + vr;
        if (whole || (pv >= k_lo_blk && pv < k_hi_blk))
          vw = *(const uint4*) (vc_h + (SWA ? ((uint64_t) rv * row + vd * 2u) : (g_off + v_row_off)));
        return {kw, vw};
      };
      if (all_whole) {
        uint32_t rk = SWA ? ((k0 + kr) % ring_slots) : 0u;
        uint32_t rv = SWA ? ((k0 + vr) % ring_slots) : 0u;
        KvPair kv = fetch_kv(k0, cur_off, rk, rv, true);
        *(uint4*) (ks[0] + kr * kRowLds + kd) = kv.kw;
        store_vt8_conflict_free((uint32_t*) vt[0], kv.vw, vd, vr, hf);
        __syncthreads();
        uint32_t buf = 0u;
        for (uint32_t kb = k0; kb < k_end; kb += kStep) {
          const uint32_t kb_next = kb + kStep;
          const uint64_t next_off =
              SWA ? 0ull
                  : (kb_next < k_end ? ((gr.pages && (kb_next & page_mask) == 0u) ? global_off(kb_next)
                                                                                   : cur_off + step_bytes)
                                     : 0ull);
          if (kb_next < k_end) {
            if constexpr (SWA) {
              rk = ring_step(rk);
              rv = ring_step(rv);
            }
            kv = fetch_kv(kb_next, next_off, rk, rv, true);
          }
          if (wave < gr.nt) {
            f8 s0 = {};
#pragma unroll
            for (int g = 0; g < kCols; g++) s0 = gl_mma(gl_load_a_lds(ks[buf] + g * kTile, kRowLds), qa[g], s0);
            Alpha alpha;
            const gl_fb pb = softmax_pack16(s0, 0u, kStep, hf, scale, sm, alpha);
            pv_accum16(vt[buf], pb, alpha, o);
          }
          if (kb_next < k_end) {
            *(uint4*) (ks[buf ^ 1u] + kr * kRowLds + kd) = kv.kw;
            store_vt8_conflict_free((uint32_t*) vt[buf ^ 1u], kv.vw, vd, vr, hf);
            __syncthreads();
          }
          buf ^= 1u;
          cur_off = next_off;
        }
      } else {
        uint32_t rk = SWA ? ((kb_start + kr) % ring_slots) : 0u;
        uint32_t rv = SWA ? ((kb_start + vr) % ring_slots) : 0u;
        KvPair kv = fetch_kv(kb_start, cur_off, rk, rv, false);
        *(uint4*) (ks[0] + kr * kRowLds + kd) = kv.kw;
        store_vt8_conflict_free((uint32_t*) vt[0], kv.vw, vd, vr, hf);
        __syncthreads();
        uint32_t buf = 0u;
        for (uint32_t kb = kb_start; kb < k_hi_blk; kb += kStep) {
          const uint32_t kb_next = kb + kStep;
          const uint64_t next_off =
              SWA ? 0ull
                  : (kb_next < k_hi_blk ? ((gr.pages && (kb_next & page_mask) == 0u) ? global_off(kb_next)
                                                                                      : cur_off + step_bytes)
                                        : 0ull);
          if (kb_next < k_hi_blk) {
            if constexpr (SWA) {
              rk = ring_step(rk);
              rv = ring_step(rv);
            }
            kv = fetch_kv(kb_next, next_off, rk, rv, false);
          }
          if (active) {
            const uint32_t lo_m = t_lo > kb ? (t_lo - kb < kStep ? t_lo - kb : kStep) : 0u;
            const uint32_t hi_m = t_hi > kb ? (t_hi - kb < kStep ? t_hi - kb : kStep) : 0u;
            if (hi_m > lo_m) {
              f8 s0 = {};
#pragma unroll
              for (int g = 0; g < kCols; g++) s0 = gl_mma(gl_load_a_lds(ks[buf] + g * kTile, kRowLds), qa[g], s0);
              Alpha alpha;
              const gl_fb pb = softmax_pack16(s0, lo_m, hi_m, hf, scale, sm, alpha);
              pv_accum16_masked(vt[buf], pb, alpha, lo_m, hi_m, o);
            }
          }
          if (kb_next < k_hi_blk) {
            *(uint4*) (ks[buf ^ 1u] + kr * kRowLds + kd) = kv.kw;
            store_vt8_conflict_free((uint32_t*) vt[buf ^ 1u], kv.vw, vd, vr, hf);
            __syncthreads();
          }
          buf ^= 1u;
          cur_off = next_off;
        }
      }
    }
  }
  if (!active) return;

  if (nc == 1u) {
    const uint64_t os_tok = (uint64_t) heads * kHead;
    const float* g_tok = gr.gate + (uint64_t) wave * (os_tok / gate_span);
    float* o_tok = gr.out ? gr.out + (uint64_t) wave * os_tok : nullptr;
    const Q4xX16 side = {gr.x16, gr.overflow, heads * kHead, gr.x16_row + wave};
#if !defined(__CUDACC__)
    const float lo_l = gl_other_half(sm.l);
    const float lv = hf ? lo_l : sm.l;
    const uint32_t oh = kvh * kTile + hrow;
    const float g_head = gate_span != 1u ? sigmoid(g_tok[oh]) : 0.0f;
#pragma unroll
    for (int c = 0; c < kCols; c++) {
      const uint32_t dbase = (uint32_t) c * kTile + hf;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const uint32_t dim = dbase + (uint32_t) j * 2u;
        const uint32_t hi = oh * kHead + dim;
        const float val = lv > 0.0f ? o[c][j] / lv : 0.0f;
        const float out_v = val * (gate_span == 1u ? sigmoid(g_tok[hi]) : g_head);
        if (o_tok) o_tok[hi] = out_v;
        if (gr.x16) x16_side_rc(side, 0u, hi, out_v);
      }
    }
#else
    const uint32_t q = lane & 3u;
    const uint32_t hs[4] = {2u * q, 2u * q + 1u, 8u + 2u * q, 8u + 2u * q + 1u};
    float gh[4];
#pragma unroll
    for (int e = 0; e < 4; e++) gh[e] = gate_span != 1u ? sigmoid(g_tok[kvh * kTile + hs[e]]) : 0.0f;
#pragma unroll
    for (int c = 0; c < kCols; c++) {
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int e = attn_g16::head_slot(j);
        const uint32_t oh = kvh * kTile + hs[e];
        const uint32_t dim = (uint32_t) c * kTile + (uint32_t) gl_acc_row(j);
        const uint32_t hi = oh * kHead + dim;
        const float lv = sm.l[e];
        const float val = lv > 0.0f ? o[c][j] / lv : 0.0f;
        const float out_v = val * (gate_span == 1u ? sigmoid(g_tok[hi]) : gh[e]);
        if (o_tok) o_tok[hi] = out_v;
        if (gr.x16) x16_side_rc(side, 0u, hi, out_v);
      }
    }
#endif
    return;
  }
  store_partial16(ml, po, kv_heads, kvh, hrow, hf, my_chunk_base, nc, chunk - c0, sm, o);
}

// On HIP, constraining 16-wave CTAs to 8 waves/SIMD drops VGPRs (F16 SWA 216 -> 191, Global Q4_1 215 -> 183; 0 spills,
// 2 CTAs/WGP = 2x occupancy). CUDA ignores amdgpu_waves_per_eu.
template <uint32_t NW, uint32_t N, Fmt FMT, bool SWA, int WPE = 0>
__global__ __launch_bounds__(NW * 32)
#if !defined(__CUDACC__)
__attribute__((amdgpu_waves_per_eu(WPE, WPE)))
#endif
void fa_mg16_kernel(MgTaskBatch<N> b, uint32_t heads, uint32_t kv_heads,
                    uint32_t window, uint32_t ring_slots, uint32_t page_shift,
                    uint32_t gate_span, float scale, float* ml, float* po) {
  const MgTask& gr = b.g[blockIdx.z];
  const uint32_t wave = (uint32_t) gl_readfirstlane((int) (threadIdx.x >> 5));
  fa_mg16_grp_body<NW, FMT, SWA>(gr, wave < kGrpMax ? gr.chunk_base[wave] : 0u, heads, kv_heads, window, ring_slots,
                                 page_shift, gate_span, scale, ml, po);
}

template <uint32_t NW, Fmt FMT, bool SWA, bool SPLIT2 = false>
__global__ __launch_bounds__(NW * 32) void fa_mg16_grp_ctrl_kernel(AttnMg16Ctrl ctrl, uint32_t heads, uint32_t kv_heads,
                                                                   uint32_t window, uint32_t ring_slots,
                                                                   uint32_t page_shift, uint32_t gate_span, float scale,
                                                                   float* ml, float* po) {
  const uint32_t r = SPLIT2 ? (blockIdx.z >> 1) : blockIdx.z;
  const uint32_t t_sub = SPLIT2 ? ((blockIdx.z & 1u) * NW) : 0u;
  const uint32_t len_r = ctrl.len[r];
  const uint32_t nt = SPLIT2 ? (len_r > t_sub ? (len_r - t_sub < NW ? (len_r - t_sub) : NW) : 0u) : len_r;
  const uint32_t off = ctrl.off[r] + t_sub;
  const uint32_t pos0 = (uint32_t) ctrl.pos0[r] + t_sub;
  const uint32_t lo0 = (SWA && pos0 + 1u > window) ? (pos0 + 1u - window) : 0u;
  const uint32_t grp_c0 = chunk_of_pos(lo0, SWA);
  const uint32_t span_ch = nt ? (chunk_of_pos(pos0 + nt - 1u, SWA) - grp_c0 + 1u) : 0u;
  if (blockIdx.y >= span_ch) return;
  const uint64_t qs = (uint64_t) heads * kHead;
  MgTask gr{};
  gr.q = ctrl.q + (uint64_t) off * qs;
  gr.kc = SWA ? (ctrl.swa_k_slab[r] + (uint64_t) ctrl.layer_idx * ctrl.swa_layer_bytes[r])
              : (const uint8_t*) ctrl.global_kc;
  gr.vc = SWA ? (ctrl.swa_v_slab[r] + (uint64_t) ctrl.layer_idx * ctrl.swa_layer_bytes[r])
              : (const uint8_t*) ctrl.global_vc;
  gr.pages = SWA ? nullptr : ctrl.pages[r];
  gr.gate = ctrl.gate + (uint64_t) off * (qs / gate_span);
  gr.out = ctrl.out ? ctrl.out + (uint64_t) off * qs : nullptr;
  gr.x16 = ctrl.x16, gr.overflow = ctrl.overflow;
  gr.nt = nt, gr.pos0 = pos0, gr.c_first = grp_c0, gr.n_ch = span_ch, gr.x16_row = off;
  const uint32_t wave = (uint32_t) gl_readfirstlane((int) (threadIdx.x >> 5));
  fa_mg16_grp_body<NW, FMT, SWA>(gr, (off + wave) * ctrl.max_ch, heads, kv_heads, window, ring_slots, page_shift,
                                 gate_span, scale, ml, po);
}

struct MgMergeItem {
  const float* gate;
  float* out;
  void* x16;
  int32_t* overflow;
  uint32_t chunk_base, nc, x16_row, pad;
};
template <uint32_t N>
struct MgMergeBatch {
  MgMergeItem t[N];
};

// Multi-dim LDS-cached split-K merge (4 CTAs of 128T per (kvh, tok) = 32 dims/CTA, 4 contiguous dims per 16-lane slot):
// computes exp2f(m_c - mx) ONCE per chunk strip in LDS (32x fewer exp2f & ml reads), accumulates in exact ascending
// c = 0..nc-1 order, and transposes through unioned LDS for coalesced float4 gate loads & out stores (0-ULP exact,
// 0 spills).
constexpr uint32_t kMergeSplitD = 4u;
constexpr uint32_t kMergeThreads = 128u;
template <uint32_t N>
__global__ __launch_bounds__(kMergeThreads) void fa_mg16_merge_kernel(MgMergeBatch<N> b, const float* __restrict__ ml,
                                                                      const float* __restrict__ po, uint32_t heads,
                                                                      uint32_t kv_heads, uint32_t gate_span) {
  constexpr uint32_t kSlots = kMergeThreads / 16u;       // 8
  constexpr uint32_t kDimsCta = kHead / kMergeSplitD;    // 32
  constexpr uint32_t kDps = kDimsCta / kSlots;           // 4
  constexpr uint32_t kStrip = 64u;
  alignas(16) __shared__ union {
    struct {
      float w[kStrip][16];
      float lw[kStrip][16];
      float mx[kSlots][16];
    } m;
    float out[16][kDimsCta + 4u];  // 2304 B <= 8704 B: coalesced float4 gate load & out store transpose
  } sh;
  __shared__ float sh_sum[16];

  const uint32_t kvh = blockIdx.x / kMergeSplitD, d_part = blockIdx.x % kMergeSplitD, ti = blockIdx.y;
  const uint32_t tid = threadIdx.x, slot = tid >> 4, hrow = tid & 15u;
  const MgMergeItem& it = b.t[ti];
  const uint32_t nc = it.nc;
  const uint64_t cslot0 = (uint64_t) it.chunk_base * kv_heads + (uint64_t) kvh * nc;
  const uint64_t po_step = (uint64_t) kHead * kTile;
  const float2* ml_g = (const float2*) ml + cslot0 * kTile;
  const float* po_g = po + cslot0 * po_step;

  float mx_loc = -INFINITY;
  for (uint32_t c = slot; c < nc; c += kSlots) mx_loc = fmaxf(mx_loc, ml_g[(uint64_t) c * kTile + hrow].x);
  sh.m.mx[slot][hrow] = mx_loc;
  __syncthreads();
  if (slot == 0u) {
    float mx = sh.m.mx[0][hrow];
#pragma unroll
    for (uint32_t s = 1u; s < kSlots; s++) mx = fmaxf(mx, sh.m.mx[s][hrow]);
    sh.m.mx[0][hrow] = mx;
    sh_sum[hrow] = 0.0f;
  }
  __syncthreads();
  const float mx = sh.m.mx[0][hrow];

  const uint32_t d_start = d_part * kDimsCta;
  const uint32_t d_base = d_start + slot * kDps;
  float acc[kDps] = {};
  const float* po_d = po_g + (uint64_t) d_base * kTile + hrow;

  for (uint32_t c0 = 0; c0 < nc; c0 += kStrip) {
    const uint32_t cnt = (nc - c0) < kStrip ? (nc - c0) : kStrip;
    for (uint32_t ci = slot; ci < cnt; ci += kSlots) {
      const float2 p = ml_g[(uint64_t) (c0 + ci) * kTile + hrow];
      const float w = (mx == -INFINITY || p.x == -INFINITY) ? 0.0f : gl_exp2f(p.x - mx);
      sh.m.w[ci][hrow] = w;
      sh.m.lw[ci][hrow] = p.y * w;
    }
    __syncthreads();
    if (slot == 0u) {
      float s = sh_sum[hrow];
      for (uint32_t ci = 0; ci < cnt; ci++) s += sh.m.lw[ci][hrow];
      sh_sum[hrow] = s;
    }
    for (uint32_t ci = 0; ci < cnt; ci++) {
      const float w = sh.m.w[ci][hrow];
      const float* pc = po_d + (uint64_t) (c0 + ci) * po_step;
#pragma unroll
      for (uint32_t k = 0; k < kDps; k++) acc[k] += pc[(uint64_t) k * kTile] * w;
    }
    __syncthreads();
  }

  const float sum = sh_sum[hrow];
  const bool fast_v4 = (gate_span == 1u) && (it.out != nullptr) && (it.x16 == nullptr) &&
                       (((uintptr_t) it.gate & 15u) == 0u) && (((uintptr_t) it.out & 15u) == 0u);
  if (fast_v4) {
#pragma unroll
    for (uint32_t k = 0; k < kDps; k++) sh.out[hrow][slot * kDps + k] = sum > 0.0f ? acc[k] / sum : 0.0f;
    __syncthreads();
    const uint32_t h = tid >> 3, d4 = tid & 7u;
    const uint64_t base_off = (uint64_t) (kvh * kTile + h) * kHead + d_start + d4 * 4u;
    const float4 gv = *(const float4*) (it.gate + base_off);
    const float4 vv = *(const float4*) &sh.out[h][d4 * 4u];
    *(float4*) (it.out + base_off) =
        make_float4(vv.x * sigmoid(gv.x), vv.y * sigmoid(gv.y), vv.z * sigmoid(gv.z), vv.w * sigmoid(gv.w));
  } else {
    const uint32_t oh = kvh * kTile + hrow;
    const float g_head = gate_span != 1u ? sigmoid(it.gate[oh]) : 0.0f;
    const Q4xX16 side = {it.x16, it.overflow, heads * kHead, it.x16_row};
#pragma unroll
    for (uint32_t k = 0; k < kDps; k++) {
      const uint32_t dim = d_base + k;
      const uint32_t hi = oh * kHead + dim;
      const float val = sum > 0.0f ? acc[k] / sum : 0.0f;
      const float out_v = val * (gate_span == 1u ? sigmoid(it.gate[hi]) : g_head);
      if (it.out) it.out[hi] = out_v;
      if (it.x16) x16_side_rc(side, 0u, hi, out_v);
    }
  }
}

template <bool SWA>
__global__ __launch_bounds__(32) void fa_mg16_merge_ctrl_kernel(AttnMg16Ctrl ctrl, const float* ml, const float* po,
                                                                uint32_t heads, uint32_t kv_heads, uint32_t window,
                                                                uint32_t gate_span) {
  const uint32_t kvh = blockIdx.x >> 7, dim = blockIdx.x & 127u, ti = blockIdx.y;
  const uint32_t r = ctrl.run_of[ti];
  const uint32_t pos = (uint32_t) ctrl.pos0[r] + (ti - ctrl.off[r]);
  const uint32_t lo = (SWA && pos + 1u > window) ? (pos + 1u - window) : 0u;
  const uint32_t nc = chunk_of_pos(pos, SWA) - chunk_of_pos(lo, SWA) + 1u;
  if (nc <= 1u) return;
  const uint32_t lane = threadIdx.x, hf = lane >> 4, hrow = lane & 15u;
  const float val = merge_wave16(ml, po, kv_heads, kvh, dim, ti * ctrl.max_ch, nc, hrow, hf);
  if (!hf) {
    const uint64_t qs = (uint64_t) heads * kHead;
    const float* gate = ctrl.gate + (uint64_t) ti * (qs / gate_span);
    float* out = ctrl.out ? ctrl.out + (uint64_t) ti * qs : nullptr;
    const uint32_t oh = kvh * kTile + hrow;
    const uint32_t hi = oh * kHead + dim;
    const float out_v = val * sigmoid(gate[gate_span == 1u ? hi : oh]);
    if (out) out[hi] = out_v;
    if (ctrl.x16) {
      const Q4xX16 side = {ctrl.x16, ctrl.overflow, heads * kHead, ti};
      x16_side_rc(side, 0u, hi, out_v);
    }
  }
}

template <uint32_t N, Fmt FMT, bool SWA>
inline bool launch_ones_t(const MgOne* items, uint32_t n, uint32_t max_ch, uint32_t heads, uint32_t kv_heads,
                          uint32_t window, uint32_t ring_slots, uint32_t psh, uint32_t gate_span, float scale,
                          float* ml, float* po, cudaStream_t stream) {
  MgOneBatch<N> b{};
  for (uint32_t i = 0; i < n; i++) b.t[i] = items[i];
  fa_mg16_one_kernel<N, FMT, SWA><<<dim3(kv_heads, max_ch, n), kOneThreads, 0, stream>>>(
      b, heads, kv_heads, window, ring_slots, psh, gate_span, scale, ml, po);
  return ok();
}

template <Fmt FMT, bool SWA>
inline bool launch_ones_fmt(const MgOne* items, uint32_t n, uint32_t max_ch, uint32_t heads, uint32_t kv_heads,
                            uint32_t window, uint32_t ring_slots, uint32_t psh, uint32_t gate_span, float scale,
                            float* ml, float* po, cudaStream_t stream) {
  return n <= 8 ? launch_ones_t<8, FMT, SWA>(items, n, max_ch, heads, kv_heads, window, ring_slots, psh, gate_span,
                                             scale, ml, po, stream)
                : launch_ones_t<kOneBatch, FMT, SWA>(items, n, max_ch, heads, kv_heads, window, ring_slots, psh,
                                                     gate_span, scale, ml, po, stream);
}

inline bool launch_ones(Fmt fmt, bool swa, const MgOne* items, uint32_t n, uint32_t max_ch, uint32_t heads,
                        uint32_t kv_heads, uint32_t window, uint32_t ring_slots, uint32_t psh, uint32_t gate_span,
                        float scale, float* ml, float* po, cudaStream_t stream) {
  if (swa) {
    if (fmt == Fmt::F16)
      return launch_ones_fmt<Fmt::F16, true>(items, n, max_ch, heads, kv_heads, window, ring_slots, psh, gate_span,
                                             scale, ml, po, stream);
    return launch_ones_fmt<Fmt::Q4_1, true>(items, n, max_ch, heads, kv_heads, window, ring_slots, psh, gate_span,
                                            scale, ml, po, stream);
  }
  if (fmt == Fmt::F16)
    return launch_ones_fmt<Fmt::F16, false>(items, n, max_ch, heads, kv_heads, window, ring_slots, psh, gate_span,
                                            scale, ml, po, stream);
  return launch_ones_fmt<Fmt::Q4_1, false>(items, n, max_ch, heads, kv_heads, window, ring_slots, psh, gate_span,
                                           scale, ml, po, stream);
}

template <uint32_t NW, uint32_t N, Fmt FMT, bool SWA>
inline bool launch_tasks_t(const MgTask* items, uint32_t n, uint32_t max_ch, uint32_t heads, uint32_t kv_heads,
                           uint32_t window, uint32_t ring_slots, uint32_t psh, uint32_t gate_span, float scale,
                           float* ml, float* po, cudaStream_t stream) {
  constexpr int kWpe = (NW == 16u) ? 8 : 0;
  MgTaskBatch<N> b{};
  for (uint32_t i = 0; i < n; i++) b.g[i] = items[i];
  fa_mg16_kernel<NW, N, FMT, SWA, kWpe><<<dim3(kv_heads, max_ch, n), NW * 32u, 0, stream>>>(
      b, heads, kv_heads, window, ring_slots, psh, gate_span, scale, ml, po);
  return ok();
}

template <Fmt FMT, bool SWA>
inline bool launch_tasks_fmt(const MgTask* items, uint32_t n, uint32_t max_ch, uint32_t max_nt, uint32_t heads,
                             uint32_t kv_heads, uint32_t window, uint32_t ring_slots, uint32_t psh, uint32_t gate_span,
                             float scale, float* ml, float* po, cudaStream_t stream) {
#if !defined(__CUDACC__)
  if (max_nt > 8u) {
    return n <= 8 ? launch_tasks_t<16u, 8, FMT, SWA>(items, n, max_ch, heads, kv_heads, window, ring_slots, psh,
                                                     gate_span, scale, ml, po, stream)
                  : launch_tasks_t<16u, kGrpBatch, FMT, SWA>(items, n, max_ch, heads, kv_heads, window, ring_slots, psh,
                                                             gate_span, scale, ml, po, stream);
  }
#else
  (void) max_nt;
#endif
  return n <= 8 ? launch_tasks_t<8u, 8, FMT, SWA>(items, n, max_ch, heads, kv_heads, window, ring_slots, psh, gate_span,
                                                  scale, ml, po, stream)
                : launch_tasks_t<8u, kGrpBatch, FMT, SWA>(items, n, max_ch, heads, kv_heads, window, ring_slots, psh,
                                                          gate_span, scale, ml, po, stream);
}

inline bool launch_tasks(Fmt fmt, bool swa, const MgTask* items, uint32_t n, uint32_t max_ch, uint32_t max_nt,
                         uint32_t heads, uint32_t kv_heads, uint32_t window, uint32_t ring_slots, uint32_t psh,
                         uint32_t gate_span, float scale, float* ml, float* po, cudaStream_t stream) {
  if (swa) {
    if (fmt == Fmt::F16)
      return launch_tasks_fmt<Fmt::F16, true>(items, n, max_ch, max_nt, heads, kv_heads, window, ring_slots, psh,
                                              gate_span, scale, ml, po, stream);
    return launch_tasks_fmt<Fmt::Q4_1, true>(items, n, max_ch, max_nt, heads, kv_heads, window, ring_slots, psh,
                                             gate_span, scale, ml, po, stream);
  }
  if (fmt == Fmt::F16)
    return launch_tasks_fmt<Fmt::F16, false>(items, n, max_ch, max_nt, heads, kv_heads, window, ring_slots, psh,
                                             gate_span, scale, ml, po, stream);
  return launch_tasks_fmt<Fmt::Q4_1, false>(items, n, max_ch, max_nt, heads, kv_heads, window, ring_slots, psh,
                                            gate_span, scale, ml, po, stream);
}

template <uint32_t N>
inline bool launch_merges(const MgMergeItem* items, uint32_t n, const float* ml, const float* po, uint32_t heads,
                          uint32_t kv_heads, uint32_t gate_span, cudaStream_t stream) {
  MgMergeBatch<N> b{};
  for (uint32_t i = 0; i < n; i++) b.t[i] = items[i];
  fa_mg16_merge_kernel<N><<<dim3(kv_heads * kMergeSplitD, n), kMergeThreads, 0, stream>>>(
      b, ml, po, heads, kv_heads, gate_span);
  return ok();
}

#if defined(__CUDACC__)
// --- CUDA High-Occupancy Prefill Path (16w/SM Q-in-SMEM + cp.async F16 / Q4_1 + STG.64 + Coalesced float4 Merge) ---
// Strict 0-ULP bit-exact to fa_mg16_one_kernel / fa_mg16_kernel / merge_wave16, STACK:0.

__device__ inline uint32_t mg16_to_smem(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }

__device__ inline uint64_t mg16_to_glob(const void* p) {
  uint64_t g;
  asm("cvta.to.global.u64 %0, %1;" : "=l"(g) : "l"(p));
  return g;
}

__device__ inline void mg16_cp_async_16_p(void* dst, const void* src, bool pred) {
  const int sz = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(mg16_to_smem(dst)), "l"(mg16_to_glob(src)), "r"(sz)
               : "memory");
}

__device__ inline void mg16_cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }

template <int N>
__device__ inline void mg16_cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

template <bool MASKED>
__device__ inline gl_fb mg16_softmax_pack16_cuda(f8 s0, uint32_t lo_m, uint32_t hi_m, float scale, SoftmaxState& st,
                                                    Alpha& alpha) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t g = lane >> 2, q = lane & 3u;
  if constexpr (MASKED) {
    if (lo_m || hi_m < kStep) {
      if (!(g >= lo_m && g < hi_m)) s0[0] = s0[1] = s0[4] = s0[5] = -INFINITY;
      if (!(g + 8u >= lo_m && g + 8u < hi_m)) s0[2] = s0[3] = s0[6] = s0[7] = -INFINITY;
    }
  }
  const float sa[4] = {s0[0], s0[1], s0[4], s0[5]};
  const float sb[4] = {s0[2], s0[3], s0[6], s0[7]};
  float pa[4], pb_v[4];
#pragma unroll
  for (int e = 0; e < 4; e++) {
    float mx = fmaxf(sa[e], sb[e]);
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 8));
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 16));
    mx *= scale;
    const float mn = fmaxf(st.m[e], mx);
    const bool none = (mn == -INFINITY);
    alpha.v[e] = (none || (!isinf(mn) && st.m[e] == mn)) ? 1.0f : gl_exp2f(st.m[e] - mn);
    pa[e] = none ? 0.0f : gl_exp2f(fmaf(sa[e], scale, -mn));
    pb_v[e] = none ? 0.0f : gl_exp2f(fmaf(sb[e], scale, -mn));
    float sum = pa[e] + pb_v[e];
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 4);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 8);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 16);
    st.l[e] = st.l[e] * alpha.v[e] + sum;
    st.m[e] = mn;
  }
  const uint32_t u_lo = gl_cvt_pkrtz_u32(pa[0], pa[1]);
  const uint32_t u_hi = gl_cvt_pkrtz_u32(pb_v[0], pb_v[1]);
  const uint32_t v_lo = gl_cvt_pkrtz_u32(pa[2], pa[3]);
  const uint32_t v_hi = gl_cvt_pkrtz_u32(pb_v[2], pb_v[3]);
  const uint32_t u0_o = __shfl_xor_sync(0xFFFFFFFFu, u_lo, 4);
  const uint32_t u1_o = __shfl_xor_sync(0xFFFFFFFFu, u_hi, 4);
  const uint32_t v0_o = __shfl_xor_sync(0xFFFFFFFFu, v_lo, 4);
  const uint32_t v1_o = __shfl_xor_sync(0xFFFFFFFFu, v_hi, 4);
  const bool odd = (g & 1u) != 0u;
  const uint32_t r0 = odd ? __byte_perm(u0_o, u_lo, 0x7632u) : __byte_perm(u_lo, u0_o, 0x5410u);
  const uint32_t r1 = odd ? __byte_perm(u1_o, u_hi, 0x7632u) : __byte_perm(u_hi, u1_o, 0x5410u);
  const uint32_t r2 = odd ? __byte_perm(v0_o, v_lo, 0x7632u) : __byte_perm(v_lo, v0_o, 0x5410u);
  const uint32_t r3 = odd ? __byte_perm(v1_o, v_hi, 0x7632u) : __byte_perm(v_hi, v1_o, 0x5410u);
  const uint32_t src = (q << 3) | ((g & 1u) << 2) | (g >> 1);
  gl_fb pb;
  pb.r[0] = __shfl_sync(0xFFFFFFFFu, r0, src);
  pb.r[1] = __shfl_sync(0xFFFFFFFFu, r1, src);
  pb.r[2] = __shfl_sync(0xFFFFFFFFu, r2, src);
  pb.r[3] = __shfl_sync(0xFFFFFFFFu, r3, src);
  return pb;
}

struct MgPrefillArgs {
  const float* q;
  const uint8_t* kc;
  const uint8_t* vc;
  const int32_t* pages;
  const float* gate;
  float* out;
  void* x16;
  int32_t* overflow;
  float* ml;
  float* po;
  uint32_t pos_base;
  uint32_t n_batch;
  uint32_t heads;
  uint32_t kv_heads;
  uint32_t window;
  uint32_t ring_slots;
  uint32_t page_shift;
  uint32_t gate_span;
  uint32_t max_ch;
  uint32_t x16_row0;
  float scale;
};

template <Fmt FMT, bool SWA>
__global__ __launch_bounds__(256, 2) void fa_mg16_prefill_cuda(MgPrefillArgs a) {
  const uint32_t kvh = blockIdx.x, chunk_rel = blockIdx.y, grp = blockIdx.z;
  const uint32_t local_pos0 = grp * 8u, pos0 = a.pos_base + local_pos0;
  const uint32_t nt = (a.n_batch - local_pos0 < 8u) ? (a.n_batch - local_pos0) : 8u;
  const uint32_t lo0 = (SWA && pos0 + 1u > a.window) ? (pos0 + 1u - a.window) : 0u;
  const uint32_t c_first = chunk_of_pos(lo0, SWA);
  const uint32_t p_last = pos0 + nt - 1u;
  const uint32_t c_last = chunk_of_pos(p_last, SWA);
  if (chunk_rel > c_last - c_first) return;
  const uint32_t chunk = c_first + chunk_rel;
  const uint32_t k0 = chunk_start(chunk, SWA), clen = chunk_len(chunk, SWA), k_end = k0 + clen;
  const uint32_t lo_last = (SWA && p_last + 1u > a.window) ? (p_last + 1u - a.window) : 0u;
  const uint32_t k_lo_blk = lo0 > k0 ? lo0 : k0;
  const uint32_t k_hi_blk = (p_last + 1u) < k_end ? (p_last + 1u) : k_end;
  if (k_lo_blk >= k_hi_blk) return;
  const uint32_t kb_start = k0 + ((k_lo_blk - k0) & ~(kStep - 1u));
  const bool all_whole = (lo_last <= k0) && (pos0 + 1u >= k_end);

  const uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31u, hf = lane >> 4;
  const uint64_t row = row_bytes_of(a.kv_heads, FMT);
  const uint64_t kvh_off = kvh_off_of(kvh, FMT);
  const uint8_t *kc_h = a.kc + kvh_off, *vc_h = a.vc + kvh_off;
  const float scale_l2 = a.scale * 1.4426950408889634f;

  alignas(32) __shared__ gl_f16 ks[kTile * kRowLds];
  alignas(32) __shared__ gl_f16 vt[kHead * kKeyLds];
  alignas(16) __shared__ uint32_t qa_s[8][kCols * 4 * 32];

  const uint32_t p = pos0 + wave;
  const uint32_t lo = (SWA && p + 1u > a.window) ? (p + 1u - a.window) : 0u;
  const uint32_t c0 = chunk_of_pos(lo, SWA), c1 = chunk_of_pos(p, SWA);
  const bool active = (wave < nt) && (chunk >= c0) && (chunk <= c1);
  if (active) {
    const uint32_t g_l = lane >> 2, q_l = lane & 3u;
    const float* q0 = a.q + (uint64_t) (local_pos0 + wave) * a.heads * kHead + (uint64_t) (kvh * kTile + g_l) * kHead +
                      2u * q_l;
    const float* q1 = q0 + 8u * kHead;
    uint32_t* qdst = qa_s[wave] + lane;
#pragma unroll
    for (int c = 0; c < kCols; c++) {
      const float2 a0 = *(const float2*) (q0 + c * kTile), a1 = *(const float2*) (q0 + c * kTile + 8);
      const float2 b0 = *(const float2*) (q1 + c * kTile), b1 = *(const float2*) (q1 + c * kTile + 8);
      qdst[(c * 4 + 0) * 32] = attn_g16::pack_f16_pair_rn(a0.x, a0.y);
      qdst[(c * 4 + 1) * 32] = attn_g16::pack_f16_pair_rn(a1.x, a1.y);
      qdst[(c * 4 + 2) * 32] = attn_g16::pack_f16_pair_rn(b0.x, b0.y);
      qdst[(c * 4 + 3) * 32] = attn_g16::pack_f16_pair_rn(b1.x, b1.y);
    }
  }

  SoftmaxState sm{};
  f8 o[kCols] = {};
  const uint32_t page_mask = (!SWA && a.pages) ? ((1u << a.page_shift) - 1u) : 0u;
  const uint64_t step_bytes = (uint64_t) kStep * row;
  auto global_off = [&](uint32_t kb) -> uint64_t { return phys_row(kb, 0u, a.pages, a.page_shift) * row; };

  if constexpr (FMT == Fmt::Q4_1) {
    const bool is_k = (wave < 4u);
    const uint32_t w = is_k ? wave : (wave - 4u);
    const uint32_t vb = lane & 3u;
    const uint32_t r_idx = (w & 1u) * 8u + (lane >> 2);
    const uint32_t r_pair = r_idx >> 1;
    const bool r_odd = (r_idx & 1u) != 0u;
    const uint32_t sub = w >> 1;
    const uint32_t q_off = 4u + (sub & 1u) * 8u;
    const uint32_t boff = vb * QTYPE_Q4_1_BYTES;
    const uint8_t* src_h = is_k ? kc_h : vc_h;
    const uint64_t r_row_off = (uint64_t) r_idx * row + boff;
    auto load_store_q41 = [&](uint32_t kb, uint64_t g_off, uint32_t r_ring, bool whole) {
      uint32_t dm = 0u, q0 = 0u, q1 = 0u;
      const uint32_t pk = kb + r_idx;
      if (whole || (pk >= k_lo_blk && pk < k_hi_blk)) {
        const uint8_t* ptr = src_h + (SWA ? (uint64_t) r_ring * row + boff : g_off + r_row_off);
        dm = *(const uint32_t*) ptr;
        q0 = *(const uint32_t*) (ptr + q_off);
        q1 = *(const uint32_t*) (ptr + q_off + 4u);
      }
      const uint32_t d2 = gl_f16_splat((uint16_t) (dm & 0xFFFFu));
      const uint32_t m2 = gl_f16_splat((uint16_t) (dm >> 16));
      uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
      gl_q4_1_dequant4_u32(q0 & 0x0F0F0F0Fu, d2, m2, a0, a1);
      gl_q4_1_dequant4_u32(q1 & 0x0F0F0F0Fu, d2, m2, a2, a3);
      gl_q4_1_dequant4_u32((q0 >> 4) & 0x0F0F0F0Fu, d2, m2, b0, b1);
      gl_q4_1_dequant4_u32((q1 >> 4) & 0x0F0F0F0Fu, d2, m2, b2, b3);
      const uint32_t d_lo = vb * 32u + sub * 8u, d_hi = d_lo + 16u;
      if (is_k) {
        *(uint4*) (ks + r_idx * kRowLds + d_lo) = make_uint4(a0, a1, a2, a3);
        *(uint4*) (ks + r_idx * kRowLds + d_hi) = make_uint4(b0, b1, b2, b3);
      } else {
        uint32_t* vtu32 = (uint32_t*) vt;
        store_vt8_conflict_free_vb(vtu32, a0, a1, a2, a3, d_lo, r_pair, r_odd, vb);
        store_vt8_conflict_free_vb(vtu32, b0, b1, b2, b3, d_hi, r_pair, r_odd, vb);
      }
    };
    if (all_whole) {
      uint64_t cur_off = SWA ? 0ull : global_off(k0);
      uint32_t r_ring = SWA ? ((k0 + r_idx) % a.ring_slots) : 0u;
      for (uint32_t kb = k0; kb < k_end; kb += kStep) {
        load_store_q41(kb, cur_off, r_ring, true);
        __syncthreads();
        if (wave < nt) {
          f8 s0 = {};
          const uint32_t* qsrc = qa_s[wave] + lane;
#pragma unroll
          for (int g = 0; g < kCols; g++) {
            gl_fb qg;
            qg.r[0] = qsrc[(g * 4 + 0) * 32];
            qg.r[1] = qsrc[(g * 4 + 1) * 32];
            qg.r[2] = qsrc[(g * 4 + 2) * 32];
            qg.r[3] = qsrc[(g * 4 + 3) * 32];
            s0 = gl_mma(gl_load_a_lds(ks + g * kTile, kRowLds), qg, s0);
          }
          Alpha alpha;
          const gl_fb pb = mg16_softmax_pack16_cuda<false>(s0, 0u, kStep, scale_l2, sm, alpha);
          pv_accum16(vt, pb, alpha, o);
        }
        const uint32_t kb_next = kb + kStep;
        if (kb_next < k_end) {
          if constexpr (SWA) {
            r_ring += kStep;
            if (r_ring >= a.ring_slots) r_ring -= a.ring_slots;
          } else {
            cur_off = (a.pages && (kb_next & page_mask) == 0u) ? global_off(kb_next) : (cur_off + step_bytes);
          }
          __syncthreads();
        }
      }
    } else {
      const uint32_t t_lo = lo > k0 ? lo : k0;
      const uint32_t t_hi = (p + 1u) < k_end ? (p + 1u) : k_end;
      uint64_t cur_off = SWA ? 0ull : global_off(kb_start);
      uint32_t r_ring = SWA ? ((kb_start + r_idx) % a.ring_slots) : 0u;
      for (uint32_t kb = kb_start; kb < k_hi_blk; kb += kStep) {
        load_store_q41(kb, cur_off, r_ring, false);
        __syncthreads();
        if (active) {
          const uint32_t lo_m = t_lo > kb ? (t_lo - kb < kStep ? t_lo - kb : kStep) : 0u;
          const uint32_t hi_m = t_hi > kb ? (t_hi - kb < kStep ? t_hi - kb : kStep) : 0u;
          if (hi_m > lo_m) {
            f8 s0 = {};
            const uint32_t* qsrc = qa_s[wave] + lane;
#pragma unroll
            for (int g = 0; g < kCols; g++) {
              gl_fb qg;
              qg.r[0] = qsrc[(g * 4 + 0) * 32];
              qg.r[1] = qsrc[(g * 4 + 1) * 32];
              qg.r[2] = qsrc[(g * 4 + 2) * 32];
              qg.r[3] = qsrc[(g * 4 + 3) * 32];
              s0 = gl_mma(gl_load_a_lds(ks + g * kTile, kRowLds), qg, s0);
            }
            Alpha alpha;
            const gl_fb pb = mg16_softmax_pack16_cuda<true>(s0, lo_m, hi_m, scale_l2, sm, alpha);
            pv_accum16_masked(vt, pb, alpha, lo_m, hi_m, o);
          }
        }
        const uint32_t kb_next = kb + kStep;
        if (kb_next < k_hi_blk) {
          if constexpr (SWA) {
            r_ring += kStep;
            if (r_ring >= a.ring_slots) r_ring -= a.ring_slots;
          } else {
            cur_off = (a.pages && (kb_next & page_mask) == 0u) ? global_off(kb_next) : (cur_off + step_bytes);
          }
          __syncthreads();
        }
      }
    }
  } else {
    // Fmt::F16: cp.async.cg for ks overlapped with uint4 load + conflict-free transpose for vt!
    const uint32_t kr = tid >> 4, kd = (tid & 15u) * 8u, vr = tid & 15u, vd = (tid >> 4) * 8u;
    const uint64_t k_row_off = (uint64_t) kr * row + kd * 2u;
    const uint64_t v_row_off = (uint64_t) vr * row + vd * 2u;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    if (all_whole) {
      uint64_t cur_off = SWA ? 0ull : global_off(k0);
      uint32_t rk = SWA ? ((k0 + kr) % a.ring_slots) : 0u;
      uint32_t rv = SWA ? ((k0 + vr) % a.ring_slots) : 0u;
      for (uint32_t kb = k0; kb < k_end; kb += kStep) {
        const uint8_t* kp = kc_h + (SWA ? (uint64_t) rk * row + kd * 2u : cur_off + k_row_off);
        mg16_cp_async_16_p(ks + kr * kRowLds + kd, kp, true);
        mg16_cp_async_commit();
        const uint4 vw = *(const uint4*) (vc_h + (SWA ? (uint64_t) rv * row + vd * 2u : cur_off + v_row_off));
        store_vt8_conflict_free((uint32_t*) vt, vw, vd, vr, hf);
        mg16_cp_async_wait<0>();
        __syncthreads();
        if (wave < nt) {
          f8 s0 = {};
          const uint32_t* qsrc = qa_s[wave] + lane;
#pragma unroll
          for (int g = 0; g < kCols; g++) {
            gl_fb qg;
            qg.r[0] = qsrc[(g * 4 + 0) * 32];
            qg.r[1] = qsrc[(g * 4 + 1) * 32];
            qg.r[2] = qsrc[(g * 4 + 2) * 32];
            qg.r[3] = qsrc[(g * 4 + 3) * 32];
            s0 = gl_mma(gl_load_a_lds(ks + g * kTile, kRowLds), qg, s0);
          }
          Alpha alpha;
          const gl_fb pb = mg16_softmax_pack16_cuda<false>(s0, 0u, kStep, scale_l2, sm, alpha);
          pv_accum16(vt, pb, alpha, o);
        }
        const uint32_t kb_next = kb + kStep;
        if (kb_next < k_end) {
          if constexpr (SWA) {
            rk += kStep;
            if (rk >= a.ring_slots) rk -= a.ring_slots;
            rv += kStep;
            if (rv >= a.ring_slots) rv -= a.ring_slots;
          } else {
            cur_off = (a.pages && (kb_next & page_mask) == 0u) ? global_off(kb_next) : (cur_off + step_bytes);
          }
          __syncthreads();
        }
      }
    } else {
      const uint32_t t_lo = lo > k0 ? lo : k0;
      const uint32_t t_hi = (p + 1u) < k_end ? (p + 1u) : k_end;
      uint64_t cur_off = SWA ? 0ull : global_off(kb_start);
      uint32_t rk = SWA ? ((kb_start + kr) % a.ring_slots) : 0u;
      uint32_t rv = SWA ? ((kb_start + vr) % a.ring_slots) : 0u;
      for (uint32_t kb = kb_start; kb < k_hi_blk; kb += kStep) {
        const uint32_t pk = kb + kr, pv = kb + vr;
        const bool ok_k = pk >= k_lo_blk && pk < k_hi_blk;
        const uint8_t* kp = ok_k ? (kc_h + (SWA ? (uint64_t) rk * row + kd * 2u : cur_off + k_row_off)) : kc_h;
        mg16_cp_async_16_p(ks + kr * kRowLds + kd, kp, ok_k);
        mg16_cp_async_commit();
        const uint4 vw = (pv >= k_lo_blk && pv < k_hi_blk)
                             ? *(const uint4*) (vc_h + (SWA ? (uint64_t) rv * row + vd * 2u : cur_off + v_row_off))
                             : zero4;
        store_vt8_conflict_free((uint32_t*) vt, vw, vd, vr, hf);
        mg16_cp_async_wait<0>();
        __syncthreads();
        if (active) {
          const uint32_t lo_m = t_lo > kb ? (t_lo - kb < kStep ? t_lo - kb : kStep) : 0u;
          const uint32_t hi_m = t_hi > kb ? (t_hi - kb < kStep ? t_hi - kb : kStep) : 0u;
          if (hi_m > lo_m) {
            f8 s0 = {};
            const uint32_t* qsrc = qa_s[wave] + lane;
#pragma unroll
            for (int g = 0; g < kCols; g++) {
              gl_fb qg;
              qg.r[0] = qsrc[(g * 4 + 0) * 32];
              qg.r[1] = qsrc[(g * 4 + 1) * 32];
              qg.r[2] = qsrc[(g * 4 + 2) * 32];
              qg.r[3] = qsrc[(g * 4 + 3) * 32];
              s0 = gl_mma(gl_load_a_lds(ks + g * kTile, kRowLds), qg, s0);
            }
            Alpha alpha;
            const gl_fb pb = mg16_softmax_pack16_cuda<true>(s0, lo_m, hi_m, scale_l2, sm, alpha);
            pv_accum16_masked(vt, pb, alpha, lo_m, hi_m, o);
          }
        }
        const uint32_t kb_next = kb + kStep;
        if (kb_next < k_hi_blk) {
          if constexpr (SWA) {
            rk += kStep;
            if (rk >= a.ring_slots) rk -= a.ring_slots;
            rv += kStep;
            if (rv >= a.ring_slots) rv -= a.ring_slots;
          } else {
            cur_off = (a.pages && (kb_next & page_mask) == 0u) ? global_off(kb_next) : (cur_off + step_bytes);
          }
          __syncthreads();
        }
      }
    }
  }

  // Recompute epilogue indices from blockIdx + constant args so zero epilogue state stays live across the K-loop.
  const uint32_t kvh_e = blockIdx.x, grp_e = blockIdx.z;
  const uint32_t lp0_e = grp_e * 8u, p0_e = a.pos_base + lp0_e;
  const uint32_t nt_e = (a.n_batch - lp0_e < 8u) ? (a.n_batch - lp0_e) : 8u;
  const uint32_t lo0_e = (SWA && p0_e + 1u > a.window) ? (p0_e + 1u - a.window) : 0u;
  const uint32_t chunk_e = chunk_of_pos(lo0_e, SWA) + blockIdx.y;
  const uint32_t p_e = p0_e + wave;
  const uint32_t lo_e = (SWA && p_e + 1u > a.window) ? (p_e + 1u - a.window) : 0u;
  const uint32_t c0_e = chunk_of_pos(lo_e, SWA), c1_e = chunk_of_pos(p_e, SWA);
  if (wave >= nt_e || chunk_e < c0_e || chunk_e > c1_e) return;
  const uint32_t nc = c1_e - c0_e + 1u;
  const uint32_t g_l = lane >> 2, q_l = lane & 3u;
  const uint32_t ti = lp0_e + wave;
  if (nc == 1u) {
    const uint64_t os_tok = (uint64_t) a.heads * kHead;
    const float* g_tok = a.gate + (uint64_t) ti * (os_tok / a.gate_span);
    float* o_tok = a.out ? a.out + (uint64_t) ti * os_tok : nullptr;
    const Q4xX16 side = {a.x16, a.overflow, a.heads * kHead, a.x16_row0 + ti};
    const uint32_t hs[4] = {2u * q_l, 2u * q_l + 1u, 8u + 2u * q_l, 8u + 2u * q_l + 1u};
    float gh[4];
#pragma unroll
    for (int e = 0; e < 4; e++) gh[e] = a.gate_span != 1u ? sigmoid(g_tok[kvh_e * kTile + hs[e]]) : 0.0f;
#pragma unroll
    for (int c = 0; c < kCols; c++) {
#pragma unroll
      for (int j = 0; j < 8; j++) {
        const int e = attn_g16::head_slot(j);
        const uint32_t oh = kvh_e * kTile + hs[e];
        const uint32_t dim = (uint32_t) c * kTile + (uint32_t) gl_acc_row(j);
        const uint32_t hi = oh * kHead + dim;
        const float lv = sm.l[e];
        const float val = lv > 0.0f ? o[c][j] / lv : 0.0f;
        const float out_v = val * (a.gate_span == 1u ? sigmoid(g_tok[hi]) : gh[e]);
        if (o_tok) o_tok[hi] = out_v;
        if (a.x16) x16_side_rc(side, 0u, hi, out_v);
      }
    }
    return;
  }

  const uint64_t cslot = (uint64_t) (ti * a.max_ch) * a.kv_heads + (uint64_t) kvh_e * nc + (chunk_e - c0_e);
  if (g_l == 0u) {
    float2* mlp = (float2*) a.ml + cslot * kTile;
    mlp[2u * q_l] = make_float2(sm.m[0], sm.l[0]);
    mlp[2u * q_l + 1u] = make_float2(sm.m[1], sm.l[1]);
    mlp[8u + 2u * q_l] = make_float2(sm.m[2], sm.l[2]);
    mlp[9u + 2u * q_l] = make_float2(sm.m[3], sm.l[3]);
  }
  float* base = a.po + cslot * ((uint64_t) kHead * kTile);
#pragma unroll
  for (int c = 0; c < kCols; c++) {
    const uint32_t d0 = (uint32_t) c * kTile + g_l, d1 = d0 + 8u;
    *(float2*) (base + d0 * kTile + 2u * q_l) = make_float2(o[c][0], o[c][1]);
    *(float2*) (base + d0 * kTile + 8u + 2u * q_l) = make_float2(o[c][4], o[c][5]);
    *(float2*) (base + d1 * kTile + 2u * q_l) = make_float2(o[c][2], o[c][3]);
    *(float2*) (base + d1 * kTile + 8u + 2u * q_l) = make_float2(o[c][6], o[c][7]);
  }
}

constexpr uint32_t kFastMergeMaxCh = 128u;

template <bool SWA>
__global__ __launch_bounds__(128) void fa_mg16_merge_prefill_cuda(MgPrefillArgs a) {
  const uint32_t kvh = blockIdx.x >> 1, d_blk = blockIdx.x & 1u, ti = blockIdx.y;
  const uint32_t p = a.pos_base + ti;
  const uint32_t lo = (SWA && p + 1u > a.window) ? (p + 1u - a.window) : 0u;
  const uint32_t nc = chunk_of_pos(p, SWA) - chunk_of_pos(lo, SWA) + 1u;
  if (nc <= 1u) return;

  __shared__ float sh_w[kFastMergeMaxCh][16];
  __shared__ float sh_inv[16];
  __shared__ float sh_out[16][68];

  const uint32_t tid = threadIdx.x;
  const uint64_t cslot0 = (uint64_t) (ti * a.max_ch) * a.kv_heads + (uint64_t) kvh * nc;
  const float2* ml_g = (const float2*) a.ml + cslot0 * kTile;
  const float* po_g = a.po + cslot0 * ((uint64_t) kHead * kTile);
  if (tid < 16u) {
    const uint32_t hrow = tid;
    float mx = -INFINITY;
    for (uint32_t c = 0; c < nc; c++) mx = fmaxf(mx, ml_g[(uint64_t) c * kTile + hrow].x);
    float sum = 0.0f;
    for (uint32_t c = 0; c < nc; c++) {
      const float2 pr = ml_g[(uint64_t) c * kTile + hrow];
      const float w = (mx == -INFINITY || pr.x == -INFINITY) ? 0.0f : gl_exp2f(pr.x - mx);
      sh_w[c][hrow] = w;
      sum += pr.y * w;
    }
    sh_inv[hrow] = sum;
  }
  __syncthreads();

  const uint32_t hrow = tid & 15u, d_grp = tid >> 4;
  const float sum_v = sh_inv[hrow];
  const uint32_t d_start = d_blk * 64u;
#pragma unroll
  for (uint32_t d0 = 0; d0 < 64u; d0 += 8u) {
    const uint32_t dim = d_start + d0 + d_grp;
    const float* po_d = po_g + (uint64_t) dim * kTile + hrow;
    float acc = 0.0f;
    uint32_t c = 0;
    for (; c + 4u <= nc; c += 4u) {
      const float v0 = po_d[(uint64_t) (c + 0) * (kHead * kTile)];
      const float v1 = po_d[(uint64_t) (c + 1) * (kHead * kTile)];
      const float v2 = po_d[(uint64_t) (c + 2) * (kHead * kTile)];
      const float v3 = po_d[(uint64_t) (c + 3) * (kHead * kTile)];
      acc += v0 * sh_w[c + 0][hrow];
      acc += v1 * sh_w[c + 1][hrow];
      acc += v2 * sh_w[c + 2][hrow];
      acc += v3 * sh_w[c + 3][hrow];
    }
    for (; c < nc; c++) acc += po_d[(uint64_t) c * (kHead * kTile)] * sh_w[c][hrow];
    sh_out[hrow][d0 + d_grp] = sum_v > 0.0f ? acc / sum_v : 0.0f;
  }
  __syncthreads();

  const uint64_t qs = (uint64_t) a.heads * kHead;
  const float* g_tok = a.gate + (uint64_t) ti * (qs / a.gate_span);
  float* o_tok = a.out ? a.out + (uint64_t) ti * qs : nullptr;
  const bool fast_v4 = (a.gate_span == 1u) && (o_tok != nullptr) && (a.x16 == nullptr) &&
                       (((uintptr_t) g_tok & 15u) == 0u) && (((uintptr_t) o_tok & 15u) == 0u);
  if (fast_v4) {
    const float* gb = g_tok + (uint64_t) kvh * kTile * kHead + d_start;
    float* ob = o_tok + (uint64_t) kvh * kTile * kHead + d_start;
#pragma unroll
    for (uint32_t k = 0; k < 2u; k++) {
      const uint32_t idx = tid + k * 128u;
      const uint32_t h = idx >> 4, d4 = idx & 15u;
      const float4 gv = *(const float4*) (gb + (uint64_t) h * kHead + d4 * 4u);
      const float4 vv = *(const float4*) &sh_out[h][d4 * 4u];
      *(float4*) (ob + (uint64_t) h * kHead + d4 * 4u) =
          make_float4(vv.x * sigmoid(gv.x), vv.y * sigmoid(gv.y), vv.z * sigmoid(gv.z), vv.w * sigmoid(gv.w));
    }
  } else {
    const Q4xX16 side = {a.x16, a.overflow, a.heads * kHead, a.x16_row0 + ti};
    for (uint32_t idx = tid; idx < 16u * 64u; idx += 128u) {
      const uint32_t h = idx >> 6, d_loc = idx & 63u;
      const uint32_t oh = kvh * kTile + h, dim = d_start + d_loc, hi = oh * kHead + dim;
      const float out_v = sh_out[h][d_loc] * sigmoid(g_tok[a.gate_span == 1u ? hi : oh]);
      if (o_tok) o_tok[hi] = out_v;
      if (a.x16) x16_side_rc(side, 0u, hi, out_v);
    }
  }
}

inline bool launch_prefill_cuda(Fmt fmt, bool swa, const MgPrefillArgs& a, uint32_t span_ch, cudaStream_t stream) {
  const uint32_t n_grp = (a.n_batch + 7u) / 8u;
  if (swa) {
    if (fmt == Fmt::F16)
      fa_mg16_prefill_cuda<Fmt::F16, true><<<dim3(a.kv_heads, span_ch, n_grp), 256, 0, stream>>>(a);
    else
      fa_mg16_prefill_cuda<Fmt::Q4_1, true><<<dim3(a.kv_heads, span_ch, n_grp), 256, 0, stream>>>(a);
  } else {
    if (fmt == Fmt::F16)
      fa_mg16_prefill_cuda<Fmt::F16, false><<<dim3(a.kv_heads, span_ch, n_grp), 256, 0, stream>>>(a);
    else
      fa_mg16_prefill_cuda<Fmt::Q4_1, false><<<dim3(a.kv_heads, span_ch, n_grp), 256, 0, stream>>>(a);
  }
  if (!ok()) return false;
  if (a.max_ch > 1u) {
    if (swa)
      fa_mg16_merge_prefill_cuda<true><<<dim3(a.kv_heads * 2u, a.n_batch), 128, 0, stream>>>(a);
    else
      fa_mg16_merge_prefill_cuda<false><<<dim3(a.kv_heads * 2u, a.n_batch), 128, 0, stream>>>(a);
    if (!ok()) return false;
  }
  return true;
}
#endif  // defined(__CUDACC__)

inline bool run_many(const AttnCoreDesc& d, const AttnStep* steps, uint32_t n_steps, float* scratch,
                     uint64_t scratch_avail, cudaStream_t stream) {
  if (!scratch || d.dk != kHead || d.dv != kHead || !d.kv_heads || d.heads % d.kv_heads ||
      d.heads / d.kv_heads != kTile || d.gate == ATTN_GATE_NONE ||
      (d.k_rows != ATTN_ROWS_F16 && d.k_rows != ATTN_ROWS_Q4_1))
    return false;
  const Fmt fmt = d.k_rows == ATTN_ROWS_F16 ? Fmt::F16 : Fmt::Q4_1;
  const bool swa = d.window != 0;
  const uint32_t span = d.gate == ATTN_GATE_HEAD ? d.dv : 1;
  const uint32_t psh = d.page_size ? (uint32_t) __builtin_ctz(d.page_size) : 0u;
  const uint64_t qs = (uint64_t) d.heads * kHead, os = qs, gs = qs / span;
  const uint64_t cap_chunks = (scratch_avail / sizeof(float)) / ((uint64_t) d.heads * (kHead + 2));
#if !defined(__CUDACC__)
  // Keep working po partials inside Strix Halo's 32 MB MALL (~31.9 MB at 1920 slots for H=32): SWA stays at its
  // 1152-slot (19.1 MB) scratch cap while Global @ 32K flushes 2 groups (240 CTAs = 6 exact waves on 20 WGPs).
  constexpr uint64_t kMallFlushChunks = 1920ull;
  const uint64_t flush_cap = cap_chunks > kMallFlushChunks ? kMallFlushChunks : cap_chunks;
#else
  const uint64_t flush_cap = cap_chunks;
#endif

  MgOne ones[kOneBatch];
  MgTask tasks[kGrpBatch];
  MgMergeItem merges[kMergeBatch];
  uint32_t n_one = 0, n_task = 0, n_mrg = 0, max_one_ch = 0, max_ch = 0, max_nt = 0;
  uint64_t used_chunks = 0;

  float* ml = scratch;
  float* po = scratch + cap_chunks * d.heads * 2;
  auto flush_ones = [&]() -> bool {
    if (!n_one) return true;
    if (!launch_ones(fmt, swa, ones, n_one, max_one_ch, d.heads, d.kv_heads, d.window, d.slots, psh, span, d.scaling,
                     ml, po, stream))
      return false;
    n_one = max_one_ch = 0;
    return true;
  };
  auto flush_tasks = [&]() -> bool {
    if (!n_task) return true;
    if (!launch_tasks(fmt, swa, tasks, n_task, max_ch, max_nt, d.heads, d.kv_heads, d.window, d.slots, psh, span,
                      d.scaling, ml, po, stream))
      return false;
    n_task = max_ch = max_nt = 0;
    return true;
  };
  auto flush = [&]() -> bool {
    if (!flush_ones() || !flush_tasks()) return false;
    if (n_mrg) {
      const bool rm =
          n_mrg <= 8 ? launch_merges<8>(merges, n_mrg, ml, po, d.heads, d.kv_heads, span, stream)
          : n_mrg <= 64 ? launch_merges<64>(merges, n_mrg, ml, po, d.heads, d.kv_heads, span, stream)
                        : launch_merges<kMergeBatch>(merges, n_mrg, ml, po, d.heads, d.kv_heads, span, stream);
      if (!rm) return false;
      n_mrg = 0;
    }
    used_chunks = 0;
    return true;
  };

  // On CUDA (sm_120), 16 warps/CTA (512 threads) caps registers at 128/thread and spills 128-152 B/thread inside
  // the inner KV loop; 8 warps/CTA (256 threads) runs spill-free with 2x CTA parallelism across 170 SMs (0-ULP exact).
#if defined(__CUDACC__)
  constexpr uint32_t kGrpStep = 8u;
#else
  constexpr uint32_t kGrpStep = kGrpMax;
#endif
  for (uint32_t s = 0; s < n_steps; s++) {
    const AttnStep& stp = steps[s];
    const AttnKeys& k = stp.keys;
#if defined(__CUDACC__)
    if (stp.n_tok >= 64u && (!swa || d.slots >= kStep)) {
      // Check max_nc over this step fits the fast L2-resident prefill + coalesced merge path (nc <= 128).
      uint32_t step_max_nc = 1u;
      for (uint32_t j = 0; j < stp.n_tok; j++) {
        const uint32_t p = stp.pos0 + j;
        const uint32_t lo = (swa && p + 1u > d.window) ? (p + 1u - d.window) : 0u;
        const uint32_t nc = chunk_of_pos(p, swa) - chunk_of_pos(lo, swa) + 1u;
        if (nc > step_max_nc) step_max_nc = nc;
      }
      if (step_max_nc <= kFastMergeMaxCh && cap_chunks >= (uint64_t) step_max_nc * 64ull) {
        if ((n_one || n_task || n_mrg) && !flush()) return false;
        for (uint32_t t0 = 0; t0 < stp.n_tok;) {
          const uint32_t rem = stp.n_tok - t0;
          uint32_t nb = rem < 256u ? rem : 256u;
          // Shrink nb until batch_max_ch * nb <= cap_chunks (staying a multiple of 8 when nb > 8).
          uint32_t batch_max_ch = 1u;
          for (;;) {
            batch_max_ch = 1u;
            for (uint32_t j = 0; j < nb; j++) {
              const uint32_t p = stp.pos0 + t0 + j;
              const uint32_t lo = (swa && p + 1u > d.window) ? (p + 1u - d.window) : 0u;
              const uint32_t nc = chunk_of_pos(p, swa) - chunk_of_pos(lo, swa) + 1u;
              if (nc > batch_max_ch) batch_max_ch = nc;
            }
            if ((uint64_t) nb * batch_max_ch <= cap_chunks) break;
            uint32_t fit = (uint32_t) (cap_chunks / batch_max_ch);
            if (fit > 8u) fit &= ~7u;
            if (!fit) return false;
            nb = fit < nb ? fit : (nb - 1u);
          }
          uint32_t span_ch = 1u;
          for (uint32_t g0 = 0; g0 < nb; g0 += 8u) {
            const uint32_t nt = nb - g0 < 8u ? nb - g0 : 8u;
            const uint32_t p0 = stp.pos0 + t0 + g0, pl = p0 + nt - 1u;
            const uint32_t lo0 = (swa && p0 + 1u > d.window) ? (p0 + 1u - d.window) : 0u;
            const uint32_t sc = chunk_of_pos(pl, swa) - chunk_of_pos(lo0, swa) + 1u;
            if (sc > span_ch) span_ch = sc;
          }
          if (span_ch > launches::kMaxGridY) return false;
          MgPrefillArgs a{};
          a.q = stp.q + (uint64_t) t0 * qs;
          a.kc = (const uint8_t*) k.k, a.vc = (const uint8_t*) k.v, a.pages = k.block_table;
          a.gate = stp.gate + (uint64_t) t0 * gs;
          a.out = stp.out ? stp.out + (uint64_t) t0 * os : nullptr;
          a.x16 = stp.x16, a.overflow = stp.overflow;
          a.ml = ml, a.po = po;
          a.pos_base = stp.pos0 + t0, a.n_batch = nb;
          a.heads = d.heads, a.kv_heads = d.kv_heads;
          a.window = d.window, a.ring_slots = d.slots, a.page_shift = psh;
          a.gate_span = span, a.max_ch = batch_max_ch, a.x16_row0 = stp.x16_row0 + t0;
          a.scale = d.scaling;
          if (!launch_prefill_cuda(fmt, swa, a, span_ch, stream)) return false;
          t0 += nb;
        }
        continue;
      }
    }
#endif
    for (uint32_t t0 = 0; t0 < stp.n_tok; t0 += kGrpStep) {
      const uint32_t nt = stp.n_tok - t0 < kGrpStep ? stp.n_tok - t0 : kGrpStep;
      uint32_t c0_arr[kGrpMax], nc_arr[kGrpMax];
      uint32_t grp_c0 = UINT32_MAX, grp_c1 = 0;
      uint64_t need_chunks = 0;
      uint32_t need_mrgs = 0;
      for (uint32_t j = 0; j < nt; j++) {
        const uint32_t p = stp.pos0 + t0 + j;
        const uint32_t lo = (swa && p + 1u > d.window) ? (p + 1u - d.window) : 0u;
        const uint32_t c0 = chunk_of_pos(lo, swa), c1 = chunk_of_pos(p, swa), nc = c1 - c0 + 1u;
        c0_arr[j] = c0, nc_arr[j] = nc;
        if (c0 < grp_c0) grp_c0 = c0;
        if (c1 > grp_c1) grp_c1 = c1;
        if (nc > 1u) need_chunks += nc, need_mrgs++;
      }
      const uint32_t span_ch = grp_c1 - grp_c0 + 1u;
      if (span_ch > launches::kMaxGridY) return false;

      auto emit_one = [&](uint32_t j) -> bool {
        const uint32_t nc = nc_arr[j], c0 = c0_arr[j];
        const bool fused1 = (nc == 1u);
        if (!fused1 && nc > cap_chunks) return false;
        if ((n_one || n_task || n_mrg) &&
            ((!fused1 && used_chunks + nc > cap_chunks) || (!fused1 && n_mrg == kMergeBatch))) {
          if (!flush()) return false;
        }
        const uint32_t cb = (uint32_t) used_chunks;
        if (!fused1) used_chunks += nc;
        if (n_one == kOneBatch && !flush_ones()) return false;
        MgOne it{};
        it.q = stp.q + (uint64_t) (t0 + j) * qs;
        it.kc = (const uint8_t*) k.k, it.vc = (const uint8_t*) k.v, it.pages = k.block_table;
        it.gate = stp.gate + (uint64_t) (t0 + j) * gs;
        it.out = stp.out ? stp.out + (uint64_t) (t0 + j) * os : nullptr;
        it.x16 = stp.x16, it.overflow = stp.overflow;
        it.pos = stp.pos0 + t0 + j, it.c_first = c0, it.n_ch = nc, it.chunk_base = cb, it.nc = nc;
        it.x16_row = stp.x16_row0 + t0 + j;
        ones[n_one++] = it;
        if (nc > max_one_ch) max_one_ch = nc;
        if (!fused1)
          merges[n_mrg++] = {stp.gate + (uint64_t) (t0 + j) * gs,
                             stp.out ? stp.out + (uint64_t) (t0 + j) * os : nullptr, stp.x16, stp.overflow, cb, nc,
                             stp.x16_row0 + t0 + j, 0u};
        return true;
      };

      if (nt == 1u || need_chunks > cap_chunks || (swa && d.slots < kStep)) {
        for (uint32_t j = 0; j < nt; j++)
          if (!emit_one(j)) return false;
        continue;
      }
      if ((n_one || n_task || n_mrg) && (used_chunks + need_chunks > flush_cap || n_mrg + need_mrgs > kMergeBatch)) {
        if (!flush()) return false;
      }
      if (n_task == kGrpBatch && !flush_tasks()) return false;
      MgTask tk{};
      tk.q = stp.q + (uint64_t) t0 * qs;
      tk.kc = (const uint8_t*) k.k, tk.vc = (const uint8_t*) k.v, tk.pages = k.block_table;
      tk.gate = stp.gate + (uint64_t) t0 * gs;
      tk.out = stp.out ? stp.out + (uint64_t) t0 * os : nullptr;
      tk.x16 = stp.x16, tk.overflow = stp.overflow;
      tk.nt = nt, tk.pos0 = stp.pos0 + t0, tk.c_first = grp_c0, tk.n_ch = span_ch, tk.x16_row = stp.x16_row0 + t0;
      for (uint32_t j = 0; j < nt; j++) {
        tk.chunk_base[j] = (uint32_t) used_chunks;
        if (nc_arr[j] > 1u) {
          used_chunks += nc_arr[j];
          merges[n_mrg++] = {stp.gate + (uint64_t) (t0 + j) * gs,
                             stp.out ? stp.out + (uint64_t) (t0 + j) * os : nullptr, stp.x16, stp.overflow,
                             tk.chunk_base[j], nc_arr[j], stp.x16_row0 + t0 + j, 0u};
        }
      }
      tasks[n_task++] = tk;
      if (span_ch > max_ch) max_ch = span_ch;
      if (nt > max_nt) max_nt = nt;
    }
  }
  return flush();
}

template <Fmt FMT, bool SWA>
inline bool launch_ctrl_t(const AttnMg16Ctrl& ctrl, uint32_t heads, uint32_t kv_heads, uint32_t window,
                          uint32_t ring_slots, uint32_t psh, uint32_t gate_span, float scale, float* ml, float* po,
                          cudaStream_t stream) {
  if (ctrl.max_len == 1u) {
    fa_mg16_one_ctrl_kernel<FMT, SWA><<<dim3(kv_heads, ctrl.max_ch, ctrl.n_runs), kOneThreads, 0, stream>>>(
        ctrl, heads, kv_heads, window, ring_slots, psh, gate_span, scale, ml, po);
  } else if (ctrl.max_len <= 8u) {
    fa_mg16_grp_ctrl_kernel<8u, FMT, SWA, false><<<dim3(kv_heads, ctrl.max_ch, ctrl.n_runs), 8u * 32u, 0, stream>>>(
        ctrl, heads, kv_heads, window, ring_slots, psh, gate_span, scale, ml, po);
  } else {
#if defined(__CUDACC__)
    fa_mg16_grp_ctrl_kernel<8u, FMT, SWA, true><<<dim3(kv_heads, ctrl.max_ch, ctrl.n_runs * 2u), 8u * 32u, 0, stream>>>(
        ctrl, heads, kv_heads, window, ring_slots, psh, gate_span, scale, ml, po);
#else
    fa_mg16_grp_ctrl_kernel<16u, FMT, SWA, false><<<dim3(kv_heads, ctrl.max_ch, ctrl.n_runs), 16u * 32u, 0, stream>>>(
        ctrl, heads, kv_heads, window, ring_slots, psh, gate_span, scale, ml, po);
#endif
  }
  if (!ok()) return false;
  if (ctrl.max_ch > 1u) {
    fa_mg16_merge_ctrl_kernel<SWA><<<dim3(kv_heads * kHead, ctrl.n_tok), 32, 0, stream>>>(
        ctrl, ml, po, heads, kv_heads, window, gate_span);
    if (!ok()) return false;
  }
  return true;
}

inline bool run_ctrl(const AttnCoreDesc& d, const AttnMg16Ctrl& ctrl, float* scratch, uint64_t scratch_avail,
                     cudaStream_t stream) {
  if (!scratch || d.dk != kHead || d.dv != kHead || !d.kv_heads || d.heads % d.kv_heads ||
      d.heads / d.kv_heads != kTile || d.gate == ATTN_GATE_NONE ||
      (d.k_rows != ATTN_ROWS_F16 && d.k_rows != ATTN_ROWS_Q4_1))
    return false;
  if (!ctrl.q || !ctrl.gate || (!ctrl.out && !ctrl.x16) || (ctrl.x16 && !ctrl.overflow) || !ctrl.pos0 || !ctrl.off ||
      !ctrl.len || !ctrl.run_of || !ctrl.n_runs || !ctrl.n_tok || !ctrl.max_len || ctrl.max_len > kGrpMax ||
      !ctrl.max_ch || ctrl.max_ch > launches::kMaxGridY)
    return false;
  const Fmt fmt = d.k_rows == ATTN_ROWS_F16 ? Fmt::F16 : Fmt::Q4_1;
  const bool swa = d.window != 0;
  if (swa) {
    if (!ctrl.swa_k_slab || !ctrl.swa_v_slab || !ctrl.swa_layer_bytes || (ctrl.max_len > 1u && d.slots < kStep))
      return false;
  } else if (!ctrl.global_kc || !ctrl.global_vc || (d.page_size && !ctrl.pages)) {
    return false;
  }
  const uint32_t span = d.gate == ATTN_GATE_HEAD ? d.dv : 1u;
  const uint32_t psh = d.page_size ? (uint32_t) __builtin_ctz(d.page_size) : 0u;
  const uint64_t cap_chunks = (scratch_avail / sizeof(float)) / ((uint64_t) d.heads * (kHead + 2));
  if ((uint64_t) ctrl.n_tok * (uint64_t) ctrl.max_ch > cap_chunks) return false;
  float* ml = scratch;
  float* po = scratch + cap_chunks * d.heads * 2;
  if (swa)
    return fmt == Fmt::F16
               ? launch_ctrl_t<Fmt::F16, true>(ctrl, d.heads, d.kv_heads, d.window, d.slots, psh, span, d.scaling, ml,
                                               po, stream)
               : launch_ctrl_t<Fmt::Q4_1, true>(ctrl, d.heads, d.kv_heads, d.window, d.slots, psh, span, d.scaling, ml,
                                                po, stream);
  return fmt == Fmt::F16
             ? launch_ctrl_t<Fmt::F16, false>(ctrl, d.heads, d.kv_heads, d.window, d.slots, psh, span, d.scaling, ml,
                                              po, stream)
             : launch_ctrl_t<Fmt::Q4_1, false>(ctrl, d.heads, d.kv_heads, d.window, d.slots, psh, span, d.scaling, ml,
                                               po, stream);
}

}  // namespace attn_mg16
