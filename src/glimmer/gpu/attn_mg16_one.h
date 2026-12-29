/* SPDX-License-Identifier: MIT */
// AMD's one-token attention for Muse (attn_core_mg16.h includes it past its chunks and items), a 16-key step a stage:
// the loader waves unpack step t's keys and t - 1's values from bursts fetched ahead, a wave takes step t - 1's q . k
// and softmax, another step t - 2's p . v. No stage waits on a key's trip from DRAM; each sum's order, so its bits, is
// the group kernel's.
#pragma once
#if defined(__HIP__) || defined(MAYA_USE_HIP)

namespace attn_mg16 {

constexpr uint32_t kOneLoaders = 4u;  // a lane: a quarter of a row's dims, 8 rows of K or V a wave
constexpr uint32_t kOneThreads = (kOneLoaders + 2u) * 32u;
constexpr uint32_t kOneQ41Steps = 4u, kOneF16Steps = 2u;  // a burst's steps: measured, deeper ones no faster
static_assert(kSmallChunk % (kOneQ41Steps * kStep) == 0 && kSmallChunk % (kOneF16Steps * kStep) == 0,
              "a burst stays in a page");

// LDS alone ordered: __syncthreads would also wait for the loaders' bursts in flight
__device__ inline void one_sync() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  gl_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

struct OneLds {
  gl_f16 k[2][kTile * kRowLds];  // a step's keys written while the last's are read
  gl_f16 v[2][kHead * kKeyLds];  // the values' loaders a stage behind the keys', so two serve here too
  uint32_t p[2][kTile * 8];
  float alpha[2][kTile], l[kTile];
};

// the chunk's keys the token sees, in whole steps from kb0
struct OneSpan {
  uint32_t lo, hi, kb0, steps;
};

template <Fmt FMT, bool SWA>
struct OneLoader {
  static constexpr uint32_t kSteps = FMT == Fmt::Q4_1 ? kOneQ41Steps : kOneF16Steps;
  static constexpr uint32_t kWords = FMT == Fmt::Q4_1 ? QTYPE_Q4_1_BYTES / 4u : 16u;
  static constexpr uint32_t kQuarter = kHead / 4u;
  struct Burst {
    uint32_t w[kSteps][kWords];
  };
  const uint8_t* src;
  const int32_t* pages;
  uint64_t row;
  uint32_t ring_slots, page_shift, vb, r;
  bool is_k;
  OneSpan sp;

  __device__ Burst fetch(uint32_t t) const {
    const uint32_t kb = sp.kb0 + t * kStep;
    const uint64_t base = SWA ? 0ull : phys_row(kb, 0u, pages, page_shift);
    Burst b;
#pragma unroll
    for (uint32_t s = 0; s < kSteps; s++) {
      const uint32_t off = s * kStep + r, key = kb + off;
      const bool seen = key >= sp.lo && key < sp.hi;
#pragma unroll
      for (uint32_t i = 0; i < kWords; i++) b.w[s][i] = 0u;
      if (seen) {
        const uint64_t row_idx = SWA ? phys_row(key, ring_slots, nullptr, 0u) : base + off;
        const uint32_t* p = (const uint32_t*) (src + row_idx * row);
#pragma unroll
        for (uint32_t i = 0; i < kWords; i++) b.w[s][i] = p[i];
      }
    }
    return b;
  }

  __device__ void put8(OneLds& m, uint32_t t, uint32_t d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) const {
    if (is_k)
      *(uint4*) (m.k[t & 1u] + r * kRowLds + d) = make_uint4(a0, a1, a2, a3);
    else
      store_vt8_conflict_free_vb((uint32_t*) m.v[t & 1u], a0, a1, a2, a3, d, r >> 1, (r & 1u) != 0u, vb);
  }

  __device__ void unpack(OneLds& m, uint32_t t, const uint32_t w[kWords]) const {
    const uint32_t d0 = vb * kQuarter;
    if constexpr (FMT == Fmt::Q4_1) {
      const uint32_t d2 = gl_f16_splat((uint16_t) (w[0] & 0xFFFFu)), m2 = gl_f16_splat((uint16_t) (w[0] >> 16));
#pragma unroll
      for (uint32_t hi = 0; hi < 2; hi++)
#pragma unroll
        for (uint32_t i = 0; i < 4; i += 2) {
          uint32_t a0, a1, a2, a3;
          gl_q4_1_dequant4_u32((w[1 + i] >> (4u * hi)) & 0x0F0F0F0Fu, d2, m2, a0, a1);
          gl_q4_1_dequant4_u32((w[2 + i] >> (4u * hi)) & 0x0F0F0F0Fu, d2, m2, a2, a3);
          put8(m, t, d0 + 16u * hi + 4u * i, a0, a1, a2, a3);
        }
    } else {
#pragma unroll
      for (uint32_t i = 0; i < 4; i++) put8(m, t, d0 + 8u * i, w[4 * i], w[4 * i + 1], w[4 * i + 2], w[4 * i + 3]);
    }
  }

  __device__ void run(OneLds& m) const {
    Burst cur = fetch(0u);
    if (!is_k) one_sync();
    for (uint32_t t = 0; t < sp.steps;) {
      Burst next = cur;
      if (t + kSteps < sp.steps) next = fetch(t + kSteps);
#pragma unroll
      for (uint32_t s = 0; s < kSteps; s++) {
        if (t < sp.steps) {
          unpack(m, t++, cur.w[s]);
          one_sync();
        }
      }
      cur = next;
    }
    if (is_k) one_sync();
  }
};

__device__ inline SoftmaxState one_scores(OneLds& m, const float* q, uint32_t kvh, OneSpan sp, float scale) {
  const uint32_t lane = threadIdx.x & 31u, hf = lane >> 4, hrow = lane & 15u;
  gl_fb qa[kCols];
  load_q16(q, kvh, hrow, qa);
  SoftmaxState sm{};
  one_sync();
  for (uint32_t t = 0; t < sp.steps; t++) {
    const uint32_t kb = sp.kb0 + t * kStep;
    f8 s0 = {};
#pragma unroll
    for (int g = 0; g < kCols; g++) s0 = gl_mma(gl_load_a_lds(m.k[t & 1u] + g * kTile, kRowLds), qa[g], s0);
    Alpha alpha;
    const gl_fb pb = softmax_pack16(s0, sp.lo > kb ? sp.lo - kb : 0u, sp.hi - kb < kStep ? sp.hi - kb : kStep, hf,
                                       scale, sm, alpha);
    if (!hf) {
      *(attn_g16::u32x8*) (m.p[t & 1u] + hrow * 8u) = gl_bit_cast<attn_g16::u32x8>(pb);
      m.alpha[t & 1u][hrow] = alpha.v;
      if (t + 1u == sp.steps) m.l[hrow] = sm.l;
    }
    one_sync();
  }
  return sm;
}

__device__ inline void one_values(OneLds& m, uint32_t steps, f8 o[kCols]) {
  const uint32_t hrow = threadIdx.x & 15u;
  one_sync();
  one_sync();
  for (uint32_t t = 0; t < steps; t++) {
    const gl_fb pb = gl_bit_cast<gl_fb>(*(const attn_g16::u32x8*) (m.p[t & 1u] + hrow * 8u));
    Alpha alpha;
    alpha.v = m.alpha[t & 1u][hrow];
    pv_accum16(m.v[t & 1u], pb, alpha, o);
    if (t + 1u < steps) one_sync();
  }
}

// a lone chunk's output, gated: the loaders' lanes, 8 a head
__device__ inline void one_store(const MgOne& it, const float (*val)[kHead], uint32_t heads, uint32_t kvh,
                                 uint32_t gate_span) {
  constexpr uint32_t kLanes = kOneLoaders * 32u / kTile;
  const uint32_t h = threadIdx.x / kLanes, oh = kvh * kTile + h;
  const Q4xX16 side = {it.x16, it.overflow, heads * kHead, it.x16_row};
  const float g_head = gate_span != 1u ? sigmoid(it.gate[oh]) : 0.0f;
#pragma unroll
  for (uint32_t i = 0; i < kHead / kLanes; i++) {
    const uint32_t d = i * kLanes + threadIdx.x % kLanes, hi = oh * kHead + d;
    const float out_v = val[h][d] * (gate_span == 1u ? sigmoid(it.gate[hi]) : g_head);
    if (it.out) it.out[hi] = out_v;
    x16_side_rc(side, 0u, hi, out_v);
  }
}

template <Fmt FMT, bool SWA>
__device__ gl_always_inline inline void fa_mg16_one_body(
    const MgOne& it, uint32_t heads, uint32_t kv_heads, uint32_t window, uint32_t ring_slots, uint32_t page_shift,
    uint32_t gate_span, float scale, float* ml, float* po) {
  if (blockIdx.y >= it.n_ch) return;
  const uint32_t chunk = it.c_first + (it.n_ch - 1u - blockIdx.y), kvh = blockIdx.x;
  const uint32_t k0 = chunk_start(chunk, SWA), k_end = k0 + chunk_len(chunk, SWA);
  const uint32_t lo = (SWA && it.pos + 1u > window) ? (it.pos + 1u - window) : 0u;
  OneSpan sp;
  sp.lo = lo > k0 ? lo : k0, sp.hi = it.pos + 1u < k_end ? it.pos + 1u : k_end;
  if (sp.lo >= sp.hi) return;
  sp.kb0 = k0 + ((sp.lo - k0) & ~(kStep - 1u)), sp.steps = (sp.hi - sp.kb0 + kStep - 1u) / kStep;

  alignas(32) __shared__ OneLds m;
  static_assert(sizeof m.k >= kTile * kHead * sizeof(float), "a lone chunk's values fit where its keys were");
  float(*val)[kHead] = (float(*)[kHead]) m.k;
  const uint32_t wave = (uint32_t) gl_readfirstlane((int) (threadIdx.x >> 5));
  const uint32_t lane = threadIdx.x & 31u, hf = lane >> 4, hrow = lane & 15u;
  const bool lone = it.nc == 1u;

  if (wave < kOneLoaders) {
    const bool is_k = wave < kOneLoaders / 2u;
    const uint32_t vb = lane & 3u, r = (wave & 1u) * 8u + (lane >> 2);
    const uint32_t vb_bytes = FMT == Fmt::Q4_1 ? QTYPE_Q4_1_BYTES : kHead / 4u * sizeof(gl_f16);
    const uint8_t* src = (is_k ? it.kc : it.vc) + kvh_off_of(kvh, FMT) + vb * vb_bytes;
    const OneLoader<FMT, SWA> load = {src, it.pages, row_bytes_of(kv_heads, FMT), ring_slots, page_shift, vb, r, is_k, sp};
    load.run(m);
    if (!lone) return;
    one_sync();
    one_store(it, val, heads, kvh, gate_span);
    return;
  }
  const uint64_t cslot = (uint64_t) it.chunk_base * kv_heads + (uint64_t) kvh * it.nc + (chunk - it.c_first);
  if (wave == kOneLoaders) {
    const SoftmaxState sm = one_scores(m, it.q, kvh, sp, scale * 1.4426950408889634f);  // log2(e)
    if (lone)
      one_sync();
    else if (!hf)
      ((float2*) ml)[cslot * kTile + hrow] = make_float2(sm.m, sm.l);
    return;
  }
  f8 o[kCols] = {};
  one_values(m, sp.steps, o);
  const float l = m.l[hrow];
  float* part = po + cslot * (kHead * kTile);
#pragma unroll
  for (int c = 0; c < kCols; c++)
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const uint32_t d = (uint32_t) c * kTile + 2u * (uint32_t) j + hf;
      if (lone)
        val[hrow][d] = l > 0.0f ? o[c][j] / l : 0.0f;
      else
        part[d * kTile + hrow] = o[c][j];
    }
  if (lone) one_sync();
}

}  // namespace attn_mg16
#endif  // AMD
