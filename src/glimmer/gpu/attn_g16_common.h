/* SPDX-License-Identifier: MIT */
// Shared GQA-16 HD=128 transposed-WMMA primitives for attn_core_dec16.h and attn_core_draft_g16.h:
// load_q16, softmax_pack16, pv_accum16, store_partial16, merge_wave16 (100% 0-ULP identical).
#pragma once
#include <cstdint>

#include "port.h"

namespace attn_g16 {

constexpr int kHead = 128;
constexpr int kTile = 16;
constexpr int kCols = kHead / kTile;  // 8
constexpr int kRowLds = kHead + 8;    // 136 f16s/key
constexpr int kKeyLds = kTile + 8;    // 24 f16s/dim
constexpr uint32_t kStep = kTile;     // 16 keys per WMMA step

typedef gl_f8 f8;
using u32x8 = gl_u32x8;

#if !defined(__CUDACC__)
struct SoftmaxState {
  float m = -INFINITY, l = 0.0f;
};
struct Alpha {
  float v;
};

// load one token's G query heads (1 <= G <= 16) into B-operand fragments qa[0..7]; rows >= G zeroed
__device__ inline void load_qg(const float* q_tok, uint32_t kvh, uint32_t g_heads, uint32_t hrow, gl_fb qa[kCols]) {
  if (hrow >= g_heads) {
#pragma unroll
    for (int g = 0; g < kCols; g++) qa[g] = {};
    return;
  }
  const float4* qr = (const float4*) (q_tok + (uint64_t) (kvh * g_heads + hrow) * kHead);
#pragma unroll
  for (int g = 0; g < kCols; g++) {
    const float4 x0 = qr[g * 4 + 0], x1 = qr[g * 4 + 1], x2 = qr[g * 4 + 2], x3 = qr[g * 4 + 3];
    qa[g][0] = (gl_f16) x0.x, qa[g][1] = (gl_f16) x0.y, qa[g][2] = (gl_f16) x0.z, qa[g][3] = (gl_f16) x0.w;
    qa[g][4] = (gl_f16) x1.x, qa[g][5] = (gl_f16) x1.y, qa[g][6] = (gl_f16) x1.z, qa[g][7] = (gl_f16) x1.w;
    qa[g][8] = (gl_f16) x2.x, qa[g][9] = (gl_f16) x2.y, qa[g][10] = (gl_f16) x2.z, qa[g][11] = (gl_f16) x2.w;
    qa[g][12] = (gl_f16) x3.x, qa[g][13] = (gl_f16) x3.y, qa[g][14] = (gl_f16) x3.z, qa[g][15] = (gl_f16) x3.w;
  }
}

// load one token's 16 query heads (G == 16) into B-operand fragments qa[0..7]
__device__ inline void load_q16(const float* q_tok, uint32_t kvh, uint32_t hrow, gl_fb qa[kCols]) {
  load_qg(q_tok, kvh, kTile, hrow, qa);
}

// softmax + P^T packing for one 16-key step over active keys [lo_m, hi_m)
__device__ inline gl_fb softmax_pack16(f8 s0, uint32_t lo_m, uint32_t hi_m, uint32_t hf, float scale,
                                          SoftmaxState& st, Alpha& alpha) {
  float mx = -INFINITY;
  if (!lo_m && hi_m >= kStep) {
#pragma unroll
    for (int j = 0; j < 8; j++) mx = fmaxf(mx, s0[j]);
  } else {
#pragma unroll
    for (int j = 0; j < 8; j++) {
      const uint32_t k = 2u * (uint32_t) j + hf;
      s0[j] = (k >= lo_m && k < hi_m) ? s0[j] : -INFINITY;
      mx = fmaxf(mx, s0[j]);
    }
  }
  mx = fmaxf(mx, gl_other_half(mx)) * scale;
  const float mn = fmaxf(st.m, mx);
  const bool none = mn == -INFINITY;
  alpha.v = none ? 1.0f : gl_exp2f(st.m - mn);
  const uint32_t sel0 = hf ? 0x01000504u : 0x05040100u, sel1 = hf ? 0x03020706u : 0x07060302u;
  float sum = 0.0f;
  uint32_t own[4];
#pragma unroll
  for (int j = 0; j < 8; j += 2) {
    const float a = none ? 0.0f : gl_exp2f(fmaf(s0[j], scale, -mn));
    const float b = none ? 0.0f : gl_exp2f(fmaf(s0[j + 1], scale, -mn));
    sum += a, sum += b;
    own[j / 2] = gl_cvt_pkrtz_u32(a, b);
  }
  u32x8 pw;
#pragma unroll
  for (int w = 0; w < 4; w++) {
    const uint32_t oth = gl_other_half_u(own[w]);
    pw[2 * w] = gl_perm(oth, own[w], sel0);
    pw[2 * w + 1] = gl_perm(oth, own[w], sel1);
  }
  sum += gl_other_half(sum);
  st.l = st.l * alpha.v + sum, st.m = mn;
  return gl_bit_cast<gl_fb>(pw);
}

__device__ inline bool any_rescale(const Alpha& alpha) { return gl_any(alpha.v != 1.0f); }

__device__ inline f8 scale_acc(f8 x, const Alpha& alpha) { return x * alpha.v; }

__device__ inline void pv_accum16(const gl_f16* vt, gl_fb pb, const Alpha& alpha, f8 o[kCols]) {
  const bool rescale = any_rescale(alpha);
#pragma unroll
  for (int c = 0; c < kCols; c++) {
    f8 x = o[c];
    if (rescale) x = scale_acc(x, alpha);
    o[c] = gl_mma(gl_load_a(vt + c * kTile * kKeyLds, kKeyLds), pb, x);
  }
}

__device__ inline void store_partial_g(float* ml, float* po, uint32_t kv_heads, uint32_t g_heads, uint32_t kvh,
                                       uint32_t hrow, uint32_t hf, uint32_t chunk_base, uint32_t nc, uint32_t chunk,
                                       const SoftmaxState& st, const f8 o[kCols]) {
  if (hrow >= g_heads) return;
  const uint32_t cb = (uint32_t) gl_readfirstlane((int) chunk_base);
  const uint32_t nch = (uint32_t) gl_readfirstlane((int) nc);
  const uint64_t cslot = (uint64_t) cb * kv_heads + (uint64_t) kvh * nch + chunk;
  if (!hf) ((float2*) ml)[cslot * g_heads + hrow] = make_float2(st.m, st.l);
  float* base = po + cslot * ((uint64_t) kHead * g_heads);
  const uint32_t voff = hf * g_heads + hrow;
  const uint32_t dstep = 2u * g_heads, cstep = (uint32_t) kTile * g_heads;
#pragma unroll
  for (int c = 0; c < kCols; c++) {
    float* bc = base + (uint64_t) c * cstep;
#pragma unroll
    for (int j = 0; j < 8; j++) bc[voff + j * dstep] = o[c][j];
  }
}

#else  // defined(__CUDACC__): native mma.sync.aligned.m16n8k16 + ldmatrix.x4

struct SoftmaxState {
  float m[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  float l[4] = {};
};
struct Alpha {
  float v[4];
};

__device__ constexpr int head_slot(int j) { return (j >> 2) * 2 + (j & 1); }

__device__ inline uint32_t pack_f16_pair_rn(float a, float b) {
  gl_f16 h[2] = {(gl_f16) a, (gl_f16) b};
  uint32_t w;
  __builtin_memcpy(&w, h, 4);
  return w;
}

// load one token's G query heads (1 <= G <= 16) into CUDA mma.sync B-operand fragments qa[0..7]
__device__ inline void load_qg(const float* q_tok, uint32_t kvh, uint32_t g_heads, uint32_t /*hrow*/,
                               gl_fb qa[kCols]) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t g = lane >> 2, q = lane & 3u;
  const uint32_t h0 = g, h1 = g + 8u;
  const float* q0 = h0 < g_heads ? (q_tok + (uint64_t) (kvh * g_heads + h0) * kHead + 2u * q) : nullptr;
  const float* q1 = h1 < g_heads ? (q_tok + (uint64_t) (kvh * g_heads + h1) * kHead + 2u * q) : nullptr;
#pragma unroll
  for (int c = 0; c < kCols; c++) {
    if (q0) {
      const float2 a0 = *(const float2*) (q0 + c * kTile);
      const float2 a1 = *(const float2*) (q0 + c * kTile + 8);
      qa[c].r[0] = pack_f16_pair_rn(a0.x, a0.y);
      qa[c].r[1] = pack_f16_pair_rn(a1.x, a1.y);
    } else {
      qa[c].r[0] = 0u;
      qa[c].r[1] = 0u;
    }
    if (q1) {
      const float2 b0 = *(const float2*) (q1 + c * kTile);
      const float2 b1 = *(const float2*) (q1 + c * kTile + 8);
      qa[c].r[2] = pack_f16_pair_rn(b0.x, b0.y);
      qa[c].r[3] = pack_f16_pair_rn(b1.x, b1.y);
    } else {
      qa[c].r[2] = 0u;
      qa[c].r[3] = 0u;
    }
  }
}

__device__ inline void load_q16(const float* q_tok, uint32_t kvh, uint32_t hrow, gl_fb qa[kCols]) {
  load_qg(q_tok, kvh, kTile, hrow, qa);
}

// softmax + register-only P^T transpose into mma.sync B-operand for active keys [lo_m, hi_m)
__device__ inline gl_fb softmax_pack16(f8 s0, uint32_t lo_m, uint32_t hi_m, uint32_t /*hf*/, float scale,
                                          SoftmaxState& st, Alpha& alpha) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t g = lane >> 2, q = lane & 3u;
  if (lo_m || hi_m < kStep) {
    if (!(g >= lo_m && g < hi_m)) s0[0] = s0[1] = s0[4] = s0[5] = -INFINITY;
    if (!(g + 8u >= lo_m && g + 8u < hi_m)) s0[2] = s0[3] = s0[6] = s0[7] = -INFINITY;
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
    alpha.v[e] = none ? 1.0f : gl_exp2f(st.m[e] - mn);
    pa[e] = none ? 0.0f : gl_exp2f(fmaf(sa[e], scale, -mn));
    pb_v[e] = none ? 0.0f : gl_exp2f(fmaf(sb[e], scale, -mn));
    float sum = pa[e] + pb_v[e];
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 4);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 8);
    sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 16);
    st.l[e] = st.l[e] * alpha.v[e] + sum;
    st.m[e] = mn;
  }
  // Pack P^T into mma.sync B-operand: pair adjacent keys (2k, 2k+1) via xor-4, then bijective shuffle to (g', q')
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

__device__ inline bool any_rescale(const Alpha& alpha) {
  return __any_sync(0xFFFFFFFFu,
                    alpha.v[0] != 1.0f || alpha.v[1] != 1.0f || alpha.v[2] != 1.0f || alpha.v[3] != 1.0f);
}

__device__ inline f8 scale_acc(f8 x, const Alpha& alpha) {
  x[0] *= alpha.v[0];
  x[1] *= alpha.v[1];
  x[2] *= alpha.v[0];
  x[3] *= alpha.v[1];
  x[4] *= alpha.v[2];
  x[5] *= alpha.v[3];
  x[6] *= alpha.v[2];
  x[7] *= alpha.v[3];
  return x;
}

__device__ inline void pv_accum16(const gl_f16* vt, gl_fb pb, const Alpha& alpha, f8 o[kCols]) {
  const bool rescale = any_rescale(alpha);
#pragma unroll
  for (int c = 0; c < kCols; c++) {
    f8 x = o[c];
    if (rescale) x = scale_acc(x, alpha);
    o[c] = gl_mma(gl_load_a_lds(vt + c * kTile * kKeyLds, kKeyLds), pb, x);
  }
}

__device__ inline void store_partial_g(float* ml, float* po, uint32_t kv_heads, uint32_t g_heads, uint32_t kvh,
                                       uint32_t /*hrow*/, uint32_t /*hf*/, uint32_t chunk_base, uint32_t nc,
                                       uint32_t chunk, const SoftmaxState& st, const f8 o[kCols]) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t g = lane >> 2, q = lane & 3u;
  const uint64_t cslot = (uint64_t) chunk_base * kv_heads + (uint64_t) kvh * nc + chunk;
  const uint32_t hs[4] = {2u * q, 2u * q + 1u, 8u + 2u * q, 8u + 2u * q + 1u};
  if (g == 0u) {
    float2* mlp = (float2*) ml + cslot * g_heads;
#pragma unroll
    for (int e = 0; e < 4; e++)
      if (hs[e] < g_heads) mlp[hs[e]] = make_float2(st.m[e], st.l[e]);
  }
  float* base = po + cslot * ((uint64_t) kHead * g_heads);
#pragma unroll
  for (int c = 0; c < kCols; c++) {
    const uint32_t d0 = (uint32_t) c * kTile + g;
    const uint32_t d1 = d0 + 8u;
    if (hs[0] < g_heads) base[d0 * g_heads + hs[0]] = o[c][0], base[d1 * g_heads + hs[0]] = o[c][2];
    if (hs[1] < g_heads) base[d0 * g_heads + hs[1]] = o[c][1], base[d1 * g_heads + hs[1]] = o[c][3];
    if (hs[2] < g_heads) base[d0 * g_heads + hs[2]] = o[c][4], base[d1 * g_heads + hs[2]] = o[c][6];
    if (hs[3] < g_heads) base[d0 * g_heads + hs[3]] = o[c][5], base[d1 * g_heads + hs[3]] = o[c][7];
  }
}
#endif  // !defined(__CUDACC__)

__device__ inline void store_partial16(float* ml, float* po, uint32_t kv_heads, uint32_t kvh, uint32_t hrow,
                                       uint32_t hf, uint32_t chunk_base, uint32_t nc, uint32_t chunk,
                                       const SoftmaxState& st, const f8 o[kCols]) {
  store_partial_g(ml, po, kv_heads, kTile, kvh, hrow, hf, chunk_base, nc, chunk, st, o);
}

// Zero-LDS, zero-barrier split-K merge over compact [tok][kvh][chunk][dim][hrow] partials (stride g_heads <= 16):
// hf=0 and hf=1 load/exp2f even & odd chunks in parallel (8 chunks/iter pipelined) and accumulate in exact c = 0..nc-1
// order. Valid in hf == 0 lanes (hrow < g_heads).
__device__ inline float merge_wave_g(const float* ml, const float* po, uint32_t kv_heads, uint32_t g_heads,
                                     uint32_t kvh, uint32_t dim, uint32_t chunk_base, uint32_t nc, uint32_t hrow,
                                     uint32_t hf) {
  const uint64_t cslot0 = (uint64_t) chunk_base * kv_heads + (uint64_t) kvh * nc;
  const uint64_t po_step = (uint64_t) kHead * g_heads;
  const float2* ml_g = (const float2*) ml + cslot0 * g_heads;
  const float* po_g = po + cslot0 * po_step + (uint64_t) dim * g_heads + hrow;
  if (nc == 1u) {
    if (!hf) {
      const float s = ml_g[hrow].y;
      return s > 0.0f ? po_g[0] / s : 0.0f;
    }
    return 0.0f;
  }
  float mx = -INFINITY;
  for (uint32_t c = hf; c < nc; c += 2u) mx = fmaxf(mx, ml_g[(uint64_t) c * g_heads + hrow].x);
  mx = fmaxf(mx, gl_other_half(mx));
  float sum = 0.0f, acc = 0.0f;
  uint32_t c = 0;
  for (; c + 8u <= nc; c += 8u) {
    const float2 p0 = ml_g[(uint64_t) (c + 0 + hf) * g_heads + hrow];
    const float2 p1 = ml_g[(uint64_t) (c + 2 + hf) * g_heads + hrow];
    const float2 p2 = ml_g[(uint64_t) (c + 4 + hf) * g_heads + hrow];
    const float2 p3 = ml_g[(uint64_t) (c + 6 + hf) * g_heads + hrow];
    const float v0 = po_g[(uint64_t) (c + 0 + hf) * po_step];
    const float v1 = po_g[(uint64_t) (c + 2 + hf) * po_step];
    const float v2 = po_g[(uint64_t) (c + 4 + hf) * po_step];
    const float v3 = po_g[(uint64_t) (c + 6 + hf) * po_step];
    const float w0 = (mx == -INFINITY || p0.x == -INFINITY) ? 0.0f : gl_exp2f(p0.x - mx);
    const float w1 = (mx == -INFINITY || p1.x == -INFINITY) ? 0.0f : gl_exp2f(p1.x - mx);
    const float w2 = (mx == -INFINITY || p2.x == -INFINITY) ? 0.0f : gl_exp2f(p2.x - mx);
    const float w3 = (mx == -INFINITY || p3.x == -INFINITY) ? 0.0f : gl_exp2f(p3.x - mx);
    const float s0 = p0.y * w0, s1 = p1.y * w1, s2 = p2.y * w2, s3 = p3.y * w3;
    const float a0 = v0 * w0, a1 = v1 * w1, a2 = v2 * w2, a3 = v3 * w3;
    const float s0o = gl_other_half(s0), a0o = gl_other_half(a0);
    const float s1o = gl_other_half(s1), a1o = gl_other_half(a1);
    const float s2o = gl_other_half(s2), a2o = gl_other_half(a2);
    const float s3o = gl_other_half(s3), a3o = gl_other_half(a3);
    if (!hf) {
      sum += s0, sum += s0o, acc += a0, acc += a0o;
      sum += s1, sum += s1o, acc += a1, acc += a1o;
      sum += s2, sum += s2o, acc += a2, acc += a2o;
      sum += s3, sum += s3o, acc += a3, acc += a3o;
    }
  }
  for (; c + 2u <= nc; c += 2u) {
    const float2 p0 = ml_g[(uint64_t) (c + hf) * g_heads + hrow];
    const float v0 = po_g[(uint64_t) (c + hf) * po_step];
    const float w0 = (mx == -INFINITY || p0.x == -INFINITY) ? 0.0f : gl_exp2f(p0.x - mx);
    const float s0 = p0.y * w0, a0 = v0 * w0;
    const float s0o = gl_other_half(s0), a0o = gl_other_half(a0);
    if (!hf) sum += s0, sum += s0o, acc += a0, acc += a0o;
  }
  if (c < nc && !hf) {
    const float2 p = ml_g[(uint64_t) c * g_heads + hrow];
    const float w = (mx == -INFINITY || p.x == -INFINITY) ? 0.0f : gl_exp2f(p.x - mx);
    sum += p.y * w;
    acc += po_g[(uint64_t) c * po_step] * w;
  }
  return (!hf && sum > 0.0f) ? acc / sum : 0.0f;
}

__device__ inline float merge_wave16(const float* ml, const float* po, uint32_t kv_heads, uint32_t kvh, uint32_t dim,
                                     uint32_t chunk_base, uint32_t nc, uint32_t hrow, uint32_t hf) {
  return merge_wave_g(ml, po, kv_heads, kTile, kvh, dim, chunk_base, nc, hrow, hf);
}

}  // namespace attn_g16
