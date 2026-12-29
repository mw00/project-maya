/* SPDX-License-Identifier: MIT */
// Shared device primitives for whole-engine W4A4 (W4H32: RHT32 + gs=32 symmetric signed i4, 288 B / 16x32 sub-tile).
// Guarantees 0-ULP bit-identical results across M=1 decode, M=2..16 verify, M>16 prefill, fused gate+up, and MoE group,
// on one backend (CUDA's port.h matches the integer WMMA exactly; expf and 1/sqrtf are each backend's own library's).
#pragma once

#include <cmath>
#include <cstdint>

#include "m5_act.h"
#include "port.h"

extern "C" {
#include "w4a4.h"
}

namespace w4a4 {

constexpr uint32_t kTile = W4A4_TILE_ROWS;          // 16 rows per row-tile
constexpr uint32_t kGroup = W4A4_GROUP;             // 32 cols per RHT32 / scale group
constexpr uint32_t kSubTileBytes = W4A4_SUBTILE_BYTES;  // 288 B = 256 B nibbles + 32 B f16 scales

static_assert(kTile == 16u && kGroup == 32u && kSubTileBytes == 288u, "W4H32 sub-tile geometry");

// MoE group count buckets (w4a4_route orders entries by these; the group launches split at the same bounds):
// counts 2..kCntSmall take the small kernel, kCntSmall+1..kCntMid the BN=32 blds, past kCntMid the BN=64 blds
constexpr int32_t kCntSmall = 16;
constexpr int32_t kCntMid = 32;
constexpr float kF16Max = 65504.0f;                // f16's largest finite
constexpr float kF16MinSub = 5.9604644775390625e-8f;  // f16's least subnormal, 2^-24

// Deterministic column-only +/-1 sign for RHT32 (zero RNG state, zero VRAM, identical for W and X).
__device__ inline float rht_sign(uint32_t col_idx) {
  uint32_t h = col_idx * 0x9E3779B1u + 0x7F4A7C15u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  return (h & 1u) ? -1.0f : 1.0f;
}

__device__ inline float wave_max32(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, gl_shfl_xor_f(v, o));
  return v;
}

// In-wave orthogonal 32-point Randomized Hadamard Transform: v' = (H_32 * diag(s) * v) / sqrt(32).
// Zero LDS, zero barriers; strictly orthogonal ((H_32 D)^T (H_32 D) = I).
__device__ inline float rht32(float v, uint32_t lane, uint32_t col_base) {
  v = __fmul_rn(v, rht_sign(col_base + lane));
#pragma unroll
  for (int s = 1; s <= 16; s <<= 1) {
    const float p = gl_shfl_xor_f(v, s);
    v = (lane & (uint32_t) s) ? __fsub_rn(p, v) : __fadd_rn(v, p);
  }
  // Exact 1/sqrt(32) constant so HIP and CUDA match bit-for-bit without rsqrtf divergence.
  return __fmul_rn(v, 0.1767766952966368811f);
}

// Quantize one wave's 32 rotated floats to symmetric signed INT4 [-7, +7] and pack 32 nibbles into 4 u32 words
// (each lane k in {0, 8, 16, 24} holds word k/8 with nibbles k..k+7 in bits [3:0]..[31:28], native iu4 WMMA order).
__device__ inline void quant_pack_wave_i4(float v, uint32_t lane, bool f16_scale, uint32_t* dst_u32_4,
                                          float& scale_out) {
  if (gl_ballot(isnan(v)) != 0u) {
    if ((lane & 7u) == 0u) dst_u32_4[lane >> 3] = 0u;
    scale_out = __builtin_nanf("");
    return;
  }
  const float amax = wave_max32(fabsf(v));
  float sc = amax > 0.0f ? (amax / 7.0f) : 0.0f;
  // a weight's f16 scale held finite and non-zero: past f16's largest the group saturates at +/-7 (never inf * 0 =
  // NaN in every dot of its row); below its least subnormal the group keeps its sign and order (never silently zero)
  if (f16_scale) sc = amax > 0.0f ? fminf(fmaxf((float) (gl_f16) sc, kF16MinSub), kF16Max) : 0.0f;
  const float inv_raw = sc > 0.0f ? (1.0f / sc) : 0.0f;
  const bool sub_ovf = !isfinite(inv_raw);
  if (sub_ovf) sc = 0.0f;
  const float inv = sub_ovf ? 0.0f : inv_raw;
  const int qi = !isfinite(v) ? (v > 0.0f ? 7 : -7)
                              : (inv > 0.0f ? (int) rintf(fminf(fmaxf(__fmul_rn(v, inv), -7.0f), 7.0f)) : 0);
  const uint32_t n0 = (uint32_t) (qi & 0x0F);
  const uint32_t n1 = gl_shfl_xor_u32(n0, 1);
  const uint32_t byte0 = n0 | (n1 << 4);
  const uint32_t byte1 = gl_shfl_xor_u32(byte0, 2);
  const uint32_t pair0 = byte0 | (byte1 << 8);
  const uint32_t pair1 = gl_shfl_xor_u32(pair0, 4);
  const uint32_t word = pair0 | (pair1 << 16);
  if ((lane & 7u) == 0u) dst_u32_4[lane >> 3] = word;
  scale_out = sc;
}

// Borrow-free 4-bit two's-complement -> packed signed int8 (4 elements at once):
// For each byte holding a 4-bit two's-complement value u in 0..15, bit 3 (0x08) * 0x1E = 0xF0 sign-extends bits 7..4.
__device__ inline int i4_sext4(uint32_t u) {
  return (int) (u | ((u & 0x08080808u) * 0x1Eu));
}

#if defined(__CUDACC__)
// Native CUDA mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 primitives for W4H32 (0-ULP bit-exact):
// Uses permutation-invariance of integer dot products to place even nibbles in k[0..15] and odd nibbles in k[16..31],
// avoiding byte-interleave overhead and emitting 1 full-width IMMA.16832.S8.S8 per 16x8x32 tile on sm_120.
struct W4A32 {
  int32_t r[4];
};
struct W4B32 {
  int32_t r[4];
};
struct W4B32_N8 {
  int32_t r[2];
};

__device__ inline W4A32 w4a4_load_a32(const uint8_t* sub, uint32_t g_row, uint32_t q_col) {
  const uint32_t w_lo = *(const uint32_t*) (sub + g_row * 16u + q_col * 4u);
  const uint32_t w_hi = *(const uint32_t*) (sub + (g_row + 8u) * 16u + q_col * 4u);
  return {{i4_sext4(w_lo & 0x0F0F0F0Fu), i4_sext4(w_hi & 0x0F0F0F0Fu),
           i4_sext4((w_lo >> 4) & 0x0F0F0F0Fu), i4_sext4((w_hi >> 4) & 0x0F0F0F0Fu)}};
}

__device__ inline W4B32 w4a4_unpack_b32(uint32_t x_lo, uint32_t x_hi) {
  return {{i4_sext4(x_lo & 0x0F0F0F0Fu), i4_sext4((x_lo >> 4) & 0x0F0F0F0Fu),
           i4_sext4(x_hi & 0x0F0F0F0Fu), i4_sext4((x_hi >> 4) & 0x0F0F0F0Fu)}};
}

__device__ inline W4B32_N8 w4a4_unpack_b32_n8(uint32_t x_lo) {
  return {{i4_sext4(x_lo & 0x0F0F0F0Fu), i4_sext4((x_lo >> 4) & 0x0F0F0F0Fu)}};
}

__device__ inline gl_i8 w4a4_mma_s8_k32(W4A32 a, W4B32 b) {
  int d[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]), "r"(b.r[0]), "r"(b.r[1]));
  asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7])
      : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]), "r"(b.r[2]), "r"(b.r[3]));
  return gl_i8{d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]};
}

__device__ inline gl_i4 w4a4_mma_s8_k32_n8(W4A32 a, W4B32_N8 b) {
  int d[4] = {0, 0, 0, 0};
  asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]), "r"(b.r[0]), "r"(b.r[1]));
  return gl_i4{d[0], d[1], d[2], d[3]};
}
#endif

// Exact 16-element signed 4-bit dot product via 4x sudot4 / __dp4a (0-ULP identical to v_wmma_i32_16x16x16_iu4_w32).
__device__ inline int32_t dot16_i4(uint2 w, uint2 x) {
  int d = 0;
  d = gl_sudot4(i4_sext4(w.x & 0x0F0F0F0Fu), i4_sext4(x.x & 0x0F0F0F0Fu), d);
  d = gl_sudot4(i4_sext4((w.x >> 4) & 0x0F0F0F0Fu), i4_sext4((x.x >> 4) & 0x0F0F0F0Fu), d);
  d = gl_sudot4(i4_sext4(w.y & 0x0F0F0F0Fu), i4_sext4(x.y & 0x0F0F0F0Fu), d);
  d = gl_sudot4(i4_sext4((w.y >> 4) & 0x0F0F0F0Fu), i4_sext4((x.y >> 4) & 0x0F0F0F0Fu), d);
  return d;
}

// Shared exact FP32 gs=32 accumulation order used by ALL W4A4 kernels (M=1 decode, M=2..16 verify, M>16 prefill,
// fused gate_up_swiglu, and MoE w4a4_group) -> 0-ULP bit-identical across every batch size (the integer dot exact on
// every backend).
__device__ inline float sub_accum(float acc, float dw, float sx, int32_t idot) {
  return fmaf(dw, __fmul_rn((float) idot, sx), acc);
}

// Unpack 8 f16 weight scales from a lane's uint4 load (hf = lane >> 4, offset +256 + hf * 16).
__device__ inline void unpack_scales8(uint4 raw, float dv[8]) {
  const gl_f16* hp = (const gl_f16*) &raw;
#pragma unroll
  for (int j = 0; j < 8; j++) dv[j] = (float) hp[j];
}

__device__ inline float silu_f(float x) { return x / (1.0f + expf(-x)); }

__device__ inline float swiglu_act(float gi, float ui, float lim, bool has_scale, float sc) {
  const float gv = gi > lim ? lim : gi;
  const float u1 = ui < -lim ? -lim : ui;
  const float uv = u1 > lim ? lim : u1;
  const float v = __fmul_rn(silu_f(gv), uv);
  return has_scale ? __fmul_rn(v, sc) : v;
}

__device__ inline float crelu2_act(float u, float clamp_scale, float inv_clamp, bool has_scale, float sc) {
  const float v = m5act::clamped_relu2(u, clamp_scale, inv_clamp);
  return has_scale ? __fmul_rn(v, sc) : v;
}

// Shared 1-token burst-pipelined (8 groups in flight) dot16_i4 helper (0-ULP ascending g order).
__device__ inline float tile_dot1(const uint8_t* wp, uint32_t ng, const uint8_t* aqp, const float* sxp, uint32_t r,
                                  uint32_t hf) {
  const uint32_t sc_off = 256u + ((r & 1u) * 8u + (r >> 1)) * 2u;
  float acc = 0.0f;
  uint32_t g0 = 0u;
  for (; g0 + 8u <= ng; g0 += 8u) {
    uint4 ww[4], xx[4];
    float dw[4], sx[4];
#pragma unroll
    for (uint32_t p = 0u; p < 4u; p++) {
      const uint32_t g = g0 + p * 2u + hf;
      const uint8_t* sub = wp + (uint64_t) g * kSubTileBytes;
      ww[p] = *(const uint4*) (sub + r * 16u);
      dw[p] = (float) (*(const gl_f16*) (sub + sc_off));
      xx[p] = *(const uint4*) (aqp + g * 16u);
      sx[p] = sxp[g];
    }
#pragma unroll
    for (uint32_t p = 0u; p < 4u; p++) {
      const int32_t tot = dot16_i4(make_uint2(ww[p].x, ww[p].y), make_uint2(xx[p].x, xx[p].y)) +
                          dot16_i4(make_uint2(ww[p].z, ww[p].w), make_uint2(xx[p].z, xx[p].w));
      const float pv = __fmul_rn((float) tot, sx[p]);
      const float dw1 = gl_shfl_xor_f(dw[p], 16), p1 = gl_shfl_xor_f(pv, 16);
      if (hf == 0u) {
        acc = fmaf(dw[p], pv, acc);
        acc = fmaf(dw1, p1, acc);
      }
    }
  }
  for (; g0 < ng; g0 += 2u) {
    const uint32_t g = g0 + hf;
    float dw = 0.0f, p = 0.0f;
    if (g < ng) {
      const uint8_t* sub = wp + (uint64_t) g * kSubTileBytes;
      const uint4 ww = *(const uint4*) (sub + r * 16u);
      const uint4 xx = *(const uint4*) (aqp + g * 16u);
      const int32_t tot = dot16_i4(make_uint2(ww.x, ww.y), make_uint2(xx.x, xx.y)) +
                          dot16_i4(make_uint2(ww.z, ww.w), make_uint2(xx.z, xx.w));
      dw = (float) (*(const gl_f16*) (sub + sc_off));
      p = __fmul_rn((float) tot, sxp[g]);
    }
    const float dw1 = gl_shfl_xor_f(dw, 16), p1 = gl_shfl_xor_f(p, 16);
    if (hf == 0u) {
      acc = fmaf(dw, p, acc);
      if (g0 + 1u < ng) acc = fmaf(dw1, p1, acc);
    }
  }
  return acc;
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

// every W4H32 sub-tile and act row is read as uint4: 16-byte aligned bases (cudaMalloc's are; a carved one may not be)
inline bool a16(const void* p) { return ((uintptr_t) p & 15u) == 0u; }

// [a, a + an) and [b, b + bn) share no byte (an act written by the kernel that reads another: no race between CTAs)
inline bool apart(const void* a, uint64_t an, const void* b, uint64_t bn) {
  const uintptr_t x = (uintptr_t) a, y = (uintptr_t) b;
  return x <= y ? an <= (uint64_t) (y - x) : bn <= (uint64_t) (x - y);
}

}  // namespace w4a4
