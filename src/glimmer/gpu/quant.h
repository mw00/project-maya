/* SPDX-License-Identifier: MIT */
// the weights' types, decoded on the GPU: 8 values at a time, chunk k of a block (values 8k .. 8k + 7), each value
// the bits gguf-py's dequantize gives (the oracle's weights; tests/gpu/test_quant_gpu.hip). most products here are
// exact in F32 (an f16 scale's 11 bits times small integers: Q5_K's d * sc * q is 22 bits), so their order cannot
// change a bit; Q6_K's (25 bits) and the last subtract are rounded once each, as numpy rounds them. the products are
// __fmul_rn / __fsub_rn all the same, so no contraction into an FMA changes that when a decoder changes.
#pragma once
#include "port.h"
#include <cuda_runtime.h>

#include <cstdint>
#include "port.h"

#include "quant_grids.h"
#include "round.h"
#include "qtype.h"

namespace quant {

// the table's ids (glimmer/model/qtype.h)
enum Type : uint32_t {
  kF32 = QTYPE_F32, kQ8_0 = QTYPE_Q8_0, kQ5_K = QTYPE_Q5_K, kQ6_K = QTYPE_Q6_K, kIQ2_XXS = QTYPE_IQ2_XXS,
  kIQ2_XS = QTYPE_IQ2_XS, kIQ1_S = QTYPE_IQ1_S, kIQ4_NL = QTYPE_IQ4_NL, kIQ2_S = QTYPE_IQ2_S, kIQ1_M = QTYPE_IQ1_M,
  kBF16 = QTYPE_BF16, kMXFP4 = QTYPE_MXFP4, kMXFP8 = QTYPE_MXFP8, kFP8_128 = QTYPE_FP8_128, kQ4_128 = QTYPE_Q4_128,
  kIQ3_XXS = QTYPE_IQ3_XXS,
  kIQ3_S = QTYPE_IQ3_S,
  kIQ4_XS = QTYPE_IQ4_XS, kQ4_0 = QTYPE_Q4_0, kQ4_1 = QTYPE_Q4_1, kQ2_0 = QTYPE_Q2_0, kQ2_K = QTYPE_Q2_K, kQ4_K = QTYPE_Q4_K,
  kQ3_K = QTYPE_Q3_K, kQ5_1 = QTYPE_Q5_1, kNVFP4 = QTYPE_NVFP4, kF8_E4M3 = QTYPE_F8_E4M3,
  kQ5_KR = 0x100 | kQ5_K,  // Q5_K repacked a 16-row tile at a time (below; not a GGUF's: the forward's, at load)
  kBF16R = 0x100 | kBF16,  // BF16 row-rotated (row r left by (r & 15) * 128 vals): mm's, breaks 4/8/16 KB channel camping
};

constexpr int kChunk = 8;
constexpr int kQK = 256;  // a K-quant's or an IQ type's values a block
constexpr int kQ128 = 128;  // FP8_128's values a block
constexpr int kQ32 = 32;  // Q8_0's, IQ4_NL's and Q4_0's
constexpr int kQ64 = 64;  // Q2_0's and NVFP4's
constexpr float kIq1Delta = 0.125f;
constexpr int8_t kIq4nlLut[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
constexpr int8_t kMxfp4Lut[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

template <Type T> struct Block;
#define QUANT_BLOCK(name) \
  template <> struct Block<k##name> { static constexpr int values = QTYPE_##name##_VALUES, bytes = QTYPE_##name##_BYTES; };
QUANT_BLOCK(Q8_0) QUANT_BLOCK(Q5_K) QUANT_BLOCK(Q6_K) QUANT_BLOCK(IQ2_XXS) QUANT_BLOCK(IQ2_XS) QUANT_BLOCK(IQ4_NL)
QUANT_BLOCK(IQ1_M) QUANT_BLOCK(MXFP4) QUANT_BLOCK(MXFP8) QUANT_BLOCK(FP8_128) QUANT_BLOCK(Q4_128) QUANT_BLOCK(IQ1_S) QUANT_BLOCK(IQ2_S)
QUANT_BLOCK(IQ3_XXS) QUANT_BLOCK(IQ4_XS) QUANT_BLOCK(Q4_0) QUANT_BLOCK(Q4_1) QUANT_BLOCK(Q2_0) QUANT_BLOCK(Q2_K) QUANT_BLOCK(Q3_K)
QUANT_BLOCK(Q4_K) QUANT_BLOCK(Q5_1) QUANT_BLOCK(NVFP4) QUANT_BLOCK(IQ3_S)
#undef QUANT_BLOCK
template <> struct Block<kQ5_KR> { static constexpr int values = kQK, bytes = 180; };  // a row's share of a tile's
// no block: a chunk of the table's one-value "blocks"
template <> struct Block<kF32> { static constexpr int values = kChunk, bytes = QTYPE_F32_BYTES * kChunk; };
template <> struct Block<kBF16> { static constexpr int values = kChunk, bytes = QTYPE_BF16_BYTES * kChunk; };
template <> struct Block<kBF16R> { static constexpr int values = kChunk, bytes = QTYPE_BF16_BYTES * kChunk; };
template <> struct Block<kF8_E4M3> { static constexpr int values = kChunk, bytes = QTYPE_F8_E4M3_BYTES * kChunk; };
static_assert(QTYPE_F32_VALUES == 1 && QTYPE_BF16_VALUES == 1 && QTYPE_F8_E4M3_VALUES == 1,
              "F32, BF16 and F8_E4M3 decode a value at a time");
static_assert(Block<kQ8_0>::values == kQ32 && Block<kIQ4_NL>::values == kQ32 && Block<kMXFP4>::values == kQ32 &&
                  Block<kMXFP8>::values == kQ32 && Block<kFP8_128>::values == kQ128 && Block<kQ4_128>::values == kQ128 &&
                  Block<kQ5_K>::values == kQK && Block<kQ6_K>::values == kQK && Block<kIQ1_M>::values == kQK &&
                  Block<kIQ2_XXS>::values == kQK && Block<kIQ2_XS>::values == kQK && Block<kIQ1_S>::values == kQK &&
                  Block<kIQ2_S>::values == kQK && Block<kIQ3_XXS>::values == kQK && Block<kIQ3_S>::values == kQK &&
                  Block<kIQ4_XS>::values == kQK && Block<kQ4_0>::values == kQ32 && Block<kQ4_1>::values == kQ32 && Block<kQ2_0>::values == kQ64 && Block<kQ2_K>::values == kQK && Block<kQ3_K>::values == kQK &&
                  Block<kQ4_K>::values == kQK && Block<kQ5_1>::values == kQ32 && Block<kNVFP4>::values == kQ64,
              "the decoders' block lengths");

// every block's size is even (34, 18, 66, 74, 210 ... bytes; MXFP4's and MXFP8's odd: unaligned-safe memcpy) and every
// row starts even: 16-bit loads, never wider on direct derefs
__device__ inline uint32_t ld16(const uint8_t* p) { return *(const uint16_t*) p; }
__device__ inline uint32_t ld32(const uint8_t* p) { return ld16(p) | ld16(p + 2) << 16; }
__device__ inline uint32_t ld32_u(const uint8_t* p) {
  uint32_t v;
  __builtin_memcpy(&v, p, sizeof v);
  return v;
}
__device__ inline uint64_t ld64_u(const uint8_t* p) {
  uint64_t v;
  __builtin_memcpy(&v, p, sizeof v);
  return v;
}
#if defined(__CUDACC__)
// Aligned 64-bit read-only loads for unaligned odd-stride blocks (MXFP4 17B, MXFP8 33B, Q8_0 34B):
// avoids nvcc lowering __builtin_memcpy to 16-32 byte-by-byte LD.E.U8 instructions, never reads outside
// the 8-byte aligned words already containing valid bytes of the block.
__device__ __forceinline__ uint64_t ldg64_u(const uint8_t* p) {
  const uintptr_t a = (uintptr_t) p;
  const uint32_t off = (uint32_t) (a & 7u);
  const uint64_t* p8 = (const uint64_t*) (a & ~7ull);
  const uint64_t lo = __ldg(p8);
  const uint64_t hi = __ldg(p8 + (off != 0u));
  const uint32_t sh = off * 8u;
  return off ? ((lo >> sh) | (hi << (64u - sh))) : lo;
}
__device__ __forceinline__ void ldg_mxfp4_block(const uint8_t* b, uint32_t& e, uint64_t& qw0, uint64_t& qw1) {
  const uintptr_t a = (uintptr_t) b;
  const uint32_t off = (uint32_t) (a & 7u);
  const uint64_t* p8 = (const uint64_t*) (a & ~7ull);
  const uint64_t u0 = __ldg(p8), u1 = __ldg(p8 + 1), u2 = __ldg(p8 + 2);
  e = (uint32_t) (u0 >> (off * 8u)) & 0xFFu;
  if (off == 7u) {
    qw0 = u1, qw1 = u2;
  } else {
    const uint32_t sh = (off + 1u) * 8u, rsh = 64u - sh;
    qw0 = (u0 >> sh) | (u1 << rsh);
    qw1 = (u1 >> sh) | (u2 << rsh);
  }
}
__device__ __forceinline__ void ldg_mxfp8_block4(const uint8_t* b, uint32_t& e, uint64_t (&qw)[4]) {
  const uintptr_t a = (uintptr_t) b;
  const uint32_t off = (uint32_t) (a & 7u);
  const uint64_t* p8 = (const uint64_t*) (a & ~7ull);
  const uint64_t u0 = __ldg(p8), u1 = __ldg(p8 + 1), u2 = __ldg(p8 + 2), u3 = __ldg(p8 + 3), u4 = __ldg(p8 + 4);
  e = (uint32_t) (u0 >> (off * 8u)) & 0xFFu;
  if (off == 7u) {
    qw[0] = u1, qw[1] = u2, qw[2] = u3, qw[3] = u4;
  } else {
    const uint32_t sh = (off + 1u) * 8u, rsh = 64u - sh;
    qw[0] = (u0 >> sh) | (u1 << rsh);
    qw[1] = (u1 >> sh) | (u2 << rsh);
    qw[2] = (u2 >> sh) | (u3 << rsh);
    qw[3] = (u3 >> sh) | (u4 << rsh);
  }
}
__device__ __forceinline__ void ldg_q8_block4(const uint8_t* b, uint16_t& d_bits, uint32_t (&qw)[8]) {
  const uintptr_t a = (uintptr_t) b;
  const uint32_t off = (uint32_t) (a & 7u);
  const uint64_t* p8 = (const uint64_t*) (a & ~7ull);
  const uint64_t u0 = __ldg(p8), u1 = __ldg(p8 + 1), u2 = __ldg(p8 + 2), u3 = __ldg(p8 + 3), u4 = __ldg(p8 + 4);
  d_bits = (uint16_t) (u0 >> (off * 8u));
  uint64_t q64[4];
  if (off == 6u) {
    q64[0] = u1, q64[1] = u2, q64[2] = u3, q64[3] = u4;
  } else {
    const uint32_t sh = (off + 2u) * 8u, rsh = 64u - sh;
    q64[0] = (u0 >> sh) | (u1 << rsh);
    q64[1] = (u1 >> sh) | (u2 << rsh);
    q64[2] = (u2 >> sh) | (u3 << rsh);
    q64[3] = (u3 >> sh) | (u4 << rsh);
  }
#pragma unroll
  for (int i = 0; i < 4; i++) qw[2 * i] = (uint32_t) q64[i], qw[2 * i + 1] = (uint32_t) (q64[i] >> 32);
}
__device__ __forceinline__ void ldg_q4_0_block(const uint8_t* b, uint16_t& d_bits, uint32_t (&qw)[4]) {
  const uintptr_t a = (uintptr_t) b;
  const uint32_t off = (uint32_t) (a & 7u);
  const uint64_t* p8 = (const uint64_t*) (a & ~7ull);
  const uint64_t u0 = __ldg(p8), u1 = __ldg(p8 + 1), u2 = __ldg(p8 + 2);
  d_bits = (uint16_t) (u0 >> (off * 8u));
  uint64_t q0, q1;
  if (off == 6u) {
    q0 = u1, q1 = u2;
  } else {
    const uint32_t sh = (off + 2u) * 8u, rsh = 64u - sh;
    q0 = (u0 >> sh) | (u1 << rsh);
    q1 = (u1 >> sh) | (u2 << rsh);
  }
  qw[0] = (uint32_t) q0, qw[1] = (uint32_t) (q0 >> 32);
  qw[2] = (uint32_t) q1, qw[3] = (uint32_t) (q1 >> 32);
}
// Register-resident 16-entry int8 LUTs via 2x PRMT + LOP3 (zero memory loads; 0-ULP identical to kIq4nlValues/kMxfp4Values)
__device__ __forceinline__ uint32_t cuda_lut16_bytes4(uint32_t w, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
  const uint32_t wm = w & 0x07070707u;
  const uint32_t t = (wm | (wm >> 4)) & 0x00770077u;
  const uint32_t sel = t | (t >> 8);
  const uint32_t lo = __byte_perm(t0, t1, sel);
  const uint32_t hi = __byte_perm(t2, t3, sel);
  const uint32_t m = ((w >> 3) & 0x01010101u) * 0xFFu;
  return (hi & m) | (lo & ~m);
}
__device__ __forceinline__ uint32_t cuda_iq4nl_bytes4(uint32_t w) {
  return cuda_lut16_bytes4(w, 0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u);
}
__device__ __forceinline__ uint32_t cuda_mxfp4_bytes4(uint32_t w) {
  return cuda_lut16_bytes4(w, 0x03020100u, 0x0C080604u, 0xFDFEFF00u, 0xF4F8FAFCu);
}
// Full-rate FP32-pipe int8/uint8 -> float conversions (zero quarter-rate I2F instructions; 0-ULP exact for all 256 values)
__device__ __forceinline__ float cuda_u8_to_f32(uint32_t packed, int byte_idx) {
  return __uint_as_float(__byte_perm(packed, 0x4B00u, 0x5440u | (uint32_t) byte_idx)) - 8388608.0f;
}
__device__ __forceinline__ float cuda_s8x_to_f32(uint32_t packed_xor80, int byte_idx) {
  return __uint_as_float(__byte_perm(packed_xor80, 0x4B00u, 0x5440u | (uint32_t) byte_idx)) - 8388736.0f;
}
__device__ __forceinline__ uint32_t cuda_ksigns(uint32_t s7) {
  return s7 | ((uint32_t) (__popc(s7) & 1) << 7);
}
__device__ __forceinline__ void cuda_iq2_unpack(uint64_t grid, float db, uint32_t signs, float* v) {
  const uint32_t g0 = (uint32_t) grid, g1 = (uint32_t) (grid >> 32);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const float x0 = __fmul_rn(db, cuda_u8_to_f32(g0, j));
    v[j] = __uint_as_float(__float_as_uint(x0) ^ (((signs >> j) & 1u) << 31));
    const float x1 = __fmul_rn(db, cuda_u8_to_f32(g1, j));
    v[4 + j] = __uint_as_float(__float_as_uint(x1) ^ (((signs >> (4 + j)) & 1u) << 31));
  }
}
__device__ __forceinline__ void cuda_iq1_unpack(uint64_t grid, float dl, float delta, float* v) {
  // Each byte of kIq1sGrid is in {-1 (0xFF), 0 (0x00), +1 (0x01)}; ((b<<4) ^ 0x20) & 0x30 maps {-1,0,+1} -> {16,32,48}
  // without inter-byte carry. At 2^19 (0x49000000, ULP=2^-4=0.0625), subtracting (524290 - delta) gives exact g + delta!
  const float bias = 524290.0f - delta;
  const uint32_t g0 = (((uint32_t) grid << 4) ^ 0x20202020u) & 0x30303030u;
  const uint32_t g1 = (((uint32_t) (grid >> 32) << 4) ^ 0x20202020u) & 0x30303030u;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    v[j] = __fmul_rn(dl, __uint_as_float(__byte_perm(g0, 0x4900u, 0x5440u | (uint32_t) j)) - bias);
    v[4 + j] = __fmul_rn(dl, __uint_as_float(__byte_perm(g1, 0x4900u, 0x5440u | (uint32_t) j)) - bias);
  }
}
#endif
// E8M0 power-of-two scales as exact F32 bits for all e in 0..255 (0-ULP identical to ldexpf(1.0f, e - 128 / 127))
__device__ inline float e8m0_m128(uint32_t e) {
  return __uint_as_float(e >= 2u ? ((e - 1u) << 23) : (1u << (21u + e)));
}
__device__ inline float e8m0_m127(uint32_t e) {
  return __uint_as_float(e ? (e << 23) : (1u << 22));
}
__device__ inline float f16(uint32_t bits) { return __half2float(__ushort_as_half((unsigned short) bits)); }
__device__ inline float mul(float a, float b) { return __fmul_rn(a, b); }

template <Type T> __device__ void decode(const uint8_t* b, int k, float* v);

// d * x (wide 64-bit load of the 8 int8 codes: 0-ULP identical to byte loads)
template <> __device__ inline void decode<kQ8_0>(const uint8_t* b, int k, float* v) {
#if defined(__CUDACC__)
  const float d = f16(__ldg((const uint16_t*) b));
  const uint64_t q = ldg64_u(b + 2 + k * kChunk);
  const uint32_t q0 = (uint32_t) q, q1 = (uint32_t) (q >> 32);
#pragma unroll
  for (int j = 0; j < 4; j++) v[j] = mul((float) (int8_t) (q0 >> (8 * j)), d);
#pragma unroll
  for (int j = 0; j < 4; j++) v[4 + j] = mul((float) (int8_t) (q1 >> (8 * j)), d);
#else
  const float d = f16(ld16(b));
  uint64_t q;
  __builtin_memcpy(&q, b + 2 + k * kChunk, sizeof q);
  const int8_t* qs = (const int8_t*) &q;
#pragma unroll
  for (int j = 0; j < kChunk; j++) v[j] = mul((float) qs[j], d);
#endif
}

// (d * sc) * q - (dmin * m); 8 groups of 32, q 4 low bits from qs and a fifth from qh. a block is 176 bytes and
// every one 16-aligned (a tensor's data 32-aligned, its rows whole blocks): wide loads
template <> __device__ inline void decode<kQ5_K>(const uint8_t* b, int k, float* v) {
  const int g = k >> 2, l0 = (k & 3) * kChunk;
  const uint4 hdr = *(const uint4*) b;
  const uint32_t dd = hdr.x, s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
  const uint32_t sh = (uint32_t) ((g & 3) << 3);
  const int s = g < 4 ? (int) ((s0 >> sh) & 0x3Fu) : (int) (((s2 >> sh) & 0x0Fu) | (((s0 >> sh) >> 2) & 0x30u));
  const int m = g < 4 ? (int) ((s1 >> sh) & 0x3Fu) : (int) ((((s2 >> sh) >> 4) & 0x0Fu) | (((s1 >> sh) >> 2) & 0x30u));
  const float d = mul(f16(dd & 0xFFFF), (float) s), ndm = -mul(f16(dd >> 16), (float) m);
  const uint64_t qh = (*(const uint64_t*) (b + 16 + l0)) >> g;
  const uint64_t qs = (*(const uint64_t*) (b + 48 + (g >> 1) * 32 + l0)) >> (4 * (g & 1));
  const uint32_t qs_lo = (uint32_t) qs, qs_hi = (uint32_t) (qs >> 32);
  const uint32_t qh_lo = (uint32_t) qh, qh_hi = (uint32_t) (qh >> 32);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const int q0 = (int) ((qs_lo >> (8 * j)) & 0x0Fu) | (int) (((qh_lo >> (8 * j)) & 1u) << 4);
    const int q1 = (int) ((qs_hi >> (8 * j)) & 0x0Fu) | (int) (((qh_hi >> (8 * j)) & 1u) << 4);
    v[j] = fmaf(d, (float) q0, ndm);
    v[4 + j] = fmaf(d, (float) q1, ndm);
  }
}

// (d * sc) * q - (dmin * m); Q5_K's scales and layout without the fifth bit: 8 groups of 32, q the low (even group)
// or high (odd) nibbles of qs's 32 bytes a pair of groups. 144 bytes a block, every one 16-aligned: wide loads
template <> __device__ inline void decode<kQ4_K>(const uint8_t* b, int k, float* v) {
  const int g = k >> 2, l0 = (k & 3) * kChunk;
  const uint4 hdr = *(const uint4*) b;
  const uint32_t dd = hdr.x, s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
  const uint32_t sh = (uint32_t) ((g & 3) << 3);
  const int s = g < 4 ? (int) ((s0 >> sh) & 0x3Fu) : (int) (((s2 >> sh) & 0x0Fu) | (((s0 >> sh) >> 2) & 0x30u));
  const int m = g < 4 ? (int) ((s1 >> sh) & 0x3Fu) : (int) ((((s2 >> sh) >> 4) & 0x0Fu) | (((s1 >> sh) >> 2) & 0x30u));
  const float d = mul(f16(dd & 0xFFFF), (float) s), ndm = -mul(f16(dd >> 16), (float) m);
  const uint64_t qs = (*(const uint64_t*) (b + 16 + (g >> 1) * 32 + l0)) >> (4 * (g & 1));
  const uint32_t qs_lo = (uint32_t) qs, qs_hi = (uint32_t) (qs >> 32);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    v[j] = fmaf(d, (float) ((qs_lo >> (8 * j)) & 0x0Fu), ndm);
    v[4 + j] = fmaf(d, (float) ((qs_hi >> (8 * j)) & 0x0Fu), ndm);
  }
}

// d * q + m; 32 values, q the low (values 0 .. 15) or high (16 .. 31) nibbles of qs's 16 bytes and a fifth bit,
// value i's bit i of qh. 24 bytes a block, every one 8-aligned
template <> __device__ inline void decode<kQ5_1>(const uint8_t* b, int k, float* v) {
  const float d = f16(ld16(b)), m = f16(ld16(b + 2));
  const uint32_t qh = ld32(b + 4) >> (k * kChunk);
  const uint64_t qs = *(const uint64_t*) (b + 8 + (k % 2) * kChunk);
  for (int j = 0; j < kChunk; j++) {
    const int q = (int) ((qs >> (8 * j + 4 * (k / 2))) & 0x0F) | (int) (((qh >> j) & 1) << 4);
    v[j] = __fadd_rn(mul(d, (float) q), m);
  }
}

// Q5_K repacked (kQ5_KR): rows in tiles of 16 (the matmul's), a tile's block of 256 columns kQ5rTile bytes - the
// 16 rows' d and dmin (kQ5rHead: 4 B a row), then a segment a sub-block g of 32 columns (kQ5rSeg): the 32 slots of
// 16 values (slot half * 16 + r: row r's chunks 4g + half and 4g + 2 + half - a lane's two chunks of mm's one-token
// step) as 8 B of low nibbles (value i at nibble i) at slot * 8, their fifth bits (bit i) as 2 B at 256 + slot * 2,
// then each row's 6-bit (s, m) as 2 B at 320 + r * 2. 16 x 180 bytes a tile's block (+2.3%): a wave's loads of a step
// side by side, the scales unpacked once. the same (d * sc) * q - dmin * m: decode<kQ5_K>'s bits
constexpr int kQ5rRows = 16, kQ5rHead = kQ5rRows * 4, kQ5rSeg = 352, kQ5rTile = kQ5rRows * 180;
constexpr int kQ5rQh = 256, kQ5rSm = 320;
static_assert(kQ5rHead + 8 * kQ5rSeg == kQ5rTile, "a tile's block: its head and 8 segments");

// where a row's chunk c is - a block's bytes and the chunk in it (decode<T>'s b and k), in two halves: the row's base
// (a matvec keeps one a row) and its chunk's place from it. Q5_KR's base its tile's, the chunk its block's in it at
// (row % 16) * 32 + c's chunk in the block; any other type's the row's start and its block's
template <Type T>
__device__ inline const uint8_t* row_base(const uint8_t* w, uint32_t row, uint32_t cols) {
  using B = Block<T>;
  const uint64_t nb = cols / B::values;
  if constexpr (T == kQ5_KR) return w + (uint64_t) (row / kQ5rRows) * nb * kQ5rTile;
  else return w + (uint64_t) row * nb * B::bytes;
}

template <Type T>
__device__ inline const uint8_t* chunk_at(const uint8_t* base, uint32_t row, uint32_t c, int* k) {
  using B = Block<T>;
  constexpr int per = B::values / kChunk;
  if constexpr (T == kQ5_KR) {
    *k = (int) (row % kQ5rRows) * per + (int) (c % per);
    return base + (uint64_t) (c / per) * kQ5rTile;
  } else {
    (void) row;
    *k = (int) (c % per);
    return base + (uint64_t) (c / per) * B::bytes;
  }
}

template <Type T>
__device__ inline const uint8_t* at(const uint8_t* w, uint32_t row, uint32_t cols, uint32_t c, int* k) {
  if constexpr (T == kBF16R) {
    *k = 0;
    const uint32_t cpr = cols / kChunk;
    const uint32_t c_rot = (c + ((row & 15u) << 4)) & (cpr - 1u);
    return w + ((uint64_t) row * cpr + c_rot) * Block<kBF16R>::bytes;
  }
  return chunk_at<T>(row_base<T>(w, row, cols), row, c, k);
}

template <> __device__ inline void decode<kQ5_KR>(const uint8_t* b, int k, float* v) {
  const int r = k >> 5, c = k & 31, g = c >> 2, half = c & 1, gg = (c & 3) >> 1, slot = half * kQ5rRows + r;
  const uint8_t* seg = b + kQ5rHead + g * kQ5rSeg;
  const uint32_t dd = *(const uint32_t*) (b + r * 4);
  const uint32_t qs = *(const uint32_t*) (seg + slot * 8 + gg * 4);
  const uint32_t qh = seg[kQ5rQh + slot * 2 + gg], sm = ld16(seg + kQ5rSm + r * 2);
  const float d = mul(f16(dd & 0xFFFF), (float) (sm & 0xFF)), ndm = -mul(f16(dd >> 16), (float) (sm >> 8));
#pragma unroll
  for (int j = 0; j < kChunk; j++) {
    const int q = (int) ((qs >> (4 * j)) & 0x0F) | (int) (((qh >> j) & 1) << 4);
    v[j] = fmaf(d, (float) q, ndm);
  }
}

// (d * sc) * (q - 32); 16 scales of 16, q 4 bits from ql and 2 from qh
template <> __device__ inline void decode<kQ6_K>(const uint8_t* b, int k, float* v) {
  const uint8_t* ql = b;
  const uint8_t* qh = b + 128;
  const int8_t* sc = (const int8_t*) (b + 192);
  const float d0 = f16(ld16(b + 208));
  const int g = k / 4, h = g / 4, r = g % 4, l0 = (k % 4) * kChunk;
  const float d = mul(d0, (float) sc[(g * 32 + l0) / 16]);
  for (int j = 0; j < kChunk; j++) {
    const int l = l0 + j;
    const int lo = (ql[h * 64 + (r % 2) * 32 + l] >> (4 * (r / 2))) & 0x0F;
    const int hi = (qh[h * 32 + l] >> (2 * r)) & 0x03;
    v[j] = mul(d, (float) ((lo | hi << 4) - 32));
  }
}

// (d * (0.5 + s) * 0.25) * grid * sign; 8 groups of 32, each two words: 4 grid bytes, then 4 7-bit signs and s
template <> __device__ inline void decode<kIQ2_XXS>(const uint8_t* b, int k, float* v) {
#if defined(__CUDACC__)
  const uint8_t* q = b + 2 + (k >> 2) * 8;
  const uint32_t aux = (uint32_t) __ldg((const uint16_t*) (q + 4)) | ((uint32_t) __ldg((const uint16_t*) (q + 6)) << 16);
  const float db = mul(mul(f16(__ldg((const uint16_t*) b)), 0.5f + (float) (aux >> 28)), 0.25f);
  const uint64_t grid = __ldg(&kIq2xxsGrid[__ldg(q + (k & 3))]);
  const uint32_t signs = cuda_ksigns((aux >> (7 * (k & 3))) & 0x7Fu);
  cuda_iq2_unpack(grid, db, signs, v);
#else
  const uint8_t* q = b + 2 + (k / 4) * 8;
  const uint32_t aux = ld32(q + 4);
  const float db = mul(mul(f16(ld16(b)), 0.5f + (float) (aux >> 28)), 0.25f);
  const uint64_t grid = kIq2xxsGrid[q[k % 4]];
  const uint8_t signs = kKsigns[(aux >> (7 * (k % 4))) & 0x7F];
  for (int j = 0; j < kChunk; j++) {
    const float x = mul(db, (float) (uint8_t) (grid >> (8 * j)));
    v[j] = (signs >> j) & 1 ? -x : x;
  }
#endif
}

// as IQ2_XXS, a 16-bit word a chunk: 9 grid bits, 7 sign bits; a 4-bit scale every two chunks
template <> __device__ inline void decode<kIQ2_XS>(const uint8_t* b, int k, float* v) {
#if defined(__CUDACC__)
  const uint32_t q = __ldg((const uint16_t*) (b + 2 + 2 * k));
  const int s = (__ldg(b + 66 + (k >> 2)) >> (4 * ((k >> 1) & 1))) & 0x0F;
  const float db = mul(mul(f16(__ldg((const uint16_t*) b)), 0.5f + (float) s), 0.25f);
  const uint64_t grid = __ldg(&kIq2xsGrid[q & 511u]);
  const uint32_t signs = cuda_ksigns(q >> 9);
  cuda_iq2_unpack(grid, db, signs, v);
#else
  const uint32_t q = ld16(b + 2 + 2 * k);
  const int s = (b[66 + k / 4] >> (4 * ((k / 2) % 2))) & 0x0F;
  const float db = mul(mul(f16(ld16(b)), 0.5f + (float) s), 0.25f);
  const uint64_t grid = kIq2xsGrid[q & 511];
  const uint8_t signs = kKsigns[q >> 9];
  for (int j = 0; j < kChunk; j++) {
    const float x = mul(db, (float) (uint8_t) (grid >> (8 * j)));
    v[j] = (signs >> j) & 1 ? -x : x;
  }
#endif
}

// d * kvalues[q]; values 0-15 the low nibbles, 16-31 the high
template <> __device__ inline void decode<kIQ4_NL>(const uint8_t* b, int k, float* v) {
#if defined(__CUDACC__)
  const float d = f16(__ldg((const uint16_t*) b));
  const uint64_t q = ldg64_u(b + 2 + (k & 1) * kChunk);
  const uint32_t sh = 4u * (uint32_t) (k >> 1);
  const uint32_t b0 = cuda_iq4nl_bytes4((uint32_t) q >> sh) ^ 0x80808080u;
  const uint32_t b1 = cuda_iq4nl_bytes4((uint32_t) (q >> 32) >> sh) ^ 0x80808080u;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    v[j] = mul(d, cuda_s8x_to_f32(b0, j));
    v[4 + j] = mul(d, cuda_s8x_to_f32(b1, j));
  }
#else
  const float d = f16(ld16(b));
  const uint8_t* qs = b + 2 + (k % 2) * kChunk;
  for (int j = 0; j < kChunk; j++) v[j] = mul(d, (float) kIq4nlValues[(qs[j] >> (4 * (k / 2))) & 0x0F]);
#endif
}

// (d * (0.5 + s) * 0.5) * grid * sign; 8 groups of 32: 8 grid bytes (4 values each), and after the 64 a word a
// group - 4 7-bit signs, then s
template <> __device__ inline void decode<kIQ3_XXS>(const uint8_t* b, int k, float* v) {
#if defined(__CUDACC__)
  const uint32_t q16 = __ldg((const uint16_t*) (b + 2 + 2 * k));
  const uint8_t* ap = b + 66 + (k >> 2) * 4;
  const uint32_t aux = (uint32_t) __ldg((const uint16_t*) ap) | ((uint32_t) __ldg((const uint16_t*) (ap + 2)) << 16);
  const float db = mul(mul(f16(__ldg((const uint16_t*) b)), 0.5f + (float) (aux >> 28)), 0.5f);
  const uint32_t signs = cuda_ksigns((aux >> (7 * (k & 3))) & 0x7Fu);
  const uint32_t g0 = __ldg(&kIq3xxsGrid[q16 & 0xFFu]);
  const uint32_t g1 = __ldg(&kIq3xxsGrid[q16 >> 8]);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const float x0 = mul(db, cuda_u8_to_f32(g0, j));
    v[j] = __uint_as_float(__float_as_uint(x0) ^ (((signs >> j) & 1u) << 31));
    const float x1 = mul(db, cuda_u8_to_f32(g1, j));
    v[4 + j] = __uint_as_float(__float_as_uint(x1) ^ (((signs >> (4 + j)) & 1u) << 31));
  }
#else
  const uint8_t* q = b + 2 + (k / 4) * 8 + (k % 4) * 2;
  const uint32_t aux = ld32(b + 2 + 64 + (k / 4) * 4);
  const float db = mul(mul(f16(ld16(b)), 0.5f + (float) (aux >> 28)), 0.5f);
  const uint8_t signs = kKsigns[(aux >> (7 * (k % 4))) & 0x7F];
  for (int j = 0; j < kChunk; j++) {
    const float x = mul(db, (float) (uint8_t) (kIq3xxsGrid[q[j / 4]] >> (8 * (j % 4))));
    v[j] = (signs >> j) & 1 ? -x : x;
  }
#endif
}

// IQ3_S: (d * (2s + 1)) * grid * sign, every product exact in F32 (an f16's 11 bits, an odd 1 .. 31, a grid value 1 ..
// 15: 20 bits). 8 groups of 32: d, qs (64 low index bytes, two a chunk), qh (a byte a group: chunk c's two ninth bits at
// 2c, 2c + 1), signs (a byte a chunk), scales (a nibble a group)
constexpr int kIq3sQs = 2, kIq3sQh = 66, kIq3sSigns = 74, kIq3sScales = 106;
__device__ inline uint64_t iq3s_grid(const uint8_t* b, int k) {
#if defined(__CUDACC__)
  const uint32_t qh = __ldg(b + kIq3sQh + (k >> 2)) >> (2 * (k & 3));
  const uint32_t w = __ldg((const uint16_t*) (b + kIq3sQs + 2 * k));
  return (uint64_t) __ldg(&kIq3sGrid[(w & 0xFFu) | ((qh & 1u) << 8)]) |
         ((uint64_t) __ldg(&kIq3sGrid[(w >> 8) | ((qh & 2u) << 7)]) << 32);
#else
  const uint32_t qh = b[kIq3sQh + k / 4] >> (2 * (k % 4));
  const uint32_t w = ld16(b + kIq3sQs + 2 * k);
  return (uint64_t) kIq3sGrid[(w & 0xFFu) | (qh & 1u) << 8] | (uint64_t) kIq3sGrid[(w >> 8) | (qh & 2u) << 7] << 32;
#endif
}
__device__ inline int iq3s_s21(const uint8_t* b, int g) {
#if defined(__CUDACC__)
  return 2 * ((__ldg(b + kIq3sScales + (g >> 1)) >> (4 * (g & 1))) & 0x0F) + 1;
#else
  return 2 * ((b[kIq3sScales + g / 2] >> (4 * (g % 2))) & 0x0F) + 1;
#endif
}
template <> __device__ inline void decode<kIQ3_S>(const uint8_t* b, int k, float* v) {
#if defined(__CUDACC__)
  const float db = mul(f16(__ldg((const uint16_t*) b)), (float) iq3s_s21(b, k >> 2));
  const uint32_t qh = __ldg(b + kIq3sQh + (k >> 2)) >> (2 * (k & 3));
  const uint32_t w = __ldg((const uint16_t*) (b + kIq3sQs + 2 * k));
  const uint32_t g0 = __ldg(&kIq3sGrid[(w & 0xFFu) | ((qh & 1u) << 8)]);
  const uint32_t g1 = __ldg(&kIq3sGrid[(w >> 8) | ((qh & 2u) << 7)]);
  const uint32_t signs = __ldg(b + kIq3sSigns + k);
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const float x0 = mul(db, cuda_u8_to_f32(g0, j));
    v[j] = __uint_as_float(__float_as_uint(x0) ^ (((signs >> j) & 1u) << 31));
    const float x1 = mul(db, cuda_u8_to_f32(g1, j));
    v[4 + j] = __uint_as_float(__float_as_uint(x1) ^ (((signs >> (4 + j)) & 1u) << 31));
  }
#else
  const float db = mul(f16(ld16(b)), (float) iq3s_s21(b, k / 4));
  const uint64_t grid = iq3s_grid(b, k);
  const uint8_t signs = b[kIq3sSigns + k];
  for (int j = 0; j < kChunk; j++) {
    const float x = mul(db, (float) (uint8_t) (grid >> (8 * j)));
    v[j] = (signs >> j) & 1 ? -x : x;
  }
#endif
}

// (d * (ls - 32)) * IQ4_NL's value; 8 groups of 32, each a 6-bit ls (its low 4 bits a nibble of bytes 4 .. 7, its
// high 2 of the 16-bit word at 2), its values IQ4_NL's layout in 16 bytes
template <> __device__ inline void decode<kIQ4_XS>(const uint8_t* b, int k, float* v) {
#if defined(__CUDACC__)
  const int g = k >> 2, j0 = (k & 3) * kChunk;
  const uint64_t hdr = __ldg((const uint64_t*) b);  // 136 B/block: every block 8-byte aligned
  const uint32_t d_bits = (uint32_t) hdr & 0xFFFFu;
  const uint32_t qh = (uint32_t) (hdr >> 16);
  const uint32_t sl = (uint32_t) (hdr >> 32);
  const int ls = (int) (((sl >> (4 * g)) & 0x0Fu) | (((qh >> (2 * g)) & 0x03u) << 4));
  const float dl = mul(f16(d_bits), (float) (ls - 32));
  const uint64_t q = __ldg((const uint64_t*) (b + 8 + 16 * g + (j0 & 8)));
  const uint32_t sh = 4u * (uint32_t) (j0 >> 4);
  const uint32_t b0 = cuda_iq4nl_bytes4((uint32_t) q >> sh) ^ 0x80808080u;
  const uint32_t b1 = cuda_iq4nl_bytes4((uint32_t) (q >> 32) >> sh) ^ 0x80808080u;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    v[j] = mul(dl, cuda_s8x_to_f32(b0, j));
    v[4 + j] = mul(dl, cuda_s8x_to_f32(b1, j));
  }
#else
  const int g = k / 4, j0 = (k % 4) * kChunk;
  const int ls = ((b[4 + g / 2] >> (4 * (g % 2))) & 0x0F) | ((ld16(b + 2) >> (2 * g)) & 0x03) << 4;
  const float dl = mul(f16(ld16(b)), (float) (ls - 32));
  const uint8_t* qs = b + 8 + 16 * g + j0 % 16;
  for (int j = 0; j < kChunk; j++) v[j] = mul(dl, (float) kIq4nlValues[(qs[j] >> (4 * (j0 / 16))) & 0x0F]);
#endif
}

// d * (code - 8): IQ4_NL's layout (values 0-15 the low nibbles, 16-31 the high), the code itself for its table - an
// f16 times a 4-bit integer, exact in F32 (ggml's dequantize_row_q4_0); wide 64-bit load, 0-ULP identical to byte loads
template <> __device__ inline void decode<kQ4_0>(const uint8_t* b, int k, float* v) {
  const float d = f16(ld16(b));
#if defined(__CUDACC__)
  const uint64_t q = ldg64_u(b + 2 + (k % 2) * kChunk);
#else
  const uint64_t q = ld64_u(b + 2 + (k % 2) * kChunk);
#endif
  const uint32_t sh = 4 * (k / 2);
  const uint32_t w0 = ((uint32_t) q >> sh) & 0x0F0F0F0Fu;
  const uint32_t w1 = ((uint32_t) (q >> 32) >> sh) & 0x0F0F0F0Fu;
#pragma unroll
  for (int j = 0; j < 4; j++) v[j] = mul(d, (float) ((int) ((w0 >> (8 * j)) & 0x0Fu) - 8));
#pragma unroll
  for (int j = 0; j < 4; j++) v[4 + j] = mul(d, (float) ((int) ((w1 >> (8 * j)) & 0x0Fu) - 8));
}

// d * q + m: 32 values, f16 d, f16 m, 16 bytes of 4-bit codes (values 0-15 low nibbles, 16-31 high), 20 bytes/block
template <> __device__ inline void decode<kQ4_1>(const uint8_t* b, int k, float* v) {
  const float d = f16(ld16(b)), m = f16(ld16(b + 2));
  const uint64_t q = ld64_u(b + 4 + (k % 2) * kChunk);
  const uint32_t sh = 4 * (k / 2);
  const uint32_t w0 = ((uint32_t) q >> sh) & 0x0F0F0F0Fu;
  const uint32_t w1 = ((uint32_t) (q >> 32) >> sh) & 0x0F0F0F0Fu;
#pragma unroll
  for (int j = 0; j < 4; j++) v[j] = __fadd_rn(mul(d, (float) ((w0 >> (8 * j)) & 0x0Fu)), m);
#pragma unroll
  for (int j = 0; j < 4; j++) v[4 + j] = __fadd_rn(mul(d, (float) ((w1 >> (8 * j)) & 0x0Fu)), m);
}

// d * (code - 1): 64 values, an f16 then 2-bit codes, value i bits 2 (i % 4) of byte i / 4
template <> __device__ inline void decode<kQ2_0>(const uint8_t* b, int k, float* v) {
#if defined(__CUDACC__)
  const float d = f16(__ldg((const uint16_t*) b));
  const float v0 = mul(d, -1.0f), v1 = mul(d, 0.0f), v2 = d, v3 = mul(d, 2.0f);
  const uint32_t q16 = __ldg((const uint16_t*) (b + 2 + 2 * k));
#pragma unroll
  for (int j = 0; j < kChunk; j++) {
    const uint32_t c = (q16 >> (2 * j)) & 3u;
    v[j] = (c & 2u) ? ((c & 1u) ? v3 : v2) : ((c & 1u) ? v1 : v0);
  }
#else
  const float d = f16(ld16(b));
  const uint8_t* qs = b + 2 + 2 * k;
  for (int j = 0; j < kChunk; j++) v[j] = mul(d, (float) (((qs[j / 4] >> (2 * (j % 4))) & 0x03) - 1));
#endif
}

// (d * sc) * q - (dmin * m); 16 groups of 16, each a byte of scales (sc its low nibble, m its high), q 2 bits:
// value i's of byte qs[32 (i / 128) + i % 32] at shift 2 ((i % 128) / 32). bytes: scales (16), qs (64), d, dmin.
// the products exact in F32 (an f16 times 4 bits, times 2): the subtract alone rounds, as numpy's
template <> __device__ inline void decode<kQ2_K>(const uint8_t* b, int k, float* v) {
#if defined(__CUDACC__)
  const int g = k >> 1, l0 = (k & 3) * kChunk, shift = 2 * ((k & 15) >> 2);
  const uint32_t dd = __ldg((const uint32_t*) (b + 80));  // 84 B/block: every block 4-byte aligned
  const uint32_t sc = __ldg(b + g);
  const float dl = mul(f16(dd & 0xFFFFu), (float) (sc & 0x0Fu));
  const float ml = mul(f16(dd >> 16), (float) (sc >> 4));
  const float t0 = __fsub_rn(mul(dl, 0.0f), ml);
  const float t1 = __fsub_rn(dl, ml);
  const float t2 = __fsub_rn(mul(dl, 2.0f), ml);
  const float t3 = __fsub_rn(mul(dl, 3.0f), ml);
  const uint32_t* qp = (const uint32_t*) (b + 16 + 32 * (k >> 4) + l0);
  const uint32_t q0 = __ldg(qp) >> shift, q1 = __ldg(qp + 1) >> shift;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const uint32_t c0 = (q0 >> (8 * j)) & 3u;
    v[j] = (c0 & 2u) ? ((c0 & 1u) ? t3 : t2) : ((c0 & 1u) ? t1 : t0);
    const uint32_t c1 = (q1 >> (8 * j)) & 3u;
    v[4 + j] = (c1 & 2u) ? ((c1 & 1u) ? t3 : t2) : ((c1 & 1u) ? t1 : t0);
  }
#else
  const int g = k / 2, l0 = (k % 4) * kChunk, shift = 2 * ((k % 16) / 4);
  const uint8_t* qs = b + 16 + 32 * (k / 16) + l0;
  const float dl = mul(f16(ld16(b + 80)), (float) (b[g] & 0x0F));
  const float ml = mul(f16(ld16(b + 82)), (float) (b[g] >> 4));
  for (int j = 0; j < kChunk; j++) v[j] = __fsub_rn(mul(dl, (float) ((qs[j] >> shift) & 0x03)), ml);
#endif
}

// ggml's dequantize_row_q3_K: 16 groups of 16, value i = d * (sc - 32) * (q - (hm ? 0 : 4)) - q 2 bits of byte
// qs[32 (i / 128) + i % 32] at shift 2 ((i % 128) / 32), its high bit hmask[i % 32]'s bit 4 (i / 128) + (i % 128) / 32
// set (else 4 off); sc the group's 6 bits (low 4 a nibble of scales[0..7], high 2 of scales[8..11]). bytes: hmask
// (32), qs (64), scales (12), d. every product exact in F32 (an f16 times 6 bits times 3): the order changes no bit
template <> __device__ inline void decode<kQ3_K>(const uint8_t* b, int k, float* v) {
#if defined(__CUDACC__)
  const int n = k >> 4, r = k & 15, j = r >> 2, sub = (r >> 1) & 1, l0 = (r & 1) * kChunk;
  const int g = 8 * n + 2 * j + sub, grp = g >> 2, w = g & 3;
  const uint8_t* sc = b + 96;
  const int low = (__ldg(sc + ((grp & 1) ? (4 + w) : w)) >> ((grp & 2) ? 4 : 0)) & 0x0F;
  const int sc6 = low | (((__ldg(sc + 8 + w) >> (2 * grp)) & 0x03) << 4);
  const float dl = mul(f16(__ldg((const uint16_t*) (b + 108))), (float) (sc6 - 32));
  const uint64_t qs64 = ldg64_u(b + 32 + 32 * n + 16 * sub + l0);
  const uint64_t hm64 = ldg64_u(b + 16 * sub + l0);
  const int bit = 4 * n + j;
  const uint32_t q0 = (((uint32_t) qs64 >> (2 * j)) & 0x03030303u) | ((((uint32_t) hm64 >> bit) & 0x01010101u) << 2);
  const uint32_t q1 =
      (((uint32_t) (qs64 >> 32) >> (2 * j)) & 0x03030303u) | ((((uint32_t) (hm64 >> 32) >> bit) & 0x01010101u) << 2);
#pragma unroll
  for (int jj = 0; jj < 4; jj++) {
    v[jj] = mul(dl, __uint_as_float(__byte_perm(q0, 0x4B00u, 0x5440u | (uint32_t) jj)) - 8388612.0f);
    v[4 + jj] = mul(dl, __uint_as_float(__byte_perm(q1, 0x4B00u, 0x5440u | (uint32_t) jj)) - 8388612.0f);
  }
#else
  const int i0 = k * kChunk, n = i0 / 128, r = i0 % 128, j = r / 32, sub = (r % 32) / 16, l0 = r % 16;
  const int g = 8 * n + 2 * j + sub, grp = g / 4, w = g % 4;
  const uint8_t* sc = b + 96;
  const int low = (grp & 1 ? sc[4 + w] : sc[w]) >> (grp & 2 ? 4 : 0) & 0x0F;
  const int sc6 = low | ((sc[8 + w] >> (2 * grp)) & 0x03) << 4;
  const float dl = mul(f16(ld16(b + 108)), (float) (sc6 - 32));
  const uint8_t* qs = b + 32 + 32 * n + 16 * sub + l0;
  const uint8_t* hm = b + 16 * sub + l0;
  const int bit = 4 * n + j;
  for (int jj = 0; jj < kChunk; jj++)
    v[jj] = mul(dl, (float) (((qs[jj] >> (2 * j)) & 0x03) - ((hm[jj] >> bit) & 1 ? 0 : 4)));
#endif
}

// DSpark's experts: an E8M0 scale e (2^(e - 128), exact at every e: the low ones subnormal), then E2M1 codes as
// IQ4_NL lays them out (value j < 16 byte j's low nibble, 16 + j its high), worth E2M1 doubled {0, 1, 2, 3, 4, 6, 8,
// 12} and their negatives
template <> __device__ inline void decode<kMXFP4>(const uint8_t* b, int k, float* v) {
#if defined(__CUDACC__)
  const float d = e8m0_m128(__ldg(b));
  const uint64_t q = ldg64_u(b + 1 + (k & 1) * kChunk);
  const uint32_t sh = 4u * (uint32_t) (k >> 1);
  const uint32_t b0 = cuda_mxfp4_bytes4((uint32_t) q >> sh) ^ 0x80808080u;
  const uint32_t b1 = cuda_mxfp4_bytes4((uint32_t) (q >> 32) >> sh) ^ 0x80808080u;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    v[j] = mul(d, cuda_s8x_to_f32(b0, j));
    v[4 + j] = mul(d, cuda_s8x_to_f32(b1, j));
  }
#else
  const float d = e8m0_m128(b[0]);
  const uint8_t* qs = b + 1 + (k % 2) * kChunk;
  for (int j = 0; j < kChunk; j++) v[j] = mul(d, (float) kMxfp4Values[(qs[j] >> (4 * (k / 2))) & 0x0F]);
#endif
}

// NVFP4 (ggml 40): 4 UE4M3 scales (sub-block s: values 16s .. 16s + 15), then 32 bytes - sub-block s's value j in byte
// 4 + 8s + j's low nibble, value j + 8 its high one; ggml's dequantize_row_nvfp4: E2M1 doubled (kMxfp4Values) times
// half the scale, the scale's sign bit not read and the code 0x7F zero (rnd::ue4m3_value). every product exact (an
// E2M1 code's 2 bits by a scale's 4: 6 significant bits). a tensor's own scale is not the block's: applied by the role
// that reads it (one a tensor, or one an expert)
template <> __device__ inline void decode<kNVFP4>(const uint8_t* b, int k, float* v) {
  const float d = mul(rnd::ue4m3_value(b[k / 2]), 0.5f);
  const uint8_t* qs = b + 4 + (k / 2) * kChunk;
  for (int j = 0; j < kChunk; j++) v[j] = mul(d, (float) kMxfp4Values[(qs[j] >> (4 * (k % 2))) & 0x0F]);
}

// unsloth's Engram tables: an E8M0 scale e (2^(e - 127)), then 32 E4M3 codes, value j byte 1 + j (a code 0x7F / 0xFF
// NaN, as torch's float8_e4m3fn); each product exact (4 significant bits, the smallest 2^-136: no rounding)
template <> __device__ inline void decode<kMXFP8>(const uint8_t* b, int k, float* v) {
#if defined(__CUDACC__)
  const float d = e8m0_m127(__ldg(b));
  const uint64_t q64 = ldg64_u(b + 1 + k * kChunk);
  const uint32_t q0 = (uint32_t) q64, q1 = (uint32_t) (q64 >> 32);
  float f0, f1;
  rnd::e4m3x2_to_f32((uint16_t) q0, f0, f1), v[0] = mul(d, f0), v[1] = mul(d, f1);
  rnd::e4m3x2_to_f32((uint16_t) (q0 >> 16), f0, f1), v[2] = mul(d, f0), v[3] = mul(d, f1);
  rnd::e4m3x2_to_f32((uint16_t) q1, f0, f1), v[4] = mul(d, f0), v[5] = mul(d, f1);
  rnd::e4m3x2_to_f32((uint16_t) (q1 >> 16), f0, f1), v[6] = mul(d, f0), v[7] = mul(d, f1);
#else
  const float d = e8m0_m127(b[0]);
  const uint64_t q = ld64_u(b + 1 + k * kChunk);
  const uint32_t w0 = (uint32_t) q, w1 = (uint32_t) (q >> 32);
#pragma unroll
  for (int j = 0; j < 4; j++) v[j] = mul(d, rnd::e4m3_value((w0 >> (8 * j)) & 0xFFu));
#pragma unroll
  for (int j = 0; j < 4; j++) v[4 + j] = mul(d, rnd::e4m3_value((w1 >> (8 * j)) & 0xFFu));
#endif
}

// FP8_128 (id 60): 128 values, 4-byte F32 scale then 128 E4M3FN codes (132 bytes, 4-byte aligned): lossless 1x128
// block-scaled FP8 matching PyTorch float8_e4m3fn * float32 weight_scale_inv
#if !defined(__CUDACC__)
// Exact branchless E4M3FN -> f16*2^-8 -> v_pk_mul_f16(*256) -> F32 * d SWAR decode on HIP:
// every finite E4M3 code (normal, subnormal, +-0) shifted 7 into an f16 is exact value * 2^-8; NaN codes (0x7F/0xFF)
// set bit 14 and drop the sign and payload (0x7E00, the NaN e4m3_value and decode_h give); one packed f16 multiply by
// 256.0h produces exact e4m3_value(c) in f16 for all 256 codes, then __half2float * d matches d * rnd::e4m3_value(c)
// bit-for-bit with zero branches (test_decode_run_gpu).
__device__ inline void fp8_128_decode_hip(uint32_t du, uint32_t q0, uint32_t q1, float* v) {
  using h2v = gl_h2;
  const h2v s256 = {(gl_f16) 256.0f, (gl_f16) 256.0f};
  const float d = __uint_as_float(du);
#pragma unroll
  for (int w = 0; w < 2; w++) {
    const uint32_t q = w ? q1 : q0;
#pragma unroll
    for (int p = 0; p < 2; p++) {
      const uint32_t u = gl_perm(0, q, p ? 0x0C030C02u : 0x0C010C00u);
      const uint32_t nan = ((u & 0x007F007Fu) + 0x00010001u) & 0x00800080u;
      const uint32_t fix = nan * 0x183u;  // a NaN half's bits 7, 8, 14, 15: payload and sign cleared, bit 14 set
      const uint32_t fin = (u + (u & 0x00800080u)) << 7;  // the code's 7 bits to 7 .. 13, its sign to 15
      const uint32_t hp = (fix & 0x40004000u) | (~fix & fin);
      const h2v h2 = gl_bit_cast<h2v>(hp) * s256;
      v[4 * w + 2 * p] = mul(d, (float) h2[0]);
      v[4 * w + 2 * p + 1] = mul(d, (float) h2[1]);
    }
  }
}
#endif

template <> __device__ inline void decode<kFP8_128>(const uint8_t* b, int k, float* v) {
#if defined(__CUDACC__)
  const float d = __uint_as_float(__ldg((const uint32_t*) b));
  const uint32_t q0 = __ldg((const uint32_t*) (b + 4 + k * kChunk));
  const uint32_t q1 = __ldg((const uint32_t*) (b + 8 + k * kChunk));
  float f0, f1;
  rnd::e4m3x2_to_f32((uint16_t) q0, f0, f1), v[0] = mul(d, f0), v[1] = mul(d, f1);
  rnd::e4m3x2_to_f32((uint16_t) (q0 >> 16), f0, f1), v[2] = mul(d, f0), v[3] = mul(d, f1);
  rnd::e4m3x2_to_f32((uint16_t) q1, f0, f1), v[4] = mul(d, f0), v[5] = mul(d, f1);
  rnd::e4m3x2_to_f32((uint16_t) (q1 >> 16), f0, f1), v[6] = mul(d, f0), v[7] = mul(d, f1);
#else
  const uint32_t du = *(const uint32_t*) b;
  const uint64_t q = ld64_u(b + 4 + k * kChunk);
  fp8_128_decode_hip(du, (uint32_t) q, (uint32_t) (q >> 32), v);
#endif
}

// Q4_128 (id 61): 128 values, 4-byte F32 scale then 64 bytes = four 16-byte Q4_0 split-nibble sub-blocks (68 bytes,
// 4-byte aligned): lossless gs=128 symmetric INT4 matching (nibble - 8) * scale
template <> __device__ inline void decode<kQ4_128>(const uint8_t* b, int k, float* v) {
#if defined(__CUDACC__)
  const float d = __uint_as_float(__ldg((const uint32_t*) b));
#else
  const float d = __uint_as_float(*(const uint32_t*) b);
#endif
  const int sub = k >> 2, c = k & 3;
  const uint32_t* qp = (const uint32_t*) (b + 4 + sub * 16 + (c & 1) * kChunk);
  const uint32_t sh = 4u * (uint32_t) (c >> 1);
#if defined(__CUDACC__)
  const uint32_t w0 = (__ldg(qp) >> sh) & 0x0F0F0F0Fu;
  const uint32_t w1 = (__ldg(qp + 1) >> sh) & 0x0F0F0F0Fu;
#else
  const uint32_t w0 = (qp[0] >> sh) & 0x0F0F0F0Fu;
  const uint32_t w1 = (qp[1] >> sh) & 0x0F0F0F0Fu;
#endif
#pragma unroll
  for (int j = 0; j < 4; j++) v[j] = mul(d, (float) ((int) ((w0 >> (8 * j)) & 0x0Fu) - 8));
#pragma unroll
  for (int j = 0; j < 4; j++) v[4 + j] = mul(d, (float) ((int) ((w1 >> (8 * j)) & 0x0Fu) - 8));
}

// (d * (2s + 1)) * (grid + delta); d an f16 in the top nibbles of the four scale words, a 3-bit s each 16 values
// IQ2_XS's sums with a grid of 1024 and the signs stored: d, qs (32 index bytes), signs (32), qh (2 high index bits
// for each 8), scales (a nibble for each 16)
template <> __device__ inline void decode<kIQ2_S>(const uint8_t* b, int k, float* v) {
#if defined(__CUDACC__)
  const int s = (__ldg(b + 74 + (k >> 2)) >> (4 * ((k >> 1) & 1))) & 0x0F;
  const float db = mul(mul(f16(__ldg((const uint16_t*) b)), 0.5f + (float) s), 0.25f);
  const uint32_t idx = __ldg(b + 2 + k) | (((__ldg(b + 66 + (k >> 2)) >> (2 * (k & 3))) & 0x03u) << 8);
  const uint64_t grid = __ldg(&kIq2sGrid[idx]);
  const uint32_t signs = __ldg(b + 34 + k);
  cuda_iq2_unpack(grid, db, signs, v);
#else
  const int s = (b[74 + k / 4] >> (4 * ((k / 2) % 2))) & 0x0F;
  const float db = mul(mul(f16(ld16(b)), 0.5f + (float) s), 0.25f);
  const uint64_t grid = kIq2sGrid[b[2 + k] | ((b[66 + k / 4] >> (2 * (k % 4))) & 0x03) << 8];
  const uint8_t signs = b[34 + k];
  for (int j = 0; j < kChunk; j++) {
    const float x = mul(db, (float) (uint8_t) (grid >> (8 * j)));
    v[j] = (signs >> j) & 1 ? -x : x;
  }
#endif
}
// IQ1_M's grid with one scale and delta for each 32: d, qs (32 low index bytes), qh (a u16 for each 32: 3 high index
// bits for each 8, the scale in bits 12-14, the delta's sign in bit 15)
template <> __device__ inline void decode<kIQ1_S>(const uint8_t* b, int k, float* v) {
#if defined(__CUDACC__)
  const uint32_t h = __ldg((const uint16_t*) (b + 34 + 2 * (k >> 2)));
  const float dl = mul(f16(__ldg((const uint16_t*) b)), (float) (2 * ((h >> 12) & 0x07u) + 1));
  const float delta = (h & 0x8000u) ? -kIq1Delta : kIq1Delta;
  const uint64_t grid = __ldg(&kIq1sGrid[__ldg(b + 2 + k) | (((h >> (3 * (k & 3))) & 0x07u) << 8)]);
  cuda_iq1_unpack(grid, dl, delta, v);
#else
  const uint32_t h = ld16(b + 34 + 2 * (k / 4));
  const float dl = mul(f16(ld16(b)), (float) (2 * ((h >> 12) & 0x07) + 1));
  const float delta = h & 0x8000 ? -kIq1Delta : kIq1Delta;
  const uint64_t grid = kIq1sGrid[b[2 + k] | ((h >> (3 * (k % 4))) & 0x07) << 8];
  for (int j = 0; j < kChunk; j++) v[j] = mul(dl, (float) (int8_t) (grid >> (8 * j)) + delta);
#endif
}
template <> __device__ inline void decode<kIQ1_M>(const uint8_t* b, int k, float* v) {
#if defined(__CUDACC__)
  const uint64_t sc = __ldg((const uint64_t*) (b + 48));  // a block is 56 bytes, every one 8-aligned
  const uint32_t sc_lo = (uint32_t) sc, sc_hi = (uint32_t) (sc >> 32);
  const uint32_t d_bits = ((sc_lo >> 12) & 0x000Fu) | ((sc_lo >> 24) & 0x00F0u) | ((sc_hi >> 4) & 0x0F00u) |
                          ((sc_hi >> 16) & 0xF000u);
  const uint32_t sw = (k & 16) ? sc_hi : sc_lo;
  const int s = (int) ((sw >> (((k >> 3) & 1) * 16 + 3 * ((k >> 1) & 3))) & 0x07u);
  const float dl = mul(f16(d_bits), (float) (2 * s + 1));
  const uint32_t h = (__ldg(b + 32 + (k >> 1)) >> (4 * (k & 1))) & 0x0Fu;
  const float delta = (h & 0x08u) ? -kIq1Delta : kIq1Delta;
  const uint64_t grid = __ldg(&kIq1sGrid[__ldg(b + k) | ((h & 0x07u) << 8)]);
  cuda_iq1_unpack(grid, dl, delta, v);
#else
  const uint8_t* qs = b;
  const uint8_t* qh = b + 32;
  const uint64_t sc = *(const uint64_t*) (b + 48);  // a block is 56 bytes, every one 8-aligned
  const uint32_t s0 = (uint32_t) sc & 0xFFFF, s1 = (uint32_t) (sc >> 16) & 0xFFFF;
  const uint32_t s2 = (uint32_t) (sc >> 32) & 0xFFFF, s3 = (uint32_t) (sc >> 48);
  const float d = f16((s0 >> 12) | ((s1 >> 8) & 0x00F0) | ((s2 >> 4) & 0x0F00) | (s3 & 0xF000));
  const int s = (int) ((sc >> (16 * (k / 8) + 3 * ((k / 2) % 4))) & 0x07);
  const float dl = mul(d, (float) (2 * s + 1));
  const uint32_t h = (qh[k / 2] >> (4 * (k % 2))) & 0x0F;
  const float delta = h & 0x08 ? -kIq1Delta : kIq1Delta;
  const uint64_t grid = kIq1sGrid[qs[k] | (h & 0x07) << 8];
#pragma unroll
  for (int j = 0; j < kChunk; j++) v[j] = mul(dl, (float) (int8_t) (grid >> (8 * j)) + delta);
#endif
}

// upstream's F8_E4M3: a byte a value, no scale (a code 0x7F / 0xFF NaN, as torch's float8_e4m3fn); exact
template <> __device__ inline void decode<kF8_E4M3>(const uint8_t* b, int k, float* v) {
  const uint8_t* p = b + k * kChunk;
#if defined(__CUDACC__)
  const uint64_t q64 = ldg64_u(p);
  const uint32_t q0 = (uint32_t) q64, q1 = (uint32_t) (q64 >> 32);
  rnd::e4m3x2_to_f32((uint16_t) q0, v[0], v[1]);
  rnd::e4m3x2_to_f32((uint16_t) (q0 >> 16), v[2], v[3]);
  rnd::e4m3x2_to_f32((uint16_t) q1, v[4], v[5]);
  rnd::e4m3x2_to_f32((uint16_t) (q1 >> 16), v[6], v[7]);
#else
  for (int j = 0; j < kChunk; j++) v[j] = rnd::e4m3_value(p[j]);
#endif
}

// the top half of an F32; 8 values a chunk like the others (1x 128-bit coalesced load when aligned, 0-ULP identical)
template <> __device__ inline void decode<kBF16>(const uint8_t* b, int k, float* v) {
  const uint8_t* p = b + 2 * k * kChunk;
#if defined(__CUDACC__)
  const uint4 w = __ldg((const uint4*) p);
  v[0] = __uint_as_float((w.x & 0xFFFFu) << 16);
  v[1] = __uint_as_float(w.x & 0xFFFF0000u);
  v[2] = __uint_as_float((w.y & 0xFFFFu) << 16);
  v[3] = __uint_as_float(w.y & 0xFFFF0000u);
  v[4] = __uint_as_float((w.z & 0xFFFFu) << 16);
  v[5] = __uint_as_float(w.z & 0xFFFF0000u);
  v[6] = __uint_as_float((w.w & 0xFFFFu) << 16);
  v[7] = __uint_as_float(w.w & 0xFFFF0000u);
#else
  if (((uintptr_t) p & 15u) == 0u) {
    const uint4 w = *(const uint4*) p;
    v[0] = __uint_as_float((w.x & 0xFFFFu) << 16);
    v[1] = __uint_as_float(w.x & 0xFFFF0000u);
    v[2] = __uint_as_float((w.y & 0xFFFFu) << 16);
    v[3] = __uint_as_float(w.y & 0xFFFF0000u);
    v[4] = __uint_as_float((w.z & 0xFFFFu) << 16);
    v[5] = __uint_as_float(w.z & 0xFFFF0000u);
    v[6] = __uint_as_float((w.w & 0xFFFFu) << 16);
    v[7] = __uint_as_float(w.w & 0xFFFF0000u);
  } else {
#pragma unroll
    for (int j = 0; j < kChunk; j++) v[j] = __uint_as_float(ld16(p + 2 * j) << 16);
  }
#endif
}
template <> __device__ inline void decode<kBF16R>(const uint8_t* b, int k, float* v) { decode<kBF16>(b, k, v); }

template <> __device__ inline void decode<kF32>(const uint8_t* b, int k, float* v) {
  const uint8_t* p = b + 4 * (k * kChunk);
  if (((uintptr_t) p & 15u) == 0u) {
    const float4* fp = (const float4*) p;
    const float4 a = fp[0], c = fp[1];
    v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
    v[4] = c.x, v[5] = c.y, v[6] = c.z, v[7] = c.w;
  } else {
    for (int j = 0; j < kChunk; j++) v[j] = __uint_as_float(ld32(p + 4 * j));
  }
}

}  // namespace quant
