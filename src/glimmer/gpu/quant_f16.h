/* SPDX-License-Identifier: MIT */
// f16 weight decoders for WMMA prompt matmuls (mm.h, mm_group.h, quant.hip): split from quant.h so TUs that only
// need F32 decode<T> (ops.hip, mv.hip, q8.hip, q4x_*.hip) do not carry f16 decoders or duplicate __constant__ tables.
#pragma once
#include "quant.h"

namespace quant {

// a chunk as the f16s the matmul's WMMA reads: each value decode<T>'s, rounded to f16 (nearest, ties to even) - the
// same bits by either path below
using h8 = gl_h8;
using u4 = gl_u4;

// the F32 value first, then f16: the compiler would fuse decode's last product and the rounding into one
// v_fma_mixlo_f16 (a * b + 0, rounded once to f16), which is a value of its own - +0 for a -0, and for Q6_K's 25-bit
// products not round(round(x)). the empty asm keeps them two; not volatile, so the schedule around it stays free
template <Type T>
__device__ inline h8 decode_h(const uint8_t* b, int k) {
  float v[kChunk];
  decode<T>(b, k, v);
  h8 h;
  for (int j = 0; j < kChunk; j++) {
    gl_keep(v[j]);
    h[j] = (gl_f16) v[j];
  }
  return h;
}

// NVFP4 as f16, decode<kNVFP4>'s bits with fewer operations: E2M1's doubled values (0, 1, 2, 3, 4, 6, 8, 12) are
// f16s whose low byte is 0 - a chunk's 8 codes' high bytes from an 8-entry table by permutes, a negative code's sign
// or'd (but a zero's: the table's -0 code is +0), then the halves times the scale as f16 pairs. every product is exact
// in f16 (6 significant bits; |x| 2^-10 .. 2688) as decode's is in F32, so the same value rounded once: its bits
constexpr uint32_t kNvfp4HiLo = 0x42403C00u, kNvfp4HiHi = 0x4A484644u;  // 0, 1, 2, 3 | 4, 6, 8, 12: f16 high bytes
__device__ inline uint32_t nvfp4_high_bytes(uint32_t codes) {  // 4 bytes' low nibbles as their values' f16 high bytes
  const uint32_t mag = codes & 0x07070707u, nonzero = (mag + 0x7F7F7F7Fu) & 0x80808080u;
  return gl_perm(kNvfp4HiHi, kNvfp4HiLo, mag) | ((codes & 0x08080808u) << 4 & nonzero);
}
// a chunk's raw words (its 16 values' scale byte, the two words of their 8 code bytes) and their decode apart: the
// loads where the caller has them (mm's one-tile NVFP4: a block's words whole) - decode_h is the two in turn
struct Nvfp4Raw {
  uint32_t s, q0, q1;
  int k;
};
__device__ inline h8 nvfp4_h(const Nvfp4Raw& r) {
  using h2v = gl_h2;
  const gl_f16 d = (gl_f16) mul(rnd::ue4m3_value((uint8_t) r.s), 0.5f);  // exact: a 4-bit scale's half
  const h2v dd = {d, d};
  const uint32_t sh = 4 * (r.k % 2);
  u4 out;
  for (int w = 0; w < 2; w++) {
    const uint32_t hb = nvfp4_high_bytes((w ? r.q1 : r.q0) >> sh);
    const uint32_t p01 = gl_perm(0, hb, 0x010C000Cu), p23 = gl_perm(0, hb, 0x030C020Cu);  // (0, hb_i) halves
    out[2 * w] = gl_bit_cast<uint32_t>(gl_bit_cast<h2v>(p01) * dd);
    out[2 * w + 1] = gl_bit_cast<uint32_t>(gl_bit_cast<h2v>(p23) * dd);
  }
  return gl_bit_cast<h8>(out);
}
template <> __device__ inline h8 decode_h<kNVFP4>(const uint8_t* b, int k) {
  const uint8_t* qs = b + 4 + (k / 2) * kChunk;
  return nvfp4_h(Nvfp4Raw{b[k / 2], ld32(qs), ld32(qs + 4), k});
}

// MXFP4 as f16, decode<kMXFP4>'s bits with fewer operations: E2M1's doubled values scaled by 2^-10
// ({0, 1, 2, 3, 4, 6, 8, 12} * 2^-10) are normal f16s whose low byte is 0; multiplying by 2^(e - 118) — normal f16
// for e in 104 .. 133, exact subnormal f16 1 << (e - 94) for e in 94 .. 103, and +0.0 for e < 94 (where max 12 *
// 2^(e - 128) <= 0.5 * 2^-24 rounds to signed zero in f16) — yields exact (gl_f16)(m * 2^(e - 128)) bit-for-bit
// across all e in 0 .. 133 (0-ULP verified exhaustively). Only e > 133 falls back to noinline mxfp4_decode_slow.
constexpr uint32_t kMxfp4HiLo = 0x1A181400u, kMxfp4HiHi = 0x22201E1Cu;  // {0, 1, 2, 3 | 4, 6, 8, 12} * 2^-10 high bytes
__device__ __attribute__((noinline)) inline h8 mxfp4_decode_slow_raw(uint32_t e, uint64_t q0, uint64_t q1, int k) {
  const float d = e8m0_m128(e);
  const uint64_t q = (k & 1) ? q1 : q0;
  const uint32_t sh = 4u * (uint32_t) (k >> 1);
  h8 h;
#pragma unroll
  for (int j = 0; j < kChunk; j++) {
    const uint8_t qb = (uint8_t) (q >> (8 * j));
    float v = mul(d, (float) kMxfp4Values[(qb >> sh) & 0x0F]);
    gl_keep(v);
    h[j] = (gl_f16) v;
  }
  return h;
}
__device__ inline gl_f16 mxfp4_scale_f16(uint32_t e) {
  const uint16_t bits =
      e >= 104u ? (uint16_t) ((e - 103u) << 10) : (e >= 94u ? (uint16_t) (1u << (e - 94u)) : (uint16_t) 0u);
  return gl_bit_cast<gl_f16>(bits);
}
__device__ inline uint32_t mxfp4_high_bytes(uint32_t codes) {
  const uint32_t mag = codes & 0x07070707u, nonzero = (mag + 0x7F7F7F7Fu) & 0x80808080u;
  return gl_perm(kMxfp4HiHi, kMxfp4HiLo, mag) | ((codes & 0x08080808u) << 4 & nonzero);
}
template <> __device__ inline h8 decode_h<kMXFP4>(const uint8_t* b, int k) {
#if defined(__CUDACC__)
  const uint32_t e = __ldg(b);
  const uint64_t q64 = ldg64_u(b + 1 + (k % 2) * kChunk);
#else
  const uint32_t e = b[0];
  const uint64_t q64 = ld64_u(b + 1 + (k % 2) * kChunk);
#endif
  if (__builtin_expect(e > 133u, 0)) return mxfp4_decode_slow_raw(e, q64, q64, k);
  using h2v = gl_h2;
  const uint32_t q0 = (uint32_t) q64, q1 = (uint32_t) (q64 >> 32), sh = 4u * (uint32_t) (k / 2);
  const gl_f16 d = mxfp4_scale_f16(e);
  const h2v dd = {d, d};
  u4 out;
  for (int w = 0; w < 2; w++) {
    const uint32_t hb = mxfp4_high_bytes((w ? q1 : q0) >> sh);
    const uint32_t p01 = gl_perm(0, hb, 0x010C000Cu), p23 = gl_perm(0, hb, 0x030C020Cu);
    out[2 * w] = gl_bit_cast<uint32_t>(gl_bit_cast<h2v>(p01) * dd);
    out[2 * w + 1] = gl_bit_cast<uint32_t>(gl_bit_cast<h2v>(p23) * dd);
  }
  return gl_bit_cast<h8>(out);
}

// MXFP8 as f16, decode<kMXFP8>'s bits with fewer operations: an E4M3 code's 7 low bits shifted 7 into an f16 (its
// sign at 15) are its value times 2^-8 exactly, a subnormal code an f16 subnormal; times the block's scale as an f16,
// 2^(e - 119) — normal for e in 105 .. 134, exact subnormal 1 << (e - 95) for e in 95 .. 104, +0.0 for e <= 93
// (where max 448 * 2^(e - 127) < 0.5 * 2^-24 rounds to exact signed zero) — one product rounded once, 0-ULP exact.
// Only NaN codes (0x7F, 0xFF), e == 94, or e > 134 fall back to noinline mxfp8_decode_slow.
__device__ __attribute__((noinline)) inline h8 mxfp8_decode_slow(const uint8_t* b, int k) {
  float v[kChunk];
  decode<kMXFP8>(b, k, v);
  h8 h;
  for (int j = 0; j < kChunk; j++) {
    gl_keep(v[j]);
    h[j] = (gl_f16) v[j];
  }
  return h;
}
__device__ inline gl_f16 mxfp8_scale_f16(uint32_t e) {
  const uint16_t bits =
      e >= 105u ? (uint16_t) ((e - 104u) << 10) : (e >= 95u ? (uint16_t) (1u << (e - 95u)) : (uint16_t) 0u);
  return gl_bit_cast<gl_f16>(bits);
}
template <int N>
__device__ inline void mxfp8_decode_raw(const uint8_t* b, int k, uint32_t e, const uint64_t (&qw)[N], h8* out) {
  static_assert(N == 2 || N == 4, "a run within one block");
  uint32_t any_nan = 0u;
#pragma unroll
  for (int i = 0; i < N; i++) {
    const uint32_t q0 = (uint32_t) qw[i], q1 = (uint32_t) (qw[i] >> 32);
    any_nan |= ((q0 & 0x7F7F7F7Fu) + 0x01010101u) | ((q1 & 0x7F7F7F7Fu) + 0x01010101u);
  }
  if (__builtin_expect((any_nan & 0x80808080u) != 0u || e == 94u || e > 134u, 0)) {
#pragma unroll
    for (int i = 0; i < N; i++) out[i] = mxfp8_decode_slow(b, k + i);
    return;
  }
  using h2v = gl_h2;
  const gl_f16 d = mxfp8_scale_f16(e);
  const h2v dd = {d, d};
#pragma unroll
  for (int i = 0; i < N; i++) {
    const uint32_t q0 = (uint32_t) qw[i], q1 = (uint32_t) (qw[i] >> 32);
    u4 o;
    for (int w = 0; w < 2; w++) {
      const uint32_t q = w ? q1 : q0;
      for (int p = 0; p < 2; p++) {
        const uint32_t u = gl_perm(0, q, p ? 0x0C030C02u : 0x0C010C00u);
        const uint32_t h = ((u << 8) & 0x80008000u) | ((u << 7) & 0x3F803F80u);
        o[2 * w + p] = gl_bit_cast<uint32_t>(gl_bit_cast<h2v>(h) * dd);
      }
    }
    out[i] = gl_bit_cast<h8>(o);
  }
}

template <> __device__ inline h8 decode_h<kMXFP8>(const uint8_t* b, int k) {
  const uint8_t* qs = b + 1 + k * kChunk;
#if defined(__CUDACC__)
  const uint64_t q64 = ldg64_u(qs);
  const uint32_t q0 = (uint32_t) q64, q1 = (uint32_t) (q64 >> 32), e = __ldg(b);
#else
  const uint64_t q64 = ld64_u(qs);
  const uint32_t q0 = (uint32_t) q64, q1 = (uint32_t) (q64 >> 32), e = b[0];
#endif
  const uint32_t nan = (((q0 & 0x7F7F7F7Fu) + 0x01010101u) | ((q1 & 0x7F7F7F7Fu) + 0x01010101u)) & 0x80808080u;
  if (__builtin_expect(nan != 0u || e == 94u || e > 134u, 0)) return mxfp8_decode_slow(b, k);
  using h2v = gl_h2;
  const gl_f16 d = mxfp8_scale_f16(e);
  const h2v dd = {d, d};
  u4 out;
  for (int w = 0; w < 2; w++) {
    const uint32_t q = w ? q1 : q0;
    for (int p = 0; p < 2; p++) {
      const uint32_t u = gl_perm(0, q, p ? 0x0C030C02u : 0x0C010C00u);  // two codes, each its lane's low byte
      const uint32_t h = ((u << 8) & 0x80008000u) | ((u << 7) & 0x3F803F80u);
      out[2 * w + p] = gl_bit_cast<uint32_t>(gl_bit_cast<h2v>(h) * dd);
    }
  }
  return gl_bit_cast<h8>(out);
}

// FP8_128 as f16, decode<kFP8_128>'s bits with branchless E4M3 -> f16*2^-8 -> F32 conversion: every finite E4M3 code
// (normal or subnormal) shifted 7 into an f16 is exact value * 2^-8; multiplying by d * 2^8 (exponent + 8, exact for
// normal d with exponent in [-111, +111]) produces the exact F32 product d * e4m3_value(c) bit-for-bit, then rounds
// once to f16. NaN codes (0x7F, 0xFF) or extreme/subnormal/Inf/NaN scales fall back to generic decode<kFP8_128>
#if !defined(__CUDACC__)
__device__ inline bool fp8_128_pk_ok(uint32_t du, uint32_t exp_d) {
  return (du & 0x00001FFFu) == 0u && (exp_d - 105u) <= 29u;
}
// Exact packed v_pk_mul_f16 path for FP16-exact scales with normal d*2^8 (covers 100% of BF16 scales in [2^-22, 128]):
// hp holds e4m3*2^-8 (<=4 sig bits), d256_h holds d*2^8 (<=11 sig bits), exact product has <=15 sig bits (exact in F32),
// so one packed f16 multiply matches (gl_f16)(d * e4m3_value(c)) bit-for-bit.
__device__ inline h8 fp8_128_words_pk_h(uint32_t q0, uint32_t q1, gl_f16 d256_h) {
  using h2v = gl_h2;
  const h2v dd = {d256_h, d256_h};
  u4 out;
#pragma unroll
  for (int w = 0; w < 2; w++) {
    const uint32_t q = w ? q1 : q0;
#pragma unroll
    for (int p = 0; p < 2; p++) {
      const uint32_t u = gl_perm(0, q, p ? 0x0C030C02u : 0x0C010C00u);
      const uint32_t hp = ((u << 8) & 0x80008000u) | ((u << 7) & 0x3F803F80u);
      out[2 * w + p] = gl_bit_cast<uint32_t>(gl_bit_cast<h2v>(hp) * dd);
    }
  }
  return gl_bit_cast<h8>(out);
}
#endif

__device__ inline h8 fp8_128_words_h(uint32_t q0, uint32_t q1, float d256) {
  h8 out;
#pragma unroll
  for (int w = 0; w < 2; w++) {
    const uint32_t q = w ? q1 : q0;
#pragma unroll
    for (int p = 0; p < 2; p++) {
      const uint32_t u = gl_perm(0, q, p ? 0x0C030C02u : 0x0C010C00u);
      const uint32_t hp = ((u << 8) & 0x80008000u) | ((u << 7) & 0x3F803F80u);
      float x0 = mul(d256, __half2float(__ushort_as_half((unsigned short) (hp & 0xFFFFu))));
      float x1 = mul(d256, __half2float(__ushort_as_half((unsigned short) (hp >> 16))));
      gl_keep(x0);
      gl_keep(x1);
      out[4 * w + 2 * p] = (gl_f16) x0;
      out[4 * w + 2 * p + 1] = (gl_f16) x1;
    }
  }
  return out;
}

__device__ __attribute__((noinline)) inline h8 fp8_128_chunk_slow_raw(uint32_t du, uint32_t q0, uint32_t q1) {
  const float d = __uint_as_float(du);
  h8 h;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    float v = mul(d, rnd::e4m3_value((uint8_t) (q0 >> (8 * j))));
    gl_keep(v);
    h[j] = (gl_f16) v;
  }
#pragma unroll
  for (int j = 0; j < 4; j++) {
    float v = mul(d, rnd::e4m3_value((uint8_t) (q1 >> (8 * j))));
    gl_keep(v);
    h[4 + j] = (gl_f16) v;
  }
  return h;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
// Exact packed f16 fast path for normal FP16-representable F32 scales (covers 100% of BF16 scales in [2^-14, 65504]):
// every finite E4M3 code converts exactly to f16 via cvt.rn.f16x2.e4m3x2, and d*e4m3 has <= 15 sig bits (exact in F32),
// so a single mul.rn.f16x2 matches (gl_f16)(d * e4m3_value(c)) bit-for-bit across all 16.7M pairs (0-ULP verified).
__device__ inline bool fp8_128_fast_ok(uint32_t du) {
  const uint32_t exp_d = (du >> 23) & 0xFFu;
  return (du & 0x00001FFFu) == 0u && (exp_d - 113u) <= 29u;
}
__device__ inline h8 fp8_128_words_hw_h(uint32_t q0, uint32_t q1, uint32_t d2) {
  u4 out;
  uint32_t h0, h1, h2, h3;
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"((uint16_t) q0));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"((uint16_t) (q0 >> 16)));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((uint16_t) q1));
  asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h3) : "h"((uint16_t) (q1 >> 16)));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out[0]) : "r"(h0), "r"(d2));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out[1]) : "r"(h1), "r"(d2));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out[2]) : "r"(h2), "r"(d2));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out[3]) : "r"(h3), "r"(d2));
  return gl_bit_cast<h8>(out);
}
// General F32 scale path on sm_89+ (e.g. Qwen4-FP8): exact hardware E4M3 -> f16x2 -> F32 * d -> f16x2 (0-ULP).
__device__ __attribute__((noinline)) inline h8 fp8_128_words_f32_hw_h(uint32_t du, uint32_t q0, uint32_t q1) {
  const float d = __uint_as_float(du);
  u4 out;
#pragma unroll
  for (int w = 0; w < 2; w++) {
    const uint32_t q = w ? q1 : q0;
#pragma unroll
    for (int p = 0; p < 2; p++) {
      uint32_t h2;
      asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"((uint16_t) (q >> (16 * p))));
      float x0 = mul(d, __half2float(__ushort_as_half((unsigned short) (h2 & 0xFFFFu))));
      float x1 = mul(d, __half2float(__ushort_as_half((unsigned short) (h2 >> 16))));
      gl_keep(x0);
      gl_keep(x1);
      uint32_t pk;
      asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(pk) : "f"(x1), "f"(x0));
      out[2 * w + p] = pk;
    }
  }
  return gl_bit_cast<h8>(out);
}
#endif

__device__ inline h8 fp8_128_chunk_h(const uint8_t* b, int k, uint32_t du, uint32_t exp_d, float d256) {
  const uint32_t q0 = *(const uint32_t*) (b + 4 + k * kChunk);
  const uint32_t q1 = *(const uint32_t*) (b + 8 + k * kChunk);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  // cvt.rn.f16x2.e4m3x2 maps 0x7F/0xFF -> canonical f16 qNaN (0x7E00), matching rnd::e4m3_value + (gl_f16)(d*NaN)
  // bit-for-bit across all 256 E4M3 codes and both fast-f16 and general F32 scale paths (0-ULP verified).
  (void) exp_d;
  (void) d256;
  if (__builtin_expect(fp8_128_fast_ok(du), 1))
    return fp8_128_words_hw_h(q0, q1, gl_f16_splat(gl_bit_cast<uint16_t>((gl_f16) __uint_as_float(du))));
  return fp8_128_words_f32_hw_h(du, q0, q1);
#else
  const uint32_t nan = (((q0 & 0x7F7F7F7Fu) + 0x01010101u) | ((q1 & 0x7F7F7F7Fu) + 0x01010101u)) & 0x80808080u;
  if (nan || exp_d < 16u || exp_d > 238u) return fp8_128_chunk_slow_raw(du, q0, q1);
#if !defined(__CUDACC__)
  if (__builtin_expect(fp8_128_pk_ok(du, exp_d), 1)) return fp8_128_words_pk_h(q0, q1, (gl_f16) d256);
#endif
  return fp8_128_words_h(q0, q1, d256);
#endif
}

// Preload two rows (r0 = lane/4, r1 = r0 + 8; c = (lane%4)*4, 4 chunks = 32 vals each) of a 128-col FP8_128 slab
// in one unbranched memory burst before checking NaN/extreme scale -> eliminates serialized PCIe round-trips (0-ULP).
__device__ __forceinline__ void fp8_128_slab_to_lds(const uint8_t* __restrict__ w, uint32_t row0, uint32_t cols,
                                                    uint32_t k0, int lane, gl_f16* __restrict__ lds, int row_lds) {
  const int r0 = lane >> 2, r1 = r0 + 8, c = (lane & 3) * 4;
  int kk0, kk1;
  const uint8_t* b0 = at<kFP8_128>(w, row0 + r0, cols, k0 / kChunk + c, &kk0);
  const uint8_t* b1 = at<kFP8_128>(w, row0 + r1, cols, k0 / kChunk + c, &kk1);
  const uint32_t du0 = *(const uint32_t*) b0, du1 = *(const uint32_t*) b1;
  const uint32_t* qp0 = (const uint32_t*) (b0 + 4 + kk0 * kChunk);
  const uint32_t* qp1 = (const uint32_t*) (b1 + 4 + kk1 * kChunk);
  uint32_t q0[8], q1[8];
#pragma unroll
  for (int i = 0; i < 8; i++) q0[i] = qp0[i], q1[i] = qp1[i];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  const bool ok0 = fp8_128_fast_ok(du0);
  const bool ok1 = fp8_128_fast_ok(du1);
  if (__builtin_expect(ok0 && ok1, 1)) {
    const uint32_t d20 = gl_f16_splat(gl_bit_cast<uint16_t>((gl_f16) __uint_as_float(du0)));
    const uint32_t d21 = gl_f16_splat(gl_bit_cast<uint16_t>((gl_f16) __uint_as_float(du1)));
#pragma unroll
    for (int u = 0; u < 4; u++) {
      *(h8*) (lds + r0 * row_lds + (c + u) * kChunk) = fp8_128_words_hw_h(q0[2 * u], q0[2 * u + 1], d20);
      *(h8*) (lds + r1 * row_lds + (c + u) * kChunk) = fp8_128_words_hw_h(q1[2 * u], q1[2 * u + 1], d21);
    }
  } else {
    const uint32_t d20 = gl_f16_splat(gl_bit_cast<uint16_t>((gl_f16) __uint_as_float(du0)));
    const uint32_t d21 = gl_f16_splat(gl_bit_cast<uint16_t>((gl_f16) __uint_as_float(du1)));
#pragma unroll
    for (int u = 0; u < 4; u++) {
      *(h8*) (lds + r0 * row_lds + (c + u) * kChunk) =
          ok0 ? fp8_128_words_hw_h(q0[2 * u], q0[2 * u + 1], d20)
              : fp8_128_words_f32_hw_h(du0, q0[2 * u], q0[2 * u + 1]);
      *(h8*) (lds + r1 * row_lds + (c + u) * kChunk) =
          ok1 ? fp8_128_words_hw_h(q1[2 * u], q1[2 * u + 1], d21)
              : fp8_128_words_f32_hw_h(du1, q1[2 * u], q1[2 * u + 1]);
    }
  }
#else
  const uint32_t e0 = (du0 >> 23) & 0xFFu, e1 = (du1 >> 23) & 0xFFu;
  uint32_t nan0 = 0, nan1 = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    nan0 |= (q0[i] & 0x7F7F7F7Fu) + 0x01010101u;
    nan1 |= (q1[i] & 0x7F7F7F7Fu) + 0x01010101u;
  }
  const float f0 = __uint_as_float(du0 + (8u << 23)), f1 = __uint_as_float(du1 + (8u << 23));
  const bool bad0 = (nan0 & 0x80808080u) || e0 < 16u || e0 > 238u;
  const bool bad1 = (nan1 & 0x80808080u) || e1 < 16u || e1 > 238u;
  if (!bad0 && !bad1) {
#pragma unroll
    for (int u = 0; u < 4; u++) {
      *(h8*) (lds + r0 * row_lds + (c + u) * kChunk) = fp8_128_words_h(q0[2 * u], q0[2 * u + 1], f0);
      *(h8*) (lds + r1 * row_lds + (c + u) * kChunk) = fp8_128_words_h(q1[2 * u], q1[2 * u + 1], f1);
    }
  } else {
#pragma unroll
    for (int u = 0; u < 4; u++) {
      *(h8*) (lds + r0 * row_lds + (c + u) * kChunk) =
          bad0 ? fp8_128_chunk_h(b0, kk0 + u, du0, e0, f0) : fp8_128_words_h(q0[2 * u], q0[2 * u + 1], f0);
      *(h8*) (lds + r1 * row_lds + (c + u) * kChunk) =
          bad1 ? fp8_128_chunk_h(b1, kk1 + u, du1, e1, f1) : fp8_128_words_h(q1[2 * u], q1[2 * u + 1], f1);
    }
  }
#endif
}

template <> __device__ inline h8 decode_h<kFP8_128>(const uint8_t* b, int k) {
  const uint32_t du = *(const uint32_t*) b;
  const uint32_t exp_d = (du >> 23) & 0xFFu;
  return fp8_128_chunk_h(b, k, du, exp_d, __uint_as_float(du + (8u << 23)));
}

// Q2_0 as f16, decode<kQ2_0>'s bits with 4-entry f16 LUT + v_perm_b32 (0-ULP exact across all 2^16 f16 scales)
__device__ inline void q2_0_lut_h(uint16_t d_bits, uint32_t& lut_lo, uint32_t& lut_hi) {
  const float d = f16(d_bits);
  float f0 = mul(d, -1.0f), f1 = mul(d, 0.0f), f2 = mul(d, 1.0f), f3 = mul(d, 2.0f);
  gl_keep(f0);
  gl_keep(f1);
  gl_keep(f2);
  gl_keep(f3);
  const uint16_t h0 = gl_bit_cast<uint16_t>((gl_f16) f0);
  const uint16_t h1 = gl_bit_cast<uint16_t>((gl_f16) f1);
  const uint16_t h2 = gl_bit_cast<uint16_t>((gl_f16) f2);
  const uint16_t h3 = gl_bit_cast<uint16_t>((gl_f16) f3);
  lut_lo = (uint32_t) h0 | ((uint32_t) h1 << 16);
  lut_hi = (uint32_t) h2 | ((uint32_t) h3 << 16);
}
__device__ inline h8 q2_0_chunk_h(uint32_t q16, uint32_t lut_lo, uint32_t lut_hi) {
  u4 out;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const uint32_t nib = (q16 >> (4 * i)) & 0x0Fu;
    const uint32_t sel = 0x01000100u | ((nib & 3u) * 0x00000202u) | ((nib & 12u) * 0x00808000u);
    out[i] = gl_perm(lut_hi, lut_lo, sel);
  }
  return gl_bit_cast<h8>(out);
}
template <> __device__ inline h8 decode_h<kQ2_0>(const uint8_t* b, int k) {
  uint32_t lut_lo, lut_hi;
  q2_0_lut_h((uint16_t) ld16(b), lut_lo, lut_hi);
  return q2_0_chunk_h(ld16(b + 2 + 2 * k), lut_lo, lut_hi);
}

// Q8_0 as f16, decode<kQ8_0>'s bits with packed f16 dequant (0-ULP exact across all 2^24 (f16, int8) pairs)
template <> __device__ inline h8 decode_h<kQ8_0>(const uint8_t* b, int k) {
  const uint32_t d2 = gl_f16_splat((uint16_t) ld16(b));
  uint64_t q;
  __builtin_memcpy(&q, b + 2 + k * kChunk, sizeof q);
  u4 out;
  uint32_t lo0, hi0, lo1, hi1;
  gl_q8_dequant4_u32((uint32_t) q, d2, lo0, hi0);
  gl_q8_dequant4_u32((uint32_t) (q >> 32), d2, lo1, hi1);
  out[0] = lo0, out[1] = hi0, out[2] = lo1, out[3] = hi1;
  return gl_bit_cast<h8>(out);
}

// Q4_0 as f16, decode<kQ4_0>'s bits with packed f16 dequant (0-ULP exact across all 2^20 (f16, nibble) pairs)
__device__ inline h8 q4_0_pair_h(uint32_t w0, uint32_t w1, uint32_t d2) {
  u4 out;
  uint32_t lo0, hi0, lo1, hi1;
  gl_q4_dequant4_u32(w0, d2, lo0, hi0);
  gl_q4_dequant4_u32(w1, d2, lo1, hi1);
  out[0] = lo0, out[1] = hi0, out[2] = lo1, out[3] = hi1;
  return gl_bit_cast<h8>(out);
}
template <> __device__ inline h8 decode_h<kQ4_0>(const uint8_t* b, int k) {
  const uint32_t d2 = gl_f16_splat((uint16_t) ld16(b));
  const uint64_t q = ld64_u(b + 2 + (k % 2) * kChunk);
  const uint32_t sh = 4 * (k / 2);
  return q4_0_pair_h(((uint32_t) q >> sh) & 0x0F0F0F0Fu, ((uint32_t) (q >> 32) >> sh) & 0x0F0F0F0Fu, d2);
}

// Q4_128 as f16: exact packed f16 fast path for all normal/subnormal-result BF16/FP16 scales with exp_d in [105, 130]
// (2^-22 .. 8.0, covering 100% of neural-net Q4_128 blocks): pre-scales d by 2^8 so d256 is always a normal FP16 with
// zero mantissa loss and biases nibbles at 2^-8 (0x4400 + (-4.03125h) = (q - 8) * 2^-8), giving a single IEEE-754 RNE
// packed f16 multiply identical to (gl_f16)(d * (float)(q - 8)) across all 16 nibbles (0-ULP); arbitrary F32 or
// extreme-exponent scales fall back to exact F32 -> f16.
__device__ inline bool q4_128_fast_ok(uint32_t du) {
  const uint32_t exp_d = (du >> 23) & 0xFFu;
  return (du & 0x00001FFFu) == 0u && (exp_d - 105u) <= 25u;
}
__device__ __forceinline__ void q4_128_dequant4_d256(uint32_t nib4, uint32_t d2_bits, uint32_t& lo, uint32_t& hi) {
#if defined(__CUDACC__)
  uint32_t h0 = __byte_perm(nib4, 0x44004400u, 0x5150u);
  uint32_t h1 = __byte_perm(nib4, 0x44004400u, 0x5352u);
  asm("add.rn.f16x2 %0, %0, %1;" : "+r"(h0) : "r"(0xC408C408u));
  asm("add.rn.f16x2 %0, %0, %1;" : "+r"(h1) : "r"(0xC408C408u));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(lo) : "r"(h0), "r"(d2_bits));
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(hi) : "r"(h1), "r"(d2_bits));
#else
  const __half2 d2 = gl_bit_cast<__half2>(d2_bits);
  const __half2 bias = gl_bit_cast<__half2>(0xC408C408u);
  const uint32_t h0 = __builtin_amdgcn_perm(0x44004400u, nib4, 0x05010500u);
  const uint32_t h1 = __builtin_amdgcn_perm(0x44004400u, nib4, 0x05030502u);
  lo = gl_bit_cast<uint32_t>(__hmul2(__hadd2(gl_bit_cast<__half2>(h0), bias), d2));
  hi = gl_bit_cast<uint32_t>(__hmul2(__hadd2(gl_bit_cast<__half2>(h1), bias), d2));
#endif
}
__device__ __forceinline__ h8 q4_128_pair_d256_h(uint32_t w0, uint32_t w1, uint32_t d2) {
  u4 out;
  uint32_t lo0, hi0, lo1, hi1;
  q4_128_dequant4_d256(w0, d2, lo0, hi0);
  q4_128_dequant4_d256(w1, d2, lo1, hi1);
  out[0] = lo0, out[1] = hi0, out[2] = lo1, out[3] = hi1;
  return gl_bit_cast<h8>(out);
}
__device__ inline h8 q4_128_chunk_slow_raw(uint32_t du, uint32_t q0, uint32_t q1, uint32_t sh) {
  const float d = __uint_as_float(du);
  const uint32_t w0 = (q0 >> sh) & 0x0F0F0F0Fu, w1 = (q1 >> sh) & 0x0F0F0F0Fu;
  h8 h;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    float v = mul(d, (float) ((int) ((w0 >> (8 * j)) & 0x0Fu) - 8));
    gl_keep(v);
    h[j] = (gl_f16) v;
  }
#pragma unroll
  for (int j = 0; j < 4; j++) {
    float v = mul(d, (float) ((int) ((w1 >> (8 * j)) & 0x0Fu) - 8));
    gl_keep(v);
    h[4 + j] = (gl_f16) v;
  }
  return h;
}
template <> __device__ inline h8 decode_h<kQ4_128>(const uint8_t* b, int k) {
  const uint32_t du = *(const uint32_t*) b;
  const int sub = k >> 2, c = k & 3;
  const uint32_t* qp = (const uint32_t*) (b + 4 + sub * 16 + (c & 1) * kChunk);
  const uint32_t q0 = qp[0], q1 = qp[1], sh = 4u * (uint32_t) (c >> 1);
  if (__builtin_expect(!q4_128_fast_ok(du), 0)) return q4_128_chunk_slow_raw(du, q0, q1, sh);
  const uint32_t d2 = gl_f16_splat(gl_bit_cast<uint16_t>((gl_f16) __uint_as_float(du + (8u << 23))));
  return q4_128_pair_d256_h((q0 >> sh) & 0x0F0F0F0Fu, (q1 >> sh) & 0x0F0F0F0Fu, d2);
}

// Q4_1 as f16, decode<kQ4_1>'s exact bits rounded to f16
template <> __device__ inline h8 decode_h<kQ4_1>(const uint8_t* b, int k) {
  float v[kChunk];
  decode<kQ4_1>(b, k, v);
  h8 h;
#pragma unroll
  for (int j = 0; j < kChunk; j++) h[j] = (gl_f16) v[j];
  return h;
}

// BF16 as f16, decode<kBF16>'s bits with one 128-bit coalesced vector load instead of 8 scalar 16-bit loads
template <> __device__ inline h8 decode_h<kBF16>(const uint8_t* b, int k) {
  const uint4 w = *(const uint4*) (b + 16 * k);
  const uint32_t u[4] = {w.x, w.y, w.z, w.w};
#if defined(__CUDACC__)
  u4 out;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const float f0 = __uint_as_float((u[i] & 0xFFFFu) << 16);
    const float f1 = __uint_as_float(u[i] & 0xFFFF0000u);
    uint32_t pk;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(pk) : "f"(f1), "f"(f0));
    out[i] = pk;
  }
  return gl_bit_cast<h8>(out);
#else
  h8 h;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float f0 = __uint_as_float((u[i] & 0xFFFFu) << 16);
    float f1 = __uint_as_float(u[i] & 0xFFFF0000u);
    gl_keep(f0);
    gl_keep(f1);
    h[2 * i] = (gl_f16) f0;
    h[2 * i + 1] = (gl_f16) f1;
  }
  return h;
#endif
}
template <> __device__ inline h8 decode_h<kBF16R>(const uint8_t* b, int k) { return decode_h<kBF16>(b, k); }

// Q5_K as f16, decode<kQ5_K>'s bits with fewer operations: (d sc) q exact in F32 (11-bit f16 x 6-bit scale x 5-bit
// code = 22 bits <= 24), so one fma rounds identically to mul + fsub; branchless scale unpack matching decode_h<kQ4_K>
template <> __device__ inline h8 decode_h<kQ5_K>(const uint8_t* b, int k) {
  const int g = k / 4, l0 = (k % 4) * kChunk, h = 8 * (g % 4);
  const uint32_t dd = *(const uint32_t*) b;
  const uint32_t a0 = *(const uint32_t*) (b + 4) >> h, a1 = *(const uint32_t*) (b + 8) >> h,
                 a2 = *(const uint32_t*) (b + 12) >> h;
  const uint32_t s = g < 4 ? a0 & 0x3F : (a2 & 0x0F) | ((a0 >> 2) & 0x30);
  const uint32_t m = g < 4 ? a1 & 0x3F : ((a2 >> 4) & 0x0F) | ((a1 >> 2) & 0x30);
  const float d = mul(f16(dd & 0xFFFF), (float) s), ndm = -mul(f16(dd >> 16), (float) m);
  const uint64_t qh = *(const uint64_t*) (b + 16 + l0);
  const uint64_t qs = *(const uint64_t*) (b + 48 + (g / 2) * 32 + l0);
  const uint32_t sh = 4 * (g % 2);
  const uint32_t q[2] = {(((uint32_t) qs >> sh) & 0x0F0F0F0Fu) | ((((uint32_t) qh >> g) & 0x01010101u) << 4),
                         (((uint32_t) (qs >> 32) >> sh) & 0x0F0F0F0Fu) | ((((uint32_t) (qh >> 32) >> g) & 0x01010101u) << 4)};
  h8 r;
  for (int j = 0; j < kChunk; j++) {
    float v = __fmaf_rn(d, (float) ((q[j / 4] >> (8 * (j % 4))) & 0xFF), ndm);
    gl_keep(v);  // decode_h's: F32, then f16 - not one fused v_fma_mixlo_f16
    r[j] = (gl_f16) v;
  }
  return r;
}

// Q5_KR as f16, decode<kQ5_KR>'s bits with fewer operations: (d sc) q exact in F32 (22 bits <= 24), so one fma rounds
// identically to mul + fsub; 32-bit qs and 8-bit qh loads (half the bytes of decode<kQ5_KR>'s 64-bit load)
template <> __device__ inline h8 decode_h<kQ5_KR>(const uint8_t* b, int k) {
  const int r = k / 32, c = k % 32, g = c / 4, half = c % 2, gg = (c % 4) / 2, slot = half * kQ5rRows + r;
  const uint8_t* seg = b + kQ5rHead + g * kQ5rSeg;
#if defined(__CUDACC__)
  const uint32_t dd = __ldg((const uint32_t*) (b + r * 4));
  const uint32_t qs = __ldg((const uint32_t*) (seg + slot * 8 + gg * 4));
  const uint32_t qh = __ldg(seg + kQ5rQh + slot * 2 + gg);
  const uint32_t sm = __ldg((const uint16_t*) (seg + kQ5rSm + r * 2));
#else
  const uint32_t dd = *(const uint32_t*) (b + r * 4);
  const uint32_t qs = *(const uint32_t*) (seg + slot * 8 + gg * 4);
  const uint32_t qh = seg[kQ5rQh + slot * 2 + gg];
  const uint32_t sm = ld16(seg + kQ5rSm + r * 2);
#endif
  const float d = mul(f16(dd & 0xFFFF), (float) (sm & 0xFF)), ndm = -mul(f16(dd >> 16), (float) (sm >> 8));
  h8 out;
#pragma unroll
  for (int j = 0; j < kChunk; j++) {
    const uint32_t q = ((qs >> (4 * j)) & 0x0Fu) | (((qh >> j) & 1u) << 4);
    float v = __fmaf_rn(d, (float) q, ndm);
    gl_keep(v);  // decode_h's: F32, then f16 - not one fused v_fma_mixlo_f16
    out[j] = (gl_f16) v;
  }
  return out;
}

// Q4_K as f16, decode<kQ4_K>'s bits with fewer operations: (d sc) q exact in F32 (an f16's 11 bits times a 6-bit
// scale times a 4-bit code: 21 bits), so one fma rounds as the product then the difference did; a chunk's 8 codes
// masked 4 at a time (each a byte, converted as one); the 6-bit scales from 3 words shifted by the group's byte
template <> __device__ inline h8 decode_h<kQ4_K>(const uint8_t* b, int k) {
  const int g = k / 4, l0 = (k % 4) * kChunk, h = 8 * (g % 4);
  const uint32_t dd = *(const uint32_t*) b;
  const uint32_t a0 = *(const uint32_t*) (b + 4) >> h, a1 = *(const uint32_t*) (b + 8) >> h,
                 a2 = *(const uint32_t*) (b + 12) >> h;
  const uint32_t s = g < 4 ? a0 & 0x3F : (a2 & 0x0F) | ((a0 >> 2) & 0x30);
  const uint32_t m = g < 4 ? a1 & 0x3F : ((a2 >> 4) & 0x0F) | ((a1 >> 2) & 0x30);
  const float d = mul(f16(dd & 0xFFFF), (float) s), ndm = -mul(f16(dd >> 16), (float) m);
  const uint64_t qs = *(const uint64_t*) (b + 16 + (g / 2) * 32 + l0);
  const uint32_t sh = 4 * (g % 2);
  const uint32_t q[2] = {((uint32_t) qs >> sh) & 0x0F0F0F0Fu, ((uint32_t) (qs >> 32) >> sh) & 0x0F0F0F0Fu};
  h8 r;
  for (int j = 0; j < kChunk; j++) {
    float v = __fmaf_rn(d, (float) ((q[j / 4] >> (8 * (j % 4))) & 0xFF), ndm);
    gl_keep(v);  // decode_h's: F32, then f16 - not one fused v_fma_mixlo_f16
    r[j] = (gl_f16) v;
  }
  return r;
}

// IQ4_NL's 16 values (quant::kIq4nlLut) as 4 words of bytes: v_perm_b32 picks 4 at once (a code's low 3 bits the byte
// of a pair of words, its fourth bit which pair) - the same int8s, so the same products
__host__ __device__ constexpr uint32_t iq4nl_word(int w) {
  return (uint32_t) (uint8_t) quant::kIq4nlLut[4 * w] | (uint32_t) (uint8_t) quant::kIq4nlLut[4 * w + 1] << 8 |
         (uint32_t) (uint8_t) quant::kIq4nlLut[4 * w + 2] << 16 | (uint32_t) (uint8_t) quant::kIq4nlLut[4 * w + 3] << 24;
}
__device__ inline uint32_t iq4nl_bytes(uint32_t n) {  // n: 4 codes 0 .. 15, a byte each
  const uint32_t sel = n & 0x07070707u, hi = ((n >> 3) & 0x01010101u) * 0xFFu;
  const uint32_t lo8 = gl_perm(iq4nl_word(1), iq4nl_word(0), sel);
  const uint32_t hi8 = gl_perm(iq4nl_word(3), iq4nl_word(2), sel);
  return (lo8 & ~hi) | (hi8 & hi);
}
// 8 values d * a signed byte each (2 words of them), as decode_h rounds them: the product, then f16
__device__ inline h8 scaled_bytes_h(uint32_t w0, uint32_t w1, float d) {
  h8 h;
  for (int j = 0; j < kChunk; j++) {
    float x = mul(d, (float) (int8_t) (((j < 4 ? w0 : w1) >> (8 * (j % 4))) & 0xFF));
    gl_keep(x);
    h[j] = (gl_f16) x;
  }
  return h;
}

template <> __device__ inline h8 decode_h<kIQ4_NL>(const uint8_t* b, int k) {
  const float d = f16(ld16(b));
  const uint8_t* qs = b + 2 + (k % 2) * kChunk;
  const uint32_t sh = 4 * (k / 2);
  return scaled_bytes_h(iq4nl_bytes((ld32(qs) >> sh) & 0x0F0F0F0Fu), iq4nl_bytes((ld32(qs + 4) >> sh) & 0x0F0F0F0Fu), d);
}

template <> __device__ inline h8 decode_h<kIQ4_XS>(const uint8_t* b, int k) {
  const int g = k / 4, j0 = (k % 4) * kChunk;
  const int ls = ((b[4 + g / 2] >> (4 * (g % 2))) & 0x0F) | ((ld16(b + 2) >> (2 * g)) & 0x03) << 4;
  const float dl = mul(f16(ld16(b)), (float) (ls - 32));
  const uint64_t q = *(const uint64_t*) (b + 8 + 16 * g + j0 % 16);
  const uint32_t sh = 4 * (j0 / 16);
  return scaled_bytes_h(iq4nl_bytes(((uint32_t) q >> sh) & 0x0F0F0F0Fu), iq4nl_bytes(((uint32_t) (q >> 32) >> sh) & 0x0F0F0F0Fu), dl);
}

// kKsigns' 128 patterns as f16 sign bits: pattern i's value j negative - bit 15 of half j. kKsigns[i] is i with an
// eighth bit that makes its ones even (built here from that rule)
struct SignMasks {
  uint32_t m[128][kChunk / 2];
};
constexpr SignMasks make_sign_masks() {
  SignMasks t{};
  for (int i = 0; i < 128; i++) {
    int ones = 0;
    for (int b = 0; b < 7; b++) ones += (i >> b) & 1;
    const int s = i | (ones & 1) << 7;
    for (int p = 0; p < kChunk / 2; p++)
      t.m[i][p] = (uint32_t) ((s >> (2 * p)) & 1) << 15 | (uint32_t) ((s >> (2 * p + 1)) & 1) << 31;
  }
  return t;
}
static QUANT_GRID SignMasks kSignMasks = make_sign_masks();

// any 8 sign bits as f16 sign masks: byte i's bit j negative - bit 15 of half j (IQ2_S's explicit signs)
struct SignMasks8 {
  uint32_t m[256][kChunk / 2];
};
constexpr SignMasks8 make_sign_masks8() {
  SignMasks8 t{};
  for (int i = 0; i < 256; i++)
    for (int p = 0; p < kChunk / 2; p++)
      t.m[i][p] = (uint32_t) ((i >> (2 * p)) & 1) << 15 | (uint32_t) ((i >> (2 * p + 1)) & 1) << 31;
  return t;
}
static QUANT_GRID SignMasks8 kSignMasks8 = make_sign_masks8();

// the grid's |values| a chunk rounded to f16, then the signs (db's and the chunk's) one xor a pair:
// a = |db| >= +0 so a * grid never produces -0, allowing fused v_fma_mixlo_f16 / v_fma_mixhi_f16 with 0-ULP exact bits
__device__ inline h8 grid_h_abs(uint32_t g0, uint32_t g1, float a, uint32_t ds, const uint32_t* mask) {
  h8 h;
  #pragma unroll
  for (int j = 0; j < 4; j++) h[j] = (gl_f16) mul(a, (float) ((g0 >> (8 * j)) & 0xFFu));
  #pragma unroll
  for (int j = 0; j < 4; j++) h[4 + j] = (gl_f16) mul(a, (float) ((g1 >> (8 * j)) & 0xFFu));
  const u4 m = *(const u4*) mask ^ u4{ds, ds, ds, ds};
  return gl_bit_cast<h8>(gl_bit_cast<u4>(h) ^ m);
}

__device__ inline h8 grid_h(uint64_t grid, float db, const uint32_t* mask) {
  const float a = __builtin_fabsf(db);
  const uint32_t ds = __float_as_uint(db) >> 31 ? 0x80008000u : 0u;
  return grid_h_abs((uint32_t) grid, (uint32_t) (grid >> 32), a, ds, mask);
}

// Qwen3.8's IQ3_XXS and IQ2_S as f16 the same way: decode<T>'s bits (a sign's rounding symmetric), the selects gone
template <> __device__ inline h8 decode_h<kIQ3_XXS>(const uint8_t* b, int k) {
  const uint8_t* q = b + 2 + (k / 4) * 8 + (k % 4) * 2;
  const uint32_t aux = ld32(b + 2 + 64 + (k / 4) * 4);
  const float db = mul(mul(f16(ld16(b)), 0.5f + (float) (aux >> 28)), 0.5f);
  const uint64_t grid = (uint64_t) kIq3xxsGrid[q[0]] | (uint64_t) kIq3xxsGrid[q[1]] << 32;
  return grid_h(grid, db, kSignMasks.m[(aux >> (7 * (k % 4))) & 0x7F]);
}

template <> __device__ inline h8 decode_h<kIQ3_S>(const uint8_t* b, int k) {
  const float db = mul(f16(ld16(b)), (float) iq3s_s21(b, k / 4));
  return grid_h(iq3s_grid(b, k), db, kSignMasks8.m[b[kIq3sSigns + k]]);
}

template <> __device__ inline h8 decode_h<kIQ2_S>(const uint8_t* b, int k) {
  const int s = (b[74 + k / 4] >> (4 * ((k / 2) % 2))) & 0x0F;
  const float db = mul(mul(f16(ld16(b)), 0.5f + (float) s), 0.25f);
  const uint64_t grid = kIq2sGrid[b[2 + k] | ((b[66 + k / 4] >> (2 * (k % 4))) & 0x03) << 8];
  return grid_h(grid, db, kSignMasks8.m[b[34 + k]]);
}

// IQ1's values as f16: a value is dl (g + delta), g of {-1, 0, 1}, so a chunk holds three values alone - each the
// exact F32 product (g + delta: k/8, 4 bits; dl: an f16 times an odd 1..15, 15 bits) rounded once, as decode<T> rounds
// it. the three made once, then each value's f16 bits copied by byte permutes: a grid byte c (0x00, 0x01, 0xFF) gives
// its half's byte offset (c << 1) & 6 - 0: g 0 (s1's low half), 2: g 1 (s1's high), 6: g -1 (s0's high) - a pair's
// selector one permute and an or, its halves a second permute. decode<T>'s bits, fewer VALU a value. IQ1_M the same
// math, but no model here holds it (no reference to check): it keeps the generic path until one is checked
struct Iq1Halves {
  uint32_t s0, s1;  // the permutes' sources: s0 = hm << 16, s1 = hz | hp << 16
};
__device__ __attribute__((always_inline)) inline Iq1Halves iq1_halves(float dl, float delta) {
  float z = mul(dl, 0.0f + delta), p = mul(dl, 1.0f + delta), m = mul(dl, -1.0f + delta);
  gl_keep3(z, p, m);  // decode_h's: each product, then f16 - not a fused v_fma_mixlo_f16
  const gl_f16 hz = (gl_f16) z, hp = (gl_f16) p, hm = (gl_f16) m;
  return {(uint32_t) gl_bit_cast<uint16_t>(hm) << 16,
          (uint32_t) gl_bit_cast<uint16_t>(hz) | (uint32_t) gl_bit_cast<uint16_t>(hp) << 16};
}
// a chunk's 8 f16s picked from the halves by permutes: each grid byte's value index as a byte offset 0, 2, 4 (IQ1's
// grid bytes hold it in bits 0-1: << 1; IQ2's magnitude byte 8 / 25 / 43 in bits 4-5 after its sign: >> 3)
template <bool IQ1> __device__ __attribute__((always_inline)) inline u4 grid_pick(uint64_t grid, Iq1Halves v) {
  u4 out;
#pragma unroll
  for (int w = 0; w < 2; w++) {
    const uint32_t g = (uint32_t) (grid >> (32 * w));
    const uint32_t base = (IQ1 ? g << 1 : g >> 3) & 0x06060606u; /* the 4 values' byte offsets */
#if defined(__CUDACC__)
    const uint32_t nib0 = (base & 0x0606u) * 17u + 0x1010u;
    const uint32_t nib1 = (base >> 16) * 17u + 0x1010u;
    out[2 * w] = __byte_perm(v.s1, v.s0, nib0);
    out[2 * w + 1] = __byte_perm(v.s1, v.s0, nib1);
#else
    /* a pair's selector: its two offsets each twice (bytes 0, 0, 1, 1 of base), the high byte of each half +1 */
    const uint32_t sel0 = gl_perm(0, base, 0x01010000u) | 0x01000100u;
    const uint32_t sel1 = gl_perm(0, base, 0x03030202u) | 0x01000100u;
    out[2 * w] = gl_perm(v.s0, v.s1, sel0), out[2 * w + 1] = gl_perm(v.s0, v.s1, sel1);
#endif
  }
  return out;
}
__device__ __attribute__((always_inline)) inline h8 iq1_pick(uint64_t grid, Iq1Halves v) { return gl_bit_cast<h8>(grid_pick<true>(grid, v)); }
__device__ __attribute__((always_inline)) inline h8 iq1_h(uint64_t grid, float dl, float delta) { return iq1_pick(grid, iq1_halves(dl, delta)); }

// the IQ2 grids' |values| are 8, 25 and 43 alone: a scale's three f16 products made once, a chunk's halves picked by
// permutes (grid_pick's, a byte's offset (c >> 3) & 6: 0 for 8, 2 for 25, 4 for 43) - each value the product's f16,
// grid_h's bits (the product exact in F32: 16 bits by 6)
__device__ __attribute__((always_inline)) inline Iq1Halves iq2_mags(float db) {
  float x = mul(db, 8.0f), y = mul(db, 25.0f), z = mul(db, 43.0f);
  gl_keep3(x, y, z);  // grid_h's: the product, then f16 - not a fused v_fma_mixlo_f16 (a -0's +0)
  const gl_f16 a = (gl_f16) x, b = (gl_f16) y, c = (gl_f16) z;
  return {(uint32_t) gl_bit_cast<uint16_t>(c),
          (uint32_t) gl_bit_cast<uint16_t>(a) | (uint32_t) gl_bit_cast<uint16_t>(b) << 16};
}
__device__ __attribute__((always_inline)) inline u4 iq2_pick(uint64_t grid, Iq1Halves v) { return grid_pick<false>(grid, v); }

// Q2_K's 4 exact f16 values per 16-value sub-group, looked up via byte permutes (0-ULP identical to decode<kQ2_K>)
__device__ inline void q2k_lut_h(float dl, float ml, uint32_t& lut_lo, uint32_t& lut_hi) {
  uint16_t h[4];
#pragma unroll
  for (int q = 0; q < 4; q++) {
    float v = __fsub_rn(mul(dl, (float) q), ml);
    gl_keep(v);
    h[q] = gl_bit_cast<uint16_t>((gl_f16) v);
  }
  lut_lo = (uint32_t) (h[0] & 0xFFu) | ((uint32_t) (h[1] & 0xFFu) << 8) |
           ((uint32_t) (h[2] & 0xFFu) << 16) | ((uint32_t) (h[3] & 0xFFu) << 24);
  lut_hi = (uint32_t) (h[0] >> 8) | ((uint32_t) (h[1] >> 8) << 8) |
           ((uint32_t) (h[2] >> 8) << 16) | ((uint32_t) (h[3] >> 8) << 24);
}
__device__ inline h8 q2k_chunk_h(uint32_t q0, uint32_t q1, int shift, uint32_t lut_lo, uint32_t lut_hi) {
  u4 o;
#pragma unroll
  for (int w = 0; w < 2; w++) {
    const uint32_t c = ((w ? q1 : q0) >> shift) & 0x03030303u;
    const uint32_t lo = gl_perm(0, lut_lo, c);
    const uint32_t hi = gl_perm(0, lut_hi, c);
    o[2 * w] = gl_perm(hi, lo, 0x05010400u);
    o[2 * w + 1] = gl_perm(hi, lo, 0x07030602u);
  }
  return gl_bit_cast<h8>(o);
}

template <> __device__ inline h8 decode_h<kQ2_K>(const uint8_t* b, int k) {
  const int g = k / 2, l0 = (k % 4) * kChunk, shift = 2 * ((k % 16) / 4);
  uint32_t lut_lo, lut_hi;
  q2k_lut_h(mul(f16(ld16(b + 80)), (float) (b[g] & 0x0F)),
            mul(f16(ld16(b + 82)), (float) (b[g] >> 4)), lut_lo, lut_hi);
  uint32_t qw[2];
  __builtin_memcpy(qw, b + 16 + 32 * (k / 16) + l0, sizeof qw);
  return q2k_chunk_h(qw[0], qw[1], shift, lut_lo, lut_hi);
}

// 4 sign bits (low nibble) -> 4 high-byte f16 sign bits (0x80 per negative lane): zero table loads, exact for 0..15
__device__ __attribute__((always_inline)) inline uint32_t sign4_hi(uint32_t s4) {
  return ((s4 & 0x0Fu) * 0x10204080u) & 0x80808080u;
}
// 8-entry f16 LUT for IQ3_S ({1,3,5,7,9,11,13,15}) or IQ3_XXS ({4,12,20,28,36,44,52,62}) via gl_perm, with db's
// sign folded into hi0/hi1 (0-ULP identical to decode<kIQ3_S> / decode<kIQ3_XXS> rounded to f16)
template <bool IQ3S>
__device__ __attribute__((always_inline)) inline void iq3_lut_h(float db, uint32_t& lo0, uint32_t& lo1,
                                                                uint32_t& hi0, uint32_t& hi1) {
  const float a = __builtin_fabsf(db);
  const uint32_t ds_hi = (__float_as_uint(db) >> 31) ? 0x80808080u : 0u;
  float v0 = mul(a, IQ3S ? 1.0f : 4.0f),   v1 = mul(a, IQ3S ? 3.0f : 12.0f);
  float v2 = mul(a, IQ3S ? 5.0f : 20.0f),  v3 = mul(a, IQ3S ? 7.0f : 28.0f);
  float v4 = mul(a, IQ3S ? 9.0f : 36.0f),  v5 = mul(a, IQ3S ? 11.0f : 44.0f);
  float v6 = mul(a, IQ3S ? 13.0f : 52.0f), v7 = mul(a, IQ3S ? 15.0f : 62.0f);
  gl_keep3(v0, v1, v2);
  gl_keep3(v3, v4, v5);
  gl_keep(v6);
  gl_keep(v7);
  const uint32_t p01 = (uint32_t) gl_bit_cast<uint16_t>((gl_f16) v0) |
                       ((uint32_t) gl_bit_cast<uint16_t>((gl_f16) v1) << 16);
  const uint32_t p23 = (uint32_t) gl_bit_cast<uint16_t>((gl_f16) v2) |
                       ((uint32_t) gl_bit_cast<uint16_t>((gl_f16) v3) << 16);
  const uint32_t p45 = (uint32_t) gl_bit_cast<uint16_t>((gl_f16) v4) |
                       ((uint32_t) gl_bit_cast<uint16_t>((gl_f16) v5) << 16);
  const uint32_t p67 = (uint32_t) gl_bit_cast<uint16_t>((gl_f16) v6) |
                       ((uint32_t) gl_bit_cast<uint16_t>((gl_f16) v7) << 16);
  lo0 = gl_perm(p23, p01, 0x06040200u);
  hi0 = gl_perm(p23, p01, 0x07050301u) ^ ds_hi;
  lo1 = gl_perm(p67, p45, 0x06040200u);
  hi1 = gl_perm(p67, p45, 0x07050301u) ^ ds_hi;
}
template <int Shift>
__device__ __attribute__((always_inline)) inline h8 iq3_pick_h(uint32_t g0, uint32_t g1, uint32_t lo0, uint32_t lo1,
                                                               uint32_t hi0, uint32_t hi1, uint32_t signs8) {
  const uint32_t c0 = (g0 >> Shift) & 0x07070707u;
  const uint32_t c1 = (g1 >> Shift) & 0x07070707u;
  const uint32_t l0 = gl_perm(lo1, lo0, c0);
  const uint32_t h0 = gl_perm(hi1, hi0, c0) ^ sign4_hi(signs8);
  const uint32_t l1 = gl_perm(lo1, lo0, c1);
  const uint32_t h1 = gl_perm(hi1, hi0, c1) ^ sign4_hi(signs8 >> 4);
  u4 o;
  o[0] = gl_perm(h0, l0, 0x05010400u);
  o[1] = gl_perm(h0, l0, 0x07030602u);
  o[2] = gl_perm(h1, l1, 0x05010400u);
  o[3] = gl_perm(h1, l1, 0x07030602u);
  return gl_bit_cast<h8>(o);
}

// Q3_K's 8 exact f16 values {-4..+3} * dl looked up via 8-entry byte permutes (0-ULP identical to decode<kQ3_K>)
__device__ inline void q3k_lut_h(float dl, uint32_t& lo0, uint32_t& lo1, uint32_t& hi0, uint32_t& hi1) {
  float v0 = mul(dl, -4.0f), v4 = mul(dl, 0.0f), v5 = mul(dl, 1.0f), v6 = mul(dl, 2.0f), v7 = mul(dl, 3.0f);
  gl_keep(v0);
  gl_keep(v4);
  gl_keep3(v5, v6, v7);
  const uint16_t h0 = gl_bit_cast<uint16_t>((gl_f16) v0);
  const uint16_t h4 = gl_bit_cast<uint16_t>((gl_f16) v4);
  const uint16_t h5 = gl_bit_cast<uint16_t>((gl_f16) v5);
  const uint16_t h6 = gl_bit_cast<uint16_t>((gl_f16) v6);
  const uint16_t h7 = gl_bit_cast<uint16_t>((gl_f16) v7);
  const uint16_t h1 = (uint16_t) (h7 ^ 0x8000u);
  const uint16_t h2 = (uint16_t) (h6 ^ 0x8000u);
  const uint16_t h3 = (uint16_t) (h5 ^ 0x8000u);
  const uint32_t p01 = (uint32_t) h0 | ((uint32_t) h1 << 16);
  const uint32_t p23 = (uint32_t) h2 | ((uint32_t) h3 << 16);
  const uint32_t p45 = (uint32_t) h4 | ((uint32_t) h5 << 16);
  const uint32_t p67 = (uint32_t) h6 | ((uint32_t) h7 << 16);
  lo0 = gl_perm(p23, p01, 0x06040200u);
  hi0 = gl_perm(p23, p01, 0x07050301u);
  lo1 = gl_perm(p67, p45, 0x06040200u);
  hi1 = gl_perm(p67, p45, 0x07050301u);
}
template <> __device__ inline h8 decode_h<kQ3_K>(const uint8_t* b, int k) {
  const int n = k >> 4, r = k & 15, j = r >> 2, sub = (r >> 1) & 1, l0 = (r & 1) * kChunk;
  const int g = 8 * n + 2 * j + sub, grp = g >> 2, w = g & 3;
  const uint8_t* sc = b + 96;
#if defined(__CUDACC__)
  const int low = (__ldg(sc + ((grp & 1) ? (4 + w) : w)) >> ((grp & 2) ? 4 : 0)) & 0x0F;
  const int sc6 = low | (((__ldg(sc + 8 + w) >> (2 * grp)) & 0x03) << 4);
  const float dl = mul(f16(__ldg((const uint16_t*) (b + 108))), (float) (sc6 - 32));
  const uint64_t qs64 = ldg64_u(b + 32 + 32 * n + 16 * sub + l0);
  const uint64_t hm64 = ldg64_u(b + 16 * sub + l0);
#else
  const int low = (sc[(grp & 1) ? (4 + w) : w] >> ((grp & 2) ? 4 : 0)) & 0x0F;
  const int sc6 = low | (((sc[8 + w] >> (2 * grp)) & 0x03) << 4);
  const float dl = mul(f16(ld16(b + 108)), (float) (sc6 - 32));
  const uint64_t qs64 = ld64_u(b + 32 + 32 * n + 16 * sub + l0);
  const uint64_t hm64 = ld64_u(b + 16 * sub + l0);
#endif
  uint32_t lo0, lo1, hi0, hi1;
  q3k_lut_h(dl, lo0, lo1, hi0, hi1);
  const int bit = 4 * n + j;
  const uint32_t q0 = (((uint32_t) qs64 >> (2 * j)) & 0x03030303u) | ((((uint32_t) hm64 >> bit) & 0x01010101u) << 2);
  const uint32_t q1 =
      (((uint32_t) (qs64 >> 32) >> (2 * j)) & 0x03030303u) | ((((uint32_t) (hm64 >> 32) >> bit) & 0x01010101u) << 2);
  u4 o;
#pragma unroll
  for (int ww = 0; ww < 2; ww++) {
    const uint32_t c = ww ? q1 : q0;
    const uint32_t lo = gl_perm(lo1, lo0, c);
    const uint32_t hi = gl_perm(hi1, hi0, c);
    o[2 * ww] = gl_perm(hi, lo, 0x05010400u);
    o[2 * ww + 1] = gl_perm(hi, lo, 0x07030602u);
  }
  return gl_bit_cast<h8>(o);
}

template <> __device__ inline h8 decode_h<kQ6_K>(const uint8_t* b, int k) {
  const int g = k / 4, h = g / 4, r = g % 4, l0 = (k % 4) * kChunk;
  const float d = mul(f16(ld16(b + 208)), (float) ((const int8_t*) (b + 192))[(g * 32 + l0) / 16]);
  const uint32_t sh_l = 4 * (r / 2), sh_h = 2 * r;
  uint32_t qlw[2], qhw[2];
  __builtin_memcpy(qlw, b + h * 64 + (r % 2) * 32 + l0, sizeof qlw);
  __builtin_memcpy(qhw, b + 128 + h * 32 + l0, sizeof qhw);
  h8 out;
#pragma unroll
  for (int w = 0; w < 2; w++) {
    const uint32_t q = ((qlw[w] >> sh_l) & 0x0F0F0F0Fu) | (((qhw[w] >> sh_h) & 0x03030303u) << 4);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      float v = mul(d, (float) ((int) ((q >> (8 * j)) & 0xFFu) - 32));
      gl_keep(v);
      out[4 * w + j] = (gl_f16) v;
    }
  }
  return out;
}

template <> __device__ inline h8 decode_h<kIQ1_M>(const uint8_t* b, int k) {
  const uint64_t sc = *(const uint64_t*) (b + 48);
  const uint32_t s0 = (uint32_t) sc & 0xFFFF, s1 = (uint32_t) (sc >> 16) & 0xFFFF;
  const uint32_t s2 = (uint32_t) (sc >> 32) & 0xFFFF, s3 = (uint32_t) (sc >> 48);
  const float d = f16((s0 >> 12) | ((s1 >> 8) & 0x00F0) | ((s2 >> 4) & 0x0F00) | (s3 & 0xF000));
  const int s = (int) ((sc >> (16 * (k / 8) + 3 * ((k / 2) % 4))) & 0x07);
  const float dl = mul(d, (float) (2 * s + 1));
  const uint32_t h = (b[32 + k / 2] >> (4 * (k % 2))) & 0x0Fu;
  const Iq1Halves v = iq1_halves(dl, h & 0x08u ? -kIq1Delta : kIq1Delta);
#if defined(__CUDACC__)
  return iq1_pick(__ldg(&kIq1sGrid[b[k] | (h & 0x07u) << 8]), v);
#else
  return iq1_pick(kIq1sGrid[b[k] | (h & 0x07u) << 8], v);
#endif
}

// N chunks k .. k + N - 1 of one block as f16 (decode_h's each): one at a time, but Q4_K's group's scales once
// (N chunks of one 32-value group: k a multiple of N, k % 4 + N <= 4)
template <Type T, int N>
__device__ __attribute__((always_inline)) inline void decode_hn(const uint8_t* b, int k, h8* out) {
  if constexpr (T == kQ5_K && N > 1) {
    static_assert(N == 2 || N == 4, "a run within one group");
    const int g = k / 4, l0 = (k % 4) * kChunk, h = 8 * (g % 4);
    const uint32_t dd = *(const uint32_t*) b;
    const uint32_t a0 = *(const uint32_t*) (b + 4) >> h, a1 = *(const uint32_t*) (b + 8) >> h,
                   a2 = *(const uint32_t*) (b + 12) >> h;
    const uint32_t s = g < 4 ? a0 & 0x3F : (a2 & 0x0F) | ((a0 >> 2) & 0x30);
    const uint32_t m = g < 4 ? a1 & 0x3F : ((a2 >> 4) & 0x0F) | ((a1 >> 2) & 0x30);
    const float d = mul(f16(dd & 0xFFFF), (float) s), ndm = -mul(f16(dd >> 16), (float) m);
    const uint32_t sh = 4 * (g % 2);
    uint32_t q[2 * N];
    #pragma unroll
    for (int i = 0; i < N / 2; i++) {
      const uint4 w = *(const uint4*) (b + 48 + (g / 2) * 32 + l0 + 16 * i);
      const uint4 hb = *(const uint4*) (b + 16 + l0 + 16 * i);
      q[4 * i + 0] = ((w.x >> sh) & 0x0F0F0F0Fu) | (((hb.x >> g) & 0x01010101u) << 4);
      q[4 * i + 1] = ((w.y >> sh) & 0x0F0F0F0Fu) | (((hb.y >> g) & 0x01010101u) << 4);
      q[4 * i + 2] = ((w.z >> sh) & 0x0F0F0F0Fu) | (((hb.z >> g) & 0x01010101u) << 4);
      q[4 * i + 3] = ((w.w >> sh) & 0x0F0F0F0Fu) | (((hb.w >> g) & 0x01010101u) << 4);
    }
    #pragma unroll
    for (int i = 0; i < N; i++)
      #pragma unroll
      for (int j = 0; j < kChunk; j++) {
        float v = __fmaf_rn(d, (float) ((q[2 * i + j / 4] >> (8 * (j % 4))) & 0xFF), ndm);
        gl_keep(v);  // decode_h's: F32, then f16
        out[i][j] = (gl_f16) v;
      }
  } else if constexpr (T == kQ5_KR && N > 1) {
    static_assert(N == 2 || N == 4, "a run within one group");
    const int r = k / 32, c = k % 32, g = c / 4;
    const uint8_t* seg = b + kQ5rHead + g * kQ5rSeg;
#if defined(__CUDACC__)
    const uint32_t dd = __ldg((const uint32_t*) (b + r * 4));
    const uint32_t sm = __ldg((const uint16_t*) (seg + kQ5rSm + r * 2));
#else
    const uint32_t dd = *(const uint32_t*) (b + r * 4);
    const uint32_t sm = ld16(seg + kQ5rSm + r * 2);
#endif
    const float d = mul(f16(dd & 0xFFFF), (float) (sm & 0xFF)), ndm = -mul(f16(dd >> 16), (float) (sm >> 8));
    auto chunk_h = [&](uint32_t qs, uint32_t qh) {
      h8 out_c;
#pragma unroll
      for (int j = 0; j < kChunk; j++) {
        const uint32_t q = ((qs >> (4 * j)) & 0x0Fu) | (((qh >> j) & 1u) << 4);
        float v = __fmaf_rn(d, (float) q, ndm);
        gl_keep(v);  // decode_h's: F32, then f16
        out_c[j] = (gl_f16) v;
      }
      return out_c;
    };
    if constexpr (N == 4) {
#if defined(__CUDACC__)
      const uint64_t qs0 = __ldg((const uint64_t*) (seg + r * 8));
      const uint64_t qs1 = __ldg((const uint64_t*) (seg + (kQ5rRows + r) * 8));
      const uint32_t qh0 = __ldg((const uint16_t*) (seg + kQ5rQh + r * 2));
      const uint32_t qh1 = __ldg((const uint16_t*) (seg + kQ5rQh + (kQ5rRows + r) * 2));
#else
      const uint64_t qs0 = *(const uint64_t*) (seg + r * 8);
      const uint64_t qs1 = *(const uint64_t*) (seg + (kQ5rRows + r) * 8);
      const uint32_t qh0 = ld16(seg + kQ5rQh + r * 2);
      const uint32_t qh1 = ld16(seg + kQ5rQh + (kQ5rRows + r) * 2);
#endif
      out[0] = chunk_h((uint32_t) qs0, qh0);
      out[1] = chunk_h((uint32_t) qs1, qh1);
      out[2] = chunk_h((uint32_t) (qs0 >> 32), qh0 >> 8);
      out[3] = chunk_h((uint32_t) (qs1 >> 32), qh1 >> 8);
    } else {
      const int gg = (c % 4) / 2;
#if defined(__CUDACC__)
      const uint32_t qs0 = __ldg((const uint32_t*) (seg + r * 8 + gg * 4));
      const uint32_t qs1 = __ldg((const uint32_t*) (seg + (kQ5rRows + r) * 8 + gg * 4));
      const uint32_t qh0 = __ldg(seg + kQ5rQh + r * 2 + gg);
      const uint32_t qh1 = __ldg(seg + kQ5rQh + (kQ5rRows + r) * 2 + gg);
#else
      const uint32_t qs0 = *(const uint32_t*) (seg + r * 8 + gg * 4);
      const uint32_t qs1 = *(const uint32_t*) (seg + (kQ5rRows + r) * 8 + gg * 4);
      const uint32_t qh0 = seg[kQ5rQh + r * 2 + gg];
      const uint32_t qh1 = seg[kQ5rQh + (kQ5rRows + r) * 2 + gg];
#endif
      out[0] = chunk_h(qs0, qh0);
      out[1] = chunk_h(qs1, qh1);
    }
  } else if constexpr (T == kQ4_K && N > 1) {
    static_assert(N == 2 || N == 4, "a run within one group");
    const int g = k / 4, l0 = (k % 4) * kChunk, h = 8 * (g % 4);
#if defined(__CUDACC__)
    const uint32_t dd = __ldg((const uint32_t*) b);
    const uint32_t a0 = __ldg((const uint32_t*) (b + 4)) >> h, a1 = __ldg((const uint32_t*) (b + 8)) >> h,
                   a2 = __ldg((const uint32_t*) (b + 12)) >> h;
#else
    const uint32_t dd = *(const uint32_t*) b;
    const uint32_t a0 = *(const uint32_t*) (b + 4) >> h, a1 = *(const uint32_t*) (b + 8) >> h,
                   a2 = *(const uint32_t*) (b + 12) >> h;
#endif
    const uint32_t s = g < 4 ? a0 & 0x3F : (a2 & 0x0F) | ((a0 >> 2) & 0x30);
    const uint32_t m = g < 4 ? a1 & 0x3F : ((a2 >> 4) & 0x0F) | ((a1 >> 2) & 0x30);
    const float d = mul(f16(dd & 0xFFFF), (float) s), ndm = -mul(f16(dd >> 16), (float) m);
    const uint32_t sh = 4 * (g % 2);
    uint32_t q[2 * N];
    #pragma unroll
    for (int i = 0; i < N / 2; i++) {
#if defined(__CUDACC__)
      const uint4 w = __ldg((const uint4*) (b + 16 + (g / 2) * 32 + l0 + 16 * i));
#else
      const uint4 w = *(const uint4*) (b + 16 + (g / 2) * 32 + l0 + 16 * i);
#endif
      q[4 * i] = (w.x >> sh) & 0x0F0F0F0Fu, q[4 * i + 1] = (w.y >> sh) & 0x0F0F0F0Fu;
      q[4 * i + 2] = (w.z >> sh) & 0x0F0F0F0Fu, q[4 * i + 3] = (w.w >> sh) & 0x0F0F0F0Fu;
    }
    #pragma unroll
    for (int i = 0; i < N; i++)
      #pragma unroll
      for (int j = 0; j < kChunk; j++) {
        float v = __fmaf_rn(d, (float) ((q[2 * i + j / 4] >> (8 * (j % 4))) & 0xFF), ndm);
        gl_keep(v);  // decode_h's: F32, then f16
        out[i][j] = (gl_f16) v;
      }
  } else if constexpr (T == kIQ3_XXS && N > 1) {  // a group's scale + 8-entry f16 LUT once + permute & inline sign mask (0-ULP)
    static_assert(N == 2 || N == 4, "a run within one group");
    const uint32_t aux = ld32_u(b + 2 + 64 + (k / 4) * 4);
    const float db = mul(mul(f16(ld16(b)), 0.5f + (float) (aux >> 28)), 0.5f);
    uint32_t lo0, lo1, hi0, hi1;
    iq3_lut_h<false>(db, lo0, lo1, hi0, hi1);
    const uint8_t* q = b + 2 + (k / 4) * 8 + (k % 4) * 2;
    const uint64_t qs64 = N == 4 ? ld64_u(q) : (uint64_t) ld32_u(q);
    const uint32_t q0 = (uint32_t) qs64, q1 = (uint32_t) (qs64 >> 32);
    #pragma unroll
    for (int i = 0; i < N; i++) {
      const uint32_t w = (i < 2 ? q0 : q1) >> (16 * (i % 2));
      const uint32_t s7 = (aux >> (7 * ((k + i) % 4))) & 0x7Fu;
      const uint32_t signs8 = s7 | ((uint32_t) (__popc(s7) & 1) << 7);
      out[i] = iq3_pick_h<3>(kIq3xxsGrid[w & 0xFFu], kIq3xxsGrid[(w >> 8) & 0xFFu], lo0, lo1, hi0, hi1, signs8);
    }
  } else if constexpr (T == kIQ3_S && N > 1) {  // the group's scale + 8-entry f16 LUT once + permute & inline sign mask (0-ULP)
    static_assert(N == 2 || N == 4, "a run within one group");
    const float db = mul(f16(ld16(b)), (float) iq3s_s21(b, k / 4));
    uint32_t lo0, lo1, hi0, hi1;
    iq3_lut_h<true>(db, lo0, lo1, hi0, hi1);
    const uint32_t qh = b[kIq3sQh + k / 4] >> (2 * (k % 4));
    const uint8_t* q = b + kIq3sQs + 2 * k;
    const uint64_t qs64 = N == 4 ? ld64_u(q) : (uint64_t) ld32_u(q);
    const uint32_t q0 = (uint32_t) qs64, q1 = (uint32_t) (qs64 >> 32);
    const uint32_t sg = N == 4 ? ld32_u(b + kIq3sSigns + k) : ld16(b + kIq3sSigns + k);
    #pragma unroll
    for (int i = 0; i < N; i++) {
      const uint32_t w = (i < 2 ? q0 : q1) >> (16 * (i % 2));
      const uint32_t h = qh >> (2 * i);
      out[i] = iq3_pick_h<1>(kIq3sGrid[(w & 0xFFu) | (h & 1u) << 8], kIq3sGrid[((w >> 8) & 0xFFu) | (h & 2u) << 7],
                             lo0, lo1, hi0, hi1, sg >> (8 * i));
    }
  } else if constexpr (T == kIQ2_S && N > 1) {  // the group's d, scales, high bits, indices, and signs once (3-mul permute)
    static_assert(N == 2 || N == 4, "a run within one group");
    const float d = f16(ld16(b));
    const uint32_t sc = b[74 + k / 4];
    const uint32_t ds = __float_as_uint(d) >> 31 ? 0x80008000u : 0u;
    const uint32_t qh = b[66 + k / 4] >> (2 * (k % 4));
    const uint32_t qs = N == 4 ? ld32(b + 2 + k) : ld16(b + 2 + k);
    const uint32_t sg = N == 4 ? ld32(b + 34 + k) : ld16(b + 34 + k);
    const Iq1Halves v0 = iq2_mags(__builtin_fabsf(mul(mul(d, 0.5f + (float) ((sc >> (4 * ((k / 2) % 2))) & 0x0F)), 0.25f)));
    const Iq1Halves v1 = N == 4 ? iq2_mags(__builtin_fabsf(mul(mul(d, 0.5f + (float) (sc >> 4)), 0.25f))) : v0;
    #pragma unroll
    for (int i = 0; i < N; i++) {
      const uint64_t grid = kIq2sGrid[((qs >> (8 * i)) & 0xFFu) | ((qh >> (2 * i)) & 0x03u) << 8];
      const u4 m = *(const u4*) kSignMasks8.m[(sg >> (8 * i)) & 0xFFu] ^ u4{ds, ds, ds, ds};
      out[i] = gl_bit_cast<h8>(iq2_pick(grid, i < 2 ? v0 : v1) ^ m);
    }
  } else if constexpr (T == kIQ2_XXS && N > 1) {  // a group's d, aux word, and index bytes once (3-mul permute)
    static_assert(N == 2 || N == 4, "a run within one group");
    const uint8_t* q = b + 2 + (k / 4) * 8;
    const uint32_t qw = ld32(q), aux = ld32(q + 4);
    const float db = mul(mul(f16(ld16(b)), 0.5f + (float) (aux >> 28)), 0.25f);
    const Iq1Halves v = iq2_mags(__builtin_fabsf(db));
    const uint32_t ds = __float_as_uint(db) >> 31 ? 0x80008000u : 0u;
    #pragma unroll
    for (int i = 0; i < N; i++) {
      const u4 m = *(const u4*) kSignMasks.m[(aux >> (7 * ((k + i) % 4))) & 0x7F] ^ u4{ds, ds, ds, ds};
      out[i] = gl_bit_cast<h8>(iq2_pick(kIq2xxsGrid[(qw >> (8 * ((k + i) % 4))) & 0xFFu], v) ^ m);
    }
  } else if constexpr (T == kIQ2_XS && N > 1) {  // the group's d, scales, and index words once (3-mul permute)
    static_assert(N == 2 || N == 4, "a run within one group");
    const float d = f16(ld16(b));
    const uint32_t sc = b[66 + k / 4];
    const uint32_t ds = __float_as_uint(d) >> 31 ? 0x80008000u : 0u;
    const Iq1Halves v0 = iq2_mags(__builtin_fabsf(mul(mul(d, 0.5f + (float) ((sc >> (4 * ((k / 2) % 2))) & 0x0F)), 0.25f)));
    const Iq1Halves v1 = N == 4 ? iq2_mags(__builtin_fabsf(mul(mul(d, 0.5f + (float) (sc >> 4)), 0.25f))) : v0;
    uint32_t qw[N / 2];
    #pragma unroll
    for (int i = 0; i < N / 2; i++) qw[i] = ld32(b + 2 + 2 * k + 4 * i);
    #pragma unroll
    for (int i = 0; i < N; i++) {
      const uint32_t q = (qw[i / 2] >> (16 * (i % 2))) & 0xFFFFu;
      const u4 m = *(const u4*) kSignMasks.m[q >> 9] ^ u4{ds, ds, ds, ds};
      out[i] = gl_bit_cast<h8>(iq2_pick(kIq2xsGrid[q & 511], i < 2 ? v0 : v1) ^ m);
    }
  } else if constexpr (T == kIQ4_NL && N > 1) {  // the block's d and its 16 code bytes once
    static_assert(N == 2 || N == 4, "a run within one block");
    const float d = f16(ld16(b));
    uint32_t w[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) w[i] = ld32(b + 2 + 4 * i);
#pragma unroll
    for (int i = 0; i < N; i++) {  // k even: chunk k + i's bytes w[2 (i % 2)] on, its nibble (k + i) / 2's
      const uint32_t sh = 4 * (uint32_t) ((k + i) / 2);
      out[i] = scaled_bytes_h(iq4nl_bytes((w[2 * (i % 2)] >> sh) & 0x0F0F0F0Fu),
                              iq4nl_bytes((w[2 * (i % 2) + 1] >> sh) & 0x0F0F0F0Fu), d);
    }
  } else if constexpr (T == kIQ4_XS && N > 1) {  // the group's scale and its 16 code bytes once
    static_assert(N == 2 || N == 4, "a run within one group");
    const int g = k / 4;
    const int ls = ((b[4 + g / 2] >> (4 * (g % 2))) & 0x0F) | ((ld16(b + 2) >> (2 * g)) & 0x03) << 4;
    const float dl = mul(f16(ld16(b)), (float) (ls - 32));
    // two 8-byte loads: a block is 136 bytes, so its codes are 8-byte aligned, a 16-byte load every other block not
    const uint2 lo = *(const uint2*) (b + 8 + 16 * g), hi = *(const uint2*) (b + 16 + 16 * g);
    const uint32_t w[4] = {lo.x, lo.y, hi.x, hi.y};
#pragma unroll
    for (int i = 0; i < N; i++) {  // k even: chunk k + i's bytes w[2 (i % 2)] on, its nibble ((k + i) % 4) / 2's
      const uint32_t sh = 4 * (uint32_t) (((k + i) % 4) / 2);
      out[i] = scaled_bytes_h(iq4nl_bytes((w[2 * (i % 2)] >> sh) & 0x0F0F0F0Fu),
                              iq4nl_bytes((w[2 * (i % 2) + 1] >> sh) & 0x0F0F0F0Fu), dl);
    }
  } else if constexpr (T == kMXFP4 && N > 1) {  // a 32-value block's E8M0 scale and 16 code bytes loaded once
    static_assert(N == 2 || N == 4, "a run within one block");
    uint32_t e;
    uint64_t qw[2];
#if defined(__CUDACC__)
    ldg_mxfp4_block(b, e, qw[0], qw[1]);
#else
    e = b[0];
    __builtin_memcpy(qw, b + 1, sizeof qw);
#endif
    if (__builtin_expect(e > 133u, 0)) {
#pragma unroll
      for (int i = 0; i < N; i++) out[i] = mxfp4_decode_slow_raw(e, qw[0], qw[1], k + i);
      return;
    }
    using h2v = gl_h2;
    const gl_f16 d = mxfp4_scale_f16(e);
    const h2v dd = {d, d};
    const uint32_t w[4] = {(uint32_t) qw[0], (uint32_t) (qw[0] >> 32), (uint32_t) qw[1], (uint32_t) (qw[1] >> 32)};
#pragma unroll
    for (int i = 0; i < N; i++) {  // k even: chunk k + i's bytes w[2 (i % 2)] on, its nibble (k + i) / 2's
      const uint32_t sh = 4u * (uint32_t) ((k + i) / 2);
      u4 o;
      for (int j = 0; j < 2; j++) {
        const uint32_t hb = mxfp4_high_bytes(w[2 * (i % 2) + j] >> sh);
        const uint32_t p01 = gl_perm(0, hb, 0x010C000Cu), p23 = gl_perm(0, hb, 0x030C020Cu);
        o[2 * j] = gl_bit_cast<uint32_t>(gl_bit_cast<h2v>(p01) * dd);
        o[2 * j + 1] = gl_bit_cast<uint32_t>(gl_bit_cast<h2v>(p23) * dd);
      }
      out[i] = gl_bit_cast<h8>(o);
    }
  } else if constexpr (T == kMXFP8 && N > 1) {  // a 32-value block's E8M0 scale loaded once for N chunks
    static_assert(N == 2 || N == 4, "a run within one block");
    uint32_t e;
    uint64_t qw[N];
#if defined(__CUDACC__)
    if constexpr (N == 4) {
      ldg_mxfp8_block4(b, e, qw);
    } else {
      e = __ldg(b);
      qw[0] = ldg64_u(b + 1 + k * kChunk);
      qw[1] = ldg64_u(b + 1 + (k + 1) * kChunk);
    }
#else
    e = b[0];
    __builtin_memcpy(qw, b + 1 + k * kChunk, sizeof qw);
#endif
    mxfp8_decode_raw<N>(b, k, e, qw, out);
  } else if constexpr (T == kFP8_128 && N > 1) {  // a 128-value block's F32 scale + N chunks loaded in one burst
    static_assert(N == 2 || N == 4, "a run within one block");
    const uint32_t du = *(const uint32_t*) b;
    const uint32_t* qp = (const uint32_t*) (b + 4 + k * kChunk);
    uint32_t q[2 * N];
#pragma unroll
    for (int i = 0; i < 2 * N; i++) q[i] = qp[i];
    uint32_t nan = 0;
#pragma unroll
    for (int i = 0; i < 2 * N; i++) nan |= ((q[i] & 0x7F7F7F7Fu) + 0x01010101u);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    if (__builtin_expect((nan & 0x80808080u) == 0u && fp8_128_fast_ok(du), 1)) {
      const uint32_t d2 = gl_f16_splat(gl_bit_cast<uint16_t>((gl_f16) __uint_as_float(du)));
#pragma unroll
      for (int i = 0; i < N; i++) out[i] = fp8_128_words_hw_h(q[2 * i], q[2 * i + 1], d2);
    } else if (__builtin_expect((nan & 0x80808080u) == 0u, 1)) {
#pragma unroll
      for (int i = 0; i < N; i++) out[i] = fp8_128_words_f32_hw_h(du, q[2 * i], q[2 * i + 1]);
    } else {
#pragma unroll
      for (int i = 0; i < N; i++) out[i] = fp8_128_chunk_slow_raw(du, q[2 * i], q[2 * i + 1]);
    }
#else
    const uint32_t exp_d = (du >> 23) & 0xFFu;
    const float d256 = __uint_as_float(du + (8u << 23));
#if !defined(__CUDACC__)
    if (__builtin_expect((nan & 0x80808080u) == 0u && fp8_128_pk_ok(du, exp_d), 1)) {
      const gl_f16 d256_h = (gl_f16) d256;
#pragma unroll
      for (int i = 0; i < N; i++) out[i] = fp8_128_words_pk_h(q[2 * i], q[2 * i + 1], d256_h);
    } else
#endif
    if ((nan & 0x80808080u) || exp_d < 16u || exp_d > 238u) {
#pragma unroll
      for (int i = 0; i < N; i++) out[i] = fp8_128_chunk_slow_raw(du, q[2 * i], q[2 * i + 1]);
    } else {
#pragma unroll
      for (int i = 0; i < N; i++) out[i] = fp8_128_words_h(q[2 * i], q[2 * i + 1], d256);
    }
#endif
  } else if constexpr (T == kQ2_0 && N > 1) {  // a 64-value block's 4-entry f16 LUT built once for N chunks
    static_assert(N == 2 || N == 4, "a run within one block");
    uint32_t lut_lo, lut_hi;
    q2_0_lut_h((uint16_t) ld16(b), lut_lo, lut_hi);
    const uint32_t q0 = ld32(b + 2 + 2 * k);
    out[0] = q2_0_chunk_h(q0 & 0xFFFFu, lut_lo, lut_hi);
    out[1] = q2_0_chunk_h(q0 >> 16, lut_lo, lut_hi);
    if constexpr (N == 4) {
      const uint32_t q1 = ld32(b + 2 + 2 * k + 4);
      out[2] = q2_0_chunk_h(q1 & 0xFFFFu, lut_lo, lut_hi);
      out[3] = q2_0_chunk_h(q1 >> 16, lut_lo, lut_hi);
    }
  } else if constexpr (T == kQ8_0 && N > 1) {  // a 32-value block's f16 scale loaded once for N chunks
    static_assert(N == 2 || N == 4, "a run within one block");
    uint16_t d_bits;
    uint32_t qw[2 * N];
#if defined(__CUDACC__)
    if constexpr (N == 4) {
      ldg_q8_block4(b, d_bits, qw);
    } else {
      d_bits = __ldg((const uint16_t*) b);
      const uint64_t q0 = ldg64_u(b + 2 + k * kChunk), q1 = ldg64_u(b + 2 + (k + 1) * kChunk);
      qw[0] = (uint32_t) q0, qw[1] = (uint32_t) (q0 >> 32), qw[2] = (uint32_t) q1, qw[3] = (uint32_t) (q1 >> 32);
    }
#else
    d_bits = (uint16_t) ld16(b);
    __builtin_memcpy(qw, b + 2 + k * kChunk, sizeof qw);
#endif
    const uint32_t d2 = gl_f16_splat(d_bits);
#pragma unroll
    for (int i = 0; i < N; i++) {
      u4 o;
      uint32_t lo0, hi0, lo1, hi1;
      gl_q8_dequant4_u32(qw[2 * i], d2, lo0, hi0);
      gl_q8_dequant4_u32(qw[2 * i + 1], d2, lo1, hi1);
      o[0] = lo0, o[1] = hi0, o[2] = lo1, o[3] = hi1;
      out[i] = gl_bit_cast<h8>(o);
    }
  } else if constexpr (T == kQ4_0 && N > 1) {  // a 32-value block's f16 scale and 16 nibble bytes loaded once (0-ULP)
    static_assert(N == 2 || N == 4, "a run within one block");
    uint16_t d_bits;
    uint32_t qw[4];
#if defined(__CUDACC__)
    ldg_q4_0_block(b, d_bits, qw);
#else
    d_bits = (uint16_t) ld16(b);
    __builtin_memcpy(qw, b + 2, sizeof qw);
#endif
    const uint32_t d2 = gl_f16_splat(d_bits);
    if constexpr (N == 4) {
      out[0] = q4_0_pair_h(qw[0] & 0x0F0F0F0Fu, qw[1] & 0x0F0F0F0Fu, d2);
      out[1] = q4_0_pair_h(qw[2] & 0x0F0F0F0Fu, qw[3] & 0x0F0F0F0Fu, d2);
      out[2] = q4_0_pair_h((qw[0] >> 4) & 0x0F0F0F0Fu, (qw[1] >> 4) & 0x0F0F0F0Fu, d2);
      out[3] = q4_0_pair_h((qw[2] >> 4) & 0x0F0F0F0Fu, (qw[3] >> 4) & 0x0F0F0F0Fu, d2);
    } else {
      const uint32_t sh = 4 * (k / 2);
      out[0] = q4_0_pair_h((qw[0] >> sh) & 0x0F0F0F0Fu, (qw[1] >> sh) & 0x0F0F0F0Fu, d2);
      out[1] = q4_0_pair_h((qw[2] >> sh) & 0x0F0F0F0Fu, (qw[3] >> sh) & 0x0F0F0F0Fu, d2);
    }
  } else if constexpr (T == kQ4_128 && N > 1) {  // a 32-value sub-block's F32 scale and 16 nibble bytes loaded once (0-ULP)
    static_assert(N == 2 || N == 4, "a run within one 32-value sub-block");
    const uint32_t du = *(const uint32_t*) b;
    const uint32_t* qp = (const uint32_t*) (b + 4 + (k >> 2) * 16);
    const uint32_t qw[4] = {qp[0], qp[1], qp[2], qp[3]};
    if (__builtin_expect(!q4_128_fast_ok(du), 0)) {
      if constexpr (N == 4) {
        out[0] = q4_128_chunk_slow_raw(du, qw[0], qw[1], 0u);
        out[1] = q4_128_chunk_slow_raw(du, qw[2], qw[3], 0u);
        out[2] = q4_128_chunk_slow_raw(du, qw[0], qw[1], 4u);
        out[3] = q4_128_chunk_slow_raw(du, qw[2], qw[3], 4u);
      } else {
        const uint32_t sh = 4u * (uint32_t) ((k & 3) >> 1);
        out[0] = q4_128_chunk_slow_raw(du, qw[0], qw[1], sh);
        out[1] = q4_128_chunk_slow_raw(du, qw[2], qw[3], sh);
      }
    } else {
      const uint32_t d2 = gl_f16_splat(gl_bit_cast<uint16_t>((gl_f16) __uint_as_float(du + (8u << 23))));
      if constexpr (N == 4) {
        out[0] = q4_128_pair_d256_h(qw[0] & 0x0F0F0F0Fu, qw[1] & 0x0F0F0F0Fu, d2);
        out[1] = q4_128_pair_d256_h(qw[2] & 0x0F0F0F0Fu, qw[3] & 0x0F0F0F0Fu, d2);
        out[2] = q4_128_pair_d256_h((qw[0] >> 4) & 0x0F0F0F0Fu, (qw[1] >> 4) & 0x0F0F0F0Fu, d2);
        out[3] = q4_128_pair_d256_h((qw[2] >> 4) & 0x0F0F0F0Fu, (qw[3] >> 4) & 0x0F0F0F0Fu, d2);
      } else {
        const uint32_t sh = 4u * (uint32_t) ((k & 3) >> 1);
        out[0] = q4_128_pair_d256_h((qw[0] >> sh) & 0x0F0F0F0Fu, (qw[1] >> sh) & 0x0F0F0F0Fu, d2);
        out[1] = q4_128_pair_d256_h((qw[2] >> sh) & 0x0F0F0F0Fu, (qw[3] >> sh) & 0x0F0F0F0Fu, d2);
      }
    }
  } else if constexpr (T == kQ6_K && N > 1) {  // a group's d0, scales, ql and qh loaded once via wide memcpy (0-ULP)
    static_assert(N == 2 || N == 4, "a run within one group");
    const int g = k / 4, h = g / 4, r = g % 4, l0 = (k % 4) * kChunk;
    const float d0 = f16(ld16(b + 208));
    const int8_t* sc = (const int8_t*) (b + 192);
    const float d_lo = mul(d0, (float) sc[2 * g + (k % 4) / 2]);
    const float d_hi = N == 4 ? mul(d0, (float) sc[2 * g + 1]) : d_lo;
    const uint32_t sh_l = 4 * (r / 2), sh_h = 2 * r;
    uint32_t qlw[2 * N], qhw[2 * N];
    __builtin_memcpy(qlw, b + h * 64 + (r % 2) * 32 + l0, sizeof qlw);
    __builtin_memcpy(qhw, b + 128 + h * 32 + l0, sizeof qhw);
#pragma unroll
    for (int i = 0; i < N; i++) {
      const float d = i < 2 ? d_lo : d_hi;
      h8 hi;
#pragma unroll
      for (int w = 0; w < 2; w++) {
        const uint32_t q = ((qlw[2 * i + w] >> sh_l) & 0x0F0F0F0Fu) | (((qhw[2 * i + w] >> sh_h) & 0x03030303u) << 4);
#pragma unroll
        for (int j = 0; j < 4; j++) {
          float v = mul(d, (float) ((int) ((q >> (8 * j)) & 0xFFu) - 32));
          gl_keep(v);
          hi[4 * w + j] = (gl_f16) v;
        }
      }
      out[i] = hi;
    }
  } else if constexpr (T == kQ2_K && N > 1) {  // a 32-value span's d/dmin once + 4-entry f16 LUT permute (0-ULP)
    static_assert(N == 2 || N == 4, "a run within one 32-value span");
    const int g = k / 2, l0 = (k % 4) * kChunk, shift = 2 * ((k % 16) / 4);
#if defined(__CUDACC__)
    const uint32_t dd = __ldg((const uint32_t*) (b + 80));
    const float d = f16(dd & 0xFFFFu), dmin = f16(dd >> 16);
    const uint32_t sc0 = __ldg(b + g);
    uint32_t lo0, hi0, lo1, hi1;
    q2k_lut_h(mul(d, (float) (sc0 & 0x0Fu)), mul(dmin, (float) (sc0 >> 4)), lo0, hi0);
    if constexpr (N == 4) {
      const uint32_t sc1 = __ldg(b + g + 1);
      q2k_lut_h(mul(d, (float) (sc1 & 0x0Fu)), mul(dmin, (float) (sc1 >> 4)), lo1, hi1);
    } else {
      lo1 = lo0, hi1 = hi0;
    }
    const uint32_t* qp = (const uint32_t*) (b + 16 + 32 * (k / 16) + l0);
    uint32_t qw[2 * N];
#pragma unroll
    for (int i = 0; i < 2 * N; i++) qw[i] = __ldg(qp + i);
#else
    const float d = f16(ld16(b + 80)), dmin = f16(ld16(b + 82));
    uint32_t lo0, hi0, lo1, hi1;
    q2k_lut_h(mul(d, (float) (b[g] & 0x0F)), mul(dmin, (float) (b[g] >> 4)), lo0, hi0);
    if constexpr (N == 4)
      q2k_lut_h(mul(d, (float) (b[g + 1] & 0x0F)), mul(dmin, (float) (b[g + 1] >> 4)), lo1, hi1);
    else
      lo1 = lo0, hi1 = hi0;
    uint32_t qw[2 * N];
    __builtin_memcpy(qw, b + 16 + 32 * (k / 16) + l0, sizeof qw);
#endif
#pragma unroll
    for (int i = 0; i < N; i++)
      out[i] = q2k_chunk_h(qw[2 * i], qw[2 * i + 1], shift, i < 2 ? lo0 : lo1, i < 2 ? hi0 : hi1);
  } else if constexpr (T == kQ3_K && N > 1) {  // 16- or 32-value span: d once, 8-entry f16 LUT once per 16 values (0-ULP)
    static_assert(N == 2 || N == 4, "a run within one 32-value span");
    const int n = k >> 4, r = k & 15, j = r >> 2, sub0 = (r >> 1) & 1;
    const int bit = 4 * n + j;
#if defined(__CUDACC__)
    const float d0 = f16(__ldg((const uint16_t*) (b + 108)));
#else
    const float d0 = f16(ld16(b + 108));
#endif
    const uint8_t* sc = b + 96;
#pragma unroll
    for (int s2 = 0; s2 < N / 2; s2++) {
      const int sub = sub0 + s2;
      const int g = 8 * n + 2 * j + sub, grp = g >> 2, w = g & 3;
#if defined(__CUDACC__)
      const int low = (__ldg(sc + ((grp & 1) ? (4 + w) : w)) >> ((grp & 2) ? 4 : 0)) & 0x0F;
      const int sc6 = low | (((__ldg(sc + 8 + w) >> (2 * grp)) & 0x03) << 4);
#else
      const int low = (sc[(grp & 1) ? (4 + w) : w] >> ((grp & 2) ? 4 : 0)) & 0x0F;
      const int sc6 = low | (((sc[8 + w] >> (2 * grp)) & 0x03) << 4);
#endif
      uint32_t lo0, lo1, hi0, hi1;
      q3k_lut_h(mul(d0, (float) (sc6 - 32)), lo0, lo1, hi0, hi1);
#pragma unroll
      for (int c2 = 0; c2 < 2; c2++) {
#if defined(__CUDACC__)
        const uint64_t qs64 = ldg64_u(b + 32 + 32 * n + 16 * sub + 8 * c2);
        const uint64_t hm64 = ldg64_u(b + 16 * sub + 8 * c2);
#else
        const uint64_t qs64 = ld64_u(b + 32 + 32 * n + 16 * sub + 8 * c2);
        const uint64_t hm64 = ld64_u(b + 16 * sub + 8 * c2);
#endif
        const uint32_t q0 = (((uint32_t) qs64 >> (2 * j)) & 0x03030303u) | ((((uint32_t) hm64 >> bit) & 0x01010101u) << 2);
        const uint32_t q1 =
            (((uint32_t) (qs64 >> 32) >> (2 * j)) & 0x03030303u) | ((((uint32_t) (hm64 >> 32) >> bit) & 0x01010101u) << 2);
        u4 o;
#pragma unroll
        for (int ww = 0; ww < 2; ww++) {
          const uint32_t c = ww ? q1 : q0;
          const uint32_t lo = gl_perm(lo1, lo0, c);
          const uint32_t hi = gl_perm(hi1, hi0, c);
          o[2 * ww] = gl_perm(hi, lo, 0x05010400u);
          o[2 * ww + 1] = gl_perm(hi, lo, 0x07030602u);
        }
        out[2 * s2 + c2] = gl_bit_cast<h8>(o);
      }
    }
  } else if constexpr (T == kIQ1_M && N > 1) {  // a block's 8-byte scale word once + iq1_pick permute (0-ULP)
    static_assert(N == 2 || N == 4, "a run within one 32-value group");
#if defined(__CUDACC__)
    const uint64_t sc = __ldg((const uint64_t*) (b + 48));
    const uint32_t qs = N == 4 ? __ldg((const uint32_t*) (b + k)) : (uint32_t) __ldg((const uint16_t*) (b + k));
    const uint32_t qh = N == 4 ? (uint32_t) __ldg((const uint16_t*) (b + 32 + k / 2)) : (uint32_t) __ldg(b + 32 + k / 2);
#else
    const uint64_t sc = *(const uint64_t*) (b + 48);
    const uint32_t qs = N == 4 ? ld32(b + k) : ld16(b + k);
    const uint32_t qh = N == 4 ? ld16(b + 32 + k / 2) : b[32 + k / 2];
#endif
    const uint32_t s0 = (uint32_t) sc & 0xFFFF, s1 = (uint32_t) (sc >> 16) & 0xFFFF;
    const uint32_t s2 = (uint32_t) (sc >> 32) & 0xFFFF, s3 = (uint32_t) (sc >> 48);
    const float d = f16((s0 >> 12) | ((s1 >> 8) & 0x00F0) | ((s2 >> 4) & 0x0F00) | (s3 & 0xF000));
    const float dl0 = mul(d, (float) (2 * (int) ((sc >> (16 * (k / 8) + 3 * ((k / 2) % 4))) & 0x07) + 1));
    const float dl1 = N == 4 ? mul(d, (float) (2 * (int) ((sc >> (16 * (k / 8) + 3 * (((k + 2) / 2) % 4))) & 0x07) + 1)) : dl0;
#pragma unroll
    for (int i = 0; i < N; i++) {
      const uint32_t h = (qh >> (4 * i)) & 0x0Fu;
      const Iq1Halves v = iq1_halves(i < 2 ? dl0 : dl1, h & 0x08u ? -kIq1Delta : kIq1Delta);
#if defined(__CUDACC__)
      out[i] = iq1_pick(__ldg(&kIq1sGrid[((qs >> (8 * i)) & 0xFFu) | (h & 0x07u) << 8]), v);
#else
      out[i] = iq1_pick(kIq1sGrid[((qs >> (8 * i)) & 0xFFu) | (h & 0x07u) << 8], v);
#endif
    }
  } else if constexpr (T == kIQ1_S && N > 1) {  // a 32-value group's d, qh, and 3-entry f16 LUT once (0-ULP)
    static_assert(N == 2 || N == 4, "a run within one 32-value group");
    const uint32_t h = ld16(b + 34 + 2 * (k / 4));
    const float dl = mul(f16(ld16(b)), (float) (2 * ((h >> 12) & 0x07) + 1));
    const Iq1Halves v = iq1_halves(dl, h & 0x8000 ? -kIq1Delta : kIq1Delta);
    const uint32_t qs = N == 4 ? ld32(b + 2 + k) : ld16(b + 2 + k);
    const int c0 = k % 4;
#pragma unroll
    for (int i = 0; i < N; i++)
#if defined(__CUDACC__)
      out[i] = iq1_pick(__ldg(&kIq1sGrid[((qs >> (8 * i)) & 0xFFu) | ((h >> (3 * (c0 + i))) & 0x07u) << 8]), v);
#else
      out[i] = iq1_pick(kIq1sGrid[((qs >> (8 * i)) & 0xFFu) | ((h >> (3 * (c0 + i))) & 0x07u) << 8], v);
#endif
  } else {
    #pragma unroll
    for (int i = 0; i < N; i++) out[i] = decode_h<T>(b, k + i);
  }
}

// IQ1_S's 32-value group (4 chunks) from its fields - the block's d, the group's qh word h, its 4 qs bytes - each
// chunk decode_h's, the group's three f16s made once (mm.h's one-tile kernel, its fields read by wide loads)
__device__ inline void iq1s_group_h(uint32_t d, uint32_t h, uint32_t qs, h8* out) {
  const float dl = mul(f16(d & 0xFFFF), (float) (2 * ((h >> 12) & 0x07) + 1));
  const Iq1Halves v = iq1_halves(dl, h & 0x8000 ? -kIq1Delta : kIq1Delta);
#pragma unroll
  for (int j = 0; j < 4; j++) out[j] = iq1_pick(kIq1sGrid[((qs >> (8 * j)) & 0xFF) | ((h >> (3 * j)) & 0x07) << 8], v);
}

// IQ2_XXS's group g from its fields - the block's d, the group's 8 bytes (4 grid indices, then aux: 4 7-bit signs
// and the scale) - grid_h's each chunk: |db|'s products, the signs' masks and db's sign one xor
__device__ inline void iq2xxs_group_h(uint32_t d, uint32_t q, uint32_t aux, h8* out) {
  const float db = mul(mul(f16(d & 0xFFFF), 0.5f + (float) (aux >> 28)), 0.25f);
  const Iq1Halves v = iq2_mags(__builtin_fabsf(db));
  const uint32_t ds = __float_as_uint(db) >> 31 ? 0x80008000u : 0u;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const u4 m = *(const u4*) kSignMasks.m[(aux >> (7 * j)) & 0x7F] ^ u4{ds, ds, ds, ds};
    out[j] = gl_bit_cast<h8>(iq2_pick(kIq2xxsGrid[(q >> (8 * j)) & 0xFF], v) ^ m);
  }
}

// IQ2_S's group g from its fields - d, the group's 4 grid bytes, 4 sign bytes, its qh byte (2 high index bits a
// chunk) and scale byte (a nibble each 16 values) - grid_h's each chunk
__device__ inline void iq2s_group_h(uint32_t d, uint32_t qs, uint32_t signs, uint32_t qh, uint32_t sc, h8* out) {
  const float d0 = f16(d & 0xFFFF);
  const Iq1Halves v0 = iq2_mags(mul(mul(d0, 0.5f + (float) (sc & 0x0F)), 0.25f));
  const Iq1Halves v1 = iq2_mags(mul(mul(d0, 0.5f + (float) ((sc >> 4) & 0x0F)), 0.25f));
#pragma unroll
  for (int j = 0; j < 4; j++) {
    const uint64_t grid = kIq2sGrid[((qs >> (8 * j)) & 0xFF) | ((qh >> (2 * j)) & 0x03) << 8];
    out[j] = gl_bit_cast<h8>(iq2_pick(grid, j < 2 ? v0 : v1) ^ *(const u4*) kSignMasks8.m[(signs >> (8 * j)) & 0xFF]);
  }
}

template <> __device__ inline h8 decode_h<kIQ1_S>(const uint8_t* b, int k) {
  const uint32_t h = ld16(b + 34 + 2 * (k / 4));
  const float dl = mul(f16(ld16(b)), (float) (2 * ((h >> 12) & 0x07) + 1));
  const float delta = h & 0x8000 ? -kIq1Delta : kIq1Delta;
  return iq1_h(kIq1sGrid[b[2 + k] | ((h >> (3 * (k % 4))) & 0x07) << 8], dl, delta);
}

template <> __device__ inline h8 decode_h<kIQ2_XXS>(const uint8_t* b, int k) {
  const uint8_t* q = b + 2 + (k / 4) * 8;
  const uint32_t aux = ld32(q + 4);
  const float db = mul(mul(f16(ld16(b)), 0.5f + (float) (aux >> 28)), 0.25f);
  return grid_h(kIq2xxsGrid[q[k % 4]], db, kSignMasks.m[(aux >> (7 * (k % 4))) & 0x7F]);
}

template <> __device__ inline h8 decode_h<kIQ2_XS>(const uint8_t* b, int k) {
  const uint32_t q = ld16(b + 2 + 2 * k);
  const int s = (b[66 + k / 4] >> (4 * ((k / 2) % 2))) & 0x0F;
  const float db = mul(mul(f16(ld16(b)), 0.5f + (float) s), 0.25f);
  return grid_h(kIq2xsGrid[q & 511], db, kSignMasks.m[q >> 9]);
}

// Split raw-load / decode-to-f16 run helper for GEMM software pipelining on HIP:
// issues pure unbranched global loads BEFORE the current slab's WMMAs (holding 5-9 compact raw VGPRs instead of 16
// decoded f16 VGPRs, with zero vmcnt(0) stalls or scale/NaN branches blocking WMMA issue), then decodes to f16 after
// the WMMAs when the memory has already arrived (0-ULP identical to decode_hn<T, N>).
template <Type T, int N>
struct RawRun {
  static constexpr bool kSplit = false;
  static constexpr bool kSplitOneBuf = false;
  __device__ __forceinline__ void load(const uint8_t*, int) {}
  __device__ __forceinline__ void decode(h8*) const {}
};

template <>
struct RawRun<kMXFP4, 4> {
  static constexpr bool kSplit = !gl_cuda;
  static constexpr bool kSplitOneBuf = !gl_cuda;
  uint32_t e;
  uint64_t qw[2];
  __device__ __forceinline__ void load(const uint8_t* b, int) {
#if defined(__CUDACC__)
    ldg_mxfp4_block(b, e, qw[0], qw[1]);
#else
    e = b[0];
    __builtin_memcpy(qw, b + 1, sizeof qw);
#endif
  }
  __device__ __forceinline__ void decode(h8* out) const {
    if (__builtin_expect(e > 133u, 0)) {
#pragma unroll
      for (int i = 0; i < 4; i++) out[i] = mxfp4_decode_slow_raw(e, qw[0], qw[1], i);
      return;
    }
    using h2v = gl_h2;
    const gl_f16 d = mxfp4_scale_f16(e);
    const h2v dd = {d, d};
    const uint32_t w[4] = {(uint32_t) qw[0], (uint32_t) (qw[0] >> 32), (uint32_t) qw[1], (uint32_t) (qw[1] >> 32)};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const uint32_t sh = 4u * (uint32_t) (i >> 1);
      u4 o;
      for (int j = 0; j < 2; j++) {
        const uint32_t hb = mxfp4_high_bytes(w[2 * (i & 1) + j] >> sh);
        const uint32_t p01 = gl_perm(0, hb, 0x010C000Cu), p23 = gl_perm(0, hb, 0x030C020Cu);
        o[2 * j] = gl_bit_cast<uint32_t>(gl_bit_cast<h2v>(p01) * dd);
        o[2 * j + 1] = gl_bit_cast<uint32_t>(gl_bit_cast<h2v>(p23) * dd);
      }
      out[i] = gl_bit_cast<h8>(o);
    }
  }
};

template <>
struct RawRun<kFP8_128, 4> {
  static constexpr bool kSplit = gl_cuda;
  static constexpr bool kSplitOneBuf = !gl_cuda;
  uint32_t du;
  uint32_t q[8];
  __device__ __forceinline__ void load(const uint8_t* b, int k) {
#if defined(__CUDACC__)
    du = __ldg((const uint32_t*) b);
    const uint32_t* qp = (const uint32_t*) (b + 4 + k * kChunk);
#pragma unroll
    for (int i = 0; i < 8; i++) q[i] = __ldg(qp + i);
#else
    du = *(const uint32_t*) b;
    const uint32_t* qp = (const uint32_t*) (b + 4 + k * kChunk);
#pragma unroll
    for (int i = 0; i < 8; i++) q[i] = qp[i];
#endif
  }
  __device__ __forceinline__ void decode(h8* out) const {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    if (__builtin_expect(fp8_128_fast_ok(du), 1)) {
      const uint32_t d2 = gl_f16_splat(gl_bit_cast<uint16_t>((gl_f16) __uint_as_float(du)));
#pragma unroll
      for (int i = 0; i < 4; i++) out[i] = fp8_128_words_hw_h(q[2 * i], q[2 * i + 1], d2);
    } else {
#pragma unroll
      for (int i = 0; i < 4; i++) out[i] = fp8_128_words_f32_hw_h(du, q[2 * i], q[2 * i + 1]);
    }
#else
    uint32_t nan = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) nan |= ((q[i] & 0x7F7F7F7Fu) + 0x01010101u);
    const uint32_t exp_d = (du >> 23) & 0xFFu;
    const float d256 = __uint_as_float(du + (8u << 23));
#if !defined(__CUDACC__)
    if (__builtin_expect((nan & 0x80808080u) == 0u && fp8_128_pk_ok(du, exp_d), 1)) {
      const gl_f16 d256_h = (gl_f16) d256;
#pragma unroll
      for (int i = 0; i < 4; i++) out[i] = fp8_128_words_pk_h(q[2 * i], q[2 * i + 1], d256_h);
    } else
#endif
    if (__builtin_expect((nan & 0x80808080u) || exp_d < 16u || exp_d > 238u, 0)) {
#pragma unroll
      for (int i = 0; i < 4; i++) out[i] = fp8_128_chunk_slow_raw(du, q[2 * i], q[2 * i + 1]);
    } else {
#pragma unroll
      for (int i = 0; i < 4; i++) out[i] = fp8_128_words_h(q[2 * i], q[2 * i + 1], d256);
    }
#endif
  }
};

template <>
struct RawRun<kQ4_128, 4> {
  static constexpr bool kSplit = true;
  static constexpr bool kSplitOneBuf = !gl_cuda;
  uint32_t du;
  uint32_t qw[4];
  __device__ __forceinline__ void load(const uint8_t* b, int k) {
    du = *(const uint32_t*) b;
    const uint32_t* qp = (const uint32_t*) (b + 4 + (k >> 2) * 16);
#pragma unroll
    for (int i = 0; i < 4; i++) qw[i] = qp[i];
  }
  __device__ __forceinline__ void decode(h8* out) const {
    if (__builtin_expect(!q4_128_fast_ok(du), 0)) {
      out[0] = q4_128_chunk_slow_raw(du, qw[0], qw[1], 0u);
      out[1] = q4_128_chunk_slow_raw(du, qw[2], qw[3], 0u);
      out[2] = q4_128_chunk_slow_raw(du, qw[0], qw[1], 4u);
      out[3] = q4_128_chunk_slow_raw(du, qw[2], qw[3], 4u);
      return;
    }
    const uint32_t d2 = gl_f16_splat(gl_bit_cast<uint16_t>((gl_f16) __uint_as_float(du + (8u << 23))));
    out[0] = q4_128_pair_d256_h(qw[0] & 0x0F0F0F0Fu, qw[1] & 0x0F0F0F0Fu, d2);
    out[1] = q4_128_pair_d256_h(qw[2] & 0x0F0F0F0Fu, qw[3] & 0x0F0F0F0Fu, d2);
    out[2] = q4_128_pair_d256_h((qw[0] >> 4) & 0x0F0F0F0Fu, (qw[1] >> 4) & 0x0F0F0F0Fu, d2);
    out[3] = q4_128_pair_d256_h((qw[2] >> 4) & 0x0F0F0F0Fu, (qw[3] >> 4) & 0x0F0F0F0Fu, d2);
  }
};

template <>
struct RawRun<kQ4_0, 4> {
  static constexpr bool kSplit = gl_cuda;
  static constexpr bool kSplitOneBuf = false;
  uint16_t d_bits;
  uint32_t qw[4];
  __device__ __forceinline__ void load(const uint8_t* b, int) {
#if defined(__CUDACC__)
    ldg_q4_0_block(b, d_bits, qw);
#else
    d_bits = (uint16_t) ld16(b);
    __builtin_memcpy(qw, b + 2, sizeof qw);
#endif
  }
  __device__ __forceinline__ void decode(h8* out) const {
    const uint32_t d2 = gl_f16_splat(d_bits);
    out[0] = q4_0_pair_h(qw[0] & 0x0F0F0F0Fu, qw[1] & 0x0F0F0F0Fu, d2);
    out[1] = q4_0_pair_h(qw[2] & 0x0F0F0F0Fu, qw[3] & 0x0F0F0F0Fu, d2);
    out[2] = q4_0_pair_h((qw[0] >> 4) & 0x0F0F0F0Fu, (qw[1] >> 4) & 0x0F0F0F0Fu, d2);
    out[3] = q4_0_pair_h((qw[2] >> 4) & 0x0F0F0F0Fu, (qw[3] >> 4) & 0x0F0F0F0Fu, d2);
  }
};

template <>
struct RawRun<kQ8_0, 4> {
  static constexpr bool kSplit = true;
  static constexpr bool kSplitOneBuf = !gl_cuda;
  uint16_t d_bits;
  uint32_t qw[8];
  __device__ __forceinline__ void load(const uint8_t* b, int k) {
#if defined(__CUDACC__)
    (void) k;
    ldg_q8_block4(b, d_bits, qw);
#else
    d_bits = (uint16_t) ld16(b);
    __builtin_memcpy(qw, b + 2 + k * kChunk, sizeof qw);
#endif
  }
  __device__ __forceinline__ void decode(h8* out) const {
    const uint32_t d2 = gl_f16_splat(d_bits);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      u4 o;
      uint32_t lo0, hi0, lo1, hi1;
      gl_q8_dequant4_u32(qw[2 * i], d2, lo0, hi0);
      gl_q8_dequant4_u32(qw[2 * i + 1], d2, lo1, hi1);
      o[0] = lo0, o[1] = hi0, o[2] = lo1, o[3] = hi1;
      out[i] = gl_bit_cast<h8>(o);
    }
  }
};

template <>
struct RawRun<kQ4_K, 2> {
  static constexpr bool kSplit = true;
  static constexpr bool kSplitOneBuf = !gl_cuda;
  uint32_t dd, a0, a1, a2;
  uint4 w;
  int g;
  __device__ __forceinline__ void load(const uint8_t* b, int k) {
    g = k >> 2;
    const int l0 = (k & 3) * kChunk;
#if defined(__CUDACC__)
    dd = __ldg((const uint32_t*) b);
    a0 = __ldg((const uint32_t*) (b + 4));
    a1 = __ldg((const uint32_t*) (b + 8));
    a2 = __ldg((const uint32_t*) (b + 12));
    w = __ldg((const uint4*) (b + 16 + (g >> 1) * 32 + l0));
#else
    const uint4 hdr = *(const uint4*) b;
    dd = hdr.x, a0 = hdr.y, a1 = hdr.z, a2 = hdr.w;
    w = *(const uint4*) (b + 16 + (g >> 1) * 32 + l0);
#endif
  }
  __device__ __forceinline__ void decode(h8* out) const {
    const int h = 8 * (g & 3);
    const uint32_t b0 = a0 >> h, b1 = a1 >> h, b2 = a2 >> h;
    const uint32_t s = g < 4 ? b0 & 0x3Fu : (b2 & 0x0Fu) | ((b0 >> 2) & 0x30u);
    const uint32_t m = g < 4 ? b1 & 0x3Fu : ((b2 >> 4) & 0x0Fu) | ((b1 >> 2) & 0x30u);
    const float d = mul(f16(dd & 0xFFFFu), (float) s), ndm = -mul(f16(dd >> 16), (float) m);
    const uint32_t sh = 4u * (uint32_t) (g & 1);
    const uint32_t q[4] = {(w.x >> sh) & 0x0F0F0F0Fu, (w.y >> sh) & 0x0F0F0F0Fu,
                           (w.z >> sh) & 0x0F0F0F0Fu, (w.w >> sh) & 0x0F0F0F0Fu};
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
      for (int j = 0; j < kChunk; j++) {
        float v = __fmaf_rn(d, (float) ((q[2 * i + j / 4] >> (8 * (j % 4))) & 0xFFu), ndm);
        gl_keep(v);
        out[i][j] = (gl_f16) v;
      }
  }
};

template <>
struct RawRun<kQ3_K, 2> {
  static constexpr bool kSplit = true;
  static constexpr bool kSplitOneBuf = !gl_cuda;
  uint16_t d_u;
  uint8_t sc_lo, sc_hi, meta;
  uint64_t qs0, qs1, hm0, hm1;
  __device__ __forceinline__ void load(const uint8_t* b, int k) {
    const int n = k >> 4, r = k & 15, j = r >> 2, sub = (r >> 1) & 1;
    const int bit = 4 * n + j;
    const int g = 8 * n + 2 * j + sub, grp = g >> 2, w = g & 3;
    meta = (uint8_t) ((j & 3) | ((bit & 7) << 2) | ((grp & 7) << 5));
    const uint8_t* sc = b + 96;
#if defined(__CUDACC__)
    d_u = __ldg((const uint16_t*) (b + 108));
    sc_lo = __ldg(sc + ((grp & 1) ? (4 + w) : w));
    sc_hi = __ldg(sc + 8 + w);
    qs0 = ldg64_u(b + 32 + 32 * n + 16 * sub);
    qs1 = ldg64_u(b + 32 + 32 * n + 16 * sub + 8);
    hm0 = ldg64_u(b + 16 * sub);
    hm1 = ldg64_u(b + 16 * sub + 8);
#else
    d_u = (uint16_t) ld16(b + 108);
    sc_lo = sc[(grp & 1) ? (4 + w) : w];
    sc_hi = sc[8 + w];
    qs0 = ld64_u(b + 32 + 32 * n + 16 * sub);
    qs1 = ld64_u(b + 32 + 32 * n + 16 * sub + 8);
    hm0 = ld64_u(b + 16 * sub);
    hm1 = ld64_u(b + 16 * sub + 8);
#endif
  }
  __device__ __forceinline__ void decode(h8* out) const {
    const int j = meta & 3, bit = (meta >> 2) & 7, grp = (meta >> 5) & 7;
    const float d0 = f16(d_u);
    const int low = ((int) sc_lo >> ((grp & 2) ? 4 : 0)) & 0x0F;
    const int sc6 = low | ((((int) sc_hi >> (2 * grp)) & 0x03) << 4);
    uint32_t lo0, lo1, hi0, hi1;
    q3k_lut_h(mul(d0, (float) (sc6 - 32)), lo0, lo1, hi0, hi1);
#pragma unroll
    for (int c2 = 0; c2 < 2; c2++) {
      const uint64_t qs64 = c2 ? qs1 : qs0;
      const uint64_t hm64 = c2 ? hm1 : hm0;
      const uint32_t q0 =
          (((uint32_t) qs64 >> (2 * j)) & 0x03030303u) | ((((uint32_t) hm64 >> bit) & 0x01010101u) << 2);
      const uint32_t q1 =
          (((uint32_t) (qs64 >> 32) >> (2 * j)) & 0x03030303u) | ((((uint32_t) (hm64 >> 32) >> bit) & 0x01010101u) << 2);
      u4 o;
#pragma unroll
      for (int ww = 0; ww < 2; ww++) {
        const uint32_t c = ww ? q1 : q0;
        const uint32_t lo = gl_perm(lo1, lo0, c);
        const uint32_t hi = gl_perm(hi1, hi0, c);
        o[2 * ww] = gl_perm(hi, lo, 0x05010400u);
        o[2 * ww + 1] = gl_perm(hi, lo, 0x07030602u);
      }
      out[c2] = gl_bit_cast<h8>(o);
    }
  }
};

}  // namespace quant
