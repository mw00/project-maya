// Spec: docs/maya-core/spec/gguf-quant-blocks.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4_cpu_exl3.h - Clean-room EXL3 arbitrary-bpw (1.5 .. 8.0 bpw) tile format,
// scalar reference, and runtime-dispatched AVX2 / AVX-512 CPU SIMD dequant,
// GEMV, and GEMM kernels for ds4 & glm53 (H6).
//
// Tile layout (256 weights = 16x16 tile):
//   - Supported `bits_x2` values: 3 (1.5 bpw), 4 (2.0), 5 (2.5), 6 (3.0),
//     7 (3.5), 8 (4.0), 10 (5.0), 12 (6.0), 16 (8.0).
//   - Byte layout per 256-weight tile (4-byte aligned for coalesced GPU u32 loads):
//       [0..1]   uint16_t scale_f16 (IEEE FP16 tile scale)
//       [2..3]   uint16_t flags     (bit 0: 16x16 2D Hadamard transform active; bits 1..15: salt)
//       [4..]    packed bitstream:
//                  For integer bpw (b = bits_x2 / 2): 256 * b bits = 32 * b bytes.
//                  For half-integer bpw (b_lo = bits_x2 / 2, b_hi = b_lo + 1):
//                    first 128 weights at b_lo bits (16 * b_lo bytes),
//                    next  128 weights at b_hi bits (16 * b_hi bytes).
//                    Total payload = 16 * (b_lo + b_hi) = 16 * bits_x2 bytes (always multiple of 16B!).
#pragma once

#include <cstddef>
#include <cstdint>

namespace maya::exl3 {

constexpr uint32_t kTileElems = 256u;

// Returns true iff bits_x2 is a supported EXL3 rate in [1.5 .. 8.0] bpw.
constexpr bool valid_bits_x2(uint32_t bits_x2) {
    return bits_x2 == 3u || bits_x2 == 4u || bits_x2 == 5u || bits_x2 == 6u ||
           bits_x2 == 7u || bits_x2 == 8u || bits_x2 == 10u || bits_x2 == 12u || bits_x2 == 16u;
}

// Byte size of one 256-element tile (always a multiple of 4 bytes: 4 + 16 * bits_x2).
constexpr size_t tile_bytes(uint32_t bits_x2) {
    return 4u + (size_t) bits_x2 * 16u;
}

// Pack 256 FP32 weights into one clean-room EXL3 tile at `bits_x2` (with optional 16x16 Hadamard).
void pack_tile(const float *src_256, uint8_t *dst_tile, uint32_t bits_x2, bool use_hadamard, uint16_t salt = 0u);

// Exact scalar reference dequantization of one 256-element tile.
void dequant_tile_scalar(const uint8_t *tile, uint32_t bits_x2, float *out_256);

// SIMD-accelerated (AVX-512 / AVX2 / scalar fallback) tile dequantization.
void dequant_tile_simd(const uint8_t *tile, uint32_t bits_x2, float *out_256);

// Exact scalar reference GEMV/GEMM: Y[T, n_out] = X[T, n_in] * W[n_out, n_in]^T.
void gemm_scalar(const uint8_t *w, const float *x, float *y,
                 uint32_t T, uint32_t n_out, uint32_t n_in, uint32_t bits_x2);

// Runtime-dispatched AVX-512 / AVX2 / scalar GEMV/GEMM (pre-rotates X tiles if Hadamard-encoded!).
void gemm_simd(const uint8_t *w, const float *x, float *y,
               uint32_t T, uint32_t n_out, uint32_t n_in, uint32_t bits_x2);

// Returns the active CPU SIMD tier name ("avx512", "avx2", or "scalar").
const char *active_cpu_tier();

// Public EXL3 trellis codebook reference helpers (cb: 0=3inst, 1=mcg, 2=mul1;
// trellis layout: [K/16, N/16, 4*k2] little-endian uint32 words; suh: FP16[K], svh: FP16[N]).
float trellis_decode_state(uint32_t state16, uint8_t codebook);
void  trellis_had128(float *v, size_t n);
void  trellis_pre_had128(const float *x, uint32_t ldx, const uint16_t *suh,
                         float *x_rot, uint32_t K, uint32_t T);
// Prepare one 128-element input block: x_rot_128 = f16_round(Had128(x_128 * suh_128)),
// returning exact sum(x_rot_128) for mul1 affine bias accumulation.
float trellis_pre_had128_block(const float *x_128, const uint16_t *suh_128, float *x_rot_128);
// Reduce `count` strided 128-float partial accumulators into `out_128`.
void  trellis_reduce_sum128(const float *base, size_t stride, uint32_t count, float *out_128);
// Post-process one 128-element band of raw mul1 byte-sum accumulator:
// y_128 = Had128(acc_128 * k_inv + k_zero * x_sum) * svh_128.
void  trellis_post_had128_band_mul1(const float *acc_128, float x_sum,
                                    const uint16_t *svh_128, float *y_128);
// Post-process one 128-element band of already-scaled y_rot accumulator:
// y_128 = Had128(acc_128) * svh_128.
void  trellis_post_had128_band(const float *acc_128, const uint16_t *svh_128, float *y_128);
void  trellis_post_had128(float *y_rot, const uint16_t *svh,
                          float *y, uint32_t ldy, uint32_t N, uint32_t T,
                          bool accumulate = false, const float *row_weights = nullptr);
// Accumulates Y_rot[T, N] += X_rot[T, ks0*16 .. ks1*16) * W_trellis[ks0..ks1, :, :] using
// LUT + AVX-512 / AVX2 SIMD (100% bit-exact codebook decode). `y_rot` must be zero-initialized.
void  trellis_mm_kslice_accum(const uint8_t *trellis, uint32_t K, uint32_t N,
                              uint32_t k2, uint8_t codebook,
                              const float *x_rot, float *y_rot, uint32_t T,
                              uint32_t ks_begin, uint32_t ks_end);
// Split-K sequential row-major streaming EXL3 trellis matmul over K-tiles [ks_begin, ks_end)
// and N-tiles [tc_begin, tc_end). Uses specialized zero-LUT AVX-512 unpackers for k2=6/8
// (and k2=5/7) with exact r=0..15 FMA order and sequential DRAM row streaming (ks outer, tc inner).
// Writes columns [tc_begin*16 .. tc_end*16) starting at y_acc[t * y_ld + 0 .. (tc_end-tc_begin)*16).
// When raw_mul1_accum == true (codebook == 2), writes unscaled mul1 byte-sum accumulators.
void  trellis_mm_rows_kslice(const uint8_t *trellis, uint32_t K, uint32_t N,
                             uint32_t k2, uint8_t codebook,
                             const float *x_rot, uint32_t x_ld,
                             float *y_acc, uint32_t y_ld, uint32_t T,
                             uint32_t ks_begin, uint32_t ks_end,
                             uint32_t tc_begin, uint32_t tc_end,
                             bool raw_mul1_accum = false,
                             bool x_kslice_local = false);
// Computes output-stationary N-tile slice Y_rot[T, tc_begin*16 .. tc_end*16) directly
// using in-register AVX-512/AVX2 trellis decode (zero LUT, zero reduction scratch).
// Optional `y_ld` overrides output row stride in floats (0 => N); enables direct writes
// into column-sharded NUMA output slices without intermediate copies.
void  trellis_mm_nslice(const uint8_t *trellis, uint32_t K, uint32_t N,
                        uint32_t k2, uint8_t codebook,
                        const float *x_rot, float *y_rot, uint32_t T,
                        uint32_t tc_begin, uint32_t tc_end,
                        uint32_t y_ld = 0u);
void  trellis_gemm_f32(const uint8_t *trellis, const uint16_t *suh, const uint16_t *svh,
                       uint32_t K, uint32_t N, uint32_t k2, uint8_t codebook,
                       const float *x, uint32_t ldx, float *y, uint32_t ldy, uint32_t T);

}  // namespace maya::exl3
