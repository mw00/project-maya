// Spec: docs/maya-core/spec/gguf-quant-blocks.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4g_ik2_exl3.h - Host API for clean-room Inkling 2 Mini EXL3 trellis + Hadamard
// GPU kernels (H41m1). Free of vendor runtime types so plain C++ files can include it.
#pragma once

#include <cstddef>
#include <cstdint>

namespace maya::exl3_ik2 {

void q4g_ik2_exl3_check();

// Bitpacked 16x16 trellis GEMV/GEMM (mcg = 0, mul1 = 1; bits_x2 in {3,4,5,6,7,8,10,12,16}).
void gpu_trellis_gemm(int device_id, void *stream,
                      const uint8_t *d_trellis, const float *d_x, float *d_y,
                      uint32_t T, uint32_t n_out, uint32_t n_in,
                      uint32_t bits_x2, uint32_t codebook, float outer_scale);

// Bitpacked 16x16 trellis dequantization into FP32 [n_out, n_in].
void gpu_trellis_dequant(int device_id, void *stream,
                         const uint8_t *d_trellis, float *d_out,
                         uint32_t n_out, uint32_t n_in,
                         uint32_t bits_x2, uint32_t codebook, float outer_scale);

// Hadamard rotation + suh/svh sign scaling (had_dim = 16 or 128).
// pre_sign == true: y = scale * H(sign * x);  pre_sign == false: y = scale * sign * H(x).
void gpu_had_rot(int device_id, void *stream,
                 const float *d_x, const float *d_sign, float *d_y,
                 uint32_t T, uint32_t dim, uint32_t had_dim, bool pre_sign, float scale);

// Inkling-2 SiTU activation on [T, n_ff].
void gpu_situ_act(int device_id, void *stream,
                  const float *d_gate, const float *d_up, float *d_out,
                  uint32_t T, uint32_t n_ff, float gate_cap, float up_cap);

// Weighted expert accumulate: y[0..T*dim) += weight * x[0..T*dim).
void gpu_weighted_add(int device_id, void *stream,
                      const float *d_x, float *d_y,
                      uint32_t T, uint32_t dim, float weight);

}  // namespace maya::exl3_ik2
