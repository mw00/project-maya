// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - nemochonk
//
// Native Blackwell (sm_120a / sm_121a) block-scaled MXFP4 x MXFP8 (W4A8) MoE prefill kernels.
// Compiled in an isolated 120a-real static library (nc_gpu_sm120a) so heterogeneous rigs
// (e.g. RTX 3090 + RTX 5060 Ti) run native block-scaled Tensor Cores on Blackwell GPUs
// while older architectures run their existing CUDA kernels untouched.
#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace nc {
namespace sm120a {

bool binary_ready(int major, int minor);

void launch_quant_f32_to_mxfp8(const float * x, int x_stride, int n_rows, int n_in,
                               uint8_t * out_fp8, uint8_t * out_sf, cudaStream_t st);

void launch_moe_up_mxfp4_w4a8(const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                              int n_in, int n_out, int k,
                              const int32_t * uniq_eids, const int32_t * exp_off,
                              const int32_t * sorted_pairs, const int32_t * tile_u,
                              const int32_t * tile_c0, const int32_t * d_n_tiles, int max_tiles,
                              const uint8_t * x_fp8, const uint8_t * x_sf,
                              uint8_t * y_fp8, uint8_t * y_sf, cudaStream_t st);

void launch_moe_down_slot_mxfp4_w4a8(const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                     int n_in, int n_out,
                                     const int32_t * uniq_eids, const int32_t * exp_off,
                                     const int32_t * sorted_pairs, const int32_t * tile_u,
                                     const int32_t * tile_c0, const int32_t * d_n_tiles, int max_tiles,
                                     const float * wts, const uint8_t * x_fp8, const uint8_t * x_sf,
                                     float * slot_out, cudaStream_t st);

}  // namespace sm120a
}  // namespace nc
