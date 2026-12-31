// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4g_prefill_h7.h - Host launchers & helpers for H7 (Shared TC/FP16/FP8/MXFP4 prefill pipeline).
// Header stays free of vendor runtime types.
#pragma once

#include <cstddef>
#include <cstdint>

namespace maya::h7 {

void q4g_h7_check();

// RDNA3/4 +64-half stride padding for power-of-2 strides >= 256.
uint32_t rdna_pad_stride_f16(uint32_t stride_halves);

// Volta sm_70 FP16 MLA prompt flash_on alignment predicate.
bool volta_flash_aligned(uint32_t T, uint32_t q_dim, uint32_t v_dim);

// Request opt-in dynamic SMEM carveout up to `requested_bytes` (e.g., 96 KiB = 98304 B) on `device_id`
// and execute a verification probe kernel proving the dynamic SMEM size works end-to-end.
// Writes the actual granted SMEM bytes into `out_granted_bytes` and returns true if probe succeeded.
bool verify_smem_carveout(int device_id, size_t requested_bytes, size_t &out_granted_bytes);

// Launch causal FP16 MLA prompt attention kernel.
void mla_prompt_f16(int device_id, void *stream,
                    const uint16_t *d_q_f16, const uint16_t *d_k_f16, const uint16_t *d_v_f16,
                    float *d_out_f32, float scale,
                    uint32_t T, uint32_t n_heads, uint32_t q_dim, uint32_t v_dim,
                    uint32_t k_stride, uint32_t v_stride);

// Launch odd-tile safe MXFP4 prefill GEMM (automatically routes to native Blackwell sm_120a W4A8
// when available and requested, or portable MXFP4 kernel on Ampere/HIP/SYCL/EMU).
void mxfp4_prefill_gemm(int device_id, void *stream,
                        const uint8_t *d_w, const float *d_x, float *d_y,
                        uint32_t T, uint32_t n_out, uint32_t n_in,
                        bool try_sm120a = false);

// Exercises sm_120a GROUPED MXFP4 launch with a.cols == nullptr (verifies H7 null-guard safety).
bool verify_sm120a_grouped_null_cols_guard(int device_id, const uint8_t *d_w, const float *d_x, float *d_y,
                                           uint32_t T, uint32_t n_out, uint32_t n_in);

void *h7_dev_alloc(int device_id, size_t bytes);
void  h7_dev_free(int device_id, void *ptr);
void  h7_h2d(int device_id, void *dst, const void *src, size_t bytes);
void  h7_d2h(int device_id, void *dst, const void *src, size_t bytes);
void  h7_dev_sync(int device_id);

}  // namespace maya::h7
