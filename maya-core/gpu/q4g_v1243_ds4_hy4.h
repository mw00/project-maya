// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4g_v1243_ds4_hy4.h - Public host launchers for v1.2.43 Hy4.1-Flash & DeepSeek-V4.1-Flash
// standalone GPU kernels (CUDA, HIP, and Q4_GPU_EMU). Header stays free of vendor types.
#pragma once

#include <cstddef>
#include <cstdint>

namespace maya::v1243 {

// Verify launch attributes (rule R4) for all Track 3A kernels on the current device.
void q4g_track3a_check();

// Pre-allocate graph-safe per-device 2-stage row_top scratch buffer on `device_id`.
void hy4_row_top_reserve(int device_id);

// Launch graph-safe 2-stage parallel argmax row_top on `device_id` (`stream` = opaque cudaStream_t/hipStream_t or nullptr).
//   x     : [rows, ld] FP32 logits on device
//   out_i : [rows] int32 argmax indices (i0 + idx, or -1 if NaN or empty)
//   out_v : optional [rows] FP32 max values (nullptr allowed)
void hy4_row_top_2stage(int device_id, void *stream,
                        const float *x, int32_t rows, int32_t n, uint32_t ld, int32_t i0,
                        int32_t *out_i, float *out_v = nullptr);

// Launch compact active-expert light_lpr16 Q8_0 bucketed GEMV (16 lanes/row, canonical q4_sum16).
void hy4_light_lpr16_q8(int device_id, void *stream,
                        const uint8_t *const *d_expert_w,
                        const float *d_x_bucket,
                        float *d_y_bucket,
                        const float *d_scales,
                        int32_t n_active, int32_t n_out, int32_t n_in);

// Launch DS4 grouped MXFP4 down-projection rows2 kernel (#2233, supports NE = 1, 2, 4, 8).
void ds4_mx_down_rows2(int device_id, void *stream,
                       const uint8_t *const *d_expert_w,
                       const float *d_x,
                       const float *d_wts,
                       float *d_y,
                       int32_t n_groups, int32_t ne, int32_t n_embd, int32_t n_ff);

// Launch DS4 int8 sdot4 / dp4a DSA indexer scorer (#2237).
void ds4_index_sdot4(int device_id, void *stream,
                     const int8_t *d_q_i8, const float *d_q_scale, const float *d_h_weight,
                     const int8_t *d_k_i8, const float *d_k_scale, float *d_scores,
                     int32_t n_heads, int32_t head_dim, int32_t n_keys);

// Standalone device helpers for plain-C++ GPU tests.
void *v1243_dev_alloc(int device_id, size_t bytes);
void  v1243_dev_free(int device_id, void *ptr);
void  v1243_h2d(int device_id, void *dst, const void *src, size_t bytes);
void  v1243_d2h(int device_id, void *dst, const void *src, size_t bytes);
void  v1243_dev_sync(int device_id);
void *v1243_stream_create(int device_id);
void  v1243_stream_destroy(int device_id, void *stream);
void  v1243_stream_sync(int device_id, void *stream);
void  v1243_graph_begin(int device_id, void *stream);
void *v1243_graph_end(int device_id, void *stream);
void  v1243_graph_launch(int device_id, void *graph_exec, void *stream);
void  v1243_graph_destroy(int device_id, void *graph_exec);

}  // namespace maya::v1243
