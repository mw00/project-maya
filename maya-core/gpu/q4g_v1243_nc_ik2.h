// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4g_v1243_nc_ik2.h - Public host launchers for Track 3B (v1.2.43 NemoChonk & ik2
// standalone GPU kernels). Free of vendor types so plain C++ callers/tests can include it.
#pragma once

#include <cstddef>
#include <cstdint>

namespace maya::v1243 {

void q4g_track3b_check();

// NemoChonk seal4 4-bit streaming KV pack, unpack, and streaming Q.K dot-product.
void nc_seal4_pack(int device_id, void *stream, const float *d_src_f32, uint8_t *d_dst_q4,
                   int32_t n_rows, int32_t dim);
void nc_seal4_unpack(int device_id, void *stream, const uint8_t *d_src_q4, float *d_dst_f32,
                     int32_t n_rows, int32_t dim);
void nc_seal4_dot(int device_id, void *stream, const float *d_q, const uint8_t *d_k_q4,
                  float *d_scores, float scale, int32_t n_keys, int32_t dim);

// NemoChonk Q8_0 float-activation multi-row GEMV (MAYA_NC_Q8_FLOAT=1, 1..8 rows).
void nc_q8_float_gemv(int device_id, void *stream, const uint8_t *d_w, const float *d_x,
                      float *d_y, int32_t n_rows, int32_t n_out, int32_t n_in);

// NemoChonk Q8_0 -> BF16 short MTP draft vocab head builder (MAYA_NC_MTP_DRAFT_VOCAB).
void nc_dhead_put_q8(int device_id, void *stream, const uint8_t *d_src_q8, const int32_t *d_pick_ids,
                     uint16_t *d_dst_bf16, int32_t k_vocab, int32_t dim);

// ik2 IK2_CAPE_POOL prefill expert pooling (computes pool bitmask then routes T tokens within pool).
void ik2_cape_pool_route(int device_id, void *stream,
                         const float *d_logits, const float *d_bias,
                         uint32_t *d_pool_mask, int32_t *d_top_ids, float *d_top_wts,
                         float scale, int32_t T, int32_t E, int32_t K, int32_t pool_size);

// ik2 IK2_CASE_SKIP contribution-aware decode expert skipping.
void ik2_case_skip_route(int device_id, void *stream,
                         const float *d_logits, const float *d_bias, const float *d_sd_t,
                         int32_t *d_top_ids, float *d_top_wts, uint32_t *d_skipped_mask,
                         float scale, int32_t E, int32_t K, int32_t case_skip);

// ik2 MAYA_IK2_PROFIMOE decode expert pruning with PAA and first-order OMR (arXiv:2612.38535).
void ik2_profimoe_route(int device_id, void *stream,
                        const float *d_logits, const float *d_bias, const float *d_sd_t,
                        int32_t *d_top_ids, float *d_top_wts, uint32_t *d_skipped_mask,
                        float scale, int32_t E, int32_t K, int32_t profimoe_drop);

// Standalone device helpers for Track 3B plain-C++ GPU tests.
void *v1243b_dev_alloc(int device_id, size_t bytes);
void  v1243b_dev_free(int device_id, void *ptr);
void  v1243b_h2d(int device_id, void *dst, const void *src, size_t bytes);
void  v1243b_d2h(int device_id, void *dst, const void *src, size_t bytes);
void  v1243b_dev_sync(int device_id);

}  // namespace maya::v1243
