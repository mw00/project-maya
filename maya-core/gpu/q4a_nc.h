// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4a_nc.h - plain POD descriptor for NemoChonk (Mistral 5 Nano) production GPU ops:
//   - 3-stream wide residual init / read / discounted write
//   - Squared ReLU with optional soft tanh clamp
//   - GDP causal depthwise conv1d + SiLU + per-head L2 norm
//   - GDP multi-Householder Gated Delta Product recurrence step
//   - Fused RMSNorm * SiLU output gate (Mamba2 output gate)
//   - NoPE MQA + 4-head DSA sparse indexer attention
//   - NORMALIZED_SIGMOID top-K MoE router + weighted accumulation
// No device code and no vendor headers.
#pragma once

#include "q4a_mm.h"

#include <cstdint>

enum q4_nc_op : int32_t {
    q4_nc_wide_init         = 1,
    q4_nc_wide_read         = 2,
    q4_nc_wide_write        = 3,
    q4_nc_sq_relu_clamp     = 4,
    q4_nc_gdp_conv_silu_l2  = 5,
    q4_nc_gdp_step          = 6,
    q4_nc_rms_mul_silu      = 7,
    q4_nc_dsa_kv_append     = 8,
    q4_nc_dsa_score         = 9,
    q4_nc_dsa_topk          = 10,
    q4_nc_dsa_attn          = 11,
    q4_nc_moe_route         = 12,
    q4_nc_moe_accum_add     = 13,
    q4_nc_moe_w1_sqrelu     = 14,
    q4_nc_moe_w2_accum      = 15,
    q4_nc_seal4_pack        = 16,
    q4_nc_seal4_unpack      = 17,
    q4_nc_seal4_dot         = 18,
    q4_nc_q8_float_gemv     = 19,
    q4_nc_dhead_put_q8      = 20,
    q4_nc_q8_p4_gemm        = 21   // CUDA sm_61..69 only: w_d (Q8_0), x [T][n_in], out [T][n_out]
};

struct q4a_nc {
    int32_t op = 0;

    // Common dimensions.
    int32_t T         = 0;  // tokens in step
    int32_t E         = 0;  // embedding or vector width
    int32_t WR        = 0;  // wide residual stream count (e.g. 3)
    int32_t H         = 0;  // attention Q heads or GDP V heads
    int32_t KVH       = 0;  // attention KV heads or GDP QK heads
    int32_t D         = 0;  // head_dim or QK head_dim
    int32_t VD        = 0;  // GDP V head_dim
    int32_t HH        = 0;  // GDP Householder steps (e.g. 3)
    int32_t CK        = 0;  // conv1d kernel size (e.g. 4)
    int32_t IH        = 0;  // DSA indexer heads (e.g. 4)
    int32_t ID        = 0;  // DSA indexer head_dim (e.g. 128)
    int32_t top_k     = 0;  // DSA top-K or MoE top-K
    int32_t pos0      = 0;  // starting sequence position
    int32_t kv_cap    = 0;  // KV cache row capacity
    int32_t n_expert  = 0;  // total routed experts
    int32_t mode      = 0;  // aux mode (accum_add: 0=dst+=scale*src, 1=dst+=wt[k]*src; moe_route: 0=score, 1=logit)
    int32_t   slot       = 0;  // MoE slot index for accum_add
    int32_t   kv_fmt     = 0;  // KV cache element format: 0 = F32, 1 = F16

    float eps          = 1e-5f;
    float clamp_scale  = 16.0f;
    float max_forget   = 0.1f;
    float routed_scale = 3.16f;
    float attn_scale   = 0.0f;  // dsa_attn: <=0 -> 1/sqrt(D); dsa_score: <=0 -> 1/(sqrt(ID)*sqrt(IH)); l2_norm: >0 -> extra scale

    // Device buffers (all device-resident, caller-owned).
    const float * x      = nullptr;  // primary input
    const float * x2     = nullptr;  // secondary input (gate / k / delta / biases)
    const float * x3     = nullptr;  // tertiary input (v / write_logit / dt_bias)
    const float * x4     = nullptr;  // decay_raw / idx_w
    const float * x5     = nullptr;  // beta_raw / q_idx
    const float * x6     = nullptr;  // a_log / k_idx_cache
    const float * x7     = nullptr;  // dt_bias
    const float * w      = nullptr;  // weight (norm / conv / read_logit / retain_logit)
    const float * w2     = nullptr;  // write_logit / v_cache

    float *   out        = nullptr;  // primary output
    float *   state      = nullptr;  // persistent state (streams / conv ring / GDP S / K cache)
    float *   state2     = nullptr;  // secondary persistent state (V cache)
    float *   state3     = nullptr;  // tertiary persistent state (k_idx cache)
    float *   scores     = nullptr;  // [T, kv_cap] DSA scores or MoE sel_wt [T, top_k]
    int32_t * sel_idx    = nullptr;  // [T, top_k] selected keys or experts
    const int32_t * d_pos = nullptr; // optional device position pointer [1] for graph-captured T=1 decode
    q4_wdesc  w_d{};                 // 3-D expert weight descriptor (for batched MoE w1 / w2)
};
