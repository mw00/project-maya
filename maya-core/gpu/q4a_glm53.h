// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4a_glm53.h - plain POD descriptor for GLM-5.3-Flash (glm5-next) production GPU ops:
//   - 4-stream manifold hyper-connections (joint RMSNorm, Sinkhorn-Knopp pre/post/comb, mean)
//   - RMSNorm & LayerNorm (for pre-attn/ffn/q_a/kv_a/output and indexer k_norm)
//   - KDA causal depthwise conv1d + SiLU, per-head L2 norm, lower-bound decay gate,
//     key-axis delta recurrence, and per-head RMSNorm * sigmoid output gate
//   - DSA kpool per-key-dim softmax pooling, ReLU indexer scoring, top-K pool selection + tail,
//     and NoPE absorbed-MLA latent context attention
//   - Asymmetric SwiGLU-clamp (one-sided upper gate clamp, two-sided up clamp)
//   - Sigmoid MoE router (unbiased weights, biased top-K, 2^-14 renorm + scale) & accum_add
// No device code and no vendor headers.
#pragma once

#include "q4a_mm.h"

#include <cstdint>

enum q4_glm53_op : int32_t {
    q4_glm53_hc_init          = 1,
    q4_glm53_hc_joint_rms     = 2,
    q4_glm53_hc_pre_mix       = 3,
    q4_glm53_hc_post          = 4,
    q4_glm53_hc_mean          = 5,
    q4_glm53_rms_norm         = 6,
    q4_glm53_layer_norm       = 7,
    q4_glm53_kda_conv_silu    = 8,
    q4_glm53_kda_l2_heads     = 9,
    q4_glm53_kda_gate         = 10,
    q4_glm53_kda_recurrence   = 11,
    q4_glm53_kda_out_gate     = 12,
    q4_glm53_dsa_cache_append = 13,
    q4_glm53_dsa_pool         = 14,
    q4_glm53_dsa_score        = 15,
    q4_glm53_dsa_select       = 16,
    q4_glm53_mla_attn         = 17,
    q4_glm53_swiglu_clamp     = 18,
    q4_glm53_moe_route        = 19,
    q4_glm53_moe_accum_add    = 20,
    q4_glm53_moe_gu_clamp     = 21,
    q4_glm53_moe_proj         = 22,
    q4_glm53_head_mm          = 23,
    q4_glm53_idx_dequant      = 24,
    q4_glm53_kda_conv3_l2     = 25
};

struct q4a_glm53 {
    int32_t op = 0;

    // Common dimensions.
    int32_t T              = 0;  // tokens in step
    int32_t E              = 0;  // embedding width or vector width
    int32_t HC             = 0;  // mHC stream count (4 on Flash)
    int32_t sinkhorn_iters = 20; // Sinkhorn-Knopp iterations
    int32_t H              = 0;  // attention / KDA heads
    int32_t DK             = 0;  // KDA head_dim (128) or MLA qk_nope dim (256)
    int32_t KVR            = 0;  // MLA kv_lora_rank (512)
    int32_t CK             = 0;  // KDA conv1d kernel size (4)
    int32_t IH             = 0;  // DSA indexer head count (32)
    int32_t ID             = 0;  // DSA indexer key dim (128)
    int32_t KPOOL          = 0;  // DSA pool stride (4)
    int32_t n_pools        = 0;  // number of completed DSA pools
    int32_t top_pools      = 0;  // max selected DSA pools (TOPK / KPOOL)
    int32_t n_sel          = 0;  // selected cell slots per query
    int32_t select_tail    = 1;  // append incomplete tail cells
    int32_t pos0           = 0;  // starting sequence position
    int32_t kv_cap         = 0;  // KV / indexer cache capacity
    int32_t n_expert       = 0;  // total routed experts (288)
    int32_t top_k          = 0;  // active routed experts (8)
    int32_t norm_w         = 1;  // MoE router renorm flag
    int32_t mode           = 0;  // aux mode (accum_add: 0=dst+=scale*src, 1=dst+=wt[slot]*src; fast Q8P2=1)
    int32_t slot           = 0;  // MoE slot index for accum_add
    int32_t kv_fmt         = 0;  // KV cache element format: 0 = F32, 1 = F16
    int32_t idx_fmt        = 0;  // Indexer key cache format: 0 = F32, 1 = symmetric int8 + FP16 scale
    int32_t g0             = 0;  // starting pool index for incremental dsa_pool
    int32_t ldx_h          = 0;  // per-head input stride for q4_glm53_head_mm
    int32_t ldy_h          = 0;  // per-head output stride for q4_glm53_head_mm

    float eps          = 1e-5f;  // RMSNorm / LayerNorm / L2 eps
    float hc_eps       = 1e-6f;  // mHC pre floor & Sinkhorn eps
    float kda_lb       = -5.0f;  // KDA gate lower bound
    float clamp_limit  = 10.0f;  // SwiGLU clamp limit
    float routed_scale = 2.5f;   // MoE routed weights scale
    float attn_scale   = 0.0f;   // MLA scale (<=0 -> 1/sqrt(DK)) or DSA weight scale

    // Device buffers (all device-resident, caller-owned).
    const float *   x       = nullptr;
    const float *   x2      = nullptr;
    const float *   x3      = nullptr;
    const float *   x4      = nullptr;
    const float *   x5      = nullptr;
    const float *   w       = nullptr;
    const float *   w2      = nullptr;

    float *         out     = nullptr;
    float *         out2    = nullptr;
    float *         state   = nullptr;
    float *         state2  = nullptr;
    float *         state3  = nullptr;
    float *         scores  = nullptr;
    int32_t *       sel_idx = nullptr;
    const int32_t * d_pos   = nullptr;  // optional device position pointer [1] for graph-captured T=1 decode
    q4_wdesc        w_g{};              // 3-D expert gate/gate_up weight or batched per-head weight (k_b / v_b)
    q4_wdesc        w_u{};              // 3-D expert up weight (empty if w_g is fused gate_up)
};
