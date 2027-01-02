// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4a_hy4.h - plain POD descriptor for Hy4-Flash (hy_v4_flash) production GPU ops:
//   - 4-stream iHC hyper-connections (init broadcast, joint-RMS pre+norm, post-norm scatter, head combine+norm)
//   - Engram n-gram F8_E4M3 row decode + lookup RMSNorm, and gated multi-stream Engram mix
//   - Interleaved RoPE (Q tail split into absorbed MLA qcat, KV cache store, indexer Q)
//   - DSA indexer compressor cache append, per-dim softmax kpool + RMSNorm + RoPE,
//     ReLU head-weighted pool scoring, and NaN-safe top-K pool selection + tail expansion
//   - Absorbed MLA attention (both SWA window and indexed gather modes) with per-head attention sinks
//   - Attention sigmoid gate multiply, SwiGLU (optional asymmetric clamp), sigmoid MoE router, accum_add
// No device code and no vendor headers.
#pragma once

#include "q4a_mm.h"

#include <cstdint>

enum q4_hy4_op : int32_t {
    q4_hy4_hc_init         = 1,
    q4_hy4_hc_pre          = 2,
    q4_hy4_hc_post_norm    = 3,
    q4_hy4_hc_head         = 4,
    q4_hy4_rms_norm        = 5,
    q4_hy4_engram_rows     = 6,
    q4_hy4_engram_mix      = 7,
    q4_hy4_rope_split_q    = 8,
    q4_hy4_kv_store        = 9,
    q4_hy4_rope_heads      = 10,
    q4_hy4_ix_cache_append = 11,
    q4_hy4_ix_pool         = 12,
    q4_hy4_ix_score        = 13,
    q4_hy4_ix_select       = 14,
    q4_hy4_mla_attn        = 15,
    q4_hy4_sigmoid_mul     = 16,
    q4_hy4_swiglu_clamp    = 17,
    q4_hy4_moe_route       = 18,
    q4_hy4_accum_add       = 19,
    q4_hy4_moe_gu_clamp    = 20,
    q4_hy4_head_mm         = 21,
    q4_hy4_row_top_2stage  = 22,
    q4_hy4_light_lpr16     = 23,
    q4_hy4_mla_prompt_f16  = 24,
    q4_hy4_mxfp4_prefill   = 25,
    q4_hy4_quant_x_q8      = 26,
    q4_hy4_pq8_mm          = 27,
    q4_hy4_nvfp4_mm        = 28,
    q4_hy4_argmax_val      = 29,
    q4_hy4_dfly_conf       = 30
};

struct q4a_hy4 {
    int32_t op = 0;

    // Common dimensions.
    int32_t T          = 0;  // tokens in step
    int32_t E          = 0;  // embedding width or row width
    int32_t HC         = 4;  // iHC stream count (1..8)
    int32_t H          = 0;  // attention heads (32 indexed / 64 SWA)
    int32_t KM         = 0;  // MLA key_length (256 = nope 192 + rot 64)
    int32_t KL         = 0;  // MLA kv_lora_rank (512)
    int32_t ROT        = 0;  // RoPE dimension count (64)
    int32_t N_SWA      = 0;  // sliding window size (512)
    int32_t IH         = 0;  // indexer heads (16)
    int32_t ID         = 0;  // indexer dim (128)
    int32_t KPOOL      = 4;  // indexer pool stride (4)
    int32_t g0         = 0;  // starting pool group index (for ix_pool)
    int32_t n_pools    = 0;  // pool count to compute (ix_pool) or total completed pools (ix_score)
    int32_t top_pools  = 0;  // max selected pools (ix_top_k / kpool - 1)
    int32_t ldk        = 0;  // stride of sel_idx per token (ix_top_k + kpool)
    int32_t pos0       = 0;  // starting sequence position
    int32_t kv_cap     = 0;  // KV / indexer cache capacity
    int32_t n_expert   = 0;  // total routed experts (512)
    int32_t top_k      = 0;  // active routed experts (16)
    int32_t norm_w     = 1;  // MoE router renorm flag
    int32_t cols       = 0;  // Engram columns ((ngram-1)*heads = 16)
    int32_t eg_dim     = 0;  // Engram head dim (96)
    int32_t mode       = 0;  // aux mode (mla_attn: 0=SWA, 1=indexed; accum_add: 0=scale, 1=wt[slot])
    int32_t slot       = 0;  // MoE slot index for accum_add
    int32_t kv_fmt     = 0;  // KV cache element format: 0 = F32, 1 = F16
    int32_t ldx_h      = 0;  // per-head input stride for q4_hy4_head_mm
    int32_t ldy_h      = 0;  // per-head output stride for q4_hy4_head_mm

    float eps           = 1e-5f;            // model RMSNorm epsilon
    float hc_eps        = 1e-6f;            // iHC pre/post floor epsilon
    float hc_mag        = 2.0f;             // iHC post magnitude multiplier
    float eg_eps        = 1.1920929e-07f;   // Engram RMSNorm epsilon
    float rope_log_base = 0.0f;             // log(rope_base) or log(rope_base_swa)
    float clamp_limit   = 10.0f;            // routed expert SwiGLU clamp (<=0: unclamped)
    float routed_scale  = 3.998f;           // MoE routed weights scale
    float attn_scale    = 0.0f;             // MLA scale (<=0 -> 1/sqrt(KM)) or indexer weight scale

    // Device buffers (all device-resident, caller-owned).
    const float *   x       = nullptr;
    const float *   x2      = nullptr;
    const float *   x3      = nullptr;
    const float *   x4      = nullptr;
    const float *   x5      = nullptr;
    const float *   w       = nullptr;
    const float *   w2      = nullptr;
    const uint8_t * raw_u8  = nullptr;  // F8_E4M3 Engram rows

    float *         out     = nullptr;
    float *         out2    = nullptr;
    float *         state   = nullptr;
    float *         state2  = nullptr;
    float *         scores  = nullptr;
    int32_t *       sel_idx = nullptr;
    int32_t *       sel_nk  = nullptr;
    const int32_t * d_pos   = nullptr;  // optional device position pointer [1] for graph-captured T=1 decode
    float *         scratch = nullptr;  // optional pre-allocated device scratch (Split-K MLA decode)
    q4_wdesc        w_g{};              // 3-D expert gate weight or batched per-head weight (k_b / v_b)
    q4_wdesc        w_u{};              // 3-D expert up weight (for q4_hy4_moe_gu_clamp)
};
