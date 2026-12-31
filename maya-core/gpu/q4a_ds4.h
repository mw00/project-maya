// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4a_ds4.h - plain POD descriptor for DeepSeek-V4.1-Flash (models/ds4) production GPU ops:
//   - 4-stream manifold hyper-connection (mHC) init, mix+Sinkhorn split, lagged pre-norm, post-combine
//   - Engram per-stream gated injection
//   - Vector finish: optional RMSNorm, interleaved tail RoPE (forward/inverse), FP8/FP4/BF16 rounding
//   - Sliding-window ring sync and KV compressor (ratio >= 1 softmax pool + RMSNorm)
//   - DSA multi-head ReLU indexer scoring, candidate block selection, and deterministic top-K
//   - Combined local-window + sparse-compressed MLA attention with per-head sinks
//   - Softplus-sqrt MoE router, clamped SwiGLU, and weighted accumulation
// No device code and no vendor headers.
#pragma once

#include "q4a_mm.h"

#include <cstdint>

enum q4_ds4_op : int32_t {
    q4_ds4_hc_init         = 1,
    q4_ds4_engram_gate     = 2,
    q4_ds4_hc_mix_split    = 3,
    q4_ds4_hc_pre_norm     = 4,
    q4_ds4_hc_post         = 5,
    q4_ds4_finish_vec      = 6,
    q4_ds4_win_ring_sync   = 7,
    q4_ds4_compress        = 8,
    q4_ds4_index_score     = 9,
    q4_ds4_cand_blocks     = 10,
    q4_ds4_index_topk      = 11,
    q4_ds4_sparse_attn     = 12,
    q4_ds4_moe_route       = 13,
    q4_ds4_swiglu_clamp    = 14,
    q4_ds4_accum_add       = 15,
    q4_ds4_moe_gu_clamp    = 16,
    q4_ds4_moe_proj        = 17,
    q4_ds4_moe_down        = 18,
    q4_ds4_engram_decode   = 19,
    q4_ds4_mxfp4_down_r2   = 20,
    q4_ds4_sdot4_indexer        = 21,
    q4_ds4_exl3_gemm            = 22,
    q4_ds4_exl3_dequant         = 23,
    q4_ds4_exl3_trellis_had128  = 24,
    q4_ds4_exl3_trellis_mm      = 25,
    q4_ds4_gather_rows          = 26,
    q4_ds4_scatter_add_rows     = 27,
    q4_ds4_exl3_trellis_moe_t1  = 28
};

struct q4a_ds4 {
    int32_t op = 0;

    // Common dimensions & indices.
    int32_t T            = 0;  // tokens in step
    int32_t E            = 0;  // embedding width or vector width
    int32_t HC           = 4;  // hyper-connection stream count (1..8)
    int32_t H            = 0;  // attention query heads
    int32_t D            = 0;  // head_dim (e.g. 512) or vector len
    int32_t rd           = 0;  // rotary tail dimension (e.g. 64)
    int32_t vpp          = 1;  // vectors per position for finish_vec
    int32_t n_vec        = 0;  // total vectors for finish_vec
    int32_t pos0         = 0;  // starting sequence position
    int32_t pos_step     = 1;  // position stride per group
    int32_t win          = 128;  // sliding window length
    int32_t ratio        = 0;  // KV compression ratio (0, 1, 2, ...)
    int32_t iters        = 20;  // Sinkhorn iterations
    int32_t IH           = 0;  // indexer heads (e.g. 32)
    int32_t ID           = 0;  // indexer head dim (e.g. 128)
    int32_t top_k        = 0;  // indexer top-K or MoE top-K
    int32_t cand_blk     = 8;  // candidate block size
    int32_t cand_topk    = 0;  // candidate top-K blocks
    int32_t score_stride = 0;  // stride of scores[T, score_stride]
    int32_t topk_stride  = 0;  // stride of topk[T, topk_stride]
    int32_t cand_stride  = 0;  // stride of cand[T, cand_stride]
    int32_t n_keys       = 0;  // max key count / candidate slots for index_score
    int32_t kv_cap       = 0;  // compressed KV / index key cache capacity
    int32_t n_expert     = 0;  // routed expert count
    int32_t mode         = 0;  // aux mode (quant mode, sync dir, accum mode, uses_cand, etc.)
    int32_t inverse      = 0;  // finish_vec inverse RoPE flag (0 or 1)
    int32_t to_bf16      = 0;  // finish_vec round-to-BF16 flag (0 or 1)
    int32_t slot         = 0;  // MoE slot index for accum_add
    int32_t kv_fmt       = 0;  // KV/indexer format: 0=F32, 1=F16, 2=FP8, 3=idx_i8, 4=MLA_FP4 (NVFP4 latent + FP16 k_pe)
    int32_t comp_write   = 0;  // finish_vec compressed KV/IK graph-invariant conditional store when d_pos != nullptr
    int32_t sel_packed   = 0;  // sparse_attn: nonzero when x3 holds packed prefetched top-K cold rows [0..top_k)

    float eps         = 1e-20f;
    float hc_eps      = 1e-6f;
    float route_scale = 1.5f;
    float swiglu_lim  = 0.0f;
    float attn_scale  = 0.0f;

    // Device buffers (all device-resident, caller-owned).
    const float * x      = nullptr;
    const float * x2     = nullptr;
    const float * x3     = nullptr;
    const float * w      = nullptr;
    const float * w2     = nullptr;
    const float * w3     = nullptr;

    float *   out        = nullptr;
    float *   out2       = nullptr;
    float *   out3       = nullptr;
    float *   state      = nullptr;
    float *   state2     = nullptr;
    float *   scores     = nullptr;
    const int32_t * sel_in = nullptr;
    int32_t * sel_out    = nullptr;
    const int32_t * d_pos = nullptr;  // optional device position pointer [1] for graph-captured T=1 decode
    const uint8_t * raw_u8 = nullptr; // optional raw encoded side-table rows for engram_decode
    const uint16_t * exl3_scales = nullptr; // optional FP16[dim] suh/svh scales for EXL3 trellis Had128
    int32_t         exl3_ldx = 0;           // optional input row stride for EXL3 trellis Had128
    int32_t         exl3_ldy = 0;           // optional output row stride for EXL3 trellis Had128
    const void *    exl3_moe_batch = nullptr; // optional host descriptor for q4_ds4_exl3_trellis_moe_t1
    q4_wdesc        w_g{};            // 3-D expert gate/gate_up weight
    q4_wdesc        w_u{};            // 3-D expert up weight (empty if w_g is fused gate_up)
};
