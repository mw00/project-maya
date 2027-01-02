// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4a_ik2.h - plain POD descriptor for Inkling-2 production GPU ops
// (AttnRes, loop controllers, causal shortconv, head clip/norm/tau,
// dynamic-rel-bias sink attention, sigmoid top-k router, fused SiTU MoE, softcap).
// No device code and no vendor headers.
#pragma once

#include <cstdint>

#include "q4a_mm.h"

enum q4_ik2_op : int32_t {
    q4_ik2_attn_res = 1, q4_ik2_loop_ctrl = 2, q4_ik2_shortconv = 3,
    q4_ik2_head_prep = 4, q4_ik2_attn = 5, q4_ik2_sigmoid_router = 6,
    q4_ik2_moe_up = 7, q4_ik2_moe_down = 8, q4_ik2_softcap_tanh = 9,
    q4_ik2_embed_norm = 10, q4_ik2_head_prep_fused = 11,
    q4_ik2_shortconv_kv = 12, q4_ik2_shortconv_add = 13,
    q4_ik2_loop_up_blend = 14, q4_ik2_multi_norm = 15,
    q4_ik2_loop_down = 16, q4_ik2_attn_projs = 17,
    q4_ik2_conv_rollback = 18, q4_ik2_dspark_mix_rms = 19,
    q4_ik2_dspark_norm_rope = 20, q4_ik2_dspark_init_block = 21,
    q4_ik2_dspark_attn = 22, q4_ik2_dspark_silu_mul = 23,
    q4_ik2_dspark_rnn_in = 24, q4_ik2_dspark_rnn_gates = 25,
    q4_ik2_dspark_markov_pick = 26, q4_ik2_dspark_quant_rows = 27,
    q4_ik2_moe_group = 28, q4_ik2_moe_up_grouped = 29,
    q4_ik2_moe_down_grouped = 30, q4_ik2_moe_reduce_conv = 31,
    q4_ik2_cape_pool = 32, q4_ik2_case_skip = 33,
    q4_ik2_exl3_gemm = 34, q4_ik2_exl3_dequant = 35,
    q4_ik2_exl3_trellis_gemm = 36, q4_ik2_exl3_trellis_dequant = 37,
    q4_ik2_exl3_had_rot = 38, q4_ik2_exl3_situ_act = 39,
    q4_ik2_exl3_weighted_add = 40,
    q4_ik2_profimoe = 41
};

struct q4_ik2_conv_rec_entry {
    float *       hist = nullptr;  // [(taps - 1), C]
    const float * rec  = nullptr;  // [(taps - 1 + K), C]
    int32_t       C    = 0;
    int32_t       pad  = 0;
};

struct q4a_ik2 {
    int32_t op = 0;

    // Common dimensions.
    int32_t T         = 0;
    int32_t E         = 0;
    int32_t H         = 0;
    int32_t KVH       = 0;
    int32_t D         = 0;
    int32_t d_rel     = 0;
    int32_t n_ff      = 0;
    int32_t n_expert  = 0;
    int32_t k_used    = 0;
    int32_t taps      = 0;
    int32_t pos0      = 0;
    int32_t window    = 0;  // 0 = full causal attention
    int32_t extent    = 0;
    int32_t dst_row0  = 0;
    int32_t dst_row_from_pos = 0;  // head_prep: when nonzero and d_pos != nullptr, write at row (*d_pos + t)
    int32_t n_states  = 0;
    int32_t nq        = 0;
    int32_t mode      = 0;  // head_prep: 0 = l2_clip + optional tau, 1 = weightless rms
    int32_t apply_tau = 0;
    int32_t log_floor = 8192;
    int32_t add_mode  = 0;  // shortconv_add: 0 = out = conv(x), 1 = out = y_in + conv(x)
    int32_t fast_moe  = 0;  // nonzero: fast 32-lane vectorized NVFP4/Q8_0 decode MoE on CUDA/HIP
    int32_t kv_fmt    = 0;  // KV cache format: 0 = F32, 1 = F16, 2 = FP8 (MXFP8 33B/32)
    int32_t sel_count = 0;  // BoxIndex sparse attention: >0 attends over sel_pos[0..sel_count)
    int32_t sel_packed = 0; // nonzero: k/v rows are packed contiguously [0..sel_count) (async cold DMA staging)

    // Optional device-side decode state pointers for graph-captured invariant launches.
    const int32_t * d_pos   = nullptr;  // [1] current decode position (overrides pos0, and dst_row0 if dst_row_from_pos)
    const int32_t * d_tok   = nullptr;  // [T] token IDs for q4_ik2_embed_norm (overrides pos0)
    const int32_t * sel_pos = nullptr;  // [sel_count] logical token positions for sparse/cold-paged attention

    // Scalar parameters.
    float eps         = 1e-6f;
    float clip_th     = 0.0f;
    float clip_th2    = 0.0f;  // rel_clip for head_prep_fused
    float log_alpha   = 0.1f;
    float route_scale = 8.0f;
    float gate_cap    = 4.0f;
    float up_cap      = 25.0f;
    float logit_cap   = 30.0f;

    // Device tensor pointers.
    const float *   x        = nullptr;
    const float *   y_in     = nullptr;  // msg (loop_ctrl) or bias (sigmoid_router) or residual (shortconv_add)
    const float *   f_pre    = nullptr;
    const float *   g_pre    = nullptr;
    const float *   w        = nullptr;  // query / conv_w / head_clip_w / forget_w (loop_up_blend)
    const float *   w2       = nullptr;  // query2 (4-way attn_res) / v_conv_w / rel_clip_w / gain_w (loop_up_blend)
    const float *   dyn      = nullptr;  // dynamic conv taps [T, KVH * taps]
    const float *   dyn2     = nullptr;  // second dynamic conv taps (shortconv_kv)
    float *         hist     = nullptr;  // shortconv history [(taps - 1), C] (in/out)
    float *         hist2    = nullptr;  // second shortconv history (shortconv_kv)
    const float *   q        = nullptr;
    const float *   k        = nullptr;
    const float *   v        = nullptr;
    const float *   r        = nullptr;
    const float *   rel_proj = nullptr;  // [extent, d_rel]
    const float *   sinks    = nullptr;  // [T, H]
    const float *   gate     = nullptr;  // [T, H * D] (optional sigmoid output gate)
    float *         out      = nullptr;
    float *         k_out    = nullptr;  // K destination for head_prep_fused / shortconv_kv
    float *         v_out    = nullptr;  // V destination for head_prep_fused / shortconv_kv
    float *         r_out    = nullptr;  // R destination for head_prep_fused
    float *         rec_out  = nullptr;  // optional shortconv rollback record [(taps - 1 + T), C]
    float *         rec_out2 = nullptr;  // optional second shortconv rollback record (shortconv_kv)
    const void *    aux_ptr  = nullptr;  // device ptr (conv_rec_entry[] / fold_q), or synchronous host desc ptr for HIP RDNA opcodes 1001..1003
    void *          aux_out  = nullptr;  // device ptr (split-KV scratch / fold_q / winner), or synchronous host int32 accepted flag for opcodes 1001..1003

    // AttnRes pointer arrays (max 16 normed states, up to 4 query outputs) & multi_norm arrays.
    const float *   states[16]   = {};
    float *         outs[4]      = {};
    const float *   norm_xs[3]   = {};
    const float *   norm_ws[3]   = {};
    float *         norm_outs[3] = {};

    // Router & MoE buffers + expert descriptors.
    int32_t *       sel_out = nullptr;
    float *         wts_out = nullptr;
    const int32_t * sel     = nullptr;
    const float *   wts     = nullptr;
    const float *   scale_g = nullptr;
    const float *   scale_u = nullptr;
    const float *   scale_d = nullptr;
    q4_wdesc        w_gu{};
    q4_wdesc        w_g{};
    q4_wdesc        w_u{};
    q4_wdesc        w_d{};

    // Inkling-2 Mini EXL3 packed trellis / tile fields (H41m1).
    const uint8_t * raw_u8   = nullptr;
    uint32_t        bits_x2  = 0u;
    uint32_t        codebook = 0u;

    // Explicit bounds for split-KV attention and device-position KV cache validation.
    uint64_t        aux_out_floats = 0ull;  // allocated float capacity of aux_out (required for split attention)
    int32_t         kv_cap         = 0;     // allocated KV rows (>0 enforces device-position extent check)
};

// Observable Inkling attention kernel route counters (P1.6 / N1.5).
struct q4g_ik2_attn_counts {
    uint64_t wmma_rdna   = 0;
    uint64_t pf4         = 0;
    uint64_t split_fused = 0;
    uint64_t split_2pass = 0;
    uint64_t ordinary    = 0;
};
q4g_ik2_attn_counts q4g_ik2_attn_get_counts();
void                q4g_ik2_attn_reset_counts();
