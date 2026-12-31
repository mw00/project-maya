// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
// SPDX-License-Identifier: Apache-2.0
//
// q4a_dflash2.h - plain POD kernel argument structs for GPU-resident DFlash2 drafter kernels:
//   q4a_dflash2_conv      block-local dynamic group-convolved residual (pre/post transform)
//   q4a_dflash2_selector  selector_hidden projection + trilinear shortlist scoring & expansion
//   q4a_dflash2_attn      BF16 circular-ring KV store + sliding-window causal GQA attention
// Host-safe: no vendor headers or device code.

#pragma once

#include <cstdint>

// Block-local dynamic group-convolved residual kernel (matches q4_dflash_cpu.h::convolve).
// Base is [2 sides, conv_kernel lags, width].
// Coeff is [block_size, 2 sides, conv_kernel lags, n_groups] where n_groups = width / group_size.
struct q4a_dflash2_conv {
    uint32_t      block_size  = 0;
    uint32_t      width       = 0;
    uint32_t      group_size  = 0;
    uint32_t      conv_kernel = 2;  // lag count >= 1 (DFlash2 uses 2)
    uint32_t      side        = 0;  // 0 = pre-transform, 1 = post-transform
    const float * in          = nullptr;  // [block_size, width]
    const float * base        = nullptr;  // [2, conv_kernel, width]
    const float * coeff       = nullptr;  // [block_size, 2, conv_kernel, width / group_size]
    float *       out         = nullptr;  // [block_size, width] (may alias in)
};

// DFlash2 selector_hidden projection + trilinear shortlist scoring & top-(width+1) expansion.
struct q4a_dflash2_selector {
    uint32_t        n_levels    = 0;        // typically block_size - 1
    uint32_t        width       = 0;        // hidden dimension
    uint32_t        rank        = 0;        // selector rank (e.g. 256)
    uint32_t        top_k       = 0;        // shortlist size (e.g. 16)
    uint32_t        tree_width  = 0;        // alternatives beyond primary (0..4)
    const float *   hidden      = nullptr;  // [n_levels, width] (post output_norm)
    const float *   w_sel_hid   = nullptr;  // [rank, width] (selector_hidden.weight, F32)
    float *         proj_out    = nullptr;  // [n_levels, rank]
    const int32_t * cand_ids    = nullptr;  // [n_levels, top_k]
    const float *   unary       = nullptr;  // [n_levels, top_k]
    const float *   pred_vecs   = nullptr;  // [n_levels, rank] (predecessor embedding for each level)
    const float *   succ_vecs   = nullptr;  // [n_levels, top_k, rank] (successor embeddings for shortlist)
    float *         scores_out  = nullptr;  // [n_levels, top_k]
    int32_t *       children    = nullptr;  // [n_levels, tree_width + 1]
    int32_t *       nonfinite   = nullptr;  // optional [n_levels] (1 if any score non-finite)
};

// DFlash2 circular BF16 KV cache store + sliding-window GQA attention.
// op == 0: kv_store only (append verified target features).
// op == 1: kv_store followed by sliding-window causal GQA attention over [max(start, pos+1-window) .. pos].
// op == 2: kv_store followed by sliding-window non-causal block GQA attention over
//          [max(start, pos+1-window) .. base_pos + n_tokens - 1] (used by GLM-5.3-Flash DFlash2).
// When meta != nullptr, start_pos = meta[0] and base_pos = meta[1] are read on device (graph-capture safe).
struct q4a_dflash2_attn {
    uint32_t        op        = 0;        // 0 = store only, 1 = store + causal attend, 2 = store + non-causal block attend
    uint32_t        n_tokens  = 0;        // rows to store (and attend when op == 1 or op == 2)
    uint32_t        heads     = 0;        // query heads (e.g. 16)
    uint32_t        kv_heads  = 0;        // KV heads (e.g. 2)
    uint32_t        dim       = 0;        // head dim (e.g. 128)
    uint32_t        window    = 0;        // sliding window size (e.g. 2048)
    uint32_t        capacity  = 0;        // circular ring capacity (e.g. window + block = 2056)
    int32_t         start_pos = 0;        // oldest valid absolute position (when meta == nullptr)
    int32_t         base_pos  = 0;        // absolute position of token 0 (when meta == nullptr)
    const int32_t * meta      = nullptr;  // optional device [2] = {start_pos, base_pos}
    const float *   q         = nullptr;  // [n_tokens, heads, dim] (op == 1 or op == 2)
    const float *   k         = nullptr;  // [n_tokens, kv_heads, dim]
    const float *   v         = nullptr;  // [n_tokens, kv_heads, dim]
    uint16_t *      cache_k   = nullptr;  // [capacity, kv_heads * dim] BF16 circular ring
    uint16_t *      cache_v   = nullptr;  // [capacity, kv_heads * dim] BF16 circular ring
    float *         out       = nullptr;  // [n_tokens, heads, dim] (op == 1 or op == 2)
};
