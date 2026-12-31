// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/backend-table.md
#pragma once
#include "gguf_view.h"
#include "module_abi.h"

/* Loader inputs are normalised from the file header before module creation.
   gguf is appended in revision 1.1: older callers leave it null and the module
   falls back to its compiled-in structural defaults. */
struct maya_model_files {
    uint32_t struct_size, n_layer;
    const uint8_t *is_recr, *is_ple;
    const maya_gguf_view *gguf;
};
struct maya_geometry {
    uint32_t struct_size, layers, attention_layers, recurrent_layers, side_layers;
};
struct maya_state_layout {
    uint32_t struct_size, capacity;
    uint8_t *cuttable_kv, *fixed_recurrence, *fixed_side;
};

typedef enum maya_weight_role {
    MAYA_W_hc_attn_norm,
    MAYA_W_hc_attn_up,
    MAYA_W_hc_attn_down_inject,
    MAYA_W_hc_attn_down,
    MAYA_W_hc_attn_inject,
    MAYA_W_hc_ffn_norm,
    MAYA_W_hc_ffn_up,
    MAYA_W_hc_ffn_down_inject,
    MAYA_W_hc_ffn_down,
    MAYA_W_hc_ffn_inject,
    MAYA_W_wq,
    MAYA_W_wk,
    MAYA_W_wv,
    MAYA_W_wqkv,
    MAYA_W_bq,
    MAYA_W_bk,
    MAYA_W_bv,
    MAYA_W_bqkv,
    MAYA_W_wo,
    MAYA_W_attn_q_norm,
    MAYA_W_attn_k_norm,
    MAYA_W_idx_q_proj,
    MAYA_W_idx_k_proj,
    MAYA_W_idx_q_norm,
    MAYA_W_idx_k_norm,
    MAYA_W_wqkv_gate,
    MAYA_W_wqkv_lin,
    MAYA_W_wgate_lin,
    MAYA_W_ssm_conv1d,
    MAYA_W_ssm_dt,
    MAYA_W_ssm_a,
    MAYA_W_ssm_beta_alpha,
    MAYA_W_ssm_beta,
    MAYA_W_ssm_alpha,
    MAYA_W_ssm_norm,
    MAYA_W_ssm_out,
    MAYA_W_ple_key,
    MAYA_W_ple_value,
    MAYA_W_ple_norm_key,
    MAYA_W_ple_norm_query,
    MAYA_W_ple_norm_conv,
    MAYA_W_ple_conv1d,
    MAYA_W_ffn_gate_inp,
    MAYA_W_ffn_gate_up_exps,
    MAYA_W_ffn_gate_exps,
    MAYA_W_ffn_up_exps,
    MAYA_W_ffn_down_exps,
    MAYA_W_ffn_gate_inp_shexp,
    MAYA_W_ffn_gate_shexp,
    MAYA_W_ffn_up_shexp,
    MAYA_W_ffn_down_shexp,
    MAYA_W_nextn_eh_proj,
    MAYA_W_nextn_eh_proj_embd,
    MAYA_W_nextn_eh_proj_hidden,
    MAYA_W_nextn_enorm,
    MAYA_W_nextn_hnorm,
    MAYA_W_nextn_hc_head_norm,
    MAYA_W_nextn_hc_head_down,
    MAYA_W_nextn_hc_head_up,
    MAYA_WEIGHT_COUNT
} maya_weight_role;

/* One layer at a time. tensor returns 1 for bound, 0 for missing optional
   weights and a negative value on failure. No file object leaves the loader. */
struct maya_binder {
    uint32_t struct_size, layer, required, draft, recurrent, side;
    int64_t n_embd, hc_mult, hc_low_rank, ff_exp, n_ff_shexp;
    int64_t value_dim, conv_dim, ssm_dt_rank, head_dim, heads, kv_heads;
    int64_t indexer_head_size, indexer_n_head, ssm_d_conv, ssm_d_state, ple_conv_kernel, n_expert;
    void *context;
    int (*tensor)(void *, uint32_t role, const char *, const int64_t *, size_t, int required, int flat);
};
