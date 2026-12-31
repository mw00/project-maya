// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
#pragma once
#include "blocks.h"
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace {
void bind_layer(const maya_binder &hp) {
    const uint32_t il = hp.layer;
    const bool required = hp.required != 0;
    bool bound[MAYA_WEIGHT_COUNT]{};
    auto blk = [](uint32_t layer, const char *key) {
        return "blk." + std::to_string(layer) + "." + key;
    };
    auto wname = [](const std::string &key) { return key + ".weight"; };
    auto get = [&](maya_weight_role role, const std::string &name, std::initializer_list<int64_t> dims,
                   bool needed, bool flat = false) {
        int rc = hp.tensor(hp.context, role, name.c_str(), dims.begin(), dims.size(), needed, flat);
        if (rc < 0) throw std::runtime_error("weight binding failed");
        bound[role] = rc != 0;
    };
    const int64_t E          = hp.n_embd;
    const int64_t hc         = hp.hc_mult;
    const int64_t hc_dim     = E * hc;
    const int64_t hc_lr      = hp.hc_low_rank;
    const int64_t n_ff_exp   = hp.ff_exp;
    const int64_t n_ff_shexp = hp.n_ff_shexp;
    const int64_t value_dim  = hp.value_dim;
    const int64_t conv_dim   = hp.conv_dim;
    const int64_t n_v_heads  = hp.ssm_dt_rank;
    const int64_t hd         = hp.head_dim;
    const int64_t nq         = hd * (int64_t) hp.heads;
    const int64_t nkv        = hd * (int64_t) hp.kv_heads;
    const int64_t idx_dim    = hp.indexer_head_size;

    // matmuls that read the same input: the merged [a | b] weight the converter writes, else the separate ones
    auto merged_or_split = [&](const char * merged, const char * a_name, const char * b_name, int64_t n_in, int64_t n_a,
                               int64_t n_b, maya_weight_role m_t, maya_weight_role a_t,
                               maya_weight_role b_t) {
        get(m_t, wname(blk(il, merged)), {n_in, n_a + n_b}, false);
        if (!bound[m_t]) {
            get(a_t, wname(blk(il, a_name)), {n_in, n_a}, required);
            get(b_t, wname(blk(il, b_name)), {n_in, n_b}, required);
        }
    };

    get(MAYA_W_hc_attn_norm, wname(blk(il, "hc_attn_norm")), {E, hc}, required, true);
    get(MAYA_W_hc_attn_up, wname(blk(il, "hc_attn_up")), {hc_lr, hc_dim}, required);
    merged_or_split("hc_attn_down_inject", "hc_attn_down", "hc_attn_inject", hc_dim, hc_lr, hc, MAYA_W_hc_attn_down_inject,
                    MAYA_W_hc_attn_down, MAYA_W_hc_attn_inject);
    get(MAYA_W_hc_ffn_norm, wname(blk(il, "hc_ffn_norm")), {E, hc}, required, true);
    get(MAYA_W_hc_ffn_up, wname(blk(il, "hc_ffn_up")), {hc_lr, hc_dim}, required);
    merged_or_split("hc_ffn_down_inject", "hc_ffn_down", "hc_ffn_inject", hc_dim, hc_lr, hc, MAYA_W_hc_ffn_down_inject,
                    MAYA_W_hc_ffn_down, MAYA_W_hc_ffn_inject);

    if (!hp.recurrent) {
        // create_tensor_qkv: a fused attn_qkv (and its bias), else attn_q, attn_k, attn_v and their optional biases
        get(MAYA_W_wqkv, wname(blk(il, "attn_qkv")), {E, 2 * nq + 2 * nkv}, false);
        if (bound[MAYA_W_wqkv]) {
            get(MAYA_W_bqkv, blk(il, "attn_qkv.bias"), {2 * nq + 2 * nkv}, false);
            if (!bound[MAYA_W_bqkv]) {
                // a fused weight may come with the separate biases
                get(MAYA_W_bq, blk(il, "attn_q.bias"), {2 * nq}, false);
                get(MAYA_W_bk, blk(il, "attn_k.bias"), {nkv}, false);
                get(MAYA_W_bv, blk(il, "attn_v.bias"), {nkv}, false);
            }
        } else {
            get(MAYA_W_wq, wname(blk(il, "attn_q")), {E, 2 * nq}, required);
            get(MAYA_W_wk, wname(blk(il, "attn_k")), {E, nkv}, required);
            get(MAYA_W_wv, wname(blk(il, "attn_v")), {E, nkv}, required);
            get(MAYA_W_bq, blk(il, "attn_q.bias"), {2 * nq}, false);
            get(MAYA_W_bk, blk(il, "attn_k.bias"), {nkv}, false);
            get(MAYA_W_bv, blk(il, "attn_v.bias"), {nkv}, false);
        }
        get(MAYA_W_wo, wname(blk(il, "attn_output")), {nq, E}, required);
        get(MAYA_W_attn_q_norm, wname(blk(il, "attn_q_norm")), {hd}, required);
        get(MAYA_W_attn_k_norm, wname(blk(il, "attn_k_norm")), {hd}, required);
        get(MAYA_W_idx_q_proj, wname(blk(il, "indexer.q_proj")), {E, (int64_t) hp.indexer_n_head * idx_dim}, required);
        get(MAYA_W_idx_k_proj, wname(blk(il, "indexer.k_proj")), {E, idx_dim}, required);
        get(MAYA_W_idx_q_norm, wname(blk(il, "indexer.q_norm")), {idx_dim}, required);
        get(MAYA_W_idx_k_norm, wname(blk(il, "indexer.k_norm")), {idx_dim}, required);
    } else {
        merged_or_split("attn_qkv_gate", "attn_qkv", "attn_gate", E, conv_dim, value_dim, MAYA_W_wqkv_gate, MAYA_W_wqkv_lin,
                        MAYA_W_wgate_lin);
        get(MAYA_W_ssm_conv1d, wname(blk(il, "ssm_conv1d")), {hp.ssm_d_conv, conv_dim}, required);
        get(MAYA_W_ssm_dt, blk(il, "ssm_dt.bias"), {n_v_heads}, required);
        get(MAYA_W_ssm_a, blk(il, "ssm_a"), {n_v_heads}, required);
        merged_or_split("ssm_beta_alpha", "ssm_beta", "ssm_alpha", E, n_v_heads, n_v_heads, MAYA_W_ssm_beta_alpha,
                        MAYA_W_ssm_beta, MAYA_W_ssm_alpha);
        get(MAYA_W_ssm_norm, wname(blk(il, "ssm_norm")), {hp.ssm_d_state}, required);
        get(MAYA_W_ssm_out, wname(blk(il, "ssm_out")), {value_dim, E}, required);
    }

    if (hp.side) {
        get(MAYA_W_ple_key, wname(blk(il, "ple_key")), {E, hc_dim}, required);
        get(MAYA_W_ple_value, wname(blk(il, "ple_value")), {E, E}, required);
        get(MAYA_W_ple_norm_key, wname(blk(il, "ple_norm_key")), {E, hc}, required, true);
        get(MAYA_W_ple_norm_query, wname(blk(il, "ple_norm_query")), {E, hc}, required, true);
        get(MAYA_W_ple_norm_conv, wname(blk(il, "ple_norm_conv")), {E, hc}, required, true);
        get(MAYA_W_ple_conv1d, wname(blk(il, "ple_conv1d")), {hp.ple_conv_kernel, 1, hc_dim}, required, true);
    }

    // the routed experts and the shared expert, which the loader asks for on every MoE layer
    const int64_t ne    = hp.n_expert;
    get(MAYA_W_ffn_gate_inp, wname(blk(il, "ffn_gate_inp")), {E, ne}, required);
    get(MAYA_W_ffn_down_exps, wname(blk(il, "ffn_down_exps")), {n_ff_exp, E, ne}, required);
    get(MAYA_W_ffn_gate_up_exps, wname(blk(il, "ffn_gate_up_exps")), {E, 2 * n_ff_exp, ne}, false);
    if (!bound[MAYA_W_ffn_gate_up_exps]) {
        get(MAYA_W_ffn_gate_exps, wname(blk(il, "ffn_gate_exps")), {E, n_ff_exp, ne}, required);
        get(MAYA_W_ffn_up_exps, wname(blk(il, "ffn_up_exps")), {E, n_ff_exp, ne}, required);
    }
    get(MAYA_W_ffn_gate_inp_shexp, wname(blk(il, "ffn_gate_inp_shexp")), {E}, required);
    get(MAYA_W_ffn_gate_shexp, wname(blk(il, "ffn_gate_shexp")), {E, n_ff_shexp}, required);
    get(MAYA_W_ffn_up_shexp, wname(blk(il, "ffn_up_shexp")), {E, n_ff_shexp}, required);
    get(MAYA_W_ffn_down_shexp, wname(blk(il, "ffn_down_shexp")), {n_ff_shexp, E}, required);
    if (!hp.draft) return;

    get(MAYA_W_nextn_eh_proj, wname(blk(il, "nextn.eh_proj")), {2 * E, E}, false);
    if (!bound[MAYA_W_nextn_eh_proj]) {
        get(MAYA_W_nextn_eh_proj_embd, wname(blk(il, "nextn.eh_proj_embd")), {E, E}, required);
        get(MAYA_W_nextn_eh_proj_hidden, wname(blk(il, "nextn.eh_proj_hidden")), {E, E}, required);
    }
    get(MAYA_W_nextn_enorm, wname(blk(il, "nextn.enorm")), {E}, required);
    get(MAYA_W_nextn_hnorm, wname(blk(il, "nextn.hnorm")), {E, hc}, required, true);
    get(MAYA_W_nextn_hc_head_norm, wname(blk(il, "nextn.hc_head_norm")), {E, hc}, required, true);
    get(MAYA_W_nextn_hc_head_down, wname(blk(il, "nextn.hc_head_down")), {hc_dim, hc_lr}, required);
    get(MAYA_W_nextn_hc_head_up, wname(blk(il, "nextn.hc_head_up")), {hc_lr, hc_dim}, required);
}

 } // namespace
