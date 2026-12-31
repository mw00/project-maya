// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
#pragma once

#if __has_include("blocks.h")
#include "blocks.h"
#include "core_blocks.h"
#include "drafter.h"
#include "gguf_view.h"
#include "kv_cache.h"
#include "model_recipe.h"
#include "quant_registry.h"
#else
#include "include/maya/blocks.h"
#include "include/maya/core_blocks.h"
#include "include/maya/drafter.h"
#include "include/maya/gguf_view.h"
#include "include/maya/kv_cache.h"
#include "include/maya/model_recipe.h"
#include "include/maya/quant_registry.h"
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace maya::nemochonk {

// Real GGUF weight roles for NemoChonk (Mistral 5 Nano hybrid GDP + NoPE DSA +
// 3-stream wide residual + latent MXFP4 MoE + MTP).
enum real_role : uint32_t {
    w_tok_embd = 0x28001,
    w_output_norm,
    w_output,
    w_wide_res_readout,

    // Layer norms and wide-residual stream connections.
    w_attn_norm,
    w_ffn_norm,
    w_attn_conn_read,
    w_attn_conn_retain,
    w_attn_conn_write,
    w_ffn_conn_read,
    w_ffn_conn_retain,
    w_ffn_conn_write,

    // GDP (Gated Delta Product, pattern 'M') linear attention.
    w_gdp_wq,
    w_gdp_wk,
    w_gdp_wv,
    w_gdp_q_conv1d,
    w_gdp_k_conv1d,
    w_gdp_v_conv1d,
    w_gdp_w_decay,
    w_gdp_w_beta,
    w_gdp_decay_a_log,
    w_gdp_decay_dt_bias,
    w_gdp_wo_gate,
    w_gdp_o_norm,
    w_gdp_wo,

    // NoPE DSA sparse attention (pattern '*').
    w_dsa_wq,
    w_dsa_wq_scale,
    w_dsa_wk,
    w_dsa_wk_scale,
    w_dsa_wv,
    w_dsa_wv_scale,
    w_dsa_wo,
    w_dsa_wo_scale,
    w_dsa_idx_q_norm,
    w_dsa_idx_q_norm_bias,
    w_dsa_idx_k_norm,
    w_dsa_idx_k_norm_bias,
    w_dsa_idx_wq_b,
    w_dsa_idx_wq_b_scale,
    w_dsa_idx_wk,
    w_dsa_idx_weights_proj,

    // Dense squared-ReLU FFN (pattern '-').
    w_dense_w1,
    w_dense_w1_scale,
    w_dense_w2,
    w_dense_w2_scale,

    // Latent MXFP4 MoE + shared expert + shortcut MoE reader (paired on M/* before 'E').
    w_moe_gate,
    w_moe_router_biases,
    w_moe_down_proj,
    w_moe_latent_norm,
    w_moe_up_proj,
    w_moe_exps_w1,
    w_moe_exps_w2,
    w_moe_shexp_w1,
    w_moe_shexp_w1_scale,
    w_moe_shexp_w2,
    w_moe_shexp_w2_scale,
    w_shortcut_moe_pre_norm,
    w_shortcut_moe_reader,

    // Optional MTP (multi-token prediction) draft layer.
    w_mtp_linear,
    w_mtp_linear_scale,
    w_mtp_norm,
    w_mtp_norm_e,
    w_mtp_norm_h,
    w_mtp_attn_norm,
    w_mtp_ffn_norm,
    w_mtp_dsa_wq,
    w_mtp_dsa_wq_scale,
    w_mtp_dsa_wk,
    w_mtp_dsa_wk_scale,
    w_mtp_dsa_wv,
    w_mtp_dsa_wv_scale,
    w_mtp_dsa_wo,
    w_mtp_dsa_wo_scale,
    w_mtp_idx_q_norm,
    w_mtp_idx_q_norm_bias,
    w_mtp_idx_k_norm,
    w_mtp_idx_k_norm_bias,
    w_mtp_idx_wq_b,
    w_mtp_idx_wq_b_scale,
    w_mtp_idx_wk,
    w_mtp_idx_weights_proj,
    w_mtp_moe_gate,
    w_mtp_moe_router_biases,
    w_mtp_moe_down_proj,
    w_mtp_moe_latent_norm,
    w_mtp_moe_up_proj,
    w_mtp_moe_exps_w1,
    w_mtp_moe_exps_w2,
    w_mtp_moe_shexp_w1,
    w_mtp_moe_shexp_w1_scale,
    w_mtp_moe_shexp_w2,
    w_mtp_moe_shexp_w2_scale,
    w_mtp_shortcut_pre_norm
};

struct real_config {
    uint32_t n_layer = 72;
    uint32_t ctx_max = 1048576;
    uint32_t n_embd = 3072;
    uint32_t n_ff = 12288;
    uint32_t n_head = 16;
    uint32_t n_kv_head = 1;
    uint32_t head_dim = 256;
    uint32_t v_head_dim = 256;

    // GDP (Gated Delta Product) geometry.
    uint32_t gdp_n_qk_heads = 24;
    uint32_t gdp_n_v_heads = 24;
    uint32_t gdp_qk_head_dim = 128;
    uint32_t gdp_v_head_dim = 64;
    uint32_t gdp_num_householder = 3;
    uint32_t gdp_conv_kernel = 4;

    // DSA FP8 sparse indexer geometry.
    uint32_t dsa_n_heads = 4;
    uint32_t dsa_head_dim = 128;
    uint32_t dsa_topk = 2048;
    float dsa_norm_eps = 1e-6f;
    bool dsa_fp8_kv_cache = true;

    // Latent MXFP4 MoE geometry.
    uint32_t n_expert = 512;
    uint32_t n_expert_used = 10;
    uint32_t expert_ff = 4096;
    uint32_t expert_latent_dim = 768;
    uint32_t n_shared_experts = 1;
    float expert_weights_scale = 3.16f;
    bool shortcut_moe_pos1 = true;
    std::string router_bias_space = "score";

    // Wide residual & activation policy.
    uint32_t wide_residual_streams = 3;
    float wide_residual_max_forget = 0.1f;
    float rms_eps = 1e-5f;
    float rope_theta = 10000.0f;
    float sq_relu_clamp_scale = 16.0f;
    bool unemb_logits_in_fp32 = true;
    bool tied_embeddings = false;
    bool is_nope = true;
    uint32_t quant_block_in = 32;

    // MTP drafter geometry.
    uint32_t mtp_depth = 3;
    uint32_t mtp_n_layers = 1;

    uint32_t n_vocab = 262144;
    uint8_t kv_format = MAYA_KV_FP8;
    std::string hybrid_pattern;
    std::string dsa_sharing;

    char layer_kind(uint32_t il) const {
        if (il < hybrid_pattern.size()) return hybrid_pattern[il];
        return 'M';
    }
    bool is_gdp(uint32_t il) const { return layer_kind(il) == 'M'; }
    bool is_dsa(uint32_t il) const { return layer_kind(il) == '*'; }
    bool is_dense_ffn(uint32_t il) const { return layer_kind(il) == '-'; }
    bool is_moe_slot(uint32_t il) const { return layer_kind(il) == 'E'; }

    // Under shortcut_moe_pos1, an 'E' slot immediately following 'M' or '*' stores
    // its MoE tensors under the preceding 'M'/'*' layer index.
    bool has_paired_moe(uint32_t il) const {
        if (!shortcut_moe_pos1) return false;
        if (!(is_gdp(il) || is_dsa(il))) return false;
        return (il + 1u < n_layer) && is_moe_slot(il + 1u);
    }
    bool is_paired_moe_slot(uint32_t il) const {
        if (!shortcut_moe_pos1 || !is_moe_slot(il) || il == 0u) return false;
        return is_gdp(il - 1u) || is_dsa(il - 1u);
    }
    uint32_t count_kind(char k) const {
        uint32_t n = 0;
        for (uint32_t i = 0; i < n_layer; ++i)
            if (layer_kind(i) == k) ++n;
        return n;
    }
};

inline bool is_arch_name(const char * arch) {
    return arch && (std::strcmp(arch, "nemochonk") == 0 || std::strcmp(arch, "mistral5") == 0);
}

inline bool is_real_gguf(const maya_gguf_view & g) {
    if (!g.meta_str) return false;
    const char * s = nullptr;
    uint32_t len = 0;
    if (g.meta_str(g.context, "nemochonk.hybrid_layer_pattern", &s, &len) == 1 && len > 0) return true;
    if (g.meta_str(g.context, "nemochonk.params_json", &s, &len) == 1 && len > 0) return true;
    return false;
}

inline uint32_t read_u32_or(const maya_gguf_view & g, const std::string & key, uint32_t fallback, bool required) {
    uint64_t v = 0;
    const int rc = g.meta_u64 ? g.meta_u64(g.context, key.c_str(), &v) : 0;
    if (rc == 1) {
        if (v > UINT32_MAX) throw std::runtime_error("nemochonk: key " + key + " out of range");
        return static_cast<uint32_t>(v);
    }
    if (rc < 0) throw std::runtime_error("nemochonk: invalid integer for " + key);
    if (required) throw std::runtime_error("nemochonk: missing key " + key);
    return fallback;
}

inline float read_f32_or(const maya_gguf_view & g, const std::string & key, float fallback) {
    float v = fallback;
    if (g.meta_f32 && g.meta_f32(g.context, key.c_str(), &v) == 1) return v;
    return fallback;
}

inline bool read_bool_or(const maya_gguf_view & g, const std::string & key, bool fallback) {
    uint64_t v = 0;
    if (g.meta_u64 && g.meta_u64(g.context, key.c_str(), &v) == 1) return v != 0;
    return fallback;
}

inline std::string read_str_or(const maya_gguf_view & g, const std::string & key, const std::string & fallback) {
    const char * s = nullptr;
    uint32_t len = 0;
    if (g.meta_str && g.meta_str(g.context, key.c_str(), &s, &len) == 1 && s) return std::string(s, len);
    return fallback;
}

// Lightweight scoped JSON extractor for nested keys inside nemochonk.params_json
// (e.g. "gdp" -> "num_householder", "moe" -> "expert_latent_dim").
namespace detail {

inline std::string find_json_object(const std::string & json, const std::string & section) {
    const std::string needle = "\"" + section + "\"";
    size_t pos = json.find(needle);
    while (pos != std::string::npos) {
        size_t p = pos + needle.size();
        while (p < json.size() && std::isspace(static_cast<unsigned char>(json[p]))) ++p;
        if (p < json.size() && json[p] == ':') {
            ++p;
            while (p < json.size() && std::isspace(static_cast<unsigned char>(json[p]))) ++p;
            if (p < json.size() && json[p] == '{') {
                int depth = 0;
                bool in_str = false;
                for (size_t q = p; q < json.size(); ++q) {
                    const char ch = json[q];
                    if (ch == '"' && (q == 0 || json[q - 1] != '\\')) in_str = !in_str;
                    if (in_str) continue;
                    if (ch == '{') ++depth;
                    else if (ch == '}') {
                        --depth;
                        if (depth == 0) return json.substr(p, q - p + 1);
                    }
                }
            }
        }
        pos = json.find(needle, pos + 1);
    }
    return {};
}

inline bool find_json_u32(const std::string & obj, const std::string & key, uint32_t & out) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = obj.find(needle);
    if (pos == std::string::npos) return false;
    size_t p = pos + needle.size();
    while (p < obj.size() && (std::isspace(static_cast<unsigned char>(obj[p])) || obj[p] == ':')) ++p;
    if (p >= obj.size() || !std::isdigit(static_cast<unsigned char>(obj[p]))) return false;
    char * end = nullptr;
    const unsigned long val = std::strtoul(obj.c_str() + p, &end, 10);
    if (end == obj.c_str() + p || val > UINT32_MAX) return false;
    out = static_cast<uint32_t>(val);
    return true;
}

inline bool find_json_bool(const std::string & obj, const std::string & key, bool & out) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = obj.find(needle);
    if (pos == std::string::npos) return false;
    size_t p = pos + needle.size();
    while (p < obj.size() && (std::isspace(static_cast<unsigned char>(obj[p])) || obj[p] == ':')) ++p;
    if (obj.compare(p, 4, "true") == 0) {
        out = true;
        return true;
    }
    if (obj.compare(p, 5, "false") == 0) {
        out = false;
        return true;
    }
    return false;
}

inline bool find_json_f32(const std::string & obj, const std::string & key, float & out) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = obj.find(needle);
    while (pos != std::string::npos) {
        size_t p = pos + needle.size();
        while (p < obj.size() && std::isspace(static_cast<unsigned char>(obj[p]))) ++p;
        if (p < obj.size() && obj[p] == ':') {
            ++p;
            while (p < obj.size() && std::isspace(static_cast<unsigned char>(obj[p]))) ++p;
            if (p < obj.size()) {
                const unsigned char ch = static_cast<unsigned char>(obj[p]);
                if (std::isdigit(ch) || ch == '-' || ch == '+' || ch == '.') {
                    char * end = nullptr;
                    const float val = std::strtof(obj.c_str() + p, &end);
                    if (end != obj.c_str() + p && std::isfinite(val)) {
                        out = val;
                        return true;
                    }
                }
            }
        }
        pos = obj.find(needle, pos + 1);
    }
    return false;
}

inline bool find_json_str(const std::string & obj, const std::string & key, std::string & out) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = obj.find(needle);
    while (pos != std::string::npos) {
        size_t p = pos + needle.size();
        while (p < obj.size() && std::isspace(static_cast<unsigned char>(obj[p]))) ++p;
        if (p < obj.size() && obj[p] == ':') {
            ++p;
            while (p < obj.size() && std::isspace(static_cast<unsigned char>(obj[p]))) ++p;
            if (p < obj.size() && obj[p] == '"') {
                ++p;
                std::string val;
                for (size_t q = p; q < obj.size(); ++q) {
                    if (obj[q] == '\\' && q + 1 < obj.size()) {
                        val.push_back(obj[++q]);
                        continue;
                    }
                    if (obj[q] == '"') {
                        out = std::move(val);
                        return true;
                    }
                    val.push_back(obj[q]);
                }
            }
        }
        pos = obj.find(needle, pos + 1);
    }
    return false;
}

}  // namespace detail

inline real_config parse_real_metadata(const maya_gguf_view & g) {
    real_config cfg{};
    const std::string p = "nemochonk.";
    cfg.n_layer = read_u32_or(g, p + "block_count", 0, true);
    if (cfg.n_layer == 0 || cfg.n_layer > 256)
        throw std::runtime_error("nemochonk: block_count out of range");
    cfg.ctx_max = read_u32_or(g, p + "context_length", 1048576, false);
    cfg.n_embd = read_u32_or(g, p + "embedding_length", 0, true);
    cfg.n_ff = read_u32_or(g, p + "feed_forward_length", cfg.n_embd * 4, false);
    cfg.n_head = read_u32_or(g, p + "attention.head_count", 0, true);
    cfg.n_kv_head = read_u32_or(g, p + "attention.head_count_kv", 1, false);
    cfg.head_dim = read_u32_or(g, p + "attention.key_length", 256, false);
    cfg.v_head_dim = read_u32_or(g, p + "attention.value_length", cfg.head_dim, false);
    cfg.rms_eps = read_f32_or(g, p + "attention.layer_norm_rms_epsilon", 1e-5f);
    cfg.rope_theta = read_f32_or(g, p + "rope.freq_base", 10000.0f);
    cfg.n_expert = read_u32_or(g, p + "expert_count", 0, false);
    cfg.n_expert_used = read_u32_or(g, p + "expert_used_count", 10, false);
    cfg.expert_ff = read_u32_or(g, p + "expert_feed_forward_length", 4096, false);
    cfg.n_shared_experts = read_u32_or(g, p + "expert_shared_count", 1, false);
    cfg.expert_weights_scale = read_f32_or(g, p + "expert_weights_scale", 3.16f);
    cfg.sq_relu_clamp_scale = read_f32_or(g, p + "squared_relu_tanh_clamp_scale", 16.0f);
    cfg.unemb_logits_in_fp32 = read_bool_or(g, p + "unemb_logits_in_fp32", true);
    cfg.tied_embeddings = read_bool_or(g, p + "tied_embeddings", false);

    const std::string nope_s = read_str_or(g, p + "nope", "nope");
    cfg.is_nope = (nope_s == "nope" || nope_s == "true");
    cfg.hybrid_pattern = read_str_or(g, p + "hybrid_layer_pattern", "");
    cfg.dsa_sharing = read_str_or(g, p + "dsa.sharing", "");

    // Optional explicit overrides (useful in synthetic GGUFs without full params_json).
    cfg.expert_latent_dim = read_u32_or(g, p + "moe.expert_latent_dim", cfg.expert_latent_dim, false);
    cfg.wide_residual_streams = read_u32_or(g, p + "wide_residual.num_residuals", cfg.wide_residual_streams, false);
    cfg.gdp_n_qk_heads = read_u32_or(g, p + "gdp.n_qk_heads", cfg.gdp_n_qk_heads, false);
    cfg.gdp_n_v_heads = read_u32_or(g, p + "gdp.n_v_heads", cfg.gdp_n_v_heads, false);
    cfg.gdp_qk_head_dim = read_u32_or(g, p + "gdp.qk_head_dim", cfg.gdp_qk_head_dim, false);
    cfg.gdp_v_head_dim = read_u32_or(g, p + "gdp.v_head_dim", cfg.gdp_v_head_dim, false);
    cfg.gdp_num_householder = read_u32_or(g, p + "gdp.num_householder", cfg.gdp_num_householder, false);
    cfg.gdp_conv_kernel = read_u32_or(g, p + "gdp.conv_kernel_size", cfg.gdp_conv_kernel, false);
    cfg.dsa_n_heads = read_u32_or(g, p + "dsa.n_heads", cfg.dsa_n_heads, false);
    cfg.dsa_head_dim = read_u32_or(g, p + "dsa.head_dim", cfg.dsa_head_dim, false);
    cfg.dsa_topk = read_u32_or(g, p + "dsa.topk", cfg.dsa_topk, false);
    cfg.mtp_depth = read_u32_or(g, p + "mtp.depth", cfg.mtp_depth, false);
    cfg.mtp_n_layers = read_u32_or(g, p + "mtp.n_layers", cfg.mtp_n_layers, false);
    cfg.quant_block_in = read_u32_or(g, p + "quantization.block_size_in", cfg.quant_block_in, false);

    // Parse nested params_json when present (real NemoChonk GGUF files).
    const std::string pj = read_str_or(g, p + "params_json", "");
    if (!pj.empty()) {
        const std::string gdp_o = detail::find_json_object(pj, "gdp");
        if (!gdp_o.empty()) {
            detail::find_json_u32(gdp_o, "n_qk_heads", cfg.gdp_n_qk_heads);
            detail::find_json_u32(gdp_o, "n_v_heads", cfg.gdp_n_v_heads);
            detail::find_json_u32(gdp_o, "qk_head_dim", cfg.gdp_qk_head_dim);
            detail::find_json_u32(gdp_o, "v_head_dim", cfg.gdp_v_head_dim);
            detail::find_json_u32(gdp_o, "num_householder", cfg.gdp_num_householder);
            detail::find_json_u32(gdp_o, "conv_kernel_size", cfg.gdp_conv_kernel);
        }
        const std::string dsa_o = detail::find_json_object(pj, "dsa");
        if (!dsa_o.empty()) {
            detail::find_json_u32(dsa_o, "n_heads", cfg.dsa_n_heads);
            detail::find_json_u32(dsa_o, "head_dim", cfg.dsa_head_dim);
            detail::find_json_u32(dsa_o, "topk", cfg.dsa_topk);
            detail::find_json_f32(dsa_o, "norm_eps", cfg.dsa_norm_eps);
            detail::find_json_bool(dsa_o, "fp8_kv_cache", cfg.dsa_fp8_kv_cache);
        }
        const std::string moe_o = detail::find_json_object(pj, "moe");
        if (!moe_o.empty()) {
            detail::find_json_u32(moe_o, "expert_latent_dim", cfg.expert_latent_dim);
            detail::find_json_bool(moe_o, "shortcut_moe_pos1", cfg.shortcut_moe_pos1);
            detail::find_json_str(moe_o, "router_bias_space", cfg.router_bias_space);
        }
        const std::string wr_o = detail::find_json_object(pj, "wide_residual");
        if (!wr_o.empty()) {
            detail::find_json_u32(wr_o, "num_residuals", cfg.wide_residual_streams);
            const std::string ret_o = detail::find_json_object(wr_o, "retention");
            if (!ret_o.empty()) detail::find_json_f32(ret_o, "max_forget", cfg.wide_residual_max_forget);
        }
        const std::string mtp_o = detail::find_json_object(pj, "mtp");
        if (!mtp_o.empty()) {
            detail::find_json_u32(mtp_o, "depth", cfg.mtp_depth);
            detail::find_json_u32(mtp_o, "n_layers", cfg.mtp_n_layers);
        }
        const std::string q_o = detail::find_json_object(pj, "quantization");
        if (!q_o.empty()) detail::find_json_u32(q_o, "block_size_in", cfg.quant_block_in);
    }

    // Flat nemochonk.params.* GGUF keys (present in shipping Mistral-layout GGUFs; override JSON when set).
    cfg.wide_residual_max_forget = read_f32_or(
        g, p + "params.residual.wide_residual.retention.max_forget", cfg.wide_residual_max_forget);
    cfg.dsa_norm_eps = read_f32_or(g, p + "params.dsa.norm_eps", cfg.dsa_norm_eps);
    cfg.router_bias_space = read_str_or(
        g, p + "params.moe.router_bias_space",
        read_str_or(g, p + "router_bias_space", cfg.router_bias_space));

    uint32_t vocab = read_u32_or(g, p + "vocab_size", 0, false);
    if (vocab == 0 && g.meta_array) {
        uint32_t cnt = 0;
        if (g.meta_array(g.context, "tokenizer.ggml.tokens", nullptr, 0, &cnt) == 1) vocab = cnt;
    }
    cfg.n_vocab = vocab ? vocab : 262144u;

    if (cfg.hybrid_pattern.empty()) cfg.hybrid_pattern.assign(cfg.n_layer, 'M');
    if (cfg.hybrid_pattern.size() != cfg.n_layer)
        throw std::runtime_error("nemochonk: hybrid_layer_pattern length does not match block_count");
    for (char ch : cfg.hybrid_pattern) {
        if (ch != 'M' && ch != '*' && ch != '-' && ch != 'E')
            throw std::runtime_error(std::string("nemochonk: unknown hybrid_layer_pattern entry: ") + ch);
    }
    if (cfg.n_embd == 0 || cfg.n_head == 0 || cfg.head_dim == 0 || cfg.quant_block_in == 0)
        throw std::runtime_error("nemochonk: invalid attention/embedding dimensions");
    if (cfg.count_kind('E') > 0 && (cfg.n_expert == 0 || cfg.n_expert_used == 0 || cfg.n_expert_used > cfg.n_expert ||
                                    cfg.expert_ff == 0 || cfg.expert_latent_dim == 0))
        throw std::runtime_error("nemochonk: invalid MoE dimensions");
    if (cfg.wide_residual_streams == 0 || cfg.wide_residual_streams > 8)
        throw std::runtime_error("nemochonk: invalid wide_residual.num_residuals");
    if (!std::isfinite(cfg.wide_residual_max_forget) || cfg.wide_residual_max_forget < 0.0f ||
        cfg.wide_residual_max_forget > 1.0f)
        throw std::runtime_error("nemochonk: invalid wide_residual.retention.max_forget");
    if (!std::isfinite(cfg.dsa_norm_eps) || cfg.dsa_norm_eps < 0.0f)
        throw std::runtime_error("nemochonk: invalid dsa.norm_eps");
    if (cfg.router_bias_space != "score" && cfg.router_bias_space != "logit")
        throw std::runtime_error("nemochonk: invalid moe.router_bias_space: " + cfg.router_bias_space);

    const char * kv_s = nullptr;
    uint32_t kv_len = 0;
    if (g.meta_str && g.meta_str(g.context, (p + "kv_format").c_str(), &kv_s, &kv_len) == 1) {
        const int parsed = maya::recipe::parse_kv_format(kv_s, kv_len);
        if (parsed != MAYA_KV_FP8 && parsed != MAYA_KV_F16)
            throw std::runtime_error("nemochonk: unsupported kv_format (expected fp8 or f16)");
        cfg.kv_format = static_cast<uint8_t>(parsed);
    } else {
        cfg.kv_format = static_cast<uint8_t>(cfg.dsa_fp8_kv_cache ? MAYA_KV_FP8 : MAYA_KV_F16);
    }
    return cfg;
}

inline int bind_real_layer(const real_config & c, maya_binder & b) {
    if (!b.tensor || b.layer >= c.n_layer) return -1;
    const uint32_t il = b.layer;
    const int req = b.required != 0 ? 1 : 0;
    const int64_t E = c.n_embd;
    const int64_t V = c.n_vocab;
    const int64_t WR = c.wide_residual_streams;
    const int64_t Q_DIM = static_cast<int64_t>(c.n_head) * c.head_dim;
    const int64_t KV_DIM = static_cast<int64_t>(c.n_kv_head) * c.head_dim;
    const int64_t IH = c.dsa_n_heads;
    const int64_t ID = c.dsa_head_dim;
    const int64_t QK_DIM = static_cast<int64_t>(c.gdp_n_qk_heads) * c.gdp_qk_head_dim;
    const int64_t V_DIM = static_cast<int64_t>(c.gdp_n_v_heads) * c.gdp_v_head_dim;
    const int64_t HH = c.gdp_num_householder;
    const int64_t CK = c.gdp_conv_kernel;
    const int64_t NE = c.n_expert;
    const int64_t EFF = c.expert_ff;
    const int64_t EL = c.expert_latent_dim;
    const int64_t FF = c.n_ff;
    const int64_t QB = c.quant_block_in;

    auto req1 = [&](uint32_t role, const std::string & name, int64_t d0, int needed, int flat = 1) -> int {
        const int64_t dims[1] = {d0};
        return b.tensor(b.context, role, name.c_str(), dims, 1, needed, flat);
    };
    auto req2 = [&](uint32_t role, const std::string & name, int64_t d0, int64_t d1, int needed,
                    int flat = 0) -> int {
        const int64_t dims[2] = {d0, d1};
        return b.tensor(b.context, role, name.c_str(), dims, 2, needed, flat);
    };
    auto req3 = [&](uint32_t role, const std::string & name, int64_t d0, int64_t d1, int64_t d2, int needed) -> int {
        const int64_t dims[3] = {d0, d1, d2};
        return b.tensor(b.context, role, name.c_str(), dims, 3, needed, 0);
    };
    auto opt_qscale = [&](uint32_t role, const std::string & name, int64_t in_dim, int64_t out_dim) -> int {
        if (QB <= 0 || (in_dim % QB) != 0) return 0;
        return req2(role, name, in_dim / QB, out_dim, 0, 1);
    };
    auto bind_conn = [&](const std::string & cp, uint32_t r_read, uint32_t r_ret, uint32_t r_write, int needed) -> int {
        if (WR <= 1) return 0;
        if (req1(r_read, cp + ".reader.read_logit", WR, needed) < 0) return -1;
        if (req1(r_ret, cp + ".writer.discount.retention_logit", WR, needed) < 0) return -1;
        if (req1(r_write, cp + ".writer.write_logit", WR, needed) < 0) return -1;
        return 0;
    };
    auto bind_moe_tensors = [&](const std::string & p, bool has_conn, bool is_mtp) -> int {
        const int mreq = is_mtp ? 0 : req;
        if (req1(is_mtp ? w_mtp_ffn_norm : w_ffn_norm, p + "ffn_norm.weight", E, mreq) < 0) return -1;
        if (has_conn && !is_mtp) {
            if (bind_conn(p + "ffn_connection", w_ffn_conn_read, w_ffn_conn_retain, w_ffn_conn_write, mreq) < 0)
                return -1;
            if (WR > 1 && req1(w_shortcut_moe_reader, p + "shortcut_moe_reader.read_logit", WR, 0) < 0) return -1;
        }
        if (req1(is_mtp ? w_mtp_shortcut_pre_norm : w_shortcut_moe_pre_norm, p + "shortcut_moe_pre_norm.weight", E, 0) < 0)
            return -1;
        if (req2(is_mtp ? w_mtp_moe_gate : w_moe_gate, p + "gate.weight", E, NE, mreq) < 0) return -1;
        if (req1(is_mtp ? w_mtp_moe_router_biases : w_moe_router_biases, p + "router_biases", NE, 0) < 0) return -1;
        if (req2(is_mtp ? w_mtp_moe_down_proj : w_moe_down_proj, p + "routed_expert_down_proj.weight", E, EL, mreq) < 0)
            return -1;
        if (req1(is_mtp ? w_mtp_moe_latent_norm : w_moe_latent_norm, p + "routed_expert_norm.weight", EL, mreq) < 0)
            return -1;
        if (req2(is_mtp ? w_mtp_moe_up_proj : w_moe_up_proj, p + "routed_expert_up_proj.weight", EL, E, mreq) < 0)
            return -1;
        if (req3(is_mtp ? w_mtp_moe_exps_w1 : w_moe_exps_w1, p + "experts.w1.weight", EL, EFF, NE, mreq) < 0)
            return -1;
        if (req3(is_mtp ? w_mtp_moe_exps_w2 : w_moe_exps_w2, p + "experts.w2.weight", EFF, EL, NE, mreq) < 0)
            return -1;
        if (c.n_shared_experts > 0) {
            if (req2(is_mtp ? w_mtp_moe_shexp_w1 : w_moe_shexp_w1, p + "shared_experts.w1.weight", E, EFF, mreq) < 0)
                return -1;
            if (opt_qscale(is_mtp ? w_mtp_moe_shexp_w1_scale : w_moe_shexp_w1_scale,
                           p + "shared_experts.w1.qscale_weight", E, EFF) < 0)
                return -1;
            if (req2(is_mtp ? w_mtp_moe_shexp_w2 : w_moe_shexp_w2, p + "shared_experts.w2.weight", EFF, E, mreq) < 0)
                return -1;
            if (opt_qscale(is_mtp ? w_mtp_moe_shexp_w2_scale : w_moe_shexp_w2_scale,
                           p + "shared_experts.w2.qscale_weight", EFF, E) < 0)
                return -1;
        }
        return 0;
    };
    auto bind_dsa_tensors = [&](const std::string & p, bool is_mtp) -> int {
        const int dreq = is_mtp ? 0 : req;
        if (req1(is_mtp ? w_mtp_attn_norm : w_attn_norm, p + "attention_norm.weight", E, dreq) < 0) return -1;
        if (!is_mtp &&
            bind_conn(p + "attention_connection", w_attn_conn_read, w_attn_conn_retain, w_attn_conn_write, dreq) < 0)
            return -1;
        if (req2(is_mtp ? w_mtp_dsa_wq : w_dsa_wq, p + "attention.wq.weight", E, Q_DIM, dreq) < 0) return -1;
        if (opt_qscale(is_mtp ? w_mtp_dsa_wq_scale : w_dsa_wq_scale, p + "attention.wq.qscale_weight", E, Q_DIM) < 0)
            return -1;
        if (req2(is_mtp ? w_mtp_dsa_wk : w_dsa_wk, p + "attention.wk.weight", E, KV_DIM, dreq) < 0) return -1;
        if (opt_qscale(is_mtp ? w_mtp_dsa_wk_scale : w_dsa_wk_scale, p + "attention.wk.qscale_weight", E, KV_DIM) < 0)
            return -1;
        if (req2(is_mtp ? w_mtp_dsa_wv : w_dsa_wv, p + "attention.wv.weight", E, KV_DIM, dreq) < 0) return -1;
        if (opt_qscale(is_mtp ? w_mtp_dsa_wv_scale : w_dsa_wv_scale, p + "attention.wv.qscale_weight", E, KV_DIM) < 0)
            return -1;
        if (req2(is_mtp ? w_mtp_dsa_wo : w_dsa_wo, p + "attention.wo.weight", Q_DIM, E, dreq) < 0) return -1;
        if (opt_qscale(is_mtp ? w_mtp_dsa_wo_scale : w_dsa_wo_scale, p + "attention.wo.qscale_weight", Q_DIM, E) < 0)
            return -1;
        // 4-head FP8 DSA sparse indexer.
        if (req1(is_mtp ? w_mtp_idx_q_norm : w_dsa_idx_q_norm, p + "attention.indexer.q_input_norm.weight", E, 0) < 0)
            return -1;
        if (req1(is_mtp ? w_mtp_idx_q_norm_bias : w_dsa_idx_q_norm_bias, p + "attention.indexer.q_input_norm.bias", E,
                 0) < 0)
            return -1;
        if (req1(is_mtp ? w_mtp_idx_k_norm : w_dsa_idx_k_norm, p + "attention.indexer.k_norm.weight", ID, 0) < 0)
            return -1;
        if (req1(is_mtp ? w_mtp_idx_k_norm_bias : w_dsa_idx_k_norm_bias, p + "attention.indexer.k_norm.bias", ID, 0) <
            0)
            return -1;
        if (req2(is_mtp ? w_mtp_idx_wq_b : w_dsa_idx_wq_b, p + "attention.indexer.wq_b.weight", E, IH * ID, 0) < 0)
            return -1;
        if (opt_qscale(is_mtp ? w_mtp_idx_wq_b_scale : w_dsa_idx_wq_b_scale,
                       p + "attention.indexer.wq_b.qscale_weight", E, IH * ID) < 0)
            return -1;
        if (req2(is_mtp ? w_mtp_idx_wk : w_dsa_idx_wk, p + "attention.indexer.wk.weight", E, ID, 0) < 0) return -1;
        if (req2(is_mtp ? w_mtp_idx_weights_proj : w_dsa_idx_weights_proj, p + "attention.indexer.weights_proj.weight",
                 E, IH, 0) < 0)
            return -1;
        return 0;
    };

    // Global & optional MTP tensors bound once at layer 0.
    if (il == 0) {
        if (req2(w_tok_embd, "tok_embeddings.weight", E, V, req) < 0) return -1;
        if (req1(w_output_norm, "norm.weight", E, req) < 0) return -1;
        if (req2(w_output, "output.weight", E, V, c.tied_embeddings ? 0 : req) < 0) return -1;
        if (WR > 1 && req1(w_wide_res_readout, "wide_residual_readout.read_logit", WR, 0) < 0) return -1;

        if (c.mtp_n_layers > 0) {
            if (req2(w_mtp_linear, "mtp_linear.weight", 2 * E, E, 0) < 0) return -1;
            if (opt_qscale(w_mtp_linear_scale, "mtp_linear.qscale_weight", 2 * E, E) < 0) return -1;
            if (req1(w_mtp_norm, "mtp_norm.weight", E, 0) < 0) return -1;
            if (req1(w_mtp_norm_e, "mtp_norm_e.weight", E, 0) < 0) return -1;
            if (req1(w_mtp_norm_h, "mtp_norm_h.weight", E, 0) < 0) return -1;
            for (uint32_t ml = 0; ml < c.mtp_n_layers; ++ml) {
                const std::string mp = "mtp_layers." + std::to_string(ml) + ".";
                if (bind_dsa_tensors(mp, true) < 0) return -1;
                if (bind_moe_tensors(mp, false, true) < 0) return -1;
            }
        }
    }

    const std::string p = "layers." + std::to_string(il) + ".";
    const char kind = c.layer_kind(il);
    if (kind == 'M') {
        if (req1(w_attn_norm, p + "attention_norm.weight", E, req) < 0) return -1;
        if (bind_conn(p + "attention_connection", w_attn_conn_read, w_attn_conn_retain, w_attn_conn_write, req) < 0)
            return -1;
        if (req2(w_gdp_wq, p + "attention.wq.weight", E, QK_DIM, req) < 0) return -1;
        if (req2(w_gdp_wk, p + "attention.wk.weight", E, HH * QK_DIM, req) < 0) return -1;
        if (req2(w_gdp_wv, p + "attention.wv.weight", E, HH * V_DIM, req) < 0) return -1;
        if (req2(w_gdp_q_conv1d, p + "attention.q_conv1d.weight", CK, QK_DIM, req, 1) < 0) return -1;
        if (req2(w_gdp_k_conv1d, p + "attention.k_conv1d.weight", CK, HH * QK_DIM, req, 1) < 0) return -1;
        if (req2(w_gdp_v_conv1d, p + "attention.v_conv1d.weight", CK, HH * V_DIM, req, 1) < 0) return -1;
        if (req2(w_gdp_w_decay, p + "attention.w_decay.weight", E, c.gdp_n_v_heads, req) < 0) return -1;
        if (req2(w_gdp_w_beta, p + "attention.w_beta.weight", E, HH * c.gdp_n_v_heads, req) < 0) return -1;
        if (req1(w_gdp_decay_a_log, p + "attention.decay.A_log", c.gdp_n_v_heads, req) < 0) return -1;
        if (req1(w_gdp_decay_dt_bias, p + "attention.decay.dt_bias", c.gdp_n_v_heads, req) < 0) return -1;
        if (req2(w_gdp_wo_gate, p + "attention.wo_gate.weight", E, V_DIM, req) < 0) return -1;
        if (req1(w_gdp_o_norm, p + "attention.o_norm.weight", V_DIM, req) < 0) return -1;
        if (req2(w_gdp_wo, p + "attention.wo.weight", V_DIM, E, req) < 0) return -1;
        if (c.has_paired_moe(il)) {
            if (bind_moe_tensors(p, true, false) < 0) return -1;
        }
        return 0;
    }
    if (kind == '*') {
        if (bind_dsa_tensors(p, false) < 0) return -1;
        if (c.has_paired_moe(il)) {
            if (bind_moe_tensors(p, true, false) < 0) return -1;
        }
        return 0;
    }
    if (kind == '-') {
        if (req1(w_ffn_norm, p + "ffn_norm.weight", E, req) < 0) return -1;
        if (bind_conn(p + "ffn_connection", w_ffn_conn_read, w_ffn_conn_retain, w_ffn_conn_write, req) < 0) return -1;
        if (req2(w_dense_w1, p + "ffn.ffn.w1.weight", E, FF, req) < 0) return -1;
        if (opt_qscale(w_dense_w1_scale, p + "ffn.ffn.w1.qscale_weight", E, FF) < 0) return -1;
        if (req2(w_dense_w2, p + "ffn.ffn.w2.weight", FF, E, req) < 0) return -1;
        if (opt_qscale(w_dense_w2_scale, p + "ffn.ffn.w2.qscale_weight", FF, E) < 0) return -1;
        return 0;
    }
    // kind == 'E': paired shortcut MoE slots carry their tensors on layer il - 1.
    if (c.is_paired_moe_slot(il)) return 0;
    return bind_moe_tensors(p, true, false);
}

inline int forward_real_graph(const real_config & c, maya_step * s, const maya_ops_v1 & ops) {
    if (!s || s->struct_size < sizeof(*s) || !ops.block || !ops.norm_rope || !ops.kda || !ops.msa || !ops.kv_step ||
        !ops.epilogue || s->rows == 0 || s->first > s->end || s->end > c.n_layer)
        return -1;
    for (uint32_t il = s->first; il < s->end; ++il) {
        const char kind = c.layer_kind(il);
        if (c.is_paired_moe_slot(il)) continue;

        auto emit_block = [&](uint32_t bkind, bool ffn) {
            const maya_block_desc b{il, bkind, ffn ? 1u : 0u, MAYA_NO_COMBINE, MAYA_NO_NORM};
            return ops.block(s, &b);
        };
        auto emit_wide_stream = [&](bool ffn) {
            if (c.wide_residual_streams <= 1 || !ops.hc_stream) return 0;
            maya_hc_stream_desc hd{};
            hd.struct_size = sizeof hd;
            hd.layer = il;
            hd.rows = s->rows;
            hd.n_embd = c.n_embd;
            hd.streams = c.wide_residual_streams;
            hd.kind = MAYA_HC_STREAM_COMBINE;
            hd.target_stream = 0;
            const maya_block_desc hb{il, MAYA_HC_STREAM, ffn ? 1u : 0u, MAYA_NO_COMBINE, MAYA_NO_NORM};
            return ops.hc_stream(s, &hb, &hd);
        };

        if (emit_block(MAYA_LAYER_BEGIN, false)) return -1;

        maya_norm_rope_desc nd{};
        nd.struct_size = sizeof nd;
        nd.layer = il;
        nd.rows = s->rows;
        nd.cols = c.n_embd;
        nd.norm_kind = MAYA_NORM_RMS;
        nd.rope_kind = c.is_nope ? MAYA_ROPE_NONE : MAYA_ROPE_FULL;
        nd.hc_streams = c.wide_residual_streams;
        nd.eps = c.rms_eps;
        nd.rope_theta = c.rope_theta;
        nd.rope_freq_scale = 1.0f;
        nd.scale = 1.0f;
        const maya_block_desc nb{il, MAYA_NORM_ROPE, kind == '-' ? 1u : 0u, MAYA_NO_COMBINE, MAYA_NO_NORM};
        if (ops.norm_rope(s, &nb, &nd)) return -1;
        if (emit_wide_stream(kind == '-')) return -1;

        if (kind == 'M') {
            maya_kda_desc kd{};
            kd.struct_size = sizeof kd;
            kd.layer = il;
            kd.tokens = s->rows;
            kd.n_embd = c.n_embd;
            kd.n_head = c.gdp_n_v_heads;
            kd.head_dim = c.gdp_qk_head_dim;
            kd.conv_kernel = c.gdp_conv_kernel;
            kd.causal = 1;
            kd.eps = c.rms_eps;
            const maya_block_desc kb{il, MAYA_KDA, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
            if (ops.kda(s, &kb, &kd)) return -1;
        } else if (kind == '*') {
            maya_msa_desc md{};
            md.struct_size = sizeof md;
            md.layer = il;
            md.tokens = s->rows;
            md.n_head = c.n_head;
            md.head_dim = c.head_dim;
            md.block_size = 1;
            md.top_k = c.dsa_topk;
            md.causal = 1;
            md.indexer_dim = c.dsa_head_dim;
            const maya_block_desc mb{il, MAYA_MSA, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
            if (ops.msa(s, &mb, &md)) return -1;

            maya_kv_step_desc kvd{};
            kvd.struct_size = sizeof kvd;
            kvd.layer = il;
            kvd.op = 0;
            kvd.format = c.kv_format;
            kvd.values = c.n_kv_head * c.head_dim;
            const maya_block_desc kvb{il, MAYA_KV_STEP, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
            if (ops.kv_step(s, &kvb, &kvd)) return -1;
        }

        if (kind == '-') {
            maya_epilogue_desc ed{};
            ed.struct_size = sizeof ed;
            ed.layer = il;
            ed.rows = s->rows;
            ed.cols = c.n_ff;
            ed.variant = MAYA_EPI_SCALE;
            ed.scale = c.sq_relu_clamp_scale;
            const maya_block_desc eb{il, MAYA_EPILOGUE, 1, MAYA_NO_COMBINE, MAYA_NO_NORM};
            if (ops.epilogue(s, &eb, &ed)) return -1;
            if (emit_block(MAYA_RESIDUAL_STEER_TAP, true)) return -1;
        } else if (c.has_paired_moe(il) || kind == 'E') {
            if (emit_wide_stream(true)) return -1;
            maya_epilogue_desc ed{};
            ed.struct_size = sizeof ed;
            ed.layer = il;
            ed.rows = s->rows;
            ed.cols = c.expert_ff;
            ed.variant = MAYA_EPI_SCALE;
            ed.scale = c.sq_relu_clamp_scale;
            const maya_block_desc eb{il, MAYA_EPILOGUE, 1, MAYA_NO_COMBINE, MAYA_NO_NORM};
            if (ops.epilogue(s, &eb, &ed)) return -1;
            if (emit_block(MAYA_RESIDUAL_STEER_TAP, true)) return -1;
            if (emit_block(MAYA_MOE, true)) return -1;
        }
    }
    return 0;
}

// ---- Clean-room reference math helpers for NemoChonk structural blocks ----

inline float sigmoid_f32(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + std::exp(-x));
    const float ex = std::exp(x);
    return ex / (1.0f + ex);
}

// Squared ReLU with optional soft tanh pre-clamp: (max(0, c * tanh(x / c)))^2 (asymptote c^2).
inline float squared_relu_clamped(float x, float clamp_scale) {
    if (x <= 0.0f) return 0.0f;
    const float v = clamp_scale > 0.0f ? clamp_scale * std::tanh(x / clamp_scale) : x;
    return v * v;
}

// Multi-stream wide residual read: independent per-stream sigmoid(read_logit[s]) weights (unnormalized).
inline void wide_residual_read(const float * streams, const float * read_logit, uint32_t n_streams, uint32_t n_embd,
                               float * out) {
    std::vector<float> w(n_streams, 0.0f);
    for (uint32_t s = 0; s < n_streams; ++s) w[s] = sigmoid_f32(read_logit[s]);
    for (uint32_t i = 0; i < n_embd; ++i) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < n_streams; ++s) acc += w[s] * streams[static_cast<size_t>(s) * n_embd + i];
        out[i] = acc;
    }
}

// Multi-stream wide residual write with discounted retention:
// r = 1 - max_forget * sigmoid(-retain_logit[s]), w = 2 * sigmoid(write_logit[s]).
// Default max_forget = 0.1f matches shipping NemoChonk.
inline void wide_residual_write(float * streams, const float * delta, const float * retain_logit,
                                const float * write_logit, uint32_t n_streams, uint32_t n_embd,
                                float max_forget = 0.1f) {
    for (uint32_t s = 0; s < n_streams; ++s) {
        const float r = 1.0f - max_forget * sigmoid_f32(-retain_logit[s]);
        const float w = 2.0f * sigmoid_f32(write_logit[s]);
        float * dst = streams + static_cast<size_t>(s) * n_embd;
        for (uint32_t i = 0; i < n_embd; ++i) dst[i] = r * dst[i] + w * delta[i];
    }
}

// NORMALIZED_SIGMOID top-K MoE router supporting both "score" and "logit" bias spaces.
// Weights are always normalized sigmoid(logits) scaled by routed_scale.
struct routed_expert {
    uint32_t index = 0;
    float weight = 0.0f;
};

inline std::vector<routed_expert> normalized_sigmoid_route(const float * logits, const float * biases,
                                                           uint32_t n_expert, uint32_t top_k, float routed_scale,
                                                           const std::string & router_bias_space = "score") {
    const bool logit_space = (router_bias_space == "logit");
    std::vector<float> probs(n_expert, 0.0f);
    std::vector<float> keys(n_expert, 0.0f);
    std::vector<uint32_t> ord(n_expert, 0u);
    for (uint32_t e = 0; e < n_expert; ++e) {
        const float p = sigmoid_f32(logits[e]);
        probs[e] = p;
        const float base = logit_space ? logits[e] : p;
        keys[e] = base + (biases ? biases[e] : 0.0f);
        ord[e] = e;
    }
    const uint32_t k = std::min(top_k, n_expert);
    std::partial_sort(ord.begin(), ord.begin() + k, ord.end(), [&](uint32_t a, uint32_t b) {
        return keys[a] != keys[b] ? keys[a] > keys[b] : a < b;
    });
    double wsum = 0.0;
    for (uint32_t i = 0; i < k; ++i) wsum += static_cast<double>(probs[ord[i]]);
    const float inv = wsum > 0.0 ? static_cast<float>((1.0 / wsum) * static_cast<double>(routed_scale)) : 0.0f;
    std::vector<routed_expert> out;
    out.reserve(k);
    for (uint32_t i = 0; i < k; ++i) out.push_back({ord[i], probs[ord[i]] * inv});
    return out;
}

// Single-head Gated Delta Product step with H sequential Householder updates.
// state is [v_dim x qk_dim] row-major; q is [qk_dim] (L2-normalized with eps=1e-6 and scaled by
// 1/sqrt(qk_dim)); k_hh is [H x qk_dim] (each row L2-normalized with eps=1e-6); v_hh is [H x v_dim];
// beta_hh is [H]; decay is scalar in (0, 1].
inline void gdp_householder_step(float * state, uint32_t qk_dim, uint32_t v_dim, uint32_t num_hh, float decay,
                                 const float * q, const float * k_hh, const float * v_hh, const float * beta_hh,
                                 float * out) {
    for (size_t i = 0; i < static_cast<size_t>(v_dim) * qk_dim; ++i) state[i] *= decay;
    std::vector<float> sk(v_dim, 0.0f);
    for (uint32_t h = 0; h < num_hh; ++h) {
        const float * kh = k_hh + static_cast<size_t>(h) * qk_dim;
        const float * vh = v_hh + static_cast<size_t>(h) * v_dim;
        const float b = beta_hh[h];
        for (uint32_t r = 0; r < v_dim; ++r) {
            float dot = 0.0f;
            const float * sr = state + static_cast<size_t>(r) * qk_dim;
            for (uint32_t c = 0; c < qk_dim; ++c) dot += sr[c] * kh[c];
            sk[r] = dot;
        }
        for (uint32_t r = 0; r < v_dim; ++r) {
            const float diff = b * (vh[r] - sk[r]);
            float * sr = state + static_cast<size_t>(r) * qk_dim;
            for (uint32_t c = 0; c < qk_dim; ++c) sr[c] += diff * kh[c];
        }
    }
    for (uint32_t r = 0; r < v_dim; ++r) {
        float dot = 0.0f;
        const float * sr = state + static_cast<size_t>(r) * qk_dim;
        for (uint32_t c = 0; c < qk_dim; ++c) dot += sr[c] * q[c];
        out[r] = dot;
    }
}

inline maya::kv::config make_dsa_fp8_kv_config(const real_config & c, uint64_t ring_cells) {
    maya::kv::config kc{};
    kc.n_kv_head = c.n_kv_head;
    kc.head_dim = c.head_dim;
    kc.format = static_cast<maya_kv_format>(c.kv_format);
    kc.ring_cells = ring_cells;
    return kc;
}

inline bool quant_hooks_available() {
    const auto & reg = maya::quantreg::builtin();
    return reg.find(maya::quantreg::mxfp4) != nullptr && reg.find(maya::quantreg::mxfp8) != nullptr;
}

}  // namespace maya::nemochonk
