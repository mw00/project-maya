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
#include "multi_gpu.h"
#include "quant_registry.h"
#include "side_table.h"
#else
#include "include/maya/blocks.h"
#include "include/maya/core_blocks.h"
#include "include/maya/drafter.h"
#include "include/maya/gguf_view.h"
#include "include/maya/kv_cache.h"
#include "include/maya/model_recipe.h"
#include "include/maya/multi_gpu.h"
#include "include/maya/quant_registry.h"
#include "include/maya/side_table.h"
#endif

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace maya::ds4 {

// Real GGUF weight roles for DeepSeek-V4.1-Flash (deepseek41 / deepseek4).
enum real_role : uint32_t {
    w_tok_embd = 0x26001,
    w_output_norm,
    w_output,

    w_attn_norm,
    w_ffn_norm,

    // 4-stream manifold hyper-connections (mHC).
    w_hc_attn_fn,
    w_hc_attn_base,
    w_hc_attn_scale,
    w_hc_ffn_fn,
    w_hc_ffn_base,
    w_hc_ffn_scale,

    // Compressed MLA attention projections & sinks.
    w_attn_q_a,
    w_attn_q_a_norm,
    w_attn_q_b,
    w_attn_kv,
    w_attn_kv_a_norm,
    w_attn_sinks,
    w_attn_output_a,
    w_attn_output_b,
    w_attn_output,

    // DSA compressor & indexer (on kv_source_layers / indexer.source_layers).
    w_compressor_norm,
    w_compressor_gate,
    w_compressor_kv,
    w_indexer_k_norm,
    w_indexer_proj,
    w_indexer_attn_k,
    w_indexer_attn_q_b,

    // MoE router, biases, routed experts & shared expert.
    w_ffn_gate_inp,
    w_exp_probs_b,
    w_exp_probs_b_vl,
    w_ffn_gate_up_exps,
    w_ffn_gate_exps,
    w_ffn_up_exps,
    w_ffn_down_exps,
    w_ffn_gate_shexp,
    w_ffn_up_shexp,
    w_ffn_down_shexp,

    // Engram projections (side table engram_embd stays off-RAM: bound as a
    // lazy disk-backed descriptor only, never decoded whole or uploaded to VRAM).
    w_engram_kv,
    w_engram_gate,
    w_engram_embd
};

struct real_config {
    uint32_t n_layer = 40;
    uint32_t n_embd = 5120;
    uint32_t n_head = 64;
    uint32_t n_kv_head = 1;
    uint32_t kv_lora_rank = 512;
    uint32_t q_lora_rank = 1280;
    uint32_t qk_head_dim = 512;
    uint32_t out_lora_rank = 1024;
    uint32_t out_group_count = 8;
    uint32_t n_rot = 64;
    uint32_t sliding_window = 128;
    uint32_t indexer_heads = 32;
    uint32_t indexer_dim = 128;
    uint32_t indexer_top_k = 512;
    uint32_t candidate_block_size = 8;
    uint32_t candidate_source_layer = 20;
    uint32_t candidate_top_k_blocks = 2048;
    uint32_t n_expert = 384;
    uint32_t n_expert_used = 6;
    uint32_t n_ff = 2304;
    uint32_t hc_mult = 4;
    uint32_t hc_sinkhorn_iters = 20;
    uint32_t engram_max_ngram = 4;
    uint32_t engram_heads = 8;
    uint32_t engram_head_dim = 256;
    uint32_t engram_pad_token_id = 2;
    uint32_t n_vocab = 129280;
    float rms_eps = 1e-20f;
    float hc_eps = 1e-6f;
    float rope_theta = 10000.0f;
    float compress_rope_theta = 160000.0f;
    float rope_scale_factor = 16.0f;
    uint32_t rope_orig_ctx = 65536;
    float yarn_beta_fast = 32.0f;
    float yarn_beta_slow = 1.0f;
    float expert_weights_scale = 1.5f;
    float swiglu_limit = 0.0f;
    uint8_t kv_format = MAYA_KV_MLA_FP4;
    // Prefill skip: layers after max(kv_source_layers) do not own long-range KV
    // and can skip non-last-token FFN/MoE during prefill (C 3.6).
    bool kv_only_prefill_skip = true;
    std::vector<uint32_t> compress_ratios;
    std::vector<uint32_t> engram_layers;
    std::vector<uint32_t> kv_source_layers;
    std::vector<uint32_t> indexer_source_layers;
    std::vector<int64_t> engram_embd_rows;     // aligned with engram_layers (partition rows; 0 if external side table)
    std::vector<int64_t> engram_base_offsets;  // aligned with engram_layers (row offset added to hash index)
    bool engram_shared_table = false;          // true when per_layer_token_embd.weight is shared across engram_layers
    bool engram_offsets_global = true;         // true when head_offsets are global [0..total_rows), false if per-layer
    int64_t engram_shared_rows = 0;            // total rows of shared per_layer_token_embd.weight
    int64_t engram_kv_in = 0;                  // detected from tensor if present
    int64_t engram_kv_out = 0;                 // detected from tensor if present

    bool has_engram(uint32_t il) const {
        return std::find(engram_layers.begin(), engram_layers.end(), il) != engram_layers.end();
    }
    bool is_kv_source(uint32_t il) const {
        return std::find(kv_source_layers.begin(), kv_source_layers.end(), il) != kv_source_layers.end();
    }
    bool is_indexer_source(uint32_t il) const {
        return std::find(indexer_source_layers.begin(), indexer_source_layers.end(), il) != indexer_source_layers.end();
    }
    uint32_t last_kv_source_layer() const {
        uint32_t last = 0;
        for (uint32_t l : kv_source_layers) last = std::max(last, l);
        return last;
    }
    bool is_kv_only_skip_layer(uint32_t il, uint32_t rows) const {
        // On multi-token prefill (rows > 1), layers past the last KV source layer
        // do not feed downstream KV-sharing layers so non-last-token MoE is skipped.
        return kv_only_prefill_skip && rows > 1 && !kv_source_layers.empty() && il > last_kv_source_layer();
    }
};

inline bool is_arch_name(const char * arch) {
    return arch && (std::strcmp(arch, "deepseek4") == 0 || std::strcmp(arch, "deepseek41") == 0);
}

inline bool is_real_gguf(const maya_gguf_view & g) {
    if (!g.meta_u64) return false;
    if (g.architecture && std::strcmp(g.architecture, "deepseek41") == 0) return true;
    uint64_t val = 0;
    return g.meta_u64(g.context, "deepseek41.block_count", &val) == 1;
}

inline uint32_t read_u32_or(const maya_gguf_view & g, const std::string & key, uint32_t fallback, bool required) {
    uint64_t v = 0;
    const int rc = g.meta_u64 ? g.meta_u64(g.context, key.c_str(), &v) : 0;
    if (rc == 1) {
        if (v > UINT32_MAX) throw std::runtime_error("deepseek41: key " + key + " out of range");
        return static_cast<uint32_t>(v);
    }
    if (rc < 0) throw std::runtime_error("deepseek41: invalid integer for " + key);
    if (required) throw std::runtime_error("deepseek41: missing key " + key);
    return fallback;
}

inline float read_f32_or(const maya_gguf_view & g, const std::string & key, float fallback) {
    float v = fallback;
    if (g.meta_f32 && g.meta_f32(g.context, key.c_str(), &v) == 1) return v;
    return fallback;
}

inline std::vector<uint32_t> read_u32_list(const maya_gguf_view & g, const std::string & key) {
    std::vector<uint32_t> out;
    if (!g.meta_array) return out;
    uint32_t cnt = 0;
    if (g.meta_array(g.context, key.c_str(), nullptr, 0, &cnt) != 1 || cnt == 0) return out;
    std::vector<uint64_t> raw(cnt);
    if (g.meta_array(g.context, key.c_str(), raw.data(), cnt, &cnt) != 1) return out;
    out.reserve(cnt);
    for (uint64_t v : raw) out.push_back(static_cast<uint32_t>(v));
    return out;
}

inline std::vector<uint64_t> read_u64_list(const maya_gguf_view & g, const std::string & key) {
    std::vector<uint64_t> out;
    if (!g.meta_array) return out;
    uint32_t cnt = 0;
    if (g.meta_array(g.context, key.c_str(), nullptr, 0, &cnt) != 1 || cnt == 0) return out;
    out.resize(cnt);
    if (g.meta_array(g.context, key.c_str(), out.data(), cnt, &cnt) != 1) {
        out.clear();
        return out;
    }
    out.resize(cnt);
    return out;
}

inline bool has_meta_key_prefix(const maya_gguf_view & g, const char * prefix) {
    if (g.struct_size >= offsetof(maya_gguf_view, has_key_prefix) + sizeof(g.has_key_prefix) && g.has_key_prefix) {
        return g.has_key_prefix(g.context, prefix) == 1;
    }
    return false;
}

inline bool has_tensor_named(const maya_gguf_view & g, const std::string & name, maya_gguf_tensor * out = nullptr) {
    if (!g.tensor) return false;
    maya_gguf_tensor local{};
    local.struct_size = sizeof local;
    maya_gguf_tensor * dst = out ? out : &local;
    dst->struct_size = sizeof(*dst);
    return g.tensor(g.context, name.c_str(), dst) == 1;
}

inline real_config parse_real_metadata(const maya_gguf_view & g) {
    real_config cfg{};
    const std::string p = "deepseek41.";
    cfg.n_layer = read_u32_or(g, p + "block_count", 0, true);
    if (cfg.n_layer == 0 || cfg.n_layer > 256)
        throw std::runtime_error("deepseek41: block_count out of range");
    cfg.n_embd = read_u32_or(g, p + "embedding_length", 0, true);
    cfg.n_head = read_u32_or(g, p + "attention.head_count", 0, true);
    cfg.n_kv_head = read_u32_or(g, p + "attention.head_count_kv", 1, false);
    cfg.kv_lora_rank = read_u32_or(g, p + "attention.key_length", 512, false);
    cfg.q_lora_rank = read_u32_or(g, p + "attention.q_lora_rank", cfg.kv_lora_rank, false);
    cfg.qk_head_dim = read_u32_or(g, p + "attention.qk_head_dim", cfg.kv_lora_rank, false);
    cfg.out_lora_rank = read_u32_or(g, p + "attention.output_lora_rank", 0, false);
    cfg.out_group_count = read_u32_or(g, p + "attention.output_group_count", 1, false);
    cfg.n_rot = read_u32_or(g, p + "rope.dimension_count", 64, false);
    cfg.sliding_window = read_u32_or(g, p + "attention.sliding_window", 128, false);
    cfg.indexer_heads = read_u32_or(g, p + "attention.indexer.head_count", 32, false);
    cfg.indexer_dim = read_u32_or(g, p + "attention.indexer.key_length", 128, false);
    cfg.indexer_top_k = read_u32_or(g, p + "attention.indexer.top_k", 512, false);
    cfg.candidate_block_size = read_u32_or(g, p + "attention.indexer.candidate_block_size", 8, false);
    cfg.candidate_source_layer = read_u32_or(g, p + "attention.indexer.candidate_source_layer", 0, false);
    cfg.candidate_top_k_blocks = read_u32_or(g, p + "attention.indexer.candidate_top_k_blocks", 2048, false);
    cfg.n_expert = read_u32_or(g, p + "expert_count", 0, true);
    cfg.n_expert_used = read_u32_or(g, p + "expert_used_count", 6, false);
    cfg.n_ff = read_u32_or(g, p + "expert_feed_forward_length", 0, false);
    if (cfg.n_ff == 0) cfg.n_ff = read_u32_or(g, p + "feed_forward_length", 0, true);
    cfg.hc_mult = read_u32_or(g, p + "hyper_connection.count", 4, false);
    cfg.hc_sinkhorn_iters = read_u32_or(g, p + "hyper_connection.sinkhorn_iterations", 20, false);
    cfg.hc_eps = read_f32_or(g, p + "hyper_connection.epsilon", 1e-6f);
    cfg.engram_max_ngram = read_u32_or(g, p + "engram.max_ngram_size", 0, false);
    if (cfg.engram_max_ngram == 0) cfg.engram_max_ngram = read_u32_or(g, p + "ple.ngram_size", 4, false);
    cfg.engram_heads = read_u32_or(g, p + "engram.head_count", 0, false);
    if (cfg.engram_heads == 0) cfg.engram_heads = read_u32_or(g, p + "ple.heads_per_ngram", 8, false);
    cfg.engram_head_dim = read_u32_or(g, p + "engram.head_dim", 0, false);
    if (cfg.engram_head_dim == 0) cfg.engram_head_dim = read_u32_or(g, p + "embedding_length_per_layer_input", 0, false);
    if (cfg.engram_head_dim == 0) cfg.engram_head_dim = read_u32_or(g, p + "ple.head_dim", 0, false);
    cfg.engram_pad_token_id = read_u32_or(g, p + "engram.pad_token_id", UINT32_MAX, false);
    if (cfg.engram_pad_token_id == UINT32_MAX) cfg.engram_pad_token_id = read_u32_or(g, p + "ple.pad_token_id", 2, false);
    cfg.rms_eps = read_f32_or(g, p + "attention.layer_norm_rms_epsilon", 1e-20f);
    cfg.rope_theta = read_f32_or(g, p + "rope.freq_base", 10000.0f);
    cfg.compress_rope_theta = read_f32_or(g, p + "attention.compress_rope_freq_base", cfg.rope_theta);
    cfg.rope_scale_factor = read_f32_or(g, p + "rope.scaling.factor", 1.0f);
    cfg.rope_orig_ctx = read_u32_or(g, p + "rope.scaling.original_context_length", 0, false);
    cfg.yarn_beta_fast = read_f32_or(g, p + "rope.scaling.yarn_beta_fast", 32.0f);
    cfg.yarn_beta_slow = read_f32_or(g, p + "rope.scaling.yarn_beta_slow", 1.0f);
    cfg.expert_weights_scale = read_f32_or(g, p + "expert_weights_scale", 1.5f);

    cfg.compress_ratios = read_u32_list(g, p + "attention.compress_ratios");
    cfg.engram_layers = read_u32_list(g, p + "engram.layers");
    const std::vector<uint32_t> ple_layers = read_u32_list(g, p + "ple.layers");
    if (cfg.engram_layers.empty()) {
        cfg.engram_layers = ple_layers;
    } else if (!ple_layers.empty() && cfg.engram_layers != ple_layers) {
        throw std::runtime_error("deepseek41: conflicting deepseek41.engram.layers and deepseek41.ple.layers");
    }
    cfg.kv_source_layers = read_u32_list(g, p + "attention.kv_source_layers");
    cfg.indexer_source_layers = read_u32_list(g, p + "attention.indexer.source_layers");

    // Validate engram_layers bounds and uniqueness.
    for (size_t i = 0; i < cfg.engram_layers.size(); ++i) {
        if (cfg.engram_layers[i] >= cfg.n_layer) {
            throw std::runtime_error("deepseek41: Engram/PLE layer index " + std::to_string(cfg.engram_layers[i]) +
                                     " out of range for block_count " + std::to_string(cfg.n_layer));
        }
        for (size_t j = 0; j < i; ++j) {
            if (cfg.engram_layers[i] == cfg.engram_layers[j]) {
                throw std::runtime_error("deepseek41: duplicate Engram/PLE layer index " +
                                         std::to_string(cfg.engram_layers[i]));
            }
        }
    }

    // Detect any Engram / PLE metadata or tensors so partial/unbound Engram checkpoints
    // fail loudly instead of silently binding 0 Engram layers.
    maya_gguf_tensor shared_ple{};
    const bool has_shared_ple = has_tensor_named(g, "per_layer_token_embd.weight", &shared_ple);
    std::vector<uint32_t> tensor_engram_layers;
    if (g.tensor) {
        for (uint32_t il = 0; il < cfg.n_layer; ++il) {
            const std::string ep = "blk." + std::to_string(il) + ".";
            if (has_tensor_named(g, ep + "engram_kv.weight") || has_tensor_named(g, ep + "engram_gate.weight") ||
                has_tensor_named(g, ep + "engram_embd.weight")) {
                tensor_engram_layers.push_back(il);
            }
        }
    }
    auto read_u64_fallback = [&](const std::string & primary, const std::string & fallback) {
        auto v = read_u64_list(g, primary);
        if (v.empty()) v = read_u64_list(g, fallback);
        return v;
    };
    const auto eg_mult = read_u64_fallback(p + "engram.multipliers", p + "ple.layer_multipliers");
    const auto eg_offs = read_u64_fallback(p + "engram.offsets", p + "ple.head_offsets");
    const auto eg_primes = read_u64_fallback(p + "engram.primes", p + "ple.head_vocab_sizes");
    const bool has_hash_meta = !eg_mult.empty() || !eg_offs.empty() || !eg_primes.empty();
    const bool has_engram_meta =
        has_meta_key_prefix(g, "deepseek41.engram.") || has_meta_key_prefix(g, "deepseek41.ple.") || has_hash_meta;

    if (cfg.engram_layers.empty()) {
        if (has_shared_ple || !tensor_engram_layers.empty() || has_engram_meta) {
            throw std::runtime_error(
                "deepseek41: Engram/PLE tensors or metadata present, but neither deepseek41.engram.layers "
                "nor deepseek41.ple.layers declared any Engram layers");
        }
    } else {
        if (cfg.engram_max_ngram < 2u || cfg.engram_max_ngram > 8u || cfg.engram_heads == 0u) {
            throw std::runtime_error("deepseek41: invalid Engram/PLE ngram_size or head_count");
        }
        // Infer engram_head_dim from table tensor when not explicitly stored in metadata.
        if (cfg.engram_head_dim == 0u) {
            if (has_shared_ple && shared_ple.n_dims == 2 && shared_ple.ne[0] > 0) {
                cfg.engram_head_dim = static_cast<uint32_t>(shared_ple.ne[0]);
            } else if (g.tensor) {
                for (uint32_t il : cfg.engram_layers) {
                    maya_gguf_tensor gt{};
                    if (has_tensor_named(g, "blk." + std::to_string(il) + ".engram_embd.weight", &gt) &&
                        gt.n_dims == 2 && gt.ne[0] > 0) {
                        cfg.engram_head_dim = static_cast<uint32_t>(gt.ne[0]);
                        break;
                    }
                }
            }
            if (cfg.engram_head_dim == 0u) cfg.engram_head_dim = 256u;
        }
        // Every layer carrying Engram tensors must be declared in engram_layers.
        for (uint32_t il : tensor_engram_layers) {
            if (!cfg.has_engram(il)) {
                throw std::runtime_error("deepseek41: layer " + std::to_string(il) +
                                         " carries Engram tensors but is missing from engram.layers / ple.layers");
            }
        }
    }

    // Inspect Engram tensor shapes from the GGUF header (without touching data)
    // so both Unsloth shared PLE checkpoints (per_layer_token_embd.weight + blk.{1,14}.engram_{kv,gate})
    // and layer-local checkpoints (blk.N.engram_embd.weight) bind cleanly with 0 unmapped tensors.
    cfg.engram_embd_rows.assign(cfg.engram_layers.size(), 0);
    cfg.engram_base_offsets.assign(cfg.engram_layers.size(), 0);
    if (g.tensor && !cfg.engram_layers.empty()) {
        size_t local_embd_count = 0;
        for (size_t i = 0; i < cfg.engram_layers.size(); ++i) {
            const std::string ep = "blk." + std::to_string(cfg.engram_layers[i]) + ".";
            maya_gguf_tensor kvt{};
            if (!has_tensor_named(g, ep + "engram_kv.weight", &kvt) || kvt.n_dims != 2 || kvt.ne[0] <= 0 ||
                kvt.ne[1] <= 0) {
                throw std::runtime_error("deepseek41: missing or invalid " + ep + "engram_kv.weight for Engram layer " +
                                         std::to_string(cfg.engram_layers[i]));
            }
            if (!has_tensor_named(g, ep + "engram_gate.weight")) {
                throw std::runtime_error("deepseek41: missing " + ep + "engram_gate.weight for Engram layer " +
                                         std::to_string(cfg.engram_layers[i]));
            }
            if (cfg.engram_kv_in == 0) {
                cfg.engram_kv_in = kvt.ne[0];
                cfg.engram_kv_out = kvt.ne[1];
            }
            maya_gguf_tensor gt{};
            if (has_tensor_named(g, ep + "engram_embd.weight", &gt)) {
                if (gt.n_dims != 2 || gt.ne[0] != static_cast<int64_t>(cfg.engram_head_dim) || gt.ne[1] <= 0) {
                    throw std::runtime_error("deepseek41: invalid shape for " + ep + "engram_embd.weight");
                }
                cfg.engram_embd_rows[i] = gt.ne[1];
                ++local_embd_count;
            }
        }

        const size_t n_eg = cfg.engram_layers.size();
        const size_t cols = static_cast<size_t>(cfg.engram_max_ngram - 1u) * static_cast<size_t>(cfg.engram_heads);
        if (has_shared_ple) {
            if (local_embd_count > 0) {
                throw std::runtime_error(
                    "deepseek41: ambiguous Engram tables (both per_layer_token_embd.weight and blk.N.engram_embd.weight present)");
            }
            if (shared_ple.n_dims != 2 || shared_ple.ne[0] != static_cast<int64_t>(cfg.engram_head_dim) ||
                shared_ple.ne[1] <= 0) {
                throw std::runtime_error("deepseek41: invalid shape for per_layer_token_embd.weight");
            }
            if (eg_mult.size() != n_eg * cfg.engram_max_ngram || eg_offs.size() != n_eg * cols ||
                eg_primes.size() != n_eg * cols) {
                throw std::runtime_error(
                    "deepseek41: incomplete PLE/Engram hash metadata for shared per_layer_token_embd.weight "
                    "(expected multipliers=" + std::to_string(n_eg * cfg.engram_max_ngram) +
                    ", offsets/vocab_sizes=" + std::to_string(n_eg * cols) + ")");
            }
            std::vector<int64_t> min_off(n_eg, INT64_MAX);
            std::vector<int64_t> max_end(n_eg, 0);
            for (size_t li = 0; li < n_eg; ++li) {
                for (size_t c = 0; c < cols; ++c) {
                    const uint64_t off_u = eg_offs[li * cols + c];
                    const uint64_t pr_u = eg_primes[li * cols + c];
                    if (pr_u == 0 || off_u > static_cast<uint64_t>(INT64_MAX) ||
                        pr_u > static_cast<uint64_t>(INT64_MAX) - off_u) {
                        throw std::runtime_error("deepseek41: invalid PLE/Engram head_offsets or head_vocab_sizes");
                    }
                    const int64_t off = static_cast<int64_t>(off_u);
                    const int64_t end = off + static_cast<int64_t>(pr_u);
                    if (off < min_off[li]) min_off[li] = off;
                    if (end > max_end[li]) max_end[li] = end;
                }
            }
            bool offsets_global = true;
            if (n_eg > 1u) {
                if (min_off[1] >= max_end[0]) {
                    offsets_global = true;
                    for (size_t li = 1; li < n_eg; ++li) {
                        if (min_off[li] < max_end[li - 1]) {
                            throw std::runtime_error(
                                "deepseek41: non-monotonic global PLE head_offsets across Engram layers");
                        }
                    }
                } else if (min_off[1] == 0) {
                    offsets_global = false;
                    for (size_t li = 0; li < n_eg; ++li) {
                        if (min_off[li] != 0) {
                            throw std::runtime_error(
                                "deepseek41: inconsistent per-layer PLE head_offsets (expected base 0 per layer)");
                        }
                    }
                } else {
                    throw std::runtime_error(
                        "deepseek41: ambiguous PLE head_offsets (layer 1 overlaps layer 0 partition)");
                }
            }
            cfg.engram_shared_table = true;
            cfg.engram_offsets_global = offsets_global;
            cfg.engram_shared_rows = shared_ple.ne[1];
            int64_t total_required = 0;
            if (offsets_global) {
                for (size_t li = 0; li < n_eg; ++li) {
                    cfg.engram_embd_rows[li] = max_end[li] - min_off[li];
                    cfg.engram_base_offsets[li] = 0;
                    if (max_end[li] > total_required) total_required = max_end[li];
                }
            } else {
                int64_t cursor = 0;
                for (size_t li = 0; li < n_eg; ++li) {
                    cfg.engram_embd_rows[li] = max_end[li];
                    cfg.engram_base_offsets[li] = cursor;
                    if (max_end[li] > INT64_MAX - cursor) {
                        throw std::runtime_error("deepseek41: PLE partition row count overflow");
                    }
                    cursor += max_end[li];
                }
                total_required = cursor;
            }
            if (total_required <= 0 || total_required > cfg.engram_shared_rows) {
                throw std::runtime_error(
                    "deepseek41: PLE partitions require " + std::to_string(total_required) +
                    " rows, exceeding per_layer_token_embd.weight (" + std::to_string(cfg.engram_shared_rows) +
                    " rows)");
            }
        } else if (local_embd_count > 0) {
            if (local_embd_count != n_eg) {
                throw std::runtime_error(
                    "deepseek41: incomplete Engram embedding tables (some Engram layers lack blk.N.engram_embd.weight)");
            }
            if (has_hash_meta) {
                if (eg_mult.size() != n_eg * cfg.engram_max_ngram || eg_offs.size() != n_eg * cols ||
                    eg_primes.size() != n_eg * cols) {
                    throw std::runtime_error("deepseek41: incomplete Engram hash metadata for layer-local tables");
                }
                for (size_t li = 0; li < n_eg; ++li) {
                    for (size_t c = 0; c < cols; ++c) {
                        const uint64_t off_u = eg_offs[li * cols + c];
                        const uint64_t pr_u = eg_primes[li * cols + c];
                        if (pr_u == 0 || off_u > static_cast<uint64_t>(cfg.engram_embd_rows[li]) ||
                            pr_u > static_cast<uint64_t>(cfg.engram_embd_rows[li]) - off_u) {
                            throw std::runtime_error("deepseek41: Engram offsets/primes exceed blk." +
                                                     std::to_string(cfg.engram_layers[li]) + ".engram_embd.weight rows");
                        }
                    }
                }
            }
        } else if (has_hash_meta) {
            throw std::runtime_error(
                "deepseek41: Engram/PLE hash metadata present but neither per_layer_token_embd.weight "
                "nor blk.N.engram_embd.weight was found");
        }
    }
    if (cfg.engram_head_dim == 0u) cfg.engram_head_dim = 256u;

    uint32_t vocab = read_u32_or(g, p + "vocab_size", 0, false);
    if (vocab == 0 && g.meta_array) {
        uint32_t cnt = 0;
        if (g.meta_array(g.context, "tokenizer.ggml.tokens", nullptr, 0, &cnt) == 1) vocab = cnt;
    }
    cfg.n_vocab = vocab ? vocab : 129280u;

    if (cfg.n_embd == 0 || cfg.n_head == 0 || cfg.kv_lora_rank == 0 || cfg.q_lora_rank == 0)
        throw std::runtime_error("deepseek41: invalid MLA dimensions");
    if (cfg.out_lora_rank > 0 && (cfg.out_group_count == 0 || (cfg.n_head % cfg.out_group_count) != 0))
        throw std::runtime_error("deepseek41: invalid output_group_count (must be positive and divide attention.head_count)");
    if (cfg.n_expert == 0 || cfg.n_expert_used == 0 || cfg.n_expert_used > cfg.n_expert || cfg.n_ff == 0)
        throw std::runtime_error("deepseek41: invalid MoE dimensions");
    if (cfg.hc_mult != 0 && (cfg.hc_mult < 2 || cfg.hc_mult > 8))
        throw std::runtime_error("deepseek41: invalid hyper_connection.count");

    const char * kv_s = nullptr;
    uint32_t kv_len = 0;
    if (g.meta_str && g.meta_str(g.context, (p + "kv_format").c_str(), &kv_s, &kv_len) == 1) {
        const int parsed = maya::recipe::parse_kv_format(kv_s, kv_len);
        if (parsed != MAYA_KV_MLA_FP4 && parsed != MAYA_KV_MLA_FP8 && parsed != MAYA_KV_F16)
            throw std::runtime_error("deepseek41: unsupported kv_format (expected mla_fp4, mla_fp8 or f16)");
        cfg.kv_format = static_cast<uint8_t>(parsed);
    }
    return cfg;
}

inline int bind_real_layer(const real_config & c, maya_binder & b) {
    if (!b.tensor || b.layer >= c.n_layer) return -1;
    const uint32_t il = b.layer;
    const int req = b.required != 0 ? 1 : 0;
    const int64_t E = c.n_embd;
    const int64_t H = c.n_head;
    const int64_t KVR = c.kv_lora_rank;
    const int64_t QR = c.q_lora_rank;
    const int64_t QB_OUT = H * static_cast<int64_t>(c.qk_head_dim);
    const int64_t NE = c.n_expert;
    const int64_t FF = c.n_ff;
    const int64_t HC = c.hc_mult > 0 ? c.hc_mult : 4;
    const int64_t HC_OUT = HC * HC + 2 * HC;  // 4*4 + 2*4 = 24 for 4-stream mHC
    const int64_t V = c.n_vocab;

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

    if (il == 0) {
        if (req2(w_tok_embd, "token_embd.weight", E, V, req) < 0) return -1;
        if (req1(w_output_norm, "output_norm.weight", E, req) < 0) return -1;
        if (req2(w_output, "output.weight", E, V, 0) < 0) return -1;
    }

    const std::string p = "blk." + std::to_string(il) + ".";
    if (req1(w_attn_norm, p + "attn_norm.weight", E, req) < 0) return -1;
    if (req1(w_ffn_norm, p + "ffn_norm.weight", E, req) < 0) return -1;

    // 4-stream mHC tensors.
    if (c.hc_mult > 1) {
        if (req2(w_hc_attn_fn, p + "hc_attn_fn.weight", HC * E, HC_OUT, 0, 1) < 0) return -1;
        if (req1(w_hc_attn_base, p + "hc_attn_base.weight", HC_OUT, 0) < 0) return -1;
        if (req1(w_hc_attn_scale, p + "hc_attn_scale.weight", 3, 0) < 0) return -1;
        if (req2(w_hc_ffn_fn, p + "hc_ffn_fn.weight", HC * E, HC_OUT, 0, 1) < 0) return -1;
        if (req1(w_hc_ffn_base, p + "hc_ffn_base.weight", HC_OUT, 0) < 0) return -1;
        if (req1(w_hc_ffn_scale, p + "hc_ffn_scale.weight", 3, 0) < 0) return -1;
    }

    // MLA projections, sinks, and factored (output_a + output_b) or fused output.
    if (req2(w_attn_q_a, p + "attn_q_a.weight", E, QR, req) < 0) return -1;
    if (req1(w_attn_q_a_norm, p + "attn_q_a_norm.weight", QR, req) < 0) return -1;
    if (req2(w_attn_q_b, p + "attn_q_b.weight", QR, QB_OUT, req) < 0) return -1;
    {
        const int rc = req2(w_attn_kv, p + "attn_kv.weight", E, KVR, 0);
        if (rc < 0) return -1;
        if (rc == 0 && req2(w_attn_kv, p + "attn_kv_a_mqa.weight", E, KVR, req) < 0) return -1;
    }
    if (req1(w_attn_kv_a_norm, p + "attn_kv_a_norm.weight", KVR, req) < 0) return -1;
    if (req1(w_attn_sinks, p + "attn_sinks.weight", H, 0) < 0) return -1;

    if (c.out_lora_rank > 0) {
        if (c.out_group_count == 0u || (static_cast<uint64_t>(H) % static_cast<uint64_t>(c.out_group_count)) != 0ull) {
            return -1;
        }
        const uint64_t heads_per_grp = static_cast<uint64_t>(H) / static_cast<uint64_t>(c.out_group_count);
        const uint64_t oa_in_u64     = heads_per_grp * static_cast<uint64_t>(KVR);
        const uint64_t oa_out_u64    = static_cast<uint64_t>(c.out_group_count) * static_cast<uint64_t>(c.out_lora_rank);
        if (oa_in_u64 == 0ull || oa_out_u64 == 0ull ||
            oa_in_u64 > static_cast<uint64_t>(INT64_MAX) || oa_out_u64 > static_cast<uint64_t>(INT64_MAX)) {
            return -1;
        }
        const int64_t oa_in  = static_cast<int64_t>(oa_in_u64);
        const int64_t oa_out = static_cast<int64_t>(oa_out_u64);
        const int rc = req2(w_attn_output_a, p + "attn_output_a.weight", oa_in, oa_out, 0);
        if (rc < 0) return -1;
        if (rc > 0) {
            if (req2(w_attn_output_b, p + "attn_output_b.weight", oa_out, E, req) < 0) return -1;
        } else {
            if (req2(w_attn_output, p + "attn_output.weight", H * KVR, E, req) < 0) return -1;
        }
    } else {
        if (req2(w_attn_output, p + "attn_output.weight", H * KVR, E, req) < 0) return -1;
    }

    // DSA compressor & indexer on source layers.
    if (c.is_kv_source(il)) {
        if (req1(w_compressor_norm, p + "attn_compressor_norm.weight", KVR, 0) < 0) return -1;
        if (req2(w_compressor_gate, p + "attn_compressor_gate.weight", E, KVR, 0) < 0) return -1;
        if (req2(w_compressor_kv, p + "attn_compressor_kv.weight", E, KVR, 0) < 0) return -1;
    }
    if (c.is_indexer_source(il)) {
        const int64_t IH = c.indexer_heads;
        const int64_t ID = c.indexer_dim;
        if (req1(w_indexer_k_norm, p + "indexer.k_norm.weight", ID, 0) < 0) return -1;
        if (req2(w_indexer_proj, p + "indexer.proj.weight", E, IH, req) < 0) return -1;
        if (req2(w_indexer_attn_k, p + "indexer.attn_k.weight", KVR, ID, 0) < 0) return -1;
        if (req2(w_indexer_attn_q_b, p + "indexer.attn_q_b.weight", QR, IH * ID, req) < 0) return -1;
    }

    // Engram layer projections. engram_embd.weight / per_layer_token_embd.weight stays a
    // lazy descriptor only (never decoded whole into RAM or uploaded to VRAM; rows stream on demand).
    if (c.has_engram(il)) {
        const uint32_t ngram_orders = c.engram_max_ngram > 1 ? (c.engram_max_ngram - 1u) : 1u;
        const int64_t def_in = static_cast<int64_t>(ngram_orders) * static_cast<int64_t>(c.engram_heads) *
                               static_cast<int64_t>(c.engram_head_dim);
        const int64_t def_out = (HC + 1) * E;
        const int64_t engram_in = c.engram_kv_in > 0 ? c.engram_kv_in : def_in;
        const int64_t engram_out = c.engram_kv_out > 0 ? c.engram_kv_out : def_out;
        if (req2(w_engram_kv, p + "engram_kv.weight", engram_in, engram_out, req, 1) < 0) return -1;
        if (req2(w_engram_gate, p + "engram_gate.weight", E, HC, req, 1) < 0) return -1;
        if (c.engram_shared_table) {
            if (req2(w_engram_embd, "per_layer_token_embd.weight", static_cast<int64_t>(c.engram_head_dim),
                     c.engram_shared_rows, req, 0) < 0)
                return -1;
        } else {
            for (size_t i = 0; i < c.engram_layers.size(); ++i) {
                if (c.engram_layers[i] == il && i < c.engram_embd_rows.size() && c.engram_embd_rows[i] > 0) {
                    if (req2(w_engram_embd, p + "engram_embd.weight", static_cast<int64_t>(c.engram_head_dim),
                             c.engram_embd_rows[i], req, 0) < 0)
                        return -1;
                    break;
                }
            }
        }
    }

    // MoE router, biases, routed experts and shared expert.
    if (req2(w_ffn_gate_inp, p + "ffn_gate_inp.weight", E, NE, req) < 0) return -1;
    if (req1(w_exp_probs_b, p + "exp_probs_b.bias", NE, req) < 0) return -1;
    if (req1(w_exp_probs_b_vl, p + "exp_probs_b_vl.bias", NE, 0) < 0) return -1;
    const int gu_rc = req3(w_ffn_gate_up_exps, p + "ffn_gate_up_exps.weight", E, 2 * FF, NE, 0);
    if (gu_rc < 0) return -1;
    if (gu_rc == 0) {
        if (req3(w_ffn_gate_exps, p + "ffn_gate_exps.weight", E, FF, NE, req) < 0) return -1;
        if (req3(w_ffn_up_exps, p + "ffn_up_exps.weight", E, FF, NE, req) < 0) return -1;
    }
    if (req3(w_ffn_down_exps, p + "ffn_down_exps.weight", FF, E, NE, req) < 0) return -1;
    if (req2(w_ffn_gate_shexp, p + "ffn_gate_shexp.weight", E, FF, req) < 0) return -1;
    if (req2(w_ffn_up_shexp, p + "ffn_up_shexp.weight", E, FF, req) < 0) return -1;
    if (req2(w_ffn_down_shexp, p + "ffn_down_shexp.weight", FF, E, req) < 0) return -1;
    return 0;
}

inline int forward_real_graph(const real_config & c, maya_step * s, const maya_ops_v1 & ops) {
    if (!s || s->struct_size < sizeof(*s) || !ops.block || !ops.norm_rope || !ops.mla || !ops.kv_step ||
        !ops.epilogue || s->rows == 0 || s->first > s->end || s->end > c.n_layer)
        return -1;
    for (uint32_t il = s->first; il < s->end; ++il) {
        auto emit_block = [&](uint32_t kind, bool ffn) {
            const maya_block_desc b{il, kind, ffn ? 1u : 0u, MAYA_NO_COMBINE, MAYA_NO_NORM};
            return ops.block(s, &b);
        };
        if (emit_block(MAYA_LAYER_BEGIN, false)) return -1;
        if (c.has_engram(il) && emit_block(MAYA_PLE, false)) return -1;

        maya_norm_rope_desc nd{};
        nd.struct_size = sizeof nd;
        nd.layer = il;
        nd.rows = s->rows;
        nd.cols = c.n_embd;
        nd.norm_kind = MAYA_NORM_RMS;
        nd.rope_kind = MAYA_ROPE_YARN;
        nd.partial_rotary_dim = c.n_rot;
        nd.hc_streams = c.hc_mult;
        nd.eps = c.rms_eps;
        nd.rope_theta = c.rope_theta;
        nd.rope_freq_scale = 1.0f;
        nd.scale = 1.0f;
        const maya_block_desc nb{il, MAYA_NORM_ROPE, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
        if (ops.norm_rope(s, &nb, &nd)) return -1;

        if (c.hc_mult > 1 && ops.hc_stream) {
            maya_hc_stream_desc hd{};
            hd.struct_size = sizeof hd;
            hd.layer = il;
            hd.rows = s->rows;
            hd.n_embd = c.n_embd;
            hd.streams = c.hc_mult;
            hd.kind = MAYA_HC_STREAM_COMBINE;
            hd.target_stream = 0;
            const maya_block_desc hb{il, MAYA_HC_STREAM, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
            if (ops.hc_stream(s, &hb, &hd)) return -1;
        }

        // Compressed MLA + DSA indexer descriptor.
        maya_mla_desc md{};
        md.struct_size = sizeof md;
        md.layer = il;
        md.tokens = s->rows;
        md.n_head = c.n_head;
        md.qk_nope_dim = c.qk_head_dim;
        md.qk_rope_dim = c.n_rot;
        md.v_head_dim = c.kv_lora_rank;
        md.kv_lora_rank = c.kv_lora_rank;
        md.causal = 1;
        const maya_block_desc mb{il, MAYA_MLA, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
        if (ops.mla(s, &mb, &md)) return -1;

        maya_kv_step_desc kd{};
        kd.struct_size = sizeof kd;
        kd.layer = il;
        kd.op = 0;
        kd.format = c.kv_format;
        kd.values = c.kv_lora_rank;
        const maya_block_desc kb{il, MAYA_KV_STEP, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
        if (ops.kv_step(s, &kb, &kd)) return -1;

        // C 3.6 kv_only prefill skip: on layers past the last KV-sharing source,
        // only the last row's FFN/MoE output is observable on multi-token prefill.
        const uint32_t ffn_rows = c.is_kv_only_skip_layer(il, s->rows) ? 1u : s->rows;
        maya_epilogue_desc ed{};
        ed.struct_size = sizeof ed;
        ed.layer = il;
        ed.rows = ffn_rows;
        ed.cols = c.n_ff;
        ed.variant = MAYA_EPI_SWIGLU;
        ed.scale = 1.0f;
        const maya_block_desc eb{il, MAYA_EPILOGUE, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
        if (ops.epilogue(s, &eb, &ed)) return -1;

        if (emit_block(MAYA_RESIDUAL_STEER_TAP, true)) return -1;
        if (emit_block(MAYA_MOE, true)) return -1;
    }
    return 0;
}

// ---- Wave W6 hooks: Engram MXFP8 side-table, lookahead prefetch, helper GPU,
//      compressed MLA KV, MXFP4/EXL3 quant, batched --parallel verify --------
inline maya::side::table_desc make_engram_table_desc(uint64_t rows, uint32_t values, float scale = 1.0f) {
    maya::side::table_desc td{};
    td.struct_size = sizeof td;
    td.kind = 2;  // Engram family tag.
    td.type = maya::side::row_mxfp8;
    td.rows = rows;
    td.values = values;
    td.encoded = static_cast<uint32_t>(maya::side::row_bytes(maya::side::row_mxfp8, values));
    td.scale = scale;
    td.flags = 1u;  // Bit 0: caller requests O_DIRECT direct I/O when available.
    return td;
}

inline maya::kv::config make_mla_kv_config(const real_config & c, uint64_t ring_cells, bool spill_enabled = false,
                                           uint64_t spill_limit = 0) {
    maya::kv::config kc{};
    kc.n_kv_head = 1;
    kc.head_dim = c.kv_lora_rank;
    kc.format = static_cast<maya_kv_format>(c.kv_format);
    kc.ring_cells = ring_cells;
    kc.spill_enabled = spill_enabled;
    kc.spill_limit_bytes = spill_limit;
    return kc;
}

struct lookahead_plan {
    uint32_t layer = 0;
    std::vector<uint32_t> prefetch_experts;
};

// Lookahead prefetch (C 2.5): picks top-K experts from predicted next-layer router
// heat scores to pre-stage during the current layer's attention.
inline lookahead_plan plan_lookahead_prefetch(uint32_t next_layer, const float * heat_scores, uint32_t n_expert,
                                              uint32_t k) {
    lookahead_plan lp{};
    lp.layer = next_layer;
    if (!heat_scores || n_expert == 0 || k == 0) return lp;
    std::vector<uint32_t> ord(n_expert);
    for (uint32_t i = 0; i < n_expert; ++i) ord[i] = i;
    const uint32_t take = std::min(k, n_expert);
    std::partial_sort(ord.begin(), ord.begin() + take, ord.end(), [&](uint32_t a, uint32_t b) {
        return heat_scores[a] != heat_scores[b] ? heat_scores[a] > heat_scores[b] : a < b;
    });
    lp.prefetch_experts.assign(ord.begin(), ord.begin() + take);
    return lp;
}

// Batched verify under --parallel (C 4.10): verifies N independent draft streams
// with per-sequence rollback counts.
struct parallel_verify_item {
    uint32_t seq_id = 0;
    std::vector<uint32_t> drafts;
    std::vector<int32_t> model_argmax;  // drafts.size() + 1
    uint32_t accepted = 0;
    std::vector<uint32_t> emitted;
};

inline void run_batched_parallel_verify(std::vector<maya::draft::Drafter *> & drafters,
                                        std::vector<parallel_verify_item> & batch) {
    if (drafters.size() != batch.size()) throw std::invalid_argument("deepseek41: parallel verify batch mismatch");
    for (size_t i = 0; i < batch.size(); ++i) {
        auto & item = batch[i];
        item.emitted.assign(item.drafts.size() + 1u, 0u);
        const uint32_t n_emit = drafters[i]->verify(
            item.drafts.data(), static_cast<uint32_t>(item.drafts.size()), item.model_argmax.data(),
            &item.accepted, item.emitted.data(), static_cast<uint32_t>(item.emitted.size()));
        item.emitted.resize(n_emit);
    }
}

inline bool quant_hooks_available() {
    const auto & reg = maya::quantreg::builtin();
    return reg.find(maya::quantreg::nvfp4) != nullptr && reg.find(maya::quantreg::exl3) != nullptr &&
           reg.find(maya::quantreg::mxfp8) != nullptr && reg.find(maya::quantreg::iq1_s) != nullptr;
}

}  // namespace maya::ds4
