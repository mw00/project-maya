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
#include "variant_validate.h"
#include "vision_lend.h"
#else
#include "include/maya/blocks.h"
#include "include/maya/core_blocks.h"
#include "include/maya/drafter.h"
#include "include/maya/gguf_view.h"
#include "include/maya/kv_cache.h"
#include "include/maya/model_recipe.h"
#include "include/maya/multi_gpu.h"
#include "include/maya/quant_registry.h"
#include "include/maya/variant_validate.h"
#include "include/maya/vision_lend.h"
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace maya::glm53 {

enum class variant_kind : uint32_t {
    flash = 0,     // GLM-5.3-Flash (glm5-next: 3:1 KDA + MLA/DSA, 4-stream mHC, DFlash2, GLM ViT)
    dense744b = 1  // GLM-5.3 744B (glm-dsa: all MLA/DSA, GGUF-in-place, text-only, conditional TP=3)
};

// Real GGUF weight roles for GLM-5.3-Flash (glm5-next) and GLM-5.3 744B (glm-dsa).
enum real_role : uint32_t {
    w_tok_embd = 0x27001,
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

    // KDA recurrent attention (glm5-next layers with head_count_kv[l] == 0).
    w_kda_q,
    w_kda_k,
    w_kda_v,
    w_kda_out,
    w_kda_conv_q,
    w_kda_conv_k,
    w_kda_conv_v,
    w_kda_f_a,
    w_kda_f_b,
    w_kda_beta,
    w_kda_a,
    w_kda_dt_bias,
    w_kda_g_a,
    w_kda_g_b,
    w_kda_norm,

    // MLA + DSA indexer attention (glm5-next layers with head_count_kv[l] > 0; all glm-dsa layers).
    w_mla_q_a,
    w_mla_q_a_norm,
    w_mla_q_b,
    w_mla_kv_a_mqa,
    w_mla_kv_a_norm,
    w_mla_k_b,
    w_mla_v_b,
    w_mla_out,
    w_idx_k_norm,
    w_idx_k_norm_bias,
    w_idx_proj,
    w_idx_attn_k,
    w_idx_attn_q_b,
    w_idx_comp_gate,
    w_idx_comp_ape,

    // Dense lead FFN (layers < leading_dense_block_count).
    w_ffn_gate,
    w_ffn_up,
    w_ffn_down,

    // MoE router, biases, routed experts & shared expert.
    w_ffn_gate_inp,
    w_exp_probs_b,
    w_ffn_gate_up_exps,
    w_ffn_gate_exps,
    w_ffn_up_exps,
    w_ffn_down_exps,
    w_ffn_gate_shexp,
    w_ffn_up_shexp,
    w_ffn_down_shexp,

    // Optional MTP NextN block (blk.<n_layer-1>.nextn.*).
    w_nextn_eh_proj,
    w_nextn_enorm,
    w_nextn_hnorm,
    w_nextn_shared_head_norm
};

struct real_config {
    variant_kind variant = variant_kind::flash;
    std::string prefix = "glm5-next";
    uint32_t n_layer = 45;
    uint32_t leading_dense_blocks = 3;
    uint32_t n_embd = 4096;
    uint32_t n_head = 64;
    uint32_t kda_head_dim = 128;
    uint32_t ssm_conv_kernel = 4;
    uint32_t mla_key_dim = 512;
    uint32_t mla_key_dim_mla = 256;
    uint32_t mla_val_dim_mla = 256;
    uint32_t q_lora_rank = 1536;
    uint32_t kv_lora_rank = 512;
    uint32_t indexer_heads = 32;
    uint32_t indexer_key_dim = 128;
    uint32_t indexer_kpool = 4;
    uint32_t indexer_top_k = 2048;
    uint32_t hc_mult = 4;
    uint32_t hc_sinkhorn_iters = 20;
    uint32_t n_expert = 288;
    uint32_t n_expert_used = 8;
    uint32_t n_ff_dense = 12288;
    uint32_t n_ff = 2048;
    uint32_t n_shared_ff = 2048;
    uint32_t n_rot = 0;  // 0 on glm5-next (NoPE); 64 on glm-dsa 744B
    uint32_t n_vocab = 154880;
    uint32_t nextn_predict_layers = 0;
    bool has_nextn_block = false;
    bool gguf_in_place = false;
    bool expert_weights_norm = true;
    bool idx_select_tail = true;
    float rms_eps = 1e-5f;
    float norm_eps = 1e-5f;
    float hc_eps = 1e-6f;
    float kda_gate_lower_bound = -5.0f;
    float expert_weights_scale = 1.0f;
    float swiglu_clamp_exp = 7.0f;
    float swiglu_clamp_shexp = 7.0f;
    uint8_t kv_format = MAYA_KV_MLA_FP8;
    // Explicit metadata presence flags (defaults alone are insufficient evidence for H1).
    bool has_explicit_n_layer = false;
    bool has_explicit_n_embd = false;
    bool has_explicit_n_head = false;
    bool has_explicit_n_expert = false;
    // Per-layer KV head count: 0 -> KDA recurrent layer; >0 -> MLA/DSA layer.
    std::vector<uint32_t> head_count_kv;

    bool is_nextn_layer(uint32_t il) const {
        return has_nextn_block && n_layer > 0 && il + 1 == n_layer;
    }

    uint32_t trunk_layers() const {
        return (has_nextn_block && n_layer > 0) ? (n_layer - 1u) : n_layer;
    }

    uint32_t kda_inner_dim() const {
        return n_head * kda_head_dim;
    }

    bool layer_is_kda(uint32_t il) const {
        if (variant == variant_kind::dense744b || is_nextn_layer(il)) return false;
        if (il < head_count_kv.size()) return head_count_kv[il] == 0;
        return (il % 4u) != 3u;
    }

    bool layer_is_dense(uint32_t il) const {
        return !is_nextn_layer(il) && il < leading_dense_blocks;
    }

    uint32_t kda_layer_count() const {
        uint32_t n = 0;
        for (uint32_t i = 0; i < n_layer; ++i) {
            if (layer_is_kda(i)) ++n;
        }
        return n;
    }

    uint32_t mla_layer_count() const {
        uint32_t n = 0;
        for (uint32_t i = 0; i < n_layer; ++i) {
            if (!layer_is_kda(i) && !is_nextn_layer(i)) ++n;
        }
        return n;
    }
};

inline bool is_arch_name(const char * arch) {
    if (!arch) return false;
    if (std::strcmp(arch, "glm53") == 0 ||
        std::strcmp(arch, "glm5-next") == 0 ||
        std::strcmp(arch, "glm5next") == 0) {
        return true;
    }
#ifdef Q4_UNIT_TEST_FIXTURE_MODULE
    if (std::strcmp(arch, "glm-dsa") == 0) return true;
#endif
    return false;
}

inline bool is_real_gguf(const maya_gguf_view & g) {
    if (g.architecture && (std::strcmp(g.architecture, "glm5-next") == 0 ||
                           std::strcmp(g.architecture, "glm5next") == 0 ||
                           std::strcmp(g.architecture, "glm-dsa") == 0 ||
                           std::strcmp(g.architecture, "glm_dsa") == 0)) {
        return true;
    }
    if (!g.meta_u64) return false;
    uint64_t v = 0;
    if (g.meta_u64(g.context, "glm5-next.block_count", &v) != 0) return true;
    if (g.meta_u64(g.context, "glm5next.block_count", &v) != 0) return true;
    if (g.meta_u64(g.context, "glm-dsa.block_count", &v) != 0) return true;
    if (g.meta_u64(g.context, "glm_dsa.block_count", &v) != 0) return true;
#ifndef Q4_UNIT_TEST_FIXTURE_MODULE
    if (g.meta_u64(g.context, "glm53.block_count", &v) != 0) return true;
#endif
    return false;
}

inline uint64_t read_u64(const maya_gguf_view & g, const std::string & pfx, const char * key, uint64_t fallback,
                         bool * found_out = nullptr) {
    if (found_out) *found_out = false;
    if (!g.meta_u64) return fallback;
    uint32_t out = 0;
    bool present = false;
    std::string err;
    if (!maya::variant::read_strict_u32_key(g, pfx + "." + key, false, out, present, err)) {
        throw std::invalid_argument("glm53: " + err);
    }
    if (present) {
        if (found_out) *found_out = true;
        return out;
    }
    return fallback;
}

inline float read_f32(const maya_gguf_view & g, const std::string & pfx, const char * key, float fallback) {
    if (!g.meta_f32) return fallback;
    float out = 0.0f;
    const std::string full = pfx + "." + key;
    if (g.meta_f32(g.context, full.c_str(), &out) == 1) return out;
    return fallback;
}

inline bool has_tensor(const maya_gguf_view & g, const std::string & name) {
    return maya::variant::view_has_tensor(g, name);
}

inline real_config parse_real_metadata(const maya_gguf_view & g) {
    real_config cfg{};
    const bool has_any_dsa = maya::variant::has_any_glm_dsa_metadata(g);
    const std::vector<std::string> flash_pfxs = {"glm5-next", "glm5next", "glm53"};

    bool has_any_flash = false;
    for (const auto & fp : flash_pfxs) {
        if (maya::variant::view_has_any_key(g, fp + ".block_count") ||
            maya::variant::view_has_any_key(g, fp + ".embedding_length") ||
            maya::variant::view_has_any_key(g, fp + ".expert_count")) {
            has_any_flash = true;
            break;
        }
    }
    if (has_any_dsa && has_any_flash) {
        throw std::invalid_argument("glm53: contradictory metadata prefixes (both glm-dsa and glm5-next/glm5next/glm53 present)");
    }

#ifndef Q4_UNIT_TEST_FIXTURE_MODULE
    if (has_any_dsa) {
        throw std::invalid_argument(
            "GLM-5.3 (744B / glm-dsa) is out of scope and retired in v2.0.0; only GLM-5.3-Flash "
            "(45 trunk layers / 4096 dim / 288 experts) is supported. "
            "Use v1.2.45 (https://github.com/mw00/MayaEngine/releases/tag/v1.2.45). Your files remain intact.");
    }
    const bool is_dsa = false;
#else
    const bool is_dsa = has_any_dsa;
#endif

    std::vector<std::string> active_pfxs;
    if (is_dsa) {
        cfg.variant = variant_kind::dense744b;
        cfg.prefix = "glm-dsa";
        cfg.n_layer = 0;
        cfg.n_expert = 0;
        cfg.n_rot = 64;
        cfg.gguf_in_place = true;
        active_pfxs = {"glm-dsa"};
    } else {
        cfg.variant = variant_kind::flash;
        cfg.prefix = "glm5-next";
        for (const auto & fp : flash_pfxs) {
            if (maya::variant::view_has_any_key(g, fp + ".block_count")) {
                cfg.prefix = fp;
                break;
            }
        }
        cfg.n_layer = 0;
        cfg.n_expert = 0;
        cfg.n_rot = 0;
        cfg.gguf_in_place = false;
        active_pfxs = flash_pfxs;
    }

    auto read_alias_u32 = [&](const char * suffix, uint32_t fallback, bool allow_uniform_arr,
                              bool * found_out = nullptr) -> uint32_t {
        uint32_t val = fallback;
        bool found = false;
        std::string err;
        if (!maya::variant::read_strict_aliased_u32(g, active_pfxs, {suffix}, suffix, allow_uniform_arr,
                                                    val, found, err)) {
            throw std::invalid_argument("glm53: " + err);
        }
        if (found_out) *found_out = found;
        return found ? val : fallback;
    };

    const std::string & p = cfg.prefix;
    cfg.n_layer = read_alias_u32("block_count", 0, false, &cfg.has_explicit_n_layer);
    cfg.leading_dense_blocks = read_alias_u32("leading_dense_block_count", 3, false);
    cfg.n_embd = read_alias_u32("embedding_length", 0, false, &cfg.has_explicit_n_embd);
    cfg.n_head = read_alias_u32("attention.head_count", 0, true, &cfg.has_explicit_n_head);
    cfg.kda_head_dim = read_alias_u32("kda.head_dim", 128, false);
    cfg.ssm_conv_kernel = read_alias_u32("ssm.conv_kernel", 4, false);
    cfg.mla_key_dim = read_alias_u32("attention.key_length", 512, false);
    cfg.mla_key_dim_mla = read_alias_u32("attention.key_length_mla", 256, false);
    cfg.mla_val_dim_mla = read_alias_u32("attention.value_length_mla", 256, false);
    cfg.q_lora_rank = read_alias_u32("attention.q_lora_rank", 1536, false);
    cfg.kv_lora_rank = read_alias_u32("attention.kv_lora_rank", 512, false);
    cfg.indexer_heads = read_alias_u32("attention.indexer.head_count", 32, false);
    cfg.indexer_key_dim = read_alias_u32("attention.indexer.key_length", 128, false);
    cfg.indexer_kpool = read_alias_u32("attention.indexer.kpool", 4, false);
    cfg.indexer_top_k = read_alias_u32("attention.indexer.top_k", 2048, false);
    cfg.hc_mult = read_alias_u32("hyper_connection.count", is_dsa ? 1 : 4, false);
    cfg.hc_sinkhorn_iters = read_alias_u32("hyper_connection.sinkhorn_iterations", 20, false);
    cfg.n_expert = read_alias_u32("expert_count", 0, false, &cfg.has_explicit_n_expert);
    cfg.n_expert_used = read_alias_u32("expert_used_count", 8, false);
    cfg.n_ff = read_alias_u32("expert_feed_forward_length", 2048, false);
    cfg.n_ff_dense = read_alias_u32("feed_forward_length", cfg.n_ff, false);
    const uint32_t sh_cnt = read_alias_u32("expert_shared_count", 1, false);
    cfg.n_shared_ff = read_alias_u32("expert_shared_feed_forward_length",
                                     cfg.n_ff * std::max<uint32_t>(1u, sh_cnt), false);
    cfg.n_rot = read_alias_u32("rope.dimension_count", cfg.n_rot, false);
    cfg.n_vocab = read_alias_u32("vocab_size", 154880, false);
    cfg.nextn_predict_layers = read_alias_u32("nextn_predict_layers", 0, false);
    auto read_alias_bool = [&](const char * suffix, bool fallback) -> bool {
        const bool has_mb =
            g.struct_size >= offsetof(maya_gguf_view, meta_bool) + sizeof(g.meta_bool) && g.meta_bool != nullptr;
        bool found = false;
        bool val = fallback;
        for (const auto & pfx : active_pfxs) {
            const std::string full = pfx + "." + suffix;
            if (has_mb) {
                int bv = 0;
                const int brc = g.meta_bool(g.context, full.c_str(), &bv);
                if (brc == 1) {
                    const bool b = (bv != 0);
                    if (found && b != val) {
                        throw std::invalid_argument(std::string("glm53: contradictory boolean values for ") + suffix);
                    }
                    val = b;
                    found = true;
                    continue;
                }
                if (brc == 0) continue;
            }
            uint64_t uv = 0;
            const int urc = g.meta_u64 ? g.meta_u64(g.context, full.c_str(), &uv) : 0;
            if (urc == 1) {
                const bool b = (uv != 0);
                if (found && b != val) {
                    throw std::invalid_argument(std::string("glm53: contradictory boolean/int values for ") + suffix);
                }
                val = b;
                found = true;
            } else if (urc < 0) {
                throw std::invalid_argument("glm53: invalid boolean metadata key '" + full + "'");
            }
        }
        return found ? val : fallback;
    };

    cfg.expert_weights_norm = read_alias_bool("expert_weights_norm", true);
    const bool tail_fb = read_alias_bool("attention.indexer.select_tail", true);
    cfg.idx_select_tail = read_alias_bool("attention.indexer.kpool_select_tail", tail_fb);
    cfg.rms_eps = read_f32(g, p, "attention.layer_norm_rms_epsilon", 1e-5f);
    cfg.norm_eps = read_f32(g, p, "attention.layer_norm_epsilon", cfg.rms_eps);
    cfg.hc_eps = read_f32(g, p, "hyper_connection.epsilon", 1e-6f);
    cfg.kda_gate_lower_bound = read_f32(g, p, "kda.gate_lower_bound", -5.0f);
    cfg.expert_weights_scale = read_f32(g, p, "expert_weights_scale", 1.0f);
    cfg.swiglu_clamp_exp = read_f32(g, p, "swiglu_clamp_exp", 7.0f);
    cfg.swiglu_clamp_shexp = read_f32(g, p, "swiglu_clamp_shexp", cfg.swiglu_clamp_exp);
    cfg.kv_format = MAYA_KV_MLA_FP8;

    // Phase 5B H1: Defaults alone are insufficient evidence; require explicit dimensions.
    if (!cfg.has_explicit_n_layer || !cfg.has_explicit_n_embd || !cfg.has_explicit_n_head ||
        !cfg.has_explicit_n_expert || cfg.n_layer == 0 || cfg.n_embd == 0 || cfg.n_head == 0 || cfg.n_expert == 0) {
        throw std::invalid_argument(
            "glm53: missing required explicit metadata (block_count, embedding_length, attention.head_count, "
            "or expert_count); default values alone are insufficient");
    }
    // Reject real-scale GLM-5.3 744B geometry (78L / 6144+ width).
    if (cfg.n_layer >= 70u || cfg.n_embd >= 6144u) {
        throw std::invalid_argument(
            "GLM-5.3 (744B) is out of scope and retired in v2.0.0; only GLM-5.3-Flash (45 trunk layers / 4096 dim / 288 experts) "
            "is supported. Use v1.2.45 (https://github.com/mw00/MayaEngine/releases/tag/v1.2.45). Your files remain intact.");
    }

    // Reconcile Flash 45 trunk + optional 1 prediction block boundary cleanly
    // without ever dropping a 45-block header down to 44 trunk blocks.
    if (cfg.nextn_predict_layers > 1u) {
        throw std::invalid_argument("glm53: nextn_predict_layers > 1 is unsupported");
    }
    if (cfg.n_layer == 45u) {
        if (cfg.nextn_predict_layers > 0u || has_tensor(g, "blk.44.nextn.eh_proj.weight")) {
            throw std::invalid_argument(
                "glm53: 45-block Flash header cannot host a prediction block at blk.44 (trunk must stay 45)");
        }
        cfg.has_nextn_block = false;
    } else if (cfg.n_layer == 46u) {
        if (cfg.nextn_predict_layers != 1u || !has_tensor(g, "blk.45.nextn.eh_proj.weight")) {
            throw std::invalid_argument(
                "glm53: 46-block Flash header requires nextn_predict_layers=1 and blk.45.nextn.eh_proj.weight");
        }
        cfg.has_nextn_block = true;
    } else if (cfg.nextn_predict_layers == 1u && cfg.n_layer > 1u) {
        const std::string probe_nextn = "blk." + std::to_string(cfg.n_layer - 1u) + ".nextn.eh_proj.weight";
        cfg.has_nextn_block = has_tensor(g, probe_nextn);
    }

    // Read per-layer attention.head_count_kv across active prefixes without conflict.
    cfg.head_count_kv.assign(cfg.n_layer, is_dsa ? 1u : 0u);
    std::vector<uint32_t> kv_vals;
    bool has_kv = false;
    bool kv_scalar = false;
    std::string kv_err;
    if (!maya::variant::read_strict_aliased_u32_array(g, active_pfxs, "attention.head_count_kv",
                                                      "attention.head_count_kv",
                                                      kv_vals, has_kv, kv_scalar, kv_err)) {
        throw std::invalid_argument("glm53: " + kv_err);
    }
    if (has_kv) {
        if (kv_scalar) {
            std::fill(cfg.head_count_kv.begin(), cfg.head_count_kv.end(), kv_vals[0]);
        } else {
            if (kv_vals.size() > cfg.n_layer) {
                throw std::invalid_argument("glm53: attention.head_count_kv array length exceeds block_count");
            }
            const uint32_t copy_n = std::min<uint32_t>(static_cast<uint32_t>(kv_vals.size()), cfg.n_layer);
            for (uint32_t i = 0; i < copy_n; ++i) cfg.head_count_kv[i] = kv_vals[i];
        }
    } else if (!is_dsa) {
#ifdef Q4_UNIT_TEST_FIXTURE_MODULE
        for (uint32_t i = 0; i < cfg.n_layer; ++i) {
            cfg.head_count_kv[i] = (i % 4u == 3u) ? 1u : 0u;
        }
#else
        throw std::invalid_argument(
            "glm53: missing required per-layer attention.head_count_kv array (synthetic fallback is disabled)");
#endif
    }

    return cfg;
}

// Phase 5B H1/P0-03: Unified strict production GLM-5.3-Flash validator
// (45 trunk layers + optional 1 NextN block at blk.45, 4096 width, 288 experts,
// hybrid KDA + MLA/DSA tensors; rejects 744B / glm-dsa / 44-trunk / defaults-only).
inline std::string validate_production_flash_geometry(const real_config & cfg, const maya_gguf_view & g) {
    const maya::variant::Glm53FlashValidation v = maya::variant::validate_glm53_flash_view(g);
    if (!v.ok) return v.error;
    if (cfg.variant != variant_kind::flash || cfg.trunk_layers() != v.trunk_layers ||
        cfg.n_layer != v.block_count || cfg.has_nextn_block != v.has_nextn_block ||
        cfg.n_embd != v.n_embd || cfg.n_expert != v.n_expert ||
        cfg.kda_layer_count() == 0u || cfg.mla_layer_count() == 0u) {
        return "glm53: parsed GLM-5.3-Flash config disagrees with unified production geometry validator";
    }
    return {};
}

inline int bind_real_layer(const real_config & c, maya_binder & b) {
    if (!b.tensor || b.layer >= c.n_layer) return -1;
    const uint32_t il = b.layer;
    const int req = b.required != 0 ? 1 : 0;
    const int64_t E = c.n_embd;
    const int64_t H = c.n_head;
    const int64_t KDA_D = c.kda_head_dim;
    const int64_t DI = c.kda_inner_dim();
    const int64_t CK = c.ssm_conv_kernel;
    const int64_t QR = c.q_lora_rank;
    const int64_t KVR = c.kv_lora_rank;
    const int64_t MK = c.mla_key_dim_mla;
    const int64_t MV = c.mla_val_dim_mla;
    const int64_t ROT = c.n_rot;
    const int64_t IH = c.indexer_heads;
    const int64_t ID = c.indexer_key_dim;
    const int64_t KPOOL = c.indexer_kpool > 0 ? c.indexer_kpool : 4;
    const int64_t HC = c.hc_mult > 0 ? c.hc_mult : 1;
    const int64_t HC_OUT = HC * HC + 2 * HC;
    const int64_t NE = c.n_expert;
    const int64_t FF_DENSE = c.n_ff_dense;
    const int64_t FF = c.n_ff;
    const int64_t SFF = c.n_shared_ff;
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

    if (c.is_nextn_layer(il)) {
        if (req2(w_nextn_eh_proj, p + "nextn.eh_proj.weight", E * 2, E, req) < 0) return -1;
        if (req1(w_nextn_enorm, p + "nextn.enorm.weight", E, req) < 0) return -1;
        if (req1(w_nextn_hnorm, p + "nextn.hnorm.weight", E, req) < 0) return -1;
        if (req1(w_nextn_shared_head_norm, p + "nextn.shared_head_norm.weight", E, req) < 0) return -1;
        // Real glm5-next NextN block (blk.45) also ships a full MLA+DSA+MoE block (no mHC).
        if (req1(w_attn_norm, p + "attn_norm.weight", E, 0) < 0) return -1;
        if (req1(w_ffn_norm, p + "ffn_norm.weight", E, 0) < 0) return -1;
        if (req2(w_mla_q_a, p + "attn_q_a.weight", E, QR, 0) < 0) return -1;
        if (req1(w_mla_q_a_norm, p + "attn_q_a_norm.weight", QR, 0) < 0) return -1;
        if (req2(w_mla_q_b, p + "attn_q_b.weight", QR, H * (MK + ROT), 0) < 0) return -1;
        if (req2(w_mla_kv_a_mqa, p + "attn_kv_a_mqa.weight", E, KVR + ROT, 0) < 0) return -1;
        if (req1(w_mla_kv_a_norm, p + "attn_kv_a_norm.weight", KVR, 0) < 0) return -1;
        if (req3(w_mla_k_b, p + "attn_k_b.weight", MK, KVR, H, 0) < 0) return -1;
        if (req3(w_mla_v_b, p + "attn_v_b.weight", KVR, MV, H, 0) < 0) return -1;
        if (req2(w_mla_out, p + "attn_output.weight", H * MV, E, 0) < 0) return -1;
        if (req1(w_idx_k_norm, p + "indexer.k_norm.weight", ID, 0) < 0) return -1;
        if (req1(w_idx_k_norm_bias, p + "indexer.k_norm.bias", ID, 0) < 0) return -1;
        if (req2(w_idx_proj, p + "indexer.proj.weight", E, IH, 0) < 0) return -1;
        if (req2(w_idx_attn_k, p + "indexer.attn_k.weight", E, ID, 0) < 0) return -1;
        if (req2(w_idx_attn_q_b, p + "indexer.attn_q_b.weight", QR, IH * ID, 0) < 0) return -1;
        if (req2(w_idx_comp_gate, p + "indexer_compressor_gate.weight", E, ID, 0) < 0) return -1;
        if (req2(w_idx_comp_ape, p + "indexer_compressor_ape.weight", ID, KPOOL, 0) < 0) return -1;
        if (req2(w_ffn_gate_inp, p + "ffn_gate_inp.weight", E, NE, 0) < 0) return -1;
        if (req1(w_exp_probs_b, p + "exp_probs_b.bias", NE, 0) < 0) return -1;
        const int gu_rc = req3(w_ffn_gate_up_exps, p + "ffn_gate_up_exps.weight", E, 2 * FF, NE, 0);
        if (gu_rc < 0) return -1;
        if (gu_rc == 0) {
            if (req3(w_ffn_gate_exps, p + "ffn_gate_exps.weight", E, FF, NE, 0) < 0) return -1;
            if (req3(w_ffn_up_exps, p + "ffn_up_exps.weight", E, FF, NE, 0) < 0) return -1;
        }
        if (req3(w_ffn_down_exps, p + "ffn_down_exps.weight", FF, E, NE, 0) < 0) return -1;
        if (req2(w_ffn_gate_shexp, p + "ffn_gate_shexp.weight", E, SFF, 0) < 0) return -1;
        if (req2(w_ffn_up_shexp, p + "ffn_up_shexp.weight", E, SFF, 0) < 0) return -1;
        if (req2(w_ffn_down_shexp, p + "ffn_down_shexp.weight", SFF, E, 0) < 0) return -1;
        return 0;
    }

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

    // Attention mixer: KDA recurrent OR MLA + DSA indexer.
    if (c.layer_is_kda(il)) {
        if (req2(w_kda_q, p + "attn_q.weight", E, DI, req) < 0) return -1;
        if (req2(w_kda_k, p + "attn_k.weight", E, DI, req) < 0) return -1;
        if (req2(w_kda_v, p + "attn_v.weight", E, DI, req) < 0) return -1;
        if (req2(w_kda_out, p + "attn_output.weight", DI, E, req) < 0) return -1;
        if (req2(w_kda_conv_q, p + "ssm_conv1d_q.weight", CK, DI, req, 1) < 0) return -1;
        if (req2(w_kda_conv_k, p + "ssm_conv1d_k.weight", CK, DI, req, 1) < 0) return -1;
        if (req2(w_kda_conv_v, p + "ssm_conv1d_v.weight", CK, DI, req, 1) < 0) return -1;
        if (req2(w_kda_f_a, p + "ssm_f_a.weight", E, KDA_D, req) < 0) return -1;
        if (req2(w_kda_f_b, p + "ssm_f_b.weight", KDA_D, DI, req) < 0) return -1;
        if (req2(w_kda_beta, p + "ssm_beta.weight", E, H, req) < 0) return -1;
        if (req1(w_kda_a, p + "ssm_a", H, req) < 0) return -1;
        if (req1(w_kda_dt_bias, p + "ssm_dt.bias", DI, req) < 0) return -1;
        if (req2(w_kda_g_a, p + "ssm_g_a.weight", E, KDA_D, req) < 0) return -1;
        if (req2(w_kda_g_b, p + "ssm_g_b.weight", KDA_D, DI, req) < 0) return -1;
        if (req1(w_kda_norm, p + "ssm_norm.weight", KDA_D, req) < 0) return -1;
    } else {
        if (req2(w_mla_q_a, p + "attn_q_a.weight", E, QR, req) < 0) return -1;
        if (req1(w_mla_q_a_norm, p + "attn_q_a_norm.weight", QR, req) < 0) return -1;
        if (req2(w_mla_q_b, p + "attn_q_b.weight", QR, H * (MK + ROT), req) < 0) return -1;
        if (req2(w_mla_kv_a_mqa, p + "attn_kv_a_mqa.weight", E, KVR + ROT, req) < 0) return -1;
        if (req1(w_mla_kv_a_norm, p + "attn_kv_a_norm.weight", KVR, req) < 0) return -1;
        if (req3(w_mla_k_b, p + "attn_k_b.weight", MK, KVR, H, req) < 0) return -1;
        if (req3(w_mla_v_b, p + "attn_v_b.weight", KVR, MV, H, req) < 0) return -1;
        if (req2(w_mla_out, p + "attn_output.weight", H * MV, E, req) < 0) return -1;
        if (req1(w_idx_k_norm, p + "indexer.k_norm.weight", ID, req) < 0) return -1;
        if (req1(w_idx_k_norm_bias, p + "indexer.k_norm.bias", ID, 0) < 0) return -1;
        if (req2(w_idx_proj, p + "indexer.proj.weight", E, IH, req) < 0) return -1;
        if (req2(w_idx_attn_k, p + "indexer.attn_k.weight", E, ID, req) < 0) return -1;
        if (req2(w_idx_attn_q_b, p + "indexer.attn_q_b.weight", QR, IH * ID, req) < 0) return -1;
        if (req2(w_idx_comp_gate, p + "indexer_compressor_gate.weight", E, ID, 0) < 0) return -1;
        if (req2(w_idx_comp_ape, p + "indexer_compressor_ape.weight", ID, KPOOL, 0) < 0) return -1;
    }

    // FFN: dense lead layers vs MoE + shared expert.
    if (c.layer_is_dense(il)) {
        if (req2(w_ffn_gate, p + "ffn_gate.weight", E, FF_DENSE, req) < 0) return -1;
        if (req2(w_ffn_up, p + "ffn_up.weight", E, FF_DENSE, req) < 0) return -1;
        if (req2(w_ffn_down, p + "ffn_down.weight", FF_DENSE, E, req) < 0) return -1;
    } else {
        if (req2(w_ffn_gate_inp, p + "ffn_gate_inp.weight", E, NE, req) < 0) return -1;
        if (req1(w_exp_probs_b, p + "exp_probs_b.bias", NE, 0) < 0) return -1;
        const int gu_rc = req3(w_ffn_gate_up_exps, p + "ffn_gate_up_exps.weight", E, 2 * FF, NE, 0);
        if (gu_rc < 0) return -1;
        if (gu_rc == 0) {
            if (req3(w_ffn_gate_exps, p + "ffn_gate_exps.weight", E, FF, NE, req) < 0) return -1;
            if (req3(w_ffn_up_exps, p + "ffn_up_exps.weight", E, FF, NE, req) < 0) return -1;
        }
        if (req3(w_ffn_down_exps, p + "ffn_down_exps.weight", FF, E, NE, req) < 0) return -1;
        if (req2(w_ffn_gate_shexp, p + "ffn_gate_shexp.weight", E, SFF, req) < 0) return -1;
        if (req2(w_ffn_up_shexp, p + "ffn_up_shexp.weight", E, SFF, req) < 0) return -1;
        if (req2(w_ffn_down_shexp, p + "ffn_down_shexp.weight", SFF, E, req) < 0) return -1;
    }
    return 0;
}

inline int forward_real_graph(const real_config & c, maya_step * s, const maya_ops_v1 & ops) {
    if (!s || s->struct_size < sizeof(*s) || !ops.block || !ops.norm_rope || !ops.epilogue ||
        !ops.kda || !ops.mla || !ops.kv_step || s->rows == 0 || s->first > s->end || s->end > c.n_layer) {
        return -1;
    }
    for (uint32_t il = s->first; il < s->end; ++il) {
        if (c.is_nextn_layer(il)) continue;
        auto emit_block = [&](uint32_t kind, bool ffn) {
            const maya_block_desc b{il, kind, ffn ? 1u : 0u, MAYA_NO_COMBINE, MAYA_NO_NORM};
            return ops.block(s, &b);
        };
        if (emit_block(MAYA_LAYER_BEGIN, false)) return -1;

        maya_norm_rope_desc nd{};
        nd.struct_size = sizeof nd;
        nd.layer = il;
        nd.rows = s->rows;
        nd.cols = c.n_embd;
        nd.norm_kind = MAYA_NORM_RMS;
        nd.rope_kind = c.n_rot == 0 ? MAYA_ROPE_NONE : MAYA_ROPE_PARTIAL;
        nd.partial_rotary_dim = c.n_rot;
        nd.hc_streams = c.hc_mult;
        nd.eps = c.rms_eps;
        nd.rope_theta = 10000.0f;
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
            hd.target_stream = il % c.hc_mult;
            const maya_block_desc hb{il, MAYA_HC_STREAM, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
            if (ops.hc_stream(s, &hb, &hd)) return -1;
        }

        if (c.layer_is_kda(il)) {
            maya_kda_desc kd{};
            kd.struct_size = sizeof kd;
            kd.layer = il;
            kd.tokens = s->rows;
            kd.n_embd = c.n_embd;
            kd.n_head = c.n_head;
            kd.head_dim = c.kda_head_dim;
            kd.conv_kernel = c.ssm_conv_kernel;
            kd.causal = 1;
            kd.eps = c.rms_eps;
            const maya_block_desc kb{il, MAYA_KDA, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
            if (ops.kda(s, &kb, &kd)) return -1;
        } else {
            maya_mla_desc md{};
            md.struct_size = sizeof md;
            md.layer = il;
            md.tokens = s->rows;
            md.n_head = c.n_head;
            md.qk_nope_dim = c.mla_key_dim_mla;
            md.qk_rope_dim = c.n_rot;
            md.v_head_dim = c.mla_val_dim_mla;
            md.kv_lora_rank = c.kv_lora_rank;
            md.causal = 1;
            const maya_block_desc mb{il, MAYA_MLA, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
            if (ops.mla(s, &mb, &md)) return -1;

            maya_kv_step_desc kvd{};
            kvd.struct_size = sizeof kvd;
            kvd.layer = il;
            kvd.op = 0;
            kvd.format = c.kv_format;
            kvd.values = c.kv_lora_rank + c.n_rot;
            const maya_block_desc kvb{il, MAYA_KV_STEP, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
            if (ops.kv_step(s, &kvb, &kvd)) return -1;
        }

        maya_epilogue_desc ed{};
        ed.struct_size = sizeof ed;
        ed.layer = il;
        ed.rows = s->rows;
        ed.cols = c.n_ff;
        ed.variant = MAYA_EPI_SWIGLU_CLAMP;
        ed.clamp_lo = -c.swiglu_clamp_exp;
        ed.clamp_hi = c.swiglu_clamp_exp;
        ed.scale = 1.0f;
        const maya_block_desc eb{il, MAYA_EPILOGUE, 1, MAYA_NO_COMBINE, MAYA_NO_NORM};
        if (ops.epilogue(s, &eb, &ed)) return -1;

        if (emit_block(MAYA_RESIDUAL_STEER_TAP, true)) return -1;
        if (!c.layer_is_dense(il)) {
            if (emit_block(MAYA_MOE, true)) return -1;
        }
    }
    return 0;
}

// Clean DFlash2 drafter contract (verified against real GLM-5.3-Flash-DFlash2-Q4_K_M.gguf).
struct dflash2_spec {
    const char * architecture = "dflash";
    uint32_t block_count = 5;
    uint32_t block_size = 8;
    uint32_t conv_group_size = 16;
    uint32_t conv_kernel_size = 2;
    uint32_t selector_rank = 256;
    uint32_t selector_top_k = 16;
    std::array<uint32_t, 5> target_layers = {6, 15, 25, 34, 43};
};

inline std::vector<std::string> dflash2_global_tensors() {
    return {
        "enc.output_norm.weight",
        "fc.weight",
        "output_norm.weight",
        "selector_hidden.weight",
        "selector_predecessor.weight",
        "selector_successor.weight",
    };
}

inline std::vector<std::string> dflash2_layer_suffixes() {
    return {
        "attn_conv_base",
        "attn_conv_proj.weight",
        "attn_k.weight",
        "attn_k_norm.weight",
        "attn_norm.weight",
        "attn_output.weight",
        "attn_q.weight",
        "attn_q_norm.weight",
        "attn_v.weight",
        "ffn_conv_base",
        "ffn_conv_proj.weight",
        "ffn_down.weight",
        "ffn_gate.weight",
        "ffn_norm.weight",
        "ffn_up.weight",
    };
}

inline maya::draft::config make_dflash2_config(const real_config & cfg, const uint32_t * tap_layers,
                                               uint32_t n_taps, uint32_t max_drafts = 8) {
    maya::draft::config dc{};
    dc.family = maya::draft::dflash2;
    dc.max_drafts = max_drafts;
    dc.vocab = cfg.n_vocab;
    dc.n_embd = cfg.n_embd;
    dc.n_layer = cfg.n_layer;
    dc.tap_layers = tap_layers;
    dc.n_taps = n_taps;
    dc.temperature = 0.0f;
    dc.seed = 53;
    return dc;
}

// Clean GLM Vision Tower contract (Flash only; 744B glm-dsa is text-only).
struct vision_spec {
    uint32_t n_block = 24;
    uint32_t hidden_size = 1024;
    uint32_t n_head = 16;
    uint32_t image_size = 448;
    uint32_t patch_size = 14;
    uint32_t spatial_merge = 2;
    uint32_t proj_intermediate = 10240;
    uint32_t proj_out_dim = 4096;
};

inline bool supports_vision(const real_config & cfg) {
    return cfg.variant == variant_kind::flash;
}

inline maya::vision::model_shape make_vision_shape(const real_config & cfg, const vision_spec & vs = {}) {
    if (!supports_vision(cfg)) {
        throw std::invalid_argument("glm53: vision is not supported on text-only 744B (glm-dsa) variant");
    }
    maya::vision::model_shape ms{};
    ms.n_embd = cfg.n_embd;
    ms.patch = vs.patch_size;
    ms.merge = vs.spatial_merge;
    ms.min_pixels = vs.patch_size * vs.spatial_merge * vs.patch_size * vs.spatial_merge;
    ms.max_pixels = vs.image_size * vs.image_size * 4u;
    ms.bytes_per_row = static_cast<uint64_t>(cfg.n_embd) * sizeof(float) * 4u;
    return ms;
}

// GGUF-in-place 744B + KV streaming ring helper (--kv-streaming / --kv-resident).
inline maya::kv::config make_kv_config(const real_config & cfg, uint64_t ring_cells,
                                       bool spill_enabled, uint64_t spill_limit_bytes = 0) {
    maya::kv::config kc{};
    kc.n_kv_head = 1;
    kc.head_dim = cfg.kv_lora_rank + cfg.n_rot;
    kc.format = static_cast<maya_kv_format>(cfg.kv_format);
    kc.ring_cells = ring_cells;
    kc.seed = 0;
    kc.spill_enabled = spill_enabled;
    kc.spill_limit_bytes = spill_limit_bytes;
    return kc;
}

// Conditional TP=3 policy (PLAN R9): enable 3-GPU uneven TP only when measured
// TP=3 beats TP=2; otherwise stay on TP=2 (or 1 GPU).
struct tp3_policy_result {
    uint32_t selected_devices = 1;
    bool tp3_enabled = false;
    maya::multigpu::tp_plan plan;
};

inline tp3_policy_result plan_tp3_policy(const real_config & cfg, uint32_t available_devices,
                                         bool bench_tp3_beats_tp2) {
    tp3_policy_result out{};
    if (available_devices == 0) throw std::invalid_argument("glm53: available_devices must be > 0");
    if (available_devices >= 3 && bench_tp3_beats_tp2) {
        out.selected_devices = 3;
        out.tp3_enabled = true;
    } else if (available_devices >= 2) {
        out.selected_devices = 2;
        out.tp3_enabled = false;
    } else {
        out.selected_devices = 1;
        out.tp3_enabled = false;
    }
    out.plan = maya::multigpu::plan_uneven_tp(out.selected_devices, cfg.n_head);
    return out;
}

// Per-machine decode-mode hook (C 4.11): selects decode execution strategy
// without hard-coding machine hostnames inside the model module.
enum class decode_mode : uint32_t {
    resident_single = 0,
    stream_host_gguf = 1,
    tp2_resident = 2,
    tp3_conditional = 3
};

struct machine_profile {
    uint32_t gpu_count = 1;
    uint64_t total_vram_bytes = 0;
    uint64_t model_bytes = 0;
    bool bench_tp3_beats_tp2 = false;
};

inline decode_mode select_decode_mode(const real_config & cfg, const machine_profile & mp) {
    if (cfg.gguf_in_place && mp.total_vram_bytes < mp.model_bytes) {
        return decode_mode::stream_host_gguf;
    }
    if (mp.gpu_count >= 3 && mp.bench_tp3_beats_tp2) {
        return decode_mode::tp3_conditional;
    }
    if (mp.gpu_count >= 2 && mp.total_vram_bytes >= mp.model_bytes) {
        return decode_mode::tp2_resident;
    }
    return decode_mode::resident_single;
}

}  // namespace maya::glm53
