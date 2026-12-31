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

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace maya::ik2 {

// Real GGUF weight roles for Inkling 2 Mini (inkling2 / inkling2_loop) and
// Inkling 2 Small (inkling2). Distinct from maya::recipe::weight_role.
enum real_role : uint32_t {
    w_tok_embd = 0x24001,
    w_tok_embd_norm,
    w_output_norm,
    w_output,
    w_output_res_query,
    w_loop_res_query,
    w_loop_kv_res_query,

    w_attn_norm,
    w_ffn_norm,
    w_attn_q,
    w_attn_k,
    w_attn_v,
    w_attn_output,
    w_attn_gate,
    w_attn_k_conv,
    w_attn_v_conv,
    w_attn_post_conv,
    w_ffn_post_conv,
    w_attn_q_clip,
    w_attn_rel,
    w_attn_rel_bias,
    w_attn_rel_clip,
    w_attn_sink_proj,
    w_attn_res_query,
    w_ffn_res_query,

    // Full-attention layer (non-SWA) extras: dynamic short-conv projections and
    // per-branch input norms.
    w_attn_k_conv_proj,
    w_attn_v_conv_proj,
    w_attn_q_inp_norm,
    w_attn_k_inp_norm,
    w_attn_v_inp_norm,

    // Looped core controllers (Inkling 2 Mini).
    w_loop_attn_down,
    w_loop_attn_forget,
    w_loop_attn_gain,
    w_loop_k_down,
    w_loop_k_forget,
    w_loop_k_gain,
    w_loop_v_down,
    w_loop_v_forget,
    w_loop_v_gain,
    w_loop_mlp_down,
    w_loop_mlp_forget,
    w_loop_mlp_gain,

    // MoE router, selection bias, routed experts and optional NVFP4 scales.
    w_ffn_gate_inp,
    w_exp_probs_b,
    w_ffn_gate_up_exps,
    w_ffn_gate_exps,
    w_ffn_up_exps,
    w_ffn_down_exps,
    w_ffn_gate_up_scale,
    w_ffn_gate_scale,
    w_ffn_up_scale,
    w_ffn_down_scale
};

constexpr uint32_t kGgufTypeNvfp4 = 40u;

struct real_config {
    bool is_loop_arch = false;  // true for general.architecture == "inkling2_loop"
    uint32_t n_layer = 48;
    uint32_t n_physical_layer = 48;  // unique blk.* count (< n_layer when loop core is folded in GGUF)
    uint32_t n_embd = 2304;
    uint32_t n_head = 24;
    uint32_t n_kv_head = 8;
    uint32_t head_dim = 128;
    uint32_t n_expert = 128;
    uint32_t n_expert_used = 8;
    uint32_t n_ff = 1152;
    uint32_t n_vocab = 201024;
    uint32_t n_vocab_unpadded = 200058;
    uint32_t sliding_window = 1024;
    uint32_t rel_extent = 1024;
    uint32_t rel_extent_swa = 1024;
    uint32_t rel_length = 16;
    uint32_t conv_taps = 4;
    uint32_t attn_res_block = 6;
    uint32_t num_loops = 1;
    uint32_t loop_core_start = 0;
    uint32_t loop_core_end = 0;
    uint32_t loop_gate_rank = 64;
    float rms_eps = 1e-6f;
    float qk_clip = 22.6274166f;
    float rel_clip = 8.0f;
    float situ_beta = 4.0f;
    float situ_linear_beta = 25.0f;
    float expert_weights_scale = 8.0f;
    float final_logit_softcap = 30.0f;
    float log_scale_alpha = 0.1f;
    uint32_t log_scale_floor = 8192;
    uint8_t kv_format = MAYA_KV_F16;
    // 1 = sliding-window layer, 0 = full-attention layer.
    std::vector<uint8_t> swa_pattern;

    bool is_swa_phys(uint32_t phys) const {
        if (!swa_pattern.empty()) {
            const uint32_t core_len = (num_loops > 1 && loop_core_end > loop_core_start) ? (loop_core_end - loop_core_start) : 0u;
            const uint32_t idx = (num_loops > 1 && core_len > 0 && phys >= loop_core_end)
                                     ? (phys + (num_loops - 1u) * core_len)
                                     : phys;
            if (idx < swa_pattern.size()) return swa_pattern[idx] != 0;
        }
        const uint32_t blk = attn_res_block > 0 ? attn_res_block : 6u;
        return ((phys + 1u) % blk) != 0;
    }

    uint32_t total_visits() const {
        if (n_physical_layer < n_layer) return n_layer;
        if (num_loops <= 1 || loop_core_end <= loop_core_start || loop_core_end > n_layer) return n_layer;
        const uint32_t core = loop_core_end - loop_core_start;
        return n_layer + (num_loops - 1u) * core;
    }

    uint32_t physical_layer(uint32_t visit) const {
        if (n_physical_layer >= n_layer || num_loops <= 1 || loop_core_end <= loop_core_start) return visit;
        const uint32_t core_len = loop_core_end - loop_core_start;
        const uint32_t loop_visits = num_loops * core_len;
        if (visit < loop_core_start) return visit;
        if (visit < loop_core_start + loop_visits) {
            return loop_core_start + ((visit - loop_core_start) % core_len);
        }
        return loop_core_end + (visit - (loop_core_start + loop_visits));
    }

    bool is_swa(uint32_t il) const {
        if (il < swa_pattern.size()) return swa_pattern[il] != 0;
        const uint32_t blk = attn_res_block > 0 ? attn_res_block : 6u;
        return ((il + 1u) % blk) != 0;
    }

    bool is_loop_core(uint32_t il) const {
        return num_loops > 1 && il >= loop_core_start && il < loop_core_end;
    }
};

inline bool is_arch_name(const char * arch) {
    return arch && (std::strcmp(arch, "inkling2") == 0 || std::strcmp(arch, "inkling2_loop") == 0);
}

inline bool is_real_gguf(const maya_gguf_view & g) {
    if (!g.meta_u64) return false;
    if (g.architecture && std::strcmp(g.architecture, "inkling2_loop") == 0) return true;
    uint64_t val = 0;
    if (g.meta_u64(g.context, "inkling2.block_count", &val) != 0) return true;
    if (g.meta_u64(g.context, "inkling2_loop.block_count", &val) != 0) return true;
#ifndef Q4_UNIT_TEST_FIXTURE_MODULE
    if (g.meta_u64(g.context, "ik2.block_count", &val) != 0) return true;
#endif
    return false;
}

inline uint32_t read_u32_or_arr0(const maya_gguf_view & g, const std::string & key, uint32_t fallback, bool required,
                                 const char * tag, bool allow_uniform_array = false) {
    uint32_t val = fallback;
    bool present = false;
    std::string err;
    if (!maya::variant::read_strict_u32_key(g, key, allow_uniform_array, val, present, err)) {
        throw std::runtime_error(std::string(tag) + ": " + err);
    }
    if (present) return val;
    if (required) throw std::runtime_error(std::string(tag) + ": missing key " + key);
    return fallback;
}

inline float read_f32_or(const maya_gguf_view & g, const std::string & key, float fallback) {
    float out = fallback;
    if (g.meta_f32 && g.meta_f32(g.context, key.c_str(), &out) == 1) return out;
    return fallback;
}

inline real_config parse_real_metadata(const maya_gguf_view & g) {
    real_config cfg{};
    const bool loop_prefix = g.architecture && std::strcmp(g.architecture, "inkling2_loop") == 0;
    cfg.is_loop_arch = loop_prefix;
    const std::vector<std::string> all_pfxs = {"inkling2", "inkling2_loop", "ik2"};
    std::string p = "inkling2.";
    if (loop_prefix && maya::variant::view_has_any_key(g, "inkling2_loop.block_count")) {
        p = "inkling2_loop.";
    } else if (!maya::variant::view_has_any_key(g, "inkling2.block_count")) {
        if (maya::variant::view_has_any_key(g, "inkling2_loop.block_count")) p = "inkling2_loop.";
        else if (maya::variant::view_has_any_key(g, "ik2.block_count")) p = "ik2.";
    }
    const char * tag = loop_prefix ? "inkling2_loop" : "inkling2";

    auto read_strict_alias = [&](const std::vector<std::string> & suffixes, uint32_t fallback, bool required,
                                 bool allow_uniform_arr, const char * field_name,
                                 bool * found_out = nullptr,
                                 uint32_t exact_len_a = 0, uint32_t exact_len_b = 0) -> uint32_t {
        uint32_t val = fallback;
        bool found = false;
        std::string err;
        if (!maya::variant::read_strict_aliased_u32(g, all_pfxs, suffixes, field_name, allow_uniform_arr,
                                                    val, found, err, exact_len_a, exact_len_b)) {
            throw std::runtime_error(std::string("inkling2: ") + err);
        }
        if (found_out) *found_out = found;
        if (found) return val;
        if (required) throw std::runtime_error(std::string(tag) + ": missing required metadata " + field_name);
        return fallback;
    };

    cfg.n_layer = read_strict_alias({"block_count"}, 0, true, false, "block_count");
    if (cfg.n_layer == 0 || cfg.n_layer > 256)
        throw std::runtime_error("inkling2: block_count out of range");
    cfg.n_physical_layer = cfg.n_layer;

    // Resolve loop parameters first so head_count and head_count_kv uniform arrays are strictly bounded
    // to exact {n_physical_layer, n_layer} (P0-03: never accepting intermediate lengths like 25..47!).
    bool has_explicit_loops = false;
    cfg.num_loops = read_strict_alias({"num_loops", "loop.count", "loop_count", "n_loops"},
                                      1, false, false, "loop count", &has_explicit_loops);
    cfg.loop_core_start = read_strict_alias({"loop.core_start", "loop_core_start"},
                                            0, false, false, "loop.core_start");
    cfg.loop_core_end = read_strict_alias({"loop.core_end", "loop_core_end"},
                                          0, false, false, "loop.core_end");
    cfg.loop_gate_rank = read_strict_alias({"loop.gate_rank", "loop_gate_rank"},
                                           64, false, false, "loop.gate_rank");

    if (cfg.num_loops == 0) {
        throw std::runtime_error("inkling2: num_loops must be >= 1");
    }
    if (cfg.num_loops > 1) {
        if (cfg.loop_core_end <= cfg.loop_core_start || cfg.loop_core_end > cfg.n_layer) {
            throw std::runtime_error("inkling2: invalid loop core bounds for num_loops > 1");
        }
    }

    auto has_physical_block = [&](uint32_t blk_idx) -> bool {
        if (!g.tensor) return false;
        bool pres = false;
        std::string serr;
        (void)maya::variant::ik2_check_physical_block(g, blk_idx, 0, pres, serr);
        return pres;
    };

    if (cfg.num_loops > 1 && cfg.loop_core_end > cfg.loop_core_start && cfg.loop_core_end <= cfg.n_layer && g.tensor) {
        const uint32_t core_len = cfg.loop_core_end - cfg.loop_core_start;
        const uint32_t extra = (cfg.num_loops - 1u) * core_len;
        if (cfg.n_layer > extra) {
            const uint32_t phys = cfg.n_layer - extra;
            if (!has_physical_block(cfg.n_layer - 1u) && has_physical_block(phys - 1u)) {
                if (cfg.loop_core_end > phys) {
                    throw std::runtime_error("inkling2: folded loop core_end exceeds physical layer count");
                }
                for (uint32_t i = 0; i < phys; ++i) {
                    if (!has_physical_block(i)) {
                        throw std::runtime_error("inkling2: folded 48-visit header missing physical block blk." +
                                                 std::to_string(i));
                    }
                }
                for (uint32_t i = phys; i < cfg.n_layer; ++i) {
                    if (has_physical_block(i)) {
                        throw std::runtime_error("inkling2: contradictory folded header contains extra block blk." +
                                                 std::to_string(i));
                    }
                }
                cfg.n_physical_layer = phys;
            }
        }
    }
    if (cfg.num_loops > 1 && cfg.loop_core_end > cfg.n_physical_layer) {
        throw std::runtime_error("inkling2: loop.core_end exceeds physical layer count");
    }

    cfg.n_embd = read_strict_alias({"embedding_length"}, 0, true, false, "embedding_length");
    cfg.n_head = read_strict_alias({"attention.head_count"}, 0, true, true, "attention.head_count",
                                   nullptr, cfg.n_physical_layer, cfg.n_layer);
    cfg.n_kv_head = read_strict_alias({"attention.head_count_kv"}, cfg.n_head, false, true, "attention.head_count_kv",
                                      nullptr, cfg.n_physical_layer, cfg.n_layer);
    cfg.head_dim = read_strict_alias({"attention.key_length"}, 128, false, false, "attention.key_length");
    cfg.n_expert = read_strict_alias({"expert_count"}, 0, true, false, "expert_count");
    cfg.n_expert_used = read_strict_alias({"expert_used_count"}, 8, false, false, "expert_used_count");
    {
        bool has_eff = false;
        const uint32_t eff = read_strict_alias({"expert_feed_forward_length"}, 0, false, false,
                                               "expert_feed_forward_length", &has_eff);
        const uint32_t ff = read_strict_alias({"feed_forward_length"}, 0, !has_eff, false, "feed_forward_length");
        cfg.n_ff = has_eff ? eff : ff;
    }
    cfg.sliding_window = read_strict_alias({"attention.sliding_window"}, 1024, false, false, "attention.sliding_window");
    cfg.rel_extent = read_strict_alias({"attention.relative_extent"}, cfg.sliding_window, false, false,
                                       "attention.relative_extent");
    cfg.rel_extent_swa = read_strict_alias({"rel_extent_swa"}, cfg.sliding_window, false, false, "rel_extent_swa");
    cfg.rel_length = read_strict_alias({"attention.relative_length"}, 16, false, false, "attention.relative_length");
    cfg.conv_taps = read_strict_alias({"shortconv.l_cache"}, 4, false, false, "shortconv.l_cache");
    cfg.attn_res_block = read_strict_alias({"attn_res.block_size"}, 6, false, false, "attn_res.block_size");

    // Phase 5B H1: Reject Inkling 2 Small (48 physical layers / 4608 width / 1-loop 48L).
    if (cfg.n_physical_layer >= 40u || cfg.n_embd >= 4096u ||
        (cfg.n_layer >= 40u && (!has_explicit_loops || cfg.num_loops <= 1u))) {
        throw std::runtime_error(
            "Inkling 2 Small (48L / 4608 dim / 1 loop) is out of scope and retired in v2.0.0; "
            "only Inkling 2 Mini (24L / 2304 dim / 3 loops / 128 experts / core [6,18)) is supported. "
            "Use v1.2.45 (https://github.com/mw00/MayaEngine/releases/tag/v1.2.45). Your files remain intact.");
    }
    cfg.rms_eps = read_f32_or(g, p + "attention.layer_norm_rms_epsilon", 1e-6f);
    cfg.qk_clip = read_f32_or(g, p + "attention.qk_clip", 22.6274166f);
    cfg.rel_clip = read_f32_or(g, p + "attention.relative_clip", 8.0f);
    cfg.situ_beta = read_f32_or(g, p + "activation.situ_beta", 4.0f);
    cfg.situ_linear_beta = read_f32_or(g, p + "activation.situ_linear_beta", 25.0f);
    cfg.expert_weights_scale = read_f32_or(g, p + "expert_weights_scale", 8.0f);
    cfg.final_logit_softcap = read_f32_or(g, p + "final_logit_softcapping", 30.0f);
    cfg.log_scale_alpha = read_f32_or(g, p + "attention.log_scale_alpha", 0.1f);
    cfg.log_scale_floor = read_strict_alias({"attention.log_scale_floor"}, 8192, false, false, "attention.log_scale_floor");

    uint32_t vocab = read_strict_alias({"vocab_size"}, 0, false, false, "vocab_size");
    if (vocab == 0 && g.meta_array) {
        uint32_t cnt = 0;
        if (g.meta_array(g.context, "tokenizer.ggml.tokens", nullptr, 0, &cnt) == 1) vocab = cnt;
    }
    cfg.n_vocab = vocab ? vocab : 201024u;
    cfg.n_vocab_unpadded = read_strict_alias({"vocab_size_unpadded"}, cfg.n_vocab, false, false, "vocab_size_unpadded");

    if (cfg.n_embd == 0 || cfg.n_head == 0 || cfg.n_kv_head == 0 || cfg.head_dim == 0)
        throw std::runtime_error("inkling2: invalid attention dimensions");
    if (cfg.n_head % cfg.n_kv_head != 0)
        throw std::runtime_error("inkling2: head_count_kv must divide head_count");
    if (cfg.n_expert == 0 || cfg.n_expert_used == 0 || cfg.n_expert_used > cfg.n_expert)
        throw std::runtime_error("inkling2: invalid expert counts");
    if (cfg.n_ff == 0 || cfg.conv_taps == 0 || cfg.rel_length == 0)
        throw std::runtime_error("inkling2: invalid feed-forward or conv geometry");

    // Read sliding_window_pattern if present (supports typed bool array, integer array, and v1 meta_array).
    cfg.swa_pattern.assign(cfg.n_layer, 1);
    bool got_pattern = false;
    const std::string swa_key = p + "attention.sliding_window_pattern";
    if (g.struct_size >= offsetof(maya_gguf_view, meta_bool_array) + sizeof(g.meta_bool_array) &&
        g.meta_bool_array != nullptr) {
        uint32_t cnt = 0;
        if (g.meta_bool_array(g.context, swa_key.c_str(), nullptr, 0, &cnt) == 1 && cnt >= cfg.n_layer) {
            std::vector<uint8_t> btmp(cnt, 0);
            if (g.meta_bool_array(g.context, swa_key.c_str(), btmp.data(), cnt, &cnt) == 1) {
                for (uint32_t i = 0; i < cfg.n_layer; ++i) cfg.swa_pattern[i] = btmp[i] ? 1 : 0;
                got_pattern = true;
            }
        }
    }
    if (!got_pattern) {
        uint32_t cnt = 0;
        if (maya::variant::view_meta_int_array(g, swa_key.c_str(), nullptr, 0, &cnt) == 1 && cnt >= cfg.n_layer) {
            std::vector<uint64_t> tmp(cnt, 0);
            if (maya::variant::view_meta_int_array(g, swa_key.c_str(), tmp.data(), cnt, &cnt) == 1) {
                for (uint32_t i = 0; i < cfg.n_layer; ++i) cfg.swa_pattern[i] = tmp[i] ? 1 : 0;
                got_pattern = true;
            }
        }
    }
    if (!got_pattern) {
        const uint32_t blk = cfg.attn_res_block > 0 ? cfg.attn_res_block : 6u;
        for (uint32_t i = 0; i < cfg.n_layer; ++i) cfg.swa_pattern[i] = (((i + 1u) % blk) != 0) ? 1 : 0;
    }

    const char * kv_s = nullptr;
    uint32_t kv_len = 0;
    if (g.meta_str && g.meta_str(g.context, (p + "kv_format").c_str(), &kv_s, &kv_len) == 1) {
        const int parsed = maya::recipe::parse_kv_format(kv_s, kv_len);
        if (parsed != MAYA_KV_F16 && parsed != MAYA_KV_FP8)
            throw std::runtime_error("inkling2: unsupported kv_format (expected f16 or fp8)");
        cfg.kv_format = static_cast<uint8_t>(parsed);
    }
    return cfg;
}

// Phase 5B H1/P0-03: Unified strict production Inkling 2 Mini variant validator.
// Enforces 24 physical layers, width 2304, 128 experts, 3 loops, exact core [6,18),
// 48 logical visits, all 3 prefixes, and corroborating block tensors/shapes.
inline std::string validate_production_mini_geometry(const real_config & cfg, const maya_gguf_view & g) {
    const maya::variant::Ik2MiniValidation v = maya::variant::validate_ik2_mini_view(g);
    if (!v.ok) return v.error;
    if (cfg.n_physical_layer != v.physical_layers || cfg.n_embd != v.n_embd ||
        cfg.n_expert != v.n_expert || cfg.num_loops != v.num_loops ||
        cfg.loop_core_start != v.loop_core_start || cfg.loop_core_end != v.loop_core_end ||
        cfg.total_visits() != v.logical_visits) {
        return "ik2: parsed Inkling 2 Mini config disagrees with unified production geometry validator";
    }
    return {};
}

inline int bind_real_layer(const real_config & c, const maya_gguf_view * gguf, maya_binder & b) {
    if (!b.tensor || b.layer >= c.n_layer) return -1;
    const uint32_t il = b.layer;
    const int req = b.required != 0 ? 1 : 0;
    const int64_t E = c.n_embd;
    const int64_t H = c.n_head;
    const int64_t KVH = c.n_kv_head;
    const int64_t HD = c.head_dim;
    const int64_t Q = H * HD;
    const int64_t KV = KVH * HD;
    const int64_t NE = c.n_expert;
    const int64_t FF = c.n_ff;
    const int64_t REL = c.rel_length;
    const int64_t EXT = c.rel_extent;
    const int64_t TAPS = c.conv_taps;
    const int64_t V = c.n_vocab;

    auto req_t = [&](uint32_t role, const std::string & name, const int64_t * dims, size_t rank, int needed,
                     int flat = 0) -> int {
        return b.tensor(b.context, role, name.c_str(), dims, rank, needed, flat);
    };
    auto req1 = [&](uint32_t role, const std::string & name, int64_t d0, int needed, int flat = 1) -> int {
        const int64_t dims[1] = {d0};
        return req_t(role, name, dims, 1, needed, flat);
    };
    auto req2 = [&](uint32_t role, const std::string & name, int64_t d0, int64_t d1, int needed,
                    int flat = 0) -> int {
        const int64_t dims[2] = {d0, d1};
        return req_t(role, name, dims, 2, needed, flat);
    };
    auto req3 = [&](uint32_t role, const std::string & name, int64_t d0, int64_t d1, int64_t d2, int needed) -> int {
        const int64_t dims[3] = {d0, d1, d2};
        return req_t(role, name, dims, 3, needed, 0);
    };
    auto is_nvfp4 = [&](const std::string & name) -> bool {
        if (!gguf || !gguf->tensor) return false;
        maya_gguf_tensor ti{};
        ti.struct_size = sizeof ti;
        return gguf->tensor(gguf->context, name.c_str(), &ti) == 1 && ti.type == kGgufTypeNvfp4;
    };
    auto has_exl3 = [&](const std::string & stem) -> bool {
        if (!gguf || !gguf->tensor) return false;
        maya_gguf_tensor ti{};
        ti.struct_size = sizeof ti;
        return gguf->tensor(gguf->context, (stem + ".trellis").c_str(), &ti) == 1 ||
               gguf->tensor(gguf->context, (stem + ".exl3").c_str(), &ti) == 1;
    };

    const uint32_t phys = c.physical_layer(il);
    const std::string p = "blk." + std::to_string(phys) + ".";

    if (il == 0) {
        if (req2(w_tok_embd, "token_embd.weight", E, V, req) < 0) return -1;
        if (req1(w_tok_embd_norm, "token_embd_norm.weight", E, 0) < 0) return -1;
        if (req1(w_output_norm, "output_norm.weight", E, req) < 0) return -1;
        if (req2(w_output, "output.weight", E, V, 0) < 0) return -1;
        if (req1(w_output_res_query, "output_res_query.weight", E, 0) == 0) {
            if (req1(w_output_res_query, "output_res_score", E, 0) < 0) return -1;
        }
        if (c.num_loops > 1) {
            const int64_t loop_cols =
                (c.loop_core_end > c.loop_core_start) ? static_cast<int64_t>(2u * (c.loop_core_end - c.loop_core_start)) : H;
            if (req2(w_loop_res_query, "loop_res_query.weight", E, loop_cols, 0, 1) < 0) return -1;
            if (req2(w_loop_kv_res_query, "loop_kv_res_query.weight", E, loop_cols, 0, 1) < 0) return -1;
        }
    }

    // Core per-layer norms, QKV, sigmoid output gate, output projection.
    // Full-attention layers in production Inkling 2 GGUFs replace attn_norm with
    // separate Q/K/V input norms (attn_{q,k,v}_inp_norm.weight).
    const bool is_swa_blk = c.is_swa_phys(phys);
    const int attn_norm_rc = req1(w_attn_norm, p + "attn_norm.weight", E, is_swa_blk ? req : 0);
    if (attn_norm_rc < 0) return -1;
    if (req1(w_ffn_norm, p + "ffn_norm.weight", E, req) < 0) return -1;
    if (req2(w_attn_q, p + "attn_q.weight", E, Q, has_exl3(p + "attn_q") ? 0 : req) < 0) return -1;
    if (req2(w_attn_k, p + "attn_k.weight", E, KV, has_exl3(p + "attn_k") ? 0 : req) < 0) return -1;
    if (req2(w_attn_v, p + "attn_v.weight", E, KV, has_exl3(p + "attn_v") ? 0 : req) < 0) return -1;
    if (req2(w_attn_output, p + "attn_output.weight", Q, E, has_exl3(p + "attn_output") ? 0 : req) < 0) return -1;
    if (req2(w_attn_gate, p + "attn_gate.weight", E, Q, has_exl3(p + "attn_gate") ? 0 : req) < 0) return -1;

    // Short convolutions, L2 clips, relative bias and attention sinks.
    if (req2(w_attn_k_conv, p + "attn_k_conv.weight", TAPS, KV, 0, 1) < 0) return -1;
    if (req2(w_attn_v_conv, p + "attn_v_conv.weight", TAPS, KV, 0, 1) < 0) return -1;
    if (req2(w_attn_post_conv, p + "attn_post_conv.weight", TAPS, E, 0, 1) < 0) return -1;
    if (req2(w_ffn_post_conv, p + "ffn_post_conv.weight", TAPS, E, 0, 1) < 0) return -1;
    if (req2(w_attn_q_clip, p + "attn_q_clip.weight", HD, H, 0, 1) < 0) return -1;
    if (req2(w_attn_rel, p + "attn_rel.weight", E, H * REL, req) < 0) return -1;
    if (req2(w_attn_rel_bias, p + "attn_rel_bias.weight", REL, EXT, req, 1) < 0) return -1;
    if (req2(w_attn_rel_clip, p + "attn_rel_clip.weight", REL, H, 0, 1) < 0) return -1;
    if (req2(w_attn_sink_proj, p + "attn_sink_proj.weight", E, H, req) < 0) return -1;

    // Attention residual queries (canonical or alias; full-attention layers carry [E, 3] for Q/K/V).
    if (phys > 0) {
        const std::string rq_name = p + "attn_res_query.weight";
        bool rq_is_2d3 = false;
        if (!is_swa_blk && gguf && gguf->tensor) {
            maya_gguf_tensor ti{};
            ti.struct_size = sizeof ti;
            if (gguf->tensor(gguf->context, rq_name.c_str(), &ti) == 1 && ti.n_dims == 2 && ti.ne[1] == 3) {
                rq_is_2d3 = true;
            }
        }
        const int rc = rq_is_2d3 ? req2(w_attn_res_query, rq_name, E, 3, 0) : req1(w_attn_res_query, rq_name, E, 0);
        if (rc < 0) return -1;
        if (rc == 0 && req1(w_attn_res_query, p + "attn_res_score", E, 0) < 0) return -1;
    }
    {
        const int rc = req1(w_ffn_res_query, p + "ffn_res_query.weight", E, 0);
        if (rc < 0) return -1;
        if (rc == 0 && req1(w_ffn_res_query, p + "ffn_res_score", E, 0) < 0) return -1;
    }

    // Full-attention layers carry dynamic conv projections and Q/K/V input norms.
    if (!is_swa_blk) {
        const int64_t dyn_out = KVH * TAPS;
        const int inp_norm_req = (attn_norm_rc == 0) ? req : 0;
        if (req2(w_attn_k_conv_proj, p + "attn_k_conv_proj.weight", E, dyn_out, 0) < 0) return -1;
        if (req2(w_attn_v_conv_proj, p + "attn_v_conv_proj.weight", E, dyn_out, 0) < 0) return -1;
        if (req1(w_attn_q_inp_norm, p + "attn_q_inp_norm.weight", E, inp_norm_req) < 0) return -1;
        if (req1(w_attn_k_inp_norm, p + "attn_k_inp_norm.weight", E, inp_norm_req) < 0) return -1;
        if (req1(w_attn_v_inp_norm, p + "attn_v_inp_norm.weight", E, inp_norm_req) < 0) return -1;
    }

    // Looped core controllers (Inkling 2 Mini).
    if (c.is_loop_core(phys)) {
        const int64_t R = c.loop_gate_rank > 0 ? c.loop_gate_rank : 64;
        struct LoopSpec { uint32_t d, f, g; const char * a; const char * b; };
        const LoopSpec specs[4] = {
            {w_loop_attn_down, w_loop_attn_forget, w_loop_attn_gain, "loop_attn_", "loop_q_ctrl_"},
            {w_loop_k_down, w_loop_k_forget, w_loop_k_gain, "loop_k_", "loop_k_ctrl_"},
            {w_loop_v_down, w_loop_v_forget, w_loop_v_gain, "loop_v_", "loop_v_ctrl_"},
            {w_loop_mlp_down, w_loop_mlp_forget, w_loop_mlp_gain, "loop_mlp_", "loop_ffn_ctrl_"},
        };
        for (const LoopSpec & ls : specs) {
            int rc = req2(ls.d, p + ls.a + "down.weight", 2 * E, R, 0);
            if (rc < 0) return -1;
            const char * stem = rc > 0 ? ls.a : ls.b;
            if (rc == 0 && req2(ls.d, p + stem + "down.weight", 2 * E, R, 0) < 0) return -1;
            if (req2(ls.f, p + stem + "forget.weight", R, E, 0) < 0) return -1;
            if (req2(ls.g, p + stem + "gain.weight", R, E, 0) < 0) return -1;
        }
    }

    // MoE router, selection bias, merged or split routed experts, and NVFP4 scales.
    if (req2(w_ffn_gate_inp, p + "ffn_gate_inp.weight", E, NE, req) < 0) return -1;
    if (req1(w_exp_probs_b, p + "exp_probs_b.bias", NE, req) < 0) return -1;

    const std::string gu_name = p + "ffn_gate_up_exps.weight";
    const int gu_rc = req3(w_ffn_gate_up_exps, gu_name, E, 2 * FF, NE, 0);
    if (gu_rc < 0) return -1;
    if (gu_rc > 0) {
        const int need_sc = is_nvfp4(gu_name) ? 1 : 0;
        if (req1(w_ffn_gate_up_scale, p + "ffn_gate_up_exps.scale", NE, need_sc) < 0) return -1;
    } else if (!has_exl3(p + "ffn_gate_up_exps")) {
        const std::string g_name = p + "ffn_gate_exps.weight";
        const std::string u_name = p + "ffn_up_exps.weight";
        if (req3(w_ffn_gate_exps, g_name, E, FF, NE, has_exl3(p + "ffn_gate_exps") ? 0 : req) < 0) return -1;
        if (req3(w_ffn_up_exps, u_name, E, FF, NE, has_exl3(p + "ffn_up_exps") ? 0 : req) < 0) return -1;
        if (req1(w_ffn_gate_scale, p + "ffn_gate_exps.scale", NE, is_nvfp4(g_name) ? 1 : 0) < 0) return -1;
        if (req1(w_ffn_up_scale, p + "ffn_up_exps.scale", NE, is_nvfp4(u_name) ? 1 : 0) < 0) return -1;
    }
    const std::string d_name = p + "ffn_down_exps.weight";
    if (req3(w_ffn_down_exps, d_name, FF, E, NE, has_exl3(p + "ffn_down_exps") ? 0 : req) < 0) return -1;
    if (req1(w_ffn_down_scale, p + "ffn_down_exps.scale", NE, is_nvfp4(d_name) ? 1 : 0) < 0) return -1;

    return 0;
}

inline int forward_real_graph(const real_config & c, maya_step * s, const maya_ops_v1 & ops) {
    if (!s || s->struct_size < sizeof(*s) || !ops.block || !ops.norm_rope || !ops.swa || !ops.kv_step ||
        !ops.epilogue || s->rows == 0 || s->first > s->end || s->end > c.n_layer)
        return -1;
    for (uint32_t il = s->first; il < s->end; ++il) {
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
        nd.rope_kind = MAYA_ROPE_NONE;  // Inkling 2 uses relative bias, no RoPE.
        nd.epilogue = MAYA_EPI_NONE;
        nd.eps = c.rms_eps;
        nd.scale = 1.0f;
        const maya_block_desc nb{il, MAYA_NORM_ROPE, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
        if (ops.norm_rope(s, &nb, &nd)) return -1;

        // Sliding-window attention with sinks, relative bias and L2 clip (full
        // layers set window to max extent and keep sinks + relative bias + clip).
        maya_swa_desc sd{};
        sd.struct_size = sizeof sd;
        sd.layer = il;
        sd.tokens = s->rows;
        sd.n_head = c.n_head;
        sd.n_kv_head = c.n_kv_head;
        sd.head_dim = c.head_dim;
        sd.window = c.is_swa(il) ? c.sliding_window : 0u;
        sd.causal = 1;
        sd.n_sinks = 1;  // One learned per-token sink logit per head.
        sd.l2_clip = c.qk_clip;
        const maya_block_desc sb{il, MAYA_SWA, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
        if (ops.swa(s, &sb, &sd)) return -1;

        const uint64_t kv_values = static_cast<uint64_t>(c.n_kv_head) * static_cast<uint64_t>(c.head_dim);
        if (kv_values == 0 || kv_values > UINT32_MAX) return -1;
        maya_kv_step_desc kd{};
        kd.struct_size = sizeof kd;
        kd.layer = il;
        kd.op = 0;
        kd.format = c.kv_format;
        kd.values = static_cast<uint32_t>(kv_values);
        const maya_block_desc kb{il, MAYA_KV_STEP, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
        if (ops.kv_step(s, &kb, &kd)) return -1;

        maya_epilogue_desc ed{};
        ed.struct_size = sizeof ed;
        ed.layer = il;
        ed.rows = s->rows;
        ed.cols = c.n_ff;
        ed.variant = MAYA_EPI_SWIGLU;
        ed.alpha = c.situ_beta;
        ed.beta = c.situ_linear_beta;
        ed.clamp_lo = -c.situ_linear_beta;
        ed.clamp_hi = c.situ_linear_beta;
        ed.scale = 1.0f;
        const maya_block_desc eb{il, MAYA_EPILOGUE, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
        if (ops.epilogue(s, &eb, &ed)) return -1;

        if (emit_block(MAYA_RESIDUAL_STEER_TAP, true)) return -1;
        if (emit_block(MAYA_MOE, true)) return -1;
    }
    return 0;
}

// ---- Clean DSpark drafter hook (gguf arch "dflash" or mtp.safetensors) -----
struct dspark_spec {
    const char * gguf_arch = "dflash";
    uint32_t block_count = 3;
    uint32_t block_size = 8;
    uint32_t markov_rank = 256;
    uint32_t n_embd = 2304;
    uint32_t n_ff = 9216;
    uint32_t n_head = 24;
    uint32_t n_kv_head = 8;
    uint32_t head_dim = 128;
    uint32_t n_vocab = 201024;
    uint32_t n_vocab_unpadded = 200058;
    uint32_t sliding_window = 1024;
    float rms_eps = 1e-6f;
    float rope_freq_base = 1e6f;
    float final_logit_softcap = 30.0f;
    // 1-based target layer / visit taps as stored in dflash.target_layers.
    uint32_t tap_layers[8] = {5, 23, 41, 48, 0, 0, 0, 0};
    uint32_t n_taps = 4;
    std::vector<uint8_t> swa_pattern;
};

inline const std::vector<const char *> & dspark_global_tensors() {
    static const std::vector<const char *> names = {
        "dspark_fuse.weight",
        "dspark_norm.weight",
        "dspark_hidden_out.weight",
        "dspark_hidden_out.bias",
        "joint_proj.weight",
        "joint_proj.bias",
        "markov_w1.weight",
        "mask_embd.weight",
        "output_norm.weight",
    };
    return names;
}

inline const std::vector<const char *> & dspark_layer_suffixes() {
    static const std::vector<const char *> names = {
        "attn_norm.weight",
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_k_ctx.weight",
        "attn_v_ctx.weight",
        "attn_q_norm.weight",
        "attn_k_norm.weight",
        "attn_k_ctx_norm.weight",
        "attn_output.weight",
        "dflare_norm.weight",
        "ffn_norm.weight",
        "ffn_gate.weight",
        "ffn_up.weight",
        "ffn_down.weight",
    };
    return names;
}

inline bool is_dspark_gguf(const maya_gguf_view & g) {
    if (!g.architecture || std::strcmp(g.architecture, "dflash") != 0) return false;
    if (!g.tensor) return false;
    maya_gguf_tensor ti{};
    ti.struct_size = sizeof ti;
    return g.tensor(g.context, "dspark_hidden_out.weight", &ti) == 1;
}

inline dspark_spec parse_dspark_metadata(const maya_gguf_view & g) {
    if (!is_dspark_gguf(g))
        throw std::runtime_error("dspark: GGUF is not an Inkling 2 DSpark drafter");
    dspark_spec ds{};
    const std::string p = "dflash.";
    ds.block_count = read_u32_or_arr0(g, p + "block_count", 0, true, "dspark");
    if (ds.block_count == 0 || ds.block_count > 64)
        throw std::runtime_error("dspark: block_count out of range");
    ds.block_size = read_u32_or_arr0(g, p + "block_size", 8, false, "dspark");
    ds.markov_rank = read_u32_or_arr0(g, p + "dspark.markov_rank", 256, false, "dspark");
    ds.n_embd = read_u32_or_arr0(g, p + "embedding_length", 0, true, "dspark");
    ds.n_ff = read_u32_or_arr0(g, p + "feed_forward_length", 0, true, "dspark");
    ds.n_head = read_u32_or_arr0(g, p + "attention.head_count", 0, true, "dspark");
    ds.n_kv_head = read_u32_or_arr0(g, p + "attention.head_count_kv", ds.n_head, false, "dspark");
    ds.head_dim = read_u32_or_arr0(g, p + "attention.key_length", 128, false, "dspark");
    ds.n_vocab = read_u32_or_arr0(g, p + "vocab_size", 201024, false, "dspark");
    ds.n_vocab_unpadded = read_u32_or_arr0(g, p + "vocab_size_unpadded", ds.n_vocab, false, "dspark");
    ds.sliding_window = read_u32_or_arr0(g, p + "attention.sliding_window", 1024, false, "dspark");
    ds.rms_eps = read_f32_or(g, p + "attention.layer_norm_rms_epsilon", 1e-6f);
    ds.rope_freq_base = read_f32_or(g, p + "rope.freq_base", 1e6f);
    ds.final_logit_softcap = read_f32_or(g, p + "final_logit_softcapping", 30.0f);
    if (ds.block_size == 0 || ds.block_size > 32 || ds.n_embd == 0 || ds.n_head == 0 || ds.n_kv_head == 0)
        throw std::runtime_error("dspark: invalid drafter geometry");

    if (g.meta_array) {
        uint32_t cnt = 0;
        if (g.meta_array(g.context, (p + "target_layers").c_str(), nullptr, 0, &cnt) == 1 && cnt > 0) {
            if (cnt > 8) throw std::runtime_error("dspark: too many target_layers");
            uint64_t tmp[8] = {};
            if (g.meta_array(g.context, (p + "target_layers").c_str(), tmp, cnt, &cnt) != 1)
                throw std::runtime_error("dspark: failed to read dflash.target_layers");
            ds.n_taps = cnt;
            for (uint32_t i = 0; i < cnt; ++i) {
                if (tmp[i] > UINT32_MAX) throw std::runtime_error("dspark: target_layers entry out of range");
                ds.tap_layers[i] = static_cast<uint32_t>(tmp[i]);
            }
        }
        uint32_t pat_cnt = 0;
        if (g.meta_array(g.context, (p + "attention.sliding_window_pattern").c_str(), nullptr, 0, &pat_cnt) == 1 &&
            pat_cnt >= ds.block_count) {
            std::vector<uint64_t> tmp(pat_cnt);
            if (g.meta_array(g.context, (p + "attention.sliding_window_pattern").c_str(), tmp.data(), pat_cnt,
                             &pat_cnt) == 1) {
                ds.swa_pattern.resize(ds.block_count);
                for (uint32_t i = 0; i < ds.block_count; ++i) ds.swa_pattern[i] = tmp[i] ? 1 : 0;
            }
        }
    }
    return ds;
}

inline std::vector<std::string> dspark_expected_tensors(const dspark_spec & ds) {
    std::vector<std::string> out;
    const auto & globals = dspark_global_tensors();
    const auto & suffixes = dspark_layer_suffixes();
    out.reserve(globals.size() + static_cast<size_t>(ds.block_count) * suffixes.size());
    for (const char * name : globals) out.emplace_back(name);
    for (uint32_t il = 0; il < ds.block_count; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        for (const char * suf : suffixes) out.push_back(p + suf);
    }
    return out;
}

inline size_t verify_dspark_tensors(const maya_gguf_view & g, const dspark_spec & ds,
                                    std::vector<std::string> * missing = nullptr) {
    if (missing) missing->clear();
    if (!g.tensor) return 0;
    size_t mapped = 0;
    for (const std::string & name : dspark_expected_tensors(ds)) {
        maya_gguf_tensor ti{};
        ti.struct_size = sizeof ti;
        if (g.tensor(g.context, name.c_str(), &ti) == 1 && ti.data && ti.nbytes > 0) {
            ++mapped;
        } else if (missing) {
            missing->push_back(name);
        }
    }
    return mapped;
}

// Convert 1-based GGUF dflash.target_layers (1..target_layers, e.g. {5,23,41,48})
// into 0-based Drafter layer indices (0..target_layers-1, e.g. {4,22,40,47}).
inline void normalize_dspark_taps(const dspark_spec & ds, uint32_t target_layers,
                                  std::vector<uint32_t> & out_0based) {
    out_0based.clear();
    if (ds.n_taps == 0 || target_layers == 0) return;
    bool one_based = false;
    for (uint32_t i = 0; i < ds.n_taps; ++i) {
        if (ds.tap_layers[i] == target_layers) one_based = true;
    }
    out_0based.reserve(ds.n_taps);
    for (uint32_t i = 0; i < ds.n_taps; ++i) {
        const uint32_t raw = ds.tap_layers[i];
        if (one_based) {
            if (raw == 0 || raw > target_layers)
                throw std::invalid_argument("dspark: 1-based tap layer out of range");
            out_0based.push_back(raw - 1u);
        } else {
            if (raw >= target_layers)
                throw std::invalid_argument("dspark: 0-based tap layer out of range");
            out_0based.push_back(raw);
        }
    }
}

inline maya::draft::config make_dspark_config(const real_config & c, const uint32_t * taps, uint32_t n_taps,
                                              uint32_t max_drafts = 8) {
    maya::draft::config dc{};
    dc.family = maya::draft::dspark;
    dc.max_drafts = max_drafts;
    dc.vocab = c.n_vocab;
    dc.n_embd = c.n_embd;
    dc.n_layer = c.total_visits();
    dc.tap_layers = taps;
    dc.n_taps = n_taps;
    dc.temperature = 0.0f;
    dc.seed = 1;
    return dc;
}

inline maya::draft::config make_dspark_config(const real_config & c, const dspark_spec & ds,
                                              std::vector<uint32_t> & tap_storage) {
    normalize_dspark_taps(ds, c.total_visits(), tap_storage);
    return make_dspark_config(c, tap_storage.empty() ? nullptr : tap_storage.data(),
                              static_cast<uint32_t>(tap_storage.size()), ds.block_size);
}

// ---- Clean Inkling 2 vision tower hook (projector_type = "inkling2v") ------
struct vision_spec {
    const char * projector_type = "inkling2v";
    uint32_t n_blocks = 23;
    uint32_t vit_embd = 1024;
    uint32_t vit_heads = 16;
    uint32_t vit_ff = 4096;
    uint32_t patch_size = 20;
    uint32_t spatial_merge = 2;
    uint32_t image_size = 640;
    uint32_t projection_dim = 2304;
    float layer_norm_eps = 1e-5f;
};

inline const std::vector<const char *> & vision_global_tensors() {
    static const std::vector<const char *> names = {
        "v.class_embd",
        "v.class_position_embd.weight",
        "v.patch_embd.weight",
        "v.position_embd.weight",
        "v.pre_ln.weight",
        "v.pre_ln.bias",
        "mm.1.weight",
        "mm.2.weight",
    };
    return names;
}

inline const std::vector<const char *> & vision_layer_suffixes() {
    static const std::vector<const char *> names = {
        "attn_k.bias",
        "attn_k.weight",
        "attn_out.bias",
        "attn_out.weight",
        "attn_q.bias",
        "attn_q.weight",
        "attn_v.bias",
        "attn_v.weight",
        "ffn_down.bias",
        "ffn_down.weight",
        "ffn_up.bias",
        "ffn_up.weight",
        "ln1.bias",
        "ln1.weight",
        "ln2.bias",
        "ln2.weight",
        "ls1.weight",
        "ls2.weight",
    };
    return names;
}

inline bool is_vision_gguf(const maya_gguf_view & g) {
    if (!g.architecture || std::strcmp(g.architecture, "clip") != 0) return false;
    if (!g.meta_str) return false;
    const char * proj = nullptr;
    uint32_t len = 0;
    if (g.meta_str(g.context, "clip.vision.projector_type", &proj, &len) != 1 || !proj) return false;
    return len == 9 && std::memcmp(proj, "inkling2v", 9) == 0;
}

inline vision_spec parse_vision_metadata(const maya_gguf_view & g) {
    if (!is_vision_gguf(g))
        throw std::runtime_error("inkling2v: GGUF is not an Inkling 2 vision projector");
    vision_spec vs{};
    const std::string p = "clip.vision.";
    vs.n_blocks = read_u32_or_arr0(g, p + "block_count", 0, true, "inkling2v");
    if (vs.n_blocks == 0 || vs.n_blocks > 128)
        throw std::runtime_error("inkling2v: block_count out of range");
    vs.vit_embd = read_u32_or_arr0(g, p + "embedding_length", 0, true, "inkling2v");
    vs.vit_heads = read_u32_or_arr0(g, p + "attention.head_count", 0, true, "inkling2v");
    vs.vit_ff = read_u32_or_arr0(g, p + "feed_forward_length", 0, true, "inkling2v");
    vs.patch_size = read_u32_or_arr0(g, p + "patch_size", 20, false, "inkling2v");
    vs.spatial_merge = read_u32_or_arr0(g, p + "spatial_merge_size", 2, false, "inkling2v");
    vs.image_size = read_u32_or_arr0(g, p + "image_size", 640, false, "inkling2v");
    vs.projection_dim = read_u32_or_arr0(g, p + "projection_dim", 0, true, "inkling2v");
    vs.layer_norm_eps = read_f32_or(g, p + "attention.layer_norm_epsilon", 1e-5f);
    if (vs.vit_embd == 0 || vs.vit_heads == 0 || vs.patch_size == 0 || vs.spatial_merge == 0)
        throw std::runtime_error("inkling2v: invalid vision geometry");
    return vs;
}

inline std::vector<std::string> vision_expected_tensors(const vision_spec & vs) {
    std::vector<std::string> out;
    const auto & globals = vision_global_tensors();
    const auto & suffixes = vision_layer_suffixes();
    out.reserve(globals.size() + static_cast<size_t>(vs.n_blocks) * suffixes.size());
    for (const char * name : globals) out.emplace_back(name);
    for (uint32_t il = 0; il < vs.n_blocks; ++il) {
        const std::string p = "v.blk." + std::to_string(il) + ".";
        for (const char * suf : suffixes) out.push_back(p + suf);
    }
    return out;
}

inline size_t verify_vision_tensors(const maya_gguf_view & g, const vision_spec & vs,
                                    std::vector<std::string> * missing = nullptr) {
    if (missing) missing->clear();
    if (!g.tensor) return 0;
    size_t mapped = 0;
    for (const std::string & name : vision_expected_tensors(vs)) {
        maya_gguf_tensor ti{};
        ti.struct_size = sizeof ti;
        if (g.tensor(g.context, name.c_str(), &ti) == 1 && ti.data && ti.nbytes > 0) {
            ++mapped;
        } else if (missing) {
            missing->push_back(name);
        }
    }
    return mapped;
}

inline maya::vision::model_shape make_vision_shape(const real_config & c, const vision_spec & vs = {}) {
    maya::vision::model_shape sh{};
    sh.n_embd = c.n_embd;
    sh.patch = vs.patch_size;
    sh.merge = vs.spatial_merge;
    sh.min_pixels = vs.patch_size * vs.spatial_merge * vs.patch_size * vs.spatial_merge;
    sh.max_pixels = vs.image_size * vs.image_size * 4u;
    sh.bytes_per_row = static_cast<uint64_t>(c.n_embd) * sizeof(float) * 4u;
    return sh;
}

// ---- Expert Parallel hook & FP8 KV hook ------------------------------------
inline maya::multigpu::ep_plan make_ep_plan(const real_config & c, uint32_t devices, uint64_t bytes_per_expert,
                                            const uint64_t * capacities = nullptr) {
    std::vector<uint64_t> sizes(c.n_expert, bytes_per_expert);
    return maya::multigpu::plan_expert_parallel(devices, sizes.data(), c.n_expert, capacities);
}

inline maya::kv::config make_kv_config(const real_config & c, uint64_t ring_cells, bool spill_enabled = false,
                                       uint64_t spill_limit = 0) {
    maya::kv::config kc{};
    kc.n_kv_head = c.n_kv_head;
    kc.head_dim = c.head_dim;
    kc.format = static_cast<maya_kv_format>(c.kv_format);
    kc.ring_cells = ring_cells;
    kc.spill_enabled = spill_enabled;
    kc.spill_limit_bytes = spill_limit;
    return kc;
}

inline bool quant_hooks_available() {
    const auto & reg = maya::quantreg::builtin();
    return reg.find(maya::quantreg::nvfp4) != nullptr && reg.find(maya::quantreg::iq1_s) != nullptr &&
           reg.find(maya::quantreg::iq2_xxs) != nullptr && reg.find(maya::quantreg::iq4_xs) != nullptr;
}

}  // namespace maya::ik2
