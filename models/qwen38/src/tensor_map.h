// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
#pragma once

#include "model_recipe.h"
#include "module_hooks.h"

#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace {
namespace w1 {

using namespace maya::recipe;

constexpr uint32_t kDefaultMaxExperts = 512;
constexpr uint32_t kDefaultTopK = 10;
constexpr uint64_t kDefaultPleTableBytes = 28800000000ull;  // ~28.8 GB IQ4_NL table on SSD

inline bool tensor_present(const maya_gguf_view &g, const char *name) {
    if (!g.tensor || !name) return false;
    maya_gguf_tensor info{};
    info.struct_size = sizeof info;
    return g.tensor(g.context, name, &info) == 1;
}

inline bool detect_real_gguf(const maya_gguf_view &g) {
    const char *layout = nullptr;
    uint32_t layout_len = 0;
    if (g.meta_str && g.meta_str(g.context, "maya.tensor_layout", &layout, &layout_len) == 1) {
        if (layout_len == 9 && std::memcmp(layout, "real_gguf", 9) == 0) return true;
    }
    return tensor_present(g, "blk.0.attn_norm.weight") ||
           tensor_present(g, "blk.0.ffn_gate_inp.weight") ||
           tensor_present(g, "blk.0.hc_attn_norm.weight");
}

inline std::string resolve_prefix(const maya_gguf_view &g, const char *fallback) {
    const char *text = nullptr;
    uint32_t len = 0;
    if (g.meta_str && g.meta_str(g.context, "maya.meta_prefix", &text, &len) == 1 && len > 0) {
        return std::string(text, len);
    }
    if (g.architecture && *g.architecture) {
        const std::string arch(g.architecture);
        uint64_t tmp = 0;
        if (g.meta_u64 && g.meta_u64(g.context, (arch + ".block_count").c_str(), &tmp) == 1) return arch;
    }
    return std::string(fallback);
}

inline void load_real_gguf(const maya_model_files *files, const model_config_view &defaults,
                           model_config_state &state, const char *default_prefix) {
    const maya_gguf_view &g = *files->gguf;
    const std::string prefix = resolve_prefix(g, default_prefix);
    const std::string p = prefix + ".";
    const char *arch = prefix.c_str();

    model_config_view v = defaults;
    v.layers = state.layers;
    v.n_layer = meta_u32_or(g, p + "block_count", files->n_layer, true, arch);
    if (v.n_layer == 0 || v.n_layer > 128 || v.n_layer != files->n_layer)
        throw std::runtime_error(prefix + ": block_count mismatch with layer geometry");
    v.n_embd = meta_u32_or(g, p + "embedding_length", 0, true, arch);
    v.n_head = meta_u32_or(g, p + "attention.head_count", 0, true, arch);
    v.n_kv_head = meta_u32_or(g, p + "attention.head_count_kv", v.n_head, false, arch);
    v.head_dim = v.n_head ? v.n_embd / v.n_head : 0;
    v.head_dim = meta_u32_or(g, p + "attention.key_length", v.head_dim, false, arch);
    v.n_expert = meta_u32_or(g, p + "expert_count", kDefaultMaxExperts, true, arch);
    v.n_expert_used = meta_u32_or(g, p + "expert_used_count", kDefaultTopK, false, arch);
    v.n_ff = meta_u32_or(g, p + "feed_forward_length", defaults.n_ff, true, arch);
    const uint32_t ff_exp = meta_u32_or(g, p + "expert_feed_forward_length", v.n_ff, false, arch);
    v.n_shared = meta_u32_or(g, p + "expert_shared_feed_forward_length", ff_exp, false, arch);
    v.hc_mult = meta_u32_or(g, p + "hyper_connection.count", 0, false, arch);
    v.n_rot = meta_u32_or(g, p + "rope.dimension_count", v.head_dim, false, arch);
    v.window = meta_u32_or(g, p + "attention.sliding_window", defaults.window, false, arch);
    uint32_t vocab = meta_u32_or(g, p + "vocab_size", 0, false, arch);
    if (vocab == 0 && g.meta_array) {
        uint32_t count = 0;
        if (g.meta_array(g.context, "tokenizer.ggml.tokens", nullptr, 0, &count) == 1) vocab = count;
    }
    v.n_vocab = vocab ? vocab : defaults.n_vocab;

    if (v.n_embd == 0 || v.n_head == 0 || v.head_dim == 0)
        throw std::runtime_error(prefix + ": embedding_length, head_count and key_length must be positive");
    if (static_cast<uint64_t>(v.n_embd) != static_cast<uint64_t>(v.n_head) * static_cast<uint64_t>(v.head_dim))
        throw std::runtime_error(prefix + ": embedding_length is not head_count * key_length");
    if (v.n_kv_head == 0 || v.n_head % v.n_kv_head != 0)
        throw std::runtime_error(prefix + ": attention.head_count_kv must divide attention.head_count");
    if (v.n_expert == 0 || v.n_expert > 1024 || v.n_expert_used == 0 || v.n_expert_used > v.n_expert)
        throw std::runtime_error(prefix + ": invalid expert routing geometry");
    if (v.n_ff == 0 || ff_exp == 0 || v.n_shared == 0 || v.n_vocab == 0)
        throw std::runtime_error(prefix + ": feed_forward_length and vocab_size must be positive");
    if (v.n_rot == 0 || (v.n_rot & 1u) != 0 || v.n_rot > v.head_dim)
        throw std::runtime_error(prefix + ": invalid rope.dimension_count");
    if (v.hc_mult != 0 && (v.hc_mult < 2 || v.hc_mult > 8))
        throw std::runtime_error(prefix + ": invalid hyper_connection.count");

    uint8_t kv_fmt = MAYA_KV_Q8;
    const char *fmt = nullptr;
    uint32_t fmt_len = 0;
    if (g.meta_str && g.meta_str(g.context, (p + "kv_format").c_str(), &fmt, &fmt_len) == 1) {
        const int parsed = parse_kv_format(fmt, fmt_len);
        if (parsed == 0) throw std::runtime_error(prefix + ": unknown kv_format");
        kv_fmt = static_cast<uint8_t>(parsed);
    }

    for (uint32_t il = 0; il < v.n_layer; ++il) {
        layer_recipe r{};
        r.mixer = files->is_recr[il] ? mixer_kda : mixer_gqa;
        r.norm_kind = MAYA_NORM_RMS;
        r.epilogue = MAYA_EPI_SWIGLU;
        r.kv_format = kv_fmt;
        r.flags = flag_moe;
        if (files->is_ple[il]) r.flags = static_cast<uint8_t>(r.flags | flag_ple);
        if (v.hc_mult > 1) r.flags = static_cast<uint8_t>(r.flags | flag_hc);
        if (il + 1 == v.n_layer) r.flags = static_cast<uint8_t>(r.flags | flag_drafter_tap);
        state.layers[il] = r;
    }

    state.view = v;
    state.ff_exp = ff_exp;
    state.kv_lora_rank = v.head_dim;
    state.clamp_limit = 7.0f;
    state.real_gguf_layout = true;
}

inline int bind_real_gguf(const model_config_state &state, maya_binder *b) {
    const model_config_view &c = state.view;
    if (!b || b->struct_size < sizeof(*b) || !b->tensor || !c.layers || b->layer >= c.n_layer) return -1;
    const uint32_t il = b->layer;
    const layer_recipe &r = c.layers[il];
    const int req = b->required != 0 ? 1 : 0;
    const int64_t E = c.n_embd;
    const int64_t H = c.n_head;
    const int64_t HD = c.head_dim;
    const int64_t HC = c.hc_mult > 1 ? c.hc_mult : 4;
    const int64_t NE = c.n_expert;
    const int64_t FF = state.ff_exp > 0 ? state.ff_exp : c.n_ff;
    const int64_t NS = c.n_shared;

    auto bind_one = [&](uint32_t role, const char *suffix, const int64_t *dims, size_t rank, int required,
                        int flat) -> int {
        char name[128];
        std::snprintf(name, sizeof name, "blk.%u.%s", static_cast<unsigned>(il), suffix);
        return b->tensor(b->context, role, name, dims, rank, required, flat);
    };
    auto bind_alt = [&](uint32_t role, const char *primary, const char *fallback, const int64_t *dims, size_t rank,
                        int required, int flat) -> int {
        int rc = bind_one(role, primary, dims, rank, 0, flat);
        if (rc != 0) return rc;
        return bind_one(role, fallback, dims, rank, required, flat);
    };

    const int64_t d1_E[1] = {E};
    const int64_t d2_EE[2] = {E, E};
    const int64_t d1_HD[1] = {HD};
    const int64_t d2_EH[2] = {E, H};
    const int64_t d2_conv[2] = {3 * E, 4};

    // Norms and optional hyper-connection stream tensors.
    if (bind_alt(role_block_norm, "attn_norm.weight", "norm.weight", d1_E, 1, req, 1) < 0) return -1;
    if (bind_one(role_ffn_norm, "ffn_norm.weight", d1_E, 1, 0, 1) < 0) return -1;
    if (layer_hc(r)) {
        const int64_t d_hc_norm[2] = {E, HC};
        const int64_t d_hc_mix[2] = {HC, HC};
        if (bind_alt(role_hc_norm, "hc_attn_norm.weight", "hc_norm.weight", d_hc_norm, 2, req, 1) < 0) return -1;
        if (bind_one(role_hc_mix, "hc_mix.weight", d_hc_mix, 2, req, 1) < 0) return -1;
    }

    // PLE side-table layer projections (side-table rows themselves stay on direct-I/O storage).
    if (layer_ple(r)) {
        if (bind_one(role_ple_key, "ple_key.weight", d2_EE, 2, req, 0) < 0) return -1;
        if (bind_one(role_ple_value, "ple_value.weight", d2_EE, 2, req, 0) < 0) return -1;
        const int64_t d1_1[1] = {1};
        if (bind_one(role_side_table, "side_table.scale", d1_1, 1, 0, 1) < 0) return -1;
    }

    // Sequence mixer: recurrent linear attention or full GQA attention.
    if (r.mixer == mixer_kda) {
        if (bind_alt(role_kda_q, "attn_q.weight", "kda_q.weight", d2_EE, 2, req, 0) < 0) return -1;
        if (bind_alt(role_kda_k, "attn_k.weight", "kda_k.weight", d2_EE, 2, req, 0) < 0) return -1;
        if (bind_alt(role_kda_v, "attn_v.weight", "kda_v.weight", d2_EE, 2, req, 0) < 0) return -1;
        if (bind_alt(role_kda_alpha, "ssm_alpha.weight", "kda_alpha.weight", d2_EH, 2, req, 0) < 0) return -1;
        if (bind_alt(role_kda_beta, "ssm_beta.weight", "kda_beta.weight", d2_EH, 2, req, 0) < 0) return -1;
        if (bind_alt(role_kda_conv, "ssm_conv1d.weight", "kda_conv.weight", d2_conv, 2, req, 0) < 0) return -1;
        if (bind_alt(role_kda_norm, "ssm_norm.weight", "kda_norm.weight", d1_HD, 1, req, 1) < 0) return -1;
        if (bind_alt(role_kda_out, "ssm_out.weight", "kda_out.weight", d2_EE, 2, req, 0) < 0) return -1;
        if (bind_one(role_kda_gate, "attn_gate.weight", d2_EE, 2, 0, 0) < 0) return -1;
    } else {
        if (bind_alt(role_gqa_q, "attn_q.weight", "gqa_q.weight", d2_EE, 2, req, 0) < 0) return -1;
        if (bind_alt(role_gqa_k, "attn_k.weight", "gqa_k.weight", d2_EE, 2, req, 0) < 0) return -1;
        if (bind_alt(role_gqa_v, "attn_v.weight", "gqa_v.weight", d2_EE, 2, req, 0) < 0) return -1;
        if (bind_alt(role_gqa_o, "attn_output.weight", "gqa_o.weight", d2_EE, 2, req, 0) < 0) return -1;
        if (bind_alt(role_gqa_q_norm, "attn_q_norm.weight", "gqa_q_norm.weight", d1_HD, 1, 0, 1) < 0) return -1;
        if (bind_alt(role_gqa_k_norm, "attn_k_norm.weight", "gqa_k_norm.weight", d1_HD, 1, 0, 1) < 0) return -1;
    }

    // 512-expert MoE routing + routed experts (fused gate_up or split gate/up) + shared expert.
    if (layer_moe(r)) {
        const int64_t d_router[2] = {E, NE};
        const int64_t d_rbias[1] = {NE};
        const int64_t d_gu3[3] = {E, 2 * FF, NE};
        const int64_t d_g3[3] = {E, FF, NE};
        const int64_t d_d3[3] = {FF, E, NE};
        if (bind_one(role_moe_router, "ffn_gate_inp.weight", d_router, 2, req, 0) < 0) return -1;
        if (bind_one(role_moe_router_bias, "exp_probs_b.bias", d_rbias, 1, 0, 1) < 0) return -1;
        const int gu_rc = bind_one(role_moe_gate_up, "ffn_gate_up_exps.weight", d_gu3, 3, 0, 0);
        if (gu_rc < 0) return -1;
        if (gu_rc == 0) {
            if (bind_one(role_moe_gate, "ffn_gate_exps.weight", d_g3, 3, req, 0) < 0) return -1;
            if (bind_one(role_moe_up, "ffn_up_exps.weight", d_g3, 3, req, 0) < 0) return -1;
        }
        if (bind_one(role_moe_down, "ffn_down_exps.weight", d_d3, 3, req, 0) < 0) return -1;

        const int64_t d_sg[2] = {E, NS};
        const int64_t d_sd[2] = {NS, E};
        const int sg_rc = bind_one(role_moe_shared_gate, "ffn_gate_shexp.weight", d_sg, 2, 0, 0);
        if (sg_rc < 0) return -1;
        if (sg_rc == 1) {
            if (bind_one(role_moe_shared_up, "ffn_up_shexp.weight", d_sg, 2, req, 0) < 0) return -1;
            if (bind_one(role_moe_shared_down, "ffn_down_shexp.weight", d_sd, 2, req, 0) < 0) return -1;
            if (bind_one(role_moe_shared_gate_inp, "ffn_gate_inp_shexp.weight", d1_E, 1, 0, 1) < 0) return -1;
        }
    }

    if (layer_has(r, flag_drafter_tap)) {
        if (bind_alt(role_drafter_proj, "nextn.eh_proj.weight", "drafter_proj.weight", d2_EE, 2, 0, 0) < 0) return -1;
    }

    if (il == 0) {
        role_binding globals[3];
        const uint32_t m = collect_global_bindings(c, globals, 3);
        for (uint32_t i = 0; i < m; ++i) {
            if (!req) globals[i].required = 0;
            const role_binding &t = globals[i];
            const int rc = b->tensor(b->context, t.role, t.name, t.dims, t.rank, t.required, t.flat);
            if (rc < 0 || (t.required && rc == 0)) return -1;
        }
    }
    return 0;
}

inline const maya_vision_hooks_v1 *vision_hooks() noexcept {
    static const maya_vision_hooks_v1 hooks = {
        sizeof(maya_vision_hooks_v1),
        2048u,       /* n_embd */
        14u,         /* patch */
        2u,          /* merge */
        4u * 28u * 28u,
        2048u * 2048u,
        0u,          /* CPU vision runtime at W1; GPU lending joins at W2 */
        8192u,       /* bytes_per_row */
        "qwen3vl",
        "v."
    };
    return &hooks;
}

inline const maya_drafter_hooks_v1 *drafter_hooks() noexcept {
    static const uint32_t kTaps[] = {47u};
    static const maya_drafter_hooks_v1 hooks = {
        sizeof(maya_drafter_hooks_v1),
        1u,          /* MTP family */
        4u,          /* max_drafts */
        1u,          /* room_invariant */
        1u,
        kTaps,
        0u,
        0u,
        "blk.48.nextn."
    };
    return &hooks;
}

inline int cost_override(const model_config_state &state, const maya_plan_req *req, maya_cost_model *out) {
    if (!req || !out || req->struct_size < sizeof(*req) || out->struct_size < sizeof(*out)) return -1;
    const model_config_view &c = state.view;
    uint32_t attn_layers = 0;
    uint32_t ple_layers = 0;
    for (uint32_t i = 0; i < c.n_layer; ++i) {
        if (!layer_recurrent(c.layers[i])) ++attn_layers;
        if (layer_ple(c.layers[i])) ++ple_layers;
    }
    const uint32_t kv_vals = c.n_kv_head * c.head_dim;
    const uint32_t kv_fmt = req->kv_format ? req->kv_format : static_cast<uint32_t>(MAYA_KV_Q8);
    const uint64_t row_b = kv_fmt == MAYA_KV_F32 ? static_cast<uint64_t>(kv_vals) * 4ull
                         : (kv_fmt == MAYA_KV_F16 ? static_cast<uint64_t>(kv_vals) * 2ull
                                                  : static_cast<uint64_t>(kv_vals));
    const uint64_t kv_per_tok = static_cast<uint64_t>(attn_layers) * 2ull * row_b;
    const uint64_t resident_toks = req->kv_ring_cells > 0 ? req->kv_ring_cells : req->context_tokens;

    *out = maya_cost_model{};
    out->struct_size = sizeof(*out);
    out->kv_bytes_per_token = kv_per_tok;
    out->kv_resident_bytes = kv_per_tok * resident_toks;
    out->kv_spill_bytes = (req->kv_spill_enabled && req->context_tokens > resident_toks)
                              ? kv_per_tok * (req->context_tokens - resident_toks)
                              : 0ull;
    // Hard rule R2 / checklist 2.8: PLE side tables NEVER auto-load into RAM.
    out->side_table_ram_bytes = 0ull;
    out->side_table_storage_bytes = ple_layers > 0 ? kDefaultPleTableBytes : 0ull;
    out->drafter_extra_bytes = 0ull;
    out->tp_supported = 0u;
    out->tp_units = c.n_head;
    out->host_ar_exact = 0u;
    out->mixed_gate_up = 1u;
    return 0;
}

inline int emit_info(const model_config_state &state, maya_kv_sink *sink) {
    if (!sink || sink->struct_size < sizeof(*sink) || !sink->emit) return -1;
    char buf[32];
    std::snprintf(buf, sizeof buf, "%u", static_cast<unsigned>(state.view.n_expert));
    if (sink->emit(sink->context, "max_experts", buf) != 0) return -1;
    if (sink->emit(sink->context, "ple_direct_io", "1") != 0) return -1;
    if (sink->emit(sink->context, "vision_tower", "qwen3vl_cpu") != 0) return -1;
    if (sink->emit(sink->context, "tensor_map", state.real_gguf_layout ? "real_gguf_v1" : "recipe_v1") != 0)
        return -1;
    return 0;
}

}  // namespace w1
}  // namespace
