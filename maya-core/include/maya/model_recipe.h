// SPDX-License-Identifier: MIT
// Spec: docs/maya-core/spec/modules.md
#pragma once

#include "blocks.h"
#include "core_blocks.h"
#include "ops.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

namespace maya::recipe {

enum mixer_kind : uint8_t {
    mixer_kda = 1,
    mixer_mla = 2,
    mixer_msa = 3,
    mixer_swa = 4,
    mixer_gqa = 5
};

enum layer_flag : uint8_t {
    flag_moe          = 1u << 0,
    flag_ple          = 1u << 1,
    flag_engram       = 1u << 2,
    flag_hc           = 1u << 3,
    flag_swa_sinks    = 1u << 4,
    flag_rel_bias     = 1u << 5,
    flag_l2_clip      = 1u << 6,
    flag_drafter_tap  = 1u << 7
};

enum cap_flag : uint32_t {
    cap_vision   = 1u << 0,
    cap_mtp      = 1u << 1,
    cap_parallel = 1u << 2
};

enum weight_role : uint32_t {
    role_block_norm  = 0x10001,
    role_hc_norm     = 0x10002,
    role_hc_mix      = 0x10003,
    role_ple_key     = 0x10004,
    role_ple_value   = 0x10005,
    role_engram_key  = 0x10006,
    role_engram_value = 0x10007,
    role_side_table  = 0x10008,
    role_kda_q       = 0x10009,
    role_kda_k       = 0x1000a,
    role_kda_v       = 0x1000b,
    role_kda_alpha   = 0x1000c,
    role_kda_beta    = 0x1000d,
    role_kda_conv    = 0x1000e,
    role_kda_norm    = 0x1000f,
    role_kda_out     = 0x10010,
    role_mla_q_a     = 0x10011,
    role_mla_q_b     = 0x10012,
    role_mla_kv_a    = 0x10013,
    role_mla_kv_b    = 0x10014,
    role_mla_o       = 0x10015,
    role_msa_q       = 0x10016,
    role_msa_k       = 0x10017,
    role_msa_v       = 0x10018,
    role_msa_o       = 0x10019,
    role_msa_index_q = 0x1001a,
    role_msa_index_k = 0x1001b,
    role_swa_q       = 0x1001c,
    role_swa_k       = 0x1001d,
    role_swa_v       = 0x1001e,
    role_swa_o       = 0x1001f,
    role_swa_sink    = 0x10020,
    role_swa_rel_bias = 0x10021,
    role_gqa_q       = 0x10022,
    role_gqa_k       = 0x10023,
    role_gqa_v       = 0x10024,
    role_gqa_o       = 0x10025,
    role_gqa_q_norm  = 0x10026,
    role_gqa_k_norm  = 0x10027,
    role_moe_router  = 0x10028,
    role_moe_gate_up = 0x10029,
    role_moe_down    = 0x1002a,
    role_moe_shared  = 0x1002b,
    role_drafter_proj = 0x1002c,
    role_vision_proj = 0x1002d,
    role_tok_embd    = 0x1002e,
    role_output_norm = 0x1002f,
    role_output      = 0x10030,
    role_ffn_norm    = 0x10031,
    role_moe_gate    = 0x10032,
    role_moe_up      = 0x10033,
    role_moe_router_bias = 0x10034,
    role_moe_shared_gate = 0x10035,
    role_moe_shared_up   = 0x10036,
    role_moe_shared_down = 0x10037,
    role_moe_shared_gate_inp = 0x10038,
    role_dense_gate  = 0x10039,
    role_dense_up    = 0x1003a,
    role_dense_down  = 0x1003b,
    role_mla_q_a_norm = 0x1003c,
    role_mla_kv_a_norm = 0x1003d,
    role_kda_gate    = 0x1003e,
    role_side_norm_key = 0x1003f,
    role_side_norm_query = 0x10040,
    role_side_norm_conv = 0x10041,
    role_side_conv1d = 0x10042,
    role_mtp_eh_proj = 0x10043,
    role_mtp_enorm   = 0x10044,
    role_mtp_hnorm   = 0x10045
};

struct layer_recipe {
    uint8_t mixer = mixer_gqa;
    uint8_t norm_kind = MAYA_NORM_RMS;
    uint8_t epilogue = MAYA_EPI_SWIGLU;
    uint8_t kv_format = MAYA_KV_F16;
    uint8_t flags = flag_moe;
};

struct model_config_view {
    uint32_t n_layer = 0;
    uint32_t n_embd = 0;
    uint32_t n_head = 0;
    uint32_t n_kv_head = 0;
    uint32_t head_dim = 0;
    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;
    uint32_t n_ff = 0;
    uint32_t n_shared = 0;
    uint32_t hc_mult = 0;
    uint32_t n_rot = 0;
    uint32_t n_vocab = 0;
    uint32_t window = 0;
    uint32_t capabilities = 0;
    const layer_recipe *layers = nullptr;
    const char *const *metadata_keys = nullptr;
    uint32_t n_metadata_keys = 0;
};

inline bool layer_recurrent(const layer_recipe &r) { return r.mixer == mixer_kda; }
inline bool layer_side(const layer_recipe &r) { return (r.flags & (flag_ple | flag_engram)) != 0; }
inline bool layer_ple(const layer_recipe &r) { return (r.flags & flag_ple) != 0; }
inline bool layer_engram(const layer_recipe &r) { return (r.flags & flag_engram) != 0; }
inline bool layer_hc(const layer_recipe &r) { return (r.flags & flag_hc) != 0; }
inline bool layer_moe(const layer_recipe &r) { return (r.flags & flag_moe) != 0; }
inline bool layer_has(const layer_recipe &r, uint8_t bit) { return (r.flags & bit) != 0; }

inline int geometry_of(const model_config_view &c, maya_geometry *g) {
    if (!g || g->struct_size < sizeof(*g) || !c.layers || c.n_layer == 0) return -1;
    *g = {sizeof(*g), c.n_layer, 0, 0, 0};
    for (uint32_t i = 0; i < c.n_layer; ++i) {
        if (layer_recurrent(c.layers[i])) ++g->recurrent_layers;
        else ++g->attention_layers;
        if (layer_side(c.layers[i])) ++g->side_layers;
    }
    return 0;
}

inline int state_of(const model_config_view &c, maya_state_layout *s) {
    if (!s || s->struct_size < sizeof(*s) || !c.layers || s->capacity < c.n_layer || !s->cuttable_kv ||
        !s->fixed_recurrence || !s->fixed_side)
        return -1;
    for (uint32_t i = 0; i < c.n_layer; ++i) {
        const bool rec = layer_recurrent(c.layers[i]);
        s->cuttable_kv[i] = rec ? 0 : 1;
        s->fixed_recurrence[i] = rec ? 1 : 0;
        s->fixed_side[i] = layer_side(c.layers[i]) ? 1 : 0;
    }
    return 0;
}

// One tensor request of a layer or of the model. Shapes are in ggml order: dims[0] is the contiguous dimension
// (the matrix input width for a two-dimensional weight).
struct role_binding {
    uint32_t role;
    char name[96];
    int64_t dims[3];
    uint32_t rank;
    uint8_t flat;
    uint8_t required;
};

inline uint32_t collect_layer_bindings(const model_config_view &c, uint32_t il, role_binding *out, uint32_t cap) {
    if (!c.layers || il >= c.n_layer || !out) return 0;
    const layer_recipe &r = c.layers[il];
    const int64_t E = c.n_embd;
    const int64_t H = c.n_head;
    const int64_t HD = c.head_dim;
    const int64_t HC = c.hc_mult > 0 ? c.hc_mult : 4;
    const int64_t ROT = c.n_rot > 0 ? c.n_rot : 32;
    const uint32_t msa_dim = 32;
    uint32_t n = 0;
    auto add = [&](uint32_t role, const char *key, int required, int flat, int64_t d0, int64_t d1 = 1,
                   int64_t d2 = 1) {
        if (n >= cap) return;
        role_binding &b = out[n++];
        std::snprintf(b.name, sizeof b.name, "blk.%u.%s", static_cast<unsigned>(il), key);
        b.role = role;
        b.dims[0] = d0;
        b.dims[1] = d1;
        b.dims[2] = d2;
        b.rank = d2 != 1 ? 3u : (d1 != 1 ? 2u : 1u);
        b.flat = static_cast<uint8_t>(flat != 0);
        b.required = static_cast<uint8_t>(required != 0);
    };
    const int needed = 1;
    add(role_block_norm, "norm.weight", needed, 1, E);
    if (layer_hc(r)) {
        add(role_hc_norm, "hc_norm.weight", needed, 1, E, HC);
        add(role_hc_mix, "hc_mix.weight", needed, 1, HC, HC);
    }
    if (layer_ple(r)) {
        add(role_ple_key, "ple_key.weight", 0, 0, E, E);
        add(role_ple_value, "ple_value.weight", 0, 0, E, E);
    }
    if (layer_engram(r)) {
        add(role_engram_key, "engram_key.weight", 0, 0, E, E);
        add(role_engram_value, "engram_value.weight", 0, 0, E, E);
    }
    if (layer_side(r)) add(role_side_table, "side_table.scale", 0, 1, 1);
    switch (r.mixer) {
    case mixer_kda:
        add(role_kda_q, "kda_q.weight", needed, 0, E, E);
        add(role_kda_k, "kda_k.weight", needed, 0, E, E);
        add(role_kda_v, "kda_v.weight", needed, 0, E, E);
        add(role_kda_alpha, "kda_alpha.weight", needed, 0, E, H);
        add(role_kda_beta, "kda_beta.weight", needed, 0, E, H);
        add(role_kda_conv, "kda_conv.weight", needed, 0, 3 * E, 4);
        add(role_kda_norm, "kda_norm.weight", needed, 1, HD);
        add(role_kda_out, "kda_out.weight", needed, 0, E, E);
        break;
    case mixer_mla:
        add(role_mla_q_a, "mla_q_a.weight", needed, 0, E, H * HD);
        add(role_mla_q_b, "mla_q_b.weight", needed, 0, E, H * ROT);
        add(role_mla_kv_a, "mla_kv_a.weight", needed, 0, E, HD);
        add(role_mla_kv_b, "mla_kv_b.weight", needed, 0, E, ROT);
        add(role_mla_o, "mla_o.weight", needed, 0, E, E);
        break;
    case mixer_msa:
        add(role_msa_q, "msa_q.weight", needed, 0, E, E);
        add(role_msa_k, "msa_k.weight", needed, 0, E, E);
        add(role_msa_v, "msa_v.weight", needed, 0, E, E);
        add(role_msa_o, "msa_o.weight", needed, 0, E, E);
        add(role_msa_index_q, "msa_index_q.weight", needed, 0, E, msa_dim);
        add(role_msa_index_k, "msa_index_k.weight", needed, 0, E, msa_dim);
        break;
    case mixer_swa:
        add(role_swa_q, "swa_q.weight", needed, 0, E, E);
        add(role_swa_k, "swa_k.weight", needed, 0, E, E);
        add(role_swa_v, "swa_v.weight", needed, 0, E, E);
        add(role_swa_o, "swa_o.weight", needed, 0, E, E);
        if (layer_has(r, flag_swa_sinks)) add(role_swa_sink, "swa_sink.weight", 0, 1, 4 * H);
        if (layer_has(r, flag_rel_bias)) {
            add(role_swa_rel_bias, "swa_rel_bias.weight", 0, 1, H * (2 * static_cast<int64_t>(c.window) + 1));
        }
        break;
    case mixer_gqa:
        add(role_gqa_q, "gqa_q.weight", needed, 0, E, E);
        add(role_gqa_k, "gqa_k.weight", needed, 0, E, E);
        add(role_gqa_v, "gqa_v.weight", needed, 0, E, E);
        add(role_gqa_o, "gqa_o.weight", needed, 0, E, E);
        add(role_gqa_q_norm, "gqa_q_norm.weight", needed, 1, HD);
        add(role_gqa_k_norm, "gqa_k_norm.weight", needed, 1, HD);
        break;
    default:
        return 0;
    }
    if (layer_moe(r)) {
        add(role_moe_router, "moe_router.weight", needed, 0, E, static_cast<int64_t>(c.n_expert));
        add(role_moe_gate_up, "moe_gate_up.weight", needed, 0, E, 2 * static_cast<int64_t>(c.n_ff));
        add(role_moe_down, "moe_down.weight", needed, 0, static_cast<int64_t>(c.n_ff), E);
        add(role_moe_shared, "moe_shared.weight", needed, 0, E, static_cast<int64_t>(c.n_shared));
    }
    if (layer_has(r, flag_drafter_tap)) add(role_drafter_proj, "drafter_proj.weight", 0, 0, E, E);
    if ((c.capabilities & cap_vision) && il == 0) add(role_vision_proj, "vision_proj.weight", 0, 0, E, E);
    return n;
}

inline uint32_t collect_global_bindings(const model_config_view &c, role_binding *out, uint32_t cap) {
    if (!out || cap < 3) return 0;
    const int64_t E = c.n_embd;
    const int64_t V = c.n_vocab;
    auto fill = [&](uint32_t index, uint32_t role, const char *name, int required, int flat, int64_t d0,
                    int64_t d1 = 1, int64_t d2 = 1) {
        role_binding &b = out[index];
        std::snprintf(b.name, sizeof b.name, "%s", name);
        b.role = role;
        b.dims[0] = d0;
        b.dims[1] = d1;
        b.dims[2] = d2;
        b.rank = d2 != 1 ? 3u : (d1 != 1 ? 2u : 1u);
        b.flat = static_cast<uint8_t>(flat != 0);
        b.required = static_cast<uint8_t>(required != 0);
    };
    fill(0, role_tok_embd, "token_embd.weight", 1, 0, E, V);
    fill(1, role_output_norm, "output_norm.weight", 1, 1, E);
    fill(2, role_output, "output.weight", 0, 0, E, V);
    return 3;
}

inline int bind_tensors(const model_config_view &c, maya_binder *b) {
    if (!b || b->struct_size < sizeof(*b) || !b->tensor || !c.layers || b->layer >= c.n_layer) return -1;
    role_binding list[48];
    auto run = [&](const role_binding *items, uint32_t count) {
        for (uint32_t i = 0; i < count; ++i) {
            const role_binding &t = items[i];
            const int rc = b->tensor(b->context, t.role, t.name, t.dims, t.rank, t.required, t.flat);
            if (rc < 0) return false;
            if (t.required && rc == 0) return false;
        }
        return true;
    };
    const uint32_t n = collect_layer_bindings(c, b->layer, list, 48);
    if (n == 0 || !run(list, n)) return -1;
    if (b->layer == 0) {
        role_binding globals[3];
        const uint32_t m = collect_global_bindings(c, globals, 3);
        const int required = b->required != 0;
        for (uint32_t i = 0; i < m; ++i) {
            if (!required) globals[i].required = 0;
            const role_binding &t = globals[i];
            const int rc = b->tensor(b->context, t.role, t.name, t.dims, t.rank, t.required, t.flat);
            if (rc < 0) return -1;
            if (t.required && rc == 0) return -1;
        }
    }
    return 0;
}

inline const char *kv_format_name(uint8_t format) {
    switch (format) {
    case MAYA_KV_F32: return "f32";
    case MAYA_KV_F16: return "f16";
    case MAYA_KV_Q8: return "q8";
    case MAYA_KV_FP8: return "fp8";
    case MAYA_KV_FP4: return "fp4";
    case MAYA_KV_MLA_FP8: return "mla_fp8";
    case MAYA_KV_MLA_FP4: return "mla_fp4";
    case MAYA_KV_FP4_HADAMARD: return "fp4_hadamard";
    default: return "unknown";
    }
}

inline int parse_kv_format(const char *text, uint32_t len) {
    if (!text) return 0;
    struct entry { const char *name; int format; };
    static const entry entries[] = {
        {"f32", MAYA_KV_F32}, {"f16", MAYA_KV_F16}, {"q8", MAYA_KV_Q8}, {"q8_0", MAYA_KV_Q8},
        {"fp8", MAYA_KV_FP8}, {"fp8_e4m3", MAYA_KV_FP8}, {"fp4", MAYA_KV_FP4},
        {"mla_fp8", MAYA_KV_MLA_FP8}, {"mla_fp4", MAYA_KV_MLA_FP4}, {"fp4_hadamard", MAYA_KV_FP4_HADAMARD},
    };
    for (const entry &e : entries) {
        if (std::strlen(e.name) == len && std::memcmp(e.name, text, len) == 0) return e.format;
    }
    return 0;
}

inline uint32_t meta_u32_or(const maya_gguf_view &g, const std::string &key, uint32_t fallback, bool required,
                            const char *arch) {
    if (!g.meta_u64) {
        if (required) throw std::runtime_error(std::string(arch) + ": metadata lookup is unavailable");
        return fallback;
    }
    uint64_t value = 0;
    const int rc = g.meta_u64(g.context, key.c_str(), &value);
    if (rc == 0) {
        if (required) throw std::runtime_error(std::string(arch) + ": missing key " + key);
        return fallback;
    }
    if (rc < 0) throw std::runtime_error(std::string(arch) + ": key " + key + " is not an unsigned integer");
    if (value > UINT32_MAX) throw std::runtime_error(std::string(arch) + ": key " + key + " is out of range");
    return static_cast<uint32_t>(value);
}

inline void parse_metadata(const maya_gguf_view &g, const char *prefix, const model_config_view &defaults,
                           const layer_recipe *recipe, uint32_t recipe_len, model_config_view *out,
                           layer_recipe *layers) {
    if (!prefix || !*prefix || !out || !layers || !recipe || recipe_len == 0 || recipe_len > 64)
        throw std::runtime_error("bad config");
    const std::string arch = prefix;
    const std::string p = arch + ".";
    model_config_view v = defaults;
    v.layers = layers;
    v.n_layer = meta_u32_or(g, p + "block_count", recipe_len, true, arch.c_str());
    if (v.n_layer != recipe_len)
        throw std::runtime_error(arch + ": block_count " + std::to_string(v.n_layer) +
                                 " does not match the " + std::to_string(recipe_len) + "-layer recipe");
    v.n_embd = meta_u32_or(g, p + "embedding_length", 0, true, arch.c_str());
    v.n_head = meta_u32_or(g, p + "attention.head_count", 0, true, arch.c_str());
    v.n_kv_head = meta_u32_or(g, p + "attention.head_count_kv", v.n_head, false, arch.c_str());
    v.head_dim = v.n_head ? v.n_embd / v.n_head : 0;
    v.head_dim = meta_u32_or(g, p + "attention.key_length", v.head_dim, false, arch.c_str());
    v.n_expert = meta_u32_or(g, p + "expert_count", defaults.n_expert, true, arch.c_str());
    v.n_expert_used = meta_u32_or(g, p + "expert_used_count", defaults.n_expert_used, false, arch.c_str());
    v.n_ff = meta_u32_or(g, p + "feed_forward_length", defaults.n_ff, true, arch.c_str());
    v.n_shared = meta_u32_or(g, p + "expert_shared_feed_forward_length", v.n_ff, false, arch.c_str());
    v.hc_mult = meta_u32_or(g, p + "hyper_connection.count", defaults.hc_mult, false, arch.c_str());
    v.n_rot = meta_u32_or(g, p + "rope.dimension_count", defaults.n_rot, false, arch.c_str());
    v.window = meta_u32_or(g, p + "attention.sliding_window", defaults.window, false, arch.c_str());
    uint32_t vocab = meta_u32_or(g, p + "vocab_size", 0, false, arch.c_str());
    if (vocab == 0 && g.meta_array) {
        uint32_t count = 0;
        if (g.meta_array(g.context, "tokenizer.ggml.tokens", nullptr, 0, &count) == 1) vocab = count;
    }
    v.n_vocab = vocab ? vocab : defaults.n_vocab;

    if (v.n_embd == 0 || v.n_head == 0 || v.head_dim == 0)
        throw std::runtime_error(arch + ": embedding_length, head_count and key_length must be positive");
    if (static_cast<uint64_t>(v.n_embd) != static_cast<uint64_t>(v.n_head) * static_cast<uint64_t>(v.head_dim))
        throw std::runtime_error(arch + ": embedding_length " + std::to_string(v.n_embd) +
                                 " is not head_count * key_length (" + std::to_string(v.n_head) + " * " +
                                 std::to_string(v.head_dim) + ")");
    if (v.n_kv_head == 0 || v.n_head % v.n_kv_head != 0)
        throw std::runtime_error(arch + ": attention.head_count_kv must divide attention.head_count");
    if (v.n_expert == 0 || v.n_expert_used == 0 || v.n_expert_used > v.n_expert)
        throw std::runtime_error(arch + ": expert_used_count must be between 1 and expert_count");
    if (v.n_ff == 0 || v.n_shared == 0) throw std::runtime_error(arch + ": feed_forward_length must be positive");
    if (v.n_vocab == 0) throw std::runtime_error(arch + ": vocabulary size is zero");
    if (v.n_rot == 0 || (v.n_rot & 1u) != 0 || v.n_rot > v.head_dim)
        throw std::runtime_error(arch + ": rope.dimension_count must be an even number not above key_length");
    if (v.hc_mult != 0 && (v.hc_mult < 2 || v.hc_mult > 8))
        throw std::runtime_error(arch + ": hyper_connection.count must be 0 or between 2 and 8");
    for (uint32_t i = 0; i < recipe_len; ++i) {
        if (layer_hc(recipe[i]) && v.hc_mult == 0)
            throw std::runtime_error(arch + ": the recipe has hyper-connection layers but hyper_connection.count is 0");
    }
    const char *fmt = nullptr;
    uint32_t fmt_len = 0;
    if (g.meta_str && g.meta_str(g.context, (p + "kv_format").c_str(), &fmt, &fmt_len) == 1) {
        const int parsed = parse_kv_format(fmt, fmt_len);
        if (parsed == 0)
            throw std::runtime_error(arch + ": unknown kv_format '" + std::string(fmt, fmt_len) + "'");
        for (uint32_t i = 0; i < recipe_len; ++i) {
            if (recipe[i].kv_format != parsed)
                throw std::runtime_error(arch + ": kv_format " + std::string(fmt, fmt_len) + " does not match the "
                                         "layer recipe (" + kv_format_name(recipe[i].kv_format) + ")");
        }
    }
    for (uint32_t i = 0; i < recipe_len; ++i) layers[i] = recipe[i];
    *out = v;
}

// Runtime configuration of one model instance: compiled recipe plus optional
// values resolved from the GGUF metadata view.
struct model_config_state {
    model_config_view view{};
    layer_recipe layers[128]{};
    uint32_t ff_exp = 0;
    uint32_t kv_lora_rank = 0;
    float clamp_limit = 7.0f;
    bool real_gguf_layout = false;

    void verify_files(const maya_model_files *files) const {
        for (uint32_t i = 0; i < view.n_layer; ++i) {
            const bool rec = layer_recurrent(layers[i]);
            const bool side = layer_side(layers[i]);
            if ((files->is_recr[i] != 0) != rec || (files->is_ple[i] != 0) != side)
                throw std::invalid_argument("layer geometry mismatch at layer " + std::to_string(i));
        }
    }

    void load(const maya_model_files *files, const model_config_view &defaults, const layer_recipe *recipe,
              uint32_t recipe_len, const char *prefix) {
        constexpr size_t kV10FilesSize = offsetof(maya_model_files, gguf);
        if (!files || files->struct_size < kV10FilesSize || !files->is_recr || !files->is_ple ||
            files->n_layer != recipe_len || recipe_len == 0 || recipe_len > 64)
            throw std::invalid_argument("incomplete layer geometry");
        const bool has_gguf = files->struct_size >= offsetof(maya_model_files, gguf) + sizeof(files->gguf) &&
                              files->gguf && files->gguf->struct_size >= sizeof(maya_gguf_view) &&
                              files->gguf->meta_u64;
        if (has_gguf) {
            parse_metadata(*files->gguf, prefix, defaults, recipe, recipe_len, &view, layers);
        } else {
            view = defaults;
            view.n_layer = recipe_len;
            view.layers = layers;
            for (uint32_t i = 0; i < recipe_len; ++i) layers[i] = recipe[i];
        }
        view.n_layer = files->n_layer;
        view.layers = layers;
        verify_files(files);
    }
};

inline int forward_graph(const model_config_view &c, maya_step *s, const maya_ops_v1 &ops) {
    if (!s || s->struct_size < sizeof(*s) || !ops.block || !c.layers || s->rows == 0 || s->first > s->end ||
        s->end > c.n_layer)
        return -1;
    for (uint32_t il = s->first; il < s->end; ++il) {
        const layer_recipe &r = c.layers[il];
        auto emit_block = [&](uint32_t kind, bool ffn) {
            const maya_block_desc b{il, kind, ffn ? 1u : 0u, MAYA_NO_COMBINE, MAYA_NO_NORM};
            return ops.block(s, &b);
        };
        if (emit_block(MAYA_LAYER_BEGIN, false)) return -1;
        if (layer_side(r) && emit_block(MAYA_PLE, false)) return -1;
        if (!ops.norm_rope) return -1;
        maya_norm_rope_desc nd{};
        nd.struct_size = sizeof nd;
        nd.layer = il;
        nd.rows = s->rows;
        nd.cols = c.n_embd;
        nd.norm_kind = r.norm_kind;
        nd.epilogue = MAYA_EPI_NONE;
        nd.hc_streams = layer_hc(r) ? 4u : 0u;
        nd.partial_rotary_dim = c.n_rot;
        nd.rope_kind = r.mixer == mixer_gqa ? MAYA_ROPE_FULL
                                             : (c.n_rot > 0 && c.n_rot < c.n_embd ? MAYA_ROPE_PARTIAL : MAYA_ROPE_FULL);
        nd.eps = 1e-6f;
        nd.rope_theta = 10000.0f;
        nd.rope_freq_scale = 1.0f;
        nd.scale = 1.0f;
        const maya_block_desc nb{il, MAYA_NORM_ROPE, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
        if (ops.norm_rope(s, &nb, &nd)) return -1;
        if (layer_hc(r)) {
            if (!ops.hc_stream) return -1;
            maya_hc_stream_desc hd{};
            hd.struct_size = sizeof hd;
            hd.layer = il;
            hd.rows = s->rows;
            hd.n_embd = c.n_embd;
            hd.streams = 4;
            hd.kind = MAYA_HC_STREAM_COMBINE;
            hd.target_stream = 0;
            const maya_block_desc hb{il, MAYA_HC_STREAM, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
            if (ops.hc_stream(s, &hb, &hd)) return -1;
        }
        switch (r.mixer) {
        case mixer_kda: {
            if (!ops.kda) return -1;
            maya_kda_desc d{};
            d.struct_size = sizeof d;
            d.layer = il;
            d.tokens = s->rows;
            d.n_embd = c.n_embd;
            d.n_head = c.n_head;
            d.head_dim = c.head_dim;
            d.conv_kernel = 4;
            d.causal = 1;
            d.l2_clip = layer_has(r, flag_l2_clip) ? 1.0f : 0.0f;
            d.eps = 1e-6f;
            const maya_block_desc b{il, MAYA_KDA, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
            if (ops.kda(s, &b, &d)) return -1;
            break;
        }
        case mixer_mla: {
            if (!ops.mla) return -1;
            maya_mla_desc d{};
            d.struct_size = sizeof d;
            d.layer = il;
            d.tokens = s->rows;
            d.n_head = c.n_head;
            d.qk_nope_dim = c.head_dim;
            d.qk_rope_dim = c.n_rot > 0 ? c.n_rot : 32;
            d.v_head_dim = c.head_dim;
            d.kv_lora_rank = c.head_dim;
            d.causal = 1;
            d.l2_clip = layer_has(r, flag_l2_clip) ? 1u : 0u;
            d.l2_clip_value = 1.0f;
            const maya_block_desc b{il, MAYA_MLA, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
            if (ops.mla(s, &b, &d)) return -1;
            break;
        }
        case mixer_msa: {
            if (!ops.msa) return -1;
            maya_msa_desc d{};
            d.struct_size = sizeof d;
            d.layer = il;
            d.tokens = s->rows;
            d.n_head = c.n_head;
            d.head_dim = c.head_dim;
            d.block_size = 16;
            d.top_k = 4;
            d.causal = 1;
            d.indexer_dim = 32;
            const maya_block_desc b{il, MAYA_MSA, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
            if (ops.msa(s, &b, &d)) return -1;
            break;
        }
        case mixer_swa: {
            if (!ops.swa) return -1;
            maya_swa_desc d{};
            d.struct_size = sizeof d;
            d.layer = il;
            d.tokens = s->rows;
            d.n_head = c.n_head;
            d.n_kv_head = c.n_kv_head;
            d.head_dim = c.head_dim;
            d.window = c.window > 0 ? c.window : 128;
            d.causal = 1;
            d.n_sinks = layer_has(r, flag_swa_sinks) ? 4u : 0u;
            d.l2_clip = layer_has(r, flag_l2_clip) ? 1.0f : 0.0f;
            const maya_block_desc b{il, MAYA_SWA, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
            if (ops.swa(s, &b, &d)) return -1;
            break;
        }
        case mixer_gqa:
            if (emit_block(MAYA_ATTENTION, false)) return -1;
            break;
        default:
            return -1;
        }
        if (!ops.kv_step) return -1;
        const uint64_t kv_values = static_cast<uint64_t>(c.n_kv_head) * static_cast<uint64_t>(c.head_dim);
        if (kv_values == 0 || kv_values > UINT32_MAX) return -1;
        maya_kv_step_desc kd{};
        kd.struct_size = sizeof kd;
        kd.layer = il;
        kd.op = 0;
        kd.format = r.kv_format;
        kd.values = static_cast<uint32_t>(kv_values);
        const maya_block_desc kb{il, MAYA_KV_STEP, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
        if (ops.kv_step(s, &kb, &kd)) return -1;
        if (!ops.epilogue) return -1;
        maya_epilogue_desc ed{};
        ed.struct_size = sizeof ed;
        ed.layer = il;
        ed.rows = s->rows;
        ed.cols = c.n_ff;
        ed.variant = r.epilogue;
        ed.alpha = 1.702f;
        ed.beta = 1.0f;
        ed.clamp_lo = -7.0f;
        ed.clamp_hi = 7.0f;
        ed.scale = 1.0f;
        const maya_block_desc eb{il, MAYA_EPILOGUE, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
        if (ops.epilogue(s, &eb, &ed)) return -1;
        if (emit_block(MAYA_RESIDUAL_STEER_TAP, true)) return -1;
        if (layer_moe(r) && emit_block(MAYA_MOE, true)) return -1;
    }
    return 0;
}

inline int forward_graph_ext(const model_config_view &c, maya_step *s, const maya_ops_v1 &ops, uint32_t ff_exp,
                             uint32_t kv_lora_rank, float clamp_limit) {
    if (!s || s->struct_size < sizeof(*s) || !ops.block || !c.layers || s->rows == 0 || s->first > s->end ||
        s->end > c.n_layer)
        return -1;
    const uint32_t epi_cols = ff_exp > 0 ? ff_exp : c.n_ff;
    const uint32_t mla_rank = kv_lora_rank > 0 ? kv_lora_rank : c.head_dim;
    const float lim = clamp_limit > 0.0f ? clamp_limit : 7.0f;
    for (uint32_t il = s->first; il < s->end; ++il) {
        const layer_recipe &r = c.layers[il];
        auto emit_block = [&](uint32_t kind, bool ffn) {
            const maya_block_desc b{il, kind, ffn ? 1u : 0u, MAYA_NO_COMBINE, MAYA_NO_NORM};
            return ops.block(s, &b);
        };
        if (emit_block(MAYA_LAYER_BEGIN, false)) return -1;
        if (layer_side(r) && emit_block(MAYA_PLE, false)) return -1;
        if (!ops.norm_rope) return -1;
        maya_norm_rope_desc nd{};
        nd.struct_size = sizeof nd;
        nd.layer = il;
        nd.rows = s->rows;
        nd.cols = c.n_embd;
        nd.norm_kind = r.norm_kind;
        nd.epilogue = MAYA_EPI_NONE;
        nd.hc_streams = layer_hc(r) ? (c.hc_mult > 1 ? c.hc_mult : 4u) : 0u;
        nd.partial_rotary_dim = c.n_rot;
        nd.rope_kind = r.mixer == mixer_gqa ? MAYA_ROPE_FULL
                                             : (c.n_rot > 0 && c.n_rot < c.n_embd ? MAYA_ROPE_PARTIAL : MAYA_ROPE_FULL);
        nd.eps = 1e-6f;
        nd.rope_theta = 10000.0f;
        nd.rope_freq_scale = 1.0f;
        nd.scale = 1.0f;
        const maya_block_desc nb{il, MAYA_NORM_ROPE, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
        if (ops.norm_rope(s, &nb, &nd)) return -1;
        if (layer_hc(r)) {
            if (!ops.hc_stream) return -1;
            maya_hc_stream_desc hd{};
            hd.struct_size = sizeof hd;
            hd.layer = il;
            hd.rows = s->rows;
            hd.n_embd = c.n_embd;
            hd.streams = c.hc_mult > 1 ? c.hc_mult : 4u;
            hd.kind = MAYA_HC_STREAM_COMBINE;
            hd.target_stream = 0;
            const maya_block_desc hb{il, MAYA_HC_STREAM, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
            if (ops.hc_stream(s, &hb, &hd)) return -1;
        }
        switch (r.mixer) {
        case mixer_kda: {
            if (!ops.kda) return -1;
            maya_kda_desc d{};
            d.struct_size = sizeof d;
            d.layer = il;
            d.tokens = s->rows;
            d.n_embd = c.n_embd;
            d.n_head = c.n_head;
            d.head_dim = c.head_dim;
            d.conv_kernel = 4;
            d.causal = 1;
            d.l2_clip = layer_has(r, flag_l2_clip) ? 1.0f : 0.0f;
            d.eps = 1e-6f;
            const maya_block_desc b{il, MAYA_KDA, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
            if (ops.kda(s, &b, &d)) return -1;
            break;
        }
        case mixer_mla: {
            if (!ops.mla) return -1;
            maya_mla_desc d{};
            d.struct_size = sizeof d;
            d.layer = il;
            d.tokens = s->rows;
            d.n_head = c.n_head;
            d.qk_nope_dim = c.head_dim;
            d.qk_rope_dim = c.n_rot > 0 ? c.n_rot : 32;
            d.v_head_dim = c.head_dim;
            d.kv_lora_rank = mla_rank;
            d.causal = 1;
            d.l2_clip = layer_has(r, flag_l2_clip) ? 1u : 0u;
            d.l2_clip_value = 1.0f;
            const maya_block_desc b{il, MAYA_MLA, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
            if (ops.mla(s, &b, &d)) return -1;
            break;
        }
        case mixer_msa: {
            if (!ops.msa) return -1;
            maya_msa_desc d{};
            d.struct_size = sizeof d;
            d.layer = il;
            d.tokens = s->rows;
            d.n_head = c.n_head;
            d.head_dim = c.head_dim;
            d.block_size = 16;
            d.top_k = 4;
            d.causal = 1;
            d.indexer_dim = 32;
            const maya_block_desc b{il, MAYA_MSA, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
            if (ops.msa(s, &b, &d)) return -1;
            break;
        }
        case mixer_swa: {
            if (!ops.swa) return -1;
            maya_swa_desc d{};
            d.struct_size = sizeof d;
            d.layer = il;
            d.tokens = s->rows;
            d.n_head = c.n_head;
            d.n_kv_head = c.n_kv_head;
            d.head_dim = c.head_dim;
            d.window = c.window > 0 ? c.window : 128;
            d.causal = 1;
            d.n_sinks = layer_has(r, flag_swa_sinks) ? 4u : 0u;
            d.l2_clip = layer_has(r, flag_l2_clip) ? 1.0f : 0.0f;
            const maya_block_desc b{il, MAYA_SWA, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
            if (ops.swa(s, &b, &d)) return -1;
            break;
        }
        case mixer_gqa:
            if (emit_block(MAYA_ATTENTION, false)) return -1;
            break;
        default:
            return -1;
        }
        if (!ops.kv_step) return -1;
        const uint64_t kv_values = static_cast<uint64_t>(c.n_kv_head) * static_cast<uint64_t>(c.head_dim);
        if (kv_values == 0 || kv_values > UINT32_MAX) return -1;
        maya_kv_step_desc kd{};
        kd.struct_size = sizeof kd;
        kd.layer = il;
        kd.op = 0;
        kd.format = r.kv_format;
        kd.values = static_cast<uint32_t>(kv_values);
        const maya_block_desc kb{il, MAYA_KV_STEP, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
        if (ops.kv_step(s, &kb, &kd)) return -1;
        if (!ops.epilogue) return -1;
        maya_epilogue_desc ed{};
        ed.struct_size = sizeof ed;
        ed.layer = il;
        ed.rows = s->rows;
        ed.cols = layer_moe(r) ? epi_cols : c.n_ff;
        ed.variant = r.epilogue;
        ed.alpha = 1.702f;
        ed.beta = 1.0f;
        ed.clamp_lo = -lim;
        ed.clamp_hi = lim;
        ed.scale = 1.0f;
        const maya_block_desc eb{il, MAYA_EPILOGUE, 0, MAYA_NO_COMBINE, MAYA_NO_NORM};
        if (ops.epilogue(s, &eb, &ed)) return -1;
        if (emit_block(MAYA_RESIDUAL_STEER_TAP, true)) return -1;
        if (layer_moe(r) && emit_block(MAYA_MOE, true)) return -1;
    }
    return 0;
}

}  // namespace maya::recipe
