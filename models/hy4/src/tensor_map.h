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
namespace w3 {

using namespace maya::recipe;

constexpr uint64_t kDefaultEngramStorageBytes = 63500000000ull;  // 63.5 GB canonical Hy4 Engram table

enum prod_role : uint32_t {
    hy4_tok_embd          = 0x23001,
    hy4_output            = 0x23002,
    hy4_output_norm       = 0x23003,
    hy4_output_hc_fn      = 0x23004,
    hy4_output_hc_base    = 0x23005,
    hy4_output_hc_scale   = 0x23006,
    hy4_ple_table         = 0x23007,

    hy4_hc_attn_fn        = 0x23008,
    hy4_hc_attn_base      = 0x23009,
    hy4_hc_attn_scale     = 0x2300a,
    hy4_attn_norm         = 0x2300b,
    hy4_post_attn_norm    = 0x2300c,
    hy4_hc_ffn_fn         = 0x2300d,
    hy4_hc_ffn_base       = 0x2300e,
    hy4_hc_ffn_scale      = 0x2300f,
    hy4_ffn_norm          = 0x23010,
    hy4_post_ffw_norm     = 0x23011,

    hy4_attn_q_a          = 0x23012,
    hy4_attn_q_a_norm     = 0x23013,
    hy4_attn_q_b          = 0x23014,
    hy4_attn_kv_a         = 0x23015,
    hy4_attn_kv_a_norm    = 0x23016,
    hy4_attn_k_b          = 0x23017,
    hy4_attn_v_b          = 0x23018,
    hy4_attn_gate         = 0x23019,
    hy4_attn_sinks        = 0x2301a,
    hy4_attn_output       = 0x2301b,

    hy4_ix_k              = 0x2301c,
    hy4_ix_k_norm         = 0x2301d,
    hy4_ix_q_b            = 0x2301e,
    hy4_ix_proj           = 0x2301f,
    hy4_ix_val            = 0x23020,
    hy4_ix_gate           = 0x23021,
    hy4_ix_ape            = 0x23022,
    hy4_ix_pnorm          = 0x23023,

    hy4_eg_kv             = 0x23024,
    hy4_eg_kv_b           = 0x23025,
    hy4_eg_gate           = 0x23026,
    hy4_eg_lookup_norm    = 0x23027,
    hy4_eg_hc_scale       = 0x23028,
    hy4_eg_pre_gamma      = 0x23029,

    hy4_ffn_gate          = 0x2302a,
    hy4_ffn_up            = 0x2302b,
    hy4_ffn_down          = 0x2302c,
    hy4_ffn_gate_inp      = 0x2302d,
    hy4_exp_probs_b       = 0x2302e,
    hy4_ffn_routed_down   = 0x2302f,
    hy4_ffn_routed_up     = 0x23030,
    hy4_ffn_gate_exps     = 0x23031,
    hy4_ffn_up_exps       = 0x23032,
    hy4_ffn_down_exps     = 0x23033,
    hy4_ffn_gate_shexp    = 0x23034,
    hy4_ffn_up_shexp      = 0x23035,
    hy4_ffn_down_shexp    = 0x23036,

    hy4_nextn_enorm       = 0x23037,
    hy4_nextn_hnorm       = 0x23038,
    hy4_nextn_eh_proj     = 0x23039,
    hy4_nextn_shared_norm = 0x2303a
};

struct prod_config {
    bool active = false;
    uint32_t n_layer = 0;       // total blocks in GGUF (trunk + mtp)
    uint32_t n_trunk = 0;       // n_layer - n_mtp
    uint32_t n_mtp = 0;
    uint32_t n_embd = 0;
    uint32_t n_vocab = 0;
    uint32_t n_ff = 0;
    uint32_t n_dense_lead = 0;
    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;
    uint32_t n_ff_exp = 0;
    uint32_t n_expert_latent = 0;
    uint32_t n_shared_ff = 0;
    uint32_t q_lora = 0;
    uint32_t kv_lora = 0;
    uint32_t k_mla = 0;
    uint32_t v_mla = 0;
    uint32_t rope_dim = 0;
    uint32_t n_swa = 512;
    uint32_t ix_heads = 0;
    uint32_t ix_dim = 0;
    uint32_t ix_top_k = 0;
    uint32_t ix_kpool = 4;
    uint32_t hc = 4;
    uint32_t eg_ngram = 3;
    uint32_t eg_heads = 8;
    uint32_t eg_dim = 96;
    int64_t eg_rows = 0;
    uint32_t heads[128] = {};
    uint8_t is_swa[128] = {};
    uint8_t has_indexer[128] = {};
    uint8_t has_engram[128] = {};
    uint8_t is_dense[128] = {};
};

inline bool tensor_present(const maya_gguf_view &g, const char *name) {
    if (!g.tensor || !name) return false;
    maya_gguf_tensor info{};
    info.struct_size = sizeof info;
    return g.tensor(g.context, name, &info) == 1;
}

inline bool detect_prod_gguf(const maya_gguf_view &g) {
    if (tensor_present(g, "blk.0.hc_attn_fn.weight") ||
        tensor_present(g, "output_hc_fn.weight") ||
        tensor_present(g, "blk.0.attn_k_b.weight")) {
        return true;
    }
    return g.architecture && std::strcmp(g.architecture, "hy_v4_flash") == 0;
}

inline bool detect_real_gguf(const maya_gguf_view &g) {
    if (detect_prod_gguf(g)) return true;
    const char *layout = nullptr;
    uint32_t layout_len = 0;
    if (g.meta_str && g.meta_str(g.context, "maya.tensor_layout", &layout, &layout_len) == 1) {
        if (layout_len == 9 && std::memcmp(layout, "real_gguf", 9) == 0) return true;
    }
    return tensor_present(g, "blk.0.hc_attn_norm.weight") ||
           tensor_present(g, "blk.0.attn_norm.weight") ||
           tensor_present(g, "blk.0.ffn_gate_inp.weight") ||
           tensor_present(g, "blk.0.attn_sinks.weight") ||
           tensor_present(g, "blk.0.attn_kv_a_mqa.weight");
}

inline std::string resolve_prefix(const maya_gguf_view &g, const char *fallback) {
    const char *text = nullptr;
    uint32_t len = 0;
    if (g.meta_str && g.meta_str(g.context, "maya.meta_prefix", &text, &len) == 1 && len > 0)
        return std::string(text, len);
    if (g.architecture && *g.architecture) {
        const std::string arch(g.architecture);
        uint64_t tmp = 0;
        if (g.meta_u64 && g.meta_u64(g.context, (arch + ".block_count").c_str(), &tmp) == 1) return arch;
    }
    return std::string(fallback);
}

inline bool read_u64_arr(const maya_gguf_view &g, const std::string &key, uint64_t *dst, uint32_t cap,
                         uint32_t &out_n) {
    out_n = 0;
    if (!g.meta_array) return false;
    uint32_t n = 0;
    if (g.meta_array(g.context, key.c_str(), nullptr, 0, &n) != 1 || n == 0) return false;
    const uint32_t take = n < cap ? n : cap;
    if (g.meta_array(g.context, key.c_str(), dst, take, &n) != 1) return false;
    out_n = take;
    return true;
}

inline void load_prod_gguf(const maya_model_files *files, const model_config_view &defaults,
                           model_config_state &state, prod_config &pc, const char *default_prefix) {
    const maya_gguf_view &g = *files->gguf;
    const std::string prefix = resolve_prefix(g, default_prefix);
    const std::string p = prefix + ".";
    const char *arch = prefix.c_str();

    pc = prod_config{};
    pc.active = true;
    pc.n_layer = meta_u32_or(g, p + "block_count", files->n_layer, true, arch);
    if (pc.n_layer == 0 || pc.n_layer > 128 || pc.n_layer != files->n_layer)
        throw std::runtime_error(prefix + ": block_count mismatch with layer geometry");
    pc.n_mtp = meta_u32_or(g, p + "nextn_predict_layers", 0, false, arch);
    if (pc.n_mtp >= pc.n_layer)
        throw std::runtime_error(prefix + ": nextn_predict_layers must be < block_count");
    pc.n_trunk = pc.n_layer - pc.n_mtp;
    pc.n_embd = meta_u32_or(g, p + "embedding_length", 0, true, arch);
    pc.n_ff = meta_u32_or(g, p + "feed_forward_length", defaults.n_ff, true, arch);
    pc.n_dense_lead = meta_u32_or(g, p + "leading_dense_block_count", 0, false, arch);
    pc.n_expert = meta_u32_or(g, p + "expert_count", 512, true, arch);
    pc.n_expert_used = meta_u32_or(g, p + "expert_used_count", 16, false, arch);
    pc.n_ff_exp = meta_u32_or(g, p + "expert_feed_forward_length", pc.n_ff, false, arch);
    pc.n_expert_latent = meta_u32_or(g, p + "expert_latent_length", pc.n_embd, false, arch);
    if (pc.n_expert_latent == 0) pc.n_expert_latent = pc.n_embd;
    const uint32_t n_sh_cnt = meta_u32_or(g, p + "expert_shared_count", 1, false, arch);
    pc.n_shared_ff = meta_u32_or(g, p + "expert_shared_feed_forward_length",
                                 pc.n_ff_exp * (n_sh_cnt > 0 ? n_sh_cnt : 1u), false, arch);
    pc.q_lora = meta_u32_or(g, p + "attention.q_lora_rank", 1024, true, arch);
    pc.kv_lora = meta_u32_or(g, p + "attention.kv_lora_rank", 512, true, arch);
    pc.k_mla = meta_u32_or(g, p + "attention.key_length_mla", 256, true, arch);
    pc.v_mla = meta_u32_or(g, p + "attention.value_length_mla", 256, true, arch);
    pc.rope_dim = meta_u32_or(g, p + "rope.dimension_count", 64, true, arch);
    pc.n_swa = meta_u32_or(g, p + "attention.sliding_window", 512, false, arch);
    pc.ix_heads = meta_u32_or(g, p + "attention.indexer.head_count", 16, false, arch);
    pc.ix_dim = meta_u32_or(g, p + "attention.indexer.key_length", 128, false, arch);
    pc.ix_top_k = meta_u32_or(g, p + "attention.indexer.top_k", 2048, false, arch);
    pc.ix_kpool = meta_u32_or(g, p + "attention.indexer.kpool", 4, false, arch);
    pc.hc = meta_u32_or(g, p + "hyper_connection.count", 4, false, arch);
    pc.eg_ngram = meta_u32_or(g, p + "ple.ngram_size", 3, false, arch);
    pc.eg_heads = meta_u32_or(g, p + "ple.heads_per_ngram", 8, false, arch);
    pc.eg_dim = meta_u32_or(g, p + "embedding_length_per_layer_input", 96, false, arch);

    uint32_t vocab = meta_u32_or(g, p + "vocab_size", 0, false, arch);
    if (vocab == 0 && g.meta_array) {
        uint32_t count = 0;
        if (g.meta_array(g.context, "tokenizer.ggml.tokens", nullptr, 0, &count) == 1) vocab = count;
    }
    if (vocab == 0 && g.tensor) {
        maya_gguf_tensor ti{};
        ti.struct_size = sizeof ti;
        if (g.tensor(g.context, "token_embd.weight", &ti) == 1 && ti.ne[1] > 0)
            vocab = static_cast<uint32_t>(ti.ne[1]);
    }
    pc.n_vocab = vocab ? vocab : defaults.n_vocab;

    if (g.tensor) {
        maya_gguf_tensor pti{};
        pti.struct_size = sizeof pti;
        if (g.tensor(g.context, "per_layer_token_embd.weight", &pti) == 1 && pti.ne[1] > 0)
            pc.eg_rows = pti.ne[1];
    }

    if (pc.n_embd == 0 || pc.q_lora == 0 || pc.kv_lora == 0 || pc.k_mla <= pc.rope_dim || pc.v_mla == 0)
        throw std::runtime_error(prefix + ": invalid Hy4 MLA geometry");
    if (pc.rope_dim < 2 || (pc.rope_dim & 1u) != 0)
        throw std::runtime_error(prefix + ": invalid rope.dimension_count");
    if (pc.hc < 1 || pc.hc > 8)
        throw std::runtime_error(prefix + ": hyper_connection.count must be in 1..8");
    if (pc.n_expert == 0 || pc.n_expert > 1024 || pc.n_expert_used == 0 || pc.n_expert_used > pc.n_expert)
        throw std::runtime_error(prefix + ": invalid expert geometry");
    if (pc.n_vocab == 0 || pc.n_ff == 0 || pc.n_ff_exp == 0)
        throw std::runtime_error(prefix + ": vocab/ff dimensions must be positive");

    // Per-layer head_count (array or scalar).
    uint64_t arr[128] = {};
    uint32_t arr_n = 0;
    if (read_u64_arr(g, p + "attention.head_count", arr, 128, arr_n) && arr_n >= pc.n_layer) {
        for (uint32_t il = 0; il < pc.n_layer; ++il) pc.heads[il] = static_cast<uint32_t>(arr[il]);
    } else {
        const uint32_t h = meta_u32_or(g, p + "attention.head_count", 32, true, arch);
        for (uint32_t il = 0; il < pc.n_layer; ++il) pc.heads[il] = h;
    }

    // Per-layer sliding_window_pattern.
    if (read_u64_arr(g, p + "attention.sliding_window_pattern", arr, 128, arr_n)) {
        for (uint32_t il = 0; il < pc.n_layer; ++il)
            pc.is_swa[il] = (il < arr_n && arr[il] != 0) ? 1u : 0u;
    } else {
        for (uint32_t il = 0; il < pc.n_layer; ++il) {
            char nm[64];
            std::snprintf(nm, sizeof nm, "blk.%u.indexer.attn_k.weight", static_cast<unsigned>(il));
            pc.is_swa[il] = tensor_present(g, nm) ? 0u : 1u;
        }
    }

    // Per-layer indexer.types.
    if (read_u64_arr(g, p + "attention.indexer.types", arr, 128, arr_n)) {
        for (uint32_t il = 0; il < pc.n_layer; ++il) {
            if (il >= pc.n_trunk) pc.has_indexer[il] = 1u;
            else pc.has_indexer[il] = (il < arr_n && arr[il] != 0) ? 1u : 0u;
        }
    } else {
        for (uint32_t il = 0; il < pc.n_layer; ++il) {
            char nm[64];
            std::snprintf(nm, sizeof nm, "blk.%u.indexer.attn_k.weight", static_cast<unsigned>(il));
            pc.has_indexer[il] = tensor_present(g, nm) ? 1u : 0u;
        }
    }

    // Engram layers from ple.layers or tensor presence.
    if (read_u64_arr(g, p + "ple.layers", arr, 128, arr_n)) {
        for (uint32_t i = 0; i < arr_n; ++i) {
            if (arr[i] < pc.n_layer) pc.has_engram[arr[i]] = 1u;
        }
    }
    for (uint32_t il = 0; il < pc.n_layer; ++il) {
        char nm[64];
        std::snprintf(nm, sizeof nm, "blk.%u.engram_kv.weight", static_cast<unsigned>(il));
        if (tensor_present(g, nm)) pc.has_engram[il] = 1u;
        std::snprintf(nm, sizeof nm, "blk.%u.ffn_gate.weight", static_cast<unsigned>(il));
        pc.is_dense[il] = (il < pc.n_dense_lead || tensor_present(g, nm)) ? 1u : 0u;
    }

    // Populate model_config_view for geometry/state/cost_override.
    model_config_view v = defaults;
    v.layers = state.layers;
    v.n_layer = pc.n_layer;
    v.n_embd = pc.n_embd;
    v.n_head = pc.heads[0] ? pc.heads[0] : 32u;
    v.n_kv_head = 1u;
    v.head_dim = pc.k_mla;
    v.n_expert = pc.n_expert;
    v.n_expert_used = pc.n_expert_used;
    v.n_ff = pc.n_ff;
    v.n_shared = pc.n_shared_ff;
    v.hc_mult = pc.hc;
    v.n_rot = pc.rope_dim;
    v.n_vocab = pc.n_vocab;
    v.window = pc.n_swa > 0 ? pc.n_swa : 512u;

    for (uint32_t il = 0; il < pc.n_layer; ++il) {
        layer_recipe r{};
        r.mixer = pc.is_swa[il] ? mixer_swa : mixer_mla;
        r.norm_kind = MAYA_NORM_RMS;
        r.epilogue = MAYA_EPI_SWIGLU;
        r.kv_format = MAYA_KV_FP8;
        uint8_t flags = pc.is_dense[il] ? 0u : static_cast<uint8_t>(flag_moe);
        if (pc.has_engram[il]) flags = static_cast<uint8_t>(flags | flag_engram);
        if (pc.hc >= 2) flags = static_cast<uint8_t>(flags | flag_hc);
        flags = static_cast<uint8_t>(flags | flag_swa_sinks);
        r.flags = flags;
        state.layers[il] = r;
    }
    state.view = v;
    state.ff_exp = pc.n_ff_exp;
    state.kv_lora_rank = pc.kv_lora;
    state.clamp_limit = 10.0f;
    state.real_gguf_layout = true;
}

inline int bind_prod_gguf(const prod_config &pc, maya_binder *b) {
    if (!b || b->struct_size < sizeof(*b) || !b->tensor || b->layer >= pc.n_layer) return -1;
    const uint32_t il = b->layer;
    const int req = b->required != 0 ? 1 : 0;
    const int64_t E = pc.n_embd;
    const int64_t V = pc.n_vocab;
    const int64_t HC = pc.hc;
    const int64_t H = pc.heads[il];
    const int64_t QR = pc.q_lora;
    const int64_t KL = pc.kv_lora;
    const int64_t KM = pc.k_mla;
    const int64_t VM = pc.v_mla;
    const int64_t ROT = pc.rope_dim;
    const int64_t NOPE = KM - ROT;
    const int64_t NE = pc.n_expert;
    const int64_t FFE = pc.n_ff_exp;
    const int64_t NLAT = pc.n_expert_latent;
    const int64_t SFF = pc.n_shared_ff;
    const int64_t NFF = pc.n_ff;
    const int64_t IH = pc.ix_heads;
    const int64_t ID = pc.ix_dim;
    const int64_t KP = pc.ix_kpool;

    auto req_t = [&](uint32_t role, const char *name, const int64_t *dims, size_t rank, int required,
                     int flat) -> int {
        const int rc = b->tensor(b->context, role, name, dims, rank, required, flat);
        if (rc < 0 || (required && rc == 0)) return -1;
        return rc;
    };
    auto blk1 = [&](uint32_t role, const char *suffix, int64_t d0, int required) -> int {
        char name[128];
        std::snprintf(name, sizeof name, "blk.%u.%s", static_cast<unsigned>(il), suffix);
        const int64_t d[1] = {d0};
        return req_t(role, name, d, 1, required, 1);
    };
    auto blk2 = [&](uint32_t role, const char *suffix, int64_t d0, int64_t d1, int required, int flat = 0) -> int {
        char name[128];
        std::snprintf(name, sizeof name, "blk.%u.%s", static_cast<unsigned>(il), suffix);
        const int64_t d[2] = {d0, d1};
        return req_t(role, name, d, 2, required, flat);
    };
    auto blk3 = [&](uint32_t role, const char *suffix, int64_t d0, int64_t d1, int64_t d2, int required) -> int {
        char name[128];
        std::snprintf(name, sizeof name, "blk.%u.%s", static_cast<unsigned>(il), suffix);
        const int64_t d[3] = {d0, d1, d2};
        return req_t(role, name, d, 3, required, 0);
    };

    if (il == 0) {
        const int64_t d_ev[2] = {E, V};
        const int64_t d_e[1] = {E};
        const int64_t d_ohf[2] = {HC * E, HC};
        const int64_t d_ohb[1] = {HC};
        const int64_t d_ohs[1] = {1};
        if (req_t(hy4_tok_embd, "token_embd.weight", d_ev, 2, req, 0) < 0) return -1;
        if (req_t(hy4_output, "output.weight", d_ev, 2, req, 0) < 0) return -1;
        if (req_t(hy4_output_norm, "output_norm.weight", d_e, 1, req, 1) < 0) return -1;
        if (req_t(hy4_output_hc_fn, "output_hc_fn.weight", d_ohf, 2, req, 0) < 0) return -1;
        if (req_t(hy4_output_hc_base, "output_hc_base.weight", d_ohb, 1, req, 1) < 0) return -1;
        if (req_t(hy4_output_hc_scale, "output_hc_scale.weight", d_ohs, 1, req, 1) < 0) return -1;
        if (pc.eg_rows > 0) {
            const int64_t d_ple[2] = {static_cast<int64_t>(pc.eg_dim), pc.eg_rows};
            if (req_t(hy4_ple_table, "per_layer_token_embd.weight", d_ple, 2, 0, 0) < 0) return -1;
        }
    }

    const bool is_mtp_blk = il >= pc.n_trunk;
    if (is_mtp_blk) {
        if (blk1(hy4_nextn_enorm, "nextn.enorm.weight", E, 0) < 0) return -1;
        if (blk1(hy4_nextn_hnorm, "nextn.hnorm.weight", E, 0) < 0) return -1;
        if (blk2(hy4_nextn_eh_proj, "nextn.eh_proj.weight", 2 * E, E, 0) < 0) return -1;
        if (blk1(hy4_nextn_shared_norm, "nextn.shared_head_norm.weight", E, 0) < 0) return -1;
    } else {
        if (blk2(hy4_hc_attn_fn, "hc_attn_fn.weight", HC * E, 2 * HC, req) < 0) return -1;
        if (blk1(hy4_hc_attn_base, "hc_attn_base.weight", 2 * HC, req) < 0) return -1;
        if (blk1(hy4_hc_attn_scale, "hc_attn_scale.weight", 2, req) < 0) return -1;
        if (blk2(hy4_hc_ffn_fn, "hc_ffn_fn.weight", HC * E, 2 * HC, req) < 0) return -1;
        if (blk1(hy4_hc_ffn_base, "hc_ffn_base.weight", 2 * HC, req) < 0) return -1;
        if (blk1(hy4_hc_ffn_scale, "hc_ffn_scale.weight", 2, req) < 0) return -1;
    }

    if (blk1(hy4_attn_norm, "attn_norm.weight", E, req) < 0) return -1;
    if (blk1(hy4_post_attn_norm, "post_attention_norm.weight", E, is_mtp_blk ? 0 : req) < 0) return -1;
    if (blk1(hy4_ffn_norm, "ffn_norm.weight", E, req) < 0) return -1;
    if (blk1(hy4_post_ffw_norm, "post_ffw_norm.weight", E, is_mtp_blk ? 0 : req) < 0) return -1;

    // MLA attention weights
    if (blk2(hy4_attn_q_a, "attn_q_a.weight", E, QR, req) < 0) return -1;
    if (blk1(hy4_attn_q_a_norm, "attn_q_a_norm.weight", QR, req) < 0) return -1;
    if (blk2(hy4_attn_q_b, "attn_q_b.weight", QR, H * KM, req) < 0) return -1;
    if (blk2(hy4_attn_kv_a, "attn_kv_a_mqa.weight", E, KL + ROT, req) < 0) return -1;
    if (blk1(hy4_attn_kv_a_norm, "attn_kv_a_norm.weight", KL, req) < 0) return -1;
    if (blk3(hy4_attn_k_b, "attn_k_b.weight", NOPE, KL, H, req) < 0) return -1;
    if (blk3(hy4_attn_v_b, "attn_v_b.weight", KL, VM, H, req) < 0) return -1;
    if (blk2(hy4_attn_gate, "attn_gate.weight", E, H * VM, req) < 0) return -1;
    if (blk1(hy4_attn_sinks, "attn_sinks.weight", H, 0) < 0) return -1;
    if (blk2(hy4_attn_output, "attn_output.weight", H * VM, E, req) < 0) return -1;

    // DSA Indexer weights (on indexed layers)
    if (pc.has_indexer[il]) {
        if (blk2(hy4_ix_k, "indexer.attn_k.weight", E, ID, req) < 0) return -1;
        if (blk1(hy4_ix_k_norm, "indexer.k_norm.weight", ID, req) < 0) return -1;
        if (blk2(hy4_ix_q_b, "indexer.attn_q_b.weight", QR, IH * ID, req) < 0) return -1;
        if (blk2(hy4_ix_proj, "indexer.proj.weight", E, IH, req) < 0) return -1;
        if (blk2(hy4_ix_val, "indexer_compressor_value.weight", ID, ID, req) < 0) return -1;
        if (blk2(hy4_ix_gate, "indexer_compressor_gate.weight", ID, ID, req) < 0) return -1;
        if (blk2(hy4_ix_ape, "indexer_compressor_ape.weight", ID, KP, req) < 0) return -1;
        if (blk1(hy4_ix_pnorm, "indexer_compressor_norm.weight", ID, req) < 0) return -1;
    }

    // Engram projections (on Engram layers)
    if (pc.has_engram[il]) {
        const int64_t cols = static_cast<int64_t>((pc.eg_ngram - 1u) * pc.eg_heads);
        const int64_t eg_in = cols * static_cast<int64_t>(pc.eg_dim);
        if (blk2(hy4_eg_kv, "engram_kv.weight", eg_in, (HC + 1) * E, req) < 0) return -1;
        if (blk2(hy4_eg_kv_b, "engram_kv_b.weight", E, HC + 1, req, 1) < 0) return -1;
        if (blk2(hy4_eg_gate, "engram_gate.weight", E, HC, req, 1) < 0) return -1;
        if (blk2(hy4_eg_lookup_norm, "engram_lookup_norm.weight", static_cast<int64_t>(pc.eg_dim), cols, req, 1) < 0)
            return -1;
        if (blk2(hy4_eg_hc_scale, "engram_hc_scale.weight", E, HC, req, 1) < 0) return -1;
        if (blk1(hy4_eg_pre_gamma, "engram_pre_gamma.weight", E, req) < 0) return -1;
    }

    // FFN: dense lead vs latent-space MoE + shared expert
    if (pc.is_dense[il]) {
        if (blk2(hy4_ffn_gate, "ffn_gate.weight", E, NFF, req) < 0) return -1;
        if (blk2(hy4_ffn_up, "ffn_up.weight", E, NFF, req) < 0) return -1;
        if (blk2(hy4_ffn_down, "ffn_down.weight", NFF, E, req) < 0) return -1;
    } else {
        if (blk2(hy4_ffn_gate_inp, "ffn_gate_inp.weight", E, NE, req) < 0) return -1;
        if (blk1(hy4_exp_probs_b, "exp_probs_b.bias", NE, 0) < 0) return -1;
        if (blk2(hy4_ffn_routed_down, "ffn_routed_down.weight", E, NLAT, 0) < 0) return -1;
        if (blk2(hy4_ffn_routed_up, "ffn_routed_up.weight", NLAT, E, 0) < 0) return -1;
        if (blk3(hy4_ffn_gate_exps, "ffn_gate_exps.weight", NLAT, FFE, NE, req) < 0) return -1;
        if (blk3(hy4_ffn_up_exps, "ffn_up_exps.weight", NLAT, FFE, NE, req) < 0) return -1;
        if (blk3(hy4_ffn_down_exps, "ffn_down_exps.weight", FFE, NLAT, NE, req) < 0) return -1;
        if (blk2(hy4_ffn_gate_shexp, "ffn_gate_shexp.weight", E, SFF, 0) < 0) return -1;
        if (blk2(hy4_ffn_up_shexp, "ffn_up_shexp.weight", E, SFF, 0) < 0) return -1;
        if (blk2(hy4_ffn_down_shexp, "ffn_down_shexp.weight", SFF, E, 0) < 0) return -1;
    }
    return 0;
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
    const uint32_t kv_lora = meta_u32_or(g, p + "attention.kv_lora_rank", v.head_dim, false, arch);
    v.n_expert = meta_u32_or(g, p + "expert_count", 512, true, arch);
    v.n_expert_used = meta_u32_or(g, p + "expert_used_count", 16, false, arch);
    v.n_ff = meta_u32_or(g, p + "feed_forward_length", defaults.n_ff, true, arch);
    const uint32_t ff_exp = meta_u32_or(g, p + "expert_feed_forward_length", v.n_ff, false, arch);
    v.n_shared = meta_u32_or(g, p + "expert_shared_feed_forward_length", ff_exp, false, arch);
    v.hc_mult = meta_u32_or(g, p + "hyper_connection.count", defaults.hc_mult, false, arch);
    v.n_rot = meta_u32_or(g, p + "rope.dimension_count", v.head_dim / 2 > 0 ? v.head_dim / 2 : v.head_dim, false,
                          arch);
    v.window = meta_u32_or(g, p + "attention.sliding_window", defaults.window, false, arch);
    const uint32_t leading_dense = meta_u32_or(g, p + "leading_dense_block_count", 0, false, arch);
    uint32_t vocab = meta_u32_or(g, p + "vocab_size", 0, false, arch);
    if (vocab == 0 && g.meta_array) {
        uint32_t count = 0;
        if (g.meta_array(g.context, "tokenizer.ggml.tokens", nullptr, 0, &count) == 1) vocab = count;
    }
    v.n_vocab = vocab ? vocab : defaults.n_vocab;

    if (v.n_embd == 0 || v.n_head == 0 || v.head_dim == 0 || kv_lora == 0)
        throw std::runtime_error(prefix + ": invalid attention geometry");
    if (static_cast<uint64_t>(v.n_embd) != static_cast<uint64_t>(v.n_head) * static_cast<uint64_t>(v.head_dim))
        throw std::runtime_error(prefix + ": embedding_length is not head_count * key_length");
    if (v.n_kv_head == 0 || v.n_head % v.n_kv_head != 0)
        throw std::runtime_error(prefix + ": attention.head_count_kv must divide attention.head_count");
    if (v.n_expert == 0 || v.n_expert > 1024 || v.n_expert_used == 0 || v.n_expert_used > v.n_expert)
        throw std::runtime_error(prefix + ": invalid expert geometry");
    if (v.n_ff == 0 || ff_exp == 0 || v.n_shared == 0 || v.n_vocab == 0)
        throw std::runtime_error(prefix + ": feed_forward_length and vocab_size must be positive");
    if (v.n_rot == 0 || (v.n_rot & 1u) != 0 || v.n_rot > v.head_dim)
        throw std::runtime_error(prefix + ": invalid rope.dimension_count");
    if (v.hc_mult != 0 && (v.hc_mult < 2 || v.hc_mult > 8))
        throw std::runtime_error(prefix + ": hyper_connection.count must be 0 or between 2 and 8");
    if (v.window == 0)
        throw std::runtime_error(prefix + ": attention.sliding_window must be positive");

    uint8_t kv_fmt = MAYA_KV_FP8;
    const char *fmt = nullptr;
    uint32_t fmt_len = 0;
    if (g.meta_str && g.meta_str(g.context, (p + "kv_format").c_str(), &fmt, &fmt_len) == 1) {
        const int parsed = parse_kv_format(fmt, fmt_len);
        if (parsed == 0) throw std::runtime_error(prefix + ": unknown kv_format");
        kv_fmt = static_cast<uint8_t>(parsed);
    }

    for (uint32_t il = 0; il < v.n_layer; ++il) {
        layer_recipe r{};
        char t_mla[64], t_mla_alt[64], t_swa[64], t_swa_alt[64], t_sinks[64], t_sinks_alt[64];
        char t_bias[64], t_bias_alt[64], t_dense[64];
        std::snprintf(t_mla, sizeof t_mla, "blk.%u.attn_kv_a_mqa.weight", static_cast<unsigned>(il));
        std::snprintf(t_mla_alt, sizeof t_mla_alt, "blk.%u.mla_kv_a.weight", static_cast<unsigned>(il));
        std::snprintf(t_swa, sizeof t_swa, "blk.%u.attn_q.weight", static_cast<unsigned>(il));
        std::snprintf(t_swa_alt, sizeof t_swa_alt, "blk.%u.swa_q.weight", static_cast<unsigned>(il));
        std::snprintf(t_sinks, sizeof t_sinks, "blk.%u.attn_sinks.weight", static_cast<unsigned>(il));
        std::snprintf(t_sinks_alt, sizeof t_sinks_alt, "blk.%u.swa_sink.weight", static_cast<unsigned>(il));
        std::snprintf(t_bias, sizeof t_bias, "blk.%u.attn_rel_bias.weight", static_cast<unsigned>(il));
        std::snprintf(t_bias_alt, sizeof t_bias_alt, "blk.%u.swa_rel_bias.weight", static_cast<unsigned>(il));
        std::snprintf(t_dense, sizeof t_dense, "blk.%u.ffn_gate.weight", static_cast<unsigned>(il));

        const bool has_mla = tensor_present(g, t_mla) || tensor_present(g, t_mla_alt);
        const bool has_swa = tensor_present(g, t_swa) || tensor_present(g, t_swa_alt) ||
                             tensor_present(g, t_sinks) || tensor_present(g, t_sinks_alt);
        if (has_mla) {
            r.mixer = mixer_mla;
        } else if (has_swa) {
            r.mixer = mixer_swa;
        } else {
            r.mixer = (il % 2 == 0) ? mixer_swa : mixer_mla;
        }
        r.norm_kind = MAYA_NORM_RMS;
        r.epilogue = MAYA_EPI_SWIGLU;
        r.kv_format = kv_fmt;

        const bool is_dense = (il < leading_dense) || tensor_present(g, t_dense);
        uint8_t flags = is_dense ? 0u : static_cast<uint8_t>(flag_moe);
        if (files->is_ple[il] != 0) flags = static_cast<uint8_t>(flags | flag_engram);
        if (v.hc_mult >= 2) flags = static_cast<uint8_t>(flags | flag_hc);
        if (r.mixer == mixer_swa) {
            if (tensor_present(g, t_sinks) || tensor_present(g, t_sinks_alt))
                flags = static_cast<uint8_t>(flags | flag_swa_sinks);
            if (tensor_present(g, t_bias) || tensor_present(g, t_bias_alt))
                flags = static_cast<uint8_t>(flags | flag_rel_bias);
            if (il % 4 == 2) flags = static_cast<uint8_t>(flags | flag_l2_clip);
        }
        if (il + 1 == v.n_layer || (v.n_layer >= 2 && il + 2 == v.n_layer))
            flags = static_cast<uint8_t>(flags | flag_drafter_tap);
        r.flags = flags;
        state.layers[il] = r;
    }

    state.view = v;
    state.ff_exp = ff_exp;
    state.kv_lora_rank = kv_lora;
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
    const int64_t KVH = c.n_kv_head;
    const int64_t HD = c.head_dim;
    const int64_t ROT = c.n_rot > 0 ? c.n_rot : 32;
    const int64_t KV_RANK = state.kv_lora_rank > 0 ? state.kv_lora_rank : HD;
    const int64_t NE = c.n_expert;
    const int64_t FF = state.ff_exp > 0 ? state.ff_exp : c.n_ff;
    const int64_t NS = c.n_shared;
    const int64_t HC = c.hc_mult > 1 ? c.hc_mult : 4;
    const int64_t W = c.window > 0 ? c.window : 64;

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
    const int64_t d2_EKV[2] = {E, KVH * HD};
    const int64_t d1_HD[1] = {HD};
    const int64_t d1_KV[1] = {KV_RANK};
    const int64_t d2_hc_norm[2] = {E, HC};
    const int64_t d2_hc_mix[2] = {HC, HC};

    if (layer_hc(r)) {
        if (bind_alt(role_hc_norm, "hc_attn_norm.weight", "hc_norm.weight", d2_hc_norm, 2, req, 1) < 0) return -1;
        if (bind_alt(role_hc_mix, "hc_mix.weight", "hc_attn_mix.weight", d2_hc_mix, 2, req, 1) < 0) return -1;
        if (bind_one(role_block_norm, "attn_norm.weight", d1_E, 1, 0, 1) < 0) return -1;
    } else {
        if (bind_alt(role_block_norm, "attn_norm.weight", "norm.weight", d1_E, 1, req, 1) < 0) return -1;
    }
    if (bind_one(role_ffn_norm, "ffn_norm.weight", d1_E, 1, 0, 1) < 0) return -1;

    if (r.mixer == mixer_swa) {
        if (bind_alt(role_swa_q, "attn_q.weight", "swa_q.weight", d2_EE, 2, req, 0) < 0) return -1;
        if (bind_alt(role_swa_k, "attn_k.weight", "swa_k.weight", d2_EKV, 2, req, 0) < 0) return -1;
        if (bind_alt(role_swa_v, "attn_v.weight", "swa_v.weight", d2_EKV, 2, req, 0) < 0) return -1;
        if (bind_alt(role_swa_o, "attn_output.weight", "swa_o.weight", d2_EE, 2, req, 0) < 0) return -1;
        if (layer_has(r, flag_swa_sinks)) {
            const int64_t d_sink[2] = {H, 4};
            if (bind_alt(role_swa_sink, "attn_sinks.weight", "swa_sink.weight", d_sink, 2, req, 1) < 0) return -1;
        }
        if (layer_has(r, flag_rel_bias)) {
            const int64_t d_bias[2] = {2 * W + 1, H};
            if (bind_alt(role_swa_rel_bias, "attn_rel_bias.weight", "swa_rel_bias.weight", d_bias, 2, req, 1) < 0)
                return -1;
        }
    } else {
        const int64_t d_qa[2] = {E, H * HD};
        const int64_t d_qb[2] = {E, H * ROT};
        const int64_t d_kva[2] = {E, KV_RANK};
        const int64_t d_kvb[2] = {E, ROT};
        if (bind_alt(role_mla_q_a, "attn_q_a.weight", "mla_q_a.weight", d_qa, 2, req, 0) < 0) return -1;
        if (bind_one(role_mla_q_a_norm, "attn_q_a_norm.weight", d1_HD, 1, 0, 1) < 0) return -1;
        if (bind_alt(role_mla_q_b, "attn_q_b.weight", "mla_q_b.weight", d_qb, 2, req, 0) < 0) return -1;
        if (bind_alt(role_mla_kv_a, "attn_kv_a_mqa.weight", "mla_kv_a.weight", d_kva, 2, req, 0) < 0) return -1;
        if (bind_one(role_mla_kv_a_norm, "attn_kv_a_norm.weight", d1_KV, 1, 0, 1) < 0) return -1;
        if (bind_alt(role_mla_kv_b, "attn_kv_b.weight", "mla_kv_b.weight", d_kvb, 2, req, 0) < 0) return -1;
        if (bind_alt(role_mla_o, "attn_output.weight", "mla_o.weight", d2_EE, 2, req, 0) < 0) return -1;
    }

    if (layer_has(r, flag_engram)) {
        const int64_t d1_one[1] = {1};
        if (bind_alt(role_engram_key, "engram_key.weight", "engram.key.weight", d2_EE, 2, req, 0) < 0) return -1;
        if (bind_alt(role_engram_value, "engram_value.weight", "engram.value.weight", d2_EE, 2, req, 0) < 0) return -1;
        if (bind_alt(role_side_table, "side_table.scale", "engram.scale", d1_one, 1, 0, 1) < 0) return -1;
    }

    if (layer_moe(r)) {
        const int64_t d_router[2] = {E, NE};
        const int64_t d_rbias[1] = {NE};
        const int64_t d_g3[3] = {E, FF, NE};
        const int64_t d_gu3[3] = {E, 2 * FF, NE};
        const int64_t d_d3[3] = {FF, E, NE};
        if (bind_one(role_moe_router, "ffn_gate_inp.weight", d_router, 2, req, 0) < 0) return -1;
        if (bind_one(role_moe_router_bias, "exp_probs_b.bias", d_rbias, 1, 0, 1) < 0) return -1;
        const int g_rc = bind_one(role_moe_gate, "ffn_gate_exps.weight", d_g3, 3, 0, 0);
        if (g_rc < 0) return -1;
        if (g_rc == 1) {
            if (bind_one(role_moe_up, "ffn_up_exps.weight", d_g3, 3, req, 0) < 0) return -1;
        } else {
            if (bind_one(role_moe_gate_up, "ffn_gate_up_exps.weight", d_gu3, 3, req, 0) < 0) return -1;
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
    } else {
        const int64_t d_dg[2] = {E, static_cast<int64_t>(c.n_ff)};
        const int64_t d_dd[2] = {static_cast<int64_t>(c.n_ff), E};
        if (bind_one(role_dense_gate, "ffn_gate.weight", d_dg, 2, req, 0) < 0) return -1;
        if (bind_one(role_dense_up, "ffn_up.weight", d_dg, 2, req, 0) < 0) return -1;
        if (bind_one(role_dense_down, "ffn_down.weight", d_dd, 2, req, 0) < 0) return -1;
    }

    if (layer_has(r, flag_drafter_tap)) {
        if (bind_alt(role_drafter_proj, "dfly2_proj.weight", "drafter_proj.weight", d2_EE, 2, 0, 0) < 0) return -1;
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

inline const maya_drafter_hooks_v1 *drafter_hooks() noexcept {
    static const uint32_t kTaps[] = {38u, 41u};
    static const maya_drafter_hooks_v1 hooks = {
        sizeof(maya_drafter_hooks_v1),
        3u,          /* maya::draft::dfly2 */
        4u,          /* max_drafts */
        1u,          /* room_invariant: never shrinks trunk expert or KV budget (checklist 4.2) */
        2u,          /* n_taps */
        kTaps,
        0u,          /* weight_bytes_hint: trunk-external budget */
        0u,          /* kv_bytes_per_token: trunk-external budget */
        "dfly2."
    };
    return &hooks;
}

inline uint64_t elem_bytes_for_kv(uint32_t kv_format) noexcept {
    switch (kv_format) {
    case MAYA_KV_F32:
        return 4ull;
    case MAYA_KV_F16:
        return 2ull;
    default:
        return 1ull;  // FP8 / Q8 / compressed MLA FP8
    }
}

inline int cost_override(const model_config_state &state, const maya_plan_req *req, maya_cost_model *out) {
    if (!req || !out || req->struct_size < sizeof(*req) || out->struct_size < sizeof(*out)) return -1;
    const model_config_view &c = state.view;
    uint32_t swa_layers = 0;
    uint32_t mla_layers = 0;
    bool has_engram = false;
    for (uint32_t i = 0; i < c.n_layer; ++i) {
        if (c.layers[i].mixer == mixer_swa) ++swa_layers;
        else if (c.layers[i].mixer == mixer_mla) ++mla_layers;
        if (layer_has(c.layers[i], flag_engram)) has_engram = true;
    }

    const uint32_t kv_fmt = req->kv_format ? req->kv_format : static_cast<uint32_t>(MAYA_KV_FP8);
    const uint64_t eb = elem_bytes_for_kv(kv_fmt);
    const uint64_t swa_tok_b =
        static_cast<uint64_t>(swa_layers) * 2ull * static_cast<uint64_t>(c.n_kv_head) * static_cast<uint64_t>(c.head_dim) * eb;
    const uint64_t mla_vals = static_cast<uint64_t>(state.kv_lora_rank > 0 ? state.kv_lora_rank : c.head_dim) +
                              static_cast<uint64_t>(c.n_rot);
    const uint64_t mla_tok_b = static_cast<uint64_t>(mla_layers) * mla_vals * eb;
    const uint64_t kv_per_tok = swa_tok_b + mla_tok_b;

    const uint64_t ctx = req->context_tokens;
    const uint64_t ring = req->kv_ring_cells > 0 ? req->kv_ring_cells : ctx;
    const uint64_t mla_res_toks = ring < ctx ? ring : ctx;
    const uint64_t mla_spill_toks = (req->kv_spill_enabled && ctx > mla_res_toks) ? (ctx - mla_res_toks) : 0ull;
    const uint64_t swa_win = c.window > 0 ? static_cast<uint64_t>(c.window) : ctx;
    const uint64_t swa_active_toks = swa_win < ctx ? swa_win : ctx;
    const uint64_t swa_res_toks = ring < swa_active_toks ? ring : swa_active_toks;
    const uint64_t swa_spill_toks =
        (req->kv_spill_enabled && swa_active_toks > swa_res_toks) ? (swa_active_toks - swa_res_toks) : 0ull;

    *out = maya_cost_model{};
    out->struct_size = sizeof(*out);
    out->kv_bytes_per_token = kv_per_tok;
    out->kv_resident_bytes = mla_tok_b * mla_res_toks + swa_tok_b * swa_res_toks;
    out->kv_spill_bytes = mla_tok_b * mla_spill_toks + swa_tok_b * swa_spill_toks;
    // Engram side tables always stream via direct I/O; never count toward RAM residency.
    out->side_table_ram_bytes = 0ull;
    out->side_table_storage_bytes = has_engram ? kDefaultEngramStorageBytes : 0ull;
    // DFly2 drafter room invariance (checklist 4.2): enabling drafter adds 0 to trunk budget.
    out->drafter_extra_bytes = 0ull;
    // Uneven tensor-parallel sharding + exact fixed-order double host all-reduce.
    out->tp_supported = 1u;
    out->tp_units = c.n_head;
    out->host_ar_exact = 1u;
    out->mixed_gate_up = 1u;
    return 0;
}

inline int emit_info(const model_config_state &state, maya_kv_sink *sink) {
    if (!sink || sink->struct_size < sizeof(*sink) || !sink->emit) return -1;
    if (sink->emit(sink->context, "tp_uneven_host_ar", "1") != 0) return -1;
    if (sink->emit(sink->context, "kv_ring_spill", "1") != 0) return -1;
    if (sink->emit(sink->context, "engram_direct_io", "1") != 0) return -1;
    if (sink->emit(sink->context, "drafter", "dfly2") != 0) return -1;
    if (sink->emit(sink->context, "tensor_map", state.real_gguf_layout ? "real_gguf_v1" : "recipe_v1") != 0)
        return -1;
    return 0;
}

}  // namespace w3
}  // namespace
