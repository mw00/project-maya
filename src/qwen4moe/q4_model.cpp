// Project Maya - qwen4moe
//
// Qwen4 MoE model loading and checking: see q4_model.h.
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - src/models/qwen4exp.cpp (load_arch_hparams,
// load_arch_tensors) and the generic keys of src/llama-model.cpp; docs/qwen4moe/SPEC.md.

#include "q4_model.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <sstream>

namespace q4 {

namespace {

std::string fmt(const char * f, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return buf;
}

constexpr uint32_t k_max_ple_ngram = 8;
constexpr uint32_t k_max_ple_heads = 64;

std::string blk(uint32_t il, const char * name) { return fmt("blk.%u.%s", il, name); }

}  // namespace

const char * family_name(family f) {
    switch (f) {
        case family::qwen4: return "qwen4";
        case family::qwen38: return "qwen3.8";
        default: return "unknown";
    }
}

std::unique_ptr<model> model::load(const std::string & path, const load_options & opt) {
    std::unique_ptr<model> m(new model());
    m->file_ = gguf_model_file::open(path);
    const gguf_model_file & f = *m->file_;
    hparams & hp = m->hp_;

    // ---------------------------------------------------------------------------------------------------------
    // what the file is

    if (!f.get("general.architecture", hp.arch)) {
        throw error(path + ": the file has no general.architecture key, so it is not a model GGUF");
    }
    if (hp.arch != "qwen4exp") {
        throw error(path + ": maya-qwen4moe runs Qwen4 MoE models (GGUF architecture \"qwen4exp\"), this file is \"" +
                    hp.arch + "\"");
    }
    f.get("general.name", hp.name);
    f.get("tokenizer.ggml.pre", hp.tokenizer_pre);
    hp.fam = hp.tokenizer_pre == "qwen4" ? family::qwen4 : hp.tokenizer_pre == "qwen35" ? family::qwen38 : family::unknown;

    const std::string a = hp.arch + ".";
    auto key = [&](const char * k) { return a + k; };
    auto need = [&](const std::string & k, auto & v) {
        if (!f.get(k, v)) {
            throw error(path + ": missing key " + k);
        }
    };
    auto need_nonzero = [&](const std::string & k, uint32_t & v) {
        need(k, v);
        if (v == 0) {
            throw error(path + ": " + k + " must be greater than zero");
        }
    };

    // ---------------------------------------------------------------------------------------------------------
    // sizes

    need(key("context_length"), hp.n_ctx_train);
    need_nonzero(key("embedding_length"), hp.n_embd);
    need_nonzero(key("block_count"), hp.n_layer_all);
    f.get(key("nextn_predict_layers"), hp.n_nextn);
    if (hp.n_nextn >= hp.n_layer_all) {
        throw error(path + fmt(": nextn_predict_layers (%u) leaves no trunk layer of %u", hp.n_nextn, hp.n_layer_all));
    }
    hp.n_layer = hp.n_layer_all - hp.n_nextn;
    const uint32_t L = hp.n_layer_all;

    need(key("attention.layer_norm_rms_epsilon"), hp.f_norm_rms_eps);

    // MoE only (decision 3 of the plan)
    f.get(key("expert_count"), hp.n_expert);
    if (hp.n_expert == 0) {
        throw error(path + ": this is the dense Qwen4 (expert_count 0, Qwen4ForCausalLM). maya-qwen4moe runs the "
                           "Qwen4 MoE models only.");
    }
    if (!f.get_key_or_arr(key("expert_used_count"), hp.n_expert_used, L)) {
        throw error(path + ": missing key " + key("expert_used_count"));
    }
    for (uint32_t il = 0; il < L; ++il) {
        if (hp.n_expert_used[il] == 0 || hp.n_expert_used[il] > hp.n_expert) {
            throw error(path + fmt(": layer %u uses %u of %u experts", il, hp.n_expert_used[il], hp.n_expert));
        }
    }
    std::vector<uint32_t> n_ff;
    f.get_key_or_arr(key("feed_forward_length"), n_ff, L);
    if (!f.get_key_or_arr(key("expert_feed_forward_length"), hp.n_ff_exp, L)) {
        if (n_ff.empty()) {
            throw error(path + ": missing key " + key("expert_feed_forward_length"));
        }
        // as the reference: n_ff / n_expert_used when the file has no expert width
        hp.n_ff_exp.resize(L);
        for (uint32_t il = 0; il < L; ++il) {
            hp.n_ff_exp[il] = n_ff[il] / std::max<uint32_t>(hp.n_expert_used[il], 1);
        }
    }
    if (!f.get(key("expert_shared_feed_forward_length"), hp.n_ff_shexp) || hp.n_ff_shexp == 0) {
        hp.n_ff_shexp = n_ff.empty() ? 0 : n_ff[0];
    }
    // the generic loader reads the group keys for every architecture, so they apply here too
    f.get(key("expert_group_count"), hp.n_expert_groups);
    f.get(key("expert_group_used_count"), hp.n_group_used);
    if (hp.n_expert_groups > 1) {
        if (hp.n_expert_groups >= hp.n_expert || hp.n_expert % hp.n_expert_groups != 0 || hp.n_group_used == 0 ||
            hp.n_group_used > hp.n_expert_groups) {
            throw error(path + fmt(": %u experts in %u groups (%u used) is not a valid grouping", hp.n_expert,
                                   hp.n_expert_groups, hp.n_group_used));
        }
    }

    // attention geometry
    if (!f.get_key_or_arr(key("attention.head_count"), hp.n_head, L)) {
        throw error(path + ": missing key " + key("attention.head_count"));
    }
    if (!f.get_key_or_arr(key("attention.head_count_kv"), hp.n_head_kv, L)) {
        hp.n_head_kv = hp.n_head;
    }
    if (hp.n_head[0] == 0) {
        throw error(path + ": attention.head_count must be greater than zero");
    }
    hp.head_dim = hp.n_embd / hp.n_head[0];
    f.get(key("attention.key_length"), hp.head_dim);
    uint32_t head_dim_v = hp.head_dim;
    f.get(key("attention.value_length"), head_dim_v);
    if (head_dim_v != hp.head_dim) {
        throw error(path + fmt(": key_length %u and value_length %u differ; qwen4exp needs them equal", hp.head_dim,
                               head_dim_v));
    }
    f.get(key("attention.scale"), hp.attn_scale);

    // rope
    hp.n_rot = hp.head_dim;
    f.get(key("rope.dimension_count"), hp.n_rot);
    if (hp.n_rot > hp.head_dim || hp.n_rot % 2 != 0) {
        throw error(path + fmt(": rope.dimension_count %u does not fit head size %u", hp.n_rot, hp.head_dim));
    }
    {
        std::vector<uint32_t> sec;
        if (!f.get_key_or_arr(key("rope.dimension_sections"), sec, 4)) {
            throw error(path + ": missing key " + key("rope.dimension_sections"));
        }
        for (int i = 0; i < 4; ++i) {
            hp.rope_sections[i] = (int32_t) sec[i];
        }
    }
    f.get(key("rope.freq_base"), hp.rope_freq_base);
    {
        std::string st = "linear";
        f.get(key("rope.scaling.type"), st);
        if (st == "none") {
            hp.rope_scale_type = rope_scaling::none;
        } else if (st == "linear") {
            hp.rope_scale_type = rope_scaling::linear;
        } else if (st == "yarn") {
            hp.rope_scale_type = rope_scaling::yarn;
        } else {
            throw error(path + ": rope scaling \"" + st + "\" is not supported by maya-qwen4moe");
        }
        float factor = 0.0f;
        if (!f.get(key("rope.scaling.factor"), factor)) {
            f.get(key("rope.scale_linear"), factor);
        }
        hp.rope_freq_scale = factor == 0.0f ? 1.0f : 1.0f / factor;
        hp.n_ctx_orig_yarn = hp.n_ctx_train;
        f.get(key("rope.scaling.original_context_length"), hp.n_ctx_orig_yarn);
        f.get(key("rope.scaling.attn_factor"), hp.rope_attn_factor);
        f.get(key("rope.scaling.yarn_ext_factor"), hp.yarn_ext_factor);
        f.get(key("rope.scaling.yarn_attn_factor"), hp.yarn_attn_factor);
        f.get(key("rope.scaling.yarn_beta_fast"), hp.yarn_beta_fast);
        f.get(key("rope.scaling.yarn_beta_slow"), hp.yarn_beta_slow);
    }

    // gated DeltaNet
    need_nonzero(key("ssm.conv_kernel"), hp.ssm_d_conv);
    need_nonzero(key("ssm.inner_size"), hp.ssm_d_inner);
    need_nonzero(key("ssm.state_size"), hp.ssm_d_state);
    need_nonzero(key("ssm.time_step_rank"), hp.ssm_dt_rank);
    need_nonzero(key("ssm.group_count"), hp.ssm_n_group);
    if (hp.ssm_d_state * hp.ssm_dt_rank != hp.ssm_d_inner) {
        throw error(path + fmt(": ssm state %u x time_step_rank %u != inner size %u", hp.ssm_d_state, hp.ssm_dt_rank,
                               hp.ssm_d_inner));
    }
    if (hp.ssm_dt_rank % hp.ssm_n_group != 0) {
        throw error(path + fmt(": %u value heads do not divide into %u key heads", hp.ssm_dt_rank, hp.ssm_n_group));
    }

    // hyper-connections
    need(key("hyper_connection.count"), hp.hc_mult);
    if (hp.hc_mult <= 1) {
        throw error(path + fmt(": hyper_connection.count must be greater than one, got %u", hp.hc_mult));
    }
    need_nonzero(key("hyper_connection.low_rank"), hp.hc_low_rank);

    // QSA indexer
    need_nonzero(key("attention.indexer.head_count"), hp.indexer_n_head);
    need_nonzero(key("attention.indexer.key_length"), hp.indexer_head_size);
    need_nonzero(key("attention.indexer.top_k"), hp.indexer_top_k);
    if (!f.get_key_or_arr(key("attention.compress_ratios"), hp.compress_ratios, L)) {
        hp.compress_ratios.assign(L, 0);
    }
    hp.kpool = 0;
    for (uint32_t il = 0; il < L; ++il) {
        const uint32_t r = hp.compress_ratios[il];
        if (r == 0) {
            continue;
        }
        if (hp.kpool != 0 && r != hp.kpool) {
            throw error(path + fmt(": QSA layers must share one compress ratio, got %u and %u", hp.kpool, r));
        }
        hp.kpool = r;
    }
    if (hp.kpool == 1 || (hp.kpool > 0 && hp.indexer_top_k % hp.kpool != 0)) {
        throw error(path + fmt(": QSA needs a compress ratio above 1 that divides the top-k budget, got %u and %u",
                               hp.kpool, hp.indexer_top_k));
    }
    if (hp.kpool > 0 && hp.indexer_head_size < hp.n_rot) {
        throw error(path + fmt(": the indexer key length %u is shorter than the rotary width %u", hp.indexer_head_size,
                               hp.n_rot));
    }

    // layer kinds: linear attention everywhere except every full_attention_interval-th trunk layer
    hp.is_recr.assign(L, 0);
    {
        uint64_t n_arr = 0;
        if (f.arr_len(key("attention.recurrent_layers"), n_arr)) {
            std::vector<uint32_t> rec;
            f.get_key_or_arr(key("attention.recurrent_layers"), rec, L);
            for (uint32_t il = 0; il < L; ++il) {
                hp.is_recr[il] = rec[il] ? 1 : 0;
            }
        } else {
            uint32_t interval = 4;
            f.get(key("full_attention_interval"), interval);
            if (interval == 0) {
                throw error(path + ": full_attention_interval must be greater than zero");
            }
            for (uint32_t il = 0; il < L; ++il) {
                hp.is_recr[il] = (il < hp.n_layer && (il + 1) % interval != 0) ? 1 : 0;
            }
        }
    }

    // PLE n-gram hash embeddings: the key group is absent when the model has none
    hp.is_ple.assign(L, 0);
    {
        uint64_t n_ple = 0;
        f.arr_len(key("ple.layers"), n_ple);
        if (n_ple > 0) {
            f.get_arr(key("ple.layers"), hp.ple_layers);
            if (hp.ple_layers.size() != 1) {
                throw error(path + fmt(": ple.layers lists %zu layers, but only one PLE layer is supported",
                                       hp.ple_layers.size()));
            }
            for (uint32_t il : hp.ple_layers) {
                if (il >= L) {
                    throw error(path + fmt(": PLE layer %u is out of range", il));
                }
                hp.is_ple[il] = 1;
            }
            need(key("ple.ngram_size"), hp.ple_ngram_size);
            need(key("ple.heads_per_ngram"), hp.ple_heads_per_ngram);
            need_nonzero(key("ple.conv_kernel"), hp.ple_conv_kernel);
            need(key("ple.eos_token_id"), hp.ple_eos_token_id);
            f.get(key("ple.image_token_id"), hp.ple_image_token_id);
            need_nonzero(key("embedding_length_per_layer_input"), hp.ple_head_dim);
            if (hp.ple_ngram_size < 2 || hp.ple_ngram_size > k_max_ple_ngram) {
                throw error(path + fmt(": PLE n-gram size %u is out of range", hp.ple_ngram_size));
            }
            hp.ple_n_heads = (hp.ple_ngram_size - 1) * hp.ple_heads_per_ngram;
            if (hp.ple_n_heads == 0 || hp.ple_n_heads > k_max_ple_heads) {
                throw error(path + fmt(": PLE head count %u is out of range", hp.ple_n_heads));
            }
            if (hp.ple_head_dim * hp.ple_n_heads != hp.n_embd) {
                throw error(path + fmt(": %u PLE heads of %u do not make the hidden size %u", hp.ple_n_heads,
                                       hp.ple_head_dim, hp.n_embd));
            }
            f.get_arr(key("ple.layer_multipliers"), hp.ple_multipliers);
            if (hp.ple_multipliers.size() < hp.ple_ngram_size) {
                throw error(path + fmt(": ple.layer_multipliers has %zu entries, at least %u are required",
                                       hp.ple_multipliers.size(), hp.ple_ngram_size));
            }
            std::vector<uint64_t> offs, sizes;
            f.get_arr(key("ple.head_offsets"), offs);
            f.get_arr(key("ple.head_vocab_sizes"), sizes);
            if (offs.size() < hp.ple_n_heads || sizes.size() < hp.ple_n_heads) {
                throw error(path + fmt(": the PLE head ranges list fewer than %u heads", hp.ple_n_heads));
            }
            hp.ple_head_offsets.resize(hp.ple_n_heads);
            hp.ple_head_vocab_sizes.resize(hp.ple_n_heads);
            for (uint32_t h = 0; h < hp.ple_n_heads; ++h) {
                const uint64_t lim = (uint64_t) std::numeric_limits<int32_t>::max();
                if (sizes[h] == 0 || offs[h] > lim || sizes[h] > lim || offs[h] + sizes[h] > lim) {
                    throw error(path + fmt(": PLE head %u range does not fit a 32-bit row index", h));
                }
                hp.ple_head_offsets[h]     = (uint32_t) offs[h];
                hp.ple_head_vocab_sizes[h] = (uint32_t) sizes[h];
            }
        }
    }
    for (uint32_t il = 0; il < L; ++il) {
        if (hp.is_ple[il] && !hp.is_recr[il]) {
            throw error(path + fmt(": PLE layer %u is not a linear attention layer", il));
        }
    }

    // ---------------------------------------------------------------------------------------------------------
    // tensors

    model_tensors & w = m->w_;
    w.layers.resize(L);
    const int64_t E      = hp.n_embd;
    const int64_t hc     = hp.hc_mult;
    const int64_t hc_dim = hp.hc_dim();
    const int64_t hc_lr  = hp.hc_low_rank;

    std::map<std::string, bool> used;
    // shape in ggml order; flat_ok: the tensor may be stored with its dimensions merged (a [n, hc] gamma as [n*hc])
    auto get = [&](const std::string & name, std::vector<int64_t> shape, bool required, bool flat_ok = false)
        -> const gguf_tensor * {
        const gguf_tensor * t = f.tensor(name);
        if (!t) {
            if (required) {
                throw error(path + ": missing tensor " + name);
            }
            return nullptr;
        }
        int64_t want_n = 1;
        for (int64_t d : shape) {
            want_n *= d;
        }
        bool ok = true;
        for (size_t d = 0; d < 4; ++d) {
            const int64_t want = d < shape.size() ? shape[d] : 1;
            if (t->ne[d] != want) {
                ok = false;
            }
        }
        if (!ok && !(flat_ok && t->nelements() == want_n)) {
            std::ostringstream o;
            o << "[";
            for (size_t d = 0; d < shape.size(); ++d) {
                o << (d ? ", " : "") << shape[d];
            }
            o << "]";
            throw error(path + ": tensor " + name + " has shape " + t->shape_str() + ", expected " + o.str());
        }
        used[name] = true;
        return t;
    };
    auto wname = [](const std::string & base) { return base + ".weight"; };

    // a file without blk.0's first HC norm is MTP-only, a file without the first MTP projection is trunk-only
    const bool has_trunk = f.tensor(wname(blk(0, "hc_attn_norm"))) != nullptr;
    const bool has_mtp   = hp.n_nextn > 0 && f.tensor(wname(blk(hp.n_layer, "nextn.eh_proj"))) != nullptr;
    if (!has_trunk) {
        throw error(path + ": the file holds only the MTP block (an MTP-only file); load the main model file");
    }

    // the embedding table sets the vocabulary size
    {
        const gguf_tensor * t = f.tensor("token_embd.weight");
        if (!t) {
            throw error(path + ": missing tensor token_embd.weight");
        }
        if (t->ne[0] != E || t->ne[1] < 1 || t->ne[2] != 1 || t->ne[3] != 1) {
            throw error(path + ": token_embd.weight has shape " + t->shape_str());
        }
        hp.n_vocab    = (uint32_t) t->ne[1];
        w.tok_embd    = t;
        used[t->name] = true;
    }
    const int64_t V = hp.n_vocab;
    w.hc_head_norm = get("output_hc_norm.weight", {E, hc}, true, true);
    w.hc_head_down = get("output_hc_down.weight", {hc_dim, hc_lr}, true);
    w.hc_head_up   = get("output_hc_up.weight", {hc_lr, hc_dim}, true);
    w.output       = get("output.weight", {E, V}, false);
    if (!w.output) {
        w.output      = w.tok_embd;
        w.output_tied = true;
    }

    if (hp.has_ple()) {
        int64_t rows = 0;
        for (uint32_t h = 0; h < hp.ple_n_heads; ++h) {
            rows = std::max<int64_t>(rows, (int64_t) hp.ple_head_offsets[h] + hp.ple_head_vocab_sizes[h]);
        }
        const gguf_tensor * t = f.tensor("per_layer_token_embd.weight");
        if (!t) {
            throw error(path + ": missing tensor per_layer_token_embd.weight");
        }
        if (t->ne[0] != hp.ple_head_dim || t->ne[1] < rows || t->ne[2] != 1 || t->ne[3] != 1) {
            throw error(path + ": per_layer_token_embd.weight has shape " + t->shape_str() +
                        fmt(", expected [%u, >= %" PRId64 "]", hp.ple_head_dim, rows));
        }
        used[t->name] = true;
        w.ple_tok_embd       = t;
        w.ple_tok_embd_scale = get("per_layer_token_embd.scale", {1}, false);
        if (w.ple_tok_embd_scale) {
            if (w.ple_tok_embd_scale->type != T_F32) {
                throw error(path + ": per_layer_token_embd.scale must be F32");
            }
            std::memcpy(&w.ple_scale, w.ple_tok_embd_scale->data, sizeof(float));
        }
    }

    auto load_block = [&](uint32_t il, bool required) {
        layer_tensors & lt = w.layers[il];
        const int64_t n_ff_exp   = hp.n_ff_exp[il];
        const int64_t n_ff_shexp = hp.n_ff_shexp;
        const int64_t key_dim    = hp.gdn_key_dim();
        const int64_t value_dim  = hp.gdn_value_dim();
        const int64_t conv_dim   = hp.gdn_conv_dim();
        const int64_t n_v_heads  = hp.ssm_dt_rank;
        const int64_t hd         = hp.head_dim;
        const int64_t nq         = (int64_t) hd * hp.n_head[il];
        const int64_t nkv        = (int64_t) hd * hp.n_head_kv[il];
        const int64_t idx_dim    = hp.indexer_head_size;
        (void) key_dim;

        // returns false when an optional (MTP) block is incomplete
        auto merged_or_split = [&](const char * merged, const char * a_name, const char * b_name, int64_t n_in,
                                   int64_t n_a, int64_t n_b, const gguf_tensor *& m_t, const gguf_tensor *& a_t,
                                   const gguf_tensor *& b_t) {
            m_t = get(wname(blk(il, merged)), {n_in, n_a + n_b}, false);
            if (!m_t) {
                a_t = get(wname(blk(il, a_name)), {n_in, n_a}, required);
                b_t = get(wname(blk(il, b_name)), {n_in, n_b}, required);
            }
        };

        lt.hc_attn_norm = get(wname(blk(il, "hc_attn_norm")), {E, hc}, required, true);
        lt.hc_attn_up   = get(wname(blk(il, "hc_attn_up")), {hc_lr, hc_dim}, required);
        merged_or_split("hc_attn_down_inject", "hc_attn_down", "hc_attn_inject", hc_dim, hc_lr, hc,
                        lt.hc_attn_down_inject, lt.hc_attn_down, lt.hc_attn_inject);
        lt.hc_ffn_norm = get(wname(blk(il, "hc_ffn_norm")), {E, hc}, required, true);
        lt.hc_ffn_up   = get(wname(blk(il, "hc_ffn_up")), {hc_lr, hc_dim}, required);
        merged_or_split("hc_ffn_down_inject", "hc_ffn_down", "hc_ffn_inject", hc_dim, hc_lr, hc,
                        lt.hc_ffn_down_inject, lt.hc_ffn_down, lt.hc_ffn_inject);

        if (!hp.is_recr[il]) {
            lt.wqkv = get(wname(blk(il, "attn_qkv")), {E, 2 * nq + 2 * nkv}, false);
            if (lt.wqkv) {
                lt.bqkv = get(blk(il, "attn_qkv.bias"), {2 * nq + 2 * nkv}, false);
            } else {
                lt.wq = get(wname(blk(il, "attn_q")), {E, 2 * nq}, required);
                lt.wk = get(wname(blk(il, "attn_k")), {E, nkv}, required);
                lt.wv = get(wname(blk(il, "attn_v")), {E, nkv}, required);
                lt.bq = get(blk(il, "attn_q.bias"), {2 * nq}, false);
                lt.bk = get(blk(il, "attn_k.bias"), {nkv}, false);
                lt.bv = get(blk(il, "attn_v.bias"), {nkv}, false);
            }
            lt.wo          = get(wname(blk(il, "attn_output")), {nq, E}, required);
            lt.attn_q_norm = get(wname(blk(il, "attn_q_norm")), {hd}, required);
            lt.attn_k_norm = get(wname(blk(il, "attn_k_norm")), {hd}, required);
            lt.idx_q_proj  = get(wname(blk(il, "indexer.q_proj")), {E, (int64_t) hp.indexer_n_head * idx_dim}, required);
            lt.idx_k_proj  = get(wname(blk(il, "indexer.k_proj")), {E, idx_dim}, required);
            lt.idx_q_norm  = get(wname(blk(il, "indexer.q_norm")), {idx_dim}, required);
            lt.idx_k_norm  = get(wname(blk(il, "indexer.k_norm")), {idx_dim}, required);
        } else {
            merged_or_split("attn_qkv_gate", "attn_qkv", "attn_gate", E, conv_dim, value_dim, lt.wqkv_gate,
                            lt.wqkv_lin, lt.wgate_lin);
            lt.ssm_conv1d = get(wname(blk(il, "ssm_conv1d")), {hp.ssm_d_conv, conv_dim}, required);
            lt.ssm_dt     = get(blk(il, "ssm_dt.bias"), {n_v_heads}, required);
            lt.ssm_a      = get(blk(il, "ssm_a"), {n_v_heads}, required);
            merged_or_split("ssm_beta_alpha", "ssm_beta", "ssm_alpha", E, n_v_heads, n_v_heads, lt.ssm_beta_alpha,
                            lt.ssm_beta, lt.ssm_alpha);
            lt.ssm_norm = get(wname(blk(il, "ssm_norm")), {hp.ssm_d_state}, required);
            lt.ssm_out  = get(wname(blk(il, "ssm_out")), {value_dim, E}, required);
        }

        if (hp.is_ple[il]) {
            lt.ple_key        = get(wname(blk(il, "ple_key")), {E, hc_dim}, required);
            lt.ple_value      = get(wname(blk(il, "ple_value")), {E, E}, required);
            lt.ple_norm_key   = get(wname(blk(il, "ple_norm_key")), {E, hc}, required, true);
            lt.ple_norm_query = get(wname(blk(il, "ple_norm_query")), {E, hc}, required, true);
            lt.ple_norm_conv  = get(wname(blk(il, "ple_norm_conv")), {E, hc}, required, true);
            lt.ple_conv1d     = get(wname(blk(il, "ple_conv1d")), {hp.ple_conv_kernel, 1, hc_dim}, required, true);
        }

        const int64_t ne = hp.n_expert;
        lt.ffn_gate_inp  = get(wname(blk(il, "ffn_gate_inp")), {E, ne}, required);
        lt.ffn_down_exps = get(wname(blk(il, "ffn_down_exps")), {n_ff_exp, E, ne}, required);
        lt.ffn_gate_up_exps = get(wname(blk(il, "ffn_gate_up_exps")), {E, 2 * n_ff_exp, ne}, false);
        if (!lt.ffn_gate_up_exps) {
            lt.ffn_gate_exps = get(wname(blk(il, "ffn_gate_exps")), {E, n_ff_exp, ne}, required);
            lt.ffn_up_exps   = get(wname(blk(il, "ffn_up_exps")), {E, n_ff_exp, ne}, required);
        }
        lt.ffn_gate_inp_shexp = get(wname(blk(il, "ffn_gate_inp_shexp")), {E}, required);
        lt.ffn_gate_shexp     = get(wname(blk(il, "ffn_gate_shexp")), {E, n_ff_shexp}, required);
        lt.ffn_up_shexp       = get(wname(blk(il, "ffn_up_shexp")), {E, n_ff_shexp}, required);
        lt.ffn_down_shexp     = get(wname(blk(il, "ffn_down_shexp")), {n_ff_shexp, E}, required);
    };

    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        load_block(il, true);
    }

    // MTP blocks: optional; the engine drafts with them only when every tensor is there
    m->mtp_ok_ = false;
    if (hp.n_nextn > 0 && !has_mtp) {
        m->mtp_note_ = "the file declares an MTP block but carries none of its tensors";
    } else if (hp.n_nextn > 0) {
        try {
            for (uint32_t il = hp.n_layer; il < L; ++il) {
                load_block(il, true);
                layer_tensors & lt = w.layers[il];
                lt.nextn_eh_proj      = get(wname(blk(il, "nextn.eh_proj")), {2 * E, E}, true);
                lt.nextn_enorm        = get(wname(blk(il, "nextn.enorm")), {E}, true);
                lt.nextn_hnorm        = get(wname(blk(il, "nextn.hnorm")), {E, hc}, true, true);
                lt.nextn_hc_head_norm = get(wname(blk(il, "nextn.hc_head_norm")), {E, hc}, true, true);
                lt.nextn_hc_head_down = get(wname(blk(il, "nextn.hc_head_down")), {hc_dim, hc_lr}, true);
                lt.nextn_hc_head_up   = get(wname(blk(il, "nextn.hc_head_up")), {hc_lr, hc_dim}, true);
            }
            m->mtp_ok_ = true;
        } catch (const error & e) {
            m->mtp_note_ = std::string("MTP block unusable: ") + e.what();
            for (uint32_t il = hp.n_layer; il < L; ++il) {
                w.layers[il] = layer_tensors{};
            }
        }
    } else {
        m->mtp_note_ = "the file has no MTP block";
    }
    if (opt.require_mtp && !m->mtp_ok_) {
        throw error(path + ": MTP drafting was requested, but " + m->mtp_note_);
    }

    // every weight must be a type the engine can read
    for (const auto & kv : used) {
        const gguf_tensor * t = f.tensor(kv.first);
        if (!get_type_info(t->type)) {
            throw error(path + ": tensor " + t->name + " has an unsupported type");
        }
    }
    return m;
}

std::vector<std::string> model::describe() const {
    const hparams & hp = hp_;
    std::vector<std::string> out;
    uint32_t n_lin = 0, n_full = 0, n_qsa = 0;
    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        if (hp.is_recr[il]) {
            ++n_lin;
        } else {
            ++n_full;
            n_qsa += hp.is_qsa(il) ? 1 : 0;
        }
    }
    out.push_back(fmt("family=%s arch=%s name=%s", family_name(hp.fam), hp.arch.c_str(),
                      hp.name.empty() ? "-" : hp.name.c_str()));
    out.push_back(fmt("layers=%u linear=%u full=%u qsa=%u mtp=%u%s", hp.n_layer, n_lin, n_full, n_qsa, hp.n_nextn,
                      hp.n_nextn && !mtp_ok_ ? "(unusable)" : ""));
    out.push_back(fmt("n_embd=%u heads=%u/%u head_dim=%u rope=%u/%g sections=%d,%d,%d,%d", hp.n_embd, hp.n_head[0],
                      hp.n_head_kv[0], hp.head_dim, hp.n_rot, (double) hp.rope_freq_base, hp.rope_sections[0],
                      hp.rope_sections[1], hp.rope_sections[2], hp.rope_sections[3]));
    out.push_back(fmt("experts=%u used=%u ff_exp=%u ff_shexp=%u", hp.n_expert, hp.n_expert_used[0], hp.n_ff_exp[0],
                      hp.n_ff_shexp));
    out.push_back(fmt("gdn state=%u kheads=%u vheads=%u conv=%u", hp.ssm_d_state, hp.ssm_n_group, hp.ssm_dt_rank,
                      hp.ssm_d_conv));
    out.push_back(fmt("hc=%u low_rank=%u indexer heads=%u dim=%u top_k=%u kpool=%u", hp.hc_mult, hp.hc_low_rank,
                      hp.indexer_n_head, hp.indexer_head_size, hp.indexer_top_k, hp.kpool));
    if (hp.has_ple()) {
        out.push_back(fmt("ple layer=%u ngram=%u heads=%u head_dim=%u conv=%u", hp.ple_layers[0], hp.ple_ngram_size,
                          hp.ple_n_heads, hp.ple_head_dim, hp.ple_conv_kernel));
    } else {
        out.push_back("ple=none");
    }
    out.push_back(fmt("vocab=%u ctx_train=%u tied_output=%d", hp.n_vocab, hp.n_ctx_train, w_.output_tied ? 1 : 0));
    return out;
}

std::string model::type_summary() const {
    std::map<std::string, uint64_t> bytes;
    for (const auto & t : file_->tensors()) {
        bytes[type_name(t.type)] += t.nbytes;
    }
    std::string s;
    for (const auto & kv : bytes) {
        s += fmt("%s%s:%.2fG", s.empty() ? "" : " ", kv.first.c_str(), (double) kv.second / 1e9);
    }
    return s;
}

}  // namespace q4
