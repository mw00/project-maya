// Project Maya - nemochonk
#include "nc_model.h"

#include "nc_quant.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <sstream>

namespace nc {
namespace {

std::string shape_str(const gguf_tensor & t) { return t.shape_str(); }

void expect_shape(const gguf_tensor & t, const std::vector<int64_t> & ne, const char * what) {
    for (size_t i = 0; i < ne.size(); ++i) {
        if (t.ne[i] != ne[i]) {
            throw error(std::string(what) + " " + t.name + " has shape " + shape_str(t) + ", expected ne[0.." +
                        std::to_string(ne.size() - 1) + "] = " + [&] {
                            std::ostringstream o;
                            o << "[";
                            for (size_t k = 0; k < ne.size(); ++k) { o << (k ? "," : "") << ne[k]; }
                            o << "]";
                            return o.str();
                        }());
        }
    }
}

uint32_t get_u32(const gguf_model_file & f, const std::string & key, uint32_t def = 0, bool required = true) {
    uint32_t v = 0;
    if (f.get(key, v)) { return v; }
    if (required) { throw error("key not found in model: " + key); }
    return def;
}

float get_f32(const gguf_model_file & f, const std::string & key, float def = 0.0f, bool required = true) {
    float v = 0.0f;
    if (f.get(key, v)) { return v; }
    if (required) { throw error("key not found in model: " + key); }
    return def;
}

std::vector<uint32_t> get_arr_u32(const gguf_model_file & f, const std::string & key, size_t expect = 0,
                                  bool required = true) {
    std::vector<uint32_t> v;
    if (f.get_arr(key, v)) {
        if (expect && v.size() != expect) {
            throw error("key " + key + " has " + std::to_string(v.size()) + " entries, expected " +
                        std::to_string(expect));
        }
        return v;
    }
    if (required) { throw error("key not found in model: " + key); }
    return v;
}

const gguf_tensor & need_in(const gguf_model_file & f, const std::string & name, const std::vector<int64_t> & ne) {
    const gguf_tensor * t = f.tensor(name);
    if (!t) { throw error("missing tensor: " + name); }
    expect_shape(*t, ne, "tensor");
    if (!quant_can_dequantize(t->type)) {
        throw error("tensor " + name + " has unsupported type " + std::to_string(t->type) + " (" +
                    type_name(t->type) + ")");
    }
    return *t;
}

const gguf_tensor * opt_in(const gguf_model_file & f, const std::string & name, const std::vector<int64_t> & ne) {
    const gguf_tensor * t = f.tensor(name);
    if (!t) { return nullptr; }
    expect_shape(*t, ne, "tensor");
    if (!quant_can_dequantize(t->type)) {
        throw error("tensor " + name + " has unsupported type " + std::to_string(t->type) + " (" +
                    type_name(t->type) + ")");
    }
    return t;
}

const gguf_tensor & need_any(const gguf_model_file & f, const std::string & a, const std::string & b,
                             const std::vector<int64_t> & ne) {
    if (const gguf_tensor * t = opt_in(f, a, ne)) { return *t; }
    if (const gguf_tensor * t = opt_in(f, b, ne)) { return *t; }
    throw error("missing tensor: " + a + " (or " + b + ")");
}

void check_float_vector(const gguf_tensor & t, const char * what) {
    if (t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3] > 65536) { (void) what; }
    if (t.type != T_F32 && t.type != T_F16 && t.type != T_BF16 && !quant_can_dequantize(t.type)) {
        throw error(std::string(what) + " " + t.name + " has an unreadable type");
    }
}

bool starts_with(const std::string & s, const char * p) {
    const size_t n = std::strlen(p);
    return s.size() >= n && s.compare(0, n, p) == 0;
}
bool ends_with(const std::string & s, const char * p) {
    const size_t n = std::strlen(p);
    return s.size() >= n && s.compare(s.size() - n, n, p) == 0;
}

struct mistral_block_map {
    char mixer = 'M';      // 'M' (GDP) or '*' (sparse)
    char ffn   = 0;        // 0 (none), '-' (dense), 'E' (MoE)
    uint32_t mix_sub = 0;  // sublayer index in layers.<sublayer>
    uint32_t ffn_sub = 0;  // sublayer index for dense '-' (for 'E', MoE lives under mix_sub)
};

bool is_mistral_metadata(const gguf_model_file & f) {
    return (f.has("nemochonk.hybrid_layer_pattern") || f.has("nemochonk.params.hybrid_layer_pattern")) &&
           !f.has("nemochonk.attention.layer_norm_epsilon") &&
           !f.has("nemochonk.moe_latent_size");
}

bool is_mistral_tensor_layout(const gguf_model_file & f) {
    return f.tensor("blk.0.attn_norm.weight") == nullptr &&
           (f.tensor("layers.0.attention_norm.weight") != nullptr || f.tensor("tok_embeddings.weight") != nullptr);
}

std::vector<mistral_block_map> parse_hybrid_pattern(const std::string & pat) {
    std::vector<mistral_block_map> blocks;
    for (uint32_t i = 0; i < (uint32_t) pat.size(); ++i) {
        const char ch = pat[i];
        if (ch == 'M' || ch == '*') {
            mistral_block_map bm;
            bm.mixer   = ch;
            bm.mix_sub = i;
            blocks.push_back(bm);
        } else if (ch == '-' || ch == 'E') {
            if (blocks.empty() || blocks.back().ffn != 0) {
                throw error("invalid nemochonk.hybrid_layer_pattern at index " + std::to_string(i));
            }
            blocks.back().ffn     = ch;
            blocks.back().ffn_sub = (ch == '-') ? i : blocks.back().mix_sub;
        } else {
            throw error(std::string("unexpected char '") + ch + "' in nemochonk.hybrid_layer_pattern");
        }
    }
    return blocks;
}

void read_hparams(const gguf_model_file & f, const std::string & path, hparams & hp) {
    std::string arch;
    if (!f.get("general.architecture", arch)) { throw error(path + " is not a model GGUF (no general.architecture)"); }
    if (arch != "nemochonk") {
        throw error(path + " is not a NemoChonk model: its architecture is \"" + arch + "\", expected \"nemochonk\"");
    }
    hp.arch = arch;
    f.get("general.name", hp.name);
    hp.n_vocab       = get_u32(f, "nemochonk.vocab_size");
    hp.n_ctx_train   = get_u32(f, "nemochonk.context_length");
    hp.n_embd        = get_u32(f, "nemochonk.embedding_length");
    hp.rms_eps       = get_f32(f, "nemochonk.attention.layer_norm_rms_epsilon");
    hp.n_head        = get_u32(f, "nemochonk.attention.head_count");
    hp.head_dim      = get_u32(f, "nemochonk.attention.key_length");
    hp.value_dim     = get_u32(f, "nemochonk.attention.value_length", hp.head_dim, false);
    hp.n_expert      = get_u32(f, "nemochonk.expert_count");
    hp.n_expert_used = get_u32(f, "nemochonk.expert_used_count");
    hp.n_expert_shared = get_u32(f, "nemochonk.expert_shared_count", 0, false);
    hp.expert_weights_scale = get_f32(f, "nemochonk.expert_weights_scale", 1.0f, false);

    std::vector<uint32_t> n_ff;
    if (is_mistral_metadata(f)) {
        std::string pat;
        if (!f.get("nemochonk.hybrid_layer_pattern", pat) && !f.get("nemochonk.params.hybrid_layer_pattern", pat)) {
            throw error(path + ": missing nemochonk.hybrid_layer_pattern");
        }
        const auto blocks = parse_hybrid_pattern(pat);
        const uint32_t n_kv_sparse = get_u32(f, "nemochonk.attention.head_count_kv", 1, false);
        const uint32_t dense_ff    = get_u32(f, "nemochonk.feed_forward_length");
        const uint32_t exp_ff      = get_u32(f, "nemochonk.expert_feed_forward_length");
        const bool has_inline_mtp  = (f.tensor("mtp_linear.weight") != nullptr &&
                                      f.tensor("mtp_layers.0.attention_norm.weight") != nullptr);
        bool mtp_is_moe = true;
        f.get("nemochonk.params.mtp.is_moe", mtp_is_moe);

        hp.n_layer     = (uint32_t) blocks.size();
        hp.n_nextn     = has_inline_mtp ? 1u : 0u;
        hp.n_layer_all = hp.n_layer + hp.n_nextn;
        hp.ln_eps      = get_f32(f, "nemochonk.params.dsa.norm_eps", 1e-6f, false);
        hp.moe_latent  = get_u32(f, "nemochonk.params.moe.expert_latent_dim");
        if (!f.get("nemochonk.params.moe.router_bias_space", hp.router_bias_space)) {
            hp.router_bias_space = "score";
        }
        std::string renorm;
        f.get("nemochonk.params.moe.renorm_strategy", renorm);
        hp.expert_weights_norm = renorm.empty() || renorm == "NORMALIZED_SIGMOID";
        hp.expert_gating_func  = 2;
        hp.idx_n_head          = get_u32(f, "nemochonk.params.dsa.n_heads");
        hp.idx_head_dim        = get_u32(f, "nemochonk.params.dsa.head_dim");
        hp.idx_top_k           = get_u32(f, "nemochonk.params.dsa.topk");
        hp.ssm_conv_kernel     = get_u32(f, "nemochonk.params.gdp.conv_kernel_size");
        hp.ssm_group_count     = get_u32(f, "nemochonk.params.gdp.n_qk_heads");
        hp.ssm_state_size      = get_u32(f, "nemochonk.params.gdp.qk_head_dim");
        hp.ssm_dt_rank         = get_u32(f, "nemochonk.params.gdp.n_v_heads");
        const uint32_t v_hdim  = get_u32(f, "nemochonk.params.gdp.v_head_dim");
        hp.ssm_inner_size      = hp.ssm_dt_rank * v_hdim;
        hp.hc_mult             = get_u32(f, "nemochonk.params.residual.wide_residual.num_residuals");

        hp.head_count_kv.resize(hp.n_layer_all, 0);
        n_ff.assign(hp.n_layer_all, 0);
        hp.n_ff_exp.assign(hp.n_layer_all, 0);
        for (uint32_t bi = 0; bi < hp.n_layer; ++bi) {
            hp.head_count_kv[bi] = (blocks[bi].mixer == 'M') ? 0u : n_kv_sparse;
            n_ff[bi]             = (blocks[bi].ffn == '-') ? dense_ff : 0u;
            hp.n_ff_exp[bi]      = (blocks[bi].ffn == 'E') ? exp_ff : 0u;
        }
        if (has_inline_mtp) {
            hp.head_count_kv[hp.n_layer] = n_kv_sparse;
            n_ff[hp.n_layer]             = mtp_is_moe ? 0u : dense_ff;
            hp.n_ff_exp[hp.n_layer]      = mtp_is_moe ? exp_ff : 0u;
        }
    } else {
        hp.n_layer_all   = get_u32(f, "nemochonk.block_count");
        hp.n_nextn       = get_u32(f, "nemochonk.nextn_predict_layers", 0, false);
        if (hp.n_nextn > hp.n_layer_all || hp.n_layer_all == hp.n_nextn) {
            throw error(path + ": invalid block_count / nextn_predict_layers");
        }
        hp.n_layer       = hp.n_layer_all - hp.n_nextn;
        hp.ln_eps        = get_f32(f, "nemochonk.attention.layer_norm_epsilon", 1e-6f, true);
        f.get("nemochonk.expert_weights_norm", hp.expert_weights_norm);
        hp.expert_gating_func = get_u32(f, "nemochonk.expert_gating_func", 2, false);
        hp.moe_latent    = get_u32(f, "nemochonk.moe_latent_size");
        f.get("nemochonk.router_bias_space", hp.router_bias_space);
        hp.idx_n_head    = get_u32(f, "nemochonk.attention.indexer.head_count");
        hp.idx_head_dim  = get_u32(f, "nemochonk.attention.indexer.key_length");
        hp.idx_top_k     = get_u32(f, "nemochonk.attention.indexer.top_k");
        hp.ssm_conv_kernel = get_u32(f, "nemochonk.ssm.conv_kernel");
        hp.ssm_group_count = get_u32(f, "nemochonk.ssm.group_count");
        hp.ssm_state_size  = get_u32(f, "nemochonk.ssm.state_size");
        hp.ssm_dt_rank     = get_u32(f, "nemochonk.ssm.time_step_rank");
        hp.ssm_inner_size  = get_u32(f, "nemochonk.ssm.inner_size");
        if (f.get("nemochonk.ssm.decay_min", hp.ssm_decay_min)) { hp.has_ssm_decay_min = true; }
        hp.hc_mult       = get_u32(f, "nemochonk.hyper_connection.count");
        hp.head_count_kv = get_arr_u32(f, "nemochonk.attention.head_count_kv", hp.n_layer_all);
        n_ff             = get_arr_u32(f, "nemochonk.feed_forward_length", hp.n_layer_all);
        hp.n_ff_exp      = get_arr_u32(f, "nemochonk.expert_feed_forward_length", hp.n_layer_all);
    }

    if (hp.n_embd == 0 || hp.n_layer == 0 || hp.n_head == 0 || hp.n_ctx_train == 0 || hp.hc_mult != 3 ||
        hp.head_dim == 0 || hp.value_dim != hp.head_dim ||
        hp.ssm_state_size != 128 || hp.ssm_group_count == 0 || hp.ssm_dt_rank != hp.ssm_group_count ||
        hp.ssm_inner_size != 64 * hp.ssm_group_count || hp.ssm_conv_kernel != 4 ||
        hp.idx_n_head == 0 || hp.idx_head_dim == 0 || hp.idx_top_k == 0 ||
        hp.n_expert == 0 || hp.n_expert_used == 0 || hp.n_expert_used > hp.n_expert || hp.moe_latent == 0 ||
        !std::isfinite(hp.rms_eps) || hp.rms_eps < 0.0f || !std::isfinite(hp.ln_eps) || hp.ln_eps < 0.0f ||
        hp.expert_weights_norm != true || hp.expert_gating_func != 2 || hp.n_expert_shared != 1 ||
        (hp.router_bias_space != "score" && hp.router_bias_space != "logit")) {
        throw error("unsupported NemoChonk configuration");
    }
    if (hp.n_ff_exp.empty()) { throw error("missing nemochonk.expert_feed_forward_length"); }

    hp.n_ff.assign(hp.n_layer_all, 0);
    for (uint32_t il = 0; il < hp.n_layer_all; ++il) {
        hp.n_ff[il] = n_ff[il];
        if (hp.head_count_kv[il] != 0 && hp.head_count_kv[il] != 1) {
            throw error("layer " + std::to_string(il) + " has unsupported KV head count " +
                        std::to_string(hp.head_count_kv[il]));
        }
    }
    uint32_t ffe = 0;
    for (uint32_t v : hp.n_ff_exp) {
        if (v) {
            if (!ffe) { ffe = v; }
            else if (v != ffe) { throw error("MoE layers disagree on expert width"); }
        }
    }
    hp.n_ff_exp_value = ffe;
    if (!ffe) { throw error("NemoChonk model has no MoE layers"); }
}

void load_sparse_and_ffn(const gguf_model_file & f, const hparams & hp, uint32_t il, bool is_mtp, layer_tensors & l) {
    const int64_t E  = hp.n_embd;
    const int64_t S  = hp.hc_mult;
    const int64_t H  = hp.n_head;
    const int64_t D  = hp.head_dim;
    const int64_t V  = hp.value_dim;
    const int64_t Id = hp.idx_head_dim;
    const int64_t Ih = hp.idx_n_head;
    const int64_t G  = hp.ssm_group_count;
    const int64_t K  = hp.ssm_state_size;
    const int64_t Vg = hp.ssm_inner_size;
    const int64_t R  = 3;
    const int64_t L  = hp.moe_latent;
    const std::string p = "blk." + std::to_string(il) + ".";

    l.is_mtp = is_mtp;
    l.mixer = hp.head_count_kv[il] == 0 ? mixer_kind::gdp : mixer_kind::sparse;
    l.ffn = hp.n_ff_exp[il] ? ffn_kind::moe : (hp.n_ff[il] ? ffn_kind::dense : ffn_kind::none);
    if (is_mtp && l.mixer != mixer_kind::sparse) {
        throw error("NemoChonk MTP layer " + std::to_string(il) + " must be sparse-MQA (head_count_kv == 1)");
    }

    l.attn_norm = &need_in(f, p + "attn_norm.weight", {E});
    check_float_vector(*l.attn_norm, "tensor");
    if (!is_mtp) {
        l.hc_attn_read = &need_in(f, p + "hc_attn_read.weight", {S});
        l.hc_attn_write = &need_in(f, p + "hc_attn_write.weight", {S});
        l.hc_attn_mix = &need_in(f, p + "hc_attn_mix.weight", {S, S});
        check_float_vector(*l.hc_attn_read, "tensor");
        check_float_vector(*l.hc_attn_write, "tensor");
        check_float_vector(*l.hc_attn_mix, "tensor");
    } else {
        l.nextn_enorm = &need_any(f, p + "nextn.enorm.weight", "mtp_norm_e.weight", {E});
        l.nextn_hnorm = &need_any(f, p + "nextn.hnorm.weight", "mtp_norm_h.weight", {E});
        l.nextn_eh_proj = &need_any(f, p + "nextn.eh_proj.weight", "mtp_linear.weight", {2 * E, E});
        l.nextn_norm = &need_any(f, p + "nextn.shared_head_norm.weight", "mtp_norm.weight", {E});
        check_float_vector(*l.nextn_enorm, "tensor");
        check_float_vector(*l.nextn_hnorm, "tensor");
        check_float_vector(*l.nextn_norm, "tensor");
    }

    if (l.mixer == mixer_kind::gdp) {
        const int64_t dk = G * K;
        const int64_t dv = Vg;
        l.wq = &need_in(f, p + "attn_q.weight", {E, dk});
        l.wk = &need_in(f, p + "attn_k.weight", {E, R * dk});
        l.wv = &need_in(f, p + "attn_v.weight", {E, R * dv});
        l.wo = &need_in(f, p + "attn_output.weight", {dv, E});
        l.wgate = &need_in(f, p + "attn_gate.weight", {E, dv});
        l.ssm_conv1d = &need_in(f, p + "ssm_conv1d.weight", {4, dk + R * (dk + dv)});
        l.ssm_alpha = &need_in(f, p + "ssm_alpha.weight", {E, G});
        l.ssm_beta = &need_in(f, p + "ssm_beta.weight", {E, G * R});
        l.ssm_a = &need_in(f, p + "ssm_a.weight", {G});
        l.ssm_dt = &need_in(f, p + "ssm_dt.bias", {G});
        l.ssm_norm = &need_in(f, p + "ssm_norm.weight", {dv});
        check_float_vector(*l.ssm_conv1d, "tensor");
        check_float_vector(*l.ssm_a, "tensor");
        check_float_vector(*l.ssm_dt, "tensor");
        check_float_vector(*l.ssm_norm, "tensor");
    } else {
        if (D != hp.value_dim) { throw error("NemoChonk attention key/value dims differ"); }
        l.wq = &need_in(f, p + "attn_q.weight", {E, H * D});
        l.wk = &need_in(f, p + "attn_k.weight", {E, D});
        l.wv = &need_in(f, p + "attn_v.weight", {E, V});
        l.wo = &need_in(f, p + "attn_output.weight", {H * V, E});
        l.idx_q_norm_w = &need_in(f, p + "indexer.q_norm.weight", {E});
        l.idx_q_norm_b = &need_in(f, p + "indexer.q_norm.bias", {E});
        l.idx_k_norm_w = &need_in(f, p + "indexer.k_norm.weight", {Id});
        l.idx_k_norm_b = &need_in(f, p + "indexer.k_norm.bias", {Id});
        l.idx_q_b = &need_in(f, p + "indexer.attn_q_b.weight", {E, Ih * Id});
        l.idx_k = &need_in(f, p + "indexer.attn_k.weight", {E, Id});
        l.idx_proj = &need_in(f, p + "indexer.proj.weight", {E, Ih});
        check_float_vector(*l.idx_q_norm_w, "tensor");
        check_float_vector(*l.idx_q_norm_b, "tensor");
        check_float_vector(*l.idx_k_norm_w, "tensor");
        check_float_vector(*l.idx_k_norm_b, "tensor");
    }

    if (l.ffn != ffn_kind::none) {
        l.ffn_norm = &need_in(f, p + "ffn_norm.weight", {E});
        check_float_vector(*l.ffn_norm, "tensor");
        if (!is_mtp) {
            l.hc_ffn_read = &need_in(f, p + "hc_ffn_read.weight", {S});
            l.hc_ffn_write = &need_in(f, p + "hc_ffn_write.weight", {S});
            l.hc_ffn_mix = &need_in(f, p + "hc_ffn_mix.weight", {S, S});
            check_float_vector(*l.hc_ffn_read, "tensor");
            check_float_vector(*l.hc_ffn_write, "tensor");
            check_float_vector(*l.hc_ffn_mix, "tensor");
        }
        if (l.ffn == ffn_kind::dense) {
            const int64_t F = hp.n_ff[il];
            l.ffn_up = &need_in(f, p + "ffn_up.weight", {E, F});
            l.ffn_down = &need_in(f, p + "ffn_down.weight", {F, E});
        } else {
            const int64_t F = hp.n_ff_exp[il];
            if (!is_mtp) {
                l.hc_moe_read = &need_in(f, p + "hc_moe_read.weight", {S});
                check_float_vector(*l.hc_moe_read, "tensor");
            }
            l.ffn_pre_exp_norm = &need_in(f, p + "ffn_pre_exp_norm.weight", {E});
            l.ffn_gate_inp = &need_in(f, p + "ffn_gate_inp.weight", {E, hp.n_expert});
            l.ffn_exp_probs_b = &need_in(f, p + "exp_probs_b.bias", {hp.n_expert});
            l.ffn_latent_down = &need_in(f, p + "ffn_latent_down.weight", {E, L});
            l.ffn_latent_up = &need_in(f, p + "ffn_latent_up.weight", {L, E});
            l.ffn_routed_norm = &need_in(f, p + "ffn_routed_norm.weight", {L});
            l.ffn_up_exps = &need_in(f, p + "ffn_up_exps.weight", {L, F, hp.n_expert});
            l.ffn_down_exps = &need_in(f, p + "ffn_down_exps.weight", {F, L, hp.n_expert});
            l.ffn_up_shexp = &need_in(f, p + "ffn_up_shexp.weight", {E, F});
            l.ffn_down_shexp = &need_in(f, p + "ffn_down_shexp.weight", {F, E});
            check_float_vector(*l.ffn_pre_exp_norm, "tensor");
            check_float_vector(*l.ffn_exp_probs_b, "tensor");
            check_float_vector(*l.ffn_routed_norm, "tensor");
        }
    }
}

void load_mistral_mtp(const gguf_model_file & f, const hparams & hp, layer_tensors & mtp_l) {
    const int64_t E  = hp.n_embd;
    const int64_t H  = hp.n_head;
    const int64_t D  = hp.head_dim;
    const int64_t V  = hp.value_dim;
    const int64_t Id = hp.idx_head_dim;
    const int64_t Ih = hp.idx_n_head;
    const int64_t L  = hp.moe_latent;
    const std::string mp = "mtp_layers.0.";
    mtp_l.is_mtp = true;
    mtp_l.mixer  = mixer_kind::sparse;
    mtp_l.ffn    = hp.n_ff_exp[hp.n_layer] ? ffn_kind::moe :
                   (hp.n_ff[hp.n_layer] ? ffn_kind::dense : ffn_kind::none);
    mtp_l.nextn_enorm   = &need_in(f, "mtp_norm_e.weight", {E});
    mtp_l.nextn_hnorm   = &need_in(f, "mtp_norm_h.weight", {E});
    mtp_l.nextn_eh_proj = &need_in(f, "mtp_linear.weight", {2 * E, E});
    mtp_l.nextn_norm    = &need_in(f, "mtp_norm.weight", {E});
    mtp_l.attn_norm     = &need_in(f, mp + "attention_norm.weight", {E});
    mtp_l.wq = &need_in(f, mp + "attention.wq.weight", {E, H * D});
    mtp_l.wk = &need_in(f, mp + "attention.wk.weight", {E, D});
    mtp_l.wv = &need_in(f, mp + "attention.wv.weight", {E, V});
    mtp_l.wo = &need_in(f, mp + "attention.wo.weight", {H * V, E});
    mtp_l.idx_q_norm_w = &need_in(f, mp + "attention.indexer.q_input_norm.weight", {E});
    mtp_l.idx_q_norm_b = &need_in(f, mp + "attention.indexer.q_input_norm.bias", {E});
    mtp_l.idx_k_norm_w = &need_in(f, mp + "attention.indexer.k_norm.weight", {Id});
    mtp_l.idx_k_norm_b = &need_in(f, mp + "attention.indexer.k_norm.bias", {Id});
    mtp_l.idx_q_b      = &need_in(f, mp + "attention.indexer.wq_b.weight", {E, Ih * Id});
    mtp_l.idx_k        = &need_in(f, mp + "attention.indexer.wk.weight", {E, Id});
    mtp_l.idx_proj     = &need_in(f, mp + "attention.indexer.weights_proj.weight", {E, Ih});
    if (mtp_l.ffn != ffn_kind::none) {
        mtp_l.ffn_norm = &need_in(f, mp + "ffn_norm.weight", {E});
        if (mtp_l.ffn == ffn_kind::dense) {
            const int64_t F = hp.n_ff[hp.n_layer];
            mtp_l.ffn_up   = &need_in(f, mp + "ffn.ffn.w1.weight", {E, F});
            mtp_l.ffn_down = &need_in(f, mp + "ffn.ffn.w2.weight", {F, E});
        } else {
            const int64_t F = hp.n_ff_exp[hp.n_layer];
            mtp_l.ffn_pre_exp_norm = &need_in(f, mp + "shortcut_moe_pre_norm.weight", {E});
            mtp_l.ffn_gate_inp     = &need_in(f, mp + "gate.weight", {E, hp.n_expert});
            mtp_l.ffn_exp_probs_b  = &need_in(f, mp + "router_biases", {hp.n_expert});
            mtp_l.ffn_latent_down  = &need_in(f, mp + "routed_expert_down_proj.weight", {E, L});
            mtp_l.ffn_latent_up    = &need_in(f, mp + "routed_expert_up_proj.weight", {L, E});
            mtp_l.ffn_routed_norm  = &need_in(f, mp + "routed_expert_norm.weight", {L});
            mtp_l.ffn_up_exps      = &need_in(f, mp + "experts.w1.weight", {L, F, hp.n_expert});
            mtp_l.ffn_down_exps    = &need_in(f, mp + "experts.w2.weight", {F, L, hp.n_expert});
            mtp_l.ffn_up_shexp     = &need_in(f, mp + "shared_experts.w1.weight", {E, F});
            mtp_l.ffn_down_shexp   = &need_in(f, mp + "shared_experts.w2.weight", {F, E});
        }
    }
}

bool has_mtp_probe(const gguf_model_file & f, uint32_t il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    return f.tensor(p + "nextn.eh_proj.weight") != nullptr || f.tensor("mtp_linear.weight") != nullptr;
}

bool same_tensor_bytes(const gguf_tensor * a, const gguf_tensor * b) {
    if (a == nullptr || b == nullptr) {
        return false;
    }
    if (a == b) {
        return true;
    }
    if (a->type != b->type || a->nbytes != b->nbytes) {
        return false;
    }
    for (uint32_t d = 0; d < 4; ++d) {
        if (a->ne[d] != b->ne[d]) {
            return false;
        }
    }
    if (a->nbytes == 0) {
        return true;
    }
    if (a->data == nullptr || b->data == nullptr) {
        return false;
    }
    return std::memcmp(a->data, b->data, (size_t) a->nbytes) == 0;
}

std::unique_ptr<gguf_model_file> open_mtp_file(const std::string & mpath, const gguf_model_file & f,
                                               const hparams & hp, hparams & mhp) {
    std::unique_ptr<gguf_model_file> mf = gguf_model_file::open(mpath);
    read_hparams(*mf, mpath, mhp);
    if (mhp.n_nextn == 0) {
        throw error(mpath + ": not an MTP-only file: it declares no MTP block (no nextn_predict_layers)");
    }
    if (mf->tensor("blk.0.attn_norm.weight") != nullptr || mf->tensor("layers.0.attention_norm.weight") != nullptr) {
        throw error(mpath + ": not an MTP-only file: it carries trunk layers");
    }
    if (!has_mtp_probe(*mf, mhp.n_layer)) {
        throw error(mpath + ": not an MTP-only file: missing blk." + std::to_string(mhp.n_layer) +
                    ".nextn.eh_proj.weight");
    }
    auto differ = [&](const std::string & what, const std::string & mine, const std::string & theirs) {
        throw error(mpath + ": the MTP file does not match the model: its " + what + " is " + theirs +
                    ", the model's is " + mine);
    };
    auto same_u = [&](const char * k, uint64_t mine, uint64_t theirs) {
        if (mine != theirs) { differ(k, std::to_string(mine), std::to_string(theirs)); }
    };
    same_u("block_count (trunk)", hp.n_layer, mhp.n_layer);
    same_u("vocab_size", hp.n_vocab, mhp.n_vocab);
    same_u("embedding_length", hp.n_embd, mhp.n_embd);
    same_u("attention.head_count", hp.n_head, mhp.n_head);
    same_u("attention.key_length", hp.head_dim, mhp.head_dim);
    same_u("attention.value_length", hp.value_dim, mhp.value_dim);
    same_u("expert_count", hp.n_expert, mhp.n_expert);
    same_u("expert_used_count", hp.n_expert_used, mhp.n_expert_used);
    same_u("moe_latent_size", hp.moe_latent, mhp.moe_latent);
    same_u("expert_feed_forward_length", hp.n_ff_exp_value, mhp.n_ff_exp_value);
    same_u("attention.indexer.head_count", hp.idx_n_head, mhp.idx_n_head);
    same_u("attention.indexer.key_length", hp.idx_head_dim, mhp.idx_head_dim);
    same_u("attention.indexer.top_k", hp.idx_top_k, mhp.idx_top_k);
    if (hp.router_bias_space != mhp.router_bias_space) {
        differ("router_bias_space", hp.router_bias_space, mhp.router_bias_space);
    }
    const gguf_kv * tk_m = f.kv("tokenizer.ggml.tokens");
    const gguf_kv * tk_d = mf->kv("tokenizer.ggml.tokens");
    if (tk_m && tk_d && tk_m->strs != tk_d->strs) {
        throw error(mpath + ": the MTP file does not match the model: its token list differs");
    }
    return mf;
}

}  // namespace

wmat wmat_of(const gguf_tensor & t, int64_t expert) {
    if (t.n_dims < 2) { throw error("tensor " + t.name + " is not a matrix"); }
    if (t.nbytes > 0 && t.data == nullptr) {
        throw error("tensor " + t.name + " file mapping has been released");
    }
    wmat w;
    w.type = t.type;
    w.n_in = t.ne[0];
    w.n_out = t.ne[1];
    w.rb = row_bytes(t.type, t.ne[0]);
    w.expert_stride = w.rb * (uint64_t) t.ne[1];
    if (expert < 0 || expert >= (t.ne[2] ? t.ne[2] : 1) * (t.ne[3] ? t.ne[3] : 1)) {
        throw error("expert " + std::to_string(expert) + " is outside tensor " + t.name);
    }
    w.data = t.data + (uint64_t) expert * w.expert_stride;
    if (t.n_dims > 3 && t.ne[3] > 1) {
        throw error("tensor " + t.name + " has more than three dimensions");
    }
    return w;
}

std::vector<float> tensor_f32(const gguf_tensor & t) {
    const int64_t n = t.nelements();
    if (n < 0 || (uint64_t) n > std::numeric_limits<size_t>::max() / sizeof(float)) {
        throw error("tensor " + t.name + " is too large to decode to FP32");
    }
    std::vector<float> out((size_t) n);
    if (n == 0) { return out; }
    if (t.data == nullptr) {
        throw error("tensor " + t.name + " file mapping has been released");
    }
    dequantize_row(t.type, t.data, out.data(), n);
    return out;
}

model::~model() {
    if (unmap_bg_thread_.joinable()) { unmap_bg_thread_.join(); }
}

void model::release_file_mappings() {
    if (unmap_bg_thread_.joinable()) { unmap_bg_thread_.join(); }
    if (file_) { file_->unmap_files(); }
    if (mtp_file_) { mtp_file_->unmap_files(); }
}

void model::release_file_mappings_background(uint64_t piece, std::function<void()> done) {
    if (unmap_bg_thread_.joinable()) { unmap_bg_thread_.join(); }
    unmap_bg_thread_ = gguf_model_file::unmap_files_background({file_.get(), mtp_file_.get()}, piece, std::move(done));
}

bool model::has_file_mappings() const {
    return (file_ && file_->is_mapped()) || (mtp_file_ && mtp_file_->is_mapped());
}

std::unique_ptr<model> model::load(const std::string & path, const model_load_options & opt) {
    std::unique_ptr<model> m(new model());
    m->file_ = gguf_model_file::open(std::vector<std::string>{path});
    gguf_model_file & f = *m->file_;
    m->data_bytes_ = f.data_bytes();
    for (size_t i = 0; i < f.n_parts(); ++i) { m->files_.push_back(f.part_path(i)); }

    hparams & hp = m->hp;
    read_hparams(f, path, hp);

    if (hp.n_nextn > 0 && f.tensor("blk.0.attn_norm.weight") == nullptr &&
        f.tensor("layers.0.attention_norm.weight") == nullptr && has_mtp_probe(f, hp.n_layer)) {
        throw error(path + ": this file holds only the MTP block (load the trunk GGUF with --mtp)");
    }

    const int64_t E = hp.n_embd;
    const int64_t S = hp.hc_mult;
    const bool mistral = is_mistral_tensor_layout(f);

    auto add_synth = [&](const std::string & name, uint32_t type, const std::vector<int64_t> & ne,
                         std::vector<uint8_t> buf) -> const gguf_tensor * {
        auto t = std::make_unique<gguf_tensor>();
        t->name   = name;
        t->n_dims = (uint32_t) ne.size();
        for (size_t i = 0; i < ne.size() && i < 4; ++i) { t->ne[i] = ne[i]; }
        t->type   = type;
        t->nbytes = (uint64_t) buf.size();
        m->synth_bufs_.push_back(std::move(buf));
        t->data = m->synth_bufs_.back().data();
        const gguf_tensor * ptr = t.get();
        m->synth_tensors_.push_back(std::move(t));
        return ptr;
    };
    auto add_synth_f32 = [&](const std::string & name, const std::vector<int64_t> & ne,
                             const std::vector<float> & vals) -> const gguf_tensor * {
        std::vector<uint8_t> buf(vals.size() * sizeof(float));
        if (!vals.empty()) { std::memcpy(buf.data(), vals.data(), buf.size()); }
        return add_synth(name, T_F32, ne, std::move(buf));
    };
    auto synth_sigmoid = [&](const std::string & name, const gguf_tensor & src, double scale) -> const gguf_tensor * {
        std::vector<float> v = tensor_f32(src);
        for (float & x : v) { x = (float) (scale / (1.0 + std::exp(-(double) x))); }
        return add_synth_f32(name, {(int64_t) v.size()}, v);
    };
    auto synth_hc_mix = [&](const std::string & name, const gguf_tensor & src, double max_forget) -> const gguf_tensor * {
        const std::vector<float> v = tensor_f32(src);
        std::vector<float> mat((size_t) (S * S), 0.0f);
        for (int64_t s = 0; s < S; ++s) {
            const double retf = 1.0 - max_forget / (1.0 + std::exp((double) v[(size_t) s]));
            mat[(size_t) (s * S + s)] = (float) retf;
        }
        return add_synth_f32(name, {S, S}, mat);
    };
    auto synth_ssm_a = [&](const std::string & name, const gguf_tensor & src) -> const gguf_tensor * {
        std::vector<float> v = tensor_f32(src);
        for (float & x : v) { x = (float) (-std::exp((double) x)); }
        return add_synth_f32(name, {(int64_t) v.size()}, v);
    };
    auto synth_reorder_rows = [&](const std::string & name, const gguf_tensor & src,
                                  int64_t heads, int64_t hh) -> const gguf_tensor * {
        const int64_t n_in  = src.ne[0];
        const int64_t n_out = src.ne[1];
        if (n_out % (heads * hh) != 0) { throw error("cannot reorder rows of " + src.name); }
        const int64_t sub = n_out / (heads * hh);
        const uint64_t rb = row_bytes(src.type, n_in);
        std::vector<uint8_t> buf((size_t) ((uint64_t) n_out * rb));
        for (int64_t r = 0; r < hh; ++r) {
            for (int64_t h = 0; h < heads; ++h) {
                for (int64_t d = 0; d < sub; ++d) {
                    const int64_t src_row = (h * hh + r) * sub + d;
                    const int64_t dst_row = (r * heads + h) * sub + d;
                    std::memcpy(buf.data() + (uint64_t) dst_row * rb,
                                src.data + (uint64_t) src_row * rb, (size_t) rb);
                }
            }
        }
        return add_synth(name, src.type, {n_in, n_out}, std::move(buf));
    };
    auto synth_conv1d = [&](const std::string & name, const gguf_tensor & qt, const gguf_tensor & kt,
                            const gguf_tensor & vt, int64_t heads, int64_t hh) -> const gguf_tensor * {
        const std::vector<float> q = tensor_f32(qt);
        const std::vector<float> k = tensor_f32(kt);
        const std::vector<float> v = tensor_f32(vt);
        const int64_t k_rows = kt.ne[1], v_rows = vt.ne[1], q_rows = qt.ne[1];
        const int64_t k_sub = k_rows / (heads * hh), v_sub = v_rows / (heads * hh);
        std::vector<float> out((size_t) ((q_rows + k_rows + v_rows) * 4));
        std::memcpy(out.data(), q.data(), q.size() * sizeof(float));
        float * kd = out.data() + q_rows * 4;
        for (int64_t r = 0; r < hh; ++r) {
            for (int64_t h = 0; h < heads; ++h) {
                for (int64_t d = 0; d < k_sub; ++d) {
                    const int64_t sr = (h * hh + r) * k_sub + d;
                    const int64_t dr = (r * heads + h) * k_sub + d;
                    std::memcpy(kd + dr * 4, k.data() + sr * 4, 4 * sizeof(float));
                }
            }
        }
        float * vd = kd + k_rows * 4;
        for (int64_t r = 0; r < hh; ++r) {
            for (int64_t h = 0; h < heads; ++h) {
                for (int64_t d = 0; d < v_sub; ++d) {
                    const int64_t sr = (h * hh + r) * v_sub + d;
                    const int64_t dr = (r * heads + h) * v_sub + d;
                    std::memcpy(vd + dr * 4, v.data() + sr * 4, 4 * sizeof(float));
                }
            }
        }
        return add_synth_f32(name, {4, q_rows + k_rows + v_rows}, out);
    };

    if (!mistral) {
        m->token_embd = &need_in(f, "token_embd.weight", {E, hp.n_vocab});
        {
            // The GPU backends look rows up in Q8_0, Q6_K, BF16 or F32 only: another type (Q3_K in community
            // Q3_K_M GGUFs) is decoded once and stored as Q8_0 (1.06 bytes a value, small enough for VRAM).
            const uint32_t te = m->token_embd->type;
            if (opt.gpu_types && te != T_Q8_0 && te != T_Q6_K && te != T_BF16 && te != T_F32 && quant_can_dequantize(te) && E % 32 == 0) {
                const gguf_tensor & src = *m->token_embd;
                const uint64_t rb = row_bytes(te, E);
                const uint64_t qb = row_bytes(T_Q8_0, E);
                std::vector<uint8_t> buf((size_t) qb * (size_t) hp.n_vocab);
                std::vector<float> row((size_t) E);
                for (int64_t r = 0; r < (int64_t) hp.n_vocab; ++r) {
                    dequantize_row(te, src.data + (uint64_t) r * rb, row.data(), E);
                    quantize_row(T_Q8_0, row.data(), buf.data() + (uint64_t) r * qb, E);
                }
                m->token_embd = add_synth("token_embd.weight", T_Q8_0, {E, (int64_t) hp.n_vocab}, std::move(buf));
            }
        }
        m->output = &need_in(f, "output.weight", {E, hp.n_vocab});
        m->output_norm = &need_in(f, "output_norm.weight", {E});
        m->hc_head_read = &need_in(f, "hc_head_read.weight", {S});
        check_float_vector(*m->output_norm, "tensor");
        check_float_vector(*m->hc_head_read, "tensor");

        m->mtp_token_embd = m->token_embd;
        m->mtp_output = m->output;

        m->layers.resize(hp.n_layer);
        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            load_sparse_and_ffn(f, hp, il, /*is_mtp=*/false, m->layers[il]);
        }
    } else {
        std::string pat;
        if (!f.get("nemochonk.hybrid_layer_pattern", pat) && !f.get("nemochonk.params.hybrid_layer_pattern", pat)) {
            throw error(path + ": missing nemochonk.hybrid_layer_pattern");
        }
        const auto blocks = parse_hybrid_pattern(pat);
        const double max_forget = (double) get_f32(f, "nemochonk.params.residual.wide_residual.retention.max_forget",
                                                   0.1f, false);
        const int64_t H  = hp.n_head;
        const int64_t D  = hp.head_dim;
        const int64_t V  = hp.value_dim;
        const int64_t Id = hp.idx_head_dim;
        const int64_t Ih = hp.idx_n_head;
        const int64_t G  = hp.ssm_group_count;
        const int64_t K  = hp.ssm_state_size;
        const int64_t Vg = hp.ssm_inner_size;
        const int64_t R  = 3;
        const int64_t L  = hp.moe_latent;

        m->token_embd = &need_in(f, "tok_embeddings.weight", {E, hp.n_vocab});
        m->output = &need_in(f, "output.weight", {E, hp.n_vocab});
        m->output_norm = &need_in(f, "norm.weight", {E});
        const gguf_tensor * head_rl = &need_in(f, "wide_residual_readout.read_logit", {S});
        m->hc_head_read = synth_sigmoid("hc_head_read.weight", *head_rl, 1.0);
        check_float_vector(*m->output_norm, "tensor");

        m->mtp_token_embd = m->token_embd;
        m->mtp_output = m->output;

        m->layers.resize(hp.n_layer);
        for (uint32_t bi = 0; bi < hp.n_layer; ++bi) {
            layer_tensors & l = m->layers[bi];
            const mistral_block_map & bm = blocks[bi];
            const std::string mp = "layers." + std::to_string(bm.mix_sub) + ".";
            const std::string bp = "blk." + std::to_string(bi) + ".";
            l.is_mtp = false;
            l.mixer  = (bm.mixer == 'M') ? mixer_kind::gdp : mixer_kind::sparse;
            l.ffn    = (bm.ffn == 'E') ? ffn_kind::moe : (bm.ffn == '-' ? ffn_kind::dense : ffn_kind::none);

            l.attn_norm = &need_in(f, mp + "attention_norm.weight", {E});
            check_float_vector(*l.attn_norm, "tensor");
            l.hc_attn_read  = synth_sigmoid(bp + "hc_attn_read.weight",
                                            need_in(f, mp + "attention_connection.reader.read_logit", {S}), 1.0);
            l.hc_attn_write = synth_sigmoid(bp + "hc_attn_write.weight",
                                            need_in(f, mp + "attention_connection.writer.write_logit", {S}), 2.0);
            l.hc_attn_mix   = synth_hc_mix(bp + "hc_attn_mix.weight",
                                           need_in(f, mp + "attention_connection.writer.discount.retention_logit", {S}),
                                           max_forget);

            if (l.mixer == mixer_kind::gdp) {
                const int64_t dk = G * K;
                const int64_t dv = Vg;
                l.wq    = &need_in(f, mp + "attention.wq.weight", {E, dk});
                l.wk    = synth_reorder_rows(bp + "attn_k.weight", need_in(f, mp + "attention.wk.weight", {E, R * dk}), G, R);
                l.wv    = synth_reorder_rows(bp + "attn_v.weight", need_in(f, mp + "attention.wv.weight", {E, R * dv}), G, R);
                l.wo    = &need_in(f, mp + "attention.wo.weight", {dv, E});
                l.wgate = &need_in(f, mp + "attention.wo_gate.weight", {E, dv});
                l.ssm_conv1d = synth_conv1d(bp + "ssm_conv1d.weight",
                                            need_in(f, mp + "attention.q_conv1d.weight", {4, dk}),
                                            need_in(f, mp + "attention.k_conv1d.weight", {4, R * dk}),
                                            need_in(f, mp + "attention.v_conv1d.weight", {4, R * dv}), G, R);
                l.ssm_alpha = &need_in(f, mp + "attention.w_decay.weight", {E, G});
                l.ssm_beta  = synth_reorder_rows(bp + "ssm_beta.weight",
                                                 need_in(f, mp + "attention.w_beta.weight", {E, G * R}), G, R);
                l.ssm_a     = synth_ssm_a(bp + "ssm_a.weight", need_in(f, mp + "attention.decay.A_log", {G}));
                l.ssm_dt    = &need_in(f, mp + "attention.decay.dt_bias", {G});
                l.ssm_norm  = &need_in(f, mp + "attention.o_norm.weight", {dv});
                check_float_vector(*l.ssm_dt, "tensor");
                check_float_vector(*l.ssm_norm, "tensor");
            } else {
                l.wq = &need_in(f, mp + "attention.wq.weight", {E, H * D});
                l.wk = &need_in(f, mp + "attention.wk.weight", {E, D});
                l.wv = &need_in(f, mp + "attention.wv.weight", {E, V});
                l.wo = &need_in(f, mp + "attention.wo.weight", {H * V, E});
                l.idx_q_norm_w = &need_in(f, mp + "attention.indexer.q_input_norm.weight", {E});
                l.idx_q_norm_b = &need_in(f, mp + "attention.indexer.q_input_norm.bias", {E});
                l.idx_k_norm_w = &need_in(f, mp + "attention.indexer.k_norm.weight", {Id});
                l.idx_k_norm_b = &need_in(f, mp + "attention.indexer.k_norm.bias", {Id});
                l.idx_q_b      = &need_in(f, mp + "attention.indexer.wq_b.weight", {E, Ih * Id});
                l.idx_k        = &need_in(f, mp + "attention.indexer.wk.weight", {E, Id});
                l.idx_proj     = &need_in(f, mp + "attention.indexer.weights_proj.weight", {E, Ih});
            }

            if (l.ffn != ffn_kind::none) {
                const std::string fp = "layers." + std::to_string(bm.ffn_sub) + ".";
                l.ffn_norm = &need_in(f, fp + "ffn_norm.weight", {E});
                l.hc_ffn_read  = synth_sigmoid(bp + "hc_ffn_read.weight",
                                               need_in(f, fp + "ffn_connection.reader.read_logit", {S}), 1.0);
                l.hc_ffn_write = synth_sigmoid(bp + "hc_ffn_write.weight",
                                               need_in(f, fp + "ffn_connection.writer.write_logit", {S}), 2.0);
                l.hc_ffn_mix   = synth_hc_mix(bp + "hc_ffn_mix.weight",
                                              need_in(f, fp + "ffn_connection.writer.discount.retention_logit", {S}),
                                              max_forget);
                if (l.ffn == ffn_kind::dense) {
                    const int64_t F = hp.n_ff[bi];
                    l.ffn_up   = &need_in(f, fp + "ffn.ffn.w1.weight", {E, F});
                    l.ffn_down = &need_in(f, fp + "ffn.ffn.w2.weight", {F, E});
                } else {
                    const int64_t F = hp.n_ff_exp[bi];
                    l.hc_moe_read     = synth_sigmoid(bp + "hc_moe_read.weight",
                                                      need_in(f, fp + "shortcut_moe_reader.read_logit", {S}), 1.0);
                    l.ffn_pre_exp_norm = &need_in(f, fp + "shortcut_moe_pre_norm.weight", {E});
                    l.ffn_gate_inp    = &need_in(f, fp + "gate.weight", {E, hp.n_expert});
                    l.ffn_exp_probs_b = &need_in(f, fp + "router_biases", {hp.n_expert});
                    l.ffn_latent_down = &need_in(f, fp + "routed_expert_down_proj.weight", {E, L});
                    l.ffn_latent_up   = &need_in(f, fp + "routed_expert_up_proj.weight", {L, E});
                    l.ffn_routed_norm = &need_in(f, fp + "routed_expert_norm.weight", {L});
                    l.ffn_up_exps     = &need_in(f, fp + "experts.w1.weight", {L, F, hp.n_expert});
                    l.ffn_down_exps   = &need_in(f, fp + "experts.w2.weight", {F, L, hp.n_expert});
                    l.ffn_up_shexp    = &need_in(f, fp + "shared_experts.w1.weight", {E, F});
                    l.ffn_down_shexp  = &need_in(f, fp + "shared_experts.w2.weight", {F, E});
                }
            }
        }
    }

    bool own_mtp = false;
    std::string own_why;
    if (hp.n_nextn > 0) {
        if (has_mtp_probe(f, hp.n_layer)) {
            own_mtp = true;
            if (hp.n_nextn != 1) {
                own_why = "model declares " + std::to_string(hp.n_nextn) + " MTP blocks (only 1 is supported)";
            } else if (f.tensor("mtp_layers.0.attention_norm.weight") != nullptr) {
                layer_tensors mtp_l;
                load_mistral_mtp(f, hp, mtp_l);
                m->layers.push_back(mtp_l);
            } else {
                layer_tensors mtp_l;
                load_sparse_and_ffn(f, hp, hp.n_layer, /*is_mtp=*/true, mtp_l);
                m->layers.push_back(mtp_l);
            }
        } else {
            own_why = "model declares nextn_predict_layers=" + std::to_string(hp.n_nextn) + " but has no MTP tensors";
        }
    } else {
        own_why = "model has no MTP block";
    }

    std::string mtp_path = opt.mtp_path;
    std::string mtp_how;
    std::string why_off;
    if (mtp_path.empty() && !own_mtp && opt.discover) {
        namespace fs = std::filesystem;
        std::error_code ec;
        const fs::path p_fs = fs::u8path(path);
        const fs::path dir = p_fs.parent_path().empty() ? fs::path(".") : p_fs.parent_path();
        std::string stem = p_fs.stem().u8string();
        {
            // strip -00001-of-00002 suffix if split
            const size_t pos = stem.rfind("-00001-of-");
            if (pos != std::string::npos) { stem.resize(pos); }
        }
        std::vector<std::string> cands;
        for (const auto & ent : fs::directory_iterator(dir, ec)) {
            if (!ent.is_regular_file(ec)) { continue; }
            const std::string n = ent.path().filename().u8string();
            if (starts_with(n, "mtp-") && ends_with(n, ".gguf")) { cands.push_back(n); }
        }
        std::sort(cands.begin(), cands.end());
        const std::string exact = "mtp-" + stem + ".gguf";
        if (std::find(cands.begin(), cands.end(), exact) != cands.end()) {
            mtp_path = (dir / fs::u8path(exact)).u8string();
            mtp_how = "found beside the model";
        } else if (!cands.empty()) {
            std::vector<std::string> ok;
            for (const std::string & n : cands) {
                try {
                    hparams chp;
                    const std::string cp = (dir / fs::u8path(n)).u8string();
                    auto mf = open_mtp_file(cp, f, hp, chp);
                    if (chp.n_nextn == 1) { ok.push_back(n); }
                } catch (const error &) {
                }
            }
            if (!ok.empty()) {
                mtp_path = (dir / fs::u8path(ok[0])).u8string();
                mtp_how = "found beside the model";
            } else {
                why_off = "; none of the " + std::to_string(cands.size()) + " mtp-*.gguf beside it matches";
            }
        }
    }

    std::string why;
    if (!mtp_path.empty()) {
        hparams mhp;
        std::unique_ptr<gguf_model_file> mf = open_mtp_file(mtp_path, f, hp, mhp);
        const std::string where = mtp_path + (mtp_how.empty() ? "" : " (" + mtp_how + ")");
        if (mhp.n_nextn != 1) {
            why = "MTP file " + where + " has " + std::to_string(mhp.n_nextn) + " MTP blocks (only 1 is supported)";
        } else {
            layer_tensors mtp_l;
            if (mf->tensor("mtp_layers.0.attention_norm.weight") != nullptr) {
                load_mistral_mtp(*mf, mhp, mtp_l);
            } else {
                load_sparse_and_ffn(*mf, mhp, mhp.n_layer, /*is_mtp=*/true, mtp_l);
            }
            const gguf_tensor * te = opt_in(*mf, "token_embd.weight", {E, hp.n_vocab});
            if (!te) { te = opt_in(*mf, "tok_embeddings.weight", {E, hp.n_vocab}); }
            if (te) {
                m->mtp_token_embd = same_tensor_bytes(te, m->token_embd) ? m->token_embd : te;
            }
            if (const gguf_tensor * to = opt_in(*mf, "output.weight", {E, hp.n_vocab})) {
                m->mtp_output = same_tensor_bytes(to, m->output) ? m->output : to;
            }
            hp.n_nextn = 1;
            hp.n_layer_all = hp.n_layer + 1;
            hp.head_count_kv.resize(hp.n_layer_all);
            hp.head_count_kv[hp.n_layer] = mhp.head_count_kv[mhp.n_layer];
            hp.n_ff.resize(hp.n_layer_all);
            hp.n_ff[hp.n_layer] = mhp.n_ff[mhp.n_layer];
            hp.n_ff_exp.resize(hp.n_layer_all);
            hp.n_ff_exp[hp.n_layer] = mhp.n_ff_exp[mhp.n_layer];
            m->layers.resize(hp.n_layer + 1);
            m->layers[hp.n_layer] = mtp_l;
            m->data_bytes_ += mf->data_bytes();
            for (size_t i = 0; i < mf->n_parts(); ++i) { m->files_.push_back(mf->part_path(i)); }
            m->mtp_file_ = std::move(mf);
            m->mtp_note_ = "MTP block from " + where;
        }
    } else if (!own_mtp || hp.n_nextn != 1) {
        why = own_why + why_off;
    } else {
        m->mtp_note_ = "MTP block built into model";
    }

    // Dense matrices in a type the GPU backends' products do not take (Q5_K, Q5_0/1, Q4_0/1, as in community
    // K-quant GGUFs) become Q8_0 copies (nearly lossless: 8-bit values per 32, from 4- or 5-bit ones)
    {
        auto needs_q8 = [](uint32_t t) {
            return t == T_Q5_K || t == T_Q5_0 || t == T_Q5_1 || t == T_Q4_0 || t == T_Q4_1;
        };
        auto to_q8 = [&](const gguf_tensor *& tp) {
            if (!opt.gpu_types || !tp || !needs_q8(tp->type) || tp->ne[2] != 1 || tp->ne[0] % 32 != 0) {
                return;
            }
            const gguf_tensor & src = *tp;
            const int64_t n = src.ne[0], rows = src.ne[1];
            const uint64_t rb = row_bytes(src.type, n), qb = row_bytes(T_Q8_0, n);
            std::vector<uint8_t> buf((size_t) (qb * (uint64_t) rows));
            std::vector<float> row((size_t) n);
            for (int64_t r = 0; r < rows; ++r) {
                dequantize_row(src.type, src.data + (uint64_t) r * rb, row.data(), n);
                quantize_row(T_Q8_0, row.data(), buf.data() + (uint64_t) r * qb, n);
            }
            tp = add_synth(src.name, T_Q8_0, {n, rows}, std::move(buf));
        };
        for (layer_tensors & l : m->layers) {
            for (const gguf_tensor ** f : {&l.wq, &l.wk, &l.wv, &l.wo, &l.wgate, &l.ssm_alpha, &l.ssm_beta, &l.idx_q_b,
                                           &l.idx_k, &l.idx_proj, &l.ffn_up, &l.ffn_down, &l.ffn_latent_down,
                                           &l.ffn_latent_up, &l.ffn_up_shexp, &l.ffn_down_shexp, &l.nextn_eh_proj}) {
                to_q8(*f);
            }
        }
        to_q8(m->output);
    }

    m->mtp_ok_ = why.empty();
    if (!m->mtp_ok_) {
        m->mtp_note_ = why;
        if (opt.require_mtp) {
            throw error(path + ": MTP drafting was requested, but " + why);
        }
    }
    return m;
}

}  // namespace nc
