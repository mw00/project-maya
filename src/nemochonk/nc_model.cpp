// Project Maya - nemochonk
#include "nc_model.h"

#include "nc_quant.h"

#include <algorithm>
#include <cinttypes>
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
    hp.n_layer_all   = get_u32(f, "nemochonk.block_count");
    hp.n_nextn       = get_u32(f, "nemochonk.nextn_predict_layers", 0, false);
    if (hp.n_nextn > hp.n_layer_all || hp.n_layer_all == hp.n_nextn) {
        throw error(path + ": invalid block_count / nextn_predict_layers");
    }
    hp.n_layer       = hp.n_layer_all - hp.n_nextn;
    hp.rms_eps       = get_f32(f, "nemochonk.attention.layer_norm_rms_epsilon");
    hp.ln_eps        = get_f32(f, "nemochonk.attention.layer_norm_epsilon", 1e-6f, true);
    hp.n_head        = get_u32(f, "nemochonk.attention.head_count");
    hp.head_dim      = get_u32(f, "nemochonk.attention.key_length");
    hp.value_dim     = get_u32(f, "nemochonk.attention.value_length", hp.head_dim, false);
    hp.n_expert      = get_u32(f, "nemochonk.expert_count");
    hp.n_expert_used = get_u32(f, "nemochonk.expert_used_count");
    hp.n_expert_shared = get_u32(f, "nemochonk.expert_shared_count", 0, false);
    hp.expert_weights_scale = get_f32(f, "nemochonk.expert_weights_scale", 1.0f, false);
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
    std::vector<uint32_t> n_ff = get_arr_u32(f, "nemochonk.feed_forward_length", hp.n_layer_all);
    hp.n_ff_exp      = get_arr_u32(f, "nemochonk.expert_feed_forward_length", hp.n_layer_all);

    if (hp.n_embd == 0 || hp.n_layer == 0 || hp.hc_mult != 3 || hp.head_dim == 0 || hp.value_dim != hp.head_dim ||
        hp.ssm_state_size != 128 || hp.ssm_group_count == 0 || hp.ssm_dt_rank != hp.ssm_group_count ||
        hp.ssm_inner_size != 64 * hp.ssm_group_count || hp.ssm_conv_kernel != 4 ||
        hp.idx_n_head == 0 || hp.idx_head_dim == 0 || hp.idx_top_k == 0 ||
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

bool has_mtp_probe(const gguf_model_file & f, uint32_t il) {
    const std::string p = "blk." + std::to_string(il) + ".";
    return f.tensor(p + "nextn.eh_proj.weight") != nullptr || f.tensor("mtp_linear.weight") != nullptr;
}

std::unique_ptr<gguf_model_file> open_mtp_file(const std::string & mpath, const gguf_model_file & f,
                                               const hparams & hp, hparams & mhp) {
    std::unique_ptr<gguf_model_file> mf = gguf_model_file::open(mpath);
    read_hparams(*mf, mpath, mhp);
    if (mhp.n_nextn == 0) {
        throw error(mpath + ": not an MTP-only file: it declares no MTP block (no nextn_predict_layers)");
    }
    if (mf->tensor("blk.0.attn_norm.weight") != nullptr) {
        throw error(mpath + ": not an MTP-only file: it carries trunk layers (blk.0.attn_norm.weight)");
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
    dequantize_row(t.type, t.data, out.data(), n);
    return out;
}

std::unique_ptr<model> model::load(const std::string & path, const model_load_options & opt) {
    std::unique_ptr<model> m(new model());
    m->file_ = gguf_model_file::open(std::vector<std::string>{path});
    gguf_model_file & f = *m->file_;
    m->data_bytes_ = f.data_bytes();
    for (size_t i = 0; i < f.n_parts(); ++i) { m->files_.push_back(f.part_path(i)); }

    hparams & hp = m->hp;
    read_hparams(f, path, hp);

    if (hp.n_nextn > 0 && f.tensor("blk.0.attn_norm.weight") == nullptr && has_mtp_probe(f, hp.n_layer)) {
        throw error(path + ": this file holds only the MTP block (load the trunk GGUF with --mtp)");
    }

    const int64_t E = hp.n_embd;
    const int64_t S = hp.hc_mult;

    m->token_embd = &need_in(f, "token_embd.weight", {E, hp.n_vocab});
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

    bool own_mtp = false;
    std::string own_why;
    if (hp.n_nextn > 0) {
        if (has_mtp_probe(f, hp.n_layer)) {
            own_mtp = true;
            if (hp.n_nextn != 1) {
                own_why = "model declares " + std::to_string(hp.n_nextn) + " MTP blocks (only 1 is supported)";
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
            load_sparse_and_ffn(*mf, mhp, mhp.n_layer, /*is_mtp=*/true, mtp_l);
            if (const gguf_tensor * te = opt_in(*mf, "token_embd.weight", {E, hp.n_vocab})) {
                m->mtp_token_embd = te;
            }
            if (const gguf_tensor * to = opt_in(*mf, "output.weight", {E, hp.n_vocab})) {
                m->mtp_output = to;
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
