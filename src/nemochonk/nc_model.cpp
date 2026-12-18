// Project Maya - nemochonk
//
// The NemoChonk loader (nc_model.h). The checks are the specification's (load_arch_hparams of
// src/models/nemochonk.cpp, PR #35028); a file that breaks one is refused with the reason.

#include "nc_model.h"

#include <cstdarg>
#include <cstdio>
#include <set>
#include <sstream>

namespace nc {
namespace {

using q4::error;

std::string fmt(const char * f, ...) {
    char    buf[512];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return buf;
}

std::string blk(uint32_t il, const char * n) { return fmt("blk.%u.%s", il, n); }

class binder {
  public:
    binder(const q4::gguf_model_file & f, const std::string & path) : f_(f), path_(path) {}

    // shape in ggml order (ne[0] first)
    const gguf_tensor * get(const std::string & name, std::vector<int64_t> shape, bool required = true) {
        const gguf_tensor * t = f_.tensor(name);
        if (!t) {
            if (required) {
                throw error(path_ + ": missing tensor " + name);
            }
            return nullptr;
        }
        bool ok = true;
        for (size_t d = 0; d < 4; ++d) {
            ok = ok && t->ne[d] == (d < shape.size() ? shape[d] : 1);
        }
        if (!ok) {
            std::ostringstream o;
            for (size_t d = 0; d < shape.size(); ++d) {
                o << (d ? ", " : "[") << shape[d];
            }
            throw error(path_ + ": tensor " + name + " has shape " + t->shape_str() + ", expected " + o.str() + "]");
        }
        used_.insert(name);
        return t;
    }

    // as llama.cpp's loader: a tensor the architecture never asks for is an error (an MTP block in the model file
    // is one: the specification loads it only from a separate draft GGUF)
    void finish() const {
        for (const gguf_tensor & t : f_.tensors()) {
            if (!used_.count(t.name)) {
                throw error(path_ + ": tensor " + t.name + " is not part of a NemoChonk trunk as this engine loads it");
            }
        }
    }

  private:
    const q4::gguf_model_file & f_;
    std::string                 path_;
    std::set<std::string>       used_;
};

void read_hparams(const q4::gguf_model_file & f, const std::string & path, hparams & hp) {
    std::string arch;
    if (!f.get("general.architecture", arch) || arch != "nemochonk") {
        throw error(path + ": maya-nemochonk runs NemoChonk models (GGUF architecture \"nemochonk\"), this file is \"" +
                    arch + "\"");
    }
    f.get("general.name", hp.name);
    const std::string a = "nemochonk.";
    auto need = [&](const std::string & k, auto & v) {
        if (!f.get(a + k, v)) {
            throw error(path + ": missing key " + a + k);
        }
    };
    need("block_count", hp.n_layer);
    need("embedding_length", hp.n_embd);
    need("context_length", hp.n_ctx_train);
    need("attention.layer_norm_rms_epsilon", hp.rms_eps);
    need("attention.layer_norm_epsilon", hp.ln_eps);
    need("attention.head_count", hp.n_head);
    need("attention.key_length", hp.head_dim);
    uint32_t vlen = 0;
    need("attention.value_length", vlen);
    need("attention.indexer.head_count", hp.idx_n_head);
    need("attention.indexer.key_length", hp.idx_dim);
    need("attention.indexer.top_k", hp.idx_top_k);
    need("ssm.conv_kernel", hp.ssm_conv);
    need("ssm.inner_size", hp.ssm_inner);
    need("ssm.state_size", hp.ssm_state);
    uint32_t dt_rank = 0;
    need("ssm.time_step_rank", dt_rank);
    need("ssm.group_count", hp.ssm_heads);
    f.get(a + "ssm.decay_min", hp.ssm_decay_min);
    need("hyper_connection.count", hp.hc);
    need("expert_count", hp.n_expert);
    need("expert_used_count", hp.n_expert_used);
    need("moe_latent_size", hp.n_latent);
    need("expert_weights_scale", hp.expert_scale);
    need("expert_weights_norm", hp.expert_norm);
    uint32_t gating = 0, shared = 0;
    need("expert_gating_func", gating);
    need("expert_shared_count", shared);
    std::string bias;
    need("router_bias_space", bias);
    if (bias != "score" && bias != "logit") {
        throw error(path + ": router_bias_space \"" + bias + "\" is not \"score\" or \"logit\"");
    }
    hp.bias_on_logits = bias == "logit";
    const size_t L = hp.n_layer;
    if (!f.get_key_or_arr(a + "attention.head_count_kv", hp.n_head_kv, L) ||
        !f.get_key_or_arr(a + "feed_forward_length", hp.n_ff, L) ||
        !f.get_key_or_arr(a + "expert_feed_forward_length", hp.n_ff_exp, L)) {
        throw error(path + ": a per-layer key (head_count_kv, feed_forward_length, expert_feed_forward_length) is "
                           "missing or the wrong length");
    }
    // the specification's configuration checks (load_arch_hparams)
    if (hp.ssm_state != 128 || dt_rank != hp.ssm_heads || hp.ssm_heads == 0 || hp.ssm_heads > 256 ||
        hp.ssm_inner != 64 * hp.ssm_heads || hp.ssm_conv != 4 || hp.hc != 3 || gating != 2 /* sigmoid */ ||
        shared != 1 || hp.idx_top_k == 0) {
        throw error(path + ": an unsupported NemoChonk configuration (the SSM, stream, gating or shared-expert keys)");
    }
    if (hp.head_dim == 0 || hp.head_dim != vlen || hp.n_head == 0 || hp.idx_dim == 0 || hp.idx_n_head == 0) {
        throw error(path + ": invalid attention or indexer dimensions");
    }
    for (uint32_t il = 0; il < L; ++il) {
        if (!hp.is_recr(il) && hp.n_head_kv[il] != 1) {
            throw error(path + fmt(": layer %u has %u KV heads; NemoChonk's attention has one", il, hp.n_head_kv[il]));
        }
        if (hp.n_ff_exp[il] && hp.n_ff[il]) {
            throw error(path + fmt(": layer %u has both a dense FFN and experts", il));
        }
    }
    if (hp.n_expert_used == 0 || hp.n_expert_used > hp.n_expert || hp.n_latent == 0) {
        throw error(path + ": invalid expert counts");
    }
}

}  // namespace

// The MTP block's GGUF: tools/nemochonk_mtp_gguf.py writes the mtp_* tensors of the original safetensors under
// the trunk's names (mtp.<name>), the experts in the trunk's types. The block (Strata's run_mtp_batch, MIT,
// github.com/RubenTorney/Strata e3ecf5e0): x = eh_proj([norm_e(embed(t)) ; norm_h(h)]); the shortcut MoE routes on
// pre_exp_norm(x); res = x + attention(attn_norm(x)); res += routed + shared(ffn_norm(res)); out = output_norm(res).
void model::load_mtp(const std::string & path) {
    if (has_mtp()) {
        throw error("the MTP head is loaded already");
    }
    f_mtp_ = q4::gguf_model_file::open(path);
    const q4::gguf_model_file & f = *f_mtp_;
    std::string arch;
    if (!f.get("general.architecture", arch) || arch != "nemochonk-mtp") {
        throw error(path + ": not a NemoChonk MTP GGUF (tools/nemochonk_mtp_gguf.py writes one)");
    }
    hparams & hp = hp_;
    binder b(f, path);
    const int64_t E = hp.n_embd, nq = (int64_t) hp.head_dim * hp.n_head, kv = hp.head_dim, ih = hp.idx_n_head,
                  id = hp.idx_dim, d = hp.n_latent, ne = hp.n_expert;
    const gguf_tensor * up = f.tensor("mtp.ffn_up_exps.weight");
    if (!up) {
        throw error(path + ": missing tensor mtp.ffn_up_exps.weight");
    }
    const int64_t ff = up->ne[1];
    auto w = [&](const char * n, std::vector<int64_t> sh) { return b.get(std::string("mtp.") + n, std::move(sh)); };
    mtp_norm_e_ = w("norm_e.weight", {E});
    mtp_norm_h_ = w("norm_h.weight", {E});
    mtp_eh_ = w("eh_proj.weight", {2 * E, E});
    mtp_out_norm_ = w("output_norm.weight", {E});
    layer l;
    l.attn_norm = w("attn_norm.weight", {E});
    l.wq = w("attn_q.weight", {E, nq});
    l.wk = w("attn_k.weight", {E, kv});
    l.wv = w("attn_v.weight", {E, kv});
    l.wo = w("attn_output.weight", {nq, E});
    l.idx_q_norm = w("indexer.q_norm.weight", {E});
    l.idx_q_norm_b = w("indexer.q_norm.bias", {E});
    l.idx_k_norm = w("indexer.k_norm.weight", {id});
    l.idx_k_norm_b = w("indexer.k_norm.bias", {id});
    l.idx_q_b = w("indexer.attn_q_b.weight", {E, id * ih});
    l.idx_k = w("indexer.attn_k.weight", {E, id});
    l.idx_proj = w("indexer.proj.weight", {E, ih});
    l.ffn_norm = w("ffn_norm.weight", {E});
    l.ffn_pre_exp_norm = w("ffn_pre_exp_norm.weight", {E});
    l.gate_inp = w("ffn_gate_inp.weight", {E, ne});
    l.exp_probs_b = w("exp_probs_b.bias", {ne});
    l.latent_down = w("ffn_latent_down.weight", {E, d});
    l.latent_up = w("ffn_latent_up.weight", {d, E});
    l.routed_norm = w("ffn_routed_norm.weight", {d});
    l.up_exps = w("ffn_up_exps.weight", {d, ff, ne});
    l.down_exps = w("ffn_down_exps.weight", {ff, d, ne});
    l.up_shexp = w("ffn_up_shexp.weight", {E, ff});
    l.down_shexp = w("ffn_down_shexp.weight", {ff, E});
    b.finish();
    const gguf_tensor * tr = nullptr;
    for (const layer & t : layers_) {
        if (t.up_exps) {
            tr = t.up_exps;
            break;
        }
    }
    if (tr && (tr->type != l.up_exps->type || tr->ne[1] != ff)) {
        throw error(path + ": the MTP experts' type or width is not the trunk's (convert with --trunk)");
    }
    layers_.push_back(l);
    hp.n_head_kv.push_back(1);
    hp.n_ff.push_back(0);
    hp.n_ff_exp.push_back((uint32_t) ff);
    hp.n_mtp = 1;
    expert_bytes_ += l.up_exps->nbytes + l.down_exps->nbytes;
    for (const gguf_tensor & t : f.tensors()) {
        dense_bytes_ += t.nbytes;
    }
    dense_bytes_ -= l.up_exps->nbytes + l.down_exps->nbytes;
}

std::unique_ptr<model> model::load(const std::string & path) {
    std::unique_ptr<model> m(new model());
    m->f_ = q4::gguf_model_file::open(path);
    const q4::gguf_model_file & f = *m->f_;
    hparams & hp = m->hp_;
    read_hparams(f, path, hp);

    binder        b(f, path);
    const int64_t E = hp.n_embd, hc = hp.hc;
    const gguf_tensor * emb = f.tensor("token_embd.weight");
    if (!emb) {
        throw error(path + ": missing tensor token_embd.weight");
    }
    hp.n_vocab     = (uint32_t) emb->ne[1];
    m->tok_embd_   = b.get("token_embd.weight", {E, hp.n_vocab});
    m->output_     = b.get("output.weight", {E, hp.n_vocab});
    m->output_norm_ = b.get("output_norm.weight", {E});
    m->hc_head_read_ = b.get("hc_head_read.weight", {hc});

    m->layers_.resize(hp.n_layer);
    for (uint32_t il = 0; il < hp.n_layer; ++il) {
        layer & l = m->layers_[il];
        auto w = [&](const char * n, std::vector<int64_t> s, bool req = true) {
            return b.get(blk(il, n) + ".weight", std::move(s), req);
        };
        l.attn_norm     = w("attn_norm", {E});
        l.hc_attn_read  = w("hc_attn_read", {hc});
        l.hc_attn_write = w("hc_attn_write", {hc});
        l.hc_attn_mix   = w("hc_attn_mix", {hc, hc});
        if (hp.is_recr(il)) {
            const int64_t h = hp.ssm_heads, d = hp.ssm_state, v = hp.ssm_inner, r = hp.ssm_r;
            l.wq         = w("attn_q", {E, d * h});
            l.wk         = w("attn_k", {E, d * h * r});
            l.wv         = w("attn_v", {E, v * r});
            l.wo         = w("attn_output", {v, E});
            l.wg         = w("attn_gate", {E, v});
            l.ssm_conv1d = w("ssm_conv1d", {hp.ssm_conv, hp.ssm_channels()});
            l.ssm_alpha  = w("ssm_alpha", {E, h});
            l.ssm_beta   = w("ssm_beta", {E, h * r});
            l.ssm_a      = w("ssm_a", {h});
            l.ssm_dt_b   = b.get(blk(il, "ssm_dt.bias"), {h});
            l.ssm_norm   = w("ssm_norm", {v});
        } else {
            const int64_t nq = (int64_t) hp.head_dim * hp.n_head, kv = hp.head_dim, ih = hp.idx_n_head, id = hp.idx_dim;
            l.wq           = w("attn_q", {E, nq});
            l.wk           = w("attn_k", {E, kv});
            l.wv           = w("attn_v", {E, kv});
            l.wo           = w("attn_output", {nq, E});
            l.idx_q_norm   = w("indexer.q_norm", {E});
            l.idx_q_norm_b = b.get(blk(il, "indexer.q_norm.bias"), {E});
            l.idx_k_norm   = w("indexer.k_norm", {id});
            l.idx_k_norm_b = b.get(blk(il, "indexer.k_norm.bias"), {id});
            l.idx_q_b      = w("indexer.attn_q_b", {E, id * ih});
            l.idx_k        = w("indexer.attn_k", {E, id});
            l.idx_proj     = w("indexer.proj", {E, ih});
        }
        if (!hp.has_ffn(il)) {
            continue;
        }
        l.ffn_norm     = w("ffn_norm", {E});
        l.hc_ffn_read  = w("hc_ffn_read", {hc});
        l.hc_ffn_write = w("hc_ffn_write", {hc});
        l.hc_ffn_mix   = w("hc_ffn_mix", {hc, hc});
        if (!hp.is_moe(il)) {
            l.ffn_up   = w("ffn_up", {E, hp.n_ff[il]});
            l.ffn_down = w("ffn_down", {hp.n_ff[il], E});
            continue;
        }
        const int64_t d = hp.n_latent, ff = hp.n_ff_exp[il], ne = hp.n_expert;
        l.hc_moe_read      = w("hc_moe_read", {hc});
        l.ffn_pre_exp_norm = w("ffn_pre_exp_norm", {E});
        l.gate_inp         = w("ffn_gate_inp", {E, ne});
        l.exp_probs_b      = b.get(blk(il, "exp_probs_b.bias"), {ne});
        l.latent_down      = w("ffn_latent_down", {E, d});
        l.latent_up        = w("ffn_latent_up", {d, E});
        l.routed_norm      = w("ffn_routed_norm", {d});
        l.up_exps          = w("ffn_up_exps", {d, ff, ne});
        l.down_exps        = w("ffn_down_exps", {ff, d, ne});
        l.up_shexp         = w("ffn_up_shexp", {E, ff});
        l.down_shexp       = w("ffn_down_shexp", {ff, E});
        m->expert_bytes_ += l.up_exps->nbytes + l.down_exps->nbytes;
    }
    b.finish();
    for (const gguf_tensor & t : f.tensors()) {
        m->dense_bytes_ += t.nbytes;
    }
    m->dense_bytes_ -= m->expert_bytes_;
    return m;
}

std::vector<std::string> model::files() const {
    std::vector<std::string> v;
    for (size_t i = 0; i < f_->n_parts(); ++i) {
        v.push_back(f_->part_path(i));
    }
    return v;
}

}  // namespace nc
