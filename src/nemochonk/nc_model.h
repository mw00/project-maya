// Project Maya - nemochonk
//
// NemoChonk (Mistral 5 Nano / Flash) as the engine sees it: the hyperparameters of a "nemochonk" GGUF, checked the
// way the specification checks them, and every weight tensor bound by name and shape. docs/nemochonk/SPEC.md has the
// maths.
//
// Specification: llama.cpp PR #35028 (head 14e7c7ad), MIT - src/models/nemochonk.cpp (load_arch_hparams,
// load_arch_tensors). Used as the specification, not as code. The GGUF reader and the quant decoders are
// maya-qwen4moe's (q4_core).

#pragma once

#include "q4_gguf.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace nc {

using q4::gguf_tensor;

struct hparams {
    std::string name;  // general.name
    uint32_t n_vocab = 0, n_ctx_train = 0, n_embd = 0, n_layer = 0;
    float    rms_eps = 1e-5f;  // attention.layer_norm_rms_epsilon
    float    ln_eps  = 1e-6f;  // attention.layer_norm_epsilon (the indexer's LayerNorms)

    // attention layers: MQA, no RoPE
    uint32_t n_head = 0, head_dim = 0;   // key_length == value_length
    std::vector<uint32_t> n_head_kv;     // per layer: 0 = recurrent, 1 = attention
    uint32_t idx_n_head = 0, idx_dim = 0, idx_top_k = 0;

    // recurrent layers: gated delta-product
    uint32_t ssm_conv = 0, ssm_heads = 0, ssm_state = 0, ssm_inner = 0;
    uint32_t ssm_r = 3;            // Householder steps (fixed by the specification)
    float    ssm_decay_min = 0.0f; // < 0: the decay clamped to [min, 0]

    // residual streams
    uint32_t hc = 0;

    // FFNs
    std::vector<uint32_t> n_ff;      // per layer: dense FFN width (0: none)
    std::vector<uint32_t> n_ff_exp;  // per layer: expert width (0: not a MoE layer)
    uint32_t n_expert = 0, n_expert_used = 0, n_latent = 0;
    float    expert_scale = 1.0f;
    bool     expert_norm = false;
    bool     bias_on_logits = false;  // router_bias_space "logit" (else "score")
    float    relu_clamp = 16.0f;      // fixed by the specification

    // the MTP block (model::load_mtp): layer n_layer of the per-layer arrays, an attention layer with a MoE FFN; the
    // trunk's loops stop at n_layer, the expert cache and the K/V sets take n_all()
    uint32_t n_mtp = 0;
    uint32_t n_all() const { return n_layer + n_mtp; }

    bool     is_recr(uint32_t il) const { return n_head_kv[il] == 0; }
    bool     is_moe(uint32_t il) const { return n_ff_exp[il] > 0; }
    bool     has_ffn(uint32_t il) const { return n_ff[il] > 0 || n_ff_exp[il] > 0; }
    uint32_t ssm_v() const { return ssm_inner / ssm_heads; }                          // a head's value width (64)
    uint32_t ssm_channels() const { return ssm_heads * (ssm_state + ssm_r * (ssm_state + ssm_v())); }
    uint64_t conv_state_floats() const { return (uint64_t) (ssm_conv - 1) * ssm_channels(); }
    uint64_t ssm_state_floats() const { return (uint64_t) ssm_heads * ssm_state * ssm_state; }
};

struct layer {
    const gguf_tensor *attn_norm = nullptr, *hc_attn_read = nullptr, *hc_attn_write = nullptr, *hc_attn_mix = nullptr;
    // attention
    const gguf_tensor *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr;
    const gguf_tensor *idx_q_norm = nullptr, *idx_q_norm_b = nullptr, *idx_k_norm = nullptr, *idx_k_norm_b = nullptr;
    const gguf_tensor *idx_q_b = nullptr, *idx_k = nullptr, *idx_proj = nullptr;
    // recurrent (wq / wk / wv / wo above too)
    const gguf_tensor *wg = nullptr, *ssm_conv1d = nullptr, *ssm_alpha = nullptr, *ssm_beta = nullptr;
    const gguf_tensor *ssm_a = nullptr, *ssm_dt_b = nullptr, *ssm_norm = nullptr;
    // FFN
    const gguf_tensor *ffn_norm = nullptr, *hc_ffn_read = nullptr, *hc_ffn_write = nullptr, *hc_ffn_mix = nullptr;
    const gguf_tensor *ffn_up = nullptr, *ffn_down = nullptr;  // dense
    const gguf_tensor *hc_moe_read = nullptr, *ffn_pre_exp_norm = nullptr, *gate_inp = nullptr, *exp_probs_b = nullptr;
    const gguf_tensor *latent_down = nullptr, *latent_up = nullptr, *routed_norm = nullptr;
    const gguf_tensor *up_exps = nullptr, *down_exps = nullptr, *up_shexp = nullptr, *down_shexp = nullptr;
};

class model {
  public:
    // Reads and checks a NemoChonk GGUF (part 1 of a split model finds its other parts). Throws q4::error.
    static std::unique_ptr<model> load(const std::string & path);

    const hparams &            hp() const { return hp_; }
    const std::vector<layer> & layers() const { return layers_; }
    const gguf_tensor *        tok_embd() const { return tok_embd_; }
    const gguf_tensor *        output() const { return output_; }
    const gguf_tensor *        output_norm() const { return output_norm_; }
    const gguf_tensor *        hc_head_read() const { return hc_head_read_; }
    const q4::gguf_model_file & file() const { return *f_; }
    // The MTP head from its own GGUF (tools/nemochonk_mtp_gguf.py): appended as layer n_layer (layers(), the
    // hparams' per-layer arrays) with the block's own input norms, input projection and output norm. Throws.
    void load_mtp(const std::string & path);
    bool                has_mtp() const { return hp_.n_mtp > 0; }
    const gguf_tensor * mtp_norm_e() const { return mtp_norm_e_; }
    const gguf_tensor * mtp_norm_h() const { return mtp_norm_h_; }
    const gguf_tensor * mtp_eh_proj() const { return mtp_eh_; }
    const gguf_tensor * mtp_out_norm() const { return mtp_out_norm_; }
    std::vector<std::string>   files() const;
    // the bytes of the routed experts and of everything else
    uint64_t expert_bytes() const { return expert_bytes_; }
    uint64_t dense_bytes() const { return dense_bytes_; }

  private:
    std::unique_ptr<q4::gguf_model_file> f_, f_mtp_;
    const gguf_tensor *mtp_norm_e_ = nullptr, *mtp_norm_h_ = nullptr, *mtp_eh_ = nullptr, *mtp_out_norm_ = nullptr;
    hparams                              hp_;
    std::vector<layer>                   layers_;
    const gguf_tensor *tok_embd_ = nullptr, *output_ = nullptr, *output_norm_ = nullptr, *hc_head_read_ = nullptr;
    uint64_t expert_bytes_ = 0, dense_bytes_ = 0;
};

}  // namespace nc
