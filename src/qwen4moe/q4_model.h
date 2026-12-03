// Project Maya - qwen4moe
//
// The Qwen4 MoE model as the engine sees it: hyperparameters read from the GGUF metadata, derived geometry, and the
// weight tensors of every layer, each checked against the shape the architecture needs.
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - architecture "qwen4exp" (src/models/qwen4exp.cpp,
// load_arch_hparams / load_arch_tensors), described in docs/qwen4moe/SPEC.md.
//
// Scope (docs/QWEN4MOE_PLAN.md, decision 3): the MoE models only. A dense Qwen4 file (expert_count == 0,
// Qwen4ForCausalLM) is refused with an explanation.

#pragma once

#include "q4_gguf.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace q4 {

enum class family {
    qwen4,    // tokenizer.ggml.pre == "qwen4": Qwen4 (Qwen4MoeForCausalLM / ForConditionalGeneration)
    qwen38,   // tokenizer.ggml.pre == "qwen35": Qwen3.8-Flash-Next (same architecture, older tokenizer and template)
    unknown,  // another qwen4exp file: run it, but say so
};

const char * family_name(family f);

enum class rope_scaling { none, linear, yarn };

struct hparams {
    std::string arch;          // "qwen4exp"
    std::string name;          // general.name, if any
    family      fam = family::unknown;
    std::string tokenizer_pre;

    uint32_t n_vocab     = 0;  // rows of token_embd
    uint32_t n_ctx_train = 0;
    uint32_t n_embd      = 0;
    uint32_t n_layer_all = 0;  // block_count: trunk layers + MTP blocks
    uint32_t n_nextn     = 0;  // nextn_predict_layers: MTP blocks at the end
    uint32_t n_layer     = 0;  // trunk layers = n_layer_all - n_nextn

    float f_norm_rms_eps = 1e-6f;

    // attention (full-attention / QSA layers)
    std::vector<uint32_t> n_head;     // per layer (all layers)
    std::vector<uint32_t> n_head_kv;  // per layer
    uint32_t head_dim = 0;            // attention.key_length (== value_length)
    float    attn_scale = 0.0f;       // attention.scale; 0 means 1/sqrt(head_dim)

    // rope (IMRoPE, partial)
    uint32_t                n_rot = 0;
    std::array<int32_t, 4>  rope_sections = {0, 0, 0, 0};
    float                   rope_freq_base  = 10000.0f;
    float                   rope_freq_scale = 1.0f;
    rope_scaling            rope_scale_type = rope_scaling::linear;
    uint32_t                n_ctx_orig_yarn = 0;
    float                   yarn_ext_factor  = -1.0f;
    float                   yarn_attn_factor = 1.0f;
    float                   yarn_beta_fast   = 32.0f;
    float                   yarn_beta_slow   = 1.0f;
    float                   rope_attn_factor = 1.0f;

    // MoE
    uint32_t              n_expert       = 0;
    std::vector<uint32_t> n_expert_used;   // per layer
    std::vector<uint32_t> n_ff_exp;        // per layer (expert_feed_forward_length)
    uint32_t              n_ff_shexp     = 0;
    uint32_t              n_expert_groups = 0;  // expert_group_count (generic key): > 1 limits routing to groups
    uint32_t              n_group_used    = 0;  // expert_group_used_count
    // Routing as the reference graph fixes it for qwen4exp: softmax over all experts, top-k, renormalise by the
    // sum clamped to >= 6.103515625e-5, no scale (the reference never reads expert_weights_scale for this arch).

    // gated DeltaNet (linear-attention layers)
    uint32_t ssm_d_conv  = 0;  // conv kernel
    uint32_t ssm_d_inner = 0;
    uint32_t ssm_d_state = 0;  // head_k_dim == head_v_dim
    uint32_t ssm_dt_rank = 0;  // value heads
    uint32_t ssm_n_group = 0;  // key heads

    // hyper-connections
    uint32_t hc_mult     = 0;  // streams
    uint32_t hc_low_rank = 0;

    // QSA indexer
    uint32_t              indexer_n_head    = 0;
    uint32_t              indexer_head_size = 0;
    uint32_t              indexer_top_k     = 0;
    std::vector<uint32_t> compress_ratios;  // per layer (all layers); 0 on linear-attention layers
    uint32_t              kpool = 0;        // the one compress ratio the QSA layers share (0: no QSA)

    // PLE n-gram hash embeddings (ple_n_heads == 0: none)
    std::vector<uint32_t> ple_layers;
    uint32_t              ple_ngram_size      = 0;
    uint32_t              ple_heads_per_ngram = 0;
    uint32_t              ple_conv_kernel     = 0;
    uint32_t              ple_eos_token_id    = 0;
    uint32_t              ple_image_token_id  = 0;  // 0: absent (the EOS id stands in)
    uint32_t              ple_head_dim        = 0;  // embedding_length_per_layer_input
    uint32_t              ple_n_heads         = 0;  // (ngram - 1) * heads_per_ngram
    std::vector<uint64_t> ple_multipliers;          // ngram entries are used
    std::vector<uint32_t> ple_head_offsets;
    std::vector<uint32_t> ple_head_vocab_sizes;

    // layer kinds
    std::vector<uint8_t> is_recr;  // per layer (all layers): 1 = gated DeltaNet, 0 = full attention (QSA)
    std::vector<uint8_t> is_ple;   // per layer

    // derived
    uint32_t hc_dim() const { return hc_mult * n_embd; }
    uint32_t n_embd_q(uint32_t il) const { return head_dim * n_head[il]; }  // the query part; wq has 2x (q | gate)
    uint32_t n_embd_kv(uint32_t il) const { return head_dim * n_head_kv[il]; }
    uint32_t gdn_key_dim() const { return ssm_d_state * ssm_n_group; }
    uint32_t gdn_value_dim() const { return ssm_d_state * ssm_dt_rank; }
    uint32_t gdn_conv_dim() const { return 2 * gdn_key_dim() + gdn_value_dim(); }
    uint32_t ple_hist() const { return ple_n_heads ? (ple_conv_kernel - 1) * ple_ngram_size : 0; }
    bool     has_ple() const { return ple_n_heads > 0; }
    bool     is_qsa(uint32_t il) const { return !is_recr[il] && compress_ratios[il] > 0 && kpool > 0; }

    // per-sequence state sizes, in floats
    uint64_t gdn_conv_state_floats() const { return (uint64_t) (ssm_d_conv - 1) * gdn_conv_dim(); }
    uint64_t gdn_ssm_state_floats() const { return (uint64_t) ssm_dt_rank * ssm_d_state * ssm_d_state; }
    uint64_t ple_state_floats() const { return (uint64_t) ple_hist() * hc_dim(); }
};

// The tensors of one block (trunk layer or MTP block). Exactly one of each merged/separate pair is set.
struct layer_tensors {
    // hyper-connection modules: before the token mixer (attn) and before the FFN
    const gguf_tensor * hc_attn_norm = nullptr;         // [n_embd, hc] (or flat)
    const gguf_tensor * hc_attn_up = nullptr;           // [lr, hc_dim]
    const gguf_tensor * hc_attn_down_inject = nullptr;  // [hc_dim, lr + hc]  merged
    const gguf_tensor * hc_attn_down = nullptr;         // [hc_dim, lr]       separate
    const gguf_tensor * hc_attn_inject = nullptr;       // [hc_dim, hc]
    const gguf_tensor * hc_ffn_norm = nullptr;
    const gguf_tensor * hc_ffn_up = nullptr;
    const gguf_tensor * hc_ffn_down_inject = nullptr;
    const gguf_tensor * hc_ffn_down = nullptr;
    const gguf_tensor * hc_ffn_inject = nullptr;

    // full attention (QSA)
    const gguf_tensor * wq = nullptr;           // [n_embd, 2 * head_dim * n_head]: per head q | gate
    const gguf_tensor * wk = nullptr;           // [n_embd, head_dim * n_head_kv]
    const gguf_tensor * wv = nullptr;
    const gguf_tensor * wqkv = nullptr;         // merged [n_embd, 2*q + k + v] (alternative to wq/wk/wv)
    const gguf_tensor * bq = nullptr;           // optional biases
    const gguf_tensor * bk = nullptr;
    const gguf_tensor * bv = nullptr;
    const gguf_tensor * bqkv = nullptr;
    const gguf_tensor * wo = nullptr;           // [head_dim * n_head, n_embd]
    const gguf_tensor * attn_q_norm = nullptr;  // [head_dim]
    const gguf_tensor * attn_k_norm = nullptr;
    const gguf_tensor * idx_q_proj = nullptr;   // [n_embd, idx_heads * idx_dim]
    const gguf_tensor * idx_k_proj = nullptr;   // [n_embd, idx_dim]
    const gguf_tensor * idx_q_norm = nullptr;   // [idx_dim]
    const gguf_tensor * idx_k_norm = nullptr;

    // gated DeltaNet
    const gguf_tensor * wqkv_gate = nullptr;     // merged [n_embd, conv_dim + value_dim]: qkv rows then z rows
    const gguf_tensor * wqkv_lin = nullptr;      // separate [n_embd, conv_dim]
    const gguf_tensor * wgate_lin = nullptr;     // separate [n_embd, value_dim]
    const gguf_tensor * ssm_conv1d = nullptr;    // [d_conv, conv_dim]
    const gguf_tensor * ssm_dt = nullptr;        // bias [dt_rank]
    const gguf_tensor * ssm_a = nullptr;         // [dt_rank]
    const gguf_tensor * ssm_beta_alpha = nullptr;  // merged [n_embd, 2 * dt_rank]: beta rows then alpha rows
    const gguf_tensor * ssm_beta = nullptr;      // separate [n_embd, dt_rank]
    const gguf_tensor * ssm_alpha = nullptr;
    const gguf_tensor * ssm_norm = nullptr;      // [head_v_dim]
    const gguf_tensor * ssm_out = nullptr;       // [value_dim, n_embd]

    // PLE (on its one layer)
    const gguf_tensor * ple_key = nullptr;         // [ple_heads * ple_head_dim (= n_embd), hc_dim]
    const gguf_tensor * ple_value = nullptr;       // [n_embd, n_embd]
    const gguf_tensor * ple_norm_key = nullptr;    // [n_embd, hc]
    const gguf_tensor * ple_norm_query = nullptr;
    const gguf_tensor * ple_norm_conv = nullptr;
    const gguf_tensor * ple_conv1d = nullptr;      // [kernel, 1, hc_dim]

    // MoE FFN
    const gguf_tensor * ffn_gate_inp = nullptr;       // router [n_embd, n_expert]
    const gguf_tensor * ffn_gate_up_exps = nullptr;   // merged [n_embd, 2 * n_ff_exp, n_expert]
    const gguf_tensor * ffn_gate_exps = nullptr;      // separate [n_embd, n_ff_exp, n_expert]
    const gguf_tensor * ffn_up_exps = nullptr;
    const gguf_tensor * ffn_down_exps = nullptr;      // [n_ff_exp, n_embd, n_expert]
    const gguf_tensor * ffn_gate_inp_shexp = nullptr; // [n_embd]: the shared expert's scalar gate
    const gguf_tensor * ffn_gate_shexp = nullptr;     // [n_embd, n_ff_shexp]
    const gguf_tensor * ffn_up_shexp = nullptr;
    const gguf_tensor * ffn_down_shexp = nullptr;     // [n_ff_shexp, n_embd]

    // MTP block only
    const gguf_tensor * nextn_eh_proj = nullptr;       // [2 * n_embd, n_embd]
    const gguf_tensor * nextn_enorm = nullptr;         // [n_embd]
    const gguf_tensor * nextn_hnorm = nullptr;         // [n_embd, hc]
    const gguf_tensor * nextn_hc_head_norm = nullptr;  // [n_embd, hc]
    const gguf_tensor * nextn_hc_head_down = nullptr;  // [hc_dim, lr]
    const gguf_tensor * nextn_hc_head_up = nullptr;    // [lr, hc_dim]
};

struct model_tensors {
    const gguf_tensor * tok_embd = nullptr;  // [n_embd, n_vocab]
    const gguf_tensor * output = nullptr;    // [n_embd, n_vocab]; == tok_embd when tied
    bool                output_tied = false;
    const gguf_tensor * hc_head_norm = nullptr;  // the final mixer is the output norm
    const gguf_tensor * hc_head_down = nullptr;
    const gguf_tensor * hc_head_up = nullptr;
    const gguf_tensor * ple_tok_embd = nullptr;  // [ple_head_dim, rows]
    const gguf_tensor * ple_tok_embd_scale = nullptr;  // optional F32 [1]
    float               ple_scale = 1.0f;
    std::vector<layer_tensors> layers;           // n_layer_all entries
};

struct load_options {
    bool require_mtp = false;  // fail when the file has no usable MTP block
};

class model {
public:
    // Reads and checks a Qwen4 MoE GGUF. Throws q4::error with a message for the user.
    static std::unique_ptr<model> load(const std::string & path, const load_options & opt = {});

    const hparams &          hp() const { return hp_; }
    const model_tensors &    w() const { return w_; }
    const gguf_model_file &  file() const { return *file_; }
    bool                     has_mtp() const { return mtp_ok_; }
    const std::string &      mtp_note() const { return mtp_note_; }

    // one-line facts, for the engine's start-up INFO lines
    std::vector<std::string> describe() const;
    // the weight types in use with their byte totals ("q4_K:12.3G q6_K:2.1G ...")
    std::string type_summary() const;

private:
    model() = default;

    std::unique_ptr<gguf_model_file> file_;
    hparams                          hp_;
    model_tensors                    w_;
    bool                             mtp_ok_ = false;
    std::string                      mtp_note_;
};

}  // namespace q4
