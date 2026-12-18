// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// Clean-room implementation of DFlash / DFlash2 block-diffusion speculative drafters,
// following the public Apache-2.0 model specification (config.json, model.safetensors,
// DFlashDraftModel / DFlash2DraftModel / CandidateSelector).
//
// Weights are loaded from a checkpoint directory containing config.json and model.safetensors
// (F32, F16, or BF16 tensors; stored in their checkpoint element width to keep RAM low).
// Drafting runs on the CPU over q4::backend's optional tap_layers()/tap_read(),
// token_embd_row(), and head_logits() hooks; drafted blocks never modify the target state
// or the draft context KV cache (save_kv_cache = false).

#pragma once

#include "q4_draft.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace q4 {

struct dflash2_config {
    int32_t              hidden_size             = 0;
    int32_t              intermediate_size       = 0;
    int32_t              vocab_size              = 0;
    int32_t              num_hidden_layers       = 0;
    int32_t              num_attention_heads     = 0;
    int32_t              num_key_value_heads     = 0;
    int32_t              head_dim                = 0;
    float                rms_norm_eps            = 1e-6f;
    bool                 use_gemma_norm          = false;
    bool                 is_causal               = true;
    int32_t              sliding_window          = 0;  // 0: full context (no sliding eviction)
    float                rope_theta              = 10000000.0f;
    float                partial_rotary_factor   = 1.0f;
    bool                 rope_is_neox_style      = true;
    int32_t              block_size              = 8;
    int32_t              mask_token_id           = 0;
    std::vector<int32_t> target_layer_ids;
    int32_t              conv_kernel_size        = 0;  // 0: no grouped convolution (DFlash1)
    int32_t              conv_group_size         = 0;
    int32_t              selector_rank           = 0;  // 0: no candidate selector (DFlash1)
    int32_t              selector_top_k          = 16;
    float                output_multiplier       = 1.0f;
    bool                 has_logit_softcap       = false;
    float                final_logit_softcapping = 0.0f;
    bool                 has_embed_tokens        = false;
};

// Holds parsed DFlash / DFlash2 config and safetensors weights. Immutable after load().
class dflash2_model {
  public:
    static std::unique_ptr<dflash2_model> load(const std::string & dir);
    ~dflash2_model();

    dflash2_model(const dflash2_model &)             = delete;
    dflash2_model & operator=(const dflash2_model &) = delete;

    const dflash2_config & cfg() const;
    size_t                 tensor_bytes() const;
    size_t                 tensor_count() const;
    bool                   has_embed_tokens() const;
    bool                   has_selector() const;

    // Look up a token embedding row from the draft's own embed_tokens.weight. Returns false when absent.
    bool embed_row(int32_t token_id, float * out) const;

    // Grouped dynamic causal convolution over a sequence of `n` hidden vectors (row-major [n, H]).
    // `side` is 0 for sublayer input (prepare) and 1 for sublayer output (finish).
    // `coeffs` holds the projection output [n, 2 * taps * num_groups] produced by conv_prepare().
    // Exposed primarily for direct unit verification.
    void conv_prepare(int32_t layer, bool is_mlp, const float * x, int32_t n, std::vector<float> & x_out,
                      std::vector<float> & coeffs_out) const;
    void conv_finish(int32_t layer, bool is_mlp, const float * x, int32_t n, const float * coeffs,
                     std::vector<float> & x_out) const;

    // Project target tapped hidden states [n, C * H] (row-major, layer order matching cfg().target_layer_ids)
    // through fc + hidden_norm into [n, H].
    void project_context(const float * taps_concat, int32_t n, std::vector<float> & out) const;

    // Compute per-layer context K and V (with k_norm + NeoX RoPE applied to K) for one projected row h[H]
    // at absolute position `pos`. k_out and v_out each hold kv_dim = num_key_value_heads * head_dim floats.
    void context_kv(int32_t layer, const float * h, int32_t pos, float * k_out, float * v_out) const;

    // Context KV cache held per drafter instance (ring buffer when sliding_window > 0, else growing vector).
    struct kv_cache {
        std::vector<std::vector<float>> k;  // [layer][cap * kv_dim]
        std::vector<std::vector<float>> v;  // [layer][cap * kv_dim]
        std::vector<int32_t>            pos;
        int32_t                         cap       = 0;  // 0: unbounded
        int32_t                         len       = 0;  // logical absolute length (next position to append)
        int32_t                         first_pos = 0;  // earliest valid position still retained
        int32_t                         count     = 0;  // valid entries retained (len - first_pos)
    };

    void init_cache(kv_cache & c) const;
    void reset_cache(kv_cache & c) const;
    bool rewind_cache(kv_cache & c, int32_t target_len) const;
    void append_context(kv_cache & c, const float * taps_concat, int32_t n, int32_t pos_start) const;

    // Run the draft decoder stack on a block of `n` embeddings [n, H] placed at positions
    // [ctx.len .. ctx.len + n - 1], attending to `ctx` without mutating it. Writes final normed hidden states [n, H].
    void forward_block(const kv_cache & ctx, const float * block_embd, int32_t n,
                       std::vector<float> & hidden_out) const;

    // Candidate scoring / greedy chain selection over draft slots `1 .. n_slots` of `hidden_out`.
    // `head_fn(hidden_slot, logits)` computes target LM head logits of length vocab_size.
    // Returns up to `n_max` tokens with per-step probabilities in `probs_out` (same length as `tokens_out`).
    using head_logits_fn = std::function<bool(const float * hidden_row, std::vector<float> & logits)>;
    void select_tokens(const float * hidden_out, int32_t n_slots, int32_t anchor_id, int32_t n_max, int32_t n_free,
                       float p_min, const head_logits_fn & head_fn, std::vector<int32_t> & tokens_out,
                       std::vector<float> & cum_out) const;

  private:
    struct impl;
    explicit dflash2_model(std::unique_ptr<impl> p);
    std::unique_ptr<impl> p_;
};

// Adapts dflash2_model to q4::drafter for spec_decoder and q4_serve.
class dflash2_drafter final : public drafter {
  public:
    explicit dflash2_drafter(std::shared_ptr<const dflash2_model> mdl);
    ~dflash2_drafter() override;

    draft_source source() const override { return draft_source::trained; }
    const char * name() const override { return "dflash2"; }
    bool         reads_sequence() const override { return true; }

    void begin(const int32_t * prompt, size_t n) override;
    void observe_append(backend * be, int32_t seq, int64_t pos0, int64_t n_appended, int64_t n_keep) override;
    void propose(const draft_query & q, draft_proposal & out) override;

    // Explicit context lifecycle helpers for q4_serve prefix reuse.
    void    reset_context() override;
    bool    rewind_context(int64_t target_len) override;
    int64_t ctx_len() const { return ctx_.len; }
    int32_t block_size() const { return mdl_->cfg().block_size; }
    const std::vector<int32_t> & target_layer_ids() const { return mdl_->cfg().target_layer_ids; }

  private:
    std::shared_ptr<const dflash2_model> mdl_;
    dflash2_model::kv_cache              ctx_;
    std::vector<float>                   taps_;
    std::vector<float>                   taps_concat_;
    std::vector<float>                   block_embd_;
    std::vector<float>                   embd_row_;
    std::vector<float>                   hidden_;
};

}  // namespace q4
