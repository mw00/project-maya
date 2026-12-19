// Project Maya - nemochonk
//
// The NemoChonk (Mistral 5 Nano 95B-A7B Preview) GGUF model: metadata, per-block geometry and tensor views.
// Architecture "nemochonk": 40 blocks, 3-stream wide residual, 32 GDP linear-attention mixers, 8 sparse-MQA/DSA
// full-attention mixers, 4 dense FFN blocks, 28 latent-shortcut MoE blocks, 8 attention-only blocks.
#pragma once

#include "nc_gguf.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace nc {

struct hparams {
    std::string arch = "nemochonk";
    std::string name;
    uint32_t n_vocab = 0;
    uint32_t n_ctx_train = 0;
    uint32_t n_embd = 0;
    uint32_t n_layer_all = 0;  // block_count: trunk layers + MTP blocks
    uint32_t n_nextn = 0;      // nextn_predict_layers (0 or 1)
    uint32_t n_layer = 0;      // trunk layers = n_layer_all - n_nextn
    float rms_eps = 1e-5f;
    float ln_eps = 1e-6f;

    uint32_t n_head = 0;
    uint32_t n_head_kv_sparse = 0;
    uint32_t head_dim = 0;
    uint32_t value_dim = 0;

    uint32_t n_expert = 0;
    uint32_t n_expert_used = 0;
    uint32_t n_expert_shared = 0;
    uint32_t n_ff_exp_value = 0; // one value, checked per MoE layer
    float expert_weights_scale = 0.0f;
    bool expert_weights_norm = false;
    uint32_t expert_gating_func = 0;
    uint32_t moe_latent = 0;
    std::string router_bias_space = "score";

    uint32_t idx_n_head = 0;
    uint32_t idx_head_dim = 0;
    uint32_t idx_top_k = 0;

    uint32_t ssm_conv_kernel = 0;
    uint32_t ssm_group_count = 0;
    uint32_t ssm_state_size = 0;
    uint32_t ssm_dt_rank = 0;
    uint32_t ssm_inner_size = 0;
    // GDP: the lower bound of the log decay g = A * softplus(alpha + dt_bias), decay = exp(max(g, bound)). The model's
    // own bound when it has one (mistral layout: params.gdp.decay.lower_bound, -20 for NemoChonk Flash; blk layout:
    // ssm.decay_min); otherwise -80, the floor the engine has always used, so the models without a bound (Nano)
    // compute what they always computed.
    float ssm_decay_min = 0.0f;
    bool has_ssm_decay_min = false;
    float gdp_log_decay_min() const { return has_ssm_decay_min ? ssm_decay_min : -80.0f; }

    uint32_t hc_mult = 0;

    std::vector<uint32_t> head_count_kv;  // per layer
    std::vector<uint32_t> n_ff;           // per layer (dense)
    std::vector<uint32_t> n_ff_exp;       // per layer (MoE)

    uint32_t gdp_d() const { return ssm_group_count * ssm_state_size; }
    uint32_t gdp_v() const { return ssm_inner_size; }
    uint32_t gdp_v_head() const { return ssm_group_count ? ssm_inner_size / ssm_group_count : 0; }
    uint32_t gdp_channels() const { return gdp_d() + 3 * (gdp_d() + gdp_v()); }
    uint32_t hc_dim() const { return hc_mult * n_embd; }
};

enum class mixer_kind : uint8_t { gdp, sparse };
enum class ffn_kind : uint8_t { none, dense, moe };

struct layer_tensors {
    mixer_kind mixer = mixer_kind::gdp;
    ffn_kind ffn = ffn_kind::none;
    bool is_mtp = false;

    const gguf_tensor * attn_norm = nullptr;
    const gguf_tensor * hc_attn_read = nullptr;
    const gguf_tensor * hc_attn_write = nullptr;
    const gguf_tensor * hc_attn_mix = nullptr;

    // MTP head tensors (only when is_mtp is true)
    const gguf_tensor * nextn_enorm = nullptr;
    const gguf_tensor * nextn_hnorm = nullptr;
    const gguf_tensor * nextn_eh_proj = nullptr;
    const gguf_tensor * nextn_norm = nullptr;

    // mixer linears (both kinds)
    const gguf_tensor * wq = nullptr;
    const gguf_tensor * wk = nullptr;
    const gguf_tensor * wv = nullptr;
    const gguf_tensor * wo = nullptr;

    // GDP
    const gguf_tensor * wgate = nullptr;
    const gguf_tensor * ssm_conv1d = nullptr;
    const gguf_tensor * ssm_alpha = nullptr;
    const gguf_tensor * ssm_beta = nullptr;
    const gguf_tensor * ssm_a = nullptr;
    const gguf_tensor * ssm_dt = nullptr;
    const gguf_tensor * ssm_norm = nullptr;

    // sparse MQA + DSA indexer
    const gguf_tensor * idx_q_norm_w = nullptr;
    const gguf_tensor * idx_q_norm_b = nullptr;
    const gguf_tensor * idx_k_norm_w = nullptr;
    const gguf_tensor * idx_k_norm_b = nullptr;
    const gguf_tensor * idx_q_b = nullptr;
    const gguf_tensor * idx_k = nullptr;
    const gguf_tensor * idx_proj = nullptr;

    // FFN
    const gguf_tensor * ffn_norm = nullptr;
    const gguf_tensor * hc_ffn_read = nullptr;
    const gguf_tensor * hc_ffn_write = nullptr;
    const gguf_tensor * hc_ffn_mix = nullptr;
    const gguf_tensor * ffn_up = nullptr;    // dense w1
    const gguf_tensor * ffn_down = nullptr;  // dense w2

    // MoE
    const gguf_tensor * hc_moe_read = nullptr;
    const gguf_tensor * ffn_pre_exp_norm = nullptr;  // MTP block: null when its MoE has no shortcut (Flash)
    const gguf_tensor * ffn_gate_inp = nullptr;
    const gguf_tensor * ffn_exp_probs_b = nullptr;
    const gguf_tensor * ffn_latent_down = nullptr;
    const gguf_tensor * ffn_latent_up = nullptr;
    const gguf_tensor * ffn_routed_norm = nullptr;
    const gguf_tensor * ffn_up_exps = nullptr;
    const gguf_tensor * ffn_down_exps = nullptr;
    const gguf_tensor * ffn_up_shexp = nullptr;
    const gguf_tensor * ffn_down_shexp = nullptr;
};

// One matrix view: n_out rows of n_in values in GGUF block layout. For a 3-D expert tensor, expert gives the slice.
struct wmat {
    const uint8_t * data = nullptr;
    uint32_t type = T_F32;
    int64_t n_in = 0;
    int64_t n_out = 0;
    uint64_t rb = 0;
    uint64_t expert_stride = 0;

    const uint8_t * row(int64_t r) const { return data + (uint64_t) r * rb; }
};

// Byte offset of one block-major row inside a tensor with ne0 values per row. Throws nc::error.
wmat wmat_of(const gguf_tensor & t, int64_t expert = 0);
inline wmat wmat_of(const gguf_tensor * t, int64_t expert = 0) { return wmat_of(*t, expert); }

// Decodes a tensor's whole contents to FP32 (for small vectors and work buffers); throws on unsupported types.
std::vector<float> tensor_f32(const gguf_tensor & t);

struct model_load_options {
    std::string mtp_path;
    bool        require_mtp = false;
    bool        discover    = true;
};

class model {
  public:
    hparams hp;
    const gguf_tensor * token_embd = nullptr;
    const gguf_tensor * output = nullptr;
    const gguf_tensor * output_norm = nullptr;
    const gguf_tensor * hc_head_read = nullptr;
    const gguf_tensor * mtp_token_embd = nullptr;
    const gguf_tensor * mtp_output = nullptr;
    std::vector<layer_tensors> layers;  // n_layer trunk layers, plus MTP layer at [n_layer] when has_mtp()

    static std::unique_ptr<model> load(const std::string & path, const model_load_options & opt = {});
    ~model();

    const gguf_model_file & file() const { return *file_; }
    gguf_model_file &       file() { return *file_; }
    const gguf_model_file * mtp_file() const { return mtp_file_.get(); }
    void                    release_file_mappings();
    // release_file_mappings() with the munmap on a background thread (gguf_model_file::unmap_files_background)
    void                    release_file_mappings_background(uint64_t piece, std::function<void()> done);
    bool                    has_file_mappings() const;
    bool                    has_mtp() const { return mtp_ok_; }
    const std::string &     mtp_note() const { return mtp_note_; }
    uint64_t                data_bytes() const { return data_bytes_; }
    const std::vector<std::string> & files() const { return files_; }

  private:
    model() = default;
    std::unique_ptr<gguf_model_file> file_;
    std::unique_ptr<gguf_model_file> mtp_file_;
    std::thread                      unmap_bg_thread_;
    std::vector<std::unique_ptr<gguf_tensor>> synth_tensors_;
    std::vector<std::vector<uint8_t>>         synth_bufs_;
    std::vector<std::string>         files_;
    uint64_t                         data_bytes_ = 0;
    bool                             mtp_ok_ = false;
    std::string                      mtp_note_;
};

}  // namespace nc
