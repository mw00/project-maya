// Project Maya - nemochonk
//
// The vision projector file ("mmproj") of NemoChonk (Mistral 5 Nano 95B-A7B Preview): a 30-layer Pixtral-style ViT
// with 2D RoPE, SwiGLU FFN, pre-projector RMSNorm, 2x2 channel-major patch merger, and GELU-tanh vision-language
// adapter. Read via nc_gguf (mapped in place; zero VRAM allocated at load time).
#pragma once

#include "nc_gguf.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace nc {

struct mmproj_hparams {
    std::string projector;                                 // "nemochonk", "patch_merge" or "pixtral"
    uint32_t    image_size         = 1540;                 // max_image_size (pixels per side)
    uint32_t    patch_size         = 14;                   // raw patch side (pixels)
    uint32_t    spatial_merge_size = 2;                    // 2x2 spatial patch merger
    uint32_t    n_channels         = 3;                    // RGB
    uint32_t    n_embd             = 2048;                 // ViT hidden_size
    uint32_t    n_ff               = 6144;                 // ViT intermediate_size
    uint32_t    n_layer            = 30;                   // ViT num_hidden_layers
    uint32_t    n_head             = 16;                   // ViT num_attention_heads
    uint32_t    d_head             = 128;                  // n_embd / n_head
    uint32_t    n_out              = 3072;                 // text model embedding dim (projection_dim)
    float       rope_theta         = 10000.0f;             // 2D RoPE frequency base
    float       eps                = 1e-5f;                // RMSNorm epsilon
    bool        pre_proj_norm      = true;                 // add_pre_mm_projector_layer_norm
    bool        adapter_bias       = false;                // vision_language_adapter bias
    bool        gelu_tanh          = true;                 // projector_gelu_tanh_approximate
    int32_t     image_token_id     = 10;                   // [IMG]
    int32_t     image_break_id     = 12;                   // [IMG_BREAK]
    int32_t     image_end_id       = 13;                   // [IMG_END]
    float       image_mean[3]      = {0.48145466f, 0.4578275f, 0.40821073f};
    float       image_std[3]       = {0.26862954f, 0.26130258f, 0.27577711f};

    uint32_t factor() const { return patch_size * spatial_merge_size; }
};

struct mmproj_layer {
    const gguf_tensor * attn_norm = nullptr;  // [n_embd]
    const gguf_tensor * wq        = nullptr;  // [n_embd, n_embd]
    const gguf_tensor * wk        = nullptr;  // [n_embd, n_embd]
    const gguf_tensor * wv        = nullptr;  // [n_embd, n_embd]
    const gguf_tensor * wo        = nullptr;  // [n_embd, n_embd]
    const gguf_tensor * ffn_norm  = nullptr;  // [n_embd]
    const gguf_tensor * w1        = nullptr;  // [n_embd, n_ff] (gate)
    const gguf_tensor * w2        = nullptr;  // [n_ff, n_embd] (down)
    const gguf_tensor * w3        = nullptr;  // [n_embd, n_ff] (up)
};

struct mmproj_tensors {
    const gguf_tensor * patch_conv     = nullptr;  // [ps, ps, 3, n_embd] or [3*ps*ps, n_embd]
    const gguf_tensor * ln_pre         = nullptr;  // [n_embd]
    const gguf_tensor * pre_proj_norm  = nullptr;  // [n_embd] optional
    const gguf_tensor * patch_merger   = nullptr;  // [n_embd * merge^2, n_embd] optional
    const gguf_tensor * adapter_w_in   = nullptr;  // [n_embd, n_out]
    const gguf_tensor * adapter_b_in   = nullptr;  // [n_out] optional
    const gguf_tensor * adapter_w_out  = nullptr;  // [n_out, n_out]
    const gguf_tensor * adapter_b_out  = nullptr;  // [n_out] optional
    std::vector<mmproj_layer> layers;
};

struct mmproj_options {
    uint32_t n_embd_text = 0;  // text model's n_embd; checked if > 0
};

class mmproj {
  public:
    static std::unique_ptr<mmproj> load(const std::string & path, const mmproj_options & opt = {});

    const mmproj_hparams &  hp() const { return hp_; }
    const mmproj_tensors &  w() const { return w_; }
    const gguf_model_file & file() const { return *file_; }

    std::string describe() const;

  private:
    mmproj() = default;

    std::unique_ptr<gguf_model_file> file_;
    mmproj_hparams                   hp_;
    mmproj_tensors                   w_;
};

}  // namespace nc
