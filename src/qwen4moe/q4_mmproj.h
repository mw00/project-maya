// Project Maya - qwen4moe
//
// The vision projector file ("mmproj") of a Qwen4 model: the Qwen3-VL ViT with its 2x2 patch merger, as the
// converter writes it (convert_hf_to_gguf.py --mmproj; the PR's Qwen4ExpVisionModel is an unmodified
// Qwen3VLVisionModel). It is read with the engine's own GGUF reader (q4_gguf): the clip.* / clip.vision.* keys and
// every tensor the tower uses, each checked against the shape the tower needs. q4_vision runs the tower.
//
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - tools/mtmd/mtmd-model.cpp (load_hparams for
// PROJECTOR_TYPE_QWEN3VL, load_tensors, n_mmproj_embd), tools/mtmd/mtmd.cpp (the row width checked against the text
// model), tools/mtmd/models/qwen3vl.cpp (which tensors the graph needs), conversion/qwen3vl.py (keys, names, types).
//
// Refusals (q4::error, one line each, meant for the user; pictures are then off for the model):
//   - not an mmproj, no vision encoder, or a projector other than "qwen3vl_merger";
//   - deepstack layers (v.deepstack.N.*), or rows whose width is not the text model's n_embd. A Qwen3-VL mmproj's
//     rows are mm.2.bias wide times (1 + deepstack layers); at c1ba741d a qwen4exp model takes n_embd-wide rows,
//     so llama.cpp refuses such a file too (plan 2.2c);
//   - keys or tensors that are missing or have the wrong shape, an FFN activation other than GELU (the converter
//     always writes clip.use_gelu), a spatial merge other than 2, a non-square position-embedding grid.

#pragma once

#include "q4_gguf.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace q4 {

struct mmproj_hparams {
    std::string projector;            // clip.projector_type (or clip.vision.projector_type): "qwen3vl_merger"
    uint32_t    image_size     = 0;   // clip.vision.image_size: the pretraining size (informative)
    uint32_t    patch_size     = 0;   // clip.vision.patch_size
    uint32_t    n_embd         = 0;   // clip.vision.embedding_length: the ViT width
    uint32_t    n_ff           = 0;   // clip.vision.feed_forward_length
    uint32_t    n_layer        = 0;   // clip.vision.block_count
    uint32_t    n_head         = 0;   // clip.vision.attention.head_count
    uint32_t    d_head         = 0;   // clip.vision.attention.head_dim, else n_embd / n_head
    uint32_t    projection_dim = 0;   // clip.vision.projection_dim: the text width the converter saw (informative)
    float       eps            = 1e-6f;  // clip.vision.attention.layer_norm_epsilon
    float       image_mean[3]  = {0.0f, 0.0f, 0.0f};
    float       image_std[3]   = {1.0f, 1.0f, 1.0f};
    uint32_t    n_merge        = 2;   // clip.vision.spatial_merge_size (absent: 2; anything else is refused)

    // The picture's pixel budget: 8 and 4096 tokens of (patch_size * n_merge)^2 pixels; mmproj_options' token counts
    // override either end, as mtmd's --image-min-tokens / --image-max-tokens do. Like mtmd's Qwen3-VL case, the
    // clip.vision.image_min_pixels / image_max_pixels keys are not read.
    int32_t image_min_pixels = 0;
    int32_t image_max_pixels = 0;

    uint32_t n_pos_side  = 0;  // the learned position embeddings form an n_pos_side x n_pos_side grid
    uint32_t n_mm_hidden = 0;  // the merger's hidden width (rows of mm.0)
    uint32_t n_out       = 0;  // the merger's output width (mm.2.bias)
    uint32_t n_deepstack = 0;  // layers with a deepstack merger (such a file is refused)

    uint32_t factor() const { return patch_size * n_merge; }      // a picture's sides are multiples of this
    uint32_t n_mmproj_embd() const { return n_out * (1 + n_deepstack); }  // mtmd's row width
};

// One ViT block. Optional tensors are nullptr when absent (mtmd skips the operation then).
struct mmproj_layer {
    const gguf_tensor * ln1_w  = nullptr;  // [n_embd]            optional
    const gguf_tensor * ln1_b  = nullptr;  // [n_embd]            optional
    const gguf_tensor * qkv_w  = nullptr;  // [n_embd, 3*n_embd]  q | k | v, each n_head x d_head
    const gguf_tensor * qkv_b  = nullptr;  // [3*n_embd]
    const gguf_tensor * o_w    = nullptr;  // [n_embd, n_embd]
    const gguf_tensor * o_b    = nullptr;  // [n_embd]            optional
    const gguf_tensor * ln2_w  = nullptr;  // [n_embd]            optional
    const gguf_tensor * ln2_b  = nullptr;  // [n_embd]            optional
    const gguf_tensor * up_w   = nullptr;  // [n_embd, n_ff]
    const gguf_tensor * up_b   = nullptr;  // [n_ff]              optional
    const gguf_tensor * down_w = nullptr;  // [n_ff, n_embd]
    const gguf_tensor * down_b = nullptr;  // [n_embd]            optional
};

struct mmproj_tensors {
    const gguf_tensor * patch_w0  = nullptr;  // [ps, ps, 3, n_embd]: the Conv3D kernel's first temporal slice
    const gguf_tensor * patch_w1  = nullptr;  // [ps, ps, 3, n_embd]: its second slice (v.patch_embd.weight.1)
    const gguf_tensor * patch_b   = nullptr;  // [n_embd]
    const gguf_tensor * pos_embd  = nullptr;  // [n_embd, n_pos_side^2], row = y * n_pos_side + x
    const gguf_tensor * pre_ln_w  = nullptr;  // [n_embd] optional (absent in Qwen3-VL)
    const gguf_tensor * pre_ln_b  = nullptr;
    const gguf_tensor * post_ln_w = nullptr;  // [n_embd] optional: the merger's LayerNorm, before the 2x2 shuffle
    const gguf_tensor * post_ln_b = nullptr;
    const gguf_tensor * mm0_w     = nullptr;  // [4*n_embd, n_mm_hidden]
    const gguf_tensor * mm0_b     = nullptr;  // [n_mm_hidden]
    const gguf_tensor * mm2_w     = nullptr;  // [n_mm_hidden, n_out]
    const gguf_tensor * mm2_b     = nullptr;  // [n_out]
    std::vector<mmproj_layer> layers;
};

struct mmproj_options {
    uint32_t n_embd_text      = 0;  // the text model's n_embd: the rows must be this wide (0: not checked)
    int32_t  image_min_tokens = 0;  // > 0: the pixel budget's lower end in tokens (mtmd's --image-min-tokens)
    int32_t  image_max_tokens = 0;  // > 0: its upper end (mtmd's --image-max-tokens)
};

class mmproj {
public:
    // Reads and checks an mmproj GGUF. Throws q4::error with a one-line message for the user.
    static std::unique_ptr<mmproj> load(const std::string & path, const mmproj_options & opt = {});

    const mmproj_hparams &  hp() const { return hp_; }
    const mmproj_tensors &  w() const { return w_; }
    const gguf_model_file & file() const { return *file_; }

    // one-line facts, for the engine's start-up lines
    std::vector<std::string> describe() const;
    // the weight types in use with their byte totals ("f16:812.3M f32:1.2M")
    std::string type_summary() const;

private:
    mmproj() = default;

    std::unique_ptr<gguf_model_file> file_;
    mmproj_hparams                   hp_;
    mmproj_tensors                   w_;
};

}  // namespace q4
