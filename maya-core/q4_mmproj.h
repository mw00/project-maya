// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
// Spec: docs/maya-core/SPEC.md
// Project Maya - Maya-Core
//
// The vision projector file ("mmproj") loader across all 6 vision-capable model families:
//   - qwen4moe  ("qwen3vl_merger"): Qwen3-VL ViT with 2x2 spatial merger & M-RoPE
//   - ik2       ("inkling2v"):      Inkling-2V ViT with split Q/K/V, LayerScale & 2x2 merger
//   - nemochonk ("pixtral" / "nemochonk" / "patch_merge"): Pixtral ViT with RMSNorm, SwiGLU & adapter
//   - glm53     ("glm4v" / "glm53_merger" / "glm5next" / "glm5-next" / "glm53" / "glm-dsa"): GLM-V / GLM-5.3 ViT
//   - ds4       ("moonvit" / "deepseek_vl" / "ds4_merger" / vision.json): MoonViT / SigLIP ViT with spatial merger
//   - hy4       ("hy_v4_flash"):    Hy4.1-Flash SigLIP ViT with RMSNorm, 2x2 conv & image_newline
//
// Weights remain mapped on host/disk (zero idle GPU VRAM) until VisionLender lends VRAM during encode_image.

#pragma once

#include "q4_gguf.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace q4 {

enum class mmproj_family : uint8_t {
    qwen3vl_merger = 0,  // qwen4moe
    inkling2v      = 1,  // ik2
    pixtral        = 2,  // nemochonk
    glm4v          = 3,  // glm53
    moonvit        = 4,  // ds4
    hy_v4_flash    = 5,  // hy4
};

const char * mmproj_family_name(mmproj_family f);

struct mmproj_hparams {
    std::string   projector;            // clip.projector_type / clip.vision.projector_type
    mmproj_family family         = mmproj_family::qwen3vl_merger;
    uint32_t      image_size     = 0;   // clip.vision.image_size: the pretraining size (informative)
    uint32_t      patch_size     = 0;   // clip.vision.patch_size
    uint32_t      n_embd         = 0;   // clip.vision.embedding_length: the ViT width
    uint32_t      n_ff           = 0;   // clip.vision.feed_forward_length
    uint32_t      n_layer        = 0;   // clip.vision.block_count
    uint32_t      n_head         = 0;   // clip.vision.attention.head_count
    uint32_t      d_head         = 0;   // clip.vision.attention.head_dim, else n_embd / n_head
    uint32_t      projection_dim = 0;   // clip.vision.projection_dim: the text width the converter saw (informative)
    float         eps            = 1e-6f;  // clip.vision.attention.layer_norm_epsilon
    float         rope_theta     = 10000.0f;  // 2D vision RoPE base frequency
    float         ffn_clamp      = 0.0f;   // clip.vision.ffn_clamp (0 = disabled; glm5next uses 10.0)
    float         image_mean[3]  = {0.0f, 0.0f, 0.0f};
    float         image_std[3]   = {1.0f, 1.0f, 1.0f};
    uint32_t      n_merge        = 2;   // clip.vision.spatial_merge_size (2 for GGUF towers, 3 for DS4 vision.json)

    // The picture's pixel budget: 8 and 4096 tokens of (patch_size * n_merge)^2 pixels; mmproj_options' token counts
    // override either end, as mtmd's --image-min-tokens / --image-max-tokens do. For hy_v4_flash, explicit
    // clip.vision.image_min_pixels / image_max_pixels keys are honoured when present.
    int32_t image_min_pixels = 0;
    int32_t image_max_pixels = 0;

    uint32_t n_pos_side  = 0;  // learned position embeddings grid side (0 when rotary-only e.g. Pixtral)
    uint32_t n_mm_hidden = 0;  // the merger's hidden width (rows of mm.0 / adapter w_in)
    uint32_t n_out       = 0;  // the merger's output width (mm.2 / adapter w_out)
    uint32_t n_deepstack = 0;  // layers with a deepstack merger (such a file is refused)

    bool use_rms_norm   = false;  // RMSNorm instead of LayerNorm in ViT blocks (Pixtral/NemoChonk)
    bool use_swiglu_ffn = false;  // SwiGLU FFN when gate_w is present (Pixtral/NemoChonk)
    bool use_2d_rope    = true;   // 2D vision M-RoPE on Q/K (false for SigLIP/hy_v4_flash)
    bool use_erf_gelu   = false;  // erf-GELU in projector (hy_v4_flash / Pixtral adapter)

    // Optional model-defined image special token ids (-1 when absent in mmproj GGUF).
    int32_t image_token_id       = -1;
    int32_t image_break_token_id = -1;
    int32_t image_end_token_id   = -1;

    bool     is_hy4_flash() const { return family == mmproj_family::hy_v4_flash; }
    bool     is_qwen3vl() const { return family == mmproj_family::qwen3vl_merger; }
    bool     is_pixtral() const { return family == mmproj_family::pixtral; }
    uint32_t factor() const { return patch_size * n_merge; }      // a picture's sides are multiples of this
    uint32_t n_mmproj_embd() const { return n_out * (1 + n_deepstack); }  // mtmd's row width
};

// One ViT block. Optional tensors are nullptr when absent (mtmd skips the operation then).
struct mmproj_layer {
    const gguf_tensor * ln1_w  = nullptr;  // [n_embd]            optional
    const gguf_tensor * ln1_b  = nullptr;  // [n_embd]            optional
    const gguf_tensor * qkv_w    = nullptr;  // [n_embd, 3*n_embd]  fused q | k | v (Qwen3-VL / GLM4V / MoonViT)
    const gguf_tensor * qkv_b    = nullptr;  // [3*n_embd]          optional
    const gguf_tensor * q_norm_w = nullptr;  // [d_head]            optional per-head Q RMSNorm (glm5next)
    const gguf_tensor * k_norm_w = nullptr;  // [d_head]            optional per-head K RMSNorm (glm5next)
    const gguf_tensor * q_w    = nullptr;  // [n_embd, n_embd]    split Q/K/V (Hy4 / Inkling2V / Pixtral / SigLIP)
    const gguf_tensor * q_b    = nullptr;  // [n_embd]            optional
    const gguf_tensor * k_w    = nullptr;  // [n_embd, n_embd]
    const gguf_tensor * k_b    = nullptr;  // [n_embd]            optional
    const gguf_tensor * v_w    = nullptr;  // [n_embd, n_embd]
    const gguf_tensor * v_b    = nullptr;  // [n_embd]            optional
    const gguf_tensor * o_w    = nullptr;  // [n_embd, n_embd]
    const gguf_tensor * o_b    = nullptr;  // [n_embd]            optional
    const gguf_tensor * ls1_w  = nullptr;  // [n_embd]            optional LayerScale 1 (Inkling2V)
    const gguf_tensor * ln2_w  = nullptr;  // [n_embd]            optional
    const gguf_tensor * ln2_b  = nullptr;  // [n_embd]            optional
    const gguf_tensor * gate_w = nullptr;  // [n_embd, n_ff]      optional SwiGLU gate (Pixtral/NemoChonk)
    const gguf_tensor * gate_b = nullptr;  // [n_ff]              optional
    const gguf_tensor * up_w   = nullptr;  // [n_embd, n_ff]
    const gguf_tensor * up_b   = nullptr;  // [n_ff]              optional
    const gguf_tensor * down_w = nullptr;  // [n_ff, n_embd]
    const gguf_tensor * down_b = nullptr;  // [n_embd]            optional
    const gguf_tensor * ls2_w  = nullptr;  // [n_embd]            optional LayerScale 2 (Inkling2V)
};

struct mmproj_tensors {
    const gguf_tensor * patch_w0       = nullptr;  // [ps, ps, 3, n_embd] or [3*ps*ps, n_embd]: Conv2D / Conv3D slice 0
    const gguf_tensor * patch_w1       = nullptr;  // [ps, ps, 3, n_embd]: second slice (Qwen3-VL; null for others)
    const gguf_tensor * patch_b        = nullptr;  // [n_embd] optional
    const gguf_tensor * pos_embd       = nullptr;  // [n_embd, n_pos_side^2] optional (null for rotary-only Pixtral)
    const gguf_tensor * class_embd     = nullptr;  // [n_embd] optional (Inkling2V; refused for Qwen3-VL)
    const gguf_tensor * class_pos_embd = nullptr;  // [n_embd] optional (Inkling2V)
    const gguf_tensor * pre_ln_w       = nullptr;  // [n_embd] optional
    const gguf_tensor * pre_ln_b       = nullptr;  // [n_embd] optional
    const gguf_tensor * post_ln_w      = nullptr;  // [n_embd] optional: merger's LayerNorm
    const gguf_tensor * post_ln_b      = nullptr;  // [n_embd] optional
    const gguf_tensor * mm_pre_norm_w  = nullptr;  // [n_embd] RMSNorm before 2x2 merge (hy_v4_flash / Pixtral)
    const gguf_tensor * patch_merger_w = nullptr;  // [4*n_embd, n_embd] or [2, 2, E, out] spatial merger
    const gguf_tensor * patch_merger_b = nullptr;  // [n_out] optional downsample bias (glm5next)
    const gguf_tensor * mm_fc_w        = nullptr;  // [n_out, n_out] optional merger linear (glm5next)
    const gguf_tensor * mm_post_norm_w = nullptr;  // [n_out] optional merger post-projection norm weight (glm5next)
    const gguf_tensor * mm_post_norm_b = nullptr;  // [n_out] optional merger post-projection norm bias (glm5next)
    const gguf_tensor * mm_gate_w      = nullptr;  // [n_out, n_mm_hidden] optional SwiGLU merger gate (glm5next)
    const gguf_tensor * mm_up_w        = nullptr;  // [n_out, n_mm_hidden] optional SwiGLU merger up (glm5next)
    const gguf_tensor * mm_down_w      = nullptr;  // [n_mm_hidden, n_out] optional SwiGLU merger down (glm5next)
    const gguf_tensor * mm0_w          = nullptr;  // [M*M*n_embd, n_mm_hidden], [n_embd, n_mm_hidden], or [2,2,E,H]
    const gguf_tensor * mm0_b          = nullptr;  // [n_mm_hidden] optional
    const gguf_tensor * mm2_w          = nullptr;  // [n_mm_hidden, n_out] or [1, 1, n_mm_hidden, n_out]
    const gguf_tensor * mm2_b          = nullptr;  // [n_out] optional
    const gguf_tensor * image_start    = nullptr;  // [n_out] optional start marker embedding (DS4 vision.json)
    const gguf_tensor * image_newline  = nullptr;  // [n_out] per-block-row newline token (hy_v4_flash / DS4 vision.json)
    const gguf_tensor * image_end      = nullptr;  // [n_out] optional end marker embedding (DS4 vision.json)
    std::vector<mmproj_layer> layers;
};

struct mmproj_options {
    uint32_t n_embd_text      = 0;  // the text model's n_embd: the rows must be this wide (0: not checked)
    int32_t  image_min_tokens = 0;  // > 0: the pixel budget's lower end in tokens (mtmd's --image-min-tokens)
    int32_t  image_max_tokens = 0;  // > 0: its upper end (mtmd's --image-max-tokens)
};

// Validates a DeepSeek-V4.1 vision.json manifest against the exact byte size of its sibling vision.bin.
// Enforces strict JSON syntax, duplicate-key rejection, bounded geometry, non-overlapping in-bounds
// BF16/F32 byte ranges, and required MoonViT vision.* + aligner.* tensor shapes.
bool validate_vision_json_manifest(const std::string & json_body,
                                   uint64_t            vision_bin_bytes,
                                   std::string &       err_out);

class mmproj {
public:
    ~mmproj();

    // Reads and checks an mmproj GGUF or a DeepSeek-V4.1 vision.json (+ sibling vision.bin).
    // Throws q4::error with a one-line message for the user.
    static std::unique_ptr<mmproj> load(const std::string & path, const mmproj_options & opt = {});
    // Loads directly from an already-opened (e.g. H3-verified handle) gguf_model_file without pathname re-open.
    static std::unique_ptr<mmproj> load_from_opened(std::unique_ptr<gguf_model_file> file,
                                                    const mmproj_options & opt = {});

    const mmproj_hparams &  hp() const { return hp_; }
    const mmproj_tensors &  w() const { return w_; }
    const gguf_model_file & file() const { return *file_; }
    bool                    has_gguf_file() const { return file_ != nullptr; }

    // Total weight bytes mapped on host/disk (0 bytes resident in GPU VRAM while idle).
    uint64_t weight_bytes() const;

    // one-line facts, for the engine's start-up lines
    std::vector<std::string> describe() const;
    // the weight types in use with their byte totals ("f16:812.3M f32:1.2M")
    std::string type_summary() const;

private:
    struct vision_bin_backing;
    mmproj() = default;

    std::unique_ptr<gguf_model_file>    file_;
    std::unique_ptr<vision_bin_backing> bin_backing_;
    mmproj_hparams                      hp_;
    mmproj_tensors                      w_;
};

}  // namespace q4
