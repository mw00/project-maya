// Spec: docs/maya-core/spec/gguf-quant-blocks.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4_exl3_load.h - Clean-room multi-shard HuggingFace safetensors EXL3 directory
// descriptor & resolver exposing EXL3 checkpoints (e.g. DeepSeek-V4.1-Flash EXL3)
// through the standard q4::gguf_model_file view with lazy OS-level shard mapping.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace q4 {

class gguf_model_file;

enum exl3_codebook_id : uint8_t {
    EXL3_CB_3INST = 0,
    EXL3_CB_MCG   = 1,
    EXL3_CB_MUL1  = 2,
};

// One contiguous EXL3 trellis matrix piece (trellis + suh + svh).
struct exl3_piece {
    const uint8_t  * trellis       = nullptr;  // mapped [K/16, N/16, 4*k2] uint32 words
    const uint16_t * suh           = nullptr;  // mapped FP16[K] input Hadamard scales
    const uint16_t * svh           = nullptr;  // mapped FP16[N] output Hadamard scales
    uint32_t         trellis_part  = 0;
    uint64_t         trellis_off   = 0;
    uint64_t         trellis_bytes = 0;
    uint32_t         suh_part      = 0;
    uint64_t         suh_off       = 0;
    uint32_t         svh_part      = 0;
    uint64_t         svh_off       = 0;
    uint32_t         k2            = 0;        // 2 * bits-per-weight (e.g. 6=3bpw, 7=3.5bpw, 8=4bpw, 12=6bpw)
    uint8_t          codebook      = EXL3_CB_MUL1;
};

// Descriptor attached to gguf_tensor::exl3 when gguf_tensor::type == T_EXL3.
// Represents either a single 2D matrix (n_slices == 1), a grouped projection
// (e.g. ds4 attn_output_a with n_slices == o_groups), or a 3D routed expert stack
// (n_slices == n_expert).
struct exl3_tensor_desc {
    uint32_t                n_in     = 0;  // K (multiple of 128)
    uint32_t                n_out    = 0;  // per-slice N (multiple of 128)
    uint32_t                n_slices = 1;  // 1, o_groups, or n_expert
    uint32_t                k2       = 0;  // common k2 (0 if mixed across slices)
    uint8_t                 codebook = EXL3_CB_MUL1;
    std::vector<exl3_piece> pieces;
};

// Zero-copy view of a plain (BF16/F16/F32/...) tensor inside a mapped EXL3 or sibling shard.
// Pointers remain valid for the lifetime of the owning gguf_model_file.
struct exl3_plain_tensor {
    std::string          name;
    uint32_t             ggml_type = 0;
    uint32_t             part      = 0;
    uint64_t             file_off  = 0;
    uint64_t             nbytes    = 0;
    const uint8_t      * data      = nullptr;
    std::vector<int64_t> shape;  // PyTorch order as stored in safetensors

    bool valid() const noexcept { return data != nullptr && nbytes > 0u; }
};

// Either an EXL3 trellis matrix (exl3 != nullptr) or an unquantized weight (plain.valid()).
struct exl3_matrix_ref {
    const exl3_tensor_desc * exl3 = nullptr;
    exl3_plain_tensor        plain;

    bool valid() const noexcept { return exl3 != nullptr || plain.valid(); }
    bool is_exl3() const noexcept { return exl3 != nullptr; }
};

// Policy parsed from DS4_MTP_QUANT for compacting / re-quantizing MTP routed experts.
struct exl3_mtp_quant_policy {
    bool        requested = false;
    uint32_t    ggml_type = 0;  // T_EXL3 when !requested; T_MXFP4/T_Q2_K/T_IQ2_*/T_IQ3_*/T_Q3_K/T_IQ4_XS otherwise
    std::string tag;
};

// One in-shard DeepSeek-V4.1 MTP (DSpark) drafter layer bound from mtp.<index>.*.
struct exl3_mtp_layer_desc {
    uint32_t                       index = 0;
    exl3_plain_tensor              attn_norm;
    exl3_plain_tensor              ffn_norm;
    exl3_plain_tensor              hc_attn_fn;
    exl3_plain_tensor              hc_attn_base;
    exl3_plain_tensor              hc_attn_scale;
    exl3_plain_tensor              hc_ffn_fn;
    exl3_plain_tensor              hc_ffn_base;
    exl3_plain_tensor              hc_ffn_scale;
    exl3_matrix_ref                attn_q_a;
    exl3_plain_tensor              attn_q_a_norm;
    exl3_matrix_ref                attn_q_b;
    exl3_matrix_ref                attn_kv;
    exl3_plain_tensor              attn_kv_a_norm;
    exl3_plain_tensor              attn_sinks;
    exl3_matrix_ref                attn_output_a;
    exl3_matrix_ref                attn_output_b;
    exl3_matrix_ref                attn_output;
    exl3_plain_tensor              ffn_gate_inp;
    exl3_plain_tensor              exp_probs_b;
    exl3_plain_tensor              exp_probs_b_vl;
    exl3_matrix_ref                ffn_gate_shexp;
    exl3_matrix_ref                ffn_up_shexp;
    exl3_matrix_ref                ffn_down_shexp;
    uint32_t                       n_routed_experts = 0;
    const exl3_tensor_desc       * ffn_gate_exps    = nullptr;
    const exl3_tensor_desc       * ffn_up_exps      = nullptr;
    const exl3_tensor_desc       * ffn_down_exps    = nullptr;
    std::vector<exl3_plain_tensor> ffn_gate_exps_plain;
    std::vector<exl3_plain_tensor> ffn_up_exps_plain;
    std::vector<exl3_plain_tensor> ffn_down_exps_plain;
};

struct exl3_mtp_bundle {
    uint32_t                         n_layers = 0;
    exl3_mtp_quant_policy            quant_policy;
    exl3_matrix_ref                  main_proj;
    exl3_plain_tensor                main_norm;
    exl3_plain_tensor                final_norm;
    exl3_plain_tensor                markov_embed;
    exl3_plain_tensor                markov_head;
    exl3_plain_tensor                confidence_weight;
    exl3_plain_tensor                confidence_bias;
    std::vector<exl3_mtp_layer_desc> layers;

    bool present() const noexcept { return n_layers > 0u; }
};

// One in-shard DeepSeek-V4.1 vision encoder block bound from vision.blocks.<index>.*.
struct exl3_vision_block_desc {
    uint32_t          index = 0;
    exl3_plain_tensor norm1;
    exl3_plain_tensor norm2;
    exl3_plain_tensor attn_qkv_weight;
    exl3_plain_tensor attn_qkv_bias;
    exl3_plain_tensor attn_out_weight;
    exl3_plain_tensor attn_out_bias;
    exl3_plain_tensor mlp_w1_weight;    // fused [2*inter, dim]
    exl3_plain_tensor mlp_gate_weight;  // split fallback [inter, dim]
    exl3_plain_tensor mlp_up_weight;    // split fallback [inter, dim]
    exl3_plain_tensor mlp_w2_weight;    // [dim, inter]
};

struct exl3_vision_bundle {
    uint32_t                            n_layers          = 0;
    uint32_t                            hidden_size       = 0;
    uint32_t                            num_heads         = 0;
    uint32_t                            intermediate_size = 0;
    uint32_t                            patch_size        = 0;
    uint32_t                            downsample_ratio  = 0;
    uint32_t                            max_image_tokens  = 0;
    uint32_t                            out_dim           = 0;
    int32_t                             image_token_id    = -1;
    float                               rope_theta        = 10000.0f;
    uint64_t                            min_pixels        = 0;
    uint32_t                            max_wh_ratio      = 0;
    exl3_plain_tensor                   patch_embed_weight;
    exl3_plain_tensor                   patch_embed_bias;
    exl3_plain_tensor                   norm_weight;
    exl3_plain_tensor                   aligner_w1_weight;
    exl3_plain_tensor                   aligner_w1_bias;
    exl3_plain_tensor                   aligner_w2_weight;
    exl3_plain_tensor                   aligner_w2_bias;
    exl3_plain_tensor                   image_start;
    exl3_plain_tensor                   image_newline;
    exl3_plain_tensor                   image_end;
    std::vector<exl3_vision_block_desc> blocks;

    bool present() const noexcept { return n_layers > 0u && patch_embed_weight.valid(); }
};

// Bound Engram-BF16 table metadata (tables are also exposed as blk.<layer_id>.engram_embd.weight).
struct exl3_engram_layer_binding {
    uint32_t          layer_id           = 0;
    uint32_t          shard_part         = 0;
    bool              from_sibling_shard = false;
    std::string       shard_rel_path;
    exl3_plain_tensor embed_weight;
    exl3_plain_tensor embed_scale;
    exl3_plain_tensor q_weight;
    exl3_plain_tensor k_weight;
    exl3_plain_tensor gate_weight;
};

struct exl3_engram_bundle {
    std::vector<std::string>               sibling_shards;
    std::vector<exl3_engram_layer_binding> layers;

    bool has_bound_tables() const noexcept { return !layers.empty(); }
};

// Complete companion tensor bindings (in-shard MTP, vision/aligner, and sibling Engram-BF16).
struct exl3_companions_desc {
    exl3_mtp_bundle    mtp;
    exl3_vision_bundle vision;
    exl3_engram_bundle engram;
};

// Returns true when `path` is a HuggingFace multi-shard safetensors EXL3 checkpoint
// directory (or points to config.json / model.safetensors.index.json / model.safetensors
// inside one) and writes the resolved directory path to `dir_out`.
bool exl3_safetensors_resolve_dir(const std::string & path, std::string & dir_out);

// Parse a DS4_MTP_QUANT specification string.
// Returns true when valid (empty or off-token when allow_off, or a supported target type).
// Returns false and writes a diagnostic into err_out when unsupported.
bool exl3_parse_mtp_quant(const char * spec, bool allow_off, exl3_mtp_quant_policy & out,
                          std::string * err_out = nullptr);

// Populate `out` with zero-copy companion bindings (in-shard mtp.*, vision.*/aligner.*,
// and sibling Engram-BF16 shards) for an EXL3 safetensors gguf_model_file.
// Returns false for non-EXL3 models.
bool exl3_inspect_companions(const gguf_model_file & model, exl3_companions_desc & out);

}  // namespace q4
