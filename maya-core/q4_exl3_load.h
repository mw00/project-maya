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

// Returns true when `path` is a HuggingFace multi-shard safetensors EXL3 checkpoint
// directory (or points to config.json / model.safetensors.index.json / model.safetensors
// inside one) and writes the resolved directory path to `dir_out`.
bool exl3_safetensors_resolve_dir(const std::string & path, std::string & dir_out);

}  // namespace q4
