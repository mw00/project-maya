// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
#pragma once
#include "model_recipe.h"

namespace {
namespace cfg {
using namespace maya::recipe;

constexpr const char *architecture = "minimax_m3";
constexpr const char *metadata_prefix = "mm3";
constexpr const char *metadata_keys[] = {
    "general.architecture",
    "tokenizer.ggml.pre",
    "mm3.block_count",
    "mm3.context_length",
    "mm3.embedding_length",
    "mm3.expert_count",
    "mm3.kv_format",
    "mm3.attention.head_count",
    "mm3.attention.head_count_kv",
    "mm3.attention.key_length",
    "mm3.expert_used_count",
    "mm3.feed_forward_length",
    "mm3.expert_shared_feed_forward_length",
    "mm3.hyper_connection.count",
    "mm3.rope.dimension_count",
    "mm3.attention.sliding_window",
    "mm3.vocab_size",
};

constexpr layer_recipe layers[] = {
    {mixer_msa, MAYA_NORM_GEMMA_RMS, MAYA_EPI_SWIGLU_OAI, MAYA_KV_FP4_HADAMARD, static_cast<uint8_t>(flag_moe)},
    {mixer_msa, MAYA_NORM_GEMMA_RMS, MAYA_EPI_SWIGLU_OAI, MAYA_KV_FP4_HADAMARD, static_cast<uint8_t>(flag_moe)},
    {mixer_msa, MAYA_NORM_GEMMA_RMS, MAYA_EPI_SWIGLU_OAI, MAYA_KV_FP4_HADAMARD, static_cast<uint8_t>(flag_moe)},
    {mixer_gqa, MAYA_NORM_GEMMA_RMS, MAYA_EPI_SWIGLU_OAI, MAYA_KV_FP4_HADAMARD, static_cast<uint8_t>(flag_moe | flag_drafter_tap)},
};
static_assert(sizeof(layers) / sizeof(layers[0]) == 4, "layer recipe length");

constexpr model_config_view view = {
    4,
    256,
    4,
    2,
    64,
    16,
    2,
    128,
    64,
    0,
    32,
    4096,
    128,
    maya::recipe::cap_vision | maya::recipe::cap_parallel,
    layers,
    metadata_keys,
    7
};

}  // namespace cfg
}  // namespace
