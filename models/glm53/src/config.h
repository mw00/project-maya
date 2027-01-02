// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
#pragma once
#include "model_recipe.h"

namespace {
namespace cfg {
using namespace maya::recipe;

constexpr const char *architecture = "glm53";
constexpr const char *metadata_prefix = "glm53";
constexpr const char *metadata_keys[] = {
    "general.architecture",
    "tokenizer.ggml.pre",
    "glm53.block_count",
    "glm53.context_length",
    "glm53.embedding_length",
    "glm53.expert_count",
    "glm53.kv_format",
    "glm53.attention.head_count",
    "glm53.attention.head_count_kv",
    "glm53.attention.key_length",
    "glm53.expert_used_count",
    "glm53.feed_forward_length",
    "glm53.expert_shared_feed_forward_length",
    "glm53.hyper_connection.count",
    "glm53.rope.dimension_count",
    "glm53.attention.sliding_window",
    "glm53.vocab_size",
};

constexpr layer_recipe layers[] = {
    {mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8, static_cast<uint8_t>(flag_moe | flag_hc)},
    {mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8, static_cast<uint8_t>(flag_moe | flag_hc)},
    {mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8, static_cast<uint8_t>(flag_moe | flag_hc | flag_drafter_tap)},
    {mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8, static_cast<uint8_t>(flag_moe | flag_hc | flag_drafter_tap)},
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
    4,
    32,
    4096,
    64,
    maya::recipe::cap_vision | maya::recipe::cap_mtp | maya::recipe::cap_parallel,
    layers,
    metadata_keys,
    7
};

}  // namespace cfg
}  // namespace
