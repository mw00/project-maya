// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
#pragma once
#include "model_recipe.h"

namespace {
namespace cfg {
using namespace maya::recipe;

constexpr const char *architecture = "ling3_2";
constexpr const char *metadata_prefix = "ling";
constexpr const char *metadata_keys[] = {
    "general.architecture",
    "tokenizer.ggml.pre",
    "ling.block_count",
    "ling.context_length",
    "ling.embedding_length",
    "ling.expert_count",
    "ling.kv_format",
    "ling.attention.head_count",
    "ling.attention.head_count_kv",
    "ling.attention.key_length",
    "ling.expert_used_count",
    "ling.feed_forward_length",
    "ling.expert_shared_feed_forward_length",
    "ling.hyper_connection.count",
    "ling.rope.dimension_count",
    "ling.attention.sliding_window",
    "ling.vocab_size",
};

constexpr layer_recipe layers[] = {
    {mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_F16, static_cast<uint8_t>(flag_moe)},
    {mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_F16, static_cast<uint8_t>(flag_moe)},
    {mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_F16, static_cast<uint8_t>(flag_moe)},
    {mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_F16, static_cast<uint8_t>(flag_moe)},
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
