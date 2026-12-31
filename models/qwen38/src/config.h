// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
#pragma once
#include "model_recipe.h"

namespace {
namespace cfg {
using namespace maya::recipe;

constexpr const char *architecture = "qwen38";
constexpr const char *metadata_prefix = "qwen38";
constexpr const char *metadata_keys[] = {
    "general.architecture",
    "tokenizer.ggml.pre",
    "qwen38.block_count",
    "qwen38.context_length",
    "qwen38.embedding_length",
    "qwen38.expert_count",
    "qwen38.kv_format",
    "qwen38.attention.head_count",
    "qwen38.attention.head_count_kv",
    "qwen38.attention.key_length",
    "qwen38.expert_used_count",
    "qwen38.feed_forward_length",
    "qwen38.expert_shared_feed_forward_length",
    "qwen38.hyper_connection.count",
    "qwen38.rope.dimension_count",
    "qwen38.attention.sliding_window",
    "qwen38.vocab_size",
};

constexpr layer_recipe layers[] = {
    {mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8, static_cast<uint8_t>(flag_moe | flag_drafter_tap)},
    {mixer_gqa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8, static_cast<uint8_t>(flag_moe | flag_ple)},
    {mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8, static_cast<uint8_t>(flag_moe)},
    {mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8, static_cast<uint8_t>(flag_moe)},
};
static_assert(sizeof(layers) / sizeof(layers[0]) == 4, "layer recipe length");

constexpr model_config_view view = {
    4,
    256,
    4,
    2,
    64,
    32,
    4,
    128,
    64,
    0,
    32,
    4096,
    128,
    maya::recipe::cap_vision | maya::recipe::cap_mtp | maya::recipe::cap_parallel,
    layers,
    metadata_keys,
    7
};

}  // namespace cfg
}  // namespace
