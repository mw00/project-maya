// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
#pragma once
#include "model_recipe.h"

namespace {
namespace cfg {
using namespace maya::recipe;

constexpr const char *architecture = "deepseek4";
constexpr const char *metadata_prefix = "ds4";
constexpr const char *metadata_keys[] = {
    "general.architecture",
    "tokenizer.ggml.pre",
    "ds4.block_count",
    "ds4.context_length",
    "ds4.embedding_length",
    "ds4.expert_count",
    "ds4.kv_format",
    "ds4.attention.head_count",
    "ds4.attention.head_count_kv",
    "ds4.attention.key_length",
    "ds4.expert_used_count",
    "ds4.feed_forward_length",
    "ds4.expert_shared_feed_forward_length",
    "ds4.hyper_connection.count",
    "ds4.rope.dimension_count",
    "ds4.attention.sliding_window",
    "ds4.vocab_size",
};

constexpr layer_recipe layers[] = {
    {mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4, static_cast<uint8_t>(flag_moe | flag_engram)},
    {mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4, static_cast<uint8_t>(flag_moe)},
    {mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4, static_cast<uint8_t>(flag_moe | flag_engram)},
    {mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4, static_cast<uint8_t>(flag_moe | flag_drafter_tap)},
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
