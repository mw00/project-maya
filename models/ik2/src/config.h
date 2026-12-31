// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
#pragma once
#include "model_recipe.h"

namespace {
namespace cfg {
using namespace maya::recipe;

constexpr const char *architecture = "inkling2";
constexpr const char *metadata_prefix = "ik2";
constexpr const char *metadata_keys[] = {
    "general.architecture",
    "tokenizer.ggml.pre",
    "ik2.block_count",
    "ik2.context_length",
    "ik2.embedding_length",
    "ik2.expert_count",
    "ik2.kv_format",
    "ik2.attention.head_count",
    "ik2.attention.head_count_kv",
    "ik2.attention.key_length",
    "ik2.expert_used_count",
    "ik2.feed_forward_length",
    "ik2.expert_shared_feed_forward_length",
    "ik2.hyper_connection.count",
    "ik2.rope.dimension_count",
    "ik2.attention.sliding_window",
    "ik2.vocab_size",
};

constexpr layer_recipe layers[] = {
    {mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, static_cast<uint8_t>(flag_moe | flag_swa_sinks | flag_rel_bias)},
    {mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, static_cast<uint8_t>(flag_moe | flag_swa_sinks | flag_rel_bias | flag_l2_clip)},
    {mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, static_cast<uint8_t>(flag_moe | flag_drafter_tap)},
    {mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, static_cast<uint8_t>(flag_moe | flag_swa_sinks)},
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
    64,
    maya::recipe::cap_vision | maya::recipe::cap_parallel,
    layers,
    metadata_keys,
    7
};

}  // namespace cfg
}  // namespace
