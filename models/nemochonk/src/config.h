// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
#pragma once
#include "model_recipe.h"

namespace {
namespace cfg {
using namespace maya::recipe;

constexpr const char *architecture = "nemochonk";
constexpr const char *metadata_prefix = "nemochonk";
constexpr const char *metadata_keys[] = {
    "general.architecture",
    "tokenizer.ggml.pre",
    "nemochonk.block_count",
    "nemochonk.context_length",
    "nemochonk.embedding_length",
    "nemochonk.expert_count",
    "nemochonk.kv_format",
    "nemochonk.attention.head_count",
    "nemochonk.attention.head_count_kv",
    "nemochonk.attention.key_length",
    "nemochonk.expert_used_count",
    "nemochonk.feed_forward_length",
    "nemochonk.expert_shared_feed_forward_length",
    "nemochonk.hyper_connection.count",
    "nemochonk.rope.dimension_count",
    "nemochonk.attention.sliding_window",
    "nemochonk.vocab_size",
};

constexpr layer_recipe layers[] = {
    {mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, static_cast<uint8_t>(flag_moe | flag_hc)},
    {mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, static_cast<uint8_t>(flag_moe | flag_hc)},
    {mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, static_cast<uint8_t>(flag_moe | flag_hc)},
    {mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, static_cast<uint8_t>(flag_moe | flag_hc | flag_drafter_tap)},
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
    128,
    maya::recipe::cap_vision | maya::recipe::cap_mtp | maya::recipe::cap_parallel,
    layers,
    metadata_keys,
    7
};

}  // namespace cfg
}  // namespace
