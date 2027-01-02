// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
#pragma once
#include "model_recipe.h"

namespace {
namespace cfg {
using namespace maya::recipe;

constexpr const char *architecture = "hy4_flash";
constexpr const char *metadata_prefix = "hy4";
constexpr const char *metadata_keys[] = {
    "general.architecture",
    "tokenizer.ggml.pre",
    "hy4.block_count",
    "hy4.context_length",
    "hy4.embedding_length",
    "hy4.expert_count",
    "hy4.kv_format",
    "hy4.attention.head_count",
    "hy4.attention.head_count_kv",
    "hy4.attention.key_length",
    "hy4.expert_used_count",
    "hy4.feed_forward_length",
    "hy4.expert_shared_feed_forward_length",
    "hy4.hyper_connection.count",
    "hy4.rope.dimension_count",
    "hy4.attention.sliding_window",
    "hy4.vocab_size",
};

constexpr layer_recipe layers[] = {
    {mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, static_cast<uint8_t>(flag_moe | flag_engram | flag_hc | flag_swa_sinks | flag_rel_bias)},
    {mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, static_cast<uint8_t>(flag_moe | flag_hc)},
    {mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, static_cast<uint8_t>(flag_moe | flag_engram | flag_hc | flag_swa_sinks | flag_rel_bias | flag_l2_clip)},
    {mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8, static_cast<uint8_t>(flag_moe | flag_hc | flag_drafter_tap)},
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
