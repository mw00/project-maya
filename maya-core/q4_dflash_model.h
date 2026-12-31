// Spec: docs/maya-core/spec/modules.md
// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/SPEC.md
//
// The Qwen4 35B DFlash2 draft uses the target's embedding and output head.
// Geometry follows RadixArk/Qwen4-35B-A3B-Dflash2. The Gufo GGUF stores
// the input indices of the next layers, one past the target output indices.
#pragma once

#include "q4_gguf.h"

#include <algorithm>
#include <array>
#include <initializer_list>

namespace q4 {

namespace dflash_detail {

inline const gguf_tensor * checked(const gguf_tensor * t, const std::string & name,
                                    std::initializer_list<int64_t> shape) {
    if (!t) throw error("DFlash2: missing tensor " + name);
    if (t->n_dims != shape.size() || !std::equal(shape.begin(), shape.end(), t->ne))
        throw error("DFlash2: unexpected shape for " + name + " " + t->shape_str());
    const bool matrix = shape.size() == 2;
    const bool ok = matrix ? (t->type == T_Q4_K || t->type == T_Q6_K) : t->type == T_F32;
    if (!ok) throw error("DFlash2: unsupported type for " + name + " " + type_name(t->type));
    return t;
}

}  // namespace dflash_detail

class dflash_model {
    std::unique_ptr<gguf_model_file> file;

    template<class T>
    void require(const std::string & key, const T & expected) const {
        T value{};
        if (!file->get(key, value) || value != expected)
            throw error("DFlash2: missing or incompatible " + key);
    }

public:
    static constexpr int width = 2048, vocab = 248320, mask = 248077, window = 2048;
    static constexpr int heads = 16, kv_heads = 2, dim = 128, ffn = 6144;
    static constexpr int block = 8, rank = 256, top_k = 16, group = 16;
    static constexpr float theta = 10000000.0f, eps = 1e-6f;
    static constexpr std::array<int32_t, 5> taps = {20, 24, 28, 32, 36};

    struct layer {
        const gguf_tensor *attn_norm, *attn_conv_base, *attn_conv_proj;
        const gguf_tensor *q, *k, *v, *q_norm, *k_norm, *out;
        const gguf_tensor *ffn_norm, *ffn_conv_base, *ffn_conv_proj;
        const gguf_tensor *gate, *up, *down;
    };
    std::array<layer, taps.size()> layers;
    const gguf_tensor *fc, *enc_norm, *output_norm;
    const gguf_tensor *selector_hidden, *selector_predecessor, *selector_successor;

    explicit dflash_model(const std::string & path) : dflash_model(gguf_model_file::open_file(path)) {}

    explicit dflash_model(std::unique_ptr<gguf_model_file> opened) : file(std::move(opened)) {
        if (!file) throw error("DFlash2: null opened model file");
        require("general.architecture", std::string("dflash"));
        require("dflash.target_feature", std::string("hc_mixed"));
        require("dflash.block_count", int32_t(layers.size()));
        require("dflash.context_length", 1048576);
        require("dflash.embedding_length", width);
        require("dflash.feed_forward_length", ffn);
        require("dflash.attention.head_count", heads);
        require("dflash.attention.head_count_kv", kv_heads);
        require("dflash.attention.key_length", dim);
        require("dflash.attention.value_length", dim);
        require("dflash.rope.dimension_count", dim);
        require("dflash.rope.freq_base", theta);
        require("dflash.attention.layer_norm_rms_epsilon", eps);
        require("dflash.attention.causal", true);
        require("dflash.attention.sliding_window", window);
        require("dflash.block_size", block);
        require("dflash.conv_kernel_size", 2);
        require("dflash.conv_group_size", group);
        require("dflash.selector_rank", rank);
        require("dflash.selector_top_k", top_k);
        require("tokenizer.ggml.mask_token_id", mask);
        uint64_t n = 0;
        if (!file->arr_len("tokenizer.ggml.tokens", n) || n != vocab)
            throw error("DFlash2: unexpected vocabulary size");
        std::vector<int32_t> values;
        if (!file->get_arr("dflash.target_layers", values) ||
            !std::equal(values.begin(), values.end(), taps.begin(), taps.end()))
            throw error("DFlash2: incompatible target layers");
        if (!file->get_arr("dflash.attention.sliding_window_pattern", values) ||
            values != std::vector<int32_t>(layers.size(), 1))
            throw error("DFlash2: expected sliding attention on every layer");

        auto tensor = [&](const std::string & name, std::initializer_list<int64_t> shape) {
            return dflash_detail::checked(file->tensor(name), name, shape);
        };
        fc = tensor("fc.weight", {width * int64_t(taps.size()), width});
        enc_norm = tensor("enc.output_norm.weight", {width});
        output_norm = tensor("output_norm.weight", {width});
        selector_hidden = tensor("selector_hidden.weight", {width, rank});
        selector_predecessor = tensor("selector_predecessor.weight", {rank, vocab});
        selector_successor = tensor("selector_successor.weight", {rank, vocab});

        for (size_t i = 0; i < layers.size(); ++i) {
            auto & l = layers[i];
            const auto p = "blk." + std::to_string(i) + ".";
            constexpr int projection = width / group * 2 * 2;
            l.attn_norm = tensor(p + "attn_norm.weight", {width});
            l.attn_conv_base = tensor(p + "attn_conv_base", {width, 2, 2});
            l.attn_conv_proj = tensor(p + "attn_conv_proj.weight", {width, projection});
            l.q = tensor(p + "attn_q.weight", {width, heads * dim});
            l.k = tensor(p + "attn_k.weight", {width, kv_heads * dim});
            l.v = tensor(p + "attn_v.weight", {width, kv_heads * dim});
            l.q_norm = tensor(p + "attn_q_norm.weight", {dim});
            l.k_norm = tensor(p + "attn_k_norm.weight", {dim});
            l.out = tensor(p + "attn_output.weight", {heads * dim, width});
            l.ffn_norm = tensor(p + "ffn_norm.weight", {width});
            l.ffn_conv_base = tensor(p + "ffn_conv_base", {width, 2, 2});
            l.ffn_conv_proj = tensor(p + "ffn_conv_proj.weight", {width, projection});
            l.gate = tensor(p + "ffn_gate.weight", {width, ffn});
            l.up = tensor(p + "ffn_up.weight", {width, ffn});
            l.down = tensor(p + "ffn_down.weight", {ffn, width});
        }
    }
};

}  // namespace q4
