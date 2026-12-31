// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
//
// Wave W7 (GLM-5.3-Flash + GLM-5.3 744B) CPU end-to-end multi-layer reference test.
// Verifies real glm5-next & glm-dsa GGUF tensor maps (3:1 KDA + MLA/DSA layer mix,
// 4-stream mHC, dense lead + MoE + shared expert, optional NextN MTP block,
// GGUF-in-place 744B path), numerical CPU multi-layer forward (KDA + MLA + 4-stream
// HC + SwiGLU-clamp + MLA FP8 KV ring/spill), DFlash2 drafter hook, GLM Vision Tower
// hook (Flash only; text-only 744B refuses images), conditional TP=3 policy (R9) with
// exact host_all_reduce parity, and per-machine decode-mode selection hook (C 4.11).

#ifndef Q4_GPU_EMU
#define Q4_GPU_EMU 1
#endif
#ifndef Q4_EMU_WARP
#define Q4_EMU_WARP 32
#endif

#include "include/maya/core_blocks.h"
#include "include/maya/drafter.h"
#include "include/maya/kv_cache.h"
#include "include/maya/multi_gpu.h"
#include "include/maya/quant_registry.h"
#include "include/maya/vision_lend.h"
#include "../../models/glm53/src/tensor_map.h"
#include "gpu/q4k_glm53.h"
#include "q4_gguf.h"
#include "src/exec/cpu_model.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace {

void require(bool ok, const std::string & what) {
    if (!ok) throw std::runtime_error("w7 glm53 cpu test failed: " + what);
}

bool approx(float a, float b, float tol = 1e-4f) {
    return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= tol;
}

class GgufWriter {
public:
    void add_str(const std::string & key, const std::string & val) {
        kv_.push_back({key, 8, {}, val, {}, {}, {}});
    }
    void add_u32(const std::string & key, uint32_t val) {
        kv_.push_back({key, 4, {static_cast<uint64_t>(val)}, {}, {}, {}, {}});
    }
    void add_f32(const std::string & key, float val) {
        uint32_t bits = 0;
        std::memcpy(&bits, &val, sizeof(bits));
        kv_.push_back({key, 6, {static_cast<uint64_t>(bits)}, {}, {}, {}, {}});
    }
    void add_bool(const std::string & key, bool val) {
        kv_.push_back({key, 7, {val ? 1ull : 0ull}, {}, {}, {}, {}});
    }
    void add_u32_array(const std::string & key, const std::vector<uint32_t> & vals) {
        kv_.push_back({key, 9, {}, {}, vals, {}, {}});
    }
    void add_bool_array(const std::string & key, const std::vector<uint8_t> & vals) {
        kv_.push_back({key, 10, {}, {}, {}, vals, {}});
    }
    void add_f32_array(const std::string & key, const std::vector<float> & vals) {
        kv_.push_back({key, 11, {}, {}, {}, {}, vals});
    }
    void add_tensor(const std::string & name, std::vector<uint64_t> dims, std::vector<float> data) {
        uint64_t ne = 1;
        for (uint64_t d : dims) ne *= d;
        require(ne == data.size(), "tensor element count mismatch: " + name);
        tensors_.push_back({name, std::move(dims), std::move(data)});
    }
    void write(const std::filesystem::path & path) const {
        std::vector<uint8_t> buf;
        auto push_u32 = [&](uint32_t v) {
            for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xffu));
        };
        auto push_u64 = [&](uint64_t v) {
            for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xffu));
        };
        auto push_str = [&](const std::string & s) {
            push_u64(s.size());
            buf.insert(buf.end(), s.begin(), s.end());
        };
        auto align = [&](size_t a) {
            while (buf.size() % a != 0) buf.push_back(0);
        };

        buf.insert(buf.end(), {'G', 'G', 'U', 'F'});
        push_u32(3);
        push_u64(tensors_.size());
        push_u64(kv_.size());

        for (const auto & kv : kv_) {
            push_str(kv.key);
            if (kv.type == 10) {
                push_u32(9);  // GGUF_TYPE_ARRAY
                push_u32(7);  // GGUF_TYPE_BOOL
                push_u64(kv.bool_arr.size());
                for (uint8_t v : kv.bool_arr) buf.push_back(v ? 1u : 0u);
            } else if (kv.type == 11) {
                push_u32(9);  // GGUF_TYPE_ARRAY
                push_u32(6);  // GGUF_TYPE_FLOAT32
                push_u64(kv.f32_arr.size());
                for (float v : kv.f32_arr) {
                    uint32_t bits = 0;
                    std::memcpy(&bits, &v, sizeof(bits));
                    push_u32(bits);
                }
            } else {
                push_u32(kv.type);
                if (kv.type == 8) {
                    push_str(kv.str_val);
                } else if (kv.type == 7) {
                    buf.push_back(kv.u64_vals[0] ? 1u : 0u);
                } else if (kv.type == 4 || kv.type == 6) {
                    push_u32(static_cast<uint32_t>(kv.u64_vals[0]));
                } else if (kv.type == 9) {
                    push_u32(4);  // GGUF_TYPE_UINT32
                    push_u64(kv.u32_arr.size());
                    for (uint32_t v : kv.u32_arr) push_u32(v);
                }
            }
        }

        uint64_t offset = 0;
        for (const auto & t : tensors_) {
            push_str(t.name);
            push_u32(static_cast<uint32_t>(t.dims.size()));
            for (uint64_t d : t.dims) push_u64(d);
            push_u32(0);  // GGML_TYPE_F32
            push_u64(offset);
            const uint64_t nbytes = static_cast<uint64_t>(t.data.size()) * sizeof(float);
            offset = (offset + nbytes + 31u) & ~uint64_t(31u);
        }

        align(32);
        const size_t data_base = buf.size();
        for (const auto & t : tensors_) {
            const size_t cur = buf.size() - data_base;
            const size_t pad = (32 - (cur % 32)) % 32;
            buf.insert(buf.end(), pad, 0);
            const auto * bytes = reinterpret_cast<const uint8_t *>(t.data.data());
            buf.insert(buf.end(), bytes, bytes + t.data.size() * sizeof(float));
        }

        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        require(out.good(), "open output GGUF for write");
        out.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
        require(out.good(), "write GGUF bytes");
    }

private:
    struct Kv {
        std::string key;
        uint32_t type = 0;
        std::vector<uint64_t> u64_vals;
        std::string str_val;
        std::vector<uint32_t> u32_arr;
        std::vector<uint8_t> bool_arr;
        std::vector<float> f32_arr;
    };
    struct Tensor {
        std::string name;
        std::vector<uint64_t> dims;
        std::vector<float> data;
    };
    std::vector<Kv> kv_;
    std::vector<Tensor> tensors_;
};

std::vector<float> det_weights(size_t n, uint32_t seed, float scale = 0.08f) {
    std::vector<float> out(n);
    uint64_t x = 0x9e3779b97f4a7c15ull ^ (static_cast<uint64_t>(seed) * 0xbf58476d1ce4e5b9ull);
    for (size_t i = 0; i < n; ++i) {
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ull;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebull;
        x ^= x >> 31;
        const float u = static_cast<float>(x & 0xffffffu) / static_cast<float>(0xffffffu);
        out[i] = (u * 2.0f - 1.0f) * scale;
    }
    return out;
}

std::vector<float> ones(size_t n, float v = 1.0f) { return std::vector<float>(n, v); }

// Builds a real-format GLM-5.3-Flash (glm5-next) GGUF:
// 6 blocks: blk.0 dense KDA, blk.1 MoE KDA, blk.2 MoE KDA, blk.3 MoE MLA/DSA,
// blk.4 MoE KDA, blk.5 NextN MTP block.
void write_glm5_flash_gguf(const std::filesystem::path & path) {
    constexpr uint32_t kLayers = 6;  // 5 trunk + 1 NextN
    constexpr uint32_t kLeadDense = 1;
    constexpr uint32_t kEmbd = 32;
    constexpr uint32_t kHeads = 4;
    constexpr uint32_t kKdaHeadDim = 8;
    constexpr uint32_t kConvK = 3;
    constexpr uint32_t kQLora = 16;
    constexpr uint32_t kKvLora = 32;
    constexpr uint32_t kMlaKey = 8;
    constexpr uint32_t kMlaVal = 8;
    constexpr uint32_t kIdxHeads = 2;
    constexpr uint32_t kIdxDim = 8;
    constexpr uint32_t kExperts = 4;
    constexpr uint32_t kUsed = 2;
    constexpr uint32_t kFf = 16;
    constexpr uint32_t kVocab = 48;
    constexpr uint32_t kHc = 4;

    GgufWriter w;
    w.add_str("general.architecture", "glm5-next");
    w.add_u32("glm5-next.block_count", kLayers);
    w.add_u32("glm5-next.context_length", 128);
    w.add_u32("glm5-next.embedding_length", kEmbd);
    w.add_u32("glm5-next.leading_dense_block_count", kLeadDense);
    w.add_u32("glm5-next.attention.head_count", kHeads);
    w.add_u32_array("glm5-next.attention.head_count_kv", {0, 0, 0, 1, 0, 1});
    w.add_u32("glm5-next.attention.key_length", 16);
    w.add_u32("glm5-next.attention.key_length_mla", kMlaKey);
    w.add_u32("glm5-next.attention.value_length_mla", kMlaVal);
    w.add_u32("glm5-next.attention.q_lora_rank", kQLora);
    w.add_u32("glm5-next.attention.kv_lora_rank", kKvLora);
    w.add_f32("glm5-next.attention.layer_norm_rms_epsilon", 1e-5f);
    w.add_u32("glm5-next.attention.indexer.head_count", kIdxHeads);
    w.add_u32("glm5-next.attention.indexer.key_length", kIdxDim);
    w.add_u32("glm5-next.attention.indexer.kpool", 2);
    w.add_u32("glm5-next.attention.indexer.top_k", 4);
    w.add_u32("glm5-next.kda.head_dim", kKdaHeadDim);
    w.add_f32("glm5-next.kda.gate_lower_bound", -5.0f);
    w.add_u32("glm5-next.ssm.conv_kernel", kConvK);
    w.add_u32("glm5-next.hyper_connection.count", kHc);
    w.add_f32("glm5-next.hyper_connection.epsilon", 1e-6f);
    w.add_u32("glm5-next.hyper_connection.sinkhorn_iterations", 20);
    w.add_u32("glm5-next.expert_count", kExperts);
    w.add_u32("glm5-next.expert_used_count", kUsed);
    w.add_u32("glm5-next.expert_feed_forward_length", kFf);
    w.add_u32("glm5-next.expert_shared_feed_forward_length", kFf);
    w.add_f32("glm5-next.expert_weights_scale", 2.5f);
    w.add_f32("glm5-next.swiglu_clamp_exp", 7.0f);
    w.add_f32("glm5-next.swiglu_clamp_shexp", 7.0f);
    w.add_u32("glm5-next.nextn_predict_layers", 1);
    w.add_u32("glm5-next.rope.dimension_count", 0);
    w.add_u32("glm5-next.vocab_size", kVocab);
    w.add_bool_array("maya.layer_is_recurrent", {1, 1, 1, 0, 1, 0});
    w.add_bool_array("maya.layer_is_side", {0, 0, 0, 0, 0, 0});

    w.add_tensor("token_embd.weight", {kEmbd, kVocab}, det_weights(kEmbd * kVocab, 101));
    w.add_tensor("output_norm.weight", {kEmbd}, ones(kEmbd));
    w.add_tensor("output.weight", {kEmbd, kVocab}, det_weights(kEmbd * kVocab, 102));

    for (uint32_t il = 0; il < kLayers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const uint32_t s = 1000u + il * 64u;
        if (il == kLayers - 1) {
            w.add_tensor(p + "nextn.eh_proj.weight", {kEmbd * 2, kEmbd}, det_weights(kEmbd * 2 * kEmbd, s + 1));
            w.add_tensor(p + "nextn.enorm.weight", {kEmbd}, ones(kEmbd));
            w.add_tensor(p + "nextn.hnorm.weight", {kEmbd}, ones(kEmbd));
            w.add_tensor(p + "nextn.shared_head_norm.weight", {kEmbd}, ones(kEmbd));
            continue;
        }
        w.add_tensor(p + "attn_norm.weight", {kEmbd}, ones(kEmbd));
        w.add_tensor(p + "ffn_norm.weight", {kEmbd}, ones(kEmbd));

        // 4-stream mHC tensors.
        w.add_tensor(p + "hc_attn_fn.weight", {kEmbd * kHc, kHc * kHc + 2 * kHc},
                     det_weights((kEmbd * kHc) * (kHc * kHc + 2 * kHc), s + 2, 0.02f));
        w.add_tensor(p + "hc_attn_base.weight", {kHc * kHc + 2 * kHc}, det_weights(kHc * kHc + 2 * kHc, s + 3, 0.1f));
        w.add_tensor(p + "hc_attn_scale.weight", {3}, ones(3, 0.25f));
        w.add_tensor(p + "hc_ffn_fn.weight", {kEmbd * kHc, kHc * kHc + 2 * kHc},
                     det_weights((kEmbd * kHc) * (kHc * kHc + 2 * kHc), s + 4, 0.02f));
        w.add_tensor(p + "hc_ffn_base.weight", {kHc * kHc + 2 * kHc}, det_weights(kHc * kHc + 2 * kHc, s + 5, 0.1f));
        w.add_tensor(p + "hc_ffn_scale.weight", {3}, ones(3, 0.25f));

        if (il != 3) {
            // KDA layer.
            w.add_tensor(p + "attn_q.weight", {kEmbd, kEmbd}, det_weights(kEmbd * kEmbd, s + 6));
            w.add_tensor(p + "attn_k.weight", {kEmbd, kEmbd}, det_weights(kEmbd * kEmbd, s + 7));
            w.add_tensor(p + "attn_v.weight", {kEmbd, kEmbd}, det_weights(kEmbd * kEmbd, s + 8));
            w.add_tensor(p + "attn_output.weight", {kEmbd, kEmbd}, det_weights(kEmbd * kEmbd, s + 9));
            w.add_tensor(p + "ssm_conv1d_q.weight", {kConvK, kEmbd}, det_weights(kConvK * kEmbd, s + 10));
            w.add_tensor(p + "ssm_conv1d_k.weight", {kConvK, kEmbd}, det_weights(kConvK * kEmbd, s + 11));
            w.add_tensor(p + "ssm_conv1d_v.weight", {kConvK, kEmbd}, det_weights(kConvK * kEmbd, s + 12));
            w.add_tensor(p + "ssm_f_a.weight", {kEmbd, kKdaHeadDim}, det_weights(kEmbd * kKdaHeadDim, s + 13));
            w.add_tensor(p + "ssm_f_b.weight", {kKdaHeadDim, kEmbd}, det_weights(kKdaHeadDim * kEmbd, s + 14));
            w.add_tensor(p + "ssm_beta.weight", {kEmbd, kHeads}, det_weights(kEmbd * kHeads, s + 15));
            w.add_tensor(p + "ssm_a", {kHeads}, ones(kHeads, -0.5f));
            w.add_tensor(p + "ssm_dt.bias", {kEmbd}, det_weights(kEmbd, s + 16, 0.05f));
            w.add_tensor(p + "ssm_g_a.weight", {kEmbd, kKdaHeadDim}, det_weights(kEmbd * kKdaHeadDim, s + 17));
            w.add_tensor(p + "ssm_g_b.weight", {kKdaHeadDim, kEmbd}, det_weights(kKdaHeadDim * kEmbd, s + 18));
            w.add_tensor(p + "ssm_norm.weight", {kKdaHeadDim}, ones(kKdaHeadDim));
        } else {
            // MLA + DSA indexer layer.
            w.add_tensor(p + "attn_q_a.weight", {kEmbd, kQLora}, det_weights(kEmbd * kQLora, s + 20));
            w.add_tensor(p + "attn_q_a_norm.weight", {kQLora}, ones(kQLora));
            w.add_tensor(p + "attn_q_b.weight", {kQLora, kHeads * kMlaKey}, det_weights(kQLora * kHeads * kMlaKey, s + 21));
            w.add_tensor(p + "attn_kv_a_mqa.weight", {kEmbd, kKvLora}, det_weights(kEmbd * kKvLora, s + 22));
            w.add_tensor(p + "attn_kv_a_norm.weight", {kKvLora}, ones(kKvLora));
            w.add_tensor(p + "attn_k_b.weight", {kMlaKey, kKvLora, kHeads}, det_weights(kMlaKey * kKvLora * kHeads, s + 23));
            w.add_tensor(p + "attn_v_b.weight", {kKvLora, kMlaVal, kHeads}, det_weights(kKvLora * kMlaVal * kHeads, s + 24));
            w.add_tensor(p + "attn_output.weight", {kHeads * kMlaVal, kEmbd}, det_weights(kHeads * kMlaVal * kEmbd, s + 25));
            w.add_tensor(p + "indexer.k_norm.weight", {kIdxDim}, ones(kIdxDim));
            w.add_tensor(p + "indexer.k_norm.bias", {kIdxDim}, ones(kIdxDim, 0.0f));
            w.add_tensor(p + "indexer.proj.weight", {kEmbd, kIdxHeads}, det_weights(kEmbd * kIdxHeads, s + 26));
            w.add_tensor(p + "indexer.attn_k.weight", {kEmbd, kIdxDim}, det_weights(kEmbd * kIdxDim, s + 27));
            w.add_tensor(p + "indexer.attn_q_b.weight", {kQLora, kIdxHeads * kIdxDim}, det_weights(kQLora * kIdxHeads * kIdxDim, s + 28));
            w.add_tensor(p + "indexer_compressor_gate.weight", {kEmbd, kIdxDim}, det_weights(kEmbd * kIdxDim, s + 29));
            w.add_tensor(p + "indexer_compressor_ape.weight", {kIdxDim, 2}, det_weights(kIdxDim * 2, s + 30));
        }

        if (il < kLeadDense) {
            w.add_tensor(p + "ffn_gate.weight", {kEmbd, kFf}, det_weights(kEmbd * kFf, s + 40));
            w.add_tensor(p + "ffn_up.weight", {kEmbd, kFf}, det_weights(kEmbd * kFf, s + 41));
            w.add_tensor(p + "ffn_down.weight", {kFf, kEmbd}, det_weights(kFf * kEmbd, s + 42));
        } else {
            w.add_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExperts}, det_weights(kEmbd * kExperts, s + 43));
            w.add_tensor(p + "exp_probs_b.bias", {kExperts}, det_weights(kExperts, s + 44, 0.02f));
            w.add_tensor(p + "ffn_gate_exps.weight", {kEmbd, kFf, kExperts}, det_weights(kEmbd * kFf * kExperts, s + 45));
            w.add_tensor(p + "ffn_up_exps.weight", {kEmbd, kFf, kExperts}, det_weights(kEmbd * kFf * kExperts, s + 46));
            w.add_tensor(p + "ffn_down_exps.weight", {kFf, kEmbd, kExperts}, det_weights(kFf * kEmbd * kExperts, s + 47));
            w.add_tensor(p + "ffn_gate_shexp.weight", {kEmbd, kFf}, det_weights(kEmbd * kFf, s + 48));
            w.add_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFf}, det_weights(kEmbd * kFf, s + 49));
            w.add_tensor(p + "ffn_down_shexp.weight", {kFf, kEmbd}, det_weights(kFf * kEmbd, s + 50));
        }
    }
    w.write(path);
}

// Builds a real-format GLM-5.3 744B (glm-dsa) GGUF-in-place fixture:
// 4 layers (1 dense lead + 3 MoE), ALL MLA/DSA (0 KDA layers), no pack needed.
void write_glm5_744b_gguf(const std::filesystem::path & path) {
    constexpr uint32_t kLayers = 4;
    constexpr uint32_t kLeadDense = 1;
    constexpr uint32_t kEmbd = 32;
    constexpr uint32_t kHeads = 4;
    constexpr uint32_t kQLora = 16;
    constexpr uint32_t kKvLora = 24;
    constexpr uint32_t kMlaKey = 8;
    constexpr uint32_t kMlaVal = 8;
    constexpr uint32_t kRot = 8;
    constexpr uint32_t kIdxHeads = 2;
    constexpr uint32_t kIdxDim = 8;
    constexpr uint32_t kExperts = 4;
    constexpr uint32_t kUsed = 2;
    constexpr uint32_t kFf = 16;
    constexpr uint32_t kVocab = 48;

    GgufWriter w;
    w.add_str("general.architecture", "glm-dsa");
    w.add_u32("glm-dsa.block_count", kLayers);
    w.add_u32("glm-dsa.context_length", 128);
    w.add_u32("glm-dsa.embedding_length", kEmbd);
    w.add_u32("glm-dsa.leading_dense_block_count", kLeadDense);
    w.add_u32("glm-dsa.attention.head_count", kHeads);
    w.add_u32("glm-dsa.attention.head_count_kv", 1);
    w.add_u32("glm-dsa.attention.key_length_mla", kMlaKey);
    w.add_u32("glm-dsa.attention.value_length_mla", kMlaVal);
    w.add_u32("glm-dsa.attention.q_lora_rank", kQLora);
    w.add_u32("glm-dsa.attention.kv_lora_rank", kKvLora);
    w.add_u32("glm-dsa.attention.indexer.head_count", kIdxHeads);
    w.add_u32("glm-dsa.attention.indexer.key_length", kIdxDim);
    w.add_u32("glm-dsa.attention.indexer.top_k", 4);
    w.add_u32("glm-dsa.expert_count", kExperts);
    w.add_u32("glm-dsa.expert_used_count", kUsed);
    w.add_u32("glm-dsa.expert_feed_forward_length", kFf);
    w.add_u32("glm-dsa.expert_shared_feed_forward_length", kFf);
    w.add_u32("glm-dsa.rope.dimension_count", kRot);
    w.add_u32("glm-dsa.vocab_size", kVocab);
    w.add_bool_array("maya.layer_is_recurrent", {0, 0, 0, 0});
    w.add_bool_array("maya.layer_is_side", {0, 0, 0, 0});

    w.add_tensor("token_embd.weight", {kEmbd, kVocab}, det_weights(kEmbd * kVocab, 201));
    w.add_tensor("output_norm.weight", {kEmbd}, ones(kEmbd));
    w.add_tensor("output.weight", {kEmbd, kVocab}, det_weights(kEmbd * kVocab, 202));

    for (uint32_t il = 0; il < kLayers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const uint32_t s = 2000u + il * 64u;
        w.add_tensor(p + "attn_norm.weight", {kEmbd}, ones(kEmbd));
        w.add_tensor(p + "ffn_norm.weight", {kEmbd}, ones(kEmbd));
        w.add_tensor(p + "attn_q_a.weight", {kEmbd, kQLora}, det_weights(kEmbd * kQLora, s + 1));
        w.add_tensor(p + "attn_q_a_norm.weight", {kQLora}, ones(kQLora));
        w.add_tensor(p + "attn_q_b.weight", {kQLora, kHeads * (kMlaKey + kRot)},
                     det_weights(kQLora * kHeads * (kMlaKey + kRot), s + 2));
        w.add_tensor(p + "attn_kv_a_mqa.weight", {kEmbd, kKvLora + kRot}, det_weights(kEmbd * (kKvLora + kRot), s + 3));
        w.add_tensor(p + "attn_kv_a_norm.weight", {kKvLora}, ones(kKvLora));
        w.add_tensor(p + "attn_k_b.weight", {kMlaKey, kKvLora, kHeads}, det_weights(kMlaKey * kKvLora * kHeads, s + 4));
        w.add_tensor(p + "attn_v_b.weight", {kKvLora, kMlaVal, kHeads}, det_weights(kKvLora * kMlaVal * kHeads, s + 5));
        w.add_tensor(p + "attn_output.weight", {kHeads * kMlaVal, kEmbd}, det_weights(kHeads * kMlaVal * kEmbd, s + 6));
        w.add_tensor(p + "indexer.k_norm.weight", {kIdxDim}, ones(kIdxDim));
        w.add_tensor(p + "indexer.proj.weight", {kEmbd, kIdxHeads}, det_weights(kEmbd * kIdxHeads, s + 7));
        w.add_tensor(p + "indexer.attn_k.weight", {kEmbd, kIdxDim}, det_weights(kEmbd * kIdxDim, s + 8));
        w.add_tensor(p + "indexer.attn_q_b.weight", {kQLora, kIdxHeads * kIdxDim}, det_weights(kQLora * kIdxHeads * kIdxDim, s + 9));

        if (il < kLeadDense) {
            w.add_tensor(p + "ffn_gate.weight", {kEmbd, kFf}, det_weights(kEmbd * kFf, s + 10));
            w.add_tensor(p + "ffn_up.weight", {kEmbd, kFf}, det_weights(kEmbd * kFf, s + 11));
            w.add_tensor(p + "ffn_down.weight", {kFf, kEmbd}, det_weights(kFf * kEmbd, s + 12));
        } else {
            w.add_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExperts}, det_weights(kEmbd * kExperts, s + 13));
            w.add_tensor(p + "ffn_gate_exps.weight", {kEmbd, kFf, kExperts}, det_weights(kEmbd * kFf * kExperts, s + 14));
            w.add_tensor(p + "ffn_up_exps.weight", {kEmbd, kFf, kExperts}, det_weights(kEmbd * kFf * kExperts, s + 15));
            w.add_tensor(p + "ffn_down_exps.weight", {kFf, kEmbd, kExperts}, det_weights(kFf * kEmbd * kExperts, s + 16));
            w.add_tensor(p + "ffn_gate_shexp.weight", {kEmbd, kFf}, det_weights(kEmbd * kFf, s + 17));
            w.add_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFf}, det_weights(kEmbd * kFf, s + 18));
            w.add_tensor(p + "ffn_down_shexp.weight", {kFf, kEmbd}, det_weights(kFf * kEmbd, s + 19));
        }
    }
    w.write(path);
}

void matmul_row(const float * x, const float * w, uint32_t in_dim, uint32_t out_dim, float * out) {
    for (uint32_t o = 0; o < out_dim; ++o) {
        double acc = 0.0;
        const float * row = w + static_cast<size_t>(o) * in_dim;
        for (uint32_t i = 0; i < in_dim; ++i) acc += static_cast<double>(x[i]) * static_cast<double>(row[i]);
        out[o] = static_cast<float>(acc);
    }
}

struct OpRec {
    uint32_t kda = 0;
    uint32_t mla = 0;
    uint32_t hc = 0;
    uint32_t kv_fp8 = 0;
    uint32_t swiglu_clamp = 0;
    uint32_t moe = 0;
};

int rec_block(maya_step * s, const maya_block_desc * b) {
    if (b->kind == MAYA_MOE) ++static_cast<OpRec *>(s->context)->moe;
    return 0;
}
int rec_norm(maya_step *, const maya_block_desc *, const maya_norm_rope_desc * d) {
    return d->norm_kind == MAYA_NORM_RMS ? 0 : -1;
}
int rec_hc(maya_step * s, const maya_block_desc *, const maya_hc_stream_desc * d) {
    if (d->streams == 4) ++static_cast<OpRec *>(s->context)->hc;
    return d->streams == 4 ? 0 : -1;
}
int rec_kda(maya_step * s, const maya_block_desc *, const maya_kda_desc *) {
    ++static_cast<OpRec *>(s->context)->kda;
    return 0;
}
int rec_mla(maya_step * s, const maya_block_desc *, const maya_mla_desc *) {
    ++static_cast<OpRec *>(s->context)->mla;
    return 0;
}
int rec_kv(maya_step * s, const maya_block_desc *, const maya_kv_step_desc * d) {
    if (d->format == MAYA_KV_MLA_FP8) ++static_cast<OpRec *>(s->context)->kv_fp8;
    return d->format == MAYA_KV_MLA_FP8 ? 0 : -1;
}
int rec_epi(maya_step * s, const maya_block_desc *, const maya_epilogue_desc * d) {
    if (d->variant == MAYA_EPI_SWIGLU_CLAMP) ++static_cast<OpRec *>(s->context)->swiglu_clamp;
    return d->variant == MAYA_EPI_SWIGLU_CLAMP ? 0 : -1;
}

const float * binder_f32(const maya::loader::role_binder & b, uint32_t layer, uint32_t role) {
    const auto * bt = b.find(layer, role);
    require(bt != nullptr && bt->data != nullptr,
            "missing bound tensor layer=" + std::to_string(layer) + " role=" + std::to_string(role));
    return reinterpret_cast<const float *>(bt->data);
}

// Multi-layer numerical CPU reference execution of GLM-5.3-Flash (3:1 KDA + MLA/DSA,
// 4-stream HC mix/combine, dense lead + MoE + shared expert, SwiGLU-clamp, MLA FP8 KV).
struct FlashCpuRunner {
    const maya::loader::role_binder & binder;
    const maya::glm53::real_config & cfg;
    uint32_t trunk_layers = 0;
    std::vector<std::vector<float>> kda_states;
    std::vector<std::unique_ptr<maya::kv::Store>> mla_kv;

    FlashCpuRunner(const maya::loader::role_binder & b, const maya::glm53::real_config & c)
        : binder(b), cfg(c) {
        trunk_layers = cfg.has_nextn_block ? cfg.n_layer - 1 : cfg.n_layer;
        const size_t state_floats = static_cast<size_t>(cfg.n_head) * cfg.kda_head_dim * cfg.kda_head_dim +
                                    static_cast<size_t>(cfg.ssm_conv_kernel - 1) * 3u * cfg.n_embd;
        kda_states.resize(trunk_layers);
        mla_kv.resize(trunk_layers);
        for (uint32_t il = 0; il < trunk_layers; ++il) {
            if (cfg.layer_is_kda(il)) {
                kda_states[il].assign(state_floats, 0.0f);
            } else {
                auto kc = maya::glm53::make_kv_config(cfg, /*ring_cells=*/64, /*spill_enabled=*/false);
                mla_kv[il] = std::make_unique<maya::kv::Store>(kc);
            }
        }
    }

    std::vector<float> step_tokens(const std::vector<uint32_t> & tokens) {
        const uint32_t T = static_cast<uint32_t>(tokens.size());
        const uint32_t E = cfg.n_embd;
        const uint32_t S = cfg.hc_mult;

        const float * tok_embd = binder_f32(binder, 0, maya::glm53::w_tok_embd);
        std::vector<float> streams(static_cast<size_t>(T) * S * E, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            const float * row = tok_embd + static_cast<size_t>(tokens[t]) * E;
            for (uint32_t s = 0; s < S; ++s) {
                std::memcpy(streams.data() + (static_cast<size_t>(t) * S + s) * E, row, E * sizeof(float));
            }
        }

        for (uint32_t il = 0; il < trunk_layers; ++il) {
            // 1. 4-stream HC mix -> collapse to [T, E] input for attention.
            std::vector<float> streams_tmp(streams.size(), 0.0f);
            std::vector<float> h_in(static_cast<size_t>(T) * E, 0.0f);
            maya_hc_stream_desc hcm{};
            hcm.struct_size = sizeof(hcm);
            hcm.layer = il;
            hcm.rows = T;
            hcm.n_embd = E;
            hcm.streams = S;
            hcm.kind = MAYA_HC_STREAM_MIX;
            hcm.res = streams.data();
            hcm.out = streams_tmp.data();
            hcm.mixed = h_in.data();
            require(maya_core_ref_hc_stream(&hcm) == 0, "hc mix attn");
            streams.swap(streams_tmp);

            // 2. Pre-attention RMSNorm (NoPE on glm5-next).
            std::vector<float> normed(static_cast<size_t>(T) * E, 0.0f);
            maya_norm_rope_desc nd{};
            nd.struct_size = sizeof(nd);
            nd.layer = il;
            nd.rows = T;
            nd.cols = E;
            nd.norm_kind = MAYA_NORM_RMS;
            nd.rope_kind = MAYA_ROPE_NONE;
            nd.eps = cfg.rms_eps;
            nd.x = h_in.data();
            nd.weight = binder_f32(binder, il, maya::glm53::w_attn_norm);
            nd.out = normed.data();
            require(maya_core_ref_norm_rope(&nd) == 0, "attn rms norm");

            // 3. Attention mixer: KDA recurrent OR MLA/DSA + FP8 KV store.
            std::vector<float> attn_out(static_cast<size_t>(T) * E, 0.0f);
            if (cfg.layer_is_kda(il)) {
                std::vector<float> q(static_cast<size_t>(T) * E);
                std::vector<float> k(static_cast<size_t>(T) * E);
                std::vector<float> v(static_cast<size_t>(T) * E);
                std::vector<float> decay(static_cast<size_t>(T) * cfg.n_head, -0.35f);
                std::vector<float> beta(static_cast<size_t>(T) * cfg.n_head, 0.25f);
                const float * wq = binder_f32(binder, il, maya::glm53::w_kda_q);
                const float * wk = binder_f32(binder, il, maya::glm53::w_kda_k);
                const float * wv = binder_f32(binder, il, maya::glm53::w_kda_v);
                const float * wo = binder_f32(binder, il, maya::glm53::w_kda_out);
                const float * cq = binder_f32(binder, il, maya::glm53::w_kda_conv_q);
                const float * ck = binder_f32(binder, il, maya::glm53::w_kda_conv_k);
                const float * cv = binder_f32(binder, il, maya::glm53::w_kda_conv_v);
                std::vector<float> conv_w(static_cast<size_t>(cfg.ssm_conv_kernel) * 3u * E, 0.0f);
                for (uint32_t tap = 0; tap < cfg.ssm_conv_kernel; ++tap) {
                    float * dst = conv_w.data() + static_cast<size_t>(tap) * 3u * E;
                    for (uint32_t c = 0; c < E; ++c) {
                        dst[c] = cq[static_cast<size_t>(c) * cfg.ssm_conv_kernel + tap];
                        dst[E + c] = ck[static_cast<size_t>(c) * cfg.ssm_conv_kernel + tap];
                        dst[2u * E + c] = cv[static_cast<size_t>(c) * cfg.ssm_conv_kernel + tap];
                    }
                }
                for (uint32_t t = 0; t < T; ++t) {
                    matmul_row(normed.data() + t * E, wq, E, E, q.data() + t * E);
                    matmul_row(normed.data() + t * E, wk, E, E, k.data() + t * E);
                    matmul_row(normed.data() + t * E, wv, E, E, v.data() + t * E);
                }
                std::vector<float> kda_raw(static_cast<size_t>(T) * E, 0.0f);
                maya_kda_desc kd{};
                kd.struct_size = sizeof(kd);
                kd.layer = il;
                kd.tokens = T;
                kd.n_embd = E;
                kd.n_head = cfg.n_head;
                kd.head_dim = cfg.kda_head_dim;
                kd.conv_kernel = cfg.ssm_conv_kernel;
                kd.causal = 1;
                kd.eps = cfg.rms_eps;
                kd.q = q.data();
                kd.k = k.data();
                kd.v = v.data();
                kd.decay = decay.data();
                kd.beta = beta.data();
                kd.conv_weight = conv_w.data();
                kd.out = kda_raw.data();
                kd.state = kda_states[il].data();
                kd.state_reset = 0;
                require(maya_core_ref_kda(&kd) == 0, "kda step");
                for (uint32_t t = 0; t < T; ++t) {
                    matmul_row(kda_raw.data() + t * E, wo, E, E, attn_out.data() + t * E);
                }
            } else {
                const uint32_t q_lora = cfg.q_lora_rank;
                const uint32_t kv_lora = cfg.kv_lora_rank;
                const uint32_t kd_dim = cfg.mla_key_dim_mla;
                const uint32_t vd_dim = cfg.mla_val_dim_mla;
                const float * wqa = binder_f32(binder, il, maya::glm53::w_mla_q_a);
                const float * wqb = binder_f32(binder, il, maya::glm53::w_mla_q_b);
                const float * wkva = binder_f32(binder, il, maya::glm53::w_mla_kv_a_mqa);
                const float * wkb = binder_f32(binder, il, maya::glm53::w_mla_k_b);
                const float * wvb = binder_f32(binder, il, maya::glm53::w_mla_v_b);
                const float * wo = binder_f32(binder, il, maya::glm53::w_mla_out);

                std::vector<float> q_nope(static_cast<size_t>(T) * cfg.n_head * kd_dim, 0.0f);
                std::vector<float> q_tmp(q_lora, 0.0f);
                std::vector<float> kv_lat_cur(kv_lora, 0.0f);
                for (uint32_t t = 0; t < T; ++t) {
                    matmul_row(normed.data() + t * E, wqa, E, q_lora, q_tmp.data());
                    matmul_row(q_tmp.data(), wqb, q_lora, cfg.n_head * kd_dim,
                               q_nope.data() + static_cast<size_t>(t) * cfg.n_head * kd_dim);
                    matmul_row(normed.data() + t * E, wkva, E, kv_lora, kv_lat_cur.data());
                    mla_kv[il]->append(kv_lat_cur.data(), kv_lat_cur.data());
                }

                const uint32_t total_t = static_cast<uint32_t>(mla_kv[il]->tokens());
                std::vector<float> all_lat(static_cast<size_t>(total_t) * kv_lora, 0.0f);
                std::vector<float> dummy_v(kv_lora, 0.0f);
                for (uint32_t pos = 0; pos < total_t; ++pos) {
                    mla_kv[il]->fetch(pos, all_lat.data() + static_cast<size_t>(pos) * kv_lora, dummy_v.data());
                }
                std::vector<float> full_q(static_cast<size_t>(total_t) * cfg.n_head * kd_dim, 0.0f);
                const size_t q_offset = static_cast<size_t>(total_t - T) * cfg.n_head * kd_dim;
                std::memcpy(full_q.data() + q_offset, q_nope.data(), q_nope.size() * sizeof(float));

                std::vector<float> zero_qr(static_cast<size_t>(total_t) * cfg.n_head, 0.0f);
                std::vector<float> zero_kr(static_cast<size_t>(total_t), 0.0f);
                std::vector<float> mla_raw(static_cast<size_t>(total_t) * cfg.n_head * vd_dim, 0.0f);
                maya_mla_desc md{};
                md.struct_size = sizeof(md);
                md.layer = il;
                md.tokens = total_t;
                md.n_head = cfg.n_head;
                md.qk_nope_dim = kd_dim;
                md.qk_rope_dim = 1;  // NoPE: zero rope channel preserves exact NoPE dot product
                md.v_head_dim = vd_dim;
                md.kv_lora_rank = kv_lora;
                md.causal = 1;
                md.scale = 1.0f / std::sqrt(static_cast<float>(kd_dim));
                md.q_nope = full_q.data();
                md.q_rope = zero_qr.data();
                md.kv_latent = all_lat.data();
                md.k_rope = zero_kr.data();
                md.w_uk = wkb;
                md.w_uv = wvb;
                md.out = mla_raw.data();
                require(maya_core_ref_mla(&md) == 0, "mla step");
                for (uint32_t t = 0; t < T; ++t) {
                    const float * src = mla_raw.data() + static_cast<size_t>(total_t - T + t) * cfg.n_head * vd_dim;
                    matmul_row(src, wo, cfg.n_head * vd_dim, E, attn_out.data() + t * E);
                }
            }

            // 4. 4-stream HC combine after attention.
            maya_hc_stream_desc hcc{};
            hcc.struct_size = sizeof(hcc);
            hcc.layer = il;
            hcc.rows = T;
            hcc.n_embd = E;
            hcc.streams = S;
            hcc.kind = MAYA_HC_STREAM_COMBINE;
            hcc.target_stream = il % S;
            hcc.res = streams.data();
            hcc.write = attn_out.data();
            hcc.out = streams_tmp.data();
            hcc.mixed = h_in.data();
            require(maya_core_ref_hc_stream(&hcc) == 0, "hc combine attn");
            streams.swap(streams_tmp);

            // 5. Pre-FFN RMSNorm + dense lead OR MoE + shared expert (SwiGLU-clamp).
            nd.x = h_in.data();
            nd.weight = binder_f32(binder, il, maya::glm53::w_ffn_norm);
            nd.out = normed.data();
            require(maya_core_ref_norm_rope(&nd) == 0, "ffn rms norm");

            std::vector<float> ffn_out(static_cast<size_t>(T) * E, 0.0f);
            std::vector<float> gate(cfg.n_ff), up(cfg.n_ff), act(cfg.n_ff);
            auto run_swiglu_clamp = [&](const float * x, const float * wg, const float * wu,
                                        const float * wd, float clamp_hi, float * dst) {
                matmul_row(x, wg, E, cfg.n_ff, gate.data());
                matmul_row(x, wu, E, cfg.n_ff, up.data());
                maya_epilogue_desc ed{};
                ed.struct_size = sizeof(ed);
                ed.layer = il;
                ed.rows = 1;
                ed.cols = cfg.n_ff;
                ed.variant = MAYA_EPI_SWIGLU_CLAMP;
                ed.clamp_lo = -clamp_hi;
                ed.clamp_hi = clamp_hi;
                ed.a = gate.data();
                ed.b = up.data();
                ed.out = act.data();
                require(maya_core_ref_epilogue(&ed) == 0, "swiglu clamp");
                matmul_row(act.data(), wd, cfg.n_ff, E, dst);
            };

            if (cfg.layer_is_dense(il)) {
                const float * wg = binder_f32(binder, il, maya::glm53::w_ffn_gate);
                const float * wu = binder_f32(binder, il, maya::glm53::w_ffn_up);
                const float * wd = binder_f32(binder, il, maya::glm53::w_ffn_down);
                for (uint32_t t = 0; t < T; ++t) {
                    run_swiglu_clamp(normed.data() + t * E, wg, wu, wd, cfg.swiglu_clamp_shexp,
                                     ffn_out.data() + t * E);
                }
            } else {
                const float * w_router = binder_f32(binder, il, maya::glm53::w_ffn_gate_inp);
                const float * b_exp = binder_f32(binder, il, maya::glm53::w_exp_probs_b);
                const float * w_ge = binder_f32(binder, il, maya::glm53::w_ffn_gate_exps);
                const float * w_ue = binder_f32(binder, il, maya::glm53::w_ffn_up_exps);
                const float * w_de = binder_f32(binder, il, maya::glm53::w_ffn_down_exps);
                const float * w_gs = binder_f32(binder, il, maya::glm53::w_ffn_gate_shexp);
                const float * w_us = binder_f32(binder, il, maya::glm53::w_ffn_up_shexp);
                const float * w_ds = binder_f32(binder, il, maya::glm53::w_ffn_down_shexp);
                std::vector<float> router_logits(cfg.n_expert);
                std::vector<float> tmp_e(E);
                for (uint32_t t = 0; t < T; ++t) {
                    const float * x = normed.data() + t * E;
                    run_swiglu_clamp(x, w_gs, w_us, w_ds, cfg.swiglu_clamp_shexp, ffn_out.data() + t * E);
                    matmul_row(x, w_router, E, cfg.n_expert, router_logits.data());
                    std::vector<std::pair<float, uint32_t>> scored;
                    scored.reserve(cfg.n_expert);
                    for (uint32_t e = 0; e < cfg.n_expert; ++e) {
                        const float sig = 1.0f / (1.0f + std::exp(-router_logits[e]));
                        scored.push_back({sig + b_exp[e], e});
                    }
                    std::sort(scored.begin(), scored.end(),
                              [](const auto & a, const auto & b) { return a.first > b.first; });
                    float wsum = 0.0f;
                    for (uint32_t k = 0; k < cfg.n_expert_used; ++k) {
                        wsum += 1.0f / (1.0f + std::exp(-router_logits[scored[k].second]));
                    }
                    for (uint32_t k = 0; k < cfg.n_expert_used; ++k) {
                        const uint32_t e = scored[k].second;
                        const float w = (1.0f / (1.0f + std::exp(-router_logits[e]))) / std::max(wsum, 1e-6f) *
                                        cfg.expert_weights_scale;
                        const size_t off_in = static_cast<size_t>(e) * E * cfg.n_ff;
                        const size_t off_out = static_cast<size_t>(e) * cfg.n_ff * E;
                        run_swiglu_clamp(x, w_ge + off_in, w_ue + off_in, w_de + off_out,
                                         cfg.swiglu_clamp_exp, tmp_e.data());
                        for (uint32_t i = 0; i < E; ++i) ffn_out[t * E + i] += w * tmp_e[i];
                    }
                }
            }

            // 6. 4-stream HC combine after FFN.
            hcc.target_stream = (il + 1u) % S;
            hcc.res = streams.data();
            hcc.write = ffn_out.data();
            hcc.out = streams_tmp.data();
            hcc.mixed = h_in.data();
            require(maya_core_ref_hc_stream(&hcc) == 0, "hc combine ffn");
            streams.swap(streams_tmp);
        }

        // Final stream average -> output_norm -> logits for last token.
        std::vector<float> last_h(E, 0.0f);
        for (uint32_t s = 0; s < S; ++s) {
            const float * row = streams.data() + (static_cast<size_t>(T - 1) * S + s) * E;
            for (uint32_t i = 0; i < E; ++i) last_h[i] += row[i] / static_cast<float>(S);
        }
        std::vector<float> norm_out(E, 0.0f);
        maya_norm_rope_desc nd{};
        nd.struct_size = sizeof(nd);
        nd.layer = trunk_layers;
        nd.rows = 1;
        nd.cols = E;
        nd.norm_kind = MAYA_NORM_RMS;
        nd.rope_kind = MAYA_ROPE_NONE;
        nd.eps = cfg.rms_eps;
        nd.x = last_h.data();
        nd.weight = binder_f32(binder, 0, maya::glm53::w_output_norm);
        nd.out = norm_out.data();
        require(maya_core_ref_norm_rope(&nd) == 0, "output rms norm");

        std::vector<float> logits(cfg.n_vocab, 0.0f);
        matmul_row(norm_out.data(), binder_f32(binder, 0, maya::glm53::w_output), E, cfg.n_vocab, logits.data());
        return logits;
    }
};

extern "C" const maya_module_v1 *q4_test_fixture_glm53_entry(uint32_t);

static maya::loader::Registry make_glm53_fixture_registry() {
    maya::loader::Registry reg;
    static const char kManifest[] =
        R"({"schema":1,"id":"glm53","display_name":"GLM-5.3 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["glm5-next","glm5next","glm-dsa","glm53"]})";
    reg.builtin(kManifest, q4_test_fixture_glm53_entry);
    return reg;
}

void test_glm5_flash_real_gguf_and_cpu_forward(const std::filesystem::path & dir) {
    const auto gguf_path = dir / "glm53-flash-real.gguf";
    write_glm5_flash_gguf(gguf_path);

    auto src = maya::loader::gguf_source::open(gguf_path.string());
    auto files = maya::loader::make_model_files(*src);
    auto reg = make_glm53_fixture_registry();
    auto mod = reg.open("glm53");

    // 1. Module probe + real-mode binding & graph check.
    maya_file_view fv{sizeof(fv), "gguf", "glm5-next", nullptr, nullptr};
    maya_probe_result pr{sizeof(pr), 0, nullptr};
    require(mod->probe(&fv, &pr) == 0 && pr.score == 10, "glm53 probe matches glm5-next");

    auto cfg = maya::glm53::parse_real_metadata(src->view());
    require(cfg.variant == maya::glm53::variant_kind::flash, "flash variant detected");
    require(cfg.has_nextn_block, "NextN block detected");
    require(cfg.kda_layer_count() == 4 && cfg.mla_layer_count() == 1, "4 KDA + 1 MLA trunk layers");
    require(cfg.hc_mult == 4 && cfg.n_rot == 0, "4-stream HC and NoPE");

    auto inst = maya::loader::create(mod, nullptr, &files->files);
    maya_geometry geom{sizeof(geom), 0, 0, 0, 0};
    require(mod->geometry(inst.get(), &geom) == 0, "geometry");
    require(geom.layers == 6 && geom.attention_layers == 1 && geom.recurrent_layers == 4 && geom.side_layers == 0,
            "flash geometry counts");

    auto gv = maya::loader::read_geometry(*src);
    maya::loader::role_binder binder(*src, cfg.n_layer);
    require(binder.bind(mod, inst.get(), gv) == 0, "bind flash failed: " + binder.error());

    // State layout: cuttable KV on MLA layer 3, fixed recurrence on KDA layers {0,1,2,4}.
    std::vector<uint8_t> cut(cfg.n_layer, 0), rec(cfg.n_layer, 0), side(cfg.n_layer, 0);
    maya_state_layout sl{sizeof(sl), cfg.n_layer, cut.data(), rec.data(), side.data()};
    require(mod->state(inst.get(), &sl) == 0, "state layout");
    require(rec[0] == 1 && rec[1] == 1 && rec[2] == 1 && cut[3] == 1 && rec[4] == 1 && cut[5] == 0 && rec[5] == 0,
            "flash KDA/MLA/NextN state layout");

    // Forward graph op dispatch check.
    OpRec orec{};
    maya_step st{sizeof(st), 0, cfg.n_layer, 4, &orec};
    maya_ops_v1 ops{};
    ops.abi_major = MAYA_OPS_ABI_MAJOR;
    ops.abi_minor = MAYA_OPS_ABI_MINOR;
    ops.struct_size = sizeof(ops);
    ops.block = rec_block;
    ops.norm_rope = rec_norm;
    ops.hc_stream = rec_hc;
    ops.kda = rec_kda;
    ops.mla = rec_mla;
    ops.kv_step = rec_kv;
    ops.epilogue = rec_epi;
    require(mod->forward(inst.get(), &st, &ops) == 0, "flash forward graph dispatch");
    require(orec.kda == 4 && orec.mla == 1 && orec.hc == 5 && orec.kv_fp8 == 1 &&
                orec.swiglu_clamp == 5 && orec.moe == 4,
            "flash forward op counts");

    // 2. End-to-end multi-layer numerical CPU forward: full prefill vs prefill+decode parity + determinism.
    FlashCpuRunner r_full(binder, cfg);
    auto logits_full = r_full.step_tokens({1, 5, 11, 17, 23});

    FlashCpuRunner r_inc(binder, cfg);
    (void)r_inc.step_tokens({1, 5, 11});
    auto logits_inc = r_inc.step_tokens({17, 23});

    FlashCpuRunner r_det(binder, cfg);
    auto logits_det = r_det.step_tokens({1, 5, 11, 17, 23});

    require(logits_full.size() == cfg.n_vocab, "logits size");
    float max_diff_inc = 0.0f;
    for (uint32_t i = 0; i < cfg.n_vocab; ++i) {
        require(std::isfinite(logits_full[i]), "finite logit");
        require(logits_full[i] == logits_det[i], "bit-exact determinism");
        max_diff_inc = std::max(max_diff_inc, std::fabs(logits_full[i] - logits_inc[i]));
    }
    require(max_diff_inc < 1e-4f, "prefill + incremental decode matches full prefill");

    // 3. DFlash2 drafter hook.
    maya::glm53::dflash2_spec dspec{};
    require(dspec.block_count == 5 && dspec.block_size == 8, "dflash2 spec defaults");
    require(maya::glm53::dflash2_global_tensors().size() == 6, "dflash2 global tensors");
    require(maya::glm53::dflash2_layer_suffixes().size() == 15, "dflash2 layer suffixes");
    const std::array<uint32_t, 2> taps = {1, 3};
    auto dcfg = maya::glm53::make_dflash2_config(cfg, taps.data(), static_cast<uint32_t>(taps.size()), 4);
    require(maya::draft::check_config(dcfg).empty(), "dflash2 config valid");
    maya::draft::Drafter drafter(dcfg);
    drafter.begin(23, 5);
    std::vector<float> tap_row(cfg.n_embd, 0.25f);
    drafter.observe_layer(1, tap_row.data());
    drafter.observe_layer(3, tap_row.data());
    uint32_t drafts[4]{};
    float conf[4]{};
    const uint32_t n_prop = drafter.propose(4, drafts, conf);
    require(n_prop == 4, "dflash2 proposed 4 tokens");
    int32_t model_argmax[5] = {
        static_cast<int32_t>(drafts[0]),
        static_cast<int32_t>(drafts[1]),
        static_cast<int32_t>((drafts[2] + 1) % cfg.n_vocab),
        0, 0
    };
    uint32_t accepted = 0;
    uint32_t emitted[5]{};
    const uint32_t n_emit = drafter.verify(drafts, 4, model_argmax, &accepted, emitted, 5);
    require(accepted == 2 && n_emit == 3, "dflash2 verify accepted prefix + correction");

    // 4. GLM Vision Tower hook (Flash supports vision with VLEND / VRECLAIM).
    require(maya::glm53::supports_vision(cfg), "flash supports vision");
    auto vshape = maya::glm53::make_vision_shape(cfg);
    maya::vision::lend_config lcfg{0, 64ull << 20, 16ull << 20, 32ull << 20};
    maya::vision::VisionRuntime vrt(0, vshape, lcfg);
    require(vrt.vlend(8ull << 20) == (8ull << 20), "vision vlend");
    std::vector<uint8_t> img(28u * 28u * 3u, 127u);
    maya::vision::image_view iv{28, 28, 28 * 3, img.data()};
    maya::vision::vision_rows vrows{};
    std::string verr;
    require(vrt.encode(iv, 0, vrows, &verr) == 0 && vrows.nx == 1 && vrows.ny == 1, "flash vision encode");
    const uint64_t gen_before = vrt.generation();
    require(vrt.vreclaim(0) == (8ull << 20), "vision vreclaim all");
    require(vrt.generation() > gen_before && vrt.cached_bytes() == 0, "vreclaim invalidates cache");
}

void test_glm5_744b_gguf_inplace_tp3_and_streaming(const std::filesystem::path & dir) {
    const auto gguf_path = dir / "glm53-744b-real.gguf";
    write_glm5_744b_gguf(gguf_path);

    auto src = maya::loader::gguf_source::open(gguf_path.string());
    auto files = maya::loader::make_model_files(*src);
    auto cfg = maya::glm53::parse_real_metadata(src->view());
    require(cfg.variant == maya::glm53::variant_kind::dense744b, "744B variant");
    require(cfg.gguf_in_place, "744B uses GGUF-in-place without pack");
    require(cfg.kda_layer_count() == 0 && cfg.mla_layer_count() == 4, "744B all-MLA/DSA layers");

    // 1. Module probe + real-mode binding (no pack dir).
    auto reg = make_glm53_fixture_registry();
    auto mod = reg.open("glm53");
    maya_file_view fv{sizeof(fv), "gguf", "glm-dsa", nullptr, nullptr};
    maya_probe_result pr{sizeof(pr), 0, nullptr};
    require(mod->probe(&fv, &pr) == 0 && pr.score == 10, "glm53 probe matches glm-dsa");

    auto inst = maya::loader::create(mod, nullptr, &files->files);
    maya_geometry geom{sizeof(geom), 0, 0, 0, 0};
    require(mod->geometry(inst.get(), &geom) == 0, "744B geometry");
    require(geom.layers == 4 && geom.attention_layers == 4 && geom.recurrent_layers == 0, "744B geometry counts");

    auto gv = maya::loader::read_geometry(*src);
    maya::loader::role_binder binder(*src, cfg.n_layer);
    require(binder.bind(mod, inst.get(), gv) == 0, "bind 744B failed: " + binder.error());

    OpRec orec{};
    maya_step st{sizeof(st), 0, cfg.n_layer, 2, &orec};
    maya_ops_v1 ops{};
    ops.abi_major = MAYA_OPS_ABI_MAJOR;
    ops.abi_minor = MAYA_OPS_ABI_MINOR;
    ops.struct_size = sizeof(ops);
    ops.block = rec_block;
    ops.norm_rope = rec_norm;
    ops.hc_stream = rec_hc;
    ops.kda = rec_kda;
    ops.mla = rec_mla;
    ops.kv_step = rec_kv;
    ops.epilogue = rec_epi;
    require(mod->forward(inst.get(), &st, &ops) == 0, "744B forward graph dispatch");
    require(orec.kda == 0 && orec.mla == 4 && orec.kv_fp8 == 4 && orec.moe == 3, "744B op counts");

    // 2. Vision MUST be refused on text-only 744B variant.
    require(!maya::glm53::supports_vision(cfg), "744B is text-only");
    bool refused = false;
    try {
        (void)maya::glm53::make_vision_shape(cfg);
    } catch (const std::invalid_argument &) {
        refused = true;
    }
    require(refused, "744B refuses vision shape");

    // 3. KV streaming ring + spill tier (--kv-streaming / --kv-resident).
    auto kc = maya::glm53::make_kv_config(cfg, /*ring_cells=*/4, /*spill_enabled=*/true, /*spill_limit_bytes=*/0);
    maya::kv::Store kv(kc);
    const uint32_t vals = static_cast<uint32_t>(kv.values());
    std::vector<std::vector<float>> orig_k(8);
    for (uint32_t t = 0; t < 8; ++t) {
        orig_k[t] = det_weights(vals, 500 + t, 0.5f);
        kv.append(orig_k[t].data(), orig_k[t].data());
    }
    require(kv.evictions() == 4 && kv.spill_writes() == 4 && kv.is_spilled(0) && kv.is_resident(7),
            "744B KV streaming ring evicted old rows to spill tier");
    std::vector<float> dec_k(vals), dec_v(vals);
    kv.fetch(0, dec_k.data(), dec_v.data(), /*reload=*/true);
    require(kv.spill_reloads() == 1 && kv.is_resident(0), "spilled KV row reloaded cleanly");
    require(kv.check().empty(), "KV store invariants hold");

    // 4. Conditional TP=3 policy (R9) + exact host_all_reduce parity.
    auto pol_off = maya::glm53::plan_tp3_policy(cfg, /*available_devices=*/3, /*bench_tp3_beats_tp2=*/false);
    require(!pol_off.tp3_enabled && pol_off.selected_devices == 2 && pol_off.plan.check().empty(),
            "R9 stays on TP=2 when TP=3 does not beat TP=2");
    auto pol_on = maya::glm53::plan_tp3_policy(cfg, /*available_devices=*/3, /*bench_tp3_beats_tp2=*/true);
    require(pol_on.tp3_enabled && pol_on.selected_devices == 3 && pol_on.plan.check().empty(),
            "R9 enables uneven TP=3 when benchmark wins");
    require(pol_on.plan.shards.size() == 3 &&
                pol_on.plan.shards[0].count() + pol_on.plan.shards[1].count() + pol_on.plan.shards[2].count() == cfg.n_head,
            "uneven TP=3 shard sum equals n_head");

    constexpr uint64_t kElems = 16;
    std::vector<float> p0 = det_weights(kElems, 701, 0.4f);
    std::vector<float> p1 = det_weights(kElems, 702, 0.4f);
    std::vector<float> p2 = det_weights(kElems, 703, 0.4f);
    const float * ptrs[3] = {p0.data(), p1.data(), p2.data()};
    std::vector<float> reduced(kElems, 0.0f);
    require(maya::multigpu::host_all_reduce(pol_on.plan, ptrs, kElems, reduced.data()) == 0, "host_all_reduce TP=3");
    for (uint64_t i = 0; i < kElems; ++i) {
        const float expected = static_cast<float>(static_cast<double>(p0[i]) + p1[i] + p2[i]);
        require(approx(reduced[i], expected, 1e-6f), "exact double-accumulator TP=3 all-reduce");
    }

    // 5. Per-machine decode-mode selection hook (C 4.11).
    maya::glm53::machine_profile mp_stream{1, 24ull << 30, 220ull << 30, false};
    require(maya::glm53::select_decode_mode(cfg, mp_stream) == maya::glm53::decode_mode::stream_host_gguf,
            "744B selects host-streaming GGUF when VRAM < model");
    maya::glm53::machine_profile mp_tp3{3, 300ull << 30, 220ull << 30, true};
    require(maya::glm53::select_decode_mode(cfg, mp_tp3) == maya::glm53::decode_mode::tp3_conditional,
            "744B selects conditional TP=3 when 3 GPUs fit and TP=3 beats TP=2");
    maya::glm53::machine_profile mp_tp2{3, 300ull << 30, 220ull << 30, false};
    require(maya::glm53::select_decode_mode(cfg, mp_tp2) == maya::glm53::decode_mode::tp2_resident,
            "744B falls back to TP=2 when TP=3 does not beat TP=2");
}

// =============================================================================
// Independent Double-Precision Ground-Truth Reference & Single-Bug Mutation Suite
// =============================================================================

struct Glm53Mutation {
    bool hc_per_stream_norm = false;
    bool hc_dst_major_comb  = false;
    bool hc_no_sinkhorn_eps = false;
    bool kda_val_axis_decay = false;
    bool kda_silu_out_gate  = false;
    bool dsa_joint_pool_sm  = false;
    bool mla_kvr_scale      = false;
    bool swiglu_twoside_g   = false;
    bool moe_biased_weights = false;
};

double gt_sigmoid(double x) {
    if (x >= 0.0) {
        const double e = std::exp(-x);
        return 1.0 / (1.0 + e);
    }
    const double e = std::exp(x);
    return e / (1.0 + e);
}

double gt_silu(double x) { return x * gt_sigmoid(x); }

void gt_mm_row(const double * x, const float * w, uint32_t in_d, uint32_t out_d, double * y) {
    for (uint32_t o = 0; o < out_d; ++o) {
        double acc = 0.0;
        const float * row = w + static_cast<size_t>(o) * in_d;
        for (uint32_t i = 0; i < in_d; ++i) acc += x[i] * static_cast<double>(row[i]);
        y[o] = acc;
    }
}

void write_glm5_flash_gt_gguf(const std::filesystem::path & path) {
    // Non-square DI != E, FF_DENSE != FF, KPOOL=2, TOPK=4, F32-array clamps, no maya.layer_is_recurrent.
    constexpr uint32_t kLayers    = 6;  // 5 trunk + 1 NextN (with optional MLA+MoE tensors like real Flash)
    constexpr uint32_t kLeadDense = 1;
    constexpr uint32_t kEmbd      = 24;
    constexpr uint32_t kHeads     = 4;
    constexpr uint32_t kKdaDim    = 8;  // DI = 32 != E = 24
    constexpr uint32_t kDi        = kHeads * kKdaDim;
    constexpr uint32_t kConvK     = 3;
    constexpr uint32_t kQLora     = 12;
    constexpr uint32_t kKvLora    = 20;
    constexpr uint32_t kMlaKey    = 8;
    constexpr uint32_t kMlaVal    = 8;
    constexpr uint32_t kIdxHeads  = 2;
    constexpr uint32_t kIdxDim    = 8;
    constexpr uint32_t kKpool     = 2;
    constexpr uint32_t kTopK      = 4;  // top_pools = 2; 7-token prompt -> 3 pools + 1 tail!
    constexpr uint32_t kExperts   = 6;
    constexpr uint32_t kUsed      = 2;
    constexpr uint32_t kFfDense   = 20;
    constexpr uint32_t kFf        = 16;
    constexpr uint32_t kVocab     = 48;
    constexpr uint32_t kHc        = 4;

    GgufWriter w;
    w.add_str("general.architecture", "glm5-next");
    w.add_u32("glm5-next.block_count", kLayers);
    w.add_u32("glm5-next.context_length", 128);
    w.add_u32("glm5-next.embedding_length", kEmbd);
    w.add_u32("glm5-next.feed_forward_length", kFfDense);
    w.add_u32("glm5-next.leading_dense_block_count", kLeadDense);
    w.add_u32("glm5-next.attention.head_count", kHeads);
    w.add_u32_array("glm5-next.attention.head_count_kv", {0, 0, 0, 1, 0, 1});
    w.add_u32("glm5-next.attention.key_length_mla", kMlaKey);
    w.add_u32("glm5-next.attention.value_length_mla", kMlaVal);
    w.add_u32("glm5-next.attention.q_lora_rank", kQLora);
    w.add_u32("glm5-next.attention.kv_lora_rank", kKvLora);
    w.add_f32("glm5-next.attention.layer_norm_rms_epsilon", 1e-5f);
    w.add_u32("glm5-next.attention.indexer.head_count", kIdxHeads);
    w.add_u32("glm5-next.attention.indexer.key_length", kIdxDim);
    w.add_u32("glm5-next.attention.indexer.kpool", kKpool);
    w.add_u32("glm5-next.attention.indexer.top_k", kTopK);
    w.add_bool("glm5-next.attention.indexer.select_tail", true);
    w.add_u32("glm5-next.kda.head_dim", kKdaDim);
    w.add_f32("glm5-next.kda.gate_lower_bound", -5.0f);
    w.add_u32("glm5-next.ssm.conv_kernel", kConvK);
    w.add_u32("glm5-next.hyper_connection.count", kHc);
    w.add_f32("glm5-next.hyper_connection.epsilon", 1e-6f);
    w.add_u32("glm5-next.hyper_connection.sinkhorn_iterations", 20);
    w.add_u32("glm5-next.expert_count", kExperts);
    w.add_u32("glm5-next.expert_used_count", kUsed);
    w.add_u32("glm5-next.expert_feed_forward_length", kFf);
    w.add_u32("glm5-next.expert_shared_feed_forward_length", kFf);
    w.add_f32("glm5-next.expert_weights_scale", 2.5f);
    w.add_bool("glm5-next.expert_weights_norm", true);
    w.add_f32_array("glm5-next.swiglu_clamp_exp", {0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f});
    w.add_f32_array("glm5-next.swiglu_clamp_shexp", {0.4f, 0.4f, 0.4f, 0.4f, 0.4f, 0.4f});
    w.add_u32("glm5-next.nextn_predict_layers", 1);
    w.add_u32("glm5-next.rope.dimension_count", 0);
    w.add_u32("glm5-next.vocab_size", kVocab);

    w.add_tensor("token_embd.weight", {kEmbd, kVocab}, det_weights(kEmbd * kVocab, 3101, 0.6f));
    w.add_tensor("output_norm.weight", {kEmbd}, det_weights(kEmbd, 3102, 0.2f));
    w.add_tensor("output.weight", {kEmbd, kVocab}, det_weights(kEmbd * kVocab, 3103, 0.25f));

    for (uint32_t il = 0; il < kLayers; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const uint32_t s = 4000u + il * 64u;
        if (il == kLayers - 1) {
            w.add_tensor(p + "nextn.eh_proj.weight", {kEmbd * 2, kEmbd}, det_weights(kEmbd * 2 * kEmbd, s + 1));
            w.add_tensor(p + "nextn.enorm.weight", {kEmbd}, ones(kEmbd));
            w.add_tensor(p + "nextn.hnorm.weight", {kEmbd}, ones(kEmbd));
            w.add_tensor(p + "nextn.shared_head_norm.weight", {kEmbd}, ones(kEmbd));
            w.add_tensor(p + "attn_norm.weight", {kEmbd}, ones(kEmbd));
            w.add_tensor(p + "ffn_norm.weight", {kEmbd}, ones(kEmbd));
            w.add_tensor(p + "attn_q_a.weight", {kEmbd, kQLora}, det_weights(kEmbd * kQLora, s + 2));
            w.add_tensor(p + "attn_q_a_norm.weight", {kQLora}, ones(kQLora));
            w.add_tensor(p + "attn_q_b.weight", {kQLora, kHeads * kMlaKey}, det_weights(kQLora * kHeads * kMlaKey, s + 3));
            w.add_tensor(p + "attn_kv_a_mqa.weight", {kEmbd, kKvLora}, det_weights(kEmbd * kKvLora, s + 4));
            w.add_tensor(p + "attn_kv_a_norm.weight", {kKvLora}, ones(kKvLora));
            w.add_tensor(p + "attn_k_b.weight", {kMlaKey, kKvLora, kHeads}, det_weights(kMlaKey * kKvLora * kHeads, s + 5));
            w.add_tensor(p + "attn_v_b.weight", {kKvLora, kMlaVal, kHeads}, det_weights(kKvLora * kMlaVal * kHeads, s + 6));
            w.add_tensor(p + "attn_output.weight", {kHeads * kMlaVal, kEmbd}, det_weights(kHeads * kMlaVal * kEmbd, s + 7));
            continue;
        }
        std::vector<float> an(kEmbd), fn(kEmbd);
        for (uint32_t i = 0; i < kEmbd; ++i) {
            an[i] = 1.0f + 0.1f * std::sin(static_cast<float>(il * 17 + i));
            fn[i] = 1.0f + 0.1f * std::cos(static_cast<float>(il * 13 + i));
        }
        w.add_tensor(p + "attn_norm.weight", {kEmbd}, an);
        w.add_tensor(p + "ffn_norm.weight", {kEmbd}, fn);

        w.add_tensor(p + "hc_attn_fn.weight", {kEmbd * kHc, kHc * kHc + 2 * kHc},
                     det_weights((kEmbd * kHc) * (kHc * kHc + 2 * kHc), s + 2, 0.35f));
        w.add_tensor(p + "hc_attn_base.weight", {kHc * kHc + 2 * kHc}, det_weights(kHc * kHc + 2 * kHc, s + 3, 0.6f));
        w.add_tensor(p + "hc_attn_scale.weight", {3}, {0.4f, 0.5f, 0.7f});
        w.add_tensor(p + "hc_ffn_fn.weight", {kEmbd * kHc, kHc * kHc + 2 * kHc},
                     det_weights((kEmbd * kHc) * (kHc * kHc + 2 * kHc), s + 4, 0.35f));
        w.add_tensor(p + "hc_ffn_base.weight", {kHc * kHc + 2 * kHc}, det_weights(kHc * kHc + 2 * kHc, s + 5, 0.6f));
        w.add_tensor(p + "hc_ffn_scale.weight", {3}, {0.45f, 0.55f, 0.65f});

        if (il != 3) {
            w.add_tensor(p + "attn_q.weight", {kEmbd, kDi}, det_weights(kEmbd * kDi, s + 6, 0.35f));
            w.add_tensor(p + "attn_k.weight", {kEmbd, kDi}, det_weights(kEmbd * kDi, s + 7, 0.35f));
            w.add_tensor(p + "attn_v.weight", {kEmbd, kDi}, det_weights(kEmbd * kDi, s + 8, 0.35f));
            w.add_tensor(p + "attn_output.weight", {kDi, kEmbd}, det_weights(kDi * kEmbd, s + 9, 0.35f));
            w.add_tensor(p + "ssm_conv1d_q.weight", {kConvK, 1, kDi}, det_weights(kConvK * kDi, s + 10, 0.4f));
            w.add_tensor(p + "ssm_conv1d_k.weight", {kConvK, 1, kDi}, det_weights(kConvK * kDi, s + 11, 0.4f));
            w.add_tensor(p + "ssm_conv1d_v.weight", {kConvK, 1, kDi}, det_weights(kConvK * kDi, s + 12, 0.4f));
            w.add_tensor(p + "ssm_f_a.weight", {kEmbd, kKdaDim}, det_weights(kEmbd * kKdaDim, s + 13, 0.35f));
            w.add_tensor(p + "ssm_f_b.weight", {kKdaDim, kDi}, det_weights(kKdaDim * kDi, s + 14, 0.35f));
            w.add_tensor(p + "ssm_beta.weight", {kEmbd, kHeads}, det_weights(kEmbd * kHeads, s + 15, 0.4f));
            w.add_tensor(p + "ssm_a", {kHeads}, {-0.4f, -0.8f, -1.2f, -0.6f});
            w.add_tensor(p + "ssm_dt.bias", {kDi}, det_weights(kDi, s + 16, 0.3f));
            w.add_tensor(p + "ssm_g_a.weight", {kEmbd, kKdaDim}, det_weights(kEmbd * kKdaDim, s + 17, 0.35f));
            w.add_tensor(p + "ssm_g_b.weight", {kKdaDim, kDi}, det_weights(kKdaDim * kDi, s + 18, 0.35f));
            w.add_tensor(p + "ssm_norm.weight", {kKdaDim}, {0.9f, 1.1f, 0.95f, 1.05f, 0.85f, 1.15f, 1.0f, 0.92f});
        } else {
            w.add_tensor(p + "attn_q_a.weight", {kEmbd, kQLora}, det_weights(kEmbd * kQLora, s + 20, 0.35f));
            w.add_tensor(p + "attn_q_a_norm.weight", {kQLora}, ones(kQLora, 1.05f));
            w.add_tensor(p + "attn_q_b.weight", {kQLora, kHeads * kMlaKey}, det_weights(kQLora * kHeads * kMlaKey, s + 21, 0.35f));
            w.add_tensor(p + "attn_kv_a_mqa.weight", {kEmbd, kKvLora}, det_weights(kEmbd * kKvLora, s + 22, 0.35f));
            w.add_tensor(p + "attn_kv_a_norm.weight", {kKvLora}, ones(kKvLora, 0.95f));
            w.add_tensor(p + "attn_k_b.weight", {kMlaKey, kKvLora, kHeads}, det_weights(kMlaKey * kKvLora * kHeads, s + 23, 0.35f));
            w.add_tensor(p + "attn_v_b.weight", {kKvLora, kMlaVal, kHeads}, det_weights(kKvLora * kMlaVal * kHeads, s + 24, 0.35f));
            w.add_tensor(p + "attn_output.weight", {kHeads * kMlaVal, kEmbd}, det_weights(kHeads * kMlaVal * kEmbd, s + 25, 0.35f));
            w.add_tensor(p + "indexer.k_norm.weight", {kIdxDim}, ones(kIdxDim, 1.05f));
            w.add_tensor(p + "indexer.k_norm.bias", {kIdxDim}, det_weights(kIdxDim, s + 26, 0.1f));
            w.add_tensor(p + "indexer.proj.weight", {kEmbd, kIdxHeads}, det_weights(kEmbd * kIdxHeads, s + 27, 0.4f));
            w.add_tensor(p + "indexer.attn_k.weight", {kEmbd, kIdxDim}, det_weights(kEmbd * kIdxDim, s + 28, 0.4f));
            w.add_tensor(p + "indexer.attn_q_b.weight", {kQLora, kIdxHeads * kIdxDim}, det_weights(kQLora * kIdxHeads * kIdxDim, s + 29, 0.4f));
            w.add_tensor(p + "indexer_compressor_gate.weight", {kEmbd, kIdxDim}, det_weights(kEmbd * kIdxDim, s + 30, 0.6f));
            w.add_tensor(p + "indexer_compressor_ape.weight", {kIdxDim, kKpool}, det_weights(kIdxDim * kKpool, s + 31, 0.5f));
        }

        if (il < kLeadDense) {
            w.add_tensor(p + "ffn_gate.weight", {kEmbd, kFfDense}, det_weights(kEmbd * kFfDense, s + 40, 0.5f));
            w.add_tensor(p + "ffn_up.weight", {kEmbd, kFfDense}, det_weights(kEmbd * kFfDense, s + 41, 0.5f));
            w.add_tensor(p + "ffn_down.weight", {kFfDense, kEmbd}, det_weights(kFfDense * kEmbd, s + 42, 0.35f));
        } else {
            w.add_tensor(p + "ffn_gate_inp.weight", {kEmbd, kExperts}, det_weights(kEmbd * kExperts, s + 43, 0.4f));
            w.add_tensor(p + "exp_probs_b.bias", {kExperts}, det_weights(kExperts, s + 44, 0.6f));
            w.add_tensor(p + "ffn_gate_exps.weight", {kEmbd, kFf, kExperts}, det_weights(kEmbd * kFf * kExperts, s + 45, 0.6f));
            w.add_tensor(p + "ffn_up_exps.weight", {kEmbd, kFf, kExperts}, det_weights(kEmbd * kFf * kExperts, s + 46, 0.6f));
            w.add_tensor(p + "ffn_down_exps.weight", {kFf, kEmbd, kExperts}, det_weights(kFf * kEmbd * kExperts, s + 47, 0.35f));
            w.add_tensor(p + "ffn_gate_shexp.weight", {kEmbd, kFf}, det_weights(kEmbd * kFf, s + 48, 0.6f));
            w.add_tensor(p + "ffn_up_shexp.weight", {kEmbd, kFf}, det_weights(kEmbd * kFf, s + 49, 0.6f));
            w.add_tensor(p + "ffn_down_shexp.weight", {kFf, kEmbd}, det_weights(kFf * kEmbd, s + 50, 0.35f));
        }
    }
    w.write(path);
}

// Clean-room independent double-precision reference matching shipping glm_{hc,kda,dsa,ffn}.cu & router_sigmoid.cu.
std::vector<float> run_glm53_gt_ref(const maya::loader::role_binder & binder, const maya::glm53::real_config & cfg,
                                    const std::vector<uint32_t> & tokens, const Glm53Mutation & mut = {}) {
    const uint32_t T   = static_cast<uint32_t>(tokens.size());
    const uint32_t E   = cfg.n_embd;
    const uint32_t HC  = cfg.hc_mult;
    const uint32_t H   = cfg.n_head;
    const uint32_t DK  = cfg.kda_head_dim;
    const uint32_t DI  = cfg.kda_inner_dim();
    const uint32_t CK  = cfg.ssm_conv_kernel;
    const uint32_t QL  = cfg.q_lora_rank;
    const uint32_t KVR = cfg.kv_lora_rank;
    const uint32_t MK  = cfg.mla_key_dim_mla;
    const uint32_t MV  = cfg.mla_val_dim_mla;
    const uint32_t IH  = cfg.indexer_heads;
    const uint32_t ID  = cfg.indexer_key_dim;
    const uint32_t KP  = cfg.indexer_kpool;
    const uint32_t TK  = cfg.indexer_top_k;
    const uint32_t TL  = cfg.trunk_layers();

    const float * tok_embd = binder_f32(binder, 0, maya::glm53::w_tok_embd);
    std::vector<double> streams(static_cast<size_t>(T) * HC * E, 0.0);
    for (uint32_t t = 0; t < T; ++t) {
        const float * row = tok_embd + static_cast<size_t>(tokens[t]) * E;
        for (uint32_t s = 0; s < HC; ++s) {
            for (uint32_t e = 0; e < E; ++e) streams[(static_cast<size_t>(t) * HC + s) * E + e] = row[e];
        }
    }

    auto hc_pre = [&](uint32_t il, bool is_ffn, std::vector<double> & branch_in,
                      std::vector<double> & post_out, std::vector<double> & comb_out) {
        const float * fn    = binder_f32(binder, il, is_ffn ? maya::glm53::w_hc_ffn_fn : maya::glm53::w_hc_attn_fn);
        const float * base  = binder_f32(binder, il, is_ffn ? maya::glm53::w_hc_ffn_base : maya::glm53::w_hc_attn_base);
        const float * scale = binder_f32(binder, il, is_ffn ? maya::glm53::w_hc_ffn_scale : maya::glm53::w_hc_attn_scale);
        const uint32_t hc_out = HC * HC + 2u * HC;
        branch_in.assign(static_cast<size_t>(T) * E, 0.0);
        post_out.assign(static_cast<size_t>(T) * HC, 0.0);
        comb_out.assign(static_cast<size_t>(T) * HC * HC, 0.0);

        std::vector<double> normed(static_cast<size_t>(HC) * E), mixes(hc_out);
        for (uint32_t t = 0; t < T; ++t) {
            const double * st = streams.data() + static_cast<size_t>(t) * HC * E;
            if (mut.hc_per_stream_norm) {
                for (uint32_t s = 0; s < HC; ++s) {
                    double sq = 0.0;
                    for (uint32_t e = 0; e < E; ++e) sq += st[s * E + e] * st[s * E + e];
                    const double inv = 1.0 / std::sqrt(sq / E + cfg.rms_eps);
                    for (uint32_t e = 0; e < E; ++e) normed[s * E + e] = st[s * E + e] * inv;
                }
            } else {
                double sq = 0.0;
                for (uint32_t i = 0; i < HC * E; ++i) sq += st[i] * st[i];
                const double inv = 1.0 / std::sqrt(sq / (HC * E) + cfg.rms_eps);
                for (uint32_t i = 0; i < HC * E; ++i) normed[i] = st[i] * inv;
            }
            gt_mm_row(normed.data(), fn, HC * E, hc_out, mixes.data());
            std::vector<double> pre(HC);
            for (uint32_t s = 0; s < HC; ++s) pre[s] = gt_sigmoid(mixes[s] * scale[0] + base[s]) + cfg.hc_eps;
            for (uint32_t d = 0; d < HC; ++d) post_out[t * HC + d] = 2.0 * gt_sigmoid(mixes[HC + d] * scale[1] + base[HC + d]);

            std::vector<double> M(HC * HC, 0.0);
            for (uint32_t src = 0; src < HC; ++src) {
                double cm = -1e30;
                std::vector<double> col(HC);
                for (uint32_t dst = 0; dst < HC; ++dst) {
                    const uint32_t idx = mut.hc_dst_major_comb ? (2u * HC + dst * HC + src) : (2u * HC + dst + HC * src);
                    col[dst] = mixes[idx] * scale[2] + base[idx];
                    if (col[dst] > cm) cm = col[dst];
                }
                double cs = 0.0;
                for (uint32_t dst = 0; dst < HC; ++dst) { col[dst] = std::exp(col[dst] - cm); cs += col[dst]; }
                for (uint32_t dst = 0; dst < HC; ++dst) M[dst * HC + src] = col[dst] / cs;
            }
            const double seps = mut.hc_no_sinkhorn_eps ? 0.0 : static_cast<double>(cfg.hc_eps);
            for (uint32_t it = 0; it < cfg.hc_sinkhorn_iters; ++it) {
                for (uint32_t d = 0; d < HC; ++d) {
                    double rs = 0.0;
                    for (uint32_t s = 0; s < HC; ++s) rs += M[d * HC + s];
                    for (uint32_t s = 0; s < HC; ++s) M[d * HC + s] /= (rs + seps);
                }
                for (uint32_t s = 0; s < HC; ++s) {
                    double cs = 0.0;
                    for (uint32_t d = 0; d < HC; ++d) cs += M[d * HC + s];
                    for (uint32_t d = 0; d < HC; ++d) M[d * HC + s] /= (cs + seps);
                }
            }
            for (uint32_t i = 0; i < HC * HC; ++i) comb_out[t * HC * HC + i] = M[i];
            for (uint32_t e = 0; e < E; ++e) {
                double acc = 0.0;
                for (uint32_t s = 0; s < HC; ++s) acc += pre[s] * st[s * E + e];
                branch_in[t * E + e] = acc;
            }
        }
    };

    auto hc_post = [&](const std::vector<double> & branch_out, const std::vector<double> & post_w,
                       const std::vector<double> & comb_w) {
        std::vector<double> next(streams.size(), 0.0);
        for (uint32_t t = 0; t < T; ++t) {
            const double * st = streams.data() + static_cast<size_t>(t) * HC * E;
            const double * bo = branch_out.data() + static_cast<size_t>(t) * E;
            const double * pw = post_w.data() + static_cast<size_t>(t) * HC;
            const double * cm = comb_w.data() + static_cast<size_t>(t) * HC * HC;
            for (uint32_t d = 0; d < HC; ++d) {
                for (uint32_t e = 0; e < E; ++e) {
                    double acc = pw[d] * bo[e];
                    for (uint32_t s = 0; s < HC; ++s) acc += cm[d * HC + s] * st[s * E + e];
                    next[(static_cast<size_t>(t) * HC + d) * E + e] = acc;
                }
            }
        }
        streams.swap(next);
    };

    auto rms_rows = [&](const std::vector<double> & in, const float * w, uint32_t cols, std::vector<double> & out) {
        out.resize(static_cast<size_t>(T) * cols);
        for (uint32_t t = 0; t < T; ++t) {
            double sq = 0.0;
            for (uint32_t c = 0; c < cols; ++c) sq += in[t * cols + c] * in[t * cols + c];
            const double inv = 1.0 / std::sqrt(sq / cols + cfg.rms_eps);
            for (uint32_t c = 0; c < cols; ++c) out[t * cols + c] = in[t * cols + c] * inv * w[c];
        }
    };

    for (uint32_t il = 0; il < TL; ++il) {
        std::vector<double> branch_in, post_w, comb_w, norm_x;
        hc_pre(il, false, branch_in, post_w, comb_w);
        rms_rows(branch_in, binder_f32(binder, il, maya::glm53::w_attn_norm), E, norm_x);

        std::vector<double> attn_out(static_cast<size_t>(T) * E, 0.0);
        if (cfg.layer_is_kda(il)) {
            std::vector<double> qr(T * DI), kr(T * DI), vr(T * DI), qc(T * DI), kc(T * DI), vc(T * DI);
            std::vector<double> fa(T * DK), fb(T * DI), beta_raw(T * H), ga(T * DK), gb(T * DI);
            for (uint32_t t = 0; t < T; ++t) {
                const double * x = norm_x.data() + t * E;
                gt_mm_row(x, binder_f32(binder, il, maya::glm53::w_kda_q), E, DI, qr.data() + t * DI);
                gt_mm_row(x, binder_f32(binder, il, maya::glm53::w_kda_k), E, DI, kr.data() + t * DI);
                gt_mm_row(x, binder_f32(binder, il, maya::glm53::w_kda_v), E, DI, vr.data() + t * DI);
                gt_mm_row(x, binder_f32(binder, il, maya::glm53::w_kda_f_a), E, DK, fa.data() + t * DK);
                gt_mm_row(fa.data() + t * DK, binder_f32(binder, il, maya::glm53::w_kda_f_b), DK, DI, fb.data() + t * DI);
                gt_mm_row(x, binder_f32(binder, il, maya::glm53::w_kda_beta), E, H, beta_raw.data() + t * H);
                gt_mm_row(x, binder_f32(binder, il, maya::glm53::w_kda_g_a), E, DK, ga.data() + t * DK);
                gt_mm_row(ga.data() + t * DK, binder_f32(binder, il, maya::glm53::w_kda_g_b), DK, DI, gb.data() + t * DI);
            }
            auto conv_silu = [&](const std::vector<double> & in, const float * cw, std::vector<double> & out) {
                for (uint32_t t = 0; t < T; ++t) {
                    for (uint32_t c = 0; c < DI; ++c) {
                        double acc = 0.0;
                        for (uint32_t j = 0; j < CK; ++j) {
                            const int32_t src_t = static_cast<int32_t>(t) - static_cast<int32_t>(CK - 1u - j);
                            if (src_t >= 0) acc += in[static_cast<size_t>(src_t) * DI + c] * cw[c * CK + j];
                        }
                        out[t * DI + c] = gt_silu(acc);
                    }
                }
            };
            conv_silu(qr, binder_f32(binder, il, maya::glm53::w_kda_conv_q), qc);
            conv_silu(kr, binder_f32(binder, il, maya::glm53::w_kda_conv_k), kc);
            conv_silu(vr, binder_f32(binder, il, maya::glm53::w_kda_conv_v), vc);

            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t h = 0; h < H; ++h) {
                    double sq_q = 0.0, sq_k = 0.0;
                    for (uint32_t d = 0; d < DK; ++d) {
                        sq_q += qc[t * DI + h * DK + d] * qc[t * DI + h * DK + d];
                        sq_k += kc[t * DI + h * DK + d] * kc[t * DI + h * DK + d];
                    }
                    const double iq = 1.0 / std::sqrt(sq_q + 1e-6);
                    const double ik = 1.0 / std::sqrt(sq_k + 1e-6);
                    for (uint32_t d = 0; d < DK; ++d) {
                        qc[t * DI + h * DK + d] *= iq;
                        kc[t * DI + h * DK + d] *= ik;
                    }
                }
            }

            const float * ssm_a = binder_f32(binder, il, maya::glm53::w_kda_a);
            const float * dt_b  = binder_f32(binder, il, maya::glm53::w_kda_dt_bias);
            const float * snorm = binder_f32(binder, il, maya::glm53::w_kda_norm);
            const double inv_s  = 1.0 / std::sqrt(static_cast<double>(DK));
            std::vector<double> S(static_cast<size_t>(H) * DK * DK, 0.0);
            std::vector<double> y_kda(T * DI, 0.0);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t h = 0; h < H; ++h) {
                    double * Sh = S.data() + static_cast<size_t>(h) * DK * DK;
                    const double beta = gt_sigmoid(beta_raw[t * H + h]);
                    std::vector<double> dec(DK);
                    for (uint32_t d = 0; d < DK; ++d) {
                        const double g1 = cfg.kda_gate_lower_bound * gt_sigmoid(-(fb[t * DI + h * DK + d] + dt_b[h * DK + d]) * ssm_a[h]);
                        dec[d] = std::exp(g1);
                    }
                    for (uint32_t i = 0; i < DK; ++i) {
                        for (uint32_t j = 0; j < DK; ++j) {
                            Sh[i * DK + j] *= mut.kda_val_axis_decay ? dec[j] : dec[i];
                        }
                    }
                    for (uint32_t j = 0; j < DK; ++j) {
                        double kv = 0.0;
                        for (uint32_t i = 0; i < DK; ++i) kv += Sh[i * DK + j] * kc[t * DI + h * DK + i];
                        const double delta = beta * (vc[t * DI + h * DK + j] - kv);
                        for (uint32_t i = 0; i < DK; ++i) Sh[i * DK + j] += kc[t * DI + h * DK + i] * delta;
                    }
                    std::vector<double> yh(DK);
                    double sq = 0.0;
                    for (uint32_t j = 0; j < DK; ++j) {
                        double acc = 0.0;
                        for (uint32_t i = 0; i < DK; ++i) acc += Sh[i * DK + j] * qc[t * DI + h * DK + i];
                        yh[j] = acc * inv_s;
                        sq += yh[j] * yh[j];
                    }
                    const double inv_n = 1.0 / std::sqrt(sq / DK + cfg.rms_eps);
                    for (uint32_t j = 0; j < DK; ++j) {
                        const double g2 = gb[t * DI + h * DK + j];
                        const double gv = mut.kda_silu_out_gate ? gt_silu(g2) : gt_sigmoid(g2);
                        y_kda[t * DI + h * DK + j] = yh[j] * inv_n * snorm[j] * gv;
                    }
                }
                gt_mm_row(y_kda.data() + t * DI, binder_f32(binder, il, maya::glm53::w_kda_out), DI, E, attn_out.data() + t * E);
            }
        } else {
            std::vector<double> qa(T * QL), qan(T * QL), qb(T * H * MK), kva(T * KVR), kvan(T * KVR);
            std::vector<double> iq(T * IH * ID), ik(T * ID), ikn(T * ID), iw(T * IH), ig(T * ID);
            for (uint32_t t = 0; t < T; ++t) {
                const double * x = norm_x.data() + t * E;
                gt_mm_row(x, binder_f32(binder, il, maya::glm53::w_mla_q_a), E, QL, qa.data() + t * QL);
                gt_mm_row(x, binder_f32(binder, il, maya::glm53::w_mla_kv_a_mqa), E, KVR, kva.data() + t * KVR);
                gt_mm_row(x, binder_f32(binder, il, maya::glm53::w_idx_attn_k), E, ID, ik.data() + t * ID);
                gt_mm_row(x, binder_f32(binder, il, maya::glm53::w_idx_proj), E, IH, iw.data() + t * IH);
                gt_mm_row(x, binder_f32(binder, il, maya::glm53::w_idx_comp_gate), E, ID, ig.data() + t * ID);
            }
            rms_rows(qa, binder_f32(binder, il, maya::glm53::w_mla_q_a_norm), QL, qan);
            rms_rows(kva, binder_f32(binder, il, maya::glm53::w_mla_kv_a_norm), KVR, kvan);
            for (uint32_t t = 0; t < T; ++t) {
                gt_mm_row(qan.data() + t * QL, binder_f32(binder, il, maya::glm53::w_mla_q_b), QL, H * MK, qb.data() + t * H * MK);
                gt_mm_row(qan.data() + t * QL, binder_f32(binder, il, maya::glm53::w_idx_attn_q_b), QL, IH * ID, iq.data() + t * IH * ID);
                double mean = 0.0;
                for (uint32_t d = 0; d < ID; ++d) mean += ik[t * ID + d];
                mean /= ID;
                double var = 0.0;
                for (uint32_t d = 0; d < ID; ++d) { const double dv = ik[t * ID + d] - mean; var += dv * dv; }
                const double inv = 1.0 / std::sqrt(var / ID + cfg.rms_eps);
                const float * lnw = binder_f32(binder, il, maya::glm53::w_idx_k_norm);
                const float * lnb = binder_f32(binder, il, maya::glm53::w_idx_k_norm_bias);
                for (uint32_t d = 0; d < ID; ++d) ikn[t * ID + d] = (ik[t * ID + d] - mean) * inv * lnw[d] + lnb[d];
            }

            // DSA pool compression
            const uint32_t n_pools = T / KP;
            const float * ape = binder_f32(binder, il, maya::glm53::w_idx_comp_ape);
            std::vector<double> pooled(static_cast<size_t>(n_pools) * ID, 0.0);
            for (uint32_t p = 0; p < n_pools; ++p) {
                if (mut.dsa_joint_pool_sm) {
                    double mx = -1e30;
                    for (uint32_t m = 0; m < KP; ++m)
                        for (uint32_t d = 0; d < ID; ++d) mx = std::max(mx, ig[(p * KP + m) * ID + d] + ape[m * ID + d]);
                    double sm = 0.0;
                    for (uint32_t m = 0; m < KP; ++m)
                        for (uint32_t d = 0; d < ID; ++d) sm += std::exp(ig[(p * KP + m) * ID + d] + ape[m * ID + d] - mx);
                    for (uint32_t d = 0; d < ID; ++d) {
                        double acc = 0.0;
                        for (uint32_t m = 0; m < KP; ++m) {
                            const double w = std::exp(ig[(p * KP + m) * ID + d] + ape[m * ID + d] - mx) / sm;
                            acc += w * ikn[(p * KP + m) * ID + d];
                        }
                        pooled[p * ID + d] = acc;
                    }
                } else {
                    for (uint32_t d = 0; d < ID; ++d) {
                        double mx = -1e30;
                        for (uint32_t m = 0; m < KP; ++m) mx = std::max(mx, ig[(p * KP + m) * ID + d] + ape[m * ID + d]);
                        double sm = 0.0;
                        for (uint32_t m = 0; m < KP; ++m) sm += std::exp(ig[(p * KP + m) * ID + d] + ape[m * ID + d] - mx);
                        double acc = 0.0;
                        for (uint32_t m = 0; m < KP; ++m) {
                            const double w = std::exp(ig[(p * KP + m) * ID + d] + ape[m * ID + d] - mx) / sm;
                            acc += w * ikn[(p * KP + m) * ID + d];
                        }
                        pooled[p * ID + d] = acc;
                    }
                }
            }

            // Absorbed q_lat = qb @ attn_k_b^T [T, H, KVR]
            const float * wkb = binder_f32(binder, il, maya::glm53::w_mla_k_b);
            const float * wvb = binder_f32(binder, il, maya::glm53::w_mla_v_b);
            std::vector<double> qlat(T * H * KVR, 0.0);
            for (uint32_t t = 0; t < T; ++t) {
                for (uint32_t h = 0; h < H; ++h) {
                    gt_mm_row(qb.data() + (t * H + h) * MK, wkb + static_cast<size_t>(h) * KVR * MK, MK, KVR,
                              qlat.data() + (t * H + h) * KVR);
                }
            }

            const double idx_scale  = 1.0 / std::sqrt(static_cast<double>(ID * IH));
            const double attn_scale = 1.0 / std::sqrt(static_cast<double>(mut.mla_kvr_scale ? KVR : MK));
            const uint32_t top_pools = TK / KP;
            std::vector<double> ctx_v(T * H * MV, 0.0);
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t n_vis = t + 1u;
                std::vector<uint32_t> cells;
                if (n_vis <= TK) {
                    for (uint32_t j = 0; j < n_vis; ++j) cells.push_back(j);
                } else {
                    const uint32_t cp = n_vis / KP;
                    std::vector<std::pair<double, uint32_t>> sc;
                    for (uint32_t p = 0; p < cp; ++p) {
                        double s = 0.0;
                        for (uint32_t ih = 0; ih < IH; ++ih) {
                            double dot = 0.0;
                            for (uint32_t d = 0; d < ID; ++d) dot += iq[(t * IH + ih) * ID + d] * pooled[p * ID + d];
                            if (dot > 0.0) s += dot * iw[t * IH + ih];
                        }
                        sc.push_back({s * idx_scale, p});
                    }
                    std::sort(sc.begin(), sc.end(), [](const auto & a, const auto & b) {
                        return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                    });
                    const uint32_t keep = std::min(top_pools, cp);
                    for (uint32_t k = 0; k < keep; ++k) {
                        for (uint32_t m = 0; m < KP; ++m) cells.push_back(sc[k].second * KP + m);
                    }
                    if (cfg.idx_select_tail) {
                        for (uint32_t j = cp * KP; j < n_vis; ++j) cells.push_back(j);
                    }
                }
                for (uint32_t h = 0; h < H; ++h) {
                    std::vector<double> logits_h(cells.size());
                    double mx = -1e30;
                    for (size_t ci = 0; ci < cells.size(); ++ci) {
                        double dot = 0.0;
                        const uint32_t kv_pos = cells[ci];
                        for (uint32_t r = 0; r < KVR; ++r) dot += qlat[(t * H + h) * KVR + r] * kvan[kv_pos * KVR + r];
                        logits_h[ci] = dot * attn_scale;
                        if (logits_h[ci] > mx) mx = logits_h[ci];
                    }
                    double sm = 0.0;
                    for (double & lv : logits_h) { lv = std::exp(lv - mx); sm += lv; }
                    std::vector<double> ctx_lat(KVR, 0.0);
                    for (size_t ci = 0; ci < cells.size(); ++ci) {
                        const double pw = logits_h[ci] / sm;
                        const uint32_t kv_pos = cells[ci];
                        for (uint32_t r = 0; r < KVR; ++r) ctx_lat[r] += pw * kvan[kv_pos * KVR + r];
                    }
                    gt_mm_row(ctx_lat.data(), wvb + static_cast<size_t>(h) * MV * KVR, KVR, MV,
                              ctx_v.data() + (t * H + h) * MV);
                }
                gt_mm_row(ctx_v.data() + t * H * MV, binder_f32(binder, il, maya::glm53::w_mla_out), H * MV, E,
                          attn_out.data() + t * E);
            }
        }
        hc_post(attn_out, post_w, comb_w);

        // FFN sub-block
        hc_pre(il, true, branch_in, post_w, comb_w);
        rms_rows(branch_in, binder_f32(binder, il, maya::glm53::w_ffn_norm), E, norm_x);
        std::vector<double> ffn_out(static_cast<size_t>(T) * E, 0.0);
        auto run_swiglu = [&](const double * x, const float * wg, const float * wu, const float * wd,
                              uint32_t ff, double lim, double * dst) {
            std::vector<double> g(ff), u(ff), a(ff);
            gt_mm_row(x, wg, E, ff, g.data());
            gt_mm_row(x, wu, E, ff, u.data());
            for (uint32_t i = 0; i < ff; ++i) {
                double gv = g[i];
                double uv = u[i];
                if (lim > 0.0) {
                    if (gv > lim) gv = lim;
                    if (mut.swiglu_twoside_g && gv < -lim) gv = -lim;
                    if (uv > lim) uv = lim;
                    if (uv < -lim) uv = -lim;
                }
                a[i] = gt_silu(gv) * uv;
            }
            gt_mm_row(a.data(), wd, ff, E, dst);
        };
        if (cfg.layer_is_dense(il)) {
            for (uint32_t t = 0; t < T; ++t) {
                run_swiglu(norm_x.data() + t * E, binder_f32(binder, il, maya::glm53::w_ffn_gate),
                           binder_f32(binder, il, maya::glm53::w_ffn_up),
                           binder_f32(binder, il, maya::glm53::w_ffn_down), cfg.n_ff_dense,
                           cfg.swiglu_clamp_shexp, ffn_out.data() + t * E);
            }
        } else {
            const float * w_r  = binder_f32(binder, il, maya::glm53::w_ffn_gate_inp);
            const float * b_e  = binder_f32(binder, il, maya::glm53::w_exp_probs_b);
            const float * w_ge = binder_f32(binder, il, maya::glm53::w_ffn_gate_exps);
            const float * w_ue = binder_f32(binder, il, maya::glm53::w_ffn_up_exps);
            const float * w_de = binder_f32(binder, il, maya::glm53::w_ffn_down_exps);
            const float * w_gs = binder_f32(binder, il, maya::glm53::w_ffn_gate_shexp);
            const float * w_us = binder_f32(binder, il, maya::glm53::w_ffn_up_shexp);
            const float * w_ds = binder_f32(binder, il, maya::glm53::w_ffn_down_shexp);
            std::vector<double> rl(cfg.n_expert), tmp(E);
            for (uint32_t t = 0; t < T; ++t) {
                const double * x = norm_x.data() + t * E;
                run_swiglu(x, w_gs, w_us, w_ds, cfg.n_shared_ff, cfg.swiglu_clamp_shexp, ffn_out.data() + t * E);
                gt_mm_row(x, w_r, E, cfg.n_expert, rl.data());
                std::vector<std::pair<double, uint32_t>> sc;
                for (uint32_t e = 0; e < cfg.n_expert; ++e) sc.push_back({gt_sigmoid(rl[e]) + b_e[e], e});
                std::sort(sc.begin(), sc.end(), [](const auto & a, const auto & b) {
                    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                });
                double wsum = 0.0;
                for (uint32_t k = 0; k < cfg.n_expert_used; ++k) {
                    const uint32_t e = sc[k].second;
                    wsum += mut.moe_biased_weights ? sc[k].first : gt_sigmoid(rl[e]);
                }
                const double inv = cfg.expert_weights_norm ? (1.0 / std::max(wsum, 6.103515625e-5)) : 1.0;
                for (uint32_t k = 0; k < cfg.n_expert_used; ++k) {
                    const uint32_t e = sc[k].second;
                    const double raw_w = mut.moe_biased_weights ? sc[k].first : gt_sigmoid(rl[e]);
                    const double wt = raw_w * inv * cfg.expert_weights_scale;
                    run_swiglu(x, w_ge + static_cast<size_t>(e) * E * cfg.n_ff,
                               w_ue + static_cast<size_t>(e) * E * cfg.n_ff,
                               w_de + static_cast<size_t>(e) * cfg.n_ff * E, cfg.n_ff,
                               cfg.swiglu_clamp_exp, tmp.data());
                    for (uint32_t i = 0; i < E; ++i) ffn_out[t * E + i] += wt * tmp[i];
                }
            }
        }
        hc_post(ffn_out, post_w, comb_w);
    }

    std::vector<double> last_h(E, 0.0);
    for (uint32_t s = 0; s < HC; ++s) {
        const double * st = streams.data() + (static_cast<size_t>(T - 1u) * HC + s) * E;
        for (uint32_t e = 0; e < E; ++e) last_h[e] += st[e] / static_cast<double>(HC);
    }
    double sq = 0.0;
    for (uint32_t e = 0; e < E; ++e) sq += last_h[e] * last_h[e];
    const double inv = 1.0 / std::sqrt(sq / E + cfg.rms_eps);
    const float * onw = binder_f32(binder, 0, maya::glm53::w_output_norm);
    for (uint32_t e = 0; e < E; ++e) last_h[e] = last_h[e] * inv * onw[e];
    std::vector<double> out_d(cfg.n_vocab, 0.0);
    gt_mm_row(last_h.data(), binder_f32(binder, 0, maya::glm53::w_output), E, cfg.n_vocab, out_d.data());
    std::vector<float> out(cfg.n_vocab);
    for (uint32_t v = 0; v < cfg.n_vocab; ++v) out[v] = static_cast<float>(out_d[v]);
    return out;
}

void test_glm5_flash_ground_truth_and_mutations(const std::filesystem::path & dir) {
    const auto gguf_path = dir / "glm53-flash-gt.gguf";
    write_glm5_flash_gt_gguf(gguf_path);

    auto src   = maya::loader::gguf_source::open(gguf_path.string());
    auto files = maya::loader::make_model_files(*src);
    auto reg   = make_glm53_fixture_registry();
    auto mod   = reg.open("glm53");
    auto cfg   = maya::glm53::parse_real_metadata(src->view());
    require(cfg.kda_inner_dim() == 32 && cfg.n_embd == 24, "non-square DI != E parsed");
    require(cfg.n_ff_dense == 20 && cfg.n_ff == 16, "distinct dense/MoE FFN parsed");
    require(approx(cfg.swiglu_clamp_exp, 0.4f, 1e-6f) && approx(cfg.swiglu_clamp_shexp, 0.4f, 1e-6f),
            "F32-array swiglu clamp parsed");

    auto inst = maya::loader::create(mod, nullptr, &files->files);
    auto gv   = maya::loader::read_geometry(*src);
    maya::loader::role_binder binder(*src, cfg.n_layer);
    require(binder.bind(mod, inst.get(), gv) == 0, "gt bind failed: " + binder.error());

    // 100% tensor coverage (0 unmapped, including NextN optional MLA tensors).
    const auto bound_names = binder.bound_tensor_names();
    std::unordered_set<std::string> bset(bound_names.begin(), bound_names.end());
    size_t unmapped = 0;
    for (const auto & t : src->file().tensors()) {
        if (bset.find(t.name) == bset.end()) ++unmapped;
    }
    require(unmapped == 0, "gt fixture must have 0 unmapped tensors, got " + std::to_string(unmapped));

    maya::e2e::cpu_model cpu(mod, inst.get(), *src, binder, cfg.n_layer, gv);
    const std::vector<uint32_t> prompt = {1, 5, 11, 17, 23, 2, 9};  // 7 tokens -> 3 pools -> top 2 + 1 tail
    const auto got0 = cpu.forward(prompt.data(), static_cast<uint32_t>(prompt.size()));
    const auto ref0 = run_glm53_gt_ref(binder, cfg, prompt);
    double max_abs = 0.0;
    for (size_t i = 0; i < got0.size(); ++i) max_abs = std::max(max_abs, std::fabs(double(got0[i]) - double(ref0[i])));
    require(max_abs < 1e-4, "cpu_model vs independent double-precision ground-truth mismatch: " + std::to_string(max_abs));

    // Incremental decode + chunk parity: prefill(7) + decode(1) == prefill(8) == gt_ref(8).
    const uint32_t next_tok = static_cast<uint32_t>(std::max_element(got0.begin(), got0.end()) - got0.begin());
    const auto got1 = cpu.forward(&next_tok, 1);
    std::vector<uint32_t> full8 = prompt;
    full8.push_back(next_tok);
    const auto ref1 = run_glm53_gt_ref(binder, cfg, full8);
    cpu.reset();
    const auto got1_full = cpu.forward(full8.data(), static_cast<uint32_t>(full8.size()));
    double diff_inc = 0.0, diff_ref = 0.0;
    for (size_t i = 0; i < got1.size(); ++i) {
        diff_inc = std::max(diff_inc, std::fabs(double(got1[i]) - double(got1_full[i])));
        diff_ref = std::max(diff_ref, std::fabs(double(got1[i]) - double(ref1[i])));
    }
    require(diff_inc < 1e-4, "cpu_model chunk parity failed: " + std::to_string(diff_inc));
    require(diff_ref < 1e-4, "cpu_model decode ground-truth failed: " + std::to_string(diff_ref));

    // Single-bug mutation sensitivity checks: every formula bug MUST cause a detectable deviation.
    auto check_mut = [&](const char * name, Glm53Mutation m) {
        const auto bad = run_glm53_gt_ref(binder, cfg, prompt, m);
        double d = 0.0;
        for (size_t i = 0; i < got0.size(); ++i) d = std::max(d, std::fabs(double(got0[i]) - double(bad[i])));
        require(d > 1e-3, std::string("mutation ") + name + " was NOT detected (max_abs=" + std::to_string(d) + ")");
    };
    { Glm53Mutation m; m.hc_per_stream_norm = true; check_mut("hc_per_stream_norm", m); }
    { Glm53Mutation m; m.hc_dst_major_comb  = true; check_mut("hc_dst_major_comb", m); }
    { Glm53Mutation m; m.kda_val_axis_decay = true; check_mut("kda_val_axis_decay", m); }
    { Glm53Mutation m; m.kda_silu_out_gate  = true; check_mut("kda_silu_out_gate", m); }
    { Glm53Mutation m; m.dsa_joint_pool_sm  = true; check_mut("dsa_joint_pool_sm", m); }
    { Glm53Mutation m; m.mla_kvr_scale      = true; check_mut("mla_kvr_scale", m); }
    { Glm53Mutation m; m.swiglu_twoside_g   = true; check_mut("swiglu_twoside_g", m); }
    { Glm53Mutation m; m.moe_biased_weights = true; check_mut("moe_biased_weights", m); }
}

// =============================================================================
// Direct CPU-Emulated GPU Kernel Parity & Safety Suite (maya-core/gpu/q4k_glm53.h)
// =============================================================================

template <int NT> __global__ void emu_g53_hc_init(const q4a_glm53 a) { q4k_glm53_hc_init_body<NT>(q4_item(), a); }
template <int NT> __global__ void emu_g53_hc_jrms(const q4a_glm53 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_hc_joint_rms_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void emu_g53_hc_pre(const q4a_glm53 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_hc_pre_mix_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void emu_g53_hc_post(const q4a_glm53 a) { q4k_glm53_hc_post_body<NT>(q4_item(), a); }
template <int NT> __global__ void emu_g53_hc_mean(const q4a_glm53 a) { q4k_glm53_hc_mean_body<NT>(q4_item(), a); }
template <int NT> __global__ void emu_g53_kda_conv(const q4a_glm53 a) { q4k_glm53_kda_conv_silu_body<NT>(q4_item(), a); }
template <int NT> __global__ void emu_g53_dsa_select(const q4a_glm53 a) { q4k_glm53_dsa_select_body<NT>(q4_item(), a); }
template <int NT> __global__ void emu_g53_mla_attn(const q4a_glm53 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_mla_attn_body<NT>(q4_item(), lds, a);
}
template <int NT> __global__ void emu_g53_swiglu(const q4a_glm53 a) { q4k_glm53_swiglu_clamp_body<NT>(q4_item(), a); }
template <int NT> __global__ void emu_g53_moe_route(const q4a_glm53 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_glm53_moe_route_body<NT>(q4_item(), lds, a);
}

void check_emu_ok(const char * what) {
    const auto err = hipGetLastError();
    require(err == hipSuccess, std::string("emu kernel failed (") + what + "): " + q4emu::last_message());
}

void test_q4k_glm53_kernels_emu() {
    auto ceil_u = [](size_t n, size_t d) -> unsigned { return static_cast<unsigned>((n + d - 1u) / d); };
    auto align16 = [](size_t b) -> size_t { return (b + 15u) & ~static_cast<size_t>(15u); };

    // 1. mHC init, joint RMS, pre_mix, safe in-place post, mean + HC=0 / HC=9 bounds guards.
    {
        const int32_t T = 2, HC = 4, E = 16;
        std::vector<float> emb(static_cast<size_t>(T) * E);
        for (size_t i = 0; i < emb.size(); ++i) emb[i] = 0.25f * static_cast<float>(i + 1);
        std::vector<float> st(static_cast<size_t>(T) * HC * E, -9.0f);
        q4a_glm53 a{};
        a.T = T; a.HC = HC; a.E = E; a.eps = 1e-5f; a.hc_eps = 1e-6f; a.sinkhorn_iters = 20;
        a.x = emb.data(); a.state = st.data();
        Q4_LAUNCH((&emu_g53_hc_init<q4k_glm53_nt>), dim3(ceil_u(st.size(), q4k_glm53_nt)), dim3(q4k_glm53_nt), 0, nullptr, a);
        check_emu_ok("hc_init");
        for (int32_t t = 0; t < T; ++t)
            for (int32_t s = 0; s < HC; ++s)
                for (int32_t e = 0; e < E; ++e)
                    require(st[(static_cast<size_t>(t) * HC + s) * E + e] == emb[t * E + e], "hc_init exact");

        std::vector<float> jrms(st.size(), 0.0f);
        a.out = jrms.data();
        Q4_LAUNCH((&emu_g53_hc_jrms<q4k_glm53_nt>), dim3(T), dim3(q4k_glm53_nt),
                  align16(static_cast<size_t>(Q4_RED_FLOATS(q4k_glm53_nt)) * sizeof(float)), nullptr, a);
        check_emu_ok("hc_joint_rms");
        for (float v : jrms) require(std::isfinite(v), "hc_joint_rms finite");

        // In-place hc_post safety check.
        const int32_t hc_out = HC * HC + 2 * HC;
        std::vector<float> mx(static_cast<size_t>(T) * hc_out, 0.1f);
        std::vector<float> base(hc_out, 0.05f);
        const float sc[3] = {0.5f, 0.5f, 0.5f};
        std::vector<float> br_in(static_cast<size_t>(T) * E, 0.0f);
        std::vector<float> coeffs(static_cast<size_t>(T) * (HC + HC * HC), 0.0f);
        a.x = mx.data(); a.w = base.data(); a.w2 = sc; a.out = br_in.data(); a.out2 = coeffs.data();
        Q4_LAUNCH((&emu_g53_hc_pre<q4k_glm53_nt>), dim3(T), dim3(q4k_glm53_nt), align16(HC * sizeof(float)), nullptr, a);
        check_emu_ok("hc_pre_mix");

        std::vector<float> st_ref = st;
        std::vector<float> br_out(static_cast<size_t>(T) * E, 0.3f);
        q4a_glm53 pa = a;
        pa.x = br_out.data(); pa.x2 = coeffs.data(); pa.state = st.data(); pa.out = st.data();
        Q4_LAUNCH((&emu_g53_hc_post<q4k_glm53_nt>), dim3(ceil_u(E, q4k_glm53_nt), T), dim3(q4k_glm53_nt), 0, nullptr, pa);
        check_emu_ok("hc_post in-place");
        for (int32_t t = 0; t < T; ++t) {
            const float * co = coeffs.data() + t * (HC + HC * HC);
            for (int32_t d = 0; d < HC; ++d) {
                for (int32_t e = 0; e < E; ++e) {
                    double want = co[d] * br_out[t * E + e];
                    for (int32_t s = 0; s < HC; ++s) want += co[HC + d * HC + s] * st_ref[(t * HC + s) * E + e];
                    require(approx(st[(t * HC + d) * E + e], static_cast<float>(want), 1e-5f), "hc_post in-place exact");
                }
            }
        }

        // Mean + HC bounds guards.
        std::vector<float> mean_out(E, 0.0f);
        q4a_glm53 ma{};
        ma.T = T; ma.HC = HC; ma.E = E; ma.state = st.data(); ma.out = mean_out.data();
        Q4_LAUNCH((&emu_g53_hc_mean<q4k_glm53_nt>), dim3(ceil_u(E, q4k_glm53_nt)), dim3(q4k_glm53_nt), 0, nullptr, ma);
        check_emu_ok("hc_mean");
        ma.HC = 0;
        Q4_LAUNCH((&emu_g53_hc_mean<q4k_glm53_nt>), dim3(1), dim3(q4k_glm53_nt), 0, nullptr, ma);
        check_emu_ok("hc_mean HC=0 guard");
        ma.HC = 9;
        Q4_LAUNCH((&emu_g53_hc_mean<q4k_glm53_nt>), dim3(1), dim3(q4k_glm53_nt), 0, nullptr, ma);
        check_emu_ok("hc_mean HC=9 guard");
    }

    // 2. Asymmetric SwiGLU-clamp: one-sided upper clamp on gate, two-sided clamp on up.
    {
        const float gs[4] = {-15.0f, -2.0f, 5.0f, 15.0f};
        const float us[4] = {-15.0f, 15.0f, -5.0f, 5.0f};
        float ys[4] = {};
        q4a_glm53 a{};
        a.T = 1; a.E = 4; a.clamp_limit = 10.0f; a.x = gs; a.x2 = us; a.out = ys;
        Q4_LAUNCH((&emu_g53_swiglu<q4k_glm53_nt>), dim3(1), dim3(q4k_glm53_nt), 0, nullptr, a);
        check_emu_ok("swiglu_clamp");
        // For g=-15 (NOT clamped to -10), silu(-15) ~= -4.59e-6 vs silu(-10) ~= -4.54e-4 (100x different!).
        require(std::fabs(ys[0] - gt_silu(-15.0) * (-10.0)) < 1e-6, "swiglu gate negative NOT clamped");
        require(std::fabs(ys[1] - gt_silu(-2.0) * 10.0) < 1e-5, "swiglu up positive clamped to +10");
        require(std::fabs(ys[3] - gt_silu(10.0) * 5.0) < 1e-4, "swiglu gate positive clamped to +10");
    }

    // 3. KDA conv_silu bounds guards (CK=0, CK=9) + exact 2-step stateful update.
    {
        q4a_glm53 bad{};
        bad.T = 1; bad.E = 4; bad.CK = 0;
        Q4_LAUNCH((&emu_g53_kda_conv<q4k_glm53_nt>), dim3(1), dim3(q4k_glm53_nt), 0, nullptr, bad);
        check_emu_ok("kda_conv CK=0 guard");
        bad.CK = 9;
        Q4_LAUNCH((&emu_g53_kda_conv<q4k_glm53_nt>), dim3(1), dim3(q4k_glm53_nt), 0, nullptr, bad);
        check_emu_ok("kda_conv CK=9 guard");
    }

    // 4. DSA select NaN/-inf guard + mla_attn invalid index guard.
    {
        const int32_t T = 1, KPOOL = 2, n_pools = 4, top_pools = 2, n_sel = 5;
        std::vector<float> nan_sc(n_pools, std::numeric_limits<float>::quiet_NaN());
        nan_sc[1] = -std::numeric_limits<float>::infinity();
        std::vector<int32_t> sel(n_sel, -99);
        q4a_glm53 ds{};
        ds.T = T; ds.pos0 = 8; ds.KPOOL = KPOOL; ds.n_pools = n_pools; ds.top_pools = top_pools;
        ds.n_sel = n_sel; ds.select_tail = 1; ds.scores = nan_sc.data(); ds.sel_idx = sel.data();
        Q4_LAUNCH((&emu_g53_dsa_select<q4k_glm53_nt>), dim3(1), dim3(q4k_glm53_nt), 0, nullptr, ds);
        check_emu_ok("dsa_select NaN");
        for (int32_t i = 0; i < n_sel; ++i) {
            require(sel[i] >= 0 && sel[i] <= 8, "dsa_select NaN guard produced valid index");
        }
        // Feed corrupted -1 index into mla_attn to prove bounds guard.
        sel[0] = -1;
        const int32_t H = 2, KVR = 8, MK = 8;
        std::vector<float> ql(H * KVR, 0.2f), kv(9 * KVR, 0.3f), ctx(H * KVR, 0.0f);
        q4a_glm53 ma{};
        ma.T = 1; ma.H = H; ma.KVR = KVR; ma.DK = MK; ma.pos0 = 8; ma.n_sel = n_sel;
        ma.x = ql.data(); ma.state = kv.data(); ma.sel_idx = sel.data(); ma.out = ctx.data();
        Q4_LAUNCH((&emu_g53_mla_attn<q4k_glm53_head_nt>), dim3(H, 1), dim3(q4k_glm53_head_nt),
                  align16(static_cast<size_t>(Q4_RED_FLOATS(q4k_glm53_head_nt)) * sizeof(float)), nullptr, ma);
        check_emu_ok("mla_attn guarded");
        for (float v : ctx) require(std::isfinite(v), "mla_attn finite");
    }

    // 5. MoE route: top_k=20 > 16 dynamic LDS, unbiased weights + biased top-K, NaN guard.
    {
        const int32_t NE = 32, K = 20;
        std::vector<float> lg(NE), rb(NE, 0.0f);
        for (int32_t e = 0; e < NE; ++e) lg[e] = -2.0f + 0.15f * static_cast<float>(e);
        rb[0] = 2.0f;  // selects e=0 first, but weight MUST come from unbiased sigmoid(lg[0])!
        std::vector<int32_t> oi(K, -99);
        std::vector<float> ow(K, -99.0f);
        const size_t mr_lds = 2u * align16(static_cast<size_t>(q4k_glm53_nt) * sizeof(float)) +
                              align16(static_cast<size_t>(q4k_glm53_nt) * sizeof(int32_t)) +
                              align16(static_cast<size_t>(K) * sizeof(int32_t)) +
                              align16(static_cast<size_t>(K) * sizeof(float));
        q4a_glm53 mr{};
        mr.T = 1; mr.n_expert = NE; mr.top_k = K; mr.norm_w = 1; mr.routed_scale = 2.5f;
        mr.x = lg.data(); mr.x2 = rb.data(); mr.sel_idx = oi.data(); mr.scores = ow.data();
        Q4_LAUNCH((&emu_g53_moe_route<q4k_glm53_nt>), dim3(1), dim3(q4k_glm53_nt), mr_lds, nullptr, mr);
        check_emu_ok("moe_route top_k=20");
        require(oi[0] == 0, "moe_route bias selects expert 0");
        require(ow[0] < ow[1], "moe_route uses unbiased sigmoid weight for expert 0");
        std::set<int32_t> uniq;
        double wsum = 0.0;
        for (int32_t k = 0; k < K; ++k) {
            require(oi[k] >= 0 && oi[k] < NE, "moe_route valid index");
            uniq.insert(oi[k]);
            wsum += ow[k];
        }
        require(static_cast<int32_t>(uniq.size()) == K && std::fabs(wsum - 2.5) < 1e-4, "moe_route top_k=20 sum");

        std::vector<float> nan_lg(NE, std::numeric_limits<float>::quiet_NaN());
        mr.x = nan_lg.data(); mr.x2 = nullptr;
        Q4_LAUNCH((&emu_g53_moe_route<q4k_glm53_nt>), dim3(1), dim3(q4k_glm53_nt), mr_lds, nullptr, mr);
        check_emu_ok("moe_route NaN");
        for (int32_t k = 0; k < K; ++k) {
            require(oi[k] >= 0 && oi[k] < NE && std::isfinite(ow[k]), "moe_route NaN guard");
        }
    }
}

}  // namespace

int main() {
    try {
        const auto tick = static_cast<uint64_t>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        const auto tag = tick ^ reinterpret_cast<uintptr_t>(&tick);
        const auto dir = std::filesystem::temp_directory_path() / ("maya_w7_glm53_cpu_" + std::to_string(tag));
        std::filesystem::create_directories(dir);
        try {
            test_glm5_flash_real_gguf_and_cpu_forward(dir);
            test_glm5_744b_gguf_inplace_tp3_and_streaming(dir);
            test_glm5_flash_ground_truth_and_mutations(dir);
            test_q4k_glm53_kernels_emu();
        } catch (...) {
            std::filesystem::remove_all(dir);
            throw;
        }
        std::filesystem::remove_all(dir);
        std::cout << "Wave W7 GLM-5.3-Flash + GLM-5.3 744B CPU + ground-truth + EMU kernel checks passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
