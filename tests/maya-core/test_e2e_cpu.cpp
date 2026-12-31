// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/modules.md
//
// End-to-end CPU checks of the eight model modules (qwen4moe and the seven
// recipe modules). Each case writes a small GGUF fixture, opens it through the
// real GGUF reader and module loader, resolves metadata and tensors through
// the host view and binder, then runs the module's forward graph through the
// deterministic CPU reference for a prefill and decode step.

#include "include/maya/gguf_view.h"
#include "include/maya/model_recipe.h"
#include "q4_gguf.h"
#include "src/exec/cpu_model.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" const maya_module_v1 *q4_test_fixture_ik2_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_glm53_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_ds4_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_hy4_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_nemochonk_entry(uint32_t);

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace {

using maya::recipe::layer_recipe;

void require(bool ok, const std::string & what) {
    if (!ok) throw std::runtime_error("e2e cpu test failed: " + what);
}

uint64_t fnv1a(const std::string & s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

double unit_of(uint64_t seed, size_t i) {
    uint64_t x = seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 0x1234567ull);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return static_cast<double>(x >> 11) / static_cast<double>(1ull << 53) * 2.0 - 1.0;
}

struct TensorDef {
    std::string name;
    std::vector<int64_t> ne;
    uint32_t type = q4::T_F32;
    std::vector<uint8_t> bytes;
};

float tensor_value(const std::string & name, const std::vector<int64_t> & ne, size_t i, uint64_t seed) {
    const double u = unit_of(seed, i);
    if (ne.size() == 1) {
        if (name.find("norm") != std::string::npos) return static_cast<float>(1.0 + 0.05 * u);
        return static_cast<float>(0.1 * u);
    }
    const double in = static_cast<double>(ne[0] > 0 ? ne[0] : 1);
    return static_cast<float>(0.5 / std::sqrt(in) * u);
}

TensorDef make_tensor(const std::string & name, const std::vector<int64_t> & ne) {
    TensorDef t;
    t.name = name;
    t.ne = ne;
    const uint64_t seed = fnv1a(name);
    t.type = (seed % 5 == 0) ? q4::T_BF16 : q4::T_F32;
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    t.bytes.reserve(static_cast<size_t>(n) * 4);
    for (int64_t i = 0; i < n; ++i) {
        const float v = tensor_value(name, ne, static_cast<size_t>(i), seed);
        if (t.type == q4::T_BF16) {
            uint32_t bits;
            std::memcpy(&bits, &v, sizeof bits);
            const uint16_t hi = static_cast<uint16_t>(bits >> 16);
            t.bytes.push_back(static_cast<uint8_t>(hi & 0xff));
            t.bytes.push_back(static_cast<uint8_t>(hi >> 8));
        } else {
            uint32_t bits;
            std::memcpy(&bits, &v, sizeof bits);
            for (int b = 0; b < 4; ++b) t.bytes.push_back(static_cast<uint8_t>((bits >> (8 * b)) & 0xff));
        }
    }
    return t;
}

class KvWriter {
public:
    std::vector<uint8_t> bytes;
    uint64_t count = 0;

    void key(const std::string & k) {
        put_u64(k.size());
        bytes.insert(bytes.end(), k.begin(), k.end());
    }
    void put_u32(uint32_t v) { for (int b = 0; b < 4; ++b) bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); }
    void put_u64(uint64_t v) { for (int b = 0; b < 8; ++b) bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); }
    void put_f32(float v) { uint32_t bits; std::memcpy(&bits, &v, 4); put_u32(bits); }
    void put_str(const std::string & s) { put_u64(s.size()); bytes.insert(bytes.end(), s.begin(), s.end()); }
    void u32(const std::string & k, uint32_t v) { key(k); put_u32(4); put_u32(v); ++count; }
    void f32(const std::string & k, float v) { key(k); put_u32(6); put_f32(v); ++count; }
    void str(const std::string & k, const std::string & v) { key(k); put_u32(8); put_str(v); ++count; }
    void boolean(const std::string & k, bool v) { key(k); put_u32(7); bytes.push_back(v ? 1 : 0); ++count; }
    void bool_array(const std::string & k, const std::vector<uint8_t> & values) {
        key(k);
        put_u32(9);
        put_u32(7);
        put_u64(values.size());
        for (uint8_t v : values) bytes.push_back(v ? 1 : 0);
        ++count;
    }
};

std::vector<uint8_t> make_gguf(const KvWriter & kv, const std::vector<TensorDef> & tensors, uint64_t align = 32) {
    KvWriter k = kv;
    k.u32("general.alignment", static_cast<uint32_t>(align));
    std::vector<uint8_t> out;
    auto put_u32 = [&](uint32_t v) { for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); };
    auto put_u64 = [&](uint64_t v) { for (int b = 0; b < 8; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); };
    put_u32(0x46554747u);
    put_u32(3);
    put_u64(tensors.size());
    put_u64(k.count);
    out.insert(out.end(), k.bytes.begin(), k.bytes.end());
    uint64_t offset = 0;
    for (const TensorDef & t : tensors) {
        put_u64(t.name.size());
        out.insert(out.end(), t.name.begin(), t.name.end());
        put_u32(static_cast<uint32_t>(t.ne.size()));
        for (int64_t d : t.ne) put_u64(static_cast<uint64_t>(d));
        put_u32(t.type);
        put_u64(offset);
        offset += (t.bytes.size() + align - 1) / align * align;
    }
    while (out.size() % align) out.push_back(0);
    for (const TensorDef & t : tensors) {
        out.insert(out.end(), t.bytes.begin(), t.bytes.end());
        while (out.size() % align) out.push_back(0);
    }
    return out;
}

void write_file(const std::string & path, const std::vector<uint8_t> & bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write fixture " + path);
    f.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!f) throw std::runtime_error("short write to " + path);
}

struct TempDir {
    std::filesystem::path path;
    TempDir() {
        const uint64_t salt = static_cast<uint64_t>(std::rand()) ^
                              static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this));
        path = std::filesystem::temp_directory_path() / ("maya_e2e_cpu_" + std::to_string(salt));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    std::string file(const std::string & name) const { return (path / name).string(); }
};

uint64_t dir_counter = 0;
std::string unique_name(const char * base) {
    ++dir_counter;
    return std::string(base) + "_" + std::to_string(dir_counter) + ".gguf";
}

constexpr uint32_t kE = 64, kH = 2, kKVH = 1, kHD = 32, kROT = 8, kWin = 8, kNE = 4, kNEU = 2,
                   kNFF = 32, kNS = 16, kVocab = 64;

struct LayerExp {
    uint8_t mixer, norm, epi, kv, flags;
};

struct ModelSpec {
    const char * id, * arch, * prefix;
    bool qwen4;
    uint32_t caps;
    LayerExp layers[4];
};

const ModelSpec kModels[] = {
    {"qwen38", "qwen38", "qwen38", false,
     maya::recipe::cap_vision | maya::recipe::cap_mtp | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_drafter_tap)},
      {maya::recipe::mixer_gqa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_ple)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8,
       static_cast<uint8_t>(maya::recipe::flag_moe)},
      {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_Q8,
       static_cast<uint8_t>(maya::recipe::flag_moe)}}},
    {"ling", "ling3_2", "ling", false, maya::recipe::cap_vision | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_F16,
       static_cast<uint8_t>(maya::recipe::flag_moe)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_F16,
       static_cast<uint8_t>(maya::recipe::flag_moe)},
      {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_F16,
       static_cast<uint8_t>(maya::recipe::flag_moe)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_F16,
       static_cast<uint8_t>(maya::recipe::flag_moe)}}},
    {"hy4", "hy4_flash", "hy4", false, maya::recipe::cap_parallel,
     {{maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram | maya::recipe::flag_hc |
                            maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram | maya::recipe::flag_hc |
                            maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias |
                            maya::recipe::flag_l2_clip)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc | maya::recipe::flag_drafter_tap)}}},
    {"ik2", "inkling2", "ik2", false, maya::recipe::cap_vision | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
      {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias |
                            maya::recipe::flag_l2_clip)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_drafter_tap)},
      {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks)}}},
    {"mm3", "minimax_m3", "mm3", false, maya::recipe::cap_vision | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_msa, MAYA_NORM_GEMMA_RMS, MAYA_EPI_SWIGLU_OAI, MAYA_KV_FP4_HADAMARD,
       static_cast<uint8_t>(maya::recipe::flag_moe)},
      {maya::recipe::mixer_msa, MAYA_NORM_GEMMA_RMS, MAYA_EPI_SWIGLU_OAI, MAYA_KV_FP4_HADAMARD,
       static_cast<uint8_t>(maya::recipe::flag_moe)},
      {maya::recipe::mixer_msa, MAYA_NORM_GEMMA_RMS, MAYA_EPI_SWIGLU_OAI, MAYA_KV_FP4_HADAMARD,
       static_cast<uint8_t>(maya::recipe::flag_moe)},
      {maya::recipe::mixer_gqa, MAYA_NORM_GEMMA_RMS, MAYA_EPI_SWIGLU_OAI, MAYA_KV_FP4_HADAMARD,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_drafter_tap)}}},
    {"ds4", "deepseek4", "ds4", false, maya::recipe::cap_vision | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_drafter_tap)}}},
    {"glm53", "glm53", "glm53", false, maya::recipe::cap_vision | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc | maya::recipe::flag_drafter_tap)},
      {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc |
                            maya::recipe::flag_drafter_tap)}}},
    {"nemochonk", "nemochonk", "nemochonk", false,
     maya::recipe::cap_vision | maya::recipe::cap_mtp | maya::recipe::cap_parallel,
     {{maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc |
                            maya::recipe::flag_drafter_tap)}}},
    {"qwen4moe", "qwen4exp", "qwen4exp", true,
     maya::recipe::cap_vision | maya::recipe::cap_mtp | maya::recipe::cap_parallel,
     {{0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}, {0, 0, 0, 0, 0}}},
};

void fill_recipe_layers(const ModelSpec & spec, layer_recipe * out) {
    for (int i = 0; i < 4; ++i) {
        out[i].mixer = spec.layers[i].mixer;
        out[i].norm_kind = spec.layers[i].norm;
        out[i].epilogue = spec.layers[i].epi;
        out[i].kv_format = spec.layers[i].kv;
        out[i].flags = spec.layers[i].flags;
    }
}

uint32_t recipe_hc(const ModelSpec & spec) {
    for (int i = 0; i < 4; ++i)
        if ((spec.layers[i].flags & maya::recipe::flag_hc) != 0) return 4;
    return 0;
}

maya::recipe::model_config_view recipe_tiny_view(const ModelSpec & spec, layer_recipe * layers) {
    fill_recipe_layers(spec, layers);
    maya::recipe::model_config_view v{};
    v.n_layer = 4;
    v.n_embd = kE;
    v.n_head = kH;
    v.n_kv_head = kKVH;
    v.head_dim = kHD;
    v.n_expert = kNE;
    v.n_expert_used = kNEU;
    v.n_ff = kNFF;
    v.n_shared = kNS;
    v.hc_mult = recipe_hc(spec);
    v.n_rot = kROT;
    v.n_vocab = kVocab;
    v.window = kWin;
    v.capabilities = spec.caps;
    v.layers = layers;
    return v;
}

void add_recipe_meta(KvWriter & kv, const ModelSpec & spec, uint32_t embed_len = kE,
                     const char * kv_format = nullptr) {
    const std::string p = std::string(spec.prefix) + ".";
    kv.str("general.architecture", spec.arch);
    kv.str("maya.meta_prefix", spec.prefix);
    kv.str("tokenizer.ggml.pre", "qwen4");
    kv.u32(p + "vocab_size", kVocab);
    kv.u32(p + "block_count", 4);
    kv.u32(p + "embedding_length", embed_len);
    kv.u32(p + "attention.head_count", kH);
    kv.u32(p + "attention.head_count_kv", kKVH);
    kv.u32(p + "attention.key_length", kHD);
    kv.u32(p + "expert_count", kNE);
    kv.u32(p + "expert_used_count", kNEU);
    kv.u32(p + "feed_forward_length", kNFF);
    kv.u32(p + "expert_shared_feed_forward_length", kNS);
    kv.u32(p + "hyper_connection.count", recipe_hc(spec));
    kv.u32(p + "rope.dimension_count", kROT);
    kv.u32(p + "attention.sliding_window", kWin);
    kv.str(p + "kv_format", kv_format ? kv_format : maya::recipe::kv_format_name(spec.layers[0].kv));
    std::vector<uint8_t> recr, side;
    for (int i = 0; i < 4; ++i) {
        recr.push_back(spec.layers[i].mixer == maya::recipe::mixer_kda ? 1 : 0);
        side.push_back((spec.layers[i].flags & (maya::recipe::flag_ple | maya::recipe::flag_engram)) != 0 ? 1 : 0);
    }
    kv.bool_array("maya.layer_is_recurrent", recr);
    kv.bool_array("maya.layer_is_side", side);
}

std::vector<TensorDef> recipe_tensors(const ModelSpec & spec) {
    layer_recipe layers[4];
    maya::recipe::model_config_view v = recipe_tiny_view(spec, layers);
    std::vector<TensorDef> out;
    for (uint32_t il = 0; il < v.n_layer; ++il) {
        maya::recipe::role_binding list[48];
        const uint32_t n = maya::recipe::collect_layer_bindings(v, il, list, 48);
        require(n > 0, "collect layer bindings");
        for (uint32_t i = 0; i < n; ++i) {
            std::vector<int64_t> dims;
            for (uint32_t d = 0; d < list[i].rank; ++d) dims.push_back(list[i].dims[d]);
            out.push_back(make_tensor(list[i].name, dims));
        }
    }
    maya::recipe::role_binding globals[3];
    const uint32_t g = maya::recipe::collect_global_bindings(v, globals, 3);
    require(g == 3, "collect global bindings");
    for (uint32_t i = 0; i < g; ++i) {
        std::vector<int64_t> dims;
        for (uint32_t d = 0; d < globals[i].rank; ++d) dims.push_back(globals[i].dims[d]);
        out.push_back(make_tensor(globals[i].name, dims));
    }
    return out;
}

void add_qwen4_meta(KvWriter & kv, uint32_t embed_len = kE) {
    kv.str("general.architecture", "qwen4exp");
    kv.str("maya.meta_prefix", "qwen4exp");
    kv.u32("qwen4exp.vocab_size", kVocab);
    kv.u32("qwen4exp.block_count", 2);
    kv.u32("qwen4exp.embedding_length", embed_len);
    kv.u32("qwen4exp.attention.head_count", kH);
    kv.u32("qwen4exp.attention.head_count_kv", kKVH);
    kv.u32("qwen4exp.attention.key_length", kHD);
    kv.u32("qwen4exp.expert_count", kNE);
    kv.u32("qwen4exp.expert_used_count", kNEU);
    kv.u32("qwen4exp.feed_forward_length", kNFF);
    kv.u32("qwen4exp.expert_feed_forward_length", 16);
    kv.u32("qwen4exp.expert_shared_feed_forward_length", 16);
    kv.u32("qwen4exp.rope.dimension_count", kROT);
    kv.u32("qwen4exp.attention.sliding_window", kWin);
    kv.u32("qwen4exp.hyper_connection.count", 2);
    kv.u32("qwen4exp.hyper_connection.low_rank", 1);
    kv.u32("qwen4exp.ssm.conv_kernel", 2);
    kv.u32("qwen4exp.ssm.state_size", 4);
    kv.u32("qwen4exp.ssm.time_step_rank", 2);
    kv.u32("qwen4exp.ssm.group_count", 1);
    kv.u32("qwen4exp.attention.indexer.head_count", 1);
    kv.u32("qwen4exp.attention.indexer.key_length", 8);
    kv.u32("qwen4exp.ple.conv_kernel", 2);
    kv.bool_array("maya.layer_is_recurrent", {1, 0});
    kv.bool_array("maya.layer_is_side", {1, 0});
}

std::vector<TensorDef> qwen4_tensors() {
    std::vector<TensorDef> out;
    auto add = [&](const std::string & name, std::vector<int64_t> ne) { out.push_back(make_tensor(name, ne)); };
    add("token_embd.weight", {kE, kVocab});
    add("output_norm.weight", {kE});
    add("output.weight", {kE, kVocab});
    for (uint32_t l = 0; l < 2; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add(p + "hc_attn_norm.weight", {kE, 2});
        add(p + "hc_attn_up.weight", {1, 2 * kE});
        add(p + "hc_attn_down.weight", {2 * kE, 1});
        add(p + "hc_attn_inject.weight", {2 * kE, 2});
        add(p + "hc_ffn_norm.weight", {kE, 2});
        add(p + "hc_ffn_up.weight", {1, 2 * kE});
        add(p + "hc_ffn_down.weight", {2 * kE, 1});
        add(p + "hc_ffn_inject.weight", {2 * kE, 2});
        add(p + "ffn_gate_inp.weight", {kE, kNE});
        add(p + "ffn_gate_exps.weight", {kE, 16, kNE});
        add(p + "ffn_up_exps.weight", {kE, 16, kNE});
        add(p + "ffn_down_exps.weight", {16, kE, kNE});
        add(p + "ffn_gate_inp_shexp.weight", {kE});
        add(p + "ffn_gate_shexp.weight", {kE, 16});
        add(p + "ffn_up_shexp.weight", {kE, 16});
        add(p + "ffn_down_shexp.weight", {16, kE});
    }
    {
        const std::string p = "blk.0.";
        add(p + "attn_qkv.weight", {kE, 16});
        add(p + "attn_gate.weight", {kE, 8});
        add(p + "ssm_conv1d.weight", {2, 16});
        add(p + "ssm_dt.bias", {2});
        add(p + "ssm_a", {2});
        add(p + "ssm_beta.weight", {kE, 2});
        add(p + "ssm_alpha.weight", {kE, 2});
        add(p + "ssm_norm.weight", {4});
        add(p + "ssm_out.weight", {8, kE});
        add(p + "ple_key.weight", {kE, 2 * kE});
        add(p + "ple_value.weight", {kE, kE});
        add(p + "ple_norm_key.weight", {kE, 2});
        add(p + "ple_norm_query.weight", {kE, 2});
        add(p + "ple_norm_conv.weight", {kE, 2});
        add(p + "ple_conv1d.weight", {2, 1, 2 * kE});
    }
    {
        const std::string p = "blk.1.";
        const int64_t nq = static_cast<int64_t>(kH) * kHD;
        const int64_t nkv = static_cast<int64_t>(kKVH) * kHD;
        add(p + "attn_q.weight", {kE, 2 * nq});
        add(p + "attn_k.weight", {kE, nkv});
        add(p + "attn_v.weight", {kE, nkv});
        add(p + "attn_q.bias", {2 * nq});
        add(p + "attn_k.bias", {nkv});
        add(p + "attn_v.bias", {nkv});
        add(p + "attn_output.weight", {nq, kE});
        add(p + "attn_q_norm.weight", {kHD});
        add(p + "attn_k_norm.weight", {kHD});
        add(p + "indexer.q_proj.weight", {kE, 8});
        add(p + "indexer.k_proj.weight", {kE, 8});
        add(p + "indexer.q_norm.weight", {8});
        add(p + "indexer.k_norm.weight", {8});
    }
    return out;
}

struct Loaded {
    std::unique_ptr<maya::loader::gguf_source> source;
    std::unique_ptr<maya::loader::model_files_storage> files;
    maya::loader::Module module;
    std::shared_ptr<maya_arch> instance;
    maya::loader::geometry_values geom;
    std::unique_ptr<maya::loader::role_binder> binder;
};

maya::loader::Module select_module(const maya::loader::Registry & registry, const std::string & arch) {
    maya_file_view view{};
    view.struct_size = sizeof view;
    view.format = "gguf";
    view.architecture = arch.c_str();
    return registry.select(view);
}

Loaded load_model(const maya::loader::Registry & registry, const std::string & path, bool bind = true) {
    Loaded out;
    out.source = maya::loader::gguf_source::open(path);
    out.files = maya::loader::make_model_files(*out.source);
    out.module = select_module(registry, out.source->architecture());
    out.instance = maya::loader::create(out.module, nullptr, &out.files->files);
    out.geom = maya::loader::read_geometry(*out.source);
    out.binder = std::make_unique<maya::loader::role_binder>(*out.source, out.files->files.n_layer);
    if (bind && out.binder->bind(out.module, out.instance.get(), out.geom) != 0)
        throw std::runtime_error("bind failed: " + out.binder->error());
    return out;
}

template<class F>
std::string expect_throw(F action, const std::string & what) {
    try {
        action();
    } catch (const std::exception & e) {
        return e.what();
    }
    throw std::runtime_error("expected failure: " + what);
}

bool contains(const std::string & text, const std::string & part) {
    return text.find(part) != std::string::npos;
}

void require_finite_logits(const std::vector<float> & logits, const std::string & what) {
    require(logits.size() == kVocab, what + ": logits size");
    float lo = logits[0], hi = logits[0];
    for (float v : logits) {
        require(std::isfinite(v), what + ": non-finite logit");
        lo = std::min(lo, v);
        hi = std::max(hi, v);
    }
    require(hi - lo > 1e-7f, what + ": logits are constant");
}

void check_forward(const ModelSpec & spec, const maya::loader::Registry & registry, const std::string & path) {
    Loaded lm = load_model(registry, path);
    require(lm.module && std::string(lm.module->id) == spec.id, "module id");
    const uint32_t n_layer = lm.files->files.n_layer;
    require(n_layer == (spec.qwen4 ? 2u : 4u), "layer count");

    maya_geometry g{};
    g.struct_size = sizeof g;
    require(lm.module->geometry(lm.instance.get(), &g) == 0, "geometry");
    require(g.layers == n_layer && g.attention_layers + g.recurrent_layers == n_layer, "geometry counts");
    if (!spec.qwen4) {
        uint32_t rec = 0, side = 0;
        for (uint32_t i = 0; i < 4; ++i) {
            if (spec.layers[i].mixer == maya::recipe::mixer_kda) ++rec;
            if ((spec.layers[i].flags & (maya::recipe::flag_ple | maya::recipe::flag_engram)) != 0) ++side;
        }
        require(g.recurrent_layers == rec && g.side_layers == side, "geometry recipe counts");
    } else {
        require(g.recurrent_layers == 1 && g.attention_layers == 1 && g.side_layers == 1, "qwen4 geometry counts");
    }

    std::vector<uint8_t> cut(n_layer), frec(n_layer), fside(n_layer);
    maya_state_layout st{};
    st.struct_size = sizeof st;
    st.capacity = n_layer;
    st.cuttable_kv = cut.data();
    st.fixed_recurrence = frec.data();
    st.fixed_side = fside.data();
    require(lm.module->state(lm.instance.get(), &st) == 0, "state layout");
    for (uint32_t i = 0; i < n_layer; ++i) {
        require(cut[i] == (frec[i] ? 0 : 1), "cuttable state layout");
        require(fside[i] == lm.files->files.is_ple[i], "side state layout");
    }
    require(lm.binder != nullptr, "binder");
    require(lm.binder->error().empty(), "binder error empty");

    maya::e2e::cpu_model model(lm.module, lm.instance.get(), *lm.source, *lm.binder, n_layer, lm.geom);
    require(model.n_vocab() == kVocab, "n_vocab");

    const uint32_t prefill[3] = {1, 2, 3};
    const uint32_t decode = 4;
    std::vector<float> l1 = model.forward(prefill, 3);
    require_finite_logits(l1, std::string(spec.id) + " prefill");
    require(model.position() == 3 && model.steps() == 1, "position after prefill");
    std::vector<float> l2 = model.forward(&decode, 1);
    require_finite_logits(l2, std::string(spec.id) + " decode");
    require(model.position() == 4 && model.steps() == 2, "position after decode");
    float max_diff = 0.0f;
    for (size_t i = 0; i < l1.size(); ++i) max_diff = std::max(max_diff, std::fabs(l1[i] - l2[i]));
    require(max_diff > 1e-6f, std::string(spec.id) + ": decode did not use state");

    model.reset();
    require(model.position() == 0 && model.steps() == 0, "reset");
    std::vector<float> a = model.forward(prefill, 3);
    std::vector<float> b = model.forward(&decode, 1);
    require(a.size() == l1.size() && b.size() == l2.size(), "determinism sizes");
    require(std::memcmp(a.data(), l1.data(), a.size() * sizeof(float)) == 0, std::string(spec.id) + ": prefill not deterministic");
    require(std::memcmp(b.data(), l2.data(), b.size() * sizeof(float)) == 0, std::string(spec.id) + ": decode not deterministic");

    // Prefill + decode must agree with a single full prefill (cache consistency).
    model.reset();
    const uint32_t all[4] = {1, 2, 3, 4};
    std::vector<float> full = model.forward(all, 4);
    require_finite_logits(full, std::string(spec.id) + " full prefill");
    float chunk_diff = 0.0f;
    for (size_t i = 0; i < full.size(); ++i) chunk_diff = std::max(chunk_diff, std::fabs(full[i] - l2[i]));
    require(chunk_diff < 1e-4f, std::string(spec.id) + ": prefill+decode differs from full prefill (" + std::to_string(chunk_diff) + ")");

    // A second decode step continues from the same state.
    model.reset();
    model.forward(prefill, 3);
    model.forward(&decode, 1);
    const uint32_t decode2 = 5;
    std::vector<float> l3 = model.forward(&decode2, 1);
    require_finite_logits(l3, std::string(spec.id) + " decode2");
    model.reset();
    const uint32_t all5[5] = {1, 2, 3, 4, 5};
    std::vector<float> full5 = model.forward(all5, 5);
    float chunk_diff2 = 0.0f;
    for (size_t i = 0; i < full5.size(); ++i) chunk_diff2 = std::max(chunk_diff2, std::fabs(full5[i] - l3[i]));
    require(chunk_diff2 < 1e-4f, std::string(spec.id) + ": two-step decode differs from full prefill");
}

void check_recipe_errors(const ModelSpec & spec, const maya::loader::Registry & registry, const TempDir & dir) {
    const std::vector<TensorDef> base = recipe_tensors(spec);

    // Missing required tensor: bind fails with a clean message.
    const std::string missing_name = "blk.0.norm.weight";
    {
        std::vector<TensorDef> ts;
        for (const TensorDef & t : base)
            if (t.name != missing_name) ts.push_back(t);
        KvWriter kv;
        add_recipe_meta(kv, spec);
        const std::string path = dir.file(unique_name(spec.id));
        write_file(path, make_gguf(kv, ts));
        Loaded lm = load_model(registry, path, false);
        require(lm.binder->bind(lm.module, lm.instance.get(), lm.geom) == -1, std::string(spec.id) + ": missing tensor refused");
        const std::string err = lm.binder->error();
        require(contains(err, "missing tensor " + missing_name), std::string(spec.id) + ": missing tensor message: " + err);
        require(contains(err, "expected shape"), std::string(spec.id) + ": missing tensor shape hint");
    }

    // Mismatched tensor shape: bind fails naming shape and expected shape.
    {
        std::vector<TensorDef> ts;
        for (const TensorDef & t : base) {
            if (t.name == missing_name) {
                std::vector<int64_t> ne = t.ne;
                ne[0] += 1;
                ts.push_back(make_tensor(t.name, ne));
            } else {
                ts.push_back(t);
            }
        }
        KvWriter kv;
        add_recipe_meta(kv, spec);
        const std::string path = dir.file(unique_name(spec.id));
        write_file(path, make_gguf(kv, ts));
        Loaded lm = load_model(registry, path, false);
        require(lm.binder->bind(lm.module, lm.instance.get(), lm.geom) == -1, std::string(spec.id) + ": bad shape refused");
        const std::string err = lm.binder->error();
        require(contains(err, "tensor " + missing_name + " has shape"), std::string(spec.id) + ": shape mismatch message: " + err);
        require(contains(err, "expected [" + std::to_string(kE) + "]"), std::string(spec.id) + ": expected shape text: " + err);
    }

    // Metadata inconsistent with the recipe geometry: create fails cleanly.
    {
        KvWriter kv;
        add_recipe_meta(kv, spec, kE + 1);
        const std::string path = dir.file(unique_name(spec.id));
        write_file(path, make_gguf(kv, base));
        auto source = maya::loader::gguf_source::open(path);
        auto files = maya::loader::make_model_files(*source);
        auto module = select_module(registry, source->architecture());
        const std::string msg = expect_throw([&] {
            maya::loader::create(module, nullptr, &files->files);
        }, std::string(spec.id) + " bad metadata");
        require(contains(msg, "head_count * key_length"), std::string(spec.id) + ": metadata error text: " + msg);
    }

    // Wrong kv_format metadata is refused by the module config check.
    {
        KvWriter kv;
        add_recipe_meta(kv, spec, kE, "f32");
        const std::string path = dir.file(unique_name(spec.id));
        write_file(path, make_gguf(kv, base));
        auto source = maya::loader::gguf_source::open(path);
        auto files = maya::loader::make_model_files(*source);
        auto module = select_module(registry, source->architecture());
        const std::string msg = expect_throw([&] {
            maya::loader::create(module, nullptr, &files->files);
        }, std::string(spec.id) + " kv format mismatch");
        require(contains(msg, "kv_format"), std::string(spec.id) + ": kv format error text: " + msg);
    }
}

void check_qwen4_errors(const ModelSpec & spec, const maya::loader::Registry & registry, const TempDir & dir) {
    const std::vector<TensorDef> base = qwen4_tensors();
    const std::string missing_name = "blk.0.ffn_gate_inp.weight";
    {
        std::vector<TensorDef> ts;
        for (const TensorDef & t : base)
            if (t.name != missing_name) ts.push_back(t);
        KvWriter kv;
        add_qwen4_meta(kv);
        const std::string path = dir.file(unique_name("qwen4moe"));
        write_file(path, make_gguf(kv, ts));
        Loaded lm = load_model(registry, path, false);
        require(lm.binder->bind(lm.module, lm.instance.get(), lm.geom) == -1, std::string(spec.id) + ": missing tensor refused");
        const std::string err = lm.binder->error();
        require(contains(err, "missing tensor " + missing_name), std::string(spec.id) + ": missing message: " + err);
    }
    {
        std::vector<TensorDef> ts;
        for (const TensorDef & t : base) {
            if (t.name == missing_name) {
                std::vector<int64_t> ne = t.ne;
                ne[1] += 1;
                ts.push_back(make_tensor(t.name, ne));
            } else {
                ts.push_back(t);
            }
        }
        KvWriter kv;
        add_qwen4_meta(kv);
        const std::string path = dir.file(unique_name("qwen4moe"));
        write_file(path, make_gguf(kv, ts));
        Loaded lm = load_model(registry, path, false);
        require(lm.binder->bind(lm.module, lm.instance.get(), lm.geom) == -1, std::string(spec.id) + ": bad shape refused");
        const std::string err = lm.binder->error();
        require(contains(err, "has shape"), std::string(spec.id) + ": shape message: " + err);
    }
}

}  // namespace

int main() {
    try {
        TempDir dir;
        const auto prod_registry = maya::loader::builtin_registry({});
        maya::loader::Registry fixture_reg;
        fixture_reg.builtin(
            R"({"schema":1,"id":"ik2","display_name":"Inkling 2 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["inkling2","inkling2_loop"]})",
            q4_test_fixture_ik2_entry);
        fixture_reg.builtin(
            R"({"schema":1,"id":"glm53","display_name":"GLM-5.3 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["glm53","glm5-next","glm5next"]})",
            q4_test_fixture_glm53_entry);
        fixture_reg.builtin(
            R"({"schema":1,"id":"ds4","display_name":"DS4 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["deepseek4","deepseek41"]})",
            q4_test_fixture_ds4_entry);
        fixture_reg.builtin(
            R"({"schema":1,"id":"hy4","display_name":"Hy4 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["hy4_flash","hy_v4_flash","hy4"]})",
            q4_test_fixture_hy4_entry);
        fixture_reg.builtin(
            R"({"schema":1,"id":"nemochonk","display_name":"NemoChonk Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["nemochonk"]})",
            q4_test_fixture_nemochonk_entry);

        for (const ModelSpec & spec : kModels) {
            const std::string sid(spec.id);
            if (sid == "qwen38" || sid == "ling" || sid == "mm3") {
                continue;
            }
            KvWriter kv;
            std::vector<TensorDef> tensors;
            if (spec.qwen4) {
                add_qwen4_meta(kv);
                tensors = qwen4_tensors();
            } else {
                add_recipe_meta(kv, spec);
                tensors = recipe_tensors(spec);
            }
            const std::string path = dir.file(unique_name(spec.id));
            write_file(path, make_gguf(kv, tensors));
            const auto & reg = spec.qwen4 ? prod_registry : fixture_reg;
            check_forward(spec, reg, path);
            if (spec.qwen4) check_qwen4_errors(spec, reg, dir);
            else check_recipe_errors(spec, reg, dir);
            std::cout << "PASS " << spec.id << "\n";
        }
        std::cout << "E2E CPU checks passed\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
