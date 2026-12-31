// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
//
// End-to-end GPU vs CPU parity test suite for all active Maya-Core plug-in models
// (hy4, ik2, ds4, glm53, nemochonk), plus real-GGUF Inkling-2-Mini
// NVFP4 verification (--real-ik2 <path>).

#include "include/maya/core_blocks.h"
#include "include/maya/gguf_view.h"
#include "include/maya/model_recipe.h"
#include "include/maya/side_table.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/exec/cpu_model.h"
#include "src/exec/gpu_model.h"
#include "src/exec/program.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace {

extern "C" const maya_module_v1 *q4_test_fixture_ik2_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_glm53_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_ds4_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_hy4_entry(uint32_t);
extern "C" const maya_module_v1 *q4_test_fixture_nemochonk_entry(uint32_t);

maya::loader::Registry make_e2e_gpu_fixture_registry() {
    maya::loader::Registry reg;
    reg.builtin(
        R"({"schema":1,"id":"ik2","display_name":"Inkling 2 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["inkling2","inkling2_loop"]})",
        q4_test_fixture_ik2_entry);
    reg.builtin(
        R"({"schema":1,"id":"glm53","display_name":"GLM-5.3 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["glm53","glm5-next","glm5next","glm-dsa","glm_dsa"]})",
        q4_test_fixture_glm53_entry);
    reg.builtin(
        R"({"schema":1,"id":"ds4","display_name":"DS4 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["deepseek4","deepseek41"]})",
        q4_test_fixture_ds4_entry);
    reg.builtin(
        R"({"schema":1,"id":"hy4","display_name":"Hy4 Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["hy4_flash","hy_v4_flash","hy4"]})",
        q4_test_fixture_hy4_entry);
    reg.builtin(
        R"({"schema":1,"id":"nemochonk","display_name":"NemoChonk Fixture","module_abi":{"major":1,"minor":0},"module_version":"1.0","formats":["gguf"],"gguf_architecture":["nemochonk"]})",
        q4_test_fixture_nemochonk_entry);
    return reg;
}

using maya::recipe::layer_recipe;

void require(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error("maya_test_e2e_gpu FAILED: " + what);
}

uint64_t fnv1a(const std::string &s) {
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

float tensor_value(const std::string &name, const std::vector<int64_t> &ne, size_t i, uint64_t seed) {
    const double u = unit_of(seed, i);
    if (ne.size() == 1) {
        if (name.find("norm") != std::string::npos) return static_cast<float>(1.0 + 0.05 * u);
        if (name.find(".scale") != std::string::npos) return static_cast<float>(0.8 + 0.3 * std::fabs(u));
        return static_cast<float>(0.1 * u);
    }
    const double in = static_cast<double>(ne[0] > 0 ? ne[0] : 1);
    return static_cast<float>(0.5 / std::sqrt(in) * u);
}

TensorDef make_tensor(const std::string &name, const std::vector<int64_t> &ne, uint32_t force_type = 0xffffffffu) {
    TensorDef t;
    t.name = name;
    t.ne = ne;
    const uint64_t seed = fnv1a(name);
    if (force_type != 0xffffffffu) {
        t.type = force_type;
    } else if (ne.size() >= 2 && (ne[0] % 32 == 0) && (seed % 7 == 0)) {
        t.type = q4::T_Q8_0;
    } else if (seed % 5 == 0) {
        t.type = q4::T_BF16;
    } else {
        t.type = q4::T_F32;
    }

    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    std::vector<float> vals(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) vals[static_cast<size_t>(i)] = tensor_value(name, ne, static_cast<size_t>(i), seed);

    if (t.type == q4::T_F32) {
        t.bytes.resize(static_cast<size_t>(n) * 4u);
        std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
    } else if (t.type == q4::T_BF16) {
        t.bytes.resize(static_cast<size_t>(n) * 2u);
        for (int64_t i = 0; i < n; ++i) {
            const uint16_t b = q4::fp32_to_bf16(vals[static_cast<size_t>(i)]);
            t.bytes[static_cast<size_t>(i) * 2u] = static_cast<uint8_t>(b & 0xffu);
            t.bytes[static_cast<size_t>(i) * 2u + 1u] = static_cast<uint8_t>(b >> 8);
        }
    } else {
        const int64_t row_w = ne[0];
        const int64_t nrows = n / row_w;
        const uint64_t rb = q4::row_bytes(t.type, row_w);
        t.bytes.resize(static_cast<size_t>(nrows) * static_cast<size_t>(rb));
        for (int64_t r = 0; r < nrows; ++r) {
            q4::quantize_row(t.type, vals.data() + static_cast<size_t>(r) * static_cast<size_t>(row_w),
                             t.bytes.data() + static_cast<size_t>(r) * static_cast<size_t>(rb), row_w);
        }
    }
    return t;
}

class KvWriter {
public:
    std::vector<uint8_t> bytes;
    uint64_t count = 0;

    void put_u32(uint32_t v) { for (int b = 0; b < 4; ++b) bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); }
    void put_u64(uint64_t v) { for (int b = 0; b < 8; ++b) bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); }
    void put_f32(float v) { uint32_t bits; std::memcpy(&bits, &v, 4); put_u32(bits); }
    void put_str(const std::string &s) { put_u64(s.size()); bytes.insert(bytes.end(), s.begin(), s.end()); }
    void key(const std::string &k) { put_str(k); }
    void u32(const std::string &k, uint32_t v) { key(k); put_u32(4); put_u32(v); ++count; }
    void f32(const std::string &k, float v) { key(k); put_u32(6); put_f32(v); ++count; }
    void str(const std::string &k, const std::string &v) { key(k); put_u32(8); put_str(v); ++count; }
    void boolean(const std::string &k, bool v) { key(k); put_u32(7); bytes.push_back(v ? 1 : 0); ++count; }
    void bool_val(const std::string &k, bool v) {
        key(k);
        put_u32(7);
        bytes.push_back(v ? 1 : 0);
        ++count;
    }
    void f32_array(const std::string &k, const std::vector<float> &values) {
        key(k);
        put_u32(9);
        put_u32(6);
        put_u64(values.size());
        for (float v : values) put_f32(v);
        ++count;
    }
    void bool_array(const std::string &k, const std::vector<uint8_t> &values) {
        key(k);
        put_u32(9);
        put_u32(7);
        put_u64(values.size());
        for (uint8_t v : values) bytes.push_back(v ? 1 : 0);
        ++count;
    }
    void u32_array(const std::string &k, const std::vector<uint32_t> &values) {
        key(k);
        put_u32(9);
        put_u32(4);
        put_u64(values.size());
        for (uint32_t v : values) put_u32(v);
        ++count;
    }
    void i32_array(const std::string &k, const std::vector<int32_t> &values) {
        key(k);
        put_u32(9);
        put_u32(5);
        put_u64(values.size());
        for (int32_t v : values) put_u32(static_cast<uint32_t>(v));
        ++count;
    }
    void i64_array(const std::string &k, const std::vector<int64_t> &values) {
        key(k);
        put_u32(9);
        put_u32(11);
        put_u64(values.size());
        for (int64_t v : values) put_u64(static_cast<uint64_t>(v));
        ++count;
    }
    void u64_array(const std::string &k, const std::vector<uint64_t> &values) {
        key(k);
        put_u32(9);
        put_u32(10);
        put_u64(values.size());
        for (uint64_t v : values) put_u64(v);
        ++count;
    }
};

std::vector<uint8_t> make_gguf(const KvWriter &kv, const std::vector<TensorDef> &tensors, uint64_t align = 32) {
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
    for (const TensorDef &t : tensors) {
        put_u64(t.name.size());
        out.insert(out.end(), t.name.begin(), t.name.end());
        put_u32(static_cast<uint32_t>(t.ne.size()));
        for (int64_t d : t.ne) put_u64(static_cast<uint64_t>(d));
        put_u32(t.type);
        put_u64(offset);
        offset += (t.bytes.size() + align - 1) / align * align;
    }
    while (out.size() % align) out.push_back(0);
    for (const TensorDef &t : tensors) {
        out.insert(out.end(), t.bytes.begin(), t.bytes.end());
        while (out.size() % align) out.push_back(0);
    }
    return out;
}

void write_file(const std::string &path, const std::vector<uint8_t> &bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write fixture " + path);
    f.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!f) throw std::runtime_error("short write to " + path);
}

struct TempDir {
    std::filesystem::path path;
    TempDir() {
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ 0x67707537ull;
        path = std::filesystem::temp_directory_path() / ("maya_e2e_gpu_" + std::to_string(salt));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    std::string file(const std::string &name) const { return (path / name).string(); }
};

constexpr uint32_t kE = 64, kH = 2, kKVH = 1, kHD = 32, kROT = 8, kWin = 8, kNE = 4, kNEU = 2,
                   kNFF = 32, kNS = 16, kVocab = 64;

struct LayerExp {
    uint8_t mixer, norm, epi, kv, flags;
};

struct ModelSpec {
    const char *id, *arch, *prefix;
    uint32_t caps;
    bool has_ple_side;
    bool has_engram_side;
    LayerExp layers[4];
};

const ModelSpec kSevenModels[] = {
    {"hy4", "hy4_flash", "hy4",
     maya::recipe::cap_parallel, false, true,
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
    {"ik2", "inkling2", "ik2",
     maya::recipe::cap_vision | maya::recipe::cap_parallel, false, false,
     {{maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias)},
      {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks | maya::recipe::flag_rel_bias |
                            maya::recipe::flag_l2_clip)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_drafter_tap)},
      {maya::recipe::mixer_swa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_swa_sinks)}}},
    {"ds4", "deepseek4", "ds4",
     maya::recipe::cap_vision | maya::recipe::cap_parallel, false, true,
     {{maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_engram)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_MLA_FP4,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_drafter_tap)}}},
    {"glm53", "glm53", "glm53",
     maya::recipe::cap_vision | maya::recipe::cap_parallel, false, false,
     {{maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_mla, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc | maya::recipe::flag_drafter_tap)},
      {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU_CLAMP, MAYA_KV_MLA_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc | maya::recipe::flag_drafter_tap)}}},
    {"nemochonk", "nemochonk", "nemochonk",
     maya::recipe::cap_vision | maya::recipe::cap_mtp | maya::recipe::cap_parallel, false, false,
     {{maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_kda, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc)},
      {maya::recipe::mixer_msa, MAYA_NORM_RMS, MAYA_EPI_SWIGLU, MAYA_KV_FP8,
       static_cast<uint8_t>(maya::recipe::flag_moe | maya::recipe::flag_hc | maya::recipe::flag_drafter_tap)}}},
};

uint32_t recipe_hc(const ModelSpec &spec) {
    for (int i = 0; i < 4; ++i)
        if ((spec.layers[i].flags & maya::recipe::flag_hc) != 0) return 4;
    return 0;
}

maya::recipe::model_config_view recipe_tiny_view(const ModelSpec &spec, layer_recipe *layers, uint32_t n_expert = kNE) {
    for (int i = 0; i < 4; ++i) {
        layers[i].mixer = spec.layers[i].mixer;
        layers[i].norm_kind = spec.layers[i].norm;
        layers[i].epilogue = spec.layers[i].epi;
        layers[i].kv_format = spec.layers[i].kv;
        layers[i].flags = spec.layers[i].flags;
    }
    maya::recipe::model_config_view v{};
    v.n_layer = 4;
    v.n_embd = kE;
    v.n_head = kH;
    v.n_kv_head = kKVH;
    v.head_dim = kHD;
    v.n_expert = n_expert;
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

void add_recipe_meta(KvWriter &kv, const ModelSpec &spec, uint32_t n_expert = kNE) {
    const std::string p = std::string(spec.prefix) + ".";
    kv.str("general.architecture", spec.arch);
    kv.str("maya.meta_prefix", spec.prefix);
    kv.str("tokenizer.ggml.pre", "qwen4");
    kv.u32(p + "vocab_size", kVocab);
    kv.u32(p + "block_count", 4);
    kv.u32(p + "embedding_length", kE);
    kv.u32(p + "attention.head_count", kH);
    kv.u32(p + "attention.head_count_kv", kKVH);
    kv.u32(p + "attention.key_length", kHD);
    kv.u32(p + "expert_count", n_expert);
    kv.u32(p + "expert_used_count", kNEU);
    kv.u32(p + "feed_forward_length", kNFF);
    kv.u32(p + "expert_shared_feed_forward_length", kNS);
    kv.u32(p + "hyper_connection.count", recipe_hc(spec));
    kv.u32(p + "rope.dimension_count", kROT);
    kv.u32(p + "attention.sliding_window", kWin);
    kv.str(p + "kv_format", maya::recipe::kv_format_name(spec.layers[0].kv));
    std::vector<uint8_t> recr, side;
    for (int i = 0; i < 4; ++i) {
        recr.push_back(spec.layers[i].mixer == maya::recipe::mixer_kda ? 1 : 0);
        side.push_back((spec.layers[i].flags & (maya::recipe::flag_ple | maya::recipe::flag_engram)) != 0 ? 1 : 0);
    }
    kv.bool_array("maya.layer_is_recurrent", recr);
    kv.bool_array("maya.layer_is_side", side);
}

std::vector<TensorDef> recipe_tensors(const ModelSpec &spec, uint32_t n_expert = kNE) {
    layer_recipe layers[4];
    maya::recipe::model_config_view v = recipe_tiny_view(spec, layers, n_expert);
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

std::unique_ptr<maya::side::Reader> make_side_table_file(const TempDir &dir, const std::string &fname,
                                                         maya::side::row_type rtype, uint32_t nrows,
                                                         uint32_t values) {
    const uint64_t rb = maya::side::row_bytes(rtype, values);
    require(rb > 0, "side table row_bytes");
    std::vector<uint8_t> raw(static_cast<size_t>(nrows) * static_cast<size_t>(rb), 0);
    std::vector<float> row(values);
    const uint64_t seed = fnv1a(fname);
    for (uint32_t r = 0; r < nrows; ++r) {
        for (uint32_t c = 0; c < values; ++c) {
            row[c] = static_cast<float>(0.25 * unit_of(seed ^ (static_cast<uint64_t>(r) * 131u), c));
        }
        maya::side::encode_row(rtype, values, row.data(), 1.0f, raw.data() + static_cast<size_t>(r) * static_cast<size_t>(rb));
    }
    const std::string path = dir.file(fname);
    write_file(path, raw);

    maya::side::table_desc desc{};
    desc.struct_size = sizeof desc;
    desc.kind = (rtype == maya::side::row_mxfp8) ? 2u : 1u;
    desc.type = rtype;
    desc.rows = nrows;
    desc.values = values;
    desc.encoded = static_cast<uint32_t>(rb);
    desc.scale = 1.0f;
    desc.flags = 1u;  // request direct I/O
    std::string err;
    // cache_bytes = 0 guarantees side_table_ram_bytes == 0.
    auto reader = maya::side::open_file(path.c_str(), desc, 0, true, &err);
    require(reader != nullptr, "open side table " + fname + ": " + err);
    require(reader->resident_bytes() == 0, "side table initial RAM must be 0");
    return reader;
}

struct Loaded {
    std::unique_ptr<maya::loader::gguf_source> source;
    std::unique_ptr<maya::loader::model_files_storage> files;
    maya::loader::Module module;
    std::shared_ptr<maya_arch> instance;
    maya::loader::geometry_values geom;
    std::unique_ptr<maya::loader::role_binder> binder;
};

Loaded load_model(const maya::loader::Registry &registry, const std::string &path) {
    Loaded out;
    out.source = maya::loader::gguf_source::open(path);
    out.files = maya::loader::make_model_files(*out.source);
    maya_file_view view{};
    view.struct_size = sizeof view;
    view.format = "gguf";
    view.architecture = out.source->architecture().c_str();
    out.module = registry.select(view);
    out.instance = maya::loader::create(out.module, nullptr, &out.files->files);
    out.geom = maya::loader::read_geometry(*out.source);
    out.binder = std::make_unique<maya::loader::role_binder>(*out.source, out.files->files.n_layer);
    if (out.binder->bind(out.module, out.instance.get(), out.geom) != 0)
        throw std::runtime_error("bind failed: " + out.binder->error());
    return out;
}

struct ParitySummary {
    double max_abs = 0.0;
    double max_rel = 0.0;
    uint32_t argmax_cpu = 0;
    uint32_t argmax_gpu = 0;
};

uint32_t argmax_of(const std::vector<float> &v) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

ParitySummary compare_logits(const std::vector<float> &gpu, const std::vector<float> &cpu, const std::string &tag) {
    require(gpu.size() == cpu.size() && !gpu.empty(), tag + ": logits size mismatch");
    ParitySummary s{};
    double rmax = 0.0;
    float lo = gpu[0], hi = gpu[0];
    for (size_t i = 0; i < gpu.size(); ++i) {
        require(std::isfinite(gpu[i]) && std::isfinite(cpu[i]), tag + ": non-finite logit");
        const double d = std::fabs(static_cast<double>(gpu[i]) - static_cast<double>(cpu[i]));
        s.max_abs = std::max(s.max_abs, d);
        rmax = std::max(rmax, std::fabs(static_cast<double>(cpu[i])));
        lo = std::min(lo, gpu[i]);
        hi = std::max(hi, gpu[i]);
    }
    require(hi - lo > 1e-6f, tag + ": degenerate constant logits");
    s.max_rel = rmax > 1e-12 ? (s.max_abs / rmax) : s.max_abs;
    s.argmax_cpu = argmax_of(cpu);
    s.argmax_gpu = argmax_of(gpu);
    return s;
}

void run_recipe_model_parity(const ModelSpec &spec, const maya::loader::Registry &registry, const TempDir &dir,
                             const maya_backend_ops_v1 *gpu_ops, int dev_idx, uint32_t n_expert = kNE,
                             const char *label_override = nullptr) {
    const std::string label = label_override ? label_override : spec.id;
    KvWriter kv;
    add_recipe_meta(kv, spec, n_expert);
    std::vector<TensorDef> tensors = recipe_tensors(spec, n_expert);
    const std::string path = dir.file(label + ".gguf");
    write_file(path, make_gguf(kv, tensors));

    Loaded lm = load_model(registry, path);
    require(lm.module && std::string(lm.module->id) == spec.id, label + ": module id");

    std::unique_ptr<maya::side::Reader> side_reader;
    if (spec.has_ple_side) {
        side_reader = make_side_table_file(dir, label + "_ple.bin", maya::side::row_q8_0, kVocab, kE);
    } else if (spec.has_engram_side) {
        side_reader = make_side_table_file(dir, label + "_engram.bin", maya::side::row_mxfp8, kVocab, kE);
    }

    const uint64_t live_before = maya::e2e::gpu_model::global_live_allocs();
    double worst_abs = 0.0, worst_rel = 0.0;
    uint64_t gpu_launches = 0;
    uint64_t side_ram = 0, side_h2d = 0;
    std::vector<uint32_t> seq_cpu, seq_gpu;

    {
        maya::e2e::cpu_model cpu(lm.module, lm.instance.get(), *lm.source, *lm.binder, lm.files->files.n_layer, lm.geom);
        maya::e2e::gpu_model gpu(lm.module, lm.instance.get(), *lm.source, *lm.binder, lm.files->files.n_layer, lm.geom,
                                 gpu_ops, dev_idx, /*repeatable=*/true);
        if (side_reader) {
            cpu.attach_side_table(side_reader.get());
            gpu.attach_side_table(side_reader.get());
        }

        // Prefill (seq_len = 5 >= 4).
        const uint32_t prompt[5] = {1, 7, 13, 21, 33};
        const std::vector<float> lc0 = cpu.forward(prompt, 5);
        const std::vector<float> lg0 = gpu.forward(prompt, 5);
        const ParitySummary p0 = compare_logits(lg0, lc0, label + " prefill");
        worst_abs = std::max(worst_abs, p0.max_abs);
        worst_rel = std::max(worst_rel, p0.max_rel);
        require(p0.max_abs < 2e-3 && p0.max_rel < 2e-3,
                label + " prefill error too high: abs=" + std::to_string(p0.max_abs) +
                    " rel=" + std::to_string(p0.max_rel));
        require(p0.argmax_gpu == p0.argmax_cpu,
                label + " prefill argmax mismatch: gpu=" + std::to_string(p0.argmax_gpu) +
                    " cpu=" + std::to_string(p0.argmax_cpu));
        seq_cpu.push_back(p0.argmax_cpu);
        seq_gpu.push_back(p0.argmax_gpu);

        // 4 autoregressive decode steps (>= 3).
        uint32_t tok = p0.argmax_gpu;
        for (int step = 0; step < 4; ++step) {
            const std::vector<float> lc = cpu.forward(&tok, 1);
            const std::vector<float> lg = gpu.forward(&tok, 1);
            const ParitySummary ps = compare_logits(lg, lc, label + " decode[" + std::to_string(step) + "]");
            worst_abs = std::max(worst_abs, ps.max_abs);
            worst_rel = std::max(worst_rel, ps.max_rel);
            require(ps.max_abs < 2e-3 && ps.max_rel < 2e-3,
                    label + " decode[" + std::to_string(step) + "] error too high: abs=" +
                        std::to_string(ps.max_abs) + " rel=" + std::to_string(ps.max_rel));
            require(ps.argmax_gpu == ps.argmax_cpu,
                    label + " decode[" + std::to_string(step) + "] argmax mismatch: gpu=" +
                        std::to_string(ps.argmax_gpu) + " cpu=" + std::to_string(ps.argmax_cpu));
            seq_cpu.push_back(ps.argmax_cpu);
            seq_gpu.push_back(ps.argmax_gpu);
            tok = ps.argmax_gpu;
        }

        // Chunk consistency on GPU: prefill(5) + decode(1) == full_prefill(6).
        gpu.reset();
        require(gpu.position() == 0 && gpu.steps() == 0, label + ": gpu reset");
        gpu.forward(prompt, 5);
        const uint32_t d1 = seq_gpu[0];
        const std::vector<float> lg_chunk = gpu.forward(&d1, 1);
        gpu.reset();
        const uint32_t all6[6] = {1, 7, 13, 21, 33, d1};
        const std::vector<float> lg_full = gpu.forward(all6, 6);
        const ParitySummary pc = compare_logits(lg_chunk, lg_full, label + " gpu chunk parity");
        require(pc.max_abs < 1e-3 && pc.argmax_gpu == pc.argmax_cpu,
                label + " gpu chunk parity failed: abs=" + std::to_string(pc.max_abs));

        const maya::e2e::gpu_model_stats st = gpu.stats();
        gpu_launches = st.gpu_launches;
        side_ram = st.side_table_ram_bytes;
        side_h2d = st.side_table_h2d_bytes;
        require(gpu_launches > 0, label + ": expected GPU kernel launches > 0");
        require(st.kv_step_ops > 0, label + ": expected GPU kv_step_ext launches > 0");
        require(side_ram == 0, label + ": side_table_ram_bytes must be 0");
        if (side_reader) {
            require(side_h2d > 0, label + ": expected async H2D side-table staging bytes > 0");
        }
    }

    require(maya::e2e::gpu_model::global_live_allocs() == live_before,
            label + ": device memory leak detected after gpu_model destroy");

    std::cout << "  PASS " << std::left << std::setw(12) << label
              << " max_abs=" << std::scientific << std::setprecision(3) << worst_abs
              << " max_rel=" << worst_rel
              << " argmax=[";
    for (size_t i = 0; i < seq_gpu.size(); ++i) std::cout << (i ? "," : "") << seq_gpu[i];
    std::cout << "] launches=" << gpu_launches
              << " side_ram=" << side_ram
              << " side_h2d=" << side_h2d
              << " leaks=0\n";
}

// Synthetic real-mode Inkling 2 NVFP4 + .scale + folded-loop-core + full-attn inp_norm GPU test.
void run_synthetic_real_ik2_nvfp4(const maya::loader::Registry &registry, const TempDir &dir,
                                  const maya_backend_ops_v1 *gpu_ops, int dev_idx) {
    const uint32_t n_logical = 8, n_phys = 4;  // core [1..3) looped 3x: 1 + 3*2 + 1 = 8 visits over 4 physical blocks
    const uint32_t E = 64, H = 4, KVH = 2, HD = 32, Q = H * HD, KV = KVH * HD, NE = 8, NEU = 2, FF = 64, V = 64;
    const uint32_t win = 6, rel_len = 4, rel_ext = 6, taps = 4, gate_rank = 16;

    KvWriter kv;
    kv.str("general.architecture", "inkling2");
    kv.u32("inkling2.block_count", n_logical);
    kv.u32("inkling2.context_length", 131072);
    kv.u32("inkling2.embedding_length", E);
    kv.u32_array("inkling2.attention.head_count", std::vector<uint32_t>(n_logical, H));
    kv.u32_array("inkling2.attention.head_count_kv", std::vector<uint32_t>(n_logical, KVH));
    kv.u32("inkling2.attention.key_length", HD);
    kv.u32("inkling2.attention.value_length", HD);
    kv.u32("inkling2.attention.sliding_window", win);
    std::vector<uint8_t> swa_pat = {1, 1, 1, 1, 1, 1, 1, 0};
    kv.bool_array("inkling2.attention.sliding_window_pattern", swa_pat);
    kv.f32("inkling2.attention.layer_norm_rms_epsilon", 1e-6f);
    kv.f32("inkling2.attention.qk_clip", 22.6274166f);
    kv.f32("inkling2.attention.relative_clip", 8.0f);
    kv.u32("inkling2.attention.relative_extent", rel_ext);
    kv.u32("inkling2.attention.relative_length", rel_len);
    kv.u32("inkling2.attn_res.block_size", 4);
    kv.u32("inkling2.shortconv.l_cache", taps);
    kv.u32("inkling2.expert_count", NE);
    kv.u32("inkling2.expert_used_count", NEU);
    kv.u32("inkling2.feed_forward_length", FF);
    kv.u32("inkling2.expert_feed_forward_length", FF);
    kv.f32("inkling2.expert_weights_scale", 8.0f);
    kv.f32("inkling2.activation.situ_beta", 4.0f);
    kv.f32("inkling2.activation.situ_linear_beta", 25.0f);
    kv.f32("inkling2.final_logit_softcapping", 30.0f);
    kv.u32("inkling2.num_loops", 3);
    kv.u32("inkling2.loop.core_start", 1);
    kv.u32("inkling2.loop.core_end", 3);
    kv.u32("inkling2.loop.gate_rank", gate_rank);
    kv.u32("inkling2.vocab_size", V);
    kv.str("inkling2.kv_format", "fp8");

    std::vector<TensorDef> ts;
    ts.push_back(make_tensor("token_embd.weight", {E, V}, q4::T_Q8_0));
    ts.push_back(make_tensor("token_embd_norm.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor("output_norm.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor("output.weight", {E, V}, q4::T_Q8_0));
    ts.push_back(make_tensor("output_res_query.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor("loop_res_query.weight", {E, H}, q4::T_F32));
    ts.push_back(make_tensor("loop_kv_res_query.weight", {E, H}, q4::T_F32));

    for (uint32_t b = 0; b < n_phys; ++b) {
        const std::string bp = "blk." + std::to_string(b) + ".";
        const bool is_full = (b == 3);
        if (!is_full) {
            ts.push_back(make_tensor(bp + "attn_norm.weight", {E}, q4::T_F32));
            if (b > 0) ts.push_back(make_tensor(bp + "attn_res_query.weight", {E}, q4::T_F32));
        } else {
            ts.push_back(make_tensor(bp + "attn_q_inp_norm.weight", {E}, q4::T_F32));
            ts.push_back(make_tensor(bp + "attn_k_inp_norm.weight", {E}, q4::T_F32));
            ts.push_back(make_tensor(bp + "attn_v_inp_norm.weight", {E}, q4::T_F32));
            ts.push_back(make_tensor(bp + "attn_k_conv_proj.weight", {E, KVH * taps}, q4::T_BF16));
            ts.push_back(make_tensor(bp + "attn_v_conv_proj.weight", {E, KVH * taps}, q4::T_BF16));
            ts.push_back(make_tensor(bp + "attn_res_query.weight", {E, 3}, q4::T_F32));
        }
        ts.push_back(make_tensor(bp + "ffn_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(bp + "attn_q.weight", {E, Q}, q4::T_Q8_0));
        ts.push_back(make_tensor(bp + "attn_k.weight", {E, KV}, q4::T_Q8_0));
        ts.push_back(make_tensor(bp + "attn_v.weight", {E, KV}, q4::T_Q8_0));
        ts.push_back(make_tensor(bp + "attn_output.weight", {Q, E}, q4::T_Q8_0));
        ts.push_back(make_tensor(bp + "attn_gate.weight", {E, Q}, q4::T_Q8_0));
        ts.push_back(make_tensor(bp + "attn_k_conv.weight", {taps, KV}, q4::T_F32));
        ts.push_back(make_tensor(bp + "attn_v_conv.weight", {taps, KV}, q4::T_F32));
        ts.push_back(make_tensor(bp + "attn_post_conv.weight", {taps, E}, q4::T_F32));
        ts.push_back(make_tensor(bp + "ffn_post_conv.weight", {taps, E}, q4::T_F32));
        ts.push_back(make_tensor(bp + "attn_q_clip.weight", {HD, H}, q4::T_F32));
        ts.push_back(make_tensor(bp + "attn_rel.weight", {E, H * rel_len}, q4::T_Q8_0));
        ts.push_back(make_tensor(bp + "attn_rel_bias.weight", {rel_len, rel_ext}, q4::T_F32));
        ts.push_back(make_tensor(bp + "attn_rel_clip.weight", {rel_len, H}, q4::T_F32));
        ts.push_back(make_tensor(bp + "attn_sink_proj.weight", {E, H}, q4::T_BF16));
        ts.push_back(make_tensor(bp + "ffn_res_query.weight", {E}, q4::T_F32));
        if (b >= 1 && b < 3) {
            for (const char *st : {"loop_attn_", "loop_k_", "loop_v_", "loop_mlp_"}) {
                ts.push_back(make_tensor(bp + st + "down.weight", {2 * E, gate_rank}, q4::T_F32));
                ts.push_back(make_tensor(bp + st + "forget.weight", {gate_rank, E}, q4::T_F32));
                ts.push_back(make_tensor(bp + st + "gain.weight", {gate_rank, E}, q4::T_F32));
            }
        }
        ts.push_back(make_tensor(bp + "ffn_gate_inp.weight", {E, NE}, q4::T_F32));
        ts.push_back(make_tensor(bp + "exp_probs_b.bias", {NE}, q4::T_F32));
        if (b < 3) {
            ts.push_back(make_tensor(bp + "ffn_gate_up_exps.weight", {E, 2 * FF, NE}, q4::T_NVFP4));
            ts.push_back(make_tensor(bp + "ffn_gate_up_exps.scale", {NE}, q4::T_F32));
            ts.push_back(make_tensor(bp + "ffn_down_exps.weight", {FF, E, NE}, q4::T_NVFP4));
            ts.push_back(make_tensor(bp + "ffn_down_exps.scale", {NE}, q4::T_F32));
        } else {
            ts.push_back(make_tensor(bp + "ffn_gate_up_exps.weight", {E, 2 * FF, NE}, q4::T_Q8_0));
            ts.push_back(make_tensor(bp + "ffn_down_exps.weight", {FF, E, NE}, q4::T_Q8_0));
        }
    }

    const std::string path = dir.file("ik2_real_nvfp4_folded.gguf");
    write_file(path, make_gguf(kv, ts));

    Loaded lm = load_model(registry, path);
    const std::vector<std::string> bound_names = lm.binder->bound_tensor_names();
    std::unordered_set<std::string> bound_set(bound_names.begin(), bound_names.end());
    size_t unmapped = 0;
    for (const auto &t : lm.source->file().tensors()) {
        if (bound_set.find(t.name) == bound_set.end()) ++unmapped;
    }
    require(unmapped == 0, "ik2_nvfp4_folded: expected 0 unmapped tensors, got " + std::to_string(unmapped));

    const uint64_t live_before = maya::e2e::gpu_model::global_live_allocs();
    {
        maya::e2e::cpu_model cpu(lm.module, lm.instance.get(), *lm.source, *lm.binder, lm.files->files.n_layer, lm.geom);
        maya::e2e::gpu_model gpu(lm.module, lm.instance.get(), *lm.source, *lm.binder, lm.files->files.n_layer, lm.geom,
                                 gpu_ops, dev_idx, /*repeatable=*/true);
        const uint32_t prompt[4] = {2, 9, 15, 27};
        const auto c0 = cpu.forward(prompt, 4);
        const auto l0 = gpu.forward(prompt, 4);
        const auto p0 = compare_logits(c0, l0, "ik2_nvfp4_folded prefill");
        double worst_abs = p0.max_abs;
        double worst_rel = p0.max_rel;
        require(p0.max_abs < 1e-4 && p0.argmax_gpu == p0.argmax_cpu,
                "ik2_nvfp4_folded prefill parity failed: abs=" + std::to_string(p0.max_abs));
        uint32_t tok = p0.argmax_gpu;
        std::vector<uint32_t> seq = {tok};
        for (int s = 0; s < 3; ++s) {
            const auto cs = cpu.forward(&tok, 1);
            const auto ls = gpu.forward(&tok, 1);
            for (float v : ls) require(std::isfinite(v) && std::fabs(v) <= 30.01f, "ik2_nvfp4_folded softcap");
            const auto ps = compare_logits(cs, ls, "ik2_nvfp4_folded decode " + std::to_string(s));
            worst_abs = std::max(worst_abs, ps.max_abs);
            worst_rel = std::max(worst_rel, ps.max_rel);
            require(ps.max_abs < 1e-4 && ps.argmax_gpu == ps.argmax_cpu,
                    "ik2_nvfp4_folded decode parity failed: abs=" + std::to_string(ps.max_abs));
            tok = ps.argmax_gpu;
            seq.push_back(tok);
        }
        // Determinism + chunked-prefill parity on GPU: prefill(4)+decode(1) == prefill(5).
        gpu.reset();
        const auto l0_b = gpu.forward(prompt, 4);
        const auto p_det = compare_logits(l0, l0_b, "ik2_nvfp4_folded determinism");
        require(p_det.max_abs < 1e-6 && p_det.argmax_gpu == p_det.argmax_cpu, "ik2_nvfp4_folded deterministic");
        const uint32_t d1 = seq[0];
        const auto lg_chunk = gpu.forward(&d1, 1);
        gpu.reset();
        const uint32_t all5[5] = {2, 9, 15, 27, d1};
        const auto lg_full = gpu.forward(all5, 5);
        const auto p_chk = compare_logits(lg_chunk, lg_full, "ik2_nvfp4_folded chunk parity");
        require(p_chk.max_abs < 1e-4 && p_chk.argmax_gpu == p_chk.argmax_cpu,
                "ik2_nvfp4_folded chunk parity failed: abs=" + std::to_string(p_chk.max_abs));
        const auto st = gpu.stats();
        // Verify graph-captured T=1 decode (both full logits and device-side argmax) matches CPU reference.
        {
            maya::e2e::gpu_model gpu_fast(lm.module, lm.instance.get(), *lm.source, *lm.binder, lm.files->files.n_layer,
                                          lm.geom, gpu_ops, dev_idx, /*repeatable=*/false);
            const auto fl0 = gpu_fast.forward(prompt, 4);
            const auto fp0 = compare_logits(c0, fl0, "ik2_nvfp4_folded fast prefill");
            require(fp0.max_abs < 5e-3 && fp0.argmax_gpu == fp0.argmax_cpu, "ik2_nvfp4_folded fast prefill parity");
            uint32_t ftok = fp0.argmax_gpu;
            std::vector<uint32_t> fseq = {ftok};
            for (int s = 0; s < 3; ++s) {
                const auto fls = gpu_fast.forward(&ftok, 1);
                ftok = static_cast<uint32_t>(std::max_element(fls.begin(), fls.end()) - fls.begin());
                fseq.push_back(ftok);
            }
            require(fseq == seq, "ik2_nvfp4_folded graph logits decode sequence mismatch");

            gpu_fast.reset();
            const auto fl0b = gpu_fast.forward(prompt, 4);
            uint32_t atok = static_cast<uint32_t>(std::max_element(fl0b.begin(), fl0b.end()) - fl0b.begin());
            std::vector<uint32_t> aseq = {atok};
            for (int s = 0; s < 3; ++s) {
                atok = gpu_fast.forward_argmax(atok);
                aseq.push_back(atok);
            }
            require(aseq == seq, "ik2_nvfp4_folded graph argmax decode sequence mismatch");
            const auto fst = gpu_fast.stats();
            if (gpu_fast.device_info().graphs) {
                require(fst.graph_captures == 2 && fst.graph_replays == 6,
                        "ik2_nvfp4_folded expected 2 graph captures and 6 replays");
            }

            // Synthetic DSpark speculative decoding E2E parity (graph ON & graph OFF, 16 greedy tokens).
            {
                const uint32_t ds_layers = 2, ds_block = 4, ds_rank = 16, ds_ff = 128;
                KvWriter dkv;
                dkv.str("general.architecture", "dflash");
                dkv.u32("dflash.block_count", ds_layers);
                dkv.u32("dflash.block_size", ds_block);
                dkv.u32("dflash.dspark.markov_rank", ds_rank);
                dkv.u32("dflash.embedding_length", E);
                dkv.u32("dflash.feed_forward_length", ds_ff);
                dkv.u32("dflash.attention.head_count", H);
                dkv.u32("dflash.attention.head_count_kv", KVH);
                dkv.u32("dflash.attention.key_length", HD);
                dkv.u32("dflash.attention.sliding_window", win);
                dkv.u32("dflash.vocab_size", V);
                dkv.u32("dflash.vocab_size_unpadded", V);
                dkv.f32("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
                dkv.f32("dflash.rope.freq_base", 1e6f);
                dkv.f32("dflash.final_logit_softcapping", 30.0f);
                dkv.u32_array("dflash.target_layers", {2, 5, 8});  // 1-based -> 0-based {1, 4, 7}
                dkv.bool_array("dflash.attention.sliding_window_pattern", {1, 0});

                std::vector<TensorDef> dts;
                dts.push_back(make_tensor("dspark_fuse.weight", {3, ds_layers + 1}, q4::T_F32));
                dts.push_back(make_tensor("dspark_norm.weight", {E}, q4::T_F32));
                dts.push_back(make_tensor("dspark_hidden_out.weight", {ds_rank, E}, q4::T_BF16));
                dts.push_back(make_tensor("dspark_hidden_out.bias", {E}, q4::T_F32));
                dts.push_back(make_tensor("joint_proj.weight", {2 * ds_rank + 2 * E, 3 * ds_rank}, q4::T_BF16));
                dts.push_back(make_tensor("joint_proj.bias", {3 * ds_rank}, q4::T_F32));
                dts.push_back(make_tensor("markov_w1.weight", {ds_rank, V}, q4::T_BF16));
                dts.push_back(make_tensor("mask_embd.weight", {E}, q4::T_F32));
                dts.push_back(make_tensor("output_norm.weight", {E}, q4::T_F32));
                for (uint32_t dl = 0; dl < ds_layers; ++dl) {
                    const std::string dp = "blk." + std::to_string(dl) + ".";
                    dts.push_back(make_tensor(dp + "attn_norm.weight", {E}, q4::T_F32));
                    dts.push_back(make_tensor(dp + "attn_q.weight", {E, Q}, q4::T_Q8_0));
                    dts.push_back(make_tensor(dp + "attn_k.weight", {E, KV}, q4::T_Q8_0));
                    dts.push_back(make_tensor(dp + "attn_v.weight", {E, KV}, q4::T_Q8_0));
                    dts.push_back(make_tensor(dp + "attn_k_ctx.weight", {E, KV}, q4::T_Q8_0));
                    dts.push_back(make_tensor(dp + "attn_v_ctx.weight", {E, KV}, q4::T_Q8_0));
                    dts.push_back(make_tensor(dp + "attn_q_norm.weight", {HD}, q4::T_F32));
                    dts.push_back(make_tensor(dp + "attn_k_norm.weight", {HD}, q4::T_F32));
                    dts.push_back(make_tensor(dp + "attn_k_ctx_norm.weight", {HD}, q4::T_F32));
                    dts.push_back(make_tensor(dp + "attn_output.weight", {Q, E}, q4::T_Q8_0));
                    dts.push_back(make_tensor(dp + "dflare_norm.weight", {E}, q4::T_F32));
                    dts.push_back(make_tensor(dp + "ffn_norm.weight", {E}, q4::T_F32));
                    dts.push_back(make_tensor(dp + "ffn_gate.weight", {E, ds_ff}, q4::T_Q8_0));
                    dts.push_back(make_tensor(dp + "ffn_up.weight", {E, ds_ff}, q4::T_Q8_0));
                    dts.push_back(make_tensor(dp + "ffn_down.weight", {ds_ff, E}, q4::T_Q8_0));
                }
                const std::string dpath = dir.file("ik2_dspark_tiny.gguf");
                write_file(dpath, make_gguf(dkv, dts));

                // Reference 16 greedy tokens without DSpark.
                gpu_fast.reset();
                const auto ref_pf = gpu_fast.forward(prompt, 4);
                uint32_t rtok = argmax_of(ref_pf);
                std::vector<uint32_t> ref16 = {rtok};
                for (int s = 0; s < 15; ++s) {
                    rtok = gpu_fast.forward_argmax(rtok);
                    ref16.push_back(rtok);
                }

                // Attach DSpark and verify exact 16/16 greedy token match in both graph ON and graph OFF modes.
                gpu_fast.reset();
                const auto bad_path = dir.file("ik2_dspark_bad.gguf");
                auto bad_tensors = dts;
                for (auto &tensor : bad_tensors) {
                    if (tensor.name == "markov_w1.weight")
                        tensor = make_tensor(tensor.name, {ds_rank, V - 1}, q4::T_BF16);
                }
                write_file(bad_path, make_gguf(dkv, bad_tensors));
                bool rejected = false;
                try {
                    gpu_fast.attach_dspark(bad_path);
                } catch (const std::runtime_error &err) {
                    rejected = std::string(err.what()).find("vocabulary too small") != std::string::npos;
                }
                require(rejected && !gpu_fast.has_dspark(), "ik2 dspark rejects undersized vocabulary");
                gpu_fast.attach_dspark(dpath);
                require(gpu_fast.has_dspark() && gpu_fast.dspark_block_size() == ds_block,
                        "ik2_nvfp4_folded dspark attach");
                for (int mode = 0; mode < 2; ++mode) {
                    gpu_fast.set_graph_capture(mode == 0);
                    gpu_fast.reset();
                    const auto dpf = gpu_fast.forward(prompt, 4);
                    uint32_t cur = argmax_of(dpf);
                    std::vector<uint32_t> dseq = {cur};
                    while (dseq.size() < ref16.size()) {
                        const auto sr = gpu_fast.forward_dspark_step(cur);
                        require(sr.proposed == ds_block - 1u && sr.emitted_count >= 1u && sr.emitted_count <= ds_block,
                                "ik2_nvfp4_folded dspark step result bounds");
                        for (uint32_t j = 0; j < sr.emitted_count && dseq.size() < ref16.size(); ++j) {
                            dseq.push_back(sr.emitted[j]);
                        }
                        cur = sr.emitted[sr.emitted_count - 1u];
                    }
                    require(dseq == ref16,
                            std::string("ik2_nvfp4_folded dspark 16/16 parity mismatch (graph=") +
                                (mode == 0 ? "ON" : "OFF") + ")");
                    gpu_fast.reset();
                    cur = argmax_of(gpu_fast.forward(prompt, 4));
                    dseq = {cur};
                    while (dseq.size() < ref16.size()) {
                        const auto left = static_cast<uint32_t>(ref16.size() - dseq.size());
                        // Force a plain step between draft windows, then use the exact remaining budget.
                        const uint32_t budget = dseq.size() == 1u ? 1u : left;
                        const auto sr = gpu_fast.forward_dspark_auto(cur, budget);
                        require(sr.emitted_count >= 1 && sr.emitted_count <= budget &&
                                    sr.emitted_count == sr.accepted + 1 && sr.accepted <= sr.proposed &&
                                    (budget >= 4 || sr.proposed == 0),
                                "ik2 dspark auto budget");
                        dseq.insert(dseq.end(), sr.emitted, sr.emitted + sr.emitted_count);
                        cur = dseq.back();
                    }
                    require(dseq == ref16, "ik2 dspark adaptive parity");
                }
                const auto dst = gpu_fast.stats();
                require(dst.dspark_steps > 0 && dst.dspark_proposed > 0 && dst.dspark_weight_bytes_gpu > 0,
                        "ik2_nvfp4_folded dspark stats");
            }
        }
        std::cout << "  PASS ik2_nvfp4_real  mapped=" << bound_set.size() << "/" << lm.source->file().tensors().size()
                  << " max_abs=" << std::scientific << std::setprecision(3) << worst_abs
                  << " max_rel=" << worst_rel
                  << " argmax=[";
        for (size_t i = 0; i < seq.size(); ++i) std::cout << (i ? "," : "") << seq[i];
        std::cout << "] launches=" << st.gpu_launches
                  << " graph=PASS dspark=16/16 leaks=0\n";
    }
    require(maya::e2e::gpu_model::global_live_allocs() == live_before, "ik2_nvfp4_folded leak check");
}

// Synthetic real-mode Hy4-Flash (hy_v4_flash): 4-stream iHC, Engram F8_E4M3, Indexed MLA + DSA pooling/select,
// SWA-MLA with 2x heads & rope_base_swa, per-head sinks, attn_gate, dense lead + latent-space MoE + shared expert.
void run_synthetic_real_hy4(const maya::loader::Registry &registry, const TempDir &dir,
                            const maya_backend_ops_v1 *gpu_ops, int dev_idx) {
    const uint32_t NL = 4, E = 64, V = 64, NFF = 128, NE = 8, NEU = 2, FFE = 64, NLAT = 32, SFF = 64;
    const uint32_t QR = 32, KL = 32, KM = 24, VM = 16, R = 8, NOPE = KM - R, KR = KL + R;
    const uint32_t IH = 4, ID = 16, KP = 2, TOPK = 4, N_SWA = 4, HC = 4;
    const uint32_t EG_NGRAM = 3, EG_HEADS = 2, EG_COLS = 4, EG_DIM = 16, EG_ROWS = 128;
    const std::vector<uint32_t> heads = {4, 4, 8, 8};
    const std::vector<uint8_t> swa = {0, 0, 1, 1};
    const std::vector<uint8_t> ix = {1, 1, 0, 0};

    KvWriter kv;
    kv.str("general.architecture", "hy_v4_flash");
    kv.u32("hy_v4_flash.block_count", NL);
    kv.u32("hy_v4_flash.context_length", 1024);
    kv.u32("hy_v4_flash.embedding_length", E);
    kv.u32("hy_v4_flash.vocab_size", V);
    kv.u32("hy_v4_flash.feed_forward_length", NFF);
    kv.u32("hy_v4_flash.leading_dense_block_count", 1);
    kv.u32("hy_v4_flash.expert_count", NE);
    kv.u32("hy_v4_flash.expert_used_count", NEU);
    kv.u32("hy_v4_flash.expert_feed_forward_length", FFE);
    kv.u32("hy_v4_flash.expert_shared_count", 1);
    kv.u32("hy_v4_flash.expert_latent_length", NLAT);
    kv.f32("hy_v4_flash.expert_weights_scale", 3.998f);
    kv.bool_val("hy_v4_flash.expert_weights_norm", true);
    kv.u32("hy_v4_flash.expert_gating_func", 2);
    kv.f32_array("hy_v4_flash.swiglu_clamp_exp", {10.0f, 10.0f, 10.0f, 10.0f});
    kv.f32("hy_v4_flash.attention.layer_norm_rms_epsilon", 1e-5f);
    kv.u32("hy_v4_flash.attention.q_lora_rank", QR);
    kv.u32("hy_v4_flash.attention.kv_lora_rank", KL);
    kv.u32("hy_v4_flash.attention.key_length_mla", KM);
    kv.u32("hy_v4_flash.attention.value_length_mla", VM);
    kv.u32("hy_v4_flash.rope.dimension_count", R);
    kv.f32("hy_v4_flash.rope.freq_base", 10000000.0f);
    kv.f32("hy_v4_flash.rope.freq_base_swa", 10000.0f);
    kv.u32("hy_v4_flash.attention.sliding_window", N_SWA);
    kv.u32_array("hy_v4_flash.attention.head_count", heads);
    kv.u32("hy_v4_flash.attention.head_count_kv", 1);
    kv.bool_array("hy_v4_flash.attention.sliding_window_pattern", swa);
    kv.bool_array("hy_v4_flash.attention.indexer.types", ix);
    kv.u32("hy_v4_flash.attention.indexer.head_count", IH);
    kv.u32("hy_v4_flash.attention.indexer.key_length", ID);
    kv.u32("hy_v4_flash.attention.indexer.top_k", TOPK);
    kv.u32("hy_v4_flash.attention.indexer.kpool", KP);
    kv.bool_val("hy_v4_flash.attention.indexer.kpool_select_tail", true);
    kv.u32("hy_v4_flash.hyper_connection.count", HC);
    kv.f32("hy_v4_flash.hyper_connection.epsilon", 1e-6f);
    kv.f32("hy_v4_flash.hyper_connection.magnitude", 2.0f);
    kv.i32_array("hy_v4_flash.ple.layers", {1});
    kv.u32("hy_v4_flash.ple.ngram_size", EG_NGRAM);
    kv.u32("hy_v4_flash.ple.heads_per_ngram", EG_HEADS);
    kv.u32("hy_v4_flash.embedding_length_per_layer_input", EG_DIM);
    kv.u64_array("hy_v4_flash.ple.layer_multipliers", {1315423911ull, 2654435761ull, 2246822519ull});
    kv.u64_array("hy_v4_flash.ple.head_vocab_sizes", {29ull, 31ull, 29ull, 31ull});
    kv.u64_array("hy_v4_flash.ple.head_offsets", {0ull, 32ull, 64ull, 96ull});
    std::vector<int32_t> tm(V);
    for (uint32_t i = 0; i < V; ++i) tm[i] = (i == 0) ? -1 : static_cast<int32_t>(i);
    kv.i32_array("hy_v4_flash.engram.token_map", tm);
    kv.u32("hy_v4_flash.engram.pad_token_id", 1);

    std::vector<TensorDef> ts;
    ts.push_back(make_tensor("token_embd.weight", {E, V}, q4::T_Q8_0));
    ts.push_back(make_tensor("output.weight", {E, V}, q4::T_Q8_0));
    ts.push_back(make_tensor("output_norm.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor("output_hc_fn.weight", {HC * E, HC}, q4::T_F32));
    ts.push_back(make_tensor("output_hc_base.weight", {HC}, q4::T_F32));
    ts.push_back(make_tensor("output_hc_scale.weight", {1}, q4::T_F32));
    {
        TensorDef pt;
        pt.name = "per_layer_token_embd.weight";
        pt.ne = {EG_DIM, EG_ROWS};
        pt.type = q4::T_F8_E4M3;
        pt.bytes.resize(static_cast<size_t>(EG_DIM) * EG_ROWS);
        for (size_t i = 0; i < pt.bytes.size(); ++i)
            pt.bytes[i] = q4::fp32_to_e4m3(static_cast<float>(0.6 * unit_of(0x485934ull, i)));
        ts.push_back(std::move(pt));
    }
    for (uint32_t il = 0; il < NL; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const int64_t Hl = heads[il];
        ts.push_back(make_tensor(p + "hc_attn_fn.weight", {HC * E, 2 * HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_attn_base.weight", {2 * HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_attn_scale.weight", {2}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "post_attention_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_ffn_fn.weight", {HC * E, 2 * HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_ffn_base.weight", {2 * HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_ffn_scale.weight", {2}, q4::T_F32));
        ts.push_back(make_tensor(p + "ffn_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "post_ffw_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_q_a.weight", {E, QR}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_q_a_norm.weight", {QR}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_q_b.weight", {QR, Hl * KM}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_kv_a_mqa.weight", {E, KR}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_kv_a_norm.weight", {KL}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_k_b.weight", {NOPE, KL, Hl}, q4::T_BF16));
        ts.push_back(make_tensor(p + "attn_v_b.weight", {KL, VM, Hl}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_gate.weight", {E, Hl * VM}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_sinks.weight", {Hl}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_output.weight", {Hl * VM, E}, q4::T_Q8_0));
        if (ix[il]) {
            ts.push_back(make_tensor(p + "indexer.attn_k.weight", {E, ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer.k_norm.weight", {ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer.attn_q_b.weight", {QR, IH * ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer.proj.weight", {E, IH}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer_compressor_value.weight", {ID, ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer_compressor_gate.weight", {ID, ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer_compressor_ape.weight", {ID, KP}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer_compressor_norm.weight", {ID}, q4::T_F32));
        }
        if (il == 1) {
            ts.push_back(make_tensor(p + "engram_kv.weight", {EG_COLS * EG_DIM, (HC + 1) * E}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "engram_kv_b.weight", {E, HC + 1}, q4::T_F32));
            ts.push_back(make_tensor(p + "engram_gate.weight", {E, HC}, q4::T_F32));
            ts.push_back(make_tensor(p + "engram_lookup_norm.weight", {EG_DIM, EG_COLS}, q4::T_F32));
            ts.push_back(make_tensor(p + "engram_hc_scale.weight", {E, HC}, q4::T_F32));
            ts.push_back(make_tensor(p + "engram_pre_gamma.weight", {E}, q4::T_F32));
        }
        if (il == 0) {
            ts.push_back(make_tensor(p + "ffn_gate.weight", {E, NFF}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_up.weight", {E, NFF}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_down.weight", {NFF, E}, q4::T_Q8_0));
        } else {
            ts.push_back(make_tensor(p + "ffn_gate_inp.weight", {E, NE}, q4::T_F32));
            ts.push_back(make_tensor(p + "exp_probs_b.bias", {NE}, q4::T_F32));
            ts.push_back(make_tensor(p + "ffn_routed_down.weight", {E, NLAT}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_routed_up.weight", {NLAT, E}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_gate_exps.weight", {NLAT, FFE, NE}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_up_exps.weight", {NLAT, FFE, NE}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_down_exps.weight", {FFE, NLAT, NE}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_gate_shexp.weight", {E, SFF}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_up_shexp.weight", {E, SFF}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_down_shexp.weight", {SFF, E}, q4::T_Q8_0));
        }
    }

    const std::string path = dir.file("hy4_real_prod.gguf");
    write_file(path, make_gguf(kv, ts));

    Loaded lm = load_model(registry, path);
    const std::vector<std::string> bound_names = lm.binder->bound_tensor_names();
    std::unordered_set<std::string> bound_set(bound_names.begin(), bound_names.end());
    size_t unmapped = 0;
    for (const auto &t : lm.source->file().tensors()) {
        if (bound_set.find(t.name) == bound_set.end()) ++unmapped;
    }
    require(unmapped == 0, "hy4_real: expected 0 unmapped tensors, got " + std::to_string(unmapped));

    const uint64_t live_before = maya::e2e::gpu_model::global_live_allocs();
    double worst_abs = 0.0, worst_rel = 0.0;
    uint64_t launches = 0;
    {
        maya::e2e::cpu_model cpu(lm.module, lm.instance.get(), *lm.source, *lm.binder, lm.files->files.n_layer, lm.geom);
        maya::e2e::gpu_model gpu(lm.module, lm.instance.get(), *lm.source, *lm.binder, lm.files->files.n_layer, lm.geom,
                                 gpu_ops, dev_idx, /*repeatable=*/true);
        const uint32_t prompt[6] = {0, 5, 11, 17, 23, 29};
        auto check = [&](const std::vector<float> &c, const std::vector<float> &g, const char *tag) {
            const ParitySummary ps = compare_logits(g, c, std::string("hy4_real ") + tag);
            worst_abs = std::max(worst_abs, ps.max_abs);
            worst_rel = std::max(worst_rel, ps.max_rel);
            require(ps.max_abs < 2e-4, std::string("hy4_real ") + tag + " max_abs=" + std::to_string(ps.max_abs));
            require(ps.argmax_gpu == ps.argmax_cpu, std::string("hy4_real ") + tag + " argmax mismatch");
        };
        check(cpu.forward(prompt, 6), gpu.forward(prompt, 6), "prefill");
        const uint32_t dec[3] = {37, 41, 53};
        for (uint32_t s = 0; s < 3; ++s) check(cpu.forward(&dec[s], 1), gpu.forward(&dec[s], 1), "decode");
        launches = gpu.stats().gpu_launches;
    }
    require(maya::e2e::gpu_model::global_live_allocs() == live_before, "hy4_real: GPU memory leak");
    std::cout << "  PASS  hy4_real        mapped=" << bound_set.size() << "/" << ts.size() << " max_abs="
              << std::scientific << std::setprecision(3) << worst_abs << " max_rel=" << worst_rel
              << " launches=" << launches << " leaks=0\n";
}

// Real Hy4-Flash GGUF execution & optional CPU-vs-GPU parity + binary logit dump (--real-hy4 <path>).
void run_real_hy4_gguf(const std::string &path, const maya::loader::Registry &registry,
                       const maya_backend_ops_v1 *gpu_ops, int dev_idx, uint32_t max_layers, uint32_t decode_steps,
                       const std::vector<uint32_t> &custom_tokens, bool skip_cpu, const std::string &dump_logits_path) {
    using clock_t = std::chrono::steady_clock;
    const auto t0 = clock_t::now();
    Loaded lm = load_model(registry, path);
    const auto t1 = clock_t::now();
    const double bind_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const std::vector<std::string> bound_names = lm.binder->bound_tensor_names();
    std::unordered_set<std::string> bound_set(bound_names.begin(), bound_names.end());
    size_t unmapped = 0;
    for (const auto &t : lm.source->file().tensors()) {
        if (bound_set.find(t.name) == bound_set.end()) ++unmapped;
    }
    std::cout << "REAL-HY4 OPEN: arch=" << lm.source->architecture() << " layers=" << lm.files->files.n_layer
              << " max_layers=" << max_layers << " mapped=" << bound_set.size() << "/"
              << lm.source->file().tensors().size() << " unmapped=" << unmapped
              << " open_bind_ms=" << std::fixed << std::setprecision(1) << bind_ms << "\n";
    require(unmapped == 0, "real-hy4: unmapped tensors = " + std::to_string(unmapped));

    std::vector<uint32_t> prompt = custom_tokens.empty() ? std::vector<uint32_t>{1u, 2u, 3u, 4u} : custom_tokens;
    std::ofstream dump_f;
    if (!dump_logits_path.empty()) {
        dump_f.open(dump_logits_path, std::ios::binary | std::ios::trunc);
        require(dump_f.good(), "real-hy4: cannot open dump_logits file " + dump_logits_path);
    }

    const uint64_t live_before = maya::e2e::gpu_model::global_live_allocs();
    {
        std::unique_ptr<maya::e2e::cpu_model> cpu;
        if (!skip_cpu) {
            cpu = std::make_unique<maya::e2e::cpu_model>(lm.module, lm.instance.get(), *lm.source, *lm.binder,
                                                         lm.files->files.n_layer, lm.geom);
            cpu->set_max_layers(max_layers);
        }
        maya::e2e::gpu_model gpu(lm.module, lm.instance.get(), *lm.source, *lm.binder, lm.files->files.n_layer, lm.geom,
                                 gpu_ops, dev_idx, /*repeatable=*/true);
        gpu.set_max_layers(max_layers);

        auto argmax_vec = [](const std::vector<float> &v) -> uint32_t {
            uint32_t best = 0;
            for (uint32_t i = 1; i < v.size(); ++i)
                if (v[i] > v[best]) best = i;
            return best;
        };
        const auto tp0 = clock_t::now();
        std::vector<float> g_log = gpu.forward(prompt.data(), static_cast<uint32_t>(prompt.size()));
        const auto tp1 = clock_t::now();
        const double pf_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
        uint32_t next_tok = argmax_vec(g_log);
        if (dump_f.is_open()) dump_f.write(reinterpret_cast<const char *>(g_log.data()), g_log.size() * sizeof(float));

        if (cpu) {
            const auto tc0 = clock_t::now();
            const std::vector<float> c_log = cpu->forward(prompt.data(), static_cast<uint32_t>(prompt.size()));
            const auto tc1 = clock_t::now();
            const double cpu_ms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();
            const ParitySummary ps = compare_logits(g_log, c_log, "real-hy4 prefill");
            std::cout << "  PREFILL(" << prompt.size() << "): gpu_ms=" << std::fixed << std::setprecision(1) << pf_ms
                      << " cpu_ms=" << cpu_ms << " max_abs=" << std::scientific << std::setprecision(3) << ps.max_abs
                      << " max_rel=" << ps.max_rel << " argmax_gpu=" << ps.argmax_gpu
                      << " argmax_cpu=" << ps.argmax_cpu << "\n";
            require(ps.max_abs < 1e-3 && ps.argmax_gpu == ps.argmax_cpu, "real-hy4 prefill CPU vs GPU parity");
        } else {
            std::cout << "  PREFILL(" << prompt.size() << "): gpu_ms=" << std::fixed << std::setprecision(1) << pf_ms
                      << " argmax=" << next_tok << " top_logit=" << std::setprecision(4) << g_log[next_tok] << "\n";
        }

        std::vector<uint32_t> generated = {next_tok};
        const auto td0 = clock_t::now();
        for (uint32_t s = 0; s < decode_steps; ++s) {
            const auto ts0 = clock_t::now();
            g_log = gpu.forward(&next_tok, 1u);
            const auto ts1 = clock_t::now();
            const double gms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
            const uint32_t tok_out = argmax_vec(g_log);
            if (dump_f.is_open())
                dump_f.write(reinterpret_cast<const char *>(g_log.data()), g_log.size() * sizeof(float));
            if (cpu) {
                const auto tc0 = clock_t::now();
                const std::vector<float> c_log = cpu->forward(&next_tok, 1u);
                const auto tc1 = clock_t::now();
                const double cms = std::chrono::duration<double, std::milli>(tc1 - tc0).count();
                const ParitySummary ps = compare_logits(g_log, c_log, "real-hy4 decode");
                std::cout << "  DECODE[" << s << "]: gpu_ms=" << std::fixed << std::setprecision(1) << gms
                          << " cpu_ms=" << cms << " max_abs=" << std::scientific << std::setprecision(3) << ps.max_abs
                          << " max_rel=" << ps.max_rel << " argmax_gpu=" << ps.argmax_gpu
                          << " argmax_cpu=" << ps.argmax_cpu << "\n";
                require(ps.max_abs < 1e-3 && ps.argmax_gpu == ps.argmax_cpu, "real-hy4 decode CPU vs GPU parity");
            }
            next_tok = tok_out;
            generated.push_back(next_tok);
        }
        const auto td1 = clock_t::now();
        const double dec_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        const double tps = (dec_ms > 0.0 && decode_steps > 0) ? (decode_steps * 1000.0 / dec_ms) : 0.0;
        const auto st = gpu.stats();
        std::cout << "  GENERATED_IDS:";
        for (uint32_t id : generated) std::cout << " " << id;
        std::cout << "\n  SUMMARY: weight_gpu_MiB=" << std::fixed << std::setprecision(1)
                  << (static_cast<double>(st.weight_bytes_gpu) / (1024.0 * 1024.0))
                  << " gpu_launches=" << st.gpu_launches << " decode_tps=" << std::setprecision(3) << tps << "\n";
    }
    require(maya::e2e::gpu_model::global_live_allocs() == live_before, "real-hy4: device memory leak");
    std::cout << "REAL-HY4 GPU VERIFICATION PASSED (leaks=0)\n";
}

// Synthetic real-mode NemoChonk (Mistral 5 Nano): T_MXFP4 3D latent MoE experts + T_BF16 projections +
// 3-stream wide residual + 3-Householder GDP + NoPE 4-head DSA (dense & sparse top-K) + squared-ReLU clamp 16.0.
void run_synthetic_real_nemochonk_mxfp4(const maya::loader::Registry &registry, const TempDir &dir,
                                        const maya_backend_ops_v1 *gpu_ops, int dev_idx) {
    const std::string pat = "M-*EME-";  // 7 layers: GDP, Dense, DSA+paired MoE, GDP+paired MoE, Dense
    const uint32_t NL = static_cast<uint32_t>(pat.size());
    const uint32_t E = 64, FF = 128, H = 4, KVH = 1, HD = 32, Q_DIM = H * HD, KV_DIM = KVH * HD;
    const uint32_t G_NH = 4, G_QKD = 16, G_VD = 16, G_HH = 3, G_CK = 4;
    const uint32_t G_QK = G_NH * G_QKD, G_V = G_NH * G_VD;
    const uint32_t D_IH = 4, D_ID = 32, D_TOPK = 4;  // top_k=4 so prefill(5)+decode(4) exercises sparse DSA!
    const uint32_t NE = 8, NEU = 2, EL = 32, EFF = 64, WR = 3, V = 64;

    KvWriter kv;
    kv.str("general.architecture", "nemochonk");
    kv.u32("nemochonk.block_count", NL);
    kv.u32("nemochonk.context_length", 1024);
    kv.u32("nemochonk.embedding_length", E);
    kv.u32("nemochonk.feed_forward_length", FF);
    kv.u32("nemochonk.attention.head_count", H);
    kv.u32("nemochonk.attention.head_count_kv", KVH);
    kv.u32("nemochonk.attention.key_length", HD);
    kv.u32("nemochonk.attention.value_length", HD);
    kv.f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
    kv.u32("nemochonk.expert_count", NE);
    kv.u32("nemochonk.expert_used_count", NEU);
    kv.u32("nemochonk.expert_feed_forward_length", EFF);
    kv.u32("nemochonk.expert_shared_count", 1);
    kv.f32("nemochonk.expert_weights_scale", 3.16f);
    kv.f32("nemochonk.squared_relu_tanh_clamp_scale", 16.0f);
    kv.u32("nemochonk.vocab_size", V);
    kv.str("nemochonk.nope", "nope");
    kv.str("nemochonk.hybrid_layer_pattern", pat);
    kv.str("nemochonk.params_json",
           "{\"gdp\":{\"n_qk_heads\":4,\"n_v_heads\":4,\"qk_head_dim\":16,\"v_head_dim\":16,"
           "\"num_householder\":3,\"conv_kernel_size\":4},"
           "\"dsa\":{\"n_heads\":4,\"head_dim\":32,\"topk\":4,\"fp8_kv_cache\":true},"
           "\"moe\":{\"expert_latent_dim\":32,\"shortcut_moe_pos1\":true},"
           "\"wide_residual\":{\"num_residuals\":3},\"mtp\":{\"depth\":0,\"n_layers\":0}}");

    std::vector<TensorDef> ts;
    ts.push_back(make_tensor("tok_embeddings.weight", {E, V}, q4::T_BF16));
    ts.push_back(make_tensor("norm.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor("output.weight", {E, V}, q4::T_BF16));
    ts.push_back(make_tensor("wide_residual_readout.read_logit", {WR}, q4::T_F32));

    auto add_conn = [&](const std::string &cp) {
        ts.push_back(make_tensor(cp + ".reader.read_logit", {WR}, q4::T_F32));
        ts.push_back(make_tensor(cp + ".writer.discount.retention_logit", {WR}, q4::T_F32));
        ts.push_back(make_tensor(cp + ".writer.write_logit", {WR}, q4::T_F32));
    };
    auto add_moe = [&](const std::string &p) {
        ts.push_back(make_tensor(p + "ffn_norm.weight", {E}, q4::T_F32));
        add_conn(p + "ffn_connection");
        ts.push_back(make_tensor(p + "shortcut_moe_reader.read_logit", {WR}, q4::T_F32));
        ts.push_back(make_tensor(p + "shortcut_moe_pre_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "gate.weight", {E, NE}, q4::T_F32));
        ts.push_back(make_tensor(p + "router_biases", {NE}, q4::T_F32));
        ts.push_back(make_tensor(p + "routed_expert_down_proj.weight", {E, EL}, q4::T_BF16));
        ts.push_back(make_tensor(p + "routed_expert_norm.weight", {EL}, q4::T_F32));
        ts.push_back(make_tensor(p + "routed_expert_up_proj.weight", {EL, E}, q4::T_BF16));
        ts.push_back(make_tensor(p + "experts.w1.weight", {EL, EFF, NE}, q4::T_MXFP4));
        ts.push_back(make_tensor(p + "experts.w2.weight", {EFF, EL, NE}, q4::T_MXFP4));
        ts.push_back(make_tensor(p + "shared_experts.w1.weight", {E, EFF}, q4::T_BF16));
        ts.push_back(make_tensor(p + "shared_experts.w2.weight", {EFF, E}, q4::T_BF16));
    };

    for (uint32_t il = 0; il < NL; ++il) {
        const char k = pat[il];
        if (k == 'E') continue;  // paired into preceding M/*
        const std::string p = "layers." + std::to_string(il) + ".";
        const bool paired = (il + 1u < NL && pat[il + 1u] == 'E');
        if (k == 'M') {
            ts.push_back(make_tensor(p + "attention_norm.weight", {E}, q4::T_F32));
            add_conn(p + "attention_connection");
            ts.push_back(make_tensor(p + "attention.wq.weight", {E, G_QK}, q4::T_BF16));
            ts.push_back(make_tensor(p + "attention.wk.weight", {E, G_HH * G_QK}, q4::T_BF16));
            ts.push_back(make_tensor(p + "attention.wv.weight", {E, G_HH * G_V}, q4::T_BF16));
            ts.push_back(make_tensor(p + "attention.q_conv1d.weight", {G_CK, G_QK}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.k_conv1d.weight", {G_CK, G_HH * G_QK}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.v_conv1d.weight", {G_CK, G_HH * G_V}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.w_decay.weight", {E, G_NH}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.w_beta.weight", {E, G_HH * G_NH}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.decay.A_log", {G_NH}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.decay.dt_bias", {G_NH}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.wo_gate.weight", {E, G_V}, q4::T_BF16));
            ts.push_back(make_tensor(p + "attention.o_norm.weight", {G_V}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.wo.weight", {G_V, E}, q4::T_BF16));
            if (paired) add_moe(p);
        } else if (k == '*') {
            ts.push_back(make_tensor(p + "attention_norm.weight", {E}, q4::T_F32));
            add_conn(p + "attention_connection");
            ts.push_back(make_tensor(p + "attention.wq.weight", {E, Q_DIM}, q4::T_BF16));
            ts.push_back(make_tensor(p + "attention.wk.weight", {E, KV_DIM}, q4::T_BF16));
            ts.push_back(make_tensor(p + "attention.wv.weight", {E, KV_DIM}, q4::T_BF16));
            ts.push_back(make_tensor(p + "attention.wo.weight", {Q_DIM, E}, q4::T_BF16));
            ts.push_back(make_tensor(p + "attention.indexer.q_input_norm.weight", {E}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.indexer.q_input_norm.bias", {E}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.indexer.k_norm.weight", {D_ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.indexer.k_norm.bias", {D_ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "attention.indexer.wq_b.weight", {E, D_IH * D_ID}, q4::T_BF16));
            ts.push_back(make_tensor(p + "attention.indexer.wk.weight", {E, D_ID}, q4::T_BF16));
            ts.push_back(make_tensor(p + "attention.indexer.weights_proj.weight", {E, D_IH}, q4::T_F32));
            if (paired) add_moe(p);
        } else if (k == '-') {
            ts.push_back(make_tensor(p + "ffn_norm.weight", {E}, q4::T_F32));
            add_conn(p + "ffn_connection");
            ts.push_back(make_tensor(p + "ffn.ffn.w1.weight", {E, FF}, q4::T_BF16));
            ts.push_back(make_tensor(p + "ffn.ffn.w2.weight", {FF, E}, q4::T_BF16));
        }
    }

    const std::string path = dir.file("nemochonk_real_mxfp4.gguf");
    write_file(path, make_gguf(kv, ts));

    Loaded lm = load_model(registry, path);
    const std::vector<std::string> bound_names = lm.binder->bound_tensor_names();
    std::unordered_set<std::string> bound_set(bound_names.begin(), bound_names.end());
    size_t unmapped = 0;
    for (const auto &t : lm.source->file().tensors()) {
        if (bound_set.find(t.name) == bound_set.end()) ++unmapped;
    }
    require(unmapped == 0, "nemochonk_mxfp4_real: expected 0 unmapped tensors, got " + std::to_string(unmapped));

    const uint64_t live_before = maya::e2e::gpu_model::global_live_allocs();
    {
        maya::e2e::cpu_model cpu(lm.module, lm.instance.get(), *lm.source, *lm.binder, lm.files->files.n_layer, lm.geom);
        maya::e2e::gpu_model gpu(lm.module, lm.instance.get(), *lm.source, *lm.binder, lm.files->files.n_layer, lm.geom,
                                 gpu_ops, dev_idx, /*repeatable=*/true);
        const uint32_t prompt[5] = {1, 7, 13, 21, 35};
        const auto c0 = cpu.forward(prompt, 5);
        const auto l0 = gpu.forward(prompt, 5);
        const auto p0 = compare_logits(l0, c0, "nemochonk_mxfp4_real prefill");
        double worst_abs = p0.max_abs;
        double worst_rel = p0.max_rel;
        require(p0.max_rel < 5e-4 && p0.argmax_gpu == p0.argmax_cpu,
                "nemochonk_mxfp4_real prefill parity failed: abs=" + std::to_string(p0.max_abs) +
                    " rel=" + std::to_string(p0.max_rel));

        uint32_t tok = p0.argmax_gpu;
        std::vector<uint32_t> seq = {tok};
        for (int s = 0; s < 4; ++s) {
            const auto cs = cpu.forward(&tok, 1);
            const auto ls = gpu.forward(&tok, 1);
            const auto ps = compare_logits(ls, cs, "nemochonk_mxfp4_real decode " + std::to_string(s));
            worst_abs = std::max(worst_abs, ps.max_abs);
            worst_rel = std::max(worst_rel, ps.max_rel);
            require(ps.max_rel < 5e-4 && ps.argmax_gpu == ps.argmax_cpu,
                    "nemochonk_mxfp4_real decode parity failed: abs=" + std::to_string(ps.max_abs) +
                        " rel=" + std::to_string(ps.max_rel));
            tok = ps.argmax_gpu;
            seq.push_back(tok);
        }

        // Determinism + chunked-prefill parity on GPU: prefill(5)+decode(1) == prefill(6).
        gpu.reset();
        const auto l0_b = gpu.forward(prompt, 5);
        const auto p_det = compare_logits(l0, l0_b, "nemochonk_mxfp4_real determinism");
        require(p_det.max_abs < 1e-6 && p_det.argmax_gpu == p_det.argmax_cpu, "nemochonk_mxfp4_real deterministic");
        const uint32_t d1 = seq[0];
        const auto lg_chunk = gpu.forward(&d1, 1);
        gpu.reset();
        const uint32_t all6[6] = {1, 7, 13, 21, 35, d1};
        const auto lg_full = gpu.forward(all6, 6);
        const auto p_chk = compare_logits(lg_chunk, lg_full, "nemochonk_mxfp4_real chunk parity");
        require(p_chk.max_rel < 5e-4 && p_chk.argmax_gpu == p_chk.argmax_cpu,
                "nemochonk_mxfp4_real chunk parity failed: abs=" + std::to_string(p_chk.max_abs));

        const auto st = gpu.stats();
        require(st.gpu_launches > 0, "nemochonk_mxfp4_real gpu_launches > 0");
        std::cout << "  PASS nc_mxfp4_real   mapped=" << bound_set.size() << "/" << lm.source->file().tensors().size()
                  << " max_abs=" << std::scientific << std::setprecision(3) << worst_abs
                  << " max_rel=" << worst_rel
                  << " argmax=[";
        for (size_t i = 0; i < seq.size(); ++i) std::cout << (i ? "," : "") << seq[i];
        std::cout << "] launches=" << st.gpu_launches << " dsa_topk=" << D_TOPK << " leaks=0\n";
    }
    require(maya::e2e::gpu_model::global_live_allocs() == live_before, "nemochonk_mxfp4_real leak check");
}

void run_real_nemochonk_gguf(const std::string &gguf_path, const maya::loader::Registry &registry,
                             const maya_backend_ops_v1 *gpu_ops, int dev_idx, uint32_t max_layers,
                             uint32_t decode_steps, const std::vector<uint32_t> &override_prompt) {
    using clock_t = std::chrono::steady_clock;
    const auto t_open0 = clock_t::now();
    Loaded lm = load_model(registry, gguf_path);
    const auto t_open1 = clock_t::now();

    require(lm.module && std::string(lm.module->id) == "nemochonk", "real-nemochonk: module must be nemochonk");
    const std::vector<std::string> bound_names = lm.binder->bound_tensor_names();
    std::unordered_set<std::string> bound_set(bound_names.begin(), bound_names.end());
    size_t unmapped = 0;
    for (const auto &t : lm.source->file().tensors()) {
        if (bound_set.find(t.name) == bound_set.end()) ++unmapped;
    }
    std::cout << "REAL-NEMOCHONK GGUF: " << gguf_path << "\n"
              << "  arch=" << lm.source->architecture()
              << " layers=" << lm.files->files.n_layer << " (running max_layers=" << max_layers << ")"
              << " E=" << lm.geom.n_embd << " H=" << lm.geom.heads << " KVH=" << lm.geom.kv_heads
              << " HD=" << lm.geom.head_dim << " NE=" << lm.geom.n_expert
              << " tensors_mapped=" << bound_set.size() << "/" << lm.source->file().tensors().size()
              << " unmapped=" << unmapped
              << " open_bind_ms=" << std::fixed << std::setprecision(1)
              << std::chrono::duration<double, std::milli>(t_open1 - t_open0).count() << "\n";
    require(unmapped == 0, "real-nemochonk: found " + std::to_string(unmapped) + " unmapped tensors");

    std::vector<uint32_t> prompt = override_prompt;
    if (prompt.empty()) prompt = {1u, 100u, 200u};

    const uint64_t live_before = maya::e2e::gpu_model::global_live_allocs();
    {
        maya::e2e::cpu_model cpu(lm.module, lm.instance.get(), *lm.source, *lm.binder, lm.files->files.n_layer, lm.geom);
        maya::e2e::gpu_model gpu(lm.module, lm.instance.get(), *lm.source, *lm.binder, lm.files->files.n_layer, lm.geom,
                                 gpu_ops, dev_idx, /*repeatable=*/true);
        if (max_layers > 0) {
            cpu.set_max_layers(max_layers);
            gpu.set_max_layers(max_layers);
        }

        const auto t_gpu0 = clock_t::now();
        const auto lg = gpu.forward(prompt.data(), static_cast<uint32_t>(prompt.size()));
        const auto t_gpu1 = clock_t::now();
        const auto t_cpu0 = clock_t::now();
        const auto lc = cpu.forward(prompt.data(), static_cast<uint32_t>(prompt.size()));
        const auto t_cpu1 = clock_t::now();

        const auto p0 = compare_logits(lg, lc, "real-nemochonk prefill");
        std::cout << "  PREFILL (" << prompt.size() << " tok): gpu_ms=" << std::fixed << std::setprecision(1)
                  << std::chrono::duration<double, std::milli>(t_gpu1 - t_gpu0).count()
                  << " cpu_ms=" << std::chrono::duration<double, std::milli>(t_cpu1 - t_cpu0).count()
                  << " max_abs=" << std::scientific << std::setprecision(3) << p0.max_abs
                  << " max_rel=" << p0.max_rel
                  << " argmax_gpu=" << p0.argmax_gpu << " argmax_cpu=" << p0.argmax_cpu << "\n";
        require(p0.max_rel < 5e-3 && p0.argmax_gpu == p0.argmax_cpu,
                "real-nemochonk prefill parity failed: max_abs=" + std::to_string(p0.max_abs) +
                    " max_rel=" + std::to_string(p0.max_rel));

        uint32_t tok = p0.argmax_gpu;
        for (uint32_t s = 0; s < decode_steps; ++s) {
            const auto tg0 = clock_t::now();
            const auto lgs = gpu.forward(&tok, 1);
            const auto tg1 = clock_t::now();
            const auto tc0 = clock_t::now();
            const auto lcs = cpu.forward(&tok, 1);
            const auto tc1 = clock_t::now();
            const auto ps = compare_logits(lgs, lcs, "real-nemochonk decode " + std::to_string(s));
            std::cout << "  DECODE[" << s << "]: gpu_ms=" << std::fixed << std::setprecision(1)
                      << std::chrono::duration<double, std::milli>(tg1 - tg0).count()
                      << " cpu_ms=" << std::chrono::duration<double, std::milli>(tc1 - tc0).count()
                      << " max_abs=" << std::scientific << std::setprecision(3) << ps.max_abs
                      << " max_rel=" << ps.max_rel
                      << " argmax_gpu=" << ps.argmax_gpu << " argmax_cpu=" << ps.argmax_cpu << "\n";
            require(ps.max_rel < 5e-3 && ps.argmax_gpu == ps.argmax_cpu,
                    "real-nemochonk decode parity failed: max_abs=" + std::to_string(ps.max_abs) +
                        " max_rel=" + std::to_string(ps.max_rel));
            tok = ps.argmax_gpu;
        }
        const auto st = gpu.stats();
        std::cout << "  SUMMARY: weight_tensors=" << st.weight_tensors_uploaded
                  << " weight_gpu_MiB=" << std::fixed << std::setprecision(1)
                  << (static_cast<double>(st.weight_bytes_gpu) / (1024.0 * 1024.0))
                  << " gpu_launches=" << st.gpu_launches << "\n";
    }
    require(maya::e2e::gpu_model::global_live_allocs() == live_before, "real-nemochonk: device memory leak");
    std::cout << "REAL-NEMOCHONK GPU vs CPU PARITY PASSED (leaks=0)\n";
}

// Synthetic real-mode GLM-5.3-Flash (glm5-next): 4-stream mHC + KDA (DI!=E) + NoPE absorbed-MLA + DSA kpool
// (dense + sparse top-K pools + tail) + dense lead + MoE with Q8_0 / BF16 / F32 quantized weights.
void run_synthetic_real_glm53(const maya::loader::Registry &registry, const TempDir &dir,
                              const maya_backend_ops_v1 *gpu_ops, int dev_idx) {
    constexpr uint32_t NL = 6;  // 5 trunk (0=KDA+dense, 1,2=KDA+MoE, 3=MLA/DSA+MoE, 4=KDA+MoE) + 1 NextN
    constexpr uint32_t LEAD = 1;
    constexpr uint32_t E = 64, H = 4, KDA_D = 32, DI = H * KDA_D, CK = 4;  // DI=128 != E=64
    constexpr uint32_t QL = 32, KVR = 64, MK = 32, MV = 32;
    constexpr uint32_t IH = 4, ID = 32, KPOOL = 2, TOPK = 4;  // top_pools=2; prefill(7) exercises sparse pools + tail!
    constexpr uint32_t NE = 6, NEU = 2, FF_DENSE = 96, FF = 64, HC = 4, V = 64;

    KvWriter kv;
    kv.str("general.architecture", "glm5-next");
    kv.u32("glm5-next.block_count", NL);
    kv.u32("glm5-next.context_length", 256);
    kv.u32("glm5-next.embedding_length", E);
    kv.u32("glm5-next.feed_forward_length", FF_DENSE);
    kv.u32("glm5-next.leading_dense_block_count", LEAD);
    kv.u32("glm5-next.attention.head_count", H);
    kv.u32_array("glm5-next.attention.head_count_kv", {0, 0, 0, 1, 0, 1});
    kv.u32("glm5-next.attention.key_length_mla", MK);
    kv.u32("glm5-next.attention.value_length_mla", MV);
    kv.u32("glm5-next.attention.q_lora_rank", QL);
    kv.u32("glm5-next.attention.kv_lora_rank", KVR);
    kv.f32("glm5-next.attention.layer_norm_rms_epsilon", 1e-5f);
    kv.u32("glm5-next.attention.indexer.head_count", IH);
    kv.u32("glm5-next.attention.indexer.key_length", ID);
    kv.u32("glm5-next.attention.indexer.kpool", KPOOL);
    kv.u32("glm5-next.attention.indexer.top_k", TOPK);
    kv.boolean("glm5-next.attention.indexer.select_tail", true);
    kv.u32("glm5-next.kda.head_dim", KDA_D);
    kv.f32("glm5-next.kda.gate_lower_bound", -5.0f);
    kv.u32("glm5-next.ssm.conv_kernel", CK);
    kv.u32("glm5-next.hyper_connection.count", HC);
    kv.f32("glm5-next.hyper_connection.epsilon", 1e-6f);
    kv.u32("glm5-next.hyper_connection.sinkhorn_iterations", 20);
    kv.u32("glm5-next.expert_count", NE);
    kv.u32("glm5-next.expert_used_count", NEU);
    kv.u32("glm5-next.expert_feed_forward_length", FF);
    kv.u32("glm5-next.expert_shared_feed_forward_length", FF);
    kv.f32("glm5-next.expert_weights_scale", 2.5f);
    kv.boolean("glm5-next.expert_weights_norm", true);
    kv.f32_array("glm5-next.swiglu_clamp_exp", {10.0f, 10.0f, 10.0f, 10.0f, 10.0f, 10.0f});
    kv.f32_array("glm5-next.swiglu_clamp_shexp", {10.0f, 10.0f, 10.0f, 10.0f, 10.0f, 10.0f});
    kv.u32("glm5-next.nextn_predict_layers", 1);
    kv.u32("glm5-next.rope.dimension_count", 0);
    kv.u32("glm5-next.vocab_size", V);

    auto make_const_f32 = [](const std::string &name, std::vector<int64_t> ne, float val) {
        TensorDef t;
        t.name = name;
        t.ne = std::move(ne);
        t.type = q4::T_F32;
        int64_t n = 1;
        for (int64_t d : t.ne) n *= d;
        t.bytes.resize(static_cast<size_t>(n) * 4u);
        for (int64_t i = 0; i < n; ++i) std::memcpy(t.bytes.data() + i * 4, &val, 4);
        return t;
    };

    std::vector<TensorDef> ts;
    ts.push_back(make_tensor("token_embd.weight", {E, V}, q4::T_Q8_0));
    ts.push_back(make_tensor("output_norm.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor("output.weight", {E, V}, q4::T_Q8_0));

    for (uint32_t il = 0; il < NL; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        if (il == NL - 1) {
            ts.push_back(make_tensor(p + "nextn.eh_proj.weight", {E * 2, E}, q4::T_F32));
            ts.push_back(make_tensor(p + "nextn.enorm.weight", {E}, q4::T_F32));
            ts.push_back(make_tensor(p + "nextn.hnorm.weight", {E}, q4::T_F32));
            ts.push_back(make_tensor(p + "nextn.shared_head_norm.weight", {E}, q4::T_F32));
            continue;
        }
        ts.push_back(make_tensor(p + "attn_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "ffn_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_attn_fn.weight", {E * HC, HC * HC + 2 * HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_attn_base.weight", {HC * HC + 2 * HC}, q4::T_F32));
        ts.push_back(make_const_f32(p + "hc_attn_scale.weight", {3}, 0.25f));
        ts.push_back(make_tensor(p + "hc_ffn_fn.weight", {E * HC, HC * HC + 2 * HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_ffn_base.weight", {HC * HC + 2 * HC}, q4::T_F32));
        ts.push_back(make_const_f32(p + "hc_ffn_scale.weight", {3}, 0.25f));

        if (il != 3) {
            ts.push_back(make_tensor(p + "attn_q.weight", {E, DI}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "attn_k.weight", {E, DI}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "attn_v.weight", {E, DI}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "attn_output.weight", {DI, E}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ssm_conv1d_q.weight", {CK, 1, DI}, q4::T_F32));
            ts.push_back(make_tensor(p + "ssm_conv1d_k.weight", {CK, 1, DI}, q4::T_F32));
            ts.push_back(make_tensor(p + "ssm_conv1d_v.weight", {CK, 1, DI}, q4::T_F32));
            ts.push_back(make_tensor(p + "ssm_f_a.weight", {E, KDA_D}, q4::T_BF16));
            ts.push_back(make_tensor(p + "ssm_f_b.weight", {KDA_D, DI}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ssm_beta.weight", {E, H}, q4::T_BF16));
            ts.push_back(make_const_f32(p + "ssm_a", {H}, -0.6f));
            ts.push_back(make_tensor(p + "ssm_dt.bias", {DI}, q4::T_F32));
            ts.push_back(make_tensor(p + "ssm_g_a.weight", {E, KDA_D}, q4::T_BF16));
            ts.push_back(make_tensor(p + "ssm_g_b.weight", {KDA_D, DI}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ssm_norm.weight", {KDA_D}, q4::T_F32));
        } else {
            ts.push_back(make_tensor(p + "attn_q_a.weight", {E, QL}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "attn_q_a_norm.weight", {QL}, q4::T_F32));
            ts.push_back(make_tensor(p + "attn_q_b.weight", {QL, H * MK}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "attn_kv_a_mqa.weight", {E, KVR}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "attn_kv_a_norm.weight", {KVR}, q4::T_F32));
            ts.push_back(make_tensor(p + "attn_k_b.weight", {MK, KVR, H}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "attn_v_b.weight", {KVR, MV, H}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "attn_output.weight", {H * MV, E}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "indexer.k_norm.weight", {ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer.k_norm.bias", {ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer.proj.weight", {E, IH}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer.attn_k.weight", {E, ID}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "indexer.attn_q_b.weight", {QL, IH * ID}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "indexer_compressor_gate.weight", {E, ID}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "indexer_compressor_ape.weight", {ID, KPOOL}, q4::T_F32));
        }

        if (il < LEAD) {
            ts.push_back(make_tensor(p + "ffn_gate.weight", {E, FF_DENSE}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_up.weight", {E, FF_DENSE}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_down.weight", {FF_DENSE, E}, q4::T_Q8_0));
        } else {
            ts.push_back(make_tensor(p + "ffn_gate_inp.weight", {E, NE}, q4::T_F32));
            ts.push_back(make_tensor(p + "exp_probs_b.bias", {NE}, q4::T_F32));
            ts.push_back(make_tensor(p + "ffn_gate_exps.weight", {E, FF, NE}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_up_exps.weight", {E, FF, NE}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_down_exps.weight", {FF, E, NE}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_gate_shexp.weight", {E, FF}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_up_shexp.weight", {E, FF}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_down_shexp.weight", {FF, E}, q4::T_Q8_0));
        }
    }

    const std::string path = dir.file("glm53_flash_real_q8.gguf");
    write_file(path, make_gguf(kv, ts));

    Loaded lm = load_model(registry, path);
    const std::vector<std::string> bound_names = lm.binder->bound_tensor_names();
    std::unordered_set<std::string> bound_set(bound_names.begin(), bound_names.end());
    size_t unmapped = 0;
    for (const auto &t : lm.source->file().tensors()) {
        if (bound_set.find(t.name) == bound_set.end()) ++unmapped;
    }
    require(unmapped == 0, "glm53_flash_real: expected 0 unmapped tensors, got " + std::to_string(unmapped));

    const uint64_t live_before = maya::e2e::gpu_model::global_live_allocs();
    {
        maya::e2e::cpu_model cpu(lm.module, lm.instance.get(), *lm.source, *lm.binder, lm.files->files.n_layer, lm.geom);
        maya::e2e::gpu_model gpu(lm.module, lm.instance.get(), *lm.source, *lm.binder, lm.files->files.n_layer, lm.geom,
                                 gpu_ops, dev_idx, /*repeatable=*/true);
        const uint32_t prompt[7] = {1, 7, 13, 21, 35, 4, 19};
        const auto c0 = cpu.forward(prompt, 7);
        const auto l0 = gpu.forward(prompt, 7);
        const auto p0 = compare_logits(l0, c0, "glm53_flash_real prefill");
        double worst_abs = p0.max_abs;
        double worst_rel = p0.max_rel;
        require(p0.max_rel < 5e-4 && p0.argmax_gpu == p0.argmax_cpu,
                "glm53_flash_real prefill parity failed: abs=" + std::to_string(p0.max_abs) +
                    " rel=" + std::to_string(p0.max_rel));

        uint32_t tok = p0.argmax_gpu;
        std::vector<uint32_t> seq = {tok};
        for (int s = 0; s < 4; ++s) {
            const auto cs = cpu.forward(&tok, 1);
            const auto ls = gpu.forward(&tok, 1);
            const auto ps = compare_logits(ls, cs, "glm53_flash_real decode " + std::to_string(s));
            worst_abs = std::max(worst_abs, ps.max_abs);
            worst_rel = std::max(worst_rel, ps.max_rel);
            require(ps.max_rel < 5e-4 && ps.argmax_gpu == ps.argmax_cpu,
                    "glm53_flash_real decode parity failed: abs=" + std::to_string(ps.max_abs) +
                        " rel=" + std::to_string(ps.max_rel));
            tok = ps.argmax_gpu;
            seq.push_back(tok);
        }

        // Determinism + chunk parity on GPU: prefill(7) + decode(1) == prefill(8).
        gpu.reset();
        const auto l0_b = gpu.forward(prompt, 7);
        const auto p_det = compare_logits(l0, l0_b, "glm53_flash_real determinism");
        require(p_det.max_abs < 1e-6 && p_det.argmax_gpu == p_det.argmax_cpu, "glm53_flash_real deterministic");
        const uint32_t d1 = seq[0];
        const auto lg_chunk = gpu.forward(&d1, 1);
        gpu.reset();
        const uint32_t all8[8] = {1, 7, 13, 21, 35, 4, 19, d1};
        const auto lg_full = gpu.forward(all8, 8);
        const auto p_chk = compare_logits(lg_chunk, lg_full, "glm53_flash_real chunk parity");
        require(p_chk.max_rel < 5e-4 && p_chk.argmax_gpu == p_chk.argmax_cpu,
                "glm53_flash_real chunk parity failed: abs=" + std::to_string(p_chk.max_abs));

        const auto st = gpu.stats();
        require(st.gpu_launches > 0, "glm53_flash_real gpu_launches > 0");

        // Opt-in symmetric int8 + FP16-scale quantized indexer keys + Q4RS state round-trip.
        {
            maya::e2e::gpu_model gpu_qi(lm.module, lm.instance.get(), *lm.source, *lm.binder,
                                        lm.files->files.n_layer, lm.geom, gpu_ops, dev_idx, /*repeatable=*/true);
            gpu_qi.set_indexer_quant(true);
            require(gpu_qi.indexer_quant(), "glm53 indexer_quant getter");
            const auto lq0 = gpu_qi.forward(prompt, 7);
            const auto pq0 = compare_logits(lq0, l0, "glm53_flash_real int8-idx prefill");
            require(pq0.argmax_gpu == pq0.argmax_cpu && pq0.max_rel < 5e-3,
                    "glm53_flash_real int8-idx prefill parity failed: rel=" + std::to_string(pq0.max_rel));
            std::vector<uint8_t> q4rs_blob;
            gpu_qi.save_state(q4rs_blob);
            const auto lq1_ref = gpu_qi.forward(&d1, 1);
            gpu_qi.reset();
            gpu_qi.load_state(q4rs_blob.data(), q4rs_blob.size());
            const auto lq1_res = gpu_qi.forward(&d1, 1);
            const auto pq_rt   = compare_logits(lq1_res, lq1_ref, "glm53_flash_real int8-idx Q4RS roundtrip");
            require(pq_rt.max_abs < 1e-6 && pq_rt.argmax_gpu == pq_rt.argmax_cpu,
                    "glm53_flash_real int8-idx Q4RS roundtrip failed: abs=" + std::to_string(pq_rt.max_abs));
            require(gpu_qi.stats().indexer_quant, "glm53 stats.indexer_quant");
        }

        std::cout << "  PASS glm53_real      mapped=" << bound_set.size() << "/" << lm.source->file().tensors().size()
                  << " max_abs=" << std::scientific << std::setprecision(3) << worst_abs
                  << " max_rel=" << worst_rel
                  << " argmax=[";
        for (size_t i = 0; i < seq.size(); ++i) std::cout << (i ? "," : "") << seq[i];
        std::cout << "] launches=" << st.gpu_launches << " leaks=0\n";
    }
    require(maya::e2e::gpu_model::global_live_allocs() == live_before, "glm53_flash_real leak check");
}

void run_real_glm53_gguf(const std::string &gguf_path, const maya::loader::Registry &registry,
                         const maya_backend_ops_v1 *gpu_ops, int dev_idx, uint32_t max_layers,
                         uint32_t decode_steps, const std::vector<uint32_t> &override_prompt,
                         bool skip_cpu, const std::string &dump_logits_path) {
    using clock_t = std::chrono::steady_clock;
    const auto t_open0 = clock_t::now();
    Loaded lm = load_model(registry, gguf_path);
    const auto t_open1 = clock_t::now();

    require(lm.module && std::string(lm.module->id) == "glm53", "real-glm53: module must be glm53");
    const std::vector<std::string> bound_names = lm.binder->bound_tensor_names();
    std::unordered_set<std::string> bound_set(bound_names.begin(), bound_names.end());
    std::vector<std::string> unmapped;
    for (const auto &t : lm.source->file().tensors()) {
        if (bound_set.find(t.name) == bound_set.end()) unmapped.push_back(t.name);
    }
    std::cout << "REAL-GLM53 GGUF: " << gguf_path << "\n"
              << "  arch=" << lm.source->architecture()
              << " layers=" << lm.files->files.n_layer << " (running max_layers=" << max_layers << ")"
              << " E=" << lm.geom.n_embd << " H=" << lm.geom.heads
              << " NE=" << lm.geom.n_expert
              << " tensors_mapped=" << bound_set.size() << "/" << lm.source->file().tensors().size()
              << " unmapped=" << unmapped.size()
              << " open_bind_ms=" << std::fixed << std::setprecision(1)
              << std::chrono::duration<double, std::milli>(t_open1 - t_open0).count() << "\n";
    for (size_t i = 0; i < std::min<size_t>(unmapped.size(), 16u); ++i) {
        std::cout << "  UNMAPPED: " << unmapped[i] << "\n";
    }
    require(unmapped.empty(), "real-glm53: found " + std::to_string(unmapped.size()) + " unmapped tensors");

    std::vector<uint32_t> prompt = override_prompt;
    if (prompt.empty()) prompt = {154820u, 760u, 6722u, 315u, 9625u, 374u};

    std::ofstream dump_out;
    if (!dump_logits_path.empty()) {
        dump_out.open(dump_logits_path, std::ios::binary | std::ios::trunc);
        require(dump_out.good(), "real-glm53: cannot open dump-logits path: " + dump_logits_path);
    }

    const uint64_t live_before = maya::e2e::gpu_model::global_live_allocs();
    {
        std::unique_ptr<maya::e2e::cpu_model> cpu;
        if (!skip_cpu) {
            cpu = std::make_unique<maya::e2e::cpu_model>(lm.module, lm.instance.get(), *lm.source, *lm.binder,
                                                         lm.files->files.n_layer, lm.geom);
            if (max_layers > 0) cpu->set_max_layers(max_layers);
        }
        maya::e2e::gpu_model gpu(lm.module, lm.instance.get(), *lm.source, *lm.binder, lm.files->files.n_layer, lm.geom,
                                 gpu_ops, dev_idx, /*repeatable=*/true);
        if (max_layers > 0) gpu.set_max_layers(max_layers);

        const auto t_gpu0 = clock_t::now();
        const auto lg = gpu.forward(prompt.data(), static_cast<uint32_t>(prompt.size()));
        const auto t_gpu1 = clock_t::now();
        const double pf_ms = std::chrono::duration<double, std::milli>(t_gpu1 - t_gpu0).count();
        if (dump_out.is_open()) {
            dump_out.write(reinterpret_cast<const char *>(lg.data()),
                           static_cast<std::streamsize>(lg.size() * sizeof(float)));
        }

        uint32_t tok = static_cast<uint32_t>(std::max_element(lg.begin(), lg.end()) - lg.begin());
        if (cpu) {
            const auto t_cpu0 = clock_t::now();
            const auto lc = cpu->forward(prompt.data(), static_cast<uint32_t>(prompt.size()));
            const auto t_cpu1 = clock_t::now();
            const auto p0 = compare_logits(lg, lc, "real-glm53 prefill");
            std::cout << "  PREFILL (" << prompt.size() << " tok): gpu_ms=" << std::fixed << std::setprecision(1)
                      << pf_ms << " cpu_ms=" << std::chrono::duration<double, std::milli>(t_cpu1 - t_cpu0).count()
                      << " max_abs=" << std::scientific << std::setprecision(3) << p0.max_abs
                      << " max_rel=" << p0.max_rel
                      << " argmax_gpu=" << p0.argmax_gpu << " argmax_cpu=" << p0.argmax_cpu << "\n";
            require(p0.max_rel < 5e-3 && p0.argmax_gpu == p0.argmax_cpu,
                    "real-glm53 prefill parity failed: max_abs=" + std::to_string(p0.max_abs) +
                        " max_rel=" + std::to_string(p0.max_rel));
            tok = p0.argmax_gpu;
        } else {
            const double pf_tps = pf_ms > 0.0 ? (static_cast<double>(prompt.size()) * 1000.0 / pf_ms) : 0.0;
            std::cout << "  PREFILL (" << prompt.size() << " tok): gpu_ms=" << std::fixed << std::setprecision(1)
                      << pf_ms << " (" << std::setprecision(2) << pf_tps << " tok/s) -> next_tok=" << tok
                      << " max_logit=" << std::setprecision(4) << lg[tok] << "\n";
        }

        std::vector<uint32_t> generated = {tok};
        double dec_ms_total = 0.0;
        for (uint32_t s = 0; s < decode_steps; ++s) {
            const auto tg0 = clock_t::now();
            const auto lgs = gpu.forward(&tok, 1);
            const auto tg1 = clock_t::now();
            const double step_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();
            dec_ms_total += step_ms;
            if (dump_out.is_open()) {
                dump_out.write(reinterpret_cast<const char *>(lgs.data()),
                               static_cast<std::streamsize>(lgs.size() * sizeof(float)));
            }
            if (cpu) {
                const auto tc0 = clock_t::now();
                const auto lcs = cpu->forward(&tok, 1);
                const auto tc1 = clock_t::now();
                const auto ps = compare_logits(lgs, lcs, "real-glm53 decode " + std::to_string(s));
                std::cout << "  DECODE[" << s << "]: gpu_ms=" << std::fixed << std::setprecision(1) << step_ms
                          << " cpu_ms=" << std::chrono::duration<double, std::milli>(tc1 - tc0).count()
                          << " max_abs=" << std::scientific << std::setprecision(3) << ps.max_abs
                          << " max_rel=" << ps.max_rel
                          << " argmax_gpu=" << ps.argmax_gpu << " argmax_cpu=" << ps.argmax_cpu << "\n";
                require(ps.max_rel < 5e-3 && ps.argmax_gpu == ps.argmax_cpu,
                        "real-glm53 decode parity failed: max_abs=" + std::to_string(ps.max_abs) +
                            " max_rel=" + std::to_string(ps.max_rel));
                tok = ps.argmax_gpu;
            } else {
                tok = static_cast<uint32_t>(std::max_element(lgs.begin(), lgs.end()) - lgs.begin());
                std::cout << "  DECODE[" << s << "]: gpu_ms=" << std::fixed << std::setprecision(1) << step_ms
                          << " -> tok=" << tok << " max_logit=" << std::setprecision(4) << lgs[tok] << "\n";
            }
            generated.push_back(tok);
        }
        const double dec_tps = (dec_ms_total > 0.0 && decode_steps > 0)
                                   ? (static_cast<double>(decode_steps) * 1000.0 / dec_ms_total)
                                   : 0.0;
        const auto st = gpu.stats();
        std::cout << "  GENERATED_IDS:";
        for (uint32_t id : generated) std::cout << " " << id;
        std::cout << "\n  SUMMARY: weight_tensors=" << st.weight_tensors_uploaded
                  << " weight_gpu_MiB=" << std::fixed << std::setprecision(1)
                  << (static_cast<double>(st.weight_bytes_gpu) / (1024.0 * 1024.0))
                  << " gpu_launches=" << st.gpu_launches
                  << " decode_tps=" << std::setprecision(3) << dec_tps << "\n";
    }
    require(maya::e2e::gpu_model::global_live_allocs() == live_before, "real-glm53: device memory leak");
    std::cout << "REAL-GLM53 VERIFICATION PASSED (leaks=0)\n";
}

void run_synthetic_real_ds4_mxfp4(const maya::loader::Registry &registry, const TempDir &dir,
                                  const maya_backend_ops_v1 *gpu_ops, int dev_idx) {
    // Realistic 6-layer DeepSeek-V4.1-Flash GGUF:
    //   - 4-stream mHC (lagged pre + 20-iter Sinkhorn)
    //   - Engram layer 1 with n-gram hash table (Q6_K/BF16 rows, off-RAM decode) + engram_kv + engram_gate
    //   - Sliding window + compressed KV (ratio=2 on layers 2..3, ratio=1 on layers 4..5)
    //   - DSA indexer on layers [2, 4, 5], candidate source layer 4, candidate block restriction on layer 5
    //   - Grouped attn_output_a + attn_output_b
    //   - Softplus-sqrt MoE with MXFP4 routed experts + clamped SwiGLU + shared expert
    const uint32_t NL = 6, E = 64, H = 4, HD = 64, QR = 32, OL = 32, OG = 2, ROT = 16, WIN = 4;
    const uint32_t IH = 4, ID = 32, TOPK = 4, CBLK = 2, CSRC = 4, CTOPK = 2;
    const uint32_t NE = 8, NEU = 2, FF = 32, HC = 4, V = 64;
    const uint32_t EG_NGRAM = 4, EG_HEADS = 2, EG_HD = 32, EG_COLS = (EG_NGRAM - 1u) * EG_HEADS;
    const uint32_t EG_ROWS = 128;

    KvWriter kv;
    kv.str("general.architecture", "deepseek41");
    kv.u32("deepseek41.block_count", NL);
    kv.u32("deepseek41.context_length", 1024);
    kv.u32("deepseek41.embedding_length", E);
    kv.u32("deepseek41.attention.head_count", H);
    kv.u32("deepseek41.attention.head_count_kv", 1);
    kv.u32("deepseek41.attention.key_length", HD);
    kv.u32("deepseek41.attention.q_lora_rank", QR);
    kv.u32("deepseek41.attention.output_lora_rank", OL);
    kv.u32("deepseek41.attention.output_group_count", OG);
    kv.u32("deepseek41.attention.sliding_window", WIN);
    kv.f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-20f);
    kv.f32("deepseek41.attention.compress_rope_freq_base", 160000.0f);
    kv.u32_array("deepseek41.attention.compress_ratios", {0, 0, 2, 2, 1, 1});
    kv.u32_array("deepseek41.attention.kv_source_layers", {2, 4});
    kv.u32("deepseek41.attention.indexer.head_count", IH);
    kv.u32("deepseek41.attention.indexer.key_length", ID);
    kv.u32("deepseek41.attention.indexer.top_k", TOPK);
    kv.u32_array("deepseek41.attention.indexer.source_layers", {2, 4, 5});
    kv.u32("deepseek41.attention.indexer.candidate_source_layer", CSRC);
    kv.u32("deepseek41.attention.indexer.candidate_top_k_blocks", CTOPK);
    kv.u32("deepseek41.attention.indexer.candidate_block_size", CBLK);
    kv.u32("deepseek41.rope.dimension_count", ROT);
    kv.f32("deepseek41.rope.freq_base", 10000.0f);
    kv.str("deepseek41.rope.scaling.type", "yarn");
    kv.f32("deepseek41.rope.scaling.factor", 16.0f);
    kv.u32("deepseek41.rope.scaling.original_context_length", 65536);
    kv.f32("deepseek41.rope.scaling.yarn_beta_fast", 32.0f);
    kv.f32("deepseek41.rope.scaling.yarn_beta_slow", 1.0f);
    kv.u32("deepseek41.expert_count", NE);
    kv.u32("deepseek41.expert_used_count", NEU);
    kv.u32("deepseek41.expert_feed_forward_length", FF);
    kv.f32("deepseek41.expert_weights_scale", 1.5f);
    kv.f32_array("deepseek41.swiglu_clamp_exp", std::vector<float>(NL, 10.0f));
    kv.u32("deepseek41.hyper_connection.count", HC);
    kv.u32("deepseek41.hyper_connection.sinkhorn_iterations", 20);
    kv.f32("deepseek41.hyper_connection.epsilon", 1e-6f);
    kv.u32_array("deepseek41.engram.layers", {1});
    kv.u32("deepseek41.engram.max_ngram_size", EG_NGRAM);
    kv.u32("deepseek41.engram.head_count", EG_HEADS);
    kv.u32("deepseek41.engram.head_dim", EG_HD);
    kv.u32("deepseek41.engram.pad_token_id", 2);
    std::vector<int32_t> tok_map(V);
    for (uint32_t i = 0; i < V; ++i) tok_map[i] = static_cast<int32_t>(i);
    kv.i32_array("deepseek41.engram.token_map", tok_map);
    kv.i64_array("deepseek41.engram.multipliers", {1315423911ll, 2654435761ll, 2246822519ll, 3266489917ll});
    kv.i64_array("deepseek41.engram.primes", {17ll, 19ll, 17ll, 19ll, 17ll, 19ll});
    kv.i64_array("deepseek41.engram.offsets", {0ll, 19ll, 38ll, 57ll, 76ll, 95ll});
    kv.u32("deepseek41.vocab_size", V);

    std::vector<TensorDef> ts;
    const int64_t HC_OUT = static_cast<int64_t>(HC * HC + 2u * HC);
    ts.push_back(make_tensor("token_embd.weight", {E, V}, q4::T_Q8_0));
    ts.push_back(make_tensor("output_norm.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor("output.weight", {E, V}, q4::T_Q8_0));

    for (uint32_t il = 0; il < NL; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        ts.push_back(make_tensor(p + "attn_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "ffn_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_attn_fn.weight", {static_cast<int64_t>(HC * E), HC_OUT}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_attn_base.weight", {HC_OUT}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_attn_scale.weight", {3}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_ffn_fn.weight", {static_cast<int64_t>(HC * E), HC_OUT}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_ffn_base.weight", {HC_OUT}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_ffn_scale.weight", {3}, q4::T_F32));

        ts.push_back(make_tensor(p + "attn_q_a.weight", {E, QR}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_q_a_norm.weight", {QR}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_q_b.weight", {QR, static_cast<int64_t>(H * HD)}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_kv.weight", {E, HD}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_kv_a_norm.weight", {HD}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_sinks.weight", {H}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_output_a.weight", {static_cast<int64_t>((H / OG) * HD), static_cast<int64_t>(OG * OL)}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_output_b.weight", {static_cast<int64_t>(OG * OL), E}, q4::T_Q8_0));

        if (il == 2 || il == 4) {
            ts.push_back(make_tensor(p + "attn_compressor_norm.weight", {HD}, q4::T_F32));
            ts.push_back(make_tensor(p + "attn_compressor_kv.weight", {E, HD}, q4::T_Q8_0));
            if (il == 2) ts.push_back(make_tensor(p + "attn_compressor_gate.weight", {E, HD}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "indexer.k_norm.weight", {ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer.attn_k.weight", {HD, ID}, q4::T_BF16));
        }
        if (il == 2 || il == 4 || il == 5) {
            ts.push_back(make_tensor(p + "indexer.proj.weight", {E, IH}, q4::T_BF16));
            ts.push_back(make_tensor(p + "indexer.attn_q_b.weight", {QR, static_cast<int64_t>(IH * ID)}, q4::T_Q8_0));
        }
        if (il == 1) {
            ts.push_back(make_tensor(p + "engram_kv.weight",
                                     {static_cast<int64_t>(EG_COLS * EG_HD), static_cast<int64_t>((HC + 1u) * E)},
                                     q4::T_Q8_0));
            ts.push_back(make_tensor(p + "engram_gate.weight", {E, HC}, q4::T_F32));
            ts.push_back(make_tensor(p + "engram_embd.weight", {EG_HD, EG_ROWS}, q4::T_Q8_0));
        }

        ts.push_back(make_tensor(p + "ffn_gate_inp.weight", {E, NE}, q4::T_F32));
        ts.push_back(make_tensor(p + "exp_probs_b.bias", {NE}, q4::T_F32));
        ts.push_back(make_tensor(p + "exp_probs_b_vl.bias", {NE}, q4::T_F32));
        ts.push_back(make_tensor(p + "ffn_gate_exps.weight", {E, FF, NE}, q4::T_MXFP4));
        ts.push_back(make_tensor(p + "ffn_up_exps.weight", {E, FF, NE}, q4::T_MXFP4));
        ts.push_back(make_tensor(p + "ffn_down_exps.weight", {FF, E, NE}, q4::T_MXFP4));
        ts.push_back(make_tensor(p + "ffn_gate_shexp.weight", {E, FF}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "ffn_up_shexp.weight", {E, FF}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "ffn_down_shexp.weight", {FF, E}, q4::T_Q8_0));
    }

    const std::string path = dir.file("ds4_real_mxfp4.gguf");
    write_file(path, make_gguf(kv, ts));

    Loaded lm = load_model(registry, path);
    const std::vector<std::string> bound_names = lm.binder->bound_tensor_names();
    std::unordered_set<std::string> bound_set(bound_names.begin(), bound_names.end());
    size_t unmapped = 0;
    for (const auto &t : lm.source->file().tensors()) {
        if (bound_set.find(t.name) == bound_set.end()) ++unmapped;
    }
    require(unmapped == 0, "ds4_real_mxfp4: expected 0 unmapped tensors, got " + std::to_string(unmapped));

    const uint64_t live_before = maya::e2e::gpu_model::global_live_allocs();
    {
        maya::e2e::cpu_model cpu(lm.module, lm.instance.get(), *lm.source, *lm.binder, lm.files->files.n_layer, lm.geom);
        maya::e2e::gpu_model gpu(lm.module, lm.instance.get(), *lm.source, *lm.binder, lm.files->files.n_layer, lm.geom,
                                 gpu_ops, dev_idx, /*repeatable=*/true);

        const uint32_t prompt[5] = {1u, 5u, 13u, 27u, 3u};
        const auto l0 = gpu.forward(prompt, 5);
        const auto c0 = cpu.forward(prompt, 5);
        const auto p0 = compare_logits(l0, c0, "ds4_real_mxfp4 prefill");
        require(p0.max_abs < 5e-3 && p0.argmax_gpu == p0.argmax_cpu,
                "ds4_real_mxfp4 prefill parity failed: abs=" + std::to_string(p0.max_abs) +
                    " rel=" + std::to_string(p0.max_rel));

        uint32_t tok = p0.argmax_gpu;
        double worst_abs = p0.max_abs;
        for (uint32_t s = 0; s < 4; ++s) {
            const auto ls = gpu.forward(&tok, 1);
            const auto cs = cpu.forward(&tok, 1);
            const auto ps = compare_logits(ls, cs, "ds4_real_mxfp4 decode " + std::to_string(s));
            worst_abs = std::max(worst_abs, ps.max_abs);
            require(ps.max_abs < 5e-3 && ps.argmax_gpu == ps.argmax_cpu,
                    "ds4_real_mxfp4 decode parity failed: abs=" + std::to_string(ps.max_abs) +
                        " rel=" + std::to_string(ps.max_rel));
            tok = ps.argmax_gpu;
        }

        // Determinism + chunked prefill (5+1 == 6).
        gpu.reset();
        const auto l0_b = gpu.forward(prompt, 5);
        const auto p_det = compare_logits(l0, l0_b, "ds4_real_mxfp4 determinism");
        require(p_det.max_abs < 1e-6 && p_det.argmax_gpu == p_det.argmax_cpu, "ds4_real_mxfp4 deterministic");
        const uint32_t next_t = 9u;
        const auto lg_chunk = gpu.forward(&next_t, 1);
        gpu.reset();
        const uint32_t full6[6] = {1u, 5u, 13u, 27u, 3u, 9u};
        const auto lg_full = gpu.forward(full6, 6);
        const auto p_chk = compare_logits(lg_chunk, lg_full, "ds4_real_mxfp4 chunk parity");
        require(p_chk.max_abs < 5e-3 && p_chk.argmax_gpu == p_chk.argmax_cpu,
                "ds4_real_mxfp4 chunk parity failed: abs=" + std::to_string(p_chk.max_abs));

        const auto st = gpu.stats();
        require(st.gpu_launches > 0, "ds4_real_mxfp4 gpu_launches > 0");

        // Opt-in symmetric int8 + FP16-scale quantized indexer keys + Q4RS state round-trip.
        {
            maya::e2e::gpu_model gpu_qi(lm.module, lm.instance.get(), *lm.source, *lm.binder,
                                        lm.files->files.n_layer, lm.geom, gpu_ops, dev_idx, /*repeatable=*/false);
            gpu_qi.set_indexer_quant(true);
            require(gpu_qi.indexer_quant(), "ds4 indexer_quant getter");
            const auto lq0 = gpu_qi.forward(prompt, 5);
            const auto pq0 = compare_logits(lq0, l0, "ds4_real_mxfp4 int8-idx prefill");
            require(pq0.argmax_gpu == pq0.argmax_cpu && pq0.max_abs < 5e-2,
                    "ds4_real_mxfp4 int8-idx prefill parity failed: abs=" + std::to_string(pq0.max_abs));
            std::vector<uint8_t> q4rs_blob;
            gpu_qi.save_state(q4rs_blob);
            const auto lq1_ref = gpu_qi.forward(&next_t, 1);
            gpu_qi.reset();
            gpu_qi.load_state(q4rs_blob.data(), q4rs_blob.size());
            const auto lq1_res = gpu_qi.forward(&next_t, 1);
            const auto pq_rt   = compare_logits(lq1_res, lq1_ref, "ds4_real_mxfp4 int8-idx Q4RS roundtrip");
            require(pq_rt.max_abs < 1e-6 && pq_rt.argmax_gpu == pq_rt.argmax_cpu,
                    "ds4_real_mxfp4 int8-idx Q4RS roundtrip failed: abs=" + std::to_string(pq_rt.max_abs));
            require(gpu_qi.stats().indexer_quant, "ds4 stats.indexer_quant");
        }

        std::cout << "  PASS ds4_real_mxfp4 (6L mHC+Engram+Comp+Idx+MXFP4): mapped=" << bound_set.size() << "/"
                  << lm.source->file().tensors().size() << " worst_abs=" << std::scientific << std::setprecision(2)
                  << worst_abs << " chunk_abs=" << p_chk.max_abs << " gpu_launches=" << st.gpu_launches << "\n";
    }
    require(maya::e2e::gpu_model::global_live_allocs() == live_before, "ds4_real_mxfp4 leak check");
}

void run_real_ds4_gguf(const std::string &gguf_path, const maya::loader::Registry &registry,
                       const maya_backend_ops_v1 *gpu_ops, int dev_idx, uint32_t max_layers, uint32_t decode_steps,
                       const std::vector<uint32_t> &override_prompt, bool run_cpu, const std::string &dump_logits_path) {
    using clock_t = std::chrono::steady_clock;
    const auto t_open0 = clock_t::now();
    Loaded lm = load_model(registry, gguf_path);
    const auto t_open1 = clock_t::now();

    require(lm.module && std::string(lm.module->id) == "ds4", "real-ds4: module must be ds4");
    const std::vector<std::string> bound_names = lm.binder->bound_tensor_names();
    std::unordered_set<std::string> bound_set(bound_names.begin(), bound_names.end());
    std::vector<std::string> unmapped;
    for (const auto &t : lm.source->file().tensors()) {
        if (bound_set.find(t.name) == bound_set.end()) unmapped.push_back(t.name);
    }
    std::cout << "REAL-DS4 GGUF: " << gguf_path << "\n"
              << "  arch=" << lm.source->architecture()
              << " layers=" << lm.files->files.n_layer
              << " (running max_layers=" << (max_layers ? max_layers : lm.files->files.n_layer) << ")"
              << " E=" << lm.geom.n_embd << " H=" << lm.geom.heads << " HD=" << lm.geom.head_dim
              << " NE=" << lm.geom.n_expert
              << " tensors_mapped=" << bound_set.size() << "/" << lm.source->file().tensors().size()
              << " unmapped=" << unmapped.size()
              << " open_bind_ms=" << std::fixed << std::setprecision(1)
              << std::chrono::duration<double, std::milli>(t_open1 - t_open0).count() << "\n";
    for (size_t i = 0; i < std::min<size_t>(unmapped.size(), 16u); ++i) {
        std::cout << "  UNMAPPED: " << unmapped[i] << "\n";
    }
    require(unmapped.empty(), "real-ds4: found " + std::to_string(unmapped.size()) + " unmapped tensors");

    std::vector<uint32_t> prompt = override_prompt;
    if (prompt.empty()) prompt = {0u, 100u, 200u};

    std::ofstream dump_f;
    if (!dump_logits_path.empty()) {
        dump_f.open(dump_logits_path, std::ios::binary | std::ios::trunc);
        require(static_cast<bool>(dump_f), "real-ds4: cannot open dump_logits_path " + dump_logits_path);
    }

    const uint64_t live_before = maya::e2e::gpu_model::global_live_allocs();
    {
        std::unique_ptr<maya::e2e::cpu_model> cpu;
        if (run_cpu) {
            cpu = std::make_unique<maya::e2e::cpu_model>(lm.module, lm.instance.get(), *lm.source, *lm.binder,
                                                         lm.files->files.n_layer, lm.geom);
            if (max_layers > 0) cpu->set_max_layers(max_layers);
        }
        maya::e2e::gpu_model gpu(lm.module, lm.instance.get(), *lm.source, *lm.binder, lm.files->files.n_layer, lm.geom,
                                 gpu_ops, dev_idx, /*repeatable=*/true);
        if (max_layers > 0) gpu.set_max_layers(max_layers);

        const q4_dev_info info = gpu.device_info();
        std::cout << "  GPU: " << info.name << " (" << info.arch << ", " << info.n_cu << " CUs)\n";

        const auto tg0 = clock_t::now();
        const auto lg = gpu.forward(prompt.data(), static_cast<uint32_t>(prompt.size()));
        const auto tg1 = clock_t::now();
        const double pf_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();
        const uint32_t top0 = static_cast<uint32_t>(std::max_element(lg.begin(), lg.end()) - lg.begin());
        if (dump_f) dump_f.write(reinterpret_cast<const char *>(lg.data()), static_cast<std::streamsize>(lg.size() * sizeof(float)));

        if (cpu) {
            const auto tc0 = clock_t::now();
            const auto lc = cpu->forward(prompt.data(), static_cast<uint32_t>(prompt.size()));
            const auto tc1 = clock_t::now();
            const auto p0 = compare_logits(lg, lc, "real-ds4 prefill");
            std::cout << "  PREFILL (" << prompt.size() << " tok): gpu_ms=" << std::fixed << std::setprecision(1) << pf_ms
                      << " cpu_ms=" << std::chrono::duration<double, std::milli>(tc1 - tc0).count()
                      << " max_abs=" << std::scientific << std::setprecision(3) << p0.max_abs
                      << " max_rel=" << p0.max_rel
                      << " argmax_gpu=" << p0.argmax_gpu << " argmax_cpu=" << p0.argmax_cpu << "\n";
            require(p0.max_rel < 5e-3 && p0.argmax_gpu == p0.argmax_cpu, "real-ds4 prefill GPU vs CPU mismatch");
        } else {
            std::cout << "  PREFILL (" << prompt.size() << " tok): gpu_ms=" << std::fixed << std::setprecision(1) << pf_ms
                      << " top1=" << top0 << " logit=" << std::setprecision(4) << lg[top0] << "\n";
        }

        std::vector<uint32_t> generated = {top0};
        uint32_t tok = top0;
        double dec_ms_sum = 0.0;
        for (uint32_t s = 0; s < decode_steps; ++s) {
            const auto ds0 = clock_t::now();
            const auto lgs = gpu.forward(&tok, 1);
            const auto ds1 = clock_t::now();
            const double step_ms = std::chrono::duration<double, std::milli>(ds1 - ds0).count();
            dec_ms_sum += step_ms;
            const uint32_t tops = static_cast<uint32_t>(std::max_element(lgs.begin(), lgs.end()) - lgs.begin());
            if (dump_f)
                dump_f.write(reinterpret_cast<const char *>(lgs.data()), static_cast<std::streamsize>(lgs.size() * sizeof(float)));
            if (cpu) {
                const auto tc0 = clock_t::now();
                const auto lcs = cpu->forward(&tok, 1);
                const auto tc1 = clock_t::now();
                const auto ps = compare_logits(lgs, lcs, "real-ds4 decode " + std::to_string(s));
                std::cout << "  DECODE[" << s << "]: gpu_ms=" << std::fixed << std::setprecision(1) << step_ms
                          << " cpu_ms=" << std::chrono::duration<double, std::milli>(tc1 - tc0).count()
                          << " max_abs=" << std::scientific << std::setprecision(3) << ps.max_abs
                          << " max_rel=" << ps.max_rel
                          << " argmax_gpu=" << ps.argmax_gpu << " argmax_cpu=" << ps.argmax_cpu << "\n";
                require(ps.max_rel < 5e-3 && ps.argmax_gpu == ps.argmax_cpu, "real-ds4 decode GPU vs CPU mismatch");
            } else {
                std::cout << "  DECODE[" << s << "]: gpu_ms=" << std::fixed << std::setprecision(1) << step_ms
                          << " top1=" << tops << " logit=" << std::setprecision(4) << lgs[tops] << "\n";
            }
            generated.push_back(tops);
            tok = tops;
        }
        const double dec_tps = (decode_steps > 0 && dec_ms_sum > 0.0) ? (static_cast<double>(decode_steps) * 1000.0 / dec_ms_sum) : 0.0;
        const auto st = gpu.stats();
        std::cout << "  GENERATED_IDS:";
        for (uint32_t id : generated) std::cout << " " << id;
        std::cout << "\n  SUMMARY: weight_tensors=" << st.weight_tensors_uploaded
                  << " weight_gpu_MiB=" << std::fixed << std::setprecision(1)
                  << (static_cast<double>(st.weight_bytes_gpu) / (1024.0 * 1024.0))
                  << " side_h2d_KiB=" << (static_cast<double>(st.side_table_h2d_bytes) / 1024.0)
                  << " gpu_launches=" << st.gpu_launches
                  << " decode_tps=" << std::setprecision(2) << dec_tps << "\n";
    }
    require(maya::e2e::gpu_model::global_live_allocs() == live_before, "real-ds4: device memory leak");
    std::cout << "REAL-DS4 GPU VERIFICATION PASSED (leaks=0)\n";
}

std::string escape_tok(const std::string &s) {
    std::string out;
    for (unsigned char c : s) {
        if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20 || c >= 0x7f) {
            char buf[8];
            std::snprintf(buf, sizeof buf, "\\x%02x", c);
            out += buf;
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

std::vector<uint32_t> parse_csv_tokens(const std::string &csv) {
    std::vector<uint32_t> out;
    size_t i = 0;
    while (i < csv.size()) {
        size_t j = csv.find(',', i);
        if (j == std::string::npos) j = csv.size();
        if (j > i) out.push_back(static_cast<uint32_t>(std::stoul(csv.substr(i, j - i))));
        i = j + 1;
    }
    return out;
}

void run_real_ik2_gguf(const std::string &gguf_path, const std::string &dspark_path,
                       const maya::loader::Registry &registry, const maya_backend_ops_v1 *gpu_ops, int dev_idx,
                       uint32_t decode_steps, uint32_t draft_k, const std::vector<uint32_t> &override_prompt,
                       bool warmup_weights, bool fast_mode, bool no_graph, bool use_argmax) {
    using clock_t = std::chrono::steady_clock;
    const auto t_open0 = clock_t::now();
    Loaded lm = load_model(registry, gguf_path);
    const auto t_open1 = clock_t::now();

    require(lm.module && std::string(lm.module->id) == "ik2", "real-ik2: module must be ik2");

    const std::vector<std::string> bound_names = lm.binder->bound_tensor_names();
    std::unordered_set<std::string> bound_set(bound_names.begin(), bound_names.end());
    std::vector<std::string> unmapped;
    for (const auto &t : lm.source->file().tensors()) {
        if (bound_set.find(t.name) == bound_set.end()) unmapped.push_back(t.name);
    }
    const size_t total_tensors = lm.source->file().tensors().size();
    std::cout << "REAL-IK2 GGUF: " << gguf_path << "\n"
              << "  arch=" << lm.source->architecture()
              << " logical_layers=" << lm.files->files.n_layer
              << " E=" << lm.geom.n_embd << " H=" << lm.geom.heads << " KVH=" << lm.geom.kv_heads
              << " HD=" << lm.geom.head_dim << " NE=" << lm.geom.n_expert
              << " tensors_mapped=" << bound_set.size() << "/" << total_tensors
              << " unmapped=" << unmapped.size()
              << " open_bind_ms="
              << std::chrono::duration<double, std::milli>(t_open1 - t_open0).count() << "\n";
    for (size_t i = 0; i < std::min<size_t>(unmapped.size(), 16u); ++i) {
        std::cout << "  UNMAPPED: " << unmapped[i] << "\n";
    }
    require(unmapped.empty(), "real-ik2: found " + std::to_string(unmapped.size()) + " unmapped tensors");

    std::vector<std::string> vocab_tokens;
    lm.source->file().get_arr("tokenizer.ggml.tokens", vocab_tokens);

    auto find_tok = [&](const std::string &piece, uint32_t fallback) -> uint32_t {
        for (uint32_t i = 0; i < vocab_tokens.size(); ++i) {
            if (vocab_tokens[i] == piece) return i;
        }
        return fallback;
    };
    std::vector<uint32_t> prompt = override_prompt;
    if (prompt.empty()) {
        prompt = {
            find_tok("The", 371u),
            find_tok("Ġcapital", 151451u),
            find_tok("Ġof", 149879u),
            find_tok("ĠFrance", 151194u),
            find_tok("Ġis", 149884u),
        };
    }

    const uint64_t live_before = maya::e2e::gpu_model::global_live_allocs();
    {
        maya::e2e::gpu_model gpu(lm.module, lm.instance.get(), *lm.source, *lm.binder, lm.files->files.n_layer, lm.geom,
                                 gpu_ops, dev_idx, /*repeatable=*/!fast_mode);
        if (no_graph) gpu.set_graph_capture(false);
        if (!dspark_path.empty()) {
            const auto t_ds0 = clock_t::now();
            gpu.attach_dspark(dspark_path);
            const auto t_ds1 = clock_t::now();
            std::cout << "  DSPARK: " << dspark_path << " block_size=" << gpu.dspark_block_size()
                      << " weight_gpu_MiB=" << std::fixed << std::setprecision(1)
                      << (static_cast<double>(gpu.stats().dspark_weight_bytes_gpu) / (1024.0 * 1024.0))
                      << " attach_ms=" << std::chrono::duration<double, std::milli>(t_ds1 - t_ds0).count() << "\n";
        }
        const q4_dev_info info = gpu.device_info();
        std::cout << "  GPU: " << info.name << " (" << info.arch << ", " << info.n_cu << " CUs, "
                  << (info.mem_total >> 20) << " MiB total, graph=" << (gpu.graph_capture_enabled() ? "ON" : "OFF")
                  << ", dspark=" << (gpu.has_dspark() ? "ON" : "OFF")
                  << ", decode_mode=" << (use_argmax ? "argmax" : "logits") << ")\n";

        if (warmup_weights) {
            // Optional warmup pass so steady-state timing excludes one-time lazy H2D weight upload and graph capture.
            const std::vector<float> wl = gpu.forward(prompt.data(), static_cast<uint32_t>(prompt.size()));
            const uint32_t wtok = static_cast<uint32_t>(std::max_element(wl.begin(), wl.end()) - wl.begin());
            if (gpu.has_dspark()) {
                const auto warm = gpu.forward_dspark_step(wtok, draft_k ? draft_k : 3u);
                if (!draft_k) (void)gpu.forward_argmax(warm.emitted[warm.emitted_count - 1]);
            }
            else if (use_argmax) (void)gpu.forward_argmax(wtok);
            else (void)gpu.forward(&wtok, 1);
            gpu.reset();
        }

        const auto t_pf0 = clock_t::now();
        std::vector<float> logits = gpu.forward(prompt.data(), static_cast<uint32_t>(prompt.size()));
        const auto t_pf1 = clock_t::now();

        auto summarize = [&](const std::vector<float> &lv, uint32_t &best_id, uint32_t &second_id, float &lo,
                             float &hi, float &margin) {
            require(lv.size() == gpu.n_vocab(), "real-ik2: logits size");
            lo = lv[0];
            hi = -std::numeric_limits<float>::infinity();
            float hi2 = -std::numeric_limits<float>::infinity();
            best_id = 0;
            second_id = 0;
            for (uint32_t i = 0; i < lv.size(); ++i) {
                require(std::isfinite(lv[i]), "real-ik2: non-finite logit at " + std::to_string(i));
                require(std::fabs(lv[i]) <= 30.05f, "real-ik2: logit exceeded softcap");
                if (lv[i] < lo) lo = lv[i];
                if (lv[i] > hi) {
                    hi2 = hi;
                    second_id = best_id;
                    hi = lv[i];
                    best_id = i;
                } else if (lv[i] > hi2) {
                    hi2 = lv[i];
                    second_id = i;
                }
            }
            margin = hi - hi2;
            require(hi - lo > 1e-4f, "real-ik2: degenerate logits");
        };

        uint32_t tok = 0, tok2 = 0;
        float lo = 0.0f, hi = 0.0f, margin = 0.0f;
        summarize(logits, tok, tok2, lo, hi, margin);
        std::vector<uint32_t> generated = {tok};
        const double pf_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();
        const double pf_tps = pf_ms > 0.0 ? (static_cast<double>(prompt.size()) * 1000.0 / pf_ms) : 0.0;
        const std::string t0_str = tok < vocab_tokens.size() ? escape_tok(vocab_tokens[tok]) : "?";
        std::cout << "  PREFILL (" << prompt.size() << " tok): " << std::fixed << std::setprecision(1) << pf_ms
                  << " ms (" << std::setprecision(2) << pf_tps << " tok/s) -> next_tok=" << tok << " (\"" << t0_str
                  << "\") top2_margin=" << std::setprecision(4) << margin << " logits=[" << std::setprecision(3) << lo
                  << ", " << hi << "]\n";

        const auto t_dec0 = clock_t::now();
        double steady_ms = 0.0;
        uint32_t steady_toks = 0;
        uint64_t ds_steps_run = 0, ds_prop_run = 0, ds_acc_run = 0, ds_emit_run = 0;
        if (gpu.has_dspark()) {
            uint32_t produced = 0;
            uint32_t step_idx = 0;
            while (produced < decode_steps) {
                const uint32_t rem = decode_steps - produced;
                const auto ts0 = clock_t::now();
                const auto sr = draft_k ? gpu.forward_dspark_step(tok, draft_k)
                                        : gpu.forward_dspark_auto(tok, rem);
                const auto ts1 = clock_t::now();
                const double step_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
                const uint32_t take = std::min<uint32_t>(sr.emitted_count, rem);
                for (uint32_t j = 0; j < take; ++j) generated.push_back(sr.emitted[j]);
                if (step_idx > 0) {
                    steady_ms += step_ms;
                    steady_toks += take;
                }
                ++ds_steps_run;
                ds_prop_run += sr.proposed;
                ds_acc_run += sr.accepted;
                ds_emit_run += take;
                tok = sr.emitted[take - 1u];
                produced += take;
                if (decode_steps <= 40 || step_idx < 4 || produced >= decode_steps) {
                    std::cout << "  DSPARK_STEP[" << step_idx << "]: " << std::fixed << std::setprecision(2) << step_ms
                              << " ms acc=" << sr.accepted << "/" << sr.proposed << " emit=" << sr.emitted_count
                              << " tok=" << tok << "\n";
                }
                ++step_idx;
            }
        } else {
            for (uint32_t s = 0; s < decode_steps; ++s) {
                const auto ts0 = clock_t::now();
                if (use_argmax) {
                    tok = gpu.forward_argmax(tok);
                    const auto ts1 = clock_t::now();
                    const double step_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
                    if (s > 0) {
                        steady_ms += step_ms;
                        ++steady_toks;
                    }
                    generated.push_back(tok);
                    const std::string ts_str = tok < vocab_tokens.size() ? escape_tok(vocab_tokens[tok]) : "?";
                    if (decode_steps <= 40 || s < 4 || s + 4 >= decode_steps) {
                        std::cout << "  DECODE[" << s << "]: " << std::fixed << std::setprecision(2) << step_ms
                                  << " ms -> tok=" << tok << " (\"" << ts_str << "\")\n";
                    }
                } else {
                    logits = gpu.forward(&tok, 1);
                    const auto ts1 = clock_t::now();
                    const double step_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
                    if (s > 0) {
                        steady_ms += step_ms;
                        ++steady_toks;
                    }
                    summarize(logits, tok, tok2, lo, hi, margin);
                    generated.push_back(tok);
                    const std::string ts_str = tok < vocab_tokens.size() ? escape_tok(vocab_tokens[tok]) : "?";
                    if (decode_steps <= 40 || s < 4 || s + 4 >= decode_steps) {
                        std::cout << "  DECODE[" << s << "]: " << std::fixed << std::setprecision(2) << step_ms
                                  << " ms -> tok=" << tok << " (\"" << ts_str << "\") margin=" << std::setprecision(4)
                                  << margin << " (2nd=" << tok2 << ")\n";
                    }
                }
            }
        }
        const auto t_dec1 = clock_t::now();
        const double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
        const double dec_tps = (dec_ms > 0.0 && decode_steps > 0) ? (static_cast<double>(decode_steps) * 1000.0 / dec_ms) : 0.0;
        const double steady_tps =
            (steady_ms > 0.0 && steady_toks > 0) ? (static_cast<double>(steady_toks) * 1000.0 / steady_ms) : dec_tps;
        const auto st = gpu.stats();
        std::cout << "  GENERATED_IDS:";
        for (uint32_t id : generated) std::cout << " " << id;
        std::cout << "\n  SUMMARY: weight_tensors=" << st.weight_tensors_uploaded
                  << " weight_gpu_MiB=" << std::fixed << std::setprecision(1)
                  << (static_cast<double>(st.weight_bytes_gpu) / (1024.0 * 1024.0))
                  << " gpu_launches=" << st.gpu_launches
                  << " graph_captures=" << st.graph_captures
                  << " graph_replays=" << st.graph_replays
                  << " dspark_graph_captures=" << st.dspark_graph_captures
                  << " dspark_graph_replays=" << st.dspark_graph_replays
                  << " prefill_tps=" << std::setprecision(2) << pf_tps
                  << " decode_total_ms=" << std::setprecision(1) << dec_ms
                  << " decode_tps=" << std::setprecision(2) << dec_tps
                  << " steady_decode_tps=" << std::setprecision(2) << steady_tps;
        if (gpu.has_dspark()) {
            const double mean_emit = ds_steps_run > 0 ? (static_cast<double>(ds_emit_run) / ds_steps_run) : 0.0;
            const double acc_pct = ds_prop_run > 0 ? (100.0 * static_cast<double>(ds_acc_run) / ds_prop_run) : 0.0;
            std::cout << " dspark_steps=" << ds_steps_run
                      << " dspark_acc=" << ds_acc_run << "/" << ds_prop_run
                      << " (" << std::setprecision(1) << acc_pct << "%)"
                      << " mean_tok_per_step=" << std::setprecision(2) << mean_emit;
        }
        std::cout << "\n";
    }
    require(maya::e2e::gpu_model::global_live_allocs() == live_before, "real-ik2: device memory leak on destroy");
    std::cout << "REAL-IK2 GPU VERIFICATION PASSED (leaks=0)\n";
}

}  // namespace

int main(int argc, char **argv) {
    try {
        std::string real_ik2_path;
        std::string real_dspark_path;
        std::string real_nc_path;
        std::string real_glm53_path;
        std::string real_ds4_path;
        std::string real_hy4_path;
        std::string dump_logits_path;
        std::vector<uint32_t> real_tokens;
        int dev_idx = 0;
        uint32_t real_decode_steps = 8;
        uint32_t real_max_layers = 6;
        uint32_t draft_k = 0;
        bool skip_synthetic = false;
        bool skip_cpu = false;
        std::string only_model;
        bool warmup_weights = false;
        bool fast_mode = false;
        bool no_graph = false;
        bool use_argmax = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--real-ik2" && i + 1 < argc) {
                real_ik2_path = argv[++i];
            } else if (arg == "--real-nemochonk" && i + 1 < argc) {
                real_nc_path = argv[++i];
            } else if (arg == "--real-glm53" && i + 1 < argc) {
                real_glm53_path = argv[++i];
            } else if (arg == "--real-ds4" && i + 1 < argc) {
                real_ds4_path = argv[++i];
            } else if (arg == "--real-hy4" && i + 1 < argc) {
                real_hy4_path = argv[++i];
                skip_synthetic = true;
            } else if (arg == "--dump-logits" && i + 1 < argc) {
                dump_logits_path = argv[++i];
            } else if (arg == "--skip-cpu" || arg == "--no-cpu") {
                skip_cpu = true;
            } else if (arg == "--max-layers" && i + 1 < argc) {
                real_max_layers = static_cast<uint32_t>(std::atoi(argv[++i]));
            } else if (arg == "--dspark" && i + 1 < argc) {
                real_dspark_path = argv[++i];
            } else if (arg == "--draft-k" && i + 1 < argc) {
                draft_k = static_cast<uint32_t>(std::atoi(argv[++i]));
            } else if (arg == "--dev" && i + 1 < argc) {
                dev_idx = std::atoi(argv[++i]);
            } else if (arg == "--decode-steps" && i + 1 < argc) {
                real_decode_steps = static_cast<uint32_t>(std::atoi(argv[++i]));
            } else if (arg == "--tokens" && i + 1 < argc) {
                real_tokens = parse_csv_tokens(argv[++i]);
            } else if (arg == "--warmup") {
                warmup_weights = true;
            } else if (arg == "--fast") {
                fast_mode = true;
            } else if (arg == "--no-graph") {
                no_graph = true;
            } else if (arg == "--argmax") {
                use_argmax = true;
            } else if (arg == "--real-only") {
                skip_synthetic = true;
            } else if (arg == "--only" && i + 1 < argc) {
                only_model = argv[++i];
            }
        }

#if defined(Q4_WITH_SYCL) && !defined(Q4_WITH_CUDA) && !defined(Q4_WITH_HIP)
        const maya_backend_ops_v1 *gpu_ops = maya_sycl_ops_v1();
        require(gpu_ops != nullptr, "maya_sycl_ops_v1() returned null");
        require(q4::backend_supports_gpu_modules(gpu_ops),
                "maya_sycl_ops_v1() missing one or more required structural *_ext GPU hooks");
#else
        const maya_backend_ops_v1 *gpu_ops = maya_gpu_ops_v1();
        require(gpu_ops != nullptr, "maya_gpu_ops_v1() returned null");
        require(q4::backend_supports_gpu_modules(gpu_ops),
                "maya_gpu_ops_v1() missing one or more required structural *_ext GPU hooks");
#endif

        const auto devices = q4::probe_backend(gpu_ops);
        if (devices.empty()) {
            std::cout << "SKIP maya_test_e2e_gpu: no GPU device visible\n";
            return 77;
        }
        require(dev_idx >= 0 && static_cast<size_t>(dev_idx) < devices.size(),
                "device index out of range (" + std::to_string(dev_idx) + " vs " + std::to_string(devices.size()) + ")");

        const auto &d = devices[static_cast<size_t>(dev_idx)];
        std::cout << "maya_test_e2e_gpu on [" << d.backend << ":" << dev_idx << "] " << d.name << " (" << d.arch
                  << ", " << d.n_cu << " CUs, warp=" << d.warp << ")\n";

        const auto registry = maya::loader::builtin_registry({});
        const auto fixture_reg = make_e2e_gpu_fixture_registry();

        if (!skip_synthetic) {
            TempDir dir;
            // All 5 active plug-in models (hy4, ik2, ds4, glm53, nemochonk): prefill(5) + 4 decode steps GPU vs CPU parity.
            for (const ModelSpec &spec : kSevenModels) {
                if (!only_model.empty() && only_model != spec.id) continue;
                run_recipe_model_parity(spec, fixture_reg, dir, gpu_ops, dev_idx);
            }
            if (only_model.empty() || only_model == "glm53") {
                // W7 real-mode GLM-5.3-Flash Q8_0 + BF16 + 4-stream mHC + KDA + NoPE MLA + sparse DSA check.
                run_synthetic_real_glm53(fixture_reg, dir, gpu_ops, dev_idx);
            }
            if (only_model == "hy4") {
                run_synthetic_real_hy4(fixture_reg, dir, gpu_ops, dev_idx);
            }
            if (only_model.empty()) {
                // 512-expert router GPU parity check (exercises q4k_router_512 end-to-end).
                run_recipe_model_parity(kSevenModels[0], fixture_reg, dir, gpu_ops, dev_idx, 512u, "hy4_512e");
                // W3 real-mode Hy4-Flash (hy_v4_flash: iHC + Engram + Indexed MLA + SWA-MLA + latent MoE).
                run_synthetic_real_hy4(fixture_reg, dir, gpu_ops, dev_idx);
                // W4 real-mode NVFP4 + .scale + folded loop core + full-attn Q/K/V inp_norm check.
                run_synthetic_real_ik2_nvfp4(fixture_reg, dir, gpu_ops, dev_idx);
                // W6 real-mode DeepSeek-V4.1-Flash mHC + Engram + Compressor + Indexer + MXFP4 check.
                run_synthetic_real_ds4_mxfp4(fixture_reg, dir, gpu_ops, dev_idx);
                // W8 real-mode NemoChonk MXFP4 + BF16 + 3-stream wide residual + GDP + sparse DSA check.
                run_synthetic_real_nemochonk_mxfp4(fixture_reg, dir, gpu_ops, dev_idx);
            } else if (only_model == "ds4") {
                run_synthetic_real_ds4_mxfp4(fixture_reg, dir, gpu_ops, dev_idx);
            } else if (only_model == "nemochonk") {
                run_synthetic_real_nemochonk_mxfp4(fixture_reg, dir, gpu_ops, dev_idx);
            }
            require(maya::e2e::gpu_model::global_live_allocs() == 0, "global device memory leaks == 0");
            std::cout << "ALL 11 E2E GPU PARITY SUITES PASSED (5 plugin models + 512e + hy4-real + ik2-NVFP4 + glm53-Q8 + ds4-MXFP4 + nc-MXFP4, leaks=0)\n";
        }

        if (!real_ik2_path.empty()) {
            run_real_ik2_gguf(real_ik2_path, real_dspark_path, registry, gpu_ops, dev_idx, real_decode_steps, draft_k,
                              real_tokens, warmup_weights, fast_mode, no_graph, use_argmax);
        }
        if (!real_nc_path.empty()) {
            run_real_nemochonk_gguf(real_nc_path, registry, gpu_ops, dev_idx, real_max_layers, real_decode_steps,
                                    real_tokens);
        }
        if (!real_glm53_path.empty()) {
            run_real_glm53_gguf(real_glm53_path, registry, gpu_ops, dev_idx, real_max_layers, real_decode_steps,
                                real_tokens, skip_cpu, dump_logits_path);
        }
        if (!real_ds4_path.empty()) {
            run_real_ds4_gguf(real_ds4_path, registry, gpu_ops, dev_idx, real_max_layers, real_decode_steps,
                              real_tokens, !skip_cpu, dump_logits_path);
        }
        if (!real_hy4_path.empty()) {
            run_real_hy4_gguf(real_hy4_path, registry, gpu_ops, dev_idx, real_max_layers, real_decode_steps,
                              real_tokens, skip_cpu, dump_logits_path);
        }
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
